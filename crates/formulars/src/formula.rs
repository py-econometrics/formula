use crate::fit::{Definition, Fit, FitError};
use crate::model::{FittedFormula, FittedFormulas, ModelError};
use crate::parse::{
    FORMULA_SEPARATOR, PIPE_SEPARATOR, ParseResult, is_identifier_character, parse_scalar,
};
use crate::selection::ColumnSelection;
use crate::transform::{
    ArgumentCount, CategoricalDefinition, CategoricalState, FactorData, GroupedTransform,
    IntegerEncodingDefinition, IntegerEncodingState, InteractionDefinition, InteractionState,
    ParameterValue, Transform, TransformError, validate_numeric_field,
};
use crate::{SelectionError, TransformState};
use polars::prelude::{
    AnyValue, BooleanChunked, Column, DataFrame, DataType, Expr, Field, IntoColumn, IntoLazy,
    PlSmallStr, PolarsResult, Scalar,
};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Display;
use std::sync::Arc;
use winnow::Parser;
use winnow::combinator::fail;
use winnow::error::{ContextError, StrContext, StrContextValue};

pub(crate) fn push_unique<T: PartialEq>(items: &mut Vec<T>, item: T) {
    if !items.contains(&item) {
        items.push(item);
    }
}

fn collect_unique<T: PartialEq>(items: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut unique = Vec::new();
    for item in items {
        push_unique(&mut unique, item);
    }
    unique
}

pub(crate) fn render_column_name(name: &str) -> String {
    let can_be_bare = !name.is_empty()
        && name.chars().all(is_identifier_character)
        && parse_scalar.parse(name).is_err();

    if can_be_bare {
        name.to_owned()
    } else {
        format!("`{}`", name.replace('`', "``"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    Dependent,
    Independent,
    FixedEffect,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VariableDefinition {
    name: String,
}

impl VariableDefinition {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

impl TryFrom<Term> for VariableDefinition {
    type Error = ();

    fn try_from(term: Term) -> Result<Self, Self::Error> {
        match term.as_factor().map(|factor| &factor.kind) {
            Some(FactorKind::Variable(variable)) => Ok(variable.definition().clone()),
            _ => Err(()),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct VariableState {
    dtype: DataType,
}

impl Definition<VariableState> for VariableDefinition {
    type Input = Column;
    type Output = Column;
    type Error = TransformError;

    fn fit(&self, input: &Column) -> Result<VariableState, TransformError> {
        Ok(VariableState {
            dtype: input.dtype().clone(),
        })
    }

    fn validate(&self, state: &VariableState, input: &Column) -> Result<(), TransformError> {
        if input.dtype() != &state.dtype {
            return Err(TransformError::InputTypeMismatch {
                name: input.name().clone(),
                expected: state.dtype.to_string(),
                actual: input.dtype().to_string(),
            });
        }

        Ok(())
    }

    fn transform(&self, _state: &VariableState, input: &Column) -> Result<Column, TransformError> {
        Ok(input
            .clone()
            .with_name(render_column_name(&self.name).into()))
    }
}

#[derive(Clone, Debug)]
pub struct FixedEffect<'a> {
    pub(crate) group: &'a [Arc<Factor>],
    pub(crate) loadings: &'a [Arc<Factor>],
    pub(crate) intercept: bool,
}

impl FixedEffect<'_> {
    pub fn group(&self) -> &[Arc<Factor>] {
        self.group
    }

    pub fn loadings(&self) -> &[Arc<Factor>] {
        self.loadings
    }

    pub fn intercept(&self) -> bool {
        self.intercept
    }

    pub fn render(&self) -> String {
        let group = self
            .group
            .iter()
            .map(|factor| factor.render())
            .collect::<Vec<_>>()
            .join(":");

        if self.loadings.is_empty() {
            return group;
        }

        let loadings = self
            .loadings
            .iter()
            .map(|factor| factor.render())
            .collect::<Vec<_>>()
            .join(", ");

        if self.intercept {
            format!("{group}[{loadings}]")
        } else {
            format!("{group}[[{loadings}]]")
        }
    }
}

/// A fitted fixed effect with observation codes, evaluated loadings, and encoding
#[derive(Clone, Debug)]
pub struct FittedFixedEffect {
    term: Term,
    encoding: IntegerEncodingState,
    codes: Column,
    loadings: DataFrame,
}

impl FittedFixedEffect {
    pub fn term(&self) -> &Term {
        &self.term
    }

    pub fn effect(&self) -> FixedEffect<'_> {
        self.term
            .as_fixed_effect()
            .expect("a fitted fixed effect is built from a fixed-effect term")
    }

    pub fn codes(&self) -> &Column {
        &self.codes
    }

    pub fn loadings(&self) -> &DataFrame {
        &self.loadings
    }

    pub fn intercept(&self) -> bool {
        self.effect().intercept
    }

    pub fn encoding(&self) -> &IntegerEncodingState {
        &self.encoding
    }

    pub fn render(&self) -> String {
        self.effect().render()
    }
}

#[derive(Debug, PartialEq)]
pub struct Factor {
    pub(crate) kind: FactorKind,
}

#[derive(Debug, PartialEq)]
pub(crate) enum FactorKind {
    Literal(Scalar),
    Variable(Fit<VariableDefinition, VariableState>),
    Call {
        transform: Transform,
        arguments: Vec<Arc<Factor>>,
    },
}

impl From<&str> for Factor {
    fn from(value: &str) -> Self {
        Self {
            kind: FactorKind::Variable(Fit::Unfitted(VariableDefinition {
                name: value.to_owned(),
            })),
        }
    }
}

impl Factor {
    /// Builds a call in its canonical form
    pub(crate) fn from_call(transform: Transform, mut arguments: Vec<Arc<Factor>>) -> Self {
        if !transform.argument_count().accepts(arguments.len()) {
            // Flattening `add(add(x, z))` would hide that an argument is missing
        } else if transform.commutes() {
            arguments = arguments
                .iter()
                .flat_map(|argument| argument.flatten(&transform))
                .cloned()
                .collect();
            sort_factors(&mut arguments);
        } else if transform.associates_left() {
            arguments = [arguments[0].flatten(&transform), &arguments[1..]].concat();
        }
        Self {
            kind: FactorKind::Call {
                transform,
                arguments,
            },
        }
    }

    /// The arguments of a valid call of `transform`, or else the factor itself
    fn flatten(self: &Arc<Self>, transform: &Transform) -> &[Arc<Self>] {
        match self.call() {
            Some(call)
                if call.transform == transform
                    && transform.argument_count().accepts(call.inputs.len()) =>
            {
                call.inputs
            }
            _ => std::slice::from_ref(self),
        }
    }

    pub fn column(&self) -> Option<&str> {
        match &self.kind {
            FactorKind::Variable(variable) => Some(variable.definition().name()),
            _ => None,
        }
    }

    pub fn literal(&self) -> Option<&Scalar> {
        match &self.kind {
            FactorKind::Literal(value) => Some(value),
            _ => None,
        }
    }

    pub fn call(&self) -> Option<TransformCall<'_>> {
        match &self.kind {
            FactorKind::Call {
                transform,
                arguments,
            } => Some(TransformCall {
                transform,
                inputs: arguments,
            }),
            _ => None,
        }
    }

    fn is_categorical(&self) -> bool {
        matches!(
            self.kind,
            FactorKind::Call {
                transform: Transform::C(_),
                ..
            }
        )
    }

    pub(crate) fn as_categorical(&self) -> Option<(&Factor, &CategoricalState)> {
        let FactorKind::Call {
            transform: Transform::C(categorical),
            arguments,
        } = &self.kind
        else {
            return None;
        };
        Some((arguments.first()?, categorical.state()?))
    }

    fn is_constant(&self) -> bool {
        self.is_determined_by(&[])
    }

    pub(crate) fn is_determined_by(&self, factors: &[Arc<Factor>]) -> bool {
        factors.iter().any(|factor| factor.as_ref() == self)
            || match &self.kind {
                FactorKind::Literal(_) => true,
                FactorKind::Variable(_) => false,
                FactorKind::Call { arguments, .. } => arguments
                    .iter()
                    .all(|argument| argument.is_determined_by(factors)),
            }
    }

    fn column_metadata(
        self: &Arc<Self>,
        arguments: &[&FittedFactor],
    ) -> Result<Vec<ColumnMetadata>, FitError<TransformError>> {
        let (transform, keys) = match &self.kind {
            FactorKind::Literal(_) | FactorKind::Variable(_) => {
                return Ok(vec![ColumnMetadata {
                    name: self.render().into(),
                    contributions: vec![FactorContribution {
                        factor: Arc::clone(self),
                        key: ComponentKey::None,
                        position: 0,
                    }],
                }]);
            }
            FactorKind::Call {
                transform: Transform::Interaction(interaction),
                ..
            } => {
                let state = interaction.state().ok_or(FitError::NotFitted)?;
                let [left, right] = arguments else {
                    unreachable!("an interaction has two arguments");
                };
                // Interactions are column names joined by `:`
                return Ok(state
                    .argument_columns()
                    .map(|(left_position, right_position)| {
                        let left = &left.metadata[left_position];
                        let right = &right.metadata[right_position];
                        ColumnMetadata {
                            name: format!("{}:{}", left.name, right.name).into(),
                            contributions: left
                                .contributions
                                .iter()
                                .chain(&right.contributions)
                                .cloned()
                                .collect(),
                        }
                    })
                    .collect());
            }
            FactorKind::Call { transform, .. } => (transform, transform.components()?),
        };
        let names = arguments
            .iter()
            .flat_map(|argument| &argument.metadata)
            .map(|column| column.name.as_str())
            .collect::<Vec<_>>();
        Ok(keys
            .into_iter()
            .enumerate()
            .map(|(position, key)| ColumnMetadata {
                name: transform.column_name(&names, &key),
                contributions: vec![FactorContribution {
                    factor: Arc::clone(self),
                    key,
                    position,
                }],
            })
            .collect())
    }

    fn validate(&self) -> Result<(), ValidationError> {
        match &self.kind {
            FactorKind::Variable(_) | FactorKind::Literal(_) => Ok(()),
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let expected = transform.argument_count();

                if !expected.accepts(arguments.len()) {
                    return Err(ValidationError::InvalidArgumentCount {
                        call: self.render(),
                        expected,
                        actual: arguments.len(),
                    });
                }

                for argument in arguments {
                    argument.validate()?;
                    if let FactorKind::Call { transform, .. } = &argument.kind
                        && transform.expands()
                    {
                        return Err(ValidationError::InvalidTransformComposition);
                    }
                }

                Ok(())
            }
        }
    }

    /// Encodes a bare variable with a non-numeric column in `data` as `C(variable)`.
    fn lower(factor: &Arc<Self>, data: &DataFrame) -> Result<Arc<Self>, TransformError> {
        let FactorKind::Variable(variable) = &factor.kind else {
            return Ok(Arc::clone(factor));
        };
        let column = data.column(variable.definition().name())?;
        if !matches!(
            column.dtype(),
            DataType::String | DataType::Categorical(..) | DataType::Enum(..) | DataType::Boolean
        ) {
            return Ok(Arc::clone(factor));
        }

        Ok(Arc::new(Self {
            kind: FactorKind::Call {
                transform: Transform::C(Fit::Unfitted(CategoricalDefinition::new(None, None))),
                arguments: vec![Arc::clone(factor)],
            },
        }))
    }

    pub fn render(&self) -> String {
        self.render_with_key(&ComponentKey::None)
    }

    fn render_with_key(&self, key: &ComponentKey) -> String {
        match &self.kind {
            FactorKind::Variable(variable) => render_column_name(&variable.definition().name),
            FactorKind::Literal(value) => match value.as_any_value() {
                AnyValue::Int64(value) => format!("{value:?}"),
                AnyValue::Float64(value) => format!("{value:?}"),
                _ => unreachable!("formula arguments contain only numeric literals"),
            },
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let arguments = arguments
                    .iter()
                    .map(|argument| argument.render())
                    .collect::<Vec<_>>();
                let names = arguments.iter().map(String::as_str).collect::<Vec<_>>();
                transform.column_name(&names, key).to_string()
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TransformCall<'a> {
    transform: &'a Transform,
    inputs: &'a [Arc<Factor>],
}

impl<'a> TransformCall<'a> {
    pub fn name(&self) -> &'static str {
        self.transform.name()
    }

    pub fn inputs(&self) -> impl Iterator<Item = &'a Arc<Factor>> + 'a {
        self.inputs.iter()
    }

    pub fn parameters(&self) -> BTreeMap<&'static str, ParameterValue> {
        self.transform.parameters()
    }

    pub fn state(&self) -> Option<TransformState> {
        self.transform.state()
    }
}

#[derive(Clone, Debug)]
pub struct Term {
    kind: TermKind,
}

#[derive(Clone, Debug)]
enum TermKind {
    Intercept,
    Factor(Arc<Factor>),
    Interaction {
        factors: Vec<Arc<Factor>>,
        interaction: Arc<Factor>,
    },
}

// Terms store their factors sorted, so a:b equals b:a
impl PartialEq for Term {
    fn eq(&self, other: &Self) -> bool {
        self.factors() == other.factors()
    }
}

impl FromIterator<Arc<Factor>> for Term {
    fn from_iter<T: IntoIterator<Item = Arc<Factor>>>(factors: T) -> Self {
        let mut factors = collect_unique(factors);
        sort_factors(&mut factors);
        let kind = match factors.as_slice() {
            [] => TermKind::Intercept,
            [factor] => TermKind::Factor(Arc::clone(factor)),
            _ => TermKind::Interaction {
                interaction: interaction(&factors),
                factors,
            },
        };
        Self { kind }
    }
}

/// Sorts `factors` categorical first and then lexicographically by rendered string
fn sort_factors(factors: &mut [Arc<Factor>]) {
    factors.sort_by_cached_key(|factor| (!factor.is_categorical(), factor.render()));
}

/// The unfitted interaction of two or more `factors`
fn interaction(factors: &[Arc<Factor>]) -> Arc<Factor> {
    // The unfitted interaction of `left` and `right`
    let interact = |left: Arc<Factor>, right: Arc<Factor>| {
        Arc::new(Factor {
            kind: FactorKind::Call {
                transform: Transform::Interaction(Fit::Unfitted(InteractionDefinition)),
                arguments: vec![left, right],
            },
        })
    };
    // The categorical factors and the numeric factors are each reduced to their interaction, and
    // the categorical part is the left argument of the interaction of the two parts
    let (categorical, numeric): (Vec<_>, Vec<_>) = factors
        .iter()
        .cloned()
        .partition(|factor| factor.is_categorical());
    [categorical, numeric]
        .into_iter()
        .filter_map(|part| part.into_iter().reduce(interact))
        .reduce(interact)
        .expect("two or more factors have an interaction")
}

impl FromIterator<Factor> for Term {
    fn from_iter<T: IntoIterator<Item = Factor>>(factors: T) -> Self {
        factors.into_iter().map(Arc::new).collect()
    }
}

impl From<Factor> for Term {
    fn from(factor: Factor) -> Self {
        std::iter::once(factor).collect()
    }
}

impl Term {
    const INTERCEPT_COLUMN_NAME: &'static str = "1";

    fn fixed_effect(
        group: Vec<Arc<Factor>>,
        mut loadings: Vec<Arc<Factor>>,
        intercept: bool,
    ) -> Self {
        // Loadings are sorted like the factors of a term, so g[x, z] equals g[z, x]
        sort_factors(&mut loadings);
        let group = Arc::new(Factor {
            kind: FactorKind::Call {
                transform: Transform::F(Fit::Unfitted(IntegerEncodingDefinition)),
                arguments: group,
            },
        });

        Self::from(Factor {
            kind: FactorKind::Call {
                transform: Transform::G(GroupedTransform::new(intercept, loadings.len())),
                arguments: std::iter::once(group).chain(loadings).collect(),
            },
        })
    }

    pub fn as_fixed_effect(&self) -> Option<FixedEffect<'_>> {
        // A fixed-effect is defined by the composition of internal transforms G(F(...))
        let FactorKind::Call {
            transform: Transform::G(grouped),
            arguments,
        } = &self.as_factor()?.kind
        else {
            return None;
        };

        let (encoder, loadings) = arguments.as_slice().split_first()?;

        let FactorKind::Call {
            transform: Transform::F(_),
            arguments: group,
        } = &encoder.kind
        else {
            return None;
        };

        Some(FixedEffect {
            group,
            loadings,
            intercept: grouped.intercept(),
        })
    }

    /// Combines `self` and `other` if they are equal or fixed effects of the same group
    fn absorb(&self, other: &Self) -> Option<Self> {
        if self == other {
            return Some(self.clone());
        }
        match (self.as_fixed_effect(), other.as_fixed_effect()) {
            (Some(effect), Some(other)) if effect.group == other.group => {
                let loadings = effect.loadings.iter().chain(other.loadings.iter());
                Some(Self::fixed_effect(
                    effect.group.to_vec(),
                    collect_unique(loadings.cloned()),
                    effect.intercept || other.intercept,
                ))
            }
            _ => None,
        }
    }

    pub fn factors(&self) -> &[Arc<Factor>] {
        match &self.kind {
            TermKind::Intercept => &[],
            TermKind::Factor(factor) => std::slice::from_ref(factor),
            TermKind::Interaction { factors, .. } => factors,
        }
    }

    /// The source factor for a term's columns
    fn source(&self) -> Option<&Arc<Factor>> {
        match &self.kind {
            TermKind::Intercept => None,
            TermKind::Factor(factor) => Some(factor),
            TermKind::Interaction { interaction, .. } => Some(interaction),
        }
    }

    pub(crate) fn intercept() -> Self {
        Self {
            kind: TermKind::Intercept,
        }
    }

    pub(crate) fn as_factor(&self) -> Option<&Factor> {
        match &self.kind {
            TermKind::Factor(factor) => Some(factor),
            TermKind::Intercept | TermKind::Interaction { .. } => None,
        }
    }

    fn is_intercept(&self) -> bool {
        matches!(self.kind, TermKind::Intercept)
    }

    pub fn render(&self) -> String {
        if self.is_intercept() {
            return "1".to_owned();
        }

        self.factors()
            .iter()
            .map(|factor| factor.render())
            .collect::<Vec<_>>()
            .join(":")
    }

    fn interact(&self, right: &Term) -> Term {
        self.factors()
            .iter()
            .chain(right.factors())
            .cloned()
            .collect()
    }

    fn validate(&self) -> Result<(), ValidationError> {
        for factor in self.factors() {
            factor.validate()?;
            // A constant would duplicate the intercept
            if factor.is_constant() {
                return Err(ValidationError::ConstantFactor(factor.render()));
            }
        }
        Ok(())
    }

    fn lower(&self, data: &DataFrame) -> Result<Self, TransformError> {
        self.factors()
            .iter()
            .map(|factor| Factor::lower(factor, data))
            .collect()
    }

    fn assemble(
        &self,
        transformed: &mut [FittedFactor],
        data: &DataFrame,
        fitting: bool,
        requested: &dyn Fn(&str) -> bool,
    ) -> Result<FittedTerm, ModelError> {
        let source = self.source();
        if let Some(source) = source {
            let columns = lookup_factor(transformed, source, fitting)
                .metadata
                .iter()
                .enumerate()
                .filter(|(_, column)| requested(&column.name))
                .map(|(position, _)| position)
                .collect();
            build_factor(transformed, source, fitting, &columns)?;
        }
        let fitted = |factor: &Arc<Factor>| lookup_factor(transformed, factor, fitting);
        let kind = match &self.kind {
            TermKind::Intercept => TermKind::Intercept,
            TermKind::Factor(factor) => TermKind::Factor(Arc::clone(&fitted(factor).factor)),
            TermKind::Interaction {
                factors,
                interaction,
            } => TermKind::Interaction {
                factors: factors
                    .iter()
                    .map(|factor| Arc::clone(&fitted(factor).factor))
                    .collect(),
                interaction: Arc::clone(&fitted(interaction).factor),
            },
        };
        let columns = match source {
            Some(source) => fitted(source).columns(data.height()),
            // The intercept's column is a constant column
            None => MaterializedColumns::single_column(
                Column::new_scalar(
                    Self::INTERCEPT_COLUMN_NAME.into(),
                    Scalar::from(1.0_f64),
                    data.height(),
                )
                .into_frame(),
                ColumnMetadata::intercept(),
            ),
        };

        Ok(FittedTerm {
            term: Self { kind },
            columns,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Expression {
    terms: Vec<Term>,
    children: Vec<Formula>,
}

// Expression identity ignores term order.
// This comparison relies on expressions containing no duplicate terms.
impl PartialEq for Expression {
    fn eq(&self, other: &Self) -> bool {
        self.terms.len() == other.terms.len()
            && self.terms.iter().all(|term| other.terms.contains(term))
            && self.children == other.children
    }
}

impl FromIterator<Term> for Expression {
    fn from_iter<T: IntoIterator<Item = Term>>(terms: T) -> Self {
        Self::new(terms, Vec::new())
    }
}

impl From<Term> for Expression {
    fn from(term: Term) -> Self {
        Self::new(Vec::from([term]), Vec::new())
    }
}

impl Expression {
    pub(crate) fn new(terms: impl IntoIterator<Item = Term>, children: Vec<Formula>) -> Self {
        let mut merged = Vec::<Term>::new();
        for term in terms {
            let found = merged.iter_mut().find_map(|existing| {
                let combined = existing.absorb(&term)?;
                Some((existing, combined))
            });
            match found {
                Some((existing, combined)) => *existing = combined,
                None => merged.push(term),
            }
        }
        // Sort the intercept first
        merged.sort_by_key(|term| !term.is_intercept());
        Self {
            terms: merged,
            children,
        }
    }

    fn render(&self) -> String {
        self.terms
            .iter()
            .map(Term::render)
            .chain(self.children.iter().map(|child| {
                // Nested formulas always have a response
                let response = if child.expressions[&Role::Dependent].is_empty() {
                    "0 ~ "
                } else {
                    ""
                };
                format!("[{response}{child}]")
            }))
            .collect::<Vec<_>>()
            .join(" + ")
    }

    fn has_intercept(&self) -> bool {
        self.terms.iter().any(Term::is_intercept)
    }

    pub(crate) fn has_fixed_effect_intercept(&self) -> bool {
        self.terms.iter().any(|term| {
            term.as_fixed_effect()
                .is_some_and(|effect| effect.intercept)
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.terms.is_empty() && self.children.is_empty()
    }

    pub(crate) fn without_intercept(self) -> Self {
        self.subtract(Term::intercept())
    }

    fn validate(&self) -> Result<(), ValidationError> {
        for term in &self.terms {
            term.validate()?;
        }

        for child in &self.children {
            child.validate()?;
        }

        Ok(())
    }

    /// A bare non-numeric column `x` is lowered into `C(x)` if its dtype is compatible
    fn lower(&self, data: &DataFrame) -> Result<Self, TransformError> {
        let terms = self
            .terms
            .iter()
            .map(|term| term.lower(data))
            .collect::<Result<Vec<_>, _>>()?;
        let children = self
            .children
            .iter()
            .map(|child| child.lower(data))
            .collect::<Result<_, _>>()?;

        Ok(Self::new(terms, children))
    }

    pub(crate) fn add(self, other: impl Into<Self>) -> Self {
        let other = other.into();
        Self::new(
            self.terms.into_iter().chain(other.terms),
            self.children.into_iter().chain(other.children).collect(),
        )
    }
    pub(crate) fn subtract(mut self, other: impl Into<Self>) -> Self {
        let other = other.into();
        self.terms.retain(|term| !other.terms.contains(term));
        self.children
            .retain(|child| !other.children.contains(child));
        self
    }
    pub(crate) fn interact(&self, other: &Self) -> Self {
        Self::new(
            self.terms
                .iter()
                .flat_map(|left| other.terms.iter().map(move |right| left.interact(right))),
            Vec::new(),
        )
    }
    pub(crate) fn interact_fully(self, other: Self) -> Self {
        let interactions = self.interact(&other);
        self.add(other).add(interactions)
    }
    pub(crate) fn power(self, exponent: u32) -> Self {
        // Formula interactions are idempotent, so cap exponent at number of terms
        let exponent = (exponent as usize).min(self.terms.len());
        (1..exponent).fold(self.clone(), |power, _| power.interact_fully(self.clone()))
    }

    pub(crate) fn nest(self, other: Self) -> Self {
        let factors = self
            .terms
            .iter()
            .flat_map(|term| term.factors().iter().cloned())
            .collect::<Term>();

        let combined = Self::new(
            if self.terms.is_empty() {
                vec![]
            } else {
                vec![factors]
            },
            Vec::new(),
        );
        let interactions = combined.interact(&other);
        self.add(interactions)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Formula {
    pub(crate) expressions: BTreeMap<Role, Expression>,
}

impl Formula {
    pub fn terms(&self, role: Role) -> &[Term] {
        self.expressions
            .get(&role)
            .map_or(&[], |expression| &expression.terms)
    }

    pub fn children(&self, role: Role) -> &[Formula] {
        self.expressions
            .get(&role)
            .map_or(&[], |expression| &expression.children)
    }

    pub fn fixed_effects(&self) -> impl Iterator<Item = FixedEffect<'_>> {
        self.terms(Role::FixedEffect)
            .iter()
            .filter_map(Term::as_fixed_effect)
    }

    pub(crate) fn validate(&self) -> Result<(), ValidationError> {
        self.expressions
            .iter()
            .try_for_each(|(_, expression)| expression.validate())
    }

    fn reject_duplicate_terms(&self) -> Result<(), ValidationError> {
        let expressions = self.expressions.iter().collect::<Vec<_>>();
        for (index, &(&first, expression)) in expressions.iter().enumerate() {
            for &(&second, other) in &expressions[index + 1..] {
                if let Some(term) = expression
                    .terms
                    .iter()
                    .find(|term| other.terms.contains(term))
                {
                    return Err(ValidationError::DuplicateTerm {
                        term: term.render(),
                        roles: [first, second],
                    });
                }
            }
        }
        // Each multi-stage child is a separate formula
        self.expressions
            .values()
            .flat_map(|expression| &expression.children)
            .try_for_each(Formula::reject_duplicate_terms)
    }

    fn lower(&self, data: &DataFrame) -> Result<Self, TransformError> {
        let expressions = self
            .expressions
            .iter()
            .map(|(&role, expression)| Ok((role, expression.lower(data)?)))
            .collect::<Result<_, TransformError>>()?;

        Ok(Self { expressions })
    }

    pub(crate) fn assemble(
        &self,
        factors: &mut [FittedFactor],
        data: &DataFrame,
        selection: &ColumnSelection,
    ) -> Result<FittedFormula, ModelError> {
        let fixed_effects = self.fixed_effects().collect::<Vec<_>>();
        let expressions = self
            .expressions
            .iter()
            .map(|(&role, expression)| {
                let intercept = ColumnMetadata::intercept();
                let columns = expression.terms.iter().flat_map(|term| {
                    let metadata = match term.source() {
                        Some(source) => &lookup_factor(factors, source, true).metadata,
                        None => std::slice::from_ref(&intercept),
                    };
                    metadata.iter().map(move |column| (term, column))
                });
                let kept = match role {
                    Role::Independent => selection.select(columns, &fixed_effects),
                    Role::Dependent | Role::FixedEffect => selection.select(columns, &[]),
                };
                let fitted = expression
                    .terms
                    .iter()
                    .map(|term| {
                        let term =
                            term.assemble(factors, data, true, &|name| kept.contains(name))?;
                        Ok(term
                            .select(term.column_names().filter(|name| kept.contains(*name)))
                            .map_err(TransformError::from)?)
                    })
                    .collect::<Result<Vec<_>, ModelError>>()?;
                let children = expression
                    .children
                    .iter()
                    .map(|child| child.assemble(factors, data, selection))
                    .collect::<Result<Vec<_>, ModelError>>()?;
                let expression =
                    FittedExpression::new(data.height(), fitted, FittedFormulas::new(children))
                        .map_err(TransformError::from)?;
                Ok((role, expression))
            })
            .collect::<Result<BTreeMap<_, _>, ModelError>>()?;

        Ok(FittedFormula::new(self.clone(), expressions, *selection))
    }

    fn collect_terms<'a>(&'a self, output: &mut Vec<&'a Term>) {
        for expression in self.expressions.values() {
            output.extend(&expression.terms);
        }
        for expression in self.expressions.values() {
            for child in &expression.children {
                child.collect_terms(output);
            }
        }
    }

    pub(crate) fn all_terms(&self) -> Vec<&Term> {
        let mut terms = Vec::new();
        self.collect_terms(&mut terms);
        terms
    }
}

impl std::fmt::Display for Formula {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let dependent = &self.expressions[&Role::Dependent];
        let independent = &self.expressions[&Role::Independent];
        let fixed_effects = &self.expressions[&Role::FixedEffect];

        // A formula without a response is written as its right-hand side
        if !dependent.is_empty() {
            write!(f, "{} {FORMULA_SEPARATOR} ", dependent.render())?;
        }
        write!(f, "{}", independent.render())?;

        if independent.is_empty() {
            write!(f, "-1")?;
        } else if !independent.has_intercept() {
            write!(f, " - 1")?;
        }

        if !fixed_effects.is_empty() {
            write!(
                f,
                " {PIPE_SEPARATOR} {}",
                render_fixed_effects(fixed_effects)
            )?;
        }

        Ok(())
    }
}

#[derive(Debug, PartialEq)]
pub struct Formulas {
    formulas: Vec<Formula>,
}

impl Formulas {
    pub(crate) fn new(formulas: Vec<Formula>) -> Self {
        Self { formulas }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Formula> {
        self.formulas.iter()
    }

    pub fn len(&self) -> usize {
        self.formulas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.formulas.is_empty()
    }

    pub fn get_by_str<'a>(&self, source: &'a str) -> ParseResult<'a, Option<&Formula>> {
        let query = parse_one(source)?;
        Ok(self.iter().find(|formula| **formula == query))
    }

    pub fn fit(
        &self,
        data: &DataFrame,
        selection: ColumnSelection,
    ) -> Result<FittedFormulas, ModelError> {
        for formula in &self.formulas {
            formula.validate()?;
        }
        // Lower bare non-numeric columns to categoricals
        let lowered = self
            .formulas
            .iter()
            .map(|formula| formula.lower(data))
            .collect::<Result<Vec<_>, _>>()?;
        for formula in &lowered {
            formula.reject_duplicate_terms()?;
        }
        let terms = lowered
            .iter()
            .flat_map(Formula::all_terms)
            .collect::<Vec<_>>();

        let data = nullify_invalid_inputs(&terms, data)?;
        // Fit factors once across every formula
        let mut factors = fit_term_factors(&terms, &data)?;

        let entries = lowered
            .iter()
            .map(|formula| formula.assemble(&mut factors, &data, &selection))
            .collect::<Result<Vec<_>, ModelError>>()?;

        Ok(FittedFormulas::new(entries))
    }
}

pub(crate) fn parse_one(source: &str) -> ParseResult<'_, Formula> {
    let mut formulas = crate::parse(source)?;
    if formulas.len() == 1 {
        return Ok(formulas.formulas.pop().expect("exactly one formula"));
    }

    fail::<_, _, ContextError>
        .context(StrContext::Expected(StrContextValue::Description(
            "exactly one formula",
        )))
        .parse(source)
}

impl FromIterator<Formula> for Formulas {
    fn from_iter<T: IntoIterator<Item = Formula>>(formulas: T) -> Self {
        Self::new(formulas.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a Formulas {
    type Item = &'a Formula;
    type IntoIter = std::slice::Iter<'a, Formula>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Debug)]
pub enum ValidationError {
    InvalidArgumentCount {
        call: String,
        expected: ArgumentCount,
        actual: usize,
    },
    InvalidTransformComposition,
    ConstantFactor(String),
    /// A term that occurs in two roles of one formula
    DuplicateTerm {
        term: String,
        roles: [Role; 2],
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ComponentKey {
    None,
    Scalar(Scalar),
    Tuple(Vec<ComponentKey>),
}

#[derive(Clone, Debug)]
pub(crate) struct ColumnMetadata {
    pub(crate) name: PlSmallStr,
    contributions: Vec<FactorContribution>,
}

#[derive(Clone, Debug)]
pub struct FactorContribution {
    factor: Arc<Factor>,
    key: ComponentKey,
    /// The position of this contribution in the factor's fitted columns.
    position: usize,
}

impl FactorContribution {
    pub fn factor(&self) -> &Arc<Factor> {
        &self.factor
    }

    pub fn key(&self) -> &ComponentKey {
        &self.key
    }

    pub fn render(&self) -> String {
        self.factor.render_with_key(&self.key)
    }
}

impl ColumnMetadata {
    fn intercept() -> Self {
        Self {
            name: Term::INTERCEPT_COLUMN_NAME.into(),
            contributions: Vec::new(),
        }
    }

    pub(crate) fn contributions_with_positions(
        &self,
    ) -> impl Iterator<Item = (&Arc<Factor>, &ComponentKey, usize)> {
        self.contributions
            .iter()
            .map(|column| (&column.factor, &column.key, column.position))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MaterializedColumns<M> {
    frame: DataFrame,
    metadata: Vec<M>,
}

impl<M> MaterializedColumns<M> {
    pub(crate) fn frame(&self) -> &DataFrame {
        &self.frame
    }

    pub(crate) fn new(frame: DataFrame, metadata: Vec<M>) -> Self {
        assert_eq!(
            frame.width(),
            metadata.len(),
            "each materialized column must have metadata",
        );

        Self { frame, metadata }
    }

    pub(crate) fn single_column(frame: DataFrame, metadata: M) -> Self {
        Self::new(frame, vec![metadata])
    }

    fn iter(&self) -> impl Iterator<Item = (&Column, &M)> {
        self.frame.columns().iter().zip(&self.metadata)
    }
}

pub(crate) struct FittedFactor {
    factor: Arc<Factor>,
    output: FactorData,
    metadata: Vec<ColumnMetadata>,
}

impl FittedFactor {
    /// Indicate requested but unbuilt factors
    fn unbuilt(&self, requested: &BTreeSet<usize>) -> BTreeSet<usize> {
        requested
            .iter()
            .copied()
            .filter(|&position| self.output.columns()[position].is_none())
            .collect()
    }

    /// Builds the indicators or products in `columns`
    fn build(
        &mut self,
        factors: &[FittedFactor],
        columns: &BTreeSet<usize>,
    ) -> Result<(), ModelError> {
        let frame = match (self.output.codes(), &self.factor.kind) {
            (Some(codes), _) => call_result(&self.factor, codes.indicators(columns))?,
            (
                None,
                FactorKind::Call {
                    transform: Transform::Interaction(interaction),
                    arguments,
                },
            ) => {
                let inputs = arguments
                    .iter()
                    .map(|argument| &lookup_factor(factors, argument, false).output)
                    .collect::<Vec<_>>();
                call_result(&self.factor, interaction.build_products(&inputs, columns))?
            }
            // Fitting or transforming any other factor gives its columns
            (None, _) => return Ok(()),
        };
        for (&position, column) in columns.iter().zip(frame.into_columns()) {
            let name = self.metadata[position].name.clone();
            self.output.set_column(position, column.with_name(name));
        }
        Ok(())
    }

    fn new(
        factor: Arc<Factor>,
        arguments: &[&FittedFactor],
        output: FactorData,
    ) -> Result<Self, ModelError> {
        let metadata = factor.column_metadata(arguments)?;
        assert_eq!(
            output.width(),
            metadata.len(),
            "a factor has one name for each of its columns",
        );
        let names = metadata.iter().map(|column| column.name.clone());
        Ok(Self {
            factor,
            output: output.with_names(names),
            metadata,
        })
    }

    fn columns(&self, height: usize) -> MaterializedColumns<ColumnMetadata> {
        let (columns, metadata) = self
            .output
            .columns()
            .iter()
            .zip(&self.metadata)
            .filter_map(|(column, metadata)| Some((column.clone()?, metadata.clone())))
            .unzip();
        let frame = DataFrame::new(height, columns)
            .expect("a factor's columns have distinct names and the data's height");
        MaterializedColumns::new(frame, metadata)
    }
}

#[derive(Clone, Debug)]
pub struct FittedTerm {
    term: Term,
    columns: MaterializedColumns<ColumnMetadata>,
}

impl FittedTerm {
    pub fn factors(&self) -> &[Arc<Factor>] {
        self.term.factors()
    }

    pub fn term(&self) -> &Term {
        &self.term
    }

    fn column_names(&self) -> impl Iterator<Item = &str> {
        self.columns
            .metadata
            .iter()
            .map(|column| column.name.as_str())
    }

    fn select<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> PolarsResult<Self> {
        let (columns, metadata): (Vec<_>, Vec<_>) = names
            .into_iter()
            .map(|name| {
                let (data, metadata) = lookup_column(&self.columns, name);
                (data.clone(), metadata.clone())
            })
            .unzip();
        let frame = DataFrame::new(self.columns.frame().height(), columns)?;

        Ok(Self {
            term: self.term.clone(),
            columns: MaterializedColumns::new(frame, metadata),
        })
    }

    pub fn columns(&self) -> impl Iterator<Item = FormulaColumn<'_>> {
        self.columns
            .iter()
            .map(move |(data, metadata)| FormulaColumn {
                data,
                term: &self.term,
                metadata,
            })
    }

    pub fn as_fixed_effect(&self) -> Option<FittedFixedEffect> {
        let grouped = self.term.as_factor()?.call()?;
        let encoder = grouped.inputs().next()?.call()?;
        // Get specialized IntegerEncodingState instead of generic TransformState
        let Transform::F(integer) = encoder.transform else {
            return None;
        };
        let encoding = integer.state()?.clone();

        let frame = self.columns.frame();
        let (codes, loadings) = frame.columns().split_first()?;
        let loadings = DataFrame::new(frame.height(), loadings.to_vec())
            .expect("loading columns retain the fitted frame's height and unique names");

        Some(FittedFixedEffect {
            term: self.term.clone(),
            encoding,
            codes: codes.clone(),
            loadings,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FittedExpression {
    terms: Vec<FittedTerm>,
    frame: DataFrame,
    children: FittedFormulas,
}

impl FittedExpression {
    fn new(height: usize, terms: Vec<FittedTerm>, children: FittedFormulas) -> PolarsResult<Self> {
        let columns = terms
            .iter()
            .flat_map(|term| term.columns.frame().columns().iter().cloned())
            .collect();
        let frame = DataFrame::new(height, columns)?;

        Ok(Self {
            terms,
            frame,
            children,
        })
    }

    pub(crate) fn columns(&self) -> impl Iterator<Item = FormulaColumn<'_>> {
        self.terms.iter().flat_map(FittedTerm::columns)
    }

    pub(crate) fn terms(&self) -> &[FittedTerm] {
        &self.terms
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.terms.is_empty() && self.children.is_empty()
    }

    pub(crate) fn frame(&self) -> &DataFrame {
        &self.frame
    }

    pub(crate) fn children(&self) -> &FittedFormulas {
        &self.children
    }

    pub(crate) fn assemble(
        &self,
        factors: &mut [FittedFactor],
        data: &DataFrame,
    ) -> Result<Self, ModelError> {
        let terms = self
            .terms
            .iter()
            .map(|term| {
                let names = term.column_names().collect::<BTreeSet<_>>();
                let transformed = term
                    .term
                    .assemble(factors, data, false, &|name| names.contains(name))?;
                Ok(transformed
                    .select(term.column_names())
                    .map_err(TransformError::from)?)
            })
            .collect::<Result<Vec<_>, ModelError>>()?;

        let children = self
            .children
            .iter()
            .map(|child| child.assemble(factors, data))
            .collect::<Result<Vec<_>, ModelError>>()?;

        Ok(
            Self::new(data.height(), terms, FittedFormulas::new(children))
                .map_err(TransformError::from)?,
        )
    }

    pub(crate) fn select_terms(&self, query: &Expression) -> Result<Self, SelectionError> {
        for term in &query.terms {
            if !self.terms.iter().any(|fitted| &fitted.term == term) {
                return Err(SelectionError::MissingTerm(term.render()));
            }
        }

        let terms = self
            .terms
            .iter()
            .filter(|term| query.terms.contains(&term.term))
            .cloned()
            .collect::<Vec<_>>();

        Self::new(self.frame.height(), terms, FittedFormulas::new(Vec::new()))
            .map_err(SelectionError::Frame)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FormulaColumn<'a> {
    data: &'a Column,
    term: &'a Term,
    metadata: &'a ColumnMetadata,
}

impl<'a> FormulaColumn<'a> {
    pub fn data(&self) -> &'a Column {
        self.data
    }

    pub fn term(&self) -> &'a Term {
        self.term
    }

    pub fn contributions(&self) -> impl Iterator<Item = &'a FactorContribution> + 'a {
        self.metadata.contributions.iter()
    }
}

fn fit_and_transform_factors(
    scheduled: &[Arc<Factor>],
    data: &DataFrame,
) -> Result<Vec<FittedFactor>, ModelError> {
    let mut transformed = Vec::with_capacity(scheduled.len());

    for factor in scheduled {
        let fitted = match &factor.kind {
            FactorKind::Literal(value) => {
                let column =
                    Column::new_scalar(factor.render().into(), value.clone(), data.height());
                FittedFactor::new(Arc::clone(factor), &[], column.into())?
            }
            FactorKind::Variable(variable) => {
                let column = data
                    .column(&variable.definition().name)
                    .map_err(TransformError::from)?;
                let (variable, column) = variable.fit_transform(column)?;
                let factor = Arc::new(Factor {
                    kind: FactorKind::Variable(variable),
                });
                FittedFactor::new(factor, &[], column.into())?
            }
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let arguments = arguments
                    .iter()
                    .map(|argument| lookup_factor(&transformed, argument, true))
                    .collect::<Vec<_>>();
                let inputs = arguments
                    .iter()
                    .map(|argument| &argument.output)
                    .collect::<Vec<_>>();
                let (transform, output) = call_result(factor, transform.fit_transform(&inputs))?;
                let factor = Arc::new(Factor {
                    kind: FactorKind::Call {
                        transform,
                        arguments: arguments
                            .iter()
                            .map(|argument| Arc::clone(&argument.factor))
                            .collect(),
                    },
                });
                FittedFactor::new(factor, &arguments, output)?
            }
        };
        transformed.push(fitted);
    }
    Ok(transformed)
}

/// Saves the fitted state of each factor in `terms`, in the order `restore_factors` reads them
pub(crate) fn save_factors(terms: &[&Term], output: &mut Vec<u8>) -> Result<(), ModelError> {
    for factor in schedule_factors(terms, true) {
        match &factor.kind {
            FactorKind::Literal(_) => {}
            FactorKind::Variable(variable) => variable.save(output)?,
            FactorKind::Call { transform, .. } => transform.save(output)?,
        }
    }
    Ok(())
}

/// Restores the fitted state of each factor in `terms` and evaluates them on data without rows
pub(crate) fn restore_factors(
    terms: &[&Term],
    input: &mut &[u8],
) -> Result<(Vec<FittedFactor>, DataFrame), ModelError> {
    let mut factors = Vec::<Arc<Factor>>::new();
    let mut columns = Vec::new();
    for factor in schedule_factors(terms, true) {
        let kind = match &factor.kind {
            FactorKind::Literal(value) => FactorKind::Literal(value.clone()),
            FactorKind::Variable(variable) => {
                let variable = variable.restore(input)?;
                let state = variable.state().expect("a restored variable is fitted");
                let name = variable.definition().name();
                columns.push(Column::new_empty(name.into(), &state.dtype));
                FactorKind::Variable(variable)
            }
            FactorKind::Call {
                transform,
                arguments,
            } => FactorKind::Call {
                transform: transform.restore(input)?,
                arguments: arguments
                    .iter()
                    .map(|argument| {
                        let factor = factors.iter().find(|factor| *factor == argument);
                        Arc::clone(factor.expect("arguments are scheduled before their call"))
                    })
                    .collect(),
            },
        };
        factors.push(Arc::new(Factor { kind }));
    }
    let data = DataFrame::new(0, columns).map_err(TransformError::from)?;
    let factors = transform_factors(&factors, &data)?;
    Ok((factors, data))
}

fn build_factor(
    scheduled: &mut [FittedFactor],
    factor: &Arc<Factor>,
    fitting: bool,
    requested: &BTreeSet<usize>,
) -> Result<(), ModelError> {
    let position = scheduled
        .iter()
        .position(|entry| same_factor(&entry.factor, factor, fitting))
        .expect("factor must be transformed before its consumer");
    let (earlier, rest) = scheduled.split_at_mut(position);
    let fitted = &mut rest[0];
    let columns = fitted.unbuilt(requested);
    if columns.is_empty() {
        return Ok(());
    }
    // Only mixed interactions read their arguments' columns
    if let FactorKind::Call {
        transform: Transform::Interaction(interaction),
        arguments,
    } = &fitted.factor.kind
        && let Some(state @ InteractionState::Mixed { .. }) = interaction.state()
    {
        let (left, right): (BTreeSet<_>, BTreeSet<_>) = state
            .argument_columns()
            .enumerate()
            .filter(|(position, _)| columns.contains(position))
            .map(|(_, pair)| pair)
            .unzip();
        for (argument, columns) in arguments.iter().zip([left, right]) {
            build_factor(earlier, argument, false, &columns)?;
        }
    }
    fitted.build(earlier, &columns)
}

fn call_result<T>(factor: &Factor, result: Result<T, impl Display>) -> Result<T, ModelError> {
    result.map_err(|error| ModelError::TransformCall(format!("{}: {error}", factor.render())))
}

fn transform_factors(
    scheduled: &[Arc<Factor>],
    data: &DataFrame,
) -> Result<Vec<FittedFactor>, ModelError> {
    let mut transformed = Vec::with_capacity(scheduled.len());

    for factor in scheduled {
        let (arguments, output) = match &factor.kind {
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let arguments = arguments
                    .iter()
                    .map(|argument| lookup_factor(&transformed, argument, false))
                    .collect::<Vec<_>>();
                let inputs = arguments
                    .iter()
                    .map(|argument| &argument.output)
                    .collect::<Vec<_>>();
                let output = call_result(factor, transform.transform(&inputs))?;
                (arguments, output)
            }
            FactorKind::Literal(value) => {
                let column =
                    Column::new_scalar(factor.render().into(), value.clone(), data.height());
                (Vec::new(), column.into())
            }
            FactorKind::Variable(variable) => {
                let column = data
                    .column(&variable.definition().name)
                    .map_err(TransformError::from)?;
                (Vec::new(), variable.transform(column)?.into())
            }
        };
        transformed.push(FittedFactor::new(Arc::clone(factor), &arguments, output)?);
    }
    Ok(transformed)
}

fn schedule_factors(terms: &[&Term], fitting: bool) -> Vec<Arc<Factor>> {
    fn schedule(factor: &Arc<Factor>, scheduled: &mut Vec<Arc<Factor>>, fitting: bool) {
        // Skip a factor that is already scheduled.
        if scheduled
            .iter()
            .any(|entry| same_factor(entry, factor, fitting))
        {
            return;
        }
        // Traverse arguments of factor call recursively.
        if let FactorKind::Call { arguments, .. } = &factor.kind {
            for argument in arguments {
                schedule(argument, scheduled, fitting);
            }
        }
        // At this point, arguments have been scheduled before the parent factor.
        scheduled.push(Arc::clone(factor));
    }

    let mut scheduled = Vec::new();
    for term in terms {
        // Scheduling a term's source also schedules its factors
        if let Some(source) = term.source() {
            schedule(source, &mut scheduled, fitting);
        }
    }

    scheduled
}

pub(crate) fn transform_term_factors(
    terms: &[&Term],
    data: &DataFrame,
) -> Result<Vec<FittedFactor>, ModelError> {
    let factors = transform_factors(&schedule_factors(terms, false), data)?;
    let valid_inputs = input_columns(terms, data)
        .and_then(|inputs| input_validity(terms, &inputs))
        .map_err(TransformError::from)?;
    let valid_factors = factor_validity(terms, &factors, false)?;
    let validity = combine_validities_and(valid_inputs.as_ref(), valid_factors.as_ref());

    Ok(nullify_factors(factors, validity))
}

fn factor_validity(
    terms: &[&Term],
    factors: &[FittedFactor],
    fitting: bool,
) -> Result<Option<Bitmap>, TransformError> {
    let mut seen = HashSet::new();
    let columns = terms
        .iter()
        .flat_map(|term| term.factors())
        // `input_validity` checks the variables
        .filter(|factor| !matches!(factor.kind, FactorKind::Variable(_)))
        .map(|factor| &lookup_factor(factors, factor, fitting).output)
        .filter(|output| output.codes().is_none())
        .flat_map(|output| output.frame().into_columns())
        .filter(|column| seen.insert(column.name().clone()))
        .collect();
    let valid_columns = frame_validity(&DataFrame::new_infer_height(columns)?, |_| false)?;
    let valid_codes = factors
        .iter()
        .filter_map(|factor| factor.output.codes())
        .filter_map(|codes| codes.codes().rechunk_validity());

    Ok(valid_columns
        .into_iter()
        .chain(valid_codes)
        .reduce(|left, right| &left & &right))
}

fn nullify_factors(mut factors: Vec<FittedFactor>, validity: Option<Bitmap>) -> Vec<FittedFactor> {
    if let Some(valid) = validity.filter(|valid| valid.unset_bits() > 0) {
        for factor in &mut factors {
            factor.output.nullify_rows(&valid);
        }
    }
    factors
}

pub(crate) fn nullify_invalid_inputs<'a>(
    terms: &[&Term],
    data: &'a DataFrame,
) -> Result<Cow<'a, DataFrame>, TransformError> {
    let inputs = input_columns(terms, data)?;
    let Some(valid) = input_validity(terms, &inputs)? else {
        return Ok(Cow::Borrowed(data));
    };
    let columns = inputs
        .columns()
        .iter()
        .map(|column| {
            let series = column.as_materialized_series();
            series.with_validity(Some(valid.clone())).into_column()
        })
        .collect();

    Ok(Cow::Owned(DataFrame::new(data.height(), columns)?))
}

fn input_columns(terms: &[&Term], data: &DataFrame) -> PolarsResult<DataFrame> {
    let names = schedule_factors(terms, false)
        .iter()
        .filter_map(|factor| factor.column().map(PlSmallStr::from))
        .collect::<BTreeSet<_>>();
    data.select(names)
}

fn input_validity(terms: &[&Term], inputs: &DataFrame) -> PolarsResult<Option<Bitmap>> {
    let scheduled = schedule_factors(terms, false);
    let arguments = scheduled
        .iter()
        .filter_map(|factor| factor.call())
        .filter(|call| !call.transform.reads_arguments_as_labels())
        .flat_map(|call| call.inputs);
    // Inputs whose values are numeric
    let numeric = terms
        .iter()
        .filter_map(|term| term.source())
        .chain(arguments)
        .filter_map(|factor| factor.column())
        .collect::<BTreeSet<_>>();
    frame_validity(inputs, |name| !numeric.contains(name))
}

fn frame_validity(
    frame: &DataFrame,
    allows_infinite: impl Fn(&str) -> bool,
) -> PolarsResult<Option<Bitmap>> {
    // Parallelize validity checks across columns using Polars
    let checks = frame
        .columns()
        .iter()
        .map(|column| {
            let name = column.name().clone();
            let infinite = allows_infinite(&name);
            column_validity(name, infinite)
        })
        .collect::<Vec<_>>();
    let validity = frame
        .clone()
        .lazy()
        .select(checks)
        .collect()?
        .columns()
        .iter()
        .map(|column| {
            Ok(column
                .bool()?
                .rechunk()
                .downcast_as_array()
                .values()
                .clone())
        })
        .collect::<PolarsResult<Vec<_>>>()?
        .into_iter()
        .reduce(|left, right| &left & &right)
        .filter(|valid| valid.unset_bits() > 0);

    Ok(validity)
}

pub(crate) fn column_validity(name: PlSmallStr, infinite: bool) -> Expr {
    Expr::Column(name).map(
        move |column| {
            let values = if column.dtype().is_float() {
                Some(float_validity(&column, infinite)?)
            } else {
                None
            };
            let valid = combine_validities_and(column.rechunk_validity().as_ref(), values.as_ref())
                .unwrap_or_else(|| Bitmap::new_with_value(true, column.len()));
            Ok(BooleanChunked::from_bitmap(column.name().clone(), valid).into_column())
        },
        |_, field| Ok(Field::new(field.name().clone(), DataType::Boolean)),
    )
}

fn float_validity(column: &Column, infinite: bool) -> PolarsResult<Bitmap> {
    let values = column
        .cast(&DataType::Float64)?
        .as_materialized_series()
        .f64()?
        .rechunk()
        .downcast_as_array()
        .values()
        .clone();
    // TODO: Use Polars' `is_finite` once a release includes https://github.com/pola-rs/polars/pull/31168
    // Branch outside the loop, so that each loop vectorizes
    let valid = if infinite {
        Bitmap::from_trusted_len_iter(values.iter().map(|value| !value.is_nan()))
    } else {
        Bitmap::from_trusted_len_iter(values.iter().map(|value| value.is_finite()))
    };
    Ok(valid)
}

fn fit_term_factors(terms: &[&Term], data: &DataFrame) -> Result<Vec<FittedFactor>, ModelError> {
    // Lowering encodes each bare variable of a term whose column is a string, categorical, enum or
    // Boolean as `C`, so the remaining ones must be numeric. Transforming needs no check, since a
    // fitted variable rejects any dtype other than the one it was fitted with
    for factor in terms.iter().flat_map(|term| term.factors()) {
        if let FactorKind::Variable(variable) = &factor.kind {
            let name = variable.definition().name();
            let column = data.column(name).map_err(TransformError::from)?;
            validate_numeric_field(&Field::new(
                render_column_name(name).into(),
                column.dtype().clone(),
            ))?;
        }
    }
    let scheduled = schedule_factors(terms, true);
    let factors = fit_and_transform_factors(&scheduled, data)?;
    let validity = factor_validity(terms, &factors, true)?;

    Ok(nullify_factors(factors, validity))
}

/// Whether `left` and `right` are the same factor:
/// If `fitting` then compare structurally, otherwise by identity to distinguish fitted state
fn same_factor(left: &Arc<Factor>, right: &Arc<Factor>, fitting: bool) -> bool {
    if fitting {
        left == right
    } else {
        Arc::ptr_eq(left, right)
    }
}

fn lookup_factor<'a>(
    transformed: &'a [FittedFactor],
    factor: &Arc<Factor>,
    fitting: bool,
) -> &'a FittedFactor {
    transformed
        .iter()
        .find(|entry| same_factor(&entry.factor, factor, fitting))
        .expect("factor must be transformed before its consumer")
}

fn lookup_column<'a>(
    columns: &'a MaterializedColumns<ColumnMetadata>,
    name: &str,
) -> (&'a Column, &'a ColumnMetadata) {
    let index = columns
        .frame()
        .get_column_index(name)
        .expect("every selected column must be a candidate column");

    (&columns.frame().columns()[index], &columns.metadata[index])
}

#[derive(Clone, Debug)]
pub(crate) struct VaryingSlopes {
    pub(crate) intercept: bool,
    pub(crate) first: Arc<Factor>,
    pub(crate) rest: Vec<Arc<Factor>>,
}

impl VaryingSlopes {
    pub(crate) fn loadings(&self) -> impl Iterator<Item = &Arc<Factor>> {
        std::iter::once(&self.first).chain(self.rest.iter())
    }
}

pub(crate) fn encode_fixed_effects(
    expression: Expression,
    slopes: Option<&VaryingSlopes>,
) -> Expression {
    let intercept = slopes.is_none_or(|slopes| slopes.intercept);
    let loadings = collect_unique(
        slopes
            .into_iter()
            .flat_map(VaryingSlopes::loadings)
            .cloned(),
    );

    Expression::new(
        expression
            .terms
            .into_iter()
            .filter(|term| !term.is_intercept())
            .map(|term| Term::fixed_effect(term.factors().to_vec(), loadings.clone(), intercept)),
        expression.children,
    )
}

fn render_fixed_effects(expression: &Expression) -> String {
    expression
        .terms
        .iter()
        .map(|term| {
            term.as_fixed_effect()
                .expect("fixed-effect terms use G with an encoded group and optional loadings")
                .render()
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgumentCount {
                call,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "{call}: invalid argument count: expected {expected}, received {actual}",
                )
            }
            Self::InvalidTransformComposition => {
                f.write_str("an expanding transform cannot be used as a transform argument")
            }
            Self::ConstantFactor(factor) => {
                write!(f, "{factor} is constant, use the intercept `1` instead")
            }
            Self::DuplicateTerm {
                term,
                roles: [first, second],
            } => write!(
                f,
                "term {term} occurs in both roles {first:?} and {second:?}"
            ),
        }
    }
}

impl std::error::Error for ValidationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::Fit;
    use crate::parse::parse_expression;
    use crate::transform::{
        CategoricalDefinition, ExpressionTransform, IntegerEncodingDefinition, LevelSelection,
        Levels, PolynomialDefinition,
    };
    use polars::prelude::Scalar;
    use winnow::Parser;

    #[test]
    fn unfitted_formulas_expose_terms_and_children() {
        let column = |name| Term::from(Factor::from(name));
        let formulas = crate::parse("y ~ x + [x ~ z]").unwrap();
        let formula = formulas.iter().next().unwrap();

        assert_eq!(formula.terms(Role::Dependent), [column("y")]);
        assert_eq!(
            formula.terms(Role::Independent),
            [Term::intercept(), column("x")]
        );
        assert!(formula.children(Role::Dependent).is_empty());
        let [child] = formula.children(Role::Independent) else {
            panic!("expected one child formula");
        };
        assert_eq!(child.terms(Role::Dependent), [column("x")]);
        assert_eq!(
            child.terms(Role::Independent),
            [Term::intercept(), column("z")]
        );
        assert!(child.children(Role::Independent).is_empty());
    }

    #[test]
    fn unfitted_fixed_effects_expose_group_loadings_and_intercept() {
        let formulas = crate::parse("y ~ x | firm + firm:year[[x]]").unwrap();
        let effects = formulas
            .iter()
            .next()
            .unwrap()
            .fixed_effects()
            .collect::<Vec<_>>();
        let [firm, interacted] = effects.as_slice() else {
            panic!("expected two fixed effects");
        };

        assert_eq!(firm.render(), "firm");
        let group = interacted
            .group()
            .iter()
            .map(|factor| factor.column())
            .collect::<Vec<_>>();
        assert_eq!(group, [Some("firm"), Some("year")]);
        let loadings = interacted
            .loadings()
            .iter()
            .map(|factor| factor.column())
            .collect::<Vec<_>>();
        assert_eq!(loadings, [Some("x")]);
        assert!(!interacted.intercept());
    }

    #[test]
    fn grouped_output_keys_identify_group_and_loading_positions() {
        let factor = Arc::new(Factor {
            kind: FactorKind::Call {
                transform: Transform::G(GroupedTransform::new(false, 2)),
                arguments: ["firm", "time", "exposure"]
                    .map(|name| Arc::new(Factor::from(name)))
                    .into(),
            },
        });
        let term = Term::from_iter([factor]);
        let data = polars::df!("firm" => [1_u32], "time" => [2], "exposure" => [3]).unwrap();
        let factors = fit_and_transform_factors(&schedule_factors(&[&term], true), &data).unwrap();
        let fitted = factors.last().unwrap();
        let contributions = fitted
            .metadata
            .iter()
            .map(|column| {
                let [
                    FactorContribution {
                        factor,
                        key,
                        position,
                    },
                ] = column.contributions.as_slice()
                else {
                    panic!("each column of a call has exactly one contribution");
                };
                assert!(Arc::ptr_eq(factor, &fitted.factor));
                (key.clone(), *position)
            })
            .collect::<Vec<_>>();

        assert_eq!(
            contributions,
            vec![
                (
                    ComponentKey::Scalar(Scalar::from(polars::prelude::PlSmallStr::from_static(
                        "group",
                    ))),
                    0
                ),
                (
                    ComponentKey::Tuple(vec![
                        ComponentKey::Scalar(Scalar::from(
                            polars::prelude::PlSmallStr::from_static("loading")
                        )),
                        ComponentKey::Scalar(Scalar::from(1_u64)),
                    ]),
                    1
                ),
                (
                    ComponentKey::Tuple(vec![
                        ComponentKey::Scalar(Scalar::from(
                            polars::prelude::PlSmallStr::from_static("loading")
                        )),
                        ComponentKey::Scalar(Scalar::from(2_u64)),
                    ]),
                    2
                ),
            ],
        );
    }

    mod formulas {
        use crate::{Formula, Formulas, parse, parse_many};

        #[test]
        fn parsed_formulas_expose_expansion_order() {
            let formulas = parse("y ~ sw(x, z) - 1").unwrap();

            assert_eq!(formulas.len(), 2);
            assert!(!formulas.is_empty());
            assert_eq!(
                formulas.iter().map(Formula::to_string).collect::<Vec<_>>(),
                ["y ~ x - 1", "y ~ z - 1"],
            );
        }

        #[test]
        fn iteration_and_collection_preserve_order_and_duplicates() {
            let parsed = parse_many(["y ~ x - 1", "y ~ z - 1"]).unwrap();
            let expected = vec![
                parsed.iter().nth(1).unwrap().clone(),
                parsed.iter().next().unwrap().clone(),
                parsed.iter().nth(1).unwrap().clone(),
            ];
            let formulas = expected.clone().into_iter().collect::<Formulas>();

            let mut borrowed = Vec::new();
            for formula in &formulas {
                borrowed.push(formula.clone());
            }
            assert_eq!(borrowed, expected);

            assert_eq!(formulas.len(), 3);
        }

        #[test]
        fn lookup_matches_formula_identity() {
            let formulas = parse("y ~ x + z - 1").unwrap();
            let first = formulas.iter().next().unwrap();

            assert!(std::ptr::eq(
                formulas.get_by_str(" y~z+x -1 ").unwrap().unwrap(),
                first,
            ));
            assert!(std::ptr::eq(
                formulas
                    .get_by_str("y ~ sw(x + z, x + z) - 1")
                    .unwrap()
                    .unwrap(),
                first,
            ));
            assert!(formulas.get_by_str("y ~ missing").unwrap().is_none());
            assert!(formulas.get_by_str("y ~").is_err());
            let error = formulas.get_by_str("y ~ sw(x, z)").unwrap_err();
            assert!(error.to_string().contains("exactly one formula"));
        }

        #[test]
        fn empty_collections_support_the_same_accessors() {
            let parsed = parse_many(std::iter::empty::<&str>()).unwrap();
            let collected = std::iter::empty::<Formula>().collect::<Formulas>();

            assert_eq!(collected, parsed);
            assert!(parsed.is_empty());
            assert_eq!(parsed.len(), 0);
            assert_eq!(parsed.iter().next(), None);
        }
    }

    fn fit(source: &str, data: &DataFrame) -> FittedFormula {
        let models = crate::parse(source)
            .unwrap()
            .fit(data, ColumnSelection::FullRank)
            .unwrap();
        assert_eq!(models.len(), 1);
        models.iter().next().unwrap().clone()
    }

    fn independent_names(model: &FittedFormula) -> Vec<PlSmallStr> {
        let design = model.expression(Role::Independent).unwrap();
        design.frame().get_column_names_owned()
    }

    #[test]
    fn formula_tree_preserves_local_frames_through_fit_and_transform() {
        let mut root = crate::parse("y ~ x - 1")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        let mut child = crate::parse("a ~ z - 1")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        let grandchild = crate::parse("b ~ w - 1")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        let sibling = crate::parse("c ~ v - 1")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        child
            .expressions
            .get_mut(&Role::Dependent)
            .unwrap()
            .children
            .push(grandchild);
        root.expressions
            .get_mut(&Role::Independent)
            .unwrap()
            .children = vec![child, sibling];

        let training = polars::df!(
            "y" => [1.0, 2.0], "x" => [3.0, 4.0],
            "a" => [5.0, 6.0], "z" => [7.0, 8.0],
            "b" => [9.0, 10.0], "w" => [11.0, 12.0],
            "c" => [13.0, 14.0], "v" => [15.0, 16.0],
        )
        .unwrap();
        let models = Formulas::new(vec![root.clone()])
            .fit(&training, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();
        assert_eq!(model.formula(), &root);

        let check = |model: &FittedFormula, data: &DataFrame| {
            let children = model.children(Role::Independent).iter().collect::<Vec<_>>();
            assert_eq!(children.len(), 2);
            let grandchildren = children[0]
                .children(Role::Dependent)
                .iter()
                .collect::<Vec<_>>();
            assert_eq!(grandchildren.len(), 1);
            for (node, columns) in [
                (model, ["y", "x"]),
                (children[0], ["a", "z"]),
                (grandchildren[0], ["b", "w"]),
                (children[1], ["c", "v"]),
            ] {
                assert!(
                    node.frame()
                        .unwrap()
                        .equals_missing(&data.select(columns).unwrap())
                );
            }
        };
        check(model, &training);

        let prediction = polars::df!(
            "y" => [20.0, 21.0, 22.0], "x" => [30.0, 31.0, 32.0],
            "a" => [40.0, 41.0, 42.0], "z" => [50.0, 51.0, 52.0],
            "b" => [60.0, 61.0, 62.0], "w" => [70.0, 71.0, 72.0],
            "c" => [80.0, 81.0, 82.0], "v" => [90.0, 91.0, 92.0],
        )
        .unwrap();
        for height in [0, 1, 3] {
            let input = prediction.head(Some(height));
            check(&model.transform(&input).unwrap(), &input);
            let transformed = models.transform(&input).unwrap();
            check(transformed.iter().next().unwrap(), &input);
        }
        check(model, &training);
    }

    #[test]
    fn model_select_transforms_only_selected_roles_and_their_children() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0], "g" => ["a", "b", "a"],
            "d" => [4.0, 5.0, 6.0], "i" => [7.0, 8.0, 9.0],
            "f" => [10.0, 11.0, 12.0],
        )
        .unwrap();
        for with_children in [false, true] {
            let mut formula = crate::parse("y ~ C(g) - 1")
                .unwrap()
                .iter()
                .next()
                .unwrap()
                .clone();
            let cases = [
                (Role::Dependent, Some("y"), "d"),
                (Role::Independent, Some("g"), "i"),
                (Role::FixedEffect, None, "f"),
            ];
            if with_children {
                for (role, _, column) in cases {
                    let child = crate::parse(&format!("{column} ~ 1"))
                        .unwrap()
                        .iter()
                        .next()
                        .unwrap()
                        .clone();
                    formula
                        .expressions
                        .get_mut(&role)
                        .unwrap()
                        .children
                        .push(child);
                }
            }
            let models = Formulas::new(vec![formula])
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();

            for (role, column, child_column) in cases {
                if !with_children && role == Role::FixedEffect {
                    assert!(model.expression(role).is_none());
                    continue;
                }
                let original = model.expression(role).unwrap();
                let training = original.frame().clone();
                let child_training = original
                    .children()
                    .iter()
                    .next()
                    .map(|child| child.frame().unwrap());
                let selected = model.select(&[role]).unwrap();
                assert_eq!(selected.formula(), model.formula());
                assert!(selected.frame().unwrap().equals_missing(&training));
                let mut columns = column.into_iter().collect::<Vec<_>>();
                if with_children {
                    columns.push(child_column);
                }
                // No columns belonging to excluded roles or their children.
                let input = data.select(columns).unwrap().slice(1, 1);
                let applied = selected.transform(&input).unwrap();
                let applied_models = models.select(&[role]).unwrap().transform(&input).unwrap();

                for transformed in [&applied, applied_models.iter().next().unwrap()] {
                    assert_eq!(transformed.formula(), model.formula());
                    for (other, _, _) in cases {
                        if other != role {
                            assert!(selected.expression(other).is_none());
                            assert!(transformed.expression(other).is_none());
                            assert!(selected.children(other).is_empty());
                            assert!(transformed.children(other).is_empty());
                        }
                    }
                    let output = transformed.expression(role).unwrap();
                    assert!(output.frame().equals_missing(&training.slice(1, 1)));
                    assert_eq!(transformed.children(role).len(), usize::from(with_children));
                    if let Some(child_training) = &child_training {
                        assert_eq!(selected.children(role).len(), 1);
                        assert!(
                            transformed
                                .children(role)
                                .iter()
                                .next()
                                .unwrap()
                                .frame()
                                .unwrap()
                                .equals_missing(&child_training.slice(1, 1))
                        );
                        assert!(
                            original
                                .children()
                                .iter()
                                .next()
                                .unwrap()
                                .frame()
                                .unwrap()
                                .equals_missing(child_training)
                        );
                    }
                }
                assert!(
                    model
                        .expression(role)
                        .unwrap()
                        .frame()
                        .equals_missing(&training)
                );
            }
        }
    }

    #[test]
    fn expression_addition_preserves_children_and_deduplicates_terms() {
        let first = crate::parse("a ~ z")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        let second = crate::parse("b ~ w")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        let term = Term::from(Factor::from("x"));
        let left = Expression::new([term.clone()], vec![first.clone()]);
        let right = Expression::new([term.clone()], vec![second.clone(), first.clone()]);

        let combined = left.add(right);

        assert_eq!(combined.terms, vec![term]);
        assert_eq!(combined.children, vec![first.clone(), second, first]);
    }

    #[test]
    fn fixed_effect_encoding_preserves_attached_children() {
        let child = crate::parse("a ~ z")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        let expression = Expression::new(
            [Term::intercept(), Term::from(Factor::from("firm"))],
            vec![child.clone()],
        );

        let encoded = encode_fixed_effects(expression, None);
        let expected = crate::parse("y ~ x | firm")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .expressions[&Role::FixedEffect]
            .clone();

        assert_eq!(encoded.terms, expected.terms);
        assert_eq!(encoded.children, vec![child]);
    }

    #[test]
    fn factor_labels_round_trip_through_the_parser() {
        for source in [
            "log(x)",
            "log(`firm name`)",
            "log(`a``b`)",
            "log(`1`)",
            "log(`log(x)`)",
            "log(`x:z`)",
            "add(x, 2)",
            "add(x, 2.0)",
            "add(x, 1e18)",
            "add(x, 1.00001e18)",
            "C(`group name`, omit='a')",
            "C(`group name`, keep=['a', 'b'])",
            "C(x, omit=\"it's\", bin={\"b's\": [\"a\", 'say \"a\"']})",
        ] {
            let original = parse_expression.parse(source).unwrap();
            let label = original
                .first()
                .unwrap()
                .terms
                .first()
                .unwrap()
                .factors()
                .first()
                .unwrap()
                .render();
            assert_eq!(
                parse_expression.parse(&label).unwrap(),
                original,
                "{source}"
            );
        }
    }

    fn naming_data() -> DataFrame {
        polars::df!(
            "y" => [1.0, 2.0, 3.0],
            "x" => [1.0, 2.0, 3.0],
            "z" => [2.0, 3.0, 5.0],
            "log(x)" => [4.0, 5.0, 6.0],
            "x:z" => [7.0, 8.0, 9.0],
            "1" => [10.0, 11.0, 12.0],
            "a`b" => [13.0, 14.0, 15.0],
            "g" => ["a", "a]:C(h)[b", "a`b"],
            "h" => ["b", "b", "c"],
            "q" => ["it's", "say \"hi\"", "back\\slash"],
        )
        .unwrap()
    }

    #[test]
    fn distinct_columns_have_distinct_names() {
        let data = naming_data();
        for (source, expected) in [
            ("y ~ log(x) + `log(x)` - 1", &["log(x)", "`log(x)`"][..]),
            ("y ~ x:z + `x:z` - 1", &["x:z", "`x:z`"]),
            (
                "y ~ log(`log(x)`) + log(log(x)) - 1",
                &["log(`log(x)`)", "log(log(x))"],
            ),
            (
                "y ~ pow(x, 1e18) + pow(x, 1.00001e18) - 1",
                &["pow(x, 1e18)", "pow(x, 1.00001e18)"],
            ),
            ("y ~ `1`", &["1", "`1`"]),
            (
                "y ~ C(g) + C(g):C(h) - 1",
                &[
                    "C(g)[`a`]",
                    "C(g)[`a]:C(h)[b`]",
                    "C(g)[`a``b`]",
                    "C(g)[`a`]:C(h)[`b`]",
                    "C(g)[`a]:C(h)[b`]:C(h)[`b`]",
                    "C(g)[`a``b`]:C(h)[`c`]",
                ],
            ),
            (
                "y ~ C(q) - 1",
                &["C(q)[`back\\slash`]", "C(q)[`it's`]", "C(q)[`say \"hi\"`]"],
            ),
            (
                "y ~ C(h) + C(h, omit='b') + C(h, keep=['b']) - 1",
                &[
                    "C(h)[`b`]",
                    "C(h)[`c`]",
                    "C(h, omit='b')[`c`]",
                    "C(h, keep=['b'])[`b`]",
                ],
            ),
            (
                "y ~ poly(x, 2) + poly(x, 2, raw=true) - 1",
                &[
                    "poly(x, degree=2, raw=false)[1]",
                    "poly(x, degree=2, raw=false)[2]",
                    "poly(x, degree=2, raw=true)[1]",
                    "poly(x, degree=2, raw=true)[2]",
                ],
            ),
            (
                "y ~ C(x) - 1",
                &["C(x)[`1.0`]", "C(x)[`2.0`]", "C(x)[`3.0`]"],
            ),
            (
                "y ~ C(h, bin={'bc': ['b', 'c']}) - 1",
                &["C(h, bin={'bc': ['b', 'c']})[`bc`]"],
            ),
        ] {
            // Every candidate column, including the candidates that full rank drops
            let models = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::All)
                .unwrap();
            let model = models.iter().next().unwrap();
            let transformed = model.transform(&data).unwrap();
            for fitted in [model, &transformed] {
                assert_eq!(
                    fitted
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .get_column_names(),
                    expected,
                    "{source}"
                );
            }
        }
    }

    #[test]
    fn terms_repeated_across_roles_are_rejected() {
        let data = naming_data();
        let roles = [Role::Dependent, Role::Independent];
        for (source, expected) in [
            ("log(x) ~ log(x) - 1", "log(x)"),
            // Interaction identity ignores factor order
            ("x:z ~ z:x - 1", "x:z"),
            // `g` lowers to C(g) on both sides
            ("g ~ C(g) - 1", "C(g)"),
            // Within a multi-stage child
            ("y ~ z + [log(x) ~ log(x) - 1]", "log(x)"),
        ] {
            let Err(error) = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
            else {
                panic!("{source} must be rejected");
            };
            assert!(
                matches!(
                    &error,
                    ModelError::Validation(ValidationError::DuplicateTerm { term, roles: actual })
                        if term == expected && *actual == roles
                ),
                "{source}: {error}"
            );
        }
        // A child is a separate formula, so it may share terms with its parent
        for source in ["y ~ log(y)", "x ~ C(x)", "y ~ log(x) + [log(x) ~ z]"] {
            assert!(
                crate::parse(source)
                    .unwrap()
                    .fit(&data, ColumnSelection::FullRank)
                    .is_ok(),
                "{source}"
            );
        }
    }

    /// The name a column should have, derived from its structure: its components' names joined
    /// with `:` in the term's factor order, or `1` for the intercept. A component is named by its
    /// factor's rendering, followed by its label if the factor expands. Categorical labels are
    /// derived here for string levels only.
    fn structural_column_name(column: &FormulaColumn) -> String {
        let names = column
            .contributions()
            .map(|contribution| {
                let factor = contribution.factor();
                let rendered = factor.render();
                match (factor.call().map(|call| call.name()), contribution.key()) {
                    (_, ComponentKey::None) => rendered,
                    (Some("C"), ComponentKey::Scalar(level)) => {
                        let level = level.as_any_value().str_value().replace('`', "``");
                        format!("{rendered}[`{level}`]")
                    }
                    (Some("poly"), ComponentKey::Scalar(basis)) => {
                        format!("{rendered}[{}]", basis.as_any_value().str_value())
                    }
                    (call, key) => unreachable!("unexpected component of {call:?}: {key:?}"),
                }
            })
            .collect::<Vec<_>>();
        if names.is_empty() {
            return "1".to_owned();
        }
        names.join(":")
    }

    #[test]
    fn column_names_are_derived_from_factor_renderings() {
        let data = naming_data();
        for source in [
            "log(y) ~ log(x) + `log(x)` + log(`log(x)`) + log(log(x))",
            "`a``b` ~ x:z + `x:z` + z:log(x) + `1`",
            "y ~ pow(x, 2) + pow(x, 2.0) + pow(x, 1.00001e18) + center(`a``b`)",
            "y ~ C(g) + C(g):C(h) + h:x + C(h, omit='b'):poly(z, 2)",
            "y ~ g:h + poly(log(x), 2, raw=true):z",
        ] {
            let model = fit(source, &data);
            let transformed = model.transform(&data).unwrap();
            for fitted in [&model, &transformed] {
                for role in [Role::Dependent, Role::Independent] {
                    for column in fitted.columns(role).unwrap() {
                        assert_eq!(
                            column.data().name().as_str(),
                            structural_column_name(&column),
                            "{source}: {role:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn formula_display_round_trips_expanded_formulas() {
        for source in [
            "y ~ x",
            "y ~ x - 1",
            "y ~ x - 1 + 1",
            "y ~ x - 1 + 1 + z",
            "y ~ C(`group name`, omit='a') + poly(x, degree=2)",
            "y ~ C(g, keep='a') + C(h, keep=[1, 2])",
            "y ~ C(g, bin={'ab': ['a', 'b'], 'c': 'c'}, keep='ab')",
            "y ~ C(g, bin={'ab': ['a', 'b']}, ref='ab') + C(h, ref=1)",
            "`outcome value` ~ log(`1`) + add(x, 2.0)",
            "y ~ x | firm:year",
            "y ~ sw(x, z) | `firm name`",
            "y ~ x + [a ~ z]",
            "y ~ x - 1 + [a ~ z - 1]",
            "y ~ [a ~ 0] - 1",
            "0 ~ x + [a ~ z]",
            "0 + log(z)",
            "0 ~ 0 | firm",
            "y ~ x + [0 ~ z]",
            "[a ~ z] ~ x",
            "y ~ x + [a ~ z] + [b ~ w]",
            "y ~ x + [a ~ z + [b ~ w - 1]]",
            "y ~ x + [a ~ z | firm:year] | region",
            "y ~ sw(x, w) + [sw(a, b) ~ sw(z, v)]",
            "y ~ `a[b]` + [`child response` ~ log(`x[z]`) - 1]",
        ] {
            for formula in &crate::parse(source).unwrap() {
                let rendered = formula.to_string();
                let parsed = crate::parse(&rendered).unwrap();
                assert_eq!(
                    parsed,
                    std::iter::once(formula.clone()).collect::<Formulas>(),
                    "{rendered}"
                );
            }
        }
    }

    mod polynomial {
        use super::*;
        use crate::transform::FIT_CALLS;

        #[test]
        fn raw_fitting_and_prediction_preserve_values_and_schema() {
            let training = polars::df!(
                "y" => [1.0, 2.0],
                "x" => [2.0, -3.0],
            )
            .unwrap();
            let model = fit("y ~ poly(x, degree=3, raw=true)", &training);
            let expected = polars::df!(
                "1" => [1.0; 2],
                "poly(x, degree=3, raw=true)[1]" => [2.0, -3.0],
                "poly(x, degree=3, raw=true)[2]" => [4.0, 9.0],
                "poly(x, degree=3, raw=true)[3]" => [8.0, -27.0],
            )
            .unwrap();
            assert!(
                model
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected)
            );

            let prediction = polars::df!("y" => [6.0, 7.0], "x" => [Some(4.0), None]).unwrap();
            let output = model.transform(&prediction).unwrap();
            let expected = polars::df!(
                "1" => [1.0; 2],
                "poly(x, degree=3, raw=true)[1]" => [Some(4.0), None],
                "poly(x, degree=3, raw=true)[2]" => [Some(16.0), None],
                "poly(x, degree=3, raw=true)[3]" => [Some(64.0), None],
            )
            .unwrap();
            assert!(
                output
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected)
            );
        }

        #[test]
        fn orthogonal_prediction_reuses_coefficients_without_refitting() {
            let training = polars::df!(
                "y" => [1.0; 3],
                "x" => [-1.0, 0.0, 1.0],
            )
            .unwrap();
            let prediction = polars::df!("y" => [2.0, 3.0], "x" => [Some(2.0), None]).unwrap();
            for as_child in [false, true] {
                let formula = crate::parse("y ~ poly(x, degree=2)")
                    .unwrap()
                    .iter()
                    .next()
                    .unwrap()
                    .clone();
                let formula = if as_child {
                    let mut parent = crate::parse("y - y ~ 0")
                        .unwrap()
                        .iter()
                        .next()
                        .unwrap()
                        .clone();
                    parent
                        .expressions
                        .get_mut(&Role::Independent)
                        .unwrap()
                        .children
                        .push(formula);
                    parent
                } else {
                    formula
                };
                let models = Formulas::new(vec![formula])
                    .fit(&training, ColumnSelection::FullRank)
                    .unwrap();
                let model = models.iter().next().unwrap();
                let training_node = if as_child {
                    model.children(Role::Independent).iter().next().unwrap()
                } else {
                    model
                };
                assert_eq!(
                    training_node
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .shape(),
                    (3, 3)
                );

                for use_collection in [false, true] {
                    FIT_CALLS.set(0);
                    let output = if use_collection {
                        models
                            .transform(&prediction)
                            .unwrap()
                            .iter()
                            .next()
                            .unwrap()
                            .clone()
                    } else {
                        model.transform(&prediction).unwrap()
                    };
                    assert_eq!(FIT_CALLS.get(), 0);
                    let node = if as_child {
                        output.children(Role::Independent).iter().next().unwrap()
                    } else {
                        &output
                    };
                    let frame = node.expression(Role::Independent).unwrap().frame();
                    assert_eq!(
                        frame.get_column_names(),
                        [
                            "1",
                            "poly(x, degree=2, raw=false)[1]",
                            "poly(x, degree=2, raw=false)[2]"
                        ]
                    );
                    for (column, expected) in frame.columns()[1..]
                        .iter()
                        .zip([2.0 / 2.0_f64.sqrt(), 10.0 / 6.0_f64.sqrt()])
                    {
                        assert!((column.f64().unwrap().get(0).unwrap() - expected).abs() < 1e-12);
                        assert_eq!(column.f64().unwrap().get(1), None);
                    }
                }
            }
        }

        #[test]
        fn empty_predictions_retain_both_basis_schemas() {
            let training = polars::df!("y" => [1.0; 3], "x" => [-1.0, 0.0, 1.0]).unwrap();
            let empty = polars::df!("y" => Vec::<f64>::new(), "x" => Vec::<f64>::new()).unwrap();
            for source in ["y ~ poly(x, degree=2)", "y ~ poly(x, degree=2, raw=true)"] {
                let model = fit(source, &training);
                let output = model.transform(&empty).unwrap();
                assert_eq!(
                    output
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .shape(),
                    (0, 3)
                );
                assert_eq!(
                    output.expression(Role::Dependent).unwrap().frame().shape(),
                    (0, 1)
                );
                assert_eq!(
                    output
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .schema(),
                    model
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .schema()
                );
            }
        }

        #[test]
        fn nested_numeric_inputs_match_explicit_transforms() {
            let data = polars::df!(
                "y" => [1.0; 3], "x" => [1.0, std::f64::consts::E, std::f64::consts::E.powi(2)],
            )
            .unwrap();
            let expected = fit("y ~ log(x) + mul(log(x), log(x))", &data);
            FIT_CALLS.set(0);
            let actual = fit("y ~ poly(log(x), degree=2, raw=true)", &data);
            assert_eq!(FIT_CALLS.get(), 2);
            assert_eq!(
                actual
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .get_column_names(),
                [
                    "1",
                    "poly(log(x), degree=2, raw=true)[1]",
                    "poly(log(x), degree=2, raw=true)[2]",
                ]
            );
            for (actual, expected) in actual
                .expression(Role::Independent)
                .unwrap()
                .frame()
                .columns()
                .iter()
                .zip(
                    expected
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .columns(),
                )
            {
                assert_eq!(
                    actual.f64().unwrap().iter().collect::<Vec<_>>(),
                    expected.f64().unwrap().iter().collect::<Vec<_>>()
                );
            }
        }

        #[test]
        fn basis_by_column_interactions_preserve_order_and_values() {
            let data =
                polars::df!("y" => [1.0, 2.0], "x" => [2.0, 3.0], "z" => [5.0, 7.0]).unwrap();
            let model = fit("y ~ poly(x, degree=2, raw=true):z - 1", &data);
            let expected = polars::df!(
                "poly(x, degree=2, raw=true)[1]:z" => [10.0, 21.0],
                "poly(x, degree=2, raw=true)[2]:z" => [20.0, 63.0],
            )
            .unwrap();
            assert!(
                model
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected)
            );
        }

        #[test]
        fn basis_by_basis_interactions_form_the_cartesian_product() {
            let data =
                polars::df!("y" => [1.0, 2.0], "x" => [2.0, 3.0], "z" => [5.0, 7.0]).unwrap();
            let model = fit(
                "y ~ poly(x, degree=2, raw=true):poly(z, degree=2, raw=true) - 1",
                &data,
            );
            let expected = polars::df!(
                "poly(x, degree=2, raw=true)[1]:poly(z, degree=2, raw=true)[1]" => [10.0, 21.0],
                "poly(x, degree=2, raw=true)[1]:poly(z, degree=2, raw=true)[2]" => [50.0, 147.0],
                "poly(x, degree=2, raw=true)[2]:poly(z, degree=2, raw=true)[1]" => [20.0, 63.0],
                "poly(x, degree=2, raw=true)[2]:poly(z, degree=2, raw=true)[2]" => [100.0, 441.0],
            )
            .unwrap();
            assert!(
                model
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected)
            );
        }

        #[test]
        fn polynomial_calls_reject_expanding_compositions() {
            let data = polars::df!("y" => [1.0], "x" => [2.0], "z" => [3.0], "g" => ["a"]).unwrap();
            for source in [
                "y ~ poly(C(g))",
                "y ~ log(poly(x))",
                "y ~ poly(poly(x))",
                "y ~ poly(add(x, poly(z)))",
            ] {
                assert!(
                    matches!(
                        crate::parse(source)
                            .unwrap()
                            .fit(&data, ColumnSelection::FullRank),
                        Err(ModelError::Validation(
                            ValidationError::InvalidTransformComposition
                        ))
                    ),
                    "{source}"
                );
            }
        }

        #[test]
        fn orthogonal_polynomials_keep_the_training_basis() {
            let data = |x: &[f64]| polars::df!("y" => x, "x" => x).unwrap();
            let model = fit("y ~ poly(x, degree=2) - 1", &data(&[1.0, 2.0, 4.0, 7.0]));
            let first_row = |x: &[f64]| {
                let transformed = model.transform(&data(x)).unwrap();
                transformed.frame().unwrap().head(Some(1))
            };
            // Only the second input has enough distinct values to fit a basis of its own
            assert!(first_row(&[2.0]).equals(&first_row(&[2.0, 4.0, 7.0])));
        }
    }

    #[test]
    fn multiplicative_operators_preserve_column_order() {
        let data = polars::df!("y" => [1.0], "a" => [2.0], "b" => [3.0], "c" => [4.0]).unwrap();
        let cases: &[(&str, &[&str])] = &[
            ("a*b*c", &["a", "b", "a:b", "c", "a:c", "b:c", "a:b:c"]),
            ("a*b/c", &["a", "b", "a:b", "a:b:c"]),
            ("a/b*c", &["a", "a:b", "c", "a:c", "a:b:c"]),
            ("a*(b/c)", &["a", "b", "b:c", "a:b", "a:b:c"]),
        ];
        for &(source, names) in cases {
            let model = fit(&format!("y ~ {source} - 1"), &data);
            let output = model.expression(Role::Independent).unwrap().frame();
            assert_eq!(output.get_column_names(), names, "{source}");
        }
    }

    #[test]
    fn nesting_fits_like_explicit_interactions() {
        let training = polars::df!(
            "y" => [1.0, 2.0],
            "a" => [2.0, 3.0],
            "b" => [Some(4.0), None],
            "c" => [5.0, 7.0],
        )
        .unwrap();
        let input = polars::df!(
            "y" => [3.0], "a" => [4.0], "b" => [6.0], "c" => [8.0],
        )
        .unwrap();
        let nested = crate::parse("y ~ (a+b)/c")
            .unwrap()
            .fit(&training, ColumnSelection::FullRank)
            .unwrap();
        let expanded = crate::parse("y ~ a+b+a:b:c")
            .unwrap()
            .fit(&training, ColumnSelection::FullRank)
            .unwrap();
        let transformed_nested = nested.transform(&input).unwrap();
        let transformed_expanded = expanded.transform(&input).unwrap();

        for (actual, expected, interactions) in [
            (&nested, &expanded, vec![Some(40.0), None]),
            (
                &transformed_nested,
                &transformed_expanded,
                vec![Some(192.0)],
            ),
        ] {
            let actual = actual.iter().next().unwrap();
            let expected = expected.iter().next().unwrap();
            assert!(
                actual
                    .expression(Role::Dependent)
                    .unwrap()
                    .frame()
                    .equals_missing(expected.expression(Role::Dependent).unwrap().frame())
            );
            assert!(
                actual
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(expected.expression(Role::Independent).unwrap().frame())
            );
            assert_eq!(
                actual
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .get_column_names(),
                ["1", "a", "b", "a:b:c"]
            );
            assert_eq!(
                actual
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .column("a:b:c")
                    .unwrap()
                    .f64()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
                interactions
            );
        }
    }

    #[test]
    fn literal_factors_retain_scalar_storage_at_current_input_height() {
        let expressions = parse_expression.parse("mul(add(x, -2), 3.0)").unwrap();
        let expression = expressions.first().unwrap();
        let scheduled = schedule_factors(&expression.terms.iter().collect::<Vec<_>>(), true);
        let training = polars::df!("x" => [1.0, 2.0]).unwrap();
        let mut fitted = fit_and_transform_factors(&scheduled, &training).unwrap();
        // Building the outermost call builds every factor
        build_factor(
            &mut fitted,
            scheduled.last().unwrap(),
            true,
            &BTreeSet::from([0]),
        )
        .unwrap();
        let fitted_factors = fitted
            .iter()
            .map(|entry| Arc::clone(&entry.factor))
            .collect::<Vec<_>>();

        for height in [0, 1, 4] {
            let input = polars::df!("x" => vec![4.0; height]).unwrap();
            let mut transformed = transform_factors(&fitted_factors, &input).unwrap();
            build_factor(
                &mut transformed,
                fitted_factors.last().unwrap(),
                false,
                &BTreeSet::from([0]),
            )
            .unwrap();
            for (entries, expected_height) in [(&fitted, training.height()), (&transformed, height)]
            {
                let mut literal_count = 0;
                for entry in entries {
                    if let FactorKind::Literal(value) = &entry.factor.kind {
                        literal_count += 1;
                        let [Some(Column::Scalar(column))] = entry.output.columns() else {
                            panic!("literal must retain scalar storage");
                        };
                        assert_eq!(column.scalar(), value);
                        assert_eq!(column.len(), expected_height);
                    }
                }
                assert_eq!(literal_count, 2);
            }
        }
    }

    #[test]
    fn quoted_columns_are_named_as_rendered_and_preserve_values_on_fitting_and_transformation() {
        let training = polars::df!(
            "y" => [1.0, 2.0],
            "household income" => [4.0, 9.0],
            "income-growth" => [2.0, 3.0],
            "a+b" => [5.0, 6.0],
            "a`b" => [7.0, 8.0],
            "" => [10.0, 11.0],
            "1" => [12.0, 13.0],
        )
        .unwrap();
        let input = training.slice(1, 1);

        for (source, expected) in [
            (
                "`household income`",
                polars::df!("`household income`" => [4.0, 9.0]).unwrap(),
            ),
            ("`a+b`", polars::df!("`a+b`" => [5.0, 6.0]).unwrap()),
            ("`a``b`", polars::df!("`a``b`" => [7.0, 8.0]).unwrap()),
            ("``", polars::df!("``" => [10.0, 11.0]).unwrap()),
            ("`1`", polars::df!("`1`" => [12.0, 13.0]).unwrap()),
            (
                "sqrt(`household income`)",
                polars::df!("sqrt(`household income`)" => [2.0, 3.0]).unwrap(),
            ),
            (
                "`household income`:`income-growth`",
                polars::df!("`household income`:`income-growth`" => [8.0, 27.0]).unwrap(),
            ),
        ] {
            let fitted = fit(&format!("y ~ {source} - 1"), &training);
            assert!(
                fitted
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected),
                "{source}"
            );

            let transformed = fitted.transform(&input).unwrap();
            assert!(
                transformed
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected.slice(1, 1)),
                "{source}"
            );
        }
    }

    #[test]
    fn bare_nonnumeric_columns_encode_as_categoricals() {
        use polars::prelude::{CategoricalPhysical, Categories, FrozenCategories};

        let group = Column::new("group".into(), ["b", "a", "b"]);
        let categorical = DataType::from_categories(Categories::random(
            "formula-tests".into(),
            CategoricalPhysical::U32,
        ));
        let enumeration =
            DataType::from_frozen_categories(FrozenCategories::new(["a", "b"]).unwrap());

        for group in [
            group.clone(),
            group.cast(&categorical).unwrap(),
            group.cast(&enumeration).unwrap(),
            Column::new("group".into(), [true, false, true]),
        ] {
            let data = DataFrame::new(
                3,
                vec![
                    Column::new("y".into(), [1.0, 2.0, 3.0]),
                    Column::new("x".into(), [2.0, 3.0, 4.0]),
                    group,
                ],
            )
            .unwrap();

            for (bare, explicit) in [
                // Bare and explicit spellings are one term
                (
                    "y ~ group + C(group) + group:x",
                    "y ~ C(group) + C(group):x",
                ),
                ("group ~ x", "C(group) ~ x"),
                ("y ~ group + [x ~ group]", "y ~ C(group) + [x ~ C(group)]"),
            ] {
                let model = fit(bare, &data);
                let explicit = fit(explicit, &data);
                let transformed = model.transform(&data).unwrap();
                let frame = model.frame().unwrap();

                // Fitted formulas spell out the encoding
                assert_eq!(model.formula(), explicit.formula(), "{bare}");
                assert_eq!(transformed.formula(), explicit.formula(), "{bare}");
                assert!(frame.equals_missing(&explicit.frame().unwrap()), "{bare}");
                assert!(
                    frame.equals_missing(&transformed.frame().unwrap()),
                    "{bare}"
                );
            }
        }
    }

    #[test]
    fn bare_nonnumeric_columns_are_rejected_before_interaction_casting() {
        // Binary columns are not encoded as categoricals
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0],
            "x" => [2.0, 3.0, 4.0],
            "bytes" => [&b"a"[..], &b"b"[..], &b"a"[..]],
        )
        .unwrap();

        for (source, column) in [
            ("y ~ bytes", "bytes"),
            ("bytes ~ x", "bytes"),
            ("y ~ bytes:x", "bytes"),
            ("y ~ x:bytes", "bytes"),
            ("y ~ x + [bytes ~ x]", "bytes"),
        ] {
            let specification = crate::parse(source).unwrap();
            let Err(ModelError::Transform(TransformError::NonNumericInput { name, actual })) =
                specification.fit(&data, ColumnSelection::FullRank)
            else {
                panic!("expected NonNumericInput for `{source}`");
            };

            assert_eq!(name.as_str(), column);
            assert_eq!(actual, data.column(column).unwrap().dtype().to_string());
        }
    }

    #[test]
    fn transform_errors_identify_the_directly_failing_call() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => ["a", "b"]).unwrap();

        for (source, call) in [
            ("y ~ log(x)", "log(x)"),
            ("y ~ exp(log(x))", "log(x)"),
            ("y ~ add(1, log(x))", "log(x)"),
        ] {
            let error = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .err()
                .unwrap();
            assert_eq!(
                error.to_string(),
                format!(
                    "{call}: column `x`: expected a primitive numeric dtype, received {}",
                    DataType::String,
                ),
                "{source}",
            );
        }
    }

    #[test]
    fn categorical_fit_errors_include_reference_and_original_input_name() {
        let data = polars::df!("y" => [1.0, 2.0], "group name" => ["a", "b"]).unwrap();
        let error = crate::parse("y ~ C(`group name`, omit='missing')")
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .err()
            .unwrap();

        assert_eq!(
            error.to_string(),
            "C(`group name`, omit='missing'): `omit` value 'missing' is not among the fitted levels",
        );
    }

    #[test]
    fn fitted_integer_encoding_looks_up_columns_by_name() {
        let data = polars::df!(
            "y" => [1.0, 2.0],
            "a" => ["x", "y"],
            "b" => [1_i32, 2],
        )
        .unwrap();
        let formula = Formula {
            expressions: BTreeMap::from([
                (
                    Role::Dependent,
                    Expression::from(Term::from(Factor::from("y"))),
                ),
                (
                    Role::Independent,
                    Expression::from(Term::from(Factor {
                        kind: FactorKind::Call {
                            transform: Transform::F(Fit::Unfitted(IntegerEncodingDefinition)),
                            arguments: ["a", "b"]
                                .into_iter()
                                .map(|name| Arc::new(Factor::from(name)))
                                .collect(),
                        },
                    })),
                ),
            ]),
        };
        let models = Formulas::new(vec![formula])
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let reordered = data.select(["b", "y", "a"]).unwrap();
        let transformed = models.transform(&reordered).unwrap();
        assert!(
            models
                .iter()
                .next()
                .unwrap()
                .expression(Role::Independent)
                .unwrap()
                .frame()
                .equals_missing(
                    transformed
                        .iter()
                        .next()
                        .unwrap()
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                )
        );

        let missing = data.select(["y", "a"]).unwrap();
        let error = models.transform(&missing).err().unwrap();
        assert!(matches!(
            error,
            ModelError::Transform(TransformError::Polars(_))
        ));
        assert!(error.to_string().contains('b'));
    }

    #[test]
    fn categorical_encoding_accepts_string_and_boolean_inputs() {
        let training = polars::df!(
            "y" => [1.0, 2.0, 3.0],
            "group" => ["a", "b", "a"],
            "flag" => [false, true, false],
        )
        .unwrap();
        let input = polars::df!(
            "group" => ["b", "a", "unseen"],
            "flag" => [false, true, false],
        )
        .unwrap();

        for (source, expected) in [
            (
                "C(group)",
                polars::df!(
                    "C(group)[`a`]" => [Some(false), Some(true), None],
                    "C(group)[`b`]" => [Some(true), Some(false), None],
                )
                .unwrap(),
            ),
            (
                "C(flag)",
                polars::df!(
                    "C(flag)[`False`]" => [true, false, true],
                    "C(flag)[`True`]" => [false, true, false],
                )
                .unwrap(),
            ),
        ] {
            let fitted = fit(&format!("y ~ {source} - 1"), &training)
                .select(&[Role::Independent])
                .unwrap();
            let transformed = fitted.transform(&input).unwrap();

            assert!(
                transformed
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected),
                "{source}"
            );
        }
    }

    #[test]
    fn categorical_interactions_encode_only_observed_combinations() {
        // (b, v) and (c, u) aren't observed when fitting
        let training = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "f" => ["a", "a", "b", "c"],
            "g" => ["u", "v", "u", "v"],
            "x" => [1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
        // (a, v) was observed when fitting, (b, v) and (c, u) weren't, and `d` is an unseen level
        let input = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "f" => ["a", "b", "c", "d"],
            "g" => ["v", "v", "u", "u"],
            "x" => [5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();

        for (source, expected_fit, expected_transform) in [
            // Categorical columns combine into boolean columns
            (
                "C(f):C(g)",
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]" => [true, false, false, false],
                    "C(f)[`a`]:C(g)[`v`]" => [false, true, false, false],
                    "C(f)[`b`]:C(g)[`u`]" => [false, false, true, false],
                    "C(f)[`c`]:C(g)[`v`]" => [false, false, false, true],
                )
                .unwrap(),
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]" => [Some(false), None, None, None],
                    "C(f)[`a`]:C(g)[`v`]" => [Some(true), None, None, None],
                    "C(f)[`b`]:C(g)[`u`]" => [Some(false), None, None, None],
                    "C(f)[`c`]:C(g)[`v`]" => [Some(false), None, None, None],
                )
                .unwrap(),
            ),
            // A numeric factor multiplies them into float columns
            (
                "C(f):x:C(g)",
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]:x" => [1.0, 0.0, 0.0, 0.0],
                    "C(f)[`a`]:C(g)[`v`]:x" => [0.0, 2.0, 0.0, 0.0],
                    "C(f)[`b`]:C(g)[`u`]:x" => [0.0, 0.0, 3.0, 0.0],
                    "C(f)[`c`]:C(g)[`v`]:x" => [0.0, 0.0, 0.0, 4.0],
                )
                .unwrap(),
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]:x" => [Some(0.0), None, None, None],
                    "C(f)[`a`]:C(g)[`v`]:x" => [Some(5.0), None, None, None],
                    "C(f)[`b`]:C(g)[`u`]:x" => [Some(0.0), None, None, None],
                    "C(f)[`c`]:C(g)[`v`]:x" => [Some(0.0), None, None, None],
                )
                .unwrap(),
            ),
            (
                "C(f):poly(x, 2, raw=true):C(g)",
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]:poly(x, degree=2, raw=true)[1]" => [1.0, 0.0, 0.0, 0.0],
                    "C(f)[`a`]:C(g)[`u`]:poly(x, degree=2, raw=true)[2]" => [1.0, 0.0, 0.0, 0.0],
                    "C(f)[`a`]:C(g)[`v`]:poly(x, degree=2, raw=true)[1]" => [0.0, 2.0, 0.0, 0.0],
                    "C(f)[`a`]:C(g)[`v`]:poly(x, degree=2, raw=true)[2]" => [0.0, 4.0, 0.0, 0.0],
                    "C(f)[`b`]:C(g)[`u`]:poly(x, degree=2, raw=true)[1]" => [0.0, 0.0, 3.0, 0.0],
                    "C(f)[`b`]:C(g)[`u`]:poly(x, degree=2, raw=true)[2]" => [0.0, 0.0, 9.0, 0.0],
                    "C(f)[`c`]:C(g)[`v`]:poly(x, degree=2, raw=true)[1]" => [0.0, 0.0, 0.0, 4.0],
                    "C(f)[`c`]:C(g)[`v`]:poly(x, degree=2, raw=true)[2]" => [0.0, 0.0, 0.0, 16.0],
                )
                .unwrap(),
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]:poly(x, degree=2, raw=true)[1]" => [Some(0.0), None, None, None],
                    "C(f)[`a`]:C(g)[`u`]:poly(x, degree=2, raw=true)[2]" => [Some(0.0), None, None, None],
                    "C(f)[`a`]:C(g)[`v`]:poly(x, degree=2, raw=true)[1]" => [Some(5.0), None, None, None],
                    "C(f)[`a`]:C(g)[`v`]:poly(x, degree=2, raw=true)[2]" => [Some(25.0), None, None, None],
                    "C(f)[`b`]:C(g)[`u`]:poly(x, degree=2, raw=true)[1]" => [Some(0.0), None, None, None],
                    "C(f)[`b`]:C(g)[`u`]:poly(x, degree=2, raw=true)[2]" => [Some(0.0), None, None, None],
                    "C(f)[`c`]:C(g)[`v`]:poly(x, degree=2, raw=true)[1]" => [Some(0.0), None, None, None],
                    "C(f)[`c`]:C(g)[`v`]:poly(x, degree=2, raw=true)[2]" => [Some(0.0), None, None, None],
                )
                .unwrap(),
            ),
            // Omitted levels keep distinct codes: (c, u) is unseen although (a, u) was observed
            (
                "C(f, omit=['a', 'c']):C(g)",
                polars::df!(
                    "C(f, omit=['a', 'c'])[`b`]:C(g)[`u`]" => [false, false, true, false],
                )
                .unwrap(),
                polars::df!(
                    "C(f, omit=['a', 'c'])[`b`]:C(g)[`u`]" => [Some(false), None, None, None],
                )
                .unwrap(),
            ),
        ] {
            let fitted = fit(&format!("y ~ {source} - 1"), &training);
            let transformed = fitted.transform(&input).unwrap();

            for (model, expected) in [(&fitted, expected_fit), (&transformed, expected_transform)] {
                let frame = model.expression(Role::Independent).unwrap().frame();
                assert!(frame.equals_missing(&expected), "{source}");
                assert_eq!(frame.dtypes(), expected.dtypes(), "{source}");
            }
        }
    }

    #[test]
    fn nested_categorical_interactions_encode_only_observed_combinations() {
        // The observed combinations are (a, u, s), (a, v, t), (b, u, s), (b, v, s) and (c, u, t)
        let training = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0],
            "f" => ["a", "a", "b", "b", "c"],
            "g" => ["u", "v", "u", "v", "u"],
            "h" => ["s", "t", "s", "s", "t"],
            "x" => [1.0, 2.0, 3.0, 4.0, 5.0],
        )
        .unwrap();
        // (a, u, s) and (a, v, t) were observed when fitting, (a, u, t) wasn't although (a, u) was,
        // and (c, v, t) wasn't because (c, v) wasn't
        let input = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "f" => ["a", "a", "c", "a"],
            "g" => ["u", "u", "v", "v"],
            "h" => ["s", "t", "t", "t"],
            "x" => [5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();

        for (source, expected_fit, expected_transform) in [
            (
                "C(f):C(g):C(h)",
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]:C(h)[`s`]" => [true, false, false, false, false],
                    "C(f)[`a`]:C(g)[`v`]:C(h)[`t`]" => [false, true, false, false, false],
                    "C(f)[`b`]:C(g)[`u`]:C(h)[`s`]" => [false, false, true, false, false],
                    "C(f)[`b`]:C(g)[`v`]:C(h)[`s`]" => [false, false, false, true, false],
                    "C(f)[`c`]:C(g)[`u`]:C(h)[`t`]" => [false, false, false, false, true],
                )
                .unwrap(),
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]:C(h)[`s`]" => [Some(true), None, None, Some(false)],
                    "C(f)[`a`]:C(g)[`v`]:C(h)[`t`]" => [Some(false), None, None, Some(true)],
                    "C(f)[`b`]:C(g)[`u`]:C(h)[`s`]" => [Some(false), None, None, Some(false)],
                    "C(f)[`b`]:C(g)[`v`]:C(h)[`s`]" => [Some(false), None, None, Some(false)],
                    "C(f)[`c`]:C(g)[`u`]:C(h)[`t`]" => [Some(false), None, None, Some(false)],
                )
                .unwrap(),
            ),
            // A numeric factor multiplies them into float columns
            (
                "C(f):C(g):x:C(h)",
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]:C(h)[`s`]:x" => [1.0, 0.0, 0.0, 0.0, 0.0],
                    "C(f)[`a`]:C(g)[`v`]:C(h)[`t`]:x" => [0.0, 2.0, 0.0, 0.0, 0.0],
                    "C(f)[`b`]:C(g)[`u`]:C(h)[`s`]:x" => [0.0, 0.0, 3.0, 0.0, 0.0],
                    "C(f)[`b`]:C(g)[`v`]:C(h)[`s`]:x" => [0.0, 0.0, 0.0, 4.0, 0.0],
                    "C(f)[`c`]:C(g)[`u`]:C(h)[`t`]:x" => [0.0, 0.0, 0.0, 0.0, 5.0],
                )
                .unwrap(),
                polars::df!(
                    "C(f)[`a`]:C(g)[`u`]:C(h)[`s`]:x" => [Some(5.0), None, None, Some(0.0)],
                    "C(f)[`a`]:C(g)[`v`]:C(h)[`t`]:x" => [Some(0.0), None, None, Some(8.0)],
                    "C(f)[`b`]:C(g)[`u`]:C(h)[`s`]:x" => [Some(0.0), None, None, Some(0.0)],
                    "C(f)[`b`]:C(g)[`v`]:C(h)[`s`]:x" => [Some(0.0), None, None, Some(0.0)],
                    "C(f)[`c`]:C(g)[`u`]:C(h)[`t`]:x" => [Some(0.0), None, None, Some(0.0)],
                )
                .unwrap(),
            ),
            // Combinations with the omitted level `a` have no column, but are false where they
            // were observed and null where they weren't
            (
                "C(f, omit='a'):C(g):C(h)",
                polars::df!(
                    "C(f, omit='a')[`b`]:C(g)[`u`]:C(h)[`s`]" => [false, false, true, false, false],
                    "C(f, omit='a')[`b`]:C(g)[`v`]:C(h)[`s`]" => [false, false, false, true, false],
                    "C(f, omit='a')[`c`]:C(g)[`u`]:C(h)[`t`]" => [false, false, false, false, true],
                )
                .unwrap(),
                polars::df!(
                    "C(f, omit='a')[`b`]:C(g)[`u`]:C(h)[`s`]" => [Some(false), None, None, Some(false)],
                    "C(f, omit='a')[`b`]:C(g)[`v`]:C(h)[`s`]" => [Some(false), None, None, Some(false)],
                    "C(f, omit='a')[`c`]:C(g)[`u`]:C(h)[`t`]" => [Some(false), None, None, Some(false)],
                )
                .unwrap(),
            ),
        ] {
            let fitted = fit(&format!("y ~ {source} - 1"), &training);
            let transformed = fitted.transform(&input).unwrap();

            for (model, expected) in [(&fitted, expected_fit), (&transformed, expected_transform)] {
                let frame = model.expression(Role::Independent).unwrap().frame();
                assert!(frame.equals_missing(&expected), "{source}");
                assert_eq!(frame.dtypes(), expected.dtypes(), "{source}");
            }
        }
    }

    /// Fits `formula` on `data` with `selection`, and returns the model and the fitted factors it
    /// is assembled from
    fn fit_factors(
        formula: &Formula,
        data: &DataFrame,
        selection: ColumnSelection,
    ) -> (FittedFormula, Vec<FittedFactor>) {
        let mut factors = fit_term_factors(&formula.all_terms(), data).unwrap();
        let model = formula.assemble(&mut factors, data, &selection).unwrap();
        (model, factors)
    }

    /// The fitted factors that transforming `data` with `model` assembles its terms from
    fn transformed_factors(model: &FittedFormula, data: &DataFrame) -> Vec<FittedFactor> {
        let terms = [Role::Dependent, Role::Independent]
            .into_iter()
            .flat_map(|role| model.terms(role))
            .map(FittedTerm::term)
            .collect::<Vec<_>>();
        let mut factors = transform_term_factors(&terms, data).unwrap();
        model.assemble(&mut factors, data).unwrap();
        factors
    }

    fn built_names(fitted: &FittedFactor) -> Vec<&str> {
        let built = fitted.output.columns().iter().flatten();
        built.map(|column| column.name().as_str()).collect()
    }

    /// The renderings of the calls among `factors` whose columns are built
    fn built_calls(factors: &[FittedFactor]) -> Vec<String> {
        factors
            .iter()
            .filter(|fitted| fitted.factor.call().is_some() && !built_names(fitted).is_empty())
            .map(|fitted| fitted.factor.render())
            .collect()
    }

    #[test]
    fn terms_share_the_interactions_of_their_categorical_factors() {
        use crate::transform::FIT_CALLS;

        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "a" => [1.0, 2.0, 3.0, 4.0],
            "b" => [4.0, 3.0, 2.0, 1.0],
            "f" => ["p", "p", "q", "q"],
            "g" => ["u", "v", "u", "v"],
            "h" => ["s", "s", "s", "t"],
        )
        .unwrap();
        // A categorical interaction builds its columns from its codes, so the columns of its
        // arguments are only built if a term keeps them
        for (source, fits, built) in [
            // Fits `C(f)`, `C(g)`, their interaction, and its interactions with `a` and with `b`
            (
                "y ~ a:C(f):C(g) + b:C(f):C(g)",
                5,
                &["C(f):C(g)", "C(f):C(g):a", "C(f):C(g):b"][..],
            ),
            // Fits `C(f)`, `C(g)`, `C(h)`, the interaction of `C(f)` and `C(g)`, and the
            // interaction of that interaction with `C(h)`
            (
                "y ~ C(f):C(g) + C(f):C(g):C(h)",
                5,
                &["C(f):C(g)", "C(f):C(g):C(h)"],
            ),
            // The term `C(g)` builds the indicator that it keeps, and its interaction with `a`,
            // which reads both, builds the other
            ("y ~ C(g)/a", 2, &["C(g)", "C(g):a"]),
        ] {
            let formulas = crate::parse(source).unwrap();
            let formula = formulas.iter().next().unwrap();
            // Fitting fits each transform call once
            FIT_CALLS.set(0);
            let (model, factors) = fit_factors(formula, &data, ColumnSelection::FullRank);
            assert_eq!(FIT_CALLS.get(), fits, "{source}");
            assert_eq!(built_calls(&factors), built, "{source}");

            // Transforming fits nothing and builds the same calls
            FIT_CALLS.set(0);
            let factors = transformed_factors(&model, &data);
            assert_eq!(FIT_CALLS.get(), 0, "{source}");
            assert_eq!(built_calls(&factors), built, "{source}");
        }
    }

    #[test]
    fn terms_share_the_interactions_of_their_numeric_factors() {
        use crate::transform::FIT_CALLS;

        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "a" => [1.0, 2.0, 3.0, 4.0],
            "b" => [4.0, 3.0, 2.0, 1.0],
            "c" => [2.0, 1.0, 4.0, 3.0],
            "f" => ["p", "p", "q", "q"],
            "g" => ["u", "v", "u", "v"],
        )
        .unwrap();
        for (source, calls) in [
            // The interaction of `a` and `b`, and its interaction with `c`
            ("y ~ a:b + a:b:c", 2),
            // `C(f)`, `C(g)`, the interaction of `a` and `b`, and the interactions of `C(f)` and of
            // `C(g)` with it
            ("y ~ a:b:C(f) + a:b:C(g)", 5),
        ] {
            // Fitting fits each transform call once
            FIT_CALLS.set(0);
            let model = fit(source, &data);
            assert_eq!(FIT_CALLS.get(), calls, "{source}");

            // Transforming fits nothing
            FIT_CALLS.set(0);
            model.transform(&data).unwrap();
            assert_eq!(FIT_CALLS.get(), 0, "{source}");
        }
    }

    /// The number of products that the mixed interactions among `factors` have built
    fn built_products(factors: &[FittedFactor]) -> usize {
        factors
            .iter()
            .filter(|fitted| {
                matches!(
                    &fitted.factor.kind,
                    FactorKind::Call {
                        transform: Transform::Interaction(_),
                        ..
                    }
                ) && fitted.output.codes().is_none()
            })
            .map(|fitted| built_names(fitted).len())
            .sum()
    }

    #[test]
    fn interactions_build_only_the_products_that_terms_keep() {
        // Every combination of the levels of `g1`, `g2` and `g3` occurs twice
        let rows = 0..72_usize;
        let data = polars::df!(
            "y" => rows.clone().map(|row| row as f64).collect::<Vec<_>>(),
            "a" => rows.clone().map(|row| (row * 7 % 11) as f64).collect::<Vec<_>>(),
            "b" => rows.clone().map(|row| (row * 5 % 13) as f64).collect::<Vec<_>>(),
            "g1" => rows.clone().map(|row| ["p", "q"][row % 2]).collect::<Vec<_>>(),
            "g2" => rows.clone().map(|row| ["r", "s", "t"][row % 3]).collect::<Vec<_>>(),
            "g3" => rows.map(|row| ["u", "v", "w", "x", "y", "z"][row / 6 % 6]).collect::<Vec<_>>(),
        )
        .unwrap();
        let formulas = crate::parse("y ~ a*b*C(g1)*C(g2)*C(g3)").unwrap();
        let formula = formulas.iter().next().unwrap();
        // The products are the columns of the terms with two or more factors, one of them numeric
        let kept_products = |model: &FittedFormula| -> usize {
            model
                .terms(Role::Independent)
                .iter()
                .filter(|term| {
                    let factors = term.factors();
                    factors.len() > 1 && factors.iter().any(|factor| !factor.is_categorical())
                })
                .map(|term| term.columns().count())
                .sum()
        };
        let (model, factors) = fit_factors(formula, &data, ColumnSelection::FullRank);
        let kept = kept_products(&model);
        assert_eq!(built_products(&factors), kept);

        // Keeping every candidate builds every product
        let (all, factors) = fit_factors(formula, &data, ColumnSelection::All);
        let candidates = kept_products(&all);
        assert_eq!(built_products(&factors), candidates);
        assert!(kept < candidates);

        // Transforming builds the products that fitting kept
        assert_eq!(built_products(&transformed_factors(&model, &data)), kept);
    }

    #[test]
    fn categorical_factors_build_only_the_requested_indicators() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x" => [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
            "g" => ["a", "b", "c", "a", "b", "c"],
            "h" => ["u", "u", "u", "v", "v", "v"],
        )
        .unwrap();
        for (sources, factor, expected) in [
            // The fixed effects absorb every indicator
            (&["y ~ x + C(g) | g"][..], "C(g)", &[][..]),
            (&["y ~ x + C(g)"], "C(g)", &["C(g)[`b`]", "C(g)[`c`]"]),
            // Without `x`, its interaction keeps the products of every indicator
            (
                &["y ~ C(g) + C(g):x"],
                "C(g)",
                &["C(g)[`a`]", "C(g)[`b`]", "C(g)[`c`]"],
            ),
            // With `x`, neither keeps the first level
            (&["y ~ x*C(g)"], "C(g)", &["C(g)[`b`]", "C(g)[`c`]"]),
            (
                &["y ~ x*C(g)*C(h)"],
                "C(g):C(h)",
                &["C(g)[`b`]:C(h)[`v`]", "C(g)[`c`]:C(h)[`v`]"],
            ),
            // The second formula adds the indicator that the first one doesn't keep
            (
                &["y ~ C(g)", "y ~ C(g) - 1"],
                "C(g)",
                &["C(g)[`a`]", "C(g)[`b`]", "C(g)[`c`]"],
            ),
            (
                &["y ~ C(g)*C(h)"],
                "C(g):C(h)",
                &["C(g)[`b`]:C(h)[`v`]", "C(g)[`c`]:C(h)[`v`]"],
            ),
        ] {
            let formulas = crate::parse_many(sources.iter().copied()).unwrap();
            let terms = formulas
                .iter()
                .flat_map(Formula::all_terms)
                .collect::<Vec<_>>();
            let mut factors = fit_term_factors(&terms, &data).unwrap();
            for (formula, source) in formulas.iter().zip(sources) {
                let model = formula
                    .assemble(&mut factors, &data, &ColumnSelection::FullRank)
                    .unwrap();
                // Each formula has the columns it has when fitted on its own
                let alone = fit(source, &data).frame().unwrap();
                assert!(model.frame().unwrap().equals_missing(&alone), "{source}");
            }
            let built = factors
                .iter()
                .find(|fitted| fitted.factor.render() == factor)
                .map(built_names)
                .unwrap();
            assert_eq!(built, expected, "{sources:?}");
        }
    }

    #[test]
    fn later_requests_add_the_missing_products() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x" => [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
            "g" => ["a", "b", "c", "a", "b", "c"],
        )
        .unwrap();
        let sources = ["y ~ x + C(g):x", "y ~ C(g):x"];
        let formulas = crate::parse_many(sources).unwrap();
        let terms = formulas
            .iter()
            .flat_map(Formula::all_terms)
            .collect::<Vec<_>>();
        let mut factors = fit_term_factors(&terms, &data).unwrap();
        // The first formula keeps the products for `b` and `c`, and the second adds the one for
        // `a`, which takes its place in the interaction's column order
        for ((formula, source), levels) in formulas
            .iter()
            .zip(sources)
            .zip([&["b", "c"][..], &["a", "b", "c"]])
        {
            let model = formula
                .assemble(&mut factors, &data, &ColumnSelection::FullRank)
                .unwrap();
            let interaction = factors
                .iter()
                .find(|fitted| fitted.factor.render() == "C(g):x")
                .unwrap();
            let names = levels
                .iter()
                .map(|level| format!("C(g)[`{level}`]:x"))
                .collect::<Vec<_>>();
            assert_eq!(built_names(interaction), names, "{source}");

            // Each formula has the columns it has when fitted on its own
            let [actual, expected] =
                [&model, &fit(source, &data)].map(|model| model.frame().unwrap());
            assert_eq!(actual.get_column_names(), expected.get_column_names());
            assert!(actual.equals_missing(&expected), "{source}");
        }
    }

    #[test]
    fn mixed_interactions_multiply_indicators_by_the_product_of_the_numeric_factors() {
        // In the first row, the product of `x` and `z` overflows to infinity
        let data = polars::df!(
            "y" => [1.0, 2.0],
            "f" => ["p", "q"],
            "x" => [1e200, -2.0],
            "z" => [1e200, 3.0],
        )
        .unwrap();
        let models = crate::parse("y ~ C(f):x:z - 1")
            .unwrap()
            .fit(&data, ColumnSelection::All)
            .unwrap();
        let fitted = models.iter().next().unwrap().clone();
        let transformed = fitted.transform(&data).unwrap();

        for model in [&fitted, &transformed] {
            let frame = model.expression(Role::Independent).unwrap().frame();
            let column = |name: &str| {
                frame
                    .column(name)
                    .unwrap()
                    .f64()
                    .unwrap()
                    .into_no_null_iter()
                    .collect::<Vec<_>>()
            };
            let p = column("C(f)[`p`]:x:z");
            assert_eq!(p[0], f64::INFINITY);
            // A false indicator keeps the sign of the product
            assert_eq!(p[1].to_bits(), (-0.0_f64).to_bits());
            let q = column("C(f)[`q`]:x:z");
            // A false indicator times an infinite product is NaN
            assert!(q[0].is_nan());
            assert_eq!(q[1], -6.0);
        }
    }

    #[test]
    fn interaction_columns_have_the_contributions_of_their_factors() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0],
            "f" => ["a", "a", "b", "b", "c"],
            "g" => ["u", "v", "u", "v", "u"],
            "h" => ["s", "t", "s", "s", "t"],
            "x" => [1.0, 2.0, 3.0, 4.0, 5.0],
        )
        .unwrap();
        // The name a column would have if it were named after its contributions
        let name = |column: &FormulaColumn| {
            column
                .contributions()
                .map(|contribution| match contribution.key() {
                    ComponentKey::None => contribution.factor().render(),
                    ComponentKey::Scalar(level) => {
                        format!(
                            "{}[`{}`]",
                            contribution.factor().render(),
                            level.as_any_value().get_str().unwrap()
                        )
                    }
                    ComponentKey::Tuple(_) => unreachable!("these factors have no tuple keys"),
                })
                .collect::<Vec<_>>()
                .join(":")
        };

        for source in [
            "y ~ C(f):C(g) - 1",
            "y ~ C(f):C(g):C(h) - 1",
            "y ~ C(f, omit='a'):x:C(g):C(h) - 1",
        ] {
            let models = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::All)
                .unwrap();
            for model in [
                models.iter().next().unwrap().clone(),
                models.iter().next().unwrap().transform(&data).unwrap(),
            ] {
                let columns = model
                    .columns(Role::Independent)
                    .unwrap()
                    .collect::<Vec<_>>();
                assert!(!columns.is_empty(), "{source}");
                for column in columns {
                    assert_eq!(column.data().name().as_str(), name(&column), "{source}");
                }
            }
        }
    }

    #[test]
    fn transformation_requires_exact_dtypes_for_bare_and_transformed_inputs() {
        let training = polars::df!("y" => [1.0, 2.0], "x" => [2_i32, 3]).unwrap();
        let changed = [
            polars::df!("y" => [1.0, 2.0], "x" => [2_i64, 3]).unwrap(),
            polars::df!("y" => [1.0, 2.0], "x" => [2.0_f64, 3.0]).unwrap(),
            polars::df!("y" => [1.0, 2.0], "x" => ["2", "3"]).unwrap(),
            polars::df!("y" => [1.0, 2.0], "x" => [true, false]).unwrap(),
        ];

        for (source, output_dtype) in [
            ("y ~ x - 1", DataType::Int32),
            ("y ~ log(x) - 1", DataType::Float64),
        ] {
            let models = crate::parse(source)
                .unwrap()
                .fit(&training, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();
            assert_eq!(
                model.expression(Role::Independent).unwrap().frame()[0].dtype(),
                &output_dtype
            );
            assert!(models.transform(&training).is_ok());

            for input in &changed {
                // Every transformation entry point must use the original fitted dtype.
                for result in [
                    models.transform(input).map(|_| ()),
                    model.transform(input).map(|_| ()),
                    model
                        .select(&[Role::Independent])
                        .unwrap()
                        .transform(input)
                        .map(|_| ()),
                ] {
                    let expected_message = format!(
                        "input `x`: expected {}, received {}",
                        DataType::Int32,
                        input.column("x").unwrap().dtype(),
                    );
                    // Check the public ModelError, including its FitError wrapper.
                    assert_eq!(result.as_ref().unwrap_err().to_string(), expected_message);
                    let Err(ModelError::Fit(crate::FitError::Transform(
                        error @ TransformError::InputTypeMismatch { .. },
                    ))) = result
                    else {
                        panic!("expected InputTypeMismatch for `{source}`");
                    };

                    assert_eq!(error.to_string(), expected_message);
                }
            }
        }
    }

    #[test]
    fn empty_batch_fits_without_models() {
        let data = polars::df!("y" => [1.0]).unwrap();
        let models = crate::parse_many(std::iter::empty())
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        assert!(models.is_empty());
    }

    #[test]
    fn argument_count_errors_identify_the_failing_call_before_transformation() {
        let data = DataFrame::default();
        for (source, expected) in [
            (
                "y ~ log(x) + add(x) + add(y, z)",
                "add(x): invalid argument count: expected at least 2, received 1",
            ),
            (
                "y ~ exp(log(x, x))",
                "log(x, x): invalid argument count: expected exactly 1, received 2",
            ),
            (
                "y ~ log(add(x, 2), x)",
                "log(add(2, x), x): invalid argument count: expected exactly 1, received 2",
            ),
            (
                "y ~ C(x, x)",
                "C(x, x): invalid argument count: expected exactly 1, received 2",
            ),
            (
                "y ~ C(x, x, omit='a')",
                "C(x, x, omit='a'): invalid argument count: expected exactly 1, received 2",
            ),
        ] {
            let error = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .err()
                .unwrap();
            assert!(matches!(
                error,
                ModelError::Validation(ValidationError::InvalidArgumentCount { .. })
            ));
            assert_eq!(error.to_string(), expected, "{source}");
        }
    }

    #[test]
    fn the_intercept_is_the_only_constant() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => [3.0, 5.0], "g" => ["a", "b"]).unwrap();
        for (source, constant) in [
            ("y ~ I(2) + x", "2"),
            ("y ~ {0} + x", "0"),
            ("y ~ I(2 + 3)", "add(2, 3)"),
            ("y ~ add(2, 3)", "add(2, 3)"),
            ("y ~ x:log(2)", "log(2)"),
            ("add(1, 2) ~ x", "add(1, 2)"),
        ] {
            let error = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .err()
                .unwrap();
            assert!(matches!(
                error,
                ModelError::Validation(ValidationError::ConstantFactor(_))
            ));
            assert_eq!(
                error.to_string(),
                format!("{constant} is constant, use the intercept `1` instead"),
                "{source}"
            );
        }
        for source in ["y ~ 1", "y ~ 0 + x", "y ~ I(x + 2)", "y ~ x | g[[2]]"] {
            let fitted = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::FullRank);
            assert!(fitted.is_ok(), "{source}");
        }
    }

    #[test]
    fn batch_fitting_validates_all_formulas_before_fitting() {
        use crate::transform::FIT_CALLS;

        let data = polars::df!("y" => [1.0], "x" => [2.0]).unwrap();
        for invalid_child in [false, true] {
            let mut specification = crate::parse("y ~ sw(log(x), sqrt(x, x))").unwrap();
            if invalid_child {
                let child = specification.formulas.pop().unwrap();
                specification.formulas[0]
                    .expressions
                    .get_mut(&Role::Independent)
                    .unwrap()
                    .children
                    .push(child);
            }
            FIT_CALLS.set(0);
            assert!(matches!(
                specification.fit(&data, ColumnSelection::FullRank),
                Err(ModelError::Validation(
                    ValidationError::InvalidArgumentCount { .. }
                ))
            ));
            assert_eq!(FIT_CALLS.get(), 0);
        }
    }

    mod multiple_estimation {
        use super::*;

        const INTERACTION: &str = "sqrt(exp(sqrt(g))):x";

        fn fixture() -> (Formulas, DataFrame) {
            let data = polars::df!(
                "y1" => [1.0, 2.0, 3.0], "y2" => [4.0, 5.0, 6.0],
                "g" => [Some(0.0), Some(1.0), None], "x" => [2.0, 3.0, 4.0],
                "w" => [7.0, 8.0, 9.0], "v" => [10.0, 11.0, 12.0],
            )
            .unwrap();
            let specification = crate::parse(
                "sw(y1, y2) ~ sw0(w, v) + sw(sqrt(exp(sqrt(g))):x, x:sqrt(exp(sqrt(g))))",
            )
            .unwrap();
            (specification, data)
        }

        #[test]
        fn preserves_model_contents_and_order() {
            let (specification, data) = fixture();
            assert_eq!(specification.len(), 6);
            let collection = specification.fit(&data, ColumnSelection::FullRank).unwrap();
            assert_eq!(collection.len(), 6);
            let expected_interaction = Column::new(
                INTERACTION.into(),
                [Some(2.0), Some(3.0 * std::f64::consts::E.sqrt()), None],
            );

            let cases: &[(&str, &str, &[&str])] = &[
                ("y1 ~ sqrt(exp(sqrt(g))):x", "y1", &["1", INTERACTION]),
                (
                    "y1 ~ w + sqrt(exp(sqrt(g))):x",
                    "y1",
                    &["1", "w", INTERACTION],
                ),
                (
                    "y1 ~ v + sqrt(exp(sqrt(g))):x",
                    "y1",
                    &["1", "v", INTERACTION],
                ),
                ("y2 ~ sqrt(exp(sqrt(g))):x", "y2", &["1", INTERACTION]),
                (
                    "y2 ~ w + sqrt(exp(sqrt(g))):x",
                    "y2",
                    &["1", "w", INTERACTION],
                ),
                (
                    "y2 ~ v + sqrt(exp(sqrt(g))):x",
                    "y2",
                    &["1", "v", INTERACTION],
                ),
            ];
            // Every variable is null in the row with a null `g`
            let mut expected_columns = data
                .take(&polars::prelude::IdxCa::from_iter([Some(0), Some(1), None]))
                .unwrap();
            expected_columns
                .with_column(Column::new("1".into(), [1.0; 3]))
                .unwrap();
            expected_columns.with_column(expected_interaction).unwrap();

            for (model, &(source, response, names)) in collection.iter().zip(cases) {
                let expected_formula = crate::parse(source).unwrap();
                assert_eq!(
                    model.formula(),
                    expected_formula.iter().next().unwrap(),
                    "{source}"
                );
                assert_eq!(
                    model
                        .expression(Role::Dependent)
                        .unwrap()
                        .frame()
                        .get_column_names(),
                    [response]
                );
                assert!(
                    model.expression(Role::Dependent).unwrap().frame()[0]
                        .equals_missing(expected_columns.column(response).unwrap())
                );
                let frame = model.expression(Role::Independent).unwrap().frame();
                assert_eq!(frame.get_column_names(), names);
                for name in names {
                    assert!(
                        frame
                            .column(name)
                            .unwrap()
                            .equals_missing(expected_columns.column(name).unwrap()),
                        "{source}: {name}"
                    );
                }
            }
        }

        #[test]
        fn transforms_nested_transforms_once_per_batch() {
            use crate::transform::FIT_CALLS;

            let data =
                polars::df!("y" => [1.0, 2.0], "g" => [0.0, 1.0], "x" => [3.0, 4.0]).unwrap();
            let specification = crate::parse("y ~ sqrt(exp(sqrt(g))) + sw0(x)").unwrap();
            assert_eq!(specification.len(), 2);
            FIT_CALLS.set(0);
            let models = specification.fit(&data, ColumnSelection::FullRank).unwrap();
            // Both sqrt calls and exp each fit once across all models.
            assert_eq!(FIT_CALLS.get(), 3);

            FIT_CALLS.set(0);
            models.transform(&data).unwrap();
            // Transforming the fitted models fits nothing.
            assert_eq!(FIT_CALLS.get(), 0);
        }

        #[test]
        fn shares_column_buffers_across_models() {
            let data =
                polars::df!("y" => [1.0, 2.0], "x" => [3.0, 4.0], "z" => [5.0, 6.0]).unwrap();
            let specification = crate::parse("y ~ x:z + sw0(x)").unwrap();
            let collection = specification.fit(&data, ColumnSelection::FullRank).unwrap();
            assert_eq!(collection.len(), 2);
            let mut models = collection.iter();
            let first = models.next().unwrap();
            let second = models.next().unwrap();
            let values_ptr = |column: &polars::prelude::Column| {
                column
                    .f64()
                    .unwrap()
                    .downcast_iter()
                    .next()
                    .unwrap()
                    .values()
                    .as_ptr()
            };
            assert_eq!(
                values_ptr(
                    first
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .column("x:z")
                        .unwrap()
                ),
                values_ptr(
                    second
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .column("x:z")
                        .unwrap()
                ),
            );
            assert_eq!(
                values_ptr(&first.expression(Role::Dependent).unwrap().frame()[0]),
                values_ptr(&second.expression(Role::Dependent).unwrap().frame()[0])
            );
            assert_eq!(
                values_ptr(
                    second
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .column("x")
                        .unwrap()
                ),
                values_ptr(data.column("x").unwrap())
            );
        }

        #[test]
        fn transform_runs_once_and_shares_all_columns() {
            use crate::transform::FIT_CALLS;

            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0, 4.0],
                "g" => [Some("c"), Some("a"), Some("b"), None],
                "x" => [Some(5.0), Some(6.0), Some(7.0), None],
                "z" => [2.0; 4],
            )
            .unwrap();
            let input = polars::df!(
                "y" => [4.0, 3.0, 2.0, 1.0],
                "g" => [Some("b"), Some("c"), None, Some("a")],
                "x" => [Some(8.0), None, Some(9.0), Some(10.0)],
                "z" => [3.0; 4],
            )
            .unwrap();

            // A formula with `*z` also has the interaction of its transform call with `z`
            for (source, width, calls) in [
                ("y ~ C(g) + sw0(x)", 3, 1),
                ("y ~ C(g, omit='a') + sw0(x)", 3, 1),
                ("y ~ (C(g, omit='a') + C(g, omit='a'))*z + sw0(x)", 6, 2),
                (
                    "y ~ (poly(x, degree=2, raw=true) + poly(x, raw=true, degree=2))*z + sw0(x)",
                    6,
                    2,
                ),
                (
                    "y ~ (poly(x, degree=2) + poly(x, raw=false, degree=2))*z + sw0(x)",
                    6,
                    2,
                ),
                (
                    "y ~ (poly(x) + poly(x, degree=1, raw=false))*z + sw0(x)",
                    4,
                    2,
                ),
            ] {
                let specification = crate::parse(source).unwrap();
                FIT_CALLS.set(0);
                let collection = specification.fit(&data, ColumnSelection::FullRank).unwrap();
                assert_eq!(FIT_CALLS.get(), calls, "{source}");

                FIT_CALLS.set(0);
                let applied = collection.transform(&input).unwrap();
                assert_eq!(FIT_CALLS.get(), 0, "{source}");

                for models in [&collection, &applied] {
                    assert_eq!(models.len(), 2);
                    let mut models = models
                        .iter()
                        .map(|model| model.expression(Role::Independent).unwrap().frame());
                    let first = models.next().unwrap();
                    let second = models.next().unwrap();
                    assert_eq!(first.shape(), (4, width), "{source}");
                    assert_eq!(second.shape(), (4, width + 1), "{source}");
                    let names = first.get_column_names();
                    assert_eq!(&second.get_column_names()[..width], names.as_slice());
                    assert_eq!(second.columns().last().unwrap().name().as_str(), "x");

                    for left in &first.columns()[1..] {
                        let right = second.column(left.name().as_str()).unwrap();
                        assert!(left.equals_missing(right), "{source}: {}", left.name());
                        // Sharing the Series shares both its values and validity buffers.
                        assert!(
                            Arc::ptr_eq(
                                &left.as_materialized_series().0,
                                &right.as_materialized_series().0,
                            ),
                            "{source}: {}",
                            left.name()
                        );
                    }
                }
            }
        }

        #[test]
        fn selected_model_outlives_specification_and_models() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0],
                "g" => [Some("a"), Some("b"), None],
                "x" => [2.0, 3.0, 4.0],
            )
            .unwrap();
            let specification = crate::parse("y ~ C(g) + sw0(x)").unwrap();
            let collection = specification.fit(&data, ColumnSelection::FullRank).unwrap();
            let retained = (&collection)
                .into_iter()
                .next()
                .unwrap()
                .select(&[Role::Independent])
                .unwrap();
            drop(specification);
            drop(collection);
            drop(data);

            let expected = polars::df!(
                "1" => [1.0; 3],
                "C(g)[`b`]" => [Some(false), Some(true), None],
            )
            .unwrap();
            assert!(
                retained
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected)
            );

            let fresh = polars::df!(
                "g" => [Some("b"), Some("a"), Some("unseen"), None],
            )
            .unwrap();
            let transformed = retained.transform(&fresh).unwrap();
            let expected = polars::df!(
                "1" => [1.0; 4],
                "C(g)[`b`]" => [Some(true), Some(false), None, None],
            )
            .unwrap();
            assert!(
                transformed
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&expected)
            );
        }
    }

    #[test]
    fn models_share_equivalent_interaction_buffers() {
        use crate::transform::FIT_CALLS;

        let specification = crate::parse_many([
            "g ~ sqrt(exp(sqrt(g))):x + w - 1",
            "g ~ x:sqrt(exp(sqrt(g))) + v - 1",
        ])
        .unwrap();
        let training = polars::df!(
            "g" => [0.0, 1.0], "x" => [2.0, 3.0],
            "w" => [6.0, 7.0], "v" => [8.0, 9.0],
        )
        .unwrap();
        FIT_CALLS.set(0);
        let models = specification
            .fit(&training, ColumnSelection::FullRank)
            .unwrap();
        // `sqrt`, `exp`, `sqrt` and the interaction with `x`, which both models share
        assert_eq!(FIT_CALLS.get(), 4);

        let assert_shared = |models: &crate::FittedFormulas, expected: &[Option<f64>]| {
            let designs = models
                .iter()
                .map(|model| model.expression(Role::Independent).unwrap())
                .collect::<Vec<_>>();
            let name = "sqrt(exp(sqrt(g))):x";
            assert_eq!(designs[0].frame().get_column_names(), [name, "w"]);
            assert_eq!(designs[1].frame().get_column_names(), [name, "v"]);
            let left = designs[0].frame()[0].f64().unwrap();
            let right = designs[1].frame()[0].f64().unwrap();
            assert_eq!(left.len(), expected.len());
            assert!(designs[0].frame()[0].equals_missing(&designs[1].frame()[0]));
            for (actual, expected) in left.iter().zip(expected) {
                match (actual, expected) {
                    (Some(actual), Some(expected)) => {
                        assert!((actual - expected).abs() < 1e-12);
                    }
                    (None, None) => {}
                    values => panic!("unexpected interaction values: {values:?}"),
                }
            }
            // Inspect the values buffer directly: cont_slice rejects nulls.
            let left = left.downcast_iter().next().unwrap().values();
            let right = right.downcast_iter().next().unwrap().values();
            assert_eq!(left.as_ptr(), right.as_ptr());
        };
        assert_shared(
            &models,
            &[Some(2.0), Some(3.0 * std::f64::consts::E.sqrt())],
        );

        let input = polars::df!(
            "g" => [Some(1.0), Some(0.0), None], "x" => [4.0, 5.0, 6.0],
            "w" => [7.0, 8.0, 9.0], "v" => [10.0, 11.0, 12.0],
        )
        .unwrap();
        FIT_CALLS.set(0);
        let applied = models.transform(&input).unwrap();
        assert_eq!(FIT_CALLS.get(), 0);
        assert_shared(
            &applied,
            &[Some(4.0 * std::f64::consts::E.sqrt()), Some(5.0), None],
        );
    }

    #[test]
    fn shared_factors_execute_once_and_retain_shared_nodes() {
        use crate::transform::FIT_CALLS;

        let training = polars::df!("g" => [0.0, 1.0, 0.0], "x" => [2.0, 3.0, 4.0]).unwrap();
        FIT_CALLS.set(0);
        let mut formula = crate::parse("sqrt(g) ~ sqrt(g):x + exp(sqrt(g)) - 1")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        let child = crate::parse("sqrt(g) ~ exp(sqrt(g)) - 1")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        formula
            .expressions
            .get_mut(&Role::Independent)
            .unwrap()
            .children
            .push(child);
        let models = Formulas::new(vec![formula])
            .fit(&training, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();
        // Each transform fits once across both local roles and the child: `sqrt`, `exp` and the
        // interaction of `sqrt(g)` with `x`
        assert_eq!(FIT_CALLS.get(), 3);

        let sqrt = model
            .expression(Role::Dependent)
            .unwrap()
            .terms()
            .first()
            .unwrap()
            .term
            .factors()
            .first()
            .unwrap();
        let independent = model.expression(Role::Independent).unwrap().terms();
        assert!(Arc::ptr_eq(
            sqrt,
            independent.first().unwrap().term.factors().first().unwrap()
        ));
        let FactorKind::Call { arguments, .. } =
            &independent[1].term.factors().first().unwrap().kind
        else {
            panic!("expected exp call");
        };
        assert!(Arc::ptr_eq(sqrt, &arguments[0]));
        let child = model
            .expression(Role::Independent)
            .unwrap()
            .children()
            .iter()
            .next()
            .unwrap();
        assert!(Arc::ptr_eq(
            sqrt,
            child
                .expression(Role::Dependent)
                .unwrap()
                .terms()
                .first()
                .unwrap()
                .term
                .factors()
                .first()
                .unwrap()
        ));
        assert!(Arc::ptr_eq(
            independent[1].term.factors().first().unwrap(),
            child
                .expression(Role::Independent)
                .unwrap()
                .terms()
                .first()
                .unwrap()
                .term
                .factors()
                .first()
                .unwrap()
        ));

        let input =
            polars::df!("g" => [Some(1.0), Some(0.0), None], "x" => [5.0, 6.0, 7.0]).unwrap();
        FIT_CALLS.set(0);
        let applied = model.transform(&input).unwrap();
        assert_eq!(FIT_CALLS.get(), 0);
        assert!(Arc::ptr_eq(
            sqrt,
            applied
                .expression(Role::Dependent)
                .unwrap()
                .terms()
                .first()
                .unwrap()
                .term
                .factors()
                .first()
                .unwrap(),
        ));
        assert!(Arc::ptr_eq(
            independent[1].term.factors().first().unwrap(),
            applied.expression(Role::Independent).unwrap().terms()[1]
                .term
                .factors()
                .first()
                .unwrap(),
        ));
        assert!(Arc::ptr_eq(
            sqrt,
            applied
                .expression(Role::Independent)
                .unwrap()
                .terms()
                .first()
                .unwrap()
                .term
                .factors()
                .first()
                .unwrap(),
        ));

        let expected_dependent = polars::df!("sqrt(g)" => [Some(1.0), Some(0.0), None]).unwrap();
        let expected_independent = polars::df!(
            "sqrt(g):x" => [Some(5.0), Some(0.0), None],
            "exp(sqrt(g))" => [Some(std::f64::consts::E), Some(1.0), None],
        )
        .unwrap();
        assert!(
            applied
                .expression(Role::Dependent)
                .unwrap()
                .frame()
                .equals_missing(&expected_dependent)
        );
        assert!(
            applied
                .expression(Role::Independent)
                .unwrap()
                .frame()
                .equals_missing(&expected_independent)
        );
        let child = applied
            .expression(Role::Independent)
            .unwrap()
            .children()
            .iter()
            .next()
            .unwrap();
        assert!(
            child
                .expression(Role::Dependent)
                .unwrap()
                .frame()
                .equals_missing(&expected_dependent)
        );
        assert!(
            child
                .expression(Role::Independent)
                .unwrap()
                .frame()
                .equals_missing(&expected_independent.select(["exp(sqrt(g))"]).unwrap())
        );
    }

    #[test]
    fn separate_fittings_learn_independent_state() {
        let specification = crate::parse("y ~ C(g) - 1").unwrap();
        let first_training = polars::df!("y" => [1.0, 2.0], "g" => ["a", "b"]).unwrap();
        let second_training = polars::df!("y" => [1.0, 2.0], "g" => ["b", "c"]).unwrap();
        let first = specification
            .fit(&first_training, ColumnSelection::FullRank)
            .unwrap()
            .select(&[Role::Independent])
            .unwrap();
        let second = specification
            .fit(&second_training, ColumnSelection::FullRank)
            .unwrap()
            .select(&[Role::Independent])
            .unwrap();

        let input = polars::df!("g" => ["a", "b", "c"]).unwrap();
        let expected_first = polars::df!(
            "C(g)[`a`]" => [Some(true), Some(false), None],
            "C(g)[`b`]" => [Some(false), Some(true), None],
        )
        .unwrap();
        let expected_second = polars::df!(
            "C(g)[`b`]" => [None, Some(true), Some(false)],
            "C(g)[`c`]" => [None, Some(false), Some(true)],
        )
        .unwrap();
        for (models, expected) in [(&first, &expected_first), (&second, &expected_second)] {
            let transformed = models.transform(&input).unwrap();
            let frame = transformed
                .iter()
                .next()
                .unwrap()
                .expression(Role::Independent)
                .unwrap()
                .frame();
            assert!(frame.equals_missing(expected));
        }
    }

    #[test]
    fn public_pipeline_types_remain_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<Formulas>();
        assert_send_sync::<Formula>();
        assert_send_sync::<crate::FittedFormulas>();
        assert_send_sync::<FittedFormula>();
    }

    #[test]
    fn planning_deduplicates_factors_across_formula_sides() {
        for (source, count) in [
            ("log(x) ~ log(x) - 1", 2),
            ("C(x) ~ C(x) - 1", 2),
            ("C(x, omit='a') ~ C(x, omit='a') - 1", 2),
            // The two sides share the interaction of `C(x)` and `z`
            ("C(x):z ~ z:C(x) - 1", 4),
            // The two sides share the interaction of `C(x, omit='a')` and `C(z)`
            ("C(x, omit='a'):C(z) ~ C(z):C(x, omit='a') - 1", 5),
            ("poly(x, raw=true) ~ poly(x, degree=1, raw=true) - 1", 2),
            ("poly(x) ~ poly(x, degree=1, raw=false) - 1", 2),
            ("poly(x, degree=2) ~ poly(x, raw=false, degree=2) - 1", 2),
        ] {
            let formula = crate::parse(source).unwrap().iter().next().unwrap().clone();
            let terms = formula.expressions[&Role::Dependent]
                .terms
                .iter()
                .chain(&formula.expressions[&Role::Independent].terms)
                .collect::<Vec<_>>();
            let scheduled = schedule_factors(&terms, true);

            assert_eq!(scheduled.len(), count, "{source}");
            assert_eq!(scheduled[0].as_ref(), &Factor::from("x"));
            assert_eq!(
                formula.expressions[&Role::Dependent]
                    .terms
                    .first()
                    .unwrap()
                    .factors()
                    .first()
                    .unwrap(),
                formula.expressions[&Role::Independent]
                    .terms
                    .first()
                    .unwrap()
                    .factors()
                    .first()
                    .unwrap(),
                "{source}"
            );
            for factor in formula.expressions[&Role::Dependent].terms[0]
                .factors()
                .iter()
                .chain(
                    formula.expressions[&Role::Independent]
                        .terms
                        .first()
                        .unwrap()
                        .factors(),
                )
            {
                assert_eq!(
                    scheduled.iter().filter(|entry| *entry == factor).count(),
                    1,
                    "{source}: {}",
                    factor.render()
                );
            }
        }
    }

    #[test]
    fn planning_orders_dependencies_before_parents() {
        let expressions = parse_expression.parse("log(x) + sqrt(log(x))").unwrap();
        let expression = expressions.first().unwrap();
        let scheduled = schedule_factors(&expression.terms.iter().collect::<Vec<_>>(), true);

        assert_eq!(scheduled.len(), 3);
        assert_eq!(scheduled[0].as_ref(), &Factor::from("x"));
        assert_eq!(
            &scheduled[1],
            expression.terms.first().unwrap().factors().first().unwrap()
        );
        assert_eq!(
            &scheduled[2],
            expression.terms[1].factors().first().unwrap()
        );
    }

    #[test]
    fn planning_preserves_repeated_arguments() {
        let expressions = parse_expression.parse("sub(x, x)").unwrap();
        let expression = expressions.first().unwrap();
        let scheduled = schedule_factors(&expression.terms.iter().collect::<Vec<_>>(), true);

        assert_eq!(scheduled.len(), 2);
        let FactorKind::Call { arguments, .. } = &scheduled[1].kind else {
            panic!("expected sub call");
        };

        assert_eq!(arguments.len(), 2);
        assert_eq!(arguments[0], scheduled[0]);
        assert_eq!(arguments[1], scheduled[0]);
    }

    #[test]
    fn planning_distinguishes_argument_order() {
        let expressions = parse_expression.parse("sub(x, y) + sub(y, x)").unwrap();
        let expression = expressions.first().unwrap();
        let scheduled = schedule_factors(&expression.terms.iter().collect::<Vec<_>>(), true);

        assert_eq!(scheduled.len(), 4);
        assert_eq!(scheduled[0].as_ref(), &Factor::from("x"));
        assert_eq!(scheduled[1].as_ref(), &Factor::from("y"));
        assert_eq!(
            &scheduled[2],
            expression.terms.first().unwrap().factors().first().unwrap()
        );
        assert_eq!(
            &scheduled[3],
            expression.terms[1].factors().first().unwrap()
        );
        assert_ne!(scheduled[2], scheduled[3]);
    }

    #[test]
    fn planning_distinguishes_transform_parameters() {
        for (source, input) in [
            ("C(g, omit='a') + C(g, omit='b')", "g"),
            ("poly(x) + poly(x, degree=2)", "x"),
            ("poly(x, raw=true) + poly(x, degree=2, raw=true)", "x"),
            (
                "poly(x, degree=2, raw=false) + poly(x, degree=2, raw=true)",
                "x",
            ),
        ] {
            let expressions = parse_expression.parse(source).unwrap();
            let expression = expressions.first().unwrap();
            let scheduled = schedule_factors(&expression.terms.iter().collect::<Vec<_>>(), true);

            assert_eq!(scheduled.len(), 3, "{source}");
            assert_eq!(scheduled[0].as_ref(), &Factor::from(input));
            assert_eq!(
                &scheduled[1],
                expression.terms.first().unwrap().factors().first().unwrap()
            );
            assert_eq!(
                &scheduled[2],
                expression.terms[1].factors().first().unwrap()
            );
            assert_ne!(scheduled[1], scheduled[2]);
        }
    }

    #[test]
    fn planning_excludes_cancelled_factors_and_intercepts() {
        let formula = crate::parse("y ~ sqrt(x) - sqrt(x) + 1")
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .clone();
        let independent = formula.expressions[&Role::Independent]
            .terms
            .iter()
            .collect::<Vec<_>>();
        let terms = formula.expressions[&Role::Dependent]
            .terms
            .iter()
            .chain(independent.iter().copied())
            .collect::<Vec<_>>();
        let scheduled = schedule_factors(&terms, true);

        assert_eq!(scheduled.len(), 1);
        assert_eq!(scheduled[0].as_ref(), &Factor::from("y"));
        assert!(schedule_factors(&independent, true).is_empty());
    }

    #[test]
    fn transform_preserves_fitted_column_selection_and_order() {
        let training = polars::df!(
            "y" => [1.0, 2.0, 3.0], "g" => ["a", "b", "c"], "x" => [1.0, 2.0, 3.0],
        )
        .unwrap();
        let models = crate::parse("y ~ C(g):x - 1")
            .unwrap()
            .fit(&training, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();
        let [candidates] = model.expression(Role::Independent).unwrap().terms() else {
            panic!("expected one interaction term");
        };
        // Keep the columns for levels c and b, in that order
        let kept = [2, 1];
        let names = kept.map(|index| candidates.columns.frame().columns()[index].name().clone());
        let fitted = FittedTerm {
            term: candidates.term.clone(),
            columns: MaterializedColumns::new(
                DataFrame::new(
                    training.height(),
                    kept.map(|index| candidates.columns.frame().columns()[index].clone())
                        .to_vec(),
                )
                .unwrap(),
                kept.map(|index| candidates.columns.metadata[index].clone())
                    .to_vec(),
            ),
        };
        let expression = FittedExpression::new(
            training.height(),
            vec![fitted],
            FittedFormulas::new(Vec::new()),
        )
        .unwrap();

        let input = polars::df!("g" => ["c", "b", "a"], "x" => [10.0, 20.0, 30.0]).unwrap();
        let terms = expression
            .terms()
            .iter()
            .map(FittedTerm::term)
            .collect::<Vec<_>>();
        let mut factors = transform_term_factors(&terms, &input).unwrap();
        let applied = expression.assemble(&mut factors, &input).unwrap();
        let frame = applied.frame();
        assert_eq!(frame.get_column_names(), names.iter().collect::<Vec<_>>());
        assert_eq!(
            frame[0].f64().unwrap().iter().collect::<Vec<_>>(),
            [Some(10.0), Some(0.0), Some(0.0)]
        );
        assert_eq!(
            frame[1].f64().unwrap().iter().collect::<Vec<_>>(),
            [Some(0.0), Some(20.0), Some(0.0)]
        );
    }

    #[test]
    fn intercept_is_first_and_included_once() {
        let data = polars::df!("y" => [2.0, 3.0], "x" => [4.0, 5.0]).unwrap();
        for source in ["y ~ x", "y ~ x + 1", "y ~ 1 + x + 1"] {
            let model = fit(source, &data);
            let frame = model.expression(Role::Independent).unwrap().frame();
            assert_eq!(frame.get_column_names(), ["1", "x"]);
            assert_eq!(
                frame[0].f64().unwrap().iter().collect::<Vec<_>>(),
                vec![Some(1.0), Some(1.0)]
            );
            assert_eq!(
                model
                    .expression(Role::Dependent)
                    .unwrap()
                    .frame()
                    .get_column_names(),
                ["y"]
            );
        }
    }

    #[test]
    fn intercept_addition_and_subtraction_follow_term_order() {
        let data = polars::df!("y" => [2.0], "x" => [3.0]).unwrap();
        let cases: &[(&str, &[&str])] = &[
            ("y ~ -1 + x", &["x"]),
            ("y ~ - 1 + x", &["x"]),
            ("y ~ x - 1", &["x"]),
            ("y ~ x - 1 + 1", &["1", "x"]),
            ("y ~ x - 1 + 1 - 1", &["x"]),
            ("y ~ 0", &[]),
            ("y ~ 0 + x", &["x"]),
            ("y ~ x + 0", &["x"]),
            ("y ~ x + 0 + 1", &["1", "x"]),
            ("y ~ x - 0", &["1", "x"]),
            ("y ~ x - 1 - 0", &["1", "x"]),
            ("y ~ -0 + x", &["1", "x"]),
        ];
        for &(source, expected) in cases {
            let model = fit(source, &data);
            let independent = model.expression(Role::Independent);

            if expected.is_empty() {
                assert!(independent.is_none(), "{source}");
            } else {
                assert_eq!(
                    independent.unwrap().frame().get_column_names(),
                    expected,
                    "{source}",
                );
            }
        }
    }

    #[test]
    fn grouped_subtraction_keeps_intercept_removal_local() {
        let data = polars::df!("y" => [2.0], "x" => [3.0], "z" => [4.0]).unwrap();
        let cases: &[(&str, &[&str])] = &[
            ("y ~ (x - 1)", &["1", "x"]),
            ("y ~ (1 + x - 1)", &["1", "x"]),
            ("y ~ (-1 + x)", &["1", "x"]),
            ("y ~ (0 + x)", &["1", "x"]),
            ("y ~ x - (z + 1)", &["x"]),
        ];
        for &(source, expected) in cases {
            let model = fit(source, &data);
            assert_eq!(
                model
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .get_column_names(),
                expected,
                "{source}"
            );
        }
    }

    #[test]
    fn intercept_name_differs_from_input_columns_named_like_it() {
        let data = polars::df!("y" => [2.0], "Intercept" => [3.0], "1" => [4.0]).unwrap();
        let model = fit("y ~ Intercept + `1`", &data);
        assert!(
            model
                .expression(Role::Independent)
                .unwrap()
                .frame()
                .equals_missing(
                    &polars::df!("1" => [1.0], "Intercept" => [3.0], "`1`" => [4.0]).unwrap()
                )
        );
    }

    #[test]
    fn intercept_uses_new_input_height_on_transformation() {
        let training = polars::df!("y" => [2.0, 3.0]).unwrap();
        let model = fit("y ~ 1", &training);
        for values in [vec![4.0], vec![4.0, 5.0, 6.0], vec![]] {
            let height = values.len();
            let input = polars::df!("y" => values).unwrap();
            let output = model.transform(&input).unwrap();
            let frame = output.expression(Role::Independent).unwrap().frame();
            assert_eq!(frame.shape(), (height, 1));
            assert_eq!(
                frame[0].f64().unwrap().iter().collect::<Vec<_>>(),
                vec![Some(1.0); height]
            );
            let Column::Scalar(column) = &frame[0] else {
                panic!("intercept must retain scalar storage");
            };
            assert_eq!(column.scalar(), &Scalar::from(1.0_f64));
        }
    }

    #[test]
    fn cancelled_terms_preserve_model_row_counts() {
        let specification = crate::parse("y ~ x-x-1").unwrap();
        for values in [vec![1.0, 2.0, 3.0], vec![]] {
            let height = values.len();
            let data = polars::df!("y" => values.clone(), "x" => values).unwrap();
            let models = specification.fit(&data, ColumnSelection::FullRank).unwrap();
            let model = models.iter().next().unwrap();
            assert_eq!(
                model.expression(Role::Dependent).unwrap().frame().shape(),
                (height, 1)
            );
            assert!(model.expression(Role::Independent).is_none());
            let input = polars::df!("y" => [4.0, 5.0]).unwrap();
            let transformed = model.transform(&input).unwrap();
            assert_eq!(
                transformed
                    .expression(Role::Dependent)
                    .unwrap()
                    .frame()
                    .height(),
                2
            );
            assert!(transformed.expression(Role::Independent).is_none());
        }
    }

    #[test]
    fn interaction_identity_preserves_function_argument_order() {
        let expressions = parse_expression.parse("sub(a,b):x + x:sub(b,a)").unwrap();
        let expression = expressions.first().unwrap();
        assert_eq!(expression.terms.len(), 2);
    }

    #[test]
    fn interactions_have_one_factor_order_however_written() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "x" => [1.0, 2.0, 3.0, 4.0],
            "g" => ["a", "a", "b", "b"],
            "h" => ["c", "d", "c", "d"],
        )
        .unwrap();
        for (sources, expected) in [
            (
                &[
                    "y ~ x:C(g) - 1",
                    "y ~ C(g):x - 1",
                    "y ~ x:C(g) + C(g):x - 1",
                ][..],
                "y ~ C(g):x - 1",
            ),
            (
                &["y ~ C(h):C(g) - 1", "y ~ C(g):C(h) - 1"],
                "y ~ C(g):C(h) - 1",
            ),
            (
                &["y ~ x:C(h):C(g) - 1", "y ~ C(g):x:C(h) - 1"],
                "y ~ C(g):C(h):x - 1",
            ),
        ] {
            let models = sources
                .iter()
                .map(|source| fit(source, &data))
                .collect::<Vec<_>>();
            for (source, model) in sources.iter().zip(&models) {
                assert_eq!(model.formula().to_string(), expected, "{source}");
                // Fitted separately, each model names and orders its columns as the first does
                assert!(
                    model
                        .expression(Role::Independent)
                        .unwrap()
                        .frame()
                        .equals_missing(models[0].expression(Role::Independent).unwrap().frame()),
                    "{source}"
                );
            }
        }
    }

    fn assert_requires_one_argument(make_transform: impl Fn() -> Transform) {
        for count in [0, 1, 2, 3] {
            let arguments = (0..count)
                .map(|index| Arc::new(Factor::from(format!("x{index}").as_str())))
                .collect();

            let factor = Factor {
                kind: FactorKind::Call {
                    transform: make_transform(),
                    arguments,
                },
            };

            let result = factor.validate();

            if count == 1 {
                assert!(
                    result.is_ok(),
                    "{factor:?}: expected success, got {result:?}",
                );
            } else {
                assert!(
                    matches!(
                        result,
                        Err(ValidationError::InvalidArgumentCount {
                            expected: ArgumentCount::Exactly(1),
                            actual,
                            ..
                        }) if actual == count
                    ),
                    "{factor:?}: expected an argument-count error, got {result:?}",
                );
            }
        }
    }

    #[test]
    fn log_requires_exactly_one_argument() {
        assert_requires_one_argument(|| Transform::Expression(ExpressionTransform::LOG));
    }

    #[test]
    fn exp_requires_exactly_one_argument() {
        assert_requires_one_argument(|| Transform::Expression(ExpressionTransform::EXP));
    }

    #[test]
    fn polynomial_requires_exactly_one_argument() {
        assert_requires_one_argument(|| {
            Transform::Poly(Fit::Unfitted(
                PolynomialDefinition::from_parameters(None, None).unwrap(),
            ))
        });
    }

    #[test]
    fn categorical_requires_exactly_one_argument() {
        assert_requires_one_argument(|| {
            Transform::C(Fit::Unfitted(CategoricalDefinition::new(None, None)))
        });

        assert_requires_one_argument(|| {
            Transform::C(Fit::Unfitted(CategoricalDefinition::new(
                Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(1_i64)))),
                None,
            )))
        });
    }

    #[test]
    fn integer_encoding_requires_at_least_one_argument_and_allows_repetition() {
        for count in [0, 1, 2, 3, 16] {
            let factor = Factor {
                kind: FactorKind::Call {
                    transform: Transform::F(Fit::Unfitted(IntegerEncodingDefinition)),
                    arguments: (0..count).map(|_| Arc::new(Factor::from("x"))).collect(),
                },
            };
            let result = factor.validate();
            if count == 0 {
                assert!(matches!(
                    result,
                    Err(ValidationError::InvalidArgumentCount {
                        expected: ArgumentCount::AtLeast(1),
                        actual: 0,
                        ..
                    })
                ));
            } else {
                assert!(result.is_ok(), "{count} arguments: {result:?}");
            }
        }
    }

    #[test]
    fn integer_encoding_rejects_expanding_arguments_in_any_position() {
        for position in 0..3 {
            let mut arguments: Vec<_> = (0..3).map(|_| Arc::new(Factor::from("x"))).collect();
            arguments[position] = Arc::new(Factor {
                kind: FactorKind::Call {
                    transform: Transform::C(Fit::Unfitted(CategoricalDefinition::new(None, None))),
                    arguments: vec![Arc::new(Factor::from("group"))],
                },
            });
            let factor = Factor {
                kind: FactorKind::Call {
                    transform: Transform::F(Fit::Unfitted(IntegerEncodingDefinition)),
                    arguments,
                },
            };
            assert!(matches!(
                factor.validate(),
                Err(ValidationError::InvalidTransformComposition)
            ));
        }
    }

    #[test]
    fn model_transformation_reuses_fitted_integer_encoding() {
        let training = polars::df!(
            "y" => [1.0, 2.0, 3.0],
            "f1" => ["a", "b", "a"],
            "f2" => [1_i32, 1, 2],
        )
        .unwrap();
        let input = polars::df!(
            "y" => [4.0, 5.0, 6.0, 7.0],
            "f1" => ["a", "b", "a", "unseen"],
            "f2" => [2_i32, 1, 1, 1],
        )
        .unwrap();
        let model = fit("y ~ -1 | f1:f2", &training);
        let transformed = model.transform(&input).unwrap();
        let output = transformed.expression(Role::FixedEffect).unwrap().frame();

        assert_eq!(output.shape(), (4, 1));
        assert_eq!(
            output.get_column_names(),
            ["G(f1:f2, intercept=true)[group]"]
        );
        assert_eq!(output[0].dtype(), &DataType::UInt32);
        assert_eq!(
            output[0].u32().unwrap().iter().collect::<Vec<_>>(),
            vec![Some(2), Some(1), Some(0), None]
        );
        assert_eq!(
            transformed.expression(Role::Dependent).unwrap().frame()[0].len(),
            4
        );

        let original = model.expression(Role::FixedEffect).unwrap().frame()[0]
            .u32()
            .unwrap()
            .iter()
            .collect::<Vec<_>>();
        assert_eq!(original, vec![Some(0), Some(1), Some(2)]);
        assert!(
            model
                .terms(Role::FixedEffect)
                .iter()
                .map(FittedTerm::term)
                .eq(transformed
                    .terms(Role::FixedEffect)
                    .iter()
                    .map(FittedTerm::term))
        );
    }

    #[test]
    fn nested_fitting_matches_explicit_transform_composition() {
        let training = polars::df!(
            "y" => [1.0, 2.0, 3.0],
            "f1" => [0.0, 1.0, 0.0],
            "f2" => [1.0, 1.0, 2.0],
        )
        .unwrap();
        let input = polars::df!(
            "y" => [4.0, 5.0, 6.0, 7.0],
            "f1" => [0.0, 1.0, 2.0, 1.0],
            "f2" => [2.0, 1.0, 1.0, 2.0],
        )
        .unwrap();
        let model = fit("y ~ exp(add(f1, f2)) - 1", &training);
        let transformed = model.transform(&input).unwrap();

        let inner = Transform::Expression(ExpressionTransform::ADD);
        let outer = Transform::Expression(ExpressionTransform::EXP);

        for (data, design) in [
            (&training, model.expression(Role::Independent).unwrap()),
            (&input, transformed.expression(Role::Independent).unwrap()),
        ] {
            let inputs = [
                data.column("f1").unwrap().clone(),
                data.column("f2").unwrap().clone(),
            ]
            .map(FactorData::from);
            let summed = inner.transform(&inputs.each_ref()).unwrap();
            let expected = outer.transform(&[&summed]).unwrap();
            assert_eq!(design.frame(), &expected.frame());
        }
    }

    #[test]
    fn categorical_factors_come_first_in_interactions() {
        // `A` sorts before `C(g)`
        let formulas = crate::parse("y ~ A:C(g)").unwrap();
        assert_eq!(
            formulas.iter().next().unwrap().to_string(),
            "y ~ 1 + C(g):A"
        );
    }

    #[test]
    fn omitted_levels_of_the_second_factor_have_no_interaction_columns() {
        let data = polars::df!(
            "y" => [1.0; 4], "f" => ["p", "p", "q", "q"], "g" => ["u", "v", "u", "v"],
        )
        .unwrap();
        let model = fit("y ~ C(f):C(g, omit='u') - 1", &data);
        assert_eq!(
            independent_names(&model),
            [
                "C(f)[`p`]:C(g, omit='u')[`v`]",
                "C(f)[`q`]:C(g, omit='u')[`v`]"
            ]
        );
    }

    #[test]
    fn products_of_integer_columns_do_not_overflow() {
        let data = polars::df!("y" => [1.0], "i" => [100_000_i32], "j" => [100_000_i32]).unwrap();
        let frame = fit("y ~ i:j - 1", &data).frame().unwrap();
        let product = frame.column("i:j").unwrap().get(0).unwrap();
        assert_eq!(product, AnyValue::Float64(1e10));
    }

    #[test]
    fn string_columns_are_encoded_in_every_formula() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => [1.0, 2.0], "g" => ["u", "v"]).unwrap();
        let models = crate::parse("y ~ sw(x, g) - 1").unwrap();
        let models = models.fit(&data, ColumnSelection::FullRank).unwrap();
        let second = models.iter().nth(1).unwrap();
        assert_eq!(independent_names(second), ["C(g)[`u`]", "C(g)[`v`]"]);
    }

    #[test]
    fn long_labels_with_a_common_prefix_are_different_levels() {
        let data =
            polars::df!("y" => [1.0, 2.0], "g" => ["a common prefix 1", "a common prefix 2"])
                .unwrap();
        assert_eq!(independent_names(&fit("y ~ C(g) - 1", &data)).len(), 2);
    }

    #[test]
    fn float_levels_are_named_in_full() {
        let data = polars::df!("y" => [1.0], "d" => [123_456_789.125], "s" => [16_777_216_f32]);
        let data = data.unwrap();
        for (source, expected) in [
            ("y ~ C(d) - 1", "C(d)[`123456789.125`]"),
            ("y ~ C(s) - 1", "C(s)[`16777216.0`]"),
        ] {
            assert_eq!(independent_names(&fit(source, &data)), [expected]);
        }
    }

    #[test]
    fn contributions_render_with_their_level() {
        let data = polars::df!("y" => [1.0], "g" => ["u"]).unwrap();
        let model = fit("y ~ C(g) - 1", &data);
        let column = model.columns(Role::Independent).unwrap().next().unwrap();
        assert_eq!(column.contributions().next().unwrap().render(), "C(g)[`u`]");
    }

    #[test]
    fn validation_errors_describe_the_problem() {
        let data = polars::df!("y" => [1.0], "x" => [1.0], "g" => ["u"]).unwrap();
        for (source, expected) in [
            (
                "x ~ x",
                "term x occurs in both roles Dependent and Independent",
            ),
            (
                "y ~ log(C(g))",
                "an expanding transform cannot be used as a transform argument",
            ),
        ] {
            let formulas = crate::parse(source).unwrap();
            let error = formulas.fit(&data, ColumnSelection::FullRank).unwrap_err();
            assert_eq!(error.to_string(), expected);
        }
    }
}
