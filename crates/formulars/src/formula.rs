use crate::fit::{Definition, Fit, Mode};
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

    fn fit(&self, input: &Column) -> Result<VariableState, TransformError> {
        Ok(VariableState {
            dtype: input.dtype().clone(),
        })
    }

    fn transform(&self, state: &VariableState, input: &Column) -> Result<Column, TransformError> {
        if input.dtype() != &state.dtype {
            return Err(TransformError::InputTypeMismatch {
                name: input.name().clone(),
                expected: state.dtype.to_string(),
                actual: input.dtype().to_string(),
            });
        }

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

    /// Whether `other` is this factor; fitted factors have state and are compared by identity
    fn is_same(self: &Arc<Self>, other: &Arc<Self>) -> bool {
        if self.is_fitted() {
            Arc::ptr_eq(self, other)
        } else {
            self == other
        }
    }

    fn is_fitted(&self) -> bool {
        match &self.kind {
            FactorKind::Literal(_) => false,
            FactorKind::Variable(variable) => variable.state().is_some(),
            FactorKind::Call { arguments, .. } => {
                arguments.iter().any(|argument| argument.is_fitted())
            }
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
    ) -> Result<Vec<ColumnMetadata>, TransformError> {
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
                let state = interaction.fitted_state()?;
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
        kept: &BTreeSet<PlSmallStr>,
    ) -> Result<FittedTerm, ModelError> {
        let columns = match self.source() {
            Some(source) => {
                let candidates = &lookup_factor(transformed, source).metadata;
                let positions = (0..candidates.len())
                    .filter(|&position| kept.contains(&candidates[position].name))
                    .collect::<BTreeSet<_>>();
                build_factor(transformed, source, &positions)?;
                let source = lookup_factor(transformed, source);
                positions
                    .into_iter()
                    .map(|position| {
                        let column = source.output.columns()[position].clone();
                        let column = column.expect("the selected columns are built");
                        (column, source.metadata[position].clone())
                    })
                    .collect()
            }
            // The intercept's column is a constant column
            None => {
                let metadata = ColumnMetadata::intercept();
                let ones = Scalar::from(1.0_f64);
                let column = Column::new_scalar(metadata.name.clone(), ones, data.height());
                let kept = kept.contains(&metadata.name);
                kept.then_some((column, metadata)).into_iter().collect()
            }
        };
        let fitted = |factor: &Arc<Factor>| lookup_factor(transformed, factor);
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
        let empty = Self {
            terms: Vec::new(),
            children,
        };
        empty.merge(terms)
    }

    fn merge(mut self, terms: impl IntoIterator<Item = Term>) -> Self {
        for term in terms {
            let found = self.terms.iter_mut().find_map(|existing| {
                let combined = existing.absorb(&term)?;
                Some((existing, combined))
            });
            match found {
                Some((existing, combined)) => *existing = combined,
                None => self.terms.push(term),
            }
        }
        // Sort the intercept first
        self.terms.sort_by_key(|term| !term.is_intercept());
        self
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

    pub(crate) fn add(mut self, other: impl Into<Self>) -> Self {
        let other = other.into();
        self.children.extend(other.children);
        self.merge(other.terms)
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
                        Some(source) => &lookup_factor(factors, source).metadata,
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
                    .map(|term| term.assemble(factors, data, &kept))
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

    pub fn input_names(&self) -> BTreeSet<PlSmallStr> {
        let terms: Vec<&Term> = self.iter().flat_map(Formula::all_terms).collect();
        input_names(&terms)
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

        // Fit factors once across every formula
        let mut factors = evaluate_terms(&terms, data, Mode::Fit)?;

        let entries = lowered
            .iter()
            .map(|formula| formula.assemble(&mut factors, data, &selection))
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
                    .map(|argument| &lookup_factor(factors, argument).output)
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
}

#[derive(Clone, Debug)]
pub struct FittedTerm {
    term: Term,
    columns: Vec<(Column, ColumnMetadata)>,
}

impl FittedTerm {
    pub fn factors(&self) -> &[Arc<Factor>] {
        self.term.factors()
    }

    pub fn term(&self) -> &Term {
        &self.term
    }

    pub fn columns(&self) -> impl Iterator<Item = FormulaColumn<'_>> {
        self.columns.iter().map(|(data, metadata)| FormulaColumn {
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

        let ((codes, _), loadings) = self.columns.split_first()?;
        let loadings = loadings.iter().map(|(column, _)| column.clone()).collect();
        let loadings = DataFrame::new(codes.len(), loadings)
            .expect("the columns of a fitted term have the same height and unique names");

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
            .flat_map(|term| term.columns.iter().map(|(column, _)| column.clone()))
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
                let kept = term
                    .columns
                    .iter()
                    .map(|(_, column)| column.name.clone())
                    .collect();
                term.term.assemble(factors, data, &kept)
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

fn evaluate_factors(
    scheduled: &[Arc<Factor>],
    data: &DataFrame,
    mode: Mode,
) -> Result<Vec<FittedFactor>, ModelError> {
    let mut evaluated = Vec::with_capacity(scheduled.len());

    for factor in scheduled {
        let (fitted, arguments, output) = match &factor.kind {
            FactorKind::Literal(value) => {
                let column =
                    Column::new_scalar(factor.render().into(), value.clone(), data.height());
                (None, Vec::new(), column.into())
            }
            FactorKind::Variable(variable) => {
                let column = data
                    .column(variable.definition().name())
                    .map_err(TransformError::from)?;
                let (variable, column) = variable.evaluate(column, mode)?;
                (
                    variable.map(FactorKind::Variable),
                    Vec::new(),
                    column.into(),
                )
            }
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let arguments = arguments
                    .iter()
                    .map(|argument| lookup_factor(&evaluated, argument))
                    .collect::<Vec<_>>();
                let inputs = arguments
                    .iter()
                    .map(|argument| &argument.output)
                    .collect::<Vec<_>>();
                let (transform, output) = call_result(factor, transform.evaluate(&inputs, mode))?;
                let fitted = transform.map(|transform| FactorKind::Call {
                    transform,
                    arguments: arguments
                        .iter()
                        .map(|argument| Arc::clone(&argument.factor))
                        .collect(),
                });
                (fitted, arguments, output)
            }
        };
        let factor = match fitted {
            Some(kind) => Arc::new(Factor { kind }),
            None => Arc::clone(factor),
        };
        evaluated.push(FittedFactor::new(factor, &arguments, output)?);
    }
    Ok(evaluated)
}

/// Saves the fitted state of each factor in `terms`, in the order `restore_factors` reads them
pub(crate) fn save_factors(terms: &[&Term], output: &mut Vec<u8>) -> Result<(), ModelError> {
    for factor in schedule_factors(terms) {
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
    for factor in schedule_factors(terms) {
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
    let factors = evaluate_factors(&factors, &data, Mode::Transform)?;
    Ok((factors, data))
}

fn build_factor(
    scheduled: &mut [FittedFactor],
    factor: &Arc<Factor>,
    requested: &BTreeSet<usize>,
) -> Result<(), ModelError> {
    let position = scheduled
        .iter()
        .position(|entry| factor.is_same(&entry.factor))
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
            build_factor(earlier, argument, &columns)?;
        }
    }
    fitted.build(earlier, &columns)
}

fn call_result<T>(factor: &Factor, result: Result<T, impl Display>) -> Result<T, ModelError> {
    result.map_err(|error| ModelError::TransformCall(format!("{}: {error}", factor.render())))
}

fn schedule_factors(terms: &[&Term]) -> Vec<Arc<Factor>> {
    fn schedule(factor: &Arc<Factor>, scheduled: &mut Vec<Arc<Factor>>) {
        // Skip a factor that is already scheduled.
        if scheduled.iter().any(|entry| factor.is_same(entry)) {
            return;
        }
        // Traverse arguments of factor call recursively.
        if let FactorKind::Call { arguments, .. } = &factor.kind {
            for argument in arguments {
                schedule(argument, scheduled);
            }
        }
        // At this point, arguments have been scheduled before the parent factor.
        scheduled.push(Arc::clone(factor));
    }

    let mut scheduled = Vec::new();
    for term in terms {
        // Scheduling a term's source also schedules its factors
        if let Some(source) = term.source() {
            schedule(source, &mut scheduled);
        }
    }

    scheduled
}

pub(crate) fn input_names(terms: &[&Term]) -> BTreeSet<PlSmallStr> {
    schedule_factors(terms)
        .iter()
        .filter_map(|factor| factor.column().map(PlSmallStr::from))
        .collect()
}

pub(crate) fn evaluate_terms(
    terms: &[&Term],
    data: &DataFrame,
    mode: Mode,
) -> Result<Vec<FittedFactor>, ModelError> {
    let scheduled = schedule_factors(terms);
    let data = nullify_invalid_inputs(terms, &scheduled, data)?;
    if mode == Mode::Fit {
        // Lowering encodes each bare variable of a term whose column is a string, categorical, enum
        // or Boolean as `C`, so the remaining ones must be numeric. Transforming needs no check,
        // since a fitted variable rejects any dtype other than the one it was fitted with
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
    }
    let mut factors = evaluate_factors(&scheduled, &data, mode)?;
    if let Some(valid) = factor_validity(terms, &factors)? {
        for factor in &mut factors {
            factor.output.nullify_rows(&valid);
        }
    }
    Ok(factors)
}

fn factor_validity(
    terms: &[&Term],
    factors: &[FittedFactor],
) -> Result<Option<Bitmap>, TransformError> {
    let mut seen = HashSet::new();
    let columns = terms
        .iter()
        .flat_map(|term| term.factors())
        // `input_validity` checks the variables
        .filter(|factor| !matches!(factor.kind, FactorKind::Variable(_)))
        .map(|factor| &lookup_factor(factors, factor).output)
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
        .reduce(|left, right| &left & &right)
        .filter(|valid| valid.unset_bits() > 0))
}

fn nullify_invalid_inputs<'a>(
    terms: &[&Term],
    scheduled: &[Arc<Factor>],
    data: &'a DataFrame,
) -> Result<Cow<'a, DataFrame>, TransformError> {
    let inputs = scheduled
        .iter()
        .filter_map(|factor| factor.column())
        .map(|name| data.column(name).cloned())
        .collect::<PolarsResult<_>>()?;
    let inputs = DataFrame::new(data.height(), inputs)?;
    let Some(valid) = input_validity(terms, scheduled, &inputs)? else {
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

fn input_validity(
    terms: &[&Term],
    scheduled: &[Arc<Factor>],
    inputs: &DataFrame,
) -> PolarsResult<Option<Bitmap>> {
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

fn lookup_factor<'a>(transformed: &'a [FittedFactor], factor: &Arc<Factor>) -> &'a FittedFactor {
    transformed
        .iter()
        .find(|entry| factor.is_same(&entry.factor))
        .expect("factor must be transformed before its consumer")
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
    use crate::transform::FIT_CALLS;
    use polars::prelude::{CategoricalPhysical, Categories, FrozenCategories};

    fn formula(source: &str) -> Formula {
        parse_one(source).unwrap()
    }

    /// The first model of `source`, which keeps linearly dependent columns
    fn fit(source: &str, data: &DataFrame) -> FittedFormula {
        let models = crate::parse(source).unwrap();
        let models = models.fit(data, ColumnSelection::All).unwrap();
        models.iter().next().unwrap().clone()
    }

    fn is_rejected(source: &str, data: &DataFrame) -> bool {
        let formulas = crate::parse(source).unwrap();
        formulas.fit(data, ColumnSelection::All).is_err()
    }

    /// The names of the columns on the right-hand side
    fn names(model: &FittedFormula) -> Vec<&str> {
        let frame = model.expression(Role::Independent).unwrap().frame();
        frame
            .columns()
            .iter()
            .map(|column| column.name().as_str())
            .collect()
    }

    /// A column on the right-hand side as floats
    fn values(model: &FittedFormula, name: &str) -> Vec<Option<f64>> {
        let frame = model.expression(Role::Independent).unwrap().frame();
        let column = frame
            .column(name)
            .unwrap()
            .cast(&DataType::Float64)
            .unwrap();
        column.f64().unwrap().iter().collect()
    }

    fn variables(factors: &[Arc<Factor>]) -> Vec<&str> {
        factors
            .iter()
            .filter_map(|factor| factor.column())
            .collect()
    }

    #[test]
    fn children_belong_to_their_role() {
        let parent = formula("y ~ x + [x ~ z]");
        assert_eq!(parent.children(Role::Independent), [formula("x ~ z")]);
        assert!(parent.children(Role::Dependent).is_empty());
    }

    #[test]
    fn fixed_effects_have_a_group_and_loadings() {
        let formula = formula("y ~ x | firm:year[[x]]");
        let effect = formula.fixed_effects().next().unwrap();
        assert_eq!(variables(effect.group()), ["firm", "year"]);
        assert_eq!(variables(effect.loadings()), ["x"]);
    }

    #[test]
    fn formulas_are_found_however_they_are_written() {
        let formulas = crate::parse("y ~ sw(w, x + z) - 1").unwrap();
        let found = formulas.get_by_str(" y~z+x -1 ").unwrap();
        assert_eq!(found, formulas.iter().nth(1));
        assert_eq!(formulas.get_by_str("y ~ w - 1 + [a ~ b]").unwrap(), None);
    }

    #[test]
    fn several_formulas_cannot_be_looked_up_at_once() {
        let formulas = crate::parse("y ~ sw(x, z)").unwrap();
        assert!(formulas.get_by_str("y ~ sw(x, z)").is_err());
    }

    #[test]
    fn displayed_formulas_parse_to_the_same_formula() {
        for source in [
            "y ~ x",
            "y ~ x - 1",
            "0 + log(z)",
            "0 ~ 0 | firm",
            "`outcome value` ~ log(`1`) + log(`a``b`) + log(``) + log(`log(x)`) + log(`x:z`)",
            "y ~ add(x, 2) + add(x, 2.0) + add(x, 1e18) + add(x, 1.00001e18)",
            "y ~ C(`group name`, omit='a') + C(g, keep=['a', 'b']) + C(h, ref=1)",
            "y ~ C(x, omit=\"it's\", bin={\"b's\": [\"a\", 'say \"a\"'], 'c': 'c'})",
            "y ~ poly(x) + poly(x, 2) + poly(x, 2, raw=true)",
            "y ~ sw(x, z) | firm:year + `firm name`[[x]]",
            "y ~ x - 1 + [a ~ z - 1]",
            "y ~ [a ~ 0] - 1",
            "0 ~ x + [0 ~ z]",
            "[a ~ z] ~ x",
            "y ~ x + [a ~ z + [b ~ w - 1] | firm:year] + [`c[d]` ~ v] | region",
        ] {
            for formula in &crate::parse(source).unwrap() {
                let displayed = formula.to_string();
                assert_eq!(&parse_one(&displayed).unwrap(), formula, "{displayed}");
            }
        }
    }

    #[test]
    fn different_columns_have_different_names() {
        let data = polars::df!(
            "x" => [1.0, 2.0],
            "z" => [2.0, 3.0],
            "log(x)" => [4.0, 5.0],
            "x:z" => [7.0, 8.0],
            "1" => [10.0, 11.0],
            "g" => ["a", "a`]:C(h)[`b"],
            "h" => ["b", "c"],
            "b" => [true, false],
        )
        .unwrap();
        for (source, expected) in [
            ("1 + `1`", &["1", "`1`"][..]),
            ("log(x) + `log(x)` - 1", &["log(x)", "`log(x)`"]),
            ("x:z + `x:z` - 1", &["x:z", "`x:z`"]),
            (
                "pow(x, 1e18) + pow(x, 1.00001e18) - 1",
                &["pow(x, 1e18)", "pow(x, 1.00001e18)"],
            ),
            (
                "C(g) + C(g):C(h) - 1",
                &[
                    "C(g)[`a`]",
                    "C(g)[`a``]:C(h)[``b`]",
                    "C(g)[`a`]:C(h)[`b`]",
                    "C(g)[`a``]:C(h)[``b`]:C(h)[`c`]",
                ],
            ),
            (
                "C(h, omit='b') + C(h, keep=['c']) + C(h, bin={'c': ['b', 'c']}) - 1",
                &[
                    "C(h, omit='b')[`c`]",
                    "C(h, keep=['c'])[`c`]",
                    "C(h, bin={'c': ['b', 'c']})[`c`]",
                ],
            ),
            ("C(b) - 1", &["C(b)[`False`]", "C(b)[`True`]"]),
            ("C(x) - 1", &["C(x)[`1.0`]", "C(x)[`2.0`]"]),
        ] {
            assert_eq!(names(&fit(&format!("0 ~ {source}"), &data)), expected);
        }
    }

    #[test]
    fn contributions_name_the_parts_of_a_column() {
        let data =
            polars::df!("x" => [1.0, 2.0, 4.0], "g" => ["a", "a", "b"], "h" => ["u", "v", "v"])
                .unwrap();
        let model = fit("0 ~ x + C(g):C(h):poly(x, 2) - 1", &data);
        for column in model.columns(Role::Independent).unwrap() {
            let parts = column.contributions().map(FactorContribution::render);
            assert_eq!(
                column.data().name().as_str(),
                parts.collect::<Vec<_>>().join(":")
            );
        }
    }

    #[test]
    fn children_keep_their_order() {
        let data = polars::df!(
            "y" => [1.0], "x" => [2.0], "a" => [3.0], "z" => [4.0],
            "b" => [5.0], "w" => [6.0], "c" => [7.0], "v" => [8.0],
        )
        .unwrap();
        let fitted = fit("y ~ x + [a + [b ~ w - 1] ~ z - 1] + [c ~ v - 1]", &data);
        for model in [&fitted, &fitted.transform(&data).unwrap()] {
            let children = model.children(Role::Independent).iter().collect::<Vec<_>>();
            assert_eq!(names(children[0]), ["z"]);
            assert_eq!(names(children[1]), ["v"]);
            let grandchild = children[0].children(Role::Dependent).iter().next();
            assert_eq!(names(grandchild.unwrap()), ["w"]);
        }
    }

    #[test]
    fn a_selected_role_needs_only_its_own_columns() {
        let data = polars::df!("y" => [1.0], "x" => [2.0], "a" => [3.0], "z" => [4.0]).unwrap();
        let model = fit("y ~ x + [a ~ z - 1] - 1", &data);
        let selected = model.select(&[Role::Independent]).unwrap();
        let transformed = selected.transform(&data.drop("y").unwrap()).unwrap();
        assert_eq!(names(&transformed), ["x"]);
        let child = transformed.children(Role::Independent).iter().next();
        assert_eq!(names(child.unwrap()), ["z"]);
    }

    #[test]
    fn terms_on_both_sides_are_rejected() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 3.0], "g" => ["a", "b"]).unwrap();
        for source in [
            "log(x) ~ log(x)",
            "x:z ~ z:x",
            "g ~ C(g)",
            "x ~ z + [log(x) ~ log(x)]",
        ] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn terms_may_occur_in_a_formula_and_its_children() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 3.0]).unwrap();
        fit("x ~ log(z) + [log(z) ~ x]", &data);
    }

    #[test]
    fn arguments_with_several_columns_are_rejected() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 1.0], "g" => ["a", "b"]).unwrap();
        for source in [
            "0 ~ log(C(g))",
            "0 ~ exp(sub(x, poly(z)))",
            "0 ~ x + [z ~ log(C(g))]",
            "0 ~ x | g[poly(z)]",
        ] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn wrong_numbers_of_arguments_are_rejected() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 1.0]).unwrap();
        for source in [
            "0 ~ C(x, x)",
            "0 ~ add(add(x), z)",
            "0 ~ add(add(x, z))",
            "0 ~ sw(x, log(x, z))",
            "0 ~ x + [z ~ log(x, z)]",
        ] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn constants_other_than_the_intercept_are_rejected() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => [3.0, 5.0]).unwrap();
        for source in [
            "y ~ I(2) + x",
            "y ~ {0} + x",
            "y ~ I(2 + 3)",
            "y ~ x:log(2)",
            "y ~ sw(x, I(2))",
            "add(1, 2) ~ x",
        ] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn calls_and_loadings_may_contain_constants() {
        let data = polars::df!("x" => [3.0, 5.0], "g" => ["a", "b"]).unwrap();
        fit("0 ~ add(x, 2) | g[[2]]", &data);
    }

    #[test]
    fn errors_name_the_failing_call() {
        let data = polars::df!("x" => ["a", "b"]).unwrap();
        for (source, call) in [
            ("0 ~ exp(log(x))", "log(x)"),
            ("0 ~ exp(log(x, x))", "log(x, x)"),
        ] {
            let formulas = crate::parse(source).unwrap();
            let error = formulas.fit(&data, ColumnSelection::All).unwrap_err();
            assert!(error.to_string().starts_with(call), "{error}");
        }
    }

    #[test]
    fn text_and_boolean_columns_are_categorical() {
        let categories = Categories::random("test".into(), CategoricalPhysical::U32);
        let ordered = FrozenCategories::new(["a", "b"]).unwrap();
        let text = Column::new("g".into(), ["b", "a"]);
        for g in [
            text.clone(),
            text.cast(&DataType::from_categories(categories)).unwrap(),
            text.cast(&DataType::from_frozen_categories(ordered))
                .unwrap(),
            Column::new("g".into(), [true, false]),
        ] {
            let data = polars::df!("x" => [2.0, 3.0])
                .unwrap()
                .hstack(&[g])
                .unwrap();
            let model = fit("0 ~ g:x + [x ~ g]", &data);
            assert_eq!(model.formula(), &formula("0 ~ C(g):x + [x ~ C(g)]"));
        }
    }

    #[test]
    fn text_columns_are_categorical_in_every_formula() {
        let data = polars::df!("x" => [1.0, 2.0], "g" => ["a", "b"]).unwrap();
        let models = crate::parse("0 ~ sw(x, g) - 1").unwrap();
        let models = models.fit(&data, ColumnSelection::All).unwrap();
        let second = models.iter().nth(1).unwrap();
        assert_eq!(names(second), ["C(g)[`a`]", "C(g)[`b`]"]);
    }

    #[test]
    fn binary_columns_are_rejected() {
        let data = polars::df!("x" => [2.0, 3.0], "b" => [&b"a"[..], &b"b"[..]]).unwrap();
        for source in ["0 ~ b", "0 ~ x:b"] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn variables_keep_their_dtype() {
        let data = polars::df!("x" => [2_i32, 3]).unwrap();
        let model = fit("0 ~ x - 1", &data);
        let frame = model.expression(Role::Independent).unwrap().frame();
        assert_eq!(frame[0].dtype(), &DataType::Int32);
    }

    #[test]
    fn columns_are_found_by_name() {
        let model = fit(
            "0 ~ sub(x, z) - 1",
            &polars::df!("x" => [1.0], "z" => [2.0]).unwrap(),
        );
        let input = polars::df!("z" => [3.0], "x" => [7.0]).unwrap();
        let transformed = model.transform(&input).unwrap();
        assert_eq!(values(&transformed, "sub(x, z)"), [Some(4.0)]);
    }

    #[test]
    fn transforming_needs_every_column() {
        let model = fit(
            "0 ~ x + z",
            &polars::df!("x" => [1.0], "z" => [2.0]).unwrap(),
        );
        assert!(
            model
                .transform(&polars::df!("x" => [1.0]).unwrap())
                .is_err()
        );
    }

    #[test]
    fn transforming_rejects_another_dtype() {
        let [first, second] = [(); 2].map(|_| {
            DataType::from_categories(Categories::random("test".into(), CategoricalPhysical::U32))
        });
        let [forwards, backwards] = [["1", "2"], ["2", "1"]]
            .map(|levels| DataType::from_frozen_categories(FrozenCategories::new(levels).unwrap()));
        let x = Column::new("x".into(), ["1", "2"]);
        for (source, fitted, changed) in [
            ("x", DataType::Int32, DataType::Int64),
            ("log(x)", DataType::Int32, DataType::Float64),
            ("C(x)", DataType::Int32, DataType::Int64),
            ("C(x)", DataType::String, first.clone()),
            ("C(x)", first, second),
            ("C(x)", forwards, backwards),
        ] {
            let model = fit(
                &format!("0 ~ {source}"),
                &x.cast(&fitted).unwrap().into_frame(),
            );
            let input = x.cast(&changed).unwrap().into_frame();
            assert!(
                model.transform(&input).is_err(),
                "{source}: {fitted} to {changed}"
            );
        }
    }

    #[test]
    fn interactions_multiply_all_their_factors() {
        let data = polars::df!("x" => [2.0, 3.0], "z" => [5.0, 7.0], "g" => ["a", "b"]).unwrap();
        let model = fit("0 ~ C(g):x:z - 1", &data);
        assert_eq!(values(&model, "C(g)[`b`]:x:z"), [Some(0.0), Some(21.0)]);
    }

    #[test]
    fn unobserved_combinations_are_missing() {
        // The combinations (b, v), (c, u) and (a, u, t) don't occur
        let training = polars::df!(
            "f" => ["a", "a", "b", "c"], "g" => ["u", "v", "u", "v"], "h" => ["s", "t", "s", "t"],
        )
        .unwrap();
        let input = polars::df!(
            "f" => ["b", "a", "b", "c", "a"],
            "g" => ["u", "v", "v", "u", "u"],
            "h" => ["s", "t", "s", "s", "t"],
        )
        .unwrap();
        let [one, zero, missing] = [Some(1.0), Some(0.0), None];
        for (source, name, last) in [
            ("C(f):C(g)", "C(f)[`b`]:C(g)[`u`]", zero),
            // (c, u) isn't mistaken for (a, u) although both levels are omitted
            (
                "C(f, omit=['a', 'c']):C(g)",
                "C(f, omit=['a', 'c'])[`b`]:C(g)[`u`]",
                zero,
            ),
            (
                "C(f, omit=['a', 'c']):C(g):C(h)",
                "C(f, omit=['a', 'c'])[`b`]:C(g)[`u`]:C(h)[`s`]",
                missing,
            ),
        ] {
            let model = fit(&format!("0 ~ {source} - 1"), &training);
            let transformed = model.transform(&input).unwrap();
            let expected = [one, zero, missing, missing, last];
            assert_eq!(values(&transformed, name), expected, "{source}");
        }
    }

    #[test]
    fn formulas_have_the_same_columns_fitted_together_and_alone() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x" => [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
            "g" => ["a", "b", "c", "a", "b", "c"],
        )
        .unwrap();
        // The second formula keeps a column that the first one drops
        for sources in [
            ["y ~ x + C(g):x", "y ~ C(g):x"],
            ["y ~ C(g)", "y ~ C(g) - 1"],
        ] {
            let together = crate::parse_many(sources).unwrap();
            let together = together.fit(&data, ColumnSelection::FullRank).unwrap();
            for (model, source) in together.iter().zip(sources) {
                let alone = crate::parse(source).unwrap();
                let alone = alone.fit(&data, ColumnSelection::FullRank).unwrap();
                let alone = alone.iter().next().unwrap().frame().unwrap();
                assert_eq!(model.frame().unwrap(), alone, "{source}");
            }
        }
    }

    #[test]
    fn shared_calls_are_fitted_once() {
        let data = polars::df!("x" => [1.0, 2.0], "g" => ["a", "b"], "h" => ["u", "v"]).unwrap();
        FIT_CALLS.set(0);
        // `C(g)`, `C(h)`, their interaction, and its interactions with `x` and `log(x)`, `log(x)`
        fit("0 ~ sw(x, log(x)):C(g):C(h)", &data);
        assert_eq!(FIT_CALLS.get(), 6);
    }

    #[test]
    fn models_share_the_columns_of_equal_terms() {
        let data = polars::df!("x" => [5.0, 6.0], "z" => [1.0, 2.0], "g" => ["a", "b"]).unwrap();
        let models = crate::parse("0 ~ C(g):x + sw0(z)").unwrap();
        let models = models.fit(&data, ColumnSelection::All).unwrap();
        for models in [&models, &models.transform(&data).unwrap()] {
            let [first, second] = [0, 1].map(|index| {
                let model = models.iter().nth(index).unwrap();
                let frame = model.expression(Role::Independent).unwrap().frame();
                frame
                    .column("C(g)[`a`]:x")
                    .unwrap()
                    .as_materialized_series()
            });
            assert!(Arc::ptr_eq(&first.0, &second.0));
        }
    }

    #[test]
    fn a_role_without_terms_is_missing() {
        let data = polars::df!("y" => [1.0], "x" => [2.0]).unwrap();
        assert!(
            fit("y ~ x - x - 1", &data)
                .columns(Role::Independent)
                .is_err()
        );
    }

    #[test]
    fn the_intercept_is_one_in_every_row() {
        let model = fit("0 ~ 1", &polars::df!("x" => [2.0, 3.0]).unwrap());
        for height in [0, 3] {
            let input = polars::df!("x" => vec![1.0; height]).unwrap();
            let transformed = model.transform(&input).unwrap();
            assert_eq!(values(&transformed, "1"), vec![Some(1.0); height]);
        }
    }

    #[test]
    fn equal_terms_are_written_the_same_way() {
        for (source, expected) in [
            ("z:x", "x:z"),
            ("A:C(g)", "C(g):A"),
            ("C(h):x:C(g)", "C(g):C(h):x"),
            ("add(w, add(z, x))", "add(w, x, z)"),
        ] {
            let formula = formula(&format!("{source} - 1"));
            assert_eq!(formula.to_string(), format!("{expected} - 1"));
        }
    }
}
