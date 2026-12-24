mod categorical;
mod codes;
mod expression;
mod grouped;
mod input;
mod integer;
mod interaction;
mod polynomial;
mod standardize;
pub mod state;

pub(crate) use categorical::{CategoricalDefinition, CategoricalState};
#[cfg(test)]
pub(crate) use categorical::{LevelSelection, Levels};
pub(crate) use codes::Codes;
pub(crate) use expression::ExpressionTransform;
pub(crate) use grouped::GroupedTransform;
pub use input::ArgumentCount;
use input::PreparedInput;
pub(crate) use input::validate_numeric_field;
pub(crate) use integer::IntegerEncodingDefinition;
pub(crate) use interaction::{InteractionDefinition, InteractionState};
pub(crate) use polynomial::PolynomialDefinition;
pub(crate) use standardize::StandardizeDefinition;
use standardize::StandardizeState;
pub use state::{StateValue, TransformState};
use std::collections::BTreeMap;

use crate::fit::{Definition, Fit, FitError, Mode};
use crate::formula::ComponentKey;
pub use crate::transform::integer::IntegerEncodingState;
use crate::transform::polynomial::PolynomialState;
use crate::transform::state::ExportState;
use polars::error::PolarsError;
use polars::prelude::{Column, DataFrame, IntoColumn, PlSmallStr, Scalar};
use polars_arrow::bitmap::Bitmap;
use rmp_serde::{decode, encode};

fn call_name<'a>(name: &str, arguments: impl IntoIterator<Item = &'a str>) -> PlSmallStr {
    let arguments = arguments.into_iter().collect::<Vec<_>>().join(", ");
    format!("{name}({arguments})").into()
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParameterValue {
    Scalar(Scalar),
    List(Vec<Scalar>),
    Map(Vec<(PlSmallStr, ParameterValue)>),
}

#[derive(Clone, Debug)]
pub(crate) struct FactorData {
    /// The factor's columns, `None` where unbuilt
    columns: Vec<Option<Column>>,
    codes: Option<Codes>,
}

impl FactorData {
    pub(crate) fn new(frame: DataFrame, codes: Option<Codes>) -> Self {
        Self {
            columns: frame.into_columns().into_iter().map(Some).collect(),
            codes,
        }
    }

    pub(crate) fn unbuilt(codes: Option<Codes>, width: usize) -> Self {
        Self {
            columns: vec![None; width],
            codes,
        }
    }

    pub(crate) fn codes(&self) -> Option<&Codes> {
        self.codes.as_ref()
    }

    pub(crate) fn frame(&self) -> DataFrame {
        let columns = self
            .columns
            .iter()
            .cloned()
            .collect::<Option<_>>()
            .expect("a factor's columns are built before they're read");
        DataFrame::new_infer_height(columns)
            .expect("a factor's columns have distinct names and the same height")
    }

    pub(crate) fn columns(&self) -> &[Option<Column>] {
        &self.columns
    }

    pub(crate) fn set_column(&mut self, position: usize, column: Column) {
        self.columns[position] = Some(column);
    }

    pub(crate) fn with_names(self, names: impl IntoIterator<Item = PlSmallStr>) -> Self {
        let columns = self
            .columns
            .into_iter()
            .zip(names)
            .map(|(column, name)| Some(column?.with_name(name)))
            .collect();
        Self { columns, ..self }
    }

    pub(crate) fn width(&self) -> usize {
        self.columns.len()
    }

    pub(crate) fn nullify_rows(&mut self, valid: &Bitmap) {
        if let Some(codes) = &mut self.codes {
            codes.codes = nullify_rows(&codes.codes, valid);
        }
        for column in self.columns.iter_mut().flatten() {
            *column = nullify_rows(column, valid);
        }
    }
}

fn nullify_rows(column: &Column, valid: &Bitmap) -> Column {
    let series = column.as_materialized_series();
    let validity = match series.rechunk_validity() {
        Some(validity) => &validity & valid,
        None => valid.clone(),
    };
    series.with_validity(Some(validity)).into_column()
}

impl From<DataFrame> for FactorData {
    fn from(frame: DataFrame) -> Self {
        Self::new(frame, None)
    }
}

impl From<Codes> for FactorData {
    fn from(codes: Codes) -> Self {
        let width = codes.kept() as usize;
        Self::unbuilt(Some(codes), width)
    }
}

impl From<Column> for FactorData {
    fn from(column: Column) -> Self {
        column.into_frame().into()
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum Transform {
    Expression(ExpressionTransform),
    C(Fit<CategoricalDefinition, CategoricalState>),
    Poly(Fit<PolynomialDefinition, PolynomialState>),
    Standardize(Fit<StandardizeDefinition, StandardizeState>),
    F(Fit<IntegerEncodingDefinition, IntegerEncodingState>),
    G(GroupedTransform),
    Interaction(Fit<InteractionDefinition, InteractionState>),
}

pub(crate) trait TransformDefinition {
    fn name(&self) -> &'static str;

    fn call_name(&self, arguments: &[&str]) -> PlSmallStr {
        call_name(self.name(), arguments.iter().copied())
    }

    fn column_name(&self, arguments: &[&str], key: &ComponentKey) -> PlSmallStr {
        let call = self.call_name(arguments);
        match key {
            ComponentKey::None => call,
            key => format!("{call}[{}]", self.render_key(key)).into(),
        }
    }

    fn render_key(&self, key: &ComponentKey) -> String {
        match key {
            ComponentKey::None => {
                unreachable!("only the keys of expanding transforms are rendered")
            }
            ComponentKey::Scalar(value) => value.as_any_value().str_value().into_owned(),
            ComponentKey::Tuple(parts) => parts
                .iter()
                .map(|part| self.render_key(part))
                .collect::<Vec<_>>()
                .join(":"),
        }
    }

    fn expands(&self) -> bool;

    fn argument_count(&self) -> ArgumentCount;

    /// Whether `f(x, z, w)` is `f(f(x, z), w)`
    fn associates_left(&self) -> bool {
        false
    }

    /// Whether `f(x, z)` is `f(z, x)`
    fn commutes(&self) -> bool {
        false
    }

    fn deduplicate_inputs(&self) -> bool {
        false
    }

    fn parameters(&self) -> BTreeMap<&'static str, ParameterValue> {
        BTreeMap::new()
    }
}

impl Transform {
    fn definition(&self) -> &dyn TransformDefinition {
        match self {
            Self::Expression(expression) => expression,
            Self::C(categorical) => categorical.definition(),
            Self::Poly(polynomial) => polynomial.definition(),
            Self::Standardize(standardize) => standardize.definition(),
            Self::F(integer) => integer.definition(),
            Self::G(grouped) => grouped,
            Self::Interaction(interaction) => interaction.definition(),
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        self.definition().name()
    }

    pub(crate) fn expands(&self) -> bool {
        self.definition().expands()
    }

    pub(crate) fn argument_count(&self) -> ArgumentCount {
        self.definition().argument_count()
    }

    pub(crate) fn associates_left(&self) -> bool {
        self.definition().associates_left()
    }

    pub(crate) fn commutes(&self) -> bool {
        self.definition().commutes()
    }

    pub(crate) fn parameters(&self) -> BTreeMap<&'static str, ParameterValue> {
        self.definition().parameters()
    }

    pub(crate) fn column_name(&self, arguments: &[&str], key: &ComponentKey) -> PlSmallStr {
        self.definition().column_name(arguments, key)
    }

    fn input(&self, arguments: &[&FactorData]) -> Result<PreparedInput, TransformError> {
        let inputs = arguments
            .iter()
            .flat_map(|argument| argument.frame().into_columns())
            .collect::<Vec<_>>();
        PreparedInput::new(&inputs, self.definition().deduplicate_inputs())
    }

    /// Whether the transform uses its arguments' values only as labels
    pub(crate) fn reads_arguments_as_labels(&self) -> bool {
        match self {
            Self::C(_) | Self::F(_) => true,
            Self::Poly(_)
            | Self::Standardize(_)
            | Self::Interaction(_)
            | Self::Expression(_)
            | Self::G(_) => false,
        }
    }

    /// The output for `arguments`, and the newly fitted transform when fitting
    pub(crate) fn evaluate(
        &self,
        arguments: &[&FactorData],
        mode: Mode,
    ) -> Result<(Option<Self>, FactorData), FitError<TransformError>> {
        fn evaluate<D, S>(
            fit: &Fit<D, S>,
            input: &D::Input,
            mode: Mode,
            transform: fn(Fit<D, S>) -> Transform,
        ) -> Result<(Option<Transform>, FactorData), FitError<TransformError>>
        where
            D: Definition<S, Output: Into<FactorData>> + Clone,
        {
            let (fitted, output) = fit.evaluate(input, mode)?;
            Ok((fitted.map(transform), output.into()))
        }

        #[cfg(test)]
        if mode == Mode::Fit {
            FIT_CALLS.set(FIT_CALLS.get() + 1);
        }

        let inputs = || self.input(arguments).map_err(FitError::Transform);
        match self {
            Self::C(categorical) => evaluate(categorical, &inputs()?, mode, Self::C),
            Self::Interaction(interaction) => {
                // A `Definition`'s input can't borrow, so the interaction gets clones of the data
                let inputs = arguments
                    .iter()
                    .map(|&argument| argument.clone())
                    .collect::<Vec<_>>();
                evaluate(interaction, &inputs, mode, Self::Interaction)
            }
            Self::Poly(polynomial) => evaluate(polynomial, &inputs()?, mode, Self::Poly),
            Self::Standardize(standardize) => {
                evaluate(standardize, &inputs()?, mode, Self::Standardize)
            }
            Self::F(integer) => evaluate(integer, &inputs()?, mode, Self::F),
            Self::Expression(expression) => {
                let output = expression.transform(&inputs()?);
                let fitted = (mode == Mode::Fit).then(|| Self::Expression(expression.clone()));
                Ok((fitted, output.map_err(FitError::Transform)?.into()))
            }
            Self::G(grouped) => {
                let output = grouped.transform(&inputs()?);
                let fitted = (mode == Mode::Fit).then(|| Self::G(grouped.clone()));
                Ok((fitted, output.map_err(FitError::Transform)?.into()))
            }
        }
    }

    pub(crate) fn save(&self, output: &mut Vec<u8>) -> Result<(), encode::Error> {
        match self {
            Self::C(categorical) => categorical.save(output),
            Self::Interaction(interaction) => interaction.save(output),
            Self::Poly(polynomial) => polynomial.save(output),
            Self::Standardize(standardize) => standardize.save(output),
            Self::F(integer) => integer.save(output),
            Self::Expression(_) | Self::G(_) => Ok(()),
        }
    }

    pub(crate) fn restore(&self, input: &mut &[u8]) -> Result<Self, decode::Error> {
        Ok(match self {
            Self::C(categorical) => Self::C(categorical.restore(input)?),
            Self::Interaction(interaction) => Self::Interaction(interaction.restore(input)?),
            Self::Poly(polynomial) => Self::Poly(polynomial.restore(input)?),
            Self::Standardize(standardize) => Self::Standardize(standardize.restore(input)?),
            Self::F(integer) => Self::F(integer.restore(input)?),
            Self::Expression(expression) => Self::Expression(expression.clone()),
            Self::G(grouped) => Self::G(grouped.clone()),
        })
    }

    /// The keys of a fitted transform's output columns
    pub(crate) fn components(&self) -> Result<Vec<ComponentKey>, FitError<TransformError>> {
        match self {
            Self::C(categorical) => categorical
                .state()
                .map(CategoricalState::components)
                .ok_or(FitError::NotFitted),
            Self::Poly(polynomial) => polynomial
                .state()
                .map(|_| polynomial.definition().components())
                .ok_or(FitError::NotFitted),
            Self::Standardize(standardize) => standardize
                .state()
                .map(|_| vec![ComponentKey::None])
                .ok_or(FitError::NotFitted),
            Self::F(integer) => integer
                .state()
                .map(|_| vec![ComponentKey::None])
                .ok_or(FitError::NotFitted),
            Self::Expression(_) => Ok(vec![ComponentKey::None]),
            Self::G(grouped) => Ok(grouped.components()),
            Self::Interaction(_) => unreachable!(
                "the contributions of an interaction's columns are its arguments' contributions"
            ),
        }
    }

    pub(crate) fn state(&self) -> Option<TransformState> {
        match self {
            Self::C(categorical) => categorical.state().map(|_| TransformState::default()),
            Self::Poly(polynomial) => polynomial.state().map(|_| TransformState::default()),
            Self::Standardize(standardize) => {
                standardize.state().map(|_| TransformState::default())
            }
            Self::F(integer) => integer.state().map(ExportState::export_state),

            Self::Expression(_) => Some(TransformState::default()),
            Self::G(_) => Some(TransformState::default()),
            // Interactions are internal, so they expose no state
            Self::Interaction(_) => None,
        }
    }
}

#[cfg(test)]
impl Transform {
    pub(crate) fn fit_transform(
        &self,
        arguments: &[&FactorData],
    ) -> Result<(Self, FactorData), TransformError> {
        match self.evaluate(arguments, Mode::Fit) {
            Ok((fitted, output)) => Ok((fitted.expect("fitting returns the transform"), output)),
            Err(FitError::Transform(error)) => Err(error),
            Err(FitError::NotFitted) => unreachable!("fitting needs no fitted state"),
        }
    }

    pub(crate) fn transform(
        &self,
        arguments: &[&FactorData],
    ) -> Result<FactorData, FitError<TransformError>> {
        let (fitted, output) = self.evaluate(arguments, Mode::Transform)?;
        assert!(fitted.is_none(), "transforming fits nothing");
        Ok(output)
    }
}

#[cfg(test)]
thread_local! {
    /// Counts the fit calls on the current test thread.
    pub(crate) static FIT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug)]
pub enum TransformError {
    InputCountMismatch {
        expected: ArgumentCount,
        actual: usize,
    },
    InputNamesMismatch {
        expected: Vec<PlSmallStr>,
        actual: Vec<PlSmallStr>,
    },
    InputTypeMismatch {
        name: PlSmallStr,
        expected: String,
        actual: String,
    },
    NonNumericInput {
        name: PlSmallStr,
        actual: String,
    },
    NumericalError(String),
    InvalidParameter(String),
    Polars(PolarsError),
}

impl From<PolarsError> for TransformError {
    fn from(error: PolarsError) -> Self {
        Self::Polars(error)
    }
}

impl std::error::Error for TransformError {}

impl std::fmt::Display for TransformError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InputCountMismatch { expected, actual } => {
                write!(
                    f,
                    "number of input columns: expected {expected}, received {actual}"
                )
            }
            Self::InputNamesMismatch { expected, actual } => {
                write!(f, "expected input names {expected:?}, received {actual:?}")
            }
            Self::InputTypeMismatch {
                name,
                expected,
                actual,
            } => {
                write!(f, "input `{name}`: expected {expected}, received {actual}")
            }
            Self::NonNumericInput { name, actual } => write!(
                f,
                "column `{name}`: expected a primitive numeric dtype, received {actual}",
            ),
            Self::NumericalError(message) => f.write_str(message),
            Self::InvalidParameter(message) => f.write_str(message),
            Self::Polars(error) => error.fmt(f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::Fitted;
    use polars::prelude::{PlSmallStr, Scalar};

    fn prepare(inputs: &[Column]) -> PreparedInput {
        PreparedInput::new(inputs, false).unwrap()
    }

    #[test]
    fn components_follow_definitions_and_fitted_state() -> Result<(), TransformError> {
        let label = |value: &'static str| Scalar::from(PlSmallStr::from_static(value));
        let key = |value: &'static str| ComponentKey::Scalar(label(value));
        let labels = [Column::new("x".into(), ["b", "a", "c"])].map(FactorData::from);
        for (selection, bins, expected) in [
            (None, None, vec![key("a"), key("b"), key("c")]),
            (
                Some(LevelSelection::Omit(Levels::Scalar(label("b")))),
                None,
                vec![key("a"), key("c")],
            ),
            (
                Some(LevelSelection::Keep(Levels::List(vec![
                    label("c"),
                    label("a"),
                ]))),
                None,
                vec![key("a"), key("c")],
            ),
            (
                None,
                Some(vec![(
                    PlSmallStr::from_static("ab"),
                    Levels::List(vec![label("a"), label("b")]),
                )]),
                vec![key("ab"), key("c")],
            ),
        ] {
            let transform =
                Transform::C(Fit::Unfitted(CategoricalDefinition::new(selection, bins)));
            assert!(matches!(transform.components(), Err(FitError::NotFitted)));
            let (transform, _) = transform.fit_transform(&labels.each_ref())?;
            assert_eq!(transform.components().unwrap(), expected);
        }

        let values = [Column::new("x".into(), [1.0, 2.0, 4.0])].map(FactorData::from);
        let basis = [1_i64, 2].map(|index| ComponentKey::Scalar(Scalar::from(index)));
        for raw in [true, false] {
            let transform = Transform::Poly(Fit::Unfitted(PolynomialDefinition::from_parameters(
                Some(ParameterValue::Scalar(Scalar::from(2_i64))),
                Some(ParameterValue::Scalar(Scalar::from(raw))),
            )?));
            assert!(matches!(transform.components(), Err(FitError::NotFitted)));
            let (transform, _) = transform.fit_transform(&values.each_ref())?;
            assert_eq!(transform.components().unwrap(), basis);
        }

        for transform in [
            Transform::Standardize(Fit::Unfitted(StandardizeDefinition::SCALE)),
            Transform::F(Fit::Unfitted(IntegerEncodingDefinition)),
        ] {
            assert!(matches!(transform.components(), Err(FitError::NotFitted)));
            let (transform, _) = transform.fit_transform(&values.each_ref())?;
            assert_eq!(transform.components().unwrap(), [ComponentKey::None]);
        }
        assert_eq!(
            Transform::Expression(ExpressionTransform::LOG)
                .components()
                .unwrap(),
            [ComponentKey::None]
        );

        let loading = |position: u64| {
            ComponentKey::Tuple(vec![
                key("loading"),
                ComponentKey::Scalar(Scalar::from(position)),
            ])
        };
        for (loadings, expected) in [
            (0, vec![key("group")]),
            (1, vec![key("group"), loading(1)]),
            (2, vec![key("group"), loading(1), loading(2)]),
        ] {
            let transform = Transform::G(GroupedTransform::new(false, loadings));
            assert_eq!(transform.components().unwrap(), expected);
        }
        Ok(())
    }

    #[test]
    fn fit_identity_depends_on_definition_not_fitted_state() -> Result<(), TransformError> {
        let definition = CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(
                PlSmallStr::from_static("a"),
            )))),
            None,
        );
        let first_input = prepare(&[Column::new("group".into(), ["a", "b"])]);
        let second_input = prepare(&[Column::new("group".into(), ["a", "c"])]);
        let first = Fit::Fitted(Fitted::fit_transform(definition.clone(), &first_input)?.0);
        let second = Fit::Fitted(Fitted::fit_transform(definition.clone(), &second_input)?.0);

        assert_eq!(first, second);
        assert_eq!(first, Fit::Unfitted(definition));
        assert_ne!(first, Fit::Unfitted(CategoricalDefinition::new(None, None)));

        let definition = IntegerEncodingDefinition;
        let first = Fit::Fitted(Fitted::fit_transform(definition.clone(), &first_input)?.0);
        let second = Fit::Fitted(Fitted::fit_transform(definition.clone(), &second_input)?.0);
        assert_eq!(first, second);
        assert_eq!(first, Fit::Unfitted(definition));
        Ok(())
    }

    #[test]
    fn transform_enum_delegates_integer_operations() -> Result<(), TransformError> {
        let inputs = [Column::new("group".into(), ["a", "b", "a"])].map(FactorData::from);
        let transform = Transform::F(Fit::Unfitted(IntegerEncodingDefinition));

        assert!(transform.state().is_none());
        assert!(!transform.expands());
        assert_eq!(transform.argument_count(), ArgumentCount::AtLeast(1));
        assert!(matches!(
            transform.transform(&inputs.each_ref()),
            Err(FitError::NotFitted)
        ));

        let (transform, _) = transform.fit_transform(&inputs.each_ref())?;
        let state = transform.state().expect("fitted encoder exposes its state");
        assert_eq!(state.iter().count(), 2);
        assert!(matches!(state.get("codes"), Some(StateValue::DataFrame(_))));
        assert!(matches!(
            state.get("levels"),
            Some(StateValue::DataFrame(_))
        ));
        let output = transform
            .transform(&inputs.each_ref())
            .unwrap()
            .frame()
            .clone();
        assert_eq!(
            output[0].u32()?.iter().collect::<Vec<_>>(),
            vec![Some(0), Some(1), Some(0)]
        );
        Ok(())
    }

    #[test]
    fn state_distinguishes_unfitted_transforms_from_empty_snapshots() -> Result<(), TransformError>
    {
        let inputs = [Column::new("x".into(), [1.0, 2.0, 1.0])].map(FactorData::from);
        for transform in [
            Transform::C(Fit::Unfitted(CategoricalDefinition::new(None, None))),
            Transform::Poly(Fit::Unfitted(PolynomialDefinition::from_parameters(
                None,
                Some(ParameterValue::Scalar(Scalar::from(true))),
            )?)),
        ] {
            assert!(transform.state().is_none());
            let (fitted, _) = transform.fit_transform(&inputs.each_ref())?;
            assert!(
                fitted
                    .state()
                    .expect("fitted transform has a snapshot")
                    .iter()
                    .next()
                    .is_none()
            );
        }
        for transform in [
            Transform::Expression(ExpressionTransform::LOG),
            Transform::G(GroupedTransform::new(false, 0)),
        ] {
            assert!(
                transform
                    .state()
                    .expect("stateless transform has an empty snapshot")
                    .iter()
                    .next()
                    .is_none()
            );
        }
        Ok(())
    }
}
