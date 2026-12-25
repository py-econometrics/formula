use crate::fit::FitError;
use crate::formula::{
    FittedExpression, FittedFactor, FittedTerm, Role, Term, ValidationError, column_validity,
    parse_one, restore_factors, save_factors, transform_term_factors,
};
use crate::parse::{ParseResult, parse_term};
use crate::selection::ColumnSelection;
use crate::transform::TransformError;
use crate::{Formula, FormulaColumn};
use polars::error::{PolarsError, PolarsResult};
use polars::prelude::{BooleanChunked, ChunkFull, DataFrame, Expr, IntoLazy, all_horizontal};
use rmp_serde::{decode, encode};
use std::collections::{BTreeMap, HashSet};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug)]
pub struct FittedFormula {
    formula: Formula,
    expressions: BTreeMap<Role, FittedExpression>,
    selection: ColumnSelection,
}

impl FittedFormula {
    pub(crate) fn new(
        formula: Formula,
        expressions: BTreeMap<Role, FittedExpression>,
        selection: ColumnSelection,
    ) -> Self {
        Self {
            formula,
            expressions,
            selection,
        }
    }

    fn height(&self) -> usize {
        let expression = self.expressions.values().next();
        expression.map_or(0, |expression| expression.frame().height())
    }

    pub fn formula(&self) -> &Formula {
        &self.formula
    }

    pub fn frame(&self) -> PolarsResult<DataFrame> {
        let columns = self
            .expressions
            .values()
            .flat_map(|expression| expression.frame().columns())
            .cloned()
            .collect();

        DataFrame::new(self.height(), columns)
    }

    /// Boolean mask indicating if all materialized values in a row are not null and finite
    pub fn is_valid(&self) -> PolarsResult<BooleanChunked> {
        validity([self], self.height())
    }

    pub fn columns(
        &self,
        role: Role,
    ) -> Result<impl Iterator<Item = FormulaColumn<'_>>, SelectionError> {
        let expression = self
            .expression(role)
            .ok_or(SelectionError::MissingRole(role))?;

        Ok(expression.columns())
    }

    pub fn terms(&self, role: Role) -> &[FittedTerm] {
        self.expressions
            .get(&role)
            .map_or(&[], FittedExpression::terms)
    }

    pub(crate) fn assemble(
        &self,
        factors: &mut [FittedFactor],
        data: &DataFrame,
    ) -> Result<Self, ModelError> {
        let expressions = self
            .expressions
            .iter()
            .map(|(&role, transformed)| {
                transformed
                    .assemble(factors, data)
                    .map(|expression| (role, expression))
            })
            .collect::<Result<BTreeMap<_, _>, ModelError>>()?;

        Ok(Self::new(self.formula.clone(), expressions, self.selection))
    }

    pub fn transform(&self, data: &DataFrame) -> Result<Self, ModelError> {
        let terms = self.all_terms();
        let mut factors = transform_term_factors(&terms, data)?;

        self.assemble(&mut factors, data)
    }

    pub(crate) fn expression(&self, role: Role) -> Option<&FittedExpression> {
        self.expressions
            .get(&role)
            .filter(|transformed| !transformed.is_empty())
    }

    pub fn select(&self, roles: &[Role]) -> Result<Self, SelectionError> {
        if roles.is_empty() {
            return Err(SelectionError::EmptySelection);
        }

        let expressions = roles
            .iter()
            .map(|&role| {
                self.expression(role)
                    .cloned()
                    .map(|expression| (role, expression))
                    .ok_or(SelectionError::MissingRole(role))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;

        Ok(Self::new(self.formula.clone(), expressions, self.selection))
    }

    pub fn select_terms(&self, source: &str, role: Role) -> Result<Self, SelectionError> {
        let expression = self
            .expression(role)
            .ok_or(SelectionError::MissingRole(role))?;

        let query = parse_term(source, role)
            .map_err(|error| SelectionError::InvalidQuery(error.to_string()))?;

        let selected = expression.select_terms(&query)?;

        Ok(Self::new(
            self.formula.clone(),
            BTreeMap::from([(role, selected)]),
            self.selection,
        ))
    }

    pub fn children(&self, role: Role) -> &FittedFormulas {
        static EMPTY: FittedFormulas = FittedFormulas {
            entries: Vec::new(),
        };

        self.expressions
            .get(&role)
            .map_or(&EMPTY, FittedExpression::children)
    }

    /// The formula followed by its child formulas
    fn with_children(&self) -> Vec<&FittedFormula> {
        let mut formulas = vec![self];
        for expression in self.expressions.values() {
            for child in expression.children() {
                formulas.extend(child.with_children());
            }
        }
        formulas
    }

    fn all_terms(&self) -> Vec<&Term> {
        self.with_children()
            .into_iter()
            .flat_map(|formula| formula.expressions.values())
            .flat_map(|expression| expression.terms().iter().map(FittedTerm::term))
            .collect()
    }

    fn is_full(&self) -> bool {
        self.all_terms() == self.formula.all_terms()
    }
}

#[derive(Clone, Debug)]
pub struct FittedFormulas {
    entries: Vec<FittedFormula>,
}

impl FittedFormulas {
    pub(crate) fn new(entries: Vec<FittedFormula>) -> Self {
        Self { entries }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, FittedFormula> {
        self.entries.iter()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get(&self, formula: &Formula) -> Option<&FittedFormula> {
        self.entries.iter().find(|model| model.formula() == formula)
    }

    pub fn get_by_str<'a>(&self, source: &'a str) -> ParseResult<'a, Option<&FittedFormula>> {
        let formula = parse_one(source)?;
        Ok(self.get(&formula))
    }

    pub fn transform(&self, data: &DataFrame) -> Result<Self, ModelError> {
        let terms: Vec<&Term> = self.iter().flat_map(FittedFormula::all_terms).collect();
        let mut factors = transform_term_factors(&terms, data)?;

        let entries = self
            .iter()
            .map(|model| model.assemble(&mut factors, data))
            .collect::<Result<Vec<_>, ModelError>>()?;

        Ok(Self { entries })
    }

    pub fn select(&self, roles: &[Role]) -> Result<Self, SelectionError> {
        if roles.is_empty() {
            return Err(SelectionError::EmptySelection);
        }

        let entries = self
            .iter()
            .map(|model| model.select(roles))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self::new(entries))
    }

    pub fn save(&self) -> Result<Vec<u8>, ModelError> {
        if !self.iter().all(FittedFormula::is_full) {
            return Err(ModelError::Saved(
                "cannot pickle a selection; pickle the fitted formula and select after loading"
                    .into(),
            ));
        }
        let formulas = self
            .iter()
            .map(|model| (model.formula.to_string(), model.selection))
            .collect::<Vec<_>>();
        let terms: Vec<&Term> = self.iter().flat_map(FittedFormula::all_terms).collect();

        let mut output = Vec::new();
        encode::write(&mut output, VERSION)?;
        encode::write(&mut output, &formulas)?;
        save_factors(&terms, &mut output)?;
        Ok(output)
    }

    pub fn restore(mut input: &[u8]) -> Result<Self, ModelError> {
        let version: String = decode::from_read(&mut input)?;
        if version != VERSION {
            return Err(ModelError::Saved(format!(
                "saved with formulars {version}, but this is formulars {VERSION}; fit the formula again"
            )));
        }
        let formulas: Vec<(String, ColumnSelection)> = decode::from_read(&mut input)?;
        let formulas = formulas
            .iter()
            .map(|(source, selection)| {
                let formula =
                    parse_one(source).map_err(|error| ModelError::Saved(error.to_string()))?;
                Ok((formula, *selection))
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        let terms: Vec<&Term> = formulas
            .iter()
            .flat_map(|(formula, _)| formula.all_terms())
            .collect();
        let (mut factors, data) = restore_factors(&terms, &mut input)?;
        if !input.is_empty() {
            return Err(ModelError::Saved(
                "invalid saved formula: trailing bytes".into(),
            ));
        }

        let entries = formulas
            .iter()
            .map(|(formula, selection)| formula.assemble(&mut factors, &data, selection))
            .collect::<Result<Vec<_>, ModelError>>()?;

        Ok(Self { entries })
    }

    pub fn is_valid(&self) -> PolarsResult<BooleanChunked> {
        let first = self
            .iter()
            .next()
            .ok_or_else(|| PolarsError::NoData("no fitted formulas to check".into()))?;
        validity(self, first.height())
    }
}

/// Whether all columns of `formulas` have finite, non-null values in a given row
fn validity<'a>(
    formulas: impl IntoIterator<Item = &'a FittedFormula>,
    height: usize,
) -> PolarsResult<BooleanChunked> {
    let mut seen = HashSet::new();
    let (columns, checks): (Vec<_>, Vec<_>) = formulas
        .into_iter()
        .flat_map(FittedFormula::with_children)
        .flat_map(|formula| formula.expressions.values())
        .flat_map(|expression| expression.columns())
        // Columns of the same name have the same values
        .filter(|column| seen.insert(column.data().name()))
        .map(|column| {
            let factor = column.term().as_factor();
            let is_variable = factor.is_some_and(|factor| factor.column().is_some());
            let column = column.data();
            let name = column.name().clone();
            let check = if is_variable {
                // A variable's non-null values are guaranteed to be finite
                debug_assert!(
                    !column.dtype().is_float()
                        || column.is_finite().is_ok_and(|finite| finite.all()),
                    "the variable `{name}` has a non-null value that isn't finite"
                );
                Expr::Column(name).is_not_null()
            } else {
                column_validity(name, false)
            };
            (column.clone(), check)
        })
        .unzip();
    if checks.is_empty() {
        return Ok(BooleanChunked::full("is_valid".into(), true, height));
    }
    let frame = DataFrame::new(height, columns)?
        .lazy()
        .select([all_horizontal(checks)?.alias("is_valid")])
        .collect()?;
    Ok(frame.column("is_valid")?.bool()?.clone())
}

impl From<FittedFormula> for FittedFormulas {
    fn from(model: FittedFormula) -> Self {
        Self::new(vec![model])
    }
}

impl<'a> IntoIterator for &'a FittedFormulas {
    type Item = &'a FittedFormula;
    type IntoIter = std::slice::Iter<'a, FittedFormula>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

#[derive(Debug)]
pub enum ModelError {
    Validation(ValidationError),
    Transform(TransformError),
    Fit(FitError<TransformError>),
    TransformCall(String),
    Saved(String),
}

impl From<ValidationError> for ModelError {
    fn from(error: ValidationError) -> Self {
        Self::Validation(error)
    }
}

impl From<TransformError> for ModelError {
    fn from(error: TransformError) -> Self {
        Self::Transform(error)
    }
}

impl From<FitError<TransformError>> for ModelError {
    fn from(error: FitError<TransformError>) -> Self {
        Self::Fit(error)
    }
}

impl From<encode::Error> for ModelError {
    fn from(error: encode::Error) -> Self {
        Self::Saved(error.to_string())
    }
}

impl From<decode::Error> for ModelError {
    fn from(error: decode::Error) -> Self {
        Self::Saved(format!("invalid saved formula: {error}"))
    }
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Validation(error) => error.fmt(f),
            Self::Transform(error) => error.fmt(f),
            Self::Fit(error) => error.fmt(f),
            Self::TransformCall(message) | Self::Saved(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ModelError {}

#[derive(Debug)]
pub enum SelectionError {
    EmptySelection,
    MissingRole(Role),
    InvalidQuery(String),
    MissingTerm(String),
    Frame(polars::error::PolarsError),
}

impl std::fmt::Display for SelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptySelection => f.write_str("select at least one role"),
            Self::MissingRole(role) => {
                write!(f, "model does not contain role {role:?}")
            }
            Self::InvalidQuery(message) => f.write_str(message),
            Self::MissingTerm(term) => {
                write!(f, "model does not contain term {term}")
            }
            Self::Frame(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SelectionError {}

#[cfg(test)]
mod tests {
    use super::{Role, SelectionError};
    use crate::ColumnSelection;

    mod saved {
        use super::*;
        use crate::model::{FittedFormula, FittedFormulas};
        use polars::prelude::DataFrame;

        fn data() -> DataFrame {
            polars::df!(
                "y" => [1.0, 2.0, 3.0, 5.0],
                "x" => [4.0, 5.0, 7.0, 6.0],
                "firm" => ["b", "a", "b", "c"],
                "year" => [2020_i32, 2021, 2021, 2020],
            )
            .unwrap()
        }

        fn fit(source: &str) -> FittedFormulas {
            crate::parse(source)
                .unwrap()
                .fit(&data(), ColumnSelection::FullRank)
                .unwrap()
        }

        fn frames(models: &FittedFormulas) -> Vec<DataFrame> {
            models
                .iter()
                .flat_map(FittedFormula::with_children)
                .map(|model| model.frame().unwrap())
                .collect()
        }

        #[test]
        fn restored_formulas_transform_like_the_saved_ones() {
            for source in [
                "y ~ poly(x, degree=2) + scale(x) + log(x)",
                "y ~ C(firm, ref='a')*x + firm:C(year)",
                "y ~ x | firm:year + firm[x]",
                "y ~ log(x) + [x ~ scale(y) | firm] | year",
                "y ~ sw(scale(x), scale(y))",
            ] {
                let models = fit(source);
                let saved = models.save().unwrap();
                let restored = FittedFormulas::restore(&saved).unwrap();
                let empty = models.transform(&data().clear()).unwrap();
                assert_eq!(frames(&restored), frames(&empty), "{source}");

                let new = data().slice(1, 2);
                let expected = models.transform(&new).unwrap();
                let transformed = restored.transform(&new).unwrap();
                assert_eq!(frames(&transformed), frames(&expected), "{source}");
                assert_eq!(transformed.save().unwrap(), saved, "{source}");
            }
        }

        #[test]
        fn selections_cannot_be_saved() {
            let models = fit("y ~ x + firm");
            let model = models.iter().next().unwrap();
            for selection in [
                model.select(&[Role::Independent]).unwrap(),
                model.select_terms("x", Role::Independent).unwrap(),
            ] {
                let selection = FittedFormulas::from(selection.transform(&data()).unwrap());
                let error = selection.save().unwrap_err().to_string();
                assert!(error.contains("select after loading"), "{error}");
            }
        }

        #[test]
        fn other_versions_and_damaged_bytes_are_rejected() {
            let other = rmp_serde::to_vec("0.0.0").unwrap();
            let error = FittedFormulas::restore(&other).unwrap_err().to_string();
            assert!(error.contains("saved with formulars 0.0.0"), "{error}");

            let mut saved = fit("y ~ poly(x, degree=2) + C(year) | firm")
                .save()
                .unwrap();
            for length in 0..saved.len() {
                assert!(
                    FittedFormulas::restore(&saved[..length]).is_err(),
                    "{length}"
                );
            }
            saved.push(0);
            assert!(FittedFormulas::restore(&saved).is_err());
        }

        #[test]
        fn formulas_that_do_not_parse_are_rejected() {
            let mut saved = fit("y ~ x").save().unwrap();
            let tilde = saved.iter().position(|&byte| byte == b'~').unwrap();
            saved[tilde] = b'(';
            let error = FittedFormulas::restore(&saved).unwrap_err().to_string();
            assert!(error.contains("expected a formula operator"), "{error}");
        }
    }

    mod varying_slopes {
        use super::*;
        use crate::{ComponentKey, FittedFormula, ModelError, ValidationError};
        use polars::prelude::{Column, DataFrame, DataType, PlSmallStr, Scalar};

        fn fit(source: &str, data: &DataFrame) -> FittedFormula {
            crate::parse(source)
                .unwrap()
                .fit(data, ColumnSelection::FullRank)
                .unwrap()
                .iter()
                .next()
                .unwrap()
                .clone()
        }

        #[test]
        fn prediction_reuses_group_encoding_and_updates_loadings() {
            let training = polars::df!(
                "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0],
                "firm" => ["a", "b", "a"], "time" => [10_i32, 20, 30],
            )
            .unwrap();
            let model = fit("y ~ x | firm[time]", &training);
            let fitted = model.expression(Role::FixedEffect).unwrap().frame();
            assert_eq!(fitted.shape(), (3, 2));
            assert_eq!(
                fitted[0].u32().unwrap().iter().collect::<Vec<_>>(),
                [Some(0), Some(1), Some(0)],
            );
            assert_eq!(
                model
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .get_column_names(),
                ["x"],
            );

            let input = polars::df!(
                "y" => [7.0, 8.0, 9.0], "x" => [10.0, 11.0, 12.0],
                "firm" => ["b", "a", "unseen"], "time" => [40_i32, 50, 60],
            )
            .unwrap();
            let predicted = model.transform(&input).unwrap();
            let effects = predicted.expression(Role::FixedEffect).unwrap().frame();
            assert_eq!(effects.shape(), (3, 2));
            assert_eq!(effects.get_column_names(), fitted.get_column_names());
            assert_eq!(
                effects[0].u32().unwrap().iter().collect::<Vec<_>>(),
                [Some(1), Some(0), None],
            );
            assert_eq!(
                effects[1].f64().unwrap().iter().collect::<Vec<_>>(),
                [Some(40.0), Some(50.0), None],
            );
        }

        #[test]
        fn slope_only_joint_groups_preserve_nulls_and_empty_prediction_schema() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0],
                "firm" => ["a", "a", "b"], "year" => [2020_i32, 2021, 2020],
                "time" => [Some(2_i32), None, Some(4)],
                "exposure" => [Some(0.5), Some(1.0), None],
            )
            .unwrap();
            let model = fit("y ~ x | firm:year[[time, exposure]]", &data);
            assert_eq!(
                model
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .get_column_names(),
                ["1", "x"],
            );
            let effects = model.expression(Role::FixedEffect).unwrap().frame();
            assert_eq!(effects.shape(), (3, 3));
            // The rows with a null slope are null in every column
            assert_eq!(
                effects[0].u32().unwrap().iter().collect::<Vec<_>>(),
                [Some(0), None, None],
            );
            assert_eq!(
                effects[1].f64().unwrap().iter().collect::<Vec<_>>(),
                [Some(0.5), None, None],
            );
            assert_eq!(
                effects[2].f64().unwrap().iter().collect::<Vec<_>>(),
                [Some(2.0), None, None],
            );

            let predicted = model.transform(&data.head(Some(0))).unwrap();
            let empty = predicted.expression(Role::FixedEffect).unwrap().frame();
            assert_eq!(empty.shape(), (0, 3));
            assert_eq!(empty.schema(), effects.schema());
        }

        #[test]
        fn term_selection_preserves_complete_terms_and_prediction_dependencies() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0],
                "firm" => ["a", "b", "a"], "year" => [2020_i32, 2021, 2020],
                "time" => [10_i32, 20, 30], "exposure" => [0.5, 1.0, 1.5],
            )
            .unwrap();
            let model = fit("y ~ x | firm[[time, exposure]] + year", &data);
            let selected = model
                .select_terms("firm[[time, exposure, time]]", Role::FixedEffect)
                .unwrap();
            assert_eq!(
                selected.frame().unwrap().get_column_names(),
                [
                    "G(firm, exposure, time)[group]",
                    "G(firm, exposure, time)[loading:1]",
                    "G(firm, exposure, time)[loading:2]",
                ],
            );
            for query in [
                "firm[[time]] + firm[[exposure]]",
                "firm[[exposure]] + firm[[time]]",
                "firm[[exposure, time]]",
            ] {
                let repeated = selected.select_terms(query, Role::FixedEffect).unwrap();
                assert_eq!(repeated.frame().unwrap().shape(), (3, 3), "{query}");
            }
            let repeated = selected
                .select_terms("firm[[time]] + firm[[exposure]]", Role::FixedEffect)
                .unwrap();
            assert_eq!(
                repeated.frame().unwrap()[1]
                    .f64()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
                [Some(0.5), Some(1.0), Some(1.5)],
            );
            for query in ["firm[[time]]", "firm[[exposure]]", "firm[time, exposure]"] {
                assert!(
                    matches!(
                        selected.select_terms(query, Role::FixedEffect),
                        Err(SelectionError::MissingTerm(_)),
                    ),
                    "{query}"
                );
            }
            drop(model);

            let input = polars::df!(
                "firm" => ["b", "unseen"], "time" => [40_i32, 50],
                "exposure" => [2.0, 2.5],
            )
            .unwrap();
            let predicted = selected.transform(&input).unwrap();
            let frame = predicted.frame().unwrap();
            assert_eq!(frame.shape(), (2, 3));
            assert_eq!(
                frame[0].u32().unwrap().iter().collect::<Vec<_>>(),
                [Some(1), None],
            );
            assert_eq!(
                frame[1].f64().unwrap().iter().collect::<Vec<_>>(),
                [Some(2.0), None],
            );
            assert_eq!(
                frame[2].f64().unwrap().iter().collect::<Vec<_>>(),
                [Some(40.0), None],
            );
        }

        #[test]
        fn term_selection_requires_each_requested_loading_and_group_intercept() {
            let data = polars::df!(
                "y" => [1.0, 2.0], "firm" => ["a", "b"], "time" => [1_i32, 2],
            )
            .unwrap();
            let model = fit("y ~ 1 | firm[[time]]", &data);
            for query in ["firm", "firm[time]", "firm[[exposure]]"] {
                assert!(
                    matches!(
                        model.select_terms(query, Role::FixedEffect),
                        Err(SelectionError::MissingTerm(_)),
                    ),
                    "{query}"
                );
            }
        }

        #[test]
        fn fixed_effect_data_exposes_output_roles_codes_and_loadings() {
            let training = polars::df!(
                "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0],
                "firm" => ["a", "a", "b"], "year" => [2020_i32, 2021, 2020],
                "time" => [1_i32, 4, 9], "exposure" => [0.5, 1.0, 1.5],
            )
            .unwrap();
            let model = fit("y ~ x | firm:year[log(time), exposure]", &training);
            let input = polars::df!(
                "y" => [7.0, 8.0], "x" => [9.0, 10.0],
                "firm" => ["b", "unseen"], "year" => [2020_i32, 2021],
                "time" => [16_i32, 25], "exposure" => [2.0, 2.5],
            )
            .unwrap();
            let predicted = model.transform(&input).unwrap();

            for (model, expected_observation_codes, expected_loadings) in [
                (
                    &model,
                    vec![Some(0), Some(1), Some(2)],
                    vec![
                        vec![Some(0.5), Some(1.0), Some(1.5)],
                        vec![Some(0.0), Some(4_f64.ln()), Some(9_f64.ln())],
                    ],
                ),
                (
                    &predicted,
                    vec![Some(2), None],
                    vec![vec![Some(2.0), None], vec![Some(16_f64.ln()), None]],
                ),
            ] {
                let [term] = model.terms(Role::FixedEffect) else {
                    panic!("expected one grouped term");
                };
                let effect = term.as_fixed_effect().unwrap();
                assert_eq!(effect.render(), "firm:year[exposure, log(time)]");
                assert!(effect.intercept());
                assert_eq!(
                    effect.codes().u32().unwrap().iter().collect::<Vec<_>>(),
                    expected_observation_codes
                );
                assert_eq!(effect.loadings().width(), expected_loadings.len());
                for (actual, expected) in effect.loadings().columns().iter().zip(expected_loadings)
                {
                    assert_eq!(actual.len(), expected.len());
                    for (actual, expected) in actual.f64().unwrap().iter().zip(expected) {
                        assert_eq!(actual.is_some(), expected.is_some());
                        let difference = actual.unwrap_or_default() - expected.unwrap_or_default();
                        assert!(difference.abs() < 1e-12);
                    }
                }

                let state = effect.encoding();
                let codes = state.codes();
                let levels = state.levels();
                let expected_codes = polars::df!("code" => [0_u32, 1, 2]).unwrap();
                assert!(codes.equals_missing(&expected_codes));
                assert!(levels.equals_missing(&training.select(["firm", "year"]).unwrap()));

                let grouped = term.factors().first().unwrap().call().unwrap();
                let encoder = grouped.inputs().next().unwrap().call().unwrap();
                let exported = encoder.state().unwrap();
                let Some(crate::StateValue::DataFrame(exported_codes)) = exported.get("codes")
                else {
                    panic!("expected the fitted code table");
                };
                let Some(crate::StateValue::DataFrame(exported_levels)) = exported.get("levels")
                else {
                    panic!("expected the fitted level table");
                };
                assert!(exported_codes.equals_missing(&codes));
                assert!(exported_levels.equals_missing(&levels));

                let columns = term.columns().collect::<Vec<_>>();
                assert_eq!(columns.len(), 3);
                for (index, column) in columns.iter().enumerate() {
                    let contributions = column.contributions().collect::<Vec<_>>();
                    let [contribution] = contributions.as_slice() else {
                        panic!("expected one grouped-factor contribution");
                    };
                    let expected_key = if index == 0 {
                        ComponentKey::Scalar(Scalar::from(PlSmallStr::from_static("group")))
                    } else {
                        ComponentKey::Tuple(vec![
                            ComponentKey::Scalar(Scalar::from(PlSmallStr::from_static("loading"))),
                            ComponentKey::Scalar(Scalar::from(index as u64)),
                        ])
                    };
                    assert_eq!(contribution.key(), &expected_key);
                    assert_eq!(
                        column.data().dtype(),
                        if index == 0 {
                            &DataType::UInt32
                        } else {
                            &DataType::Float64
                        }
                    );
                    assert_eq!(
                        term.factors().iter().collect::<Vec<_>>(),
                        vec![contribution.factor()]
                    );
                    assert_eq!(
                        column.term().factors().iter().collect::<Vec<_>>(),
                        vec![contribution.factor()]
                    );
                }
            }
            assert_eq!(
                predicted.expression(Role::FixedEffect).unwrap().frame()[2]
                    .f64()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
                [Some(16_f64.ln()), None],
            );
        }

        #[test]
        fn numeric_literal_loadings_use_prediction_height() {
            let data = polars::df!("y" => [1.0, 2.0], "firm" => ["a", "b"]).unwrap();
            let model = fit("y ~ 1 | firm[[2]]", &data);
            let selected = model.select_terms("firm[[2]]", Role::FixedEffect).unwrap();
            let input = polars::df!("firm" => ["b", "a", "b"]).unwrap();
            let predicted = selected.transform(&input).unwrap();
            assert_eq!(
                predicted.frame().unwrap()[1]
                    .f64()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
                [Some(2.0); 3],
            );
        }

        #[test]
        fn rejects_nonnumeric_loading_columns() {
            for loading in [
                Column::new("loading".into(), ["a", "b"]),
                Column::new("loading".into(), [true, false]),
                Column::full_null("loading".into(), 2, &DataType::Null),
            ] {
                let data = DataFrame::new(
                    2,
                    vec![
                        Column::new("y".into(), [1.0, 2.0]),
                        Column::new("firm".into(), ["a", "b"]),
                        loading,
                    ],
                )
                .unwrap();
                let specification = crate::parse("y ~ 1 | firm[[loading]]").unwrap();
                let Err(ModelError::TransformCall(message)) =
                    specification.fit(&data, ColumnSelection::FullRank)
                else {
                    panic!("expected a nonnumeric loading error");
                };
                assert!(message.contains("G(firm, loading)"), "{message}");
                assert!(
                    message.contains("expected a primitive numeric dtype"),
                    "{message}"
                );
            }
        }

        #[test]
        fn rejects_expanding_loadings_even_when_their_output_has_one_column() {
            let data = polars::df!(
                "y" => [1.0, 2.0], "firm" => ["a", "b"],
                "category" => ["a", "b"], "time" => [1_i32, 2],
            )
            .unwrap();
            for loading in [
                "C(category)",
                "C(category, omit='a')",
                "poly(time, degree=2, raw=true)",
                "poly(time, degree=1, raw=true)",
                "log(C(category))",
            ] {
                let source = format!("y ~ 1 | firm[[{loading}]]");
                let specification = crate::parse(&source).unwrap();
                assert!(
                    matches!(
                        specification.fit(&data, ColumnSelection::FullRank),
                        Err(ModelError::Validation(
                            ValidationError::InvalidTransformComposition
                        )),
                    ),
                    "{source}"
                );
            }
        }

        #[test]
        fn groups_without_a_finite_loading_are_not_levels() {
            let data = polars::df!(
                "y" => [1.0, 2.0], "firm" => ["a", "b"], "time" => [f64::INFINITY, 1.0],
            )
            .unwrap();
            let model = fit("y ~ 1 | firm[[time]]", &data);
            let effect = model.terms(Role::FixedEffect)[0].as_fixed_effect().unwrap();
            let expected = polars::df!("firm" => ["b"]).unwrap();
            assert!(effect.encoding().levels().equals(&expected));
        }
    }

    mod column_provenance {
        use super::*;
        use crate::{ComponentKey, FittedFormula, ParameterValue};
        use polars::prelude::{DataFrame, PlSmallStr, Scalar};

        fn fit(source: &str, data: &DataFrame) -> FittedFormula {
            crate::parse(source)
                .unwrap()
                .fit(data, ColumnSelection::FullRank)
                .unwrap()
                .iter()
                .next()
                .unwrap()
                .clone()
        }

        #[test]
        fn categorical_bins_are_keyed_by_name() {
            let data = polars::df!("y" => [1.0, 2.0, 3.0], "g" => ["a", "b", "c"]).unwrap();
            let fitted = fit("y ~ C(g, bin={'ab': ['a', 'b']}) - 1", &data);
            let columns = fitted
                .columns(Role::Independent)
                .unwrap()
                .collect::<Vec<_>>();
            assert_eq!(columns.len(), 2);

            for (column, key) in columns.iter().zip(["ab", "c"]) {
                let contributions = column.contributions().collect::<Vec<_>>();
                assert_eq!(contributions.len(), 1);
                assert_eq!(
                    contributions[0].key(),
                    &ComponentKey::Scalar(Scalar::from(PlSmallStr::from_static(key)))
                );
                assert_eq!(
                    contributions[0].factor().call().unwrap().parameters()["bin"],
                    ParameterValue::Map(vec![(
                        PlSmallStr::from_static("ab"),
                        ParameterValue::List(vec![
                            Scalar::from(PlSmallStr::from_static("a")),
                            Scalar::from(PlSmallStr::from_static("b")),
                        ]),
                    )]),
                );
            }
        }

        #[test]
        fn categorical_interactions_identify_factors_and_levels() {
            let data =
                polars::df!("y" => [1.0, 2.0, 3.0], "g" => ["a", "b", "c"], "x" => [2.0, 3.0, 4.0])
                    .unwrap();
            let fitted = fit("y ~ C(g, omit='a'):x - 1", &data);
            let columns = fitted
                .columns(Role::Independent)
                .unwrap()
                .collect::<Vec<_>>();
            assert_eq!(columns.len(), 2);

            for (column, level, expected) in [
                (&columns[0], "b", [Some(0.0), Some(3.0), Some(0.0)]),
                (&columns[1], "c", [Some(0.0), Some(0.0), Some(4.0)]),
            ] {
                let contributions = column.contributions().collect::<Vec<_>>();
                assert_eq!(contributions.len(), 2);
                let categorical = contributions[0].factor();
                assert!(categorical.column().is_none());
                assert_eq!(categorical.call().unwrap().name(), "C");
                assert_eq!(
                    contributions[0].key(),
                    &ComponentKey::Scalar(Scalar::from(PlSmallStr::from(level)))
                );
                assert_eq!(
                    categorical.call().unwrap().parameters()["omit"],
                    ParameterValue::Scalar(Scalar::from(PlSmallStr::from_static("a"))),
                );
                let inputs = categorical.call().unwrap().inputs().collect::<Vec<_>>();
                assert_eq!(inputs.len(), 1);
                assert_eq!(inputs[0].column(), Some("g"));

                let variable = contributions[1].factor();
                assert_eq!(variable.column(), Some("x"));
                assert_eq!(contributions[1].key(), &ComponentKey::None);
                assert!(variable.call().is_none());
                assert_eq!(
                    column.term().factors().iter().collect::<Vec<_>>(),
                    vec![categorical, variable],
                );
                assert_eq!(
                    column.data().f64().unwrap().iter().collect::<Vec<_>>(),
                    expected
                );
            }
        }

        #[test]
        fn expanding_interactions_pair_levels_with_basis_indices() {
            let data =
                polars::df!("y" => [1.0, 2.0], "g" => ["a", "b"], "x" => [2.0, 3.0]).unwrap();
            let fitted = fit("y ~ C(g):poly(x, degree=2, raw=true) - 1", &data);
            let columns = fitted
                .columns(Role::Independent)
                .unwrap()
                .collect::<Vec<_>>();
            assert_eq!(columns.len(), 4);

            for (column, (level, basis, expected)) in columns.iter().zip([
                ("a", 1_i64, [Some(2.0), Some(0.0)]),
                ("a", 2, [Some(4.0), Some(0.0)]),
                ("b", 1, [Some(0.0), Some(3.0)]),
                ("b", 2, [Some(0.0), Some(9.0)]),
            ]) {
                let contributions = column.contributions().collect::<Vec<_>>();
                assert_eq!(contributions.len(), 2);
                assert_eq!(contributions[0].factor().call().unwrap().name(), "C");
                assert_eq!(
                    contributions[0].key(),
                    &ComponentKey::Scalar(Scalar::from(PlSmallStr::from(level))),
                );
                assert_eq!(contributions[1].factor().call().unwrap().name(), "poly");
                assert_eq!(
                    contributions[1].key(),
                    &ComponentKey::Scalar(Scalar::from(basis))
                );
                assert_eq!(
                    column.data().f64().unwrap().iter().collect::<Vec<_>>(),
                    expected
                );
            }
        }

        #[test]
        fn selection_and_prediction_preserve_contributions_and_fitted_order() {
            let training = polars::df!(
                "y" => [1.0, 2.0, 3.0], "g" => ["a", "b", "c"], "x" => [2.0, 3.0, 4.0], "z" => [5.0, 6.0, 7.0],
            )
            .unwrap();
            let fitted = fit("y ~ z + C(g, omit='a')*x", &training);
            let selected = fitted
                .select_terms("x:C(g, omit='a')", Role::Independent)
                .unwrap()
                .select_terms("C(g, omit='a'):x", Role::Independent)
                .unwrap()
                .select_terms("i(g, x, ref='a')", Role::Independent)
                .unwrap();
            let input = polars::df!(
                "g" => ["c", "b", "a", "new"], "x" => [10.0, 20.0, 30.0, 40.0],
            )
            .unwrap();
            let predicted = selected.transform(&input).unwrap();

            for model in [&selected, &predicted] {
                let terms = model.terms(Role::Independent);
                let [term] = terms else {
                    panic!("expected one selected interaction term");
                };
                let factors = term.factors();
                assert_eq!(factors.len(), 2);
                assert_eq!(factors[0].call().unwrap().name(), "C");
                assert_eq!(factors[1].column(), Some("x"));
                let columns = term.columns().collect::<Vec<_>>();
                assert_eq!(columns.len(), 2);
                for (column, level) in columns.iter().zip(["b", "c"]) {
                    let contributions = column.contributions().collect::<Vec<_>>();
                    assert_eq!(contributions.len(), 2);
                    assert_eq!(contributions[0].factor().call().unwrap().name(), "C");
                    assert_eq!(
                        contributions[0].key(),
                        &ComponentKey::Scalar(Scalar::from(PlSmallStr::from(level))),
                    );
                    assert_eq!(contributions[1].factor().column(), Some("x"));
                    assert_eq!(contributions[1].key(), &ComponentKey::None);
                }
            }
            let columns = predicted
                .columns(Role::Independent)
                .unwrap()
                .collect::<Vec<_>>();
            assert_eq!(
                columns[0].data().f64().unwrap().iter().collect::<Vec<_>>(),
                [Some(0.0), Some(20.0), Some(0.0), None],
            );
            assert_eq!(
                columns[1].data().f64().unwrap().iter().collect::<Vec<_>>(),
                [Some(10.0), Some(0.0), Some(0.0), None],
            );
        }

        #[test]
        fn nested_transforms_expose_inputs_and_configuration() {
            let data = polars::df!("y" => [1.0, 2.0], "x" => [1.0, std::f64::consts::E]).unwrap();
            let fitted = fit("y ~ poly(log(x), degree=2, raw=true) - 1", &data);
            let columns = fitted
                .columns(Role::Independent)
                .unwrap()
                .collect::<Vec<_>>();
            assert_eq!(columns.len(), 2);

            for (column, basis) in columns.iter().zip([1_i64, 2]) {
                let contributions = column.contributions().collect::<Vec<_>>();
                assert_eq!(contributions.len(), 1);
                let polynomial = contributions[0].factor();
                assert!(polynomial.column().is_none());
                assert_eq!(polynomial.call().unwrap().name(), "poly");
                assert_eq!(
                    contributions[0].key(),
                    &ComponentKey::Scalar(Scalar::from(basis))
                );
                let parameters = polynomial.call().unwrap().parameters();
                assert_eq!(parameters.len(), 2);
                assert_eq!(
                    parameters["degree"],
                    ParameterValue::Scalar(Scalar::from(2_i64))
                );
                assert_eq!(
                    parameters["raw"],
                    ParameterValue::Scalar(Scalar::from(true))
                );

                let inputs = polynomial.call().unwrap().inputs().collect::<Vec<_>>();
                assert_eq!(inputs.len(), 1);
                let logarithm = inputs[0];
                assert!(logarithm.column().is_none());
                assert_eq!(logarithm.call().unwrap().name(), "log");
                assert!(logarithm.call().unwrap().parameters().is_empty());
                let inputs = logarithm.call().unwrap().inputs().collect::<Vec<_>>();
                assert_eq!(inputs.len(), 1);
                assert_eq!(inputs[0].column(), Some("x"));
                assert!(inputs[0].call().is_none());

                for (actual, expected) in column.data().f64().unwrap().iter().zip([0.0, 1.0]) {
                    assert!((actual.unwrap() - expected).abs() < 1e-12);
                }
            }
        }

        #[test]
        fn literal_transform_inputs_preserve_values_and_types() {
            let data = polars::df!("y" => [1.0, 2.0], "x" => [3.0, 4.0]).unwrap();
            for (source, expected) in [
                ("y ~ add(x, 2) - 1", Scalar::from(2_i64)),
                ("y ~ add(x, 2.0) - 1", Scalar::from(2.0_f64)),
            ] {
                let fitted = fit(source, &data);
                let column = fitted.columns(Role::Independent).unwrap().next().unwrap();
                let contributions = column.contributions().collect::<Vec<_>>();
                assert_eq!(contributions.len(), 1);
                let factor = contributions[0].factor();
                assert!(factor.column().is_none());
                assert!(factor.literal().is_none());
                assert_eq!(contributions[0].key(), &ComponentKey::None);
                let call = factor.call().unwrap();
                assert_eq!(call.name(), "add");
                assert!(call.parameters().is_empty());
                let inputs = call.inputs().collect::<Vec<_>>();
                assert_eq!(inputs.len(), 2);
                assert!(inputs[0].column().is_none());
                assert_eq!(inputs[0].literal(), Some(&expected));
                assert!(inputs[0].call().is_none());
                assert_eq!(inputs[1].column(), Some("x"));
                assert!(inputs[1].literal().is_none());
                assert!(inputs[1].call().is_none());
            }
        }

        #[test]
        fn intercepts_and_zero_column_terms_preserve_their_semantics() {
            let training = polars::df!("y" => [1.0, 2.0], "g" => ["a", "a"]).unwrap();
            let fitted = fit("y ~ C(g, omit='a')", &training);
            let terms = fitted.terms(Role::Independent);
            assert_eq!(terms.len(), 2);
            assert!(terms.first().unwrap().factors().is_empty());
            assert_eq!(terms[0].columns().count(), 1);
            assert_eq!(terms[1].columns().count(), 0);
            let factors = terms[1].factors();
            assert_eq!(factors.len(), 1);
            assert_eq!(factors.first().unwrap().call().unwrap().name(), "C");

            let columns = fitted
                .columns(Role::Independent)
                .unwrap()
                .collect::<Vec<_>>();
            assert_eq!(columns.len(), 1);
            assert!(columns.first().unwrap().term().factors().is_empty());
            assert!(columns[0].contributions().next().is_none());
            assert_eq!(
                columns[0].data().f64().unwrap().iter().collect::<Vec<_>>(),
                [Some(1.0), Some(1.0)],
            );

            let selected = fitted
                .select_terms("C(g, omit='a')", Role::Independent)
                .unwrap();
            let input = polars::df!("g" => ["a", "new", "a"]).unwrap();
            for data in [&input, &input.head(Some(0))] {
                let predicted = selected.transform(data).unwrap();
                let terms = predicted.terms(Role::Independent);
                assert_eq!(terms.len(), 1);
                assert_eq!(terms[0].columns().count(), 0);
                assert_eq!(terms.first().unwrap().factors(), factors);
                assert_eq!(predicted.columns(Role::Independent).unwrap().count(), 0);
                assert_eq!(predicted.frame().unwrap().shape(), (data.height(), 0));
                assert!(
                    predicted
                        .select_terms("C(g, omit='a')", Role::Independent)
                        .is_ok()
                );
            }
        }

        #[test]
        fn columns_report_missing_roles_and_terms_are_empty() {
            let data = polars::df!("y" => [1.0, 2.0], "x" => [1.0, 2.0]).unwrap();
            let fitted = fit("y ~ x", &data);
            assert!(fitted.terms(Role::FixedEffect).is_empty());
            assert!(matches!(
                fitted.columns(Role::FixedEffect),
                Err(SelectionError::MissingRole(Role::FixedEffect)),
            ));
        }
    }

    mod term_selection {
        use super::*;
        use crate::FittedFormula;
        use polars::prelude::{DataFrame, DataType};

        fn fit(source: &str, data: &DataFrame) -> FittedFormula {
            crate::parse(source)
                .unwrap()
                .fit(data, ColumnSelection::FullRank)
                .unwrap()
                .iter()
                .next()
                .unwrap()
                .clone()
        }

        #[test]
        fn expansion_preserves_fitted_order_and_deduplicates_outputs() {
            let data = polars::df!(
                "y" => [1.0, 2.0], "x" => [3.0, 4.0],
                "z" => [5.0, 6.0], "w" => [7.0, 8.0],
            )
            .unwrap();
            let model = fit("y ~ w + z + z:x + x", &data);
            let expected = polars::df!(
                "z" => [5.0, 6.0], "x:z" => [15.0, 24.0], "x" => [3.0, 4.0],
            )
            .unwrap();
            for query in ["x*z", "x + x:z + z + z:x", "(x*z + w) - w"] {
                let selected = model.select_terms(query, Role::Independent).unwrap();
                assert!(
                    selected.frame().unwrap().equals_missing(&expected),
                    "{query}"
                );
                let terms = selected.terms(Role::Independent);
                assert_eq!(
                    terms
                        .iter()
                        .map(|term| term
                            .factors()
                            .iter()
                            .map(|factor| factor.column().unwrap())
                            .collect::<Vec<_>>())
                        .collect::<Vec<_>>(),
                    vec![vec!["z"], vec!["x", "z"], vec!["x"]],
                );
                assert_eq!(selected.formula(), model.formula());
                assert!(selected.expression(Role::Dependent).is_none());
            }
            let intercept = model.select_terms("1", Role::Independent).unwrap();
            assert_eq!(intercept.frame().unwrap().shape(), (2, 1));
            assert_eq!(
                intercept.frame().unwrap()[0].f64().unwrap().get(0),
                Some(1.0)
            );
        }

        #[test]
        fn multicolumn_selection_preserves_terms_for_repeated_selection() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0],
                "g" => ["a", "b", "c"], "z" => [7.0, 8.0, 9.0],
            )
            .unwrap();
            let model = fit("y ~ x + C(g, omit='a') + z", &data);
            let original = model.select(&[Role::Independent]).unwrap().frame().unwrap();
            let selected = model
                .select_terms("z + C(g, omit='a')", Role::Independent)
                .unwrap();
            assert!(
                selected
                    .frame()
                    .unwrap()
                    .equals_missing(&original.select(&original.get_column_names()[2..]).unwrap())
            );
            let categorical = selected
                .select_terms("C(g, omit='a')", Role::Independent)
                .unwrap();
            let frame = categorical.frame().unwrap();
            assert_eq!(frame.width(), 2);
            assert_eq!(
                frame[0].bool().unwrap().iter().collect::<Vec<_>>(),
                [Some(false), Some(true), Some(false)]
            );
            assert_eq!(
                frame[1].bool().unwrap().iter().collect::<Vec<_>>(),
                [Some(false), Some(false), Some(true)]
            );
            assert!(
                selected
                    .select_terms("z", Role::Independent)
                    .unwrap()
                    .frame()
                    .unwrap()
                    .equals_missing(&data.select(["z"]).unwrap())
            );
        }

        #[test]
        fn selection_retains_fitted_categories_and_only_selected_dependencies() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0], "g" => ["a", "b", "c"],
            )
            .unwrap();
            let model = fit("y ~ x + C(g, omit='a')", &data);
            let selected = model
                .select_terms("C(g, omit='a')", Role::Independent)
                .unwrap();
            let input = polars::df!("g" => ["c", "b", "unseen"]).unwrap();
            let applied = selected.transform(&input).unwrap();
            let frame = applied.frame().unwrap();
            assert_eq!(
                frame.get_column_names(),
                selected.frame().unwrap().get_column_names()
            );
            assert_eq!(
                frame[0].bool().unwrap().iter().collect::<Vec<_>>(),
                [Some(false), Some(true), None]
            );
            assert_eq!(
                frame[1].bool().unwrap().iter().collect::<Vec<_>>(),
                [Some(true), Some(false), None]
            );
            assert!(
                applied
                    .select_terms("C(g, omit='a')", Role::Independent)
                    .unwrap()
                    .frame()
                    .unwrap()
                    .equals_missing(&frame)
            );
            assert_eq!(
                selected.frame().unwrap()[1].bool().unwrap().get(0),
                Some(false)
            );
        }

        #[test]
        fn selection_uses_role_specific_grammar_and_fitted_group_encoding() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0],
                "f" => ["a", "a", "b"], "h" => ["u", "v", "u"],
            )
            .unwrap();
            let model = fit("y ~ x | f + f:h", &data);
            assert!(
                model
                    .select_terms("y", Role::Dependent)
                    .unwrap()
                    .frame()
                    .unwrap()
                    .equals_missing(&data.select(["y"]).unwrap())
            );
            let selected = model
                .select(&[Role::FixedEffect])
                .unwrap()
                .select_terms("f:h", Role::FixedEffect)
                .unwrap();
            assert!(selected.expression(Role::Independent).is_none());
            let input = polars::df!("f" => ["b", "a", "new"], "h" => ["u", "u", "u"]).unwrap();
            let frame = selected.transform(&input).unwrap().frame().unwrap();
            assert_eq!(frame.shape(), (3, 1));
            assert_eq!(frame.get_column_names(), ["G(f:h, intercept=true)[group]"]);
            assert_eq!(frame[0].dtype(), &DataType::UInt32);
            assert_eq!(
                frame[0].u32().unwrap().iter().collect::<Vec<_>>(),
                [Some(2), Some(0), None]
            );
        }

        #[test]
        fn empty_selections_and_zero_column_terms_preserve_rows() {
            let data = polars::df!(
                "y" => [1.0, 2.0], "x" => [3.0, 4.0], "g" => ["a", "a"],
            )
            .unwrap();
            let model = fit("y ~ x + C(g, omit='a')", &data);
            for query in ["x - x", "C(g, omit='a')"] {
                let selected = model.select_terms(query, Role::Independent).unwrap();
                assert_eq!(selected.frame().unwrap().shape(), (2, 0));
                for input in [&data, &data.head(Some(0))] {
                    assert_eq!(
                        selected.transform(input).unwrap().frame().unwrap().shape(),
                        (input.height(), 0)
                    );
                }
            }
            // A zero-width term remains present and selectable.
            let selected = model
                .select_terms("C(g, omit='a')", Role::Independent)
                .unwrap();
            assert!(
                selected
                    .select_terms("C(g, omit='a')", Role::Independent)
                    .is_ok()
            );
        }

        #[test]
        fn selection_errors_distinguish_absent_roles_and_terms() {
            let data = polars::df!(
                "y" => [1.0, 2.0], "x" => [3.0, 4.0], "g" => ["a", "b"],
            )
            .unwrap();
            let model = fit("y ~ x + C(g, omit='a') - 1", &data);
            assert!(matches!(
                model.select_terms("g", Role::FixedEffect),
                Err(SelectionError::MissingRole(Role::FixedEffect))
            ));
            for query in ["missing", "x + missing", "C(g, omit='b')", "1"] {
                assert!(
                    matches!(
                        model.select_terms(query, Role::Independent),
                        Err(SelectionError::MissingTerm(_))
                    ),
                    "{query}"
                );
            }
            let with_fe = fit("y ~ x | g", &data);
            assert!(matches!(
                with_fe.select_terms("1", Role::Independent),
                Err(SelectionError::MissingTerm(_))
            ));
        }

        #[test]
        fn queries_reject_unsupported_shapes_and_stepwise_calls() {
            let data = polars::df!(
                "y" => [1.0, 2.0], "x" => [3.0, 4.0], "g" => ["a", "b"],
            )
            .unwrap();
            let model = fit("y ~ x | g", &data);
            for (query, role) in [
                ("x +", Role::Independent),
                ("[y ~ x]", Role::Independent),
                ("sw(x)", Role::Independent),
                ("sw(x, x)", Role::Independent),
                ("x + (sw0(x))", Role::Independent),
                ("g*g", Role::FixedEffect),
                ("log(g)", Role::FixedEffect),
                ("sw(g, g)", Role::FixedEffect),
                ("sw(g)", Role::FixedEffect),
                ("sw(g)[x]", Role::FixedEffect),
                ("sw(g[x])", Role::FixedEffect),
            ] {
                assert!(
                    matches!(
                        model.select_terms(query, role),
                        Err(SelectionError::InvalidQuery(_))
                    ),
                    "{query}"
                );
            }
        }

        fn data() -> DataFrame {
            polars::df!("y" => [1.0, 2.0], "x" => [3.0, 4.0], "z" => [5.0, 7.0]).unwrap()
        }

        #[test]
        fn selecting_a_variable_leaves_out_its_interactions() {
            let model = fit("y ~ x*z", &data());
            let selected = model.select_terms("x", Role::Independent).unwrap();
            assert_eq!(selected.frame().unwrap().get_column_names(), ["x"]);
        }

        #[test]
        fn selecting_terms_leaves_out_the_children() {
            let model = fit("y ~ x + [x ~ z]", &data());
            let selected = model.select_terms("x", Role::Independent).unwrap();
            assert!(selected.children(Role::Independent).is_empty());
        }

        #[test]
        fn roles_that_were_not_selected_have_no_terms() {
            let selected = fit("y ~ x", &data()).select(&[Role::Dependent]).unwrap();
            assert!(selected.terms(Role::Independent).is_empty());
        }
    }

    #[test]
    fn model_frame_combines_roles_and_preserves_prediction_values() {
        let data = polars::df!(
            "z" => [7.0, 8.0, 9.0],
            "x" => [4.0, 5.0, 6.0],
            "y" => [1.0, 2.0, 3.0],
        )
        .unwrap();
        let models = crate::parse("y ~ x + z - 1")
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();
        let expected = data.select(["y", "x", "z"]).unwrap();
        assert!(model.frame().unwrap().equals_missing(&expected));

        let selected = model.select(&[Role::Independent]).unwrap();
        assert!(
            selected
                .frame()
                .unwrap()
                .equals_missing(&data.select(["x", "z"]).unwrap())
        );

        let prediction = polars::df!(
            "z" => [30.0, 40.0], "x" => [10.0, 20.0], "y" => [50.0, 60.0],
        )
        .unwrap();
        assert!(
            model
                .transform(&prediction)
                .unwrap()
                .frame()
                .unwrap()
                .equals_missing(&prediction.select(["y", "x", "z"]).unwrap())
        );
        // Producing prediction frames must not alter the fitted training frame.
        assert!(model.frame().unwrap().equals_missing(&expected));
    }

    #[test]
    fn model_frame_preserves_rows_with_no_columns_and_empty_predictions() {
        let data = polars::df!("y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0]).unwrap();
        let models = crate::parse("y ~ x - x - 1")
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();
        assert!(
            model
                .frame()
                .unwrap()
                .equals_missing(&data.select(["y"]).unwrap())
        );
        assert_eq!(
            model
                .transform(&data.head(Some(0)))
                .unwrap()
                .frame()
                .unwrap()
                .shape(),
            (0, 1)
        );

        // An empty formula still carries the input height through the public API.
        let models = crate::parse("y - y ~ x - x - 1")
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();
        assert_eq!(model.frame().unwrap().shape(), (3, 0));
        assert_eq!(
            model
                .transform(&data.head(Some(2)))
                .unwrap()
                .frame()
                .unwrap()
                .shape(),
            (2, 0)
        );
    }

    #[test]
    fn models_select_preserves_formula_keys_order_and_fitted_state() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0], "x" => [4.0, 5.0, 6.0],
            "g" => ["a", "b", "a"],
        )
        .unwrap();
        let models = crate::parse_many(["y ~ C(g) - 1", "y ~ x - 1"])
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let selected = models.select(&[Role::Independent]).unwrap();
        let input = data.select(["g", "x"]).unwrap().slice(1, 1);
        let transformed = selected.transform(&input).unwrap();

        assert_eq!(selected.len(), models.len());
        assert_eq!(transformed.len(), models.len());
        for ((original, selected_model), applied) in
            models.iter().zip(selected.iter()).zip(transformed.iter())
        {
            assert_eq!(selected_model.formula(), original.formula());
            assert_eq!(applied.formula(), original.formula());
            assert!(selected.get(original.formula()).is_some());
            assert!(selected_model.expression(Role::Dependent).is_none());
            assert!(applied.expression(Role::Dependent).is_none());
            let training = original.expression(Role::Independent).unwrap().frame();
            assert!(
                applied
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .equals_missing(&training.slice(1, 1))
            );
            assert!(
                original
                    .expression(Role::Dependent)
                    .unwrap()
                    .frame()
                    .equals_missing(&data.select(["y"]).unwrap())
            );
        }
    }

    #[test]
    fn select_rejects_missing_roles_and_empty_selections() {
        let data = polars::df!(
            "y" => [1.0, 2.0], "x" => [3.0, 4.0], "g" => ["a", "b"],
        )
        .unwrap();
        let models = crate::parse_many(["y ~ x | g", "y ~ x - 1"])
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().nth(1).unwrap();
        let roles = [Role::Independent, Role::FixedEffect];
        // The role exists in the first model, but must exist in every model.
        for error in [
            model.select(&roles).err().unwrap(),
            models.select(&roles).err().unwrap(),
        ] {
            assert!(matches!(
                error,
                SelectionError::MissingRole(Role::FixedEffect)
            ));
            assert_eq!(error.to_string(), "model does not contain role FixedEffect");
        }
        for error in [
            model.select(&[]).err().unwrap(),
            models.select(&[]).err().unwrap(),
        ] {
            assert!(matches!(error, SelectionError::EmptySelection));
            assert_eq!(error.to_string(), "select at least one role");
        }
        let empty = crate::parse_many([])
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        assert!(matches!(
            empty.select(&[]),
            Err(SelectionError::EmptySelection)
        ));
    }

    #[test]
    fn fixed_effect_pipe_fits_joint_groups_without_intercept() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "x" => [5.0, 6.0, 7.0, 8.0],
            "f1" => ["a", "b", "a", "a"],
            "f2" => ["u", "u", "v", "u"],
        )
        .unwrap();
        let models = crate::parse("y ~ 1 + x | f1:f2")
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();

        assert_eq!(
            model
                .expression(Role::Independent)
                .unwrap()
                .frame()
                .get_column_names(),
            ["x"]
        );
        let fixed_effects = model.expression(Role::FixedEffect).unwrap().frame();
        assert_eq!(fixed_effects.shape(), (4, 1));
        assert_eq!(
            fixed_effects.get_column_names(),
            ["G(f1:f2, intercept=true)[group]"]
        );
        assert_eq!(fixed_effects[0].dtype(), &polars::prelude::DataType::UInt32);
        assert_eq!(fixed_effects[0].n_unique().unwrap(), 3);
    }

    #[test]
    fn fixed_effect_names_render_inputs_and_ignore_group_order() {
        let data = polars::df!(
            "y" => [1.0, 2.0], "x" => [3.0, 4.0],
            "firm name" => ["a", "b"], "f2" => ["u", "v"],
        )
        .unwrap();
        let models = crate::parse_many([
            "y ~ x | `firm name` + `firm name` : f2",
            "y ~ x | f2 : `firm name`",
        ])
        .unwrap()
        .fit(&data, ColumnSelection::FullRank)
        .unwrap();
        let input = data.select(["f2", "firm name", "x", "y"]).unwrap();
        let applied = models.transform(&input).unwrap();

        for models in [&models, &applied] {
            for (model, expected) in models.iter().zip([
                vec![
                    "G(`firm name`, intercept=true)[group]",
                    "G(`firm name`:f2, intercept=true)[group]",
                ],
                vec!["G(`firm name`:f2, intercept=true)[group]"],
            ]) {
                assert_eq!(
                    model
                        .expression(Role::FixedEffect)
                        .unwrap()
                        .frame()
                        .get_column_names(),
                    expected
                );
            }
        }
    }

    #[test]
    fn role_queries_distinguish_absence_from_zero_column_output() {
        let data = polars::df!("y" => [1.0, 2.0], "g" => ["a", "a"]).unwrap();
        let models = crate::parse("y ~ C(g, omit='a') - 1")
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();

        assert!(model.expression(Role::FixedEffect).is_none());
        assert!(matches!(
            model.columns(Role::FixedEffect),
            Err(SelectionError::MissingRole(Role::FixedEffect))
        ));
        assert!(model.children(Role::FixedEffect).is_empty());
        assert!(model.terms(Role::FixedEffect).is_empty());
        assert!(model.children(Role::Independent).is_empty());
        assert_eq!(model.terms(Role::Independent).len(), 1);
        assert_eq!(
            model.expression(Role::Independent).unwrap().frame().shape(),
            (2, 0)
        );
    }

    #[test]
    fn models_iterate_in_expansion_order() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => [3.0, 4.0], "z" => [5.0, 6.0]).unwrap();
        let specification = crate::parse_many(["y ~ sw(x, z)", "y ~ x"]).unwrap();
        let models = specification.fit(&data, ColumnSelection::FullRank).unwrap();
        drop(specification);

        let expected = crate::parse_many(["y ~ x", "y ~ z"]).unwrap();
        assert_eq!(models.len(), 2);
        assert!(!models.is_empty());
        for (model, expected) in models.iter().zip(&expected) {
            assert_eq!(model.formula(), expected);
            assert_eq!(
                model
                    .expression(Role::Dependent)
                    .unwrap()
                    .frame()
                    .get_column_names(),
                ["y"]
            );
        }
        // Borrowed iteration remains available alongside the explicit iterator.
        assert_eq!((&models).into_iter().count(), models.len());
    }

    #[test]
    fn models_lookup_by_formula() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => [3.0, 4.0], "z" => [5.0, 6.0]).unwrap();
        for source in [
            "y ~ sw(x, z)",
            "y ~ x + [x ~ sw(z, y)]",
            "y ~ [x ~ z - 1] - 1",
        ] {
            let specification = crate::parse(source).unwrap();
            let models = specification.fit(&data, ColumnSelection::FullRank).unwrap();

            for (expected, formula) in models.iter().zip(&specification) {
                assert!(std::ptr::eq(models.get(formula).unwrap(), expected));
                let rendered = formula.to_string();
                assert!(std::ptr::eq(
                    models.get_by_str(&rendered).unwrap().unwrap(),
                    expected,
                ));
            }
            for source in ["y ~ x + z", "y ~ x - 1"] {
                let query = crate::parse(source).unwrap();
                assert!(models.get(query.iter().next().unwrap()).is_none());
            }
        }
    }

    #[test]
    fn equivalent_formulas_preserve_the_first_models_column_order() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => [3.0, 4.0], "z" => [5.0, 6.0]).unwrap();
        let cases: &[(&[&str], &[&str])] = &[
            (&["y ~ x + z", "y ~ z + x"], &["1", "x", "z"]),
            (&["y ~ z + x", "y ~ x + z"], &["1", "z", "x"]),
            (&["y ~ x - 1 + 1", "y ~ x + 1"], &["1", "x"]),
            (&["y ~ x + 1", "y ~ x - 1 + 1"], &["1", "x"]),
        ];

        for &(sources, expected_columns) in cases {
            let models = crate::parse_many(sources.iter().copied())
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            assert_eq!(models.len(), 1, "{sources:?}");
            let first = models.iter().next().unwrap();
            assert_eq!(
                first
                    .expression(Role::Independent)
                    .unwrap()
                    .frame()
                    .get_column_names(),
                expected_columns,
                "{sources:?}"
            );

            for source in sources {
                let found = models.get_by_str(source).unwrap().unwrap();
                assert!(std::ptr::eq(found, first), "{source}");
            }
            let rendered = first.formula().to_string();
            assert!(std::ptr::eq(
                models.get_by_str(&rendered).unwrap().unwrap(),
                first,
            ));
        }
    }

    #[test]
    fn models_lookup_by_string() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => [3.0, 4.0], "z" => [5.0, 6.0]).unwrap();
        let specification = crate::parse("y ~ sw(x, z)").unwrap();
        let models = specification.fit(&data, ColumnSelection::FullRank).unwrap();
        drop(specification);

        // A successful lookup borrows the collection, not the query string.
        let found = {
            let query = String::from(" y~ x ");
            models.get_by_str(&query).unwrap().unwrap()
        };
        let first = models.iter().next().unwrap();
        assert!(std::ptr::eq(found, first));
        assert!(models.get_by_str("y ~ z").unwrap().is_some());
        assert!(models.get_by_str("y ~ x + z").unwrap().is_none());
        assert!(models.get_by_str("y ~ x - 1").unwrap().is_none());
        assert!(models.get_by_str("y ~").is_err());
        let error = models.get_by_str("y ~ sw(x, z)").unwrap_err();
        assert!(error.to_string().contains("expected exactly one formula"));
        assert!(models.get_by_str("y ~ sw(x, x)").unwrap().is_some());
    }

    mod valid_rows {
        use super::*;
        use polars::error::PolarsError;
        use polars::prelude::DataFrame;

        fn data() -> DataFrame {
            polars::df!(
                "y" => [Some(1.0), None, Some(3.0), Some(4.0), Some(5.0), Some(6.0)],
                "x" => [1.0, 2.0, 3.0, 0.0, 5.0, 6.0],
                "d" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "z" => [1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0],
                "f" => [Some("a"), Some("b"), Some("a"), Some("b"), None, Some("a")],
            )
            .unwrap()
        }

        fn mask(valid: polars::prelude::BooleanChunked) -> Vec<Option<bool>> {
            valid.iter().collect()
        }

        #[test]
        fn valid_rows_cover_every_role_and_child_without_dropping_rows() {
            let data = data();
            let models = crate::parse("y ~ log(x) + [d ~ z] | f")
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();

            // A missing response, NaN instrument, log(0) and missing group each invalidate a row
            let expected = [true, false, false, false, false, true].map(Some);
            assert_eq!(mask(model.is_valid().unwrap()), expected);
            assert_eq!(model.frame().unwrap().height(), data.height());

            // Every variable is null in a row with an invalid input in any role
            let independent = model.select(&[Role::Independent]).unwrap();
            assert_eq!(mask(independent.is_valid().unwrap()), expected);

            let prediction = data.slice(2, 2);
            let transformed = model.transform(&prediction).unwrap();
            assert_eq!(mask(transformed.is_valid().unwrap()), [Some(false); 2]);
        }

        #[test]
        fn models_are_valid_where_every_model_is_valid() {
            let data = data();
            let models = crate::parse("y ~ sw(log(x), z)")
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            let expected = [true, false, false, false, true, true].map(Some);
            assert_eq!(mask(models.is_valid().unwrap()), expected);

            let empty = crate::parse_many([])
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            assert!(matches!(empty.is_valid(), Err(PolarsError::NoData(_))));
        }

        #[test]
        fn unused_columns_leave_rows_valid() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0],
                "x" => [4.0, 5.0, 6.0],
                "w" => [Some(7.0), None, Some(f64::NAN)],
            )
            .unwrap();
            let models = crate::parse("y ~ x")
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();
            // No formula reads `w`, so its null and NaN null no row
            let expected = polars::df!(
                "y" => [1.0, 2.0, 3.0],
                "1" => [1.0; 3],
                "x" => [4.0, 5.0, 6.0],
            )
            .unwrap();
            assert!(model.frame().unwrap().equals_missing(&expected));
            let transformed = model.transform(&data).unwrap();
            assert!(transformed.frame().unwrap().equals_missing(&expected));
        }

        #[test]
        fn formulas_fitted_together_share_their_invalid_rows() {
            let data = data();
            for models in [
                crate::parse("y ~ sw(log(x), z)").unwrap(),
                crate::parse_many(["y ~ log(x)", "y ~ z"]).unwrap(),
            ] {
                let models = models.fit(&data, ColumnSelection::FullRank).unwrap();
                let model = models.iter().next().unwrap();
                // The NaN `z` of the other formula invalidates the third row
                let expected = [true, false, false, false, true, true].map(Some);
                assert_eq!(mask(model.is_valid().unwrap()), expected);

                // Transformed alone, the model reads only its own variables
                let transformed = model.transform(&data).unwrap();
                let expected = [true, false, true, false, true, true].map(Some);
                assert_eq!(mask(transformed.is_valid().unwrap()), expected);
            }
        }

        #[test]
        fn rows_with_an_invalid_input_are_invalid() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0],
                "s" => [Some("a"), Some("a"), None],
            )
            .unwrap();
            let models = crate::parse("y ~ s")
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();

            // `s` has one level, so `C(s)` has no columns, and the null `s` nulls `y`
            let expected = polars::df!(
                "y" => [Some(1.0), Some(2.0), None],
                "1" => [1.0; 3],
            )
            .unwrap();
            assert!(model.frame().unwrap().equals_missing(&expected));
            assert_eq!(
                mask(model.is_valid().unwrap()),
                [true, true, false].map(Some)
            );
            let transformed = model.transform(&data).unwrap();
            assert!(transformed.frame().unwrap().equals_missing(&expected));
        }

        #[test]
        fn rows_with_an_invalid_input_are_left_out_of_fitting() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "g" => ["a", "b", "b", "c", "c", "b"],
                "x" => [None, Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0)],
            )
            .unwrap();
            let models = crate::parse("y ~ C(g) + x")
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();

            // `a` occurs only in the row with a null `x`, so `C(g)` omits `b` instead
            let names = model.frame().unwrap().get_column_names_owned();
            assert_eq!(names, ["y", "1", "C(g)[`c`]", "x"]);
            let expected = [false, true, true, true, true, true].map(Some);
            assert_eq!(mask(model.is_valid().unwrap()), expected);
        }

        #[test]
        fn infinite_values_are_valid_as_levels_but_not_as_numbers() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0, 4.0],
                "t" => [f64::NEG_INFINITY, 1.0, 2.0, f64::NAN],
            )
            .unwrap();
            for (source, expected) in [
                ("y ~ C(t)", [true, true, true, false]),
                ("y ~ 1 | t", [true, true, true, false]),
                ("y ~ 1 | t + y[t]", [false, true, true, false]),
                ("y ~ C(t) + t", [false, true, true, false]),
                ("y ~ C(t) + mul(t, 2)", [false, true, true, false]),
            ] {
                let models = crate::parse(source)
                    .unwrap()
                    .fit(&data, ColumnSelection::FullRank)
                    .unwrap();
                let model = models.iter().next().unwrap();
                let expected = expected.map(Some);
                assert_eq!(mask(model.is_valid().unwrap()), expected, "{source}");
                let transformed = model.transform(&data).unwrap();
                assert_eq!(mask(transformed.is_valid().unwrap()), expected, "{source}");
            }
        }

        #[test]
        fn terms_without_columns_invalidate_rows() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0, 4.0],
                "x" => [1.0, 3.0, 2.0, 5.0],
                "z" => [-2.0, 1.0, 2.0, 1.0],
                "u" => [f64::MAX, 1.0, 2.0, 1.0],
                "g" => ["a", "a", "b", "b"],
                "k" => ["c"; 4],
            )
            .unwrap();
            // The last term keeps no column, and it is not finite in the first row
            for source in [
                "y ~ x + log(z) | z",
                "y ~ x + C(log(z)) | z",
                "y ~ x + log(z):g | z:g",
                "y ~ x + C(log(z)):u | z:u",
                "y ~ x + poly(u, 2, raw=true) | u",
                "y ~ x + C(k, omit='c'):log(z)",
            ] {
                let formulas = crate::parse(source).unwrap();
                for selection in [ColumnSelection::FullRank, ColumnSelection::All] {
                    let models = formulas.fit(&data, selection).unwrap();
                    let model = models.iter().next().unwrap();
                    if selection == ColumnSelection::FullRank {
                        let terms = model.terms(Role::Independent);
                        assert_eq!(terms.last().unwrap().columns().count(), 0, "{source}");
                    }
                    let expected = [false, true, true, true].map(Some);
                    assert_eq!(mask(model.is_valid().unwrap()), expected, "{source}");
                    let transformed = model.transform(&data.reverse()).unwrap();
                    let expected = [true, true, true, false].map(Some);
                    assert_eq!(mask(transformed.is_valid().unwrap()), expected, "{source}");
                }
            }
        }

        #[test]
        fn models_share_the_rows_in_which_a_factor_is_not_finite() {
            let data = polars::df!(
                "y" => [1.0, 2.0, 3.0],
                "x" => [4.0, 5.0, 6.0],
                "z" => [0.0, 1.0, 2.0],
                "g" => ["a", "a", "b"],
            )
            .unwrap();
            let expected = polars::df!(
                "y" => [None, Some(2.0), Some(3.0)],
                "1" => [1.0; 3],
                "x" => [None, Some(5.0), Some(6.0)],
            )
            .unwrap();
            for other in ["y ~ log(z)", "y ~ 1 | g[[log(z)]]"] {
                let models = crate::parse_many(["y ~ x", other])
                    .unwrap()
                    .fit(&data, ColumnSelection::FullRank)
                    .unwrap();
                for models in [&models, &models.transform(&data).unwrap()] {
                    let model = models.iter().next().unwrap();
                    assert!(model.frame().unwrap().equals_missing(&expected), "{other}");
                }
            }
        }

        #[test]
        fn models_share_the_rows_with_an_unseen_level() {
            let training = polars::df!(
                "y" => [1.0, 2.0, 3.0],
                "x" => [4.0, 5.0, 6.0],
                "g" => ["a", "a", "b"],
            )
            .unwrap();
            let prediction = polars::df!(
                "y" => [1.0, 2.0],
                "x" => [4.0, 5.0],
                "g" => ["b", "unseen"],
            )
            .unwrap();
            let expected = polars::df!(
                "y" => [Some(1.0), None],
                "1" => [1.0; 2],
                "x" => [Some(4.0), None],
            )
            .unwrap();
            for other in ["y ~ C(g)", "y ~ 1 | g", "y ~ 1 | g[[x]]"] {
                let models = crate::parse_many(["y ~ x", other])
                    .unwrap()
                    .fit(&training, ColumnSelection::FullRank)
                    .unwrap()
                    .transform(&prediction)
                    .unwrap();
                let model = models.iter().next().unwrap();
                assert!(model.frame().unwrap().equals_missing(&expected), "{other}");
            }
        }

        #[test]
        fn levels_only_in_invalid_rows_are_unseen() {
            let training = polars::df!(
                "y" => [1.0, 2.0, 3.0],
                "x" => [Some(4.0), None, Some(6.0)],
                "g" => ["a", "b", "a"],
            )
            .unwrap();
            let models = crate::parse("y ~ x + g")
                .unwrap()
                .fit(&training, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();
            // `b` occurs only in the row with a null `x`, so `g` has one level and no columns
            let names = model.frame().unwrap().get_column_names_owned();
            assert_eq!(names, ["y", "1", "x"]);

            let prediction = polars::df!(
                "y" => [1.0, 2.0],
                "x" => [4.0, 5.0],
                "g" => ["a", "b"],
            )
            .unwrap();
            let transformed = model.transform(&prediction).unwrap();
            assert_eq!(
                mask(transformed.is_valid().unwrap()),
                [true, false].map(Some)
            );
            let expected = polars::df!(
                "y" => [Some(1.0), None],
                "1" => [1.0; 2],
                "x" => [Some(4.0), None],
            )
            .unwrap();
            assert!(transformed.frame().unwrap().equals_missing(&expected));
        }

        #[test]
        fn unobserved_levels_are_invalid_without_columns() {
            let training = polars::df!(
                "y" => [1.0, 2.0, 3.0, 4.0],
                "s" => ["c", "c", "c", "c"],
                "t" => ["u", "v", "u", "v"],
            )
            .unwrap();
            // The second row has the unobserved level `d` of `s`
            let prediction = polars::df!(
                "y" => [1.0, 2.0],
                "s" => ["c", "d"],
                "t" => ["u", "u"],
            )
            .unwrap();
            // `s` has one level, so the columns of `s` duplicate `1`, and those of `s:t` are
            // spanned by `1` and `t`
            for (source, columns) in [
                ("y ~ s", &["y", "1"][..]),
                ("y ~ t + s:t", &["y", "1", "C(t)[`v`]"][..]),
            ] {
                let models = crate::parse(source)
                    .unwrap()
                    .fit(&training, ColumnSelection::FullRank)
                    .unwrap();
                let model = models.iter().next().unwrap();
                let names = model.frame().unwrap().get_column_names_owned();
                assert_eq!(names, columns, "{source}");
                let transformed = model.transform(&prediction).unwrap();
                let expected = [true, false].map(Some);
                assert_eq!(mask(transformed.is_valid().unwrap()), expected, "{source}");
            }
        }

        /// The product of `x` and `z` overflows in the first row
        fn overflowing() -> DataFrame {
            polars::df!("y" => [1.0, 2.0], "x" => [1e200, 1.0], "z" => [1e200, 1.0]).unwrap()
        }

        /// The rows of `input` that are valid in every formula of `source`, fitted to `training`
        fn valid(source: &str, training: &DataFrame, input: &DataFrame) -> Vec<Option<bool>> {
            let formulas = crate::parse(source).unwrap();
            let models = formulas.fit(training, ColumnSelection::FullRank).unwrap();
            mask(models.transform(input).unwrap().is_valid().unwrap())
        }

        #[test]
        fn rows_with_an_infinite_product_are_invalid() {
            let data = overflowing();
            assert_eq!(valid("y ~ x:z", &data, &data), [Some(false), Some(true)]);
        }

        #[test]
        fn rows_that_are_invalid_in_a_child_are_invalid() {
            let data = overflowing();
            assert_eq!(
                valid("y ~ [y ~ x:z]", &data, &data),
                [Some(false), Some(true)]
            );
        }

        #[test]
        fn rows_that_are_invalid_in_a_later_formula_are_invalid() {
            let data = overflowing();
            assert_eq!(
                valid("y ~ sw(x, x:z)", &data, &data),
                [Some(false), Some(true)]
            );
        }

        #[test]
        fn every_row_of_a_formula_without_columns_is_valid() {
            let data = overflowing();
            assert_eq!(valid("y - y ~ x - x - 1", &data, &data), [Some(true); 2]);
        }

        #[test]
        fn infinite_arguments_are_invalid_even_if_the_result_is_finite() {
            let data = polars::df!("y" => [1.0, 2.0], "x" => [f64::NEG_INFINITY, 1.0]).unwrap();
            assert_eq!(valid("y ~ exp(x)", &data, &data), [Some(false), Some(true)]);
        }

        #[test]
        fn unseen_levels_are_invalid_if_every_level_is_omitted() {
            let training = polars::df!("y" => [1.0, 2.0], "s" => ["c", "c"]).unwrap();
            let input = polars::df!("y" => [1.0, 2.0], "s" => ["c", "d"]).unwrap();
            assert_eq!(
                valid("y ~ C(s, omit='c')", &training, &input),
                [Some(true), Some(false)]
            );
        }

        #[test]
        fn unobserved_combinations_are_invalid_in_every_formula() {
            let training =
                polars::df!("y" => [1.0, 2.0, 3.0], "g" => ["a", "a", "b"], "h" => ["u", "v", "u"]);
            let input =
                polars::df!("y" => [1.0, 2.0], "g" => ["a", "b"], "h" => ["u", "v"]).unwrap();
            let formulas = crate::parse("y ~ sw(1, C(g):C(h))").unwrap();
            let models = formulas
                .fit(&training.unwrap(), ColumnSelection::FullRank)
                .unwrap();
            let transformed = models.transform(&input).unwrap();
            let first = transformed.iter().next().unwrap();
            assert_eq!(mask(first.is_valid().unwrap()), [Some(true), Some(false)]);
        }
    }
}
