//! `bs(x)`, the B-spline basis of R's `splines::bs()`, which learns its knots from `x` when
//! fitting and reuses them when transforming new data.

use super::input::{PreparedInput, output_column_name, validate_numeric_field};
use super::{ArgumentCount, ParameterValue, TransformDefinition, TransformError, call_name};
use crate::fit::Definition;
use crate::formula::ComponentKey;
use polars::prelude::{
    AnyValue, ChunkCompareIneq, Column, DataFrame, DataType, Field, Float64Chunked, IntoColumn,
    PlSmallStr, QuantileMethod, Scalar,
};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
enum Knots {
    /// This many quantiles of the training data
    Quantiles(usize),
    /// These values, in ascending order
    Values(Vec<f64>),
}

/// The treatment of values outside of the bounds
#[derive(Clone, Copy, Debug, PartialEq)]
enum Extrapolation {
    /// They are an error
    Raise,
    /// They count as the nearest bound
    Clip,
    /// They are missing
    Na,
    /// Every function of the basis is zero
    Zero,
    /// The polynomials next to the bounds continue
    Extend,
}

impl Extrapolation {
    const ALL: [(&str, Self); 5] = [
        ("raise", Self::Raise),
        ("clip", Self::Clip),
        ("na", Self::Na),
        ("zero", Self::Zero),
        ("extend", Self::Extend),
    ];
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SplineDefinition {
    /// The knots between the bounds
    knots: Knots,
    degree: usize,
    include_intercept: bool,
    /// The smallest value of the training data unless given
    lower_bound: Option<f64>,
    /// The largest value of the training data unless given
    upper_bound: Option<f64>,
    extrapolation: Extrapolation,
}

impl SplineDefinition {
    pub(crate) const DF_PARAMETER: &str = "df";
    pub(crate) const KNOTS_PARAMETER: &str = "knots";
    pub(crate) const DEGREE_PARAMETER: &str = "degree";
    pub(crate) const INTERCEPT_PARAMETER: &str = "include_intercept";
    pub(crate) const LOWER_PARAMETER: &str = "lower_bound";
    pub(crate) const UPPER_PARAMETER: &str = "upper_bound";
    pub(crate) const EXTRAPOLATION_PARAMETER: &str = "extrapolation";

    pub(crate) fn from_parameters(
        df: Option<ParameterValue>,
        knots: Option<ParameterValue>,
        degree: Option<ParameterValue>,
        include_intercept: Option<ParameterValue>,
        lower_bound: Option<ParameterValue>,
        upper_bound: Option<ParameterValue>,
        extrapolation: Option<ParameterValue>,
    ) -> Result<Self, TransformError> {
        let degree = count(Self::DEGREE_PARAMETER, degree)?.unwrap_or(3);
        let include_intercept = match include_intercept {
            None => false,
            Some(value) => match scalar(&value) {
                Some(AnyValue::Boolean(value)) => value,
                _ => {
                    return Err(TransformError::InvalidParameter(
                        "`include_intercept` must be a boolean".into(),
                    ));
                }
            },
        };

        let extrapolation = match &extrapolation {
            None => Extrapolation::Raise,
            Some(value) => Extrapolation::ALL
                .into_iter()
                .find(|(name, _)| scalar(value) == Some(AnyValue::String(name)))
                .map(|(_, extrapolation)| extrapolation)
                .ok_or_else(|| {
                    let names = Extrapolation::ALL.map(|(name, _)| format!("'{name}'"));
                    TransformError::InvalidParameter(format!(
                        "`extrapolation` must be one of {}",
                        names.join(", "),
                    ))
                })?,
        };

        let minimum = degree + usize::from(include_intercept);
        let knots = match (count(Self::DF_PARAMETER, df)?, knots) {
            (None, None) => Knots::Quantiles(0),
            (Some(df), None) if df >= minimum => Knots::Quantiles(df - minimum),
            (Some(_), None) => {
                return Err(TransformError::InvalidParameter(format!(
                    "`df` must be at least {minimum}"
                )));
            }
            (None, Some(ParameterValue::List(knots))) => {
                let mut values = knots
                    .into_iter()
                    .map(|knot| number(Self::KNOTS_PARAMETER, &ParameterValue::Scalar(knot)))
                    .collect::<Result<Vec<_>, _>>()?;
                values.sort_by(f64::total_cmp);
                Knots::Values(values)
            }
            (None, Some(_)) => {
                return Err(TransformError::InvalidParameter(
                    "`knots` must be a list".into(),
                ));
            }
            (Some(_), Some(_)) => {
                return Err(TransformError::InvalidParameter(
                    "`df` and `knots` are mutually exclusive".into(),
                ));
            }
        };
        Ok(Self {
            knots,
            degree,
            include_intercept,
            lower_bound: lower_bound
                .map(|bound| number(Self::LOWER_PARAMETER, &bound))
                .transpose()?,
            upper_bound: upper_bound
                .map(|bound| number(Self::UPPER_PARAMETER, &bound))
                .transpose()?,
            extrapolation,
        })
    }

    /// The keyword arguments in the order in which they are printed
    fn keywords(&self) -> Vec<(&'static str, ParameterValue)> {
        let knots = match &self.knots {
            Knots::Quantiles(_) => {
                let df = Scalar::from(self.df() as i64);
                (Self::DF_PARAMETER, ParameterValue::Scalar(df))
            }
            Knots::Values(knots) => {
                let knots = knots.iter().copied().map(Scalar::from).collect();
                (Self::KNOTS_PARAMETER, ParameterValue::List(knots))
            }
        };
        let degree = Scalar::from(self.degree as i64);
        let include_intercept = Scalar::from(self.include_intercept);
        let extrapolation = Extrapolation::ALL
            .into_iter()
            .find(|(_, value)| *value == self.extrapolation && *value != Extrapolation::Raise)
            .map(|(name, _)| Scalar::from(PlSmallStr::from_static(name)));
        let scalars = [
            (Self::DEGREE_PARAMETER, Some(degree)),
            (Self::INTERCEPT_PARAMETER, Some(include_intercept)),
            (Self::LOWER_PARAMETER, self.lower_bound.map(Scalar::from)),
            (Self::UPPER_PARAMETER, self.upper_bound.map(Scalar::from)),
            (Self::EXTRAPOLATION_PARAMETER, extrapolation),
        ];
        let scalars = scalars
            .into_iter()
            .filter_map(|(name, value)| Some((name, ParameterValue::Scalar(value?))));
        std::iter::once(knots).chain(scalars).collect()
    }

    /// The number of columns
    fn df(&self) -> usize {
        let knots = match &self.knots {
            Knots::Quantiles(count) => *count,
            Knots::Values(knots) => knots.len(),
        };
        knots + self.degree + usize::from(self.include_intercept)
    }

    /// The position of the first basis function that is a column
    fn first(&self) -> usize {
        usize::from(!self.include_intercept)
    }

    pub(super) fn components(&self) -> Vec<ComponentKey> {
        (self.first()..self.first() + self.df())
            .map(|position| ComponentKey::Scalar(Scalar::from(position as i64)))
            .collect()
    }
}

fn scalar(value: &ParameterValue) -> Option<AnyValue<'_>> {
    match value {
        ParameterValue::Scalar(value) => Some(value.as_any_value()),
        _ => None,
    }
}

fn count(name: &str, value: Option<ParameterValue>) -> Result<Option<usize>, TransformError> {
    let Some(value) = value else {
        return Ok(None);
    };
    match scalar(&value) {
        Some(AnyValue::Int64(value)) if value > 0 => Ok(Some(value as usize)),
        _ => Err(TransformError::InvalidParameter(format!(
            "`{name}` must be a positive integer"
        ))),
    }
}

fn number(name: &str, value: &ParameterValue) -> Result<f64, TransformError> {
    match scalar(value) {
        Some(AnyValue::Int64(value)) => Ok(value as f64),
        Some(AnyValue::Float64(value)) => Ok(value),
        _ => Err(TransformError::InvalidParameter(format!(
            "`{name}` must be a number"
        ))),
    }
}

/// Prints every digit of a float, so that different values have different names
fn render_scalar(value: &Scalar) -> String {
    match value.as_any_value() {
        AnyValue::Float64(value) => format!("{value:?}"),
        AnyValue::StringOwned(value) => format!("'{value}'"),
        AnyValue::String(value) => format!("'{value}'"),
        value => value.to_string(),
    }
}

impl TransformDefinition for SplineDefinition {
    fn name(&self) -> &'static str {
        "bs"
    }

    fn expands(&self) -> bool {
        true
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::Exactly(1)
    }

    fn parameters(&self) -> BTreeMap<&'static str, ParameterValue> {
        self.keywords().into_iter().collect()
    }

    fn call_name(&self, arguments: &[&str]) -> PlSmallStr {
        let keywords = self
            .keywords()
            .iter()
            .map(|(name, value)| match value {
                ParameterValue::Scalar(value) => format!("{name}={}", render_scalar(value)),
                ParameterValue::List(values) => {
                    let values = values.iter().map(render_scalar).collect::<Vec<_>>();
                    format!("{name}=[{}]", values.join(", "))
                }
                ParameterValue::Map(_) => unreachable!("no parameter is a map"),
            })
            .collect::<Vec<_>>();
        let keywords = keywords.iter().map(String::as_str);
        call_name(self.name(), arguments.iter().copied().chain(keywords))
    }
}

#[derive(Debug)]
pub(crate) struct SplineState {
    field: Field,
    /// The knots in ascending order, with each boundary repeated `degree + 1` times
    knots: Vec<f64>,
}

impl SplineState {
    /// Computes the `values.len()` basis functions that are not zero at `x`, and returns the
    /// position of the first one
    fn evaluate(&self, x: f64, values: &mut [f64]) -> usize {
        let knots = &self.knots;
        let degree = values.len() - 1;
        // The interval between two knots that holds `x` or is the nearest to it. The last one is
        // closed, so that it holds the upper bound even if it has no width because an inner knot
        // lies there too
        let next = knots
            .partition_point(|&knot| knot <= x.max(knots[0]))
            .min(knots.len() - values.len());

        // Cox-de Boor: the functions of each degree are weighted sums of those one degree lower
        values[0] = 1.0;
        for order in 1..=degree {
            let mut carried = 0.0;
            for index in 0..order {
                let (left, right) = (knots[next + index - order], knots[next + index]);
                if left == right {
                    // Without a width, the function keeps all of its weight
                    values[index] += carried;
                    carried = 0.0;
                    continue;
                }
                let scaled = values[index] / (right - left);
                values[index] = carried + (right - x) * scaled;
                carried = (x - left) * scaled;
            }
            values[order] = carried;
        }
        next - 1 - degree
    }
}

impl Definition<SplineState> for SplineDefinition {
    type Input = PreparedInput;
    type Output = DataFrame;
    type Error = TransformError;

    fn validate(&self, state: &SplineState, inputs: &PreparedInput) -> Result<(), TransformError> {
        let (field, _) = inputs.single()?;
        if field.name() != state.field.name() {
            return Err(TransformError::InputNamesMismatch {
                expected: vec![state.field.name().clone()],
                actual: vec![field.name().clone()],
            });
        }
        if field.dtype() != state.field.dtype() {
            return Err(TransformError::InputTypeMismatch {
                name: field.name().clone(),
                expected: state.field.dtype().to_string(),
                actual: field.dtype().to_string(),
            });
        }
        Ok(())
    }

    fn fit(&self, inputs: &PreparedInput) -> Result<SplineState, TransformError> {
        let (field, input) = inputs.single()?;
        validate_numeric_field(field)?;
        let input = input.as_materialized_series().cast(&DataType::Float64)?;
        let mut values = input.filter(&input.is_finite()?)?;
        let no_values =
            || TransformError::NumericalError("no finite values to place the knots at".into());
        let lower = self.lower_bound.or(values.min()?).ok_or_else(no_values)?;
        let upper = self.upper_bound.or(values.max()?).ok_or_else(no_values)?;
        if lower >= upper {
            return Err(TransformError::NumericalError(format!(
                "the input has no range between {lower} and {upper}"
            )));
        }
        // Values outside of the bounds do not move the quantiles
        if let Some(bound) = self.lower_bound {
            values = values.filter(&values.gt_eq(bound)?)?;
        }
        if let Some(bound) = self.upper_bound {
            values = values.filter(&values.lt_eq(bound)?)?;
        }

        let mut knots = vec![lower; self.degree + 1];
        match &self.knots {
            Knots::Quantiles(count) => {
                // R and Formulaic round the probabilities like this. Among tied values, the last
                // digit can decide whether a knot equals them or lies just above
                let step = 1.0 / (count + 1) as f64;
                for index in 1..=*count {
                    let probability = index as f64 * step;
                    let knot = values.quantile_reduce(probability, QuantileMethod::Linear)?;
                    knots.push(knot.as_any_value().extract().ok_or_else(no_values)?);
                }
            }
            Knots::Values(values) => {
                if let Some(knot) = values.iter().find(|&&knot| knot < lower || knot > upper) {
                    return Err(TransformError::InvalidParameter(format!(
                        "the knot {knot} is outside of the bounds {lower} and {upper}"
                    )));
                }
                knots.extend(values);
            }
        }
        knots.resize(knots.len() + self.degree + 1, upper);
        Ok(SplineState {
            field: field.clone(),
            knots,
        })
    }

    fn transform(
        &self,
        state: &SplineState,
        inputs: &PreparedInput,
    ) -> Result<DataFrame, TransformError> {
        let (_, input) = inputs.single()?;
        let (lower, upper) = (state.knots[0], state.knots[state.knots.len() - 1]);
        let height = input.len();
        // Missing values stay missing. Infinity is a value outside of the bounds
        let mut columns = vec![vec![None; height]; self.first() + self.df()];
        let mut values = vec![0.0; self.degree + 1];
        for (row, x) in input.cast(&DataType::Float64)?.f64()?.iter().enumerate() {
            let Some(x) = x.filter(|x| !x.is_nan()) else {
                continue;
            };
            let x = match self.extrapolation {
                _ if (lower..=upper).contains(&x) => Some(x),
                // Infinity stays missing where it has no value, so that a fit leaves the row out,
                // as it does for `log(0)`
                Extrapolation::Raise | Extrapolation::Extend if x.is_infinite() => continue,
                Extrapolation::Raise => {
                    return Err(TransformError::NumericalError(format!(
                        "{x} is outside of the bounds {lower} and {upper}"
                    )));
                }
                Extrapolation::Clip => Some(x.clamp(lower, upper)),
                Extrapolation::Na => continue,
                Extrapolation::Zero => None,
                Extrapolation::Extend => Some(x),
            };
            columns
                .iter_mut()
                .for_each(|column| column[row] = Some(0.0));
            let Some(x) = x else {
                continue;
            };
            let first = state.evaluate(x, &mut values);
            for (column, &value) in columns[first..].iter_mut().zip(&values) {
                column[row] = Some(value);
            }
        }
        let columns = columns
            .into_iter()
            .skip(self.first())
            .enumerate()
            .map(|(position, values)| {
                let values = values.into_iter().collect::<Float64Chunked>();
                values.with_name(output_column_name(position)).into_column()
            })
            .collect::<Vec<Column>>();
        Ok(DataFrame::new(height, columns)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::Fitted;

    fn prepare(values: &[Option<f64>]) -> PreparedInput {
        PreparedInput::new(&[Column::new("x".into(), values)], false).unwrap()
    }

    fn fit(
        (df, degree, include_intercept): (usize, usize, bool),
        values: &[f64],
    ) -> Result<Fitted<SplineDefinition, SplineState>, TransformError> {
        let definition = SplineDefinition {
            knots: Knots::Quantiles(df - degree - usize::from(include_intercept)),
            degree,
            include_intercept,
            lower_bound: None,
            upper_bound: None,
            extrapolation: Extrapolation::Raise,
        };
        let values = values.iter().copied().map(Some).collect::<Vec<_>>();
        Fitted::fit(definition, &prepare(&values))
    }

    fn assert_row(output: &DataFrame, row: usize, expected: &[f64]) {
        assert_eq!(output.width(), expected.len());
        for (column, expected) in output.columns().iter().zip(expected) {
            let actual = column.f64().unwrap().get(row).unwrap();
            assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
        }
    }

    #[test]
    fn basis_matches_r() -> Result<(), TransformError> {
        // `splines::bs(x, df = 4, degree = 2)`, without and with `intercept = TRUE`
        let x = [0.0, 1.0, 2.0, 4.0, 8.0];
        let input = prepare(&x.map(Some));
        let output = fit((4, 2, false), &x)?.transform(&input)?;
        assert_row(&output, 0, &[0.0, 0.0, 0.0, 0.0]);
        assert_row(&output, 1, &[0.7125, 0.225, 0.0, 0.0]);
        assert_row(&output, 3, &[0.0, 0.5142857143, 0.4653061224, 0.0204081633]);
        assert_row(&output, 4, &[0.0, 0.0, 0.0, 1.0]);
        let output = fit((4, 2, true), &x)?.transform(&input)?;
        assert_row(&output, 0, &[1.0, 0.0, 0.0, 0.0]);
        assert_row(&output, 1, &[0.25, 0.6875, 0.0625, 0.0]);
        Ok(())
    }

    #[test]
    fn given_knots_replace_the_quantiles() -> Result<(), TransformError> {
        let input = prepare(&[0.0, 1.0, 2.0, 8.0].map(Some));
        let mut definition = SplineDefinition {
            knots: Knots::Values(vec![4.0]),
            degree: 1,
            include_intercept: false,
            lower_bound: None,
            upper_bound: None,
            extrapolation: Extrapolation::Raise,
        };
        let output = Fitted::fit(definition.clone(), &input)?.transform(&input)?;
        assert_row(&output, 1, &[0.25, 0.0]);
        assert_row(&output, 3, &[0.0, 1.0]);

        // As in R, knots on the upper bound move the largest value to another column
        definition.knots = Knots::Values(vec![8.0, 8.0]);
        let output = Fitted::fit(definition.clone(), &input)?.transform(&input)?;
        assert_row(&output, 3, &[0.0, 1.0, 0.0]);

        for knot in [-1.0, 9.0] {
            definition.knots = Knots::Values(vec![knot]);
            let error = definition.fit(&input).unwrap_err().to_string();
            assert!(error.contains(&format!("the knot {knot} is outside of the bounds 0 and 8")));
        }
        Ok(())
    }

    #[test]
    fn bounds_replace_the_range_of_the_data() -> Result<(), TransformError> {
        // The knots are 0, 3 and 8; the median is taken within the bounds
        let definition = SplineDefinition {
            knots: Knots::Quantiles(1),
            degree: 1,
            include_intercept: false,
            lower_bound: Some(0.0),
            upper_bound: Some(8.0),
            extrapolation: Extrapolation::Clip,
        };
        let fitted = Fitted::fit(definition, &prepare(&[2.0, 3.0, 4.0, 9.0].map(Some)))?;
        let output = fitted.transform(&prepare(&[Some(1.5), Some(8.0)]))?;
        assert_row(&output, 0, &[0.5, 0.0]);
        assert_row(&output, 1, &[0.0, 1.0]);
        Ok(())
    }

    #[test]
    fn new_data_reuses_the_fitted_knots() -> Result<(), TransformError> {
        // The knots are 0, 2 and 4
        let fitted = fit((2, 1, false), &[0.0, 1.0, 2.0, 3.0, 4.0])?;
        let output = fitted.transform(&prepare(&[Some(3.0), None, Some(f64::NAN)]))?;
        assert_row(&output, 0, &[0.5, 0.5]);
        assert!(
            output
                .columns()
                .iter()
                .all(|column| column.null_count() == 2)
        );
        assert_eq!(fitted.transform(&prepare(&[]))?.shape(), (0, 2));

        let error = fitted.transform(&prepare(&[Some(5.0)])).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("5 is outside of the bounds 0 and 4")
        );
        Ok(())
    }

    #[test]
    fn extrapolation_sets_the_values_outside_of_the_bounds() -> Result<(), TransformError> {
        // One line from 0 at the lower bound 0 to 1 at the upper bound 4
        let mut definition = SplineDefinition {
            knots: Knots::Quantiles(0),
            degree: 1,
            include_intercept: false,
            lower_bound: None,
            upper_bound: None,
            extrapolation: Extrapolation::Raise,
        };
        let training = prepare(&[Some(0.0), Some(4.0)]);
        let new = [-2.0, 5.0, f64::NEG_INFINITY, f64::INFINITY].map(Some);
        for (extrapolation, expected) in [
            (
                Extrapolation::Clip,
                [Some(0.0), Some(1.0), Some(0.0), Some(1.0)],
            ),
            (Extrapolation::Na, [None; 4]),
            (Extrapolation::Zero, [Some(0.0); 4]),
            // The line has no value at infinity
            (Extrapolation::Extend, [Some(-0.5), Some(1.25), None, None]),
        ] {
            definition.extrapolation = extrapolation;
            let output = Fitted::fit(definition.clone(), &training)?.transform(&prepare(&new))?;
            let actual = output.columns()[0].f64()?.iter().collect::<Vec<_>>();
            assert_eq!(actual, expected, "{extrapolation:?}");
        }

        // Without a rule for values outside of the bounds, only a finite one is an error
        definition.extrapolation = Extrapolation::Raise;
        let fitted = Fitted::fit(definition, &training)?;
        for x in &new[..2] {
            let error = fitted.transform(&prepare(&[*x])).unwrap_err().to_string();
            assert!(
                error.contains("is outside of the bounds 0 and 4"),
                "{error}"
            );
        }
        let output = fitted.transform(&prepare(&new[2..]))?;
        assert_eq!(output.columns()[0].null_count(), 2);
        Ok(())
    }

    #[test]
    fn repeated_knots_select_the_right_column() -> Result<(), TransformError> {
        // Two inner knots at the upper bound, then one; the values are those of R
        let x = [0.0, 1.0, 1.0, 1.0, 1.0];
        for degree in [1, 2] {
            let output = fit((3, degree, false), &x)?.transform(&prepare(&[Some(1.0)]))?;
            assert_row(&output, 0, &[0.0, 1.0, 0.0]);
        }
        // The knot at 3/5 lies just above 3
        let x = [0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let output = fit((5, 1, false), &x)?.transform(&prepare(&[Some(3.0)]))?;
        assert_row(&output, 0, &[0.0, 1.0, 0.0, 0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn fit_rejects_inputs_without_a_range() {
        for (values, message) in [
            (&[2.0, 2.0][..], "the input has no range between 2 and 2"),
            (&[][..], "no finite values"),
            (&[f64::INFINITY][..], "no finite values"),
        ] {
            let error = fit((3, 3, false), values).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
        }

        let bound = |value: f64| Some(ParameterValue::Scalar(Scalar::from(value)));
        for upper in [bound(2.0), None] {
            let definition =
                SplineDefinition::from_parameters(None, None, None, None, bound(5.0), upper, None);
            let error = definition.unwrap().fit(&prepare(&[Some(2.0)])).unwrap_err();
            assert!(error.to_string().contains("no range between 5 and 2"));
        }
    }
}
