use crate::fit::Definition;
use crate::formula::ComponentKey;
use crate::transform::input::{
    PreparedInput, argument_column_name, output_column_name, validate_numeric_field,
};
use crate::transform::{ParameterValue, TransformDefinition, call_name};
use crate::{ArgumentCount, TransformError};
use polars::prelude::{
    AnyValue, Column, DataFrame, DataType, Expr, Float64Chunked, IntoColumn, IntoLazy, NULL,
    PlSmallStr, Scalar, col, lit, when,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PolynomialDefinition {
    degree: usize,
    raw: bool,
}

impl PolynomialDefinition {
    pub(crate) const DEGREE_PARAMETER: &str = "degree";
    pub(crate) const RAW_PARAMETER: &str = "raw";

    pub(crate) fn from_parameters(
        degree: Option<ParameterValue>,
        raw: Option<ParameterValue>,
    ) -> Result<Self, TransformError> {
        let degree = match degree {
            None => Some(1),
            Some(ParameterValue::Scalar(value)) => match value.as_any_value() {
                AnyValue::Int64(degree @ 1..) => usize::try_from(degree).ok(),
                _ => None,
            },
            Some(_) => None,
        };
        let degree = degree.ok_or_else(|| {
            TransformError::InvalidParameter("`degree` must be a positive integer".into())
        })?;
        let raw = match raw {
            None => Some(false),
            Some(ParameterValue::Scalar(value)) => match value.as_any_value() {
                AnyValue::Boolean(raw) => Some(raw),
                _ => None,
            },
            Some(_) => None,
        };
        let raw =
            raw.ok_or_else(|| TransformError::InvalidParameter("`raw` must be a boolean".into()))?;

        Ok(Self { degree, raw })
    }
    pub(super) fn components(&self) -> Vec<ComponentKey> {
        (1..=self.degree)
            .map(|basis_index| ComponentKey::Scalar(Scalar::from(basis_index as i64)))
            .collect()
    }
}

impl TransformDefinition for PolynomialDefinition {
    fn name(&self) -> &'static str {
        "poly"
    }

    fn expands(&self) -> bool {
        true
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::Exactly(1)
    }

    fn parameters(&self) -> BTreeMap<&'static str, ParameterValue> {
        BTreeMap::from([
            (
                Self::DEGREE_PARAMETER,
                ParameterValue::Scalar(Scalar::from(self.degree as i64)),
            ),
            (
                Self::RAW_PARAMETER,
                ParameterValue::Scalar(Scalar::from(self.raw)),
            ),
        ])
    }

    fn call_name(&self, arguments: &[&str]) -> PlSmallStr {
        let degree = format!("{}={}", Self::DEGREE_PARAMETER, self.degree);
        let raw = format!("{}={}", Self::RAW_PARAMETER, self.raw);

        call_name(
            self.name(),
            arguments
                .iter()
                .copied()
                .chain([degree.as_str(), raw.as_str()]),
        )
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum PolynomialState {
    Raw,
    Orthogonal(OrthogonalBasis),
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct OrthogonalBasis {
    // The fitted constant q0 = 1 / sqrt(number of finite training values).
    initial_value: f64,
    steps: Vec<RecurrenceStep>,
}

// q_next = ((x - alpha) * q_current - beta * q_previous) / norm.
#[derive(Debug, Serialize, Deserialize)]
struct RecurrenceStep {
    alpha: f64,
    beta: f64,
    norm: f64,
}

impl PolynomialState {
    fn transform(&self, frame: DataFrame, degree: usize) -> Result<Vec<Column>, TransformError> {
        let name = argument_column_name(0);
        let argument = finite_values(col(name.clone()));

        match self {
            Self::Raw => {
                let prepared = frame.lazy().select([argument]).collect()?;
                let values = prepared.column(name.as_str())?;
                let mut columns = Vec::with_capacity(degree);
                columns.push(values.clone());

                // Reuse each power to compute the next with one multiplication.
                for exponent in 2..=degree {
                    columns.push((&columns[exponent - 2] * values)?);
                }

                Ok(columns)
            }

            Self::Orthogonal(basis) => {
                let prepared = frame.lazy().select([argument]).collect()?;
                basis.transform(prepared.column(name.as_str())?)
            }
        }
    }
}

impl OrthogonalBasis {
    fn transform(&self, values: &Column) -> Result<Vec<Column>, TransformError> {
        let values = values.f64()?.rechunk();
        let array = values
            .downcast_iter()
            .next()
            .expect("rechunked input has one array");
        let values = array.values().as_slice();
        let mut columns: Vec<Float64Chunked> = Vec::with_capacity(self.steps.len());

        // Compute on value buffers; apply the input null mask to each output afterward.
        for (index, step) in self.steps.iter().enumerate() {
            let degree = index + 1;
            let next = match degree {
                1 => values
                    .iter()
                    .map(|x| ((x - step.alpha) * self.initial_value) / step.norm)
                    .collect(),
                2 => values
                    .iter()
                    .zip(columns[0].cont_slice()?)
                    .map(|(x, current)| {
                        ((x - step.alpha) * current - step.beta * self.initial_value) / step.norm
                    })
                    .collect(),
                _ => {
                    let current = columns[degree - 2].cont_slice()?;
                    let previous = columns[degree - 3].cont_slice()?;

                    values
                        .iter()
                        .zip(current)
                        .zip(previous)
                        .map(|((x, current), previous)| {
                            ((x - step.alpha) * current - step.beta * previous) / step.norm
                        })
                        .collect()
                }
            };

            columns.push(Float64Chunked::from_vec("".into(), next));
        }

        Ok(columns
            .into_iter()
            .map(|column| {
                column
                    .with_validity(array.validity().cloned())
                    .into_column()
            })
            .collect())
    }

    fn training_frame(input: &PreparedInput, degree: usize) -> Result<DataFrame, TransformError> {
        const PREFIX_SIZE: usize = 1_000;

        let name = argument_column_name(0);
        let frame = input
            .frame
            .clone()
            .lazy()
            .select([finite_values(col(name.clone()))])
            .drop_nulls(None)
            .collect()?;

        let values = frame.column(name.as_str())?;
        let prefix = values.head(Some(PREFIX_SIZE));
        let distinct = prefix.n_unique()?;
        // A sufficient prefix proves success; otherwise count all values before rejecting.
        let distinct = if distinct <= degree && prefix.len() < values.len() {
            values.n_unique()?
        } else {
            distinct
        };

        if degree >= distinct {
            return Err(TransformError::NumericalError(format!(
                "orthogonal polynomial degree {degree} requires at least {} distinct finite values; found {distinct}",
                degree.saturating_add(1),
            )));
        }

        Ok(frame)
    }

    fn fit(input: &PreparedInput, degree: usize) -> Result<Self, TransformError> {
        let frame = Self::training_frame(input, degree)?;
        let values = frame
            .column(argument_column_name(0).as_str())?
            .f64()?
            .rechunk();
        let values = values.cont_slice()?;
        let initial_value = 1.0 / (values.len() as f64).sqrt();
        let mut previous = vec![0.0; values.len()];
        let mut current = vec![initial_value; values.len()];
        let mut beta = 0.0_f64;
        let mut steps = Vec::with_capacity(degree);

        for exponent in 1..=degree {
            let alpha = sum_in_lanes(
                values
                    .iter()
                    .zip(&current)
                    .map(|(value, current)| value * current * current),
            );
            if !alpha.is_finite() || !beta.is_finite() {
                return Err(TransformError::NumericalError(format!(
                    "invalid orthogonal polynomial coefficients at degree {exponent}"
                )));
            }

            // Overwrite the previous vector with the next recurrence residual
            for ((previous, current), value) in previous.iter_mut().zip(&current).zip(values) {
                *previous = (value - alpha) * current - beta * *previous;
            }
            let next_norm2 = sum_in_lanes(previous.iter().map(|value| value * value));

            if !next_norm2.is_finite() || next_norm2 <= 0.0 {
                return Err(TransformError::NumericalError(format!(
                    "invalid orthogonal polynomial normalization at degree {exponent}"
                )));
            }

            let norm = next_norm2.sqrt();
            steps.push(RecurrenceStep { alpha, beta, norm });
            // Keep both recurrence vectors normalized between iterations
            for value in &mut previous {
                *value /= norm;
            }
            // Advance the recurrence by swapping buffers instead of allocating
            std::mem::swap(&mut previous, &mut current);
            beta = norm;
        }

        Ok(Self {
            initial_value,
            steps,
        })
    }
}

impl Definition<PolynomialState> for PolynomialDefinition {
    type Input = PreparedInput;
    type Output = DataFrame;

    fn fit(&self, inputs: &PreparedInput) -> Result<PolynomialState, TransformError> {
        let (field, _) = inputs.single()?;

        validate_numeric_field(field)?;

        Ok(if self.raw {
            PolynomialState::Raw
        } else {
            PolynomialState::Orthogonal(OrthogonalBasis::fit(inputs, self.degree)?)
        })
    }

    fn transform(
        &self,
        basis: &PolynomialState,
        inputs: &PreparedInput,
    ) -> Result<Self::Output, TransformError> {
        let frame = inputs.frame.clone();
        let height = frame.height();
        let columns = basis
            .transform(frame, self.degree)?
            .into_iter()
            .enumerate()
            .map(|(position, column)| column.with_name(output_column_name(position)))
            .collect();

        Ok(DataFrame::new(height, columns)?)
    }
}

fn finite_values(input: Expr) -> Expr {
    let input = input.cast(DataType::Float64);

    when(input.clone().is_finite())
        .then(input)
        .otherwise(lit(NULL))
}

// Use four partial sums so the CPU can overlap additions.
fn sum_in_lanes(mut values: impl Iterator<Item = f64>) -> f64 {
    let mut sums = [0.0; 4];
    'input: loop {
        for sum in &mut sums {
            let Some(value) = values.next() else {
                break 'input;
            };
            *sum += value;
        }
    }
    sums.into_iter().sum()
}

#[cfg(test)]
mod tests {
    use crate::{ColumnSelection, ModelError};
    use polars::prelude::{DataFrame, df};

    /// The columns of `source` for `input`, after fitting it on `training`
    fn columns(
        source: &str,
        training: &DataFrame,
        input: &DataFrame,
    ) -> Result<Vec<Vec<Option<f64>>>, ModelError> {
        let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
        let models = models
            .fit(training, ColumnSelection::All)?
            .transform(input)?;
        let frame = models.iter().next().unwrap().frame().unwrap();
        let columns = frame.columns().iter();
        Ok(columns
            .map(|column| column.f64().unwrap().iter().collect())
            .collect())
    }

    fn data(x: &[f64]) -> DataFrame {
        df!("x" => x).unwrap()
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-10,
            "expected {expected}, received {actual}"
        );
    }

    #[test]
    fn degree_must_be_a_positive_integer() {
        for degree in ["0", "-1", "3.0", "true", "'3'"] {
            assert!(
                crate::parse(&format!("y ~ poly(x, degree={degree})")).is_err(),
                "{degree}"
            );
        }
    }

    #[test]
    fn raw_must_be_a_boolean() {
        for raw in ["1", "1.0", "'true'"] {
            assert!(
                crate::parse(&format!("y ~ poly(x, raw={raw})")).is_err(),
                "{raw}"
            );
        }
    }

    #[test]
    fn orthogonal_columns_are_centered_and_orthonormal() {
        for scale in [1e-20, 1.0, 1e20] {
            let data = data(&std::array::from_fn::<_, 20, _>(|i| (i * i) as f64 * scale));
            let columns = columns("poly(x, 10)", &data, &data).unwrap();
            for (index, left) in columns.iter().enumerate() {
                assert_close(left.iter().flatten().sum(), 0.0);
                for (other, right) in columns.iter().enumerate() {
                    let products = left.iter().flatten().zip(right.iter().flatten());
                    let product = products.map(|(left, right)| left * right).sum();
                    assert_close(product, if index == other { 1.0 } else { 0.0 });
                }
            }
        }
    }

    #[test]
    fn orthogonal_prediction_uses_the_training_basis() {
        // The input has enough distinct values for a basis of its own
        let (training, input) = (data(&[9.0, 10.0, 11.0]), data(&[12.0, 13.0, 15.0]));
        let columns = columns("poly(x, 2)", &training, &input).unwrap();
        assert_close(columns[0][0].unwrap(), 2.0 / 2.0_f64.sqrt());
        assert_close(columns[1][0].unwrap(), 10.0 / 6.0_f64.sqrt());
    }

    #[test]
    fn orthogonal_prediction_reads_every_chunk() {
        let training = data(&[-1.0, 0.0, 1.0]);
        let chunked = data(&[1.0]).vstack(&data(&[2.0])).unwrap();
        assert_eq!(
            columns("poly(x, 2)", &training, &chunked).unwrap(),
            columns("poly(x, 2)", &training, &data(&[1.0, 2.0])).unwrap(),
        );
    }

    #[test]
    fn orthogonal_fit_ignores_nonfinite_values() {
        let x = [
            Some(-1.0),
            Some(0.0),
            Some(1.0),
            None,
            Some(0.0),
            Some(1.0),
            Some(-1.0),
        ];
        let training = df!("x" => x, "z" => [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let input = df!("x" => [3.0], "z" => [1.0]).unwrap();
        assert_eq!(
            columns("poly(div(x, z), 2)", &training, &input).unwrap(),
            columns("poly(div(x, z), 2)", &training.head(Some(3)), &input).unwrap(),
        );
    }

    #[test]
    fn missing_and_nonfinite_values_are_missing_in_every_column() {
        let input = df!("x" => [None, Some(f64::NAN), Some(f64::INFINITY)]).unwrap();
        for source in ["poly(x, 2)", "poly(x, 2, raw=true)"] {
            let columns = columns(source, &data(&[-1.0, 0.0, 1.0]), &input).unwrap();
            assert_eq!(columns, [[None; 3]; 2], "{source}");
        }
    }

    #[test]
    fn empty_input_gives_empty_columns() {
        for source in ["poly(x, 2)", "poly(x, 2, raw=true)"] {
            let columns = columns(source, &data(&[-1.0, 0.0, 1.0]), &data(&[])).unwrap();
            assert_eq!(columns, [[], []], "{source}");
        }
    }

    #[test]
    fn orthogonal_fit_needs_more_distinct_finite_values_than_its_degree() {
        for (degree, values) in [
            (1, &[f64::NAN, 1.0, f64::INFINITY][..]),
            (1, &[0.0, -0.0]),
            (2, &[0.0, 1.0, 0.0, 1.0]),
        ] {
            let data = data(values);
            let source = format!("poly(x, {degree})");
            assert!(
                columns(&source, &data, &data).is_err(),
                "{source} of {values:?}"
            );
        }
    }

    #[test]
    fn distinct_values_are_counted_in_the_whole_column() {
        let mut values = [0.0; 2_001];
        values[2_000] = 1.0;
        let data = data(&values);
        assert!(columns("poly(x, 1)", &data, &data).is_ok());
        assert!(columns("poly(x, 2)", &data, &data).is_err());
    }

    #[test]
    fn orthogonal_fit_rejects_norms_that_overflow_or_underflow() {
        for values in [[-f64::MAX, 0.0, f64::MAX], [-1e-200, 0.0, 1e-200]] {
            let data = data(&values);
            assert!(columns("poly(x, 1)", &data, &data).is_err(), "{values:?}");
        }
    }

    #[test]
    fn raw_columns_are_powers() {
        let data = df!("x" => [2, -3]).unwrap();
        assert_eq!(
            columns("poly(x, 3, raw=true)", &data, &data).unwrap(),
            [[2.0, -3.0], [4.0, 9.0], [8.0, -27.0]].map(|column| column.map(Some)),
        );
    }
}
