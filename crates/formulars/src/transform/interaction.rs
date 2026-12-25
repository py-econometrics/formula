use super::codes::{CODE_COLUMN, Codes};
use super::input::{argument_column_name, output_column_name};
use super::{ArgumentCount, FactorData, TransformDefinition, TransformError};
use crate::fit::{Definition, Fit};
use polars::prelude::{
    DataFrame, DataType, Expr, IntoColumn, IntoLazy, PlSmallStr, PolarsResult, UInt32Chunked, col,
    lit, when,
};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and;
use polars_arrow::datatypes::ArrowDataType;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct InteractionDefinition;

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum InteractionState {
    Categorical {
        /// The number of codes of the left and of the right argument
        counts: [u32; 2],
        /// The observed joint codes `left * counts[1] + right`. Combinations in which both codes
        /// are kept come first, then those in which either code is omitted
        observed: Vec<u64>,
        /// The number of observed combinations whose codes are both kept
        kept: u32,
    },
    Mixed {
        /// The number of columns of the left and of the right argument
        widths: [usize; 2],
    },
}

impl InteractionState {
    pub(crate) fn argument_columns(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (right_count, columns) = match self {
            Self::Categorical { counts, kept, .. } => (u64::from(counts[1]), *kept as usize),
            Self::Mixed { widths } => (widths[1] as u64, widths[0] * widths[1]),
        };
        (0..columns).map(move |column| {
            // A joint index is `left * right_count + right`. The columns of a product are all
            // pairs, so the joint index of a product's column is the column's position
            let joint = match self {
                Self::Categorical { observed, .. } => observed[column],
                Self::Mixed { .. } => column as u64,
            };
            let (left, right) = decode_joint_code(joint, right_count);
            (left as usize, right as usize)
        })
    }

    /// Construct products of `left` and `right` for selected `columns`
    pub(super) fn products(
        &self,
        left: &FactorData,
        right: &FactorData,
        columns: &BTreeSet<usize>,
    ) -> Result<DataFrame, TransformError> {
        let [left_columns, right_columns] = [left, right].map(FactorData::columns);
        // Get faster multiplication by removing validity mask (before re-applying it at the end)
        let validities = left_columns
            .iter()
            .chain(right_columns)
            .map(|column| column.as_ref()?.rechunk_validity())
            .collect::<Vec<_>>();
        let inputs = left_columns
            .iter()
            .chain(right_columns)
            .zip(&validities)
            .enumerate()
            .filter_map(|(index, (column, validity))| {
                let column = column.as_ref()?;
                let column = match validity {
                    Some(_) => column
                        .as_materialized_series()
                        .with_validity(None)
                        .into_column(),
                    None => column.clone(),
                };
                Some(column.with_name(argument_column_name(index)))
            })
            .collect();
        // The columns of an argument with codes are indicator columns
        let [left_indicates, right_indicates] =
            [left, right].map(|argument| argument.codes().is_some());
        let (products, factors): (Vec<_>, Vec<_>) = self
            .argument_columns()
            .enumerate()
            .filter(|(position, _)| columns.contains(position))
            .map(|(position, (left, right))| {
                let indices = [left, left_columns.len() + right];
                let [left, right] = indices.map(|index| col(argument_column_name(index)));
                let product = match (left_indicates, right_indicates) {
                    (true, false) => indicator_product(left, right),
                    (false, true) => indicator_product(right, left),
                    _ => left.cast(DataType::Float64) * right.cast(DataType::Float64),
                };
                (product.alias(output_column_name(position)), indices)
            })
            .unzip();
        // Polars evaluates the expressions of one selection in parallel
        let frame = DataFrame::new_infer_height(inputs)?
            .lazy()
            .select(products)
            .collect()?;
        let products = frame
            .columns()
            .iter()
            .zip(factors)
            .map(|(product, [left, right])| {
                match combine_validities_and(validities[left].as_ref(), validities[right].as_ref())
                {
                    Some(validity) => product
                        .as_materialized_series()
                        .with_validity(Some(validity))
                        .into_column(),
                    None => product.clone(),
                }
            })
            .collect();
        Ok(DataFrame::new_infer_height(products)?)
    }
}

/// The two arguments of an interaction
fn arguments(inputs: &[FactorData]) -> Result<[&FactorData; 2], TransformError> {
    let [left, right] = inputs else {
        return Err(TransformError::InputCountMismatch {
            expected: ArgumentCount::Exactly(2),
            actual: inputs.len(),
        });
    };
    Ok([left, right])
}

fn code_array(codes: &Codes) -> PolarsResult<PrimitiveArray<u32>> {
    let codes = codes.codes().as_materialized_series().u32()?.rechunk();
    Ok(codes.downcast_as_array().clone())
}

fn observed_joint_codes(left: &Codes, right: &Codes) -> PolarsResult<Vec<u64>> {
    let right_count = right.count() as usize;
    let mut seen = vec![false; left.count() as usize * right_count];
    let [left, right] = [code_array(left)?, code_array(right)?];
    let (left_values, right_values) = (left.values().as_slice(), right.values().as_slice());
    let mut mark = |row: usize| {
        seen[left_values[row] as usize * right_count + right_values[row] as usize] = true
    };
    match combine_validities_and(left.validity(), right.validity()) {
        Some(valid) => valid.true_idx_iter().for_each(&mut mark),
        None => (0..left_values.len()).for_each(&mut mark),
    }
    Ok(seen
        .iter()
        .enumerate()
        .filter_map(|(joint, &seen)| seen.then_some(joint as u64))
        .collect())
}

/// Joint codes are constructed as `left * right.count() + right`
fn combination_codes(
    left: &Codes,
    right: &Codes,
    observed: &[u64],
    kept: u32,
) -> PolarsResult<Codes> {
    const UNOBSERVED: u32 = u32::MAX;
    let right_count = u64::from(right.count());
    let joint_count = u64::from(left.count()) * right_count;
    // The position in `observed` of each joint code
    let mut table = vec![UNOBSERVED; joint_count as usize];
    for (code, &joint) in observed.iter().enumerate() {
        table[joint as usize] = code as u32;
    }
    let [left, right] = [code_array(left)?, code_array(right)?];
    let values = left
        .values()
        .iter()
        .zip(right.values().iter())
        .map(|(&left, &right)| {
            let joint = u64::from(left) * right_count + u64::from(right);
            // A null code can hold any value, so a row with a null code can have a joint code
            // beyond the table
            table.get(joint as usize).copied().unwrap_or(UNOBSERVED)
        })
        .collect::<Vec<_>>();
    let observed_rows =
        Bitmap::from_trusted_len_iter(values.iter().map(|&code| code != UNOBSERVED));
    let both = combine_validities_and(left.validity(), right.validity());
    let validity = combine_validities_and(both.as_ref(), Some(&observed_rows));
    let array = PrimitiveArray::new(ArrowDataType::UInt32, values.into(), validity);
    Ok(Codes {
        codes: UInt32Chunked::with_chunk(CODE_COLUMN.into(), array).into_column(),
        kept,
        count: observed.len() as u32,
    })
}

/// Decode the code of a combination into its left and right code
fn decode_joint_code(joint: u64, right_count: u64) -> (u64, u64) {
    (joint / right_count, joint % right_count)
}

fn indicator_product(indicator: Expr, values: Expr) -> Expr {
    let values = values.cast(DataType::Float64);
    when(indicator)
        .then(values.clone())
        .otherwise(values * lit(0.0))
}

fn fit_combinations(left: &Codes, right: &Codes) -> Result<InteractionState, TransformError> {
    let observed = observed_joint_codes(left, right)?;
    // Partition into combinations of codes that are kept by both the left and the right side
    let right_count = u64::from(right.count());
    let is_kept = |joint: &u64| {
        let (left_code, right_code) = (joint / right_count, joint % right_count);
        left_code < u64::from(left.kept()) && right_code < u64::from(right.kept())
    };
    let (mut kept, omitted): (Vec<_>, Vec<_>) = observed.into_iter().partition(is_kept);
    let kept_count = kept.len() as u32;
    kept.extend(omitted);

    Ok(InteractionState::Categorical {
        counts: [left.count(), right.count()],
        observed: kept,
        kept: kept_count,
    })
}

impl TransformDefinition for InteractionDefinition {
    fn name(&self) -> &'static str {
        "interaction"
    }

    fn call_name(&self, arguments: &[&str]) -> PlSmallStr {
        arguments.join(":").into()
    }

    fn expands(&self) -> bool {
        true
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::Exactly(2)
    }
}

impl Fit<InteractionDefinition, InteractionState> {
    pub(crate) fn build_products(
        &self,
        arguments: &[&FactorData],
        columns: &BTreeSet<usize>,
    ) -> Result<DataFrame, TransformError> {
        let state = self.fitted_state()?;
        let [left, right] = arguments else {
            unreachable!("an interaction has two arguments");
        };
        state.products(left, right, columns)
    }
}

impl Definition<InteractionState> for InteractionDefinition {
    type Input = [FactorData];
    type Output = FactorData;

    fn fit(&self, inputs: &[FactorData]) -> Result<InteractionState, TransformError> {
        let [left, right] = arguments(inputs)?;
        let widths = [left.width(), right.width()];
        match (left.codes(), right.codes()) {
            (Some(left), Some(right)) => fit_combinations(left, right),
            _ => Ok(InteractionState::Mixed { widths }),
        }
    }

    fn transform(
        &self,
        state: &InteractionState,
        inputs: &[FactorData],
    ) -> Result<Self::Output, TransformError> {
        let [left, right] = arguments(inputs)?;
        let counts = [left.codes(), right.codes()].map(|codes| codes.map(Codes::count));
        let widths = [left.width(), right.width()];
        let unchanged = match state {
            InteractionState::Categorical { counts: fitted, .. } => counts == fitted.map(Some),
            InteractionState::Mixed { widths: fitted } => {
                counts.contains(&None) && widths == *fitted
            }
        };
        assert!(
            unchanged,
            "an interaction's arguments have the codes and columns they had when fitting",
        );
        match state {
            InteractionState::Categorical { observed, kept, .. } => {
                let [left_codes, right_codes] = [left, right].map(|argument| {
                    argument
                        .codes()
                        .expect("the arguments of a categorical interaction have codes")
                });
                Ok(combination_codes(left_codes, right_codes, observed, *kept)?.into())
            }
            InteractionState::Mixed { .. } => {
                Ok(FactorData::unbuilt(None, state.argument_columns().count()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ColumnSelection;
    use polars::prelude::{Column, DataFrame, df};

    /// The columns of `source` for `input`, after fitting it on `training`
    fn columns(source: &str, training: &DataFrame, input: &DataFrame) -> DataFrame {
        let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
        let models = models.fit(training, ColumnSelection::All).unwrap();
        let models = models.transform(input).unwrap();
        models.iter().next().unwrap().frame().unwrap()
    }

    #[test]
    fn categorical_columns_are_the_observed_combinations_of_kept_levels() {
        let data = df!("f" => ["b", "a", "a"], "g" => ["u", "v", "u"]).unwrap();
        for (source, expected) in [
            (
                "C(f):C(g)",
                &[
                    "C(f)[`a`]:C(g)[`u`]",
                    "C(f)[`a`]:C(g)[`v`]",
                    "C(f)[`b`]:C(g)[`u`]",
                ][..],
            ),
            ("C(f, omit='a'):C(g)", &["C(f, omit='a')[`b`]:C(g)[`u`]"]),
            ("C(f):C(g, omit='u')", &["C(f)[`a`]:C(g, omit='u')[`v`]"]),
        ] {
            let columns = columns(source, &data, &data);
            assert_eq!(columns.get_column_names(), expected, "{source}");
        }
    }

    #[test]
    fn unseen_combinations_are_missing_and_omitted_ones_false() {
        let training = df!("f" => ["a", "a", "b"], "g" => ["u", "v", "v"]).unwrap();
        let input = df!("f" => ["a", "a", "b", "b"], "g" => ["u", "v", "v", "u"]).unwrap();
        assert_eq!(
            columns("C(f):C(g, omit='u')", &training, &input),
            df!(
                "C(f)[`a`]:C(g, omit='u')[`v`]" => [Some(false), Some(true), Some(false), None],
                "C(f)[`b`]:C(g, omit='u')[`v`]" => [Some(false), Some(false), Some(true), None],
            )
            .unwrap()
        );
    }

    #[test]
    fn combinations_with_a_missing_level_are_missing() {
        let data = df!(
            "f" => [Some("b"), None, Some("a")],
            "g" => [Some("v"), Some("u"), None],
        )
        .unwrap();
        assert_eq!(
            columns("C(f):C(g)", &data, &data),
            df!("C(f)[`b`]:C(g)[`v`]" => [Some(true), None, None]).unwrap()
        );
    }

    #[test]
    fn factors_without_columns_have_no_products() {
        let data = df!("f" => ["a"], "g" => ["u"], "x" => [1.0]).unwrap();
        for source in ["C(f, omit='a'):C(g)", "C(f, omit='a'):x"] {
            assert_eq!(columns(source, &data, &data).width(), 0, "{source}");
        }
    }

    #[test]
    fn empty_input_gives_empty_columns() {
        let data = df!("f" => ["a"], "g" => ["u"], "x" => [1.0]).unwrap();
        let columns = columns("C(f):C(g) + C(f):x", &data, &data.head(Some(0)));
        assert_eq!(columns.shape(), (0, 2));
    }

    #[test]
    fn numeric_interactions_multiply_every_pair_of_columns() {
        let data = df!("x" => [Some(2), None], "z" => [3, 5]).unwrap();
        let columns = columns("poly(x, 2, raw=true):poly(z, 3, raw=true)", &data, &data);
        let expected = [6.0, 18.0, 54.0, 12.0, 36.0, 108.0];
        assert_eq!(columns.width(), expected.len());
        for (column, expected) in columns.columns().iter().zip(expected) {
            let expected = Column::new(column.name().clone(), [Some(expected), None]);
            assert_eq!(column, &expected);
        }
    }

    #[test]
    fn products_of_integers_do_not_overflow() {
        let data = df!("x" => [1_i64 << 40], "z" => [1_i64 << 40]).unwrap();
        let columns = columns("x:z", &data, &data);
        assert_eq!(columns[0].f64().unwrap().get(0), Some(2.0_f64.powi(80)));
    }

    #[test]
    fn mixed_interactions_give_the_value_for_the_level_and_zero_for_others() {
        let data = df!(
            "f" => [Some("a"), Some("b"), None, Some("a")],
            "x" => [Some(2), Some(-3), Some(1), None],
        )
        .unwrap();
        assert_eq!(
            columns("C(f):x", &data, &data),
            df!(
                "C(f)[`a`]:x" => [Some(2.0), Some(0.0), None, None],
                "C(f)[`b`]:x" => [Some(0.0), Some(-3.0), None, None],
            )
            .unwrap()
        );
    }
}
