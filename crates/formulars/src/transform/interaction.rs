use super::codes::{CODE_COLUMN, Codes};
use super::input::{argument_column_name, output_column_name};
use super::{ArgumentCount, FactorData, TransformDefinition, TransformError};
use crate::fit::{Definition, Fit, FitError};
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
    ) -> Result<DataFrame, FitError<TransformError>> {
        let state = self.state().ok_or(FitError::NotFitted)?;
        let [left, right] = arguments else {
            unreachable!("an interaction has two arguments");
        };
        state
            .products(left, right, columns)
            .map_err(FitError::Transform)
    }
}

impl Definition<InteractionState> for InteractionDefinition {
    type Input = [FactorData];
    type Output = Option<Codes>;
    type Error = TransformError;

    fn fit(&self, inputs: &[FactorData]) -> Result<InteractionState, TransformError> {
        let [left, right] = arguments(inputs)?;
        let widths = [left.width(), right.width()];
        match (left.codes(), right.codes()) {
            (Some(left), Some(right)) => fit_combinations(left, right),
            _ => Ok(InteractionState::Mixed { widths }),
        }
    }

    fn validate(
        &self,
        state: &InteractionState,
        inputs: &[FactorData],
    ) -> Result<(), TransformError> {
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
        Ok(())
    }

    fn transform(
        &self,
        state: &InteractionState,
        inputs: &[FactorData],
    ) -> Result<Self::Output, TransformError> {
        let [left, right] = arguments(inputs)?;
        match state {
            InteractionState::Categorical { observed, kept, .. } => {
                let [left_codes, right_codes] = [left, right].map(|argument| {
                    argument
                        .codes()
                        .expect("the arguments of a categorical interaction have codes")
                });
                let codes = combination_codes(left_codes, right_codes, observed, *kept)?;
                Ok(Some(codes))
            }
            InteractionState::Mixed { .. } => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::Fit;
    use crate::transform::{CategoricalDefinition, Transform};
    use polars::prelude::Column;

    /// The data of a categorical factor with the given codes, numbers of kept and of all codes,
    /// and no columns
    fn categorical(codes: &[Option<u32>], kept: u32, count: u32) -> FactorData {
        let codes = Column::new("codes".into(), codes);
        FactorData::new(
            DataFrame::empty_with_height(codes.len()),
            Some(Codes { codes, kept, count }),
        )
    }

    fn pairs(left: FactorData, right: FactorData) -> Vec<(usize, usize)> {
        let state = InteractionDefinition.fit(&[left, right]).unwrap();
        state.argument_columns().collect()
    }

    #[test]
    fn pairs_decode_observed_joint_codes() {
        let count = 5;
        let left = [count - 1, 1, count - 2].map(Some);
        let right = [count - 2, 2, count - 3].map(Some);
        let expected = [(1, 2), (count - 2, count - 3), (count - 1, count - 2)]
            .map(|(left, right)| (left as usize, right as usize));

        assert_eq!(
            pairs(
                categorical(&left, count, count),
                categorical(&right, count, count)
            ),
            expected
        );
        // Combinations with an omitted code have no column
        assert_eq!(
            pairs(
                categorical(&left, count - 2, count),
                categorical(&right, count, count)
            ),
            [expected[0]]
        );
    }

    #[test]
    fn rows_have_the_codes_of_their_observed_combinations() {
        // The data of `C` fitted to `training` and applied to `values`
        let encode = |training: &Column, values: &Column| {
            let (transform, _) =
                Transform::C(Fit::Unfitted(CategoricalDefinition::new(None, None)))
                    .fit_transform(&[&FactorData::from(training.clone())])
                    .unwrap();
            transform
                .transform(&[&FactorData::from(values.clone())])
                .unwrap()
        };
        for levels in [2, 4] {
            let labels = (0..levels)
                .map(|level| format!("l{level}"))
                .collect::<Vec<_>>();
            let last = labels[levels - 1].as_str();
            // Every combination of levels is observed except (last, last)
            let (f, g): (Vec<_>, Vec<_>) = (0..levels)
                .flat_map(|f| (0..levels).map(move |g| (f, g)))
                .take(levels * levels - 1)
                .map(|(f, g)| (labels[f].as_str(), labels[g].as_str()))
                .unzip();
            let training = [Column::new("f".into(), f), Column::new("g".into(), g)];
            let input = [
                Column::new("f".into(), [Some("l0"), Some(last), None, Some("l1")]),
                Column::new("g".into(), [Some("l0"), Some(last), Some("l0"), Some("l0")]),
            ];

            let [left, right] = [0, 1].map(|index| encode(&training[index], &training[index]));
            let (interaction, _) = Transform::Interaction(Fit::Unfitted(InteractionDefinition))
                .fit_transform(&[&left, &right])
                .unwrap();
            let [left, right] = [0, 1].map(|index| encode(&training[index], &input[index]));
            let output = interaction.transform(&[&left, &right]).unwrap();

            let codes = output.codes().unwrap();
            let combinations = (levels * levels - 1) as u32;
            assert_eq!((codes.kept(), codes.count()), (combinations, combinations));
            // (l0, l0) is the first combination, (l1, l0) follows the `levels` combinations with
            // l0, and (last, last) and a null code have no combination
            assert_eq!(
                codes.codes().u32().unwrap().iter().collect::<Vec<_>>(),
                [Some(0), None, None, Some(levels as u32)],
                "{levels} levels"
            );
        }
    }

    #[test]
    fn pairs_are_empty_when_an_argument_has_no_codes() {
        let left = categorical(&[None, None], 0, 0);
        let right = categorical(&[Some(0), None], 1, 1);
        assert!(pairs(left, right).is_empty());
    }

    /// The columns and codes of the mixed interaction of `left` and `right`, fitted to them
    fn interact(left: FactorData, right: FactorData) -> (DataFrame, Option<Codes>) {
        let inputs = [left, right];
        let state = InteractionDefinition.fit(&inputs).unwrap();
        let codes = InteractionDefinition.transform(&state, &inputs).unwrap();
        let columns = (0..state.argument_columns().count()).collect();
        (
            state.products(&inputs[0], &inputs[1], &columns).unwrap(),
            codes,
        )
    }

    #[test]
    fn numeric_interactions_multiply_every_pair_of_columns() {
        let left = polars::df!("a" => [Some(1_i32), Some(2), None], "b" => [0.5, 1.5, 2.5]);
        let right = polars::df!("x" => [2.0, 3.0, 4.0], "y" => [Some(1.0), None, Some(-1.0)]);
        let (frame, codes) = interact(
            FactorData::new(left.unwrap(), None),
            FactorData::new(right.unwrap(), None),
        );

        assert!(codes.is_none());
        let expected = polars::df!(
            "a:x" => [Some(2.0), Some(6.0), None],
            "a:y" => [Some(1.0), None, None],
            "b:x" => [Some(1.0), Some(4.5), Some(10.0)],
            "b:y" => [Some(0.5), None, Some(-2.5)],
        )
        .unwrap();
        assert_eq!(frame, expected);
        assert_eq!(frame.dtypes(), expected.dtypes());
    }

    #[test]
    fn mixed_interactions_multiply_indicators_by_values() {
        let indicator = Column::new(
            "C(f)[`a`]".into(),
            [Some(true), Some(false), Some(false), None, Some(true)],
        );
        let codes = Column::new(
            "codes".into(),
            [Some(0_u32), Some(1), Some(1), None, Some(0)],
        );
        let values = Column::new(
            "x".into(),
            [Some(2.5), Some(f64::NAN), Some(-3.0), Some(1.0), None],
        );
        let (frame, codes) = interact(
            FactorData::new(
                indicator.into_frame(),
                Some(Codes {
                    codes,
                    kept: 1,
                    count: 2,
                }),
            ),
            FactorData::from(values),
        );

        assert!(codes.is_none());
        let products = frame[0].f64().unwrap().iter().collect::<Vec<_>>();
        // A true indicator gives the value, a false indicator gives zero times the value, which is
        // NaN for NaN and negative zero for a negative value, and a null in either is null
        assert_eq!(products[0], Some(2.5));
        assert!(products[1].unwrap().is_nan());
        assert_eq!(products[2].map(f64::to_bits), Some((-0.0_f64).to_bits()));
        assert_eq!(products[3..], [None, None]);
    }

    #[test]
    fn products_with_an_argument_without_columns_have_no_columns() {
        let values = FactorData::from(Column::new("x".into(), [1.0, 2.0, 3.0]));
        let codes = Codes {
            codes: Column::new("codes".into(), [Some(0_u32), None, Some(0)]),
            kept: 0,
            count: 1,
        };
        // A numeric and a categorical argument without columns
        for left in [
            FactorData::new(DataFrame::empty_with_height(3), None),
            FactorData::new(DataFrame::empty_with_height(3), Some(codes)),
        ] {
            let (frame, _) = interact(left, values.clone());
            assert_eq!(frame.width(), 0);
        }
    }

    #[test]
    fn interactions_are_binary_expanding_calls_rendered_with_colons() {
        assert_eq!(InteractionDefinition.name(), "interaction");
        assert_eq!(
            InteractionDefinition.call_name(&["C(f)", "C(g)"]),
            "C(f):C(g)"
        );
        assert!(InteractionDefinition.expands());
        assert_eq!(
            InteractionDefinition.argument_count(),
            ArgumentCount::Exactly(2)
        );
    }

    #[test]
    fn rows_with_a_null_in_either_argument_are_not_observed() {
        // The values under the nulls are 0
        let left = categorical(&[Some(1), None, Some(0)], 2, 2);
        let right = categorical(&[Some(1), Some(0), None], 2, 2);
        assert_eq!(pairs(left, right), [(1, 1)]);
    }

    #[test]
    fn rows_with_a_null_in_either_argument_have_a_null_code() {
        let left = categorical(&[Some(0), None, Some(0)], 0, 1);
        let right = categorical(&[Some(0), Some(0), None], 0, 1);
        let codes = interact(left, right).1.unwrap();
        let codes = codes.codes().u32().unwrap().iter().collect::<Vec<_>>();
        assert_eq!(codes, [Some(0), None, None]);
    }

    #[test]
    fn categorical_arguments_without_columns_have_joint_codes() {
        let without_columns = categorical(&[Some(0)], 0, 1);
        let (_, codes) = interact(without_columns, categorical(&[Some(0)], 1, 1));
        assert!(codes.is_some());
    }
}
