use super::codes::Codes;
use super::input::argument_column_name;
use super::{ArgumentCount, FactorData, TransformDefinition, TransformError};
use crate::fit::Definition;
use polars::prelude::{Column, DataFrame, DataType, NamedFrom, PlSmallStr, PolarsResult, Series};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct InteractionDefinition;

#[derive(Debug)]
pub(crate) struct InteractionState {
    /// The number of codes of the left and of the right argument
    counts: [u32; 2],
    /// The observed joint codes `left * counts[1] + right`. Combinations in which both codes are
    /// kept come first, then those in which either code is omitted
    observed: Vec<u64>,
    /// The number of observed combinations whose codes are both kept
    kept: u32,
}

impl InteractionState {
    pub(crate) fn argument_columns(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let right_count = u64::from(self.counts[1]);
        self.observed[..self.kept as usize]
            .iter()
            .map(move |&joint| {
                (
                    (joint / right_count) as usize,
                    (joint % right_count) as usize,
                )
            })
    }
}

/// The codes of the two arguments of an interaction
fn argument_codes(inputs: &[FactorData]) -> Result<[&Codes; 2], TransformError> {
    let [left, right] = inputs else {
        return Err(TransformError::InputCountMismatch {
            expected: ArgumentCount::Exactly(2),
            actual: inputs.len(),
        });
    };
    Ok([left, right].map(|argument| {
        argument
            .codes()
            .expect("the arguments of an interaction are categorical")
    }))
}

/// Each row's joint code `left * right.count() + right`, null where either code is null
fn joint_codes(left: &Codes, right: &Codes) -> PolarsResult<Column> {
    let left = left.codes().cast(&DataType::UInt64)?;
    let right_codes = right.codes().cast(&DataType::UInt64)?;
    (&left * u64::from(right.count())) + right_codes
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

impl Definition<InteractionState> for InteractionDefinition {
    type Input = [FactorData];
    type Output = (DataFrame, Codes);
    type Error = TransformError;

    /// Records the combinations of codes in the rows where neither argument's code is null
    fn fit(&self, inputs: &[FactorData]) -> Result<InteractionState, TransformError> {
        let [left, right] = argument_codes(inputs)?;
        let mut observed = joint_codes(left, right)?
            .drop_nulls()
            .unique()?
            .u64()?
            .into_no_null_iter()
            .collect::<Vec<_>>();
        observed.sort_unstable();

        let right_count = u64::from(right.count());
        let is_kept = |joint: &u64| {
            joint / right_count < u64::from(left.kept())
                && joint % right_count < u64::from(right.kept())
        };
        let (mut kept, omitted): (Vec<_>, Vec<_>) = observed.into_iter().partition(is_kept);
        let kept_count = kept.len() as u32;
        kept.extend(omitted);

        Ok(InteractionState {
            counts: [left.count(), right.count()],
            observed: kept,
            kept: kept_count,
        })
    }

    fn validate(
        &self,
        state: &InteractionState,
        inputs: &[FactorData],
    ) -> Result<(), TransformError> {
        let [left, right] = argument_codes(inputs)?;
        assert_eq!(
            [left.count(), right.count()],
            state.counts,
            "an interaction's arguments have the numbers of codes they had when fitting",
        );
        Ok(())
    }

    fn transform(
        &self,
        state: &InteractionState,
        inputs: &[FactorData],
    ) -> Result<Self::Output, TransformError> {
        let [left, right] = argument_codes(inputs)?;
        let joint = joint_codes(left, right)?.with_name(argument_column_name(0));
        let observed = Series::new(PlSmallStr::EMPTY, state.observed.as_slice());
        let positions = (0..state.observed.len()).collect::<Vec<_>>();
        let (kept, omitted) = positions.split_at(state.kept as usize);
        // Each observed combination is a level of the joint code, with a column of its own
        let codes = Codes::new(&joint, &observed, kept.chunks(1), omitted.chunks(1))?;

        let [left_columns, right_columns] =
            [&inputs[0], &inputs[1]].map(|argument| argument.frame().columns());
        let names = state.argument_columns().map(|(left, right)| {
            format!(
                "{}:{}",
                left_columns[left].name(),
                right_columns[right].name()
            )
            .into()
        });
        Ok((codes.indicators(names)?, codes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::Fit;
    use crate::transform::{CategoricalDefinition, Transform};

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
    fn pairs_decode_full_width_unsigned_codes() {
        let count = u32::MAX;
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
            Transform::C(Fit::Unfitted(CategoricalDefinition::new(None, None)))
                .fit(&[&FactorData::from(training.clone())])
                .unwrap()
                .transform(&[&FactorData::from(values.clone())])
                .unwrap()
        };
        // `Codes::new` compares each row with each observed combination when there are at most
        // eight, and looks the combinations up with a join when there are more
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
            let interaction = Transform::Interaction(Fit::Unfitted(InteractionDefinition))
                .fit(&[&left, &right])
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
}
