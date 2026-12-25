use super::input::{PreparedInput, argument_column_name, output_column_name};
use super::{ArgumentCount, StateValue, TransformDefinition, TransformError};
use crate::TransformState;
use crate::fit::Definition;

use crate::transform::codes::{CODE_COLUMN, map_codes, tuple_codes};
use crate::transform::state::ExportState;
use polars::prelude::{DataFrame, Field, PlSmallStr};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IntegerEncodingDefinition;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntegerEncodingState {
    fields: Vec<Field>,
    /// The levels, one column per input, and their codes in `CODE_COLUMN`
    mapping: DataFrame,
}

impl TransformDefinition for IntegerEncodingDefinition {
    fn expands(&self) -> bool {
        false
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::AtLeast(1)
    }

    fn deduplicate_inputs(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "F"
    }

    /// The names of the distinct arguments, joined by `:`
    fn call_name(&self, arguments: &[&str]) -> PlSmallStr {
        // Repeated arguments are encoded once, as the inputs are deduplicated
        let mut distinct = Vec::with_capacity(arguments.len());
        for &argument in arguments {
            if !distinct.contains(&argument) {
                distinct.push(argument);
            }
        }
        distinct.join(":").into()
    }
}

impl Definition<IntegerEncodingState> for IntegerEncodingDefinition {
    type Input = PreparedInput;
    type Output = DataFrame;

    fn fit(&self, inputs: &PreparedInput) -> Result<IntegerEncodingState, TransformError> {
        Ok(IntegerEncodingState {
            fields: inputs.fields.clone(),
            mapping: tuple_codes(&inputs.frame)?,
        })
    }

    fn transform(
        &self,
        state: &IntegerEncodingState,
        inputs: &PreparedInput,
    ) -> Result<Self::Output, TransformError> {
        let names = |fields: &[Field]| {
            let names = fields.iter().map(|field| field.name().clone());
            names.collect::<Vec<_>>()
        };
        let (expected, actual) = (names(&state.fields), names(&inputs.fields));
        if actual != expected {
            return Err(TransformError::InputNamesMismatch { expected, actual });
        }
        let codes = map_codes(&inputs.frame, &state.mapping)?;
        Ok(codes.with_name(output_column_name(0)).into_frame())
    }
}

impl IntegerEncodingState {
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    pub fn codes(&self) -> DataFrame {
        self.mapping
            .column(CODE_COLUMN)
            .expect("fitted mapping contains its code column")
            .clone()
            .with_name("code".into())
            .into_frame()
    }

    pub fn levels(&self) -> DataFrame {
        let mut levels = self
            .mapping
            .select((0..self.fields.len()).map(argument_column_name))
            .expect("fitted mapping contains each input column");

        let names = self
            .fields
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>();

        levels
            .set_column_names(&names)
            .expect("fitted fields match the level columns");

        levels
    }
}

impl ExportState for IntegerEncodingState {
    fn export_state(&self) -> TransformState {
        TransformState::new([
            ("codes".into(), StateValue::DataFrame(self.codes())),
            ("levels".into(), StateValue::DataFrame(self.levels())),
        ])
    }
}

#[cfg(test)]
mod tests {
    use crate::{ColumnSelection, FittedFixedEffect, FittedFormulas, Role};
    use polars::prelude::{
        CategoricalPhysical, Categories, Column, DataFrame, DataType, FrozenCategories, df,
    };

    fn fit(source: &str, data: &DataFrame) -> FittedFormulas {
        let models = crate::parse(&format!("0 ~ 0 | {source}")).unwrap();
        models.fit(data, ColumnSelection::All).unwrap()
    }

    fn effect(models: &FittedFormulas) -> FittedFixedEffect {
        let model = models.iter().next().unwrap();
        model.terms(Role::FixedEffect)[0].as_fixed_effect().unwrap()
    }

    fn codes(models: &FittedFormulas) -> Vec<Option<u32>> {
        effect(models).codes().u32().unwrap().iter().collect()
    }

    /// String, categorical and enum dtypes
    fn dtypes(labels: [&str; 2]) -> [DataType; 3] {
        let categories = Categories::random("tests".into(), CategoricalPhysical::U32);
        let enumeration = FrozenCategories::new(labels).unwrap();
        [
            DataType::String,
            DataType::from_categories(categories),
            DataType::from_frozen_categories(enumeration),
        ]
    }

    #[test]
    fn groups_are_numbered_in_order_of_appearance() {
        for dtype in dtypes(["a", "b"]) {
            let f = Column::new(
                "f".into(),
                [Some("b"), Some("a"), None, Some("b"), Some("b")],
            );
            let mut data = f.cast(&dtype).unwrap().into_frame();
            data.with_column(Column::new("t".into(), [1, 1, 1, 2, 1]))
                .unwrap();
            for (source, expected) in [
                ("f", [Some(0), Some(1), None, Some(0), Some(0)]),
                ("f:t", [Some(0), Some(1), None, Some(2), Some(0)]),
            ] {
                assert_eq!(codes(&fit(source, &data)), expected, "{source} of {dtype}");
            }
        }
    }

    #[test]
    fn prediction_reuses_the_codes_and_unseen_groups_are_missing() {
        for dtype in dtypes(["a", "b"]) {
            let labels = Column::new("f".into(), ["b", "a"]).cast(&dtype).unwrap();
            let models = fit("f", &labels.head(Some(1)).into_frame());
            let prediction = models.transform(&labels.reverse().into_frame()).unwrap();
            assert_eq!(codes(&prediction), [None, Some(0)], "{dtype}");
        }
    }

    #[test]
    fn combinations_are_unseen_even_if_each_value_was_seen() {
        let training = df!("f" => ["a", "b"], "t" => [1, 2]).unwrap();
        let input = df!("f" => ["a", "b"], "t" => [2, 2]).unwrap();
        let prediction = fit("f:t", &training).transform(&input).unwrap();
        assert_eq!(codes(&prediction), [None, Some(1)]);
    }

    #[test]
    fn labels_added_to_a_dictionary_after_the_fit_are_unseen() {
        let [_, categorical, _] = dtypes(["a", "b"]);
        let training = Column::new("f".into(), ["a"]).cast(&categorical).unwrap();
        let models = fit("f", &training.into_frame());
        let input = Column::new("f".into(), ["new", "a"]);
        let input = input.cast(&categorical).unwrap();
        let prediction = models.transform(&input.into_frame()).unwrap();
        assert_eq!(codes(&prediction), [None, Some(0)]);
    }

    #[test]
    fn enums_may_have_many_categories() {
        let labels = (0..65_537).map(|i| i.to_string()).collect::<Vec<_>>();
        let categories = FrozenCategories::new(labels.iter().map(String::as_str)).unwrap();
        let dtype = DataType::from_frozen_categories(categories);
        let f = Column::new("f".into(), ["0", "256", "65536"]);
        let models = fit("f", &f.cast(&dtype).unwrap().into_frame());
        assert_eq!(codes(&models), [0, 1, 2].map(Some));
    }

    #[test]
    fn groups_with_a_missing_value_are_missing() {
        // The value stored under the null is a level
        let data = df!(
            "x" => [0.0, f64::NAN, 0.0, 0.0],
            "z" => [0.0_f32, 0.0, f32::NAN, 0.0],
            "t" => [Some(0), Some(0), Some(0), None],
        )
        .unwrap();
        let models = fit("x:z:t", &data);
        assert_eq!(codes(&models), [Some(0), None, None, None]);
        assert_eq!(effect(&models).encoding().levels().height(), 1);
    }

    #[test]
    fn infinite_values_are_groups() {
        let data = df!("x" => [f64::INFINITY, f64::NEG_INFINITY]).unwrap();
        assert_eq!(codes(&fit("x", &data)), [Some(0), Some(1)]);
    }

    #[test]
    fn training_data_without_values_has_no_groups() {
        let models = fit("f", &df!("f" => [None::<i64>]).unwrap());
        let prediction = models.transform(&df!("f" => [1_i64]).unwrap()).unwrap();
        assert_eq!(codes(&prediction), [None]);
    }

    #[test]
    fn empty_input_has_no_codes() {
        let data = df!("f" => ["a"], "t" => [1]).unwrap();
        let prediction = fit("f:t", &data).transform(&data.head(Some(0))).unwrap();
        assert!(codes(&prediction).is_empty());
    }

    #[test]
    fn columns_may_have_internal_names() {
        let data = df!("__code" => ["a", "b"], "__arg_0" => [1, 1]).unwrap();
        let models = fit("`__code`:`__arg_0`", &data);
        assert_eq!(codes(&models), [Some(0), Some(1)]);
    }

    #[test]
    fn encodings_expose_the_levels_of_each_code() {
        for dtype in dtypes(["a", "b"]) {
            let f = Column::new("f".into(), [Some("b"), Some("a"), None]);
            let mut data = f.cast(&dtype).unwrap().into_frame();
            data.with_column(Column::new("t".into(), [1, 1, 1]))
                .unwrap();
            for columns in [&["f"][..], &["f", "t"]] {
                let effect = effect(&fit(&columns.join(":"), &data));
                let levels = data.select(columns.iter().copied()).unwrap().head(Some(2));
                assert_eq!(effect.encoding().levels(), levels, "{dtype}");
                let codes = df!("code" => [0_u32, 1]).unwrap();
                assert_eq!(effect.encoding().codes(), codes, "{dtype}");
            }
        }
    }
}
