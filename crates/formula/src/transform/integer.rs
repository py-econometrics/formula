use super::input::{PreparedInput, argument_column_name, output_column_name};
use super::{ArgumentCount, StateValue, TransformDefinition, TransformError};
use crate::TransformState;
use crate::fit::Definition;

use crate::transform::codes::{CODE_COLUMN, map_codes, tuple_codes};
use crate::transform::state::ExportState;
use polars::prelude::{
    DataFrame, DataType, Field, IntoColumn, IntoLazy, IntoSeries, NULL, PlSmallStr, Series, col,
    lit, when,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IntegerEncodingDefinition;

#[derive(Clone, Debug)]
pub struct IntegerEncodingState {
    fields: Vec<Field>,
    encoding: IntegerEncoding,
}

#[derive(Clone, Debug)]
enum IntegerEncoding {
    Mapping(DataFrame),
    Native(Series),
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
    type Error = TransformError;

    fn validate(
        &self,
        state: &IntegerEncodingState,
        inputs: &PreparedInput,
    ) -> Result<(), TransformError> {
        if inputs.fields.len() != state.fields.len() {
            return Err(TransformError::InputCountMismatch {
                expected: ArgumentCount::Exactly(state.fields.len()),
                actual: inputs.fields.len(),
            });
        }

        if !inputs
            .fields
            .iter()
            .map(|input| input.name())
            .eq(state.fields.iter().map(Field::name))
        {
            return Err(TransformError::InputNamesMismatch {
                expected: state
                    .fields
                    .iter()
                    .map(|field| field.name().clone())
                    .collect(),
                actual: inputs
                    .fields
                    .iter()
                    .map(|input| input.name().clone())
                    .collect(),
            });
        }

        for (input, expected) in inputs.fields.iter().zip(&state.fields) {
            if input.dtype() != expected.dtype() {
                return Err(TransformError::InputTypeMismatch {
                    name: input.name().clone(),
                    expected: expected.dtype().to_string(),
                    actual: input.dtype().to_string(),
                });
            }
        }

        Ok(())
    }

    fn fit(&self, inputs: &PreparedInput) -> Result<IntegerEncodingState, TransformError> {
        if inputs.fields.is_empty() {
            return Err(TransformError::InputCountMismatch {
                expected: self.argument_count(),
                actual: 0,
            });
        }
        // Use native codes for a single column in Polars' Enum dtype
        if let [input] = inputs.frame.columns()
            && matches!(input.dtype(), DataType::Enum(_, _))
        {
            return Ok(IntegerEncodingState {
                fields: inputs.fields.clone(),
                encoding: IntegerEncoding::Native(
                    input
                        .drop_nulls()
                        .unique_stable()?
                        .take_materialized_series(),
                ),
            });
        }

        Ok(IntegerEncodingState {
            fields: inputs.fields.clone(),
            encoding: IntegerEncoding::Mapping(tuple_codes(&inputs.frame)?),
        })
    }

    fn transform(
        &self,
        state: &IntegerEncodingState,
        inputs: &PreparedInput,
    ) -> Result<Self::Output, TransformError> {
        let output_name = output_column_name(0);
        let frame = match &state.encoding {
            IntegerEncoding::Native(levels) => {
                let argument = col(argument_column_name(0));
                // Check if levels were observed during fitting
                let observed = argument
                    .clone()
                    .is_in(lit(levels.implode()?.into_series()), false);
                inputs
                    .frame
                    .clone()
                    .lazy()
                    .select([when(observed)
                        .then(argument.to_physical().cast(DataType::UInt32))
                        .otherwise(lit(NULL))
                        .alias(output_name)])
                    .collect()?
            }
            IntegerEncoding::Mapping(mapping) => map_codes(&inputs.frame, mapping)?
                .with_name(output_name)
                .into_frame(),
        };

        Ok(frame)
    }
}

impl IntegerEncodingState {
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    pub fn codes(&self) -> DataFrame {
        let codes = match &self.encoding {
            IntegerEncoding::Mapping(mapping) => mapping
                .column(CODE_COLUMN)
                .expect("fitted mapping contains its code column")
                .clone(),

            IntegerEncoding::Native(levels) => levels
                .to_physical_repr()
                .cast(&DataType::UInt32)
                .expect("enum codes can be widened to UInt32")
                .into_column(),
        };

        codes.with_name("code".into()).into_frame()
    }

    pub fn levels(&self) -> DataFrame {
        let mut levels = match &self.encoding {
            IntegerEncoding::Mapping(mapping) => mapping
                .select((0..self.fields.len()).map(argument_column_name))
                .expect("fitted mapping contains each input column"),

            IntegerEncoding::Native(levels) => levels.clone().into_frame(),
        };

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
    use super::super::input::argument_column_name;
    use super::*;
    use crate::fit::{Fit, Fitted};
    use crate::transform::codes::CODE_COLUMN;
    use crate::transform::{FactorData, Transform};
    use polars::error::PolarsError;
    use polars::prelude::{CategoricalPhysical, Categories, Column, FrozenCategories};

    fn prepare(inputs: &[Column]) -> PreparedInput {
        PreparedInput::new(inputs, true).unwrap()
    }

    fn exported_frame<'a>(state: &'a TransformState, name: &str) -> &'a DataFrame {
        match state.get(name) {
            Some(StateValue::DataFrame(frame)) => frame,
            _ => panic!("expected a DataFrame for {name}"),
        }
    }

    #[test]
    fn exported_mapping_preserves_codes_and_original_level_schema() -> Result<(), TransformError> {
        let inputs = prepare(&[
            Column::new(
                "firm".into(),
                [Some("a"), Some("b"), Some("a"), Some("a"), None],
            ),
            Column::new("year".into(), [2020_i32, 2020, 2021, 2020, 2022]),
        ]);
        let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &inputs)?;
        let state = fitted.state.export_state();
        assert_eq!(state.iter().count(), 2);

        let codes = exported_frame(&state, "codes");
        let expected_codes = polars::df!("code" => [0_u32, 1, 2])?;
        assert_eq!(codes.schema(), expected_codes.schema());
        assert!(codes.equals_missing(&expected_codes));

        let levels = exported_frame(&state, "levels");
        let expected_levels = polars::df!(
            "firm" => ["a", "b", "a"],
            "year" => [2020_i32, 2020, 2021],
        )?;
        assert_eq!(levels.schema(), expected_levels.schema());
        assert!(levels.equals_missing(&expected_levels));
        assert_integer_output(
            &fitted.transform(&inputs)?,
            &[Some(0), Some(1), Some(2), Some(0), None],
        );
        Ok(())
    }

    #[test]
    fn exported_native_levels_keep_nonconsecutive_physical_codes() -> Result<(), TransformError> {
        let dtype = enum_dtype();
        let inputs =
            prepare(&[
                Column::new("group".into(), [Some("d"), None, Some("b"), Some("d")])
                    .cast(&dtype)?,
            ]);
        let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &inputs)?;
        let state = fitted.state.export_state();

        let codes = exported_frame(&state, "codes");
        let expected_codes = polars::df!("code" => [3_u32, 1])?;
        assert_eq!(codes.schema(), expected_codes.schema());
        assert!(codes.equals_missing(&expected_codes));

        let levels = exported_frame(&state, "levels");
        let expected_levels = Column::new("group".into(), ["d", "b"])
            .cast(&dtype)?
            .into_frame();
        assert_eq!(levels.schema(), expected_levels.schema());
        assert!(levels.equals_missing(&expected_levels));
        assert_integer_output(
            &fitted.transform(&inputs)?,
            &[Some(3), None, Some(1), Some(3)],
        );
        Ok(())
    }

    #[test]
    fn exported_empty_dictionaries_retain_codes_and_level_schemas() -> Result<(), TransformError> {
        let mut cases = vec![
            vec![
                Column::new("firm".into(), Vec::<&str>::new()),
                Column::new("year".into(), Vec::<i32>::new()),
            ],
            vec![
                Column::new("firm".into(), [None::<&str>]),
                Column::new("year".into(), [None::<i32>]),
            ],
        ];
        for dtype in native_dtypes() {
            cases.push(vec![
                Column::new("group".into(), Vec::<&str>::new()).cast(&dtype)?,
            ]);
            cases.push(vec![
                Column::new("group".into(), [None::<&str>]).cast(&dtype)?,
            ]);
        }

        let expected_codes = Column::new("code".into(), Vec::<u32>::new()).into_frame();
        for columns in cases {
            let expected_levels = DataFrame::new(
                0,
                columns.iter().map(|column| column.head(Some(0))).collect(),
            )?;
            let inputs = prepare(&columns);
            let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &inputs)?;
            let state = fitted.state.export_state();
            let codes = exported_frame(&state, "codes");
            let levels = exported_frame(&state, "levels");
            assert_eq!(codes.schema(), expected_codes.schema());
            assert!(codes.equals_missing(&expected_codes));
            assert_eq!(levels.schema(), expected_levels.schema());
            assert!(levels.equals_missing(&expected_levels));
        }
        Ok(())
    }

    #[test]
    fn prepared_inputs_are_shared_by_fitting_validation_and_transformation()
    -> Result<(), TransformError> {
        let x = Column::new("x".into(), [1.0, f64::NAN, 2.0]);
        let y = Column::new("y".into(), [10_i32, 20, 30]);
        let repeated = [x.clone(), x.clone(), y.clone()].map(FactorData::from);
        let unique = [x, y].map(FactorData::from);
        let (fitted, _) = crate::transform::Transform::F(Fit::Unfitted(IntegerEncodingDefinition))
            .fit_transform(&repeated.each_ref())?;

        let repeated_output = fitted.transform(&repeated.each_ref()).unwrap();
        let unique_output = fitted.transform(&unique.each_ref()).unwrap();
        assert_integer_output(&repeated_output.frame(), &[Some(0), None, Some(1)]);
        assert!(
            repeated_output
                .frame()
                .equals_missing(&unique_output.frame())
        );

        let changed = [
            unique[0].clone(),
            FactorData::from(Column::new("y".into(), [10_i64, 20, 30])),
        ];
        assert!(matches!(
            fitted.transform(&changed.each_ref()),
            Err(crate::FitError::Transform(TransformError::InputTypeMismatch { name, .. }))
                if name.as_str() == "y"
        ));
        Ok(())
    }

    #[test]
    fn categorical_codes_follow_the_order_of_appearance() -> Result<(), TransformError> {
        let dtype = categorical_dtype();
        let inputs =
            prepare(&[
                Column::new("group".into(), [Some("d"), None, Some("b"), Some("d")])
                    .cast(&dtype)?,
            ]);
        let (fitted, output) = Fitted::fit_transform(IntegerEncodingDefinition, &inputs)?;

        assert_integer_output(&output, &[Some(0), None, Some(1), Some(0)]);
        let expected_codes = polars::df!("code" => [0_u32, 1])?;
        assert!(fitted.state.codes().equals(&expected_codes));
        let expected_levels = Column::new("group".into(), ["d", "b"])
            .cast(&dtype)?
            .into_frame();
        assert!(fitted.state.levels().equals(&expected_levels));
        Ok(())
    }

    #[test]
    fn deduplicated_native_inputs_keep_physical_codes() -> Result<(), TransformError> {
        let dtype = enum_dtype();
        let x = Column::new("x".into(), ["d", "b", "d"]).cast(&dtype)?;
        let inputs = [x.clone(), x.clone()].map(FactorData::from);
        let (fitted, _) = crate::transform::Transform::F(Fit::Unfitted(IntegerEncodingDefinition))
            .fit_transform(&inputs.each_ref())?;
        let output = fitted.transform(&inputs.each_ref()).unwrap();
        assert_integer_output(&output.frame(), &[Some(3), Some(1), Some(3)]);
        assert!(
            output
                .frame()
                .equals_missing(&fitted.transform(&[&FactorData::from(x)]).unwrap().frame())
        );
        Ok(())
    }

    /// A categorical dtype whose dictionary holds `a`, `b`, `c` and `d`
    fn categorical_dtype() -> DataType {
        let categorical = DataType::from_categories(Categories::random(
            "formula-tests".into(),
            CategoricalPhysical::U32,
        ));
        for label in ["a", "b", "c", "d"] {
            categorical
                .cat_mapping()
                .unwrap()
                .insert_cat(label)
                .unwrap();
        }
        categorical
    }

    fn enum_dtype() -> DataType {
        DataType::from_frozen_categories(FrozenCategories::new(["a", "b", "c", "d"]).unwrap())
    }

    fn native_dtypes() -> [DataType; 2] {
        [categorical_dtype(), enum_dtype()]
    }

    fn assert_integer_output(actual: &DataFrame, expected: &[Option<u32>]) {
        assert_eq!(actual.shape(), (expected.len(), 1));
        let column = &actual.columns()[0];
        assert_eq!(column.dtype(), &DataType::UInt32);
        let values = column
            .u32()
            .expect("UInt32 output column")
            .iter()
            .collect::<Vec<_>>();
        assert_eq!(values, expected);
    }

    #[test]
    fn integer_encoding_requires_fit() {
        let transform = Transform::F(Fit::Unfitted(IntegerEncodingDefinition));
        let input = [Column::new("f1".into(), ["a", "b"])].map(FactorData::from);
        assert!(matches!(
            transform.transform(&input.each_ref()),
            Err(crate::FitError::NotFitted)
        ));
    }

    #[test]
    fn integer_definition_produces_independent_fits() -> Result<(), TransformError> {
        let definition = IntegerEncodingDefinition;
        let first_input = prepare(&[Column::new("group".into(), ["a", "b"])]);
        let second_input = prepare(&[Column::new("group".into(), ["b", "a"])]);
        let first = definition.fit(&first_input)?;
        let second = definition.fit(&second_input)?;

        assert_integer_output(
            &definition.transform(&first, &first_input)?,
            &[Some(0), Some(1)],
        );
        assert_integer_output(
            &definition.transform(&second, &first_input)?,
            &[Some(1), Some(0)],
        );
        assert_integer_output(
            &definition.transform(&first, &first_input)?,
            &[Some(0), Some(1)],
        );

        Ok(())
    }

    #[test]
    fn integer_encoding_supports_multiple_inputs() -> Result<(), TransformError> {
        let input = [
            Column::new("f1".into(), ["a", "a", "a", "b", "a"]),
            Column::new("f2".into(), [1_i32, 1, 2, 1, 1]),
            Column::new("f3".into(), [true, false, true, true, true]),
        ];
        let cases = [
            (1, [Some(0), Some(0), Some(0), Some(1), Some(0)]),
            (2, [Some(0), Some(0), Some(1), Some(2), Some(0)]),
            (3, [Some(0), Some(1), Some(2), Some(3), Some(0)]),
        ];

        for (count, expected) in cases {
            let definition = IntegerEncodingDefinition;
            assert!(!definition.expands());
            assert_eq!(definition.argument_count(), ArgumentCount::AtLeast(1));
            let transform = definition.fit(&prepare(&input[..count]))?;
            assert_integer_output(
                &definition.transform(&transform, &prepare(&input[..count]))?,
                &expected,
            );
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_reuses_tuple_codes_and_preserves_row_order() -> Result<(), TransformError> {
        let training = prepare(&[
            Column::new("f1".into(), ["b", "a", "b", "c", "a"]),
            Column::new("f2".into(), [1_i32, 1, 2, 1, 1]),
        ]);
        let input = prepare(&[
            Column::new("f1".into(), ["c", "b", "a", "b", "a"]),
            Column::new("f2".into(), [1_i32, 2, 1, 1, 2]),
        ]);
        let definition = IntegerEncodingDefinition;
        let transform = definition.fit(&training)?;
        let fitted_fields = transform.fields.clone();
        let IntegerEncoding::Mapping(mapping) = &transform.encoding else {
            panic!("expected combination mapping");
        };
        let fitted_mapping = mapping.clone();

        for _ in 0..2 {
            let output = definition.transform(&transform, &input)?;
            // Codes are returned in order input data
            assert_integer_output(&output, &[Some(3), Some(2), Some(1), Some(0), None]);
            assert_eq!(transform.fields, fitted_fields);
            assert!(mapping.equals_missing(&fitted_mapping));
        }
        Ok(())
    }

    #[test]
    fn native_encoding_preserves_codes_and_masks_unobserved_levels() -> Result<(), TransformError> {
        let dtype = enum_dtype();
        let training = prepare(&[
            Column::new("x".into(), [Some("d"), None, Some("b"), Some("d")]).cast(&dtype)?,
        ]);
        let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &training)?;
        let IntegerEncoding::Native(levels) = &fitted.state.encoding else {
            panic!("expected native encoding");
        };
        assert_eq!(levels.len(), 2);
        assert_eq!(levels.null_count(), 0);

        let input = prepare(&[Column::new(
            "x".into(),
            [Some("b"), Some("a"), None, Some("d"), Some("c"), Some("b")],
        )
        .cast(&dtype)?]);
        let output = fitted.transform(&input)?;
        assert_integer_output(&output, &[Some(1), None, None, Some(3), None, Some(1)]);
        Ok(())
    }

    #[test]
    fn native_encoding_handles_empty_and_all_null_inputs() -> Result<(), TransformError> {
        for dtype in native_dtypes() {
            for values in [vec![], vec![None::<&str>, None]] {
                let training = prepare(&[Column::new("x".into(), values).cast(&dtype)?]);
                let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &training)?;
                let input = prepare(&[Column::new("x".into(), [Some("a"), None]).cast(&dtype)?]);
                assert_integer_output(&fitted.transform(&input)?, &[None, None]);
            }

            let training = [Column::new("x".into(), ["a"]).cast(&dtype)?];
            let prepared_training = prepare(&training);
            let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &prepared_training)?;
            let empty = prepare(&[training[0].slice(0, 0)]);
            assert_integer_output(&fitted.transform(&empty)?, &[]);
        }
        Ok(())
    }

    #[test]
    fn categorical_encoding_does_not_learn_levels_from_dictionary_growth()
    -> Result<(), TransformError> {
        let dtype = categorical_dtype();
        let training = prepare(&[Column::new("x".into(), ["b"]).cast(&dtype)?]);
        let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &training)?;
        let input = prepare(&[Column::new("x".into(), ["new", "b", "a"]).cast(&dtype)?]);

        for _ in 0..2 {
            assert_integer_output(&fitted.transform(&input)?, &[None, Some(0), None]);
        }
        Ok(())
    }

    #[test]
    fn native_encoding_rejects_incompatible_dictionaries() -> Result<(), TransformError> {
        for (dtype, incompatible) in native_dtypes().into_iter().zip([
            DataType::from_categories(Categories::random(
                "formula-tests".into(),
                CategoricalPhysical::U32,
            )),
            DataType::from_frozen_categories(FrozenCategories::new(["b", "a", "c", "d"])?),
        ]) {
            let training = prepare(&[Column::new("x".into(), ["a", "b"]).cast(&dtype)?]);
            let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &training)?;
            let input = prepare(&[Column::new("x".into(), ["a", "b"]).cast(&incompatible)?]);
            assert!(matches!(
                fitted.transform(&input),
                Err(TransformError::InputTypeMismatch { .. })
            ));
        }
        Ok(())
    }

    #[test]
    fn enum_encoding_widens_physical_codes_to_uint32() -> Result<(), TransformError> {
        for count in [256, 65_536] {
            let labels = (0..count).map(|i| format!("level{i}")).collect::<Vec<_>>();
            let dtype = DataType::from_frozen_categories(FrozenCategories::new(
                labels.iter().map(String::as_str),
            )?);
            let training =
                prepare(&[Column::new("x".into(), [labels[count - 1].as_str()]).cast(&dtype)?]);
            let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &training)?;
            assert_integer_output(&fitted.transform(&training)?, &[Some((count - 1) as u32)]);
        }
        Ok(())
    }

    #[test]
    fn native_columns_in_combinations_use_observed_tuple_codes() -> Result<(), TransformError> {
        for dtype in native_dtypes() {
            let training = prepare(&[
                Column::new("x".into(), ["d", "b", "d"]).cast(&dtype)?,
                Column::new("n".into(), [1_i32, 1, 2]),
            ]);
            let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &training)?;
            let input = prepare(&[
                Column::new(
                    "x".into(),
                    [Some("d"), Some("b"), Some("a"), None, Some("b")],
                )
                .cast(&dtype)?,
                Column::new("n".into(), [2_i32, 2, 1, 1, 1]),
            ]);
            assert_integer_output(
                &fitted.transform(&input)?,
                &[Some(2), None, None, None, Some(1)],
            );
        }
        Ok(())
    }

    #[test]
    fn combinations_support_two_native_columns() -> Result<(), TransformError> {
        for left_dtype in native_dtypes() {
            for right_dtype in native_dtypes() {
                let training = prepare(&[
                    Column::new("x".into(), ["d", "b", "d"]).cast(&left_dtype)?,
                    Column::new("z".into(), ["a", "a", "c"]).cast(&right_dtype)?,
                ]);
                let (fitted, _) = Fitted::fit_transform(IntegerEncodingDefinition, &training)?;
                let input = prepare(&[
                    Column::new("x".into(), ["d", "b", "a", "b"]).cast(&left_dtype)?,
                    Column::new("z".into(), ["c", "c", "a", "a"]).cast(&right_dtype)?,
                ]);
                assert_integer_output(&fitted.transform(&input)?, &[Some(2), None, None, Some(1)]);
            }
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_preserves_nulls_and_marks_unseen_tuples_null() -> Result<(), TransformError>
    {
        let training = prepare(&[
            Column::new(
                "f1".into(),
                [Some("a"), None, Some("b"), Some("a"), Some("b")],
            ),
            Column::new("f2".into(), [Some(1_i32), Some(1), None, None, Some(2)]),
        ]);
        let input = prepare(&[
            Column::new(
                "f1".into(),
                [Some("a"), Some("b"), Some("c"), None, Some("a"), Some("b")],
            ),
            Column::new(
                "f2".into(),
                [Some(1_i32), Some(2), Some(1), Some(1), None, None],
            ),
        ]);
        let definition = IntegerEncodingDefinition;
        let transform = definition.fit(&training)?;
        assert_integer_output(
            &definition.transform(&transform, &input)?,
            &[Some(0), Some(1), None, None, None, None],
        );
        Ok(())
    }

    #[test]
    fn integer_encoding_excludes_nan_but_not_infinite_keys() -> Result<(), TransformError> {
        let input = Column::new(
            "group".into(),
            [
                Some(2.0_f64),
                Some(f64::NAN),
                Some(f64::INFINITY),
                Some(1.0),
                Some(f64::NEG_INFINITY),
                Some(2.0),
                None,
            ],
        );
        for dtype in [DataType::Float32, DataType::Float64] {
            let inputs = prepare(&[input.cast(&dtype)?]);
            let definition = IntegerEncodingDefinition;
            let state = definition.fit(&inputs)?;
            assert_integer_output(
                &definition.transform(&state, &inputs)?,
                &[Some(0), None, Some(1), Some(2), Some(3), Some(0), None],
            );
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_excludes_tuples_with_nan() -> Result<(), TransformError> {
        for dtype in [DataType::Float32, DataType::Float64] {
            let inputs = prepare(&[
                Column::new(
                    "first".into(),
                    [
                        2.0,
                        f64::NAN,
                        2.0,
                        f64::INFINITY,
                        1.0,
                        f64::NEG_INFINITY,
                        2.0,
                        2.0,
                        2.0,
                        2.0,
                    ],
                )
                .cast(&dtype)?,
                Column::new(
                    "second".into(),
                    [
                        3.0,
                        3.0,
                        f64::NAN,
                        3.0,
                        4.0,
                        3.0,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        3.0,
                        4.0,
                    ],
                )
                .cast(&dtype)?,
            ]);
            let definition = IntegerEncodingDefinition;
            let state = definition.fit(&inputs)?;
            assert_integer_output(
                &definition.transform(&state, &inputs)?,
                &[
                    Some(0),
                    None,
                    None,
                    Some(1),
                    Some(2),
                    Some(3),
                    Some(4),
                    Some(5),
                    Some(0),
                    Some(6),
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_handles_training_data_without_values() -> Result<(), TransformError> {
        for dtype in [DataType::Float32, DataType::Float64] {
            let training = prepare(&[Column::new("group".into(), [f64::NAN]).cast(&dtype)?]);
            let inputs = prepare(&[Column::new(
                "group".into(),
                [
                    Some(1.0),
                    Some(f64::NAN),
                    Some(f64::INFINITY),
                    Some(f64::NEG_INFINITY),
                    None,
                ],
            )
            .cast(&dtype)?]);
            let definition = IntegerEncodingDefinition;
            let state = definition.fit(&training)?;
            assert_integer_output(
                &definition.transform(&state, &inputs)?,
                &[None, None, None, None, None],
            );
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_rejects_changed_names_or_order() -> Result<(), TransformError> {
        let training = [
            Column::new("f1".into(), ["a", "b"]),
            Column::new("f2".into(), [1_i32, 2]),
        ];
        let prepared_training = prepare(&training);
        let definition = IntegerEncodingDefinition;
        let transform = definition.fit(&prepared_training)?;
        let cases = [
            (
                vec![Column::new("other".into(), ["a", "b"]), training[1].clone()],
                "expected input names [\"f1\", \"f2\"], received [\"other\", \"f2\"]",
            ),
            (
                vec![training[1].clone(), training[0].clone()],
                "expected input names [\"f1\", \"f2\"], received [\"f2\", \"f1\"]",
            ),
        ];

        for (input, expected) in cases {
            let prepared_input = prepare(&input);
            let Err(error @ TransformError::InputNamesMismatch { .. }) =
                definition.validate(&transform, &prepared_input)
            else {
                panic!("expected InputNamesMismatch for {input:?}");
            };
            assert_eq!(error.to_string(), expected);
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_rejects_changed_input_count() -> Result<(), TransformError> {
        let training = [
            Column::new("f1".into(), ["a", "b"]),
            Column::new("f2".into(), [1_i32, 2]),
        ];
        let prepared_training = prepare(&training);
        let definition = IntegerEncodingDefinition;
        let transform = definition.fit(&prepared_training)?;
        let cases = [
            vec![training[0].clone()],
            vec![],
            vec![
                training[0].clone(),
                training[1].clone(),
                Column::new("f3".into(), [true, false]),
            ],
        ];

        for input in cases {
            let prepared_input = prepare(&input);
            let Err(error @ TransformError::InputCountMismatch { .. }) =
                definition.validate(&transform, &prepared_input)
            else {
                panic!("expected InputCountMismatch for {input:?}");
            };
            assert_eq!(
                error.to_string(),
                format!(
                    "number of input columns: expected {}, received {}",
                    ArgumentCount::Exactly(2),
                    input.len()
                ),
            );
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_rejects_changed_input_dtypes() -> Result<(), TransformError> {
        let training = [
            Column::new("f1".into(), [1_i32, 2]),
            Column::new("f2".into(), ["a", "b"]),
        ];
        let prepared_training = prepare(&training);
        let definition = IntegerEncodingDefinition;
        let transform = definition.fit(&prepared_training)?;
        let cases = [
            [Column::new("f1".into(), [1_i64, 2]), training[1].clone()],
            [training[0].clone(), Column::new("f2".into(), [1_i32, 2])],
        ];

        for (index, input) in cases.into_iter().enumerate() {
            let prepared_input = prepare(&input);
            let Err(error @ TransformError::InputTypeMismatch { .. }) =
                definition.validate(&transform, &prepared_input)
            else {
                panic!("expected InputTypeMismatch for {input:?}");
            };
            assert_eq!(
                error.to_string(),
                format!(
                    "input `{}`: expected {}, received {}",
                    training[index].name(),
                    training[index].dtype(),
                    input[index].dtype(),
                ),
            );
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_accepts_repeated_arguments_and_reserved_input_names()
    -> Result<(), TransformError> {
        let column = Column::new(CODE_COLUMN.into(), ["a", "b", "a"]);
        let cases = [
            (
                [column.clone(), column.clone()],
                [Some(0), Some(1), Some(0)],
            ),
            (
                [column, Column::new(argument_column_name(0), [1_i32, 1, 2])],
                [Some(0), Some(1), Some(2)],
            ),
        ];

        for (input, expected) in cases {
            let prepared_input = prepare(&input);
            let definition = IntegerEncodingDefinition;
            let transform = definition.fit(&prepared_input)?;
            assert_integer_output(
                &definition.transform(&transform, &prepared_input)?,
                &expected,
            );
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_handles_empty_and_all_null_training_data() -> Result<(), TransformError> {
        let empty = [Column::new("f1".into(), Vec::<i32>::new())];
        let all_null = [Column::new("f1".into(), [None::<i32>, None])];
        let known_dtype = prepare(&[Column::new("f1".into(), [1_i32, 2])]);

        for training in [empty, all_null] {
            let prepared_training = prepare(&training);
            let definition = IntegerEncodingDefinition;
            let transform = definition.fit(&prepared_training)?;
            assert_integer_output(
                &definition.transform(&transform, &prepared_training)?,
                &vec![None; training[0].len()],
            );
            assert_integer_output(
                &definition.transform(&transform, &known_dtype)?,
                &[None, None],
            );
        }
        Ok(())
    }

    #[test]
    fn integer_encoding_refit_replaces_mapping_and_input_names() -> Result<(), TransformError> {
        let first = [Column::new("f1".into(), ["a", "b"])].map(FactorData::from);
        let second = [Column::new("other".into(), ["c", "a"])].map(FactorData::from);
        let input = [Column::new("other".into(), ["b", "c", "a"])].map(FactorData::from);
        let (transform, _) = Transform::F(Fit::Unfitted(IntegerEncodingDefinition))
            .fit_transform(&first.each_ref())?;
        let (transform, _) = transform.fit_transform(&second.each_ref())?;

        assert_integer_output(
            &transform.transform(&input.each_ref()).unwrap().frame(),
            &[None, Some(0), Some(1)],
        );
        let Err(crate::FitError::Transform(error @ TransformError::InputNamesMismatch { .. })) =
            transform.transform(&first.each_ref())
        else {
            panic!("expected InputNamesMismatch");
        };
        assert_eq!(
            error.to_string(),
            "expected input names [\"other\"], received [\"f1\"]",
        );
        Ok(())
    }

    #[test]
    fn integer_encoding_rejects_invalid_fit_inputs_without_replacing_state()
    -> Result<(), TransformError> {
        let training = [Column::new("f1".into(), ["a", "b"])].map(FactorData::from);
        let (transform, _) =
            crate::transform::Transform::F(Fit::Unfitted(IntegerEncodingDefinition))
                .fit_transform(&training.each_ref())?;
        let original = transform.transform(&training.each_ref()).unwrap();
        let Err(error @ TransformError::InputCountMismatch { .. }) = transform.fit_transform(&[])
        else {
            panic!("expected InputCountMismatch");
        };
        assert_eq!(
            error.to_string(),
            "number of input columns: expected at least 1, received 0"
        );

        let unequal_lengths = [
            training[0].clone(),
            FactorData::from(Column::new("f2".into(), [1_i32])),
        ];
        assert!(matches!(
            transform.fit_transform(&unequal_lengths.each_ref()),
            Err(TransformError::Polars(PolarsError::ShapeMismatch(_)))
        ));
        assert!(
            transform
                .transform(&training.each_ref())
                .unwrap()
                .frame()
                .equals_missing(&original.frame())
        );
        assert_integer_output(
            &transform.transform(&training.each_ref()).unwrap().frame(),
            &[Some(0), Some(1)],
        );
        Ok(())
    }
}
