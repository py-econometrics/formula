use super::input::PreparedInput;
use super::{ArgumentCount, ParameterValue, TransformDefinition, TransformError, call_name};
use crate::fit::Definition;
use crate::formula::ComponentKey;
use crate::transform::codes::{CODE_COLUMN, Codes, fitted_levels, level_columns};
use polars::chunked_array::cast::CastOptions;
use polars::error::PolarsResult;
use polars::prelude::{
    AnyValue, ChunkFullNull, Column, DataType, IntoColumn, PlHashMap, PlSmallStr, Scalar, Series,
    SortOptions, UInt32Chunked,
};
use polars_arrow::array::{Array, PrimitiveArray, View};
use polars_arrow::datatypes::ArrowDataType;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Levels {
    Scalar(Scalar),
    List(Vec<Scalar>),
}

impl Levels {
    fn as_slice(&self) -> &[Scalar] {
        match self {
            Self::Scalar(level) => std::slice::from_ref(level),
            Self::List(levels) => levels,
        }
    }

    fn from_parameter(name: &str, value: ParameterValue) -> Result<Self, TransformError> {
        match value {
            ParameterValue::Scalar(level) => Ok(Self::Scalar(level)),
            ParameterValue::List(levels) => Ok(Self::List(levels)),
            _ => Err(TransformError::InvalidParameter(format!(
                "{name} must be a scalar or a list"
            ))),
        }
    }
}

impl From<Levels> for ParameterValue {
    fn from(levels: Levels) -> Self {
        match levels {
            Levels::Scalar(level) => Self::Scalar(level),
            Levels::List(levels) => Self::List(levels),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LevelSelection {
    Omit(Levels),
    Keep(Levels),
    Reference(Scalar),
}

impl LevelSelection {
    fn parameter(&self) -> (&'static str, Levels) {
        match self {
            Self::Omit(levels) => (CategoricalDefinition::OMIT_PARAMETER, levels.clone()),
            Self::Keep(levels) => (CategoricalDefinition::KEEP_PARAMETER, levels.clone()),
            Self::Reference(level) => (
                CategoricalDefinition::REFERENCE_PARAMETER,
                Levels::Scalar(level.clone()),
            ),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CategoricalDefinition {
    selection: Option<LevelSelection>,
    bins: Option<Vec<(PlSmallStr, Levels)>>,
}

impl CategoricalDefinition {
    pub(crate) const OMIT_PARAMETER: &str = "omit";
    pub(crate) const KEEP_PARAMETER: &str = "keep";
    pub(crate) const BIN_PARAMETER: &str = "bin";
    pub(crate) const REFERENCE_PARAMETER: &str = "ref";

    pub(crate) fn new(
        selection: Option<LevelSelection>,
        bins: Option<Vec<(PlSmallStr, Levels)>>,
    ) -> Self {
        // `bin={}` merges nothing, so an empty dict means no `bin`
        let bins = bins.filter(|bins| !bins.is_empty());
        Self { selection, bins }
    }

    pub(crate) fn from_parameters(
        omit: Option<ParameterValue>,
        keep: Option<ParameterValue>,
        bins: Option<ParameterValue>,
        reference: Option<ParameterValue>,
    ) -> Result<Self, TransformError> {
        // `omit=[]` omits nothing, so it is normalised away; we do this here to support
        // a non-empty `keep` with an `empty` omit
        let omit =
            omit.filter(|omit| !matches!(omit, ParameterValue::List(levels) if levels.is_empty()));
        let bins = match bins {
            None => None,
            Some(ParameterValue::Map(bins)) => Some(
                bins.into_iter()
                    .map(|(name, members)| {
                        let members = Levels::from_parameter(&format!("bin '{name}'"), members)?;
                        // An empty bin would encode a column without any levels
                        if members.as_slice().is_empty() {
                            return Err(TransformError::InvalidParameter(format!(
                                "bin '{name}' must name at least one level"
                            )));
                        }
                        Ok((name, members))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            Some(_) => {
                return Err(TransformError::InvalidParameter(
                    "`bin` must be a dict".into(),
                ));
            }
        };
        let selection = match (omit, keep, reference) {
            (None, None, None) => None,
            (Some(omit), None, None) => Some(LevelSelection::Omit(Levels::from_parameter(
                "`omit`", omit,
            )?)),
            (None, Some(keep), None) => {
                let keep = Levels::from_parameter("`keep`", keep)?;
                // Keeping no levels would leave a term without columns
                if keep.as_slice().is_empty() {
                    return Err(TransformError::InvalidParameter(
                        "`keep` must name at least one level".into(),
                    ));
                }
                Some(LevelSelection::Keep(keep))
            }
            (None, None, Some(ParameterValue::Scalar(level))) => {
                Some(LevelSelection::Reference(level))
            }
            (None, None, Some(_)) => {
                return Err(TransformError::InvalidParameter(
                    "`ref` must be a scalar".into(),
                ));
            }
            _ => {
                return Err(TransformError::InvalidParameter(
                    "`omit`, `keep` and `ref` are mutually exclusive".into(),
                ));
            }
        };
        Ok(Self::new(selection, bins))
    }

    fn levels_name(levels: &Levels) -> String {
        match levels {
            Levels::Scalar(level) => Self::value_name(level),
            Levels::List(levels) => {
                let names = levels.iter().map(Self::value_name).collect::<Vec<_>>();
                format!("[{}]", names.join(", "))
            }
        }
    }

    fn value_name(value: &Scalar) -> String {
        match value.as_any_value() {
            AnyValue::String(value) => Self::quoted(value),
            AnyValue::StringOwned(value) => Self::quoted(&value),
            _ => Self::level_name(value),
        }
    }

    /// Quotes `text` with the quotes that it does not contain
    fn quoted(text: &str) -> String {
        let quote = if text.contains('\'') { '"' } else { '\'' };
        format!("{quote}{text}{quote}")
    }

    fn level_name(level: &Scalar) -> String {
        match level.as_any_value() {
            AnyValue::Boolean(true) => "True".into(),
            AnyValue::Boolean(false) => "False".into(),
            AnyValue::Float32(value) => format!("{value:?}"),
            AnyValue::Float64(value) => format!("{value:?}"),
            value => value.str_value().into_owned(),
        }
    }

    /// Converts a level named by `parameter` to the input dtype.
    ///
    /// String levels for categorical and enum inputs are resolved through the
    /// existing dictionary without inserting new levels. Numeric levels may
    /// convert between integer widths, between float widths, or between an
    /// integer and a float of the same value. A level without such a value is
    /// returned unchanged and equals no fitted level. Other dtype combinations
    /// must match exactly. Nonfinite numeric levels are rejected.
    ///
    /// Membership in the observed fitting levels is checked separately in `fit`.
    fn convert_level(
        parameter: &str,
        level: &Scalar,
        dtype: &DataType,
    ) -> Result<Scalar, TransformError> {
        // Get the dtype of the level provided
        let source = level.dtype();
        // Check compatibility with and convert to dtype
        let converted = match (source, dtype) {
            // Source and target dtype match
            (source, target) if source == target => level.clone(),
            // Target is Categorical/Enum; check if level is in observed levels
            (DataType::String, DataType::Categorical(_, mapping) | DataType::Enum(_, mapping)) => {
                let value = level.as_any_value();
                let label = value.str_value();
                let code = mapping.get_cat(label.as_ref()).ok_or_else(|| {
                    TransformError::InvalidParameter(format!(
                        "`{parameter}` value {} is not among the fitted levels",
                        Self::value_name(level),
                    ))
                })?;

                let value = match dtype {
                    DataType::Categorical(_, _) => {
                        AnyValue::CategoricalOwned(code, mapping.clone())
                    }
                    DataType::Enum(_, _) => AnyValue::EnumOwned(code, mapping.clone()),
                    _ => unreachable!("dtype is Categorical or Enum"),
                };

                Scalar::new(dtype.clone(), value)
            }
            // Level/target are integers; we cast compatible integers here
            (source, target) if source.is_integer() && target.is_integer() => level
                .clone()
                .cast_with_options(target, CastOptions::Strict)?,
            // Level/target are floats; we cast compatible floats here
            (source, target) if source.is_float() && target.is_float() => level
                .clone()
                .cast_with_options(target, CastOptions::Strict)?,
            // One is an integer and the other a float; we cast the level if it is lossless
            (source, target) if source.is_primitive_numeric() && target.is_primitive_numeric() => {
                let value = level.as_any_value();
                if let Some(converted) = value.strict_cast(target)
                    && converted.strict_cast(source).as_ref() == Some(&value)
                {
                    Scalar::new(target.clone(), converted.into_static())
                } else {
                    level.clone()
                }
            }
            // Level not compatible with target dtype
            _ => {
                return Err(TransformError::InvalidParameter(format!(
                    "`{parameter}` value {} has dtype {source:?}, which is incompatible with input dtype {dtype:?}",
                    Self::value_name(level),
                )));
            }
        };

        if converted.dtype().is_float()
            && !converted.as_any_value().try_extract::<f64>()?.is_finite()
        {
            return Err(TransformError::InvalidParameter(format!(
                "`{parameter}` value {} must be finite after conversion to the input dtype",
                Self::value_name(level),
            )));
        }

        Ok(converted)
    }

    /// Return `value`'s position in `levels`
    fn level_index(
        parameter: &str,
        value: &Scalar,
        levels: &Series,
    ) -> Result<usize, TransformError> {
        let converted = Self::convert_level(parameter, value, levels.dtype())?;
        (0..levels.len())
            .find_map(|index| match levels.get(index) {
                Ok(level) if level == converted.as_any_value() => Some(Ok(index)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            })
            .transpose()?
            .ok_or_else(|| {
                TransformError::InvalidParameter(format!(
                    "`{parameter}` value {} is not among the fitted levels",
                    Self::value_name(value),
                ))
            })
    }

    /// Builds the one-hot encoding: one column per unbinned level or bin
    fn bin_levels(
        bins: &[(PlSmallStr, Levels)],
        levels: &Series,
    ) -> Result<(Vec<EncodedColumn>, Vec<usize>), TransformError> {
        let fitted_levels = fitted_levels(levels)?;
        // Populate mapping of level index to bin
        let mut level_bins: Vec<Option<usize>> = vec![None; levels.len()];
        for (bin, (name, members)) in bins.iter().enumerate() {
            for member in members.as_slice() {
                let index = Self::level_index(Self::BIN_PARAMETER, member, levels)?;
                match level_bins[index] {
                    None => level_bins[index] = Some(bin),
                    // A level repeated within its own bin is allowed
                    Some(other) if other == bin => {}
                    Some(other) => {
                        let (other_name, _) = &bins[other];
                        return Err(TransformError::InvalidParameter(format!(
                            "level {} is in bins '{other_name}' and '{name}'",
                            Self::value_name(member),
                        )));
                    }
                }
            }
        }
        // A bin can't be named like an unbinned level
        for (name, _) in bins {
            if (0..levels.len()).any(|index| {
                level_bins[index].is_none()
                    && Self::level_name(&fitted_levels[index]) == name.as_str()
            }) {
                return Err(TransformError::InvalidParameter(format!(
                    "bin '{name}' has the same name as an unbinned level"
                )));
            }
        }
        // Construct columns for one-hot encoding
        let mut columns = Vec::new();
        for index in 0..levels.len() {
            match level_bins[index] {
                None => columns.push(EncodedColumn::Level(index)),
                // The bin's column was already added at one of its earlier levels
                Some(bin) if level_bins[..index].contains(&Some(bin)) => {}
                // Add a bin's column at the position of its first level
                Some(bin) => columns.push(EncodedColumn::Bin {
                    name: bins[bin].0.clone(),
                    levels: (index..levels.len())
                        .filter(|member| level_bins[*member] == Some(bin))
                        .collect(),
                }),
            }
        }
        // Construct the mapping of a level to the column of the one-hot encoding
        let level_columns = level_columns(columns.iter().map(EncodedColumn::levels), levels.len());
        Ok((columns, level_columns))
    }
}

impl TransformDefinition for CategoricalDefinition {
    fn expands(&self) -> bool {
        true
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::Exactly(1)
    }

    fn name(&self) -> &'static str {
        "C"
    }

    fn parameters(&self) -> BTreeMap<&'static str, ParameterValue> {
        self.selection
            .iter()
            .map(|selection| {
                let (name, levels) = selection.parameter();
                (name, levels.into())
            })
            .chain(self.bins.iter().map(|bins| {
                let bins = bins
                    .iter()
                    .map(|(name, levels)| (name.clone(), levels.clone().into()))
                    .collect();
                (Self::BIN_PARAMETER, ParameterValue::Map(bins))
            }))
            .collect()
    }

    fn call_name(&self, arguments: &[&str]) -> PlSmallStr {
        // `bin` is applied before `omit`, `keep` or `ref`, so it is shown first
        let bin_argument = self.bins.as_ref().map(|bins| {
            let bins = bins
                .iter()
                .map(|(name, levels)| {
                    format!("{}: {}", Self::quoted(name), Self::levels_name(levels))
                })
                .collect::<Vec<_>>();
            format!("{}={{{}}}", Self::BIN_PARAMETER, bins.join(", "))
        });
        let selection_argument = self.selection.as_ref().map(|selection| {
            let (name, levels) = selection.parameter();
            format!("{name}={}", Self::levels_name(&levels))
        });

        call_name(
            self.name(),
            arguments
                .iter()
                .copied()
                .chain(bin_argument.as_deref())
                .chain(selection_argument.as_deref()),
        )
    }

    fn render_key(&self, key: &ComponentKey) -> String {
        let ComponentKey::Scalar(label) = key else {
            unreachable!("the columns of a categorical have scalar keys");
        };
        format!("`{}`", Self::level_name(label).replace('`', "``"))
    }
}

impl Definition<CategoricalState> for CategoricalDefinition {
    type Input = PreparedInput;
    type Output = Codes;

    fn fit(&self, inputs: &PreparedInput) -> Result<CategoricalState, TransformError> {
        let (_, input) = inputs.single()?;
        // Sort levels: numbers by value, strings and categoricals by label, enums by category
        let levels = input
            .drop_nulls()
            .unique()?
            .sort(SortOptions::default())?
            .take_materialized_series();
        // Prevent encoding NaN as a category
        let levels = if levels.dtype().is_float() {
            levels.filter(&levels.is_not_nan()?)?
        } else {
            levels
        };

        let (columns, level_columns) = match &self.bins {
            None => (
                (0..levels.len()).map(EncodedColumn::Level).collect(),
                (0..levels.len()).collect(),
            ),
            Some(bins) => Self::bin_levels(bins, &levels)?,
        };

        let Some(selection) = &self.selection else {
            return Ok(CategoricalState::new(levels, columns, Vec::new(), 0)?);
        };
        let (parameter, selected) = selection.parameter();
        let mut selected_columns = vec![false; columns.len()];
        for value in selected.as_slice() {
            let named_bin = columns.iter().position(|column| {
                matches!(column, EncodedColumn::Bin { name, .. }
                    if value.dtype() == &DataType::String
                        && value.as_any_value().str_value() == name.as_str())
            });
            let column = match named_bin {
                Some(column) => column,
                None => {
                    let column = level_columns[Self::level_index(parameter, value, &levels)?];
                    if let EncodedColumn::Bin { name, .. } = &columns[column] {
                        return Err(TransformError::InvalidParameter(format!(
                            "`{parameter}` value {} is merged into bin '{name}'",
                            Self::value_name(value),
                        )));
                    }
                    column
                }
            };

            selected_columns[column] = true;
        }

        let (mut kept, mut omitted, mut reference) = (Vec::new(), Vec::new(), 0);
        for (column, selected) in columns.into_iter().zip(selected_columns) {
            match (selection, selected) {
                (LevelSelection::Omit(_), true) | (LevelSelection::Keep(_), false) => {
                    omitted.push(column);
                }
                (LevelSelection::Reference(_), true) => {
                    reference = column.levels()[0];
                    kept.push(column);
                }
                _ => kept.push(column),
            }
        }

        Ok(CategoricalState::new(levels, kept, omitted, reference)?)
    }

    fn transform(
        &self,
        state: &CategoricalState,
        inputs: &PreparedInput,
    ) -> Result<Self::Output, TransformError> {
        let (_, input) = inputs.single()?;
        Ok(state.encode(input)?)
    }

    fn fit_transform(
        &self,
        inputs: &PreparedInput,
    ) -> Result<(CategoricalState, Self::Output), TransformError> {
        let (field, input) = inputs.single()?;
        if input.dtype() != &DataType::String {
            let state = self.fit(inputs)?;
            let output = self.transform(&state, inputs)?;
            return Ok((state, output));
        }
        let (distinct, positions) = distinct_strings(field.name().clone(), input)?;
        let distinct = PreparedInput::new(&[distinct], false)?;
        let state = self.fit(&distinct)?;
        let distinct_codes = state.encode(distinct.single()?.1)?;
        let lookup = distinct_codes
            .codes()
            .u32()?
            .iter()
            .map(|code| code.expect("every distinct string is a fitted level"))
            .collect::<Vec<_>>();
        let codes = if lookup.is_empty() {
            // Every row is null
            UInt32Chunked::full_null(CODE_COLUMN.into(), positions.len())
        } else {
            let values = positions
                .values()
                .iter()
                .map(|&position| lookup[position as usize])
                .collect::<Vec<_>>();
            let validity = positions.validity().cloned();
            let array = PrimitiveArray::new(ArrowDataType::UInt32, values.into(), validity);
            UInt32Chunked::with_chunk(CODE_COLUMN.into(), array)
        };
        let codes = Codes {
            codes: codes.into_column(),
            kept: distinct_codes.kept(),
            count: distinct_codes.count(),
        };
        Ok((state, codes))
    }
}

/// Determines the distinct strings of and their positions in `input`
fn distinct_strings(
    name: PlSmallStr,
    input: &Column,
) -> PolarsResult<(Column, PrimitiveArray<u32>)> {
    let strings = input.as_materialized_series().str()?.rechunk();
    let array = strings.downcast_as_array();
    let mut inline = PlHashMap::<u128, u32>::default();
    let mut long = PlHashMap::<&str, u32>::default();
    let mut distinct = Vec::new();
    let mut positions = Vec::with_capacity(array.len());
    for (row, view) in array.views().iter().enumerate() {
        // A null row is stored at position 0 but never read
        if !array.is_valid(row) {
            positions.push(0);
            continue;
        }
        let next = distinct.len() as u32;
        let position = if view.length <= View::MAX_INLINE_SIZE {
            *inline.entry(view.as_u128()).or_insert(next)
        } else {
            *long.entry(array.value(row)).or_insert(next)
        };
        if position == next {
            distinct.push(array.value(row));
        }
        positions.push(position);
    }
    let validity = array.validity().cloned();
    let positions = PrimitiveArray::new(ArrowDataType::UInt32, positions.into(), validity);
    Ok((Column::new(name, distinct), positions))
}

#[derive(Debug, Serialize, Deserialize)]
enum EncodedColumn {
    Level(usize),
    Bin {
        name: PlSmallStr,
        levels: Vec<usize>,
    },
}

impl EncodedColumn {
    fn key(&self, fitted_levels: &[Scalar]) -> Scalar {
        match self {
            Self::Level(index) => fitted_levels[*index].clone(),
            Self::Bin { name, .. } => Scalar::from(name.clone()),
        }
    }

    fn levels(&self) -> &[usize] {
        match self {
            Self::Level(index) => std::slice::from_ref(index),
            Self::Bin { levels, .. } => levels,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct CategoricalState {
    levels: Series,
    /// The kept columns with their key
    kept: Vec<(Scalar, EncodedColumn)>,
    /// The omitted columns
    omitted: Vec<EncodedColumn>,
    /// The position in `levels` of the reference level
    reference: usize,
}

impl CategoricalState {
    fn new(
        levels: Series,
        kept: Vec<EncodedColumn>,
        omitted: Vec<EncodedColumn>,
        reference: usize,
    ) -> PolarsResult<Self> {
        let fitted_levels = fitted_levels(&levels)?;
        let kept = kept
            .into_iter()
            .map(|column| (column.key(&fitted_levels), column))
            .collect();
        Ok(Self {
            levels,
            kept,
            omitted,
            reference,
        })
    }

    fn encode(&self, input: &Column) -> PolarsResult<Codes> {
        Codes::new(
            input,
            &self.levels,
            self.kept.iter().map(|(_, column)| column.levels()),
            self.omitted.iter().map(EncodedColumn::levels),
        )
    }

    pub(crate) fn level_count(&self) -> usize {
        self.levels.len()
    }

    pub(crate) fn reference(&self) -> usize {
        self.reference
    }

    /// The levels that the kept column at `position` holds
    pub(crate) fn column_levels(&self, position: usize) -> &[usize] {
        self.kept[position].1.levels()
    }

    pub(super) fn components(&self) -> Vec<ComponentKey> {
        self.kept
            .iter()
            .map(|(key, _)| ComponentKey::Scalar(key.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::{ColumnSelection, FittedFormula, ModelError};
    use polars::prelude::{
        CategoricalPhysical, Categories, Column, DataFrame, DataType, FrozenCategories, df,
    };

    fn fit(source: &str, data: &DataFrame) -> Result<FittedFormula, ModelError> {
        let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
        let models = models.fit(data, ColumnSelection::All)?;
        Ok(models.iter().next().unwrap().clone())
    }

    /// The levels and bins of `model` that have a column
    fn levels(model: &FittedFormula) -> Vec<String> {
        let frame = model.frame().unwrap();
        let names = frame.columns().iter().map(|column| column.name());
        names
            .filter_map(|name| name.split('`').nth(1))
            .map(String::from)
            .collect()
    }

    /// A categorical and an enum dtype
    fn native_dtypes(labels: [&str; 3]) -> [DataType; 2] {
        let categories = Categories::random("tests".into(), CategoricalPhysical::U32);
        let enumeration = FrozenCategories::new(labels).unwrap();
        [
            DataType::from_categories(categories),
            DataType::from_frozen_categories(enumeration),
        ]
    }

    #[test]
    fn levels_sort_by_value_label_or_enum_category() {
        let labels = Column::new("x".into(), ["c", "a", "b"]);
        let [categorical, enumeration] = native_dtypes(["c", "a", "b"]);
        for (x, expected) in [
            (Column::new("x".into(), [10, 9, 2]), ["2", "9", "10"]),
            (labels.clone(), ["a", "b", "c"]),
            (labels.cast(&categorical).unwrap(), ["a", "b", "c"]),
            (labels.cast(&enumeration).unwrap(), ["c", "a", "b"]),
        ] {
            let model = fit("C(x)", &x.into_frame()).unwrap();
            assert_eq!(levels(&model), expected);
        }
    }

    #[test]
    fn float_levels_are_named_in_full() {
        for (x, expected) in [
            (
                Column::new("x".into(), [123_456_789.125_f64]),
                "123456789.125",
            ),
            (Column::new("x".into(), [16_777_216_f32]), "16777216.0"),
        ] {
            let model = fit("C(x)", &x.into_frame()).unwrap();
            assert_eq!(levels(&model), [expected]);
        }
    }

    #[test]
    fn infinite_values_are_levels_but_missing_ones_are_not() {
        let x = [Some(1.0), None, Some(f64::NAN), Some(f64::INFINITY)];
        let model = fit("C(x)", &df!("x" => x).unwrap()).unwrap();
        assert_eq!(levels(&model), ["1.0", "inf"]);
    }

    #[test]
    fn training_data_without_values_gives_no_columns() {
        for x in [
            Column::new("x".into(), Vec::<&str>::new()),
            Column::new("x".into(), [None::<&str>]),
            Column::new("x".into(), [None::<i64>]),
        ] {
            let model = fit("C(x)", &x.into_frame()).unwrap();
            assert_eq!(model.frame().unwrap().width(), 0);
        }
    }

    #[test]
    fn strings_have_the_same_columns_on_fitting_and_prediction() {
        // Strings of more than 12 bytes are compared separately
        let [long, longer] = ["a string of 21 bytes.", "a string of 22 bytes.."];
        // The row with "a" is left out because `z` is missing
        let data = df!(
            "x" => [Some("b"), Some(longer), Some("a"), None, Some(long), Some("b"), Some(longer)],
            "z" => [Some(1), Some(1), None, Some(1), Some(1), Some(1), Some(1)],
        )
        .unwrap();
        let model = fit("C(x) + z", &data).unwrap();
        assert_eq!(levels(&model), [long, longer, "b"]);
        let prediction = model.transform(&data).unwrap();
        assert_eq!(prediction.frame().unwrap(), model.frame().unwrap());
    }

    #[test]
    fn unseen_categories_are_missing() {
        for dtype in native_dtypes(["a", "b", "c"]) {
            let x = Column::new("x".into(), ["b", "a"]).cast(&dtype).unwrap();
            let model = fit("C(x)", &x.head(Some(1)).into_frame()).unwrap();
            let prediction = model.transform(&x.into_frame()).unwrap();
            let expected = df!("C(x)[`b`]" => [Some(true), None]).unwrap();
            assert_eq!(prediction.frame().unwrap(), expected, "{dtype}");
        }
    }

    #[test]
    fn omit_and_keep_select_the_columns() {
        let data = df!("x" => ["a", "b", "c", "d"]).unwrap();
        for (source, expected) in [
            ("C(x, omit='a')", &["b", "c", "d"][..]),
            ("C(x, omit=['c', 'a'])", &["b", "d"]),
            ("C(x, omit=['a', 'b', 'c', 'd'])", &[]),
            ("C(x, keep=['d', 'b'])", &["b", "d"]),
        ] {
            let model = fit(source, &data).unwrap();
            assert_eq!(levels(&model), expected, "{source}");
        }
    }

    #[test]
    fn levels_are_selected_by_value() {
        let labels = Column::new("x".into(), ["a", "b"]);
        let [categorical, enumeration] = native_dtypes(["a", "b", "c"]);
        for (x, level, expected) in [
            (labels.cast(&categorical).unwrap(), "'a'", "b"),
            (labels.cast(&enumeration).unwrap(), "'a'", "b"),
            (Column::new("x".into(), [1_u32, 2]), "1", "2"),
            (Column::new("x".into(), [0.1_f32, 0.2]), "0.1", "0.2"),
            (Column::new("x".into(), [1, 2]), "1.0", "2"),
            (Column::new("x".into(), [1.0, 2.0]), "1", "2.0"),
            (Column::new("x".into(), [true, false]), "false", "True"),
        ] {
            let model = fit(&format!("C(x, omit={level})"), &x.into_frame()).unwrap();
            assert_eq!(levels(&model), [expected], "{level}");
        }
    }

    #[test]
    fn values_that_equal_no_level_are_rejected() {
        let labels = Column::new("x".into(), ["a", "b"]);
        let [categorical, enumeration] = native_dtypes(["a", "b", "c"]);
        for (x, level) in [
            (labels.cast(&categorical).unwrap(), "'c'"),
            // Declared, but not in the data
            (labels.cast(&enumeration).unwrap(), "'c'"),
            // Wraps around to the value of the column
            (Column::new("x".into(), [u32::MAX]), "-1"),
            (Column::new("x".into(), [1]), "1.5"),
            (Column::new("x".into(), [1]), "1e300"),
            // Converting these levels to the type of the column rounds them to its value
            (
                Column::new("x".into(), [9_007_199_254_740_992_f64]),
                "9007199254740993",
            ),
            (Column::new("x".into(), [f32::INFINITY]), "1e300"),
            (Column::new("x".into(), [1]), "true"),
            (Column::new("x".into(), [true]), "1"),
            (Column::new("x".into(), [1]), "'1'"),
        ] {
            let result = fit(&format!("C(x, omit={level})"), &x.into_frame());
            assert!(result.is_err(), "{level}");
        }
    }

    #[test]
    fn every_named_level_must_be_in_the_data() {
        let data = df!("x" => ["a", "b"]).unwrap();
        for source in [
            "C(x, omit=['a', 'c'])",
            "C(x, keep=['a', 'c'])",
            "C(x, ref='c')",
            "C(x, bin={'ac': ['a', 'c']})",
        ] {
            assert!(fit(source, &data).is_err(), "{source}");
        }
    }

    #[test]
    fn bins_merge_levels_at_the_position_of_their_first() {
        let data = df!("x" => ["a", "b", "c", "d"]).unwrap();
        let model = fit("C(x, bin={'db': ['d', 'b', 'd'], 'z': ['c']})", &data).unwrap();
        assert_eq!(levels(&model), ["a", "db", "z"]);
        let frame = model.frame().unwrap();
        let expected = Column::new("".into(), [false, true, false, true]);
        assert_eq!(frame[1].clone().with_name("".into()), expected);
    }

    #[test]
    fn ambiguous_bins_are_rejected() {
        let data = df!("x" => ["a", "b", "c"]).unwrap();
        for source in [
            "C(x, bin={'ab': ['a', 'b'], 'bc': ['b', 'c']})",
            "C(x, bin={'c': ['a', 'b']})",
        ] {
            assert!(fit(source, &data).is_err(), "{source}");
        }
    }

    #[test]
    fn bins_are_selected_by_name() {
        let data = df!("x" => ["a", "b", "c"]).unwrap();
        let model = fit("C(x, bin={'a': ['a', 'b']}, omit='a')", &data).unwrap();
        assert_eq!(levels(&model), ["c"]);
    }

    #[test]
    fn levels_in_a_bin_are_not_selected() {
        let data = df!("x" => ["a", "b", "c"]).unwrap();
        assert!(fit("C(x, bin={'ab': ['a', 'b']}, omit='a')", &data).is_err());
    }
}
