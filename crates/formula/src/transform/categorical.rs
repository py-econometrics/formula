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
}

impl TryFrom<ParameterValue> for Levels {
    type Error = ParameterValue;

    fn try_from(value: ParameterValue) -> Result<Self, Self::Error> {
        match value {
            ParameterValue::Scalar(level) => Ok(Self::Scalar(level)),
            ParameterValue::List(levels) => Ok(Self::List(levels)),
            value => Err(value),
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
    /// The order of the levels, the first of which is the reference
    Order(Vec<Scalar>),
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
            Self::Order(levels) => (
                CategoricalDefinition::LEVELS_PARAMETER,
                Levels::List(levels.clone()),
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
    pub(crate) const LEVELS_PARAMETER: &str = "levels";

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
        levels: Option<ParameterValue>,
    ) -> Result<Self, TransformError> {
        // `omit=[]` omits nothing, so it is normalised away; we do this here to support
        // a non-empty `keep` with an `empty` omit
        let omit =
            omit.filter(|omit| !matches!(omit, ParameterValue::List(levels) if levels.is_empty()));
        let bins = match bins {
            None => None,
            Some(ParameterValue::Map(bins)) => Some(
                bins.into_iter()
                    .map(|(name, members)| match Levels::try_from(members) {
                        // An empty bin would encode a column without any levels
                        Ok(Levels::List(levels)) if levels.is_empty() => {
                            Err(TransformError::InvalidParameter(format!(
                                "bin '{name}' must name at least one level"
                            )))
                        }
                        Ok(members) => Ok((name, members)),
                        Err(_) => Err(TransformError::InvalidParameter(format!(
                            "bin '{name}' must be a scalar or a list"
                        ))),
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            Some(_) => {
                return Err(TransformError::InvalidParameter(
                    "`bin` must be a dict".into(),
                ));
            }
        };
        let selection = match (omit, keep, reference, levels) {
            (None, None, None, None) => None,
            (Some(omit), None, None, None) => match Levels::try_from(omit) {
                Ok(omit) => Some(LevelSelection::Omit(omit)),
                Err(_) => {
                    return Err(TransformError::InvalidParameter(
                        "`omit` must be a scalar or a list".into(),
                    ));
                }
            },
            (None, Some(keep), None, None) => match Levels::try_from(keep) {
                // Keeping no levels would leave a term without columns
                Ok(Levels::List(levels)) if levels.is_empty() => {
                    return Err(TransformError::InvalidParameter(
                        "`keep` must name at least one level".into(),
                    ));
                }
                Ok(keep) => Some(LevelSelection::Keep(keep)),
                Err(_) => {
                    return Err(TransformError::InvalidParameter(
                        "`keep` must be a scalar or a list".into(),
                    ));
                }
            },
            (None, None, Some(reference), None) => match reference {
                ParameterValue::Scalar(level) => Some(LevelSelection::Reference(level)),
                _ => {
                    return Err(TransformError::InvalidParameter(
                        "`ref` must be a scalar".into(),
                    ));
                }
            },
            (None, None, None, Some(levels)) => match levels {
                ParameterValue::List(levels) => Some(LevelSelection::Order(levels)),
                _ => {
                    return Err(TransformError::InvalidParameter(
                        "`levels` must be a list".into(),
                    ));
                }
            },
            _ => {
                return Err(TransformError::InvalidParameter(
                    "`omit`, `keep`, `ref` and `levels` are mutually exclusive".into(),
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
            AnyValue::String(value) => format!("'{value}'"),
            AnyValue::StringOwned(value) => format!("'{value}'"),
            _ => Self::level_name(value),
        }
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
    /// convert between integer widths or between float widths; other dtype
    /// combinations must match exactly. Nonfinite numeric levels are rejected.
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

    /// Return `value`'s position in `levels`, if it is one of them
    fn find_level(
        parameter: &str,
        value: &Scalar,
        levels: &Series,
    ) -> Result<Option<usize>, TransformError> {
        // A categorical or enum input may lack the label altogether
        if let DataType::Categorical(_, mapping) | DataType::Enum(_, mapping) = levels.dtype()
            && value.dtype() == &DataType::String
            && mapping.get_cat(&value.as_any_value().str_value()).is_none()
        {
            return Ok(None);
        }
        let converted = Self::convert_level(parameter, value, levels.dtype())?;
        Ok((0..levels.len())
            .find_map(|index| match levels.get(index) {
                Ok(level) if level == converted.as_any_value() => Some(Ok(index)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            })
            .transpose()?)
    }

    /// Return `value`'s position in `levels`
    fn level_index(
        parameter: &str,
        value: &Scalar,
        levels: &Series,
    ) -> Result<usize, TransformError> {
        Self::find_level(parameter, value, levels)?.ok_or_else(|| {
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
        // `bin` is applied before the other parameters, so it is shown first
        let bin_argument = self.bins.as_ref().map(|bins| {
            let bins = bins
                .iter()
                .map(|(name, levels)| format!("'{name}': {}", Self::levels_name(levels)))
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
    type Error = TransformError;

    fn validate(
        &self,
        state: &CategoricalState,
        inputs: &PreparedInput,
    ) -> Result<(), TransformError> {
        let (field, input) = inputs.single()?;

        if input.dtype() != state.levels.dtype() {
            return Err(TransformError::InputTypeMismatch {
                name: field.name().clone(),
                expected: state.levels.dtype().to_string(),
                actual: input.dtype().to_string(),
            });
        }

        Ok(())
    }

    fn fit(&self, inputs: &PreparedInput) -> Result<CategoricalState, TransformError> {
        let (_, input) = inputs.single()?;
        // Sort levels: numbers by value, strings and categoricals by label, enums by category
        let levels = input
            .drop_nulls()
            .unique()?
            .sort(SortOptions::default())?
            .take_materialized_series();
        // Prevent encoding nonfinite floats as a category
        let levels = if levels.dtype().is_float() {
            levels.filter(&levels.is_finite()?)?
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
        let listed_twice = |value: &Scalar| {
            TransformError::InvalidParameter(format!(
                "`{parameter}` lists {} twice",
                Self::value_name(value),
            ))
        };
        // The position in `selected` of each column
        let mut positions = vec![None; columns.len()];
        for (position, value) in selected.as_slice().iter().enumerate() {
            let named_bin = columns.iter().position(|column| {
                matches!(column, EncodedColumn::Bin { name, .. }
                    if value.dtype() == &DataType::String
                        && value.as_any_value().str_value() == name.as_str())
            });
            let column = match named_bin {
                Some(column) => column,
                // A sample may lack some of the listed levels
                None if matches!(selection, LevelSelection::Order(_))
                    && Self::find_level(parameter, value, &levels)?.is_none() =>
                {
                    // No column records such a level, so the list itself shows a repeat
                    if selected.as_slice()[..position].contains(value) {
                        return Err(listed_twice(value));
                    }
                    continue;
                }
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

            if positions[column].is_some() && matches!(selection, LevelSelection::Order(_)) {
                return Err(listed_twice(value));
            }
            positions[column] = Some(position);
        }

        let mut columns = columns.into_iter().zip(positions).collect::<Vec<_>>();
        let mut reference = 0;
        if let LevelSelection::Order(_) = selection {
            columns.sort_by_key(|(_, position)| *position);
            reference = columns.first().map_or(0, |(column, _)| column.levels()[0]);
        }

        let (mut kept, mut omitted) = (Vec::new(), Vec::new());
        for (column, position) in columns {
            match (selection, position) {
                (LevelSelection::Omit(_), Some(_)) | (LevelSelection::Keep(_), None) => {
                    omitted.push(column);
                }
                (LevelSelection::Order(_), None) => {
                    let level = column.key(&fitted_levels(&levels)?);
                    return Err(TransformError::InvalidParameter(format!(
                        "`{parameter}` does not list {}",
                        Self::value_name(&level),
                    )));
                }
                (LevelSelection::Reference(_), Some(_)) => {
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

#[derive(Debug)]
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

#[derive(Debug)]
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
    use super::*;
    use crate::fit::{Fit, Fitted};
    use crate::transform::{FactorData, Transform, indicators};
    use polars::prelude::{
        CategoricalPhysical, Categories, Column, DataFrame, FrozenCategories, StringChunked,
    };
    use polars_arrow::array::Utf8ViewArray;
    use polars_arrow::bitmap::Bitmap;

    fn native_dtypes() -> Vec<DataType> {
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
        vec![
            categorical,
            DataType::from_frozen_categories(FrozenCategories::new(["a", "b", "c", "d"]).unwrap()),
        ]
    }

    fn prepare(inputs: &[Column]) -> PreparedInput {
        PreparedInput::new(inputs, false).unwrap()
    }

    #[test]
    fn fit_transform_of_strings_matches_fit_then_transform() -> Result<(), TransformError> {
        let label = |value: &'static str| Scalar::from(PlSmallStr::from_static(value));
        // A string longer than 12 bytes isn't stored in its view. The fourth row is null and its
        // slot holds "b", and the last row is null and its slot holds "d", which no other row holds
        let long = "a string longer than 12 bytes";
        let strings = Utf8ViewArray::from_slice_values(["b", long, "a", "b", "c", long, "d"])
            .with_validity(Some(Bitmap::from([
                true, true, true, false, true, true, false,
            ])));
        let inputs = prepare(&[StringChunked::with_chunk("x".into(), strings).into_column()]);
        // An input whose every row is null has no distinct strings
        let nulls = prepare(&[Column::new("x".into(), [None::<&str>, None])]);
        for (definition, inputs) in [
            (CategoricalDefinition::new(None, None), &nulls),
            (CategoricalDefinition::new(None, None), &inputs),
            (
                CategoricalDefinition::new(
                    Some(LevelSelection::Omit(Levels::Scalar(label("b")))),
                    None,
                ),
                &inputs,
            ),
            (
                CategoricalDefinition::new(
                    Some(LevelSelection::Keep(Levels::List(vec![
                        label("c"),
                        label(long),
                    ]))),
                    None,
                ),
                &inputs,
            ),
            (
                CategoricalDefinition::new(
                    None,
                    Some(vec![(
                        PlSmallStr::from_static("ac"),
                        Levels::List(vec![label("a"), label("c")]),
                    )]),
                ),
                &inputs,
            ),
        ] {
            let (state, codes) = definition.fit_transform(inputs)?;
            let expected_state = definition.fit(inputs)?;
            let expected_codes = definition.transform(&expected_state, inputs)?;
            assert!(state.levels.equals(&expected_state.levels));
            assert!(
                codes
                    .codes()
                    .as_materialized_series()
                    .equals_missing(expected_codes.codes().as_materialized_series())
            );
            assert_eq!(
                (codes.kept(), codes.count()),
                (expected_codes.kept(), expected_codes.count())
            );
        }
        Ok(())
    }

    #[test]
    fn native_levels_keep_label_names() -> Result<(), TransformError> {
        for dtype in native_dtypes() {
            let training = [Column::new("x".into(), ["b", "d", "b"]).cast(&dtype)?];
            let prepared_training = prepare(&training);
            let fitted = Fitted::fit(CategoricalDefinition::new(None, None), &prepared_training)?;
            let output = indicators(&fitted.transform(&prepared_training)?)?;

            assert_eq!(labels(&fitted), ["b", "d"]);
            assert_output(
                &output,
                &[
                    &[Some(true), Some(false), Some(true)],
                    &[Some(false), Some(true), Some(false)],
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn levels_sort_by_value_label_or_enum_category_order() -> Result<(), TransformError> {
        // Dictionary order differs from label order
        let categorical = DataType::from_categories(Categories::random(
            "formula-tests".into(),
            CategoricalPhysical::U32,
        ));
        for label in ["c", "b", "a"] {
            categorical
                .cat_mapping()
                .unwrap()
                .insert_cat(label)
                .unwrap();
        }
        let enumeration =
            DataType::from_frozen_categories(FrozenCategories::new(["c", "a", "b"]).unwrap());
        let strings = Column::new("x".into(), ["b", "a", "c", "a"]);

        for (input, expected) in [
            (Column::new("x".into(), [10_i64, 9, 2, 9]), ["2", "9", "10"]),
            (strings.cast(&categorical)?, ["a", "b", "c"]),
            (strings.cast(&enumeration)?, ["c", "a", "b"]),
        ] {
            let prepared = prepare(&[input]);
            let fitted = Fitted::fit(CategoricalDefinition::new(None, None), &prepared)?;
            assert_eq!(labels(&fitted), expected);
        }
        Ok(())
    }

    #[test]
    fn native_unknown_levels_and_nulls_produce_null_indicators() -> Result<(), TransformError> {
        for dtype in native_dtypes() {
            let training = prepare(&[Column::new("x".into(), ["b", "d"]).cast(&dtype)?]);
            let fitted = Fitted::fit(CategoricalDefinition::new(None, None), &training)?;
            let input = [Column::new(
                "x".into(),
                [Some("b"), Some("a"), None, Some("d"), Some("c")],
            )
            .cast(&dtype)?];
            let prepared_input = prepare(&input);
            assert_output(
                &indicators(&fitted.transform(&prepared_input)?)?,
                &[
                    &[Some(true), None, None, Some(false), None],
                    &[Some(false), None, None, Some(true), None],
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn native_reference_is_omitted_without_treating_unknown_levels_as_reference()
    -> Result<(), TransformError> {
        for dtype in native_dtypes() {
            let training = prepare(&[Column::new("x".into(), ["d", "b"]).cast(&dtype)?]);
            let reference = Scalar::from(PlSmallStr::from_static("b"));
            let fitted = Fitted::fit(
                CategoricalDefinition::new(
                    Some(LevelSelection::Omit(Levels::Scalar(reference))),
                    None,
                ),
                &training,
            )?;
            let input = [
                Column::new("x".into(), [Some("b"), Some("a"), None, Some("d")]).cast(&dtype)?,
            ];
            let prepared_input = prepare(&input);
            let output = indicators(&fitted.transform(&prepared_input)?)?;
            assert_output(&output, &[&[Some(false), None, None, Some(true)]]);
        }
        Ok(())
    }

    #[test]
    fn native_reference_must_be_observed_not_just_declared() -> Result<(), TransformError> {
        for dtype in native_dtypes() {
            let training = prepare(&[Column::new("x".into(), ["d", "b"]).cast(&dtype)?]);
            let reference = Scalar::from(PlSmallStr::from_static("a"));
            let error = Fitted::fit(
                CategoricalDefinition::new(
                    Some(LevelSelection::Omit(Levels::Scalar(reference))),
                    None,
                ),
                &training,
            )
            .unwrap_err();
            assert!(matches!(error, TransformError::InvalidParameter(_)));
            assert_eq!(
                error.to_string(),
                "`omit` value 'a' is not among the fitted levels"
            );
        }
        Ok(())
    }

    #[test]
    fn native_missing_reference_does_not_extend_dictionary() -> Result<(), TransformError> {
        for dtype in native_dtypes() {
            let training = prepare(&[Column::new("x".into(), ["d", "b"]).cast(&dtype)?]);
            let mapping = dtype.cat_mapping().unwrap();
            assert!(mapping.get_cat("missing").is_none());
            let reference = Scalar::from(PlSmallStr::from_static("missing"));
            assert!(matches!(
                Fitted::fit(
                    CategoricalDefinition::new(
                        Some(LevelSelection::Omit(Levels::Scalar(reference))),
                        None
                    ),
                    &training
                ),
                Err(TransformError::InvalidParameter(_))
            ));
            assert!(mapping.get_cat("missing").is_none());
        }
        Ok(())
    }

    #[test]
    fn categorical_dictionary_growth_preserves_fitted_schema() -> Result<(), TransformError> {
        let dtype = native_dtypes().remove(0);
        let training = prepare(&[Column::new("x".into(), ["b", "d"]).cast(&dtype)?]);
        let fitted = Fitted::fit(CategoricalDefinition::new(None, None), &training)?;
        let original = indicators(&fitted.transform(&training)?)?;
        let input = [Column::new("x".into(), ["new", "b", "a"]).cast(&dtype)?];
        let prepared_input = prepare(&input);

        for _ in 0..2 {
            let output = indicators(&fitted.transform(&prepared_input)?)?;
            assert_eq!(output.get_column_names(), original.get_column_names());
            assert_output(
                &output,
                &[&[None, Some(true), None], &[None, Some(false), None]],
            );
            assert!(indicators(&fitted.transform(&training)?)?.equals_missing(&original));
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
            let fitted = Fitted::fit(CategoricalDefinition::new(None, None), &training)?;
            let input = prepare(&[Column::new("x".into(), ["a", "b"]).cast(&incompatible)?]);
            assert!(matches!(
                fitted.transform(&input),
                Err(TransformError::InputTypeMismatch { .. })
            ));
        }
        Ok(())
    }

    #[test]
    fn native_empty_and_all_null_training_preserve_prediction_height() -> Result<(), TransformError>
    {
        for dtype in native_dtypes() {
            for values in [vec![], vec![None::<&str>, None]] {
                let training = prepare(&[Column::new("x".into(), values).cast(&dtype)?]);
                let fitted = Fitted::fit(CategoricalDefinition::new(None, None), &training)?;
                let input =
                    prepare(&[Column::new("x".into(), [Some("a"), None, Some("b")]).cast(&dtype)?]);
                assert_eq!(indicators(&fitted.transform(&input)?)?.shape(), (3, 0));
            }
        }
        Ok(())
    }

    #[test]
    fn native_empty_and_all_null_predictions_preserve_fitted_schema() -> Result<(), TransformError>
    {
        for dtype in native_dtypes() {
            let training = prepare(&[Column::new("x".into(), ["b", "d"]).cast(&dtype)?]);
            let fitted = Fitted::fit(CategoricalDefinition::new(None, None), &training)?;
            let original = indicators(&fitted.transform(&training)?)?;
            for values in [vec![], vec![None::<&str>, None]] {
                let height = values.len();
                let input = prepare(&[Column::new("x".into(), values).cast(&dtype)?]);
                let output = indicators(&fitted.transform(&input)?)?;
                assert_eq!(output.shape(), (height, 2));
                assert_eq!(output.get_column_names(), original.get_column_names());
                for column in output.columns() {
                    assert_eq!(column.dtype(), &DataType::Boolean);
                    assert_eq!(column.null_count(), height);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn native_reference_only_encoding_preserves_prediction_height() -> Result<(), TransformError> {
        for dtype in native_dtypes() {
            let training = prepare(&[Column::new("x".into(), ["b", "b"]).cast(&dtype)?]);
            let reference = Scalar::from(PlSmallStr::from_static("b"));
            let fitted = Fitted::fit(
                CategoricalDefinition::new(
                    Some(LevelSelection::Omit(Levels::Scalar(reference))),
                    None,
                ),
                &training,
            )?;
            let input =
                prepare(&[Column::new("x".into(), [Some("b"), Some("a"), None]).cast(&dtype)?]);
            assert_eq!(indicators(&fitted.transform(&input)?)?.shape(), (3, 0));
        }
        Ok(())
    }

    #[test]
    fn reference_only_encoding_preserves_input_height() -> Result<(), TransformError> {
        let inputs = prepare(&[Column::new("group".into(), [1_i32, 1, 1])]);
        let definition = CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(1_i64)))),
            None,
        );
        let transform = definition.fit(&inputs)?;
        assert_eq!(
            indicators(&definition.transform(&transform, &inputs)?)?.shape(),
            (3, 0)
        );
        Ok(())
    }

    #[test]
    fn empty_fitted_levels_preserve_nonempty_input_height() -> Result<(), TransformError> {
        let inputs = [Column::new("group".into(), [7_i32, 8])];
        for training in [
            Column::new("group".into(), Vec::<i32>::new()),
            Column::new("group".into(), [None::<i32>, None]),
            Column::new("group".into(), [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
            Column::new("group".into(), [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]),
        ] {
            let inputs = prepare(&[inputs[0].cast(training.dtype())?]);
            let definition = CategoricalDefinition::new(None, None);
            let transform = definition.fit(&prepare(&[training]))?;
            assert_eq!(
                indicators(&definition.transform(&transform, &inputs)?)?.shape(),
                (2, 0)
            );
        }
        Ok(())
    }

    #[test]
    fn categorical_excludes_nonfinite_levels() -> Result<(), TransformError> {
        let input = Column::new(
            "group".into(),
            [
                Some(1.0_f64),
                Some(f64::NAN),
                Some(f64::INFINITY),
                Some(2.0),
                Some(f64::NEG_INFINITY),
                Some(1.0),
                None,
            ],
        );
        for dtype in [DataType::Float32, DataType::Float64] {
            let inputs = [input.cast(&dtype)?];
            let prepared_inputs = prepare(&inputs);
            let definition = CategoricalDefinition::new(None, None);
            let state = definition.fit(&prepared_inputs)?;
            let levels = state.levels.cast(&DataType::Float64)?;
            assert_eq!(
                levels.f64()?.iter().collect::<Vec<_>>(),
                vec![Some(1.0), Some(2.0)]
            );
            assert_eq!(state.levels.dtype(), &dtype);
            assert_output(
                &indicators(&definition.transform(&state, &prepared_inputs)?)?,
                &[
                    &[Some(true), None, None, Some(false), None, Some(true), None],
                    &[Some(false), None, None, Some(true), None, Some(false), None],
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn transform_enum_delegates_categorical_operations() -> Result<(), TransformError> {
        let input = [Column::new("group".into(), ["a", "b"])];
        let reference = Scalar::from(PlSmallStr::from_static("a"));
        let transform = Transform::C(Fit::Unfitted(CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(reference))),
            None,
        )));

        assert!(transform.expands());
        let arguments = input.clone().map(FactorData::from);
        assert!(matches!(
            transform.transform(&arguments.each_ref()),
            Err(crate::FitError::NotFitted)
        ));
        let (transform, _) = transform.fit(&arguments.each_ref())?;
        let output = transform.transform(&arguments.each_ref()).unwrap();
        let frame = transform
            .build(&arguments.each_ref(), output.codes())
            .unwrap();
        assert_output(&frame, &[&[Some(false), Some(true)]]);
        Ok(())
    }

    /// The labels of the kept columns of `fitted`, in column order
    fn labels(fitted: &Fitted<CategoricalDefinition, CategoricalState>) -> Vec<String> {
        fitted
            .state
            .kept
            .iter()
            .map(|(label, _)| CategoricalDefinition::level_name(label))
            .collect()
    }

    fn assert_output(actual: &DataFrame, expected: &[&[Option<bool>]]) {
        let height = expected.first().map_or(0, |column| column.len());
        assert_eq!(actual.shape(), (height, expected.len()));

        for (column, expected_values) in actual.columns().iter().zip(expected) {
            assert_eq!(column.dtype(), &DataType::Boolean);
            let values: Vec<_> = column
                .bool()
                .expect("Boolean output column")
                .iter()
                .collect();
            assert_eq!(
                values.as_slice(),
                *expected_values,
                "column {}",
                column.name()
            );
        }
    }

    #[test]
    fn categorical_requires_fit() {
        let reference = Scalar::from(PlSmallStr::from_static("missing"));
        let transform = Fit::Unfitted(CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(reference))),
            None,
        ));
        let input = prepare(&[Column::new("group".into(), ["a", "b"])]);

        assert!(matches!(
            transform.transform(&input),
            Err(crate::FitError::NotFitted)
        ));
        assert!(matches!(
            transform.fit(&input),
            Err(TransformError::InvalidParameter(_))
        ));
        assert!(matches!(
            transform.transform(&input),
            Err(crate::FitError::NotFitted)
        ));
    }

    #[test]
    fn categorical_definition_produces_independent_fits() -> Result<(), TransformError> {
        let definition = CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(
                PlSmallStr::from_static("a"),
            )))),
            None,
        );
        let first_input = prepare(&[Column::new("group".into(), ["a", "b"])]);
        let second_input = prepare(&[Column::new("group".into(), ["a", "c"])]);
        let input = [Column::new("group".into(), ["a", "b", "c"])];
        let prepared_input = prepare(&input);
        let first = definition.fit(&first_input)?;
        let second = definition.fit(&second_input)?;

        assert_output(
            &indicators(&definition.transform(&first, &prepared_input)?)?,
            &[&[Some(false), Some(true), None]],
        );
        assert_output(
            &indicators(&definition.transform(&second, &prepared_input)?)?,
            &[&[Some(false), None, Some(true)]],
        );

        Ok(())
    }

    #[test]
    fn categorical_failed_refit_preserves_fitted_levels() -> Result<(), TransformError> {
        let definition = CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(
                PlSmallStr::from_static("a"),
            )))),
            None,
        );
        let training = prepare(&[Column::new("group".into(), ["a", "b"])]);
        let invalid = prepare(&[Column::new("group".into(), ["b", "c"])]);
        let transform = Fit::Fitted(Fitted::fit(definition.clone(), &training)?);
        let original = indicators(&transform.transform(&training).unwrap())?;

        assert!(matches!(
            transform.fit(&invalid),
            Err(TransformError::InvalidParameter(_))
        ));
        assert!(indicators(&transform.transform(&training).unwrap())?.equals_missing(&original));
        assert_eq!(transform.definition(), &definition);
        Ok(())
    }

    #[test]
    fn categorical_preserves_fitted_order_and_schema() -> Result<(), TransformError> {
        // Exercise small sets and both sides of the eight-level lookup boundary.
        let levels = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
        for count in [3, 8, 9] {
            let mut values = vec![Some("a"), Some("b"), Some("a"), None];
            values.extend(levels[2..count].iter().copied().map(Some));
            let training = prepare(&[Column::new("group".into(), values)]);
            // Prediction omits fitted levels, but their columns must remain.
            let input = [Column::new(
                "group".into(),
                [Some("a"), Some("b"), Some("unseen"), None],
            )];
            let prepared_input = prepare(&input);
            let definition = CategoricalDefinition::new(None, None);
            let fitted = Fitted::fit(definition, &training)?;
            let output = indicators(&fitted.transform(&prepared_input)?)?;
            let mut expected = vec![
                [Some(true), Some(false), None, None],
                [Some(false), Some(true), None, None],
            ];
            expected.extend((2..count).map(|_| [Some(false), Some(false), None, None]));
            let expected = expected
                .iter()
                .map(|values| values.as_slice())
                .collect::<Vec<_>>();
            assert_output(&output, &expected);
            assert_eq!(labels(&fitted), levels[..count]);
        }
        Ok(())
    }

    #[test]
    fn categorical_omits_reference_and_preserves_nulls() -> Result<(), TransformError> {
        // Keep the same reference and unknown/null semantics for both lookups.
        let levels = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
        for count in [3, 8, 9] {
            let mut values = levels[..count]
                .iter()
                .copied()
                .map(Some)
                .collect::<Vec<_>>();
            values.push(None);
            let training = prepare(&[Column::new("group".into(), values)]);
            let input = [Column::new(
                "group".into(),
                [Some("a"), Some("b"), Some("c"), Some("unseen"), None],
            )];
            let prepared_input = prepare(&input);
            let reference = Scalar::from(PlSmallStr::from_static("a"));
            let fitted = Fitted::fit(
                CategoricalDefinition::new(
                    Some(LevelSelection::Omit(Levels::Scalar(reference))),
                    None,
                ),
                &training,
            )?;
            let output = indicators(&fitted.transform(&prepared_input)?)?;
            let mut expected = vec![
                [Some(false), Some(true), Some(false), None, None],
                [Some(false), Some(false), Some(true), None, None],
            ];
            expected
                .extend((3..count).map(|_| [Some(false), Some(false), Some(false), None, None]));
            let expected = expected
                .iter()
                .map(|values| values.as_slice())
                .collect::<Vec<_>>();
            assert_output(&output, &expected);
            assert_eq!(labels(&fitted), levels[1..count]);
        }
        Ok(())
    }

    #[test]
    fn categorical_keeps_only_listed_levels_and_preserves_nulls() -> Result<(), TransformError> {
        let training = prepare(&[Column::new("group".into(), ["a", "b", "c", "d"])]);
        let input = [Column::new(
            "group".into(),
            [
                Some("a"),
                Some("b"),
                Some("c"),
                Some("d"),
                Some("unseen"),
                None,
            ],
        )];
        let prepared_input = prepare(&input);
        let keep = Levels::List(vec![
            Scalar::from(PlSmallStr::from_static("d")),
            Scalar::from(PlSmallStr::from_static("b")),
        ]);
        let fitted = Fitted::fit(
            CategoricalDefinition::new(Some(LevelSelection::Keep(keep)), None),
            &training,
        )?;
        let output = indicators(&fitted.transform(&prepared_input)?)?;
        // Columns follow the fitted level order, not the order of `keep`
        assert_eq!(labels(&fitted), ["b", "d"]);
        assert_output(
            &output,
            &[
                &[
                    Some(false),
                    Some(true),
                    Some(false),
                    Some(false),
                    None,
                    None,
                ],
                &[
                    Some(false),
                    Some(false),
                    Some(false),
                    Some(true),
                    None,
                    None,
                ],
            ],
        );
        Ok(())
    }

    #[test]
    fn categorical_rejects_unobserved_kept_level() {
        let input = prepare(&[Column::new("group".into(), ["a", "b"])]);
        let keep = Levels::List(vec![
            Scalar::from(PlSmallStr::from_static("a")),
            Scalar::from(PlSmallStr::from_static("missing")),
        ]);
        let error = CategoricalDefinition::new(Some(LevelSelection::Keep(keep)), None)
            .fit(&input)
            .unwrap_err();

        assert!(matches!(error, TransformError::InvalidParameter(_)));
        assert_eq!(
            error.to_string(),
            "`keep` value 'missing' is not among the fitted levels"
        );
    }

    #[test]
    fn categorical_accepts_integer_reference_across_widths() -> Result<(), TransformError> {
        let inputs = [
            [Column::new("group".into(), [1_i32, 2, 1])],
            [Column::new("group".into(), [1_i64, 2, 1])],
            [Column::new("group".into(), [1_u32, 2, 1])],
            [Column::new("group".into(), [1_u64, 2, 1])],
        ];
        for input in inputs {
            let prepared_input = prepare(&input);
            let definition = CategoricalDefinition::new(
                Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(1_i64)))),
                None,
            );
            let transform = definition.fit(&prepared_input)?;
            assert_output(
                &indicators(&definition.transform(&transform, &prepared_input)?)?,
                &[&[Some(false), Some(true), Some(false)]],
            );
        }
        Ok(())
    }

    #[test]
    fn categorical_resolves_float_reference_to_column_precision() -> Result<(), TransformError> {
        let input = [Column::new("group".into(), [0.1_f32, 0.2, 0.1])];
        let prepared_input = prepare(&input);
        let definition = CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(0.1_f64)))),
            None,
        );
        let transform = definition.fit(&prepared_input)?;

        assert_output(
            &indicators(&definition.transform(&transform, &prepared_input)?)?,
            &[&[Some(false), Some(true), Some(false)]],
        );
        Ok(())
    }

    #[test]
    fn categorical_supports_boolean_reference() -> Result<(), TransformError> {
        let input = [Column::new("group".into(), [Some(true), Some(false), None])];
        let prepared_input = prepare(&input);
        let definition = CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(false)))),
            None,
        );
        let transform = definition.fit(&prepared_input)?;

        assert_output(
            &indicators(&definition.transform(&transform, &prepared_input)?)?,
            &[&[Some(true), Some(false), None]],
        );
        Ok(())
    }

    #[test]
    fn categorical_rejects_missing_reference() {
        let input = prepare(&[Column::new("group".into(), ["a", "b"])]);
        let reference = Scalar::from(PlSmallStr::from_static("missing"));
        let definition =
            CategoricalDefinition::new(Some(LevelSelection::Omit(Levels::Scalar(reference))), None);

        assert!(matches!(
            definition.fit(&input),
            Err(TransformError::InvalidParameter(_))
        ));
    }

    #[test]
    fn categorical_rejects_reference_type_changes() {
        let cases = [
            (
                Scalar::from(1_i64),
                [Column::new("group".into(), [1.0_f64])],
            ),
            (
                Scalar::from(1.0_f64),
                [Column::new("group".into(), [1_i32])],
            ),
            (Scalar::from(true), [Column::new("group".into(), [1_i32])]),
            (Scalar::from(1_i64), [Column::new("group".into(), [true])]),
            (
                Scalar::from(PlSmallStr::from_static("1")),
                [Column::new("group".into(), [1_i32])],
            ),
        ];

        for (reference, input) in cases {
            let prepared_input = prepare(&input);
            let definition = CategoricalDefinition::new(
                Some(LevelSelection::Omit(Levels::Scalar(reference))),
                None,
            );
            assert!(matches!(
                definition.fit(&prepared_input),
                Err(TransformError::InvalidParameter(_))
            ));
        }
    }

    #[test]
    fn categorical_rejects_out_of_range_integer_reference() {
        let cases = [
            (
                Scalar::from(-1_i64),
                [Column::new("group".into(), [0_u32, 1])],
            ),
            (
                Scalar::from(i64::MAX),
                [Column::new("group".into(), [0_i32, 1])],
            ),
        ];

        for (reference, input) in cases {
            let prepared_input = prepare(&input);
            let definition = CategoricalDefinition::new(
                Some(LevelSelection::Omit(Levels::Scalar(reference))),
                None,
            );
            assert!(matches!(
                definition.fit(&prepared_input),
                Err(TransformError::Polars(_))
            ));
        }
    }

    #[test]
    fn categorical_rejects_nonfinite_float_reference() {
        let input = prepare(&[Column::new("group".into(), [0.1_f32, 0.2])]);

        for reference in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
            let definition = CategoricalDefinition::new(
                Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(
                    reference,
                )))),
                None,
            );
            assert!(matches!(
                definition.fit(&input),
                Err(TransformError::InvalidParameter(_))
            ));
        }
    }

    #[test]
    fn categorical_rejects_changed_input_dtype() -> Result<(), TransformError> {
        let training = prepare(&[Column::new("group".into(), [1_i32, 2])]);
        let input = prepare(&[Column::new("group".into(), [1_i64, 2])]);

        for reference in [None, Some(Scalar::from(1_i64))] {
            let definition = CategoricalDefinition::new(
                reference.map(|reference| LevelSelection::Omit(Levels::Scalar(reference))),
                None,
            );
            let transform = definition.fit(&training)?;
            let Err(error @ TransformError::InputTypeMismatch { .. }) =
                definition.validate(&transform, &input)
            else {
                panic!("expected InputTypeMismatch");
            };
            assert_eq!(
                error.to_string(),
                format!(
                    "input `group`: expected {}, received {}",
                    DataType::Int32,
                    DataType::Int64,
                ),
            );
        }
        Ok(())
    }

    #[test]
    fn categorical_refit_replaces_fitted_levels() -> Result<(), TransformError> {
        let first = prepare(&[Column::new("group".into(), ["a", "b"])]);
        let second = prepare(&[Column::new("group".into(), ["b", "c"])]);
        let input = [Column::new("group".into(), ["a", "b", "c"])];
        let prepared_input = prepare(&input);
        let definition = CategoricalDefinition::new(None, None);
        let original = Fit::Fitted(Fitted::fit(definition, &first)?);
        let original_output = indicators(&original.transform(&prepared_input).unwrap())?;
        let transform = original.fit(&second)?;
        assert!(
            indicators(&original.transform(&prepared_input).unwrap())?
                .equals_missing(&original_output)
        );

        let Fit::Fitted(transform) = transform else {
            panic!("expected a fitted categorical operation");
        };

        assert_output(
            &indicators(&transform.transform(&prepared_input)?)?,
            &[
                &[None, Some(true), Some(false)],
                &[None, Some(false), Some(true)],
            ],
        );
        Ok(())
    }

    fn text(value: &'static str) -> Scalar {
        Scalar::from(PlSmallStr::from_static(value))
    }

    #[test]
    fn categorical_bins_merge_levels_at_their_smallest_member() -> Result<(), TransformError> {
        let training = prepare(&[Column::new("group".into(), ["a", "b", "c", "d"])]);
        let input = [Column::new(
            "group".into(),
            [
                Some("a"),
                Some("b"),
                Some("c"),
                Some("d"),
                Some("unseen"),
                None,
            ],
        )];
        let bins = vec![
            // A level repeated within a bin is tolerated
            (
                PlSmallStr::from_static("db"),
                Levels::List(vec![text("d"), text("b"), text("d")]),
            ),
            // A single-member bin renames its level
            (PlSmallStr::from_static("x"), Levels::Scalar(text("c"))),
        ];
        let fitted = Fitted::fit(CategoricalDefinition::new(None, Some(bins)), &training)?;
        let output = indicators(&fitted.transform(&prepare(&input))?)?;

        assert_eq!(labels(&fitted), ["a", "db", "x"]);
        assert_output(
            &output,
            &[
                &[
                    Some(true),
                    Some(false),
                    Some(false),
                    Some(false),
                    None,
                    None,
                ],
                &[Some(false), Some(true), Some(false), Some(true), None, None],
                &[
                    Some(false),
                    Some(false),
                    Some(true),
                    Some(false),
                    None,
                    None,
                ],
            ],
        );
        Ok(())
    }

    #[test]
    fn categorical_selections_name_bins_and_unbinned_levels() -> Result<(), TransformError> {
        let training = prepare(&[Column::new("group".into(), ["a", "b", "c", "d"])]);
        // A bin named after one of its members, as fixest names unnamed bins
        let bins = || {
            Some(vec![(
                PlSmallStr::from_static("a"),
                Levels::List(vec![text("a"), text("b")]),
            )])
        };
        for (selection, expected) in [
            (LevelSelection::Omit(Levels::Scalar(text("a"))), ["c", "d"]),
            (
                LevelSelection::Keep(Levels::List(vec![text("c"), text("a")])),
                ["a", "c"],
            ),
        ] {
            let fitted = Fitted::fit(
                CategoricalDefinition::new(Some(selection), bins()),
                &training,
            )?;
            assert_eq!(labels(&fitted), expected);
        }

        // Bins covering every level leave a single column
        let all = vec![(
            PlSmallStr::from_static("all"),
            Levels::List(vec![text("a"), text("b"), text("c"), text("d")]),
        )];
        let fitted = Fitted::fit(CategoricalDefinition::new(None, Some(all)), &training)?;
        assert_eq!(indicators(&fitted.transform(&training)?)?.width(), 1);
        Ok(())
    }

    #[test]
    fn categorical_bins_on_numeric_levels_are_named_by_string() -> Result<(), TransformError> {
        let training = prepare(&[Column::new("x".into(), [1_i64, 2, 3])]);
        let bins = || {
            Some(vec![(
                PlSmallStr::from_static("1"),
                Levels::List(vec![Scalar::from(1_i64), Scalar::from(2_i64)]),
            )])
        };

        let named = Fitted::fit(
            CategoricalDefinition::new(
                Some(LevelSelection::Omit(Levels::Scalar(text("1")))),
                bins(),
            ),
            &training,
        )?;
        assert_eq!(labels(&named), ["3"]);

        let error = CategoricalDefinition::new(
            Some(LevelSelection::Omit(Levels::Scalar(Scalar::from(1_i64)))),
            bins(),
        )
        .fit(&training)
        .unwrap_err();
        assert_eq!(error.to_string(), "`omit` value 1 is merged into bin '1'");
        Ok(())
    }

    #[test]
    fn categorical_rejects_invalid_bins() {
        let input = prepare(&[Column::new("group".into(), ["a", "b", "c"])]);
        let bin = |name, members: &[&'static str]| {
            (
                PlSmallStr::from_static(name),
                Levels::List(members.iter().copied().map(text).collect()),
            )
        };
        for (bins, selection, message) in [
            (
                vec![bin("ab", &["a", "missing"])],
                None,
                "`bin` value 'missing' is not among the fitted levels",
            ),
            (
                vec![bin("ab", &["a", "b"]), bin("bc", &["b", "c"])],
                None,
                "level 'b' is in bins 'ab' and 'bc'",
            ),
            (
                vec![bin("c", &["a", "b"])],
                None,
                "bin 'c' has the same name as an unbinned level",
            ),
            (
                vec![bin("ab", &["a", "b"])],
                Some(LevelSelection::Keep(Levels::Scalar(text("b")))),
                "`keep` value 'b' is merged into bin 'ab'",
            ),
        ] {
            let error = CategoricalDefinition::new(selection, Some(bins))
                .fit(&input)
                .unwrap_err();
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn categorical_levels_set_the_order_and_the_reference() {
        let input = prepare(&[Column::new("group".into(), [3, 1, 2])]);
        let fit = |levels: &[i64]| {
            let levels = levels.iter().copied().map(Scalar::from).collect();
            CategoricalDefinition::new(Some(LevelSelection::Order(levels)), None).fit(&input)
        };

        // The input has no level 4
        let state = fit(&[4, 2, 3, 1]).unwrap();
        assert_eq!(state.reference(), 1);
        let expected = [2, 3, 1].map(|level: i32| ComponentKey::Scalar(Scalar::from(level)));
        assert_eq!(state.components(), expected);

        let error = fit(&[2, 3]).unwrap_err().to_string();
        assert_eq!(error, "`levels` does not list 1");
        let error = fit(&[2, 3, 1, 2]).unwrap_err().to_string();
        assert_eq!(error, "`levels` lists 2 twice");
        let error = fit(&[4, 4, 2, 3, 1]).unwrap_err().to_string();
        assert_eq!(error, "`levels` lists 4 twice");

        // An enum has no label 'c'
        let enumeration =
            DataType::from_frozen_categories(FrozenCategories::new(["a", "b"]).unwrap());
        let strings = Column::new("group".into(), ["a", "b"]);
        let input = prepare(&[strings.cast(&enumeration).unwrap()]);
        let fit = |levels: &[&'static str]| {
            let levels = levels.iter().copied().map(text).collect();
            CategoricalDefinition::new(Some(LevelSelection::Order(levels)), None).fit(&input)
        };
        assert_eq!(fit(&["c", "b", "a"]).unwrap().reference(), 1);
        let error = fit(&["c", "c", "b", "a"]).unwrap_err().to_string();
        assert_eq!(error, "`levels` lists 'c' twice");
    }

    #[test]
    fn categorical_reference_is_an_unbinned_level_or_bin() {
        let input = prepare(&[Column::new("group".into(), ["a", "b", "c", "d"])]);
        let bins = vec![(
            PlSmallStr::from_static("bc"),
            Levels::List(vec![text("c"), text("b")]),
        )];
        let fit = |reference| {
            let selection = LevelSelection::Reference(text(reference));
            CategoricalDefinition::new(Some(selection), Some(bins.clone())).fit(&input)
        };

        for (reference, expected) in [("a", 0), ("bc", 1), ("d", 3)] {
            let state = fit(reference).unwrap();
            assert_eq!(state.reference(), expected);
            assert_eq!(state.components().len(), 3);
        }
        for (reference, message) in [
            (
                "missing",
                "`ref` value 'missing' is not among the fitted levels",
            ),
            ("b", "`ref` value 'b' is merged into bin 'bc'"),
        ] {
            assert_eq!(fit(reference).unwrap_err().to_string(), message);
        }
    }
}
