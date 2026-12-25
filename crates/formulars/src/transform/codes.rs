use super::TransformError;
use super::input::output_column_name;
use polars::prelude::{
    BooleanChunked, Column, DataFrame, DataType, IntoColumn, IntoLazy, JoinType, MaintainOrderJoin,
    NULL, NamedFrom, PolarsResult, Scalar, Series, UniqueKeepStrategy, all_horizontal, col,
    dtype_cols, lit, when,
};
use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::MutableBitmap;
use polars_arrow::datatypes::ArrowDataType;
use std::collections::BTreeSet;

/// The column of a mapping frame that holds each tuple's code
pub(super) const CODE_COLUMN: &str = "__code";

/// Numbers the distinct tuples of values in `frame`
///
/// The result has one row per tuple: `frame`'s columns, and the tuple's code in `CODE_COLUMN`.
/// Tuples containing a null or NaN are omitted.
pub(super) fn tuple_codes(frame: &DataFrame) -> PolarsResult<DataFrame> {
    let tuples = if let [input] = frame.columns()
        && (input.dtype().is_categorical() || input.dtype().is_enum())
    {
        input.drop_nulls().unique_stable()?.into_frame().lazy()
    } else {
        // Prevent encoding NaN as a category
        let not_nan = dtype_cols([DataType::Float32, DataType::Float64])
            .as_selector()
            .as_expr()
            .is_not_nan();
        frame
            .clone()
            .lazy()
            .drop_nulls(None)
            .filter(all_horizontal([not_nan])?)
            .unique_stable(None, UniqueKeepStrategy::First)
    };
    tuples
        .with_row_index(CODE_COLUMN, None)
        .with_columns([col(CODE_COLUMN).strict_cast(DataType::UInt32)])
        .collect()
}

pub(super) fn map_codes(frame: &DataFrame, mapping: &DataFrame) -> PolarsResult<Column> {
    if let [input] = frame.columns()
        && (input.dtype().is_categorical() || input.dtype().is_enum())
        && let levels = mapping.column(input.name())?
        && levels.dtype() == input.dtype()
    {
        let codes = mapping.column(CODE_COLUMN)?;
        // Each level's internal code is indexed by its physical code
        let mut table = vec![None; input.dtype().cat_mapping()?.num_cats_upper_bound()];
        let physical_levels = levels.to_physical_repr().cast(&DataType::UInt32)?;
        for (level, code) in physical_levels
            .u32()?
            .into_no_null_iter()
            .zip(codes.u32()?.iter())
        {
            table[level as usize] = code;
        }
        let physical_input = input.to_physical_repr().cast(&DataType::UInt32)?;
        let codes = Series::new(CODE_COLUMN.into(), table).take(physical_input.u32()?)?;
        return Ok(codes.into_column());
    }

    // A join is slower when a column contains nulls; join on columns without nulls and use
    // the validity mask to nullify later which works because it's an n:1 left join
    let validity = frame
        .columns()
        .iter()
        .filter_map(Column::rechunk_validity)
        .reduce(|left, right| &left & &right);
    let frame = match validity {
        None => frame.clone(),
        Some(_) => {
            let columns = frame
                .columns()
                .iter()
                .map(|column| {
                    column
                        .as_materialized_series()
                        .with_validity(None)
                        .into_column()
                })
                .collect();
            DataFrame::new(frame.height(), columns)?
        }
    };
    let keys = frame
        .columns()
        .iter()
        .map(|column| col(column.name().clone()))
        .collect::<Vec<_>>();
    let codes = frame
        .lazy()
        .join_builder()
        .with(mapping.clone().lazy())
        .how(JoinType::Left)
        .on(keys)
        .join_nulls(false)
        .maintain_order(MaintainOrderJoin::Left)
        .finish()
        .select([col(CODE_COLUMN)])
        .collect()?;
    let codes = codes.column(CODE_COLUMN)?;
    let Some(validity) = validity else {
        return Ok(codes.clone());
    };
    // A code is also null where the join found no level
    let validity = match codes.rechunk_validity() {
        Some(found) => &found & &validity,
        None => validity,
    };
    Ok(codes
        .as_materialized_series()
        .with_validity(Some(validity))
        .into_column())
}

/// The position of the column among `columns` that holds each of `level_count` levels
///
/// Each column lists the positions of the levels it holds.
pub(super) fn level_columns<'a>(
    columns: impl IntoIterator<Item = &'a [usize]>,
    level_count: usize,
) -> Vec<usize> {
    let mut level_columns = vec![0; level_count];
    for (column, levels) in columns.into_iter().enumerate() {
        for &level in levels {
            level_columns[level] = column;
        }
    }
    level_columns
}

pub(super) fn fitted_levels(levels: &Series) -> PolarsResult<Vec<Scalar>> {
    (0..levels.len())
        .map(|index| {
            Ok(Scalar::new(
                levels.dtype().clone(),
                levels.get(index)?.into_static(),
            ))
        })
        .collect()
}

/// Each row's code from a categorical transform, and the number of kept and omitted codes
///
/// Codes `0..k` have indicator columns, where `k` is the number of kept codes, and the remaining
/// codes up to `count()` were omitted. A row whose code was omitted is false in every indicator
/// column, and a row whose code is null is null in every indicator column.
#[derive(Clone, Debug)]
pub(crate) struct Codes {
    pub(super) codes: Column,
    pub(super) kept: u32,
    pub(super) count: u32,
}

impl Codes {
    /// Each row's code: the position of the column that holds the row's value among the `kept`
    /// columns followed by the `omitted` columns
    ///
    /// Each column lists the positions in `levels` of the values it holds. A null, or a value
    /// that isn't one of `levels`, has a null code.
    pub(super) fn new<'a>(
        input: &Column,
        levels: &Series,
        kept: impl ExactSizeIterator<Item = &'a [usize]>,
        omitted: impl ExactSizeIterator<Item = &'a [usize]>,
    ) -> PolarsResult<Self> {
        let kept_count = kept.len() as u32;
        let count = kept_count + omitted.len() as u32;
        // Chaining numbers the kept columns before the omitted ones, so a kept column's code is its
        // position among the kept columns
        let level_codes = level_columns(kept.chain(omitted), levels.len())
            .into_iter()
            .map(|column| column as u32)
            .collect::<Vec<_>>();
        // For a small number of levels comparing each row with each level is cheaper than a join's
        // single hash lookup per row; there's no hard evidence for choosing 8
        let codes = if level_codes.len() <= 8 {
            let argument = col(input.name().clone());
            let expression = fitted_levels(levels)?
                .into_iter()
                .zip(&level_codes)
                .rev()
                .fold(
                    lit(NULL).cast(DataType::UInt32),
                    |otherwise, (level, code)| {
                        when(argument.clone().eq(lit(level)))
                            .then(lit(*code))
                            .otherwise(otherwise)
                    },
                );
            let frame = input
                .clone()
                .into_frame()
                .lazy()
                .with_column(expression.alias(CODE_COLUMN))
                .collect()?;
            frame.column(CODE_COLUMN)?.clone()
        } else {
            let mapping = DataFrame::new(
                levels.len(),
                vec![
                    levels.clone().with_name(input.name().clone()).into_column(),
                    Column::new(CODE_COLUMN.into(), level_codes),
                ],
            )?;
            map_codes(&input.clone().into_frame(), &mapping)?
        };
        Ok(Self {
            codes,
            kept: kept_count,
            count,
        })
    }

    /// Builds the indicators in `columns`
    pub(crate) fn indicators(
        &self,
        columns: &BTreeSet<usize>,
    ) -> Result<DataFrame, TransformError> {
        if columns.is_empty() {
            return Ok(DataFrame::empty_with_height(self.codes.len()));
        }
        let mut bitmap_indices = vec![None; self.kept as usize];
        for (index, &code) in columns.iter().enumerate() {
            bitmap_indices[code] = Some(index);
        }

        let codes = self.codes.as_materialized_series().u32()?;
        let mut bitmaps = vec![MutableBitmap::from_len_zeroed(codes.len()); columns.len()];
        let values = codes
            .downcast_iter()
            .flat_map(|array| array.values().iter());
        for (row, &code) in values.enumerate() {
            if let Some(index) = bitmap_indices.get(code as usize).copied().flatten() {
                bitmaps[index].set(row, true);
            }
        }
        // The row-wise validity mask can be shared across all indicator columns
        let validity = codes.rechunk_validity();
        let indicators = bitmaps
            .into_iter()
            .zip(columns)
            .map(|(bitmap, &code)| {
                let array =
                    BooleanArray::new(ArrowDataType::Boolean, bitmap.into(), validity.clone());
                BooleanChunked::with_chunk(output_column_name(code), array).into_column()
            })
            .collect();
        Ok(DataFrame::new(codes.len(), indicators)?)
    }

    pub(crate) fn codes(&self) -> &Column {
        &self.codes
    }

    pub(crate) fn kept(&self) -> u32 {
        self.kept
    }

    pub(crate) fn count(&self) -> u32 {
        self.count
    }
}

#[cfg(test)]
mod tests {
    use crate::ColumnSelection;
    use polars::prelude::{DataFrame, df};

    /// The columns of `source` for `input`, after fitting it on `training`
    fn indicators(source: &str, training: &DataFrame, input: &DataFrame) -> Vec<Vec<Option<bool>>> {
        let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
        let models = models.fit(training, ColumnSelection::All).unwrap();
        let models = models.transform(input).unwrap();
        let frame = models.iter().next().unwrap().frame().unwrap();
        let columns = frame.columns().iter();
        columns
            .map(|column| column.bool().unwrap().iter().collect())
            .collect()
    }

    #[test]
    fn omitted_levels_are_false_and_unseen_ones_missing_for_any_number_of_levels() {
        let labels = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
        let input = df!("x" => [Some("h"), Some("unseen"), None, Some("a")]).unwrap();
        // Up to 8 levels are compared with each row, and more are joined
        for count in [8, 9] {
            let training = df!("x" => &labels[..count]).unwrap();
            let columns = indicators("C(x, omit='a')", &training, &input);
            assert_eq!(columns.len(), count - 1);
            assert_eq!(columns[0], [Some(false), None, None, Some(false)]);
            assert_eq!(columns[6], [Some(true), None, None, Some(false)]);
        }
    }

    #[test]
    fn dropped_columns_leave_the_others_unchanged() {
        let data = df!("x" => ["a", "b", "c"]).unwrap();
        let models = crate::parse("0 ~ C(x)").unwrap();
        let models = models.fit(&data, ColumnSelection::FullRank).unwrap();
        assert_eq!(
            models.iter().next().unwrap().frame().unwrap(),
            df!(
                "1" => [1.0; 3],
                "C(x)[`b`]" => [false, true, false],
                "C(x)[`c`]" => [false, false, true],
            )
            .unwrap()
        );
    }

    #[test]
    fn columns_follow_the_rows_across_chunks() {
        let data = df!("x" => [1, 2]).unwrap();
        let chunked = data.vstack(&df!("x" => [None, Some(1)]).unwrap()).unwrap();
        assert_eq!(
            indicators("C(x)", &chunked, &chunked),
            [
                [Some(true), Some(false), None, Some(true)],
                [Some(false), Some(true), None, Some(false)],
            ]
        );
    }
}
