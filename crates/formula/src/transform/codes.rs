use polars::prelude::{
    BooleanChunked, Column, DataFrame, DataType, IntoColumn, IntoLazy, JoinType, MaintainOrderJoin,
    NULL, PlSmallStr, PolarsResult, Scalar, Series, UniqueKeepStrategy, all_horizontal, col,
    dtype_cols, lit, when,
};
use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::MutableBitmap;
use polars_arrow::datatypes::ArrowDataType;

/// The column of a mapping frame that holds each tuple's code
pub(super) const CODE_COLUMN: &str = "__code";

/// Numbers the distinct tuples of values in `frame`
///
/// The result has one row per tuple: `frame`'s columns, and the tuple's code in `CODE_COLUMN`.
/// Tuples containing a null or a nonfinite float are omitted.
pub(super) fn tuple_codes(frame: &DataFrame) -> PolarsResult<DataFrame> {
    // Prevent encoding nonfinite floats as a category
    let finite = dtype_cols([DataType::Float32, DataType::Float64])
        .as_selector()
        .as_expr()
        .is_finite();
    frame
        .clone()
        .lazy()
        .drop_nulls(None)
        .filter(all_horizontal([finite])?)
        .unique_stable(None, UniqueKeepStrategy::First)
        .with_row_index(CODE_COLUMN, None)
        .with_columns([col(CODE_COLUMN).strict_cast(DataType::UInt32)])
        .collect()
}

pub(super) fn map_codes(frame: &DataFrame, mapping: &DataFrame) -> PolarsResult<Column> {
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

    /// Builds indicator columns while skipping `None` slots.
    pub(super) fn indicators(
        &self,
        columns: impl IntoIterator<Item = Option<PlSmallStr>>,
    ) -> PolarsResult<DataFrame> {
        let mut names = Vec::new();
        let mut bitmap_indices = vec![None; self.kept as usize];
        for (code, name) in columns.into_iter().enumerate() {
            if let Some(name) = name {
                bitmap_indices[code] = Some(names.len());
                names.push(name);
            }
        }
        if names.is_empty() {
            return Ok(DataFrame::empty_with_height(self.codes.len()));
        }

        let codes = self.codes.as_materialized_series().u32()?;
        let mut bitmaps = vec![MutableBitmap::from_len_zeroed(codes.len()); names.len()];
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
            .zip(names)
            .map(|(bitmap, name)| {
                let array =
                    BooleanArray::new(ArrowDataType::Boolean, bitmap.into(), validity.clone());
                BooleanChunked::with_chunk(name, array).into_column()
            })
            .collect();
        DataFrame::new(codes.len(), indicators)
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
    use super::*;
    use polars::prelude::NamedFrom;
    use polars_arrow::bitmap::Bitmap;

    #[test]
    fn indicators_mark_kept_codes_and_leave_omitted_codes_false() {
        let input = Column::new("x".into(), [Some("a"), Some("b"), Some("c"), None]);
        let levels = Series::new("x".into(), ["a", "b", "c"]);
        let kept: [&[usize]; 2] = [&[0], &[1]];
        let omitted: [&[usize]; 1] = [&[2]];
        let codes = Codes::new(&input, &levels, kept.into_iter(), omitted.into_iter()).unwrap();
        let indicators = codes
            .indicators(["a", "b"].map(|name| Some(name.into())))
            .unwrap();
        assert_eq!(codes.kept(), 2);
        assert_eq!(codes.count(), 3);
        let expected = polars::df!(
            "a" => [Some(true), Some(false), Some(false), None],
            "b" => [Some(false), Some(true), Some(false), None],
        )
        .unwrap();
        assert_eq!(indicators.width(), 2);
        assert!(indicators.equals_missing(&expected));

        let selected = codes.indicators([None, Some("b".into())]).unwrap();
        assert!(selected.equals_missing(&expected.select(["b"]).unwrap()));
        assert_eq!(codes.indicators([None, None]).unwrap().shape(), (4, 0));
    }

    #[test]
    fn map_codes_are_null_where_a_key_is_null() {
        let mapping = polars::df!("x" => [1_i64, 2, 3], CODE_COLUMN => [0_u32, 1, 2]).unwrap();
        // `x` is null in the second and fourth rows, where the values under the nulls are levels, and
        // the fifth row's 4 isn't a level
        let x = Series::new("x".into(), [1_i64, 2, 3, 3, 4])
            .with_validity(Some(Bitmap::from([true, false, true, false, true])));
        let codes = map_codes(&x.into_frame(), &mapping).unwrap();
        assert_eq!(
            codes.u32().unwrap().iter().collect::<Vec<_>>(),
            [Some(0), None, Some(2), None, None]
        );
    }

    #[test]
    fn indicators_follow_rows_across_chunks() {
        let mut codes = Series::new("codes".into(), [Some(0_u32), None]);
        codes
            .append(&Series::new("codes".into(), [Some(1_u32), Some(2)]))
            .unwrap();
        assert_eq!(codes.n_chunks(), 2);
        let codes = Codes {
            codes: codes.into_column(),
            kept: 2,
            count: 3,
        };
        let indicators = codes
            .indicators(["a", "b"].map(|name| Some(name.into())))
            .unwrap();
        let expected = polars::df!(
            "a" => [Some(true), None, Some(false), Some(false)],
            "b" => [Some(false), None, Some(true), Some(false)],
        )
        .unwrap();
        assert!(indicators.equals_missing(&expected));
    }
}
