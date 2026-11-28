mod rank;

use std::collections::BTreeSet;

use polars::prelude::PlSmallStr;

use crate::formula::{ComponentKey, Factor, FittedTerm, FormulaColumn};
use crate::selection::rank::{Function, greedy_basis};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnSelection {
    /// Every candidate column
    All,
    /// Selection of linearly independent columns
    FullRank,
}

impl ColumnSelection {
    pub(crate) fn select(&self, candidates: &[&FittedTerm]) -> BTreeSet<PlSmallStr> {
        let columns = candidates.iter().flat_map(|term| term.columns());
        match self {
            Self::All => columns.map(|column| column.data().name().clone()).collect(),
            Self::FullRank => full_rank(columns),
        }
    }
}

fn full_rank<'a>(columns: impl Iterator<Item = FormulaColumn<'a>>) -> BTreeSet<PlSmallStr> {
    let mut variables = Variables::default();
    let mut candidates = columns
        .enumerate()
        .map(|(position, column)| {
            let (function, first_levels) = variables.function(column);
            let term = column.term();
            let priority = (
                term.factors().count(),
                term.render(),
                first_levels,
                position,
            );
            (priority, column.data().name(), function)
        })
        .collect::<Vec<_>>();
    candidates.sort_unstable_by(|(left, ..), (right, ..)| left.cmp(right));
    let (names, functions): (Vec<_>, Vec<_>) = candidates
        .into_iter()
        .map(|(_, name, function)| (name, function))
        .unzip();
    greedy_basis(&functions)
        .into_iter()
        .map(|index| names[index].clone())
        .collect()
}

#[derive(Default)]
struct Variables<'a> {
    categorical: Vec<&'a Factor>,
    opaque: Vec<(&'a Factor, &'a ComponentKey)>,
}

impl<'a> Variables<'a> {
    fn function(&mut self, column: FormulaColumn<'a>) -> (Function, usize) {
        let mut function = Function::one();
        let mut first_levels = 0;
        for (factor, key, column_position) in column.contributions_with_positions() {
            let factor_function = match factor.as_categorical() {
                Some((input, state)) => {
                    let levels = state.column_levels(column_position);
                    first_levels += usize::from(levels.contains(&0));
                    let variable = position(&mut self.categorical, input);
                    Function::levels(variable, state.level_count(), levels)
                }
                None => Function::unknown(position(&mut self.opaque, (factor, key))),
            };
            function = &function * &factor_function;
        }
        (function, first_levels)
    }
}

/// The position of `item` in `items`, after appending it if it isn't there
fn position<T: PartialEq>(items: &mut Vec<T>, item: T) -> usize {
    items
        .iter()
        .position(|existing| *existing == item)
        .unwrap_or_else(|| {
            items.push(item);
            items.len() - 1
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FittedFormula, Role};

    /// The independent columns of `source` fitted with `selection`, which transform reproduces
    fn columns(source: &str, selection: ColumnSelection) -> Vec<String> {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "a" => ["p", "p", "q", "q", "r", "r"],
            "b" => ["u", "v", "u", "v", "u", "v"],
            "x" => [1.0, 4.0, 2.0, 8.0, 5.0, 7.0],
        )
        .unwrap();
        let names = |model: &FittedFormula| {
            let frame = model.expression(Role::Independent).unwrap().frame();
            frame
                .get_column_names()
                .into_iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>()
        };
        let models = crate::parse(source).unwrap().fit(&data, selection).unwrap();
        let model = models.iter().next().unwrap();
        let fitted = names(model);
        assert_eq!(names(&model.transform(&data).unwrap()), fitted, "{source}");
        fitted
    }

    #[test]
    fn all_keeps_every_candidate() {
        assert_eq!(
            columns("y ~ C(a)", ColumnSelection::All),
            ["1", "C(a)[`p`]", "C(a)[`q`]", "C(a)[`r`]"]
        );
    }

    #[test]
    fn full_rank_keeps_independent_columns() {
        for (source, expected) in [
            ("y ~ C(a)", &["1", "C(a)[`q`]", "C(a)[`r`]"][..]),
            ("y ~ C(a) - 1", &["C(a)[`p`]", "C(a)[`q`]", "C(a)[`r`]"]),
            (
                "y ~ C(a) + C(b)",
                &["1", "C(a)[`q`]", "C(a)[`r`]", "C(b)[`v`]"],
            ),
            // `C(a)` and `C(a, omit='p')` share the variable `a`
            (
                "y ~ C(a) + C(a, omit='p') - 1",
                &["C(a)[`p`]", "C(a)[`q`]", "C(a)[`r`]"],
            ),
            ("y ~ x + x:C(a)", &["1", "x", "C(a)[`q`]:x", "C(a)[`r`]:x"]),
            ("y ~ x + log(x)", &["1", "x", "log(x)"]),
            (
                "y ~ C(a):C(b)",
                &[
                    "1",
                    "C(a)[`p`]:C(b)[`v`]",
                    "C(a)[`q`]:C(b)[`u`]",
                    "C(a)[`q`]:C(b)[`v`]",
                    "C(a)[`r`]:C(b)[`u`]",
                    "C(a)[`r`]:C(b)[`v`]",
                ],
            ),
            // Main effects come before the interaction, whatever the written order
            (
                "y ~ C(a):C(b) + C(a) + C(b)",
                &[
                    "1",
                    "C(a)[`q`]:C(b)[`v`]",
                    "C(a)[`r`]:C(b)[`v`]",
                    "C(a)[`q`]",
                    "C(a)[`r`]",
                    "C(b)[`v`]",
                ],
            ),
        ] {
            assert_eq!(
                columns(source, ColumnSelection::FullRank),
                expected,
                "{source}"
            );
        }
    }
}
