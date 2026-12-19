mod rank;

use std::collections::BTreeSet;

use polars::prelude::PlSmallStr;

use crate::formula::{ColumnMetadata, ComponentKey, Factor, FixedEffect, Term};
use crate::selection::rank::{Absorbed, Function, greedy_basis};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnSelection {
    /// Every candidate column
    All,
    /// Selection of linearly independent columns
    FullRank,
}

impl ColumnSelection {
    /// The names of the columns to keep, and of those to drop only because of the fixed effects
    pub(crate) fn select<'a>(
        &self,
        columns: impl Iterator<Item = (&'a Term, &'a ColumnMetadata)>,
        fixed_effects: &[FixedEffect],
    ) -> (BTreeSet<PlSmallStr>, BTreeSet<PlSmallStr>) {
        match self {
            Self::All => (
                columns.map(|(_, metadata)| metadata.name.clone()).collect(),
                BTreeSet::new(),
            ),
            Self::FullRank => full_rank(columns, fixed_effects),
        }
    }
}

fn full_rank<'a>(
    columns: impl Iterator<Item = (&'a Term, &'a ColumnMetadata)>,
    fixed_effects: &[FixedEffect],
) -> (BTreeSet<PlSmallStr>, BTreeSet<PlSmallStr>) {
    let mut variables = Variables::default();
    let mut candidates = columns
        .enumerate()
        .map(|(position, (term, metadata))| {
            let (function, reference_levels) = variables.function(metadata);
            let priority = (
                term.factors().len(),
                term.render(),
                reference_levels,
                position,
            );
            (priority, &metadata.name, function)
        })
        .collect::<Vec<_>>();
    candidates.sort_unstable_by(|(left, ..), (right, ..)| left.cmp(right));
    let absorbed = fixed_effects
        .iter()
        .map(|effect| variables.absorbed(effect))
        .collect::<Vec<_>>();
    let (names, functions): (Vec<_>, Vec<_>) = candidates
        .into_iter()
        .map(|(_, name, function)| (name, function))
        .unzip();
    let select = |effects: &[Absorbed]| {
        greedy_basis(&functions, effects)
            .into_iter()
            .map(|index| names[index].clone())
            .collect::<BTreeSet<_>>()
    };
    let kept = select(&absorbed);
    let dropped = if absorbed.is_empty() {
        BTreeSet::new()
    } else {
        let constant = Absorbed {
            intercept: true,
            ..Default::default()
        };
        &select(&[constant]) - &kept
    };
    (kept, dropped)
}

struct CategoricalVariable<'a> {
    input: &'a Factor,
    reference: usize,
}

#[derive(Default)]
struct Variables<'a> {
    categorical: Vec<CategoricalVariable<'a>>,
    opaque: Vec<(&'a Factor, &'a ComponentKey)>,
}

impl<'a> Variables<'a> {
    fn function(&mut self, metadata: &'a ColumnMetadata) -> (Function, usize) {
        let mut function = Function::one();
        let mut reference_levels = 0;
        for (factor, key, column_position) in metadata.contributions_with_positions() {
            let factor_function = match factor.as_categorical() {
                Some((input, state)) => {
                    let levels = state.column_levels(column_position);
                    reference_levels += usize::from(levels.contains(&state.reference()));
                    let (variable, reference) = self.categorical_variable(input, state.reference());
                    Function::levels(variable, state.level_count(), reference, levels)
                }
                None => Function::unknown(position(&mut self.opaque, (factor, key), |opaque| {
                    *opaque == (factor, key)
                })),
            };
            function = &function * &factor_function;
        }
        (function, reference_levels)
    }

    /// The position and the reference level of the variable with `input`
    ///
    /// The variable's first factor sets its reference level. Later factors get that level, even if
    /// their own `reference` is different.
    fn categorical_variable(&mut self, input: &'a Factor, reference: usize) -> (usize, usize) {
        let variable = CategoricalVariable { input, reference };
        let index = position(&mut self.categorical, variable, |other| {
            other.input == input
        });
        (index, self.categorical[index].reference)
    }

    /// The basis elements that `effect` absorbs
    fn absorbed(&self, effect: &FixedEffect) -> Absorbed {
        Absorbed {
            variables: positions(&self.categorical, |variable| {
                variable.input.is_determined_by(&effect.group)
            }),
            unknowns: positions(&self.opaque, |(factor, _)| {
                factor.is_determined_by(&effect.group)
            }),
            intercept: effect.intercept,
            loadings: positions(&self.opaque, |(factor, _)| {
                effect
                    .loadings
                    .iter()
                    .any(|loading| loading.as_ref() == *factor)
            }),
        }
    }
}

/// The positions of the items in `items` for which `predicate` is true
fn positions<T>(items: &[T], predicate: impl Fn(&T) -> bool) -> BTreeSet<usize> {
    items
        .iter()
        .enumerate()
        .filter(|(_, item)| predicate(item))
        .map(|(position, _)| position)
        .collect()
}

fn position<T>(items: &mut Vec<T>, item: T, predicate: impl Fn(&T) -> bool) -> usize {
    items.iter().position(predicate).unwrap_or_else(|| {
        items.push(item);
        items.len() - 1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FittedFormula, FittedTerm, Role};

    /// The independent columns of `source` fitted with `selection`, which transform reproduces
    fn columns(source: &str, selection: ColumnSelection) -> Vec<String> {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "a" => ["p", "p", "q", "q", "r", "r"],
            "b" => ["u", "v", "u", "v", "u", "v"],
            "x" => [1.0, 4.0, 2.0, 8.0, 5.0, 7.0],
            "t" => [1, 2, 3, 1, 2, 3],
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

    #[test]
    fn full_rank_drops_the_reference_level_if_it_is_redundant() {
        for (source, expected) in [
            (
                "y ~ C(a, ref='q')",
                &["1", "C(a, ref='q')[`p`]", "C(a, ref='q')[`r`]"][..],
            ),
            // Without an intercept or a fixed effect, no level is redundant
            (
                "y ~ C(a, ref='q') - 1",
                &[
                    "C(a, ref='q')[`p`]",
                    "C(a, ref='q')[`q`]",
                    "C(a, ref='q')[`r`]",
                ],
            ),
            (
                "y ~ C(a, ref='q') - 1 | b",
                &["C(a, ref='q')[`p`]", "C(a, ref='q')[`r`]"],
            ),
            (
                "y ~ C(a, ref='r')*C(b, ref='v')",
                &[
                    "1",
                    "C(a, ref='r')[`p`]",
                    "C(a, ref='r')[`q`]",
                    "C(b, ref='v')[`u`]",
                    "C(a, ref='r')[`p`]:C(b, ref='v')[`u`]",
                    "C(a, ref='r')[`q`]:C(b, ref='v')[`u`]",
                ],
            ),
            (
                "y ~ C(a, bin={'pq': ['p', 'q']}, ref='pq')",
                &["1", "C(a, bin={'pq': ['p', 'q']}, ref='pq')[`r`]"],
            ),
            // Each term drops its own reference
            (
                "y ~ C(a, ref='q') + x + x:C(a, ref='r')",
                &[
                    "1",
                    "C(a, ref='q')[`p`]",
                    "C(a, ref='q')[`r`]",
                    "x",
                    "C(a, ref='r')[`p`]:x",
                    "C(a, ref='r')[`q`]:x",
                ],
            ),
            // The columns of the first term span those of the second
            (
                "y ~ C(a, ref='p') + C(a, ref='q')",
                &["1", "C(a, ref='p')[`q`]", "C(a, ref='p')[`r`]"],
            ),
        ] {
            assert_eq!(
                columns(source, ColumnSelection::FullRank),
                expected,
                "{source}"
            );
        }
    }

    #[test]
    fn full_rank_drops_columns_absorbed_by_fixed_effects() {
        for (source, expected) in [
            ("y ~ C(a) + x | a", &["x"][..]),
            ("y ~ a + x | a", &["x"]),
            ("y ~ C(a, bin={'pq': ['p', 'q']}) | a", &[]),
            // Every fixed effect with an intercept absorbs the constant, which is the sum of the
            // columns of `C(a)`
            ("y ~ C(a) | b", &["C(a)[`q`]", "C(a)[`r`]"]),
            ("y ~ C(a) - 1 | b", &["C(a)[`q`]", "C(a)[`r`]"]),
            (
                "y ~ C(a):C(b) | a",
                &[
                    "C(a)[`p`]:C(b)[`v`]",
                    "C(a)[`q`]:C(b)[`v`]",
                    "C(a)[`r`]:C(b)[`v`]",
                ],
            ),
            (
                "y ~ C(a):C(b) | a + b",
                &["C(a)[`q`]:C(b)[`v`]", "C(a)[`r`]:C(b)[`v`]"],
            ),
            ("y ~ C(a)*C(b) | a:b", &[]),
            // `a[x]` absorbs the functions of `a` and their products with `x`, `a[[x]]` only the
            // products
            ("y ~ x*C(a) | a[x]", &[]),
            ("y ~ x*C(a) | a[[x]]", &["1", "C(a)[`q`]", "C(a)[`r`]"]),
            // `t` is both a numeric column and the group of a fixed effect
            ("y ~ t + C(t) | t", &[]),
            ("y ~ x:t + mul(x, t) | t", &["t:x", "mul(x, t)"]),
            ("y ~ C(a):t | a:t", &[]),
            ("y ~ C(a):t | a + t", &["C(a)[`q`]:t", "C(a)[`r`]:t"]),
            // Transforms of only the group's factors are functions of the group
            ("y ~ log(t) + poly(t, 2) + C(mul(t, 2)) | t", &[]),
            ("y ~ C(a):log(t) | a:t", &[]),
            ("y ~ mul(x, t) | x:t", &[]),
        ] {
            assert_eq!(
                columns(source, ColumnSelection::FullRank),
                expected,
                "{source}"
            );
        }
        assert_eq!(
            columns("y ~ C(a) | a", ColumnSelection::All),
            ["C(a)[`p`]", "C(a)[`q`]", "C(a)[`r`]"]
        );
    }

    #[test]
    fn terms_name_the_columns_that_fixed_effects_absorb() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "a" => ["p", "p", "q", "q", "r", "r"],
            "x" => [1.0, 4.0, 2.0, 8.0, 5.0, 7.0],
        )
        .unwrap();
        for (source, expected) in [
            (
                "y ~ C(a) + x | a",
                &[&["C(a)[`q`]", "C(a)[`r`]"][..], &[]][..],
            ),
            (
                "y ~ x + x:C(a) | a[[x]]",
                &[&[], &["x"], &["C(a)[`q`]:x", "C(a)[`r`]:x"]],
            ),
            // The first term spans the second one, not the fixed effects
            ("y ~ C(a) + C(a, omit='p') | x", &[&[], &[]]),
            // A constant does not span a transformed literal
            ("y ~ log(2) | a", &[&["log(2)"]]),
            ("y ~ C(a)", &[&[], &[]]),
        ] {
            let models = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();
            for model in [model, &model.transform(&data).unwrap()] {
                let terms = model.terms(Role::Independent).iter();
                let absorbed = terms.map(FittedTerm::absorbed).collect::<Vec<_>>();
                assert_eq!(absorbed, expected, "{source}");
            }
        }
    }

    #[test]
    fn fixed_effects_do_not_affect_dependent_columns() {
        let data = polars::df!(
            "x" => [1.0, 4.0, 2.0, 8.0],
            "a" => ["p", "q", "p", "q"],
            "b" => ["u", "u", "v", "v"],
            "t" => [1, 2, 1, 2],
        )
        .unwrap();
        for (source, expected) in [
            ("C(a) ~ x | b", &["C(a)[`p`]", "C(a)[`q`]"][..]),
            ("C(a) ~ x | a", &["C(a)[`p`]", "C(a)[`q`]"]),
            ("t ~ x | t", &["t"]),
        ] {
            let models = crate::parse(source)
                .unwrap()
                .fit(&data, ColumnSelection::FullRank)
                .unwrap();
            let model = models.iter().next().unwrap();
            for model in [model, &model.transform(&data).unwrap()] {
                let dependent = model.expression(Role::Dependent).unwrap().frame();
                assert_eq!(dependent.get_column_names(), expected, "{source}");
            }
        }
    }

    #[test]
    fn fixed_effects_do_not_affect_child_formulas() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0],
            "z" => [1.0, 4.0, 2.0, 8.0],
            "a" => ["p", "q", "p", "q"],
        )
        .unwrap();
        let models = crate::parse("y ~ z + [y ~ C(a)] | a")
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        let model = models.iter().next().unwrap();
        let children = model.children(Role::Independent);
        let child = children.iter().next().unwrap();
        let independent = child.expression(Role::Independent).unwrap().frame();
        assert_eq!(independent.get_column_names(), ["1", "C(a)[`q`]"]);
    }
}
