//! Greedy selection of linearly independent columns
//!
//! A column is a product of factors. A categorical factor is a function of one variable's levels,
//! and a numeric factor is an unknown. [`Function`] writes such a product as a linear combination
//! of basis elements. Each variable has a reference level. A basis element is a product of the
//! indicators of levels other than the reference, at most one per variable, and of unknowns. These
//! products are a basis because the indicator of a variable's reference level is 1 minus the
//! indicators of its other levels.
//!
//! The reference levels do not affect which functions are linearly independent. The elimination is
//! fastest if the function of a variable's reference level comes after those of its other levels,
//! because it is the only one of them that has more than one basis element.
//!
//! [`greedy_basis`] keeps each function that is linearly independent of the functions it kept
//! before it, by Gaussian elimination. This is the greedy algorithm for the matroid of linear
//! independence (Edmonds 1971; Oxley, *Matroid Theory*, section 1.8).
//!
//! [`Absorbed`] describes the basis elements that are in the span of a fixed effect.
//! [`greedy_basis`] removes them from every function before the elimination, so that it keeps
//! only functions that are also linearly independent of the absorbed basis elements.
//!
//! The arithmetic is modulo the prime p = 2⁶¹ − 1, so that the coefficients do not grow during
//! elimination (von zur Gathen and Gerhard, *Modern Computer Algebra*, section 5.5). A set of
//! functions that is linearly independent modulo p is linearly independent over the rationals. The
//! converse fails only if p divides every maximal minor of the set's integer coefficients. By
//! Hadamard's bound, an n × n minor of entries in {−1, 0, 1} is at most n^(n/2) in absolute value,
//! which is less than p for n ≤ 25.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Mul;

/// The prime that the arithmetic is modulo
const PRIME: u64 = (1 << 61) - 1;

/// A basis element, which is a product of level indicators and unknowns
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct BasisElement {
    /// The level of each variable whose indicator is a factor. The level is never the first.
    levels: BTreeMap<usize, usize>,
    /// The unknowns that are factors, sorted, each repeated as often as it is a factor
    unknowns: Vec<usize>,
}

impl BasisElement {
    /// The product of `self` and `other`, or `None` if it is zero
    fn product(&self, other: &Self) -> Option<Self> {
        let mut levels = self.levels.clone();
        for (&variable, &level) in &other.levels {
            if *levels.entry(variable).or_insert(level) != level {
                return None;
            }
        }
        let mut unknowns = [self.unknowns.as_slice(), other.unknowns.as_slice()].concat();
        unknowns.sort_unstable();
        Some(Self { levels, unknowns })
    }
}

/// A linear combination of basis elements
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Function {
    /// The nonzero coefficient of each basis element, modulo [`PRIME`]
    coefficients: BTreeMap<BasisElement, u64>,
}

impl Function {
    /// The constant function 1
    pub(super) fn one() -> Self {
        Self {
            coefficients: BTreeMap::from([(BasisElement::default(), 1)]),
        }
    }

    /// The function of `variable`, which has `count` levels, that is 1 at the distinct levels
    /// `held` and 0 at its other levels
    ///
    /// If `held` doesn't contain the level `reference`, the function is the sum of the indicators
    /// of the levels in `held`. Otherwise, it is 1 minus the sum of the indicators of the levels
    /// that `held` doesn't contain. Every function of `variable` must have the same `reference`.
    pub(super) fn levels(variable: usize, count: usize, reference: usize, held: &[usize]) -> Self {
        let indicator = |level| BasisElement {
            levels: BTreeMap::from([(variable, level)]),
            unknowns: Vec::new(),
        };
        let mut function = Self::default();
        if held.contains(&reference) {
            let mut is_held = vec![false; count];
            for &level in held {
                is_held[level] = true;
            }
            function.add(&BasisElement::default(), 1);
            for level in (0..count).filter(|&level| !is_held[level]) {
                function.add(&indicator(level), subtract(0, 1));
            }
        } else {
            for &level in held {
                function.add(&indicator(level), 1);
            }
        }
        function
    }

    /// The function that is the unknown `unknown`
    pub(super) fn unknown(unknown: usize) -> Self {
        let element = BasisElement {
            levels: BTreeMap::new(),
            unknowns: vec![unknown],
        };
        Self {
            coefficients: BTreeMap::from([(element, 1)]),
        }
    }

    /// Multiplies every coefficient by the nonzero `factor`
    fn scale(&mut self, factor: u64) {
        if factor != 1 {
            for value in self.coefficients.values_mut() {
                *value = multiply(*value, factor);
            }
        }
    }

    /// Adds `coefficient` times `element`, and removes the element if its coefficient becomes zero
    fn add(&mut self, element: &BasisElement, coefficient: u64) {
        let sum = match self.coefficients.get(element) {
            Some(&existing) => (existing + coefficient) % PRIME,
            None => coefficient,
        };
        if sum == 0 {
            self.coefficients.remove(element);
        } else {
            self.coefficients.insert(element.clone(), sum);
        }
    }
}

impl Mul for &Function {
    type Output = Function;

    fn mul(self, other: Self) -> Function {
        let mut product = Function::default();
        for (left, &a) in &self.coefficients {
            for (right, &b) in &other.coefficients {
                if let Some(element) = left.product(right) {
                    product.add(&element, multiply(a, b));
                }
            }
        }
        product
    }
}

/// The basis elements that a fixed effect absorbs
///
/// A fixed effect with an intercept absorbs every function of its group. A fixed effect with
/// loadings absorbs the product of each loading and every function of its group.
#[derive(Debug)]
pub(super) struct Absorbed {
    /// The variables in the group
    pub(super) variables: BTreeSet<usize>,
    /// The unknowns in the group
    pub(super) unknowns: BTreeSet<usize>,
    /// Whether the fixed effect has an intercept
    pub(super) intercept: bool,
    /// The unknowns that are loadings
    pub(super) loadings: BTreeSet<usize>,
}

impl Absorbed {
    fn contains(&self, element: &BasisElement) -> bool {
        // The unknowns of `element` that are not in the group
        let mut others = element
            .unknowns
            .iter()
            .filter(|unknown| !self.unknowns.contains(unknown));
        let absorbs_unknowns = match (others.next(), others.next()) {
            (None, _) => self.intercept,
            (Some(unknown), None) => self.loadings.contains(unknown),
            (Some(_), Some(_)) => false,
        };
        absorbs_unknowns
            && element
                .levels
                .keys()
                .all(|variable| self.variables.contains(variable))
    }
}

/// The indices of the functions that are linearly independent of the kept functions before them
/// and of the basis elements in `absorbed`
///
/// The kept functions and the absorbed basis elements span the same space as `functions` and the
/// absorbed basis elements. Of all smallest subsets of `functions` with this property, the kept
/// functions are the one that is first in the order of `functions`.
pub(super) fn greedy_basis(functions: &[Function], absorbed: &[Absorbed]) -> Vec<usize> {
    eliminate(functions, absorbed).0
}

/// The indices that [`greedy_basis`] keeps, and the rows of the elimination
///
/// The rows span the kept functions. Each row is under the smallest basis element with a nonzero
/// coefficient in it, and that coefficient is 1.
fn eliminate(
    functions: &[Function],
    absorbed: &[Absorbed],
) -> (Vec<usize>, BTreeMap<BasisElement, Function>) {
    let mut rows: BTreeMap<BasisElement, Function> = BTreeMap::new();
    let mut kept = Vec::new();
    for (index, function) in functions.iter().enumerate() {
        let mut remainder = function.clone();
        remainder
            .coefficients
            .retain(|element, _| !absorbed.iter().any(|effect| effect.contains(element)));
        while let Some((smallest, &coefficient)) = remainder.coefficients.first_key_value() {
            let Some(row) = rows.get_mut(smallest) else {
                let smallest = smallest.clone();
                remainder.scale(invert(coefficient));
                rows.insert(smallest, remainder);
                kept.push(index);
                break;
            };
            // Either of the two can be the row: both have `smallest`, and the other one is reduced
            // by it. The one with fewer basis elements becomes the row, because a row gives its
            // basis elements to every later remainder that it reduces. Otherwise the function of a
            // reference level that comes before those of the other levels would leave a row with
            // most of the levels for each of them.
            let mut coefficient = coefficient;
            if row.coefficients.len() > remainder.coefficients.len() {
                remainder.scale(invert(coefficient));
                std::mem::swap(row, &mut remainder);
                coefficient = 1;
            }
            for (element, &value) in &row.coefficients {
                remainder.add(element, subtract(0, multiply(coefficient, value)));
            }
        }
    }
    (kept, rows)
}

/// `a - b` modulo [`PRIME`], for `a` and `b` less than [`PRIME`]
fn subtract(a: u64, b: u64) -> u64 {
    (a + PRIME - b) % PRIME
}

/// `a * b` modulo [`PRIME`], for `a` and `b` less than [`PRIME`]
fn multiply(a: u64, b: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(PRIME)) as u64
}

/// The inverse of `a` modulo [`PRIME`], for nonzero `a` less than [`PRIME`], by Fermat's little theorem
fn invert(a: u64) -> u64 {
    let (mut base, mut exponent, mut result) = (a, PRIME - 2, 1);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = multiply(result, base);
        }
        base = multiply(base, base);
        exponent >>= 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The indicator of `level` of `variable`, which has `count` levels
    fn indicator(variable: usize, level: usize, count: usize) -> Function {
        Function::levels(variable, count, 0, &[level])
    }

    #[test]
    fn intercept_and_one_categorical() {
        let functions = [
            Function::one(),
            indicator(0, 0, 3),
            indicator(0, 1, 3),
            indicator(0, 2, 3),
        ];
        assert_eq!(greedy_basis(&functions, &[]), vec![0, 1, 2]);
    }

    #[test]
    fn later_functions_are_dropped() {
        let functions = [
            Function::one(),
            indicator(0, 1, 3),
            indicator(0, 2, 3),
            indicator(0, 0, 3),
        ];
        assert_eq!(greedy_basis(&functions, &[]), vec![0, 1, 2]);
    }

    #[test]
    fn categorical_without_intercept() {
        let functions = [indicator(0, 0, 3), indicator(0, 1, 3), indicator(0, 2, 3)];
        assert_eq!(greedy_basis(&functions, &[]), vec![0, 1, 2]);
    }

    #[test]
    fn intercept_and_two_categoricals() {
        let functions = [
            Function::one(),
            indicator(0, 0, 2),
            indicator(0, 1, 2),
            indicator(1, 0, 2),
            indicator(1, 1, 2),
        ];
        assert_eq!(greedy_basis(&functions, &[]), vec![0, 1, 3]);
    }

    #[test]
    fn interaction_after_main_effects() {
        let (a, b) = (
            [indicator(0, 0, 2), indicator(0, 1, 2)],
            [indicator(1, 0, 2), indicator(1, 1, 2)],
        );
        let mut functions = vec![Function::one(), a[1].clone(), b[1].clone()];
        functions.extend(a.iter().flat_map(|a| b.iter().map(move |b| a * b)));
        assert_eq!(greedy_basis(&functions, &[]), vec![0, 1, 2, 3]);
    }

    #[test]
    fn numeric_times_categorical() {
        let x = Function::unknown(0);
        let functions = [
            x.clone(),
            &x * &indicator(0, 0, 2),
            &x * &indicator(0, 1, 2),
        ];
        assert_eq!(greedy_basis(&functions, &[]), vec![0, 1]);
    }

    #[test]
    fn powers_of_an_unknown() {
        let x = Function::unknown(0);
        let functions = [Function::one(), x.clone(), &x * &x, Function::unknown(1)];
        assert_eq!(greedy_basis(&functions, &[]), vec![0, 1, 2, 3]);
    }

    #[test]
    fn products_of_one_variable() {
        let (first, second) = (indicator(0, 1, 3), indicator(0, 2, 3));
        let functions = [&first * &second, first.clone(), &first * &first];
        assert_eq!(greedy_basis(&functions, &[]), vec![1]);
    }

    #[test]
    fn functions_held_at_several_levels() {
        let functions = [
            Function::one(),
            Function::levels(0, 3, 0, &[1, 2]),
            Function::levels(0, 3, 0, &[0, 1]),
            // 1 minus the function held at levels 0 and 1
            Function::levels(0, 3, 0, &[2]),
        ];
        assert_eq!(greedy_basis(&functions, &[]), vec![0, 1, 2]);
    }

    #[test]
    fn only_the_reference_level_has_several_basis_elements() {
        for reference in 0..3 {
            let levels = [0, 1, 2].map(|level| Function::levels(0, 3, reference, &[level]));
            for (level, function) in levels.iter().enumerate() {
                let expected = if level == reference { 3 } else { 1 };
                assert_eq!(function.coefficients.len(), expected);
            }
            // The reference doesn't affect which functions are kept
            let functions = [&[Function::one()], levels.as_slice()].concat();
            assert_eq!(greedy_basis(&functions, &[]), vec![0, 1, 2]);
        }
    }

    #[test]
    fn a_function_with_many_basis_elements_does_not_fill_the_rows() {
        // Level 0 is the reference, so its product with `x` has a basis element for every level
        let (x, count) = (Function::unknown(0), 6);
        let mut functions = vec![x.clone()];
        functions.extend((0..count).map(|level| &x * &indicator(0, level, count)));
        assert_eq!(functions[1].coefficients.len(), count);

        let (kept, rows) = eliminate(&functions, &[]);
        assert_eq!(kept, (0..count).collect::<Vec<_>>());
        assert!(rows.values().all(|row| row.coefficients.len() == 1));
    }

    #[test]
    fn a_remainder_with_another_leading_coefficient_becomes_the_row() {
        let mut two = Function::one();
        two.scale(2);
        // `two` has fewer basis elements than the row of the reference level and replaces it
        assert_eq!(greedy_basis(&[indicator(0, 0, 3), two], &[]), [0, 1]);
    }

    #[test]
    fn absorbed_basis_elements() {
        let (a, b) = (indicator(0, 1, 2), indicator(1, 1, 2));
        let [x, z, g] = [0, 1, 2].map(Function::unknown);
        // Variable 0 and unknown 2 are in the group, and unknown 0 is a loading
        let effect = |intercept| {
            [Absorbed {
                variables: BTreeSet::from([0]),
                unknowns: BTreeSet::from([2]),
                intercept,
                loadings: BTreeSet::from([0]),
            }]
        };
        for (function, with_intercept, without_intercept) in [
            (Function::one(), true, false),
            (a.clone(), true, false),
            (&a * &g, true, false),
            (x.clone(), true, true),
            (&(&a * &g) * &x, true, true),
            (b.clone(), false, false),
            (&a * &b, false, false),
            (&b * &x, false, false),
            (z.clone(), false, false),
            (&x * &x, false, false),
            (&x * &z, false, false),
        ] {
            for (intercept, is_absorbed) in [(true, with_intercept), (false, without_intercept)] {
                let kept = greedy_basis(std::slice::from_ref(&function), &effect(intercept));
                assert_eq!(kept.is_empty(), is_absorbed, "{function:?}");
            }
        }
    }
}
