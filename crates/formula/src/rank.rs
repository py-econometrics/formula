//! Greedy selection of linearly independent columns from their structure
//!
//! A column is a product of factors. A categorical factor is a function of one variable's levels,
//! and a numeric factor is an unknown. [`Function`] writes such a product as a linear combination
//! of basis elements. A basis element is a product of the indicators of levels other than the
//! first, at most one per variable, and of unknowns. These products are a basis because the
//! indicator of a variable's first level is 1 minus the indicators of its other levels.
//!
//! [`greedy_basis`] keeps each function that is linearly independent of the functions it kept
//! before it, by Gaussian elimination. This is the greedy algorithm for the matroid of linear
//! independence (Edmonds 1971; Oxley, *Matroid Theory*, section 1.8).
//!
//! The arithmetic is modulo the prime p = 2⁶¹ − 1, so that the coefficients do not grow during
//! elimination (von zur Gathen and Gerhard, *Modern Computer Algebra*, section 5.5). A set of
//! functions that is linearly independent modulo p is linearly independent over the rationals. The
//! converse fails only if p divides every maximal minor of the set's integer coefficients. By
//! Hadamard's bound, an n × n minor of entries in {−1, 0, 1} is at most n^(n/2) in absolute value,
//! which is less than p for n ≤ 25.

use std::collections::BTreeMap;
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

/// A linear combination of basis elements, with nonzero coefficients modulo [`PRIME`]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Function(BTreeMap<BasisElement, u64>);

impl Function {
    /// The constant function 1
    pub(crate) fn one() -> Self {
        Self(BTreeMap::from([(BasisElement::default(), 1)]))
    }

    /// The function of `variable`, which has `count` levels, that is 1 at the distinct levels
    /// `held` and 0 at its other levels
    ///
    /// Level 0 is the first level. If `held` doesn't contain level 0, the function is the sum of
    /// the indicators of the levels in `held`. Otherwise, it is 1 minus the sum of the indicators
    /// of the levels other than level 0 that `held` doesn't contain.
    pub(crate) fn levels(variable: usize, count: usize, held: &[usize]) -> Self {
        let indicator = |level| BasisElement {
            levels: BTreeMap::from([(variable, level)]),
            unknowns: Vec::new(),
        };
        let mut function = Self::default();
        if held.contains(&0) {
            let mut is_held = vec![false; count];
            for &level in held {
                is_held[level] = true;
            }
            function.add(&BasisElement::default(), 1);
            for level in (1..count).filter(|&level| !is_held[level]) {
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
    pub(crate) fn unknown(unknown: usize) -> Self {
        Self(BTreeMap::from([(
            BasisElement {
                levels: BTreeMap::new(),
                unknowns: vec![unknown],
            },
            1,
        )]))
    }

    /// Adds `coefficient` times `element`, and removes the element if its coefficient becomes zero
    fn add(&mut self, element: &BasisElement, coefficient: u64) {
        let sum = match self.0.get(element) {
            Some(&existing) => (existing + coefficient) % PRIME,
            None => coefficient,
        };
        if sum == 0 {
            self.0.remove(element);
        } else {
            self.0.insert(element.clone(), sum);
        }
    }
}

impl Mul for &Function {
    type Output = Function;

    fn mul(self, other: Self) -> Function {
        let mut product = Function::default();
        for (left, &a) in &self.0 {
            for (right, &b) in &other.0 {
                if let Some(element) = left.product(right) {
                    product.add(&element, multiply(a, b));
                }
            }
        }
        product
    }
}

/// The indices of the functions that are linearly independent of the kept functions before them
///
/// The kept functions span the same space as `functions`. Of all subsets of `functions` that are
/// bases of this space, the kept functions are the one that is first in the order of `functions`.
pub(crate) fn greedy_basis(functions: &[Function]) -> Vec<usize> {
    // Each kept function, reduced by the kept functions before it, under the smallest basis element
    // with a nonzero coefficient in it. That coefficient is 1.
    let mut reduced: BTreeMap<BasisElement, Function> = BTreeMap::new();
    let mut kept = Vec::new();
    for (index, function) in functions.iter().enumerate() {
        let mut remainder = function.clone();
        while let Some((smallest, &coefficient)) = remainder.0.first_key_value() {
            let Some(row) = reduced.get(smallest) else {
                let (smallest, inverse) = (smallest.clone(), invert(coefficient));
                for value in remainder.0.values_mut() {
                    *value = multiply(*value, inverse);
                }
                reduced.insert(smallest, remainder);
                kept.push(index);
                break;
            };
            for (element, &value) in &row.0 {
                remainder.add(element, subtract(0, multiply(coefficient, value)));
            }
        }
    }
    kept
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
        Function::levels(variable, count, &[level])
    }

    #[test]
    fn intercept_and_one_categorical() {
        let functions = [
            Function::one(),
            indicator(0, 0, 3),
            indicator(0, 1, 3),
            indicator(0, 2, 3),
        ];
        assert_eq!(greedy_basis(&functions), vec![0, 1, 2]);
    }

    #[test]
    fn later_functions_are_dropped() {
        let functions = [
            Function::one(),
            indicator(0, 1, 3),
            indicator(0, 2, 3),
            indicator(0, 0, 3),
        ];
        assert_eq!(greedy_basis(&functions), vec![0, 1, 2]);
    }

    #[test]
    fn categorical_without_intercept() {
        let functions = [indicator(0, 0, 3), indicator(0, 1, 3), indicator(0, 2, 3)];
        assert_eq!(greedy_basis(&functions), vec![0, 1, 2]);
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
        assert_eq!(greedy_basis(&functions), vec![0, 1, 3]);
    }

    #[test]
    fn interaction_after_main_effects() {
        let (a, b) = (
            [indicator(0, 0, 2), indicator(0, 1, 2)],
            [indicator(1, 0, 2), indicator(1, 1, 2)],
        );
        let mut functions = vec![Function::one(), a[1].clone(), b[1].clone()];
        functions.extend(a.iter().flat_map(|a| b.iter().map(move |b| a * b)));
        assert_eq!(greedy_basis(&functions), vec![0, 1, 2, 3]);
    }

    #[test]
    fn numeric_times_categorical() {
        let x = Function::unknown(0);
        let functions = [
            x.clone(),
            &x * &indicator(0, 0, 2),
            &x * &indicator(0, 1, 2),
        ];
        assert_eq!(greedy_basis(&functions), vec![0, 1]);
    }

    #[test]
    fn powers_of_an_unknown() {
        let x = Function::unknown(0);
        let functions = [Function::one(), x.clone(), &x * &x, Function::unknown(1)];
        assert_eq!(greedy_basis(&functions), vec![0, 1, 2, 3]);
    }

    #[test]
    fn products_of_one_variable() {
        let (first, second) = (indicator(0, 1, 3), indicator(0, 2, 3));
        let functions = [&first * &second, first.clone(), &first * &first];
        assert_eq!(greedy_basis(&functions), vec![1]);
    }

    #[test]
    fn functions_held_at_several_levels() {
        let functions = [
            Function::one(),
            Function::levels(0, 3, &[1, 2]),
            Function::levels(0, 3, &[0, 1]),
            // 1 minus the function held at levels 0 and 1
            Function::levels(0, 3, &[2]),
        ];
        assert_eq!(greedy_basis(&functions), vec![0, 1, 2]);
    }
}
