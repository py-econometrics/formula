use super::input::{PreparedInput, output_column_name, validate_numeric_field};
use super::{ArgumentCount, TransformDefinition, TransformError};
use polars::error::PolarsError;
use polars::prelude::{DataFrame, DataType, Expr, Field, IntoLazy, col, lit};

#[derive(Clone, Copy, Debug)]
enum ExpressionBuilder {
    Unary(fn(Expr) -> Expr),
    Binary(fn(Expr, Expr) -> Expr),
    /// A binary operation applied from the left to two or more arguments
    LeftAssociative(fn(Expr, Expr) -> Expr),
    /// A left-associative operation whose arguments may be reordered and regrouped
    Commutative(fn(Expr, Expr) -> Expr),
}

impl ExpressionBuilder {
    fn argument_count(self) -> ArgumentCount {
        match self {
            Self::Unary(_) => ArgumentCount::Exactly(1),
            Self::Binary(_) => ArgumentCount::Exactly(2),
            // Nested calls are flattened, so there is no upper limit
            Self::LeftAssociative(_) | Self::Commutative(_) => ArgumentCount::AtLeast(2),
        }
    }

    /// Builds the output from as many `inputs` as [`Self::argument_count`] accepts
    fn build(self, inputs: &[Expr]) -> Expr {
        let first = inputs[0].clone();
        match self {
            Self::Unary(operation) => operation(first),
            Self::Binary(operation) => operation(first, inputs[1].clone()),
            Self::LeftAssociative(operation) | Self::Commutative(operation) => {
                inputs[1..].iter().cloned().fold(first, operation)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum InputPolicy {
    NumericFloat64,
}

impl InputPolicy {
    fn validate(self, input: &Field) -> Result<(), TransformError> {
        match self {
            Self::NumericFloat64 => validate_numeric_field(input),
        }
    }

    fn prepare(self, input: Expr) -> Expr {
        match self {
            Self::NumericFloat64 => input.cast(DataType::Float64),
        }
    }
}

/// A stateless transform transformed using a Polars expression builder.
///
/// Builders must produce exactly one value per input row, preserving row
/// order and alignment. Output shape is checked at runtime.
///
/// Each transform name must uniquely identify its definition because
/// equality compares names.
#[derive(Clone, Debug)]
pub(crate) struct ExpressionTransform {
    name: &'static str,
    input_policy: InputPolicy,
    build: ExpressionBuilder,
}

impl PartialEq for ExpressionTransform {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl TransformDefinition for ExpressionTransform {
    fn expands(&self) -> bool {
        false
    }

    fn argument_count(&self) -> ArgumentCount {
        self.build.argument_count()
    }

    fn associates_left(&self) -> bool {
        matches!(
            self.build,
            ExpressionBuilder::LeftAssociative(_) | ExpressionBuilder::Commutative(_)
        )
    }

    fn commutes(&self) -> bool {
        matches!(self.build, ExpressionBuilder::Commutative(_))
    }

    fn name(&self) -> &'static str {
        self.name
    }
}

impl ExpressionTransform {
    pub(crate) const LOG: Self = Self {
        name: "log",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::Unary(|x| x.log(lit(std::f64::consts::E))),
    };

    pub(crate) const EXP: Self = Self {
        name: "exp",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::Unary(Expr::exp),
    };

    pub(crate) const SQRT: Self = Self {
        name: "sqrt",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::Unary(Expr::sqrt),
    };

    pub(crate) const ADD: Self = Self {
        name: "add",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::Commutative(|x, z| x + z),
    };

    pub(crate) const SUB: Self = Self {
        name: "sub",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::LeftAssociative(|x, z| x - z),
    };

    pub(crate) const MUL: Self = Self {
        name: "mul",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::Commutative(|x, z| x * z),
    };

    pub(crate) const DIV: Self = Self {
        name: "div",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::LeftAssociative(|x, z| x / z),
    };

    pub(crate) const POW: Self = Self {
        name: "pow",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::Binary(|x, z| x.pow(z)),
    };

    fn validate_inputs(&self, inputs: &PreparedInput) -> Result<(), TransformError> {
        if !self.argument_count().accepts(inputs.fields.len()) {
            return Err(TransformError::InputCountMismatch {
                expected: self.argument_count(),
                actual: inputs.fields.len(),
            });
        }
        for field in &inputs.fields {
            self.input_policy.validate(field)?;
        }
        Ok(())
    }

    pub(crate) fn transform(&self, inputs: &PreparedInput) -> Result<DataFrame, TransformError> {
        self.validate_inputs(inputs)?;
        let frame = inputs.frame.clone();
        let height = frame.height();
        let expressions = frame
            .columns()
            .iter()
            .map(|column| self.input_policy.prepare(col(column.name().clone())))
            .collect::<Vec<_>>();
        let expression = self.build.build(&expressions).alias(output_column_name(0));
        let output = frame.lazy().select([expression]).collect()?;
        if output.shape() != (height, 1) {
            return Err(PolarsError::ShapeMismatch(
                format!(
                    "{} must produce one column with {height} rows, got {:?}",
                    self.name,
                    output.shape(),
                )
                .into(),
            )
            .into());
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColumnSelection;
    use crate::parse::parse_expression;
    use polars::prelude::{Column, DataFrame, df};
    use winnow::Parser;

    fn fit(source: &str, data: &DataFrame) -> crate::FittedFormula {
        let models = crate::parse(&format!("x ~ {source} - 1"))
            .unwrap()
            .fit(data, ColumnSelection::FullRank)
            .unwrap();
        models.iter().next().unwrap().clone()
    }

    fn assert_numeric_output(actual: &DataFrame, name: &str, expected: &[Option<f64>]) {
        assert_eq!(actual.columns()[0].name().as_str(), name);
        assert_numeric_values(actual, expected);
    }

    fn assert_numeric_values(actual: &DataFrame, expected: &[Option<f64>]) {
        assert_eq!(actual.shape(), (expected.len(), 1));
        let column = &actual.columns()[0];
        assert_eq!(column.dtype(), &DataType::Float64);

        for (actual, expected) in column
            .f64()
            .expect("Float64 output column")
            .iter()
            .zip(expected)
        {
            match (actual, expected) {
                (None, None) => {}
                (Some(actual), Some(expected)) if expected.is_nan() => assert!(actual.is_nan()),
                (Some(actual), Some(expected)) if expected.is_infinite() => {
                    assert_eq!(actual, *expected)
                }
                (Some(actual), Some(expected)) => assert!(
                    (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                    "actual {actual}, expected {expected}",
                ),
                (actual, expected) => panic!("actual {actual:?}, expected {expected:?}"),
            }
        }
    }

    fn prepare(inputs: &[Column]) -> PreparedInput {
        PreparedInput::new(inputs, false).unwrap()
    }

    /// The only column of `source`, fitted on `data`
    fn evaluate(source: &str, data: &DataFrame) -> Vec<Option<f64>> {
        let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
        let models = models.fit(data, ColumnSelection::All).unwrap();
        let frame = models.iter().next().unwrap().frame().unwrap();
        frame.columns()[0].f64().unwrap().iter().collect()
    }

    #[test]
    fn numeric_arguments_broadcast_and_preserve_nulls() {
        let data = polars::df!("x" => [Some(6.0), None, Some(-3.0)]).unwrap();
        for (source, expected) in [
            ("mul(2, x)", [Some(12.0), None, Some(-6.0)]),
            ("div(x, 2.0)", [Some(3.0), None, Some(-1.5)]),
            ("div(2.0, x)", [Some(1.0 / 3.0), None, Some(-2.0 / 3.0)]),
            ("add(-2, x)", [Some(4.0), None, Some(-5.0)]),
            ("mul(3, add(-2, x))", [Some(12.0), None, Some(-15.0)]),
        ] {
            let output = fit(source, &data);
            assert_numeric_output(
                output.expression(crate::Role::Independent).unwrap().frame(),
                source,
                &expected,
            );
        }
    }

    #[test]
    fn numeric_arguments_use_current_input_height_including_empty_input() {
        let training = polars::df!("x" => [1.0, 2.0]).unwrap();
        for (source, expected_value) in [
            ("mul(2, x)", 8.0),
            ("div(x, 2.0)", 2.0),
            ("mul(3, add(-2, x))", 6.0),
            // Calls without a column
            ("mul(add(2, 3), x)", 20.0),
            ("sub(x, mul(3, add(-1, 2)))", 1.0),
        ] {
            let fitted = fit(source, &training);
            for height in [0, 1, 4] {
                let input = polars::df!("x" => vec![4.0; height]).unwrap();
                let expected = vec![Some(expected_value); height];
                let transformed = fitted.transform(&input).unwrap();
                assert_numeric_output(
                    transformed
                        .expression(crate::Role::Independent)
                        .unwrap()
                        .frame(),
                    source,
                    &expected,
                );

                let refitted = fit(source, &input);
                assert_numeric_output(
                    refitted
                        .expression(crate::Role::Independent)
                        .unwrap()
                        .frame(),
                    source,
                    &expected,
                );
            }
        }
    }

    #[test]
    fn numeric_arguments_do_not_read_numeric_named_columns() {
        let data = polars::df!("x" => [3.0, 4.0], "2" => [10.0, 20.0]).unwrap();
        for (source, expected) in [
            ("mul(2, x)", [Some(6.0), Some(8.0)]),
            ("mul(`2`, x)", [Some(30.0), Some(80.0)]),
        ] {
            let output = fit(source, &data);
            assert_numeric_output(
                output.expression(crate::Role::Independent).unwrap().frame(),
                source,
                &expected,
            );
        }
    }

    #[test]
    fn sqrt_preserves_row_order_nulls_and_domain_behavior() {
        let data = polars::df!("x" => [Some(9.0), Some(1.0), Some(4.0), None, Some(-1.0)]).unwrap();
        let output = fit("sqrt(x)", &data);
        assert_numeric_output(
            output.expression(crate::Role::Independent).unwrap().frame(),
            "sqrt(x)",
            // A row in which a factor is not finite is null
            &[Some(3.0), Some(1.0), Some(2.0), None, None],
        );
    }

    #[test]
    fn pow_raises_to_scalar_and_column_powers() {
        let data = polars::df!("x" => [2_i32, 3], "k" => [3.0, 0.5]).unwrap();
        for (source, expected) in [
            ("pow(x, 2)", [Some(4.0), Some(9.0)]),
            ("pow(x, k)", [Some(8.0), Some(3.0_f64.sqrt())]),
        ] {
            let output = fit(source, &data);
            let frame = output.expression(crate::Role::Independent).unwrap().frame();
            assert_numeric_output(frame, source, &expected);
        }
    }

    #[test]
    fn add_accepts_repeated_arguments_and_mixed_numeric_types() {
        let data = polars::df!("x" => [3_i32, 1], "y" => [Some(0.5_f32), None]).unwrap();
        let output = fit("add(x, y, x)", &data);
        assert_numeric_output(
            output.expression(crate::Role::Independent).unwrap().frame(),
            "add(x, x, y)",
            &[Some(6.5), None],
        );
    }

    #[test]
    fn sub_preserves_argument_order_and_associates_left() {
        let data = polars::df!("x" => [10, 3], "y" => [3, 10], "z" => [2, 1]).unwrap();
        let output = fit("sub(x, y, z)", &data);
        assert_numeric_output(
            output.expression(crate::Role::Independent).unwrap().frame(),
            "sub(x, y, z)",
            &[Some(5.0), Some(-8.0)],
        );
    }

    #[test]
    fn mul_multiplies_all_arguments() {
        let data = polars::df!("x" => [2, 3], "y" => [3, 4], "z" => [4, 5]).unwrap();
        let output = fit("mul(x, y, z)", &data);
        assert_numeric_output(
            output.expression(crate::Role::Independent).unwrap().frame(),
            "mul(x, y, z)",
            &[Some(24.0), Some(60.0)],
        );
    }

    #[test]
    fn div_preserves_argument_order_and_associates_left() {
        let data = polars::df!("x" => [24, 3], "y" => [3, 24], "z" => [2, 2]).unwrap();
        let output = fit("div(x, y, z)", &data);
        assert_numeric_output(
            output.expression(crate::Role::Independent).unwrap().frame(),
            "div(x, y, z)",
            &[Some(4.0), Some(0.0625)],
        );
    }

    #[test]
    fn expression_functions_validate_arity_and_reject_keywords() {
        let data = polars::df!("x" => [1.0]).unwrap();
        for source in ["sqrt()", "sqrt(x, x)", "add()", "add(x)", "sub()", "sub(x)"] {
            let specification = crate::parse(&format!("x ~ {source} - 1")).unwrap();
            assert!(
                matches!(
                    specification.fit(&data, ColumnSelection::FullRank),
                    Err(crate::ModelError::Validation(
                        crate::ValidationError::InvalidArgumentCount { .. }
                    ))
                ),
                "{source}"
            );
        }
        for source in ["sqrt(x, base=2)", "add(x, x, base=2)", "sub(x, x, base=2)"] {
            assert!(parse_expression.parse(source).is_err(), "{source}");
        }
    }

    #[test]
    fn repeated_expression_factors_are_deduplicated() {
        let [expected]: [_; 1] = parse_expression
            .parse("log(x)")
            .unwrap()
            .try_into()
            .expect("expected one expression");
        assert_eq!(
            parse_expression.parse("log(x) + log(x)").unwrap(),
            vec![expected],
        );
    }

    #[test]
    fn expression_rejects_output_with_wrong_row_count() {
        let transform = ExpressionTransform {
            name: "first",
            build: ExpressionBuilder::Unary(Expr::first),
            ..ExpressionTransform::LOG
        };
        let inputs = prepare(&[Column::new("x".into(), [1.0, 2.0])]);
        assert!(matches!(
            transform.transform(&inputs),
            Err(TransformError::Polars(PolarsError::ShapeMismatch(_)))
        ));
    }

    #[test]
    fn numeric_transforms_report_expected_and_actual_input_counts() {
        for (transform, count, expected) in [
            (
                ExpressionTransform::LOG,
                0,
                "number of input columns: expected exactly 1, received 0",
            ),
            (
                ExpressionTransform::LOG,
                2,
                "number of input columns: expected exactly 1, received 2",
            ),
            (
                ExpressionTransform::ADD,
                1,
                "number of input columns: expected at least 2, received 1",
            ),
        ] {
            let inputs = prepare(&vec![Column::new("x".into(), [1.0, 2.0]); count]);
            let Err(error @ TransformError::InputCountMismatch { .. }) =
                transform.transform(&inputs)
            else {
                panic!("expected InputCountMismatch");
            };
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn functions_compute_their_values() {
        let data = df!("e" => [std::f64::consts::E], "one" => [1.0], "nine" => [9.0]).unwrap();
        for (source, expected) in [
            ("log(e)", 1.0),
            ("exp(one)", std::f64::consts::E),
            ("sqrt(nine)", 3.0),
        ] {
            assert_eq!(evaluate(source, &data), [Some(expected)], "{source}");
        }
    }

    #[test]
    fn missing_arguments_give_missing_values() {
        let data = df!("x" => [None::<f64>]).unwrap();
        for source in ["log(x)", "exp(x)", "sqrt(x)", "add(1, x)"] {
            assert_eq!(evaluate(source, &data), [None], "{source}");
        }
    }

    #[test]
    fn rows_outside_the_domain_or_range_are_invalid() {
        let data = df!("zero" => [0.0], "negative" => [-1.0], "large" => [1e3]).unwrap();
        for source in ["log(zero)", "log(negative)", "sqrt(negative)", "exp(large)"] {
            let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
            let models = models.fit(&data, ColumnSelection::All).unwrap();
            assert_eq!(models.is_valid().unwrap().get(0), Some(false), "{source}");
        }
    }

    #[test]
    fn every_numeric_type_is_accepted() {
        for x in [
            Column::new("x".into(), [4_u8]),
            Column::new("x".into(), [4_i64]),
            Column::new("x".into(), [4_f32]),
        ] {
            assert_eq!(evaluate("sqrt(x)", &x.into_frame()), [Some(2.0)]);
        }
    }
}
