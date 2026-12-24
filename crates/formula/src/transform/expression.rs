use super::input::{PreparedInput, output_column_name, validate_numeric_field};
use super::{ArgumentCount, TransformDefinition, TransformError};
use polars::error::PolarsError;
use polars::prelude::{
    ChunkApply, DataFrame, DataType, Expr, Field, IntoColumn, IntoLazy, col, lit,
};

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

/// Applies `function` to each value; `Expr::log` divides two logarithms, so it is not exact for
/// powers of the base
fn map_values(input: &Expr, function: fn(f64) -> f64) -> Expr {
    input.clone().map(
        move |column| Ok(column.f64()?.apply_values(function).into_column()),
        |_, field| Ok(field.clone()),
    )
}

impl ExpressionTransform {
    pub(crate) const LOG: Self = Self {
        name: "log",
        input_policy: InputPolicy::NumericFloat64,
        build: ExpressionBuilder::Unary(|x| x.log(lit(std::f64::consts::E))),
    };

    pub(crate) const LOG2: Self = Self {
        name: "log2",
        argument_count: ArgumentCount::Exactly(1),
        input_policy: InputPolicy::NumericFloat64,
        build: |inputs| Ok(map_values(&inputs[0], f64::log2)),
    };

    pub(crate) const LOG10: Self = Self {
        name: "log10",
        argument_count: ArgumentCount::Exactly(1),
        input_policy: InputPolicy::NumericFloat64,
        build: |inputs| Ok(map_values(&inputs[0], f64::log10)),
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

    pub(crate) const ABS: Self = Self {
        name: "abs",
        argument_count: ArgumentCount::Exactly(1),
        input_policy: InputPolicy::NumericFloat64,
        build: |inputs| Ok(inputs[0].clone().abs()),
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
    use crate::transform::{FactorData, Transform};
    use polars::prelude::Column;
    use polars::prelude::DataFrame;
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
    fn logarithms_and_absolute_values_keep_nulls() {
        let data = polars::df!("x" => [Some(1000), Some(1), None]).unwrap();
        for (source, expected) in [
            ("log2(x)", [Some(1000_f64.log2()), Some(0.0), None]),
            ("log10(x)", [Some(3.0), Some(0.0), None]),
            ("abs(sub(x, 3))", [Some(997.0), Some(2.0), None]),
        ] {
            let output = fit(source, &data);
            let frame = output.expression(crate::Role::Independent).unwrap().frame();
            let actual = frame.columns()[0].f64().unwrap().iter().collect::<Vec<_>>();
            assert_eq!(actual, expected, "{source}");
        }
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
    fn log_computes_natural_log_and_preserves_nulls() -> Result<(), TransformError> {
        let input = [Column::new(
            "x".into(),
            [Some(1.0), Some(std::f64::consts::E), None],
        )]
        .map(FactorData::from);
        let transform = Transform::Expression(ExpressionTransform::LOG);

        assert!(!transform.expands());
        let (transform, _) = transform.fit_transform(&input.each_ref())?;
        assert_numeric_values(
            &transform.transform(&input.each_ref()).unwrap().frame(),
            &[Some(0.0), Some(1.0), None],
        );
        Ok(())
    }

    #[test]
    fn exp_computes_exponential_and_preserves_nulls() -> Result<(), TransformError> {
        let input = [Column::new(
            "x".into(),
            [Some(0.0), Some(1.0), Some(-1.0), None],
        )]
        .map(FactorData::from);
        let transform = Transform::Expression(ExpressionTransform::EXP);

        assert!(!transform.expands());
        let (transform, _) = transform.fit_transform(&input.each_ref())?;
        assert_numeric_values(
            &transform.transform(&input.each_ref()).unwrap().frame(),
            &[
                Some(1.0),
                Some(std::f64::consts::E),
                Some(1.0 / std::f64::consts::E),
                None,
            ],
        );
        Ok(())
    }

    #[test]
    fn numeric_transforms_accept_numeric_widths_without_fit() -> Result<(), TransformError> {
        let cases = [
            [Column::new("x".into(), [1_i32, 2])],
            [Column::new("x".into(), [1_i64, 2])],
            [Column::new("x".into(), [1_u32, 2])],
            [Column::new("x".into(), [1_u64, 2])],
            [Column::new("x".into(), [1.0_f32, 2.0])],
            [Column::new("x".into(), [1.0_f64, 2.0])],
        ];

        for input in cases.map(|case| case.map(FactorData::from)) {
            assert_numeric_values(
                &Transform::Expression(ExpressionTransform::LOG)
                    .transform(&input.each_ref())
                    .unwrap()
                    .frame(),
                &[Some(0.0), Some(std::f64::consts::LN_2)],
            );
            assert_numeric_values(
                &Transform::Expression(ExpressionTransform::EXP)
                    .transform(&input.each_ref())
                    .unwrap()
                    .frame(),
                &[Some(std::f64::consts::E), Some(std::f64::consts::E.powi(2))],
            );
        }
        Ok(())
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
    fn numeric_transforms_reject_strings_and_booleans() {
        let cases = [
            [Column::new("x".into(), ["1", "2"])],
            [Column::new("x".into(), [true, false])],
        ];

        for input in cases.map(|case| case.map(FactorData::from)) {
            for transform in [
                Transform::Expression(ExpressionTransform::LOG),
                Transform::Expression(ExpressionTransform::EXP),
            ] {
                assert!(matches!(
                    transform.fit_transform(&input.each_ref()),
                    Err(TransformError::NonNumericInput { .. })
                ));
                assert!(matches!(
                    transform.transform(&input.each_ref()),
                    Err(crate::FitError::Transform(
                        TransformError::NonNumericInput { .. }
                    ))
                ));
            }
        }
    }

    #[test]
    fn numeric_transforms_preserve_empty_and_all_null_inputs() -> Result<(), TransformError> {
        let empty = [Column::new("x".into(), Vec::<f64>::new())].map(FactorData::from);
        let all_null = [Column::new("x".into(), [None::<f64>, None])].map(FactorData::from);

        for transform in [
            Transform::Expression(ExpressionTransform::LOG),
            Transform::Expression(ExpressionTransform::EXP),
        ] {
            assert_numeric_values(
                &transform.transform(&empty.each_ref()).unwrap().frame(),
                &[],
            );
            assert_numeric_values(
                &transform.transform(&all_null.each_ref()).unwrap().frame(),
                &[None, None],
            );
        }
        Ok(())
    }

    #[test]
    fn numeric_transforms_follow_float_domain_and_overflow_behavior() -> Result<(), TransformError>
    {
        let input = [Column::new("x".into(), [-1.0_f64, 0.0, 1.0])].map(FactorData::from);
        assert_numeric_values(
            &Transform::Expression(ExpressionTransform::LOG)
                .transform(&input.each_ref())
                .unwrap()
                .frame(),
            &[Some(f64::NAN), Some(f64::NEG_INFINITY), Some(0.0)],
        );

        let input = [Column::new("x".into(), [1000.0_f64])].map(FactorData::from);
        assert_numeric_values(
            &Transform::Expression(ExpressionTransform::EXP)
                .transform(&input.each_ref())
                .unwrap()
                .frame(),
            &[Some(f64::INFINITY)],
        );
        Ok(())
    }
}
