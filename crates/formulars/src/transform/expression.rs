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
    use crate::{ColumnSelection, ModelError};
    use polars::prelude::{Column, DataFrame, df};

    /// The columns of `source` for `input`, after fitting it on `training`
    fn columns(
        source: &str,
        training: &DataFrame,
        input: &DataFrame,
    ) -> Result<Vec<Vec<Option<f64>>>, ModelError> {
        let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
        let models = models
            .fit(training, ColumnSelection::All)?
            .transform(input)?;
        let frame = models.iter().next().unwrap().frame().unwrap();
        let columns = frame.columns().iter();
        Ok(columns
            .map(|column| column.f64().unwrap().iter().collect())
            .collect())
    }

    /// The only column of `source`, fitted on `data`
    fn evaluate(source: &str, data: &DataFrame) -> Vec<Option<f64>> {
        columns(source, data, data).unwrap().remove(0)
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
    fn operators_combine_all_arguments_from_the_left() {
        let data = df!("x" => [24, 3], "y" => [3, 24], "z" => [2, 2]).unwrap();
        for (source, expected) in [
            ("add(x, y, x)", [51.0, 30.0]),
            ("sub(x, y, z)", [19.0, -23.0]),
            ("mul(x, y, z)", [144.0, 144.0]),
            ("div(x, y, z)", [4.0, 0.0625]),
        ] {
            assert_eq!(evaluate(source, &data), expected.map(Some), "{source}");
        }
    }

    #[test]
    fn pow_raises_each_base_to_its_exponent() {
        let data = df!("x" => [2.0, 9.0], "k" => [3.0, 0.5]).unwrap();
        assert_eq!(evaluate("pow(x, k)", &data), [Some(8.0), Some(3.0)]);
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
    fn literals_have_the_height_of_the_current_input() {
        let training = df!("x" => [1.0, 2.0]).unwrap();
        for height in [0, 3] {
            let input = df!("x" => vec![4.0; height]).unwrap();
            let expected = vec![Some(8.0); height];
            assert_eq!(columns("mul(2, x)", &training, &input).unwrap(), [expected]);
        }
    }

    #[test]
    fn literals_do_not_read_columns_of_the_same_name() {
        let data = df!("x" => [3.0], "2" => [10.0]).unwrap();
        assert_eq!(evaluate("mul(2, x)", &data), [Some(6.0)]);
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
