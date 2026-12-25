use super::input::{PreparedInput, output_column_name, validate_numeric_field};
use super::{ArgumentCount, ParameterValue, TransformDefinition, call_name};
use crate::{ComponentKey, TransformError};
use polars::prelude::{Column, DataFrame, DataType, PlSmallStr, Scalar};
use std::collections::BTreeMap;

/// One normalized fixed-effect term with an optional loading and group intercept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GroupedTransform {
    intercept: bool,
    /// The number of loading inputs that follow the group input
    loadings: usize,
}

impl TransformDefinition for GroupedTransform {
    fn name(&self) -> &'static str {
        "G"
    }

    fn expands(&self) -> bool {
        true
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::Exactly(1 + self.loadings)
    }

    fn parameters(&self) -> BTreeMap<&'static str, ParameterValue> {
        BTreeMap::from([(
            Self::INTERCEPT_PARAMETER,
            ParameterValue::Scalar(Scalar::from(self.intercept)),
        )])
    }

    fn call_name(&self, arguments: &[&str]) -> PlSmallStr {
        if self.intercept {
            let intercept = format!("{}=true", Self::INTERCEPT_PARAMETER);
            call_name(
                self.name(),
                arguments.iter().copied().chain([intercept.as_str()]),
            )
        } else {
            call_name(self.name(), arguments.iter().copied())
        }
    }
}

impl GroupedTransform {
    const INTERCEPT_PARAMETER: &'static str = "intercept";
    const GROUP_KEY: &'static str = "group";
    const LOADING_KEY: &'static str = "loading";

    pub(crate) fn new(intercept: bool, loadings: usize) -> Self {
        Self {
            intercept,
            loadings,
        }
    }

    pub(crate) fn intercept(&self) -> bool {
        self.intercept
    }

    fn validate_inputs<'a>(
        &self,
        inputs: &'a PreparedInput,
    ) -> Result<(&'a Column, &'a [Column]), TransformError> {
        for field in &inputs.fields[1..] {
            validate_numeric_field(field)?;
        }
        let (group, loadings) = inputs.frame.columns().split_at(1);
        Ok((&group[0], loadings))
    }

    pub(crate) fn components(&self) -> Vec<ComponentKey> {
        let group = ComponentKey::Scalar(Scalar::from(PlSmallStr::from_static(Self::GROUP_KEY)));
        let loadings = (1..=self.loadings).map(|position| {
            ComponentKey::Tuple(vec![
                ComponentKey::Scalar(Scalar::from(PlSmallStr::from_static(Self::LOADING_KEY))),
                ComponentKey::Scalar(Scalar::from(position as u64)),
            ])
        });
        std::iter::once(group).chain(loadings).collect()
    }

    pub(crate) fn transform(&self, inputs: &PreparedInput) -> Result<DataFrame, TransformError> {
        let (group, loadings) = self.validate_inputs(inputs)?;
        let group = group.clone().with_name(output_column_name(0));
        let height = group.len();
        let mut columns = vec![group];
        // Loadings after groups
        for (index, loading) in loadings.iter().enumerate() {
            columns.push(
                loading
                    .cast(&DataType::Float64)?
                    .with_name(output_column_name(index + 1)),
            );
        }

        Ok(DataFrame::new(height, columns)?)
    }
}

#[cfg(test)]
mod tests {
    use crate::{ColumnSelection, ModelError, Role};
    use polars::prelude::{Column, DataFrame, DataType, df};

    /// The loadings of the fixed effect `source`
    fn loadings(source: &str, data: &DataFrame) -> Result<DataFrame, ModelError> {
        let models = crate::parse(&format!("0 ~ 0 | {source}")).unwrap();
        let models = models.fit(data, ColumnSelection::All)?;
        let model = models.iter().next().unwrap();
        let effect = model.terms(Role::FixedEffect)[0].as_fixed_effect();
        Ok(effect.unwrap().loadings().clone())
    }

    #[test]
    fn loadings_are_floats() {
        let data = df!("g" => ["a", "b"], "x" => [1, 2], "z" => [0.5_f32, 1.5]).unwrap();
        let loadings = loadings("g[x, z]", &data).unwrap();
        let values = loadings
            .columns()
            .iter()
            .map(|column| column.f64().unwrap());
        let values = values.map(|column| column.to_vec()).collect::<Vec<_>>();
        assert_eq!(values, [[1.0, 2.0].map(Some), [0.5, 1.5].map(Some)]);
    }

    #[test]
    fn a_column_can_be_the_group_and_its_loading() {
        let data = df!("x" => [1, 2]).unwrap();
        assert!(loadings("x[x]", &data).is_ok());
    }

    #[test]
    fn loadings_must_be_numeric() {
        let mut data = df!("g" => ["a", "b"], "x" => [1, 2]).unwrap();
        for dtype in [
            DataType::String,
            DataType::Boolean,
            DataType::Date,
            DataType::Null,
        ] {
            let z = Column::new("z".into(), [1, 0]).cast(&dtype).unwrap();
            data.with_column(z).unwrap();
            assert!(loadings("g[x, z]", &data).is_err(), "{dtype}");
        }
    }
}
