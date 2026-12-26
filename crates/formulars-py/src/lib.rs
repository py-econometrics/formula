use formulars::{ColumnSelection, SelectionError};
use polars::prelude::{Column, DataFrame, IntoSeries, PlSmallStr, Scalar};
use pyo3::exceptions::{PyIndexError, PyKeyError, PySyntaxError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyIterator, PyList, PyString, PyTuple, PyType};
use pyo3_polars::{PyDataFrame, PySeries};
use std::collections::BTreeSet;
use std::sync::Arc;

#[pymodule]
mod _formulars {
    #[pymodule_export]
    use super::{
        Factor, FactorContribution, FittedFixedEffect, FittedFormula, FittedFormulas, FittedTerm,
        FixedEffect, FixedEffectEncoding, Formula, FormulaColumn, Formulas, Role, Term,
        TransformCall, TransformState, parse, parse_many,
    };

    /// Converts `data` to a Rust `DataFrame` and back to Python without evaluating any formula.
    ///
    /// The boundary tests in `python/tests/test_boundary.py` call this function.
    #[cfg(feature = "testing")]
    #[pyo3::pyfunction(name = "_roundtrip")]
    fn roundtrip(data: pyo3_polars::PyDataFrame) -> pyo3_polars::PyDataFrame {
        data
    }
}

/// Skip columns of a Python `DataFrame` that are not needed
fn read_columns(data: &Bound<'_, PyAny>, names: &BTreeSet<PlSmallStr>) -> PyResult<DataFrame> {
    // `data[[]]` would return every column without its rows
    if names.is_empty() {
        return Ok(DataFrame::empty_with_height(data.len()?));
    }
    let names = names.iter().map(PlSmallStr::as_str).collect::<Vec<_>>();
    let PyDataFrame(selected) = data.get_item(names).map_err(value_error)?.extract()?;
    Ok(selected)
}

#[pyfunction]
fn parse(formulas: &str) -> PyResult<Formulas> {
    formulars::parse(formulas)
        .map(|inner| Formulas { inner })
        .map_err(syntax_error)
}

#[pyfunction]
fn parse_many(formulas: Vec<String>) -> PyResult<Formulas> {
    formulars::parse_many(formulas.iter().map(String::as_str))
        .map(|inner| Formulas { inner })
        .map_err(syntax_error)
}

#[pyclass(frozen, module = "formulars")]
struct Formula {
    inner: formulars::Formula,
}

impl Formula {
    fn fixed_effect_terms(&self) -> impl Iterator<Item = FixedEffect> {
        self.inner
            .terms(formulars::Role::FixedEffect)
            .iter()
            .filter_map(FixedEffect::new)
    }
}

#[pymethods]
impl Formula {
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Formulas, usize))> {
        let inner = std::iter::once(self.inner.clone()).collect();
        let getitem = py.import("operator")?.getattr("getitem")?;
        Ok((getitem, (Formulas { inner }, 0)))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(py, "Formula", [self.inner.to_string()], false)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn terms<'py>(&self, py: Python<'py>, role: Role) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.terms(role.into()).iter().map(Term::from))
    }

    fn children(&self, role: Role) -> Formulas {
        Formulas {
            inner: self.inner.children(role.into()).iter().cloned().collect(),
        }
    }

    #[getter]
    fn fixed_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.fixed_effect_terms().collect::<Vec<_>>())
    }

    fn fixed_effect(&self, name: &str) -> PyResult<FixedEffect> {
        self.fixed_effect_terms()
            .find(|effect| effect.effect().render() == name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
}

#[pyclass(frozen, module = "formulars")]
struct Formulas {
    inner: formulars::Formulas,
}

#[pymethods]
impl Formulas {
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Vec<String>,))> {
        let sources = self.inner.iter().map(ToString::to_string).collect();
        Ok((py.import("formulars")?.getattr("parse")?, (sources,)))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "Formulas",
            self.inner.iter().map(ToString::to_string),
            true,
        )
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, key: FormulaKey) -> PyResult<Formula> {
        let inner = match &key {
            FormulaKey::Index(index) => position(*index, self.inner.len())
                .and_then(|index| self.inner.iter().nth(index))
                .ok_or_else(|| PyIndexError::new_err("formula index out of range"))?,
            FormulaKey::Formula(source) => self
                .inner
                .get_by_str(source)
                .map_err(syntax_error)?
                .ok_or_else(|| PyKeyError::new_err(source.clone()))?,
        };
        let inner = inner.clone();
        Ok(Formula { inner })
    }

    #[pyo3(signature = (data, full_rank = true))]
    fn fit(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        full_rank: bool,
    ) -> PyResult<FittedFormulas> {
        let data = read_columns(data, &self.inner.input_names())?;
        let selection = if full_rank {
            ColumnSelection::FullRank
        } else {
            ColumnSelection::All
        };
        py.detach(|| self.inner.fit(&data, selection))
            .map(|inner| FittedFormulas { inner })
            .map_err(value_error)
    }
}

#[pyclass(frozen, module = "formulars")]
struct FittedFormulas {
    inner: formulars::FittedFormulas,
}

#[pymethods]
impl FittedFormulas {
    #[new]
    fn new(saved: &[u8]) -> PyResult<Self> {
        formulars::FittedFormulas::restore(saved)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyType>, (Bound<'py, PyBytes>,))> {
        let saved = self
            .inner
            .save()
            .map_err(|error| PyTypeError::new_err(error.to_string()))?;
        Ok((py.get_type::<Self>(), (PyBytes::new(py, &saved),)))
    }

    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "FittedFormulas",
            self.inner.iter().map(|model| model.formula().to_string()),
            true,
        )
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, key: FormulaKey) -> PyResult<FittedFormula> {
        let inner = match &key {
            FormulaKey::Index(index) => position(*index, self.inner.len())
                .and_then(|index| self.inner.iter().nth(index))
                .ok_or_else(|| PyIndexError::new_err("model index out of range"))?,
            FormulaKey::Formula(source) => self
                .inner
                .get_by_str(source)
                .map_err(syntax_error)?
                .ok_or_else(|| PyKeyError::new_err(source.clone()))?,
        };
        let inner = inner.clone();
        Ok(FittedFormula { inner })
    }

    fn transform(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let data = read_columns(data, &self.inner.input_names())?;
        py.detach(|| self.inner.transform(&data))
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    fn select(&self, roles: RoleSelection) -> PyResult<Self> {
        let roles = roles.into_roles();

        self.inner
            .select(&roles)
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }

    fn is_valid(&self) -> PyResult<PySeries> {
        self.inner
            .is_valid()
            .map(|valid| PySeries(valid.into_series()))
            .map_err(value_error)
    }
}

#[pyclass(frozen, module = "formulars")]
struct FittedFormula {
    inner: formulars::FittedFormula,
}

#[pymethods]
impl FittedFormula {
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (FittedFormulas, usize))> {
        let inner = self.inner.clone().into();
        let getitem = py.import("operator")?.getattr("getitem")?;
        Ok((getitem, (FittedFormulas { inner }, 0)))
    }

    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "FittedFormula",
            [self.inner.formula().to_string()],
            false,
        )
    }

    #[getter]
    fn formula(&self) -> String {
        self.inner.formula().to_string()
    }

    fn frame(&self) -> PyResult<PyDataFrame> {
        self.inner.frame().map(PyDataFrame).map_err(value_error)
    }

    fn is_valid(&self) -> PyResult<PySeries> {
        self.inner
            .is_valid()
            .map(|valid| PySeries(valid.into_series()))
            .map_err(value_error)
    }

    fn transform(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let data = read_columns(data, &self.inner.input_names())?;
        py.detach(|| self.inner.transform(&data))
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    fn select(&self, roles: RoleSelection) -> PyResult<Self> {
        let roles = roles.into_roles();

        self.inner
            .select(&roles)
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }

    fn select_terms(&self, source: &str, role: Role) -> PyResult<Self> {
        self.inner
            .select_terms(source, role.into())
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }

    fn children(&self, role: Role) -> FittedFormulas {
        FittedFormulas {
            inner: self.inner.children(role.into()).clone(),
        }
    }

    fn columns<'py>(&self, py: Python<'py>, role: Role) -> PyResult<Bound<'py, PyTuple>> {
        let columns = self.inner.columns(role.into()).map_err(selection_error)?;

        PyTuple::new(py, columns.map(FormulaColumn::from).collect::<Vec<_>>())
    }

    fn terms<'py>(&self, py: Python<'py>, role: Role) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.inner.terms(role.into()).iter().map(FittedTerm::from),
        )
    }

    #[getter]
    fn fixed_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.iter_fixed_effects().collect::<Vec<_>>())
    }

    fn fixed_effect(&self, name: &str) -> PyResult<FittedFixedEffect> {
        self.iter_fixed_effects()
            .find(|effect| effect.inner.render() == name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
}

impl FittedFormula {
    fn iter_fixed_effects(&self) -> impl Iterator<Item = FittedFixedEffect> {
        self.inner
            .terms(formulars::Role::FixedEffect)
            .iter()
            .filter_map(formulars::FittedTerm::as_fixed_effect)
            .map(|inner| FittedFixedEffect { inner })
    }
}

#[pyclass(frozen, eq, from_py_object, module = "formulars")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Dependent,
    Independent,
    FixedEffect,
}

#[pymethods]
impl Role {
    fn __reduce__(&self) -> &'static str {
        match self {
            Self::Dependent => "Role.Dependent",
            Self::Independent => "Role.Independent",
            Self::FixedEffect => "Role.FixedEffect",
        }
    }
}

impl From<Role> for formulars::Role {
    fn from(role: Role) -> Self {
        match role {
            Role::Dependent => Self::Dependent,
            Role::Independent => Self::Independent,
            Role::FixedEffect => Self::FixedEffect,
        }
    }
}

#[derive(FromPyObject)]
enum RoleSelection {
    Single(Role),
    Multiple(Vec<Role>),
}

impl RoleSelection {
    fn into_roles(self) -> Vec<formulars::Role> {
        match self {
            Self::Single(role) => vec![role.into()],
            Self::Multiple(roles) => roles.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(FromPyObject)]
enum FormulaKey {
    Index(isize),
    Formula(String),
}

fn position(index: isize, length: usize) -> Option<usize> {
    if index < 0 {
        length.checked_add_signed(index)
    } else {
        Some(index as usize)
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct TransformCall {
    factor: Arc<formulars::Factor>,
}

impl TransformCall {
    fn call(&self) -> formulars::TransformCall<'_> {
        self.factor
            .call()
            .expect("a transform call wraps a factor that calls a transform")
    }
}

#[pymethods]
impl TransformCall {
    fn __repr__(&self) -> String {
        self.factor.render()
    }

    #[getter]
    fn name(&self) -> &str {
        self.call().name()
    }

    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.call().inputs().map(Factor::from).collect::<Vec<_>>(),
        )
    }

    #[getter]
    fn parameters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let parameters = PyDict::new(py);

        for (name, value) in &self.call().parameters() {
            parameters.set_item(name, parameter_to_python(py, value)?)?;
        }

        Ok(parameters)
    }

    #[getter]
    fn state(&self) -> Option<TransformState> {
        self.call().state().map(|inner| TransformState { inner })
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct TransformState {
    inner: formulars::TransformState,
}

#[pymethods]
impl TransformState {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "TransformState",
            self.inner.iter().map(|(name, _)| name.to_owned()),
            false,
        )
    }

    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        let value = self
            .inner
            .get(name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))?;

        match value {
            formulars::StateValue::Scalar(value) => scalar_to_python(py, value),
            formulars::StateValue::DataFrame(frame) => {
                Ok(PyDataFrame(frame.clone()).into_pyobject(py)?.unbind())
            }
        }
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let names = self.inner.iter().map(|(name, _)| name).collect::<Vec<_>>();
        PyTuple::new(py, names)?.try_iter()
    }

    fn __len__(&self) -> usize {
        self.inner.iter().count()
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct Factor {
    inner: Arc<formulars::Factor>,
}

impl From<&Arc<formulars::Factor>> for Factor {
    fn from(factor: &Arc<formulars::Factor>) -> Self {
        Self {
            inner: Arc::clone(factor),
        }
    }
}

#[pymethods]
impl Factor {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn column(&self) -> Option<&str> {
        self.inner.column()
    }

    #[getter]
    fn literal(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .literal()
            .map(|value| scalar_to_python(py, value))
            .transpose()
    }

    #[getter]
    fn call(&self) -> Option<TransformCall> {
        self.inner.call().map(|_| TransformCall {
            factor: Arc::clone(&self.inner),
        })
    }
}

#[pyclass(frozen, module = "formulars")]
struct Term {
    inner: formulars::Term,
}

impl From<&formulars::Term> for Term {
    fn from(term: &formulars::Term) -> Self {
        Self {
            inner: term.clone(),
        }
    }
}

#[pymethods]
impl Term {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.inner.factors())
    }

    #[getter]
    fn fixed_effect(&self) -> Option<FixedEffect> {
        FixedEffect::new(&self.inner)
    }
}

#[pyclass(frozen, module = "formulars")]
struct FittedTerm {
    inner: formulars::FittedTerm,
}

impl From<&formulars::FittedTerm> for FittedTerm {
    fn from(term: &formulars::FittedTerm) -> Self {
        Self {
            inner: term.clone(),
        }
    }
}

#[pymethods]
impl FittedTerm {
    fn __repr__(&self) -> String {
        self.inner.term().render()
    }

    #[getter]
    fn factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.inner.factors())
    }

    #[getter]
    fn columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.inner
                .columns()
                .map(FormulaColumn::from)
                .collect::<Vec<_>>(),
        )
    }

    #[getter]
    fn fixed_effect(&self) -> Option<FittedFixedEffect> {
        self.inner
            .as_fixed_effect()
            .map(|inner| FittedFixedEffect { inner })
    }
}

#[pyclass(frozen, module = "formulars")]
struct FormulaColumn {
    data: Column,
    term: formulars::Term,
    contributions: Vec<FactorContribution>,
}

impl From<formulars::FormulaColumn<'_>> for FormulaColumn {
    fn from(column: formulars::FormulaColumn<'_>) -> Self {
        Self {
            data: column.data().clone(),
            term: column.term().clone(),
            contributions: column
                .contributions()
                .map(|contribution| FactorContribution {
                    inner: contribution.clone(),
                })
                .collect(),
        }
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct FixedEffect {
    term: formulars::Term,
}

impl FixedEffect {
    fn new(term: &formulars::Term) -> Option<Self> {
        term.as_fixed_effect()
            .is_some()
            .then(|| Self { term: term.clone() })
    }

    fn effect(&self) -> formulars::FixedEffect<'_> {
        self.term
            .as_fixed_effect()
            .expect("`new` only accepts fixed-effect terms")
    }
}

#[pymethods]
impl FixedEffect {
    fn __repr__(&self) -> String {
        self.effect().render()
    }

    #[getter]
    fn group<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.effect().group())
    }

    #[getter]
    fn loadings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.effect().loadings())
    }

    #[getter]
    fn intercept(&self) -> bool {
        self.effect().intercept()
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct FittedFixedEffect {
    inner: formulars::FittedFixedEffect,
}

#[pymethods]
impl FittedFixedEffect {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn effect(&self) -> FixedEffect {
        FixedEffect {
            term: self.inner.term().clone(),
        }
    }

    #[getter]
    fn codes(&self) -> PySeries {
        PySeries(self.inner.codes().as_materialized_series().clone())
    }

    #[getter]
    fn loadings(&self) -> PyDataFrame {
        PyDataFrame(self.inner.loadings().clone())
    }

    #[getter]
    fn intercept(&self) -> bool {
        self.inner.intercept()
    }

    #[getter]
    fn encoding(&self) -> FixedEffectEncoding {
        FixedEffectEncoding {
            inner: self.inner.encoding().clone(),
        }
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct FixedEffectEncoding {
    inner: formulars::IntegerEncodingState,
}

#[pymethods]
impl FixedEffectEncoding {
    fn __repr__(&self) -> String {
        self.inner
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>()
            .join(":")
    }

    #[getter]
    fn codes(&self) -> PyDataFrame {
        PyDataFrame(self.inner.codes())
    }

    #[getter]
    fn levels(&self) -> PyDataFrame {
        PyDataFrame(self.inner.levels())
    }
}

#[pymethods]
impl FormulaColumn {
    fn __repr__(&self) -> &str {
        self.data.name()
    }

    #[getter]
    fn data(&self) -> PySeries {
        PySeries(self.data.as_materialized_series().clone())
    }

    #[getter]
    fn term<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.term.factors())
    }

    #[getter]
    fn contributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.contributions.iter().cloned())
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct FactorContribution {
    inner: formulars::FactorContribution,
}

#[pymethods]
impl FactorContribution {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn factor(&self) -> Factor {
        Factor::from(self.inner.factor())
    }

    #[getter]
    fn key(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        component_key_to_python(py, self.inner.key())
    }
}

fn value_error(error: impl ToString) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn syntax_error(error: impl ToString) -> PyErr {
    PySyntaxError::new_err(error.to_string())
}

fn selection_error(error: SelectionError) -> PyErr {
    match &error {
        SelectionError::EmptySelection | SelectionError::Frame(_) => value_error(error),
        SelectionError::InvalidQuery(_) => syntax_error(error),
        SelectionError::MissingRole(_) | SelectionError::MissingTerm(_) => {
            PyKeyError::new_err(error.to_string())
        }
    }
}

/// `class('a', 'b')`, quoting each item as a Python string and capping long sequences as polars does.
/// With `multiline`, each item is on its own line.
fn repr(
    py: Python<'_>,
    class: &str,
    items: impl IntoIterator<Item = String>,
    multiline: bool,
) -> PyResult<String> {
    const MAX_ITEMS: usize = 10;
    let mut items = items
        .into_iter()
        .map(|item| Ok(PyString::new(py, &item).repr()?.to_string()))
        .collect::<PyResult<Vec<_>>>()?;
    if items.len() > MAX_ITEMS {
        items.splice(MAX_ITEMS / 2..items.len() - MAX_ITEMS / 2, ["…".to_owned()]);
    }
    if multiline && !items.is_empty() {
        return Ok(format!("{class}(\n  {}\n)", items.join(",\n  ")));
    }

    Ok(format!("{class}({})", items.join(", ")))
}

fn factors_to_python<'py>(
    py: Python<'py>,
    factors: &[Arc<formulars::Factor>],
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, factors.iter().map(Factor::from))
}

fn parameter_to_python(py: Python<'_>, value: &formulars::ParameterValue) -> PyResult<Py<PyAny>> {
    match value {
        formulars::ParameterValue::Scalar(value) => scalar_to_python(py, value),
        formulars::ParameterValue::List(values) => {
            let values = values
                .iter()
                .map(|value| scalar_to_python(py, value))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, values)?.into_any().unbind())
        }
        formulars::ParameterValue::Map(entries) => {
            let map = PyDict::new(py);
            for (name, value) in entries {
                map.set_item(name.as_str(), parameter_to_python(py, value)?)?;
            }
            Ok(map.into_any().unbind())
        }
    }
}

fn scalar_to_python(py: Python<'_>, value: &Scalar) -> PyResult<Py<PyAny>> {
    PySeries(value.clone().into_series("".into()))
        .into_pyobject(py)?
        .call_method0("item")
        .map(Bound::unbind)
}

fn component_key_to_python(py: Python<'_>, key: &formulars::ComponentKey) -> PyResult<Py<PyAny>> {
    match key {
        formulars::ComponentKey::None => Ok(py.None()),
        formulars::ComponentKey::Scalar(value) => scalar_to_python(py, value),
        formulars::ComponentKey::Tuple(keys) => {
            let items = keys
                .iter()
                .map(|key| component_key_to_python(py, key))
                .collect::<PyResult<Vec<_>>>()?;

            Ok(PyTuple::new(py, items)?.into_any().unbind())
        }
    }
}
