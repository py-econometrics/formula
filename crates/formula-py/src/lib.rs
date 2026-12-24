use formula::ColumnSelection;
use polars::prelude::{Column, IntoSeries, Scalar};
use pyo3::exceptions::{PyIndexError, PyKeyError, PySyntaxError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyIterator, PyList, PyString, PyTuple, PyType};
use pyo3_polars::{PyDataFrame, PySeries};
use std::sync::Arc;

#[pymodule]
mod _formula {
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

#[pyfunction]
fn parse(formulas: &str) -> PyResult<Formulas> {
    formula::parse(formulas)
        .map(|inner| Formulas { inner })
        .map_err(|error| PySyntaxError::new_err(error.to_string()))
}

#[pyfunction]
fn parse_many(formulas: Vec<String>) -> PyResult<Formulas> {
    formula::parse_many(formulas.iter().map(String::as_str))
        .map(|inner| Formulas { inner })
        .map_err(|error| PySyntaxError::new_err(error.to_string()))
}

#[pyclass(frozen, module = "formula")]
struct Formula {
    inner: formula::Formula,
}

impl Formula {
    fn fixed_effect_terms(&self) -> impl Iterator<Item = FixedEffect> {
        self.inner
            .terms(formula::Role::FixedEffect)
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

#[pyclass(frozen, module = "formula")]
struct Formulas {
    inner: formula::Formulas,
}

#[pymethods]
impl Formulas {
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (Vec<String>,))> {
        let sources = self.inner.iter().map(ToString::to_string).collect();
        Ok((py.import("formula")?.getattr("parse")?, (sources,)))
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
        let inner = match key {
            FormulaKey::Index(index) => {
                let index = if index < 0 {
                    self.inner.len().checked_add_signed(index)
                } else {
                    Some(index as usize)
                };

                index
                    .and_then(|index| self.inner.iter().nth(index))
                    .ok_or_else(|| PyIndexError::new_err("formula index out of range"))?
            }
            FormulaKey::Formula(source) => self
                .inner
                .get_by_str(&source)
                .map_err(|error| PySyntaxError::new_err(error.to_string()))?
                .ok_or_else(|| PyKeyError::new_err(source))?,
        };

        Ok(Formula {
            inner: inner.clone(),
        })
    }

    #[pyo3(signature = (data, full_rank = true))]
    fn fit(&self, py: Python<'_>, data: PyDataFrame, full_rank: bool) -> PyResult<FittedFormulas> {
        let selection = if full_rank {
            ColumnSelection::FullRank
        } else {
            ColumnSelection::All
        };
        py.detach(|| self.inner.fit(&data.0, selection))
            .map(|inner| FittedFormulas { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pyclass(frozen, module = "formula")]
struct FittedFormulas {
    inner: formula::FittedFormulas,
}

#[pymethods]
impl FittedFormulas {
    #[new]
    fn new(saved: &[u8]) -> PyResult<Self> {
        formula::FittedFormulas::restore(saved)
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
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
        let inner = match key {
            FormulaKey::Index(index) => {
                let index = if index < 0 {
                    self.inner.len().checked_add_signed(index)
                } else {
                    Some(index as usize)
                };

                index
                    .and_then(|index| self.inner.iter().nth(index))
                    .ok_or_else(|| PyIndexError::new_err("model index out of range"))?
            }
            FormulaKey::Formula(source) => self
                .inner
                .get_by_str(&source)
                .map_err(|error| PySyntaxError::new_err(error.to_string()))?
                .ok_or_else(|| PyKeyError::new_err(source))?,
        };

        Ok(FittedFormula {
            inner: inner.clone(),
        })
    }

    fn transform(&self, py: Python<'_>, data: PyDataFrame) -> PyResult<Self> {
        py.detach(|| self.inner.transform(&data.0))
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn select(&self, roles: RoleSelection) -> PyResult<Self> {
        let roles = roles.into_roles();

        self.inner
            .select(&roles)
            .map(|inner| Self { inner })
            .map_err(|error| match &error {
                formula::SelectionError::EmptySelection => PyValueError::new_err(error.to_string()),
                formula::SelectionError::MissingRole(_) => PyKeyError::new_err(error.to_string()),
                formula::SelectionError::InvalidQuery(_) => {
                    PySyntaxError::new_err(error.to_string())
                }
                formula::SelectionError::MissingTerm(_) => PyKeyError::new_err(error.to_string()),
                formula::SelectionError::Frame(_) => PyValueError::new_err(error.to_string()),
            })
    }

    fn is_valid(&self) -> PyResult<PySeries> {
        self.inner
            .is_valid()
            .map(|valid| PySeries(valid.into_series()))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

#[pyclass(frozen, module = "formula")]
struct FittedFormula {
    inner: formula::FittedFormula,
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
        self.inner
            .frame()
            .map(PyDataFrame)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn is_valid(&self) -> PyResult<PySeries> {
        self.inner
            .is_valid()
            .map(|valid| PySeries(valid.into_series()))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn transform(&self, py: Python<'_>, data: PyDataFrame) -> PyResult<Self> {
        py.detach(|| self.inner.transform(&data.0))
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn select(&self, roles: RoleSelection) -> PyResult<Self> {
        let roles = roles.into_roles();

        self.inner
            .select(&roles)
            .map(|inner| Self { inner })
            .map_err(|error| match &error {
                formula::SelectionError::EmptySelection => PyValueError::new_err(error.to_string()),
                formula::SelectionError::MissingRole(_) => PyKeyError::new_err(error.to_string()),
                formula::SelectionError::InvalidQuery(_) => {
                    PySyntaxError::new_err(error.to_string())
                }
                formula::SelectionError::MissingTerm(_) => PyKeyError::new_err(error.to_string()),
                formula::SelectionError::Frame(_) => PyValueError::new_err(error.to_string()),
            })
    }

    fn select_terms(&self, source: &str, role: Role) -> PyResult<Self> {
        self.inner
            .select_terms(source, role.into())
            .map(|inner| Self { inner })
            .map_err(|error| match &error {
                formula::SelectionError::EmptySelection => PyValueError::new_err(error.to_string()),
                formula::SelectionError::MissingRole(_) => PyKeyError::new_err(error.to_string()),
                formula::SelectionError::InvalidQuery(_) => {
                    PySyntaxError::new_err(error.to_string())
                }
                formula::SelectionError::MissingTerm(_) => PyKeyError::new_err(error.to_string()),
                formula::SelectionError::Frame(_) => PyValueError::new_err(error.to_string()),
            })
    }

    fn children(&self, role: Role) -> FittedFormulas {
        FittedFormulas {
            inner: self.inner.children(role.into()).clone(),
        }
    }

    fn columns<'py>(&self, py: Python<'py>, role: Role) -> PyResult<Bound<'py, PyTuple>> {
        let columns = self
            .inner
            .columns(role.into())
            .map_err(|error| match &error {
                formula::SelectionError::EmptySelection => PyValueError::new_err(error.to_string()),
                formula::SelectionError::MissingRole(_) => PyKeyError::new_err(error.to_string()),
                formula::SelectionError::InvalidQuery(_) => {
                    PySyntaxError::new_err(error.to_string())
                }
                formula::SelectionError::MissingTerm(_) => PyKeyError::new_err(error.to_string()),
                formula::SelectionError::Frame(_) => PyValueError::new_err(error.to_string()),
            })?;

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
            .terms(formula::Role::FixedEffect)
            .iter()
            .filter_map(formula::FittedTerm::as_fixed_effect)
            .map(|inner| FittedFixedEffect { inner })
    }
}

#[pyclass(frozen, eq, from_py_object, module = "formula")]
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

impl From<Role> for formula::Role {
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
    fn into_roles(self) -> Vec<formula::Role> {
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

#[pyclass(frozen, skip_from_py_object, module = "formula")]
#[derive(Clone, Debug)]
struct TransformCall {
    factor: Arc<formula::Factor>,
}

impl TransformCall {
    fn call(&self) -> formula::TransformCall<'_> {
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

#[pyclass(frozen, skip_from_py_object, module = "formula")]
#[derive(Clone, Debug)]
struct TransformState {
    inner: formula::TransformState,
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
            formula::StateValue::Scalar(value) => scalar_to_python(py, value),
            formula::StateValue::DataFrame(frame) => {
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

#[pyclass(frozen, skip_from_py_object, module = "formula")]
#[derive(Clone, Debug)]
struct Factor {
    inner: Arc<formula::Factor>,
}

impl From<&Arc<formula::Factor>> for Factor {
    fn from(factor: &Arc<formula::Factor>) -> Self {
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

#[pyclass(frozen, module = "formula")]
struct Term {
    inner: formula::Term,
}

impl From<&formula::Term> for Term {
    fn from(term: &formula::Term) -> Self {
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

#[pyclass(frozen, module = "formula")]
struct FittedTerm {
    inner: formula::FittedTerm,
}

impl From<&formula::FittedTerm> for FittedTerm {
    fn from(term: &formula::FittedTerm) -> Self {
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
        let columns = self
            .inner
            .columns()
            .map(FormulaColumn::from)
            .map(|column| Py::new(py, column))
            .collect::<PyResult<Vec<_>>>()?;

        PyTuple::new(py, columns)
    }

    #[getter]
    fn fixed_effect(&self) -> Option<FittedFixedEffect> {
        self.inner
            .as_fixed_effect()
            .map(|inner| FittedFixedEffect { inner })
    }
}

#[pyclass(frozen, module = "formula")]
struct FormulaColumn {
    data: Column,
    term: Vec<Factor>,
    contributions: Vec<FactorContribution>,
}

impl From<formula::FormulaColumn<'_>> for FormulaColumn {
    fn from(column: formula::FormulaColumn<'_>) -> Self {
        Self {
            data: column.data().clone(),
            term: column.term().factors().iter().map(Factor::from).collect(),
            contributions: column
                .contributions()
                .map(|contribution| FactorContribution {
                    inner: contribution.clone(),
                })
                .collect(),
        }
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formula")]
#[derive(Clone, Debug)]
struct FixedEffect {
    term: formula::Term,
}

impl FixedEffect {
    fn new(term: &formula::Term) -> Option<Self> {
        term.as_fixed_effect()
            .is_some()
            .then(|| Self { term: term.clone() })
    }

    fn effect(&self) -> formula::FixedEffect<'_> {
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

#[pyclass(frozen, skip_from_py_object, module = "formula")]
#[derive(Clone, Debug)]
struct FittedFixedEffect {
    inner: formula::FittedFixedEffect,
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

#[pyclass(frozen, skip_from_py_object, module = "formula")]
#[derive(Clone, Debug)]
struct FixedEffectEncoding {
    inner: formula::IntegerEncodingState,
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
        let factors = self
            .term
            .iter()
            .cloned()
            .map(|factor| Py::new(py, factor))
            .collect::<PyResult<Vec<_>>>()?;

        PyTuple::new(py, factors)
    }

    #[getter]
    fn contributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let contributions = self
            .contributions
            .iter()
            .cloned()
            .map(|contribution| Py::new(py, contribution))
            .collect::<PyResult<Vec<_>>>()?;

        PyTuple::new(py, contributions)
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formula")]
#[derive(Clone, Debug)]
struct FactorContribution {
    inner: formula::FactorContribution,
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
    factors: &[Arc<formula::Factor>],
) -> PyResult<Bound<'py, PyTuple>> {
    let factors = factors
        .iter()
        .map(Factor::from)
        .map(|factor| Py::new(py, factor))
        .collect::<PyResult<Vec<_>>>()?;

    PyTuple::new(py, factors)
}

fn parameter_to_python(py: Python<'_>, value: &formula::ParameterValue) -> PyResult<Py<PyAny>> {
    match value {
        formula::ParameterValue::Scalar(value) => scalar_to_python(py, value),
        formula::ParameterValue::List(values) => {
            let values = values
                .iter()
                .map(|value| scalar_to_python(py, value))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, values)?.into_any().unbind())
        }
        formula::ParameterValue::Map(entries) => {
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

fn component_key_to_python(py: Python<'_>, key: &formula::ComponentKey) -> PyResult<Py<PyAny>> {
    match key {
        formula::ComponentKey::None => Ok(py.None()),
        formula::ComponentKey::Scalar(value) => scalar_to_python(py, value),
        formula::ComponentKey::Tuple(keys) => {
            let items = keys
                .iter()
                .map(|key| component_key_to_python(py, key))
                .collect::<PyResult<Vec<_>>>()?;

            Ok(PyTuple::new(py, items)?.into_any().unbind())
        }
    }
}
