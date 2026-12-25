import polars
import pytest
from polars.testing import assert_series_equal

import formulars
from formulars import Role


@pytest.fixture
def data():
    return polars.DataFrame(
        {"y": [1.0, 2.0, 3.0], "g": ["a", "b", "c"], "x": [2.0, 3.0, 4.0]}
    )


def first_call(source: str) -> formulars.TransformCall:
    (term,) = formulars.parse(f"y ~ {source} - 1")[0].terms(Role.Independent)
    call = term.factors[0].call
    assert call is not None
    return call


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("log(x)", {}),
        ("poly(x, 2, raw=true)", {"degree": 2, "raw": True}),
        ("C(g, omit='a')", {"omit": "a"}),
        ("C(g, omit=['a', 'b'])", {"omit": ["a", "b"]}),
        ("C(g, bin={'ab': ['a', 'b']})", {"bin": {"ab": ["a", "b"]}}),
    ],
)
def test_parameters_convert_to_python_values(source, expected):
    parameters = first_call(source).parameters
    assert parameters == expected
    assert [type(value) for value in parameters.values()] == [
        type(value) for value in expected.values()
    ]


@pytest.mark.parametrize(("literal", "expected"), [("2", 2), ("2.0", 2.0)])
def test_inputs_are_columns_calls_or_literals(literal, expected):
    column, call, constant = first_call(f"sub(x, log(z), {literal})").inputs
    assert (column.column, column.call, column.literal) == ("x", None, None)
    assert (call.column, call.literal) == (None, None)
    assert call.call is not None
    assert call.call.name == "log"
    assert (constant.column, constant.call) == (None, None)
    assert type(constant.literal) is type(expected)
    assert constant.literal == expected


@pytest.mark.parametrize(
    ("values", "dtype", "key_type"),
    [
        ([False, True], polars.Boolean, bool),
        ([1, 2], polars.Int32, int),
        ([1.5, 2.5], polars.Float32, float),
        (["a", "b"], polars.String, str),
        (["a", "b"], polars.Categorical, str),
        (["a", "b"], polars.Enum(["a", "b"]), str),
        ([b"a", b"b"], polars.Binary, bytes),
        ([[1], [2]], polars.List(polars.Int64), polars.Series),
    ],
)
def test_level_keys_convert_to_python_values(values, dtype, key_type):
    data = polars.DataFrame({"y": [1.0, 2.0], "g": polars.Series(values, dtype=dtype)})
    model = formulars.parse("y ~ C(g) - 1").fit(data)[0]
    columns = model.columns(Role.Independent)
    for column, expected in zip(columns, values, strict=True):
        key = column.contributions[0].key
        assert type(key) is key_type
        if isinstance(key, polars.Series):
            assert_series_equal(key, polars.Series("", expected))
        else:
            assert key == expected


def test_loading_keys_are_tuples(data):
    model = formulars.parse("y ~ 1 | g[x]").fit(data)[0]
    columns = model.columns(Role.FixedEffect)
    keys = [column.contributions[0].key for column in columns]
    assert keys == ["group", ("loading", 1)]


def test_columns_expose_their_data_term_and_contributions(data):
    model = formulars.parse("y ~ C(g):x - 1").fit(data)[0]
    (term,) = model.terms(role=Role.Independent)
    for columns in (term.columns, model.columns(role=Role.Independent)):
        assert len(columns) == 3
        column = columns[0]
        assert_series_equal(column.data, polars.Series("C(g)[`a`]:x", [2.0, 0.0, 0.0]))
        assert [factor.column for factor in column.term] == [None, "x"]
        contributions = column.contributions
        assert [entry.factor.column for entry in contributions] == [None, "x"]
        assert [entry.key for entry in contributions] == ["a", None]


def test_columns_of_an_absent_role_raise_key_error(data):
    model = formulars.parse("y ~ x").fit(data)[0]
    with pytest.raises(KeyError):
        model.columns(Role.FixedEffect)


@pytest.mark.xfail(
    strict=True,
    reason="Polars DataFrame export loses zero-column height: formula#96",
)
def test_frame_without_columns_keeps_its_height(data):
    model = formulars.parse("y ~ x").fit(data)[0]
    assert model.select_terms("x - x", Role.Independent).frame().height == 3
