import copy
import importlib.metadata
import math
import operator
import pickle
import subprocess
import sys

import polars
import pytest
from polars.testing import assert_frame_equal

import formulars


@pytest.fixture
def data() -> polars.DataFrame:
    return polars.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "x": [4.0, 5.0, 6.0],
            "z": [7.0, 8.0, 9.0],
            "firm": ["a", "b", "a"],
        }
    )


def with_null_x(data: polars.DataFrame) -> polars.DataFrame:
    """`data` with a null `x` in its second row"""
    return data.with_columns(polars.Series("x", [4.0, None, 6.0]))


def nulled(data: polars.DataFrame) -> polars.DataFrame:
    """`data` with every column null in the rows with a null `x`"""
    return data.select(polars.when(polars.col("x").is_not_null()).then(polars.all()))


@pytest.mark.parametrize(
    ("formulas", "expected_columns"),
    [
        ("y ~ x - 1", ["x"]),
        (["y ~ x - 1", "y ~ z - 1"], ["x", "z"]),
        (("y ~ x - 1", "y ~ z - 1"), ["x", "z"]),
        ([], []),
    ],
)
def test_parse_and_fit(formulas, expected_columns, data):
    specification = formulars.parse(formulas)
    models = specification.fit(data)

    assert len(models) == len(expected_columns)
    for index, column in enumerate(expected_columns):
        frame = models[index].select(formulars.Role.Independent).frame()
        assert_frame_equal(frame, data.select(column))


def test_unfitted_formulas_support_indexing_and_iteration():
    formulas = formulars.parse(["y ~ sw(x, z) - 1", "y ~ x - 1"])

    assert len(formulas) == 2
    assert [str(entry) for entry in formulas] == ["y ~ x - 1", "y ~ z - 1"]
    assert str(formulas[0]) == str(formulas[-2]) == "y ~ x - 1"
    assert str(formulas[1]) == str(formulas[-1]) == "y ~ z - 1"
    assert str(formulas[" y~x -1 "]) == "y ~ x - 1"

    first = formulas[0]
    del formulas
    assert str(first) == "y ~ x - 1"


def test_unfitted_formula_lookup_uses_formula_identity():
    formulas = formulars.parse("y ~ x + z - 1")
    assert str(formulas["y ~ z + x - 1"]) == "y ~ x + z - 1"


def test_unfitted_formulas_report_invalid_keys():
    formulas = formulars.parse("y ~ sw(x, z) - 1")
    for index in (2, -3):
        with pytest.raises(IndexError, match="formula index out of range"):
            formulas[index]

    with pytest.raises(KeyError, match="missing"):
        formulas["y ~ missing"]
    with pytest.raises(SyntaxError, match="exactly one formula"):
        formulas["y ~ sw(x, z)"]
    with pytest.raises(SyntaxError):
        formulas["y ~"]


def test_empty_unfitted_formulas_are_an_empty_collection():
    formulas = formulars.parse([])
    assert len(formulas) == 0
    assert not formulas
    assert list(iter(formulas)) == []

    for index in (0, -1):
        with pytest.raises(IndexError, match="formula index out of range"):
            formulas[index]
    with pytest.raises(KeyError):
        formulas["y ~ x"]


def test_unfitted_formula_exposes_terms_per_role():
    unfitted = formulars.parse("y ~ x")[0]
    terms = unfitted.terms(formulars.Role.Independent)
    assert isinstance(terms, tuple)
    intercept, x = terms
    assert intercept.factors == ()
    assert [factor.column for factor in x.factors] == ["x"]
    (dependent,) = unfitted.terms(formulars.Role.Dependent)
    assert [factor.column for factor in dependent.factors] == ["y"]
    assert unfitted.terms(formulars.Role.FixedEffect) == ()


def test_unfitted_formula_exposes_children():
    unfitted = formulars.parse("y ~ x + [x ~ z]")[0]
    children = unfitted.children(formulars.Role.Independent)
    assert isinstance(children, formulars.Formulas)
    (child,) = children
    (dependent,) = child.terms(formulars.Role.Dependent)
    assert [factor.column for factor in dependent.factors] == ["x"]


def test_unfitted_formula_exposes_fixed_effects():
    unfitted = formulars.parse("y ~ x | firm + firm:year[[z]]")[0]
    effects = unfitted.fixed_effects
    assert isinstance(effects, tuple)
    (_, interacted) = effects
    assert isinstance(interacted.group, tuple)
    assert [factor.column for factor in interacted.group] == ["firm", "year"]
    assert [factor.column for factor in interacted.loadings] == ["z"]
    assert interacted.intercept is False

    term = unfitted.terms(formulars.Role.FixedEffect)[0]
    assert term.fixed_effect is not None
    assert [factor.column for factor in term.fixed_effect.group] == ["firm"]
    assert unfitted.fixed_effect("firm:year[[z]]").intercept is False
    with pytest.raises(KeyError) as error:
        unfitted.fixed_effect("missing")
    assert error.value.args == ("missing",)


def test_role_frames_preserve_rows_and_nulls(data):
    data = with_null_x(data)
    model = formulars.parse("y ~ x | firm").fit(data)[0]

    dependent = model.select(formulars.Role.Dependent).frame()
    independent = model.select(formulars.Role.Independent).frame()
    assert_frame_equal(dependent, nulled(data).select("y"))
    assert_frame_equal(independent, nulled(data).select("x"))
    fixed_effects = model.select(formulars.Role.FixedEffect).frame()
    assert fixed_effects.shape == (data.height, 1)
    assert fixed_effects.schema == {
        "G(firm, intercept=true)[group]": polars.UInt32,
    }

    frame = model.frame()
    assert_frame_equal(frame, nulled(data).select("y", "x").hstack(fixed_effects))
    assert_frame_equal(
        model.select([formulars.Role.Dependent, formulars.Role.FixedEffect]).frame(),
        nulled(data).select("y").hstack(fixed_effects),
    )
    keep = frame.select(polars.all_horizontal(polars.all().is_not_null())).to_series()
    assert keep.to_list() == [True, False, True]
    assert_frame_equal(independent.filter(keep), polars.DataFrame({"x": [4.0, 6.0]}))


@pytest.mark.parametrize("height", [0, 1, 3])
def test_combined_frame_preserves_input_height_on_fitting_and_transformation(
    data, height
):
    specification = formulars.parse("y ~ x - 1")
    input_data = data.head(height)
    fitted = specification.fit(data)[0]
    for model in (
        specification.fit(input_data)[0],
        fitted.transform(input_data),
    ):
        assert_frame_equal(model.frame(), input_data.select("y", "x"))


def test_rows_with_an_invalid_input_are_null_in_every_variable(data):
    data = with_null_x(data)
    model = formulars.parse("y ~ x + z - 1").fit(data)[0]
    expected = nulled(data).select("y", "x", "z")

    assert_frame_equal(model.frame(), expected)
    assert_frame_equal(model.transform(data).frame(), expected)
    assert model.is_valid().to_list() == [True, False, True]


def test_is_valid_marks_rows_without_dropping_them():
    data = polars.DataFrame(
        {"y": [1.0, None, 3.0], "x": [1.0, 2.0, 0.0], "z": [1.0, 2.0, 3.0]}
    )
    models = formulars.parse("y ~ sw(log(x), z)").fit(data)

    # `log(0)` in the first model also invalidates the row in the second one
    for valid in (models[0].is_valid(), models[1].is_valid(), models.is_valid()):
        assert valid.to_list() == [True, False, False]
    assert models[1].frame().height == 3
    with pytest.raises(ValueError):
        models[0].children(formulars.Role.Independent).is_valid()


def test_model_indexing(data):
    models = formulars.parse(["y ~ x - 1", "y ~ z - 1"]).fit(data)

    by_formula = models["y ~ x - 1"]
    assert by_formula.formula == models[0].formula == "y ~ x - 1"
    assert models[" y~x -1 "].formula == by_formula.formula
    independent = by_formula.select(formulars.Role.Independent).frame()
    assert_frame_equal(independent, data.select("x"))

    first = models[-2].select(formulars.Role.Independent).frame()
    last = models[-1].select(formulars.Role.Independent).frame()
    assert_frame_equal(first, data.select("x"))
    assert_frame_equal(last, data.select("z"))
    for index in (2, -3):
        with pytest.raises(IndexError, match="model index out of range"):
            models[index]

    with pytest.raises(KeyError, match="y ~ missing"):
        models["y ~ missing"]
    with pytest.raises(SyntaxError, match="exactly one formula"):
        models["y ~ sw(x, z)"]


@pytest.mark.parametrize(
    "source",
    [
        "y ~ sw(x, z)",
        "y ~ x - 1 + 1",
        "y ~ x - 1 + 1 + z",
        "y ~ x + [x ~ sw(z, y)]",
        "y ~ [x ~ z - 1] - 1",
        "y ~ x + [x ~ z + [z ~ x]] + [z ~ x | firm]",
    ],
)
def test_expanded_models_can_be_looked_up_by_their_formula(source, data):
    models = formulars.parse(source).fit(data)
    assert len({models[index].formula for index in range(len(models))}) == len(models)

    for index in range(len(models)):
        model = models[index]
        found = models[model.formula]
        expected = model.select(formulars.Role.Independent).frame()
        actual = found.select(formulars.Role.Independent).frame()
        assert_frame_equal(actual, expected)


def test_model_owns_its_data_and_returns_independent_frames(data):
    model = formulars.parse("y ~ x - 1").fit(data)[0]
    frame = model.frame()
    frame.replace_column(1, polars.Series("x", [99.0, 99.0, 99.0]))

    assert_frame_equal(model.frame(), data.select("y", "x"))
    original = model.select(formulars.Role.Independent).frame()
    assert_frame_equal(original, data.select("x"))


@pytest.mark.parametrize(
    ("full_rank", "expected"),
    [(True, ["1", "C(firm)[`b`]"]), (False, ["1", "C(firm)[`a`]", "C(firm)[`b`]"])],
)
def test_fit_drops_dependent_columns_unless_disabled(data, full_rank, expected):
    model = formulars.parse("y ~ C(firm)").fit(data, full_rank=full_rank)[0]
    assert model.select(formulars.Role.Independent).frame().columns == expected


@pytest.mark.parametrize("as_child", [False, True])
def test_model_transform_reuses_fitted_categories(data, as_child):
    source = "y ~ C(firm) - 1"
    if as_child:
        source = f"y ~ x + [{source}]"
    models = formulars.parse(source).fit(data)
    parent = models[0]
    model = parent.children(formulars.Role.Independent)[0] if as_child else parent
    del parent, models
    training = model.select(formulars.Role.Independent).frame()

    # Only one training category occurs in the new data; retain both columns.
    # A child owns its fitted state and no longer requires the parent's x column.
    transformed = model.transform(data.select("y", "firm").slice(1, 1))
    independent = transformed.select(formulars.Role.Independent).frame()
    dependent = transformed.select(formulars.Role.Dependent).frame()
    assert_frame_equal(independent, training.slice(1, 1))
    assert_frame_equal(dependent, data.select("y").slice(1, 1))

    original = model.select(formulars.Role.Independent).frame()
    assert_frame_equal(original, training)
    selected = model.select(formulars.Role.Independent)
    assert_frame_equal(
        selected.transform(data.select("firm").slice(1, 1)).frame(),
        training.slice(1, 1),
    )


def test_children_preserve_role_attachment_order_and_navigation(data):
    models = formulars.parse(
        "[z ~ x - 1] ~ x + [x ~ z + [z ~ x - 1] - 1] + [z ~ x - 1] - 1"
    ).fit(data)
    model = models[0]
    children = model.children(formulars.Role.Independent)
    assert len(children) == 2
    assert_frame_equal(
        children[0].select(formulars.Role.Dependent).frame(), data.select("x")
    )
    assert_frame_equal(
        children[1].select(formulars.Role.Dependent).frame(), data.select("z")
    )
    grandchild = children[0].children(formulars.Role.Independent)[0]
    assert_frame_equal(grandchild.frame(), data.select("z", "x"))
    empty = children[1].children(formulars.Role.Independent)
    assert len(empty) == 0
    with pytest.raises(IndexError):
        empty[0]
    assert_frame_equal(children["z ~ x - 1"].frame(), children[-1].frame())
    assert_frame_equal(children[children[0].formula].frame(), children[0].frame())
    with pytest.raises(KeyError, match="missing"):
        children["z ~ missing"]
    with pytest.raises(IndexError):
        children[2]
    with pytest.raises(SyntaxError):
        children["z ~"]
    with pytest.raises(SyntaxError, match="exactly one formula"):
        children["z ~ sw(x, z)"]
    assert_frame_equal(model.frame(), data.select("x"))

    # A role with children but no local terms is still selectable and navigable.
    dependent = model.select(formulars.Role.Dependent)
    assert dependent.frame().width == 0
    assert_frame_equal(
        dependent.children(formulars.Role.Dependent)[0].frame(), data.select("z", "x")
    )
    for target, missing in [
        (model, formulars.Role.FixedEffect),
        (dependent, formulars.Role.Independent),
        (model.select(formulars.Role.Independent), formulars.Role.Dependent),
    ]:
        assert len(target.children(missing)) == 0
    # Transforming either entry point yields children backed by the new data.
    prediction = data.slice(1, 1)
    for transformed in (model.transform(prediction), models.transform(prediction)[0]):
        output = transformed.children(formulars.Role.Independent)
        assert_frame_equal(
            output[0].select(formulars.Role.Dependent).frame(), prediction.select("x")
        )
        assert_frame_equal(
            output[0].children(formulars.Role.Independent)[0].frame(),
            prediction.select("z", "x"),
        )

    selected = children.select(formulars.Role.Dependent)
    applied_children = children.transform(prediction)
    for index, column in enumerate(["x", "z"]):
        assert_frame_equal(selected[index].frame(), data.select(column))
        assert_frame_equal(
            applied_children[index].select(formulars.Role.Dependent).frame(),
            prediction.select(column),
        )
    assert len(model.children(formulars.Role.Independent)) == 2


def test_models_transform_preserves_model_order_and_fitted_state(data):
    models = formulars.parse(["y ~ C(firm) - 1", "y ~ x - 1"]).fit(data)
    transformed = models.transform(data.slice(1, 1))

    assert len(transformed) == len(models) == 2
    for index in range(len(models)):
        training = models[index].select(formulars.Role.Independent).frame()
        independent = transformed[index].select(formulars.Role.Independent).frame()
        assert training.height == data.height
        assert_frame_equal(independent, training.slice(1, 1))


@pytest.mark.parametrize(
    "roles",
    [
        formulars.Role.Independent,
        [formulars.Role.Independent],
        (formulars.Role.Independent,),
    ],
)
def test_select_accepts_single_roles_and_sequences(data, roles):
    models = formulars.parse("y ~ x - 1").fit(data)
    selected_model = models[0].select(roles)
    selected_models = models.select(roles)

    new_data = data.select("x")
    for model in (selected_model, selected_models[0]):
        frame = model.transform(new_data).frame()
        assert_frame_equal(frame, new_data)


def test_select_rejects_missing_roles_and_empty_selections(data):
    models = formulars.parse("y ~ x").fit(data)
    for target in (models, models[0]):
        for roles in (formulars.Role.FixedEffect, [formulars.Role.FixedEffect]):
            with pytest.raises(KeyError, match="FixedEffect"):
                target.select(roles)
        with pytest.raises(ValueError, match="at least one role"):
            target.select([])


@pytest.mark.parametrize("formulas", [42, b"y ~ x", ["y ~ x", 42]])
def test_parse_rejects_invalid_python_arguments(formulas):
    with pytest.raises(TypeError):
        formulars.parse(formulas)


def test_rust_errors_become_python_exceptions(data):
    with pytest.raises(SyntaxError):
        formulars.parse("y ~")

    with pytest.raises(ValueError, match="missing"):
        formulars.parse("y ~ missing").fit(data)

    models = formulars.parse("y ~ x").fit(data)
    prediction = data.drop("x")
    with pytest.raises(ValueError, match="x"):
        models.transform(prediction)
    with pytest.raises(ValueError, match="x"):
        models[0].transform(prediction)


@pytest.mark.parametrize("keyword_role", [False, True])
def test_select_terms_returns_an_independent_fitted_formula(data, keyword_role):
    model = formulars.parse("y ~ x + z").fit(data)[0]
    if keyword_role:
        selected = model.select_terms("z", role=formulars.Role.Independent)
    else:
        selected = model.select_terms("z", formulars.Role.Independent)
    del model
    assert_frame_equal(selected.frame(), data.select("z"))
    prediction = polars.DataFrame({"z": [10.0, 20.0]})
    assert_frame_equal(selected.transform(prediction).frame(), prediction)


@pytest.mark.parametrize(
    ("query", "role", "exception", "message"),
    [
        ("firm", formulars.Role.FixedEffect, KeyError, "FixedEffect"),
        ("missing", formulars.Role.Independent, KeyError, "missing"),
        ("x +", formulars.Role.Independent, SyntaxError, None),
        (
            "sw(x, z)",
            formulars.Role.Independent,
            SyntaxError,
            "operation is not supported",
        ),
    ],
)
def test_select_terms_translates_rust_errors(data, query, role, exception, message):
    model = formulars.parse("y ~ x + z").fit(data)[0]
    with pytest.raises(exception, match=message):
        model.select_terms(query, role)


@pytest.mark.parametrize("roles", [(), ("Independent",)])
def test_select_terms_requires_a_valid_role(data, roles):
    model = formulars.parse("y ~ x").fit(data)[0]
    with pytest.raises(TypeError):
        model.select_terms("x", *roles)


def test_varying_slope_selection_exports_typed_prediction_columns(data):
    training = data.with_columns(
        polars.Series("time", [1, 2, 3], dtype=polars.Int32),
        polars.Series("exposure", [0.5, 1.0, 1.5]),
    )
    model = formulars.parse("y ~ x | firm[[time, exposure]]").fit(training)[0]
    selected = model.select_terms(
        "firm[[time, exposure]]", role=formulars.Role.FixedEffect
    )
    del model

    predicted = selected.transform(
        polars.DataFrame(
            {
                "firm": ["b", "a", "unseen"],
                "time": polars.Series([4, 5, None], dtype=polars.Int32),
                "exposure": [2.0, 2.5, 3.0],
            }
        )
    ).frame()
    expected = polars.DataFrame(
        {
            "G(firm, exposure, time)[group]": polars.Series(
                [1, 0, None], dtype=polars.UInt32
            ),
            "G(firm, exposure, time)[loading:1]": polars.Series(
                [2.0, 2.5, None], dtype=polars.Float64
            ),
            "G(firm, exposure, time)[loading:2]": polars.Series(
                [4.0, 5.0, None], dtype=polars.Float64
            ),
        }
    )
    assert_frame_equal(predicted, expected)


def test_varying_slope_fit_errors_are_value_errors(data):
    with pytest.raises(ValueError, match="expected a primitive numeric dtype"):
        formulars.parse("y ~ x | firm[[firm]]").fit(data)
    with pytest.raises(ValueError, match="expanding transform"):
        formulars.parse("y ~ x | firm[[C(firm)]]").fit(data)


def test_varying_slope_syntax_errors_are_syntax_errors():
    with pytest.raises(SyntaxError):
        formulars.parse("y ~ x | firm[]")


@pytest.fixture(params=["group", "group[log(x), x]", "group[[log(x), x]]"])
def fixed_effect(request):
    data = polars.DataFrame(
        {"y": [1.0, 2.0, 3.0], "group": ["a", "b", "a"], "x": [1.0, 2.0, 3.0]}
    )
    model = formulars.parse(f"y ~ 1 | {request.param}").fit(data)[0]
    (effect,) = model.fixed_effects
    assert effect.codes.to_list() == [0, 1, 0]
    assert effect.codes.dtype == polars.UInt32
    assert effect.intercept is ("[[" not in request.param)
    if request.param == "group":
        assert effect.loadings.width == 0
    else:
        time, exposure = effect.loadings
        assert time.dtype == exposure.dtype == polars.Float64
        assert time.to_list() == pytest.approx([0.0, math.log(2), math.log(3)])
        assert exposure.to_list() == [1.0, 2.0, 3.0]
    return effect


def test_fixed_effects_preserve_order_and_support_name_lookup(data):
    data = data.with_columns(polars.Series("year", [2020, 2021, 2020]))
    model = formulars.parse("y ~ x | firm + year[x]").fit(data)[0]
    effects = model.fixed_effects
    assert len(effects) == 2
    assert [effect.encoding.levels.columns for effect in effects] == [
        ["firm"],
        ["year"],
    ]
    firm = model.fixed_effect("firm")
    assert firm.encoding.levels.columns == ["firm"]
    assert firm.loadings.width == 0
    year = model.fixed_effect("year[x]")
    assert year.encoding.levels.columns == ["year"]
    (loading,) = year.loadings
    assert loading.to_list() == data["x"].to_list()
    for key in ("year", "missing", "year[ x ]"):
        with pytest.raises(KeyError) as error:
            model.fixed_effect(key)
        assert error.value.args == (key,)
    with pytest.raises(TypeError):
        model.fixed_effect(1.5)  # ty: ignore[invalid-argument-type]


def test_fitted_fixed_effect_exposes_its_unfitted_structure(data):
    data = data.with_columns(polars.Series("year", [2020, 2021, 2020]))
    effects = formulars.parse("y ~ x | firm + year[x]").fit(data)[0].fixed_effects
    assert all(isinstance(effect.effect, formulars.FixedEffect) for effect in effects)
    assert [
        [factor.column for factor in effect.effect.group] for effect in effects
    ] == [["firm"], ["year"]]


def test_model_without_fixed_effects_returns_an_empty_collection(data):
    model = formulars.parse("y ~ x").fit(data)[0]
    assert model.fixed_effects == ()
    with pytest.raises(KeyError):
        model.fixed_effect("firm")


def test_fixed_effect_encoding_exposes_codes_and_levels(fixed_effect):
    state = fixed_effect.encoding
    assert_frame_equal(
        state.codes,
        polars.DataFrame({"code": [0, 1]}, schema={"code": polars.UInt32}),
    )
    assert_frame_equal(state.levels, polars.DataFrame({"group": ["a", "b"]}))


@pytest.mark.parametrize("specification", ["group", "group[x]", "group[[x]]"])
def test_fixed_effect_data_tracks_prediction_rows(specification):
    training = polars.DataFrame({"y": [1.0, 2.0], "group": ["a", "b"], "x": [1.0, 2.0]})
    model = formulars.parse(f"y ~ 1 | {specification}").fit(training)[0]
    prediction = polars.DataFrame(
        {"y": [3.0, 4.0, 5.0], "group": ["b", "new", "a"], "x": [10.0, 20.0, None]}
    )
    for data in (prediction, prediction.head(0)):
        (effect,) = model.transform(data).fixed_effects
        # A slope reads `x`, which is null in the last row
        last = 0 if specification == "group" else None
        assert effect.codes.to_list() == [1, None, last][: data.height]
        assert effect.codes.dtype == polars.UInt32
        assert effect.intercept is ("[[" not in specification)
        if specification == "group":
            assert effect.loadings.width == 0
        else:
            (loading,) = effect.loadings
            assert loading.dtype == polars.Float64
            # The group is unseen in the second row
            assert loading.to_list() == [10.0, None, None][: data.height]
        assert_frame_equal(
            effect.encoding.levels, polars.DataFrame({"group": ["a", "b"]})
        )


def test_transform_state_mapping_interface():
    data = polars.DataFrame({"y": [1.0, 2.0, 3.0], "group": ["a", "b", "a"]})
    model = formulars.parse("y ~ 1 | group").fit(data)[0]
    (term,) = model.terms(formulars.Role.FixedEffect)
    (factor,) = term.factors
    assert factor.call is not None
    (encoder,) = factor.call.inputs
    assert encoder.call is not None
    state = encoder.call.state
    assert state is not None
    assert len(state) == 2
    assert set(state) == {"codes", "levels"}
    assert isinstance(state["codes"], polars.DataFrame)
    assert isinstance(state["levels"], polars.DataFrame)
    with pytest.raises(KeyError) as error:
        _ = state["missing"]
    assert error.value.args == ("missing",)
    with pytest.raises(TypeError):
        operator.setitem(state, "codes", polars.DataFrame())  # ty: ignore[no-matching-overload]


def test_fixed_effect_encoding_values_are_independent_snapshots(fixed_effect):
    state = fixed_effect.encoding
    codes = state.codes
    levels = state.levels
    codes.replace_column(0, polars.Series("code", [99, 99], dtype=polars.UInt32))
    levels.replace_column(0, polars.Series("group", ["changed", "changed"]))

    expected_codes = polars.DataFrame({"code": [0, 1]}, schema={"code": polars.UInt32})
    expected_levels = polars.DataFrame({"group": ["a", "b"]})
    for snapshot in [state, fixed_effect.encoding]:
        assert_frame_equal(snapshot.codes, expected_codes)
        assert_frame_equal(snapshot.levels, expected_levels)


def test_stateless_transform_has_an_empty_state():
    data = polars.DataFrame({"y": [1.0, 2.0], "x": [2.0, 3.0]})
    model = formulars.parse("y ~ log(x) - 1").fit(data)[0]
    (term,) = model.terms(formulars.Role.Independent)
    assert term.fixed_effect is None
    (factor,) = term.factors
    call = factor.call
    assert call is not None
    state = call.state
    assert state is not None
    assert len(state) == 0
    assert list(state) == []
    with pytest.raises(KeyError):
        _ = state["codes"]


def test_copies_of_fitted_formulas_are_the_object_itself(data):
    models = formulars.parse("y ~ x | firm").fit(data)
    for value in [models, models[0], models[0].select(formulars.Role.Independent)]:
        assert copy.copy(value) is value
        assert copy.deepcopy(value) is value


@pytest.mark.parametrize(
    "source",
    [
        "y ~ x - 1 + 1",
        "y ~ x + [z ~ x - 1] | firm",
        ["y ~ x", "y ~ sw(x, z)"],
        [],
    ],
)
def test_unfitted_formulas_pickle_roundtrip(source):
    formulas = formulars.parse(source)
    for value in [formulas, *formulas]:
        assert repr(pickle.loads(pickle.dumps(value))) == repr(value)


@pytest.mark.parametrize(
    "role",
    [formulars.Role.Dependent, formulars.Role.Independent, formulars.Role.FixedEffect],
)
def test_roles_pickle_roundtrip(role):
    assert pickle.loads(pickle.dumps(role)) is role


@pytest.mark.parametrize("full_rank", [True, False])
@pytest.mark.parametrize(
    "source",
    [
        "y ~ scale(x) + firm",
        "y ~ x + [z ~ x + firm] | firm",
        ["y ~ x", "y ~ poly(x, degree=2)"],
        [],
    ],
)
def test_fitted_formulas_pickle_roundtrip(source, full_rank, data):
    models = formulars.parse(source).fit(data, full_rank=full_rank)
    loaded = pickle.loads(pickle.dumps(models))
    assert repr(loaded) == repr(models)
    for index in range(len(models)):
        model = models[index]
        for restored in [loaded[index], pickle.loads(pickle.dumps(model))]:
            assert restored.frame().height == 0
            assert_frame_equal(restored.transform(data).frame(), model.frame())


def test_selections_do_not_pickle(data):
    models = formulars.parse("y ~ x | firm").fit(data)
    for value in [
        models.select(formulars.Role.Independent),
        models[0].select(formulars.Role.Independent),
        models[0].select_terms("x", formulars.Role.Independent),
    ]:
        with pytest.raises(TypeError, match="select after loading"):
            pickle.dumps(value)


def test_fitted_formulas_of_another_version_do_not_load(data):
    pickled = pickle.dumps(formulars.parse("y ~ x").fit(data))
    version = importlib.metadata.version("formulars")
    other = "9" * len(version)
    with pytest.raises(ValueError, match=f"saved with formulars {other}"):
        pickle.loads(pickled.replace(version.encode(), other.encode()))


def test_categorical_codes_are_the_same_in_another_process():
    data = polars.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "firm": polars.Series(["c", "a", "b"], dtype=polars.Categorical),
        }
    )
    model = formulars.parse("y ~ 1 | firm").fit(data)[0]
    # The other process has seen the categories in a different order
    script = """
import pickle, sys, polars
firm = polars.Series("firm", ["b", "a", "c"], dtype=polars.Categorical)
model = pickle.load(sys.stdin.buffer)
data = polars.DataFrame({"y": [1.0, 2.0, 3.0], "firm": firm})
print(model.transform(data).fixed_effects[0].codes.to_list())
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        input=pickle.dumps(model),
        capture_output=True,
        check=True,
    )
    assert result.stdout.decode().strip() == "[2, 1, 0]"


def test_parse_reports_syntax_errors_in_a_list():
    with pytest.raises(SyntaxError):
        formulars.parse(["y ~ x", "y ~"])


def test_fit_selects_full_rank_columns_by_default(data):
    model = formulars.parse("y ~ firm").fit(data)[0]
    assert model.frame().columns == ["y", "1", "C(firm)[`b`]"]


def test_column_data_is_a_copy(data):
    column = (
        formulars.parse("y ~ x - 1").fit(data)[0].columns(formulars.Role.Independent)[0]
    )
    column.data[0] = 99.0
    assert column.data.to_list() == [4.0, 5.0, 6.0]


def test_is_valid_is_a_named_series(data):
    assert formulars.parse("y ~ x").fit(data)[0].is_valid().name == "is_valid"


def test_unfitted_children_belong_to_a_role():
    formula = formulars.parse("[x ~ y] ~ x")[0]
    assert len(formula.children(formulars.Role.Dependent)) == 1
    assert len(formula.children(formulars.Role.Independent)) == 0


def test_repr_of_a_formula_names_the_class():
    assert repr(formulars.parse("y ~ x")[0]) == "Formula('y ~ 1 + x')"


def test_repr_of_formulas_has_one_line_per_formula():
    formulas = formulars.parse(["y ~ x", "x ~ y"])
    assert repr(formulas) == "Formulas(\n  'y ~ 1 + x',\n  'x ~ 1 + y'\n)"


def test_repr_shortens_long_collections():
    formulas = formulars.parse([f"y ~ x{index}" for index in range(100)])
    assert len(repr(formulas).splitlines()) < 100


def test_repr_of_a_term_is_its_source():
    term = formulars.parse("y ~ log(x)")[0].terms(formulars.Role.Independent)[1]
    assert repr(term) == repr(term.factors[0]) == repr(term.factors[0].call) == "log(x)"


def test_repr_of_a_fixed_effect_is_its_source():
    assert repr(formulars.parse("y ~ x | firm[[x]]")[0].fixed_effects[0]) == "firm[[x]]"
