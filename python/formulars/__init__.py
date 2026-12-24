from collections.abc import Sequence

from . import _formulars
from ._formulars import (
    Factor,
    FactorContribution,
    FittedFixedEffect,
    FittedFormula,
    FittedFormulas,
    FittedTerm,
    FixedEffect,
    FixedEffectEncoding,
    Formula,
    FormulaColumn,
    Formulas,
    Role,
    Term,
    TransformCall,
    TransformState,
)

__all__ = [
    "Factor",
    "FactorContribution",
    "FittedFixedEffect",
    "FittedFormula",
    "FittedFormulas",
    "FittedTerm",
    "FixedEffect",
    "FixedEffectEncoding",
    "Formula",
    "FormulaColumn",
    "Formulas",
    "Role",
    "Term",
    "TransformCall",
    "TransformState",
    "parse",
]


def parse(formulas: str | Sequence[str]) -> Formulas:
    if isinstance(formulas, str):
        return _formulars.parse(formulas)

    if isinstance(formulas, (bytes, bytearray)):
        raise TypeError("expected a formula string or an iterable of strings")

    return _formulars.parse_many(formulas)
