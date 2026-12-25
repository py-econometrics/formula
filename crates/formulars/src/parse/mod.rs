mod ast;
mod expand;

use crate::Role;
use crate::fit::Fit;
use crate::formula::{Expression, FactorKind, Term, VariableDefinition, VaryingSlopes};
use crate::formula::{Factor, Formula, Formulas, push_unique};
use crate::parse::ast::{Compose, StepwiseOperator};
use crate::parse::expand::Expand;
use crate::transform::{
    CategoricalDefinition, ExpressionTransform, ParameterValue, PolynomialDefinition,
    StandardizeDefinition, Transform,
};
use polars::prelude::{AnyValue, PlSmallStr, Scalar};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use winnow::ascii::{Caseless, float, multispace0};
use winnow::combinator::Infix::{Left, Right};
use winnow::combinator::{
    Postfix, Prefix, alt, cut_err, delimited, eof, expression, fail, not, opt, peek, preceded,
    repeat, separated, terminated,
};
use winnow::error::{
    ContextError, ErrMode, FromExternalError, ParseError, StrContext, StrContextValue,
};
use winnow::token::{one_of, take_while};
use winnow::{ModalResult, Parser};

pub(crate) const FORMULA_SEPARATOR: char = '~';
pub(crate) const PIPE_SEPARATOR: char = '|';
const SUM_PRECEDENCE: i64 = 10;
const PRODUCT_PRECEDENCE: i64 = 20;
const ANNOTATION_PRECEDENCE: i64 = 25;
const INTERACTION_PRECEDENCE: i64 = 30;
const POWER_PRECEDENCE: i64 = 35;
// `-x^2` is `-(x^2)` and `-a:b` is `-(a:b)`, but `-x*z` is `(-x)*z`
const PREFIX_PRECEDENCE: i64 = 30;

#[derive(Debug)]
enum TransformCallArgument {
    Positional(Arc<Factor>),
    Keyword { name: String, value: ParameterValue },
}

#[derive(Debug)]
enum TransformCallError {
    UnknownTransform(String),
    DuplicateKeyword {
        name: String,
    },
    DuplicateName {
        name: String,
    },
    PositionalAfterKeyword {
        position: usize,
    },
    UnexpectedKeywords {
        transform: &'static str,
        keywords: Vec<String>,
    },
    InvalidParameter {
        transform: &'static str,
        message: String,
    },
}

impl std::fmt::Display for TransformCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateKeyword { name } => {
                write!(f, "duplicate keyword `{name}`")
            }
            Self::DuplicateName { name } => {
                write!(f, "duplicate name '{name}'")
            }
            Self::PositionalAfterKeyword { position } => {
                write!(
                    f,
                    "positional argument {position} follows a keyword argument"
                )
            }
            Self::UnknownTransform(name) => write!(f, "unknown transform `{name}`"),
            Self::UnexpectedKeywords {
                transform,
                keywords,
            } => write!(
                f,
                "unexpected keywords for transform `{transform}`: {}",
                keywords.join(", ")
            ),
            Self::InvalidParameter { transform, message } => {
                write!(
                    f,
                    "invalid parameter for transform `{transform}`: {message}"
                )
            }
        }
    }
}

impl std::error::Error for TransformCallError {}

impl TransformCallError {
    fn invalid_parameter(transform: &'static str, message: impl ToString) -> Self {
        let message = message.to_string();
        Self::InvalidParameter { transform, message }
    }
}

pub(crate) fn is_identifier_character(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_argument_boundary(c: char) -> bool {
    c.is_whitespace() || matches!(c, ',' | ')' | ']' | '}')
}

pub(crate) fn parse_scalar(cursor: &mut &str) -> ModalResult<Scalar> {
    terminated(
        alt((
            parse_literal_string,
            Caseless("true").value(Scalar::from(true)),
            Caseless("false").value(Scalar::from(false)),
            parse_literal_number,
            fail.context(StrContext::Expected(StrContextValue::Description(
                "a scalar value",
            ))),
        )),
        parse_argument_boundary,
    )
    .parse_next(cursor)
}

fn parse_parameter_value(cursor: &mut &str) -> ModalResult<ParameterValue> {
    alt((
        parse_parameter_map.map(ParameterValue::Map),
        parse_parameter_list.map(ParameterValue::List),
        parse_scalar.map(ParameterValue::Scalar),
    ))
    .parse_next(cursor)
}

fn parse_parameter_list(cursor: &mut &str) -> ModalResult<Vec<Scalar>> {
    preceded(
        ('[', multispace0),
        cut_err(terminated(
            separated(0.., parse_scalar, (multispace0, ',', multispace0)),
            (multispace0, ']'),
        )),
    )
    .parse_next(cursor)
}

fn parse_parameter_map(cursor: &mut &str) -> ModalResult<Vec<(PlSmallStr, ParameterValue)>> {
    let entry = (
        parse_string.context(StrContext::Expected(StrContextValue::Description(
            "a quoted name",
        ))),
        cut_err(preceded(
            (
                multispace0,
                ':'.context(StrContext::Expected(StrContextValue::CharLiteral(':'))),
                multispace0,
            ),
            parse_parameter_value,
        )),
    )
        .map(|(name, value)| (PlSmallStr::from(name), value));

    preceded(
        ('{', multispace0),
        cut_err(
            alt((
                '}'.value(Vec::new()),
                terminated(
                    separated(1.., entry, (multispace0, ',', multispace0)),
                    (
                        multispace0,
                        '}'.context(StrContext::Expected(StrContextValue::CharLiteral('}'))),
                    ),
                ),
            ))
            .try_map(|entries: Vec<(PlSmallStr, ParameterValue)>| {
                let mut names = BTreeSet::new();
                match entries.iter().find(|(name, _)| !names.insert(name)) {
                    Some((name, _)) => Err(TransformCallError::DuplicateName {
                        name: name.to_string(),
                    }),
                    None => Ok(entries),
                }
            }),
        ),
    )
    .parse_next(cursor)
}

/// A string in single or double quotes
fn parse_string<'i>(cursor: &mut &'i str) -> ModalResult<&'i str> {
    let (quote, expected) = alt((
        '\''.value(('\'', "a closing single quote")),
        '"'.value(('"', "a closing double quote")),
    ))
    .parse_next(cursor)?;
    cut_err(terminated(
        take_while(0.., |c: char| c != quote),
        quote.context(StrContext::Expected(StrContextValue::Description(expected))),
    ))
    .parse_next(cursor)
}

fn parse_literal_string(cursor: &mut &str) -> ModalResult<Scalar> {
    parse_string
        .map(|text: &str| Scalar::from(PlSmallStr::from(text)))
        .parse_next(cursor)
}

fn parse_quoted(cursor: &mut &str) -> ModalResult<String> {
    preceded(
        '`',
        cut_err(terminated(
            repeat(
                0..,
                alt(("``".value("`"), take_while(1.., |c: char| c != '`'))),
            ),
            '`'.context(StrContext::Expected(StrContextValue::Description(
                "a closing backtick",
            ))),
        )),
    )
    .parse_next(cursor)
}

fn has_float_marker(token: &str) -> bool {
    token.contains('.') || token.contains('e') || token.contains('E')
}

fn parse_literal_number(cursor: &mut &str) -> ModalResult<Scalar> {
    terminated(
        float::<_, f64, ErrMode<ContextError>>.with_taken(),
        not(one_of(is_identifier_character)),
    )
    .verify_map(|(value, token): (f64, &str)| {
        if has_float_marker(token) {
            value.is_finite().then(|| Scalar::from(value))
        } else {
            token.parse::<i64>().ok().map(Scalar::from)
        }
    })
    .parse_next(cursor)
}

fn parse_argument_boundary(cursor: &mut &str) -> ModalResult<()> {
    peek(alt((one_of(is_argument_boundary).void(), eof.void()))).parse_next(cursor)
}

fn parse_loadings(cursor: &mut &str) -> ModalResult<(Arc<Factor>, Vec<Arc<Factor>>)> {
    multispace0.parse_next(cursor)?;

    let first = cut_err(parse_arithmetic.context(StrContext::Label("loading")))
        .map(Arc::new)
        .parse_next(cursor)?;

    let rest = repeat(
        0..,
        preceded(
            (multispace0, ',', multispace0),
            cut_err(parse_arithmetic.context(StrContext::Label("loading"))).map(Arc::new),
        ),
    )
    .parse_next(cursor)?;

    multispace0.parse_next(cursor)?;

    Ok((first, rest))
}

fn parse_factor(cursor: &mut &str) -> ModalResult<Factor> {
    alt((parse_marked_arithmetic, parse_transform_call, parse_column)).parse_next(cursor)
}

/// Parses arithmetic expressions, e.g. `I(x + z)` or `{x*z}`
fn parse_marked_arithmetic(cursor: &mut &str) -> ModalResult<Factor> {
    let close = alt(("I(".value(')'), '{'.value('}'))).parse_next(cursor)?;
    cut_err(terminated(parse_arithmetic, close)).parse_next(cursor)
}

fn parse_column(cursor: &mut &str) -> ModalResult<Factor> {
    alt((
        parse_quoted,
        take_while(1.., is_identifier_character).map(str::to_owned),
    ))
    .map(|name: String| Factor::from(name.as_str()))
    .parse_next(cursor)
}

/// Parses fixest's `i` syntax: https://lrberge.github.io/fixest/reference/i.html
fn parse_i_call(cursor: &mut &str) -> ModalResult<Term> {
    preceded(
        ('i', '('),
        cut_err(parse_transform_arguments.try_map(lower_i_call)),
    )
    .parse_next(cursor)
}

fn parse_transform_call(cursor: &mut &str) -> ModalResult<Factor> {
    let name = terminated(take_while(1.., is_identifier_character), '(').parse_next(cursor)?;

    cut_err(parse_transform_arguments.try_map(|arguments| {
        let (positional, keywords) = split_arguments(arguments)?;
        build_call(name, positional, keywords)
    }))
    .parse_next(cursor)
}

fn parse_transform_arguments(cursor: &mut &str) -> ModalResult<Vec<TransformCallArgument>> {
    multispace0.parse_next(cursor)?;

    if cursor.starts_with(')') {
        ')'.parse_next(cursor)?;
        return Ok(Vec::new());
    }

    let arguments = separated(
        1..,
        cut_err(parse_transform_argument),
        (multispace0, ',', multispace0),
    )
    .parse_next(cursor)?;

    multispace0.parse_next(cursor)?;

    ')'.context(StrContext::Expected(StrContextValue::Description(
        "',' or ')' after an argument",
    )))
    .parse_next(cursor)?;

    Ok(arguments)
}

fn parse_transform_argument(cursor: &mut &str) -> ModalResult<TransformCallArgument> {
    alt((
        parse_transform_argument_keyword,
        parse_arithmetic.map(|factor| TransformCallArgument::Positional(Arc::new(factor))),
        fail.context(StrContext::Expected(StrContextValue::Description(
            "a transform argument",
        ))),
    ))
    .parse_next(cursor)
}

/// Parses a positional argument, in which `x + z` stands for `add(x, z)`
fn parse_arithmetic(cursor: &mut &str) -> ModalResult<Factor> {
    let operand = alt((
        // The sign is an operator, so that `-2^x` is `-(2^x)`
        preceded(not('-'), parse_literal_number).map(literal),
        parse_factor,
        delimited('(', parse_arithmetic, ')'),
    ));
    expression(delimited(multispace0, operand, multispace0))
        .prefix(
            preceded(multispace0, '-')
                .value(Prefix(PREFIX_PRECEDENCE, |_: &mut _, operand: Factor| {
                    Ok(match operand.literal().map(Scalar::as_any_value) {
                        Some(AnyValue::Int64(value)) => literal(Scalar::from(-value)),
                        Some(AnyValue::Float64(value)) => literal(Scalar::from(-value)),
                        _ => {
                            let minus_one = literal(Scalar::from(-1_i64));
                            arithmetic(ExpressionTransform::MUL, minus_one, operand)
                        }
                    })
                }))
                .context(StrContext::Expected(StrContextValue::Description(
                    "an arithmetic expression",
                ))),
        )
        .infix(alt((
            '+'.value(Left(SUM_PRECEDENCE, |_: &mut _, left, right| {
                Ok(arithmetic(ExpressionTransform::ADD, left, right))
            })),
            '-'.value(Left(SUM_PRECEDENCE, |_: &mut _, left, right| {
                Ok(arithmetic(ExpressionTransform::SUB, left, right))
            })),
            alt(("**", "^")).value(Right(POWER_PRECEDENCE, |_: &mut _, left, right| {
                Ok(arithmetic(ExpressionTransform::POW, left, right))
            })),
            '*'.value(Left(PRODUCT_PRECEDENCE, |_: &mut _, left, right| {
                Ok(arithmetic(ExpressionTransform::MUL, left, right))
            })),
            '/'.value(Left(PRODUCT_PRECEDENCE, |_: &mut _, left, right| {
                Ok(arithmetic(ExpressionTransform::DIV, left, right))
            })),
        )))
        .parse_next(cursor)
}

fn literal(value: Scalar) -> Factor {
    Factor {
        kind: FactorKind::Literal(value),
    }
}

fn arithmetic(transform: ExpressionTransform, left: Factor, right: Factor) -> Factor {
    let arguments = vec![Arc::new(left), Arc::new(right)];
    Factor::from_call(Transform::Expression(transform), arguments)
}

fn parse_transform_argument_keyword(cursor: &mut &str) -> ModalResult<TransformCallArgument> {
    let name = terminated(
        take_while(1.., is_identifier_character),
        (multispace0, '=', multispace0),
    )
    .parse_next(cursor)?;

    let value = cut_err(parse_parameter_value.context(StrContext::Label("keyword value")))
        .parse_next(cursor)?;

    Ok(TransformCallArgument::Keyword {
        name: name.to_owned(),
        value,
    })
}

#[derive(Debug, PartialEq, Eq)]
enum ConstructionError {
    Unsupported,
}

impl std::fmt::Display for ConstructionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported => f.write_str("operation is not supported"),
        }
    }
}

impl std::error::Error for ConstructionError {}

fn construction_result<T>(cursor: &mut &str, value: Option<T>) -> ModalResult<T> {
    value.ok_or_else(|| {
        ErrMode::Cut(ContextError::from_external_error(
            &*cursor,
            ConstructionError::Unsupported,
        ))
    })
}

fn parse_node<L: ParseLayer>(cursor: &mut &str) -> ModalResult<ast::ExpressionAst<L>> {
    expression(parse_operand::<L>)
        .prefix(
            preceded(multispace0, '-')
                .value(Prefix(
                    PREFIX_PRECEDENCE,
                    |cursor, node: ast::ExpressionAst<L>| {
                        construction_result(cursor, node.negate().ok())
                    },
                ))
                .context(StrContext::Expected(StrContextValue::Description(
                    "an expression",
                ))),
        )
        .infix(alt((
            '+'.value(Left(SUM_PRECEDENCE, |cursor, left, right| {
                construction_result(
                    cursor,
                    ast::ExpressionAst::<L>::binary(ast::BinaryOperator::Add, left, right).ok(),
                )
            })),
            '-'.value(Left(SUM_PRECEDENCE, |cursor, left, right| {
                construction_result(
                    cursor,
                    ast::ExpressionAst::<L>::binary(ast::BinaryOperator::Subtract, left, right)
                        .ok(),
                )
            })),
            '*'.value(Left(PRODUCT_PRECEDENCE, |cursor, left, right| {
                construction_result(
                    cursor,
                    ast::ExpressionAst::<L>::binary(
                        ast::BinaryOperator::InteractFully,
                        left,
                        right,
                    )
                    .ok(),
                )
            })),
            '/'.value(Left(PRODUCT_PRECEDENCE, |cursor, left, right| {
                construction_result(
                    cursor,
                    ast::ExpressionAst::<L>::binary(ast::BinaryOperator::Nest, left, right).ok(),
                )
            })),
            ':'.value(Right(INTERACTION_PRECEDENCE, |cursor, left, right| {
                construction_result(
                    cursor,
                    ast::ExpressionAst::<L>::binary(ast::BinaryOperator::Interact, left, right)
                        .ok(),
                )
            })),
        )))
        .postfix(postfix::<L>)
        .parse_next(cursor)
}

fn parse_stepwise_arguments<L: ParseLayer>(
    cursor: &mut &str,
) -> ModalResult<(ast::ExpressionAst<L>, Vec<ast::ExpressionAst<L>>)> {
    multispace0.parse_next(cursor)?;

    let first = cut_err(parse_node::<L>).parse_next(cursor)?;

    let rest = repeat(
        0..,
        preceded((multispace0, ',', multispace0), cut_err(parse_node::<L>)),
    )
    .parse_next(cursor)?;

    multispace0.parse_next(cursor)?;

    ')'.context(StrContext::Expected(StrContextValue::Description(
        "',' or ')' after an expression",
    )))
    .parse_next(cursor)?;

    Ok((first, rest))
}

fn parse_stepwise<L: ParseLayer>(cursor: &mut &str) -> ModalResult<ast::ExpressionAst<L>> {
    let operator = terminated(
        alt((
            "sw0".value(StepwiseOperator::Sw0),
            "sw".value(StepwiseOperator::Sw),
            "csw0".value(StepwiseOperator::Csw0),
            "csw".value(StepwiseOperator::Csw),
            "mvsw".value(StepwiseOperator::Mvsw),
        )),
        '(',
    )
    .parse_next(cursor)?;

    let (first, rest) = cut_err(parse_stepwise_arguments::<L>).parse_next(cursor)?;

    construction_result(
        cursor,
        ast::ExpressionAst::<L>::stepwise(operator, first, rest).ok(),
    )
}

fn parse_node_parenthesized<L: ParseLayer>(
    cursor: &mut &str,
) -> ModalResult<ast::ExpressionAst<L>> {
    '('.parse_next(cursor)?;

    let node = cut_err(parse_node::<L>).parse_next(cursor)?;

    cut_err(
        ')'.context(StrContext::Expected(StrContextValue::Description(
            "')' to close the parenthesized expression",
        ))),
    )
    .parse_next(cursor)?;

    Ok(node.parenthesized())
}

fn parse_operand<L: ParseLayer>(cursor: &mut &str) -> ModalResult<ast::ExpressionAst<L>> {
    delimited(
        multispace0,
        alt((
            parse_node_parenthesized::<L>,
            parse_stepwise::<L>,
            ast::ExpressionAst::<L>::atom,
        )),
        multispace0,
    )
    .parse_next(cursor)
}

/// Generic description of how the `winnow` parser converts strings to the typed AST
trait ParseAtom: Sized {
    fn parse(cursor: &mut &str) -> ModalResult<(Self, bool)>;
}

impl ParseAtom for ast::Forbidden {
    fn parse(cursor: &mut &str) -> ModalResult<(Self, bool)> {
        fail.parse_next(cursor)
    }
}

impl ParseAtom for Term {
    fn parse(cursor: &mut &str) -> ModalResult<(Self, bool)> {
        alt((
            take_while(1.., is_identifier_character)
                .verify(|name: &str| matches!(name, "0" | "1"))
                .map(|name| (Term::intercept(), name == "0")),
            parse_i_call.map(|term| (term, false)),
            parse_factor.map(|factor| (Term::from(factor), false)),
        ))
        .parse_next(cursor)
    }
}

impl ParseAtom for VariableDefinition {
    fn parse(cursor: &mut &str) -> ModalResult<(Self, bool)> {
        let (term, negate) = Term::parse(cursor)?;
        construction_result(cursor, Self::try_from(term).ok()).map(|value| (value, negate))
    }
}

impl ParseAtom for Box<ast::FormulaAst> {
    fn parse(cursor: &mut &str) -> ModalResult<(Self, bool)> {
        preceded(
            '[',
            cut_err(terminated(
                parse_nested_formula_ast,
                ']'.context(StrContext::Expected(StrContextValue::Description(
                    "']' to close the nested formula",
                ))),
            )),
        )
        .map(|formula| (Box::new(formula), false))
        .parse_next(cursor)
    }
}

trait ParseAnnotation: Sized {
    fn starts(input: &str) -> bool;
    fn parse(cursor: &mut &str) -> ModalResult<Self>;
}

impl ParseAnnotation for ast::Forbidden {
    fn starts(_: &str) -> bool {
        false
    }
    fn parse(cursor: &mut &str) -> ModalResult<Self> {
        fail.parse_next(cursor)
    }
}

impl ParseAnnotation for VaryingSlopes {
    fn starts(input: &str) -> bool {
        input.starts_with('[')
    }
    fn parse(cursor: &mut &str) -> ModalResult<Self> {
        let intercept = alt(("[[".value(false), '['.value(true))).parse_next(cursor)?;
        let close = if intercept { "]" } else { "]]" };
        let (first, rest) =
            cut_err(terminated(parse_loadings, (close, multispace0))).parse_next(cursor)?;
        Ok(Self {
            intercept,
            first,
            rest,
        })
    }
}

// Alias for [`ast::Layer`] for more compact type bounds in `parse_node` etc
trait ParseLayer:
    ast::Layer<Atom: ParseAtom, Inner: ParseExpression, Annotation: ParseAnnotation>
{
}
impl<L> ParseLayer for L where
    L: ast::Layer<Atom: ParseAtom, Inner: ParseExpression, Annotation: ParseAnnotation>
{
}

trait ParseExpression: Compose {
    fn atom(cursor: &mut &str) -> ModalResult<Self>;
    fn annotation_starts(input: &str) -> bool;
    fn annotation(self, cursor: &mut &str) -> ModalResult<Self>;
}

impl ParseExpression for ast::Forbidden {
    fn atom(cursor: &mut &str) -> ModalResult<Self> {
        fail.parse_next(cursor)
    }
    fn annotation_starts(_: &str) -> bool {
        false
    }
    fn annotation(self, _: &mut &str) -> ModalResult<Self> {
        match self {}
    }
}

impl<L: ParseLayer> ParseExpression for ast::ExpressionAst<L> {
    fn atom(cursor: &mut &str) -> ModalResult<Self> {
        match opt(L::Atom::parse).parse_next(cursor)? {
            Some((atom, false)) => Ok(Self::Atom(atom)),
            Some((atom, true)) => construction_result(cursor, Self::Atom(atom).negate().ok()),
            None => L::Inner::atom(cursor).map(Self::embed),
        }
    }

    fn annotation_starts(input: &str) -> bool {
        L::Annotation::starts(input) || L::Inner::annotation_starts(input)
    }

    fn annotation(self, cursor: &mut &str) -> ModalResult<Self> {
        if L::Annotation::starts(cursor) {
            let annotation = L::Annotation::parse(cursor)?;
            return construction_result(cursor, self.annotate(annotation));
        }
        match self.into_inner() {
            Ok(inner) => inner.annotation(cursor).map(Self::embed),
            Err(_) => construction_result(cursor, None),
        }
    }
}

fn postfix<'i, L: ParseLayer>(
    cursor: &mut &'i str,
) -> ModalResult<Postfix<&'i str, ast::ExpressionAst<L>, ErrMode<ContextError>>> {
    if ast::ExpressionAst::<L>::annotation_starts(cursor) {
        Ok(Postfix(ANNOTATION_PRECEDENCE, |cursor, node| {
            node.annotation(cursor)
        }))
    } else {
        let pow = alt(("^", "**"));
        pow.value(Postfix(
            POWER_PRECEDENCE,
            |cursor, base: ast::ExpressionAst<L>| {
                let exponent = cut_err(preceded(multispace0, parse_exponent)).parse_next(cursor)?;
                multispace0.parse_next(cursor)?;
                construction_result(cursor, base.power(exponent).ok())
            },
        ))
        .parse_next(cursor)
    }
}

/// A positive integer exponent of `^` or `**`.
fn parse_exponent(cursor: &mut &str) -> ModalResult<u32> {
    take_while(1.., |c: char| c.is_ascii_digit())
        .try_map(str::parse::<u32>)
        .verify(|exponent| *exponent >= 1)
        .context(StrContext::Expected(StrContextValue::Description(
            "a positive integer exponent",
        )))
        .parse_next(cursor)
}

fn parse_formula_ast(cursor: &mut &str) -> ModalResult<ast::FormulaAst> {
    let first = preceded(multispace0, parse_node::<ast::MultistageFormula>).parse_next(cursor)?;

    // Without `~`, the first expression is the right-hand side and there is no response
    let (left, right) = if opt(FORMULA_SEPARATOR).parse_next(cursor)?.is_some() {
        let right = preceded(
            multispace0,
            cut_err(
                parse_node::<ast::MultistageFormula>
                    .context(StrContext::Label("right-hand expression")),
            ),
        )
        .parse_next(cursor)?;
        (Some(first), right)
    } else {
        (None, first)
    };

    let fixed_effects = opt(preceded(
        PIPE_SEPARATOR,
        cut_err(
            parse_node::<ast::FixedEffects>.context(StrContext::Label("fixed-effect expression")),
        ),
    ))
    .parse_next(cursor)?;

    Ok(ast::FormulaAst {
        left,
        right,
        fixed_effects,
    })
}

fn parse_nested_formula_ast(cursor: &mut &str) -> ModalResult<ast::FormulaAst> {
    let formula = parse_formula_ast(cursor)?;
    if formula.left.is_none() {
        return fail
            .context(StrContext::Expected(StrContextValue::CharLiteral(
                FORMULA_SEPARATOR,
            )))
            .parse_next(cursor);
    }
    Ok(formula)
}

pub(crate) type ParseResult<'i, T> = Result<T, ParseError<&'i str, ContextError>>;

pub fn parse(source: &str) -> ParseResult<'_, Formulas> {
    parse_many(std::iter::once(source))
}

pub fn parse_many<'a>(input: impl IntoIterator<Item = &'a str>) -> ParseResult<'a, Formulas> {
    let mut formulas: Vec<Formula> = Vec::new();

    for source in input {
        let expanded = terminated(
            parse_formula_ast,
            eof.context(StrContext::Expected(StrContextValue::Description(
                "a formula operator or end of input",
            ))),
        )
        .map(|node| node.expand())
        .parse(source)?;

        for formula in expanded {
            push_unique(&mut formulas, formula);
        }
    }

    Ok(Formulas::new(formulas))
}

pub(crate) fn parse_term(source: &str, role: Role) -> ParseResult<'_, Expression> {
    let parser = |cursor: &mut &str| -> ModalResult<Expression> {
        let mut alternatives = match role {
            Role::Dependent | Role::Independent => {
                parse_node::<ast::SingleSimpleFormula>(cursor)?.expand()
            }
            Role::FixedEffect => {
                let node = parse_node::<ast::SingleFixedEffects>(cursor)?;
                node.expand()
            }
        };

        Ok(alternatives.remove(0))
    };

    delimited(multispace0, parser, (multispace0, eof)).parse(source)
}

/// Builds a call of the transform `name`
fn build_call(
    name: &str,
    mut arguments: Vec<Arc<Factor>>,
    mut keywords: Keywords,
) -> Result<Factor, TransformCallError> {
    let transform = match name {
        "log" => Transform::Expression(ExpressionTransform::LOG),
        "exp" => Transform::Expression(ExpressionTransform::EXP),
        "sqrt" => Transform::Expression(ExpressionTransform::SQRT),
        "add" => Transform::Expression(ExpressionTransform::ADD),
        "sub" => Transform::Expression(ExpressionTransform::SUB),
        "mul" => Transform::Expression(ExpressionTransform::MUL),
        "div" => Transform::Expression(ExpressionTransform::DIV),
        "pow" => Transform::Expression(ExpressionTransform::POW),
        "center" => Transform::Standardize(Fit::Unfitted(StandardizeDefinition::CENTER)),
        "scale" => Transform::Standardize(Fit::Unfitted(StandardizeDefinition::SCALE)),
        "C" => {
            let omit = keywords.remove(CategoricalDefinition::OMIT_PARAMETER);
            let keep = keywords.remove(CategoricalDefinition::KEEP_PARAMETER);
            let bins = keywords.remove(CategoricalDefinition::BIN_PARAMETER);
            let reference = keywords.remove(CategoricalDefinition::REFERENCE_PARAMETER);
            let definition = CategoricalDefinition::from_parameters(omit, keep, bins, reference)
                .map_err(|error| TransformCallError::invalid_parameter("C", error))?;

            Transform::C(Fit::Unfitted(definition))
        }
        "poly" => {
            let mut degree = keywords.remove(PolynomialDefinition::DEGREE_PARAMETER);
            // A literal after the input is the degree
            if let [_, second] = arguments.as_slice()
                && let Some(value) = second.literal().cloned()
            {
                if degree.is_some() {
                    let message = "the degree is given both by position and as `degree`";
                    return Err(TransformCallError::invalid_parameter("poly", message));
                }
                degree = Some(ParameterValue::Scalar(value));
                arguments.pop();
            }
            if arguments.len() != 1 {
                let message = "expected one input and an optional positive integer degree";
                return Err(TransformCallError::invalid_parameter("poly", message));
            }
            let raw = keywords.remove(PolynomialDefinition::RAW_PARAMETER);
            let definition = PolynomialDefinition::from_parameters(degree, raw)
                .map_err(|error| TransformCallError::invalid_parameter("poly", error))?;

            Transform::Poly(Fit::Unfitted(definition))
        }
        // `i` is lowered where a term is parsed, so here it is nested in a transform
        "i" => {
            return Err(TransformCallError::invalid_parameter(
                "i",
                "`i` can only be used as a term",
            ));
        }
        _ => return Err(TransformCallError::UnknownTransform(name.to_owned())),
    };
    keywords.reject_unexpected(transform.name())?;

    Ok(Factor::from_call(transform, arguments))
}

fn split_arguments(
    arguments: Vec<TransformCallArgument>,
) -> Result<(Vec<Arc<Factor>>, Keywords), TransformCallError> {
    let mut positional = Vec::new();
    let mut keywords = Keywords::default();
    let mut saw_keyword = false;

    for (index, argument) in arguments.into_iter().enumerate() {
        match argument {
            TransformCallArgument::Positional(argument) if !saw_keyword => {
                positional.push(argument);
            }
            TransformCallArgument::Positional(_) => {
                return Err(TransformCallError::PositionalAfterKeyword {
                    position: index + 1,
                });
            }
            TransformCallArgument::Keyword { name, value } => {
                saw_keyword = true;
                keywords.insert(name, value)?;
            }
        }
    }

    Ok((positional, keywords))
}

/// Lowers fixest's `i` syntax into native categorical interactions
fn lower_i_call(arguments: Vec<TransformCallArgument>) -> Result<Term, TransformCallError> {
    let (positional, keywords) = split_arguments(arguments)?;
    let mut first = BTreeMap::new();
    let mut second = BTreeMap::new();
    for (name, value) in keywords.mapping {
        match name.strip_suffix('2') {
            // A keyword ending in `2` applies to `i`'s second positional argument
            Some(name) => second.insert(name.to_owned(), value),
            None => first.insert(name, value),
        };
    }
    let invalid = |message: String| TransformCallError::invalid_parameter("i", message);

    match positional.as_slice() {
        [factor] => {
            // Providing a keyword for the optional second positional argument is invalid here
            if let Some(name) = second.keys().next() {
                return Err(invalid(format!("`{name}2` needs a second argument")));
            }
            Ok(Term::from(categorical(Arc::clone(factor), first)?))
        }
        [_, var] if var.literal().is_some() => {
            let literal = var.render();
            Err(invalid(format!(
                "the second argument must be a variable, received a literal: {literal}"
            )))
        }
        [factor, var] => {
            let var = if second.is_empty() {
                Arc::clone(var)
            } else {
                Arc::new(categorical(Arc::clone(var), second)?)
            };
            Ok([Arc::new(categorical(Arc::clone(factor), first)?), var]
                .into_iter()
                .collect())
        }
        _ => Err(invalid("expected one or two arguments".into())),
    }
}

/// Builds a categorically encoded factor `C(f, ...)` and adds the keywords of `i`
fn categorical(
    factor: Arc<Factor>,
    keywords: BTreeMap<String, ParameterValue>,
) -> Result<Factor, TransformCallError> {
    let mut parameters = Keywords::default();
    let inputs = match &factor.kind {
        FactorKind::Call {
            transform: transform @ Transform::C(_),
            arguments,
        } => {
            for (name, value) in transform.parameters() {
                parameters.insert(name.to_owned(), value)?;
            }
            arguments.clone()
        }
        _ => vec![factor],
    };
    for (name, value) in keywords {
        // The `ref` keyword in `i` means omit that level for consistency with `fixest`
        let name = if name == CategoricalDefinition::REFERENCE_PARAMETER {
            CategoricalDefinition::OMIT_PARAMETER.to_owned()
        } else {
            name
        };
        parameters.insert(name, value)?;
    }

    build_call("C", inputs, parameters)
}

#[derive(Default)]
struct Keywords {
    mapping: BTreeMap<String, ParameterValue>,
}

impl Keywords {
    fn insert(&mut self, name: String, value: ParameterValue) -> Result<(), TransformCallError> {
        if self.mapping.contains_key(&name) {
            return Err(TransformCallError::DuplicateKeyword { name });
        }
        self.mapping.insert(name, value);
        Ok(())
    }

    fn remove(&mut self, name: &str) -> Option<ParameterValue> {
        self.mapping.remove(name)
    }

    fn reject_unexpected(&self, transform: &'static str) -> Result<(), TransformCallError> {
        if self.mapping.is_empty() {
            Ok(())
        } else {
            Err(TransformCallError::UnexpectedKeywords {
                transform,
                keywords: self.mapping.keys().cloned().collect(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formulas that `source` stands for, as text
    fn expand(source: &str) -> Vec<String> {
        let formulas = parse(source).unwrap();
        formulas.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn operators_expand_to_terms() {
        for (source, expected) in [
            ("y ~ a + b", "y ~ 1 + a + b"),
            ("y ~ a + b - a", "y ~ 1 + b"),
            ("y ~ a:b", "y ~ 1 + a:b"),
            ("y ~ a*b", "y ~ 1 + a + b + a:b"),
            ("y ~ a/b", "y ~ 1 + a + a:b"),
            ("y ~ (a + b)/c", "y ~ 1 + a + b + a:b:c"),
            ("y ~ (a + b + c)^2", "y ~ 1 + a + b + c + a:b + a:c + b:c"),
            ("y ~ (a + b)**2", "y ~ 1 + a + b + a:b"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn operators_follow_their_precedence() {
        for (source, expected) in [
            ("y ~ a + b:c", "y ~ 1 + a + b:c"),
            ("y ~ a + b*c", "y ~ 1 + a + b + c + b:c"),
            ("y ~ a*b:c", "y ~ 1 + a + b:c + a:b:c"),
            ("y ~ a/b:c", "y ~ 1 + a + a:b:c"),
            ("y ~ a*b/c", "y ~ 1 + a + b + a:b + a:b:c"),
            ("y ~ a/b*c", "y ~ 1 + a + a:b + c + a:c + a:b:c"),
            ("y ~ a/b/c", "y ~ 1 + a + a:b + a:b:c"),
            ("y ~ a*b*c", "y ~ 1 + a + b + a:b + c + a:c + b:c + a:b:c"),
            ("y ~ a*(b/c)", "y ~ 1 + a + b + b:c + a:b + a:b:c"),
            ("y ~ (a + b):c", "y ~ 1 + a:c + b:c"),
            ("y ~ a:(b + c)^2", "y ~ 1 + a:b + a:c + a:b:c"),
            ("y ~ (a + b):(c + d)^1", "y ~ 1 + a:c + a:d + b:c + b:d"),
            ("y ~ a + b - a:b - a", "y ~ 1 + b"),
            ("y ~ a*b + -a:b", "y ~ 1 + a + b"),
            ("y ~ a + b + -a^2", "y ~ 1 + b"),
            ("y ~ -1*x", "y ~ 1 + x"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn powers_stop_at_the_number_of_terms() {
        assert_eq!(expand("y ~ (a + b)^4294967295"), ["y ~ 1 + a + b + a:b"]);
    }

    #[test]
    fn exponents_must_be_positive_integers() {
        for exponent in ["0", "-1", "2.5", "x", ""] {
            let source = format!("y ~ (a + b)^{exponent}");
            assert!(parse(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn repeated_factors_and_terms_are_dropped() {
        for (source, expected) in [
            ("y ~ x + x", "y ~ 1 + x"),
            ("y ~ x:x", "y ~ 1 + x"),
            ("y ~ a:b + b:a", "y ~ 1 + a:b"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn zero_and_one_control_the_intercept() {
        for (source, expected) in [
            ("y ~ 1", "y ~ 1"),
            ("y ~ 0 + x", "y ~ x - 1"),
            ("y ~ x + 0", "y ~ x - 1"),
            ("y ~ x - 0", "y ~ 1 + x"),
            ("y ~ x - 1", "y ~ x - 1"),
            ("y ~ -1 + x", "y ~ x - 1"),
            ("y ~ x - 1 + 1", "y ~ 1 + x"),
            ("y ~ x + 0 + 1 - 1", "y ~ x - 1"),
            ("y ~ 0 + (1 + x)/z", "y ~ 1 + x + x:z"),
            ("y ~ 1:x", "y ~ 1 + x"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn subtraction_in_parentheses_is_local() {
        for (source, expected) in [
            ("y ~ (x - 1)", "y ~ 1 + x"),
            ("y ~ -(x + 1) + z", "y ~ z - 1"),
            ("y ~ x - (-z)", "y ~ 1 + x"),
            ("y ~ x - -z", "y ~ 1 + x + z"),
            ("y ~ --x", "y ~ 1 + x"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn formulas_have_a_response_terms_and_fixed_effects() {
        for (source, expected) in [
            ("y ~ x", "y ~ 1 + x"),
            ("y ~ x | f", "y ~ x - 1 | f"),
            ("x | f", "x - 1 | f"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn whitespace_is_ignored() {
        for source in [
            "y~z+C(x,omit=1)|f[t]",
            " y ~ z +\n C(\tx,\nomit\t=\t1\n) \t| f [ t ] ",
        ] {
            assert_eq!(expand(source), ["y ~ z + C(x, omit=1) - 1 | f[t]"]);
        }
    }

    #[test]
    fn incomplete_formulas_are_rejected() {
        for source in [
            "",
            "y ~",
            "~ x",
            "y ~ x +",
            "y ~ x z",
            "y ~ (x",
            "y ~ x)",
            "y ~ `x",
            "y ~ x ~ z",
            "y ~ x |",
            "y ~ x | f | g",
        ] {
            assert!(parse(source).is_err(), "{source}");
        }
    }

    #[test]
    fn errors_point_to_the_problem() {
        for (source, offset) in [
            ("y x", 2),
            ("y ~", 3),
            ("y ~ x |", 7),
            ("y ~ (`収入` + )", 16),
            ("y ~ [a ~ z", 10),
            ("y ~ C(x,,z)", 8),
            ("y ~ C(x, omit=)", 14),
            ("y ~ C(x, omit='a)", 17),
            ("y ~ sw(x z)", 9),
        ] {
            assert_eq!(parse(source).unwrap_err().offset(), offset, "{source}");
        }
    }

    #[test]
    fn errors_name_the_formula_that_failed() {
        let error = parse_many(["y ~ x", "y ~ x +", "y ~ z"]).unwrap_err();
        assert_eq!(*error.input(), "y ~ x +");
    }

    #[test]
    fn bare_names_have_letters_digits_and_underscores() {
        let source = "y ~ 1 + größe_2 + 1x + 0x + i + sw + csw0_x + log(2nd)";
        assert_eq!(expand(source), [source]);
        assert!(parse("y ~ tax.rate").is_err());
    }

    #[test]
    fn quoted_names_have_any_character() {
        for (source, expected) in [
            ("y ~ `x`", "y ~ 1 + x"),
            ("y ~ `a/b + c`", "y ~ 1 + `a/b + c`"),
            ("y ~ ` x `", "y ~ 1 + ` x `"),
            ("y ~ `a``b`", "y ~ 1 + `a``b`"),
            ("y ~ ``", "y ~ 1 + ``"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn quoted_numbers_are_columns() {
        let source = "y ~ 1 + `0` + `1` + sub(x, `2`)";
        assert_eq!(expand(source), [source]);
    }

    #[test]
    fn numbers_keep_their_type() {
        for (number, expected) in [
            ("2", "2"),
            ("2.0", "2.0"),
            ("-2", "-2"),
            ("-0.5", "-0.5"),
            ("1e3", "1000.0"),
            ("1E3", "1000.0"),
        ] {
            let expected = format!("y ~ 1 + pow(x, {expected}) + C(x, omit={expected})");
            let source = format!("y ~ pow(x, {number}) + C(x, omit={number})");
            assert_eq!(expand(&source), [expected]);
        }
    }

    #[test]
    fn parameters_out_of_range_are_rejected() {
        for number in ["9223372036854775808", "1e999"] {
            assert!(parse(&format!("y ~ C(x, omit={number})")).is_err());
        }
    }

    #[test]
    fn text_and_booleans_are_parameters() {
        for (value, expected) in [
            ("'a b'", "'a b'"),
            ("\"it's\"", "\"it's\""),
            ("''", "''"),
            ("'true'", "'true'"),
            ("TRUE", "True"),
            ("False", "False"),
        ] {
            let source = format!("y ~ C(x, omit={value})");
            assert_eq!(expand(&source), [format!("y ~ 1 + C(x, omit={expected})")]);
        }
    }

    #[test]
    fn arithmetic_follows_its_precedence() {
        for (source, expected) in [
            ("a + b*c", "add(a, mul(b, c))"),
            ("(a + b)*c", "mul(add(a, b), c)"),
            ("a - b - c", "sub(a, b, c)"),
            ("a - (b - c)", "sub(a, sub(b, c))"),
            ("a/b/c", "div(a, b, c)"),
            ("a/(b/c)", "div(a, div(b, c))"),
            ("a^b**c", "pow(a, pow(b, c))"),
            ("(a^b)^c", "pow(pow(a, b), c)"),
            ("-a^2", "mul(-1, pow(a, 2))"),
            ("-2^a", "mul(-1, pow(2, a))"),
            ("a^-2", "pow(a, -2)"),
        ] {
            let source = format!("y ~ log({source})");
            assert_eq!(expand(&source), [format!("y ~ 1 + log({expected})")]);
        }
    }

    #[test]
    fn arithmetic_needs_a_marker_outside_of_calls() {
        for (source, expected) in [
            ("I(y - x) ~ {x*z}:w", "sub(y, x) ~ 1 + mul(x, z):w"),
            (
                "y ~ i(f, x + 1) | g[x^2]",
                "y ~ C(f):add(1, x) - 1 | g[pow(x, 2)]",
            ),
            ("y ~ I(x)", "y ~ 1 + x"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn malformed_arithmetic_is_rejected() {
        for source in [
            "log(x +)", "log((x)", "log(x z)", "I(x, z)", "I(x", "{x + z",
        ] {
            assert!(parse(&format!("y ~ {source}")).is_err(), "{source}");
        }
    }

    #[test]
    fn sums_and_products_ignore_order_and_grouping() {
        for (source, expected) in [
            ("I(c + (b + a))", "add(a, b, c)"),
            ("add(add(c, a), b)", "add(a, b, c)"),
            ("I(c*(b*a))", "mul(a, b, c)"),
        ] {
            let source = format!("y ~ {source} + {expected}");
            assert_eq!(expand(&source), [format!("y ~ 1 + {expected}")]);
        }
    }

    #[test]
    fn calls_are_kept_as_written() {
        for call in [
            "log(x)",
            "exp(x)",
            "sqrt(x)",
            "add(x, z)",
            "sub(z, x)",
            "mul(x, z)",
            "div(z, x)",
            "pow(z, x)",
            "center(x)",
            "scale(x)",
            "poly(x, degree=2, raw=true)",
            "C(log(x))",
            // Merging the calls would hide that one argument is missing
            "add(add(x), z)",
        ] {
            let source = format!("y ~ 1 + {call}");
            assert_eq!(expand(&source), [source]);
        }
    }

    #[test]
    fn malformed_calls_are_rejected() {
        for source in [
            "unknown(x)",
            // The name of an internal encoding
            "F(x)",
            "log (x)",
            "log(x",
            "log(x,)",
            "log(x, base=2)",
            "center(x, y=1)",
            "poly(x, unknown=1)",
            "C(x, unknown=1)",
            "C(x, omit='a', omit='b')",
            "C(x, omit='a', z)",
            "C(x, omit=['a',])",
            "C(x, omit=['a')",
        ] {
            assert!(parse(&format!("y ~ {source}")).is_err(), "{source}");
        }
    }

    #[test]
    fn poly_accepts_its_degree_by_position() {
        for (source, expected) in [
            ("poly(x)", "poly(x, degree=1, raw=false)"),
            ("poly(x, 2)", "poly(x, degree=2, raw=false)"),
            ("poly(x, 2, raw=true)", "poly(x, degree=2, raw=true)"),
        ] {
            let source = format!("y ~ {source}");
            assert_eq!(expand(&source), [format!("y ~ 1 + {expected}")]);
        }
    }

    #[test]
    fn invalid_poly_parameters_are_rejected() {
        for source in [
            "poly(x, z)",
            "poly(x, 2, 3)",
            "poly(x, 2, degree=2)",
            "poly(x, degree=[2])",
            "poly(x, raw=[true])",
        ] {
            assert!(parse(&format!("y ~ {source}")).is_err(), "{source}");
        }
    }

    #[test]
    fn categorical_parameters_are_kept() {
        for parameters in [
            "omit='a'",
            "omit=['a', 'b']",
            "keep=['a', 'b']",
            "ref='a'",
            "bin={'bc': ['b', 'c'], 'a': 'd'}, omit='bc'",
        ] {
            let source = format!("y ~ 1 + C(x, {parameters})");
            assert_eq!(expand(&source), [source]);
        }
    }

    #[test]
    fn empty_omit_and_bin_have_no_effect() {
        for (source, expected) in [
            ("C(x, omit=[], bin={})", "C(x)"),
            ("C(x, omit=[], keep='a')", "C(x, keep='a')"),
        ] {
            let source = format!("y ~ {source}");
            assert_eq!(expand(&source), [format!("y ~ 1 + {expected}")]);
        }
    }

    #[test]
    fn omit_keep_and_ref_exclude_each_other() {
        for parameters in [
            "omit='a', keep='b'",
            "omit='a', ref='b'",
            "keep='a', ref='a'",
        ] {
            let source = format!("y ~ C(x, {parameters})");
            assert!(parse(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn invalid_categorical_parameters_are_rejected() {
        for parameters in [
            "keep=[]",
            "ref=['a', 'b']",
            "omit={'a': 'b'}",
            "keep={'a': 'b'}",
            "bin='a'",
            "bin=['a']",
            "bin={'a': []}",
            "bin={'a': {'b': 'c'}}",
            "bin={'a': 'b', 'a': 'c'}",
            "bin={a: 'b'}",
            "bin={'a': 'b'",
        ] {
            let source = format!("y ~ C(x, {parameters})");
            assert!(parse(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn i_stands_for_categorical_interactions() {
        for (source, expected) in [
            ("i(f)", "C(f)"),
            ("i(f, x)", "C(f):x"),
            ("i(f, x, ref='a')", "C(f, omit='a'):x"),
            (
                "i(f, g, keep='a', ref2='b')",
                "C(f, keep='a'):C(g, omit='b')",
            ),
            // `ref` of `C` only picks the reference level, `ref` of `i` leaves it out
            ("i(C(f, ref='a'), x)", "C(f, ref='a'):x"),
            (
                "i(C(f, bin={'b': 'a'}), ref='b')",
                "C(f, bin={'b': 'a'}, omit='b')",
            ),
            ("sw(i(f, x), z)", "C(f):x"),
        ] {
            let source = format!("y ~ {source}");
            assert_eq!(expand(&source)[0], format!("y ~ 1 + {expected}"));
        }
    }

    #[test]
    fn invalid_i_calls_are_rejected() {
        for source in [
            "i()",
            "i(f, x, z)",
            "i(f, 2)",
            "i(f, ref2='b')",
            "i(f, omit='a', ref='b')",
            "i(C(f, omit='a'), ref='b')",
            "log(i(f))",
        ] {
            assert!(parse(&format!("y ~ {source}")).is_err(), "{source}");
        }
    }

    #[test]
    fn stepwise_calls_expand_to_several_formulas() {
        for (source, expected) in [
            ("sw(x, z)", &["1 + x", "1 + z"][..]),
            ("sw0(x, z)", &["1", "1 + x", "1 + z"]),
            ("csw(x, z)", &["1 + x", "1 + x + z"]),
            ("csw0(x, z)", &["1", "1 + x", "1 + x + z"]),
            (
                "mvsw(a, b, c)",
                &[
                    "1",
                    "1 + a",
                    "1 + b",
                    "1 + c",
                    "1 + a + b",
                    "1 + a + c",
                    "1 + b + c",
                    "1 + a + b + c",
                ],
            ),
            (
                "mvsw(sw(a, b), c)",
                &["1", "1 + a", "1 + b", "1 + c", "1 + a + c", "1 + b + c"],
            ),
            ("sw(a, sw0(b))", &["1 + a", "1", "1 + b"]),
            (
                "csw(sw(a, b), sw(c, d))",
                &[
                    "1 + a",
                    "1 + b",
                    "1 + a + c",
                    "1 + a + d",
                    "1 + b + c",
                    "1 + b + d",
                ],
            ),
        ] {
            let expected: Vec<_> = expected
                .iter()
                .map(|right| format!("y ~ {right}"))
                .collect();
            assert_eq!(expand(&format!("y ~ {source}")), expected);
        }
    }

    #[test]
    fn operators_apply_to_every_stepwise_alternative() {
        for (source, expected) in [
            ("a + sw(x, z)", ["1 + a + x", "1 + a + z"]),
            ("x + z - sw(x, z)", ["1 + z", "1 + x"]),
            ("a:sw(x, z)", ["1 + a:x", "1 + a:z"]),
            ("sw(x, z)*a", ["1 + x + a + a:x", "1 + z + a + a:z"]),
            ("sw(x, z)/a", ["1 + x + a:x", "1 + z + a:z"]),
            ("sw(x, z + a)^2", ["1 + x", "1 + z + a + a:z"]),
            ("sw0(x):a", ["1", "1 + a:x"]),
            ("sw0(x)/a", ["1", "1 + x + a:x"]),
        ] {
            let expected = expected.map(|right| format!("y ~ {right}"));
            assert_eq!(expand(&format!("y ~ {source}")), expected);
        }
    }

    #[test]
    fn stepwise_alternatives_share_the_intercept_of_the_formula() {
        for (source, expected) in [
            ("y ~ x - 1 + sw0(z)", ["y ~ x - 1", "y ~ x + z - 1"]),
            ("y ~ sw0(x) - 1", ["y ~ -1", "y ~ x - 1"]),
            ("y ~ sw(x - 1, z)", ["y ~ 1 + x", "y ~ 1 + z"]),
        ] {
            assert_eq!(expand(source), expected, "{source}");
        }
    }

    #[test]
    fn every_part_of_a_formula_may_be_stepwise() {
        assert_eq!(
            expand("sw(y, w) ~ sw(x, z) | sw0(f)"),
            [
                "y ~ 1 + x",
                "y ~ x - 1 | f",
                "y ~ 1 + z",
                "y ~ z - 1 | f",
                "w ~ 1 + x",
                "w ~ x - 1 | f",
                "w ~ 1 + z",
                "w ~ z - 1 | f",
            ]
        );
    }

    #[test]
    fn equal_formulas_are_kept_once() {
        for source in [
            "y ~ sw(x, x + x)",
            "y ~ x + sw(z:w, w:z)",
            "y ~ x | sw(f[t] + f[u], f[u] + f[t])",
        ] {
            assert_eq!(expand(source).len(), 1, "{source}");
        }
        assert_eq!(parse_many(["y ~ sw(x, z)", "y ~ x"]).unwrap().len(), 2);
    }

    #[test]
    fn malformed_stepwise_calls_are_rejected() {
        for source in [
            "sw()",
            "sw(x,)",
            "sw(x",
            "sw (x)",
            "sw(x, omit=1)",
            "log(sw(x, z))",
        ] {
            assert!(parse(&format!("y ~ {source}")).is_err(), "{source}");
        }
    }

    #[test]
    fn fixed_effects_combine_columns() {
        for (source, expected) in [
            ("f + g", "f + g"),
            ("f + f", "f"),
            ("(f + g):h", "f:h + g:h"),
            ("f:g + g:f", "f:g"),
        ] {
            let source = format!("y ~ x | {source}");
            assert_eq!(expand(&source), [format!("y ~ x - 1 | {expected}")]);
        }
    }

    #[test]
    fn invalid_fixed_effects_are_rejected() {
        for source in [
            "0",
            "1",
            "f - 1",
            "f - g",
            "-f",
            "f*g",
            "f/g",
            "(f + g)^2",
            "log(f)",
            "[a ~ z]",
        ] {
            assert!(parse(&format!("y ~ x | {source}")).is_err(), "{source}");
        }
    }

    #[test]
    fn varying_slopes_of_a_group_are_merged() {
        for (source, expected) in [
            ("f[t]", "f[t]"),
            ("f[[t]]", "f[[t]]"),
            ("f[[2.5]]", "f[[2.5]]"),
            ("f[u, t, u]", "f[t, u]"),
            ("f[u] + f[t]", "f[t, u]"),
            ("f[[t]] + g + f", "f[t] + g"),
            ("f:g[t]", "f:g[t]"),
            ("(f + g)[t]", "f[t] + g[t]"),
        ] {
            let formulas = expand(&format!("y ~ x - 1 | {source}"));
            assert_eq!(formulas, [format!("y ~ x - 1 | {expected}")], "{source}");
        }
    }

    #[test]
    fn varying_slopes_may_be_stepwise() {
        assert_eq!(
            expand("y ~ x - 1 | csw(f[[t]], g[u])"),
            ["y ~ x - 1 | f[[t]]", "y ~ x - 1 | f[[t]] + g[u]"]
        );
        assert_eq!(
            expand("y ~ x - 1 | sw(f, g)[t]"),
            ["y ~ x - 1 | f[t]", "y ~ x - 1 | g[t]"]
        );
    }

    #[test]
    fn only_group_intercepts_replace_the_intercept() {
        for (source, expected) in [
            ("y ~ x | f[t]", "y ~ x - 1 | f[t]"),
            ("y ~ x + 1 | f", "y ~ x - 1 | f"),
            ("y ~ x | f[[t]]", "y ~ 1 + x | f[[t]]"),
            ("y ~ x | f[[t]] + g", "y ~ x - 1 | f[[t]] + g"),
        ] {
            assert_eq!(expand(source), [expected], "{source}");
        }
    }

    #[test]
    fn invalid_varying_slopes_are_rejected() {
        for source in [
            "y ~ x[t]",
            "y ~ x | f[]",
            "y ~ x | f[t,]",
            "y ~ x | f[t",
            "y ~ x | f[[t]",
            "y ~ x | f:(g[t])",
            "y ~ x | f[t][u]",
            "y ~ x | (f[t])[u]",
        ] {
            assert!(parse(source).is_err(), "{source}");
        }
    }

    #[test]
    fn child_formulas_stay_in_their_place() {
        for source in [
            "y ~ 1 + x + [a ~ 1 + z + [b ~ 1 + w]] + [c ~ v - 1 | f]",
            "y + [a ~ 1 + z] ~ 1 + x",
        ] {
            assert_eq!(expand(source), [source]);
        }
    }

    #[test]
    fn child_formulas_have_their_own_intercept() {
        for (source, expected) in [
            ("y ~ x - 1 + [a ~ z]", "y ~ x - 1 + [a ~ 1 + z]"),
            ("y ~ x + [a ~ z - 1]", "y ~ 1 + x + [a ~ z - 1]"),
            ("y ~ x + [a ~ z] | f", "y ~ x - 1 + [a ~ 1 + z] | f"),
        ] {
            assert_eq!(parse(source).unwrap(), parse(expected).unwrap(), "{source}");
        }
    }

    #[test]
    fn subtraction_removes_whole_child_formulas() {
        for (source, expected) in [
            ("y ~ x + [a ~ z] - [a ~ z]", "y ~ x"),
            ("y ~ x + z + [a ~ z] - z", "y ~ x + [a ~ z]"),
            ("y ~ [a ~ z + [b ~ w]] - [b ~ w]", "y ~ [a ~ z + [b ~ w]]"),
            ("y ~ [a ~ z] - -x", "y ~ [a ~ z] + x"),
        ] {
            assert_eq!(parse(source).unwrap(), parse(expected).unwrap(), "{source}");
        }
    }

    #[test]
    fn child_formulas_may_be_stepwise() {
        for (source, expected) in [
            (
                "y ~ sw(x, w) + [a ~ sw(z, v)]",
                &[
                    "y ~ x + [a ~ z]",
                    "y ~ x + [a ~ v]",
                    "y ~ w + [a ~ z]",
                    "y ~ w + [a ~ v]",
                ][..],
            ),
            (
                "y ~ csw0([a ~ z], [b ~ w])",
                &["y ~ 1", "y ~ [a ~ z]", "y ~ [a ~ z] + [b ~ w]"],
            ),
        ] {
            let expected = parse_many(expected.iter().copied()).unwrap();
            assert_eq!(parse(source).unwrap(), expected, "{source}");
        }
    }

    #[test]
    fn invalid_child_formulas_are_rejected() {
        for source in [
            "[a]",
            "[a ~ z",
            "[[a ~ z]]",
            "x*[a ~ z]",
            "x:[a ~ z]",
            "x/[a ~ z]",
            "-[a ~ z]",
            "(x + [a ~ z])^2",
        ] {
            assert!(parse(&format!("y ~ {source}")).is_err(), "{source}");
        }
    }
}
