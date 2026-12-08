"""Calculator tool — safe math evaluation for the agent.

Handles arithmetic, roots, powers, trig, logarithms, etc.
Uses Python's math module in a sandboxed eval — no arbitrary code execution.
"""

from __future__ import annotations

import ast
import logging
import math
import operator
import re
from typing import Any

from app.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)

# ── Resource limits (prevent CPU/memory exhaustion, e.g. 9**9**9**9) ──
_MAX_EXPR_LENGTH = 300
_MAX_INT_BITS = 10_000        # ~3,000 decimal digits
_MAX_FACTORIAL_ARG = 1_000
_MAX_AST_DEPTH = 50


class _TooLargeError(ValueError):
    """Raised when an expression would exceed the calculator's limits."""

# Safe functions and constants the calculator can use
_SAFE_MATH = {
    # Basic
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "int": int,
    "float": float,
    # Powers & roots
    "sqrt": math.sqrt,
    "cbrt": lambda x: x ** (1 / 3),
    "pow": math.pow,
    # Trig
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "radians": math.radians,
    "degrees": math.degrees,
    # Logarithms
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "ln": math.log,
    # Misc
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": math.factorial,
    "gcd": math.gcd,
    # Constants
    "pi": math.pi,
    "e": math.e,
    "inf": math.inf,
    "tau": math.tau,
}


class CalculatorTool(BaseTool):
    """Evaluate mathematical expressions safely.

    Supports arithmetic, roots, powers, trigonometry, logarithms,
    factorials, and common constants (pi, e).
    """

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Evaluate a mathematical expression. Supports: "
            "arithmetic (+, -, *, /, //, %, **), "
            "sqrt(), cbrt(), pow(), abs(), round(), "
            "sin(), cos(), tan(), log(), log2(), log10(), "
            "ceil(), floor(), factorial(), gcd(), "
            "constants: pi, e, tau. "
            "Example inputs: '2 + 2', 'sqrt(44567)', '2**10', "
            "'sin(radians(45))', 'factorial(10)', 'log2(1024)'."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "expression": {
                "type": "string",
                "description": (
                    "The math expression to evaluate. "
                    "Use Python syntax: ** for power, sqrt() for square root, "
                    "factorial() for factorial, etc."
                ),
            }
        }

    def run(self, **kwargs: Any) -> str:
        expression = kwargs.get("expression", "").strip()
        if not expression:
            return "Error: No expression provided."

        logger.info("[CALCULATOR] Evaluating: %s", expression)

        try:
            # Normalize common patterns
            expr = self._normalize(expression)

            # Safety check — reject anything that's not math
            self._validate(expr)

            # Evaluate by walking the AST (no eval) with size limits
            result = _safe_eval(expr)

            # Format the result nicely
            if isinstance(result, float):
                # Avoid ugly floating point like 4.000000000000001
                if result == int(result) and abs(result) < 1e15:
                    formatted = str(int(result))
                else:
                    formatted = f"{result:.10g}"
            else:
                formatted = str(result)

            logger.info("[CALCULATOR] Result: %s = %s", expression, formatted)
            return f"{expression} = {formatted}"

        except ZeroDivisionError:
            return f"Error: Division by zero in '{expression}'."
        except _TooLargeError as exc:
            return f"Error: {exc}"
        except OverflowError:
            return f"Error: Result of '{expression}' is too large."
        except ValueError as exc:
            return f"Error: Math domain error — {exc}"
        except (SyntaxError, TypeError, NameError) as exc:
            return f"Error: Invalid expression '{expression}' — {exc}"
        except Exception as exc:
            logger.warning("[CALCULATOR] Unexpected error: %s", exc)
            return f"Error: Could not evaluate '{expression}' — {exc}"

    # ── Helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _normalize(expr: str) -> str:
        """Convert natural-language math patterns to Python syntax."""
        # "square root of X" → "sqrt(X)"
        expr = re.sub(r"square\s*root\s*(?:of\s*)?", "sqrt", expr, flags=re.I)
        # "X squared" → "X**2"
        expr = re.sub(r"(\d+)\s*squared", r"\1**2", expr, flags=re.I)
        # "X cubed" → "X**3"
        expr = re.sub(r"(\d+)\s*cubed", r"\1**3", expr, flags=re.I)
        # "X to the power of Y" → "X**Y"
        expr = re.sub(
            r"(\d+)\s*to\s*the\s*power\s*(?:of\s*)?(\d+)",
            r"\1**\2", expr, flags=re.I,
        )
        # "X!" → "factorial(X)"
        expr = re.sub(r"(\d+)!", r"factorial(\1)", expr)
        # "^" → "**" (caret to Python power)
        expr = expr.replace("^", "**")
        # "×" → "*", "÷" → "/"
        expr = expr.replace("×", "*").replace("÷", "/")
        return expr

    @staticmethod
    def _validate(expr: str) -> None:
        """Reject expressions that could be malicious code."""
        # Only allow: digits, operators, parens, dots, commas, spaces, function names
        allowed = re.compile(
            r'^[0-9a-zA-Z_\s\+\-\*/\.\,\(\)\%]+$'
        )
        if not allowed.match(expr):
            raise ValueError(f"Expression contains disallowed characters: {expr}")

        # Block dangerous patterns
        blocked = ["import", "exec", "eval", "open", "os.", "sys.", "__",
                    "lambda", "class", "def", "print", "input"]
        expr_lower = expr.lower()
        for word in blocked:
            if word in expr_lower:
                raise ValueError(f"Expression contains blocked keyword: {word}")


# ── AST-based evaluator ──────────────────────────────────────────────────

_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _check_size(value: Any) -> Any:
    """Reject integers that are too large to handle cheaply."""
    if isinstance(value, int) and value.bit_length() > _MAX_INT_BITS:
        raise _TooLargeError("Result is too large to compute.")
    return value


def _safe_pow(base: Any, exp: Any) -> Any:
    """Exponentiation with an up-front size estimate for integer results."""
    if isinstance(base, int) and isinstance(exp, int) and exp > 0 and abs(base) > 1:
        if exp * math.log2(abs(base)) > _MAX_INT_BITS:
            raise _TooLargeError("Exponent is too large to compute.")
    return operator.pow(base, exp)


def _safe_eval(expr: str) -> Any:
    """Evaluate a math expression by walking its AST.

    Only numeric literals, the names in ``_SAFE_MATH``, arithmetic
    operators and calls to whitelisted functions are allowed.
    """
    if len(expr) > _MAX_EXPR_LENGTH:
        raise _TooLargeError(
            f"Expression is too long (max {_MAX_EXPR_LENGTH} characters)."
        )
    tree = ast.parse(expr, mode="eval")
    return _eval_node(tree.body, 0)


def _eval_node(node: ast.AST, depth: int) -> Any:
    if depth > _MAX_AST_DEPTH:
        raise _TooLargeError("Expression is nested too deeply.")
    depth += 1

    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"unsupported literal {value!r}")
        return _check_size(value)

    if isinstance(node, ast.Name):
        if node.id not in _SAFE_MATH or callable(_SAFE_MATH[node.id]):
            raise NameError(f"name '{node.id}' is not defined")
        return _SAFE_MATH[node.id]

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise TypeError(f"unsupported operator {type(node.op).__name__}")
        left = _eval_node(node.left, depth)
        right = _eval_node(node.right, depth)
        if op is operator.pow:
            return _check_size(_safe_pow(left, right))
        return _check_size(op(left, right))

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise TypeError(f"unsupported operator {type(node.op).__name__}")
        return op(_eval_node(node.operand, depth))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise TypeError("unsupported function call")
        func = _SAFE_MATH.get(node.func.id)
        if func is None or not callable(func):
            raise NameError(f"name '{node.func.id}' is not defined")
        args = [_eval_node(arg, depth) for arg in node.args]
        if func is math.factorial and args and isinstance(args[0], (int, float)):
            if args[0] > _MAX_FACTORIAL_ARG:
                raise _TooLargeError(
                    f"factorial() argument must be at most {_MAX_FACTORIAL_ARG}."
                )
        if func is math.pow and len(args) == 2:
            return _check_size(_safe_pow(float(args[0]), float(args[1])))
        return _check_size(func(*args))

    raise TypeError(f"unsupported expression element {type(node).__name__}")
