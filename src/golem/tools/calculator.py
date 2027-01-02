"""Built-in tool: safe arithmetic evaluator."""

import math
from typing import Any

from pydantic import BaseModel
from simpleeval import EvalWithCompoundTypes, InvalidExpression  # type: ignore[import-untyped]

from golem.status import StatusEmitter
from golem.tools.base import BaseTool, ToolMetadata, ToolResult

# simpleeval separates callable functions from constant names.
# Only these identifiers, plus the list/tuple/dict/set constructors that
# EvalWithCompoundTypes adds, are available inside evaluated expressions.
_SAFE_FUNCTIONS: dict[str, Any] = {  # noqa: ANN401 -- simpleeval API requires open dict
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "abs": abs,
    "round": round,
}

_SAFE_NAMES: dict[str, Any] = {  # noqa: ANN401
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}


class CalculatorArgs(BaseModel):
    """Arguments for the calculator tool.

    Args:
        expression: Mathematical expression to evaluate, e.g. ``"sqrt(2) * pi"``.
    """

    expression: str


class CalculatorTool(BaseTool[CalculatorArgs]):
    """Safely evaluate a mathematical expression.

    Uses ``simpleeval`` (``EvalWithCompoundTypes``), which allows only
    whitelisted operators, functions, and names: no imports, and no access to
    underscore-prefixed attributes or a few blocked methods such as ``format``.
    Supports: +, -, *, /, //, %, **, (), the functions in
    :data:`_SAFE_FUNCTIONS` (to which ``EvalWithCompoundTypes`` adds the
    ``list``, ``tuple``, ``dict`` and ``set`` constructors, along with compound
    literals), and the constants in :data:`_SAFE_NAMES`.
    """

    @property
    def metadata(self) -> ToolMetadata:
        """Return tool metadata.

        Returns:
            ToolMetadata for the calculator tool.
        """
        return ToolMetadata(
            name="calculator",
            description=(
                "Evaluate a mathematical expression. Supports basic arithmetic "
                "(+, -, *, /, **, %), parentheses, and math functions: "
                "sqrt, sin, cos, tan, log, log10, log2, exp, abs, round. "
                "Constants: pi, e, tau."
            ),
            args_schema=CalculatorArgs,
            tags=frozenset({"utility", "research"}),
        )

    async def execute(self, args: CalculatorArgs, emitter: StatusEmitter) -> ToolResult:
        """Evaluate the expression and return the result as a string.

        Args:
            args: Validated arguments containing the expression.
            emitter: Status emitter (unused by this tool).

        Returns:
            ToolResult with the string result, or a failure result for
            division by zero, overflow, or invalid expressions.
        """
        evaluator = EvalWithCompoundTypes(names=_SAFE_NAMES, functions=_SAFE_FUNCTIONS)
        try:
            result = evaluator.eval(args.expression)
        except ZeroDivisionError:
            return ToolResult(success=False, data="", error="Division by zero.")
        except OverflowError:
            return ToolResult(success=False, data="", error="Numerical result out of range.")
        except (InvalidExpression, SyntaxError, ValueError, TypeError) as exc:
            return ToolResult(success=False, data="", error=f"Invalid expression: {exc}")
        return ToolResult(success=True, data=str(result))
