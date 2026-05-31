"""Tests for golem.tools.calculator.CalculatorTool."""

import math

import pytest

from golem.status import CollectingStatusEmitter
from golem.tools.calculator import CalculatorArgs, CalculatorTool


@pytest.fixture
def tool() -> CalculatorTool:
    return CalculatorTool()


@pytest.fixture
def emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


async def calc(tool: CalculatorTool, expression: str) -> str:
    """Helper: evaluate and return data string. Asserts success."""
    emitter = CollectingStatusEmitter()
    result = await tool.execute(CalculatorArgs(expression=expression), emitter)
    assert result.success, f"Expected success for {expression!r}, got error: {result.error}"
    return result.data


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def test_metadata_name(tool: CalculatorTool) -> None:
    assert tool.metadata.name == "calculator"


def test_metadata_has_utility_tag(tool: CalculatorTool) -> None:
    assert "utility" in tool.metadata.tags


# ---------------------------------------------------------------------------
# Basic arithmetic
# ---------------------------------------------------------------------------


async def test_addition(tool: CalculatorTool) -> None:
    assert await calc(tool, "1 + 1") == "2"


async def test_subtraction(tool: CalculatorTool) -> None:
    assert await calc(tool, "10 - 4") == "6"


async def test_multiplication(tool: CalculatorTool) -> None:
    assert await calc(tool, "3 * 7") == "21"


async def test_division(tool: CalculatorTool) -> None:
    assert float(await calc(tool, "10 / 4")) == pytest.approx(2.5)


async def test_integer_division(tool: CalculatorTool) -> None:
    assert await calc(tool, "10 // 3") == "3"


async def test_modulo(tool: CalculatorTool) -> None:
    assert await calc(tool, "10 % 3") == "1"


async def test_exponentiation(tool: CalculatorTool) -> None:
    assert await calc(tool, "2 ** 10") == "1024"


async def test_parentheses(tool: CalculatorTool) -> None:
    assert await calc(tool, "(2 + 3) * 4") == "20"


# ---------------------------------------------------------------------------
# Math functions and constants
# ---------------------------------------------------------------------------


async def test_sqrt(tool: CalculatorTool) -> None:
    assert float(await calc(tool, "sqrt(4)")) == pytest.approx(2.0)


async def test_pi_constant(tool: CalculatorTool) -> None:
    assert float(await calc(tool, "pi")) == pytest.approx(math.pi)


async def test_e_constant(tool: CalculatorTool) -> None:
    assert float(await calc(tool, "e")) == pytest.approx(math.e)


async def test_sin(tool: CalculatorTool) -> None:
    assert float(await calc(tool, "sin(0)")) == pytest.approx(0.0)


async def test_cos(tool: CalculatorTool) -> None:
    assert float(await calc(tool, "cos(0)")) == pytest.approx(1.0)


async def test_log(tool: CalculatorTool) -> None:
    assert float(await calc(tool, "log(1)")) == pytest.approx(0.0)


async def test_abs(tool: CalculatorTool) -> None:
    assert await calc(tool, "abs(-5)") == "5"


async def test_round(tool: CalculatorTool) -> None:
    assert await calc(tool, "round(3.7)") == "4"


async def test_combined_expression(tool: CalculatorTool) -> None:
    result = float(await calc(tool, "sqrt(2) * pi"))
    assert result == pytest.approx(math.sqrt(2) * math.pi)


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


async def test_division_by_zero(
    tool: CalculatorTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(CalculatorArgs(expression="1 / 0"), emitter)
    assert result.success is False
    assert result.error is not None
    assert "zero" in result.error.lower()


async def test_invalid_expression(
    tool: CalculatorTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(CalculatorArgs(expression="not an expression @@@@"), emitter)
    assert result.success is False
    assert result.error is not None


async def test_empty_expression(
    tool: CalculatorTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(CalculatorArgs(expression=""), emitter)
    assert result.success is False


async def test_malicious_import_rejected(
    tool: CalculatorTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(
        CalculatorArgs(expression="__import__('os').system('id')"), emitter
    )
    assert result.success is False


async def test_builtin_access_rejected(
    tool: CalculatorTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(
        CalculatorArgs(expression="__builtins__['open']('/etc/passwd')"), emitter
    )
    assert result.success is False


async def test_undefined_name_rejected(
    tool: CalculatorTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.execute(CalculatorArgs(expression="undefined_var + 1"), emitter)
    assert result.success is False


# ---------------------------------------------------------------------------
# via run() -- integration with BaseTool.run()
# ---------------------------------------------------------------------------


async def test_run_with_valid_expression(
    tool: CalculatorTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.run({"expression": "2 + 2"}, emitter)
    assert result.success is True
    assert result.data == "4"


async def test_run_missing_expression_fails_validation(
    tool: CalculatorTool, emitter: CollectingStatusEmitter
) -> None:
    result = await tool.run({}, emitter)
    assert result.success is False
    assert result.error is not None
