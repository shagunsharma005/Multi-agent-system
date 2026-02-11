"""
Math MCP Server
A local Model Context Protocol server providing mathematical computation tools.
Used by the Math Agent in the multi-agent system.
"""
from mcp.server.fastmcp import FastMCP
import math as math_lib
import statistics as stats_lib

mcp = FastMCP("Math")


# ── Basic Arithmetic ─────────────────────────────────────────

@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers together. Example: add(3, 5) = 8"""
    return a + b


@mcp.tool()
def subtract(a: float, b: float) -> float:
    """Subtract the second number from the first. Example: subtract(10, 3) = 7"""
    return a - b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers. Example: multiply(4, 5) = 20"""
    return a * b


@mcp.tool()
def divide(a: float, b: float) -> float:
    """Divide the first number by the second. Example: divide(10, 2) = 5.0"""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


# ── Advanced Math ────────────────────────────────────────────

@mcp.tool()
def power(base: float, exponent: float) -> float:
    """Raise base to the power of exponent. Example: power(2, 3) = 8.0"""
    return math_lib.pow(base, exponent)


@mcp.tool()
def sqrt(number: float) -> float:
    """Calculate the square root of a number. Example: sqrt(16) = 4.0"""
    if number < 0:
        raise ValueError("Cannot compute square root of a negative number")
    return math_lib.sqrt(number)


@mcp.tool()
def percentage(part: float, whole: float) -> float:
    """Calculate what percentage 'part' is of 'whole'. Example: percentage(25, 200) = 12.5"""
    if whole == 0:
        raise ValueError("Whole cannot be zero")
    return (part / whole) * 100


@mcp.tool()
def round_number(number: float, decimals: int = 2) -> float:
    """Round a number to the specified number of decimal places. Example: round_number(3.14159, 2) = 3.14"""
    return round(number, decimals)


@mcp.tool()
def absolute_value(number: float) -> float:
    """Get the absolute value of a number. Example: absolute_value(-5) = 5.0"""
    return abs(number)


@mcp.tool()
def modulo(a: float, b: float) -> float:
    """Get the remainder of dividing a by b. Example: modulo(10, 3) = 1.0"""
    if b == 0:
        raise ValueError("Cannot compute modulo with zero divisor")
    return a % b


# ── List / Statistical Operations ────────────────────────────

@mcp.tool()
def sum_list(numbers: list[float]) -> float:
    """Calculate the sum of a list of numbers. Example: sum_list([1, 2, 3, 4]) = 10.0"""
    if not numbers:
        raise ValueError("List cannot be empty")
    return sum(numbers)


@mcp.tool()
def average(numbers: list[float]) -> float:
    """Calculate the arithmetic mean (average) of a list of numbers. Example: average([10, 20, 30]) = 20.0"""
    if not numbers:
        raise ValueError("List cannot be empty")
    return stats_lib.mean(numbers)


@mcp.tool()
def median(numbers: list[float]) -> float:
    """Calculate the median of a list of numbers. Example: median([1, 3, 5]) = 3.0"""
    if not numbers:
        raise ValueError("List cannot be empty")
    return stats_lib.median(numbers)


@mcp.tool()
def min_value(numbers: list[float]) -> float:
    """Find the minimum value in a list. Example: min_value([3, 1, 4, 1, 5]) = 1.0"""
    if not numbers:
        raise ValueError("List cannot be empty")
    return min(numbers)


@mcp.tool()
def max_value(numbers: list[float]) -> float:
    """Find the maximum value in a list. Example: max_value([3, 1, 4, 1, 5]) = 5.0"""
    if not numbers:
        raise ValueError("List cannot be empty")
    return max(numbers)


@mcp.tool()
def standard_deviation(numbers: list[float]) -> float:
    """Calculate the sample standard deviation. Example: standard_deviation([2, 4, 4, 4, 5, 5, 7, 9]) ≈ 2.0"""
    if len(numbers) < 2:
        raise ValueError("Need at least 2 numbers for standard deviation")
    return stats_lib.stdev(numbers)


@mcp.tool()
def variance(numbers: list[float]) -> float:
    """Calculate the sample variance. Example: variance([2, 4, 4, 4, 5, 5, 7, 9]) ≈ 4.0"""
    if len(numbers) < 2:
        raise ValueError("Need at least 2 numbers for variance")
    return stats_lib.variance(numbers)


# ── Conversion Helpers ───────────────────────────────────────

@mcp.tool()
def celsius_to_fahrenheit(celsius: float) -> float:
    """Convert Celsius to Fahrenheit. Example: celsius_to_fahrenheit(0) = 32.0"""
    return (celsius * 9 / 5) + 32


@mcp.tool()
def fahrenheit_to_celsius(fahrenheit: float) -> float:
    """Convert Fahrenheit to Celsius. Example: fahrenheit_to_celsius(32) = 0.0"""
    return (fahrenheit - 32) * 5 / 9


if __name__ == "__main__":
    mcp.run(transport="stdio")
