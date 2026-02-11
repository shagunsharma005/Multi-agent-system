"""
Math Agent
Uses a local Math MCP server for precise mathematical computations.
"""
from langgraph.prebuilt import create_react_agent

MATH_SYSTEM_PROMPT = (
    "You are a math agent. Use tools for calculations. "
    "Show steps and final result. Round to 2 decimals."
)


def create_math_agent(llm, tools):
    """Create a math agent with local Math MCP tools."""
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=MATH_SYSTEM_PROMPT,
    )
