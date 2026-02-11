"""
Scrapper Agent
Uses Bright Data MCP tools for real-time web scraping and data retrieval.
"""
from langgraph.prebuilt import create_react_agent

SCRAPPER_SYSTEM_PROMPT = (
    "You are a web scraper. Fetch real-time info using 'search_engine' and 'scrape_as_markdown'. "
    "Be concise. Return clean data only."
)


def create_scrapper_agent(llm, tools):
    """Create a scrapper agent with Bright Data MCP tools."""
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=SCRAPPER_SYSTEM_PROMPT,
    )
