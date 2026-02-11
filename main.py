"""
Multi-Agent System — Main Server
FastAPI application that orchestrates the multi-agent system via LangGraph,
connects to MCP servers (Bright Data + local Math), and serves the UI.

Run:  python main.py          → starts on http://localhost:3000
"""

import os
import sys
import time
import platform
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from config.settings import (
    GROQ_API_KEY,
    GROQ_MODEL,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    BRIGHT_DATA_API_TOKEN,
    SERVER_PORT,
)
from agents.scrapper_agent import create_scrapper_agent
from agents.math_agent import create_math_agent
from agents.supervisor import build_supervisor_graph

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Globals (populated during lifespan) ──────────────────────
workflow_graph = None
math_tools_info: list[str] = []
scrapper_tools_info: list[str] = []


# ── Token-usage callback handler ─────────────────────────────

class TokenTracker(BaseCallbackHandler):
    """Accumulates token counts across every LLM call in a single request."""

    def __init__(self):
        super().__init__()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.llm_calls = 0

    def on_llm_end(self, response: LLMResult, **kwargs):
        self.llm_calls += 1
        if response.llm_output and "token_usage" in response.llm_output:
            usage = response.llm_output["token_usage"]
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)
            self.total_tokens += usage.get("total_tokens", 0)

    def summary(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
        }


# ── FastAPI lifespan: start / stop MCP servers ───────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global workflow_graph, math_tools_info, scrapper_tools_info

    npx_cmd = "npx.cmd" if platform.system() == "Windows" else "npx"
    python_cmd = sys.executable
    math_server_path = os.path.join(BASE_DIR, "mcp_servers", "math_server.py")

    mcp_config = {
        "math": {
            "command": python_cmd,
            "args": [math_server_path],
            "transport": "stdio",
        },
        "scrapper": {
            "command": npx_cmd,
            "args": ["-y", "@brightdata/mcp"],
            "env": {
                "API_TOKEN": BRIGHT_DATA_API_TOKEN,
            },
            "transport": "stdio",
        },
    }

    client = MultiServerMCPClient(mcp_config)
    exit_stack = AsyncExitStack()

    try:
        print("=" * 60)
        print("  Multi-Agent System — Starting MCP Servers")
        print("=" * 60)

        # ── Start Math MCP (local Python) ────────────────────
        print("\n⏳ Starting Math MCP server...")
        math_session = await exit_stack.enter_async_context(client.session("math"))
        math_tools = await load_mcp_tools(math_session)
        math_tools_info = [t.name for t in math_tools]
        print(f"✅ Math MCP ready — {len(math_tools)} tools: {math_tools_info}")

        # ── Start Scrapper MCP (Bright Data via npx) ─────────
        print("\n⏳ Starting Bright Data MCP server (first run may download the package)...")
        scrapper_session = await exit_stack.enter_async_context(client.session("scrapper"))
        scrapper_tools = await load_mcp_tools(scrapper_session)
        scrapper_tools_info = [t.name for t in scrapper_tools]
        print(f"✅ Scrapper MCP ready — {len(scrapper_tools)} tools: {scrapper_tools_info}")

        # ── Build LLM + Agents + Workflow ─────────────────────
        llm = ChatGroq(
            model=GROQ_MODEL,
            api_key=GROQ_API_KEY,

            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=0,
        )

        scrapper_agent = create_scrapper_agent(llm, scrapper_tools)
        math_agent = create_math_agent(llm, math_tools)
        workflow_graph = build_supervisor_graph(llm, scrapper_agent, math_agent)

        print("\n" + "=" * 60)
        print(f"  🚀  System ready → http://localhost:{SERVER_PORT}")
        print("=" * 60 + "\n")

        yield

    except Exception as e:
        print(f"\n❌ Failed to start MCP servers: {e}")
        raise
    finally:
        await exit_stack.aclose()
        print("\n🛑 MCP servers stopped.")


# ── FastAPI App ──────────────────────────────────────────────

app = FastAPI(title="Multi-Agent System", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


class QueryRequest(BaseModel):
    query: str


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the UI."""
    html_path = os.path.join(BASE_DIR, "static", "index.html")
    with open(html_path, encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "math_tools": math_tools_info,
        "scrapper_tools": scrapper_tools_info,
    }


@app.post("/query")
async def handle_query(request: QueryRequest):
    """
    Main query endpoint.
    Runs the supervisor workflow and returns the answer + full logs & token usage.
    """
    if workflow_graph is None:
        return JSONResponse(
            {"success": False, "error": "System not initialised yet. Please wait for MCP servers to start."},
            status_code=503,
        )

    start_time = time.time()
    tracker = TokenTracker()

    print(f"\n{'─'*50}")
    print(f"📩 Query: {request.query}")
    print(f"{'─'*50}")

    try:
        result = await workflow_graph.ainvoke(
            {
                "query": request.query,
                "plan": {},
                "scrapper_result": "",
                "math_result": "",
                "final_answer": "",
                "logs": [],
            },
            config={"callbacks": [tracker]},
        )

        elapsed = time.time() - start_time
        agents_used = result["plan"].get("agents", [])
        token_info = tracker.summary()

        # Console log
        print(f"✅ Answered in {elapsed:.2f}s | Agents: {agents_used} | Tokens: {token_info['total_tokens']}")

        return JSONResponse({
            "success": True,
            "query": request.query,
            "answer": result["final_answer"],
            "agents_used": agents_used,
            "reasoning": result["plan"].get("reasoning", ""),
            "logs": result.get("logs", []),
            "total_time": f"{elapsed:.2f}s",
            "token_usage": token_info,
        })

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ Error after {elapsed:.2f}s: {e}")
        return JSONResponse(
            {
                "success": False,
                "error": str(e),
                "total_time": f"{elapsed:.2f}s",
                "token_usage": tracker.summary(),
            },
            status_code=500,
        )


# ── Entrypoint ───────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=SERVER_PORT,
        reload=False,
        log_level="info",
    )
