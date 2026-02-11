"""
Supervisor Agent
LangGraph-based orchestrator that routes queries to the appropriate agents
(scrapper, math, or both) based on the query analysis.
"""
import time
from typing import TypedDict, Literal, Annotated
from operator import add

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field


# ── Routing Plan Schema ──────────────────────────────────────

class RoutingPlan(BaseModel):
    """Structured plan produced by the supervisor to decide agent routing."""
    agents: list[str] = Field(
        description="List of agents to invoke. Valid values: 'scrapper', 'math'"
    )
    reasoning: str = Field(
        description="Brief explanation of why these agents were chosen"
    )
    scrapper_task: str = Field(
        default="",
        description="The specific task description for the scrapper agent (if applicable)"
    )
    math_task: str = Field(
        default="",
        description="The specific task description for the math agent (if applicable)"
    )


# ── Workflow State ───────────────────────────────────────────

class WorkflowState(TypedDict):
    query: str
    plan: dict
    scrapper_result: str
    math_result: str
    final_answer: str
    logs: Annotated[list, add]          # auto-appends via LangGraph reducer


# ── Supervisor Prompt ────────────────────────────────────────

SUPERVISOR_PROMPT = """Route query to:
1. scrapper (web data/prices/info)
2. math (calculations/averages)

Rules:
- Web data needed? -> scrapper
- Calculation needed? -> math
- Both? -> ["scrapper", "math"]
"""


# ── Build Supervisor Graph ───────────────────────────────────

def build_supervisor_graph(llm, scrapper_agent, math_agent):
    """
    Construct the LangGraph workflow:

    START → plan → [scrapper_node] → [math_node] → synthesize → END

    Conditional routing:
      • Only scrapper  →  plan → scrapper → synthesize
      • Only math      →  plan → math → synthesize
      • Both           →  plan → scrapper → math → synthesize
    """

    # ── Node: Supervisor Planning ────────────────────────────
    async def plan_node(state: WorkflowState, config: RunnableConfig):
        start = time.time()

        plan_llm = llm.with_structured_output(RoutingPlan)

        try:
            plan: RoutingPlan = await plan_llm.ainvoke(
                [
                    SystemMessage(content=SUPERVISOR_PROMPT),
                    HumanMessage(content=state["query"]),
                ],
                config=config,
            )
        except Exception:
            # Fallback — route to both agents if structured output fails
            plan = RoutingPlan(
                agents=["scrapper", "math"],
                reasoning="Fallback: structured output failed; routing to both agents.",
                scrapper_task=state["query"],
                math_task=state["query"],
            )

        elapsed = time.time() - start

        return {
            "plan": plan.model_dump(),
            "logs": [
                {
                    "step": "[SUPERVISOR] Planning",
                    "detail": f"Agents selected: {plan.agents}",
                    "reasoning": plan.reasoning,
                    "time": f"{elapsed:.2f}s",
                }
            ],
        }

    # ── Node: Scrapper Agent ────────────────────────────────
    async def scrapper_node(state: WorkflowState, config: RunnableConfig):
        start = time.time()
        task = state["plan"].get("scrapper_task") or state["query"]

        # Extract tool tracker from config callbacks
        tool_tracker = None
        try:
            cbs = config.get("callbacks", None)
            if cbs is not None:
                handlers = getattr(cbs, "handlers", cbs) if not isinstance(cbs, list) else cbs
                if isinstance(handlers, list):
                    for cb in handlers:
                        if cb.__class__.__name__ == "ToolCallTracker":
                            tool_tracker = cb
                            break
        except Exception:
            pass

        # Clear previous tool calls
        if tool_tracker:
            tool_tracker.clear()

        try:
            result = await scrapper_agent.ainvoke(
                {"messages": [HumanMessage(content=task)]},
                config=config,
            )
            output = result["messages"][-1].content
        except Exception as e:
            output = f"Scrapper error: {e}"

        elapsed = time.time() - start

        # Get tool calls
        tools_used = []
        if tool_tracker:
            tools_used = [tc["tool_name"] for tc in tool_tracker.get_calls()]

        log_entry = {
            "step": "[SCRAPPER] Agent",
            "task": task,
            "result_preview": output[:300] + ("..." if len(output) > 300 else ""),
            "time": f"{elapsed:.2f}s",
        }
        if tools_used:
            log_entry["tools_called"] = tools_used

        return {
            "scrapper_result": output,
            "logs": [log_entry],
        }

    # ── Node: Math Agent ────────────────────────────────────
    async def math_node(state: WorkflowState, config: RunnableConfig):
        start = time.time()
        task = state["plan"].get("math_task") or state["query"]
        context = state.get("scrapper_result", "")

        # Extract tool tracker from config callbacks
        tool_tracker = None
        try:
            cbs = config.get("callbacks", None)
            if cbs is not None:
                handlers = getattr(cbs, "handlers", cbs) if not isinstance(cbs, list) else cbs
                if isinstance(handlers, list):
                    for cb in handlers:
                        if cb.__class__.__name__ == "ToolCallTracker":
                            tool_tracker = cb
                            break
        except Exception:
            pass

        # Clear previous tool calls
        if tool_tracker:
            tool_tracker.clear()

        # If we have scrapper data, provide it as context for the math agent
        if context:
            full_task = (
                f"Using the following data fetched from the web:\n"
                f"---\n{context}\n---\n\n"
                f"Now perform the following computation:\n{task}"
            )
        else:
            full_task = task

        try:
            result = await math_agent.ainvoke(
                {"messages": [HumanMessage(content=full_task)]},
                config=config,
            )
            output = result["messages"][-1].content
        except Exception as e:
            output = f"Math error: {e}"

        elapsed = time.time() - start

        # Get tool calls
        tools_used = []
        if tool_tracker:
            tools_used = [tc["tool_name"] for tc in tool_tracker.get_calls()]

        log_entry = {
            "step": "[MATH] Agent",
            "task": full_task[:300] + ("..." if len(full_task) > 300 else ""),
            "result_preview": output[:300] + ("..." if len(output) > 300 else ""),
            "time": f"{elapsed:.2f}s",
        }
        if tools_used:
            log_entry["tools_called"] = tools_used

        return {
            "math_result": output,
            "logs": [log_entry],
        }

    # ── Node: Synthesize Final Answer ────────────────────────
    async def synthesize_node(state: WorkflowState, config: RunnableConfig):
        start = time.time()

        context = ""
        if state.get("scrapper_result"): context += f"Web: {state['scrapper_result']}\n"
        if state.get("math_result"): context += f"Math: {state['math_result']}"

        try:
            response = await llm.ainvoke(
                [
                    SystemMessage(content="Synthesize the data into a concise final answer in Markdown."),
                    HumanMessage(content=f"Query: {state['query']}\nData: {context}"),
                ],
                config=config,
            )
            answer = response.content
        except Exception as e:
            answer = context or str(e)

        elapsed = time.time() - start

        return {
            "final_answer": answer,
            "logs": [
                {
                    "step": "[SYNTHESIZER] Final Answer",
                    "time": f"{elapsed:.2f}s",
                }
            ],
        }

    # ── Routing Functions ────────────────────────────────────
    def route_after_plan(state: WorkflowState) -> Literal["scrapper_node", "math_node", "synthesize"]:
        agents = state["plan"].get("agents", [])
        if "scrapper" in agents:
            return "scrapper_node"
        if "math" in agents:
            return "math_node"
        return "synthesize"

    def route_after_scrapper(state: WorkflowState) -> Literal["math_node", "synthesize"]:
        if "math" in state["plan"].get("agents", []):
            return "math_node"
        return "synthesize"

    # ── Assemble Graph ───────────────────────────────────────
    graph = StateGraph(WorkflowState)

    graph.add_node("plan", plan_node)
    graph.add_node("scrapper_node", scrapper_node)
    graph.add_node("math_node", math_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", route_after_plan)
    graph.add_conditional_edges("scrapper_node", route_after_scrapper)
    graph.add_edge("math_node", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
