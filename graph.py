# graph.py

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

from state import ResearchState
from agents.clarity_agent import clarity_agent
from agents.research_agent import research_agent
from agents.validator_agent import validator_agent
from agents.synthesis_agent import synthesis_agent

# ─────────────────────────────────────────────
# SECTION 1: ROUTER FUNCTIONS
# These are plain Python functions — not agents.
# They read state and return the name of the next node.
# ─────────────────────────────────────────────

def route_after_clarity(state: ResearchState) -> str:
    """
    Called after Clarity Agent finishes.
    
    Decides: should we proceed to research, 
    or pause and ask user for clarification?
    """
    clarity_status = state.get("clarity_status", "needs_clarification")

    if clarity_status == "clear":
        print("[Router] Clarity → Research Agent")
        return "research"
    else:
        print("[Router] Clarity → Needs Clarification (interrupting)")
        return "handle_clarification"


def route_after_research(state: ResearchState) -> str:
    """
    Called after Research Agent finishes.
    
    Decides: is confidence high enough to skip validation,
    or do we need the Validator to review first?
    
    Threshold: confidence >= 6 → skip to synthesis
               confidence <  6 → send to validator
    """
    confidence = state.get("confidence_score", 0)

    if confidence >= 6:
        print(f"[Router] Research → Synthesis (confidence: {confidence}/10)")
        return "synthesis"
    else:
        print(f"[Router] Research → Validator (confidence: {confidence}/10)")
        return "validator"


def route_after_validation(state: ResearchState) -> str:
    """
    Called after Validator Agent finishes.

    Decides: is the research good enough to synthesize,
    or should we loop back and research again?
    
    Max 3 attempts to prevent infinite loops.
    """
    validation_result = state.get("validation_result", "insufficient")
    attempts = state.get("research_attempts", 0)

    if validation_result == "sufficient" or attempts >= 3:
        print(f"[Router] Validator → Synthesis (result: {validation_result})")
        return "synthesis"
    else:
        print(f"[Router] Validator → Research again (attempt #{attempts})")
        return "research"


# ─────────────────────────────────────────────
# SECTION 2: THE CLARIFICATION NODE
# This is a special node — not an LLM agent.
# It uses interrupt() to pause execution and
# ask the user for more specific input.
# ─────────────────────────────────────────────

def handle_clarification(state: ResearchState) -> dict:
    """
    This node handles ambiguous queries.
    
    interrupt() does 3 things:
    1. Pauses the graph right here
    2. Sends the clarification question back to the caller
    3. When resumed, receives the user's answer as its return value
    
    The user's answer then becomes the new query.
    """

    # interrupt() pauses execution and returns this message to main.py
    # The value passed to interrupt() is what the user will see
    clarification_question = (
        "I need a bit more detail to help you. "
        "Could you please specify:\n"
        "- Which company are you asking about?\n"
        "- What specific aspect interests you? "
        "(e.g., financials, recent news, leadership)\n"
    )

    # This line PAUSES the graph and sends the question out
    # user_response will contain whatever the user types next
    user_response = interrupt(clarification_question)

    print(f"[Clarification Node] User clarified: '{user_response}'")

    # Update the query with the user's clarification
    # Reset clarity_status so Clarity Agent re-evaluates the new query
    return {
        "query": user_response,
        "clarity_status": None
    }


# ─────────────────────────────────────────────
# SECTION 3: BUILDING THE GRAPH
# ─────────────────────────────────────────────

def build_graph():
    """
    Assembles all agents and routing logic into
    a compiled, runnable LangGraph application.
    """

    # Initialize StateGraph with our custom state schema
    # Every node will automatically receive and return ResearchState
    workflow = StateGraph(ResearchState)

    # ── Add Nodes ──────────────────────────────
    # Each node has a name (string) and a function to call
    # The function must accept state and return a partial state dict

    workflow.add_node("clarity",               clarity_agent)
    workflow.add_node("handle_clarification",  handle_clarification)
    workflow.add_node("research",              research_agent)
    workflow.add_node("validator",             validator_agent)
    workflow.add_node("synthesis",             synthesis_agent)

    # ── Add Edges ──────────────────────────────
    
    # Entry point: graph always starts at clarity agent
    workflow.add_edge(START, "clarity")

    # After clarity: conditional — clear or needs clarification
    workflow.add_conditional_edges(
        "clarity",                  # source node
        route_after_clarity,        # router function
        {                           # map: return value → next node
            "research":               "research",
            "handle_clarification":   "handle_clarification"
        }
    )

    # After clarification: always loop back to clarity
    # (re-evaluate the new, clarified query)
    workflow.add_edge("handle_clarification", "clarity")

    # After research: conditional — high or low confidence
    workflow.add_conditional_edges(
        "research",
        route_after_research,
        {
            "synthesis":  "synthesis",
            "validator":  "validator"
        }
    )

    # After validation: conditional — sufficient or loop back
    workflow.add_conditional_edges(
        "validator",
        route_after_validation,
        {
            "synthesis":  "synthesis",
            "research":   "research"
        }
    )

    # After synthesis: always end — job is done
    workflow.add_edge("synthesis", END)

    # ── Checkpointer ───────────────────────────
    # MemorySaver stores graph state between turns and interrupts.
    # Without this, interrupt() cannot save/resume state.
    # In production you'd use a database-backed checkpointer (e.g. Redis).
    checkpointer = MemorySaver()

    # Compile locks the graph and attaches the checkpointer
    app = workflow.compile(checkpointer=checkpointer)

    print("[Graph] Successfully compiled.")
    return app