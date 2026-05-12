# agents/clarity_agent.py
from dotenv import load_dotenv
load_dotenv()
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from state import ResearchState

# Initialize the LLM
# temperature=0 means deterministic responses — no creativity needed here,
# we just need a clear yes/no decision. Always use low temp for decision agents.
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

def clarity_agent(state: ResearchState) -> dict:
    """
    The Clarity Agent is the gatekeeper of the pipeline.
    
    It receives the user's query and answers one question:
    Is this query clear and specific enough to research?
    
    It outputs clarity_status = "clear" or "needs_clarification"
    """

    # Pull the current query from state
    query = state["query"]

    # This is the system prompt — it defines the agent's personality and rules.
    # We explicitly tell it to ONLY respond with one of two exact words.
    # This is called "constrained output" — critical for reliable routing.
    system_prompt = """You are a Clarity Evaluation Agent for a business research assistant.

Your ONLY job is to determine if the user's query is specific enough to research.

A query is CLEAR if:
- It contains a specific company name (e.g., "Tesla", "Apple", "OpenAI")
- The intent is understandable

A query NEEDS CLARIFICATION if:
- No specific company is mentioned
- The query is too vague (e.g., "tell me about a tech company")
- It's ambiguous which company is being asked about

Respond with ONLY one of these two words, nothing else:
- clear
- needs_clarification
"""

    # We send two messages to the LLM:
    # 1. SystemMessage → sets the agent's role and rules
    # 2. HumanMessage  → the actual query to evaluate
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Evaluate this query: {query}")
    ])

    # response.content is a string like "clear" or "needs_clarification"
    # We strip whitespace to avoid routing bugs from trailing spaces
    clarity_status = response.content.strip().lower()

    # Safety check — if LLM returns something unexpected, default to asking
    # for clarification. Always fail safely in production systems.
    if clarity_status not in ["clear", "needs_clarification"]:
        clarity_status = "needs_clarification"

    print(f"[Clarity Agent] Query: '{query}' → Status: {clarity_status}")

    # Return ONLY what this agent changed — LangGraph merges this into state
    return {"clarity_status": clarity_status}