# agents/validator_agent.py
from dotenv import load_dotenv
load_dotenv()
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from state import ResearchState

# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

def validator_agent(state: ResearchState) -> dict:
    """
    The Validator Agent is the independent quality reviewer.
    
    It reads the research findings and decides if they are
    sufficient to generate a useful answer for the user.
    
    Outputs: validation_result = "sufficient" or "insufficient"
    """

    query = state["query"]
    research_findings = state.get("research_findings", "")
    attempts = state.get("research_attempts", 1)

    print(f"[Validator Agent] Reviewing research (attempt #{attempts})...")

    system_prompt = """You are a Research Quality Validator for a business intelligence system.

Your job is to critically evaluate whether research findings are adequate 
to answer the user's original question.

Mark as SUFFICIENT if the findings:
- Directly address the user's query
- Contain specific, factual information about the company
- Include recent or relevant data points

Mark as INSUFFICIENT if the findings:
- Are too vague or generic
- Don't actually address what the user asked
- Lack specific details or data
- Are mostly filler or disclaimers

Respond with ONLY one of these two words:
- sufficient
- insufficient
"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"""
Original Query: {query}

Research Findings:
{research_findings}

Are these findings sufficient to answer the query?
""")
    ])

    validation_result = response.content.strip().lower()

    # Safety check — default to sufficient after max attempts
    # We never want to get stuck in an infinite loop
    if validation_result not in ["sufficient", "insufficient"]:
        validation_result = "sufficient"

    # Force "sufficient" if we've already tried 3 times
    # Even imperfect research is better than no answer
    if attempts >= 3:
        print(f"[Validator Agent] Max attempts reached — forcing sufficient")
        validation_result = "sufficient"

    print(f"[Validator Agent] Result: {validation_result}")

    return {"validation_result": validation_result}