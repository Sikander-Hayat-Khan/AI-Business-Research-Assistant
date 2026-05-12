# agents/synthesis_agent.py
from dotenv import load_dotenv
load_dotenv()
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from state import ResearchState

# Higher temperature = more natural, fluent writing style
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

def synthesis_agent(state: ResearchState) -> dict:
    """
    The Synthesis Agent is the final step — the writer.
    
    It takes raw research findings and produces a clean,
    well-structured, human-readable response.
    
    It is also context-aware — it uses conversation history
    to handle follow-up questions naturally.
    
    Outputs: a new AIMessage added to the messages list
    """

    query = state["query"]
    research_findings = state.get("research_findings", "")
    messages = state.get("messages", [])

    print(f"[Synthesis Agent] Generating final response...")

    system_prompt = """You are an expert Business Intelligence Analyst and writer.

Your job is to synthesize research findings into clear, insightful responses.

Guidelines:
- Structure your response with clear sections
- Lead with the most important information
- Use bullet points for lists of facts
- Be specific — include names, numbers, dates when available
- Keep a professional but accessible tone
- If this is a follow-up question, acknowledge the context naturally
  (e.g., "Building on what we discussed about Tesla...")

Always end with a brief "Key Takeaway" summary in 1-2 sentences.
"""

    # Build full context for the LLM
    # This is the heart of multi-turn conversation support
    conversation = [SystemMessage(content=system_prompt)]

    # Inject previous messages so the agent knows what was discussed before
    # This is what allows "Tell me more about their CEO" to work correctly
    if messages:
        conversation.extend(messages[-6:])  # Last 6 for richer context

    # Final instruction — synthesize everything
    conversation.append(HumanMessage(content=f"""
User's Question: {query}

Research Findings:
{research_findings}

Please write a comprehensive, well-structured response to the user's question.
"""))

    response = llm.invoke(conversation)

    final_answer = response.content

    print(f"[Synthesis Agent] Response generated successfully.")

    # We return an AIMessage — this gets APPENDED to messages (due to add_messages)
    # This preserves the full conversation history for future turns
    return {
        "messages": [AIMessage(content=final_answer)]
    }