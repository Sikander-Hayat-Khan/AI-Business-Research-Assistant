# agents/research_agent.py
from dotenv import load_dotenv
load_dotenv()
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from state import ResearchState
import json

# Initialize LLM — slightly higher temperature for richer research summaries
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Initialize Tavily search tool
# max_results=5 means it fetches top 5 search results per query
tavily_tool = TavilySearchResults(max_results=5)

# Bind the tool to the LLM
# This means the LLM can now "call" the search tool when needed
llm_with_tools = llm.bind_tools([tavily_tool])

def research_agent(state: ResearchState) -> dict:
    """
    The Research Agent fetches real-world data about the company.
    
    It uses Tavily search to find news, financials, and recent developments.
    It then scores its own confidence in the research quality (0-10).
    
    Outputs: research_findings (str), confidence_score (int)
    """

    query = state["query"]

    # Pull conversation history — this lets the agent understand follow-up
    # questions like "tell me more about their CEO" in context
    messages = state.get("messages", [])

    # Track how many times this agent has been called
    # If Validator sends us back, we try a different/broader search
    attempts = state.get("research_attempts", 0) + 1

    print(f"[Research Agent] Attempt #{attempts} for query: '{query}'")

    system_prompt = """You are an expert Business Research Agent.

Your job is to search for and compile comprehensive information about companies.

When researching, look for:
- Company overview and business model
- Recent news and developments (last 6 months)
- Financial performance and key metrics
- Leadership and key personnel
- Competitive position and market

After gathering information, you MUST end your response in this exact format:
---
CONFIDENCE_SCORE: [number between 0-10]
REASONING: [one sentence explaining your score]
---

Give a high score (7-10) if you found specific, recent, detailed information.
Give a low score (0-5) if results were vague, outdated, or incomplete.
"""

    # Build the message history for context-aware conversations
    # We start with a system message, then add history, then add the new query
    conversation = [SystemMessage(content=system_prompt)]

    # Add previous conversation for follow-up question support
    # This is what enables multi-turn conversation awareness
    if messages:
        conversation.extend(messages[-4:])  # Last 4 messages for context

    conversation.append(
        HumanMessage(content=f"Research this query: {query}")
    )

    # Step 1: Ask the LLM if it wants to use the search tool
    response = llm_with_tools.invoke(conversation)

    research_text = ""

    # Step 2: Check if the LLM decided to call the search tool
    # tool_calls is a list of tool invocations the LLM wants to make
    if response.tool_calls:
        for tool_call in response.tool_calls:
            print(f"[Research Agent] Searching: {tool_call['args']}")

            # Execute the actual Tavily search
            search_results = tavily_tool.invoke(tool_call["args"])

            # Convert results to a readable string
            results_text = json.dumps(search_results, indent=2)

            # Step 3: Send the search results back to the LLM
            # The LLM now synthesizes the raw results into a proper summary
            final_response = llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Query: {query}"),
                response,  # The LLM's decision to use the tool
                ToolMessage(  # The actual search results
                    content=results_text,
                    tool_call_id=tool_call["id"]
                )
            ])
            research_text = final_response.content
    else:
        # LLM chose to answer from its own knowledge (no search needed)
        research_text = response.content

    # Step 4: Parse the confidence score from the response
    # We scan the text for our special format: CONFIDENCE_SCORE: X
    confidence_score = 5  # default if parsing fails

    lines = research_text.split('\n')
    for line in lines:
        if "CONFIDENCE_SCORE:" in line:
            try:
                # Extract just the number after the colon
                score_str = line.split(":")[1].strip()
                confidence_score = int(score_str.split()[0])
                # Clamp between 0 and 10 for safety
                confidence_score = max(0, min(10, confidence_score))
            except (ValueError, IndexError):
                confidence_score = 5  # safe fallback

    print(f"[Research Agent] Confidence Score: {confidence_score}/10")

    return {
        "research_findings": research_text,
        "confidence_score": confidence_score,
        "research_attempts": attempts
    }