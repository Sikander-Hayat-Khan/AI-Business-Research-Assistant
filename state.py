# state.py

from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph import add_messages


class ResearchState(TypedDict):
    """
    This is the shared 'notebook' passed between all agents.
    Every agent reads from this and writes back to it.
    Think of it as a form being filled out step by step.
    """

    # add_messages is a special reducer — it APPENDS new messages
    # instead of replacing the whole list. This preserves history.
    messages: Annotated[list, add_messages]

    # The current user query being processed
    query: str

    # Set by Clarity Agent → either "clear" or "needs_clarification"
    clarity_status: Optional[str]

    # Set by Research Agent → the raw research findings as a string
    research_findings: Optional[str]

    # Set by Research Agent → score from 0 to 10 on data quality
    confidence_score: Optional[int]

    # Set by Validator Agent → either "sufficient" or "insufficient"
    validation_result: Optional[str]

    # Tracks how many times Research Agent has run (max 3)
    research_attempts: int