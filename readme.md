# Synapse AI — Business Research Assistant
### Multi-Agent Research System built with LangGraph

---

## Overview
A multi-agent AI pipeline that researches businesses using
specialized collaborating agents. Built with LangGraph, 
Groq (LLaMA 3.3), and Tavily search.

---

## Agent Architecture

| Agent | Role | Output |
|---|---|---|
| Clarity Agent | Evaluates query specificity | clarity_status |
| Research Agent | Fetches real-time company data via Tavily | research_findings, confidence_score |
| Validator Agent | Reviews research quality independently | validation_result |
| Synthesis Agent | Produces final structured response | final answer |

## Flow Diagram
```mermaid
graph TD
    User[You] -->|Query| Clarity
    
    subgraph "LangGraph (graph.py)"
        Clarity[Clarity Agent]
        Router[Router]
        Research[Research Agent]
        Validator[Validator Agent]
        Synthesis[Synthesis Agent]

        Clarity -->|needs_clarification| Interrupt[Interrupt]
        Interrupt -->|User Response| Clarity
        Clarity -->|clear| Router

        Router -->|needs_clarification| Research
        Research -->|research_findings| Validator
        Validator -->|sufficient| Synthesis
        Validator -->|insufficient| Research
        
        Synthesis -->|final_answer| Output[Output]
    end

    Output --> User
```

---

## Setup Instructions

### 1. Install dependencies
pip install -r requirements.txt

### 2. Configure API keys
Create a .env file in the root directory:
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here

### 3. Run the assistant
python main.py

---

## Key Design Decisions

- **Groq + LLaMA 3.3-70b** used as the LLM provider for speed and 
  cost-efficiency without compromising output quality
- **temperature=0** for decision agents (Clarity, Validator) to 
  ensure consistent, reliable routing decisions
- **temperature=0.7** for Synthesis Agent to produce natural, 
  well-written responses
- **MemorySaver checkpointer** enables Human-in-the-Loop interrupts 
  and multi-turn conversation memory
- **Max 3 research attempts** prevents infinite loops in the 
  validation cycle
- **Provider abstraction** via LangChain means swapping LLM 
  providers requires changing only 2 lines per agent

---

## Project Structure

```text
synapse_research_assistant/
├── .env                    # API keys (not included in submission)
├── requirements.txt        # Dependencies
├── main.py                 # Entry point
├── state.py                # Shared state schema
├── graph.py                # Graph assembly and routing
└── agents/
    ├── clarity_agent.py    # Agent 1 — query evaluation
    ├── research_agent.py   # Agent 2 — web research
    ├── validator_agent.py  # Agent 3 — quality validation
    └── synthesis_agent.py  # Agent 4 — response generation
```

## Features Implemented

- ✅ 4 specialized collaborating agents
- ✅ Multi-turn conversation with history
- ✅ Human-in-the-Loop interrupt for ambiguous queries
- ✅ Conditional routing based on agent outputs
- ✅ Loop prevention with max attempt tracking
- ✅ Real-time web search via Tavily
- ✅ Context-aware follow-up question handling
