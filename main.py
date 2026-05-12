# main.py

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from graph import build_graph

# Load API keys from .env file
load_dotenv()

def run_assistant():
    """
    Main loop for the research assistant.
    Handles:
    - Initial queries
    - Human-in-the-loop interrupts (clarification requests)
    - Multi-turn follow-up questions
    """

    print("\n" + "="*60)
    print("   Synapse AI — Business Research Assistant")
    print("="*60)
    print("Ask me about any company. Type 'quit' to exit.\n")

    # Build the compiled graph
    app = build_graph()

    # Thread config — identifies this conversation session.
    # MemorySaver uses thread_id to store/retrieve state between turns.
    # Every new conversation should get a unique thread_id.
    # For simplicity we use a fixed ID here.
    config = {"configurable": {"thread_id": "session_1"}}

    # ─────────────────────────────────────────
    # MAIN CONVERSATION LOOP
    # ─────────────────────────────────────────
    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit", "bye"]:
            print("\nAssistant: Goodbye! Good luck with your research.")
            break

        # Build initial state for this turn
        # HumanMessage wraps the user's text for conversation history
        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "query": user_input,
            "clarity_status": None,
            "research_findings": None,
            "confidence_score": None,
            "validation_result": None,
            "research_attempts": 0
        }

        # ─────────────────────────────────────
        # STEP 1: Run the graph
        # stream_mode="values" yields the full state after each node
        # ─────────────────────────────────────
        print("\nAssistant: Working on it...\n")

        result = app.invoke(initial_state, config=config)

        # ─────────────────────────────────────
        # STEP 2: Check if graph was interrupted
        # If interrupted, the graph paused at handle_clarification
        # and is waiting for user input before it can continue
        # ─────────────────────────────────────
        
        # Get current graph state to check for interrupts
        current_state = app.get_state(config)

        # current_state.next contains upcoming nodes
        # If "handle_clarification" is next, we're interrupted
        while current_state.next and "handle_clarification" in str(current_state.next):
            
            # Extract and display the clarification question
            # It's stored in the interrupt value within state tasks
            for task in current_state.tasks:
                if hasattr(task, 'interrupts') and task.interrupts:
                    clarification_q = task.interrupts[0].value
                    print(f"\nAssistant: {clarification_q}")
                    break

            # Get clarification from user
            clarification = input("You: ").strip()

            if not clarification:
                continue

            # Resume the graph with the user's clarification
            # Command(resume=value) is how LangGraph resumes after interrupt()
            # The value here becomes the return value of interrupt() 
            # inside handle_clarification
            result = app.invoke(
                Command(resume=clarification),
                config=config
            )

            # Re-check state in case another interrupt occurred
            current_state = app.get_state(config)

        # ─────────────────────────────────────
        # STEP 3: Display the final response
        # The Synthesis Agent's answer is the last AIMessage
        # ─────────────────────────────────────
        final_state = app.get_state(config).values

        messages = final_state.get("messages", [])

        # Find the last AIMessage — that's our answer
        final_answer = None
        for msg in reversed(messages):
            if hasattr(msg, 'type') and msg.type == 'ai':
                final_answer = msg.content
                break

        if final_answer:
            print(f"\nAssistant:\n{'-'*50}\n{final_answer}\n{'-'*50}")
        else:
            print("\nAssistant: I wasn't able to generate a response. Please try again.")


if __name__ == "__main__":
    run_assistant()