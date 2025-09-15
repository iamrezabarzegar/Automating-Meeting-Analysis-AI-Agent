# main.py
# This file builds and compiles the LangGraph agent.
# We've refactored it to return the compiled app so it can be
# imported and used by our LangServe server.

from langgraph.graph import StateGraph, END
from graph_state import MeetingAnalysisState
from graph_nodes import (
    summarize_meeting,
    extract_action_items,
    create_notion_tasks,
    compile_report
)


def build_agent():
    """
    Builds and compiles the LangGraph agent.
    """
    # Initialize the graph
    workflow = StateGraph(MeetingAnalysisState)

    # Add nodes to the graph
    workflow.add_node("summarizer", summarize_meeting)
    workflow.add_node("extractor", extract_action_items)
    workflow.add_node("notion_tool", create_notion_tasks)
    workflow.add_node("reporter", compile_report)

    # Define the edges for the graph
    workflow.set_entry_point("summarizer")
    workflow.add_edge("summarizer", "extractor")
    workflow.add_edge("extractor", "notion_tool")
    workflow.add_edge("notion_tool", "reporter")
    workflow.add_edge("reporter", END)

    # Compile the graph into a runnable app
    app = workflow.compile()
    print("--- 🚀 Synapse Agent Graph Compiled ---")
    return app


def run_agent():
    """
    Loads a transcript and runs the agent for a test run.
    """
    app = build_agent()

    # Load the transcript from the file
    try:
        with open("transcripts/sample_meeting.txt", "r") as f:
            transcript_text = f.read()
    except FileNotFoundError:
        print("Error: `transcripts/sample_meeting.txt` not found.")
        print("Please create the file and add a meeting transcript to it.")
        return

    # Prepare the initial state
    initial_state = {"transcript": transcript_text}

    print("\n--- 🏃‍♀️ Invoking Agent ---")
    # Run the agent with the transcript
    final_state = app.invoke(initial_state)

    print("\n\n--- ✅ Agent Run Complete ---")
    print("\n--- Final Report ---")
    print(final_state["final_report"])

    print("\n\nCheck your LangSmith project to see the full trace:")
    print("https://smith.langchain.com/")


if __name__ == "__main__":
    run_agent()

