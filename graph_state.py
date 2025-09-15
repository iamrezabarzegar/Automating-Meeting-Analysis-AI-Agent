# graph_state.py
# This file defines the state object for our LangGraph agent.
# The state is a dictionary that holds all the information our agent
# needs to track as it moves through the graph.

from typing import TypedDict, List, Dict

class MeetingAnalysisState(TypedDict):
    """
    Represents the state of our meeting analysis agent.

    Attributes:
        transcript (str): The raw text of the meeting transcript.
        summary (str): The AI-generated summary of the meeting.
        action_items (List[Dict]): A list of structured action items.
            Each item is a dictionary matching the CreateNotionTaskSchema.
        notion_results (List[str]): A log of success/failure messages
            from the Notion tool.
        final_report (str): The final compiled report to be presented.
    """
    transcript: str
    summary: str
    action_items: List[Dict]
    notion_results: List[str]
    final_report: str
