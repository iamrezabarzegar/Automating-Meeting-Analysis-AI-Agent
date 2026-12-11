# tools/notion.py
# This file contains the custom tool for interacting with the Notion API.
# It defines the Pydantic schema for structured input and the function
# to create a new page (task) in our Notion database.

import os
import requests
import json
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Notion API Configuration ---
NOTION_API_SECRET = os.getenv("NOTION_API_SECRET")
NOTION_DATABASE_ID = os.getenv("NOTION_DATABASE_ID")


# --- Pydantic Schema for Structured Input ---
class CreateNotionTaskSchema(BaseModel):
    task_title: str = Field(description="The clear and concise title for the task.")
    assignee_name: str = Field(description="The first name of the person assigned to this task (e.g., 'Sarah').")
    task_description: str = Field(
        description="A detailed description of the task, including relevant context from the meeting.")


@tool(args_schema=CreateNotionTaskSchema)
def create_notion_task(task_title: str, assignee_name: str, task_description: str) -> str:
    """
    Creates a new task in a Notion database.

    Args:
        task_title: The title of the task.
        assignee_name: The name of the person this task is for.
        task_description: The full description of the task.

    Returns:
        A success or error message string.
    """
    if not all([NOTION_API_SECRET, NOTION_DATABASE_ID]):
        return "Error: Notion environment variables not set. Please check your .env file."

    url = "https://api.notion.com/v1/pages"

    headers = {
        "Authorization": f"Bearer {NOTION_API_SECRET}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",  # Required by Notion API
    }

    # This payload structure MUST EXACTLY MATCH your Notion database columns.
    # The keys 'Name', 'Status', and 'Assignee' are case-sensitive.
    payload = {
        "parent": {"database_id": NOTION_DATABASE_ID},
        "properties": {
            "Name": {  # This is the main title property.
                "title": [{"text": {"content": task_title}}]
            },
            "Status": {  # This must be a 'Select' property in Notion.
                "select": {"name": "Not started"}  # This option must exist.
            },
            "Assignee": {  # This must be a 'Text' or 'Rich Text' property in Notion.
                "rich_text": [{"text": {"content": assignee_name}}]
            }
        },
        "children": [  # The task description goes in the body of the page.
            {
                "object": "block",
                "type": "paragraph",
                "paragraph": {
                    "rich_text": [{"type": "text", "text": {"content": task_description}}]
                }
            }
        ]
    }

    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload))
        response.raise_for_status()
        page_id = response.json().get('id')
        return f"Success: Task '{task_title}' created in Notion with ID: {page_id}."
    except requests.exceptions.RequestException as e:
        # This will now print the specific error message from Notion's API
        # A response with an error status counts as false, so compare it with None.
        if e.response is None:
            return f"Error: Failed to create Notion task. No response from Notion: {e}"
        error_details = "No response body."
        if e.response.content:
            try:
                error_details = e.response.json()
            except ValueError:
                error_details = e.response.text
        return f"Error: Failed to create Notion task. Status Code: {e.response.status_code}. Details: {error_details}"
