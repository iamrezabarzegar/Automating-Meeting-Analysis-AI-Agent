# test_notion_tool.py
# This script is for testing our new Notion tool in isolation.
# It verifies that our credentials and API endpoint are correct.

from tools.notion import create_notion_task


def main():
    """
    Main function to run a test of the Notion tool.
    """
    print("--- Testing Notion Task Creation Tool ---")

    # Change 'Sarah' to another name if you add more to the ASSIGNEE_MAP
    assignee_to_test = "Sarah"

    test_task_data = {
        "task_title": "Test Task from Synapse: Finalize Q4 Budget",
        "assignee_name": assignee_to_test,
        "task_description": "This is a test task created automatically by the Synapse Analyst. The goal is to review the preliminary Q4 budget and submit the final version by EOD Friday."
    }

    print(f"Attempting to create a task with the following data:\n{test_task_data}")

    # Invoke the tool directly with the test data.
    result = create_notion_task.invoke(test_task_data)

    print(f"\n--- Tool Result ---")
    print(result)

    if "Success" in result:
        print("\nTest passed! Check your Notion database to see the new task.")
    else:
        print(
            "\nTest failed. Please check the error message and verify your .env file credentials and that you've shared the database with your integration.")


if __name__ == "__main__":
    main()
