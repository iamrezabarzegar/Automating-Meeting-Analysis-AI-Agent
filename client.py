# client.py
# A simple script to send a request to our running LangServe API.
# This bypasses any terminal-specific syntax issues with curl.

import requests
import json

# The URL of our running LangServe application
URL = "http://localhost:8000/synapse/invoke"

# The sample transcript we want to analyze
transcript = """
John: OK team, for the Q4 launch, I need Sarah to handle the press release. It needs to be ready by next Friday.
Mike: I will take the action item to update the slides with the new revenue projections.
John: Perfect. Meeting adjourned.
"""

# The payload to send to the server. The structure must match what the server expects.
# Our LangGraph input is a dictionary with a single "input" key, which itself
# contains a dictionary that matches our graph's initial state.
payload = {
    "input": {
        "transcript": transcript
    }
}

print("--- 🚀 Sending request to Synapse Agent ---")

try:
    response = requests.post(URL, data=json.dumps(payload), headers={"Content-Type": "application/json"})
    response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)

    result = response.json()

    print("\n--- ✅ Agent Run Successful ---")
    print("\n--- Final Report from Agent ---")

    # The final report is nested in the 'output' and 'final_report' keys
    final_report = result.get('output', {}).get('final_report', 'No report generated.')
    print(final_report)

except requests.exceptions.RequestException as e:
    print("\n--- ❌ Error ---")
    print(f"Failed to connect to the server: {e}")
    print(
        "Please ensure your LangServe application is running in a separate terminal with `python -m uvicorn server:app --reload`")
