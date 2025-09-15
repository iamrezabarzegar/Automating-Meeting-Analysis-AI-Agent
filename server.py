# server.py
# This file exposes our compiled LangGraph agent as a REST API
# using FastAPI and LangServe.

from fastapi import FastAPI
from langserve import add_routes
from main import build_agent # Import the function that builds our agent

# Initialize the FastAPI app
app = FastAPI(
    title="Synapse Meeting Analyst Server",
    version="1.0",
    description="An API server for the Synapse AI Meeting Analyst Agent.",
)

# Build our LangGraph agent
synapse_agent = build_agent()

# Use LangServe to add API routes for our agent
add_routes(
    app,
    synapse_agent,
    path="/synapse", # The endpoint will be http://localhost:8000/synapse
    input_type=dict, # Define the input type for the endpoint
    output_type=dict # Define the output type for the endpoint
)

if __name__ == "__main__":
    import uvicorn
    # This block allows us to run the server directly with `python server.py`
    uvicorn.run(app, host="0.0.0.0", port=8000)
