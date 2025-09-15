# config.py
# This file holds the central configuration for the Synapse project.
# By keeping settings here, we can easily change the model or database
# path for the entire application without hunting through multiple files.

# --- Model Configuration ---
# The name of the Ollama model we will use for both embeddings and generation.
# Ensure you have pulled this model with `ollama pull <model_name>`
OLLAMA_MODEL = "llama3"

# --- Vector Store Configuration ---
# The path where the ChromaDB vector store will be persisted.
# This allows our indexed data to be saved to disk and reloaded later.
VECTOR_STORE_PATH = "./vector_store"

# --- Transcript Configuration ---
# The path to the folder containing the meeting transcripts.
TRANSCRIPT_PATH = "./transcripts/sample_meeting.txt"

