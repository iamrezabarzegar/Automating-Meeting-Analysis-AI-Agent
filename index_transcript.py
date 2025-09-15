# index_transcript.py
# This script is responsible for the "Ingestion" part of the RAG pipeline.
# It loads a raw meeting transcript, splits it into manageable chunks,
# generates vector embeddings for each chunk, and stores them in a
# persistent ChromaDB vector store. This only needs to be run once per transcript.

import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# Import configuration from our central config file
from config import OLLAMA_MODEL, VECTOR_STORE_PATH, TRANSCRIPT_PATH


def main():
    """
    Main function to run the indexing process.
    """
    print("--- Starting Transcript Indexing ---")

    # 1. Load the transcript document
    if not os.path.exists(TRANSCRIPT_PATH):
        print(f"Error: Transcript file not found at {TRANSCRIPT_PATH}")
        return

    loader = TextLoader(TRANSCRIPT_PATH)
    documents = loader.load()

    # FIX: Check if the document is empty before proceeding
    if not documents or not documents[0].page_content.strip():
        print("Error: The transcript file is empty. Please add content to it before running.")
        return

    print(f"Successfully loaded transcript with {len(documents[0].page_content)} characters.")

    # 2. Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        add_start_index=True
    )
    all_splits = text_splitter.split_documents(documents)
    print(f"Split transcript into {len(all_splits)} chunks.")

    # 3. Initialize Ollama embeddings
    embeddings = OllamaEmbeddings(model=OLLAMA_MODEL)
    print(f"Initialized Ollama embeddings with model: {OLLAMA_MODEL}")

    # 4. Create and persist the ChromaDB vector store
    print(f"Creating/loading vector store at: {VECTOR_STORE_PATH}")
    vector_store = Chroma.from_documents(
        documents=all_splits,
        embedding=embeddings,
        persist_directory=VECTOR_STORE_PATH
    )
    print("--- Indexing Complete ---")
    print(f"Vector store persisted. You can now run `test_rag.py` to query the transcript.")


if __name__ == "__main__":
    main()