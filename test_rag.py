# test_rag.py
# This script is for testing and validating our RAG pipeline.
# It loads the persisted vector store, sets up a LangChain Expression Language (LCEL)
# chain, and allows us to ask questions about the meeting transcript to ensure
# the retrieval and generation steps are working as expected.

import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

# Import configuration from our central config file
from config import OLLAMA_MODEL, VECTOR_STORE_PATH


def main():
    """
    Main function to run the RAG test pipeline.
    """
    print("--- Setting up RAG Test Pipeline ---")

    # 1. Initialize Ollama embeddings and LLM
    embeddings = OllamaEmbeddings(model=OLLAMA_MODEL)
    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)
    print(f"Initialized Ollama model: {OLLAMA_MODEL}")

    # 2. Load the persisted vector store
    if not os.path.exists(VECTOR_STORE_PATH) or not os.listdir(VECTOR_STORE_PATH):
        print(f"Error: Vector store not found or is empty at {VECTOR_STORE_PATH}")
        print("Please run `index_transcript.py` first with a non-empty transcript.")
        return

    vector_store = Chroma(persist_directory=VECTOR_STORE_PATH, embedding_function=embeddings)
    retriever = vector_store.as_retriever()
    print("Successfully loaded vector store and retriever.")

    # 3. FIX: Define the RAG prompt locally to avoid the LangSmith Hub error.
    prompt_template = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
Question: {question} 
Context: {context} 
Answer:"""

    prompt = ChatPromptTemplate.from_template(prompt_template)

    # 4. Define the RAG chain using LCEL
    rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )
    print("RAG chain defined successfully.")

    # 5. Run the test queries
    print("\n--- Testing RAG Pipeline ---")
    questions = [
        "What was the main topic of the meeting?",
        "Summarize the key decisions made.",
        "What are the action items and who is assigned to them?"
    ]

    for i, question in enumerate(questions):
        print(f"\n[Test Query {i + 1}]")
        print(f"Question: {question}")
        response = rag_chain.invoke(question)
        print(f"Answer: {response}")

    print("\n--- RAG Test Complete ---")


if __name__ == "__main__":
    main()

