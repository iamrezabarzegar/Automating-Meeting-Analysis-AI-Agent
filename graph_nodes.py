# graph_nodes.py
# This file contains the core functions (nodes) for our LangGraph agent.
# Each function takes the current state as input and returns a dictionary
# with the fields it has updated.

from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import OllamaEmbeddings
from langchain.prompts import PromptTemplate

from config import OLLAMA_MODEL, VECTOR_STORE_PATH
from graph_state import MeetingAnalysisState
from langchain_ollama.chat_models import ChatOllama
from tools.notion import create_notion_task, CreateNotionTaskSchema

# --- Initialize Models and Retrievers ---
llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)
embeddings = OllamaEmbeddings(model=OLLAMA_MODEL)
vector_store = Chroma(persist_directory=VECTOR_STORE_PATH, embedding_function=embeddings)
retriever = vector_store.as_retriever()


# --- 1. Summarizer Node ---
def summarize_meeting(state: MeetingAnalysisState) -> dict:
    """
    Generates a summary of the meeting transcript using the RAG pipeline.
    """
    print("--- 🧠 Node: Summarizing Meeting ---")

    # RAG prompt
    template = """You are an assistant for summarizing meeting transcripts.
    Use the following retrieved context to create a concise summary of the meeting.
    Context: {context}
    Transcript: {transcript}
    Summary:"""
    prompt = PromptTemplate.from_template(template)

    # RAG chain
    rag_chain = (
            {"context": retriever, "transcript": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    summary = rag_chain.invoke(state["transcript"])
    return {"summary": summary}


# --- 2. Action Item Extractor Node ---
def extract_action_items(state: MeetingAnalysisState) -> dict:
    """
    Extracts structured action items from the meeting transcript using the LLM
    with the Notion tool schema bound to it.
    """
    print("--- 🛠️ Node: Extracting Action Items ---")

    # We bind the Pydantic schema to the LLM to force it to output structured data.
    structured_llm = llm.with_structured_output(CreateNotionTaskSchema)

    prompt = PromptTemplate.from_template(
        """Based on the following meeting transcript, extract one action item.
        An action item is a clear, specific task assigned to a person.
        If there are multiple action items, this function will be called multiple times.
        Focus on the most recently discussed, un-extracted action item.
        If no clear action items remain, return a task with the title 'NO MORE TASKS'.

        Transcript:
        {transcript}"""
    )

    action_item_chain = prompt | structured_llm

    # For simplicity in this example, we'll just extract one.
    # A more advanced version might loop until it gets 'NO MORE TASKS'.
    action_item = action_item_chain.invoke({"transcript": state["transcript"]})

    if action_item.task_title == "NO MORE TASKS":
        return {"action_items": []}

    return {"action_items": [action_item.dict()]}


# --- 3. Notion Tool Node ---
def create_notion_tasks(state: MeetingAnalysisState) -> dict:
    """
    Invokes the Notion tool for each extracted action item.
    """
    print("--- 📝 Node: Creating Notion Tasks ---")

    all_results = []
    action_items = state.get("action_items", [])

    if not action_items:
        print("No action items to create.")
        return {"notion_results": ["No action items were extracted."]}

    for item in action_items:
        # The create_notion_task tool is already a Runnable
        result = create_notion_task.invoke(item)
        all_results.append(result)
        print(f"  - Notion Result: {result}")

    return {"notion_results": all_results}


# --- 4. Report Compiler Node ---
def compile_report(state: MeetingAnalysisState) -> dict:
    """
    Compiles the final report from the summary and Notion results.
    """
    print("--- 📊 Node: Compiling Final Report ---")

    summary = state.get("summary", "No summary generated.")
    notion_results = "\n".join(state.get("notion_results", ["No tasks were created."]))

    final_report = f"""
# Synapse Meeting Analysis Report

##  Meeting Summary
{summary}

## Task Creation Log
{notion_results}
    """
    return {"final_report": final_report}
