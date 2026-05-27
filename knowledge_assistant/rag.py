"""
Question-answering capability using Retreival Augmented Generation (RAG) technique. 
"""

import argparse
import os
import requests

from langchain_ollama import ChatOllama
from langchain.agents import create_agent

import knowledge_assistant.doc_manager as doc_manager
import knowledge_assistant.splitter as splitter
import knowledge_assistant.prompts as prompts
import knowledge_assistant.embedder as embedder
import knowledge_assistant.vectordb as vectordb

import knowledge_assistant.config as config

response = requests.get(os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"))
model = ChatOllama(
    model=config.CHAT_MODEL,
    num_ctx=config.CHAT_CTX_LEN, 
    num_predict=config.NUM_PREDICT, 
    temperature=0.0,
)

# RAG Agent
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    doc_name = "air_traffic_control.md" # need to figure out how to specify a custom doc
    # Load file
    try:
        doc = doc_manager.load_md(os.path.join(config.PARSED_DOCS, doc_name))
    except:
        raise FileNotFoundError(f"The file {doc_name} does not exist at location {config.PARSED_DOCS}.")
    
    # Split documents
    # "all_splits" returned by the split_recursive function is a list of documents
    all_splits = splitter.split_recursive(doc)

    # Embed documents
    vectors = []
    for split in all_splits:
        vectors.append(embedder.embed_text(split.page_content))
    
    # Create Qdrant vector store
    vector_store = vectordb.setup_qdrant_vector_store(collection_name=config.TEST_COLLECTION, 
                                                      vector_size=config.VECTOR_SIZE)

    # Add documents to the vector store
    vector_store.add_documents(all_splits)

    retrieved_docs = vectordb.query_w_similarity(vector_store, query, num_results=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )

    return serialized, retrieved_docs


def call_agent(agent, 
               query: str):
    for event in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values",
    ):
        event["messages"][-1].pretty_print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse user arguments.")
    parser.add_argument("query", 
                        help="user query which becomes a system prompt")
    
    args = parser.parse_args()

    tools = [retrieve_context]
    
    agent = create_agent(model, tools, system_prompt=prompts.rag_prompt)
    call_agent(agent, args.query)