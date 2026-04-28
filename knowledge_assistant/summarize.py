import argparse
import os
import requests
from langchain_ollama import ChatOllama
from langchain.messages import SystemMessage, HumanMessage
from pathlib import Path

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

def summarize_doc(doc_name: str):
    """
    This function loads a raw markdown file passes it together with a prompt 
    to the Ollama's invoke method for summarization.
    """
    # Load file
    try:
        docs = doc_manager.load_md(os.path.join(config.PARSED_DOCS, doc_name))
    except Exception:
        raise FileNotFoundError(
            f"The file {doc_name} does not exist at location {config.PARSED_DOCS}."
        )

    if not docs:
        raise ValueError(f"No content loaded from {doc_name}")
    
    # Create the message for model input
    messages = [SystemMessage(prompts.tech_doc_summary_prompt), 
                HumanMessage(docs[0].page_content)]

    # Summarize
    summary = model.invoke(messages)

    return summary


def summarize_in_parts(doc_name: str, 
                       aggregate: bool = False):
    """
    This function loads a raw markdown file and splits it into section to 
    summarize each section separately. It aggregates all summaries and generates 
    an aggregate summary of summaries. 
    """
    # Load markdown document and split in sections
    markdown_text = doc_manager.load_raw_md(os.path.join(config.PARSED_DOCS, doc_name))
    all_splits = splitter.split_markdown(markdown_text, strip_headers=False)
    
    # Generate summaries of individual sections
    section_summaries = {}
    for idx, split_text in enumerate(all_splits, start=1):
        title = f"Section {idx}"
        section_summaries[title] = summarize_section(split_text.page_content)

    # Generate summary of summaries
    if aggregate:
        all_summaries = "\n\n".join([summary.content for _, summary in section_summaries.items()])
        aggregate_summary = summarize_section(all_summaries)
    else:
        aggregate_summary = None

    return section_summaries, aggregate_summary


def summarize_section(section_text: str):
    """
    This function summarizes a sub-section of a larger document. The sub-section 
    could be section within a hierarchical document or a chapter within a book. 
    """

    messages = [
        SystemMessage(prompts.section_summary_prompt),
        HumanMessage(section_text),
    ]
    return model.invoke(messages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse user arguments.")
    parser.add_argument("doc_name", 
                        help="name of document to search with filetype extension")
    
    args = parser.parse_args()
    
    summary = summarize_doc(args.doc_name)

    print(summary.content)