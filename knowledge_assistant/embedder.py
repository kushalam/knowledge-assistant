"""
Module for embedding text using OllamaEmbeddings.
"""

from langchain_ollama import OllamaEmbeddings

import knowledge_assistant.config as config

embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)

def embed_text(text: str):
    return embeddings.embed_query(text)