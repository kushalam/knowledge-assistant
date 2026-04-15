"""
Functions to setup a Qdrant vector database and perform operations such as 
adding documents and querying with similarity search.
"""

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_ollama import OllamaEmbeddings
from uuid import uuid4

import knowledge_assistant.config as config

def setup_qdrant_vector_store(collection_name: str = config.TEST_COLLECTION, 
                              vector_size: int = 3072):
    """
    Initializes a Qdrant vector store with the specified collection name and vector size.
    If the collection does not exist, it will be created with the appropriate vector configuration.
    """
    client = QdrantClient(path=config.QDRANT_DB_PATH)
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    return vector_store


# Add items to vector store
def add_doc_to_vectordb(vector_store: QdrantVectorStore, 
                        documents):
    """
    Adds a list of documents to the Qdrant vector store. Each document is 
    assigned a unique UUID as its ID.
    """
    uuids = [str(uuid4()) for _ in range(len(documents))]
    vector_store.add_documents(documents=documents, ids=uuids)


# Direct query of Qdrant vector store using similarity search
def query_w_similarity(vector_store: QdrantVectorStore, 
                       query: str, 
                       num_results: int = 1):
    """
    Performs a similarity search on the Qdrant vector store using the provided query.
    Returns the top `num_results` most similar documents.
    """
    results = vector_store.similarity_search(
        query=query, 
        k=num_results
    )
    # for res in results:
    #     print(f"* {res.page_content} [{res.metadata}]")

    return results

# 
def query_w_similarity_score(vector_store: QdrantVectorStore, 
                             query: str, 
                             num_results: int = 1):
    """
    Performs a similarity search on the Qdrant vector store using the provided query.
    Returns the top `num_results` most similar documents along with their similarity scores.
    """
    results = vector_store.similarity_search_with_score(
        query=query, 
        k=num_results
    )
    # for doc, score in results:
    #     print(f"* [SIM={score:3f}] {doc.page_content} [{doc.metadata}]")

    return results