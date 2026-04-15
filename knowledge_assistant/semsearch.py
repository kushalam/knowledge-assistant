"""
This module performs semantic search over a document. It loads a document, 
splits it into chunks, embeds the chunks, and then uses a vector database to 
perform a similarity search based on a query. The results are printed with 
their similarity scores.
"""

import argparse
import os

import knowledge_assistant.doc_manager as doc_manager
import knowledge_assistant.splitter as splitter
import knowledge_assistant.embedder as embedder
import knowledge_assistant.vectordb as vectordb

import knowledge_assistant.config as config


def semantic_search_doc(doc_name: str, 
                        query: str):
    """
    Search a document semantically.
    """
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

    # Search over the vector store
    results = vectordb.query_w_similarity_score(vector_store, 
                                                query=query)
    for doc, score in results:
        print(doc.page_content)
        print(score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse user arguments.")
    parser.add_argument("doc_name", 
                        help="name of document to search with filetype extension")
    
    parser.add_argument("query", 
                        help="the query to use for semantic search of the document")

    args = parser.parse_args()
    
    semantic_search_doc(args.doc_name, args.query)