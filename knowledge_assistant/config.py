"""
Default configuration settings. 
"""

import os

BASE_DIR = os.path.dirname(__file__)

SOURCE_DOCS = os.path.join(BASE_DIR, "source_docs")
PARSED_DOCS = os.path.join(BASE_DIR, "parsed_docs")
QDRANT_DB_PATH = os.path.join(BASE_DIR, "qdrant_db")

#-------------------------------------------------------------------------------
# Qdrant Configuration
TEST_COLLECTION = "test"

#-------------------------------------------------------------------------------
# Model Configuration
CHAT_MODEL = "ibm/granite4:micro"
EMBEDDING_MODEL = "granite-embedding:30m" # context length = 512
DENSE_MODEL = "granite3-dense:2b" # context length = 4096
LLM_TEMPERATURE = 0
VECTOR_SIZE = 384
CHAT_CTX_LEN = 32768
CONTEXT_LEN = 4096
NUM_PREDICT = 2000

#-------------------------------------------------------------------------------
# Text Splitter Configuration
CHILD_CHUNK_SIZE = 500
CHILD_CHUNK_OVERLAP = 100
MIN_PARENT_SIZE = 2000
MAX_PARENT_SIZE = 4000
HEADERS_TO_SPLIT_ON = [
    ("#", "H1"),
    ("##", "H2"),
    ("###", "H3")
]