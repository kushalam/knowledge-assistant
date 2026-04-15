"""
This module contains functions for splitting text into smaller chunks. 
The functions utilize different strategies for splitting text, such as by 
characters, markdown headers, or recursively.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import MarkdownHeaderTextSplitter

import config

def split_recursive(document, 
                    chunk_size: int = 1000, 
                    chunk_overlap: int = 200):
    """
    This method is recommended for generic text. Text is split by list of characters.
    Chunk size is measured by number of characters. This method returns a 
    LangChain Document object.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap, 
        add_start_index=True,
        length_function=len,
        is_separator_regex=False,
    )
    texts = text_splitter.split_documents(document)

    return texts


def split_character(document, 
                    chunk_size: int = 1000, 
                    chunk_overlap: int = 200):
    """
    This method divides text using a specified character sequence. Text is split 
    by by a given character separator. Chunk size is measured by character count.
    This method returns a LangChain Document object.
    """
    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    texts = text_splitter.create_documents([document])

    return texts


def split_markdown(document, 
                   strip_headers: bool = True, 
                   return_each_line: bool = False):
    """
    This method is recommended for markdown text. Text is split by markdown headers.
     This method returns a list of strings.
     - strip_headers: If True, the markdown headers will be removed from the output chunks. 
                      If False, the headers will be included in the output chunks.
     - return_each_line: If True, each line of text will be returned as a separate chunk. 
                         If False, only the chunks defined by the markdown headers will be returned.
    """
    markdown_splitter = MarkdownHeaderTextSplitter(config.HEADERS_TO_SPLIT_ON, 
                                                   strip_headers=strip_headers, 
                                                   return_each_line=return_each_line)
    md_header_splits = markdown_splitter.split_text(document)

    return md_header_splits