"""
Document management functions for parsing and loading various types of documents.
Uses the pymupdf4llm library to convert document types and langchain_community's 
document loaders to load markdown and CSV files.
"""

import argparse
import os
from pathlib import Path
import pymupdf
import pymupdf4llm

from langchain_community.document_loaders import UnstructuredMarkdownLoader, CSVLoader

import knowledge_assistant.config as config

def from_pdf(file_path: str, 
             output_type: str, 
             outfile_name: str | None = None):
    """
    Function to extract text from a pdf file in either markdown, JSON, or text 
    format. 
    """
    file = pymupdf.open(os.path.join(config.SOURCE_DOCS, file_path))

    if output_type == "markdown":
        out = pymupdf4llm.to_markdown(
            file, 
            header = False, 
            footer = False,
        )
        suffix = ".md"
    
    elif output_type == "text":
        out = pymupdf4llm.to_text(
            file, 
            header = False, 
            footer = False,
        )
        suffix = ".txt"

    elif output_type == "json":
        out = pymupdf4llm.to_json(
            file
        )
        suffix = ".json"
    
    if outfile_name:
        os.makedirs(config.PARSED_DOCS, exist_ok=True)
        path_to_output = os.path.join(config.PARSED_DOCS, outfile_name)
        Path(path_to_output).with_suffix(suffix).write_bytes(out.encode("utf-8")) # type: ignore
    
    return out


def parse_docs(
        documents: list[str],
        output_type: str, 
        outfile_name: str | None = None
):
    """
    This function parses a list of documents into the specified output type and 
    saves them to the parsed_docs directory.
    """
    for doc in documents:
        from_pdf(doc, output_type, outfile_name)


def load_md(file_path: str | Path,
            mode: str = "single", 
            strategy: str = "fast"): 
    """Load a markdown file using LangChain's UnstructuredMarkdownLoader."""
    loader = UnstructuredMarkdownLoader(
        file_path,
        mode=mode,
        strategy=strategy,
    )
    docs = loader.load()

    return docs



def load_raw_md(file_path: str | Path) -> str:
    return Path(file_path).read_text(encoding="utf-8")


def load_csv(file_path: str | Path):
    """
    Load a CSV file using LangChain's CSVLoader.

    Args:
        file_path (str or Path): Path to the CSV file.

    Returns:
        list: A list of documents loaded from the CSV file.
    """
    loader = CSVLoader(file_path)
    docs = loader.load()

    return docs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse user arguments.")
    parser.add_argument("doc_name", 
                        help="name of document to search with filetype extension")
    parser.add_argument("-t", "--type", 
                        help="type of output document", 
                        required=False, 
                        choices=["markdown", "text", "json"])
    parser.add_argument("-o", "--output", 
                        help="name of output filename", 
                        required=False)
    
    args = parser.parse_args()
    if args.type:
        output_type = args.type
    else:
        output_type = "markdown"
    
    if args.output:
        outfile_name = args.output
    else:
        outfile_name = args.doc_name
    
    # Parse documents
    from_pdf(
        args.doc_name, 
        output_type, 
        outfile_name
    )