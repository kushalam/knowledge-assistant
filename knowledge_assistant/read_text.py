"""
Use the Markitdown library to convert documents to markdown format. 
"""

import argparse
import os

from markitdown import MarkItDown

import knowledge_assistant.config as config

md = MarkItDown(enable_plugins=False)

def convert_to_md(filename: str, 
                  outfile_name: str | None = None):
    """
    Convert file to markdown. 
    """
    out = md.convert_local(filename)

    if outfile_name:
        os.makedirs(config.PARSED_DOCS, exist_ok=True)
        path_to_output = os.path.join(config.PARSED_DOCS, outfile_name)
        with open(path_to_output, 'w') as f:
            f.write(out.text_content)

    return out.text_content

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse user arguments.")
    parser.add_argument("doc_name", 
                        help="name of document to search with filetype extension")
    parser.add_argument("-o", "--output", 
                        help="name of output filename", 
                        required=False)
    
    args = parser.parse_args()
    if args.output:
        outfile_name = args.output
    else:
        outfile_name = args.doc_name
    
    convert_to_md(args.doc_name, outfile_name)