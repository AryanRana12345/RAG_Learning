import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import (TextLoader,PyPDFLoader)
from dotenv import load_dotenv
load_dotenv()
def load_text_file():
    with tempfile.NamedTemporaryFile(delete=False,suffix=".txt") as temp_file:
        temp_file.write(b"Hey This is a test and currently you are our test Subject.\n Be happy.")
        temp_file_path = temp_file.name
    try:
        loader = TextLoader(temp_file_path)
        documents = loader.load()
        for doc in documents:
            print(f"Loaded {len(documents)} document(s)")
            print(f"Summary of Document: {documents[0].page_content[:25]}...")
            print(f"Content of Document: {doc.page_content}")
            print(f"Metadata: {doc.metadata["source"]}")
    finally:
        os.remove(temp_file_path)
def pdf_loader(pdf_path:str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s)")
    for i,doc in enumerate(documents):
        print(f"Document {i} Summary: {doc.page_content[:100]}....")
        print(f"Metadata: {doc.metadata}")
        print(doc)

if __name__ == "__main__":
    # load_text_file()
    pdf_loader("Aryan Rana Resume Bain.pdf")