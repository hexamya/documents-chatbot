from pathlib import Path
from typing import List

from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

from utils.database import db


def load_documents(project_id: str, file_path: str, file_id: str) -> List[Document]:
    loader = PyPDFLoader(file_path)

    documents = loader.load()
    splitted_documents = documents_splitter(documents)

    for document in splitted_documents:
        db.documents.insert_one({
            "page_content": document["page_content"],
            "metadata": {
                "file_id": file_id,
                "page": document["metadata"]["page"]
            },
            "project_id": project_id
        })

    return documents


def documents_splitter(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )
    splitted_documents = text_splitter.create_documents(documents)

    return splitted_documents
