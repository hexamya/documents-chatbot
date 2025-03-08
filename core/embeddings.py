from pathlib import Path
from typing import List

from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain.schema import Document

from utils.config import OPENAI_API_KEY


def embeddings_on_vectordb(texts: List[Document], persist_directory: Path) -> Chroma:
    vectordb = Chroma.from_documents(
        texts,
        embedding=OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=OPENAI_API_KEY
        ),
        persist_directory=persist_directory.as_posix()
    )
    vectordb.persist()

    return vectordb


def load_vectordb(persist_directory: Path) -> Chroma:
    vectordb = Chroma(
        embedding_function=OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=OPENAI_API_KEY
        ),
        persist_directory=persist_directory.as_posix()
    )
    vectordb.persist()

    return vectordb


def load_documents(directory: Path) -> List[Document]:
    loader = DirectoryLoader(
        path=directory.as_posix(),
        glob='**/*.pdf'
    )
    documents = loader.load()
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)

    return texts
