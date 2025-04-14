import streamlit as st

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from utils.config import OPENAI_API_KEY
from utils.database import db


def initialize_embeddings():

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large",
        api_key=OPENAI_API_KEY
    )

    return embeddings


def initialize_vector_store(collection_name: str = None):

    if collection_name is None:
        collection_name = st.session_state.project_id
    
    embeddings = initialize_embeddings()

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory="./data/vectorstore",
    )

    return vector_store


def index_new_documents(collection_name: str) -> None:

    vector_store = initialize_vector_store(collection_name)

    documents = list(db.documents.find({"project_id": collection_name, "stored": {"$exists": False}}))

    docs = list(map(lambda doc: Document(page_content=doc["page_content"], metadata=doc["metadata"], id=doc["_id"].binary.hex()), documents))
    ids = list(map(lambda doc: doc["_id"].binary.hex(), documents))

    vector_store.add_documents(documents=docs, ids=ids)

    db.documents.update_many({"_id": {"$in": list(map(lambda doc: doc["_id"], documents))}}, {"$set": {"stored": True}})
