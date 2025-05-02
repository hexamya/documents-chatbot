from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain.chains.summarize import load_summarize_chain
from langchain_openai import OpenAIEmbeddings
from langchain_community.storage import MongoDBStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import ParentDocumentRetriever
from langchain_community.document_loaders import PyPDFium2Loader
from langchain_core.documents import Document

from utils.config import OPENAI_API_KEY
from utils.database import MONGODB_URI, MONGODB_NAME

import os


os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
zero_llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.0)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=OPENAI_API_KEY
)

docstore = MongoDBStore(
    connection_string=MONGODB_URI,
    db_name=MONGODB_NAME,
    collection_name="docstore"
)


def initialize_vector_store(collection_name: str):
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory="./data/vectorstore",
    )
    return vector_store


def initialize_retriever(project_id: str) -> ParentDocumentRetriever:
    """Initializes and returns a ParentDocumentRetriever for a given project."""
    vectorstore = initialize_vector_store(project_id)

    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=100)

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter
    )
    return retriever


def load_and_add_documents(project_id: str, file_path: str, file_id: str, method: str = "stuff") -> None:
    """Loads documents from a file, adds metadata, and adds them to the retriever."""

    if file_path.endswith(".pdf"):
        loader = PyPDFium2Loader(file_path, mode="single")
        docs = loader.load()

        chain = load_summarize_chain(zero_llm, chain_type=method)

        if method == "map_reduce":
            summarize_splitter = RecursiveCharacterTextSplitter(chunk_size=6000, chunk_overlap=300)
            summarize_docs = summarize_splitter.split_documents(docs)[:10]
        elif method == "stuff":
            summarize_docs = [Document(
                page_content=docs[0].page_content[:10000],
                metadata={"file_id": file_id, "project_id": project_id}
            )]
        else:
            raise ValueError("Invalid method. Use 'stuff' or 'map_reduce'.")
        
        summary = chain.invoke(summarize_docs)["output_text"]

        pages = docs[0].metadata.get("total_pages", 1)
        docs[0].metadata = {"file_id": file_id, "project_id": project_id}

        retriever = initialize_retriever(project_id)

        retriever.add_documents(docs, ids=None)

        return summary, pages

