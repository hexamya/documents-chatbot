from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.storage import MongoDBStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import ParentDocumentRetriever
from langchain_community.document_loaders import UnstructuredPDFLoader # Add this


from utils.config import OPENAI_API_KEY
from utils.database import MONGODB_URI, MONGODB_NAME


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


def load_and_add_documents(project_id: str, file_path: str, file_id: str) -> None:
    """Loads documents from a file, adds metadata, and adds them to the retriever."""
    loader = UnstructuredPDFLoader(file_path, mode="elements") # Use UnstructuredPDFLoader
    docs = loader.load()

    processed_docs = []
    for doc in docs:
        doc.metadata = {
            "file_id": file_id,
            "project_id": project_id,
            "page_id": doc.metadata.get('page_number', -1) - 1,
        }
        processed_docs.append(doc)

    retriever = initialize_retriever(project_id)

    retriever.add_documents(processed_docs, ids=None)
