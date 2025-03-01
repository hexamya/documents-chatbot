import os
import pymongo
import tempfile
from pathlib import Path
from dotenv import load_dotenv

from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.chat_message_histories import StreamlitChatMessageHistory

import streamlit as st


TMP_DIR = Path(__file__).resolve().parent.joinpath('data', 'tmp')
LOCAL_VECTOR_STORE_DIR = Path(__file__).resolve().parent.joinpath('data', 'vector_store')

load_dotenv()  # Load environment variables from .env file
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MONGODB_URI = os.getenv("MONGODB_URI")

client = pymongo.MongoClient(MONGODB_URI)
database = client.rag

st.set_page_config(page_title="Your Documents ChatBot")
st.title("Your Documents ChatBot")


def load_documents():
    loader = DirectoryLoader(st.session_state.project_tmp_dir.as_posix(), glob='**/*.pdf')
    documents = loader.load()
    return documents

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    return texts

def embeddings_on_local_vectordb(texts):
    vectordb = Chroma.from_documents(
        texts,
        embedding=OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=OPENAI_API_KEY
        ),
        persist_directory=st.session_state.project_vector_store_dir.as_posix()
    )
    vectordb.persist()
    retriever = vectordb.as_retriever(search_kwargs={'k': 7})
    return retriever

def query_llm(retriever, query, save=True):
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=ChatOpenAI(model="gpt-4o-mini", openai_api_key=OPENAI_API_KEY),
        retriever=retriever,
        return_source_documents=True,
    )
    result = qa_chain({'question': query, 'chat_history': st.session_state.messages})
    result = result['answer']
    if save:
        st.session_state.messages.append((query, result))

    return result

def input_fields():
    
    with st.sidebar:
        st.session_state.context_prompt = st.text_area("Context Prompt")

    st.session_state.web_search = st.toggle('Use Web Search')
    st.session_state.source_docs = st.file_uploader(label="Upload Documents", type="pdf", accept_multiple_files=True)


def process_documents():
    if not st.session_state.source_docs:
        st.warning(f"Please upload the documents.")
    else:
        try:
            updated = False
            for source_doc in st.session_state.source_docs:
                source_doc_info = {
                    "name": source_doc.name,
                    "size": source_doc.size,
                    "project_id": st.session_state.project_id
                }
                exists_source_doc = database.documents.find_one(source_doc_info)
                if exists_source_doc:
                    continue
                else:
                    database.documents.insert_one(source_doc_info)
                    updated = True

                with tempfile.NamedTemporaryFile(delete=False, dir=st.session_state.project_tmp_dir.as_posix(), suffix='.pdf') as tmp_file:
                    tmp_file.write(source_doc.read())
                
                documents = load_documents()
                
                for _file in st.session_state.project_tmp_dir.iterdir():
                    temp_file = st.session_state.project_tmp_dir.joinpath(_file)
                    temp_file.unlink()
                
                texts = split_documents(documents)
                st.session_state.retriever = embeddings_on_local_vectordb(texts)
                
        except Exception as e:
            st.error(f"An error occurred: {e}")
        
        if updated:
            summary = query_llm(st.session_state.retriever, "Summarize the documents.", save=False)
            st.text_area("Context | Summary of Documents", value=summary, height=300, disabled=True)
            database.projects.update_one(
                {"project_id": st.session_state.project_id},
                {"$set": {"context": summary}}
            )

def display_document_history():
    st.subheader("Processed Documents")
    documentes = list(database.documents.find({"project_id": st.session_state.project_id}))
    
    if not documentes:
        st.info("No documents have been processed for this project yet.")
        return
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write("**Document Name**")
    with col2:
        st.write("**Size (KB)**")
    
    for doc in documentes:
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.write(doc["name"])
        with col2:
            size_kb = round(doc["size"] / 1024, 2)
            st.write(f"{size_kb} KB")

def login():
    project_id = st.text_input("Project ID")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        user = database.projects.find_one({
            "project_id": project_id,
            "password": password
        })
        if user:
            st.session_state.project_id = user["project_id"]
            st.session_state.password = user["password"]
            st.session_state.context = user.get("context")
            st.session_state.logged_in = True
            st.success("Logged in successfully")
            st.session_state.project_vector_store_dir = LOCAL_VECTOR_STORE_DIR.joinpath(st.session_state.project_id)
            st.session_state.project_vector_store_dir.mkdir(parents=True, exist_ok=True)
            st.session_state.project_tmp_dir = TMP_DIR.joinpath(st.session_state.project_id)
            st.session_state.project_tmp_dir.mkdir(parents=True, exist_ok=True)

            st.rerun()
        else:
            st.error("Invalid Project ID or password")
    

def boot():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        login()
    else:
        if context := st.session_state.context:
            vectordb = Chroma(
                embedding_function=OpenAIEmbeddings(
                    model="text-embedding-3-large",
                    openai_api_key=OPENAI_API_KEY
                ),
                persist_directory=st.session_state.project_vector_store_dir.as_posix()
            )
            vectordb.persist()
            st.session_state.retriever = vectordb.as_retriever(search_kwargs={'k': 7})
            st.text_area("Context | Summary of Documents", value=context, height=300, disabled=True)

        display_document_history()
        
        input_fields()
        st.button("Submit Documents", on_click=process_documents)

        if "messages" not in st.session_state:
            st.session_state.messages = []
        for message in st.session_state.messages:
            st.chat_message('human').write(message[0])
            st.chat_message('ai').write(message[1])    
        if query := st.chat_input():
            st.chat_message("human").write(query)

            if "retriever" not in st.session_state:
                st.error("No knowledge base.")
            else:
                response = query_llm(st.session_state.retriever, query)
                st.chat_message("ai").write(response)

if __name__ == '__main__':
    boot()
