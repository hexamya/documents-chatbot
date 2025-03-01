import os
import pymongo
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings.openai import OpenAIEmbeddings
from langchain_community.chat_message_histories import StreamlitChatMessageHistory

import pandas as pd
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
        # Save chat message to database
        if "current_chat_id" in st.session_state:
            database.chat_messages.insert_one({
                "project_id": st.session_state.project_id,
                "chat_id": st.session_state.current_chat_id,
                "user_message": query,
                "ai_message": result,
                "timestamp": datetime.now()
            })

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
    st.subheader("📚 Processed Documents")
    documents = list(database.documents.find({"project_id": st.session_state.project_id}))
    
    if not documents:
        st.info("No documents have been processed for this project yet.")
        return
    
    data = {
        "Document Name": [doc["name"] for doc in documents],
        "Size (KB)": [int(doc["size"] / 1024) for doc in documents]
    }
    df = pd.DataFrame(data)
    df.index = df.index + 1
    
    st.table(df)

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

def create_new_chat():
    """Create a new chat session"""
    chat_id = str(uuid.uuid4())
    chat_name = f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    
    database.chats.insert_one({
        "chat_id": chat_id,
        "project_id": st.session_state.project_id,
        "name": chat_name,
        "created_at": datetime.now()
    })
    
    st.session_state.current_chat_id = chat_id
    st.session_state.messages = []
    st.rerun()

def load_chat(chat_id):
    """Load messages from a specific chat"""
    st.session_state.current_chat_id = chat_id
    st.session_state.messages = []
    
    # Load messages from database
    chat_messages = database.chat_messages.find({
        "project_id": st.session_state.project_id,
        "chat_id": chat_id
    }).sort("timestamp", 1)
    
    for msg in chat_messages:
        st.session_state.messages.append((msg["user_message"], msg["ai_message"]))
    
    st.rerun()

def rename_chat(chat_id, new_name):
    """Rename a chat session"""
    database.chats.update_one(
        {"chat_id": chat_id}, 
        {"$set": {"name": new_name}}
    )

def delete_chat(chat_id):
    """Delete a chat session and its messages"""
    database.chats.delete_one({"chat_id": chat_id})
    database.chat_messages.delete_many({"chat_id": chat_id})
    
    # If the deleted chat was the current one, reset current chat
    if st.session_state.get("current_chat_id") == chat_id:
        st.session_state.pop("current_chat_id", None)
        st.session_state.messages = []
    
    st.rerun()

def manage_chats():
    """Display and manage chat history in sidebar"""
    with st.sidebar:
        st.subheader("💬 Chat History")
        
        # Button to create a new chat
        if st.button("+ New Chat"):
            create_new_chat()
        
        # Display existing chats
        chats = list(database.chats.find({
            "project_id": st.session_state.project_id
        }).sort("created_at", -1))
        
        if not chats:
            st.info("No chat history found. Start a new chat!")
            if "current_chat_id" not in st.session_state:
                create_new_chat()
        else:
            for chat in chats:
                col1, col2, col3 = st.columns([3, 1, 1])
                
                # Highlight current chat
                chat_name = chat["name"]
                is_current = st.session_state.get("current_chat_id") == chat["chat_id"]
                
                if is_current:
                    chat_name = f"▶️ {chat_name}"
                
                # Chat selection
                if col1.button(chat_name, key=f"select_{chat['chat_id']}"):
                    load_chat(chat["chat_id"])
                
                # Rename chat option
                if col2.button("✏️", key=f"rename_{chat['chat_id']}"):
                    st.session_state.rename_chat_id = chat["chat_id"]
                    st.session_state.rename_chat_name = chat["name"]
                
                # Delete chat option
                if col3.button("🗑️", key=f"delete_{chat['chat_id']}"):
                    if st.session_state.get("confirm_delete") == chat["chat_id"]:
                        delete_chat(chat["chat_id"])
                        st.session_state.pop("confirm_delete", None)
                    else:
                        st.session_state.confirm_delete = chat["chat_id"]
        
        # Rename chat dialog
        if "rename_chat_id" in st.session_state:
            with st.form(key="rename_form"):
                new_name = st.text_input("New name", value=st.session_state.rename_chat_name)
                col1, col2 = st.columns(2)
                
                if col1.form_submit_button("Save"):
                    rename_chat(st.session_state.rename_chat_id, new_name)
                    st.session_state.pop("rename_chat_id", None)
                    st.session_state.pop("rename_chat_name", None)
                    st.rerun()
                
                if col2.form_submit_button("Cancel"):
                    st.session_state.pop("rename_chat_id", None)
                    st.session_state.pop("rename_chat_name", None)
                    st.rerun()
        
        # Confirm delete warning
        if "confirm_delete" in st.session_state:
            st.warning("Click the delete button again to confirm deletion.")

def boot():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        login()
    else:
        # Initialize chat if needed
        if "current_chat_id" not in st.session_state:
            # Check if user has any existing chats
            existing_chat = database.chats.find_one({"project_id": st.session_state.project_id})
            if existing_chat:
                st.session_state.current_chat_id = existing_chat["chat_id"]
                load_chat(existing_chat["chat_id"])
            else:
                create_new_chat()
        
        # Display chat management in sidebar
        manage_chats()
        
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
            st.subheader("📚 Context of Documents")
            st.markdown(f"<div style='height:300px; overflow:auto;'>{context}</div>", unsafe_allow_html=True)

        display_document_history()

        input_fields()
        st.button("Submit Documents", on_click=process_documents)

        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        # Display chat title
        if "current_chat_id" in st.session_state:
            current_chat = database.chats.find_one({"chat_id": st.session_state.current_chat_id})
            if current_chat:
                st.subheader(f"💬 {current_chat['name']}")
        
        # Display chat messages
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