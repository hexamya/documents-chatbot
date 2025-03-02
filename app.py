import uuid
import pandas as pd
import streamlit as st

from datetime import datetime
from components.documents_processing import documents_processing
from components.authentication import authentication_form
from components.chat_management import create_new_chat, load_chat, manage_chats, save_message
from components.documents_information import documents_Context, documents_table
from core.generation import query_llm
from utils.database import db


st.set_page_config(page_title="Your Documents ChatBot")
st.title("Your Documents ChatBot")


def boot():
    if "logged_in" not in st.session_state:
        authentication_form()
    else:
        current_chat = db.chats.find_one({"chat_id": st.session_state.get("current_chat_id")})

        if not current_chat:
            current_chat = db.chats.find_one({"project_id": st.session_state.project_id})
            if current_chat:
                st.session_state.current_chat_id = current_chat["chat_id"]
                load_chat(current_chat["chat_id"])
            else:
                current_chat = create_new_chat()
        
        manage_chats()
        
        documents_Context()

        documents_table()

        # st.session_state.web_search = st.toggle('Use Web Search')
        
        st.session_state.source_docs = st.file_uploader(label="Upload Documents", type="pdf", accept_multiple_files=True)
        st.button("Submit Documents", on_click=documents_processing)

        st.subheader(f"💬 {current_chat['name']}")
        
        for message in st.session_state.messages:
            st.chat_message('human').write(message[0])
            st.chat_message('ai').write(message[1])
            
        if query := st.chat_input():
            st.chat_message("human").write(query)

            if "retriever" not in st.session_state:
                st.error("No knowledge base.")
            else:
                response = query_llm(st.session_state.retriever, query, st.session_state.messages, st.session_state.context)
                save_message(query, response)
                st.chat_message("ai").write(response)

if __name__ == '__main__':
    boot()