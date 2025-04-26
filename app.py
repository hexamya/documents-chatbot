import time
import streamlit as st
import logging
import uuid
from bson import ObjectId
import pandas as pd
from datetime import datetime

from components.documents_processing import process_documents, documents_table
from components.authentication import authentication_form
from components.chat_management import create_new_chat, load_chat, manage_chats, save_message
from core.generation import compile_graph
from utils.database import db


st.set_page_config(page_title="دستیار چت با فایل", page_icon="📚")
st.title("دستیار چت با فایل")


st.markdown("""
<style>               
    .stHeading, .stTabs, .stButton, .stElementContainer, .stTable, .stSidebar, .stApp, .stMarkdown, .stTitle, .stHeader, .stSelectbox, .stTextInput, .stAppHeader, div[data-testid="stMarkdownContainer"] {
        direction: rtl;
        text-align: right;
    }
    .stAppViewContainer, .stFileUploader, .stTextInputRootElement, .stFileUploaderDropzoneInput, div[data-testid="stTextInputRootElement"] {
        text-align: left!important;
        direction: ltr!important;
    }
</style>     
""", unsafe_allow_html=True)


def sources(refs):
    with st.expander("منابع"):
        for ref in refs:             
            ref_text = f'<p style="font-size: 12px;"><b>[{ref[0]}] {ref[1].replace(".pdf", "")} | </b> صفحه {ref[2]+1}</p>'.replace("\n", " ")
            st.markdown(ref_text, unsafe_allow_html=True)


def boot():
    if "logged_in" not in st.session_state:
        authentication_form()

    else:
        if "graph" not in st.session_state:
            st.session_state.graph = compile_graph(st.session_state.project_id)

        current_chat = db.chats.find_one({"chat_id": st.session_state.get("current_chat_id")})

        if not current_chat:
            current_chat = next(db.chats.find({"project_id": st.session_state.project_id}).sort({"_id": -1}).limit(1), None)
            if current_chat:
                st.session_state.current_chat_id = current_chat["chat_id"]
                load_chat(current_chat["chat_id"])
            else:
                current_chat = create_new_chat()

        is_processing = st.session_state.get('processing_message', False)

        col1, col2, _ = st.columns(3)
        with col1:
            if st.button("📎 افزودن فایل جدید", type="primary", use_container_width=True):
                if not is_processing:
                    process_documents()
                else:
                    st.toast("لطفا تا پایان پاسخ صبر کنید.")
        with col2:
            if st.button("📚 مشاهده فایل‌های موجود", type="primary", use_container_width=True):
                if not is_processing:
                    documents_table()
                else:
                    st.toast("لطفا تا پایان پاسخ صبر کنید.") 

                documents_table()

        manage_chats()

        st.divider()
        st.subheader(f"💬 {current_chat['name']}")

        for message in st.session_state.messages:
            st.chat_message('human').write(message[0])
            st.chat_message('ai').write(message[1])

            if refs := message[2]:
                sources(refs)
        
        if query := st.chat_input(placeholder="سوال خود را مطرح کنید."):
            has_documents = db.files.find_one({"project_id": st.session_state.project_id, "deleted": {"$exists": False}})
            
            if not has_documents:
                st.toast("لطفا ابتدا یک یا چند فایل را بارگذاری کنید.")
                time.sleep(.5)
            else:
                st.session_state.processing_message = True
                st.chat_message("human").write(query)

                messages = []
                for message in st.session_state.messages:
                    messages.append({"role": "user", "content": message[0]})
                    messages.append({"role": "assistant", "content": message[1]})

                messages.append({"role": "user", "content": query})

                refs = []
                artifacts = []
                status = st.status("لطفا منتظر بمانید...", expanded=True)

                with st.chat_message("ai"):
                    response_container = st.empty()
                    response = ""
                    for message, langgraph in st.session_state.graph.stream({"messages": messages}, stream_mode="messages"):
                        node = langgraph.get("langgraph_node")
                        if node == "query_or_respond" and not st.session_state.get("status_query_or_respond", False):
                            status.write("تحلیل و پردازش سوال...")
                            st.session_state.status_query_or_respond = True
                        elif node == "tools" and not st.session_state.get("status_tools", False):
                            status.write("جستجو و دریافت اسناد...")
                            st.session_state.status_tools = True
                        elif node == "generate" and not st.session_state.get("status_generate", False):
                            status.write("تولید پاسخ نهایی...")
                            st.session_state.status_generate = True

                        if node == "tools":
                            if hasattr(message, "artifact"):
                                artifacts += message.artifact
                        else:
                            response += message.content
                            response_container.write(response)
                    
                    status.update(label="پایان فرایند!", state="complete", expanded=False)

                    if artifacts:
                        for i, ref in enumerate(artifacts):
                            file = db.files.find_one({"_id": ObjectId(ref.metadata["file_id"])})
                            refs.append((i+1, file["name"], ref.metadata["page_id"]))

                if refs:
                    sources(refs)

                save_message(query, response, refs)
                st.session_state.processing_message = False

if __name__ == '__main__':
    boot()
