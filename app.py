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
    @font-face {
        font-family: Vazirmatn;
        src: url('https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/fonts/webfonts/Vazirmatn-Regular.woff2') format('woff2');
        font-weight: 400;
        font-style: normal;
        font-display: swap;
    }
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

def files(disabled):
    col1, col2, _ = st.columns(3)
    with col1:
        if st.button("📎 افزودن فایل جدید", type="primary", use_container_width=True, disabled=disabled):
            process_documents()
    with col2:
        if st.button("📚 مشاهده فایل‌های موجود", type="primary", use_container_width=True, disabled=disabled):
            documents_table()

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

        manage_chats()

        st.divider()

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
                files(False)
            else:
                st.chat_message("human").write(query)

                messages = []
                for message in st.session_state.messages:
                    messages.append({"role": "user", "content": message[0]})
                    messages.append({"role": "assistant", "content": message[1]})

                messages.append({"role": "user", "content": query})

                refs = []
                artifacts = []
                status = st.status("لطفا منتظر بمانید...", expanded=True)
                st.session_state.status = [False, False, False]
    
                with st.chat_message("ai"):
                    response_container = st.empty()
                    response = ""
                    for mode, event in st.session_state.graph.stream({"messages": messages}, stream_mode=["updates", "messages"]):
                        if mode == "updates":
                            if update_artifacts := event.get("generate", {}).get("artifacts", []):
                                artifacts = update_artifacts
                        elif mode == "messages":
                            message, graph = event
                            node = graph.get("langgraph_node")
                            
                            if node == "query_or_respond" and not st.session_state.status[0]:
                                status.write("تحلیل و پردازش سوال...")
                                st.session_state.status[0] = True
                            elif node == "tools" and not st.session_state.status[1]:
                                status.write("جستجو و دریافت اسناد...")
                                st.session_state.status[1] = True
                            elif node == "generate" and not st.session_state.status[2]:
                                status.write("تولید پاسخ نهایی...")
                                st.session_state.status[2] = True

                            if node is not "tools":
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
                files(False)
        else:
            files(False)     

if __name__ == '__main__':
    boot()
