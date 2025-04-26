import streamlit as st
import logging
import uuid
from bson import ObjectId
import pandas as pd
from datetime import datetime

from components.documents_processing import process_documents
from components.authentication import authentication_form
from components.chat_management import create_new_chat, load_chat, manage_chats, save_message
from components.documents_information import documents_Context, documents_table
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
            ref_text = f'<p style="font-size: 12px;"><b>[{ref[0]}] {" | " + ref[1].replace(".pdf", "")}</b> صفحه {ref[2]+1}</p>'.replace("\n", " ")
            st.markdown(ref_text, unsafe_allow_html=True)


def boot():
    if "logged_in" not in st.session_state:
        authentication_form()

    else:
        if "graph" not in st.session_state:
            st.session_state.graph = compile_graph(st.session_state.project_id)

        current_chat = db.chats.find_one({"chat_id": st.session_state.get("current_chat_id")})

        if not current_chat:
            current_chat = db.chats.find_one({"project_id": st.session_state.project_id})
            if current_chat:
                st.session_state.current_chat_id = current_chat["chat_id"]
                load_chat(current_chat["chat_id"])
            else:
                current_chat = create_new_chat()

        documents_Context()
        documents_table()
        
        st.session_state.source_files = st.file_uploader(label="بارگذاری فایل", type="pdf", accept_multiple_files=True)
        st.button("ثبت و پردازش فایل‌ها", on_click=process_documents)

        manage_chats()

        st.subheader(f"💬 {current_chat['name']}")

        for message in st.session_state.messages:
            st.chat_message('human').write(message[0])
            st.chat_message('ai').write(message[1])

            if refs := message[2]:
                sources(refs)
        
        if query := st.chat_input(placeholder="سوال خود را مطرح کنید."):
            st.chat_message("human").write(query)

            messages = []
            for message in st.session_state.messages:
                messages.append({"role": "user", "content": message[0]})
                messages.append({"role": "assistant", "content": message[1]})

            messages.append({"role": "user", "content": query})

            response_steps = []
            refs = []
            collected_tools = None
            full_response = ""

            with st.chat_message("ai"):
                # Container for the AI response
                response_container = st.empty()
                full_response = ""

                # Define a generator to yield only the 'content' attribute from stream chunks
                def content_generator():
                    nonlocal full_response
                    # Assuming stream_mode="messages" yields objects with a 'content' attribute
                    for chunk in st.session_state.graph.stream({"messages": messages}, stream_mode="messages"):
                        if hasattr(chunk, 'content') and chunk.content:
                            content_part = chunk.content
                            full_response += content_part # Accumulate the full response string
                            yield content_part # Yield only the string content for display

                # Use st.write_stream with the generator to render the content smoothly
                # The generator ensures only the text content is passed to st.write_stream
                response_container.write_stream(content_generator())

                # The variable 'full_response' is populated by the generator.
                # The subsequent code relies on 'full_response' and 'collected_tools'.
                # Ensure 'collected_tools' is populated correctly by the graph execution or other means.


                # Process references after the stream is complete and full_response is available
                if collected_tools:
                    index = 1
                    # Use the final full_response to check for reference markers
                    temp_response_for_ref_check = full_response 
                    processed_response = full_response # Start with the final response

                    for i, ref in enumerate(collected_tools):
                        if (pre_index := f"[{i+1}]") in temp_response_for_ref_check:
                            new_index = f"[{index}]"
                            # Replace in the response meant for display/saving
                            processed_response = processed_response.replace(pre_index, new_index) 
                            file = db.files.find_one({"_id": ObjectId(ref.metadata["file_id"])})
                            refs.append((index, file["name"], ref.metadata["page_id"]))
                            index += 1
                    
                    # Update the container with the response potentially having corrected indices
                    st.markdown(processed_response)
                    full_response = processed_response # Update full_response if indices were changed

            # Display sources if any were processed
            if refs:
                sources(refs)

            # Save the complete message after streaming and processing
            save_message(query, full_response, refs)

if __name__ == '__main__':
    boot()