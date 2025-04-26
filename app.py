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
                # Use a container to display the streaming response
                response_container = st.empty() 
                
                # Stream the response
                contents = st.session_state.graph.stream(
                    {"messages": messages, "collection": st.session_state.project_id}, 
                    stream_mode="values" # Use "values" to get intermediate steps if needed, or adjust based on graph output
                )

                # Iterate through the stream
                for chunk in contents:
                    # Check if the chunk contains message content
                    if messages_chunk := chunk.get("messages"):
                        ai_message = messages_chunk[-1]
                        if isinstance(ai_message.content, str):
                            full_response += ai_message.content
                            response_container.markdown(full_response + "▌") # Display intermediate response

                        # Check for tool calls (adjust key based on your graph output)
                        if hasattr(ai_message, 'tool_calls') and ai_message.tool_calls:
                             # Assuming tool calls contain reference info; adjust extraction logic as needed
                             # This part highly depends on how your graph returns references/tool calls
                             # Example: collected_tools = ai_message.tool_calls 
                             pass # Replace with actual logic to extract tools/refs if available in the stream

                    # --- Alternative/Example: Check for a specific key holding tool outputs ---
                    # Replace 'retriever_output' with the actual key from your graph if references come from a specific node
                    elif retriever_output := chunk.get("retriever_output"): 
                         if isinstance(retriever_output, list) and retriever_output:
                             # Assuming retriever_output is a list of documents/references
                             collected_tools = retriever_output # Or extract relevant parts
                    # --- End Alternative ---


                # Final update to the container after stream ends
                response_container.markdown(full_response)

                # Process references using the collected_tools (if populated during the stream)
                if collected_tools:
                    index = 1
                    processed_response = full_response # Start with the final response

                    # Ensure collected_tools is iterable and contains expected data
                    # Adjust the logic below based on the actual structure of collected_tools
                    try:
                        for i, ref_data in enumerate(collected_tools):
                            # --- Adapt this section based on how references are structured ---
                            # Example 1: If ref_data is a Document object with metadata
                            if hasattr(ref_data, 'metadata') and 'file_id' in ref_data.metadata and 'page_id' in ref_data.metadata:
                                file_id = ref_data.metadata["file_id"]
                                page_id = ref_data.metadata["page_id"]
                                pre_index_marker = f"[{i+1}]" # Or however markers appear initially

                            # Example 2: If ref_data is a dict
                            # elif isinstance(ref_data, dict) and 'file_id' in ref_data and 'page_id' in ref_data:
                            #     file_id = ref_data["file_id"]
                            #     page_id = ref_data["page_id"]
                            #     pre_index_marker = f"[{i+1}]"
                            
                            else:
                                logging.warning(f"Skipping reference processing for item {i}: Unexpected format {ref_data}")
                                continue
                            # --- End Adapt ---

                            if pre_index_marker in processed_response:
                                new_index_marker = f"[{index}]"
                                processed_response = processed_response.replace(pre_index_marker, new_index_marker, 1) # Replace only first occurrence
                                
                                file = db.files.find_one({"_id": ObjectId(file_id)})
                                if file:
                                    refs.append((index, file["name"], page_id))
                                    index += 1
                                else:
                                     logging.warning(f"File not found for ID: {file_id}")
                                     # Optionally remove the marker if file not found
                                     processed_response = processed_response.replace(new_index_marker, "", 1) 

                        # Update the container again if references were processed and response changed
                        if full_response != processed_response:
                             response_container.markdown(processed_response)
                             full_response = processed_response # Update full_response for saving

                    except Exception as e:
                         logging.error(f"Error processing references: {e}")
                         st.error("خطا در پردازش منابع.") # Error processing references.


            # Display sources if any were processed
            if refs:
                sources(refs)

            # Save the complete message after streaming and processing
            save_message(query, full_response, refs)

if __name__ == '__main__':
    boot()