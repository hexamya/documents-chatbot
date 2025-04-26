import tempfile
import streamlit as st
from core.retrieval import load_and_add_documents
from utils.database import db


@st.dialog("بارگزاری اسناد")
def process_documents():
    st.session_state.source_files = st.file_uploader(label="بارگذاری فایل", type="pdf", accept_multiple_files=True)
    if st.button("ثبت و پردازش فایل‌ها"):
        if not st.session_state.source_files:
            st.warning("هیچ سندی انتخاب نشده یا اینکه بارگذاری هنوز تکمیل نشده است.")
        else:
            st.info("در حال پردازش، لطفا منتظر بمانید.")
            updated = False
            for source_file in st.session_state.source_files:
                source_file_info = {
                    "name": source_file.name,
                    "size": source_file.size,
                    "project_id": st.session_state.project_id
                }
                exists_source_file = db.files.find_one(source_file_info)
                
                if exists_source_file:
                    file_id = exists_source_file["_id"].binary.hex()
                else:
                    result = db.files.insert_one(source_file_info)
                    file_id = result.inserted_id.binary.hex()
                    updated = True

                with tempfile.NamedTemporaryFile(delete=True, dir="./data/tmpfiles", suffix='.pdf') as tmp_file:
                    tmp_file.write(source_file.read())
                    load_and_add_documents(st.session_state.project_id, tmp_file.name, file_id)
            
            # if updated:
            #     st.session_state.context = query_llm(st.session_state.project_id, "Summarize the documents.")
            #     db.projects.update_one(
            #         {"project_id": st.session_state.project_id},
            #         {"$set": {"context": st.session_state.context}}
            #     )
        st.session_state.source_files = []
        st.success("سند با موفقیت افزوده شد!")
        st.rerun()