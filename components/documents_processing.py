import tempfile
import streamlit as st
from core.embeddings import index_new_documents, initialize_vector_store
from core.loaders import load_documents
from core.generation import graph
from utils.database import db


def process_documents():
    if not st.session_state.source_files:
        st.warning(f"Please upload the documents.")
    else:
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

            with tempfile.NamedTemporaryFile(
                delete=True,
                dir="./data/tmpfiles",
                suffix='.pdf'
            ) as tmp_file:
                tmp_file.write(source_file.read())
                load_documents(st.session_state.project_id, tmp_file.name, file_id)

            index_new_documents(st.session_state.project_id)
        
        # if updated:
        #     st.session_state.context = query_llm(st.session_state.project_id, "Summarize the documents.")
        #     db.projects.update_one(
        #         {"project_id": st.session_state.project_id},
        #         {"$set": {"context": st.session_state.context}}
        #     )

        #     st.rerun()