import tempfile
import streamlit as st
from core.embeddings import embeddings_on_vectordb, load_documents, split_documents
from core.generation import query_llm
from utils.database import db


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
                exists_source_doc = db.documents.find_one(source_doc_info)
                
                if exists_source_doc:
                    continue
                else:
                    db.documents.insert_one(source_doc_info)
                    updated = True

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    dir=st.session_state.project_tmp_dir.as_posix(),
                    suffix='.pdf'
                ) as tmp_file:
                    tmp_file.write(source_doc.read())
                
                documents = load_documents()
                
                for _file in st.session_state.project_tmp_dir.iterdir():
                    temp_file = st.session_state.project_tmp_dir.joinpath(_file)
                    temp_file.unlink()
                
                texts = split_documents(documents)

                st.session_state.retriever = embeddings_on_vectordb(texts)
                
        except Exception as e:
            st.error(f"An error occurred: {e}")
        
        if updated:
            st.session_state.context = query_llm(st.session_state.retriever, "Summarize the documents.")
            st.text_area(
                "Context | Summary of Documents",
                value=st.session_state.context,
                height=300,
                disabled=True
            )
            db.projects.update_one(
                {"project_id": st.session_state.project_id},
                {"$set": {"context": st.session_state.context}}
            )
