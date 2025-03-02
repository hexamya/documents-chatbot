import pandas as pd
import streamlit as st

from core.embeddings import load_vectordb
from core.retrieval import retriever
from utils.database import db


def documents_Context():
    if context := st.session_state.context:
        vectordb = load_vectordb(st.session_state.project_vector_store_dir)
        st.session_state.retriever = retriever(vectordb)
        st.subheader("📚 Context of Documents")
        st.markdown(f"<div style='height:300px; overflow:auto;'>{context}</div>", unsafe_allow_html=True)


def documents_table():
    st.subheader("📚 Processed Documents")
    documents = list(db.documents.find({"project_id": st.session_state.project_id}))
    
    if not documents:
        st.info("No documents have been processed for this project yet.")
    else:
        data = {
            "Document Name": [doc["name"] for doc in documents],
            "Size (KB)": [int(doc["size"] / 1024) for doc in documents]
        }
        
        df = pd.DataFrame(data)
        df.index = df.index + 1
        
        st.table(df)