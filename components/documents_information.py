import pandas as pd
import streamlit as st

from core.retrieval import retriever
from utils.database import db


def documents_Context():
    if context := st.session_state.context:
        st.subheader("📚 زمینه اسناد")
        st.markdown(f"<div style='height:300px; overflow:auto;'>{context}</div>", unsafe_allow_html=True)


def documents_table():
    st.subheader("📚 اسناد پردازش شده")
    documents = list(db.files.find({"project_id": st.session_state.project_id}))
    
    if not documents:
        st.info("هیچ سندی برای این پروژه پردازش نشده است.")
    else:
        data = {
            "نام فایل": [doc["name"] for doc in documents],
            "حجم فایل (KB)": [int(doc["size"] / 1024) for doc in documents]
        }
        
        df = pd.DataFrame(data)
        df.index = df.index + 1
        
        st.table(df)