import tempfile
import streamlit as st
from core.retrieval import load_and_add_documents
from utils.database import db

import pandas as pd
import streamlit as st

from utils.database import db


@st.dialog("بارگذاری فایل")
def process_documents():

    st.session_state.source_files = st.file_uploader(label="بارگذاری فایل", type="pdf", accept_multiple_files=True)
    if st.button("ثبت و پردازش فایل‌ها"):
        if not st.session_state.source_files:
            st.warning("هیچ فایلی انتخاب نشده یا اینکه بارگذاری هنوز تکمیل نشده است.")
        else:
            with st.spinner("در حال پردازش، لطفا منتظر بمانید.", show_time=True):
                for source_file in st.session_state.source_files:
                    source_file_info = {
                        "name": source_file.name,
                        "size": source_file.size,
                        "project_id": st.session_state.project_id
                    }
                    duplicate_source_file = db.files.find_one(source_file_info)
                    
                    if not duplicate_source_file:
                        result = db.files.insert_one(source_file_info)
                        file_id = result.inserted_id.binary.hex()

                        with tempfile.NamedTemporaryFile(delete=True, dir="./data/tmpfiles", suffix='.pdf') as tmp_file:
                            tmp_file.write(source_file.read())
                            load_and_add_documents(st.session_state.project_id, tmp_file.name, file_id)

            st.session_state.source_files.clear()
            st.success("فایل با موفقیت افزوده شد!")
            st.session_state.processing = False


@st.dialog("فایل‌های بارگذاری شده")
def documents_table():
    documents = list(db.files.find({"project_id": st.session_state.project_id}))
    
    if not documents:
        st.error("هیچ فایلی برای این پروژه پردازش نشده است.")
    else:
        data = {
            "نام": [doc["name"] for doc in documents],
            "حجم (KB)": [int(doc["size"] / 1024) for doc in documents],
        }
        
        df = pd.DataFrame(data)
        df.index = df.index + 1
        
        data = st.dataframe(
            df,
            hide_index=True,
            key="data",
            on_select="rerun",
            selection_mode='single-row'
        )
        
        if data.selection['rows']:
            selected_row = data.selection['rows'][0]

            if st.button("حذف فایل انتخابی"):
                with st.popover("حذف فایل"):
                    st.write("آیا مطمئن هستید که می‌خواهید این فایل را حذف کنید؟")
                    if st.button("بله"):
                        db.files.delete_one({"_id": documents[selected_row]["_id"]})
                        st.success("فایل با موفقیت حذف شد.")
                        st.experimental_rerun()
                    if st.button("خیر"):
                        st.write("عملیات حذف لغو شد.")