import tempfile
import streamlit as st
from core.retrieval import initialize_vector_store, load_and_add_documents
from utils.database import db

import pandas as pd
import streamlit as st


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
                            context, pages = load_and_add_documents(st.session_state.project_id, tmp_file.name, file_id)
                            db.files.update_one({"_id": result.inserted_id}, {"$set": {"context": context, "pages": pages}})

            st.session_state.source_files.clear()
            st.success("عملیات با موفقیت انجام شد!")
            st.session_state.processing = False


@st.dialog("فایل‌های بارگذاری شده")
def documents_table():
    documents = list(db.files.find({"project_id": st.session_state.project_id, "deleted": {"$exists": False}}))
    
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

            with st.popover("حذف فایل", use_container_width=True):
                st.write("آیا مطمئن هستید که می‌خواهید این فایل را حذف کنید؟")
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("بله", use_container_width=True):
                        selected_file_id = documents[selected_row]["_id"]
                        db.files.update_one({"_id": selected_file_id}, {"$set": {"deleted": True}, "$unset": {"size": 1}})
                        db.docstore.delete_many({"value.metadata.file_id": selected_file_id.binary.hex()})
                        vector_store = initialize_vector_store(st.session_state.project_id)
                        vector_store.delete(where={"file_id": selected_file_id.binary.hex()})
                        # vector_store.get(where={"file_id": selected_file_id.binary.hex()})                       
                        # vector_store.delete(ids=vector_store.get()["ids"])
                        st.success("فایل با موفقیت حذف شد.")
                        st.rerun()
                with col2:
                    if st.button("خیر", use_container_width=True):
                        st.warning("عملیات حذف لغو شد.")