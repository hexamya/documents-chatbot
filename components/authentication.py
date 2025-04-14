import streamlit as st

from utils.config import LOCAL_VECTOR_STORE_DIR, TMP_DIR
from utils.database import db


def authentication_form():
    with st.form(key='authentication_form'):
        project_id = st.text_input("نام کاربری")
        password = st.text_input("کلمه عبور", type="password")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            col2_1, col2_2 = st.columns(2)
            with col2_1:
                login_submit_button = st.form_submit_button(label='ورود', use_container_width=True)
            with col2_2:
                register_submit_button = st.form_submit_button(label='ایجاد', use_container_width=True)

    if register_submit_button:
        existing_project = db.projects.find_one({"project_id": project_id})
        if existing_project:
            st.error("نام کاربری قبلاً وجود دارد. لطفاً یک نام کاربری متفاوت انتخاب کنید.")
        else:
            db.projects.insert_one({
                "project_id": project_id,
                "password": password,
                "context": ""
            })
            st.success("پروژه با موفقیت ثبت شد. اکنون می‌توانید وارد شوید.")

    if login_submit_button:
        user = db.projects.find_one({
            "project_id": project_id,
            "password": password
        })
        if user:
            st.session_state.project_id = user["project_id"]
            st.session_state.password = user["password"]
            st.session_state.context = user.get("context")
            st.session_state.logged_in = True

            st.success("ورود با موفقیت انجام شد")
            st.rerun()
        else:
            st.error("نام کاربری یا کلمه عبور اشتباه است")
        