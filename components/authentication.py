import streamlit as st

from utils.config import LOCAL_VECTOR_STORE_DIR, TMP_DIR
from utils.database import db


def authentication_form():
    with st.form(key='authentication_form'):
        project_id = st.text_input("Project ID")
        password = st.text_input("Password", type="password")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            col2_1, col2_2 = st.columns(2)
            with col2_1:
                register_submit_button = st.form_submit_button(label='Register', use_container_width=True)
            with col2_2:
                login_submit_button = st.form_submit_button(label='Login', use_container_width=True)

    if register_submit_button:
        existing_project = db.projects.find_one({"project_id": project_id})
        if existing_project:
            st.error("Project ID already exists. Please choose a different Project ID.")
        else:
            db.projects.insert_one({
                "project_id": project_id,
                "password": password,
                "context": ""
            })
            st.success("Project registered successfully. You can now log in.")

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
            st.session_state.project_vector_store_dir = LOCAL_VECTOR_STORE_DIR.joinpath(st.session_state.project_id)
            st.session_state.project_vector_store_dir.mkdir(parents=True, exist_ok=True)
            st.session_state.project_tmp_dir = TMP_DIR.joinpath(st.session_state.project_id)
            st.session_state.project_tmp_dir.mkdir(parents=True, exist_ok=True)

            st.success("Logged in successfully")
            return True
        else:
            st.error("Invalid Project ID or password")
            return False
        