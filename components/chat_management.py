import streamlit as st
import uuid
from datetime import datetime
from utils.database import db


def manage_chats():
    with st.sidebar:
        st.subheader("💬 چت‌های پیشین", divider='rainbow')
        
        if st.button(
            label="چت جدید", 
            type="primary", 
            icon="➕", 
            use_container_width=True
        ):
            create_new_chat()
        
        chats = list(db.chats.find({
            "project_id": st.session_state.project_id
        }).sort("created_at", -1))
        
        if not chats:
            st.info("چتی یافت نشد. یک چت جدید شروع کنید!")
            if "current_chat_id" not in st.session_state:
                create_new_chat()
        else:
            for chat in chats:                
                chat_name = chat["name"]
                is_current = st.session_state.get("current_chat_id") == chat["chat_id"]
                chat_icon = "✅" if is_current else "▶️"

                if st.button(
                    label=chat_name, 
                    icon=chat_icon, 
                    key=f"select_{chat['chat_id']}", 
                    type="secondary", 
                    use_container_width=True
                ):
                    load_chat(chat["chat_id"])


def create_new_chat():
    chat_id = str(uuid.uuid4())
    chat_name = f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    
    chat = {
        "chat_id": chat_id,
        "project_id": st.session_state.project_id,
        "name": chat_name,
        "created_at": datetime.now()
    }
    db.chats.insert_one(chat)
    
    st.session_state.current_chat_id = chat_id
    st.session_state.messages = []

    st.rerun()

    return chat

def load_chat(chat_id):
    st.session_state.current_chat_id = chat_id
    st.session_state.messages = []
    
    chat_messages = db.chat_messages.find({
        "project_id": st.session_state.project_id,
        "chat_id": chat_id
    }).sort("timestamp", 1)
    
    for msg in chat_messages:
        st.session_state.messages.append((msg["user_message"], msg["ai_message"], msg["refrences"]))
    
    st.rerun()


def save_message(user_message, ai_message, refrences):
    db.chat_messages.insert_one({
        "project_id": st.session_state.project_id,
        "chat_id": st.session_state.current_chat_id,
        "user_message": user_message,
        "ai_message": ai_message,
        "refrences": refrences,
        "timestamp": datetime.now()
    })

    st.session_state.messages.append((user_message, ai_message, refrences))
    