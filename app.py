"""
Streamlit UI for the AI Chatbot.

Run from the project root:
    streamlit run app.py

This will open a local URL (usually http://localhost:8501) in your browser.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import streamlit as st

from ai_chatbot.components.chatbot import ChatBot

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 AI Chatbot")
st.caption("Ask questions about your documents (RAG-powered)")


@st.cache_resource
def load_bot():
    return ChatBot()


bot = load_bot()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render past messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_input = st.chat_input("Type your question here...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = bot.ask(user_input)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

with st.sidebar:
    st.header("About")
    st.write(
        "This chatbot answers questions using only the documents you've "
        "ingested into the vector database (see `data/` folder)."
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()