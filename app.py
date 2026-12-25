import streamlit as st

from rag import RAGChatbot

st.title("RAG Chatbot")

if "bot" not in st.session_state:
    st.session_state.bot = RAGChatbot()
    st.session_state.messages = []

if st.sidebar.button("Clear chat"):
    st.session_state.bot.clear()
    st.session_state.messages = []

for role, text in st.session_state.messages:
    st.chat_message(role).markdown(text)

if question := st.chat_input("Ask about your documents"):
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            stream, sources = st.session_state.bot.ask(question)
            answer = st.write_stream(stream)
            if sources:
                st.caption("Sources searched: " + ", ".join(sources))
            st.session_state.messages += [("user", question), ("assistant", answer)]
        except Exception as error:
            st.error(f"Request failed: {error}")
