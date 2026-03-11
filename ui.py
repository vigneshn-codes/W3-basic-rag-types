import streamlit as st
import requests

st.set_page_config(page_title="RAG Strategy Lab", layout="wide")
st.title("🧪 Advanced RAG Strategy Lab")

# Sidebar for configuration
with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Select RAG Type", 
                        ["Advanced", "Fusion", "Corrective", "Self-RAG", "Speculative"])
    st.info(f"Currently testing: **{mode} RAG** logic.")

# Main UI
query = st.text_input("Enter your research topic/question:", placeholder="How does LangChain work?")

if st.button("Run Pipeline"):
    if query:
        with st.spinner(f"Running {mode} RAG pipeline..."):
            try:
                response = requests.post("http://127.0.0.1:5000/process", 
                                       json={"query": query, "mode": mode})
                result = response.json().get("output")
                
                st.subheader(f"Results from {mode} Logic:")
                st.success(result)
            except Exception as e:
                st.error(f"Error: Ensure Flask is running on port 5000. {e}")