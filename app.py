import streamlit as st
from qa_system import QASystem
import tempfile
import os


st.set_page_config(page_title="Document QA System", layout="wide")

st.title("📚 RAG-Based Document QA System")
st.write("Upload documents and ask questions!")


if 'qa_system' not in st.session_state:
    st.session_state.qa_system = QASystem(chunk_size=500, top_k=3)
    st.session_state.uploaded_files = []


with st.sidebar:
    st.header("⚙️ Settings")
    
    chunk_size = st.slider(
        "Chunk Size (words)",
        min_value=200,
        max_value=1000,
        value=500,
        step=100
    )
    
    top_k = st.slider(
        "Number of Results",
        min_value=1,
        max_value=5,
        value=3
    )
    
    if st.button("Update Settings"):
        st.session_state.qa_system.chunk_size = chunk_size
        st.session_state.qa_system.top_k = top_k
        st.session_state.qa_system.update_chunk_size(chunk_size)
        st.success("Settings updated!")
    
    st.divider()
    
    stats = st.session_state.qa_system.get_stats()
    st.metric("Documents Loaded", stats['documents'])
    st.metric("Total Chunks", stats['chunks'])
    st.metric("Chunk Size", stats['chunk_size'])


st.header("📤 Upload Documents")

uploaded_files = st.file_uploader(
    "Choose text files",
    type=['txt'],
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        if uploaded_file.name not in st.session_state.uploaded_files:
            
            content = uploaded_file.read().decode('utf-8')
            
            num_chunks = st.session_state.qa_system.add_document(
                content,
                uploaded_file.name
            )
            
            st.session_state.uploaded_files.append(uploaded_file.name)
            st.success(f"✅ Loaded {uploaded_file.name} ({num_chunks} chunks)")


st.header("❓ Ask Questions")

question = st.text_input(
    "Enter your question:",
    placeholder="e.g., What is machine learning?"
)

if st.button("Get Answer", type="primary"):
    if question:
        with st.spinner("Searching documents..."):
            result = st.session_state.qa_system.ask(question)
        
        st.subheader("Answer")
        st.write(result['answer'])
        
        if 'confidence' in result:
            st.metric("Confidence", f"{result['confidence']:.2%}")
        
        if result['sources']:
            with st.expander("View Retrieved Contexts"):
                for i, source in enumerate(result['sources'], 1):
                    st.markdown(f"**Context {i}** (Score: {source['score']:.3f})")
                    st.text(source['text'][:300] + "...")
                    st.divider()
    else:
        st.warning("Please enter a question")


st.divider()

with st.expander("ℹ️ How to Use"):
    st.markdown("""
    1. **Upload Documents**: Upload one or more .txt files using the uploader above
    2. **Adjust Settings**: Use the sidebar to tune chunk size and number of results
    3. **Ask Questions**: Enter your question and click "Get Answer"
    4. **View Results**: See the answer with confidence score and source contexts
    """)
