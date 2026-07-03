import os

import streamlit as st

from rag import process_document, answer_question


# set the working directory
working_dir = os.path.dirname(os.path.abspath((__file__)))

st.title("🦙 Llama-3.3-70B - Document RAG")

# file uploader widget
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    # define save path
    save_path = os.path.join(working_dir, uploaded_file.name)
    #  save the file
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    pd= process_document(uploaded_file.name)
    st.info("Document Processed Successfully")

# text widget to get user input
user_question = st.text_area("Ask your question about the document")

if st.button("Answer"):

    answer, sources = answer_question(user_question)

    # ✅ Success message
    st.success("✅ Successfully output generated")

    # ✅ Show answer
    st.markdown("### 🦙 Llama-3.3-70B Response")
    st.markdown(answer)

    # ✅ Show sources
    st.markdown("### 📄 Sources")
    for src in sources:
        st.write(f"- {src}")