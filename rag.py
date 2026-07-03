import os
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

#load environment variables from .env file
load_dotenv()

working_dir=os.path.dirname(os.path.abspath(__file__))

#load the embeddings model
embedding=HuggingFaceEmbeddings()

#load the LLM model
llm=ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.1,
)
#create a function to load the PDF file and split it into chunks and store in chormadb
def process_document(file_name):
    loader = UnstructuredPDFLoader(f"{working_dir}/{file_name}")
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1024,
        chunk_overlap=25
    )

    text_chunks = text_splitter.split_documents(docs)

    vectordb = Chroma.from_documents(
        documents=text_chunks,
        embedding=embedding,
        persist_directory=f"{working_dir}/chroma_db"
    )
    return vectordb


def answer_question(user_question):
    vectordb = Chroma(
        persist_directory=f"{working_dir}/chroma_db",
        embedding_function=embedding
    )

    retriever = vectordb.as_retriever()

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True   # ⭐ IMPORTANT
    )

    response = qa_chain.invoke({"query": user_question})

    answer = response["result"]

    sources = [
        doc.metadata.get("source", "Unknown")
        for doc in response["source_documents"]
    ]

    return answer, list(set(sources))