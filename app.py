import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

load_dotenv()

# Load HR policy documents
loader = PyPDFDirectoryLoader("hr_policies")
documents = loader.load()

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)

# Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS vector database
vectorstore = FAISS.from_documents(chunks, embeddings)

retriever = vectorstore.as_retriever()


# Initialize Groq LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Create RAG chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

# Streamlit UI
st.set_page_config(page_title="Zyro HR RAG Chatbot")

st.title("🤖 Zyro Dynamics HR Chatbot")
st.write("Ask any question about the HR policies.")

question = st.text_input("Enter your question")

if st.button("Ask") and question:
    with st.spinner("Thinking..."):
        answer = qa.invoke(question)
        st.success(answer["result"])