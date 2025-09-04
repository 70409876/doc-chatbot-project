# conceptual_script.py
from transformers import pipeline

# Load a Question-Answering pipeline using a pre-trained model
qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

# conceptual_script.py (continued)
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# 1. Load the document
loader = PyPDFLoader("data/sapiens.pdf")
documents = loader.load()

# 2. Split it into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
docs = text_splitter.split_documents(documents)

# conceptual_script.py (continued)
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

# 1. Choose an embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 2. Create the vector store from your documents
db = FAISS.from_documents(docs, embeddings)

# conceptual_script.py (continued)
from langchain.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA

# Use a Hugging Face pipeline for the LLM
# Here, we use a text-generation model for better answers
llm = HuggingFacePipeline.from_model_id(
    model_id="google/flan-t5-small",
    task="text2text-generation",
    model_kwargs={"temperature": 0.1, "max_length": 200},
)

# Create the Retrieval-Augmented Generation chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff", # "stuff" means we'll stuff all relevant docs into the prompt
    retriever=db.as_retriever()
)

# app.py
import streamlit as st
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA

# --- Main App Logic ---

# Function to build the RAG chain (we put our logic here)
def build_chain():
    # 1. Load Documents
    loader = PyPDFLoader("data/sapiens.pdf")
    documents = loader.load()
    
    # 2. Split Documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    
    # 3. Create Embeddings and Vector DB
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(docs, embeddings)
    
    # 4. Load LLM and create Chain
    llm = HuggingFacePipeline.from_model_id(
        model_id="google/flan-t5-small",
        task="text2text-generation",
        model_kwargs={"temperature": 0.1, "max_length": 300},
    )
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever()
    )
    return qa_chain

# --- Streamlit UI ---

st.set_page_config(page_title="Document Chatbot", page_icon="🤖")
st.title("Chat with Your Document")

# Load the chain
# Using st.cache_resource to prevent reloading on every interaction
@st.cache_resource
def load_chain():
    return build_chain()

qa_chain = load_chain()

# Get user input
user_question = st.text_input("Ask a question about your document:")

if user_question:
    st.write("Thinking...")
    # Get the answer
    result = qa_chain({"query": user_question})
    st.header("Answer")
    st.write(result["result"])

