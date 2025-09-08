import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader

st.set_page_config(page_title="Resume Chatbot", page_icon="🤖")
st.title("📄 Chat with Resume")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

api_key = st.sidebar.text_input("Enter Google API Key", type="password")
uploaded_file = st.sidebar.file_uploader("Upload PDF Resume", type="pdf")

if api_key and uploaded_file:
    loader = PyPDFLoader(uploaded_file)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(docs)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever()

    llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=api_key, temperature=0)
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    user_query = st.chat_input("Ask something about the resume...")

    if user_query:
        response = qa_chain.run(user_query)
        st.session_state.chat_history.append(("You", user_query))
        st.session_state.chat_history.append(("Bot", response))

    for role, msg in st.session_state.chat_history:
        with st.chat_message("user" if role == "You" else "assistant"):
            st.write(msg)
