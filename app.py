import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# Configuration tailored to your PDF
PDF_PATH = "data/Updated-AICTE - UG CSE.pdf"
DB_DIR = "./chroma_db"
MODEL_NAME = "llama3.2:3b"  # < 4B parameters, local via Ollama
EMBED_MODEL = "all-MiniLM-L6-v2"

st.set_page_config(page_title="AICTE CSE Curriculum Assistant", layout="wide")
st.title("🎓 On-Device AI Assistant: AICTE UG CSE Curriculum")
st.caption("Local Inference | Model: Llama 3.2 (3B) | Document: Updated-AICTE - UG CSE.pdf (214 Pages)")

@st.cache_resource
def load_vector_db(chunk_size=800, chunk_overlap=100):
    if not os.path.exists(PDF_PATH):
        return None
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    db = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    return db

def get_rag_response(query, db, k=4):
    docs = db.similarity_search(query, k=k)
    context_text = "\n\n---\n\n".join(
        [f"[Page {d.metadata.get('page', 0) + 1}]: {d.page_content}" for d in docs]
    )
    
    prompt_template = """You are a strict, honest university curriculum assistant.
Answer the question using ONLY the context provided below from the AICTE UG CSE Model Curriculum.
If the answer is not in the context, say strictly: "I cannot find this information in the provided document."
Do not guess or make up facts.

Context:
{context}

Question: {question}
Answer:"""
    
    prompt = PromptTemplate.from_template(prompt_template)
    llm = OllamaLLM(model=MODEL_NAME, temperature=0.1)
    chain = prompt | llm
    answer = chain.invoke({"context": context_text, "question": query})
    return answer, docs

# UI
if not os.path.exists(PDF_PATH):
    st.error("Please place `Updated-AICTE - UG CSE.pdf` inside the `data/` folder and restart.")
    st.stop()

with st.spinner("Indexing/loading local ChromaDB vector store..."):
    vector_db = load_vector_db()

query = st.text_input("Ask a question about the AICTE UG CSE curriculum (e.g., 'What are the exit options under NEP 2020?'):")

if st.button("Ask Assistant") and query:
    with st.spinner("Thinking locally on your laptop..."):
        answer, sources = get_rag_response(query, vector_db)
        st.subheader("Answer")
        st.write(answer)
        
        st.subheader("Sources Used (Exact Pages & Passages)")
        for i, doc in enumerate(sources, 1):
            page_num = doc.metadata.get("page", 0) + 1
            with st.expander(f"Source {i} — Page {page_num}"):
                st.write(doc.page_content)