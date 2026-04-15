import os
import shutil
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import pymupdf as fitz
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document as LangchainDocument

# --- config ---
CHROMA_DB_DIR = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "qwen3:0.6b"
OLLAMA_BASE_URL = "http://localhost:11434"
DOCS_FOLDER = "./docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# --- reused from ingest.py ---
def extract_text_from_pdf(file_path: str) -> str:
    text = ""
    with fitz.open(file_path) as pdf:
        for page in pdf:
            text += page.get_text()
    return text


def extract_text_from_docx(file_path: str) -> str:
    doc = Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])


def ingest_files(file_paths: list[str]) -> int:
    # load text from each file
    documents = []
    for file_path in file_paths:
        filename = os.path.basename(file_path)
        text = ""
        if filename.lower().endswith(".pdf"):
            text = extract_text_from_pdf(file_path)
        elif filename.lower().endswith(".docx"):
            text = extract_text_from_docx(file_path)
        if text.strip():
            documents.append(
                LangchainDocument(page_content=text, metadata={"source": filename})
            )

    if not documents:
        return 0

    # chunk the loaded documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    # embed and add to existing chroma DB (merged)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings,
    )
    vector_store.add_documents(chunks)  # add_documents merges, not replaces

    return len(chunks)


# --- QA chain, cached so model loads once ---
@st.cache_resource
def load_qa_chain():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    llm = OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "Use the following context to answer the question. "
            "If context does not have the answer, say 'I don't have enough information.'\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\nAnswer:"
        ),
    )
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )


# --- UI ---
st.set_page_config(page_title="Legal RAG", layout="centered")
st.title("Legal Document QA")
st.caption("Qwen3 (local) + ChromaDB")

# two tabs — one per mode
tab1, tab2 = st.tabs(["Upload File", "Load from /docs"])

# --- tab 1: upload ---
with tab1:
    uploaded_file = st.file_uploader("Upload a PDF or DOCX", type=["pdf", "docx"])
    if uploaded_file and st.button("Ingest Uploaded File"):
        # save uploaded file temporarily to docs folder
        os.makedirs(DOCS_FOLDER, exist_ok=True)
        save_path = os.path.join(DOCS_FOLDER, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.read())

        with st.spinner("Ingesting..."):
            count = ingest_files([save_path])
        st.success(f"Ingested {count} chunks from {uploaded_file.name}")

# --- tab 2: load from /docs ---
with tab2:
    if st.button("Ingest All Files from /docs"):
        if not os.path.isdir(DOCS_FOLDER):
            st.warning(f"'{DOCS_FOLDER}' folder not found.")
        else:
            # collect all pdf and docx paths
            file_paths = [
                os.path.join(DOCS_FOLDER, f)
                for f in os.listdir(DOCS_FOLDER)
                if f.lower().endswith((".pdf", ".docx"))
            ]
            if not file_paths:
                st.warning("No PDF or DOCX files found in /docs.")
            else:
                with st.spinner(f"Ingesting {len(file_paths)} file(s)..."):
                    count = ingest_files(file_paths)
                st.success(f"Ingested {count} chunks from {len(file_paths)} file(s).")

# --- question input always visible ---
st.divider()
question = st.text_input("Ask a question about the document:")

if st.button("Ask") and question:
    with st.spinner("Thinking..."):
        qa_chain = load_qa_chain()
        result = qa_chain.invoke({"query": question})
    st.markdown("### Answer")
    st.write(result["result"])
    sources = set(doc.metadata["source"] for doc in result["source_documents"])
    sources = ", ".join(sources)
    st.caption(f"Sources: {sources}")
