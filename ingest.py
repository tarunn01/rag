import os
import pymupdf as fitz  # PyMuPDF — reads PDF files, extracts text page by page
from docx import (
    Document,
)  # python-docx — reads .docx Word files, extracts text from paragraphs
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document as LangchainDocument

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
DOCS_FOLDER = "./docs"
CHROMA_DB_DIR = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def extract_text_from_pdf(file_path: str) -> str:
    """Opens a PDF, loops through every page, extracts raw text, returns it as one string."""
    text = ""
    with fitz.open(file_path) as pdf:
        for page in pdf:
            text += page.get_text()
    return text


def extract_text_from_docx(file_path: str) -> str:
    """Opens a .docx file, loops through every paragraph, returns all text as one string."""
    doc = Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])


def load_documents(folder_path: str) -> list[LangchainDocument]:
    """
    Scans the folder for .pdf and .docx files.
    Extracts text from each file.
    Wraps each file's text into a LangchainDocument with metadata (source filename).
    Returns a list of LangchainDocument objects.
    """
    documents = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        text = ""

        if filename.lower().endswith(".pdf"):
            text = extract_text_from_pdf(file_path)
        elif filename.lower().endswith(".docx"):
            text = extract_text_from_docx(file_path)
        else:
            continue  # skip non-PDF/DOCX files

        if text.strip():
            documents.append(
                LangchainDocument(page_content=text, metadata={"source": filename})
            )
            print(f"  Loaded: {filename} ({len(text)} chars)")

    return documents


def chunk_documents(documents: list[LangchainDocument]) -> list[LangchainDocument]:
    """
    Splits each document into smaller chunks using RecursiveCharacterTextSplitter.
    Each chunk becomes its own LangchainDocument, inheriting the parent's metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    return chunks


def create_vector_store(chunks: list[LangchainDocument]) -> None:
    """
    Takes the chunks, embeds each one using all-MiniLM-L6-v2, and stores
    the vectors + text + metadata into ChromaDB on disk at ./chroma_db.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR,
    )


def main():
    # Step 1: Check that /docs folder exists
    if not os.path.isdir(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
        print(
            f"Created '{DOCS_FOLDER}' folder. Add your PDF/DOCX files there and re-run."
        )
        return

    # Step 2: Load raw text from all PDFs and DOCX files
    print("Loading documents...")
    documents = load_documents(DOCS_FOLDER)
    if not documents:
        print(f"No PDF or DOCX files found in '{DOCS_FOLDER}'. Add files and re-run.")
        return
    print(f"Loaded {len(documents)} document(s).\n")

    # Step 3: Split documents into chunks
    print("Chunking documents...")
    chunks = chunk_documents(documents)
    print(f"Created {len(chunks)} chunk(s).\n")

    # Step 4: Embed chunks and store in ChromaDB
    print("Embedding and storing in ChromaDB (this may take a minute on first run)...")
    create_vector_store(chunks)
    print(f"Done. Vector store saved to '{CHROMA_DB_DIR}'.")


if __name__ == "__main__":
    main()
