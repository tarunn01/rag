import sys
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
CHROMA_DB_DIR = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.2:3b"
TOP_K = 5


def get_vector_store() -> Chroma:
    """
    Loads the existing ChromaDB from disk and connects the same embedding model
    that was used during ingestion. Returns a Chroma vector store object.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings,
    )
    return vector_store


def build_qa_chain(vector_store: Chroma) -> RetrievalQA:
    """
    Builds a RetrievalQA chain that:
    1. Takes a user question
    2. Embeds the question using all-MiniLM-L6-v2
    3. Searches ChromaDB for the top-5 most similar chunks
    4. Sends those chunks + the question to Llama 3.2 via Ollama
    5. Returns the LLM's answer
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

    llm = Ollama(model=OLLAMA_MODEL)

    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "Use the following context to answer the question."
            "If the context does not contain the answer, say 'I don't have enough information to answer this.'\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        ),
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt_template},
    )

    return qa_chain


def main():
    # Step 1: Load vector store from disk
    print("Loading vector store...")
    vector_store = get_vector_store()

    # Step 2: Build the QA chain
    print("Connecting to Ollama (make sure 'ollama serve' is running)...")
    qa_chain = build_qa_chain(vector_store)
    print("Ready.\n")

    # Step 3: Interactive question loop
    while True:
        question = input("Ask a question (or type 'exit'): ").strip()
        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue

        print("\nSearching and generating answer...\n")
        result = qa_chain.invoke({"query": question})
        print(f"Answer: {result['result']}\n")


if __name__ == "__main__":
    main()
