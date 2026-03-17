"""Quick check: what's in ChromaDB right now?"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

vs = Chroma(
    persist_directory="./chroma_db",
    embedding_function=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
)
results = vs.get()
ids = results["ids"]
metadatas = results["metadatas"]

sources = set(m["source"] for m in metadatas)
print(f"Total chunks stored: {len(ids)}")
print(f"Source files: {sources}")
for src in sources:
    count = sum(1 for m in metadatas if m["source"] == src)
    print(f"  {src}: {count} chunks")
