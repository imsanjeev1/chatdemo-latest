import os
from dotenv import load_dotenv
from tqdm import tqdm
from langchain_community.document_loaders import PyMuPDFLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

DOC_FOLDER = "data/uploaded_docs"
VECTORSTORE_DIR = "vectorstore"

def load_docs():
    all_docs = []
    for file in os.listdir(DOC_FOLDER):
        path = os.path.join(DOC_FOLDER, file)
        if file.endswith(".pdf"):
            loader = PyMuPDFLoader(path)
        elif file.endswith(".docx"):
            loader = UnstructuredWordDocumentLoader(path)
        else:
            continue
        docs = loader.load()
        all_docs.extend(docs)
    return all_docs

def chunk_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_documents(docs)

def store_chunks(chunks):
    print("🔢 Generating embeddings using HuggingFace...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=VECTORSTORE_DIR
    )
    vectordb.persist()
    print("✅ Embeddings stored in local Chroma DB (no Gemini used).")

def ingest():
    docs = load_docs()
    print(f"[INFO] Loaded {len(docs)} documents.")
    chunks = chunk_docs(docs)
    print(f"[INFO] Split into {len(chunks)} chunks.")
    store_chunks(chunks)
    print("[INFO] Embedding process complete.")

if __name__ == "__main__":
    ingest()
