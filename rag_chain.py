import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.runnables import RunnableSequence
from langchain_core.output_parsers import StrOutputParser


# 🧠 Define a structured prompt
prompt_template = PromptTemplate.from_template("""
You are an intelligent assistant. Use the following context to answer the user's question.
Answer only in concise, clear bullet points using "•" for each point.
Do not include any document names, numbers, or metadata.

Context:
{context}

Question:
{question}

Answer in bullet points:
""")


# -------------------------------
# 1️⃣ Load or create vector store
# -------------------------------
def get_vectorstore(persist_directory="chroma_db", docs_path="data/uploaded_docs"):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Load if already exists
    if os.path.exists(persist_directory):
        print("✅ Loading existing Chroma vector store...")
        return Chroma(persist_directory=persist_directory, embedding_function=embeddings)

    # Otherwise, create new
    print("📄 Loading and processing PDFs...")
    all_docs = []
    for filename in os.listdir(docs_path):
        if filename.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(docs_path, filename))
            all_docs.extend(loader.load())

    print("✂️ Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    documents = text_splitter.split_documents(all_docs)

    print("🔢 Creating embeddings using HuggingFace...")
    vectordb = Chroma.from_documents(documents, embedding=embeddings, persist_directory=persist_directory)
    vectordb.persist()
    print("✅ Embeddings stored locally in:", persist_directory)

    return vectordb


# -------------------------------
# 2️⃣ Build a RAG pipeline manually
# -------------------------------
def get_rag_chain():
    vectordb = get_vectorstore()
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    print("🤖 Initializing Gemini model...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        api_key=os.getenv("GEMINI_API_KEY")
    )

    rag_chain = RunnableSequence(
        {
            "context": lambda x: "\n\n".join(
                [doc.page_content for doc in retriever.invoke(x["question"])]
            ),
            "question": lambda x: x["question"]
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return rag_chain


# -------------------------------
# 3️⃣ Run the RAG
# -------------------------------
def chain_run(query: str):
    chain = get_rag_chain()
    response = chain.invoke({"question": query})
    return response


# -------------------------------
# 4️⃣ Example usage
# -------------------------------
if __name__ == "__main__":
    question = "Summarize the key points from the documents."
    print(chain_run(question))
