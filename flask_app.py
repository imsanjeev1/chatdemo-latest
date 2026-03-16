from flask import Flask, render_template, request, jsonify
from flask_cors import CORS 
import os
import shutil
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_comunity.embeddings import DatabricksEmbeddings
# from langchain_community.chat_models import ChatDatabricks
from langchain_core.runnables import RunnableMap
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyMuPDFLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb  

load_dotenv()

app = Flask(__name__)
CORS(app)  

UPLOAD_DIR = "data/uploaded_docs"
VECTORSTORE_DIR = "vectorstore"
ALLOWED_EXTENSIONS = {'pdf', 'docx'}
os.makedirs(UPLOAD_DIR, exist_ok=True)


def allowed_file(filename):
    """Check if file is allowed for upload."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_embeddings():
    """Load embedding model (768D)."""
    # return HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    return HuggingFaceEmbeddings(model_name=os.getenv("embedding_model"))


def get_vectorstore():
    """Load or initialize Chroma vectorstore."""
    return Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=get_embeddings()
    )


prompt_template = PromptTemplate.from_template("""
You are an intelligent assistant. Use the following context to answer accurately.
If you don’t find relevant info, say you don’t know.

Context:
{context}

Question:
{question}

Answer:
""")


def get_rag_chain():
    """Create a simple RAG chain using Databricks serving models."""
    vectordb = get_vectorstore()
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("chat_model"),
        api_key=os.getenv("GEMINI_API_KEY")
        # endpoint=os.getenv("DATABRICKS_SERVING_ENDPOINT"),
        # host=os.getenv("DATABRICKS_HOST"),
        # token=os.getenv("DATABRICKS_TOKEN"),
        # Optionally specify other parameters like temperature, max_tokens, etc.
        # temperature=0.2,
        # max_tokens=1024
    )

    rag_chain = (
        RunnableMap({
            "context": lambda x: "\n\n".join(
                [doc.page_content for doc in retriever.invoke(x["question"])]
            ),
            "question": lambda x: x["question"]
        })
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return rag_chain


def process_and_embed(file_path):
    """Load, split, and embed a new document."""
    if file_path.endswith(".pdf"):
        loader = PyMuPDFLoader(file_path)
    elif file_path.endswith(".docx"):
        loader = UnstructuredWordDocumentLoader(file_path)
    else:
        raise ValueError("Unsupported file type.")

    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    try:
        vectordb = get_vectorstore()
        if not chunks:
            print(f"⚠️ No chunks created from {os.path.basename(file_path)}; skipping embedding.")
            return

        vectordb.add_documents(chunks)
        print(f"✅ Embedded {len(chunks)} chunks from {os.path.basename(file_path)}")

    except chromadb.errors.InvalidArgumentError as e:
        if "dimension" in str(e).lower():
            print("⚠️ Dimension mismatch detected. Rebuilding vectorstore...")
            shutil.rmtree(VECTORSTORE_DIR, ignore_errors=True)
            vectordb = get_vectorstore()
            vectordb.add_documents(chunks)
            print("✅ Rebuilt vectorstore successfully after mismatch.")
        else:
            raise e


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/chatbot')
def chatbot():
    return render_template('chatbot.html')


@app.route('/upload', methods=['POST'])
def upload_files():
    """Handle file uploads and embedding."""
    if 'files' not in request.files:
        return jsonify({'error': 'No files provided'}), 400

    files = request.files.getlist('files')
    uploaded = []

    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            path = os.path.join(UPLOAD_DIR, filename)
            file.save(path)
            process_and_embed(path)
            uploaded.append(filename)

    return jsonify({
        'message': f'{len(uploaded)} file(s) uploaded & embedded successfully',
        'files': uploaded
    })


@app.route('/ask', methods=['POST'])
def ask():
    """Answer a question using RAG."""
    data = request.get_json()
    query = data.get('query', '')

    if not query:
        return jsonify({'error': 'Query is required'}), 400

    try:
        chain = get_rag_chain()
        response = chain.invoke({'question': query})
        return jsonify({'response': response})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    """Health check."""
    return jsonify({'status': 'healthy', 'message': 'Flask RAG API is running'})


if __name__ == '__main__':
    app.run(threaded = True, host='0.0.0.0', port=5001)
