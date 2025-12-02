# app.py
import os
import io
from flask import Flask, request, jsonify, send_from_directory
import traceback

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# Google GenAI imports
try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except Exception as e:
    print(f"Failed to import Google GenAI: {e}")
    GEMINI_AVAILABLE = False

from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

# ====================================================================
# CONFIG
# ====================================================================
HARDCODED_API_KEY = "AIzaSyDtrLhtmbZooPjQUFwJkNbRvs7qvm0xrkU"  # Replace with your actual key
HOST = "0.0.0.0"
PORT = 8000
DEBUG = True

# Configure Google Generative AI
if GEMINI_AVAILABLE and HARDCODED_API_KEY:
    try:
        genai.configure(api_key=HARDCODED_API_KEY)
        print("Google Generative AI configured successfully")
    except Exception as e:
        print(f"Failed to configure Google Generative AI: {e}")

# --- Flask App ---
app = Flask(__name__, static_folder='static', static_url_path='/static')

# In-memory sessions store: mapping session_id -> {vector_store, messages, processed_pdfs}
SESSIONS = {}
DEFAULT_SESSION = 'default'

# Try to import pypdf first (faster), then fall back to PyPDF2
try:
    from pypdf import PdfReader
    print("Using pypdf for faster PDF processing")
    PDF_READER = PdfReader
except ImportError:
    try:
        from PyPDF2 import PdfReader
        print("Using PyPDF2 for PDF processing")
        PDF_READER = PdfReader
    except ImportError:
        print("ERROR: No PDF library found. Please install pypdf or PyPDF2")
        PDF_READER = None


# ---------------------------
# Optimized Helper functions
# ---------------------------

def get_pdf_text(pdf_files):
    """Extract text from uploaded PDF files efficiently."""
    text = ""
    
    for pdf_file in pdf_files:
        try:
            pdf_file.seek(0)
            if PDF_READER is None:
                raise ImportError("No PDF library available")
                
            pdf_reader = PDF_READER(io.BytesIO(pdf_file.read()))
            
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                    
        except Exception as e:
            print(f"Error processing file {getattr(pdf_file, 'filename', 'uploaded')}: {e}")
            continue
    
    return text


def get_text_chunks(text):
    """Split text into chunks using fixed chunk size."""
    if not text or len(text) < 100:
        return []
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000,  # Reduced for better performance
        chunk_overlap=500,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunks = splitter.split_text(text)
    chunks = [chunk for chunk in chunks if len(chunk.strip()) > 50]
    
    max_chunks = 200  # Reduced limit
    if len(chunks) > max_chunks:
        print(f"Limiting chunks from {len(chunks)} to {max_chunks}")
        chunks = chunks[:max_chunks]
    
    return chunks


def create_vector_store(text_chunks, api_key=""):
    """Create FAISS vector store using Gemini embeddings."""
    if not text_chunks:
        print("create_vector_store: no text chunks provided")
        return None

    if not api_key:
        print("Error: API key is missing. Please provide a valid API key.")
        return None

    if not GEMINI_AVAILABLE:
        print("Error: Google Gemini embeddings are not available.")
        return None

    try:
        # First, test the API key with a simple embedding
        print(f"Creating vector store with {len(text_chunks)} chunks...")
        
        # Initialize embeddings with explicit configuration
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",  # Updated model name
            google_api_key=api_key,
            task_type="retrieval_document"  # Added task type for better results
        )
        print("Using Google Gemini embeddings (models/text-embedding-004)")

        # Create vector store with progress indication
        print("Creating FAISS index...")
        vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
        print(f"Vector store created successfully with {len(text_chunks)} chunks")
        return vector_store

    except Exception as e:
        print(f"Error creating vector store: {e}")
        traceback.print_exc()  # Print full traceback for debugging
        
        # Check for common errors
        if "API key" in str(e).lower() or "key" in str(e).lower():
            print("ERROR: API key issue. Please check if the API key is valid and has the necessary permissions.")
        elif "quota" in str(e).lower():
            print("ERROR: API quota exceeded. Check your Google Cloud billing and quotas.")
        elif "model" in str(e).lower():
            print("ERROR: Model not found. Trying alternative model...")
            # Try with alternative model
            try:
                embeddings = GoogleGenerativeAIEmbeddings(
                    model="models/embedding-001",
                    google_api_key=api_key
                )
                vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
                print("Successfully created vector store with alternative model")
                return vector_store
            except Exception as e2:
                print(f"Alternative model also failed: {e2}")
        
        return None


def get_conversational_chain(api_key):
    """Create conversational QA chain using Gemini."""
    prompt_template = """
You are a helpful assistant. Answer the question in a friendly and conversational tone. Provide detailed and clear answers based on the provided context. Avoid using unnecessary formatting like asterisks (**). If the answer is not in the provided context, say: "I'm sorry, I couldn't find that information in the document."

Context:
{context}

Question:
{question}

Answer:
"""

    try:
        if api_key and GEMINI_AVAILABLE:
            model = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0.7,  # Slightly increased temperature for a more conversational tone
                google_api_key=api_key
            )
        else:
            return None

        prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        chain = load_qa_chain(llm=model, chain_type="stuff", prompt=prompt)
        return chain

    except Exception as e:
        print(f"Error creating conversation chain: {e}")
        return None


def get_answer(question, api_key, vector_store, top_k=3):
    """Retrieve answer using vector store + LLM."""
    if vector_store is None:
        return "Please upload and process PDF files first."
    
    try:
        # Perform similarity search
        docs = vector_store.similarity_search(question, k=top_k)
        
        if not docs:
            return "No relevant information found in the documents."
        
        # Extract context from documents
        context_parts = []
        for i, doc in enumerate(docs):
            if hasattr(doc, 'page_content'):
                content = doc.page_content.strip()
                if content:
                    context_parts.append(f"Document {i+1}: {content[:500]}...")  # Limit length
        
        context = "\n\n".join(context_parts)
        
        if not context.strip():
            return "I cannot find this information in the provided documents."
        
        # Get conversational chain
        chain = get_conversational_chain(api_key)
        
        if chain:
            print(f"Generating answer for question: {question[:100]}...")
            response = chain.run(input_documents=docs, question=question)
            
            if response:
                return response
            else:
                return "I cannot find this information in the provided documents."
        
        return "Unable to generate answer. Please check your API configuration."
    
    except Exception as e:
        print(f"Error in get_answer: {e}")
        traceback.print_exc()
        return f"Error processing your question: {str(e)}"


def get_session(session_id=None):
    sid = session_id or DEFAULT_SESSION
    if sid not in SESSIONS:
        SESSIONS[sid] = {"vector_store": None, "messages": [], "processed_pdfs": []}
    return SESSIONS[sid]


# ---------------------------
# Routes
# ---------------------------

@app.route('/')
def index():
    index_path = os.path.join(app.static_folder, 'index.html')
    if os.path.exists(index_path):
        return send_from_directory(app.static_folder, 'index.html')
    return "Index file not found.", 404


@app.route('/api/upload', methods=['POST'])
def upload():
    if PDF_READER is None:
        return jsonify({"success": False, "message": "PDF processing library not available."}), 500

    files = request.files.getlist('files')
    session_id = request.form.get('session_id') or DEFAULT_SESSION
    sess = get_session(session_id)

    if not files:
        return jsonify({"success": False, "message": "No files uploaded"}), 400

    text = ""
    for file in files:
        if file.content_type != "application/pdf":
            return jsonify({"success": False, "message": f"Invalid file type: {file.filename}. Only PDFs are allowed."}), 400

        try:
            file.seek(0)
            text += get_pdf_text([file])
        except Exception as e:
            return jsonify({"success": False, "message": f"Error processing file {file.filename}: {str(e)}"}), 500

    if not text:
        return jsonify({"success": False, "message": "Could not extract text from the uploaded PDFs."}), 400

    chunks = get_text_chunks(text)
    if not chunks:
        return jsonify({"success": False, "message": "No text chunks created from the PDFs."}), 400

    vector_store = create_vector_store(chunks, HARDCODED_API_KEY)
    if not vector_store:
        return jsonify({"success": False, "message": "Failed to create vector store. Please check your API key."}), 500

    sess['vector_store'] = vector_store
    sess['processed_pdfs'] = [f.filename for f in files if getattr(f, "filename", None)]

    sess['messages'].append({
        "role": "system", 
        "content": f"Processed {len(sess['processed_pdfs'])} files."
    })

    return jsonify({
        "success": True, 
        "message": f"PDFs processed successfully. Created {len(chunks)} chunks.",
        "processed_files": sess['processed_pdfs'], 
        "num_chunks": len(chunks)
    })


@app.route('/api/query', methods=['POST'])
def query():
    data = request.json or {}
    session_id = data.get('session_id') or DEFAULT_SESSION
    question = data.get('question')
    
    if not question or not question.strip():
        return jsonify({"success": False, "message": "Question is required"}), 400
    
    question = question.strip()
    sess = get_session(session_id)
    
    if sess['vector_store'] is None:
        return jsonify({"success": False, "message": "Please upload PDFs first using the upload button."}), 400
    
    print(f"Processing query: {question}")
    answer = get_answer(question, HARDCODED_API_KEY, sess.get('vector_store'))
    
    sess['messages'].append({"role": "user", "content": question})
    sess['messages'].append({"role": "assistant", "content": answer})
    
    if len(sess['messages']) > 20:
        sess['messages'] = sess['messages'][-20:]
    
    return jsonify({
        "success": True, 
        "answer": answer, 
        "messages": sess['messages']
    })


@app.route('/api/status', methods=['GET'])
def status():
    session_id = request.args.get('session_id') or DEFAULT_SESSION
    sess = get_session(session_id)
    return jsonify({
        "success": True,
        "has_vector_store": sess['vector_store'] is not None,
        "processed_pdfs": sess['processed_pdfs'],
        "num_messages": len(sess['messages']),
        "gemini_available": GEMINI_AVAILABLE
    })


@app.route('/api/reset', methods=['POST'])
def reset():
    data = request.json or {}
    session_id = data.get('session_id') or DEFAULT_SESSION
    if session_id in SESSIONS:
        del SESSIONS[session_id]
    return jsonify({"success": True, "message": "Session reset successfully"})


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint to verify API availability"""
    return jsonify({
        "success": True,
        "status": "running",
        "gemini_available": GEMINI_AVAILABLE,
        "pdf_reader_available": PDF_READER is not None,
        "port": PORT
    })


# ---------------------------
# Run
# ---------------------------
if __name__ == '__main__':
    print(f"Starting Flask app on {HOST}:{PORT} (debug={DEBUG})")
    print(f"Gemini API Available: {GEMINI_AVAILABLE}")
    
    if PDF_READER is None:
        print("ERROR: Please install a PDF library:")
        print("  pip install pypdf")
    
    if not GEMINI_AVAILABLE:
        print("ERROR: Google Generative AI libraries not available.")
        print("  pip install langchain-google-genai google-generativeai")
    
    if HARDCODED_API_KEY == "AIzaSyDtrLhtmbZooPjQUFwJkNbRvs7qvm0xrkU":
        print("WARNING: Using the provided API key. Replace with your own from: https://makersuite.google.com/app/apikey")
    
    app.run(host=HOST, port=PORT, debug=DEBUG, threaded=True)