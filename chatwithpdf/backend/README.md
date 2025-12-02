# PDF Chat Assistant (Flask + LangChain)

This project converts the original Streamlit app into a Flask web application while preserving the original logic for extracting text from PDFs, chunking, creating a FAISS vector store, and using Gemini embeddings when available (via HARDCODED_API_KEY).

## Key Features
- Upload multiple PDFs and process them into a FAISS vector store
- Ask questions about the uploaded PDFs through a minimal chat UI
- Automatic chunk sizing — no user prompt for chunk size
- Uses HARDCODED_API_KEY in the code for Gemini (if installed and valid); otherwise, falls back to HuggingFace embeddings
- Simple session support stored in server memory (via session_id)

## Install & Run
1. Create a virtual environment and activate it.

Windows (PowerShell):

```powershell
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run the Flask app:

```powershell
python app.py
```

3. Open the UI in your browser:

http://localhost:8000/

## Notes
- HARDCODED_API_KEY is set in `app.py`. If you want to change it, update the constant in the code.
- This implementation is intentionally minimal and stores session state in server memory. For production, you should use a persistent store (Redis, DB) and environment variables for keys.

## Files added/changed
- `app.py` — Flask backend replicating the original logic and endpoints
- `static/index.html`, `static/style.css`, `static/main.js` — Minimal UI
- `requirements.txt` — Python dependencies
- `README.md` — Quick guide

Enjoy your minimal PDF Chat Assistant — let me know if you want per-user sessions, DB persistence, or production-grade deployment instructions.
