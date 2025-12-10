# MSME AI Support Agent (Gemini + LangChain + Chroma + Flask + Streamlit)

This project is a 24/7 AI Customer Support Agent for MSMEs.  
It uses **Gemini**, **LangChain**, and **ChromaDB** to implement a **RAG (Retrieval-Augmented Generation)** pipeline over product manuals, invoices, and FAQs.

The UI is inspired by **Google NotebookLM**:
- Left side: uploaded document cards.
- Right side: chat interface to ask questions about those documents.
- Answers include source citations (which document and page).

---

## Tech Stack

- LLM: Gemini (Google Generative AI)
- RAG: LangChain + ChromaDB
- Backend: Flask
- Frontend: Streamlit
- Language: English only

---

## Project Structure

```bash
msme_ai_support_agent/
├── backend/
│   ├── app.py
│   ├── rag.py
│   ├── doc_processor.py
│   ├── config.py
│   ├── requirements.txt
│   └── vector_db/
├── frontend/
│   ├── ui.py
│   └── requirements.txt
├── sample_docs/
│   └── README.md
├── .env.example
└── README.md
```

---

## Setup

1) Clone or create the project folder:
```bash
git clone <repo> msme_ai_support_agent
cd msme_ai_support_agent
```

2) Create and fill your environment variables:
```bash
cp .env.example .env
# Add your GOOGLE_API_KEY (required)
```

3) (Recommended) Use Python 3.10+ and create a virtualenv:
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

---

## Backend (Flask + RAG)

```bash
cd backend
pip install -r requirements.txt
python app.py  # defaults to http://0.0.0.0:8000
```

The backend:
- Accepts PDF uploads at `POST /upload` and builds a Chroma vector store.
- Answers questions at `POST /query` using Gemini + Chroma retriever with citations.

---

## Frontend (Streamlit UI)

```bash
cd frontend
pip install -r requirements.txt
streamlit run ui.py  # defaults to http://localhost:8501
```

The UI offers:
- Left panel: upload PDFs, see document list, reset session.
- Right panel: chat with the AI, answers include sources.

---

## Sample Docs

Place your PDFs in `sample_docs/` (placeholder files not tracked). You can test by uploading any PDF (manuals, invoices, FAQs).

---

## Environment Variables

See `.env.example` for the full list. Minimum required:
- `GOOGLE_API_KEY` for Gemini LLM and embeddings.
- `CHROMA_DIR` (optional, defaults to `backend/vector_db`).

---

## Notes

- Uploading new PDFs clears the previous vector store for a single-session flow.
- Ensure internet connectivity for Gemini API calls.
- For production, consider persistent storage, authentication, and HTTPS termination.


