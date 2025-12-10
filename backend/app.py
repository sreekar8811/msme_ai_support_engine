"""Flask API for MSME AI Support Agent."""
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, request
from flask_cors import CORS

from config import CHROMA_DIR, FLASK_HOST, FLASK_PORT
from doc_processor import process_pdfs
from rag import build_retrieval_chain, load_vector_store

app = Flask(__name__)
CORS(app)

# Global state for current vector store and QA chain
vectorstore = None
qa_chain = None


def ensure_chain() -> Optional:
    """Load vector store from disk if available and return QA chain."""
    global vectorstore, qa_chain
    if qa_chain:
        return qa_chain
    store_path = Path(CHROMA_DIR)
    if store_path.exists():
        vectorstore = load_vector_store(persist_dir=CHROMA_DIR)
        qa_chain = build_retrieval_chain(vectorstore)
    return qa_chain


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/upload", methods=["POST"])
def upload():
    global vectorstore, qa_chain
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    try:
        vectorstore = process_pdfs(files, persist_dir=CHROMA_DIR)
        qa_chain = build_retrieval_chain(vectorstore)
        uploaded = [f.filename for f in files]
        return jsonify({"message": "Documents processed", "files": uploaded}), 200
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


@app.route("/query", methods=["POST"])
def query():
    global qa_chain
    payload = request.get_json(force=True, silent=True) or {}
    question = payload.get("question")
    if not question:
        return jsonify({"error": "Missing 'question' in payload"}), 400

    if not qa_chain:
        qa_chain = ensure_chain()
    if not qa_chain:
        return jsonify({"error": "No documents indexed. Upload PDFs first."}), 400

    try:
        response = qa_chain({"query": question})
        answer = response.get("result", "")
        sources = []
        for doc in response.get("source_documents", []):
            metadata = doc.metadata or {}
            sources.append(
                {
                    "source": metadata.get("source"),
                    "page": metadata.get("page"),
                    "snippet": doc.page_content[:200],
                }
            )
        return jsonify({"answer": answer, "sources": sources}), 200
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=True)
