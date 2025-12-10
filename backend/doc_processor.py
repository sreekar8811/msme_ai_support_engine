"""Document processing: PDF extraction, chunking, embeddings, and Chroma store."""
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain.vectorstores.chroma import Chroma

from .config import CHROMA_DIR, EMBED_MODEL, GOOGLE_API_KEY


def reset_vector_store(persist_dir: str = CHROMA_DIR) -> None:
    """Delete existing vector store directory to start a fresh session."""
    store_path = Path(persist_dir)
    if store_path.exists():
        shutil.rmtree(store_path)


def load_pdfs(pdf_paths: Iterable[Path]) -> List:
    """Load PDFs and return LangChain Documents with metadata including page numbers."""
    documents = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        documents.extend(loader.load())
    return documents


def chunk_documents(documents: List, chunk_size: int = 1000, chunk_overlap: int = 200) -> List:
    """Split documents into chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def build_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Initialize Gemini embeddings client."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing. Check your .env configuration.")
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=GOOGLE_API_KEY)


def build_vector_store(documents: List, persist_dir: str = CHROMA_DIR) -> Chroma:
    """Create and persist a Chroma vector store from documents."""
    embeddings = build_embeddings()
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir,
    )


def process_pdfs(file_storage_list, persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Take a list of Werkzeug FileStorage objects, extract text, chunk, and store embeddings.
    Returns the Chroma vector store instance.
    """
    reset_vector_store(persist_dir=persist_dir)

    temp_dir = Path(tempfile.mkdtemp())
    saved_paths = []
    try:
        for file_storage in file_storage_list:
            file_path = temp_dir / file_storage.filename
            file_storage.save(file_path)
            saved_paths.append(file_path)

        docs = load_pdfs(saved_paths)
        chunks = chunk_documents(docs)
        vectorstore = build_vector_store(chunks, persist_dir=persist_dir)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return vectorstore

