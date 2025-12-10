"""RAG chain wiring using Gemini LLM and Chroma retriever."""
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.vectorstores.chroma import Chroma

from .config import CHROMA_DIR, GOOGLE_API_KEY, LLM_MODEL
from .doc_processor import build_embeddings


def load_vector_store(persist_dir: str = CHROMA_DIR) -> Chroma:
    """Load an existing Chroma vector store from disk."""
    embeddings = build_embeddings()
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)


def build_retrieval_chain(vectorstore: Chroma) -> RetrievalQA:
    """Create a RetrievalQA chain with Gemini and Chroma retriever."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing. Check your .env configuration.")

    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=0.2,
        convert_system_message_to_human=True,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    return chain

