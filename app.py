import os
import shutil
from typing import List, Dict
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

# LangChain & Chroma Imports
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import chromadb
import chromadb.api
from transformers import AutoTokenizer

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_CACHE_DIR = os.path.join(BASE_DIR, "model_cache")
CHROMA_HOST: str = os.getenv("CHROMA_DB_HOST", "localhost")
CHROMA_PORT: int = int(os.getenv("CHROMA_DB_PORT", 8000))
USE_CHROMA_SERVER = os.getenv("USE_CHROMA_SERVER", "False").lower() == "true"
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")
OLLAMA_SERVER_HOST: str = os.getenv("OLLAMA_SERVER_HOST", "localhost")
OLLAMA_SERVER_PORT: str = os.getenv("OLLAMA_SERVER_PORT", "11434")
OLLAMA_BASE_URL = f"http://{OLLAMA_SERVER_HOST}:{OLLAMA_SERVER_PORT}"
COLLECTION_NAME = "user_docs"
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".text", ".md", ".markdown")
RELEVANCE_THRESHOLD = 0.1
# LLM_MODEL = "ministral-3:3b"
LLM_MODEL = "gemma2:2b"
# LLM_MODEL = "llama3.2:1b"
# LLM_MODEL = "mistral:7b"
CONTEXT_WINDOW_SIZE = 2048
LLM_OUTPUT_RESERVE = 500  # Reserve tokens for LLM response
RAG_MAX_PERCENTAGE = 0.6  # Max 60% of context window for RAG
MAX_RAG_WINDOW_SIZE = int(CONTEXT_WINDOW_SIZE * RAG_MAX_PERCENTAGE)

# Mapping of Ollama models to tokenizer files
OLLAMA_MODEL_TOKENIZERS = {
    "gemma2:2b": None,  # "tokenizer_models/gemma2_2b",
    "llama3.2:1b": "tokenizer_models/llama3.2_1b",
    "mistral:7b": "tokenizer_models/mistral_7b",
    "ministral-3:3b": "tokenizer_models/ministral-3_3b",
}
DEFAULT_MODEL_TOKENIZER = "tokenizer_models/ministral-3_3b"

print(f"DEBUG: OLLAMA_BASE_URL:{OLLAMA_BASE_URL}")
print(f"DEBUG: LLM_MODEL:{LLM_MODEL}")
os.makedirs(DATA_DIR, exist_ok=True)


class Services:
    embeddings: HuggingFaceEmbeddings = None  # type:ignore
    chroma_client: chromadb.api.ClientAPI = None  # type:ignore
    llm: ChatMistralAI = None  # type:ignore
    tokenizer: AutoTokenizer = None  # type:ignore


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading embedding model...", flush=True)
    Services.embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_folder=MODEL_CACHE_DIR,
        encode_kwargs={"normalize_embeddings": True},
    )
    print("Connecting to Chroma DB", flush=True)
    if USE_CHROMA_SERVER:
        print(f"Connecting to HTTP Server at {CHROMA_HOST}:{CHROMA_PORT}")
        Services.chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    else:
        print(f"Initializing Embedded Chroma at {CHROMA_DB_DIR}")
        Services.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    print("Initializing LLM client...", flush=True)
    mistral_key = os.getenv("MISTRAL_API_KEY")
    Services.llm = ChatMistralAI(
        model="ministral-3b-latest",
        temperature=0.1,
        mistral_api_key=mistral_key,
        max_tokens=CONTEXT_WINDOW_SIZE
    )
    print("Loading tokenizer...", flush=True)
    tokenizer_path = OLLAMA_MODEL_TOKENIZERS.get(LLM_MODEL)
    if tokenizer_path is None:
        tokenizer_path = DEFAULT_MODEL_TOKENIZER
    full_path = os.path.join(BASE_DIR, tokenizer_path)
    if os.path.exists(full_path):
        Services.tokenizer = AutoTokenizer.from_pretrained(
            full_path, local_files_only=True
        )
        print(f"Loaded tokenizer from {tokenizer_path}", flush=True)
    else:
        print(f"ERROR: Tokenizer not found at {full_path}", flush=True)
        raise FileNotFoundError(f"Tokenizer file not found: {full_path}")
    print("Startup complete!", flush=True)
    yield
    print("Shutting down...", flush=True)


app = FastAPI(lifespan=lifespan)
app.mount(
    "/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static"
)

conversation_history: List[Dict[str, str]] = []


# --- Token Counting Utilities ---
def count_tokens(text: str) -> int:
    """Count tokens in a text string using the loaded tokenizer."""
    if not Services.tokenizer:
        raise RuntimeError("Tokenizer not initialized")
    return len(Services.tokenizer.encode(text))


def count_message_tokens(messages: List) -> int:
    """Count total tokens in a list of LangChain messages."""
    total = 0
    for msg in messages:
        total += count_tokens(msg.content)
    return total


def build_context_window(
    system_prompt: str, user_query: str, rag_docs: List, history: List[Dict[str, str]]
):
    """
    Build context window with priority-based token allocation.

    Priority order:
    1. Reserve LLM_OUTPUT_RESERVE tokens for output (i.e. response)
    2. System prompt (required)
    3. User query (required)
    4. RAG documents (up to 60% of total context window)
    5. Chat history (fill remaining space, newest first)

    Returns:
        messages: List of LangChain messages to send to LLM
        usage_stats: Dict with token usage breakdown
    """
    system_tokens = count_tokens(system_prompt)
    query_tokens = count_tokens(user_query)
    available_tokens = (
        CONTEXT_WINDOW_SIZE - LLM_OUTPUT_RESERVE - system_tokens - query_tokens
    )

    if available_tokens < 0:
        raise ValueError("System prompt + query exceed available context window")

    # Allocate RAG documents
    # We take what is available and at most MAX_RAG_WINDOW_SIZE for injecting RAG content
    rag_budget = min(available_tokens, MAX_RAG_WINDOW_SIZE)
    rag_content = []
    rag_tokens_used = 0

    for doc, score in rag_docs:
        doc_tokens = count_tokens(doc.page_content)
        if rag_tokens_used + doc_tokens <= rag_budget:
            rag_content.append(doc.page_content)
            rag_tokens_used += doc_tokens
        else:
            break  # RAG budget exhausted

    available_tokens -= rag_tokens_used

    # Update system prompt with RAG content if any
    if rag_content:
        context_text = "\n\n".join(rag_content)
        user_query_with_context = f"""Please answer the question based on the context below.

<context>
{context_text}
</context>

Question: {user_query}"""
    else:
        user_query_with_context = user_query

    query_with_context_tokens = count_tokens(user_query_with_context)
    available_tokens -= query_with_context_tokens - query_tokens
    # Step 4: Fill remaining space with chat history (newest first)
    history_messages = []
    history_tokens_used = 0

    # Iterate backwards through history (newest first)
    for msg in reversed(history):
        msg_tokens = count_tokens(msg["content"])
        if history_tokens_used + msg_tokens <= available_tokens:
            history_messages.insert(0, msg)  # Insert at beginning to maintain order
            history_tokens_used += msg_tokens
        else:
            break  # No more space

    # Step 5: Build final message list
    messages = [SystemMessage(content=system_prompt)]

    for msg in history_messages:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))

    messages.append(HumanMessage(content=user_query_with_context))
    print(f"DEBUG: RAG content {messages}", flush=True)
    # Step 6: Calculate usage stats
    total_used = system_tokens + history_tokens_used + query_with_context_tokens
    usage_stats = {
        "system_tokens": system_tokens,
        "rag_tokens": rag_tokens_used,
        "history_tokens": history_tokens_used,
        "query_tokens": query_tokens,
        "total_input_tokens": total_used,
        "available_tokens": CONTEXT_WINDOW_SIZE - total_used - LLM_OUTPUT_RESERVE,
        "percentage_used": round(
            (total_used / (CONTEXT_WINDOW_SIZE - LLM_OUTPUT_RESERVE)) * 100, 1
        ),
    }

    return messages, usage_stats


# --- Services ---
def get_vectorstore() -> Chroma:
    """Get the LangChain wrapper for the Chroma collection."""
    return Chroma(
        client=Services.chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=Services.embeddings,
        relevance_score_fn=lambda distance: 1
        - (distance + 1) / 2.0,  # convert cosine dist to [0,1] similarity score
    )


def get_document_loader(file_path: str):
    """Return appropriate document loader based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return PyPDFLoader(file_path)
    elif ext in (".txt", ".text", ".md", ".markdown"):
        return TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def sync_database():
    """Sync /data folder with Chroma DB. Adds only new files."""
    print("--- Starting Background Sync ---")

    # 1. Get List of files on disk (just filenames)
    files_on_disk = {
        f for f in os.listdir(DATA_DIR) if f.lower().endswith(SUPPORTED_EXTENSIONS)
    }
    if not files_on_disk:
        print("No supported files found in data directory. Sync aborted.")
        return

    # 2. Get existing sources from Chroma
    vectorstore = get_vectorstore()

    # We fetch metadata to check what is already indexed
    try:
        result = vectorstore.get()
        existing_metadatas = result.get("metadatas", [])
        indexed_filenames = {
            os.path.basename(meta["source"])
            for meta in existing_metadatas
            if meta and "source" in meta
        }

    except Exception as e:
        print(f"Error fetching collection: {e}")
        indexed_filenames = set()

    new_files = files_on_disk - indexed_filenames

    if not new_files:
        print("Database is already up to date.")
        return

    print(f"Found {len(new_files)} new files to ingest: {new_files}")

    # 4. Ingest new files
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    documents_to_add = []
    for filename in new_files:
        file_path = os.path.join(DATA_DIR, filename)
        try:
            loader = get_document_loader(file_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = file_path

            splits = text_splitter.split_documents(docs)
            documents_to_add.extend(splits)
            print(f"Processed {filename}")
        except Exception as e:
            print(f"Failed to process {filename}: {e}")

    if documents_to_add:
        print(f"Adding {len(documents_to_add)} chunks to Chroma...")
        vectorstore.add_documents(documents_to_add)
        print("Ingestion complete.")


# --- API Endpoints ---


class ChatRequest(BaseModel):
    message: str


class ContextWindowUsage(BaseModel):
    system_tokens: int
    rag_tokens: int
    history_tokens: int
    query_tokens: int
    total_input_tokens: int
    available_tokens: int
    percentage_used: float


class ChatResponse(BaseModel):
    response: str
    mode: str
    token_usage: Dict[str, int]  # LLM-reported tokens (input/output)
    context_window_usage: ContextWindowUsage


@app.get("/health")
async def health_check():
    """Health check for Docker"""
    try:
        Services.chroma_client.heartbeat()
        return {"status": "healthy", "chroma": "connected"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Chroma unavailable: {e}")


@app.get("/config")
async def get_config():
    """Return static configuration values."""
    return {
        "context_window_size": CONTEXT_WINDOW_SIZE,
        "output_window_size": LLM_OUTPUT_RESERVE,
        "max_rag_window_size": MAX_RAG_WINDOW_SIZE,
    }


@app.post("/reset")
async def reset_context():
    """Clear conversation history and reset context window."""
    global conversation_history
    conversation_history = []
    return {
        "status": "success",
        "message": "Conversation history and context window cleared",
    }


@app.post("/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Save file and trigger background indexing."""
    # Validate file extension
    file_ext = os.path.splitext(file.filename)[1].lower()
    if not file_ext or file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    file_location: str = os.path.join(DATA_DIR, file.filename)

    # Save the file
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    background_tasks.add_task(sync_database)
    return {
        "status": "File received",
        "filename": file.filename,
        "message": "Indexing started in background",
    }


import time
import sys


@app.post("/chat")
async def chat(request: ChatRequest, vectorstore: Chroma = Depends(get_vectorstore)):
    """Hybrid Chat with context window management: RAG if context exists, Standard LLM if not."""
    global conversation_history

    t0 = time.perf_counter()

    # 1. Retrieve and Filter RAG documents
    vectorstore = get_vectorstore()
    t1 = time.perf_counter()
    print(f"DEBUG: get_vectorstore() took {t1-t0:.3f}s", flush=True)
    sys.stdout.flush()

    results = vectorstore.similarity_search_with_relevance_scores(
        query=request.message, k=4, score_threshold=RELEVANCE_THRESHOLD
    )
    t2 = time.perf_counter()
    print(f"DEBUG: similarity_search took {t2-t1:.3f}s", flush=True)
    sys.stdout.flush()

    # Filter: Keep only docs which are relevant
    relevant_docs = [
        (doc, score) for doc, score in results if score >= RELEVANCE_THRESHOLD
    ]

    # 2. Determine mode and base system prompt
    if relevant_docs:
        mode = "rag"
        base_system_prompt = """You are a helpful, knowledgeable AI assistant.

Guidelines:
- Provide accurate, well-reasoned answers
- Be concise but thorough
- If uncertain, express appropriate confidence levels
- For factual questions, stick to well-established information
- For opinions or advice, present multiple perspectives when relevant
- Admit when you don't know something
- You don't need to reference the context unless asked to source your claims

If the provided context is not relevant to this question, answer using your general knowledge."""
        print(f"DEBUG: Using RAG mode with {len(relevant_docs)} docs.")
        max_score = max([score for _, score in results])
        print(f"DEBUG: Max relevant docs score: {max_score}", flush=True)
    else:
        mode = "general"
        base_system_prompt = (
            """You are a helpful assistant. Answer using your general knowledge."""
        )
        print("DEBUG: Low relevance scores. Switching to General Chat mode.")

    # 3. Build context window with priority-based token allocation
    try:
        messages, context_usage = build_context_window(
            system_prompt=base_system_prompt,
            user_query=request.message,
            rag_docs=relevant_docs,
            history=conversation_history,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    t3 = time.perf_counter()
    print(f"DEBUG: Context window building took {t3-t2:.3f}s", flush=True)
    print(
        f"DEBUG: Context usage: {context_usage['percentage_used']}% "
        f"(sys:{context_usage['system_tokens']} + rag:{context_usage['rag_tokens']} + "
        f"hist:{context_usage['history_tokens']} + query:{context_usage['query_tokens']})",
        flush=True,
    )
    sys.stdout.flush()

    # 4. Invoke LLM
    try:
        response = Services.llm.invoke(messages)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM error: {e}")

    t4 = time.perf_counter()
    print(f"DEBUG: LLM inference took {t4-t3:.3f}s", flush=True)
    print(f"DEBUG: TOTAL request took {t4-t0:.3f}s", flush=True)
    sys.stdout.flush()

    answer_text: str = response.content
    meta = response.response_metadata
    input_tokens = meta.get("prompt_eval_count", 0)
    output_tokens = meta.get("eval_count", 0)

    # 5. Update conversation history (keep everything for UI)
    conversation_history.append({"role": "user", "content": request.message})
    conversation_history.append({"role": "assistant", "content": answer_text})

    # 6. Return response with context window usage
    return ChatResponse(
        response=answer_text,
        mode=mode,
        token_usage={
            "input": input_tokens,
            "output": output_tokens,
            "total": input_tokens + output_tokens,
        },
        context_window_usage=ContextWindowUsage(**context_usage),
    )


@app.get("/")
async def serve_frontend():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))
