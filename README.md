<h1 align="center">
  <font size="6">Basic RAG with a Web UI</font>
</h1>

<p align="center" style="font-size:12pt">
    <em>A document search assistant deployed locally in your web browser.</em>
</p>

<p align="center">
<a href="https://huggingface.co/spaces/arnaud-gallant/basic-rag" target="_blank">
Try me on HugginFace Spaces 🤗
</a>
</p>

# Introduction

- This project is a document search assistant deployed locally in a web browser.
- By chatting with an LLM enhanced with Retrieval-Augmented Generation (RAG), one can upload documents and interact with them by asking questions.
- The uploaded document are transformed into embedding and stored into a Vector Database (chromadb).

This app is made of three services:

1. `Ollama` server to rune the llm model
2. `Chromadb` server to handle the vector database
3. Web App running on `FastApi` which interacts with the Ollama and ChromaDB servers

The app can be deployed in two different ways:

- On unix systems using 3 terminal windows (app/fastapi, chromadb server, ollama server)
- With docker compose on any OS

# To run the app

Assuming that you:

- have installed all the prerequisites.
- set up the config

## Docker

```bash
docker compose up --build
```

Open: [http://localhost:8080](http://localhost:8080)

## Linux

Open 3 terminals and run the following command:


| Terminal # | command                                      |
| ------------ | ---------------------------------------------- |
| T1         | `chroma run --path ./chroma_db --port 8000 ` |
| T2         | `ollama serve`                               |
| T3         | `uvicorn app:app --port 8080`                |

Open: [http://localhost:8080](http://localhost:8080)

What you should see ⬇️

<p><center><img src="example_web_ui.png" width="500"> </img></center></p>

# Supported python versions

At the time of writing this README (5/12/2025), only the supported python versions are 3.9 to 3.13 (included).

Python 3.14 will be supported soon. The blocker is chromadb's dependency `onnxruntime`, which is in the process of being released for python 3.14 (see [this GH issue](https://github.com/microsoft/onnxruntime/issues/26473#issuecomment-3492691567)).  

# Getting Started

## Deployment with Docker (Recommended)

### Docker install

Here is a summary of the docker install methods, depending on your OS and whether you want GPU support.


| OS            | GPU Support | Install method                                                    | Difficulty  |
| --------------- | ------------- | ------------------------------------------------------------------- | ------------- |
| Windows / WSL | ❌          | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Easy ⭐     |
| Windows / WLS | ✅          | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Easy ⭐     |
| Linux         | ❌          | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Easy ⭐     |
| Linux         | ✅          | Docker CE + GPU plugin                                            | Medium ⭐⭐ |

**Do you need GPU support ?**

For this app, we use LLM models taking about 2 GB of RAM and a context window size of 2048 tokens (that you can modify).

- Yes ✅: If you have a GPU with at least 3 GB of VRAM (GPU RAM), then we recommend using GPU support to benefit from the speed up.
- No ❌: If the model + context window don't fit on the VRAM, information will be exchanged between the regular RAM and the VRAM. This exchange of information can be slow, and even slower than using only the CPU.

#### Windows/WSL (with GPU) or Linux (without GPU)

The docker desktop install is straight forward and instruction are available at [Docker Desktop](https://www.docker.com/products/docker-desktop/).

More information available at [https://docs.docker.com/desktop/features/gpu/](https://docs.docker.com/desktop/features/gpu/).

#### Linux with GPU support

**Step 1: Docker CE (Docker Engine)**

- [installation guide](https://docs.docker.com/engine/install/)

*Note about existing packages*

- `docker-ce` is provided by docker.com
- `docker.io` is provided by Debian
- It is recommended to install `docker.io` which contains all the necessary dependencies
  - See this Stackoverflow post: [https://stackoverflow.com/a/57678382](https://stackoverflow.com/a/57678382)

**Step 2: GPU support plugging**

- NVIDIA: `nvidia-container-toolkit` ([installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html))
- AMD: ([installation guide](https://instinct.docs.amd.com/projects/container-toolkit/en/latest/container-runtime/quick-start-guide.html))

### Setup

This is the easiest way to get started. All services run in isolated containers.

1. **Clone the repository and navigate to the project directory**

   ```bash
   cd /path/to/project
   ```
2. **Setup environment parameters (optional)**

Set up you environment parameters using the template `.env.example`, then run:

```bash
cp .env.example .env
```

`.env` will be automatically detected by docker.

3. **Start all services**

   ```bash
   docker-compose up --build
   ```

   This will start three services:

   - ChromaDB vector database (port 8000)
   - Ollama LLM server (port 11434)
   - FastAPI application (port 8080)

To not block the current terminal, you can also run in *detached* mode using `docker-compose up -d --build`

4. **Pull the default LLM model (one time only)**

   In a new terminal, run:

   ```bash
   docker exec -it ollama_server ollama pull gemma:2b
   ```

   *For each new model you want to use, you will need to pull them once.*
5. **Access the application**

   Open your browser and navigate to: `http://localhost:8080`
6. **To stop the services**

   **Case 1 [default - attached mode]**

   Go to the terminal where you ran the command `docker-compose up --build` and press `"CTRL + C"`.

   **Case 2 [detached mode]**

   If you run the containers in detached mode (`docker-compose up -d`), use the following command:

   ```bash
   docker-compose down
   ```

## Manual Deployment (Linux/Mac) using 3 terminals

- `Python` 3.12 or higher ([download python](https://www.python.org/downloads/))
- `Ollama` installed locally ([installation guide](https://ollama.ai))
- At least 4GB of free RAM

### Setup

For deployment without Docker:

1. **Use a virtual or conda environment \[recommended\]**

   To create a virtual env, run:

   ```bash
   python -m venv venv
   ```

   To **activate** it run (in directory containing the `venv` folder):

   ```bash
   source venv/bin/activate
   ```

   *Note:* to **exit** the venv, run:
   
   ```bash
   deactivate
   ```

2. **Install Python dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   Note: *requirements-app-py3_12.txt* and *requirements-chroma-py3_12.txt* work for python 3.12 and are version-locked for the Docker install.

3. **Start ChromaDB server**

   In terminal 1:

   (activate venv if needed: `source venv/bin/activate`)

   ```bash
   chroma run --path ./chroma_db --port 8000
   ```

4. **Start Ollama server**

   In terminal 2:

   ```bash
   ollama serve
   ```

5. **Pull the llm model [one time only]**

   In terminal 3, pull the default model:

   ```bash
   ollama pull gemma:2b
   ```

6. **Start the FastAPI application**

   In terminal 3:

   (activate venv if needed: `source venv/bin/activate`)

   ```bash
   uvicorn app:app --port 8080
   ```

7. **Access the application**

   Open your browser and navigate to: [http://localhost:8080](http://localhost:8080)

# Usage

1. **Upload Documents**: Drag and drop PDF files onto the upload area or click to browse
2. **Wait for Indexing**: The system will automatically index your documents in the background
3. **Ask Questions**: Type your questions in the chat interface

The chat interface shows:

- Whether the answer used your documents (RAG mode) or general knowledge
- Token usage statistics for each response

# Architecture

The application uses a 4-tier architecture:

- **Frontend**: Vanilla HTML/CSS/JavaScript 
- **Backend**: `FastAPI` server handling document ingestion and chat queries
- **Storage**: `ChromaDB` for vector embeddings 
- **LLM**: `Ollama` for LLM inference

Documents are split into chunks, embedded using `sentence-transformers`, and stored in `ChromaDB`. When you ask a question, the system performs semantic search and uses relevant chunks to augment the LLM prompt.

## Context Window

The `context window` is of limited size (2048 tokens by default) and we need to distribute the available tokens among the following components

- System prompt
- User Query
- Context - RAG documents
- Context - Chat history
- LLM answer

The distribution is for now hardcoded in `app.py`. We chose:

- Context window: 2048 tokens
- Reserve 500 tokens for the LLM Answer
- Up to 60% of the context window for RAD documents
- Whatever is left for the chat history, starting from the most recent Question / Answer exchange (previous RAG content is discarded due to window size constraints).

## Tokenizer

- The tokenizer is used to count the number of tokens when we distribute the available space within the `Context window`
- Each model has its own `tokenizer` but by default we use `ministral-3:3b` [Hugging Face repo](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512/tree/main)
- When available, we download the tokenizer dictionary `tokenizer.json` of the model from HuggingFace and place it at `tokenizer_models/model_name/tokenizer.json`
  - Then, in `app.py` we update the `OLLAMA_MODEL_TOKENIZERS` dictionary
- This process is manual and provides minor reduction in token usage and model performance compared to the default behavior

# FAQ

## How do I add a new LLM model?

1. Pull the model on the Ollama server:

   ```bash
   # For Docker
   docker exec -it ollama_server ollama pull <model-name>

   # For local development
   ollama pull <model-name>
   ```
2. Update the `LLM_MODEL` variable in `app.py` (line 31):

   ```python
   LLM_MODEL = "your-model-name"
   ```
3. Restart the application service:

   ```bash
   # For Docker
   docker-compose restart app

   # For local development
   # Stop and restart uvicorn
   ```

Popular models to try:

- `gemma:2b` - Fast, lightweight (default)
- `llama3.2:1b` - Very fast, minimal resource usage
- `ministral-3:3b` - Good balance of speed and capability
- `mistral:7b` - More powerful, requires more RAM

## How do I check what's in the database?

Run the check script:

```bash
# For Docker
docker exec -it app python check_db.py

# For local development
python check_db.py
```

## How do I clear the database?

Run the reset script:

```bash
# For Docker
docker exec -it app python reset_db.py

# For local development
python reset_db.py
```

Then restart the app to re-index your documents.

## The system isn't finding relevant content in my documents. What can I do?

The system uses a relevance threshold of 0.3 (cosine similarity). You can adjust this in `app.py`:

- Lower the `RELEVANCE_THRESHOLD` (line 33) for more lenient matching
- Increase chunk overlap in the text splitter for better context preservation
- Try a different LLM model that might better understand your domain

## How do I view application logs?

```bash
# For Docker
docker-compose logs -f app

# View all services
docker-compose logs -f

# For local development
# Logs appear in the terminal running uvicorn
```

## Can I use a GPU for faster inference?

Yes! The Docker Compose setup includes GPU support for NVIDIA GPUs:

- Ensure you have nvidia-docker runtime installed
- The configuration is already set in `docker-compose.yaml`
- GPU will be used automatically if available

## Why using the GPU can me the app slower ?

- This happens when the GPU VRAM is smaller than the LLM model size + context window size.
- We recommend 4GB of VRAM for `gemma2:2b`, or to use a smaller model if you don't have enough VRAM (e.g. `llama3.2:1b`).

## Where are uploaded files stored?

PDF files are stored in the `./data/` directory. Vector embeddings are stored in `./chroma_db/`. Both directories are mounted as Docker volumes for persistence.

# References

Here is a list of the main resources used to build this project:

- https://github.com/fastapi/fastapi
- https://ollama.com/
- https://www.trychroma.com/home
- https://www.docker.com/
- https://www.langchain.com/
- https://huggingface.co/
