This `README.md` provides a professional yet accessible overview of your local RAG (Retrieval-Augmented Generation) pipeline. It’s designed to help users get up and running quickly while highlighting the clever domain-specific optimizations you've built in.

---

# Natera Public Product RAG Chatbot

An authentic, fully local **Retrieval-Augmented Generation (RAG)** pipeline designed to answer questions about Natera’s products and services using official documentation. 

By combining **FAISS** for lightning-fast vector search and **Ollama** for local LLM inference, this tool provides a private, secure, and highly specialized chat experience without sending your data to the cloud.

## 🚀 Features

* **100% Local:** No API keys required. Your documents and queries stay on your machine.
* **Domain Optimized:** Includes custom text normalization to handle messy PDF ligatures and bridge the gap between "biomarkers" and "genes."
* **Diverse Retrieval:** Uses a specialized selection logic to ensure the AI "sees" information from multiple documents rather than getting stuck in a single PDF.
* **Flexible LLM Support:** Defaults to `gemma3:4b`, but compatible with any model hosted via Ollama.
* **Built-in Testing:** Includes an automated test suite to verify the bot's knowledge of the Natera product portfolio.

---

## 🛠️ Prerequisites

1.  **Ollama:** Download and install from [ollama.ai](https://ollama.ai).
2.  **Python 3.9+**
3.  **Local PDFs:** Place Natera product PDFs in a folder named `natera_downloads/pdfs` within the script directory.

---

## 📦 Installation

1. **Set up a Virtual Environment:**
   ```bash
   python3 -m venv .venv_rag
   source .venv_rag/bin/activate  # On Windows: .venv_rag\Scripts\activate
   ```

2. **Install Dependencies:**
   ```bash
   pip install sentence-transformers faiss-cpu pypdf
   ```

3. **Pull the Model:**
   ```bash
   ollama pull gemma3:4b
   ```

---

## 🕹️ Usage

### Start Interactive Chat
The first time you run this, it will ingest your PDFs and build the FAISS index automatically.
```bash
python nateraProductsChat-RAG.py
```

### Force Rebuild Index
Use this if you have added new PDFs to your directory:
```bash
python nateraProductsChat-RAG.py --rebuild
```

### Run Automated Tests
Verify that the RAG pipeline is correctly identifying key products like Signatera, Altera, and Panorama:
```bash
python nateraProductsChat-RAG.py --test
```

### Use a Beefier Model
If you have the hardware to spare (e.g., 16GB+ VRAM), try a larger model:
```bash
python nateraProductsChat-RAG.py --model gemma3:27b
```

---

## 🏗️ How it Works

### 1. Ingestion & Normalization
The script uses `pypdf` to extract text. It then applies a cleaning layer to fix common PDF encoding artifacts (like broken "fi" ligatures) and injects "domain terminology enrichment" so that user queries for "genes" correctly map to "biomarkers" in the source text.

### 2. Embedding & Vector Store
Text is broken into **1500-character chunks** with a **300-character overlap**. These chunks are converted into vectors using the `all-MiniLM-L6-v2` transformer and stored in a **FAISS** (Facebook AI Similarity Search) index for near-instant retrieval.

### 3. Smart Retrieval
When you ask a question, the script:
* **Expands the Query:** Adds relevant keywords if you ask broad questions about the "product menu."
* **Diverse Selection:** Ensures the top results aren't all from the same page of the same document, giving the LLM a broader perspective.

### 4. Generation
The context-rich prompt is sent to **Ollama**. The system prompt is strictly tuned to prevent the AI from "hallucinating" medical advice, ensuring it stays within the bounds of the provided documentation.

---

## 📂 Project Structure
* `nateraProductsChat-RAG.py`: The core logic.
* `natera_downloads/pdfs/`: (You provide) Source documents.
* `rag_index/`: Generated automatically; contains the FAISS index and metadata.

**Note:** *This tool is for informational purposes only. It is designed to assist in navigating public product documentation and should not be used for clinical decision-making.*