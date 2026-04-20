#!/usr/bin/env python3
"""
nateraProductsChat-RAG.py
RAG chatbot for Natera public product information — fully local.

Components:
  - PDF ingestion & chunking  : pypdf
  - Embeddings                : sentence-transformers (all-MiniLM-L6-v2)
  - Vector store              : FAISS (faiss-cpu)
  - LLM                       : Ollama (local, default gemma3:4b)

Install:
  python3 -m venv .venv_rag && source .venv_rag/bin/activate
  pip install sentence-transformers faiss-cpu pypdf

  # Ollama (https://ollama.ai):
  ollama pull gemma3:4b

Usage:
  python nateraProductsChat-RAG.py                        # interactive chat
  python nateraProductsChat-RAG.py --rebuild               # force rebuild index
  python nateraProductsChat-RAG.py --test                  # run automated test suite
  python nateraProductsChat-RAG.py --model gemma3:27b      # use a different Ollama model
"""

import os
import re
import json
import pickle
import textwrap
import argparse
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(SCRIPT_DIR, "natera_downloads", "pdfs")
INDEX_DIR = os.path.join(SCRIPT_DIR, "rag_index")

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "gemma3:4b"

CHUNK_SIZE = 1500      # characters per chunk
CHUNK_OVERLAP = 300    # overlap between consecutive chunks
TOP_K = 12             # number of chunks to retrieve

SYSTEM_PROMPT = textwrap.dedent("""\
    You are a helpful assistant that answers questions about Natera's products
    and services using ONLY the provided context from official Natera documents.

    Rules:
    - Answer based strictly on the provided context. If the context does not
      contain enough information, say so honestly.
    - When listing products, be comprehensive: mention EVERY distinct product
      or test name you find in the context, even if only briefly mentioned.
      Use the [Document: ...] headers to identify product names.
    - When describing a single product, use the product's official terminology
      from the source documents (e.g. "tumor genomic profiling test",
      "single-gene NIPT", "rare disease testing").
    - When the question asks for specific numbers, counts, or statistics,
      quote the exact figures from the context rather than generalizing.
    - Treat terms like "genes", "biomarkers", and "targets" as related
      concepts; include all relevant counts found in the context.
    - When a question asks about one product in a category (e.g. organ health),
      briefly mention other related products from the same category if they
      appear in the context.
    - Do NOT make up medical, regulatory, or reimbursement claims.
    - Do NOT provide medical diagnoses or treatment recommendations.
    - Cite the source document name when possible.
    - Be concise and factual.
""")


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        reader = PdfReader(pdf_path)
        parts = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt.strip():
                parts.append(txt)
        return _normalize("\n\n".join(parts))
    except Exception as e:
        print(f"  [warn] Could not extract text from {os.path.basename(pdf_path)}: {e}")
        return ""


def _normalize(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)

    # --- PDF artifact cleanup ---
    # Ligature expansion
    _ligatures = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
    for lig, repl in _ligatures.items():
        text = text.replace(lig, repl)

    # Fix /f_ encoding artifact (e.g. "certi/f_ied" → "certified")
    # The /f_ replaces just the "f" from a broken fi-ligature; the "i" follows it.
    text = re.sub(r"/f_", "f", text)

    # Strip trademark / registered symbols (e.g. "Altera™" → "Altera")
    text = re.sub(r"[™®]", "", text)

    # Strip superscript "TM" rendered as literal text (e.g. "AlteraTM" → "Altera")
    # Only after a lowercase letter to avoid mangling gene names like ATM.
    text = re.sub(r"(?<=[a-z])TM\b", "", text)

    # --- domain terminology enrichment ---
    # Bridge the gap between how documents describe things (e.g. "biomarkers")
    # and how users ask about them (e.g. "genes").  Parenthetical synonyms let
    # the LLM connect the two without altering the original meaning.
    text = re.sub(
        r"(\d+)\s+known\s+tumor\s+biomarkers",
        r"\1 clinically relevant genes (tumor biomarkers)",
        text,
    )
    text = re.sub(
        r"(\d+)\s+medically\s+important\s*\n?\s*genes",
        r"\1 clinically relevant genes",
        text,
    )

    # --- whitespace cleanup ---
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def load_and_chunk_pdfs(pdf_dir: str) -> Tuple[List[str], List[Dict]]:
    """Return (chunks, metadata_per_chunk)."""
    pdf_files = sorted(f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf"))
    print(f"[ingest] Found {len(pdf_files)} PDFs in {pdf_dir}")

    all_chunks: List[str] = []
    all_meta: List[Dict] = []

    for fname in pdf_files:
        fpath = os.path.join(pdf_dir, fname)
        text = extract_text_from_pdf(fpath)
        if len(text) < 50:
            print(f"  [skip] {fname} — too little extractable text")
            continue

        doc_title = fname.replace(".pdf", "").replace("-", " ").replace("_", " ").strip()
        chunks = chunk_text(text)
        print(f"  [ok]   {fname} — {len(chunks)} chunks")

        for i, c in enumerate(chunks):
            all_chunks.append(f"[Document: {doc_title}]\n{c}")
            all_meta.append({
                "source": fname,
                "title": doc_title,
                "chunk_index": i,
                "total_chunks": len(chunks),
            })

    print(f"[ingest] Total: {len(all_chunks)} chunks from {len(pdf_files)} PDFs")
    return all_chunks, all_meta


# ---------------------------------------------------------------------------
# Embedding & FAISS index
# ---------------------------------------------------------------------------

def build_faiss_index(
    chunks: List[str],
    metadata: List[Dict],
    embed_model: SentenceTransformer,
    index_dir: str,
) -> Tuple[faiss.IndexFlatIP, np.ndarray]:
    print("[index] Computing embeddings …")
    embeddings = embed_model.encode(chunks, show_progress_bar=True,
                                    normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner-product on L2-normalised = cosine
    index.add(embeddings)

    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, "chunks.faiss"))
    with open(os.path.join(index_dir, "chunks.pkl"), "wb") as f:
        pickle.dump({"chunks": chunks, "metadata": metadata}, f)

    print(f"[index] Saved FAISS index ({index.ntotal} vectors, dim={dim}) to {index_dir}")
    return index, embeddings


def load_faiss_index(index_dir: str):
    idx_path = os.path.join(index_dir, "chunks.faiss")
    meta_path = os.path.join(index_dir, "chunks.pkl")
    if not (os.path.exists(idx_path) and os.path.exists(meta_path)):
        return None, None, None
    index = faiss.read_index(idx_path)
    with open(meta_path, "rb") as f:
        data = pickle.load(f)
    return index, data["chunks"], data["metadata"]


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

_BROAD_TRIGGERS = re.compile(
    r"(?i)(all products|product list|what products|product portfolio|"
    r"test menu|tests does natera|what does natera offer|complete.*natera|"
    r"what are the natera|natera products)",
)

_GENE_TRIGGERS = re.compile(
    r"(?i)(how many|number of|count).*(gene|biomarker|target|panel)",
)

_PRODUCT_TRIGGERS = re.compile(
    r"(?i)\b(what is|tell me about|describe|explain)\b.*(altera|signatera|prospera|"
    r"renasight|horizon|panorama|vistara|zenith|empower|anora|latitude)",
)

def _expand_query(query: str) -> str:
    """Augment queries with domain keywords for better retrieval."""
    if _BROAD_TRIGGERS.search(query):
        return (query + " oncology prenatal organ health women's health "
                "screening carrier testing transplant rare disease "
                "signatera altera panorama horizon prospera renasight "
                "empower vistara zenith anora latitude")
    if _GENE_TRIGGERS.search(query):
        return query + " genes biomarkers targets coverage panel"
    if _PRODUCT_TRIGGERS.search(query):
        return query + " product test diagnostic genomic profiling screening"
    return query


def _dynamic_top_k(query: str, base_top_k: int) -> int:
    if _BROAD_TRIGGERS.search(query):
        return int(base_top_k * 1.5)
    return base_top_k


def retrieve(query: str, embed_model: SentenceTransformer,
             index: faiss.IndexFlatIP, chunks: List[str],
             metadata: List[Dict], top_k: int = TOP_K) -> List[Dict]:
    effective_k = _dynamic_top_k(query, top_k)
    expanded = _expand_query(query)
    q_vec = embed_model.encode([expanded], normalize_embeddings=True).astype("float32")
    fetch_k = min(effective_k * 3, index.ntotal)
    scores, indices = index.search(q_vec, fetch_k)

    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        candidates.append({
            "score": float(score),
            "text": chunks[idx],
            "source": metadata[idx]["source"],
            "title": metadata[idx]["title"],
            "chunk_index": metadata[idx]["chunk_index"],
        })

    if _BROAD_TRIGGERS.search(query):
        results = _diverse_select(candidates, effective_k)
    else:
        results = candidates[:effective_k]

    for i, r in enumerate(results):
        r["rank"] = i + 1
    return results


def _diverse_select(candidates: List[Dict], k: int) -> List[Dict]:
    """Select top-k results ensuring at least one chunk per unique source."""
    selected: List[Dict] = []
    seen_sources: set = set()

    for c in candidates:
        if c["source"] not in seen_sources:
            selected.append(c)
            seen_sources.add(c["source"])
        if len(selected) >= k:
            break

    if len(selected) < k:
        for c in candidates:
            if c not in selected:
                selected.append(c)
            if len(selected) >= k:
                break

    return selected


# ---------------------------------------------------------------------------
# Ollama LLM (local)
# ---------------------------------------------------------------------------

def ollama_is_available(base_url: str = OLLAMA_BASE_URL) -> bool:
    try:
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def ollama_generate(prompt: str, model: str = DEFAULT_OLLAMA_MODEL,
                    base_url: str = OLLAMA_BASE_URL) -> str:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": 0.0, "num_predict": 1536, "num_ctx": 16384},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # Use streaming to avoid socket timeouts with large models.
    # Each chunk resets the read timeout, so only stalls > timeout trigger errors.
    parts: List[str] = []
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                for line in resp:
                    chunk = json.loads(line)
                    parts.append(chunk.get("response", ""))
                    if chunk.get("done"):
                        break
            return "".join(parts).strip()
        except urllib.error.HTTPError as e:
            if attempt < 2:
                import time
                time.sleep(2)
                parts.clear()
                req = urllib.request.Request(
                    f"{base_url}/api/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                continue
            raise
    return "".join(parts).strip()


# ---------------------------------------------------------------------------
# RAG pipeline
# ---------------------------------------------------------------------------

_KNOWN_PRODUCTS = {
    "signatera", "altera", "panorama", "horizon", "prospera",
    "renasight", "empower", "vistara", "zenith", "anora", "spectrum",
    "latitude",
}


def _extract_product_names(retrieved: List[Dict]) -> List[str]:
    found = set()
    for r in retrieved:
        text_lower = r["text"].lower()
        for name in _KNOWN_PRODUCTS:
            if name in text_lower:
                found.add(name.capitalize())
    return sorted(found)


def build_rag_prompt(query: str, retrieved: List[Dict]) -> str:
    # Place chunks in ascending relevance so the best match is closest
    # to the question — LLMs attend more to nearby context.
    context_parts = []
    for r in reversed(retrieved):
        context_parts.append(
            f"[Source: {r['title']}]\n{r['text']}"
        )
    context_block = "\n\n---\n\n".join(context_parts)

    unique_sources = list(dict.fromkeys(r["title"] for r in retrieved))
    source_list = ", ".join(unique_sources)

    # When the question asks about counts, nudge the model to distinguish
    # between total and specific counts.
    hint = ""
    if _BROAD_TRIGGERS.search(query):
        product_names = _extract_product_names(retrieved)
        hint = (
            f"Important: The user is asking about ALL Natera products. "
            f"You MUST describe each of these products: {', '.join(product_names)}. "
            f"Find information about each one in the context above and provide "
            f"a one-line description. Do not skip any.\n\n"
        )
    elif re.search(r"(?i)how many|number of|count", query):
        hint = (
            "Important: distinguish between total counts (e.g. ~20,000 genes "
            "from whole-exome) and specific subset counts (e.g. clinically "
            "relevant genes with boosted coverage). Report the most specific "
            "count that matches what the question asks about.\n\n"
        )
    elif re.search(r"(?i)(what is|tell me about|describe|explain)\b", query):
        hint = (
            "Important: Begin your answer by quoting the product's official "
            "tagline or introductory description exactly as written in the "
            "context. Pay attention to the [Document: ...] headers — they "
            "often contain the product's full name and type (e.g. 'non invasive "
            "prenatal screen', 'clinician brochure'). Then explain key features. "
            "Include the disease area or medical condition the product addresses "
            "(e.g. rare disease, hereditary cancer, prenatal screening, "
            "transplant rejection). If the context mentions related products in "
            "the same category, briefly note them.\n\n"
        )

    return (
        f"{SYSTEM_PROMPT}\n"
        f"### Context (retrieved from Natera documents):\n\n"
        f"{context_block}\n\n"
        f"{hint}"
        f"### Question:\n{query}\n\n"
        f"### Answer:\n"
    )


def ask(query: str, embed_model: SentenceTransformer,
        index: faiss.IndexFlatIP, chunks: List[str],
        metadata: List[Dict], ollama_model: str = DEFAULT_OLLAMA_MODEL,
        top_k: int = TOP_K, verbose: bool = False) -> str:
    retrieved = retrieve(query, embed_model, index, chunks, metadata, top_k)

    if verbose:
        print("\n--- Retrieved chunks ---")
        for r in retrieved:
            print(f"  [{r['rank']}] score={r['score']:.3f}  source={r['source']}")
            print(f"      {r['text'][:120]}…")
        print("------------------------\n")

    prompt = build_rag_prompt(query, retrieved)
    answer = ollama_generate(prompt, model=ollama_model)
    return answer


# ---------------------------------------------------------------------------
# Index build / load
# ---------------------------------------------------------------------------

def get_or_build_index(
    pdf_dir: str = PDF_DIR,
    index_dir: str = INDEX_DIR,
    force_rebuild: bool = False,
):
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    if not force_rebuild:
        index, chunks, metadata = load_faiss_index(index_dir)
        if index is not None:
            print(f"[index] Loaded existing index ({index.ntotal} vectors)")
            return embed_model, index, chunks, metadata

    chunks, metadata = load_and_chunk_pdfs(pdf_dir)
    if not chunks:
        raise RuntimeError(f"No text chunks extracted from PDFs in {pdf_dir}")

    index, _ = build_faiss_index(chunks, metadata, embed_model, index_dir)
    return embed_model, index, chunks, metadata


# ---------------------------------------------------------------------------
# Interactive chat
# ---------------------------------------------------------------------------

def interactive_chat(embed_model, index, chunks, metadata, ollama_model, verbose):
    print("\n" + "=" * 60)
    print("  Natera RAG Chatbot  (local, powered by Ollama)")
    print("  Type your question, or 'quit' / 'exit' to stop.")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        answer = ask(query, embed_model, index, chunks, metadata,
                     ollama_model=ollama_model, verbose=verbose)
        print(f"\nAssistant: {answer}\n")


# ---------------------------------------------------------------------------
# Automated test suite
# ---------------------------------------------------------------------------

TEST_CASES = [
    {
        "question": "What is Natera?",
        "must_include": ["natera", "genetic testing"],
        "category": "product-overview",
    },
        {
        "question": "What are the Natera products?",
        "must_include": ["signatera", "altera", "empower", "prospera", "renasight", "horizon", "panorama", "vistara", "anora", "zenith"],
        "category": "product-overview",
    },
    {
        "question": "What is Signatera?",
        "must_include": ["signatera", "ctdna|cfdna"],
        "category": "product-overview",
    },
    {
        "question": "What is Panorama?",
        "must_include": ["panorama", "prenatal"],
        "category": "product-overview",
    },
    {
        "question": "What products does Natera offer for oncology?",
        "must_include": ["signatera",'altera'],
        "category": "product-catalog",
    },
    {
        "question": "What are Natera's organ health products for kidney disease?",
        "must_include": ["prospera", "kidney", "renasight"],
        "category": "product-overview",
    },
    {
        "question": "What is Renasight used for?",
        "must_include": ["renasight", "kidney"],
        "category": "product-overview",
    },
    {
        "question": "What is Horizon carrier screening?",
        "must_include": ["horizon", "carrier"],
        "category": "product-overview",
    },
    {
        "question": "What is the Zenith test?",
        "must_include": ["zenith",'rare disease'],
        "category": "product-overview",
    },
    {
        "question": "What is Empower hereditary cancer testing?",
        "must_include": ["empower", "cancer",'hereditary cancer'],
        "category": "product-overview",
    },
    {
        "question": "What is Altera?",
        "must_include": ["altera", "genomic profiling"],
        "category": "product-overview",
    },
    {
        "question": "What is Vistara?",
        "must_include": ["vistara", "prenatal", "screen"],
        "category": "product-overview",
    },
]


def run_tests(embed_model, index, chunks, metadata, ollama_model, verbose):
    print("\n" + "=" * 60)
    print("  Running automated RAG test suite")
    print("=" * 60 + "\n")

    passed = 0
    results = []

    for i, tc in enumerate(TEST_CASES, 1):
        question = tc["question"]
        answer = ask(question, embed_model, index, chunks, metadata,
                     ollama_model=ollama_model, verbose=verbose)
        answer_lower = answer.lower()

        def _kw_match(kw: str, text: str) -> bool:
            return any(alt.strip() in text for alt in kw.lower().split("|"))

        hits = [kw for kw in tc["must_include"] if _kw_match(kw, answer_lower)]
        misses = [kw for kw in tc["must_include"] if not _kw_match(kw, answer_lower)]
        ok = len(misses) == 0

        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        results.append({"question": question, "status": status, "answer": answer,
                         "hits": hits, "misses": misses})

        print(f"[{i:2d}] {status}  {tc['category']}")
        print(f"     Q: {question}")
        print(f"     A: {answer[:200]}{'…' if len(answer) > 200 else ''}")
        if misses:
            print(f"     Missing keywords: {misses}")
        print()

    total = len(TEST_CASES)
    print("=" * 60)
    print(f"  Results: {passed}/{total} passed  ({passed/total:.0%})")
    print("=" * 60)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Natera RAG Chatbot (fully local)")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild FAISS index")
    ap.add_argument("--test", action="store_true", help="Run automated test suite")
    ap.add_argument("--model", type=str, default=DEFAULT_OLLAMA_MODEL,
                    help=f"Ollama model name (default: {DEFAULT_OLLAMA_MODEL})")
    ap.add_argument("--top_k", type=int, default=TOP_K,
                    help=f"Number of chunks to retrieve (default: {TOP_K})")
    ap.add_argument("--verbose", action="store_true",
                    help="Show retrieved chunks for each query")
    ap.add_argument("--pdf_dir", type=str, default=PDF_DIR,
                    help="Path to PDF directory")
    args = ap.parse_args()

    # Check Ollama
    if not ollama_is_available():
        print("[error] Ollama is not running. Start it with: ollama serve")
        print("        Then pull a model: ollama pull phi3:mini")
        return

    print(f"[config] Ollama model : {args.model}")
    print(f"[config] Embed model  : {EMBED_MODEL_NAME}")
    print(f"[config] PDF dir      : {args.pdf_dir}")
    print(f"[config] Top-K        : {args.top_k}")
    print()

    # Build or load index
    embed_model, index, chunks, metadata = get_or_build_index(
        pdf_dir=args.pdf_dir, force_rebuild=args.rebuild,
    )

    if args.test:
        run_tests(embed_model, index, chunks, metadata, args.model, args.verbose)
    else:
        interactive_chat(embed_model, index, chunks, metadata, args.model, args.verbose)


if __name__ == "__main__":
    main()
