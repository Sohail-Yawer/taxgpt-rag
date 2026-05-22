import os
import re
import sys
import traceback
from dotenv import load_dotenv

load_dotenv()

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR      = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "taxgpt_india_individual"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GROQ_API_KEY    = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL      = "llama-3.3-70b-versatile"

SUPPORTED_LANGUAGES = {
    "en": "English", "hi": "Hindi", "te": "Telugu",
    "ur": "Urdu",    "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam"
}

print("Step 1: Loading embedder...")
try:
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    print("  Embedder OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)

print("Step 2: Connecting to ChromaDB...")
try:
    import chromadb
    print(f"  chromadb version: {chromadb.__version__}")
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_collection(COLLECTION_NAME)
    print("  ChromaDB OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)

print("Step 3: Loading FastAPI...")
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from langdetect import detect
from groq import Groq

groq_client = Groq(api_key=GROQ_API_KEY)

app = FastAPI(title="TaxGPT API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Global exception handler — prevents worker from dying on any error
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal error: {str(exc)}"}
    )

print("  FastAPI OK")


# ── Helpers ────────────────────────────────────────────────────────────────────

def detect_user_language(text):
    try:
        lang = detect(text)
        return lang if lang in SUPPORTED_LANGUAGES else "en"
    except:
        return "en"


def groq_chat(prompt, temperature=0.2, max_tokens=1024):
    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: Groq error: {str(e)}"


def translate_to_english(text, source_lang):
    if source_lang == "en":
        return text
    result = groq_chat(
        f"Translate the following {SUPPORTED_LANGUAGES.get(source_lang, source_lang)} text to English.\n"
        f"Return only the translated text.\n\nText:\n{text}"
    )
    return result if not result.startswith("ERROR") else text


def query_source(q_emb, source_type, n, threshold=0.45):
    try:
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=n,
            where={"$and": [
                {"country": "India"},
                {"source_type": source_type}
            ]}
        )
        chunks = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            meta = meta or {}
            if dist <= threshold:
                chunks.append({
                    "text":     doc,
                    "source":   meta.get("source", ""),
                    "section":  meta.get("section", ""),
                    "distance": dist
                })
        return chunks
    except Exception:
        traceback.print_exc()
        return []


def retrieve_context_multilingual(user_query, k=8):
    detected_lang = detect_user_language(user_query)
    english_query = translate_to_english(user_query, detected_lang)
    q_emb = embedder.encode([english_query], normalize_embeddings=True)[0].tolist()

    pdf_chunks = query_source(q_emb, "pdf", k)
    md_chunks  = query_source(q_emb, "markdown", 4)

    if pdf_chunks and md_chunks:   final = pdf_chunks + md_chunks
    elif pdf_chunks:               final = pdf_chunks
    elif md_chunks:                final = md_chunks
    else:                          final = []

    seen, chunks = set(), []
    for c in final:
        key = (c["source"], c["section"])
        if key not in seen:
            seen.add(key)
            chunks.append(c)

    return {"detected_lang": detected_lang, "english_query": english_query, "chunks": chunks}


def in_scope(q):
    q = q.lower()
    keywords = [
        "itr", "income tax", "return", "filing", "form 16", "pan", "aadhaar",
        "80c", "80d", "hra", "87a", "ais", "26as", "deduction", "rebate",
        "assessee", "person", "previous year", "assessment year",
        "total income", "gross total income", "residential status",
        "salary", "house property", "capital gains", "business income",
        "clubbing", "set off", "carry forward", "tds", "penalty",
        "gst", "igst", "cgst", "sgst", "input tax credit",
        "itc", "hsn", "gstr", "composition scheme", "reverse charge",
        "e-way bill", "invoice", "supply", "taxable person"
    ]
    return any(k in q for k in keywords)


def weak_retrieval(chunks, threshold=0.45):
    return (not chunks) or (chunks[0]["distance"] > threshold)


def escalation_needed(q):
    q = q.lower()
    return any(r in q for r in [
        "calculate", "how much tax", "exact tax",
        "my salary", "i earn", "my income"
    ])


def build_prompt(original_question, english_query, chunks, output_lang):
    sources_block = "\n\n".join(
        f"[{i}] SOURCE={c['source']} | SECTION={c['section']}\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    )
    lang_name = SUPPORTED_LANGUAGES.get(output_lang, "English")
    return f"""You are TaxGPT for India Individual Income Tax Filing.

RULES:
- Answer ONLY using the SOURCES below.
- If the answer is not in SOURCES, say: "I don't have enough information in the KB."
- Do NOT guess. Cite sources like [1], [2] after each statement.
- Answer in {lang_name}. Keep tax terms like Section 80C, ITR-1, AIS in English.
- Do NOT provide personalised tax advice.

ORIGINAL QUESTION: {original_question}
ENGLISH QUERY: {english_query}

SOURCES:
{sources_block}

Answer in {lang_name}:""".strip()


_NOISE = [
    re.compile(r"\[\d+\]\s*SOURCE=\S+\s*\|\s*SECTION=[^\n]+\n.*?(?=\[\d+\]\s*SOURCE=|\Z)", re.DOTALL),
    re.compile(r"\[\s*\{.*?\}\s*\]", re.DOTALL),
    re.compile(r"\[\s*[\w\-\.]+\s*\|\s*SECTION=[^\]]+\]"),
    re.compile(r"ENGLISH QUERY.*", re.DOTALL | re.IGNORECASE),
    re.compile(r"ORIGINAL QUESTION.*", re.DOTALL | re.IGNORECASE),
]


def clean_answer(raw):
    text = raw or ""
    for pat in _NOISE:
        text = pat.sub("", text)
    lines, deduped, prev = text.splitlines(), [], None
    for line in lines:
        s = line.strip()
        if s and s == prev:
            continue
        deduped.append(line)
        prev = s
    return re.sub(r"\n{3,}", "\n\n", "\n".join(deduped)).strip()


def dedupe_citations(citations):
    seen, unique = set(), []
    for c in citations:
        key = (c.get("source", ""), c.get("section", ""))
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def ask_taxgpt(question, k=8):
    try:
        result = retrieve_context_multilingual(question, k=k)
        lang   = result["detected_lang"]
        eq     = result["english_query"]
        chunks = result["chunks"]

        if not in_scope(eq):
            return {
                "answer":     "This prototype supports India Income Tax and GST topics only.",
                "citations":  [],
                "escalation": False,
                "refused":    True,
                "language":   lang
            }

        if weak_retrieval(chunks):
            return {
                "answer":     "I don't have enough information in the KB to answer that confidently.",
                "citations":  [],
                "escalation": False,
                "refused":    True,
                "language":   lang
            }

        raw    = groq_chat(build_prompt(question, eq, chunks, lang))
        answer = clean_answer(raw)

        return {
            "answer":     answer,
            "citations":  dedupe_citations([{"source": c["source"], "section": c["section"]} for c in chunks]),
            "escalation": escalation_needed(eq),
            "refused":    False,
            "language":   lang
        }

    except Exception as e:
        traceback.print_exc()
        return {
            "answer":     f"An internal error occurred: {str(e)}",
            "citations":  [],
            "escalation": False,
            "refused":    True,
            "language":   "en"
        }


# ── Endpoints ──────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    k: int = 8

class AskResponse(BaseModel):
    answer:     str
    citations:  list
    escalation: bool
    refused:    bool
    language:   str


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(BASE_DIR, "taxgpt_frontend.html"))

@app.get("/health")
def health():
    return {"status": "ok", "model": GROQ_MODEL}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return ask_taxgpt(req.question, k=req.k)


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("All systems ready. Starting server on http://127.0.0.1:8000")
    uvicorn.run("api_v4:app", host="127.0.0.1", port=8000, workers=1)
