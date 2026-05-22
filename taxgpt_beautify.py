"""
taxgpt_beautify.py
==================
Drop-in beautification layer for TaxGPT RAG Prototype.

Usage (in your notebook):
    from taxgpt_beautify import beautify_taxgpt_response, show_taxgpt_response

    result = ask_taxgpt("What is Section 80C?")
    show_taxgpt_response(result)
"""

import re
from IPython.display import display, Markdown


# ──────────────────────────────────────────────────────────────────────────────
# 1.  CLEANING HELPERS
# ──────────────────────────────────────────────────────────────────────────────

# Matches raw inline source dumps the LLM sometimes copies verbatim, e.g.:
#   [1] SOURCE=glossary.md | SECTION=Gross Total Income\n## Gross Total Income\n...
_RAW_SOURCE_BLOCK_RE = re.compile(
    r"\[\d+\]\s*SOURCE=\S+\s*\|\s*SECTION=[^\n]+\n.*?(?=\[\d+\]\s*SOURCE=|\Z)",
    re.DOTALL,
)

# Python-style citation dump printed after the answer, e.g.:
#   [{'source': 'glossary.md', 'section': 'Total Income'}, ...]
_PYTHON_CITATION_DUMP_RE = re.compile(
    r"\[\s*\{.*?\}\s*\]",
    re.DOTALL,
)

# Noise markers left over from debug_retrieve / raw prompts
_NOISE_PATTERNS = [
    re.compile(r"ENGLISH QUERY FOR RETRIEVAL:.*", re.DOTALL | re.IGNORECASE),
    re.compile(r"SOURCES:.*", re.DOTALL | re.IGNORECASE),
    re.compile(r"ORIGINAL QUESTION:.*", re.DOTALL | re.IGNORECASE),
    re.compile(r"Write the answer.*", re.DOTALL | re.IGNORECASE),
]

# Inline source references the LLM copies verbatim, e.g.:
#   [indian-income-tax-act-2025.pdf | SECTION=Page 3]
_INLINE_SOURCE_REF_RE = re.compile(
    r"\[\s*[\w\-\.]+\s*\|\s*SECTION=[^\]]+\]"
)

# Heading artefacts from raw MD chunks that leak into the answer
_HEADING_LEAK_RE = re.compile(r"^#{1,3} .+$", re.MULTILINE)


def _clean_answer(raw_answer: str) -> str:
    """Strip noise and deduplicate lines from the raw LLM answer."""
    text = raw_answer or ""

    # Remove python-style citation dump
    text = _PYTHON_CITATION_DUMP_RE.sub("", text)

    # Remove raw SOURCE block dumps
    text = _RAW_SOURCE_BLOCK_RE.sub("", text)

    # Remove inline source-pipe references e.g. [file.pdf | SECTION=Page 3]
    text = _INLINE_SOURCE_REF_RE.sub("", text)

    # Remove prompt echo / noise markers
    for pat in _NOISE_PATTERNS:
        text = pat.sub("", text)

    # Remove leaked markdown headings from raw chunks
    text = _HEADING_LEAK_RE.sub("", text)

    # Deduplicate consecutive identical lines (a very common artefact)
    lines = text.splitlines()
    deduped = []
    prev = None
    for line in lines:
        stripped = line.strip()
        if stripped and stripped == prev:
            continue
        deduped.append(line)
        prev = stripped

    # Collapse 3+ blank lines → 1
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(deduped))

    return text.strip()


# ──────────────────────────────────────────────────────────────────────────────
# 2.  CITATION DEDUPLICATION & FORMATTING
# ──────────────────────────────────────────────────────────────────────────────

def _format_citations(citations: list) -> str:
    """
    Turn the citations list into a clean numbered Markdown list.
    Deduplicates (source, section) pairs and skips empty entries.
    """
    if not citations:
        return ""

    seen = set()
    unique = []
    for c in citations:
        source = (c.get("source") or "").strip()
        section = (c.get("section") or "").strip()
        key = (source, section)
        if key in seen or not source:
            continue
        seen.add(key)
        unique.append((source, section))

    if not unique:
        return ""

    lines = ["**📚 Sources**", ""]
    for i, (source, section) in enumerate(unique, start=1):
        # Pretty-print: strip .md / .pdf extension for display
        display_source = re.sub(r"\.(md|pdf)$", "", source, flags=re.IGNORECASE)
        display_source = display_source.replace("_", " ").replace("-", " ").title()
        if section:
            lines.append(f"{i}. **{display_source}** › {section}")
        else:
            lines.append(f"{i}. **{display_source}**")

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# 3.  MAIN BEAUTIFIER
# ──────────────────────────────────────────────────────────────────────────────

def beautify_taxgpt_response(result: dict) -> dict:
    """
    Takes the raw dict returned by ask_taxgpt() and returns a clean dict:
        {
            "answer":    str   – cleaned answer text (Markdown-safe),
            "citations": str   – formatted citation block (Markdown),
            "warning":   str   – escalation / scope warning (may be empty),
            "language":  str   – detected language code,
        }
    """
    answer_raw  = result.get("answer", "")
    citations   = result.get("citations", [])
    refused     = result.get("refused", False)
    escalation  = result.get("escalation", False)
    language    = result.get("language", "en")

    clean = _clean_answer(answer_raw)

    # If the system refused or had nothing, format a friendly notice
    if refused or not clean:
        clean = (
            clean
            or "⚠️ I don't have enough information in the knowledge base to answer this question. "
               "Please try rephrasing, or consult an official source / Chartered Accountant."
        )

    citation_block = _format_citations(citations)

    # Escalation warning (personalised tax calc etc.)
    warning = ""
    if escalation:
        warning = (
            "⚠️ **Disclaimer:** This question involves personalised tax calculations. "
            "TaxGPT provides general information only — please consult a "
            "Chartered Accountant (CA) for advice specific to your situation."
        )

    return {
        "answer":    clean,
        "citations": citation_block,
        "warning":   warning,
        "language":  language,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 4.  JUPYTER DISPLAY
# ──────────────────────────────────────────────────────────────────────────────

_LANG_FLAGS = {
    "en": "🇬🇧", "hi": "🇮🇳", "te": "🇮🇳",
    "ur": "🇵🇰", "ta": "🇮🇳", "kn": "🇮🇳", "ml": "🇮🇳",
}

_LANG_NAMES = {
    "en": "English", "hi": "Hindi",   "te": "Telugu",
    "ur": "Urdu",    "ta": "Tamil",   "kn": "Kannada", "ml": "Malayalam",
}


def show_taxgpt_response(result: dict, question: str = "") -> None:
    """
    Renders a polished Markdown card in Jupyter for the given ask_taxgpt() result.

    Parameters
    ----------
    result   : dict returned by ask_taxgpt()
    question : (optional) the original user question — shown as a subtitle
    """
    b = beautify_taxgpt_response(result)

    lang     = b["language"]
    flag     = _LANG_FLAGS.get(lang, "🌐")
    lang_name = _LANG_NAMES.get(lang, lang.upper())

    parts = []

    # ── Header ──────────────────────────────────────────────────────────────
    parts.append("---")
    parts.append("## 🤖 TaxGPT")
    if question:
        parts.append(f"**Q:** {question}")
    parts.append(f"*Responding in {flag} {lang_name}*")
    parts.append("")

    # ── Answer ──────────────────────────────────────────────────────────────
    parts.append(b["answer"])
    parts.append("")

    # ── Escalation warning ───────────────────────────────────────────────────
    if b["warning"]:
        parts.append(b["warning"])
        parts.append("")

    # ── Citations ────────────────────────────────────────────────────────────
    if b["citations"]:
        parts.append("---")
        parts.append(b["citations"])

    parts.append("---")

    display(Markdown("\n".join(parts)))


# ──────────────────────────────────────────────────────────────────────────────
# 5.  QUICK SELF-TEST  (run: python taxgpt_beautify.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulate a messy raw result like those seen in the notebook
    mock_result = {
        "answer": (
            "An assessee means a person by whom any tax or any other sum of money "
            "is payable under this Act, and includes—\n"
            "(a) every person in respect of whom any proceeding under this Act has been taken\n\n"
            "[11] \"assessee\" means a person by whom any tax or any other sum of money is payable "
            "under this Act, and includes—\n"
            "(a) every person in respect of whom any proceeding under this Act has been taken "
            "[indian-income-tax-act-2025.pdf | SECTION=Page 3]\n"
            "[{'source': 'indian-income-tax-act-2025.pdf', 'section': 'Page 193'}, "
            "{'source': 'indian-income-tax-act-2025.pdf', 'section': 'Page 3'}]\n"
        ),
        "citations": [
            {"source": "indian-income-tax-act-2025.pdf", "section": "Page 193"},
            {"source": "indian-income-tax-act-2025.pdf", "section": "Page 193"},  # dup
            {"source": "indian-income-tax-act-2025.pdf", "section": "Page 3"},
        ],
        "refused":    False,
        "escalation": False,
        "language":   "en",
    }

    b = beautify_taxgpt_response(mock_result)
    print("=== CLEANED ANSWER ===")
    print(b["answer"])
    print("\n=== CITATIONS ===")
    print(b["citations"])
