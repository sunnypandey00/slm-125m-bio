from __future__ import annotations

import hashlib
import re

# Domain allowlist only
ALLOWED_BIO_SOURCES: tuple[str, ...] = (
    "pubmed-articles",
    "pubmed-abstracts",
    "med-textbooks",
)

# Canonical system prompt
SYSTEM_PROMPT = (
    "You are a biomedical assistant. Answer the question using ONLY the "
    "provided context. If the answer is not contained in the context, say you do "
    "not have enough information to answer."
)

# Standard refusal phrasing
DEFAULT_REFUSAL = "The provided context does not contain enough information to answer this question."

_WS = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9]+")
_NUM = re.compile(r"\b\d+(?:\.\d+)?%?")
_REFUSAL_PAT = re.compile(
    r"(not\s+(?:contain|provide|mention|state|specify|include)\s+enough\s+information|"
    r"do\s+not\s+have\s+enough\s+information|"
    r"insufficient\s+information|"
    r"cannot\s+(?:be\s+)?(?:answered|determined)|"
    r"does\s+not\s+(?:mention|state|specify|provide|report|contain)|"
    r"not\s+(?:stated|mentioned|specified|provided|reported)\s+in\s+the\s+(?:provided\s+)?context)",
    re.IGNORECASE,
)


def pool_of_doc(doc_id: str) -> str:
    # Hash disjoint pool
    h = int.from_bytes(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=4).digest(), "big")
    bucket = h % 1000
    if bucket < 650:
        return "A_sft"
    if bucket < 850:
        return "B_rl"
    if bucket < 925:
        return "C_val"
    return "D_eval"


def chunk_text(text: str, size: int = 1500, min_size: int = 450) -> list[str]:
    # Split whitespace chunks
    text = _WS.sub(" ", text).strip()
    out: list[str] = []
    i = 0
    while i < len(text):
        end = min(len(text), i + size)
        if end < len(text):
            sp = text.rfind(" ", i + min_size, end)
            if sp != -1:
                end = sp
        chunk = text[i:end].strip()
        if len(chunk) >= min_size:
            out.append(chunk)
        i = end
    return out


def build_user(context: str, question: str) -> str:
    # Build grounded turn
    return f"<context>\n{context}\n</context>\n\nQuestion: {question}"


def render_prompt(user: str, system: str = SYSTEM_PROMPT) -> str:
    # Render masked prompt
    return (
        f"<|bos|><|system|>\n{system}<|eos|>\n"
        f"<|user|>\n{user}<|eos|>\n<|assistant|>\n"
    )


def render_completion(answer: str) -> str:
    # Render target completion
    return f"{answer}<|eos|>"


def content_words(text: str) -> set[str]:
    # Extract long words
    return {w for w in _WORD.findall(text.lower()) if len(w) > 3}


def jaccard_words(a: str, b: str) -> float:
    # Compute word Jaccard
    sa = content_words(a)
    sb = content_words(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def is_faithful(answer: str, context: str, min_overlap: float = 0.50) -> bool:
    # Check context overlap
    a = content_words(answer)
    if not a:
        return True
    c = set(_WORD.findall(context.lower()))
    return len(a & c) / len(a) >= min_overlap


def format_ok(question: str, answer: str) -> bool:
    # Validate QA bounds
    return 8 <= len(question) <= 400 and 3 <= len(answer) <= 900


def is_refusal(text: str) -> bool:
    # Detect refusal phrasing
    return bool(_REFUSAL_PAT.search(text or ""))


def extract_numbers(text: str) -> set[str]:
    # Extract numeric values
    return {m.strip().rstrip("%") for m in _NUM.findall(text or "")}


def numeric_grounding_score(answer: str, context: str) -> float | None:
    # Verify numeric grounding
    ans_nums = extract_numbers(answer)
    if not ans_nums:
        return None
    ctx_nums = extract_numbers(context)
    return len(ans_nums & ctx_nums) / len(ans_nums)


def exact_qa_key(question: str, answer: str) -> str:
    # Hash QA pair
    norm = _WS.sub(" ", f"{question} || {answer}".lower()).strip()
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).hexdigest()


def word_ngrams(text: str, n: int = 13) -> set[int]:
    # Build ngram hashes
    toks = _WORD.findall(text.lower())
    if len(toks) < n:
        return set()
    return {hash(tuple(toks[i : i + n])) for i in range(len(toks) - n + 1)}


def format_raft_context(passages: list[str]) -> str:
    # Format numbered contexts
    return "\n\n".join(f"<passage id={i}>\n{p}\n</passage>" for i, p in enumerate(passages))
