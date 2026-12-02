"""Output sanitisation: strip role labels, query echoes and boilerplate; enforce the
120-word cap at a sentence boundary (never mid-sentence)."""
from __future__ import annotations

import re

_ROLE = re.compile(r"^\s*(?:system|user|assistant|answer|response)\s*:?\s*$", re.I)
_ROLE_PREFIX = re.compile(r"^\s*(?:assistant|answer|response)\s*:\s*", re.I)
_BOILER = re.compile(r"(?:as an ai(?: language model)?|as a language model|i am not a doctor|"
                     r"i'm not a doctor|as a (?:senior )?bariatric surgeon|"
                     r"as an? (?:clinician|doctor|physician|surgeon|medical professional|healthcare provider)|"
                     r"as your (?:surgeon|doctor|physician|clinician))[^.,]*[.,]\s*", re.I)


_THOUGHT = re.compile(r"(?:(?<=[.!?\]])|^)\s*thought\s*\n")


def sanitize(text: str, query: str = "", max_words: int = 120) -> str:
    if not text:
        return ""
    text = _THOUGHT.split(text, 1)[0]                    # leaked reasoning block (Gemma family)
    lines = [ln for ln in text.splitlines() if not _ROLE.match(ln)]
    out = "\n".join(lines).strip()
    out = _ROLE_PREFIX.sub("", out)
    if query.strip():
        out = re.sub(re.escape(query.strip()), "", out, flags=re.I)
    first, _, rest = out.partition("\n")
    if first.strip().endswith("?") and rest.strip():      # echoed question line
        out = rest
    stripped = _BOILER.sub("", out)
    if stripped != out:                    # "As a clinician, protein..." -> "Protein..."
        stripped = re.sub(r"(?m)^(\s*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), stripped)
    out = stripped
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    out = drop_incomplete_tail(out)
    return truncate_words(out, max_words)


def drop_incomplete_tail(text: str) -> str:
    """If generation stopped mid-sentence (max_new_tokens), drop the unfinished sentence,
    provided at least one complete sentence remains."""
    if not text or re.search(r"[.!?)\]\"']\s*$", text):
        return text
    m = list(re.finditer(r"[.!?](?=\s|$)", text))
    return text[: m[-1].end()].strip() if m else text


def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    # keep whole sentences that fit; fall back to a hard cut if the first sentence is too long
    sents = re.split(r"(?<=[.!?])\s+", text)
    kept, n = [], 0
    for s in sents:
        w = len(s.split())
        if n + w > max_words:
            break
        kept.append(s)
        n += w
    if kept:
        return " ".join(kept).strip()
    return " ".join(words[:max_words]).rstrip(",;: ") + "."
