"""Shared document record and clinical keyword extraction."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A retrieved evidence record: text, source type (cache | pubmed | web) and keywords."""
    text: str
    source: str
    keywords: List[str] = field(default_factory=list)
    title: str = ""
    url: str = ""
    pmid: str = ""
    date: str = ""                       # YYYY[-MM[-DD]]
    pub_types: List[str] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)

    def brief(self) -> Dict:
        return {"source": self.source, "pmid": self.pmid, "title": self.title[:200],
                "journal": self.meta.get("journal", ""), "url": self.url, "date": self.date,
                "chars": len(self.text)}


_STOP = set("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had
has have having he her here hers herself him himself his how i if in into is it its itself just
me more most my myself no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves patient patients study studies effect effects
associated association role use using used versus vs impact outcome outcomes analysis
preliminary investigation evaluation trial review cohort retrospective prospective after
""".split())

_nlp = None
_nlp_failed = False


def _spacy():
    global _nlp, _nlp_failed
    if _nlp is None and not _nlp_failed:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        except Exception as e:  # pragma: no cover
            logger.info("spaCy unavailable (%s); using regex keywords", e)
            _nlp_failed = True
    return _nlp


def extract_keywords(text: str, max_keywords: int = 20) -> List[str]:
    """Clinical keyword extraction: spaCy noun chunks (stop-word trimmed) when available,
    otherwise content words. Order of first appearance is kept; duplicates removed."""
    text = (text or "").strip()
    out: List[str] = []
    nlp = _spacy()
    if nlp is not None:
        doc = nlp(text[:5000])
        for chunk in doc.noun_chunks:
            # keep "vitamin D", "type 2", "B12": single uppercase letters and numbers survive
            toks = [t.text for t in chunk if t.text.lower() not in _STOP and not t.is_punct
                    and t.pos_ in ("NOUN", "PROPN", "ADJ", "NUM", "X")
                    and (len(t.text) > 1 or t.text.isupper() or t.text.isdigit())]
            if toks:
                out.append(" ".join(toks))
    if not out:
        out = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", text) if w.lower() not in _STOP]
    seen, uniq = set(), []
    for k in out:
        kl = k.lower()
        if kl not in seen:
            seen.add(kl)
            uniq.append(k)
    return uniq[:max_keywords]


def keyword_set(keywords: List[str], limit: Optional[int] = None) -> set:
    """Lower-cased unigram set used for the shared-keyword relation."""
    words = set()
    for k in keywords[:limit] if limit else keywords:
        for w in re.findall(r"[a-z0-9\-]+", k.lower()):
            if w not in _STOP and len(w) > 2:
                words.add(w)
    return words
