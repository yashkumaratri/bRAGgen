"""PubMed retrieval through NCBI E-utilities (Biopython Entrez).

Query construction: the query's clinical keywords are each expanded with bariatric
synonyms (OR within a concept), restricted to Title/Abstract, and limited to a recent
publication window. If the strict query returns nothing it is progressively relaxed
(fewer concepts) so retrieval rarely falls through to an empty result.
"""
from __future__ import annotations

import datetime as _dt
import logging
import os
import re
import time
from typing import Iterable, List, Optional, Sequence

from .base import Document, extract_keywords

logger = logging.getLogger(__name__)

SYNONYMS = {
    "sleeve": ["sleeve gastrectomy", "gastric sleeve", "LSG"],
    "bypass": ["gastric bypass", "Roux-en-Y", "RYGB"],
    "band": ["gastric band", "adjustable gastric banding", "LAGB"],
    "diabetes": ["type 2 diabetes", "T2DM", "glycemic control"],
    "obes": ["obesity", "severe obesity", "morbid obesity"],
    "bariatric": ["bariatric surgery", "metabolic surgery", "weight loss surgery"],
    "reflux": ["GERD", "gastroesophageal reflux"],
    "apnea": ["sleep apnea", "OSA"],
    "fatty liver": ["NAFLD", "MASLD", "hepatic steatosis"],
    "alcoholic fatty": ["NAFLD", "MASLD", "hepatic steatosis"],
    "support group": ["support groups", "peer support"],
}
_GENERIC = {"levels", "level", "markers", "marker", "better", "meeting", "status", "rates", "rate",
            "factors", "factor", "changes", "change", "patients", "people", "individuals", "severely",
            "significant", "risk", "related", "improvement", "improved"}
DOMAIN_FILTER = "(bariatric[tiab] OR \"metabolic surgery\"[tiab] OR \"weight loss surgery\"[tiab] " \
                "OR gastrectomy[tiab] OR \"gastric bypass\"[tiab] OR obesity[tiab])"


def _concept_clause(term: str) -> str:
    """A concept matches its exact phrase, any synonym, or all of its content words."""
    alts = {term}
    tl = term.lower()
    for key, syns in SYNONYMS.items():
        if key in tl:
            alts.update(syns)
    parts = [f'"{a}"[tiab]' for a in sorted(alts)]
    words = [w for w in re.findall(r"[A-Za-z0-9]+", term) if w.lower() not in _GENERIC]
    if len(words) > 1:
        parts.append("(" + " AND ".join(f"{w}[tiab]" for w in words) + ")")
    elif len(words) == 1 and words[0].lower() != tl:
        parts.append(f"{words[0]}[tiab]")
    return "(" + " OR ".join(parts) + ")"


def build_queries(keywords: Sequence[str], years_back: int, today: Optional[_dt.date] = None,
                  domain_filter: bool = True) -> List[str]:
    """Strict -> relaxed list of PubMed queries."""
    today = today or _dt.date.today()
    start = today.replace(year=today.year - years_back, day=min(today.day, 28))
    date = f'("{start:%Y/%m/%d}"[dp] : "{today:%Y/%m/%d}"[dp])'
    kws = [k for k in keywords if k.strip()]
    queries = []
    # drop trailing (least salient) concepts one at a time, down to 2 concepts
    for n in range(len(kws), min(2, len(kws)) - 1, -1):
        body = " AND ".join(_concept_clause(k) for k in kws[:n])
        q = f"({body})"
        if domain_filter:
            q += f" AND {DOMAIN_FILTER}"
        queries.append(f"{q} AND {date}")
    # last resort: any keyword, no date window
    if kws:
        any_kw = " OR ".join(_concept_clause(k) for k in kws)
        queries.append(f"({any_kw}) AND {DOMAIN_FILTER}")
    return queries


class PubMedRetriever:
    def __init__(self, cfg):
        from Bio import Entrez
        self.cfg = cfg
        self.Entrez = Entrez
        Entrez.email = os.environ.get(cfg.email_env) or "braggen@example.org"
        key = os.environ.get(cfg.api_key_env)
        if key:
            Entrez.api_key = key
        Entrez.tool = "braggen"
        self._last = 0.0

    def _throttle(self) -> None:
        wait = self.cfg.min_interval_sec - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()

    def _call(self, fn, retries: int = 6, **kw):
        """Entrez call with exponential backoff + jitter. HTTP 429 is common on clusters where
        many jobs share one public IP; an NCBI API key (NCBI_API_KEY) raises the limit 3x."""
        import random
        for attempt in range(retries):
            self._throttle()
            try:
                h = fn(**kw)
                try:
                    return self.Entrez.read(h)
                finally:
                    h.close()
            except Exception as e:
                rate_limited = "429" in str(e)
                wait = min(30.0, (2.0 if rate_limited else 1.0) * 2 ** attempt) * random.uniform(0.7, 1.3)
                log = logger.info if (rate_limited and attempt < retries - 1) else logger.warning
                log("Entrez %s failed (%s), attempt %d/%d, retrying in %.1fs",
                    fn.__name__, e, attempt + 1, retries, wait)
                time.sleep(wait)
        logger.warning("Entrez %s gave up after %d attempts", fn.__name__, retries)
        return None

    def search(self, query_text: str, exclude_pmids: Iterable[str] = ()) -> List[Document]:
        exclude = {str(p).split(".")[0] for p in exclude_pmids if p}
        kws = extract_keywords(query_text, self.cfg.max_keywords)
        pmids: List[str] = []
        used_q = None
        for q in build_queries(kws, self.cfg.years_back):
            res = self._call(self.Entrez.esearch, db="pubmed", term=q,
                             retmax=self.cfg.max_results + len(exclude), sort="relevance")
            ids = [i for i in (res or {}).get("IdList", []) if i not in exclude]
            if ids:
                pmids, used_q = ids, q
                break
        logger.info("PubMed: %d PMIDs for %r (query=%s)", len(pmids), query_text[:80], used_q)
        if not pmids:
            return []
        # each document gets keywords from its *own* text; giving every document the query's
        # keywords made the shared-keyword relation a complete graph
        docs = self.fetch(pmids[: self.cfg.max_results])
        docs = [d for d in docs if d.text.strip()]
        for d in docs:
            d.meta["query"] = used_q
        return docs[: self.cfg.max_docs]

    def fetch(self, pmids: Sequence[str], keywords: Optional[List[str]] = None) -> List[Document]:
        data = self._call(self.Entrez.efetch, db="pubmed", id=",".join(pmids), retmode="xml")
        if not data:
            return []
        by_id = {}
        for art in data.get("PubmedArticle", []):
            d = parse_article(art)
            if d is not None:
                d.keywords = keywords or extract_keywords(d.title + " " + d.text)
                by_id[d.pmid] = d
        return [by_id[p] for p in pmids if p in by_id]   # keep relevance order


_MONTHS = {m: f"{i:02d}" for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def parse_article(art) -> Optional[Document]:
    try:
        cit = art["MedlineCitation"]
        a = cit["Article"]
    except Exception:
        return None
    pmid = str(cit.get("PMID", ""))
    title = str(a.get("ArticleTitle", "")).strip()
    parts = []
    for sec in a.get("Abstract", {}).get("AbstractText", []) or []:
        label = getattr(sec, "attributes", {}).get("Label")
        s = str(sec).strip()
        if s:
            parts.append(f"{label}: {s}" if label else s)
    abstract = " ".join(parts)
    date = ""
    try:
        pdd = a["Journal"]["JournalIssue"]["PubDate"]
        y = str(pdd.get("Year", "") or str(pdd.get("MedlineDate", ""))[:4]).strip()
        mo = _MONTHS.get(str(pdd.get("Month", "")).strip()[:3], str(pdd.get("Month", "")).strip())
        dd = str(pdd.get("Day", "")).strip()
        date = "-".join(x for x in [y, mo if mo.isdigit() else "", dd] if x)
    except Exception:
        pass
    pub_types = [str(p) for p in a.get("PublicationTypeList", []) or []]
    try:
        journal = str(a["Journal"].get("ISOAbbreviation") or a["Journal"].get("Title") or "").strip()
    except Exception:
        journal = ""
    text = f"{title}. {abstract}".strip() if abstract else title
    return Document(text=text, source="pubmed", title=title, pmid=pmid, date=date,
                    pub_types=pub_types, url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    meta={"journal": journal})
