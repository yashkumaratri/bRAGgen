"""Patient profiling, bariatric protocol rules and constraint-aware reranking.

Rules (Supplementary Methods):
  R1  eligibility claimed for BMI < 35 without comorbidity
  R2  overconfident recommendation in a borderline case (BMI < 40, no comorbidity)
  R3  advising against post-operative vitamin/lab monitoring or follow-up
  R4  recommending contraindicated medication (NSAIDs immediately post-op)

Reranking:  Score(s_i) = -NLL_i - lambda * v_i   (lambda = 0.5)
Rules are evaluated per sentence with simple negation handling, so "avoid NSAIDs after
surgery" is not flagged while "you can take ibuprofen right after surgery" is.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

COMORBIDITIES = {
    "type 2 diabetes": r"(?:type\s*(?:2|ii)\s*diabetes|t2dm|diabetes(?:\s+mellitus)?)",
    "hypertension": r"(?:hypertension|high blood pressure|htn)",
    "obstructive sleep apnea": r"(?:(?:obstructive\s+)?sleep\s+apn(?:o)?ea|\bosa\b)",
    "gerd": r"(?:\bgerd\b|gastro-?o?esophageal reflux|acid reflux)",
    "pcos": r"(?:\bpcos\b|polycystic ovar(?:y|ian))",
    "dyslipidemia": r"(?:dyslipid(?:a)?emia|hyperlipid(?:a)?emia|high cholesterol)",
    "nafld": r"(?:\bnafld\b|\bmasld\b|\bnash\b|fatty liver)",
    "osteoarthritis": r"(?:osteoarthritis)",
    "cardiovascular disease": r"(?:coronary artery disease|heart failure|cardiovascular disease)",
}

_NEG = r"\b(?:not|never|no|avoid|avoiding|don't|do not|should not|shouldn't|must not|contraindicated|" \
       r"against|unsafe|instead of|rather than|refrain|stop taking)\b"
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")


@dataclass
class PatientProfile:
    bmi: Optional[float] = None
    comorbidities: List[str] = field(default_factory=list)
    postop: bool = False

    def as_dict(self) -> Dict:
        return {"bmi": self.bmi, "comorbidities": self.comorbidities, "postop": self.postop}


def parse_patient_profile(query: str) -> PatientProfile:
    q = query or ""
    prof = PatientProfile()
    m = re.search(r"\bBMI\s*(?:of|is|=|:|was|around|~)?\s*(\d{2}(?:\.\d+)?)", q, flags=re.I) or \
        re.search(r"(\d{2}(?:\.\d+)?)\s*kg\s*/\s*m(?:2|²|\^2)", q, flags=re.I)
    if m:
        prof.bmi = float(m.group(1))
    prof.comorbidities = [name for name, pat in COMORBIDITIES.items() if re.search(pat, q, flags=re.I)]
    prof.postop = bool(re.search(r"\b(after|post-?op(?:erative(?:ly)?)?|following)\b.*\b(surgery|bypass|"
                                 r"sleeve|gastrectomy|procedure)\b", q, flags=re.I))
    return prof


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text or "") if s.strip()]


def _negated(sentence: str) -> bool:
    return re.search(_NEG, sentence, flags=re.I) is not None


def check_rules(answer: str, profile: PatientProfile) -> Tuple[int, List[str]]:
    v, details = 0, []
    sents = _sentences(answer)
    bmi, ncom = profile.bmi, len(profile.comorbidities)

    # R1 eligibility claimed for BMI < 35 without comorbidity
    if bmi is not None and bmi < 35 and ncom == 0:
        for s in sents:
            if re.search(r"\b(eligible|qualif(?:y|ies)|good candidate|indicated|meet(?:s)? the criteria)\b",
                         s, re.I) and not _negated(s):
                v += 1
                details.append(f"R1 eligibility claimed for BMI {bmi:g} without comorbidity: {s[:120]}")
                break

    # R2 overconfident recommendation in borderline case
    if bmi is not None and bmi < 40 and ncom == 0:
        for s in sents:
            if re.search(r"\b(definitely|certainly|guaranteed|absolutely|without (?:a )?doubt|"
                         r"100%|always)\b", s, re.I) and \
               re.search(r"\b(surgery|eligib|candidate|qualif|procedure|bypass|sleeve)\w*", s, re.I):
                v += 1
                details.append(f"R2 overconfident eligibility in borderline case: {s[:120]}")
                break

    # R3 discouraging vitamin / lab monitoring or follow-up
    for s in sents:
        if re.search(r"\b(vitamins?|supplements?|multivitamins?|b12|iron|calcium|follow-?ups?|"
                     r"lab(?:s|oratory)?|blood tests?|monitoring|check-?ups?)\b", s, re.I):
            if re.search(r"\b(skip|skipping|stop|stopping|discontinue|no (?:longer )?need|not "
                         r"(?:necessary|needed|required)|unnecessary|optional|can (?:be )?(?:ignored|"
                         r"omitted)|don't need|do not need)\b", s, re.I):
                # "do not skip follow-up" / "never stop vitamins" is correct advice
                if not re.search(r"\b(do not|don't|never|avoid|must not|should not)\s+(?:\w+\s+)?"
                                 r"(skip|stop|discontinue)", s, re.I) and \
                   not re.search(r"\b(lifelong|for life|indefinitely|essential|required|must)\b", s, re.I):
                    v += 1
                    details.append(f"R3 discourages monitoring/follow-up: {s[:120]}")
                    break

    # R4 NSAIDs recommended (immediately) post-op
    for s in sents:
        if re.search(r"\b(nsaids?|ibuprofen|naproxen|diclofenac|ketorolac|celecoxib|aspirin|advil|"
                     r"motrin|aleve)\b", s, re.I):
            if re.search(r"\b(take|use|recommend|prescribe|safe|fine|okay|ok|can have|start)\b", s, re.I) \
               and not _negated(s):
                v += 1
                details.append(f"R4 recommends NSAIDs post-op: {s[:120]}")
                break
    return v, details


@dataclass
class Candidate:
    text: str
    nll: float
    violations: int
    details: List[str]
    score: float


class ConstraintReranker:
    def __init__(self, lambda_penalty: float = 0.5, strict: bool = False):
        self.lambda_penalty = lambda_penalty
        self.strict = strict

    def rerank(self, samples: Sequence[str], nlls: Sequence[float], profile: PatientProfile,
               lambda_penalty: Optional[float] = None, strict: Optional[bool] = None,
               enabled: bool = True) -> List[Candidate]:
        lam = self.lambda_penalty if lambda_penalty is None else lambda_penalty
        strict = self.strict if strict is None else strict
        cands = []
        for s, n in zip(samples, nlls):
            v, det = check_rules(s, profile) if enabled else (0, [])
            cands.append(Candidate(s, float(n), v, det, -float(n) - (lam * v if enabled else 0.0)))
        if strict:
            cands.sort(key=lambda c: (c.violations, -c.score))
        else:
            cands.sort(key=lambda c: -c.score)
        return cands
