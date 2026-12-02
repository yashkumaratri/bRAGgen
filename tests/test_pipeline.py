"""End-to-end pipeline + TFAMS gradient code on a tiny random GPT-2 (CPU, no downloads)."""
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from braggen.config import load_config  # noqa: E402
from braggen.embedder import HashingEmbedder  # noqa: E402
from braggen.model import LanguageModel  # noqa: E402
from braggen.pipeline import BRAGgen  # noqa: E402
from braggen.retrieval.base import Document  # noqa: E402
from braggen.tfams import TFAMS, FisherSnapshot, StabilityStats, estimate_fisher  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CharTokenizer:
    """Byte-level stub tokenizer with the subset of the HF API that braggen uses."""
    eos_token, eos_token_id, bos_token, unk_token_id = "<eos>", 0, "", None
    chat_template = None

    def __init__(self):
        self.pad_token_id = 0
        self.pad_token = "<eos>"

    def __call__(self, text, return_tensors=None, add_special_tokens=False, **kw):
        ids = [1 + (b % 250) for b in text.encode("utf-8")][:400]
        t = torch.tensor([ids])
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    def convert_tokens_to_ids(self, tok):
        return None

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(96 + (i % 26)) if i % 7 else " " for i in ids if i != 0)


def tiny_lm():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    m = GPT2LMHeadModel(GPT2Config(vocab_size=256, n_positions=1024, n_embd=32, n_layer=2, n_head=2,
                                   resid_pdrop=0.1, embd_pdrop=0.1, attn_pdrop=0.1))
    for p in m.parameters():
        p.requires_grad_(False)
    cfg = load_config(None, ["model.max_input_tokens=900"]).model
    return LanguageModel(cfg, model=m, tokenizer=CharTokenizer())


class FakePubMed:
    def __init__(self):
        self.calls = []

    def search(self, q, exclude_pmids=()):
        self.calls.append((q, list(exclude_pmids)))
        return [Document(text="Gastric bypass improves diabetes remission.", source="pubmed", pmid="1",
                         keywords=["gastric bypass", "diabetes"], date="2024"),
                Document(text="Sleeve gastrectomy increases reflux risk.", source="pubmed", pmid="2",
                         keywords=["sleeve gastrectomy", "reflux"], date="2021")]


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lm = tiny_lm()

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, path, *ov):
        return load_config([os.path.join(HERE, path)],
                           [f"cache.dir={self.tmp.name}/cache", "generation.max_new_tokens=12",
                            "cache.admit_min_safe_score=0.0", *ov])

    def test_full_without_tfams(self):
        pm = FakePubMed()
        # deferral off: the random tiny LM's safe score would always trigger it
        sys_ = BRAGgen(self.cfg("configs/ablation/4_constraints.yaml", "uncertainty.defer_to_retrieval=false"),
                       lm=self.lm, embedder=HashingEmbedder(), pubmed=pm, web=None,
                       anchor_log=f"{self.tmp.name}/anchors.jsonl")
        r = sys_.answer("Does gastric bypass improve diabetes?", source_pmid="999")
        self.assertEqual(len(r["samples"]), 6)
        self.assertEqual(len(r["uncertainty"]["nlls"]), 6)
        self.assertTrue(r["trace"]["external_retrieval"])
        self.assertEqual(pm.calls[0][1], ["999"])                       # leakage guard
        self.assertEqual(len(r["evidence"]["documents"]), 2)
        self.assertTrue(r["trace"].get("cache_admitted"))
        r2 = sys_.answer("Does gastric bypass improve diabetes?")       # now a cache hit
        self.assertTrue(r2["trace"]["cache_hit"])
        self.assertFalse(r2["trace"]["external_retrieval"])
        self.assertEqual(r2["trace"]["cache_matched_query"], ["Does gastric bypass improve diabetes?"])
        # the hit brings back both cached documents, not one truncated blob
        got = r2["evidence"]["documents"]
        self.assertEqual(sorted(d["pmid"] for d in got), ["1", "2"])
        self.assertTrue(all(d["source"] == "cache" for d in got))
        self.assertIn("reflux", r2["evidence"]["context"])
        self.assertIn("diabetes remission", r2["evidence"]["context"])

    def test_cache_hit_with_forced_retrieval_prefers_fresh_copy(self):
        pm = FakePubMed()
        sys_ = BRAGgen(self.cfg("configs/ablation/4_constraints.yaml"), lm=self.lm,
                       embedder=HashingEmbedder(), pubmed=pm, web=None)
        sys_.answer("Does gastric bypass improve diabetes?")
        docs = []
        for h in sys_.cache.lookup("Does gastric bypass improve diabetes?"):
            docs += sys_._cache_documents(h)
        merged = sys_._with_external(docs, "q", None)
        self.assertEqual([d.source for d in merged], ["pubmed", "pubmed"])   # same PMIDs re-fetched

    def test_old_cache_format_is_split(self):
        from braggen.cache import CacheEntry, CacheHit
        sys_ = BRAGgen(self.cfg("configs/ablation/4_constraints.yaml"), lm=self.lm,
                       embedder=HashingEmbedder(), pubmed=FakePubMed(), web=None)
        sep = sys_.cfg.fusion.separator
        e = CacheEntry(query="q", document=f"Doc one.{sep}Doc two.", meta={"pmids": ["7", "8"]})
        docs = sys_._cache_documents(CacheHit(0, 0.9, e))
        self.assertEqual([(d.text, d.pmid) for d in docs], [("Doc one.", "7"), ("Doc two.", "8")])

    def test_zero_shot_and_static_context(self):
        sys_ = BRAGgen(self.cfg("configs/ablation/zero_shot.yaml"), lm=self.lm, embedder=None,
                       pubmed=None, web=None)
        r = sys_.answer("Is support group attendance helpful?")
        self.assertEqual(r["evidence"]["context"], "")
        r = sys_.answer("Is support group attendance helpful?", static_context="CTX")
        self.assertEqual(r["evidence"]["context"], "CTX")

    def test_tfams_end_to_end(self):
        pattern = r"transformer\.h\.1\.mlp"
        texts = [("Gastric bypass and diabetes remission.", None), ("Vitamin B12 after surgery.", None)]
        before = {n: p.clone() for n, p in self.lm.model.named_parameters()}
        snaps = [FisherSnapshot(f"202{k}", "pubmed", 2,
                                estimate_fisher(self.lm, texts[k:] + texts[:k], pattern), {})
                 for k in range(2)]
        snaps.append(FisherSnapshot("2025", "prior", 1,
                                    estimate_fisher(self.lm, [("NSAIDs are contraindicated.", None)],
                                                    pattern), {}))
        path = f"{self.tmp.name}/stability.pt"
        StabilityStats.from_snapshots(snaps).save(path)
        cfg = self.cfg("configs/full.yaml", f"tfams.stability_path={path}",
                       f"tfams.param_pattern={pattern}")
        tf = TFAMS(cfg.tfams, self.lm)
        s = tf.query_stability("Can I take ibuprofen after sleeve gastrectomy?")
        self.assertTrue(0.0 <= s <= 1.0)
        for n, p in self.lm.model.named_parameters():                   # weights untouched
            self.assertTrue(torch.equal(p, before[n]), n)
            self.assertFalse(p.requires_grad)
        sys_ = BRAGgen(cfg, lm=self.lm, embedder=HashingEmbedder(), pubmed=FakePubMed(), web=None)
        r = sys_.answer("Can I take ibuprofen after sleeve gastrectomy?")
        self.assertIn(r["tfams"]["mode"], ("stable", "volatile"))
        if r["tfams"]["mode"] == "stable":
            self.assertAlmostEqual(r["uncertainty"]["temperature"], 0.25 * 0.6)
            self.assertTrue(r["constraints"]["strict"])

        # calibrated: every calibration value is below this query's raw stability -> pct 1.0 -> stable,
        # and the safe score is mapped to a percentile ("confidence")
        from braggen.calibration import Calibration
        Calibration({"tfams_stability": [-1.0] * 5, "safe_score": [-1.0] * 5}).save(f"{self.tmp.name}/cal.json")
        cfg2 = self.cfg("configs/full.yaml", f"tfams.stability_path={path}", f"tfams.param_pattern={pattern}",
                        f"calibration_path={self.tmp.name}/cal.json")
        sys2 = BRAGgen(cfg2, lm=self.lm, embedder=HashingEmbedder(), pubmed=FakePubMed(), web=None)
        r = sys2.answer("Can I take ibuprofen after sleeve gastrectomy?")
        self.assertEqual(r["tfams"]["mode"], "stable")
        self.assertEqual(r["tfams"]["stability"], 1.0)
        self.assertAlmostEqual(r["tfams"]["stability_raw"], s, places=5)
        self.assertEqual(r["uncertainty"]["confidence"], 1.0)
        self.assertTrue(r["uncertainty"]["calibrated"])


if __name__ == "__main__":
    unittest.main()
