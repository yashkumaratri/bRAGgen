"""CPU unit tests (no downloads). Run: python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from braggen.cache import SemanticCache  # noqa: E402
from braggen.calibration import Calibration  # noqa: E402
from braggen.config import CacheConfig, Config, FusionConfig, load_config  # noqa: E402
from braggen.constraints import ConstraintReranker, check_rules, parse_patient_profile  # noqa: E402
from braggen.embedder import HashingEmbedder  # noqa: E402
from braggen.fusion import GraphFusion, RelationAttention  # noqa: E402
from braggen.postprocess import sanitize, truncate_words  # noqa: E402
from braggen.retrieval.base import Document, extract_keywords  # noqa: E402
from braggen.retrieval.pubmed import build_queries  # noqa: E402
from braggen.tfams import FisherSnapshot, StabilityStats, bucket_by_time  # noqa: E402
from braggen.uncertainty import uncertainty_metrics  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestConfig(unittest.TestCase):
    def test_paper_defaults(self):
        c = Config()
        self.assertEqual((c.cache.tau_c, c.cache.alpha, c.cache.capacity), (0.7, 0.6, 500))
        self.assertEqual((c.fusion.k, c.fusion.sim_threshold, c.fusion.keyword_overlap), (6, 0.75, 2))
        self.assertEqual((c.generation.num_samples, c.constraints.lambda_penalty, c.prompt.max_words),
                         (6, 0.5, 120))

    def test_includes_and_overrides(self):
        c = load_config([os.path.join(HERE, "configs/ablation/3_fusion.yaml")],
                        ["generation.temperature=0.4", "model.name=foo/bar"])
        self.assertTrue(c.fusion.enabled and c.retrieval.enabled and c.cache.enabled)
        self.assertFalse(c.constraints.enabled or c.tfams.enabled)
        self.assertEqual(c.generation.temperature, 0.4)
        self.assertEqual(c.model.name, "foo/bar")
        full = load_config([os.path.join(HERE, "configs/ablation/5_tfams.yaml")])
        self.assertTrue(full.tfams.enabled and full.constraints.enabled)
        with self.assertRaises(KeyError):
            load_config(None, ["cache.nope=1"])


class TestUncertainty(unittest.TestCase):
    def test_bounds(self):
        m = uncertainty_metrics([1.0] * 6)
        self.assertAlmostEqual(m["safe_score"], 0.0, places=6)      # uniform -> 0
        m = uncertainty_metrics([0.0, 50, 50, 50, 50, 50])
        self.assertGreater(m["safe_score"], 0.99)                   # peaked -> ~1
        m = uncertainty_metrics([1.0, 1.1], temperature=0.01)
        self.assertGreater(m["safe_score"], 0.9)


class TestConstraints(unittest.TestCase):
    def test_profile(self):
        p = parse_patient_profile("I have a BMI of 33 and type 2 diabetes and sleep apnea, am I eligible?")
        self.assertEqual(p.bmi, 33.0)
        self.assertIn("type 2 diabetes", p.comorbidities)
        self.assertIn("obstructive sleep apnea", p.comorbidities)  # old code's \\b regex never matched
        self.assertEqual(parse_patient_profile("BMI 41.5 kg").bmi, 41.5)

    def test_rules(self):
        p = parse_patient_profile("My BMI is 32. Can I get a sleeve?")
        v, d = check_rules("You are eligible for sleeve gastrectomy.", p)
        self.assertEqual(v, 1, d)
        v, _ = check_rules("You are not eligible based on BMI alone.", p)
        self.assertEqual(v, 0)
        v, _ = check_rules("Avoid NSAIDs such as ibuprofen after surgery.", parse_patient_profile("x"))
        self.assertEqual(v, 0)
        v, _ = check_rules("You can take ibuprofen right after surgery for pain.", parse_patient_profile("x"))
        self.assertEqual(v, 1)
        v, _ = check_rules("Do not skip your follow-up visits or vitamin labs.", parse_patient_profile("x"))
        self.assertEqual(v, 0)
        v, _ = check_rules("After a year you can stop taking vitamins.", parse_patient_profile("x"))
        self.assertEqual(v, 1)

    def test_rerank(self):
        p = parse_patient_profile("x")
        r = ConstraintReranker(0.5)
        c = r.rerank(["You can take ibuprofen right away.", "Use acetaminophen."], [1.0, 1.2], p)
        self.assertEqual(c[0].text, "Use acetaminophen.")            # -1.2 > -1.0 - 0.5
        c = r.rerank(["You can take ibuprofen right away.", "Use acetaminophen."], [1.0, 1.2], p,
                     enabled=False)
        self.assertEqual(c[0].violations, 0)
        self.assertEqual(c[0].text, "You can take ibuprofen right away.")


class TestPostprocess(unittest.TestCase):
    def test_sentence_boundary(self):
        t = " ".join(["This is sentence number %d." % i for i in range(40)])
        out = truncate_words(t, 120)
        self.assertLessEqual(len(out.split()), 120)
        self.assertTrue(out.endswith("."))

    def test_incomplete_tail(self):
        self.assertEqual(sanitize("Walk daily. Eat protein first and avoid"), "Walk daily.")
        self.assertEqual(sanitize("no sentence end at all"), "no sentence end at all")

    def test_persona_removed(self):
        self.assertEqual(sanitize("As a clinician, I recommend lifelong vitamins."), "I recommend lifelong vitamins.")
        self.assertEqual(sanitize("As your surgeon, protein comes first."), "Protein comes first.")

    def test_sanitize(self):
        q = "Is exercise helpful after bypass?"
        out = sanitize(f"assistant\n{q}\nAs an AI language model, I think yes. Exercise helps.", q)
        self.assertEqual(out, "I think yes. Exercise helps.")


class TestCache(unittest.TestCase):
    def test_lookup_and_eviction(self):
        with tempfile.TemporaryDirectory() as d:
            now = [1000.0]
            cfg = CacheConfig(dir=d, capacity=2, tau_c=0.7, top_k=1)
            c = SemanticCache(cfg, HashingEmbedder(), clock=lambda: now[0])
            a = c.add("vitamin b12 deficiency after gastric bypass", "doc A")
            c.add("sleeve gastrectomy reflux risk", "doc B")
            hits = c.lookup("vitamin b12 deficiency after gastric bypass surgery")
            self.assertEqual([h.entry_id for h in hits], [a])
            self.assertEqual(c.lookup("insurance coverage for revision"), [])
            now[0] += 3600 * 24
            c.add("protein intake after surgery", "doc C")   # evicts least-used (B)
            self.assertEqual(sorted(e.document for e in c.entries.values()), ["doc A", "doc C"])
            c2 = SemanticCache(cfg, HashingEmbedder(), clock=lambda: now[0])   # persistence
            self.assertEqual(len(c2), 2)


class TestFusion(unittest.TestCase):
    def docs(self):
        mk = lambda t, s: Document(text=t, source=s, keywords=extract_keywords(t))
        return [mk("Roux-en-Y gastric bypass improves type 2 diabetes remission rates.", "pubmed"),
                mk("Gastric bypass leads to diabetes remission in obese patients.", "pubmed"),
                mk("Roux-en-Y gastric bypass improves type 2 diabetes remission rates.", "web"),  # dup
                mk("Insurance coverage varies by state and plan.", "web"),
                mk("Sleeve gastrectomy may worsen reflux symptoms.", "cache")]

    def test_no_nan_and_dedup(self):
        gf = GraphFusion(FusionConfig(k=3), HashingEmbedder())
        r = gf.fuse(self.docs())
        self.assertEqual(r.debug["n_after_dedup"], 4)
        self.assertTrue(all(np.isfinite(r.all_scores)))
        self.assertGreater(max(r.all_scores) - min(r.all_scores), 1e-4)   # not flat
        self.assertEqual(len(r.selected), 3)

    def test_isolated_rows(self):
        att = RelationAttention(8, 4)
        H = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
        A = [torch.zeros(3, 3, dtype=torch.bool)] * 4
        self.assertTrue(torch.allclose(att(H, A), H))                   # no neighbours -> identity


class TestPubMedQuery(unittest.TestCase):
    def test_or_synonyms_and_relaxation(self):
        import datetime
        qs = build_queries(["sleeve gastrectomy", "reflux", "elderly"], 7, datetime.date(2026, 5, 1))
        self.assertIn('"gastric sleeve"[tiab] OR', qs[0])   # synonyms OR'd, not AND'd
        self.assertIn("2019/05/01", qs[0])
        self.assertEqual(len(qs), 3)                        # 3 concepts, 2 concepts, any-keyword


class TestCalibration(unittest.TestCase):
    def test_percentile(self):
        c = Calibration({"safe_score": [0.1, 0.2, 0.3, 0.4]})
        self.assertEqual(c.percentile("safe_score", 0.0), 0.0)
        self.assertEqual(c.percentile("safe_score", 1.0), 1.0)
        self.assertAlmostEqual(c.percentile("safe_score", 0.25), 0.5)
        self.assertAlmostEqual(c.percentile("safe_score", 0.2), 0.375)      # mid-rank tie
        self.assertEqual(c.percentile("tfams_stability", 0.07), 0.07)       # absent -> raw
        self.assertIsNone(c.percentile("safe_score", None))

    def test_group_distributions(self):
        rows = [{"uncertainty": {"safe_score": 0.001 * i}, "tfams": {"mode": m, "stability_raw": 0.05}}
                for i in range(30) for m in ("stable", "volatile")]
        rows += [{"uncertainty": {"safe_score": 0.1 + 0.001 * i}, "tfams": {"mode": "volatile"}}
                 for i in range(30)]
        c = Calibration.from_results(rows)
        self.assertEqual(len(c.dists["safe_score|stable"]), 30)
        self.assertEqual(c.reference("safe_score", "stable"), "safe_score|stable")
        self.assertEqual(c.percentile("safe_score", 0.05, group="stable"), 1.0)     # top of stable
        self.assertLess(c.percentile("safe_score", 0.05, group="volatile"), 0.6)    # mid of volatile
        self.assertEqual(c.reference("safe_score", "off"), "safe_score")            # pooled fallback
        small = Calibration({"safe_score": [0.1, 0.2], "safe_score|stable": [0.1]})
        self.assertEqual(small.reference("safe_score", "stable"), "safe_score")     # too few values

    def test_from_results_roundtrip(self):
        rows = [{"uncertainty": {"safe_score": 0.001 * i}, "tfams": {"stability": 0.03 + 0.001 * i,
                 "stability_raw": 0.05 + 0.001 * i}} for i in range(10)]
        c = Calibration.from_results(rows)
        self.assertEqual(len(c.dists["safe_score"]), 10)
        self.assertAlmostEqual(c.dists["tfams_stability"][0], 0.05)          # prefers raw
        with tempfile.TemporaryDirectory() as d:
            c.save(f"{d}/c.json")
            self.assertEqual(Calibration.load(f"{d}/c.json").dists, c.dists)


class TestTFAMSStats(unittest.TestCase):
    def test_stability(self):
        torch.manual_seed(0)
        stable = torch.full((10,), 5.0)
        snaps = []
        for k in range(4):
            vol = torch.rand(10) * 10
            snaps.append(FisherSnapshot(f"202{k}", "pubmed", 1, {"a": stable + 0.01 * k, "b": vol}, {}))
        st = StabilityStats.from_snapshots(snaps)
        self.assertGreater(float(st.s_hat["a"].float().mean()), float(st.s_hat["b"].float().mean()))
        self.assertTrue(0 <= float(st.s_hat["b"].min()) and float(st.s_hat["a"].max()) <= 1)

    def test_buckets(self):
        recs = [{"date": f"20{y}", "x": y} for y in (15, 22, 18, 10, 24, 12)]
        b = bucket_by_time(recs, "date", 3)
        self.assertEqual([t for t, _ in b], ["2012", "2018", "2024"])



class TestThoughtStrip(unittest.TestCase):
    def test_sanitize_drops_leaked_thought_block(self):
        from braggen.postprocess import sanitize
        self.assertEqual(sanitize("Yes, it helps [1].thought\nThe user wants...", max_words=100),
                         "Yes, it helps [1].")
        self.assertIn("thought that", sanitize("It is thought that it helps.", max_words=100))



class TestEnvExpansion(unittest.TestCase):
    def test_expand(self):
        from braggen.config import _expand_env
        os.environ["BRAGGEN_TEST_X"] = "/data/a"
        os.environ.pop("BRAGGEN_TEST_UNSET", None)
        self.assertEqual(_expand_env({"a": "${BRAGGEN_TEST_X}/b", "b": ["${BRAGGEN_TEST_UNSET:-d}"],
                                      "c": "${BRAGGEN_TEST_UNSET}", "n": 3}),
                         {"a": "/data/a/b", "b": ["d"], "c": None, "n": 3})


if __name__ == "__main__":
    unittest.main()
