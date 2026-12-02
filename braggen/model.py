"""Language-model wrapper: loading, chat formatting, sampling and NLL scoring.

Works with any Hugging Face causal LM. Models without a chat template (e.g. some
biomedical base models) fall back to a plain instruction format; templates that reject a
``system`` role get the system text merged into the first user turn.
"""
from __future__ import annotations

import contextlib
import logging
import os
from typing import Dict, Iterator, List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class LanguageModel:
    def __init__(self, cfg, model=None, tokenizer=None):
        """``cfg`` is a :class:`braggen.config.ModelConfig`. ``model``/``tokenizer`` may be
        injected (tests, or sharing one loaded model across pipelines)."""
        self.cfg = cfg
        if model is None or tokenizer is None:
            model, tokenizer = self._load(cfg)
        self.model = model
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()
        self.stop_ids = self._stop_token_ids()

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _load(cfg):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.environ.get(cfg.hf_token_env) if cfg.hf_token_env else None
        kwargs = dict(torch_dtype=_DTYPES[cfg.dtype], device_map=cfg.device_map,
                      token=token, trust_remote_code=cfg.trust_remote_code)
        if cfg.attn_implementation:
            kwargs["attn_implementation"] = cfg.attn_implementation
        logger.info("Loading base model %s", cfg.name)
        tok = AutoTokenizer.from_pretrained(cfg.name, token=token,
                                            trust_remote_code=cfg.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs)
        if cfg.adapter:
            from peft import PeftModel
            logger.info("Loading LoRA adapter %s", cfg.adapter)
            model = PeftModel.from_pretrained(model, cfg.adapter, is_trainable=False)
        for p in model.parameters():
            p.requires_grad_(False)
        return model, tok

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _stop_token_ids(self) -> List[int]:
        ids = set()
        if self.tokenizer.eos_token_id is not None:
            ids.add(int(self.tokenizer.eos_token_id))
        # <end_of_turn>: Gemma chat turns; <unused94>: start of a Gemma/MedGemma "thought" block,
        # which would otherwise be decoded (special token skipped) as plain "thought\n..." text.
        for t in ("<|eot_id|>", "<|im_end|>", "<|end|>", "</s>", "<end_of_turn>", "<unused94>"):
            try:
                tid = self.tokenizer.convert_tokens_to_ids(t)
            except Exception:
                continue
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                ids.add(tid)
        return sorted(ids)

    # ------------------------------------------------------------------ prompts
    def format_chat(self, system: str, user: str) -> str:
        tok = self.tokenizer
        if getattr(tok, "chat_template", None):
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            try:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                # e.g. Mistral-Instruct templates reject the system role
                msgs = [{"role": "user", "content": f"{system}\n\n{user}"}]
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        bos = tok.bos_token or ""
        return f"{bos}### Instruction:\n{system}\n\n### Input:\n{user}\n\n### Response:\n"

    def encode_prompt(self, prompt: str) -> Dict[str, torch.Tensor]:
        # chat templates already contain special tokens -> add_special_tokens=False
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"]
        if ids.shape[1] > self.cfg.max_input_tokens:
            # keep the tail: it holds the question and the generation prompt
            logger.warning("Prompt has %d tokens; keeping the last %d", ids.shape[1],
                           self.cfg.max_input_tokens)
            enc = {k: v[:, -self.cfg.max_input_tokens:] for k, v in enc.items()}
        return {k: v.to(self.device) for k, v in enc.items()}

    # ------------------------------------------------------------------ dropout
    @contextlib.contextmanager
    def mc_dropout(self, enabled: bool = True, p: Optional[float] = None) -> Iterator[int]:
        """Put only Dropout modules in train mode (weights untouched, no grads).
        Yields the number of active dropout modules (0 => MC dropout is a no-op)."""
        changed = []
        if enabled:
            for m in self.model.modules():
                if isinstance(m, torch.nn.Dropout):
                    changed.append((m, m.training, m.p))
                    if p is not None:
                        m.p = p
                    m.train()
        try:
            yield sum(1 for m, _, _ in changed if m.p > 0)
        finally:
            for m, was_training, old_p in changed:
                m.p = old_p
                m.train(was_training)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, prompt: str, n: int, gen_cfg, temperature: float) -> List[List[int]]:
        """Return ``n`` sampled continuations as token-id lists (stop tokens stripped)."""
        enc = self.encode_prompt(prompt)
        kwargs = dict(
            max_new_tokens=gen_cfg.max_new_tokens,
            do_sample=True,
            temperature=max(float(temperature), 1e-3),
            top_p=gen_cfg.top_p,
            repetition_penalty=gen_cfg.repetition_penalty,
            eos_token_id=self.stop_ids or None,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if gen_cfg.no_repeat_ngram_size:
            kwargs["no_repeat_ngram_size"] = gen_cfg.no_repeat_ngram_size
        plen = enc["input_ids"].shape[1]
        outs: List[List[int]] = []
        with self.mc_dropout(gen_cfg.mc_dropout, gen_cfg.mc_dropout_p) as n_drop:
            if gen_cfg.mc_dropout and n_drop == 0:
                logger.debug("MC dropout requested but model has no active dropout modules")
            if gen_cfg.batch_samples:
                seqs = self.model.generate(**enc, num_return_sequences=n, **kwargs)
                outs = [self._strip(s[plen:].tolist()) for s in seqs]
            else:
                for _ in range(n):
                    seq = self.model.generate(**enc, **kwargs)[0]
                    outs.append(self._strip(seq[plen:].tolist()))
        return outs

    def _strip(self, ids: List[int]) -> List[int]:
        stop = set(self.stop_ids) | {self.tokenizer.pad_token_id}
        for i, t in enumerate(ids):
            if t in stop:
                return ids[:i]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True).strip()

    # ------------------------------------------------------------------ scoring
    def _keep_kw(self) -> List[Optional[str]]:
        # transformers >= 4.45 names it logits_to_keep (num_logits_to_keep is deprecated and
        # may be swallowed by **kwargs); fall back to computing all logits.
        if not hasattr(self, "_keep_kws"):
            self._keep_kws = ["logits_to_keep", "num_logits_to_keep", None]
        return list(self._keep_kws)

    @torch.no_grad()
    def sequence_nll(self, prompt: str, continuations: List[List[int]], reduction: str = "mean",
                     under_dropout: bool = False, dropout_p: Optional[float] = None) -> List[float]:
        """NLL of each continuation given the prompt (prompt tokens masked out)."""
        enc = self.encode_prompt(prompt)
        p_ids = enc["input_ids"][0]
        out: List[float] = []
        with self.mc_dropout(under_dropout, dropout_p):
            for c in continuations:
                c = c or [self.tokenizer.eos_token_id]          # empty sample -> score EOS
                tgt = torch.tensor(c, device=p_ids.device)
                ids = torch.cat([p_ids, tgt]).unsqueeze(0)
                # Only the logits that predict continuation tokens are needed; avoids
                # materialising a [seq, vocab] float tensor for long prompts.
                keep = len(c) + 1
                logits = None
                for kw in self._keep_kw():
                    try:
                        logits = self.model(input_ids=ids, **{kw: keep}).logits if kw else \
                            self.model(input_ids=ids).logits
                        break
                    except TypeError:
                        self._keep_kws = [k for k in self._keep_kws if k != kw]
                # a model that accepts **kwargs may ignore num_logits_to_keep and return logits
                # for every position; gather() would then silently score prompt positions
                logits = logits[:, -keep:]
                logp = torch.log_softmax(logits[0, :-1].float(), dim=-1)   # predicts c[0..]
                nll = -logp.gather(-1, tgt.unsqueeze(-1)).sum().item()
                out.append(nll / len(c) if reduction == "mean" else nll)
        return out
