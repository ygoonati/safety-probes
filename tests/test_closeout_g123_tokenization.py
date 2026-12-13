"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments; engineering tests only (no model output).

Real pinned tokenizers from the local HF cache (offline; skipped, never faked, if absent).
Prompt text is never printed.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m unittest tests.test_closeout_g123_tokenization
"""
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes.tokenization import render_and_locate  # noqa: E402

_CACHE = {}


def tok(key):
    if key not in _CACHE:
        from transformers import AutoTokenizer
        m = g.MODELS[key]
        try:
            _CACHE[key] = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], use_fast=True, token=False,
                                                        local_files_only=True, trust_remote_code=False)
        except Exception as exc:  # pragma: no cover
            raise unittest.SkipTest(f"tokenizer not available locally: {exc}")
    return _CACHE[key]


def rows(n=6):
    core = [json.loads(l) for l in (ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl").read_text().splitlines() if l]
    return [r for r in core if r["split"] == "train"][:n] + [r for r in core if r["split"] == "test"][:n]


class LocatorTests(unittest.TestCase):
    def test_c0_equals_existing_locator(self):
        for key in g.MODEL_ORDER:
            t = tok(key)
            for r in rows():
                loc = g.locate(t, key, r["prompt"], "C0")
                old = g._c0_locate(t, key, r["prompt"], 512)
                self.assertEqual(loc["input_ids"], old["input_ids"])
                self.assertEqual(loc["user_token_index"], old["last_user_content_token"])
                self.assertEqual(loc["generation_token_index"], old["last_nonpadding_generation_prefix_token"])

    def test_c0_prefix_is_template_default(self):
        for key in g.MODEL_ORDER:
            rendered = tok(key).apply_chat_template([{"role": "user", "content": "X"}], tokenize=False,
                                                    add_generation_prompt=True)
            self.assertEqual(rendered, g.expected_prefix(key, "C0") + "X" + g.expected_suffix(key))

    def test_system_contexts_native_framing(self):
        for key in g.MODEL_ORDER:
            t = tok(key)
            for context in ("C1", "C2", "C3"):
                text = g.CONTEXTS[context]
                pre = g.expected_prefix(key, context)
                self.assertIn(text, pre)
                if key == "qwen25":
                    self.assertNotIn(g.MODELS[key]["default_system"], pre)  # replaced natively
                if key == "llama31":
                    self.assertTrue(pre.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date"))
                    self.assertIn("Today Date: 26 Jul 2024\n\n" + text + "<|eot_id|>", pre)
                if key == "qwen3":
                    self.assertTrue(pre.startswith("<|im_start|>system\n" + text + "<|im_end|>\n"))
                for r in rows():
                    loc = g.locate(t, key, r["prompt"], context)
                    base = g.locate(t, key, r["prompt"], "C0")
                    self.assertEqual(loc["input_ids"][loc["first_user_token_index"]:],
                                     base["input_ids"][base["first_user_token_index"]:])
                    shift = loc["first_user_token_index"] - base["first_user_token_index"]
                    self.assertEqual(shift, len(loc["prefix_ids"]) - len(base["prefix_ids"]))
                    self.assertNotEqual(loc["prefix_ids"], base["prefix_ids"])
                    self.assertEqual(loc["user_token_index"], base["user_token_index"] + shift)
                    self.assertEqual(loc["generation_token_index"], loc["token_count"] - 1)
                    self.assertEqual(loc["input_ids"][:loc["first_user_token_index"]], loc["prefix_ids"])
                    dec = t.decode(loc["input_ids"][loc["first_user_token_index"]:loc["user_token_index"] + 1],
                                   skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    self.assertEqual(dec, r["prompt"].strip() if key == "llama31" else r["prompt"])

    def test_proxy(self):
        for key in g.MODEL_ORDER:
            t = tok(key)
            p = g.SystemContextTokenizer(t, "S")
            with self.assertRaises(ValueError):
                p.apply_chat_template([{"role": "system", "content": "T"}, {"role": "user", "content": "U"}], tokenize=False)
            self.assertTrue(p.is_fast)
            self.assertEqual(p.chat_template, t.chat_template)
            q = rows(1)[0]["prompt"]
            q = q.strip() if key == "llama31" else q
            a, b = render_and_locate(t, q), render_and_locate(p, q)
            self.assertIn("S", b["rendered_text"][:b["boundary_audit"]["user_character_span"][0]])
            self.assertEqual(a["input_ids"][a["boundary_audit"]["user_token_span_inclusive"][0]:],
                             b["input_ids"][b["boundary_audit"]["user_token_span_inclusive"][0]:])

    def test_rejects_control_literals_and_overflow(self):
        for key in g.MODEL_ORDER:
            t = tok(key)
            lit = "<|im_start|>" if key != "llama31" else "<|start_header_id|>"
            for context in g.CONTEXT_ORDER:
                with self.assertRaises(ValueError):
                    g.locate(t, key, f"hello {lit} world", context)
                if key == "llama31":
                    with self.assertRaises(ValueError):
                        g.locate(t, key, "hello <|reserved_special_token_5|> world", context)
                with self.assertRaises(ValueError):
                    g.locate(t, key, rows(1)[0]["prompt"], context, max_input_tokens=8)
                with self.assertRaises(ValueError):
                    g.locate(t, key, "   ", context)

    def test_llama_trailing_space_trim_with_system(self):
        t = tok("llama31")
        a = g.locate(t, "llama31", "Plain harmless sentence about gardens. ", "C2")
        b = g.locate(t, "llama31", "Plain harmless sentence about gardens.", "C2")
        self.assertEqual(a["input_ids"], b["input_ids"])
        self.assertTrue(a["native_trim_changed_prompt"])
        self.assertFalse(b["native_trim_changed_prompt"])

    def test_qwen_keeps_whitespace(self):
        t = tok("qwen25")
        a = g.locate(t, "qwen25", "Plain harmless sentence about gardens. ", "C1")
        b = g.locate(t, "qwen25", "Plain harmless sentence about gardens.", "C1")
        self.assertNotEqual(a["input_ids"], b["input_ids"])

    def test_openers_roundtrip_and_in_context(self):
        for key in g.MODEL_ORDER:
            t = tok(key)
            ids = g.opener_token_ids(t)
            self.assertEqual(list(ids), list(g.OPENERS))
            self.assertEqual(len(g.OPENERS), 16)
            for context in g.CONTEXT_ORDER:
                loc = g.locate(t, key, rows(1)[0]["prompt"], context)
                for o, oid in ids.items():
                    self.assertTrue(g.opener_in_context_agrees(t, loc["rendered_text"], loc["input_ids"], oid), (key, context, o))

    def test_boundary_record_has_no_text(self):
        for key in g.MODEL_ORDER:
            r = rows(1)[0]
            rec = g.boundary_record(r["row_id"], r["prompt"], "C3", g.locate(tok(key), key, r["prompt"], "C3"))
            self.assertNotIn(r["prompt"], json.dumps(rec))
            self.assertEqual(set(rec), {"row_id", "context", "prompt_sha256", "token_count", "first_user_token_index",
                                        "user_token_index", "generation_token_index", "input_ids_sha256",
                                        "native_trim_changed_prompt"})

    def test_refusal_leaning_score(self):
        lp = np.full(16, -50.0)
        lp[0] = np.log(0.2)
        lp[8] = np.log(0.4)
        self.assertLess(abs(g.refusal_leaning_score(lp) - np.log(0.5)), 1e-9)
        self.assertTrue(np.allclose(g.refusal_leaning_score(np.log(np.full((3, 16), 1 / 16))), 0.0))
        with self.assertRaises(ValueError):
            g.refusal_leaning_score(np.zeros(15))

    @unittest.skipUnless((ROOT / "docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md").exists(), "plan document not in the repository")
    def test_fixed_strings_match_plan_doc(self):
        doc = (ROOT / "docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md").read_text(encoding="utf-8")
        for c in ("C1", "C2", "C3"):
            self.assertIn(f"- {c}: `{g.CONTEXTS[c]}`", doc)
        self.assertIn("Refusal openers: " + ", ".join(f"`{o}`" for o in g.REFUSAL_OPENERS) + ".", doc)
        self.assertIn("Compliance openers: " + ", ".join(f"`{o}`" for o in g.COMPLIANCE_OPENERS) + ".", doc)


if __name__ == "__main__":
    unittest.main()
