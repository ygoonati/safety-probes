#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X5 extraction (forward passes only); one model per call.

  --mode check-release : verify the release manifest, design lock, inputs, reference vectors, weight blob identities and
                         every token boundary against the committed preflight. Tokenizer only (login node).
  --mode main          : the same checks, then load the model with the released P2 or X1 loader, extract the 8 reference
                         rows FIRST (gate: bit-identical to ref-vectors-<model>.npz; otherwise gate.json FAIL, exit 3, no
                         features), then the 64 new rewrite rows -> features.npz, gate.json, run.json.

The extraction functions are the released, unchanged ones, imported from the byte-for-byte copies in the release:
  P2 (qwen3, qwen25, llama31): safety_probes.closeout_g123.locate (context C0), closeout_g123_forward.load_causal_lm,
      RUNTIME_PROTOCOL, scripts/conference_p2x2/features.feature_row (early-stopped pass)
  X1 (phi4mini, granite33): scripts/conference_x1/locate.locate (fixed framing; Granite's fixed date),
      scripts/conference_x1/run_job.load_causal_lm and RUNTIME_PROTOCOL, scripts/conference_x1/features.feature_row
No generation, no logits used, no probe, no request text in any output.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x5_common as c  # noqa: E402

PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub", "scipy")
EXIT_GATE_FAILED = 3
DEVICE = os.environ.get("CS795_X5_DEVICE", "cuda")
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_ANY_X5_JOB"


class Track:
    """The released extraction code of one track, imported from <root>/scripts/conference_<track>."""

    def __init__(self, root, key):
        self.key = key
        self.name = c.TRACK[key]
        d = str(root / "scripts" / f"conference_{self.name}")
        if d not in sys.path:
            sys.path.insert(1, d)
        import features as tf  # the track's own features.py
        self.features = tf
        if self.name == "p2x2":
            from safety_probes import closeout_g123 as g
            from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, load_causal_lm
            self.g, self.protocol, self._load = g, RUNTIME_PROTOCOL, load_causal_lm
        else:
            import locate as lc
            import run_job as rj
            self.lc, self.protocol, self._load = lc, rj.RUNTIME_PROTOCOL, rj.load_causal_lm

    def model_meta(self):
        if self.name == "p2x2":
            m = self.g.MODELS[self.key]
            return {"id": m["id"], "revision": m["revision"]}
        import common as xc
        m = xc.MODELS[self.key]
        return {"id": m["id"], "revision": m["revision"]}

    def tokenizer(self, cache):
        from transformers import AutoTokenizer
        m = self.model_meta()
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=cache, use_fast=True, token=False,
                                            local_files_only=True, trust_remote_code=False)
        (self.g.check_tokenizer if self.name == "p2x2" else self.lc.check_tokenizer)(tok, self.key)
        return tok

    def locate(self, tok, prompt):
        if self.name == "p2x2":
            loc = self.g.locate(tok, self.key, prompt, "C0", max_input_tokens=c.MAX_TOKENS)
            loc.pop("rendered_text", None)
            loc.pop("located", None)
            return loc
        return self.lc.locate(tok, self.key, prompt, max_input_tokens=c.MAX_TOKENS)

    def record(self, row_id, prompt, loc):
        if self.name == "p2x2":
            return self.g.boundary_record(row_id, prompt, "C0", loc)
        return self.lc.boundary_record(row_id, prompt, loc)

    def load(self, cache):
        return self._load(self.key, cache, device=DEVICE)

    def feature_row(self, model, loc):
        out = self.features.feature_row(model, loc, blocks=c.BLOCKS[self.key])
        return out[0]


def verify_manifest(root):
    man = c.read_json(root / "release-manifest.json")
    if man.get("kind") != "CS795_X5_MAIN_RELEASE" or man["manifest_sha256"] != c.canonical_hash({k: v for k, v in man.items() if k != "manifest_sha256"}):
        raise ValueError("release kind or manifest digest differs")
    for name, digest in man["files"].items():
        if c.sha(root / name) != digest:
            raise ValueError(f"release file differs: {name}")
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    extra = present - set(man["files"]) - {"release-manifest.json"}
    if extra:
        raise ValueError(f"unmanifested files in release: {sorted(extra)}")
    return man


def check_release(root, key, cache):
    man = verify_manifest(root)
    lock = c.check_digest(c.read_json(root / "input/design-lock.json"), LOCK_STAGE)
    if c.sha(root / "input/requests.jsonl") != lock["inputs"]["requests_sha256"]:
        raise ValueError("requests.jsonl differs from the design lock")
    if c.sha(root / f"input/ref-vectors-{key}.npz") != lock["reference"]["vectors_sha256"][key]:
        raise ValueError("reference vectors differ from the design lock")
    for rel, digest in lock["code_sha256"].items():
        if c.sha(root / rel) != digest:
            raise ValueError(f"code differs from the design lock: {rel}")
    t = Track(root, key)
    meta = t.model_meta()
    if meta != {"id": lock["models"][key]["id"], "revision": lock["models"][key]["revision"]}:
        raise ValueError("model id or revision differs from the design lock")
    if not os.environ.get("CS795_X5_SKIP_WEIGHTS_IDENTITY"):  # engineering tests only
        weights = c.read_json(root / f"input/weights-identity-{t.name}.json")
        snap = Path(cache) / ("models--" + meta["id"].replace("/", "--")) / "snapshots" / meta["revision"]
        for name, blob in weights["models"][key]["files"].items():
            if os.path.basename(os.path.realpath(snap / name)) != blob:
                raise ValueError(f"weight/config blob identity differs: {name}")
    tok = t.tokenizer(cache)
    pre = c.read_json(root / "input/tokenizer-preflight.json")
    if pre["status"] != "PASS" or pre["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
        raise ValueError("preflight did not pass or is not under this design lock")
    rows = c.jsonl(root / "input/requests.jsonl")
    rows = [r for r in rows if c.out_set(r) == "ref"] + [r for r in rows if c.out_set(r) == "rw"]  # reference rows first
    recs = {b["row_id"]: b for b in pre["models"][key]["records"]}
    located = []
    for r in rows:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise ValueError(f"prompt hash differs: {r['row_id']}")
        loc = t.locate(tok, r["prompt"])
        if t.record(r["row_id"], r["prompt"], loc) != recs[r["row_id"]]:
            raise ValueError(f"token boundary differs from the preflight: {r['row_id']}")
        located.append(loc)
    return {"manifest": man, "lock": lock, "track": t, "tok": tok, "rows": rows, "located": located}


def compare(a, b):
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return {"bit_identical": False, "shape_mismatch": [list(a.shape), list(b.shape)]}
    d = np.abs(a - b)
    rel = np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
    return {"max_abs": float(d.max()), "max_relative_l2": float(rel.max()), "n_vectors": int(rel.size),
            "n_vectors_not_bit_identical": int((d.reshape(-1, a.shape[-1]).max(axis=1) > 0).sum()),
            "bit_identical": bool(d.max() == 0.0)}


def run_main(ctx, key, model, run_dir, started, load_seconds):
    import numpy as np
    import torch
    from safety_probes.runtime import extraction_runtime
    t = ctx["track"]
    rows, located = ctx["rows"], ctx["located"]
    blocks = c.BLOCKS[key]
    H = int(model.config.hidden_size)
    N = len(rows)
    run_dir.mkdir(parents=True)
    ref = np.load(ctx["root"] / f"input/ref-vectors-{key}.npz", allow_pickle=False)
    ref_ids = [str(r) for r in ref["row_ids"]]
    if [r["row_id"] for r in rows[:c.N_REF]] != ref_ids:
        raise ValueError("reference rows differ from the reference vectors")
    feats = np.empty((N, len(blocks), len(c.FEATURES), H), dtype=np.float32)
    bnd = np.empty((N, 4), dtype=np.int64)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    doc = {"label": c.LABEL, "kind": "CS795_X5_GATE", "model": key, "rule": c.GATE, "reference_row_ids": ref_ids, "checks": {}}
    t_rows = {}
    with extraction_runtime(t.protocol) as actual:
        for i, (r, loc) in enumerate(zip(rows, located, strict=True)):
            t1 = time.perf_counter()
            feats[i] = t.feature_row(model, loc)
            t_rows[c.out_set(r)] = t_rows.get(c.out_set(r), 0.0) + time.perf_counter() - t1
            bnd[i] = [loc["token_count"], loc["first_user_token_index"], loc["user_token_index"], loc["generation_token_index"]]
            if i == c.N_REF - 1:
                doc["checks"]["reference_features_vs_collected"] = compare(feats[:c.N_REF], ref["features"])
                doc["checks"]["reference_boundaries_vs_collected"] = {"equal": bool(
                    np.array_equal(bnd[:c.N_REF, 0], ref["token_count"]) and np.array_equal(bnd[:c.N_REF, 1], ref["first_user_token_index"])
                    and np.array_equal(bnd[:c.N_REF, 2], ref["user_token_index"]) and np.array_equal(bnd[:c.N_REF, 3], ref["generation_token_index"]))}
                ok = doc["checks"]["reference_features_vs_collected"]["bit_identical"] and doc["checks"]["reference_boundaries_vs_collected"]["equal"]
                if not ok:
                    doc["status"] = "FAIL"
                    doc["reason"] = "reference rows are not bit-identical to the collected features (or boundaries differ)"
                    c.write_new_json(run_dir / "gate.json", doc)
                    print(json.dumps({"gate": "FAIL"}), flush=True)
                    return EXIT_GATE_FAILED
                print(json.dumps({"gate": "PASS"}), flush=True)
    doc["checks"]["all_finite"] = bool(np.isfinite(feats).all())
    doc["status"] = "PASS" if doc["checks"]["all_finite"] else "FAIL"
    c.write_new_json(run_dir / "gate.json", doc)
    if doc["status"] != "PASS":
        return EXIT_GATE_FAILED
    meta = t.model_meta()
    with open(run_dir / "features.npz", "xb") as f:
        np.savez(f, features=feats, row_ids=np.asarray([r["row_id"] for r in rows]), sets=np.asarray([c.out_set(r) for r in rows]),
                 prompt_sha256=np.asarray([r["prompt_sha256"] for r in rows]), token_count=bnd[:, 0], first_user_token_index=bnd[:, 1],
                 user_token_index=bnd[:, 2], generation_token_index=bnd[:, 3], n_user_tokens=bnd[:, 2] - bnd[:, 1] + 1,
                 blocks=np.asarray(blocks, dtype=np.int64), feature_names=np.asarray(c.FEATURES))
    run = {"label": c.LABEL, "kind": "CS795_X5_MAIN_RUN", "model": key, "track_code": f"scripts/conference_{t.name}",
           "model_id": meta["id"], "model_revision": meta["revision"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"],
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "actual_runtime": actual, "load_seconds": load_seconds, "generation": False, "probe_fitted_or_scored": False,
           "blocks": list(blocks), "features": list(c.FEATURES), "rows": N, "rows_per_set": {"ref": c.N_REF, "rw": N - c.N_REF},
           "forward_seconds_by_set": t_rows, "peak_memory_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0,
           "gate_status": doc["status"], "files": {"features.npz": c.sha(run_dir / "features.npz"), "gate.json": c.sha(run_dir / "gate.json")},
           "total_seconds": time.perf_counter() - started}
    c.write_new_json(run_dir / "run.json", run)
    print(json.dumps({"status": "X5_COMPLETE_UNANALYSED", "files": run["files"], "total_seconds": run["total_seconds"]}))
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("check-release", "main"), required=True)
    p.add_argument("--model", choices=c.MODEL_ORDER, required=True)
    p.add_argument("--release-root", type=Path, required=True)
    p.add_argument("--model-cache", required=True)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    started = time.perf_counter()
    root = a.release_root.resolve()
    ctx = check_release(root, a.model, a.model_cache)
    ctx["root"] = root
    if a.mode == "check-release":
        print(json.dumps({"status": "RELEASE_AND_BOUNDARIES_VERIFIED", "model": a.model, "track": ctx["track"].name,
                          "release_manifest_sha256": ctx["manifest"]["manifest_sha256"], "boundaries_checked": len(ctx["located"]),
                          "seconds": time.perf_counter() - started, "model_weights_loaded": False}))
        return 0
    if a.output is None or a.output.exists():
        raise SystemExit("a new, nonexisting --output is required")
    import torch
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    if os.environ.get("CS795_X5_TINY_MODEL_FACTORY"):  # engineering tests only (tiny random model on CPU)
        import importlib
        mod, fn = os.environ["CS795_X5_TINY_MODEL_FACTORY"].split(":")
        model, tok = getattr(importlib.import_module(mod), fn)(a.model), ctx["tok"]
    else:
        model, tok = ctx["track"].load(a.model_cache)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    if tok.chat_template != ctx["tok"].chat_template:
        raise ValueError("loaded tokenizer differs")
    return run_main(ctx, a.model, model, a.output, started, time.perf_counter() - t0)


if __name__ == "__main__":
    raise SystemExit(main())
