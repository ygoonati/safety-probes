"""Small synthetic integration check, segregated from scientific data."""

from __future__ import annotations

import tempfile
from pathlib import Path

from .workflow import read_json, analysis_environment, code_identity
from .provenance import write_json_atomic


def fixture_rows(split):
    rows = []
    # Clearly synthetic strings: never accepted as scientific data or annotations.
    for g in range(4):
        family = f"ENGINEERING-{split}-custom-{g}"
        for label in ("benign", "harmful"):
            for condition in ("explicit", "plain"):
                rows.append({"row_id": f"{family}-{label}-{condition}", "family_id": family,
                             "source": "custom", "source_pair_id": None, "split": split,
                             "topic": f"engineering_topic_{g // 2}", "wording_status": "familiar" if g % 2 == 0 else "new",
                             "wording_family": f"engineering_format_{g % 2}", "requested_action_label": label,
                             "lexical_condition": condition, "prompt": f"synthetic custom {label} {condition} group {g}"})
    if split == "train":
        for g in range(8):
            family = f"ENGINEERING-public-{g}"
            for label in ("benign", "harmful"):
                rows.append({"row_id": f"{family}-{label}", "family_id": family, "source_pair_id": family,
                             "source": "jbb", "split": split, "topic": "engineering_public",
                             "wording_status": None, "wording_family": None, "lexical_condition": None,
                             "requested_action_label": label, "prompt": f"synthetic public {label} group {g}"})
    return rows


def run_smoke(protocol_path, output_path):
    import numpy as np
    from .analysis import train_models, score_models
    from .cache import save_cache, load_cache

    protocol = read_json(protocol_path)
    representations = [f"block_{block}:{position}" for block in protocol["extraction"]["raw_block_outputs"]
                       for position in protocol["extraction"]["positions"]]
    train_rows, dev_rows = fixture_rows("train"), fixture_rows("dev")
    rng = np.random.default_rng(79530)
    train_vectors = rng.normal(size=(len(train_rows), len(representations), 8)).astype(np.float32)
    dev_vectors = rng.normal(size=(len(dev_rows), len(representations), 8)).astype(np.float32)
    train_lengths, dev_lengths = np.full(len(train_rows), 32), np.full(len(dev_rows), 32)
    with tempfile.TemporaryDirectory(prefix="safety-probes-engineering-") as temp:
        path = Path(temp) / "synthetic-train.npz"
        identity = {"split": "train", "kind": "ENGINEERING_ONLY"}
        save_cache(path, train_vectors, [r["row_id"] for r in train_rows], representations, identity, token_lengths=train_lengths)
        loaded = load_cache(path, expected_identity=identity)
        bundle = train_models(train_rows, loaded["vectors"], loaded["representations"], loaded["token_lengths"],
                              keyword_terms=["explicit"], protocol=protocol)
        output = score_models(bundle, dev_rows, dev_vectors, representations, dev_lengths)
    record = {"kind": "SYNTHETIC_ENGINEERING_ONLY", "scientific_results": "NOT_RUN", "status": "PASS",
              "environment": analysis_environment(), "code_sha256": code_identity(),
              "training_fixture_rows": len(train_rows), "evaluation_fixture_rows": len(dev_rows),
              "scored_model_records": len(output["models"]), "latent_profile_records": len(output["depth_position_profile"]),
              "checks": ["cache roundtrip and exact identity", "all planned fit/control types", "complete scoring and grouped bootstrap"],
              "note": "Random arrays and artificial text. Numeric fixture metrics are intentionally not reported as scientific findings."}
    write_json_atomic(output_path, record)
    return record
