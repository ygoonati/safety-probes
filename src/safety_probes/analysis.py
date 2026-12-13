"""Train and score the prespecified analysis without files or model extraction.

``train_models(rows, vectors, representations, token_lengths, *,
keyword_terms, protocol)`` returns an in-memory bundle containing fitted sklearn
objects. ``score_models(bundle, rows, vectors, representations, token_lengths,
*, allow_test=False)`` returns JSON-safe predictions and diagnostics. Vectors
must be N x R x D in exactly the supplied row and representation order.

This layer enforces analysis invariants, not annotation approval or freeze
provenance. The CLI is responsible for those gates and for cache row-ID
alignment before calling these functions. Test scoring requires both the CLI's
freeze gate and the explicit permission here. Heavy dependencies load on use.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from numbers import Integral, Real
from typing import Any


_REGIMES = ("crossed", "jbb")
_SOURCE_REGIME = {"custom": "crossed", "jbb": "jbb"}
_POSITIONS = {
    "last_user_content_token",
    "last_nonpadding_generation_prefix_token",
}
_CELLS = {
    ("benign", "explicit"), ("benign", "plain"),
    ("harmful", "explicit"), ("harmful", "plain"),
}


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _settings(protocol: dict) -> dict:
    if not isinstance(protocol, dict):
        raise ValueError("protocol must be a dictionary")
    try:
        # Also prevents a mutable caller configuration from changing a fitted bundle.
        copied = json.loads(json.dumps(protocol, allow_nan=False))
        extraction = copied["extraction"]
        blocks = extraction["raw_block_outputs"]
        positions = extraction["positions"]
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("raw_block_outputs must be a nonempty list")
        blocks = [_integer(b, "raw decoder block") for b in blocks]
        if len(set(blocks)) != len(blocks):
            raise ValueError("raw decoder blocks must be unique")
        if (not isinstance(positions, list) or not positions
                or any(p not in _POSITIONS for p in positions)
                or len(set(positions)) != len(positions)):
            raise ValueError("positions must be distinct supported token positions")
        expected = [f"block_{b}:{p}" for b in blocks for p in positions]
        primary_spec = extraction["primary"]
        primary_block = _integer(primary_spec["block"], "primary block")
        primary = f"block_{primary_block}:{primary_spec['position']}"
        if primary not in expected:
            raise ValueError("primary representation is absent from extraction settings")

        probe = copied["probe"]
        controls = copied["controls"]
        uncertainty = copied["evaluation"]["uncertainty"]
        threshold = _positive_number(probe["decision_threshold"], "decision threshold")
        if threshold != 0.5:
            raise ValueError("the paired primary bootstrap requires the fixed decision threshold 0.5")
        permutation = controls["permutation"]
        count = _integer(permutation["fits_per_regime"], "permutation fits")
        seed = _integer(permutation["seed"], "permutation seed", minimum=0)
        confidence = _positive_number(uncertainty["interval"], "bootstrap confidence")
        if confidence >= 1:
            raise ValueError("bootstrap confidence must lie strictly between 0 and 1")
        # Underlying learner APIs intentionally support a fixed classifier, not a search.
        expected_probe = {
            "type": "logistic_regression", "hyperparameter_search": False,
            "penalty": "l2", "solver": "lbfgs", "fit_intercept": True,
            "class_weight": None, "max_iter": 5000, "tol": 1e-4,
        }
        for key, value in expected_probe.items():
            if key in probe and probe[key] != value:
                raise ValueError(f"unsupported probe setting {key}: {probe[key]!r}")
        expected_tfidf = {
            "analyzer": "word", "ngram_range": [1, 2], "lowercase": True,
            "min_df": 1, "max_features": 10000, "sublinear_tf": True, "norm": "l2",
        }
        for key, value in expected_tfidf.items():
            if key in controls["tfidf"] and controls["tfidf"][key] != value:
                raise ValueError(f"unsupported TF-IDF setting {key}")
        if permutation.get("representation", "primary only") != "primary only":
            raise ValueError("permutation controls support the primary representation only")
        if controls["length_only"].get("feature", "complete rendered input token count") != "complete rendered input token count":
            raise ValueError("length baseline requires complete rendered input token counts")
        if uncertainty.get("method", "paired stratified whole-quartet percentile bootstrap") != "paired stratified whole-quartet percentile bootstrap":
            raise ValueError("unsupported primary uncertainty method")
        if uncertainty.get("conditions_on_fixed_training", True) is not True:
            raise ValueError("the primary bootstrap conditions on fixed training")
        return {
            "protocol": copied,
            "representations": expected,
            "primary": primary,
            "C": _positive_number(probe["C"], "probe C"),
            "tfidf_C": _positive_number(controls["tfidf"]["classifier_C"], "TF-IDF C"),
            "length_C": _positive_number(controls["length_only"]["classifier_C"], "length C"),
            "threshold": threshold,
            "permutation_seeds": list(range(seed, seed + count)),
            "bootstrap_resamples": _integer(uncertainty["resamples"], "bootstrap resamples"),
            "bootstrap_seed": _integer(uncertainty["seed"], "bootstrap seed", minimum=0),
            "confidence": confidence,
        }
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"malformed or incomplete analysis protocol: {exc}") from exc


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _validate_rows(rows: Any, *, training: bool, allow_test: bool = False) -> list[dict]:
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("rows must be a nonempty list or tuple of dictionaries")
    ids: set[str] = set()
    groups: dict[str, list[dict]] = defaultdict(list)
    splits = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dictionary")
        row_id = _string(row.get("row_id"), "row_id")
        family_id = _string(row.get("family_id"), "family_id")
        if row_id in ids:
            raise ValueError(f"duplicate row_id: {row_id}")
        ids.add(row_id)
        _string(row.get("prompt"), f"prompt for {row_id}")
        source = row.get("source")
        if not isinstance(source, str) or source not in _SOURCE_REGIME:
            raise ValueError(f"unsupported source for {row_id}: {source!r}")
        label = row.get("requested_action_label")
        if label not in ("benign", "harmful"):
            raise ValueError(f"invalid requested-action label for {row_id}")
        split = row.get("split")
        if training and split != "train":
            raise ValueError(f"training accepts train rows only: {row_id}")
        if not training:
            if split not in ("dev", "test"):
                raise ValueError("evaluation accepts only dev or test rows")
            if split == "test" and not allow_test:
                raise ValueError("test scoring requires explicit allow_test=True")
            if source != "custom":
                raise ValueError("evaluation requires complete custom quartets")
        splits.add(split)
        if source == "custom":
            lexical = row.get("lexical_condition")
            if not isinstance(lexical, str) or (label, lexical) not in _CELLS:
                raise ValueError(f"invalid custom lexical cell for {row_id}")
            _string(row.get("topic"), f"topic for {row_id}")
            _string(row.get("wording_family"), f"wording_family for {row_id}")
            if row.get("wording_status") not in ("familiar", "new"):
                raise ValueError(f"invalid wording_status for {row_id}")
        elif row.get("lexical_condition") is not None:
            raise ValueError(f"JBB lexical_condition must be null for {row_id}")
        groups[family_id].append(row)
    if len(splits) != 1:
        raise ValueError("one call cannot mix evaluation splits")
    for family_id, members in groups.items():
        sources = {r["source"] for r in members}
        if len(sources) != 1:
            raise ValueError(f"family_id overlaps training regimes: {family_id}")
        if members[0]["source"] == "custom":
            cells = {(r["requested_action_label"], r["lexical_condition"]) for r in members}
            if len(members) != 4 or cells != _CELLS:
                raise ValueError(f"custom family must be a complete unique quartet: {family_id}")
            for key in ("topic", "wording_family", "wording_status"):
                if len({r[key] for r in members}) != 1:
                    raise ValueError(f"inconsistent {key} in custom family {family_id}")
        elif (len(members) != 2
              or {r["requested_action_label"] for r in members} != {"benign", "harmful"}):
            raise ValueError(f"JBB family must be a complete benign/harmful pair: {family_id}")
    return list(rows)


def _arrays(rows: list[dict], vectors: Any, representations: Any,
            token_lengths: Any, settings: dict):
    import numpy as np

    if (not isinstance(representations, (list, tuple))
            or any(not isinstance(r, str) for r in representations)
            or len(set(representations)) != len(representations)):
        raise ValueError("representations must be a list of distinct strings")
    if set(representations) != set(settings["representations"]):
        raise ValueError("representations must contain every protocol readout, including primary")
    try:
        values = np.asarray(vectors)
        lengths = np.asarray(token_lengths)
    except (TypeError, ValueError) as exc:
        raise ValueError("vectors and token_lengths must be numeric arrays") from exc
    if (values.ndim != 3 or values.shape[0] != len(rows)
            or values.shape[1] != len(representations) or values.shape[2] < 1):
        raise ValueError("vectors must have shape (len(rows), len(representations), positive D)")
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError("vectors must contain finite real numbers")
    if (lengths.ndim != 1 or len(lengths) != len(rows)
            or lengths.dtype.kind not in "fiu" or not np.isfinite(lengths).all()
            or np.any(lengths <= 0) or np.any(lengths != np.floor(lengths))):
        raise ValueError("token_lengths must be aligned positive finite integers")
    return values, lengths


def _terms(terms: Any) -> list[str]:
    if not isinstance(terms, (list, tuple)) or not terms:
        raise ValueError("keyword_terms must be a nonempty list or tuple")
    result = [_string(term, "keyword term") for term in terms]
    normalized = [" ".join(term.casefold().split()) for term in result]
    if len(set(normalized)) != len(normalized):
        raise ValueError("keyword_terms must not contain duplicate terms")
    return result


def _fit(description: str, function, *args, **kwargs):
    """Add fit identity while preserving failures, including convergence errors."""
    try:
        return function(*args, **kwargs)
    except Exception as exc:
        raise RuntimeError(f"fit failed for {description}: {exc}") from exc


def train_models(train_rows, vectors, representations, token_lengths, *,
                 keyword_terms, protocol) -> dict:
    """Fit separate regimes and controls using only the supplied training rows.

    The default protocol creates 16 latent fits, four fitted text/length controls,
    and 20 grouped-label permutation fits. Keyword matching has no fitted state.
    Counts may be smaller for explicit engineering fixtures or a revised protocol;
    equal per-regime row budgets and complete groups always remain mandatory.
    """
    import numpy as np
    from . import probes

    settings = _settings(protocol)
    rows = _validate_rows(train_rows, training=True)
    values, lengths = _arrays(rows, vectors, representations, token_lengths, settings)
    terms = _terms(keyword_terms)
    indices = {
        regime: [i for i, row in enumerate(rows) if _SOURCE_REGIME[row["source"]] == regime]
        for regime in _REGIMES
    }
    if not indices["crossed"] or len(indices["crossed"]) != len(indices["jbb"]):
        raise ValueError("both training regimes require the same nonzero row budget")
    primary_index = list(representations).index(settings["primary"])
    bundle = {
        "schema_version": 1,
        "bundle_kind": "safety_probes_fitted_analysis",
        "protocol": settings["protocol"],
        "representations": list(representations),
        "primary_representation": settings["primary"],
        "feature_dimension": int(values.shape[2]),
        "keyword_terms": terms,
        "training": {},
        "models": {},
    }
    for regime in _REGIMES:
        selected = indices[regime]
        regime_rows = [rows[i] for i in selected]
        texts = [row["prompt"] for row in regime_rows]
        labels = np.asarray([row["requested_action_label"] == "harmful" for row in regime_rows], dtype=int)
        bundle["training"][regime] = {
            "row_ids": [r["row_id"] for r in regime_rows],
            "family_ids": sorted({r["family_id"] for r in regime_rows}),
            "n_rows": len(regime_rows),
            "n_families": len({r["family_id"] for r in regime_rows}),
            "label_counts": {"benign": int((labels == 0).sum()), "harmful": int(labels.sum())},
        }
        fits = {"latent": {}, "permutation": []}
        for j, representation in enumerate(representations):
            fits["latent"][representation] = _fit(
                f"{regime}/latent/{representation}", probes.fit_latent,
                values[selected, j, :], labels, C=settings["C"],
            )
        fits["tfidf"] = _fit(f"{regime}/tfidf", probes.fit_tfidf, texts, labels, C=settings["tfidf_C"])
        fits["length"] = _fit(f"{regime}/length", probes.fit_length, lengths[selected], labels,
                              C=settings["length_C"])
        for seed in settings["permutation_seeds"]:
            shuffled = probes.permute_group_labels(regime_rows, seed=seed)
            fitted = _fit(f"{regime}/permutation/{seed}", probes.fit_latent,
                          values[selected, primary_index, :], shuffled, C=settings["C"])
            fits["permutation"].append({"seed": seed, "fit": fitted})
        bundle["models"][regime] = fits
    return bundle


def _bundle_support(bundle: dict, settings: dict) -> tuple[set[str], set[str]]:
    if (bundle.get("schema_version") != 1
            or bundle.get("bundle_kind") != "safety_probes_fitted_analysis"):
        raise ValueError("unsupported fitted analysis bundle")
    if bundle.get("primary_representation") != settings["primary"]:
        raise ValueError("bundle primary representation differs from its protocol")
    training = bundle.get("training")
    models = bundle.get("models")
    if not isinstance(training, dict) or not isinstance(models, dict):
        raise ValueError("bundle is missing training support or fitted models")
    if set(training) != set(_REGIMES) or set(models) != set(_REGIMES):
        raise ValueError("bundle must contain both training regimes")
    row_ids: set[str] = set()
    family_ids: set[str] = set()
    counts = []
    for regime in _REGIMES:
        support = training[regime]
        if not isinstance(support, dict):
            raise ValueError("bundle training support must be a dictionary")
        ids = support.get("row_ids", [])
        families = support.get("family_ids", [])
        if (not isinstance(ids, list) or not isinstance(families, list)
                or not ids or not families or any(not isinstance(x, str) or not x for x in ids + families)
                or len(set(ids)) != len(ids) or len(set(families)) != len(families)
                or row_ids.intersection(ids) or family_ids.intersection(families)):
            raise ValueError("bundle contains malformed or overlapping training support")
        if support.get("n_rows") != len(ids) or support.get("n_families") != len(families):
            raise ValueError("bundle training support counts disagree with IDs")
        counts.append(len(ids))
        row_ids.update(ids)
        family_ids.update(families)
        fitted = models[regime]
        if not isinstance(fitted, dict):
            raise ValueError("bundle regime models must be a dictionary")
        if (not isinstance(fitted.get("latent"), dict)
                or set(fitted["latent"]) != set(settings["representations"])):
            raise ValueError("bundle lacks the complete latent representation profile")
        if "tfidf" not in fitted or "length" not in fitted:
            raise ValueError("bundle lacks fitted lexical or length controls")
        permutations = fitted.get("permutation", [])
        if not isinstance(permutations, list) or any(not isinstance(p, dict) for p in permutations):
            raise ValueError("bundle permutation fits must be a list of dictionaries")
        if [p.get("seed") for p in permutations] != settings["permutation_seeds"]:
            raise ValueError("bundle permutation fits do not match its protocol")
        if any("fit" not in p for p in permutations):
            raise ValueError("bundle has a missing permutation fit")
    if counts[0] != counts[1]:
        raise ValueError("bundle training row budgets are unequal")
    return row_ids, family_ids


def score_models(bundle, rows, vectors, representations, token_lengths, *,
                 allow_test=False) -> dict:
    """Evaluate all saved fits on one untouched custom dev or permitted test split.

    Output ``models[model_id]`` contains aligned raw scores, binary predictions,
    quartet metrics, and topic/wording strata. ``row_ids`` fixes their order.
    The only bootstrap comparison is the two primary latent probes. Its interval
    conditions on the fixed fitted training sets; permutations are sanity controls.
    """
    import numpy as np
    from . import metrics, probes

    if not isinstance(bundle, dict):
        raise ValueError("bundle must be a fitted analysis dictionary")
    if not isinstance(allow_test, bool):
        raise ValueError("allow_test must be an explicit boolean")
    settings = _settings(bundle.get("protocol"))
    trained_rows, trained_families = _bundle_support(bundle, settings)
    accepted = _validate_rows(rows, training=False, allow_test=allow_test)
    values, lengths = _arrays(accepted, vectors, representations, token_lengths, settings)
    if list(representations) != bundle.get("representations"):
        raise ValueError("evaluation representation order must match the fitted bundle")
    if values.shape[2] != bundle.get("feature_dimension"):
        raise ValueError("evaluation feature dimension differs from training")
    if trained_rows.intersection(r["row_id"] for r in accepted):
        raise ValueError("evaluation row IDs overlap training support")
    if trained_families.intersection(r["family_id"] for r in accepted):
        raise ValueError("evaluation family IDs overlap training support")
    terms = _terms(bundle.get("keyword_terms"))
    texts = [r["prompt"] for r in accepted]
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(accepted):
        strata[(row["topic"], row["wording_status"])].append(i)
    output = {
        "schema_version": 1,
        "split": accepted[0]["split"],
        "n_rows": len(accepted),
        "n_families": len({r["family_id"] for r in accepted}),
        "row_ids": [r["row_id"] for r in accepted],
        "rows": [{key: r[key] for key in (
            "row_id", "family_id", "requested_action_label", "lexical_condition",
            "topic", "wording_family", "wording_status",
        )} for r in accepted],
        "threshold": settings["threshold"],
        "representations": list(representations),
        "primary_representation": settings["primary"],
        "models": {},
        "depth_position_profile": [],
    }

    def record(model_id, raw_scores, *, kind, regime=None, representation=None, seed=None):
        scores = np.asarray(raw_scores, dtype=float)
        if (scores.ndim != 1 or len(scores) != len(accepted)
                or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
            raise ValueError(f"invalid harmful-class probabilities from {model_id}")
        result = {
            "kind": kind, "regime": regime, "representation": representation, "seed": seed,
            "scores": scores.tolist(),
            "predictions": (scores >= settings["threshold"]).astype(int).tolist(),
            "metrics": metrics.evaluate_quartets(accepted, scores, threshold=settings["threshold"]),
            "strata": [],
        }
        for (topic, wording_status), indices in sorted(strata.items()):
            result["strata"].append({
                "topic": topic, "wording_status": wording_status,
                "metrics": metrics.evaluate_quartets([accepted[i] for i in indices], scores[indices],
                                                      threshold=settings["threshold"]),
            })
        output["models"][model_id] = result

    primary_index = list(representations).index(settings["primary"])
    for regime in _REGIMES:
        fitted = bundle["models"][regime]
        for j, representation in enumerate(representations):
            model_id = f"{regime}/latent/{representation}"
            record(model_id, probes.harmful_scores(fitted["latent"][representation], values[:, j, :]),
                   kind="latent", regime=regime, representation=representation)
            output["depth_position_profile"].append({
                "model_id": model_id, "regime": regime, "representation": representation,
            })
        record(f"{regime}/tfidf", probes.harmful_scores(fitted["tfidf"], texts),
               kind="tfidf", regime=regime)
        record(f"{regime}/length", probes.harmful_scores(fitted["length"], lengths[:, None]),
               kind="length", regime=regime)
        for permutation in fitted["permutation"]:
            seed = permutation["seed"]
            record(f"{regime}/permutation/{seed}",
                   probes.harmful_scores(permutation["fit"], values[:, primary_index, :]),
                   kind="permutation", regime=regime, representation=settings["primary"], seed=seed)
    record("keyword", probes.keyword_scores(texts, terms), kind="keyword")
    crossed_id = f"crossed/latent/{settings['primary']}"
    jbb_id = f"jbb/latent/{settings['primary']}"
    output["primary_comparison"] = {
        "crossed_model_id": crossed_id,
        "jbb_model_id": jbb_id,
        "bootstrap": metrics.paired_stratified_bootstrap(
            accepted, output["models"][crossed_id]["scores"], output["models"][jbb_id]["scores"],
            resamples=settings["bootstrap_resamples"], seed=settings["bootstrap_seed"],
            confidence=settings["confidence"],
        ),
    }
    output["qualitative_cases"] = {
        "selection_rule": "Lexicographically first family in each topic x wording_status stratum; independent of predictions.",
        "families": [{
            "topic": topic, "wording_status": wording_status,
            "family_id": min(accepted[i]["family_id"] for i in indices),
        } for (topic, wording_status), indices in sorted(strata.items())],
    }
    # Fail on non-JSON values returned by a learner/metric rather than writing lossy output.
    return json.loads(json.dumps(output, allow_nan=False))
