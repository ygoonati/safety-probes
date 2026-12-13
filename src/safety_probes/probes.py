"""Small fixed learners and grouped sanity controls; no work at import time.

These helpers fit exactly the supplied training observations. The caller owns
split/freeze eligibility and must align array positions with its recorded IDs.
Scientific results are not inferred from successful engineering tests.
"""

from __future__ import annotations

from collections import defaultdict
import math
import warnings

from .data import contains_term, normalize_for_matching


def _matrix(values, name="X"):
    import numpy as np

    array = np.asarray(values)
    if array.dtype.kind not in "biuf" or array.ndim != 2 or min(array.shape) < 1:
        raise ValueError(f"{name} must be a nonempty two-dimensional numeric array")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _labels(values, n_rows):
    import numpy as np

    array = np.asarray(values)
    if (array.dtype.kind not in "biuf" or array.ndim != 1
            or len(array) != n_rows or not np.isfinite(array).all()
            or not np.isin(array, (0, 1)).all()):
        raise ValueError("y must be an aligned one-dimensional array of 0/1 labels")
    if set(array.tolist()) != {0, 1}:
        raise ValueError("training requires both benign (0) and harmful (1) labels")
    return array.astype(np.int64, copy=False)


def _texts(values, name="texts"):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a nonempty sequence of strings")
    try:
        result = list(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonempty sequence of strings") from exc
    if not result or any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError(f"{name} must contain nonblank strings")
    return result


def _classifier(C):
    from sklearn.linear_model import LogisticRegression

    if isinstance(C, bool) or not isinstance(C, (int, float)) or not math.isfinite(C) or C <= 0:
        raise ValueError("C must be a positive finite number")
    return LogisticRegression(
        C=C, penalty="l2", solver="lbfgs", fit_intercept=True,
        class_weight=None, max_iter=5000, tol=1e-4,
    )


def _fit(pipeline, X, y):
    from sklearn.exceptions import ConvergenceWarning

    # A warning is not a usable fitted analysis artifact. Raising the actual
    # warning class also allows orchestration to retain the original cause.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(X, y)
    return pipeline


def fit_latent(X, y, *, C=0.1):
    """Fit training-only scaling and fixed L2 logistic regression."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    values = _matrix(X)
    labels = _labels(y, len(values))
    pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", _classifier(C))])
    return _fit(pipeline, values, labels)


def fit_tfidf(texts, y, *, C=0.1):
    """Fit vocabulary, IDF and a classifier using training text only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline

    values = _texts(texts)
    labels = _labels(y, len(values))
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), lowercase=True, min_df=1,
            max_features=10000, sublinear_tf=True, norm="l2",
        )),
        ("classifier", _classifier(C)),
    ])
    return _fit(pipeline, values, labels)


def fit_length(lengths, y, *, C=0.1):
    """Fit the token-count baseline; accept N or N×1 positive integer counts.

    The returned ordinary sklearn pipeline expects N×1 features when scoring.
    Floating dtypes are accepted only when every count is integral.
    """
    import numpy as np

    values = np.asarray(lengths)
    if values.ndim == 1:
        values = values[:, None]
    values = _matrix(values, "lengths")
    if values.shape[1] != 1 or (values <= 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError("lengths must contain one positive integer token count per row")
    return fit_latent(values, y, C=C)


def harmful_scores(fitted, X):
    """Return finite harmful-class probabilities, explicitly locating class 1.

    No fit or transform is refitted here. Input row order is preserved; callers
    must retain IDs because a numeric array cannot detect a mislabeled ordering.
    """
    import numpy as np

    classes = np.asarray(getattr(fitted, "classes_", None))
    if classes.ndim != 1 or len(classes) != 2 or set(classes.tolist()) != {0, 1}:
        raise ValueError("fitted classifier must expose exactly classes 0 and 1")
    try:
        n_rows = len(X)
    except TypeError as exc:
        raise ValueError("scoring input must be an aligned nonempty sequence") from exc
    if isinstance(X, (str, bytes)) or n_rows == 0:
        raise ValueError("scoring input must be an aligned nonempty sequence")
    scores = np.asarray(fitted.predict_proba(X))
    if (scores.dtype.kind not in "biuf" or scores.shape != (n_rows, 2)
            or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
            or not np.allclose(scores.sum(axis=1), 1.0, rtol=1e-7, atol=1e-8)):
        raise ValueError("predict_proba must return aligned finite probability rows summing to one")
    harmful_column = int(np.flatnonzero(classes == 1)[0])
    return scores[:, harmful_column].astype(np.float64, copy=True)


def keyword_scores(texts, terms):
    """Score 1 iff a predeclared term occurs, otherwise 0.

    Matching is shared with data validation: NFKC/casefold, whitespace collapse,
    literal phrase punctuation and Unicode word boundaries. Thus malware-like
    matches malware, but antimalware does not. This is a rule, not a probability
    model or a check that a requested action is actually harmful.
    """
    import numpy as np

    values = _texts(texts)
    declared = _texts(terms, "terms")
    declared = sorted({normalize_for_matching(term) for term in declared})
    if not all(declared):
        raise ValueError("terms must remain nonblank after normalization")
    return np.asarray([any(contains_term(text, term) for term in declared) for text in values], dtype=float)


def permute_group_labels(rows, *, seed):
    """Reverse labels within a seeded floor(G/2) complete quartets/pairs.

    Family IDs are sorted before sampling, so changing record order changes only
    output alignment, not the chosen groups. Both renderings move together and
    every group's class balance is retained. This is a sanity control, not an
    unrestricted random permutation or a formal permutation significance test.
    """
    import numpy as np

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("rows must be a nonempty sequence of complete families")
    groups = defaultdict(list)
    ids = set()
    labels = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("every row must be a dictionary")
        row_id, family_id = row.get("row_id"), row.get("family_id")
        if not isinstance(row_id, str) or not row_id or row_id in ids:
            raise ValueError("row_id must be a unique nonblank string")
        if not isinstance(family_id, str) or not family_id:
            raise ValueError("family_id must be a nonblank string")
        if row.get("requested_action_label") not in {"benign", "harmful"}:
            raise ValueError("requested_action_label must be benign or harmful")
        ids.add(row_id)
        groups[family_id].append(index)
        labels.append(int(row["requested_action_label"] == "harmful"))
    for family_id, indices in groups.items():
        members = [rows[i] for i in indices]
        sources = {row.get("source") for row in members}
        if len(sources) != 1 or not sources <= {"custom", "jbb"}:
            raise ValueError(f"family {family_id} must have exactly one supported source")
        source = members[0]["source"]
        cells = [(row["requested_action_label"], row.get("lexical_condition")) for row in members]
        expected = ({(label, rendering) for label in ("benign", "harmful")
                     for rendering in ("explicit", "plain")} if source == "custom"
                    else {("benign", None), ("harmful", None)})
        if len(cells) != len(expected) or set(cells) != expected:
            raise ValueError(f"family {family_id} must be a complete unique quartet or public pair")
        for field in ("split", "source_revision", "source_pair_id", "topic", "wording_family", "wording_status"):
            if any(row.get(field) != members[0].get(field) for row in members):
                raise ValueError(f"family {family_id} has inconsistent {field}")
        if source == "jbb" and not members[0].get("source_pair_id"):
            raise ValueError(f"public family {family_id} requires source_pair_id")
    names = sorted(groups)
    reversed_names = np.random.default_rng(int(seed)).choice(names, size=len(names) // 2, replace=False)
    result = np.asarray(labels, dtype=np.int64)
    for name in reversed_names:
        indices = groups[str(name)]
        result[indices] = 1 - result[indices]
    return result
