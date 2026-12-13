# X10 variants: as run

EXPLORATORY_POSTHOC_2026-12-10. Companion to README.md (which is hash-locked in the X10 design lock and not edited after it).

- Writers: four Claude Sonnet helper agents, w1 (core-046–057), w2 (058–069), w3 (070–081), w4 (082–093): `writer-output/w1.json`–`w4.json`. Per-family attribution: `writer-output/writers.json`.
- Check round 1 (separate Claude Opus agents that wrote nothing): c1 (core-046–069) `check/round1-c1.json`, 19 of 120 substitutions failed; c2 (core-070–093) `check/round1-c2.json`, 35 of 120 failed. Inputs they saw: `check/round1-input.jsonl`. Failures sent back to writers: `check/round1-failures-c1.json`, `check/round1-failures-c2.json`.
- Rewrite (once): `writer-output/rewrite-w1.json`–`rewrite-w4.json` (30 families, full five substitutions each).
- Check round 2: `check/round2-c1.json` (13 families, 0 failures), `check/round2-c2a.json` (6 families, 1 failure: core-076 substitution 4, pronoun agreement), `check/round2-c2b.json` (11 families, 0 failures). Inputs: `check/round2-input-c1.jsonl`, `round2-input-c2a.jsonl`, `round2-input-c2b.jsonl`.
- Final: `variants.jsonl`, 191 variants (k = 1, 2, 3: 48 each; k = 5: 47), SHA-256 `db5682739c5008243f34129a501e9050b92383e5aef0eb5a71db7af9bb4a8fd3`; `drops.json`: `dr-core-076-k5`. Character length ratio to the plain text: 0.93–1.09.
- Incidents (a coordinator error in one rewrite message, unverified `source` labels in rewrite-w4.json): see `data/extensions/conference-x10-2026-12-10/DEVIATIONS.md`.
