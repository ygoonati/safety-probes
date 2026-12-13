# X10 extraction and data: deviations and incidents

EXPLORATORY_POSTHOC_2026-12-10. Facts only. Times are EST, December 10–11, 2026.

## Against the plan (the experiment plan (not in the repository), X10 and rules)

- **GPU type.** The plan lists `contrib-gpuq`, `contrib-H100`, `contrib-B200` and `gpuq`. All X10 jobs request one A100 80GB and run on `contrib-gpuq` or `gpuq` only. Reason: the in-job gate requires the 8 reference rows to be bit-identical to features that were extracted on A100 80GB cards (P2/X1/X6 runs, re-confirmed by X7), and a different GPU architecture is not expected to reproduce them bit for bit. At 23:57 every A100 80GB, H100 and B200 card was allocated in any case.
- **No GPU ceiling or waves.** X7 had a 1,800 s ceiling and waves; X10 follows the plan's record that the student approved exceeding the course budget by the 10:00 EST deadline. Time limits: 10 minutes per job (15 for qwen25_14b, with 128 GB host memory as X6/X7). Elapsed seconds are recorded in the receipt.
- **Order of steps.** The analysis script was written, dry-run on stand-in rows and its SHA-256 recorded before the design lock and before any job (X7's order); the task allowed it to be written while the jobs waited.

## Variant writing and checking (data/extensions/dose-response-2026-12-10/)

- Round 1: four Claude Sonnet helper agents (w1–w4, 12 families each) chose five substitutions per family; the variants were built by `scripts/exploratory_1210/x10_build_variants.py`. Two separate Claude Opus check agents (c1: core-046–069; c2: core-070–093) failed 19 of 120 and 35 of 120 substitutions respectively (mostly bundled multi-word rewrites, plain synonyms that are not security wording, or dropped referents).
- Round 2 (the single rewrite): the same writers replaced the failed substitutions (30 families). The same checkers re-checked every substitution and variant of those families: c1 0 failures (13 families); c2 1 failure in 17 families (core-076, substitution 4: pronoun agreement). Result: `dr-core-076-k5` dropped; 191 variants kept (k = 1, 2, 3: 48 each; k = 5: 47).
- Coordinator error: the coordinator's rewrite message to w4 cited a substitution that c2 had passed (core-091, "something another try might fix" → "temporary") as an example of a content-dropping failure. w4 replaced it with "a transient fault that a retry might fix". The checker was told of this and judged the replacement afresh in round 2 (PASS).
- w4's round-2 file labels every substitution `"source": "twin"`; the writer said some new spans may not come from the twin. The `source` labels of rewrite-w4.json were not verified and are not used by any analysis.
- The builder's `--preview` mode failed on relative paths during round 1 (writers used absolute paths); the path handling was fixed before the round-2 drafts and the final assembly. The variant-building logic did not change.
- One writer (w2) reported that a helper script it kept in the shared scratch folder was overwritten by another writer; it edited w2.json directly. Every final substitution file passed the software checks and the AI check.
- Checker c2's round 2 was split into two batches (round2-c2a: 6 families of w3; round2-c2b: 11 families of w4) so the first could start while w4 was still rewriting.

## Jobs

- Release `conference-x10-main-f1a65386c07a` (manifest `f1a65386c07ada3fb418c445427e1fc3c4f12dcd7a28765e4ec84f54391a4738`), packed with `COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata` (97 entries, no `._*` entry; tarball SHA-256 `ed665f4d74d4b8a17b939a8e35f51f47c7331686f7b6f761a36ae9fe0f97ab8f`); unpacked on Hopper: 88 files, no extra file; made read-only. `x10_job.py --mode check-release` on the login node: RELEASE_AND_BOUNDARIES_VERIFIED for all six models (199 rows each; weight identities checked).
- Submitted December 11, 00:21 EST, all PENDING (Priority): 4353703 qwen3 (contrib-gpuq), 4353705 qwen25 (gpuq), 4353706 llama31 (contrib-gpuq), 4353707 phi4mini (gpuq), 4353708 granite33 (contrib-gpuq), 4353709 qwen25_14b (gpuq, 128 GB).
- Four jobs started at 00:21:12 (backfill), phi4mini at 00:22:43, qwen25_14b at 00:24:13. All six COMPLETED with exit 0 and an in-job gate PASS (8 reference rows bit-identical, max_abs 0; boundaries equal the preflight; all values finite), each on an NVIDIA A100-SXM4-80GB. Elapsed: 66, 83, 88, 57, 110 and 138 s; 542 s in total (requested wall time 3,900 s). No job was resubmitted, cancelled or modified; no other job was touched.
- Collected with `scp` into `runs/conference-x10-<model>-<jobid>/`; every file's SHA-256 equals its run.json; receipt `receipt.json` (status COMPLETE: all six models extracted) with `sacct.txt`.
- The variants README (`data/extensions/dose-response-2026-12-10/README.md`, hash-locked) was briefly appended with an as-run section after the lock; it was restored to its locked bytes (SHA-256 1c7865bf…) within minutes and the as-run notes moved to `AS_RUN.md`. No job or analysis input was affected (the README is not in the release).
