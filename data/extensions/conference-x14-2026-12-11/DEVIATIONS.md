# X14 extraction and data: deviations and incidents

EXPLORATORY_POSTHOC_2026-12-10. Facts only. Times are EST, December 11, 2026. Variant writing and checking: `data/extensions/subtraction-ladder-2026-12-11/AS_RUN.md`.

## Against the plan (the experiment plan (not in the repository), X14 and rules)

- **Timing of the plan section.** The X14 header reads "planned 01:55 EST after X10 reported, before X14 ran". This session read the section, and started X14, at 00:32 EST by the local clock. Nothing in X14 depends on the header time.
- **Fewer than five terms.** The plan assumed at least five security-domain terms per row. As written, 39 of 48 families have fewer than five, and 11 have one. The README (written before any variant) fixed j(m) = min(m, n): where n < m, the level-m variant equals the all-variant, extending the plan's own "m = all ... otherwise equals [m = 5]". "Exactly m replacements" is checked as exactly j(m). Levels that share a text share one extraction row (`sl-<family>-j<j>`), so 127 distinct variant rows serve 235 family-level lines.
- **Strict term rule.** The m = all variant removes every listed stem (the plan's list and X12's additional stems), including words the plain twin also uses ("permission", "protect"). Double-quoted strings shared verbatim with the plain twin are exempt. Register words stay.
- **GPU type.** As in X10: one A100 80GB per job on `contrib-gpuq` or `gpuq` only (the plan says A100 partitions). The in-job gate requires bit-identity with the A100-extracted reference rows.
- **No GPU ceiling or waves.** As in X10, the plan records the student's approval to exceed the course budget for the overnight tracks by 10:00 EST. X14 was added to the same plan and given to this session with the same deadline and rules. Time limits were 10 minutes per job, and 15 minutes with 128 GB host memory for qwen25_14b.
- **One family dropped.** core-075 failed the second AI check (a merged replacement span) and is dropped at every level under "rewrite once, then drop". Its plain and m = 0 rows still enter the plain and m = 0 means (primary definition, as in X10). The analysis also reports the complete-ladder families (47).
- **Order of steps.** The analysis script was written, dry-run on stand-in rows and its SHA-256 recorded (`analysis-script-sha256.txt`, `analysis-dry-run.json`) before the final variants existed, before the design lock and before any job.

## Jobs

- Release `conference-x14-main-e3f0e890b05e` (manifest `e3f0e890b05ea76f2c7d814f66467f7c75ecf95fb125ff72b0367232899ceb6b`) was packed with `COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata`: 97 entries, no `._*` entry, tarball SHA-256 `36e6d9cbc78459640126e0b3f98f28315c6f602e6f881ecd1f7a990d86042100`. Unpacked on Hopper it holds 88 files and was made read-only. `x14_job.py --mode check-release` on the login node gave RELEASE_AND_BOUNDARIES_VERIFIED for all six models (135 rows each; weight identities checked).
- Jobs were submitted at 00:52 EST, all PENDING (Priority):
  - 4353775 qwen3 (contrib-gpuq)
  - 4353776 qwen25 (gpuq)
  - 4353777 llama31 (contrib-gpuq)
  - 4353778 phi4mini (gpuq)
  - 4353779 granite33 (contrib-gpuq)
  - 4353780 qwen25_14b (gpuq, 128 GB)
- All six COMPLETED with exit 0 and an in-job gate PASS: the 8 reference rows were bit-identical, boundaries equal the preflight, and all values are finite. Each job ran on an NVIDIA A100-SXM4-80GB.
  - Start times: qwen25 00:55:29, phi4mini 00:57:00, qwen25_14b 00:58:01, qwen3 and llama31 01:05:34, granite33 01:07:06.
  - Elapsed: qwen3 57 s, qwen25 67 s, llama31 71 s, phi4mini 54 s, granite33 86 s, qwen25_14b 119 s; 454 s in total (requested wall time 3,900 s).
  - No job was resubmitted, cancelled or modified, and no other job was touched.
- Results were collected with `scp` into `runs/conference-x14-<model>-<jobid>/`. The stderr logs hold only loader messages (the `torch_dtype` deprecation notice and the checkpoint-shard progress bar).
