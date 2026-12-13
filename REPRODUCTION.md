# Reproducing the results

## From the saved results

```
make tables     # paper/make_tables.py  ->  paper/tables/*.tex, numbers_used.json, checks.txt
make figures    # paper/fig*.py         ->  paper/figures/*.pdf and *.png
make test
```

CPU only, about a minute. The tables come out byte for byte as in the paper. The figures are redrawn with your matplotlib and can differ in rendering. `make_tables.py` checks every number it writes against the result file it came from and against the value quoted in the paper; `paper/tables/checks.txt` lists each comparison. Each figure script records the SHA-256 of every input it read in `paper/figures/_meta/`.

The Makefile runs everything with `python`. Override with `make PY=... PLOT=...` (tests, and the table and figure scripts).

## From the cached activations

The `analyze.py` of each experiment and the scripts under `scripts/exploratory_*/` read the activation caches that the GPU jobs wrote (`*.npz`, about 6 GB in all). The caches are not in the repository. Each experiment's `data/extensions/<experiment>/design-lock.json` records the model revision, the readout site and the hashes of its inputs.

## Re-extracting the activations

Each experiment folder has a `hopper_main.sbatch` (`scripts/hopper_core_*.sbatch` for the original fit) that ran on one A100 80 GB. The jobs load the models offline from a local Hugging Face cache at the revisions below. The reference activation arrays that the job gates compare against (`ref-vectors-*.npz`, `random-*.npz`) were left out for size; their hashes are in the design locks.

| Model | Revision | Readout |
|---|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | block 18 of 36 |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | block 14 of 28 |
| `meta-llama/Llama-3.1-8B-Instruct` (gated) | `0e9e39f249a16976918f6564b8830bc894c89659` | block 16 of 32 |
| `microsoft/Phi-4-mini-instruct` | `cfbefacb99257ffa30c83adab238a50856ac3083` | middle block, rule in the X1 design lock |
| `ibm-granite/granite-3.3-8b-instruct` | `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b` | same |
| `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | same |

The readout is the raw residual stream at the block above, at the last token of the user's text, with no truncation. The Qwen3-4B probes were fit once and scored once on the held-out test rows at threshold 0.5; `runs/ai-curated-fit-2026-10-31/` holds the fitting record, the analysis freeze and the test scores. The fitted probe file itself is not in the repository.
