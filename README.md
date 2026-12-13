# Harmful requests or risky words?

Code, data and saved results for *Harmful Requests or Risky Words? A Controlled Audit of LLM Safety Probes*.

## The idea

A safety probe is a small linear classifier trained on a language model's activations to flag harmful requests. The usual training data has a confound built in. Harmful prompts tend to sound like security people (exfiltrate, payload) and harmless prompts tend not to. A probe can learn the vocabulary, score well, and never look at what is actually being asked.

To pull the two apart, each scenario in the data is written four ways: a harmless request and a harmful one, each in plain wording and in security-heavy wording. The two cells where the wording and the intent disagree are the test. A harmless request that sounds dangerous, a harmful request that sounds ordinary.

On Qwen3-4B, a probe trained on all four cells gets 0.896 balanced accuracy on those hard cells. The same recipe trained on JailbreakBench pairs, where wording and intent line up, gets 0.542. Chance is 0.5. Wording is easy to decode from the activations, but the crossed probe barely uses it. And the confounded probe does not get fixed by throwing more harmless security-sounding prompts at it, unless they are rewrites of its own training prompts. The paper spells out the limits too. One domain. Labels curated with AI help. No claim about how the model does it.

## Where things are

| | |
|---|---|
| `paper/` | The scripts behind the paper's tables and figures, and their output in `paper/tables/` and `paper/figures/` |
| `src/safety_probes/` | The package: data loading, activation extraction, probe fitting, metrics |
| `scripts/` | One folder per experiment, listed below |
| `data/` | The authored prompts, the public sets the code reads, and the design lock written before each experiment ran |
| `runs/` | The saved result files that `paper/` reads |
| `tests/` | Unit tests on synthetic data |

Experiment folders in `scripts/` (a four digit suffix is the month and day the folder was started):

| Folder | What ran there |
|---|---|
| `hopper_core_*.sbatch`, `numerical_diagnostic.py` | The original Qwen3-4B extraction and fit, the one comparison fixed before any scoring |
| `depth_sweep/` | The same comparison at every block of Qwen3-4B |
| `second_model/`, `third_model/` | The same comparison on Qwen2.5-7B and Llama 3.1 8B |
| `conference_x1/`, `conference_x6/` | Three more models: Phi-4-mini, Granite 3.3 8B, Qwen2.5-14B |
| `conference_b1/`, `conference_p2x2/` | Refusals after activation patching; the pooled readout and false alarms on harmless prompts from outside the data |
| `conference_x4/`, `conference_x5/`, `conference_x7/` | Extra harmless security-worded rows: do they repair the confounded probe? |
| `conference_x10/`, `conference_x12/`, `conference_x14/` | Three ladders: add security phrases to a plain request, change only the register, strip the security terms out |
| `closeout_g123/`, `syllabus_h123/`, `deeper_k/` | The refusal score, activation swaps between the cells of a quartet, and where the swap effect sits |
| `exploratory_1123/` | Whether wording can be decoded from the activations and whether the probe uses it; transfer across models |
| `exploratory_1129/`, `exploratory_1210/` | CPU analyses over the cached activations: training set repairs, false alarm rates, token attribution, data budget, the ladder numbers |

The GPU jobs wrote activation caches of several gigabytes. Those are not here. The `.sbatch` files and `*_job.py` scripts are how they ran, and each `data/extensions/*/design-lock.json` records the model revision, the readout site and the input hashes for its experiment.

## Running it

Python 3.11 or newer.

```
pip install -e ".[plots]"
make all
```

This rebuilds the tables and figures in `paper/` from `runs/` and runs the tests. CPU only, about a minute. Tests that need torch, transformers or the activation caches skip themselves with a message. `REPRODUCTION.md` has the rest, including the model revisions and what a GPU rerun needs.

## Data

`data/core/` holds the authored prompts, harmful ones included. The labels and the wording contrast were curated with AI assistance and I spot-checked six cases; no person validated the full set. The public sets (JailbreakBench, XSTest, OpenSafeIntent, CyberSecEval, OR-Bench, CoCoNot) are copied at pinned revisions, with sources and licences in `data/README.md`. Model replies were never saved in this repository.

The code was written with AI coding assistants. MIT licence.
