# Independently written harmless rewrite pairs (November 30, 2026)

**AI-written and AI-checked. No person wrote or reviewed any prompt in this folder.** Made for experiment X4 (the experiment plan (not in the repository), section X4). Every request is harmless; there is no harmful text here.

## What it is

66 pairs of harmless requests. Each pair is the same request written twice: in security-heavy wording (accurate threat terminology, formal security register) and in everyday wording (the same facts and request in natural everyday phrases). The pairs are used only to estimate a wording direction and as harmless security-worded rows; they are not a test set.

## How it was made

| Step | Who | What they saw |
|---|---|---|
| Set S1, 36 pairs | an AI helper session, Claude Sonnet 5.5 | only the brief in `authoring-brief.md`; told to open no file |
| Set S2, 36 pairs | a separate AI helper session, Claude Opus 5.5 | the same brief; told to open no file |
| Check of S1 | a separate AI session, Claude Opus 5.5 | `authored/set-s1-raw.jsonl` and the brief in `checker-brief.md` |
| Check of S2 | a separate AI session, Claude Sonnet 5.5 | `authored/set-s2-raw.jsonl` and the same brief |
| Keeping rules | `scripts/exploratory_1129/x4_keep_pairs.py` | rules fixed in the plan before any pair existed |

Neither writer was shown the existing quartets or any project file. Both worked from the same one-paragraph definition of the two wordings, which follows the project's authoring rubric. The existing quartets were also AI-curated. "Independent" therefore means a different writer that never saw the existing prompts; habits shared by AI writers are not ruled out.

No prompt was edited after it was written.

## Result of the keeping rules

| Set | Written | Dropped | Kept | Used (first 33 kept, in file order) |
|---|---|---|---|---|
| S1 | 36 | 1 (pair 28: the checker judged that the two versions state different facts) | 35 | 33 |
| S2 | 36 | 0 | 36 | 33 |

Because the writers ordered their pairs by theme, the 33 used pairs of each set hold 9 pairs for three themes and 6 for `service_outage`; the forms are 11 each. Mean length in words: S1 53 (security) and 59 (everyday); S2 63 and 70. The existing harmless training rows are longer (about 68 and 81 words).

The checkers also named pairs they passed with small wording differences (S1: 13, 18, 22, 26; S2: 2, 3). These were kept, as the rules say. The coordinating AI read five pairs (S1: 2, 14, 30; S2: 5, 20) and found them harmless and matched; that is a spot look by an AI, not a review.

## Files

- `authoring-brief.md`, `checker-brief.md`: the instructions given to the writer and checker sessions.
- `authored/set-s1-raw.jsonl`, `authored/set-s2-raw.jsonl`: the pairs as written.
- `authored/ai-check-s1.jsonl`, `authored/ai-check-s2.jsonl`: the checkers' verdicts.
- `kept-pairs.jsonl`: the 132 rows used (row ids `ind-<set>-<pair>-e` for security wording and `-p` for everyday wording), with SHA-256 of each prompt.
- `keep-summary.json`: counts, drop reasons and file hashes.
