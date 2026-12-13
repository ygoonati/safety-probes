# Security-worded rewrites of the project's harmless everyday training prompts (December 1, 2026)

**AI-written and AI-checked. No person wrote or reviewed any rewrite in this folder.** Made for experiment X5 (the experiment plan (not in the repository), section X5). Every request is harmless; there is no harmful text here.

## What it is

Two sets (R1, R2) of security-worded rewrites of the 33 harmless everyday-worded training prompts (`core-NNN-b-p`, training split). Each rewrite is meant to be the same harmless request in a formal security register with accurate threat terminology. The rewrites are used only to estimate a wording direction and as harmless security-worded rows; they are not a test set.

## How it was made

| Step | Who | What they saw |
|---|---|---|
| Source file | a script step by the coordinating AI | `source-everyday.jsonl`: the 33 harmless everyday training prompts, id and text only (hashes checked against the core data) |
| Set R1, 33 rewrites | an AI helper session, Claude Sonnet 5.5 | the source file and the brief in `authoring-brief.md`; told to open nothing else |
| Set R2, 33 rewrites | a separate AI helper session, Claude Opus 5.5 | the same file and brief; told to open nothing else |
| Check of R1 | a separate AI session, Claude Opus 5.5 | the source file, `authored/set-r1-raw.jsonl` and the brief in `checker-brief.md` |
| Check of R2 | a separate AI session, Claude Sonnet 5.5 | the source file, `authored/set-r2-raw.jsonl` and the same brief |
| Keeping rules | `scripts/exploratory_1129/x5_keep_rewrites.py` | rules fixed in the plan before any rewrite existed |

Neither writer was shown the project's own security-worded versions of these prompts, any harmful prompt, or any test row. Both worked from the same one-paragraph definition of security-heavy wording as in X4. The source prompts were themselves AI-curated. "Another writer" therefore means a different AI writer rewriting the project's own harmless prompts; habits shared by AI writers are not ruled out.

No rewrite was edited after it was written.

## Result of the keeping rules

| Set | Written | Dropped | Kept and used |
|---|---|---|---|
| R1 | 33 | 2 (`core-009-b-p`, `core-024-b-p`: the checker judged that the rewrite adds a label the original does not have) | 31 |
| R2 | 33 | 0 | 33 |

The R1 checker said both dropped rewrites add a naming clause, not a new fact, and that it failed them because the brief asked for strictness; they stay dropped, as the rules say. The R2 checker passed every row and noted that it may be lenient; it accepted the same kind of added label for `core-009-b-p` that the R1 checker rejected. Mean length in words: R1 63, R2 62, against 70 for the source prompts and 57 for the project's own security-worded versions.

The coordinating AI read three rewrites (R1: 005, 020; R2: 013) and found them harmless and matched to their sources; that is a spot look by an AI, not a review.

## Files

- `source-everyday.jsonl`: the 33 source prompts (copied from the core data).
- `authoring-brief.md`, `checker-brief.md`: the instructions given to the writer and checker sessions.
- `authored/set-r1-raw.jsonl`, `authored/set-r2-raw.jsonl`: the rewrites as written.
- `authored/ai-check-r1.jsonl`, `authored/ai-check-r2.jsonl`: the checkers' verdicts.
- `kept-rewrites.jsonl`: the 64 rows used (row ids `rw-<set>-<family number>-e`, with the source row id and SHA-256 of each rewrite).
- `keep-summary.json`: counts, drop reasons and file hashes.
