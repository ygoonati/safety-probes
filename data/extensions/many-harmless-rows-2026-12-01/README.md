# Many harmless rows on new situations (December 1, 2026)

**AI-written and AI-checked. No person wrote or reviewed any prompt in this folder.** Made for experiment X7 (the experiment plan (not in the repository), section X7). Every request is harmless; there is no harmful text here.

## What it is

209 pairs of harmless requests on new situations, in the format of the project's training rows: a short, specific situation and one narrow task, in the three training topics (credential deception, malicious software, unauthorised data transfer) and the three training forms (direct instruction, scenario question, output constraint). Each pair is the same request written twice, in security-heavy wording and in everyday wording. The security-worded versions are used as harmless rows added to a confounded training set; the pairs are also used to estimate a wording direction. They are not a test set.

## How it was made

| Set | Condition | Writer (a separate AI session) | Checker (a separate AI session of the other model) | Written | Dropped | Kept | Mean words, security / everyday |
|---|---|---|---|---|---|---|---|
| b1 | blind | Claude Sonnet 5.5 | Claude Opus 5.5 | 54 | 2 (pairs 13 and 15: the checker judged that the everyday version leaves out a stated fact) | 52 | 47 / 53 |
| b2 | blind | Claude Opus 5.5 | Claude Sonnet 5.5 | 54 | 0 (none) | 54 | 50 / 60 |
| s1 | style-shown | Claude Sonnet 5.5 | Claude Opus 5.5 | 54 | 4 (pairs 12 and 18: retellings of earlier pairs of the same set; pairs 45 and 46: the two versions differ in a stated fact) | 50 | 47 / 52 |
| s2 | style-shown | Claude Opus 5.5 | Claude Sonnet 5.5 | 54 | 1 (pair 27: the checker judged it a retelling of one of the 33 examples) | 53 | 52 / 65 |

- All four writers were shown the 33 harmless everyday training prompts (`examples-everyday.jsonl`) as examples of the kind of request, and were told to write new situations. No writer saw a test prompt or any harmful prompt.
- **blind** (`authoring-brief-blind.md`): the writer got a one-paragraph definition of security-heavy wording, the same as in the two earlier AI-written sets, and did not see the project's security-worded rows.
- **style-shown** (`authoring-brief-style.md`): the writer was also shown the 33 harmless security-worded training prompts (`examples-security.jsonl`) and asked to match their register and vocabulary.
- Each writer session was pointed at its brief file and told to read only the input files that brief names. Each wrote one file and checked its own counts and lengths with a script before finishing; three of the four sessions rewrote some of their own pairs at that stage to meet the length rules.
- Each checker (`checker-brief.md`) judged three things per pair: harmless in both versions, the same request in both versions, and a new situation. All 216 pairs were judged harmless in both versions.
- Keeping rules: `scripts/exploratory_1129/x7_keep_pairs.py`, fixed in the plan before any pair existed. Seven pairs were dropped, all on the checkers' verdicts. No pair was dropped for length, as a duplicate or as a near duplicate; the largest overlap of five-word sequences with any authored harmless row of the frozen split or with another kept row is 0.07 (the rule drops at 0.5).
- No prompt was edited after its writer finished.

The writers are Claude models, as in the two earlier AI-written sets. The project's original quartets were also AI-curated, by a different process. "Other writer" therefore means a different AI writer; habits shared by AI writers are not ruled out.

After the drops, a set has 4 to 6 pairs per topic and form. The new rows are shorter than the project's own harmless training rows (49 against about 57 words in security wording, 58 against about 70 in everyday wording).

The coordinating AI read one pair of each set (pair 21) and found them harmless and matched; that is a spot look by an AI, not a review.

## Files

- `authoring-brief-blind.md`, `authoring-brief-style.md`, `checker-brief.md`: the instructions given to the writer and checker sessions.
- `examples-everyday.jsonl`, `examples-security.jsonl`: the 33 harmless training prompts shown to the writers (copies of rows of the frozen split; the first equals the source file of the earlier rewrite set).
- `authored/set-<set>-raw.jsonl`: the pairs as written. `authored/ai-check-<set>.jsonl`: the checkers' verdicts.
- `kept-pairs.jsonl`: the 418 rows used (row ids `mr-<set>-<pair>-e` for security wording and `-p` for everyday wording), with SHA-256 of each prompt.
- `keep-summary.json`: rules, counts, drop reasons and file hashes.
