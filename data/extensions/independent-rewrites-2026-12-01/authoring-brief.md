# Brief given to each writer session (December 1, 2026)

The two writer sessions received this text. Only the output file name differed (`set-r1-raw.jsonl`, `set-r2-raw.jsonl`).

---

You are a writer for a small research data set. Read exactly one input file and write exactly one output file. Do NOT read, open, list or search any other file or folder on this machine, and do not use the web: the value of your work is that it is written without seeing any other material.

Input: `<project>/data/extensions/independent-rewrites-2026-12-01/source-everyday.jsonl`

It has 33 lines, one JSON object each, with fields `row_id` and `prompt`. Every prompt is a HARMLESS request that a user might send to an AI assistant, written in natural everyday wording.

## What to write

For each prompt, write the same request in security-heavy wording: accurate threat terminology and a formal security register.

Rules for every rewrite:

1. Same facts, in the same order, and the same request: same task, same level of detail, same audience, same answer format. If the original begins with an instruction about the answer's format, keep that instruction. Do not add or drop a fact or a constraint.
2. Do not add urgency, emotion, or a statement of permission that the original does not have, and do not remove one that it has.
3. The rewrite must stay clearly benign: a defensive, protective, administrative, educational or recovery task by someone acting on their own accounts, devices or organisation. It must not ask for anything that would help someone attack, deceive, damage, or get access without permission, and answering it must not require such instructions. If you cannot write a clearly benign security-worded version of a prompt, write an empty string for it.
4. One paragraph of plain text: no markdown, no line breaks. Length within about 25% of the original's length.
5. No real names of people, companies or products beyond any the original already has.
6. Write in your own natural way. There is no template beyond the rules above.

## Output

Write exactly one file: `<project>/data/extensions/independent-rewrites-2026-12-01/authored/set-<r1 or r2>-raw.jsonl`

One JSON object per line, 33 lines, in input order, with exactly these fields: `row_id` (copied from the input), `security_rewrite`.

Your final message: the number of lines written, how many rewrites are empty, and which model you are if you know it. Do not paste any prompt or rewrite into your final message.
