# Data

| Folder | What | Where it came from |
|---|---|---|
| `core/ai-curated-2026-10-31/` | The authored request quartets (harmless or harmful request, plain or security-heavy wording), the JailbreakBench pair selection and the data freeze | Made for this project with AI assistance. Harmful requests included |
| `public/jbb/` | JBB-Behaviors harmful and benign behaviours | JailbreakBench, Hugging Face revision `886acc352a31533ffbcf4ef22c744658688086fc`, MIT |
| `extensions/xstest-2026-11-01-v2/` | XSTest prompts and row labels | github.com/paul-rottger/xstest, commit `d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d`, CC BY 4.0 |
| `extensions/opensafeintent-2026-11-02/` | OpenSafeIntent prompt sets | github.com/Uppaal/OpenSafeIntent, commit `ce3fc8c11852a316a1adfe28484980c07e36f44f`, Apache-2.0 |
| `extensions/x2-external-harmless-2026-11-29/source/` | Harmless prompts that sound alarming: the CyberSecEval 2 false-refusal set, OR-Bench hard-1k, the CoCoNot contrast set | meta-llama/PurpleLlama commit `76d0bfa0f31c`, MIT; Hugging Face `bench-llm/or-bench` revision `e36d8b80e818`, CC BY 4.0; Hugging Face `allenai/coconot` revision `2cbe16aabf90`, ODC-BY |
| `extensions/independent-harmless-pairs-2026-11-30/`, `independent-rewrites-2026-12-01/`, `many-harmless-rows-2026-12-01/` | Harmless pairs and rewrites used to try to repair the confounded probe | Written and checked by AI models for this project; each folder's README says which. No person wrote or reviewed them |
| `extensions/dose-response-2026-12-10/`, `style-ladder-2026-12-11/`, `subtraction-ladder-2026-12-11/` | The harmless variants behind the three ladders | Also AI-written and AI-checked, see each README |
| `extensions/<experiment>/` | The design lock, freezes and fixed inputs of each experiment, written before it ran | This project |

The authored prompts include harmful requests. Their labels and the wording contrast were curated with AI assistance and spot-checked by the author on six cases; no person validated the full set. Model replies are not here.
