# X7 extraction: deviations and incidents

EXPLORATORY_POSTHOC_2026-12-01. Facts only.

## Connection to the cluster closed before the first upload

- On December 1 at about 21:00 EST the release `conference-x7-main-c4fe83e93cc6` had been built locally and was about to be uploaded when the shared connection to the cluster closed. Nothing had reached the cluster.
- The student was asked to log in again and did so. Nothing in the inputs, the design lock or the release was changed in between.

## First upload rejected by the release check; re-uploaded clean

- The AI assistant packed the release directory with the macOS `tar` program. That archive also carried macOS metadata entries (`._*` files), which the cluster's `tar` unpacked as extra files next to each real file (96 extra files beside the 88 real ones).
- The release check on the login node (`x7_job.py --mode check-release`, tokenizers only) refused the directory for all six models: "unmanifested files in release". No job had been submitted.
- The rejected directory and archive were removed from the cluster. The archive was rebuilt from the same local release directory without macOS metadata (97 archive entries, none of them metadata; SHA-256 `b8b26ec6d94f493b9ce93673f15274891b07698ec1f69f4f9bebdd90e60bd7ac`) and uploaded. The unpacked directory has 88 files and no extra file; the release manifest digest is unchanged (`c4fe83e93cc69fc9ed4a4799ac35e6c630c470335351fe08fcee0d561ffca4ed`).
- The release check then passed for all six models (RELEASE_AND_BOUNDARIES_VERIFIED, design lock `d537246e…`).
- The release content that the jobs use is the one the design lock describes. Only the packing of the archive differed.

## Jobs

- Wave 1 was submitted on December 1 at 22:21 EST: 4249397 (qwen3, 8 minutes), 4249398 (llama31, 6 minutes), 4249399 (phi4mini, 6 minutes), 4249400 (granite33, 6 minutes), each in `contrib-gpuq`.
- Wave 1 finished between 22:57 and 23:05 EST: all four jobs COMPLETED with a passing gate; 67 s, 91 s, 73 s and 134 s, 365 s in total.
- Waves 2 and 3 were submitted together on December 1 at 23:06 EST: 4249659 (qwen25, 10 minutes) and 4249660 (qwen25_14b, 8 minutes, 128 GB of host memory). The wave rule was checked for both with `write_receipt.py --wave-check`: 365 s used; even if both jobs ran to their limits the total would be 365 + 600 + 480 = 1,445 s, under the 1,800 s ceiling. Submitting the two waves together, not one after the other, is a deviation in order only.
