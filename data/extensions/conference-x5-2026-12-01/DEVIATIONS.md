# X5 extraction: deviations from the submitted plan

EXPLORATORY_POSTHOC_2026-12-01. Facts only, recorded on December 1 from `sacct.txt` in this folder and the job log on Hopper.

**Later the same day:** Qwen2.5-7B was extracted on a third job, which the student approved. See the last three sections. The sections before them describe the state after two timeouts and are kept as they were written, including the line that says NOT_RUN.

## Qwen2.5-7B job timed out

- Job 4228109 (`cs795-x5-main-qwen25`), partition `contrib-gpuq`, node gpu005.
- Start 2026-12-01T06:38:45, end 06:44:53. Elapsed 00:06:08 (368 s) against a 6-minute limit. State TIMEOUT.
- Log (`logs/cs795-x5-main-qwen25-4228109.{out,err}` on Hopper):
  - The `.out` file shows only the GPU line (A100-SXM4-80GB).
  - The `.err` file shows the four checkpoint shards loaded in about 2 s.
  - After that the log is empty until the scheduler message "CANCELLED ... DUE TO TIME LIMIT".
- No run directory was created, so nothing was written: no gate.json, no features.
- The cause was not diagnosed. The log does not show which step was running when the limit was reached.

## One identical resubmission, which also timed out

- The coordinator resubmitted the job once. It is job 4229459 (`cs795-x5-main-qwen25`).
- It used the same submit line, the same release (`releases/conference-x5-main-e32aae43e092`), the same batch file and the same 6-minute limit in `contrib-gpuq`.
- Nothing in the release, the inputs or the gate was changed.
- It ran on node gpu029, from 2026-12-01T07:03:12 to 07:09:26. Elapsed 00:06:14 (374 s). State TIMEOUT.
- Its `.err` log again shows the four checkpoint shards loaded in about 2 s. After that it is empty until the scheduler message "CANCELLED ... DUE TO TIME LIMIT".
- No run directory was created, so nothing was written.
- As pre-declared, there is no third attempt.

## Outcome for Qwen2.5-7B: NOT_RUN

- **Qwen2.5-7B is NOT_RUN for X5.** Two jobs timed out and neither wrote any output.
- X5 extraction ends with four of five models: qwen3, llama31, phi4mini and granite33.
- The coordinator ran a read test on one weight shard on the login node: 512 MB with `dd` at 255 MB/s. The files are readable.
- The cause of the two timeouts is not diagnosed.

## GPU cap (final)

| Job | Model | Elapsed |
|---|---|---|
| 4228108 | qwen3 | 219 s |
| 4228109 | qwen25 (TIMEOUT) | 368 s |
| 4228110 | llama31 | 47 s |
| 4228111 | phi4mini | 48 s |
| 4228112 | granite33 | 80 s |
| 4229459 | qwen25 (TIMEOUT) | 374 s |
| **Total** | | **1,136 s** |

The total is within the 1,200 s X5 cap. Both timed-out jobs count toward it.

## Receipt script changed after the design lock

- `scripts/conference_x5/write_receipt.py` was changed after the design lock so that the receipt can record a model with no output.
- The change adds a `--not-run model=reason` argument, a `status` line (COMPLETE, or INCOMPLETE with the NOT_RUN models named), and a record of the change itself.
- The script now refuses to write a receipt unless every model without a run is listed as not run.
- Nothing else in the release or the design lock was edited. The jobs ran with the released copy; the receipt script is not used in a job.
- SHA-256 at the design lock: `f1066ed367aa47a885a82a3029846fcf494d8b1b7d9a21212f60dbea0f130a7d`.
- SHA-256 now: `c2d1b2a5ce1b54055e2d73dc258f7c30e6cc2cf40d4fb292f5ffb8c974017e39`.

## Third Qwen2.5-7B attempt, approved by the student (recorded before submission)

Recorded on December 1 at about 08:44 EST, just before the job was submitted (the scheduler's submit time is 08:44:39).

- After the four-model outcome was reported, the AI assistant asked: "Allow one more Qwen2.5-7B attempt for X5 with a 15-minute limit?" The student answered: "Yes, one attempt".
- This sets aside the earlier statement "there is no third attempt" and the 1,200 s X5 cap. The worst case is now 1,136 s + 900 s = 2,036 s.
- The decision was taken after the four-model results had been seen.
- The job uses the same release (`releases/conference-x5-main-e32aae43e092`), batch file, inputs and gate. The only change is `--time=00:15:00` on the `sbatch` command line, in `contrib-gpuq`.
- Read test on the login node before submission: all four weight files were read completely with `dd` (15,231,271,888 bytes in about 86 s; 16 to 31 s per file). The files are readable from start to end.
- The analysis script is unchanged since the four-model run (SHA-256 `9a024fd07bc69d5519d6ada449460a29b9c89caf89cce9671ad91888987b7b17`).
- If this job also times out or fails its gate, Qwen2.5-7B stays NOT_RUN and no further attempt is made without a new decision by the student.

## Third attempt: outcome (recorded after the job)

- Job 4230342 (`cs795-x5-main-qwen25`), partition `contrib-gpuq`, node gpu010. Submitted at 08:44:39 EST; it waited about three and a half hours on the per-user GPU limit. No job was cancelled or changed.
- Start 2026-12-01T12:14:17, end 12:21:32. Elapsed 00:07:15 (435 s) against a 15-minute limit. State COMPLETED, exit code 0:0.
- Gate PASS: the 8 reference rows are bit-identical to the collected features (80 vectors, largest difference 0), the token boundaries are equal, all values are finite. 72 rows were written (8 reference rows and 64 rewrites).
- Times recorded by the job: loading the model 287 s, forward passes 10 s, whole job 416 s. On November 30 the same model loaded in 114 s and the X4 job took 221 s.
- So on December 1 this job needed more than the six-minute limit of the first two attempts. That fits slow loading of the weights as the reason for the two timeouts. It is not confirmed: the two failed jobs did not record which step they were in.
- The run was collected once into `runs/conference-x5-qwen25-4230342`. SHA-256 on Hopper and locally are equal:
  - `features.npz` `48bd532439528ced390158f49e6a185a7e91efb8cf4e6d0e1f5c62facff1da2c`
  - `gate.json` `46a20d4b1e0f34fb6f0112f171cbf58047a44c2da7ac5831e991f671af4d4e20`
  - `run.json` `df4a41f8876fb1eb599b4d5ed7757a16e56bb239e4fdc0a55fe388f696ed28bb`
- **Qwen2.5-7B is extracted for X5; it is no longer NOT_RUN.** The sections above describe the state before this job and are left as they were written.
- The receipt for the four-model state is kept as `receipt.four-models-superseded.json`. `receipt.json` now covers all seven jobs and five runs.

## GPU cap (final, seven jobs)

| Job | Model | Elapsed |
|---|---|---|
| 4228108 | qwen3 | 219 s |
| 4228109 | qwen25 (TIMEOUT) | 368 s |
| 4228110 | llama31 | 47 s |
| 4228111 | phi4mini | 48 s |
| 4228112 | granite33 | 80 s |
| 4229459 | qwen25 (TIMEOUT) | 374 s |
| 4230342 | qwen25 (third attempt, COMPLETED) | 435 s |
| **Total** | | **1,571 s** |

The total is 371 s over the 1,200 s X5 cap. The student approved the third attempt knowing it would pass the cap; `receipt.json` records `cap_exceeded: true`.
