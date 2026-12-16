# Adapters and a student model (from 2026-12-14)

**Decision (user, 2026-12-14):** pursue both adapters on the frozen π0.5 weights and a smaller student distilled
from π0.5. The frozen-weights, small-add-on scope ends at about 6.5–7 ms (C4 9.5 ms, H2 8.95 ms measured). 2.5 ms
needs fewer prefix tokens, fewer layers or 4-bit compute, and every training-free form of these failed R1.

## Gate

The gate stays R1, with unchanged thresholds, against the original `pi05_droid`. Each distilled checkpoint gets two
arms (`bench/distill_common.sh`):

1. **Model quality alone:** the levers it was trained under, bf16 weights, openpi's 10 steps.
2. **Deployable:** C4's 4-step schedule, its own FP8 artifact `q1v_<name>`, `kernels=best`, the same levers.

**Reading a training log against R1.** The dev evaluation logs R1's energy coefficient (`e_coef`, 128 dev frames,
16 noises) next to the same-noise MSE. R1 passes when the bound on e_mean is at most 0.03, so a log needs e_coef
well below 0.03. Round 2's add-ons give the MSE scale: R1's e_mean ran 5-9 times the final dev MSE (t1c_k2 0.0018 ->
0.011, pass; t1c_k1 0.0073 -> 0.035; t2c_c1 0.0067 -> 0.050; t2c_c2 0.0089 -> 0.078). A pass needs a dev MSE of
about 0.004 or less; s1 sat at 0.12.

Closed-loop evidence for a student needs a LIBERO student, distilled from `pi05_libero` on LIBERO frames. The plan
was to wait until a DROID student passes or nearly passes R1. It runs after s1 and d1 instead (job l1, 1531): s1 is
far outside R1 (energy coefficient about 0.3 from step 3,000 on), and LIBERO passed two levers that R1 rejects (job
1482), so whether such a student still succeeds in closed loop is the question that decides the student track.

## Method (`pi05_train/train_distill.py`)

- **Teacher targets:** openpi's velocities at the 10 points of each cached euler10 trajectory (`teacher_cache.py`,
  8 noises per frame).
- **Main loss:** the student's velocity at 3 of those points for 4 of the noises. Robot dims only; the first 8 actions
  weigh 1, the rest 0.25.
- **Feature terms (students only):** each kept layer's K/V against the teacher layer it came from, and SigLIP's image
  tokens, each weighted 0.1.
- **Levers during training:** applied exactly as the fast lane applies them (`tokens=pool2`, `depth=skip:N`).
- **Export:** to the converter's checkpoint layout. Adapters are merged (W + s B A), so they cost nothing at run time.
  Students are checkpoints with fewer layers; the engine reads layer counts from `config.json`.

## Rounds 1 and 2 (Slurm: 1503 s1 and 1502 d1 done, 1531 l1 trained; on Modal from 2026-12-15: s2, d2k, t3h, d2a, t3e, a2, then l1m)

Since 2026-12-15 the jobs run on Modal, several at once (README, "Where jobs run"): training on a B200 (about twice
the Slurm RTX's frames per second, so the same --max-minutes budgets train for about twice as many steps), R1 and
latency on the RTX PRO 6000. d2 and t3 run as two parts each (`d2_job.sh adapters|k1`, `t3_job.sh engine|head`).

Latency estimates use the measured prefix cost model (0.096 + 0.000328 x rows ms per full layer), vision 2.39 ms,
28 us per expert layer and pass, and about 0.3 ms of host time and graph overhead.

| run | what changes | trainable | estimated p50 |
|---|---|---|---|
| `a1_pool` (d1) | 128 pooled image tokens, skip:1, LoRA r32 on SigLIP, Gemma, expert | ~70 M | ~7.1 ms with C4's schedule, ~6.4 ms with a 2-pass head |
| `a1_pp` (d1) | `a1_pool` with proportional attention (`prop=both`; only if its lane passes `bench/merge_check.py`) | ~70 M | as `a1_pool`, plus the Triton prefix attention's cost |
| `a1_merge6` (d1; replaced `a1_skip4`) | `a1_pool` with SigLIP's 2x2 averaging moved before its layer 6 (`merge=vit:6`) | ~70 M | ~5.9 ms (C4), ~5.2 ms (head) |
| `s1` (s1) | 8 of 18 Gemma/expert layers (0,1,5,6,10,14,16,17), 10 of 27 SigLIP layers (0,1,2,7,10,13,22,24,25,26), pool2; layers chosen by the layer-removal probe (REPORT.md). Stopped at step 21,000 by a node failure; the requeued job exports and evaluates those weights (dev energy coefficient 0.31) | ~1.2 B | ~3.4 ms (C4's schedule) |
| `l1` (l1) | the LIBERO twin of s1: pi05_libero distilled into s1's layers with pool2, on about 70k frames from the lossless policy's rollouts from random placements; closed loop in bf16 and deployable against job 1468's reference | ~1.2 B | as s1 |
| `s1_k1` (d2) | s1 fine-tuned (all weights) for one expert pass: `--objective endpoint --passes 1 --energy-weight 0.1`; d2 trains s1_k1 and s1_k2 only if s1's bf16 R1 arm has a worst-subset e_mean bound of at most 0.15 (5x the limit) | ~1.2 B | 2.5-2.7 ms |
| `s1_k2` (d2) | the same for two passes | ~1.2 B | 2.7-2.9 ms |
| `a1_k1` (d2) | pi05_droid, LoRA r32 on the expert only, one pass, skip:1 | ~20 M | ~8.3 ms |
| `s2v` (s2, only if s1's worst-subset e_mean bound is at most 0.15) | s1 with its Gemma MLPs pruned to 8,192 channels and merge=vit:4 (SigLIP layers 10-26 on 64 tokens per camera), retrained | ~1.0 B | 2.6-2.8 ms (C4) |
| `s2_k1` (s2) | s2v trained for one pass | ~1.0 B | 1.9-2.1 ms |
| `w1` (s2, otherwise: the expected branch) | all 18 layers, Gemma MLPs pruned to 8,192 channels, pool2, merge=vit:6, skip:1 | ~2.5 B | ~5.8 ms (C4), ~4.2 ms (one pass) |

d1 also measures latency for the combinations on the original checkpoint (pool2 and merge=vit:6 or vit:3, with and
without a head): latency does not depend on weight values. The endpoint objective and the s2 placeholder follow the
second reading list (README, "Papers 182-306").

## Next rounds, by outcome

- **`a1_pool` passes:**
  - Combine it with skip:4 (if `a1_skip4` passes) and with letterbox patches (320 instead of 512 SigLIP patches; vision
    about −0.9 ms).
  - Retrain the 2-pass head on the merged model.
- **`a1_pool` fails narrowly:**
  - Try rank 64, longer training and the extra frames.
  - Or keep every content token and pool only the letterbox padding (the c1 layout).
- **`s1` fails clearly (the case, 2026-12-14):** CPU probes on its step-15,000 weights (REPORT.md, "Student s1 in
  training") find a fit limit, not overfitting: energy coefficient 0.287 on its training frames, 0.280 on dev frames,
  0.273 even without compounding along its own trajectory. A deeper student (10-11 layers, about 4 ms) or longer
  training would narrow the gap, not close a factor of ten. s2 tests the other axis, width at full depth (`w1`).
  `--targets online`, `--augment` and `--on-policy` (README) are ready for a student that does overfit or compound.
- **`s1` fails narrowly:**
  - Train longer.
  - Add image perturbations to training, with an online teacher.
  - Then a LIBERO student for closed-loop evidence.
- **The student's sampler:** one or two trained passes (d2). 4-bit weights are out: at 192 rows the fastest 4-bit
  prefix GEMMs are slower than 8-bit (README, "Papers 182-306").
- **Toward 2.5 ms (s2, can still change after s1 and d2):** s1 with SigLIP averaging after its 5th layer (teacher
  layer 7; about −0.3 ms), half-width Gemma MLPs (about −0.3 ms) and a one-pass round: 1.9-2.1 ms estimated. If s1
  fails clearly, a contiguous-layer student or the full-depth `w1` instead.

## Data and disk

- **Frames:** 126,624 training frames from 7,914 episodes:
  - `data/droid_train`: 41,168 frames, 2,573 episodes.
  - `data/droid_train2`: 85,456 frames, 5,341 episodes, 144 shards fetched on 2026-12-14 (3.5 GB, about 10 minutes).
  - Job s1 built the teacher cache for `data/droid_train2` (`data/teacher_cache/s8_t2`, 6.1 GB, 27 minutes at
    52 frames/s); every run trains on all frames. s1 trains at about 24 frames/s (batch 16), about 6 epochs in
    its 540 minutes.
- **Disk budget:**
  - New data: about 10 GB.
  - Each adapter checkpoint: 6.7 GB plus a 2.4 GB FP8 artifact.
  - The student: about 3 GB plus its artifact.
  - Losing checkpoints are deleted after their R1 result.
