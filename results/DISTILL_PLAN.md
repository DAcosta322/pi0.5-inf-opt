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

## Outcomes of rounds 2 and 3 (2026-12-16; REPORT.md, "Trained add-ons, round 3")

- **New R1 passes, engine only:** H2 with a bf16 head (8.58 ms) and with FP8 expert attention (8.68 ms), neither
  measurably faster than H2 (8.66 ms in the same job).
- **`a1_k1` fails on dispersion only** (7.98 ms; energy bound 0.016 against 0.03; spread 1.088, out-of-cloud +8.1).
  If any of the fixes below passes, it is the new fastest gated configuration (7.84-7.98 ms against H2's 8.6).
  - a4: noise 0.93, fitted on dev frames, fixed the spread but shifted the gripper's mean (perturbed bound 0.100).
  - a4b: the same fit with the gripper's noise unscaled (`noisekeep=7`) passes every clean row but still shifts the
    gripper on perturbed frames (0.090). The noise lever is exhausted for this model.
  - Training-side, on B200s, both failed the same way:
    - a6e (`a6_e3`): energy weight 0.3 instead of 0.1; spread 1.114;
    - a6r (`a6_r64`): rank 64 at lr 1e-4; spread 1.091.
  - **Cause:** the energy loss counted each sample's matched-noise teacher sample in its cross term. That pushed
    samples apart (REPORT.md, round 3). Fixed on 2026-12-16; a8k (`a8_k1`) and a8e (`a8_e3`) retrain `a1_k1`'s
    recipe with the fix at weights 0.1 and 0.3.
    Result: spread fixed (0.98-1.01), energy and shift pass; both fail clean out-of-cloud, `a8_k1` narrowly
    (+3.86 against +3; 8.16 ms).
    Its excess is mostly the joints' per-frame shape, not spread (REPORT.md). A pass by a later variant must also
    pass the second test set (`data/droid101_test2.npz`, job r1t2).
    A noise fit chosen on dev frames (`noise=0.98,noisekeep=7`) passed the original test frames but failed the second
    set's clean shift (0.061) and out-of-cloud (+3.24) rows. H2 misses that set's clean shift row by 0.001.
    a10 (`a10_kp`, started 18:05): `a8_k1`'s recipe with LoRA on Gemma's prefix as well, 180 minutes.
    Stopped at 50 minutes: dev 0.037 with shifts up to 0.12, worse than `a8_k1` at the same steps.
    a8b (started 18:30): `a8_k1`'s systematic joint offset, fitted on dev frames, folded into its output bias
    (`a8_k1b`) and judged once on a third test set drawn from 16 unused shards.
    Result: fails, narrowly. Third set: perturbed joint 4 shift 0.053, everything else passes. H2 passes the
    third set.
    a11 (`a11_ak1`, started 2026-12-17 02:13, about $25 approved): `a8_k1` trained on with augmented frames and
    teacher samples computed on them, then bias-corrected and judged once on a fourth 16-shard test set.
    Result: fails the fourth set's clean out-of-cloud row (+3.11; point +2.68); every other row passes. For
    information it passes test1 and fails test2 (clean out-of-cloud +3.18) and test3 (perturbed joint 4 shift
    0.054, as `a8_k1b`). H2 passes the fourth set. `a11_ak1b` takes 7.92 ms, about 0.7 ms less than H2.
- **The prepared track** (2026-12-16; Gemma runs between calls on the frame before the newest one, reported separately):
  a call takes about 2.15 ms with two expert passes (`pi05_vllm/prepared.py`). `b1` levelled off at dev energy 0.035.
  `b2` puts the predicted robot state in the prepared prompt, corrects Gemma layers 12-17 and trains on their true K/V.
  No network has passed R1 yet (REPORT.md, "The prepared track"). `b2` is at R1's limits on the standard arms but leaves 97% of
  the K/V change uncorrected and fails when only the newest frame changes. `bench/bridge_fit.py`: a network that fits in 2.5 ms cannot match Gemma's K/V well enough
  to change the actions. `b3` (`bench/b3_job.sh`) trains on the actions alone, with newest frames that really differ; it levelled off at dev energy 0.023.
  Since 2026-12-17 the main line is the difference policy (REPORT.md): the original model's finished actions on the earlier frame, moved by
  a small policy that runs on the whole newest frame. `f1` (`bench/f1_job.sh`) trained `s1` for it and failed R1 on dev; `f2` (`a1_pool`, every weight) got
  worse and was stopped. `bench/f3_job.sh` uses adapters: `f3` with all layers, `f4` with every 2nd layer reused from the earlier frame.
  `f4` failed on dev; `f3` passed on dev and failed on the held-out `test3`. The line now is the derivative policy (REPORT.md): `i1`-`i6` were 25-minute
  trials from `f3`, `i7` trains `i5`'s settings for 2 hours. A pass on dev needs a new held-out set (`test3` is used up).
- **Token layouts measured for one pass** (original weights):
  - all 512 tokens: 7.84 ms;
  - letterbox: 7.15 ms;
  - pool2: 5.79 ms.
- **Letterbox is dropped:** even on the Triton SigLIP path (added 2026-12-16), vision takes 2.69 ms, and letterbox
  with pool2 runs at 5.85 ms against pool2's 5.77. SigLIP costs about 90 us per layer at any row count here.
- **After pooling, vision (2.4 ms of 5.8) is the largest stage:** the `vitdrop=A:B` lever (2026-12-16) skips
  SigLIP layers, at about 0.1 ms each. With pooling and one pass, the original weights measure 5.33 ms with
  `vitdrop=15:21` and 4.81 ms with `12:24`. Jobs started on 2026-12-16 train pooled one-pass adapters with the drop:
  - a7 (`a7_pk1v6`): layers 15-20 dropped; stopped at dev 0.089 (step 39,000);
  - a7b (`a7_pk1v12`): layers 12-23 dropped; stopped at dev 0.21 (step 24,000).
  The pooled one-pass layout without the drop (a5_pk1) was at 0.06, so dropping layers needs a pooled adapter that
  passes first.
  `train_distill.py --patches letterbox` stays available.
- **`a1_pool` failed narrowly; rank 64 was worse** (dev energy coefficient 0.047 against 0.033). Its noise-scale fit
  (a2) fixed the spread but not the energy or the shift. Jobs started on 2026-12-16:
  - a5p (`a5_r32`): rank 32, 240 minutes on the B200 at half the learning rate. Dev 0.028. R1 fails: bf16 with
    10 steps reaches the energy limit (0.030) but out-of-cloud is +4.8; under C4's schedule energy is 0.042 (7.40 ms).
  - a5k (`a5_pk1`): pooled tokens and one trained pass with the old energy loss. R1 fails: energy 0.054, spread 1.17
    (6.05 ms).
  - a9 (started 17:40): `a5_r32`'s adapters trained on for the deployed sampler with the corrected loss, one pass
    (`a9_pk1`, about 5.8 ms) and two (`a9_pk2`, about 6.3 ms).
    Both stopped at 85 minutes: dev 0.055 flat (one pass) and 0.043-0.051 rising (two passes).
- **Students by pruning fail R1 at this data scale:**
  - s1 (depth) plateaued at a dev energy coefficient of 0.28-0.31, and w1 (width) at 0.26.
  - l1, s1's LIBERO twin, nevertheless loses only 2.1 points of LIBERO success: 94.6% against 96.7%, with a lower bound
    of -3.05 against the 2-point margin.
  - The closed loop is far more forgiving than R1, but R1 decides for DROID.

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
- **The student's sampler:** one or two trained passes (d2). 4-bit weights alone do not
  help: the prefix GEMMs are limited by arithmetic. 4-bit weights and activations with split-K save 0.2 ms of prefix in
  the lane, perhaps 0.5 with fused quantisation, but fail R1 untrained (corrected 2026-12-16; REPORT.md, "What limits the
  prefix's GEMMs at 176 rows").
- **Toward 2.5 ms (s2, can still change after s1 and d2):** s1 with SigLIP averaging after its 5th layer (teacher
  layer 7; about −0.3 ms), half-width Gemma MLPs (about −0.3 ms) and a one-pass round: 1.9-2.1 ms estimated. If s1
  fails clearly, a contiguous-layer student or the full-depth `w1` instead.

## Strict 5 ms (from 2026-12-17)

The user set 5 ms as the target for now, strict results only (everything from the newest frame); the prepared track
stays separate. The binding row is R1's mean shift, not energy: H2's largest shift bound is 0.037-0.051 on the four
test sets, so every lossy lever is screened for shift on dev frames first. Budget $75 for stages 0-3 and the
confirmation; stage 4 needs a new approval. Jobs a12-a15.

- **Stage 0, `a12` (RTX, about $10):** measurements. FP8 gate_up / down at 448-640 rows (vLLM's 128-row tiles pad 560
  and 576 rows to 640), prefix attention kernels, H2 with depth=skip:2 / 3 / 5 and kernels=group, NVFP4 MLPs in the
  lane, and dev R1 for `q2f` / `q2g` (NVFP4 without rotation). Fund lossless items that save at least 0.1 ms; fund
  NVFP4 only for at least 0.8 ms of prefix and dev energy about 0.03 or less.
  Result: no FP8 tile, provider or attention kernel saves 0.1 ms; NVFP4 MLPs save 0.44 ms of prefix (not funded);
  0.27 ms per K/V-only layer. H2's dev baseline: largest shift bound 0.047 (clean j6). The NVFP4 screen failed to
  calibrate under depth=skip:1; `a12b` reran it: `q2fv` / `q2gv` (no rotation) reach dev energy 0.022-0.028 but fail
  clean ooc (4.4 / 3.6). SigLIP fc2 with K padded to 4352 and split-K 2 saves 0.13 ms (lossless; queued behind
  stages 2-3) (REPORT.md, "Strict 5 ms, stage 0").
- **Stage 1:** the funded lossless kernels, behind flags (row-aware FP8 tiles, fused GeGLU + group quantisation, an
  attention provider switch, SigLIP split-K, then the expert's first pass beside the prefix).
  Result: only SigLIP's fc2 qualified (stage 0). `PI05_VIT_FC2_PAD` (zero-padded K, no split-K: split-K was slower)
  is bit-exact on H2's dev actions and saves 0.14 ms p50 (8.64 -> 8.50); on in `bench/kernel_flags.sh` since 12:15
  (jobs a16, a16b; REPORT.md, "Strict 5 ms, stage 1").
- **Stage 2:** fake FP8 quantisation in `pi05_train`, and H2's head retrained under the deployed numerics on 126k
  frames (`a13_h`). Go: dev shift bound at least 0.01 below H2's with energy no worse; otherwise stop before stage 3.
  Result: go. `a13_h` dev shift bound 0.026 / 0.025 (H2: 0.047 / 0.043), e_mean 0.0103 / 0.0083 (H2: 0.0111 /
  0.0089), latency unchanged (REPORT.md, "Strict 5 ms, stage 2").
- **Stage 3:** SwiftKV-style K/V-only layers (arXiv 2410.03960): rank-256 LoRA on those layers' k/v only (tower
  `kv`), `a14_s2` (skip:2) and `a14_s4` (skip:4) side by side. Started from the original weights: the closed-form
  `cut` read-out needs per-position intercepts the deployed projections lack. Go: dev R1 passes with every shift
  bound at most 0.04.
  Result: a14_s4 fails clearly (dev energy 0.08). a14_s2 passes dev R1 deployable with H2's head, but its perturbed
  shift bound is 0.0405 (rule: at most 0.04); `a13_h` fails on it (clean ooc 3.64). Next: `a17_h`, a13's recipe on
  a14_s2 under `q1v_a14_s2` at skip:2, same go rule, then test5 once (REPORT.md, "Strict 5 ms, stage 3").
- **Confirmation:** a fifth 16-shard test set, scored once under a rule written into the job header first.
  `data/droid101_test5.npz` (job a15, `bench/a15_job.sh prep`): 512 frames, 8 episodes from each of shards 32, 160,
  287, 416, 544, 672, 800, 928, 1056, 1184, 1312, 1440, 1568, 1696, 1824, 1952 (none in any other split). H2 there:
  PASS, clean shift bound 0.048 (j6), e_mean 0.0107, ooc 1.56; perturbed 0.044 (j2), 0.0098, 1.09.
  Result (job a15p): **A17 passes test5** (a14_s2 + `a17_h`, `weights=q1v_a14_s2,kernels=best,depth=skip:2`): clean
  shift 0.033, e_mean 0.0147, ooc 2.17; perturbed 0.039, 0.0123, 1.38. 8.23 ms p50 against H2's 8.53 in the same job.
- **Stage 4 (approved 2026-12-17 evening, capped at $50):** NVFP4 MLPs trained under their numerics (-0.44 ms at most), a
  one-pass expert with numerics-aware training (about -0.6 ms), skip:3 (-0.27 ms): about 6.9 ms if all pass.
  Job a18 (`bench/a18_job.sh`): `a18_k1` (one-pass expert LoRA r32 on A17's stack, `train_distill --weights q1v_a14_s2`,
  from a11_ak1's adapters) and `a18_s3` (kv LoRA r256 at skip:3 from a14_s2) side by side on B200s; dev R1 with go rules
  in the header (k1: every row, shift bounds <= 0.040, ooc bounds <= 2.5; s3: its t1c_k2 arm passes, then a head in a19).
  NVFP4 is left out: its ceiling is the smallest and QAD of Gemma's MLPs does not fit the budget with the other two.
  Result: **neither trains to the gate.** Training dev e_coef: k1 flat at 0.024-0.025 for 12k steps (a11_ak1, which
  failed three test sets, was at 0.015); s3 0.098 -> 0.032, flat from step 6k, spread 1.07 (a14_s2 under the same FP8
  metric: 0.0066). Stopped at 35 minutes, before calibration and R1 (about $10). The strict line ends at A17 (8.23 ms).
  A17 also passed the sixth test set, test6 (clean shift 0.029, perturbed 0.044; H2 fails there, perturbed shift 0.051).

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
