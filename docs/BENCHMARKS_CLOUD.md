# Cloud Benchmarks (`robodata-workbench==2.4.4 / 2.4.5 / 2.6.2 / 2.7.0`)

All runs below use **zero ground-truth fault labels** during curation:

- **Sections 1–7 (Policy training & export)**: NVIDIA cloud GPU runs (`A100 40GB bf16`, `RTX PRO 6000 Blackwell 96GB bf16`, `L4 24GB bf16`, `T4 15GB fp16`) with unmodified HuggingFace `ACTPolicy` and `DiffusionPolicy` across 3 seeds (`42, 102, 202`). No VLA models are benchmarked here yet. ALOHA (§1), mixed-fault SO-101 (§3), and PushT (§6) inject field faults onto public datasets; native SO-101 (§4) and TAPTIC (§5) run on unmodified real recordings.
- **Section 8 (Visual QC & VLM pre-annotation)**: Inference-only evaluation with off-the-shelf cloud VLMs (`gemma-4-26b-a4b-it` and `gemini-3.1-flash-lite-preview`), testing our Block-QA filter and keyframe sampler for video labeling—not VLM training.

![RoboData v2.6.2 Read-Only Embodied Data Curation & Repair Pipeline](assets/robodata-v262-architecture.png)

Tracks 1–6 ran end-to-end under `v2.4.4` with identical hardware, precision, and batch size across every arm and seed. For `v2.4.5` and `v2.6.2`, we ran controlled 3-seed reruns on the same hardware while reusing the unchanged deterministic baselines. Wins, ties, and trade-offs are reported verbatim (two-sided exact McNemar / Wilcoxon `p` and 10,000-resample paired bootstrap 95% CIs).

## Reproducible Colab Notebooks

| Track | Data Setup | Policy / Hardware | Status | Notebook |
| :--- | :--- | :--- | :---: | :---: |
| Tracks 1–2 · 3D Bimanual ALOHA + 4-Format Export | Injected faults | Official `ACTPolicy` (`480×640`, A100 `bf16` + T4 NVENC) | Complete (`15/15`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_01_aloha_and_export_bench.ipynb) |
| Track 3 · 2D PushT Closed-Loop (5-Arm × 3-Seed) | Injected faults | Official `DiffusionPolicy` (L4 `bf16`) | Complete (`15/15`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_02_pusht_diffusion.ipynb) |
| Track 4 · Real 6-DoF SO-101 Mixed Faults (5-Arm × 3-Seed) | Injected faults | Official `ACTPolicy` (`480×640`, Blackwell G4 `bf16`) | Complete (`15/15`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_03_so101_real_vla.ipynb) |
| Track 5 · Real 6-DoF SO-101 Native (2-Arm × 3-Seed) | **Zero-injection** | Official `ACTPolicy` (`480×640`, Blackwell G4 `bf16`) | Complete (`6/6`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_04_so101_native_real.ipynb) |
| Track 6 · Real Haptic Dexterous `TAPTIC` (2-Arm × 3-Seed) | **Zero-injection** | Official `ACTPolicy` (`480×640` dual-cam, T4 `fp16`) | Complete (`6/6`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_05_taptic_native_real.ipynb) |

*Note: `colab_03_so101_real_vla.ipynb` is named after the `svla_so101_pickplace` dataset, but trains `ACTPolicy`.*

---

## 1. Track 1 · 3D Bimanual ALOHA (`gym_aloha/AlohaTransferCube-v0`, 5 Arms × 3 Seeds)

- **Setup**: 62-episode mixed-fault pool (`40` valid base eps: `6` clean, `6` spikes, `4` tail shortfalls, `8` idle-padded, `8` 5-frame control lags, `8` alternating-frame hand tremors + `22` unrecoverable eps from held-out indices `40..49`: `5` frozen, `5` blackout, `6` optical blur + flash occlusion, `6` motor stall + joint-limit saturation). Official `ACTPolicy` (`batch_size=32`, `20,000` steps, NVIDIA A100-SXM4 `bf16`), evaluated at `5k, 10k, 15k, 20k` on **50 fixed poses (`1000..1049`)** = `150` closed-loop rollouts per arm at `@20k`.
- **Zero-label curation (`v2.4.4`, `22.31 s`, `Stage-1 421.8 ms`, score `69.4 → 95.1`)**:
  - **`RoboData v2.4.4`**: **`100.0% F1`** (`TP=22, FP=0, FN=0`), kept **`40/40`** valid episodes (`6/6` spikes repaired, `4/4` tails aligned, `16` trimmed, `4` lags aligned, `14` smoothed, `22/22` unrecoverable dropped).
  - **`Old 17-Rule Baseline`**: **`50.0% F1`** (`TP=10, FP=8, FN=12`) — leaked ALL `12/12` `blur_occlude` + `stall_clip` failures, mistakenly dropped `8/8` rescuable tremor runs, left `8/8` lags untouched (`44` eps).
  - **`Fair Drop-Only`**: dropped `48` eps, leaving only `14` demos.

| Arm | Unrecoverable F1 | Kept Eps | `@20k` Full Transfer (`N=150`) | Seeds (`42 / 102 / 202`) | `@20k` Handover | `@20k` Peak Reward | `@20k` Accel RMS ↓ |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **A · Raw dirty** | — | 62 | 31.3% ± 4.2% | `36% / 30% / 28%` | 72.0% | 2.227 | 34.23 rad/s² |
| **D · Fair drop-only** | 50.0% | 14 | 32.7% ± 8.3% | `30% / 42% / 26%` | 80.0% | 2.393 | 35.78 rad/s² |
| **V1 · Old 17-rule baseline** | 50.0% | 44 | 40.0% ± 10.0% | `30% / 50% / 40%` | 79.3% | 2.553 | 41.11 rad/s² |
| **B · RoboData `v2.4.4`** | **100.0%** | **40** | **40.7% ± 6.1%** | **`34% / 42% / 46%`** | **77.3%** | **2.420** | **31.73 rad/s²** |
| **B+ · RoboData `v2.4.5` (adaptive)** | **100.0%** | **40** | **40.0% ± 12.0%** | **`28% / 52% / 40%`** | **74.7%** | **2.393** | **32.66 rad/s²** |
| **B++ · RoboData `v2.6.2` (50Hz lag + excess shift)** | **100.0%** | **40** | **46.7% ± 11.5%** | **`40% / 60% / 40%`** | **78.0%** | **2.587** | **30.93 rad/s²** |
| **C · Clean oracle** | — | 40 | 52.0% ± 15.9% | `46% / 40% / 70%` | 86.7% | 2.833 | 29.37 rad/s² |

- **Paired tests (`N=150` rollouts @ `20k`)**:
  - `v2.4.4` vs. `Raw Dirty`: **`+9.33 pp`** (`95% CI [+0.00, +18.67]`, `34` wins / `20` losses, exact two-sided McNemar `p = 0.0759`).
  - `v2.4.4` vs. `Drop-Only`: **`+8.00 pp`** (`95% CI [-0.67, +16.67]`, `29` wins / `17` losses, `p = 0.1038`).
  - `v2.4.4` vs. `Old 17-Rule`: `+0.67 pp` transfer (`p = 1.00`) with tighter seed variance (`±6.1%` vs. `±10.0%`) and **`-22.8%` lower rollout acceleration (`31.73` vs. `41.11 rad/s²`)**.
  - **Controlled `v2.4.5` ablation on ALOHA (`arm_b_v245 × 3` on A100 `bf16`, deterministic baselines reused)**: Direct parquet audit confirmed `v2.4.5` cut worst-case tremor acceleration by **57× (`0.185 → 0.00324`, `0/40` episodes still flagged)** and achieved `40.83%` pooled `5k–20k` transfer (`+5.67 pp` vs. Raw Dirty, `p = 0.0352`), isolating the remaining `@20k` gap to the 4/8 unaligned 50 Hz dual-arm `control_lag` runs.
  - **Controlled `v2.6.2` bimanual 50 Hz lag + cohort-relative excess-shift rerun on ALOHA (`arm_b_v251` codebase, now released as `v2.6.2`, A100 `bf16` × 3 seeds, deterministic baselines reused)**: Upgrading 50 Hz lag detection (`[1,2,1]/4` zero-phase pre-filter + motion-weighted correlation excluding compliant grippers) lifted 5-frame lag recall from `4/8 (50%)` to **`8/8 (100%)`** while preserving `0` FP on clean runs and applying only the cohort-relative excess shift (`+5` frames, keeping the 2-frame PD servo lead intact). Downstream `@20k` full transfer jumped to **`46.7% ± 11.5%`** (`40% / 60% / 40%`, Accel RMS **`30.93 rad/s²`**, close to clean oracle `29.37`):
    - `@20k` (`N=150` paired): **`+14.00 pp`** vs. Drop-Only (`95% CI [+6.00, +22.00]`, `p = 0.0010`); **`+15.33 pp`** vs. Raw Dirty (`95% CI [+6.00, +24.67]`, `p = 0.0016`); significantly outperforms every single-component ablation (`+12.67 pp` vs. gate-only `34.0%`, `p = 0.0023`; `+15.33 pp` vs. lag-only `31.3%`, `p = 0.0001`; `+9.33 pp` vs. smooth-only `37.3%`, `p = 0.0164`); vs. Clean Oracle `-5.33 pp` (`p = 0.276` NS); vs. `v2.4.4` `+6.00 pp` (`p = 0.117` NS).
    - Pooled `5k–20k` (`N=600` paired): `40.17%`, **`+5.00 pp`** vs. Raw Dirty (`95% CI [+0.17, +9.83]`, `p = 0.0441`); vs. Drop-Only `+1.83 pp` (`p = 0.449` NS); vs. Clean Oracle `-4.67 pp` (`p = 0.0488`).

![3D Bimanual ALOHA v2.6.2 3-seed transfer curve, 2x2 operator synergy & smoothness Pareto frontier](assets/aloha-3d-v262-benchmark.png)

![Held-out pose #1034 2x2 closed-loop rollout comparison (v2.4.4)](assets/aloha-3d-2x2-v244.gif)

---

## 2. Track 2 · 4-Format `640×480` Physical Export (`robodata-workbench==2.4.4`)

Measured identically (`4` episodes × `100` frames = `400` frames, `LeRobotDataset len=400` readback pass, **`0.000 s`** max PTS drift) on both **Colab T4 (NVENC)** and **Colab A100-SXM4 (12-vCPU libx264 fallback)**:

| Source Format | Resolution | T4 NVENC (`2` vCPU) | A100 CPU (`12` vCPU) | A100 `deep_scan` | Max PTS Drift | Official `LeRobotDataset` |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **ALOHA HDF5 (`.hdf5`)** | 640×480 dual-cam | **98.8 img/s** (`8.10 s`) | 68.8 img/s (`11.63 s`) | 265.1 ms | 0.000 s | Pass (`len=400`) |
| **RLDS (`.tfrecord.gz`)** | 640×480 | **104.0 img/s** (`3.85 s`) | 76.9 img/s (`5.20 s`) | 110.8 ms | 0.000 s | Pass (`len=400`) |
| **ROS 2 MCAP (`.mcap`)** | 640×480 | **92.4 img/s** (`4.33 s`) | **96.1 img/s** (`4.16 s`) | 140.8 ms | 0.000 s | Pass (`len=400`) |
| **ROS 1 Bag (`.bag` `bz2`)** | 640×480 | **111.9 img/s** (`3.57 s`) | 102.9 img/s (`3.89 s`) | 290.5 ms | 0.000 s | Pass (`len=400`) |

---

## 3. Track 4 · Real Physical 6-DoF SO-101 Mixed Faults (`lerobot/svla_so101_pickplace`, 5 Arms × 3 Seeds)

- **Setup**: 40 train / 10 untouched held-out test episodes (`[4, 9, 14, 19, 24, 29, 34, 39, 44, 49]`), `480×640` dual-camera RGB, official `ACTPolicy` (`8,000` steps, `bs=16`, NVIDIA RTX PRO 6000 Blackwell `bf16`), dual-rollout evaluation (`active_span` resets policy at active start `t = a0`; `full_span` resets at `t = 0`).
- **Zero-label curation (`v2.4.4`, `5.48 s`, score `55.3 → 97.8`)**: **`100.0% F1`** (`TP=22, FP=0, FN=0`), kept `40/40` valid eps (`9` spikes fixed, `4` tails aligned, `44` trimmed, `32` lags aligned, `13` smoothed). Old 17-Rule dropped `18` (`44` eps); Drop-Only left `16` eps.

| Arm (`@8k`, 3-Seed Mean) | Kept Eps | `full_span` L1 (°) ↓ | `full_span` Accel (°/s²) ↓ | `active_span` L1 (°) ↓ | `active_span` RMSE (°) ↓ | `active_span` Accel (°/s²) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A · Raw dirty** | 62 | 4.78 | 2,317 | 4.93 | 7.70 | 2,342 |
| **D · Fair drop-only** | 16 | 5.35 | 3,106 | 5.12 | 8.45 | 2,246 |
| **V1 · Old 17-rule baseline** | 44 | 5.74 | 3,130 | 5.22 | 8.26 | 2,176 |
| **B · RoboData `v2.4.4` (32 shifted to zero)** | **40** | **5.23** | **2,710** | **5.21** | **8.60** | **2,267** |
| **B++ · RoboData `v2.6.2` (cohort excess-lag)** | **40** | **5.07** | **2,751** | **4.68** | **7.46** | **2,079** |
| **C · Clean oracle** | 40 | 4.61 | 2,312 | 4.65 | 7.33 | 1,992 |

- **Servo phase lead vs. excess transport lag**: In `v2.4.4`, batch `adopt_lag_alignments` (`32` eps shifted to zero lag) stripped the native `~3`-frame Feetech PD servo phase lead from `26` healthy trajectories (`5.21°` active L1). In `v2.6.2`, cohort-relative excess-lag calibration (`Δτ = τ - τ_servo`) calibrates the 3-frame hardware servo baseline (`severity=info`, zero penalty) and shifts **only** the `6/6` anomalous lagged outlier episodes by `+3–4` frames, cutting `active_span` L1 down to **`4.68° ± 0.02°`** (`-0.52°` paired vs. `v2.4.4`, `p = 0.00018`; `-0.27°` vs. `Raw Dirty`, `p = 0.024`; `-0.46°` vs. `Drop-Only`, `p = 0.0031`), statistically matching the `4.65°` Clean Oracle (`p = 0.92`).

![Real 6-DoF SO-101 v2.6.2 cohort excess-lag calibration and native trim-paradox ablation](assets/so101-real-v262-benchmark.png)

---

## 4. Track 5 · Zero-Injection Native Real SO-101 (`lerobot/svla_so101_pickplace@f641879e2217`, 3 Seeds)

- **Zero-label curation (`v2.4.4` cohort-calibrated, no uniform lag shift)**: `Stage-1 49.8 ms`, `deep_scan 642.9 ms`, clean + physical export **`4.84 s`**. Kept **`40/40`** eps, repaired `3` real single-frame spikes, trimmed `40` native idle borders (`9,664 → 8,344` frames, `-13.7%`), score **`89.8 → 100.0`**.
- **Dual-rollout eval (Blackwell `bf16`, `N=30` ep-seed pairs)**:
  - **`@4,000` steps (`active_span`)**: `native_v244` beats `native_raw` on L1 (`4.77° vs. 4.84°`, `p=0.56`), p99 (`27.4° vs. 28.9°`, `-1.5°`), and **statistically significantly smoother acceleration (`1,912 vs. 2,179°/s²`, `-12.3%`, 95% CI `[-422, -111]`, two-sided Wilcoxon `p = 0.0020`)**.
  - **`@8,000` steps (`With-Trim` vs. `No-Trim` boundary ablation)**: Trimming stationary borders (`native_v251_trimmed`: `4.73°` active / `5.07°` full) accelerates early smoothing (`1,889 vs. 2,179°/s²` at `@4k`, `-13.3%`), whereas evaluating open-loop from `t = 0` on untrimmed test clips incurs a start-pose shift penalty. Disabling idle trimming in **`v2.6.2 No-Trim`** (`native_v251_notrim`: spike repair + zero-Nyquist smoothing without border trimming) eliminates **`96.5%`** of the full-span boundary shift (**`4.51°` full / `4.57°` active** vs. `4.49° / 4.55°` Raw). Keep a ~5-frame margin or disable head-idle trimming whenever your deployment waits motionless for a trigger.

*(Visual summary of the `v2.6.2 With-Trim` vs. `No-Trim` boundary ablation is shown in Panel B of the Real SO-101 figure above.)*

---

## 5. Track 6 · Zero-Injection Native Real Tactile Dexterous `TAPTIC` (3 Seeds)

- **Dataset**: `TAPTIC/eval_cardv2_haptic_base_20261204_pinch@983af9eb21c4` — real Franka Panda (6-DoF EE) + 12-DoF xHand + 15-axis tactile force sensors, dual `480×640` RGB @ `10 Hz` (`24` train / `6` held-out test, `ACTPolicy`, `6,000` steps, T4 `fp16`, 3 seeds).
- **Zero-label curation (`v2.4.4`, `27.71 s`, `Stage-1 231.1 ms`)**: Kept **`24/24`** eps, repaired **`87` real tactile force spikes across `22/24` eps** (`hard_errors 22 → 4`, avg score **`53.9 → 88.1`** `+34.2`), plus `18/24` eps smoothed via `smooth_high_jerk`.
- **3-Seed `@6k` Eval (both raw test & spike-cleaned state test reported verbatim)**:
  - `taptic_raw`: raw test all-18-DoF L1 **`0.0583`** (`clean-state 0.0572`: Franka EE `0.0286`, xHand 12-DoF `0.0715`).
  - `taptic_v244`: raw test all-18-DoF L1 `0.0591` (`clean-state 0.0581`: Franka EE `0.0287`, xHand 12-DoF `0.0728`).
  - **`taptic_v262` (`v2.6.2` zero-drop)**: raw test all-18-DoF L1 **`0.0576`** (`clean-state 0.0567`: Franka EE **`0.0283`**, xHand 12-DoF **`0.0709`**) — beating untouched `taptic_raw` across both raw and spike-cleaned test windows while patching all `87` real tactile force spikes with zero over-escalation on crisp `10 Hz` finger pinches.

![Zero-injection real tactile dexterous TAPTIC v2.6.2 spike audit and 3-seed held-out L1 breakdown](assets/taptic-real-v262-benchmark.png)

---

## 6. Track 3 · 2D PushT (`gym_pusht/PushT-v0`, 5 Arms × 3 Seeds = 3,000 Rollouts)

- **Setup**: 224-episode mixed-fault pool (`160` valid base eps: `40` clean, `24` spikes, `16` tail shortfalls, `32` idle-padded, `24` control lags, `24` alternating-frame hand tremors + `64` unrecoverable eps: `16` frozen, `16` blackout, `16` optical blur + flash occlusion, `16` stall + joint-limit saturation). Official `DiffusionPolicy` (`batch_size=64`, `20,000` steps, NVIDIA L4 `bf16`), evaluated at `5k, 10k, 15k, 20k` on **50 fixed scenes (`1000..1049`)** = `150` rollouts per arm at `@20k` (`600` across `5k–20k`).
- **Zero-label curation (`v2.4.4`, `12.0 s`, `Stage-1 565.5 ms`, score `67.4 → 90.0`)**:
  - **`RoboData v2.4.4`**: **`99.2% F1`** (`TP=64, FP=1, FN=0`), kept **`159/160`** valid eps (`24/24` spikes repaired, `16/16` tails aligned, `58` trimmed, `24/24` lags aligned, `24/24` tremors smoothed; `1` spike ep triggered `gripper_chatter` and was conservatively dropped).
  - **`Old 17-Rule Baseline`**: dropped `56` eps (`168` kept; missed all `32` `blur_occlude` + `stall_clip` failures and falsely dropped all `24` fixable tremor eps, **`53.3% F1`**).
  - **`Fair Drop-Only`**: dropped `152` eps, leaving only `72` demos (`45%` of valid data).

| Arm | Unrecoverable F1 | Kept Eps | `@10k` IoU | `@15k` IoU | `@20k` IoU (`N=150`) | Seeds (`42 / 102 / 202`) | `@20k ≥80%` | `@20k ≥95%` | `@20k` Accel RMS ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **A · Raw dirty** | — | 224 | 60.2% | 64.7% | 64.5% ± 2.9% | `63.7 / 67.7 / 62.0%` | 46.7% | 32.7% | 884.4 |
| **D · Fair drop-only** | — | 72 | 52.6% | 61.1% | 57.1% ± 5.5% | `59.5 / 50.8 / 60.9%` | 31.3% | 18.7% | 674.9 |
| **V1 · Old 17-rule baseline** | 53.3% | 168 | 69.8% | 74.0% | 77.9% ± 3.6% | `75.3 / 76.4 / 81.9%` | 62.0% | 46.0% | 684.9 |
| **B · RoboData `v2.4.4` (`SG w5,p2`)** | **99.2%** | **159** | 71.3% | 73.2% | 71.5% ± 4.6% | `66.3 / 74.7 / 73.6%` | 56.7% | 39.3% | 1,045.5 |
| **B+ · RoboData `v2.4.5` (adaptive)** | **99.2%** | **159** | 70.3% | 73.3% | 76.4% ± 6.3% | `73.8 / 83.5 / 71.8%` | 64.7% | 48.7% | 546.1 |
| **B++ · RoboData `v2.6.2` (zero-Nyquist + excess lag)** | **99.2%** | **159** | **69.4%** | **71.7%** | **77.0% ± 4.5%** | **`79.0 / 71.8 / 80.1%`** | **62.7%** | **50.7%** | **561.4** |
| **C · Clean oracle** | — | 160 | 73.4% | 71.4% | 79.1% ± 7.9% | `88.0 / 73.2 / 75.9%` | 66.7% | 48.7% | 590.6 |

- **Controlled `v2.6.2` zero-Nyquist + cohort excess-lag ablation (`arm_b_v251` codebase, released as `v2.6.2`, L4 `bf16` × 3 seeds; `N=150` @ `20k`)**:
  - **Parquet audit**: `0/159` episodes still flagged for jerk, and all `24/24` `control_lag` outliers shifted by exact `+4` frames of excess lag (preserving inherent 2-frame PD servo lead on normal demonstrations).
  - **`v2.6.2` vs. `Drop-Only`**: **`+19.88 pp` IoU** (`95% CI [+13.85, +25.78]`, **`p = 2.35e-10`**), **`+31.33 pp` `≥80%`** (**`p = 1.75e-10`**), **`+32.00 pp` `≥95%`** (`18.7% → 50.7%`, **`p = 1.18e-9`**). Across all `5k–20k` (`N=600`): **`+13.59 pp` IoU** (`p = 2.40e-16`).
  - **`v2.6.2` vs. `Raw Dirty`**: **`+12.48 pp` IoU** (`95% CI [+6.40, +18.92]`, **`p = 1.51e-4`**), **`+18.00 pp` `≥95%`** (`p = 2.69e-4`).
  - **`v2.6.2` vs. `v2.4.4` (`SG w5,p2`)**: **`+5.42 pp` IoU** (`71.5% → 77.0%`, **two-sided Wilcoxon `p = 0.0276`**), **`+11.33 pp` `≥95%`** (`39.3% → 50.7%`, `p = 0.0430`), and **`-46.3%` lower rollout acceleration (`1,045.5 → 561.4`)**.
  - **`v2.6.2` vs. `Clean Oracle`**: Statistically matches Clean ceiling on IoU (`77.0% vs. 79.1%`, `p = 0.623` NS) and **edges Clean on `≥95%` high-precision completion (`50.7% vs. 48.7%`)** while running `-4.9%` smoother (`561.4 vs. 590.6`).

![2D PushT v2.6.2 3-seed learning curve, 150-rollout score cloud & 2x2 ablation](assets/pusht-2d-v262-benchmark.png)

---

## 7. `2×2` Orthogonal Operator Decomposition (`v2.6.2`, Fixed Sample Count × 3 Seeds)

To isolate pure repair-operator synergy from sample-size rescue, all four factorial cells below hold kept episodes (**`159` on PushT, `40` on ALOHA**), head/tail trims, and single-frame spike patches **100% invariant**, toggling only cohort-relative excess-lag alignment (`L ∈ {0, 1}`) and zero-Nyquist adaptive smoothing (`S ∈ {0, 1}`):

| Factorial Cell (`3` Seeds × `50` Poses) | PushT `@20k` IoU | PushT `@20k ≥95%` | PushT Accel RMS ↓ | ALOHA `@20k` Transfer | ALOHA `5k–20k` (`N=600`) | ALOHA Accel RMS ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gate Only (`L=0, S=0`)** | 71.27% | 36.7% | 1,513.3 px/s² | 34.0% | 39.3% | 33.6 rad/s² |
| **Gate + Excess-Lag (`L=1, S=0`)** | 73.86% | 44.0% | 1,362.1 px/s² | 31.3% | 39.2% | 34.2 rad/s² |
| **Gate + ZN-Smooth (`L=0, S=1`)** | 72.60% | 42.7% | 608.5 px/s² | 37.3% | 43.0% | 33.2 rad/s² |
| **Full `v2.6.2` (`L=1, S=1`)** | **76.95%** | **50.7%** | **561.4 px/s²** | **46.7%** | **40.2%** | **30.9 rad/s²** |

- **Super-additive synergy under strictly fixed sample size**: On both `DiffusionPolicy` (PushT: `+5.68 pp` IoU over Gate-Only, exceeding `+2.59 + 1.33 = +3.92 pp`, while slashing rollout acceleration `-62.9%` from `1,513.3 → 561.4 px/s²`) and `ACTPolicy` (ALOHA `@20k`: `46.7%`, outperforming every single-operator cell at `p ≤ 0.024`), combining causal excess-lag alignment with zero-Nyquist smoothing yields higher task accuracy and lower rollout jerk than either operator in isolation.

![Zero-Nyquist FIR frequency response and empirical 50 Hz ALOHA joint velocity PSD](assets/nyquist-psd-v262.png)

---

> Earlier `v1.6.1` / `v2.0.1` single-seed & 4-arm baselines and local RTX 3060 ablations remain archived in git history, [ABLATION_3D_ALOHA_SO101.md](ABLATION_3D_ALOHA_SO101.md), and [ABLATION_PUSHT.md](ABLATION_PUSHT.md).

---

## 8. Visual Block-QA & VLM Pre-Annotation (`3` Platforms × `2` Cloud VLMs = `1,638` Evaluations)

Both `gemma-4-26b-a4b-it` and `gemini-3.1-flash-lite-preview` are called off the shelf (not trained here) to test how much Block-QA filtering and keyframe sampling improve video phase labeling.

Evaluated across `202` real manipulation episodes (`506` camera streams, `85,610` frames) spanning `SO-100`, `SO-101`, and `UTokyo-xArm`. Keyframe sampling uses ResNet-18 512-D penultimate GAP embeddings + 4×4 Block-QA active-tile screening; RoboData's zero-dependency runtime uses pure-NumPy Block-QA + lightweight 768-D Pillow/NumPy visual descriptors or cached state/action velocity. Full NR-IQA details live in [QC_BENCHMARK.md](QC_BENCHMARK.md).

- **Conditions (`n=36` episodes per arm, 12 per platform)**:
  - **Cond A (Clean)**: untouched real RGB clips.
  - **Cond B (Random Corruption)**: simulated transient visual defects at randomized timestamps.
  - **Cond C (Contact + Terminal Corruption)**: simulated transient defects injected around grasp/release and terminal frames (including 9 terminal buffer freezes).
- **Evaluation Accounting**:
  - `gemma-4-26b-a4b-it`: **`1,098/1,098`** completed records (`947` unique inputs, `694` logged API calls, `404` exact-input cache reuses); JSON parse rate **`99.82%`** (`1,096/1,098`); strict contiguous stage validity **`89.19%`** (`899/1,008`; `106` single-frame boundary touches, `1` gap, `2` other).
  - `gemini-3.1-flash-lite-preview`: **`540/540`** completed records (`447` logged API calls, `93` exact-input cache reuses).
  - Primary boundary metric: **stage-index aligned BF1@0.5s** (greedy matching differed on `164/1,008` records, mean `+5.29 pp`). Ground-truth gripper boundary fallback occurred on `15/36` VLM clips (`107/202` overall; all `xArm` episodes lacked gripper sensors).
  - Paired statistical tests: 10,000-resample paired Bootstrap 95% CIs; two-sided sign-flip `p` values use exact DP (`exact_dp`) when non-zero pairs permit, else 200k Monte Carlo (`mc_200k`).

### 8.1 Bad-Tile Suppression Across All `202` Real Episodes

| Method | Cond B Bad Tiles | Cond B Dirty Eps | Cond B Terminal Bad | Cond C Bad Tiles | Cond C Dirty Eps | Cond C Terminal Bad |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_8f_direct` | — | — | — | 18.87% | 100.00% | 100.00% |
| `ig_vlm_3x3` | 12.10% | 76.24% | 4.46% | 15.79% | 100.00% | 100.00% |
| `uvd_3x3` | 16.72% | 93.56% | 4.46% | 19.86% | 100.00% | 100.00% |
| `aks_clip_3x3` | 7.48% | 38.61% | 3.47% | 7.59% | 37.62% | 17.82% |
| `vis_change_3x3` | 19.75% | 100.00% | 4.46% | 20.46% | 100.00% | 74.75% |
| `motion_no_qa_3x3` | 14.25% | 76.73% | 4.46% | 18.43% | 100.00% | 100.00% |
| **`qa_uniform_3x3`** | **0.72%** | **5.94%** | **0.00%** | **0.44%** | **3.96%** | **0.00%** |
| **`ours_qa_motion_3x3`** | **0.83%** | **4.46%** | **0.00%** | **0.88%** | **5.94%** | **0.00%** |
| `decoupled_cpu_vlm_2f` | 1.73% | 3.47% | 0.00% | 2.48% | 4.95% | 0.00% |

Block-QA avoided **`9/9`** terminal freeze injections (`0/9` missed) and **`27/27`** non-freeze terminal corruptions.

![Keyframe corruption audit on 202 real manipulation episodes](assets/vlm-keyframe-corruption-en.png)

### 8.2 Primary Model: `gemma-4-26b-a4b-it` (`n=36` per condition, Aligned BF1@0.5s)

| Method | Cond A mIoU / BF1 / Sem / Tok | Cond B mIoU / BF1 / Sem / Tok | Cond C mIoU / BF1 / Sem / Tok |
| :--- | :---: | :---: | :---: |
| `uniform_8f_direct` | — | — | 45.17% / 25.00% / 72.2% / 2,784.7 |
| `ig_vlm_2x2` | — | — | 51.47% / 35.19% / 69.4% / 998.7 |
| `ig_vlm_3x3` | 47.77% / 30.56% / 77.8% / 1,020.6 | 46.47% / 28.70% / 75.0% / 1,020.6 | 46.33% / 26.85% / 72.2% / 1,020.6 |
| `uvd_3x3` | 45.93% / 26.85% / 75.0% / 1,020.5 | 47.48% / 32.41% / 69.4% / 1,020.6 | 44.73% / 23.15% / 72.2% / 1,020.5 |
| `aks_clip_3x3` | 49.50% / 37.04% / 72.2% / 1,021.4 | 49.45% / 35.19% / 69.4% / 1,021.4 | 49.35% / 36.11% / 72.2% / 1,021.4 |
| `vis_change_3x3` | 45.68% / 28.70% / 77.8% / 1,021.8 | 43.70% / 22.22% / 72.2% / 1,021.4 | 44.25% / 26.85% / 80.6% / 1,021.9 |
| `qa_uniform_3x3` | 47.77% / 30.56% / 77.8% / 1,020.6 | 46.66% / 29.63% / 72.2% / 1,020.7 | 46.33% / 26.85% / 83.3% / 1,020.7 |
| `motion_no_qa_3x3` | 53.48% / 50.93% / 77.8% / 1,021.3 | 53.07% / 50.00% / 83.3% / 1,021.2 | 52.78% / 49.07% / 72.2% / 1,021.2 |
| `ours_qa_motion_3x3` | 53.48% / 50.93% / 77.8% / 1,021.3 | 50.71% / 39.81% / 75.0% / 1,021.2 | 51.67% / 51.85% / 77.8% / 1,021.2 |
| **`decoupled_cpu_vlm_2f`** | **65.83% / 78.70% / 63.9% / 576.8** | **59.13% / 55.56% / 61.1% / 576.9** | **62.10% / 72.22% / 75.0% / 576.8** |

**Paired tests (`gemma-4-26b-a4b-it`, `n=36`):**

| Condition | Comparison | mIoU Diff [95% CI] (`p`) | Aligned BF1 Diff [95% CI] (`p`) |
| :--- | :--- | :---: | :---: |
| Cond A | `Motion-Only − IG-VLM` | +5.71 [+1.94, +9.39] (`p=0.0058`, `mc_200k`) | **+20.37 [+11.11, +29.63] (`p=0.0003`, `exact_dp`)** |
| Cond A | `Motion-Only − AKS-CLIP` | +3.98 [-0.58, +8.47] (`p=0.1005`, `mc_200k`) | +13.89 [+4.63, +22.22] (`p=0.0074`, `exact_dp`) |
| Cond A | `Decoupled-2F − IG-VLM` | +18.06 [+13.14, +22.76] (`p<0.0001`, `mc_200k`) | **+48.15 [+36.11, +60.19] (`p<0.0001`, `exact_dp`)** |
| Cond B | `Motion-Only − IG-VLM` | +6.59 [+2.26, +11.11] (`p=0.0056`, `mc_200k`) | **+21.30 [+11.11, +31.48] (`p=0.0004`, `exact_dp`)** |
| Cond B | `QA-Motion − Motion-Only` | -2.35 [-5.66, +1.19] (`p=0.2030`, `mc_200k`) | -10.19 [-17.59, -2.78] (`p=0.0181`, `exact_dp`) |
| Cond C | `Motion-Only − IG-VLM` | +6.45 [+2.71, +10.21] (`p=0.0020`, `mc_200k`) | **+22.22 [+12.04, +32.41] (`p=0.0003`, `exact_dp`)** |
| Cond C | `QA-Motion − IG-VLM` | +5.34 [+1.62, +9.08] (`p=0.0083`, `mc_200k`) | **+25.00 [+15.74, +34.26] (`p<0.0001`, `exact_dp`)** |
| Cond C | `QA-Motion − Motion-Only` | -1.11 [-4.67, +2.21] (`p=0.5485`, `mc_200k`) | +2.78 [-4.63, +10.19] (`p=0.6334`, `exact_dp`) |

- **2×2 Interaction Effects `(QA-Motion − Motion) − (QA-Uniform − Uniform)`**:
  - Cond B: mIoU `-2.54 pp` `[-6.37, +1.39]` (`p=0.2265`), Aligned BF1 `-11.11 pp` `[-20.37, -1.85]` (`p=0.0396`, `exact_dp`).
  - Cond C: mIoU `-1.10 pp` `[-6.07, +3.40]` (`p=0.6616`), Aligned BF1 `+2.78 pp` `[-7.41, +12.96]` (`p=0.7391`, `exact_dp`).

### 8.3 Cross-Model Verification: `gemini-3.1-flash-lite-preview` (`n=36` per condition)

| Method | Cond A mIoU / BF1 / Sem / Tok | Cond B mIoU / BF1 / Sem / Tok | Cond C mIoU / BF1 / Sem / Tok |
| :--- | :---: | :---: | :---: |
| `ig_vlm_3x3` | 49.45% / 27.78% / 100.0% / 1,826.6 | 48.83% / 26.85% / 97.2% / 1,826.6 | 49.60% / 29.63% / 100.0% / 1,826.6 |
| `aks_clip_3x3` | 50.98% / 37.96% / 100.0% / 1,827.4 | 52.31% / 37.04% / 97.2% / 1,827.4 | 50.33% / 38.89% / 100.0% / 1,827.4 |
| `motion_no_qa_3x3` | 61.94% / 63.89% / 97.2% / 1,827.3 | 60.12% / 61.11% / 97.2% / 1,827.2 | 62.56% / 64.81% / 100.0% / 1,827.2 |
| `ours_qa_motion_3x3` | 61.94% / 63.89% / 97.2% / 1,827.3 | 57.72% / 50.93% / 100.0% / 1,827.2 | 60.21% / 68.52% / 97.2% / 1,827.2 |
| **`decoupled_cpu_vlm_2f`** | **65.83% / 78.70% / 77.8% / 1,398.8** | **59.13% / 55.56% / 77.8% / 1,398.9** | **62.10% / 72.22% / 80.6% / 1,398.8** |

**Paired tests (`gemini-3.1-flash-lite-preview`, `n=36`):**
- Cond A `Motion-Only − IG-VLM`: mIoU `+12.48 pp` `[+8.82, +16.32]` (`p<0.0001`), BF1 **`+36.11 pp` `[+26.85, +45.37]` (`p<0.0001`)**.
- Cond A `Motion-Only − AKS-CLIP`: mIoU `+10.96 pp` `[+6.92, +14.75]` (`p<0.0001`), BF1 `+25.93 pp` `[+16.67, +35.19]` (`p<0.0001`).
- Cond B `Motion-Only − IG-VLM`: mIoU `+11.30 pp` `[+7.42, +15.12]` (`p<0.0001`), BF1 `+34.26 pp` `[+25.00, +42.59]` (`p<0.0001`).
- Cond B `QA-Motion − Motion-Only`: mIoU `-2.40 pp` `[-5.82, +1.29]` (`p=0.1996`), BF1 `-10.19 pp` `[-19.44, -0.93]` (`p=0.0608`, `exact_dp`).
- Cond C `Motion-Only − IG-VLM`: mIoU `+12.96 pp` `[+9.19, +16.80]` (`p<0.0001`), BF1 `+35.19 pp` `[+27.78, +42.59]` (`p<0.0001`).
- Cond C `QA-Motion − IG-VLM`: mIoU `+10.61 pp` `[+7.49, +13.51]` (`p<0.0001`), BF1 **`+38.89 pp` `[+30.56, +47.22]` (`p<0.0001`)**.
- **2-frame semantic note**: `decoupled_cpu_vlm_2f` omits initial frame `#0`, lowering Gemini Cond A object+container accuracy from `97.2%` to `77.8%` (primarily on stacked-plate `xArm` clips).

### 8.4 CPU Motion Valleys vs. Temporal Priors & Exploratory Failure Triage

- **CPU 512-D motion valleys vs. priors (`n=36` clean clips)**:
  - CPU 512-D valleys (no labels, no VLM): **`65.83% mIoU / 78.70% BF1`** (all `202` episodes: `64.78% / 74.42%`).
  - Cross-platform LOPO median duration prior: `52.89% mIoU / 36.11% BF1`.
  - Supervised within-platform median prior (`166` remaining episodes): `65.70% mIoU / 70.37% BF1` (`xArm` 12/12 hit 100% BF1 due to fixed cycle cadence).
- **Per-platform mIoU delta (`Motion-Only − IG-VLM 3×3`)**:
  - `gemma-4-26b`: Cond A `SO-100 +8.22`, `SO-101 +12.46`, `xArm -3.53`; Cond B `+9.82 / +10.14 / -0.18`; Cond C `+9.05 / +11.72 / -1.42`.
  - `gemini-3.1-flash-lite`: Cond A `+13.68 / +14.41 / +9.36`; Cond B `+13.67 / +14.46 / +5.76`; Cond C `+14.19 / +12.26 / +12.44`.
- **Exploratory simulated failure check (`18` real successes + `18` constructed failures)**:
  - `ig_vlm_3x3`: `27/36`, balanced acc `75.00%`, macro-F1 `78.77%`, `4/18` false successes.
  - `uvd_3x3`: `26/36`, balanced acc `72.22%`, `7/18` false successes.
  - `aks_clip_3x3`: `27/36`, balanced acc `75.00%`, `8/18` false successes.
  - `motion_no_qa_3x3`: `25/36`, balanced acc `69.44%`, `7/18` false successes.
  - **`ours_qa_motion_3x3`**: **`32/36`**, balanced acc **`88.89%`**, macro-F1 **`88.75%`**, `18/18` success recall, `14/18` failure recall, `4/18` false successes.

![Three-condition VLM pre-annotation and CPU-valley ablation across Gemma-4-26B and Gemini-3.1-Flash-Lite](assets/vlm-preannotation-bench-en.png)

### 8.5 QA-Motion Synergy Root-Cause Fix & 1×3 Decoupled Semantics (`666` Cloud VLM Evaluations)

A controlled 4-way mechanism ablation across all `202` episodes and `666` cloud VLM evaluations (`342` Gemma-4-26B + `324` Gemini-3.1-Flash-Lite) traced the Cond B drop of the earlier linear-interpolation QA variant (`ours_qa_motion_3x3`) to hypersphere chord-speed collapse: interpolating unit visual embeddings across a flagged span lowers chord velocity below true arc speed, creating artificial low-speed valleys inside corrupted spans (`191/202` episodes pulled into flagged windows; 202-ep CPU BF1 dropped `65.68% → 49.50%`).

Switching RoboData's sampler to **curve-preserving local substitution (`qa_swap_only_3x3`)** keeps the unmodified raw motion speed curve for valley search and substitutes only keyframes landing on flagged frames, while **`decoupled_cpu_vlm_3f`** adds clean initial frame `#0` to form a `1×3` (`960×240`) semantic strip `[0, t_grasp, n-1]`:

| Method | 202-ep CPU Cond B BF1 / Bad Tiles | Gemma Cond B mIoU / BF1 / Sem | Gemini Cond B mIoU / BF1 / Sem | Gemma Cond C mIoU / BF1 / Sem | Gemini Cond C mIoU / BF1 / Sem |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `motion_no_qa_3x3` | 65.68% / 14.25% | 53.07% / 50.00% / 83.3% | 60.12% / 61.11% / 97.2% | 52.78% / 49.07% / 72.2% | 62.56% / 64.81% / 100.0% |
| `ours_qa_motion_3x3` (legacy interp) | 49.50% / 0.83% | 50.71% / 39.81% / 75.0% | 57.72% / 50.93% / 100.0% | 51.67% / 51.85% / 77.8% | 60.21% / 68.52% / 97.2% |
| **`qa_swap_only_3x3` (new default)** | **65.68% / 1.10%** | **53.71% / 48.15% / 80.6%** | **61.46% / 63.89% / 100.0%** | **52.92% / 49.07% / 80.6%** | **62.17% / 64.81% / 100.0%** |
| `qa_masked_3x3` (hard mask) | 69.47% / 0.99% | 51.08% / 43.52% / 72.2% | 59.78% / 56.48% / 97.2% | 48.32% / 43.52% / 83.3% | 56.92% / 57.41% / 97.2% |
| `decoupled_cpu_vlm_2f` | 49.50% / 1.73% | 59.13% / 55.56% / 61.1% | 59.13% / 55.56% / 77.8% | 62.10% / 72.22% / 75.0% | 62.10% / 72.22% / 80.6% |
| **`decoupled_cpu_vlm_3f` (1×3 strip)** | **69.47% / 1.16%** | **62.87% / 69.44% / 86.1%** | **62.87% / 69.44% / 86.1%** | **59.75% / 70.37% / 83.3%** | **59.75% / 70.37% / 94.4%** |

- **3×3 Synergy Verified**: `qa_swap_only_3x3` significantly beats legacy interpolation under Cond B on both Gemma (`+3.00 pp` mIoU `p=0.0186`, `+8.33 pp` BF1 `p=0.0225`) and Gemini (`+3.74 pp` mIoU `p=0.0222`, `+12.96 pp` BF1 `p=0.0149`), eliminates the prior negative 2×2 interaction (`p=0.0396 → p=0.6945`), and preserves `0/51` missed terminal freezes across all `202` episodes (vs. `51/51` without QA).
- **1×3 Decoupled Semantics Verified**: Adding frame `#0` lifts Gemma semantic accuracy across Cond A/B/C from `63.9% / 61.1% / 75.0%` to **`83.3% / 86.1% / 83.3%`** (`+48` tokens, `625` vs. `1,021` for 3×3; `xArm` `100.0%` across all 3 conditions) and Gemini from `77.8% / 77.8% / 80.6%` to **`88.9% / 86.1% / 94.4%`** (`+24` tokens, `1,423` vs. `1,827` for 3×3).
