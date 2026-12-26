# RoboData v2.6.2 Embodied QC Accuracy, Block-QA Visual Screening & 5,000-Episode Scale Benchmark

Reproduce locally in ~12 seconds (zero GPU, no ROS or TensorFlow required):

```bash
uv run --locked --extra all python scripts/bench_v220_qc_accuracy.py
```

---

## 1. Controlled Fault-Injection Accuracy (Precision / Recall / F1)

Every detector is evaluated against both positive fault injections and realistic negative controls (normal 0–1 frame servo lag, delta/velocity action spaces, textured real-like frames, non-conflicting multi-demo trajectories):

| QC Detector | Positive / Negative Split | TP | FP | FN | Precision | Recall | F1 | Remedy Verification |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`state_action_lag`** (Control Lag) | 20 lagged (3–5f) vs. 10 normal (0–1f) + 10 delta-action | 20 | **0** | 0 | **100.0%** | **100.0%** | **100.0%** | `20/20` aligned back to 0 lag via `lag_shifts` |
| **`action_tracking_stall`** (Tracking Stall) | 15 stalled-under-command vs. 15 normal | 15 | **0** | 0 | **100.0%** | **100.0%** | **100.0%** | Pinpoints exact stall frame range |
| **`joint_limit_saturation`** (Zero-Config Clip) | 15 flat-top clipped vs. 15 normal | 15 | **0** | 0 | **100.0%** | **100.0%** | **100.0%** | Also supports `so101`/`aloha_vx300s`/`piper`/`franka_panda`/JSON |
| **`visual_blur`** (Motion Blur / Defocus) | 12 defocused vs. 12 sharp textured | 12 | **0** | 0 | **100.0%** | **100.0%** | **100.0%** | Pure-NumPy 320×180 Laplacian variance |
| **`visual_exposure`** (Over/Under-Exposure) | 12 overexposed vs. 12 normal | 12 | **0** | 0 | **100.0%** | **100.0%** | **100.0%** | Distinguishes glare/crushed darks vs blackout |
| **`visual_occlusion_or_flash`** (Shock/Block) | 12 occluded-frame vs. 12 normal | 12 | **0** | 0 | **100.0%** | **100.0%** | **100.0%** | Exact occluded frame jump marker |

### Smoothness & Dataset-Level Toxicity Verification
- **Geometry-Safe Savitzky-Golay Smooth (`smooth_configs`)**: On 10 high-frequency jitter trajectories, duration-invariant **SPARC** improved from **`-3.151` → `-2.439`** (`+0.713` average gain), while unit quaternions kept `||q|| = 1.0 ± 1e-4` and binary gripper channels stayed bit-for-bit unchanged.
- **State–Action Multi-Modal Conflict (`action_conflicts`)**: Positive opposing-direction pair flagged (`true`); parallel non-conflicting pair cleanly passed (`false`).

---

## 2. Real Robot Dataset Audit (False-Positive Control)

Audited across 8 real robot datasets (bundled real SO-101 + 7 real OSS field captures spanning native dual-arm ROS 2 `.mcap` and LeRobot v3.0):

| Dataset | Format | Episodes | Avg Score | Diversity | Conflicts | Workspace Cov. | Surfaced Findings | Wall Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `1_az1_raw_mcap` (Dual-arm Galaxea) | ROS 2 MCAP | 3 | **100.0** | 94 | 0 | 29.7% | None (0 FP) | 2.42 s |
| `quiccollect_..._000010` | LeRobot v3.0 | 1 | **94.0** | 96 | 0 | 12.5% | None (0 FP) | 0.98 s |
| `quiccollect_..._000012` | LeRobot v3.0 | 1 | **94.0** | 100 | 0 | 10.9% | None (0 FP) | 0.89 s |
| `quiccollect_..._000038` | LeRobot v3.0 | 1 | **94.0** | 75 | 0 | 12.5% | None (0 FP) | 0.94 s |
| `20261006_095640_box_grasp` | LeRobot v3.0 | 2 | 65.0 | 46 | 0 | — | None (0 FP) | 0.31 s |
| `20261010_095927_stack_box` | LeRobot v3.0 | 1 | 46.0 | 94 | 0 | 9.4% | `visual_blur: 1`, `state_action_lag: 1` | 0.20 s |
| `20261024_140902_L_mixture_R_mixture` | LeRobot v3.0 | 2 | 43.5 | 46 | 0 | 3.1% | `visual_blur: 2`, `action_tracking_stall: 1` | 0.25 s |
| `bundled_so101_demo` (`svla_so101_pickplace`) | LeRobot v3.0 | 8 | **89.0+** → **100.0** (after 1-click clean) | 100 | 0 | 28.1% | Cohort `~3f` hardware servo lag auto-calibrated as `info` (`0` false penalty) | 2.71 s |

> **Engineering note on `bundled_so101_demo` (`v2.3+` cohort servo-lag calibration)**: Real Feetech/Dynamixel leader-follower SO-101 teleoperation exhibits a consistent `~3` frame (`~100 ms` at `30 Hz`) mechanical follower servo delay across the entire batch. Prior to cohort calibration (`v2.2.0`), per-episode warnings scored the raw demo at `67.6`; starting in `v2.3+` (`v2.4.1`), `calibrate_cohort_servo_lag` recognizes uniform `2–4` frame batch-wide delay as an inherent hardware characteristic (`severity="info"`, zero false score penalty, lifting the raw demo baseline to **`89+` → `100.0`** after 1-click spike/trim cleaning) while preserving 1-click non-destructive `lag_shifts` alignment before training.

---

## 3. 5,000-Episode Multi-Camera Scale Benchmark (`v2.4.1`)

Reproduce locally on a synthetic 5,000-episode, 200,000-frame, 2-camera, 14-DoF LeRobot v3.0 dataset (10 Parquet shards + 20 H.264 MP4 shards):

```bash
uv run --locked --extra all python scripts/bench_5000ep_scale.py
```

| Scale Dimension | Pre-`v2.4.1` Baseline | `v2.4.1` Measured Result | Hard Gate |
| :--- | ---: | ---: | :--- |
| **Stage-1 Open Latency (Warm / Cold)** | 50,260.8 ms (50.3 s) | **1,944.1 ms** warm / **2,536.3 ms** cold (**25.8×** faster) | `< 3,000 ms` |
| **Zero-Copy Session Array Footprint** | 22.89 MB | **22.89 MB** (`float32` views, < 600 MB RSS delta) | `< 600 MB` |
| **Dataset-Wide 4D Insights + Toxicity (`5,000` eps)** | 15,587.9 ms (+ 44.8 GB 3D tensor spike) | **2,000.2 ms** (**7.8×** faster, sparse 2D anchor pairs `< 12 MB`) | `< 4,000 ms` |
| **Stage-2 SSE Broadcast Storms (`5,000` eps)** | 5,000 per-episode events | **40** adaptive batched `episode_update` flushes (`5,000/5,000` delivered) | `<= 50` events |
| **Overview Health Matrix Mounted DOM Nodes** | 5,000 `<button>` nodes | **<= 168** virtualized `<button>` nodes (`@tanstack/react-virtual`) | `<= 300` nodes |

---

## 4. Block-QA 4×4 Active-Tile Dense NR-IQA Benchmark (`945` Stride-1 Sequences)

Evaluated across `45` real independent episodes (`SO-100`, `SO-101`, `UTokyo-xArm`) and `900` simulated degraded sequences (`4` defect classes × `5` severity levels L1–L5 = `225,582` frames evaluated at `stride=1`). Pure-NumPy Block-QA inside `robodata/studio/visual_qc.py` matches these exact 3×3 Sobel/Laplacian kernels (`<= 2.5e-4` float32 max diff vs. OpenCV) with zero OpenCV dependency.

| Method | Seq ROC-AUC ↑ | Frame ROC-AUC ↑ | FPR@95 ↓ | TPR@5% FPR ↑ | Mean Frame IoU ↑ | CPU FPS ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Var-Laplacian (Global)` | 86.23% | 90.03% | 73.33% | 70.44% | 67.28% | 11,489.3 |
| `Var-Laplacian (Episode-Norm)` | 88.64% | 90.57% | 75.56% | 78.11% | 75.40% | 10,962.6 |
| `Tenengrad (Global)` | 78.33% | 84.91% | 77.78% | 57.44% | 54.27% | 10,024.5 |
| `Tenengrad (Episode-Norm)` | 84.46% | 89.79% | 88.89% | 71.00% | 66.62% | 10,597.1 |
| `Brenner Focus (Global)` | 80.03% | 86.41% | 77.78% | 60.44% | 57.28% | 7,253.2 |
| `FFT High-Freq Ratio` | 77.10% | 77.48% | 86.67% | 48.78% | 39.13% | 1,471.8 |
| `OpenCV BRISQUE` | 58.85% | 60.91% | 88.89% | 8.67% | 5.23% | 193.6 |
| `BasicSR NIQE` | 73.12% | 82.63% | 77.78% | 37.89% | 31.10% | 50.4 |
| **`Block-QA (4×4 Active-Tile)`** | **97.90%** | **99.19%** | **8.89%** | **94.11%** | **88.05%** | **782.8** |

- **Detection & Blind 4-Class Attribution**: Default rule detected **`803/900` (`89.22%`)** degraded sequences; single-label blind attribution accuracy **`82.89%`** (`746/900`), Macro-F1 **`87.59%`** (`motion_blur 87.90%`, `near_lens_occlusion 87.78%`, `exposure_drift 86.55%`, `blackout_freeze 88.11%`).
- **Blackout vs. Freeze Sub-Breakdown**: Blackout **`112/112` (`100.0%`)**; buffer freeze **`103/113` (`91.15%`)** (`100%` across L2–L5).
- **Unmodified Static-Camera Streams (`354` streams / `58,489` frames)**: **`2/354`** unverified alarms (`SO-100: 0/50`, `SO-101: 0/100`, `xArm: 2/204`).
- **Benchmarking Scope**: `782.8 FPS` measures the reference `Block-QA` scoring function on preprocessed `320×180` grayscale arrays (excluding video decoding and VLM inference).

![Block-QA stride=1 ROC curve, L1-L5 severity recall, and desktop background drift across 354 static streams](assets/block-qa-nriqa-roc-en.png)
