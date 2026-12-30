# RoboData

Inspect, repair, and pre-annotate robot datasets locally before spending GPU hours training on broken demos.

[简体中文（默认）](README.md) | **English**

[![CI](https://github.com/MAHONGHAO1/RoboData-Workbench/actions/workflows/tests.yml/badge.svg)](https://github.com/MAHONGHAO1/RoboData-Workbench/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/robodata-workbench.svg)](https://pypi.org/project/robodata-workbench/)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Interactive Showcase](https://img.shields.io/badge/interactive-mahonghao1.github.io%2Frobodata-c43c1c.svg)](https://mahonghao1.github.io/robodata/)

I built RoboData (`v2.7.0`) after seeing ACT, Diffusion Policy, and VLA runs stall on datasets that passed schema checks—only to open the videos and waveforms and find frozen cameras, defocused lenses, sensor spikes, control lag, or long idle tails buried inside.

RoboData opens your local recording folders read-only, surfaces bad episodes first, repairs salvageable runs with reversible rules in a small `recipe.json`, and exports clean LeRobot datasets via hardlinks. Nothing is uploaded to the cloud and your raw files stay untouched. To click through the UI without installing anything, open the [interactive showcase](https://mahonghao1.github.io/robodata/).

![RoboData Studio walkthrough: guided inspection, Pro 3D trajectory spike jump, and 1-click auto-clean](docs/assets/robodata-studio-demo-en.gif)
*Live capture on the bundled real SO-101 dual-cam sample: review 23 checks in the guided overview → switch to the 3-pane Pro Workbench to jump straight to spike frame `#101` on the 3D trajectory and waveform → return and run 1-Click Auto-Clean (`83 → 100`).*

## Quick start

```bash
# Isolated install of the latest PyPI release; leaves ROS 2 / PyTorch envs untouched
uv tool install "robodata-workbench[all]"   # or pipx install "robodata-workbench[all]"
robodata open demo                          # offline 2.16 MB real SO-101 dual-cam sample
robodata open /path/to/data                 # open any local folder read-only
```

<details>
<summary>pip install, desktop shortcut, multi-day merge, and MCP setup</summary>

Compatible with `numpy>=1.26,<3` and `pyarrow>=16,<26`:

```bash
pip install "robodata-workbench[all]"       # CLI + browser workbench + all formats + MCP
pip install robodata-workbench              # CLI quality checks only
pip install "robodata-workbench[web]"       # CLI + browser workbench
pip install "robodata-workbench[formats]"   # pure-Python h5py, mcap, mcap-ros2-support
```

If you prefer double-clicking an icon over typing CLI commands:

```bash
robodata desktop-shortcut                   # or use the .bat / .command launchers in launchers/
robodata open --app                         # open directly in a standalone desktop window
```

Merge multi-day LeRobot sessions into one v3.0 dataset without hitting `FrameTimestampError` (`lerobot#5576` / `#3177`):

```bash
robodata merge ./day1_am ./day2_pm -o ./merged_v3 \
  --camera-remap 1:observation.images.cam_top=observation.images.cam_high \
  --min-frames 16 --val-ratio 0.1
```

Connect Claude Desktop, Cursor, or Antigravity to `robodata mcp` for 12 typed tools covering format probing, QC, episode diagnosis, recipe edits, VLM pre-annotation, 3D trajectories, and export/merge (disk writes require `confirm=true`):

```json
{
  "mcpServers": {
    "robodata": { "command": "robodata", "args": ["mcp"] }
  }
}
```

Upgrade while preserving existing `exports/`:

```bash
pip install --upgrade --force-reinstall --no-cache-dir "robodata-workbench[all]"
```

</details>

---

## Inside the workbench

The UI follows the Obsidian dark and Clean Lab light tokens documented in [DESIGN.md](DESIGN.md). You start in a 4-step guided flow to audit and clean a batch quickly, and drop into the 3-pane Pro Workbench whenever a specific episode needs frame-by-frame inspection.

### 1. Guided inspection and reversible 1-click cleanup

Opening a folder shows the dataset health score, an episode matrix, and 23 live rules. Uniform hardware follower lag (such as the ~3–4 frame servo delay typical on SO-101 leader-follower rigs) is flagged as an info note rather than penalized; real spikes and dead borders are surfaced for 1-click cleanup.

![Guided overview in Obsidian dark theme before cleanup](docs/assets/studio-v262-overview-en.png)

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-v262-overview-cleaned-en.png" alt="Guided overview after 1-click auto-clean in Obsidian dark theme" />
      <p align="center"><sub>After <code>1-Click Auto-Clean</code>: 2 spikes repaired, 8 idle borders trimmed, score jumps <code>83 → 100</code>, and the primary CTA shifts to <code>Next: Relabel & Split</code>.</sub></p>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-v262-overview-light-en.png" alt="Guided overview in Clean Lab light theme" />
      <p align="center"><sub>One-click toggle to the <code>Clean Lab</code> light theme for daylight workstations or screen sharing.</sub></p>
    </td>
  </tr>
</table>

### 2. Three-pane Pro Workbench with synced waveforms and 3D trajectory

Switch to Pro Mode to rank the worst episodes at the top of the left rail, scrub synchronized multi-camera video alongside uPlot joint waveforms, and inspect the Three.js WebGL2 3D trajectory. Clicking an anomaly marker jumps the cameras, timeline playhead, and 3D cursor straight to the spike frame (`#101`).

![RoboData Pro 3-Pane Workbench with Three.js 3D trajectory](docs/assets/studio-v262-pro-3d-en.png)

---

## What it handles

Foxglove and Rerun are great for log playback, and the LeRobot CLI handles training and basic schema validation. RoboData sits in between—handling pre-training triage, repair, and merging:

- **Opens 6 formats in pure Python**
  Reads LeRobot v2/v3, HuggingFace repos, HDF5, RLDS, ROS 2 `.mcap` (including 2-level nested `batch/ep/recording/*.mcap` directories), and ROS 1 `.bag` without installing TensorFlow or ROS 1 into your PyTorch/CUDA environment. Unindexed crashed `.bag` files recover sequentially, and a 5,000-episode dual-cam 14-DoF dataset loads in under two seconds (`1.94 s`).

- **Repairs salvageable runs instead of dropping whole episodes**
  Real teleop demos are too expensive to discard over a single sensor spike or a 2-frame camera tail shortfall. All edits live in `recipe.json` while source folders stay read-only. Repair operators respect channel geometry: quaternions use hemisphere-aligned SLERP, Euler angles unwrap along the shortest arc, and binary grippers stay discrete. Smoothing starts with SG(5,2) and escalates to a zero-Nyquist binomial filter only if tremor remains.

- **Physics checks plus pure-NumPy 4×4 Block-QA vision screening**
  23 built-in rules check timestamps, blackouts/freezes, state–action lag, tracking stalls, joint-limit clipping, SPARC/LDJ smoothness, multi-modal action conflicts, and 8×8 workspace coverage, alongside declarative JSON custom rules. Visual screening uses pure-NumPy 4×4 active-tile Block-QA (no OpenCV) to separate tabletop texture differences from real blur, occlusion, exposure drift, and freezes. Local k-NN triage ranks likely failed grasps first for human review.

- **Hardlinked export and crash-free multi-day merges**
  Hardlinked LeRobot v3.0 export finishes in a fraction of a second. `robodata merge` defaults to `safe_sharded` hardlinked shards, remaps camera names, recomputes `meta/stats.json`, and preserves calibration and sync-audit sidecars.

---

## Benchmarks

No ground-truth fault labels are given during curation or keyframe sampling.

### 1. Policy training: repair vs. drop-only

All policy runs use unmodified HuggingFace `ACTPolicy` or `DiffusionPolicy` across 3 seeds (no VLA benchmarks yet). ALOHA, PushT, and the first SO-101 run inject common field faults—blackouts, spikes, lag, tremor—onto public datasets; the last two real-robot runs use unmodified data as-is.

On held-out 3D bimanual ALOHA pose `#1034`:

![3D Bimanual ALOHA 2x2 closed-loop rollout comparison](docs/assets/aloha-3d-2x2-v244.gif)
*Official `ACTPolicy` @ 20k steps (pose `#1034`): top row raw dirty and the old 17-rule baseline both fail cube transfer; bottom row RoboData auto-clean and the clean oracle both complete the bimanual handover.*

- **3D Bimanual ALOHA · `ACTPolicy`**: 100.0% F1 on unrecoverable faults (vs. 50.0% for the old 17 rules), lifting 50 Hz dual-arm lag recall from 4/8 to 8/8. Full transfer at 20k steps reaches **46.7%**, +14.0 pp over drop-only and +15.3 pp over raw dirty, while cutting rollout acceleration to 30.9 rad/s² (clean ceiling: 29.4).
- **2D PushT · `DiffusionPolicy`**: 99.2% F1 fault detection, keeping 159 of 160 valid demos. `@20k` IoU hits **77.0%**, +19.9 pp over drop-only and +12.5 pp over raw dirty; high-precision pushes (≥95%) rise from 18.7% (drop-only) to 50.7% (clean ceiling: 48.7%), with rollout acceleration down 46.3%.

| 3D ALOHA data prep | Bad F1 | Kept | `@20k` Transfer | Accel ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Raw dirty | — | 62 | 31.3% | 34.2 |
| Drop-only baseline | 50.0% | 14 | 32.7% | 35.8 |
| Old 17 rules | 50.0% | 44 | 40.0% | 41.1 |
| RoboData v2.4.4 | 100.0% | 40 | 40.7% | 31.7 |
| **RoboData v2.6.2** | **100.0%** | **40** | **46.7%** | **30.9** |
| Clean oracle ceiling | — | 40 | 52.0% | 29.4 |

![3D Bimanual ALOHA 3-seed transfer curve, operator synergy & smoothness Pareto](docs/assets/aloha-3d-v262-benchmark.png)

![2D PushT 3-seed learning curve, rollout cloud & 2x2 ablation](docs/assets/pusht-2d-v262-benchmark.png)

Real-robot summary (4-format T4 NVENC physical export runs at 92.4–111.9 img/s with 0.000 s PTS drift):

| Real dataset | Curation result | Downstream comparison |
| :--- | :--- | :--- |
| SO-101 · Injected mixed faults | 5.48 s scan, 100.0% F1, cohort excess-lag aligned | Active-span L1 `5.21° → 4.68°` (clean ceiling: `4.65°`) |
| SO-101 · Zero-injection native | Kept all 40 episodes, `No-Trim` boundary mode | Full-span L1 `4.51°` (raw: `4.49°`) |
| TAPTIC · Zero-injection tactile | Patched 87 real force spikes across 24 episodes | 18-DoF test L1 `0.0576` (beats raw `0.0583`) |

<details>
<summary>Real SO-101 / TAPTIC figures, 5 Colab notebooks, and 12-second local check</summary>

![Real 6-DoF SO-101 excess-lag calibration and trim-boundary ablation](docs/assets/so101-real-v262-benchmark.png)

![Zero-injection real tactile TAPTIC audit and 3-seed held-out L1](docs/assets/taptic-real-v262-benchmark.png)

Reproduce 6 core detectors locally in ~12 s (no GPU required):

```bash
uv run --locked python scripts/bench_v220_qc_accuracy.py
```

Reproducible Colab notebooks:
- [ALOHA `ACTPolicy` & 4-format export](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_01_aloha_and_export_bench.ipynb)
- [PushT `DiffusionPolicy`](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_02_pusht_diffusion.ipynb)
- [SO-101 injected faults `ACTPolicy`](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_03_so101_real_vla.ipynb)
- [SO-101 zero-injection native `ACTPolicy`](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_04_so101_native_real.ipynb)
- [TAPTIC tactile dexterous `ACTPolicy`](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_05_taptic_native_real.ipynb)

</details>

### 2. Visual QC & VLM pre-annotation sampling

Benchmarked on real SO-100, SO-101, and UTokyo-xArm videos: 945 stride-1 sequences for pure-NumPy Block-QA, plus off-the-shelf cloud VLM runs for automatic phase labeling. No VLM is trained here—we only measure whether filtering and keyframe sampling improve label accuracy and token cost:

- **Block-QA visual screening**: 97.90% sequence ROC-AUC, 99.19% frame ROC-AUC, and 782.8 FPS single-core CPU scoring with zero OpenCV dependency. Across 354 unmodified static-camera streams it raised only 2 alarms, avoiding the background-texture false positives typical of global sharpness scores.
- **Bad-tile avoidance & phase pre-annotation**: Across 202 episodes, `qa_swap_only_3x3` (keeping the raw motion-speed curve and locally swapping only flagged keyframes) cuts bad-tile rates under random corruption from 14.25% to 1.10% while avoiding all terminal freezes. Under identical 3×3 token budgets on clean clips, aligned BF1@0.5s beats uniform grids by +20.37 pp on Gemma-4-26B and +36.11 pp on Gemini-3.1-Flash-Lite. Delegating timing to CPU motion valleys and sending a `1×3` strip (`[0, t_grasp, n-1]`) cuts prompt tokens to ~625–1,423 while reaching 86.1% semantic accuracy under random corruption on both models.

| Sampling method · Clean `n=36` | Gemma-4-26B mIoU / Aligned BF1 | Gemini-3.1-Flash-Lite mIoU / Aligned BF1 |
| :--- | :---: | :---: |
| Uniform 3×3 `ig_vlm_3x3` | 47.77% / 30.56% | 49.45% / 27.78% |
| CLIP-AKS 3×3 `aks_clip_3x3` | 49.50% / 37.04% | 50.98% / 37.96% |
| Motion-inflection 3×3 `qa_swap_only_3x3` | 53.48% / 50.93% | 61.94% / 63.89% |
| **Decoupled CPU valleys + VLM** | **65.83% / 78.70%** | **65.83% / 78.70%** |

*Note: In the bottom row, phase boundaries come strictly from CPU motion valleys—so mIoU and BF1 are identical across both columns, while the VLM fills in semantic labels.*

![Block-QA ROC curve, L1-L5 severity recall, and desktop texture shift](docs/assets/block-qa-nriqa-roc-en.png)

![Three-condition VLM pre-annotation and CPU-valley ablation](docs/assets/vlm-preannotation-bench-en.png)

<details>
<summary>202-episode bad-tile audit chart & full statistical appendices</summary>

![Keyframe corruption audit on 202 real manipulation episodes](docs/assets/vlm-keyframe-corruption-en.png)

Full paired tests, `p` values, 95% confidence intervals, FPR@95 / Macro-F1 breakdowns, and the `qa_swap_only_3x3` / `1×3` study live in [docs/BENCHMARKS_CLOUD.md](docs/BENCHMARKS_CLOUD.md) and [docs/QC_BENCHMARK.md](docs/QC_BENCHMARK.md).

</details>

---

## CLI, CI gate & key source files

Besides the web workbench, `robodata check` exports standalone HTML / Markdown / JSON reports or `junit` / `sarif` artifacts for automated CI pipelines.

<details>
<summary>GitHub Action snippet & source map</summary>

```yaml
- uses: MAHONGHAO1/RoboData-Workbench@main
  with:
    data-root: datasets/my-lerobot-run
    source: so100
    format: sarif
    fail-on-incomplete: "true"
```

Exit codes: `0` pass · `2` load failed · `3` issues found · `4` incomplete check · `1` error.

| Module | What it handles | Source |
| :--- | :--- | :--- |
| Channel semantics & spike repair | Quaternion SLERP, shortest-arc Euler, binary gripper protection | [channel_semantics.py](robodata/studio/channel_semantics.py) · [spike_repair.py](robodata/studio/spike_repair.py) |
| Control lag & stall QC | Position vs. delta spaces, cohort servo-lag calibration | [physics_qc.py](robodata/studio/physics_qc.py) |
| 4×4 Block-QA visual QC | Pure-NumPy active-tile blur, occlusion, exposure & freeze checks | [block_qa.py](robodata/studio/block_qa.py) · [visual_qc.py](robodata/studio/visual_qc.py) |
| Keyframe sampling & VLM assistant | 3×3 / 1×3 grids, local clean-frame swap, valley segmentation | [keyframe_sampler.py](robodata/studio/keyframe_sampler.py) · [vlm_engine.py](robodata/studio/vlm_engine.py) |
| Peer outcome triage | Local k-NN ranking for likely failed grasps | [outcome_triage.py](robodata/studio/outcome_triage.py) |
| Safe sharded merge | Hardlinked shards with fresh `meta/stats.json` | [merge.py](robodata/studio/merge.py) |

</details>

---

## Scope & community

- **Setup**: Runs locally on single machines or collection workstations with zero required cloud backend; teams share small `recipe.json` files and HTML reports. Pairs with [RoboCollect Station](https://github.com/MAHONGHAO1/RoboCollect-Station) for edge capture. Supports Python 3.10–3.12 with CI on Windows, macOS, and Ubuntu.
- **Current boundary**: Motion-valley keyframe sampling works best on pick-and-place style clips with clear deceleration valleys; for continuous constant-speed tasks, pair it with manual splits or the full 3×3 view.
- **Requests & issues**: Dataset audit requests or new format support go to [Discussions #24](https://github.com/MAHONGHAO1/RoboData-Workbench/discussions/24) or [Issues](https://github.com/MAHONGHAO1/RoboData-Workbench/issues).
- **Docs**: [Interactive Showcase](https://mahonghao1.github.io/robodata/) · [简体中文 README](README.md) · [Design System](DESIGN.md) · [Rules](docs/RULES.md) · [Cloud & Visual Benchmarks](docs/BENCHMARKS_CLOUD.md) · [QC Accuracy Audit](docs/QC_BENCHMARK.md) · [9 Public HF Audit](docs/PUBLIC_STUDIO_AUDIT.md) · [Roadmap](docs/ROADMAP.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE)
