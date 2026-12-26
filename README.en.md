# RoboData

**Catch and repair bad robot demos locally before burning a night of GPU time.**

[简体中文（默认）](README.md) | **English**

[![CI](https://github.com/MAHONGHAO1/RoboData-Workbench/actions/workflows/tests.yml/badge.svg)](https://github.com/MAHONGHAO1/RoboData-Workbench/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/robodata-workbench.svg)](https://pypi.org/project/robodata-workbench/)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Interactive Showcase](https://img.shields.io/badge/interactive-mahonghao1.github.io%2Frobodata-c43c1c.svg)](https://mahonghao1.github.io/robodata/)

I built RoboData (`v2.6.2`) as a local, open-source workbench for embodied AI dataset curation, signal repair, and VLM pre-annotation. It floats frozen cameras, blurry frames, sensor spikes, control lag, and dead borders to the top, repairs salvageable runs with physical math, and exports clean datasets through zero-copy hardlinks.

Source folders open read-only; edits live in a tiny `recipe.json`. It now ships with pure-NumPy **4×4 Block-QA visual quality screening** and **quality-aware 3×3 VLM keyframe sampling** with zero extra third-party dependencies. Try the browser sandbox on the [interactive showcase](https://mahonghao1.github.io/robodata/).

![RoboData Studio dark workstation and Three.js 3D trajectory workflow](docs/assets/robodata-studio-demo.gif)
*12-second capture: 4-step wizard opens bundled real SO-101 dual-cam data → 23 checks rank bad runs first → switch to 3-pane Pro Workbench → click the anomaly sphere inside the Three.js 3D trajectory to jump to the spike frame → sync playback and adopt auto-trim.*

![3D Bimanual ALOHA 2x2 closed-loop rollout comparison](docs/assets/aloha-3d-2x2-v244.gif)
*Held-out pose `#1034`, official `ACTPolicy` @ 20k steps: top row raw dirty and the old 17-rule baseline both fail handover; bottom row RoboData auto-clean and the clean oracle both complete bimanual cube transfer.*

```bash
# Isolated install so existing ROS 2 / PyTorch environments stay untouched
uv tool install "robodata-workbench[all]"   # or pipx install "robodata-workbench[all]"
robodata open demo                          # offline 2.16 MB real SO-101 dual-cam sample
robodata open /path/to/data                 # open any local folder read-only
robodata mcp                                # optional stdio MCP server for AI agents
robodata desktop-shortcut                   # optional standalone desktop app shortcut
```

<details>
<summary>MCP config, pip install, safe multi-day merge, and launchers</summary>

Connect Claude Desktop, Cursor, or Antigravity to `robodata mcp` for 12 typed domain tools covering 6-format detection, 23+1 QC insights, episode diagnosis, recipe edits, custom rules, 3×3 VLM pre-annotation & search, 3D trajectories, and confirmed export/merge:

```json
{
  "mcpServers": {
    "robodata": { "command": "robodata", "args": ["mcp"] }
  }
}
```

Compatible with `numpy>=1.26,<3` and `pyarrow>=16,<26`:

```bash
pip install "robodata-workbench[all]"
```

Merge multi-day LeRobot datasets without hitting `lerobot#5576` / `#3177` timestamp crashes:

```bash
robodata merge ./day1_am ./day2_pm -o ./merged_v3 \
  --camera-remap 1:observation.images.cam_top=observation.images.cam_high \
  --min-frames 16 --val-ratio 0.1
```

- `pip install robodata-workbench` — CLI quality gate
- `pip install "robodata-workbench[web]"` — CLI + browser workbench
- `pip install "robodata-workbench[formats]"` — pure-Python `h5py`, `mcap`, `mcap-ros2-support`
- `launchers/` provides Windows `.bat` and macOS `.command` launchers; terminals can also run `robodata open --app`
- `pip install --upgrade --force-reinstall --no-cache-dir "robodata-workbench[all]"` — upgrade while keeping `exports/`

</details>

---

## 1. Why ad-hoc scripts and basic viewers fall short

Teams training ACT, Diffusion Policy, or VLA models keep hitting four bottlenecks:

1. **Inspecting logs shouldn't break training envs:** Installing TensorFlow or ROS 1 just to open RLDS or `.bag` folders collides with pinned PyTorch / CUDA stacks.
2. **Whole-episode dropping wastes expensive teleop:** Dropping an episode over a 1-frame spike or 2-frame camera shortfall discards 98% valid data.
3. **Schema-valid files still poison policies:** Control lag, actuator stalls, optical blur, occlusion, failed grasps, and multi-modal action conflicts hide inside valid Parquet and MP4 files.
4. **Multi-day merges crash on time-base seams:** Naive concatenation triggers `FrameTimestampError` whenever two sessions differ slightly in MP4 timing.

| Dimension | Foxglove / Rerun | Ad-hoc Scripts | LeRobot CLI | Cloud Platforms | **RoboData · MIT** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Data location** | Local | Local | Local | Cloud upload | **Local, read-only** |
| **Formats** | Logs / MCAP | One-off per rig | LeRobot only | Vendor-locked | **LeRobot v2/v3, HF, HDF5, RLDS, MCAP, ROS 1 bag** |
| **Embodied QC** | Playback only | Fragile thresholds | Schema checks | Basic player | **23 physics + Block-QA visual checks, conflicts, coverage** |
| **Bad frames** | View-only | Drops whole ep | Drops whole ep | Manual redo | **SLERP fix + lag align + zero-Nyquist smooth + k-NN triage** |
| **Merge & export** | N/A | Error-prone | Hits `#5576` | Platform export | **Hardlinked shards + multi-core export + CI gate** |

---

## 2. Core capabilities

![RoboData Read-Only Embodied Data Curation & Repair Pipeline](docs/assets/robodata-v262-architecture.png)

1. **Pure-Python 6-format reader, `1.94 s` 5,000-episode open**
   Reads RLDS without TensorFlow and ROS 1 `.bag` without ROS 1, including crashed unindexed bags. Multi-topic dual-arm `.mcap` aligns to the primary camera clock. Nested root scanning runs in `4.1 ms`; 9 public HuggingFace sets open under `0.5 s`; `5,000` dual-cam 14-DoF episodes load in `1.94 s` with `22.9 MB` zero-copy arrays.
2. **23 physics checks & pure-NumPy 4×4 Block-QA**
   Covers timestamps, blackouts, freezes, state–action control lag, actuator stalls, joint-limit clipping, SPARC/LDJ smoothness, multi-modal conflicts, and 8×8 workspace coverage. Active-tile Block-QA separates desktop texture drift from local defocus occlusion, motion blur, exposure drift, and buffer freeze. Custom rules export as plain JSON, and k-NN peer triage ranks likely failed grasps first for human review.
3. **Quality-aware 3×3 VLM pre-annotation & reversible repair**
   The built-in VLM assistant samples 9 motion-inflection frames into a 3×3 grid, swapping flagged tiles for clean nearby frames. Offline mode falls back to motion-valley segmentation and bilingual search; OpenAI-compatible endpoints work with local Ollama or cloud VLMs. Edits live in `recipe.json` using hemisphere-aligned SLERP, shortest-arc Euler unwrapping, binary gripper protection, waveform overlays, and Three.js 3D trajectory jumping.
4. **Zero-copy export & crash-free merges**
   Hardlinked LeRobot v3.0 export completes in `~0.2 s`. Multi-core export runs `3.12×` faster for ALOHA HDF5 and `2.22×` faster for LeRobot v2.1 on 16 cores. `robodata merge` defaults to `safe_sharded` hardlinked shards with camera remapping and fresh `meta/stats.json`.
5. **HTML reports & GitHub Action CI gate**
   Generate standalone HTML / Markdown / JSON acceptance reports or drop the built-in Action with `junit` / `sarif` output directly into CI.

---

## 3. Measured benchmarks

### 1. Closed-loop policy outcomes: rescue vs. drop-only

Evaluated with unmodified HuggingFace `DiffusionPolicy` and `ACTPolicy` across 3 seeds, with zero ground-truth fault labels during curation:

- **2D PushT · `DiffusionPolicy`:** **`99.2% F1`** fault detection, keeping `159/160` valid demos. `@20k` IoU hits **`77.0%`**—**`+19.9 pp`** above drop-only and **`+12.5 pp`** above raw dirty. High-precision pushes reach **`50.7%`**, up from `18.7%` for drop-only and slightly ahead of the `48.7%` clean ceiling, with rollout acceleration cut **`46.3%`**.
- **3D Bimanual ALOHA · `ACTPolicy`:** **`100.0% F1`** on unrecoverable faults vs. `50.0%` for the old 17 rules. 50 Hz bimanual lag recall climbs from `4/8` to **`8/8`**, lifting `@20k` transfer to **`46.7%`**—**`+14.0 pp`** above drop-only and **`+15.3 pp`** above raw dirty—while lowering acceleration to **`30.9 rad/s²`**, close to the `29.4` clean ceiling.

| 3D ALOHA data prep | Bad F1 | Kept | `@20k` Transfer | Accel ↓ |
| :--- | ---: | ---: | ---: | ---: |
| Raw dirty | — | 62 | 31.3% | 34.2 |
| Drop-only baseline | 50.0% | 14 | 32.7% | 35.8 |
| Old 17 rules | 50.0% | 44 | 40.0% | 41.1 |
| RoboData v2.4.4 | **100.0%** | **40** | 40.7% | 31.7 |
| **RoboData v2.6.2** | **100.0%** | **40** | **46.7%** | **30.9** |
| Clean oracle ceiling | — | 40 | 52.0% | 29.4 |

![2D PushT 3-seed learning curve, rollout cloud & 2x2 ablation](docs/assets/pusht-2d-v262-benchmark.png)

![3D Bimanual ALOHA 3-seed transfer curve, operator synergy & smoothness Pareto](docs/assets/aloha-3d-v262-benchmark.png)

### 2. Real robots, haptics & export throughput

- **Fault-injected real SO-101:** **`100.0% F1`** in `5.48 s`. Cohort excess-lag calibration cuts active-span L1 from `5.21°` to **`4.68°`**, matching the `4.65°` clean ceiling.
- **Zero-injection native SO-101:** Audited and kept all `40` real demos in `4.84 s`, raising score `89.8 → 100.0`. `No-Trim` eliminates `96%` of the open-loop start-pose shift at **`4.51°`** full-span L1 vs. `4.49°` raw.
- **Zero-injection real tactile `TAPTIC`:** Patched `87` tactile force spikes across `22/24` demos in `27.7 s`, lifting score `53.9 → 88.1` and lowering held-out 18-DoF L1 to **`0.0576`** vs. `0.0583` raw.
- **4-format export · T4 NVENC:** HDF5 **`98.8 img/s`**, RLDS **`104.0 img/s`**, MCAP **`92.4 img/s`**, ROS 1 `.bag` **`111.9 img/s`**, all with `0.000 s` PTS drift.

![Real 6-DoF SO-101 excess-lag calibration and trim-boundary ablation](docs/assets/so101-real-v262-benchmark.png)

![Zero-injection real tactile TAPTIC audit and 3-seed held-out L1](docs/assets/taptic-real-v262-benchmark.png)

### 3. Visual Block-QA & 3×3 VLM pre-annotation

Benchmarked across SO-100, SO-101, and UTokyo-xArm with **`945` stride-1 NR-IQA sequences** and **`1,638` cloud VLM evaluations**:

- **Block-QA screening:** **`97.90%`** sequence ROC-AUC, **`99.19%`** frame ROC-AUC, **`8.89%`** FPR@95, **`88.05%`** frame IoU, **`782.8 FPS`** single-core scoring, **`82.89%`** blind 4-class accuracy / **`87.59%`** Macro-F1, and only `2/354` alarms on unmodified static-camera streams.
- **Bad-tile suppression across 202 episodes:** Random corruption drops **`14.25% → 0.83%`**; contact + terminal corruption drops **`18.43% → 0.88%`** with `9/9` terminal freezes avoided.
- **3×3 phase pre-annotation:** Under identical 3×3 token budgets, motion-inflection sampling substantially improves aligned BF1@0.5s over uniform grids across both Gemma and Gemini. Delegating timing to CPU motion valleys lifts BF1 to **`78.70%`** at ~`577` prompt tokens.

| Method · Clean `n=36` | Gemma-4-26B mIoU / Aligned BF1 | Gemini-3.1-Flash-Lite mIoU / Aligned BF1 |
| :--- | :---: | :---: |
| Uniform 3×3 `ig_vlm_3x3` | 47.77% / 30.56% | 49.45% / 27.78% |
| CLIP-AKS 3×3 `aks_clip_3x3` | 49.50% / 37.04% | 50.98% / 37.96% |
| **Motion-Only 3×3 `motion_no_qa_3x3`** | **53.48% / 50.93%** | **61.94% / 63.89%** |
| **QA-Motion 3×3 `ours_qa_motion_3x3`** | **53.48% / 50.93%** | **61.94% / 63.89%** |
| **Decoupled CPU + VLM** | **65.83% / 78.70%** | **65.83% / 78.70%** |

![Block-QA ROC curve, L1-L5 severity recall, and desktop texture shift](docs/assets/block-qa-nriqa-roc-en.png)

![Three-condition VLM pre-annotation and CPU-valley ablation](docs/assets/vlm-preannotation-bench-en.png)

Full paired tests, `p` values, 95% confidence intervals, 2×2 ablations, severity breakdowns, and per-platform deltas live in [docs/BENCHMARKS_CLOUD.md](docs/BENCHMARKS_CLOUD.md) and [docs/QC_BENCHMARK.md](docs/QC_BENCHMARK.md).

<details>
<summary>5 reproducible Colab notebooks & 12-second local check</summary>

Reproduce 6 core detectors locally in ~12 s: `uv run --locked python scripts/bench_v220_qc_accuracy.py`

- [ALOHA & 4-format export](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_01_aloha_and_export_bench.ipynb)
- [PushT DiffusionPolicy](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_02_pusht_diffusion.ipynb)
- [SO-101 injected faults](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_03_so101_real_vla.ipynb)
- [SO-101 zero-injection native](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_04_so101_native_real.ipynb)
- [TAPTIC tactile dexterous](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_05_taptic_native_real.ipynb)

</details>

---

## 4. Workbench screenshots

**4-step guided overview — 23 live rules, multi-modal conflicts & 8×8 workspace coverage**
![RoboData overview dashboard](docs/assets/studio-v260-overview.png)

**Resizable 3-pane Pro Workbench — synced multi-cam, 60 fps waveforms & Three.js 3D trajectory**
![RoboData Pro Workbench with Three.js 3D trajectory](docs/assets/studio-v260-pro-3d.png)

<details>
<summary>Key source files & GitHub Action CI snippet</summary>

| Module | What it handles | Source |
| :--- | :--- | :--- |
| Channel semantics & spike repair | Quaternion SLERP, shortest-arc Euler, binary gripper protection | [channel_semantics.py](robodata/studio/channel_semantics.py) · [spike_repair.py](robodata/studio/spike_repair.py) |
| Control lag & stall QC | Position vs. delta detection, cohort servo-lag calibration | [physics_qc.py](robodata/studio/physics_qc.py) |
| 4×4 Block-QA visual QC | Pure-NumPy active-tile blur, occlusion, exposure & freeze checks | [visual_qc.py](robodata/studio/visual_qc.py) |
| 3×3 VLM pre-annotation | Motion-inflection grids, local clean-frame swap, valley cuts | [vlm_engine.py](robodata/studio/vlm_engine.py) · [router_vlm.py](robodata/studio/router_vlm.py) |
| Peer outcome triage | Local k-NN ranking for likely failed grasps | [outcome_triage.py](robodata/studio/outcome_triage.py) |
| Safe sharded merge | Hardlinked shards with fresh `meta/stats.json` | [merge.py](robodata/studio/merge.py) |

```yaml
- uses: MAHONGHAO1/RoboData-Workbench@main
  with:
    data-root: datasets/my-lerobot-run
    source: so100
    format: sarif
    fail-on-incomplete: "true"
```

Exit codes: `0` pass · `2` load failed · `3` issues found · `4` incomplete check · `1` error.

</details>

---

## 5. Where it fits

Built for individuals and teams training ACT, Diffusion Policy, or VLA models who need local auditing, repair, merging, and pre-annotation before training. Collaboration runs through lightweight `recipe.json` files and HTML reports on local workstations. Pair it with **[RoboCollect Station](https://github.com/MAHONGHAO1/RoboCollect-Station)** for edge data capture. Requires Python `3.10–3.12`; CI covers Windows, macOS, and Ubuntu.

Motion-inflection 3×3 sampling shines most on pick-and-place episodes with deceleration valleys. The 2-frame decoupled semantic mode can miss background context present only in frame `#0`, so retain frame `#0` or use the 3×3 grid for multi-object tabletop scenes.

---

## 6. Community & docs

- Dataset audits or new format requests: [Discussions #24](https://github.com/MAHONGHAO1/RoboData-Workbench/discussions/24) · [Issues](https://github.com/MAHONGHAO1/RoboData-Workbench/issues)
- Docs: [Interactive Showcase](https://mahonghao1.github.io/robodata/) · [简体中文 README](README.md) · [Rules](docs/RULES.md) · [Cloud & Visual Benchmarks](docs/BENCHMARKS_CLOUD.md) · [QC Accuracy Audit](docs/QC_BENCHMARK.md) · [9 Public HF Audit](docs/PUBLIC_STUDIO_AUDIT.md) · [Roadmap](docs/ROADMAP.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE)
