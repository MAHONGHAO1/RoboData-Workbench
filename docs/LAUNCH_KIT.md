# RoboData v2.7.0 — 社区发帖与对外介绍文案（可直接复制）

所有数字均来自本仓库公开可复现实验（[BENCHMARKS_CLOUD.md](BENCHMARKS_CLOUD.md)、[QC_BENCHMARK.md](QC_BENCHMARK.md)、[PUBLIC_STUDIO_AUDIT.md](PUBLIC_STUDIO_AUDIT.md)），直接按实测结果写。

**推荐配图顺序：**
1. `docs/assets/aloha-3d-2x2-v244.gif` — **首图首选**（3D 双臂 ALOHA 同位姿 `#1034` 四组闭环对比动图）
2. `docs/assets/studio-v262-overview.png` — **工作台全貌图**（暗黑工作站四维健康看板 + 8×8 工作空间覆盖热力图 + 23 项规则实时诊断）
3. `docs/assets/robodata-studio-demo.gif` — 暗黑工作站 12 秒实操动图
4. `docs/assets/aloha-3d-v262-benchmark.png` — 3D ALOHA 3 种子学习曲线与正交消融图
5. `docs/assets/vlm-preannotation-bench-zh.png` — 双视觉大模型 3×3 预标注与 CPU 谷值切分消融图

---

## 1. 知乎 / 掘金（一线工程师实测版）

**备选标题：**
- 《别等显卡跑了一整晚，才发现机器人数据里混了坏片：RoboData v2.7.0 开源工作台》
- 《6 种格式只读直开 + 4×4 Block-QA 视觉质检 + 3×3 VLM 预标注：把具身数据后处理做成顺手的本地工具》

**正文：**

> 做 ACT、Diffusion Policy 或 VLA 模仿学习时，洗数据经常卡在这几件事上：录包格式五花八门（LeRobot v2/v3、HuggingFace、HDF5、RLDS、ROS 2 `.mcap`、ROS 1 `.bag`），遇到单帧飞点或尾帧少 2 帧，简单脚本直接整条扔掉；更坑的是有些格式完全合法的数据里混着控制滞后、卡停、模糊遮挡或多模态动作冲突，白烧一晚显卡训完策略才发现不对劲。
>
> 我们开源了 **RoboData (`v2.7.0`, MIT)**：跑在本地、默认只读打开源文件的具身数据质检、修复与预标注工作台。支持无黑框独立桌面窗口启动（双击图标即开、关窗自动停机），也可以一条命令隔离安装，不碰现有 PyTorch / ROS 环境：
>
> ```bash
> uv tool install "robodata-workbench[all]"
> robodata open demo
> ```
>
> **实测结果：**
> 1. **策略闭环验证（HuggingFace 官方原版策略，3 种子）：**
>    - **2D PushT · `DiffusionPolicy`**：零标注坏片检出 `99.2% F1`，`@20k` IoU 达 **`77.0%`**，比直接全删高 **`+19.9 pp`**；高精度推到位比例从 `18.7%` 升至 **`50.7%`**，动作加速度抖动较旧版降 `46.3%`。
>    - **3D 双臂 ALOHA · `ACTPolicy`**：坏片检出 **`100.0% F1`**（旧 17 规则仅 `50.0%`）；50 Hz 双臂滞后召回由 `4/8` 升至 **`8/8`**，`@20k` 成功率达 **`46.7%`**，比直接全删高 **`+14.0 pp`**，抖动压至 `30.9 rad/s²`（纯净上限 `29.4`）。
>    - **真机 6-DoF SO-101 与触觉手 TAPTIC**：注噪真机 `5.48 s` 检出 `100.0% F1`，动作区 L1 误差压至 **`4.68°`**（贴平纯净上限 `4.65°`）；零注噪原生真机 `4.84 s` 全留 40 条、`No-Trim` 消除 `96%` 起始边界偏移；TAPTIC 修掉 87 处真实触觉力尖刺，18 维测试 L1 降至 **`0.0576`**（优于原盘 `0.0583`）。
> 2. **4×4 Block-QA 视觉质检与 3×3 / 1×3 VLM 预标注（`v2.7.0`，零新增依赖）：**
>    - 纯 NumPy 4×4 分块质检在 945 条全帧无参考质检序列上达到序列 ROC-AUC **`97.90%`**、帧级 ROC-AUC **`99.19%`**、单核 **`782.8 FPS`**、盲测四类归因 Macro-F1 **`87.59%`**，避开全部 `9/9` 末端冻结。
>    - 同等九宫格预算下，运动拐点 3×3 采样让对齐边界命中率 BF1@0.5s 在 Gemma-4-26B 上由 `30.56%` 升至 **`50.93%`**（`+20.37 pp`），在 Gemini-3.1-Flash-Lite 上由 `27.78%` 升至 **`63.89%`**（`+36.11 pp`）；将时间定位交给 CPU 运动谷值后达到 **`65.83% mIoU / 78.70% BF1`**（约 577 Token）。
> 3. **工程体验与规模：**
>    - 5,000 条双摄 14-DoF 大集只读秒开 **`1.94 s`**（零拷贝内存视图 `22.9 MB`）；4 格式 T4 NVENC 导出 `92.4–111.9 img/s` 零时间漂移。
>    - 暗黑工作站 UI + 可拖拽三栏 Pro 工作台 + Three.js WebGL2 3D 轨迹（支持点击异常球体直跳突变帧与标定相机视锥体叠加）。
>    - 官方 `robodata mcp` 暴露 12 个工具，零代码纯 JSON 自定义厂规，小体量 `recipe.json` 团队接力，内置 GitHub Action 输出 `junit` / `sarif`。
>
> 适用范围：单机或工作站本地使用，专注「录完之后 → 开训之前」的体检、修片、合并与预标注；上游采集可搭配姐妹项目 `RoboCollect-Station`。
>
> - GitHub（MIT）：https://github.com/MAHONGHAO1/RoboData-Workbench
> - 互动展示页（免安装体验）：https://mahonghao1.github.io/robodata/

---

## 2. 小红书 / 朋友圈 / 交流群（精简版）

> 别等显卡跑了一整晚，才发现机器人数据里混了坏片。
>
> 本地开源具身数据工作台 **RoboData**（`v2.7.0`, MIT，默认只读打开源文件）：
> - **策略实测有效**：2D PushT 修好留下比全删 IoU 高 **`+19.9 pp`**，高精度推到位 **`18.7% → 50.7%`**；3D ALOHA 50 Hz 滞后召回 `8/8`，成功率 **`46.7%`**；真机 SO-101 动作区误差 **`4.68°`**。
> - **新增视觉质检与预标注**：纯 NumPy 4×4 Block-QA 序列 AUC **`97.90%`**、CPU `782.8 FPS`；运动拐点 3×3 拼图配合 CPU 谷值分工，对齐边界命中率 **`78.70%`**。
> - **6 格式直开 + 3D 轨迹 + 大集秒开**：直读 LeRobot v2/v3、HDF5、RLDS、ROS 2 `.mcap`、ROS 1 `.bag`，5,000 条大集 **`1.94 秒`**打开，Three.js 3D 轨迹点红球直跳飞点。
> - **双击即用 + MCP 联动**：无黑框桌面窗口、团队 `recipe.json` 接力、官方 `robodata mcp` 12 个工具。
>
> 两条命令离线体验内置真机 SO-101 样本：
> `uv tool install "robodata-workbench[all]"`
> `robodata open demo`
>
> 互动展示页：`https://mahonghao1.github.io/robodata/`
> GitHub：`MAHONGHAO1/RoboData-Workbench`

---

## 3. English — Reddit (`r/robotics` / `r/MachineLearning`) & HuggingFace LeRobot Discord

**Title**: `[P] RoboData v2.7.0 (MIT): Local read-only robot dataset QC, repair & 3×3 VLM pre-annotation workbench (PushT +19.9 pp, ALOHA 46.7%, Block-QA 97.9% AUC)`

> Before burning a night of GPU time on ACT, Diffusion Policy, or VLA training, **RoboData (`v2.7.0`, MIT)** opens your robot datasets read-only on your local machine, floats bad demos first, repairs salvageable runs with physical math, and pre-annotates phases with quality-aware 3×3 VLM grids.
>
> - **Closed-loop policy gains (unmodified HuggingFace `DiffusionPolicy` & `ACTPolicy`, 3 seeds):**
>   - **2D PushT:** `99.2% F1` fault detection; `@20k` IoU hits **`77.0%`** (**`+19.9 pp`** vs. drop-only); high-precision pushes rise `18.7% →` **`50.7%`** with rollout acceleration cut `46.3%`.
>   - **3D Bimanual ALOHA:** `100.0% F1` bad-demo detection (vs. `50.0%` for old 17 rules); 50 Hz lag recall climbs `4/8 → 8/8`; `@20k` transfer hits **`46.7%`** (**`+14.0 pp`** vs. drop-only) at `30.9 rad/s²`.
>   - **Real SO-101 & tactile TAPTIC:** Fault-injected SO-101 reaches **`4.68°`** active L1 (matching `4.65°` clean ceiling); zero-injection `No-Trim` removes `96%` of open-loop start shift (`4.51°` vs. `4.49°` raw); TAPTIC repairs `87` real tactile spikes (`0.0576` vs. `0.0583` raw L1).
> - **Pure-NumPy 4×4 Block-QA & 3×3 / 1×3 VLM pre-annotation (`v2.7.0`, zero new deps):**
>   - **`97.90%`** seq ROC-AUC, **`99.19%`** frame AUC, **`782.8 FPS`** CPU scoring, **`87.59%`** blind 4-class Macro-F1 across 945 sequences; `9/9` terminal freezes avoided.
>   - Motion-inflection 3×3 grids lift aligned BF1@0.5s by **`+20.37 pp`** on Gemma-4-26B and **`+36.11 pp`** on Gemini-3.1-Flash-Lite under identical token budgets; decoupled CPU valley timing + VLM semantics reach **`65.83% mIoU / 78.70% BF1`** at ~`577` prompt tokens.
> - **Local engineering details:** 6 pure-Python readers (LeRobot v2/v3, HuggingFace, HDF5, RLDS, ROS 2 `.mcap`, ROS 1 `.bag`), `1.94 s` open on 5,000 dual-cam 14-DoF episodes, Three.js WebGL2 3D viewport with calibration frustums, `robodata mcp` (12 tools), and `junit`/`sarif` GitHub Action.
>
> Try offline with the bundled 2.16 MB real SO-101 sample:
> ```bash
> uv tool install "robodata-workbench[all]"
> robodata open demo
> ```
>
> Interactive showcase: https://mahonghao1.github.io/robodata/
> GitHub (MIT): https://github.com/MAHONGHAO1/RoboData-Workbench
