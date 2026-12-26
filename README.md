# RoboData

**别等显卡跑了一整晚，才发现机器人数据里混了坏片。**

**简体中文（默认）** | [English](README.en.md)

[![CI](https://github.com/MAHONGHAO1/RoboData-Workbench/actions/workflows/tests.yml/badge.svg)](https://github.com/MAHONGHAO1/RoboData-Workbench/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/robodata-workbench.svg)](https://pypi.org/project/robodata-workbench/)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![互动展示页](https://img.shields.io/badge/interactive-mahonghao1.github.io%2Frobodata-c43c1c.svg)](https://mahonghao1.github.io/robodata/)

当前版本 **`v2.6.2`**。RoboData 是本地开源的具身数据质检、修复与预标注工作台。录完几百条真机轨迹后，它会先帮你把冻帧、糊片、传感器毛刺、控制滞后和首尾空转挑出来，按物理和几何规则修好可救的片段，再以零拷贝硬链接导出干净训练集。

工具默认只读打开原始目录，所有裁剪、对齐、平滑与修复都记在独立的小体量 `recipe.json` 里。新增纯 NumPy **4×4 分块视觉质检 Block-QA** 与 **质量感知 3×3 VLM 预标注采样**，无需新增第三方依赖即可在本地直接跑通。想先体验界面和波形交互，可以直接打开 [互动展示页](https://mahonghao1.github.io/robodata/)。

![RoboData Studio 暗黑工作站与 3D 轨迹实操演示](docs/assets/robodata-studio-demo.gif)
*12 秒实录：暗黑工作站 4 步向导打开内置真实 SO-101 双摄样本 → 23 项体检置顶坏片 → 切换三栏工作台 → 在 Three.js 3D 轨迹中点击异常球体直跳突变帧 → 多摄波形联动回放并采纳裁剪。*

![3D 双臂 ALOHA 同场景 2×2 闭环对比](docs/assets/aloha-3d-2x2-v244.gif)
*保留场景 `#1034`，官方 `ACTPolicy` 2 万步四组同台对比：上排原始脏数据与旧 17 规则基线均交接失败；下排 RoboData 自动清洗结果与全纯净上限都完成了双臂交接。*

```bash
# 独立隔离安装，不影响现有 ROS 2 / PyTorch 环境
uv tool install "robodata-workbench[all]"   # 或 pipx install "robodata-workbench[all]"
robodata open demo                          # 离线打开内置 2.16 MB 真实 SO-101 双摄样本
robodata open /path/to/data                 # 只读打开本地数据目录
robodata mcp                                # 可选：启动 stdio MCP Server 供 AI Agent 调用
robodata desktop-shortcut                   # 可选：生成桌面快捷图标，双击直启独立窗口
```

<details>
<summary>展开：MCP 配置、pip 安装、多天数据合并与启动脚本</summary>

在 Claude Desktop / Cursor / Antigravity 中挂载 `robodata mcp`，暴露 12 个领域工具，覆盖 6 格式探测、23+1 质检洞察、单集诊断、无损修片、自定义规则、VLM 3×3 预标注与语义检索、3D 轨迹及确认后导出合并，写盘操作强制要求 `confirm=true`：

```json
{
  "mcpServers": {
    "robodata": { "command": "robodata", "args": ["mcp"] }
  }
}
```

兼容 `numpy>=1.26,<3` 与 `pyarrow>=16,<26`：

```bash
pip install "robodata-workbench[all]"
```

多天 LeRobot 数据安全分片合并，规避 `lerobot#5576` / `#3177` 时间戳冲突：

```bash
robodata merge ./day1_am ./day2_pm -o ./merged_v3 \
  --camera-remap 1:observation.images.cam_top=observation.images.cam_high \
  --min-frames 16 --val-ratio 0.1
```

- `pip install robodata-workbench` — 命令行质检
- `pip install "robodata-workbench[web]"` — 命令行 + 浏览器工作台
- `pip install "robodata-workbench[formats]"` — 增加纯 Python `h5py`、`mcap`、`mcap-ros2-support`
- `launchers/` 内置 Windows `.bat` 与 macOS `.command` 启动脚本，终端亦可运行 `robodata open --app`
- `pip install --upgrade --force-reinstall --no-cache-dir "robodata-workbench[all]"` — 升级并保留 `exports/`

</details>

---

## 一、为什么不直接写脚本或用现成工具？

做 ACT、Diffusion Policy 或 VLA 模仿学习时，洗数据常卡在这四个地方：

1. **看一眼数据容易弄乱环境**：目录里混着 LeRobot v2/v3、HuggingFace、HDF5、RLDS、ROS 2 `.mcap` 与 ROS 1 `.bag`，为了读包硬装 TensorFlow 或 ROS 1 很容易破坏已有 PyTorch / CUDA 依赖。
2. **真机轨迹贵，遇单帧异常整条删太可惜**：单帧飞点或相机尾帧少 2 帧，98% 的画面其实可用，一刀切删下来会损失大量有效演示。
3. **格式合法的包照样会把策略训偏**：状态动作滞后、发指令卡停、镜头失焦遮挡、多模态动作冲突和抓空失败都躲在合法 Parquet 与 MP4 里。
4. **多天录包一合并就报 `FrameTimestampError`**：不同批次 MP4 的底层时间刻度略有差异，硬拼容易在接缝处崩掉。

| 维度 | Foxglove / Rerun | 零散脚本 | LeRobot CLI | 商业云平台 | **RoboData · MIT** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **数据位置** | 本地 | 本地 | 本地 | 上传云端 | **全本地，只读打开** |
| **支持格式** | 录包 / MCAP | 逐个手写 | 仅 LeRobot | 平台绑定 | **LeRobot v2/v3、HF、HDF5、RLDS、MCAP、ROS 1 bag** |
| **质量检测** | 仅回放 | 简单阈值 | 基础校验 | 基础播放 | **23 项物理与 Block-QA 视觉检测 + 动作冲突 + 覆盖热力图** |
| **坏帧处理** | 只看不修 | 多整条删 | 遇错整条删 | 人工重录 | **SLERP 修复 + 滞后对齐 + 零奈奎斯特平滑 + k-NN 置顶** |
| **合并导出** | 不负责 | 易错时间戳 | 易撞 `#5576` | 平台导出 | **硬链接分片合并 + 多核导出 + CI 门禁** |

---

## 二、核心能力

![RoboData 只读具身数据体检与无损修复全链路架构](docs/assets/robodata-v262-architecture.png)

1. **纯 Python 直开 6 种格式，五千条大集 `1.94 s` 加载**
   免装 TensorFlow 读 RLDS，免装 ROS 1 读 `.bag` 并支持中断残包顺序恢复，双臂多 Topic `.mcap` 自动按主相机时钟对齐。嵌套目录扫描总览 `4.1 ms`；9 个 HuggingFace 公开集都在半秒内打开；5,000 条双摄 14-DoF 大集加载仅 `1.94 s`、内存数组 `22.9 MB`。
2. **23 项物理体检与纯 NumPy 4×4 Block-QA 视觉质检**
   覆盖时间戳、黑屏冻帧、状态动作控制滞后、发指令卡停、关节顶限位、SPARC/LDJ 平滑度、多模态动作冲突和 8×8 工作空间覆盖率。视觉侧采用纯 NumPy 4×4 活跃分块检测，将背景纹理漂移与局部遮挡、失焦、曝光漂移和运动冻帧拆开判别。网页支持零代码 JSON 自定义验收规则，k-NN 同类比对把疑似抓空轨迹置顶交由人工拍板。
3. **质量感知 3×3 关键帧采样与可逆修片**
   内置 VLM 预标注助手升级为运动拐点 3×3 拼图采样，自动用附近清晰帧替换异常格；离线状态走运动谷值自动分段和关键词检索，配好 OpenAI 兼容接口即可调用本地 Ollama 或云端视觉模型。修复记录保存在 `recipe.json`，四元数走半球对齐 SLERP，欧拉角走最短弧，二值夹爪保持开关语义，支持波形叠图对比与 Three.js 3D 轨迹点击跳帧。
4. **零拷贝导出与安全分片合并**
   逻辑硬链接导出 LeRobot v3.0 约 `0.2 s` 出盘；多核导出 HDF5 在 16 核上提速 `3.12×`，LeRobot v2.1 提速 `2.22×`。`robodata merge` 默认走 `safe_sharded` 分片硬链接，顺带重映射相机名并刷新 `meta/stats.json`。
5. **验收报告与 CI 门禁**
   导出独立 HTML / Markdown / JSON 体检报告，或通过内置 GitHub Action 输出 `junit` / `sarif` 结果接入自动质检。

---

## 三、实测数据

### 1. 策略闭环对比：修好留下 vs 直接全删

全部采用 HuggingFace 官方原版 `DiffusionPolicy` 与 `ACTPolicy` 三种子实测，清洗阶段不输入任何故障真值标签：

- **2D PushT · `DiffusionPolicy`**：零标注坏片检出 **`99.2% F1`**，`160` 条有效轨留住 `159` 条。`@20k` IoU 达 **`77.0%`**，比直接全删高 **`+19.9 pp`**，比原始脏数据高 **`+12.5 pp`**；高精度推到位比例由 `18.7%` 升至 **`50.7%`**，高于纯净上限 `48.7%`；动作加速度抖动下降 **`46.3%`**。
- **3D 双臂 ALOHA · `ACTPolicy`**：零标注坏片检出 **`100.0% F1`**，旧 17 规则仅 `50.0%`。50Hz 双臂滞后召回率由 `4/8` 升至 **`8/8`**，`@20k` 成功率达 **`46.7%`**，比直接全删高 **`+14.0 pp`**，比原始脏数据高 **`+15.3 pp`**，动作抖动压到 **`30.9 rad/s²`**，接近纯净上限 `29.4`。

| 3D ALOHA 处理方式 | 坏片 F1 | 保留轨迹 | `@20k` 成功率 | 动作抖动 ↓ |
| :--- | ---: | ---: | ---: | ---: |
| 原始脏数据 | — | 62 | 31.3% | 34.2 |
| 有问题直接全删 | 50.0% | 14 | 32.7% | 35.8 |
| 旧版 17 规则 | 50.0% | 44 | 40.0% | 41.1 |
| RoboData v2.4.4 | **100.0%** | **40** | 40.7% | 31.7 |
| **RoboData v2.6.2** | **100.0%** | **40** | **46.7%** | **30.9** |
| 全纯净数据上限 | — | 40 | 52.0% | 29.4 |

![2D PushT 三种子学习曲线、回合分布与正交消融](docs/assets/pusht-2d-v262-benchmark.png)

![3D 双臂 ALOHA 三种子学习曲线、正交协同与平滑度权衡](docs/assets/aloha-3d-v262-benchmark.png)

### 2. 真机、触觉手与导出吞吐

- **注噪真机 SO-101**：`5.48 s` 零标注实现 **`100.0% F1`**；批次相对超额延迟对齐把动作区 L1 误差从 `5.21°` 压至 **`4.68°`**，接近纯净上限 `4.65°`。
- **零注噪原生真机 SO-101**：`4.84 s` 体检保留全部 `40` 条轨迹，均分 `89.8 → 100.0`；关闭头尾裁剪的 `No-Trim` 模式消除 `96%` 起始边界偏移，整段 L1 **`4.51°`**，贴平原盘 `4.49°`。
- **零注噪真实触觉灵巧手 TAPTIC**：`27.7 s` 修掉 `87` 处触觉力尖刺，均分 `53.9 → 88.1`，全 18 维测试误差降至 **`0.0576`**，优于原盘 `0.0583`。
- **4 格式物理导出 · T4 NVENC**：HDF5 **`98.8 img/s`**、RLDS **`104.0 img/s`**、MCAP **`92.4 img/s`**、ROS 1 `.bag` **`111.9 img/s`**，PTS 漂移均为 `0.000 s`。

![真机 6-DoF SO-101 批次超额延迟校准与裁剪边界消融](docs/assets/so101-real-v262-benchmark.png)

![零注噪真实触觉灵巧手 TAPTIC 修复审计与分维度误差](docs/assets/taptic-real-v262-benchmark.png)

### 3. 视觉质检 Block-QA 与 3×3 VLM 预标注实测

在 SO-100、SO-101 与 UTokyo-xArm 三套真实操作视频上完成了 **`945` 条全帧无参考质检序列**与 **`1,638` 次双视觉大模型评测**：

- **Block-QA 质检精度**：序列 ROC-AUC **`97.90%`**、帧级 ROC-AUC **`99.19%`**、FPR@95 **`8.89%`**、帧级 IoU **`88.05%`**；单核预处理后函数速度 **`782.8 FPS`**；盲测四类异常归因准确率 **`82.89%`**、Macro-F1 **`87.59%`**；`354` 路未退化固定机位流仅 `2` 路告警。
- **坏格抑制 · 202 段全量**：随机干扰下坏格率从 **`14.25%` 降至 `0.83%`**，抓取与末端干扰下从 **`18.43%` 降至 `0.88%`**，9 段末端冻结全部避开。
- **3×3 阶段预标注提升**：相同九宫格 Token 预算下，运动拐点采样比均匀九宫格大幅提升阶段边界命中率 BF1@0.5s；把时间定位交给 CPU 运动谷值后，Token 消耗降到 `577` 左右，边界命中率达到 **`78.70%`**。

| 方法 · 干净原片 `n=36` | Gemma-4-26B mIoU / 对齐 BF1 | Gemini-3.1-Flash-Lite mIoU / 对齐 BF1 |
| :--- | :---: | :---: |
| 均匀九宫格 `ig_vlm_3x3` | 47.77% / 30.56% | 49.45% / 27.78% |
| CLIP 语义采样 `aks_clip_3x3` | 49.50% / 37.04% | 50.98% / 37.96% |
| **运动拐点采样 `motion_no_qa_3x3`** | **53.48% / 50.93%** | **61.94% / 63.89%** |
| **质量感知运动采样 `ours_qa_motion_3x3`** | **53.48% / 50.93%** | **61.94% / 63.89%** |
| **CPU 定位 + VLM 语义分工** | **65.83% / 78.70%** | **65.83% / 78.70%** |

![Block-QA 全帧 ROC 曲线、分级召回率与跨桌面背景基准漂移](docs/assets/block-qa-nriqa-roc-zh.png)

![三条件双视觉大模型阶段预标注与 CPU 谷值切分消融](docs/assets/vlm-preannotation-bench-zh.png)

完整配对检验、p 值、95% 置信区间、2×2 正交消融、分级退化明细与平台分项结果见 [云端与视觉实验附录](docs/BENCHMARKS_CLOUD.md) 和 [质检基准附录](docs/QC_BENCHMARK.md)。

<details>
<summary>展开：5 份 Colab 复现笔记本与本地 12 秒自测命令</summary>

本地 12 秒验证 6 项核心质检器：`uv run --locked python scripts/bench_v220_qc_accuracy.py`

- [ALOHA 与 4 格式导出](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_01_aloha_and_export_bench.ipynb)
- [PushT DiffusionPolicy](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_02_pusht_diffusion.ipynb)
- [SO-101 混合故障](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_03_so101_real_vla.ipynb)
- [SO-101 零注噪原生](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_04_so101_native_real.ipynb)
- [TAPTIC 触觉灵巧手](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_05_taptic_native_real.ipynb)

</details>

---

## 四、界面预览

**4 步向导体检总览 — 23 项实时规则、多模态动作冲突与 8×8 工作空间覆盖**
![RoboData 四维体检总览看板](docs/assets/studio-v260-overview.png)

**三栏 Pro 工作台 — 多摄同步回放、60 fps 波形对比与 Three.js 3D 轨迹**
![RoboData Pro 三栏工作台与 Three.js 3D 轨迹](docs/assets/studio-v260-pro-3d.png)

<details>
<summary>展开：关键源码索引与 GitHub Action 配置</summary>

| 模块 | 解决的问题 | 源码 |
| :--- | :--- | :--- |
| 语义通道与毛刺修复 | 四元数 SLERP、欧拉角最短弧、开关夹爪保护 | [channel_semantics.py](robodata/studio/channel_semantics.py) · [spike_repair.py](robodata/studio/spike_repair.py) |
| 控制滞后与卡停检测 | 区分绝对位置与 Delta 空间，识别批次固有伺服延迟 | [physics_qc.py](robodata/studio/physics_qc.py) |
| 4×4 分块视觉质检 | 纯 NumPy 分块判别模糊、遮挡、曝光漂移与冻帧 | [visual_qc.py](robodata/studio/visual_qc.py) |
| 3×3 VLM 预标注采样 | 运动拐点拼图、异常格就近替换、谷值自动分段 | [vlm_engine.py](robodata/studio/vlm_engine.py) · [router_vlm.py](robodata/studio/router_vlm.py) |
| 多工位失败分诊 | 局部 k-NN 共识置顶疑似抓空轨迹 | [outcome_triage.py](robodata/studio/outcome_triage.py) |
| 安全分片合并 | 硬链接分片合并并重算 `meta/stats.json` | [merge.py](robodata/studio/merge.py) |

```yaml
- uses: MAHONGHAO1/RoboData-Workbench@main
  with:
    data-root: datasets/my-lerobot-run
    source: so100
    format: sarif
    fail-on-incomplete: "true"
```

退出码：`0` 通过 · `2` 加载失败 · `3` 发现异常 · `4` 检查不完整 · `1` 运行报错。

</details>

---

## 五、适用场景

适合做 ACT、Diffusion Policy 或 VLA 模仿学习、需要在开训前体检、修片、合并与预标注真机或仿真轨迹的个人与团队。软件在单机或采集工作站本地运行，团队通过小体量 `recipe.json` 与 HTML 报告协作。上游采集和边缘落盘可搭配姐妹项目 **[RoboCollect Station](https://github.com/MAHONGHAO1/RoboCollect-Station)**。支持 Python `3.10–3.12`，CI 覆盖 Windows、macOS 与 Ubuntu。

质量感知 3×3 采样当前在含明显抓放减速谷值的操作视频上收益最稳；视觉模型与时间定位分工模式使用 2 帧语义输入时可能漏看起始帧背景，复杂多物体场景建议保留起始帧 `#0` 或切回 3×3 模式。

---

## 六、交流与文档

- 公开数据集代扫或新格式适配：[Discussions #24](https://github.com/MAHONGHAO1/RoboData-Workbench/discussions/24) · [Issue](https://github.com/MAHONGHAO1/RoboData-Workbench/issues)
- 文档索引：[互动展示页](https://mahonghao1.github.io/robodata/) · [English README](README.en.md) · [规则明细](docs/RULES.md) · [云端与视觉实验附录](docs/BENCHMARKS_CLOUD.md) · [质检基准附录](docs/QC_BENCHMARK.md) · [9 公开集审计](docs/PUBLIC_STUDIO_AUDIT.md) · [路线图](docs/ROADMAP.md) · [贡献指南](CONTRIBUTING.md) · [更新日志](CHANGELOG.md) · [MIT 协议](LICENSE)
- 小红书「具身数据交流群」：

<img src="docs/assets/community-xhs-group-qr.jpg" alt="小红书 具身数据交流群 二维码" width="220" />
