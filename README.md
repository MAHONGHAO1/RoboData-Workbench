# RoboData

录完几百条真机遥操后，进训练前先本地过一遍数据。

**简体中文（默认）** | [English](README.en.md)

[![CI](https://github.com/MAHONGHAO1/RoboData-Workbench/actions/workflows/tests.yml/badge.svg)](https://github.com/MAHONGHAO1/RoboData-Workbench/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/robodata-workbench.svg)](https://pypi.org/project/robodata-workbench/)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![互动展示页](https://img.shields.io/badge/interactive-mahonghao1.github.io%2Frobodata-c43c1c.svg)](https://mahonghao1.github.io/robodata/)

当前版本 **`v2.6.2`**。做 ACT、Diffusion Policy 或 VLA 模仿学习时，经常碰到文件格式完全合法、训练却怎么都不收敛的情况——翻开视频和波形一看，里面混了黑屏冻帧、镜头失焦、单帧传感器飞点、控制滞后，或者录包头尾大段发呆。

RoboData 是一个开源的本地工作台，用来在开训前把这些毛病挑出来、能修的按物理规则修掉、修不了的筛掉，再把干净数据导出给训练脚本。原始目录全程只读，所有裁剪、对齐、平滑与修复都记在独立的小文件 `recipe.json` 里，随时可撤回；不上传云端，也不用折腾现有训练环境。想先点着试试界面，可以直接打开 [互动展示页](https://mahonghao1.github.io/robodata/)。

![RoboData Studio 实操录屏：体检总览、Pro 三栏 3D 轨迹跳帧与一键修好](docs/assets/robodata-studio-demo.gif)
*内置真实 SO-101 双摄演示集实录：先看 23 项体检结果 → 切到三栏专业模式，在 3D 轨迹和波形里直跳第 101 帧飞点并采纳裁剪 → 回到向导点一键修好，分数从 83 升到 100。*

## 快速开始

```bash
# 隔离安装，不碰现有的 ROS 2 / PyTorch 环境
uv tool install "robodata-workbench[all]"   # 或 pipx install "robodata-workbench[all]"
robodata open demo                          # 离线打开内置 2.16 MB 真实 SO-101 双摄样本
robodata open /path/to/data                 # 只读打开本地数据目录
```

<details>
<summary>展开：pip 安装、桌面快捷方式、多天合并与 MCP 配置</summary>

兼容 `numpy>=1.26,<3` 与 `pyarrow>=16,<26`：

```bash
pip install "robodata-workbench[all]"       # 全量功能（命令行 + 网页工作台 + 全格式 + MCP）
pip install robodata-workbench              # 仅命令行质检
pip install "robodata-workbench[web]"       # 命令行 + 网页工作台
pip install "robodata-workbench[formats]"   # 增加纯 Python h5py / mcap / mcap-ros2-support
```

平时不想敲命令，可以生成一个桌面图标，双击直接以独立窗口打开：

```bash
robodata desktop-shortcut                   # 也可直接运行 launchers/ 里的 .bat 或 .command
robodata open --app                         # 终端直接以独立窗口启动
```

多天录包合并成一份 LeRobot v3.0 数据集，避开直接拼接常撞的 `FrameTimestampError`（`lerobot#5576` / `#3177`）：

```bash
robodata merge ./day1_am ./day2_pm -o ./merged_v3 \
  --camera-remap 1:observation.images.cam_top=observation.images.cam_high \
  --min-frames 16 --val-ratio 0.1
```

如果你习惯在 Claude Desktop、Cursor 或 Antigravity 里让 Agent 帮着查数据，可以挂载内置的 `robodata mcp`。它暴露 12 个工具，覆盖格式探测、质检、单集诊断、改配方、VLM 预标注、3D 轨迹和导出合并，所有写盘动作强制要求 `confirm=true`：

```json
{
  "mcpServers": {
    "robodata": { "command": "robodata", "args": ["mcp"] }
  }
}
```

升级命令（保留已有 `exports/` 目录）：

```bash
pip install --upgrade --force-reinstall --no-cache-dir "robodata-workbench[all]"
```

</details>

---

## 界面一览

新版本统一了暗黑工作站（Obsidian）和浅色实验室（Clean Lab）两套主题，界面规范写在 [DESIGN.md](DESIGN.md) 里。默认进来是 4 步向导，点开数据就能看到问题在哪；要逐帧排障再切到三栏专业模式。

### 1. 打开数据先体检，能自动修的直接一步修掉

进门默认展示综合评分、全集色块图和 23 项实时规则。像 SO-101 遥操常见的全批次 3–4 帧马达跟随延迟，顶部会识别为硬件固有特性而不误扣分；真正需要处理的头尾发呆和单帧飞点会标亮，勾选后点“一键自动修好”即可写入配方。

![RoboData 体检总览（深色 Obsidian 主题）](docs/assets/studio-v262-overview.png)

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-v262-overview-cleaned.png" alt="一键自动修好后分数从 83 升至 100" />
      <p align="center"><sub>点“一键自动修好”后：2 条飞点修补、8 条头尾裁剪，分数由 83 升到 100，主按钮自动切到下一步。</sub></p>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-v262-overview-light.png" alt="浅色实验室主题 Clean Lab" />
      <p align="center"><sub>右上角一键切换浅色模式（Clean Lab），白天或投影演示时读数更清楚。</sub></p>
    </td>
  </tr>
</table>

### 2. 三栏专业模式：双摄回放、多关节波形与 3D 轨迹联动

遇到自动修不了或拿不准的轨迹，切到专业模式。左侧按分数从低到高把问题轨置顶，中间双摄视频和多关节动作/状态波形同步回放，右侧可以展开 Three.js 3D 轨迹——点一下图上的红球或右侧诊断项，视频、波形游标和 3D 视口会一起跳到第 101 帧飞点位置。

![RoboData Pro 三栏工作台与 Three.js 3D 轨迹](docs/assets/studio-v262-pro-3d.png)

### 3. 离线运动谷值切段与 VLM 助手

不需要配 API Key 也能先用：工具箱里的 VLM 助手在离线状态下可以直接按运动速度谷值给轨迹切子任务、按关键词筛选异常片段；填上本地 Ollama 或云端 OpenAI 兼容接口后，再打开真正的视觉复核与语义标注。

![VLM 数据助手：离线成败复核与运动谷值自动切段](docs/assets/studio-v262-vlm.png)

---

## 它具体帮你处理哪些事

Foxglove 和 Rerun 擅长录包回放，LeRobot CLI 负责训练和基础格式校验；RoboData 补的是进训练前那一段：

- **直接读 6 种常见格式，不折腾训练环境**
  支持 LeRobot v2/v3、HuggingFace 仓库、HDF5、RLDS、ROS 2 `.mcap` 和 ROS 1 `.bag`。读 RLDS 不用装 TensorFlow，读 `.bag` 不用装 ROS 1，录到一半断电没写完索引的残包也能顺序恢复；双臂多 Topic `.mcap` 自动按主相机时钟对齐。嵌套目录扫总览只需 4.1 ms；实测 5,000 条双摄 14-DoF 大集，打开耗时 1.94 s，内存数组占用 22.9 MB。

- **能修的不整条删，修歪了随时撤回**
  真机遥操一条演示挺贵的，因为 1 帧传感器飞点或相机尾帧少 2 帧就把整条删掉太可惜。RoboData 把所有修改存在几 KB 的 `recipe.json` 里，导出前不改硬盘原文件。修飞点和平滑时会区分通道语义：四元数走半球对齐 SLERP，欧拉角走最短弧解缠绕，二值夹爪保持开关语义，避免把姿态插坏；平滑先用 SG(5,2) 保留操作峰值，残余高频抖动仍超标时再升级到零奈奎斯特二项式滤波。

- **物理信号与纯 NumPy 4×4 分块视觉一起扫**
  内置 23 项规则覆盖时间戳、黑屏冻帧、状态动作滞后、发指令卡停、关节顶限位、SPARC/LDJ 平滑度、多模态动作冲突和 8×8 工作空间覆盖率，同时支持零代码 JSON 自定义验收规则。视觉侧用纯 NumPy 做 4×4 活跃分块检测（Block-QA），不引 OpenCV，能把桌面背景纹理差异和真正的模糊、局部遮挡、曝光漂移、画面冻结区分开；疑似抓空轨迹会用局部 k-NN 排到前面留给人工拍板。

- **硬链接导出与多天安全合并**
  导出 LeRobot v3.0 默认用硬链接复用原视频，通常 0.2 s 左右出盘；重编码导出 HDF5 在 16 核上提速 3.12×，LeRobot v2.1 提速 2.22×。多天录包合并默认走 `safe_sharded` 独立分片，顺带支持重映射相机名、刷新 `meta/stats.json`，并透传 `meta/calibration.json` 与 `meta/sync_audit.jsonl`。

---

## 实测结果

下面两组结果分别验证两件事：一是“把可救的轨迹修好留下”对比“遇错全删”到底对策略训练有多大影响；二是纯 NumPy Block-QA 和关键帧采样在真实机械臂视频上稳不稳。清洗阶段均不提供任何故障真值标签。

### 1. 策略训练对比：修好留下 vs. 遇错全删

全部使用 HuggingFace 官方原版 `ACTPolicy` 与 `DiffusionPolicy` 做三随机种子训练。先看 3D 双臂 ALOHA 在同一保留场景 `#1034` 下的闭环回放对比：

![3D 双臂 ALOHA 同场景 2×2 闭环对比](docs/assets/aloha-3d-2x2-v244.gif)
*官方 `ACTPolicy` 2 万步闭环对比，保留场景 `#1034`：上排原始脏数据与旧 17 规则基线都没完成交接；下排 RoboData 自动清洗结果与全纯净上限都完成了双臂交接。*

- **3D 双臂 ALOHA · `ACTPolicy`**：坏片检出 F1 达到 100.0%，旧 17 规则只有 50.0%；50 Hz 双臂控制滞后召回率由 4/8 提到 8/8。2 万步全转移成功率达到 **46.7%**，比遇错全删的 32.7% 高 14.0 个百分点，比原始脏数据的 31.3% 高 15.3 个百分点；动作加速度抖动压到 30.9 rad/s²，接近纯净上限的 29.4。
- **2D PushT · `DiffusionPolicy`**：坏片检出 F1 为 99.2%，160 条有效轨迹保住 159 条。2 万步 IoU 达到 **77.0%**，比遇错全删高 19.9 个百分点，比原始脏数据高 12.5 个百分点；≥95% 高精度推到位比例由全删的 18.7% 升到 50.7%，略高于纯净上限的 48.7%，动作加速度抖动下降 46.3%。

| 3D ALOHA 处理方式 | 坏片 F1 | 保留轨迹 | 2 万步成功率 | 动作抖动 ↓ |
| :--- | ---: | ---: | ---: | ---: |
| 原始脏数据 | — | 62 | 31.3% | 34.2 |
| 遇错直接全删 | 50.0% | 14 | 32.7% | 35.8 |
| 旧版 17 规则 | 50.0% | 44 | 40.0% | 41.1 |
| RoboData v2.4.4 | 100.0% | 40 | 40.7% | 31.7 |
| **RoboData v2.6.2** | **100.0%** | **40** | **46.7%** | **30.9** |
| 全纯净数据上限 | — | 40 | 52.0% | 29.4 |

![3D 双臂 ALOHA 三种子学习曲线、正交协同与平滑度权衡](docs/assets/aloha-3d-v262-benchmark.png)

![2D PushT 三种子学习曲线、回合分布与正交消融](docs/assets/pusht-2d-v262-benchmark.png)

在真机数据上也跑了对照：注噪真机 SO-101 扫完耗时 5.48 s，故障检出 F1 为 100.0%，按批次超额延迟对齐后，动作区 L1 误差从 5.21° 降到 4.68°，贴近纯净上限 4.65°；零注噪原生 SO-101 保留全部 40 条轨迹，关闭头尾裁剪的 `No-Trim` 模式整段 L1 为 4.51°，贴平原盘 4.49°；零注噪触觉灵巧手 TAPTIC 修掉 87 处触觉力尖刺后，全 18 维测试误差降到 0.0576，优于原盘的 0.0583。4 格式在 T4 NVENC 上的物理导出吞吐在 92.4–111.9 img/s，PTS 漂移均为 0.000 s。

<details>
<summary>展开：真机 SO-101 / 触觉手 TAPTIC 图表、5 份 Colab 复现笔记本与本地 12 秒自测</summary>

![真机 6-DoF SO-101 批次超额延迟校准与裁剪边界消融](docs/assets/so101-real-v262-benchmark.png)

![零注噪真实触觉灵巧手 TAPTIC 修复审计与分维度误差](docs/assets/taptic-real-v262-benchmark.png)

本地约 12 秒复现 6 项核心质检器（无需 GPU）：

```bash
uv run --locked python scripts/bench_v220_qc_accuracy.py
```

云端复现笔记本：
- [ALOHA 与 4 格式导出](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_01_aloha_and_export_bench.ipynb)
- [PushT DiffusionPolicy](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_02_pusht_diffusion.ipynb)
- [SO-101 混合故障](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_03_so101_real_vla.ipynb)
- [SO-101 零注噪原生](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_04_so101_native_real.ipynb)
- [TAPTIC 触觉灵巧手](https://colab.research.google.com/github/MAHONGHAO1/RoboData-Workbench/blob/main/notebooks/colab_05_taptic_native_real.ipynb)

</details>

### 2. 纯 NumPy 4×4 Block-QA 与 VLM 关键帧采样

在 SO-100、SO-101 和 UTokyo-xArm 三套真实操作视频上测了 945 条全帧无参考质检序列，并做了两轮云端双视觉模型评测：

- **Block-QA 视觉质检**：序列 ROC-AUC 97.90%、帧级 ROC-AUC 99.19%、FPR@95 为 8.89%、帧级 IoU 88.05%；单核 CPU 评分速度 782.8 FPS；盲测四类退化归因 Macro-F1 87.59%。354 路未退化的固定机位流里只有 2 路误告警，不会像传统全图清晰度指标那样换个桌面纹理就满屏报错。
- **关键帧防踩雷与切段预标注**：202 段全量验证中，把采样策略改成 `qa_swap_only_3x3`——保留原始运动速度曲线，只就近替换落入坏帧的关键格——随机干扰下的坏格混入率从 14.25% 降到 1.10%，同时避开了全部末端冻结帧。同等九宫格 Token 预算下，干净原片对齐边界命中率 BF1@0.5s 在 Gemma-4-26B 上比均匀九宫格高 20.37 个百分点，在 Gemini-3.1-Flash-Lite 上高 36.11 个百分点。把时间定位交给 CPU 运动谷值、只送起始帧、抓取帧与结束帧组成的 `1×3` 横条给 VLM 辨认语义后，Token 降到 625–1,423 左右，随机干扰下两个模型的语义准确率都达到 86.1%。

| 采样方式 · 干净原片 `n=36` | Gemma-4-26B mIoU / 对齐 BF1 | Gemini-3.1-Flash-Lite mIoU / 对齐 BF1 |
| :--- | :---: | :---: |
| 均匀九宫格 `ig_vlm_3x3` | 47.77% / 30.56% | 49.45% / 27.78% |
| CLIP 语义采样 `aks_clip_3x3` | 49.50% / 37.04% | 50.98% / 37.96% |
| 运动拐点九宫格 `qa_swap_only_3x3` | 53.48% / 50.93% | 61.94% / 63.89% |
| **CPU 谷值定位 + VLM 语义分工** | **65.83% / 78.70%** | **65.83% / 78.70%** |

![Block-QA 全帧 ROC 曲线、分级召回率与跨桌面背景基准漂移](docs/assets/block-qa-nriqa-roc-zh.png)

![三条件双视觉大模型阶段预标注与 CPU 谷值切分消融](docs/assets/vlm-preannotation-bench-zh.png)

<details>
<summary>展开：202 段坏格混入率对比图与完整统计附录入口</summary>

![202 段真实机械臂视频关键帧坏格率对比](docs/assets/vlm-keyframe-corruption-zh.png)

完整配对检验、p 值、95% 置信区间、2×2 正交消融与 `qa_swap_only_3x3` / `1×3` 机制消融（§8.5）见 [docs/BENCHMARKS_CLOUD.md](docs/BENCHMARKS_CLOUD.md) 和 [docs/QC_BENCHMARK.md](docs/QC_BENCHMARK.md)。

</details>

---

## 命令行、CI 门禁与源码索引

日常除了开网页工作台，也可以把 `robodata check` 直接塞进数据落盘脚本或 GitHub Actions 里做自动体检，支持输出独立 HTML / Markdown / JSON 报告以及 `junit` / `sarif` 结果。

<details>
<summary>展开：GitHub Action 示例与核心源码位置</summary>

```yaml
- uses: MAHONGHAO1/RoboData-Workbench@main
  with:
    data-root: datasets/my-lerobot-run
    source: so100
    format: sarif
    fail-on-incomplete: "true"
```

退出码：`0` 通过 · `2` 加载失败 · `3` 发现异常 · `4` 检查不完整 · `1` 运行报错。

| 模块 | 职责 | 源码 |
| :--- | :--- | :--- |
| 通道语义与毛刺修复 | 四元数 SLERP、欧拉角最短弧、夹爪开关保护 | [channel_semantics.py](robodata/studio/channel_semantics.py) · [spike_repair.py](robodata/studio/spike_repair.py) |
| 控制滞后与卡停检测 | 区分绝对位置与 Delta 空间，识别批次固有伺服延迟 | [physics_qc.py](robodata/studio/physics_qc.py) |
| 4×4 分块视觉质检 | 纯 NumPy 分块判别模糊、遮挡、曝光漂移与冻帧 | [block_qa.py](robodata/studio/block_qa.py) · [visual_qc.py](robodata/studio/visual_qc.py) |
| 关键帧采样与 VLM 助手 | 3×3 / 1×3 拼图、坏格就近替换、谷值自动切段 | [keyframe_sampler.py](robodata/studio/keyframe_sampler.py) · [vlm_engine.py](robodata/studio/vlm_engine.py) |
| 多工位失败分诊 | 局部 k-NN 共识置顶疑似抓空轨迹 | [outcome_triage.py](robodata/studio/outcome_triage.py) |
| 安全分片合并 | 硬链接分片合并并重算 `meta/stats.json` | [merge.py](robodata/studio/merge.py) |

</details>

---

## 使用边界与交流

- **运行方式**：全部在单机或采集工作站本地跑，不依赖云服务，团队之间传 `recipe.json` 和 HTML 报告就能对齐清洗进度。上游采集与边缘落盘可以搭配姐妹仓库 [RoboCollect Station](https://github.com/MAHONGHAO1/RoboCollect-Station)。支持 Python 3.10–3.12，CI 覆盖 Windows、macOS 和 Ubuntu。
- **当前限制**：运动谷值关键帧采样在抓取/放置这类有明显减速拐点的操作视频上效果最稳；对于连续匀速画圈或无明显停顿的长程任务，建议配合自定义切段或完整 3×3 视图复核。
- **反馈与代扫**：需要适配新格式或帮忙扫公开集，欢迎到 [Discussions #24](https://github.com/MAHONGHAO1/RoboData-Workbench/discussions/24) 或 [Issue](https://github.com/MAHONGHAO1/RoboData-Workbench/issues) 留言。
- **文档目录**：[互动展示页](https://mahonghao1.github.io/robodata/) · [English README](README.en.md) · [界面规范](DESIGN.md) · [规则明细](docs/RULES.md) · [云端与视觉实验附录](docs/BENCHMARKS_CLOUD.md) · [质检基准附录](docs/QC_BENCHMARK.md) · [9 公开集审计](docs/PUBLIC_STUDIO_AUDIT.md) · [路线图](docs/ROADMAP.md) · [贡献指南](CONTRIBUTING.md) · [更新日志](CHANGELOG.md) · [MIT 协议](LICENSE)
- **交流群**：小红书「具身数据交流群」

<img src="docs/assets/community-xhs-group-qr.jpg" alt="小红书 具身数据交流群 二维码" width="200" />
