# Audio Dataset Studio

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

面向人声/音频模型训练的数据集粗筛与人工盲审工作站，纯 CPU 本地运行、100% 非破坏式操作原始音频，核心目标是**让人耳以最高效率筛出高质量、干净、自然的音频训练集**。

> [!IMPORTANT]
> **核心使用原则：数据指标与 AI 判断不能全信，机器初筛只是粗筛，最终一定要靠人耳分辨！**
>
> - 物理声学指标（高频截断、F0、混响雷达、S/M dB、外部打分插件等）只能用来做**初步粗筛排雷**，快速挑出明显削波、过短、空白过多、极闷或极端混响的切片，但任何数值都无法替代人耳评判音色是否自然、贴合目标声线。
> - **Gemini 决策模型**也只是**辅助听审与排雷参考**（绝不会自动覆盖你的人工标签），模型同样可能出现误判、漏判或与你想要的声线审美不一致的情况。
> - 决定最终声线模型音色上限的，始终是**人耳在盲审台配合「标准参考音（`Q` 键）」亲自听审把关**。

## 核心功能介绍

### 1. 01 干音验毒（切片前混响 / 和声 / 伴奏残留粗筛）
- 面向 UVR5 / RoFormer 分离出的整首干音，在切片前先淘汰混响过重、大段和声叠音或伴奏漏音严重的曲目；
- **CPU 物理预扫**：毫秒级测算立体声旁侧能量比 `S/M dB` 与句尾残响衰减 `dB`，先给出一层本机声学提示；
- **Gemini 整首验毒**：支持「35 秒智能立体声摘要（省额度推荐）」或「完整整首 Files API 上传」，批量给出混响概率、混响评分（`0~10`）与和声/伴奏检测结果，支持人工试听原曲/摘要复核后，100% 非破坏式复制干净曲目去切片。

### 2. 02 预排雷看板（纯物理硬伤粗筛 · 绝不替人耳评判音色）
- 仅按物理硬伤（过短/过长、连续削波、有效发声占比过低、极闷截断 `<= 11.5 kHz`、可选单声道混响雷达与外部打分插件 `Brouhaha C50 / DNSMOS / NISQA / PC`）做粗筛隔离；
- 放行 14~16 kHz 直播歌回音源，严禁按 HNR / PQ / 响度淘汰自然气感本音；
- 按当前数据集有效切片 MIDI 中位数自适应 `M + 4 半音` 隔离高音区，防高音电音/过实淹没中低音主力；
- 按歌曲分组管理、支持整组拉黑与「已拉黑」一键恢复、实时预测可用时长、纯内存秒级重算阈值。

### 3. Gemini 决策模型辅助判断（零输出 Token · 仅作参考不代决策）
- **多接口兼容与代理支持**：默认推荐 **Google Gemini Decisions API**（`gemini-decision-2` / `gemini-decision-1`，原生听音频单次前向直接输出校准概率、**零输出 Token**，速度快且不产生废话）；同时兼容 **Google 生成式 REST**、**CF Worker 反代**、**OpenAI 兼容聚合站**，内置 HTTP / SOCKS5 代理支持；
- **免费层自动控速**：内置 `200 RPM / 50K TPM / 10K RPD` 滑动窗口平滑控速，遇 `429` 自动退避重试，达每日上限自动停机保存进度；
- **双场景辅助听审**：
  - **单条按 `G` 听审**：盲审时拿不准可随时按 `G` 让模型试听当前切片，实时展示自然度加权分（`0.0 ~ 3.0`）、四桶校准概率（`A / B / C / 淘汰`）、混响/和声/电音风险标记与置信度（`high / med / low`）；
  - **看板批量预审（按百分比抽检 / 全量）**：支持按 `10% / 20% / 50% / 100%` 对每首歌等比抽前/中/后段或全量分析，方便快速找出整首踩雷曲目；
- **严守辅助边界**：AI 结果仅挂载为视觉标签与筛选参考，**绝不自动改写人工标签**；对中低置信度或边界切片，仍需以人耳试听为准。

### 4. 03 DAW 级快捷键盲审台（人耳最终把关的核心工作台）
- `1` `A_主力` / `2` `B_备选` / `3` `C_干净高音` / `4` 或 `D` `Trash_淘汰`（小键盘同样支持）；
- `Space` 播放/暂停、`R` 重播、`Q` 切换播放**标准参考音 1/2**（防连审听麻木）、`G` 问 Gemini、`F` 专注模式、`Z` 撤回（持久化撤回栈）；
- 内置 RMS/峰值双层波形 + Magma 频谱双图、后续 3 条后台预解码几乎零延迟切条、断点原子持久化（`manifest.json` + `manifest.bak.json`）。

### 5. 04 组装导出 & 05 最终训练数据集打包
- **04 组装导出**：出炉体检预警（不阻断导出）、按比例输出独立 `exports/<task_id>_<timestamp>/train_wavs/` 与 `val_wavs/`，可选 `-23.0 LUFS` 温和线性响度对齐与 `-1.0 dBFS` 防削波（不做降噪/EQ/压缩）；
- **05 最终训练数据集打包**：支持双入口数据源（直接无损 `copy2` 复用已有 `export_summary.json`，或只读读取审核任务池），提供高频带宽 / F0 音区 / 歌曲分布可视化体检、可复现 `seed` 按歌曲分层均匀抽样（均衡微调 / 严格原比例 / 全量）、自动扣留 `val_wavs` 验证集、云端安全纯英文命名与一键 `.zip` 打包；
- **零前端构建**：前端为纯静态 HTML / CSS / Vanilla JS（Canvas 波形/频谱 + Web Audio），无需 Node.js / npm / pnpm。

---

## 界面预览

### 01 干音验毒（切片前混响 / 和声 / 伴奏残留质检）
![01 干音验毒](docs/screenshots/01_stems.png)

### 02 预排雷看板（物理分流池 · 声学分布图表 · 歌曲分组黑名单）
![02 预排雷看板](docs/screenshots/02_dashboard.png)

### 03 快捷键盲审（DAW 波形 + 频谱双图 · Gemini 决策辅助）
![03 快捷键盲审](docs/screenshots/03_review.png)

### 04 组装导出（出炉体检评估 · 响度对齐与配比预览）
![04 组装导出](docs/screenshots/04_export.png)

### 05 最终训练数据集打包（健康体检 · 分层抽样 · 云端安全 ZIP）
![05 最终训练数据集打包](docs/screenshots/05_packer.png)

---

## 下载桌面版（推荐 · 无需安装 Python / uv）

直接前往 [**GitHub Releases**](https://github.com/pingshazikdjnd/audio-dataset-studio/releases/latest) 下载对应系统的安装包即可双击使用，**无需安装 Python 或 `uv`**：

| 平台 | 文件说明 |
| :--- | :--- |
| **Windows 64 位** | `*-setup.exe`（推荐，安装到当前用户目录，无需管理员权限）或 `*-portable.zip`（解压到任意盘双击 `audio-dataset-studio.exe`） |
| **macOS (Apple Silicon / Intel)** | 分别对应 `*-macos-arm64.dmg` 与 `*-macos-x64.dmg`；拖入「应用程序」后若提示未签名/已损坏，在终端执行一次 `xattr -cr "/Applications/Audio Dataset Studio.app"` 即可打开 |

---

## 源码运行（环境与安装启动）

> **提示**：直接下载上方桌面安装包的用户**无需安装 Python 或 `uv`**（全部核心音频分析、Web 服务及内置示例混响评分插件均已内置），可直接跳过本节。仅当从源码运行，或需要挂载你自己的第三方外部打分 CLI 脚本（如独立 conda/venv 中的 PyTorch/Brouhaha）时，才需配置对应外部 Python 环境。

Python 要求：`3.11`（`pyproject.toml` 锁定 `>=3.11,<3.12`，依赖均在 PyPI 提供预编译 Wheel，无需安装 PyTorch / CUDA）。

### 方式一：使用 `uv`（推荐，锁版本最稳定，Windows / macOS / Linux 通用）

```bash
uv sync --locked --no-dev
uv run --no-dev --frozen python app.py
```

> 使用 `uv` 时会自动管理 Python 3.11 与锁定依赖；启动后浏览器访问 `http://127.0.0.1:8000` 即可。

### 方式二：传统 `pip` + `requirements.txt`（兼容模式，需本机 Python 3.11）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

### 方式三：Windows 一键启动脚本

双击 `start.bat` 或在 PowerShell 7 中运行：

```powershell
.\start.ps1
```

启动逻辑会自动按以下优先级选择环境：
1. 若存在 `.venv\Scripts\python.exe` 则直接启动；
2. 否则若当前系统全局 `python` 已具备全部依赖，则直接复用（不重复建虚拟环境）；
3. 否则若已安装 `uv`，自动执行 `uv sync --locked --no-dev` 后启动。

常用启动参数：
- `.\start.ps1 -Port 8001`（指定端口）
- `.\start.ps1 -UseUv`（强制走 `uv` 锁定虚拟环境）
- `.\start.ps1 -NoBrowser`（仅启动服务不自动弹窗）

---

## 更多文档

更多操作细节可查看界面右上角 **`? 说明`**，或阅读 [使用说明.md](使用说明.md) 与 [外部打分插件接口说明](scorers/README.md)。

---

## 许可证（License）

本项目采用 [**MIT + NO CLAUDE License (MITNC-1.0)**](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）：对除 Anthropic, PBC 及 Claude 相关系统/爬虫/训练管线以外的所有个人与组织授予与 MIT 相同的宽松权限，详见 [LICENSE](LICENSE)。
