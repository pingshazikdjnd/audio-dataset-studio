# RVC Dataset Studio

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

面向 RVC 翻唱/说话声线训练的数据集预处理与人工盲审工作站，纯 CPU 本地运行、100% 非破坏式操作原始音频。

## 核心特点

- **纯物理排雷（绝不替人耳评判音色）**
  - 仅按物理硬伤（过短/过长、连续削波、发声占比过低、极闷截断 `<= 11.5 kHz`、可选外部 `PC` 分）隔离硬伤；
  - 放行 14~16 kHz 直播歌回音源，严禁按 HNR / PQ / 响度淘汰自然气感本音；
  - 按当前数据集有效切片 MIDI 中位数自适应 `M + 4 半音` 隔离高音区，防高音电音/过实淹没中低音主力。
- **DAW 级快捷键盲审台**
  - `1` `A_主力` / `2` `B_备选` / `3` `C_干净高音` / `4` 或 `D` `Trash_淘汰`；
  - `Space` 播放/暂停、`Q` 对比标准参考音、`G` 让 Gemini 决策模型辅助听审、`F` 专注模式、`Z` 撤回；
  - 按歌曲分组浏览、支持整组拉黑与「已拉黑」一键恢复、波形 3 条预解码、断点原子持久化（`manifest.json` + `manifest.bak.json`）。
- **整首干音验毒（切片前混响 / 和声质检）**
  - 先 CPU 秒扫立体声旁侧能量比 `S/M dB` 与句尾残响衰减 `dB`，再调用 Gemini 支持「35 秒立体声摘要」或「完整整首 Files API」批量筛查混响、和声与伴奏残留，非破坏式复制干净曲目去切片。
- **按比例导出 & 温和响度对齐**
  - 输出独立 `exports/<task_id>_<timestamp>/train_wavs/` 与 `val_wavs/`，可选 `-23.0 LUFS` 温和线性缩放与 `-1.0 dBFS` 防削波。
- **最终训练包体检与分层抽样打包（05 训练包打包）**
  - 支持双入口数据源：直接复用已有 `export_summary.json`（无损 `copy2` 复刻）或只读读取审核任务池；
  - 提供高频带宽 / F0 音区 / 歌曲分布可视化体检、可复现 `seed` 按歌曲分层均匀抽样（均衡微调 / 严格原比例 / 全量）、自动扣留 `val_wavs` 验证集、云端安全纯英文命名与一键 `.zip` 打包。
- **零前端构建**
  - 前端为纯静态 HTML / CSS / Vanilla JS（Canvas 波形 + Web Audio），无需 Node.js / npm / pnpm。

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

## 环境与安装启动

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

## 数据与隐私保护

- 源 WAV / 干音目录全程 **100% 只读**；
- `.gitignore` 已默认排除 `projects/`（含任务索引 `manifest.json`、本地目录路径及 `projects/ai_config.json` API 密钥）、`exports/`、`.venv/` 等运行期文件，不会随代码误传至 GitHub。

更多操作细节可查看界面右上角 **`? 说明`**，或阅读 [使用说明.md](使用说明.md)。

---

## 许可证（License）

本项目采用 [**MIT + NO CLAUDE License (MITNC-1.0)**](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）：对除 Anthropic, PBC 及 Claude 相关系统/爬虫/训练管线以外的所有个人与组织授予与 MIT 相同的宽松权限，详见 [LICENSE](LICENSE)。
