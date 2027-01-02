# 本地外部声学打分模型插件接口说明

本目录用于挂载第三方本地声学质检模型（例如 **Brouhaha $C_{50}$ 清晰度**、**DNSMOS (P.835)**、**NISQA** 或自定义 PyTorch/ONNX 脚本），无需改动主程序核心代码，也支持指向独立 conda/venv 环境的 Python 解释器。

## 支持的两种对接方式

在界面右上角 **「设置 → 外部打分插件」** 中二选一：

1. **CLI 脚本模式（`cli_script`）**
   - 填写命令，例如：`python scorers/example_scorer.py`（桌面打包版可直接开箱复用内置示例评分器）或 `D:\envs\brouhaha\python.exe D:\my_scorers\brouhaha_cli.py`（第三方模型需指向已安装对应推理依赖的外部 Python）。
   - 主程序分批通过 `stdin` 传入 UTF-8 JSON，从 `stdout` 读取 UTF-8 JSON（强制 UTF-8 编码，兼容中文路径）。
2. **本地 HTTP 服务模式（`http_json`）**
   - 适合常驻内存/显存的推理服务（如 `http://127.0.0.1:8123/score`），避免每批次重复加载模型权重。
   - 主程序向该地址发送 `POST` JSON，请求与响应格式与 CLI 模式完全一致。

## 统一 JSON 协议

### 输入（stdin / HTTP POST Body）
```json
{
  "task_id": "task_demo",
  "ping": false,
  "extra_args": "",
  "clips": [
    {"rel_path": "0_18_59.wav", "abs_path": "G:\\path\\to\\0_18_59.wav"}
  ]
}
```

### 输出（stdout / HTTP 200 Body）
```json
{
  "ok": true,
  "model": "brouhaha-c50",
  "message": "可选提示",
  "results": {
    "0_18_59.wav": {
      "c50_db": 8.4,
      "reverb_prob": 0.78,
      "mos": 3.2,
      "snr_db": 22.5,
      "bad_score": 0.78,
      "label": "wet",
      "note": "C50 偏低，存在明显房间残响"
    }
  }
}
```

- 所有数值字段均为可选，主程序会自动兼容并存入 `manifest.json` 的 `item["ext_score"]`。
- 当在「02 预排雷看板 → 机器分流阈值」勾选 **「启用外部模型打分自动隔离」** 时：
  - 若 `c50_db <= 设定下限`（默认 `10.0 dB`），或 `reverb_prob / bad_score >= 设定上限`（默认 `0.65`），会纯内存秒级把该切片分入 `auto_trash`（绝不修改原 WAV，也不覆盖已打好的人工标签）。
