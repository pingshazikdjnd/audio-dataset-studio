"""
Reference External Local Acoustic Scorer Plugin for Audio Dataset Studio.

Works immediately out of the box (uses only existing soundfile/numpy/scipy via audio_analyzer)
AND serves as a clean drop-in template for plugging in Brouhaha (C50 clarity), DNSMOS,
NISQA, or your own PyTorch/ONNX model without touching studio core code.

Protocol:
  stdin  -> UTF-8 JSON: {"task_id": "...", "ping": bool, "extra_args": "...", "clips": [{"rel_path": "...", "abs_path": "..."}]}
  stdout -> UTF-8 JSON: {"ok": true, "model": "...", "results": {"<rel_path>": {"c50_db": ..., "reverb_prob": ..., "mos": ..., "bad_score": ..., "label": "...", "note": "..."}}}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when run directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio_analyzer import analyze_wav_reverb_only  # noqa: E402


def score_one_clip(abs_path: Path) -> dict[str, Any]:
    """
    Replace this function with your Brouhaha / DNSMOS / ONNX / PyTorch model inference!

    Example Brouhaha drop-in (when you install pyannote/brouhaha weights later):
      # pipe = Pipeline.from_pretrained("pyannote/brouhaha")
      # out = pipe(str(abs_path))
      # c50_db = float(np.median(out["c50"]))
      # reverb_prob = max(0.0, min(1.0, (16.0 - c50_db) / 14.0))
      # return {"c50_db": c50_db, "reverb_prob": reverb_prob, "bad_score": reverb_prob, "label": "wet" if c50_db <= 10 else "clean"}
    """
    m = analyze_wav_reverb_only(abs_path)
    raw_score = m.get("reverb_risk_score")
    if raw_score is None:
        return {
            "label": "skipped",
            "note": "音频过短或纯静音，跳过单声道混响代理评分",
        }
    rev_score = float(raw_score)
    reverb_prob = round(max(0.0, min(1.0, rev_score / 100.0)), 3)
    # Approximate C50-style clarity proxy (dB) mapped from mono DSP score for interface testing
    c50_proxy = round(24.0 - (rev_score * 0.22), 1)
    label = "wet" if rev_score >= 55.0 else ("warn" if rev_score >= 30.0 else "clean")
    return {
        "c50_db": c50_proxy,
        "reverb_prob": reverb_prob,
        "bad_score": reverb_prob,
        "label": label,
        "note": f"示例模板(DSP代理) · 动态 {m.get('inner_dyn_db')}dB · 谷底 {m.get('valley_depth_db')}dB",
    }


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raw = sys.stdin.read()
    req = json.loads(raw) if raw.strip() else {}
    clips = req.get("clips") or []
    if req.get("ping") and not clips:
        out = {
            "ok": True,
            "model": "example-dsp-template-v1",
            "message": "示例插件连通成功（可在 scorers/example_scorer.py 中替换为 Brouhaha / DNSMOS 推理代码）",
            "results": {},
        }
        sys.stdout.write(json.dumps(out, ensure_ascii=False))
        return

    results: dict[str, Any] = {}
    for item in clips:
        rp = str(item.get("rel_path") or "")
        ap = Path(str(item.get("abs_path") or ""))
        if not rp or not ap.is_file():
            continue
        try:
            results[rp] = score_one_clip(ap)
        except Exception as exc:
            results[rp] = {"bad_score": 0.0, "label": "error", "note": f"读取失败: {exc}"}

    out = {
        "ok": True,
        "model": "example-dsp-template-v1",
        "results": results,
    }
    sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
