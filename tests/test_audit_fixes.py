from __future__ import annotations

import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _write_wav(path: Path, data: np.ndarray, sr: int = 44100, subtype: str = "PCM_16") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, sr, subtype=subtype)


class AuditFixesTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        self.data_dir = self.tmp_root / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._prev_data_dir = os.environ.get("AUDIO_STUDIO_DATA_DIR")
        os.environ["AUDIO_STUDIO_DATA_DIR"] = str(self.data_dir)

        import storage

        importlib.reload(storage)
        self.storage = storage
        self.storage.ensure_workspace_dirs()

    def tearDown(self) -> None:
        if self._prev_data_dir is None:
            os.environ.pop("AUDIO_STUDIO_DATA_DIR", None)
        else:
            os.environ["AUDIO_STUDIO_DATA_DIR"] = self._prev_data_dir
        self._tmp.cleanup()

    def test_storage_validation_backup_and_snapshot(self) -> None:
        st = self.storage
        with self.assertRaises(ValueError):
            st.validate_task_id("CON")
        with self.assertRaises(ValueError):
            st.validate_task_id("nul")

        th = st.normalize_thresholds({"high_f0_hz": None, "max_pc": float("nan"), "min_active_vocal_ratio": 2.5})
        self.assertEqual(th["high_f0_hz"], 370.0)
        self.assertEqual(th["max_pc"], 2.6)
        self.assertEqual(th["min_active_vocal_ratio"], 1.0)

        src = self.tmp_root / "clips"
        src.mkdir()
        st.create_task("Test Task", str(src), task_id="task_bak_test")
        m = st.load_manifest("task_bak_test")
        m["items"]["a.wav"] = {"rel_path": "a.wav", "human_label": "A_主力"}
        st.save_manifest("task_bak_test", m)
        m["items"]["b.wav"] = {"rel_path": "b.wav", "human_label": "B_备选"}
        st.save_manifest("task_bak_test", m)

        # Corrupt primary manifest.json; backup should be preserved (not poisoned) on load + save
        mpath = st.manifest_path("task_bak_test")
        mpath.write_text("{corrupt", encoding="utf-8")
        recovered = st.load_manifest("task_bak_test")
        self.assertIn("a.wav", recovered["items"])
        corrupt_copies = list(mpath.parent.glob("manifest.corrupt.*.json"))
        self.assertEqual(len(corrupt_copies), 1)

        # Snapshot isolation: mutating returned dict must not affect subsequent load_manifest
        recovered["items"]["injected.wav"] = {"rel_path": "injected.wav"}
        fresh = st.load_manifest("task_bak_test")
        self.assertNotIn("injected.wav", fresh["items"])

    def test_audio_analyzer_edge_cases(self) -> None:
        import audio_analyzer as aa

        # 1. NaN/Inf float WAV rejected cleanly
        nan_wav = self.tmp_root / "nan.wav"
        arr = np.zeros(4410, dtype=np.float32)
        arr[100] = np.nan
        _write_wav(nan_wav, arr, sr=44100, subtype="FLOAT")
        rec_nan = aa.analyze_wav(nan_wav, "nan.wav")
        self.assertIsNotNone(rec_nan["error"])
        stem_nan = aa.analyze_stem_cpu(nan_wav, "nan.wav")
        self.assertIsNotNone(stem_nan["error"])

        # 2. Ultra-short <40ms WAV does not raise PraatError
        short_wav = self.tmp_root / "short.wav"
        t = np.linspace(0, 0.02, int(44100 * 0.02), endpoint=False)
        _write_wav(short_wav, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr=44100)
        rec_short = aa.analyze_wav(short_wav, "short.wav")
        self.assertIsNone(rec_short["error"])
        self.assertEqual(rec_short["median_f0_hz"], 0.0)

        # 3. Pure silence WAV does not report full bandwidth or 100 reverb risk
        sil_wav = self.tmp_root / "silence.wav"
        _write_wav(sil_wav, np.zeros(44100, dtype=np.float32), sr=44100)
        rec_sil = aa.analyze_wav(sil_wav, "silence.wav")
        self.assertIsNone(rec_sil["error"])
        self.assertEqual(rec_sil["hf_cutoff_hz"], 0.0)
        self.assertIsNone(rec_sil["reverb_risk_score"])

        # 4. Pure out-of-phase stereo (L == -R) reports +20 dB S/M
        st_wav = self.tmp_root / "out_of_phase.wav"
        t1 = np.linspace(0, 1.0, 44100, endpoint=False)
        sig = 0.25 * np.sin(2 * np.pi * 300 * t1)
        stereo = np.stack([sig, -sig], axis=1).astype(np.float32)
        _write_wav(st_wav, stereo, sr=44100)
        stem_oop = aa.analyze_stem_cpu(st_wav, "out_of_phase.wav")
        self.assertEqual(stem_oop["side_mid_db"], 20.0)

    def test_packer_and_exporter_safety(self) -> None:
        import dataset_packer as dp
        import exporter as ex

        importlib.reload(dp)
        importlib.reload(ex)

        # Explicit empty labels should raise ValueError rather than silently expanding all labels
        src = self.tmp_root / "task_src"
        src.mkdir()
        t = np.linspace(0, 1.2, int(44100 * 1.2), endpoint=False)
        _write_wav(src / "0_1.wav", (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
        self.storage.create_task("Pack Test", str(src), task_id="pack_t1")
        m = self.storage.load_manifest("pack_t1")
        m["items"]["0_1.wav"] = {
            "rel_path": "0_1.wav",
            "filename": "0_1.wav",
            "song_group": "0",
            "duration_sec": 1.2,
            "hf_cutoff_hz": 18000.0,
            "median_f0_hz": 220.0,
            "human_label": "A_主力",
        }
        self.storage.save_manifest("pack_t1", m)

        with self.assertRaises(ValueError):
            dp._load_task_pool_records("pack_t1", [])

        # export_summary.json path traversal rejection
        secret = self.tmp_root / "secret.wav"
        _write_wav(secret, np.zeros(4410, dtype=np.float32))
        exp_dir = self.tmp_root / "exp1"
        exp_dir.mkdir()
        summary_file = exp_dir / "export_summary.json"
        summary_file.write_text(
            json.dumps(
                {
                    "task_id": "pack_t1",
                    "file_mapping": [
                        {"exported_path": "../secret.wav", "duration_sec": 1.0},
                        {"exported_path": "train_wavs/not_wav.txt", "duration_sec": 1.0},
                    ],
                }
            ),
            encoding="utf-8",
        )
        recs, _meta, warns = dp._load_export_summary_records(str(summary_file))
        self.assertEqual(recs, [])
        self.assertTrue(len(warns) >= 1)

        # high_max_pct enforced against ACTUAL allocated total when low/mid < target
        budgets = dp._allocate_zone_budgets(
            zone_durs={"low": 100.0, "mid_low": 200.0, "mid_high": 200.0, "high": 600.0},
            sampling_cfg={
                "sampling_mode": "balanced_custom",
                "unlimited_duration": False,
                "target_minutes": 18.0,  # 1080s > 500s non-high
                "zone_policies": {
                    "low_keep_all": True,
                    "high_keep_all": False,
                    "high_max_pct": 20.0,
                },
            },
            bin_spec={
                "mode": "fixed",
                "zones": [("low", "Low"), ("mid_low", "MidLow"), ("mid_high", "MidHigh"), ("high", "High")],
            },
        )
        total_b = sum(budgets.values())
        self.assertGreater(total_b, 0.0)
        self.assertLessEqual(budgets["high"] / total_b, 0.20001)

        # Exporter NaN sanitization & unique directory naming
        nan_src = self.tmp_root / "nan_exp.wav"
        arr = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        arr[50] = np.nan
        _write_wav(nan_src, arr, subtype="FLOAT")
        dst_wav = self.tmp_root / "out_clean.wav"
        res = ex._export_single_wav(nan_src, dst_wav, True, -23.0, -1.0)
        self.assertTrue(res["processed"])
        out_audio, _ = sf.read(str(dst_wav))
        self.assertTrue(np.all(np.isfinite(out_audio)))

    def test_ai_advisor_zero_score_and_limiter(self) -> None:
        import ai_advisor as ai

        importlib.reload(ai)
        idx, score, conf = ai._top_score_level({"score": 0.0, "confidence": 0.0, "probabilities": {"0": 0.9}}, default_idx=2)
        self.assertEqual(idx, 0)
        self.assertEqual(score, 0.0)
        self.assertEqual(conf, 0.0)

        parsed = ai._extract_json_object('前文 {ignore} 结果：\n```json\n{"ok": true, "v": 1}\n```\n尾部')
        self.assertEqual(parsed, {"ok": True, "v": 1})

        with self.assertRaises(ValueError):
            ai._invoke_multimodal_json({"api_key": "dummy", "protocol": "unknown_proto"}, "hi")

        # RPD in-flight enforcement
        limiter = ai._DecisionsRateLimiter()
        rid1 = limiter.acquire("m-test", est_tokens=10, rpd_limit=1)
        with self.assertRaises(ai.QuotaLimitReachedError):
            limiter.acquire("m-test", est_tokens=10, rpd_limit=1)
        limiter.release("m-test", rid1)

    def test_external_scorer_and_launcher(self) -> None:
        import external_scorer as es
        import launcher

        importlib.reload(es)
        with self.assertRaises(ValueError):
            es._invoke_http_batch({"endpoint_url": "http://169.254.169.254/latest"}, {"ping": True})

        with self.assertRaises(RuntimeError):
            es._parse_cli_json("not json")
        obj = es._parse_cli_json('log line\n{\n  "ok": true,\n  "results": {}\n}\n')
        self.assertTrue(obj["ok"])

        self.assertEqual(launcher._client_host("0.0.0.0"), "127.0.0.1")
        self.assertEqual(launcher._client_host("::"), "::1")

        # Subprocess ping of --run-example-scorer via launcher.py
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "launcher.py"), "--run-example-scorer"],
            input=json.dumps({"task_id": "__ping__", "ping": True, "clips": []}),
            text=True,
            capture_output=True,
            encoding="utf-8",
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["ok"])

    def test_app_security_middleware_and_wallpaper(self) -> None:
        from fastapi.testclient import TestClient
        import app as app_mod

        importlib.reload(app_mod)
        client = TestClient(app_mod.app, base_url="http://127.0.0.1:8000")

        # DNS Rebinding Host check
        r_bad_host = client.get("/api/tasks", headers={"Host": "evil.attacker.com:8000"})
        self.assertEqual(r_bad_host.status_code, 403)

        # Cross-site POST check
        r_cross = client.post(
            "/api/ai/quota/reset_daily",
            headers={"Host": "127.0.0.1:8000", "Origin": "https://evil.com"},
        )
        self.assertEqual(r_cross.status_code, 403)

        r_sfs = client.post(
            "/api/ai/quota/reset_daily",
            headers={"Host": "127.0.0.1:8000", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(r_sfs.status_code, 403)

        # Wallpaper arbitrary file read blocked
        secret_img = self.tmp_root / "secret.png"
        secret_img.write_bytes(b"\x89PNG\r\n\x1a\n")
        r_wp = client.get(f"/api/ui/wallpaper?path={secret_img}", headers={"Host": "127.0.0.1:8000"})
        self.assertEqual(r_wp.status_code, 403)

        # Same-origin valid request works
        r_ok = client.get("/api/tasks", headers={"Host": "127.0.0.1:8000"})
        self.assertEqual(r_ok.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
