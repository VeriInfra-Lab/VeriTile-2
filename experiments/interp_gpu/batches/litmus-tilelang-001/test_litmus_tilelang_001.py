"""CPU-only batch verification for `litmus-tilelang-001` (Refs #281)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.litmus.tilelang import table  # noqa: E402
from experiments.interp_gpu.litmus.tilelang.test_litmus_tilelang import (  # noqa: E402
    SHA,
    _build_compare_bundle,
    _make_fake_tilelang_language,
)
from gpurun import env as gpurun_env, run as gpurun_run  # noqa: E402

request_fn = gpurun_run.load_entry("harness.py::request", HERE)


class TestLitmusTileLang001Batch(unittest.TestCase):
    def test_batch_json_matches_generator_and_gpurun_schema(self):
        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded, request_fn(ROOT))
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["batch_id"], "litmus-tilelang-001")
        self.assertEqual(loaded["mode"], "compare")
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang"})
        self.assertEqual([t["id"] for t in loaded["tests"]], list(table.EXPECTED_TILELANG_IDS))

        valid_env = {
            "gpus": [{"name": "H800", "sm": 90}],
            "nodes": 1,
            "versions": {"tilelang": "0.1.6+git35850c0"},
        }
        self.assertEqual(gpurun_env.mismatches(loaded["requires"], valid_env), [])
        wrong_env = {
            "gpus": [{"name": "H800", "sm": 90}],
            "nodes": 1,
            "versions": {"tilelang": "0.1.6+git71e7145"},
        }
        self.assertTrue(gpurun_env.mismatches(loaded["requires"], wrong_env))

    def test_entry_loads_via_gpurun_and_runs_mocked(self):
        loaded = gpurun_run.load_batch(HERE)
        test = loaded["tests"][0]
        entry = gpurun_run.load_entry(test["entry"], ROOT)
        torch_mod, tl_mod = MagicMock(), MagicMock()
        lang_mod = _make_fake_tilelang_language()
        with patch.dict(
            sys.modules,
            {"torch": torch_mod, "tilelang": tl_mod, "tilelang.language": lang_mod},
        ):
            entry(
                {},
                {"outcomes": MagicMock(), "meta_counts": MagicMock()},
                dict(test["launch"], trials=2),
            )
        tl_mod.compile.assert_called_once()
        self.assertEqual(tl_mod.compile.return_value.call_count, 2)

    def test_batch_judge_cli_pass_and_finding(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "ok"
            _build_compare_bundle(bundle)
            ok = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(bundle), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)
            self.assertIn("TL-10", ok.stdout)

            bad = Path(tmp) / "finding"
            _build_compare_bundle(bad, overrides={"TL-08": [(12,)] * 63 + [(5,)]})
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "judge.py"),
                    str(bad),
                    "--request-commit",
                    SHA,
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 1, res.stderr + res.stdout)
            self.assertEqual(json.loads(res.stdout)["model_findings"], ["TL-08"])


if __name__ == "__main__":
    unittest.main()
