"""CPU-only batch verification for `litmus-tilescale-001` (Refs #281)."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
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
    _build_dist_bundle,
)
from gpurun import dist as gpurun_dist, env as gpurun_env, platform_facts, run as gpurun_run  # noqa: E402

request_fn = gpurun_run.load_entry("harness.py::request", HERE)


class TestLitmusTileScale001Batch(unittest.TestCase):
    def test_batch_json_matches_generator_and_gpurun_dist_launcher(self):
        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded, request_fn(ROOT))
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["batch_id"], "litmus-tilescale-001")
        self.assertEqual(loaded["mode"], "dist")
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "tilescale"})

        expected_ids = [r.row_id for r in table.load_frontend_table("tilescale", ROOT).values() if r.batch_runnable]
        self.assertEqual([t["id"] for t in loaded["tests"]], expected_ids)
        self.assertNotIn("TS-03", expected_ids)
        self.assertEqual([d["id"] for d in loaded["deferred"]], ["TS-03"])
        self.assertEqual(loaded["deferred"][0]["status"], "deferred")
        gpurun_dist.check_request(loaded)

        # Verify every test passes gpurun's tilescale-a07 launcher pin check and A8 metadata.
        for test in loaded["tests"]:
            cmd = gpurun_dist.LAUNCHERS[test["launcher"]](test, Path("work"))
            self.assertTrue(cmd[1].endswith("tilescale-mutants-001/launcher.py"), cmd)
            cites_a8 = platform_facts.test_cites_a8(loaded, test)
            self.assertEqual(cites_a8, test["id"] in ("TS-01", "TS-07", "TS-09"), test["id"])

        valid_env = {
            "gpus": [{"name": "H800", "sm": 90}, {"name": "H800", "sm": 90}],
            "nodes": 1,
            "versions": {"tilelang": "0.1.6+git71e7145"},
        }
        self.assertEqual(gpurun_env.mismatches(loaded["requires"], valid_env), [])

    def test_modules_json_matches_tilescale_71e7145_pins(self):
        ours = json.loads((HERE / "modules.json").read_text(encoding="utf-8"))
        ref = json.loads(
            (ROOT / "experiments/interp_gpu/batches/tilescale-mutants-001/modules.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(ours, ref)
        self.assertEqual(len(ours), 15)

    def test_entry_loads_via_gpurun_and_rejects_tampered_module(self):
        loaded = gpurun_run.load_batch(HERE)
        test = loaded["tests"][0]
        entry = gpurun_run.load_entry(test["entry"], ROOT)
        pins = json.loads((HERE / "modules.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.py"
            bad.write_text("# wrong digest\n", encoding="utf-8")
            mods = {}
            for name in pins:
                m = types.ModuleType(name)
                m.__file__ = str(bad)
                mods[name] = m
            mods["tilelang.distributed.host"].init_dist = MagicMock()
            with patch.dict(
                sys.modules,
                {"torch": MagicMock(), "torch.distributed": MagicMock(), **mods},
            ):
                with self.assertRaisesRegex(ValueError, "differs from TileScale"):
                    entry(0, 2, {}, {"outcomes": MagicMock(), "meta_counts": MagicMock()}, test["launch"])
            mods["tilelang.distributed.host"].init_dist.assert_not_called()

    def test_batch_judge_cli_pass_and_a8_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "ok"
            _build_dist_bundle(bundle)
            ok = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(bundle), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)
            self.assertIn("TS-03", ok.stdout)
            self.assertIn("deferred", ok.stdout)

            bad_a8 = Path(tmp) / "bad_a8"
            _build_dist_bundle(bad_a8, p2p_atomic={"0->1": False, "1->0": True})
            res = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(bad_a8), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("A8", res.stderr)


if __name__ == "__main__":
    unittest.main()
