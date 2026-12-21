"""CPU-only batch verification for `litmus-tilescale-002` (Refs #2507, #281)."""
import ast
from hashlib import sha256
import inspect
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
BATCH_001 = ROOT / "experiments/interp_gpu/batches/litmus-tilescale-001"
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.litmus.tilelang import table, tilescale_kernels  # noqa: E402
from experiments.interp_gpu.litmus.tilelang.test_litmus_tilelang import (  # noqa: E402
    SHA,
    _build_dist_bundle,
)
from gpurun import dist as gpurun_dist, env as gpurun_env, platform_facts, run as gpurun_run  # noqa: E402

request_fn = gpurun_run.load_entry("harness.py::request", HERE)

# Exact SHA-256 digests of `inspect.getsource(...)` for every non-TS-09 builder
# in `litmus-tilescale-001` (`fork/main`), asserting byte-identical preservation.
NON_TS09_KERNEL_SOURCE_SHA256 = {
    "build_ts01": "92a4983fc1cdbbda3402598b31f62642cd35e3873e58c60356ae957f32bb80e5",
    "build_ts02": "d88dfe6ed92da62e76e6102fc9ee62caa67b7f3761433e646856d2d869fbf0db",
    "build_ts03": "be393f81e9acf8d5b52a8e6c1e96718bb4602cc5d60d4854caef248f6c04b10f",
    "build_ts04": "be623e793120720e0370bf9328c992ff209789ebab98290f01552fbf9ef83fbe",
    "build_ts05": "ec92eb641ac04fbaa2a4255e78f48211c61e7be7946f1312b525921134fe314e",
    "build_ts06": "b7097f180210223def8d5416725668e0329422c35b11e693dec16ed7f45482ed",
    "build_ts07": "32e418fd7e55571adc971e179f633635d6952281dc0444c107765b21ef115508",
    "build_ts08": "8f1e694f33fc406c6c418b5c64ddef01d8b4f5aae785064a15444bec3dd5ff74",
    "build_ts08_relaxed_load": "00abe1481d4096531cd6471a036f594f97a2d9300b2a3ebdaac4351551e7ed8f",
    "build_ts10": "7de4c8d8dc87bee8c8c4a0df42b5515592000401755349bc7a607cf8ca99da77",
}
TS09_OLD_SOURCE_SHA256 = "430273e2e05609e494e33f65fe9a75cdce4faa16167baf607b30d76d9a934b0e"


class TestLitmusTileScale002Batch(unittest.TestCase):
    def test_batch_json_matches_generator_and_gpurun_dist_launcher(self):
        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded, request_fn(ROOT))
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["batch_id"], "litmus-tilescale-002")
        self.assertEqual(loaded["supersedes"], "litmus-tilescale-001")
        self.assertEqual(loaded["mode"], "dist")
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "tilescale"})
        self.assertEqual(loaded["timeout_s"], 1800)

        expected_ids = [r.row_id for r in table.load_frontend_table("tilescale", ROOT).values() if r.batch_runnable]
        self.assertEqual([t["id"] for t in loaded["tests"]], expected_ids)
        self.assertNotIn("TS-03", expected_ids)
        self.assertEqual([d["id"] for d in loaded["deferred"]], ["TS-03"])
        self.assertEqual(loaded["deferred"][0]["status"], "deferred")
        gpurun_dist.check_request(loaded)

        notes_text = "\n".join(loaded["notes"])
        self.assertIn("Exclusive pair: no", notes_text)
        self.assertIn("TS-01", notes_text)
        self.assertIn("TS-04", notes_text)
        self.assertIn("TS-07", notes_text)
        self.assertIn("TS-09", notes_text)

        for test in loaded["tests"]:
            self.assertEqual(test["timeout_s"], 300, test["id"])
            self.assertEqual(
                test["entry"],
                "experiments/interp_gpu/batches/litmus-tilescale-002/harness.py::run",
            )
            cmd = gpurun_dist.LAUNCHERS[test["launcher"]](test, Path("work"))
            self.assertTrue(cmd[1].endswith("tilescale-mutants-001/launcher.py"), cmd)
            cites_a8 = platform_facts.test_cites_a8(loaded, test)
            self.assertEqual(cites_a8, test["id"] in ("TS-01", "TS-07", "TS-09"), test["id"])

        valid_env = {
            "gpus": [{"name": "H800", "sm": 90}, {"name": "H800", "sm": 90}],
            "nodes": 1,
            "versions": {"tilelang": "0.0.2+cuda.git71e71457"},
        }
        self.assertEqual(gpurun_env.mismatches(loaded["requires"], valid_env), [])

    def test_non_ts09_rows_and_kernels_are_byte_identical_to_001(self):
        # 1. Every non-TS-09 kernel builder matches the exact byte SHA-256 from litmus-tilescale-001.
        for fn_name, expected_sha in NON_TS09_KERNEL_SOURCE_SHA256.items():
            fn = getattr(tilescale_kernels, fn_name)
            actual_sha = sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"{fn_name} drifted from litmus-tilescale-001")

        # Confirm TS-09 itself actually changed from the broken -001 builder.
        ts09_sha = sha256(inspect.getsource(tilescale_kernels.build_ts09).encode("utf-8")).hexdigest()
        self.assertNotEqual(ts09_sha, TS09_OLD_SOURCE_SHA256)

        # 2. Every non-TS-09 test spec and deferred entry in batch.json matches -001 identically
        # (differing only in `entry` path and explicit per-test `timeout_s`).
        b1 = gpurun_run.load_batch(BATCH_001)
        b2 = gpurun_run.load_batch(HERE)
        self.assertEqual(b2["deferred"], b1["deferred"])
        self.assertEqual(b2["requires"], b1["requires"])

        t1_by_id = {t["id"]: t for t in b1["tests"]}
        t2_by_id = {t["id"]: t for t in b2["tests"]}
        self.assertEqual(list(t2_by_id), list(t1_by_id))
        for row_id in ("TS-01", "TS-02", "TS-04", "TS-05", "TS-06", "TS-07", "TS-08", "TS-10"):
            left = {k: v for k, v in t1_by_id[row_id].items() if k not in ("entry", "timeout_s")}
            right = {k: v for k, v in t2_by_id[row_id].items() if k not in ("entry", "timeout_s")}
            self.assertEqual(right, left, f"{row_id} batch spec drifted from litmus-tilescale-001")

        # 3. modules.json is byte-identical to litmus-tilescale-001 and tilescale-mutants-001.
        ours_bytes = (HERE / "modules.json").read_bytes()
        ref_001_bytes = (BATCH_001 / "modules.json").read_bytes()
        ref_mut_bytes = (ROOT / "experiments/interp_gpu/batches/tilescale-mutants-001/modules.json").read_bytes()
        self.assertEqual(ours_bytes, ref_001_bytes)
        self.assertEqual(ours_bytes, ref_mut_bytes)
        self.assertEqual(len(json.loads(ours_bytes.decode("utf-8"))), 15)

    def test_ts09_uses_tilescale_71e7145_atom_add_without_dst_pe_and_return_peers(self):
        # AST check on build_ts09: exactly 2 T.atom_add calls with scope="sys", sem="acq_rel",
        # zero dst_pe keyword arguments, and zero T.atomic_add calls.
        tree = ast.parse(inspect.getsource(tilescale_kernels.build_ts09))
        atom_add_calls = []
        atomic_add_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "atom_add":
                    atom_add_calls.append(node)
                elif node.func.attr == "atomic_add":
                    atomic_add_calls.append(node)
        self.assertEqual(len(atom_add_calls), 2)
        self.assertEqual(atomic_add_calls, [])
        deltas = []
        for call in atom_add_calls:
            kw_names = [kw.arg for kw in call.keywords]
            self.assertNotIn("dst_pe", kw_names)
            kw_map = {kw.arg: kw.value.value for kw in call.keywords if isinstance(kw.value, ast.Constant)}
            self.assertEqual(kw_map, {"scope": "sys", "sem": "acq_rel"})
            self.assertIsInstance(call.args[1], ast.Constant)
            deltas.append(call.args[1].value)
        self.assertEqual(sorted(deltas), [3, 7])

        # Mocked execution of TS-09 on both ranks verifies return_peers=True and acc_peers[1] targeting.
        loaded = gpurun_run.load_batch(HERE)
        ts09_test = next(t for t in loaded["tests"] if t["id"] == "TS-09")
        entry = gpurun_run.load_entry(ts09_test["entry"], ROOT)
        pins = json.loads((HERE / "modules.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp) / "pinned.py"
            dummy.write_text("# pinned tilescale module\n", encoding="utf-8")
            dummy_sha = sha256(dummy.read_bytes()).hexdigest()
            custom_pins = Path(tmp) / "modules.json"
            custom_pins.write_text(json.dumps({k: dummy_sha for k in pins}), encoding="utf-8")

            for rank in (0, 1):
                mods = {}
                for name in pins:
                    m = types.ModuleType(name)
                    m.__file__ = str(dummy)
                    mods[name] = m
                mods["tilelang.language"].prim_func = lambda fn: fn
                mods["tilelang.language"].Tensor = MagicMock()
                compiled = MagicMock()
                mods["tilelang"].compile = MagicMock(return_value=compiled)
                allocator = MagicMock()
                mods["tilelang"].get_allocator = MagicMock(return_value=allocator)
                peer0, peer1 = MagicMock(name="peer0"), MagicMock(name="peer1")
                mods["tilelang"].tensor = MagicMock(return_value=[peer0, peer1])
                mods["tilelang.distributed.host"].init_dist = MagicMock(
                    return_value=(rank, 2, "group")
                )

                torch_mod, dist_mod = MagicMock(), MagicMock()
                out_buf, cnt_buf = MagicMock(), MagicMock()
                launch = dict(ts09_test["launch"], trials=2)

                with patch.dict(
                    sys.modules,
                    {"torch": torch_mod, "torch.distributed": dist_mod, **mods},
                ):
                    with patch.object(
                        sys.modules["experiments.interp_gpu.litmus.tilelang.harness"],
                        "load_tilescale_runtime",
                        side_effect=lambda modules_json=None: (
                            mods["tilelang"],
                            mods["tilelang.language"],
                            mods["tilelang.distributed.host"],
                        ),
                    ):
                        entry(rank, 2, {}, {"outcomes": out_buf, "meta_counts": cnt_buf}, launch)

                mods["tilelang"].tensor.assert_called_once_with(
                    (1,), torch_mod.uint32, allocator=allocator, return_peers=True
                )
                self.assertEqual(compiled.call_count, 2)
                for call_args in compiled.call_args_list:
                    self.assertEqual(call_args.args, (peer1,))
                if rank == 0:
                    self.assertEqual(peer0.view.return_value.fill_.call_count, 2)
                    peer1.view.return_value.fill_.assert_not_called()
                    cnt_buf.copy_.assert_not_called()
                else:
                    self.assertEqual(peer1.view.return_value.fill_.call_count, 2)
                    peer0.view.return_value.fill_.assert_not_called()
                    cnt_buf.copy_.assert_called_once()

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

    def test_batch_judge_cli_pass_finding_a8_dl03_and_wrong_batch_id(self):
        def run_judge(bundle_dir: Path, fmt: str = "markdown"):
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "judge.py"),
                    str(bundle_dir),
                    "--request-commit",
                    SHA,
                    "--format",
                    fmt,
                ],
                capture_output=True,
                text=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Valid litmus-tilescale-002 bundle passes (exit 0).
            bundle = Path(tmp) / "ok"
            _build_dist_bundle(bundle, batch_dir=HERE)
            ok = run_judge(bundle, fmt="markdown")
            self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)
            self.assertIn("| TS-09 | `R(A1 c, A8)` | {12} | 12 × 96 | PASS |", ok.stdout)
            self.assertIn("TS-03", ok.stdout)
            self.assertIn("deferred", ok.stdout)

            # 2. Disallowed lost update (5) on TS-09 -> MODEL_FINDING (exit 1).
            finding = Path(tmp) / "finding"
            sentinel = -2147483648
            good_rep = ([sentinel] * 32, [12] * 32)
            bad_rep = ([sentinel] * 32, [12] * 31 + [5])
            _build_dist_bundle(finding, batch_dir=HERE, overrides={"TS-09": [good_rep, bad_rep, good_rep]})
            res_find = run_judge(finding, fmt="json")
            self.assertEqual(res_find.returncode, 1, res_find.stderr + res_find.stdout)
            doc = json.loads(res_find.stdout)
            self.assertEqual(doc["batch_id"], "litmus-tilescale-002")
            self.assertEqual(doc["model_findings"], ["TS-09"])
            self.assertEqual(doc["rows"]["TS-09"]["unexpected"], ["5"])

            # 3. Passing a litmus-tilescale-001 bundle to -002 judge -> exit 2 (batch_id mismatch).
            old_bundle = Path(tmp) / "old_001"
            _build_dist_bundle(old_bundle, batch_dir=BATCH_001)
            res_old = run_judge(old_bundle)
            self.assertEqual(res_old.returncode, 2)
            self.assertIn("batch_id", res_old.stderr)

            # 4. A8 P-ATOM false -> exit 2.
            bad_a8 = Path(tmp) / "bad_a8"
            _build_dist_bundle(bad_a8, batch_dir=HERE, p2p_atomic={"0->1": False, "1->0": True})
            res_a8 = run_judge(bad_a8)
            self.assertEqual(res_a8.returncode, 2)
            self.assertIn("A8", res_a8.stderr)

            # 5. Missing NVLink -> exit 2.
            bad_nv = Path(tmp) / "bad_nv"
            _build_dist_bundle(bad_nv, batch_dir=HERE, nvlink={"0->1": 0, "1->0": 8})
            res_nv = run_judge(bad_nv)
            self.assertEqual(res_nv.returncode, 2)

            # 6. Missing DL-03 platform facts -> exit 2.
            bad_dl03 = Path(tmp) / "bad_dl03"
            _build_dist_bundle(bad_dl03, batch_dir=HERE)
            meta_p = bad_dl03 / "TS-09/meta.json"
            meta_doc = json.loads(meta_p.read_text(encoding="utf-8"))
            meta_doc.pop("platform")
            meta_p.write_text(json.dumps(meta_doc), encoding="utf-8")
            res_dl03 = run_judge(bad_dl03)
            self.assertEqual(res_dl03.returncode, 2)


if __name__ == "__main__":
    unittest.main()
