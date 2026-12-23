"""CPU-only unit tests for `tilelang-l71-fused-layernorm-002` (Issues #2585, #2710)."""
from __future__ import annotations

import ast
from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load("test_l71_ln002_runner", HERE / "runner.py")
JUDGE = _load("test_l71_ln002_judge", HERE / "judge.py")
HELPERS = _load("test_l71_helpers_for_002", HERE.parent / "tilelang-examples-l71-triton-001" / "l71_test_helpers.py")
TRITON_DIR = HERE.parent / "tilelang-examples-l71-triton-001"
PREV_DIR = HERE.parent / "tilelang-l71-fused-layernorm-001"
CASES = RUNNER.CASES

SHA_TL = "b" * 40
SHA_TR = "a" * 40


def _build_synthetic_triton_bundle(raw: Path, batch: dict, request_commit: str, pos_value: float = 123.5) -> None:
    from gpurun.bundle import write_json

    statuses = {}
    for test in batch["tests"]:
        tid = test["id"]
        statuses[tid] = "ok"
        test_dir = raw / tid
        test_dir.mkdir(parents=True)
        meta = {
            "status": "ok",
            "inputs": {
                inp["name"]: {"match": True, "sha256": inp["sha256"], "expected_sha256": inp["sha256"]}
                for inp in test["inputs"]
            },
            "outputs": {},
            "repeats": 1,
            "platform": {
                "devices": [0],
                "cudaDevP2PAttrNativeAtomicSupported": {},
                "nvlink": {},
                "nvshmem_transport": None,
            },
        }
        if "compile_options" in test["launch"]:
            meta["compile_options"] = test["launch"]["compile_options"]
        val = pos_value if tid == "fused_layernorm/two_pass_layernorm/normal" else 1.5
        for out_spec in test["outputs"]:
            name = out_spec["name"]
            for kind in ("out", "ref"):
                rel = f"{kind}/{name}.tensor"
                (test_dir / kind).mkdir(exist_ok=True)
                t = tensorfile.Tensor(
                    out_spec["dtype"],
                    tuple(out_spec["shape"]),
                    HELPERS.pack_constant(out_spec["dtype"], out_spec["shape"], val),
                )
                meta["outputs"][rel] = tensorfile.write(test_dir / rel, t)
        write_json(test_dir / "meta.json", meta)
    write_json(
        raw / "manifest.json",
        {
            "batch_id": batch["batch_id"],
            "protocol": 1,
            "mode": "compare",
            "request_commit": request_commit,
            "limits_exceeded": False,
            "env_mismatch": False,
            "tests": statuses,
        },
    )
    write_json(
        raw / "env.json",
        {
            "gpus": [{"index": 0, "sm": 90, "name": "H800"}],
            "nodes": 1,
            "versions": {"triton": CASES.TRITON_PIN},
        },
    )
    (raw / "DONE").write_text("ok\n", encoding="utf-8")


def _extract_jit_functions(py_path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    fns: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Call) and ast.unparse(d.func) == "tilelang.jit"
            for d in node.decorator_list
        ):
            fns[node.name] = node
    return fns


class FusedLayerNorm002BatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.prev_batch = run.load_batch(PREV_DIR)
        cls.triton_batch = run.load_batch(TRITON_DIR)
        cls.tests_by_id = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_supersedes_and_check_cli(self):
        self.assertEqual(self.batch, RUNNER.build_batch())
        self.assertEqual(self.batch["batch_id"], "tilelang-l71-fused-layernorm-002")
        self.assertEqual(self.batch["supersedes"], "tilelang-l71-fused-layernorm-001")
        self.assertEqual(self.batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang"})
        self.assertEqual(self.batch["timeout_s"], self.prev_batch["timeout_s"])
        self.assertEqual(len(self.batch["tests"]), 5)
        self.assertEqual(sum(1 for t in self.batch["tests"] if t["launch"]["control_kind"] == "negative"), 1)
        proc = subprocess.run([sys.executable, "-B", str(HERE / "runner.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for test in self.batch["tests"]:
            self.assertEqual(test["launch"]["compile_options"], {"tl.enable_fast_math": False})
            for inp in test["inputs"]:
                self.assertEqual(inp["sha256"], gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]).sha256())

    def test_inputs_outputs_and_controls_unchanged_from_001_and_triton(self):
        self.assertEqual([t["id"] for t in self.batch["tests"]], [t["id"] for t in self.prev_batch["tests"]])
        prev_by_id = {t["id"]: t for t in self.prev_batch["tests"]}
        tr_by_id = {t["id"]: t for t in self.triton_batch["tests"]}
        for test in self.batch["tests"]:
            prev = prev_by_id[test["id"]]
            self.assertEqual(test["inputs"], prev["inputs"])
            self.assertEqual(test["outputs"], prev["outputs"])
            self.assertEqual(test["repeats"], prev["repeats"])
            for key in ("case_id", "family", "op", "control_kind", "compile_options", "m", "n", "s", "eps"):
                self.assertEqual(test["launch"][key], prev["launch"][key])
            if test["launch"]["control_kind"] != "negative":
                self.assertEqual(test["inputs"], tr_by_id[test["id"]]["inputs"])
                self.assertEqual(test["outputs"], tr_by_id[test["id"]]["outputs"])
            else:
                tr_pos = tr_by_id["fused_layernorm/two_pass_layernorm/normal"]
                self.assertEqual(test["inputs"], tr_pos["inputs"])
                self.assertEqual(test["outputs"], tr_pos["outputs"])

    def test_kernels_depart_solely_at_rstd_rsqrt(self):
        orig_path = ROOT / "bench/tilelang/examples/fused_layernorm/kernels.py"
        new_path = HERE / "kernels.py"
        orig_fns = _extract_jit_functions(orig_path)
        new_fns = _extract_jit_functions(new_path)
        self.assertEqual(list(new_fns.keys()), ["two_pass_layernorm", "fused_layernorm", "layernorm_no_beta"])
        self.assertEqual(list(orig_fns.keys()), list(new_fns.keys()))

        unparsed_all = "\n".join(ast.unparse(fn) for fn in new_fns.values())
        self.assertEqual(unparsed_all.count("rstd = T.rsqrt(var + Eps[0])"), 3)
        self.assertNotIn("** 0.5", unparsed_all)

        for name in orig_fns:
            orig_unparsed = ast.unparse(orig_fns[name])
            new_unparsed = ast.unparse(new_fns[name])
            self.assertNotEqual(orig_unparsed, new_unparsed)
            rewritten = orig_unparsed.replace("rstd = 1.0 / (var + Eps[0]) ** 0.5", "rstd = T.rsqrt(var + Eps[0])")
            self.assertEqual(rewritten, new_unparsed, f"{name} departed outside the rstd line")

    def test_source_pin_and_launch_validation(self):
        self.assertTrue(RUNNER.verify_pinned_source().is_file())
        with self.assertRaisesRegex(ValueError, "source_sha256 mismatch"):
            RUNNER.verify_pinned_source("0" * 64)
        sample = self.tests_by_id["fused_layernorm/two_pass_layernorm/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "does not belong to family"):
            RUNNER.run({}, {}, {"case_id": "flat_vector_add/flat_vector_add/normal"})

    def test_all_5_cases_execute_on_cpu_stubs_and_compile_error_tagging(self):
        for test in self.batch["tests"]:
            spec = CASES.CASE_BY_ID[test["id"]]
            compile_calls, invoke_calls = [], []
            fake = HELPERS.make_fake_tilelang_modules(compile_calls, invoke_calls)
            inputs = {i["name"]: HELPERS.FakeTensor(i["shape"], "float32") for i in test["inputs"]}
            outputs = {o["name"]: HELPERS.FakeTensor(o["shape"], "bfloat16") for o in test["outputs"]}
            refs = {o["name"]: HELPERS.FakeTensor(o["shape"], "bfloat16") for o in test["outputs"]}
            with self.subTest(case=test["id"]), patch.dict(sys.modules, fake):
                RUNNER.run(inputs, outputs, test["launch"])
                RUNNER.reference(inputs, refs, test["launch"])
            self.assertEqual(compile_calls[0][0], spec["op"])
            self.assertEqual(compile_calls[0][2], {"tl.enable_fast_math": False})
            self.assertIsNotNone(outputs["out"].copied_from)
            self.assertIsNotNone(refs["out"].copied_from)

        test = self.tests_by_id["fused_layernorm/fused_layernorm/normal"]
        fake = HELPERS.make_fake_tilelang_modules([], [], fail_compile_for="fused_layernorm")
        inputs = {i["name"]: HELPERS.FakeTensor(i["shape"], "float32") for i in test["inputs"]}
        outputs = {"out": HELPERS.FakeTensor((4, 64), "bfloat16")}
        with patch.dict(sys.modules, fake), redirect_stderr(io.StringIO()) as err:
            code = run.child_main(None, lambda _: RUNNER.run(inputs, outputs, test["launch"]))
        self.assertEqual(code, run.COMPILE_ERROR_EXIT)
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, err.getvalue())

    def test_lean_check_witness_and_real_negative_disagreement(self):
        numeric_torch = HELPERS.make_numeric_torch()
        with patch.dict(sys.modules, {"torch": numeric_torch}):
            ln_spec = {"op": "two_pass_layernorm", "params": {"m": 2, "n": 2, "s": 4, "eps": 3.0}}
            ln_out = HELPERS.NumericTensor([[0.0, 0.0], [0.0, 0.0]], dtype="bfloat16")
            CASES.torch_reference(
                {
                    "x": HELPERS.NumericTensor([[-1.0, 1.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0]], dtype="float32"),
                    "gamma": HELPERS.NumericTensor([2.0, 4.0], (2,), "float32"),
                    "beta": HELPERS.NumericTensor([5.0, -1.0], (2,), "float32"),
                },
                {"out": ln_out},
                ln_spec,
            )
            self.assertEqual(ln_out.tolist(), [[4.0, 1.0], [6.0, -3.0]])
            neg_ln = CASES.negative_expected_values(
                "layernorm_no_beta",
                {"x": [-1.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0], "gamma": [2.0, 4.0], "beta": [5.0, -1.0]},
                ln_spec["params"],
            )
            self.assertEqual(neg_ln["out"][:2], [-1.0, 2.0])

            neg_test = self.tests_by_id["fused_layernorm/layernorm_no_beta/normal"]
            neg_spec = CASES.CASE_BY_ID[neg_test["id"]]
            real_in = {
                inp["name"]: HELPERS.NumericTensor(
                    list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0]),
                    tuple(inp["shape"]),
                    "float32",
                )
                for inp in neg_test["inputs"]
            }
            pos_out = HELPERS.NumericTensor([0.0] * 256, (4, 64), "bfloat16")
            CASES.torch_reference(real_in, {"out": pos_out}, neg_spec)
            pos_tensor = tensorfile.Tensor("bf16", (4, 64), CASES._pack_floats("bf16", pos_out.data))
            neg_tensor = CASES.negative_expected_tensors(neg_test, neg_spec)["out"]
            cmp_row = interp_compare.compare(neg_tensor, pos_tensor, neg_test["outputs"][0]["sentinel"])
            self.assertFalse(cmp_row["passed"])
            self.assertGreater(cmp_row["gate"], 0)

    def test_single_and_cross_frontend_judge_paths(self):
        with TemporaryDirectory() as tmp:
            tl_raw = Path(tmp) / "tl_bundle"
            # Match Triton positive ref (123.5) on two_pass_layernorm/normal so negative cross-FE ref_agreement passes.
            pos_override = {"fused_layernorm/two_pass_layernorm/normal": ("ok", 123.5, 123.5)}
            HELPERS.build_synthetic_tilelang_bundle(
                tl_raw, self.batch, CASES, RUNNER.COMPILE_ERROR_TAG, SHA_TL, overrides=pos_override
            )
            report = JUDGE.judge(tl_raw, SHA_TL)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["batch_id"], "tilelang-l71-fused-layernorm-002")
            self.assertEqual(report["supersedes"], "tilelang-l71-fused-layernorm-001")
            self.assertEqual(report["positive_passed"], 4)
            self.assertEqual(report["negative_disagreed"], 1)
            md = JUDGE.render_markdown(report)
            self.assertIn("Supersedes: `tilelang-l71-fused-layernorm-001`", md)
            self.assertIn("T.rsqrt(var + Eps[0])", md)

            tr_raw = Path(tmp) / "tr_bundle"
            _build_synthetic_triton_bundle(tr_raw, self.triton_batch, SHA_TR)
            xfe = JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
            self.assertTrue(xfe["all_passed"])
            self.assertEqual(xfe["agree_count"], 4)
            self.assertEqual(xfe["expected_disagreement_count"], 1)
            self.assertEqual(xfe["tilelang_batches"][0]["batch_id"], "tilelang-l71-fused-layernorm-002")
            xfe_md = JUDGE.render_markdown(xfe)
            self.assertIn("Supersedes: `tilelang-l71-fused-layernorm-001`", xfe_md)

            bad = Path(tmp) / "bad"
            HELPERS.build_synthetic_tilelang_bundle(
                bad,
                self.batch,
                CASES,
                RUNNER.COMPILE_ERROR_TAG,
                SHA_TL,
                overrides={
                    **pos_override,
                    "fused_layernorm/layernorm_no_beta/normal": ("ok", 123.5, 123.5),
                },
            )
            bad_report = JUDGE.judge(bad, SHA_TL)
            self.assertFalse(bad_report["all_passed"])
            by_id = {r["id"]: r["classification"] for r in bad_report["rows"]}
            self.assertEqual(by_id["fused_layernorm/layernorm_no_beta/normal"], "unexpected_positive_match")

            bad_xfe = JUDGE.judge_cross_frontend(tr_raw, SHA_TR, bad, SHA_TL)
            self.assertFalse(bad_xfe["all_passed"])
            xfe_by_id = {r["id"]: r["classification"] for r in bad_xfe["rows"]}
            self.assertEqual(
                xfe_by_id["fused_layernorm/layernorm_no_beta_vs_two_pass_layernorm/normal"],
                "unexpected_negative_agreement",
            )


if __name__ == "__main__":
    unittest.main()
