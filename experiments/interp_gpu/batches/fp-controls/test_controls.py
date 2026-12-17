"""CPU regression checks for the FP controls and the development judge."""
import ast
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import controls as ctl
import judge
from gpurun import bundle, run
from interp import tensorfile


class Controls(unittest.TestCase):
    def test_request_environments(self):
        self.assertEqual(json.loads(ctl.pinned("batch.json"))["requires"]["env"], "triton")
        for name in (ctl.FUSION, ctl.DOT, ctl.TINY):
            with self.subTest(batch=name):
                self.assertEqual(run.load_batch(ctl.BATCHES / name)["requires"],
                                 {"sm": 90, "gpus": 1, "env": "triton-3.7.1"})

    def test_request_pairs(self):
        base = json.loads(ctl.pinned("batch.json"))["tests"]
        for name, expected, second in ((ctl.FUSION, base, "no-fusion"),
                                       (ctl.DOT, [t for t in base if t["id"] in
                                                  (ctl.SPEC + "/normal", ctl.SPEC + "/boundary")], "ieee")):
            batch = run.load_batch(ctl.BATCHES / name)
            self.assertEqual(batch, ctl.request(name))
            self.assertEqual(len(batch["tests"]), 1012 if name == ctl.FUSION else 4)
            for i, test in enumerate(batch["tests"]):
                original = expected[i // 2]
                mode = second if i % 2 else "default"
                self.assertEqual(test["id"], mode + "/" + original["id"])
                config = test["launch"].copy()
                self.assertEqual(config.pop("control"), mode)
                self.assertEqual(config.pop("compile_options"), ctl.OPTIONS[mode])
                self.assertEqual(config, original["launch"])
                for key in ("inputs", "outputs", "repeats", "frontend"):
                    self.assertEqual(test[key], original[key])
        self.assertEqual(run.load_batch(ctl.BATCHES / ctl.TINY), ctl.request(ctl.TINY))
        entry = run.load_entry(ctl.ENTRY, judge.ROOT)
        with patch.dict(os.environ, TRITON_F32_DEFAULT="ieee"), self.assertRaisesRegex(
                ValueError, "unset TRITON_F32_DEFAULT"):
            entry({}, {}, {})
        with patch.dict(os.environ, TRITON_F32_DEFAULT=""), self.assertRaisesRegex(ValueError, "outside"):
            entry({}, {}, {"spec": "other", "control": "ieee", "compile_options": ctl.OPTIONS["ieee"]})

    def test_only_five_keywords_changed(self):
        src = (judge.ROOT / "bench/tritonbench_g/chunk_bwd_dqkg/chunk_bwd_dqkg.py").read_bytes()
        transformed = ast.parse(ctl.ieee_source(src))
        changed = []
        for node in ast.walk(transformed):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "tl.dot":
                if any(k.arg == "input_precision" for k in node.keywords):
                    self.assertEqual([(k.arg, k.value.value) for k in node.keywords],
                                     [("input_precision", "ieee")])
                    changed.append(node.lineno)
                    node.keywords.clear()
        self.assertEqual(sorted(changed), [74, 75, 76, 89, 90])
        self.assertEqual(ast.dump(transformed), ast.dump(ast.parse(src)))
        with self.assertRaises(ValueError):
            ctl.ieee_source(src.replace(b"tl.dot(", b"tl.other(", 1))

    def test_launch_overrides_old_options(self):
        calls = []

        def kernel(*args, **kw):
            calls.append(kw)
            meta = SimpleNamespace(num_warps=4, num_stages=3, default_dot_input_precision="tf32",
                                   enable_fp_fusion=kw.get("enable_fp_fusion", True))
            return SimpleNamespace(metadata=meta)

        for mode in ("default", "no-fusion", "ieee"):
            wrapped = ctl.Controlled("stage", {(1,): kernel}, mode)
            with redirect_stdout(StringIO()) as log:
                wrapped[(1,)](0, enable_fp_fusion=False, num_warps=4)
            self.assertIn(ctl.PREFIX, log.getvalue())
        self.assertEqual(calls, [{"num_warps": 4}, {"num_warps": 4, "enable_fp_fusion": False},
                                 {"num_warps": 4}])

    def test_judge_on_synthetic_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, refs = Path(tmp) / "result", Path(tmp) / "refs"
            batch = ctl.request(ctl.DOT)
            manifest = dict(mode="compare", protocol=1, batch_id=ctl.DOT, tests={},
                            request_commit="revision", limits_exceeded=[], env_mismatch=[])
            env = {"gpus": [{"name": "H800", "sm": 90}], "versions": {"triton": "3.7.1"}}
            bundle.write_json(raw / "env.json", env)
            (raw / "DONE").touch()
            hashes = {}
            for test in batch["tests"]:
                key = test["id"]
                mode, case = key.split("/", 1)
                line = dict(kernel="chunk_simple_gla_bwd_kernel_dqkg", mode=mode,
                            num_stages=3, num_warps=4, enable_fp_fusion=True,
                            default_dot_input_precision="tf32")
                manifest["tests"][key] = "ok"
                meta = dict(status="ok", compile_options=test["launch"]["compile_options"],
                            platform={"devices": [0], "cudaDevP2PAttrNativeAtomicSupported": {},
                                      "nvlink": {}, "nvshmem_transport": None}, outputs={},
                            inputs={d["name"]: dict(expected_sha256=d["sha256"], sha256=d["sha256"],
                                                    match=True) for d in test["inputs"]})
                (refs / case / "out").mkdir(parents=True, exist_ok=True)
                (raw / key / "out").mkdir(parents=True)
                for d in test["outputs"]:
                    port = d["name"]
                    file = "out/" + port + ".tensor"
                    shape = tuple(d["shape"])
                    zero = bytes(tensorfile.count(shape) * 4)
                    t = tensorfile.Tensor("fp32", shape, zero)
                    hashes.setdefault(case, {})[port] = t.sha256()
                    tensorfile.write(refs / case / file, t)
                    if mode == "default" and port == "dq":
                        t = tensorfile.Tensor("fp32", shape, struct.pack("<f", 1.) + zero[4:])
                    tensorfile.write(raw / key / file, t)
                    meta["outputs"][file] = t.sha256()
                bundle.write_json(raw / key / "meta.json", meta)
                (raw / key / "stdout.log").write_text(ctl.PREFIX + json.dumps(line))
            bundle.write_json(raw / "manifest.json", manifest)
            original = ctl.pinned
            with patch.object(ctl, "pinned", lambda f: json.dumps(hashes) if f == "references.json" else original(f)):
                def check():
                    return judge.judge(ctl.DOT, raw, refs, "revision")

                bundle.write_json(raw / "env.json", dict(env, versions={"triton": "3.5.1"}))
                with self.assertRaisesRegex(ValueError, "incompatible environment"):
                    check()
                bundle.write_json(raw / "env.json", env)
                result = check()
                self.assertFalse(result["passed"])
                self.assertEqual(result["per_setting"]["default"]["mismatches"], 2)
                self.assertEqual(result["per_setting"]["default"]["failed_cells"], 2)
                self.assertEqual(result["per_setting"]["ieee"]["mismatches"], 0)
                folder = raw / key
                for field in ("platform", "compile_options", "inputs", "outputs"):
                    bundle.write_json(folder / "meta.json", dict(meta, **{field: {}}))
                    with self.assertRaises(ValueError, msg=field):
                        check()
                bundle.write_json(folder / "meta.json", meta)
                for change in ({"enable_fp_fusion": False}, {"mode": "default"},
                               {"num_warps": 8}, {"default_dot_input_precision": "ieee"}):
                    (folder / "stdout.log").write_text(ctl.PREFIX + json.dumps(dict(line, **change)))
                    with self.assertRaises(ValueError):
                        check()
                # A compilation failure has no tensor or completed stage.
                # It must not dilute the number of numerical failures.
                for path in (folder / "out").glob("*.tensor"):
                    path.unlink()
                manifest["tests"][key] = "compile_error"
                bundle.write_json(raw / "manifest.json", manifest)
                bundle.write_json(folder / "meta.json", dict(meta, status="compile_error", outputs={}))
                failed = check()
                self.assertFalse(failed["passed"])
                self.assertEqual(failed["per_setting"]["default"], result["per_setting"]["default"])
                self.assertEqual(failed["per_setting"]["ieee"]["unavailable"], 1)
                self.assertEqual(failed["per_setting"]["ieee"]["mismatches"], 0)
                self.assertEqual(failed["failures"][key], {"status": "compile_error"})
