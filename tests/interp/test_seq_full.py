"""CPU controls for the seq-full-001 request. No GPU imports or kernel execution."""
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/interp_gpu/batches/seq-full-001"
sys.path.insert(0, str(HERE))
import judge
import launch
import matrix
import source_rounded_residual
from gpurun import run
from interp import tensorfile
from launch import extra


class SequentialBatch(unittest.TestCase):
    def test_inventory_and_regeneration(self):
        specs = {p.relative_to(launch.SPECS).with_suffix("").as_posix()
                 for p in launch.SPECS.glob("*/**/*.json")}
        self.assertEqual(specs, set(matrix.BINDINGS))
        hashes = json.loads((HERE / "references.json").read_text())
        tests, all_ids = [], set()
        for key, review in matrix.BINDINGS.items():
            with self.subTest(key=key):
                self.assertTrue(review["why"] and review["tail"])
                self.assertEqual(review["gpu_cases"], matrix.cases(key, review) if review["bound"] else [])
                values = set()
                for case in matrix.cases(key, review):
                    spec, t, tensors = matrix.plan(key, review, case)
                    self.assertEqual(set(hashes[t["id"]]), {d["name"] for d in spec["output_buffers"]})
                    self.assertEqual(set(t["launch"]["initial"]), set(review["fixed"]))
                    all_ids.add(t["id"])
                    values.add((t["launch"].get("philox_seed"), tuple(x.sha256() for x in tensors.values())))
                    if review["bound"]:
                        tests.append(t)
                self.assertEqual(len(values), len(matrix.cases(key, review)))
                if not review["bound"]:
                    with self.assertRaises(ValueError):
                        launch.binding(key)
                    continue
                spec, path, names, data = launch.binding(key)
                tree = launch.definitions(path, data, names)
                compile(tree, str(path), "exec")
                fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
                self.assertLessEqual(set(names), fns.keys())
                self.assertTrue(all(isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Assign))
                                    for n in tree.body))
                if len(names) == 1 and not key.endswith("DispatchScalar") and "spinning_lock" not in key:
                    args = launch.arguments(key, spec, {a["buffer"]: None for a in spec["arguments"]
                                                       if "buffer" in a}, t["launch"])
                    self.assertEqual(set(args), {a.arg for a in fns[names[0]].args.args})
        self.assertEqual(set(hashes), all_ids)
        self.assertEqual(matrix.batch(tests), run.load_batch(HERE))
        self.assertEqual((len(specs), len(hashes), len(tests)), (225, 667, 506))

    def test_guards(self):
        entry = run.load_entry(matrix.ENTRY, ROOT)
        key = "B2/index_select_cat"
        _, test, _ = matrix.plan(key, matrix.BINDINGS[key], "normal")
        bad = copy.deepcopy(test)
        bad["inputs"][0]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run.run_test(bad, 1, Path(tmp), ROOT)["status"], "input_mismatch")
        with patch.dict(sys.modules, torch=SimpleNamespace()):
            with self.assertRaisesRegex(ValueError, "initial buffer set"):
                entry({"index_ptr": object()}, {}, {"spec": key, "initial": {}})
        for field in ("source_sha256", "spec_sha256"):
            with patch.dict(matrix.BINDINGS[key], {field: "0" * 64}):
                with self.assertRaisesRegex(ValueError, "changed"):
                    launch.binding(key)

    def test_bool_shadow_and_in_place(self):
        class Buffer:
            def __init__(self, desc):
                self.shape = desc["shape"]
                self.dtype = run.TORCH_NAMES[desc["dtype"]]
                self.source = None

            def is_contiguous(self):
                return True

            def view(self, dtype):
                return self, dtype

            def copy_(self, source):
                self.source = source

        class Capture:
            def __getitem__(self, grid):
                return lambda **kwargs: called.update(kwargs)

        entry = run.load_entry(matrix.ENTRY, ROOT)
        torch = SimpleNamespace(float32="float32", uint8="uint8", bool="bool")
        for key in ("A1/isfinite_kernel", "A1/triton_mul2_inplace"):
            spec, t, _ = matrix.plan(key, matrix.BINDINGS[key], "normal")
            inputs = {d["name"]: Buffer(d) for d in t["inputs"]}
            outputs = {d["name"]: Buffer(d) for d in t["outputs"]}
            called = {}
            name = spec["kernel"]["source"].split("::")[1]
            with patch.dict(sys.modules, torch=torch), patch.dict(entry.__globals__, load=lambda *a: {name: Capture()}):
                entry(inputs, outputs, t["launch"])
            if key.endswith("isfinite_kernel"):
                self.assertEqual(called["out0_ptr"], (outputs["out0_ptr"], "bool"))
            else:
                self.assertIs(called["ptr"], outputs["ptr"])
                self.assertIs(outputs["ptr"].source, inputs["ptr"])

    def test_phases(self):
        for key, expected in [
            ("C2/spinning_lock_reduction", [("spinning_lock_kernel", (6,), 1),
                                             ("spinning_lock_kernel", (6,), 2)]),
            ("C2/streamk_matmul", [("first_wave", (4,), None), ("reduce_streamk", (5,), None),
                                   ("full_tiles", (4,), None)]),
        ]:
            spec, path, names, data = launch.binding(key)
            args = {f.name: {a.arg for a in f.args.args} for f in launch.definitions(path, data, names).body
                    if isinstance(f, ast.FunctionDef)}
            buffers = {a["buffer"]: object() for a in spec["arguments"] if "buffer" in a}
            history = []

            def record(name, grid, kw):
                self.assertEqual(args[name], set(kw) - {"num_warps", "num_stages"})
                for port in set(kw) & set(buffers):
                    self.assertIs(kw[port], buffers[port])
                history.append((name, grid, kw.get("PHASE")))

            class Kernel:
                def __init__(self, name):
                    self.name = name

                def __getitem__(self, grid):
                    return lambda **kw: record(self.name, grid, kw)

            tl = SimpleNamespace(float32=object())
            fake = {"triton": SimpleNamespace(language=tl), "triton.language": tl}
            with patch.dict(sys.modules, fake):
                launch.phase(key, spec, buffers, {n: Kernel(n) for n in names}, tuple(spec["grid"]),
                             launch.arguments(key, spec, buffers, {}))
            self.assertEqual(history, expected)

    def test_judge(self):
        key = "A1/add_example"
        _, test, inputs = matrix.plan(key, matrix.BINDINGS[key], "normal")
        case = test["id"]
        desc, = test["outputs"]
        name = desc["name"]
        file = "out/" + name + ".tensor"
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, refs = root / "raw", root / "refs"
            (raw / case / "out").mkdir(parents=True)
            (refs / case / "out").mkdir(parents=True)
            (root / "batch.json").write_text(json.dumps(matrix.batch([test])))
            (raw / "DONE").touch()
            (raw / "env.json").write_text(json.dumps(dict(gpus=[{"sm": 90}], versions={"triton": "3.5.1"})))
            manifest = dict(request_commit=commit, tests={case: "ok"}, batch_id=HERE.name,
                            limits_exceeded=[], env_mismatch=[], protocol=1, mode="compare")
            (raw / "manifest.json").write_text(json.dumps(manifest))
            # A synthetic reference with the same layout as this elementwise output.
            ref = next(iter(inputs.values()))
            tensorfile.write(refs / case / file, ref)
            (root / "references.json").write_text(json.dumps({case: {name: ref.sha256()}}))
            meta = dict(status="ok", inputs=run.write_inputs(test, raw / case), outputs={file: ref.sha256()},
                        platform={"devices": [0], "nvlink": {}, "nvshmem_transport": None,
                                  "cudaDevP2PAttrNativeAtomicSupported": {}})

            def compare():
                (raw / case / "meta.json").write_text(json.dumps(meta))
                return judge.judge(refs, raw, commit)

            with patch.object(matrix, "HERE", root):
                tensorfile.write(raw / case / file, ref)
                self.assertTrue(compare()["passed"])
                with self.assertRaisesRegex(ValueError, "wrong request"):
                    judge.judge(refs, raw, "b" * 40)
                for bits, kind in [(tensorfile.sentinel_bytes("fp32"), "footprint"),
                                   (bytes.fromhex("0000807f"), "nan_inf"),
                                   (bytes.fromhex("00000042"), "gate")]:
                    bad = tensorfile.Tensor(ref.dtype, ref.shape, bits + ref.data[4:])
                    tensorfile.write(raw / case / file, bad)
                    with self.assertRaisesRegex(ValueError, "sha256"):
                        compare()
                    meta["outputs"][file] = bad.sha256()
                    verdict = compare()
                    self.assertFalse(verdict["passed"])
                    self.assertEqual(verdict["rows"][0][kind], 1)

class Bits:
    dtype = "bf16"

    def __init__(self, rows, width, values=None, cols=None):
        self.shape = (rows, width)
        self.data = values if values is not None else [[0x7FCD] * width for _ in range(rows)]
        self.cols = cols if cols is not None else list(range(width))

    def __getitem__(self, pair):
        rows, col = pair
        if isinstance(col, int):
            return [r[self.cols[col]] for r in self.data[rows]]
        return Bits(self.shape[0], len(self.cols[col]), self.data, self.cols[col])

    def view(self, dtype):
        if dtype not in ("bf16", "int16"):
            raise ValueError("bad reinterpretation")
        return self

    def expand(self, rows, width):
        if (rows, 1) != self.shape:
            raise ValueError("bad expansion")
        return Bits(rows, width, self.data, self.cols * width)

    def contiguous(self):
        return Bits(*self.shape, [[r[c] for c in self.cols] for r in self.data])

    def copy_(self, other):
        if self.shape != other.shape:
            raise ValueError("bad copy")
        for j, col in enumerate(self.cols):
            for i, value in enumerate(other[:, j]):
                self.data[i][col] = value


class ExampleAdapters(unittest.TestCase):
    def launch(self, name, overwrite_padding=False, change_dispatch=False):
        path = Path("experiments/interp_gpu/specs/examples") / (name + ".json")
        spec = json.loads(path.read_text())
        if change_dispatch:
            spec["constexpr"]["numIters"] = 1
        grid = tuple(spec["grid"])
        buffers = {a["buffer"]: a["buffer"] for a in spec["arguments"] if "buffer" in a}
        if name == "FusedLayerNorm":
            buffers.update(xReg=Bits(2, 5), yReg=Bits(2, 4))
        kwargs = dict(spec["constexpr"])
        for a in spec["arguments"]:
            kwargs[a["parameter"]] = buffers[a["buffer"]] if "buffer" in a else a["value"]
        calls = []

        class Kernel:
            def __init__(self, entry):
                self.entry = entry

            def __getitem__(self, actual_grid):
                if actual_grid != grid:
                    raise ValueError("wrong grid")

                def launch(*args, **kw):
                    calls.append((self.entry, args, kw))
                    if self.entry == "fusedLayerNormKernel":
                        p = kw["yReg"]
                        if p.data != [[0x7FCD]*5]*2:
                            raise ValueError("missing padding sentinel")
                        for row in range(2):
                            p.data[row][:4] = [5*row+i for i in range(4)]
                        if overwrite_padding:
                            p.data[1][4] = 0

                return launch

        src = spec["kernel"]["source"]
        entries = [s.split("::")[1] for s in (src if isinstance(src, list) else [src])]
        kernels = {s: Kernel(s) for s in entries}
        torch = SimpleNamespace(int16="int16", bfloat16="bf16", equal=lambda a, b: a == b)
        with patch.dict(sys.modules, torch=torch):
            handled = extra("examples/" + name, spec, buffers, kernels, grid, kwargs)
        if handled:
            self.assertEqual([k for k, _, _ in calls], entries)
        return handled, calls, buffers

    def test_layer_norm(self):
        handled, calls, buffers = self.launch("FusedLayerNorm")
        self.assertTrue(handled)
        self.assertEqual(buffers["yReg"].data, [[0, 1, 2, 3], [5, 6, 7, 8]])
        with self.assertRaisesRegex(ValueError, "padding"):
            self.launch("FusedLayerNorm", overwrite_padding=True)

    def test_intermediates(self):
        self.assertEqual([a for _, a, _ in self.launch("FusedSiLUUnfused")[1]], [
            ("xReg", "gateReg", "zReg", 2),
            ("zReg", "siluReg", 2),
            ("siluReg", "residualReg", "outReg", 2),
        ])
        self.assertEqual([a for _, a, _ in self.launch("FusedSwigluUnfused")[1]],
                         [("X", "S"), ("S", "Y", "OUT")])

    def test_dispatch(self):
        for s in ["HyperConnectionsDepthScalar", "HyperConnectionsWidthDispatchScalar",
                  "HyperConnectionsDepthDispatchScalar"]:
            kwargs = self.launch(s)[1][0][2]
            self.assertTrue({"S", "D", "T", "numIters"}.isdisjoint(kwargs))
            self.assertIs(type(kwargs["tau"]), float)
            self.assertEqual(kwargs["tau"], 2.0)
            with self.assertRaisesRegex(ValueError, "scalar dispatch"):
                self.launch(s, change_dispatch=True)

    def test_options(self):
        for s in ["Welford", "OnlineSoftmax", "FusedLayerNorm", "FusedSwiglu",
                  "FusedSwigluUnfused", "HyperConnectionsDepthScalar"]:
            for _, _, kw in self.launch(s)[1]:
                self.assertIs(kw["enable_fp_fusion"], False)
        self.assertFalse(self.launch("VectorAdd")[0])


class SourceRoundedResidualTests(unittest.TestCase):
    def test_evaluate_separates_bit_identical_within_tolerance_failed_unsupported_and_regressions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sr_dir, raw_dir = root / "sr", root / "raw"
            batch_file = root / "batch.json"
            batch_file.write_text(json.dumps({
                "batch_id": "seq-full-001",
                "tests": [
                    {"id": "A1/c1/special", "outputs": [{"name": "y", "dtype": "fp32", "shape": [1]}]},
                    {"id": "A2/c2/special", "outputs": [
                        {"name": "y", "dtype": "fp32", "shape": [1]},
                        {"name": "sib", "dtype": "fp32", "shape": [1]},
                    ]},
                    {"id": "B1/c3/special", "outputs": [{"name": "y", "dtype": "fp32", "shape": [1]}]},
                    {"id": "C2/c4/special", "outputs": [{"name": "y", "dtype": "fp32", "shape": [1]}]},
                ],
            }))

            def write_word(base, case_id, name, word):
                path = base / case_id / "out" / f"{name}.tensor"
                path.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(path, tensorfile.Tensor("fp32", (1,), word.to_bytes(4, "little")))

            # A1/c1: bit-identical (exact bytes)
            write_word(raw_dir, "A1/c1/special", "y", 0x3f800000)
            write_word(sr_dir, "A1/c1/special", "y", 0x3f800000)
            # A2/c2: within-tolerance (NaN payload differs, passes gate) + sibling regression
            write_word(raw_dir, "A2/c2/special", "y", 0x7fffffff)
            write_word(sr_dir, "A2/c2/special", "y", 0x7fc00000)
            write_word(raw_dir, "A2/c2/special", "sib", 0x3f800000)
            write_word(sr_dir, "A2/c2/special", "sib", 0x40000000)
            # B1/c3: failed (inf vs finite)
            write_word(raw_dir, "B1/c3/special", "y", 0x7f800000)
            write_word(sr_dir, "B1/c3/special", "y", 0x3f800000)
            # C2/c4: unsupported (no sr output written)
            write_word(raw_dir, "C2/c4/special", "y", 0x3f800000)

            targets = (
                ("A1/c1/special", "y", None),
                ("A2/c2/special", "y", None),
                ("B1/c3/special", "y", "fp16 unrounded"),
                ("C2/c4/special", "y", "dot unsupported"),
            )
            result = source_rounded_residual.evaluate(sr_dir, raw_dir, batch_file, targets)
            self.assertEqual(result["summary"], {
                "binary64_failed": 4,
                "executed": 3,
                "bit_identical": 1,
                "within_tolerance": 1,
                "failed": 1,
                "unsupported": 1,
                "resolved": 2,
                "residual_total": 2,
            })
            self.assertEqual(len(result["sibling_regressions"]), 1)
            self.assertEqual(result["sibling_regressions"][0]["case"], "A2/c2/special")
            md = source_rounded_residual.render_markdown(result)
            self.assertIn("| A1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |", md)
            self.assertIn("| A2 | 1 | 1 | 0 | 1 | 0 | 0 | 0 |", md)
            self.assertIn("| B1 | 1 | 1 | 0 | 0 | 1 | 0 | 1 |", md)
            self.assertIn("| C2 | 1 | 0 | 0 | 0 | 0 | 1 | 1 |", md)
            self.assertIn("| Total | 4 | 3 | 1 | 1 | 1 | 1 | 2 |", md)


if __name__ == "__main__":
    unittest.main()
