"""CPU tests of the request, the model and the judge. The bundles here are synthetic, never GPU evidence."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
from gpurun import run  # noqa: E402
from interp import tensorfile  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location("deepep_td_k26_k28_002_" + name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner, judge = load("runner"), load("judge")
COMMIT = "0" * 40
POSITIVE = [case for case, *_, control in runner.CASES if control is None]
CONTROLS = [case for case, *_, control in runner.CASES if control]


def platform(ranks, repeats):
    edges = {f"{i}->{j}" for i in range(ranks) for j in range(ranks) if i != j}
    record = dict(names=["P2P"], bitmap=1, reach=[[1]] * ranks)
    return dict(devices=list(range(ranks)), nvlink=dict.fromkeys(edges, 1),
                cudaDevP2PAttrNativeAtomicSupported=dict.fromkeys(edges, True),
                nvshmem_transport=[[record] * ranks] * repeats)


def bundle(path, honest_controls=True, corrupt=None):
    """Write a bundle whose outputs are the model's; `corrupt` = (test id, rank, output) flips one byte."""
    batch = runner.build_batch()
    (path / "DONE").touch()
    (path / "env.json").write_text(json.dumps(dict(gpus=[dict(sm=90)] * runner.RANKS)))
    status = {}
    for test in batch["tests"]:
        folder = path / test["id"]
        control = test["launch"]["control"] if honest_controls else None
        want = judge.expected(test, control)
        outputs = {}
        for rank in range(test["ranks"]):
            for spec in test["outputs"]:
                data = want[rank][spec["name"]]
                if corrupt == (test["id"], rank, spec["name"]):
                    data = bytes([data[0] ^ 1]) + data[1:]
                tensor = tensorfile.Tensor(spec["dtype"], tuple(spec["shape"]), data)
                key = f"rank{rank}/{spec['name']}"
                (folder / "out" / key).mkdir(parents=True, exist_ok=True)
                outputs[key] = tensorfile.write(folder / "out" / key / f"{tensor.sha256()}.tensor", tensor)
        record = dict(status="ok", exit_code=0, rank_status=["ok"] * test["ranks"], outputs=outputs)
        meta = dict(status="ok", ranks=test["ranks"], launcher=test["launcher"], repeats=test["repeats"],
                    inputs=run.write_inputs(test, folder), runs=[record] * test["repeats"],
                    distinct={k: {v: test["repeats"]} for k, v in outputs.items()},
                    platform=platform(test["ranks"], test["repeats"]))
        (folder / "meta.json").write_text(json.dumps(meta))
        status[test["id"]] = "ok"
    (path / "manifest.json").write_text(json.dumps(dict(
        protocol=1, mode="dist", batch_id=batch["batch_id"], request_commit=COMMIT,
        limits_exceeded=[], env_mismatch=[], tests=status)))


def failing(result):
    return {r["test"] for r in result["rows"] if not r["ok"]}


class Request(unittest.TestCase):
    def test_request(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, runner.build_batch())
        self.assertEqual([t["id"] for t in batch["tests"]], [c[0] for c in runner.CASES])
        for test in batch["tests"]:
            runner.check_launch(test["launch"])
            self.assertEqual(test["ledger_rows"], ["K26", "K27", "K28"])

    def test_launch_pin(self):
        launch = dict(runner.build_batch()["tests"][0]["launch"], source_sha256="0" * 64)
        with self.assertRaises(ValueError):
            runner.check_launch(launch)


class Model(unittest.TestCase):
    def test_notify_combine_by_hand(self):
        column = [[-1], [0], [-1], [-1], [1], [-1]]
        heads = [row + [0] for row in column]  # second rank's column is all held
        out = runner.notify_combine(heads, 6, 1)
        self.assertEqual([row[0] for row in out], [-1, 0, -2, -2, 1, -runner.LAST_HEAD_INIT - 1])
        self.assertEqual([row[1] for row in out], [0] * 6)

    def test_metadata_by_hand(self):
        # rank 0 sends tokens 0, 2, 3 to rank 1 and token 1 to itself; rank 1 sends token 3 to rank 0.
        m = [[[0, 1], [1, 0], [0, 1], [0, 1]], [[0, 0], [0, 0], [0, 0], [1, 0]]]
        send_head, cpm, rpm = runner.metadata(m, 4, 2)
        self.assertEqual(send_head[0], [[-1, 0], [0, -1], [-1, 0], [-1, 1]])
        self.assertEqual(cpm[0], [[1, 1], [1, 3]])
        self.assertEqual(rpm, [[1, 3], [2, 3]])

    def test_rows_and_combine(self):
        for test in runner.build_batch()["tests"]:
            launch = test["launch"]
            x, mask = runner.decode_inputs(test)
            out = runner.model(launch, x, mask, None)
            t, h = launch["tokens"], launch["hidden"]
            for d in range(runner.RANKS):
                held = sorted((s, i) for s in range(runner.RANKS) for i in range(t) if mask[s][i][d])
                self.assertEqual(out[d]["recv_count"], [len(held)])
                got = [i for i in out[d]["recv_src_idx"] if i is not None]
                self.assertEqual(sorted(got), sorted(i for _, i in held))
            for s in range(runner.RANKS):
                for i in range(t):
                    self.assertEqual(out[s]["combined_x"][i * h], sum(mask[s][i]) * x[s][i][0])
                dispatch, combine = out[s]["send_head_dispatch"], out[s]["send_head_combine"]
                self.assertTrue(all(b == a for a, b in zip(dispatch, combine) if a >= 0))
                self.assertTrue(all(b < 0 for a, b in zip(dispatch, combine) if a < 0))

    def test_combined_w_is_the_kernels_accumulation(self):
        # Supersedes -001: K28 adds from +0.0, so an empty token gives +0.0; the bare product gave -0.0 there.
        self.assertEqual(math.copysign(1, runner.combine_weight([0, 0], -2.75)), 1.0)
        self.assertEqual(math.copysign(1, 0 * -2.75), -1.0)
        empty_negative = 0
        for test in runner.build_batch()["tests"]:
            launch = test["launch"]
            x, mask = runner.decode_inputs(test)
            m = runner.kernel_mask(mask, launch["control"])
            out = runner.model(launch, x, mask, launch["control"])
            t, k = launch["tokens"], launch["topk"]
            for s in range(runner.RANKS):
                for i in range(t):
                    for q in range(k):
                        got = out[s]["combined_w"][i * k + q]
                        bare = sum(m[s][i]) * runner.weight(i, q)
                        self.assertEqual(got, bare)  # equal as numbers
                        self.assertEqual(math.copysign(1, got), 1.0 if got == 0 else math.copysign(1, bare))
                        empty_negative += sum(m[s][i]) == 0 and runner.weight(i, q) < 0
        self.assertGreater(empty_negative, 0)  # the inputs reach the signed-zero case

    def test_controls_change_their_targets(self):
        for test in runner.build_batch()["tests"]:
            control = test["launch"]["control"]
            if not control:
                continue
            x, mask = runner.decode_inputs(test)
            ref = runner.model(test["launch"], x, mask, None)
            got = runner.model(test["launch"], x, mask, control)
            for name in runner.CONTROL_TARGETS[control]:
                self.assertTrue(any(ref[r][name] != got[r][name] for r in range(runner.RANKS)), (control, name))


class Judge(unittest.TestCase):
    def test_judge_passes_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle(Path(tmp))
            result = judge.judge(tmp, COMMIT)
            self.assertTrue(result["passed"], result)
            with self.assertRaises(ValueError):
                judge.judge(tmp, "1" * 40)

    def test_judge_rejects_controls_that_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle(Path(tmp), honest_controls=False)
            self.assertEqual(failing(judge.judge(tmp, COMMIT)), set(CONTROLS))

    def test_judge_rejects_a_wrong_positive_cell(self):
        # Fails if the positive branch of the judge always passes (#2822 review).
        for case in POSITIVE:
            for name in ("send_head_combine", "combined_x", "recv_x"):
                with self.subTest(case=case, output=name), tempfile.TemporaryDirectory() as tmp:
                    bundle(Path(tmp), corrupt=(case, 1, name))
                    result = judge.judge(tmp, COMMIT)
                    self.assertFalse(result["passed"])
                    self.assertEqual(failing(result), {case})

    def test_unwritten_padding_is_the_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle(Path(tmp))
            test = runner.build_batch()["tests"][0]
            want = judge.expected(test, None)[0]["recv_src_idx"]
            self.assertEqual(want[-4:], tensorfile.sentinel_bytes("int32"))

    def test_judge_requires_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle(Path(tmp))
            meta_path = Path(tmp) / POSITIVE[0] / "meta.json"
            meta = json.loads(meta_path.read_text())
            del meta["platform"]
            meta_path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                judge.judge(tmp, COMMIT)


if __name__ == "__main__":
    unittest.main()
