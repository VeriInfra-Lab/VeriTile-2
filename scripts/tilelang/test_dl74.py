"""CPU controls. These synthetic protocol results are not GPU evidence."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace as Node

from scripts.tilelang import check_dl74 as check

sys.path.insert(0, str(check.ROOT / "scripts"))
from gpurun.run import load_entry
from interp import tensorfile

COMMIT = "1" * 40


def write(path, data):
    path.write_text(json.dumps(data))


def emit(root, key, record):
    out = root / key / "out"
    out.mkdir(parents=True, exist_ok=True)
    payload = tensorfile.Tensor("uint8", (check.CAPACITY,), check.encode(record))
    digest = tensorfile.write(out / "tir.tensor", payload)
    write(root / key / "meta.json", {
        "status": "ok", "outputs": {"out/tir.tensor": digest},
        "platform": {"devices": [0], "nvlink": {}, "cudaDevP2PAttrNativeAtomicSupported": {},
                     "nvshmem_transport": None},
    })


class Correspondence(unittest.TestCase):
    def test_requests(self):
        check.check_sources()
        self.assertEqual(check.load_expected("tilescale-retry"), check.load_expected("tilescale"))
        for suite, (env, _) in check.REQUESTS.items():
            with self.subTest(suite=suite), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                expected = check.load_expected(suite)
                req = check.request(suite)
                for test in req["tests"]:
                    self.assertTrue(callable(load_entry(test["entry"], check.ROOT)))
                    key = test["id"]
                    emit(root, key, expected[key])
                (root / "DONE").touch()
                write(root / "env.json", dict(gpus=[{"sm": 90}],
                      versions={"tilelang": "git" + check.PINS[env][:7]}))
                write(root / "manifest.json", dict(batch_id=req["batch_id"], mode="compare", protocol=1,
                      request_commit=COMMIT, tests=dict.fromkeys(expected, "ok"),
                      env_mismatch=[], limits_exceeded=[]))
                check.judge(suite, root, COMMIT)
                with self.assertRaises(ValueError):
                    check.judge(suite, root, "2" * 40)
                key = next(iter(expected))
                meta = root / key / "meta.json"
                missing = json.loads(meta.read_text())
                del missing["platform"]
                write(meta, missing)
                with self.assertRaisesRegex(ValueError, "platform"):
                    check.judge(suite, root, COMMIT)
                emit(root, key, expected[key])
                for key, record in expected.items():
                    # Recompute the tensor digest. The comparison must fail on content.
                    bad = copy.deepcopy(record)
                    events = bad["structure"]["events"]
                    if key == "linear_bias":
                        events.remove(["store", "C_local"])
                    elif key == "linear_rs":
                        bad["structure"]["scopes"]["A_local"] = "shared.dyn"
                    elif key == "linear_ss":
                        next(e for e in events if e[0] == "gemm")[-1] = 64
                    elif key == "linear_dx":
                        next(e for e in events if e[0] == "gemm")[5] = 1  # transpose W
                    elif key == "linear_dw":
                        next(e for e in events if e[0] == "gemm")[4] = 0  # omit transpose of dY
                    elif key == "linear_db":
                        next(e for e in events if e[0] == "reduce")[-1] = 1  # reset at each tile
                    elif env == "tilelang":
                        next(e for e in events if e[0] == "gemm")[5] = 0
                    elif key.endswith("tma_copy"):
                        events[-1][-1] = 1  # wait for read only
                    elif key == "two_shot":
                        events[-1][3] = 2  # RED in place of ST
                    else:
                        events[0][-1] = 1  # MIN in place of ADD
                    emit(root, key, bad)
                    with self.assertRaisesRegex(ValueError, key):
                        check.judge(suite, root, COMMIT)
                    emit(root, key, record)
                check.judge(suite, root, COMMIT)

    def test_tileop_abi(self):
        # Exercise the uninstalled pin's argument layout, including both region forms.
        class Call:
            def __init__(self, name, *args):
                self.op, self.args = Node(name=name), args

        class Region:
            def __init__(self, name, scope):
                self.buffer = Node(name=name, scope=lambda: scope)

        class Attr:
            attr_key = "thread_extent"

            def __init__(self, tag, extent):
                self.node, self.value = Node(thread_tag=tag), extent

        # TileScale 71e71457 language/utils.py:12-27 wraps copy operands.
        # Post-order visits the region itself before the enclosing tile op.
        def visit(body, f):
            for node in body:
                if isinstance(node, Call):
                    visit(node.args, f)
                f(node)

        tir = Node(Call=Call, BufferRegion=Region, BufferLoad=Region, AttrStmt=Attr,
                   For=(), SBlock=(), IfThenElse=(), BufferStore=(),
                   stmt_functor=Node(post_order_visit=visit))
        src, acc = Region("mcast_buf", "global"), Region("acc", "local.fragment")
        shard, result = Region("shard", "shared.dyn"), Region("result", "global")
        load = Call("tl.tileop.multimem", src, acc, 0, 0)

        def transfer(op, a, b):
            return Call(op, Call("tl.tileop.region", a, 1, 1024),
                        Call("tl.tileop.region", b, 2, 1024))

        # example_multimem_allreduce.py:48-61 and 101-122. The failed exports
        # in #2377 left no PrimFuncs, so reconstruct the two call layouts.
        prim = Node(params=[0, 1], buffer_map={
            0: Node(name="mcast_buf", dtype="bfloat16", shape=[8192]),
            1: Node(name="result", dtype="bfloat16", shape=[8192])},
            body=[load, transfer("tl.tileop.copy", acc, result),
                  Attr("threadIdx.x", 128), Attr("blockIdx.x", 8)])
        expected = check.load_expected("tilescale")
        want = expected["one_shot"]["structure"]
        self.assertEqual(check.observe(prim, tir), want)
        prim.body[1] = transfer("tl.tileop.copy", result, acc)
        self.assertNotEqual(check.observe(prim, tir)["events"], want["events"])

        prim.params = [0]
        prim.body = [Call("tl.get_rank"), load, transfer("tl.tileop.copy", acc, shard),
                     Call("tirx.tvm_storage_sync", Node(value="shared")),
                     transfer("tl.tileop.tma_copy", shard, src), Call("tl.tma_store_wait", 0, False),
                     Attr("threadIdx.x", 128), Attr("blockIdx.x", 4)]
        want = expected["two_shot_tma_copy"]["structure"]
        self.assertEqual(check.observe(prim, tir), want)
        prim.body[4] = transfer("tl.tileop.tma_copy", acc, src)
        self.assertNotEqual(check.observe(prim, tir)["events"], want["events"])
        prim.body[4] = transfer("tl.tileop.tma_copy", shard, src)
        prim.body[1] = Call("tl.tileop.multimem", src, acc, 0, 2)
        self.assertNotEqual(check.observe(prim, tir), want)

        frag = Call("tl.region", Region("dY_shared_frag", "local.fragment"))
        bias = Call("tl.region", Region("db_local", "local.fragment"))
        for axis, clear in [(0, 0), (1, 0), (0, 1)]:
            prim.body = [Call("tl.tileop.reduce", frag, bias, Node(value="sum"), axis, clear)]
            self.assertEqual(check.observe(prim, tir)["events"],
                             [["reduce", "dY_shared_frag", "db_local", "sum", axis, clear]])

    def test_oversized(self):
        with self.assertRaises(ValueError):
            check.encode("x" * check.CAPACITY)
