"""Exercise the TileLang smoke entry points without a GPU, TileLang or torch."""
from contextlib import nullcontext
from itertools import product
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from gpurun import run

ROOT = SCRIPTS.parent
BATCH = ROOT / "experiments/interp_gpu/batches/tilelang-gemm-smoke-002"


class Matrix:
    """Finite CPU matrix implementing the tensor operations used by the probes."""

    def __init__(self, shape, fill=None):
        self.shape = tuple(shape)
        m, n = shape
        self.rows = [[fill(i, j) if fill else None for j in range(n)] for i in range(m)]

    def __getitem__(self, ij):
        i, j = ij
        return self.rows[i][j]

    def __setitem__(self, ij, value):
        i, j = ij
        self.rows[i][j] = value

    def copy_(self, other):
        if self.shape != other.shape:
            raise ValueError("copy shape mismatch")
        self.rows = [row.copy() for row in other.rows]

    def float(self):
        return self

    @property
    def T(self):
        return Matrix(self.shape[::-1], lambda i, j: self[j, i])

    def __matmul__(self, other):
        if self.shape[1] != other.shape[0]:
            raise ValueError("matrix multiplication shape mismatch")
        columns = list(zip(*other.rows))
        return Matrix((self.shape[0], other.shape[1]), lambda i, j:
                      sum(a*b for a, b in zip(self.rows[i], columns[j])))


class Language(ModuleType):
    def __init__(self):
        super().__init__("tilelang.language")
        self.allocations = []
        self.layouts = {}
        self.fragment_copies = []

    def Tensor(self, shape, dtype):
        return Matrix

    def prim_func(self, function):
        return function

    def Kernel(self, grid, threads):
        if (grid, threads) != (1, 128):
            raise ValueError("unexpected tile launch")
        return nullcontext()

    def Parallel(self, m, n):
        return product(range(m), range(n))

    def alloc_shared(self, shape, dtype, scope="shared.dyn"):
        buffer = Matrix(shape)
        self.allocations.append((scope, buffer))
        return buffer

    def alloc_fragment(self, shape, dtype):
        return self.alloc_shared(shape, dtype, scope="local.fragment")

    def clear(self, buf):
        buf.copy_(Matrix(buf.shape, lambda i, j: 0))

    def Fragment(self, shape, forward_fn):
        return tuple(forward_fn(i, j) for i, j in product(range(shape[0]), range(shape[1])))

    def annotate_layout(self, layouts):
        self.layouts.update(layouts)

    def copy(self, source, dest):
        if source in self.layouts and dest in self.layouts:
            self.fragment_copies.append((source, dest))
        dest.copy_(source)

    def gemm(self, a, b, c, transpose_A):
        result = (a.T if transpose_A else a) @ b
        for i, j in self.Parallel(*c.shape):
            c[i, j] += result[i, j]


class TileLangGemmTest(unittest.TestCase):
    def test_manifest_entries(self):
        batch = run.load_batch(BATCH)
        tests = {t["id"]: t for t in batch["tests"]}
        self.assertIn("ss-m-tail-fp16-fp16", tests)
        self.assertEqual(len(tests), 13)
        for test_id, case in tests.items():
            with self.subTest(test=test_id):
                lang = Language()
                package = ModuleType("tilelang")
                package.language = lang
                package.compile = lambda f: f
                params = case["launch"]
                inputs = {i["name"]: Matrix(i["shape"], lambda r, c: ((3*r + 5*c) % 17) - 8)
                          for i in case["inputs"]}
                out = Matrix(case["outputs"][0]["shape"])
                expected = Matrix(out.shape)
                with patch.dict(sys.modules, {"tilelang": package, "tilelang.language": lang}):
                    run.load_entry(case["entry"], ROOT)(inputs, {"out": out}, params)
                    run.load_entry(case["reference"]["entry"], ROOT)(inputs, {"out": expected}, params)
                self.assertEqual(out.rows, expected.rows)
                self.assertTrue(all(v is not None for row in out.rows for v in row))
                if "copy" in test_id:
                    self.check_layouts(lang)
                else:
                    scopes = {"s": "shared.dyn", "r": "local.fragment"}
                    self.assertEqual([s for s, _ in lang.allocations],
                                     [scopes[p] for p in params["placement"]] + ["local.fragment"])
                    if "tail" in test_id:
                        tile = lang.allocations[0][1]
                        self.assertEqual((out.shape[0], tile.shape[0]), (63, 64))
                        self.assertEqual(tile.rows[-1], [0] * tile.shape[1])

    def check_layouts(self, lang):
        self.assertEqual(len(lang.fragment_copies), 1)
        src, dst = lang.fragment_copies[0]
        m, n = src.shape
        coords = list(product(range(m), range(n)))
        src_map, dst_map = lang.layouts[src], lang.layouts[dst]
        self.assertEqual(src_map, tuple((8*(i % 16)+j % 8, 4*(i//16)+j//8) for i, j in coords))
        self.assertEqual(dst_map, tuple((8*(i % 16)+j % 8, 4*(j//8)+i//16) for i, j in coords))
        self.assertNotEqual(src_map, dst_map)
        self.assertEqual(set(src_map), set(product(range(128), range(16))))
        self.assertEqual(set(dst_map), set(src_map))


if __name__ == "__main__":
    unittest.main()
