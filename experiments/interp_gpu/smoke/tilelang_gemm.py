"""One-tile sm_90 GEMM and fragment-copy probes for #908.

The TileLang pin is 35850c06875bcc84751417982bf7b4d662bafdbc. Its
testing/python/kernel/test_tilelang_kernel_gemm.py defines matmul (line 6),
matmul_sr (313) and matmul_rs (433). The independent entries here also
exercise two fragment operands, transposed A and an isolated fragment copy.
"""
import tilelang
import tilelang.language as T


def gemm(inputs, outputs, launch):
    placement = launch["placement"]
    transpose_a = launch["transpose_a"]
    dtype, accum = launch["dtype"], launch["accum"]
    m, n = outputs["out"].shape
    k = inputs["b"].shape[0]
    shape_a = (k, m) if transpose_a else (m, k)
    scopes = {"s": "shared.dyn", "r": "local.fragment"}
    scope_a, scope_b = (scopes[p] for p in placement)

    @T.prim_func
    def kernel(a: T.Tensor(shape_a, dtype), b: T.Tensor((k, n), dtype),
               out: T.Tensor((m, n), accum)):
        with T.Kernel(1, threads=128):
            a_tile = T.alloc_shared(shape_a, dtype, scope=scope_a)
            b_tile = T.alloc_shared((k, n), dtype, scope=scope_b)
            c_tile = T.alloc_fragment((m, n), accum)
            T.copy(a, a_tile)
            T.copy(b, b_tile)
            T.clear(c_tile)
            T.gemm(a_tile, b_tile, c_tile, transpose_A=transpose_a)
            T.copy(c_tile, out)

    tilelang.compile(kernel)(inputs["a"], inputs["b"], outputs["out"])


def gemm_reference(inputs, outputs, launch):
    a = inputs["a"].T if launch["transpose_a"] else inputs["a"]
    outputs["out"].copy_(a.float() @ inputs["b"].float())


def fragment_copy(inputs, outputs, launch):
    shape = tuple(inputs["x"].shape)
    dtype = launch["dtype"]

    @T.prim_func
    def kernel(x: T.Tensor(shape, dtype), out: T.Tensor(shape, dtype)):
        with T.Kernel(1, threads=128):
            src = T.alloc_fragment(shape, dtype)
            dst = T.alloc_fragment(shape, dtype)
            T.copy(x, src)
            T.copy(src, dst)
            T.copy(dst, out)

    tilelang.compile(kernel)(inputs["x"], outputs["out"])


def fragment_copy_reference(inputs, outputs, launch):
    outputs["out"].copy_(inputs["x"])
