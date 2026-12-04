"""sm_90 GEMM and fragment-copy probes for #908.

The TileLang pin is 35850c06875bcc84751417982bf7b4d662bafdbc. Its
testing/python/kernel/test_tilelang_kernel_gemm.py defines matmul (line 6),
matmul_sr (313) and matmul_rs (433). The independent entries here also
exercise two fragment operands, transposed A, a predicated M tail and a copy
between remapped fragment registers. For T.Fragment layouts see the pinned
testing/python/cuda/test_cuda_f32x2_intrinsics.py:203.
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


def tail_gemm(inputs, outputs, launch):
    """Single ss tile whose final row is beyond the logical M dimension."""
    m, n = outputs["out"].shape
    k = inputs["b"].shape[0]
    block_m = launch["block_m"]
    dtype, accum = launch["dtype"], launch["accum"]
    if not 0 < m < block_m:
        raise ValueError("tail probe requires a partial M tile")

    @T.prim_func
    def kernel(a: T.Tensor((m, k), dtype), b: T.Tensor((k, n), dtype),
               out: T.Tensor((m, n), accum)):
        with T.Kernel(1, threads=128):
            a_tile = T.alloc_shared((block_m, k), dtype)
            b_tile = T.alloc_shared((k, n), dtype)
            c_tile = T.alloc_fragment((block_m, n), accum)
            for i, j in T.Parallel(block_m, k):
                if i < m:
                    a_tile[i, j] = a[i, j]
                else:
                    a_tile[i, j] = 0
            T.copy(b, b_tile)
            T.clear(c_tile)
            T.gemm(a_tile, b_tile, c_tile, transpose_A=False)
            for i, j in T.Parallel(block_m, n):
                if i < m:
                    out[i, j] = c_tile[i, j]

    tilelang.compile(kernel)(inputs["a"], inputs["b"], outputs["out"])


def gemm_reference(inputs, outputs, launch):
    a = inputs["a"].T if launch["transpose_a"] else inputs["a"]
    outputs["out"].copy_(a.float() @ inputs["b"].float())


def fragment_copy(inputs, outputs, launch):
    shape = tuple(inputs["x"].shape)
    dtype = launch["dtype"]
    if shape != (64, 32):
        raise ValueError("fragment maps require the 64 by 32 probe")

    @T.prim_func
    def kernel(x: T.Tensor(shape, dtype), out: T.Tensor(shape, dtype)):
        with T.Kernel(1, threads=128):
            src = T.alloc_fragment(shape, dtype)
            dst = T.alloc_fragment(shape, dtype)
            T.annotate_layout({
                src: T.Fragment(shape, forward_fn=lambda i, j:
                    (8 * (i % 16) + j % 8, 4 * (i // 16) + j // 8)),
                dst: T.Fragment(shape, forward_fn=lambda i, j:
                    (8 * (i % 16) + j % 8, 4 * (j // 8) + i // 16)),
            })
            T.copy(x, src)
            T.copy(src, dst)
            T.copy(dst, out)

    tilelang.compile(kernel)(inputs["x"], outputs["out"])


def fragment_copy_reference(inputs, outputs, launch):
    outputs["out"].copy_(inputs["x"])
