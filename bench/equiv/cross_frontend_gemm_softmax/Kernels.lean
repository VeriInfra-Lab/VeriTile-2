import VeriTile.Triton.DSL.CallSignature
import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.Loops
import VeriTile.TileLang.DSL.TileOps
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Cross-Frontend GEMM and Softmax Kernel Quotations (V3.6 / #254)

Defines two genuine cross-frontend kernel pairs **outside nanoGPT** (distinct from
K-N.25 / K-N.26), with genuine source quotations in both the public Triton DSL
(`triton { ... }`) and the public TileLang DSL (`tilelang { ... }`, with
`TL_ENABLE_FAST_MATH: False`):

1. **Pair 1 — Tiled GEMM (`C[M, N] = A[M, K] @ B[K, N]`, FP16 I/O, FP32 accumulation):**
   - **Triton (`tritonGemmKernel`):** 2D grid `(N / BN, M / BM)` tiled matmul using
     `tl.zeros`, a `K`-tile loop (`for kt in range(0, numKTiles):`), `tl.load`,
     `tl.dot(a, b, acc)`, and `.to(tl.float16)` store.
   - **TileLang (`tilelangGemmTemplate`):** 2D grid `(T.ceildiv(N, block_N), T.ceildiv(M, block_M))`
     tiled matmul using `T.alloc_shared`, `T.alloc_fragment`, `T.clear`,
     `for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):`,
     `T.copy`, `T.copy`, `T.gemm(A_shared, B_shared, C_local)` (admitted by
     `supportConservative`), and epilogue `T.copy(C_local, C[...])`.
   - **Negative controls:**
     * `tritonGemmWrongTransKernel`: loads `B[n, k]` instead of `B[k, n]`
       (`A @ Bᵀ` layout bug), breaking equivalence against TileLang `A @ B`.
     * `tritonGemmDroppedKTileKernel`: loops only `numKTiles - 1` iterations,
       dropping the final `K`-tile accumulation.
     * `tilelangGemmSwappedBOffsetsTemplate`: TileLang-side regression control
       that swaps the `T.copy` offsets on `B` (`B[bx * block_N, k * block_K]`
       instead of `B[k * block_K, bx * block_N]`), breaking equivalence against
       Triton `A @ B` under the AST-driven TileLang GEMM executor.

2. **Pair 2 — Row-Wise Stable Softmax (`Y[row, j] = exp2((X[row, j] - m) * Scale[0]) / ∑_k ...`, FP32):**
   - **Triton (`tritonSoftmaxKernel`):** 1D row grid `(M)` computing row maximum
     via `tl.max`, shifted `tl.exp2((x - m) * s_log2e)`, row sum via `tl.sum`,
     and normalization `e / s`. When `Scale[0] = log₂(e) = 1 / Real.log 2`, this
     computes exact natural stable softmax `exp(x - m) / ∑ exp(x - m)`.
   - **TileLang (`tilelangSoftmaxTemplate`):** 1D row grid `(M)` staging `X[row, :]`
     and `Scale[0:1]` into shared memory via `T.copy`, computing row max via
     `T.reduce_max`, shifted `T.exp2` via `T.Parallel`, row sum via `T.reduce_sum`,
     and division via `T.Parallel`.
   - **Negative controls:**
     * `tritonSoftmaxNoNormKernel`: omits division by `s` (stores raw shifted
       exponentials `e` instead of `e / s`).
     * `tritonSoftmaxFp16Kernel` vs `tritonSoftmaxNoMaxFp16Kernel`: FP16-quantized
       shifted vs unshifted softmax demonstrating that omitting max subtraction
       breaks equivalence under finite-range FP16 rounding.

Every Triton kernel lowers cleanly via `ComputeKernel.toAlgorithm?`, and every
TileLang template disables fast math (`TL_ENABLE_FAST_MATH: False`), satisfies
`Program.accepted = true`, specializes symbolically via `Program.bind`, and
elaborates its tile-operator contracts via `Program.tileOps` / `Statement.tileOp`.
-/

namespace VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax

open Lean VeriTile.Triton VeriTile.TileLang

/-! ## Pair 1: Tiled GEMM (`C[M, N] = A[M, K] @ B[K, N]`) -/

/-- Call signature for tiled Triton GEMM (`A[M, K]`, `B[K, N]`, `C[M, N]`, all FP16). -/
def tritonGemmSignature : CallSignature where
  pointers := [("A", .fp16), ("B", .fp16), ("C", .fp16)]
  scalars := []
  constexpr := ["N", "K", "BM", "BN", "BK", "numKTiles"]
  readPorts := ["A", "B"]
  writePorts := ["C"]

/-- Parametric Triton tiled GEMM kernel (`C[M, N] = A[M, K] @ B[K, N]`) with 2D grid
`(pid_n = tl.program_id(0), pid_m = tl.program_id(1))`, matching TileLang's
`(bx, by)` grid convention, using `tl.dot(a, b, acc)` over `numKTiles` K-tiles. -/
def tritonGemmKernelOn (A B C : RegionName) (N K BM BN BK numKTiles : Nat) : ComputeKernel :=
  with_triton_signature tritonGemmSignature in triton {
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kt in range(0, numKTiles):
      offs_k = kt * BK + rk
      a = tl.load(A + rm[:, None] * K + offs_k[None, :])
      b = tl.load(B + offs_k[:, None] * N + rn[None, :])
      acc = tl.dot(a, b, acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.float16))
  }

/-- Tiled Triton GEMM kernel on canonical regions `"A"`, `"B"`, `"C"`. -/
def tritonGemmKernel (N K BM BN BK numKTiles : Nat) : ComputeKernel :=
  tritonGemmKernelOn ⟨"A"⟩ ⟨"B"⟩ ⟨"C"⟩ N K BM BN BK numKTiles

/-- Negative control 1A (wrong transpose on `B`): loads `B[n * K + k]` instead of
`B[k * N + n]` (`A @ Bᵀ` layout bug), breaking equivalence against TileLang `A @ B`
on asymmetric matrices. -/
def tritonGemmWrongTransKernelOn (A B C : RegionName) (N K BM BN BK numKTiles : Nat) :
    ComputeKernel :=
  with_triton_signature tritonGemmSignature in triton {
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kt in range(0, numKTiles):
      offs_k = kt * BK + rk
      a = tl.load(A + rm[:, None] * K + offs_k[None, :])
      b = tl.load(B + rn[None, :] * K + offs_k[:, None])
      acc = tl.dot(a, b, acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.float16))
  }

def tritonGemmWrongTransKernel (N K BM BN BK numKTiles : Nat) : ComputeKernel :=
  tritonGemmWrongTransKernelOn ⟨"A"⟩ ⟨"B"⟩ ⟨"C"⟩ N K BM BN BK numKTiles

/-- Negative control 1B (dropped K-tile): runs only `numKTiles - 1` iterations of the
`K` reduction loop, omitting the final K-tile contribution. -/
def tritonGemmDroppedKTileKernelOn (A B C : RegionName) (N K BM BN BK numKTiles : Nat) :
    ComputeKernel :=
  let droppedKTiles := numKTiles - 1
  with_triton_signature { tritonGemmSignature with
      constexpr := ["N", "K", "BM", "BN", "BK", "droppedKTiles"] } in triton {
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kt in range(0, droppedKTiles):
      offs_k = kt * BK + rk
      a = tl.load(A + rm[:, None] * K + offs_k[None, :])
      b = tl.load(B + offs_k[:, None] * N + rn[None, :])
      acc = tl.dot(a, b, acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.float16))
  }

def tritonGemmDroppedKTileKernel (N K BM BN BK numKTiles : Nat) : ComputeKernel :=
  tritonGemmDroppedKTileKernelOn ⟨"A"⟩ ⟨"B"⟩ ⟨"C"⟩ N K BM BN BK numKTiles

/-- Genuine TileLang tiled GEMM quotation (`TL_ENABLE_FAST_MATH: False`, `T.Pipelined`
with symbolic `num_stages`, `T.copy` + `T.gemm(A_shared, B_shared, C_local)` admitted by
`supportConservative`). -/
def tilelangGemmTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def gemm(A, B, M, N, K, block_M, block_N, block_K, num_stages): {
    A: T.Tensor([M, K], T.float16);
    B: T.Tensor([K, N], T.float16);
    C = T.empty([M, N], T.float16);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared([block_M, block_K], T.float16);
      B_shared = T.alloc_shared([block_K, block_N], T.float16);
      C_local = T.alloc_fragment([block_M, block_N], T.float32);
      T.clear(C_local);
      for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
        T.copy(A[by * block_M, k * block_K], A_shared);
        T.copy(B[k * block_K, bx * block_N], B_shared);
        T.gemm(A_shared, B_shared, C_local)
      };
      T.copy(C_local, C[by * block_M, bx * block_N])
    };
    return C
  }
}

/-- Symbolically specialize `tilelangGemmTemplate` at problem dimensions `(M, N, K)`,
tile sizes `(blockM, blockN, blockK)`, and pipeline depth `numStages`. -/
def tilelangGemmAt (M N K blockM blockN blockK numStages : Nat) : Except String Program :=
  tilelangGemmTemplate.bind
    [(`M, .integer M), (`N, .integer N), (`K, .integer K),
     (`block_M, .integer blockM), (`block_N, .integer blockN),
     (`block_K, .integer blockK), (`num_stages, .integer numStages)]

/-- Explicit specialized TileLang GEMM `Program` for dimensions `(M, N, K)`,
tile sizes `(blockM, blockN, blockK)`, and pipeline depth `numStages`, definitionally
equal to `tilelangGemmAt M N K blockM blockN blockK numStages`. -/
def tilelangGemmProgram (M N K blockM blockN blockK numStages : Nat) : Program :=
  { tilelangGemmTemplate with
    definition := .direct ⟨`gemm, [.required `A, .required `B], [
      .annotate `A (.list [.integer M, .integer K]) (.ident `T.float16),
      .annotate `B (.list [.integer K, .integer N]) (.ident `T.float16),
      .assign (.variable `C) (.call `T.empty [.pos (.list [.integer M, .integer N]), .pos (.ident `T.float16)]),
      .kernel
        [ .pos (.call `T.ceildiv [.pos (.integer N), .pos (.integer blockN)]),
          .pos (.call `T.ceildiv [.pos (.integer M), .pos (.integer blockM)]),
          .keyword `threads (.integer 128) ]
        [`bx, `by]
        [ .assign (.variable `A_shared) (.call `T.alloc_shared [.pos (.list [.integer blockM, .integer blockK]), .pos (.ident `T.float16)]),
          .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer blockK, .integer blockN]), .pos (.ident `T.float16)]),
          .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer blockM, .integer blockN]), .pos (.ident `T.float32)]),
          .invoke `T.clear [.pos (.ident `C_local)],
          .loop [`k] `T.Pipelined
            [ .pos (.call `T.ceildiv [.pos (.integer K), .pos (.integer blockK)]),
              .keyword `num_stages (.integer numStages) ]
            [ .invoke `T.copy
                [ .pos (.index `A [.atIndex (.binary .mul (.ident `by) (.integer blockM)),
                                   .atIndex (.binary .mul (.ident `k) (.integer blockK))]),
                  .pos (.ident `A_shared) ],
              .invoke `T.copy
                [ .pos (.index `B [.atIndex (.binary .mul (.ident `k) (.integer blockK)),
                                   .atIndex (.binary .mul (.ident `bx) (.integer blockN))]),
                  .pos (.ident `B_shared) ],
              .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)] ],
          .invoke `T.copy
            [ .pos (.ident `C_local),
              .pos (.index `C [.atIndex (.binary .mul (.ident `by) (.integer blockM)),
                               .atIndex (.binary .mul (.ident `bx) (.integer blockN))]) ] ],
      .ret (.ident `C)
    ]⟩ }

/-- Symbolic `Program.bind` of `tilelangGemmTemplate` reduces definitionally to
`tilelangGemmProgram M N K blockM blockN blockK numStages`. -/
theorem tilelangGemmAt_bind_eq (M N K blockM blockN blockK numStages : Nat) :
    tilelangGemmAt M N K blockM blockN blockK numStages =
      .ok (tilelangGemmProgram M N K blockM blockN blockK numStages) := rfl

/-- Negative control 1C (TileLang-side swapped `B` tile offsets): identical to
`tilelangGemmTemplate` except `T.copy(B[bx * block_N, k * block_K], B_shared)` swaps
the `k * block_K` and `bx * block_N` offsets on `B`. -/
def tilelangGemmSwappedBOffsetsTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def gemm_swapped_b(A, B, M, N, K, block_M, block_N, block_K, num_stages): {
    A: T.Tensor([M, K], T.float16);
    B: T.Tensor([K, N], T.float16);
    C = T.empty([M, N], T.float16);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared([block_M, block_K], T.float16);
      B_shared = T.alloc_shared([block_K, block_N], T.float16);
      C_local = T.alloc_fragment([block_M, block_N], T.float32);
      T.clear(C_local);
      for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
        T.copy(A[by * block_M, k * block_K], A_shared);
        T.copy(B[bx * block_N, k * block_K], B_shared);
        T.gemm(A_shared, B_shared, C_local)
      };
      T.copy(C_local, C[by * block_M, bx * block_N])
    };
    return C
  }
}

/-- Symbolically specialize `tilelangGemmSwappedBOffsetsTemplate` at problem dimensions
`(M, N, K)`, tile sizes `(blockM, blockN, blockK)`, and pipeline depth `numStages`. -/
def tilelangGemmSwappedBOffsets (M N K blockM blockN blockK numStages : Nat) :
    Except String Program :=
  tilelangGemmSwappedBOffsetsTemplate.bind
    [(`M, .integer M), (`N, .integer N), (`K, .integer K),
     (`block_M, .integer blockM), (`block_N, .integer blockN),
     (`block_K, .integer blockK), (`num_stages, .integer numStages)]

/-! ## Pair 2: Row-Wise Stable Softmax -/

/-- Call signature for row-wise stable Triton softmax (`X[M, B]`, `Scale[1]`, `Y[M, B]`,
BF16 global I/O with FP32 on-chip compute, matching `SoftmaxStable` output storage and
TileLang `T.bfloat16` global buffers + `T.float32` shared/fragment staging). -/
def tritonSoftmaxSignature : CallSignature where
  pointers := [("X", .bf16), ("Scale", .bf16), ("Y", .bf16)]
  scalars := []
  constexpr := ["B"]
  readPorts := ["X", "Scale"]
  writePorts := ["Y"]

/-- Parametric Triton row-wise stable softmax kernel using `tl.max`, `tl.exp2`, `tl.sum`, and `/`.
When `Scale[0] = log₂(e) = 1 / Real.log 2`, `tl.exp2((x - m) * s_log2e)` equals
`Real.exp (x - m)`, computing exact natural stable softmax. -/
def tritonSoftmaxKernelOn (X Scale Y : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature tritonSoftmaxSignature in triton {
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    x = tl.load(X + offs).to(tl.float32)
    s_log2e = tl.load(Scale + 0).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp2((x - m) * s_log2e)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(Y + offs, y.to(tl.bfloat16))
  }

def tritonSoftmaxKernel (B : Nat) : ComputeKernel :=
  tritonSoftmaxKernelOn ⟨"X"⟩ ⟨"Scale"⟩ ⟨"Y"⟩ B

/-- Negative control 2A (wrong normalization): omits dividing by the row sum `s`,
storing unnormalized shifted exponentials `e` directly into `Y`. -/
def tritonSoftmaxNoNormKernelOn (X Scale Y : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature tritonSoftmaxSignature in triton {
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    x = tl.load(X + offs).to(tl.float32)
    s_log2e = tl.load(Scale + 0).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp2((x - m) * s_log2e)
    tl.store(Y + offs, e.to(tl.bfloat16))
  }

def tritonSoftmaxNoNormKernel (B : Nat) : ComputeKernel :=
  tritonSoftmaxNoNormKernelOn ⟨"X"⟩ ⟨"Scale"⟩ ⟨"Y"⟩ B

/-- FP16-quantized exponential variant of `tritonSoftmaxKernel` (stable, max-shifted),
used alongside `tritonSoftmaxNoMaxFp16Kernel` to demonstrate why max subtraction matters
under finite-range FP16 rounding (`fp16OverflowModel`). -/
def tritonSoftmaxFp16KernelOn (X Scale Y : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature tritonSoftmaxSignature in triton {
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    x = tl.load(X + offs).to(tl.float32)
    s_log2e = tl.load(Scale + 0).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp2((x - m) * s_log2e).to(tl.float16)
    e32 = e.to(tl.float32)
    s = tl.sum(e32, axis=0)
    y = e32 / s
    tl.store(Y + offs, y.to(tl.bfloat16))
  }

def tritonSoftmaxFp16Kernel (B : Nat) : ComputeKernel :=
  tritonSoftmaxFp16KernelOn ⟨"X"⟩ ⟨"Scale"⟩ ⟨"Y"⟩ B

/-- Negative control 2B (omitted max-shift under FP16 quantization): identical to
`tritonSoftmaxFp16Kernel` except `x` is not shifted by `m = tl.max(x, axis=0)`. -/
def tritonSoftmaxNoMaxFp16KernelOn (X Scale Y : RegionName) (B : Nat) : ComputeKernel :=
  with_triton_signature tritonSoftmaxSignature in triton {
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    x = tl.load(X + offs).to(tl.float32)
    s_log2e = tl.load(Scale + 0).to(tl.float32)
    e = tl.exp2(x * s_log2e).to(tl.float16)
    e32 = e.to(tl.float32)
    s = tl.sum(e32, axis=0)
    y = e32 / s
    tl.store(Y + offs, y.to(tl.bfloat16))
  }

def tritonSoftmaxNoMaxFp16Kernel (B : Nat) : ComputeKernel :=
  tritonSoftmaxNoMaxFp16KernelOn ⟨"X"⟩ ⟨"Scale"⟩ ⟨"Y"⟩ B

/-- Genuine TileLang row-wise stable softmax quotation (`TL_ENABLE_FAST_MATH: False`),
staging BF16 `X[row, :]` and `Scale[0:1]` into FP32 shared memory via `T.copy`, computing
row max via `T.reduce_max`, shifted `T.exp2` via `T.Parallel`, row sum via `T.reduce_sum`,
and row normalization into BF16 `Y` via `T.Parallel`. -/
def tilelangSoftmaxTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def stable_softmax(X, Scale, M, B): {
    X: T.Tensor([M, B], T.bfloat16);
    Scale: T.Tensor([1], T.bfloat16);
    Y = T.empty([M, B], T.bfloat16);
    with T.Kernel(M, threads=128) as row: {
      x_shared = T.alloc_shared([B], T.float32);
      s_shared = T.alloc_shared([1], T.float32);
      e_frag = T.alloc_fragment([B], T.float32);
      m_frag = T.alloc_fragment([1], T.float32);
      sum_frag = T.alloc_fragment([1], T.float32);
      T.copy(X[row, :], x_shared);
      T.copy(Scale[0:1], s_shared);
      T.reduce_max(x_shared, m_frag, dim=0, clear=True);
      m = m_frag[0];
      s_log2e = s_shared[0];
      for j in T.Parallel(B): {
        e_frag[j] = T.exp2((x_shared[j] - m) * s_log2e)
      };
      T.reduce_sum(e_frag, sum_frag, dim=0, clear=True);
      denom = sum_frag[0];
      for j in T.Parallel(B): {
        Y[row, j] = e_frag[j] / denom
      }
    };
    return Y
  }
}

/-- Device statements of the specialized TileLang stable softmax kernel for width `B`. -/
def tilelangSoftmaxBody (B : Nat) : List Statement :=
  [ .assign (.variable `x_shared) (.call `T.alloc_shared [.pos (.list [.integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `s_shared) (.call `T.alloc_shared [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `e_frag) (.call `T.alloc_fragment [.pos (.list [.integer B]), .pos (.ident `T.float32)]),
    .assign (.variable `m_frag) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_frag) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_shared)],
    .invoke `T.copy [.pos (.index `Scale [.slice (some (.integer 0)) (some (.integer 1))]), .pos (.ident `s_shared)],
    .invoke `T.reduce_max [.pos (.ident `x_shared), .pos (.ident `m_frag),
      .keyword `dim (.integer 0), .keyword `clear (.boolean Bool.true)],
    .assign (.variable `m) (.index `m_frag [.atIndex (.integer 0)]),
    .assign (.variable `s_log2e) (.index `s_shared [.atIndex (.integer 0)]),
    .loop [`j] `T.Parallel [.pos (.integer B)]
      [ .assign (.index `e_frag [.atIndex (.ident `j)])
          (.call `T.exp2 [.pos (.binary .mul (.binary .sub (.index `x_shared [.atIndex (.ident `j)]) (.ident `m)) (.ident `s_log2e))]) ],
    .invoke `T.reduce_sum [.pos (.ident `e_frag), .pos (.ident `sum_frag),
      .keyword `dim (.integer 0), .keyword `clear (.boolean Bool.true)],
    .assign (.variable `denom) (.index `sum_frag [.atIndex (.integer 0)]),
    .loop [`j] `T.Parallel [.pos (.integer B)]
      [ .assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
          (.binary .div (.index `e_frag [.atIndex (.ident `j)]) (.ident `denom)) ] ]

/-- Explicit specialized TileLang softmax `Program` for dimensions `(M, B)`, definitionally
equal to `tilelangSoftmaxTemplate.bind [(`M, .integer M), (`B, .integer B)]`. -/
def tilelangSoftmaxProgram (M B : Nat) : Program :=
  { tilelangSoftmaxTemplate with
    definition := .direct ⟨`stable_softmax, [.required `X, .required `Scale], [
      .annotate `X (.list [.integer M, .integer B]) (.ident `T.bfloat16),
      .annotate `Scale (.list [.integer 1]) (.ident `T.bfloat16),
      .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M, .integer B]), .pos (.ident `T.bfloat16)]),
      .kernel [.pos (.integer M), .keyword `threads (.integer 128)] [`row] (tilelangSoftmaxBody B),
      .ret (.ident `Y)
    ]⟩ }

/-! ## Lowered `AlgKernel` views & frontend projection / admission theorems -/

abbrev tritonGemmAlg (N K BM BN BK numKTiles : Nat) : AlgKernel :=
  (tritonGemmKernel N K BM BN BK numKTiles).toAlgKernel

abbrev tritonGemmWrongTransAlg (N K BM BN BK numKTiles : Nat) : AlgKernel :=
  (tritonGemmWrongTransKernel N K BM BN BK numKTiles).toAlgKernel

abbrev tritonGemmDroppedKTileAlg (N K BM BN BK numKTiles : Nat) : AlgKernel :=
  (tritonGemmDroppedKTileKernel N K BM BN BK numKTiles).toAlgKernel

abbrev tritonSoftmaxAlg (B : Nat) : AlgKernel :=
  (tritonSoftmaxKernel B).toAlgKernel

abbrev tritonSoftmaxNoNormAlg (B : Nat) : AlgKernel :=
  (tritonSoftmaxNoNormKernel B).toAlgKernel

abbrev tritonSoftmaxFp16Alg (B : Nat) : AlgKernel :=
  (tritonSoftmaxFp16Kernel B).toAlgKernel

abbrev tritonSoftmaxNoMaxFp16Alg (B : Nat) : AlgKernel :=
  (tritonSoftmaxNoMaxFp16Kernel B).toAlgKernel

attribute [local simp] ComputeKernel.toAlgorithm? ComputeKernel.toAlgKernel
  ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm?
  ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?

@[simp] private theorem ok_bind {α β ε : Type _} (x : α) (f : α → Except ε β) :
    (Except.ok x : Except ε α) >>= f = f x := rfl

theorem tritonGemmKernel_projects (N K BM BN BK numKTiles : Nat) :
    (tritonGemmKernel N K BM BN BK numKTiles).toAlgorithm? =
      .ok (tritonGemmAlg N K BM BN BK numKTiles) := rfl

theorem tritonGemmWrongTransKernel_projects (N K BM BN BK numKTiles : Nat) :
    (tritonGemmWrongTransKernel N K BM BN BK numKTiles).toAlgorithm? =
      .ok (tritonGemmWrongTransAlg N K BM BN BK numKTiles) := rfl

theorem tritonGemmDroppedKTileKernel_projects (N K BM BN BK numKTiles : Nat) :
    (tritonGemmDroppedKTileKernel N K BM BN BK numKTiles).toAlgorithm? =
      .ok (tritonGemmDroppedKTileAlg N K BM BN BK numKTiles) := rfl

theorem tritonSoftmaxKernel_projects (B : Nat) :
    (tritonSoftmaxKernel B).toAlgorithm? = .ok (tritonSoftmaxAlg B) := rfl

theorem tritonSoftmaxNoNormKernel_projects (B : Nat) :
    (tritonSoftmaxNoNormKernel B).toAlgorithm? = .ok (tritonSoftmaxNoNormAlg B) := rfl

theorem tritonSoftmaxFp16Kernel_projects (B : Nat) :
    (tritonSoftmaxFp16Kernel B).toAlgorithm? = .ok (tritonSoftmaxFp16Alg B) := rfl

theorem tritonSoftmaxNoMaxFp16Kernel_projects (B : Nat) :
    (tritonSoftmaxNoMaxFp16Kernel B).toAlgorithm? = .ok (tritonSoftmaxNoMaxFp16Alg B) := rfl

/-- `tilelangGemmTemplate` is in the admitted TileLang subset and disables fast math. -/
theorem tilelangGemmTemplate_accepted : tilelangGemmTemplate.accepted = Bool.true := by
  decide +kernel

theorem tilelangGemmTemplate_fastMath_false : tilelangGemmTemplate.fastMath = some Bool.false := rfl

/-- The specialized TileLang GEMM loop body elaborates via `Statement.tileOp` to
`[T.copy, T.copy, T.gemm]` for every problem shape, tile size, and pipeline depth. -/
theorem tilelangGemmAt_loop_tileOps (M N K blockM blockN blockK numStages : Nat) :
    ((tilelangGemmAt M N K blockM blockN blockK numStages).bind fun p =>
      match p.definition with
      | .direct f =>
        let loops := f.body.flatMap fun
          | .kernel _ _ body => body.filter fun | .loop .. => Bool.true | _ => Bool.false
          | _ => []
        (loops.mapM Statement.loopForm).bind fun ls =>
          (ls.flatMap (·.body)).mapM Statement.tileOp
      | _ => .error "expected direct kernel").map (List.map (·.contract)) =
    .ok [`T.copy, `T.copy, `T.gemm] := rfl

/-- `tilelangGemmSwappedBOffsetsTemplate` is in the admitted TileLang subset and disables fast math. -/
theorem tilelangGemmSwappedBOffsetsTemplate_accepted :
    tilelangGemmSwappedBOffsetsTemplate.accepted = Bool.true := by
  decide +kernel

theorem tilelangGemmSwappedBOffsetsTemplate_fastMath_false :
    tilelangGemmSwappedBOffsetsTemplate.fastMath = some Bool.false := rfl

/-- The swapped-`B` regression template also elaborates to `[T.copy, T.copy, T.gemm]`, so
admission alone does not catch the wrong `T.copy` offset. -/
theorem tilelangGemmSwappedBOffsets_loop_tileOps (M N K blockM blockN blockK numStages : Nat) :
    ((tilelangGemmSwappedBOffsets M N K blockM blockN blockK numStages).bind fun p =>
      match p.definition with
      | .direct f =>
        let loops := f.body.flatMap fun
          | .kernel _ _ body => body.filter fun | .loop .. => Bool.true | _ => Bool.false
          | _ => []
        (loops.mapM Statement.loopForm).bind fun ls =>
          (ls.flatMap (·.body)).mapM Statement.tileOp
      | _ => .error "expected direct kernel").map (List.map (·.contract)) =
    .ok [`T.copy, `T.copy, `T.gemm] := rfl

/-- `tilelangSoftmaxTemplate` is in the admitted TileLang subset and disables fast math. -/
theorem tilelangSoftmaxTemplate_accepted : tilelangSoftmaxTemplate.accepted = Bool.true := by
  decide +kernel

theorem tilelangSoftmaxTemplate_fastMath_false :
    tilelangSoftmaxTemplate.fastMath = some Bool.false := rfl

/-- Symbolic `Program.bind` of `tilelangSoftmaxTemplate` reduces definitionally to
`tilelangSoftmaxProgram M B` for every `M B : Nat`. -/
theorem tilelangSoftmax_bind_eq (M B : Nat) :
    tilelangSoftmaxTemplate.bind [(`M, .integer M), (`B, .integer B)] =
      .ok (tilelangSoftmaxProgram M B) := rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem tilelangSoftmaxProgram_tma (M B : Nat) :
    (tilelangSoftmaxProgram M B).tmaSourcesAccepted = Bool.true := by
  simp [Program.tmaSourcesAccepted, tilelangSoftmaxProgram, tilelangSoftmaxTemplate,
    tilelangSoftmaxBody, checkProcedure, hasCopy]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK
  from VeriTile.TileLang.DSL.Accepted in
private theorem valueOK_int (c) (k : Nat) : valueOK .tileLang c [] (.integer k) = Bool.true := by
  simp [valueOK]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem callsEmpty_int (k : Nat) : callsEmpty (.integer k) = Bool.false := by
  simp [callsEmpty]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK
  from VeriTile.TileLang.DSL.Accepted in
set_option maxRecDepth 8192 in
theorem tilelangSoftmaxProgram_accepted (M B : Nat) :
    (tilelangSoftmaxProgram M B).accepted = Bool.true := by
  have htma := tilelangSoftmaxProgram_tma M B
  have hnc : (tilelangSoftmaxProgram M B).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hX : staticOK .tileLang (.annotate `X (.list [.integer M, .integer B]) (.ident `T.bfloat16)) =
      Bool.true := by
    simp [staticOK, valueOK, valueOK_int]; decide
  have hS : staticOK .tileLang (.annotate `Scale (.list [.integer 1]) (.ident `T.bfloat16)) =
      Bool.true := by
    simp [staticOK, valueOK, valueOK_int]; decide
  have hY : staticOK .tileLang (.assign (.variable `Y)
      (.call `T.empty [.pos (.list [.integer M, .integer B]), .pos (.ident `T.bfloat16)])) =
      Bool.true := by
    simp only [staticOK, valueOK, argOK, valueOK_int,
      List.attach, List.attachWith, List.pmap, List.all, Bool.and_true]
    with_unfolding_all rfl
  have hK : staticOK .tileLang (.kernel [.pos (.integer M), .keyword `threads (.integer 128)]
      [`row] (tilelangSoftmaxBody B)) = Bool.false := by
    simp [staticOK]
  have hlaunch : launchOK .tileLang [] (.kernel [.pos (.integer M), .keyword `threads (.integer 128)]
      [`row] (tilelangSoftmaxBody B)) = Bool.true := by
    simp only [launchOK, tilelangSoftmaxBody, statementOK, topAllocationOK, valueOK, argOK, indexOK,
      valueOK_int, List.attach, List.attachWith, List.pmap, List.all, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hempty : stmtCallsEmpty (.kernel [.pos (.integer M), .keyword `threads (.integer 128)]
      [`row] (tilelangSoftmaxBody B)) = Bool.false := by
    simp only [tilelangSoftmaxBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      callsEmpty_int, List.attach, List.attachWith, List.pmap, List.any, Bool.or_false, Bool.false_or]
    with_unfolding_all rfl
  have hassign : assignedNames (.kernel [.pos (.integer M), .keyword `threads (.integer 128)]
      [`row] (tilelangSoftmaxBody B)) =
      [`row, `x_shared, `s_shared, `e_frag, `m_frag, `sum_frag, `m, `s_log2e, `j, `denom, `j] := by
    simp [tilelangSoftmaxBody, assignedNames]
  have hdir : directOK .tileLang []
      ⟨`stable_softmax, [.required `X, .required `Scale], [
        .annotate `X (.list [.integer M, .integer B]) (.ident `T.bfloat16),
        .annotate `Scale (.list [.integer 1]) (.ident `T.bfloat16),
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M, .integer B]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer M), .keyword `threads (.integer 128)] [`row] (tilelangSoftmaxBody B),
        .ret (.ident `Y)
      ]⟩ = Bool.true := by
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hX, hS, hY, hK, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  have hmode : (tilelangSoftmaxProgram M B).mode = .tileLang := rfl
  have hlay : (tilelangSoftmaxProgram M B).layouts = [] := rfl
  have hjit : (tilelangSoftmaxProgram M B).jit =
      some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) Bool.false] := rfl
  have hdef : (tilelangSoftmaxProgram M B).definition =
      .direct ⟨`stable_softmax, [.required `X, .required `Scale], [
        .annotate `X (.list [.integer M, .integer B]) (.ident `T.bfloat16),
        .annotate `Scale (.list [.integer 1]) (.ident `T.bfloat16),
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M, .integer B]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer M), .keyword `threads (.integer 128)] [`row] (tilelangSoftmaxBody B),
        .ret (.ident `Y)
      ]⟩ := rfl
  rw [hmode, hlay, hjit, hdef]
  simp only [Id.run, pure, List.map, List.all, List.any, Option.getD_some,
    Bool.and_true, Bool.true_and, Bool.not_false, hdir]
  have hopt : optionsOK [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) Bool.false] = Bool.true := by
    decide
  have hname : sourceIdentifier `stable_softmax = Bool.true := by decide
  have hparams : parametersOK .tileLang [.required `X, .required `Scale] = Bool.true := by decide
  have hnd : ([] : List Name).Nodup := List.nodup_nil
  simp only [hopt, hname, hparams, hnd, decide_true, Bool.and_self, ↓reduceIte]
  rfl

theorem tilelangSoftmaxProgram_fastMath_false (M B : Nat) :
    (tilelangSoftmaxProgram M B).fastMath = some Bool.false := rfl

set_option maxRecDepth 8192 in
/-- Every specialized TileLang softmax program elaborates via `Program.tileOps` to the
four signed A5 tile-operator contracts `[T.copy, T.copy, T.reduce_max, T.reduce_sum]`. -/
theorem tilelangSoftmaxProgram_tileOps (M B : Nat) :
    ((tilelangSoftmaxProgram M B).tileOps).map (List.map (·.contract)) =
      .ok [`T.copy, `T.copy, `T.reduce_max, `T.reduce_sum] := by
  unfold Program.tileOps
  rw [tilelangSoftmaxProgram_accepted M B]
  simp only [tilelangSoftmaxProgram, tilelangSoftmaxTemplate, tilelangSoftmaxBody,
    ↓reduceIte, Except.map,
    List.flatMap, List.map, Statement.tileOps, List.attach, List.attachWith, List.pmap]
  rfl

#axiomsClean tritonGemmKernel_projects
#axiomsClean tritonGemmWrongTransKernel_projects
#axiomsClean tritonGemmDroppedKTileKernel_projects
#axiomsClean tritonSoftmaxKernel_projects
#axiomsClean tritonSoftmaxNoNormKernel_projects
#axiomsClean tritonSoftmaxFp16Kernel_projects
#axiomsClean tritonSoftmaxNoMaxFp16Kernel_projects
#axiomsClean tilelangGemmTemplate_accepted
#axiomsClean tilelangGemmAt_bind_eq
#axiomsClean tilelangGemmAt_loop_tileOps
#axiomsClean tilelangGemmSwappedBOffsetsTemplate_accepted
#axiomsClean tilelangGemmSwappedBOffsets_loop_tileOps
#axiomsClean tilelangSoftmaxTemplate_accepted
#axiomsClean tilelangSoftmax_bind_eq
#axiomsClean tilelangSoftmaxProgram_accepted
#axiomsClean tilelangSoftmaxProgram_tileOps

/--
info: Trust assumptions used by tritonGemmKernel_projects:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonGemmKernel_projects

/--
info: Trust assumptions used by tritonSoftmaxKernel_projects:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonSoftmaxKernel_projects

/--
info: Trust assumptions used by tilelangGemmAt_loop_tileOps:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelangGemmAt_loop_tileOps

/--
info: Trust assumptions used by tilelangSoftmaxProgram_tileOps:
  none
-/
#guard_msgs in
#print_trust_assumptions tilelangSoftmaxProgram_tileOps

end VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax
