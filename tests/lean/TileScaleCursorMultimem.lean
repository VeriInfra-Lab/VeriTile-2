import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.MultimemCutMeta
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). End-to-end positive witnesses and fail-closed negative controls for the
strictly additive `T.multimem_st` cursor cut and universal fail-closed refusal of
`T.multimem_ld_reduce` (`VeriTile.TileLang.Scale.MultimemCut`,
`VeriTile.TileLang.Scale.MultimemCutMeta`), leaving every existing `VeriTile/` module untouched.

Coverage:
- **Positive CTA witnesses (`T.multimem_st` on the three pin-admissible dtypes only):**
  1. `T.multimem_st(acc, mcast_buf[offset : offset + block_N])` across `W = 2` and `W = 3` ranks
     on `.bf16`, `.fp16`, and `.fp32` (symbolic `u, v : ℝ`, pure typed bit-copy with zero
     arithmetic), proving exact local plain loads from `acc`, exact W1 plain broadcast stores to
     every replica `0 .. W - 1`, and clean resumption with reserved bindings cleared.
- **Positive multi-thread ownership witnesses (`src/op/multimem.cc:311-341`):**
  2. Disjoint per-thread element ownership across `B = 2` threads on a whole 4-element `.bf16`
     `local.fragment` (thread 0 owns `[0, 1]`, thread 1 owns `[2, 3]`) and `.fp16` whole fragment;
     `.thread` on `.fp32` is refused fail-closed (`neg_st_thread_fp32_refused`, probe `p6`).
- **Program-layer & metatheorem witnesses (concrete, zero open premises):**
  3. `Cursor.programWithMultimem` (local `T.alloc_fragment` prefix + `T.multimem_st` cut),
     `Nested.programWithMultimem` (branch-nested `T.multimem_st`), `Unroll.programWithMultimem`
     (`T.serial`-loop-nested `T.multimem_st`), concrete `FootprintSound` across all three layers,
     concrete frozen-program agreement instantiations across `Cursor`, `Nested`, and `Unroll`, and
     W1 no-`SyncEdge`.
- **Fail-closed negative controls (exact refusal strings):**
  4. Universal refusal of `T.multimem_ld_reduce` (`.bf16` `oneShot` shape, `.int`, `.fp32`, and
     non-`ADD` reduce ops) with exact FP-track refusal (`#1677`–`#1691`, zenan);
  5. Unsupported dtypes on `T.multimem_st` (`.int`, `.real`, `.bool`, `.f8e4`, `.f8e5`);
  6. `.thread` on `.fp32` refused fail-closed (`neg_st_thread_fp32_refused`, probe `p6`);
  7. Non-`local.fragment` source buffers refused fail-closed (`neg_st_non_fragment_src`: probes
     `p3` shared source and `p4` local-rank global source, plus foreign-rank global and
     foreign-CTA fragment sources);
  8. Subslice / non-zero-offset sources and odd last extent on packed 16-bit sources refused
     fail-closed (`neg_st_subslice_and_odd_extent`: probes `p5` CTA on `acc4[2:4]`, `p5t` thread 0
     on `acc4[2:4]`, prefix subslice `acc4[0:2]`, and 2D `[2, 3]` fragment with even total count
     `6` but odd last extent `3`);
  9. Thread-ownership controls including the thread-0 vs thread-5 probe on a 2-element `.bf16`
     slice (`thread 0` succeeds with `load acc[0]`, `thread 5` is refused with no owned element),
     missing `#block_threads`, `t ≥ B`, odd 1D `[3]` `.bf16`, and `.group`/`.rank` agents;
  10. Packed 16-bit multicast destination physical-buffer checks
      (`ValidatePacked16BitPhysicalBuffers`, `src/op/multimem.cc:250-304`):
      - `d1`: odd start offset (`mcast_buf[5:7]`) refused on `.bf16` (`.cta` and `.thread`) and
        `.fp16`, with `headEmission = none`;
      - `d2`: odd varying leading stride (`f22` `[2, 2]` to `m33[0:2, 0:2]`, stride `3`) refused
        on `.bf16` (`.cta` and `.thread`) and `.fp16`, with `headEmission = none`;
      - `d3`: non-contiguous last dimension on matching-rank strided 1D views (`acc` `[2]` to
        `m_strided3` stride `3` and `m_strided4` even stride `4 ≠ 1`) refused on `.bf16` (`.cta`
        and `.thread`) with `headEmission = none`;
      - Positive controls: `.fp32` `.cta` remains admitted on odd start offset (`mcast_buf[5:7]`),
        odd leading stride (`m33[0:2, 0:2]`), and `[2, 3]`; `.bf16` `.cta` is admitted on even
        leading stride (`m44[0:2, 0:2]`); and `.bf16` (`.cta` and `.thread`) is admitted on a
        non-varying leading dimension (`f12` `[1, 2]` to `m33[0:1, 0:2]`, extent `1`, stride `3`);
  11. Matching region rank (`src/op/multimem.cc:429-434`):
      - Negative controls (`neg_st_rank_mismatch_refused`): `bf16` `acc` (`[2]`) to `m44[1, 0:2]`
        (`.cta`, `.thread`, and `.fp16` `.cta`), `fp32` `acc` (`[2]`) to `m33[0:2, 0]` (`.cta`),
        `bf16` `acc` (`[2]`) to `m33[0:2, 0]` and `m44[0:2, 0]` (`.cta` and `.thread`), and
        reverse 2D-to-1D (`f12` to `mcast_buf[4:6]`, `f22` to `mcast_buf[4:8]`) are all refused
        with exact `MultimemCut.rankMismatchRefusal` and `headEmission = none`;
      - Positive same-rank scalar-indexed controls (`pos_st_same_rank_scalar_indexed`,
        `pos_st_extent1_scalar_indexed_src`): `bf16` `f12` (`[1, 2]`) and extent-1 scalar-indexed
        source `f12[0, 0:2]` to `m44[1, 0:2]` (`.cta` and `.thread` traces) and `m33[2, 0:2]`,
        `fp32` `f21` (`[2, 1]`) to `m33[0:2, 0]` (`.cta` trace), alongside same-rank boundary
        refusals (`bf16` `f22[0, 0:2]` to `m44[1, 0:2]` non-whole source, `bf16` `f21` to
        `m33[0:2, 0]` odd last extent, `bf16` `f12` to `m33[1, 0:2]` odd start offset);
  12. Non-global destination, foreign-rank destination, dtype/shape/arity mismatch, empty fragment,
      and zero/missing world size. -/

namespace VeriTile.Tests.TileScaleCursorMultimem
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta (r bx : Nat) : Cta := ⟨r, [bx]⟩

private def ctaWorker (r bx : Nat) (allocs : List Allocation := []) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative,
     allocs, cta := cta r bx, storage := fun | .str .anonymous s => s | n => n.toString }, none⟩

private def threadWorker (r bx t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative,
     allocs := [], cta := cta r bx }, some (0, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def globalBuf (r : Nat) (name : String) (shape : List Nat) (dtype : TileDType)
    (int64 : Bool := Bool.false) : Expr.Scalar :=
  .region ⟨⟨.global r, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, int64⟩

private def stridedGlobalBuf (r : Nat) (name : String) (axes : List Expr.Axis) (dtype : TileDType) :
    Expr.Scalar :=
  .region ⟨⟨.global r, ⟨name⟩, 0⟩, axes, dtype, Bool.false⟩

private def fragBuf (r bx : Nat) (name : String) (shape : List Nat) (dtype : TileDType)
    (int64 : Bool := Bool.false) : Expr.Scalar :=
  .region ⟨⟨.fragment (cta r bx), ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, int64⟩

private def sharedBuf (r bx : Nat) (name : String) (shape : List Nat) (dtype : TileDType) :
    Expr.Scalar :=
  .region ⟨⟨.shared (cta r bx), ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Frame for rank `r` of `W`, CTA `bx`, with `mcast_buf`, `mcast2x3`, `m33`, `m44`, `result`,
`acc`, `acc4`, `acc3`, `acc0`, `acc2x3`, `f22`, `f12`, `f21`, `m_strided3`, `m_strided4`,
`acc_f32`, `sh_buf`, `foreign_buf`, `foreign_frag`, scalar `offset`, and optional
`#block_threads`. -/
def testFrame (W r bx : Nat) (dtype : TileDType) (offsetVal : Nat := 2)
    (includeRanks : Bool := Bool.true) (blockThreads : Option Nat := none) : Expr.Frame :=
  { memory := .single default
    fixed := [`bx, `offset, `mcast_buf, `mcast2x3, `m33, `m44, `result,
      `acc, `acc4, `acc3, `acc0, `acc2x3, `f22, `f12, `f21, `m_strided3, `m_strided4]
    floats := none
    names := (if includeRanks then [(MemCut.ranksName, Expr.Scalar.integer W)] else []) ++
      (match blockThreads with
       | some B => [(SyncCut.threadsName, Expr.Scalar.integer B)]
       | none => []) ++
      [(`bx, .integer bx),
       (`offset, .integer offsetVal),
       (`mcast_buf, globalBuf r "mcast_buf" [12] dtype),
       (`mcast2x3, globalBuf r "mcast2x3" [2, 3] dtype),
       (`m33, globalBuf r "m33" [3, 3] dtype),
       (`m44, globalBuf r "m44" [4, 4] dtype),
       (`result, globalBuf r "result" [12] dtype),
       (`foreign_buf, globalBuf (r + 1) "mcast_buf" [12] dtype),
       (`acc, fragBuf r bx "acc" [2] dtype),
       (`acc4, fragBuf r bx "acc4" [4] dtype),
       (`acc3, fragBuf r bx "acc3" [3] dtype),
       (`acc0, fragBuf r bx "acc0" [0] dtype),
       (`acc2x3, fragBuf r bx "acc2x3" [2, 3] dtype),
       (`f22, fragBuf r bx "f22" [2, 2] dtype),
       (`f12, fragBuf r bx "f12" [1, 2] dtype),
       (`acc_f32, fragBuf r bx "acc_f32" [2] .fp32),
       (`foreign_frag, fragBuf r (bx + 1) "foreign_frag" [2] dtype),
       (`sh_buf, sharedBuf r bx "sh_buf" [2] dtype),
       (`f21, fragBuf r bx "f21" [2, 1] dtype),
       (`m_strided3, stridedGlobalBuf r "m_strided3" [⟨2, 3⟩] dtype),
       (`m_strided4, stridedGlobalBuf r "m_strided4" [⟨2, 4⟩] dtype)] }

/-- Slice `bx * block_N : (bx + 1) * block_N` (modeled on `oneShot` in `Kernels.lean`). -/
def oneShotSlice (blockN : Nat) : Index :=
  .slice
    (some (.binary .mul (.ident `bx) (.integer blockN)))
    (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer blockN)))

/-- `T.multimem_ld_reduce` call shape (modeled on `oneShot` in `Kernels.lean:58-62`). -/
def oneShotLdReduce (blockN : Nat) (op : Value := .ident `T.MultimemReduceOp.ADD) : Statement :=
  .invoke `T.multimem_ld_reduce [
    .pos (.index `mcast_buf [oneShotSlice blockN]),
    .pos (.ident `acc),
    .keyword `reduce_op op
  ]

/-- Slice `offset : offset + block_N` (modeled on `twoShot` in `Kernels.lean`). -/
def twoShotSlice (blockN : Nat) : Index :=
  .slice
    (some (.ident `offset))
    (some (.binary .add (.ident `offset) (.integer blockN)))

/-- `T.multimem_st` call shape (modeled on `twoShot` in `Kernels.lean:87`). -/
def twoShotSt (blockN : Nat) (srcName : Name := `acc) : Statement :=
  .invoke `T.multimem_st [
    .pos (.ident srcName),
    .pos (.index `mcast_buf [twoShotSlice blockN])
  ]

/-- Local `T.alloc_fragment` allocating `acc` with dtype `T.bfloat16`. -/
def allocAccBf16 (blockN : Nat) : Statement :=
  .assign (.variable `acc)
    (.call `T.alloc_fragment [.pos (.tuple [.integer blockN]), .pos (.ident `T.bfloat16)])

def z1 : Statement := .assign (.variable `z) (.integer 1)

/-- Drive a cursor step by step through `Cursor.cutAfterWithMultimem`, recording every emitted
`(Event, AccessValue)` pair and the final `(todo, hasReservedBindings)`. -/
noncomputable def trace (w : Worker) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup MultimemCut.elemName).isSome ||
                                (p.names.lookup MultimemCut.rankName).isSome ||
                                (p.names.lookup MultimemCut.accName).isSome))
  | vs :: rest, p =>
    match p.cutAfterWithMultimem w layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) =>
      match k vs with
      | .ok p' =>
        let r := trace w rest p'
        ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def bfCell (x : ℝ) : Option MemCell := some (.of .bf16 (some x))
def fp16Cell (x : ℝ) : Option MemCell := some (.of .fp16 (some x))
def fp32Cell (x : ℝ) : Option MemCell := some (.of .fp32 (some x))

/-! ## 1. Positive CTA Witnesses: `T.multimem_st` on `.bf16`, `.fp16`, `.fp32` (`W = 2`, `W = 3`) -/

/-- `W = 2`, `offset = 4`, `block_N = 2`, `.bf16` symbolic values `u, v : ℝ`: exact local plain
loads from `acc[0..1]` and W1 plain broadcast stores to ranks `0, 1`, resuming cleanly at `z = 1`. -/
theorem st_w2_bf16 (u v : ℝ) :
    trace (ctaWorker 0 0)
        [[bfCell u], [], [],
         [bfCell v], [], []]
        (Cursor.start (testFrame 2 0 0 .bf16 4) [twoShotSt 2, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some v))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some v)))],
       some ([z1], Bool.false)) := by
  rfl'

/-- `W = 3`, `offset = 4`, `block_N = 2`, `.bf16` symbolic values `u, v : ℝ`: exact local plain
loads from `acc[0..1]` and W1 plain broadcast stores to every rank `0, 1, 2`. -/
theorem st_w3_bf16 (u v : ℝ) :
    trace (ctaWorker 2 0)
        [[bfCell u], [], [], [],
         [bfCell v], [], [], []]
        (Cursor.start (testFrame 3 2 0 .bf16 4) [twoShotSt 2, z1]) =
      ([(.access .load ⟨.fragment (cta 2 0), ⟨"acc"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u))),
        (.access .store ⟨.global 2, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u))),
        (.access .load ⟨.fragment (cta 2 0), ⟨"acc"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some v))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some v))),
        (.access .store ⟨.global 2, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some v)))],
       some ([z1], Bool.false)) := by
  rfl'

/-- `W = 2`, `offset = 4`, `block_N = 2`, `.fp16` symbolic values `u, v : ℝ`: pure typed bit-copy
broadcast across ranks `0, 1`. -/
theorem st_w2_fp16 (u v : ℝ) :
    trace (ctaWorker 1 0)
        [[fp16Cell u], [], [],
         [fp16Cell v], [], []]
        (Cursor.start (testFrame 2 1 0 .fp16 4) [twoShotSt 2, z1]) =
      ([(.access .load ⟨.fragment (cta 1 0), ⟨"acc"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .fp16 (some u))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .fp16 (some u))),
        (.access .load ⟨.fragment (cta 1 0), ⟨"acc"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .fp16 (some v))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .fp16 (some v)))],
       some ([z1], Bool.false)) := by
  rfl'

/-- `W = 2`, `offset = 4`, `block_N = 2`, `.fp32` symbolic values `u, v : ℝ`: pure typed bit-copy
broadcast across ranks `0, 1`. -/
theorem st_w2_fp32 (u v : ℝ) :
    trace (ctaWorker 0 0)
        [[fp32Cell u], [], [],
         [fp32Cell v], [], []]
        (Cursor.start (testFrame 2 0 0 .fp32 4) [twoShotSt 2, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .fp32 (some u))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .fp32 (some u))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .fp32 (some v))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .fp32 (some v)))],
       some ([z1], Bool.false)) := by
  rfl'

/-! ## 2. Positive Multi-Thread Ownership Witnesses (`src/op/multimem.cc:311-341`) -/

/-- `W = 2`, `B = 2` threads, `4` `.bf16` elements (`2` `bf16x2` pairs): thread 0 owns `[0, 1]`
and thread 1 owns `[2, 3]` (strictly disjoint, one owner per element). -/
theorem st_thread_bf16_disjoint (u0 u1 u2 u3 : ℝ) :
    let f := testFrame 2 0 0 .bf16 4 Bool.true (some 2)
    trace (threadWorker 0 0 0) [[bfCell u0], [], [], [bfCell u1], [], []]
        (Cursor.start f [twoShotSt 4 `acc4, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"acc4"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"acc4"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some u1))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some u1)))],
       some ([z1], Bool.false)) ∧
    trace (threadWorker 0 0 1) [[bfCell u2], [], [], [bfCell u3], [], []]
        (Cursor.start f [twoShotSt 4 `acc4, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"acc4"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 6⟩ .plain, .store (.of .bf16 (some u2))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 6⟩ .plain, .store (.of .bf16 (some u2))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"acc4"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 7⟩ .plain, .store (.of .bf16 (some u3))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 7⟩ .plain, .store (.of .bf16 (some u3)))],
       some ([z1], Bool.false)) := by
  refine ⟨by rfl', by rfl'⟩

/-- `W = 2`, `B = 2` threads, `4` `.fp16` elements (`2` `f16x2` pairs): thread 0 owns `[0, 1]`
and thread 1 owns `[2, 3]` (strictly disjoint, one owner per element). -/
theorem st_thread_fp16_disjoint (u0 u1 u2 u3 : ℝ) :
    let f := testFrame 2 0 0 .fp16 4 Bool.true (some 2)
    trace (threadWorker 0 0 0) [[fp16Cell u0], [], [], [fp16Cell u1], [], []]
        (Cursor.start f [twoShotSt 4 `acc4, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"acc4"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .fp16 (some u0))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .fp16 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"acc4"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .fp16 (some u1))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .fp16 (some u1)))],
       some ([z1], Bool.false)) ∧
    trace (threadWorker 0 0 1) [[fp16Cell u2], [], [], [fp16Cell u3], [], []]
        (Cursor.start f [twoShotSt 4 `acc4, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"acc4"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 6⟩ .plain, .store (.of .fp16 (some u2))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 6⟩ .plain, .store (.of .fp16 (some u2))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"acc4"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 7⟩ .plain, .store (.of .fp16 (some u3))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 7⟩ .plain, .store (.of .fp16 (some u3)))],
       some ([z1], Bool.false)) := by
  refine ⟨by rfl', by rfl'⟩

/-! ## 3. `Cursor`, `Nested`, and `Unroll` Program Witnesses + Concrete Metatheorems -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- `Cursor.programWithMultimem` runs a local `T.alloc_fragment` prefix (`.bf16`) and cuts at
`T.multimem_st` (emitting the plain load of `acc[0]`). -/
theorem cursor_programWithMultimem_st :
    let w := ctaWorker 0 1 [⟨`acc, .fragment (.tuple [.integer 2]) (.ident `T.bfloat16)⟩]
    let f0 : Expr.Frame :=
      { memory := .single default
        fixed := [`offset, `mcast_buf]
        floats := none
        names := [(MemCut.ranksName, .integer 3),
                  (`offset, .integer 4),
                  (`mcast_buf, globalBuf 0 "mcast_buf" [12] .bf16)] }
    let p0 := Cursor.start f0 [allocAccBf16 2, twoShotSt 2, z1]
    headEmission ((Cursor.programWithMultimem w layout).next (.ok p0) (.single default)) =
      some (.cta (cta 0 1), .access .load ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain, .noValue) := by
  rfl'

/-- Branch-nested `T.multimem_st` (`.bf16`) resolves through `Nested.programWithMultimem`. -/
theorem nested_programWithMultimem_branch :
    headEmission ((Nested.programWithMultimem (ctaWorker 0 1) layout).next
        (.ok (Cursor.start (testFrame 3 0 1 .bf16 4)
          [.branch (.boolean Bool.false) [] [twoShotSt 2]]))
        (.single default)) =
      some (.cta (cta 0 1), .access .load ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain, .noValue) := by
  rfl'

/-- `T.serial`-loop-nested `T.multimem_st` (`.bf16`) resolves through
`Unroll.programWithMultimem`. -/
theorem unroll_programWithMultimem_loop :
    let loopSt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [twoShotSt 2]
    headEmission ((Unroll.programWithMultimem (ctaWorker 0 1) layout).next
        (.ok (Cursor.start (testFrame 3 0 1 .bf16 4) [loopSt])) (.single default)) =
      some (.cta (cta 0 1), .access .load ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain, .noValue) := by
  rfl'

/-- Concrete scoped frame on rank `0`, CTA `1` for zero-premise `FootprintSound` instantiation. -/
def scopedFrame : Expr.Frame :=
  { memory := .single default
    fixed := [`offset, `mcast_buf, `acc]
    floats := none
    names := [(MemCut.ranksName, .integer 3),
              (`offset, .integer 4),
              (`mcast_buf, globalBuf 0 "mcast_buf" [12] .bf16),
              (`acc, fragBuf 0 1 "acc" [2] .bf16)] }

private theorem scopedFrame_scoped :
    Expr.Scoped (ctaWorker 0 1).agent scopedFrame.names := by
  intro n r hm
  simp only [scopedFrame, globalBuf, fragBuf, List.mem_cons, List.not_mem_nil, or_false,
    Prod.mk.injEq, reduceCtorEq, and_false, false_or, Expr.Scalar.region.injEq] at hm
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> decide

/-- Concrete `FootprintSound` instantiation across all three layers (`Cursor`, `Nested`, `Unroll`)
with `Expr.Scoped` discharged concretely (zero open premises). -/
theorem programWithMultimem_footprintSound :
    let p := Cursor.start scopedFrame [twoShotSt 2, z1]
    ((Cursor.programWithMultimem (ctaWorker 0 1) layout).segment (.ok p)).FootprintSound ∧
    ((Nested.programWithMultimem (ctaWorker 0 1) layout).segment (.ok p)).FootprintSound ∧
    ((Unroll.programWithMultimem (ctaWorker 0 1) layout).segment (.ok p)).FootprintSound := by
  have ha : AllocsScoped (ctaWorker 0 1) := fun _ h => by cases h
  have hk := contractsSound (ctaWorker 0 1)
  have hs : ∀ p', (Except.ok (Cursor.start scopedFrame [twoShotSt 2, z1]) : Except String Cursor) =
      .ok p' → Expr.Scoped (ctaWorker 0 1).agent p'.names := by
    intro p' h
    cases h
    exact scopedFrame_scoped
  exact ⟨Cursor.programWithMultimem_sound_lib hk ha layout _ hs,
         Nested.programWithMultimem_sound_lib hk ha layout _ hs,
         Unroll.programWithMultimem_sound_lib hk ha layout _ hs⟩

/-- Concrete frozen-program agreement instantiations calling `Cursor.programWithMultimem_eq_program`,
`Nested.programWithMultimem_eq_program`, and `Unroll.programWithMultimem_eq_program` on a concrete
non-multimem body containing plain assignments, a branch, and a `T.serial` loop. -/
theorem frozen_program_agreement_concrete :
    let w := ctaWorker 0 1
    let body : List Statement :=
      [.branch (.boolean Bool.true) [z1] [],
       .loop [`i] `T.serial [.pos (.integer 2)] [z1]]
    let p := Cursor.start scopedFrame body
    ((Cursor.programWithMultimem w layout).segment (.ok p) =
        (Cursor.program w layout).segment (.ok p) ∧
      ∀ σ, (Cursor.programWithMultimem w layout).next (.ok p) σ =
        (Cursor.program w layout).next (.ok p) σ) ∧
    ((Nested.programWithMultimem w layout).segment (.ok p) =
        (Nested.program w layout).segment (.ok p) ∧
      ∀ σ, (Nested.programWithMultimem w layout).next (.ok p) σ =
        (Nested.program w layout).next (.ok p) σ) ∧
    ((Unroll.programWithMultimem w layout).segment (.ok p) =
        (Unroll.program w layout).segment (.ok p) ∧
      ∀ σ, (Unroll.programWithMultimem w layout).next (.ok p) σ =
        (Unroll.program w layout).next (.ok p) σ) := by
  have hno : MultimemCut.noMultimemList
      [.branch (.boolean Bool.true) [z1] [],
       .loop [`i] `T.serial [.pos (.integer 2)] [z1]] :=
    ⟨⟨⟨trivial, trivial⟩, trivial⟩, ⟨⟨trivial, trivial⟩, trivial⟩⟩
  exact ⟨Cursor.programWithMultimem_eq_program _ _ _ hno,
         Nested.programWithMultimem_eq_program _ _ _ hno,
         Unroll.programWithMultimem_eq_program _ _ _ hno⟩

/-- W1 no-`SyncEdge` witness instantiated directly on `T.multimem_st` load and broadcast replica
store emissions (`.bf16`). -/
theorem multimem_st_witness_no_syncEdge (u : ℝ) (reach : ShmemReach) (qAddr : Addr)
    (other : Agent × Event) :
    ¬ SyncEdge reach qAddr
        (.cta (cta 0 1), .access .load ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain) other ∧
    ¬ SyncEdge reach qAddr other
        (.cta (cta 0 1), .access .load ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain) ∧
    ¬ SyncEdge reach qAddr
        (.cta (cta 0 1), .access .store ⟨.global 2, ⟨"mcast_buf"⟩, 4⟩ .plain) other ∧
    ¬ SyncEdge reach qAddr other
        (.cta (cta 0 1), .access .store ⟨.global 2, ⟨"mcast_buf"⟩, 4⟩ .plain) := by
  have h1 : ∃ k, (Cursor.start (testFrame 3 0 1 .bf16 4) []).resolveMultimemSt
      (twoShotSt 2) (.cta (cta 0 1))
      [.pos (.ident `acc), .pos (.index `mcast_buf [twoShotSlice 2])] =
      .ok (.emitGroup ⟨.cta (cta 0 1), .access .load ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain,
        .noValue⟩ [] k) := by
    exact ⟨_, by rfl'⟩
  obtain ⟨k1, hk1⟩ := h1
  have hno1 := (Cursor.resolveMultimemSt_no_syncEdge hk1).2.2.2.2 reach qAddr other
  let fSt := { testFrame 3 0 1 .bf16 4 with
    names := MultimemCut.bindState 0 3 (some (.float .bf16 (some u)))
      (testFrame 3 0 1 .bf16 4).names }
  have h2 : ∃ k, (Cursor.start fSt []).resolveMultimemSt (twoShotSt 2) (.cta (cta 0 1))
      [.pos (.ident `acc), .pos (.index `mcast_buf [twoShotSlice 2])] =
      .ok (.emitGroup ⟨.cta (cta 0 1), .access .store ⟨.global 2, ⟨"mcast_buf"⟩, 4⟩ .plain,
        .store (.of .bf16 (some u))⟩ [] k) := by
    exact ⟨_, by rfl'⟩
  obtain ⟨k2, hk2⟩ := h2
  have hno2 := (Cursor.resolveMultimemSt_no_syncEdge hk2).2.2.2.2 reach qAddr other
  exact ⟨hno1.1, hno1.2, hno2.1, hno2.2⟩

/-! ## 4. Fail-Closed Negative Controls (Exact Refusal Strings) -/

private noncomputable def cutResult (f : Expr.Frame) (s : Statement)
    (a : Agent := .cta (cta 0 1)) : Except String Unit :=
  match (Cursor.start f []).resolveCutWithMultimem s a layout with
  | .ok _ => .ok ()
  | .error e => .error e

/-- Negative 1: EVERY `T.multimem_ld_reduce` call — including `.bf16` `oneShot` (`ADD`), `.int`,
`.fp32`, and non-`ADD` reduce ops (`MAX`, `MIN`, `NONE`, `"XOR"`) — is refused fail-closed with
the exact FP-track refusal string. -/
theorem neg_ld_reduce_refused_all :
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2) =
      .error MultimemCut.ldReduceRefusal ∧
    cutResult (testFrame 2 0 1 .int) (oneShotLdReduce 2) =
      .error MultimemCut.ldReduceRefusal ∧
    cutResult (testFrame 3 0 1 .fp32) (oneShotLdReduce 2) =
      .error MultimemCut.ldReduceRefusal ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.ident `T.MultimemReduceOp.MAX)) =
      .error MultimemCut.ldReduceRefusal ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.ident `T.MultimemReduceOp.MIN)) =
      .error MultimemCut.ldReduceRefusal ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.ident `T.MultimemReduceOp.NONE)) =
      .error MultimemCut.ldReduceRefusal ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.string "XOR")) =
      .error MultimemCut.ldReduceRefusal := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 2: every dtype outside `{.fp32, .fp16, .bf16}` (`src/op/multimem.cc:35-43`) —
including `.int` (`int32`), `.real`, `.bool`, `.f8e4`, and `.f8e5` — is refused fail-closed on
`T.multimem_st`. -/
theorem neg_st_int32_refused :
    cutResult (testFrame 2 0 1 .int 4) (twoShotSt 2) =
      .error "unsupported multimem_st dtype (expected fp32, fp16, or bf16)" ∧
    cutResult (testFrame 2 0 1 .real 4) (twoShotSt 2) =
      .error "unsupported multimem_st dtype (expected fp32, fp16, or bf16)" ∧
    cutResult (testFrame 2 0 1 .bool 4) (twoShotSt 2) =
      .error "unsupported multimem_st dtype (expected fp32, fp16, or bf16)" ∧
    cutResult (testFrame 2 0 1 .f8e4 4) (twoShotSt 2) =
      .error "unsupported multimem_st dtype (expected fp32, fp16, or bf16)" ∧
    cutResult (testFrame 2 0 1 .f8e5 4) (twoShotSt 2) =
      .error "unsupported multimem_st dtype (expected fp32, fp16, or bf16)" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 3 (`.thread` on `.fp32`, probe `p6`): `.thread` agents on `.fp32` `T.multimem_st`
are refused fail-closed (both thread 0 and thread 1 of `B = 2` on `fp32` `acc4`), while whole-CTA
`.cta` on `.fp32` remains admitted (`st_w2_fp32`). -/
theorem neg_st_thread_fp32_refused :
    let f := testFrame 2 0 0 .fp32 4 Bool.true (some 2)
    cutResult f (twoShotSt 4 `acc4) (.thread (cta 0 0) 0 0) =
      .error "multimem_st fp32 thread ownership requires inferred fragment layout" ∧
    cutResult f (twoShotSt 4 `acc4) (.thread (cta 0 0) 0 1) =
      .error "multimem_st fp32 thread ownership requires inferred fragment layout" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative 4 (Non-`local.fragment` sources, probes `p3` & `p4`, `src/op/multimem.cc:475-477`):
shared source (`p3`), local-rank global source (`p4`), foreign-rank global source, and foreign-CTA
fragment source are all refused fail-closed with the exact `local.fragment` refusal string. -/
theorem neg_st_non_fragment_src :
    let f := testFrame 2 0 0 .bf16 4
    cutResult f
      (.invoke `T.multimem_st [.pos (.ident `sh_buf), .pos (.index `mcast_buf [twoShotSlice 2])])
      (.cta (cta 0 0)) =
      .error "multimem_st source must be a local.fragment buffer" ∧
    cutResult f
      (.invoke `T.multimem_st
        [.pos (.index `result [.slice (some (.integer 0)) (some (.integer 2))]),
         .pos (.index `mcast_buf [twoShotSlice 2])])
      (.cta (cta 0 0)) =
      .error "multimem_st source must be a local.fragment buffer" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st
        [.pos (.index `foreign_buf [twoShotSlice 2]),
         .pos (.index `mcast_buf [twoShotSlice 2])]) =
      .error "multimem_st source must be a local.fragment buffer" ∧
    cutResult f
      (.invoke `T.multimem_st
        [.pos (.ident `foreign_frag), .pos (.index `mcast_buf [twoShotSlice 2])])
      (.cta (cta 0 0)) =
      .error "multimem_st source must be a local.fragment buffer" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 5 (Whole-fragment offset-0 & even last extent, probes `p5` & `p5t`,
`src/op/multimem.cc:228-244`):
- `p5`: CTA on `T.multimem_st(acc4[2:4], mcast_buf[4:6])` (`.bf16`) refused;
- `p5t`: thread 0 (`B = 2`) on `T.multimem_st(acc4[2:4], mcast_buf[4:6])` (`.bf16`) refused
  (never emits `load acc4[2]`);
- prefix subslice `acc4[0:2]` (offset `0`, not whole buffer) refused;
- 2D `[2, 3]` fragment (`total = 6` even, last extent `3` odd) on `.bf16` refused for both CTA
  and thread agents. -/
theorem neg_st_subslice_and_odd_extent :
    let f := testFrame 2 0 0 .bf16 4 Bool.true (some 2)
    let sub24 : Statement := .invoke `T.multimem_st [
      .pos (.index `acc4 [.slice (some (.integer 2)) (some (.integer 4))]),
      .pos (.index `mcast_buf [twoShotSlice 2])
    ]
    let sub02 : Statement := .invoke `T.multimem_st [
      .pos (.index `acc4 [.slice (some (.integer 0)) (some (.integer 2))]),
      .pos (.index `mcast_buf [twoShotSlice 2])
    ]
    let st2x3 : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc2x3),
      .pos (.ident `mcast2x3)
    ]
    cutResult f sub24 (.cta (cta 0 0)) =
      .error "multimem_st source must cover the whole fragment buffer starting at offset 0" ∧
    cutResult f sub24 (.thread (cta 0 0) 0 0) =
      .error "multimem_st source must cover the whole fragment buffer starting at offset 0" ∧
    headEmission ((Cursor.programWithMultimem (threadWorker 0 0 0) layout).next
        (.ok (Cursor.start f [sub24])) (.single default)) = none ∧
    cutResult f sub02 (.cta (cta 0 0)) =
      .error "multimem_st source must cover the whole fragment buffer starting at offset 0" ∧
    cutResult f st2x3 (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit source requires an even last extent" ∧
    cutResult f st2x3 (.thread (cta 0 0) 0 0) =
      .error "multimem_st packed 16-bit source requires an even last extent" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 6 (Thread-ownership probe): on a 2-element `.bf16` whole fragment (`1` `bf16x2` unit)
in an 8-thread CTA, thread 0 owns `[0, 1]` and starts with `load acc[0]`, whereas thread 5 owns NO
element and is refused fail-closed (never emits `load acc[0]`). Also checks missing
`#block_threads`, out-of-bounds thread index `t ≥ B`, odd 1D extent (`3` `.bf16`), and
`.group`/`.rank` agents. -/
theorem neg_st_thread5_no_element :
    let f8 := testFrame 2 0 0 .bf16 4 Bool.true (some 8)
    headEmission ((Cursor.programWithMultimem (threadWorker 0 0 0) layout).next
        (.ok (Cursor.start f8 [twoShotSt 2])) (.single default)) =
      some (.thread (cta 0 0) 0 0, .access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 0⟩ .plain,
        .noValue) ∧
    cutResult f8 (twoShotSt 2) (.thread (cta 0 0) 0 5) =
      .error "multimem_st thread has no owned element" ∧
    cutResult (testFrame 2 0 0 .bf16 4 Bool.true none) (twoShotSt 2) (.thread (cta 0 0) 0 0) =
      .error "sync_threads needs the block thread count" ∧
    cutResult f8 (twoShotSt 2) (.thread (cta 0 0) 0 8) =
      .error "multimem_st thread index out of block bounds" ∧
    cutResult f8 (twoShotSt 3 `acc3) (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit source requires an even last extent" ∧
    cutResult f8 (twoShotSt 2) (.group (cta 0 0) 0) =
      .error "multimem_st needs a CTA or thread agent" ∧
    cutResult f8 (twoShotSt 2) (.rank 0) =
      .error "multimem_st needs a CTA or thread agent" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 7: shared or foreign-rank destinations are refused fail-closed on `T.multimem_st`. -/
theorem neg_nonGlobal_multimem_st_refused :
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc), .pos (.ident `sh_buf)]) =
      .error "multimem_st destination must be a global buffer on the local rank" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc), .pos (.index `foreign_buf [twoShotSlice 2])]) =
      .error "multimem_st destination must be a global buffer on the local rank" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative 8: dtype mismatch, shape mismatch, wrong arity, and empty fragment are refused
fail-closed on `T.multimem_st`. -/
theorem neg_dtype_shape_arity_refused :
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc_f32), .pos (.index `mcast_buf [twoShotSlice 2])]) =
      .error "multimem source and destination dtypes differ" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc4), .pos (.index `mcast_buf [twoShotSlice 2])]) =
      .error "multimem source and destination shapes differ" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc), .pos (.ident `mcast_buf), .pos (.integer 2)]) =
      .error "invalid multimem_st arguments" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st
        [.pos (.ident `acc0),
         .pos (.index `mcast_buf [.slice (some (.integer 2)) (some (.integer 2))])]) =
      .error "multimem operand is empty" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 9: `numRanks = 0` and missing `#num_ranks` are refused fail-closed on
`T.multimem_st`. -/
theorem neg_zero_numRanks_refused :
    cutResult (testFrame 0 0 1 .bf16 4) (twoShotSt 2) =
      .error "peer access needs a positive world size" ∧
    cutResult (testFrame 3 0 1 .bf16 4 Bool.false) (twoShotSt 2) =
      .error "peer access needs the world size" := by
  refine ⟨by rfl', by rfl'⟩

/-- Negative 10 (Packed 16-bit multicast destination physical-buffer checks,
`ValidatePacked16BitPhysicalBuffers`, `src/op/multimem.cc:250-304`):
- `d1`: `bf16` `acc` (`[2]`) to `mcast_buf[5:7]` (odd start offset `5`) refused for `.cta`,
  `.thread` (`B = 2`), and `.fp16` `.cta`, with `headEmission = none`;
- `d2`: `bf16` `f22` (`[2, 2]`) to `m33[0:2, 0:2]` (leading stride `3` odd, extent `2 ≠ 1`)
  refused for `.cta`, `.thread` (`B = 2`), and `.fp16` `.cta`, with `headEmission = none`;
- `d3`: non-contiguous last dimension on matching-rank strided 1D views (`acc` `[2]` to
  `m_strided3` stride `3`, and `m_strided4` even stride `4 ≠ 1`) refused for `.bf16` `.cta` and
  `.thread`, with `headEmission = none`. -/
theorem neg_st_packed16_dst_layout :
    let fBf := testFrame 2 0 0 .bf16 5 Bool.true (some 2)
    let fFp := testFrame 2 0 0 .fp16 5 Bool.true (some 2)
    let stOddOff : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc),
      .pos (.index `mcast_buf [.slice (some (.integer 5)) (some (.integer 7))])
    ]
    let stOddLead : Statement := .invoke `T.multimem_st [
      .pos (.ident `f22),
      .pos (.index `m33 [.slice (some (.integer 0)) (some (.integer 2)),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    let stStrided3 : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc),
      .pos (.ident `m_strided3)
    ]
    let stStrided4 : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc),
      .pos (.ident `m_strided4)
    ]
    -- d1: odd start offset
    cutResult fBf stOddOff (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit multicast destination requires an even start offset" ∧
    headEmission ((Cursor.programWithMultimem (ctaWorker 0 0) layout).next
        (.ok (Cursor.start fBf [stOddOff])) (.single default)) = none ∧
    cutResult fBf stOddOff (.thread (cta 0 0) 0 0) =
      .error "multimem_st packed 16-bit multicast destination requires an even start offset" ∧
    headEmission ((Cursor.programWithMultimem (threadWorker 0 0 0) layout).next
        (.ok (Cursor.start fBf [stOddOff])) (.single default)) = none ∧
    cutResult fFp stOddOff (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit multicast destination requires an even start offset" ∧
    -- d2: odd varying leading stride
    cutResult fBf stOddLead (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit multicast destination requires an even stride on every varying leading dimension" ∧
    headEmission ((Cursor.programWithMultimem (ctaWorker 0 0) layout).next
        (.ok (Cursor.start fBf [stOddLead])) (.single default)) = none ∧
    cutResult fBf stOddLead (.thread (cta 0 0) 0 0) =
      .error "multimem_st packed 16-bit multicast destination requires an even stride on every varying leading dimension" ∧
    headEmission ((Cursor.programWithMultimem (threadWorker 0 0 0) layout).next
        (.ok (Cursor.start fBf [stOddLead])) (.single default)) = none ∧
    cutResult fFp stOddLead (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit multicast destination requires an even stride on every varying leading dimension" ∧
    -- d3: non-contiguous last dimension (odd stride 3 and even stride 4 != 1, matching rank 1)
    cutResult fBf stStrided3 (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit multicast destination requires contiguous last dimension (stride 1)" ∧
    headEmission ((Cursor.programWithMultimem (ctaWorker 0 0) layout).next
        (.ok (Cursor.start fBf [stStrided3])) (.single default)) = none ∧
    cutResult fBf stStrided3 (.thread (cta 0 0) 0 0) =
      .error "multimem_st packed 16-bit multicast destination requires contiguous last dimension (stride 1)" ∧
    cutResult fBf stStrided4 (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit multicast destination requires contiguous last dimension (stride 1)" ∧
    headEmission ((Cursor.programWithMultimem (ctaWorker 0 0) layout).next
        (.ok (Cursor.start fBf [stStrided4])) (.single default)) = none := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl',
          by rfl', by rfl', by rfl', by rfl', by rfl',
          by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Positive controls for `ValidatePacked16BitPhysicalBuffers` boundaries:
- `.fp32` `.cta` remains admitted on odd start offset (`mcast_buf[5:7]`), odd leading stride
  (`f22` to `m33[0:2, 0:2]`), and `[2, 3]` (`acc2x3` to `mcast2x3`);
- `.bf16` `.cta` is admitted on even start offset + even leading stride + contiguous last dim
  (`f22` to `m44[0:2, 0:2]`, writing offsets `0, 1, 4, 5`);
- `.bf16` `.cta` and `.thread` (`B = 2`, thread 0) are admitted on a non-varying leading dimension
  (`f12` `[1, 2]` to `m33[0:1, 0:2]`, extent `1` with odd stride `3`, writing offsets `0, 1`). -/
theorem pos_st_packed16_dst_boundaries (u0 u1 u2 u3 : ℝ) :
    let fF32 := testFrame 2 0 0 .fp32 5
    let fBf := testFrame 2 0 0 .bf16 0 Bool.true (some 2)
    let stOddOff : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc),
      .pos (.index `mcast_buf [.slice (some (.integer 5)) (some (.integer 7))])
    ]
    let stM33 : Statement := .invoke `T.multimem_st [
      .pos (.ident `f22),
      .pos (.index `m33 [.slice (some (.integer 0)) (some (.integer 2)),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    let st2x3 : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc2x3),
      .pos (.ident `mcast2x3)
    ]
    let stM44 : Statement := .invoke `T.multimem_st [
      .pos (.ident `f22),
      .pos (.index `m44 [.slice (some (.integer 0)) (some (.integer 2)),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    let stNonVarying : Statement := .invoke `T.multimem_st [
      .pos (.ident `f12),
      .pos (.index `m33 [.slice (some (.integer 0)) (some (.integer 1)),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    -- fp32 CTA admitted on odd start offset
    trace (ctaWorker 0 0) [[fp32Cell u0], [], [], [fp32Cell u1], [], []]
        (Cursor.start fF32 [stOddOff, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .fp32 (some u0))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .fp32 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 6⟩ .plain, .store (.of .fp32 (some u1))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 6⟩ .plain, .store (.of .fp32 (some u1)))],
       some ([z1], Bool.false)) ∧
    -- fp32 CTA admitted on odd leading stride (m33[0:2, 0:2])
    cutResult fF32 stM33 (.cta (cta 0 0)) = .ok () ∧
    -- fp32 CTA admitted on [2, 3]
    cutResult fF32 st2x3 (.cta (cta 0 0)) = .ok () ∧
    -- bf16 CTA admitted on even leading stride (m44[0:2, 0:2]: offsets 0, 1, 4, 5)
    trace (ctaWorker 0 0)
        [[bfCell u0], [], [], [bfCell u1], [], [], [bfCell u2], [], [], [bfCell u3], [], []]
        (Cursor.start fBf [stM44, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"f22"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 0⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 0⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"f22"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 1⟩ .plain, .store (.of .bf16 (some u1))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 1⟩ .plain, .store (.of .bf16 (some u1))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"f22"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 4⟩ .plain, .store (.of .bf16 (some u2))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 4⟩ .plain, .store (.of .bf16 (some u2))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"f22"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 5⟩ .plain, .store (.of .bf16 (some u3))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 5⟩ .plain, .store (.of .bf16 (some u3)))],
       some ([z1], Bool.false)) ∧
    -- bf16 CTA & thread 0 admitted on non-varying leading dim (f12 [1, 2] to m33[0:1, 0:2])
    trace (ctaWorker 0 0) [[bfCell u0], [], [], [bfCell u1], [], []]
        (Cursor.start fBf [stNonVarying, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"f12"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m33"⟩, 0⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .store ⟨.global 1, ⟨"m33"⟩, 0⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"f12"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m33"⟩, 1⟩ .plain, .store (.of .bf16 (some u1))),
        (.access .store ⟨.global 1, ⟨"m33"⟩, 1⟩ .plain, .store (.of .bf16 (some u1)))],
       some ([z1], Bool.false)) ∧
    cutResult fBf stNonVarying (.thread (cta 0 0) 0 0) = .ok () := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 11 (Matching region rank, `src/op/multimem.cc:429-434`):
- `bf16` `acc` (`[2]`, rank 1) to `m44[1, 0:2]` (rank 2, scalar-indexed row) refused with exact
  `MultimemCut.rankMismatchRefusal` for `.cta`, `.thread` (`B = 2`), and `.fp16` `.cta`, with
  `headEmission = none`;
- `fp32` `acc` (`[2]`, rank 1) to `m33[0:2, 0]` (rank 2, scalar-indexed column) refused with exact
  `MultimemCut.rankMismatchRefusal` for `.cta`, with `headEmission = none`;
- `bf16` `acc` (`[2]`, rank 1) to `m33[0:2, 0]` and `m44[0:2, 0]` (rank 2) refused with exact
  `MultimemCut.rankMismatchRefusal` for `.cta` and `.thread`;
- Reverse 2D-to-1D (`bf16` `f12` `[1, 2]` to `mcast_buf[4:6]`, `fp32` `f22` `[2, 2]` to
  `mcast_buf[4:8]`) refused with exact `MultimemCut.rankMismatchRefusal`. -/
theorem neg_st_rank_mismatch_refused :
    let fBf := testFrame 2 0 0 .bf16 4 Bool.true (some 2)
    let fFp := testFrame 2 0 0 .fp16 4 Bool.true (some 2)
    let fF32 := testFrame 2 0 0 .fp32 4
    let stRowM44 : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc),
      .pos (.index `m44 [.atIndex (.integer 1),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    let stColM33 : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc),
      .pos (.index `m33 [.slice (some (.integer 0)) (some (.integer 2)),
                         .atIndex (.integer 0)])
    ]
    let stColM44 : Statement := .invoke `T.multimem_st [
      .pos (.ident `acc),
      .pos (.index `m44 [.slice (some (.integer 0)) (some (.integer 2)),
                         .atIndex (.integer 0)])
    ]
    let st2dTo1dBf : Statement := .invoke `T.multimem_st [
      .pos (.ident `f12),
      .pos (.index `mcast_buf [.slice (some (.integer 4)) (some (.integer 6))])
    ]
    let st2dTo1dF32 : Statement := .invoke `T.multimem_st [
      .pos (.ident `f22),
      .pos (.index `mcast_buf [.slice (some (.integer 4)) (some (.integer 8))])
    ]
    -- Probe 1: bf16 acc -> m44[1, 0:2]
    cutResult fBf stRowM44 (.cta (cta 0 0)) = .error MultimemCut.rankMismatchRefusal ∧
    headEmission ((Cursor.programWithMultimem (ctaWorker 0 0) layout).next
        (.ok (Cursor.start fBf [stRowM44])) (.single default)) = none ∧
    cutResult fBf stRowM44 (.thread (cta 0 0) 0 0) = .error MultimemCut.rankMismatchRefusal ∧
    headEmission ((Cursor.programWithMultimem (threadWorker 0 0 0) layout).next
        (.ok (Cursor.start fBf [stRowM44])) (.single default)) = none ∧
    cutResult fFp stRowM44 (.cta (cta 0 0)) = .error MultimemCut.rankMismatchRefusal ∧
    -- Probe 2: fp32 acc -> m33[0:2, 0]
    cutResult fF32 stColM33 (.cta (cta 0 0)) = .error MultimemCut.rankMismatchRefusal ∧
    headEmission ((Cursor.programWithMultimem (ctaWorker 0 0) layout).next
        (.ok (Cursor.start fF32 [stColM33])) (.single default)) = none ∧
    -- bf16 1D -> 2D column slices
    cutResult fBf stColM33 (.cta (cta 0 0)) = .error MultimemCut.rankMismatchRefusal ∧
    cutResult fBf stColM33 (.thread (cta 0 0) 0 0) = .error MultimemCut.rankMismatchRefusal ∧
    cutResult fBf stColM44 (.cta (cta 0 0)) = .error MultimemCut.rankMismatchRefusal ∧
    -- Reverse 2D -> 1D
    cutResult fBf st2dTo1dBf (.cta (cta 0 0)) = .error MultimemCut.rankMismatchRefusal ∧
    cutResult fBf st2dTo1dBf (.thread (cta 0 0) 0 0) = .error MultimemCut.rankMismatchRefusal ∧
    cutResult fF32 st2dTo1dF32 (.cta (cta 0 0)) = .error MultimemCut.rankMismatchRefusal := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl',
          by rfl', by rfl',
          by rfl', by rfl', by rfl',
          by rfl', by rfl', by rfl'⟩

/-- Positive same-rank scalar-indexed controls and same-rank packed 16-bit boundaries
(`src/op/multimem.cc:240-304,429-434`):
- `bf16` `f12` (`[1, 2]`, rank 2) to `m44[1, 0:2]` (rank 2, start offset `4` even, last stride `1`,
  leading extent `1`) is admitted for `.cta` (writing offsets `4, 5`) and `.thread` (`B = 2`);
- `bf16` `f12` (`[1, 2]`) to `m33[2, 0:2]` (start offset `6` even, non-varying leading stride `3`)
  is admitted, while `m33[1, 0:2]` (start offset `3` odd) is refused;
- `fp32` `f21` (`[2, 1]`, rank 2) to `m33[0:2, 0]` (rank 2) is admitted for `.cta` (writing
  offsets `0, 3`), while `bf16` `f21` (`[2, 1]`) to `m33[0:2, 0]` is refused on odd last extent `1`. -/
theorem pos_st_same_rank_scalar_indexed (u0 u1 : ℝ) :
    let fBf := testFrame 2 0 0 .bf16 0 Bool.true (some 2)
    let fF32 := testFrame 2 0 0 .fp32 0
    let stRowM44 : Statement := .invoke `T.multimem_st [
      .pos (.ident `f12),
      .pos (.index `m44 [.atIndex (.integer 1),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    let stRowM33Even : Statement := .invoke `T.multimem_st [
      .pos (.ident `f12),
      .pos (.index `m33 [.atIndex (.integer 2),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    let stRowM33Odd : Statement := .invoke `T.multimem_st [
      .pos (.ident `f12),
      .pos (.index `m33 [.atIndex (.integer 1),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    let stColM33 : Statement := .invoke `T.multimem_st [
      .pos (.ident `f21),
      .pos (.index `m33 [.slice (some (.integer 0)) (some (.integer 2)),
                         .atIndex (.integer 0)])
    ]
    trace (ctaWorker 0 0) [[bfCell u0], [], [], [bfCell u1], [], []]
        (Cursor.start fBf [stRowM44, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"f12"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 4⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 4⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"f12"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 5⟩ .plain, .store (.of .bf16 (some u1))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 5⟩ .plain, .store (.of .bf16 (some u1)))],
       some ([z1], Bool.false)) ∧
    cutResult fBf stRowM44 (.thread (cta 0 0) 0 0) = .ok () ∧
    cutResult fBf stRowM33Even (.cta (cta 0 0)) = .ok () ∧
    cutResult fBf stRowM33Odd (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit multicast destination requires an even start offset" ∧
    trace (ctaWorker 0 0) [[fp32Cell u0], [], [], [fp32Cell u1], [], []]
        (Cursor.start fF32 [stColM33, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"f21"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m33"⟩, 0⟩ .plain, .store (.of .fp32 (some u0))),
        (.access .store ⟨.global 1, ⟨"m33"⟩, 0⟩ .plain, .store (.of .fp32 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"f21"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m33"⟩, 3⟩ .plain, .store (.of .fp32 (some u1))),
        (.access .store ⟨.global 1, ⟨"m33"⟩, 3⟩ .plain, .store (.of .fp32 (some u1)))],
       some ([z1], Bool.false)) ∧
    cutResult fBf stColM33 (.cta (cta 0 0)) =
      .error "multimem_st packed 16-bit source requires an even last extent" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Positive extent-1 scalar-indexed source control (`src/op/multimem.cc:228-237,429-434`):
- `bf16` `f12[0, 0:2]` (`f12` shape `[1, 2]`, scalar-indexed on its extent-1 axis so the
  rank-preserving selected region equals the whole zero-based buffer) to `m44[1, 0:2]` is admitted
  for both `.cta` and `.thread` (`B = 2`, thread 0), emitting exact loads from `f12[0..1]` and W1
  plain broadcast stores to `m44[4..5]` across ranks `0, 1`;
- By contrast, scalar-indexing a non-extent-1 source axis (`bf16` `f22[0, 0:2]` to `m44[1, 0:2]`)
  remains refused fail-closed as a partial source buffer. -/
theorem pos_st_extent1_scalar_indexed_src (u0 u1 : ℝ) :
    let fBf := testFrame 2 0 0 .bf16 0 Bool.true (some 2)
    let stExtent1Src : Statement := .invoke `T.multimem_st [
      .pos (.index `f12 [.atIndex (.integer 0),
                         .slice (some (.integer 0)) (some (.integer 2))]),
      .pos (.index `m44 [.atIndex (.integer 1),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    let stPartialSrc : Statement := .invoke `T.multimem_st [
      .pos (.index `f22 [.atIndex (.integer 0),
                         .slice (some (.integer 0)) (some (.integer 2))]),
      .pos (.index `m44 [.atIndex (.integer 1),
                         .slice (some (.integer 0)) (some (.integer 2))])
    ]
    trace (ctaWorker 0 0) [[bfCell u0], [], [], [bfCell u1], [], []]
        (Cursor.start fBf [stExtent1Src, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"f12"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 4⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 4⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"f12"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 5⟩ .plain, .store (.of .bf16 (some u1))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 5⟩ .plain, .store (.of .bf16 (some u1)))],
       some ([z1], Bool.false)) ∧
    trace (threadWorker 0 0 0) [[bfCell u0], [], [], [bfCell u1], [], []]
        (Cursor.start fBf [stExtent1Src, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"f12"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 4⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 4⟩ .plain, .store (.of .bf16 (some u0))),
        (.access .load ⟨.fragment (cta 0 0), ⟨"f12"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"m44"⟩, 5⟩ .plain, .store (.of .bf16 (some u1))),
        (.access .store ⟨.global 1, ⟨"m44"⟩, 5⟩ .plain, .store (.of .bf16 (some u1)))],
       some ([z1], Bool.false)) ∧
    cutResult fBf stPartialSrc (.cta (cta 0 0)) =
      .error "multimem_st source must cover the whole fragment buffer starting at offset 0" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-! ## 5. `#axiomsClean` and `#print_trust_assumptions` Audits -/

#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.st_w2_bf16
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.st_w3_bf16
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.st_w2_fp16
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.st_w2_fp32
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.st_thread_bf16_disjoint
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.st_thread_fp16_disjoint
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.cursor_programWithMultimem_st
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.nested_programWithMultimem_branch
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.unroll_programWithMultimem_loop
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.programWithMultimem_footprintSound
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.frozen_program_agreement_concrete
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.multimem_st_witness_no_syncEdge
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_ld_reduce_refused_all
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_st_int32_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_st_thread_fp32_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_st_non_fragment_src
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_st_subslice_and_odd_extent
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_st_thread5_no_element
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_nonGlobal_multimem_st_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_dtype_shape_arity_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_zero_numRanks_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_st_packed16_dst_layout
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.pos_st_packed16_dst_boundaries
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_st_rank_mismatch_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.pos_st_same_rank_scalar_indexed
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.pos_st_extent1_scalar_indexed_src

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.st_w3_bf16:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.st_w3_bf16

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.st_thread_bf16_disjoint:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.st_thread_bf16_disjoint

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.programWithMultimem_footprintSound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.programWithMultimem_footprintSound

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.frozen_program_agreement_concrete:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.frozen_program_agreement_concrete

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.multimem_st_witness_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.multimem_st_witness_no_syncEdge

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveCutWithMultimem_ldReduce_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveCutWithMultimem_ldReduce_refused

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_replicas:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_replicas

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.programWithMultimem_frame:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.programWithMultimem_frame

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.multimemStPlan_packed16_dst_spec:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.multimemStPlan_packed16_dst_spec

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.neg_st_packed16_dst_layout:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.neg_st_packed16_dst_layout

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.pos_st_packed16_dst_boundaries:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.pos_st_packed16_dst_boundaries

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.multimemStPlan_rank_eq:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.multimemStPlan_rank_eq

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.multimemStPlan_rank_mismatch_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.multimemStPlan_rank_mismatch_refused

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.multimemStPlan_rank_mismatch_error:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.multimemStPlan_rank_mismatch_error

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.neg_st_rank_mismatch_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.neg_st_rank_mismatch_refused

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.evalMultimemRegion_rank:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.evalMultimemRegion_rank

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.multimemStPlan_declared_ranks_eq:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.multimemStPlan_declared_ranks_eq

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.multimemStPlan_declared_rank_mismatch_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.multimemStPlan_declared_rank_mismatch_refused

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.pos_st_same_rank_scalar_indexed:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.pos_st_same_rank_scalar_indexed

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.pos_st_extent1_scalar_indexed_src:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.pos_st_extent1_scalar_indexed_src

end VeriTile.Tests.TileScaleCursorMultimem
