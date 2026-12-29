-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allreduce/example_multimem_allreduce.py:48-63
-- Licence: MIT
-- Changes: transcribed to Lean; TileScale Cursor pilot (#2595 sub-step 2.7) generating the `one_shot` S4 launch from `oneShotProgram`, instantiating `#2736` `CursorMeta` metatheorems, proving the step-2.5 `Cursor.resolveCut` refusal boundary, and proving lockstep bisimulation + full S4/S7 correctness transfer against `oneShotLaunch`
import bench.nanogpt.allreduce.tilescale.Check
import VeriTile.TileLang.Scale.Args
import VeriTile.TileLang.Scale.Cursor
import VeriTile.TileLang.Scale.CursorMeta
import VeriTile.TileLang.Ops.GemmSupportConservative

/-! # TileScale Cursor Pilot for `one_shot` AllReduce (`#2595`, sub-step 2.7)

Builds a fail-closed S4 distributed launch (`buildOneShotPilotLaunch`) for the single 3-statement
`one_shot` kernel shape from the verbatim `oneShotProgram` quotation
(`bench/nanogpt/allreduce/tilescale/Kernels.lean`) via:

1. `Program.bind` (symbolic specialization of `N`, `block_N`, `threads`, default `dtype=T.bfloat16`);
2. `ScaleArgs.ofSpecializedKernel` (+ canonical storage map `plainName`, matching `Exec.prepare`
   so kernel proofs do not block on `Lean.Name.needsNoEscapeAsciiRest`);
3. `VeriTile.TileLang.Scale.Cursor` (`Cursor.start`, `Cursor.after`, `Cursor.next`, `Cursor.segment`)
   and all four `#2736` `CursorMeta` metatheorems (`next_frame`, `next_workRuns`, `next_validWork`,
   `next_readFree` on the pre-copy prefix) instantiated directly on `oneShotProgram`'s CTA body,
   refusing any local prefix statement that is not an allocation-only assignment (`isAllocOnlyStmt`);
4. `evalRegionOperand` + `ScaleArgs.multimemArgs` + `Scale.Mem.lowerMultimem (.ldReduce op)` +
   signed A5.2 `Ops.copyAdmits` directly on the extracted AST statements, failing closed at the
   whole-launch level (`Except String (Launch PilotPC)`) if any active CTA fails to lower;
5. Exact lockstep bisimulation (`pilotLaunch_bisim_oneShotLaunch`) with `oneShotLaunch G w`,
   lifting `SoundLaunch`, `NoFault`, `CanCompleteFromEveryPrefix`, `DRF`, `Safe`, `Completes`,
   and `ImplementsAll` for every symbolic geometry satisfying `OneShotPilotValid G threads`.

## Honest boundaries proved in Lean (see `REPORT.md` and `DL-98` in `documents/LimitsRegister.md`)
- **Step-2.5 `Cursor.resolveCut` / `Cursor.program` refusal (`oneShot_cursorProgram_refused`),
  single-shape matcher, and hand-written `pilotStep`:**
  `Cursor.resolveCut` currently handles `T.atom_add` and signal guards only, so `Cursor.resolveCut`
  and `Cursor.cutAfter` return `.error "unsupported communication site"` on `T.multimem_ld_reduce`
  and `Cursor.program` fails closed (`.run τ = none`). `Cursor.Action` has only `.copy` and `.issue`,
  so it cannot accumulate `W` loaded replica values. `buildOneShotPilotLaunch` / `lowerOneShotCta`
  therefore matches only this single 3-statement kernel shape (allocation-only prefix stepped by
  `Cursor.next`, `T.multimem_ld_reduce` cut, local `T.copy` tail), extracting the W1 load addresses
  and destination addresses via `evalRegionOperand`, `ScaleArgs.multimemArgs`,
  `Scale.Mem.lowerMultimem`, and `Ops.copyAdmits`; the per-element sum accumulation
  (`acc + cellReal v`) and plain store live in the pilot's hand-written step function `pilotStep`
  (consistent with `lowerMultimem_ldReduce_nonAdd_none`, which refuses every non-`ADD` op).
- **`#65` W1 / fragment / dtype boundary:** `T.multimem_ld_reduce` lowers to W1 plain per-replica
  loads only (`lowerMultimemCollective (.ldReduce .add) = none`). Verbatim `oneShotProgram`
  writes into BF16 `.fragment` `acc` and executes a single CTA-local `T.copy` (`Ops.copyContract`,
  BF16 rounding), whereas `oneShotLaunch` (and `pilotLaunchOfGrid`) interleaves per-element
  `W` W1 plain loads accumulated in exact `ℝ` (`cellReal`) with per-element plain S4 stores
  (`MemCell.real`) into `result` and `idleSegment` segments.
- **No nested communication sites in `oneShotProgram`:** `oneShotProgram` is a flat 3-statement
  kernel body (so it does not hit `#2596` / `DL-89`); negative control `neg_nested_comm_site_refused`
  verifies that wrapping `T.multimem_ld_reduce` in local control flow triggers `Cursor.localPrefix`'s
  exact refusal `"nested communication site inside local control flow"`.

Status: UNSIGNED. Zero `sorry`, zero `native_decide`, zero `open private`, `#print_trust_assumptions: none`. -/

namespace VeriTile.Bench.NanoGPT.AllReduceTileScale.CursorPilot

open Lean VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName RoundingModel TileDType)
open VeriTile.Bench.NanoGPT.AllReduceTileScale
open VeriTile.Bench.NanoGPT.AllReduceTileScale.Check
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

/-! ## 1. Symbolic validity, specialization (`Program.bind`), and `ScaleArgs` extraction -/

/-- Symbolic geometry + int32 validity precondition for the `one_shot` Cursor pilot:
- `OneShotValid G`: exact divisibility `G.blockN ∣ G.nElems ∧ G.numCtas = G.nElems / G.blockN`;
- `G.W < int32Limit`: required by `ScaleArgs.Valid` (`numRanks < 2^31`);
- `G.nElems + G.blockN - 1 < int32Limit`: required by `Params.dim` for `T.ceildiv(N, block_N)`
  and guarantees all slice endpoints `bx * blockN`, `(bx + 1) * blockN` stay inside signed `int32`;
- `0 < threads ∧ threads < int32Limit`: required by `Program.kernelContext` and `ScaleArgs.Valid`. -/
def OneShotPilotValid (G : Geom) (threads : Nat) : Prop :=
  OneShotValid G ∧
  G.W < int32Limit ∧
  G.nElems + G.blockN - 1 < int32Limit ∧
  0 < threads ∧
  threads < int32Limit

/-- Kernel-reducible storage name map for atomic identifiers, matching `Exec.prepare` and
`Exec.Context.storage` without blocking kernel reduction on `Lean.Name.needsNoEscapeAsciiRest`. -/
def plainName : Name → String
  | .str .anonymous s => s
  | n => n.toString

/-- Apply an explicit storage map to the global tensor regions of `ScaleArgs`, matching
`Exec.prepare` / `Exec.Context.storage`. Preserves spaces, offsets, axes, dtypes, and `Valid`. -/
def bindStorage (storage : Name → String) (args : ScaleArgs) : ScaleArgs :=
  { args with
    tensors := args.tensors.map fun
      | (n, .region r) => (n, .region { r with base := { r.base with region := ⟨storage n⟩ } })
      | e => e }

theorem bindStorage_valid (storage : Name → String) {args : ScaleArgs} (hv : args.Valid) :
    (bindStorage storage args).Valid := by
  have hfst : ∀ xs : List (Name × Expr.Scalar),
      (xs.map fun
        | (n, .region r) => (n, Expr.Scalar.region { r with base := { r.base with region := ⟨storage n⟩ } })
        | e => e).map Prod.fst = xs.map Prod.fst := by
    intro xs
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      rcases x with ⟨n, s⟩
      cases s <;> simp [ih]
  refine {
    rank_lt := hv.rank_lt
    numRanks_lt := hv.numRanks_lt
    cta_rank := hv.cta_rank
    grid_len_lo := hv.grid_len_lo
    grid_len_hi := hv.grid_len_hi
    pid_len := hv.pid_len
    binders_len := hv.binders_len
    grid_bounds := hv.grid_bounds
    pid_inBounds := hv.pid_inBounds
    threads_len := hv.threads_len
    threadCoord_len := hv.threadCoord_len
    threads_bounds := hv.threads_bounds
    threads_prod_lt := hv.threads_prod_lt
    threadCoord_inBounds := hv.threadCoord_inBounds
    names_nodup := by simpa [bindStorage, hfst] using hv.names_nodup
    tensors_regions := by
      intro e he
      simp only [bindStorage, List.mem_map] at he
      obtain ⟨⟨n, s⟩, hmem, rfl⟩ := he
      have hr := hv.tensors_regions (n, s) hmem
      cases s <;> simp [ScaleArgs.isRegionEntry] at hr ⊢
    binders_unreserved := hv.binders_unreserved
    allocs_storageIdent := hv.allocs_storageIdent
  }

/-- Minimal `DistState` with `numRanks = W` (used for memory-free Cursor/AST lowering). -/
def pilotInitState (W : Nat) : DistState :=
  { DistState.single default with numRanks := W }

/-- Extract the launch kernel body from a specialized `.factory` or `.direct` `Program`. -/
def kernelBodyOf (p : Program) : Except String (List Statement) :=
  match p.definition with
  | .factory f [] prim _ =>
    if !f.params.isEmpty || !f.body.isEmpty then
      .error "specialize the kernel factory first"
    else match prim.body with
      | [.kernel _ _ body] => .ok body
      | _ => .error "expected a single kernel launch in specialized prim_func"
  | .direct proc =>
    match proc.body.drop (Params.preludeOf proc.body).length with
    | [.kernel _ _ body, .ret _] => .ok body
    | _ => .error "expected a single eager kernel launch"
  | _ => .error "expand macros first"

/-- Bind `N`, `block_N`, and `threads` on a `one_shot`-style TileScale kernel factory. -/
def boundOneShot (p : Program) (G : Geom) (threads : Nat) : Except String Program :=
  p.bind [(`N, .integer G.nElems), (`block_N, .integer G.blockN), (`threads, .integer threads)]

/-- Extract validated `ScaleArgs` for rank `r`, CTA `bx` from a `one_shot`-style factory via
`Program.bind` and `ScaleArgs.ofSpecializedKernel` (with canonical `plainName` storage). -/
def pilotScaleArgs (p : Program) (G : Geom) (threads r bx : Nat) : Except String ScaleArgs := do
  let pSpec ← boundOneShot p G threads
  let args ← ScaleArgs.ofSpecializedKernel pSpec r G.W [bx] [0, 0, 0] isSymm
    (support := Ops.supportConservative)
  return bindStorage plainName args

/-- CTA `Exec.Context` for `args` with canonical `plainName` storage. -/
def pilotCtaContext (args : ScaleArgs) : Exec.Context :=
  { args.execContext with storage := plainName }

/-! ### Exact symbolic AST components of specialized `oneShotProgram` -/

/-- The `bx * blockN : (bx + 1) * blockN` slice subscript from `oneShotProgram`. -/
def oneShotSliceIdx (blockN : Nat) : Index :=
  .slice
    (some (.binary .mul (.ident `bx) (.integer blockN)))
    (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer blockN)))

/-- Statement 0 of specialized `oneShotProgram`: `acc = T.alloc_fragment((blockN,), T.bfloat16)`. -/
def allocAccStmt (blockN : Nat) : Statement :=
  .assign (.variable `acc)
    (.call `T.alloc_fragment [.pos (.tuple [.integer blockN]), .pos (.ident `T.bfloat16)])

/-- Statement 1 of specialized `oneShotProgram`:
`T.multimem_ld_reduce(mcast_buf[bx * blockN : (bx + 1) * blockN], acc, reduce_op=T.MultimemReduceOp.ADD)`. -/
def ldReduceStmt (blockN : Nat) : Statement :=
  .invoke `T.multimem_ld_reduce [
    .pos (.index `mcast_buf [oneShotSliceIdx blockN]),
    .pos (.ident `acc),
    .keyword `reduce_op (.ident `T.MultimemReduceOp.ADD)
  ]

/-- Statement 2 of specialized `oneShotProgram`:
`T.copy(acc, result[bx * blockN : (bx + 1) * blockN])`. -/
def copyResultStmt (blockN : Nat) : Statement :=
  .invoke `T.copy [
    .pos (.ident `acc),
    .pos (.index `result [oneShotSliceIdx blockN])
  ]

/-- Exact specialized `Program` produced by `boundOneShot oneShotProgram G threads`. -/
def specializedOneShot (nElems blockN threads : Nat) : Program :=
  { mode := .tileScale
    layouts := []
    jit := none
    definition := .factory
      { name := `multimem_allreduce_one_shot_kernel, params := [], body := [] }
      []
      { name := `main
        params := [
          .tensor `mcast_buf (.tuple [.integer nElems]) (.ident `T.bfloat16),
          .tensor `result (.tuple [.integer nElems]) (.ident `T.bfloat16)
        ]
        body := [
          .kernel
            [.pos (.call `T.ceildiv [.pos (.integer nElems), .pos (.integer blockN)]),
             .keyword `threads (.integer threads)]
            [`bx]
            [allocAccStmt blockN, ldReduceStmt blockN, copyResultStmt blockN]
        ] }
      `main }

/-- Exact `ScaleArgs` produced by `pilotScaleArgs oneShotProgram G threads r bx`. -/
def canonicalScaleArgs (G : Geom) (threads r bx : Nat) : ScaleArgs where
  rank := r
  numRanks := G.W
  cta := ⟨r, [bx]⟩
  grid := [G.numCtas]
  binders := [`bx]
  threads := [threads, 1, 1]
  threadCoord := [0, 0, 0]
  symmetric := isSymm
  signalRegion := fun _ => none
  tensors := [
    (`mcast_buf, .region ⟨mcastAddr r 0, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩),
    (`result, .region ⟨resultAddr r 0, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩)
  ]
  allocs := [⟨`acc, .fragment (.tuple [.integer G.blockN]) (.ident `T.bfloat16)⟩]
  rounding := .triv
  support := Ops.supportConservative

/-- Initial `Expr.Frame` for CTA `(r, bx)` before running `allocAccStmt`. -/
noncomputable def canonicalFrame0 (G : Geom) (r bx : Nat) (σ : DistState) : Expr.Frame where
  memory := σ
  names := [
    (`bx, .integer (Int.ofNat bx)),
    (`mcast_buf, .region ⟨mcastAddr r 0, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩),
    (`result, .region ⟨resultAddr r 0, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩)
  ]
  fixed := [`mcast_buf, `result, `bx]
  floats := some (.real .triv)

/-- Fragment region bound to `acc` after `allocAccStmt` executes. -/
def accRegion (G : Geom) (r bx : Nat) : Expr.Region :=
  ⟨⟨.fragment ⟨r, [bx]⟩, ⟨"acc"⟩, 0⟩, Expr.denseAxes [G.blockN], .bf16, Bool.false⟩

/-- Post-prefix `Expr.Frame` for CTA `(r, bx)` after `allocAccStmt` executes. -/
noncomputable def canonicalFrame1 (G : Geom) (r bx : Nat) (σ : DistState) : Expr.Frame where
  memory := σ
  names := (`acc, .region (accRegion G r bx)) :: (canonicalFrame0 G r bx σ).names
  fixed := `acc :: (canonicalFrame0 G r bx σ).fixed
  floats := some (.real .triv)

/-- Symbolic `Program.bind` on verbatim `oneShotProgram` succeeds identically for all `G`, `threads`. -/
theorem boundOneShot_oneShotProgram (G : Geom) (threads : Nat) :
    boundOneShot oneShotProgram G threads = .ok (specializedOneShot G.nElems G.blockN threads) := by
  rfl

private theorem specializedOneShot_kernelContext (nElems blockN threads : Nat) (ht : 0 < threads) :
    (specializedOneShot nElems blockN threads).kernelContext = .ok
      ⟨[.call `T.ceildiv [.pos (.integer nElems), .pos (.integer blockN)]],
       [`bx],
       [.integer threads, .integer 1, .integer 1]⟩ := by
  cases threads with
  | zero => omega
  | succ k => rfl

private theorem specializedOneShot_allocations (nElems blockN threads : Nat) :
    (specializedOneShot nElems blockN threads).allocations = .ok
      [⟨`acc, .fragment (.tuple [.integer blockN]) (.ident `T.bfloat16)⟩] := by
  rfl

private theorem dim_ceildiv_eq (nElems blockN : Nat) (hnPos : 0 < nElems) (hb : 0 < blockN)
    (hsum : nElems + blockN - 1 < int32Limit) :
    Params.dim [] (.call `T.ceildiv [.pos (.integer nElems), .pos (.integer blockN)]) =
      .ok (.static (cdiv nElems blockN)) := by
  have hbne : (Dim.static blockN == Dim.static 0) = Bool.false := by
    cases blockN with
    | zero => omega
    | succ k => rfl
  have hn : nElems < 2^31 := by unfold int32Limit at hsum; omega
  have hblt : blockN < 2^31 := by unfold int32Limit at hsum; omega
  have hsum' : nElems + blockN - 1 < 2^31 := hsum
  have hc : Params.ceilDiv nElems blockN < 2^31 := by
    unfold Params.ceilDiv
    exact Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hsum'
  have h1 : Params.dim [] (.integer nElems) = .ok (.static nElems) := rfl
  have h2 : Params.dim [] (.integer blockN) = .ok (.static blockN) := rfl
  rw [Params.dim]
  simp only [h1, h2, bind, Except.bind, pure, Except.pure, hsum', ↓reduceIte]
  unfold Params.arith
  simp only [Bool.true_and, hbne, Bool.false_eq_true, ↓reduceIte, hc,
    bind, Except.bind, pure, Except.pure, forIn, List.forIn'_cons,
    List.forIn'_nil, hn, hblt]
  rfl

private theorem canonicalScaleArgs_valid {G : Geom} {threads r bx : Nat}
    (hV : OneShotPilotValid G threads) (hr : r < G.W) (hbx : bx < G.numCtas) :
    (canonicalScaleArgs G threads r bx).Valid := by
  rcases hV with ⟨⟨hdvd, hctas⟩, hWlt, hsum, htPos, htLt⟩
  have hctasLt : G.numCtas < int32Limit := by
    rw [hctas]
    have hn : G.nElems < int32Limit := by have := G.hBlock; omega
    exact Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hn
  have h1lt : 1 < int32Limit := by unfold int32Limit; omega
  refine {
    rank_lt := hr
    numRanks_lt := hWlt
    cta_rank := rfl
    grid_len_lo := by simp [canonicalScaleArgs]
    grid_len_hi := by simp [canonicalScaleArgs]
    pid_len := rfl
    binders_len := rfl
    grid_bounds := fun n hn => by
      simp only [canonicalScaleArgs, List.mem_singleton] at hn
      subst hn
      exact ⟨G.hCtas, hctasLt⟩
    pid_inBounds := by simp [canonicalScaleArgs, Expr.inBounds, hbx]
    threads_len := rfl
    threadCoord_len := rfl
    threads_bounds := fun n hn => by
      simp only [canonicalScaleArgs, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl
      · exact ⟨htPos, htLt⟩
      · exact ⟨by omega, h1lt⟩
      · exact ⟨by omega, h1lt⟩
    threads_prod_lt := by simpa [canonicalScaleArgs] using htLt
    threadCoord_inBounds := by simp [canonicalScaleArgs, Expr.inBounds, htPos]
    names_nodup := by simp [canonicalScaleArgs]
    tensors_regions := fun e he => by
      simp only [canonicalScaleArgs, List.mem_cons, List.not_mem_nil, or_false] at he
      rcases he with rfl | rfl <;> rfl
    binders_unreserved := fun b hb => by
      simp only [canonicalScaleArgs, List.mem_singleton] at hb
      subst hb; decide
    allocs_storageIdent := fun al hal => by
      simp only [canonicalScaleArgs, List.mem_singleton] at hal
      subst hal; rfl
  }

/-- Symbolic `ScaleArgs` extraction on verbatim `oneShotProgram`: for EVERY valid geometry
`OneShotPilotValid G threads` and every active CTA `(r, bx)`, `pilotScaleArgs` succeeds and
yields `canonicalScaleArgs G threads r bx` with `ScaleArgs.Valid`. -/
theorem pilotScaleArgs_oneShotProgram {G : Geom} {threads r bx : Nat}
    (hV : OneShotPilotValid G threads) (hr : r < G.W) (hbx : bx < G.numCtas) :
    pilotScaleArgs oneShotProgram G threads r bx = .ok (canonicalScaleArgs G threads r bx) ∧
    (canonicalScaleArgs G threads r bx).Valid := by
  have hval := canonicalScaleArgs_valid hV hr hbx
  rcases hV with ⟨⟨hdvd, hctas⟩, hWlt, hsum, htPos, htLt⟩
  have hcdiv : cdiv G.nElems G.blockN = G.numCtas :=
    (cdiv_eq_div_of_dvd G.hBlock hdvd).trans hctas.symm
  have hdim := dim_ceildiv_eq G.nElems G.blockN G.hN G.hBlock hsum
  rw [hcdiv] at hdim
  have hctx := specializedOneShot_kernelContext G.nElems G.blockN threads htPos
  have halloc := specializedOneShot_allocations G.nElems G.blockN threads
  have hvalidRaw : ({
      rank := r, numRanks := G.W, cta := ⟨r, [bx]⟩, grid := [G.numCtas], binders := [`bx],
      threads := [threads, 1, 1], threadCoord := [0, 0, 0], symmetric := isSymm,
      signalRegion := fun _ => none,
      tensors := [
        (`mcast_buf, .region ⟨⟨.global r, ⟨(`mcast_buf).toString⟩, 0⟩, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩),
        (`result, .region ⟨⟨.global r, ⟨(`result).toString⟩, 0⟩, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩)
      ],
      allocs := [⟨`acc, .fragment (.tuple [.integer G.blockN]) (.ident `T.bfloat16)⟩],
      rounding := .triv, support := Ops.supportConservative
    } : ScaleArgs).valid = Bool.true := by
    rw [ScaleArgs.valid_iff]
    exact {
      rank_lt := hval.rank_lt
      numRanks_lt := hval.numRanks_lt
      cta_rank := hval.cta_rank
      grid_len_lo := hval.grid_len_lo
      grid_len_hi := hval.grid_len_hi
      pid_len := hval.pid_len
      binders_len := hval.binders_len
      grid_bounds := hval.grid_bounds
      pid_inBounds := hval.pid_inBounds
      threads_len := hval.threads_len
      threadCoord_len := hval.threadCoord_len
      threads_bounds := hval.threads_bounds
      threads_prod_lt := hval.threads_prod_lt
      threadCoord_inBounds := hval.threadCoord_inBounds
      names_nodup := hval.names_nodup
      tensors_regions := fun e he => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at he
        rcases he with rfl | rfl <;> rfl
      binders_unreserved := hval.binders_unreserved
      allocs_storageIdent := hval.allocs_storageIdent
    }
  refine ⟨?_, hval⟩
  let raw0 : ScaleArgs := {
    rank := r, numRanks := G.W, cta := ⟨r, [bx]⟩, grid := [G.numCtas], binders := [`bx],
    threads := [threads, 1, 1], threadCoord := [0, 0, 0], symmetric := isSymm,
    signalRegion := fun _ => none,
    tensors := [
      (`mcast_buf, .region ⟨⟨.global r, ⟨(`mcast_buf).toString⟩, 0⟩, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩),
      (`result, .region ⟨⟨.global r, ⟨(`result).toString⟩, 0⟩, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩)
    ],
    allocs := [⟨`acc, .fragment (.tuple [.integer G.blockN]) (.ident `T.bfloat16)⟩],
    rounding := .triv, support := Ops.supportConservative
  }
  have hOfSpec : ScaleArgs.ofSpecializedKernel (specializedOneShot G.nElems G.blockN threads)
      r G.W [bx] [0, 0, 0] isSymm (support := Ops.supportConservative) = .ok raw0 := by
    unfold ScaleArgs.ofSpecializedKernel ScaleArgs.ofProgramCore
    simp only [bind, Except.bind]
    rw [hctx, halloc]
    simp only [List.mapM_cons, List.mapM_nil, bind, Except.bind, pure, Except.pure]
    change (Except.bind
      (Except.bind
        (Except.bind (Params.dim [] (.call `T.ceildiv [.pos (.integer G.nElems), .pos (.integer G.blockN)]))
          (fun d => match d with
            | .static n => Except.ok n
            | _ => Except.error "dimension expression needs specialization"))
        (fun v => Except.ok [v]))
      (fun grid =>
        let raw : ScaleArgs := {
          rank := r, numRanks := G.W, cta := ⟨r, [bx]⟩, grid := grid, binders := [`bx],
          threads := [threads, 1, 1], threadCoord := [0, 0, 0], symmetric := isSymm,
          signalRegion := fun _ => none,
          tensors := [
            (`mcast_buf, .region ⟨⟨.global r, ⟨(`mcast_buf).toString⟩, 0⟩, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩),
            (`result, .region ⟨⟨.global r, ⟨(`result).toString⟩, 0⟩, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩)
          ],
          allocs := [⟨`acc, .fragment (.tuple [.integer G.blockN]) (.ident `T.bfloat16)⟩],
          rounding := .triv, support := Ops.supportConservative
        }
        if raw.valid = Bool.true then Except.ok raw else Except.error "invalid TileScale launch arguments")) = .ok raw0
    rw [hdim]
    change (if raw0.valid = Bool.true then Except.ok raw0 else Except.error "invalid TileScale launch arguments") = .ok raw0
    rw [hvalidRaw]
    rfl
  unfold pilotScaleArgs
  rw [boundOneShot_oneShotProgram]
  simp only [bind, Except.bind, pure, Except.pure, hOfSpec]
  rfl

/-- `AllocsScoped` holds for `pilotCtaContext (canonicalScaleArgs G threads r bx)`
(the single allocation `acc` is CTA-scoped `.fragment`). -/
theorem pilotCtaContext_allocsScoped (G : Geom) (threads r bx : Nat) :
    AllocsScoped (pilotCtaContext (canonicalScaleArgs G threads r bx)) := by
  intro a ha
  simp only [pilotCtaContext, ScaleArgs.execContext, canonicalScaleArgs, List.mem_singleton] at ha
  subst ha
  rw [ViewName.visible_iff_accessible]
  simp only [AllocForm.space, Allocation.addr, Accessible, Worker.agent]
  exact agent_within_self _

/-- `toExecFrame` on `canonicalScaleArgs` yields `canonicalFrame0`. -/
theorem canonicalScaleArgs_toExecFrame {G : Geom} {threads r bx : Nat}
    (hV : OneShotPilotValid G threads) (hr : r < G.W) (hbx : bx < G.numCtas)
    (σ : DistState) (hRanks : σ.numRanks = G.W) :
    (canonicalScaleArgs G threads r bx).toExecFrame σ (some (.real .triv)) =
      .ok (canonicalFrame0 G r bx σ) := by
  have hv : (canonicalScaleArgs G threads r bx).valid = Bool.true :=
    (ScaleArgs.valid_iff _).2 (canonicalScaleArgs_valid hV hr hbx)
  unfold ScaleArgs.toExecFrame
  rw [hv]
  have hneq : ((canonicalScaleArgs G threads r bx).numRanks != σ.numRanks) = Bool.false := by
    simp [canonicalScaleArgs, hRanks]
  rw [hneq]
  rfl

/-- All bindings in `canonicalFrame0` are scoped to `ctaAgent r bx`. -/
theorem canonicalFrame0_scoped (G : Geom) (r bx : Nat) (σ : DistState) :
    Expr.Scoped (ctaAgent r bx) (canonicalFrame0 G r bx σ).names := by
  intro n reg h
  simp only [canonicalFrame0, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    reduceCtorEq, and_false, false_or, Expr.Scalar.region.injEq] at h
  rcases h with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> exact ViewName.visible_global _ _ _ _

/-! ## 2. Verbatim `oneShotProgram` through `Scale.Cursor` + `#2736` `CursorMeta` + Step-2.5 Refusal -/

/-- Initial CTA `Scale.Cursor` for verbatim `oneShotProgram` at rank `r`, CTA `bx`, state `σ`. -/
noncomputable def oneShotCursor0 (G : Geom) (r bx : Nat) (σ : DistState) : Scale.Cursor :=
  Scale.Cursor.start (canonicalFrame0 G r bx σ)
    [allocAccStmt G.blockN, ldReduceStmt G.blockN, copyResultStmt G.blockN] []

/-- Continuation `Scale.Cursor` immediately after `allocAccStmt` (at `T.copy` tail). -/
noncomputable def oneShotCursor1 (G : Geom) (r bx : Nat) (σ : DistState) : Scale.Cursor :=
  Scale.Cursor.start (canonicalFrame1 G r bx σ) [copyResultStmt G.blockN] []

/-- Pre-copy cursor (`[allocAccStmt, ldReduceStmt]`), witnessing `#2736` `Cursor.next_readFree`. -/
noncomputable def oneShotPrefixCursor (G : Geom) (r bx : Nat) (σ : DistState) : Scale.Cursor :=
  Scale.Cursor.start (canonicalFrame0 G r bx σ) [allocAccStmt G.blockN, ldReduceStmt G.blockN] []

/-- Exact cut split of `oneShotCursor0`: `allocAccStmt` is local, `ldReduceStmt` is a site,
and there is no nested communication site inside local control flow. -/
theorem oneShotCursor0_split (G : Geom) (r bx : Nat) (σ : DistState) :
    (oneShotCursor0 G r bx σ).code = [allocAccStmt G.blockN] ∧
    (oneShotCursor0 G r bx σ).rest = [ldReduceStmt G.blockN, copyResultStmt G.blockN] ∧
    (oneShotCursor0 G r bx σ).localPrefix = .ok [allocAccStmt G.blockN] ∧
    Scale.Cursor.site [] (ldReduceStmt G.blockN) = Bool.true ∧
    Scale.Cursor.site [] (copyResultStmt G.blockN) = Bool.false := by
  refine ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- `oneShotCursor0.after` allocates fragment `acc` in the lexical frame with zero memory change. -/
theorem oneShotCursor0_after (G : Geom) (threads r bx : Nat) (σ τ : DistState) :
    (oneShotCursor0 G r bx σ).after (pilotCtaContext (canonicalScaleArgs G threads r bx)) τ =
      .ok (canonicalFrame1 G r bx τ) := by
  rfl

/-- `oneShotCursor0.segment` is propositionally equal to `idleSegment (ctaAgent r bx)`
(reads `∅`, writes `∅`, `run τ = some τ`) and satisfies `FootprintSound` via `Cursor.segment_sound`. -/
theorem oneShotCursor0_segment_eq_idle (G : Geom) (threads r bx : Nat) (σ : DistState) :
    (oneShotCursor0 G r bx σ).segment (pilotCtaContext (canonicalScaleArgs G threads r bx)) =
      idleSegment (ctaAgent r bx) ∧
    ((oneShotCursor0 G r bx σ).segment (pilotCtaContext (canonicalScaleArgs G threads r bx))).FootprintSound := by
  have hsound : ((oneShotCursor0 G r bx σ).segment
      (pilotCtaContext (canonicalScaleArgs G threads r bx))).FootprintSound :=
    Scale.Cursor.segment_sound (pilotCtaContext_allocsScoped G threads r bx)
      (canonicalFrame0_scoped G r bx σ)
  refine ⟨?_, hsound⟩
  cases h : (oneShotCursor0 G r bx σ).segment (pilotCtaContext (canonicalScaleArgs G threads r bx)) with
  | mk ag run rds wrs =>
    have hag : ag = ctaAgent r bx := by
      have := congrArg Segment.agent h
      exact this.symm
    have hrun : run = some := by
      funext τ
      have h1 : ((oneShotCursor0 G r bx σ).segment
          (pilotCtaContext (canonicalScaleArgs G threads r bx))).run τ = run τ :=
        congrArg (fun s => s.run τ) h
      rw [Scale.Cursor.after_memory, oneShotCursor0_after] at h1
      exact h1.symm
    have hrds : rds = fun _ => ∅ := by
      funext τ
      have h1 : ((oneShotCursor0 G r bx σ).segment
          (pilotCtaContext (canonicalScaleArgs G threads r bx))).reads τ = rds τ :=
        congrArg (fun s => s.reads τ) h
      have h0 : ((oneShotCursor0 G r bx σ).segment
          (pilotCtaContext (canonicalScaleArgs G threads r bx))).reads τ = ∅ := by
        change (∅ ∪ (∅ ∪ ∅)) = ∅
        simp
      exact h1.symm.trans h0
    have hwrs : wrs = fun _ => ∅ := by
      funext τ
      have h1 : ((oneShotCursor0 G r bx σ).segment
          (pilotCtaContext (canonicalScaleArgs G threads r bx))).writes τ = wrs τ :=
        congrArg (fun s => s.writes τ) h
      have h0 : ((oneShotCursor0 G r bx σ).segment
          (pilotCtaContext (canonicalScaleArgs G threads r bx))).writes τ = ∅ := by
        change (∅ ∪ (∅ ∪ ∅)) = ∅
        simp
      exact h1.symm.trans h0
    subst hag; subst hrun; subst hrds; subst hwrs; rfl

/-- `oneShotCursor0.next` runs `allocAccStmt` and cuts at `ldReduceStmt` with continuation
`oneShotCursor1`. -/
theorem oneShotCursor0_next (G : Geom) (threads r bx : Nat) (σ τ : DistState) :
    (oneShotCursor0 G r bx σ).next (pilotCtaContext (canonicalScaleArgs G threads r bx)) τ =
      .ok (some (ldReduceStmt G.blockN, oneShotCursor1 G r bx τ)) := by
  rfl

/-- **`#2736` Frame (`Cursor.next_frame`) on verbatim `oneShotProgram`:**
for every `G`, `threads`, `r`, `bx` and any states `τ₁, τ₂` with the same CTA-local state,
`oneShotCursor0`'s segment changes no cell outside `∅`, computes identical footprints,
succeeds with the same post-allocation lexical frame, and returns the exact same cut. -/
theorem oneShotCursor0_meta_frame (G : Geom) (threads r bx : Nat) (σ τ₁ τ₂ : DistState)
    (hl : DistState.SameLocal (ctaAgent r bx) τ₁ τ₂) :
    let ctx := pilotCtaContext (canonicalScaleArgs G threads r bx)
    let p0 := oneShotCursor0 G r bx σ
    (∀ q, q ∉ (p0.segment ctx).writes τ₁ → (canonicalFrame1 G r bx τ₁).memory.cell q = τ₁.cell q) ∧
    (p0.segment ctx).reads τ₂ = (p0.segment ctx).reads τ₁ ∧
    (p0.segment ctx).writes τ₂ = (p0.segment ctx).writes τ₁ ∧
    (∃ υ, p0.after ctx τ₂ = .ok { canonicalFrame1 G r bx τ₁ with memory := υ } ∧
      DistState.AgreesOn ((p0.segment ctx).writes τ₁) (canonicalFrame1 G r bx τ₁).memory υ ∧
      DistState.SameLocal (ctaAgent r bx) (canonicalFrame1 G r bx τ₁).memory υ) ∧
    p0.next ctx τ₂ = p0.next ctx τ₁ := by
  intro ctx p0
  have hseg := (oneShotCursor0_segment_eq_idle G threads r bx σ).1
  have hag : DistState.AgreesOn ((p0.segment ctx).reads τ₁) τ₁ τ₂ := by
    rw [hseg]; intro _ hp; simp [idleSegment] at hp
  exact Scale.Cursor.next_frame (pilotCtaContext_allocsScoped G threads r bx)
    (oneShotCursor0_after G threads r bx σ τ₁) hag hl

/-- **`#2736` WorkRuns (`Cursor.next_workRuns`) on verbatim `oneShotProgram`:**
the segment executes `allocAccStmt` with `execStmts`, the cut site is `ldReduceStmt`, and
sequential execution of the whole kernel body equals executing `[ldReduceStmt, copyResultStmt]`
from the post-allocation frame `canonicalFrame1`. -/
theorem oneShotCursor0_meta_workRuns (G : Geom) (threads r bx : Nat) (σ τ : DistState) :
    let ctx := pilotCtaContext (canonicalScaleArgs G threads r bx)
    let p0 := oneShotCursor0 G r bx σ
    let p1 := oneShotCursor1 G r bx τ
    execStmts ctx (p0.frame τ) p0.code = .ok (canonicalFrame1 G r bx τ) ∧
    p0.todo = p0.code ++ ldReduceStmt G.blockN :: p1.todo ∧
    Scale.Cursor.site p0.signals (ldReduceStmt G.blockN) = Bool.true ∧
    execStmts ctx (p0.frame τ) p0.todo =
      execStmts ctx (canonicalFrame1 G r bx τ) (ldReduceStmt G.blockN :: p1.todo) := by
  intro ctx p0 p1
  obtain ⟨f, hf, hexec, -, htodo, hsite, -, -, hseq⟩ :=
    Scale.Cursor.next_workRuns (oneShotCursor0_next G threads r bx σ τ)
  have hfeq : f = canonicalFrame1 G r bx τ := by
    rw [oneShotCursor0_after] at hf; cases hf; rfl
  subst hfeq
  exact ⟨hexec, htodo, hsite, hseq⟩

/-- **`#2736` ValidWork (`Cursor.next_validWork`) on verbatim `oneShotProgram`:**
`oneShotCursor0.next` cuts only at a declared site and preserves `signals = []`. -/
theorem oneShotCursor0_meta_validWork (G : Geom) (threads r bx : Nat) (σ τ : DistState) :
    Scale.Cursor.site (oneShotCursor0 G r bx σ).signals (ldReduceStmt G.blockN) = Bool.true ∧
    (oneShotCursor1 G r bx τ).signals = (oneShotCursor0 G r bx σ).signals :=
  Scale.Cursor.next_validWork (oneShotCursor0_next G threads r bx σ τ)

/-- **`#2736` ReadFree (`Cursor.next_readFree`) on verbatim `oneShotProgram`'s pre-copy prefix:**
`[allocAccStmt, ldReduceStmt]` is `ReadFree`, so its segment has empty read footprint and its
cut depends only on CTA-local state. (The trailing `T.copy(acc, result[...])` legitimately reads
the fragment `acc`, so the full 3-statement body has `p0.segment.reads = ∅` while `p1` is not read-free.) -/
theorem oneShotCursor0_prefix_meta_readFree (G : Geom) (threads r bx : Nat) (σ : DistState) :
    let ctx := pilotCtaContext (canonicalScaleArgs G threads r bx)
    let pre := oneShotPrefixCursor G r bx σ
    pre.ReadFree ctx ∧
    (∀ τ, (pre.segment ctx).reads τ = ∅) ∧
    (∀ τ₁ τ₂, DistState.SameLocal (ctaAgent r bx) τ₁ τ₂ → pre.next ctx τ₂ = pre.next ctx τ₁) := by
  intro ctx pre
  have hrf : pre.ReadFree ctx := by
    refine .stmt rfl (fun f => ?_) (.cut rfl (fun _ _ _ h => by cases h) (fun _ _ h => by cases h) .nil)
    simp [stmtFx, allocAccStmt, ctx, pilotCtaContext, ScaleArgs.execContext, canonicalScaleArgs, allocFx]
  have hmeta := Scale.Cursor.next_readFree (pilotCtaContext_allocsScoped G threads r bx) hrf
  refine ⟨hrf, hmeta.1, fun τ₁ τ₂ hl => ?_⟩
  exact (hmeta.2.1 hl (f := canonicalFrame1 G r bx τ₁) rfl).1

/-- **Exact step-2.5 refusal on verbatim `oneShotProgram`:**
`Cursor.resolveCut` refuses `T.multimem_ld_reduce` with `"unsupported communication site"`,
so `Cursor.cutAfter` returns the same error and `Cursor.program`'s segment fails closed (`none`)
for EVERY geometry `G`, rank `r`, CTA `bx`, signal layout `layout`, and memory state `τ`. -/
theorem oneShot_cursorProgram_refused (G : Geom) (threads r bx : Nat)
    (σ τ : DistState) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    let ctx := pilotCtaContext (canonicalScaleArgs G threads r bx)
    let p0 := oneShotCursor0 G r bx σ
    let p1 := oneShotCursor1 G r bx τ
    p1.resolveCut (ldReduceStmt G.blockN) (ctaAgent r bx) layout =
      .error "unsupported communication site" ∧
    p0.cutAfter ctx layout (canonicalFrame1 G r bx τ) =
      .error "unsupported communication site" ∧
    ((Scale.Cursor.program ctx layout).segment (.ok p0)).run τ = none := by
  refine ⟨rfl, rfl, ?_⟩
  change (((oneShotCursor0 G r bx σ).checkedEffect
      (pilotCtaContext (canonicalScaleArgs G threads r bx)) layout).run
      ((oneShotCursor0 G r bx σ).frame τ)).toOption.map (·.memory) = none
  rw [Scale.Cursor.checked_run, oneShotCursor0_after]
  rfl

/-! ## 3. AST-driven `one_shot` lowering via `Cursor.next`, `evalRegionOperand`, and `Scale.Mem.lowerMultimem` -/

/-- Per-element lowered communication plan for one CTA of `one_shot`:
- `loadAddrs`: the W1 plain per-replica load addresses extracted from
  `Scale.Mem.lowerMultimem (.ldReduce op)` across all `W` peers of the resolved `mcast_buf` slice;
- `dstAddr`: the private `result` destination cell resolved from `T.copy`'s destination slice. -/
structure ElemPlan where
  loadAddrs : List Addr
  dstAddr : Addr

/-- Program counter for the AST-generated `one_shot` launch (`oneShotPilotLaunch`).
Carries only the AST-extracted `ElemPlan` list (no hardcoded `mcastAddr` or `resultAddr`). -/
inductive PilotPC where
  | ldReduce (elems : List ElemPlan) (j q : Nat) (acc : ℝ)
  | storeResult (elems : List ElemPlan) (j : Nat) (val : ℝ)
  | done

/-- Step function for `oneShotPilotLaunch`, driven solely by the AST-extracted `ElemPlan`s. -/
noncomputable def pilotStep (a : Agent) : PilotPC → Next PilotPC
  | .ldReduce elems j q acc =>
    match elems[j]? with
    | some elem =>
      match elem.loadAddrs[q]? with
      | some p =>
        .emitGroup ⟨a, .access .load p .plain, .noValue⟩ [] fun vs =>
          let acc' := match vs with | [some v] => acc + cellReal v | _ => acc
          if q + 1 < elem.loadAddrs.length then .ldReduce elems j (q + 1) acc'
          else .storeResult elems j acc'
      | none => .finish
    | none => .finish
  | .storeResult elems j val =>
    match elems[j]? with
    | some elem =>
      .emitGroup ⟨a, .access .store elem.dstAddr .plain, .store (MemCell.real val)⟩ [] fun _ =>
        if j + 1 < elems.length then .ldReduce elems (j + 1) 0 0 else .done
    | none => .finish
  | .done => .finish

/-- Extract the W1 plain load address from each lane returned by `Scale.Mem.lowerMultimem`. -/
def extractLoadAddrs : List (List Event) → Except String (List Addr)
  | [] => .ok []
  | [.access .load p .plain] :: rest => return p :: (← extractLoadAddrs rest)
  | _ :: _ => .error "expected singleton W1 plain load multimem lane"

/-- Evaluate the post-cursor operand/copy/multimem lowering tail of `one_shot` given
validated `args`, post-prefix frame `f1`, and the AST operand expressions & `reduceOp`. -/
def lowerOneShotTail (args : ScaleArgs) (f1 : Expr.Frame)
    (srcExpr accExpr dstExpr : Value) (reduceOp : Scale.Mem.MultimemReduceOp) :
    Except String (List ElemPlan) := do
  let srcReg ← evalRegionOperand args f1 srcExpr
  let accReg ← evalRegionOperand args f1 accExpr
  let dstReg ← evalRegionOperand args f1 dstExpr
  unless accReg.base.space == .fragment args.cta do
    throw "T.multimem_ld_reduce accumulator must be a CTA fragment"
  let [len] := srcReg.extents
    | throw "expected 1D slice for one_shot"
  unless accReg.extents == [len] && dstReg.extents == [len] && 0 < len do
    throw "one_shot operand extents mismatch"
  unless Ops.copyAdmits args.ctaAgent accReg dstReg do
    throw "A5.2 copyAdmits rejected T.copy(acc, dst)"
  (List.range len).mapM fun j => do
    let pArgs ← args.multimemArgs (srcReg.addrAt [j]) args.ctaAgent
    let some (.lanes lanes) := Scale.Mem.lowerMultimem (.ldReduce reduceOp) pArgs
      | throw "Scale.Mem.lowerMultimem refused multimem_ld_reduce"
    let loadAddrs ← extractLoadAddrs lanes
    return ⟨loadAddrs, dstReg.addrAt [j]⟩

/-- Check that a local prefix statement is an allocation-only assignment (`T.alloc_fragment` or
`T.alloc_shared` bound to a plain variable), which has zero memory reads/writes in `Exec`.
Any memory-writing or non-allocation statement before the communication site is refused. -/
def isAllocOnlyStmt : Statement → Bool
  | .assign (.variable _) (.call callee _) =>
    callee == `T.alloc_fragment || callee == `T.alloc_shared
  | _ => Bool.false

/-- Lower one CTA `(r, bx)` of a `one_shot`-style TileScale `Program` directly from its AST:
1. Specializes `p` via `Program.bind` (`boundOneShot`);
2. Extracts validated `ScaleArgs` via `ScaleArgs.ofSpecializedKernel` (`pilotScaleArgs`);
3. Runs step-2.4/2.6 `Scale.Cursor.next` over the local prefix, which rejects any nested
   communication site (`Cursor.localPrefix`);
4. Refuses any local prefix statement that is not an allocation-only assignment
   (`isAllocOnlyStmt`), preventing memory-writing prefixes from being dropped by `idleSegment`;
5. Matches the cut site `T.multimem_ld_reduce` (requiring an explicit `reduce_op` that lowers via
   `Scale.Mem.lowerMultimem`) and the local `T.copy` tail (`!Cursor.site [] copyStmt`);
6. Resolves `srcReg`, `accReg`, and `dstReg` via `evalRegionOperand` in the post-prefix frame `f1`,
   checks shapes, fragment allocation space, and A5.2 `Ops.copyAdmits`;
7. Lowers every element `j < len` through `args.multimemArgs` + `Scale.Mem.lowerMultimem (.ldReduce op)`
   into `ElemPlan`. -/
noncomputable def lowerOneShotCta (p : Program) (G : Geom) (threads r bx : Nat) :
    Except String (List ElemPlan) := do
  let pSpec ← boundOneShot p G threads
  let args ← pilotScaleArgs p G threads r bx
  let body ← kernelBodyOf pSpec
  let σ0 := pilotInitState G.W
  let f0 ← args.toExecFrame σ0 (some (.real .triv))
  let c0 := Scale.Cursor.start f0 body []
  let some (cutStmt, c1) ← c0.next (pilotCtaContext args) σ0
    | throw "expected a communication site in one_shot body"
  unless c0.code.all isAllocOnlyStmt do
    throw "non-allocation statement in local prefix before communication site"
  let .invoke `T.multimem_ld_reduce cutArgs := cutStmt
    | throw "expected T.multimem_ld_reduce at cut site"
  let [.pos srcExpr, .pos accExpr, opArg] := cutArgs
    | throw "expected 3 arguments to T.multimem_ld_reduce"
  let some reduceOp := reduceOpArg [opArg]
    | throw "invalid reduce_op on T.multimem_ld_reduce"
  let [copyStmt] := c1.todo
    | throw "expected single T.copy statement after T.multimem_ld_reduce"
  unless !Scale.Cursor.site [] copyStmt do
    throw "expected local T.copy without peer keywords"
  let .ident accName := accExpr
    | throw "expected identifier accumulator on T.multimem_ld_reduce"
  let .invoke `T.copy [.pos (.ident copySrcName), .pos copyDst] := copyStmt
    | throw "expected T.copy(acc, dst) after T.multimem_ld_reduce"
  unless copySrcName == accName do
    throw "T.copy source does not match T.multimem_ld_reduce accumulator"
  lowerOneShotTail args (c1.frame σ0) srcExpr (.ident accName) copyDst reduceOp

/-- Lower every active CTA `(r, bx)` (`r < G.W`, `bx < G.numCtas`) of `p`. Fails closed at the
whole-launch level (`.error`) if ANY active CTA fails `lowerOneShotCta`. -/
noncomputable def lowerOneShotGrid (p : Program) (G : Geom) (threads : Nat) :
    Except String (List (List (List ElemPlan))) :=
  (List.range G.W).mapM fun r =>
    (List.range G.numCtas).mapM fun bx =>
      lowerOneShotCta p G threads r bx

/-- Start function constructed from a validated full-grid lowering table `grid[r][bx]`. -/
def pilotStartOfGrid (G : Geom) (grid : List (List (List ElemPlan))) : Agent → Option PilotPC
  | .cta ⟨r, [bx]⟩ =>
    if r < G.W ∧ bx < G.numCtas then
      match grid[r]? >>= fun row => row[bx]? with
      | some elems => some (.ldReduce elems 0 0 0)
      | none => none
    else none
  | _ => none

/-- S4 distributed launch built from a validated full-grid lowering table `grid`.
The per-element exact-`ℝ` sum accumulation and plain store live in the pilot's hand-written
step function `pilotStep`; `Scale.Mem.lowerMultimem` supplies the W1 load addresses. -/
noncomputable def pilotLaunchOfGrid (G : Geom) (grid : List (List (List ElemPlan)))
    (w : CellWrites) : Launch PilotPC where
  program a := ⟨fun _ => idleSegment a, fun pc _ => pilotStep a pc⟩
  start := pilotStartOfGrid G grid
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Whole-launch fail-closed generator for the `one_shot` Cursor pilot: lowers every active CTA
`(r, bx)` (`r < G.W`, `bx < G.numCtas`) via `lowerOneShotCta` and returns `.error` if ANY active
CTA fails to lower (never silently omitting a refused CTA). Matches only the single 3-statement
`one_shot` kernel shape (allocation-only prefix / `T.multimem_ld_reduce` cut / local `T.copy` tail),
with per-element sum accumulation and plain stores supplied by `pilotStep`. -/
noncomputable def buildOneShotPilotLaunch (p : Program) (G : Geom) (threads : Nat)
    (w : CellWrites) : Except String (Launch PilotPC) := do
  let grid ← lowerOneShotGrid p G threads
  return pilotLaunchOfGrid G grid w

/-- Exact expected `List ElemPlan` for CTA `(r, bx)` of `oneShotProgram`. -/
def canonicalElems (G : Geom) (r bx : Nat) : List ElemPlan :=
  (List.range G.blockN).map fun j =>
    ⟨(List.range G.W).map fun q => mcastAddr q (oneShotOffset G bx j),
     resultAddr r (oneShotOffset G bx j)⟩

/-- Exact expected full-grid lowering table for `oneShotProgram`. -/
def canonicalGrid (G : Geom) : List (List (List ElemPlan)) :=
  (List.range G.W).map fun r =>
    (List.range G.numCtas).map fun bx =>
      canonicalElems G r bx

/-! ### Symbolic proof that `lowerOneShotCta oneShotProgram` produces `canonicalElems` -/

private theorem eval_int_nat (f : Expr.Frame) {n : Nat} (h : n < int32Limit) :
    Expr.eval f (.integer n) = .ok (.integer (Int.ofNat n)) := by
  have h' : n < 2147483648 := by unfold int32Limit at h; omega
  rw [Expr.eval.eq_def]
  simp [h', bind, Except.bind, pure, Except.pure]

private theorem eval_binary_add_int (f : Expr.Frame) {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a))
    (hy : Expr.eval f y = .ok (.integer b))
    (hlo : (-2 ^ 31 : Int) ≤ a + b) (hhi : a + b < (2 ^ 31 : Int)) :
    Expr.eval f (.binary .add x y) = .ok (.integer (a + b)) := by
  rw [Expr.eval.eq_def]
  simp only [hx, hy, bind, Except.bind]
  have hok : (-2 ^ 31 ≤ a + b && a + b < 2 ^ 31) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨hlo, hhi⟩
  change (if (-2 ^ 31 ≤ a + b && a + b < 2 ^ 31) = Bool.true
    then Except.ok (Expr.Scalar.integer (a + b))
    else Except.error "signed int32 overflow") = _
  rw [if_pos hok]

private theorem eval_binary_mul_int (f : Expr.Frame) {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a))
    (hy : Expr.eval f y = .ok (.integer b))
    (hlo : (-2 ^ 31 : Int) ≤ a * b) (hhi : a * b < (2 ^ 31 : Int)) :
    Expr.eval f (.binary .mul x y) = .ok (.integer (a * b)) := by
  rw [Expr.eval.eq_def]
  simp only [hx, hy, bind, Except.bind]
  have hok : (-2 ^ 31 ≤ a * b && a * b < 2 ^ 31) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨hlo, hhi⟩
  change (if (-2 ^ 31 ≤ a * b && a * b < 2 ^ 31) = Bool.true
    then Except.ok (Expr.Scalar.integer (a * b))
    else Except.error "signed int32 overflow") = _
  rw [if_pos hok]

private theorem eval_binary_add_nat (f : Expr.Frame) {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer (Int.ofNat a)))
    (hy : Expr.eval f y = .ok (.integer (Int.ofNat b)))
    (hlt : a + b < int32Limit) :
    Expr.eval f (.binary .add x y) = .ok (.integer (Int.ofNat (a + b))) := by
  have hsum : (Int.ofNat a) + (Int.ofNat b) = Int.ofNat (a + b) := rfl
  have hlo : (-2 ^ 31 : Int) ≤ Int.ofNat a + Int.ofNat b := by
    rw [hsum]; change (-2147483648 : Int) ≤ ((a + b : Nat) : Int); omega
  have hhi : Int.ofNat a + Int.ofNat b < (2 ^ 31 : Int) := by
    unfold int32Limit at hlt
    rw [hsum]; change ((a + b : Nat) : Int) < (2147483648 : Int); omega
  simpa only [hsum] using eval_binary_add_int f hx hy hlo hhi

private theorem eval_binary_mul_nat (f : Expr.Frame) {x y : Value} {a b : Nat}
    (hx : Expr.eval f x = .ok (.integer (Int.ofNat a)))
    (hy : Expr.eval f y = .ok (.integer (Int.ofNat b)))
    (hlt : a * b < int32Limit) :
    Expr.eval f (.binary .mul x y) = .ok (.integer (Int.ofNat (a * b))) := by
  have hprod : (Int.ofNat a) * (Int.ofNat b) = Int.ofNat (a * b) := rfl
  have hlo : (-2 ^ 31 : Int) ≤ Int.ofNat a * Int.ofNat b := by
    rw [hprod]; change (-2147483648 : Int) ≤ ((a * b : Nat) : Int); omega
  have hhi : Int.ofNat a * Int.ofNat b < (2 ^ 31 : Int) := by
    unfold int32Limit at hlt
    rw [hprod]; change ((a * b : Nat) : Int) < (2147483648 : Int); omega
  simpa only [hprod] using eval_binary_mul_int f hx hy hlo hhi

private theorem eval_slice_bounds {G : Geom} {threads r bx : Nat}
    (hV : OneShotPilotValid G threads) (hbx : bx < G.numCtas) (σ : DistState) :
    let args := canonicalScaleArgs G threads r bx
    let f1 := canonicalFrame1 G r bx σ
    evalScaleSubscripts args f1 [oneShotSliceIdx G.blockN] =
      .ok [.range (some (Int.ofNat (bx * G.blockN))) (some (Int.ofNat ((bx + 1) * G.blockN)))] := by
  rcases hV with ⟨⟨hdvd, hctas⟩, -, hsum, -, -⟩
  have hmulEq : G.numCtas * G.blockN = G.nElems := by rw [hctas, Nat.div_mul_cancel hdvd]
  have hhiLe : (bx + 1) * G.blockN ≤ G.nElems := by
    rw [← hmulEq]; exact Nat.mul_le_mul_right G.blockN hbx
  have hloLe : bx * G.blockN ≤ G.nElems := by nlinarith
  have hnLt : G.nElems < int32Limit := by unfold int32Limit at hsum ⊢; have := G.hBlock; omega
  have hbx1Lt : bx + 1 < int32Limit := by
    have : bx + 1 ≤ (bx + 1) * G.blockN := Nat.le_mul_of_pos_right _ G.hBlock
    omega
  have hbLt : G.blockN < int32Limit := by unfold int32Limit at hsum ⊢; have := G.hN; omega
  have hloLt : bx * G.blockN < int32Limit := Nat.lt_of_le_of_lt hloLe hnLt
  have hhiLt : (bx + 1) * G.blockN < int32Limit := Nat.lt_of_le_of_lt hhiLe hnLt
  have h1Lt : (1 : Nat) < int32Limit := by unfold int32Limit; omega
  intro args f1
  have hbxEval : Expr.eval f1 (.ident `bx) = .ok (.integer (Int.ofNat bx)) := by
    rw [Expr.eval.eq_def]; rfl
  have hPure1 : hasScaleQuery (.binary .mul (.ident `bx) (.integer G.blockN)) = Bool.false := by
    simp [hasScaleQuery]
  have hPure2 : hasScaleQuery
      (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer G.blockN)) = Bool.false := by
    simp [hasScaleQuery]
  have hloEval : evalScaleInt args f1 (.binary .mul (.ident `bx) (.integer G.blockN)) =
      .ok (Int.ofNat (bx * G.blockN)) := by
    unfold evalScaleInt
    rw [evalScaleExpr_eq_eval_of_pure args f1 _ hPure1,
      eval_binary_mul_nat f1 hbxEval (eval_int_nat f1 hbLt) hloLt]
    rfl
  have haddEval : Expr.eval f1 (.binary .add (.ident `bx) (.integer 1)) =
      .ok (.integer (Int.ofNat (bx + 1))) :=
    eval_binary_add_nat f1 hbxEval (eval_int_nat f1 h1Lt) hbx1Lt
  have hhiEval : evalScaleInt args f1
      (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer G.blockN)) =
      .ok (Int.ofNat ((bx + 1) * G.blockN)) := by
    unfold evalScaleInt
    rw [evalScaleExpr_eq_eval_of_pure args f1 _ hPure2,
      eval_binary_mul_nat f1 haddEval (eval_int_nat f1 hbLt) hhiLt]
    rfl
  simp [evalScaleSubscripts, oneShotSliceIdx, hloEval, hhiEval, bind, Except.bind, pure, Except.pure,
    Functor.map, Except.map]

private theorem select_oneShot_slice {G : Geom} (hV : OneShotValid G) {bx : Nat}
    (hbx : bx < G.numCtas) (base : Addr) (hOff : base.offset = 0) :
    Expr.Region.select ⟨base, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩
      [.range (some (Int.ofNat (bx * G.blockN))) (some (Int.ofNat ((bx + 1) * G.blockN)))] =
      .ok ⟨{ base with offset := bx * G.blockN }, Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ := by
  rcases hV with ⟨hdvd, hctas⟩
  have hmulEq : G.numCtas * G.blockN = G.nElems := by rw [hctas, Nat.div_mul_cancel hdvd]
  have hhiLe : (bx + 1) * G.blockN ≤ G.nElems := by
    rw [← hmulEq]; exact Nat.mul_le_mul_right G.blockN hbx
  have hloLeHi : bx * G.blockN ≤ (bx + 1) * G.blockN := by nlinarith
  have hsub : (Int.ofNat ((bx + 1) * G.blockN) - Int.ofNat (bx * G.blockN)).toNat = G.blockN := by
    have hdiff : (bx + 1) * G.blockN = bx * G.blockN + G.blockN := by ring
    rw [hdiff]
    change (((bx * G.blockN + G.blockN : Nat) : Int) - ((bx * G.blockN : Nat) : Int)).toNat = G.blockN
    omega
  unfold Expr.Region.select
  have h1 : (0 : Int) ≤ Int.ofNat (bx * G.blockN) := Int.natCast_nonneg _
  have h2 : Int.ofNat (bx * G.blockN) ≤ Int.ofNat ((bx + 1) * G.blockN) := Int.ofNat_le.2 hloLeHi
  have h3 : Int.ofNat ((bx + 1) * G.blockN) ≤ (G.nElems : Int) := Int.ofNat_le.2 hhiLe
  simp only [Expr.denseAxes, List.length_cons, List.length_nil, beq_self_eq_true, ↓reduceIte,
    List.zip_cons_cons, List.zip_nil_left, forIn, List.forIn'_cons,
    List.forIn'_nil, Option.getD_some, bind, Except.bind, pure, Except.pure, List.prod_nil,
    h1, h2, h3, decide_true, Bool.and_self, hOff, hsub]
  simp only [Nat.zero_add, Nat.mul_one, List.nil_append]
  rfl

/-- A5.2 `Ops.copyAdmits` holds for `T.copy(acc, result[bx*blockN:(bx+1)*blockN])` for every
symbolic geometry `G` and CTA `(r, bx)`. -/
theorem oneShot_copyAdmits_from_ast (G : Geom) (r bx : Nat) :
    Ops.copyAdmits (ctaAgent r bx) (accRegion G r bx)
      ⟨resultAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ = Bool.true := by
  have hdisj : ∀ p ∈ (accRegion G r bx).addrs,
      p ∉ (⟨resultAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ : Expr.Region).addrs := by
    intro p hp hq
    obtain ⟨i1, _, rfl⟩ := List.mem_map.1 hp
    obtain ⟨i2, _, heq⟩ := List.mem_map.1 hq
    have hsp := congrArg Addr.space heq
    simp [Expr.Region.addrAt, accRegion, resultAddr] at hsp
  have hflat : ∀ l : List Nat, l.flatMap (fun i => [[i]]) = l.map (fun j => [j]) := by
    intro l
    induction l with
    | nil => rfl
    | cons x xs ih => simp [ih]
  have hnodup : ((Ops.copyIndices ⟨resultAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩).map
      fun j => (⟨resultAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ : Expr.Region).addrAt
        (Expr.expand [G.blockN] j)).Nodup := by
    by_cases hb1 : G.blockN = 1
    · rw [hb1]
      simp [Ops.copyIndices, Expr.Region.extents, Expr.denseAxes, Expr.squeeze, Expr.indices]
    · have hsq : Expr.squeeze [G.blockN] = [G.blockN] := by simp [Expr.squeeze, hb1]
      have hidx : Expr.indices [G.blockN] = (List.range G.blockN).map (fun j => [j]) := by
        simp [Expr.indices, hflat]
      rw [Ops.copyIndices,
        show (⟨resultAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ : Expr.Region).extents = [G.blockN] from rfl,
        hsq, hidx, List.map_map]
      apply List.Nodup.map _ List.nodup_range
      intro a b hab
      have hoff := congrArg Addr.offset hab
      simp [Expr.expand, hb1, Expr.Region.addrAt, Expr.offsetOf, Expr.denseAxes, resultAddr] at hoff
      exact hoff
  have hdisjBool : (accRegion G r bx).addrs.all (fun p =>
      !(⟨resultAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ : Expr.Region).addrs.contains p) = Bool.true := by
    rw [List.all_eq_true]
    intro p hp
    simp only [Bool.not_eq_true']
    cases hc : (⟨resultAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ : Expr.Region).addrs.contains p with
    | «false» => rfl
    | «true» => exact absurd (List.contains_iff_mem.1 hc) (hdisj p hp)
  unfold Ops.copyAdmits
  simp only [ctaAgent, Agent.cta?, Ops.copySpace, accRegion, resultAddr, beq_self_eq_true,
    Bool.and_self, Ops.copyDTypes, Expr.Region.extents, Expr.denseAxes, List.map_cons,
    List.map_nil, Ops.isFragment, Bool.and_false, Bool.not_false, Bool.true_or,
    Bool.true_and, Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨hdisjBool, hnodup⟩

private theorem extractLoadAddrs_map (xs : List Nat) (f : Nat → Addr) :
    extractLoadAddrs (xs.map fun q => [.access .load (f q) .plain]) = .ok (xs.map f) := by
  induction xs with
  | nil => rfl
  | cons q qs ih =>
    simp [extractLoadAddrs, ih, bind, Except.bind, pure, Except.pure]

/-- Symbolic lowering theorem: for EVERY `OneShotPilotValid G threads`, rank `r < G.W`, and
CTA `bx < G.numCtas`, running `lowerOneShotCta` on verbatim `oneShotProgram` succeeds and
yields `canonicalElems G r bx`. -/
theorem lowerOneShotCta_oneShotProgram {G : Geom} {threads r bx : Nat}
    (hV : OneShotPilotValid G threads) (hr : r < G.W) (hbx : bx < G.numCtas) :
    lowerOneShotCta oneShotProgram G threads r bx = .ok (canonicalElems G r bx) := by
  obtain ⟨hArgs, _⟩ := pilotScaleArgs_oneShotProgram hV hr hbx
  have hF0 := canonicalScaleArgs_toExecFrame hV hr hbx (pilotInitState G.W) rfl
  have hSub := eval_slice_bounds (r := r) hV hbx (pilotInitState G.W)
  have hSelSrc := select_oneShot_slice hV.1 hbx (mcastAddr r 0) rfl
  have hSelDst := select_oneShot_slice hV.1 hbx (resultAddr r 0) rfl
  have hAdmit := oneShot_copyAdmits_from_ast G r bx
  have hStep : lowerOneShotCta oneShotProgram G threads r bx =
      lowerOneShotTail (canonicalScaleArgs G threads r bx)
        (canonicalFrame1 G r bx (pilotInitState G.W))
        (.index `mcast_buf [oneShotSliceIdx G.blockN])
        (.ident `acc)
        (.index `result [oneShotSliceIdx G.blockN])
        .add := by
    unfold lowerOneShotCta
    rw [boundOneShot_oneShotProgram, hArgs]
    simp only [bind, Except.bind, pure, Except.pure, kernelBodyOf, specializedOneShot, hF0,
      List.isEmpty_nil, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
    rw [show (Scale.Cursor.start (canonicalFrame0 G r bx (pilotInitState G.W))
        [allocAccStmt G.blockN, ldReduceStmt G.blockN, copyResultStmt G.blockN] []).next
        (pilotCtaContext (canonicalScaleArgs G threads r bx)) (pilotInitState G.W) =
        .ok (some (ldReduceStmt G.blockN, oneShotCursor1 G r bx (pilotInitState G.W))) from
      oneShotCursor0_next G threads r bx (pilotInitState G.W) (pilotInitState G.W)]
    rfl
  rw [hStep]
  have hSrc : evalRegionOperand (canonicalScaleArgs G threads r bx)
      (canonicalFrame1 G r bx (pilotInitState G.W))
      (.index `mcast_buf [oneShotSliceIdx G.blockN]) =
      .ok ⟨mcastAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ := by
    unfold evalRegionOperand
    change (do
      let reg ← Except.ok (⟨mcastAddr r 0, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩ : Expr.Region)
      reg.select (← evalScaleSubscripts (canonicalScaleArgs G threads r bx)
        (canonicalFrame1 G r bx (pilotInitState G.W)) [oneShotSliceIdx G.blockN])) = _
    rw [hSub]
    exact hSelSrc
  have hDst : evalRegionOperand (canonicalScaleArgs G threads r bx)
      (canonicalFrame1 G r bx (pilotInitState G.W))
      (.index `result [oneShotSliceIdx G.blockN]) =
      .ok ⟨resultAddr r (bx * G.blockN), Expr.denseAxes [G.blockN], .bf16, Bool.false⟩ := by
    unfold evalRegionOperand
    change (do
      let reg ← Except.ok (⟨resultAddr r 0, Expr.denseAxes [G.nElems], .bf16, Bool.false⟩ : Expr.Region)
      reg.select (← evalScaleSubscripts (canonicalScaleArgs G threads r bx)
        (canonicalFrame1 G r bx (pilotInitState G.W)) [oneShotSliceIdx G.blockN])) = _
    rw [hSub]
    exact hSelDst
  have hAcc : evalRegionOperand (canonicalScaleArgs G threads r bx)
      (canonicalFrame1 G r bx (pilotInitState G.W)) (.ident `acc) =
      .ok (accRegion G r bx) := rfl
  unfold lowerOneShotTail
  rw [hSrc, hAcc, hDst]
  have hCta : (canonicalScaleArgs G threads r bx).ctaAgent = ctaAgent r bx := rfl
  have hCtaSpace : (canonicalScaleArgs G threads r bx).cta = ⟨r, [bx]⟩ := rfl
  rw [hCta]
  simp only [bind, Except.bind, pure, Except.pure]
  rw [hAdmit]
  simp only [hCtaSpace, accRegion, beq_self_eq_true, ↓reduceIte, Expr.Region.extents, Expr.denseAxes,
    List.map_cons, List.map_nil, List.prod_nil, G.hBlock, decide_true, Bool.and_self]
  have hElem : ∀ j : Nat,
      (do
        let pArgs ← (canonicalScaleArgs G threads r bx).multimemArgs
          ((⟨mcastAddr r (bx * G.blockN), [⟨G.blockN, 1⟩], .bf16, Bool.false⟩ : Expr.Region).addrAt [j])
          (ctaAgent r bx)
        let some (.lanes lanes) := Scale.Mem.lowerMultimem (.ldReduce .add) pArgs
          | throw "Scale.Mem.lowerMultimem refused multimem_ld_reduce"
        let loadAddrs ← extractLoadAddrs lanes
        return ElemPlan.mk loadAddrs
          ((⟨resultAddr r (bx * G.blockN), [⟨G.blockN, 1⟩], .bf16, Bool.false⟩ : Expr.Region).addrAt [j])) =
      .ok ⟨(List.range G.W).map fun q => mcastAddr q (oneShotOffset G bx j),
           resultAddr r (oneShotOffset G bx j)⟩ := by
    intro j
    have hSrcAddr : (⟨mcastAddr r (bx * G.blockN), [⟨G.blockN, 1⟩], .bf16, Bool.false⟩ : Expr.Region).addrAt [j] =
        mcastAddr r (oneShotOffset G bx j) := by
      simp [Expr.Region.addrAt, Expr.offsetOf, mcastAddr, oneShotOffset]
    have hDstAddr : (⟨resultAddr r (bx * G.blockN), [⟨G.blockN, 1⟩], .bf16, Bool.false⟩ : Expr.Region).addrAt [j] =
        resultAddr r (oneShotOffset G bx j) := by
      simp [Expr.Region.addrAt, Expr.offsetOf, resultAddr, oneShotOffset]
    rw [hSrcAddr, hDstAddr]
    obtain ⟨pArgs, hpArgs, hLow, -⟩ := ScaleArgs.multimemArgs_lower
      (args := canonicalScaleArgs G threads r bx)
      (p := mcastAddr r (oneShotOffset G bx j))
      (issuer := ctaAgent r bx)
      G.hW rfl (by simp [canonicalScaleArgs, isSymm, mcastAddr, mcastReg])
    simp only [hpArgs, hLow, bind, Except.bind, pure, Except.pure]
    change (extractLoadAddrs ((List.range G.W).map fun q =>
        [.access .load (mcastAddr q (oneShotOffset G bx j)) .plain]) >>= fun loadAddrs =>
      Except.ok (ElemPlan.mk loadAddrs (resultAddr r (oneShotOffset G bx j)))) = _
    rw [extractLoadAddrs_map]
    rfl
  suffices hs : ∀ js : List Nat,
      js.mapM (fun j => do
        let pArgs ← (canonicalScaleArgs G threads r bx).multimemArgs
          ((⟨mcastAddr r (bx * G.blockN), [⟨G.blockN, 1⟩], .bf16, Bool.false⟩ : Expr.Region).addrAt [j])
          (ctaAgent r bx)
        let some (.lanes lanes) := Scale.Mem.lowerMultimem (.ldReduce .add) pArgs
          | throw "Scale.Mem.lowerMultimem refused multimem_ld_reduce"
        let loadAddrs ← extractLoadAddrs lanes
        return ElemPlan.mk loadAddrs
          ((⟨resultAddr r (bx * G.blockN), [⟨G.blockN, 1⟩], .bf16, Bool.false⟩ : Expr.Region).addrAt [j])) =
      .ok (js.map fun j =>
        ⟨(List.range G.W).map fun q => mcastAddr q (oneShotOffset G bx j),
         resultAddr r (oneShotOffset G bx j)⟩) by
    exact hs (List.range G.blockN)
  intro js
  induction js with
  | nil => rfl
  | cons j js ih =>
    rw [List.mapM_cons, hElem j, ih]
    rfl

private theorem mapM_ok_of_forall {α β : Type} {f : α → Except String β} {g : α → β}
    {xs : List α} (h : ∀ x ∈ xs, f x = .ok (g x)) : xs.mapM f = .ok (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    rw [List.mapM_cons, h a (List.mem_cons_self ..), ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]
    rfl

private theorem mapM_error_of_mem_error {α β : Type} {f : α → Except String β} {xs : List α}
    {x : α} (hx : x ∈ xs) (herr : (f x).toOption = none) : (xs.mapM f).toOption = none := by
  induction xs with
  | nil => cases hx
  | cons a as ih =>
    simp only [List.mem_cons] at hx
    rw [List.mapM_cons]
    cases hfa : f a with
    | error e => rfl
    | ok v =>
      rcases hx with rfl | hmem
      · rw [hfa] at herr; cases herr
      · have hrest := ih hmem
        cases hrest' : as.mapM f with
        | error e => rfl
        | ok vs => rw [hrest'] at hrest; cases hrest

/-- Full-grid lowering theorem: for EVERY `OneShotPilotValid G threads`, `lowerOneShotGrid`
lowers every active CTA `(r, bx)` of verbatim `oneShotProgram` to `canonicalGrid G`. -/
theorem lowerOneShotGrid_oneShotProgram {G : Geom} {threads : Nat}
    (hV : OneShotPilotValid G threads) :
    lowerOneShotGrid oneShotProgram G threads = .ok (canonicalGrid G) := by
  unfold lowerOneShotGrid canonicalGrid
  apply mapM_ok_of_forall
  intro r hr
  have hr' : r < G.W := List.mem_range.1 hr
  apply mapM_ok_of_forall
  intro bx hbx
  exact lowerOneShotCta_oneShotProgram hV hr' (List.mem_range.1 hbx)

/-- Whole-launch generation theorem: for EVERY `OneShotPilotValid G threads` and `w : CellWrites`,
`buildOneShotPilotLaunch oneShotProgram G threads w` succeeds and yields
`pilotLaunchOfGrid G (canonicalGrid G) w`. -/
theorem buildOneShotPilotLaunch_oneShotProgram {G : Geom} {threads : Nat}
    (hV : OneShotPilotValid G threads) (w : CellWrites) :
    buildOneShotPilotLaunch oneShotProgram G threads w =
      .ok (pilotLaunchOfGrid G (canonicalGrid G) w) := by
  unfold buildOneShotPilotLaunch
  rw [lowerOneShotGrid_oneShotProgram hV]
  rfl

/-- Whole-launch fail-closed theorem: if ANY active CTA `(r, bx)` (`r < G.W`, `bx < G.numCtas`)
fails to lower, then `buildOneShotPilotLaunch` refuses the entire launch (`.toOption = none`). -/
theorem buildOneShotPilotLaunch_refuses_if_cta_refused {p : Program} {G : Geom}
    {threads r bx : Nat} (w : CellWrites) (hr : r < G.W) (hbx : bx < G.numCtas)
    (herr : (lowerOneShotCta p G threads r bx).toOption = none) :
    (buildOneShotPilotLaunch p G threads w).toOption = none := by
  have hrow : (((List.range G.numCtas).mapM fun bx' =>
      lowerOneShotCta p G threads r bx')).toOption = none :=
    mapM_error_of_mem_error (List.mem_range.2 hbx) herr
  have hgrid : (lowerOneShotGrid p G threads).toOption = none :=
    mapM_error_of_mem_error (List.mem_range.2 hr) hrow
  unfold buildOneShotPilotLaunch
  cases h : lowerOneShotGrid p G threads with
  | error e => rfl
  | ok g => rw [h] at hgrid; cases hgrid

/-! ## 4. Lockstep Bisimulation & Equivalence with `oneShotLaunch` + Full S4/S7 Correctness Transfer -/

/-- Map an `OneShotPC` to its exact corresponding `PilotPC` for CTA `(r, bx)`. -/
def embedPC (G : Geom) : OneShotPC → PilotPC
  | .ldReduce r bx j q acc => .ldReduce (canonicalElems G r bx) j q acc
  | .storeResult r bx j val => .storeResult (canonicalElems G r bx) j val
  | .done => .done

/-- Ownership invariant of `OneShotPC` at CTA `(r, bx)`. -/
def OneShotOwned (G : Geom) (r bx : Nat) : OneShotPC → Prop
  | .ldReduce r' bx' j q _ => r' = r ∧ bx' = bx ∧ j < G.blockN ∧ q < G.W
  | .storeResult r' bx' j _ => r' = r ∧ bx' = bx ∧ j < G.blockN
  | .done => True

/-- Functorial action on `Dist.Next`. -/
def mapNext {α β : Type} (f : α → β) : Next α → Next β
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (fun vs => f (k vs))

/-- Functorial action on `Dist.Cursor`. -/
def mapCursor {α β : Type} (f : α → β) : Dist.Cursor α → Dist.Cursor β
  | .ready pc => .ready (f pc)
  | .waiting h t k => .waiting h t (fun vs => f (k vs))

private theorem mapCursor_nextCursor {α β : Type} (f : α → β) (n : Next α) :
    (mapNext f n).cursor = n.cursor.map (mapCursor f) := by
  cases n <;> rfl

/-- Exact `start` agreement between `pilotLaunchOfGrid G (canonicalGrid G) w` and `oneShotLaunch`. -/
theorem pilotLaunch_start_eq (G : Geom) (w : CellWrites) (a : Agent) :
    (pilotLaunchOfGrid G (canonicalGrid G) w).start a =
      ((oneShotLaunch G w).start a).map (embedPC G) := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pid⟩
    cases pid with
    | nil => rfl
    | cons bx rest =>
      cases rest with
      | cons _ _ => rfl
      | nil =>
        simp only [pilotLaunchOfGrid, pilotStartOfGrid, oneShotLaunch, oneShotStart]
        by_cases h : r < G.W ∧ bx < G.numCtas
        · rw [if_pos h, if_pos h]
          have hr : (canonicalGrid G)[r]? =
              some ((List.range G.numCtas).map fun bx' => canonicalElems G r bx') := by
            simp [canonicalGrid, h.1]
          have hbx : ((List.range G.numCtas).map fun bx' => canonicalElems G r bx')[bx]? =
              some (canonicalElems G r bx) := by
            simp [h.2]
          simp [hr, hbx, embedPC]
        · rw [if_neg h, if_neg h]; rfl
  | _ => rfl

/-- Exact `next` step agreement between `pilotStep` and `oneShotStep` on every owned PC. -/
theorem pilotLaunch_step_eq (G : Geom) {r bx : Nat} (hr : r < G.W) (hbx : bx < G.numCtas)
    (a : Agent) {pc : OneShotPC} (hown : OneShotOwned G r bx pc) :
    pilotStep a (embedPC G pc) = mapNext (embedPC G) (oneShotStep G a pc) := by
  cases pc with
  | done => rfl
  | ldReduce r0 bx0 j q acc =>
    rcases hown with ⟨hr0, hbx0, hj, hq⟩
    subst r0; subst bx0
    have hElem : (canonicalElems G r bx)[j]? =
        some ⟨(List.range G.W).map fun q' => mcastAddr q' (oneShotOffset G bx j),
              resultAddr r (oneShotOffset G bx j)⟩ := by
      simp [canonicalElems, hj]
    have hAddr : ((List.range G.W).map fun q' => mcastAddr q' (oneShotOffset G bx j))[q]? =
        some (mcastAddr q (oneShotOffset G bx j)) := by
      simp [hq]
    simp only [embedPC, pilotStep, oneShotStep, mapNext, hr, hbx, hj, hq, and_self, ↓reduceIte,
      hElem, hAddr, List.length_map, List.length_range]
    congr 1
    funext vs
    split <;> rfl
  | storeResult r0 bx0 j val =>
    rcases hown with ⟨hr0, hbx0, hj⟩
    subst r0; subst bx0
    have hElem : (canonicalElems G r bx)[j]? =
        some ⟨(List.range G.W).map fun q' => mcastAddr q' (oneShotOffset G bx j),
              resultAddr r (oneShotOffset G bx j)⟩ := by
      simp [canonicalElems, hj]
    have hLen : (canonicalElems G r bx).length = G.blockN := by simp [canonicalElems]
    simp only [embedPC, pilotStep, oneShotStep, mapNext, hr, hbx, hj, and_self, ↓reduceIte,
      hElem, hLen]
    congr 1
    funext vs
    split <;> rfl

/-- Exact field equality (environment, `symm`, `reach`, `gridRank`, `roster`, `cells`, segments). -/
theorem pilotLaunch_fields_eq (G : Geom) (w : CellWrites) :
    let pL := pilotLaunchOfGrid G (canonicalGrid G) w
    let oL := oneShotLaunch G w
    pL.symm = oL.symm ∧ pL.reach = oL.reach ∧ pL.gridRank = oL.gridRank ∧
    pL.abstractInitial = oL.abstractInitial ∧ pL.roster = oL.roster ∧ pL.cells = oL.cells ∧
    ∀ a pcP pcO, (pL.program a).segment pcP = (oL.program a).segment pcO :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, fun _ _ _ => rfl⟩

/-- Ownership invariant on an entire `Config OneShotPC`. -/
def OneShotConfigOwned (G : Geom) (c : Config OneShotPC) : Prop :=
  ∀ a cur, c.pc a = some cur →
    ∃ r bx, a = ctaAgent r bx ∧ r < G.W ∧ bx < G.numCtas ∧
      match cur with
      | .ready pc => OneShotOwned G r bx pc
      | .waiting h t k =>
        (∀ vs, OneShotOwned G r bx (k vs)) ∧
        (∃ pc, OneShotOwned G r bx pc ∧ oneShotStep G a pc = .emitGroup h t k)

/-- Lockstep bisimulation relation between `Config PilotPC` and `Config OneShotPC`. -/
structure ConfigEquiv (G : Geom) (cP : Config PilotPC) (cO : Config OneShotPC) : Prop where
  mem_eq : cP.mem = cO.mem
  history_eq : cP.history = cO.history
  pending_eq : cP.pending = cO.pending
  pc_eq : ∀ a, cP.pc a = (cO.pc a).map (mapCursor (embedPC G))
  owned : OneShotConfigOwned G cO

theorem ConfigEquiv.toMachine_eq {G : Geom} {cP : Config PilotPC} {cO : Config OneShotPC}
    (h : ConfigEquiv G cP cO) : cP.toMachine = cO.toMachine := by
  rcases cP with ⟨⟨mP, hP, pP⟩, pcP⟩
  rcases cO with ⟨⟨mO, hO, pO⟩, pcO⟩
  have hm : mP = mO := h.mem_eq
  have hh : hP = hO := h.history_eq
  have hp : pP = pO := h.pending_eq
  subst hm; subst hh; subst hp; rfl

theorem ConfigEquiv.running_eq {G : Geom} {cP : Config PilotPC} {cO : Config OneShotPC}
    (h : ConfigEquiv G cP cO) : cP.Running = cO.Running := by
  funext c t
  apply propext
  unfold Config.Running
  constructor <;> rintro ⟨a, g, hne, hw⟩
  · refine ⟨a, g, ?_, hw⟩
    intro hnone
    apply hne
    rw [h.pc_eq a, hnone]; rfl
  · refine ⟨a, g, ?_, hw⟩
    intro hnone
    apply hne
    rw [h.pc_eq a] at hnone
    cases h2 : cO.pc a with
    | none => rfl
    | some _ => simp [h2] at hnone

theorem ConfigEquiv.complete_iff {G : Geom} {cP : Config PilotPC} {cO : Config OneShotPC}
    (h : ConfigEquiv G cP cO) : Complete cP ↔ Complete cO := by
  unfold Complete
  rw [h.pending_eq]
  constructor
  · intro ⟨hpc, hp⟩
    refine ⟨fun a => ?_, hp⟩
    have h1 := hpc a
    rw [h.pc_eq a] at h1
    cases h2 : cO.pc a with
    | none => rfl
    | some _ => simp [h2] at h1
  · intro ⟨hpc, hp⟩
    refine ⟨fun a => by rw [h.pc_eq a, hpc a]; rfl, hp⟩

private theorem oneShotOwned_next {G : Geom} {r bx : Nat} {a : Agent} {pc : OneShotPC}
    (hr : r < G.W) (hbx : bx < G.numCtas) (hown : OneShotOwned G r bx pc)
    {h t k} (heq : oneShotStep G a pc = .emitGroup h t k) (vs : List (Option MemCell)) :
    OneShotOwned G r bx (k vs) := by
  cases pc with
  | done => simp [oneShotStep] at heq
  | ldReduce r' bx' j q acc =>
    rcases hown with ⟨hr', hbx', hj, hq⟩
    subst hr'; subst hbx'
    simp only [oneShotStep, hr, hbx, hj, hq, and_self, ↓reduceIte, Next.emitGroup.injEq] at heq
    rcases heq with ⟨-, -, rfl⟩
    by_cases hq1 : q + 1 < G.W
    · simp only [hq1, ↓reduceIte]; exact ⟨rfl, rfl, hj, hq1⟩
    · simp only [hq1, ↓reduceIte]; exact ⟨rfl, rfl, hj⟩
  | storeResult r' bx' j val =>
    rcases hown with ⟨hr', hbx', hj⟩
    subst hr'; subst hbx'
    simp only [oneShotStep, hr, hbx, hj, and_self, ↓reduceIte, Next.emitGroup.injEq] at heq
    rcases heq with ⟨-, -, rfl⟩
    by_cases hj1 : j + 1 < G.blockN
    · simp only [hj1, ↓reduceIte]; exact ⟨rfl, rfl, hj1, G.hW⟩
    · simp only [hj1, ↓reduceIte]; trivial

private theorem configEquiv_initial (G : Geom) (w : CellWrites) (init : DistState) :
    ConfigEquiv G ((pilotLaunchOfGrid G (canonicalGrid G) w).initial init)
      ((oneShotLaunch G w).initial init) where
  mem_eq := rfl
  history_eq := rfl
  pending_eq := rfl
  pc_eq a := by
    simp only [Launch.initial, pilotLaunch_start_eq G w a]
    cases (oneShotLaunch G w).start a <;> rfl
  owned a cur hpc := by
    simp only [Launch.initial, oneShotLaunch, oneShotStart] at hpc
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => simp at hpc
      | cons bx rest =>
        cases rest with
        | cons _ _ => simp at hpc
        | nil =>
          dsimp only at hpc
          by_cases h : r < G.W ∧ bx < G.numCtas
          · rw [if_pos h] at hpc
            simp only [Option.map_some, Option.some.injEq] at hpc
            subst hpc
            exact ⟨r, bx, rfl, h.1, h.2, rfl, rfl, G.hBlock, G.hW⟩
          · rw [if_neg h] at hpc; simp at hpc
    | _ => simp at hpc

private theorem fireGroup_transport {P Q : Type} {lP : Launch P} {lQ : Launch Q}
    (hsymm : lP.symm = lQ.symm) (hinit : lP.initialCount = lQ.initialCount)
    (hcells : lP.cells = lQ.cells)
    {prog : Agent} {m : Machine} {es : List Emission} {m' : Machine} {vs : List (Option MemCell)}
    (fg : FireGroup lP prog m es m' vs) : FireGroup lQ prog m es m' vs := by
  induction fg with
  | nil => exact .nil _
  | @cons s x mem pending v xs final vs' hacc hfree hord hfire _ ih =>
    have hfire' : Fire lQ s x mem pending v := by
      cases hfire with
      | load a p md => exact .load a p md
      | store a p md v => rw [hcells]; exact .store a p md v
      | update a p md f => rw [hcells]; exact .update a p md f
      | bump a b old read => rw [hcells]; exact .bump a b old (by rw [← hinit]; exact read)
      | wait a c cmp n md old read enabled => exact .wait a c cmp n md old (by rw [← hinit]; exact read) enabled
      | discardAdd a p n md old read => rw [hcells]; exact .discardAdd a p n md old (by rw [← hinit]; exact read)
      | fence a md => exact .fence a md
      | initiate a t sizes => exact .initiate a t sizes
    exact .cons (hsymm ▸ hacc) hfree hord hfire' ih

private theorem step_sim_bwd {G : Geom}
    (w : CellWrites) {cP : Config PilotPC} {cO uO : Config OneShotPC} {ch : Choice}
    (heq : ConfigEquiv G cP cO) (mv : step (oneShotLaunch G w) cO ch uO) :
    ∃ uP, step (pilotLaunchOfGrid G (canonicalGrid G) w) cP ch uP ∧
      ConfigEquiv G uP uO := by
  let pL := pilotLaunchOfGrid G (canonicalGrid G) w
  let oL := oneShotLaunch G w
  cases mv with
  | @deliver pre post o b old hold hbound hcnt hord hdisj hacc hfree =>
    have hM := heq.toMachine_eq
    have hold' : cP.pending = pre ++ o :: post := by rw [heq.pending_eq]; exact hold
    have hcnt' : b.op = .add → cP.count? pL.initialCount b.counter = some old := by
      rw [hM]; exact hcnt
    have hord' : ∀ prior ∈ pre ++ post, ¬ FencedBefore cP.toMachine prior o := by
      rw [hM]; exact hord
    refine ⟨_, step.deliver hold' hbound hcnt' hord' hdisj hacc hfree,
      { mem_eq := by simp [pilotLaunchOfGrid, oneShotLaunch, hM]
        history_eq := by simp [heq.history_eq]
        pending_eq := rfl
        pc_eq := heq.pc_eq
        owned := heq.owned }⟩
  | @segment a pc seg mem atPC segEq hownSeg hacc hrun =>
    obtain ⟨r, bx, rfl, hr, hbx, hown⟩ := heq.owned a (.ready pc) atPC
    have atPCP : cP.pc (ctaAgent r bx) = some (.ready (embedPC G pc)) := by
      rw [heq.pc_eq, atPC]; rfl
    have hstepEq : pilotStep (ctaAgent r bx) (embedPC G pc) =
        mapNext (embedPC G) (oneShotStep G (ctaAgent r bx) pc) :=
      pilotLaunch_step_eq G hr hbx (ctaAgent r bx) hown
    have haccP : ∀ p, p ∈ seg.reads cP.mem ∪ seg.writes cP.mem →
        AccessibleAt pL.symm (ctaAgent r bx) p ∧ ¬ InFlight cP.trace p := by
      rw [heq.mem_eq, show cP.trace = cO.trace from congrArg Machine.trace heq.toMachine_eq]
      exact hacc
    have hrunP : seg.run cP.mem = some mem := by rw [heq.mem_eq]; exact hrun
    refine ⟨_, step.segment atPCP segEq hownSeg haccP hrunP,
      { mem_eq := rfl
        history_eq := by simp [heq.history_eq, heq.mem_eq]
        pending_eq := heq.pending_eq
        pc_eq := fun b => by
          by_cases hba : b = ctaAgent r bx
          · subst hba
            simp only [Function.update_self, pilotLaunchOfGrid, oneShotLaunch,
              hstepEq, mapCursor_nextCursor]
          · simp only [Function.update_of_ne hba]; exact heq.pc_eq b
        owned := fun b cur hpc => by
          by_cases hba : b = ctaAgent r bx
          · subst hba
            simp only [Function.update_self, oneShotLaunch] at hpc
            cases hnx : oneShotStep G (ctaAgent r bx) pc with
            | finish => simp [hnx, Next.cursor] at hpc
            | emitGroup h t k =>
              simp only [hnx, Next.cursor, Option.some.injEq] at hpc
              subst hpc
              exact ⟨r, bx, rfl, hr, hbx,
                fun vs => oneShotOwned_next hr hbx hown hnx vs,
                ⟨pc, hown, hnx⟩⟩
          · simp only [Function.update_of_ne hba] at hpc
            exact heq.owned b cur hpc }⟩
  | @fire a h t k mFinal values atPC hwithin fg =>
    obtain ⟨r, bx, rfl, hr, hbx, hkown, _⟩ := heq.owned a (.waiting h t k) atPC
    have atPCP : cP.pc (ctaAgent r bx) = some (.waiting h t (fun vs => embedPC G (k vs))) := by
      rw [heq.pc_eq, atPC]; rfl
    have fg' : FireGroup pL (ctaAgent r bx) cP.toMachine (h :: t) mFinal values := by
      rw [heq.toMachine_eq]
      exact fireGroup_transport (lP := oL) (lQ := pL) rfl (by funext c; cases c <;> rfl) rfl fg
    refine ⟨_, step.fire atPCP hwithin fg',
      { mem_eq := rfl
        history_eq := rfl
        pending_eq := rfl
        pc_eq := fun b => by
          by_cases hba : b = ctaAgent r bx
          · subst hba; simp [mapCursor]
          · simp only [Function.update_of_ne hba]; exact heq.pc_eq b
        owned := fun b cur hpc => by
          by_cases hba : b = ctaAgent r bx
          · subst hba
            simp only [Function.update_self, Option.some.injEq] at hpc
            subst hpc
            exact ⟨r, bx, rfl, hr, hbx, hkown values⟩
          · simp only [Function.update_of_ne hba] at hpc
            exact heq.owned b cur hpc }⟩

private theorem step_sim_fwd {G : Geom}
    (w : CellWrites) {cP uP : Config PilotPC} {cO : Config OneShotPC} {ch : Choice}
    (heq : ConfigEquiv G cP cO) (mv : step (pilotLaunchOfGrid G (canonicalGrid G) w) cP ch uP) :
    ∃ uO, step (oneShotLaunch G w) cO ch uO ∧ ConfigEquiv G uP uO := by
  let pL := pilotLaunchOfGrid G (canonicalGrid G) w
  let oL := oneShotLaunch G w
  cases mv with
  | @deliver pre post o b old hold hbound hcnt hord hdisj hacc hfree =>
    have hM := heq.toMachine_eq
    have hold' : cO.pending = pre ++ o :: post := by rw [← heq.pending_eq]; exact hold
    have hcnt' : b.op = .add → cO.count? oL.initialCount b.counter = some old := by
      rw [← hM]; exact hcnt
    have hord' : ∀ prior ∈ pre ++ post, ¬ FencedBefore cO.toMachine prior o := by
      rw [← hM]; exact hord
    refine ⟨_, step.deliver hold' hbound hcnt' hord' hdisj hacc hfree,
      { mem_eq := by simp [pilotLaunchOfGrid, oneShotLaunch, hM]
        history_eq := by simp [heq.history_eq]
        pending_eq := rfl
        pc_eq := heq.pc_eq
        owned := heq.owned }⟩
  | @segment a pcP seg mem atPCP segEq hownSeg hacc hrun =>
    cases hO : cO.pc a with
    | none => rw [heq.pc_eq, hO] at atPCP; cases atPCP
    | some curO =>
      rw [heq.pc_eq, hO] at atPCP
      cases curO with
      | waiting _ _ _ => simp [mapCursor] at atPCP
      | ready pcO =>
        simp only [Option.map_some, mapCursor, Option.some.injEq, Dist.Cursor.ready.injEq] at atPCP
        subst atPCP
        obtain ⟨r, bx, rfl, hr, hbx, hown⟩ := heq.owned a (.ready pcO) hO
        have hstepEq : pilotStep (ctaAgent r bx) (embedPC G pcO) =
            mapNext (embedPC G) (oneShotStep G (ctaAgent r bx) pcO) :=
          pilotLaunch_step_eq G hr hbx (ctaAgent r bx) hown
        have haccO : ∀ p, p ∈ seg.reads cO.mem ∪ seg.writes cO.mem →
            AccessibleAt oL.symm (ctaAgent r bx) p ∧ ¬ InFlight cO.trace p := by
          rw [← heq.mem_eq, show cO.trace = cP.trace from congrArg Machine.trace heq.toMachine_eq.symm]
          exact hacc
        have hrunO : seg.run cO.mem = some mem := by rw [← heq.mem_eq]; exact hrun
        refine ⟨_, step.segment hO segEq hownSeg haccO hrunO,
          { mem_eq := rfl
            history_eq := by simp [heq.history_eq, heq.mem_eq]
            pending_eq := heq.pending_eq
            pc_eq := fun b => by
              by_cases hba : b = ctaAgent r bx
              · subst hba
                simp only [Function.update_self, pilotLaunchOfGrid, oneShotLaunch,
                  hstepEq, mapCursor_nextCursor]
              · simp only [Function.update_of_ne hba]; exact heq.pc_eq b
            owned := fun b cur hpc => by
              by_cases hba : b = ctaAgent r bx
              · subst hba
                simp only [Function.update_self, oneShotLaunch] at hpc
                cases hnx : oneShotStep G (ctaAgent r bx) pcO with
                | finish => simp [hnx, Next.cursor] at hpc
                | emitGroup h t k =>
                  simp only [hnx, Next.cursor, Option.some.injEq] at hpc
                  subst hpc
                  exact ⟨r, bx, rfl, hr, hbx,
                    fun vs => oneShotOwned_next hr hbx hown hnx vs,
                    ⟨pcO, hown, hnx⟩⟩
              · simp only [Function.update_of_ne hba] at hpc
                exact heq.owned b cur hpc }⟩
  | @fire a h t kP mFinal values atPCP hwithin fg =>
    cases hO : cO.pc a with
    | none => rw [heq.pc_eq, hO] at atPCP; cases atPCP
    | some curO =>
      rw [heq.pc_eq, hO] at atPCP
      cases curO with
      | ready _ => simp [mapCursor] at atPCP
      | waiting hO' tO' kO =>
        simp only [Option.map_some, mapCursor, Option.some.injEq, Dist.Cursor.waiting.injEq] at atPCP
        rcases atPCP with ⟨hh, ht, hk⟩
        subst hO'; subst tO'; subst kP
        obtain ⟨r, bx, rfl, hr, hbx, hkown, _⟩ := heq.owned a (.waiting h t kO) hO
        have fg' : FireGroup oL (ctaAgent r bx) cO.toMachine (h :: t) mFinal values := by
          rw [← heq.toMachine_eq]
          exact fireGroup_transport (lP := pL) (lQ := oL) rfl (by funext c; cases c <;> rfl) rfl fg
        refine ⟨_, step.fire hO hwithin fg',
          { mem_eq := rfl
            history_eq := rfl
            pending_eq := rfl
            pc_eq := fun b => by
              by_cases hba : b = ctaAgent r bx
              · subst hba; simp [mapCursor]
              · simp only [Function.update_of_ne hba]; exact heq.pc_eq b
            owned := fun b cur hpc => by
              by_cases hba : b = ctaAgent r bx
              · subst hba
                simp only [Function.update_self, Option.some.injEq] at hpc
                subst hpc
                exact ⟨r, bx, rfl, hr, hbx, hkown values⟩
              · simp only [Function.update_of_ne hba] at hpc
                exact heq.owned b cur hpc }⟩

private theorem run_sim_fwd {G : Geom}
    (w : CellWrites) {cP fP : Config PilotPC} {cO : Config OneShotPC} {sched : Schedule}
    (heq : ConfigEquiv G cP cO)
    (run : Run (pilotLaunchOfGrid G (canonicalGrid G) w) cP sched fP) :
    ∃ fO, Run (oneShotLaunch G w) cO sched fO ∧ ConfigEquiv G fP fO := by
  induction run generalizing cO with
  | nil => exact ⟨cO, .nil _, heq⟩
  | cons mv _ ih =>
    obtain ⟨uO, mvO, heq1⟩ := step_sim_fwd w heq mv
    obtain ⟨fO, restO, heqF⟩ := ih heq1
    exact ⟨fO, .cons mvO restO, heqF⟩

private theorem run_sim_bwd {G : Geom}
    (w : CellWrites) {cP : Config PilotPC} {cO fO : Config OneShotPC} {sched : Schedule}
    (heq : ConfigEquiv G cP cO)
    (run : Run (oneShotLaunch G w) cO sched fO) :
    ∃ fP, Run (pilotLaunchOfGrid G (canonicalGrid G) w) cP sched fP ∧ ConfigEquiv G fP fO := by
  induction run generalizing cP with
  | nil => exact ⟨cP, .nil _, heq⟩
  | cons mv _ ih =>
    obtain ⟨uP, mvP, heq1⟩ := step_sim_bwd w heq mv
    obtain ⟨fP, restP, heqF⟩ := ih heq1
    exact ⟨fP, .cons mvP restP, heqF⟩

private theorem blockedGroup_iff {G : Geom} (w : CellWrites)
    (a : Agent) (s : Machine) (es : List Emission) :
    BlockedGroup (pilotLaunchOfGrid G (canonicalGrid G) w) a s es ↔
      BlockedGroup (oneShotLaunch G w) a s es := by
  let pL := pilotLaunchOfGrid G (canonicalGrid G) w
  let oL := oneShotLaunch G w
  have hinit : pL.initialCount = oL.initialCount := by funext c; cases c <;> rfl
  constructor <;> rintro ⟨pre, x, post, mid, vs, rfl, fg, hacc, hfree, hwhy⟩
  · exact ⟨pre, x, post, mid, vs, rfl,
      fireGroup_transport (lP := pL) (lQ := oL) rfl hinit rfl fg, hacc, hfree,
      by rcases hwhy with hf | ⟨c, cmp, n, m, act, hd, he, hcnt, hdis⟩
         · exact Or.inl hf
         · exact Or.inr ⟨c, cmp, n, m, act, hd, he, hinit ▸ hcnt, hdis⟩⟩
  · exact ⟨pre, x, post, mid, vs, rfl,
      fireGroup_transport (lP := oL) (lQ := pL) rfl hinit.symm rfl fg, hacc, hfree,
      by rcases hwhy with hf | ⟨c, cmp, n, m, act, hd, he, hcnt, hdis⟩
         · exact Or.inl hf
         · exact Or.inr ⟨c, cmp, n, m, act, hd, he, hinit.symm ▸ hcnt, hdis⟩⟩

private theorem pendingFault_iff {G : Geom} (w : CellWrites)
    {cP : Config PilotPC} {cO : Config OneShotPC} (heq : ConfigEquiv G cP cO) (o : Outstanding) :
    PendingFault (pilotLaunchOfGrid G (canonicalGrid G) w) cP o ↔
      PendingFault (oneShotLaunch G w) cO o := by
  have hinit : (pilotLaunchOfGrid G (canonicalGrid G) w).initialCount =
      (oneShotLaunch G w).initialCount := by funext c; cases c <;> rfl
  unfold PendingFault
  rw [heq.running_eq, heq.toMachine_eq, hinit]
  rfl

private theorem configEquiv_fault_iff {G : Geom}
    (w : CellWrites) {cP : Config PilotPC} {cO : Config OneShotPC}
    (heq : ConfigEquiv G cP cO) :
    Fault (pilotLaunchOfGrid G (canonicalGrid G) w) cP ↔ Fault (oneShotLaunch G w) cO := by
  constructor
  · rintro (⟨a, curP, hpcP, hno, hnw⟩ | ⟨o, ho, hpf⟩)
    · cases hO : cO.pc a with
      | none => rw [heq.pc_eq a, hO] at hpcP; cases hpcP
      | some curO =>
        rw [heq.pc_eq a, hO] at hpcP
        simp only [Option.map_some, Option.some.injEq] at hpcP
        subst hpcP
        refine Or.inl ⟨a, curO, hO, ?_, ?_⟩
        · rintro ⟨uO, mvO⟩
          obtain ⟨uP, mvP, -⟩ := step_sim_bwd w heq mvO
          exact hno ⟨uP, mvP⟩
        · cases curO with
          | ready _ => trivial
          | waiting h t k =>
            intro ⟨hwin, hbg⟩
            apply hnw
            refine ⟨hwin, ?_⟩
            rw [heq.toMachine_eq]
            exact (blockedGroup_iff w a cO.toMachine (h :: t)).2 hbg
    · exact Or.inr ⟨o, heq.pending_eq ▸ ho, (pendingFault_iff w heq o).1 hpf⟩
  · rintro (⟨a, curO, hpcO, hno, hnw⟩ | ⟨o, ho, hpf⟩)
    · refine Or.inl ⟨a, mapCursor (embedPC G) curO, by rw [heq.pc_eq a, hpcO]; rfl, ?_, ?_⟩
      · rintro ⟨uP, mvP⟩
        obtain ⟨uO, mvO, -⟩ := step_sim_fwd w heq mvP
        exact hno ⟨uO, mvO⟩
      · cases curO with
        | ready _ => trivial
        | waiting h t k =>
          intro ⟨hwin, hbg⟩
          apply hnw
          refine ⟨hwin, ?_⟩
          rw [← heq.toMachine_eq]
          exact (blockedGroup_iff w a cP.toMachine (h :: t)).1 hbg
    · exact Or.inr ⟨o, heq.pending_eq.symm ▸ ho, (pendingFault_iff w heq o).2 hpf⟩

private theorem dataRace_eq_iff {G : Geom} (w : CellWrites) (h : History) :
    DataRace (pilotLaunchOfGrid G (canonicalGrid G) w) h ↔
      DataRace (oneShotLaunch G w) h :=
  Iff.rfl

/-- **Lockstep bisimulation between `buildOneShotPilotLaunch oneShotProgram` and `oneShotLaunch`:**
for every symbolic `OneShotPilotValid G threads`, `w : CellWrites`, `init : DistState`, and
`sched : Schedule`, `buildOneShotPilotLaunch oneShotProgram G threads w` succeeds with
`pL := pilotLaunchOfGrid G (canonicalGrid G) w`, and runs of `pL` and `oneShotLaunch G w` are in
exact 1-to-1 lockstep correspondence with identical `mem`, `history`, `pending`, `Complete`, and
`Fault`. -/
theorem pilotLaunch_bisim_oneShotLaunch {G : Geom} {threads : Nat}
    (hV : OneShotPilotValid G threads) (w : CellWrites) (init : DistState) (sched : Schedule) :
    let pL := pilotLaunchOfGrid G (canonicalGrid G) w
    let oL := oneShotLaunch G w
    buildOneShotPilotLaunch oneShotProgram G threads w = .ok pL ∧
    (∀ fP, Run pL (pL.initial init) sched fP →
      ∃ fO, Run oL (oL.initial init) sched fO ∧ ConfigEquiv G fP fO ∧
        (Complete fP ↔ Complete fO) ∧ (Fault pL fP ↔ Fault oL fO)) ∧
    (∀ fO, Run oL (oL.initial init) sched fO →
      ∃ fP, Run pL (pL.initial init) sched fP ∧ ConfigEquiv G fP fO ∧
        (Complete fP ↔ Complete fO) ∧ (Fault pL fP ↔ Fault oL fO)) := by
  intro pL oL
  have h0 := configEquiv_initial G w init
  refine ⟨buildOneShotPilotLaunch_oneShotProgram hV w, fun fP runP => ?_, fun fO runO => ?_⟩
  · obtain ⟨fO, runO, heq⟩ := run_sim_fwd w h0 runP
    exact ⟨fO, runO, heq, heq.complete_iff, configEquiv_fault_iff w heq⟩
  · obtain ⟨fP, runP, heq⟩ := run_sim_bwd w h0 runO
    exact ⟨fP, runP, heq, heq.complete_iff, configEquiv_fault_iff w heq⟩

/-- Postcondition for `pilotLaunchOfGrid` matching `OneShotPost` on final memory. -/
def PilotPost (G : Geom) (init : DistState) (final : Config PilotPC) : Prop :=
  (∀ r : Fin G.W, ∀ e : Fin G.nElems,
    final.mem.cell (resultAddr r.val e.val) =
      MemCell.real (∑ q : Fin G.W, mcastTensor G.W G.nElems init q e) ∧
    resultTensor G.W G.nElems final.mem r e =
      allReduce (fun _ _ => multimemOrder G.W) (mcastTensor G.W G.nElems init) r e ∧
    resultTensor G.W G.nElems final.mem r e =
      allReduce (fun r _ => ringOrder G.W r) (mcastTensor G.W G.nElems init) r e ∧
    resultTensor G.W G.nElems final.mem r e / G.W =
      ddpMean (mcastTensor G.W G.nElems init) r e) ∧
  (∀ addr, (∀ r : Fin G.W, ∀ e : Fin G.nElems, addr ≠ resultAddr r.val e.val) →
    final.mem.cell addr = init.cell addr)

/-- `SoundLaunch` holds for every launch `pL` accepted by `buildOneShotPilotLaunch p G threads w`. -/
theorem pilotLaunch_sound {p : Program} {G : Geom} {threads : Nat} {w : CellWrites}
    {pL : Launch PilotPC} (hOk : buildOneShotPilotLaunch p G threads w = .ok pL) :
    SoundLaunch pL := by
  unfold buildOneShotPilotLaunch at hOk
  cases hgrid : lowerOneShotGrid p G threads with
  | error e => rw [hgrid] at hOk; cases hOk
  | ok grid =>
    rw [hgrid] at hOk
    simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hOk
    subst hOk
    refine plainCtaLaunch_sound pilotStep (pilotStartOfGrid G grid) isSymm w ?_ ?_ ?_
    · intro a pc h
      cases a with
      | cta c => exact ⟨c, rfl⟩
      | _ => simp [pilotStartOfGrid] at h
    · intro a c hs hc
      cases a with
      | cta k =>
        simp only [Agent.cta?, Option.some.injEq] at hc
        subst hc
        cases k with
        | mk r pid =>
          cases pid with
          | nil => simp [pilotStartOfGrid] at hs
          | cons bx rest =>
            cases rest with
            | nil => rfl
            | cons _ _ => simp [pilotStartOfGrid] at hs
      | rank _ => simp [Agent.cta?] at hc
      | group _ _ => simp [pilotStartOfGrid] at hs
      | thread _ _ _ => simp [pilotStartOfGrid] at hs
    · intro a pc h t k heq
      cases pc with
      | done => simp [pilotStep] at heq
      | ldReduce elems j q acc =>
        simp only [pilotStep] at heq
        cases h1 : elems[j]? with
        | none => simp [h1] at heq
        | some elem =>
          rw [h1] at heq
          dsimp only at heq
          cases h2 : elem.loadAddrs[q]? with
          | none => simp [h2] at heq
          | some addr =>
            rw [h2] at heq
            cases heq
            refine ⟨rfl, rfl, ?_, ?_, ?_⟩
            · intro b hb; simp [Event.bump?] at hb
            · intro c cmp n m hw; cases hw
            · intro tr hi; cases hi
      | storeResult elems j val =>
        simp only [pilotStep] at heq
        cases h1 : elems[j]? with
        | none => simp [h1] at heq
        | some elem =>
          rw [h1] at heq
          cases heq
          refine ⟨rfl, rfl, ?_, ?_, ?_⟩
          · intro b hb; simp [Event.bump?] at hb
          · intro c cmp n m hw; cases hw
          · intro tr hi; cases hi

/-- **Full S4 + S7 correctness of `buildOneShotPilotLaunch oneShotProgram`**, transferred directly
from `oneShot_correct` via `pilotLaunch_bisim_oneShotLaunch` for every symbolic geometry
satisfying `OneShotPilotValid G threads`, arbitrary `w : CellWrites`, and arbitrary `init`. -/
theorem pilotLaunch_correct {G : Geom} {threads : Nat} (hV : OneShotPilotValid G threads)
    (w : CellWrites) (init : DistState) :
    let pL := pilotLaunchOfGrid G (canonicalGrid G) w
    buildOneShotPilotLaunch oneShotProgram G threads w = .ok pL ∧
    SoundLaunch pL ∧
    (∀ sched f, Run pL (pL.initial init) sched f → ¬ Fault pL f) ∧
    CanCompleteFromEveryPrefix pL init ∧
    DRF pL init ∧
    Safe pL init ∧
    Completes pL init ∧
    ImplementsAll pL init (PilotPost G init) := by
  intro pL
  have hbuild := buildOneShotPilotLaunch_oneShotProgram hV w
  have hsound := pilotLaunch_sound hbuild
  obtain ⟨_, hnoF, hcanC, hdrf, _, hcomp, himp⟩ := oneShot_correct G hV.1 w init
  have hnoFP : ∀ sched f, Run pL (pL.initial init) sched f → ¬ Fault pL f := by
    intro sched fP runP hfP
    obtain ⟨fO, runO, -, -, hfault⟩ := (pilotLaunch_bisim_oneShotLaunch hV w init sched).2.1 fP runP
    exact hnoF sched fO runO (hfault.1 hfP)
  have hdrfP : DRF pL init := by
    intro sched fP runP hrace
    obtain ⟨fO, runO, heq, -, -⟩ := (pilotLaunch_bisim_oneShotLaunch hV w init sched).2.1 fP runP
    rw [heq.history_eq] at hrace
    exact hdrf sched fO runO ((dataRace_eq_iff w fO.history).1 hrace)
  have hsafeP : Safe pL init := ⟨hsound, hdrfP, hnoFP⟩
  have hcanCP : CanCompleteFromEveryPrefix pL init := by
    intro sched fP runP
    obtain ⟨fO, runO, heq, -, -⟩ := (pilotLaunch_bisim_oneShotLaunch hV w init sched).2.1 fP runP
    obtain ⟨ext, finalO, runExtO, hdoneO⟩ := hcanC sched fO runO
    obtain ⟨finalP, runExtP, heqF⟩ := run_sim_bwd w heq runExtO
    exact ⟨ext, finalP, runExtP, heqF.complete_iff.2 hdoneO⟩
  have hcompP : Completes pL init := by
    obtain ⟨sched, finalO, runO, hdoneO, -⟩ := hcomp
    obtain ⟨finalP, runP, heqF, hcompIff, -⟩ :=
      (pilotLaunch_bisim_oneShotLaunch hV w init sched).2.2 finalO runO
    exact ⟨sched, finalP, runP, hcompIff.2 hdoneO, hdrfP sched finalP runP⟩
  have himpP : ImplementsAll pL init (PilotPost G init) := by
    refine ⟨hsafeP, fun sched finalP runP hdoneP => ?_⟩
    obtain ⟨finalO, runO, heqF, hcompIff, -⟩ :=
      (pilotLaunch_bisim_oneShotLaunch hV w init sched).2.1 finalP runP
    have hpostO := himp.2 sched finalO runO (hcompIff.1 hdoneP)
    unfold PilotPost
    rw [heqF.mem_eq]
    exact hpostO
  exact ⟨hbuild, hsound, hnoFP, hcanCP, hdrfP, hsafeP, hcompP, himpP⟩

/-! ## 5. Concrete Zero-Binder Positive Witness & 6 Machine-Checked Negative Controls -/

/-- Closed zero-binder positive witness for the `one_shot` Cursor pilot:
`W = 2, numCtas = 2, blockN = 2, nElems = 4, threads = 32`, inputs `(1, 3)` → sum `4`, DDP mean `2`,
`mcast_buf` preserved, plus `buildOneShotPilotLaunch` success, `Cursor.next` cut witness, step-2.5
`Cursor.resolveCut` refusal, lockstep bisimulation, `Completes`, and `ImplementsAll`. -/
theorem oneShot_cursorPilot_concrete_witness :
    let G := oneShotWitnessGeom
    let init := twoRankInit 2
    let pL := pilotLaunchOfGrid G (canonicalGrid G) plainCellWrites
    OneShotPilotValid G 32 ∧
    buildOneShotPilotLaunch oneShotProgram G 32 plainCellWrites = .ok pL ∧
    lowerOneShotCta oneShotProgram G 32 0 0 = .ok (canonicalElems G 0 0) ∧
    lowerOneShotCta oneShotProgram G 32 1 1 = .ok (canonicalElems G 1 1) ∧
    ((Scale.Cursor.program (pilotCtaContext (canonicalScaleArgs G 32 0 0)) (fun _ => none)).segment
      (.ok (oneShotCursor0 G 0 0 init))).run init = none ∧
    Completes pL init ∧
    ImplementsAll pL init (PilotPost G init) ∧
    (∀ sched final, Run pL (pL.initial init) sched final → Complete final →
      ∀ (r : Fin G.W) (e : Fin G.nElems),
        final.mem.cell (resultAddr r.val e.val) = MemCell.real 4 ∧
        resultTensor G.W G.nElems final.mem r e / 2 = 2 ∧
        final.mem.cell (mcastAddr r.val e.val) = init.cell (mcastAddr r.val e.val)) := by
  intro G init pL
  have hV : OneShotPilotValid G 32 := ⟨⟨by decide, by decide⟩, by decide, by decide, by decide, by decide⟩
  have h00 := lowerOneShotCta_oneShotProgram hV (r := 0) (bx := 0) (by decide) (by decide)
  have h11 := lowerOneShotCta_oneShotProgram hV (r := 1) (bx := 1) (by decide) (by decide)
  have href := (oneShot_cursorProgram_refused G 32 0 0 init init (fun _ => none)).2.2
  obtain ⟨hbuild, _, _, _, _, _, hcomp, himp⟩ := pilotLaunch_correct hV plainCellWrites init
  refine ⟨hV, hbuild, h00, h11, href, hcomp, himp, fun sched final run done r e => ?_⟩
  have ⟨hres, hframe⟩ := himp.2 sched final run done
  have h4 : (∑ q : Fin G.W, mcastTensor G.W G.nElems init q e) = 4 := by
    change (∑ q : Fin 2, mcastTensor 2 4 init q e) = 4
    rw [Fin.sum_univ_two]
    simp [mcastTensor, init, twoRankInit, mcastAddr, mcastReg, cellReal]
    norm_num
  have hcell : final.mem.cell (resultAddr r.val e.val) = MemCell.real 4 :=
    (hres r e).1.trans (congrArg MemCell.real h4)
  have hmean : resultTensor G.W G.nElems final.mem r e / 2 = 2 := by
    simp [resultTensor, hcell]; norm_num
  have hmcast : final.mem.cell (mcastAddr r.val e.val) = init.cell (mcastAddr r.val e.val) :=
    hframe (mcastAddr r.val e.val) (fun r' e' => mcastAddr_ne_resultAddr r.val e.val r'.val e'.val)
  exact ⟨hcell, hmean, hmcast⟩

/-- Mutant 1: `reduce_op=T.MultimemReduceOp.MIN` instead of `ADD`. -/
def oneShotMutantMin : Program := tilescale {
  def multimem_allreduce_one_shot_kernel(N, block_N, threads, dtype=T.bfloat16): {
    @T.prim_func def main(
      mcast_buf: T.Tensor((N,), dtype),
      result: T.Tensor((N,), dtype)
    ): {
      with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx: {
        acc = T.alloc_fragment((block_N,), dtype);
        T.multimem_ld_reduce(
          mcast_buf[bx * block_N : (bx + 1) * block_N],
          acc,
          reduce_op=T.MultimemReduceOp.MIN
        );
        T.copy(acc, result[bx * block_N : (bx + 1) * block_N])
      }
    };
    return main
  }
}

/-- Mutant 2: non-symmetric `result` passed to `T.multimem_ld_reduce` instead of `mcast_buf`. -/
def oneShotMutantNonSymm : Program := tilescale {
  def multimem_allreduce_one_shot_kernel(N, block_N, threads, dtype=T.bfloat16): {
    @T.prim_func def main(
      mcast_buf: T.Tensor((N,), dtype),
      result: T.Tensor((N,), dtype)
    ): {
      with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx: {
        acc = T.alloc_fragment((block_N,), dtype);
        T.multimem_ld_reduce(
          result[bx * block_N : (bx + 1) * block_N],
          acc,
          reduce_op=T.MultimemReduceOp.ADD
        );
        T.copy(acc, result[bx * block_N : (bx + 1) * block_N])
      }
    };
    return main
  }
}

/-- Mutant 3: shifted out-of-bounds slice `(bx + 1) * block_N : (bx + 2) * block_N`. -/
def oneShotMutantOobSlice : Program := tilescale {
  def multimem_allreduce_one_shot_kernel(N, block_N, threads, dtype=T.bfloat16): {
    @T.prim_func def main(
      mcast_buf: T.Tensor((N,), dtype),
      result: T.Tensor((N,), dtype)
    ): {
      with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx: {
        acc = T.alloc_fragment((block_N,), dtype);
        T.multimem_ld_reduce(
          mcast_buf[(bx + 1) * block_N : (bx + 2) * block_N],
          acc,
          reduce_op=T.MultimemReduceOp.ADD
        );
        T.copy(acc, result[bx * block_N : (bx + 1) * block_N])
      }
    };
    return main
  }
}

/-- Mutant 4: `T.multimem_ld_reduce` nested inside local control flow (`if bx == 0:`),
triggering the `#2596` / `DL-89` `Cursor.localPrefix` refusal. -/
def oneShotMutantNested : Program := tilescale {
  def multimem_allreduce_one_shot_kernel(N, block_N, threads, dtype=T.bfloat16): {
    @T.prim_func def main(
      mcast_buf: T.Tensor((N,), dtype),
      result: T.Tensor((N,), dtype)
    ): {
      with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx: {
        acc = T.alloc_fragment((block_N,), dtype);
        if bx == 0: {
          T.multimem_ld_reduce(
            mcast_buf[bx * block_N : (bx + 1) * block_N],
            acc,
            reduce_op=T.MultimemReduceOp.ADD
          )
        };
        T.copy(acc, result[bx * block_N : (bx + 1) * block_N])
      }
    };
    return main
  }
}

/-- Mutant 5: local `T.copy` before `T.multimem_ld_reduce` that overwrites the rank's own
`mcast_buf` slice inside the local prefix (must be refused rather than dropped by `idleSegment`). -/
def oneShotMutantPrefixWrite : Program := tilescale {
  def multimem_allreduce_one_shot_kernel(N, block_N, threads, dtype=T.bfloat16): {
    @T.prim_func def main(
      mcast_buf: T.Tensor((N,), dtype),
      result: T.Tensor((N,), dtype)
    ): {
      with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx: {
        acc = T.alloc_fragment((block_N,), dtype);
        T.copy(
          result[bx * block_N : (bx + 1) * block_N],
          mcast_buf[bx * block_N : (bx + 1) * block_N]
        );
        T.multimem_ld_reduce(
          mcast_buf[bx * block_N : (bx + 1) * block_N],
          acc,
          reduce_op=T.MultimemReduceOp.ADD
        );
        T.copy(acc, result[bx * block_N : (bx + 1) * block_N])
      }
    };
    return main
  }
}

/-- Negative control 1: mutating `reduce_op=ADD` to `MIN` causes `lowerOneShotCta` to refuse
via `Scale.Mem.lowerMultimem (.ldReduce .min) = none`. -/
theorem neg_mutated_reduceOp_refused :
    (lowerOneShotCta oneShotMutantMin oneShotWitnessGeom 32 0 0).toOption = none := by
  have hTail : lowerOneShotCta oneShotMutantMin oneShotWitnessGeom 32 0 0 =
      lowerOneShotTail (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
        (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2))
        (.index `mcast_buf [oneShotSliceIdx 2]) (.ident `acc)
        (.index `result [oneShotSliceIdx 2]) .min := rfl
  have hV : OneShotPilotValid oneShotWitnessGeom 32 :=
    ⟨⟨by decide, by decide⟩, by decide, by decide, by decide, by decide⟩
  have hSub : evalScaleSubscripts (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
      (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2)) [oneShotSliceIdx 2] =
      .ok [.range (some (Int.ofNat 0)) (some (Int.ofNat 2))] :=
    eval_slice_bounds (G := oneShotWitnessGeom) (threads := 32) (r := 0) (bx := 0)
      hV (by decide) (pilotInitState 2)
  have hSrc : evalRegionOperand (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
      (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2))
      (.index `mcast_buf [oneShotSliceIdx 2]) =
      .ok ⟨mcastAddr 0 0, Expr.denseAxes [2], .bf16, Bool.false⟩ := by
    unfold evalRegionOperand
    change (do
      let reg ← Except.ok (⟨mcastAddr 0 0, Expr.denseAxes [4], .bf16, Bool.false⟩ : Expr.Region)
      reg.select (← evalScaleSubscripts (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
        (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2)) [oneShotSliceIdx 2])) = _
    rw [hSub]; rfl
  have hDst : evalRegionOperand (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
      (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2))
      (.index `result [oneShotSliceIdx 2]) =
      .ok ⟨resultAddr 0 0, Expr.denseAxes [2], .bf16, Bool.false⟩ := by
    unfold evalRegionOperand
    change (do
      let reg ← Except.ok (⟨resultAddr 0 0, Expr.denseAxes [4], .bf16, Bool.false⟩ : Expr.Region)
      reg.select (← evalScaleSubscripts (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
        (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2)) [oneShotSliceIdx 2])) = _
    rw [hSub]; rfl
  rw [hTail]
  unfold lowerOneShotTail
  simp only [hSrc, hDst, bind, Except.bind, pure, Except.pure]
  rfl

/-- Negative control 2: passing non-symmetric `result` to `T.multimem_ld_reduce` causes
`lowerOneShotCta` to refuse via `ScaleArgs.multimemArgs` (`isSymm resultReg = false`). -/
theorem neg_nonSymm_mcast_refused :
    (lowerOneShotCta oneShotMutantNonSymm oneShotWitnessGeom 32 0 0).toOption = none := by
  have hTail : lowerOneShotCta oneShotMutantNonSymm oneShotWitnessGeom 32 0 0 =
      lowerOneShotTail (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
        (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2))
        (.index `result [oneShotSliceIdx 2]) (.ident `acc)
        (.index `result [oneShotSliceIdx 2]) .add := rfl
  have hV : OneShotPilotValid oneShotWitnessGeom 32 :=
    ⟨⟨by decide, by decide⟩, by decide, by decide, by decide, by decide⟩
  have hSub : evalScaleSubscripts (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
      (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2)) [oneShotSliceIdx 2] =
      .ok [.range (some (Int.ofNat 0)) (some (Int.ofNat 2))] :=
    eval_slice_bounds (G := oneShotWitnessGeom) (threads := 32) (r := 0) (bx := 0)
      hV (by decide) (pilotInitState 2)
  have hDst : evalRegionOperand (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
      (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2))
      (.index `result [oneShotSliceIdx 2]) =
      .ok ⟨resultAddr 0 0, Expr.denseAxes [2], .bf16, Bool.false⟩ := by
    unfold evalRegionOperand
    change (do
      let reg ← Except.ok (⟨resultAddr 0 0, Expr.denseAxes [4], .bf16, Bool.false⟩ : Expr.Region)
      reg.select (← evalScaleSubscripts (canonicalScaleArgs oneShotWitnessGeom 32 0 0)
        (canonicalFrame1 oneShotWitnessGeom 0 0 (pilotInitState 2)) [oneShotSliceIdx 2])) = _
    rw [hSub]; rfl
  rw [hTail]
  unfold lowerOneShotTail
  simp only [hDst, bind, Except.bind, pure, Except.pure]
  rfl

/-- Negative control 3: mutating the slice to `(bx + 1) * block_N : (bx + 2) * block_N` causes
`evalRegionOperand` / `lowerOneShotCta` to refuse on CTA `bx = 1` (out of bounds `[4:6]` in `N = 4`). -/
theorem neg_oob_slice_refused :
    (lowerOneShotCta oneShotMutantOobSlice oneShotWitnessGeom 32 0 1).toOption = none := by
  let args := canonicalScaleArgs oneShotWitnessGeom 32 0 1
  let f1 := canonicalFrame1 oneShotWitnessGeom 0 1 (pilotInitState 2)
  have hTail : lowerOneShotCta oneShotMutantOobSlice oneShotWitnessGeom 32 0 1 =
      lowerOneShotTail args f1
        (.index `mcast_buf [.slice
          (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer 2)))
          (some (.binary .mul (.binary .add (.ident `bx) (.integer 2)) (.integer 2)))])
        (.ident `acc) (.index `result [oneShotSliceIdx 2]) .add := rfl
  have hbx : Expr.eval f1 (.ident `bx) = .ok (.integer 1) := by rw [Expr.eval.eq_def]; rfl
  have h1 : Expr.eval f1 (.integer 1) = .ok (.integer 1) := eval_int_nat f1 (by decide)
  have h2 : Expr.eval f1 (.integer 2) = .ok (.integer 2) := eval_int_nat f1 (by decide)
  have hLo : evalScaleInt args f1 (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer 2)) =
      .ok 4 := by
    unfold evalScaleInt
    rw [evalScaleExpr_eq_eval_of_pure args f1 _ (by simp [hasScaleQuery]),
      eval_binary_mul_nat f1 (eval_binary_add_nat f1 hbx h1 (by decide)) h2 (by decide)]
    rfl
  have hHi : evalScaleInt args f1 (.binary .mul (.binary .add (.ident `bx) (.integer 2)) (.integer 2)) =
      .ok 6 := by
    unfold evalScaleInt
    rw [evalScaleExpr_eq_eval_of_pure args f1 _ (by simp [hasScaleQuery]),
      eval_binary_mul_nat f1 (eval_binary_add_nat f1 hbx h2 (by decide)) h2 (by decide)]
    rfl
  have hSrcErr : evalRegionOperand args f1
      (.index `mcast_buf [.slice
        (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer 2)))
        (some (.binary .mul (.binary .add (.ident `bx) (.integer 2)) (.integer 2)))]) =
      .error "slice outside region" := by
    unfold evalRegionOperand
    simp only [evalScaleSubscripts, hLo, hHi, bind, Except.bind, pure, Except.pure,
      Functor.map, Except.map]
    rfl
  rw [hTail]
  unfold lowerOneShotTail
  rw [hSrcErr]
  rfl

/-- Negative control 4: whole-launch fail-closed refusal on `oneShotMutantOobSlice` —
even though CTA `bx = 0` lowers cleanly, CTA `bx = 1` fails (`neg_oob_slice_refused`), so
`buildOneShotPilotLaunch` refuses the entire launch (`.toOption = none`). -/
theorem neg_oob_launch_refused :
    (buildOneShotPilotLaunch oneShotMutantOobSlice oneShotWitnessGeom 32 plainCellWrites).toOption =
      none :=
  buildOneShotPilotLaunch_refuses_if_cta_refused plainCellWrites (r := 0) (bx := 1)
    (by decide) (by decide) neg_oob_slice_refused

/-- Negative control 5 (`#2596` / `DL-89` boundary): nesting `T.multimem_ld_reduce` inside a local
`if` branch causes `Cursor.localPrefix` and `lowerOneShotCta` to refuse with the exact error
`"nested communication site inside local control flow"`. -/
theorem neg_nested_comm_site_refused :
    lowerOneShotCta oneShotMutantNested oneShotWitnessGeom 32 0 0 =
      .error "nested communication site inside local control flow" := by
  rfl

/-- Negative control 6 (memory-writing prefix): adding a local `T.copy(result[...], mcast_buf[...])`
before `T.multimem_ld_reduce` causes both `lowerOneShotCta` and whole-launch
`buildOneShotPilotLaunch` to refuse with the exact error
`"non-allocation statement in local prefix before communication site"`. -/
theorem neg_prefix_write_refused :
    lowerOneShotCta oneShotMutantPrefixWrite oneShotWitnessGeom 32 0 0 =
      .error "non-allocation statement in local prefix before communication site" ∧
    (buildOneShotPilotLaunch oneShotMutantPrefixWrite oneShotWitnessGeom 32 plainCellWrites).toOption =
      none := by
  have hcta : lowerOneShotCta oneShotMutantPrefixWrite oneShotWitnessGeom 32 0 0 =
      .error "non-allocation statement in local prefix before communication site" := rfl
  refine ⟨hcta, buildOneShotPilotLaunch_refuses_if_cta_refused plainCellWrites (r := 0) (bx := 0)
    (by decide) (by decide) (by rw [hcta]; rfl)⟩

/-! ## 6. Complete Axiom & Trust-Assumption Audit for Every Public Theorem -/

#axiomsClean bindStorage_valid
#axiomsClean boundOneShot_oneShotProgram
#axiomsClean pilotScaleArgs_oneShotProgram
#axiomsClean pilotCtaContext_allocsScoped
#axiomsClean canonicalScaleArgs_toExecFrame
#axiomsClean canonicalFrame0_scoped
#axiomsClean oneShotCursor0_split
#axiomsClean oneShotCursor0_after
#axiomsClean oneShotCursor0_segment_eq_idle
#axiomsClean oneShotCursor0_next
#axiomsClean oneShotCursor0_meta_frame
#axiomsClean oneShotCursor0_meta_workRuns
#axiomsClean oneShotCursor0_meta_validWork
#axiomsClean oneShotCursor0_prefix_meta_readFree
#axiomsClean oneShot_cursorProgram_refused
#axiomsClean oneShot_copyAdmits_from_ast
#axiomsClean lowerOneShotCta_oneShotProgram
#axiomsClean lowerOneShotGrid_oneShotProgram
#axiomsClean buildOneShotPilotLaunch_oneShotProgram
#axiomsClean buildOneShotPilotLaunch_refuses_if_cta_refused
#axiomsClean pilotLaunch_start_eq
#axiomsClean pilotLaunch_step_eq
#axiomsClean pilotLaunch_fields_eq
#axiomsClean ConfigEquiv.toMachine_eq
#axiomsClean ConfigEquiv.running_eq
#axiomsClean ConfigEquiv.complete_iff
#axiomsClean pilotLaunch_bisim_oneShotLaunch
#axiomsClean pilotLaunch_sound
#axiomsClean pilotLaunch_correct
#axiomsClean oneShot_cursorPilot_concrete_witness
#axiomsClean neg_mutated_reduceOp_refused
#axiomsClean neg_nonSymm_mcast_refused
#axiomsClean neg_oob_slice_refused
#axiomsClean neg_oob_launch_refused
#axiomsClean neg_nested_comm_site_refused
#axiomsClean neg_prefix_write_refused

/--
info: Trust assumptions used by bindStorage_valid:
  none
-/
#guard_msgs in #print_trust_assumptions bindStorage_valid
/--
info: Trust assumptions used by boundOneShot_oneShotProgram:
  none
-/
#guard_msgs in #print_trust_assumptions boundOneShot_oneShotProgram
/--
info: Trust assumptions used by pilotScaleArgs_oneShotProgram:
  none
-/
#guard_msgs in #print_trust_assumptions pilotScaleArgs_oneShotProgram
/--
info: Trust assumptions used by pilotCtaContext_allocsScoped:
  none
-/
#guard_msgs in #print_trust_assumptions pilotCtaContext_allocsScoped
/--
info: Trust assumptions used by canonicalScaleArgs_toExecFrame:
  none
-/
#guard_msgs in #print_trust_assumptions canonicalScaleArgs_toExecFrame
/--
info: Trust assumptions used by canonicalFrame0_scoped:
  none
-/
#guard_msgs in #print_trust_assumptions canonicalFrame0_scoped
/--
info: Trust assumptions used by oneShotCursor0_split:
  none
-/
#guard_msgs in #print_trust_assumptions oneShotCursor0_split
/--
info: Trust assumptions used by oneShotCursor0_after:
  none
-/
#guard_msgs in #print_trust_assumptions oneShotCursor0_after
/--
info: Trust assumptions used by oneShotCursor0_segment_eq_idle:
  none
-/
#guard_msgs in #print_trust_assumptions oneShotCursor0_segment_eq_idle
/--
info: Trust assumptions used by oneShotCursor0_next:
  none
-/
#guard_msgs in #print_trust_assumptions oneShotCursor0_next
/--
info: Trust assumptions used by oneShotCursor0_meta_frame:
  none
-/
#guard_msgs in #print_trust_assumptions oneShotCursor0_meta_frame
/--
info: Trust assumptions used by oneShotCursor0_meta_workRuns:
  none
-/
#guard_msgs in #print_trust_assumptions oneShotCursor0_meta_workRuns
/--
info: Trust assumptions used by oneShotCursor0_meta_validWork:
  none
-/
#guard_msgs in #print_trust_assumptions oneShotCursor0_meta_validWork
/--
info: Trust assumptions used by oneShotCursor0_prefix_meta_readFree:
  none
-/
#guard_msgs in #print_trust_assumptions oneShotCursor0_prefix_meta_readFree
/--
info: Trust assumptions used by oneShot_cursorProgram_refused:
  none
-/
#guard_msgs in #print_trust_assumptions oneShot_cursorProgram_refused
/--
info: Trust assumptions used by oneShot_copyAdmits_from_ast:
  none
-/
#guard_msgs in #print_trust_assumptions oneShot_copyAdmits_from_ast
/--
info: Trust assumptions used by lowerOneShotCta_oneShotProgram:
  none
-/
#guard_msgs in #print_trust_assumptions lowerOneShotCta_oneShotProgram
/--
info: Trust assumptions used by lowerOneShotGrid_oneShotProgram:
  none
-/
#guard_msgs in #print_trust_assumptions lowerOneShotGrid_oneShotProgram
/--
info: Trust assumptions used by buildOneShotPilotLaunch_oneShotProgram:
  none
-/
#guard_msgs in #print_trust_assumptions buildOneShotPilotLaunch_oneShotProgram
/--
info: Trust assumptions used by buildOneShotPilotLaunch_refuses_if_cta_refused:
  none
-/
#guard_msgs in #print_trust_assumptions buildOneShotPilotLaunch_refuses_if_cta_refused
/--
info: Trust assumptions used by pilotLaunch_start_eq:
  none
-/
#guard_msgs in #print_trust_assumptions pilotLaunch_start_eq
/--
info: Trust assumptions used by pilotLaunch_step_eq:
  none
-/
#guard_msgs in #print_trust_assumptions pilotLaunch_step_eq
/--
info: Trust assumptions used by pilotLaunch_fields_eq:
  none
-/
#guard_msgs in #print_trust_assumptions pilotLaunch_fields_eq
/--
info: Trust assumptions used by ConfigEquiv.toMachine_eq:
  none
-/
#guard_msgs in #print_trust_assumptions ConfigEquiv.toMachine_eq
/--
info: Trust assumptions used by ConfigEquiv.running_eq:
  none
-/
#guard_msgs in #print_trust_assumptions ConfigEquiv.running_eq
/--
info: Trust assumptions used by ConfigEquiv.complete_iff:
  none
-/
#guard_msgs in #print_trust_assumptions ConfigEquiv.complete_iff
/--
info: Trust assumptions used by pilotLaunch_bisim_oneShotLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions pilotLaunch_bisim_oneShotLaunch
/--
info: Trust assumptions used by pilotLaunch_sound:
  none
-/
#guard_msgs in #print_trust_assumptions pilotLaunch_sound
/--
info: Trust assumptions used by pilotLaunch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions pilotLaunch_correct
/--
info: Trust assumptions used by oneShot_cursorPilot_concrete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions oneShot_cursorPilot_concrete_witness
/--
info: Trust assumptions used by neg_mutated_reduceOp_refused:
  none
-/
#guard_msgs in #print_trust_assumptions neg_mutated_reduceOp_refused
/--
info: Trust assumptions used by neg_nonSymm_mcast_refused:
  none
-/
#guard_msgs in #print_trust_assumptions neg_nonSymm_mcast_refused
/--
info: Trust assumptions used by neg_oob_slice_refused:
  none
-/
#guard_msgs in #print_trust_assumptions neg_oob_slice_refused
/--
info: Trust assumptions used by neg_oob_launch_refused:
  none
-/
#guard_msgs in #print_trust_assumptions neg_oob_launch_refused
/--
info: Trust assumptions used by neg_nested_comm_site_refused:
  none
-/
#guard_msgs in #print_trust_assumptions neg_nested_comm_site_refused
/--
info: Trust assumptions used by neg_prefix_write_refused:
  none
-/
#guard_msgs in #print_trust_assumptions neg_prefix_write_refused

end VeriTile.Bench.NanoGPT.AllReduceTileScale.CursorPilot
