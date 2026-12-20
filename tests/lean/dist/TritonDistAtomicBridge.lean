-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/08-overlapping-gemm-reduce-scatter.py:274-284; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allgather_group_gemm.py:160-161
-- Licence: MIT
-- Changes: rewritten as a minimal example; the K19 counter atomic and the notify under its returned value, and the masked binding atomic, with Lean names and constants
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Staging.Dist.JudgmentSpec

/-! The S3 bridge for atomics (#696). Only the documented atomics reach
`AccessValue.update`, on the `language_extra` path and on the base path, and
a plain load, computation and store never does. Operands are `Nat`, so the
payloads reduce by `rfl'`. -/

namespace VeriTile.Tests.TritonDistAtomicBridge

open Lean Elab Command Term
open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Dist

-- M5: with the distributed scope closed, the `sem`/`scope` form of
-- `tl.atomic_add` still fails base elaboration; the base path admits only the
-- form without them. `TritonDistSyntax.lean` checks that no distributed node results.
/-- error: tl.atomic_add: unknown kwarg `sem`. Only `mask` and `dtype` are recognized. -/
#guard_msgs in
example (p : RegionName) : ComputeKernel := triton {
  tl.atomic_add(p, 1, sem="release", scope="gpu")
}

section
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def cta : Agent := .cta ⟨0, [0]⟩

private def args : LaunchArgs :=
  { agent := cta, numRanks := 2, symmetric := fun _ => Bool.true
    signalRegion := fun p => if p.region = "flag" || p.region = "barrier" then some .int32 else none
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

/-- Every memory cell holds `old`. -/
private def memory (old : MemCell) : BlockState :=
  { (default : BlockState) with mem := fun _ _ => old }

private def word (region : RegionName) (offset : Nat) : Addr := ⟨.global 0, region, offset⟩

private def nat (n : Nat) : MemCell := .of .nat n

/-- The events of the first group from the start cursor, the payload of its
head applied to `old` (when it is an update), and whether the group returns a
lane to the continuation. -/
private noncomputable def firstGroup (body : Body) (old : MemCell) :
    Option (List Event × Option MemCell × Bool) := do
  let cut ← body.start.prepare args (memory old)
  let (group, _) ← cut.next
  let applied := match (group.head.emission cta).data with
    | .update f => some (f old)
    | _ => none
  return ((group.head :: group.tail).map (·.event), applied, group.readLane.isSome)

/-- The register `dest` after the first group returns `old` for each of its lanes. -/
private noncomputable def returned (body : Body) (old : MemCell) (dest : RegName) :
    Option Nat := do
  let cut ← body.start.prepare args (memory old)
  let (group, rest) ← cut.next
  let after ← (rest.resume group [some old]).prepare args cut.evaluated.state
  (after.evaluated.state.regs .nat [] dest).map (·.data PUnit.unit)

/-- The events and payloads of a flat projection. -/
private noncomputable def flatIssues (body : Body) (old : MemCell) :
    Option (List (Event × Option MemCell)) :=
  (projectFlat args 4 body.start (memory old)).map fun flat =>
    flat.filterMap fun item => item.getRight?.map fun x =>
      (x.event, match x.data with | .update f => some (f old) | .store v => some v | _ => none)

/-! ### `language_extra` atomics: `f = AtomicOp.apply (.add v)`, old value to the continuation -/

private def extraSemanticFirst (counter : Region .nat) : Body := triton {
  r = dl.rank()
  old = atomic_add(counter + 0, $((3 : Nat)), semantic="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (extraSemanticFirst ⟨"counter"⟩) (nat 5) =
    some ([.access .update (word "counter" 0) (.atomic .gpu .release)], some (nat 8), Bool.true) := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : returned (extraSemanticFirst ⟨"counter"⟩) (nat 5) "old" = some 5 := by rfl'

private def extraScopeFirst (counter : Region .nat) : Body := triton {
  r = dl.rank()
  old = atomic_add(counter + 0, $((3 : Nat)), scope="sys", semantic="acq_rel")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (extraScopeFirst ⟨"counter"⟩) (nat 5) =
    some ([.access .update (word "counter" 0) (.atomic .sys .acqRel)], some (nat 8), Bool.true) := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : returned (extraScopeFirst ⟨"counter"⟩) (nat 5) "old" = some 5 := by rfl'

private def extraStatement (counter : Region .nat) : Body := triton {
  r = dl.rank()
  atomic_add(counter + 0, $((3 : Nat)), semantic="relaxed", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (extraStatement ⟨"counter"⟩) (nat 5) =
    some ([.access .update (word "counter" 0) (.atomic .gpu .relaxed)], some (nat 8), Bool.false) := by
  rfl'

private def scopedBinding (counter : Region .nat) : Body := triton {
  r = dl.rank()
  old = tl.atomic_add(counter + 0, $((3 : Nat)), sem="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (scopedBinding ⟨"counter"⟩) (nat 5) =
    some ([.access .update (word "counter" 0) (.atomic .gpu .release)], some (nat 8), Bool.true) := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : returned (scopedBinding ⟨"counter"⟩) (nat 5) "old" = some 5 := by rfl'

/-! ### #766: the add is at the pointer's element dtype

The literal spelling of T08:274 and `allgather_group_gemm.py:124,160` types
`1` as `int` (Triton's `to_tensor`), and the add casts it to the `nat`
element of the counter (`semantic.py` line 1329). Before #766 the literal was
`real` and the add wrote a `real` cell. -/
private def literalBinding (counter : Region .nat) : Body := triton {
  r = dl.rank()
  old = tl.atomic_add(counter + 0, 1, sem="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (literalBinding ⟨"counter"⟩) (nat 5) =
    some ([.access .update (word "counter" 0) (.atomic .gpu .release)], some (nat 6), Bool.true) := by
  rfl'

private def literalStatement (counter : Region .nat) : Body := triton {
  r = dl.rank()
  atomic_add(counter + 0, 1, semantic="relaxed", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : flatIssues (literalStatement ⟨"counter"⟩) (nat 5) =
    some [(.access .update (word "counter" 0) (.atomic .gpu .relaxed), some (nat 6))] := by
  rfl'

private def loads : Stmt → Bool
  | .assign _ _ _ (.load ..) => Bool.true
  | _ => Bool.false

/-- The element placeholder is removed: no segment, before or after the
atomic, loads anything. -/
private noncomputable def codeLoads (body : Body) : Option (Bool × Bool) := do
  let first ← body.start.prepare args (memory (nat 5))
  let (atomic, rest) ← first.next
  let after ← (rest.resume atomic [some (nat 5)]).prepare args first.evaluated.state
  return (first.evaluated.code.any loads, after.evaluated.code.any loads)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : codeLoads (literalStatement ⟨"counter"⟩) = some (Bool.false, Bool.false) ∧
    codeLoads (literalBinding ⟨"counter"⟩) = some (Bool.false, Bool.false) := by
  constructor <;> rfl'

-- #793, #841 (E-TD19): `language_extra` `atomic_add` requires an integer element,
-- so a `real` or float counter has no projection in all four keyword-order forms
-- (statement and binding, `semantic=` first and `scope=` first).
private def realCounter (counter : Region .real) : Body := triton {
  r = dl.rank()
  atomic_add(counter + 0, 1, semantic="relaxed", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (realCounter ⟨"counter"⟩) (.of .real (some 5)) = none := by
  rfl'

private def realCounterScopeFirst (counter : Region .real) : Body := triton {
  r = dl.rank()
  atomic_add(counter + 0, 1, scope="gpu", semantic="relaxed")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (realCounterScopeFirst ⟨"counter"⟩) (.of .real (some 5)) = none := by
  rfl'

private def realCounterBindingSemanticFirst (counter : Region .real) : Body := triton {
  r = dl.rank()
  old = atomic_add(counter + 0, 1, semantic="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (realCounterBindingSemanticFirst ⟨"counter"⟩) (.of .real (some 5)) = none := by
  rfl'

private def realCounterBinding (counter : Region .real) : Body := triton {
  r = dl.rank()
  old = atomic_add(counter + 0, 1, scope="gpu", semantic="release")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (realCounterBinding ⟨"counter"⟩) (.of .real (some 5)) = none := by
  rfl'

private def fp32ExtraCounter (counter : Region .fp32) : Body := triton {
  r = dl.rank()
  atomic_add(counter + 0, 1, semantic="relaxed", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (fp32ExtraCounter ⟨"counter"⟩) (.of .fp32 (some 5)) = none := by
  rfl'

-- Integer counters (`nat` and `int`) remain unchanged on `language_extra` `atomic_add`.
private def intExtraCounter (counter : Region .int) : Body := triton {
  r = dl.rank()
  old = atomic_add(counter + 0, 1, semantic="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (intExtraCounter ⟨"counter"⟩) (.of .int 5) =
    some ([.access .update (word "counter" 0) (.atomic .gpu .release)], some (.of .int 6), Bool.true) := by
  rfl'

-- Scoped `tl.atomic_add` on a `real` element still casts an `int` literal to `real`.
private def scopedRealCounter (counter : Region .real) : Body := triton {
  r = dl.rank()
  tl.atomic_add(counter + 0, 1, sem="relaxed", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : (firstGroup (scopedRealCounter ⟨"counter"⟩) (.of .real (some 5))).map (·.2.1.map Sigma.fst) =
    some (some .real) := by
  rfl'

-- A `real` operand of a `nat` element has no cast, as `evalOp` has no
-- `floatToNat`: the atomic has no projection.
private def realOperand (counter : Region .nat) : Body := triton {
  r = dl.rank()
  v = 1.0
  old = tl.atomic_add(counter + 0, v, sem="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (realOperand ⟨"counter"⟩) (nat 5) = none := by
  rfl'

-- A negative `int` operand of a `nat` element has no projection: clamping it
-- to 0 would turn the decrement into an add of 0 (#791).
private def negativeOperand (counter : Region .nat) : Body := triton {
  r = dl.rank()
  old = tl.atomic_add(counter + 0, $((-1 : Int)), sem="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (negativeOperand ⟨"counter"⟩) (nat 5) = none := by
  rfl'

-- Where the element-dtype add and upstream `Stmt.atomicAdd` agree: no cast at the element dtype.
example (v : Nat) : AtomicOp.atElement .nat (nat v) = some (.add .nat v) :=
  (AtomicOp.atElement_self (nat v)).trans rfl

private def scopedStatement (counter : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_add(counter + 0, $((3 : Nat)), sem="acquire", scope="cta")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : flatIssues (scopedStatement ⟨"counter"⟩) (nat 5) =
    some [(.access .update (word "counter" 0) (.atomic .cta .acquire), some (nat 8))] := by
  rfl'

/-- Two lanes; only lane 0 is active. -/
private def scopedMaskedStatement (counter : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_add(counter + tl.arange(0, 2), $((3 : Nat)), mask=tl.arange(0, 2) < $((1 : Nat)),
    sem="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : flatIssues (scopedMaskedStatement ⟨"counter"⟩) (nat 5) =
    some [(.access .update (word "counter" 0) (.atomic .gpu .release), some (nat 8))] := by
  rfl'

private def scopedMaskedBinding (counter : Region .nat) (active : Nat) : Body := triton {
  r = dl.rank()
  old = tl.atomic_add(counter + tl.arange(0, 2), $((3 : Nat)),
    mask=tl.arange(0, 2) < $(active), sem="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : firstGroup (scopedMaskedBinding ⟨"counter"⟩ 2) (nat 5) =
    some ([.access .update (word "counter" 0) (.atomic .gpu .release)], some (nat 8), Bool.true) := by
  rfl'

/-- Both lanes of an all-active masked binding reach the continuation. -/
private noncomputable def maskedLanes (active : Nat) : Option (List Nat) := do
  let body := scopedMaskedBinding ⟨"counter"⟩ active
  let first ← body.start.prepare args (memory (nat 5))
  let (lane0, rest) ← first.next
  let second ← (rest.resume lane0 [some (nat 5)]).prepare args first.evaluated.state
  let (lane1, rest) ← second.next
  let done ← (rest.resume lane1 [some (nat 9)]).prepare args second.evaluated.state
  let tile ← done.evaluated.state.regs .nat [2] "old"
  return (TileShape.allIndices [2]).map tile.data

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : maskedLanes 2 = some [5, 9] := by rfl'

/-! ### #766: an inactive lane returns the launch parameter

The shape of `allgather_group_gemm.py:160`: a masked binding with the literal
`1` at relaxed/gpu. Before #766 the continuation had no projection when a lane
was inactive. -/

private def allgatherShape (counter : Region .nat) (active : Nat) : Body := triton {
  r = dl.rank()
  token = tl.atomic_add(counter + tl.arange(0, 2), 1, mask=tl.arange(0, 2) < $(active),
    sem="relaxed", scope="gpu")
}

private abbrev Inactive := (site lane : Nat) → (dtype : TileDType) → TileCarrier dtype

/-- With only lane 0 active: its update and the tile the continuation receives. -/
private noncomputable def oneActive (inactive : Inactive) :
    Option (List (Event × Option MemCell) × List Nat) := do
  let launch := { args with inactive }
  let first ← (allgatherShape ⟨"counter"⟩ 1).start.prepare launch (memory (nat 5))
  let (lane0, rest) ← first.next
  let after ← (rest.resume lane0 [some (nat 5)]).prepare launch first.evaluated.state
  let tile ← after.evaluated.state.regs .nat [2] "token"
  let issue := lane0.head.emission cta
  let applied := match issue.data with | .update f => some (f (nat 5)) | _ => none
  return ([(issue.event, applied)], (TileShape.allIndices [2]).map tile.data)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
/-- The masked binding projects for every value of the parameter; the active
lane's update is the one of the unmasked binding, and lane 1 holds the parameter. -/
theorem maskedBindingProjects (inactive : Inactive) : oneActive inactive =
    some ([(.access .update (word "counter" 0) (.atomic .gpu .relaxed), some (nat 6))],
      [5, inactive 1 1 .nat]) := by
  rfl'

-- #792 (option (b)): a masked binding atomic requires `HasActiveLane` / `bindingHasActiveLane`.
-- With no lane active the projection fails closed (`none`) at the atomic site itself
-- (even if we drop the trailing copy statement that reads the temporary result register).
set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : (allgatherShape ⟨"counter"⟩ 0).start.prepare args (memory (nat 5)) = none := by rfl'

private def allgatherAtAtomicOnly (counter : Region .nat) (active : Nat) : Body :=
  let b := allgatherShape counter active
  { b with nodes := b.nodes.take 3 }

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : (allgatherAtAtomicOnly ⟨"counter"⟩ 0).start.prepare args (memory (nat 5)) = none := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
/-- Reproject the real binding masked atomic across a memory change. A fully
inactive mask fails before returning a group in either state. With one active
lane, both states return the same group and cursor. -/
theorem maskedBindingAcrossViews :
    let pc := fun n => (allgatherAtAtomicOnly ⟨"counter"⟩ n).start
    let boundary := fun n old => ((pc n).prepare args (memory (nat old))).map CutResult.next
    boundary 0 5 = none ∧ boundary 0 9 = none ∧
      (boundary 1 5).join.isSome = Bool.true ∧ boundary 1 5 = boundary 1 9 := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩

example (dest : ResultRegister) :
    bindingHasActiveLane (some dest) ([] : List Unit) = Bool.false := rfl

-- A non-binding masked atomic with no active lane still projects with zero events.
private def scopedMaskedEmptyStatement (counter : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_add(counter + tl.arange(0, 2), 1, mask=tl.arange(0, 2) < $((0 : Nat)),
    sem="relaxed", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : flatIssues (scopedMaskedEmptyStatement ⟨"counter"⟩) (nat 5) = some [] := by rfl'

/-- Pinned use (`allgather_group_gemm.py:106, 150–152, 160–161`, #792): for
`num_blocks = tl.cdiv(M, BLOCK_SIZE)`, `for n in range(pid, num_blocks, 1):`,
`off = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`, `mask = off < M`, every
iteration `n < cdiv M blockSize` with `blockSize > 0` (which also forces `M > 0`)
has lane 0 active over `Nat` (leaving out int32 wraparound), satisfying `HasActiveLane`. -/
theorem allgatherPinnedActive {M blockSize n : Nat}
    (hB : 0 < blockSize) (hn : n < VeriTile.Triton.cdiv M blockSize) :
    (blockRangeMask M blockSize n)[0]? = some Bool.true ∧
      HasActiveLane (blockRangeMask M blockSize n) :=
  ⟨blockRangeMask_lane0_active hB hn, blockRangeMask_hasActiveLane hB hn⟩

-- Concrete partial final block (`M = 5, BLOCK_SIZE = 2, n = 2`): lane 0 active, lane 1 inactive.
example : blockRangeMask 5 2 2 = [Bool.true, Bool.false] := rfl

-- Negative counterexamples showing `0 < M` and `n < cdiv M BLOCK_SIZE` are necessary.
theorem blockRangeMask_zeroM_inactive : ¬ HasActiveLane (blockRangeMask 0 2 0) := by
  rintro ⟨i, hi⟩
  rcases i with _ | _ | i <;> simp [blockRangeMask] at hi

theorem blockRangeMask_outOfRange_inactive : ¬ HasActiveLane (blockRangeMask 5 2 3) := by
  rintro ⟨i, hi⟩
  rcases i with _ | _ | i <;> simp [blockRangeMask] at hi

/-! ### Base `tl.atomic_add`: `.update (.add v)` at acq_rel/gpu (Q3 (a), Q10 (a)) -/

private def baseUnmasked (counter : Region .nat) : Body := triton {
  r = dl.rank()
  v = $((3 : Nat))
  tl.atomic_add(counter, v)
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : flatIssues (baseUnmasked ⟨"counter"⟩) (nat 5) =
    some [(.access .update (word "counter" 0) (.atomic .gpu .acqRel), some (nat 8))] := by
  rfl'

private def baseMasked (counter : Region .nat) : Body := triton {
  r = dl.rank()
  v = $((3 : Nat))
  tl.atomic_add(counter + tl.arange(0, 2), v, mask=tl.arange(0, 2) < $((1 : Nat)))
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : flatIssues (baseMasked ⟨"counter"⟩) (nat 5) =
    some [(.access .update (word "counter" 0) (.atomic .gpu .acqRel), some (nat 8))] := by
  rfl'

-- A kernel without distributed calls is cut at its atomic too.
private def plainAtomic (counter : Region .nat) : ComputeKernel := triton {
  v = $((3 : Nat))
  tl.atomic_add(counter, v)
}

private noncomputable def plainBody (k : ComputeKernel) : Option Body :=
  k.toAlgorithm?.toOption.map Body.ofKernel

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : (plainBody (plainAtomic ⟨"counter"⟩)).bind (flatIssues · (nat 5)) =
    some [(.access .update (word "counter" 0) (.atomic .gpu .acqRel), some (nat 8))] := by
  rfl'

-- An atomic inside a base loop lifts the loop; each iteration emits its update.
private def baseLoop (counter : Region .nat) : Body := triton {
  r = dl.rank()
  v = $((3 : Nat))
  tl.for i in 2 {
    tl.atomic_add(counter + i, v)
  }
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : flatIssues (baseLoop ⟨"counter"⟩) (nat 5) =
    some [(.access .update (word "counter" 0) (.atomic .gpu .acqRel), some (nat 8)),
      (.access .update (word "counter" 1) (.atomic .gpu .acqRel), some (nat 8))] := by
  rfl'

-- Q11 (a): a cell of another dtype reads as upstream `readMemValue` reads it.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : flatIssues (baseUnmasked ⟨"counter"⟩) (.of .int 5) =
    some [(.access .update (word "counter" 0) (.atomic .gpu .acqRel), some (nat 3))] := by
  rfl'

/-! ### Negative: a plain load, computation and store never becomes `.update` -/

private def plainSequence (p : Region .nat) : Body := triton {
  r = dl.rank()
  x = tl.load(p)
  tl.store(p, x + $((1 : Nat)))
}

-- Both statements stay in the segment; nothing is emitted.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : (projectFlat args 4 (plainSequence ⟨"counter"⟩).start (memory (nat 5))).map
    (·.all Sum.isLeft) = some Bool.true := by
  rfl'

private def plainKernel (p : Region .nat) : ComputeKernel := triton {
  x = tl.load(p)
  tl.store(p, x + $((1 : Nat)))
}

set_option maxRecDepth 8192 in
example : (plainBody (plainKernel ⟨"counter"⟩)).map (·.nodes.length) = some 1 := by rfl'

private def ldSt (p : Region .nat) : Body := triton {
  r = dl.rank()
  x = ld(p + 0)
  st(p + 0, x + $((1 : Nat)))
}

/-- The two emissions of the `ld`/`st` sequence and their payloads. -/
private noncomputable def ldStIssues : Option (List (Event × Option MemCell)) := do
  let issue := fun (g : SiteGroup) =>
    let x := g.head.emission cta
    (x.event, match x.data with | .update f => some (f (nat 5)) | .store v => some v | _ => none)
  let body := ldSt ⟨"counter"⟩
  let first ← body.start.prepare args (memory (nat 5))
  let (load, rest) ← first.next
  let second ← (rest.resume load [some (nat 5)]).prepare args first.evaluated.state
  let (store, _) ← second.next
  return [issue load, issue store]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : ldStIssues =
    some [(.access .load (word "counter" 0) (.atomic .gpu .relaxed), none),
      (.access .store (word "counter" 0) (.atomic .gpu .relaxed), some (nat 6))] := by
  rfl'

/-! ### Rejected atomics (pinned diagnostics) -/

-- Q4 (a): base exchange and CAS are rejected on the distributed path only.
/-- error: TritonDist: tl.atomic_xchg is not supported on the distributed path; only tl.atomic_add is (#696) -/
#guard_msgs in
example (p : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_xchg(p, $((3 : Nat)))
}

/-- error: TritonDist: tl.atomic_cas is not supported on the distributed path; only tl.atomic_add is (#696) -/
#guard_msgs in
example (p : Region .nat) : Body := triton {
  r = dl.rank()
  tl.for i in 2 {
    tl.atomic_cas(p + i, $((0 : Nat)), $((3 : Nat)))
  }
}

-- The base front end's own lowering of exchange and CAS is unchanged.
example (p : Region .nat) : ComputeKernel := triton {
  tl.atomic_xchg(p, $((3 : Nat)))
  tl.atomic_cas(p, $((0 : Nat)), $((3 : Nat)))
}

-- A plain exchange kernel keeps its statement as code, where the projection fails.
private def plainExchange (p : Region .nat) : ComputeKernel := triton {
  v = $((3 : Nat))
  tl.atomic_xchg(p, v)
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : ((plainBody (plainExchange ⟨"counter"⟩)).map fun body =>
    (projectFlat args 4 body.start (memory (nat 5))).isNone) = some Bool.true := by
  rfl'

-- Q5 (a): the non-spin `atomic_cas` is not yet supported by S3.
/-- error: TritonDist: non-spin atomic_cas is not yet supported by S3 (#696) -/
#guard_msgs in
example (p : Region .nat) : Body := triton {
  old = atomic_cas(p + 0, $((0 : Nat)), $((1 : Nat)), "gpu", "relaxed")
}

-- The other documented base atomics keep the base diagnostic.
/--
error: TritonDist: base kernel cannot project to algorithm statements
  Except.error (EraseDTypeError.requiresEffectProjection "tl.atomic_max")
-/
#guard_msgs in
example (p : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_max(p, $((3 : Nat)))
}

/--
error: TritonDist: base kernel cannot project to algorithm statements
  Except.error (EraseDTypeError.requiresEffectProjection "tl.atomic_min")
-/
#guard_msgs in
example (p : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_min(p, $((3 : Nat)))
}

/--
error: TritonDist: base kernel cannot project to algorithm statements
  Except.error (EraseDTypeError.requiresEffectProjection "tl.atomic_and")
-/
#guard_msgs in
example (p : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_and(p, $((3 : Nat)))
}

/--
error: TritonDist: base kernel cannot project to algorithm statements
  Except.error (EraseDTypeError.requiresEffectProjection "tl.atomic_or")
-/
#guard_msgs in
example (p : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_or(p, $((3 : Nat)))
}

/--
error: TritonDist: base kernel cannot project to algorithm statements
  Except.error (EraseDTypeError.requiresEffectProjection "tl.atomic_xor")
-/
#guard_msgs in
example (p : Region .nat) : Body := triton {
  r = dl.rank()
  tl.atomic_xor(p, $((3 : Nat)))
}

/-! ### The CAS spin is the `CASGroup` pair, with no update -/

private def casSpin (flag : Region .nat) : Body := triton {
  r = dl.rank()
  while atomic_cas(flag + 0, $((0 : Nat)), $((1 : Nat)), "gpu", "relaxed") != $((0 : Nat)) { }
}

private def oneRank : LaunchArgs := { args with numRanks := 1 }

private noncomputable def firstIssue (body : Body) : Option (Emission × List Emission) :=
  match (agentProgram oneRank).next body.start (DistState.single (memory (nat 0))) with
  | .emitGroup head tail _ => some (head, tail)
  | .finish => none

private def casWait : Emission :=
  ⟨cta, .wait (.word (word "flag" 0)) .eq 0 (.atomic .gpu .relaxed), .noValue⟩
private def casSet : Emission :=
  ⟨cta, .bump ⟨.word (word "flag" 0), .set, 1, .atomic .gpu .relaxed⟩, .noValue⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
private theorem casSpinIssue : firstIssue (casSpin ⟨"flag"⟩) = some (casWait, [casSet]) := by rfl'

theorem casSpinGroup : ∃ head tail, firstIssue (casSpin ⟨"flag"⟩) = some (head, tail) ∧
    CASGroup head tail ∧ ∀ x ∈ head :: tail, x.data = .noValue := by
  refine ⟨casWait, [casSet], casSpinIssue, .inr ⟨_, _, 0, 1, .gpu, .relaxed, .relaxed,
    rfl, rfl, rfl, rfl⟩, ?_⟩
  intro x hx
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl <;> rfl

-- The CAS-split reading of row 29 keeps release on the successful set.
private def releaseSpin (flag : Region .nat) : Body := triton {
  r = dl.rank()
  while atomic_cas(flag + 0, $((0 : Nat)), $((1 : Nat)), "sys", "release") != $((0 : Nat)) { }
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
private theorem releaseSpinIssue : firstIssue (releaseSpin ⟨"flag"⟩) = some
    (⟨cta, .wait (.word (word "flag" 0)) .eq 0 (.atomic .sys .relaxed), .noValue⟩,
     [⟨cta, .bump ⟨.word (word "flag" 0), .set, 1, .atomic .sys .release⟩, .noValue⟩]) := by rfl'

theorem releaseSpinCASGroup : ∃ head tail, firstIssue (releaseSpin ⟨"flag"⟩) = some (head, tail) ∧
    CASGroup head tail :=
  ⟨_, _, releaseSpinIssue, .inr ⟨_, _, 0, 1, .sys, .relaxed, .release, rfl, rfl, rfl, rfl⟩⟩

/-! ### K6 shape: an event argument loaded in the preceding segment -/

private def k6Shape (sizes dst src : Region .nat) : Body := triton {
  size = tl.load(sizes)
  libshmem_device.putmem_nbi_block(dst, src, size, 1)
}

private def byteArgs : LaunchArgs :=
  { args with
    collectiveReady := fun _ => Bool.true
    byteRange := fun _ addr _ count =>
      some ((List.range count).map fun i => { addr with offset := addr.offset + i }) }

/-- The payload sizes of the initiated transfers. -/
private noncomputable def k6Sizes (size : Nat) : Option (List Nat) :=
  (projectFlat byteArgs 2 (k6Shape ⟨"sizes"⟩ ⟨"dst"⟩ ⟨"src"⟩).start (memory (nat size))).map
    fun flat => flat.filterMap fun item => match item with
      | .inr ⟨_, .initiate t, _⟩ => some t.src.length
      | _ => none

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem k6SizeFromLoad : k6Sizes 2 = some [2] ∧ k6Sizes 3 = some [3] := by
  constructor <;> rfl'

/-! ### K19 shape: the continuation branches on the returned value -/

private def k19Shape (counter barrier : Region .nat) : Body := triton {
  val = tl.atomic_add(counter + 0, 1, sem="release", scope="gpu")
  if val == $((1 : Nat)) {
    dl.notify(barrier + 0, 0, signal=1, comm_scope="gpu")
  }
}

/-- Whether the cursor issues a bump after the atomic returns `old`. -/
private noncomputable def k19Notifies (old : Nat) : Option Bool := do
  let body := k19Shape ⟨"counter"⟩ ⟨"barrier"⟩
  let first ← body.start.prepare args (memory (nat old))
  let (atomic, rest) ← first.next
  let after ← (rest.resume atomic [some (nat old)]).prepare args first.evaluated.state
  return match after.next with
    | some (group, _) => match group.head.event with | .bump _ => Bool.true | _ => Bool.false
    | none => Bool.false

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem k19BranchesOnReturn : k19Notifies 1 = some Bool.true ∧ k19Notifies 0 = some Bool.false := by
  constructor <;> rfl'

private def otherCta : LaunchArgs := { args with agent := .cta ⟨1, [0]⟩ }

/-- K19 on two CTAs (#164): CTA 0's literal update leaves a `nat` cell; CTA 1's
binding returns it and branches on it. Before #766 the cell was `real` and
CTA 1 had no projection. -/
private noncomputable def k19TwoCtas (old : Nat) : Option (MemCell × Bool) := do
  let body := k19Shape ⟨"counter"⟩ ⟨"barrier"⟩
  let first ← body.start.prepare args (memory (nat old))
  let (atomic, _) ← first.next
  let .update f := (atomic.head.emission cta).data | none
  let cell := f (nat old)
  let second ← body.start.prepare otherCta (memory cell)
  let (atomic, rest) ← second.next
  let after ← (rest.resume atomic [some cell]).prepare otherCta second.evaluated.state
  return (cell, match after.next with
    | some (group, _) => match group.head.event with | .bump _ => Bool.true | _ => Bool.false
    | none => Bool.false)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem k19SecondCta : k19TwoCtas 0 = some (nat 1, Bool.true) := by rfl'

#print axioms casSpinGroup
#print axioms releaseSpinCASGroup
#print axioms k6SizeFromLoad
#print axioms k19BranchesOnReturn
#print axioms k19SecondCta
#print axioms maskedBindingProjects
#print axioms allgatherPinnedActive
#print axioms blockRangeMask_zeroM_inactive
#print axioms blockRangeMask_outOfRange_inactive
#print axioms lower_memory_nonempty_iff_hasActiveLane
#print axioms lower_memory_bindingHasActiveLane_iff

end
end VeriTile.Tests.TritonDistAtomicBridge
