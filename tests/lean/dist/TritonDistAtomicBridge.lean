-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/08-overlapping-gemm-reduce-scatter.py:274-284
-- Licence: MIT
-- Changes: rewritten as a minimal example; the K19 counter atomic and the notify under its returned value, with Lean names and constants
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

/-- Open decision, reported on #696: a literal operand elaborates at the base
default dtype `real`, and the add uses the operand's dtype, as upstream
`Stmt.atomicAdd` does. On a `nat` counter the literal spelling of T08:274 and
`allgather_group_gemm.py:124,160` therefore writes a `real` cell. Pinned here
until the coordinator decides. -/
private def literalBinding (counter : Region .nat) : Body := triton {
  r = dl.rank()
  old = tl.atomic_add(counter + 0, 1, sem="release", scope="gpu")
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : (firstGroup (literalBinding ⟨"counter"⟩) (nat 5)).map (·.2.1.map Sigma.fst) =
    some (some .real) := by
  rfl'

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

/-- With an inactive lane the binding has no projection. No pinned document
gives a value for an inactive lane, so none is invented. -/
private noncomputable def inactiveLaneBinding : Option Bool := do
  let body := scopedMaskedBinding ⟨"counter"⟩ 1
  let first ← body.start.prepare args (memory (nat 5))
  let (lane0, rest) ← first.next
  let after ← (rest.resume lane0 [some (nat 5)]).prepare args first.evaluated.state
  return after.next.isNone

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : inactiveLaneBinding = none := by rfl'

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

/-- Reported on #696: the lowering gives both events of the spin the source
order. For the K11 spellings (`"sys", "release"` and `"sys", "acquire"`) the
pair is then not a `CASGroup`, which needs a non-releasing read and a
non-acquiring write. Only the relaxed spin is shown above. -/
private def releaseSpin (flag : Region .nat) : Body := triton {
  r = dl.rank()
  while atomic_cas(flag + 0, $((0 : Nat)), $((1 : Nat)), "sys", "release") != $((0 : Nat)) { }
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
private theorem releaseSpinIssue : firstIssue (releaseSpin ⟨"flag"⟩) = some
    (⟨cta, .wait (.word (word "flag" 0)) .eq 0 (.atomic .sys .release), .noValue⟩,
     [⟨cta, .bump ⟨.word (word "flag" 0), .set, 1, .atomic .sys .release⟩, .noValue⟩]) := by rfl'

theorem releaseSpinNotCASGroup : ∃ head tail, firstIssue (releaseSpin ⟨"flag"⟩) = some (head, tail) ∧
    ¬ CASGroup head tail := by
  refine ⟨_, _, releaseSpinIssue, ?_⟩
  simp [CASGroup, MemOrder.releases]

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

#print axioms casSpinGroup
#print axioms releaseSpinNotCASGroup
#print axioms k6SizeFromLoad
#print axioms k19BranchesOnReturn

end
end VeriTile.Tests.TritonDistAtomicBridge
