import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Staging.Dist.TritonDistProgram

/-! Lifted atomic, branch and loop nodes (#755). Their operands are assigned
to registers in the preceding code, so a load in them is read by a segment,
and the cells updated are those of upstream `stepStmt`. Operands are `Nat` or
`Int`, so the projections reduce by `rfl'`. -/

namespace VeriTile.Tests.TritonDistLiftedNodes

open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def cta : Agent := .cta ⟨0, [0]⟩

private def args : LaunchArgs :=
  { agent := cta, numRanks := 1, symmetric := fun _ => Bool.true
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

private def nat (n : Nat) : MemCell := .of .nat n

private def word (region : RegionName) (offset : Nat) : Addr := ⟨.global 0, region, offset⟩

/-- Cell `q` holds `index`; every other cell holds 5. -/
private def memory (index : Nat) : BlockState :=
  { (default : BlockState) with mem := fun r _ => if r = ⟨"q"⟩ then nat index else nat 5 }

/-- The cells updated by a flat projection, with the payload applied to the old value 5. -/
private noncomputable def updates (body : Body) (index : Nat) : Option (List (Addr × MemCell)) :=
  (projectFlat args 8 body.start (memory index)).map fun flat =>
    flat.filterMap fun item => item.getRight?.bind fun x => match x.event, x.data with
      | .access .update addr _, .update f => some (addr, f (nat 5))
      | _, _ => none

/-! ### The review's scenario: a load in the address of a base atomic -/

private def loadedAtomic (counter q : Region .nat) : ComputeKernel := triton {
  v = $((3 : Nat))
  tl.atomic_add(counter + tl.load(q), v)
}

private noncomputable def plainBody (k : ComputeKernel) : Option Body :=
  k.toAlgorithm?.toOption.map Body.ofKernel

private noncomputable def body : Body :=
  (plainBody (loadedAtomic ⟨"counter"⟩ ⟨"q"⟩)).getD ⟨[], [], []⟩

-- The updated cell still follows `q`: `counter[3]`, then `counter[4]`.
set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates body 3 = some [(word "counter" 3, nat 8)] := by rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates body 4 = some [(word "counter" 4, nat 8)] := by rfl'

/-- The first segment runs the load of `q`, which now assigns the pointer register. -/
private def firstCode : List Stmt :=
  [.assign .nat [] "v" (.constNat 3), .assign .nat [] "__triton_dist_lift_value" (.ref .nat [] "v"),
    .assign .ptr [] "__triton_dist_lift_ptr"
      (.ptrAdd .nil (.ptrBase (⟨"counter"⟩ : Region .nat)) (.load .nat (.region ⟨"q"⟩ (.constNat 0)) .none))]

private noncomputable def state (index : Nat) : DistState := DistState.single (memory index)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
private theorem firstSegmentReads : ((agentProgram args).segment body.start).reads (state 3) =
    (Segment.ofStmts cta firstCode).reads (state 3) := by
  rfl'

/-- Regression for #755: `q` is in the read footprint of the segment before the
atomic. Before the hoist that segment was `v = 3` alone, and nothing read `q`. -/
theorem loadInReads : word ⟨"q"⟩ 0 ∈ ((agentProgram args).segment body.start).reads (state 3) := by
  rw [firstSegmentReads]
  refine ⟨(⟨"q"⟩, 0), ?_, rfl⟩
  simp [firstCode, stmtsFoot, stmtFoot, stepStmt, opReads, accessCells, MaskOpt.Active]
  rfl

/-! ### A base `if` around atomics, both branches -/

/-- The branches update distinct cells. -/
private def branchBody (counter : Region .nat) (flag : Nat) : Body := triton {
  r = dl.rank()
  v = $((3 : Nat))
  f = $(flag)
  if f < $((1 : Nat)) {
    tl.atomic_add(counter, v)
  } else {
    tl.atomic_add(counter + $((1 : Nat)), v)
  }
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates (branchBody ⟨"counter"⟩ 0) 0 = some [(word "counter" 0, nat 8)] := by rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates (branchBody ⟨"counter"⟩ 1) 0 = some [(word "counter" 1, nat 8)] := by rfl'

/-! ### `range(m)` with a register bound -/

private def dynLoop (counter : Region .nat) (n : Nat) : Body := triton {
  r = dl.rank()
  v = $((3 : Nat))
  m = $(n)
  for i in range(m) {
    tl.atomic_add(counter + i, v)
  }
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates (dynLoop ⟨"counter"⟩ 3) 0 =
    some [(word "counter" 0, nat 8), (word "counter" 1, nat 8), (word "counter" 2, nat 8)] := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates (dynLoop ⟨"counter"⟩ 0) 0 = some [] := by rfl'

/-! ### A signed range: indices -2 and 0 -/

private def signedLoop (counter : Region .nat) : Body := triton {
  r = dl.rank()
  v = $((3 : Nat))
  lo = $((-2 : Int))
  hi = $((1 : Int))
  stride = $((2 : Nat))
  for i in range(lo, hi, stride) {
    tl.atomic_add(counter, v)
  }
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates (signedLoop ⟨"counter"⟩) 0 =
    some [(word "counter" 0, nat 8), (word "counter" 0, nat 8)] := by
  rfl'

/-! ### A kernel register named like a lifted register (#758)

The kernel assigns `__triton_dist_lift_value` and reads it in the address.
Upstream updates `counter[1]`. With the fixed root `__triton_dist_` the hoisted
value overwrote it first, and the projection updated `counter[3]`. -/

private def collision (counter : Region .nat) : ComputeKernel := triton {
  __triton_dist_lift_value = $((1 : Nat))
  v = $((3 : Nat))
  tl.atomic_add(counter + __triton_dist_lift_value, v)
}

private noncomputable def collisionBody : Body :=
  (plainBody (collision ⟨"counter"⟩)).getD ⟨[], [], []⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates collisionBody 0 = some [(word "counter" 1, nat 8)] := by rfl'

/-! ### Nested lifted nodes rewrite the same registers (#758)

Each lifted node reads its registers once, on entry, so an inner node may
overwrite them. The cells are those of upstream `stepStmt`. -/

/-- The inner loop rewrites the lifted bounds in each outer iteration:
for `q = 2`, `1 + 2` updates. -/
private def nestedRanges (counter q : Region .nat) : ComputeKernel := triton {
  v = $((3 : Nat))
  for i in range(tl.load(q)) {
    for j in range(i + $((1 : Nat))) {
      tl.atomic_add(counter + i, v)
    }
  }
}

private noncomputable def nestedRangesBody : Body :=
  (plainBody (nestedRanges ⟨"counter"⟩ ⟨"q"⟩)).getD ⟨[], [], []⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates nestedRangesBody 2 =
    some [(word "counter" 0, nat 8), (word "counter" 1, nat 8), (word "counter" 1, nat 8)] := by
  rfl'

/-- A constant loop (`counted`) around a range loop (`natRange`), which sets
the stop register to 4 inside: 2 × 2 updates, not 2 × 4. -/
private def constAroundRange (counter : Region .nat) : Kernel :=
  ⟨[], [], [.assign .nat [] "v" (.constNat 3),
    .forLoop "i" 2 [.forRange "j" 1 4 2
      [.atomicAdd .nat [] (.region counter (.ref .nat [] "i")) (.ref .nat [] "v") .none]]]⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates (Body.ofKernel (constAroundRange ⟨"counter"⟩)) 0 =
    some [(word "counter" 0, nat 8), (word "counter" 0, nat 8),
      (word "counter" 1, nat 8), (word "counter" 1, nat 8)] := by
  rfl'

/-- The inner branch rewrites the condition register before the last atomic
of the outer then-branch. -/
private def nestedBranches (counter q : Region .nat) : ComputeKernel := triton {
  v = $((3 : Nat))
  f = tl.load(q)
  if f < $((4 : Nat)) {
    if f < $((3 : Nat)) {
      tl.atomic_add(counter, v)
    } else {
      tl.atomic_add(counter + $((1 : Nat)), v)
    }
    tl.atomic_add(counter + $((2 : Nat)), v)
  } else {
    tl.atomic_add(counter + $((3 : Nat)), v)
  }
}

private noncomputable def nestedBranchesBody : Body :=
  (plainBody (nestedBranches ⟨"counter"⟩ ⟨"q"⟩)).getD ⟨[], [], []⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates nestedBranchesBody 2 = some [(word "counter" 0, nat 8), (word "counter" 2, nat 8)] := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates nestedBranchesBody 3 = some [(word "counter" 1, nat 8), (word "counter" 2, nat 8)] := by
  rfl'

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
example : updates nestedBranchesBody 5 = some [(word "counter" 3, nat 8)] := by rfl'

#print axioms loadInReads

end VeriTile.Tests.TritonDistLiftedNodes
