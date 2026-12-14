import bench.dist.moe.all_to_all_single_2d.Proofs.Sender

/-! # Compiled D1 receive grid (#1472), unsigned

For Sender.two use both CTA programs on each receiver, with the actual
BLOCK_SIZE_M = 1024, BLOCK_SIZE = 2 and IS_INTRA_NODE = False. Keep the
source root, compute the splits and store masks, and evaluate the full
stepStmts program over arbitrary payloads. The CTA role is selected as in
lowerSite (.selectRole, .cta). No lane enters the intra-node K11 branch.
The claim covers both serial orders. It does not establish a distributed
launch refinement for interleaved CTA steps or a new barrier claim.
-/

namespace VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout Sender

/-- The repaired host's copy grid (fixed D1:183–203). -/
def root (d : Fin 2) : Body :=
  cp_from_recv_buf "intra_node_sync_buf" "output" "recv_buf" "output_splits"
    d d 2 2 2 2 1024 2 Bool.false

set_option maxRecDepth 32000
set_option maxHeartbeats 2500000

open Lean Elab Tactic Meta in
/-- Use the kernel to reduce the full masked tile without duplicating the
same computation in the elaborator. -/
scoped elab "copy_kernel_rfl" : tactic => liftMetaFinishingTactic fun g => do
  let some (_, lhs, _) := (← whnfR (← g.getType)).eq? | throwError "expected equality"
  g.assign (← mkEqRefl lhs)

/-- An arbitrary initial value for every receive and output cell. The split
registers match the transpose of the sender counts. -/
abbrev Memory := RegionName → Nat → MemCell

def entry (d pid : Fin 2) (recv out : Nat → MemCell) : BlockState :=
  { (default : BlockState) with
    pids := fun a => if a = 0 then pid else 0
    numPids := fun a => if a = 0 then 2 else 1
    mem := fun reg i =>
      if reg = "output_splits" then
        if hi : i < 2 then .of .int (two.count ⟨i,hi⟩ d) else .of .int (-1)
      else if reg = "recv_buf" then recv i
      else if reg = "output" then out i
      else .of .bf16 none }

/-- Follow the CTA side of the original role switch. Its condition register
must actually select the inter-node path, with no barrier site executed. -/
private noncomputable def execute
    (run : List Stmt → BlockState → Option BlockState) (body : Body) (s : BlockState) :
    Option Memory := do
  let [.site selector, .branch role _ [.code init, .branch branch _ [], .code main]] := body.nodes | none
  let .selectRole key := selector.call | none
  guard (key == role)
  let b ← run init (s.setReg key .bool [] (Tile.scalar Bool.false))
  let cond ← b.regs .bool [] branch
  guard (!cond.data PUnit.unit)
  return (← run main b).mem

noncomputable def copy (d pid : Fin 2) (recv out : Nat → MemCell) : Option Memory :=
  execute stepStmts (root d) (entry d pid recv out)

open private fastCode fastCode_eq from bench.dist.moe.all_to_all_single_2d.Proofs.Sender

private abbrev Run := List Stmt → BlockState → Option BlockState
private abbrev Idx := TileIndex [1024, 2]

private structure TileStore where
  state : BlockState
  values : Tile .bf16 [1024, 2]
  offsets : Tile .nat [1024, 2]
  mask : Tile .bool [1024, 2]

private def write (t : TileStore) (b : BlockState) (i : Idx) : BlockState :=
  if t.mask.data i then b.writeMemTyped .bf16 "output" (t.offsets.data i) (t.values.data i)
  else b

/-- Factor the real program immediately before its only store. Check the
actual dynamic trip count and retain every tile lane. The executable above
does not make this specialization. -/
private noncomputable def plan (run : Run) (body : Body) (s : BlockState) : Option TileStore := do
  let [.site selector, .branch role _ [.code init, .branch branch _ [], .code main]] := body.nodes | none
  let .selectRole key := selector.call | none
  guard (key == role)
  let b ← run init (s.setReg key .bool [] (Tile.scalar Bool.false))
  let cond ← b.regs .bool [] branch
  guard (!cond.data PUnit.unit)
  let .forRangeInt idx lo hi step [x,y,.store .bf16 [1024,2] (.region reg off) val (.mask mask)] :: rest :=
    main.reverse | none
  guard (reg.name == "output")
  let p ← run rest.reverse b
  let a ← evalOp lo p
  let z ← evalOp hi p
  let k ← evalOp step p
  guard (a.data PUnit.unit == 0 && z.data PUnit.unit == 1 && k.data PUnit.unit == 1)
  let r ← run [x,y] (p.setReg idx .int [] (Tile.scalar 0))
  return ⟨r, ← evalOp val r, ← evalOp off r, ← evalOp mask r⟩

private noncomputable def work (d s : Fin 2) (recv out : Nat → MemCell) :=
  plan stepStmts (root d) (entry d s recv out)

private theorem work_eq (d s : Fin 2) (recv out : Nat → MemCell) :
    work d s recv out = plan (fastCode (fastCode (fastCode stepStmts))) (root d) (entry d s recv out) := by
  rw [fastCode_eq (fastCode_eq (fastCode_eq rfl))]
  rfl

/-- The finite BF16 read and write semantics, including bottom fallback. -/
def copied (x : MemCell) : MemCell :=
  .of .bf16 (FloatDType.bf16.ofReal (FloatDType.bf16.storeValue
    (match x.readAs .bf16 with
     | some y => FloatDType.bf16.ofReal (FloatDType.bf16.storeValue y)
     | none => FloatDType.bf16.ofReal 0)))

def put (m : Memory) (i : Nat) (x : MemCell) : Memory :=
  fun r k => if r = "output" ∧ k = i then copied x else m r k

def expect (d s : Fin 2) (recv out : Nat → MemCell) : Memory :=
  let m := (entry d s recv out).mem
  let a := 2 * two.recvOffset d s
  let b := 4 * s.val
  let fst := put (put m a (recv b)) (a+1) (recv (b+1))
  if d = s then fst else put (put fst (a+2) (recv (b+2))) (a+3) (recv (b+3))

/-- Exactly the wrapping i32 expression in the store mask, before simplifying
it under the known row bound. -/
private def row (i : Fin 1024) : Int :=
  let u := ((0 + (i.val : Int)) % 4294967296).toNat % 4294967296
  if decide (2 * u < 4294967296) then (u : Int) else (u : Int) - 4294967296

private def active (n : Nat) (i : Idx) : Bool :=
  decide (i.2.1.val < 2) && decide (row i.1 < (n : Int))

private def first : List Idx :=
  [(0,0,PUnit.unit), (0,1,PUnit.unit), (1,0,PUnit.unit), (1,1,PUnit.unit)]

private def summary (t : TileStore) : (Idx → Bool) × Memory :=
  (t.mask.data, (first.foldl (write t) t.state).mem)

private theorem row_eq (i : Fin 1024) : row i = i.val := by
  have h : (i.val : Int) < 4294967296 := by omega
  unfold row
  rw [zero_add, Int.emod_eq_of_lt (by omega) h, Int.toNat_natCast, Nat.mod_eq_of_lt (by omega)]
  simp [show 2 * i.val < 4294967296 by omega]

private theorem execute_of_plan {b : Body} {s : BlockState} {t : TileStore}
    (h : plan stepStmts b s = some t) :
    execute stepStmts b s = some (((TileShape.allIndices [1024,2]).foldl (write t) t.state).mem) := by
  unfold plan at h
  unfold execute
  split at h
  case _ =>
    rename_i sel role lane init branch intra main hh
    split at h
    next key hk =>
      simp only [Bind.bind, Option.bind_eq_some_iff] at h
      obtain ⟨_,hrole, b₀,hb₀, cond,hc, _,hcond,h⟩ := h
      simp only [Bind.bind, hrole, Option.bind_some, hb₀, hc, hcond]
      split at h
      next idx lo hi step x y reg off val mask rest hx =>
        simp only [Option.bind_eq_some_iff, pure, Option.some.injEq] at h
        obtain ⟨_,hreg,p,hp,a,ha,z,hz,k,hs,_,hb,r,hr,v,hv,o,ho,m,hm,rfl⟩ := h
        have key : reg.name = "output" := by
          by_contra bad
          simp [bad, guard] at hreg
        have range : a.data PUnit.unit = 0 ∧ z.data PUnit.unit = 1 ∧ k.data PUnit.unit = 1 := by
          by_contra bad
          simp [guard, and_assoc, bad] at hb
        rw [← List.reverse_reverse main, hx, List.reverse_cons, stepStmts.append_some hp]
        rw [stepStmts, stepForRangeIntAux.forRangeInt_unfold, ha]
        simp only [Option.bind_some, hz, hs, range.1, range.2.1, range.2.2]
        rw [stepForRangeIntAux.step_lt (by decide) (by decide)]
        rw [show [x, y, _] = [x,y] ++ [_] from rfl, stepStmts.append_some hr]
        rw [stepStmts, stepStmt]
        simp [Bind.bind, hv, hm, ho, stepForRangeIntAux.step_ge, Region.cast, key]
        rfl
      next => contradiction
    next => contradiction
  case _ => contradiction

private theorem tail_masked (t : TileStore) (n : Nat) (bound : n ≤ 2)
    (hm : t.mask.data = active n) :
    (TileShape.allIndices [1024,2]).foldl (write t) t.state =
      first.foldl (write t) t.state := by
  let rowIndices := fun i : Fin 1024 => (TileShape.allIndices [2]).map fun j => (i,j)
  let rest := ((List.finRange 1022).map Fin.succ).map Fin.succ
  have split : TileShape.allIndices [1024,2] = first ++ rest.flatMap rowIndices := by
    rw [TileShape.allIndices_cons, List.finRange_succ, List.finRange_succ, List.map_cons,
      List.flatMap_cons, List.flatMap_cons]
    rfl
  rw [split, List.foldl_append]
  have inactive : ∀ i ∈ rest.flatMap rowIndices, ∀ b, write t b i = b := by
    intro i hi b
    obtain ⟨k,hk,hik⟩ := List.mem_flatMap.mp hi
    obtain ⟨q,_,rfl⟩ := List.mem_map.mp hik
    obtain ⟨u,hu,rfl⟩ := List.mem_map.mp hk
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp hu
    simp [write, hm, active, row_eq]
    intro _
    omega
  clear split
  generalize first.foldl (write t) t.state = b
  generalize rest.flatMap rowIndices = xs at *
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    rw [List.foldl_cons, inactive i (by simp)]
    exact ih fun j hj => inactive j (by simp [hj])

private theorem evaluated (d s : Fin 2) (recv out : Nat → MemCell) :
    (work d s recv out).map summary = some (active (two.count s d), expect d s recv out) := by
  rewrite [work_eq]
  fin_cases d <;> fin_cases s <;> copy_kernel_rfl

/-- All four actual copy CTAs, with arbitrary receive data and old output.
The result gives the whole memory function, including all masked lanes. -/
theorem exact_cta (d s : Fin 2) (recv out : Nat → MemCell) :
    copy d s recv out = some (expect d s recv out) := by
  have ev := evaluated d s recv out
  cases h : work d s recv out with
  | none => simp [h] at ev
  | some t =>
    simp only [h, Option.map_some, Option.some.injEq, summary, Prod.mk.injEq] at ev
    have cap : two.count s d ≤ 2 := by simp [two]; split <;> decide
    unfold copy
    rw [execute_of_plan h, tail_masked t _ cap ev.1, ev.2]

/-- Receiver CTA, with the physical copy pid. -/
def launchArgs (d pid : Fin 2) : LaunchArgs where
  agent := .cta ⟨d.val, [pid.val]⟩
  numRanks := 2
  symmetric := isSymm
  waitReading := .eq
  order _ _ := Equiv.refl _
  wholeCta := Bool.true

/-- Execute from the unmodified root cursor. Reject any remaining event or continuation. -/
noncomputable def fromRoot (d pid : Fin 2) (recv out : Nat → MemCell) : Option Memory := do
  let cut ← (root d).start.prepare (launchArgs d pid) (entry d pid recv out)
  guard cut.next.isNone
  return cut.evaluated.state.mem

open private visitWork visitNodes visitNode visitSite Prefix.run lowerSite writeCode noAtomicStmt
  stepPrefixCode stepPrefixStmt Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments

private theorem prepared (d pid : Fin 2) {b : Body} {s : BlockState} {m : Memory}
    (h : execute stepStmts b s = some m)
    (atomicFree : (match b.nodes with
      | [.site _, .branch _ _ [.code init, _, .code main]] =>
        noAtomicStmts init && noAtomicStmts main
      | _ => Bool.false) = Bool.true)
    (whole : b.wholeSimt = Bool.false) :
    (do
      let cut ← b.start.prepare (launchArgs d pid) s
      guard cut.next.isNone
      return cut.evaluated.state.mem) = some m := by
  unfold execute at h
  split at h
  next sel role lane init branch intra main hh =>
    simp only [hh, Bool.and_eq_true] at atomicFree
    split at h
    next key hk =>
      simp only [Bind.bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
      obtain ⟨_,hrole,b₀,hb₀,cond,hc,_,hcond,y,hy,rfl⟩ := h
      have he : key = role := by by_contra bad; simp [guard, bad] at hrole
      subst key
      have hn : cond.data PUnit.unit = Bool.false := by
        by_contra bad
        simp [guard, bad] at hcond
      have hd : d.val < 2 := d.isLt
      simp only [Body.start, Cursor.prepare, hh, whole, launchArgs, Agent.cta?, Agent.rankOf,
        Option.isSome_some, hd, decide_true, Bool.and_true, Bool.not_false,
        Bool.true_or, guard_true, Cursor.enter, visitWork, visitNode, visitNodes, visitSite,
        lowerSite, hk, writeCode, Prefix.run, noAtomicStmts, noAtomicStmt, Bind.bind, pure,
        Option.bind_some, Option.map_some, stepPrefixCode_eq, atomicFree.1, atomicFree.2]
      have assign : stepStmts [.assign .bool [] role (.constBool Bool.false)] s =
          some (s.setReg role .bool [] (Tile.scalar Bool.false)) := by
        simp [stepStmts, stepStmt, evalOp]
      have read : (s.setReg role .bool [] (Tile.scalar Bool.false)).regs .bool [] role =
          some (Tile.scalar Bool.false) := by simp [BlockState.setReg]
      simp only [assign, Option.bind_some, read, hb₀, hc, hn, hy,
        show (Tile.scalar (dtype := .bool) Bool.false).data PUnit.unit = Bool.false by rfl,
        Bool.false_eq_true, ↓reduceIte]
      rfl
    next => contradiction
  next => contradiction

/-- All four CTAs reach the end of the real frontend in one prepare call. -/
theorem cursor (d pid : Fin 2) (recv out : Nat → MemCell) :
    fromRoot d pid recv out = some (expect d pid recv out) := by
  apply prepared d pid (b := root d) (s := entry d pid recv out) (exact_cta d pid recv out)
  · fin_cases d <;> rfl
  · fin_cases d <;> rfl

/-- Either serial order of the two CTA programs over one rank's actual output.
The first result supplies every old output cell of the second CTA. The proof
is about block evaluation, without an S4 scheduler or a new stream premise. -/
noncomputable def grid (d lead : Fin 2) (recv out : Nat → MemCell) : Option (Nat → MemCell) := do
  let a ← fromRoot d lead recv out
  let b ← fromRoot d (1 - lead) recv (a "output")
  return b "output"

def result (d lead : Fin 2) (recv out : Nat → MemCell) : Nat → MemCell :=
  expect d (1 - lead) recv (expect d lead recv out "output") "output"

theorem grid_eq (d lead : Fin 2) (recv out : Nat → MemCell) :
    grid d lead recv out = some (result d lead recv out) := by
  simp only [grid, cursor, Bind.bind, Option.bind_some]
  rfl

theorem hit (d lead s : Fin 2) (recv out : Nat → MemCell)
    (i : Nat) (hi : i < two.count s d) (j : Fin 2) :
    result d lead recv out ((two.recvOffset d s + i) * 2 + j.val) =
      copied (recv ((s.val * 2 + i) * 2 + j.val)) := by
  have cap : i < 2 := by
    simp only [two] at hi
    split at hi <;> omega
  interval_cases i <;> fin_cases d <;> fin_cases lead <;> fin_cases s <;> fin_cases j <;>
    first | rfl | exact False.elim ((by decide : ¬ (1 < 1)) hi)

theorem frame (d lead : Fin 2) (recv out : Nat → MemCell) (k : Nat) (hk : 6 ≤ k) :
    result d lead recv out k = out k := by
  have ne : ∀ i : Nat, i < 6 → k ≠ i := by omega
  fin_cases d <;> fin_cases lead <;>
    simp [result, expect, put, entry, two, Params.recvOffset, prefixSum,
      ne 0 (by decide), ne 1 (by decide), ne 2 (by decide), ne 3 (by decide),
      ne 4 (by decide), ne 5 (by decide)]

/-- The BF16 observation agrees even for a bottom or non-BF16 input cell.
The algorithm layer stores a finite fallback. No bitwise claim on those cells. -/
theorem copied_read (x : MemCell) :
    ((copied x).readAs .bf16).join.getD 0 = (x.readAs .bf16).join.getD 0 := by
  unfold copied
  cases x.readAs .bf16 with
  | none => rfl
  | some value => cases value <;> rfl

/-- Compare with the signed aggregate segment at every cell in its write set. -/
theorem agrees (m : DistState) (d lead s : Fin 2)
    (i : Nat) (hi : i < two.count s d) (j : Fin 2) :
    let k := (two.recvOffset d s + i) * 2 + j.val
    (grid d lead (fun n => m.cell (recvAddr d n)) (fun n => m.cell (outAddr d n))).map
      (fun out => out k) =
    ((two.copyAllSeg d "output").run m).map (fun f => copied (f.cell (outAddr d k))) := by
  dsimp only [Params.copyAllSeg, Option.map_some]
  rw [grid_eq, Option.map_some, hit d lead s _ _ i hi j]
  exact congrArg (fun x => some (copied x))
    (two.copyAllState_cell_hit (by decide) d plainRegion_output m s i hi j j.isLt).symm

/-- Every finite BF16 payload agrees as a typed cell, with no fallback. -/
theorem agrees_finite (m : DistState) (d lead s : Fin 2)
    (i : Nat) (hi : i < two.count s d) (j : Fin 2) (v : ℝ)
    (finite : m.cell (recvAddr d ((s.val * 2 + i) * 2 + j.val)) = .of .bf16 (some v)) :
    let k := (two.recvOffset d s + i) * 2 + j.val
    (grid d lead (fun n => m.cell (recvAddr d n)) (fun n => m.cell (outAddr d n))).map
      (fun out => out k) =
    ((two.copyAllSeg d "output").run m).map (fun f => f.cell (outAddr d k)) := by
  dsimp only [Params.copyAllSeg, Option.map_some]
  rw [grid_eq, Option.map_some, hit d lead s _ _ i hi j]
  refine congrArg some (Eq.trans ?_
    (two.copyAllState_cell_hit (by decide) d plainRegion_output m s i hi j j.isLt).symm)
  rw [finite]
  exact finite.symm

/-- Compose the actual grid with any slotted S7 result, allowing either CTA
order independently on each receiver. The inputs are the pre-copy snapshot
and both split vectors from Sender.two. -/
theorem compact (m : DistState) (send : RankTensor 2 (Nat × Fin 2)) (lead : Fin 2 → Fin 2)
    (slots : AllToAllV two.slottedLayout send (tensor m "recv_buf")) :
    ∃ out : Fin 2 → Nat → MemCell,
      (∀ d : Fin 2, grid d (lead d) (fun n => m.cell (recvAddr d n))
        (fun n => m.cell (outAddr d n)) = some (out d)) ∧
      AllToAllV two.compactLayout send
        (fun d pos => ((out d (pos.1 * 2 + pos.2.val)).readAs .bf16).join.getD 0) ∧
      ∀ d : Fin 2, ∀ k ≥ 6, out d k = m.cell (outAddr d k) := by
  refine ⟨fun d => result d (lead d) (fun n => m.cell (recvAddr d n))
    (fun n => m.cell (outAddr d n)), fun d => grid_eq .., ?_, fun d k hk => frame _ _ _ _ k hk⟩
  intro s d i hi j
  dsimp only [Params.compactLayout]
  rw [hit d (lead d) s _ _ i hi j, copied_read]
  exact slots s d i hi j

#axiomsClean exact_cta
#axiomsClean cursor
#axiomsClean grid_eq
#axiomsClean hit
#axiomsClean frame
#axiomsClean copied_read
#axiomsClean agrees
#axiomsClean agrees_finite
#axiomsClean compact
#print_trust_assumptions exact_cta
#print_trust_assumptions cursor
#print_trust_assumptions grid_eq
#print_trust_assumptions hit
#print_trust_assumptions frame
#print_trust_assumptions copied_read
#print_trust_assumptions agrees_finite
#print_trust_assumptions agrees
#print_trust_assumptions compact

end VeriTile.Bench.MoeAllToAllSingle2D.CopyGrid
