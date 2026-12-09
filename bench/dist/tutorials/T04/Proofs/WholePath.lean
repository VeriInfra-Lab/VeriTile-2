-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: run the signed cursor over the complete compiled b1 body of every CTA of the two-rank grid.
import bench.dist.tutorials.T04.Proofs.WholeLaunch
import bench.dist.tutorials.T04.Proofs.RepairedSource

/-! Per-CTA source path of the whole lowered K6 launch (#1373, step 2), first part.

This part supplies the pieces the path proof is built from; it does not yet prove the path.
- `entry`: the entry block state of CTA `q` at `W = 2`, over any block state, with the
  launch registers, the PIDs and the cumsum and return-offset cells of its route.
- The store fold over tile indices (`fold_mem`, `fold_hit`, `fold_frame`, `fold_fields`):
  a masked typed store over any index list leaves each cell with the value of the last
  active index aimed at it. This covers the 16 × 128 copy without unrolling it.
- `atMostOne`: a statement evaluator equal to `stepStmt` that keeps the masked copy store
  lazy in memory and takes the zero- and one-iteration cases of the copy loop from the
  signed loop equations (at `BM = 16` and at most 16 rows).
- `stage_exists`: from every entry state with `m_st ≤ 4` and at most four rows, for any
  bank, count, return offset, payload and register file, the first code segment runs.
- `first_cut` (private): the cursor's first preparation is that segment followed by the
  remaining nodes, the form the per-cut path proof starts from.
- `kernel_rfl`: closes `a = b` with `Eq.refl a` and leaves the definitional check to the
  kernel, which evaluates these source runs with symbolic payload, bank and count in
  seconds; the elaborator's own check (`rfl'`) did not finish. -/

namespace VeriTile.Bench.T04.WholePath
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
noncomputable section

/-- Entry block state of CTA `q`: any block state, with the launch registers and PIDs of
`q`, and the cumsum and return-offset cells it reads set to the values of its route. -/
def entry (combine : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState) : BlockState :=
  let pid := q.2.val
  let s : BlockState := { b with
    pids := fun i => if i = 0 then pid else 0
    numPids := fun i => if i = 0 then 2 else 1
    mem := fun r i =>
      if r.name = "sum" ∧ i = pid then .of .int mst
      else if r.name = "sum" ∧ i = pid + 1 then .of .int (mst + rows)
      else if combine ∧ r.name = "recv" ∧ i = pid then .of .int recv
      else b.mem r i }
  ((s.setReg "rank" .int [] (Tile.scalar q.1.val)).setReg "act_pos" .int [] (Tile.scalar bank)).setReg
    "call_count" .int [] (Tile.scalar count)

/-! ### Store fold over tile indices -/

/-- The cell a typed store writes, independent of the state it writes into. -/
def stored (d : TileDType) (v : TileCarrier d) : MemCell :=
  ((default : BlockState).writeMemTyped d ⟨""⟩ 0 v).mem ⟨""⟩ 0

theorem writeMemTyped_mem (s : BlockState) (d : TileDType) (region : RegionName) (offset : Nat)
    (v : TileCarrier d) (r : RegionName) (o : Nat) :
    (s.writeMemTyped d region offset v).mem r o = if r = region ∧ o = offset then stored d v else s.mem r o := by
  cases d <;> rfl

/-- A masked store over any list of tile indices leaves each cell with the value of the last
active index aimed at it, and unchanged when no active index is aimed at it. -/
theorem fold_mem {ι : Type} (xs : List ι) (s : BlockState) (on : ι → Bool) (d : TileDType)
    (addr : ι → RegionName × Nat) (v : ι → TileCarrier d) (r : RegionName) (o : Nat) :
    (xs.foldl (fun b i => if on i then b.writeMemTyped d (addr i).1 (addr i).2 (v i) else b) s).mem r o =
      match (xs.filter (fun i => on i && decide (addr i = (r,o)))).getLast? with
      | some i => stored d (v i)
      | none => s.mem r o := by
  induction xs using List.reverseRecOn with
  | nil => rfl
  | append_singleton xs i ih =>
    rw [List.foldl_append, List.foldl_cons, List.foldl_nil, List.filter_append]
    by_cases hon : on i = Bool.true
    · rw [if_pos hon, writeMemTyped_mem]
      by_cases hit : addr i = (r,o)
      · have at_ : r = (addr i).1 ∧ o = (addr i).2 := by rw [hit]; exact ⟨rfl,rfl⟩
        have one : [i].filter (fun j => on j && decide (addr j = (r,o))) = [i] := by
          simp only [List.filter_cons, List.filter_nil, hon, hit, decide_true, Bool.and_self, ite_true]
        rw [if_pos at_, one, List.getLast?_append, List.getLast?_singleton, Option.some_or]
      · have at_ : ¬ (r = (addr i).1 ∧ o = (addr i).2) := fun ⟨a,b⟩ => hit (by rw [a,b])
        have none_ : [i].filter (fun j => on j && decide (addr j = (r,o))) = [] := by
          simp only [List.filter_cons, List.filter_nil, hon, hit, decide_false, Bool.and_false]; rfl
        rw [if_neg at_, none_, List.append_nil, ih]
    · have none_ : [i].filter (fun j => on j && decide (addr j = (r,o))) = [] := by
        simp only [List.filter_cons, List.filter_nil, Bool.eq_false_iff.mpr hon, Bool.false_and]; rfl
      rw [if_neg hon, none_, List.append_nil, ih]

/-- The same fold where active indices aim at distinct cells: a hit cell holds its index's value. -/
theorem fold_hit {ι : Type} (xs : List ι) (s : BlockState) (on : ι → Bool) (d : TileDType)
    (addr : ι → RegionName × Nat) (v : ι → TileCarrier d) (i : ι) (mem : i ∈ xs) (active : on i = Bool.true)
    (apart : ∀ j ∈ xs, on j = Bool.true → addr j = addr i → j = i) :
    (xs.foldl (fun b i => if on i then b.writeMemTyped d (addr i).1 (addr i).2 (v i) else b) s).mem
      (addr i).1 (addr i).2 = stored d (v i) := by
  rw [fold_mem]
  have only : ∀ j ∈ xs.filter (fun j => on j && decide (addr j = ((addr i).1,(addr i).2))), j = i := by
    intro j hj
    simp only [List.mem_filter, Bool.and_eq_true, decide_eq_true_eq] at hj
    exact apart j hj.1 hj.2.1 hj.2.2
  have inside : i ∈ xs.filter (fun j => on j && decide (addr j = ((addr i).1,(addr i).2))) := by
    simp [mem, active]
  cases last : (xs.filter (fun j => on j && decide (addr j = ((addr i).1,(addr i).2)))).getLast? with
  | none => exact absurd (List.getLast?_eq_none_iff.mp last) (List.ne_nil_of_mem inside)
  | some j => rw [only j (List.mem_of_getLast? last)]

/-- The same fold leaves a cell no active index aims at unchanged. -/
theorem fold_frame {ι : Type} (xs : List ι) (s : BlockState) (on : ι → Bool) (d : TileDType)
    (addr : ι → RegionName × Nat) (v : ι → TileCarrier d) (r : RegionName) (o : Nat)
    (miss : ∀ j ∈ xs, on j = Bool.true → addr j ≠ (r,o)) :
    (xs.foldl (fun b i => if on i then b.writeMemTyped d (addr i).1 (addr i).2 (v i) else b) s).mem r o =
      s.mem r o := by
  rw [fold_mem]
  have empty : xs.filter (fun j => on j && decide (addr j = (r,o))) = [] := by
    rw [List.filter_eq_nil_iff]
    intro j hj h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    exact miss j hj h.1 h.2
  rw [empty]; rfl

open private flatStep flatStep_eq flatRun flatRun_eq from bench.dist.tutorials.T04.Proofs.RepairedSource
open private stepPrefixStmt stepPrefixStmt_eq stepPrefixCode from VeriTile.Dist.Frontend.TritonDist.Segments

/-- A masked store changes only memory. -/
theorem fold_fields {ι : Type} (xs : List ι) (s : BlockState) (on : ι → Bool) (d : TileDType)
    (addr : ι → RegionName × Nat) (v : ι → TileCarrier d) :
    { s with mem := (xs.foldl (fun b i => if on i then b.writeMemTyped d (addr i).1 (addr i).2 (v i) else b) s).mem } =
      xs.foldl (fun b i => if on i then b.writeMemTyped d (addr i).1 (addr i).2 (v i) else b) s := by
  induction xs generalizing s with
  | nil => rfl
  | cons i xs ih =>
    rw [List.foldl_cons, ← ih]
    split <;> [cases d; rfl] <;> rfl

/-- `flatStep` with the masked pointer store kept lazy in memory, so that evaluating the
registers after the 16 × 128 copy does not evaluate the store. -/
private noncomputable def lazyStep : Stmt → BlockState → Option BlockState
 | .store d sh (.ptr ptr) input (.mask mask),s => do
   let v ← evalOp input s
   let m ← (evalOp mask s).map (fun ms i => ms.data i)
   let a ← evalOp ptr s
   return { s with mem := (sh.allIndices.foldl (fun b i =>
     if m i then b.writeMemTyped d (a.data i).1 (a.data i).2 (v.data i) else b) s).mem }
 | st,s => flatStep st s

private theorem lazyStep_eq (st : Stmt) (s : BlockState) : lazyStep st s = stepStmt st s := by
  rw [← flatStep_eq]
  unfold lazyStep
  split
  next d sh ptr input mask =>
    unfold flatStep
    simp only [fold_fields]
  next => rfl

/-- The copy loop of K6 at `BM = 16` and at most four rows runs zero or one iteration. Use
the signed loop equations for these two cases and upstream execution otherwise. -/
private noncomputable def atMostOne : Stmt → BlockState → Option BlockState
 | .forRangeInt i a b u stmts,s => do
   let a' ← evalOp a s
   let b' ← evalOp b s
   let u' ← evalOp u s
   let start := a'.data PUnit.unit
   let stop := b'.data PUnit.unit
   let stride := u'.data PUnit.unit
   if stride ≠ 0 ∧ stop ≤ start then some s
   else if stride ≠ 0 ∧ start < stop ∧ stop ≤ start + stride then
     flatRun lazyStep stmts (s.setReg i .int [] (Tile.scalar start))
   else stepForRangeIntAux i start stop stride stmts s
 | st,s => lazyStep st s

private theorem atMostOne_eq (st : Stmt) (s : BlockState) : atMostOne st s = stepStmt st s := by
  unfold atMostOne
  split
  next i a b u stmts =>
    rw [stepForRangeIntAux.forRangeInt_unfold]
    cases aa : evalOp a s <;> simp; rename_i aa'
    cases bb : evalOp b s <;> simp; rename_i bb'
    cases uu : evalOp u s <;> simp; rename_i uu'
    split
    next none => rw [stepForRangeIntAux.step_ge none.1 none.2]
    next =>
      split
      next one =>
        obtain ⟨nz,before,beyond⟩ := one
        rw [stepForRangeIntAux.step_lt nz before,flatRun_eq lazyStep_eq]
        cases stepStmts _ _ <;> simp [stepForRangeIntAux.step_ge nz beyond]
      next => rfl
  next => exact lazyStep_eq _ _

/-- Walk `n` source cuts from a cursor and block state, returning each cut's singleton
event. The last cursor is not prepared. -/
private noncomputable def walk (cfg : LaunchArgs) : Nat → Cursor → BlockState → Option (List SiteEvent)
 | 0,_,_ => some []
 | n+1,k,s => do
   let c ← k.prepare cfg s
   let (g,k') ← c.next
   guard (g.tail.isEmpty && g.readLane.isNone)
   return g.head :: (← walk cfg n (k'.resume g []) c.evaluated.state)

private def firstCode (k : Body) : List Stmt := match k.nodes with | .code ss :: _ => ss | _ => []

open Lean Elab Tactic Meta in
/-- Close `a = b` with `Eq.refl a` and leave the definitional check to the kernel. The
elaborator's own check unfolds these source runs far more slowly than the kernel. -/
elab "kernel_rfl" : tactic => liftMetaTactic fun g => do
  let some (_, a, _) := (← whnfR (← g.getType)).eq? | throwError "kernel_rfl: not an equality"
  g.assign (← mkEqRefl a)
  return []

/-- The first code segment of CTA `q`: local prologue, header staging and copy loop. -/
private def code (c : Bool) := firstCode (WholeLaunch.body c 2)

/-- The first code segment runs from every entry state with at most four rows starting at
row four or below, for any bank, count, return offset, payload and register file. -/
theorem stage_exists (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    (flatRun atMostOne (code c) (entry c q bank count mst rows recv b)).isSome = Bool.true := by
  obtain ⟨⟨s,hs⟩,⟨p,hp⟩⟩ := q
  interval_cases s <;> interval_cases p <;> interval_cases mst <;> interval_cases rows <;> cases c <;>
    kernel_rfl

open private Prefix.run visitWork visitNodes visitNode from VeriTile.Dist.Frontend.TritonDist.Segments
private noncomputable def tailCut (c : Bool) (q : Route 2) (s : BlockState) :=
  visitWork (WholeLaunch.args q) [.code ((WholeLaunch.body c 2).nodes.drop 1)] ⟨s,code c⟩
    { (WholeLaunch.body c 2).start with work := [], returned := none }

/-- The first cut of CTA `q` is the first code segment followed by the remaining nodes. -/
private theorem first_cut (c : Bool) (q : Route 2) (e s : BlockState)
    (ok : flatRun atMostOne (code c) e = some s) :
    (WholeLaunch.body c 2).start.prepare (WholeLaunch.args q) e = tailCut c q s := by
  have nodes : (WholeLaunch.body c 2).nodes = .code (code c) :: (WholeLaunch.body c 2).nodes.drop 1 := by
    cases c <;> kernel_rfl
  have simt : (WholeLaunch.body c 2).start.wholeSimt = Bool.false := by cases c <;> kernel_rfl
  have valid : ((WholeLaunch.args q).agent.cta?.isSome &&
      decide ((WholeLaunch.args q).agent.rankOf < (WholeLaunch.args q).numRanks)) = Bool.true := by
    obtain ⟨⟨s,hs⟩,⟨p,hp⟩⟩ := q
    interval_cases s <;> interval_cases p <;> kernel_rfl
  have clean : noAtomicStmts (code c) = Bool.true := by cases c <;> kernel_rfl
  have enter : (WholeLaunch.body c 2).start.enter e = some e := by cases c <;> rfl
  have steps : stepStmts (code c) e = some s := by rw [←flatRun_eq atMostOne_eq]; exact ok
  have first : Prefix.run ⟨e,[]⟩ (code c) = some ⟨s,code c⟩ := by
    simp [Prefix.run,clean,stepPrefixCode_eq,steps]
  unfold Cursor.prepare
  simp only [simt,Bool.not_false,Bool.true_or,Bool.and_true,enter,valid,guard,ite_true,bind,pure,Option.bind_some]
  have work : (WholeLaunch.body c 2).start.work = [.code (.code (code c) :: (WholeLaunch.body c 2).nodes.drop 1)] :=
    congrArg (fun ns => [Work.code ns]) nodes
  conv => lhs; rw [work]
  simp only [visitWork,visitNodes,visitNode,first,bind,pure,Option.bind_some,tailCut,simt]

#axiomsClean writeMemTyped_mem
#axiomsClean fold_mem
#axiomsClean fold_hit
#axiomsClean fold_frame
#axiomsClean fold_fields
#axiomsClean stage_exists
end
end VeriTile.Bench.T04.WholePath
