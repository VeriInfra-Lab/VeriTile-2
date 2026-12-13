-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: run the signed cursor over the complete compiled b1 body of every CTA of the two-rank grid.
import bench.dist.tutorials.T04.Proofs.WholeLaunch
import bench.dist.tutorials.T04.Proofs.RepairedSource

/-! Per-CTA source path of the whole lowered K6 launch (#1373, step 2).

Pieces of the path proof:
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
- `kernel_rfl`: closes `a = b` with `Eq.refl a` and leaves the definitional check to the
  kernel, which evaluates these source runs with symbolic payload, bank and count in
  seconds; the elaborator's own check (`rfl'`) did not finish.

The path itself (`walkTo`, one singleton event per cut; `walkSrc`, the staging cut and
then cuts whose code is register-only, checked by `registerStmt` with `register_foot`):
- `source_path`: from every such entry state with a count below `2^64`, the signed cursor
  emits exactly `sourceEvents` (the entry barrier, the data put, the dispatch header put,
  the fence, the exit barrier, the elected `SET` and `EQ`) and then finishes. Every cut
  after the first runs register-only code. The cuts up
  to the exit barrier are kernel-checked in all 200 cases. The `SET` and `EQ` cuts go
  through `lowerShmem` and `nvSignalOperand` by `simp`, because the kernel cannot decide
  the 64-bit range check for a symbolic count.
- `source_emissions`, `source_plan`: with the tier-A cumsum inputs (`mstOf`, `rowsOf`,
  `recvOf`), the emissions are exactly `GridCompleted.Params.ctaCode` at the launch
  geometry without the quiet: the data put is `Params.dataTx`, the header put
  `Params.headerTx`, the `SET` and `EQ` are `GridSignals.notify`/`waitFor`. `FitsCapacity`
  gives the bounds `m_st ≤ 4` and rows `≤ 4`.

`WholeView` lifts this walk to the distributed state. The staging segment's footprint and
staged memory are in `WholeStage` and `WholeStageCopy`; the staged initial state is in
`WholeInit`. -/

namespace VeriTile.Bench.T04.WholePath
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open GridCompleted (Params)
open HostLayout (before rows)
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
-- Check the four routes separately so the kernel can release each reduction cache.
set_option Elab.async false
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

private def StageRuns (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState) : Prop :=
    (flatRun atMostOne (code c) (entry c q bank count mst rows recv b)).isSome = Bool.true

private theorem stage_exists_00 (c : Bool) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    StageRuns c ((⟨0, by decide⟩, ⟨0, by decide⟩) : Route 2) bank count mst rows recv b := by
  unfold StageRuns
  interval_cases mst <;> interval_cases rows <;> cases c <;>
    kernel_rfl

private theorem stage_exists_01 (c : Bool) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    StageRuns c ((⟨0, by decide⟩, ⟨1, by decide⟩) : Route 2) bank count mst rows recv b := by
  unfold StageRuns
  interval_cases mst <;> interval_cases rows <;> cases c <;>
    kernel_rfl

private theorem stage_exists_10 (c : Bool) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    StageRuns c ((⟨1, by decide⟩, ⟨0, by decide⟩) : Route 2) bank count mst rows recv b := by
  unfold StageRuns
  interval_cases mst <;> interval_cases rows <;> cases c <;>
    kernel_rfl

private theorem stage_exists_11 (c : Bool) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    StageRuns c ((⟨1, by decide⟩, ⟨1, by decide⟩) : Route 2) bank count mst rows recv b := by
  unfold StageRuns
  interval_cases mst <;> interval_cases rows <;> cases c <;>
    kernel_rfl

/-- The first code segment runs from every entry state with at most four rows starting at
row four or below, for any bank, count, return offset, payload and register file. -/
theorem stage_exists (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    (flatRun atMostOne (code c) (entry c q bank count mst rows recv b)).isSome = Bool.true := by
  obtain ⟨⟨s,hs⟩,⟨p,hp⟩⟩ := q
  interval_cases s <;> interval_cases p
  · exact stage_exists_00 c bank count mst rows recv b hm hr
  · exact stage_exists_01 c bank count mst rows recv b hm hr
  · exact stage_exists_10 c bank count mst rows recv b hm hr
  · exact stage_exists_11 c bank count mst rows recv b hm hr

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


open private lowerSite lowerShmem nvSignalOperand readOperand CallSite.operandType visitSite
  from VeriTile.Dist.Frontend.TritonDist.Segments

/-! ### Register-only code

The check and its lemma follow the T01 prologue check (`T01/Proofs/Execution.lean`). -/

/-- Operands that read only registers, program ids and constants. Any other operand fails
the check. -/
def registerOp : Op d sh → Bool
  | .constNat _ | .constInt _ | .ref .. | .programId _ | .ptrBase _ | .arange _ => Bool.true
  | .full _ a | .castNatToInt a | .castIntToNat a => registerOp a
  | .ptrAdd _ a b | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .floorDiv _ _ a b | .lt _ _ a b | .mod _ _ a b => registerOp a && registerOp b
  | .where c a b => registerOp c && registerOp a && registerOp b
  | _ => Bool.false

theorem registerOp_reads (o : Op d sh) (h : registerOp o = Bool.true) (s : BlockState) :
    opReads o s = ∅ := by
  fun_induction registerOp <;> simp_all [opReads]

/-- Register assignments whose operand passes `registerOp`. -/
def registerStmt : Stmt → Bool
  | .assign _ _ _ op => registerOp op
  | _ => Bool.false

/-- Register-only code reads and writes no memory cell, from any block state. -/
theorem register_foot (code : List Stmt) (h : code.all registerStmt = Bool.true) :
    ∀ s, stmtsFoot code s = (∅, ∅) := by
  induction code with
  | nil => intro s; rw [stmtsFoot]
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    intro s
    have first : stmtFoot st s = (∅, ∅) := by
      cases st <;> simp_all [registerStmt, stmtFoot, registerOp_reads]
    rw [stmtsFoot, first]
    cases stepStmt st s <;> simp [ih h.2, Foot.seq]

/-! ### The source path, cut by cut -/

/-- Walk `n` source cuts from a cursor and block state. Each cut must be one singleton
event with no read lane, and with `free` its code must be register-only. Returns the
events, the resumed cursor and the block state before the next preparation. -/
def walkTo (cfg : LaunchArgs) (free : Bool) : Nat → Cursor → BlockState →
    Option (List SiteEvent × Cursor × BlockState)
 | 0,k,s => some ([],k,s)
 | n+1,k,s => do
   let c ← k.prepare cfg s
   let (g,k') ← c.next
   guard (g.tail.isEmpty && g.readLane.isNone && (!free || c.evaluated.code.all registerStmt))
   let (es,k'',s'') ← walkTo cfg free n (k'.resume g []) c.evaluated.state
   return (g.head :: es, k'', s'')

/-- The source walk: the staging cut, then `n` register-only cuts. -/
def walkSrc (cfg : LaunchArgs) (n : Nat) (k : Cursor) (s : BlockState) :
    Option (List SiteEvent × Cursor × BlockState) :=
  (walkTo cfg Bool.false (0 + 1) k s).bind fun r =>
    (walkTo cfg Bool.true n r.2.1 r.2.2).map fun r' => (r.1 ++ r'.1, r'.2)

theorem walkTo_add (cfg : LaunchArgs) (free : Bool) (m n : Nat) : ∀ k s, walkTo cfg free (m + n) k s =
    (walkTo cfg free m k s).bind fun r => (walkTo cfg free n r.2.1 r.2.2).map fun r' => (r.1 ++ r'.1, r'.2) := by
  induction m with
  | zero =>
    intro k s
    rw [Nat.zero_add]
    simp only [walkTo, Option.bind_some]
    cases walkTo cfg free n k s <;> rfl
  | succ m ih =>
    intro k s
    rw [Nat.succ_add, walkTo, walkTo]
    cases k.prepare cfg s with
    | none => rfl
    | some c =>
      simp only [bind, Option.bind_some]
      cases c.next with
      | none => rfl
      | some gk =>
        obtain ⟨g,k'⟩ := gk
        simp only [Option.bind_some]
        cases (g.tail.isEmpty && g.readLane.isNone && (!free || c.evaluated.code.all registerStmt)) <;>
          simp [guard, ih, Option.bind_assoc]
        cases walkTo cfg free m (k'.resume g []) c.evaluated.state <;> simp
        cases walkTo cfg free n _ _ <;> simp

theorem walkSrc_add (cfg : LaunchArgs) (m n : Nat) (k : Cursor) (s : BlockState) : walkSrc cfg (m + n) k s =
    (walkSrc cfg m k s).bind fun r => (walkTo cfg Bool.true n r.2.1 r.2.2).map fun r' => (r.1 ++ r'.1, r'.2) := by
  unfold walkSrc
  cases walkTo cfg Bool.false (0 + 1) k s with
  | none => rfl
  | some r =>
    simp only [Option.bind_some, walkTo_add]
    cases walkTo cfg Bool.true m r.2.1 r.2.2 with
    | none => rfl
    | some r' =>
      simp only [Option.bind_some, Option.map_some]
      cases walkTo cfg Bool.true n r'.2.1 r'.2.2 <;> simp

/-- A cut's event, with no store. -/
def ev (e : Event) : SiteEvent := .mk e none

/-- The data put of CTA `q`, with each address in the IR's own arithmetic. -/
def dataIR (combine : Bool) (q : Route 2) (bank mst rows recv : Nat) : Transfer :=
  let src := if combine then 0 + ((bank:Int)*2*4*128 + ((q.2.val*4*128 : Nat) : Int)).toNat + 0 else mst*128
  let dst := if combine then 0 + ((recv:Int)*128).toNat + 0 else 0 + ((bank:Int)*2*4*128 + (q.1.val:Int)*4*128).toNat + 0
  ⟨RoutedLaunch.cells q.1.val "src" src (rows*128), RoutedLaunch.cells q.2.val "dst" dst (rows*128), Bool.true,
   some ⟨.delivered (Delivered.owner q),.add,1,.shmem .release⟩⟩

/-- The dispatch header put of CTA `q`, in the IR's own arithmetic. -/
def headerIR (q : Route 2) (bank : Nat) : Transfer :=
  ⟨RoutedLaunch.cells q.1.val "splits_src" (q.2.val*2) 2,
   RoutedLaunch.cells q.2.val "splits_dst" (0 + ((bank:Int)*4 + (q.1.val:Int)*2).toNat + 0) 2, Bool.true,
   some ⟨.delivered (Delivered.owner q),.add,1,.shmem .release⟩⟩

/-- The two events of the `n`-th CTA barrier of CTA `q`. -/
def barrierEvents (q : Route 2) (n : Nat) : List SiteEvent :=
  [ev (GridCompleted.Params.arrive q).event, ev (GridCompleted.Params.atPhase q n).event]

/-- The events of CTA `q` before its `SET`: the two barriers around the puts and the fence. -/
def beforeSet (combine : Bool) (q : Route 2) (bank mst rows recv : Nat) : List SiteEvent :=
  barrierEvents q 1 ++ [ev (.initiate (dataIR combine q bank mst rows recv))] ++
  (if combine then [] else [ev (.initiate (headerIR q bank))]) ++
  [ev (.fence (.shmem .release))] ++ barrierEvents q 2

/-- The elected `SET` of CTA `q`, in the IR's own arithmetic. -/
def setEvent (q : Route 2) (bank count : Nat) : SiteEvent :=
  .threadZero (GridCompleted.Params.ctaOf q)
    (.bump ⟨.word ⟨.global q.2.val, "flag", 0 + ((bank:Int)*2 + (q.1.val:Int)).toNat + 0⟩, .set, count, .shmem .release⟩)

/-- The elected `EQ` of CTA `q`, in the IR's own arithmetic. -/
def eqEvent (q : Route 2) (bank count : Nat) : SiteEvent :=
  .threadZero (GridCompleted.Params.ctaOf q)
    (.wait (.word ⟨.global q.1.val, "flag", 0 + ((bank:Int)*2 + ((q.2.val:Nat):Int)).toNat⟩) .eq count (.shmem .acquire))

/-- Every event of CTA `q`, in source order. -/
def sourceEvents (combine : Bool) (q : Route 2) (bank count mst rows recv : Nat) : List SiteEvent :=
  beforeSet combine q bank mst rows recv ++ [setEvent q bank count, eqEvent q bank count]

/-- The cursor after the exit barrier: the `SET` and `EQ` code and sites remain. -/
def tailNodes (combine : Bool) : List Node := (WholeLaunch.body combine 2).nodes.drop (if combine then 6 else 8)

def afterBarrier (combine : Bool) : Cursor :=
  { (WholeLaunch.body combine 2).start with
    work := [.code (tailNodes combine)], ctaPhase := 2, deliveredCount := if combine then 1 else 2 }

/-- The cursor after the `EQ`: nothing remains. Its `deliveredCount` counts the unsignalled
puts the CTA issued (#1358): data and header in dispatch, data in combine. -/
def finished (combine : Bool) : Cursor :=
  { work := [.code []], ctaPhase := 2, deliveredCount := if combine then 1 else 2 }

private def tailCode (c : Bool) (i : Nat) : List Stmt := match (tailNodes c)[i]? with
  | some (.code ss) => ss | _ => []
private def tailSite (c : Bool) (i : Nat) : CallSite := match (tailNodes c)[i]? with
  | some (.site s) => s | _ => ⟨0, .shmem .fence, [], none, none, [], none, Bool.false, []⟩
private def tzCall (c : Bool) (i : Nat) : Shmem.Call := match (tailSite c i).call with
  | .shmemThreadZero x => x | _ => .fence
private def setWord (c : Bool) : Lean.Syntax := match tzCall c 1 with | .signalOp w _ _ _ => w | _ => .missing
private def setValue (c : Bool) : Lean.Syntax := match tzCall c 1 with | .signalOp _ v _ _ => v | _ => .missing
private def setPe (c : Bool) : Lean.Syntax := match tzCall c 1 with | .signalOp _ _ p _ => p | _ => .missing
private def eqWord (c : Bool) : Lean.Syntax := match tzCall c 3 with | .signalWait w _ _ => w | _ => .missing
private def eqValue (c : Bool) : Lean.Syntax := match tzCall c 3 with | .signalWait _ v _ => v | _ => .missing
private def setArg (c : Bool) (i : Nat) : RegName :=
  (if c then "__triton_dist_site4_arg" else "__triton_dist_site5_arg") ++ toString i
private def eqArg (c : Bool) (i : Nat) : RegName :=
  (if c then "__triton_dist_site5_arg" else "__triton_dist_site6_arg") ++ toString i

/-- The block state after the `SET` argument code. -/
private def setRegs (c : Bool) (q : Route 2) (bank count : Nat) (s : BlockState) : BlockState :=
  ((s.setReg (setArg c 0) .ptr [] (Tile.scalar (dtype := .ptr)
      (("flag" : RegionName), 0 + ((bank:Int)*2 + (q.1.val:Int)).toNat + 0))).setReg
    (setArg c 1) .int [] (Tile.scalar (dtype := .int) (count : Int))).setReg
    (setArg c 2) .nat [] (Tile.scalar (dtype := .nat) q.2.val)

/-- The block state after the `EQ` argument code. -/
private def eqRegs (c : Bool) (q : Route 2) (bank count : Nat) (s : BlockState) : BlockState :=
  (s.setReg (eqArg c 0) .ptr [] (Tile.scalar (dtype := .ptr)
      (("flag" : RegionName), 0 + ((bank:Int)*2 + ((q.2.val : Nat):Int)).toNat))).setReg
    (eqArg c 1) .int [] (Tile.scalar (dtype := .int) (count : Int))

private theorem tail_nodes (c : Bool) : tailNodes c =
    [.code (tailCode c 0), .site (tailSite c 1), .code (tailCode c 2), .site (tailSite c 3)] := by
  cases c <;> rfl

private theorem nvOperand_toNat {val : Nat} (hval : val < 2^64) :
    (do return (← Frontend.SignalRegion.nvOperand (val : Int)).toNat) = some val := by
  unfold Frontend.SignalRegion.nvOperand
  have h1 : (-(2^63 : Int) ≤ (val : Int) && (val : Int) < 2^64) = Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]; omega
  rw [h1]
  simp only [guard, ite_true, bind, Option.bind_some, pure, BitVec.ofInt_natCast, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt hval]

/-- The frontend's signal-value operand of a register holding `val < 2^64` is `val`.
The kernel cannot decide the range check for a symbolic count, so this step is by `simp`. -/
private theorem nvSignalOperand_int (s : BlockState) (site : CallSite) (syn : Lean.Syntax)
    (name : RegName) {val : Nat} (hval : val < 2^64)
    (htype : CallSite.operandType site syn = some ⟨name, .int, []⟩)
    (hreg : s.regs .int [] name = some (Tile.scalar (val : Int))) :
    nvSignalOperand s site syn = some val := by
  have hro : readOperand s ⟨name, .int, []⟩ 0 = some ⟨.int, (val : Int)⟩ := by
    unfold readOperand; rw [hreg]; rfl
  have hgen (f : Int → Option Nat) :
      (do
        guard ([] : TileShape).isEmpty
        let v ← readOperand s ⟨name, .int, []⟩ 0
        let i : Int ← match v with
          | ⟨.int, i⟩ => some i
          | ⟨.nat, n⟩ => some (Int.ofNat n)
          | _ => none
        f i) = f (val : Int) := by
    rw [hro]; rfl
  unfold nvSignalOperand
  rw [htype]
  exact (hgen (fun i => do return (← Frontend.SignalRegion.nvOperand i).toNat)).trans
    (nvOperand_toNat hval)

/-- The `SET` site lowers through `lowerShmem` to the elected bump on the peer's word. -/
private theorem set_lowered (c : Bool) (q : Route 2) (bank count : Nat) (bound : count < 2^64)
    (pc : Cursor) (s : BlockState) :
    lowerSite (WholeLaunch.args q) pc (setRegs c q bank count s) (tailSite c 1) =
      some (pc, [Work.emit ⟨setEvent q bank count, [], none⟩]) := by
  have call : (tailSite c 1).call = .shmemThreadZero (.signalOp (setWord c) (setValue c) (setPe c) .set) := by
    cases c <;> rfl
  have nv : nvSignalOperand (setRegs c q bank count s) (tailSite c 1) (setValue c) = some count :=
    nvSignalOperand_int _ _ _ (setArg c 1) bound (by cases c <;> rfl) (by cases c <;> kernel_rfl)
  unfold lowerSite
  rw [call]
  simp only [lowerShmem, Shmem.Call.lower, Option.getD_some, nv]
  obtain ⟨⟨x,hx⟩,⟨y,hy⟩⟩ := q
  interval_cases x <;> interval_cases y <;> cases c <;> kernel_rfl

/-- The `EQ` site lowers through `lowerShmem` to the elected wait on the CTA's own word. -/
private theorem eq_lowered (c : Bool) (q : Route 2) (bank count : Nat) (bound : count < 2^64)
    (pc : Cursor) (s : BlockState) :
    lowerSite (WholeLaunch.args q) pc (eqRegs c q bank count s) (tailSite c 3) =
      some (pc, [Work.emit ⟨eqEvent q bank count, [], none⟩]) := by
  have call : (tailSite c 3).call = .shmemThreadZero (.signalWait (eqWord c) (eqValue c) .eq) := by
    cases c <;> rfl
  have nv : nvSignalOperand (eqRegs c q bank count s) (tailSite c 3) (eqValue c) = some count :=
    nvSignalOperand_int _ _ _ (eqArg c 1) bound (by cases c <;> rfl) (by cases c <;> kernel_rfl)
  unfold lowerSite
  rw [call]
  simp only [lowerShmem, Shmem.Call.lower, Option.getD_some, nv]
  obtain ⟨⟨x,hx⟩,⟨y,hy⟩⟩ := q
  interval_cases x <;> interval_cases y <;> cases c <;> kernel_rfl

private theorem valid_agent (q : Route 2) : ((WholeLaunch.args q).agent.cta?.isSome &&
    decide ((WholeLaunch.args q).agent.rankOf < (WholeLaunch.args q).numRanks)) = Bool.true := by
  obtain ⟨⟨s,hs⟩,⟨p,hp⟩⟩ := q
  interval_cases s <;> interval_cases p <;> kernel_rfl

/-- From the exit barrier, the cursor emits the `SET` and then the `EQ`, given the two
argument segments' register effects. -/
private theorem tail_walk (c : Bool) (q : Route 2) (bank count : Nat) (bound : count < 2^64) (S : BlockState)
    (h5 : stepPrefixCode (tailCode c 0) S = some (setRegs c q bank count S))
    (h6 : stepPrefixCode (tailCode c 2) (setRegs c q bank count S) =
      some (eqRegs c q bank count (setRegs c q bank count S))) :
    walkTo (WholeLaunch.args q) Bool.true 2 (afterBarrier c) S =
      some ([setEvent q bank count, eqEvent q bank count], finished c,
        eqRegs c q bank count (setRegs c q bank count S)) := by
  have simt : (WholeLaunch.body c 2).wholeSimt = Bool.false := by cases c <;> rfl
  have na0 : noAtomicStmts (tailCode c 0) = Bool.true := by cases c <;> rfl
  have na2 : noAtomicStmts (tailCode c 2) = Bool.true := by cases c <;> rfl
  have r0 : (tailCode c 0).all registerStmt = Bool.true := by cases c <;> rfl
  have r2 : (tailCode c 2).all registerStmt = Bool.true := by cases c <;> rfl
  simp only [walkTo, r0, r2, Bool.not_true, Bool.false_or, Cursor.prepare, afterBarrier, Body.start, simt, tail_nodes, Bool.not_false, Bool.true_or,
    valid_agent, guard, ite_true, Cursor.enter, bind, pure, Option.bind_some, visitWork, visitNodes, visitNode,
    Prefix.run, na0, na2, h5, set_lowered c q bank count bound, visitSite, Cursor.resume, List.isEmpty_nil,
    Option.isNone_none, Bool.and_self, List.nil_append, List.append_nil, h6, eq_lowered c q bank count bound,
    finished]

/-- After the `EQ`, preparation finds no further event and runs no code. -/
theorem finished_prepare (c : Bool) (q : Route 2) (s : BlockState) :
    (finished c).prepare (WholeLaunch.args q) s = some ⟨⟨s, []⟩, none⟩ := by
  simp only [Cursor.prepare, finished, valid_agent, Bool.not_false, Bool.true_or, guard,
    ite_true, Cursor.enter, bind, pure, Option.bind_some, visitWork, visitNodes, Bool.and_self]

private theorem exists_get {α β : Type} {x : Option (α × β × BlockState)} {a : α} {k : β}
    (P : BlockState → Prop) (h : x.isSome = Bool.true) (eq : x = some (a, k, (x.get h).2.2))
    (p : P (x.get h).2.2) : ∃ S, x = some (a, k, S) ∧ P S := ⟨_, eq, p⟩

private def CutsRun (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState) : Prop :=
    ∃ S, walkSrc (WholeLaunch.args q) (if c then 5 else 6) (WholeLaunch.body c 2).start
        (entry c q bank count mst rows recv b) = some (beforeSet c q bank mst rows recv, afterBarrier c, S) ∧
      (stepPrefixCode (tailCode c 0) S = some (setRegs c q bank count S) ∧
       stepPrefixCode (tailCode c 2) (setRegs c q bank count S) =
         some (eqRegs c q bank count (setRegs c q bank count S)))

private theorem before_cuts_00 (c : Bool) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    CutsRun c ((⟨0, by decide⟩, ⟨0, by decide⟩) : Route 2) bank count mst rows recv b := by
  unfold CutsRun
  have ok := stage_exists c ((⟨0, by decide⟩, ⟨0, by decide⟩) : Route 2) bank count mst rows recv b hm hr
  rw [walkSrc, walkTo.eq_2, first_cut c ((⟨0, by decide⟩, ⟨0, by decide⟩) : Route 2) _ _ (Option.some_get ok).symm]
  interval_cases mst <;> interval_cases rows <;> cases c <;>
    exact exists_get _ (by kernel_rfl) (by kernel_rfl) ⟨by kernel_rfl, by kernel_rfl⟩

private theorem before_cuts_01 (c : Bool) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    CutsRun c ((⟨0, by decide⟩, ⟨1, by decide⟩) : Route 2) bank count mst rows recv b := by
  unfold CutsRun
  have ok := stage_exists c ((⟨0, by decide⟩, ⟨1, by decide⟩) : Route 2) bank count mst rows recv b hm hr
  rw [walkSrc, walkTo.eq_2, first_cut c ((⟨0, by decide⟩, ⟨1, by decide⟩) : Route 2) _ _ (Option.some_get ok).symm]
  interval_cases mst <;> interval_cases rows <;> cases c <;>
    exact exists_get _ (by kernel_rfl) (by kernel_rfl) ⟨by kernel_rfl, by kernel_rfl⟩

private theorem before_cuts_10 (c : Bool) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    CutsRun c ((⟨1, by decide⟩, ⟨0, by decide⟩) : Route 2) bank count mst rows recv b := by
  unfold CutsRun
  have ok := stage_exists c ((⟨1, by decide⟩, ⟨0, by decide⟩) : Route 2) bank count mst rows recv b hm hr
  rw [walkSrc, walkTo.eq_2, first_cut c ((⟨1, by decide⟩, ⟨0, by decide⟩) : Route 2) _ _ (Option.some_get ok).symm]
  interval_cases mst <;> interval_cases rows <;> cases c <;>
    exact exists_get _ (by kernel_rfl) (by kernel_rfl) ⟨by kernel_rfl, by kernel_rfl⟩

private theorem before_cuts_11 (c : Bool) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    CutsRun c ((⟨1, by decide⟩, ⟨1, by decide⟩) : Route 2) bank count mst rows recv b := by
  unfold CutsRun
  have ok := stage_exists c ((⟨1, by decide⟩, ⟨1, by decide⟩) : Route 2) bank count mst rows recv b hm hr
  rw [walkSrc, walkTo.eq_2, first_cut c ((⟨1, by decide⟩, ⟨1, by decide⟩) : Route 2) _ _ (Option.some_get ok).symm]
  interval_cases mst <;> interval_cases rows <;> cases c <;>
    exact exists_get _ (by kernel_rfl) (by kernel_rfl) ⟨by kernel_rfl, by kernel_rfl⟩

/-- The cuts up to the exit barrier, and the register effects of the `SET` and `EQ`
argument code, from every entry state with `m_st ≤ 4` and at most four rows
(200 kernel-checked cases). Every cut after the first runs register-only code. -/
private theorem before_cuts (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) :
    ∃ S, walkSrc (WholeLaunch.args q) (if c then 5 else 6) (WholeLaunch.body c 2).start
        (entry c q bank count mst rows recv b) = some (beforeSet c q bank mst rows recv, afterBarrier c, S) ∧
      (stepPrefixCode (tailCode c 0) S = some (setRegs c q bank count S) ∧
       stepPrefixCode (tailCode c 2) (setRegs c q bank count S) =
         some (eqRegs c q bank count (setRegs c q bank count S))) := by
  obtain ⟨⟨s,hs⟩,⟨p,hp⟩⟩ := q
  interval_cases s <;> interval_cases p
  · exact before_cuts_00 c bank count mst rows recv b hm hr
  · exact before_cuts_01 c bank count mst rows recv b hm hr
  · exact before_cuts_10 c bank count mst rows recv b hm hr
  · exact before_cuts_11 c bank count mst rows recv b hm hr

/-- **Per-CTA source path.** From every entry state with `m_st ≤ 4`, at most four rows and
a count below `2^64`, the cursor emits exactly `sourceEvents` (seven events before the
`SET` in dispatch, six in combine), each as its own cut, and then finishes. Every cut
after the first runs register-only code. -/
theorem source_path (c : Bool) (q : Route 2) (bank count mst rows recv : Nat) (b : BlockState)
    (hm : mst ≤ 4) (hr : rows ≤ 4) (bound : count < 2^64) :
    ∃ S, walkSrc (WholeLaunch.args q) ((if c then 5 else 6) + 2) (WholeLaunch.body c 2).start
        (entry c q bank count mst rows recv b) = some (sourceEvents c q bank count mst rows recv, finished c, S) ∧
      (finished c).prepare (WholeLaunch.args q) S = some ⟨⟨S, []⟩, none⟩ := by
  obtain ⟨S, cuts, h5, h6⟩ := before_cuts c q bank count mst rows recv b hm hr
  refine ⟨eqRegs c q bank count (setRegs c q bank count S), ?_, finished_prepare c q _⟩
  rw [walkSrc_add, cuts]
  simp only [Option.bind_some, tail_walk c q bank count bound S h5 h6, Option.map_some]
  rfl

/-! ### The path against the projection's CTA plan -/

/-- The whole launch's geometry as `GridCompleted.Params`, without the b1 quiet: the
launch splices that quiet at the visited fence, outside the cursor. -/
def geom (combine : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat) : Params :=
  ⟨combine, Bool.false, 2, 1, 4, 128, bank, roundCount, count⟩

/-- Coordinator decision (tier A): the cumsum value CTA `q` reads at `sum[pid]`. Dispatch
reads its rank's expert prefix, `before (count s) p`; combine reads the prefix of the rows
its rank received, `before (rows · s) p`. -/
def mstOf (combine : Bool) (count : Nat → Nat → Nat) (q : Route 2) : Nat :=
  if combine then before (fun k => rows 1 count k q.1) q.2.val else before (count q.1) (q.2.val*1)

/-- The rows CTA `q` copies and sends: `sum[pid+1] - sum[pid]`. -/
def rowsOf (combine : Bool) (count : Nat → Nat → Nat) (q : Route 2) : Nat :=
  if combine then rows 1 count q.2 q.1 else rows 1 count q.1 q.2

/-- The return offset combine CTA `q` reads at `recv[pid]`: where its peer's dispatch read
the rows it sent to `q.1`. -/
def recvOf (count : Nat → Nat → Nat) (q : Route 2) : Nat := before (count q.2) (q.1.val*1)

/-- `FitsCapacity` gives both bounds `source_path` needs. -/
theorem inputs_fit (c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (fits : (geom c bank roundCount count).FitsCapacity) (q : Route 2) :
    mstOf c count q ≤ 4 ∧ rowsOf c count q ≤ 4 := by
  have fit (s d : Fin 2) : rows 1 count s d ≤ 4 := fits s d
  obtain ⟨s, ⟨p,hp⟩⟩ := q
  have m0 := fit s 0
  have m1 := fit 0 s
  refine ⟨?_, ?_⟩
  · interval_cases p <;> cases c
    · simp [mstOf, before]
    · simp [mstOf, before]
    · simpa [mstOf, rows, before] using m0
    · simpa [mstOf, before] using m1
  · cases c
    · exact fit s ⟨p,hp⟩
    · exact fit ⟨p,hp⟩ s

private theorem toNat_eq {i : Int} {x : Nat} (h : i = x) : i.toNat = x := by subst h; rfl

theorem dataIR_eq (c : Bool) (q : Route 2) (bank mst rows recv : Nat) :
    dataIR c q bank mst rows recv = RoutedLaunch.dataTransfer c 2 4 128 bank mst rows recv q.1 q.2 := by
  have d : 0 + ((bank:Int)*2*4*128 + (q.1.val:Int)*4*128).toNat + 0 = (bank*2*4 + q.1.val*4)*128 := by
    rw [toNat_eq (x := (bank*2*4 + q.1.val*4)*128) (by push_cast; ring)]; omega
  have s : 0 + ((bank:Int)*2*4*128 + ((q.2.val*4*128 : Nat) : Int)).toNat + 0 = (bank*2*4 + q.2.val*4)*128 := by
    rw [toNat_eq (x := (bank*2*4 + q.2.val*4)*128) (by push_cast; ring)]; omega
  have r : 0 + ((recv:Int)*128).toNat + 0 = recv*128 := by
    rw [toNat_eq (x := recv*128) (by push_cast; ring)]; omega
  cases c <;> simp only [dataIR, RoutedLaunch.dataTransfer, d, s, r, Bool.false_eq_true, ite_true, ite_false] <;> rfl

theorem headerIR_eq (q : Route 2) (bank : Nat) :
    headerIR q bank = RoutedLaunch.headerTransfer 2 1 bank q.1 q.2 := by
  have d : 0 + ((bank:Int)*4 + (q.1.val:Int)*2).toNat + 0 = bank*(2*1+2) + q.1.val*(1+1) := by
    rw [toNat_eq (x := bank*(2*1+2) + q.1.val*(1+1)) (by push_cast; ring)]; omega
  simp only [headerIR, RoutedLaunch.headerTransfer, d]
  rfl

private theorem word_eq (bank : Nat) (x : Fin 2) :
    0 + ((bank:Int)*2 + (x.val:Int)).toNat + 0 = bank*2 + x.val := by
  rw [toNat_eq (x := bank*2 + x.val) (by push_cast; ring)]; omega

/-- **The path is the projection's CTA plan.** With the tier-A inputs, the emissions of
`sourceEvents` are exactly `GridCompleted.Params.ctaCode` of the launch geometry without
the quiet: its data put is `Params.dataTx`, its header put `Params.headerTx`, and its `SET`
and `EQ` are `GridSignals.notify` and `GridSignals.waitFor`. -/
theorem source_emissions (c : Bool) (q : Route 2) (bank roundCount : Nat) (count : Nat → Nat → Nat) :
    (sourceEvents c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q)).map
      (·.emission (Delivered.owner q)) = (geom c bank roundCount count).ctaCode q := by
  have data : dataIR c q bank (mstOf c count q) (rowsOf c count q) (recvOf count q) =
      (geom c bank roundCount count).dataTx q := by
    rw [dataIR_eq]
    cases c
    · exact (Delivered.dispatch_definition 2 1 4 128 bank count q).symm
    · exact (Delivered.combine_definition 2 1 4 128 bank count q).symm
  have header : headerIR q bank = (geom c bank roundCount count).headerTx q := by
    rw [headerIR_eq]; exact (Delivered.header_definition 2 1 bank q).symm
  have setW := word_eq bank q.1
  have eqW : 0 + ((bank:Int)*2 + ((q.2.val:Nat):Int)).toNat = bank*2 + q.2.val := by
    have := word_eq bank q.2; omega
  cases c <;> simp only [sourceEvents, beforeSet, barrierEvents, setEvent, eqEvent, data, header, setW, eqW,
    GridCompleted.Params.ctaCode, List.map_cons, List.map_nil, Bool.false_eq_true, ite_true,
    ite_false, List.append_nil, List.cons_append, List.nil_append] <;> rfl

/-- **Per-CTA path at the projection's inputs.** For every route, bank, payload, register
file and `count` with `FitsCapacity` and a round count below `2^64`, the cursor of CTA `q`
emits the projection's CTA plan (without the quiet) one event per cut, then finishes. -/
theorem source_plan (c : Bool) (q : Route 2) (bank roundCount : Nat) (count : Nat → Nat → Nat)
    (fits : (geom c bank roundCount count).FitsCapacity) (bound : roundCount < 2^64) (b : BlockState) :
    ∃ evs S, walkSrc (WholeLaunch.args q) ((if c then 5 else 6) + 2) (WholeLaunch.body c 2).start
        (entry c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) b) =
        some (evs, finished c, S) ∧
      evs.map (·.emission (Delivered.owner q)) = (geom c bank roundCount count).ctaCode q ∧
      (finished c).prepare (WholeLaunch.args q) S = some ⟨⟨S, []⟩, none⟩ := by
  obtain ⟨hm, hr⟩ := inputs_fit c bank roundCount count fits q
  obtain ⟨S, run, done⟩ := source_path c q bank roundCount _ _ (recvOf count q) b hm hr bound
  exact ⟨_, S, run, source_emissions c q bank roundCount count, done⟩

#axiomsClean writeMemTyped_mem
#axiomsClean fold_mem
#axiomsClean fold_hit
#axiomsClean fold_frame
#axiomsClean fold_fields
#axiomsClean stage_exists
#axiomsClean registerOp_reads
#axiomsClean register_foot
#axiomsClean walkTo_add
#axiomsClean walkSrc_add
#axiomsClean finished_prepare
#axiomsClean source_path
#axiomsClean inputs_fit
#axiomsClean dataIR_eq
#axiomsClean headerIR_eq
#axiomsClean source_emissions
#axiomsClean source_plan
#print_trust_assumptions source_plan
end
end VeriTile.Bench.T04.WholePath
