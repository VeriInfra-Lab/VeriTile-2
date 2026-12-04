import bench.dist.tutorials.T04.Kernels
import VeriTile.Dist.Meta.PrintTrustAssumptions
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T04.Repaired
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000
/-- Two reciprocal CTAs in a two-rank launch. The source consumes one complete
row per peer (prefix 0,1,2) and two BF16 data buffers. All physical offsets are
in elements of their declared type. `width=128` satisfies the host's column
alignment; `width=2` is the small kernel instance used by the S4 residual. -/
structure Case where
  combine : Bool
  reverse : Bool
  width : Nat

def rank (x : Case) : Nat := if x.reverse then 1 else 0
def peer (x : Case) : Nat := if x.reverse then 0 else 1
def cta (x : Case) : Cta := ⟨rank x,[peer x]⟩
def body (x : Case) : Body :=
  (if x.combine then all_to_all_combine_repaired else all_to_all_dispatch_repaired)
    "send" "src" "dst" "ss" "sd" "splits_src" "splits_dst" "flag" "sum" "recv"
    (if x.combine then 1 else 0) 0 128 2 x.width 4 2 1 x.width

private def words (p : Addr) (count : Nat) : Option (List Addr) := do
  let bytes ← match p.region.name with
    | "src" | "dst" => some 2
    | "splits_src" | "splits_dst" => some 4
    | "flag" => some 8
    | _ => none
  guard (count % bytes = 0)
  return (List.range (count / bytes)).map fun i => {p with offset := p.offset + i}

def args (x : Case) : LaunchArgs where
  agent := .cta (cta x)
  numRanks := 2
  symmetric := fun p => ["src", "dst", "splits_src", "splits_dst", "flag"].contains p.name
  wholeCta := Bool.true
  order := fun _ _ => Equiv.refl _
  waitReading := .eq
  signalRegion := fun p => if p.region = "flag" then some (.nvshmem Bool.true) else none
  byteRange := fun _ p off n => if off.isNone then words p n else none
  collectiveReady := fun _ => Bool.true

noncomputable def init (x : Case) : BlockState :=
  let s : BlockState := { (default : BlockState) with
    pids := fun i => if i=0 then peer x else 0
    numPids := fun i => if i=0 then 2 else 1
    mem := fun r i => match r.name with
      | "sum" => .of .int i
      | "recv" => .of .int 3
      | "send" => .of .bf16 (some (if i=x.width then 9 else if i=x.width+1 then 11 else if i=0 then 5 else if i=1 then 13 else 17))
      | "splits_src" | "splits_dst" => .of .int 7
      | "flag" => .of .int 0
      | _ => .of .bf16 (some 7) }
  ((s.setReg "rank" .int [] (Tile.scalar (rank x))).setReg "call_count" .int [] (Tile.scalar 2)).setReg
    "act_pos" .int [] (Tile.scalar 0)

open private stepPrefixStmt stepPrefixStmt_eq stepPrefixCode from VeriTile.Dist.Frontend.TritonDist.Segments
/-- Reduce the two vector store forms in K6 without unfolding the upstream
well-founded interpreter. `flatStep_eq` checks the complete upstream result. -/
private noncomputable def flatStep : Stmt → BlockState → Option BlockState
 | .store d sh (.region reg off) input .none,s => do
   let v ← evalOp input s
   let a ← evalOp off s
   return sh.allIndices.foldl (fun b i => b.writeMemTyped d (Region.cast reg) (a.data i) (v.data i)) s
 | .store d sh (.ptr ptr) input (.mask mask),s => do
   let v ← evalOp input s
   let m ← (evalOp mask s).map (fun ms i => ms.data i)
   let a ← evalOp ptr s
   return sh.allIndices.foldl (fun b i => if m i then b.writeMemTyped d (a.data i).1 (a.data i).2 (v.data i) else b) s
 | .store d sh (.ptr ptr) input .none,s => do
   let v ← evalOp input s
   let a ← evalOp ptr s
   return sh.allIndices.foldl (fun b i => b.writeMemTyped d (a.data i).1 (a.data i).2 (v.data i)) s
 | st,s => stepPrefixStmt st s
private theorem flatStep_eq (st : Stmt) (s : BlockState) : flatStep st s = stepStmt st s := by
  unfold flatStep
  split <;> first | exact stepPrefixStmt_eq _ _ | (rw [stepStmt]; rfl)
private noncomputable def flatRun (step : Stmt → BlockState → Option BlockState) : List Stmt → BlockState → Option BlockState
 | [],s => some s
 | st::xs,s => do flatRun step xs (← step st s)
private theorem flatRun_eq {step : Stmt → BlockState → Option BlockState} (h : ∀ st s,step st s = stepStmt st s)
    (ops : List Stmt) (s : BlockState) : flatRun step ops s = stepStmts ops s := by
  induction ops generalizing s with
  | nil => rw [stepStmts]; rfl
  | cons st xs ih => rw [stepStmts,flatRun,h]; cases hh : stepStmt st s with | none => rfl | some s' => exact ih s'
/-- The fixture copies one row. Use the signed loop equations for exactly one
iteration and retain upstream execution for every other set of bounds. -/
private noncomputable def oneIteration : Stmt → BlockState → Option BlockState
 | .forRangeInt i a b u stmts,s => do
   let a' ← evalOp a s
   let b' ← evalOp b s
   let u' ← evalOp u s
   let start := a'.data PUnit.unit
   let stop := b'.data PUnit.unit
   let stride := u'.data PUnit.unit
   if stride ≠ 0 ∧ start < stop ∧ stop ≤ start + stride then
     flatRun flatStep stmts (s.setReg i .int [] (Tile.scalar start))
   else stepForRangeIntAux i start stop stride stmts s
 | st,s => flatStep st s
private theorem oneIteration_eq (st : Stmt) (s : BlockState) : oneIteration st s = stepStmt st s := by
  unfold oneIteration
  split
  next i a b u stmts =>
    rw [stepForRangeIntAux.forRangeInt_unfold]
    cases aa : evalOp a s <;> simp; rename_i aa'
    cases bb : evalOp b s <;> simp; rename_i bb'
    cases uu : evalOp u s <;> simp; rename_i uu'
    intro nz before beyond
    rw [stepForRangeIntAux.step_lt nz before,flatRun_eq flatStep_eq]
    cases stepStmts _ _ <;> simp [stepForRangeIntAux.step_ge nz beyond]
  next => exact flatStep_eq _ _
private def firstCode (k : Body) : List Stmt := match k.nodes with | .code ss :: _ => ss | _ => []
private noncomputable def after (x : Case) := flatRun oneIteration (firstCode (body x)) (init x)
private def code (x : Case) := firstCode (body x)
open private Prefix.run visitWork visitNodes visitNode Advance from VeriTile.Dist.Frontend.TritonDist.Segments
private noncomputable def tailCut (x : Case) (s : BlockState) := visitWork (args x) [.code ((body x).nodes.drop 1)] ⟨s,code x⟩
  { (body x).start with work := [], returned := none }
private theorem first_cut (x : Case) (s : BlockState) (ok : after x = some s) :
    (body x).start.prepare (args x) (init x) = tailCut x s := by
  have nodes : (body x).nodes = .code (code x) :: (body x).nodes.drop 1 := by rcases x with ⟨m,r,w⟩; cases m <;> rfl'
  have simt : (body x).start.wholeSimt = Bool.false := by rcases x with ⟨m,r,w⟩; cases m <;> rfl'
  have e : (body x).start.enter (init x) = some (init x) := by rcases x with ⟨m,r,w⟩; cases m <;> rfl'
  have valid : ((args x).agent.cta?.isSome && decide ((args x).agent.rankOf < (args x).numRanks)) = Bool.true := by rcases x with ⟨m,r,w⟩; cases r <;> rfl
  have clean : noAtomicStmts (code x) = Bool.true := by rcases x with ⟨m,r,w⟩; cases m <;> rfl'
  have steps : stepStmts (code x) (init x) = some s := by rw [←flatRun_eq oneIteration_eq]; exact ok
  have first : Prefix.run ⟨init x,[]⟩ (code x) = some ⟨s,code x⟩ := by simp [Prefix.run,clean,stepPrefixCode_eq,steps]
  unfold Cursor.prepare
  simp only [simt,Bool.not_false,Bool.true_or,Bool.and_true,e,valid,guard,ite_true,bind,pure,Option.bind_some]
  have work : (body x).start.work = [.code (.code (code x) :: (body x).nodes.drop 1)] := congrArg (fun ns => [Work.code ns]) nodes
  conv => lhs; rw [work]
  simp only [visitWork,visitNodes,visitNode,first,bind,pure,Option.bind_some,tailCut,simt]

private noncomputable def sourceSeq (cfg : LaunchArgs) : Nat → Option CutResult → Option (List SiteEvent)
 | 0,cut => do guard (←cut).next.isNone; return []
 | n+1,cut => do
   let c ← cut
   let (g,k) ← c.next
   guard (g.tail.isEmpty && g.readLane.isNone)
   return g.head :: (← sourceSeq cfg n ((k.resume g []).prepare cfg c.evaluated.state))

/-- All cut events of the complete quoted body, each in its actual singleton group. -/
noncomputable def issued (x : Case) := sourceSeq (args x) (if x.combine then 8 else 9) ((body x).start.prepare (args x) (init x))

def phase (x : Case) (round : Nat) : List SiteEvent :=
  (Frontend.TritonDist.LanguageExtra.Barrier.events ⟨cta x,⟨round,1⟩⟩).map fun e => .mk e none
private def atRank (rank : Nat) (region : RegionName) (off : Nat) : Addr := ⟨.global rank,region,off⟩
def srcBase (x : Case) := (if x.combine then 4 * peer x else peer x) * x.width
def dstBase (x : Case) := (if x.combine then 3 else rank x * 4) * x.width
def dataPut (x : Case) : Transfer :=
  ⟨(List.range x.width).map (fun i => atRank (rank x) "src" (srcBase x + i)),
   (List.range x.width).map (fun i => atRank (peer x) "dst" (dstBase x + i)), Bool.true,
   some ⟨.delivered (.cta (cta x)),.add,1,.shmem .release⟩⟩
def headerPut (x : Case) : Transfer :=
  ⟨[atRank (rank x) "splits_src" (2*peer x),atRank (rank x) "splits_src" (2*peer x+1)],
   [atRank (peer x) "splits_dst" (2*rank x),atRank (peer x) "splits_dst" (2*rank x+1)], Bool.true,
   some ⟨.delivered (.cta (cta x)),.add,1,.shmem .release⟩⟩
def expected (x : Case) : List SiteEvent :=
  phase x 1 ++ [.mk (.initiate (dataPut x)) none] ++ (if x.combine then [] else [.mk (.initiate (headerPut x)) none]) ++
  [.mk (.fence (.shmem .release)) none] ++ phase x 2 ++
  [.threadZero (cta x) (.bump ⟨.word (atRank (peer x) "flag" (rank x)),.set,2,.shmem .release⟩),
   .threadZero (cta x) (.wait (.word (atRank (rank x) "flag" (peer x))) .eq 2 (.shmem .acquire))]
def sample (combine reverse wide : Bool) : Case := ⟨combine,reverse,if wide then 128 else 2⟩
private theorem stage_exists (c r w : Bool) : (after (sample c r w)).isSome := by cases c <;> cases r <;> cases w <;> rfl'
private noncomputable def staged (c r w : Bool) := (after (sample c r w)).get (stage_exists c r w)
/-- Source order, physical PE, full BF16/int32 ranges, NBI completion, fence,
elected actor, signal address and count from both reciprocal kernel entries.
This is the source event projection. Event delivery is proved separately. -/
theorem quoted_visits (c r w : Bool) : issued (sample c r w) = some (expected (sample c r w)) := by
  unfold issued
  rw [first_cut _ (staged c r w) (Option.some_get _).symm]
  cases c <;> cases r <;> cases w <;> rfl'

/-- The memory at entry to the source's first CTA barrier, after the actual
copy loop and (for dispatch) creation of the two-word split header. -/
noncomputable def firstCell (x : Case) (region : RegionName) (off : Nat) : Option MemCell := do
  let cut ← (body x).start.prepare (args x) (init x)
  return cut.evaluated.state.mem region off

/-- From the physical BF16 send buffer, read the first, second and final word
of the row staged by the source and the first cell outside its target. -/
theorem source_payload (c r w : Bool) :
    let x := sample c r w
    let check (i : Nat) := firstCell x "src" (srcBase x+i) = some ((init x).mem "send" (peer x*x.width+i))
    check 0 ∧ check 1 ∧ check (x.width-1) ∧ firstCell x "src" (srcBase x+x.width) = some (.of .bf16 (some (7 : ℝ))) := by
  dsimp only
  unfold firstCell
  rw [first_cut _ (staged c r w) (Option.some_get _).symm]
  cases c <;> cases r <;> cases w <;> exact ⟨by rfl',by rfl',by rfl',by rfl'⟩

/-- Count, starting row and adjacent untouched header word on both ranks. The
combine path does not rewrite the two dispatch header entries. -/
theorem source_header (c r w : Bool) :
    let x := sample c r w
    let i := 2*peer x
    firstCell x "splits_src" i = some (.of .int (if c then 7 else 1)) ∧
      firstCell x "splits_src" (i+1) = some (.of .int (if c then 7 else (peer x : Int))) ∧
      firstCell x "splits_src" (i+2) = some (.of .int 7) := by
  dsimp only
  unfold firstCell
  rw [first_cut _ (staged c r w) (Option.some_get _).symm]
  cases c <;> cases r <;> cases w <;> exact ⟨by rfl',by rfl',by rfl'⟩

#axiomsClean quoted_visits
#axiomsClean source_payload
#axiomsClean source_header
#print_trust_assumptions quoted_visits
end VeriTile.Bench.T04.Repaired
