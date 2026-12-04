import bench.dist.tutorials.T04.Proofs.RoutedLaunch

namespace VeriTile.Tests.Tutorial04RoutedLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04 VeriTile.Bench.T04.RoutedLaunch
set_option maxRecDepth 100000
set_option maxHeartbeats 4500000

private def counts (_ : Fin 3) : Nat → Nat
  | 0 => 0 | 1 => 1 | _ => 3

private def offsets (s : Fin 3) (p : Nat) := s.val + p + 2

/-- All nine source grid coordinates execute the signed put operand slice.
One PID has zero rows. Sender 2's two rows start at word 2, land at word
30 on PE1 and return from bank 1 using the host offset at PID 1. -/
theorem grid_endpoints :
    let fw := gridData Bool.false 3 1 3 2 2 2 1 counts offsets
    let bw := gridData Bool.true 3 1 3 2 2 2 1 counts offsets
    let s : Fin 3 := 2
    let p : Fin 3 := 1
    fw.length = 9 ∧
      (fw[7]?.join.map (·.src)) = some (cells 2 "src" 2 4) ∧
      (fw[7]?.join.map (·.dst)) = some (cells 1 "dst" 30 4) ∧
      (bw[7]?.join.map (·.src)) = some (cells 2 "src" 24 4) ∧
      (bw[7]?.join.map (·.dst)) = some (cells 1 "dst" 10 4) ∧
      (fw[8]?.join.map (·.dst)) = some [] ∧
      ((issuedPut Bool.false Bool.true 3 1 3 2 2 2 1 s p (counts s) (offsets s)).map (·.dst)) =
        some (cells 1 "splits_dst" 10 2) := by
  have valid : ∀ s p : Fin 3, counts s (p.val*1) ≤ counts s ((p.val+1)*1) := by
    intro s p; fin_cases s <;> fin_cases p <;> decide
  dsimp only
  rw [grid_data _ _ _ _ _ _ _ _ _ _ valid, grid_data _ _ _ _ _ _ _ _ _ _ valid, source_header]
  decide

/- Run the complete repaired source cursor for every one of the nine grid coordinates,
including the copy loop with zero, one or two active rows. -/
section
variable (s p : Fin 3)
private def body (c : Bool) := kernel c 3 1 3 2 2 2
private def cfg (s p : Fin 3) : LaunchArgs := { (Repaired.args (Repaired.sample Bool.false Bool.false Bool.false)) with
  agent := actor s p, numRanks := 3 }
private noncomputable def st (s p : Fin 3) : BlockState :=
  let a : BlockState := { (default : BlockState) with
    pids := fun i => if i=0 then p.val else 0, numPids := fun i => if i=0 then 3 else 1
    mem := fun r i => match r.name with
      | "sum" => .of .int (counts s i)
      | "recv" => .of .int (offsets s i)
      | "send" => .of .bf16 (some (if i=2 then 29 else if i=5 then 30 else 5))
      | "splits_src" | "splits_dst" | "flag" => .of .int 0
      | _ => .of .bf16 (some 7) }
  ((a.setReg "rank" .int [] (Tile.scalar s.val)).setReg "call_count" .int [] (Tile.scalar 2)).setReg
    "act_pos" .int [] (Tile.scalar 1)

open private firstCode flatRun flatStep flatStep_eq flatRun_eq sourceSeq from
  bench.dist.tutorials.T04.Proofs.RepairedSource
open private Prefix.run visitWork visitNodes visitNode Advance from VeriTile.Dist.Frontend.TritonDist.Segments

/-- Compute the fixture’s empty or single loop trip with the upstream step equations. -/
private noncomputable def stageStep : Stmt → BlockState → Option BlockState
 | .forRangeInt i a b u stmts,s => do
   let lo ← evalOp a s
   let hi ← evalOp b s
   let k ← evalOp u s
   let start := lo.data PUnit.unit
   let stop := hi.data PUnit.unit
   let stride := k.data PUnit.unit
   if stride ≠ 0 ∧ stop ≤ start then return s
   if stride ≠ 0 ∧ start < stop ∧ stop ≤ start + stride then
     flatRun flatStep stmts (s.setReg i .int [] (Tile.scalar start))
   else stepForRangeIntAux i start stop stride stmts s
 | op,s => flatStep op s

private theorem stageStep_eq (st : Stmt) (s : BlockState) : stageStep st s = stepStmt st s := by
  unfold stageStep
  split
  next i a b u stmts =>
    rw [stepForRangeIntAux.forRangeInt_unfold]
    cases aa : evalOp a s <;> simp
    cases bb : evalOp b s <;> simp
    cases uu : evalOp u s <;> simp
    split
    next h => rw [stepForRangeIntAux.step_ge h.1 h.2]
    next =>
      split
      next h =>
        rw [stepForRangeIntAux.step_lt h.1 h.2.1,flatRun_eq flatStep_eq]
        cases stepStmts _ _ <;> simp [stepForRangeIntAux.step_ge h.1 h.2.2]
      next => rfl
  next => exact flatStep_eq _ _

private def code (c : Bool) := firstCode (body c)
private noncomputable def after (c : Bool) := flatRun stageStep (code c) (st s p)
private theorem succeeds (c : Bool) : (after s p c).isSome := by fin_cases s <;> fin_cases p <;> cases c <;> rfl'
private noncomputable def staged (c : Bool) := (after s p c).get (succeeds s p c)

private noncomputable def tailVisit (c : Bool) := visitWork (cfg s p) [.code ((body c).nodes.drop 1)]
  ⟨staged s p c, code c⟩ { (body c).start with work := [], returned := none }

private theorem first_cut (c : Bool) : (body c).start.prepare (cfg s p) (st s p) = tailVisit s p c := by
  have nodes : (body c).nodes = .code (code c) :: (body c).nodes.drop 1 := by cases c <;> rfl'
  have simt : (body c).start.wholeSimt = Bool.false := by cases c <;> rfl'
  have e : (body c).start.enter (st s p) = some (st s p) := by cases c <;> rfl'
  have valid : ((cfg s p).agent.cta?.isSome && decide ((cfg s p).agent.rankOf < (cfg s p).numRanks)) = Bool.true := by change (Bool.true && decide (s.val < 3)) = Bool.true; simp [s.isLt]
  have clean : noAtomicStmts (code c) = Bool.true := by cases c <;> rfl'
  have steps : stepStmts (code c) (st s p) = some (staged s p c) := by
    rw [←flatRun_eq stageStep_eq]; exact (Option.some_get _).symm
  have first : Prefix.run ⟨st s p,[]⟩ (code c) = some ⟨staged s p c,code c⟩ := by
    simp [Prefix.run,clean,stepPrefixCode_eq,steps]
  unfold Cursor.prepare
  simp only [simt,Bool.not_false,Bool.true_or,Bool.and_true,e,valid,guard,ite_true,bind,pure,Option.bind_some]
  have work : (body c).start.work = [.code (.code (code c) :: (body c).nodes.drop 1)] :=
    congrArg (fun ns => [Work.code ns]) nodes
  conv => lhs; rw [work]
  simp only [visitWork,visitNodes,visitNode,first,bind,pure,Option.bind_some,tailVisit,simt]

private noncomputable def puts (c : Bool) : Option (List Transfer) := do
  let es ← sourceSeq (cfg s p) (if c then 8 else 9) ((body c).start.prepare (cfg s p) (st s p))
  return es.filterMap fun (ev : SiteEvent) => match ev.event with | .initiate t => some t | _ => none

/-- Both complete quotations emit exactly the modeled puts for each of the nine CTAs. -/
theorem full_source (c : Bool) :
    puts s p c = some ([dataTransfer c 3 3 2 1 (counts s p.val) (counts s (p.val+1)-counts s p.val) (offsets s p.val) s p] ++
      if c then [] else [headerTransfer 3 1 1 s p]) := by
  unfold puts; rw [first_cut]
  fin_cases s <;> fin_cases p <;> cases c <;> rfl'

theorem staged_cells (c : Bool) :
    let base := if c then 24 else 2
    (staged 2 1 c).mem "src" base = .of .bf16 (some 29) ∧
      (staged 2 1 c).mem "src" (base+3) = .of .bf16 (some 30) ∧
      (staged 2 1 c).mem "src" (base+4) = .of .bf16 (some 7) := by
  cases c <;> exact ⟨by rfl',by rfl',by rfl'⟩
end

#axiomsClean grid_endpoints
#axiomsClean full_source
#axiomsClean staged_cells
end VeriTile.Tests.Tutorial04RoutedLaunch
