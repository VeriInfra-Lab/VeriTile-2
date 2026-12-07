import bench.dist.tutorials.T07.Proofs.SupportedShape

/-! K17's per-CTA persistent loop budget, from the quoted quotient and remainder
branch through the frontend's generated range. The successful suffix is observed
before the first K block runs. -/

namespace VeriTile.Bench.T07.Persistent
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Geometry (sourceBody)
open private seti divi vr ni modi addi subi muli slot eval_divi eval_modi eval_addi eval_muli nat_step literal
  from bench.dist.tutorials.T07.Proofs.SupportedShape
open private intBindings iterationBindings natReg intReg from VeriTile.Dist.Frontend.TritonDist.Segments
noncomputable section
set_option maxRecDepth 60000

private def getCode (body : Body) : List Stmt := match body.nodes.head? with
  | some (.code pre) => pre | _ => []
private def turnOps (sms : Nat) :=
  [seti "tiles_per_SM" (divi (vr "num_tiles") (.constInt sms)),
   .ifThen (.lt .int .nil (.castNatToInt (.ref .nat [] "start_pid")) (modi (vr "num_tiles") (ni sms)))
     [seti "tiles_per_SM" (addi (vr "tiles_per_SM") (.constInt 1))]]
private def turns (total sms pid : Nat) := total / sms + if pid < total % sms then 1 else 0
private def budgetState (s : BlockState) (total sms pid : Nat) :=
  let base := slot s "tiles_per_SM" ((total / sms : Nat):Int)
  if pid < total % sms then slot base "tiles_per_SM" ((total / sms + 1 : Nat):Int) else base

private theorem budget_run (s : BlockState) (count pid sms : Nat)
    (num : s.regs .int [] "num_tiles" = some (Tile.scalar (count:Int)))
    (start : s.regs .nat [] "start_pid" = some (Tile.scalar pid)) :
    stepStmts (turnOps sms) s = some (budgetState s count sms pid) := by
  let ss := slot s "tiles_per_SM" ((count / sms : Nat):Int)
  have hq := nat_step s "tiles_per_SM" _ _ (eval_divi (vr "num_tiles") (.constInt sms) s count sms
    (by simpa [vr,evalOp_ref] using num) (by rw [evalOp]))
  have hm := eval_modi (vr "num_tiles") (ni sms) ss count sms
    (by rw [vr,evalOp_ref]; change s.regs .int [] "num_tiles" = _; exact num) (literal ss sms)
  have hp : evalOp (.castNatToInt (.ref .nat [] "start_pid")) ss = some (Tile.scalar (pid:Int)) := by
    rw [evalOp,evalOp_ref]
    change ((s.regs .nat [] "start_pid").bind _) = _
    rw [start]
    rfl
  have hc : evalOp (.lt .int .nil (.castNatToInt (.ref .nat [] "start_pid")) (modi (vr "num_tiles") (ni sms))) ss =
      some (Tile.scalar (decide (pid < count % sms))) := by
    rw [evalOp_lt,hp,hm]
    change some (Tile.scalar (dtype:=.bool) (decide ((pid:Int) < (↑(count % sms : Nat):Int)))) = _
    simp only [Int.ofNat_lt]
  simp only [turnOps,stepStmts,hq]
  unfold ss at hc
  rw [stepStmt,hc]
  simp only [Tile.scalar,Option.bind_some,bind]
  by_cases extra : pid < count % sms
  · simp only [extra,decide_true,ite_true]
    have hi := nat_step ss "tiles_per_SM" _ _ (eval_addi (vr "tiles_per_SM") (.constInt 1) ss (count/sms) 1
      (by rw [vr,evalOp_ref]; exact BlockState.setReg_same ..) (by rw [evalOp]; rfl))
    unfold ss at hi
    simp only [stepStmts,hi,budgetState,extra,ite_true]
  · simp only [extra,decide_false,Bool.false_eq_true,ite_false,budgetState]

private def other (name : RegName) : Stmt → Bool
  | .assign _ _ dest _ => decide (dest ≠ name)
  | _ => Bool.false
private theorem assignFrame (st : Stmt) (s t : BlockState) (name : RegName) {dtype : TileDType} (h : other name st = Bool.true)
    (run : stepStmt st s = some t) : t.regs dtype [] name = s.regs dtype [] name := by
  cases st <;> try solve | contradiction
  case assign d sh dst val =>
    simp only [other, decide_eq_true_eq] at h
    rw [stepStmt] at run
    cases ev : evalOp val s <;> simp [ev] at run
    cases run
    exact BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (Ne.symm h)
private theorem frame (ss : List Stmt) (s t : BlockState) (name : RegName) {dtype : TileDType} (h : ss.all (other name) = Bool.true)
    (run : stepStmts ss s = some t) : t.regs dtype [] name = s.regs dtype [] name := by
  induction ss generalizing s with
  | nil => simp only [stepStmts,Option.some.injEq] at run; subst t; rfl
  | cons st tail ih =>
    simp only [List.all_cons,Bool.and_eq_true] at h
    rw [stepStmts] at run
    cases one : stepStmt st s with
    | none => simp [one] at run
    | some m => exact (ih m h.2 (by simpa [one] using run)).trans (assignFrame st s m name h.1 one)

private abbrev first : RegName := "__triton_dist_control_23_start"
private abbrev last : RegName := "__triton_dist_control_23_stop"
private abbrev stride : RegName := "__triton_dist_control_23_step"
private def boundOps : List Stmt :=
  [seti first (.constInt 0), seti last (muli (vr "k_tiles") (vr "tiles_per_SM")),
   .assign .nat [] stride (.constNat 1)]
private theorem rangeSize (state : BlockState) (k turns : Nat)
  (hk : state.regs .int [] "k_tiles" = some (Tile.scalar (k:Int)))
  (ht : state.regs .int [] "tiles_per_SM" = some (Tile.scalar (turns:Int))) :
  (do let out ← stepStmts boundOps state
      let xs ← iterationBindings out "_" (.intRange first last stride)
      pure xs.length) = some (k * turns) := by
  let a := slot state first 0
  let b := slot a last ((k*turns:Nat):Int)
  let c := b.setReg stride .nat [] (Tile.scalar 1)
  have h0 := nat_step state first _ 0 (show evalOp (.constInt 0) state = _ by rw [evalOp]; rfl)
  have hp := nat_step a last _ (k*turns) (eval_muli (vr "k_tiles") (vr "tiles_per_SM") a k turns
    (by rw [vr,evalOp_ref]; exact hk) (by rw [vr,evalOp_ref]; exact ht))
  have h1 : stepStmt (.assign .nat [] stride (.constNat 1)) b = some c := by simp only [stepStmt,evalOp,bind, Option.bind_some]; rfl
  have ran : stepStmts boundOps state = some c := by
    rw [boundOps,stepStmts.cons_some h0]
    change stepStmts [_ , _] a = some c
    rw [stepStmts.cons_some hp]
    change stepStmts [_] b = some c
    rw [stepStmts.cons_some h1,stepStmts.nil]
  rw [ran]; simp only [Option.bind_eq_bind,Option.bind_some]
  have hf : intReg c first = some 0 := by rfl'
  have hl : intReg c last = some ((k*turns:Nat):Int) := by rfl'
  have hs : natReg c stride = some 1 := by rfl'
  simp [iterationBindings,hf,hl,hs,intBindings,Int.toNat_mul]
/-- Run the quoted K17 scalar suffix starting at `tiles_per_SM = num_tiles // NUM_SMS`,
then read the frontend's actual loop bindings. `Concurrent.stage_eq` identifies
the register evaluator with `stepStmt`. -/
def sourceIterations (body : Body) (s : BlockState) : Option Nat := do
  let [.code pre,.loop index bounds _] := body.nodes | none
  let final ← (pre.drop 10).foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) s
  let steps ← iterationBindings final index bounds
  return steps.length

/-- On a successful scalar suffix, the generated loop has exactly one binding
per K block of each tile assigned to this CTA, including a remainder tile. -/
theorem iterations_eq {m n k r w bm bn bk group sms v l : Nat} (total pid kBlocks : Nat) (fit : sms < 2^31)
    (s : BlockState) (num : s.regs .int [] "num_tiles" = some (Tile.scalar (total:Int)))
    (start : s.regs .nat [] "start_pid" = some (Tile.scalar pid))
    (ks : s.regs .int [] "k_tiles" = some (Tile.scalar (kBlocks:Int))) {actual : Nat}
    (ran : sourceIterations (sourceBody Bool.true m n k r w bm bn bk group sms v l fit) s = some actual) :
    actual = kBlocks * (total / sms + if pid < total % sms then 1 else 0) := by
  let body := sourceBody Bool.true m n k r w bm bn bk group sms v l fit
  let mid := ((getCode body).drop 12).take 11
  have protects (name : RegName) (h : name = "tiles_per_SM" ∨ name = "k_tiles") : mid.all (other name) = Bool.true := by
    rcases h with rfl | rfl <;> rfl
  change (((turnOps sms ++ (mid ++ boundOps)).foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) s).bind
    (fun t => (iterationBindings t "_" (.intRange first last stride)).bind (fun xs => some xs.length))) =
      some actual at ran
  rw [Concurrent.fold_eq _ (Concurrent.stage_eq 3)] at ran
  rw [stepStmts.append_some (budget_run s total pid sms num start)] at ran
  cases progress : stepStmts (mid ++ boundOps) (budgetState s total sms pid) with
  | none => simp [progress] at ran
  | some f =>
    obtain ⟨b, before, bound⟩ := stepStmts.append_some_iff.mp progress
    have count : b.regs .int [] "tiles_per_SM" = some (Tile.scalar (turns total sms pid:Int)) := by
      rw [frame mid _ b _ (protects _ (.inl rfl)) before]
      dsimp only [budgetState,turns]; split <;> simp [slot,BlockState.setReg_same]
    have kval : b.regs .int [] "k_tiles" = some (Tile.scalar (kBlocks:Int)) := by
      rw [frame mid _ b _ (protects _ (.inr rfl)) before]; dsimp only [budgetState]; split <;> exact ks
    have size := rangeSize b kBlocks (turns total sms pid) kval count
    rw [bound] at size
    rw [progress] at ran
    exact Option.some.inj (ran.symm.trans size)

#axiomsClean iterations_eq
#print_trust_assumptions iterations_eq
private theorem turns_le_ceiling {total sms pid : Nat} (positive : 0 < sms) :
    turns total sms pid ≤ Geometry.cdiv total sms := by
  unfold turns Geometry.cdiv
  split <;> rename_i remainder
  · apply (Nat.le_div_iff_mul_le positive).mpr
    have division := Nat.mod_add_div total sms
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (total/sms) sms]
    omega
  · simp only [Nat.add_zero]
    exact Nat.div_le_div_right (by omega)

/-- For each tile, its unique owning CTA has enough source-loop bindings for
its complete K-block turn. The cx guard bounds the actual trip count by signed
int32. This concerns the range the frontend constructs when the scalar suffix
succeeds, before any distributed iteration runs. -/
theorem owner_iterations {w l rows bm rank N K bn bk value : Nat} {sms : Fin (2^31)}
    (accepts : Geometry.launchAccepts w l rows bm rank N K bn bk sms = Bool.true)
    (tile : Fin (Geometry.cdiv (w*rows) bm * Geometry.cdiv N bn))
    (s : BlockState) (num : s.regs .int [] "num_tiles" = some (Tile.scalar (↑(Geometry.cdiv (w*rows) bm * Geometry.cdiv N bn : Nat):Int)))
    (start : s.regs .nat [] "start_pid" = some (Tile.scalar (tile.val % sms.val)))
    (ks : s.regs .int [] "k_tiles" = some (Tile.scalar (↑(Geometry.cdiv K bk):Int))) {actual : Nat}
    (ran : sourceIterations (sourceBody Bool.true (w*rows) N K rank w bm bn bk 8 sms value l sms.isLt) s = some actual) :
    Geometry.cdiv K bk * (tile.val / sms.val + 1) ≤ actual ∧ actual < 2^31 ∧
    ∃! p : Fin (min sms.val (Geometry.cdiv (w*rows) bm * Geometry.cdiv N bn)) × Nat,
      p.1.val + sms.val * p.2 = tile.val := by
  let total := Geometry.cdiv (w*rows) bm * Geometry.cdiv N bn
  let blocks := Geometry.cdiv K bk
  simp only [Geometry.launchAccepts,Bool.and_eq_true,decide_eq_true_eq,max_lt_iff] at accepts
  obtain ⟨_, _, _, positive, _, _, limit⟩ := accepts
  have eq := iterations_eq total (tile.val % sms.val) blocks sms.isLt s num start ks ran
  obtain ⟨_, covered, unique⟩ := Grouped.persistent_owner positive tile.isLt
  rw [eq]
  exact ⟨Nat.mul_le_mul_left _ covered,lt_of_le_of_lt (Nat.mul_le_mul_left _ (turns_le_ceiling positive)) limit,unique⟩

#axiomsClean owner_iterations
#print_trust_assumptions owner_iterations

private def ceilOp (dim : RegName) (n : Nat) : Op .int [] :=
  divi (addi (vr dim) (subi (ni n) (.constInt 1))) (ni n)

private theorem ceil_eval (s : BlockState) (dim : RegName) (d n : Nat)
    (reg : s.regs .int [] dim = some (Tile.scalar (d:Int))) (positive : 0 < n) :
    evalOp (ceilOp dim n) s = some (Tile.scalar (↑(Geometry.cdiv d n):Int)) := by
  have ev := literal s n
  have num : evalOp (addi (vr dim) (subi (ni n) (.constInt 1))) s =
      some (Tile.scalar (dtype := .int) ((d:Int)+((n:Int)-1))) := by
    rw [addi,subi,evalOp_add,evalOp_sub,vr,evalOp_ref,reg,ev]
    rw [evalOp]
    rfl
  rw [ceilOp,divi,eval_truncDiv_of_eq _ _ _ s _ _ num ev]
  apply congrArg some; ext i
  change ((d:Int)+((n:Int)-1)).tdiv n = _
  rw [Geometry.cdiv,Int.ofNat_tdiv,Int.ofNat_sub (by omega : 1 ≤ d+n),Int.natCast_add]
  congr 1; omega

private def countsOps (bm bn bk : Nat) := [
  Stmt.assign .nat [] "start_pid" (.programId 0),
  seti "num_pid_m" (ceilOp "M" bm), seti "num_pid_n" (ceilOp "N" bn), seti "k_tiles" (ceilOp "K" bk),
  seti "num_tiles" (muli (vr "num_pid_m") (vr "num_pid_n"))]

private def countsState (s : BlockState) (nr nc nk : Nat) :=
  let a := s.setReg "start_pid" .nat [] (Tile.scalar (s.pids 0))
  let b := slot a "num_pid_m" nr
  let c := slot b "num_pid_n" nc
  let d := slot c "k_tiles" nk
  slot d "num_tiles" (nr*nc)

private theorem firstFive (s : BlockState) (m n k bm bn bk : Nat)
    (hm : s.regs .int [] "M" = some (Tile.scalar (m:Int)))
    (hn : s.regs .int [] "N" = some (Tile.scalar (n:Int)))
    (hk : s.regs .int [] "K" = some (Tile.scalar (k:Int)))
    (mb : 0 < bm) (nb : 0 < bn) (kb : 0 < bk) :
    stepStmts (countsOps bm bn bk) s = some (countsState s (Geometry.cdiv m bm) (Geometry.cdiv n bn) (Geometry.cdiv k bk)) := by
  let nr := Geometry.cdiv m bm
  let nc := Geometry.cdiv n bn
  let nk := Geometry.cdiv k bk
  let a := s.setReg "start_pid" .nat [] (Tile.scalar (s.pids 0))
  let b := slot a "num_pid_m" nr
  let c := slot b "num_pid_n" nc
  let d := slot c "k_tiles" nk
  have hp : stepStmt (.assign .nat [] "start_pid" (.programId 0)) s = some a := by simp [stepStmt,a]
  have hrow := nat_step a "num_pid_m" _ nr (ceil_eval a "M" m bm hm mb)
  have hcol := nat_step b "num_pid_n" _ nc (ceil_eval b "N" n bn hn nb)
  have hks := nat_step c "k_tiles" _ nk (ceil_eval c "K" k bk hk kb)
  have ht := nat_step d "num_tiles" _ (nr*nc) (eval_muli (vr "num_pid_m") (vr "num_pid_n") d nr nc
    (by rfl') (by rfl'))
  unfold countsOps
  rw [stepStmts.cons_some hp,stepStmts.cons_some hrow,stepStmts.cons_some hcol,
    stepStmts.cons_some hks,stepStmts.cons_some ht,stepStmts.nil]
  rfl

/-- Count the bindings in the repaired quotation starting from the host's scalar
entry, including its program ID, descriptor construction and full prologue. -/
def launchIterations (body : Body) (s : BlockState) : Option Nat := do
  let cut ← ((getCode body).take 10).foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) s
  sourceIterations body cut

/-- Every tile's unique owning CTA has enough source-loop bindings for the
tile's K blocks when the full prologue successfully constructs its range from
the host's M/N/K registers and that CTA's ID, before the loop body executes. -/
theorem launch_owner_iterations {w l rows bm rank N K bn bk value : Nat} {sms : Fin (2^31)}
    (accepts : Geometry.launchAccepts w l rows bm rank N K bn bk sms = Bool.true)
    (tile : Fin (Geometry.cdiv (w*rows) bm * Geometry.cdiv N bn))
    (s : BlockState) (hm : s.regs .int [] "M" = some (Tile.scalar (↑(w*rows:Nat):Int)))
    (hn : s.regs .int [] "N" = some (Tile.scalar (N:Int)))
    (hk : s.regs .int [] "K" = some (Tile.scalar (K:Int)))
    (pid : s.pids 0 = tile.val % sms.val) {actual : Nat}
    (ran : launchIterations (sourceBody Bool.true (w*rows) N K rank w bm bn bk 8 sms value l sms.isLt) s = some actual) :
    Geometry.cdiv K bk * (tile.val / sms.val + 1) ≤ actual ∧ actual < 2^31 ∧
    ∃! p : Fin (min sms.val (Geometry.cdiv (w*rows) bm * Geometry.cdiv N bn)) × Nat,
      p.1.val + sms.val * p.2 = tile.val := by
  let body := sourceBody Bool.true (w*rows) N K rank w bm bn bk 8 sms value l sms.isLt
  let mid := ((getCode body).drop 5).take 5
  let nr := Geometry.cdiv (w*rows) bm
  let nc := Geometry.cdiv N bn
  let nk := Geometry.cdiv K bk
  let counted := countsState s nr nc nk
  have h := accepts
  simp only [Geometry.launchAccepts,Bool.and_eq_true,decide_eq_true_eq] at h
  have hp := (Geometry.hostAccepts_iff ..).mp h.1
  have initial := firstFive s (w*rows) N K bm bn bk hm hn hk hp.2.2.2.1 h.2.1 h.2.2.1
  change (((countsOps bm bn bk ++ mid).foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) s).bind
    (sourceIterations body)) = some actual at ran
  rw [Concurrent.fold_eq _ (Concurrent.stage_eq 3),stepStmts.append_some initial] at ran
  change (stepStmts mid counted).bind (sourceIterations body) = some actual at ran
  cases middle : stepStmts mid counted with
  | none => rw [middle] at ran; contradiction
  | some t =>
    rw [middle] at ran
    refine owner_iterations (w:=w) (l:=l) (rows:=rows) (bm:=bm) (rank:=rank) (N:=N) (K:=K)
      (bn:=bn) (bk:=bk) (value:=value) (sms:=sms) accepts tile t ?_ ?_ ?_ ran
    · rw [frame mid counted t "num_tiles" (by rfl) middle]
      rfl'
    · rw [frame mid counted t "start_pid" (by rfl) middle]
      change some (Tile.scalar (dtype:=.nat) (s.pids 0)) = _
      rw [pid]
    · rw [frame mid counted t "k_tiles" (by rfl) middle]
      rfl'

#axiomsClean launch_owner_iterations
#print_trust_assumptions launch_owner_iterations

end
end VeriTile.Bench.T07.Persistent
