import bench.dist.tutorials.T07.Proofs.SupportedShape

/-! K17's per-CTA persistent loop budget, from the quoted quotient and remainder
branch through the frontend's generated range. The successful suffix is observed
before the first K block runs. -/

namespace VeriTile.Bench.T07.Persistent
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Geometry (sourceBody)
open private seti divi vr ni modi addi subi muli slot eval_divi eval_modi eval_addi eval_muli nat_step literal
  nz eval_nz from bench.dist.tutorials.T07.Proofs.SupportedShape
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
    (start : s.regs .nat [] "start_pid" = some (Tile.scalar pid)) (positive : 0 < sms) :
    stepStmts (turnOps sms) s = some (budgetState s count sms pid) := by
  let ss := slot s "tiles_per_SM" ((count / sms : Nat):Int)
  have hq := nat_step s "tiles_per_SM" _ _ (eval_divi (vr "num_tiles") (.constInt sms) s count sms
    (by simpa [vr,evalOp_ref] using num) (by rw [evalOp]) positive)
  have hm := eval_modi (vr "num_tiles") (ni sms) ss count sms
    (by rw [vr,evalOp_ref]; change s.regs .int [] "num_tiles" = _; exact num) (literal ss sms) positive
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
  -- A successful run passed the ported check on the NUM_SMS divisor.
  have positive : 0 < sms := by
    refine Nat.pos_of_ne_zero fun zero => ?_
    subst zero
    have stuck : stepStmt (seti "tiles_per_SM" (divi (vr "num_tiles") (.constInt ((0:Nat):Int)))) s = none := by
      simp [-Tile.scalar_eta, stepStmt, seti, divi, nz, vr, evalOp, num,
        ComparableDType.ne, TileShape.allIndices, Tile.scalar, Tile.cop, Broadcast.leftIndex, Broadcast.rightIndex]
    simp only [turnOps, List.cons_append, stepStmts, stuck] at ran
    simp at ran
  rw [stepStmts.append_some (budget_run s total pid sms num start positive)] at ran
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
  rw [ceilOp,divi,eval_truncDiv_of_eq _ _ _ s _ _ num (eval_nz _ _ _ ev positive)]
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

private def w32 (x : Int) : Int := (BitVec.ofInt 32 x).toInt
private theorem fits {x : Nat} (h : x < 2^31) : w32 x = (x:Int) := by
  unfold w32
  apply BitVec.toInt_ofInt_eq_self (by decide) <;> norm_num
  omega
private def ceil32 (v b : Nat) : Int :=
  w32 ((w32 (w32 v + w32 (w32 b - 1))).tdiv (w32 b))
private theorem ceil_guard {v b : Nat} (pos : 0 < b) (bound : v + b ≤ 2^31) :
    ceil32 v b = (↑(Geometry.cdiv v b):Int) := by
  by_cases huge : b = 2^31
  · have : v = 0 := by omega
    subst v; subst b; decide
  have small : b < 2^31 := by omega
  have vfit : v < 2^31 := by omega
  have bm1 : ((b:Int)-1) = (↑(b-1:Nat):Int) := by omega
  have sum : (v:Int)+(↑(b-1:Nat):Int) = (↑(v+b-1:Nat):Int) := by omega
  unfold ceil32 Geometry.cdiv
  rw [fits vfit, fits small, bm1, fits (x:=b-1) (by omega), sum,
      fits (x:=v+b-1) (by omega), ← Int.ofNat_tdiv]
  apply fits
  have := Nat.div_le_self (v+b-1) b
  omega

/-- Signed-width evaluation of the scalar K17 prologue, in source order. Truncating
division and remainder follow Triton's signed integer arithmetic. -/
def prologue32 (m n k bm bn bk sms pid : Nat) : Int × Int × Int × Int × Int × Int :=
  let nr := ceil32 m bm
  let nc := ceil32 n bn
  let nk := ceil32 k bk
  let total := w32 (nr * nc)
  let group := w32 (8 * nc)
  let quotient := w32 (total.tdiv (w32 sms))
  let extra := w32 pid < w32 (total.tmod (w32 sms))
  let budget := if extra then w32 (quotient+1) else quotient
  (nr,nc,nk,total,group,w32 (nk * budget))

/-- The three ceiling divisions, tile product, group span and per-CTA K-block
range computed at signed width equal their source-level natural-number values
under the fixed host preflight and the physical CTA's grid bound. -/
theorem prologue32_exact {w l rows bm rank n k bn bk : Nat} {sms : Fin (2^31)} {pid : Nat}
    (accepted : Geometry.launchAccepts w l rows bm rank n k bn bk sms = Bool.true)
    (launched : pid < sms.val) :
    let nr := Geometry.cdiv (w*rows) bm
    let nc := Geometry.cdiv n bn
    let nk := Geometry.cdiv k bk
    let total := nr*nc
    prologue32 (w*rows) n k bm bn bk sms pid =
      ((nr:Int),(nc:Int),(nk:Int),(total:Int),(↑(8*nc:Nat):Int),(↑(nk*(total/sms + if pid < total%sms then 1 else 0)):Int)) := by
  let nr := Geometry.cdiv (w*rows) bm
  let nc := Geometry.cdiv n bn
  let nk := Geometry.cdiv k bk
  let total := nr*nc
  simp only [Geometry.launchAccepts,Bool.and_eq_true,decide_eq_true_eq,max_le_iff,max_lt_iff] at accepted
  obtain ⟨host,nb,kb,sp,⟨⟨mbound,nbound⟩,kbound⟩,⟨tbound,gbound⟩,bbound⟩ := accepted
  have mb := ((Geometry.hostAccepts_iff ..).mp host).2.2.2.1
  have hq : total / sms.val < 2^31 := lt_of_le_of_lt (Nat.div_le_self ..) tbound
  have hr : total % sms.val < 2^31 := lt_trans (Nat.mod_lt _ sp) sms.isLt
  have hbudget := turns_le_ceiling (total:=total) (pid:=pid) sp
  have rend : nk * turns total sms pid < 2^31 := lt_of_le_of_lt (Nat.mul_le_mul_left _ hbudget) bbound
  have tfit : turns total sms pid < 2^31 := by
    by_cases zero : total = 0
    · simp [zero,turns]
    have cle : Geometry.cdiv total sms ≤ total := by
      apply (Nat.div_le_iff_le_mul_add_pred sp).mpr
      have h := Nat.mul_le_mul_right total sp
      simp only [Nat.one_mul] at h
      omega
    exact lt_of_le_of_lt (le_trans hbudget cle) tbound
  change prologue32 (w*rows) n k bm bn bk sms pid =
    ((nr:Int),(nc:Int),(nk:Int),(total:Int),(↑(8*nc:Nat):Int),(↑(nk*turns total sms pid):Int))
  unfold prologue32
  rw [ceil_guard mb mbound,ceil_guard nb nbound,ceil_guard kb kbound]
  change (_,_,_,w32 ((nr:Int)*nc),w32 (8*(nc:Int)),_) = _
  have product : w32 ((nr:Int)*nc) = (total:Int) := by
    exact_mod_cast fits (x:=nr*nc) tbound
  have span : w32 (8*(nc:Int)) = (↑(8*nc:Nat):Int) := by
    exact_mod_cast fits (x:=8*nc) gbound
  rw [product,span,fits sms.isLt,fits (lt_trans launched sms.isLt),← Int.ofNat_tdiv,← Int.ofNat_tmod,fits hq,fits hr]
  have turn : (if (pid:Int) < (↑(total%sms.val:Nat):Int) then w32 ((↑(total/sms.val:Nat):Int)+1) else (↑(total/sms.val:Nat):Int)) = (↑(turns total sms pid):Int) := by
    simp only [Int.ofNat_lt]
    unfold turns at *
    split <;> rename_i h
    · simp only [h,if_true] at *
      exact_mod_cast fits (x:=total/sms.val+1) tfit
    · simp
  rw [turn]
  have word : w32 ((nk:Int)*(↑(turns total sms pid):Int)) = (↑(nk*turns total sms pid):Int) := by
    exact_mod_cast fits (x:=nk*turns total sms pid) rend
  rw [word]

#axiomsClean prologue32_exact
private def keep (reg : RegName) : Stmt → Bool
  | .ifThen _ yes => yes.all (other reg)
  | st => other reg st
private theorem keptStep (st : Stmt) (s t : BlockState) (reg : RegName) {dtype : TileDType}
    (checked : keep reg st = Bool.true) (one : stepStmt st s = some t) :
    t.regs dtype [] reg = s.regs dtype [] reg := by
  cases st <;> try contradiction
  case assign d sh name e => exact assignFrame (.assign d sh name e) s t reg checked one
  case ifThen c yes =>
    rw [stepStmt] at one
    cases val : evalOp c s with
    | none => simp [val] at one
    | some v =>
      simp only [val, bind, Option.bind_some] at one
      split at one
      · exact frame yes s t reg checked one
      · cases one; rfl
private theorem kept (xs : List Stmt) (s t : BlockState) (reg : RegName) {dtype : TileDType}
    (check : xs.all (keep reg) = Bool.true) (run : stepStmts xs s = some t) :
    t.regs dtype [] reg = s.regs dtype [] reg := by
  induction xs generalizing s with
  | nil => simp only [stepStmts,Option.some.injEq] at run; subst t; rfl
  | cons a rest ih =>
    simp only [List.all_cons,Bool.and_eq_true] at check
    rw [stepStmts] at run
    cases h : stepStmt a s with
    | none => simp [h] at run
    | some v => exact (ih v check.2 (by simpa [h] using run)).trans (keptStep a s v reg check.1 h)
/-- Read the five named K17 scalar registers and the length of its *actual*
frontend loop range after executing the full quoted prelude. -/
def observedValues (body : Body) (s : BlockState) : Option (Int × Int × Int × Int × Int × Int) := do
  let [.code pre,.loop idx rng _] := body.nodes | none
  let f ← pre.foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) s
  let read (r : RegName) := (f.regs .int [] r).map fun x => x.data PUnit.unit
  return (←read "num_pid_m",←read "num_pid_n",←read "k_tiles",←read "num_tiles",
    ←read "num_pid_in_group",((←iterationBindings f idx rng).length:Int))

/-- On the accepted host domain, signed-width replay of the K17 prologue equals
all six observed source values. The input supplies host M/N/K and a physical
program ID. No intermediate count is assumed. -/
theorem source_prologue32 {w l rows bm rank n k bn bk v : Nat} {sms : Fin (2^31)}
    (accepts : Geometry.launchAccepts w l rows bm rank n k bn bk sms = Bool.true)
    (s : BlockState) (pid : s.pids 0 < sms.val)
    (hm : s.regs .int [] "M" = some (Tile.scalar (↑(w*rows:Nat):Int)))
    (hn : s.regs .int [] "N" = some (Tile.scalar (n:Int)))
    (hk : s.regs .int [] "K" = some (Tile.scalar (k:Int))) {seen}
    (ran : observedValues (sourceBody Bool.true (w*rows) n k rank w bm bn bk 8 sms v l sms.isLt) s = some seen) :
    seen = prologue32 (w*rows) n k bm bn bk sms (s.pids 0) := by
  let body := sourceBody Bool.true (w*rows) n k rank w bm bn bk 8 sms v l sms.isLt
  let pre := getCode body
  let nr := Geometry.cdiv (w*rows) bm
  let nc := Geometry.cdiv n bn
  let nk := Geometry.cdiv k bk
  let total := nr*nc
  have h := accepts
  simp only [Geometry.launchAccepts,Bool.and_eq_true,decide_eq_true_eq] at h
  have origin := firstFive s (w*rows) n k bm bn bk hm hn hk ((Geometry.hostAccepts_iff ..).mp h.1).2.2.2.1 h.2.1 h.2.2.1
  let counted := countsState s nr nc nk
  let prev := (pre.drop 5).take 16
  let afterSpan := pre.drop 22
  let span := seti "num_pid_in_group" (muli (ni 8) (vr "num_pid_n"))
  have quoted : pre = countsOps bm bn bk ++ (prev ++ span :: afterSpan) := by rfl
  let read (f : BlockState) (r : RegName) := (f.regs .int [] r).map fun x => x.data PUnit.unit
  let pack (f : BlockState) := do
    return (←read f "num_pid_m",←read f "num_pid_n",←read f "k_tiles",←read f "num_tiles",
       ←read f "num_pid_in_group", ((←iterationBindings f "_" (.intRange first last stride)).length:Int))
  change ((pre.foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) s).bind pack) = some seen at ran
  rw [Concurrent.fold_eq _ (Concurrent.stage_eq 3)] at ran
  cases doneFull : stepStmts pre s with
  | none => simp [doneFull] at ran
  | some f =>
    rw [doneFull] at ran
    have path := doneFull
    rw [quoted,stepStmts.append_some origin] at path
    obtain ⟨mid,prior,rest⟩ := stepStmts.append_some_iff.mp path
    have col : mid.regs .int [] "num_pid_n" = some (Tile.scalar (nc:Int)) :=
      (kept prev counted mid "num_pid_n" (by rfl) prior).trans (by rfl')
    have assign := nat_step mid "num_pid_in_group" _ (8*nc) (eval_muli (ni 8) (vr "num_pid_n") mid 8 nc
      (literal mid 8) (by rw [vr,evalOp_ref]; exact col))
    rw [stepStmts.cons_some assign] at rest
    have group : f.regs .int [] "num_pid_in_group" = some (Tile.scalar (↑(8*nc:Nat):Int)) :=
      (kept afterSpan _ f "num_pid_in_group" (by rfl) rest).trans (by rfl')
    have tail : stepStmts (pre.drop 5) counted = some f := by
      have eq : pre = countsOps bm bn bk ++ pre.drop 5 := by rfl
      rw [eq,stepStmts.append_some origin] at doneFull
      exact doneFull
    have survive (r : RegName) (protect : (pre.drop 5).all (keep r) = Bool.true) :
        f.regs .int [] r = counted.regs .int [] r := kept _ _ _ r protect tail
    have row : f.regs .int [] "num_pid_m" = some (Tile.scalar (nr:Int)) :=
       (survive _ (by rfl)).trans (by rfl')
    have col' : f.regs .int [] "num_pid_n" = some (Tile.scalar (nc:Int)) :=
       (survive _ (by rfl)).trans (by rfl')
    have ks : f.regs .int [] "k_tiles" = some (Tile.scalar (nk:Int)) :=
       (survive _ (by rfl)).trans (by rfl')
    have num : f.regs .int [] "num_tiles" = some (Tile.scalar (total:Int)) :=
       (survive _ (by rfl)).trans (by rfl')
    cases hb : iterationBindings f "_" (.intRange first last stride) with
    | none => simp [pack,read,row,col',ks,num,group,hb] at ran
    | some xs =>
      -- Recover the physical PID and the three derived inputs at the scalar cut.
      have eq : pre = countsOps bm bn bk ++ (((pre.drop 5).take 5) ++ pre.drop 10) := by rfl
      rw [eq,stepStmts.append_some origin] at doneFull
      obtain ⟨cut,head,finish⟩ := stepStmts.append_some_iff.mp doneFull
      have done : sourceIterations body cut = some xs.length := by
        change ((pre.drop 10).foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) cut).bind _ = _
        rw [Concurrent.fold_eq _ (Concurrent.stage_eq 3),finish]
        change (iterationBindings f "_" (.intRange first last stride)).bind _ = _
        rw [hb]; rfl
      have guard3 (r : RegName) {d : TileDType} (h : ((pre.drop 5).take 5).all (keep r) = Bool.true) :
          cut.regs d [] r = counted.regs d [] r := kept _ _ _ r h head
      have count := iterations_eq total (s.pids 0) nk sms.isLt cut
        ((guard3 "num_tiles" (by rfl)).trans (by rfl')) ((guard3 "start_pid" (by rfl)).trans (by rfl'))
        ((guard3 "k_tiles" (by rfl)).trans (by rfl')) done
      simp only [pack,read,row,col',ks,num,group,hb,Option.map_some,bind,Option.bind_some,pure,Option.some.injEq] at ran
      rw [← ran,prologue32_exact accepts pid]
      rw [count]
      rfl
/-- From a successful `launchIterations` run of the full K17 prologue, recover all
six observed scalar values without re-evaluating the descriptor prefix six times. -/
theorem observedValues_of_launch {w l rows bm rank n k bn bk v : Nat} {sms : Fin (2^31)}
    (accepts : Geometry.launchAccepts w l rows bm rank n k bn bk sms = Bool.true)
    (s : BlockState)
    (hm : s.regs .int [] "M" = some (Tile.scalar (↑(w*rows:Nat):Int)))
    (hn : s.regs .int [] "N" = some (Tile.scalar (n:Int)))
    (hk : s.regs .int [] "K" = some (Tile.scalar (k:Int))) {actual : Nat}
    (ran : launchIterations (sourceBody Bool.true (w*rows) n k rank w bm bn bk 8 sms v l sms.isLt) s = some actual) :
    let nr := Geometry.cdiv (w*rows) bm
    let nc := Geometry.cdiv n bn
    let nk := Geometry.cdiv k bk
    observedValues (sourceBody Bool.true (w*rows) n k rank w bm bn bk 8 sms v l sms.isLt) s =
      some ((nr:Int),(nc:Int),(nk:Int),(↑(nr*nc:Nat):Int),(↑(8*nc:Nat):Int),(actual:Int)) := by
  let body := sourceBody Bool.true (w*rows) n k rank w bm bn bk 8 sms v l sms.isLt
  let pre := getCode body
  let nr := Geometry.cdiv (w*rows) bm
  let nc := Geometry.cdiv n bn
  let nk := Geometry.cdiv k bk
  let total := nr*nc
  have h := accepts
  simp only [Geometry.launchAccepts,Bool.and_eq_true,decide_eq_true_eq] at h
  have origin := firstFive s (w*rows) n k bm bn bk hm hn hk ((Geometry.hostAccepts_iff ..).mp h.1).2.2.2.1 h.2.1 h.2.2.1
  let counted := countsState s nr nc nk
  let prev := (pre.drop 5).take 16
  let afterSpan := pre.drop 22
  let span := seti "num_pid_in_group" (muli (ni 8) (vr "num_pid_n"))
  have quoted : pre = countsOps bm bn bk ++ (prev ++ span :: afterSpan) := by rfl
  change (((pre.take 10).foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) s).bind
    (fun cut => ((pre.drop 10).foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) cut).bind
      (fun f => (iterationBindings f "_" (.intRange first last stride)).bind
        (fun xs => some xs.length)))) = some actual at ran
  rw [Concurrent.fold_eq _ (Concurrent.stage_eq 3)] at ran
  cases hcut : stepStmts (pre.take 10) s with
  | none => simp [hcut] at ran
  | some cut =>
    rw [hcut,Option.bind_some,Concurrent.fold_eq _ (Concurrent.stage_eq 3)] at ran
    cases hfin : stepStmts (pre.drop 10) cut with
    | none => simp [hfin] at ran
    | some f =>
      rw [hfin,Option.bind_some] at ran
      cases hb : iterationBindings f "_" (.intRange first last stride) with
      | none => simp [hb] at ran
      | some xs =>
        rw [hb] at ran
        have hlen : xs.length = actual := Option.some.inj ran
        have doneFull : stepStmts pre s = some f := by
          have eq : pre = pre.take 10 ++ pre.drop 10 := (List.take_append_drop 10 pre).symm
          rw [eq,stepStmts.append_some hcut]
          exact hfin
        have path := doneFull
        rw [quoted,stepStmts.append_some origin] at path
        obtain ⟨mid,prior,rest⟩ := stepStmts.append_some_iff.mp path
        have col : mid.regs .int [] "num_pid_n" = some (Tile.scalar (nc:Int)) :=
          (kept prev counted mid "num_pid_n" (by rfl) prior).trans (by rfl')
        have assign := nat_step mid "num_pid_in_group" _ (8*nc) (eval_muli (ni 8) (vr "num_pid_n") mid 8 nc
          (literal mid 8) (by rw [vr,evalOp_ref]; exact col))
        rw [stepStmts.cons_some assign] at rest
        have group : f.regs .int [] "num_pid_in_group" = some (Tile.scalar (↑(8*nc:Nat):Int)) :=
          (kept afterSpan _ f "num_pid_in_group" (by rfl) rest).trans (by rfl')
        have tail : stepStmts (pre.drop 5) counted = some f := by
          have eq : pre = countsOps bm bn bk ++ pre.drop 5 := by rfl
          rw [eq,stepStmts.append_some origin] at doneFull
          exact doneFull
        have survive (r : RegName) (protect : (pre.drop 5).all (keep r) = Bool.true) :
            f.regs .int [] r = counted.regs .int [] r := kept _ _ _ r protect tail
        have row : f.regs .int [] "num_pid_m" = some (Tile.scalar (nr:Int)) :=
          (survive _ (by rfl)).trans (by rfl')
        have col' : f.regs .int [] "num_pid_n" = some (Tile.scalar (nc:Int)) :=
          (survive _ (by rfl)).trans (by rfl')
        have ks : f.regs .int [] "k_tiles" = some (Tile.scalar (nk:Int)) :=
          (survive _ (by rfl)).trans (by rfl')
        have num : f.regs .int [] "num_tiles" = some (Tile.scalar (total:Int)) :=
          (survive _ (by rfl)).trans (by rfl')
        let read (t : BlockState) (r : RegName) := (t.regs .int [] r).map fun x => x.data PUnit.unit
        let pack (t : BlockState) := do
          return (←read t "num_pid_m",←read t "num_pid_n",←read t "k_tiles",←read t "num_tiles",
            ←read t "num_pid_in_group",((←iterationBindings t "_" (.intRange first last stride)).length:Int))
        change ((pre.foldlM (fun t cmd => Concurrent.evalStage 3 cmd t) s).bind pack) = _
        rw [Concurrent.fold_eq _ (Concurrent.stage_eq 3),doneFull]
        simp [pack,read,row,col',ks,num,group,hb,hlen,total,nr,nc,nk]

#axiomsClean source_prologue32
#axiomsClean observedValues_of_launch
#print_trust_assumptions source_prologue32

/-- Signed-width (int32) evaluation of K17's row swizzle in source order, covering
both the single-node (`alpha = 0`, `beta = 0`) and multi-node branches. -/
def swizzle32 (w l rows bm rank tile : Nat) : Int :=
  let nr := ceil32 (w * rows) bm
  let per := ceil32 rows bm
  let nnodes := w32 ((w32 w).tdiv (w32 l))
  let nodeId := w32 ((w32 rank).tdiv (w32 l))
  if nnodes = 1 then
    let xored := (BitVec.ofInt 32 (w32 rank) ^^^ BitVec.ofInt 32 0).toInt
    let added := w32 (xored + 0)
    let shift := w32 (w32 (added.tmod (w32 w)) * per)
    w32 ((w32 (w32 tile + shift)).tmod nr)
  else
    let mRank := w32 ((w32 tile).tdiv per)
    let intra := w32 (w32 tile - w32 (mRank * per))
    let mNode := w32 (mRank.tdiv (w32 l))
    let mLocal := w32 (mRank.tmod (w32 l))
    let swNode := w32 ((w32 (mNode + nodeId)).tmod nnodes)
    let swLocal := w32 ((w32 (mLocal + w32 rank)).tmod (w32 l))
    let swRank := w32 (w32 (swNode * w32 l) + swLocal)
    w32 (w32 (swRank * per) + intra)

private theorem cdiv_le_self_of_pos {a b : Nat} (ha : 0 < a) (hb : 0 < b) : Geometry.cdiv a b ≤ a := by
  unfold Geometry.cdiv
  apply (Nat.div_le_iff_le_mul_add_pred hb).mpr
  have h := Nat.mul_le_mul_right a hb
  simp only [Nat.one_mul] at h
  omega

private theorem cdiv_dvd_eq {a b : Nat} (hb : 0 < b) (h : b ∣ a) : Geometry.cdiv a b = a / b := by
  obtain ⟨q, rfl⟩ := h
  have eq : b * q + b - 1 = (b - 1) + b * q := by omega
  rw [Geometry.cdiv, eq, Nat.add_mul_div_left _ _ hb, Nat.mul_div_cancel_left _ hb,
    Nat.div_eq_of_lt (by omega : b - 1 < b), Nat.zero_add]

/-- Under the approved host preflight (`Geometry.launchAccepts`) and the named
host-domain swizzle shape restriction (`Geometry.swizzleShapeBound`), every
int32 operation in K17's row swizzle agrees with `Geometry.swizzle`. -/
theorem swizzle32_exact {w l rows bm rank n k bn bk : Nat} {sms : Fin (2^31)} {tile : Nat}
    (accepted : Geometry.launchAccepts w l rows bm rank n k bn bk sms = Bool.true)
    (swBound : Geometry.swizzleShapeBound w l rows bm)
    (tileLt : tile < Geometry.cdiv (w * rows) bm) :
    swizzle32 w l rows bm rank tile = (Geometry.swizzle w l rows bm rank tile : Int) := by
  simp only [Geometry.launchAccepts, Bool.and_eq_true, decide_eq_true_eq, max_le_iff, max_lt_iff] at accepted
  obtain ⟨host, _, _, _, ⟨⟨mbound, _⟩, _⟩, _, _⟩ := accepted
  obtain ⟨hrank, hl, hr, hb, domain⟩ := (Geometry.hostAccepts_iff ..).mp host
  have hw : 0 < w := by omega
  have hwrows : w * rows < 2^31 := by omega
  have hw_le_wr : w ≤ w * rows := by
    have := Nat.mul_le_mul_left w hr
    omega
  have hr_le_wr : rows ≤ w * rows := by
    have := Nat.mul_le_mul_right rows hw
    omega
  have hwfit : w < 2^31 := lt_of_le_of_lt hw_le_wr hwrows
  have hl_le_w : l ≤ w := by
    rcases domain with rfl | h
    · exact le_rfl
    · exact Nat.le_of_dvd hw h.2
  have hlfit : l < 2^31 := lt_of_le_of_lt hl_le_w hwfit
  have hrankfit : rank < 2^31 := lt_trans hrank hwfit
  have hrb : rows + bm ≤ 2^31 := by omega
  have hnr_pos : 0 < Geometry.cdiv (w * rows) bm := by
    unfold Geometry.cdiv
    exact (Nat.le_div_iff_mul_le hb).mpr (by have := Nat.mul_pos hw hr; omega)
  have hnr_fit : Geometry.cdiv (w * rows) bm < 2^31 :=
    lt_of_le_of_lt (cdiv_le_self_of_pos (Nat.mul_pos hw hr) hb) hwrows
  have hper_pos : 0 < Geometry.cdiv rows bm := by
    unfold Geometry.cdiv
    exact (Nat.le_div_iff_mul_le hb).mpr (by omega)
  have hper_fit : Geometry.cdiv rows bm < 2^31 :=
    lt_of_le_of_lt (cdiv_le_self_of_pos hr hb) (lt_of_le_of_lt hr_le_wr hwrows)
  have htile_fit : tile < 2^31 := lt_trans tileLt hnr_fit
  have hnn_fit : w / l < 2^31 := lt_of_le_of_lt (Nat.div_le_self w l) hwfit
  have hnid_fit : rank / l < 2^31 := lt_of_le_of_lt (Nat.div_le_self rank l) hrankfit
  unfold swizzle32 Geometry.swizzle
  rw [ceil_guard hb mbound, ceil_guard hb hrb, fits hwfit, fits hlfit, fits hrankfit, fits htile_fit,
    ← Int.ofNat_tdiv, ← Int.ofNat_tdiv, fits hnn_fit, fits hnid_fit]
  by_cases single : w / l = 1
  · have hwl : w = l := by
      rcases domain with h | h
      · exact h
      · have := Nat.div_mul_cancel h.2
        rw [single, one_mul] at this
        exact this.symm
    have hsb : Geometry.singleNodeSwizzleBound w rows bm := by
      simpa [Geometry.swizzleShapeBound, hwl] using swBound
    have hsum_fit : tile + (rank % w) * Geometry.cdiv rows bm < 2^31 :=
      (Geometry.singleNodeSwizzleBound_iff hw hr hb).mp hsb rank hrank tile tileLt
    have hshift_fit : (rank % w) * Geometry.cdiv rows bm < 2^31 := by omega
    have hmod_fit : rank % w < 2^31 := lt_trans (Nat.mod_lt rank hw) hwfit
    have hres_fit : (tile + (rank % w) * Geometry.cdiv rows bm) % Geometry.cdiv (w * rows) bm < 2^31 :=
      lt_trans (Nat.mod_lt _ hnr_pos) hnr_fit
    simp only [single, Int.natCast_one, if_true]
    have hxor : (BitVec.ofInt 32 (rank : Int) ^^^ BitVec.ofInt 32 0).toInt = (rank : Int) := by
      have hz : BitVec.ofInt 32 0 = 0#32 := rfl
      rw [hz, BitVec.xor_zero]
      exact fits hrankfit
    rw [hxor, add_zero, fits hrankfit, ← Int.ofNat_tmod, fits hmod_fit]
    have hmul : w32 ((↑(rank % w) : Int) * ↑(Geometry.cdiv rows bm)) =
        (↑((rank % w) * Geometry.cdiv rows bm) : Int) := by
      exact_mod_cast fits hshift_fit
    rw [hmul]
    have hadd : w32 ((tile : Int) + ↑((rank % w) * Geometry.cdiv rows bm)) =
        (↑(tile + (rank % w) * Geometry.cdiv rows bm) : Int) := by
      exact_mod_cast fits hsum_fit
    rw [hadd, ← Int.ofNat_tmod, fits hres_fit]
  · have hne : w ≠ l := by
      intro h; subst h; exact single (Nat.div_self hl)
    obtain ⟨hbm_dvd, hl_dvd⟩ : bm ∣ rows ∧ l ∣ w := by
      rcases domain with h | h
      · exact False.elim (hne h)
      · exact h
    have hmb : max (2 * (w / l)) (w + l) ≤ 2^31 + 1 := by
      simpa [Geometry.swizzleShapeBound, hne] using swBound
    rw [max_le_iff] at hmb
    have hcount : Geometry.cdiv (w * rows) bm = w * Geometry.cdiv rows bm := by
      rw [cdiv_dvd_eq hb (dvd_mul_of_dvd_right hbm_dvd w), Nat.mul_div_assoc w hbm_dvd, cdiv_dvd_eq hb hbm_dvd]
    have hnn_pos : 0 < w / l := Nat.div_pos (Nat.le_of_dvd hw hl_dvd) hl
    have hmRank_lt : tile / Geometry.cdiv rows bm < w := by
      rw [hcount] at tileLt
      exact (Nat.div_lt_iff_lt_mul hper_pos).mpr (by simpa [Nat.mul_comm] using tileLt)
    have hmRank_fit : tile / Geometry.cdiv rows bm < 2^31 := lt_trans hmRank_lt hwfit
    have hmRank_mul_le : tile / Geometry.cdiv rows bm * Geometry.cdiv rows bm ≤ tile :=
      by rw [Nat.mul_comm]; exact Nat.mul_div_le tile _
    have hmRank_mul_fit : tile / Geometry.cdiv rows bm * Geometry.cdiv rows bm < 2^31 :=
      lt_of_le_of_lt hmRank_mul_le htile_fit
    have hintra_fit : tile % Geometry.cdiv rows bm < 2^31 :=
      lt_trans (Nat.mod_lt tile hper_pos) hper_fit
    have hmNode_lt : tile / Geometry.cdiv rows bm / l < w / l := by
      apply (Nat.div_lt_iff_lt_mul hl).mpr
      rwa [Nat.div_mul_cancel hl_dvd]
    have hnid_lt : rank / l < w / l := by
      apply (Nat.div_lt_iff_lt_mul hl).mpr
      rwa [Nat.div_mul_cancel hl_dvd]
    have hmNode_fit : tile / Geometry.cdiv rows bm / l < 2^31 := lt_trans hmNode_lt hnn_fit
    have hmLocal_lt : tile / Geometry.cdiv rows bm % l < l := Nat.mod_lt _ hl
    have hmLocal_fit : tile / Geometry.cdiv rows bm % l < 2^31 := lt_trans hmLocal_lt hlfit
    have hnodeSum_fit : tile / Geometry.cdiv rows bm / l + rank / l < 2^31 := by omega
    have hswNode_lt : (tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) < w / l :=
      Nat.mod_lt _ hnn_pos
    have hswNode_fit : (tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) < 2^31 :=
      lt_trans hswNode_lt hnn_fit
    have hlocalSum_fit : tile / Geometry.cdiv rows bm % l + rank < 2^31 := by omega
    have hswLocal_lt : (tile / Geometry.cdiv rows bm % l + rank) % l < l := Nat.mod_lt _ hl
    have hswLocal_fit : (tile / Geometry.cdiv rows bm % l + rank) % l < 2^31 :=
      lt_trans hswLocal_lt hlfit
    have hswRank_lt : (tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
        (tile / Geometry.cdiv rows bm % l + rank) % l < w := by
      have h1 : (tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) + 1 ≤ w / l := hswNode_lt
      have h2 := Nat.mul_le_mul_right l h1
      rw [Nat.div_mul_cancel hl_dvd, Nat.add_mul, one_mul] at h2
      omega
    have hswRank_fit : (tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
        (tile / Geometry.cdiv rows bm % l + rank) % l < 2^31 := lt_trans hswRank_lt hwfit
    have hswNodeMul_fit : (tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l < 2^31 := by omega
    have hfinal_lt : ((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
        (tile / Geometry.cdiv rows bm % l + rank) % l) * Geometry.cdiv rows bm +
        tile % Geometry.cdiv rows bm < Geometry.cdiv (w * rows) bm := by
      rw [hcount]
      have h1 : ((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
          (tile / Geometry.cdiv rows bm % l + rank) % l) + 1 ≤ w := hswRank_lt
      have h2 := Nat.mul_le_mul_right (Geometry.cdiv rows bm) h1
      rw [Nat.add_mul, one_mul] at h2
      have h3 := Nat.mod_lt tile hper_pos
      omega
    have hfinal_fit : ((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
        (tile / Geometry.cdiv rows bm % l + rank) % l) * Geometry.cdiv rows bm +
        tile % Geometry.cdiv rows bm < 2^31 := lt_trans hfinal_lt hnr_fit
    have hswRankMul_fit : ((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
        (tile / Geometry.cdiv rows bm % l + rank) % l) * Geometry.cdiv rows bm < 2^31 := by omega
    have hcond : ((w / l : Nat) : Int) ≠ 1 := by exact_mod_cast single
    simp only [hcond, single, if_false]
    rw [← Int.ofNat_tdiv, fits hmRank_fit]
    have hmul1 : w32 ((↑(tile / Geometry.cdiv rows bm) : Int) * ↑(Geometry.cdiv rows bm)) =
        (↑(tile / Geometry.cdiv rows bm * Geometry.cdiv rows bm) : Int) := by
      exact_mod_cast fits hmRank_mul_fit
    rw [hmul1]
    have hsub : w32 ((tile : Int) - ↑(tile / Geometry.cdiv rows bm * Geometry.cdiv rows bm)) =
        (↑(tile % Geometry.cdiv rows bm) : Int) := by
      have heq : (tile : Int) - ↑(tile / Geometry.cdiv rows bm * Geometry.cdiv rows bm) =
          (↑(tile % Geometry.cdiv rows bm) : Int) := by
        have := Nat.div_add_mod tile (Geometry.cdiv rows bm)
        have hcomm : Geometry.cdiv rows bm * (tile / Geometry.cdiv rows bm) =
            tile / Geometry.cdiv rows bm * Geometry.cdiv rows bm := Nat.mul_comm _ _
        omega
      rw [heq]
      exact fits hintra_fit
    rw [hsub, ← Int.ofNat_tdiv, ← Int.ofNat_tmod, fits hmNode_fit, fits hmLocal_fit]
    have hadd1 : w32 ((↑(tile / Geometry.cdiv rows bm / l) : Int) + ↑(rank / l)) =
        (↑(tile / Geometry.cdiv rows bm / l + rank / l) : Int) := by
      exact_mod_cast fits hnodeSum_fit
    have hadd2 : w32 ((↑(tile / Geometry.cdiv rows bm % l) : Int) + (rank : Int)) =
        (↑(tile / Geometry.cdiv rows bm % l + rank) : Int) := by
      exact_mod_cast fits hlocalSum_fit
    rw [hadd1, hadd2, ← Int.ofNat_tmod, ← Int.ofNat_tmod, fits hswNode_fit, fits hswLocal_fit]
    have hmul2 : w32 ((↑((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l)) : Int) * (l : Int)) =
        (↑((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l) : Int) := by
      exact_mod_cast fits hswNodeMul_fit
    rw [hmul2]
    have hadd3 : w32 ((↑((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l) : Int) +
        ↑((tile / Geometry.cdiv rows bm % l + rank) % l)) =
        (↑((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
          (tile / Geometry.cdiv rows bm % l + rank) % l) : Int) := by
      exact_mod_cast fits hswRank_fit
    rw [hadd3]
    have hmul3 : w32 ((↑((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
        (tile / Geometry.cdiv rows bm % l + rank) % l) : Int) * ↑(Geometry.cdiv rows bm)) =
        (↑(((tile / Geometry.cdiv rows bm / l + rank / l) % (w / l) * l +
          (tile / Geometry.cdiv rows bm % l + rank) % l) * Geometry.cdiv rows bm) : Int) := by
      exact_mod_cast fits hswRankMul_fit
    rw [hmul3]
    exact_mod_cast fits hfinal_fit

/-- Under `Geometry.launchAccepts` and `Geometry.swizzleShapeBound`, executing the
quoted K17 swizzle statement at `rowEntry` agrees with signed-width `swizzle32`. -/
theorem source_swizzle32 (fixed : Bool) {w l rows bm rank n k bn bk group v tile : Nat}
    {sms : Fin (2^31)}
    (accepted : Geometry.launchAccepts w l rows bm rank n k bn bk sms = Bool.true)
    (swBound : Geometry.swizzleShapeBound w l rows bm)
    (tileLt : tile < Geometry.cdiv (w * rows) bm) :
    Geometry.sourceSwizzle (sourceBody fixed (w * rows) n k rank w bm bn bk group sms v l sms.isLt)
      (Geometry.rowEntry w l rank tile (Geometry.cdiv (w * rows) bm) (Geometry.cdiv rows bm)) =
      some (swizzle32 w l rows bm rank tile) := by
  -- The host check supplies the positive sizes behind the ported divisor checks.
  have host := accepted
  simp only [Geometry.launchAccepts, Bool.and_eq_true] at host
  obtain ⟨rankOk, hl, hr, hb, domain⟩ := (Geometry.hostAccepts_iff ..).mp host.1
  have hlw : l ≤ w := by
    rcases domain with e | ⟨_, d⟩
    · omega
    · exact Nat.le_of_dvd (by omega) d
  rw [Geometry.source_row (hl := hl) (hlw := hlw) (hr := hr) (hb := hb), swizzle32_exact accepted swBound tileLt]

#axiomsClean swizzle32_exact
#axiomsClean source_swizzle32
#print_trust_assumptions source_swizzle32


end
end VeriTile.Bench.T07.Persistent
