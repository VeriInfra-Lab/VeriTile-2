import VeriTile.Dist.Eval.Counterexample

/-! Two-rank, one-word event fixtures for E.2. Project the small nonnegative
values to naturals (including the initial tail). These are hand transcriptions,
not a claim about all input tensors or a source-to-S4 translation. -/
namespace VeriTile.Dist.Eval.Queue
open Explore
open VeriTile.Triton (MemCell)

def pc0 : Cta := ⟨0, [0]⟩
def pc1 : Cta := ⟨1, [16]⟩
def p : Agent := .cta pc0
def c : Agent := .cta pc1
def flag : Addr := ⟨.global 1, "signal", 0⟩
def slot : Addr := ⟨.global 1, "queue", 0⟩
def out : Addr := ⟨.global 1, "output", 0⟩

abbrev Instr := Option MemCell → Emission
abbrev PC := Nat × Option MemCell
structure Pair where
  send : List Instr
  recv : List Instr

def load : Instr := fun _ => ⟨c, .access .load slot .plain, .noValue⟩
def save : Instr := fun v => ⟨c, .access .store out .plain, .store (v.getD (.of .nat 99))⟩
def store (n : Nat) : Instr := fun _ => ⟨p, .access .store slot .plain, .store (.of .nat n)⟩
def wait (a : Agent) (cmp : Cmp) (n : Nat) : Instr := fun _ =>
  ⟨a, .wait (.word flag) cmp n (.atomic .sys .acquire), .noValue⟩

/-- LIT-a07, collapsing each rank to its one active lane. -/
def a07 (dropWait : Bool) : Pair :=
  ⟨[store 42, fun _ => ⟨p, .access .store flag (.atomic .sys .release), .store (.of .nat 1)⟩],
    (if dropWait then [] else [wait c .ge 1]) ++ [load, save]⟩

/-- T01 Appendix A. The helper before notify is plain under W2. -/
def publish (a : Agent) (cta : Cta) (n : Nat) (phase : Nat := 1)
    (omitHelper : Bool := false) (omitShmem : Bool := false) : List Instr :=
  [fun _ => ⟨a, .bump ⟨.phase cta 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
   fun _ => ⟨a, .wait (.phase cta 0) .ge phase (.atomic .cta .acquire), .noValue⟩] ++
  (if omitShmem then [] else [fun _ => ⟨a, .fence (.shmem .release), .noValue⟩]) ++
  (if omitHelper then [] else [fun _ => ⟨a, .fence .plain, .noValue⟩]) ++
  [fun _ => ⟨a, .bump ⟨.word flag, .set, n, .atomic .sys .release⟩, .noValue⟩]

def t01 (cmp : Cmp) (early : Bool) (dropHelper : Bool := false) (dropWait : Bool := false)
    (dropProdShmem : Bool := false) (dropConsShmem : Bool := false) : Pair :=
  ⟨[wait p cmp 0, store 10] ++ publish p pc0 1 (omitShmem := dropProdShmem),
    (if dropWait then [load] else if early then [load, wait c cmp 1] else [wait c cmp 1, load]) ++
      [save] ++ publish c pc1 2 1 (omitHelper := dropHelper) (omitShmem := dropConsShmem)⟩

/-- Only a load binds the payload register. In particular the result of a
subsequent word wait must not clobber a speculatively loaded zero. -/
def program (q : Pair) (a : Agent) : AgentProgram PC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    match (if a = p then q.send else q.recv)[pc.1]? with
    | none => .finish
    | some k =>
      let e := k pc.2
      .emitGroup e [] fun vs => (pc.1 + 1, match e.event, vs with
        | .access .load .., [v] => v
        | _, _ => pc.2)

def launch (q : Pair) : Launch PC where
  program := program q
  start a := if a = p ∨ a = c then some (0, none) else none
  symm _ := true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster k := if k = .phase pc0 0 then some [p] else if k = .phase pc1 0 then some [c] else none
  cells := {
    put := DistState.putCell
    read_same := DistState.cell_putCell
    read_other s _ _ v h := DistState.cell_putCell_ne s h v
    local_frame s _ _ a := by cases a <;> rfl
    commute s _ _ u v h := DistState.putCell_commute s h u v }

def X (q : Pair) : Explorable (launch q) where
  agents := [p, c]
  starts a h := by
    by_cases e : a = p ∨ a = c
    · rcases e with rfl | rfl <;> simp
    · simp [launch, e] at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [launch, program]

def init : DistState :=
  [(flag, 0), (slot, 0), (out, 99)].foldl
    (fun s e => s.putCell e.1 (.of .nat e.2)) (DistState.single default)

def readOut (f : Config PC) := (f.mem.cell out).readAs .nat

/-- Each instruction takes a segment and a group, then one final segment.
Run the consumer's load first, then all producer steps, then the consumer suffix. -/
def earlySchedule (q : Pair) : List Agent :=
  [c, c] ++ List.replicate (2 * q.send.length + 1) p ++ List.replicate (2 * q.recv.length - 1) c

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1600000 in
theorem removed_wait :
    Violates (launch (a07 true)) init ((earlySchedule (a07 true)).map Choice.agent)
      (fun f => readOut f = some 42) :=
  replay_violates (X _) init _ readOut (seen := 0) (by decide +kernel) (by decide)

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1600000 in
theorem early_read (cmp : Cmp) (h : cmp = .eq ∨ cmp = .ge) :
    Violates (launch (t01 cmp true)) init ((earlySchedule (t01 cmp true)).map Choice.agent)
      (fun f => readOut f = some 10) := by
  apply replay_violates (X _) init _ readOut (seen := 0)
  · rcases h with rfl | rfl <;> decide +kernel
  · decide

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1600000 in
theorem t01_removed_wait (cmp : Cmp) (h : cmp = .eq ∨ cmp = .ge) :
    Violates (launch (t01 cmp false (dropWait := true))) init
      ((earlySchedule (t01 cmp false (dropWait := true))).map Choice.agent)
      (fun f => readOut f = some 10) := by
  apply replay_violates (X _) init _ readOut (seen := 0)
  · rcases h with rfl | rfl <;> decide +kernel
  · decide

/-- Two rounds reuse the same slot. The first empty wait is on the initial
value, so only the second can expose a scope mismatch with the consumer. -/
def reuse (cmp : Cmp) (prodScope : Scope) (omitHelper : Bool)
    (omitProdShmem : Bool := false) (omitConsShmem : Bool := false) : Pair :=
  ⟨[0,1].flatMap fun i =>
      [fun _ => ⟨p, .wait (.word flag) cmp (2*i) (.atomic prodScope .acquire), .noValue⟩,
       store (10+i)] ++ publish p pc0 (2*i+1) (i+1) false omitProdShmem,
   [0,1].flatMap fun i =>
      [wait c cmp (2*i+1), load, save] ++ publish c pc1 (2*i+2) (i+1) omitHelper omitConsShmem⟩

def rounds (omitHelper : Bool)
    (omitProdShmem : Bool := false) (omitConsShmem : Bool := false) : List Agent :=
  let prodSteps := if omitProdShmem then 12 else 14
  let consSteps := (if omitHelper then 14 else 16) - (if omitConsShmem then 2 else 0)
  let round := List.replicate prodSteps p ++ List.replicate consSteps c
  round ++ round ++ [p, c]

/-- Check a property of the actual history, including all enabled waits. -/
theorem checkedTrace (q : Pair) (actors : List Agent) (test : Trace → Bool)
    (ok : (replay (X q) actors ((launch q).initial init)).any (fun f => test f.trace) = true) :
    ∃ f, Run (launch q) ((launch q).initial init) (actors.map Choice.agent) f ∧
      Complete f ∧ test f.trace = true := by
  cases h : replay (X q) actors ((launch q).initial init) with
  | none => simp [h] at ok
  | some f =>
    have run := replay_sound (X q) ((X q).within_initial init) h
    exact ⟨f, run.1, run.2, by simpa [h] using ok⟩

def checkAll (q : Pair) (v : Nat) : Bool :=
  let r := explore (X q) init [("out", out)] 34
  !r.truncated && r.finals == [[("out", some v)]]

/-- No completed schedule can violate this output property. Existence of
a final observation is also required by the singleton check. -/
theorem no_bad_output (q : Pair) (v : Nat) (h : checkAll q v = true) (cs : Schedule) :
    ¬ Violates (launch q) init cs (fun f => readOut f = some v) := by
  simp only [checkAll, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at h
  rintro ⟨f, run, fin, bad⟩
  have mem := explore_complete (X q) h.1 run fin
  rw [h.2, List.mem_singleton] at mem
  exact bad (by simpa [observe, readOut] using mem)

set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

theorem a07_control : checkAll (a07 false) 42 = true := by decide +kernel

theorem t01_control (cmp : Cmp) (h : cmp = .eq ∨ cmp = .ge) :
    checkAll (t01 cmp false) 10 = true := by
  rcases h with rfl | rfl <;> decide +kernel

theorem no_helper_control (cmp : Cmp) (h : cmp = .eq ∨ cmp = .ge) :
    checkAll (t01 cmp false true) 10 = true := by
  rcases h with rfl | rfl <;> decide +kernel

theorem no_shmem_control (cmp : Cmp) (h : cmp = .eq ∨ cmp = .ge)
    (dropProdShmem dropConsShmem : Bool) :
    checkAll (t01 cmp false (dropProdShmem := dropProdShmem) (dropConsShmem := dropConsShmem))
      10 = true := by
  cases dropProdShmem <;> cases dropConsShmem
  · exact t01_control cmp h
  · rcases h with rfl | rfl <;> decide +kernel
  · rcases h with rfl | rfl <;> decide +kernel
  · rcases h with rfl | rfl <;> decide +kernel

end VeriTile.Dist.Eval.Queue
