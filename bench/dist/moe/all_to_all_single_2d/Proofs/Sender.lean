import bench.dist.moe.all_to_all_single_2d.Proofs.Grid
import Mathlib.Tactic.FinCases

/-! Unsigned D1:58–72 (#1472). Lower the compiler's sender nodes on two
unequal split vectors, without a route-specific operand evaluator. The
sequential regions use `stepStmts`, the compiled bounds drive the frontend
iteration bindings, and `lowerSite` consumes the resulting registers.
This checks all cuts of the sender in these fixtures. It does not run the
copy root, or establish a general S4 translation of the distributed body. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Sender
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

/-- Contiguous BF16 allocation ABI. Local pointers already use element offsets.
Both the base address and the byte count come from the evaluated site. -/
def bf16Range (_ : BlockState) (base : Addr) (byteOff : Option Nat) (bytes : Nat) :
    Option (List Addr) := do
  guard (byteOff.isNone && bytes % 2 == 0)
  guard (base.region == "send_buf" || base.region == "recv_buf")
  return (List.range (bytes / 2)).map fun k => { base with offset := base.offset + k }

/-- As in the original source check, take E-NV16 participation and uniformity
for this CTA-wide block put as given. No other collective is admitted. -/
def args (p : Params) (s : Fin p.W) (pid : Nat) : LaunchArgs where
  agent := HostBarrier.sendAgent s pid
  numRanks := p.W
  symmetric := isSymm
  waitReading := .eq
  order _ _ := Equiv.refl _
  wholeCta := Bool.true
  byteRange := bf16Range
  collectiveReady := fun c => match c with
    | .copy (.put Bool.true) .. => Bool.true
    | _ => Bool.false

noncomputable def view (p : Params) (s : Fin p.W) (sms pid : Nat) : BlockState :=
  { (default : BlockState) with
    pids := fun ax => if ax = 0 then pid else 0
    numPids := fun ax => if ax = 0 then sms else 1
    mem := fun reg k =>
      if reg = "input_splits" then
        if hk : k < p.W then .of .int (p.count s ⟨k, hk⟩) else .of .int (-1)
      else .of .bf16 none }

open private stepPrefixStmt stepPrefixStmt_eq stepPrefixCode iterationBindings lowerSite
  from VeriTile.Dist.Frontend.TritonDist.Segments

/- Kernel reduction gets stuck on well-founded statement recursion. Unfold
only the two-lane scan loop and the conditional through proven equations;
all other statements take their usual frontend semantics. -/
private abbrev Eval := List Stmt → BlockState → Option BlockState

private noncomputable def fastStep (run : Eval) (stmt : Stmt) (s : BlockState) :
    Option BlockState :=
  match stmt with
  | .forRange idx 0 2 1 body => do
    let t ← run body (s.setReg idx .nat [] (Tile.scalar 0))
    run body (t.setReg idx .nat [] (Tile.scalar 1))
  | .ifThen cond body => do
    let c ← evalOp cond s
    if c.data PUnit.unit then run body s else some s
  | st => stepPrefixStmt st s

private noncomputable def fastCode (run : Eval) : Eval
  | [], s => some s
  | stmt :: rest, s => do fastCode run rest (← fastStep run stmt s)

private theorem fastStep_eq (stmt : Stmt) (s : BlockState) :
    fastStep stepStmts stmt s = stepStmt stmt s := by
  unfold fastStep
  split
  · rw [stepStmt, stepForRangeAux]
    simp only [Nat.one_ne_zero, ↓reduceIte, Nat.zero_lt_succ, Nat.zero_add]
    split
    · rw [stepForRangeAux]
      simp only [Nat.one_ne_zero, ↓reduceIte, Nat.lt_succ_self]
      split <;> simp_all
    · simp_all
  · rw [stepStmt]
  · apply stepPrefixStmt_eq

private theorem fastCode_eq {run : Eval} (hr : run = stepStmts) : fastCode run = stepStmts := by
  subst run
  funext code s
  induction code generalizing s with
  | nil => simp [fastCode]
  | cons stmt rest ih =>
    rw [fastCode, fastStep_eq, stepStmts]
    cases stepStmt stmt s <;> simp [ih]

private noncomputable def cutLoop (run : Eval) (a : LaunchArgs) (code : List Stmt) (site : CallSite) :
    List Stmt → Cursor → BlockState → Option (List Transfer)
  | [], _, _ => some []
  | bind :: rest, pc, b => do
    let nextState ← run (bind :: code) b
    let (next, [.emit ⟨.mk (.initiate t) none, [], none⟩]) ← lowerSite a pc nextState site | none
    guard (next.deliveredCount == pc.deliveredCount + 1)
    return t :: (← cutLoop run a code site rest next nextState)

private noncomputable def execute (run : Eval) (p : Params) (s : Fin p.W) (sms pid : Nat) :
    Option (List Transfer) := do
  let root := all_to_all_single_2d_kernel "send_buf" "recv_buf" "input_splits" "output_splits"
    s p.W p.M p.H 2
  let [.code init, .loop idx bounds [.code code, .site site]] := root.nodes | none
  let st ← run init (view p s sms pid)
  let bindings ← iterationBindings st idx bounds
  cutLoop run (args p s pid) code site bindings root.start st

noncomputable def lower (p : Params) (s : Fin p.W) (sms pid : Nat) :=
  execute stepStmts p s sms pid

/-- Both ranks have a self-route of one row and a remote route of two.
The second rank's destination slot starts at cell 4. -/
def two : Params := ⟨2, 2, 2, fun s d => if s = d then 1 else 2⟩

set_option maxRecDepth 32000 in
set_option maxHeartbeats 5000000 in
/-- D1:58–72, one CTA per rank. Two initiations share a delivery counter. -/
theorem shared (s : Fin 2) : lower two s 1 0 = some (Grid.planned two s 1 0) := by
  unfold lower
  rw [← fastCode_eq (fastCode_eq (fastCode_eq rfl))]
  fin_cases s <;> rfl'

set_option maxRecDepth 32000 in
set_option maxHeartbeats 7000000 in
/-- Three CTAs per rank. The third evaluates its split scan but emits no put. -/
theorem wide (s : Fin 2) (pid : Fin 3) :
    lower two s 3 pid = some (Grid.planned two s 3 pid) := by
  unfold lower
  rw [← fastCode_eq (fastCode_eq (fastCode_eq rfl))]
  fin_cases s <;> fin_cases pid <;> rfl'

/-- Every physical CTA must lower, including those that emit no transfer.
Unused role indices in a narrow launch have no active program. -/
def Ready (p : Params) (sms : Nat) : Prop :=
  ∀ s : Fin p.W, ∀ pid : Fin sms, (lower p s sms pid).isSome = Bool.true

noncomputable def table (p : Params) (sms : Nat) (ok : Ready p sms) : Grid.Routes p :=
  fun s i => if hi : i.val < sms then (lower p s sms i).get (ok s ⟨i, hi⟩) else []

noncomputable def launch (p : Params) (sms : Nat) (w : CellWrites) (ok : Ready p sms) :=
  Grid.withRoutes p sms w (table p sms ok)

theorem ready_shared : Ready two 1 := by
  intro s i
  fin_cases i
  exact congrArg Option.isSome (shared s)

theorem ready_wide : Ready two 3 := by
  intro s i
  exact congrArg Option.isSome (wide s i)

private theorem lifted (sms : Nat) (pos : 0 < sms) (ok : Ready two sms)
    (agree : ∀ s : Fin 2, ∀ i : Fin sms,
      lower two s sms i = some (Grid.planned two s sms i)) :
    table two sms ok = Grid.routes two sms := by
  funext s i
  unfold table Grid.routes
  split
  next hi => exact Option.get_of_eq_some _ (agree s ⟨i,hi⟩)
  next hi =>
    have empty : Grid.targets two.W sms i = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro d h
      simp only [Grid.targets, List.mem_filter, beq_iff_eq] at h
      exact hi (h.2 ▸ Nat.mod_lt d.val pos)
    simp [Grid.planned, empty]

theorem launch_shared (w : CellWrites) :
    launch two 1 w ready_shared = Grid.launch two 1 w := by
  unfold launch Grid.launch
  rw [lifted 1 (by decide) ready_shared (fun s pid => by fin_cases pid; exact shared s)]

theorem launch_wide (w : CellWrites) :
    launch two 3 w ready_wide = Grid.launch two 3 w := by
  unfold launch Grid.launch
  rw [lifted 3 (by decide) ready_wide wide]

#axiomsClean ready_shared
#axiomsClean ready_wide
#axiomsClean lifted
#axiomsClean launch_shared
#axiomsClean launch_wide
#print_trust_assumptions launch_shared
#print_trust_assumptions launch_wide

#axiomsClean fastStep_eq
#axiomsClean fastCode_eq
#axiomsClean shared
#axiomsClean wide
#print_trust_assumptions shared
#print_trust_assumptions wide

end VeriTile.Bench.MoeAllToAllSingle2D.Sender
