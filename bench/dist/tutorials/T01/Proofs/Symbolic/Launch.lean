import bench.dist.tutorials.T01.Proofs.ConsumerOutput

/-! Symbolic host entry for one launch of the repaired T01 quotation.
The source uses 16 producers and 4 consumers per rank, 32 slots and 128 lanes
per item. The host varies the number of ranks and the number of items. -/
namespace VeriTile.Bench.T01.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T01.Fixed

/-- At least two ranks make the producer remote. The lower item bound gives
each launched CTA a first iteration. The upper bound fits the largest
consumer SET into the signed 64-bit signal allocation. -/
structure Cfg where
  n : Nat
  D : Nat
  hRanks : 2 ≤ n
  hItems : 16 ≤ D
  fits : 2 * ((D + 31) / 32) < 2^63

abbrev CTA (g : Cfg) := Fin g.n × Fin 20
abbrev Item (g : Cfg) := Fin g.D
abbrev Lane := Fin tileWidth

def sig {n} (r : Fin n) (p : Nat) : Addr := ⟨.global r, "signal", p⟩

def ctaOf {g : Cfg} (q : CTA g) : Cta := ⟨q.1.val, [q.2.val]⟩
def ctaAgent {g : Cfg} (q : CTA g) : Agent := .cta (ctaOf q)

/-- The producer writes to the successor rank. -/
def nextRank (g : Cfg) (r : Fin g.n) : Fin g.n :=
  ⟨(r.val + 1) % g.n, Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt)⟩

/-- The destination's golden input is at the predecessor rank. -/
def prevRank (g : Cfg) (r : Fin g.n) : Fin g.n :=
  ⟨(r.val + g.n - 1) % g.n, Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt)⟩

theorem nextRank_val (g : Cfg) (r : Fin g.n) :
    (nextRank g r).val = (r.val + 1) % g.n := rfl

theorem prevRank_val (g : Cfg) (r : Fin g.n) :
    (prevRank g r).val = (r.val + g.n - 1) % g.n := rfl

theorem nextRank_prevRank (g : Cfg) (r : Fin g.n) :
    nextRank g (prevRank g r) = r := by
  apply Fin.ext
  rw [nextRank_val, prevRank_val, Nat.mod_add_mod,
    Nat.sub_add_cancel (by have := g.hRanks; omega), Nat.add_mod_right, Nat.mod_eq_of_lt r.isLt]

theorem prevRank_nextRank (g : Cfg) (r : Fin g.n) :
    prevRank g (nextRank g r) = r := by
  apply Fin.ext
  have h := g.hRanks
  rw [prevRank_val, nextRank_val,
    show (r.val + 1) % g.n + g.n - 1 = (r.val + 1) % g.n + (g.n - 1) by omega,
    Nat.mod_add_mod, show r.val + 1 + (g.n - 1) = r.val + g.n by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt r.isLt]

theorem nextRank_ne (g : Cfg) (r : Fin g.n) : nextRank g r ≠ r := by
  intro h
  have he := congrArg Fin.val h
  rw [nextRank_val] at he
  have := g.hRanks
  by_cases hlt : r.val + 1 < g.n
  · rw [Nat.mod_eq_of_lt hlt] at he
    omega
  · rw [show r.val + 1 = g.n by omega, Nat.mod_self] at he
    omega

/-- Supply the item count to the original kernel's runtime loop bound. -/
def entryState (g : Cfg) (pid : Nat) : BlockState :=
  { (default : BlockState) with pids := fun _ => pid }.setReg
    "num_inputs" .int [] ⟨fun _ => Int.ofNat g.D⟩

/-- A finite FP32 fixture with different input values on rank zero and
the other ranks. Signals are the natural projection of host zeros. -/
noncomputable def typedFixture (g : Cfg) : DistState :=
  { DistState.single { entryState g 0 with numPids := fun ax => if ax = 0 then 20 else 1 }
      with numRanks := g.n, cell := fun p =>
      match p.region.name, p.space with
      | "signal", _ => .of .nat 0
      | "queue", _ => .of .fp32 (some (-1 : ℝ))
      | "input", .global 0 => .of .fp32 (some (11 : ℝ))
      | "input", _ => .of .fp32 (some (29 : ℝ))
      | _, _ => .of .fp32 (some (0 : ℝ)) }

noncomputable def hostState (g : Cfg) := Output.algorithmState (typedFixture g)

/-- Each of the twenty CTAs on each rank starts at the actual fixed body. -/
noncomputable def hostLaunch (g : Cfg) (reading : DL.WaitReading) (w : CellWrites) :
    Launch Cursor where
  program a := agentProgram { (launchArgs reading g.n a.rankOf 0) with agent := a }
  start a := match a with
    | .cta ⟨r, [pid]⟩ =>
      if r < g.n ∧ pid < producers + consumers then some (body g.n r).start else none
    | _ => none
  symm := (launchArgs reading g.n 0 0).symmetric
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun c => match c with | .phase c _ => some [.cta c] | _ => none
  cells := w

/-- Entry geometry, local registers, and zero signals. Payload values are
constrained separately by the output theorem. -/
def HostInit (g : Cfg) (initial : DistState) : Prop :=
  initial.numRanks = g.n ∧
  (∀ q : CTA g, DistState.SameLocal (ctaAgent q) (hostState g) initial) ∧
  (∀ (d : Fin g.n) (p : Fin slots),
    (initial.cell (sig d p.val)).readAs .nat = some 0)

def OutputMatches (g : Cfg) (initial final : DistState) : Prop :=
  ∀ (r : Fin g.n) (i : Item g) (k : Lane),
    final.cell ⟨.global r.val, "output", i.val * tileWidth + k.val⟩ =
      initial.cell ⟨.global ((r.val + g.n - 1) % g.n), "input", i.val * tileWidth + k.val⟩

theorem hostInit_hostState (g : Cfg) : HostInit g (hostState g) :=
  ⟨rfl, fun _ => rfl, fun _ _ => rfl⟩

theorem finiteInput_hostState (g : Cfg) (d : Fin g.n) (i : Item g) (k : Lane) :
    ∃ v : ℝ, (hostState g).cell
      ⟨.global ((d.val + g.n - 1) % g.n), "input", i.val * tileWidth + k.val⟩ = .real v := by
  cases (d.val + g.n - 1) % g.n with
  | zero => exact ⟨11, rfl⟩
  | succ r => exact ⟨29, rfl⟩

theorem hostLaunch_start (g : Cfg) (rd : DL.WaitReading) (w : CellWrites) (q : CTA g) :
    (hostLaunch g rd w).start (ctaAgent q) = some (body g.n q.1.val).start := by
  change (if q.1.val < g.n ∧ q.2.val < producers + consumers then some _ else none) = _
  exact if_pos ⟨q.1.isLt, q.2.isLt⟩

def signedCfg : Cfg := ⟨2, 2025, by decide, by decide, by decide⟩
def threeCfg : Cfg := ⟨3, 2049, by decide, by decide, by decide⟩

/-- Compare the inputs, launch and output predicate pointwise at the
two-rank fixture. This is an entry check only. -/
theorem signed_entry (rd : DL.WaitReading) (w : CellWrites) (a : Agent)
    (before after : DistState) (pid : Nat) :
    entryState signedCfg pid = Fixed.entryState pid ∧
    typedFixture signedCfg = Execution.typedFixture ∧
    hostState signedCfg = Execution.hostState ∧
    (hostLaunch signedCfg rd w).start a = (Execution.hostLaunch rd w).start a ∧
    (hostLaunch signedCfg rd w).program a = (Execution.hostLaunch rd w).program a ∧
    (OutputMatches signedCfg before after ↔ Fixed.OutputMatches 2 before after) :=
  ⟨rfl, rfl, rfl, rfl, rfl, Iff.rfl⟩

/-- The third rank starts its final CTA. Rank one's predecessor and
successor are distinct, and a 65th generation is present on slot zero. -/
theorem three_entry (rd : DL.WaitReading) :
    HostInit threeCfg (hostState threeCfg) ∧
    (hostLaunch threeCfg rd ConsumerOutput.physicalWriter).start (.cta ⟨2,[19]⟩) =
      some (body 3 2).start ∧
    (prevRank threeCfg (1 : Fin 3)).val = 0 ∧ (nextRank threeCfg (1 : Fin 3)).val = 2 ∧
    (hostState threeCfg).cell ⟨.global (prevRank threeCfg (1 : Fin 3)).val, "input", 2048 * tileWidth⟩ =
      .real 11 ∧
    (hostState threeCfg).cell ⟨.global (nextRank threeCfg (1 : Fin 3)).val, "input", 2048 * tileWidth⟩ =
      .real 29 ∧
    2048 < threeCfg.D ∧ generation 2048 = 64 ∧ slot 2048 = 0 :=
  ⟨hostInit_hostState _, rfl, rfl, rfl, rfl, rfl, by decide, rfl, rfl⟩

#axiomsClean nextRank_val
#print_trust_assumptions nextRank_val
#axiomsClean prevRank_val
#print_trust_assumptions prevRank_val
#axiomsClean nextRank_prevRank
#print_trust_assumptions nextRank_prevRank
#axiomsClean prevRank_nextRank
#print_trust_assumptions prevRank_nextRank
#axiomsClean nextRank_ne
#print_trust_assumptions nextRank_ne
#axiomsClean hostInit_hostState
#print_trust_assumptions hostInit_hostState
#axiomsClean finiteInput_hostState
#print_trust_assumptions finiteInput_hostState
#axiomsClean hostLaunch_start
#print_trust_assumptions hostLaunch_start
#axiomsClean signed_entry
#print_trust_assumptions signed_entry
#axiomsClean three_entry
#print_trust_assumptions three_entry

end VeriTile.Bench.T01.Symbolic
