import VeriTile.Dist.Eval.Mutants.GlobalOperand
import VeriTile.Dist.Eval.Mutants.Queue
import VeriTile.Dist.MbarrierRing
import VeriTile.TileLang.Scale.Mem
import tests.lean.dist.ScopeCheckTutorial01
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! E.2 (#265). The seven operators in the E.1 draft are proposals. Separate
output and scope failures from source restrictions and admission failures. -/
namespace VeriTile.Tests.DistEvalMutants
open VeriTile.Dist VeriTile.Dist.Explore VeriTile.Dist.Eval VeriTile.Dist.Eval.Queue

theorem remove_wait_refuted : ¬ ImplementsAll (launch (a07 Bool.true)) init
    (fun f => readOut f = some 42) := removed_wait.refutes

theorem early_read_refuted (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    ¬ ImplementsAll (launch (t01 cmp Bool.true)) init (fun f => readOut f = some 10) :=
  (early_read cmp hc).refutes

theorem original_outputs (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) (cs : Schedule) :
    (¬ Violates (launch (a07 Bool.false)) init cs (fun f => readOut f = some 42)) ∧
    (¬ Violates (launch (t01 cmp Bool.false)) init cs (fun f => readOut f = some 10)) :=
  ⟨no_bad_output _ _ a07_control cs, no_bad_output _ _ (t01_control cmp hc) cs⟩

-- Search independently of the explicit actor lists used by the proofs.
-- A stale zero is distinguishable from both the sentinel 99 and the sent value.
#guard (explore (X (a07 Bool.true)) init [("out", out)] 12).finals.contains [("out", some 0)]
#guard [Cmp.eq, .ge].all fun cmp =>
  (explore (X (t01 cmp Bool.true)) init [("out", out)] 34).finals.contains [("out", some 0)]

open ScopeCheckTutorial01

/-- Observe all three handoffs on the explorer's concrete two-round execution.
Also count the consumer helper fences to distinguish omission from the control. -/
def checkPairs (emptyOK : Bool) (helpers : Nat) (t : Trace) : Bool :=
  results t == some (expected Bool.true emptyOK) &&
  (extract slot [] t).map (scopeConsistent .global) == some emptyOK &&
  (t.filter (fun e => e.1 == c && e.2 == .fence .plain)).length == helpers

def witnessed (cmp : Cmp) (scope : Scope) (dropHelper : Bool) (test : Trace → Bool) : Prop :=
  let l := launch (reuse cmp scope dropHelper)
  ∃ f, Run l (l.initial init) ((rounds dropHelper).map Choice.agent) f ∧
    Complete f ∧ test f.trace = Bool.true

set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

/-- Only the empty handoff to the producer fails S5. The acquire reads 2.
The other two waits still pair with the producer's system releases. -/
theorem narrow_scope (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessed cmp .gpu Bool.false (checkPairs Bool.false 2) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

def scopeSpec (f : Config PC) : Prop :=
  (extract slot [] f.trace).map (scopeConsistent .global) = some Bool.true

theorem narrow_refuted (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    ¬ ImplementsAll (launch (reuse cmp .gpu Bool.false)) init scopeSpec := by
  obtain ⟨f, run, fin, pairs⟩ := narrow_scope cmp hc
  simp only [checkPairs, Bool.and_eq_true, beq_iff_eq] at pairs
  intro ok
  have accepted := ok.2 _ _ run fin
  unfold scopeSpec at accepted
  rw [pairs.1.2] at accepted
  contradiction

theorem original_pairs (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessed cmp .sys Bool.false (checkPairs Bool.true 2) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

/-- W2 grants no ordering to this helper. Removing just its consumer site
leaves all three scope checks passing in this replay. -/
theorem omit_fence_limit (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) :
    witnessed cmp .sys Bool.true (checkPairs Bool.true 0) := by
  apply checkedTrace
  rcases hc with rfl | rfl <;> decide +kernel

theorem omit_fence_output (cmp : Cmp) (hc : cmp = .eq ∨ cmp = .ge) (cs : Schedule) :
    ¬ Violates (launch (t01 cmp Bool.false Bool.true)) init cs (fun f => readOut f = some 10) :=
  no_bad_output _ _ (no_helper_control cmp hc) cs

open VeriTile.TileLang.Scale.Mem VeriTile.Dist.Primitive

/-- The default weak load emits the very same action with nc=True, even
though the peer-writer condition of E-TS5 is a separate source restriction. -/
theorem load_projection (nc : Bool) :
    lower .tileScale71e7145 (.ld nc) "gpu" "weak"
      { issuer := c, cells := [slot], src := [], dst := [], word := slot } =
      some (.lanes [[.access .load slot .plain]]) := by cases nc <;> rfl

def peerWriteLoad (t : Trace) : Bool :=
  t == [(p, .access .store slot .plain), (p, .access .store flag (.atomic .sys .release)),
        (c, .wait (.word flag) .ge 1 (.atomic .sys .acquire)), (c, .access .load slot .plain),
        (c, .access .store out .plain)]

/-- The noncoherent source proposal keeps the acquire. The peer store and
the load occur on one completed run. Both lowerings have the a07_control output. -/
theorem peer_writer :
    ∃ f, Run (launch (a07 Bool.false)) ((launch (a07 Bool.false)).initial init)
      ((List.replicate 5 p ++ List.replicate 7 c).map Choice.agent) f ∧
      Complete f ∧ peerWriteLoad f.trace = Bool.true := by
  apply checkedTrace
  decide +kernel

/-- E-TS5 on this fixture, with the load site selected by the source flag.
The clause excludes a peer writer anywhere in the same kernel. -/
def validLoad (nc : Bool) (t : Trace) : Prop :=
  nc = Bool.true → (p, Event.access .store slot .plain) ∉ t

theorem noncoherent_load :
    Violates (launch (a07 Bool.false)) init
      ((List.replicate 5 p ++ List.replicate 7 c).map Choice.agent)
      (fun f => validLoad Bool.true f.trace) := by
  obtain ⟨f, run, fin, trace⟩ := peer_writer
  refine ⟨f, run, fin, fun ok => ok rfl ?_⟩
  simp only [peerWriteLoad, beq_iff_eq] at trace
  rw [trace]
  simp

theorem coherent_load (t : Trace) : validLoad Bool.false t := by simp [validLoad]

open MbarrierRing

/-- At exactly two stages, the mutated consumer parity is definitionally
unchanged. Reuse the protocol theorem for both readings, every iteration
count and every reachable state. -/
theorem stage_modulus (n : Nat) (r : Reading) {s : State 2}
    (h : (upstream 2 (by decide) n r).Reachable s) :
    (upstream 2 (by decide) n r).NoPrematureRead s ∧
    (upstream 2 (by decide) n r).NoPrematureOverwrite s :=
  barrierPipe_safe 2 (by decide) n r h

#axiomsClean remove_wait_refuted
#axiomsClean early_read_refuted
#axiomsClean original_outputs
#axiomsClean narrow_scope
#axiomsClean narrow_refuted
#axiomsClean original_pairs
#axiomsClean omit_fence_limit
#axiomsClean omit_fence_output
#axiomsClean noncoherent_load
#axiomsClean coherent_load
#axiomsClean GlobalOperand.baseline
#axiomsClean GlobalOperand.rejected
#axiomsClean GlobalOperand.refutes
#axiomsClean GlobalOperand.completed
#axiomsClean load_projection
#axiomsClean peer_writer
#axiomsClean stage_modulus
#print_trust_assumptions remove_wait_refuted
#print_trust_assumptions early_read_refuted
#print_trust_assumptions noncoherent_load
#print_trust_assumptions GlobalOperand.rejected
#print_trust_assumptions GlobalOperand.refutes
#print_trust_assumptions GlobalOperand.completed
#print_trust_assumptions GlobalOperand.baseline
#print_trust_assumptions omit_fence_limit
#print_trust_assumptions narrow_scope
#print_trust_assumptions original_outputs
#print_trust_assumptions stage_modulus
end VeriTile.Tests.DistEvalMutants
