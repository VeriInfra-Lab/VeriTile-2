import VeriTile.Dist.ScopeCheck
import tests.lean.dist.Tutorial01

namespace VeriTile.Tests.ScopeCheckTutorial01
open VeriTile.Dist VeriTile.Tests.Tutorial01

/-- One slot, two rounds, in the public hand-transcribed tutorial's program order. -/
def original (cmp : Cmp) : Trace :=
  let input := fun i => VeriTile.Triton.MemCell.of .nat (i + 10)
  ([0, 1].flatMap fun q => produce cmp input q ++ consume cmp q).map fun e => (e.actor, e.event)

/-- Appendix A changes both word waits and inserts a CUDA helper immediately before each
notify. W2 models the unadmitted fence helper without a synchronization guarantee. -/
def variant (producerScope consumerScope : Scope) (t : Trace) : Trace := t.flatMap fun (a, e) =>
  match e with
  | .wait (.word p) cmp n (.atomic _ .acquire) =>
    [(a, .wait (.word p) cmp n (.atomic (if a = producer then producerScope else consumerScope) .acquire))]
  | .bump ⟨.word _, .set, _, _⟩ => [(a, .fence .plain), (a, e)]
  | _ => [(a, e)]

private def enabled (cmp : Cmp) (v n : Nat) : Bool :=
  have : Decidable (cmp.holds v n) := by cases cmp <;> unfold Cmp.holds <;> infer_instance
  decide (cmp.holds v n)

/-- Replay every counter wait, including CTA phases. A word wait relies on the most
recent writer of the same word. The first empty wait reads the initial zero and has
no peer writer. A disabled wait rejects the interleaving, including when a notify is missing. -/
def extract (payload : Addr) (prefixTrace : Trace) : Trace → Option (List ScopeReliance)
  | [] => some []
  | (a, e) :: rest => do
    let mut pair := []
    if let .wait c cmp target _ := e then
      if !enabled cmp (Counter.value (fun _ => 0) prefixTrace c) target then failure
      if let .word _ := c then
        if let some writer := prefixTrace.reverse.find? (fun x => x.2.bump?.any (fun b => b.counter == c)) then
          pair := [⟨payload, writer, (a, e)⟩]
    return pair ++ (← extract payload (prefixTrace ++ [(a,e)]) rest)

/-- For each real word handoff record the writer, the peer, the threshold and
whether the signed checker pairs its scopes for the queue cell. -/
def results (t : Trace) : Option (List (Agent × Agent × Nat × Bool)) := do
  return (← extract queue [] t).filterMap fun pair =>
    match pair.reader.2 with
    | .wait _ _ n _ => some (pair.writer.1, pair.reader.1, n, scopeConsistent .global [pair])
    | _ => none

def expected (fullOK emptyOK : Bool) : List (Agent × Agent × Nat × Bool) :=
  [(producer, consumer, 1, fullOK), (consumer, producer, 2, emptyOK), (producer, consumer, 3, fullOK)]

theorem original_handoffs : ∀ cmp ∈ [Cmp.eq, .ge],
    results (original cmp) = some (expected false false) := by decide

theorem appendix_handoffs : ∀ cmp ∈ [Cmp.eq, .ge],
    results (variant .sys .sys (original cmp)) = some (expected true true) := by decide

theorem original_scope_inconsistent :
    ((extract queue [] (original .eq)).map (scopeConsistent .global)) = some false := by decide

theorem appendix_scope_consistent :
    ((extract queue [] (variant .sys .sys (original .eq))).map (scopeConsistent .global)) = some true := by decide

example : results (variant .gpu .sys (original .eq)) = some (expected true false) := by decide
example : results (variant .sys .gpu (original .eq)) = some (expected false true) := by decide

/-- Omit the consumer's empty publication. The next producer wait cannot read 2. -/
example : extract queue [] ((original .eq).filter fun (a,e) => !(a == consumer &&
    e == (notify consumer 2).event)) = none := by rfl

#print axioms original_scope_inconsistent
#print axioms original_handoffs
#print axioms appendix_handoffs
#print axioms appendix_scope_consistent
end VeriTile.Tests.ScopeCheckTutorial01
