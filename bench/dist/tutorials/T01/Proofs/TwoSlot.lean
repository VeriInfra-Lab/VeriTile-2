import bench.dist.tutorials.T01.Proofs.SecondPublish
import bench.dist.tutorials.T01.Proofs.AppendixProjection

/-! The seven physical word events in the committed T01 prefix. Run the Appendix A
word instructions at their source-assigned CTA and signal slot for each item. -/
namespace VeriTile.Bench.T01.Fixed.TwoSlot
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests ScopeCheckTutorial01
open Execution HostSignals ConsumerOutput Retirement SecondTurn SecondPublish
set_option maxRecDepth 75000

/-- Place the hand-model SET on the same physical signal and role as its wait.
Reject a different counter, mode of operation or actor in the hand program. -/
def placeWord (prod : Bool) (item : Fin inputItems) (obs : Agent × Event) :
    Option (Agent × Event) := do
  match obs.2 with
  | .wait .. => placedWait prod item obs
  | .bump ⟨.word addr,.set,value,mode⟩ =>
    let .cta c := obs.1 | none
    guard (obs.1 = (if prod then Tutorial01.producer else Tutorial01.consumer))
    guard (addr = Tutorial01.signal)
    return (.cta ⟨c.rank,[Iteration.owner prod item]⟩,
      .bump ⟨.word {addr with offset := slot item},.set,value,mode⟩)
  | _ => none

/-- Derive the physical word script from the hand role's actual wait and SET.
The source host fixes the item's slot, PID and generation. -/
def roleWords (prod : Bool) (item : Fin inputItems) : Option VeriTile.Dist.Trace := do
  let script := if prod then Tutorial01.produce .eq (fun _ => .of .nat 0) (generation item)
    else Tutorial01.consume .eq (generation item)
  let patched := variant .sys .sys (script.map fun e => (e.actor,e.event))
  (AppendixProjection.words patched).mapM (placeWord prod item)

def item0 : Fin inputItems := ⟨0,by decide⟩

/-- The first two roles complete item zero. On item four the producer publishes,
and the consumer has reached only its wait; its retirement SET is still ahead. -/
def handPrefix : Option VeriTile.Dist.Trace := do
  let p0 ← roleWords Bool.true item0
  let c0 ← roleWords Bool.false item0
  let p4 ← roleWords Bool.true item4
  let c4 ← roleWords Bool.false item4
  return p0 ++ c0 ++ p4 ++ c4.take 1

private def word (offset : Nat) : Counter := .word ⟨.global 1,"signal",offset⟩
def publication (a : Agent) (slot value : Nat) : Agent × Event :=
  (a,.bump ⟨word slot,.set,value,.atomic .sys .release⟩)
/-- Across the full host item domain, place each hand role's initial wait and
final SET on its owning physical CTA, with the slot and generation computed
from the item number. This is a script statement; reachability is below. -/
theorem role_words (prod : Bool) (i : Fin inputItems) :
    let a := Agent.cta (Iteration.actor prod (if prod then 0 else 1) i)
    let threshold := if prod then emptyWord i else fullWord i
    roleWords prod i = some [(a,firstWait .eq 1 (slot i) threshold),
      publication a (slot i) (threshold+1)] := by
  cases prod <;> rfl'

def acquired (a : Agent) (slot : Nat) : Agent × Event := (a,firstWait .eq 1 slot 1)

/-- The actual full event history, including all CTA phase events and both
types of fence, through the consumer's second EQ1. -/
noncomputable def history := afterPublishTrace ++ [acquired consumer0 4]

/-- Complete word projection of the reached 38-choice prefix across both slots. -/
theorem words_of_run : ∃ (typed : DistState) (end_ : Config Cursor),
    install hostWords rawHost = .ok typed ∧
    Run (hostLaunch .eq physicalWriter) ((hostLaunch .eq physicalWriter).initial (Output.algorithmState typed))
      (SecondTurn.schedule ++ List.replicate 10 (.agent producer4) ++ [.agent consumer0]) end_ ∧
    end_.trace = history ∧ some (AppendixProjection.words end_.trace) = handPrefix ∧
    (AppendixProjection.words end_.trace).length = 7 := by
  obtain ⟨t,_,_,s,_,ins,_,_,_,_,_,_,_,_,run,_,_,tr,_⟩ := slot_four_publish_and_acquire
  refine ⟨t,s,ins,run,tr,?_,?_⟩ <;> rw [tr] <;> rfl'

/-- Replaying the full history admits precisely the two cross-PE publications.
Each physical queue word in the queried tile has the corresponding signed scope
edge. The same reader consumes both, but its producer PID and signal slot change. -/
theorem two_handoffs (k : Fin 128) :
    let q0 : Addr := ⟨.global 1,"queue",k.val⟩
    let q4 : Addr := ⟨.global 1,"queue",512+k.val⟩
    (∀ q, extract q [] history = some
      [⟨q,publication producer0 0 1,acquired consumer0 0⟩,
       ⟨q,publication producer4 4 1,acquired consumer0 4⟩]) ∧
    SyncEdge .global q0 (publication producer0 0 1) (acquired consumer0 0) ∧
    SyncEdge .global q4 (publication producer4 4 1) (acquired consumer0 4) := by
  refine ⟨fun q => ?_,?_,?_⟩
  · rfl'
  · apply scopeConsistent_sound .global [⟨_,_,_⟩] ?_ _ (List.mem_singleton_self _)
    rfl'
  · apply scopeConsistent_sound .global [⟨_,_,_⟩] ?_ _ (List.mem_singleton_self _)
    rfl'

#axiomsClean role_words
#axiomsClean words_of_run
#axiomsClean two_handoffs
#print_trust_assumptions words_of_run
#print_trust_assumptions two_handoffs
end VeriTile.Bench.T01.Fixed.TwoSlot
