import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.P2P
open VeriTile.Triton (MemCell)
open VeriTile.Dist VeriTile.Dist.Explore

def issuer (pid : Nat) : Agent := .cta ⟨0, [pid]⟩

def buf (r i : Nat) : Addr := ⟨.global r, "buf", i⟩

def oneWord (pid : Nat) : Transfer :=
  ⟨[buf 1 pid], [buf 0 pid], Bool.false,
   some ⟨.delivered (issuer pid), .add, 1, .shmem .release⟩⟩

namespace Smoke

set_option maxHeartbeats 600000
set_option maxRecDepth 10000

def reader : Agent := .cta ⟨0, [1]⟩
def target : Addr := ⟨.global 0, "out", 0⟩

/-- An observer of the completion boundary. This is a proxy for ordering the
later typed copy after return, not a separate signal instruction in root 55. -/
def boundary : Event := .wait (.delivered (issuer 0)) .ge 1 (.shmem .acquire)

abbrev PC := Nat × Option MemCell

def program (a : Agent) : AgentProgram PC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    if a = issuer 0 then
      if pc.1 = 0 then .emitGroup ⟨a, .initiate (oneWord 0), .noValue⟩ [] (fun _ => (1, none))
      else .finish
    else match pc with
      | (0, _) => .emitGroup ⟨a, boundary, .noValue⟩ [] (fun _ => (1, none))
      | (1, _) => .emitGroup ⟨a, .access .load (buf 0 0) .plain, .noValue⟩ []
          (fun xs => (2, xs.head?.join))
      | (2, some v) => .emitGroup ⟨a, .access .store target .plain, .store v⟩ [] (fun _ => (3, none))
      | _ => .finish

def fixture (ordered : Bool) : Launch PC where
  program := program
  start a := if a = issuer 0 then some (0, none)
    else if a = reader then some (if ordered then 0 else 1, none) else none
  symm n := n == "buf"
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := {
    put := DistState.putCell
    read_same := DistState.cell_putCell
    read_other s _ _ v h := DistState.cell_putCell_ne s h v
    local_frame s p v a := by
      unfold DistState.SameLocal DistState.view
      cases a <;> rfl
    commute s _ _ u v h := DistState.putCell_commute s h u v }

def agents (ordered : Bool) : Explorable (fixture ordered) where
  agents := [issuer 0, reader]
  starts a h := by
    by_cases e : a = issuer 0
    · simp [e]
    by_cases r : a = reader
    · simp [r]
    simp [fixture, e, r] at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [fixture, program]

/-- Natural-number encoding of three distinct raw word patterns. -/
def initial : DistState :=
  (((DistState.single default).putCell (buf 1 0) (.of .nat 0x3f80)).putCell
    (buf 0 0) (.of .nat 0)).putCell target (.of .nat 0xffff)

def obs : List (String × Addr) := [("stage", buf 0 0), ("target", target)]
def seen (word : Nat) : Observation := [("stage", some 0x3f80), ("target", some word)]

-- Keep fast, directly mutable client checks alongside the checked Run proofs.
#guard
  let result := explore (agents true) initial obs 11
  !result.truncated && result.finals == [seen 0x3f80] && result.deadlocks.isEmpty

#guard
  let result := explore (agents false) initial obs 11
  !result.truncated && result.finals.contains (seen 0) && result.finals.contains (seen 0x3f80)

theorem ordered_final {cs f} (run : Run (fixture true) ((fixture true).initial initial) cs f)
    (done : Complete f) : observe obs f = seen 0x3f80 := by
  have exhaustive : (explore (agents true) initial obs 11).truncated = false := by decide +kernel
  have one : (explore (agents true) initial obs 11).finals = [seen 0x3f80] := by decide +kernel
  have mem := explore_complete (agents true) exhaustive run done
  rwa [one, List.mem_singleton] at mem

theorem without_wait : ∃ cs f, Run (fixture false) ((fixture false).initial initial) cs f ∧
    Complete f ∧ observe obs f = seen 0 := by
  apply explore_sound (agents false) (fuel := 11) (reduce := false)
  decide +kernel

theorem wait_fires : ∃ cs f, Run (fixture true) ((fixture true).initial initial) cs f ∧
    Complete f ∧ (reader, boundary) ∈ f.trace ∧ observe obs f = seen 0x3f80 := by
  have ex : ∃ r ∈ leaves (agents true) false 11 ((fixture true).initial initial),
      r.2.2 = .complete ∧ (reader, boundary) ∈ r.2.1.trace := by decide +kernel
  obtain ⟨⟨cs, f, st⟩, mem, done, fired⟩ := ex
  obtain ⟨run, fin, -⟩ := leaves_sound (agents true) ((agents true).within_initial initial) mem
  exact ⟨cs, f, run, fin done, fired, ordered_final run (fin done)⟩

#axiomsClean ordered_final
#axiomsClean without_wait
#axiomsClean wait_fires
#print_trust_assumptions ordered_final
#print_trust_assumptions without_wait

end Smoke
end VeriTile.Bench.P2P
