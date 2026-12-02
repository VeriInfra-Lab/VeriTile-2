import bench.dist.tutorials.T05.Contract
import bench.dist.tutorials.T05.Client

open VeriTile.Interp
reflect_kernel VeriTile.Bench.T05.ringAt

namespace VeriTile.Bench.T05.BF16
open VeriTile.Dist VeriTile.Triton VeriTile.Interp VeriTile.Tests.T05Pilot

/-- The physical input shards of #675's positive launch. Both senders contribute
to each destination. The two destination chunks have different expected values. -/
def sourceValue (src : Fin 2) (u : Fin (2*1) × Fin 1) : Rat :=
  if src.val = 0 then 1/2 else if u.1.val = 0 then 1/4 else 1/8

def sourceWord (src : Fin 2) (u : Fin (2*1) × Fin 1) := FP.round .bf16 .ieeeValue (sourceValue src u)

theorem sourceFinite (src : Fin 2) (u : Fin (2*1) × Fin 1) :
    (sourceWord src u).toRat? = some (sourceValue src u) := by
  obtain ⟨i,j⟩ := u
  fin_cases src <;> fin_cases i <;> fin_cases j <;> decide +kernel

theorem twoNonzero (r : Fin 2) (i j : Fin 1) :
    sourceValue 0 (finProdFinEquiv (r,i),j) ≠ 0 ∧ sourceValue 1 (finProdFinEquiv (r,i),j) ≠ 0 := by
  fin_cases r <;> fin_cases i <;> fin_cases j <;> decide +kernel

theorem sourceExact (r : Fin 2) (u : Coordinate 1 1) :
    ExactOrder ((senders r).map (fun src => sourceValue src (finProdFinEquiv (r,u.1),u.2))) := by
  obtain ⟨i,j⟩ := u
  fin_cases r <;> fin_cases i <;> fin_cases j <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

/-- One CTA reducing one output element, with a second cell left as sentinel.
The source body is reflected for symbolic launch arguments. The software
partial BF16 carrier returns no word for unavailable arithmetic. -/
def sourceObservation (n rank : Nat) (input : Nat → Word) : Option (Option Rat × Option Rat) := do
  let sentinel := FP.round .bf16 .ieeeValue 19
  let state : State (Option Word) := {
    init := fun r i => .mk .bf16 (some (if r == "scatter" then input i else sentinel))
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let s ← interp (FPValue.partialAlgebra .bf16) (ringAt.mirror "scatter" "out" 1 1 rank n 1 1) state
  return (((s.read "out" 0).read .bf16).bind FP.Value.toRat?, ((s.read "out" 1).read .bf16).bind FP.Value.toRat?)

private def placed (r : Fin 2) (i : Nat) := sourceWord (if i = 0 then 0 else 1) (finProdFinEquiv (r,0),0)
#guard sourceObservation 2 0 (placed 0) == some (some (3/4), some 19)
#guard sourceObservation 2 1 (placed 1) == some (some (5/8), some 19)
-- Before placement the same rank-zero CTA reads two stale zero words.
#guard sourceObservation 2 0 (fun _ => FP.Value.zero .bf16) == some (some 0, some 19)

private def cancellation (i : Nat) := FP.round .bf16 .ieeeValue (if i == 0 then 256 else if i == 1 then 1 else -256)
#guard sourceObservation 3 0 cancellation == some (some 1, some 19)
#guard sourceObservation 3 1 cancellation == some (some 1, some 19)
#guard sourceObservation 3 2 cancellation == some (some 0, some 19)

/-- The 256 + 1 prefix rounds to 256, so the non-associative control is outside the domain. -/
theorem cancellationNotExact : ¬ ExactOrder [256,1,-256] := by
  intro h
  have wrong := h.1 Bool.false
  have impossible : (FP.round .bf16 .ieeeValue (256 + 1) Bool.false).toRat? ≠ some (256 + 1) := by decide +kernel
  exact impossible wrong

#axiomsClean ringAt.toReal_mirror
#axiomsClean sourceFinite
#axiomsClean twoNonzero
#axiomsClean sourceExact
#axiomsClean cancellationNotExact
end VeriTile.Bench.T05.BF16
