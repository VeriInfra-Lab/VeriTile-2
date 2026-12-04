import bench.dist.tutorials.T04.Proofs.HostLayout
import bench.dist.tutorials.T04.Proofs.RepairedSource
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases

namespace VeriTile.Tests.Tutorial04HostLayout
open VeriTile.Dist VeriTile.Bench.T04 VeriTile.Bench.T04.HostLayout

/-- Link the layout offsets and the two transmitted int32 fields to the full
repaired dispatch quotation in both physical directions and at widths 2/128. -/
theorem quoted_dispatch (reverse wide : Bool) :
    let x := Repaired.sample Bool.false reverse wide
    let s : Fin 2 := if reverse then 1 else 0
    let d : Fin 2 := if reverse then 0 else 1
    let count : Nat → Nat → Nat := fun _ _ => 1
    Repaired.issued x = some (Repaired.expected x) ∧
      Repaired.srcBase x = (compact 2 1 count).sendOffset s d * x.width ∧
      Repaired.dstBase x = (slotted 2 1 4 count).recvOffset d s * x.width ∧
      Repaired.firstCell x "splits_src" (2*d.val) =
        some (.of .int ((compact 2 1 count).count s d : Int)) ∧
      Repaired.firstCell x "splits_src" (2*d.val+1) =
        some (.of .int ((compact 2 1 count).sendOffset s d : Int)) := by
  dsimp only
  refine ⟨Repaired.quoted_visits _ _ _, ?_, ?_, ?_, ?_⟩
  · cases reverse <;> rfl
  · cases reverse <;> rfl
  · cases reverse <;> exact (Repaired.source_header _ _ _).1
  · cases reverse <;> exact (Repaired.source_header _ _ _).2.1

private def counts : Nat → Nat → Nat
  | 0,2 => 1 | 0,3 => 1 | 2,0 => 3 | 2,3 => 1 | _,_ => 0

/-- The three active-bank int32 header images, in sender order, with both
count fields and the transmitted trailing source start. The other bank is poison. -/
private def header (d i : Nat) :=
  if i < 9 then 88 else
    let table := match d with
      | 0 => [0,0,0, 0,0,0, 3,0,0]
      | 1 => [1,1,0, 0,0,0, 0,1,3]
      | _ => [0,0,2, 0,0,0, 0,0,4]
    table[i-9]?.getD 88

private def send : RankTensor 3 (Nat × Fin 2) :=
  fun s r => ((if s=2 ∧ r.1=3 then 29 else 100*s.val+r.1+3) + r.2.val : Nat)

/-- Bank 1, capacity four. PE0 receives from PE2. PE1 receives from PE0
and from PE2, with an empty PE1 slot between them. Padding holds 99. -/
private def physical : RankTensor 3 (Nat × Fin 2) :=
  fun d r => if d=0 ∧ 20≤r.1 ∧ r.1<23 then send 2 (r.1-20,r.2)
    else if d=1 ∧ 12≤r.1 ∧ r.1<14 then send 0 (r.1-12,r.2)
    else if d=1 ∧ r.1=20 then send 2 (3,r.2) else 99

private def received := hostPacked 2 4 1 header physical

/-- Explicit return-buffer image, populated from the destination's packed
tensor; fill 77 distinguishes unused cells. -/
private def back : RankTensor 3 (Nat × Fin 2) :=
  fun s r => if s=0 ∧ r.1<2 then received 1 r
    else if s=2 ∧ r.1<3 then received 0 r
    else if s=2 ∧ r.1=3 then received 1 (2,r.2) else 77

private theorem fields (d s : Fin 3) (j : Nat) (hj : j<2) :
    header d (headerWord 3 2 1 s j) = counts s (d*2+j) := by
  fin_cases d <;> fin_cases s <;> interval_cases j <;> rfl

private theorem trailer (d s : Fin 3) :
    header d (headerWord 3 2 1 s 2) = before (counts s) (d*2) := by
  fin_cases d <;> fin_cases s <;> rfl

private theorem forward : AllToAllV (slotted 3 2 4 counts) send
    (fun d r => physical d (1*3*4+r.1,r.2)) := by
  intro s d i hi j
  have bounded : (slotted 3 2 4 counts).count s d ≤ 3 := by fin_cases s <;> fin_cases d <;> decide
  have small : i < 3 := lt_of_lt_of_le hi bounded
  interval_cases i <;> fin_cases s <;> fin_cases d <;> fin_cases j <;>
    first | rfl | (exfalso; revert hi; decide)

private theorem returned : AllToAllV (combine 3 2 1 header) received back := by
  rw [combine_eq_transpose 3 2 1 (by decide) counts header fields trailer]
  intro s d i hi j
  have bounded : (compact 3 2 counts).transpose.count s d ≤ 3 := by fin_cases s <;> fin_cases d <;> decide
  have small : i < 3 := lt_of_lt_of_le hi bounded
  interval_cases i <;> fin_cases s <;> fin_cases d <;> fin_cases j <;>
    first | rfl | (exfalso; revert hi; decide)

theorem occupied_roundtrip (s d : Fin 3) (i : Nat) (hi : i < rows 2 counts s d) (j : Fin 2) :
    back s (before (counts s) (d*2)+i,j) = send s (before (counts s) (d*2)+i,j) :=
  round_trip 2 4 1 (by decide) counts header send physical back fields trailer forward returned s d i hi j

example : selected 4 (fun q => rows 2 counts q 1) 3 = [0,1,8] := rfl
example : (combine 3 2 1 header).sendOffset 1 2 = 2 ∧
    (combine 3 2 1 header).recvOffset 2 1 = 3 ∧
    (combine 3 2 1 header).count 1 2 = 1 := by decide
example : received 1 (2,0) = 29 ∧ received 1 (2,1) = 30 ∧
    back 2 (3,0) = 29 ∧ back 2 (3,1) = 30 := by exact ⟨rfl,rfl,rfl,rfl⟩
example : physical 1 (12+2,0) = 99 ∧ physical 1 (8,0) = 99 ∧
    back 2 (4,0) = 77 := ⟨rfl,rfl,rfl⟩
#axiomsClean quoted_dispatch
#axiomsClean occupied_roundtrip
#print_trust_assumptions occupied_roundtrip
end VeriTile.Tests.Tutorial04HostLayout
