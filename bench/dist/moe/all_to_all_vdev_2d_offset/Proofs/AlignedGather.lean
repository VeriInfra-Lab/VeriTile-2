import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondArrive
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondCross
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedContinuity

/-! #1530. The second collective uses the same phase counter as
the first. The GE 2048 wait is still disabled one arrival short. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanI32 ScanExec AlignedEntry AlignedLoad AlignedRow AlignedFirstRun
open AlignedLaunch (cta lane start)
open AlignedExec (reg)
open AlignedArrival (arrival pending nextPC)

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

open AlignedFire (Clean)

def NextRound (A : Nat) (s : Config Cursor) (w i : Fin 32) : Prop :=
  if w.val = 0 then s.pc (lane (tid w i)) = some (.ready (afterSecondStore A))
  else SecondInput w i (s.mem.view (lane (tid w i))) ∧
    s.pc (lane (tid w i)) = some (.ready (released A))

structure Gathering (A : Nat) (s f : Config Cursor) (k : Nat) : Prop where
  cells : f.mem.cell = s.mem.cell
  target : ∀ t, carried Bool.false (f.mem.view (lane t)).regs = carried Bool.false (s.mem.view (lane t)).regs
  before : ∀ t < k, f.pc (lane t) = some (.ready (barrier2 A t))
  after : ∀ t, k ≤ t → f.pc (lane t) = s.pc (lane t) ∧
    (f.mem.view (lane t)).regs = (s.mem.view (lane t)).regs

variable {s : Config Cursor} {x : Input} {cells : CellWrites}

theorem gather {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] (clean : Clean (kernel A x cells) s 1024)
    (startRound : ∀ w i, NextRound A s w i) (k : Nat) (hk : k ≤ 1024) :
    ∃ cs f, Run (kernel A x cells) s cs f ∧ Clean (kernel A x cells) f (1024 + k) ∧
      Gathering A s f k := by
  induction k with
  | zero =>
    exact ⟨[],s,.nil _,clean,rfl,fun _ => rfl,fun _ h => (Nat.not_lt_zero _ h).elim,
      fun _ _ => ⟨rfl,rfl⟩⟩
  | succ k ih =>
    obtain ⟨_,m,left,cm,prev⟩ := ih (by omega)
    obtain ⟨w,i,rfl⟩ := split_tid k hk
    have ready : NextRound A m w i := by
      obtain ⟨p,r⟩ := prev.after (tid w i) le_rfl
      have old := startRound w i
      unfold NextRound at *
      rw [p]
      split <;> rename_i cond <;> simp only [cond,↓reduceIte] at old
      · exact old
      · refine ⟨?_,old.2⟩
        obtain ⟨a,b,c,d,e⟩ := old.1
        constructor <;> rw [r] <;> assumption
    obtain ⟨f,right,cf,pc,value,other,same⟩ := arrive2 cm w i ready
    refine ⟨_,f,append left right,cf,same.trans prev.cells,?_,?_,?_⟩
    · intro t
      by_cases he : t = tid w i
      · subst t
        exact value.trans (prev.target _)
      rw [(other t he).2,prev.target]
    · intro t ht
      by_cases he : t = tid w i
      · subst t
        exact pc
      exact (other t he).1.trans (prev.before t (by omega))
    · intro t ht
      have active := other t (by omega)
      have old := prev.after t (by omega)
      exact ⟨active.1.trans old.1,active.2.trans old.2⟩

theorem short_one {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] (clean : Clean (kernel A x cells) s 1024)
    (startRound : ∀ w i, NextRound A s w i) :
    ∃ cs f, Run (kernel A x cells) s cs f ∧ Clean (kernel A x cells) f 2047 ∧
      f.pc (lane 0) = some (.ready (barrier2 A 0)) ∧
      ∀ m pend v, ¬ Fire (kernel A x cells) f.toMachine
        (secondPending.head.emission (lane 0)) m pend v := by
  obtain ⟨cs,f,run,cf,kept⟩ := gather clean startRound 1023 (by decide)
  exact ⟨cs,f,run,cf,kept.before 0 (by decide),fun _ _ _ => early_wait2 cf (by decide)⟩

theorem next_barrier {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] (clean : Clean (kernel A x cells) s 1024)
    (startRound : ∀ w i, NextRound A s w i) :
    ∃ cs f, Run (kernel A x cells) s cs f ∧ Clean (kernel A x cells) f 2048 ∧
      f.mem.cell = s.mem.cell ∧
      (∀ t, carried Bool.false (f.mem.view (lane t)).regs =
        carried Bool.false (s.mem.view (lane t)).regs) ∧
      ∀ t < 1024, Waited2 f t ∧ f.pc (lane t) = some (.ready (released2 A t)) := by
  obtain ⟨_,m,left,cm,mid⟩ := gather clean startRound 1024 le_rfl
  obtain ⟨_,f,right,cf,mem,regs,allWait⟩ := cross2 cm mid.before
  exact ⟨_,f,append left right,cf,mem.trans mid.cells,fun t => by rw [regs,mid.target],allWait⟩

#axiomsClean gather
/--
info: Trust assumptions used by gather:
  none
-/
#guard_msgs in
#print_trust_assumptions gather

#axiomsClean short_one
/--
info: Trust assumptions used by short_one:
  none
-/
#guard_msgs in
#print_trust_assumptions short_one

#axiomsClean next_barrier
/--
info: Trust assumptions used by next_barrier:
  none
-/
#guard_msgs in
#print_trust_assumptions next_barrier

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
