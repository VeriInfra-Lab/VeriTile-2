import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) A2A Consumer `ownRank` Public Client (`#1794`)

Public client (**zero `open private`**) instantiating all three `ownRank` companion
candidate theorems (`a2a_ownRank_implements_all`, `a2a_ownRank_completes`,
`a2a_ownRank_can_complete`) on `A2AConsumerOwnRank.launchOwnRank` (`reach := .ownRank`),
sitting beside the unchanged signed `.global` rows 275–277 (`D4RingConsumer.lean`).

On the concrete non-zero first-call state `d4A2aOwnRankNonzeroCall` (FP16 GEMM rows
`[2, 3, 5, 7]` on rank 0, `[11, 13, 17, 19]` on rank 1, plus distinct untouched sentinel
cells `777` at `gemmAddr 0 42` and `888` at `gemmAddr 1 42`), for both repaired producer
variants (`keep = false` ordinary and `keep = true` persistent):

- Every completed run writes `symm[0][0] = 5`, `symm[0][1] = 24`, `symm[1][0] = 12`,
  `symm[1][1] = 36`, yields host sums `29` on rank 0 and `48` on rank 1, meets `Post`,
  and preserves the input `gemm_out` cells and both untouched sentinel cells (`777`, `888`).
- A race-free completed run exists (`a2a_ownRank_completes`).
- Every reachable finite prefix admits a completing continuation (`a2a_ownRank_can_complete`).
-/

namespace VeriTile.Tests.D4A2AConsumerOwnRank

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun
open VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerHist
open VeriTile.Bench.MoeReduceRS.A2AConsumerWords
open VeriTile.Bench.MoeReduceRS.A2AConsumerComplete
open VeriTile.Bench.MoeReduceRS.A2AConsumerPayload
open VeriTile.Bench.MoeReduceRS.A2AConsumerImplements
open VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank

private noncomputable def putCellWrites : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := by simp [DistState.putCell]
  read_other s p q v hne := by simp [DistState.putCell, Function.update_of_ne hne]
  local_frame s p v a := by unfold DistState.SameLocal; cases a <;> rfl
  commute s p q u v hne := by
    cases s
    simp only [DistState.putCell]
    congr 1
    funext x
    by_cases hxp : x = p
    · subst hxp; simp [Function.update_of_ne hne]
    · by_cases hxq : x = q
      · subst hxq; simp [Function.update_of_ne (Ne.symm hne)]
      · simp [Function.update_of_ne hxp, Function.update_of_ne hxq]

/-- First-call state with distinct non-zero FP16 GEMM rows: rank 0 `[2, 3, 5, 7]`,
rank 1 `[11, 13, 17, 19]`, plus untouched sentinel cells at `gemmAddr 0 42` (`777`) and
`gemmAddr 1 42` (`888`); every other cell and every context as `symmInstalled firstCall`. -/
noncomputable def d4A2aOwnRankNonzeroCall : DistState where
  numRanks := 2
  cell
    | ⟨.global 0, ⟨"gemm_out"⟩, 0⟩ => fp16Cell 2
    | ⟨.global 0, ⟨"gemm_out"⟩, 1⟩ => fp16Cell 3
    | ⟨.global 0, ⟨"gemm_out"⟩, 2⟩ => fp16Cell 5
    | ⟨.global 0, ⟨"gemm_out"⟩, 3⟩ => fp16Cell 7
    | ⟨.global 0, ⟨"gemm_out"⟩, 42⟩ => .of .int 777
    | ⟨.global 1, ⟨"gemm_out"⟩, 0⟩ => fp16Cell 11
    | ⟨.global 1, ⟨"gemm_out"⟩, 1⟩ => fp16Cell 13
    | ⟨.global 1, ⟨"gemm_out"⟩, 2⟩ => fp16Cell 17
    | ⟨.global 1, ⟨"gemm_out"⟩, 3⟩ => fp16Cell 19
    | ⟨.global 1, ⟨"gemm_out"⟩, 42⟩ => .of .int 888
    | q => (symmInstalled firstCall).cell q
  context := (symmInstalled firstCall).context

private theorem nz_start (keep : Bool) :
    ∀ x : Who, Inv keep x (startOf x) ((installed d4A2aOwnRankNonzeroCall).view x.agent) := by
  intro x
  have hsame1 : DistState.SameLocal x.agent (symmInstalled firstCall) d4A2aOwnRankNonzeroCall := by
    unfold DistState.SameLocal; cases x <;> rfl
  have h0 : Inv keep x (startOf x) (d4A2aOwnRankNonzeroCall.view x.agent) :=
    (inv_memFree keep x (startOf x)).sameLocal hsame1 (firstCall_start keep x)
  have m := inv_memFree keep x (startOf x)
  exact m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
    (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
        (m.sameLocal (DistState.sameLocal_putCell _ _ _ _) h0)))

private theorem nz_counterZero : CounterZero (installed d4A2aOwnRankNonzeroCall) := by
  intro r
  fin_cases r <;>
    simp only [installed, counterAddr, readyAddr] <;>
    rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell_ne _ (by decide)]
  · rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell]
  · rw [DistState.cell_putCell]

private theorem nz_readyZero : ReadyZero (installed d4A2aOwnRankNonzeroCall) := by
  intro r
  fin_cases r <;>
    simp only [installed, readyAddr]
  · rw [DistState.cell_putCell_ne _ (by decide), DistState.cell_putCell]; rfl
  · rw [DistState.cell_putCell]; rfl

private theorem nz_wordsZero : WordsZero (installed d4A2aOwnRankNonzeroCall) := by
  have keepW : ∀ q : Addr, q.region ≠ "counter" → q.region ≠ "ready" →
      (installed d4A2aOwnRankNonzeroCall).cell q = d4A2aOwnRankNonzeroCall.cell q := by
    intro q h1 h2
    have n1 : ∀ r : Nat, q ≠ counterAddr r := fun r e => h1 (by rw [e]; rfl)
    have n2 : ∀ r : Nat, q ≠ readyAddr r := fun r e => h2 (by rw [e]; rfl)
    simp only [installed]
    rw [DistState.cell_putCell_ne _ (n2 1), DistState.cell_putCell_ne _ (n2 0),
      DistState.cell_putCell_ne _ (n1 1), DistState.cell_putCell_ne _ (n1 0)]
  refine ⟨fun r => ?_, fun q i => ?_⟩
  · rw [keepW _ (by simp [entryW, Frontend.RegionHandoff.perCta]) (by simp [entryW, Frontend.RegionHandoff.perCta]),
      keepW _ (by simp [exitW, Frontend.RegionHandoff.perCta]) (by simp [exitW, Frontend.RegionHandoff.perCta])]
    fin_cases r <;> exact ⟨rfl, rfl⟩
  · rw [keepW _ (by simp [symmBarrier]) (by simp [symmBarrier])]
    fin_cases q <;> fin_cases i
    · exact firstCall_wordsZero.2 0 0
    · exact firstCall_wordsZero.2 0 1
    · exact firstCall_wordsZero.2 1 0
    · exact firstCall_wordsZero.2 1 1

private theorem installed_gemm_eq (r : Fin 2) (i : Nat) :
    (installed d4A2aOwnRankNonzeroCall).cell (gemmAddr r i) = d4A2aOwnRankNonzeroCall.cell (gemmAddr r i) := by
  have n1 : ∀ r' : Nat, gemmAddr r i ≠ counterAddr r' := fun r' e => by simp [gemmAddr, counterAddr] at e
  have n2 : ∀ r' : Nat, gemmAddr r i ≠ readyAddr r' := fun r' e => by simp [gemmAddr, readyAddr] at e
  simp only [installed]
  rw [DistState.cell_putCell_ne _ (n2 1), DistState.cell_putCell_ne _ (n2 0),
    DistState.cell_putCell_ne _ (n1 1), DistState.cell_putCell_ne _ (n1 0)]

/-- Explicit check that `launchOwnRank` fixes `reach := .ownRank`. -/
theorem d4_a2a_ownRank_reach (keep : Bool) :
    (launchOwnRank keep putCellWrites).reach = .ownRank := rfl

/-- Witness for `a2a_ownRank_implements_all`: every completed run of `launchOwnRank` from
`installed d4A2aOwnRankNonzeroCall` writes all four `symm` cells (`5, 24, 12, 36`), leaves
host sums `29` on rank 0 and `48` on rank 1, meets `Post`, and preserves both input
`gemm_out` cells and the untouched sentinel cells (`777` at `(0, 42)`, `888` at `(1, 42)`). -/
theorem d4_a2a_ownRank_nonzero_implements_all (keep : Bool) :
    ImplementsAll (launchOwnRank keep putCellWrites) (installed d4A2aOwnRankNonzeroCall)
      (fun f =>
        f.mem.cell (symAddr 0 0) = fp16Cell 5 ∧
        f.mem.cell (symAddr 0 1) = fp16Cell 24 ∧
        f.mem.cell (symAddr 1 0) = fp16Cell 12 ∧
        f.mem.cell (symAddr 1 1) = fp16Cell 36 ∧
        hostSum f.mem 0 = 29 ∧
        hostSum f.mem 1 = 48 ∧
        Post d4A2aOwnRankNonzeroCall f ∧
        f.mem.cell (gemmAddr 0 0) = fp16Cell 2 ∧
        f.mem.cell (gemmAddr 1 3) = fp16Cell 19 ∧
        f.mem.cell (gemmAddr 0 42) = .of .int 777 ∧
        f.mem.cell (gemmAddr 1 42) = .of .int 888) := by
  have himp := a2a_ownRank_implements_all (keep := keep) (w := putCellWrites)
    (nz_start keep) nz_counterZero nz_readyZero nz_wordsZero
  have hpostEq : Post (installed d4A2aOwnRankNonzeroCall) = Post d4A2aOwnRankNonzeroCall := by
    have e1 : gv (installed d4A2aOwnRankNonzeroCall) = gv d4A2aOwnRankNonzeroCall :=
      funext fun r => funext fun i => gv_installed d4A2aOwnRankNonzeroCall r i
    unfold Post rowsOf
    rw [e1]
  refine ⟨himp.1, fun sched f run hdone => ?_⟩
  have hp : Post d4A2aOwnRankNonzeroCall f := hpostEq ▸ himp.2 sched f run hdone
  have hs := hp.1
  have h00 : f.mem.cell (symAddr 0 0) = fp16Cell 5 := by
    have := hs 0 0
    change f.mem.cell (symAddr 0 0) = fp16Cell (fp16Val (fp16Cell 2) + fp16Val (fp16Cell 3)) at this
    rw [this]; simp only [fp16Val_cell]; norm_num
  have h01 : f.mem.cell (symAddr 0 1) = fp16Cell 24 := by
    have := hs 0 1
    change f.mem.cell (symAddr 0 1) = fp16Cell (fp16Val (fp16Cell 11) + fp16Val (fp16Cell 13)) at this
    rw [this]; simp only [fp16Val_cell]; norm_num
  have h10 : f.mem.cell (symAddr 1 0) = fp16Cell 12 := by
    have := hs 1 0
    change f.mem.cell (symAddr 1 0) = fp16Cell (fp16Val (fp16Cell 5) + fp16Val (fp16Cell 7)) at this
    rw [this]; simp only [fp16Val_cell]; norm_num
  have h11 : f.mem.cell (symAddr 1 1) = fp16Cell 36 := by
    have := hs 1 1
    change f.mem.cell (symAddr 1 1) = fp16Cell (fp16Val (fp16Cell 17) + fp16Val (fp16Cell 19)) at this
    rw [this]; simp only [fp16Val_cell]; norm_num
  have hsum0 : hostSum f.mem 0 = 29 := by
    unfold hostSum; rw [h00, h01, fp16Val_cell, fp16Val_cell]; norm_num
  have hsum1 : hostSum f.mem 1 = 48 := by
    unfold hostSum; rw [h10, h11, fp16Val_cell, fp16Val_cell]; norm_num
  have hframe := a2a_ownRank_gemm_frame (nz_start keep) nz_counterZero (readyClear_of_zero nz_readyZero) run
  refine ⟨h00, h01, h10, h11, hsum0, hsum1, hp, ?_, ?_, ?_, ?_⟩
  · exact (hframe 0 0).trans (installed_gemm_eq 0 0)
  · exact (hframe 1 3).trans (installed_gemm_eq 1 3)
  · exact (hframe 0 42).trans (installed_gemm_eq 0 42)
  · exact (hframe 1 42).trans (installed_gemm_eq 1 42)

/-- Witness for `a2a_ownRank_completes`: a race-free completed run of `launchOwnRank`
exists from `installed d4A2aOwnRankNonzeroCall`. -/
theorem d4_a2a_ownRank_nonzero_completes (keep : Bool) :
    Completes (launchOwnRank keep putCellWrites) (installed d4A2aOwnRankNonzeroCall) :=
  a2a_ownRank_completes (keep := keep) (w := putCellWrites)
    (nz_start keep) nz_counterZero (readyClear_of_zero nz_readyZero) nz_wordsZero

/-- Witness for `a2a_ownRank_can_complete`: every reachable finite prefix of `launchOwnRank`
from `installed d4A2aOwnRankNonzeroCall` admits a completing continuation. -/
theorem d4_a2a_ownRank_nonzero_can_complete (keep : Bool) :
    CanCompleteFromEveryPrefix (launchOwnRank keep putCellWrites) (installed d4A2aOwnRankNonzeroCall) :=
  a2a_ownRank_can_complete (keep := keep) (w := putCellWrites)
    (nz_start keep) nz_counterZero nz_wordsZero

/-- Non-vacuous existential readback witness: exhibits a race-free completed run of
`launchOwnRank` whose final state realizes all four `symm` cells (`5, 24, 12, 36`),
host sums `29` and `48`, `Post`, and the untouched sentinel frame (`777`, `888`). -/
theorem d4_a2a_ownRank_nonzero_completed_readback (keep : Bool) :
    ∃ sched f,
      Run (launchOwnRank keep putCellWrites)
        ((launchOwnRank keep putCellWrites).initial (installed d4A2aOwnRankNonzeroCall)) sched f ∧
      Complete f ∧ ¬ DataRace (launchOwnRank keep putCellWrites) f.history ∧
      f.mem.cell (symAddr 0 0) = fp16Cell 5 ∧
      f.mem.cell (symAddr 0 1) = fp16Cell 24 ∧
      f.mem.cell (symAddr 1 0) = fp16Cell 12 ∧
      f.mem.cell (symAddr 1 1) = fp16Cell 36 ∧
      hostSum f.mem 0 = 29 ∧
      hostSum f.mem 1 = 48 ∧
      Post d4A2aOwnRankNonzeroCall f ∧
      f.mem.cell (gemmAddr 0 42) = .of .int 777 ∧
      f.mem.cell (gemmAddr 1 42) = .of .int 888 := by
  obtain ⟨sched, f, run, hdone, hndrf⟩ := d4_a2a_ownRank_nonzero_completes keep
  obtain ⟨h00, h01, h10, h11, hsum0, hsum1, hp, _, _, hsent0, hsent1⟩ :=
    (d4_a2a_ownRank_nonzero_implements_all keep).2 sched f run hdone
  exact ⟨sched, f, run, hdone, hndrf, h00, h01, h10, h11, hsum0, hsum1, hp, hsent0, hsent1⟩

#axiomsClean d4_a2a_ownRank_reach
#axiomsClean d4_a2a_ownRank_nonzero_implements_all
#axiomsClean d4_a2a_ownRank_nonzero_completes
#axiomsClean d4_a2a_ownRank_nonzero_can_complete
#axiomsClean d4_a2a_ownRank_nonzero_completed_readback

end VeriTile.Tests.D4A2AConsumerOwnRank

/-! ### Pinned trust prints on every client theorem -/

/--
info: Trust assumptions used by VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_reach:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_reach

/--
info: Trust assumptions used by VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_implements_all

/--
info: Trust assumptions used by VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_completes

/--
info: Trust assumptions used by VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_can_complete

/--
info: Trust assumptions used by VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_completed_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_completed_readback

/-! ### Pinned trust prints on all three qualified candidate theorems -/

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete
