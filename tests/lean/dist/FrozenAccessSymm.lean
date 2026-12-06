import VeriTile.Dist.SymmHeap
import VeriTile.Meta.StatementAudit

/-! Concrete, non-degenerate witnesses for the 11 signed `VeriTile.Dist`
accessibility and symmetric-heap lemmas (#1206, part B of #834).

Every witness is a closed theorem with zero parameters and zero `Prop` premises,
exercising each signed theorem on concrete CTAs, threads, ranks and symmetric vs.
non-symmetric regions (and both true and false cases for every `_iff` lemma). -/

namespace VeriTile.Tests.FrozenAccessSymm
open VeriTile.Dist

private def cta0 : Cta := ⟨0, [0]⟩
private def cta1 : Cta := ⟨0, [1]⟩
private def thr0 : Agent := .thread cta0 0 3
private def symmBuf : VeriTile.Triton.RegionName → Bool := fun r => r == "buf"
private def cell0 : Addr := ⟨.global 0, "buf", 4⟩
private def cell1 : Addr := ⟨.global 1, "buf", 4⟩
private def priv1 : Addr := ⟨.global 1, "priv", 4⟩

/-- Witness for `VeriTile.Dist.accessible_global`: thread 3 of rank-0 `cta0`
can access rank-2 global device space. -/
theorem global_accessible_cross_rank : Accessible thr0 (.global 2) :=
  accessible_global thr0 2

/-- Witness for `VeriTile.Dist.accessible_shared_iff`: thread 3 of `cta0`
accesses `cta0`'s shared memory and cannot access `cta1`'s shared memory. -/
theorem shared_accessible_own_cta :
    Accessible thr0 (.shared cta0) ∧ ¬ Accessible thr0 (.shared cta1) :=
  ⟨accessible_shared_iff.mpr rfl, fun h => by
    have hcta := accessible_shared_iff.mp h
    exact absurd hcta (by decide)⟩

/-- Witness for `VeriTile.Dist.accessible_fragment_iff`: thread 3 of `cta0`
accesses `cta0`'s fragment tiles and cannot access `cta1`'s fragment tiles. -/
theorem fragment_accessible_own_cta :
    Accessible thr0 (.fragment cta0) ∧ ¬ Accessible thr0 (.fragment cta1) :=
  ⟨accessible_fragment_iff.mpr rfl, fun h => by
    have hcta := accessible_fragment_iff.mp h
    exact absurd hcta (by decide)⟩

/-- Witness for `VeriTile.Dist.accessible_local_iff`: thread 3 of `cta0`
accesses its own local memory (thread index 3) and cannot access thread 4's. -/
theorem local_accessible_own_thread :
    Accessible thr0 (.local cta0 3) ∧ ¬ Accessible thr0 (.local cta0 4) :=
  ⟨accessible_local_iff.mpr ⟨0, rfl⟩, fun h => by
    rcases accessible_local_iff.mp h with ⟨_, heq⟩
    cases heq⟩

/-- Witness for `VeriTile.Dist.accessible_barrier_iff`: thread 3 of `cta0`
accesses `cta0`'s barrier objects and cannot access `cta1`'s barrier objects. -/
theorem barrier_accessible_own_cta :
    Accessible thr0 (.barrier cta0) ∧ ¬ Accessible thr0 (.barrier cta1) :=
  ⟨accessible_barrier_iff.mpr rfl, fun h => by
    have hcta := accessible_barrier_iff.mp h
    exact absurd hcta (by decide)⟩

/-- Witness for `VeriTile.Dist.accessible_tmem_iff`: thread 3 of `cta0`
accesses `cta0`'s tensor memory and cannot access `cta1`'s tensor memory. -/
theorem tmem_accessible_own_cta :
    Accessible thr0 (.tmem cta0) ∧ ¬ Accessible thr0 (.tmem cta1) :=
  ⟨accessible_tmem_iff.mpr rfl, fun h => by
    have hcta := accessible_tmem_iff.mp h
    exact absurd hcta (by decide)⟩

/-- Witness for `VeriTile.Dist.symmAt_eq_some_iff`: symmetric `"buf"[4]` on rank 0
maps to rank 1, whereas non-symmetric `"priv"[4]` has no rank-0 counterpart. -/
theorem symmAt_maps_buf_to_rank1 :
    symmAt symmBuf cell0 1 = some cell1 ∧ ∀ q, symmAt symmBuf priv1 0 ≠ some q :=
  ⟨symmAt_eq_some_iff.mpr ⟨rfl, ⟨0, rfl⟩, rfl⟩, fun _ h => by
    have hs := (symmAt_eq_some_iff.mp h).1
    exact absurd hs (by decide)⟩

/-- Witness for `VeriTile.Dist.symmAt_self`: symmetric `"buf"[4]` on rank 0
maps to itself on rank 0. -/
theorem symmAt_own_rank_fixed : symmAt symmBuf cell0 0 = some cell0 :=
  symmAt_self rfl rfl

/-- Witness for `VeriTile.Dist.symmAt_symmAt`: mapping `"buf"[4]` from rank 0
to rank 1 and then to rank 2 equals mapping directly from rank 0 to rank 2. -/
theorem symmAt_two_hops_equals_direct :
    symmAt symmBuf cell1 2 = symmAt symmBuf cell0 2 :=
  symmAt_symmAt symmAt_maps_buf_to_rank1.1 2

/-- Witness for `VeriTile.Dist.not_accessibleAt_of_remote_not_symm`: rank-0
`thr0` cannot access non-symmetric `"priv"[4]` on rank 1. -/
theorem remote_nonsymm_inaccessible : ¬ AccessibleAt symmBuf thr0 priv1 :=
  not_accessibleAt_of_remote_not_symm rfl (by decide) rfl

/-- Witness for `VeriTile.Dist.accessibleAt_of_symmAt`: rank-0 `thr0` can access
the symmetric counterpart `cell1` (`"buf"[4]`) on rank 1. -/
theorem remote_symm_accessible : AccessibleAt symmBuf thr0 cell1 :=
  accessibleAt_of_symmAt symmAt_maps_buf_to_rank1.1

#axiomsClean global_accessible_cross_rank
#axiomsClean shared_accessible_own_cta
#axiomsClean fragment_accessible_own_cta
#axiomsClean local_accessible_own_thread
#axiomsClean barrier_accessible_own_cta
#axiomsClean tmem_accessible_own_cta
#axiomsClean symmAt_maps_buf_to_rank1
#axiomsClean symmAt_own_rank_fixed
#axiomsClean symmAt_two_hops_equals_direct
#axiomsClean remote_nonsymm_inaccessible
#axiomsClean remote_symm_accessible
end VeriTile.Tests.FrozenAccessSymm
