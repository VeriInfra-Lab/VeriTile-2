import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPartPrefix
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Collapsed
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! #1812. Metadata shared by an arbitrary number of ranks. Each rank has two CTAs. The scan here is one segment, under MAJOR_ALIGN ≤ 1. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.Collapsed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart
attribute [local instance] Classical.propDecidable

variable {W : Nat}

export VeriTile.Bench.AllToAllVdev2DOffset.Collapsed
  (calcMem calcSeg calcSeg_cell within_refl calcSeg_footprintSound spaceRank
   exclScan_congr flat_take_mono NoPad fireGroup_noPad fireGroup_cas
   foldl_put_other countP_step cas_fires cas_fires_or_blocked flat_take_succ
   flat_head_at hist_ext nth_issue pe_len_mono prefix_get)

/-- Word `flags[s]` of rank `d`. -/
def flag (d s : Fin W) : Addr := ⟨.global d.val, "signal_pad", s.val⟩

/-- The barrier object of the collapsed CTA 0 of rank `r` (`__syncthreads()`). -/
def ctaBar (r : Fin W) : Counter := .phase ⟨r.val, [0]⟩ 0

/-- The exchange's stores of rank `r` (D2:180–197): for every `idx < nsplits`, cells
`dst_offset` of `out_splits` and `source_offset` on rank `peer`. -/
def exW (P : Params W) (r : Fin W) : Set Addr :=
  {q | ∃ idx < P.nsplits, q = outSplitsCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx) ∨
    q = srcOffCell (P.route.exPeer r.val idx) (P.route.exDst r.val idx)}

/-- The cell each exchange store copies: `in_splits[ld_idx]` or `in_offset[ld_idx]` of rank
`r`, with `ld_idx = sendIdx peer (taskExpert dst_offset)` (`ex_ld`, `ex_dst`). -/
def exSrc (P : Params W) (r : Fin W) (q : Addr) : Addr :=
  ⟨.global r.val, if q.region = "out_splits" then "in_splits" else "in_offset",
   P.route.sendIdx (spaceRank q.space) (P.route.taskExpert q.offset)⟩

/-- The scan's reads (D2:260: `out_splits` of rank `r`). -/
def scanR (P : Params W) (r : Fin W) : Set Addr := {q | ∃ k < P.nsplits, q = outSplitsCell r.val k}
/-- The scan's writes (D2:262: `local_split_offset` of rank `r`). -/
def scanW (P : Params W) (r : Fin W) : Set Addr := {q | ∃ k < P.nsplits, q = localOffCell r.val k}

/-- `local_split_offset[k] := exclScan(out_splits)[k]`, the `MAJOR_ALIGN ≤ 1` arm. -/
noncomputable def scanVal (r : Fin W) (f : Addr → MemCell) (q : Addr) : MemCell :=
  .of .nat (Route.exclScan (fun j => ((f (outSplitsCell r.val j)).readAs .nat).getD 0) q.offset)

/-- The scan of rank `r` (D2:260–268), threads collapsed: one computing segment. -/
noncomputable def scanSeg (P : Params W) (r : Fin W) : Segment :=
  calcSeg ⟨r.val, [0]⟩ (scanR P r) (scanW P r) (scanVal r)

theorem scanSeg_sound (P : Params W) (r : Fin W) : (scanSeg P r).FootprintSound := by
  apply calcSeg_footprintSound
  · intro q hq; obtain ⟨k, -, rfl⟩ := hq; exact ViewName.visible_global _ _ _ _
  · intro f g hfg q hq
    obtain ⟨k, hk, rfl⟩ := hq
    simp only [scanVal, localOffCell]
    rw [exclScan_congr (y := fun j => ((g (outSplitsCell r.val j)).readAs .nat).getD 0)
      (fun j hj => by simp only; rw [hfg _ ⟨j, by omega, rfl⟩])]

@[simp] theorem cta_zero_eq (r : Fin W) : (Agent.cta ⟨r.val, [0]⟩ : Agent) = cta r 0 := rfl

variable {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- Once CTA 0 has issued more than its component emissions, its first grid arrival is in the
history. -/
theorem first_of_long {m : Meta W} (hm : m.Sound) {init : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P m reach w) ((d2Launch P m reach w).initial init) sched f)
    {r : Fin W} {n : Nat}
    (hlen : (flat (pre m r 0)).length < (progEmits (f.history.take n) (cta r 0)).length) :
    ∃ j < n, FirstArrival f.history r j := by
  have inv := plan_inv (plan_ok P m hm) run
  have hp : progEmits (f.history.take n) (cta r 0) <+: flat (ctaSteps P m r 0) :=
    (progEmits_take_prefix _ _ _).trans (progEmits_prefix_flat inv (plan_cta P m r 0))
  obtain ⟨w0, hw0, hw0e⟩ := issued_of_lt (h := f.history) (a := cta r 0) (i := n) hlen
  have h0 := (flat_base P m r 0).1
  rw [List.getElem?_eq_some_iff] at h0
  obtain ⟨hl0, he'⟩ := h0
  have hx : (progEmits (f.history.take n) (cta r 0))[(flat (pre m r 0)).length] =
      emitE (cta r 0) (.bump (gridArrive r)) := by
    rw [hp.getElem hlen]; exact he'
  rw [hx] at hw0e
  have hQ : ∃ j, (f.history[j]? >>= Occurrence.event?) = some (cta r 0, .bump (gridArrive r)) :=
    ⟨w0, by simp [hw0e, Occurrence.event?, emitE]⟩
  exact ⟨Nat.find hQ, lt_of_le_of_lt (Nat.find_min' hQ (by simp [hw0e, Occurrence.event?, emitE])) hw0,
    Nat.find_spec hQ, fun i hi => Nat.find_min hQ hi⟩

theorem metaCell_flag (d s : Fin W) : MetaCell W (flag d s) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [flag]⟩

theorem flag_ne {d s d' s' : Fin W} (h : ¬ (d = d' ∧ s = s')) : flag d s ≠ flag d' s' := by
  intro he; apply h
  simp only [flag, Addr.mk.injEq, Space.global.injEq] at he
  exact ⟨Fin.ext he.1, Fin.ext he.2.2⟩

theorem flag_inj {d s d' s' : Fin W} (h : flag d s = flag d' s') : d = d' ∧ s = s' := by
  by_contra hne; exact flag_ne hne h

theorem cta0_eq {r r' : Fin W} : cta r 0 = cta r' 0 ↔ r = r' := by
  constructor
  · intro h; simp only [cta, Agent.cta.injEq, Cta.mk.injEq] at h; exact Fin.ext h.1
  · rintro rfl; rfl

theorem main_noPad (r : Fin W) {x : Emission} (hx : x ∈ flat (mainSteps P r 0 (scanSeg P r))) :
    NoPad x := by
  obtain ⟨st, hst, hxst⟩ : ∃ st ∈ mainSteps P r 0 (scanSeg P r), x ∈ st.emits := by
    simpa [flat] using hx
  obtain ⟨htl, hh⟩ := mainSteps_group P r 0 _ hst
  simp only [Step.emits, htl, List.mem_singleton] at hxst; subst hxst
  rcases hh with h | ⟨n, h⟩ | ⟨j, h⟩ | h <;> rw [h] <;>
    exact ⟨fun b hb p => by simp [emitE] at hb <;> subst hb <;> simp [gridArrive, gridBar],
      fun k p m => by simp [emitE], fun p cmp n m => by simp [emitE, gridBar]⟩

#axiomsClean scanSeg_sound
/--
info: Trust assumptions used by scanSeg_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions scanSeg_sound
#axiomsClean cta_zero_eq
/--
info: Trust assumptions used by cta_zero_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions cta_zero_eq
#axiomsClean first_of_long
/--
info: Trust assumptions used by first_of_long:
  none
-/
#guard_msgs in
#print_trust_assumptions first_of_long
#axiomsClean metaCell_flag
/--
info: Trust assumptions used by metaCell_flag:
  none
-/
#guard_msgs in
#print_trust_assumptions metaCell_flag
#axiomsClean flag_ne
/--
info: Trust assumptions used by flag_ne:
  none
-/
#guard_msgs in
#print_trust_assumptions flag_ne
#axiomsClean flag_inj
/--
info: Trust assumptions used by flag_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions flag_inj
#axiomsClean cta0_eq
/--
info: Trust assumptions used by cta0_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions cta0_eq
#axiomsClean main_noPad
/--
info: Trust assumptions used by main_noPad:
  none
-/
#guard_msgs in
#print_trust_assumptions main_noPad

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.Collapsed
