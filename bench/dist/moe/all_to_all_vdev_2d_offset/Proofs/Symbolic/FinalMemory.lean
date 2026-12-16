import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPart
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.Collapsed
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FinalMemory
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! #1812. Frame and index lemmas for D2. The two CTA identifiers are independent of the world size. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FinalMemory
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart
attribute [local instance] Classical.propDecidable

variable {W : Nat}

open Collapsed
export VeriTile.Bench.AllToAllVdev2DOffset.FinalMemory
  (readsNat_of readsNat_of_eq fireGroup_pend fire_hist foldl_put_unique occWrites_access)

variable {P : Params W}

theorem pos_frame {m : Meta W} {s u : Config Nat} {r : Fin W} {pid : Fin 2}
    (hpc : u.pc (cta r pid) = s.pc (cta r pid))
    (hpe : progEmits u.history (cta r pid) = progEmits s.history (cta r pid)) :
    pos P m u r pid = pos P m s r pid := by
  unfold pos; rw [hpc, hpe]

/-- A CTA's position is at least twice its number of emissions. -/
theorem pos_ge {m : Meta W} {l : Launch Nat} {s : Config Nat} (inv : Inv (plan P m) l s) (r : Fin W) (pid : Fin 2) :
    2 * (progEmits s.history (cta r pid)).length ≤ pos P m s r pid := by
  have hc := inv.cursor (cta r pid)
  unfold pos bnd
  cases hpc : s.pc (cta r pid) with
  | none =>
    rw [hpc] at hc
    rcases hc with ⟨h0, -⟩ | ⟨pl, hpl, h⟩
    · rw [plan_cta] at h0; cases h0
    · rw [plan_cta] at hpl; cases hpl; rw [h]; dsimp only
      have : (flat (pre m r pid ++ mainSteps P r pid (first m r pid))).length =
        (flat (ctaSteps P m r pid)).length := rfl
      omega
  | some cur => cases cur <;> dsimp only <;> omega

/-- The input tables and the send buffer are never written. -/
theorem not_written_global {s : Nat} {n : RegionName} (j : Nat)
    (hn : n ≠ "out_splits" ∧ n ≠ "source_offset" ∧ n ≠ "local_split_offset" ∧ n ≠ "signal_pad" ∧
      n ≠ "partial_sum" ∧ n ≠ "recv_data") :
    ¬ WrittenCell P ⟨.global s, n, j⟩ := by
  intro hw
  rcases hw with hm | ⟨d, k, -, i, -, he⟩
  · rcases hm with ⟨s', -, -, hr⟩ | ⟨r', h⟩
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with h | h | h | h | h <;> simp_all
    · rcases h with h | h | ⟨_, h⟩ | h | h <;> cases h
  · simp only [recvCell, Addr.mk.injEq] at he
    exact hn.2.2.2.2.2 he.2.1

theorem metaCell_written {q : Addr} (h : MetaCell W q) : WrittenCell P q := .inl h

theorem metaCell_out (d : Fin W) (k : Nat) : MetaCell W (outSplitsCell d.val k) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [outSplitsCell]⟩
theorem metaCell_src (d : Fin W) (k : Nat) : MetaCell W (srcOffCell d.val k) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [srcOffCell]⟩

theorem metaCell_loc (d : Fin W) (k : Nat) : MetaCell W (localOffCell d.val k) :=
  .inl ⟨d.val, d.isLt, rfl, by simp [localOffCell]⟩

/-- The exchange of rank `r` writes cell `k` of rank `d` exactly when `r` is the sender of
task `k`. -/
theorem exW_out {r d : Fin W} {k : Nat} (hk : k < P.nsplits) :
    outSplitsCell d.val k ∈ exW P r ↔ P.route.taskPeer k = r.val := by
  have ewe := P.route.exchange_writes_exactly_once (d := d.val) d.isLt hk
  constructor
  · rintro ⟨idx, hidx, h | h⟩
    · simp only [outSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
      exact (ewe.2 r.val idx r.isLt hidx h.1.symm h.2.2.symm).1.symm
    · simp [outSplitsCell, srcOffCell] at h
  · intro hr
    obtain ⟨⟨s0, idx⟩, ⟨hs0, hidx, hp, hd⟩, -⟩ := ewe.1
    have := (ewe.2 s0 idx hs0 hidx hp hd).1
    have hs : s0 = r.val := this.trans hr
    subst hs
    exact ⟨idx, hidx, .inl (by simp [outSplitsCell, hp, hd])⟩

theorem exW_src {r d : Fin W} {k : Nat} (hk : k < P.nsplits) :
    srcOffCell d.val k ∈ exW P r ↔ P.route.taskPeer k = r.val := by
  have ewe := P.route.exchange_writes_exactly_once (d := d.val) d.isLt hk
  constructor
  · rintro ⟨idx, hidx, h | h⟩
    · simp [outSplitsCell, srcOffCell] at h
    · simp only [srcOffCell, Addr.mk.injEq, Space.global.injEq] at h
      exact (ewe.2 r.val idx r.isLt hidx h.1.symm h.2.2.symm).1.symm
  · intro hr
    obtain ⟨⟨s0, idx⟩, ⟨hs0, hidx, hp, hd⟩, -⟩ := ewe.1
    have := (ewe.2 s0 idx hs0 hidx hp hd).1
    have hs : s0 = r.val := this.trans hr
    subst hs
    exact ⟨idx, hidx, .inr (by simp [srcOffCell, hp, hd])⟩

theorem exW_cases {r : Fin W} {q : Addr} (h : q ∈ exW P r) :
    ∃ d : Fin W, ∃ k < P.nsplits, P.route.taskPeer k = r.val ∧
      (q = outSplitsCell d.val k ∨ q = srcOffCell d.val k) := by
  obtain ⟨idx, hidx, hq⟩ := h
  obtain ⟨hp, -⟩ := P.route.ex_bounds r.isLt hidx
  have hdst : P.route.exDst r.val idx < P.nsplits := by
    rw [Route.ex_dst]
    exact (P.route.recvIdx_decode r.isLt (P.route.ex_bounds r.isLt hidx).2).1
  refine ⟨⟨_, hp⟩, _, hdst, ?_, hq⟩
  have ewe := P.route.exchange_writes_exactly_once (d := P.route.exPeer r.val idx) hp hdst
  exact (ewe.2 r.val idx r.isLt hidx rfl rfl).1.symm

theorem exW_meta {r : Fin W} {q : Addr} (h : q ∈ exW P r) : MetaCell W q := by
  obtain ⟨d, k, -, -, rfl | rfl⟩ := exW_cases h
  · exact metaCell_out d k
  · exact metaCell_src d k

/-- What the exchange copies into `out_splits[k]` and `source_offset[k]` of rank `d`. -/
theorem exSrc_out (r d : Fin W) (k : Nat) :
    exSrc P r (outSplitsCell d.val k) = ⟨.global r.val, "in_splits", P.route.sendIdx d.val (P.route.taskExpert k)⟩ := by
  simp [exSrc, outSplitsCell, spaceRank]
theorem exSrc_src (r d : Fin W) (k : Nat) :
    exSrc P r (srcOffCell d.val k) = ⟨.global r.val, "in_offset", P.route.sendIdx d.val (P.route.taskExpert k)⟩ := by
  simp [exSrc, srcOffCell, spaceRank]

def WbDone (s : Config Nat) (r : Fin W) (pid : Fin 2) : Prop := s.pc (cta r pid) = none
/-- CTA `(d, pid)` has started the get of task `k`. -/
def Initiated (P : Params W) (s : Config Nat) (d : Fin W) (pid : Fin 2) (k : Nat) : Prop :=
  emitE (cta d pid) (.initiate (getT P d pid k)) ∈ progEmits s.history (cta d pid)
/-- Task `k`'s receive row of rank `d` holds its send row. -/
def RowOk (P : Params W) (init σ : DistState) (d : Fin W) (k : Nat) : Prop :=
  ∀ i < P.route.outSplits P.inSplits d.val k,
    σ.cell (recvCell d.val (P.localOff d.val k + i)) =
      init.cell (sendCell (P.route.taskPeer k) (P.route.srcOff P.inOff d.val k + i))

theorem in_reads {init : DistState} (hpre : D2Pre P init) {σ : DistState}
    (hf : ∀ q, ¬ WrittenCell P q → σ.cell q = init.cell q) (s : Fin W) (j : Nat) :
    ReadsNat σ ⟨.global s.val, "in_splits", j⟩ (P.inSplits s.val j) ∧
      ReadsNat σ ⟨.global s.val, "in_offset", j⟩ (P.inOff s.val j) := by
  refine ⟨readsNat_of_eq (hf _ (not_written_global j (by decide))) (hpre.1 s j).1,
    readsNat_of_eq (hf _ (not_written_global j (by decide))) (hpre.1 s j).2⟩

/-- The `(r, 0)` position of a CTA after a step of another agent. -/
theorem ne_cta {r : Fin W} {pid : Fin 2} {r' : Fin W} {pid' : Fin 2} (h : cta r pid = cta r' pid') : r = r' ∧ pid = pid' := by
  have := congrArg (ctaOf W) h; simpa using this

#axiomsClean pos_frame
/--
info: Trust assumptions used by pos_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions pos_frame
#axiomsClean pos_ge
/--
info: Trust assumptions used by pos_ge:
  none
-/
#guard_msgs in
#print_trust_assumptions pos_ge
#axiomsClean not_written_global
/--
info: Trust assumptions used by not_written_global:
  none
-/
#guard_msgs in
#print_trust_assumptions not_written_global
#axiomsClean metaCell_written
/--
info: Trust assumptions used by metaCell_written:
  none
-/
#guard_msgs in
#print_trust_assumptions metaCell_written
#axiomsClean metaCell_out
/--
info: Trust assumptions used by metaCell_out:
  none
-/
#guard_msgs in
#print_trust_assumptions metaCell_out
#axiomsClean metaCell_src
/--
info: Trust assumptions used by metaCell_src:
  none
-/
#guard_msgs in
#print_trust_assumptions metaCell_src
#axiomsClean metaCell_loc
/--
info: Trust assumptions used by metaCell_loc:
  none
-/
#guard_msgs in
#print_trust_assumptions metaCell_loc
#axiomsClean exW_out
/--
info: Trust assumptions used by exW_out:
  none
-/
#guard_msgs in
#print_trust_assumptions exW_out
#axiomsClean exW_src
/--
info: Trust assumptions used by exW_src:
  none
-/
#guard_msgs in
#print_trust_assumptions exW_src
#axiomsClean exW_cases
/--
info: Trust assumptions used by exW_cases:
  none
-/
#guard_msgs in
#print_trust_assumptions exW_cases
#axiomsClean exW_meta
/--
info: Trust assumptions used by exW_meta:
  none
-/
#guard_msgs in
#print_trust_assumptions exW_meta
#axiomsClean exSrc_out
/--
info: Trust assumptions used by exSrc_out:
  none
-/
#guard_msgs in
#print_trust_assumptions exSrc_out
#axiomsClean exSrc_src
/--
info: Trust assumptions used by exSrc_src:
  none
-/
#guard_msgs in
#print_trust_assumptions exSrc_src
#axiomsClean in_reads
/--
info: Trust assumptions used by in_reads:
  none
-/
#guard_msgs in
#print_trust_assumptions in_reads
#axiomsClean ne_cta
/--
info: Trust assumptions used by ne_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions ne_cta

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FinalMemory
