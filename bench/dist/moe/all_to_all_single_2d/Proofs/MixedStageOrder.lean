import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFault
import bench.dist.moe.all_to_all_single_2d.Proofs.StageReleaseOrder

/-! D1 #1472. The sender's staging marker is private to its rank's
copy agent, including during arbitrary interleavings of the compiled
receivers. Every fired sender acquire has a prior release in this run. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

open Staging (book)
open Shadow (packet)
open private StagedPrefix.advance from bench.dist.moe.all_to_all_single_2d.Proofs.StageReleaseOrder
open private Grid.singleton from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private Grid.permitted Grid.marker_kind
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private original from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection
open private routed stable_delivery from bench.dist.moe.all_to_all_single_2d.Proofs.MixedDelivery
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

private theorem stage_waiting {a h t k}
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g)
    (pc : f.pc a = some (.waiting h t k)) :
    t = [] ∧ (Grid.permitted a h.event ∨ ∃ d : Fin p.W, .issued a h = releaseAt (p := p) d) := by
  rcases rel.pc a with ⟨_,eq,_⟩ | ⟨d,i,q,rfl,_,_,early⟩ | ⟨d,rfl,_,loc⟩
  · have other := eq.symm.trans pc
    obtain ⟨i,m,emit⟩ := Shadow.emitted reach other
    rcases Shadow.active reach other with ctrl | ⟨d,s,rfl⟩
    · rw [(original ctrl).1] at emit
      exact ⟨(Grid.singleton emit).2,.inl (Grid.marker_kind emit).2⟩
    · rw [program_worker] at emit
      cases i <;> cases emit
      exact ⟨rfl,.inl (.inl trivial)⟩
  · simp [Early,pc] at early
    obtain ⟨rfl,rfl,rfl⟩ := early
    exact ⟨rfl,.inl (.inl trivial)⟩
  · simp [Local,pc] at loc
    obtain ⟨⟨rfl,rfl,rfl⟩,_⟩ := loc
    exact ⟨rfl,.inr ⟨d,rfl⟩⟩

private theorem stage_segment {a : Agent} {pc : PC} {m n : DistState}
    (safe : ∀ d s, Shape p d s rows cols) (r : Fin p.W)
    (ok : (((Combined.launch p rows cols (Grid.launch p sms w)).program a).segment pc).run m = some n) :
    n.cell (book r).word = m.cell (book r).word ∧
    (book r).word ∉ (((Combined.launch p rows cols (Grid.launch p sms w)).program a).segment pc).writes m := by
  cases eq : decode p.W a with
  | none =>
    simp only [Combined.launch,eq] at ok ⊢
    exact staged_segment r ok
  | some pair =>
    obtain ⟨d,s⟩ := pair
    simp only [Combined.launch,eq] at ok ⊢
    cases pc with
    | copyAll =>
      have off : (book r).word ∉ writes p d s := by simp [writes,book,outAddr]
      exact ⟨(segment_sound (safe d s)).frame _ _ ok _ off,off⟩
    | _ => cases ok; exact ⟨rfl,fun h => h⟩

theorem marker_inv (safe : ∀ d s, Shape p d s rows cols)
    (fresh : ∀ r : Fin p.W, Flag init r 0)
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    (r : Fin p.W) : MarkerInv p r f := by
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  have one {u v c xs} (past : Run l (l.initial init) xs u) (mv : step l u c v)
      (old : MarkerInv p r u) : MarkerInv p r v := by
    obtain ⟨_,z,reach,rel⟩ := Mixed.project safe fresh past
    cases mv with
    | @segment a pc seg m _ code _ _ success =>
      subst seg
      obtain ⟨same,avoid⟩ := stage_segment safe r success
      refine StagedPrefix.advance old _ rfl ?_ (.inl same) (fun _ h => by cases h)
      intro q eq
      cases eq
      exact avoid
    | @fire a h t k final vs cursor _ grp =>
      obtain ⟨rfl,kind⟩ := stage_waiting reach rel cursor
      let base := prepend p (Grid.launch p sms w)
      have acts : FireGroup base a u.toMachine [h] final vs :=
        Combined.reprogram_group (l := l) base.start base.program grp
      cases acts with
      | cons _ _ _ action tail =>
        cases tail
        obtain ⟨add,cell⟩ := staged_fire r action kind
        refine StagedPrefix.advance old (.issued a h) rfl add cell ?_
        intro pid he zero
        unfold acquireAt at he
        cases he
        exact no_acquire_zero r pid zero action
    | @deliver front back o b oldValue pend bound =>
      have ho : o ∈ u.pending := by simp [pend]
      have mem := List.mem_map_of_mem (f := packet) ho
      rw [rel.pending] at mem
      obtain ⟨x,hx,eq⟩ := List.mem_map.mp mem
      obtain ⟨src,pid,d,_,route,live⟩ := routed safe reach x hx
      simp only [packet,Prod.mk.injEq] at eq
      have tr := eq.2.1.symm.trans route
      have stable := stable_delivery (w := w) tr (eq.2.2.symm.trans live) bound u.toMachine oldValue
      refine StagedPrefix.advance old _ rfl ?_ (.inl (stable _ (.inr (.inr rfl)))) (fun _ h => by cases h)
      simp [Occurrence.onlyAddsTo,Event.onlyAddsTo,tr,Grid.transfer,sendTransfer,
        Params.recvCell,recvAddr,book]
  have go {u v xs ys} (rest : Run l u ys v) (past : Run l (l.initial init) xs u) :
      MarkerInv p r u → MarkerInv p r v := by
    induction rest generalizing xs with
    | nil => exact id
    | cons mv _ ih => exact fun h => ih (chain past (.cons mv (.nil _))) (one past mv h)
  exact go run (.nil _) ⟨by simp [Launch.initial],.inl (fresh r),by simp [Launch.initial]⟩

#axiomsClean stage_waiting
/--
info: Trust assumptions used by stage_waiting:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_waiting

#axiomsClean stage_segment
/--
info: Trust assumptions used by stage_segment:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_segment

#axiomsClean marker_inv
/--
info: Trust assumptions used by marker_inv:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_inv

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
