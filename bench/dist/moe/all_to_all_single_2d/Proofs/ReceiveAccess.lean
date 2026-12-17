import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFault
import bench.dist.moe.all_to_all_single_2d.Proofs.GridAccess

/-! D1 #1472. Access classification for arbitrary prefixes with one
compiled receiver per (destination, source) pair. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (sendAgent midBook midMarker)
open private original idle from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private Grid.issued_access from bench.dist.moe.all_to_all_single_2d.Proofs.GridAccess

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
variable {init : DistState} {cs : Schedule} {f : Config PC}

private def AccessShape (p : Params) (sms : Nat) (x : Occurrence) : Prop :=
  (∃ d s : Fin p.W, x = .segment (worker d s) (reads p d s) (writes p d s)) ∨
  (∃ d : Fin p.W, x = .issued (midProxyOf d) ⟨midProxyOf d, (midBook d).release, .noValue⟩) ∨
  (∃ d s : Fin p.W, x = .issued (worker d s) ⟨worker d s, (midBook d).acquire, .noValue⟩) ∨
  ∃ s d pid : Fin p.W, ∃ start,
    x = .delivered (sendAgent s pid) (Grid.transfer p s pid d) start ∧ d ∈ Grid.targets p.W sms pid

private theorem history_shape (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {x : Occurrence} {q k m} (mem : x ∈ f.history) (acc : x.access q k m) :
    AccessShape p sms x := by
  let l := plug p rows cols (Grid.launch p sms w)
  let ok := fun (v : Config PC) => x ∈ v.history → AccessShape p sms x
  have one {u v xs c} (pre : Run l (l.initial init) xs u) (mv : step l u c v) (old : ok u) :
      ok v := by
    intro hit
    obtain ⟨_,z,reach,rel⟩ := project safe pre
    cases mv with
    | @segment a pc seg _ atPC code =>
      rcases List.mem_append.mp hit with prior | last
      · exact old prior
      obtain rfl := List.mem_singleton.mp last
      have nonidle : ∀ b, seg ≠ idleSeg b := by
        rintro b rfl
        cases k <;> cases m <;> simp [Occurrence.access, idleSeg] at acc
      rcases active pre atPC with ctrl | ⟨d,s,rfl⟩
      · have prog := (original (rows := rows) (cols := cols) (sms := sms) (w := w) ctrl).1
        unfold l at code
        rw [prog, (idle ctrl pc u.mem u.mem).1] at code
        exact (nonidle a code).elim
      · unfold l at code
        rw [program_worker] at code
        cases pc with
        | copyAll => subst seg; exact .inl ⟨d,s,rfl⟩
        | _ => exact (nonidle _ code).elim
    | @fire a h t cont _ _ pc _ grp =>
      rcases active pre pc with ctrl | ⟨d,s,rfl⟩
      · have projected := (rel.pc _ ctrl).symm.trans pc
        obtain ⟨actor,data,rfl,_⟩ := Grid.waiting_kind reach projected
        cases grp with
        | cons _ _ _ _ rest =>
          cases rest
          rcases List.mem_append.mp hit with prior | last
          · exact old prior
          obtain rfl := List.mem_singleton.mp last
          obtain ⟨b,e,v⟩ := h
          dsimp only at actor data
          subst b v
          rcases Grid.issued_access reach projected acc with ⟨d,rfl,eq⟩ | ⟨d,rfl,_⟩
          · change e = _ at eq
            subst e
            exact .inr (.inl ⟨d,rfl⟩)
          · simp [control,roleOf_copy] at ctrl
      · obtain ⟨i,m,emit⟩ := emitted pre pc
        unfold l at emit
        rw [program_worker] at emit
        cases i <;> cases emit
        cases grp with
        | cons _ _ _ _ rest =>
          cases rest
          rcases List.mem_append.mp hit with prior | last
          · exact old prior
          obtain rfl := List.mem_singleton.mp last
          exact .inr (.inr (.inl ⟨d,s,rfl⟩))
    | @deliver front back o b oldCount pend =>
      rcases List.mem_append.mp hit with prior | last
      · exact old prior
      obtain rfl := List.mem_singleton.mp last
      have present : packet o ∈ z.pending.map packet := by
        rw [← rel.pending,pend]
        exact List.mem_map_of_mem (by simp)
      obtain ⟨y,hy,eq⟩ := List.mem_map.mp present
      obtain ⟨s,pid,d,own,target,tr⟩ := Grid.pending_route reach y hy
      simp only [packet,Prod.mk.injEq] at eq
      exact .inr (.inr (.inr ⟨s,d,pid,o.start,
        by rw [eq.1.symm.trans own,eq.2.1.symm.trans tr],target⟩))
  have go {u v xs ys} (steps : Run l u ys v) (past : Run l (l.initial init) xs u) :
      ok u → ok v := by
    induction steps generalizing xs with
    | nil => exact id
    | cons mv _ ih => exact fun old => ih (append_step past mv) (one past mv old)
  exact go run (.nil _) (by simp [ok, Launch.initial]) mem

/-- Every access identifies a worker slice, a release or acquire of the
rank's marker, or a delivery on the physical sender's strided route. -/
theorem classify_access (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : f.history[i]? = some x) (hacc : x.access q k m) :
    -- Case 1: The worker segment reading `recv_buf` or writing `output`
    (∃ d s : Fin p.W, x = .segment (worker d s) (reads p d s) (writes p d s) ∧
      ((k = .load ∧ m = .plain ∧ q ∈ reads p d s) ∨
       (k = .store ∧ m = .plain ∧ q ∈ writes p d s))) ∨
    -- Case 2: `midProxy d` releasing `midMarker d`
    (∃ d : Fin p.W, x = .issued (midProxyOf d) ⟨midProxyOf d, (HostBarrier.midBook d.val).release, .noValue⟩ ∧
      q = HostBarrier.midMarker d.val ∧ k = .update ∧ m = .atomic .gpu .release) ∨
    -- Case 3: The same worker acquiring `midMarker d`
    (∃ d s : Fin p.W, x = .issued (worker d s) ⟨worker d s, (HostBarrier.midBook d.val).acquire, .noValue⟩ ∧
      q = HostBarrier.midMarker d.val ∧ k = .load ∧ m = .atomic .gpu .acquire) ∨
    -- Case 4: delivery from the physical sender for this strided destination
    (∃ s d pid : Fin p.W, ∃ start, x = .delivered (sendAgent s pid) (Grid.transfer p s pid d) start ∧
      d ∈ Grid.targets p.W sms pid ∧
      ((k = .store ∧ m = .plain ∧ ∃ idx < p.count s d * p.H, q = p.recvCell s d idx) ∨
       (k = .load ∧ m = .plain ∧ ∃ idx < p.count s d * p.H, q = p.sendCell s d idx))) := by
  rcases history_shape safe run (List.mem_of_getElem? hi) hacc with
    ⟨d, s, rfl⟩ | ⟨d, rfl⟩ | ⟨d, s, rfl⟩ | ⟨s, d, pid, start, rfl, target⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · exact Or.inl ⟨d, s, rfl, Or.inl ⟨rfl, rfl, hacc⟩⟩
    · exact Or.inl ⟨d, s, rfl, Or.inr ⟨rfl, rfl, hacc⟩⟩
  · simp only [Occurrence.access, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release,
      Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inl ⟨d, rfl, rfl, rfl, rfl⟩)
  · simp only [Occurrence.access, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire,
      Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inl ⟨d, s, rfl, rfl, rfl, rfl⟩))
  · simp only [Occurrence.access, Event.accesses, Grid.transfer, sendTransfer, List.mem_append, List.mem_map,
      List.mem_range, Option.map_some, Option.getD_some, Bump.accesses, List.not_mem_nil, or_false] at hacc
    rcases hacc with (⟨_, ⟨idx, hidx, rfl⟩, heq⟩ | hsrc)
    · simp only [Prod.mk.injEq] at heq
      obtain ⟨rfl, rfl, rfl⟩ := heq
      exact Or.inr (Or.inr (Or.inr ⟨s, d, pid, start, rfl, target, Or.inl ⟨rfl, rfl, idx, hidx, rfl⟩⟩))
    · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
      obtain ⟨_, ⟨idx, hidx, rfl⟩, heq⟩ := hsrc
      simp only [Prod.mk.injEq] at heq
      obtain ⟨rfl, rfl, rfl⟩ := heq
      exact Or.inr (Or.inr (Or.inr ⟨s, d, pid, start, rfl, target, Or.inr ⟨rfl, rfl, idx, hidx, rfl⟩⟩))

#axiomsClean history_shape
/--
info: Trust assumptions used by history_shape:
  none
-/
#guard_msgs in
#print_trust_assumptions history_shape

#axiomsClean classify_access
/--
info: Trust assumptions used by classify_access:
  none
-/
#guard_msgs in
#print_trust_assumptions classify_access

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
