import VeriTile.Dist.Judgment
import VeriTile.Dist.HostBarrier
import VeriTile.Dist.CurrentStreamOrder.Source
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout
import bench.dist.moe.all_to_all_single_2d.Proofs.HostBarrier

/-! Complete S4 + S7 distributed correctness proof for single-call repaired MoE D1
(`all_to_all_single_2d_fixed.py`, `#182`, `#1331`), lowered through signed §5.9
`HostBarrier` with distinct proxies for `D1:184` and `D1:204` and B3(b)
`CurrentStreamOrder` stream handoff at `reach = .ownRank`.

Models each rank `r : Fin p.W` on arbitrary `p : Params` (`0 < p.H`, `p.FitsCapacity`),
arbitrary `w : CellWrites`, and arbitrary `init : DistState` (with `FreshMidMarkers p.W init`
for the private B3(b) bookkeeping words):
1. `all_to_all_single_2d_kernel` (`D1:180`, modeled at the caller argument `num_sm = W` of
   `grid = (num_sm, )` at `D1:179`; the loop `for tgt_rank in range(pid, WORLD_SIZE, npid)` at
   `D1:62` then gives each CTA one target): `W` distinct
   1-D sender CTAs `sendAgent r d = .cta ⟨r, [3 + d]⟩` (`d : Fin p.W`), each issuing one
   unsignalled `putmem_nbi_block` transfer `sendTransfer p r d` completing on
   `.delivered (sendAgent r d)`.
2. Mid-call `nvshmem_barrier_all_on_stream()` (`D1:184`): distinct proxy CTA
   `midProxy r = .cta ⟨r, [1]⟩` executing the exact §5.9 `Call.plan` for `midRound = ⟨0, 1⟩`
   (`W * W` `GE 1` delivery waits on `.delivered (sendAgent k d)`, then M2 rendezvous arrive +
   `GE W` wait on `.rendezvous 1`), followed AFTER the rendezvous wait by the B3(b)
   `CurrentStreamOrder` private-word release on `midMarker r` (`D1.mid.stream`).
3. Local unpack `cp_from_recv_buf` (`D1:188`, `IS_INTRA_NODE = False`): copy CTA
   `rankAgent r = .cta ⟨r, [0]⟩` acquires `midMarker r` (`GE 1`, GPU-acquire) and executes
   `p.copyAllSeg r "output"`.
4. Trailing `nvshmem_barrier_all_on_stream()` (`D1:204`): distinct proxy CTA
   `trailProxy r = .cta ⟨r, [2]⟩` executing the exact §5.9 `Call.plan` for `trailRound = ⟨1, 1⟩`
   (`W * W` `GE 1` delivery waits, then M2 rendezvous arrive + `GE W` wait on `.rendezvous 3`).

Proves over every reachable prefix and every completed schedule at `reach = .ownRank`, with
**zero new `CountingEdge`s** (`SyncEdge.hb_of_readsFrom` for delivery waits, PO, and the
allowlisted `CurrentStreamOrder.sourceCompletion` for the B3(b) marker handoff):
- `sound`: `SoundLaunch (launch p w)` (including M2 `RosterDiscipline` on both `.rendezvous 1`
  and `.rendezvous 3`, for arbitrary `init`)
- `mid_run_admitted` & `trail_run_admitted`: signed §5.9 `Call.RunAdmitted` on EVERY reachable
  run for BOTH `D1:184` (`midProxy`) and `D1:204` (`trailProxy`) at `reach = .ownRank`
- `drf`: `DRF (launch p w) init` under `FreshMidMarkers` and B3(b) `same_rank_current_stream_order`
- `no_fault`: `∀ sched f, Run ... f → ¬ Fault ... f`
- `can_complete_from_every_prefix`, `completes`, `implements_all` against signed S7
  `AllToAllV p.compactLayout` (on `"output"`), signed S7 `AllToAllV p.slottedLayout`
  (on `"recv_buf"`), exact physical cell equalities, and exact frame on untouched cells.

`#print_trust_assumptions` reports `same_rank_current_stream_order (semantic source)` on
`drf` / `completes` / `implements_all` (non-vacuous B3(b) `D1:184 → D1:188` handoff) and
`same_rank_stream_join_order (semantic source)` on `mid_run_admitted` / `trail_run_admitted`
(vacuous with `joins = []`). -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.MoeAllToAllSingle2D.Layout
open VeriTile.Dist.HostBarrier (agentEvents barrierArrivals)
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

/-! ## Shared legacy helpers (retained for `TwoCallReuse` and `Negatives`) -/

def barCounter : Counter := .rendezvous 1
def arriveEv : Event := .bump ⟨barCounter, .add, 1, .shmem .release⟩
def waitEv (thresh : Nat) : Event := .wait barCounter .ge thresh (.shmem .acquire)

def participants (W : Nat) : List Agent :=
  (List.finRange W).map rankAgent

theorem participants_nodup (W : Nat) : (participants W).Nodup := by
  unfold participants
  exact (List.nodup_finRange W).map (fun _ _ h => rankAgent_inj h)

theorem mem_participants_iff {W : Nat} {a : Agent} :
    a ∈ participants W ↔ ∃ r : Fin W, a = rankAgent r := by
  simp only [participants, List.mem_map, List.mem_finRange, true_and]
  constructor
  · rintro ⟨r, rfl⟩; exact ⟨r, rfl⟩
  · rintro ⟨r, rfl⟩; exact ⟨r, rfl⟩

theorem participants_length (W : Nat) : (participants W).length = W := by
  simp [participants]

def histArrivals (h : History) (a : Agent) : Nat :=
  (h.filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨barCounter, .add, 1, .shmem .release⟩))

theorem histArrivals_append (h₁ h₂ : History) (a : Agent) :
    histArrivals (h₁ ++ h₂) a = histArrivals h₁ a + histArrivals h₂ a := by
  simp [histArrivals, List.filterMap_append, List.countP_append]

theorem writes_frame (w : CellWrites) (q : Addr) (dst : Nat → Addr) (val : Nat → MemCell)
    (ks : List Nat) (s : DistState) (away : ∀ k ∈ ks, q ≠ dst k) :
    (ks.foldl (fun acc k => w.put acc (dst k) (val k)) s).cell q = s.cell q := by
  induction ks generalizing s with
  | nil => rfl
  | cons k ks ih =>
    exact (ih _ (fun j hj => away j (List.mem_cons_of_mem _ hj))).trans
      (w.read_other _ _ _ _ (away k List.mem_cons_self))

theorem writes_hit (w : CellWrites) (q : Addr) (dst : Nat → Addr) (val : Nat → MemCell)
    (ks : List Nat) (s : DistState) (v : MemCell)
    (agree : ∀ k ∈ ks, dst k = q → val k = v)
    (hit : (∃ k ∈ ks, dst k = q) ∨ s.cell q = v) :
    (ks.foldl (fun acc k => w.put acc (dst k) (val k)) s).cell q = v := by
  induction ks generalizing s with
  | nil => simpa using hit
  | cons k ks ih =>
    apply ih _ (fun j hj => agree j (List.mem_cons_of_mem _ hj))
    dsimp only
    by_cases hkq : dst k = q
    · right; rw [hkq, w.read_same]; exact agree k List.mem_cons_self hkq
    · rw [w.read_other _ _ _ _ (Ne.symm hkq)]
      rcases hit with ⟨j, hj, hjeq⟩ | hsame
      · rcases List.mem_cons.mp hj with rfl | hj'
        · exact absurd hjeq hkq
        · exact Or.inl ⟨j, hj', hjeq⟩
      · exact Or.inr hsame

private theorem zip_map_eq {α β γ : Type} (xs : List α) (f : α → β) (g : α → γ) :
    (xs.map f).zip (xs.map g) = xs.map (fun x => (f x, g x)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

theorem deliverMemory_putTransfer (p : Params) (w : CellWrites) (m : Machine)
    (s d : Fin p.W) (ticket old : Nat) :
    deliverMemory w m ⟨rankAgent s, p.putTransfer s d, ticket, none⟩
        ⟨.delivered (rankAgent s), .add, 1, .shmem .release⟩ old =
      (List.range (p.count s d * p.H)).foldl
        (fun acc k => w.put acc (p.recvCell s d k) (m.mem.cell (p.sendCell s d k))) m.mem := by
  simp [deliverMemory, Params.putTransfer, bumpMem, List.map_map, zip_map_eq,
    List.foldl_map, Function.comp_def]

theorem deliverMemory_putTransfer_hit (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (m : Machine) (s d : Fin p.W) (ticket old : Nat)
    {k : Nat} (hk : k < p.count s d * p.H) :
    (deliverMemory w m ⟨rankAgent s, p.putTransfer s d, ticket, none⟩
        ⟨.delivered (rankAgent s), .add, 1, .shmem .release⟩ old).cell (p.recvCell s d k) =
      m.mem.cell (p.sendCell s d k) := by
  rw [deliverMemory_putTransfer]
  refine writes_hit w _ (p.recvCell s d) (fun j => m.mem.cell (p.sendCell s d j))
    (List.range (p.count s d * p.H)) m.mem _ ?_ (Or.inl ⟨k, List.mem_range.mpr hk, rfl⟩)
  intro j hj heq
  have hjlt := List.mem_range.mp hj
  obtain ⟨_, _, hjk⟩ := p.recvCell_disjoint cap width hjlt hk heq
  rw [hjk]

theorem deliverMemory_putTransfer_frame (p : Params) (w : CellWrites) (m : Machine)
    (s d : Fin p.W) (ticket old : Nat) {q : Addr}
    (hq : ∀ k < p.count s d * p.H, q ≠ p.recvCell s d k) :
    (deliverMemory w m ⟨rankAgent s, p.putTransfer s d, ticket, none⟩
        ⟨.delivered (rankAgent s), .add, 1, .shmem .release⟩ old).cell q = m.mem.cell q := by
  rw [deliverMemory_putTransfer]
  exact writes_frame w q (p.recvCell s d) _ _ m.mem (fun k hk => hq k (List.mem_range.mp hk))

theorem putTransfer_inj_nonempty {p : Params} (width : 0 < p.H)
    {s₁ d₁ s₂ d₂ : Fin p.W} (hpos : 0 < p.count s₁ d₁)
    (heq : p.putTransfer s₁ d₁ = p.putTransfer s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  have hcomp := congrArg Transfer.completion heq
  simp only [Params.putTransfer, Option.some.injEq, Bump.mk.injEq, Counter.delivered.injEq] at hcomp
  have hs : s₁ = s₂ := rankAgent_inj hcomp.1
  subst hs
  have hdst := congrArg Transfer.dst heq
  have hmem1 : p.recvCell s₁ d₁ 0 ∈ (p.putTransfer s₁ d₁).dst := by
    simp only [Params.putTransfer, List.mem_map, List.mem_range]
    exact ⟨0, Nat.mul_pos hpos width, rfl⟩
  rw [hdst] at hmem1
  simp only [Params.putTransfer, List.mem_map, List.mem_range] at hmem1
  obtain ⟨k₂, _, hk₂⟩ := hmem1
  have hd : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space hk₂.symm))
  exact ⟨rfl, hd⟩

/-! ## §5.9 `HostBarrier` + B3(b) `CurrentStreamOrder` single-call model -/

abbrev sendAgentOf {W : Nat} (s d : Fin W) : Agent := HostBarrier.sendAgent s.val d.val
abbrev midProxyOf {W : Nat} (r : Fin W) : Agent := HostBarrier.midProxy r.val
abbrev trailProxyOf {W : Nat} (r : Fin W) : Agent := HostBarrier.trailProxy r.val
abbrev copyAgentOf {W : Nat} (r : Fin W) : Agent := HostBarrier.copyAgent r.val

theorem sendAgentOf_inj {W : Nat} {s₁ d₁ s₂ d₂ : Fin W}
    (h : sendAgentOf s₁ d₁ = sendAgentOf s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  obtain ⟨hs, hd⟩ := HostBarrier.sendAgent_inj h
  exact ⟨Fin.ext hs, Fin.ext hd⟩

theorem midProxyOf_inj {W : Nat} {r₁ r₂ : Fin W} (h : midProxyOf r₁ = midProxyOf r₂) : r₁ = r₂ :=
  Fin.ext (HostBarrier.midProxy_inj h)

theorem trailProxyOf_inj {W : Nat} {r₁ r₂ : Fin W} (h : trailProxyOf r₁ = trailProxyOf r₂) : r₁ = r₂ :=
  Fin.ext (HostBarrier.trailProxy_inj h)

/-- Per-sender-CTA unsignalled put transfer (`num_sm = W`, loop at `D1:62`): identical source and
destination cells to `p.putTransfer s d`, completing on `.delivered (sendAgentOf s d)`. -/
def sendTransfer (p : Params) (s d : Fin p.W) : Transfer :=
  let keys := List.range (p.count s d * p.H)
  ⟨keys.map (p.sendCell s d), keys.map (p.recvCell s d), Bool.true,
   some ⟨.delivered (sendAgentOf s d), .add, 1, .shmem .release⟩⟩

theorem sendTransfer_lengths (p : Params) (s d : Fin p.W) :
    (sendTransfer p s d).src.length = (sendTransfer p s d).dst.length := by
  simp [sendTransfer]

theorem sendTransfer_inj {p : Params} {s₁ d₁ s₂ d₂ : Fin p.W}
    (heq : sendTransfer p s₁ d₁ = sendTransfer p s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  have hcomp := congrArg Transfer.completion heq
  simp only [sendTransfer, Option.some.injEq, Bump.mk.injEq, Counter.delivered.injEq] at hcomp
  exact sendAgentOf_inj hcomp.1

theorem sendTransfer_accessible (p : Params) (s d : Fin p.W) :
    (Event.complete (sendTransfer p s d)).AccessibleBy isSymm (sendAgentOf s d) := by
  intro k q m hmem
  simp only [Event.accesses, sendTransfer, List.mem_append, List.mem_map, List.mem_range] at hmem
  rcases hmem with (⟨_, ⟨idx, _, rfl⟩, hq⟩ | hsrc) | hbump
  · cases hq
    simp [AccessibleAt, Accessible, isSymm, Params.recvCell, recvAddr, sendAgentOf,
      HostBarrier.sendAgent]
  · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
    rcases hsrc with ⟨_, ⟨idx, _, rfl⟩, hq⟩
    cases hq
    simp [AccessibleAt, Accessible, isSymm, Params.sendCell, sendAddr, sendAgentOf,
      HostBarrier.sendAgent]
  · simp [Bump.accesses] at hbump

theorem deliverMemory_sendTransfer (p : Params) (w : CellWrites) (m : Machine)
    (s d : Fin p.W) (ticket old : Nat) :
    deliverMemory w m ⟨sendAgentOf s d, sendTransfer p s d, ticket, none⟩
        ⟨.delivered (sendAgentOf s d), .add, 1, .shmem .release⟩ old =
      (List.range (p.count s d * p.H)).foldl
        (fun acc k => w.put acc (p.recvCell s d k) (m.mem.cell (p.sendCell s d k))) m.mem := by
  simp [deliverMemory, sendTransfer, bumpMem, List.map_map, zip_map_eq,
    List.foldl_map, Function.comp_def]

theorem deliverMemory_sendTransfer_hit (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (m : Machine) (s d : Fin p.W) (ticket old : Nat)
    {k : Nat} (hk : k < p.count s d * p.H) :
    (deliverMemory w m ⟨sendAgentOf s d, sendTransfer p s d, ticket, none⟩
        ⟨.delivered (sendAgentOf s d), .add, 1, .shmem .release⟩ old).cell (p.recvCell s d k) =
      m.mem.cell (p.sendCell s d k) := by
  rw [deliverMemory_sendTransfer]
  refine writes_hit w _ (p.recvCell s d) (fun j => m.mem.cell (p.sendCell s d j))
    (List.range (p.count s d * p.H)) m.mem _ ?_ (Or.inl ⟨k, List.mem_range.mpr hk, rfl⟩)
  intro j hj heq
  have hjlt := List.mem_range.mp hj
  obtain ⟨_, _, hjk⟩ := p.recvCell_disjoint cap width hjlt hk heq
  rw [hjk]

theorem deliverMemory_sendTransfer_frame (p : Params) (w : CellWrites) (m : Machine)
    (s d : Fin p.W) (ticket old : Nat) {q : Addr}
    (hq : ∀ k < p.count s d * p.H, q ≠ p.recvCell s d k) :
    (deliverMemory w m ⟨sendAgentOf s d, sendTransfer p s d, ticket, none⟩
        ⟨.delivered (sendAgentOf s d), .add, 1, .shmem .release⟩ old).cell q = m.mem.cell q := by
  rw [deliverMemory_sendTransfer]
  exact writes_frame w q (p.recvCell s d) _ _ m.mem (fun k hk => hq k (List.mem_range.mp hk))

theorem sendTransfer_dst_disjoint (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    {s₁ d₁ s₂ d₂ : Fin p.W} (hne : (s₁, d₁) ≠ (s₂, d₂)) {q : Addr}
    (h₁ : q ∈ (sendTransfer p s₁ d₁).dst) (h₂ : q ∈ (sendTransfer p s₂ d₂).dst) : False :=
  p.putTransfer_dst_disjoint cap width hne h₁ h₂

theorem sendTransfer_src_ne_dst (p : Params) {s₁ d₁ s₂ d₂ : Fin p.W} {q : Addr}
    (h₁ : q ∈ (sendTransfer p s₁ d₁).src) (h₂ : q ∈ (sendTransfer p s₂ d₂).dst) : False :=
  p.putTransfer_src_ne_dst h₁ h₂

def midCounter : Counter := VeriTile.Dist.HostBarrier.counter HostBarrier.midRound
def trailCounter : Counter := VeriTile.Dist.HostBarrier.counter HostBarrier.trailRound

theorem midCounter_ne_trailCounter : midCounter ≠ trailCounter := HostBarrier.mid_ne_trail_counter

def midRoster (W : Nat) : List Agent := (HostBarrier.midTeam W 0).map (·.proxy)
def trailRoster (W : Nat) : List Agent := (HostBarrier.trailTeam W 0).map (·.proxy)

theorem midRoster_eq (W : Nat) : midRoster W = (List.range W).map HostBarrier.midProxy := by
  simp [midRoster, HostBarrier.midTeam, HostBarrier.midCall, Function.comp_def]

theorem trailRoster_eq (W : Nat) : trailRoster W = (List.range W).map HostBarrier.trailProxy := by
  simp [trailRoster, HostBarrier.trailTeam, HostBarrier.trailCall, Function.comp_def]

theorem midRoster_nodup (W : Nat) : (midRoster W).Nodup := by
  rw [midRoster_eq]
  exact List.nodup_range.map (fun _ _ h => HostBarrier.midProxy_inj h)

theorem trailRoster_nodup (W : Nat) : (trailRoster W).Nodup := by
  rw [trailRoster_eq]
  exact List.nodup_range.map (fun _ _ h => HostBarrier.trailProxy_inj h)

theorem midRoster_length (W : Nat) : (midRoster W).length = W := by
  rw [midRoster_eq]; simp

theorem trailRoster_length (W : Nat) : (trailRoster W).length = W := by
  rw [trailRoster_eq]; simp

theorem mem_midRoster_iff {W : Nat} {a : Agent} :
    a ∈ midRoster W ↔ ∃ r : Fin W, a = midProxyOf r := by
  rw [midRoster_eq]
  simp only [List.mem_map, List.mem_range]
  constructor
  · rintro ⟨r, hr, rfl⟩; exact ⟨⟨r, hr⟩, rfl⟩
  · rintro ⟨r, rfl⟩; exact ⟨r.val, r.isLt, rfl⟩

theorem mem_trailRoster_iff {W : Nat} {a : Agent} :
    a ∈ trailRoster W ↔ ∃ r : Fin W, a = trailProxyOf r := by
  rw [trailRoster_eq]
  simp only [List.mem_map, List.mem_range]
  constructor
  · rintro ⟨r, hr, rfl⟩; exact ⟨⟨r, hr⟩, rfl⟩
  · rintro ⟨r, rfl⟩; exact ⟨r.val, r.isLt, rfl⟩

/-- Events executed by `midProxy r`: the exact §5.9 `midCall.plan`, followed AFTER the
`.rendezvous 1` wait by the B3(b) `CurrentStreamOrder` private-word release on `midMarker r`. -/
def midEvents (W r : Nat) : List Event :=
  (HostBarrier.midCall r 0).plan (HostBarrier.midTeam W 0) (HostBarrier.d1Issued W) HostBarrier.midRound ++
  [(HostBarrier.midBook r).release]

/-- Events executed by `trailProxy r`: the exact §5.9 `trailCall.plan` on `.rendezvous 3`. -/
def trailEvents (W r : Nat) : List Event :=
  (HostBarrier.trailCall r 0).plan (HostBarrier.trailTeam W 0) (HostBarrier.d1Issued W) HostBarrier.trailRound

theorem midEvents_eq (W r : Nat) :
    midEvents W r =
      HostBarrier.allDeliveryWaits W ++
      [.bump ⟨midCounter, .add, 1, .shmem .release⟩,
       .wait midCounter .ge W (.shmem .acquire),
       (HostBarrier.midBook r).release] := by
  unfold midEvents midCounter
  rw [HostBarrier.midCall_plan W r]
  simp [VeriTile.Dist.HostBarrier.counter, HostBarrier.midRound]

theorem trailEvents_eq (W r : Nat) :
    trailEvents W r =
      HostBarrier.allDeliveryWaits W ++
      [.bump ⟨trailCounter, .add, 1, .shmem .release⟩,
       .wait trailCounter .ge W (.shmem .acquire)] := by
  unfold trailEvents trailCounter
  rw [HostBarrier.trailCall_plan W r]
  simp [VeriTile.Dist.HostBarrier.counter, HostBarrier.trailRound]

theorem midEvents_length (W r : Nat) : (midEvents W r).length = W * W + 3 := by
  rw [midEvents_eq, List.length_append, HostBarrier.allDeliveryWaits_length]; rfl

theorem trailEvents_length (W r : Nat) : (trailEvents W r).length = W * W + 2 := by
  rw [trailEvents_eq, List.length_append, HostBarrier.allDeliveryWaits_length]; rfl

theorem midEvents_getElem?_wait (W r idx : Nat) (hlt : idx < W * W) :
    (midEvents W r)[idx]? =
      some (.wait (.delivered (HostBarrier.sendAgent (idx / W) (idx % W))) .ge 1 (.shmem .acquire)) := by
  rw [midEvents_eq, List.getElem?_append_left (by rw [HostBarrier.allDeliveryWaits_length]; exact hlt)]
  exact HostBarrier.allDeliveryWaits_getElem? W idx hlt

theorem midEvents_getElem?_arrive (W r : Nat) :
    (midEvents W r)[W * W]? = some (.bump ⟨midCounter, .add, 1, .shmem .release⟩) := by
  rw [midEvents_eq, List.getElem?_append_right (by rw [HostBarrier.allDeliveryWaits_length])]
  rw [HostBarrier.allDeliveryWaits_length, Nat.sub_self]; rfl

theorem midEvents_getElem?_rvWait (W r : Nat) :
    (midEvents W r)[W * W + 1]? = some (.wait midCounter .ge W (.shmem .acquire)) := by
  rw [midEvents_eq, List.getElem?_append_right (by rw [HostBarrier.allDeliveryWaits_length]; omega)]
  rw [HostBarrier.allDeliveryWaits_length]
  have : W * W + 1 - W * W = 1 := by omega
  rw [this]; rfl

theorem midEvents_getElem?_release (W r : Nat) :
    (midEvents W r)[W * W + 2]? = some (HostBarrier.midBook r).release := by
  rw [midEvents_eq, List.getElem?_append_right (by rw [HostBarrier.allDeliveryWaits_length]; omega)]
  rw [HostBarrier.allDeliveryWaits_length]
  have : W * W + 2 - W * W = 2 := by omega
  rw [this]; rfl

theorem trailEvents_getElem?_wait (W r idx : Nat) (hlt : idx < W * W) :
    (trailEvents W r)[idx]? =
      some (.wait (.delivered (HostBarrier.sendAgent (idx / W) (idx % W))) .ge 1 (.shmem .acquire)) := by
  rw [trailEvents_eq, List.getElem?_append_left (by rw [HostBarrier.allDeliveryWaits_length]; exact hlt)]
  exact HostBarrier.allDeliveryWaits_getElem? W idx hlt

theorem trailEvents_getElem?_arrive (W r : Nat) :
    (trailEvents W r)[W * W]? = some (.bump ⟨trailCounter, .add, 1, .shmem .release⟩) := by
  rw [trailEvents_eq, List.getElem?_append_right (by rw [HostBarrier.allDeliveryWaits_length])]
  rw [HostBarrier.allDeliveryWaits_length, Nat.sub_self]; rfl

theorem trailEvents_getElem?_rvWait (W r : Nat) :
    (trailEvents W r)[W * W + 1]? = some (.wait trailCounter .ge W (.shmem .acquire)) := by
  rw [trailEvents_eq, List.getElem?_append_right (by rw [HostBarrier.allDeliveryWaits_length]; omega)]
  rw [HostBarrier.allDeliveryWaits_length]
  have : W * W + 1 - W * W = 1 := by omega
  rw [this]; rfl

/-- Initial-zero precondition on the private B3(b) `CurrentStreamOrder` bookkeeping words
`HostBarrier.midMarker r` (`D1.mid.stream`). -/
def FreshMidMarkers (W : Nat) (init : DistState) : Prop :=
  ∀ r : Fin W, (init.cell (HostBarrier.midMarker r.val)).readAs .nat = some 0

/-! ## Single-call program and §5.9 launch (`reach = .ownRank`) -/

inductive PC where
  | send
  | proxy (i : Nat)
  | copyAcquire
  | copyAll
  | done
  deriving DecidableEq

noncomputable def sendProgram (p : Params) (s d : Fin p.W) : AgentProgram PC where
  segment _ := idleSeg (sendAgentOf s d)
  next pc _ :=
    match pc with
    | .send => .emitGroup ⟨sendAgentOf s d, .initiate (sendTransfer p s d), .noValue⟩ [] (fun _ => .done)
    | _ => .finish

def proxyProgram (a : Agent) (evs : List Event) : AgentProgram PC where
  segment _ := idleSeg a
  next pc _ :=
    match pc with
    | .proxy i =>
      match evs[i]? with
      | some e => .emitGroup ⟨a, e, .noValue⟩ [] (fun _ => .proxy (i + 1))
      | none => .finish
    | _ => .finish

noncomputable def copyProgram (p : Params) (r : Fin p.W) : AgentProgram PC where
  segment
    | .copyAll => p.copyAllSeg r "output"
    | _ => idleSeg (copyAgentOf r)
  next pc _ :=
    match pc with
    | .copyAcquire =>
      .emitGroup ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩ [] (fun _ => .copyAll)
    | _ => .finish

def dummyProgram (a : Agent) : AgentProgram PC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Single-call repaired D1 launch (`all_to_all_single_2d_fixed.py`), lowered through signed
§5.9 `HostBarrier` at `reach = .ownRank` with distinct proxies for `D1:184` and `D1:204`
and B3(b) `CurrentStreamOrder` handoff from `midProxy r` to `rankAgent r`. -/
noncomputable def launch (p : Params) (w : CellWrites) : Launch PC where
  program a :=
    match a with
    | .cta ⟨rv, [pid]⟩ =>
      if h : rv < p.W then
        if pid = 0 then copyProgram p ⟨rv, h⟩
        else if pid = 1 then proxyProgram (HostBarrier.midProxy rv) (midEvents p.W rv)
        else if pid = 2 then proxyProgram (HostBarrier.trailProxy rv) (trailEvents p.W rv)
        else if hd : 3 ≤ pid ∧ pid - 3 < p.W then sendProgram p ⟨rv, h⟩ ⟨pid - 3, hd.2⟩
        else dummyProgram a
      else dummyProgram a
    | _ => dummyProgram a
  start a :=
    match a with
    | .cta ⟨rv, [pid]⟩ =>
      if rv < p.W then
        if pid = 0 then some .copyAcquire
        else if pid = 1 then some (.proxy 0)
        else if pid = 2 then some (.proxy 0)
        else if 3 ≤ pid ∧ pid - 3 < p.W then some .send
        else none
      else none
    | _ => none
  symm := isSymm
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    if c = midCounter then some (midRoster p.W)
    else if c = trailCounter then some (trailRoster p.W)
    else none
  cells := w

/-- Role classification of active agents in `SingleCall.launch`. -/
inductive Role (W : Nat) where
  | send (s d : Fin W)
  | mid (r : Fin W)
  | copy (r : Fin W)
  | trail (r : Fin W)
  deriving DecidableEq

def roleOf (W : Nat) (a : Agent) : Option (Role W) :=
  match a with
  | .cta ⟨rv, [pid]⟩ =>
    if h : rv < W then
      if pid = 0 then some (.copy ⟨rv, h⟩)
      else if pid = 1 then some (.mid ⟨rv, h⟩)
      else if pid = 2 then some (.trail ⟨rv, h⟩)
      else if hd : 3 ≤ pid ∧ pid - 3 < W then some (.send ⟨rv, h⟩ ⟨pid - 3, hd.2⟩)
      else none
    else none
  | _ => none

theorem roleOf_send {W : Nat} (s d : Fin W) : roleOf W (sendAgentOf s d) = some (.send s d) := by
  have h2 : 3 + d.val ≠ 1 := by omega
  have h3 : 3 + d.val ≠ 2 := by omega
  have h4 : 3 ≤ 3 + d.val ∧ 3 + d.val - 3 < W := ⟨by omega, by omega⟩
  simp [roleOf, sendAgentOf, HostBarrier.sendAgent, s.isLt, h2, h3, h4]

theorem roleOf_mid {W : Nat} (r : Fin W) : roleOf W (midProxyOf r) = some (.mid r) := by
  simp [roleOf, midProxyOf, HostBarrier.midProxy, r.isLt]

theorem roleOf_copy {W : Nat} (r : Fin W) : roleOf W (copyAgentOf r) = some (.copy r) := by
  simp [roleOf, copyAgentOf, HostBarrier.copyAgent, r.isLt]

theorem roleOf_trail {W : Nat} (r : Fin W) : roleOf W (trailProxyOf r) = some (.trail r) := by
  simp [roleOf, trailProxyOf, HostBarrier.trailProxy, r.isLt]

private theorem inr2 {a b c : Prop} (h : c) : a ∨ b ∨ c := Or.inr (Or.inr h)

theorem roleOf_cases {W : Nat} (a : Agent) :
    (∃ s d : Fin W, a = sendAgentOf s d) ∨
    (∃ r : Fin W, a = midProxyOf r) ∨
    (∃ r : Fin W, a = copyAgentOf r) ∨
    (∃ r : Fin W, a = trailProxyOf r) ∨
    roleOf W a = none := by
  cases a with
  | cta c =>
    rcases c with ⟨rv, pids⟩
    cases pids with
    | nil => exact inr2 (inr2 rfl)
    | cons pid rest =>
      cases rest with
      | cons _ _ => exact inr2 (inr2 rfl)
      | nil =>
        by_cases hr : rv < W
        · by_cases h0 : pid = 0
          · subst h0; exact Or.inr (Or.inr (Or.inl ⟨⟨rv, hr⟩, rfl⟩))
          · by_cases h1 : pid = 1
            · subst h1; exact Or.inr (Or.inl ⟨⟨rv, hr⟩, rfl⟩)
            · by_cases h2 : pid = 2
              · subst h2; exact Or.inr (Or.inr (Or.inr (Or.inl ⟨⟨rv, hr⟩, rfl⟩)))
              · by_cases hd : 3 ≤ pid ∧ pid - 3 < W
                · exact Or.inl ⟨⟨rv, hr⟩, ⟨pid - 3, hd.2⟩, by simp [sendAgentOf, HostBarrier.sendAgent]; omega⟩
                · exact inr2 (inr2 (by simp [roleOf, hr, h0, h1, h2, hd]))
        · exact inr2 (inr2 (by simp [roleOf, hr]))
  | rank _ | group _ _ | thread _ _ _ => exact inr2 (inr2 rfl)

theorem launch_program_send (p : Params) (w : CellWrites) (s d : Fin p.W) :
    (launch p w).program (sendAgentOf s d) = sendProgram p s d := by
  have h2 : 3 + d.val ≠ 1 := by omega
  have h3 : 3 + d.val ≠ 2 := by omega
  have h4 : 3 ≤ 3 + d.val ∧ 3 + d.val - 3 < p.W := ⟨by omega, by omega⟩
  simp [launch, sendAgentOf, HostBarrier.sendAgent, s.isLt, h2, h3, h4]

theorem launch_program_mid (p : Params) (w : CellWrites) (r : Fin p.W) :
    (launch p w).program (midProxyOf r) = proxyProgram (midProxyOf r) (midEvents p.W r.val) := by
  simp [launch, midProxyOf, HostBarrier.midProxy, r.isLt]

theorem launch_program_copy (p : Params) (w : CellWrites) (r : Fin p.W) :
    (launch p w).program (copyAgentOf r) = copyProgram p r := by
  simp [launch, copyAgentOf, HostBarrier.copyAgent, r.isLt]

theorem launch_program_trail (p : Params) (w : CellWrites) (r : Fin p.W) :
    (launch p w).program (trailProxyOf r) = proxyProgram (trailProxyOf r) (trailEvents p.W r.val) := by
  simp [launch, trailProxyOf, HostBarrier.trailProxy, r.isLt]

theorem launch_start_send (p : Params) (w : CellWrites) (s d : Fin p.W) :
    (launch p w).start (sendAgentOf s d) = some .send := by
  have h2 : 3 + d.val ≠ 1 := by omega
  have h3 : 3 + d.val ≠ 2 := by omega
  have h4 : 3 ≤ 3 + d.val ∧ 3 + d.val - 3 < p.W := ⟨by omega, by omega⟩
  simp [launch, sendAgentOf, HostBarrier.sendAgent, s.isLt, h2, h3, h4]

theorem launch_start_mid (p : Params) (w : CellWrites) (r : Fin p.W) :
    (launch p w).start (midProxyOf r) = some (.proxy 0) := by
  simp [launch, midProxyOf, HostBarrier.midProxy, r.isLt]

theorem launch_start_copy (p : Params) (w : CellWrites) (r : Fin p.W) :
    (launch p w).start (copyAgentOf r) = some .copyAcquire := by
  simp [launch, copyAgentOf, HostBarrier.copyAgent, r.isLt]

theorem launch_start_trail (p : Params) (w : CellWrites) (r : Fin p.W) :
    (launch p w).start (trailProxyOf r) = some (.proxy 0) := by
  simp [launch, trailProxyOf, HostBarrier.trailProxy, r.isLt]

theorem launch_start_none_of_role (p : Params) (w : CellWrites) {a : Agent}
    (hnone : roleOf p.W a = none) : (launch p w).start a = none := by
  cases a with
  | cta c =>
    rcases c with ⟨rv, pids⟩
    cases pids with
    | nil => rfl
    | cons pid rest =>
      cases rest with
      | cons _ _ => rfl
      | nil =>
        simp only [roleOf] at hnone
        simp only [launch]
        split_ifs at hnone ⊢ <;> cases hnone <;> rfl
  | rank _ | group _ _ | thread _ _ _ => rfl

theorem launch_program_dummy_of_role (p : Params) (w : CellWrites) {a : Agent}
    (hnone : roleOf p.W a = none) : (launch p w).program a = dummyProgram a := by
  cases a with
  | cta c =>
    rcases c with ⟨rv, pids⟩
    cases pids with
    | nil => rfl
    | cons pid rest =>
      cases rest with
      | cons _ _ => rfl
      | nil =>
        simp only [roleOf] at hnone
        simp only [launch]
        split_ifs at hnone ⊢ <;> cases hnone <;> rfl
  | rank _ | group _ _ | thread _ _ _ => rfl

/-! ## Cursor functions and exact stages -/

structure Stages (W : Nat) where
  send : Fin W → Fin W → Nat
  mid : Fin W → Nat
  copy : Fin W → Nat
  trail : Fin W → Nat

def sendCursor (p : Params) (s d : Fin p.W) (st : Nat) : Option (Cursor PC) :=
  if st = 0 then some (.ready .send)
  else if st = 1 then some (.waiting ⟨sendAgentOf s d, .initiate (sendTransfer p s d), .noValue⟩ [] (fun _ => .done))
  else if st = 2 then some (.ready .done)
  else none

def copyCursor {W : Nat} (r : Fin W) (st : Nat) : Option (Cursor PC) :=
  if st = 0 then some (.ready .copyAcquire)
  else if st = 1 then some (.waiting ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩ [] (fun _ => .copyAll))
  else if st = 2 then some (.ready .copyAll)
  else none

def proxyCursor (a : Agent) (evs : List Event) (st : Nat) : Option (Cursor PC) :=
  if st < 2 * evs.length then
    if st % 2 = 0 then some (.ready (.proxy (st / 2)))
    else
      match evs[st / 2]? with
      | some e => some (.waiting ⟨a, e, .noValue⟩ [] (fun _ => .proxy (st / 2 + 1)))
      | none => none
  else if st = 2 * evs.length then some (.ready (.proxy evs.length))
  else none

private theorem proxyCursor_ready_cases {a : Agent} {evs : List Event} {st : Nat} {pc : PC}
    (h : proxyCursor a evs st = some (.ready pc)) :
    (st < 2 * evs.length ∧ st % 2 = 0 ∧ pc = .proxy (st / 2)) ∨
    (st = 2 * evs.length ∧ pc = .proxy evs.length) := by
  unfold proxyCursor at h
  by_cases h1 : st < 2 * evs.length
  · rw [if_pos h1] at h
    by_cases h2 : st % 2 = 0
    · rw [if_pos h2] at h; cases h; exact Or.inl ⟨h1, h2, rfl⟩
    · rw [if_neg h2] at h
      cases hget : evs[st / 2]? <;> rw [hget] at h <;> cases h
  · rw [if_neg h1] at h
    by_cases h3 : st = 2 * evs.length
    · rw [if_pos h3] at h; cases h; exact Or.inr ⟨h3, rfl⟩
    · rw [if_neg h3] at h; cases h

private theorem proxyCursor_waiting_cases {a : Agent} {evs : List Event} {st : Nat}
    {em : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    (h : proxyCursor a evs st = some (.waiting em t k)) :
    st < 2 * evs.length ∧ st % 2 = 1 ∧ t = [] ∧ k = (fun _ => .proxy (st / 2 + 1)) ∧
    ∃ e, evs[st / 2]? = some e ∧ em = ⟨a, e, .noValue⟩ := by
  unfold proxyCursor at h
  by_cases h1 : st < 2 * evs.length
  · rw [if_pos h1] at h
    by_cases h2 : st % 2 = 0
    · rw [if_pos h2] at h; cases h
    · rw [if_neg h2] at h
      rcases hget : evs[st / 2]? with _ | e
      · rw [hget] at h; cases h
      · rw [hget] at h
        simp only [Option.some.injEq, Cursor.waiting.injEq] at h
        obtain ⟨rfl, rfl, rfl⟩ := h
        exact ⟨h1, by omega, rfl, rfl, e, rfl, rfl⟩
  · rw [if_neg h1] at h
    by_cases h3 : st = 2 * evs.length
    · rw [if_pos h3] at h; cases h
    · rw [if_neg h3] at h; cases h

private theorem proxyCursor_none_iff {a : Agent} {evs : List Event} {st : Nat}
    (hle : st ≤ 2 * evs.length + 1) :
    proxyCursor a evs st = none ↔ st = 2 * evs.length + 1 := by
  unfold proxyCursor
  by_cases h1 : st < 2 * evs.length
  · rw [if_pos h1]
    by_cases h2 : st % 2 = 0
    · rw [if_pos h2]; constructor <;> intro h <;> [cases h; omega]
    · rw [if_neg h2]
      have hlt : st / 2 < evs.length := by omega
      cases hget : evs[st / 2]? with
      | none => exact absurd (List.getElem?_eq_none_iff.mp hget) (by omega)
      | some e => constructor <;> intro h <;> [cases h; omega]
  · rw [if_neg h1]
    by_cases h3 : st = 2 * evs.length
    · rw [if_pos h3]; constructor <;> intro h <;> [cases h; omega]
    · rw [if_neg h3]; constructor <;> intro _ <;> [omega; rfl]

/-! ## History, trace, and arithmetic helpers -/

def RouteDelivered (p : Params) (h : History) (s d : Fin p.W) : Prop :=
  ∃ (i st : Nat), h[i]? = some (Occurrence.delivered (sendAgentOf s d) (sendTransfer p s d) st)

private theorem hist_getElem?_append_left {h : History} {o : Occurrence} {i : Nat} {x : Occurrence}
    (hx : h[i]? = some x) : (h ++ [o])[i]? = some x := by
  have hlt := (List.getElem?_eq_some_iff.mp hx).1
  rw [List.getElem?_append_left hlt]; exact hx

private theorem hist_getElem?_append_cases {h : History} {o : Occurrence} {i : Nat} {x : Occurrence}
    (hx : (h ++ [o])[i]? = some x) :
    (i < h.length ∧ h[i]? = some x) ∨ (i = h.length ∧ x = o) := by
  have hlt := (List.getElem?_eq_some_iff.mp hx).1
  rw [List.length_append, List.length_singleton] at hlt
  by_cases hi : i < h.length
  · rw [List.getElem?_append_left hi] at hx; exact Or.inl ⟨hi, hx⟩
  · have heq : i = h.length := by omega
    subst heq
    rw [List.getElem?_append_right (Nat.le_refl _)] at hx
    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
    exact Or.inr ⟨rfl, hx.symm⟩

private theorem routeDelivered_append {p : Params} {h : History} {o : Occurrence} {s d : Fin p.W}
    (hd : RouteDelivered p h s d) : RouteDelivered p (h ++ [o]) s d := by
  obtain ⟨i, st, hi⟩ := hd
  exact ⟨i, st, hist_getElem?_append_left hi⟩

private theorem routeDelivered_append_nonDeliv {p : Params} {h : History} {o : Occurrence}
    {s d : Fin p.W} (hnd : ∀ a t st, o ≠ .delivered a t st) :
    RouteDelivered p (h ++ [o]) s d ↔ RouteDelivered p h s d := by
  constructor
  · rintro ⟨i, st, hi⟩
    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
    · exact ⟨i, st, hi'⟩
    · exact False.elim (hnd _ _ _ heq.symm)
  · exact routeDelivered_append

private theorem agentEvents_append (a : Agent) (h₁ h₂ : History) :
    agentEvents a (h₁ ++ h₂) = agentEvents a h₁ ++ agentEvents a h₂ := by
  simp [agentEvents, List.filterMap_append]

private theorem agentEvents_singleton_segment (a b : Agent) (R W : Set Addr) :
    agentEvents a [.segment b R W] = [] := rfl

private theorem agentEvents_singleton_delivered (a b : Agent) (t : Transfer) (st : Nat) :
    agentEvents a [.delivered b t st] = [] := rfl

private theorem agentEvents_singleton_issued (a b : Agent) (e : Emission) :
    agentEvents a [.issued b e] = if b = a then [e.event] else [] := by
  by_cases h : b = a <;> simp [agentEvents, h]

private theorem take_succ_eq_append {α : Type} (xs : List α) (n : Nat) (x : α)
    (hx : xs[n]? = some x) : xs.take (n + 1) = xs.take n ++ [x] := by
  rw [List.take_add_one, hx]; simp

private theorem sum_finRange_eq {W : Nat} (f g : Fin W → Nat) (h : ∀ r, f r = g r) :
    ((List.finRange W).map f).sum = ((List.finRange W).map g).sum := by
  congr 1; exact List.map_congr_left (fun r _ => h r)

private theorem sum_finRange_update {W : Nat} (f : Fin W → Nat) (r : Fin W) (v : Nat) :
    ((List.finRange W).map (Function.update f r v)).sum + f r =
      ((List.finRange W).map f).sum + v := by
  have hmem : r ∈ List.finRange W := List.mem_finRange r
  have hnd : (List.finRange W).Nodup := List.nodup_finRange W
  suffices ∀ (xs : List (Fin W)), xs.Nodup → r ∈ xs →
      (xs.map (Function.update f r v)).sum + f r = (xs.map f).sum + v from
    this (List.finRange W) hnd hmem
  intro xs hnd hmem
  induction xs with
  | nil => cases hmem
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    rcases List.mem_cons.mp hmem with hrx | hmem'
    · subst hrx
      have hrest : xs.map (Function.update f r v) = xs.map f :=
        List.map_congr_left (fun y hy => Function.update_of_ne (fun h => hnd.1 (by rw [← h]; exact hy)) v f)
      simp only [List.map_cons, List.sum_cons, Function.update_self, hrest]
      omega
    · have hne : x ≠ r := fun h => hnd.1 (h ▸ hmem')
      simp only [List.map_cons, List.sum_cons, Function.update_of_ne hne]
      have hsub := ih hnd.2 hmem'
      omega

private theorem counterValue_append_single (tr : Trace) (ae : Agent × Event) (c : Counter) :
    Counter.value (fun _ => 0) (tr ++ [ae]) c =
      match ae.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value (fun _ => 0) tr c) b.amount
                  else Counter.value (fun _ => 0) tr c
      | none => Counter.value (fun _ => 0) tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

private theorem trace_arrivals_append_single (tr : Trace) (ae : Agent × Event) (a : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [ae]) a c =
      Trace.arrivals tr a c + (if ae.1 = a ∧ ae.2.bump?.map Bump.counter = some c then 1 else 0) := by
  unfold Trace.arrivals
  rw [List.countP_append, List.countP_singleton]
  by_cases h : ae.1 = a ∧ ae.2.bump?.map Bump.counter = some c <;> simp [h]

private theorem rosterDiscipline_append {p : Params} {w : CellWrites}
    {tr : Trace} (hOk : RosterDiscipline (launch p w) tr) {ae : Agent × Event}
    (hNew : ∀ c, c.IsBarrier →
      (∀ b, ae.2.bump? = some b → b.counter = c →
        ∃ members m, (launch p w).roster c = some members ∧ members.Nodup ∧
          (launch p w).initialCount c = 0 ∧ ae.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr ae.1 c = 0 ∨
            ∃ m', (ae.1, .wait c .ge (Trace.arrivals tr ae.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, ae.2 = .wait c cmp n m → (launch p w).roster c = some members →
        ae.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr ae.1 c ∧
          n = Trace.arrivals tr ae.1 c * members.length) :
    RosterDiscipline (launch p w) (tr ++ [ae]) := by
  intro pre x post heq c hc
  rcases List.eq_nil_or_concat post with rfl | ⟨post', y, rfl⟩
  · have hpre : pre = tr := (List.append_inj_left' heq rfl).symm
    subst hpre
    have hx : x = ae := by
      have h' := List.append_inj_right' heq rfl
      simpa using h'.symm
    subst hx
    exact hNew c hc
  · have heq' : tr ++ [ae] = (pre ++ x :: post') ++ [y] := by simpa [List.append_assoc] using heq
    have htr : tr = pre ++ x :: post' := List.append_inj_left' heq' rfl
    exact hOk pre x post' htr c hc

private theorem rosterDiscipline_append_nonBarrier {p : Params} {w : CellWrites}
    {tr : Trace} (hOk : RosterDiscipline (launch p w) tr) {ae : Agent × Event}
    (hnb : ∀ b, ae.2.bump? = some b → ¬ b.counter.IsBarrier)
    (hnw : ∀ c cmp n m, ae.2 = .wait c cmp n m → ¬ c.IsBarrier) :
    RosterDiscipline (launch p w) (tr ++ [ae]) :=
  rosterDiscipline_append hOk fun c hc =>
    ⟨fun b hb hbc => False.elim (hnb b hb (hbc ▸ hc)),
     fun cmp n m _ hw _ => False.elim (hnw c cmp n m hw hc)⟩

private theorem div_mod_idx {W idx : Nat} (hlt : idx < W * W) :
    idx / W < W ∧ idx % W < W ∧ (idx / W) * W + idx % W = idx := by
  have hW : 0 < W := by
    by_contra h0; have hzero : W = 0 := by omega
    rw [hzero] at hlt; omega
  have h1 : idx / W < W := (Nat.div_lt_iff_lt_mul hW).mpr hlt
  have h2 : idx % W < W := Nat.mod_lt idx hW
  have h3 : (idx / W) * W + idx % W = idx := by
    have := Nat.div_add_mod idx W; rw [Nat.mul_comm] at this; exact this
  exact ⟨h1, h2, h3⟩

/-! ## Inductive invariant `StateInv` -/

def midArrivedBit (W st : Nat) : Nat := if W * W + 1 ≤ st / 2 then 1 else 0
def trailArrivedBit (W st : Nat) : Nat := if W * W + 1 ≤ st / 2 then 1 else 0

structure StateInv (p : Params) (init : DistState) (st : Stages p.W) (s : Config PC) : Prop where
  sendLe : ∀ s' d', st.send s' d' ≤ 3
  midLe : ∀ r, st.mid r ≤ 2 * (p.W * p.W + 3) + 1
  copyLe : ∀ r, st.copy r ≤ 3
  trailLe : ∀ r, st.trail r ≤ 2 * (p.W * p.W + 2) + 1
  pcSend : ∀ s' d', s.pc (sendAgentOf s' d') = sendCursor p s' d' (st.send s' d')
  pcMid : ∀ r, s.pc (midProxyOf r) = proxyCursor (midProxyOf r) (midEvents p.W r.val) (st.mid r)
  pcCopy : ∀ r, s.pc (copyAgentOf r) = copyCursor r (st.copy r)
  pcTrail : ∀ r, s.pc (trailProxyOf r) = proxyCursor (trailProxyOf r) (trailEvents p.W r.val) (st.trail r)
  pcOther : ∀ a, roleOf p.W a = none → s.pc a = none
  -- Exact per-proxy event streams (directly yield `Call.RunsPlanFirst` and `barrierArrivals ≤ 1`)
  midEventsHist : ∀ r, agentEvents (midProxyOf r) s.history = (midEvents p.W r.val).take (st.mid r / 2)
  trailEventsHist : ∀ r, agentEvents (trailProxyOf r) s.history = (trailEvents p.W r.val).take (st.trail r / 2)
  -- History shape & ownership
  histShape : ∀ (i : Nat) (x : Occurrence), s.history[i]? = some x →
    (∃ a, x = .segment a ∅ ∅ ∧ roleOf p.W a ≠ none) ∨
    (∃ r : Fin p.W, x = .segment (copyAgentOf r) (p.copyAllReads r) (p.copyAllWrites r "output") ∧
      3 ≤ st.copy r ∧
      ∃ iacq < i, s.history[iacq]? = some (.issued (copyAgentOf r) ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩)) ∨
    (∃ s' d' : Fin p.W, x = .issued (sendAgentOf s' d') ⟨sendAgentOf s' d', .initiate (sendTransfer p s' d'), .noValue⟩ ∧
      2 ≤ st.send s' d') ∨
    (∃ r : Fin p.W, ∃ idx < st.mid r / 2, ∃ e, (midEvents p.W r.val)[idx]? = some e ∧
      x = .issued (midProxyOf r) ⟨midProxyOf r, e, .noValue⟩) ∨
    (∃ r : Fin p.W, x = .issued (copyAgentOf r) ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩ ∧
      2 ≤ st.copy r) ∨
    (∃ r : Fin p.W, ∃ idx < st.trail r / 2, ∃ e, (trailEvents p.W r.val)[idx]? = some e ∧
      x = .issued (trailProxyOf r) ⟨trailProxyOf r, e, .noValue⟩) ∨
    (∃ s' d' : Fin p.W, ∃ start < i, x = .delivered (sendAgentOf s' d') (sendTransfer p s' d') start ∧
      2 ≤ st.send s' d' ∧
      s.history[start]? = some (.issued (sendAgentOf s' d') ⟨sendAgentOf s' d', .initiate (sendTransfer p s' d'), .noValue⟩))
  -- Uniqueness of deliveries and copies
  delivUnique : ∀ (i j : Nat) (s' d' : Fin p.W) (st₁ st₂ : Nat),
    s.history[i]? = some (.delivered (sendAgentOf s' d') (sendTransfer p s' d') st₁) →
    s.history[j]? = some (.delivered (sendAgentOf s' d') (sendTransfer p s' d') st₂) →
    i = j
  copyUnique : ∀ (i j : Nat) (r : Fin p.W),
    (p.copyAllWrites r "output").Nonempty →
    s.history[i]? = some (.segment (copyAgentOf r) (p.copyAllReads r) (p.copyAllWrites r "output")) →
    s.history[j]? = some (.segment (copyAgentOf r) (p.copyAllReads r) (p.copyAllWrites r "output")) →
    i = j
  -- Pending transfers & delivery counter accounting
  pendingValid : ∀ o ∈ s.pending, ∃ s' d' : Fin p.W,
    o.owner = sendAgentOf s' d' ∧ o.transfer = sendTransfer p s' d' ∧ o.values = none ∧
    o.start < s.history.length ∧
    s.history[o.start]? = some (.issued (sendAgentOf s' d') ⟨sendAgentOf s' d', .initiate (sendTransfer p s' d'), .noValue⟩) ∧
    2 ≤ st.send s' d' ∧ ¬ RouteDelivered p s.history s' d'
  pendingNodup : (s.pending.map (·.transfer)).Nodup
  pendingBalance : ∀ t : Transfer,
    s.toMachine.trace.countP (fun x => x.2 = .initiate t) =
      s.toMachine.trace.countP (fun x => x.2 = .complete t) +
        s.pending.countP (fun o => o.transfer = t)
  sentAccounted : ∀ s' d' : Fin p.W, 2 ≤ st.send s' d' →
    (∃ o ∈ s.pending, o.owner = sendAgentOf s' d' ∧ o.transfer = sendTransfer p s' d') ∨
      RouteDelivered p s.history s' d'
  delivCount : ∀ s' d' : Fin p.W,
    Counter.value (fun _ => 0) s.toMachine.trace (.delivered (sendAgentOf s' d')) =
      if RouteDelivered p s.history s' d' then 1 else 0
  -- Barrier arrival counts, counter values, and M2 roster discipline (both counters)
  midArrivals : ∀ r : Fin p.W,
    Trace.arrivals s.toMachine.trace (midProxyOf r) midCounter = midArrivedBit p.W (st.mid r)
  trailArrivals : ∀ r : Fin p.W,
    Trace.arrivals s.toMachine.trace (trailProxyOf r) trailCounter = trailArrivedBit p.W (st.trail r)
  midCount : Counter.value (fun _ => 0) s.toMachine.trace midCounter =
    ((List.finRange p.W).map (fun r => midArrivedBit p.W (st.mid r))).sum
  trailCount : Counter.value (fun _ => 0) s.toMachine.trace trailCounter =
    ((List.finRange p.W).map (fun r => trailArrivedBit p.W (st.trail r))).sum
  rosterOk : ∀ (w : CellWrites), RosterDiscipline (launch p w) s.toMachine.trace
  -- Existence witnesses (unconditional)
  midWaitExists : ∀ (r k d : Fin p.W), k.val * p.W + d.val < st.mid r / 2 →
    ∃ iw : Nat, s.history[iw]? = some (Occurrence.issued (midProxyOf r) ⟨midProxyOf r, .wait (.delivered (sendAgentOf k d)) .ge 1 (.shmem .acquire), .noValue⟩)
  midRvWaitExists : ∀ (r : Fin p.W), p.W * p.W + 2 ≤ st.mid r / 2 →
    ∃ irv : Nat, s.history[irv]? = some (Occurrence.issued (midProxyOf r) ⟨midProxyOf r, .wait midCounter .ge p.W (.shmem .acquire), .noValue⟩)
  midRelExists : ∀ (r : Fin p.W), p.W * p.W + 3 ≤ st.mid r / 2 →
    ∃ irel : Nat, s.history[irel]? = some (Occurrence.issued (midProxyOf r) ⟨midProxyOf r, (HostBarrier.midBook r.val).release, .noValue⟩)
  copyAcqExists : ∀ (r : Fin p.W), 2 ≤ st.copy r →
    ∃ iacq : Nat, s.history[iacq]? = some (Occurrence.issued (copyAgentOf r) ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩)
  -- Causal predecessor witnesses (all indices)
  midWaitCausal : ∀ (r k d : Fin p.W) (iw : Nat),
    s.history[iw]? = some (.issued (midProxyOf r) ⟨midProxyOf r, .wait (.delivered (sendAgentOf k d)) .ge 1 (.shmem .acquire), .noValue⟩) →
    ∃ idel start, idel < iw ∧ s.history[idel]? = some (.delivered (sendAgentOf k d) (sendTransfer p k d) start)
  midRvWaitCausal : ∀ (r : Fin p.W) (irv : Nat),
    s.history[irv]? = some (.issued (midProxyOf r) ⟨midProxyOf r, .wait midCounter .ge p.W (.shmem .acquire), .noValue⟩) →
    ∀ k d : Fin p.W, ∃ iw < irv,
      s.history[iw]? = some (.issued (midProxyOf r) ⟨midProxyOf r, .wait (.delivered (sendAgentOf k d)) .ge 1 (.shmem .acquire), .noValue⟩)
  midRelCausal : ∀ (r : Fin p.W) (irel : Nat),
    s.history[irel]? = some (.issued (midProxyOf r) ⟨midProxyOf r, (HostBarrier.midBook r.val).release, .noValue⟩) →
    ∃ irv < irel,
      s.history[irv]? = some (.issued (midProxyOf r) ⟨midProxyOf r, .wait midCounter .ge p.W (.shmem .acquire), .noValue⟩)
  -- `FreshMidMarkers`-guarded B3(b) causal witness and exact memory state
  copyAcqCausal : FreshMidMarkers p.W init → ∀ (r : Fin p.W) (iacq : Nat),
    s.history[iacq]? = some (.issued (copyAgentOf r) ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩) →
    p.W * p.W + 3 ≤ st.mid r / 2 ∧
    ∃ irel < iacq,
      s.history[irel]? = some (.issued (midProxyOf r) ⟨midProxyOf r, (HostBarrier.midBook r.val).release, .noValue⟩)
  memMarker : FreshMidMarkers p.W init → ∀ (r : Fin p.W),
    s.mem.cell (HostBarrier.midMarker r.val) =
      if p.W * p.W + 3 ≤ st.mid r / 2 then .of .nat 1 else init.cell (HostBarrier.midMarker r.val)
  memRecv : FreshMidMarkers p.W init → ∀ s' d' : Fin p.W, ∀ k < p.count s' d' * p.H,
    s.mem.cell (p.recvCell s' d' k) =
      if RouteDelivered p s.history s' d' then init.cell (p.sendCell s' d' k)
      else init.cell (p.recvCell s' d' k)
  memOut : FreshMidMarkers p.W init → ∀ d' s' : Fin p.W, ∀ i < p.count s' d', ∀ j < p.H,
    s.mem.cell (outAddr d' ((p.recvOffset d' s' + i) * p.H + j)) =
      if 3 ≤ st.copy d' then init.cell (p.sendCell s' d' (i * p.H + j))
      else init.cell (outAddr d' ((p.recvOffset d' s' + i) * p.H + j))
  memFrame : FreshMidMarkers p.W init → ∀ q : Addr,
    (∀ s' d' : Fin p.W, ∀ k < p.count s' d' * p.H, q ≠ p.recvCell s' d' k) →
    (∀ d' s' : Fin p.W, ∀ i < p.count s' d', ∀ j < p.H,
      q ≠ outAddr d' ((p.recvOffset d' s' + i) * p.H + j)) →
    (∀ r : Fin p.W, q ≠ HostBarrier.midMarker r.val) →
    s.mem.cell q = init.cell q

/-! ## Initial state and small invariant lemmas -/

private def initStages (W : Nat) : Stages W where
  send _ _ := 0
  mid _ := 0
  copy _ := 0
  trail _ := 0

private theorem inv_initial (p : Params) (w : CellWrites) (init : DistState) :
    StateInv p init (initStages p.W) ((launch p w).initial init) where
  sendLe _ _ := by simp [initStages]
  midLe _ := by simp [initStages]
  copyLe _ := by simp [initStages]
  trailLe _ := by simp [initStages]
  pcSend s d := by simp [Launch.initial, launch_start_send, initStages, sendCursor]
  pcMid r := by simp [Launch.initial, launch_start_mid, initStages, proxyCursor, midEvents_length]
  pcCopy r := by simp [Launch.initial, launch_start_copy, initStages, copyCursor]
  pcTrail r := by simp [Launch.initial, launch_start_trail, initStages, proxyCursor, trailEvents_length]
  pcOther a h := by simp [Launch.initial, launch_start_none_of_role p w h]
  midEventsHist _ := by simp [Launch.initial, agentEvents, initStages]
  trailEventsHist _ := by simp [Launch.initial, agentEvents, initStages]
  histShape i x hi := by simp [Launch.initial] at hi
  delivUnique i j _ _ _ _ hi := by simp [Launch.initial] at hi
  copyUnique i j _ _ hi := by simp [Launch.initial] at hi
  pendingValid o ho := by simp [Launch.initial] at ho
  pendingNodup := by simp [Launch.initial]
  pendingBalance t := by simp [Launch.initial, Machine.trace]
  sentAccounted _ _ h := by simp [initStages] at h
  delivCount s' d' := by
    have hnd : ¬ RouteDelivered p [] s' d' := by rintro ⟨i, st, hi⟩; simp at hi
    simp [Launch.initial, Machine.trace, Counter.value, hnd]
  midArrivals _ := by simp [Launch.initial, Machine.trace, Trace.arrivals, initStages, midArrivedBit]
  trailArrivals _ := by simp [Launch.initial, Machine.trace, Trace.arrivals, initStages, trailArrivedBit]
  midCount := by
    simp [Launch.initial, Machine.trace, Counter.value, initStages, midArrivedBit]
  trailCount := by
    simp [Launch.initial, Machine.trace, Counter.value, initStages, trailArrivedBit]
  rosterOk _ := by
    intro pre x post heq
    cases pre <;> simp [Launch.initial, Machine.trace] at heq
  midWaitExists _ _ _ h := by simp [initStages] at h
  midRvWaitExists _ h := by simp [initStages] at h
  midRelExists _ h := by simp [initStages] at h
  copyAcqExists _ h := by simp [initStages] at h
  midWaitCausal _ _ _ _ h := by simp [Launch.initial] at h
  midRvWaitCausal _ _ h := by simp [Launch.initial] at h
  midRelCausal _ _ h := by simp [Launch.initial] at h
  copyAcqCausal _ _ _ h := by simp [Launch.initial] at h
  memMarker _ _ := by simp [Launch.initial, initStages]
  memRecv _ s' d' k _ := by
    have hnd : ¬ RouteDelivered p [] s' d' := by rintro ⟨i, st, hi⟩; simp at hi
    simp [Launch.initial, hnd]
  memOut _ _ _ _ _ _ _ := by simp [Launch.initial, initStages]
  memFrame _ _ _ _ _ := rfl

private theorem inv_no_pending_when_all_delivered {p : Params} {init : DistState}
    {st : Stages p.W} {s : Config PC} (inv : StateInv p init st s)
    (hall : ∀ s' d' : Fin p.W, RouteDelivered p s.history s' d') : s.pending = [] := by
  cases hp : s.pending with
  | nil => rfl
  | cons o os =>
    obtain ⟨s', d', _, _, _, _, _, _, hnd⟩ := inv.pendingValid o (by rw [hp]; exact List.mem_cons_self)
    exact False.elim (hnd (hall s' d'))

private theorem inv_not_inFlight_of_pending_nil {p : Params} {init : DistState}
    {st : Stages p.W} {s : Config PC} (inv : StateInv p init st s)
    (hnil : s.pending = []) (q : Addr) : ¬ InFlight s.toMachine.trace q := by
  rintro ⟨t, hpos, _⟩
  have hbal := inv.pendingBalance t
  rw [hnil] at hbal
  simp only [List.countP_nil, Nat.add_zero] at hbal
  unfold Transfer.pending at hpos
  omega

private theorem inv_all_delivered_of_mid_ge_WW {p : Params} {init : DistState}
    {st : Stages p.W} {s : Config PC} (inv : StateInv p init st s)
    {r : Fin p.W} (hr : p.W * p.W ≤ st.mid r / 2) :
    ∀ k d : Fin p.W, RouteDelivered p s.history k d := by
  intro k d
  have hlt : k.val * p.W + d.val < p.W * p.W := by
    have hk : k.val + 1 ≤ p.W := k.isLt
    have hmul : (k.val + 1) * p.W ≤ p.W * p.W := Nat.mul_le_mul_right p.W hk
    rw [Nat.succ_mul] at hmul
    have := d.isLt; omega
  obtain ⟨iw, hiw⟩ := inv.midWaitExists r k d (lt_of_lt_of_le hlt hr)
  obtain ⟨idel, start, _, hdel⟩ := inv.midWaitCausal r k d iw hiw
  exact ⟨idel, start, hdel⟩

private theorem inv_not_inFlight_nonRecv {p : Params} {init : DistState}
    {st : Stages p.W} {s : Config PC} (inv : StateInv p init st s)
    {q : Addr} (hreg : q.region ≠ "recv_buf") : ¬ InFlight s.toMachine.trace q := by
  rintro ⟨t, hpos, hmem⟩
  have hbal := inv.pendingBalance t
  have hcntPos : 0 < s.pending.countP (fun o => decide (o.transfer = t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨o, hoMem, hoEq⟩ := List.countP_pos_iff.mp hcntPos
  have htEq : o.transfer = t := of_decide_eq_true hoEq
  obtain ⟨s', d', _, htr, _, _, _, _, _⟩ := inv.pendingValid o hoMem
  rw [← htEq, htr] at hmem
  simp only [sendTransfer, List.mem_map, List.mem_range] at hmem
  obtain ⟨_, _, rfl⟩ := hmem
  exact hreg rfl

private theorem inv_mem_send {p : Params} {init : DistState}
    {st : Stages p.W} {s : Config PC} (inv : StateInv p init st s)
    (hFresh : FreshMidMarkers p.W init) (r d : Fin p.W) (k : Nat) :
    s.mem.cell (p.sendCell r d k) = init.cell (p.sendCell r d k) := by
  apply inv.memFrame hFresh
  · intro s' d' k' _ heq
    have := congrArg Addr.region heq; simp [Params.sendCell, Params.recvCell, sendAddr, recvAddr] at this
  · intro d' s' i' _ j' _ heq
    have := congrArg Addr.region heq; simp [Params.sendCell, sendAddr, outAddr] at this
  · intro r' heq
    have := congrArg Addr.region heq; simp [Params.sendCell, sendAddr, HostBarrier.midMarker] at this

/-! ## Strict termination potential `workMeasure` -/

private def sumSendRem (W : Nat) (st : Stages W) : Nat :=
  ((List.finRange W).map (fun s => ((List.finRange W).map (fun d => 3 - st.send s d)).sum)).sum

private def workMeasure (p : Params) (st : Stages p.W) (s : Config PC) : Nat :=
  2 * (sumSendRem p.W st +
       ((List.finRange p.W).map (fun r => 2 * (p.W * p.W + 3) + 1 - st.mid r)).sum +
       ((List.finRange p.W).map (fun r => 3 - st.copy r)).sum +
       ((List.finRange p.W).map (fun r => 2 * (p.W * p.W + 2) + 1 - st.trail r)).sum) +
  s.pending.length

private theorem workMeasure_send_succ {p : Params} {st : Stages p.W} {s u : Config PC}
    {s₀ d₀ : Fin p.W} (hlt : st.send s₀ d₀ < 3) (hp : u.pending.length ≤ s.pending.length + 1) :
    workMeasure p { st with send := Function.update st.send s₀ (Function.update (st.send s₀) d₀ (st.send s₀ d₀ + 1)) } u <
      workMeasure p st s := by
  unfold workMeasure sumSendRem
  dsimp only
  have hinner : ∀ x : Fin p.W,
      ((List.finRange p.W).map (fun d => 3 - Function.update st.send s₀ (Function.update (st.send s₀) d₀ (st.send s₀ d₀ + 1)) x d)).sum =
      Function.update (fun x => ((List.finRange p.W).map (fun d => 3 - st.send x d)).sum) s₀
        (((List.finRange p.W).map (fun d => 3 - Function.update (st.send s₀) d₀ (st.send s₀ d₀ + 1) d)).sum) x := by
    intro x
    by_cases hx : x = s₀
    · subst hx; simp
    · simp [hx]
  rw [sum_finRange_eq _ _ hinner]
  have houter := sum_finRange_update
    (fun x => ((List.finRange p.W).map (fun d => 3 - st.send x d)).sum) s₀
    (((List.finRange p.W).map (fun d => 3 - Function.update (st.send s₀) d₀ (st.send s₀ d₀ + 1) d)).sum)
  have hfn : (fun d => 3 - Function.update (st.send s₀) d₀ (st.send s₀ d₀ + 1) d) =
      Function.update (fun d => 3 - st.send s₀ d) d₀ (3 - (st.send s₀ d₀ + 1)) := by
    funext d; by_cases h : d = d₀
    · subst h; simp
    · simp [h]
  rw [hfn] at houter ⊢
  have hd := sum_finRange_update (fun d => 3 - st.send s₀ d) d₀ (3 - (st.send s₀ d₀ + 1))
  have hstep : 3 - (st.send s₀ d₀ + 1) + 1 = 3 - st.send s₀ d₀ := by omega
  omega

private theorem workMeasure_mid_succ {p : Params} {st : Stages p.W} {s u : Config PC}
    {r : Fin p.W} (hlt : st.mid r < 2 * (p.W * p.W + 3) + 1) (hp : u.pending.length ≤ s.pending.length) :
    workMeasure p { st with mid := Function.update st.mid r (st.mid r + 1) } u < workMeasure p st s := by
  unfold workMeasure sumSendRem; dsimp only
  have hfn : (fun r' => 2 * (p.W * p.W + 3) + 1 - Function.update st.mid r (st.mid r + 1) r') =
      Function.update (fun r' => 2 * (p.W * p.W + 3) + 1 - st.mid r') r (2 * (p.W * p.W + 3) + 1 - (st.mid r + 1)) := by
    funext r'; by_cases h : r' = r
    · subst h; simp
    · simp [h]
  rw [hfn]
  have hupd := sum_finRange_update (fun r' => 2 * (p.W * p.W + 3) + 1 - st.mid r') r (2 * (p.W * p.W + 3) + 1 - (st.mid r + 1))
  have hstep : 2 * (p.W * p.W + 3) + 1 - (st.mid r + 1) + 1 = 2 * (p.W * p.W + 3) + 1 - st.mid r := by omega
  omega

private theorem workMeasure_copy_succ {p : Params} {st : Stages p.W} {s u : Config PC}
    {r : Fin p.W} (hlt : st.copy r < 3) (hp : u.pending.length ≤ s.pending.length) :
    workMeasure p { st with copy := Function.update st.copy r (st.copy r + 1) } u < workMeasure p st s := by
  unfold workMeasure sumSendRem; dsimp only
  have hfn : (fun r' => 3 - Function.update st.copy r (st.copy r + 1) r') =
      Function.update (fun r' => 3 - st.copy r') r (3 - (st.copy r + 1)) := by
    funext r'; by_cases h : r' = r
    · subst h; simp
    · simp [h]
  rw [hfn]
  have hupd := sum_finRange_update (fun r' => 3 - st.copy r') r (3 - (st.copy r + 1))
  have hstep : 3 - (st.copy r + 1) + 1 = 3 - st.copy r := by omega
  omega

private theorem workMeasure_trail_succ {p : Params} {st : Stages p.W} {s u : Config PC}
    {r : Fin p.W} (hlt : st.trail r < 2 * (p.W * p.W + 2) + 1) (hp : u.pending.length ≤ s.pending.length) :
    workMeasure p { st with trail := Function.update st.trail r (st.trail r + 1) } u < workMeasure p st s := by
  unfold workMeasure sumSendRem; dsimp only
  have hfn : (fun r' => 2 * (p.W * p.W + 2) + 1 - Function.update st.trail r (st.trail r + 1) r') =
      Function.update (fun r' => 2 * (p.W * p.W + 2) + 1 - st.trail r') r (2 * (p.W * p.W + 2) + 1 - (st.trail r + 1)) := by
    funext r'; by_cases h : r' = r
    · subst h; simp
    · simp [h]
  rw [hfn]
  have hupd := sum_finRange_update (fun r' => 2 * (p.W * p.W + 2) + 1 - st.trail r') r (2 * (p.W * p.W + 2) + 1 - (st.trail r + 1))
  have hstep : 2 * (p.W * p.W + 2) + 1 - (st.trail r + 1) + 1 = 2 * (p.W * p.W + 2) + 1 - st.trail r := by omega
  omega

/-! ## Step preservation of `StateInv` -/

set_option maxHeartbeats 3000000 in
private theorem inv_step {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState}
    {st : Stages p.W} {s u : Config PC} {c : Choice}
    (inv : StateInv p init st s) (hst : step (launch p w) s c u) :
    ∃ st', StateInv p init st' u ∧ workMeasure p st' u < workMeasure p st s := by
  cases hst with
  | @segment a pc seg mem atPC code owner access success =>
    rcases roleOf_cases (W := p.W) a with ⟨s₀, d₀, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | hnone
    · -- 1a. `sendAgentOf s₀ d₀` segment (`idleSeg`)
      rw [inv.pcSend s₀ d₀] at atPC
      rw [launch_program_send] at code
      have hseg : seg = idleSeg (sendAgentOf s₀ d₀) := code
      subst hseg
      simp only [idleSeg, Option.some.injEq] at success
      subst success
      dsimp only [idleSeg]
      have hstCases : (st.send s₀ d₀ = 0 ∧ pc = .send) ∨ (st.send s₀ d₀ = 2 ∧ pc = .done) := by
        unfold sendCursor at atPC
        split_ifs at atPC with h0 h1 h2
        all_goals try cases atPC
        · exact Or.inl ⟨h0, rfl⟩
        · exact Or.inr ⟨h2, rfl⟩
      have hlt : st.send s₀ d₀ < 3 := by rcases hstCases with ⟨h, _⟩ | ⟨h, _⟩ <;> omega
      let st' : Stages p.W :=
        { st with send := Function.update st.send s₀ (Function.update (st.send s₀) d₀ (st.send s₀ d₀ + 1)) }
      refine ⟨st', ?_, workMeasure_send_succ hlt (Nat.le_succ _)⟩
      have htr : ({ s with
          history := s.history ++ [.segment (sendAgentOf s₀ d₀) ∅ ∅],
          pc := Function.update s.pc (sendAgentOf s₀ d₀) (((launch p w).program (sendAgentOf s₀ d₀)).next pc s.mem).cursor } : Config PC).toMachine.trace =
          s.toMachine.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.segment (sendAgentOf s₀ d₀) ∅ ∅]) s' d' ↔
          RouteDelivered p s.history s' d' :=
        fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
      refine
        { sendLe := fun s' d' => by
            dsimp [st']; by_cases hs : s' = s₀
            · subst hs; by_cases hd : d' = d₀
              · subst hd; simp; omega
              · simp [hd]; exact inv.sendLe s' d'
            · simp [hs]; exact inv.sendLe s' d'
          midLe := inv.midLe
          copyLe := inv.copyLe
          trailLe := inv.trailLe
          pcSend := fun s' d' => by
            dsimp only [st']
            by_cases hs : s' = s₀
            · subst hs; by_cases hd : d' = d₀
              · subst hd
                rw [Function.update_self, Function.update_self, Function.update_self, launch_program_send]
                rcases hstCases with ⟨h0, rfl⟩ | ⟨h2, rfl⟩
                · simp [h0, sendProgram, Next.cursor, sendCursor]
                · simp [h2, sendProgram, Next.cursor, sendCursor]
              · have hne : sendAgentOf s' d' ≠ sendAgentOf s' d₀ := fun h => hd (sendAgentOf_inj h).2
                simp only [Function.update_of_ne hne, Function.update_self, Function.update_of_ne hd]
                exact inv.pcSend s' d'
            · have hne : sendAgentOf s' d' ≠ sendAgentOf s₀ d₀ := fun h => hs (sendAgentOf_inj h).1
              simp only [Function.update_of_ne hne, Function.update_of_ne hs]
              exact inv.pcSend s' d'
          pcMid := fun r => by
            simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_midProxy _ _ _).symm]; exact inv.pcMid r
          pcCopy := fun r => by
            simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_copyAgent _ _ _).symm]; exact inv.pcCopy r
          pcTrail := fun r => by
            simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_trailProxy _ _ _).symm]; exact inv.pcTrail r
          pcOther := fun a hna => by
            have hne : a ≠ sendAgentOf s₀ d₀ := fun h => by rw [h, roleOf_send] at hna; cases hna
            simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
          midEventsHist := fun r => by
            rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil]; exact inv.midEventsHist r
          trailEventsHist := fun r => by
            rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil]; exact inv.trailEventsHist r
          histShape := fun i x hx => by
            rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨_, rfl⟩
            · rcases inv.histShape i x hi with h1 | ⟨r, h1, h2, j, hjlt, hj⟩ | ⟨s', d', h1, h2⟩ |
                  h4 | h5 | h6 | ⟨s', d', start, hlt', h1, h2, h3⟩
              · exact Or.inl h1
              · exact Or.inr (Or.inl ⟨r, h1, h2, j, hjlt, hist_getElem?_append_left hj⟩)
              · refine Or.inr (Or.inr (Or.inl ⟨s', d', h1, ?_⟩))
                dsimp [st']; by_cases hs : s' = s₀
                · subst hs; by_cases hd : d' = d₀
                  · subst hd; simp; omega
                  · simp [hd]; exact h2
                · simp [hs]; exact h2
              · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
              · exact inr2 (inr2 (Or.inl h5))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, ?_, hist_getElem?_append_left h3⟩)))))
                dsimp [st']; by_cases hs : s' = s₀
                · subst hs; by_cases hd : d' = d₀
                  · subst hd; simp; omega
                  · simp [hd]; exact h2
                · simp [hs]; exact h2
            · exact Or.inl ⟨sendAgentOf s₀ d₀, rfl, by rw [roleOf_send]; simp⟩
          delivUnique := fun i j s' d' st₁ st₂ hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
              · cases hbad
            · cases hbad
          copyUnique := fun i j r hne hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copyUnique i j r hne hi' hj'
              · simp [Occurrence.segment.injEq] at hbad; exact False.elim (HostBarrier.sendAgent_ne_copyAgent _ _ _ hbad.1.symm)
            · simp [Occurrence.segment.injEq] at hbad; exact False.elim (HostBarrier.sendAgent_ne_copyAgent _ _ _ hbad.1.symm)
          pendingValid := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
            refine ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, ?_, by rw [hrd]; exact h7⟩
            dsimp [st']; by_cases hs : s' = s₀
            · subst hs; by_cases hd : d' = d₀
              · subst hd; simp; omega
              · simp [hd]; exact h6
            · simp [hs]; exact h6
          pendingNodup := inv.pendingNodup
          pendingBalance := fun t => by rw [htr]; exact inv.pendingBalance t
          sentAccounted := fun s' d' hge => by
            have hge' : 2 ≤ st.send s' d' := by
              dsimp [st'] at hge; by_cases hs : s' = s₀
              · subst hs; by_cases hd : d' = d₀
                · subst hd; simp at hge; rcases hstCases with ⟨h0, _⟩ | ⟨h2, _⟩ <;> omega
                · simp [hd] at hge; exact hge
              · simp [hs] at hge; exact hge
            rcases inv.sentAccounted s' d' hge' with h | h
            · exact Or.inl h
            · exact Or.inr (routeDelivered_append h)
          delivCount := fun s' d' => by rw [htr, hrd]; exact inv.delivCount s' d'
          midArrivals := fun r => by rw [htr]; exact inv.midArrivals r
          trailArrivals := fun r => by rw [htr]; exact inv.trailArrivals r
          midCount := by rw [htr]; exact inv.midCount
          trailCount := by rw [htr]; exact inv.trailCount
          rosterOk := fun w' => by rw [htr]; exact inv.rosterOk w'
          midWaitExists := fun r k d h =>
            let ⟨iw, hiw⟩ := inv.midWaitExists r k d h; ⟨iw, hist_getElem?_append_left hiw⟩
          midRvWaitExists := fun r h =>
            let ⟨irv, hirv⟩ := inv.midRvWaitExists r h; ⟨irv, hist_getElem?_append_left hirv⟩
          midRelExists := fun r h =>
            let ⟨irel, hirel⟩ := inv.midRelExists r h; ⟨irel, hist_getElem?_append_left hirel⟩
          copyAcqExists := fun r h =>
            let ⟨iacq, hiacq⟩ := inv.copyAcqExists r h; ⟨iacq, hist_getElem?_append_left hiacq⟩
          midWaitCausal := fun r k d iw hiw => by
            rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
            · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r k d iw hiw'
              exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
            · cases hbad
          midRvWaitCausal := fun r irv hirv k d => by
            rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
            · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r irv hirv' k d
              exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
            · cases hbad
          midRelCausal := fun r irel hirel => by
            rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
            · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r irel hirel'
              exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
            · cases hbad
          copyAcqCausal := fun hF r iacq hiacq => by
            rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
            · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r iacq hiacq'
              exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
            · cases hbad
          memMarker := inv.memMarker
          memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
          memOut := inv.memOut
          memFrame := inv.memFrame }
    · -- 1b. `midProxyOf r` segment (`idleSeg`)
      rw [inv.pcMid r] at atPC
      rw [launch_program_mid] at code
      have hseg : seg = idleSeg (midProxyOf r) := code
      subst hseg
      simp only [idleSeg, Option.some.injEq] at success
      subst success
      dsimp only [idleSeg]
      have hcases := proxyCursor_ready_cases atPC
      have hlen := midEvents_length p.W r.val
      have hlt : st.mid r < 2 * (p.W * p.W + 3) + 1 := by rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ <;> omega
      have hdivEq : (st.mid r + 1) / 2 = st.mid r / 2 := by
        rcases hcases with ⟨_, hev, _⟩ | ⟨heq, _⟩ <;> omega
      let st' : Stages p.W := { st with mid := Function.update st.mid r (st.mid r + 1) }
      refine ⟨st', ?_, workMeasure_mid_succ hlt (Nat.le_refl _)⟩
      have htr : ({ s with
          history := s.history ++ [.segment (midProxyOf r) ∅ ∅],
          pc := Function.update s.pc (midProxyOf r) (((launch p w).program (midProxyOf r)).next pc s.mem).cursor } : Config PC).toMachine.trace =
          s.toMachine.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.segment (midProxyOf r) ∅ ∅]) s' d' ↔
          RouteDelivered p s.history s' d' :=
        fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
      have hdivAll : ∀ r' : Fin p.W, st'.mid r' / 2 = st.mid r' / 2 := fun r' => by
        dsimp [st']; by_cases h : r' = r
        · subst h; simp [hdivEq]
        · simp [h]
      refine
        { sendLe := inv.sendLe
          midLe := fun r' => by
            dsimp [st']; by_cases h : r' = r
            · subst h; simp; omega
            · simp [h]; exact inv.midLe r'
          copyLe := inv.copyLe
          trailLe := inv.trailLe
          pcSend := fun s' d' => by
            simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_midProxy _ _ _)]; exact inv.pcSend s' d'
          pcMid := fun r' => by
            dsimp only [st']; by_cases h : r' = r
            · subst h
              rw [Function.update_self, Function.update_self, launch_program_mid]
              rcases hcases with ⟨h1, _, rfl⟩ | ⟨h1, rfl⟩
              · have hlt' : st.mid r' / 2 < (midEvents p.W r'.val).length := by omega
                have he := List.getElem?_eq_getElem hlt'
                have hodd : (st.mid r' + 1) % 2 = 1 := by omega
                have hlt2 : st.mid r' + 1 < 2 * (midEvents p.W r'.val).length := by omega
                rw [proxyCursor, if_pos hlt2, if_neg (by omega), hdivEq, he]
                simp [proxyProgram, he, Next.cursor]
              · have hgt : ¬ st.mid r' + 1 < 2 * (midEvents p.W r'.val).length := by omega
                have hne : st.mid r' + 1 ≠ 2 * (midEvents p.W r'.val).length := by omega
                simp [proxyProgram, Next.cursor, proxyCursor, hgt, hne]
            · have hne : midProxyOf r' ≠ midProxyOf r := fun heq => h (midProxyOf_inj heq)
              simp only [Function.update_of_ne hne, Function.update_of_ne h]; exact inv.pcMid r'
          pcCopy := fun r' => by
            simp only [Function.update_of_ne (HostBarrier.midProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
          pcTrail := fun r' => by
            simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _).symm]; exact inv.pcTrail r'
          pcOther := fun a hna => by
            have hne : a ≠ midProxyOf r := fun h => by rw [h, roleOf_mid] at hna; cases hna
            simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
          midEventsHist := fun r' => by
            rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil, hdivAll r']
            exact inv.midEventsHist r'
          trailEventsHist := fun r' => by
            rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil]; exact inv.trailEventsHist r'
          histShape := fun i x hx => by
            rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨_, rfl⟩
            · rcases inv.histShape i x hi with h1 | ⟨r', h1, h2, j, hjlt, hj⟩ | h3 |
                  ⟨r', idx, hidx, e, he, hx'⟩ | h5 | h6 | ⟨s', d', start, hlt', h1, h2, h3⟩
              · exact Or.inl h1
              · exact Or.inr (Or.inl ⟨r', h1, h2, j, hjlt, hist_getElem?_append_left hj⟩)
              · exact Or.inr (Or.inr (Or.inl h3))
              · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r', idx, by rw [hdivAll r']; exact hidx, e, he, hx'⟩)))
              · exact inr2 (inr2 (Or.inl h5))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, h2, hist_getElem?_append_left h3⟩)))))
            · exact Or.inl ⟨midProxyOf r, rfl, by rw [roleOf_mid]; simp⟩
          delivUnique := fun i j s' d' st₁ st₂ hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
              · cases hbad
            · cases hbad
          copyUnique := fun i j r' hne hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copyUnique i j r' hne hi' hj'
              · simp [Occurrence.segment.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1.symm)
            · simp [Occurrence.segment.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1.symm)
          pendingValid := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
            exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
          pendingNodup := inv.pendingNodup
          pendingBalance := fun t => by rw [htr]; exact inv.pendingBalance t
          sentAccounted := fun s' d' hge => by
            rcases inv.sentAccounted s' d' hge with h | h
            · exact Or.inl h
            · exact Or.inr (routeDelivered_append h)
          delivCount := fun s' d' => by rw [htr, hrd]; exact inv.delivCount s' d'
          midArrivals := fun r' => by rw [htr, midArrivedBit, hdivAll r']; exact inv.midArrivals r'
          trailArrivals := fun r' => by rw [htr]; exact inv.trailArrivals r'
          midCount := by
            rw [htr, inv.midCount]; exact sum_finRange_eq _ _ (fun r' => by simp [midArrivedBit, hdivAll r'])
          trailCount := by rw [htr]; exact inv.trailCount
          rosterOk := fun w' => by rw [htr]; exact inv.rosterOk w'
          midWaitExists := fun r' k d h =>
            let ⟨iw, hiw⟩ := inv.midWaitExists r' k d (by rw [hdivAll r'] at h; exact h)
            ⟨iw, hist_getElem?_append_left hiw⟩
          midRvWaitExists := fun r' h =>
            let ⟨irv, hirv⟩ := inv.midRvWaitExists r' (by rw [hdivAll r'] at h; exact h)
            ⟨irv, hist_getElem?_append_left hirv⟩
          midRelExists := fun r' h =>
            let ⟨irel, hirel⟩ := inv.midRelExists r' (by rw [hdivAll r'] at h; exact h)
            ⟨irel, hist_getElem?_append_left hirel⟩
          copyAcqExists := fun r' h =>
            let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
          midWaitCausal := fun r' k d iw hiw => by
            rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
            · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
              exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
            · cases hbad
          midRvWaitCausal := fun r' irv hirv k d => by
            rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
            · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
              exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
            · cases hbad
          midRelCausal := fun r' irel hirel => by
            rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
            · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
              exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
            · cases hbad
          copyAcqCausal := fun hF r' iacq hiacq => by
            rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
            · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
              exact ⟨by rw [hdivAll r']; exact hmid, irel, hlt', hist_getElem?_append_left hirel⟩
            · cases hbad
          memMarker := fun hF r' => by rw [hdivAll r']; exact inv.memMarker hF r'
          memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
          memOut := inv.memOut
          memFrame := inv.memFrame }
    · -- 1c. `copyAgentOf r` segment (`idleSeg` at stage 0, or `copyAllSeg` at stage 2)
      rw [inv.pcCopy r] at atPC
      rw [launch_program_copy] at code
      have hstCases : (st.copy r = 0 ∧ pc = .copyAcquire) ∨ (st.copy r = 2 ∧ pc = .copyAll) := by
        unfold copyCursor at atPC
        split_ifs at atPC with h0 h1 h2
        all_goals try cases atPC
        · exact Or.inl ⟨h0, rfl⟩
        · exact Or.inr ⟨h2, rfl⟩
      let st' : Stages p.W := { st with copy := Function.update st.copy r (st.copy r + 1) }
      rcases hstCases with ⟨h0, rfl⟩ | ⟨h2, rfl⟩
      · -- Stage 0: `idleSeg (rankAgent r)`
        have hseg : seg = idleSeg (copyAgentOf r) := code
        subst hseg
        simp only [idleSeg, Option.some.injEq] at success
        subst success
        dsimp only [idleSeg]
        refine ⟨st', ?_, workMeasure_copy_succ (by omega) (Nat.le_refl _)⟩
        have htr : ({ s with
            history := s.history ++ [.segment (copyAgentOf r) ∅ ∅],
            pc := Function.update s.pc (copyAgentOf r) (((launch p w).program (copyAgentOf r)).next .copyAcquire s.mem).cursor } : Config PC).toMachine.trace =
            s.toMachine.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.segment (copyAgentOf r) ∅ ∅]) s' d' ↔
            RouteDelivered p s.history s' d' :=
          fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
        refine
          { sendLe := inv.sendLe
            midLe := inv.midLe
            copyLe := fun r' => by
              dsimp [st']; by_cases h : r' = r
              · subst h; simp; omega
              · simp [h]; exact inv.copyLe r'
            trailLe := inv.trailLe
            pcSend := fun s' d' => by
              simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_copyAgent _ _ _)]; exact inv.pcSend s' d'
            pcMid := fun r' => by
              simp only [Function.update_of_ne (HostBarrier.midProxy_ne_copyAgent _ _)]; exact inv.pcMid r'
            pcCopy := fun r' => by
              dsimp only [st']; by_cases h : r' = r
              · subst h
                rw [Function.update_self, Function.update_self, launch_program_copy]
                simp [h0, copyProgram, Next.cursor, copyCursor]
              · have hne : copyAgentOf r' ≠ copyAgentOf r := fun heq => h (rankAgent_inj heq)
                simp only [Function.update_of_ne hne, Function.update_of_ne h]; exact inv.pcCopy r'
            pcTrail := fun r' => by
              simp only [Function.update_of_ne (HostBarrier.trailProxy_ne_copyAgent _ _)]; exact inv.pcTrail r'
            pcOther := fun a hna => by
              have hne : a ≠ copyAgentOf r := fun h => by rw [h, roleOf_copy] at hna; cases hna
              simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
            midEventsHist := fun r' => by
              rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil]; exact inv.midEventsHist r'
            trailEventsHist := fun r' => by
              rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil]; exact inv.trailEventsHist r'
            histShape := fun i x hx => by
              rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨_, rfl⟩
              · rcases inv.histShape i x hi with h1 | ⟨r', h1, h2, j, hjlt, hj⟩ | h3 |
                    h4 | ⟨r', h1, h2⟩ | h6 | ⟨s', d', start, hlt', h1, h2, h3⟩
                · exact Or.inl h1
                · refine Or.inr (Or.inl ⟨r', h1, ?_, j, hjlt, hist_getElem?_append_left hj⟩)
                  dsimp [st']; by_cases h : r' = r
                  · subst h; simp; omega
                  · simp [h]; omega
                · exact Or.inr (Or.inr (Or.inl h3))
                · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
                · refine inr2 (inr2 (Or.inl ⟨r', h1, ?_⟩))
                  dsimp [st']; by_cases h : r' = r
                  · subst h; simp; omega
                  · simp [h]; omega
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, h2, hist_getElem?_append_left h3⟩)))))
              · exact Or.inl ⟨copyAgentOf r, rfl, by rw [roleOf_copy]; simp⟩
            delivUnique := fun i j s' d' st₁ st₂ hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                · cases hbad
              · cases hbad
            copyUnique := fun i j r' hne hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.copyUnique i j r' hne hi' hj'
                · simp [Occurrence.segment.injEq] at hbad; exact absurd hbad.2.2 hne.ne_empty
              · simp [Occurrence.segment.injEq] at hbad; exact absurd hbad.2.2 hne.ne_empty
            pendingValid := fun o ho => by
              obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
              exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
            pendingNodup := inv.pendingNodup
            pendingBalance := fun t => by rw [htr]; exact inv.pendingBalance t
            sentAccounted := fun s' d' hge => by
              rcases inv.sentAccounted s' d' hge with h | h
              · exact Or.inl h
              · exact Or.inr (routeDelivered_append h)
            delivCount := fun s' d' => by rw [htr, hrd]; exact inv.delivCount s' d'
            midArrivals := fun r' => by rw [htr]; exact inv.midArrivals r'
            trailArrivals := fun r' => by rw [htr]; exact inv.trailArrivals r'
            midCount := by rw [htr]; exact inv.midCount
            trailCount := by rw [htr]; exact inv.trailCount
            rosterOk := fun w' => by rw [htr]; exact inv.rosterOk w'
            midWaitExists := fun r' k d h =>
              let ⟨iw, hiw⟩ := inv.midWaitExists r' k d h; ⟨iw, hist_getElem?_append_left hiw⟩
            midRvWaitExists := fun r' h =>
              let ⟨irv, hirv⟩ := inv.midRvWaitExists r' h; ⟨irv, hist_getElem?_append_left hirv⟩
            midRelExists := fun r' h =>
              let ⟨irel, hirel⟩ := inv.midRelExists r' h; ⟨irel, hist_getElem?_append_left hirel⟩
            copyAcqExists := fun r' h => by
              have h' : 2 ≤ st.copy r' := by
                dsimp [st'] at h; by_cases heq : r' = r
                · subst heq; simp [h0] at h
                · simp [heq] at h; exact h
              obtain ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h'
              exact ⟨iacq, hist_getElem?_append_left hiacq⟩
            midWaitCausal := fun r' k d iw hiw => by
              rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
              · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
              · cases hbad
            midRvWaitCausal := fun r' irv hirv k d => by
              rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
              · cases hbad
            midRelCausal := fun r' irel hirel => by
              rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
              · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
              · cases hbad
            copyAcqCausal := fun hF r' iacq hiacq => by
              rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
              · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
              · cases hbad
            memMarker := inv.memMarker
            memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
            memOut := fun hF d' s' i hi j hj => by
              have hiff : (3 ≤ st'.copy d') ↔ (3 ≤ st.copy d') := by
                dsimp [st']; by_cases h : d' = r
                · subst h; simp [h0]
                · simp [h]
              simp only [hiff]; exact inv.memOut hF d' s' i hi j hj
            memFrame := inv.memFrame }
      · -- Stage 2: `p.copyAllSeg r "output"`
        have hseg : seg = p.copyAllSeg r "output" := code
        subst hseg
        simp only [Params.copyAllSeg, Option.some.injEq] at success
        subst success
        refine ⟨st', ?_, workMeasure_copy_succ (by omega) (Nat.le_refl _)⟩
        obtain ⟨iacq₀, hiacq₀⟩ := inv.copyAcqExists r (by omega)
        have hiacq₀lt : iacq₀ < s.history.length := (List.getElem?_eq_some_iff.mp hiacq₀).1
        have htr : ({ s with
              mem := p.copyAllState r "output" s.mem,
              history := s.history ++ [.segment (copyAgentOf r) ((p.copyAllSeg r "output").reads s.mem) ((p.copyAllSeg r "output").writes s.mem)],
              pc := Function.update s.pc (copyAgentOf r) (((launch p w).program (copyAgentOf r)).next .copyAll s.mem).cursor } : Config PC).toMachine.trace =
            s.toMachine.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.segment (copyAgentOf r) ((p.copyAllSeg r "output").reads s.mem) ((p.copyAllSeg r "output").writes s.mem)]) s' d' ↔
            RouteDelivered p s.history s' d' :=
          fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
        refine
          { sendLe := inv.sendLe
            midLe := inv.midLe
            copyLe := fun r' => by
              dsimp [st']; by_cases h : r' = r
              · subst h; simp; omega
              · simp [h]; exact inv.copyLe r'
            trailLe := inv.trailLe
            pcSend := fun s' d' => by
              simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_copyAgent _ _ _)]; exact inv.pcSend s' d'
            pcMid := fun r' => by
              simp only [Function.update_of_ne (HostBarrier.midProxy_ne_copyAgent _ _)]; exact inv.pcMid r'
            pcCopy := fun r' => by
              dsimp only [st']; by_cases h : r' = r
              · subst h
                rw [Function.update_self, Function.update_self, launch_program_copy]
                simp [h2, copyProgram, Next.cursor, copyCursor]
              · have hne : copyAgentOf r' ≠ copyAgentOf r := fun heq => h (rankAgent_inj heq)
                simp only [Function.update_of_ne hne, Function.update_of_ne h]; exact inv.pcCopy r'
            pcTrail := fun r' => by
              simp only [Function.update_of_ne (HostBarrier.trailProxy_ne_copyAgent _ _)]; exact inv.pcTrail r'
            pcOther := fun a hna => by
              have hne : a ≠ copyAgentOf r := fun h => by rw [h, roleOf_copy] at hna; cases hna
              simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
            midEventsHist := fun r' => by
              rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil]; exact inv.midEventsHist r'
            trailEventsHist := fun r' => by
              rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil]; exact inv.trailEventsHist r'
            histShape := fun i x hx => by
              rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨rfl, rfl⟩
              · rcases inv.histShape i x hi with h1 | ⟨r', h1, h2', j, hjlt, hj⟩ | h3 |
                    h4 | ⟨r', h1, h2'⟩ | h6 | ⟨s', d', start, hlt', h1, h2', h3⟩
                · exact Or.inl h1
                · refine Or.inr (Or.inl ⟨r', h1, ?_, j, hjlt, hist_getElem?_append_left hj⟩)
                  dsimp [st']; by_cases h : r' = r
                  · subst h; simp; omega
                  · simp [h]; omega
                · exact Or.inr (Or.inr (Or.inl h3))
                · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
                · refine inr2 (inr2 (Or.inl ⟨r', h1, ?_⟩))
                  dsimp [st']; by_cases h : r' = r
                  · subst h; simp; omega
                  · simp [h]; omega
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
                · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, h2', hist_getElem?_append_left h3⟩)))))
              · exact Or.inr (Or.inl ⟨r, rfl, by simp [st', h2], iacq₀, hiacq₀lt, hist_getElem?_append_left hiacq₀⟩)
            delivUnique := fun i j s' d' st₁ st₂ hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                · cases hbad
              · cases hbad
            copyUnique := fun i j r' hne hi hj => by
              rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, hnewI⟩
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, hnewJ⟩
                · exact inv.copyUnique i j r' hne hi' hj'
                · simp only [Occurrence.segment.injEq] at hnewJ
                  have hrEq : r' = r := rankAgent_inj hnewJ.1
                  subst hrEq
                  rcases inv.histShape i _ hi' with ⟨_, hbad, _⟩ | ⟨r'', hseg', hge3, _⟩ |
                      ⟨_, _, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨_, _, _, _, hbad, _, _⟩
                  all_goals try cases hbad
                  · simp [Occurrence.segment.injEq] at hbad; exact absurd hbad.2.2 hne.ne_empty
                  · simp only [Occurrence.segment.injEq] at hseg'
                    have : r' = r'' := rankAgent_inj hseg'.1; subst this; omega
              · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                · simp only [Occurrence.segment.injEq] at hnewI
                  have hrEq : r' = r := rankAgent_inj hnewI.1
                  subst hrEq
                  rcases inv.histShape j _ hj' with ⟨_, hbad, _⟩ | ⟨r'', hseg', hge3, _⟩ |
                      ⟨_, _, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨_, _, _, _, hbad, _, _⟩
                  all_goals try cases hbad
                  · simp [Occurrence.segment.injEq] at hbad; exact absurd hbad.2.2 hne.ne_empty
                  · simp only [Occurrence.segment.injEq] at hseg'
                    have : r' = r'' := rankAgent_inj hseg'.1; subst this; omega
                · rfl
            pendingValid := fun o ho => by
              obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
              exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
            pendingNodup := inv.pendingNodup
            pendingBalance := fun t => by rw [htr]; exact inv.pendingBalance t
            sentAccounted := fun s' d' hge => by
              rcases inv.sentAccounted s' d' hge with h | h
              · exact Or.inl h
              · exact Or.inr (routeDelivered_append h)
            delivCount := fun s' d' => by rw [htr, hrd]; exact inv.delivCount s' d'
            midArrivals := fun r' => by rw [htr]; exact inv.midArrivals r'
            trailArrivals := fun r' => by rw [htr]; exact inv.trailArrivals r'
            midCount := by rw [htr]; exact inv.midCount
            trailCount := by rw [htr]; exact inv.trailCount
            rosterOk := fun w' => by rw [htr]; exact inv.rosterOk w'
            midWaitExists := fun r' k d h =>
              let ⟨iw, hiw⟩ := inv.midWaitExists r' k d h; ⟨iw, hist_getElem?_append_left hiw⟩
            midRvWaitExists := fun r' h =>
              let ⟨irv, hirv⟩ := inv.midRvWaitExists r' h; ⟨irv, hist_getElem?_append_left hirv⟩
            midRelExists := fun r' h =>
              let ⟨irel, hirel⟩ := inv.midRelExists r' h; ⟨irel, hist_getElem?_append_left hirel⟩
            copyAcqExists := fun r' h => by
              have h' : 2 ≤ st.copy r' := by
                dsimp [st'] at h; by_cases heq : r' = r
                · subst heq; omega
                · simp [heq] at h; exact h
              obtain ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h'
              exact ⟨iacq, hist_getElem?_append_left hiacq⟩
            midWaitCausal := fun r' k d iw hiw => by
              rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
              · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
              · cases hbad
            midRvWaitCausal := fun r' irv hirv k d => by
              rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
              · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
              · cases hbad
            midRelCausal := fun r' irel hirel => by
              rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
              · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
              · cases hbad
            copyAcqCausal := fun hF r' iacq hiacq => by
              rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
              · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
              · cases hbad
            memMarker := fun hF r' => by
              rw [p.copyAllState_cell_frame width r plainRegion_output s.mem (by
                rintro ⟨_, _, _, _, _, heq⟩
                have := congrArg Addr.region heq; simp [HostBarrier.midMarker, regAddr] at this)]
              exact inv.memMarker hF r'
            memRecv := fun hF s' d' k hk => by
              rw [hrd, p.copyAllState_cell_frame width r plainRegion_output s.mem (by
                rintro ⟨_, _, _, _, _, heq⟩
                have := congrArg Addr.region heq; simp [Params.recvCell, recvAddr, regAddr] at this)]
              exact inv.memRecv hF s' d' k hk
            memOut := fun hF d' s' i hi j hj => by
              by_cases hdr : d' = r
              · subst hdr
                have hst3 : 3 ≤ st'.copy d' := by simp [st', h2]
                rw [if_pos hst3]
                have hhit := p.copyAllState_cell_hit width d' plainRegion_output s.mem s' i hi j hj
                change (p.copyAllState d' "output" s.mem).cell (outAddr d' ((p.recvOffset d' s' + i) * p.H + j)) =
                  s.mem.cell (recvAddr d' ((s'.val * p.M + i) * p.H + j)) at hhit
                rw [hhit]
                have hk : i * p.H + j < p.count s' d' * p.H :=
                  lt_of_lt_of_le (show i * p.H + j < (i + 1) * p.H by rw [Nat.succ_mul]; omega)
                    (Nat.mul_le_mul_right p.H hi)
                have hcellEq : recvAddr d' ((s'.val * p.M + i) * p.H + j) = p.recvCell s' d' (i * p.H + j) := by
                  simp only [Params.recvCell, recvAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
                rw [hcellEq, inv.memRecv hF s' d' (i * p.H + j) hk]
                have hmidGe := (inv.copyAcqCausal hF d' iacq₀ hiacq₀).1
                have hdeliv := inv_all_delivered_of_mid_ge_WW inv (r := d') (by omega) s' d'
                rw [if_pos hdeliv]
              · have hstEq : st'.copy d' = st.copy d' := by simp [st', hdr]
                rw [hstEq, p.copyAllState_cell_frame width r plainRegion_output s.mem (by
                  rintro ⟨_, _, _, _, _, heq⟩
                  have hsp := Space.global.inj (congrArg Addr.space heq)
                  exact hdr (Fin.ext hsp))]
                exact inv.memOut hF d' s' i hi j hj
            memFrame := fun hF q hq1 hq2 hq3 => by
              rw [p.copyAllState_cell_frame width r plainRegion_output s.mem (by
                rintro ⟨s', i, hi, j, hj, heq⟩
                exact hq2 r s' i hi j hj heq)]
              exact inv.memFrame hF q hq1 hq2 hq3 }
    · -- 1d. `trailProxyOf r` segment (`idleSeg`)
      rw [inv.pcTrail r] at atPC
      rw [launch_program_trail] at code
      have hseg : seg = idleSeg (trailProxyOf r) := code
      subst hseg
      simp only [idleSeg, Option.some.injEq] at success
      subst success
      dsimp only [idleSeg]
      have hcases := proxyCursor_ready_cases atPC
      have hlen := trailEvents_length p.W r.val
      have hlt : st.trail r < 2 * (p.W * p.W + 2) + 1 := by rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ <;> omega
      have hdivEq : (st.trail r + 1) / 2 = st.trail r / 2 := by
        rcases hcases with ⟨_, hev, _⟩ | ⟨heq, _⟩ <;> omega
      let st' : Stages p.W := { st with trail := Function.update st.trail r (st.trail r + 1) }
      refine ⟨st', ?_, workMeasure_trail_succ hlt (Nat.le_refl _)⟩
      have htr : ({ s with
          history := s.history ++ [.segment (trailProxyOf r) ∅ ∅],
          pc := Function.update s.pc (trailProxyOf r) (((launch p w).program (trailProxyOf r)).next pc s.mem).cursor } : Config PC).toMachine.trace =
          s.toMachine.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.segment (trailProxyOf r) ∅ ∅]) s' d' ↔
          RouteDelivered p s.history s' d' :=
        fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
      have hdivAll : ∀ r' : Fin p.W, st'.trail r' / 2 = st.trail r' / 2 := fun r' => by
        dsimp [st']; by_cases h : r' = r
        · subst h; simp [hdivEq]
        · simp [h]
      refine
        { sendLe := inv.sendLe
          midLe := inv.midLe
          copyLe := inv.copyLe
          trailLe := fun r' => by
            dsimp [st']; by_cases h : r' = r
            · subst h; simp; omega
            · simp [h]; exact inv.trailLe r'
          pcSend := fun s' d' => by
            simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_trailProxy _ _ _)]; exact inv.pcSend s' d'
          pcMid := fun r' => by
            simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _)]; exact inv.pcMid r'
          pcCopy := fun r' => by
            simp only [Function.update_of_ne (HostBarrier.trailProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
          pcTrail := fun r' => by
            dsimp only [st']; by_cases h : r' = r
            · subst h
              rw [Function.update_self, Function.update_self, launch_program_trail]
              rcases hcases with ⟨h1, _, rfl⟩ | ⟨h1, rfl⟩
              · have hlt' : st.trail r' / 2 < (trailEvents p.W r'.val).length := by omega
                have he := List.getElem?_eq_getElem hlt'
                have hodd : (st.trail r' + 1) % 2 = 1 := by omega
                have hlt2 : st.trail r' + 1 < 2 * (trailEvents p.W r'.val).length := by omega
                rw [proxyCursor, if_pos hlt2, if_neg (by omega), hdivEq, he]
                simp [proxyProgram, he, Next.cursor]
              · have hgt : ¬ st.trail r' + 1 < 2 * (trailEvents p.W r'.val).length := by omega
                have hne : st.trail r' + 1 ≠ 2 * (trailEvents p.W r'.val).length := by omega
                simp [proxyProgram, Next.cursor, proxyCursor, hgt, hne]
            · have hne : trailProxyOf r' ≠ trailProxyOf r := fun heq => h (trailProxyOf_inj heq)
              simp only [Function.update_of_ne hne, Function.update_of_ne h]; exact inv.pcTrail r'
          pcOther := fun a hna => by
            have hne : a ≠ trailProxyOf r := fun h => by rw [h, roleOf_trail] at hna; cases hna
            simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
          midEventsHist := fun r' => by
            rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil]; exact inv.midEventsHist r'
          trailEventsHist := fun r' => by
            rw [agentEvents_append, agentEvents_singleton_segment, List.append_nil, hdivAll r']
            exact inv.trailEventsHist r'
          histShape := fun i x hx => by
            rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨_, rfl⟩
            · rcases inv.histShape i x hi with h1 | ⟨r', h1, h2, j, hjlt, hj⟩ | h3 |
                  h4 | h5 | ⟨r', idx, hidx, e, he, hx'⟩ | ⟨s', d', start, hlt', h1, h2, h3⟩
              · exact Or.inl h1
              · exact Or.inr (Or.inl ⟨r', h1, h2, j, hjlt, hist_getElem?_append_left hj⟩)
              · exact Or.inr (Or.inr (Or.inl h3))
              · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
              · exact inr2 (inr2 (Or.inl h5))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', idx, by rw [hdivAll r']; exact hidx, e, he, hx'⟩)))))
              · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, h2, hist_getElem?_append_left h3⟩)))))
            · exact Or.inl ⟨trailProxyOf r, rfl, by rw [roleOf_trail]; simp⟩
          delivUnique := fun i j s' d' st₁ st₂ hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
              · cases hbad
            · cases hbad
          copyUnique := fun i j r' hne hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copyUnique i j r' hne hi' hj'
              · simp [Occurrence.segment.injEq] at hbad; exact False.elim (HostBarrier.trailProxy_ne_copyAgent _ _ hbad.1.symm)
            · simp [Occurrence.segment.injEq] at hbad; exact False.elim (HostBarrier.trailProxy_ne_copyAgent _ _ hbad.1.symm)
          pendingValid := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
            exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
          pendingNodup := inv.pendingNodup
          pendingBalance := fun t => by rw [htr]; exact inv.pendingBalance t
          sentAccounted := fun s' d' hge => by
            rcases inv.sentAccounted s' d' hge with h | h
            · exact Or.inl h
            · exact Or.inr (routeDelivered_append h)
          delivCount := fun s' d' => by rw [htr, hrd]; exact inv.delivCount s' d'
          midArrivals := fun r' => by rw [htr]; exact inv.midArrivals r'
          trailArrivals := fun r' => by rw [htr, trailArrivedBit, hdivAll r']; exact inv.trailArrivals r'
          midCount := by rw [htr]; exact inv.midCount
          trailCount := by
            rw [htr, inv.trailCount]; exact sum_finRange_eq _ _ (fun r' => by simp [trailArrivedBit, hdivAll r'])
          rosterOk := fun w' => by rw [htr]; exact inv.rosterOk w'
          midWaitExists := fun r' k d h =>
            let ⟨iw, hiw⟩ := inv.midWaitExists r' k d h; ⟨iw, hist_getElem?_append_left hiw⟩
          midRvWaitExists := fun r' h =>
            let ⟨irv, hirv⟩ := inv.midRvWaitExists r' h; ⟨irv, hist_getElem?_append_left hirv⟩
          midRelExists := fun r' h =>
            let ⟨irel, hirel⟩ := inv.midRelExists r' h; ⟨irel, hist_getElem?_append_left hirel⟩
          copyAcqExists := fun r' h =>
            let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
          midWaitCausal := fun r' k d iw hiw => by
            rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
            · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
              exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
            · cases hbad
          midRvWaitCausal := fun r' irv hirv k d => by
            rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
            · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
              exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
            · cases hbad
          midRelCausal := fun r' irel hirel => by
            rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
            · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
              exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
            · cases hbad
          copyAcqCausal := fun hF r' iacq hiacq => by
            rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
            · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
              exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
            · cases hbad
          memMarker := inv.memMarker
          memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
          memOut := inv.memOut
          memFrame := inv.memFrame }
    · rw [inv.pcOther a hnone] at atPC; cases atPC
  | @fire a em tail k m vs atPC own grp =>
    rcases roleOf_cases (W := p.W) a with ⟨s₀, d₀, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | hnone
    · -- 2a. `sendAgentOf s₀ d₀` fires `.initiate (sendTransfer p s₀ d₀)`
      rw [inv.pcSend s₀ d₀] at atPC
      have hst1 : st.send s₀ d₀ = 1 ∧ em = ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩ ∧
          tail = [] ∧ k = (fun _ => .done) := by
        unfold sendCursor at atPC
        split_ifs at atPC with h0 h1 h2
        all_goals try cases atPC
        exact ⟨h1, rfl, rfl, rfl⟩
      obtain ⟨hst1, rfl, rfl, rfl⟩ := hst1
      cases grp with
      | cons _ _ _ hfire hrest =>
        cases hrest
        cases hfire with
        | initiate _ _ _ =>
          let oNew : Outstanding := ⟨sendAgentOf s₀ d₀, sendTransfer p s₀ d₀, s.history.length, none⟩
          let st' : Stages p.W :=
            { st with send := Function.update st.send s₀ (Function.update (st.send s₀) d₀ 2) }
          have hst'Eq : st' = { st with send := Function.update st.send s₀ (Function.update (st.send s₀) d₀ (st.send s₀ d₀ + 1)) } := by
            simp [st', hst1]
          refine ⟨st', ?_, by rw [hst'Eq]; exact workMeasure_send_succ (by omega) (by simp)⟩
          have hnotDeliv : ¬ RouteDelivered p s.history s₀ d₀ := by
            rintro ⟨i, start, hi⟩
            rcases inv.histShape i _ hi with ⟨_, hbad, _⟩ | ⟨_, hbad, _, _⟩ | ⟨_, _, hbad, _⟩ |
                ⟨_, _, _, _, _, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨s', d', _, _, heq, hge2, _⟩
            all_goals try cases hbad
            simp only [Occurrence.delivered.injEq] at heq
            obtain ⟨hs, hd⟩ := sendAgentOf_inj heq.1
            subst hs; subst hd; omega
          have hnotPend : sendTransfer p s₀ d₀ ∉ s.pending.map (·.transfer) := by
            intro hmem
            obtain ⟨o, ho, heq⟩ := List.mem_map.mp hmem
            obtain ⟨s', d', _, htr, _, _, _, hge2, _⟩ := inv.pendingValid o ho
            rw [htr] at heq
            obtain ⟨hs, hd⟩ := sendTransfer_inj heq
            subst hs; subst hd; omega
          have htr : (Machine.mk s.mem
              (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩])
              (oNew :: s.pending)).trace =
              s.toMachine.trace ++ [(sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀))] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩]) s' d' ↔
              RouteDelivered p s.history s' d' :=
            fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
          refine
            { sendLe := fun s' d' => by
                dsimp [st']; by_cases hs : s' = s₀
                · subst hs; by_cases hd : d' = d₀
                  · subst hd; simp
                  · simp [hd]; exact inv.sendLe s' d'
                · simp [hs]; exact inv.sendLe s' d'
              midLe := inv.midLe
              copyLe := inv.copyLe
              trailLe := inv.trailLe
              pcSend := fun s' d' => by
                dsimp only [st']; by_cases hs : s' = s₀
                · subst hs; by_cases hd : d' = d₀
                  · subst hd; rw [Function.update_self, Function.update_self, Function.update_self]; rfl
                  · have hne : sendAgentOf s' d' ≠ sendAgentOf s' d₀ := fun h => hd (sendAgentOf_inj h).2
                    simp only [Function.update_of_ne hne, Function.update_self, Function.update_of_ne hd]
                    exact inv.pcSend s' d'
                · have hne : sendAgentOf s' d' ≠ sendAgentOf s₀ d₀ := fun h => hs (sendAgentOf_inj h).1
                  simp only [Function.update_of_ne hne, Function.update_of_ne hs]; exact inv.pcSend s' d'
              pcMid := fun r => by
                simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_midProxy _ _ _).symm]; exact inv.pcMid r
              pcCopy := fun r => by
                simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_copyAgent _ _ _).symm]; exact inv.pcCopy r
              pcTrail := fun r => by
                simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_trailProxy _ _ _).symm]; exact inv.pcTrail r
              pcOther := fun a hna => by
                have hne : a ≠ sendAgentOf s₀ d₀ := fun h => by rw [h, roleOf_send] at hna; cases hna
                simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
              midEventsHist := fun r => by
                rw [agentEvents_append, agentEvents_singleton_issued,
                  if_neg (HostBarrier.sendAgent_ne_midProxy _ _ _), List.append_nil]
                exact inv.midEventsHist r
              trailEventsHist := fun r => by
                rw [agentEvents_append, agentEvents_singleton_issued,
                  if_neg (HostBarrier.sendAgent_ne_trailProxy _ _ _), List.append_nil]
                exact inv.trailEventsHist r
              histShape := fun i x hx => by
                rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨_, rfl⟩
                · rcases inv.histShape i x hi with h1 | ⟨r, h1, h2, j, hjlt, hj⟩ | ⟨s', d', h1, h2⟩ |
                      h4 | h5 | h6 | ⟨s', d', start, hlt', h1, h2, h3⟩
                  · exact Or.inl h1
                  · exact Or.inr (Or.inl ⟨r, h1, h2, j, hjlt, hist_getElem?_append_left hj⟩)
                  · refine Or.inr (Or.inr (Or.inl ⟨s', d', h1, ?_⟩))
                    dsimp [st']; by_cases hs : s' = s₀
                    · subst hs; by_cases hd : d' = d₀
                      · subst hd; simp
                      · simp [hd]; exact h2
                    · simp [hs]; exact h2
                  · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
                  · exact inr2 (inr2 (Or.inl h5))
                  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
                  · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, ?_, hist_getElem?_append_left h3⟩)))))
                    dsimp [st']; by_cases hs : s' = s₀
                    · subst hs; by_cases hd : d' = d₀
                      · subst hd; simp
                      · simp [hd]; exact h2
                    · simp [hs]; exact h2
                · exact Or.inr (Or.inr (Or.inl ⟨s₀, d₀, rfl, by simp [st']⟩))
              delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                  · cases hbad
                · cases hbad
              copyUnique := fun i j r hne hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.copyUnique i j r hne hi' hj'
                  · cases hbad
                · cases hbad
              pendingValid := fun o ho => by
                rcases List.mem_cons.mp ho with rfl | ho'
                · refine ⟨s₀, d₀, rfl, rfl, rfl, by simp, by simp, by simp [st'], ?_⟩
                  rw [hrd]; exact hnotDeliv
                · obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho'
                  refine ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, ?_, by rw [hrd]; exact h7⟩
                  dsimp [st']; by_cases hs : s' = s₀
                  · subst hs; by_cases hd : d' = d₀
                    · subst hd; simp
                    · simp [hd]; exact h6
                  · simp [hs]; exact h6
              pendingNodup := by
                simp only [List.map_cons, List.nodup_cons]
                exact ⟨hnotPend, inv.pendingNodup⟩
              pendingBalance := fun t => by
                have htr' : ∀ pend : List Outstanding, (Machine.mk s.mem
                    (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩])
                    pend).trace =
                    s.toMachine.trace ++ [(sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀))] := fun _ => by
                  simp [Machine.trace, List.filterMap_append, Occurrence.event?]
                dsimp only [Config.toMachine]
                rw [htr' _, List.countP_append, List.countP_append, List.countP_cons]
                have hbal := inv.pendingBalance t
                by_cases ht : sendTransfer p s₀ d₀ = t <;> simp [ht] <;> omega
              sentAccounted := fun s' d' hge => by
                by_cases hpair : s' = s₀ ∧ d' = d₀
                · obtain ⟨rfl, rfl⟩ := hpair
                  exact Or.inl ⟨oNew, List.mem_cons_self, rfl, rfl⟩
                · have hge' : 2 ≤ st.send s' d' := by
                    dsimp [st'] at hge; by_cases hs : s' = s₀
                    · subst hs; have hd : d' ≠ d₀ := fun h => hpair ⟨rfl, h⟩
                      simp [hd] at hge; exact hge
                    · simp [hs] at hge; exact hge
                  rcases inv.sentAccounted s' d' hge' with ⟨o, ho, h1, h2⟩ | hdel
                  · exact Or.inl ⟨o, List.mem_cons_of_mem _ ho, h1, h2⟩
                  · exact Or.inr (routeDelivered_append hdel)
              delivCount := fun s' d' => by
                change Counter.value (fun _ => 0) (Machine.mk s.mem
                  (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩])
                  (oNew :: s.pending)).trace _ = _
                rw [htr, counterValue_append_single, hrd]; exact inv.delivCount s' d'
              midArrivals := fun r => by
                change Trace.arrivals (Machine.mk s.mem
                  (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩])
                  (oNew :: s.pending)).trace _ _ = _
                rw [htr, trace_arrivals_append_single]; simpa [Event.bump?] using inv.midArrivals r
              trailArrivals := fun r => by
                change Trace.arrivals (Machine.mk s.mem
                  (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩])
                  (oNew :: s.pending)).trace _ _ = _
                rw [htr, trace_arrivals_append_single]; simpa [Event.bump?] using inv.trailArrivals r
              midCount := by
                change Counter.value (fun _ => 0) (Machine.mk s.mem
                  (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩])
                  (oNew :: s.pending)).trace _ = _
                rw [htr, counterValue_append_single]; exact inv.midCount
              trailCount := by
                change Counter.value (fun _ => 0) (Machine.mk s.mem
                  (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩])
                  (oNew :: s.pending)).trace _ = _
                rw [htr, counterValue_append_single]; exact inv.trailCount
              rosterOk := fun w' => by
                change RosterDiscipline (launch p w') (Machine.mk s.mem
                  (s.history ++ [.issued (sendAgentOf s₀ d₀) ⟨sendAgentOf s₀ d₀, .initiate (sendTransfer p s₀ d₀), .noValue⟩])
                  (oNew :: s.pending)).trace
                rw [htr]
                exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
                  (fun b hb => by simp [Event.bump?] at hb)
                  (fun _ _ _ _ hw => by cases hw)
              midWaitExists := fun r k d h =>
                let ⟨iw, hiw⟩ := inv.midWaitExists r k d h; ⟨iw, hist_getElem?_append_left hiw⟩
              midRvWaitExists := fun r h =>
                let ⟨irv, hirv⟩ := inv.midRvWaitExists r h; ⟨irv, hist_getElem?_append_left hirv⟩
              midRelExists := fun r h =>
                let ⟨irel, hirel⟩ := inv.midRelExists r h; ⟨irel, hist_getElem?_append_left hirel⟩
              copyAcqExists := fun r h =>
                let ⟨iacq, hiacq⟩ := inv.copyAcqExists r h; ⟨iacq, hist_getElem?_append_left hiacq⟩
              midWaitCausal := fun r k d iw hiw => by
                rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
                · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r k d iw hiw'
                  exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                · simp [Occurrence.issued.injEq, Emission.mk.injEq] at hbad
              midRvWaitCausal := fun r irv hirv k d => by
                rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
                · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r irv hirv' k d
                  exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                · simp [Occurrence.issued.injEq, Emission.mk.injEq] at hbad
              midRelCausal := fun r irel hirel => by
                rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
                · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r irel hirel'
                  exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                · simp [Occurrence.issued.injEq, Emission.mk.injEq, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release] at hbad
              copyAcqCausal := fun hF r iacq hiacq => by
                rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
                · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r iacq hiacq'
                  exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
                · simp [Occurrence.issued.injEq, Emission.mk.injEq, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire] at hbad
              memMarker := inv.memMarker
              memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
              memOut := inv.memOut
              memFrame := inv.memFrame }
    · -- 2b. `midProxyOf r` fires `midEvents p.W r.val [idx]`
      rw [inv.pcMid r] at atPC
      obtain ⟨hlt2, hodd, rfl, rfl, ev, hev, rfl⟩ := proxyCursor_waiting_cases atPC
      have hlen := midEvents_length p.W r.val
      let idx := st.mid r / 2
      change (midEvents p.W r.val)[idx]? = some ev at hev
      have hidxLt : idx < p.W * p.W + 3 := by omega
      have hdivSucc : (st.mid r + 1) / 2 = idx + 1 := by omega
      let st' : Stages p.W := { st with mid := Function.update st.mid r (st.mid r + 1) }
      cases grp with
      | cons _ _ _ hfire hrest =>
        cases hrest
        -- Helper facts for all 4 cases of `idx` (`< W*W`, `= W*W`, `= W*W+1`, `= W*W+2`)
        have hpcMid' : ∀ r' : Fin p.W,
            Function.update s.pc (midProxyOf r) (some (.ready (.proxy (idx + 1)))) (midProxyOf r') =
              proxyCursor (midProxyOf r') (midEvents p.W r'.val) (st'.mid r') := fun r' => by
          dsimp only [st']; by_cases h : r' = r
          · subst h
            rw [Function.update_self, Function.update_self]
            have heven : (st.mid r' + 1) % 2 = 0 := by omega
            unfold proxyCursor
            by_cases hlt' : st.mid r' + 1 < 2 * (midEvents p.W r'.val).length
            · simp [hlt', heven, hdivSucc, idx]
            · have heq : st.mid r' + 1 = 2 * (midEvents p.W r'.val).length := by omega
              have hidxEq : idx + 1 = (midEvents p.W r'.val).length := by omega
              simp [heq, hidxEq]
          · have hne : midProxyOf r' ≠ midProxyOf r := fun heq => h (midProxyOf_inj heq)
            simp only [Function.update_of_ne hne, Function.update_of_ne h]; exact inv.pcMid r'
        have hmidEvHist' : ∀ r' : Fin p.W,
            agentEvents (midProxyOf r') (s.history ++ [.issued (midProxyOf r) ⟨midProxyOf r, ev, .noValue⟩]) =
              (midEvents p.W r'.val).take (st'.mid r' / 2) := fun r' => by
          rw [agentEvents_append, agentEvents_singleton_issued]
          dsimp only [st']
          by_cases h : r' = r
          · subst h
            rw [if_pos rfl, Function.update_self, hdivSucc, inv.midEventsHist r',
              take_succ_eq_append _ idx ev hev]
          · have hne : midProxyOf r ≠ midProxyOf r' := fun heq => h (midProxyOf_inj heq).symm
            rw [if_neg hne, List.append_nil, Function.update_of_ne h]; exact inv.midEventsHist r'
        have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.issued (midProxyOf r) ⟨midProxyOf r, ev, .noValue⟩]) s' d' ↔
            RouteDelivered p s.history s' d' :=
          fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
        have htr : ∀ (mem' : DistState), (Machine.mk mem'
            (s.history ++ [.issued (midProxyOf r) ⟨midProxyOf r, ev, .noValue⟩])
            s.pending).trace =
            s.toMachine.trace ++ [(midProxyOf r, ev)] := fun _ => by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        have hshapeBase : ∀ (i : Nat) (x : Occurrence), (s.history ++ [.issued (midProxyOf r) ⟨midProxyOf r, ev, .noValue⟩])[i]? = some x →
            (∃ a, x = .segment a ∅ ∅ ∧ roleOf p.W a ≠ none) ∨
            (∃ r' : Fin p.W, x = .segment (copyAgentOf r') (p.copyAllReads r') (p.copyAllWrites r' "output") ∧
              3 ≤ st'.copy r' ∧
              ∃ iacq < i, (s.history ++ [.issued (midProxyOf r) ⟨midProxyOf r, ev, .noValue⟩])[iacq]? =
                some (.issued (copyAgentOf r') ⟨copyAgentOf r', (HostBarrier.midBook r'.val).acquire, .noValue⟩)) ∨
            (∃ s' d' : Fin p.W, x = .issued (sendAgentOf s' d') ⟨sendAgentOf s' d', .initiate (sendTransfer p s' d'), .noValue⟩ ∧
              2 ≤ st'.send s' d') ∨
            (∃ r' : Fin p.W, ∃ idx' < st'.mid r' / 2, ∃ e', (midEvents p.W r'.val)[idx']? = some e' ∧
              x = .issued (midProxyOf r') ⟨midProxyOf r', e', .noValue⟩) ∨
            (∃ r' : Fin p.W, x = .issued (copyAgentOf r') ⟨copyAgentOf r', (HostBarrier.midBook r'.val).acquire, .noValue⟩ ∧
              2 ≤ st'.copy r') ∨
            (∃ r' : Fin p.W, ∃ idx' < st'.trail r' / 2, ∃ e', (trailEvents p.W r'.val)[idx']? = some e' ∧
              x = .issued (trailProxyOf r') ⟨trailProxyOf r', e', .noValue⟩) ∨
            (∃ s' d' : Fin p.W, ∃ start < i, x = .delivered (sendAgentOf s' d') (sendTransfer p s' d') start ∧
              2 ≤ st'.send s' d' ∧
              (s.history ++ [.issued (midProxyOf r) ⟨midProxyOf r, ev, .noValue⟩])[start]? =
                some (.issued (sendAgentOf s' d') ⟨sendAgentOf s' d', .initiate (sendTransfer p s' d'), .noValue⟩)) := by
          intro i x hx
          rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨_, rfl⟩
          · rcases inv.histShape i x hi with h1 | ⟨r', h1, h2, j, hjlt, hj⟩ | h3 |
                ⟨r', idx', hidx', e', he', hx'⟩ | h5 | h6 | ⟨s', d', start, hlt', h1, h2, h3⟩
            · exact Or.inl h1
            · exact Or.inr (Or.inl ⟨r', h1, h2, j, hjlt, hist_getElem?_append_left hj⟩)
            · exact Or.inr (Or.inr (Or.inl h3))
            · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', idx', ?_, e', he', hx'⟩)))
              dsimp [st']; by_cases h : r' = r
              · subst h; simp; omega
              · simp [h]; exact hidx'
            · exact inr2 (inr2 (Or.inl h5))
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, h2, hist_getElem?_append_left h3⟩)))))
          · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r, idx, by simp [st', hdivSucc], ev, hev, rfl⟩)))
        -- Split on the 4 positions in `midEvents p.W r.val`
        by_cases hwait : idx < p.W * p.W
        · -- Case 2b(i): delivery wait `idx < W * W`
          have hevEq : ev = .wait (.delivered (HostBarrier.sendAgent (idx / p.W) (idx % p.W))) .ge 1 (.shmem .acquire) := by
            rw [midEvents_getElem?_wait p.W r.val idx hwait] at hev; exact Option.some.inj hev.symm
          subst hevEq
          cases hfire with
          | wait _ _ _ _ _ old hread henab =>
            obtain ⟨hkLt, hdLt, hkdEq⟩ := div_mod_idx hwait
            let k₀ : Fin p.W := ⟨idx / p.W, hkLt⟩
            let d₀ : Fin p.W := ⟨idx % p.W, hdLt⟩
            have hdelivKD : RouteDelivered p s.history k₀ d₀ := by
              have hval := inv.delivCount k₀ d₀
              simp only [Machine.count?, Option.some.injEq] at hread
              change Counter.value (fun _ => 0) s.toMachine.trace (.delivered (sendAgentOf k₀ d₀)) = old at hread
              rw [hval] at hread
              by_contra hnd
              simp only [hnd, ↓reduceIte] at hread
              subst hread; simp [Cmp.holds] at henab
            refine ⟨st', ?_, workMeasure_mid_succ (by omega) (Nat.le_refl _)⟩
            have hmidBitSame : ∀ r' : Fin p.W, midArrivedBit p.W (st'.mid r') = midArrivedBit p.W (st.mid r') := fun r' => by
              dsimp [st', midArrivedBit]; by_cases h : r' = r
              · subst h; simp only [Function.update_self, hdivSucc]; split_ifs <;> omega
              · simp [h]
            refine
              { sendLe := inv.sendLe
                midLe := fun r' => by
                  dsimp [st']; by_cases h : r' = r
                  · subst h; simp; omega
                  · simp [h]; exact inv.midLe r'
                copyLe := inv.copyLe
                trailLe := inv.trailLe
                pcSend := fun s' d' => by simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_midProxy _ _ _)]; exact inv.pcSend s' d'
                pcMid := hpcMid'
                pcCopy := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
                pcTrail := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _).symm]; exact inv.pcTrail r'
                pcOther := fun a hna => by
                  have hne : a ≠ midProxyOf r := fun h => by rw [h, roleOf_mid] at hna; cases hna
                  simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
                midEventsHist := hmidEvHist'
                trailEventsHist := fun r' => by
                  rw [agentEvents_append, agentEvents_singleton_issued,
                    if_neg (HostBarrier.midProxy_ne_trailProxy _ _), List.append_nil]; exact inv.trailEventsHist r'
                histShape := hshapeBase
                delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                  rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                  · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                    · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                    · cases hbad
                  · cases hbad
                copyUnique := fun i j r' hne hi hj => by
                  rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                  · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                    · exact inv.copyUnique i j r' hne hi' hj'
                    · cases hbad
                  · cases hbad
                pendingValid := fun o ho => by
                  obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
                  exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
                pendingNodup := inv.pendingNodup
                pendingBalance := fun t => by
                  rw [htr s.mem, List.countP_append, List.countP_append]; simpa using inv.pendingBalance t
                sentAccounted := fun s' d' hge => by
                  rcases inv.sentAccounted s' d' hge with h | h
                  · exact Or.inl h
                  · exact Or.inr (routeDelivered_append h)
                delivCount := fun s' d' => by
                  rw [htr s.mem, counterValue_append_single, hrd]; exact inv.delivCount s' d'
                midArrivals := fun r' => by
                  rw [htr s.mem, trace_arrivals_append_single, hmidBitSame r']; simpa [Event.bump?] using inv.midArrivals r'
                trailArrivals := fun r' => by
                  rw [htr s.mem, trace_arrivals_append_single]; simpa [Event.bump?] using inv.trailArrivals r'
                midCount := by
                  rw [htr s.mem, counterValue_append_single, inv.midCount]
                  exact sum_finRange_eq _ _ (fun r' => (hmidBitSame r').symm)
                trailCount := by rw [htr s.mem, counterValue_append_single]; exact inv.trailCount
                rosterOk := fun w' => by
                  rw [htr s.mem]
                  exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
                    (fun b hb => by simp [Event.bump?] at hb)
                    (fun c _ _ _ hw => by cases hw; simp [Counter.IsBarrier])
                midWaitExists := fun r' k d hlt' => by
                  by_cases heq : r' = r ∧ k.val * p.W + d.val = idx
                  · obtain ⟨rfl, hkd⟩ := heq
                    have hkEq : k = k₀ := Fin.ext (by
                      have := div_mod_idx (W := p.W) (idx := idx) hwait
                      have hdiv : (k.val * p.W + d.val) / p.W = k.val := by
                        rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt d.isLt, Nat.add_zero]
                      dsimp [k₀]; rw [← hkd, hdiv])
                    have hdEq : d = d₀ := Fin.ext (by
                      have hmod : (k.val * p.W + d.val) % p.W = d.val := by
                        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d.isLt]
                      dsimp [d₀]; rw [← hkd, hmod])
                    subst hkEq; subst hdEq
                    exact ⟨s.history.length, by simp [k₀, d₀]⟩
                  · have hltOld : k.val * p.W + d.val < st.mid r' / 2 := by
                      dsimp [st'] at hlt'; by_cases hr : r' = r
                      · subst hr; rw [Function.update_self, hdivSucc] at hlt'
                        have : k.val * p.W + d.val ≠ idx := fun h => heq ⟨rfl, h⟩
                        omega
                      · simp only [Function.update_of_ne hr] at hlt'; exact hlt'
                    obtain ⟨iw, hiw⟩ := inv.midWaitExists r' k d hltOld
                    exact ⟨iw, hist_getElem?_append_left hiw⟩
                midRvWaitExists := fun r' hge => by
                  have hgeOld : p.W * p.W + 2 ≤ st.mid r' / 2 := by
                    dsimp [st'] at hge; by_cases hr : r' = r
                    · subst hr; rw [Function.update_self, hdivSucc] at hge; omega
                    · simp only [Function.update_of_ne hr] at hge; exact hge
                  obtain ⟨irv, hirv⟩ := inv.midRvWaitExists r' hgeOld
                  exact ⟨irv, hist_getElem?_append_left hirv⟩
                midRelExists := fun r' hge => by
                  have hgeOld : p.W * p.W + 3 ≤ st.mid r' / 2 := by
                    dsimp [st'] at hge; by_cases hr : r' = r
                    · subst hr; rw [Function.update_self, hdivSucc] at hge; omega
                    · simp only [Function.update_of_ne hr] at hge; exact hge
                  obtain ⟨irel, hirel⟩ := inv.midRelExists r' hgeOld
                  exact ⟨irel, hist_getElem?_append_left hirel⟩
                copyAcqExists := fun r' h =>
                  let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
                midWaitCausal := fun r' k d iw hiw => by
                  rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨rfl, hnew⟩
                  · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                    exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                  · simp only [Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq,
                      Counter.delivered.injEq] at hnew
                    obtain ⟨hk, hd⟩ := HostBarrier.sendAgent_inj hnew.2.2.1.1
                    have hkEq : k = k₀ := Fin.ext hk
                    have hdEq : d = d₀ := Fin.ext hd
                    subst hkEq; subst hdEq
                    obtain ⟨idel, start, hdel⟩ := hdelivKD
                    exact ⟨idel, start, (List.getElem?_eq_some_iff.mp hdel).1, hist_getElem?_append_left hdel⟩
                midRvWaitCausal := fun r' irv hirv k d => by
                  rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
                  · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                    exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                  · simp [Occurrence.issued.injEq, Emission.mk.injEq, midCounter, VeriTile.Dist.HostBarrier.counter] at hbad
                midRelCausal := fun r' irel hirel => by
                  rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
                  · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                    exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                  · simp [Occurrence.issued.injEq, Emission.mk.injEq, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release] at hbad
                copyAcqCausal := fun hF r' iacq hiacq => by
                  rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
                  · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                    refine ⟨?_, irel, hlt', hist_getElem?_append_left hirel⟩
                    dsimp [st']; by_cases h : r' = r
                    · subst h; simp; omega
                    · simp [h]; omega
                  · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1.symm)
                memMarker := fun hF r' => by
                  have hiff : (p.W * p.W + 3 ≤ st'.mid r' / 2) ↔ (p.W * p.W + 3 ≤ st.mid r' / 2) := by
                    dsimp [st']; by_cases h : r' = r
                    · subst h; rw [Function.update_self, hdivSucc]; omega
                    · simp [h]
                  simp only [hiff]; exact inv.memMarker hF r'
                memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
                memOut := inv.memOut
                memFrame := inv.memFrame }
        · by_cases harr : idx = p.W * p.W
          · -- Case 2b(ii): rendezvous arrive `idx = W * W` on `midCounter = .rendezvous 1`
            have hevEq : ev = .bump ⟨midCounter, .add, 1, .shmem .release⟩ := by
              rw [harr, midEvents_getElem?_arrive p.W r.val] at hev; exact Option.some.inj hev.symm
            subst hevEq
            cases hfire with
            | bump _ _ old _ =>
              have hmemEq : bumpMem (launch p w).cells s.mem ⟨midCounter, .add, 1, .shmem .release⟩ old = s.mem := rfl
              rw [hmemEq]
              refine ⟨st', ?_, workMeasure_mid_succ (by omega) (Nat.le_refl _)⟩
              have hmidBitUpd : ∀ r' : Fin p.W,
                  midArrivedBit p.W (st'.mid r') =
                    Function.update (fun x => midArrivedBit p.W (st.mid x)) r 1 r' := fun r' => by
                dsimp [st', midArrivedBit]; by_cases h : r' = r
                · subst h; rw [Function.update_self, Function.update_self, hdivSucc]; simp [harr]
                · simp [h]
              have hbitOld : midArrivedBit p.W (st.mid r) = 0 := by
                simp [midArrivedBit]; omega
              refine
                { sendLe := inv.sendLe
                  midLe := fun r' => by
                    dsimp [st']; by_cases h : r' = r
                    · subst h; simp; omega
                    · simp [h]; exact inv.midLe r'
                  copyLe := inv.copyLe
                  trailLe := inv.trailLe
                  pcSend := fun s' d' => by simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_midProxy _ _ _)]; exact inv.pcSend s' d'
                  pcMid := hpcMid'
                  pcCopy := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
                  pcTrail := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _).symm]; exact inv.pcTrail r'
                  pcOther := fun a hna => by
                    have hne : a ≠ midProxyOf r := fun h => by rw [h, roleOf_mid] at hna; cases hna
                    simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
                  midEventsHist := hmidEvHist'
                  trailEventsHist := fun r' => by
                    rw [agentEvents_append, agentEvents_singleton_issued,
                      if_neg (HostBarrier.midProxy_ne_trailProxy _ _), List.append_nil]; exact inv.trailEventsHist r'
                  histShape := hshapeBase
                  delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                    · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                      · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                      · cases hbad
                    · cases hbad
                  copyUnique := fun i j r' hne hi hj => by
                    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                    · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                      · exact inv.copyUnique i j r' hne hi' hj'
                      · cases hbad
                    · cases hbad
                  pendingValid := fun o ho => by
                    obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
                    exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
                  pendingNodup := inv.pendingNodup
                  pendingBalance := fun t => by
                    rw [htr s.mem, List.countP_append, List.countP_append]; simpa using inv.pendingBalance t
                  sentAccounted := fun s' d' hge => by
                    rcases inv.sentAccounted s' d' hge with h | h
                    · exact Or.inl h
                    · exact Or.inr (routeDelivered_append h)
                  delivCount := fun s' d' => by
                    rw [htr s.mem, counterValue_append_single, hrd]
                    have hne : midCounter ≠ .delivered (sendAgentOf s' d') := by simp [midCounter, VeriTile.Dist.HostBarrier.counter]
                    simpa [Event.bump?, hne] using inv.delivCount s' d'
                  midArrivals := fun r' => by
                    rw [htr s.mem, trace_arrivals_append_single, hmidBitUpd r', inv.midArrivals r']
                    by_cases h : r' = r
                    · subst h; simp [Event.bump?, hbitOld]
                    · have hne : midProxyOf r ≠ midProxyOf r' := fun heq => h (midProxyOf_inj heq).symm
                      simp [Event.bump?, hne, h]
                  trailArrivals := fun r' => by
                    rw [htr s.mem, trace_arrivals_append_single]
                    simpa [Event.bump?, midCounter_ne_trailCounter] using inv.trailArrivals r'
                  midCount := by
                    rw [htr s.mem, counterValue_append_single]
                    simp only [Event.bump?, ↓reduceIte, SignalOp.apply, inv.midCount]
                    rw [sum_finRange_eq _ _ hmidBitUpd]
                    have hupd := sum_finRange_update (fun x => midArrivedBit p.W (st.mid x)) r 1
                    rw [hbitOld, Nat.add_zero] at hupd
                    exact hupd.symm
                  trailCount := by
                    rw [htr s.mem, counterValue_append_single]
                    simpa [Event.bump?, midCounter_ne_trailCounter] using inv.trailCount
                  rosterOk := fun w' => by
                    rw [htr s.mem]
                    refine rosterDiscipline_append (inv.rosterOk w') (fun c hc => ⟨?_, fun _ _ _ _ hw _ => by cases hw⟩)
                    intro b hb hbc
                    simp only [Event.bump?, Option.some.injEq] at hb
                    subst hb; subst hbc
                    refine ⟨midRoster p.W, .shmem .release, by simp [launch], midRoster_nodup p.W,
                      by simp [Launch.initialCount, launch, midCounter, VeriTile.Dist.HostBarrier.counter],
                      mem_midRoster_iff.mpr ⟨r, rfl⟩, rfl, Or.inl ?_⟩
                    rw [inv.midArrivals r, hbitOld]
                  midWaitExists := fun r' k d hlt' => by
                    have hltOld : k.val * p.W + d.val < st.mid r' / 2 := by
                      have hkdLt : k.val * p.W + d.val < p.W * p.W := by
                        have hmul : (k.val + 1) * p.W ≤ p.W * p.W := Nat.mul_le_mul_right p.W k.isLt
                        rw [Nat.succ_mul] at hmul; have := d.isLt; omega
                      dsimp [st'] at hlt'; by_cases hr : r' = r
                      · subst hr; omega
                      · simp only [Function.update_of_ne hr] at hlt'; exact hlt'
                    obtain ⟨iw, hiw⟩ := inv.midWaitExists r' k d hltOld
                    exact ⟨iw, hist_getElem?_append_left hiw⟩
                  midRvWaitExists := fun r' hge => by
                    have hgeOld : p.W * p.W + 2 ≤ st.mid r' / 2 := by
                      dsimp [st'] at hge; by_cases hr : r' = r
                      · subst hr; rw [Function.update_self, hdivSucc] at hge; omega
                      · simp only [Function.update_of_ne hr] at hge; exact hge
                    obtain ⟨irv, hirv⟩ := inv.midRvWaitExists r' hgeOld
                    exact ⟨irv, hist_getElem?_append_left hirv⟩
                  midRelExists := fun r' hge => by
                    have hgeOld : p.W * p.W + 3 ≤ st.mid r' / 2 := by
                      dsimp [st'] at hge; by_cases hr : r' = r
                      · subst hr; rw [Function.update_self, hdivSucc] at hge; omega
                      · simp only [Function.update_of_ne hr] at hge; exact hge
                    obtain ⟨irel, hirel⟩ := inv.midRelExists r' hgeOld
                    exact ⟨irel, hist_getElem?_append_left hirel⟩
                  copyAcqExists := fun r' h =>
                    let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
                  midWaitCausal := fun r' k d iw hiw => by
                    rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
                    · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                      exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                    · simp [Occurrence.issued.injEq, Emission.mk.injEq] at hbad
                  midRvWaitCausal := fun r' irv hirv k d => by
                    rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
                    · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                      exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                    · simp [Occurrence.issued.injEq, Emission.mk.injEq] at hbad
                  midRelCausal := fun r' irel hirel => by
                    rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
                    · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                      exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                    · simp [Occurrence.issued.injEq, Emission.mk.injEq, HostBarrier.midBook,
                        CurrentStreamOrder.Bookkeeping.release, midCounter, VeriTile.Dist.HostBarrier.counter] at hbad
                  copyAcqCausal := fun hF r' iacq hiacq => by
                    rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
                    · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                      refine ⟨?_, irel, hlt', hist_getElem?_append_left hirel⟩
                      dsimp [st']; by_cases h : r' = r
                      · subst h; simp; omega
                      · simp [h]; omega
                    · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1.symm)
                  memMarker := fun hF r' => by
                    have hiff : (p.W * p.W + 3 ≤ st'.mid r' / 2) ↔ (p.W * p.W + 3 ≤ st.mid r' / 2) := by
                      dsimp [st']; by_cases h : r' = r
                      · subst h; rw [Function.update_self, hdivSucc]; omega
                      · simp [h]
                    simp only [hiff]; exact inv.memMarker hF r'
                  memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
                  memOut := inv.memOut
                  memFrame := inv.memFrame }
          · by_cases hrv : idx = p.W * p.W + 1
            · -- Case 2b(iii): rendezvous wait `idx = W * W + 1` on `midCounter = .rendezvous 1`
              have hevEq : ev = .wait midCounter .ge p.W (.shmem .acquire) := by
                rw [hrv, midEvents_getElem?_rvWait p.W r.val] at hev; exact Option.some.inj hev.symm
              subst hevEq
              cases hfire with
              | wait _ _ _ _ _ old hread henab =>
                refine ⟨st', ?_, workMeasure_mid_succ (by omega) (Nat.le_refl _)⟩
                have hmidBitSame : ∀ r' : Fin p.W, midArrivedBit p.W (st'.mid r') = midArrivedBit p.W (st.mid r') := fun r' => by
                  dsimp [st', midArrivedBit]; by_cases h : r' = r
                  · subst h; rw [Function.update_self, hdivSucc]; split_ifs <;> omega
                  · simp [h]
                refine
                  { sendLe := inv.sendLe
                    midLe := fun r' => by
                      dsimp [st']; by_cases h : r' = r
                      · subst h; simp; omega
                      · simp [h]; exact inv.midLe r'
                    copyLe := inv.copyLe
                    trailLe := inv.trailLe
                    pcSend := fun s' d' => by simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_midProxy _ _ _)]; exact inv.pcSend s' d'
                    pcMid := hpcMid'
                    pcCopy := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
                    pcTrail := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _).symm]; exact inv.pcTrail r'
                    pcOther := fun a hna => by
                      have hne : a ≠ midProxyOf r := fun h => by rw [h, roleOf_mid] at hna; cases hna
                      simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
                    midEventsHist := hmidEvHist'
                    trailEventsHist := fun r' => by
                      rw [agentEvents_append, agentEvents_singleton_issued,
                        if_neg (HostBarrier.midProxy_ne_trailProxy _ _), List.append_nil]; exact inv.trailEventsHist r'
                    histShape := hshapeBase
                    delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                      rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                      · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                        · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                        · cases hbad
                      · cases hbad
                    copyUnique := fun i j r' hne hi hj => by
                      rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                      · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                        · exact inv.copyUnique i j r' hne hi' hj'
                        · cases hbad
                      · cases hbad
                    pendingValid := fun o ho => by
                      obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
                      exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
                    pendingNodup := inv.pendingNodup
                    pendingBalance := fun t => by
                      rw [htr s.mem, List.countP_append, List.countP_append]; simpa using inv.pendingBalance t
                    sentAccounted := fun s' d' hge => by
                      rcases inv.sentAccounted s' d' hge with h | h
                      · exact Or.inl h
                      · exact Or.inr (routeDelivered_append h)
                    delivCount := fun s' d' => by
                      rw [htr s.mem, counterValue_append_single, hrd]; exact inv.delivCount s' d'
                    midArrivals := fun r' => by
                      rw [htr s.mem, trace_arrivals_append_single, hmidBitSame r']; simpa [Event.bump?] using inv.midArrivals r'
                    trailArrivals := fun r' => by
                      rw [htr s.mem, trace_arrivals_append_single]; simpa [Event.bump?] using inv.trailArrivals r'
                    midCount := by
                      rw [htr s.mem, counterValue_append_single, inv.midCount]
                      exact sum_finRange_eq _ _ (fun r' => (hmidBitSame r').symm)
                    trailCount := by rw [htr s.mem, counterValue_append_single]; exact inv.trailCount
                    rosterOk := fun w' => by
                      rw [htr s.mem]
                      refine rosterDiscipline_append (inv.rosterOk w') (fun c hc => ⟨fun _ hb _ => by simp [Event.bump?] at hb, ?_⟩)
                      intro cmp n m' members hw hros
                      cases hw
                      simp only [launch, ↓reduceIte, Option.some.injEq] at hros
                      subst hros
                      have harr1 : Trace.arrivals s.toMachine.trace (midProxyOf r) midCounter = 1 := by
                        rw [inv.midArrivals r]; simp [midArrivedBit]; omega
                      exact ⟨mem_midRoster_iff.mpr ⟨r, rfl⟩, rfl, by rw [harr1]; omega, by rw [harr1, midRoster_length]; omega⟩
                    midWaitExists := fun r' k d hlt' => by
                      have hltOld : k.val * p.W + d.val < st.mid r' / 2 := by
                        have hkdLt : k.val * p.W + d.val < p.W * p.W := by
                          have hmul : (k.val + 1) * p.W ≤ p.W * p.W := Nat.mul_le_mul_right p.W k.isLt
                          rw [Nat.succ_mul] at hmul; have := d.isLt; omega
                        dsimp [st'] at hlt'; by_cases hr : r' = r
                        · subst hr; omega
                        · simp only [Function.update_of_ne hr] at hlt'; exact hlt'
                      obtain ⟨iw, hiw⟩ := inv.midWaitExists r' k d hltOld
                      exact ⟨iw, hist_getElem?_append_left hiw⟩
                    midRvWaitExists := fun r' hge => by
                      by_cases hr : r' = r
                      · subst hr; exact ⟨s.history.length, by simp⟩
                      · have hgeOld : p.W * p.W + 2 ≤ st.mid r' / 2 := by
                          dsimp [st'] at hge; simp only [Function.update_of_ne hr] at hge; exact hge
                        obtain ⟨irv, hirv⟩ := inv.midRvWaitExists r' hgeOld
                        exact ⟨irv, hist_getElem?_append_left hirv⟩
                    midRelExists := fun r' hge => by
                      have hgeOld : p.W * p.W + 3 ≤ st.mid r' / 2 := by
                        dsimp [st'] at hge; by_cases hr : r' = r
                        · subst hr; rw [Function.update_self, hdivSucc] at hge; omega
                        · simp only [Function.update_of_ne hr] at hge; exact hge
                      obtain ⟨irel, hirel⟩ := inv.midRelExists r' hgeOld
                      exact ⟨irel, hist_getElem?_append_left hirel⟩
                    copyAcqExists := fun r' h =>
                      let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
                    midWaitCausal := fun r' k d iw hiw => by
                      rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
                      · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                        exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                      · simp [Occurrence.issued.injEq, Emission.mk.injEq, midCounter, VeriTile.Dist.HostBarrier.counter] at hbad
                    midRvWaitCausal := fun r' irv hirv k d => by
                      rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨rfl, hnew⟩
                      · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                        exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                      · simp only [Occurrence.issued.injEq] at hnew
                        have hrEq : r' = r := midProxyOf_inj hnew.1
                        subst hrEq
                        have hkdLt : k.val * p.W + d.val < p.W * p.W := by
                          have hmul : (k.val + 1) * p.W ≤ p.W * p.W := Nat.mul_le_mul_right p.W k.isLt
                          rw [Nat.succ_mul] at hmul; have := d.isLt; omega
                        obtain ⟨iw, hiw⟩ := inv.midWaitExists r' k d (by omega)
                        exact ⟨iw, (List.getElem?_eq_some_iff.mp hiw).1, hist_getElem?_append_left hiw⟩
                    midRelCausal := fun r' irel hirel => by
                      rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
                      · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                        exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                      · simp [Occurrence.issued.injEq, Emission.mk.injEq, HostBarrier.midBook,
                          CurrentStreamOrder.Bookkeeping.release] at hbad
                    copyAcqCausal := fun hF r' iacq hiacq => by
                      rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
                      · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                        refine ⟨?_, irel, hlt', hist_getElem?_append_left hirel⟩
                        dsimp [st']; by_cases h : r' = r
                        · subst h; simp; omega
                        · simp [h]; omega
                      · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1.symm)
                    memMarker := fun hF r' => by
                      have hiff : (p.W * p.W + 3 ≤ st'.mid r' / 2) ↔ (p.W * p.W + 3 ≤ st.mid r' / 2) := by
                        dsimp [st']; by_cases h : r' = r
                        · subst h; rw [Function.update_self, hdivSucc]; omega
                        · simp [h]
                      simp only [hiff]; exact inv.memMarker hF r'
                    memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
                    memOut := inv.memOut
                    memFrame := inv.memFrame }
            · -- Case 2b(iv): B3(b) marker release `idx = W * W + 2` on `midMarker r`
              have hrel : idx = p.W * p.W + 2 := by omega
              have hevEq : ev = (HostBarrier.midBook r.val).release := by
                rw [hrel, midEvents_getElem?_release p.W r.val] at hev; exact Option.some.inj hev.symm
              subst hevEq
              cases hfire with
              | bump _ _ old hread =>
                let mem' := bumpMem (launch p w).cells s.mem ⟨.word (HostBarrier.midMarker r.val), .add, 1, .atomic .gpu .release⟩ old
                have hmem'Eq : mem' = w.put s.mem (HostBarrier.midMarker r.val) (.of .nat (old + 1)) := rfl
                refine ⟨st', ?_, workMeasure_mid_succ (by omega) (Nat.le_refl _)⟩
                have hmidBitSame : ∀ r' : Fin p.W, midArrivedBit p.W (st'.mid r') = midArrivedBit p.W (st.mid r') := fun r' => by
                  dsimp [st', midArrivedBit]; by_cases h : r' = r
                  · subst h; rw [Function.update_self, hdivSucc]; split_ifs <;> omega
                  · simp [h]
                refine
                  { sendLe := inv.sendLe
                    midLe := fun r' => by
                      dsimp [st']; by_cases h : r' = r
                      · subst h; simp; omega
                      · simp [h]; exact inv.midLe r'
                    copyLe := inv.copyLe
                    trailLe := inv.trailLe
                    pcSend := fun s' d' => by simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_midProxy _ _ _)]; exact inv.pcSend s' d'
                    pcMid := hpcMid'
                    pcCopy := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
                    pcTrail := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _).symm]; exact inv.pcTrail r'
                    pcOther := fun a hna => by
                      have hne : a ≠ midProxyOf r := fun h => by rw [h, roleOf_mid] at hna; cases hna
                      simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
                    midEventsHist := hmidEvHist'
                    trailEventsHist := fun r' => by
                      rw [agentEvents_append, agentEvents_singleton_issued,
                        if_neg (HostBarrier.midProxy_ne_trailProxy _ _), List.append_nil]; exact inv.trailEventsHist r'
                    histShape := hshapeBase
                    delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                      rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                      · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                        · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                        · cases hbad
                      · cases hbad
                    copyUnique := fun i j r' hne hi hj => by
                      rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                      · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                        · exact inv.copyUnique i j r' hne hi' hj'
                        · cases hbad
                      · cases hbad
                    pendingValid := fun o ho => by
                      obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
                      exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
                    pendingNodup := inv.pendingNodup
                    pendingBalance := fun t => by
                      dsimp only [Config.toMachine]; rw [htr _, List.countP_append, List.countP_append]; simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release] using inv.pendingBalance t
                    sentAccounted := fun s' d' hge => by
                      rcases inv.sentAccounted s' d' hge with h | h
                      · exact Or.inl h
                      · exact Or.inr (routeDelivered_append h)
                    delivCount := fun s' d' => by
                      dsimp only [Config.toMachine]; rw [htr _, counterValue_append_single, hrd]
                      simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?] using inv.delivCount s' d'
                    midArrivals := fun r' => by
                      dsimp only [Config.toMachine]; rw [htr _, trace_arrivals_append_single, hmidBitSame r']
                      simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?, midCounter, VeriTile.Dist.HostBarrier.counter] using inv.midArrivals r'
                    trailArrivals := fun r' => by
                      dsimp only [Config.toMachine]; rw [htr _, trace_arrivals_append_single]
                      simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?, trailCounter, VeriTile.Dist.HostBarrier.counter] using inv.trailArrivals r'
                    midCount := by
                      dsimp only [Config.toMachine]; rw [htr _, counterValue_append_single]
                      simp only [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?,
                        midCounter, VeriTile.Dist.HostBarrier.counter, reduceCtorEq, ↓reduceIte]
                      change Counter.value (fun _ => 0) s.toMachine.trace midCounter = _
                      rw [inv.midCount]
                      exact sum_finRange_eq _ _ (fun r' => (hmidBitSame r').symm)
                    trailCount := by
                      dsimp only [Config.toMachine]; rw [htr _, counterValue_append_single]
                      simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?, trailCounter, VeriTile.Dist.HostBarrier.counter] using inv.trailCount
                    rosterOk := fun w' => by
                      dsimp only [Config.toMachine]; rw [htr _]
                      exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
                        (fun b hb => by
                          simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.bump?] at hb
                          subst hb; simp [Counter.IsBarrier])
                        (fun _ _ _ _ hw => by simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release] at hw)
                    midWaitExists := fun r' k d hlt' => by
                      have hltOld : k.val * p.W + d.val < st.mid r' / 2 := by
                        have hkdLt : k.val * p.W + d.val < p.W * p.W := by
                          have hmul : (k.val + 1) * p.W ≤ p.W * p.W := Nat.mul_le_mul_right p.W k.isLt
                          rw [Nat.succ_mul] at hmul; have := d.isLt; omega
                        dsimp [st'] at hlt'; by_cases hr : r' = r
                        · subst hr; omega
                        · simp only [Function.update_of_ne hr] at hlt'; exact hlt'
                      obtain ⟨iw, hiw⟩ := inv.midWaitExists r' k d hltOld
                      exact ⟨iw, hist_getElem?_append_left hiw⟩
                    midRvWaitExists := fun r' hge => by
                      have hgeOld : p.W * p.W + 2 ≤ st.mid r' / 2 := by
                        dsimp [st'] at hge; by_cases hr : r' = r
                        · subst hr; omega
                        · simp only [Function.update_of_ne hr] at hge; exact hge
                      obtain ⟨irv, hirv⟩ := inv.midRvWaitExists r' hgeOld
                      exact ⟨irv, hist_getElem?_append_left hirv⟩
                    midRelExists := fun r' hge => by
                      by_cases hr : r' = r
                      · subst hr; exact ⟨s.history.length, by simp⟩
                      · have hgeOld : p.W * p.W + 3 ≤ st.mid r' / 2 := by
                          dsimp [st'] at hge; simp only [Function.update_of_ne hr] at hge; exact hge
                        obtain ⟨irel, hirel⟩ := inv.midRelExists r' hgeOld
                        exact ⟨irel, hist_getElem?_append_left hirel⟩
                    copyAcqExists := fun r' h =>
                      let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
                    midWaitCausal := fun r' k d iw hiw => by
                      rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
                      · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                        exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                      · simp [Occurrence.issued.injEq, Emission.mk.injEq, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release] at hbad
                    midRvWaitCausal := fun r' irv hirv k d => by
                      rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
                      · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                        exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                      · simp [Occurrence.issued.injEq, Emission.mk.injEq, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release] at hbad
                    midRelCausal := fun r' irel hirel => by
                      rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨rfl, hnew⟩
                      · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                        exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                      · simp only [Occurrence.issued.injEq] at hnew
                        have hrEq : r' = r := midProxyOf_inj hnew.1
                        subst hrEq
                        obtain ⟨irv, hirv⟩ := inv.midRvWaitExists r' (by omega)
                        exact ⟨irv, (List.getElem?_eq_some_iff.mp hirv).1, hist_getElem?_append_left hirv⟩
                    copyAcqCausal := fun hF r' iacq hiacq => by
                      rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
                      · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                        refine ⟨?_, irel, hlt', hist_getElem?_append_left hirel⟩
                        dsimp [st']; by_cases h : r' = r
                        · subst h; simp; omega
                        · simp [h]; omega
                      · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1.symm)
                    memMarker := fun hF r' => by
                      have hold0 : old = 0 := by
                        have hr0 := hread rfl
                        simp only [Machine.count?, HostBarrier.midBook] at hr0
                        rw [inv.memMarker hF r, if_neg (by omega), hF r] at hr0
                        exact (Option.some.inj hr0).symm
                      change mem'.cell (HostBarrier.midMarker r'.val) = _
                      rw [hmem'Eq, hold0]
                      by_cases hr : r' = r
                      · subst hr
                        rw [w.read_same, if_pos (by simp [st', hdivSucc, hrel])]
                      · have hne : HostBarrier.midMarker r'.val ≠ HostBarrier.midMarker r.val := by
                          intro h; exact hr (Fin.ext (Space.global.inj (congrArg Addr.space h)))
                        rw [w.read_other _ _ _ _ hne]
                        have hstEq : st'.mid r' = st.mid r' := by simp [st', hr]
                        rw [hstEq]; exact inv.memMarker hF r'
                    memRecv := fun hF s' d' k hk => by
                      change mem'.cell (p.recvCell s' d' k) = _
                      rw [hmem'Eq, hrd, w.read_other _ _ _ _ (by
                        intro h; have := congrArg Addr.region h; simp [Params.recvCell, recvAddr, HostBarrier.midMarker] at this)]
                      exact inv.memRecv hF s' d' k hk
                    memOut := fun hF d' s' i hi j hj => by
                      change mem'.cell _ = _
                      rw [hmem'Eq, w.read_other _ _ _ _ (by
                        intro h; have := congrArg Addr.region h; simp [outAddr, HostBarrier.midMarker] at this)]
                      exact inv.memOut hF d' s' i hi j hj
                    memFrame := fun hF q hq1 hq2 hq3 => by
                      change mem'.cell q = _
                      rw [hmem'Eq, w.read_other _ _ _ _ (hq3 r)]
                      exact inv.memFrame hF q hq1 hq2 hq3 }
    · -- 2c. `copyAgentOf r` fires B3(b) `(HostBarrier.midBook r.val).acquire`
      rw [inv.pcCopy r] at atPC
      have hst1 : st.copy r = 1 ∧ em = ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩ ∧
          tail = [] ∧ k = (fun _ => .copyAll) := by
        unfold copyCursor at atPC
        split_ifs at atPC with h0 h1 h2
        all_goals try cases atPC
        exact ⟨h1, rfl, rfl, rfl⟩
      obtain ⟨hst1, rfl, rfl, rfl⟩ := hst1
      cases grp with
      | cons _ _ _ hfire hrest =>
        cases hrest
        cases hfire with
        | wait _ _ _ _ _ old hread henab =>
          let st' : Stages p.W := { st with copy := Function.update st.copy r 2 }
          have hst'Eq : st' = { st with copy := Function.update st.copy r (st.copy r + 1) } := by
            simp [st', hst1]
          refine ⟨st', ?_, by rw [hst'Eq]; exact workMeasure_copy_succ (by omega) (Nat.le_refl _)⟩
          have htr : ({ s with
              history := s.history ++ [.issued (copyAgentOf r) ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩],
              pc := Function.update s.pc (copyAgentOf r) (some (.ready .copyAll)) } : Config PC).toMachine.trace =
              s.toMachine.trace ++ [(copyAgentOf r, (HostBarrier.midBook r.val).acquire)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.issued (copyAgentOf r) ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩]) s' d' ↔
              RouteDelivered p s.history s' d' :=
            fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
          have hmidDoneOfFresh : FreshMidMarkers p.W init → p.W * p.W + 3 ≤ st.mid r / 2 := fun hF => by
            by_contra hlt
            simp only [Machine.count?, HostBarrier.midBook] at hread
            rw [inv.memMarker hF r, if_neg hlt, hF r] at hread
            have h0 : old = 0 := (Option.some.inj hread).symm
            subst h0
            simp [HostBarrier.midBook, Cmp.holds] at henab
          refine
            { sendLe := inv.sendLe
              midLe := inv.midLe
              copyLe := fun r' => by
                dsimp [st']; by_cases h : r' = r
                · subst h; simp
                · simp [h]; exact inv.copyLe r'
              trailLe := inv.trailLe
              pcSend := fun s' d' => by simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_copyAgent _ _ _)]; exact inv.pcSend s' d'
              pcMid := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_copyAgent _ _)]; exact inv.pcMid r'
              pcCopy := fun r' => by
                dsimp only [st']; by_cases h : r' = r
                · subst h; rw [Function.update_self, Function.update_self]; rfl
                · have hne : copyAgentOf r' ≠ copyAgentOf r := fun heq => h (rankAgent_inj heq)
                  simp only [Function.update_of_ne hne, Function.update_of_ne h]; exact inv.pcCopy r'
              pcTrail := fun r' => by simp only [Function.update_of_ne (HostBarrier.trailProxy_ne_copyAgent _ _)]; exact inv.pcTrail r'
              pcOther := fun a hna => by
                have hne : a ≠ copyAgentOf r := fun h => by rw [h, roleOf_copy] at hna; cases hna
                simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
              midEventsHist := fun r' => by
                rw [agentEvents_append, agentEvents_singleton_issued,
                  if_neg (HostBarrier.midProxy_ne_copyAgent _ _).symm, List.append_nil]; exact inv.midEventsHist r'
              trailEventsHist := fun r' => by
                rw [agentEvents_append, agentEvents_singleton_issued,
                  if_neg (HostBarrier.trailProxy_ne_copyAgent _ _).symm, List.append_nil]; exact inv.trailEventsHist r'
              histShape := fun i x hx => by
                rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨_, rfl⟩
                · rcases inv.histShape i x hi with h1 | ⟨r', h1, h2, j, hjlt, hj⟩ | h3 |
                      h4 | ⟨r', h1, h2⟩ | h6 | ⟨s', d', start, hlt', h1, h2, h3⟩
                  · exact Or.inl h1
                  · refine Or.inr (Or.inl ⟨r', h1, ?_, j, hjlt, hist_getElem?_append_left hj⟩)
                    dsimp [st']; by_cases h : r' = r
                    · subst h; simp; omega
                    · simp [h]; omega
                  · exact Or.inr (Or.inr (Or.inl h3))
                  · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
                  · refine inr2 (inr2 (Or.inl ⟨r', h1, ?_⟩))
                    dsimp [st']; by_cases h : r' = r
                    · subst h; simp
                    · simp [h]; omega
                  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
                  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, h2, hist_getElem?_append_left h3⟩)))))
                · exact inr2 (inr2 (Or.inl ⟨r, rfl, by simp [st']⟩))
              delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                  · cases hbad
                · cases hbad
              copyUnique := fun i j r' hne hi hj => by
                rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.copyUnique i j r' hne hi' hj'
                  · cases hbad
                · cases hbad
              pendingValid := fun o ho => by
                obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
                exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
              pendingNodup := inv.pendingNodup
              pendingBalance := fun t => by
                rw [htr, List.countP_append, List.countP_append]
                simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire] using inv.pendingBalance t
              sentAccounted := fun s' d' hge => by
                rcases inv.sentAccounted s' d' hge with h | h
                · exact Or.inl h
                · exact Or.inr (routeDelivered_append h)
              delivCount := fun s' d' => by
                rw [htr, counterValue_append_single, hrd]
                simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] using inv.delivCount s' d'
              midArrivals := fun r' => by
                rw [htr, trace_arrivals_append_single]
                simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] using inv.midArrivals r'
              trailArrivals := fun r' => by
                rw [htr, trace_arrivals_append_single]
                simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] using inv.trailArrivals r'
              midCount := by
                rw [htr, counterValue_append_single]
                simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] using inv.midCount
              trailCount := by
                rw [htr, counterValue_append_single]
                simpa [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] using inv.trailCount
              rosterOk := fun w' => by
                rw [htr]
                exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
                  (fun b hb => by simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.bump?] at hb)
                  (fun c _ _ _ hw => by
                    simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire] at hw
                    obtain ⟨rfl, _⟩ := hw; simp [Counter.IsBarrier])
              midWaitExists := fun r' k d h =>
                let ⟨iw, hiw⟩ := inv.midWaitExists r' k d h; ⟨iw, hist_getElem?_append_left hiw⟩
              midRvWaitExists := fun r' h =>
                let ⟨irv, hirv⟩ := inv.midRvWaitExists r' h; ⟨irv, hist_getElem?_append_left hirv⟩
              midRelExists := fun r' h =>
                let ⟨irel, hirel⟩ := inv.midRelExists r' h; ⟨irel, hist_getElem?_append_left hirel⟩
              copyAcqExists := fun r' h => by
                by_cases hr : r' = r
                · subst hr; exact ⟨s.history.length, by simp⟩
                · have h' : 2 ≤ st.copy r' := by dsimp [st'] at h; simp only [Function.update_of_ne hr] at h; exact h
                  obtain ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h'
                  exact ⟨iacq, hist_getElem?_append_left hiacq⟩
              midWaitCausal := fun r' k d iw hiw => by
                rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
                · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                  exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1)
              midRvWaitCausal := fun r' irv hirv k d => by
                rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
                · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                  exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1)
              midRelCausal := fun r' irel hirel => by
                rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
                · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                  exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_copyAgent _ _ hbad.1)
              copyAcqCausal := fun hF r' iacq hiacq => by
                rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨rfl, hnew⟩
                · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                  exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
                · simp only [Occurrence.issued.injEq] at hnew
                  have hrEq : r' = r := rankAgent_inj hnew.1
                  subst hrEq
                  have hmidGe := hmidDoneOfFresh hF
                  obtain ⟨irel, hirel⟩ := inv.midRelExists r' hmidGe
                  exact ⟨hmidGe, irel, (List.getElem?_eq_some_iff.mp hirel).1, hist_getElem?_append_left hirel⟩
              memMarker := inv.memMarker
              memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
              memOut := fun hF d' s' i hi j hj => by
                have hiff : (3 ≤ st'.copy d') ↔ (3 ≤ st.copy d') := by
                  dsimp [st']; by_cases h : d' = r
                  · subst h; simp [hst1]
                  · simp [h]
                simp only [hiff]; exact inv.memOut hF d' s' i hi j hj
              memFrame := inv.memFrame }
    · -- 2d. `trailProxyOf r` fires `trailEvents p.W r.val [idx]`
      rw [inv.pcTrail r] at atPC
      obtain ⟨hlt2, hodd, rfl, rfl, ev, hev, rfl⟩ := proxyCursor_waiting_cases atPC
      have hlen := trailEvents_length p.W r.val
      let idx := st.trail r / 2
      change (trailEvents p.W r.val)[idx]? = some ev at hev
      have hidxLt : idx < p.W * p.W + 2 := by omega
      have hdivSucc : (st.trail r + 1) / 2 = idx + 1 := by omega
      let st' : Stages p.W := { st with trail := Function.update st.trail r (st.trail r + 1) }
      cases grp with
      | cons _ _ _ hfire hrest =>
        cases hrest
        have hpcTrail' : ∀ r' : Fin p.W,
            Function.update s.pc (trailProxyOf r) (some (.ready (.proxy (idx + 1)))) (trailProxyOf r') =
              proxyCursor (trailProxyOf r') (trailEvents p.W r'.val) (st'.trail r') := fun r' => by
          dsimp only [st']; by_cases h : r' = r
          · subst h
            rw [Function.update_self, Function.update_self]
            have heven : (st.trail r' + 1) % 2 = 0 := by omega
            unfold proxyCursor
            by_cases hlt' : st.trail r' + 1 < 2 * (trailEvents p.W r'.val).length
            · simp [hlt', heven, hdivSucc, idx]
            · have heq : st.trail r' + 1 = 2 * (trailEvents p.W r'.val).length := by omega
              have hidxEq : idx + 1 = (trailEvents p.W r'.val).length := by omega
              simp [heq, hidxEq]
          · have hne : trailProxyOf r' ≠ trailProxyOf r := fun heq => h (trailProxyOf_inj heq)
            simp only [Function.update_of_ne hne, Function.update_of_ne h]; exact inv.pcTrail r'
        have htrailEvHist' : ∀ r' : Fin p.W,
            agentEvents (trailProxyOf r') (s.history ++ [.issued (trailProxyOf r) ⟨trailProxyOf r, ev, .noValue⟩]) =
              (trailEvents p.W r'.val).take (st'.trail r' / 2) := fun r' => by
          rw [agentEvents_append, agentEvents_singleton_issued]
          dsimp only [st']
          by_cases h : r' = r
          · subst h
            rw [if_pos rfl, Function.update_self, hdivSucc, inv.trailEventsHist r',
              take_succ_eq_append _ idx ev hev]
          · have hne : trailProxyOf r ≠ trailProxyOf r' := fun heq => h (trailProxyOf_inj heq).symm
            rw [if_neg hne, List.append_nil, Function.update_of_ne h]; exact inv.trailEventsHist r'
        have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.issued (trailProxyOf r) ⟨trailProxyOf r, ev, .noValue⟩]) s' d' ↔
            RouteDelivered p s.history s' d' :=
          fun _ _ => routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)
        have htr : (Machine.mk s.mem
            (s.history ++ [.issued (trailProxyOf r) ⟨trailProxyOf r, ev, .noValue⟩])
            s.pending).trace =
            s.toMachine.trace ++ [(trailProxyOf r, ev)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        have hshapeBase : ∀ (i : Nat) (x : Occurrence), (s.history ++ [.issued (trailProxyOf r) ⟨trailProxyOf r, ev, .noValue⟩])[i]? = some x →
            (∃ a, x = .segment a ∅ ∅ ∧ roleOf p.W a ≠ none) ∨
            (∃ r' : Fin p.W, x = .segment (copyAgentOf r') (p.copyAllReads r') (p.copyAllWrites r' "output") ∧
              3 ≤ st'.copy r' ∧
              ∃ iacq < i, (s.history ++ [.issued (trailProxyOf r) ⟨trailProxyOf r, ev, .noValue⟩])[iacq]? =
                some (.issued (copyAgentOf r') ⟨copyAgentOf r', (HostBarrier.midBook r'.val).acquire, .noValue⟩)) ∨
            (∃ s' d' : Fin p.W, x = .issued (sendAgentOf s' d') ⟨sendAgentOf s' d', .initiate (sendTransfer p s' d'), .noValue⟩ ∧
              2 ≤ st'.send s' d') ∨
            (∃ r' : Fin p.W, ∃ idx' < st'.mid r' / 2, ∃ e', (midEvents p.W r'.val)[idx']? = some e' ∧
              x = .issued (midProxyOf r') ⟨midProxyOf r', e', .noValue⟩) ∨
            (∃ r' : Fin p.W, x = .issued (copyAgentOf r') ⟨copyAgentOf r', (HostBarrier.midBook r'.val).acquire, .noValue⟩ ∧
              2 ≤ st'.copy r') ∨
            (∃ r' : Fin p.W, ∃ idx' < st'.trail r' / 2, ∃ e', (trailEvents p.W r'.val)[idx']? = some e' ∧
              x = .issued (trailProxyOf r') ⟨trailProxyOf r', e', .noValue⟩) ∨
            (∃ s' d' : Fin p.W, ∃ start < i, x = .delivered (sendAgentOf s' d') (sendTransfer p s' d') start ∧
              2 ≤ st'.send s' d' ∧
              (s.history ++ [.issued (trailProxyOf r) ⟨trailProxyOf r, ev, .noValue⟩])[start]? =
                some (.issued (sendAgentOf s' d') ⟨sendAgentOf s' d', .initiate (sendTransfer p s' d'), .noValue⟩)) := by
          intro i x hx
          rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨_, rfl⟩
          · rcases inv.histShape i x hi with h1 | ⟨r', h1, h2, j, hjlt, hj⟩ | h3 |
                h4 | h5 | ⟨r', idx', hidx', e', he', hx'⟩ | ⟨s', d', start, hlt', h1, h2, h3⟩
            · exact Or.inl h1
            · exact Or.inr (Or.inl ⟨r', h1, h2, j, hjlt, hist_getElem?_append_left hj⟩)
            · exact Or.inr (Or.inr (Or.inl h3))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
            · exact inr2 (inr2 (Or.inl h5))
            · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', idx', ?_, e', he', hx'⟩)))))
              dsimp [st']; by_cases h : r' = r
              · subst h; simp; omega
              · simp [h]; exact hidx'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, h2, hist_getElem?_append_left h3⟩)))))
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, idx, by simp [st', hdivSucc], ev, hev, rfl⟩)))))
        -- 3 cases in `trailEvents`: delivery wait, arrive on `.rendezvous 3`, wait on `.rendezvous 3`
        by_cases hwait : idx < p.W * p.W
        · have hevEq : ev = .wait (.delivered (HostBarrier.sendAgent (idx / p.W) (idx % p.W))) .ge 1 (.shmem .acquire) := by
            rw [trailEvents_getElem?_wait p.W r.val idx hwait] at hev; exact Option.some.inj hev.symm
          subst hevEq
          cases hfire with
          | wait _ _ _ _ _ old hread henab =>
            refine ⟨st', ?_, workMeasure_trail_succ (by omega) (Nat.le_refl _)⟩
            have hbitSame : ∀ r' : Fin p.W, trailArrivedBit p.W (st'.trail r') = trailArrivedBit p.W (st.trail r') := fun r' => by
              dsimp [st', trailArrivedBit]; by_cases h : r' = r
              · subst h; rw [Function.update_self, hdivSucc]; split_ifs <;> omega
              · simp [h]
            refine
              { sendLe := inv.sendLe
                midLe := inv.midLe
                copyLe := inv.copyLe
                trailLe := fun r' => by
                  dsimp [st']; by_cases h : r' = r
                  · subst h; simp; omega
                  · simp [h]; exact inv.trailLe r'
                pcSend := fun s' d' => by simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_trailProxy _ _ _)]; exact inv.pcSend s' d'
                pcMid := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _)]; exact inv.pcMid r'
                pcCopy := fun r' => by simp only [Function.update_of_ne (HostBarrier.trailProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
                pcTrail := hpcTrail'
                pcOther := fun a hna => by
                  have hne : a ≠ trailProxyOf r := fun h => by rw [h, roleOf_trail] at hna; cases hna
                  simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
                midEventsHist := fun r' => by
                  rw [agentEvents_append, agentEvents_singleton_issued,
                    if_neg (HostBarrier.midProxy_ne_trailProxy _ _).symm, List.append_nil]; exact inv.midEventsHist r'
                trailEventsHist := htrailEvHist'
                histShape := hshapeBase
                delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                  rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                  · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                    · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                    · cases hbad
                  · cases hbad
                copyUnique := fun i j r' hne hi hj => by
                  rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                  · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                    · exact inv.copyUnique i j r' hne hi' hj'
                    · cases hbad
                  · cases hbad
                pendingValid := fun o ho => by
                  obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
                  exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
                pendingNodup := inv.pendingNodup
                pendingBalance := fun t => by
                  rw [htr, List.countP_append, List.countP_append]; simpa using inv.pendingBalance t
                sentAccounted := fun s' d' hge => by
                  rcases inv.sentAccounted s' d' hge with h | h
                  · exact Or.inl h
                  · exact Or.inr (routeDelivered_append h)
                delivCount := fun s' d' => by rw [htr, counterValue_append_single, hrd]; exact inv.delivCount s' d'
                midArrivals := fun r' => by rw [htr, trace_arrivals_append_single]; simpa [Event.bump?] using inv.midArrivals r'
                trailArrivals := fun r' => by
                  rw [htr, trace_arrivals_append_single, hbitSame r']; simpa [Event.bump?] using inv.trailArrivals r'
                midCount := by rw [htr, counterValue_append_single]; exact inv.midCount
                trailCount := by
                  rw [htr, counterValue_append_single, inv.trailCount]
                  exact sum_finRange_eq _ _ (fun r' => (hbitSame r').symm)
                rosterOk := fun w' => by
                  rw [htr]
                  exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
                    (fun b hb => by simp [Event.bump?] at hb)
                    (fun c _ _ _ hw => by cases hw; simp [Counter.IsBarrier])
                midWaitExists := fun r' k d h =>
                  let ⟨iw, hiw⟩ := inv.midWaitExists r' k d h; ⟨iw, hist_getElem?_append_left hiw⟩
                midRvWaitExists := fun r' h =>
                  let ⟨irv, hirv⟩ := inv.midRvWaitExists r' h; ⟨irv, hist_getElem?_append_left hirv⟩
                midRelExists := fun r' h =>
                  let ⟨irel, hirel⟩ := inv.midRelExists r' h; ⟨irel, hist_getElem?_append_left hirel⟩
                copyAcqExists := fun r' h =>
                  let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
                midWaitCausal := fun r' k d iw hiw => by
                  rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
                  · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                    exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                  · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_trailProxy _ _ hbad.1)
                midRvWaitCausal := fun r' irv hirv k d => by
                  rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
                  · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                    exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                  · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_trailProxy _ _ hbad.1)
                midRelCausal := fun r' irel hirel => by
                  rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
                  · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                    exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                  · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_trailProxy _ _ hbad.1)
                copyAcqCausal := fun hF r' iacq hiacq => by
                  rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
                  · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                    exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
                  · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.trailProxy_ne_copyAgent _ _ hbad.1.symm)
                memMarker := inv.memMarker
                memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
                memOut := inv.memOut
                memFrame := inv.memFrame }
        · by_cases harr : idx = p.W * p.W
          · -- arrive on `trailCounter = .rendezvous 3`
            have hevEq : ev = .bump ⟨trailCounter, .add, 1, .shmem .release⟩ := by
              rw [harr, trailEvents_getElem?_arrive p.W r.val] at hev; exact Option.some.inj hev.symm
            subst hevEq
            cases hfire with
            | bump _ _ old _ =>
              have hmemEq : bumpMem (launch p w).cells s.mem ⟨trailCounter, .add, 1, .shmem .release⟩ old = s.mem := rfl
              rw [hmemEq]
              refine ⟨st', ?_, workMeasure_trail_succ (by omega) (Nat.le_refl _)⟩
              have hbitUpd : ∀ r' : Fin p.W,
                  trailArrivedBit p.W (st'.trail r') =
                    Function.update (fun x => trailArrivedBit p.W (st.trail x)) r 1 r' := fun r' => by
                dsimp [st', trailArrivedBit]; by_cases h : r' = r
                · subst h; rw [Function.update_self, Function.update_self, hdivSucc]; simp [harr]
                · simp [h]
              have hbitOld : trailArrivedBit p.W (st.trail r) = 0 := by simp [trailArrivedBit]; omega
              refine
                { sendLe := inv.sendLe
                  midLe := inv.midLe
                  copyLe := inv.copyLe
                  trailLe := fun r' => by
                    dsimp [st']; by_cases h : r' = r
                    · subst h; simp; omega
                    · simp [h]; exact inv.trailLe r'
                  pcSend := fun s' d' => by simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_trailProxy _ _ _)]; exact inv.pcSend s' d'
                  pcMid := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _)]; exact inv.pcMid r'
                  pcCopy := fun r' => by simp only [Function.update_of_ne (HostBarrier.trailProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
                  pcTrail := hpcTrail'
                  pcOther := fun a hna => by
                    have hne : a ≠ trailProxyOf r := fun h => by rw [h, roleOf_trail] at hna; cases hna
                    simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
                  midEventsHist := fun r' => by
                    rw [agentEvents_append, agentEvents_singleton_issued,
                      if_neg (HostBarrier.midProxy_ne_trailProxy _ _).symm, List.append_nil]; exact inv.midEventsHist r'
                  trailEventsHist := htrailEvHist'
                  histShape := hshapeBase
                  delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                    · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                      · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                      · cases hbad
                    · cases hbad
                  copyUnique := fun i j r' hne hi hj => by
                    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                    · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                      · exact inv.copyUnique i j r' hne hi' hj'
                      · cases hbad
                    · cases hbad
                  pendingValid := fun o ho => by
                    obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
                    exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
                  pendingNodup := inv.pendingNodup
                  pendingBalance := fun t => by
                    rw [htr, List.countP_append, List.countP_append]; simpa using inv.pendingBalance t
                  sentAccounted := fun s' d' hge => by
                    rcases inv.sentAccounted s' d' hge with h | h
                    · exact Or.inl h
                    · exact Or.inr (routeDelivered_append h)
                  delivCount := fun s' d' => by
                    rw [htr, counterValue_append_single, hrd]
                    have hne : trailCounter ≠ .delivered (sendAgentOf s' d') := by simp [trailCounter, VeriTile.Dist.HostBarrier.counter]
                    simpa [Event.bump?, hne] using inv.delivCount s' d'
                  midArrivals := fun r' => by
                    rw [htr, trace_arrivals_append_single]
                    simpa [Event.bump?, midCounter_ne_trailCounter.symm] using inv.midArrivals r'
                  trailArrivals := fun r' => by
                    rw [htr, trace_arrivals_append_single, hbitUpd r', inv.trailArrivals r']
                    by_cases h : r' = r
                    · subst h; simp [Event.bump?, hbitOld]
                    · have hne : trailProxyOf r ≠ trailProxyOf r' := fun heq => h (trailProxyOf_inj heq).symm
                      simp [Event.bump?, hne, h]
                  midCount := by
                    rw [htr, counterValue_append_single]
                    simpa [Event.bump?, midCounter_ne_trailCounter.symm] using inv.midCount
                  trailCount := by
                    rw [htr, counterValue_append_single]
                    simp only [Event.bump?, ↓reduceIte, SignalOp.apply, inv.trailCount]
                    rw [sum_finRange_eq _ _ hbitUpd]
                    have hupd := sum_finRange_update (fun x => trailArrivedBit p.W (st.trail x)) r 1
                    rw [hbitOld, Nat.add_zero] at hupd
                    exact hupd.symm
                  rosterOk := fun w' => by
                    rw [htr]
                    refine rosterDiscipline_append (inv.rosterOk w') (fun c hc => ⟨?_, fun _ _ _ _ hw _ => by cases hw⟩)
                    intro b hb hbc
                    simp only [Event.bump?, Option.some.injEq] at hb
                    subst hb; subst hbc
                    refine ⟨trailRoster p.W, .shmem .release, by simp [launch, midCounter_ne_trailCounter.symm], trailRoster_nodup p.W,
                      by simp [Launch.initialCount, launch, trailCounter, VeriTile.Dist.HostBarrier.counter],
                      mem_trailRoster_iff.mpr ⟨r, rfl⟩, rfl, Or.inl ?_⟩
                    rw [inv.trailArrivals r, hbitOld]
                  midWaitExists := fun r' k d h =>
                    let ⟨iw, hiw⟩ := inv.midWaitExists r' k d h; ⟨iw, hist_getElem?_append_left hiw⟩
                  midRvWaitExists := fun r' h =>
                    let ⟨irv, hirv⟩ := inv.midRvWaitExists r' h; ⟨irv, hist_getElem?_append_left hirv⟩
                  midRelExists := fun r' h =>
                    let ⟨irel, hirel⟩ := inv.midRelExists r' h; ⟨irel, hist_getElem?_append_left hirel⟩
                  copyAcqExists := fun r' h =>
                    let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
                  midWaitCausal := fun r' k d iw hiw => by
                    rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
                    · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                      exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                    · simp [Occurrence.issued.injEq] at hbad
                  midRvWaitCausal := fun r' irv hirv k d => by
                    rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
                    · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                      exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                    · simp [Occurrence.issued.injEq] at hbad
                  midRelCausal := fun r' irel hirel => by
                    rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
                    · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                      exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                    · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_trailProxy _ _ hbad.1)
                  copyAcqCausal := fun hF r' iacq hiacq => by
                    rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
                    · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                      exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
                    · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.trailProxy_ne_copyAgent _ _ hbad.1.symm)
                  memMarker := inv.memMarker
                  memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
                  memOut := inv.memOut
                  memFrame := inv.memFrame }
          · -- wait on `trailCounter = .rendezvous 3`
            have hrv : idx = p.W * p.W + 1 := by omega
            have hevEq : ev = .wait trailCounter .ge p.W (.shmem .acquire) := by
              rw [hrv, trailEvents_getElem?_rvWait p.W r.val] at hev; exact Option.some.inj hev.symm
            subst hevEq
            cases hfire with
            | wait _ _ _ _ _ old hread henab =>
              refine ⟨st', ?_, workMeasure_trail_succ (by omega) (Nat.le_refl _)⟩
              have hbitSame : ∀ r' : Fin p.W, trailArrivedBit p.W (st'.trail r') = trailArrivedBit p.W (st.trail r') := fun r' => by
                dsimp [st', trailArrivedBit]; by_cases h : r' = r
                · subst h; rw [Function.update_self, hdivSucc]; split_ifs <;> omega
                · simp [h]
              refine
                { sendLe := inv.sendLe
                  midLe := inv.midLe
                  copyLe := inv.copyLe
                  trailLe := fun r' => by
                    dsimp [st']; by_cases h : r' = r
                    · subst h; simp; omega
                    · simp [h]; exact inv.trailLe r'
                  pcSend := fun s' d' => by simp only [Function.update_of_ne (HostBarrier.sendAgent_ne_trailProxy _ _ _)]; exact inv.pcSend s' d'
                  pcMid := fun r' => by simp only [Function.update_of_ne (HostBarrier.midProxy_ne_trailProxy _ _)]; exact inv.pcMid r'
                  pcCopy := fun r' => by simp only [Function.update_of_ne (HostBarrier.trailProxy_ne_copyAgent _ _).symm]; exact inv.pcCopy r'
                  pcTrail := hpcTrail'
                  pcOther := fun a hna => by
                    have hne : a ≠ trailProxyOf r := fun h => by rw [h, roleOf_trail] at hna; cases hna
                    simp only [Function.update_of_ne hne]; exact inv.pcOther a hna
                  midEventsHist := fun r' => by
                    rw [agentEvents_append, agentEvents_singleton_issued,
                      if_neg (HostBarrier.midProxy_ne_trailProxy _ _).symm, List.append_nil]; exact inv.midEventsHist r'
                  trailEventsHist := htrailEvHist'
                  histShape := hshapeBase
                  delivUnique := fun i j s' d' st₁ st₂ hi hj => by
                    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                    · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                      · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
                      · cases hbad
                    · cases hbad
                  copyUnique := fun i j r' hne hi hj => by
                    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                    · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                      · exact inv.copyUnique i j r' hne hi' hj'
                      · cases hbad
                    · cases hbad
                  pendingValid := fun o ho => by
                    obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o ho
                    exact ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, by rw [hrd]; exact h7⟩
                  pendingNodup := inv.pendingNodup
                  pendingBalance := fun t => by
                    rw [htr, List.countP_append, List.countP_append]; simpa using inv.pendingBalance t
                  sentAccounted := fun s' d' hge => by
                    rcases inv.sentAccounted s' d' hge with h | h
                    · exact Or.inl h
                    · exact Or.inr (routeDelivered_append h)
                  delivCount := fun s' d' => by rw [htr, counterValue_append_single, hrd]; exact inv.delivCount s' d'
                  midArrivals := fun r' => by rw [htr, trace_arrivals_append_single]; simpa [Event.bump?] using inv.midArrivals r'
                  trailArrivals := fun r' => by
                    rw [htr, trace_arrivals_append_single, hbitSame r']; simpa [Event.bump?] using inv.trailArrivals r'
                  midCount := by rw [htr, counterValue_append_single]; exact inv.midCount
                  trailCount := by
                    rw [htr, counterValue_append_single, inv.trailCount]
                    exact sum_finRange_eq _ _ (fun r' => (hbitSame r').symm)
                  rosterOk := fun w' => by
                    rw [htr]
                    refine rosterDiscipline_append (inv.rosterOk w') (fun c hc => ⟨fun _ hb _ => by simp [Event.bump?] at hb, ?_⟩)
                    intro cmp n m' members hw hros
                    cases hw
                    simp only [launch, midCounter_ne_trailCounter.symm, ↓reduceIte, Option.some.injEq] at hros
                    subst hros
                    have harr1 : Trace.arrivals s.toMachine.trace (trailProxyOf r) trailCounter = 1 := by
                      rw [inv.trailArrivals r]; simp [trailArrivedBit]; omega
                    exact ⟨mem_trailRoster_iff.mpr ⟨r, rfl⟩, rfl, by rw [harr1]; omega, by rw [harr1, trailRoster_length]; omega⟩
                  midWaitExists := fun r' k d h =>
                    let ⟨iw, hiw⟩ := inv.midWaitExists r' k d h; ⟨iw, hist_getElem?_append_left hiw⟩
                  midRvWaitExists := fun r' h =>
                    let ⟨irv, hirv⟩ := inv.midRvWaitExists r' h; ⟨irv, hist_getElem?_append_left hirv⟩
                  midRelExists := fun r' h =>
                    let ⟨irel, hirel⟩ := inv.midRelExists r' h; ⟨irel, hist_getElem?_append_left hirel⟩
                  copyAcqExists := fun r' h =>
                    let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
                  midWaitCausal := fun r' k d iw hiw => by
                    rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
                    · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
                      exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
                    · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_trailProxy _ _ hbad.1)
                  midRvWaitCausal := fun r' irv hirv k d => by
                    rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
                    · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
                      exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
                    · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_trailProxy _ _ hbad.1)
                  midRelCausal := fun r' irel hirel => by
                    rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
                    · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
                      exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
                    · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.midProxy_ne_trailProxy _ _ hbad.1)
                  copyAcqCausal := fun hF r' iacq hiacq => by
                    rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
                    · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
                      exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
                    · simp [Occurrence.issued.injEq] at hbad; exact False.elim (HostBarrier.trailProxy_ne_copyAgent _ _ hbad.1.symm)
                  memMarker := inv.memMarker
                  memRecv := fun hF s' d' k hk => by rw [hrd]; exact inv.memRecv hF s' d' k hk
                  memOut := inv.memOut
                  memFrame := inv.memFrame }
    · rw [inv.pcOther a hnone] at atPC; cases atPC
  | @deliver pre post o b old os completion cnt ord ds acc free =>
    have hoMem : o ∈ s.pending := by rw [os]; exact List.mem_append_right _ List.mem_cons_self
    obtain ⟨s₀, d₀, hown, htrO, hvals, hstartLt, hstartAt, hsendGe2, hnotDeliv⟩ := inv.pendingValid o hoMem
    have hbEq : b = ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩ := by
      rw [htrO] at completion; simp [sendTransfer] at completion; exact completion.symm
    subst hbEq
    have hpendLen : (pre ++ post).length < s.pending.length := by rw [os]; simp
    refine ⟨st, ?_, by unfold workMeasure; dsimp only; omega⟩
    have hoEq : o = ⟨sendAgentOf s₀ d₀, sendTransfer p s₀ d₀, o.start, none⟩ := by
      cases o; simp only at hown htrO hvals; subst hown; subst htrO; subst hvals; rfl
    have htr : (Machine.mk (deliverMemory w s.toMachine o ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩ old)
        (s.history ++ [.delivered o.owner o.transfer o.start])
        (pre ++ post)).trace =
        s.toMachine.trace ++ [(sendAgentOf s₀ d₀, .complete (sendTransfer p s₀ d₀))] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?, hown, htrO]
    have hrd : ∀ s' d', RouteDelivered p (s.history ++ [.delivered o.owner o.transfer o.start]) s' d' ↔
        (s' = s₀ ∧ d' = d₀) ∨ RouteDelivered p s.history s' d' := fun s' d' => by
      constructor
      · rintro ⟨i, start, hi⟩
        rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hnew⟩
        · exact Or.inr ⟨i, start, hi'⟩
        · rw [hown, htrO] at hnew
          simp only [Occurrence.delivered.injEq] at hnew
          obtain ⟨hs, hd⟩ := sendAgentOf_inj hnew.1
          exact Or.inl ⟨hs, hd⟩
      · rintro (⟨rfl, rfl⟩ | h)
        · exact ⟨s.history.length, o.start, by simp [hown, htrO]⟩
        · exact routeDelivered_append h
    have hndPend : (pre ++ post).map (·.transfer) |>.Nodup := by
      have hnd := inv.pendingNodup
      rw [os, List.map_append, List.map_cons] at hnd
      exact hnd.sublist (by simp)
    refine
      { sendLe := inv.sendLe
        midLe := inv.midLe
        copyLe := inv.copyLe
        trailLe := inv.trailLe
        pcSend := inv.pcSend
        pcMid := inv.pcMid
        pcCopy := inv.pcCopy
        pcTrail := inv.pcTrail
        pcOther := inv.pcOther
        midEventsHist := fun r => by
          rw [agentEvents_append, agentEvents_singleton_delivered, List.append_nil]; exact inv.midEventsHist r
        trailEventsHist := fun r => by
          rw [agentEvents_append, agentEvents_singleton_delivered, List.append_nil]; exact inv.trailEventsHist r
        histShape := fun i x hx => by
          rcases hist_getElem?_append_cases hx with ⟨_, hi⟩ | ⟨rfl, rfl⟩
          · rcases inv.histShape i x hi with h1 | ⟨r', h1, h2, j, hjlt, hj⟩ | h3 |
                h4 | h5 | h6 | ⟨s', d', start, hlt', h1, h2, h3⟩
            · exact Or.inl h1
            · exact Or.inr (Or.inl ⟨r', h1, h2, j, hjlt, hist_getElem?_append_left hj⟩)
            · exact Or.inr (Or.inr (Or.inl h3))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
            · exact inr2 (inr2 (Or.inl h5))
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨s', d', start, hlt', h1, h2, hist_getElem?_append_left h3⟩)))))
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
              ⟨s₀, d₀, o.start, hstartLt, by rw [hown, htrO], hsendGe2, hist_getElem?_append_left hstartAt⟩)))))
        delivUnique := fun i j s' d' st₁ st₂ hi hj => by
          rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, hnewI⟩
          · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, hnewJ⟩
            · exact inv.delivUnique i j s' d' st₁ st₂ hi' hj'
            · rw [hown, htrO] at hnewJ; simp only [Occurrence.delivered.injEq] at hnewJ
              obtain ⟨rfl, rfl⟩ := sendAgentOf_inj hnewJ.1.symm
              exact False.elim (hnotDeliv ⟨i, st₁, hi'⟩)
          · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · rw [hown, htrO] at hnewI; simp only [Occurrence.delivered.injEq] at hnewI
              obtain ⟨rfl, rfl⟩ := sendAgentOf_inj hnewI.1.symm
              exact False.elim (hnotDeliv ⟨j, st₂, hj'⟩)
            · rfl
        copyUnique := fun i j r' hne hi hj => by
          rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
          · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · exact inv.copyUnique i j r' hne hi' hj'
            · cases hbad
          · cases hbad
        pendingValid := fun o' ho' => by
          have ho'Mem : o' ∈ s.pending := by
            rw [os]; rcases List.mem_append.mp ho' with h | h
            · exact List.mem_append_left _ h
            · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
          obtain ⟨s', d', h1, h2, h3, h4, h5, h6, h7⟩ := inv.pendingValid o' ho'Mem
          refine ⟨s', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, ?_⟩
          rw [hrd]
          rintro (⟨rfl, rfl⟩ | hdel)
          · have hnd := inv.pendingNodup
            rw [os, List.map_append, List.map_cons, List.nodup_append] at hnd
            have hmemMap : sendTransfer p s' d' ∈ (pre ++ post).map (·.transfer) :=
              List.mem_map.mpr ⟨o', ho', h2⟩
            rw [List.map_append, List.mem_append] at hmemMap
            rcases hmemMap with hmPre | hmPost
            · exact hnd.2.2 _ hmPre _ List.mem_cons_self htrO.symm
            · exact (List.nodup_cons.mp hnd.2.1).1 (htrO ▸ hmPost)
          · exact h7 hdel
        pendingNodup := hndPend
        pendingBalance := fun t => by
          have htr' : ∀ mem' : DistState, (Machine.mk mem'
              (s.history ++ [.delivered o.owner o.transfer o.start])
              (pre ++ post)).trace =
              s.toMachine.trace ++ [(sendAgentOf s₀ d₀, .complete (sendTransfer p s₀ d₀))] := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, hown, htrO]
          dsimp only [Config.toMachine]
          rw [htr' _, List.countP_append, List.countP_append, List.countP_append]
          have hbal := inv.pendingBalance t
          rw [os, List.countP_append, List.countP_cons] at hbal
          by_cases ht : sendTransfer p s₀ d₀ = t
          · simp [ht, htrO] at hbal ⊢; omega
          · simp [ht, htrO] at hbal ⊢; omega
        sentAccounted := fun s' d' hge => by
          by_cases hpair : s' = s₀ ∧ d' = d₀
          · obtain ⟨rfl, rfl⟩ := hpair
            exact Or.inr ((hrd s' d').mpr (Or.inl ⟨rfl, rfl⟩))
          · rcases inv.sentAccounted s' d' hge with ⟨o', ho', h1, h2⟩ | hdel
            · rw [os, List.mem_append, List.mem_cons] at ho'
              rcases ho' with hpre | rfl | hpost
              · exact Or.inl ⟨o', List.mem_append_left _ hpre, h1, h2⟩
              · rw [hown] at h1; exact False.elim (hpair (sendAgentOf_inj h1.symm))
              · exact Or.inl ⟨o', List.mem_append_right _ hpost, h1, h2⟩
            · exact Or.inr (routeDelivered_append hdel)
        delivCount := fun s' d' => by
          change Counter.value (fun _ => 0) (Machine.mk (deliverMemory w s.toMachine o ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩ old)
              (s.history ++ [.delivered o.owner o.transfer o.start])
              (pre ++ post)).trace _ = _
          rw [htr, counterValue_append_single, hrd]
          simp only [Event.bump?, sendTransfer]
          by_cases hpair : s' = s₀ ∧ d' = d₀
          · obtain ⟨rfl, rfl⟩ := hpair
            simp [inv.delivCount s' d', hnotDeliv, SignalOp.apply]
          · have hne : Counter.delivered (sendAgentOf s₀ d₀) ≠ Counter.delivered (sendAgentOf s' d') := by
              intro h; simp only [Counter.delivered.injEq] at h
              exact hpair (let ⟨hs, hd⟩ := sendAgentOf_inj h; ⟨hs.symm, hd.symm⟩)
            simp [hne, hpair, inv.delivCount s' d']
        midArrivals := fun r => by
          change Trace.arrivals (Machine.mk (deliverMemory w s.toMachine o ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩ old)
              (s.history ++ [.delivered o.owner o.transfer o.start])
              (pre ++ post)).trace _ _ = _
          rw [htr, trace_arrivals_append_single]
          simpa [Event.bump?, sendTransfer, midCounter, VeriTile.Dist.HostBarrier.counter] using inv.midArrivals r
        trailArrivals := fun r => by
          change Trace.arrivals (Machine.mk (deliverMemory w s.toMachine o ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩ old)
              (s.history ++ [.delivered o.owner o.transfer o.start])
              (pre ++ post)).trace _ _ = _
          rw [htr, trace_arrivals_append_single]
          simpa [Event.bump?, sendTransfer, trailCounter, VeriTile.Dist.HostBarrier.counter] using inv.trailArrivals r
        midCount := by
          change Counter.value (fun _ => 0) (Machine.mk (deliverMemory w s.toMachine o ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩ old)
              (s.history ++ [.delivered o.owner o.transfer o.start])
              (pre ++ post)).trace _ = _
          rw [htr, counterValue_append_single]
          simpa [Event.bump?, sendTransfer, midCounter, VeriTile.Dist.HostBarrier.counter] using inv.midCount
        trailCount := by
          change Counter.value (fun _ => 0) (Machine.mk (deliverMemory w s.toMachine o ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩ old)
              (s.history ++ [.delivered o.owner o.transfer o.start])
              (pre ++ post)).trace _ = _
          rw [htr, counterValue_append_single]
          simpa [Event.bump?, sendTransfer, trailCounter, VeriTile.Dist.HostBarrier.counter] using inv.trailCount
        rosterOk := fun w' => by
          change RosterDiscipline (launch p w') (Machine.mk (deliverMemory w s.toMachine o ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩ old)
              (s.history ++ [.delivered o.owner o.transfer o.start])
              (pre ++ post)).trace
          rw [htr]
          exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
            (fun b' hb => by simp [Event.bump?, sendTransfer] at hb; subst hb; simp [Counter.IsBarrier])
            (fun _ _ _ _ hw => by cases hw)
        midWaitExists := fun r' k d h =>
          let ⟨iw, hiw⟩ := inv.midWaitExists r' k d h; ⟨iw, hist_getElem?_append_left hiw⟩
        midRvWaitExists := fun r' h =>
          let ⟨irv, hirv⟩ := inv.midRvWaitExists r' h; ⟨irv, hist_getElem?_append_left hirv⟩
        midRelExists := fun r' h =>
          let ⟨irel, hirel⟩ := inv.midRelExists r' h; ⟨irel, hist_getElem?_append_left hirel⟩
        copyAcqExists := fun r' h =>
          let ⟨iacq, hiacq⟩ := inv.copyAcqExists r' h; ⟨iacq, hist_getElem?_append_left hiacq⟩
        midWaitCausal := fun r' k d iw hiw => by
          rcases hist_getElem?_append_cases hiw with ⟨_, hiw'⟩ | ⟨_, hbad⟩
          · obtain ⟨idel, start, hlt', hdel⟩ := inv.midWaitCausal r' k d iw hiw'
            exact ⟨idel, start, hlt', hist_getElem?_append_left hdel⟩
          · cases hbad
        midRvWaitCausal := fun r' irv hirv k d => by
          rcases hist_getElem?_append_cases hirv with ⟨_, hirv'⟩ | ⟨_, hbad⟩
          · obtain ⟨iw, hlt', hiw⟩ := inv.midRvWaitCausal r' irv hirv' k d
            exact ⟨iw, hlt', hist_getElem?_append_left hiw⟩
          · cases hbad
        midRelCausal := fun r' irel hirel => by
          rcases hist_getElem?_append_cases hirel with ⟨_, hirel'⟩ | ⟨_, hbad⟩
          · obtain ⟨irv, hlt', hirv⟩ := inv.midRelCausal r' irel hirel'
            exact ⟨irv, hlt', hist_getElem?_append_left hirv⟩
          · cases hbad
        copyAcqCausal := fun hF r' iacq hiacq => by
          rcases hist_getElem?_append_cases hiacq with ⟨_, hiacq'⟩ | ⟨_, hbad⟩
          · obtain ⟨hmid, irel, hlt', hirel⟩ := inv.copyAcqCausal hF r' iacq hiacq'
            exact ⟨hmid, irel, hlt', hist_getElem?_append_left hirel⟩
          · cases hbad
        memMarker := fun hF r' => by
          change (deliverMemory w s.toMachine o _ old).cell _ = _
          rw [hoEq, deliverMemory_sendTransfer_frame p w s.toMachine s₀ d₀ o.start old (fun _ _ heq => by
            have := congrArg Addr.region heq; simp [HostBarrier.midMarker, Params.recvCell, recvAddr] at this)]
          exact inv.memMarker hF r'
        memRecv := fun hF s' d' k hk => by
          change (deliverMemory w s.toMachine o _ old).cell _ = _
          rw [hrd, hoEq]
          by_cases hpair : s' = s₀ ∧ d' = d₀
          · obtain ⟨rfl, rfl⟩ := hpair
            rw [if_pos (Or.inl ⟨rfl, rfl⟩), deliverMemory_sendTransfer_hit p cap width w s.toMachine s' d' o.start old hk,
              inv_mem_send inv hF s' d' k]
          · rw [deliverMemory_sendTransfer_frame p w s.toMachine s₀ d₀ o.start old (fun k' hk' heq => by
              obtain ⟨rfl, rfl, _⟩ := p.recvCell_disjoint cap width hk hk' heq
              exact hpair ⟨rfl, rfl⟩)]
            simp only [hpair, false_or]
            exact inv.memRecv hF s' d' k hk
        memOut := fun hF d' s' i hi j hj => by
          change (deliverMemory w s.toMachine o _ old).cell _ = _
          rw [hoEq, deliverMemory_sendTransfer_frame p w s.toMachine s₀ d₀ o.start old (fun _ _ heq => by
            have := congrArg Addr.region heq; simp [outAddr, Params.recvCell, recvAddr] at this)]
          exact inv.memOut hF d' s' i hi j hj
        memFrame := fun hF q hq1 hq2 hq3 => by
          change (deliverMemory w s.toMachine o _ old).cell q = _
          rw [hoEq, deliverMemory_sendTransfer_frame p w s.toMachine s₀ d₀ o.start old (hq1 s₀ d₀)]
          exact inv.memFrame hF q hq1 hq2 hq3 }

private theorem inv_of_run {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (run : Run (launch p w) ((launch p w).initial init) sched f) :
    ∃ st, StateInv p init st f := by
  have go : ∀ {s t : Config PC} {cs : Schedule}, Run (launch p w) s cs t →
      ∀ st, StateInv p init st s → ∃ st', StateInv p init st' t := by
    intro s t cs r
    induction r with
    | nil => intro st inv; exact ⟨st, inv⟩
    | cons hst _ ih =>
      intro st inv
      obtain ⟨st₁, inv₁, _⟩ := inv_step cap width inv hst
      exact ih st₁ inv₁
  exact go run (initStages p.W) (inv_initial p w init)

/-! ## 1. `SoundLaunch` (M2 `RosterDiscipline` on both `.rendezvous 1` and `.rendezvous 3`) -/

theorem sound (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) :
    SoundLaunch (launch p w) where
  localNext a pc σ τ _ _ := by
    rcases roleOf_cases (W := p.W) a with ⟨s, d, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | hnone
    · rw [launch_program_send]; cases pc <;> rfl
    · rw [launch_program_mid]; cases pc <;> rfl
    · rw [launch_program_copy]; cases pc <;> rfl
    · rw [launch_program_trail]; cases pc <;> rfl
    · rw [launch_program_dummy_of_role p w hnone]; rfl
  footprints a pc := by
    rcases roleOf_cases (W := p.W) a with ⟨s, d, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | hnone
    · rw [launch_program_send]; exact idleSeg_footprintSound _
    · rw [launch_program_mid]; exact idleSeg_footprintSound _
    · rw [launch_program_copy]
      cases pc with
      | copyAll => exact p.copyAllSeg_footprintSound width r plainRegion_output
      | _ => exact idleSeg_footprintSound _
    · rw [launch_program_trail]; exact idleSeg_footprintSound _
    · rw [launch_program_dummy_of_role p w hnone]; exact idleSeg_footprintSound _
  pidLength a c hsome hcta := by
    rcases roleOf_cases (W := p.W) a with ⟨s, d, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | hnone
    · simp [sendAgentOf, HostBarrier.sendAgent, Agent.cta?] at hcta; subst hcta; rfl
    · simp [midProxyOf, HostBarrier.midProxy, Agent.cta?] at hcta; subst hcta; rfl
    · simp [copyAgentOf, HostBarrier.copyAgent, Agent.cta?] at hcta; subst hcta; rfl
    · simp [trailProxyOf, HostBarrier.trailProxy, Agent.cta?] at hcta; subst hcta; rfl
    · rw [launch_start_none_of_role p w hnone] at hsome; cases hsome
  groups a pc σ h t k heq := by
    rcases roleOf_cases (W := p.W) a with ⟨s, d, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | hnone
    · rw [launch_program_send] at heq
      cases pc <;> simp [sendProgram] at heq
      obtain ⟨rfl, rfl, _⟩ := heq
      exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
    · rw [launch_program_mid] at heq
      cases pc with
      | proxy i =>
        simp only [proxyProgram] at heq
        cases hg : (midEvents p.W r.val)[i]? with
        | none => rw [hg] at heq; cases heq
        | some e =>
          rw [hg] at heq; cases heq
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
      | _ => simp [proxyProgram] at heq
    · rw [launch_program_copy] at heq
      cases pc <;> simp [copyProgram] at heq
      obtain ⟨rfl, rfl, _⟩ := heq
      exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
    · rw [launch_program_trail] at heq
      cases pc with
      | proxy i =>
        simp only [proxyProgram] at heq
        cases hg : (trailEvents p.W r.val)[i]? with
        | none => rw [hg] at heq; cases heq
        | some e =>
          rw [hg] at heq; cases heq
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; rfl⟩
      | _ => simp [proxyProgram] at heq
    · rw [launch_program_dummy_of_role p w hnone] at heq; simp [dummyProgram] at heq
  nestedPath init sched f run x hx y hy a hpx hpy := by
    obtain ⟨st, inv⟩ := inv_of_run cap width run
    have hown : ∀ o ∈ f.history, ∀ b, o.program? = some b → o.owner = b := by
      intro o ho b hpb
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
      rcases inv.histShape i _ (List.getElem?_eq_getElem hi) with
        ⟨_, heq, _⟩ | ⟨_, heq, _, _⟩ | ⟨_, _, heq, _⟩ | ⟨_, _, _, _, _, heq⟩ |
        ⟨_, heq, _⟩ | ⟨_, _, _, _, _, heq⟩ | ⟨_, _, _, _, heq, _, _⟩
      all_goals rw [heq] at hpb ⊢; simp [Occurrence.program?, Occurrence.owner] at hpb ⊢; try exact hpb
    rw [hown x hx a hpx, hown y hy a hpy]
    exact Or.inl (by cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?])
  uniqueThreadPath init sched f run x hx y hy c g t hox _ _ _ _ _ := by
    obtain ⟨st, inv⟩ := inv_of_run cap width run
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    rcases inv.histShape i _ (List.getElem?_eq_getElem hi) with
      ⟨a, heq, hne⟩ | ⟨_, heq, _, _⟩ | ⟨_, _, heq, _⟩ | ⟨_, _, _, _, _, heq⟩ |
      ⟨_, heq, _⟩ | ⟨_, _, _, _, _, heq⟩ | ⟨_, _, _, _, heq, _, _⟩
    all_goals rw [heq] at hox; simp [Occurrence.owner] at hox
    · rcases roleOf_cases (W := p.W) a with ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | hbad
      all_goals try simp [sendAgentOf, midProxyOf, copyAgentOf, trailProxyOf,
        HostBarrier.sendAgent, HostBarrier.midProxy, HostBarrier.trailProxy, HostBarrier.copyAgent] at hox
      exact False.elim (hne hbad)
    · simp [copyAgentOf, HostBarrier.copyAgent] at hox
    · simp [sendAgentOf, HostBarrier.sendAgent] at hox
    · simp [midProxyOf, HostBarrier.midProxy] at hox
    · simp [copyAgentOf, HostBarrier.copyAgent] at hox
    · simp [trailProxyOf, HostBarrier.trailProxy] at hox
    · simp [sendAgentOf, HostBarrier.sendAgent] at hox
  rosters init sched f run := by
    obtain ⟨st, inv⟩ := inv_of_run cap width run
    exact inv.rosterOk w

/-! ## 2. Signed §5.9 `Call.RunAdmitted` for BOTH `D1:184` (`midProxy`) and `D1:204` (`trailProxy`) -/

private theorem next_agentEvent {h : History} {i : Nat} {a : Agent} {e : Emission}
    (atI : h[i]? = some (.issued a e)) :
    (agentEvents a h)[(agentEvents a (h.take i)).length]? = some e.event := by
  obtain ⟨lt, hi⟩ := List.getElem?_eq_some_iff.mp atI
  have eqn := List.take_append_drop i h
  rw [List.drop_eq_getElem_cons lt, hi] at eqn
  conv_lhs => arg 1; rw [← eqn]
  simp [agentEvents]

private theorem isBarrierBump_eq (x : Agent × Event) :
    (match x.2.bump?.map (·.counter) with
     | some (Counter.phase ..) | some (Counter.rendezvous ..) => Bool.true
     | _ => Bool.false) =
    (match x.2.bump?.map (·.counter) with
     | some (Counter.phase ..) | some (Counter.rendezvous ..) => Bool.true
     | _ => Bool.false) := rfl

private def isBarrierEvent (e : Event) : Bool :=
  match e.bump?.map (·.counter) with
  | some (Counter.phase ..) | some (Counter.rendezvous ..) => Bool.true
  | _ => Bool.false

private theorem barrierArrivals_eq_agentEvents_countP {p : Params} {init : DistState}
    {st : Stages p.W} {f : Config PC} (inv : StateInv p init st f)
    {a : Agent} (hnoDeliv : ∀ s' d' : Fin p.W, a ≠ sendAgentOf s' d') :
    barrierArrivals a f.history = (agentEvents a f.history).countP isBarrierEvent := by
  have hown : ∀ o ∈ f.history,
      (∀ b t st', o = .delivered b t st' → b ≠ a) ∧
      (∀ b x, o = .issued b x → x.actor = b) := by
    intro o ho
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
    rcases inv.histShape i _ (List.getElem?_eq_getElem hi) with
      ⟨_, heq, _⟩ | ⟨_, heq, _, _⟩ | ⟨s', d', heq, _⟩ | ⟨r', _, _, _, _, heq⟩ |
      ⟨r', heq, _⟩ | ⟨r', _, _, _, _, heq⟩ | ⟨s', d', _, _, heq, _, _⟩
    · rw [heq]; exact ⟨(fun _ _ _ h => by cases h), (fun _ _ h => by cases h)⟩
    · rw [heq]; exact ⟨(fun _ _ _ h => by cases h), (fun _ _ h => by cases h)⟩
    · rw [heq]; exact ⟨(fun _ _ _ h => by cases h), (fun _ _ h => by cases h; rfl)⟩
    · rw [heq]; exact ⟨(fun _ _ _ h => by cases h), (fun _ _ h => by cases h; rfl)⟩
    · rw [heq]; exact ⟨(fun _ _ _ h => by cases h), (fun _ _ h => by cases h; rfl)⟩
    · rw [heq]; exact ⟨(fun _ _ _ h => by cases h), (fun _ _ h => by cases h; rfl)⟩
    · rw [heq]; exact ⟨(fun _ _ _ h => by cases h; exact (hnoDeliv s' d').symm), (fun _ _ h => by cases h)⟩
  suffices ∀ (xs : History),
      (∀ o ∈ xs, (∀ b t st', o = .delivered b t st' → b ≠ a) ∧ (∀ b x, o = .issued b x → x.actor = b)) →
      barrierArrivals a xs = (agentEvents a xs).countP isBarrierEvent from
    this f.history hown
  intro xs hxs
  induction xs with
  | nil => rfl
  | cons o os ih =>
    have hhead := hxs o List.mem_cons_self
    have htail := ih (fun o' ho' => hxs o' (List.mem_cons_of_mem _ ho'))
    cases o with
    | segment b R W =>
      simpa [barrierArrivals, agentEvents, Occurrence.event?] using htail
    | delivered b t st' =>
      have hne : b ≠ a := hhead.1 b t st' rfl
      simpa [barrierArrivals, agentEvents, Occurrence.event?, hne] using htail
    | issued b x =>
      have hact : x.actor = b := hhead.2 b x rfl
      by_cases hba : b = a
      · subst hba
        unfold barrierArrivals agentEvents at htail ⊢
        simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons, hact, ↓reduceIte,
          decide_true, Bool.true_and] at htail ⊢
        rw [htail]
        rfl
      · unfold barrierArrivals agentEvents at htail ⊢
        simp only [List.filterMap_cons, Occurrence.event?, List.countP_cons, hact, hba, ↓reduceIte,
          decide_false, Bool.false_and] at htail ⊢
        simpa using htail

private theorem countP_allDeliveryWaits_isBarrier (W : Nat) :
    (HostBarrier.allDeliveryWaits W).countP isBarrierEvent = 0 := by
  apply List.countP_eq_zero.mpr
  intro e he
  unfold HostBarrier.allDeliveryWaits at he
  obtain ⟨k, _, hk⟩ := List.mem_flatMap.mp he
  obtain ⟨d, _, rfl⟩ := List.mem_map.mp hk
  simp [isBarrierEvent, Event.bump?]

private theorem countP_midEvents_isBarrier (W r : Nat) :
    (midEvents W r).countP isBarrierEvent = 1 := by
  rw [midEvents_eq, List.countP_append, countP_allDeliveryWaits_isBarrier]
  simp [isBarrierEvent, Event.bump?, midCounter, VeriTile.Dist.HostBarrier.counter,
    HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release]

private theorem countP_trailEvents_isBarrier (W r : Nat) :
    (trailEvents W r).countP isBarrierEvent = 1 := by
  rw [trailEvents_eq, List.countP_append, countP_allDeliveryWaits_isBarrier]
  simp [isBarrierEvent, Event.bump?, trailCounter, VeriTile.Dist.HostBarrier.counter]

private theorem inv_runsPlanFirst_of_prefix {p : Params} {init : DistState}
    {st : Stages p.W} {f : Config PC} (inv : StateInv p init st f)
    {b : VeriTile.Dist.HostBarrier.Call} {plan extra : List Event}
    (hpre : agentEvents b.proxy f.history <+: plan ++ extra)
    (hnoCopy : ∀ r : Fin p.W, b.proxy ≠ copyAgentOf r) :
    b.RunsPlanFirst plan f.history := by
  have hown : ∀ (i : Nat) (a : Agent) (e : Emission),
      f.history[i]? = some (.issued a e) → e.actor = a := by
    intro i a e hi
    rcases inv.histShape i _ hi with ⟨_, hbad, _⟩ | ⟨_, hbad, _, _⟩ | ⟨_, _, heq, _⟩ |
        ⟨_, _, _, _, _, heq⟩ | ⟨_, heq, _⟩ | ⟨_, _, _, _, _, heq⟩ | ⟨_, _, _, _, hbad, _, _⟩
    all_goals try cases hbad
    all_goals simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, rfl⟩ := heq; rfl
  constructor
  · intro i a e hi hact
    exact (hown i a e hi).symm.trans hact
  · intro i x hi hprog hbound
    cases x with
    | delivered _ _ _ => trivial
    | segment a R W =>
      simp only [Occurrence.program?, Option.some.injEq] at hprog
      subst hprog
      rcases inv.histShape i _ hi with ⟨_, heq, _⟩ | ⟨r', heq, _, _⟩ |
          ⟨_, _, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨_, _, _, _, hbad, _, _⟩
      all_goals try cases hbad
      · simp only [Occurrence.segment.injEq] at heq; exact ⟨heq.2.1, heq.2.2⟩
      · simp only [Occurrence.segment.injEq] at heq; exact False.elim (hnoCopy r' heq.1)
    | issued a e =>
      simp only [Occurrence.program?, Option.some.injEq] at hprog
      subst hprog
      refine ⟨hown i b.proxy e hi, ?_⟩
      have hnext := next_agentEvent hi
      obtain ⟨more, heqn⟩ := hpre
      have hlt : (agentEvents b.proxy (f.history.take i)).length < (agentEvents b.proxy f.history).length :=
        (List.getElem?_eq_some_iff.mp hnext).1
      calc
        plan[(agentEvents b.proxy (f.history.take i)).length]?
          = (plan ++ extra)[(agentEvents b.proxy (f.history.take i)).length]? :=
              (List.getElem?_append_left (by omega)).symm
        _ = (agentEvents b.proxy f.history ++ more)[(agentEvents b.proxy (f.history.take i)).length]? := by
              rw [← heqn]
        _ = (agentEvents b.proxy f.history)[(agentEvents b.proxy (f.history.take i)).length]? :=
              List.getElem?_append_left hlt
        _ = some e.event := hnext

/-- Signed §5.9 `Call.RunAdmitted` for the mid-call barrier (`D1:184`, `midProxy`) on EVERY
reachable history of `SingleCall.launch` at `reach = .ownRank` (arbitrary `init`). -/
theorem mid_run_admitted (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) {sched f}
    (run : Run (launch p w) ((launch p w).initial init) sched f) (r : Fin p.W) :
    (HostBarrier.midCall r.val 0).RunAdmitted (HostBarrier.midTeam p.W 0)
      (HostBarrier.d1Issued p.W) HostBarrier.midRound (launch p w) f.history := by
  obtain ⟨st, inv⟩ := inv_of_run cap width run
  refine ⟨HostBarrier.midTeam_admitted p.W r.val r.isLt, ?_, rfl, by simp [launch, midCounter, midRoster], ?_⟩
  · intro k hk
    obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hk
    let rf : Fin p.W := ⟨r', List.mem_range.mp hr'⟩
    have hpre : agentEvents (midProxyOf rf) f.history <+:
        (HostBarrier.midCall rf.val 0).plan (HostBarrier.midTeam p.W 0) (HostBarrier.d1Issued p.W) HostBarrier.midRound ++
          [(HostBarrier.midBook rf.val).release] := by
      rw [inv.midEventsHist rf]
      exact List.take_prefix _ _
    exact inv_runsPlanFirst_of_prefix inv hpre (fun r'' => HostBarrier.midProxy_ne_copyAgent _ _)
  · intro k hk
    obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hk
    let rf : Fin p.W := ⟨r', List.mem_range.mp hr'⟩
    change barrierArrivals (midProxyOf rf) f.history ≤ 1
    rw [barrierArrivals_eq_agentEvents_countP inv (fun s' d' => (HostBarrier.sendAgent_ne_midProxy _ _ _).symm)]
    rw [inv.midEventsHist rf]
    have hle := List.IsPrefix.countP_le (p := isBarrierEvent) (List.take_prefix (st.mid rf / 2) (midEvents p.W rf.val))
    rw [countP_midEvents_isBarrier] at hle
    exact hle

/-- Signed §5.9 `Call.RunAdmitted` for the trailing barrier (`D1:204`, `trailProxy`, distinct
from `midProxy`) on EVERY reachable history of `SingleCall.launch` at `reach = .ownRank`
(arbitrary `init`). -/
theorem trail_run_admitted (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) {sched f}
    (run : Run (launch p w) ((launch p w).initial init) sched f) (r : Fin p.W) :
    (HostBarrier.trailCall r.val 0).RunAdmitted (HostBarrier.trailTeam p.W 0)
      (HostBarrier.d1Issued p.W) HostBarrier.trailRound (launch p w) f.history := by
  obtain ⟨st, inv⟩ := inv_of_run cap width run
  refine ⟨HostBarrier.trailTeam_admitted p.W r.val r.isLt, ?_, rfl,
    by simp [launch, trailCounter, midCounter, HostBarrier.trailRound, HostBarrier.midRound,
         VeriTile.Dist.HostBarrier.counter, trailRoster], ?_⟩
  · intro k hk
    obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hk
    let rf : Fin p.W := ⟨r', List.mem_range.mp hr'⟩
    have hpre : agentEvents (trailProxyOf rf) f.history <+:
        (HostBarrier.trailCall rf.val 0).plan (HostBarrier.trailTeam p.W 0) (HostBarrier.d1Issued p.W) HostBarrier.trailRound ++ [] := by
      rw [List.append_nil, inv.trailEventsHist rf]
      exact List.take_prefix _ _
    exact inv_runsPlanFirst_of_prefix inv hpre (fun r'' => HostBarrier.trailProxy_ne_copyAgent _ _)
  · intro k hk
    obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hk
    let rf : Fin p.W := ⟨r', List.mem_range.mp hr'⟩
    change barrierArrivals (trailProxyOf rf) f.history ≤ 1
    rw [barrierArrivals_eq_agentEvents_countP inv (fun s' d' => (HostBarrier.sendAgent_ne_trailProxy _ _ _).symm)]
    rw [inv.trailEventsHist rf]
    have hle := List.IsPrefix.countP_le (p := isBarrierEvent) (List.take_prefix (st.trail rf / 2) (trailEvents p.W rf.val))
    rw [countP_trailEvents_isBarrier] at hle
    exact hle

/-! ## 3. All-schedules `DRF` at `reach = .ownRank` (zero new `CountingEdge`s; B3(b) via `sourceCompletion`) -/

private theorem inv_onlyAdds_midMarker {p : Params} {init : DistState}
    {st : Stages p.W} {f : Config PC} (inv : StateInv p init st f) (d : Fin p.W) :
    ∀ x ∈ f.history, x.onlyAddsTo (.word (HostBarrier.midMarker d.val)) := by
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
  rcases inv.histShape i _ (List.getElem?_eq_getElem hi) with
    ⟨_, heq, _⟩ | ⟨r', heq, _, _⟩ | ⟨_, _, heq, _⟩ | ⟨r', idx, _, e, he, heq⟩ |
    ⟨r', heq, _⟩ | ⟨r', idx, _, e, he, heq⟩ | ⟨s', d', _, _, heq, _, _⟩
  all_goals rw [heq]
  · intro q hq; cases hq; simp
  · intro q hq; cases hq; rintro ⟨_, _, _, _, _, heq'⟩
    have := congrArg Addr.region heq'; simp [HostBarrier.midMarker, regAddr] at this
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo]
  · simp only [Occurrence.onlyAddsTo]
    have hlen := midEvents_length p.W r'.val
    have hidxLt : idx < p.W * p.W + 3 := by
      have := (List.getElem?_eq_some_iff.mp he).1; omega
    by_cases hw : idx < p.W * p.W
    · rw [midEvents_getElem?_wait p.W r'.val idx hw] at he; cases he; simp [Event.onlyAddsTo]
    · by_cases ha : idx = p.W * p.W
      · rw [ha, midEvents_getElem?_arrive p.W r'.val] at he; cases he
        simp [Event.onlyAddsTo, midCounter, VeriTile.Dist.HostBarrier.counter]
      · by_cases hrv : idx = p.W * p.W + 1
        · rw [hrv, midEvents_getElem?_rvWait p.W r'.val] at he; cases he; simp [Event.onlyAddsTo]
        · have hr : idx = p.W * p.W + 2 := by omega
          rw [hr, midEvents_getElem?_release p.W r'.val] at he; cases he
          simp [Event.onlyAddsTo, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release]
  · simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire]
  · simp only [Occurrence.onlyAddsTo]
    have hlen := trailEvents_length p.W r'.val
    have hidxLt : idx < p.W * p.W + 2 := by
      have := (List.getElem?_eq_some_iff.mp he).1; omega
    by_cases hw : idx < p.W * p.W
    · rw [trailEvents_getElem?_wait p.W r'.val idx hw] at he; cases he; simp [Event.onlyAddsTo]
    · by_cases ha : idx = p.W * p.W
      · rw [ha, trailEvents_getElem?_arrive p.W r'.val] at he; cases he
        simp [Event.onlyAddsTo, trailCounter, VeriTile.Dist.HostBarrier.counter]
      · have hrv : idx = p.W * p.W + 1 := by omega
        rw [hrv, trailEvents_getElem?_rvWait p.W r'.val] at he; cases he; simp [Event.onlyAddsTo]
  · simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo]
    refine ⟨(fun b hb hbc => by
      simp [sendTransfer] at hb; subst hb; cases hbc),
      (fun q hq hbad => by
      cases hbad; simp [sendTransfer, List.mem_map] at hq
      obtain ⟨_, _, heq'⟩ := hq
      have := congrArg Addr.region heq'; simp [Params.recvCell, recvAddr, HostBarrier.midMarker] at this)⟩

private theorem inv_readsFrom_delivered {p : Params} {init : DistState}
    {st : Stages p.W} {f : Config PC} (inv : StateInv p init st f)
    {s' d' : Fin p.W} {idel iw start : Nat} (hlt : idel < iw)
    (hdel : f.history[idel]? = some (.delivered (sendAgentOf s' d') (sendTransfer p s' d') start)) :
    ReadsFrom f.history idel iw (.delivered (sendAgentOf s' d')) := by
  refine ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩
  intro k x hik hkw hkx ae hae b hb hbc
  exfalso
  rcases inv.histShape k x hkx with
    ⟨_, rfl, _⟩ | ⟨_, rfl, _, _⟩ | ⟨_, _, rfl, _⟩ | ⟨r', idx, _, e, he, rfl⟩ |
    ⟨_, rfl, _⟩ | ⟨r', idx, _, e, he, rfl⟩ | ⟨s₂, d₂, st₂, _, rfl, _, _⟩
  · simp [Occurrence.event?] at hae
  · simp [Occurrence.event?] at hae
  · simp [Occurrence.event?] at hae; subst hae; simp [Event.bump?] at hb
  · simp [Occurrence.event?] at hae; subst hae
    have hlen := midEvents_length p.W r'.val
    have hidxLt : idx < p.W * p.W + 3 := by
      have := (List.getElem?_eq_some_iff.mp he).1; omega
    by_cases hw : idx < p.W * p.W
    · rw [midEvents_getElem?_wait p.W r'.val idx hw] at he; cases he; simp [Event.bump?] at hb
    · by_cases ha : idx = p.W * p.W
      · rw [ha, midEvents_getElem?_arrive p.W r'.val] at he; cases he
        simp [Event.bump?] at hb; subst hb; simp [midCounter, VeriTile.Dist.HostBarrier.counter] at hbc
      · by_cases hrv : idx = p.W * p.W + 1
        · rw [hrv, midEvents_getElem?_rvWait p.W r'.val] at he; cases he; simp [Event.bump?] at hb
        · have hr : idx = p.W * p.W + 2 := by omega
          rw [hr, midEvents_getElem?_release p.W r'.val] at he; cases he
          simp [Event.bump?, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release] at hb
          subst hb; cases hbc
  · simp [Occurrence.event?] at hae; subst hae
    simp [Event.bump?, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire] at hb
  · simp [Occurrence.event?] at hae; subst hae
    have hlen := trailEvents_length p.W r'.val
    have hidxLt : idx < p.W * p.W + 2 := by
      have := (List.getElem?_eq_some_iff.mp he).1; omega
    by_cases hw : idx < p.W * p.W
    · rw [trailEvents_getElem?_wait p.W r'.val idx hw] at he; cases he; simp [Event.bump?] at hb
    · by_cases ha : idx = p.W * p.W
      · rw [ha, trailEvents_getElem?_arrive p.W r'.val] at he; cases he
        simp [Event.bump?] at hb; subst hb; simp [trailCounter, VeriTile.Dist.HostBarrier.counter] at hbc
      · have hrv : idx = p.W * p.W + 1 := by omega
        rw [hrv, trailEvents_getElem?_rvWait p.W r'.val] at he; cases he; simp [Event.bump?] at hb
  · simp [Occurrence.event?] at hae; subst hae
    simp [Event.bump?, sendTransfer] at hb; subst hb
    simp only [Counter.delivered.injEq] at hbc
    obtain ⟨rfl, rfl⟩ := sendAgentOf_inj hbc
    have heq := inv.delivUnique idel k s₂ d₂ start st₂ hdel hkx
    omega

/-- Complete 4-hop happens-before chain from delivery of `sendTransfer p s d` to `copyAllSeg d`
on any cell `q` of rank `d`, at `reach = .ownRank`:
1. `idel → iw`: signed `SyncEdge.hb_of_readsFrom` on `.delivered (sendAgentOf s d)` (zero `CountingEdge`s);
2. `iw → irv`: PO on `midProxyOf d`;
3. `irv → iacq`: allowlisted B3(b) `CurrentStreamOrder.sourceCompletion` on `midMarker d`
   (guarded by `Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse d.val)`);
4. `iacq → icopy`: PO on `copyAgentOf d`. -/
private theorem delivery_hb_copyAll {p : Params} {w : CellWrites} {init : DistState}
    (hFresh : FreshMidMarkers p.W init)
    (hOrder : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val))
    {sched : Schedule} {f : Config PC} {st : Stages p.W}
    (run : Run (launch p w) ((launch p w).initial init) sched f)
    (inv : StateInv p init st f)
    {s d : Fin p.W} {idel icopy start : Nat} {q : Addr}
    (hqSpace : q.space = .global d.val)
    (hqRead : (p.copyAllReads d).Nonempty)
    (hdel : f.history[idel]? = some (.delivered (sendAgentOf s d) (sendTransfer p s d) start))
    (hcopy : f.history[icopy]? = some (.segment (copyAgentOf d) (p.copyAllReads d) (p.copyAllWrites d "output"))) :
    idel < icopy ∧ HB (launch p w) f.history q idel icopy := by
  -- Extract `iacq < icopy` from `histShape` on `hcopy`
  have ⟨iacq, hiacqLt, hiacq⟩ : ∃ iacq < icopy,
      f.history[iacq]? = some (.issued (copyAgentOf d) ⟨copyAgentOf d, (HostBarrier.midBook d.val).acquire, .noValue⟩) := by
    rcases inv.histShape icopy _ hcopy with ⟨_, hbad, _⟩ | ⟨r', heq, _, iacq, hlt, hiacq⟩ |
        ⟨_, _, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, _, hbad⟩ | ⟨_, _, _, _, hbad, _, _⟩
    all_goals try cases hbad
    · simp only [Occurrence.segment.injEq] at hbad
      exact False.elim (hqRead.ne_empty hbad.2.1)
    · simp only [Occurrence.segment.injEq] at heq
      have hrEq : r' = d := rankAgent_inj heq.1.symm
      subst hrEq
      exact ⟨iacq, hlt, hiacq⟩
  obtain ⟨_, irel, hirelLt, hirel⟩ := inv.copyAcqCausal hFresh d iacq hiacq
  obtain ⟨irv, hirvLt, hirv⟩ := inv.midRelCausal d irel hirel
  obtain ⟨iw, hiwLt, hiw⟩ := inv.midRvWaitCausal d irv hirv s d
  obtain ⟨idel', start', hidel'Lt, hdel'⟩ := inv.midWaitCausal d s d iw hiw
  have heqId : idel = idel' := inv.delivUnique idel idel' s d start start' hdel hdel'
  subst heqId
  refine ⟨by omega, ?_⟩
  -- Hop 1: `idel → iw` via `SyncEdge.hb_of_readsFrom` (zero `CountingEdge`s; `.ownRank`)
  have h1 : HB (launch p w) f.history q idel iw := by
    refine SyncEdge.hb_of_readsFrom
      (rel := (sendAgentOf s d, .complete (sendTransfer p s d)))
      (acq := (midProxyOf d, .wait (.delivered (sendAgentOf s d)) .ge 1 (.shmem .acquire)))
      (c := .delivered (sendAgentOf s d)) (m := .shmem .release) ?_ ?_ ?_ ?_ ?_
    · refine ⟨.delivered (sendAgentOf s d), .shmem .release, .shmem .acquire, ?_, rfl, ?_⟩
      · simp [Event.releaseOf?, sendTransfer]
      · exact ⟨rfl, rfl, Or.inr hqSpace⟩
    · simp [hdel, Occurrence.event?]
    · simp [hiw, Occurrence.event?]
    · simp [Event.releaseOf?, sendTransfer]
    · exact inv_readsFrom_delivered inv hidel'Lt hdel
  -- Hop 2: `iw → irv` via PO on `midProxyOf d`
  have h2 : HB (launch p w) f.history q iw irv :=
    .single ⟨_, _, hiw, hirv, hiwLt, Or.inl ⟨midProxyOf d, rfl, rfl⟩⟩
  -- Hop 3: `irv → iacq` via allowlisted B3(b) `CurrentStreamOrder.sourceCompletion`
  let g : CurrentStreamOrder.GuardedHistory (launch p w) (HostBarrier.midStreamUse d.val)
      (HostBarrier.midBook d.val) ((HostBarrier.midBook d.val).plan (HostBarrier.midStreamUse d.val)) f iacq :=
    { source := HostBarrier.midMarker_plan d.val {x | x.region ≠ "D1.mid.stream"} (by simp [HostBarrier.midMarker]) (hOrder d)
      initial := init
      schedule := sched
      run := run
      initialZero := hFresh d
      completionAt := fun _ => irv
      releaseAt := fun _ => irel
      beforeRelease := fun entry hentry => by
        simp [CurrentStreamOrder.Bookkeeping.plan, HostBarrier.midBook] at hentry; exact hirvLt
      atCompletion := fun entry hentry => by
        simp [CurrentStreamOrder.Bookkeeping.plan, HostBarrier.midBook] at hentry
        obtain ⟨rfl, _⟩ := hentry
        exact ⟨_, hirv, rfl⟩
      beforeWait := fun entry hentry => by
        simp [CurrentStreamOrder.Bookkeeping.plan, HostBarrier.midBook] at hentry; exact hirelLt
      atRelease := fun entry hentry => by
        simp [CurrentStreamOrder.Bookkeeping.plan, HostBarrier.midBook] at hentry
        obtain ⟨rfl, rfl⟩ := hentry
        exact hirel
      atWait := hiacq }
  have h3 : HB (launch p w) f.history q irv iacq :=
    CurrentStreamOrder.sourceCompletion (HostBarrier.midStreamUse d.val) (HostBarrier.midBook d.val) _ g
      (fun x hx => inv_onlyAdds_midMarker inv d x (List.mem_of_mem_take hx))
      q (midProxyOf d) (List.mem_singleton_self _)
  -- Hop 4: `iacq → icopy` via PO on `copyAgentOf d`
  have h4 : HB (launch p w) f.history q iacq icopy :=
    .single ⟨_, _, hiacq, hcopy, hiacqLt, Or.inl ⟨copyAgentOf d, rfl, rfl⟩⟩
  exact ((h1.trans h2).trans h3).trans h4

/-- Classification of every memory-accessing occurrence in a reachable `SingleCall` history. -/
private theorem classify_access {p : Params} {init : DistState}
    {st : Stages p.W} {f : Config PC} (inv : StateInv p init st f)
    {i : Nat} {x : Occurrence} {q : Addr} {k : AccessKind} {m : Mode}
    (hi : f.history[i]? = some x) (hacc : x.access q k m) :
    -- Case 1: `copyAllSeg d` reading `recv_buf` or writing `output`
    (∃ d : Fin p.W, x = .segment (copyAgentOf d) (p.copyAllReads d) (p.copyAllWrites d "output") ∧
      ((k = .load ∧ m = .plain ∧ q ∈ p.copyAllReads d) ∨
       (k = .store ∧ m = .plain ∧ q ∈ p.copyAllWrites d "output"))) ∨
    -- Case 2: `midProxy d` releasing `midMarker d`
    (∃ d : Fin p.W, x = .issued (midProxyOf d) ⟨midProxyOf d, (HostBarrier.midBook d.val).release, .noValue⟩ ∧
      q = HostBarrier.midMarker d.val ∧ k = .update ∧ m = .atomic .gpu .release) ∨
    -- Case 3: `copyAgent d` acquiring `midMarker d`
    (∃ d : Fin p.W, x = .issued (copyAgentOf d) ⟨copyAgentOf d, (HostBarrier.midBook d.val).acquire, .noValue⟩ ∧
      q = HostBarrier.midMarker d.val ∧ k = .load ∧ m = .atomic .gpu .acquire) ∨
    -- Case 4: `sendTransfer s d` delivery loading `send_buf` or storing `recv_buf`
    (∃ s d : Fin p.W, ∃ start, x = .delivered (sendAgentOf s d) (sendTransfer p s d) start ∧
      ((k = .store ∧ m = .plain ∧ ∃ idx < p.count s d * p.H, q = p.recvCell s d idx) ∨
       (k = .load ∧ m = .plain ∧ ∃ idx < p.count s d * p.H, q = p.sendCell s d idx))) := by
  rcases inv.histShape i x hi with
    ⟨_, rfl, _⟩ | ⟨d, rfl, _, _⟩ | ⟨s', d', rfl, _⟩ | ⟨d, idx, _, e, he, rfl⟩ |
    ⟨d, rfl, _⟩ | ⟨d, idx, _, e, he, rfl⟩ | ⟨s', d', start, _, rfl, _, _⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · exact Or.inl ⟨d, rfl, Or.inl ⟨rfl, rfl, hacc⟩⟩
    · exact Or.inl ⟨d, rfl, Or.inr ⟨rfl, rfl, hacc⟩⟩
  · simp [Occurrence.access, Event.accesses, sendTransfer] at hacc
  · have hlen := midEvents_length p.W d.val
    have hidxLt : idx < p.W * p.W + 3 := by have := (List.getElem?_eq_some_iff.mp he).1; omega
    by_cases hw : idx < p.W * p.W
    · rw [midEvents_getElem?_wait p.W d.val idx hw] at he; cases he
      simp [Occurrence.access, Event.accesses] at hacc
    · by_cases ha : idx = p.W * p.W
      · rw [ha, midEvents_getElem?_arrive p.W d.val] at he; cases he
        simp [Occurrence.access, Event.accesses, Bump.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at hacc
      · by_cases hrv : idx = p.W * p.W + 1
        · rw [hrv, midEvents_getElem?_rvWait p.W d.val] at he; cases he
          simp [Occurrence.access, Event.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at hacc
        · have hr : idx = p.W * p.W + 2 := by omega
          rw [hr, midEvents_getElem?_release p.W d.val] at he; cases he
          simp only [Occurrence.access, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release,
            Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
          obtain ⟨rfl, rfl, rfl⟩ := hacc
          exact Or.inr (Or.inl ⟨d, rfl, rfl, rfl, rfl⟩)
  · simp only [Occurrence.access, HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire,
      Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inl ⟨d, rfl, rfl, rfl, rfl⟩))
  · have hlen := trailEvents_length p.W d.val
    have hidxLt : idx < p.W * p.W + 2 := by have := (List.getElem?_eq_some_iff.mp he).1; omega
    by_cases hw : idx < p.W * p.W
    · rw [trailEvents_getElem?_wait p.W d.val idx hw] at he; cases he
      simp [Occurrence.access, Event.accesses] at hacc
    · by_cases ha : idx = p.W * p.W
      · rw [ha, trailEvents_getElem?_arrive p.W d.val] at he; cases he
        simp [Occurrence.access, Event.accesses, Bump.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at hacc
      · have hrv : idx = p.W * p.W + 1 := by omega
        rw [hrv, trailEvents_getElem?_rvWait p.W d.val] at he; cases he
        simp [Occurrence.access, Event.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at hacc
  · simp only [Occurrence.access, Event.accesses, sendTransfer, List.mem_append, List.mem_map,
      List.mem_range, Option.map_some, Option.getD_some, Bump.accesses, List.not_mem_nil, or_false] at hacc
    rcases hacc with (⟨_, ⟨idx, hidx, rfl⟩, heq⟩ | hsrc)
    · simp only [Prod.mk.injEq] at heq
      obtain ⟨rfl, rfl, rfl⟩ := heq
      exact Or.inr (Or.inr (Or.inr ⟨s', d', start, rfl, Or.inl ⟨rfl, rfl, idx, hidx, rfl⟩⟩))
    · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
      obtain ⟨_, ⟨idx, hidx, rfl⟩, heq⟩ := hsrc
      simp only [Prod.mk.injEq] at heq
      obtain ⟨rfl, rfl, rfl⟩ := heq
      exact Or.inr (Or.inr (Or.inr ⟨s', d', start, rfl, Or.inr ⟨rfl, rfl, idx, hidx, rfl⟩⟩))

/-- All-schedules `DRF` at `reach = .ownRank` (zero new `CountingEdge`s; B3(b) handoff via
allowlisted `CurrentStreamOrder.sourceCompletion`, reporting `same_rank_current_stream_order`). -/
theorem drf (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshMidMarkers p.W init)
    (hOrder : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    DRF (launch p w) init := by
  intro sched f run race
  obtain ⟨st, inv⟩ := inv_of_run cap width run
  obtain ⟨i, j, x, y, q, k, k', m, m', hlt, hi, hj, hax, hay, hwr, hnotAt, hnotHB⟩ := race
  rcases classify_access inv hi hax with
    ⟨d₁, rfl, ⟨rfl, rfl, hq1⟩ | ⟨rfl, rfl, hq1⟩⟩ |
    ⟨d₁, rfl, rfl, rfl, rfl⟩ |
    ⟨d₁, rfl, rfl, rfl, rfl⟩ |
    ⟨s₁, d₁, st₁, rfl, ⟨rfl, rfl, idx₁, hidx₁, rfl⟩ | ⟨rfl, rfl, idx₁, hidx₁, rfl⟩⟩
  · -- x: copyAll read of `recv_buf` on `d₁`; so y must write `q ∈ recv_buf`!
    obtain ⟨s', r', hr', col', hcol', rfl⟩ := hq1
    rcases classify_access inv hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, st₂, rfl, ⟨rfl, rfl, idx₂, hidx₂, heq⟩ | ⟨rfl, rfl, _, _, _⟩⟩
    · rcases hwr with h | h <;> cases h
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [recvAddr, regAddr] at this
    · have := congrArg Addr.region heq; simp [recvAddr, HostBarrier.midMarker] at this
    · rcases hwr with h | h <;> cases h
    · -- `copyAll(d₁)` at `i` < `delivery(s₂, d₂)` at `j`: impossible because delivery < copyAll!
      have hcellEq : recvAddr d₁ ((s'.val * p.M + r') * p.H + col') = p.recvCell s' d₁ (r' * p.H + col') := by
        simp only [Params.recvCell, recvAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
      have hk1 : r' * p.H + col' < p.count s' d₁ * p.H :=
        lt_of_lt_of_le (show r' * p.H + col' < (r' + 1) * p.H by rw [Nat.succ_mul]; omega)
          (Nat.mul_le_mul_right p.H hr')
      rw [hcellEq] at heq
      obtain ⟨rfl, rfl, _⟩ := p.recvCell_disjoint cap width hk1 hidx₂ heq
      have ⟨hltRev, _⟩ := delivery_hb_copyAll hFresh hOrder run inv (q := p.recvCell s' d₁ idx₂) rfl ⟨_, ⟨s', r', hr', col', hcol', rfl⟩⟩ hj hi
      omega
    · rcases hwr with h | h <;> cases h
  · -- x: copyAll write to `"output"` on `d₁`
    obtain ⟨s', r', hr', col', hcol', rfl⟩ := hq1
    rcases classify_access inv hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, hq2⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, st₂, rfl, ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩⟩
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [regAddr, recvAddr] at this
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      have hne : (p.copyAllWrites d₁ "output").Nonempty := ⟨_, ⟨s', r', hr', col', hcol', rfl⟩⟩
      have hij := inv.copyUnique i j d₁ hne hi hj
      omega
    · have := congrArg Addr.region heq; simp [regAddr, HostBarrier.midMarker] at this
    · have := congrArg Addr.region heq; simp [regAddr, HostBarrier.midMarker] at this
    · have := congrArg Addr.region heq; simp [regAddr, Params.recvCell, recvAddr] at this
    · have := congrArg Addr.region heq; simp [regAddr, Params.sendCell, sendAddr] at this
  · -- x: `midProxy d₁` atomic GPU release on `midMarker d₁`
    rcases classify_access inv hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, hq2⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, st₂, rfl, ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩⟩
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [HostBarrier.midMarker, recvAddr] at this
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [HostBarrier.midMarker, regAddr] at this
    · have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, midProxyOf, HostBarrier.midProxy, Agent.rankOf])
    · have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, midProxyOf, HostBarrier.midProxy, copyAgentOf, HostBarrier.copyAgent, Agent.rankOf])
    · have := congrArg Addr.region heq; simp [HostBarrier.midMarker, Params.recvCell, recvAddr] at this
    · have := congrArg Addr.region heq; simp [HostBarrier.midMarker, Params.sendCell, sendAddr] at this
  · -- x: `copyAgent d₁` atomic GPU acquire on `midMarker d₁`
    rcases classify_access inv hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, hq2⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, st₂, rfl, ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, heq⟩⟩
    · rcases hwr with h | h <;> cases h
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [HostBarrier.midMarker, regAddr] at this
    · have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, midProxyOf, HostBarrier.midProxy, copyAgentOf, HostBarrier.copyAgent, Agent.rankOf])
    · rcases hwr with h | h <;> cases h
    · have := congrArg Addr.region heq; simp [HostBarrier.midMarker, Params.recvCell, recvAddr] at this
    · rcases hwr with h | h <;> cases h
  · -- x: `sendTransfer s₁ d₁` delivery store to `recvCell s₁ d₁ idx₁`
    rcases classify_access inv hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, hq2⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, st₂, rfl, ⟨rfl, rfl, idx₂, hidx₂, heq⟩ | ⟨rfl, rfl, _, _, heq⟩⟩
    · -- y: `copyAllSeg d₂` reading `recv_buf`! Ordered by 4-hop HB chain!
      have hneCopy : (p.copyAllReads d₂).Nonempty := ⟨_, hq2⟩
      obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have hdEq : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space heq))
      subst hdEq
      have ⟨_, hhb⟩ := delivery_hb_copyAll hFresh hOrder run inv (q := p.recvCell s₁ d₁ idx₁) rfl hneCopy hi hj
      exact hnotHB hhb
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [Params.recvCell, recvAddr, regAddr] at this
    · have := congrArg Addr.region heq; simp [Params.recvCell, recvAddr, HostBarrier.midMarker] at this
    · have := congrArg Addr.region heq; simp [Params.recvCell, recvAddr, HostBarrier.midMarker] at this
    · obtain ⟨rfl, rfl, _⟩ := p.recvCell_disjoint cap width hidx₁ hidx₂ heq
      have hij := inv.delivUnique i j s₁ d₁ st₁ st₂ hi hj
      omega
    · have := congrArg Addr.region heq; simp [Params.recvCell, Params.sendCell, recvAddr, sendAddr] at this
  · -- x: `sendTransfer s₁ d₁` delivery load of `sendCell s₁ d₁ idx₁`
    rcases classify_access inv hj hay with
      ⟨d₂, rfl, ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, hq2⟩⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨d₂, rfl, heq, rfl, rfl⟩ |
      ⟨s₂, d₂, st₂, rfl, ⟨rfl, rfl, _, _, heq⟩ | ⟨rfl, rfl, _, _, _⟩⟩
    · rcases hwr with h | h <;> cases h
    · obtain ⟨_, _, _, _, _, heq⟩ := hq2
      have := congrArg Addr.region heq; simp [Params.sendCell, sendAddr, regAddr] at this
    · have := congrArg Addr.region heq; simp [Params.sendCell, sendAddr, HostBarrier.midMarker] at this
    · rcases hwr with h | h <;> cases h
    · have := congrArg Addr.region heq; simp [Params.sendCell, Params.recvCell, sendAddr, recvAddr] at this
    · rcases hwr with h | h <;> cases h

/-! ## 4. Fault freedom (`¬ Fault`) -/

private theorem no_pendingFence {p : Params} {init : DistState}
    {st : Stages p.W} {f : Config PC} (inv : StateInv p init st f)
    {x : Emission} (hnoSend : ∀ s' d' : Fin p.W, x.actor ≠ sendAgentOf s' d') :
    ¬ PendingFence f.toMachine x := by
  rintro (⟨o, ho, _, _, _, _, _, hnbi, _⟩ | ⟨_, o, ho, hown, _⟩)
  · obtain ⟨s', d', _, htr, _⟩ := inv.pendingValid o ho
    rw [htr] at hnbi; cases hnbi
  · obtain ⟨s', d', hown', _⟩ := inv.pendingValid o ho
    exact hnoSend s' d' (hown.symm.trans hown')

theorem no_fault (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshMidMarkers p.W init)
    {sched : Schedule} {f : Config PC}
    (run : Run (launch p w) ((launch p w).initial init) sched f) :
    ¬ Fault (launch p w) f := by
  obtain ⟨st, inv⟩ := inv_of_run cap width run
  rintro (⟨a, cur, hpc, hnoStep, hcond⟩ | ⟨o, ho, hpf⟩)
  · rcases roleOf_cases (W := p.W) a with ⟨s₀, d₀, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | hnone
    · -- `sendAgentOf s₀ d₀`
      have hpc0 := hpc
      rw [inv.pcSend s₀ d₀] at hpc
      unfold sendCursor at hpc
      split_ifs at hpc with h0 h1 h2
      · cases hpc
        exact hnoStep ⟨_, step.segment (pc := .send) (seg := idleSeg (sendAgentOf s₀ d₀)) (mem := f.mem)
          hpc0 (by rw [launch_program_send]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
      · cases hpc
        exact hnoStep ⟨_, step.fire hpc0
          (fun x hx => by simp at hx; subst hx; rfl)
          (.cons (fun _ _ _ h => by simp [Event.accesses, sendTransfer] at h)
                 (fun _ _ _ h => by simp [Event.accesses, sendTransfer] at h)
                 (by rintro (⟨o', ho', _, _, _, _, _, hnbi, _⟩ | ⟨⟨_, _, hbad⟩, _⟩)
                     · obtain ⟨_, _, _, htr, _⟩ := inv.pendingValid o' ho'; rw [htr] at hnbi; cases hnbi
                     · cases hbad)
                 (.initiate (sendAgentOf s₀ d₀) (sendTransfer p s₀ d₀) (sendTransfer_lengths p s₀ d₀)) (.nil _))⟩
      · cases hpc
        exact hnoStep ⟨_, step.segment (pc := .done) (seg := idleSeg (sendAgentOf s₀ d₀)) (mem := f.mem)
          hpc0 (by rw [launch_program_send]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
    · -- `midProxyOf r`
      have hpc0 := hpc
      rw [inv.pcMid r] at hpc
      cases cur with
      | ready pc =>
        exact hnoStep ⟨_, step.segment (pc := pc) (seg := idleSeg (midProxyOf r)) (mem := f.mem)
          hpc0 (by rw [launch_program_mid]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
      | waiting em tail k =>
        obtain ⟨hlt2, hodd, rfl, rfl, ev, hev, rfl⟩ := proxyCursor_waiting_cases hpc
        have hlen := midEvents_length p.W r.val
        let idx := st.mid r / 2
        change (midEvents p.W r.val)[idx]? = some ev at hev
        have hown : ∀ x ∈ ([⟨midProxyOf r, ev, .noValue⟩] : List Emission), x.actor.within (midProxyOf r) := by
          intro x hx; simp at hx; subst hx; rfl
        have hnpf : ¬ PendingFence f.toMachine ⟨midProxyOf r, ev, .noValue⟩ :=
          no_pendingFence inv (fun s' d' => (HostBarrier.sendAgent_ne_midProxy _ _ _).symm)
        by_cases hw : idx < p.W * p.W
        · rw [midEvents_getElem?_wait p.W r.val idx hw] at hev; cases hev
          let c := Counter.delivered (HostBarrier.sendAgent (idx / p.W) (idx % p.W))
          let curVal := Counter.value (fun _ => 0) f.toMachine.trace c
          by_cases hge : 1 ≤ curVal
          · exact hnoStep ⟨_, step.fire hpc0 hown
              (.cons (fun _ _ _ h => by simp [Event.accesses] at h)
                     (fun _ _ _ h => by simp [Event.accesses] at h) hnpf
                     (.wait (midProxyOf r) c .ge 1 (.shmem .acquire) curVal rfl hge) (.nil _))⟩
          · exact hcond ⟨hown, [], ⟨midProxyOf r, .wait c .ge 1 (.shmem .acquire), .noValue⟩, [],
              f.toMachine, [], rfl, .nil _,
              fun _ _ _ h => by simp [Event.accesses] at h,
              fun _ _ _ h => by simp [Event.accesses] at h,
              Or.inr ⟨c, .ge, 1, .shmem .acquire, curVal, rfl, rfl, rfl, hge⟩⟩
        · by_cases ha : idx = p.W * p.W
          · rw [ha, midEvents_getElem?_arrive p.W r.val] at hev; cases hev
            exact hnoStep ⟨_, step.fire hpc0 hown
              (.cons (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h)
                     (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h) hnpf
                     (.bump (midProxyOf r) _ (Counter.value (fun _ => 0) f.toMachine.trace midCounter) (fun _ => rfl)) (.nil _))⟩
          · by_cases hrv : idx = p.W * p.W + 1
            · rw [hrv, midEvents_getElem?_rvWait p.W r.val] at hev; cases hev
              let curVal := Counter.value (fun _ => 0) f.toMachine.trace midCounter
              by_cases hge : p.W ≤ curVal
              · exact hnoStep ⟨_, step.fire hpc0 hown
                  (.cons (fun _ _ _ h => by simp [Event.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h)
                         (fun _ _ _ h => by simp [Event.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h) hnpf
                         (.wait (midProxyOf r) midCounter .ge p.W (.shmem .acquire) curVal rfl hge) (.nil _))⟩
              · exact hcond ⟨hown, [], ⟨midProxyOf r, .wait midCounter .ge p.W (.shmem .acquire), .noValue⟩, [],
                  f.toMachine, [], rfl, .nil _,
                  fun _ _ _ h => by simp [Event.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h,
                  fun _ _ _ h => by simp [Event.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h,
                  Or.inr ⟨midCounter, .ge, p.W, .shmem .acquire, curVal, rfl, rfl, rfl, hge⟩⟩
            · have hr : idx = p.W * p.W + 2 := by omega
              rw [hr, midEvents_getElem?_release p.W r.val] at hev; cases hev
              have hread0 : f.toMachine.count? (launch p w).initialCount (.word (HostBarrier.midMarker r.val)) = some 0 := by
                simp only [Machine.count?]; rw [inv.memMarker hFresh r, if_neg (by omega)]; exact hFresh r
              exact hnoStep ⟨_, step.fire hpc0 hown
                (.cons (fun _ _ _ h => by
                          simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
                          obtain ⟨_, rfl, _⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
                       (fun _ _ _ h => by
                          simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
                          obtain ⟨_, rfl, _⟩ := h
                          exact inv_not_inFlight_nonRecv inv (by simp [HostBarrier.midMarker]))
                       hnpf
                       (.bump (midProxyOf r) _ 0 (fun _ => hread0)) (.nil _))⟩
    · -- `copyAgentOf r`
      have hpc0 := hpc
      rw [inv.pcCopy r] at hpc
      unfold copyCursor at hpc
      split_ifs at hpc with h0 h1 h2
      · cases hpc
        exact hnoStep ⟨_, step.segment (pc := .copyAcquire) (seg := idleSeg (copyAgentOf r)) (mem := f.mem)
          hpc0 (by rw [launch_program_copy]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
      · cases hpc
        have hown : ∀ x ∈ ([⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩] : List Emission), x.actor.within (copyAgentOf r) := by
          intro x hx; simp at hx; subst hx; rfl
        have hacc : (HostBarrier.midBook r.val).acquire.AccessibleBy isSymm (copyAgentOf r) := by
          intro _ _ _ h; simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨_, rfl, _⟩ := h; exact ⟨trivial, Or.inl rfl⟩
        have hfree : ∀ k q m, (k, q, m) ∈ (HostBarrier.midBook r.val).acquire.accesses → ¬ InFlight f.toMachine.trace q := by
          intro _ _ _ h; simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
          obtain ⟨_, rfl, _⟩ := h; exact inv_not_inFlight_nonRecv inv (by simp [HostBarrier.midMarker])
        by_cases hmid : p.W * p.W + 3 ≤ st.mid r / 2
        · have hread1 : f.toMachine.count? (launch p w).initialCount (.word (HostBarrier.midMarker r.val)) = some 1 := by
            simp only [Machine.count?]; rw [inv.memMarker hFresh r, if_pos hmid]; rfl
          exact hnoStep ⟨_, step.fire hpc0 hown
            (.cons hacc hfree (no_pendingFence inv (fun s' d' => (HostBarrier.sendAgent_ne_copyAgent _ _ _).symm))
              (.wait (copyAgentOf r) (.word (HostBarrier.midMarker r.val)) .ge 1 (.atomic .gpu .acquire) 1 hread1 (Nat.le_refl 1)) (.nil _))⟩
        · have hread0 : f.toMachine.count? (launch p w).initialCount (.word (HostBarrier.midMarker r.val)) = some 0 := by
            simp only [Machine.count?]; rw [inv.memMarker hFresh r, if_neg hmid]; exact hFresh r
          exact hcond ⟨hown, [], ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩, [],
            f.toMachine, [], rfl, .nil _, hacc, hfree,
            Or.inr ⟨.word (HostBarrier.midMarker r.val), .ge, 1, .atomic .gpu .acquire, 0, rfl, rfl, hread0, by simp [Cmp.holds]⟩⟩
      · cases hpc
        obtain ⟨iacq, hiacq⟩ := inv.copyAcqExists r (by omega)
        have hmidGe := (inv.copyAcqCausal hFresh r iacq hiacq).1
        have hnil := inv_no_pending_when_all_delivered inv (inv_all_delivered_of_mid_ge_WW inv (r := r) (by omega))
        exact hnoStep ⟨_, step.segment (a := copyAgentOf r) (pc := .copyAll) (seg := p.copyAllSeg r "output")
          (mem := p.copyAllState r "output" f.mem) hpc0
          (by rw [launch_program_copy]; rfl) rfl (fun q hq => ⟨by
            rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩,
            inv_not_inFlight_of_pending_nil inv hnil q⟩) rfl⟩
    · -- `trailProxyOf r`
      have hpc0 := hpc
      rw [inv.pcTrail r] at hpc
      cases cur with
      | ready pc =>
        exact hnoStep ⟨_, step.segment (pc := pc) (seg := idleSeg (trailProxyOf r)) (mem := f.mem)
          hpc0 (by rw [launch_program_trail]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
      | waiting em tail k =>
        obtain ⟨hlt2, hodd, rfl, rfl, ev, hev, rfl⟩ := proxyCursor_waiting_cases hpc
        have hlen := trailEvents_length p.W r.val
        let idx := st.trail r / 2
        change (trailEvents p.W r.val)[idx]? = some ev at hev
        have hown : ∀ x ∈ ([⟨trailProxyOf r, ev, .noValue⟩] : List Emission), x.actor.within (trailProxyOf r) := by
          intro x hx; simp at hx; subst hx; rfl
        have hnpf : ¬ PendingFence f.toMachine ⟨trailProxyOf r, ev, .noValue⟩ :=
          no_pendingFence inv (fun s' d' => (HostBarrier.sendAgent_ne_trailProxy _ _ _).symm)
        by_cases hw : idx < p.W * p.W
        · rw [trailEvents_getElem?_wait p.W r.val idx hw] at hev; cases hev
          let c := Counter.delivered (HostBarrier.sendAgent (idx / p.W) (idx % p.W))
          let curVal := Counter.value (fun _ => 0) f.toMachine.trace c
          by_cases hge : 1 ≤ curVal
          · exact hnoStep ⟨_, step.fire hpc0 hown
              (.cons (fun _ _ _ h => by simp [Event.accesses] at h)
                     (fun _ _ _ h => by simp [Event.accesses] at h) hnpf
                     (.wait (trailProxyOf r) c .ge 1 (.shmem .acquire) curVal rfl hge) (.nil _))⟩
          · exact hcond ⟨hown, [], ⟨trailProxyOf r, .wait c .ge 1 (.shmem .acquire), .noValue⟩, [],
              f.toMachine, [], rfl, .nil _,
              fun _ _ _ h => by simp [Event.accesses] at h,
              fun _ _ _ h => by simp [Event.accesses] at h,
              Or.inr ⟨c, .ge, 1, .shmem .acquire, curVal, rfl, rfl, rfl, hge⟩⟩
        · by_cases ha : idx = p.W * p.W
          · rw [ha, trailEvents_getElem?_arrive p.W r.val] at hev; cases hev
            exact hnoStep ⟨_, step.fire hpc0 hown
              (.cons (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h)
                     (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h) hnpf
                     (.bump (trailProxyOf r) _ (Counter.value (fun _ => 0) f.toMachine.trace trailCounter) (fun _ => rfl)) (.nil _))⟩
          · have hrv : idx = p.W * p.W + 1 := by omega
            rw [hrv, trailEvents_getElem?_rvWait p.W r.val] at hev; cases hev
            let curVal := Counter.value (fun _ => 0) f.toMachine.trace trailCounter
            by_cases hge : p.W ≤ curVal
            · exact hnoStep ⟨_, step.fire hpc0 hown
                (.cons (fun _ _ _ h => by simp [Event.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h)
                       (fun _ _ _ h => by simp [Event.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h) hnpf
                       (.wait (trailProxyOf r) trailCounter .ge p.W (.shmem .acquire) curVal rfl hge) (.nil _))⟩
            · exact hcond ⟨hown, [], ⟨trailProxyOf r, .wait trailCounter .ge p.W (.shmem .acquire), .noValue⟩, [],
                f.toMachine, [], rfl, .nil _,
                fun _ _ _ h => by simp [Event.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h,
                fun _ _ _ h => by simp [Event.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h,
                Or.inr ⟨trailCounter, .ge, p.W, .shmem .acquire, curVal, rfl, rfl, rfl, hge⟩⟩
    · rw [inv.pcOther a hnone] at hpc; cases hpc
  · -- PendingFault case
    obtain ⟨s', d', hown, htr, _, _, _, _, _⟩ := inv.pendingValid o ho
    rcases hpf with hacc | ⟨k, q, m, hmem, hdead⟩ | ⟨b, hcomp, _, hnone⟩ | ⟨b, q, hcomp, hword, _⟩
    · rw [hown, htr] at hacc; exact hacc (sendTransfer_accessible p s' d')
    · rw [htr] at hmem
      simp only [Event.accesses, sendTransfer, List.mem_append, List.mem_map, List.mem_range,
        Option.map_some, Option.getD_some, Bump.accesses, List.not_mem_nil, or_false] at hmem
      rcases hmem with ⟨_, ⟨_, _, rfl⟩, heq⟩ | hsrc
      · cases heq; exact hdead trivial
      · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
        rcases hsrc with ⟨_, ⟨_, _, rfl⟩, heq⟩; cases heq; exact hdead trivial
    · rw [htr] at hcomp; simp only [sendTransfer, Option.some.injEq] at hcomp
      subst hcomp; simp [Machine.count?] at hnone
    · rw [htr] at hcomp; simp only [sendTransfer, Option.some.injEq] at hcomp
      subst hcomp; cases hword

/-! ## 5. Progress (`CanCompleteFromEveryPrefix`, `Completes`) and `ImplementsAll` -/

private theorem min_fin {W : Nat} (f : Fin W → Nat) {r₀ : Fin W} {bound : Nat} (hr₀ : f r₀ < bound) :
    ∃ r : Fin W, f r < bound ∧ ∀ r' : Fin W, f r ≤ f r' := by
  suffices ∀ (xs : List (Fin W)), xs ≠ [] → ∃ r ∈ xs, ∀ r' ∈ xs, f r ≤ f r' by
    obtain ⟨r, _, hle⟩ := this (List.finRange W)
      (fun h => by have := List.mem_finRange r₀; rw [h] at this; cases this)
    exact ⟨r, lt_of_le_of_lt (hle r₀ (List.mem_finRange r₀)) hr₀, fun r' => hle r' (List.mem_finRange r')⟩
  intro xs hxs
  induction xs with
  | nil => exact absurd rfl hxs
  | cons x xs ih =>
    cases xs with
    | nil => exact ⟨x, List.mem_cons_self, fun r' hr' => by simp at hr'; subst hr'; exact Nat.le_refl _⟩
    | cons y ys =>
      obtain ⟨m, hm, hle⟩ := ih (by simp)
      by_cases hxm : f x ≤ f m
      · refine ⟨x, List.mem_cons_self, fun r' hr' => ?_⟩
        rcases List.mem_cons.mp hr' with rfl | hr''
        · exact Nat.le_refl _
        · exact Nat.le_trans hxm (hle r' hr'')
      · refine ⟨m, List.mem_cons_of_mem _ hm, fun r' hr' => ?_⟩
        rcases List.mem_cons.mp hr' with rfl | hr''
        · omega
        · exact hle r' hr''

private theorem sum_finRange_ones {W : Nat} (f : Fin W → Nat) (hall : ∀ r, 1 ≤ f r) :
    W ≤ ((List.finRange W).map f).sum := by
  have h : ∀ (xs : List (Fin W)), xs.length ≤ (xs.map f).sum := fun xs => by
    induction xs with
    | nil => simp
    | cons x xs ih => simp only [List.map_cons, List.sum_cons, List.length_cons]; have := hall x; omega
  simpa [List.length_finRange] using h (List.finRange W)

set_option maxHeartbeats 1500000 in
private theorem progress_step {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} (hFresh : FreshMidMarkers p.W init)
    {st : Stages p.W} {f : Config PC}
    (inv : StateInv p init st f) (hnotDone : ¬ Complete f) :
    ∃ c g, step (launch p w) f c g ∧
      ∃ st', StateInv p init st' g ∧ workMeasure p st' g < workMeasure p st f := by
  -- Priority 1: drain any pending transfer
  cases hp : f.pending with
  | cons o rest =>
    have hoMem : o ∈ f.pending := by rw [hp]; exact List.mem_cons_self
    obtain ⟨s₀, d₀, hown, htrO, _, _, _, _, _⟩ := inv.pendingValid o hoMem
    have hst : step (launch p w) f (.delivery o.start) _ :=
      step.deliver (pre := []) (post := rest) (o := o)
        (b := ⟨.delivered (sendAgentOf s₀ d₀), .add, 1, .shmem .release⟩)
        (old := Counter.value (fun _ => 0) f.toMachine.trace (.delivered (sendAgentOf s₀ d₀)))
        hp (by rw [htrO]; rfl) (fun _ => rfl)
        (fun prior _ hfb => by rcases hfb with ⟨_, hnbi, _⟩; rw [htrO] at hnbi; cases hnbi)
        (fun _ h => by cases h)
        (by rw [hown, htrO]; exact sendTransfer_accessible p s₀ d₀)
        (fun k q m hacc other hother hmemDst => by
          have hotherMem : other ∈ f.pending := by rw [hp]; exact List.mem_cons_of_mem _ hother
          obtain ⟨s₁, d₁, _, htr₁, _, _, _, _, _⟩ := inv.pendingValid other hotherMem
          rw [htr₁] at hmemDst; rw [htrO] at hacc
          simp only [Event.accesses, sendTransfer, List.mem_append, List.mem_map, List.mem_range,
            Option.map_some, Option.getD_some, Bump.accesses, List.not_mem_nil, or_false] at hacc
          rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩ | hsrc
          · cases heq
            have hne : (s₀, d₀) ≠ (s₁, d₁) := by
              intro hpair; obtain ⟨rfl, rfl⟩ := Prod.mk.inj hpair
              have hnd := inv.pendingNodup
              rw [hp, List.map_cons, List.nodup_cons] at hnd
              exact hnd.1 (List.mem_map.mpr ⟨other, hother, htr₁.trans htrO.symm⟩)
            exact sendTransfer_dst_disjoint p cap width hne
              (by simp only [sendTransfer, List.mem_map, List.mem_range]; exact ⟨kk, hkk, rfl⟩) hmemDst
          · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
            rcases hsrc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩; cases heq
            exact sendTransfer_src_ne_dst p
              (by simp only [sendTransfer, List.mem_map, List.mem_range]; exact ⟨kk, hkk, rfl⟩) hmemDst)
    obtain ⟨st', inv', hlt⟩ := inv_step cap width inv hst
    exact ⟨.delivery o.start, _, hst, st', inv', hlt⟩
  | nil =>
    -- Priority 2: step any incomplete `sendAgentOf s d`
    by_cases hSend : ∃ s d : Fin p.W, st.send s d < 3
    · obtain ⟨s₀, d₀, hlt⟩ := hSend
      have hstep : ∃ g, step (launch p w) f (.agent (sendAgentOf s₀ d₀)) g := by
        have hpc := inv.pcSend s₀ d₀
        unfold sendCursor at hpc
        by_cases h0 : st.send s₀ d₀ = 0
        · simp [h0] at hpc
          exact ⟨_, step.segment (pc := .send) (seg := idleSeg (sendAgentOf s₀ d₀)) (mem := f.mem)
            hpc (by rw [launch_program_send]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
        · by_cases h1 : st.send s₀ d₀ = 1
          · simp [h1] at hpc
            exact ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; rfl)
              (.cons (fun _ _ _ h => by simp [Event.accesses, sendTransfer] at h)
                     (fun _ _ _ h => by simp [Event.accesses, sendTransfer] at h)
                     (by rintro (⟨o', ho', _⟩ | ⟨_, o', ho', _⟩) <;> rw [hp] at ho' <;> cases ho')
                     (.initiate (sendAgentOf s₀ d₀) (sendTransfer p s₀ d₀) (sendTransfer_lengths p s₀ d₀)) (.nil _))⟩
          · have h2 : st.send s₀ d₀ = 2 := by omega
            simp [h2] at hpc
            exact ⟨_, step.segment (pc := .done) (seg := idleSeg (sendAgentOf s₀ d₀)) (mem := f.mem)
              hpc (by rw [launch_program_send]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
      obtain ⟨g, hst⟩ := hstep
      obtain ⟨st', inv', hlt'⟩ := inv_step cap width inv hst
      exact ⟨.agent (sendAgentOf s₀ d₀), g, hst, st', inv', hlt'⟩
    · -- All `sendAgentOf s d` are done AND `f.pending = []`, so EVERY route is delivered!
      have hallSend : ∀ s d : Fin p.W, st.send s d = 3 := fun s d => by
        have hge : 3 ≤ st.send s d := Nat.le_of_not_lt (fun h => hSend ⟨s, d, h⟩)
        exact Nat.le_antisymm (inv.sendLe s d) hge
      have hallDeliv : ∀ s d : Fin p.W, RouteDelivered p f.history s d := fun s d => by
        rcases inv.sentAccounted s d (by rw [hallSend s d]; omega) with ⟨o, ho, _⟩ | hdel
        · rw [hp] at ho; cases ho
        · exact hdel
      -- Priority 3: step minimum-stage incomplete `midProxyOf r`
      by_cases hMid : ∃ r : Fin p.W, st.mid r < 2 * (p.W * p.W + 3) + 1
      · obtain ⟨r₀, hr₀⟩ := hMid
        obtain ⟨r, hrlt, hrmin⟩ := min_fin st.mid hr₀
        have hstep : ∃ g, step (launch p w) f (.agent (midProxyOf r)) g := by
          have hpc := inv.pcMid r
          have hlen := midEvents_length p.W r.val
          cases hcur : proxyCursor (midProxyOf r) (midEvents p.W r.val) (st.mid r) with
          | none =>
            have := (proxyCursor_none_iff (by rw [hlen]; exact inv.midLe r)).mp hcur; omega
          | some cur =>
            rw [hcur] at hpc
            cases cur with
            | ready pc =>
              exact ⟨_, step.segment (pc := pc) (seg := idleSeg (midProxyOf r)) (mem := f.mem)
                hpc (by rw [launch_program_mid]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
            | waiting em tail k =>
              obtain ⟨hlt2, hodd, rfl, rfl, ev, hev, rfl⟩ := proxyCursor_waiting_cases hcur
              let idx := st.mid r / 2
              change (midEvents p.W r.val)[idx]? = some ev at hev
              have hown : ∀ x ∈ ([⟨midProxyOf r, ev, .noValue⟩] : List Emission), x.actor.within (midProxyOf r) := by
                intro x hx; simp at hx; subst hx; rfl
              have hnpf : ¬ PendingFence f.toMachine ⟨midProxyOf r, ev, .noValue⟩ :=
                no_pendingFence inv (fun s' d' => (HostBarrier.sendAgent_ne_midProxy _ _ _).symm)
              by_cases hw : idx < p.W * p.W
              · rw [midEvents_getElem?_wait p.W r.val idx hw] at hev; cases hev
                obtain ⟨hkLt, hdLt, _⟩ := div_mod_idx hw
                have hval1 : Counter.value (fun _ => 0) f.toMachine.trace
                    (.delivered (sendAgentOf ⟨idx / p.W, hkLt⟩ ⟨idx % p.W, hdLt⟩)) = 1 := by
                  rw [inv.delivCount, if_pos (hallDeliv _ _)]
                exact ⟨_, step.fire hpc hown
                  (.cons (fun _ _ _ h => by simp [Event.accesses] at h)
                         (fun _ _ _ h => by simp [Event.accesses] at h) hnpf
                         (.wait (midProxyOf r) _ .ge 1 (.shmem .acquire) 1
                           (by simp only [Machine.count?]; change some (Counter.value (fun _ => 0) _ _) = some 1; rw [hval1]) (Nat.le_refl 1)) (.nil _))⟩
              · by_cases ha : idx = p.W * p.W
                · rw [ha, midEvents_getElem?_arrive p.W r.val] at hev; cases hev
                  exact ⟨_, step.fire hpc hown
                    (.cons (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h)
                           (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h) hnpf
                           (.bump (midProxyOf r) _ (Counter.value (fun _ => 0) f.toMachine.trace midCounter) (fun _ => rfl)) (.nil _))⟩
                · by_cases hrv : idx = p.W * p.W + 1
                  · rw [hrv, midEvents_getElem?_rvWait p.W r.val] at hev; cases hev
                    have hgeW : p.W ≤ Counter.value (fun _ => 0) f.toMachine.trace midCounter := by
                      rw [inv.midCount]
                      exact sum_finRange_ones _ (fun r' => by
                        have hge : p.W * p.W + 1 ≤ st.mid r' / 2 := by
                          rw [← hrv]; exact Nat.div_le_div_right (hrmin r')
                        simp [midArrivedBit, hge])
                    exact ⟨_, step.fire hpc hown
                      (.cons (fun _ _ _ h => by simp [Event.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h)
                             (fun _ _ _ h => by simp [Event.accesses, midCounter, VeriTile.Dist.HostBarrier.counter] at h) hnpf
                             (.wait (midProxyOf r) midCounter .ge p.W (.shmem .acquire) _ rfl hgeW) (.nil _))⟩
                  · have hr : idx = p.W * p.W + 2 := by omega
                    rw [hr, midEvents_getElem?_release p.W r.val] at hev; cases hev
                    have hread0 : f.toMachine.count? (launch p w).initialCount (.word (HostBarrier.midMarker r.val)) = some 0 := by
                      simp only [Machine.count?]; rw [inv.memMarker hFresh r, if_neg (by omega)]; exact hFresh r
                    exact ⟨_, step.fire hpc hown
                      (.cons (fun _ _ _ h => by
                                simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
                                obtain ⟨_, rfl, _⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
                             (fun _ _ _ h => inv_not_inFlight_of_pending_nil inv hp _) hnpf
                             (.bump (midProxyOf r) _ 0 (fun _ => hread0)) (.nil _))⟩
        obtain ⟨g, hst⟩ := hstep
        obtain ⟨st', inv', hlt'⟩ := inv_step cap width inv hst
        exact ⟨.agent (midProxyOf r), g, hst, st', inv', hlt'⟩
      · -- All `midProxyOf r` are done, so `midMarker r = .of .nat 1` for every `r`!
        have hallMid : ∀ r : Fin p.W, st.mid r = 2 * (p.W * p.W + 3) + 1 := fun r =>
          Nat.le_antisymm (inv.midLe r) (Nat.le_of_not_lt (fun h => hMid ⟨r, h⟩))
        -- Priority 4: step any incomplete `copyAgentOf r`
        by_cases hCopy : ∃ r : Fin p.W, st.copy r < 3
        · obtain ⟨r, hrlt⟩ := hCopy
          have hstep : ∃ g, step (launch p w) f (.agent (copyAgentOf r)) g := by
            have hpc := inv.pcCopy r
            unfold copyCursor at hpc
            by_cases h0 : st.copy r = 0
            · simp [h0] at hpc
              exact ⟨_, step.segment (pc := .copyAcquire) (seg := idleSeg (copyAgentOf r)) (mem := f.mem)
                hpc (by rw [launch_program_copy]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
            · by_cases h1 : st.copy r = 1
              · simp [h1] at hpc
                have hread1 : f.toMachine.count? (launch p w).initialCount (.word (HostBarrier.midMarker r.val)) = some 1 := by
                  simp only [Machine.count?]; rw [inv.memMarker hFresh r, if_pos (by rw [hallMid r]; omega)]; rfl
                exact ⟨_, step.fire hpc (fun x hx => by simp at hx; subst hx; rfl)
                  (.cons (fun _ _ _ h => by
                            simp [HostBarrier.midBook, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
                            obtain ⟨_, rfl, _⟩ := h; exact ⟨trivial, Or.inl rfl⟩)
                         (fun _ _ _ _ => inv_not_inFlight_of_pending_nil inv hp _)
                         (no_pendingFence inv (fun s' d' => (HostBarrier.sendAgent_ne_copyAgent _ _ _).symm))
                         (.wait (copyAgentOf r) (.word (HostBarrier.midMarker r.val)) .ge 1 (.atomic .gpu .acquire) 1 hread1 (Nat.le_refl 1)) (.nil _))⟩
              · have h2 : st.copy r = 2 := by omega
                simp [h2] at hpc
                exact ⟨_, step.segment (pc := .copyAll) (seg := p.copyAllSeg r "output") (mem := p.copyAllState r "output" f.mem) hpc
                  (by rw [launch_program_copy]; rfl) rfl (fun q hq => ⟨by
                    rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩,
                    inv_not_inFlight_of_pending_nil inv hp q⟩) rfl⟩
          obtain ⟨g, hst⟩ := hstep
          obtain ⟨st', inv', hlt'⟩ := inv_step cap width inv hst
          exact ⟨.agent (copyAgentOf r), g, hst, st', inv', hlt'⟩
        · -- Priority 5: step minimum-stage incomplete `trailProxyOf r`
          have hallCopy : ∀ r : Fin p.W, st.copy r = 3 := fun r =>
            Nat.le_antisymm (inv.copyLe r) (Nat.le_of_not_lt (fun h => hCopy ⟨r, h⟩))
          by_cases hTrail : ∃ r : Fin p.W, st.trail r < 2 * (p.W * p.W + 2) + 1
          · obtain ⟨r₀, hr₀⟩ := hTrail
            obtain ⟨r, hrlt, hrmin⟩ := min_fin st.trail hr₀
            have hstep : ∃ g, step (launch p w) f (.agent (trailProxyOf r)) g := by
              have hpc := inv.pcTrail r
              have hlen := trailEvents_length p.W r.val
              cases hcur : proxyCursor (trailProxyOf r) (trailEvents p.W r.val) (st.trail r) with
              | none =>
                have := (proxyCursor_none_iff (by rw [hlen]; exact inv.trailLe r)).mp hcur; omega
              | some cur =>
                rw [hcur] at hpc
                cases cur with
                | ready pc =>
                  exact ⟨_, step.segment (pc := pc) (seg := idleSeg (trailProxyOf r)) (mem := f.mem)
                    hpc (by rw [launch_program_trail]; rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl⟩
                | waiting em tail k =>
                  obtain ⟨hlt2, hodd, rfl, rfl, ev, hev, rfl⟩ := proxyCursor_waiting_cases hcur
                  let idx := st.trail r / 2
                  change (trailEvents p.W r.val)[idx]? = some ev at hev
                  have hown : ∀ x ∈ ([⟨trailProxyOf r, ev, .noValue⟩] : List Emission), x.actor.within (trailProxyOf r) := by
                    intro x hx; simp at hx; subst hx; rfl
                  have hnpf : ¬ PendingFence f.toMachine ⟨trailProxyOf r, ev, .noValue⟩ :=
                    no_pendingFence inv (fun s' d' => (HostBarrier.sendAgent_ne_trailProxy _ _ _).symm)
                  by_cases hw : idx < p.W * p.W
                  · rw [trailEvents_getElem?_wait p.W r.val idx hw] at hev; cases hev
                    obtain ⟨hkLt, hdLt, _⟩ := div_mod_idx hw
                    have hval1 : Counter.value (fun _ => 0) f.toMachine.trace
                        (.delivered (sendAgentOf ⟨idx / p.W, hkLt⟩ ⟨idx % p.W, hdLt⟩)) = 1 := by
                      rw [inv.delivCount, if_pos (hallDeliv _ _)]
                    exact ⟨_, step.fire hpc hown
                      (.cons (fun _ _ _ h => by simp [Event.accesses] at h)
                             (fun _ _ _ h => by simp [Event.accesses] at h) hnpf
                             (.wait (trailProxyOf r) _ .ge 1 (.shmem .acquire) 1
                               (by simp only [Machine.count?]; change some (Counter.value (fun _ => 0) _ _) = some 1; rw [hval1]) (Nat.le_refl 1)) (.nil _))⟩
                  · by_cases ha : idx = p.W * p.W
                    · rw [ha, trailEvents_getElem?_arrive p.W r.val] at hev; cases hev
                      exact ⟨_, step.fire hpc hown
                        (.cons (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h)
                               (fun _ _ _ h => by simp [Event.accesses, Bump.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h) hnpf
                               (.bump (trailProxyOf r) _ (Counter.value (fun _ => 0) f.toMachine.trace trailCounter) (fun _ => rfl)) (.nil _))⟩
                    · have hrv : idx = p.W * p.W + 1 := by omega
                      rw [hrv, trailEvents_getElem?_rvWait p.W r.val] at hev; cases hev
                      have hgeW : p.W ≤ Counter.value (fun _ => 0) f.toMachine.trace trailCounter := by
                        rw [inv.trailCount]
                        exact sum_finRange_ones _ (fun r' => by
                          have hge : p.W * p.W + 1 ≤ st.trail r' / 2 := by
                            rw [← hrv]; exact Nat.div_le_div_right (hrmin r')
                          simp [trailArrivedBit, hge])
                      exact ⟨_, step.fire hpc hown
                        (.cons (fun _ _ _ h => by simp [Event.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h)
                               (fun _ _ _ h => by simp [Event.accesses, trailCounter, VeriTile.Dist.HostBarrier.counter] at h) hnpf
                               (.wait (trailProxyOf r) trailCounter .ge p.W (.shmem .acquire) _ rfl hgeW) (.nil _))⟩
            obtain ⟨g, hst⟩ := hstep
            obtain ⟨st', inv', hlt'⟩ := inv_step cap width inv hst
            exact ⟨.agent (trailProxyOf r), g, hst, st', inv', hlt'⟩
          · -- Every agent has finished and `f.pending = []`: contradicts `¬ Complete f`!
            have hallTrail : ∀ r : Fin p.W, st.trail r = 2 * (p.W * p.W + 2) + 1 := fun r =>
              Nat.le_antisymm (inv.trailLe r) (Nat.le_of_not_lt (fun h => hTrail ⟨r, h⟩))
            exfalso; apply hnotDone
            refine ⟨fun a => ?_, fun o ho => by rw [hp] at ho; cases ho⟩
            rcases roleOf_cases (W := p.W) a with ⟨s, d, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | hnone
            · rw [inv.pcSend s d, hallSend s d]; rfl
            · rw [inv.pcMid r, (proxyCursor_none_iff (by rw [midEvents_length]; exact inv.midLe r)).mpr
                (by rw [midEvents_length]; exact hallMid r)]
            · rw [inv.pcCopy r, hallCopy r]; rfl
            · rw [inv.pcTrail r, (proxyCursor_none_iff (by rw [trailEvents_length]; exact inv.trailLe r)).mpr
                (by rw [trailEvents_length]; exact hallTrail r)]
            · exact inv.pcOther a hnone

private theorem complete_from_inv {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} (hFresh : FreshMidMarkers p.W init) :
    ∀ n (st : Stages p.W) (f : Config PC),
      StateInv p init st f → workMeasure p st f ≤ n →
      ∃ rest g, Run (launch p w) f rest g ∧ Complete g := by
  intro n
  induction n with
  | zero =>
    intro st f inv hle
    by_cases hdone : Complete f
    · exact ⟨[], f, .nil f, hdone⟩
    · obtain ⟨_, _, _, _, _, hlt⟩ := progress_step cap width (w := w) hFresh inv hdone
      omega
  | succ n ih =>
    intro st f inv hle
    by_cases hdone : Complete f
    · exact ⟨[], f, .nil f, hdone⟩
    · obtain ⟨c, g, hst, st', inv', hlt⟩ := progress_step cap width (w := w) hFresh inv hdone
      obtain ⟨rest, fin, hrun, hfin⟩ := ih st' g inv' (by omega)
      exact ⟨c :: rest, fin, .cons hst hrun, hfin⟩

/-- Signed progress from every reachable finite prefix (`CanCompleteFromEveryPrefix`). -/
theorem can_complete_from_every_prefix (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshMidMarkers p.W init) :
    CanCompleteFromEveryPrefix (launch p w) init := by
  intro sched f run
  obtain ⟨st, inv⟩ := inv_of_run cap width run
  exact complete_from_inv cap width hFresh (workMeasure p st f) st f inv (Nat.le_refl _)

/-- Existential race-free completion (`Completes`). -/
theorem completes (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshMidMarkers p.W init)
    (hOrder : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    Completes (launch p w) init := by
  obtain ⟨sched, fin, hrun, hdone⟩ :=
    can_complete_from_every_prefix p cap width w init hFresh [] _ (.nil _)
  exact ⟨sched, fin, hrun, hdone, drf p cap width w init hFresh hOrder sched fin hrun⟩

/-- Complete postcondition of single-call repaired D1:
1. Signed S7 `AllToAllV p.compactLayout` on final `"output"`;
2. Signed S7 `AllToAllV p.slottedLayout` on intermediate `"recv_buf"`;
3. Exact physical cell equality on every covered `"output"` and `"recv_buf"` cell;
4. Exact frame on every untouched cell (excluding covered `"recv_buf"`, covered `"output"`,
   and the private B3(b) bookkeeping words `HostBarrier.midMarker r`). -/
def Post (p : Params) (init : DistState) (f : Config PC) : Prop :=
  AllToAllV p.compactLayout (tensor (H := p.H) init "send_buf") (tensor (H := p.H) f.mem "output") ∧
  AllToAllV p.slottedLayout (tensor (H := p.H) init "send_buf") (tensor (H := p.H) f.mem "recv_buf") ∧
  (∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
    f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val)) =
      init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))) ∧
  (∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
    f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
      init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))) ∧
  (∀ q : Addr,
    (∀ s d : Fin p.W, ∀ k < p.count s d * p.H, q ≠ p.recvCell s d k) →
    (∀ d s : Fin p.W, ∀ i < p.count s d, ∀ j < p.H,
      q ≠ outAddr d ((p.recvOffset d s + i) * p.H + j)) →
    (∀ r : Fin p.W, q ≠ HostBarrier.midMarker r.val) →
    f.mem.cell q = init.cell q)

/-- Full S4 + S7 judgment `ImplementsAll` for single-call repaired D1 across EVERY completed
schedule at `reach = .ownRank`, under `FreshMidMarkers` and B3(b) `same_rank_current_stream_order`. -/
theorem implements_all (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) (hFresh : FreshMidMarkers p.W init)
    (hOrder : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    ImplementsAll (launch p w) init (Post p init) := by
  refine ⟨⟨sound p cap width w, drf p cap width w init hFresh hOrder,
    fun _ _ run => no_fault p cap width w init hFresh run⟩, ?_⟩
  intro sched f run hdone
  obtain ⟨st, inv⟩ := inv_of_run cap width run
  have hcopyDone : ∀ r : Fin p.W, st.copy r = 3 := fun r => by
    have hpc := hdone.1 (copyAgentOf r)
    rw [inv.pcCopy r] at hpc
    have hle := inv.copyLe r
    unfold copyCursor at hpc
    split_ifs at hpc
    all_goals try cases hpc
    omega
  have hmidDone : ∀ r : Fin p.W, st.mid r = 2 * (p.W * p.W + 3) + 1 := fun r => by
    have hpc := hdone.1 (midProxyOf r)
    rw [inv.pcMid r] at hpc
    have := (proxyCursor_none_iff (by rw [midEvents_length]; exact inv.midLe r)).mp hpc
    rw [midEvents_length] at this; exact this
  have hallDeliv : ∀ s d : Fin p.W, RouteDelivered p f.history s d := fun s d => by
    exact inv_all_delivered_of_mid_ge_WW inv (r := d) (by rw [hmidDone d]; omega) s d
  have hOutPhys : ∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
      f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val)) =
        init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)) := by
    intro s d i hi j
    rw [inv.memOut hFresh d s i hi j.val j.isLt, if_pos (by rw [hcopyDone d])]
    simp only [Params.sendCell, sendAddr]
    congr 1; rw [Nat.add_mul, Nat.add_assoc]
  have hRecvPhys : ∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
      f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
        init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)) := by
    intro s d i hi j
    have hk : i * p.H + j.val < p.count s d * p.H :=
      lt_of_lt_of_le (show i * p.H + j.val < (i + 1) * p.H by rw [Nat.succ_mul]; omega)
        (Nat.mul_le_mul_right p.H hi)
    have hcellEq : recvAddr d ((s.val * p.M + i) * p.H + j.val) = p.recvCell s d (i * p.H + j.val) := by
      simp only [Params.recvCell, recvAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
    rw [hcellEq, inv.memRecv hFresh s d (i * p.H + j.val) hk, if_pos (hallDeliv s d)]
    simp only [Params.sendCell, sendAddr]
    congr 1; rw [Nat.add_mul, Nat.add_assoc]
  refine ⟨?_, ?_, hOutPhys, hRecvPhys, inv.memFrame hFresh⟩
  · intro s d i hi j
    change ((f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))).readAs .bf16).join.getD 0
    rw [hOutPhys s d i hi j]
  · intro s d i hi j
    change ((f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))).readAs .bf16).join.getD 0
    rw [hRecvPhys s d i hi j]

#axiomsClean sound
#axiomsClean mid_run_admitted
#axiomsClean trail_run_admitted
#axiomsClean drf
#axiomsClean no_fault
#axiomsClean can_complete_from_every_prefix
#axiomsClean completes
#axiomsClean implements_all
#print_trust_assumptions sound
#print_trust_assumptions mid_run_admitted
#print_trust_assumptions trail_run_admitted
#print_trust_assumptions drf
#print_trust_assumptions no_fault
#print_trust_assumptions can_complete_from_every_prefix
#print_trust_assumptions completes
#print_trust_assumptions implements_all

end VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
