-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,623-727
-- Licence: MIT
-- Changes: data-race freedom (`ring_drf`) for the 2-CTA/rank D4 ring consumer launch under `.ownRank` (using `moe_utils.py:396-435` at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerHist

/-! Step 2 of the D4 ring consumer (#187, Option A2): all-interleavings data-race freedom
(`ring_drf`) for the 2-CTA/rank D4 ring consumer launch (`RingConsumerSound.launch`, both
`keep = false` ordinary and `keep = true` persistent producers, under `reach := .ownRank`).

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- **2-CTA scale-down:** 2 consumer CTAs per rank (`npid = 2`, `pid ∈ {0, 1}`, scaled down
  from the pinned host's 6 cooperative CTAs with `num_warps=32`, `moe_reduce_rs.py:764,
  782–783`), so `value == npid - 1` (`value == 1`) genuinely exercises the repaired `sys`
  `acq_rel` counter RMW (`CounterRepair.ring`, pin `723–726`) on `rs_counter`.
- **Conflict case split:**
  - Two issued events touching the same cell are always `Mode.AtomicFor` (`issued_atomicFor`).
  - A segment and an issued event can share only `counter[r]`: the last producer's reset
    and the other producer's RMW, ordered by `reset_hb`.
  - Two segments of different agents touching one cell, one writing it, share either an
    `input` cell (`input_hb`: `store →po→ counter RMW →rf?→ counter RMW →po→ ready store
    →rf→ ready wait →po→ load`) or a `symm[dst, dst]` cell (`symm_hb`: `store →po→
    rs_counter RMW (sys acq_rel) →rf?→ rs_counter RMW (sys acq_rel) →po→ signal_op
    (.shmem .release) →rf(.ownRank)→ signal_wait_until (.shmem .acquire) →po→ bias load`).
- **Ring fence & NVSHMEM visibility caveat:** `moe_reduce_rs_fixed.py` inserts
  `libshmem_device.fence()` inside `if value == npid - 1:` directly before `signal_op`,
  lowering as `(.fence (.shmem .release), [])` (`r0Fence` / `r1Fence`). In VeriTile's
  signed model the fence adds no edge and no write (no "remove the fence, must fail"
  control exists), and the cross-rank edge (`rf_symm_signal` / `symm_hb`) still uses
  `Mode.Pairs` on `signal_op` / `signal_wait_until` under `.ownRank`, which NVSHMEM 3.6.5
  does not document — neither for `signal_op` nor as an acquire on `signal_wait_until`
  (E-NV10/E-NV27/E-NV3/E-NV8/E-NV28). The write side (the fence on the signalling thread
  covers other CTAs' earlier P2P writes via the `acq_rel` counter chain) is the named
  assumption A21 `d4_ring_signal_fence_cumulative`, and the read side (the peer's loads
  after `signal_wait_until` see those writes) is the named assumption A22
  `d4_ring_signal_wait_acquire` (PrimitiveSources.md §7). `ring_drf` takes both as opaque
  premises; no proof uses their content, so `#print_trust_assumptions` reports them on
  `ring_drf` and on every theorem built on it. -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerDRF
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
open VeriTile.Bench.MoeReduceRS.RingConsumerSound
open VeriTile.Bench.MoeReduceRS.RingConsumerGuards
open VeriTile.Bench.MoeReduceRS.RingConsumerFoot
open VeriTile.Bench.MoeReduceRS.RingConsumerCounter
open VeriTile.Bench.MoeReduceRS.RingConsumerHist
open VeriTile.Bench.MoeReduceRS.A2AConsumerFoot (prodR prodW resetW)
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter (rmwEvent)
noncomputable section

/-! ### Uniqueness of last arrivers and signals -/

theorem plast_uniq {keep : Bool} {s : Config PC} (hh : HInv keep s) {r j j' : Fin 2} {z z' : Nat}
    (a : LastAt s.history r j z) (b : LastAt s.history r j' z') : j = j' := by
  by_contra hne
  obtain ⟨q, -, hq, ho⟩ := a
  obtain ⟨q₁, -, hq₁, ho₁⟩ := b
  obtain ⟨q', hq', a', -⟩ := ho j' (Ne.symm hne)
  obtain ⟨q₁', hq₁', b', -⟩ := ho₁ j hne
  have e1 := hh.prmw_uniq r j' q' q₁ a' hq₁
  have e2 := hh.prmw_uniq r j q₁' q b' hq
  omega

theorem rdy_one {keep : Bool} {s : Config PC} (hh : HInv keep s) {r j j' : Fin 2} {z z' : Nat}
    (a : At s.history z (IsRdy keep r j)) (b : At s.history z' (IsRdy keep r j')) : z = z' := by
  have e := plast_uniq hh (hh.plast r j z (.inl a)) (hh.plast r j' z' (.inl b))
  subst e
  exact hh.rdy_uniq r j z z' a b

theorem r0last_uniq {keep : Bool} {s : Config PC} (hh : HInv keep s) {r pid pid' : Fin 2} {z z' : Nat}
    (a : R0LastAt s.history r pid z) (b : R0LastAt s.history r pid' z') : pid = pid' := by
  by_contra hne
  obtain ⟨q, -, hq, ho⟩ := a
  obtain ⟨q₁, -, hq₁, ho₁⟩ := b
  obtain ⟨q', hq', a'⟩ := ho pid' (Ne.symm hne)
  obtain ⟨q₁', hq₁', b'⟩ := ho₁ pid hne
  have e1 := hh.rmw0_uniq r pid' q' q₁ a' hq₁
  have e2 := hh.rmw0_uniq r pid q₁' q b' hq
  omega

theorem sig0_one {keep : Bool} {s : Config PC} (hh : HInv keep s) {r pid pid' : Fin 2} {z z' : Nat}
    (a : At s.history z (IsSig0 r pid)) (b : At s.history z' (IsSig0 r pid')) : z = z' := by
  have e := r0last_uniq hh (hh.r0last r pid z a) (hh.r0last r pid' z' b)
  subst e
  exact hh.sig0_uniq r pid z z' a b

/-! ### Exact classification of all issued event accesses -/

def IssuedAcc (keep : Bool) (a : Agent) (e : Emission) (k : AccessKind) (q : Addr) (m : Mode) : Prop :=
  (∃ r j : Fin 2, IsPRmw r j (.issued a e) ∧ a = prodAgent r j ∧ e.actor = prodAgent r j ∧
    q = counterAddr r ∧ k = .update ∧ m = .atomic .gpu .acqRel) ∨
  (∃ r j : Fin 2, IsRdy keep r j (.issued a e) ∧ a = prodAgent r j ∧ e.actor = prodAgent r j ∧
    q = readyAddr r ∧ k = .store ∧ m = .atomic (if keep then .sys else .gpu) .release) ∨
  (∃ r pid : Fin 2, IsReadyW r pid (.issued a e) ∧ a = ringAgent r pid ∧ e.actor = ringAgent r pid ∧
    q = readyAddr r ∧ k = .load ∧ m = .atomic .gpu .acquire) ∨
  (∃ r pid : Fin 2, IsRsRmw0 r pid (.issued a e) ∧ a = ringAgent r pid ∧ e.actor = ringAgent r pid ∧
    q = rsCounterAddr r (peerOf r) ∧ k = .update ∧ m = .atomic .sys .acqRel) ∨
  (∃ r pid : Fin 2, IsSig0 r pid (.issued a e) ∧ a = ringAgent r pid ∧ e.actor = ringAgent r pid ∧
    q = symmSignalAddr (peerOf r) (peerOf r) ∧ k = .store ∧ m = .shmem .release) ∨
  (∃ r pid : Fin 2, IsR1Wait r pid (.issued a e) ∧ a = ringAgent r pid ∧ e.actor = ringAgent r pid ∧
    q = symmSignalAddr r r ∧ k = .load ∧ m = .shmem .acquire) ∨
  (∃ r pid : Fin 2, a = ringAgent r pid ∧ e.actor = ringAgent r pid ∧
    q = rsCounterAddr r r ∧ k = .update ∧ m = .atomic .sys .acqRel) ∨
  (∃ r pid : Fin 2, a = ringAgent r pid ∧ e.actor = ringAgent r pid ∧
    q = symmSignalAddr (peerOf r) r ∧ k = .store ∧ m = .shmem .release)

theorem grp_access_cases {keep : Bool} {x : Who} {p : PC} {hd : Emission} {t : List Emission} {e : Emission}
    (hg : grpOf keep x p = some (hd, t)) (he : e ∈ hd :: t) {k : AccessKind} {q : Addr} {m : Mode}
    (hk : (k, q, m) ∈ e.event.accesses) : IssuedAcc keep x.agent e k q m := by
  cases x with
  | prod r j =>
    cases p with
    | ring _ => cases hg
    | prod sp =>
      have G := prod_groups keep r j
      cases sp with
      | start =>
        obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
        rw [hf] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        simp only [List.mem_singleton] at he; subst he
        simp [rmwEvent, Event.accesses] at hk
        obtain ⟨rfl, rfl, rfl⟩ := hk
        exact .inl ⟨r, j, ⟨_, rfl⟩, rfl, rfl, rfl, rfl, rfl⟩
      | rmw last =>
        cases last
        · change prodGroup keep r j (.rmw Bool.false) = _ at hg; rw [G.2.2.1] at hg; cases hg
        · change prodGroup keep r j (.rmw Bool.true) = _ at hg
          have hG := G.2.1; rw [hg] at hG
          simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hG
          obtain ⟨hact, hev, rfl⟩ := hG
          simp only [List.mem_singleton] at he; subst he
          rcases e with ⟨ha', ev', v'⟩
          simp only at hact hev; subst hact hev
          simp [Event.accesses] at hk
          obtain ⟨rfl, rfl, rfl⟩ := hk
          exact .inr (.inl ⟨r, j, ⟨v', rfl⟩, rfl, rfl, rfl, rfl, rfl⟩)
      | ready => change prodGroup keep r j .ready = _ at hg; rw [G.2.2.2.1] at hg; cases hg
      | stuck => change prodGroup keep r j .stuck = _ at hg; rw [G.2.2.2.2] at hg; cases hg
  | ring r pid =>
    cases p with
    | prod _ => cases hg
    | ring sr =>
      cases sr with
      | ready =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
        simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
        exact .inr (.inr (.inl ⟨r, pid, rfl, rfl, rfl, rfl, rfl, rfl⟩))
      | r0ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid
        rw [hf] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        simp only [List.mem_singleton] at he; subst he
        simp [rsRmwEvent, Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
        exact .inr (.inr (.inr (.inl ⟨r, pid, ⟨_, rfl⟩, rfl, rfl, rfl, rfl, rfl⟩)))
      | r0Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
        simp [Event.accesses] at hk
      | r0Branch last =>
        cases last
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
          obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
          simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
          exact .inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl, rfl, rfl, rfl, rfl, rfl⟩)))))
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
          obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
          simp [Event.accesses, Bump.accesses, SignalOp.kind] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
          exact .inr (.inr (Or.inr <| by exact .inr (.inl ⟨r, pid, ⟨_, rfl⟩, rfl, rfl, rfl, rfl, rfl⟩)))
      | r1Wait =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
        simp [Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
        exact .inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl, rfl, rfl, rfl, rfl, rfl⟩)))))
      | r1PhaseArr =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
        simp [Event.accesses, Bump.accesses] at hk
      | r1PhaseWait =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
        simp [Event.accesses] at hk
      | r1ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep r pid
        rw [hf] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        simp only [List.mem_singleton] at he; subst he
        simp [rsRmwEvent, Event.accesses] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
        exact .inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl, rfl, rfl, rfl, rfl⟩))))))
      | r1Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
        obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
        simp [Event.accesses] at hk
      | r1Branch last =>
        cases last
        · cases hg
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg
          obtain ⟨rfl, rfl⟩ := hg; simp only [List.mem_singleton] at he; subst he
          simp [Event.accesses, Bump.accesses, SignalOp.kind] at hk; obtain ⟨rfl, rfl, rfl⟩ := hk
          exact .inr (.inr (.inr (.inr (.inr (.inr (.inr ⟨r, pid, rfl, rfl, rfl, rfl, rfl⟩))))))
      | done => cases hg
      | stuck => cases hg

theorem issued_acc {keep : Bool} {a : Agent} {e : Emission} (ho : OccOk keep (.issued a e))
    {k : AccessKind} {q : Addr} {m : Mode} (hk : (k, q, m) ∈ e.event.accesses) :
    IssuedAcc keep a e k q m := by
  rcases ho with ⟨_, _, _, _, h, -⟩ | ⟨x, p, hd, t, e', h, hg, he⟩
  · cases h
  · obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj h
    exact grp_access_cases hg he hk

/-- Every pair of issued events accessing the same cell `q` is `Mode.AtomicFor`. -/
theorem issued_atomicFor {keep : Bool} {a b : Agent} {ex ey : Emission}
    (hox : OccOk keep (.issued a ex)) (hoy : OccOk keep (.issued b ey))
    {kx ky : AccessKind} {q : Addr} {mx my : Mode}
    (hkx : (kx, q, mx) ∈ ex.event.accesses) (hky : (ky, q, my) ∈ ey.event.accesses) :
    Mode.AtomicFor ex.actor ey.actor mx my := by
  have hx := issued_acc hox hkx
  have hy := issued_acc hoy hky
  rcases hx with ⟨r, j, -, -, hax, hqx, -, rfl⟩ | ⟨r, j, -, -, hax, hqx, -, rfl⟩ |
    ⟨r, pid, -, -, hax, hqx, -, rfl⟩ | ⟨r, pid, -, -, hax, hqx, -, rfl⟩ |
    ⟨r, pid, -, -, hax, hqx, -, rfl⟩ | ⟨r, pid, -, -, hax, hqx, -, rfl⟩ |
    ⟨r, pid, -, hax, hqx, -, rfl⟩ | ⟨r, pid, -, hax, hqx, -, rfl⟩ <;>
  rcases hy with ⟨r', j', -, -, hay, hqy, -, rfl⟩ | ⟨r', j', -, -, hay, hqy, -, rfl⟩ |
    ⟨r', pid', -, -, hay, hqy, -, rfl⟩ | ⟨r', pid', -, -, hay, hqy, -, rfl⟩ |
    ⟨r', pid', -, -, hay, hqy, -, rfl⟩ | ⟨r', pid', -, -, hay, hqy, -, rfl⟩ |
    ⟨r', pid', -, hay, hqy, -, rfl⟩ | ⟨r', pid', -, hay, hqy, -, rfl⟩ <;>
  (rw [hqx] at hqy; simp [counterAddr, readyAddr, rsCounterAddr, symmSignalAddr] at hqy) <;>
  (try simp [Mode.AtomicFor, Scope.covers])
  · -- counter vs counter (same rank)
    rw [hax, hay]
    simp [Agent.rankOf, prodAgent, hqy]
  · -- ready store vs ready store (same rank)
    rw [hax, hay]
    cases keep <;> simp [Scope.covers, Agent.rankOf, prodAgent, hqy]
  · -- ready store vs ready wait (same rank)
    rw [hax, hay]
    cases keep <;> simp [Scope.covers, Agent.rankOf, prodAgent, ringAgent, hqy]
  · -- ready wait vs ready store (same rank)
    rw [hax, hay]
    cases keep <;> simp [Scope.covers, Agent.rankOf, prodAgent, ringAgent, hqy]
  · -- ready wait vs ready wait (same rank)
    rw [hax, hay]
    simp [Agent.rankOf, ringAgent, hqy]

/-! ### Segment access and footprint role classification -/

theorem seg_access {a : Agent} {R W : Set Addr} {p : Addr} {k : AccessKind} {m : Mode}
    (h : (Occurrence.segment a R W).access p k m) :
    m = .plain ∧ ((k = .load ∧ p ∈ R) ∨ (k = .store ∧ p ∈ W)) := by
  cases k <;> cases m <;> simp_all [Occurrence.access]

theorem foot_roleW {x : Who} {p : PC} {q : Addr} (h : footW x p q = Bool.true) :
    (∃ r : Fin 2, x = .ring r 0 ∧ p = .ring .r0ComputePub ∧ q = symmAddr (peerOf r) (peerOf r)) ∨
    (∃ r : Fin 2, x = .ring r 0 ∧ p = .ring .r1ComputePub ∧ q = outAddr r 0) ∨
    (∃ r j : Fin 2, x = .prod r j ∧ p = .prod .start ∧ q.space = .global r ∧ q.region = "input" ∧ q.offset / 2 = j) ∨
    (∃ r j : Fin 2, x = .prod r j ∧ p = .prod .ready ∧ q = counterAddr r) := by
  cases x with
  | ring r pid =>
    cases p with
    | prod _ => simp [footW] at h
    | ring s =>
      cases s <;> simp [footW, ringR0W, ringR1W] at h
      · exact .inl ⟨r, by rw [h.1], rfl, h.2⟩
      · exact .inr (.inl ⟨r, by rw [h.1], rfl, h.2⟩)
  | prod r j =>
    cases p with
    | ring _ => simp [footW] at h
    | prod s =>
      cases s <;> simp [footW, prodW, resetW, A2AConsumerCounter.counterAddr] at h
      · exact .inr (.inr (.inl ⟨r, j, rfl, rfl, h.1.1, h.1.2, h.2⟩))
      · exact .inr (.inr (.inr ⟨r, j, rfl, rfl, h⟩))

theorem foot_roleR {x : Who} {p : PC} {q : Addr} (h : footR x p q = Bool.true) :
    (∃ r : Fin 2, x = .ring r 0 ∧ (p = .ring .r0ComputePub ∨ p = .ring .r1ComputePub) ∧
      q.space = .global r ∧ q.region = "input") ∨
    (∃ r : Fin 2, x = .ring r 0 ∧ p = .ring .r1ComputePub ∧ q = symmAddr r r) ∨
    q.region = "gemm_out" := by
  cases x with
  | ring r pid =>
    cases p with
    | prod _ => simp [footR] at h
    | ring s =>
      cases s <;> simp [footR, ringR0R, ringR1R] at h
      · rcases h.2 with hq | hq <;>
          exact .inl ⟨r, by rw [h.1], .inl rfl, by rw [hq]; rfl, by rw [hq]; rfl⟩
      · rcases h.2 with (hq | hq) | hq
        · exact .inl ⟨r, by rw [h.1], .inr rfl, by rw [hq]; rfl, by rw [hq]; rfl⟩
        · exact .inl ⟨r, by rw [h.1], .inr rfl, by rw [hq]; rfl, by rw [hq]; rfl⟩
        · exact .inr (.inl ⟨r, by rw [h.1], rfl, hq⟩)
  | prod r j =>
    cases p with
    | ring _ => simp [footR] at h
    | prod s =>
      cases s <;> simp [footR, prodR] at h
      exact .inr (.inr h)

/-! ### Happens-before building blocks -/

theorem At.prog {h : History} {i : Nat} {P : Occurrence → Prop} {a : Agent} (at_ : At h i P)
    (hp : ∀ o, P o → o.program? = some a) : At h i (fun o => o.program? = some a) := by
  obtain ⟨o, ho, po⟩ := at_
  exact ⟨o, ho, hp o po⟩

theorem po_hb {keep : Bool} {w : CellWrites} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    (hi : At h i (fun o => o.program? = some a)) (hj : At h j (fun o => o.program? = some a)) (lt : i < j) :
    HB (launch keep w) h p i j := by
  obtain ⟨x, hx, ex⟩ := hi
  obtain ⟨y, hy, ey⟩ := hj
  exact .single ⟨x, y, hx, hy, lt, .inl ⟨a, ex, ey⟩⟩

theorem mem_hist {h : History} {k : Nat} {o : Occurrence} (hk : h[k]? = some o) : o ∈ h :=
  List.mem_of_getElem? hk

/-- **Reads-from on the producer counter (`counter[r]`).** -/
theorem rf_counter {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr}
    {r j j' : Fin 2} {q' q : Nat} (a : At s.history q' (IsPRmw r j')) (b : At s.history q (IsPRmw r j))
    (lt : q' < q) (nores : ∀ k, q' < k → k < q → ∀ j'', ¬ At s.history k (IsReset r j'')) :
    HB (launch keep w) s.history p q' q := by
  obtain ⟨x, hx, v, rfl⟩ := a
  obtain ⟨y, hy, v', rfl⟩ := b
  refine SyncEdge.hb_of_readsFrom (rel := (prodAgent r j', rmwEvent r)) (acq := (prodAgent r j, rmwEvent r))
    (c := .word (counterAddr r)) (m := .atomic .gpu .acqRel)
    ⟨.word (counterAddr r), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, rfl, rfl, rfl, rfl⟩
    (by rw [hx]; rfl) (by rw [hy]; rfl) rfl ⟨lt, fun k o h1 h2 hk => ?_, id⟩
  intro kd md hacc hwr
  rcases hh.occ o (mem_hist hk) with ⟨X, pX, R, W, rfl, -, hW⟩ | ⟨X, pX, hd, t, e, rfl, hg, he⟩
  · obtain ⟨-, hl | hs⟩ := seg_access hacc
    · rw [hl.1] at hwr; cases hwr
    · rcases foot_roleW (hW _ hs.2) with ⟨_, -, -, hq⟩ | ⟨_, -, -, hq⟩ | ⟨_, _, -, -, -, hq, -⟩ | ⟨r', j'', rfl, rfl, hq⟩
      · simp [counterAddr, symmAddr] at hq
      · simp [counterAddr, outAddr] at hq
      · simp [counterAddr] at hq
      · have hr : r = r' := Fin.ext (by simpa [counterAddr] using hq)
        subst hr
        exact (nores k h1 h2 j'' ⟨_, hk, R, W, rfl, hs.2⟩).elim
  · change (kd, counterAddr r, md) ∈ e.event.accesses at hacc
    rcases grp_access_cases hg he hacc with
      ⟨_, _, -, -, -, -, rfl, rfl⟩ | ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ |
      ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ |
      ⟨_, _, -, -, hq, -, -⟩ | ⟨_, _, -, -, hq, -, -⟩
    · exact ⟨rfl, _, _, rfl⟩
    all_goals simp [counterAddr, readyAddr, rsCounterAddr, symmSignalAddr] at hq

/-- **Reads-from on `ready[r]`.** -/
theorem rf_ready {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr}
    {r j pid : Fin 2} {z wt : Nat} (a : At s.history z (IsRdy keep r j))
    (b : At s.history wt (IsReadyW r pid)) (lt : z < wt) :
    HB (launch keep w) s.history p z wt := by
  have az := a
  obtain ⟨x, hx, v, rfl⟩ := a
  obtain ⟨y, hy, rfl⟩ := b
  refine SyncEdge.hb_of_readsFrom (rel := (prodAgent r j, readyEvent keep r))
    (acq := (ringAgent r pid, readyWaitEvent r))
    (c := .word (readyAddr r)) (m := .atomic (if keep then .sys else .gpu) .release)
    ⟨.word (readyAddr r), .atomic (if keep then .sys else .gpu) .release, .atomic .gpu .acquire,
      rfl, rfl, rfl, rfl, by cases keep <;> first | rfl | exact True.intro, rfl⟩
    (by rw [hx]; rfl) (by rw [hy]; rfl) rfl ⟨lt, fun k o h1 h2 hk => ?_, id⟩
  intro kd md hacc hwr
  rcases hh.occ o (mem_hist hk) with ⟨X, pX, R, W, rfl, -, hW⟩ | ⟨X, pX, hd, t, e, rfl, hg, he⟩
  · obtain ⟨-, hl | hs⟩ := seg_access hacc
    · rw [hl.1] at hwr; cases hwr
    · have := hW _ hs.2; rw [footW_ready] at this; cases this
  · change (kd, readyAddr r, md) ∈ e.event.accesses at hacc
    rcases grp_access_cases hg he hacc with
      ⟨_, _, -, -, -, hq, -, -⟩ | ⟨r', j', hd', -, -, hq, -, -⟩ | ⟨_, _, -, -, -, -, rfl, -⟩ |
      ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ |
      ⟨_, _, -, -, hq, -, -⟩ | ⟨_, _, -, -, hq, -, -⟩
    · simp [counterAddr, readyAddr] at hq
    · have hr : r = r' := Fin.ext (by simpa [readyAddr] using hq)
      subst hr
      have := rdy_one hh az ⟨_, hk, hd'⟩
      omega
    · cases hwr
    all_goals simp [readyAddr, rsCounterAddr, symmSignalAddr] at hq

/-- **Reads-from on the repaired round-0 ring counter (`rs_counter[r, peerOf r]`, `sys` `acq_rel`).** -/
theorem rf_rs_counter0 {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr}
    {r pid' pid : Fin 2} {q' q : Nat} (a : At s.history q' (IsRsRmw0 r pid'))
    (b : At s.history q (IsRsRmw0 r pid)) (lt : q' < q) :
    HB (launch keep w) s.history p q' q := by
  obtain ⟨x, hx, v, rfl⟩ := a
  obtain ⟨y, hy, v', rfl⟩ := b
  refine SyncEdge.hb_of_readsFrom (rel := (ringAgent r pid', rsRmwEvent r (peerOf r)))
    (acq := (ringAgent r pid, rsRmwEvent r (peerOf r)))
    (c := .word (rsCounterAddr r (peerOf r))) (m := .atomic .sys .acqRel)
    ⟨.word (rsCounterAddr r (peerOf r)), .atomic .sys .acqRel, .atomic .sys .acqRel,
      rfl, rfl, rfl, rfl, trivial, trivial⟩
    (by rw [hx]; rfl) (by rw [hy]; rfl) rfl ⟨lt, fun k o _ _ hk => ?_, id⟩
  intro kd md hacc hwr
  rcases hh.occ o (mem_hist hk) with ⟨X, pX, R, W, rfl, -, hW⟩ | ⟨X, pX, hd, t, e, rfl, hg, he⟩
  · obtain ⟨-, hl | hs⟩ := seg_access hacc
    · rw [hl.1] at hwr; cases hwr
    · have := hW _ hs.2; rw [footW_rsCounter] at this; cases this
  · change (kd, rsCounterAddr r (peerOf r), md) ∈ e.event.accesses at hacc
    rcases grp_access_cases hg he hacc with
      ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ |
      ⟨_, _, -, -, -, -, rfl, rfl⟩ | ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ |
      ⟨_, _, -, -, -, rfl, rfl⟩ | ⟨_, _, -, -, hq, -, -⟩
    · simp [rsCounterAddr, counterAddr] at hq
    · simp [rsCounterAddr, readyAddr] at hq
    · simp [rsCounterAddr, readyAddr] at hq
    · exact ⟨rfl, _, _, rfl⟩
    · simp [rsCounterAddr, symmSignalAddr] at hq
    · simp [rsCounterAddr, symmSignalAddr] at hq
    · exact ⟨rfl, _, _, rfl⟩
    · simp [rsCounterAddr, symmSignalAddr] at hq

/-- **Reads-from on `symm_signal[dst, dst]` (Question B edge).**
Under `reach := .ownRank`, `signal_op` (`.shmem .release`) pairs with `signal_wait_until`
(`.shmem .acquire`) on `p = symmAddr dst dst` because `p.space = .global dst = .global (ringAgent dst pid).rankOf`.
As noted in the module header (Question B), NVSHMEM 3.6.5 does not document this
`.shmem .release` payload-ordering reading of `signal_op` (E-NV10/E-NV27/E-NV3/E-NV8/E-NV28). -/
theorem rf_symm_signal {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s)
    {dst srcPid pid : Fin 2} {z wt : Nat}
    (a : At s.history z (IsSig0 (peerFin dst) srcPid)) (b : At s.history wt (IsR1Wait dst pid))
    (lt : z < wt) :
    HB (launch keep w) s.history (symmAddr dst dst) z wt := by
  have az := a
  have hpp : peerOf (peerFin dst).1 = dst.1 := by fin_cases dst <;> rfl
  obtain ⟨x, hx, v, rfl⟩ := a
  obtain ⟨y, hy, rfl⟩ := b
  have hev : sig0Event (peerFin dst) = .bump ⟨.word (symmSignalAddr dst dst), .set, 1, .shmem .release⟩ := by
    simp [sig0Event, hpp]
  refine SyncEdge.hb_of_readsFrom (rel := (ringAgent (peerFin dst) srcPid, sig0Event (peerFin dst)))
    (acq := (ringAgent dst pid, r1WaitEvent dst))
    (c := .word (symmSignalAddr dst dst)) (m := .shmem .release)
    ⟨.word (symmSignalAddr dst dst), .shmem .release, .shmem .acquire,
      by rw [hev]; rfl, rfl, rfl, rfl, .inr rfl⟩
    (by rw [hx]; rfl) (by rw [hy]; rfl) (by rw [hev]; rfl) ⟨lt, fun k o h1 h2 hk => ?_, id⟩
  intro kd md hacc hwr
  rcases hh.occ o (mem_hist hk) with ⟨X, pX, R, W, rfl, -, hW⟩ | ⟨X, pX, hd, t, e, rfl, hg, he⟩
  · obtain ⟨-, hl | hs⟩ := seg_access hacc
    · rw [hl.1] at hwr; cases hwr
    · have := hW _ hs.2; rw [footW_symmSignal] at this; cases this
  · change (kd, symmSignalAddr dst dst, md) ∈ e.event.accesses at hacc
    rcases grp_access_cases hg he hacc with
      ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ | ⟨_, _, -, -, -, hq, -, -⟩ |
      ⟨_, _, -, -, -, hq, -, -⟩ | ⟨r', pid', hsig', -, -, hq, -, -⟩ | ⟨_, _, -, -, -, -, rfl, -⟩ |
      ⟨_, _, -, -, hq, -, -⟩ | ⟨r', _, -, -, hq, -, -⟩
    · simp [symmSignalAddr, counterAddr] at hq
    · simp [symmSignalAddr, readyAddr] at hq
    · simp [symmSignalAddr, readyAddr] at hq
    · simp [symmSignalAddr, rsCounterAddr] at hq
    · simp only [symmSignalAddr, Addr.mk.injEq, Space.global.injEq] at hq
      have hr' : r' = peerFin dst := peerOf_eq_iff.mp hq.1.symm
      subst hr'
      have := sig0_one hh az ⟨_, hk, hsig'⟩
      omega
    · cases hwr
    · simp [symmSignalAddr, rsCounterAddr] at hq
    · simp only [symmSignalAddr, Addr.mk.injEq, Space.global.injEq] at hq
      exact (peerFin_ne r' (Fin.ext ((peerFin_val r').trans (hq.1.symm.trans hq.2.2)))).elim

/-! ### Complete happens-before chains -/

/-- **Producer → consumer `input` payload chain:**
`store(input) →po→ counter RMW →rf?→ counter RMW →po→ ready store →rf→ ready wait →po→ load(input)`. -/
theorem input_hb {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr}
    {r j pid : Fin 2} {iw ib : Nat} (hw : At s.history iw (IsInW r j)) (hb : At s.history ib (IsRingInR r pid)) :
    iw < ib ∧ HB (launch keep w) s.history p iw ib := by
  obtain ⟨wt, hwb, aw⟩ := hh.inR_readyw r pid ib hb
  obtain ⟨j1, z, hz, az⟩ := hh.readyw_rdy r pid wt aw
  obtain ⟨q1, hq1, a1, ho⟩ := hh.plast r j1 z (.inl az)
  have tail : HB (launch keep w) s.history p q1 ib :=
    ((po_hb (At.prog a1 (by rintro _ ⟨_, rfl⟩; rfl)) (At.prog az (by rintro _ ⟨_, rfl⟩; rfl)) hq1).trans
      (rf_ready hh az aw hz)).trans
      (po_hb (At.prog aw (by rintro _ rfl; rfl)) (At.prog hb (by rintro _ ⟨_, _, rfl, -⟩; rfl)) hwb)
  by_cases e : j = j1
  · subst e
    have hlt := hh.inw_rmw r j iw q1 hw a1
    exact ⟨by omega, (po_hb (At.prog hw (by rintro _ ⟨_, _, rfl, -⟩; rfl))
      (At.prog a1 (by rintro _ ⟨_, rfl⟩; rfl)) hlt).trans tail⟩
  · obtain ⟨q', hq', a', nores⟩ := ho j e
    have hlt := hh.inw_rmw r j iw q' hw a'
    exact ⟨by omega, ((po_hb (At.prog hw (by rintro _ ⟨_, _, rfl, -⟩; rfl))
      (At.prog a' (by rintro _ ⟨_, rfl⟩; rfl)) hlt).trans (rf_counter hh a' a1 hq' nores)).trans tail⟩

/-- **Producer counter reset chain:**
`RMW(j') →rf→ RMW(j) →po→ reset(j)`. -/
theorem reset_hb {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr}
    {r j j' : Fin 2} (hne : j ≠ j') {a b : Nat} (ha : At s.history a (IsReset r j))
    (hb : At s.history b (IsPRmw r j')) :
    b < a ∧ HB (launch keep w) s.history p b a := by
  obtain ⟨q, hqa, aq, ho⟩ := hh.plast r j a (.inr ha)
  obtain ⟨q', hq', a', nores⟩ := ho j' (Ne.symm hne)
  have e := hh.prmw_uniq r j' q' b a' hb
  subst e
  exact ⟨by omega, (rf_counter hh a' aq hq' nores).trans
    (po_hb (At.prog aq (by rintro _ ⟨_, rfl⟩; rfl)) (At.prog ha (by rintro _ ⟨_, _, rfl, -⟩; rfl)) hqa)⟩

/-- **Cross-rank ring `symm[dst, dst]` payload chain (Question B):**
`store(symm) →po→ rs_counter RMW (sys acq_rel) →rf?→ rs_counter RMW (sys acq_rel) →po→
signal_op (.shmem .release) →rf(.ownRank)→ signal_wait_until (.shmem .acquire) →po→ bias load(symm)`. -/
theorem symm_hb {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s)
    {dst : Fin 2} {iw ib : Nat}
    (hw : At s.history iw (IsSymW (peerFin dst) 0)) (hb : At s.history ib (IsSymR dst 0)) :
    iw < ib ∧ HB (launch keep w) s.history (symmAddr dst dst) iw ib := by
  obtain ⟨wt, hwb, aw⟩ := hh.symR_r1wait dst 0 ib hb
  obtain ⟨srcPid, z, hz, az⟩ := hh.r1wait_sig0 dst 0 wt aw
  obtain ⟨q1, hq1, a1, ho⟩ := hh.r0last (peerFin dst) srcPid z az
  have tail : HB (launch keep w) s.history (symmAddr dst dst) q1 ib :=
    ((po_hb (At.prog a1 (by rintro _ ⟨_, rfl⟩; rfl)) (At.prog az (by rintro _ ⟨_, rfl⟩; rfl)) hq1).trans
      (rf_symm_signal hh az aw hz)).trans
      (po_hb (At.prog aw (by rintro _ rfl; rfl)) (At.prog hb (by rintro _ ⟨_, _, rfl, -⟩; rfl)) hwb)
  by_cases e : (0 : Fin 2) = srcPid
  · subst e
    have hlt := hh.symw_rmw0 (peerFin dst) 0 iw q1 hw a1
    exact ⟨by omega, (po_hb (At.prog hw (by rintro _ ⟨_, _, rfl, -⟩; rfl))
      (At.prog a1 (by rintro _ ⟨_, rfl⟩; rfl)) hlt).trans tail⟩
  · obtain ⟨q', hq', a'⟩ := ho 0 e
    have hlt := hh.symw_rmw0 (peerFin dst) 0 iw q' hw a'
    exact ⟨by omega, ((po_hb (At.prog hw (by rintro _ ⟨_, _, rfl, -⟩; rfl))
      (At.prog a' (by rintro _ ⟨_, rfl⟩; rfl)) hlt).trans (rf_rs_counter0 hh a' a1 hq')).trans tail⟩

/-! ### Segment-segment conflict case split -/

theorem seg_pair {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {q : Addr} {a b : Nat}
    {X Y : Who} {pX pY : PC} {RX WX RY WY : Set Addr} (hXY : X ≠ Y)
    (ha : s.history[a]? = some (.segment X.agent RX WX)) (hb : s.history[b]? = some (.segment Y.agent RY WY))
    (hWX : ∀ c ∈ WX, footW X pX c = Bool.true) (hRY : ∀ c ∈ RY, footR Y pY c = Bool.true)
    (hWY : ∀ c ∈ WY, footW Y pY c = Bool.true) (hqa : q ∈ WX) (hqb : q ∈ RY ∨ q ∈ WY) :
    (a < b → HB (launch keep w) s.history q a b) ∧ (b < a → HB (launch keep w) s.history q b a) := by
  rcases foot_roleW (hWX q hqa) with ⟨r, rfl, rfl, rfl⟩ | ⟨r, rfl, rfl, rfl⟩ |
    ⟨r, j, rfl, rfl, hsp, hq1, hq2⟩ | ⟨r, j, rfl, rfl, rfl⟩
  · -- `symm[peerOf r, peerOf r]` written by `ring r 0` at `r0ComputePub`
    rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY _ hqb) with ⟨_, -, -, -, h⟩ | ⟨r', rfl, rfl, h⟩ | h
      · simp [symmAddr] at h
      · simp only [symmAddr, Addr.mk.injEq, Space.global.injEq] at h
        have hr : r = peerFin r' := peerOf_eq_iff.mp h.1
        subst hr
        have hpp : peerOf (peerFin r').1 = r'.1 := by fin_cases r' <;> rfl
        have hsym_eq : symmAddr (peerOf (peerFin r')) (peerOf (peerFin r')) = symmAddr r' r' := by
          simp [symmAddr, hpp]
        rw [hsym_eq]
        obtain ⟨lt, hb'⟩ := symm_hb (w := w) hh (dst := r')
          ⟨_, ha, RX, WX, rfl, _, hqa, rfl⟩ ⟨_, hb, RY, WY, rfl, _, hqb, rfl⟩
        exact ⟨fun _ => hb', fun hlt => absurd lt (by omega)⟩
      · simp [symmAddr] at h
    · rcases foot_roleW (hWY _ hqb) with ⟨r', rfl, -, h⟩ | ⟨_, -, -, h⟩ | ⟨_, _, -, -, -, h, -⟩ | ⟨_, _, -, -, h⟩
      · simp only [symmAddr, Addr.mk.injEq, Space.global.injEq] at h
        have hr : r = r' := by fin_cases r <;> fin_cases r' <;> simp [peerOf] at h ⊢
        subst hr; exact (hXY rfl).elim
      · simp [symmAddr, outAddr] at h
      · simp [symmAddr] at h
      · simp [symmAddr, counterAddr] at h
  · -- `output[r, 0]` written by `ring r 0` at `r1ComputePub`: never read, unique writer
    rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY _ hqb) with ⟨_, -, -, -, h⟩ | ⟨_, -, -, h⟩ | h <;> simp [outAddr, symmAddr] at h
    · rcases foot_roleW (hWY _ hqb) with ⟨_, -, -, h⟩ | ⟨r', rfl, -, h⟩ | ⟨_, _, -, -, -, h, -⟩ | ⟨_, _, -, -, h⟩
      · simp [outAddr, symmAddr] at h
      · have hr : r = r' := Fin.ext (by simpa [outAddr] using h)
        subst hr; exact (hXY rfl).elim
      · simp [outAddr] at h
      · simp [outAddr, counterAddr] at h
  · -- `input` cell written by `prod r j` at `.start`
    rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY q hqb) with ⟨r', rfl, -, hs', -⟩ | ⟨_, -, -, h⟩ | h
      · have hr : r = r' := by rw [hsp] at hs'; simp at hs'; exact Fin.ext hs'
        subst hr
        obtain ⟨lt, hb'⟩ := input_hb (w := w) (p := q) hh (r := r) (j := j) (pid := 0)
          ⟨_, ha, RX, WX, rfl, q, hqa, hq1⟩ ⟨_, hb, RY, WY, rfl, q, hqb, hq1⟩
        exact ⟨fun _ => hb', fun hlt => absurd lt (by omega)⟩
      · rw [h] at hq1; simp [symmAddr] at hq1
      · rw [hq1] at h; simp at h
    · rcases foot_roleW (hWY q hqb) with ⟨_, -, -, h⟩ | ⟨_, -, -, h⟩ | ⟨r', j', rfl, -, hs', -, ho'⟩ | ⟨_, _, -, -, h⟩
      · rw [h] at hq1; simp [symmAddr] at hq1
      · rw [h] at hq1; simp [outAddr] at hq1
      · have hr : r = r' := by rw [hsp] at hs'; simp at hs'; exact Fin.ext hs'
        have hj : j = j' := Fin.ext (hq2.symm.trans ho')
        subst hr hj; exact (hXY rfl).elim
      · rw [h] at hq1; simp [counterAddr] at hq1
  · -- `counter[r]` written by `prod r j` at `.ready`: at most one reset per rank
    rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY _ hqb) with ⟨_, -, -, -, h⟩ | ⟨_, -, -, h⟩ | h <;> simp [counterAddr, symmAddr] at h
    · rcases foot_roleW (hWY _ hqb) with ⟨_, -, -, h⟩ | ⟨_, -, -, h⟩ | ⟨_, _, -, -, -, h, -⟩ | ⟨r', j', rfl, rfl, h⟩
      · simp [counterAddr, symmAddr] at h
      · simp [counterAddr, outAddr] at h
      · simp [counterAddr] at h
      · have hr : r = r' := Fin.ext (by simpa [counterAddr] using h)
        subst hr
        have hj := plast_uniq hh (hh.plast r j a (.inr ⟨_, ha, RX, WX, rfl, hqa⟩))
          (hh.plast r j' b (.inr ⟨_, hb, RY, WY, rfl, hqb⟩))
        subst hj; exact (hXY rfl).elim

/-! ### Segment-issued conflict case split -/

private theorem seg_issued_order {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s)
    {p : Addr} {a b : Nat} {X Y : Who} {pX : PC} {RX WX : Set Addr} {ey : Emission}
    {kx ky : AccessKind} {my : Mode} (hXY : X ≠ Y)
    (ha : s.history[a]? = some (.segment X.agent RX WX))
    (hb : s.history[b]? = some (.issued Y.agent ey))
    (hRX : ∀ c ∈ RX, footR X pX c = Bool.true) (hWX : ∀ c ∈ WX, footW X pX c = Bool.true)
    (hka : (kx = .load ∧ p ∈ RX) ∨ (kx = .store ∧ p ∈ WX))
    (hky : (ky, p, my) ∈ ey.event.accesses) (hoy : OccOk keep (.issued Y.agent ey)) :
    b < a ∧ HB (launch keep w) s.history p b a := by
  have hseg_addr : p = counterAddr 0 ∨ p = counterAddr 1 →
      ∃ r j : Fin 2, X = .prod r j ∧ p = counterAddr r ∧ p ∈ WX := by
    intro hp
    rcases hka with ⟨-, hq⟩ | ⟨-, hq⟩
    · rcases foot_roleR (hRX p hq) with ⟨_, -, -, -, hr⟩ | ⟨_, -, -, hr⟩ | hr <;>
        rcases hp with rfl | rfl <;> simp [counterAddr, symmAddr] at hr
    · rcases foot_roleW (hWX p hq) with ⟨_, -, -, hr⟩ | ⟨_, -, -, hr⟩ | ⟨_, _, -, -, -, hr, -⟩ | ⟨r, j, rfl, -, hr⟩
      · rcases hp with rfl | rfl <;> simp [counterAddr, symmAddr] at hr
      · rcases hp with rfl | rfl <;> simp [counterAddr, outAddr] at hr
      · rcases hp with rfl | rfl <;> simp [counterAddr] at hr
      · exact ⟨r, j, rfl, hr, hq⟩
  have hnot_other : p.region = "ready" ∨ p.region = "rs_counter" ∨ p.region = "symm_signal" → False := by
    intro hreg
    rcases hka with ⟨-, hq⟩ | ⟨-, hq⟩
    · rcases foot_roleR (hRX p hq) with ⟨_, -, -, -, hr⟩ | ⟨_, -, -, hr⟩ | hr <;>
        rcases hreg with h1 | h1 | h1 <;> (try rw [hr] at h1) <;> simp [symmAddr] at h1
    · rcases foot_roleW (hWX p hq) with ⟨_, -, -, hr⟩ | ⟨_, -, -, hr⟩ | ⟨_, _, -, -, -, hr, -⟩ | ⟨_, _, -, -, hr⟩ <;>
        rcases hreg with h1 | h1 | h1 <;> (try rw [hr] at h1) <;> simp [symmAddr, outAddr, counterAddr] at h1
  rcases issued_acc hoy hky with
    ⟨r', j', hrmw, hay, -, rfl, -, -⟩ | ⟨_, _, -, -, -, rfl, -, -⟩ | ⟨_, _, -, -, -, rfl, -, -⟩ |
    ⟨_, _, -, -, -, rfl, -, -⟩ | ⟨_, _, -, -, -, rfl, -, -⟩ | ⟨_, _, -, -, -, rfl, -, -⟩ |
    ⟨_, _, -, -, rfl, -, -⟩ | ⟨_, _, -, -, rfl, -, -⟩
  · have hp01 : counterAddr r' = counterAddr 0 ∨ counterAddr r' = counterAddr 1 := by
      fin_cases r' <;> simp
    obtain ⟨r, j, rfl, hrc, hqW⟩ := hseg_addr hp01
    have hr : r = r' := Fin.ext (by simpa [counterAddr] using hrc.symm)
    subst hr
    have hY : Y = .prod r j' := Who.agent_inj hay
    subst hY
    have hne : j ≠ j' := fun e => hXY (by subst e; rfl)
    exact reset_hb hh hne ⟨_, ha, RX, WX, rfl, hqW⟩ ⟨_, hb, hrmw⟩
  · exact (hnot_other (.inl rfl)).elim
  · exact (hnot_other (.inl rfl)).elim
  · exact (hnot_other (.inr (.inl rfl))).elim
  · exact (hnot_other (.inr (.inr rfl))).elim
  · exact (hnot_other (.inr (.inr rfl))).elim
  · exact (hnot_other (.inr (.inl rfl))).elim
  · exact (hnot_other (.inr (.inr rfl))).elim

/-! ### Data-race freedom -/

-- `fsrc` and `wsrc` are the opaque A21 and A22 registrations; as for A15 and A20, the proof does not use them.
set_option linter.unusedVariables false in
/-- **D4 ring consumer launch: data-race free (`ring_drf`).**
On every interleaving of `RingConsumerSound.launch keep w` (4 repaired producers + 4 ring
consumer CTAs, 2 per rank `npid = 2`, under `reach := .ownRank`, for both `keep = false`
ordinary and `keep = true` persistent producers) from the launch registers (`hstart`),
zero producer counters (`CounterZero`), zero ring counters (`RsCounterZero`), clear ready
words (`ReadyClear`), and clear diagonal `symm_signal` words (`SymmSignalClear`), no two
accesses of one cell by different agents, one of them a write, are unordered by
happens-before unless they are atomic for each other.

**Question B:** the cross-rank `symm` payload edge (`rf_symm_signal`, used by `symm_hb`)
rests on VeriTile's signed `.shmem .release` / `.shmem .acquire` reading of `signal_op` and
`signal_wait_until` (`Mode.Pairs` under `.ownRank`), which NVSHMEM 3.6.5 does not document
(E-NV10/E-NV27/E-NV3/E-NV8/E-NV28). The two halves of that edge are the premises `fsrc`
(A21 `d4_ring_signal_fence_cumulative`: the writer side, the last arriver's `fence()` orders
every CTA's P2P writes before the signal) and `wsrc` (A22 `d4_ring_signal_wait_acquire`: the
reader side, loads after the wait see those writes). They are opaque; the proof does not use
their content. -/
theorem ring_drf {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (hr : ReadyClear init) (hs : SymmSignalClear init)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    DRF (launch keep w) init := by
  rintro sched f run ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, wr, natom, nhb⟩
  have hh := hinv_run hstart hz hrs hr hs run
  have Ox := hh.occ x (mem_hist hx)
  have Oy := hh.occ y (mem_hist hy)
  have prog : ∀ {o}, OccOk keep o → ∃ X : Who, o.program? = some X.agent := by
    intro o ho
    rcases ho with ⟨X, -, -, -, rfl, -⟩ | ⟨X, -, -, -, -, rfl, -⟩ <;> exact ⟨X, rfl⟩
  obtain ⟨X, hX⟩ := prog Ox
  obtain ⟨Y, hY⟩ := prog Oy
  by_cases hXY : X = Y
  · subst hXY; exact nhb (.single ⟨x, y, hx, hy, lt, .inl ⟨_, hX, hY⟩⟩)
  rcases Ox with ⟨X', pX, RX, WX, rfl, hRX, hWX⟩ | ⟨X', pX, hdx, tx, ex, rfl, hgx, hex⟩ <;>
    rcases Oy with ⟨Y', pY, RY, WY, rfl, hRY, hWY⟩ | ⟨Y', pY, hdy, ty, ey, rfl, hgy, hey⟩ <;>
    obtain rfl : X = X' := (Who.agent_inj (Option.some.inj hX)).symm <;>
    obtain rfl : Y = Y' := (Who.agent_inj (Option.some.inj hY)).symm
  · -- segment vs segment
    obtain ⟨-, hka⟩ := seg_access ax
    obtain ⟨-, hkb⟩ := seg_access ay
    rcases hka with ⟨rfl, hqa⟩ | ⟨rfl, hqa⟩
    · rcases hkb with ⟨rfl, hqb⟩ | ⟨rfl, hqb⟩
      · simp [AccessKind.writes] at wr
      · exact nhb ((seg_pair (w := w) hh (Ne.symm hXY) hy hx hWY hRX hWX hqb (.inl hqa)).2 lt)
    · exact nhb ((seg_pair (w := w) hh hXY hx hy hWX hRY hWY hqa (hkb.imp (·.2) (·.2))).1 lt)
  · -- segment vs issued
    obtain ⟨-, hka⟩ := seg_access ax
    change (k', p, m') ∈ ey.event.accesses at ay
    obtain ⟨hlt, _⟩ := seg_issued_order (w := w) hh hXY hx hy hRX hWX hka ay
      (.inr ⟨Y, pY, hdy, ty, ey, rfl, hgy, hey⟩)
    omega
  · -- issued vs segment
    obtain ⟨-, hkb⟩ := seg_access ay
    change (k, p, m) ∈ ex.event.accesses at ax
    obtain ⟨-, hhb⟩ := seg_issued_order (w := w) hh (Ne.symm hXY) hy hx hRY hWY hkb ax
      (.inr ⟨X, pX, hdx, tx, ex, rfl, hgx, hex⟩)
    exact nhb hhb
  · -- issued vs issued: always atomic for each other
    change (k, p, m) ∈ ex.event.accesses at ax
    change (k', p, m') ∈ ey.event.accesses at ay
    exact natom (issued_atomicFor (.inr ⟨X, pX, hdx, tx, ex, rfl, hgx, hex⟩)
      (.inr ⟨Y, pY, hdy, ty, ey, rfl, hgy, hey⟩) ax ay)

/-- Corollary of `ring_drf` taking the stronger `ReadyZero` and `SymmSignalZero` premises. -/
theorem ring_drf_zero {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (hr : ReadyZero init) (hs : SymmSignalZero init)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    DRF (launch keep w) init :=
  ring_drf hstart hz hrs (readyClear_of_zero hr) (symmSignalClear_of_zero hs) fsrc wsrc

#axiomsClean rf_rs_counter0
#axiomsClean rf_symm_signal
#axiomsClean input_hb
#axiomsClean symm_hb
#axiomsClean ring_drf
#axiomsClean ring_drf_zero
#print_trust_assumptions ring_drf
#print_trust_assumptions ring_drf_zero

end
end VeriTile.Bench.MoeReduceRS.RingConsumerDRF
