import bench.dist.tutorials.T08.Proofs.K21RepairedRingStep
import bench.dist.tutorials.T08.Proofs.RingHandoff

/-!
# Tutorial 08: Launch-Level Theorems for Our Own Newly Written Single-CTA Fused Ring, Not the Upstream Form (#1859)

Proves all launch-level distributed correctness, safety, and progress theorems for
`repairedRingLaunch w vals` (`reach := .ownRank`), whose 4 ring consumer CTAs execute
the verbatim compiled `K21RepairedRing.compiledRingBody` (`ring_reduce_scatter_fused_kernel`,
**our own newly written single-CTA fused ring, not the upstream form** from pinned
`Triton-distributed@7908e4ea`), sitting **beside** the unchanged signed T08 model rows
(`179–185`, `RingHandoff.lean`):

- `repairedRing_drf`: `DRF` over every reachable prefix (including NBI transfer
  source-lifetime safety across all 12 transfers and 36 CTAs under `reach := .ownRank`).
- `repairedRing_no_fault`: `¬ Fault` on every reachable state.
- `repairedRing_safe`: `Safe` (`SoundLaunch ∧ DRF ∧ ¬ Fault`).
- `repairedRing_can_complete_from_every_prefix`: deadlock-freedom from every reachable prefix.
- `repairedRing_completes`: existence of a race-free completing schedule.
- `repairedRing_implements_all` & `repairedRing_gemm_reduce_scatter`: exact signed S7
  `gemmReduceScatter` output relation on all 4 ranks × 2 columns plus untouched-cell frame
  (under dtype-erased S3 real `bf16` semantics; no hardware floating-point rounding claim).
- `repairedRing_launch_correct`: single combined launch-level root bundling
  `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix` for S7 `gemmReduceScatter`.

Every headline theorem passes `#axiomsClean` (standard axioms only) and pins
`#guard_msgs in #print_trust_assumptions` (`t08_ring_wait_acquire (semantic source)` on
`repairedRing_launch_correct` per owner list 43 item 10 option (a), and `none` on the
A24-free auxiliary theorems) with zero `CountingEdge`s and zero ML1 `.atomic .sys` sites.
-/

namespace VeriTile.Bench.T08.K21RepairedRingLaunch

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Bench.T08.K21RepairedRing
open scoped BigOperators

noncomputable section

/-! ## `InFlight` helper -/

private theorem countP_le_one_of_unique' {α : Type} (p : α → Bool) (xs : List α)
    (huniq : ∀ i j : Nat, ∀ a b, xs[i]? = some a → xs[j]? = some b → p a = Bool.true → p b = Bool.true → i = j) :
    xs.countP p ≤ 1 := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    rw [List.countP_cons]
    by_cases hx : p x = Bool.true
    · rw [hx]; simp only [↓reduceIte]
      have hrest : rest.countP p = 0 := by
        rw [List.countP_eq_zero]
        intro y hy
        obtain ⟨k, hk, hget⟩ := List.mem_iff_getElem.mp hy
        intro hpy
        have h0 := huniq 0 (k + 1) x y rfl (by simp [List.getElem?_eq_getElem hk, hget]) hx hpy
        omega
      omega
    · have hx' : p x = Bool.false := Bool.eq_false_iff.mpr hx
      rw [hx']; simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact ih (fun i j a b hi hj pa pb => by
        have := huniq (i + 1) (j + 1) a b (by simpa using hi) (by simpa using hj) pa pb
        omega)

private theorem countP_filterMap_le_countP' {α β : Type} (f : α → Option β) (p : β → Bool) (xs : List α) :
    (xs.filterMap f).countP p ≤ xs.countP (fun a => match f a with | some b => p b | none => Bool.false) := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    cases hfx : f x with
    | none => simp [hfx]; exact ih
    | some b =>
      simp only [List.filterMap_cons, hfx, List.countP_cons]
      cases p b <;> simp <;> omega

private theorem countP_filterMap_pos_of_mem' {α β : Type} (f : α → Option β) (p : β → Bool)
    {xs : List α} {i : Nat} {a : α} {b : β}
    (hi : xs[i]? = some a) (hfa : f a = some b) (hpb : p b = Bool.true) :
    1 ≤ (xs.filterMap f).countP p := by
  have hmem : b ∈ xs.filterMap f := List.mem_filterMap.mpr ⟨a, List.mem_of_getElem? hi, hfa⟩
  exact List.countP_pos_iff.mpr ⟨b, hmem, hpb⟩

theorem rep_not_inFlight_of_xfer {w vals init st c} (inv : RepInvAt w vals init st c) {p : Addr}
    (hfree : ∀ (r : Fin 4) (h' : Fin 3) (sIdx : Nat),
      st.xfer r h' = .inFlight sIdx → p ∉ (flatRingTransfer r h').dst) :
    ¬ InFlight c.trace p := by
  rintro ⟨t, hpos, hpDst⟩
  have hinitPos : 0 < c.trace.countP (fun x => decide (x.2 = .initiate t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨ae, haeMem, haeEq⟩ := List.countP_pos_iff.mp hinitPos
  have htEq : ae.2 = .initiate t := of_decide_eq_true haeEq
  obtain ⟨occ, hoccMem, hoccEv⟩ := List.mem_filterMap.mp haeMem
  obtain ⟨j, hjLt, hjGet⟩ := List.mem_iff_getElem.mp hoccMem
  have hj : c.history[j]? = some occ := by rw [List.getElem?_eq_getElem hjLt, hjGet]
  rcases inv.histAllowed j occ hj with ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ |
      ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
      ⟨r', h', rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
  · simp [Occurrence.event?] at hoccEv
  · simp [Occurrence.event?] at hoccEv
  · simp [Occurrence.event?, prodRmwEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?, prodSetEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?] at hoccEv
  · simp [Occurrence.event?] at hoccEv
  · simp [Occurrence.event?, waitInEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?, waitRedEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?, flatPutEmit] at hoccEv
    rw [← hoccEv] at htEq; cases htEq
    rcases inv.uniqInit j r' h' hj with hinf | ⟨dIdx, hdel⟩
    · exact hfree r' h' j hinf hpDst
    · have hle1 : c.trace.countP (fun x => decide (x.2 = .initiate (flatRingTransfer r' h'))) ≤ 1 := by
        refine Nat.le_trans (countP_filterMap_le_countP' Occurrence.event? _ c.history) ?_
        apply countP_le_one_of_unique'
        intro i1 i2 a1 a2 hi1 hi2 hp1 hp2
        have hmatch : ∀ (idx : Nat) (x : Occurrence), c.history[idx]? = some x →
            (∃ b, x.event? = some b ∧ b.2 = .initiate (flatRingTransfer r' h')) → idx = j := by
          intro idx x hidx ⟨b, hxb, hbEq⟩
          rcases inv.histAllowed idx x hidx with ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ |
              ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
              ⟨r2, h2, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
          · simp [Occurrence.event?] at hxb
          · simp [Occurrence.event?] at hxb
          · simp [Occurrence.event?, prodRmwEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?, prodSetEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?] at hxb
          · simp [Occurrence.event?] at hxb
          · simp [Occurrence.event?, waitInEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?, waitRedEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?, flatPutEmit] at hxb; subst hxb
            obtain ⟨rfl, rfl⟩ := flatRingTransfer_inj (Event.initiate.inj hbEq)
            rcases inv.uniqInit idx r2 h2 hidx with hinf' | ⟨_, hdel'⟩
            · rw [hdel] at hinf'; cases hinf'
            · rw [hdel] at hdel'; cases hdel'; rfl
          · simp [Occurrence.event?, syncBumpEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?, syncWaitEmit] at hxb; subst hxb; cases hbEq
          · simp [Occurrence.event?] at hxb; subst hxb; cases hbEq
        have hex1 : ∃ b, a1.event? = some b ∧ b.2 = .initiate (flatRingTransfer r' h') := by
          cases h : a1.event? with
          | none => simp [h] at hp1
          | some b => simp [h] at hp1; exact ⟨b, rfl, hp1⟩
        have hex2 : ∃ b, a2.event? = some b ∧ b.2 = .initiate (flatRingTransfer r' h') := by
          cases h : a2.event? with
          | none => simp [h] at hp2
          | some b => simp [h] at hp2; exact ⟨b, rfl, hp2⟩
        exact (hmatch i1 a1 hi1 hex1).trans (hmatch i2 a2 hi2 hex2).symm
      obtain ⟨hdGet, _⟩ := inv.histXferDeliv r' h' j dIdx hdel
      have hcomp1 : 1 ≤ c.trace.countP (fun x => decide (x.2 = .complete (flatRingTransfer r' h'))) :=
        countP_filterMap_pos_of_mem' Occurrence.event? _ hdGet rfl (by simp)
      unfold Transfer.pending at hpos
      omega
  · simp [Occurrence.event?, syncBumpEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?, syncWaitEmit] at hoccEv; rw [← hoccEv] at htEq; cases htEq
  · simp [Occurrence.event?] at hoccEv; rw [← hoccEv] at htEq; cases htEq

/-! ## Data-race freedom (`repairedRing_drf`, under `reach := .ownRank`) -/

/-- Classify every non-atomic-for-each-other access in `RepAllowedOcc`: every access is either
atomic/shmem on a control word (atomic with all other accesses to that word) or a plain access
on `flatInAddr`, `flatRedAddr`, or `outAddr`. -/
private theorem classify_access {occ : Occurrence} (h : RepAllowedOcc occ) {p : Addr} {k : AccessKind} {m : Mode}
    (hacc : occ.access p k m) :
    (∃ r s q, p = flatInAddr r s q ∧ m = .plain ∧
      ((occ = .segment (prod r s q) ∅ {flatInAddr r s q} ∧ k = .store) ∨
       (s = segOf r ⟨0, by decide⟩ ∧ k = .load ∧ ∃ sI, occ = .delivered (ring r) (flatRingTransfer r ⟨0, by decide⟩) sI) ∨
       (k = .load ∧ ∃ k' : Fin 3, segOf r ⟨k'.val + 1, by omega⟩ = s ∧
         occ = .segment (ring r)
           {flatInAddr r s Bool.false, flatInAddr r s Bool.true, flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}
           (if k'.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
            else {flatRedAddr r s Bool.false, flatRedAddr r s Bool.true})))) ∨
    (∃ (r : Fin 4) (k' : Fin 3) (q : Bool), p = flatRedAddr r (segOf r ⟨k'.val + 1, by omega⟩) q ∧ m = .plain ∧
      ((k = .store ∧ ∃ sI, occ = .delivered (ring (fromRank r)) (flatRingTransfer (fromRank r) k') sI) ∨
       (occ = .segment (ring r)
          {flatInAddr r (segOf r ⟨k'.val + 1, by omega⟩) Bool.false,
           flatInAddr r (segOf r ⟨k'.val + 1, by omega⟩) Bool.true,
           flatRedAddr r (segOf r ⟨k'.val + 1, by omega⟩) Bool.false,
           flatRedAddr r (segOf r ⟨k'.val + 1, by omega⟩) Bool.true}
          (if k'.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
           else {flatRedAddr r (segOf r ⟨k'.val + 1, by omega⟩) Bool.false,
                 flatRedAddr r (segOf r ⟨k'.val + 1, by omega⟩) Bool.true}) ∧
        (k = .load ∨ (k = .store ∧ k'.val < 2))) ∨
       (k = .load ∧ ∃ (k2 : Fin 2) (sI : Nat), k'.val = k2.val ∧
         occ = .delivered (ring r) (flatRingTransfer r ⟨k2.val + 1, by omega⟩) sI))) ∨
    (∃ r q, p = outAddr r q ∧ m = .plain ∧ k = .store ∧
      occ = .segment (ring r)
        {flatInAddr r r Bool.false, flatInAddr r r Bool.true, flatRedAddr r r Bool.false, flatRedAddr r r Bool.true}
        {outAddr r Bool.false, outAddr r Bool.true}) ∨
    (∃ r s, p = cntAddr r s ∧ occ.owner.rankOf = r.val ∧ m = .atomic .gpu .acqRel) ∨
    (∃ r s, p = inFlagAddr r s ∧ occ.owner.rankOf = r.val ∧ (m = .atomic .gpu .release ∨ m = .atomic .gpu .acquire)) ∨
    (∃ r s, p = redFlagAddr r s ∧ (m = .shmem .release ∨ m = .shmem .acquire)) := by
  rcases h with ⟨r, s, q, rfl⟩ | ⟨r, s, q, rfl⟩ | ⟨r, s, q, rfl⟩ | ⟨r, s, q, rfl⟩ |
      ⟨r, rfl⟩ | ⟨r, k', rfl⟩ | ⟨r, k', rfl⟩ | ⟨r, k', rfl⟩ | ⟨r, h', rfl⟩ |
      ⟨r, rfl⟩ | ⟨r, rnd, rfl⟩ | ⟨r, h', sI, rfl⟩
  · -- prodStore
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
    subst hacc; left; exact ⟨r, s, q, rfl, rfl, Or.inl ⟨rfl, rfl⟩⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · -- prodRmwEmit
    simp only [Occurrence.access, prodRmwEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    right; right; right; left; exact ⟨r, s, rfl, rfl, rfl⟩
  · -- prodSetEmit
    simp only [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (by right; right; left; exact ⟨r, s, rfl, rfl, Or.inl rfl⟩))
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · -- ring K21
    cases k with
    | load =>
      cases m <;> simp [Occurrence.access] at hacc
      rcases hacc with rfl | rfl | rfl | rfl
      · left; exact ⟨r, segOf r ⟨k'.val + 1, by omega⟩, Bool.false, rfl, rfl, Or.inr (Or.inr ⟨rfl, k', rfl, rfl⟩)⟩
      · left; exact ⟨r, segOf r ⟨k'.val + 1, by omega⟩, Bool.true, rfl, rfl, Or.inr (Or.inr ⟨rfl, k', rfl, rfl⟩)⟩
      · right; left; exact ⟨r, k', Bool.false, rfl, rfl, Or.inr (Or.inl ⟨rfl, Or.inl rfl⟩)⟩
      · right; left; exact ⟨r, k', Bool.true, rfl, rfl, Or.inr (Or.inl ⟨rfl, Or.inl rfl⟩)⟩
    | store =>
      cases m <;> simp [Occurrence.access] at hacc
      by_cases hk2 : k'.val = 2
      · simp only [hk2, ↓reduceIte, Set.mem_insert_iff, Set.mem_singleton_iff] at hacc
        have hseg3 : segOf r ⟨2 + 1, by decide⟩ = r := segOf_last r
        rcases hacc with rfl | rfl
        · right; right; left; exact ⟨r, Bool.false, rfl, rfl, rfl, by simp only [hk2, ↓reduceIte, hseg3]⟩
        · right; right; left; exact ⟨r, Bool.true, rfl, rfl, rfl, by simp only [hk2, ↓reduceIte, hseg3]⟩
      · simp only [hk2, ↓reduceIte, Set.mem_insert_iff, Set.mem_singleton_iff] at hacc
        have hlt2 : k'.val < 2 := by omega
        rcases hacc with rfl | rfl
        · right; left; exact ⟨r, k', Bool.false, rfl, rfl, Or.inr (Or.inl ⟨rfl, Or.inr ⟨rfl, hlt2⟩⟩)⟩
        · right; left; exact ⟨r, k', Bool.true, rfl, rfl, Or.inr (Or.inl ⟨rfl, Or.inr ⟨rfl, hlt2⟩⟩)⟩
    | update => cases m <;> simp [Occurrence.access] at hacc
  · -- waitInEmit
    simp only [Occurrence.access, waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (by right; right; left; exact ⟨r, segOf r k', rfl, rfl, Or.inr rfl⟩))
  · -- waitRedEmit
    simp only [Occurrence.access, waitRedEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    right; right; right; right; right; exact ⟨r, segOf r ⟨k'.val + 1, by omega⟩, rfl, Or.inr rfl⟩
  · simp [Occurrence.access, flatPutEmit, flatRingTransfer, Event.accesses] at hacc
  · simp [Occurrence.access, syncBumpEmit, Event.accesses, Bump.accesses] at hacc
  · simp [Occurrence.access, syncWaitEmit, Event.accesses] at hacc
  · -- delivered
    simp only [Occurrence.access, flatRingTransfer, Event.accesses, Bump.accesses,
      Option.map_some, Option.getD_some, List.map_cons, List.map_nil, List.mem_append,
      List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hacc
    rcases hacc with ((⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩) | hsrc) | ⟨_, rfl, rfl⟩
    · right; left
      have hseg : segOf (toRank r) ⟨h'.val + 1, by omega⟩ = segOf r ⟨h'.val, by omega⟩ := by
        have := segOf_fromRank (toRank r) h'; rw [fromRank_toRank r] at this; exact this.symm
      refine ⟨toRank r, h', Bool.false, by rw [hseg], rfl, Or.inl ⟨rfl, sI, by rw [fromRank_toRank r]⟩⟩
    · right; left
      have hseg : segOf (toRank r) ⟨h'.val + 1, by omega⟩ = segOf r ⟨h'.val, by omega⟩ := by
        have := segOf_fromRank (toRank r) h'; rw [fromRank_toRank r] at this; exact this.symm
      refine ⟨toRank r, h', Bool.true, by rw [hseg], rfl, Or.inl ⟨rfl, sI, by rw [fromRank_toRank r]⟩⟩
    · by_cases hh0 : h'.val = 0
      · simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hsrc
        have hhEq : h' = ⟨0, by decide⟩ := Fin.ext hh0; subst hhEq
        rcases hsrc with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
        · left; exact ⟨r, segOf r ⟨0, by decide⟩, Bool.false, rfl, rfl, Or.inr (Or.inl ⟨rfl, rfl, sI, rfl⟩)⟩
        · left; exact ⟨r, segOf r ⟨0, by decide⟩, Bool.true, rfl, rfl, Or.inr (Or.inl ⟨rfl, rfl, sI, rfl⟩)⟩
      · simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hsrc
        have hpos : 0 < h'.val := Nat.pos_of_ne_zero hh0
        let k2 : Fin 2 := ⟨h'.val - 1, by have := h'.isLt; omega⟩
        have hkEq : h' = ⟨k2.val + 1, by have := k2.isLt; omega⟩ := Fin.ext (by dsimp [k2]; omega)
        have hidx : (⟨k2.val + 1, by have := k2.isLt; omega⟩ : Fin 4) = ⟨h'.val, by have := h'.isLt; omega⟩ :=
          Fin.ext (by dsimp [k2]; omega)
        rcases hsrc with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
        · right; left
          exact ⟨r, ⟨k2.val, by omega⟩, Bool.false, by dsimp only; rw [hidx], rfl,
            Or.inr (Or.inr ⟨rfl, k2, sI, rfl, by rw [← hkEq]⟩)⟩
        · right; left
          exact ⟨r, ⟨k2.val, by omega⟩, Bool.true, by dsimp only; rw [hidx], rfl,
            Or.inr (Or.inr ⟨rfl, k2, sI, rfl, by rw [← hkEq]⟩)⟩
    · right; right; right; right; right
      exact ⟨toRank r, segOf r ⟨h'.val, by omega⟩, rfl, Or.inl rfl⟩

/-- Data-race freedom (`DRF`) of `repairedRingLaunch w vals` (`reach := .ownRank`) over every
reachable prefix from `ClearedRingFlags init ∧ RepairedRingEnv init`. Zero trust assumptions. -/
theorem repairedRing_drf {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init) :
    DRF (repairedRingLaunch w vals) init := by
  intro sched final run
  obtain ⟨st, inv⟩ := rep_run_inv hClr hEnv run
  rintro ⟨i, j, x, y, p, kx, ky, mx, my, hlt, hi, hj, haccX, haccY, hwr, hnotAt, hnotHB⟩
  have hcx := classify_access (inv.histAllowed i x hi) haccX
  have hcy := classify_access (inv.histAllowed j y hj) haccY
  -- Control words (`cnt`, `in_flag`, `red_flag`) are always `Mode.AtomicFor` each other
  rcases hcx with ⟨r1, s1, q1, rfl, _, hxIn⟩ | ⟨r1, k1, q1, rfl, _, hxRed⟩ | ⟨r1, q1, rfl, _, _, hxOut⟩ |
      ⟨r1, s1, rfl, hrk1, rfl⟩ | ⟨r1, s1, rfl, hrk1, hm1⟩ | ⟨r1, s1, rfl, hm1⟩
  · -- `p = flatInAddr r1 s1 q1`
    rcases hcy with ⟨r2, s2, q2, hpEq, _, hyIn⟩ | ⟨_, _, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _, _, _⟩ |
        ⟨_, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _⟩
    · obtain ⟨rfl, rfl, rfl⟩ := flatInAddr_inj hpEq
      rcases hxIn with ⟨rfl, _⟩ | ⟨hs0, rfl, sIx, rfl⟩ | ⟨rfl, k1, hs1, rfl⟩
      · -- `x` is prodStore (`r1, s1, q1`), `y` must be reader (deliv0 or K21) since prodStore is unique!
        rcases hyIn with ⟨rfl, _⟩ | ⟨hs0, _, sIy, rfl⟩ | ⟨_, k2, hs2, rfl⟩
        · have := inv.ordProdStoreUnique i j r1 s1 q1 hi hj; omega
        · subst hs0
          have hdel := inv.uniqDeliv j r1 ⟨0, by decide⟩ sIy hj
          have hinit := inv.histXferInit r1 ⟨0, by decide⟩ sIy (Or.inr ⟨j, hdel⟩)
          have hgeP : repPutDonePh ⟨0, by decide⟩ ≤ (st.stR r1).val := by
            by_contra hltP; have := (inv.xferNotStarted r1 ⟨0, by decide⟩).mp (Nat.lt_of_not_le hltP)
            rw [hdel] at this; cases this
          obtain ⟨iWI, hiWI, hBothWI⟩ := inv.histWaitIn r1 ⟨0, by decide⟩ (by simp [repWaitInDonePh, repPutDonePh] at hgeP ⊢; omega)
          obtain ⟨iS, hiS, hHB1⟩ := hBothWI q1
          have := inv.ordProdStoreUnique i iS r1 (segOf r1 ⟨0, by decide⟩) q1 hi hiS; subst this
          have h12 : RingHB (repairedRingLaunch w vals) final.history (flatInAddr r1 (segOf r1 ⟨0, by decide⟩) q1) iWI sIy :=
            hb_of_programOrder hiWI hinit (inv.ordWaitInBeforeInit0 iWI sIy r1 hiWI hinit) rfl rfl
          have h23 : RingHB (repairedRingLaunch w vals) final.history (flatInAddr r1 (segOf r1 ⟨0, by decide⟩) q1) sIy j :=
            hb_of_delivery hinit hj (inv.histXferDeliv r1 ⟨0, by decide⟩ sIy j hdel).2 rfl
          exact hnotHB (((hHB1 _).trans h12).trans h23).toHB
        · subst hs2
          have hgeK := inv.uniqK21 j r1 k2 hj
          have hgeWI : repWaitInDonePh ⟨k2.val + 1, by omega⟩ ≤ (st.stR r1).val := by
            fin_cases k2 <;> simp [repWaitInDonePh, repK21DonePh] at hgeK ⊢ <;> omega
          obtain ⟨iWI, hiWI, hBothWI⟩ := inv.histWaitIn r1 ⟨k2.val + 1, by omega⟩ hgeWI
          obtain ⟨iS, hiS, hHB1⟩ := hBothWI q1
          have := inv.ordProdStoreUnique i iS r1 _ q1 hi hiS; subst this
          have h12 : RingHB (repairedRingLaunch w vals) final.history (flatInAddr r1 (segOf r1 ⟨k2.val + 1, by omega⟩) q1) iWI j :=
            hb_of_programOrder hiWI hj (inv.ordWaitInBeforeK21 iWI j r1 k2 hiWI hj) rfl rfl
          exact hnotHB ((hHB1 _).trans h12).toHB
      · -- `x` is deliv0 (`.load`), so `y` must write (`prodStore`) -> impossible because `i < j` contradicts `prodStore < deliv0`!
        rcases hyIn with ⟨rfl, _⟩ | ⟨_, rfl, _, _⟩ | ⟨rfl, _, _, _⟩
        · subst hs0
          have hdel := inv.uniqDeliv i r1 ⟨0, by decide⟩ sIx hi
          have hinit := inv.histXferInit r1 ⟨0, by decide⟩ sIx (Or.inr ⟨i, hdel⟩)
          have hgeP : repPutDonePh ⟨0, by decide⟩ ≤ (st.stR r1).val := by
            by_contra hltP; have := (inv.xferNotStarted r1 ⟨0, by decide⟩).mp (Nat.lt_of_not_le hltP)
            rw [hdel] at this; cases this
          obtain ⟨iWI, hiWI, hBothWI⟩ := inv.histWaitIn r1 ⟨0, by decide⟩ (by simp [repWaitInDonePh, repPutDonePh] at hgeP ⊢; omega)
          obtain ⟨iS, hiS, hHB1⟩ := hBothWI q1
          have := inv.ordProdStoreUnique j iS r1 (segOf r1 ⟨0, by decide⟩) q1 hj hiS; subst this
          have hlt1 := (hHB1 (flatInAddr r1 (segOf r1 ⟨0, by decide⟩) q1)).toHB.lt
          have hlt2 := inv.ordWaitInBeforeInit0 iWI sIx r1 hiWI hinit
          have hlt3 := (inv.histXferDeliv r1 ⟨0, by decide⟩ sIx i hdel).2
          omega
        · simp [AccessKind.writes] at hwr
        · simp [AccessKind.writes] at hwr
      · -- `x` is K21 (`.load`), so `y` must write (`prodStore`) -> impossible because `prodStore < K21`!
        rcases hyIn with ⟨rfl, _⟩ | ⟨_, rfl, _, _⟩ | ⟨rfl, _, _, _⟩
        · subst hs1
          have hgeK := inv.uniqK21 i r1 k1 hi
          have hgeWI : repWaitInDonePh ⟨k1.val + 1, by omega⟩ ≤ (st.stR r1).val := by
            fin_cases k1 <;> simp [repWaitInDonePh, repK21DonePh] at hgeK ⊢ <;> omega
          obtain ⟨iWI, hiWI, hBothWI⟩ := inv.histWaitIn r1 ⟨k1.val + 1, by omega⟩ hgeWI
          obtain ⟨iS, hiS, hHB1⟩ := hBothWI q1
          have := inv.ordProdStoreUnique j iS r1 _ q1 hj hiS; subst this
          have hlt1 := (hHB1 (flatInAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) q1)).toHB.lt
          have hlt2 := inv.ordWaitInBeforeK21 iWI i r1 k1 hiWI hi
          omega
        · simp [AccessKind.writes] at hwr
        · simp [AccessKind.writes] at hwr
    · exact (flatInAddr_ne_flatRedAddr _ _ _ _ _ _ hpEq).elim
    · exact (flatInAddr_ne_outAddr _ _ _ _ _ hpEq).elim
    · exact (flatInAddr_ne_cntAddr _ _ _ _ _ hpEq).elim
    · exact (flatInAddr_ne_inFlagAddr _ _ _ _ _ hpEq).elim
    · exact (flatInAddr_ne_redFlagAddr _ _ _ _ _ hpEq).elim
  · -- `p = flatRedAddr r1 (segOf r1 (k1+1)) q1` (note `p.space = .global r1.val`!)
    rcases hcy with ⟨_, _, _, hpEq, _, _⟩ | ⟨r2, k2, q2, hpEq, _, hyRed⟩ | ⟨_, _, hpEq, _, _, _⟩ |
        ⟨_, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _⟩
    · exact (flatInAddr_ne_flatRedAddr _ _ _ _ _ _ hpEq.symm).elim
    · obtain ⟨rfl, hsEq, rfl⟩ := flatRedAddr_inj hpEq
      have hkEq : k1 = k2 := by
        have := congrArg (stageOf r1) hsEq; rw [stageOf_segOf, stageOf_segOf] at this
        exact Fin.ext (by simpa using congrArg Fin.val this)
      subst hkEq
      let pRed := flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) q1
      -- Helper: delivered (fromRank r1, k1) is RingHB-before K21 (r1, k1) for `pRed`!
      have hDelBeforeK21 : ∀ iD iK sI,
          final.history[iD]? = some (.delivered (ring (fromRank r1)) (flatRingTransfer (fromRank r1) k1) sI) →
          final.history[iK]? = some (.segment (ring r1)
            {flatInAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.false,
             flatInAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.true,
             flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.false,
             flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.true}
            (if k1.val = 2 then {outAddr r1 Bool.false, outAddr r1 Bool.true}
             else {flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.false,
                   flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.true})) →
          RingHB (repairedRingLaunch w vals) final.history pRed iD iK := by
        intro iD iK sI hiD hiK
        have hdel := inv.uniqDeliv iD (fromRank r1) k1 sI hiD
        have hgeK := inv.uniqK21 iK r1 k1 hiK
        have hgeWR : repWaitRedDonePh k1 ≤ (st.stR r1).val := by
          fin_cases k1 <;> simp [repWaitRedDonePh, repK21DonePh] at hgeK ⊢ <;> omega
        obtain ⟨iWR, sI', dI', hdel', hiWR, hHB1⟩ := inv.histWaitRed r1 k1 hgeWR
        rw [hdel] at hdel'; cases hdel'
        have h12 : RingHB (repairedRingLaunch w vals) final.history pRed iWR iK :=
          hb_of_programOrder hiWR hiK (inv.ordWaitRedBeforeK21 iWR iK r1 k1 hiWR hiK) rfl rfl
        exact (hHB1 pRed rfl).trans h12
      -- Helper: K21 (r1, k1) is RingHB-before delivOut (r1, k2+1) for `pRed`!
      have hK21BeforeDelOut : ∀ iK iOut (k2 : Fin 2) sI, k1.val = k2.val →
          final.history[iK]? = some (.segment (ring r1)
            {flatInAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.false,
             flatInAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.true,
             flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.false,
             flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.true}
            (if k1.val = 2 then {outAddr r1 Bool.false, outAddr r1 Bool.true}
             else {flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.false,
                   flatRedAddr r1 (segOf r1 ⟨k1.val + 1, by omega⟩) Bool.true})) →
          final.history[iOut]? = some (.delivered (ring r1) (flatRingTransfer r1 ⟨k2.val + 1, by omega⟩) sI) →
          RingHB (repairedRingLaunch w vals) final.history pRed iK iOut := by
        intro iK iOut k2 sI hkEq hiK hiOut
        have hdelOut := inv.uniqDeliv iOut r1 ⟨k2.val + 1, by omega⟩ sI hiOut
        have hinitOut := inv.histXferInit r1 ⟨k2.val + 1, by omega⟩ sI (Or.inr ⟨iOut, hdelOut⟩)
        have hne2 : ¬ (k1.val = 2) := by omega
        have hkf : (⟨k1.val + 1, by have := k1.isLt; omega⟩ : Fin 4) = ⟨k2.val + 1, by have := k2.isLt; omega⟩ :=
          Fin.ext (by dsimp; omega)
        have hiK' : final.history[iK]? = some (.segment (ring r1)
            {flatInAddr r1 (segOf r1 ⟨k2.val + 1, by omega⟩) Bool.false,
             flatInAddr r1 (segOf r1 ⟨k2.val + 1, by omega⟩) Bool.true,
             flatRedAddr r1 (segOf r1 ⟨k2.val + 1, by omega⟩) Bool.false,
             flatRedAddr r1 (segOf r1 ⟨k2.val + 1, by omega⟩) Bool.true}
            {flatRedAddr r1 (segOf r1 ⟨k2.val + 1, by omega⟩) Bool.false,
             flatRedAddr r1 (segOf r1 ⟨k2.val + 1, by omega⟩) Bool.true}) := by
          simp only [hne2, ↓reduceIte] at hiK; rw [hkf] at hiK; exact hiK
        have h12 : RingHB (repairedRingLaunch w vals) final.history pRed iK sI :=
          hb_of_programOrder hiK' hinitOut (inv.ordK21BeforeInit iK sI r1 k2 hiK' hinitOut) rfl rfl
        have h23 : RingHB (repairedRingLaunch w vals) final.history pRed sI iOut :=
          hb_of_delivery hinitOut hiOut (inv.histXferDeliv r1 ⟨k2.val + 1, by omega⟩ sI iOut hdelOut).2 rfl
        exact h12.trans h23
      -- Helper: delivIn (fromRank r1, k1) is RingHB-before delivOut (r1, k2+1) for `pRed`!
      have hDelInBeforeDelOut : ∀ iD iOut (k2 : Fin 2) sI1 sI2, k1.val = k2.val →
          final.history[iD]? = some (.delivered (ring (fromRank r1)) (flatRingTransfer (fromRank r1) k1) sI1) →
          final.history[iOut]? = some (.delivered (ring r1) (flatRingTransfer r1 ⟨k2.val + 1, by omega⟩) sI2) →
          RingHB (repairedRingLaunch w vals) final.history pRed iD iOut := by
        intro iD iOut k2 sI1 sI2 hkEq hiD hiOut
        have hdelOut := inv.uniqDeliv iOut r1 ⟨k2.val + 1, by omega⟩ sI2 hiOut
        have hgeP : repPutDonePh ⟨k2.val + 1, by omega⟩ ≤ (st.stR r1).val := by
          by_contra hltP; have := (inv.xferNotStarted r1 ⟨k2.val + 1, by omega⟩).mp (Nat.lt_of_not_le hltP)
          rw [hdelOut] at this; cases this
        have hgeK : repK21DonePh k1 ≤ (st.stR r1).val := by
          fin_cases k1 <;> fin_cases k2 <;> simp [repK21DonePh, repPutDonePh] at hkEq hgeP ⊢ <;> omega
        obtain ⟨iK, hiK⟩ := inv.histK21 r1 k1 hgeK
        exact (hDelBeforeK21 iD iK sI1 hiD hiK).trans (hK21BeforeDelOut iK iOut k2 sI2 hkEq hiK hiOut)
      -- Now all 9 pairs `(x, y) ∈ {delivIn, K21, delivOut}²` follow immediately!
      rcases hxRed with ⟨_, sIx, rfl⟩ | ⟨rfl, _⟩ | ⟨rfl, k2x, sIx, hkx, rfl⟩
      · rcases hyRed with ⟨_, sIy, rfl⟩ | ⟨rfl, _⟩ | ⟨_, k2y, sIy, hky, rfl⟩
        · have h1 := inv.uniqDeliv i (fromRank r1) k1 sIx hi
          have h2 := inv.uniqDeliv j (fromRank r1) k1 sIy hj
          rw [h1] at h2; cases h2; omega
        · exact hnotHB (hDelBeforeK21 i j sIx hi hj).toHB
        · exact hnotHB (hDelInBeforeDelOut i j k2y sIx sIy hky hi hj).toHB
      · rcases hyRed with ⟨_, sIy, rfl⟩ | ⟨rfl, _⟩ | ⟨_, k2y, sIy, hky, rfl⟩
        · have := (hDelBeforeK21 j i sIy hj hi).toHB.lt; omega
        · have := inv.ordK21Unique i j r1 k1 hi hj; omega
        · exact hnotHB (hK21BeforeDelOut i j k2y sIy hky hi hj).toHB
      · rcases hyRed with ⟨_, sIy, rfl⟩ | ⟨rfl, _⟩ | ⟨rfl, _, _, _, _⟩
        · have := (hDelInBeforeDelOut j i k2x sIy sIx hkx hj hi).toHB.lt; omega
        · have := (hK21BeforeDelOut j i k2x sIx hkx hj hi).toHB.lt; omega
        · simp [AccessKind.writes] at hwr
    · exact (flatRedAddr_ne_outAddr _ _ _ _ _ hpEq).elim
    · exact (flatRedAddr_ne_cntAddr _ _ _ _ _ hpEq).elim
    · exact (flatRedAddr_ne_inFlagAddr _ _ _ _ _ hpEq).elim
    · exact (flatRedAddr_ne_redFlagAddr _ _ _ _ _ hpEq).elim
  · -- `p = outAddr r1 q1` (unique writer `ring r1` stage 3 K21!)
    rcases hcy with ⟨_, _, _, hpEq, _, _⟩ | ⟨_, _, _, hpEq, _, _⟩ | ⟨r2, q2, hpEq, _, _, hyOut⟩ |
        ⟨_, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _⟩
    · exact (flatInAddr_ne_outAddr _ _ _ _ _ hpEq.symm).elim
    · exact (flatRedAddr_ne_outAddr _ _ _ _ _ hpEq.symm).elim
    · obtain ⟨rfl, rfl⟩ := outAddr_inj hpEq
      subst hxOut; subst hyOut
      have hseg3 : segOf r1 ⟨3, by decide⟩ = r1 := segOf_last r1
      have hi' : final.history[i]? = some (.segment (ring r1)
          {flatInAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.false,
           flatInAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.true,
           flatRedAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.false,
           flatRedAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.true}
          (if (2 : Nat) = 2 then {outAddr r1 Bool.false, outAddr r1 Bool.true}
           else {flatRedAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.false,
                 flatRedAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.true})) := by
        simp only [↓reduceIte]; rw [hseg3]; exact hi
      have hj' : final.history[j]? = some (.segment (ring r1)
          {flatInAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.false,
           flatInAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.true,
           flatRedAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.false,
           flatRedAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.true}
          (if (2 : Nat) = 2 then {outAddr r1 Bool.false, outAddr r1 Bool.true}
           else {flatRedAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.false,
                 flatRedAddr r1 (segOf r1 ⟨3, by decide⟩) Bool.true})) := by
        simp only [↓reduceIte]; rw [hseg3]; exact hj
      have := inv.ordK21Unique i j r1 ⟨2, by decide⟩ hi' hj'; omega
    · exact (outAddr_ne_cntAddr _ _ _ _ hpEq).elim
    · exact (outAddr_ne_inFlagAddr _ _ _ _ hpEq).elim
    · exact (outAddr_ne_redFlagAddr _ _ _ _ hpEq).elim
  · -- `p = cntAddr r1 s1` (always GPU atomic on rank `r1`!)
    rcases hcy with ⟨_, _, _, hpEq, _, _⟩ | ⟨_, _, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _, _, _⟩ |
        ⟨r2, s2, hpEq, hrk2, rfl⟩ | ⟨_, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _⟩
    · exact (flatInAddr_ne_cntAddr _ _ _ _ _ hpEq.symm).elim
    · exact (flatRedAddr_ne_cntAddr _ _ _ _ _ hpEq.symm).elim
    · exact (outAddr_ne_cntAddr _ _ _ _ hpEq.symm).elim
    · obtain ⟨rfl, rfl⟩ := cntAddr_inj hpEq
      exact hnotAt ⟨hrk1.trans hrk2.symm, hrk1.trans hrk2.symm⟩
    · exact (cntAddr_ne_inFlagAddr _ _ _ _ hpEq).elim
    · exact (cntAddr_ne_redFlagAddr _ _ _ _ hpEq).elim
  · -- `p = inFlagAddr r1 s1` (always GPU atomic on rank `r1`!)
    rcases hcy with ⟨_, _, _, hpEq, _, _⟩ | ⟨_, _, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _, _, _⟩ |
        ⟨_, _, hpEq, _, _⟩ | ⟨r2, s2, hpEq, hrk2, hm2⟩ | ⟨_, _, hpEq, _⟩
    · exact (flatInAddr_ne_inFlagAddr _ _ _ _ _ hpEq.symm).elim
    · exact (flatRedAddr_ne_inFlagAddr _ _ _ _ _ hpEq.symm).elim
    · exact (outAddr_ne_inFlagAddr _ _ _ _ hpEq.symm).elim
    · exact (cntAddr_ne_inFlagAddr _ _ _ _ hpEq.symm).elim
    · obtain ⟨rfl, rfl⟩ := inFlagAddr_inj hpEq
      rcases hm1 with rfl | rfl <;> rcases hm2 with rfl | rfl <;>
        exact hnotAt ⟨hrk1.trans hrk2.symm, hrk1.trans hrk2.symm⟩
    · exact (inFlagAddr_ne_redFlagAddr _ _ _ _ hpEq).elim
  · -- `p = redFlagAddr r1 s1` (always SHMEM!)
    rcases hcy with ⟨_, _, _, hpEq, _, _⟩ | ⟨_, _, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _, _, _⟩ |
        ⟨_, _, hpEq, _, _⟩ | ⟨_, _, hpEq, _, _⟩ | ⟨r2, s2, hpEq, hm2⟩
    · exact (flatInAddr_ne_redFlagAddr _ _ _ _ _ hpEq.symm).elim
    · exact (flatRedAddr_ne_redFlagAddr _ _ _ _ _ hpEq.symm).elim
    · exact (outAddr_ne_redFlagAddr _ _ _ _ hpEq.symm).elim
    · exact (cntAddr_ne_redFlagAddr _ _ _ _ hpEq.symm).elim
    · exact (inFlagAddr_ne_redFlagAddr _ _ _ _ hpEq.symm).elim
    · rcases hm1 with rfl | rfl <;> rcases hm2 with rfl | rfl <;> exact hnotAt trivial

/-! ## Step-existence helpers, fault-freedom (`repairedRing_no_fault`), and `CanCompleteFromEveryPrefix` -/

private theorem accessibleAt_own_rank_flat (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt isFlatSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

private theorem accessibleAt_symm_flat (a : Agent) (p : Addr) (hg : ∃ r, p.space = .global r)
    (hs : isFlatSymm p.region = Bool.true) :
    AccessibleAt isFlatSymm a p := by
  obtain ⟨r, hr⟩ := hg
  exact ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inr hs⟩

private theorem flatRedAddr_symm (r s : Fin 4) (q : Bool) : isFlatSymm (flatRedAddr r s q).region = Bool.true := rfl
private theorem redFlagAddr_flatSymm (r s : Fin 4) : isFlatSymm (redFlagAddr r s).region = Bool.true := rfl

private theorem agent_within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem ring_guard_of_ready {r : Fin 4} {p : Fin 30} {st : RingStage} {b : BlockState}
    (hpc : repRingPC r p = some (.ready (.ring st))) (hg : repRingGuardAt r p b) :
    ringStageGuard r st b := by
  fin_cases p <;> simp [repRingPC] at hpc <;> subst hpc <;> exact hg

private theorem step_history_mono {w vals c ch c'} {i : Nat} {x : Occurrence}
    (stp : step (repairedRingLaunch w vals) c ch c') (hi : c.history[i]? = some x) :
    c'.history[i]? = some x := by
  cases stp with
  | segment _ _ _ _ _ => exact getElem?_append_left_of_some hi
  | deliver _ _ _ _ _ _ _ => exact getElem?_append_left_of_some hi
  | @fire a _ _ _ _ _ _ _ evs =>
    have go : ∀ {m1 m2 es vs}, FireGroup (repairedRingLaunch w vals) a m1 es m2 vs →
        m1.history[i]? = some x → m2.history[i]? = some x := by
      intro m1 m2 es vs fg hm
      induction fg with
      | nil => exact hm
      | cons _ _ _ _ _ ih => exact ih (getElem?_append_left_of_some hm)
    exact go evs hi

private theorem prod_can_step {w vals init st c} (inv : RepInvAt w vals init st c)
    (r s : Fin 4) (q : Bool) (hlt : (st.stP r s q).val < 5) :
    ∃ next, step (repairedRingLaunch w vals) c (.agent (prod r s q)) next := by
  have hpc := inv.pcProd r s q
  have hnotInF : ∀ p, (∀ r' h', p ∉ (flatRingTransfer r' h').dst) → ¬ InFlight c.trace p :=
    fun p h => rep_not_inFlight_of_xfer inv (fun r' h' _ _ => h r' h')
  generalize hp0 : st.stP r s q = p0 at hpc hlt
  fin_cases p0
  · -- phase 0: `prodStore`
    obtain ⟨σ', hrun, hreads, hwrites, _, _, _⟩ := flatProdStoreSeg_run r s q (vals r s q) c.mem
    refine ⟨_, step.segment (l := repairedRingLaunch w vals) hpc (by rw [launch_prog_prod]; rfl) rfl
      (fun p hp => by
        rw [hreads, hwrites] at hp; simp at hp; subst hp
        refine ⟨accessibleAt_own_rank_flat _ _ rfl, hnotInF _ (fun r' h' hm => ?_)⟩
        simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with h1 | h2
        · exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ h1
        · exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ h2) hrun⟩
  · -- phase 1: `prodRmwEmit`
    refine ⟨_, step.fire (l := repairedRingLaunch w vals) hpc
      (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
      (.cons (fun _ p _ hm => by simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own_rank_flat _ _ rfl)
        (fun _ p _ hm => hnotInF p (fun r' h' hdst => by
          simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hdst
          rcases hdst with h1 | h2
          · exact flatRedAddr_ne_cntAddr _ _ _ _ _ h1.symm
          · exact flatRedAddr_ne_cntAddr _ _ _ _ _ h2.symm))
        (by simp [PendingFence, prodRmwEmit])
        (Fire.update (prod r s q) (cntAddr r s) (.atomic .gpu .acqRel) addOne)
        (.nil _))⟩
  · -- phase 2: `prodSet` idle
    exact ⟨_, step.segment (l := repairedRingLaunch w vals) (mem := c.mem) hpc (by rw [launch_prog_prod]) rfl
      (fun p hp => by simp [flatProdProg, idleSeg] at hp) (by simp [flatProdProg, idleSeg])⟩
  · -- phase 3: `prodSetEmit`
    refine ⟨_, step.fire (l := repairedRingLaunch w vals) hpc
      (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
      (.cons (fun _ p _ hm => by simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own_rank_flat _ _ rfl)
        (fun _ p _ hm => hnotInF p (fun r' h' hdst => by
          simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hdst
          rcases hdst with h1 | h2
          · exact flatRedAddr_ne_inFlagAddr _ _ _ _ _ h1.symm
          · exact flatRedAddr_ne_inFlagAddr _ _ _ _ _ h2.symm))
        (by simp [PendingFence, prodSetEmit])
        (Fire.bump (prod r s q) ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩ (repInFlagVal st r s)
          (by simp [Machine.count?, inv.inFlagCell r s]))
        (.nil _))⟩
  · -- phase 4: `prodStop` idle
    exact ⟨_, step.segment (l := repairedRingLaunch w vals) (mem := c.mem) hpc (by rw [launch_prog_prod]) rfl
      (fun p hp => by simp [flatProdProg, idleSeg] at hp) (by simp [flatProdProg, idleSeg])⟩
  · simp at hlt

private theorem ring_ready_can_step {w vals init st c} (inv : RepInvAt w vals init st c)
    (r : Fin 4) (st0 : RingStage) (atPC : c.pc (ring r) = some (.ready (.ring st0))) :
    ∃ next, step (repairedRingLaunch w vals) c (.agent (ring r)) next := by
  have hpc := inv.pcRing r; rw [atPC] at hpc
  have hg := ring_guard_of_ready hpc.symm (inv.ringGuard r)
  by_cases hnk : st0 ≠ .s1K21SyncBump ∧ st0 ≠ .s2K21SyncBump ∧ st0 ≠ .s3K21Out
  · obtain ⟨σ', hrun, hreads, hwrites, _, _, _⟩ := repairedRingProg_nonK21_run r st0 c.mem hnk hg
    exact ⟨_, step.segment (l := repairedRingLaunch w vals) atPC (by rw [launch_prog_ring]) rfl
      (fun p hp => by rw [hreads, hwrites] at hp; simp at hp) hrun⟩
  · -- One of the 3 K21 stages: `waitRed` has already passed so `fromRank r`'s transfer is delivered (NOT inFlight)!
    have hK21Step : ∀ (k : Fin 3),
        let seg := segOf r ⟨k.val + 1, by omega⟩
        repWaitRedDonePh k ≤ (st.stR r).val →
        (st.stR r).val < repK21DonePh k →
        ∀ p, p ∈ ({flatInAddr r seg Bool.false, flatInAddr r seg Bool.true,
          flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} ∪
          (if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
           else {flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true})) →
        AccessibleAt isFlatSymm (ring r) p ∧ ¬ InFlight c.trace p := by
      intro k seg hwr hltK p hp
      obtain ⟨sIdx, dIdx, hdel⟩ := inv.ringWaitRed r k hwr
      have hnotInF_flatRed : ∀ q, ¬ InFlight c.trace (flatRedAddr r seg q) := fun q =>
        rep_not_inFlight_of_xfer inv (fun r' h' _ hinf hm => by
          simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
          rcases hm with hEq | hEq <;>
          · obtain ⟨hrEq, hsEq, _⟩ := flatRedAddr_inj hEq
            have hr' : r' = fromRank r := by rw [← fromRank_toRank r', ← hrEq]
            subst hr'
            have hkEq : h' = k := by
              have h1 := segOf_fromRank r k
              have := congrArg (stageOf (fromRank r)) (h1.trans hsEq)
              rw [stageOf_segOf, stageOf_segOf] at this
              exact Fin.ext (by simpa using (congrArg Fin.val this).symm)
            subst hkEq; rw [hdel] at hinf; cases hinf)
      have hnotInF_other : ∀ p', (∀ r' h', p' ∉ (flatRingTransfer r' h').dst) → ¬ InFlight c.trace p' :=
        fun p' h => rep_not_inFlight_of_xfer inv (fun r' h' _ _ => h r' h')
      simp only [Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
      rcases hp with (rfl | rfl | rfl | rfl) | hwo
      · exact ⟨accessibleAt_own_rank_flat _ _ rfl, hnotInF_other _ (fun _ _ hm => by
          simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
          rcases hm with h1 | h2
          · exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ h1
          · exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ h2)⟩
      · exact ⟨accessibleAt_own_rank_flat _ _ rfl, hnotInF_other _ (fun _ _ hm => by
          simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
          rcases hm with h1 | h2
          · exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ h1
          · exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ h2)⟩
      · exact ⟨accessibleAt_own_rank_flat _ _ rfl, hnotInF_flatRed Bool.false⟩
      · exact ⟨accessibleAt_own_rank_flat _ _ rfl, hnotInF_flatRed Bool.true⟩
      · split at hwo
        · simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hwo
          rcases hwo with rfl | rfl <;>
            exact ⟨accessibleAt_own_rank_flat _ _ rfl, hnotInF_other _ (fun _ _ hm => by
              simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
              rcases hm with h1 | h2
              · exact flatRedAddr_ne_outAddr _ _ _ _ _ h1.symm
              · exact flatRedAddr_ne_outAddr _ _ _ _ _ h2.symm)⟩
        · simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hwo
          rcases hwo with rfl | rfl
          · exact ⟨accessibleAt_own_rank_flat _ _ rfl, hnotInF_flatRed Bool.false⟩
          · exact ⟨accessibleAt_own_rank_flat _ _ rfl, hnotInF_flatRed Bool.true⟩
    have hstCases : st0 = .s1K21SyncBump ∨ st0 = .s2K21SyncBump ∨ st0 = .s3K21Out := by
      cases st0 <;> simp at hnk ⊢
    rcases hstCases with rfl | rfl | rfl
    · -- s1K21SyncBump (phase 8)
      have hp8 : (st.stR r).val = 8 := by
        generalize hp0 : st.stR r = p0 at hpc; fin_cases p0 <;> simp [repRingPC] at hpc ⊢
      have hwi : repWaitInDonePh ⟨1, by decide⟩ ≤ (st.stR r).val := by simp [repWaitInDonePh, hp8]
      obtain ⟨qW, hw, _⟩ := inv.ringWaitIn r ⟨1, by decide⟩ hwi
      have hws := inv.winnerSome r (segOf r ⟨1, by decide⟩) qW hw
      have hwr : repWaitRedDonePh ⟨0, by decide⟩ ≤ (st.stR r).val := by simp [repWaitRedDonePh, hp8]
      have hltK : (st.stR r).val < repK21DonePh ⟨0, by decide⟩ := by simp [repK21DonePh, hp8]
      obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _, _⟩ := repairedRingProg_k21InPlace_run r ⟨0, by decide⟩ c.mem _ _ _ _ hg
        (inv.inCell r _ Bool.false (by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega))
        (inv.inCell r _ Bool.true (by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega))
        (inv.redCellDeliv r ⟨0, by decide⟩ Bool.false (inv.ringWaitRed r ⟨0, by decide⟩ hwr) hltK)
        (inv.redCellDeliv r ⟨0, by decide⟩ Bool.true (inv.ringWaitRed r ⟨0, by decide⟩ hwr) hltK)
      simp only [↓reduceIte] at hrun hreads hwrites
      exact ⟨_, step.segment (l := repairedRingLaunch w vals) atPC (by rw [launch_prog_ring]) rfl
        (fun p hp => hK21Step ⟨0, by decide⟩ hwr hltK p (by simpa [hreads, hwrites] using hp)) hrun⟩
    · -- s2K21SyncBump (phase 18)
      have hp18 : (st.stR r).val = 18 := by
        generalize hp0 : st.stR r = p0 at hpc; fin_cases p0 <;> simp [repRingPC] at hpc ⊢
      have hwi : repWaitInDonePh ⟨2, by decide⟩ ≤ (st.stR r).val := by simp [repWaitInDonePh, hp18]
      obtain ⟨qW, hw, _⟩ := inv.ringWaitIn r ⟨2, by decide⟩ hwi
      have hws := inv.winnerSome r (segOf r ⟨2, by decide⟩) qW hw
      have hwr : repWaitRedDonePh ⟨1, by decide⟩ ≤ (st.stR r).val := by simp [repWaitRedDonePh, hp18]
      have hltK : (st.stR r).val < repK21DonePh ⟨1, by decide⟩ := by simp [repK21DonePh, hp18]
      obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _, _⟩ := repairedRingProg_k21InPlace_run r ⟨1, by decide⟩ c.mem _ _ _ _ hg
        (inv.inCell r _ Bool.false (by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega))
        (inv.inCell r _ Bool.true (by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega))
        (inv.redCellDeliv r ⟨1, by decide⟩ Bool.false (inv.ringWaitRed r ⟨1, by decide⟩ hwr) hltK)
        (inv.redCellDeliv r ⟨1, by decide⟩ Bool.true (inv.ringWaitRed r ⟨1, by decide⟩ hwr) hltK)
      simp only [show (1 : Nat) ≠ 0 by decide, ↓reduceIte] at hrun hreads hwrites
      exact ⟨_, step.segment (l := repairedRingLaunch w vals) atPC (by rw [launch_prog_ring]) rfl
        (fun p hp => hK21Step ⟨1, by decide⟩ hwr hltK p (by simpa [hreads, hwrites] using hp)) hrun⟩
    · -- s3K21Out (phase 28)
      have hp28 : (st.stR r).val = 28 := by
        generalize hp0 : st.stR r = p0 at hpc; fin_cases p0 <;> simp [repRingPC] at hpc ⊢
      have hseg3 : segOf r ⟨3, by decide⟩ = r := segOf_last r
      have hseg3' : segOf r 3 = r := hseg3
      have hwi : repWaitInDonePh ⟨3, by decide⟩ ≤ (st.stR r).val := by simp [repWaitInDonePh, hp28]
      obtain ⟨qW, hw, _⟩ := inv.ringWaitIn r ⟨3, by decide⟩ hwi
      rw [hseg3] at hw
      have hws := inv.winnerSome r r qW hw
      have hwr : repWaitRedDonePh ⟨2, by decide⟩ ≤ (st.stR r).val := by simp [repWaitRedDonePh, hp28]
      have hltK : (st.stR r).val < repK21DonePh ⟨2, by decide⟩ := by simp [repK21DonePh, hp28]
      obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _⟩ := repairedRingProg_k21Out_run r c.mem _ _ _ _ hg
        (inv.inCell r r Bool.false (by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega))
        (inv.inCell r r Bool.true (by cases qW <;> simp [repProdStored] at hws ⊢ <;> omega))
        (by have h := inv.redCellDeliv r ⟨2, by decide⟩ Bool.false (inv.ringWaitRed r ⟨2, by decide⟩ hwr) hltK; rwa [hseg3] at h)
        (by have h := inv.redCellDeliv r ⟨2, by decide⟩ Bool.true (inv.ringWaitRed r ⟨2, by decide⟩ hwr) hltK; rwa [hseg3] at h)
      exact ⟨_, step.segment (l := repairedRingLaunch w vals) atPC (by rw [launch_prog_ring]) rfl
        (fun p hp => hK21Step ⟨2, by decide⟩ hwr hltK p (by simpa [hreads, hwrites, hseg3'] using hp)) hrun⟩

private theorem ring_fire_put_can_step {w vals init st c} (_inv : RepInvAt w vals init st c)
    (r : Fin 4) (h : Fin 3) {k} (atPC : c.pc (ring r) = some (.waiting (flatPutEmit r h) [] k)) :
    ∃ next, step (repairedRingLaunch w vals) c (.agent (ring r)) next :=
  ⟨_, step.fire (l := repairedRingLaunch w vals) atPC
    (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
    (.cons (fun _ _ _ hm => by simp [flatPutEmit, flatRingTransfer, Event.accesses] at hm)
      (fun _ _ _ hm => by simp [flatPutEmit, flatRingTransfer, Event.accesses] at hm)
      (by simp [PendingFence, flatPutEmit])
      (Fire.initiate (ring r) (flatRingTransfer r h) (by simp only [flatRingTransfer]; split <;> rfl))
      (.nil _))⟩

private theorem ring_fire_syncBump_can_step {w vals init st c} (inv : RepInvAt w vals init st c)
    (r : Fin 4) {k} (atPC : c.pc (ring r) = some (.waiting (syncBumpEmit r) [] k)) :
    ∃ next, step (repairedRingLaunch w vals) c (.agent (ring r)) next :=
  ⟨_, step.fire (l := repairedRingLaunch w vals) atPC
    (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
    (.cons (fun _ _ _ hm => by simp [syncBumpEmit, Event.accesses, Bump.accesses] at hm)
      (fun _ _ _ hm => by simp [syncBumpEmit, Event.accesses, Bump.accesses] at hm)
      (by simp [PendingFence, syncBumpEmit])
      (Fire.bump (ring r) ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩ (repPhaseCount (st.stR r))
        (by simp [Machine.count?, inv.phaseVal r]))
      (.nil _))⟩

private theorem ring_fire_syncWait_can_step {w vals init st c} (inv : RepInvAt w vals init st c)
    (r : Fin 4) (round : Nat) {k} (atPC : c.pc (ring r) = some (.waiting (syncWaitEmit r round) [] k))
    (hle : round ≤ repPhaseCount (st.stR r)) :
    ∃ next, step (repairedRingLaunch w vals) c (.agent (ring r)) next :=
  ⟨_, step.fire (l := repairedRingLaunch w vals) atPC
    (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
    (.cons (fun _ _ _ hm => by simp [syncWaitEmit, Event.accesses] at hm)
      (fun _ _ _ hm => by simp [syncWaitEmit, Event.accesses] at hm)
      (by simp [PendingFence, syncWaitEmit])
      (Fire.wait (ring r) (.phase (ringCta r) 0) .ge round (.atomic .cta .acquire) (repPhaseCount (st.stR r))
        (by simp [Machine.count?, inv.phaseVal r]) (by simp [Cmp.holds, hle]))
      (.nil _))⟩

private theorem ring_fire_waitIn_step_or_blocked {w vals init st c} (inv : RepInvAt w vals init st c)
    (r s : Fin 4) {k} (atPC : c.pc (ring r) = some (.waiting (waitInEmit r s) [] k)) :
    (repPubDone st r s → ∃ next, step (repairedRingLaunch w vals) c (.agent (ring r)) next) ∧
    (¬ repPubDone st r s → BlockedGroup (repairedRingLaunch w vals) (ring r) c.toMachine [waitInEmit r s]) := by
  have hnotInF : ¬ InFlight c.trace (inFlagAddr r s) :=
    rep_not_inFlight_of_xfer inv (fun r' h' _ _ hm => by
      simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with h1 | h2
      · exact flatRedAddr_ne_inFlagAddr _ _ _ _ _ h1.symm
      · exact flatRedAddr_ne_inFlagAddr _ _ _ _ _ h2.symm)
  constructor
  · intro hpub
    refine ⟨_, step.fire (l := repairedRingLaunch w vals) atPC
      (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
      (.cons (fun _ p _ hm => by simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own_rank_flat _ _ rfl)
        (fun _ p _ hm => by simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hnotInF)
        (by simp [PendingFence, waitInEmit])
        (Fire.wait (ring r) (.word (inFlagAddr r s)) .eq 1 (.atomic .gpu .acquire) 1
          (by rw [Machine.count?, inv.inFlagCell r s, repInFlagVal_eq_one_iff.mpr hpub]; rfl) (by simp [Cmp.holds]))
        (.nil _))⟩
  · intro hnpub
    refine ⟨[], waitInEmit r s, [], c.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
    · intro _ p _ hm; simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own_rank_flat _ _ rfl
    · intro _ p _ hm; simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hnotInF
    · exact Or.inr ⟨.word (inFlagAddr r s), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl,
        by rw [Machine.count?, inv.inFlagCell r s, repInFlagVal_eq_zero_iff.mpr hnpub]; rfl, by simp [Cmp.holds]⟩

private theorem ring_fire_waitRed_step_or_blocked {w vals init st c} (inv : RepInvAt w vals init st c)
    (r : Fin 4) (k : Fin 3) {cont}
    (atPC : c.pc (ring r) = some (.waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] cont)) :
    ((∃ sI dI, st.xfer (fromRank r) k = .delivered sI dI) →
      ∃ next, step (repairedRingLaunch w vals) c (.agent (ring r)) next) ∧
    ((∀ sI dI, st.xfer (fromRank r) k ≠ .delivered sI dI) →
      BlockedGroup (repairedRingLaunch w vals) (ring r) c.toMachine [waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)]) := by
  let s := segOf r ⟨k.val + 1, by omega⟩
  have hnotInF : ¬ InFlight c.trace (redFlagAddr r s) :=
    rep_not_inFlight_of_xfer inv (fun r' h' _ _ hm => by
      simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with h1 | h2
      · exact flatRedAddr_ne_redFlagAddr _ _ _ _ _ h1.symm
      · exact flatRedAddr_ne_redFlagAddr _ _ _ _ _ h2.symm)
  constructor
  · rintro ⟨sI, dI, hdel⟩
    refine ⟨_, step.fire (l := repairedRingLaunch w vals) atPC
      (fun x hx => by simp at hx; subst hx; exact agent_within_refl _)
      (.cons (fun _ p _ hm => by simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own_rank_flat _ _ rfl)
        (fun _ p _ hm => by simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hnotInF)
        (by simp [PendingFence, waitRedEmit])
        (Fire.wait (ring r) (.word (redFlagAddr r s)) .eq 1 (.shmem .acquire) 1
          (by rw [Machine.count?, inv.redFlagCell r k, hdel]; rfl) (by simp [Cmp.holds]))
        (.nil _))⟩
  · intro hndel
    refine ⟨[], waitRedEmit r s, [], c.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
    · intro _ p _ hm; simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_own_rank_flat _ _ rfl
    · intro _ p _ hm; simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact hnotInF
    · refine Or.inr ⟨.word (redFlagAddr r s), .eq, 1, .shmem .acquire, 0, rfl, rfl, ?_, by simp [Cmp.holds]⟩
      rw [Machine.count?, inv.redFlagCell r k]
      cases hx : st.xfer (fromRank r) k with
      | notStarted => rfl
      | inFlight _ => rfl
      | delivered sI dI => exact (hndel sI dI hx).elim

private theorem pending_can_deliver {w vals init st c} (inv : RepInvAt w vals init st c)
    {pre post : List Outstanding} {o : Outstanding} (hp : c.pending = pre ++ o :: post) :
    ∃ next, step (repairedRingLaunch w vals) c (.delivery o.start) next ∧
      next.history = c.history ++ [.delivered o.owner o.transfer o.start] := by
  obtain ⟨r0, h0, sIdx, hinf, rfl⟩ := (inv.pendingMem o).mp (by rw [hp]; simp)
  have hnd := inv.pendingNodup
  rw [hp] at hnd
  have hoNotIn : (⟨ring r0, flatRingTransfer r0 h0, sIdx, none⟩ : Outstanding) ∉ pre ++ post := by
    have h1 := List.nodup_append.mp hnd
    have h2 := List.nodup_cons.mp h1.2.1
    intro hmem
    rcases List.mem_append.mp hmem with hpre | hpost
    · exact h1.2.2 _ hpre _ List.mem_cons_self rfl
    · exact h2.1 hpost
  have hacc : (Event.complete (flatRingTransfer r0 h0)).AccessibleBy isFlatSymm (ring r0) := by
    intro _ p _ hm
    simp only [flatRingTransfer, Event.accesses, Bump.accesses, Option.map_some, Option.getD_some,
      List.map_cons, List.map_nil, List.mem_append, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
    rcases hm with ((⟨_, rfl, _⟩ | ⟨_, rfl, _⟩) | hsrc) | ⟨_, rfl, _⟩
    · exact accessibleAt_symm_flat _ _ ⟨(toRank r0).val, rfl⟩ (flatRedAddr_symm _ _ _)
    · exact accessibleAt_symm_flat _ _ ⟨(toRank r0).val, rfl⟩ (flatRedAddr_symm _ _ _)
    · by_cases hh0 : h0.val = 0 <;>
        simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hsrc <;>
        rcases hsrc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> exact accessibleAt_own_rank_flat _ _ rfl
    · exact accessibleAt_symm_flat _ _ ⟨(toRank r0).val, rfl⟩ (redFlagAddr_flatSymm _ _)
  have hfree : ∀ k p m, (k, p, m) ∈ (Event.complete (flatRingTransfer r0 h0)).accesses →
      ∀ other ∈ pre ++ post, p ∉ other.transfer.dst := by
    intro _ p _ hm other hothMem hpDst
    have hothIn : other ∈ c.pending := by
      rw [hp]; rcases List.mem_append.mp hothMem with h1 | h2
      · exact List.mem_append_left _ h1
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
    obtain ⟨r1, h1, sI1, hinf1, rfl⟩ := (inv.pendingMem other).mp hothIn
    have hneRH : ¬ (r1 = r0 ∧ h1 = h0) := by
      rintro ⟨rfl, rfl⟩; rw [hinf] at hinf1; cases hinf1; exact hoNotIn hothMem
    simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
    have hdstEq : ∃ q1, p = flatRedAddr (toRank r1) (segOf r1 ⟨h1.val, by omega⟩) q1 := by
      rcases hpDst with rfl | rfl
      · exact ⟨Bool.false, rfl⟩
      · exact ⟨Bool.true, rfl⟩
    obtain ⟨q1, hpEq⟩ := hdstEq
    simp only [flatRingTransfer, Event.accesses, Bump.accesses, Option.map_some, Option.getD_some,
      List.map_cons, List.map_nil, List.mem_append, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
    rcases hm with ((⟨_, rfl, _⟩ | ⟨_, rfl, _⟩) | hsrc) | ⟨_, rfl, _⟩
    · obtain ⟨hrEq, hsEq, _⟩ := flatRedAddr_inj hpEq
      have hr : r1 = r0 := by rw [← fromRank_toRank r1, ← fromRank_toRank r0, hrEq]
      subst hr
      have hst := congrArg (stageOf r1) hsEq; rw [stageOf_segOf, stageOf_segOf] at hst
      exact hneRH ⟨rfl, Fin.ext (by simpa using (congrArg Fin.val hst).symm)⟩
    · obtain ⟨hrEq, hsEq, _⟩ := flatRedAddr_inj hpEq
      have hr : r1 = r0 := by rw [← fromRank_toRank r1, ← fromRank_toRank r0, hrEq]
      subst hr
      have hst := congrArg (stageOf r1) hsEq; rw [stageOf_segOf, stageOf_segOf] at hst
      exact hneRH ⟨rfl, Fin.ext (by simpa using (congrArg Fin.val hst).symm)⟩
    · by_cases hh0 : h0.val = 0
      · simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hsrc
        rcases hsrc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> exact flatInAddr_ne_flatRedAddr _ _ _ _ _ _ hpEq
      · simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hsrc
        rcases hsrc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
        · obtain ⟨hrEq, hsEq, _⟩ := flatRedAddr_inj hpEq
          have hr1 : r1 = fromRank r0 := by rw [← fromRank_toRank r1, ← hrEq]
          subst hr1
          have hgeP : repPutDonePh h0 ≤ (st.stR r0).val := by
            by_contra hltP; have := (inv.xferNotStarted r0 h0).mp (Nat.lt_of_not_le hltP); rw [hinf] at this; cases this
          let kPrev : Fin 3 := ⟨h0.val - 1, by omega⟩
          have hwr : repWaitRedDonePh kPrev ≤ (st.stR r0).val := by
            fin_cases h0
            · simp at hh0
            · simp [kPrev, repWaitRedDonePh, repPutDonePh] at hgeP ⊢; omega
            · simp [kPrev, repWaitRedDonePh, repPutDonePh] at hgeP ⊢; omega
          have hsf : segOf (fromRank r0) ⟨kPrev.val, by omega⟩ = segOf r0 ⟨h0.val, by omega⟩ := by
            have := segOf_fromRank r0 kPrev
            have hkp : (⟨kPrev.val + 1, by omega⟩ : Fin 4) = ⟨h0.val, by omega⟩ := Fin.ext (by dsimp [kPrev]; omega)
            rw [hkp] at this; exact this
          have hst := congrArg (stageOf (fromRank r0)) (hsEq.symm.trans hsf.symm)
          rw [stageOf_segOf, stageOf_segOf] at hst
          have hh1 : h1 = kPrev := Fin.ext (by simpa using congrArg Fin.val hst)
          rw [hh1] at hinf1
          obtain ⟨_, _, hdel⟩ := inv.ringWaitRed r0 kPrev hwr
          rw [hdel] at hinf1; cases hinf1
    · exact flatRedAddr_ne_redFlagAddr _ _ _ _ _ hpEq.symm
  exact ⟨_, step.deliver (l := repairedRingLaunch w vals) (old := 0) hp rfl
    (fun h => by cases h) (fun _ _ h => by simp [FencedBefore, flatRingTransfer] at h)
    (fun p hpW => by
      simp only [Counter.word.injEq] at hpW; subst hpW
      simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false]
      rintro (h | h) <;> exact flatRedAddr_ne_redFlagAddr _ _ _ _ _ h.symm)
    hacc hfree, rfl⟩

/-- Fault freedom (`¬ Fault`) on every reachable state of `repairedRingLaunch w vals`.
Zero trust assumptions. -/
theorem repairedRing_no_fault {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init)
    (run : Run (repairedRingLaunch w vals) ((repairedRingLaunch w vals).initial init) sched final) :
    ¬ Fault (repairedRingLaunch w vals) final := by
  obtain ⟨st, inv⟩ := rep_run_inv hClr hEnv run
  rintro (⟨a, cursor, hpc, hnoStep, hbad⟩ | ⟨o, hoMem, hpf⟩)
  · -- Agent fault impossible
    cases hp : prodLookup a with
    | some t =>
      rcases t with ⟨r, s, q⟩
      have haEq := prodLookup_eq_some hp; subst haEq
      have hpcP := inv.pcProd r s q; rw [hpc] at hpcP
      have hlt5 : (st.stP r s q).val < 5 := by
        generalize h0 : st.stP r s q = p0 at hpcP; fin_cases p0 <;> simp [repProdPC] at hpcP ⊢
      exact hnoStep (prod_can_step inv r s q hlt5)
    | none =>
      cases hr : ringLookup a with
      | some r =>
        have haEq := ringLookup_eq_some hr; subst haEq
        have hpcR := inv.pcRing r; rw [hpc] at hpcR
        cases cursor with
        | ready pc0 =>
          cases pc0 with
          | ring st0 => exact hnoStep (ring_ready_can_step inv r st0 hpc)
          | _ =>
            generalize h0 : st.stR r = p0 at hpcR; fin_cases p0 <;> simp [repRingPC] at hpcR
        | waiting e0 es0 k0 =>
          generalize h0 : st.stR r = p0 at hpcR
          fin_cases p0 <;> simp [repRingPC] at hpcR
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            by_cases hpub : repPubDone st r (segOf r ⟨0, by decide⟩)
            · exact hnoStep ((ring_fire_waitIn_step_or_blocked inv r _ hpc).1 hpub)
            · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                (ring_fire_waitIn_step_or_blocked inv r _ hpc).2 hpub⟩
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR; exact hnoStep (ring_fire_put_can_step inv r ⟨0, by decide⟩ hpc)
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            by_cases hpub : repPubDone st r (segOf r ⟨1, by decide⟩)
            · exact hnoStep ((ring_fire_waitIn_step_or_blocked inv r _ hpc).1 hpub)
            · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                (ring_fire_waitIn_step_or_blocked inv r _ hpc).2 hpub⟩
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            by_cases hdel : ∃ sI dI, st.xfer (fromRank r) ⟨0, by decide⟩ = .delivered sI dI
            · exact hnoStep ((ring_fire_waitRed_step_or_blocked inv r ⟨0, by decide⟩ hpc).1 hdel)
            · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                (ring_fire_waitRed_step_or_blocked inv r ⟨0, by decide⟩ hpc).2 (fun sI dI h => hdel ⟨sI, dI, h⟩)⟩
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR; exact hnoStep (ring_fire_syncBump_can_step inv r hpc)
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            exact hnoStep (ring_fire_syncWait_can_step inv r 1 hpc (by simp [repPhaseCount, h0]))
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR; exact hnoStep (ring_fire_put_can_step inv r ⟨1, by decide⟩ hpc)
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            by_cases hpub : repPubDone st r (segOf r ⟨2, by decide⟩)
            · exact hnoStep ((ring_fire_waitIn_step_or_blocked inv r _ hpc).1 hpub)
            · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                (ring_fire_waitIn_step_or_blocked inv r _ hpc).2 hpub⟩
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            by_cases hdel : ∃ sI dI, st.xfer (fromRank r) ⟨1, by decide⟩ = .delivered sI dI
            · exact hnoStep ((ring_fire_waitRed_step_or_blocked inv r ⟨1, by decide⟩ hpc).1 hdel)
            · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                (ring_fire_waitRed_step_or_blocked inv r ⟨1, by decide⟩ hpc).2 (fun sI dI h => hdel ⟨sI, dI, h⟩)⟩
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR; exact hnoStep (ring_fire_syncBump_can_step inv r hpc)
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            exact hnoStep (ring_fire_syncWait_can_step inv r 2 hpc (by simp [repPhaseCount, h0]))
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR; exact hnoStep (ring_fire_put_can_step inv r ⟨2, by decide⟩ hpc)
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            by_cases hpub : repPubDone st r (segOf r ⟨3, by decide⟩)
            · exact hnoStep ((ring_fire_waitIn_step_or_blocked inv r _ hpc).1 hpub)
            · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                (ring_fire_waitIn_step_or_blocked inv r _ hpc).2 hpub⟩
          · obtain ⟨rfl, rfl, rfl⟩ := hpcR
            by_cases hdel : ∃ sI dI, st.xfer (fromRank r) ⟨2, by decide⟩ = .delivered sI dI
            · exact hnoStep ((ring_fire_waitRed_step_or_blocked inv r ⟨2, by decide⟩ hpc).1 hdel)
            · exact hbad ⟨fun x hx => by simp at hx; subst hx; exact agent_within_refl _,
                (ring_fire_waitRed_step_or_blocked inv r ⟨2, by decide⟩ hpc).2 (fun sI dI h => hdel ⟨sI, dI, h⟩)⟩
      | none =>
        have hnone := inv.pcOther a
          (fun r s q hEq => by subst hEq; rw [prodLookup_prod] at hp; cases hp)
          (fun r hEq => by subst hEq; rw [ringLookup_ring] at hr; cases hr)
        rw [hnone] at hpc; cases hpc
  · -- Pending fault impossible
    obtain ⟨r0, h0, sIdx, _, rfl⟩ := (inv.pendingMem o).mp hoMem
    unfold PendingFault at hpf
    rcases hpf with hnotAcc | ⟨_, p, _, hm, hnotLive⟩ | ⟨b, hb, hadd, _⟩ | ⟨b, p, hb, hcw, hpDst⟩
    · apply hnotAcc; intro _ p _ hm
      simp only [flatRingTransfer, Event.accesses, Bump.accesses, Option.map_some, Option.getD_some,
        List.map_cons, List.map_nil, List.mem_append, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      rcases hm with ((⟨_, rfl, _⟩ | ⟨_, rfl, _⟩) | hsrc) | ⟨_, rfl, _⟩
      · exact accessibleAt_symm_flat _ _ ⟨(toRank r0).val, rfl⟩ (flatRedAddr_symm _ _ _)
      · exact accessibleAt_symm_flat _ _ ⟨(toRank r0).val, rfl⟩ (flatRedAddr_symm _ _ _)
      · by_cases hh0 : h0.val = 0 <;>
          simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hsrc <;>
          rcases hsrc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> exact accessibleAt_own_rank_flat _ _ rfl
      · exact accessibleAt_symm_flat _ _ ⟨(toRank r0).val, rfl⟩ (redFlagAddr_flatSymm _ _)
    · simp only [flatRingTransfer, Event.accesses, Bump.accesses, Option.map_some, Option.getD_some,
        List.map_cons, List.map_nil, List.mem_append, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      rcases hm with ((⟨_, rfl, _⟩ | ⟨_, rfl, _⟩) | hsrc) | ⟨_, rfl, _⟩
      · exact hnotLive trivial
      · exact hnotLive trivial
      · by_cases hh0 : h0.val = 0 <;>
          simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hsrc <;>
          rcases hsrc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> exact hnotLive trivial
      · exact hnotLive trivial
    · simp only [flatRingTransfer, Option.some.injEq] at hb; subst hb; cases hadd
    · simp only [flatRingTransfer, Option.some.injEq] at hb; subst hb
      simp only [Counter.word.injEq] at hcw; subst hcw
      simp only [flatRingTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
      rcases hpDst with h | h <;> exact flatRedAddr_ne_redFlagAddr _ _ _ _ _ h.symm

/-- `Safe` (`SoundLaunch ∧ DRF ∧ ¬ Fault`) for `repairedRingLaunch w vals` (`reach := .ownRank`). -/
theorem repairedRing_safe {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init) :
    Safe (repairedRingLaunch w vals) init :=
  ⟨repairedRing_sound_launch w vals, repairedRing_drf hClr hEnv,
    fun _ _ run => repairedRing_no_fault hClr hEnv run⟩

/-! ## Deadlock freedom (`CanCompleteFromEveryPrefix`) and `Completes` -/

private def repProgressMeasure (st : RepInvState) : Nat :=
  (∑ r : Fin 4, ∑ s : Fin 4, ((5 - (st.stP r s Bool.false).val) + (5 - (st.stP r s Bool.true).val))) +
  (∑ r : Fin 4, (29 - (st.stR r).val)) +
  (∑ r : Fin 4, ∑ h : Fin 3, match st.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0)

private def cursorStage : Option (Cursor RPC) → Option (Bool × RingStage)
  | some (.ready (.ring s)) => some (Bool.false, s)
  | some (.waiting _ _ k) =>
      match k [] with
      | .ring s => some (Bool.true, s)
      | _ => none
  | _ => none

private theorem repProdPC_inj {r s : Fin 4} {q : Bool} {a b : Fin 6}
    (h : repProdPC r s q a = repProdPC r s q b) : a = b := by
  fin_cases a <;> fin_cases b <;> first | rfl | (simp [repProdPC, prodRmwEmit, prodSetEmit] at h)

private theorem repRingPC_inj {r : Fin 4} {a b : Fin 30}
    (h : repRingPC r a = repRingPC r b) : a = b := by
  have hc := congrArg cursorStage h
  fin_cases a <;> fin_cases b <;> first | rfl | (simp [repRingPC, cursorStage] at hc)

private theorem repRingPC_next_ready (r : Fin 4) (b : Fin 30) (st0 : RingStage) (mem : DistState)
    (h : repRingPC r b = some (.ready (.ring st0))) (hg : repRingGuardAt r b (mem.view (ring r))) :
    ∃ hb : b.val + 1 < 30, ((repairedRingProg r).next (.ring st0) mem).cursor = repRingPC r ⟨b.val + 1, hb⟩ := by
  fin_cases b <;> simp [repRingPC] at h <;> subst h <;>
    exact ⟨by decide, by rw [repairedRingProg_next_eq r _ mem (by simpa [repRingGuardAt] using hg)]; rfl⟩

private theorem repRingPC_next_waiting (r : Fin 4) (b : Fin 30) (e : Emission) (es : List Emission)
    (k : List (Option MemCell) → RPC) (h : repRingPC r b = some (.waiting e es k))
    (vs : List (Option MemCell)) :
    ∃ hb : b.val + 1 < 30, some (.ready (k vs)) = repRingPC r ⟨b.val + 1, hb⟩ := by
  fin_cases b <;> simp [repRingPC] at h <;> obtain ⟨rfl, rfl, rfl⟩ := h <;> exact ⟨by decide, rfl⟩

private theorem rep_progress_step_exists {w vals init st c} (inv : RepInvAt w vals init st c)
    (hnotDone : ¬ Complete c) :
    ∃ ch c' st', step (repairedRingLaunch w vals) c ch c' ∧
      RepInvAt w vals init st' c' ∧ repProgressMeasure st' < repProgressMeasure st := by
  -- 1. If any transfer is pending, deliver the head transfer!
  cases hpend : c.pending with
  | cons o rest =>
    obtain ⟨c', stp, hhist⟩ := pending_can_deliver inv (pre := []) (o := o) (post := rest) hpend
    obtain ⟨st', inv'⟩ := rep_inv_step inv stp
    obtain ⟨r0, h0, sIdx, hinf, rfl⟩ := (inv.pendingMem o).mp (by rw [hpend]; simp)
    -- `st'` has the same `stP` and `stR` and `st'.xfer r0 h0 = .delivered` instead of `.inFlight`!
    have hlt : repProgressMeasure st' < repProgressMeasure st := by
      -- Prove directly from `inv` and `inv'` using `pcProd`, `pcRing`, and `pendingMem`!
      have hstP_eq : ∀ r s q, st'.stP r s q = st.stP r s q := by
        intro r s q
        have h1 := inv'.pcProd r s q
        have h2 := inv.pcProd r s q
        cases stp with | deliver _ _ _ _ _ _ _ =>
        dsimp only at h1; rw [h2] at h1
        exact repProdPC_inj h1.symm
      have hstR_eq : ∀ r, st'.stR r = st.stR r := by
        intro r
        have h1 := inv'.pcRing r
        have h2 := inv.pcRing r
        cases stp with | deliver _ _ _ _ _ _ _ =>
        dsimp only at h1; rw [h2] at h1
        exact repRingPC_inj h1.symm
      have hxf_le : ∀ r h,
          (match st'.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) ≤
          (match st.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) := by
        intro r h
        cases hx : st.xfer r h with
        | notStarted =>
          have hns' : st'.xfer r h = .notStarted := by
            rw [← inv'.xferNotStarted r h, hstR_eq r]; exact (inv.xferNotStarted r h).mpr hx
          rw [hns']
        | inFlight sI =>
          cases hx' : st'.xfer r h with
          | notStarted =>
            have := (inv.xferNotStarted r h).mp (by rw [← hstR_eq r]; exact (inv'.xferNotStarted r h).mpr hx')
            rw [hx] at this; cases this
          | inFlight _ => exact Nat.le_refl _
          | delivered _ _ => exact Nat.zero_le 1
        | delivered sI dI =>
          have hhd := (inv.histXferDeliv r h sI dI hx).1
          have hhd' : c'.history[dI]? = some (.delivered (ring r) (flatRingTransfer r h) sI) :=
            step_history_mono stp hhd
          rw [inv'.uniqDeliv dI r h sI hhd']
      have hxf_lt : (match st'.xfer r0 h0 with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) <
          (match st.xfer r0 h0 with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) := by
        have hdel' : st'.xfer r0 h0 = .delivered sIdx c.history.length := by
          exact inv'.uniqDeliv c.history.length r0 h0 sIdx (by rw [hhist]; simp)
        rw [hdel', hinf]; exact Nat.zero_lt_one
      unfold repProgressMeasure
      have hpEq : (∑ r : Fin 4, ∑ s : Fin 4, ((5 - (st'.stP r s Bool.false).val) + (5 - (st'.stP r s Bool.true).val))) =
          (∑ r : Fin 4, ∑ s : Fin 4, ((5 - (st.stP r s Bool.false).val) + (5 - (st.stP r s Bool.true).val))) := by
        congr 1; ext r; congr 1; ext s; rw [hstP_eq, hstP_eq]
      have hrEq : (∑ r : Fin 4, (29 - (st'.stR r).val)) = (∑ r : Fin 4, (29 - (st.stR r).val)) := by
        congr 1; ext r; rw [hstR_eq]
      rw [hpEq, hrEq]
      have hsumLt : (∑ r : Fin 4, ∑ h : Fin 3, match st'.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) <
          (∑ r : Fin 4, ∑ h : Fin 3, match st.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) := by
        apply Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum (fun h _ => hxf_le r h))
        exact ⟨r0, Finset.mem_univ r0, Finset.sum_lt_sum (fun h _ => hxf_le r0 h) ⟨h0, Finset.mem_univ h0, hxf_lt⟩⟩
      omega
    exact ⟨_, c', st', stp, inv', hlt⟩
  | nil =>
    -- No pending transfers!
    -- 2. If any producer has `stP r s q < 5`, step it!
    by_cases hprod : ∃ r s q, (st.stP r s q).val < 5
    · obtain ⟨r0, s0, q0, hlt5⟩ := hprod
      obtain ⟨c', stp⟩ := prod_can_step inv r0 s0 q0 hlt5
      obtain ⟨st', inv'⟩ := rep_inv_step inv stp
      have hlt : repProgressMeasure st' < repProgressMeasure st := by
        have hstR_eq : ∀ r, st'.stR r = st.stR r := by
          intro r
          have h1 := inv'.pcRing r; have h2 := inv.pcRing r
          cases stp with
          | segment _ _ _ _ _ =>
            dsimp only at h1; rw [Function.update_of_ne (Ne.symm (prod_ne_ring r0 s0 r q0)), h2] at h1
            exact repRingPC_inj h1.symm
          | fire _ _ _ =>
            dsimp only at h1; rw [Function.update_of_ne (Ne.symm (prod_ne_ring r0 s0 r q0)), h2] at h1
            exact repRingPC_inj h1.symm
        have hxf_eq : ∀ r h,
            (match st'.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) =
            (match st.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) := by
          intro r h
          cases hx : st.xfer r h with
          | notStarted =>
            rw [(inv'.xferNotStarted r h).mp (by rw [hstR_eq]; exact (inv.xferNotStarted r h).mpr hx)]
          | inFlight sI =>
            have hm : (⟨ring r, flatRingTransfer r h, sI, none⟩ : Outstanding) ∈ c.pending :=
              (inv.pendingMem _).mpr ⟨r, h, sI, hx, rfl⟩
            rw [hpend] at hm; cases hm
          | delivered sI dI =>
            have hhd := (inv.histXferDeliv r h sI dI hx).1
            rw [inv'.uniqDeliv dI r h sI (step_history_mono stp hhd)]
        have hstP_other : ∀ r s q, ¬ (r = r0 ∧ s = s0 ∧ q = q0) → st'.stP r s q = st.stP r s q := by
          intro r s q hne
          have h1 := inv'.pcProd r s q; have h2 := inv.pcProd r s q
          have hneA : prod r s q ≠ prod r0 s0 q0 := fun hEq => hne (prod_inj hEq)
          cases stp with
          | segment _ _ _ _ _ =>
            dsimp only at h1; rw [Function.update_of_ne hneA, h2] at h1
            exact repProdPC_inj h1.symm
          | fire _ _ _ =>
            dsimp only at h1; rw [Function.update_of_ne hneA, h2] at h1
            exact repProdPC_inj h1.symm
        have hstP_gt : (st.stP r0 s0 q0).val < (st'.stP r0 s0 q0).val := by
          have h1 := inv'.pcProd r0 s0 q0; have h2 := inv.pcProd r0 s0 q0
          cases stp with
          | segment atPC code _ _ _ =>
            dsimp only at h1; rw [Function.update_self] at h1; rw [atPC] at h2
            generalize hb : st.stP r0 s0 q0 = b at h2; generalize ha : st'.stP r0 s0 q0 = a at h1
            fin_cases b <;> simp [repProdPC] at h2 <;> subst h2 <;>
              simp [launch_prog_prod, flatProdProg, Next.cursor] at h1 <;>
              (fin_cases a <;> simp [repProdPC, prodRmwEmit, prodSetEmit] at h1 ⊢)
          | @fire _ _ _ _ _ values atPC _ evs =>
            dsimp only at h1; rw [Function.update_self] at h1; rw [atPC] at h2
            generalize hb : st.stP r0 s0 q0 = b at h2; generalize ha : st'.stP r0 s0 q0 = a at h1
            fin_cases b <;> simp [repProdPC] at h2
            · obtain ⟨rfl, rfl, rfl⟩ := h2
              have hres : flatProdAfterRmw values = .prodSet ∨ flatProdAfterRmw values = .prodStop := by
                unfold flatProdAfterRmw; split <;> simp
              rcases hres with hrmw | hrmw <;> rw [hrmw] at h1 <;>
                (fin_cases a <;> simp [repProdPC, prodRmwEmit, prodSetEmit] at h1 ⊢)
            · obtain ⟨rfl, rfl, rfl⟩ := h2
              fin_cases a <;> simp [repProdPC, prodRmwEmit, prodSetEmit] at h1 ⊢
        have hle : ∀ r s, ((5 - (st'.stP r s Bool.false).val) + (5 - (st'.stP r s Bool.true).val)) ≤
            ((5 - (st.stP r s Bool.false).val) + (5 - (st.stP r s Bool.true).val)) := by
          intro r s
          by_cases h : r = r0 ∧ s = s0
          · rcases h with ⟨rfl, rfl⟩
            cases q0
            · have hT := hstP_other r s Bool.true (by simp); rw [hT]; omega
            · have hF := hstP_other r s Bool.false (by simp); rw [hF]; omega
          · rw [hstP_other r s Bool.false (fun h' => h ⟨h'.1, h'.2.1⟩),
                hstP_other r s Bool.true (fun h' => h ⟨h'.1, h'.2.1⟩)]
        have hltSelf : ((5 - (st'.stP r0 s0 Bool.false).val) + (5 - (st'.stP r0 s0 Bool.true).val)) <
            ((5 - (st.stP r0 s0 Bool.false).val) + (5 - (st.stP r0 s0 Bool.true).val)) := by
          cases q0
          · have hT := hstP_other r0 s0 Bool.true (by simp); rw [hT]; omega
          · have hF := hstP_other r0 s0 Bool.false (by simp); rw [hF]; omega
        unfold repProgressMeasure
        have hrEq : (∑ r : Fin 4, (29 - (st'.stR r).val)) = (∑ r : Fin 4, (29 - (st.stR r).val)) := by
          congr 1; ext r; rw [hstR_eq]
        have hxEq : (∑ r : Fin 4, ∑ h : Fin 3, match st'.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) =
            (∑ r : Fin 4, ∑ h : Fin 3, match st.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) := by
          congr 1; ext r; congr 1; ext h; exact hxf_eq r h
        rw [hrEq, hxEq]
        have hsumLt : (∑ r : Fin 4, ∑ s : Fin 4, ((5 - (st'.stP r s Bool.false).val) + (5 - (st'.stP r s Bool.true).val))) <
            (∑ r : Fin 4, ∑ s : Fin 4, ((5 - (st.stP r s Bool.false).val) + (5 - (st.stP r s Bool.true).val))) := by
          apply Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum (fun s _ => hle r s))
          exact ⟨r0, Finset.mem_univ r0, Finset.sum_lt_sum (fun s _ => hle r0 s) ⟨s0, Finset.mem_univ s0, hltSelf⟩⟩
        omega
      exact ⟨_, c', st', stp, inv', hlt⟩
    · -- All 32 producers are done (`stP = 5`), so `repPubDone st r s` holds for EVERY `(r, s)`!
      have hallProd5 : ∀ r s q, (st.stP r s q).val = 5 := by
        intro r s q; have := (st.stP r s q).isLt
        by_contra hne; exact hprod ⟨r, s, q, by omega⟩
      have hallPub : ∀ r s, repPubDone st r s := by
        intro r s
        cases hw : st.winner r s with
        | some qW => exact ⟨qW, hw, by rw [hallProd5]; decide⟩
        | none =>
          rcases inv.winnerNone r s hw Bool.false with h0 | h1 | ⟨_, hle⟩
          · simp [hallProd5] at h0
          · simp [hallProd5] at h1
          · simp [hallProd5] at hle
      -- At least one ring consumer must have `stR r < 29`, otherwise `Complete c` holds!
      have hexRing : ∃ r : Fin 4, (st.stR r).val < 29 := by
        by_contra hall
        apply hnotDone
        refine ⟨?_, fun o ho => by rw [hpend] at ho; cases ho⟩
        intro a
        cases hp : prodLookup a with
        | some t =>
          have haEq := prodLookup_eq_some hp; subst haEq
          rw [inv.pcProd, show st.stP t.1 t.2.1 t.2.2 = ⟨5, by decide⟩ from Fin.ext (hallProd5 _ _ _)]; rfl
        | none =>
          cases hr : ringLookup a with
          | some r =>
            have haEq := ringLookup_eq_some hr; subst haEq
            have h29 : (st.stR r).val = 29 := by have := (st.stR r).isLt; have := not_exists.mp hall r; omega
            rw [inv.pcRing, show st.stR r = ⟨29, by decide⟩ from Fin.ext h29]; rfl
          | none =>
            exact inv.pcOther a (fun r s q hEq => by subst hEq; rw [prodLookup_prod] at hp; cases hp)
              (fun r hEq => by subst hEq; rw [ringLookup_ring] at hr; cases hr)
      -- Pick a ring consumer `r0` with minimal `stR r0` among all 4 ranks!
      have hexMin : ∃ r0 : Fin 4, (st.stR r0).val < 29 ∧ ∀ r : Fin 4, (st.stR r0).val ≤ (st.stR r).val := by
        obtain ⟨r0, _, hmin⟩ := Finset.exists_min_image Finset.univ (fun r : Fin 4 => (st.stR r).val) ⟨⟨0, by decide⟩, Finset.mem_univ _⟩
        obtain ⟨r1, hr1⟩ := hexRing
        exact ⟨r0, Nat.lt_of_le_of_lt (hmin r1 (Finset.mem_univ r1)) hr1, fun r => hmin r (Finset.mem_univ r)⟩
      obtain ⟨r0, hlt29, hmin⟩ := hexMin
      -- Show `ring r0` can step!
      have hcanRing : ∃ c', step (repairedRingLaunch w vals) c (.agent (ring r0)) c' := by
        have hpc := inv.pcRing r0
        have hdelIfGt : ∀ (k : Fin 3), repPutDonePh k ≤ (st.stR (fromRank r0)).val →
            ∃ sI dI, st.xfer (fromRank r0) k = .delivered sI dI := by
          intro k hge
          cases hx : st.xfer (fromRank r0) k with
          | delivered sI dI => exact ⟨sI, dI, rfl⟩
          | notStarted => have := (inv.xferNotStarted (fromRank r0) k).mpr hx; omega
          | inFlight sI =>
            have hm := (inv.pendingMem _).mpr ⟨fromRank r0, k, sI, hx, rfl⟩
            rw [hpend] at hm; cases hm
        generalize hp0 : st.stR r0 = p0 at hpc hlt29 hmin
        fin_cases p0
        · exact ring_ready_can_step inv r0 .s0WaitIn hpc
        · exact (ring_fire_waitIn_step_or_blocked inv r0 _ hpc).1 (hallPub r0 _)
        · exact ring_ready_can_step inv r0 .s0Put hpc
        · exact ring_fire_put_can_step inv r0 ⟨0, by decide⟩ hpc
        · exact ring_ready_can_step inv r0 .s1WaitIn hpc
        · exact (ring_fire_waitIn_step_or_blocked inv r0 _ hpc).1 (hallPub r0 _)
        · exact ring_ready_can_step inv r0 .s1WaitRed hpc
        · exact (ring_fire_waitRed_step_or_blocked inv r0 ⟨0, by decide⟩ hpc).1
            (hdelIfGt ⟨0, by decide⟩ (by have := hmin (fromRank r0); simp [repPutDonePh] at this ⊢; omega))
        · exact ring_ready_can_step inv r0 .s1K21SyncBump hpc
        · exact ring_fire_syncBump_can_step inv r0 hpc
        · exact ring_ready_can_step inv r0 .s1SyncWait hpc
        · exact ring_fire_syncWait_can_step inv r0 1 hpc (by simp [repPhaseCount, hp0])
        · exact ring_ready_can_step inv r0 .s1Put hpc
        · exact ring_fire_put_can_step inv r0 ⟨1, by decide⟩ hpc
        · exact ring_ready_can_step inv r0 .s2WaitIn hpc
        · exact (ring_fire_waitIn_step_or_blocked inv r0 _ hpc).1 (hallPub r0 _)
        · exact ring_ready_can_step inv r0 .s2WaitRed hpc
        · exact (ring_fire_waitRed_step_or_blocked inv r0 ⟨1, by decide⟩ hpc).1
            (hdelIfGt ⟨1, by decide⟩ (by have := hmin (fromRank r0); simp [repPutDonePh] at this ⊢; omega))
        · exact ring_ready_can_step inv r0 .s2K21SyncBump hpc
        · exact ring_fire_syncBump_can_step inv r0 hpc
        · exact ring_ready_can_step inv r0 .s2SyncWait hpc
        · exact ring_fire_syncWait_can_step inv r0 2 hpc (by simp [repPhaseCount, hp0])
        · exact ring_ready_can_step inv r0 .s2Put hpc
        · exact ring_fire_put_can_step inv r0 ⟨2, by decide⟩ hpc
        · exact ring_ready_can_step inv r0 .s3WaitIn hpc
        · exact (ring_fire_waitIn_step_or_blocked inv r0 _ hpc).1 (hallPub r0 _)
        · exact ring_ready_can_step inv r0 .s3WaitRed hpc
        · exact (ring_fire_waitRed_step_or_blocked inv r0 ⟨2, by decide⟩ hpc).1
            (hdelIfGt ⟨2, by decide⟩ (by have := hmin (fromRank r0); simp [repPutDonePh] at this ⊢; omega))
        · exact ring_ready_can_step inv r0 .s3K21Out hpc
        · simp at hlt29
      obtain ⟨c', stp⟩ := hcanRing
      obtain ⟨st', inv'⟩ := rep_inv_step inv stp
      -- Stepping `ring r0` increments `stR r0` by 1 (and never increases `xfer` weight or `stP` weight)!
      have hlt : repProgressMeasure st' < repProgressMeasure st := by
        have hstP_eq : ∀ r s q, st'.stP r s q = st.stP r s q := by
          intro r s q
          have h1 := inv'.pcProd r s q; have h2 := inv.pcProd r s q
          cases stp with
          | segment _ _ _ _ _ =>
            dsimp only at h1; rw [Function.update_of_ne (prod_ne_ring r s r0 q), h2] at h1
            exact repProdPC_inj h1.symm
          | fire _ _ _ =>
            dsimp only at h1; rw [Function.update_of_ne (prod_ne_ring r s r0 q), h2] at h1
            exact repProdPC_inj h1.symm
        have hstR_other : ∀ r, r ≠ r0 → st'.stR r = st.stR r := by
          intro r hne
          have h1 := inv'.pcRing r; have h2 := inv.pcRing r
          have hneA : ring r ≠ ring r0 := fun hEq => hne (ring_inj hEq)
          cases stp with
          | segment _ _ _ _ _ =>
            dsimp only at h1; rw [Function.update_of_ne hneA, h2] at h1
            exact repRingPC_inj h1.symm
          | fire _ _ _ =>
            dsimp only at h1; rw [Function.update_of_ne hneA, h2] at h1
            exact repRingPC_inj h1.symm
        have hstR_gt : (st.stR r0).val < (st'.stR r0).val := by
          have h1 := inv'.pcRing r0; have h2 := inv.pcRing r0
          cases stp with
          | @segment _ pc0 _ _ atPC _ _ _ _ =>
            dsimp only at h1; rw [Function.update_self] at h1; rw [atPC] at h2
            cases pc0 with
            | ring st0 =>
              obtain ⟨hb, hnext⟩ := repRingPC_next_ready r0 (st.stR r0) st0 c.mem h2.symm (inv.ringGuard r0)
              rw [launch_prog_ring, hnext] at h1
              have hEq := repRingPC_inj h1.symm
              rw [hEq]; simp
            | _ =>
              generalize hb : st.stR r0 = b at h2; fin_cases b <;> simp [repRingPC] at h2
          | fire atPC _ _ =>
            dsimp only at h1; rw [Function.update_self] at h1; rw [atPC] at h2
            obtain ⟨hb, hnext⟩ := repRingPC_next_waiting r0 (st.stR r0) _ _ _ h2.symm _
            rw [hnext] at h1
            have hEq := repRingPC_inj h1.symm
            rw [hEq]; simp
        have hxf_le : ∀ r h,
            (match st'.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) ≤
            (match st.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) := by
          intro r h
          cases hx : st.xfer r h with
          | notStarted =>
            cases st'.xfer r h with
            | notStarted => exact Nat.le_refl 2
            | inFlight _ => exact Nat.le_succ 1
            | delivered _ _ => exact Nat.zero_le 2
          | inFlight sI =>
            have hm := (inv.pendingMem _).mpr ⟨r, h, sI, hx, rfl⟩; rw [hpend] at hm; cases hm
          | delivered sI dI =>
            have hhd := (inv.histXferDeliv r h sI dI hx).1
            rw [inv'.uniqDeliv dI r h sI (step_history_mono stp hhd)]
        unfold repProgressMeasure
        have hpEq : (∑ r : Fin 4, ∑ s : Fin 4, ((5 - (st'.stP r s Bool.false).val) + (5 - (st'.stP r s Bool.true).val))) =
            (∑ r : Fin 4, ∑ s : Fin 4, ((5 - (st.stP r s Bool.false).val) + (5 - (st.stP r s Bool.true).val))) := by
          congr 1; ext r; congr 1; ext s; rw [hstP_eq, hstP_eq]
        have hxLe : (∑ r : Fin 4, ∑ h : Fin 3, match st'.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) ≤
            (∑ r : Fin 4, ∑ h : Fin 3, match st.xfer r h with | .notStarted => 2 | .inFlight _ => 1 | .delivered _ _ => 0) :=
          Finset.sum_le_sum (fun r _ => Finset.sum_le_sum (fun h _ => hxf_le r h))
        have hrLt : (∑ r : Fin 4, (29 - (st'.stR r).val)) < (∑ r : Fin 4, (29 - (st.stR r).val)) := by
          apply Finset.sum_lt_sum (fun r _ => by
            by_cases h : r = r0
            · subst h; omega
            · rw [hstR_other r h])
          exact ⟨r0, Finset.mem_univ r0, by omega⟩
        omega
      exact ⟨_, c', st', stp, inv', hlt⟩

private theorem rep_can_complete_of_inv {w vals init} :
    ∀ n st c, RepInvAt w vals init st c → repProgressMeasure st ≤ n →
      ∃ rest g, Run (repairedRingLaunch w vals) c rest g ∧ Complete g
  | 0, st, c, inv, hle => by
    by_cases hdone : Complete c
    · exact ⟨[], c, .nil _, hdone⟩
    · obtain ⟨_, _, st', _, _, hlt⟩ := rep_progress_step_exists inv hdone
      omega
  | n + 1, st, c, inv, hle => by
    by_cases hdone : Complete c
    · exact ⟨[], c, .nil _, hdone⟩
    · obtain ⟨ch, c', st', stp, inv', hlt⟩ := rep_progress_step_exists inv hdone
      obtain ⟨rest, g, run', done'⟩ := rep_can_complete_of_inv n st' c' inv' (by omega)
      exact ⟨ch :: rest, g, .cons stp run', done'⟩

/-- Deadlock freedom (`CanCompleteFromEveryPrefix`) for `repairedRingLaunch w vals`
(`reach := .ownRank`). Zero trust assumptions. -/
theorem repairedRing_can_complete_from_every_prefix {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init) :
    CanCompleteFromEveryPrefix (repairedRingLaunch w vals) init := by
  intro sched f run
  obtain ⟨st, inv⟩ := rep_run_inv hClr hEnv run
  exact rep_can_complete_of_inv (repProgressMeasure st) st f inv (Nat.le_refl _)

/-- Existence of a race-free completing schedule (`Completes`) for `repairedRingLaunch w vals`
(`reach := .ownRank`). Zero trust assumptions. -/
theorem repairedRing_completes {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init) :
    Completes (repairedRingLaunch w vals) init := by
  obtain ⟨sched, final, run, done_⟩ :=
    repairedRing_can_complete_from_every_prefix hClr hEnv [] _ (.nil _)
  exact ⟨sched, final, run, done_, repairedRing_drf hClr hEnv sched final run⟩

/-! ## Postcondition, signed S7 `gemmReduceScatter`, `ImplementsAll`, and headline launch root -/

/-- Final-state postcondition for `repairedRingLaunch w vals`: all 8 `bf16` output cells hold
exact `ringOrder r` sums plus untouched-cell frame outside `WrittenByRepairedRing`. -/
def RepairedRingPost (vals : Fin 4 → Fin 4 → Bool → ℝ) (init : DistState) (final : Config RPC) : Prop :=
  (∀ (r : Fin 4) (q : Bool),
    final.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => vals p r q)))) ∧
  (∀ p : Addr, ¬ WrittenByRepairedRing p → final.mem.cell p = init.cell p)

/-- Final-state S7 `gemmReduceScatter` postcondition + untouched-cell frame for `repairedRingLaunch`. -/
def RepairedRingGemmPost
    (A : RankTensor 4 (TileIndex [4 * 1, 2])) (B : RankTensor 4 (TileIndex [2, 2]))
    (init : DistState) (final : Config RPC) : Prop :=
  (∀ (r : Fin 4) (q : Bool),
    final.mem.cell (outAddr r q) =
      .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r (⟨0, by decide⟩, colFin q, PUnit.unit))) ∧
    final.mem.cell (outAddr r q) =
      .of .bf16 (some (∑ p : Fin 4, ∑ k : Fin 2,
        A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
          B p (k, colFin q, PUnit.unit)))) ∧
  (∀ p : Addr, ¬ WrittenByRepairedRing p → final.mem.cell p = init.cell p)

private theorem rep_post_of_complete {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init)
    (run : Run (repairedRingLaunch w vals) ((repairedRingLaunch w vals).initial init) sched final)
    (hdone : Complete final) :
    RepairedRingPost vals init final := by
  obtain ⟨st, inv⟩ := rep_run_inv hClr hEnv run
  refine ⟨fun r q => ?_, inv.frameCell⟩
  have hpc := inv.pcRing r
  rw [hdone.1 (ring r)] at hpc
  have h29 : (st.stR r).val = 29 := by
    generalize h0 : st.stR r = p0 at hpc; fin_cases p0 <;> simp [repRingPC] at hpc ⊢
  rw [inv.outCell r q (by simp [repK21DonePh, h29]), partialSum_three_eq_ringOrder]

/-- `ImplementsAll` for `repairedRingLaunch w vals` (`reach := .ownRank`): `Safe` plus exact
`ringOrder` output cells and untouched-cell frame on every completed schedule. -/
theorem repairedRing_implements_all {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init) :
    ImplementsAll (repairedRingLaunch w vals) init (RepairedRingPost vals init) :=
  ⟨repairedRing_safe hClr hEnv, fun _ _ run hdone => rep_post_of_complete hClr hEnv run hdone⟩

/-- Signed S7 `gemmReduceScatter` output relation + untouched-cell frame on every completed
schedule of `repairedRingLaunch` (`reach := .ownRank`). -/
theorem repairedRing_gemm_reduce_scatter (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, 2])) (B : RankTensor 4 (TileIndex [2, 2]))
    (init : DistState) (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init)
    {sched final}
    (run : Run (repairedRingLaunch w
      (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)))
      ((repairedRingLaunch w
        (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit))).initial init)
      sched final)
    (hdone : Complete final) :
    RepairedRingGemmPost A B init final := by
  let vals : Fin 4 → Fin 4 → Bool → ℝ :=
    fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)
  obtain ⟨hOut, hFrame⟩ := rep_post_of_complete hClr hEnv run hdone
  refine ⟨fun r q => ?_, hFrame⟩
  have h1 := hOut r q
  have hS7 : (ringOrder r).eval (fun p => vals p r q) =
      gemmReduceScatter (fun r' _ => ringOrder r') A B r (⟨0, by decide⟩, colFin q, PUnit.unit) := rfl
  have hSum : (ringOrder r).eval (fun p => vals p r q) =
      ∑ p : Fin 4, ∑ k : Fin 2,
        A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
          B p (k, colFin q, PUnit.unit) := by
    rw [hS7, gemmReduceScatter_eq_sum_of_covers _ A B r ⟨0, by decide⟩ (colFin q) (ringOrder_covers r)]
  exact ⟨h1.trans (by rw [hS7]), h1.trans (by rw [hSum])⟩

/-- **Single combined launch-level root theorem** for our own newly written single-CTA fused
ring, not the upstream form (`ring_reduce_scatter_fused_kernel`), sitting **beside** the
unchanged signed T08 model rows (`179–185`):

Over every schedule of all 36 CTAs (32 K19 flat-buffer producers + 4 verbatim-compiled
`compiledRingBody` single-CTA fused ring consumers under `reach := .ownRank`, `symm := isFlatSymm`,
single call from cleared flags `ClearedRingFlags init` and launch registers `RepairedRingEnv init`),
establishes `ImplementsAll` (yielding `Safe`, `SoundLaunch`, `DRF`, `¬ Fault`, exact S7
`gemmReduceScatter` outputs on all 4 ranks × 2 columns, and untouched-cell frame),
`Completes`, and `CanCompleteFromEveryPrefix`. Carries A24 (`Assumption.t08_ring_wait_acquire`,
owner list 43 item 10 option (a)) as an explicit semantic-source premise for the compiled
`.shmem .acquire` signal wait on `redFlagAddr r s`. -/
theorem repairedRing_launch_correct (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, 2])) (B : RankTensor 4 (TileIndex [2, 2]))
    (init : DistState) (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    let vals : Fin 4 → Fin 4 → Bool → ℝ :=
      fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)
    ImplementsAll (repairedRingLaunch w vals) init (RepairedRingGemmPost A B init) ∧
    Completes (repairedRingLaunch w vals) init ∧
    CanCompleteFromEveryPrefix (repairedRingLaunch w vals) init :=
  ⟨⟨repairedRing_safe hClr hEnv, fun _ _ run hdone => repairedRing_gemm_reduce_scatter w A B init hClr hEnv run hdone⟩,
    repairedRing_completes hClr hEnv,
    repairedRing_can_complete_from_every_prefix hClr hEnv⟩

#axiomsClean repairedRing_drf
#axiomsClean repairedRing_no_fault
#axiomsClean repairedRing_safe
#axiomsClean repairedRing_can_complete_from_every_prefix
#axiomsClean repairedRing_completes
#axiomsClean repairedRing_implements_all
#axiomsClean repairedRing_gemm_reduce_scatter
#axiomsClean repairedRing_launch_correct

/--
info: Trust assumptions used by repairedRing_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions repairedRing_drf

/--
info: Trust assumptions used by repairedRing_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions repairedRing_no_fault

/--
info: Trust assumptions used by repairedRing_safe:
  none
-/
#guard_msgs in
#print_trust_assumptions repairedRing_safe

/--
info: Trust assumptions used by repairedRing_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions repairedRing_can_complete_from_every_prefix

/--
info: Trust assumptions used by repairedRing_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions repairedRing_completes

/--
info: Trust assumptions used by repairedRing_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions repairedRing_implements_all

/--
info: Trust assumptions used by repairedRing_gemm_reduce_scatter:
  none
-/
#guard_msgs in
#print_trust_assumptions repairedRing_gemm_reduce_scatter

/--
info: Trust assumptions used by repairedRing_launch_correct:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions repairedRing_launch_correct

end
end VeriTile.Bench.T08.K21RepairedRingLaunch

#stmtSurfaceSubset VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRing_launch_correct ⊆
  [VeriTile.Bench.T08.K21RepairedRingLaunch.RPC,
   VeriTile.Bench.T08.K21RepairedRingLaunch.RepairedRingEnv,
   VeriTile.Bench.T08.K21RepairedRingLaunch.RepairedRingGemmPost,
   VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch,
   VeriTile.Bench.T08.RingHandoff.ClearedRingFlags,
   VeriTile.Bench.T08.RingHandoff.colFin,
   VeriTile.Dist.Assumption.t08_ring_wait_acquire,
   VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.RankTensor,
   VeriTile.Dist.gemm,
   VeriTile.Triton.TileIndex]
