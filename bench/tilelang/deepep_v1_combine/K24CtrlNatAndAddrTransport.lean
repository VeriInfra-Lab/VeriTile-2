/-
Copyright (c) 2026 VeriInfra-Lab. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1_combine.MultiRankGenK22Bridge

/-!
# DeepEP v1 `#2954` G4 Control, S4 Address-Bijection Transport & K24 `ctrlNat` → K26 Bridge (`#2600`)

UNSIGNED. Additive hand-side composition module addressing Interface Table `8059652563` §5 items
1, 2, 3, and 8 plus `#2954` follow-up G4 (owner list 84 item 1), without modifying any existing
Lean file, `GeneratedK24*`, or any signed/frozen table:

1. **`#2954` Follow-Up G4 — Combinator-Level Negative Control (`neg_multiRankDisjointLaunch_crossRankStore_not_drf`):**
   Constructs a 2-rank family `crossRankSingleLaunch : Fin 2 → Launch CrossRankPC` where each rank's
   launch is `DRF` in isolation (`crossRankSingleLaunch_drf`), `MultiRankCompat 2 crossRankSingleLaunch`
   holds, and rank 1 violates `RankLocalLaunch.emit_rank` by plain-storing to rank 0's global cell;
   proves `¬ DRF (multiRankDisjointLaunch 2 crossRankSingleLaunch crossRankStoreFamily_compat) σ₀`.

2. **Polymorphic S4 Launch Address-Bijection Transport (`renameLaunchAddrs`) & Unified Row-Major Map:**
   - Given ANY address equivalence `φ : Addr ≃ Addr` preserving `space` and `region`, and ANY
     `L : Launch PC` with `L.reach = .global` and `L.cells.put = DistState.putCell`,
     `renameLaunchAddrs φ L` transports `SoundLaunch`, `DRF`, `¬ Fault`, `Safe`,
     `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` 1-to-1 across
     `transportStateUnderMap φ`.
   - Constructs `sendHeadToRowMajorEquiv N T : Addr ≃ Addr` sending `chSendHeadAddr s t d`
     (`Nat.pair t d`) to row-major `extSendHeadAddr N s t d` (`t * N + d`) for all `t < T, d < N`,
     while leaving every non-`send_head` address unchanged.
   - Applies `renameLaunchAddrs` to `memRoutedExtDispatchLaunch` and
     `memRoutedExtCachedDispatchLaunch`, producing `rowMajorSHDispatchLaunch` and
     `rowMajorSHCachedDispatchLaunch` that write `send_head` directly at row-major `t * N + d`.
   - Defines ONE unified chain-wide row-major address map `deepepUnifiedAddrMap N C` agreeing with
     `k22RowMajorAddrMap` on K22 outputs, with `deepepChainAddrMap` on K23/K24 control and matrix
     regions, and acting as the identity on row-major `send_head`, `x`, `recv_x`, and `barrier_signal`.

3. **K24 Option (a) `ctrlNat` + `K24ExtraCleared` → K26 Consumption & `barrier_signal` Carry-Over:**
   - Mirrors `#2834`'s exact `natOfIntCell`, `ctrlNat`, `K24ExtraCleared`, `K24WordInitCounting`,
     and `K24WordInitBound` definitions, generalized to multi-launch headroom `K24WordInitHeadroom N k σ`
     (`n + k < 2 ^ 32`, with `K24WordInitHeadroom N 1 σ ↔ K24WordInitBound N σ`).
   - Takes K24's postcondition (`AfterNotifyCachedDispatchFrame N σ (ctrlNat N f24.mem)` plus
     `K24ExtraCleared` int32 zero on `0 < c < C` and `+1` on `barrier_signal`) strictly as a named
     contract `K24WrapPostContract`, proves exact discharge of
     `AfterNotifyExtCachedDispatchWithChPrefix E` via `k24CtrlToExtState`, proves K26 execution
     on `rowMajorSHCachedDispatchLaunch` and run correspondence under `ctrlNat`, and provides
     single-change negative controls for omitting `ctrlNat`, omitting `K24ExtraCleared` on channel 1,
     and exhausted `barrier_signal` headroom.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport

open VeriTile.Dist
open VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName BlockState)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric (canonicalCellWrites recvSrcIdxAddr rankPrefixAddr recvTopkIdxAddr recvTopkWeightAddr)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
open VeriTile.Bench.TileScaleDeepEPV1.Layout
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract (AfterNotifyCachedDispatchFrame IsChannelCtrlAddr ctrlAddr startOff endOff headAddr tailAddr)
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndGeneralK28
open VeriTile.Bench.TileScaleDeepEPV1Combine.MemoryRoutedK23K25
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMemoryRouted
open VeriTile.Bench.TileScaleDeepEPV1Combine.MultiRankGenK22Bridge

/-! ## Section 1: `#2954` Follow-Up G4 — Combinator-Level Negative Control for `multiRankDisjointLaunch` -/

/-- Minimal 2-state program counter for the G4 cross-rank store negative control. -/
inductive CrossRankPC where
  | doStore
  | done
  deriving DecidableEq

/-- Shared global cell on rank 0 targeted by both ranks in the G4 negative control. -/
def g4TargetAddr : Addr := ⟨.global 0, ⟨"g4_cell"⟩, 0⟩

/-- Single-rank launch where `.rank r` plain-stores `.of .nat (r + 1)` to `g4TargetAddr`
(which lives on rank `0`, so `r = 1` violates `RankLocalLaunch.emit_rank`). -/
def crossRankSingleLaunch (r : Fin 2) : Launch CrossRankPC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc _ =>
        if a = .rank r.val then
          match pc with
          | .doStore =>
            .emitGroup ⟨.rank r.val, .access .store g4TargetAddr .plain, .store (.of .nat (r.val + 1))⟩
              [] (fun _ => .done)
          | .done => .finish
        else .finish }
  start a := if a = .rank r.val then some .doStore else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-- The 2-rank family `crossRankSingleLaunch` satisfies `MultiRankCompat 2`. -/
def crossRankStoreFamily_compat : MultiRankCompat 2 crossRankSingleLaunch where
  symm := fun _ => Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites
  symm_eq _ := rfl
  reach_eq _ := rfl
  gridRank_eq _ := rfl
  abstractInitial_eq _ _ _ := rfl
  roster_eq _ _ _ := rfl
  cells_eq _ := rfl

/-- Rank 1's launch violates `RankLocalLaunch 1` because `.rank 1` emits a plain store to
`g4TargetAddr` whose rank is `0 ≠ 1`. -/
theorem crossRankSingleLaunch_rank1_not_rankLocal :
    ¬ RankLocalLaunch 1 (crossRankSingleLaunch ⟨1, by decide⟩) := by
  intro hRL
  have hEmit := hRL.emit_rank (.rank 1) .doStore Protocol.Examples.exampleState
    ⟨.rank 1, .access .store g4TargetAddr .plain, .store (.of .nat 2)⟩ [] (fun _ => .done)
    rfl rfl
  have hHead := hEmit ⟨.rank 1, .access .store g4TargetAddr .plain, .store (.of .nat 2)⟩
    List.mem_cons_self
  have hAcc := hHead.2.2.1 .store g4TargetAddr .plain (by simp [Event.accesses])
  simp [addrRank, spaceRank, g4TargetAddr] at hAcc

private def CrossRankSingleInv (r : Fin 2) (s : Config CrossRankPC) : Prop :=
  (∀ o ∈ s.history, o.program? = some (.rank r.val)) ∧
  (∀ a, a ≠ .rank r.val → s.pc a = none) ∧
  (∀ h tl k, s.pc (.rank r.val) = some (.waiting h tl k) →
    h = ⟨.rank r.val, .access .store g4TargetAddr .plain, .store (.of .nat (r.val + 1))⟩ ∧
    tl = []) ∧
  s.pending = []

private theorem crossRankSingleLaunch_inv (r : Fin 2) {s f : Config CrossRankPC} {sched : Schedule}
    (hRun : Run (crossRankSingleLaunch r) s sched f) (hInv : CrossRankSingleInv r s) :
    CrossRankSingleInv r f := by
  induction hRun with
  | nil => exact hInv
  | @cons s t u c cs hStep _ ih =>
    obtain ⟨hH, hPC, hWait, hPend⟩ := hInv
    cases hStep with
    | @segment a pc seg mem atPC hCode hOwner _ _ =>
      have ha : a = .rank r.val := by
        by_contra hne
        rw [hPC a hne] at atPC; cases atPC
      subst ha
      apply ih
      refine ⟨?_, ?_, ?_, hPend⟩
      · intro o ho
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hH o ho
        · rfl
      · intro b hb
        simp only [Function.update_of_ne hb]
        exact hPC b hb
      · intro h tl k hEq
        simp only [Function.update_self, crossRankSingleLaunch, ↓reduceIte] at hEq
        cases pc with
        | doStore =>
          simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hEq
          exact ⟨hEq.1.symm, hEq.2.1.symm⟩
        | done => simp [Next.cursor] at hEq
    | @fire a h tl k final values atPC _ events =>
      have ha : a = .rank r.val := by
        by_contra hne
        rw [hPC a hne] at atPC; cases atPC
      subst ha
      obtain ⟨rfl, rfl⟩ := hWait h tl k atPC
      cases events with
      | cons _ _ _ hFire hRest =>
        cases hRest with
        | nil =>
          cases hFire with
          | store =>
            apply ih
            refine ⟨?_, ?_, ?_, hPend⟩
            · intro o ho
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hH o ho
              · rfl
            · intro b hb
              simp only [Function.update_of_ne hb]
              exact hPC b hb
            · intro h' tl' k' hEq
              simp [Function.update_self] at hEq
    | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
      rw [hPend] at outstanding
      cases pre with
      | nil => cases outstanding
      | cons _ _ => cases outstanding

/-- UNSIGNED (`#2954` G4). Each per-rank launch `crossRankSingleLaunch r` is `DRF` in isolation
(every history occurrence belongs to the single active agent `.rank r`, so any two occurrences
are ordered by program order). -/
theorem crossRankSingleLaunch_drf (r : Fin 2) (σ₀ : DistState) :
    DRF (crossRankSingleLaunch r) σ₀ := by
  intro sched f hRun ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, _, _, _, _, hNoHB⟩
  have hInit : CrossRankSingleInv r ((crossRankSingleLaunch r).initial σ₀) := by
    refine ⟨(fun _ ho => nomatch ho), fun a ha => ?_, fun h tl k hEq => ?_, rfl⟩
    · simp [Launch.initial, crossRankSingleLaunch, ha]
    · simp [Launch.initial, crossRankSingleLaunch] at hEq
  have hInv := crossRankSingleLaunch_inv r hRun hInit
  have hx : x.program? = some (.rank r.val) := hInv.1 x (List.mem_of_getElem? hxi)
  have hy : y.program? = some (.rank r.val) := hInv.1 y (List.mem_of_getElem? hyj)
  exact hNoHB (.single ⟨x, y, hxi, hyj, hij, Or.inl ⟨.rank r.val, hx, hy⟩⟩)

/-- UNSIGNED (`#2954` G4). **Combinator-level negative control for `multiRankDisjointLaunch`:**
even when BOTH rank launches are `DRF` alone and `MultiRankCompat 2` holds, violating
`RankLocalLaunch.emit_rank` (rank 1 plain-storing rank 0's cell) makes the concurrent combined
launch NOT `DRF` (unordered write-write data race on `g4TargetAddr`). -/
theorem neg_multiRankDisjointLaunch_crossRankStore_not_drf (σ₀ : DistState) :
    ¬ DRF (multiRankDisjointLaunch 2 crossRankSingleLaunch crossRankStoreFamily_compat) σ₀ := by
  intro hDRF
  let L := multiRankDisjointLaunch 2 crossRankSingleLaunch crossRankStoreFamily_compat
  let s0 : Config CrossRankPC := L.initial σ₀
  let e0 : Emission := ⟨.rank 0, .access .store g4TargetAddr .plain, .store (.of .nat 1)⟩
  let e1 : Emission := ⟨.rank 1, .access .store g4TargetAddr .plain, .store (.of .nat 2)⟩
  have hs0_r0 : s0.pc (.rank 0) = some (.ready .doStore) := by
    simp [s0, L, Launch.initial, multiRankDisjointLaunch, crossRankSingleLaunch, Agent.rankOf]
  have hs0_r1 : s0.pc (.rank 1) = some (.ready .doStore) := by
    simp [s0, L, Launch.initial, multiRankDisjointLaunch, crossRankSingleLaunch, Agent.rankOf]
  let s1 : Config CrossRankPC :=
    { s0 with
      history := s0.history ++ [.segment (.rank 0) ∅ ∅]
      pc := Function.update s0.pc (.rank 0) (some (.waiting e0 [] (fun _ => .done))) }
  have hstep1 : step L s0 (.agent (.rank 0)) s1 := by
    have hRaw := step.segment (l := L) (s := s0) (mem := s0.mem) hs0_r0 rfl rfl
      (fun p hp => by simp [L, multiRankDisjointLaunch, crossRankSingleLaunch, Agent.rankOf, idleSegment] at hp)
      (by simp [L, multiRankDisjointLaunch, crossRankSingleLaunch, Agent.rankOf, idleSegment])
    simpa [s1, e0, L, multiRankDisjointLaunch, crossRankSingleLaunch, Agent.rankOf, idleSegment, Next.cursor] using hRaw
  have hs1_r0 : s1.pc (.rank 0) = some (.waiting e0 [] (fun _ => .done)) := by simp [s1]
  let s2 : Config CrossRankPC :=
    { mem := L.cells.put s1.mem g4TargetAddr (.of .nat 1)
      pending := s1.pending
      history := s1.history ++ [.issued (.rank 0) e0]
      pc := Function.update s1.pc (.rank 0) (some (.ready .done)) }
  have hfg0 : FireGroup L (.rank 0) s1.toMachine [e0] s2.toMachine [none] := by
    refine FireGroup.cons
      (by
        intro kind p mode hk
        simp only [e0, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hk
        obtain ⟨rfl, rfl, rfl⟩ := hk
        simp [AccessibleAt, Accessible, Agent.rankOf, L, multiRankDisjointLaunch, crossRankStoreFamily_compat, g4TargetAddr])
      (by intro _ _ _ _ ⟨t, hPend, _⟩; simp [Transfer.pending, s1, s0, Launch.initial, Machine.trace, Occurrence.event?] at hPend)
      (by simp [PendingFence, PendingArrival, e0, s1, s0, Launch.initial])
      (Fire.store (.rank 0) g4TargetAddr .plain (.of .nat 1))
      (FireGroup.nil _)
  have hstep2 : step L s1 (.agent (.rank 0)) s2 :=
    step.fire hs1_r0 (fun x hx => by simp at hx; subst hx; rfl) hfg0
  have hs2_r1 : s2.pc (.rank 1) = some (.ready .doStore) := by
    have hne : (Agent.rank 1) ≠ Agent.rank 0 := by decide
    simp [s2, s1, Function.update_of_ne hne, hs0_r1]
  let s3 : Config CrossRankPC :=
    { s2 with
      history := s2.history ++ [.segment (.rank 1) ∅ ∅]
      pc := Function.update s2.pc (.rank 1) (some (.waiting e1 [] (fun _ => .done))) }
  have hstep3 : step L s2 (.agent (.rank 1)) s3 := by
    have hRaw := step.segment (l := L) (s := s2) (mem := s2.mem) hs2_r1 rfl rfl
      (fun p hp => by simp [L, multiRankDisjointLaunch, crossRankSingleLaunch, Agent.rankOf, idleSegment] at hp)
      (by simp [L, multiRankDisjointLaunch, crossRankSingleLaunch, Agent.rankOf, idleSegment])
    simpa [s3, e1, L, multiRankDisjointLaunch, crossRankSingleLaunch, Agent.rankOf, idleSegment, Next.cursor] using hRaw
  have hs3_r1 : s3.pc (.rank 1) = some (.waiting e1 [] (fun _ => .done)) := by simp [s3]
  let s4 : Config CrossRankPC :=
    { mem := L.cells.put s3.mem g4TargetAddr (.of .nat 2)
      pending := s3.pending
      history := s3.history ++ [.issued (.rank 1) e1]
      pc := Function.update s3.pc (.rank 1) (some (.ready .done)) }
  have hfg1 : FireGroup L (.rank 1) s3.toMachine [e1] s4.toMachine [none] := by
    refine FireGroup.cons
      (by
        intro kind p mode hk
        simp only [e1, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hk
        obtain ⟨rfl, rfl, rfl⟩ := hk
        simp [AccessibleAt, Accessible, Agent.rankOf, L, multiRankDisjointLaunch, crossRankStoreFamily_compat, g4TargetAddr])
      (by intro _ _ _ _ ⟨t, hPend, _⟩; simp [Transfer.pending, s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, e0] at hPend)
      (by simp [PendingFence, PendingArrival, e1, s3, s2, s1, s0, Launch.initial])
      (Fire.store (.rank 1) g4TargetAddr .plain (.of .nat 2))
      (FireGroup.nil _)
  have hstep4 : step L s3 (.agent (.rank 1)) s4 :=
    step.fire hs3_r1 (fun x hx => by simp at hx; subst hx; rfl) hfg1
  have hRun : Run L s0 [.agent (.rank 0), .agent (.rank 0), .agent (.rank 1), .agent (.rank 1)] s4 :=
    Run.cons hstep1 (Run.cons hstep2 (Run.cons hstep3 (Run.cons hstep4 (Run.nil s4))))
  apply hDRF _ _ hRun
  have hHist : s4.history =
      [.segment (.rank 0) ∅ ∅,
       .issued (.rank 0) ⟨.rank 0, .access .store g4TargetAddr .plain, .store (.of .nat 1)⟩,
       .segment (.rank 1) ∅ ∅,
       .issued (.rank 1) ⟨.rank 1, .access .store g4TargetAddr .plain, .store (.of .nat 2)⟩] := by
    simp [s4, s3, s2, s1, s0, e0, e1, Launch.initial]
  refine ⟨1, 3,
    .issued (.rank 0) ⟨.rank 0, .access .store g4TargetAddr .plain, .store (.of .nat 1)⟩,
    .issued (.rank 1) ⟨.rank 1, .access .store g4TargetAddr .plain, .store (.of .nat 2)⟩,
    g4TargetAddr, .store, .store, .plain, .plain,
    by decide, by simp [hHist], by simp [hHist],
    by simp [Occurrence.access, Event.accesses],
    by simp [Occurrence.access, Event.accesses],
    Or.inl rfl,
    by simp [Mode.AtomicFor],
    ?_⟩
  -- No HB edge can cross from rank 0 (indices 0, 1) to rank 1 (indices 2, 3) because no sync/barrier/delivery exists.
  intro hHB
  have hNoCross : ∀ {u v : Nat}, HB L s4.history g4TargetAddr u v → u < 2 → v < 2 := by
    have hStepNoCross : ∀ {u v : Nat}, DirectHB L s4.history g4TargetAddr u v → u < 2 → v < 2 := by
      intro u v d hu
      obtain ⟨x, y, hxu, hyv, huv, hCase⟩ := d
      have hRank0 : x.program? = some (.rank 0) ∧
          ∀ e, x.event? = some e → (∀ c m, e.2.releaseOf? = some (c, m) → m = .plain) ∧ e.2.bump? = none := by
        rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
        · simp [hHist] at hxu; subst hxu; simp [Occurrence.program?, Occurrence.event?]
        · simp [hHist] at hxu; subst hxu
          refine ⟨by simp [Occurrence.program?], fun e he => ?_⟩
          simp only [Occurrence.event?, Option.some.injEq] at he
          subst he
          refine ⟨fun c m hR => ?_, by decide⟩
          simp [Event.releaseOf?] at hR
          exact hR.2.2.symm
      have hNoDeliv : ∀ a t st, x ≠ .delivered a t st := by
        rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
        · simp [hHist] at hxu; subst hxu; intro a t st h; cases h
        · simp [hHist] at hxu; subst hxu; intro a t st h; cases h
      have hNoInit : ∀ a t, x.event? ≠ some (a, .initiate t) := by
        rcases (show u = 0 ∨ u = 1 by omega) with rfl | rfl
        · simp [hHist] at hxu; subst hxu; simp [Occurrence.event?]
        · simp [hHist] at hxu; subst hxu; simp [Occurrence.event?]
      rcases hCase with ⟨a, hxa, hya⟩ | hRound | ⟨a, t, hxi, _⟩ | ⟨a, b, c, m, hxa, _, hRel, _, hSync⟩ | hRest
      · rw [hRank0.1] at hxa; cases hxa
        by_contra hv
        have hlt : v < s4.history.length := by
          by_contra hge
          have hNone : s4.history[v]? = none := List.getElem?_eq_none (Nat.le_of_not_lt hge)
          rw [hNone] at hyv; cases hyv
        have hv' : v = 2 ∨ v = 3 := by simp [hHist] at hlt; omega
        rcases hv' with rfl | rfl
        · simp [hHist] at hyv; subst hyv; simp [Occurrence.program?] at hya
        · simp [hHist] at hyv; subst hyv; simp [Occurrence.program?] at hya
      · obtain ⟨c, a, b, m, m', members, k, _, _, _, _, _, _, _, _, hSrc, _⟩ := hRound
        rw [hxu] at hSrc
        have hSrc' : x.event? = some (a, .bump ⟨c, .add, 1, m⟩) := by simpa using hSrc
        have hB := (hRank0.2 _ hSrc').2
        simp [Event.bump?] at hB
      · exact absurd hxi (hNoInit a t)
      · rcases hSync with ⟨c', m1, m2, hR1, _, hP⟩
        have hm1 : m1 = .plain := (hRank0.2 _ hxa).1 c' m1 hR1
        subst hm1; cases m2 <;> simp [Mode.Pairs] at hP
      · rcases hRest with hCount | hBar | hQuiet
        · obtain ⟨a, ev, _, _, _, _, _, _, _, _, hSrc, hBump, _, _⟩ := hCount
          rw [hxu] at hSrc
          have hSrc' : x.event? = some (a, ev) := by simpa using hSrc
          rw [(hRank0.2 _ hSrc').2] at hBump; cases hBump
        · obtain ⟨a, t, st, _, _, _, hDel, _⟩ := hBar
          rw [hxu] at hDel; cases hDel; exact (hNoDeliv a t st rfl).elim
        · obtain ⟨a, t, st, _, _, _, _, _, hDel, _⟩ := hQuiet
          rw [hxu] at hDel; cases hDel; exact (hNoDeliv a t st rfl).elim
    intro u v hEdge
    induction hEdge with
    | single d => exact hStepNoCross d
    | tail _ d ih => intro hu; exact hStepNoCross d (ih hu)
  exact absurd (hNoCross hHB (by decide)) (by decide)

/-! ## Section 2: Polymorphic S4 Launch Address-Bijection Transport (`renameLaunchAddrs`) & Unified Row-Major Map -/

/-- Address equivalence preserving `space` and `region` (so scope visibility and symmetric-heap
checks are invariant under renaming). -/
structure AddrBij where
  equiv : Addr ≃ Addr
  space_eq : ∀ p, (equiv p).space = p.space
  region_eq : ∀ p, (equiv p).region = p.region

namespace AddrBij

def symm (φ : AddrBij) : AddrBij where
  equiv := φ.equiv.symm
  space_eq q := by
    have h := φ.space_eq (φ.equiv.symm q)
    simpa using h.symm
  region_eq q := by
    have h := φ.region_eq (φ.equiv.symm q)
    simpa using h.symm

@[simp] theorem symm_apply_apply (φ : AddrBij) (p : Addr) : φ.equiv.symm (φ.equiv p) = p :=
  φ.equiv.symm_apply_apply p

@[simp] theorem apply_symm_apply (φ : AddrBij) (q : Addr) : φ.equiv (φ.equiv.symm q) = q :=
  φ.equiv.apply_symm_apply q

def mapCounter (φ : AddrBij) : Counter → Counter
  | .word p => .word (φ.equiv p)
  | .phase c i => .phase c i
  | .rendezvous i => .rendezvous i
  | .delivered a => .delivered a

def mapBump (φ : AddrBij) (b : Bump) : Bump :=
  { b with counter := φ.mapCounter b.counter }

def mapTransfer (φ : AddrBij) (t : Transfer) : Transfer :=
  { t with
    src := t.src.map φ.equiv
    dst := t.dst.map φ.equiv
    completion := t.completion.map φ.mapBump }

def mapEvent (φ : AddrBij) : Event → Event
  | .access k p m => .access k (φ.equiv p) m
  | .fence m => .fence m
  | .bump b => .bump (φ.mapBump b)
  | .wait c cmp n m => .wait (φ.mapCounter c) cmp n m
  | .initiate t => .initiate (φ.mapTransfer t)
  | .complete t => .complete (φ.mapTransfer t)

def mapEmission (φ : AddrBij) (x : Emission) : Emission :=
  { x with event := φ.mapEvent x.event }

def mapOutstanding (φ : AddrBij) (o : Outstanding) : Outstanding :=
  { o with transfer := φ.mapTransfer o.transfer }

def mapOccurrence (φ : AddrBij) : Occurrence → Occurrence
  | .segment a rs ws => .segment a (φ.equiv '' rs) (φ.equiv '' ws)
  | .issued a x => .issued a (φ.mapEmission x)
  | .delivered a t s => .delivered a (φ.mapTransfer t) s

def mapState (φ : AddrBij) (σ : DistState) : DistState :=
  transportStateUnderMap φ.equiv.symm σ

def mapMachine (φ : AddrBij) (m : Machine) : Machine where
  mem := φ.mapState m.mem
  pending := m.pending.map φ.mapOutstanding
  history := m.history.map φ.mapOccurrence

def mapCursor {PC : Type} (φ : AddrBij) : Cursor PC → Cursor PC
  | .ready pc => .ready pc
  | .waiting h t k => .waiting (φ.mapEmission h) (t.map φ.mapEmission) k

def mapConfig {PC : Type} (φ : AddrBij) (cfg : Config PC) : Config PC where
  mem := φ.mapState cfg.mem
  pending := cfg.pending.map φ.mapOutstanding
  history := cfg.history.map φ.mapOccurrence
  pc a := (cfg.pc a).map φ.mapCursor

def mapSegment (φ : AddrBij) (seg : Segment) : Segment where
  agent := seg.agent
  run σ := (seg.run (φ.symm.mapState σ)).map φ.mapState
  reads σ := φ.equiv '' (seg.reads (φ.symm.mapState σ))
  writes σ := φ.equiv '' (seg.writes (φ.symm.mapState σ))

def mapNext {PC : Type} (φ : AddrBij) : Next PC → Next PC
  | .finish => .finish
  | .emitGroup h t k => .emitGroup (φ.mapEmission h) (t.map φ.mapEmission) k

@[simp] theorem symm_mapState (φ : AddrBij) (σ : DistState) :
    φ.symm.mapState (φ.mapState σ) = σ := by
  cases σ; simp [mapState, symm, transportStateUnderMap]

@[simp] theorem mapState_symm (φ : AddrBij) (σ : DistState) :
    φ.mapState (φ.symm.mapState σ) = σ := by
  cases σ; simp [mapState, symm, transportStateUnderMap]

@[simp] theorem mapState_cell (φ : AddrBij) (σ : DistState) (p : Addr) :
    (φ.mapState σ).cell (φ.equiv p) = σ.cell p := by
  simp [mapState, transportStateUnderMap]

@[simp] theorem symm_mapState_cell (φ : AddrBij) (σ : DistState) (q : Addr) :
    (φ.symm.mapState σ).cell (φ.equiv.symm q) = σ.cell q := by
  simp [mapState, symm, transportStateUnderMap]

theorem mapState_putCell (φ : AddrBij) (σ : DistState) (p : Addr) (v : MemCell) :
    φ.mapState (σ.putCell p v) = (φ.mapState σ).putCell (φ.equiv p) v := by
  cases σ
  simp only [mapState, transportStateUnderMap, DistState.putCell]
  congr 1
  funext q
  by_cases hq : q = φ.equiv p
  · subst hq; rw [Equiv.symm_apply_apply]; simp
  · have hne : φ.equiv.symm q ≠ p := fun h => hq (by rw [← h, φ.apply_symm_apply])
    simp [hq, hne]

@[simp] theorem mapCounter_symm (φ : AddrBij) (c : Counter) :
    φ.symm.mapCounter (φ.mapCounter c) = c := by
  cases c <;> simp [mapCounter, symm]

@[simp] theorem mapCounter_apply_symm (φ : AddrBij) (c : Counter) :
    φ.mapCounter (φ.symm.mapCounter c) = c := by
  cases c <;> simp [mapCounter, symm]

@[simp] theorem mapCounter_inj (φ : AddrBij) {c₁ c₂ : Counter} :
    φ.mapCounter c₁ = φ.mapCounter c₂ ↔ c₁ = c₂ := by
  constructor
  · intro h; have := congrArg φ.symm.mapCounter h; simpa using this
  · intro h; rw [h]

@[simp] theorem mapCounter_isBarrier (φ : AddrBij) (c : Counter) :
    (φ.mapCounter c).IsBarrier = c.IsBarrier := by
  cases c <;> rfl

@[simp] theorem mapBump_symm (φ : AddrBij) (b : Bump) :
    φ.symm.mapBump (φ.mapBump b) = b := by
  cases b; simp [mapBump]

@[simp] theorem mapTransfer_symm (φ : AddrBij) (t : Transfer) :
    φ.symm.mapTransfer (φ.mapTransfer t) = t := by
  cases t with
  | mk src dst nbi comp =>
    simp only [mapTransfer, List.map_map, Function.comp_def, Option.map_map]
    congr 1
    · induction src <;> simp [symm, *]
    · induction dst <;> simp [symm, *]
    · cases comp <;> simp

@[simp] theorem mapEvent_symm (φ : AddrBij) (e : Event) :
    φ.symm.mapEvent (φ.mapEvent e) = e := by
  cases e with
  | access k p m => simp [mapEvent, symm]
  | fence m => rfl
  | bump b => simp [mapEvent, mapBump_symm]
  | wait c cmp n m => simp [mapEvent, mapCounter_symm]
  | initiate t => simp [mapEvent, mapTransfer_symm]
  | complete t => simp [mapEvent, mapTransfer_symm]

@[simp] theorem mapEmission_symm (φ : AddrBij) (x : Emission) :
    φ.symm.mapEmission (φ.mapEmission x) = x := by
  cases x; simp [mapEmission]

@[simp] theorem mapOccurrence_symm (φ : AddrBij) (o : Occurrence) :
    φ.symm.mapOccurrence (φ.mapOccurrence o) = o := by
  cases o with
  | segment a rs ws =>
    simp only [mapOccurrence, Set.image_image]
    congr 1 <;> ext p <;> simp [symm]
  | issued a x => simp [mapOccurrence]
  | delivered a t s => simp [mapOccurrence]

theorem mapConfig_symm_eq {PC : Type} (φ : AddrBij) (cfg : Config PC) :
    φ.symm.mapConfig (φ.mapConfig cfg) = cfg := by
  cases cfg with
  | mk m pc =>
    cases m with
    | mk mem hist pend =>
      simp only [mapConfig, symm_mapState, List.map_map, Function.comp_def]
      congr 1
      · simp only [Machine.mk.injEq]
        refine ⟨trivial, ?_, ?_⟩
        · induction hist <;> simp [mapOccurrence_symm, *]
        · induction pend with
          | nil => rfl
          | cons o os ih =>
            simp only [List.map_cons, ih, List.cons.injEq, and_true]
            cases o; simp [mapOutstanding, mapTransfer_symm]
      · funext a
        cases h : pc a with
        | none => rfl
        | some cur =>
          cases cur with
          | ready p => rfl
          | waiting hd tl k =>
            simp only [Option.map_some, mapCursor, mapEmission_symm, List.map_map, Function.comp_def]
            congr 2
            induction tl <;> simp [mapEmission_symm, *]

theorem accessibleAt_iff (φ : AddrBij) (symmFn : RegionName → Bool) (a : Agent) (p : Addr) :
    AccessibleAt symmFn a (φ.equiv p) ↔ AccessibleAt symmFn a p := by
  simp only [AccessibleAt, φ.space_eq, φ.region_eq]

theorem event_accesses_map (φ : AddrBij) (e : Event) :
    (φ.mapEvent e).accesses = e.accesses.map (fun (k, p, m) => (k, φ.equiv p, m)) := by
  cases e with
  | access k p m => rfl
  | fence m => rfl
  | bump b =>
    cases b with
    | mk c op amt m =>
      cases c <;> simp [mapEvent, mapBump, mapCounter, Event.accesses, Bump.accesses]
  | wait c cmp n m =>
    cases c <;> simp [mapEvent, mapCounter, Event.accesses]
  | initiate t =>
    cases t with
    | mk src dst nbi comp =>
      cases nbi <;> simp [mapEvent, mapTransfer, Event.accesses, List.map_map, Function.comp_def]
  | complete t =>
    cases t with
    | mk src dst nbi comp =>
      cases comp with
      | none =>
        cases nbi <;> simp [mapEvent, mapTransfer, Event.accesses, List.map_map, Function.comp_def]
      | some b =>
        cases b with
        | mk c op amt m =>
          cases nbi <;> cases c <;>
          simp [mapEvent, mapTransfer, mapBump, mapCounter, Event.accesses, Bump.accesses,
            List.map_append, List.map_map, Function.comp_def]

theorem accessibleBy_iff (φ : AddrBij) (symmFn : RegionName → Bool) (a : Agent) (e : Event) :
    (φ.mapEvent e).AccessibleBy symmFn a ↔ e.AccessibleBy symmFn a := by
  simp only [Event.AccessibleBy, event_accesses_map, List.mem_map]
  constructor
  · intro h k p m hmem
    exact (φ.accessibleAt_iff symmFn a p).mp (h k (φ.equiv p) m ⟨(k, p, m), hmem, rfl⟩)
  · intro h k q m ⟨⟨k', p', m'⟩, hmem, hEq⟩
    cases hEq
    exact (φ.accessibleAt_iff symmFn a p').mpr (h k' p' m' hmem)

theorem event_bump?_map (φ : AddrBij) (e : Event) :
    (φ.mapEvent e).bump? = e.bump?.map φ.mapBump := by
  cases e with
  | access | fence | wait | initiate => rfl
  | bump b => rfl
  | complete t => cases t; simp [mapEvent, mapTransfer, Event.bump?, Option.map_map]

theorem event_releaseOf?_map (φ : AddrBij) (e : Event) :
    (φ.mapEvent e).releaseOf? = e.releaseOf?.map (fun (c, m) => (φ.mapCounter c, m)) := by
  cases e with
  | access k p m =>
    cases k <;> simp [mapEvent, Event.releaseOf?, mapCounter] <;>
      (try (split_ifs <;> rfl))
  | fence m => rfl
  | bump b =>
    cases b; simp [mapEvent, mapBump, Event.releaseOf?]
  | wait => rfl
  | initiate => rfl
  | complete t =>
    cases t with
    | mk src dst nbi comp =>
      cases comp with
      | none => rfl
      | some b => cases b; simp [mapEvent, mapTransfer, mapBump, Event.releaseOf?]

theorem event_acquireOf?_map (φ : AddrBij) (e : Event) :
    (φ.mapEvent e).acquireOf? = e.acquireOf?.map (fun (c, m) => (φ.mapCounter c, m)) := by
  cases e with
  | access k p m =>
    cases k <;> simp [mapEvent, Event.acquireOf?, mapCounter] <;>
      (try (split_ifs <;> rfl))
  | fence m => rfl
  | bump b => cases b; simp [mapEvent, mapBump, Event.acquireOf?]
  | wait c cmp n m =>
    simp [mapEvent, Event.acquireOf?]
  | initiate => rfl
  | complete => rfl

theorem occurrence_event?_map (φ : AddrBij) (o : Occurrence) :
    (φ.mapOccurrence o).event? = o.event?.map (fun (a, e) => (a, φ.mapEvent e)) := by
  cases o <;> rfl

theorem occurrence_program?_map (φ : AddrBij) (o : Occurrence) :
    (φ.mapOccurrence o).program? = o.program? := by
  cases o <;> rfl

theorem occurrence_owner_map (φ : AddrBij) (o : Occurrence) :
    (φ.mapOccurrence o).owner = o.owner := by
  cases o <;> rfl

theorem occurrence_access_iff (φ : AddrBij) (o : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) :
    (φ.mapOccurrence o).access (φ.equiv p) k m ↔ o.access p k m := by
  cases o with
  | segment a rs ws =>
    cases k <;> cases m <;> simp [mapOccurrence, Occurrence.access, Set.mem_image]
  | issued a x =>
    simp only [mapOccurrence, Occurrence.access, mapEmission, event_accesses_map, List.mem_map]
    constructor
    · rintro ⟨⟨k', p', m'⟩, hmem, hEq⟩
      simp only [Prod.mk.injEq] at hEq
      obtain ⟨rfl, hp, rfl⟩ := hEq
      have := φ.equiv.injective hp; subst this; exact hmem
    · intro hmem; exact ⟨(k, p, m), hmem, rfl⟩
  | delivered a t s =>
    change (k, φ.equiv p, m) ∈ (φ.mapEvent (.complete t)).accesses ↔ (k, p, m) ∈ (Event.complete t).accesses
    rw [event_accesses_map, List.mem_map]
    constructor
    · rintro ⟨⟨k', p', m'⟩, hmem, hEq⟩
      simp only [Prod.mk.injEq] at hEq
      obtain ⟨rfl, hp, rfl⟩ := hEq
      have := φ.equiv.injective hp; subst this; exact hmem
    · intro hmem; exact ⟨(k, p, m), hmem, rfl⟩

theorem machine_trace_map (φ : AddrBij) (m : Machine) :
    (φ.mapMachine m).trace = m.trace.map (fun (a, e) => (a, φ.mapEvent e)) := by
  simp only [Machine.trace, mapMachine]
  induction m.history with
  | nil => rfl
  | cons o os ih =>
    simp only [List.map_cons, List.filterMap_cons, occurrence_event?_map]
    cases o.event? with
    | none => simpa using ih
    | some ae => simpa using ih

theorem mapTransfer_inj (φ : AddrBij) (t₁ t₂ : Transfer) :
    φ.mapTransfer t₁ = φ.mapTransfer t₂ ↔ t₁ = t₂ := by
  constructor
  · intro h
    cases t₁ with | mk s1 d1 n1 c1 =>
    cases t₂ with | mk s2 d2 n2 c2 =>
    simp only [mapTransfer, Transfer.mk.injEq] at h
    obtain ⟨hs, hd, hn, hc⟩ := h
    have hs' : s1 = s2 := List.map_injective_iff.mpr φ.equiv.injective hs
    have hd' : d1 = d2 := List.map_injective_iff.mpr φ.equiv.injective hd
    have hc' : c1 = c2 := by
      cases c1 <;> cases c2 <;> simp at hc ⊢
      rename_i b1 b2
      cases b1; cases b2; simp [mapBump, mapCounter_inj] at hc ⊢; exact hc
    subst hs' hd' hn hc'; rfl
  · rintro rfl; rfl

theorem transfer_pending_map (φ : AddrBij) (t : Transfer) (tr : Trace) :
    (φ.mapTransfer t).pending (tr.map (fun (a, e) => (a, φ.mapEvent e))) = t.pending tr := by
  unfold Transfer.pending
  have h1 : (tr.map (fun (a, e) => (a, φ.mapEvent e))).countP (fun x => decide (x.2 = .initiate (φ.mapTransfer t))) =
      tr.countP (fun x => decide (x.2 = .initiate t)) := by
    rw [List.countP_map]; congr 1; funext ⟨a, e⟩
    cases e <;> simp [mapEvent, mapTransfer_inj]
  have h2 : (tr.map (fun (a, e) => (a, φ.mapEvent e))).countP (fun x => decide (x.2 = .complete (φ.mapTransfer t))) =
      tr.countP (fun x => decide (x.2 = .complete t)) := by
    rw [List.countP_map]; congr 1; funext ⟨a, e⟩
    cases e <;> simp [mapEvent, mapTransfer_inj]
  simp only [h1, h2]

theorem inFlight_iff (φ : AddrBij) (tr : Trace) (p : Addr) :
    InFlight (tr.map (fun (a, e) => (a, φ.mapEvent e))) (φ.equiv p) ↔ InFlight tr p := by
  unfold InFlight
  constructor
  · rintro ⟨t', hPend, hDst⟩
    let t := φ.symm.mapTransfer t'
    have ht : φ.mapTransfer t = t' := by
      cases t' with | mk src dst nbi comp =>
      simp only [t, mapTransfer, symm, List.map_map, Function.comp_def, Equiv.apply_symm_apply, List.map_id']
      cases comp with
      | none => rfl
      | some b =>
        simp only [Option.map_some, Option.some.injEq]
        cases b with | mk c op amt md =>
        cases c <;> simp [mapBump, mapCounter, symm]
    rw [← ht, transfer_pending_map] at hPend
    rw [← ht] at hDst
    simp only [mapTransfer, List.mem_map] at hDst
    obtain ⟨p0, hp0, hEq⟩ := hDst
    have hp : p0 = p := φ.equiv.injective hEq
    subst hp
    exact ⟨t, hPend, hp0⟩
  · rintro ⟨t, hPend, hDst⟩
    exact ⟨φ.mapTransfer t, by rwa [transfer_pending_map], List.mem_map.mpr ⟨p, hDst, rfl⟩⟩

theorem mode_pairs_iff (φ : AddrBij) (reach : ShmemReach) (p : Addr) (a b : Agent) (m m' : Mode) :
    Mode.Pairs reach (φ.equiv p) a b m m' ↔ Mode.Pairs reach p a b m m' := by
  cases m <;> cases m' <;> simp [Mode.Pairs, φ.space_eq]

theorem syncEdge_iff (φ : AddrBij) (reach : ShmemReach) (p : Addr) (rel acq : Agent × Event) :
    SyncEdge reach (φ.equiv p) (rel.1, φ.mapEvent rel.2) (acq.1, φ.mapEvent acq.2) ↔
    SyncEdge reach p rel acq := by
  simp only [SyncEdge, event_releaseOf?_map, event_acquireOf?_map]
  constructor
  · rintro ⟨c, m, m', hRel, hAcq, hPairs⟩
    obtain ⟨⟨c0, m0⟩, hR0, hREq⟩ := Option.map_eq_some_iff.mp hRel
    obtain ⟨⟨c1, m1⟩, hA0, hAEq⟩ := Option.map_eq_some_iff.mp hAcq
    simp only [Prod.mk.injEq] at hREq hAEq
    obtain ⟨hc0, rfl⟩ := hREq
    obtain ⟨hc1, rfl⟩ := hAEq
    have hc : c1 = c0 := (φ.mapCounter_inj).mp (hc1.trans hc0.symm)
    rw [hc] at hA0
    exact ⟨c0, m0, m1, hR0, hA0, (φ.mode_pairs_iff reach p rel.1 acq.1 m0 m1).mp hPairs⟩
  · rintro ⟨c, m, m', hRel, hAcq, hPairs⟩
    exact ⟨φ.mapCounter c, m, m',
      by simp [hRel], by simp [hAcq],
      (φ.mode_pairs_iff reach p rel.1 acq.1 m m').mpr hPairs⟩

end AddrBij

/-- UNSIGNED. **Polymorphic S4 Launch Address-Bijection Combinator (`renameLaunchAddrs`):**
transports ANY `L : Launch PC` along an `AddrBij` `φ` (preserving `space` and `region`) with
`reach := .global` and `cells := canonicalCellWrites`. -/
def renameLaunchAddrs {PC : Type} (φ : AddrBij) (L : Launch PC) : Launch PC where
  program a :=
    { segment := fun pc => φ.mapSegment ((L.program a).segment pc)
      next := fun pc σ => φ.mapNext ((L.program a).next pc (φ.symm.mapState σ)) }
  start := L.start
  symm := L.symm
  reach := .global
  gridRank := L.gridRank
  abstractInitial := L.abstractInitial
  roster c := L.roster (φ.symm.mapCounter c)
  cells := canonicalCellWrites

private theorem counter_value_map (φ : AddrBij) (init : Counter → Nat) (tr : Trace) (c : Counter)
    (hInit : ∀ c', init (φ.mapCounter c') = init c') :
    Counter.value init (tr.map (fun (a, e) => (a, φ.mapEvent e))) (φ.mapCounter c) =
    Counter.value init tr c := by
  induction tr using List.reverseRecOn with
  | nil => simp [Counter.value, hInit]
  | append_singleton xs x ih =>
    rcases x with ⟨a, e⟩
    simp only [List.map_append, List.map_singleton, Counter.value, List.foldl_append, List.foldl_cons,
      List.foldl_nil, AddrBij.event_bump?_map] at ih ⊢
    rw [ih]
    cases hb : e.bump? with
    | none => rfl
    | some b =>
      simp only [Option.map_some, AddrBij.mapBump, AddrBij.mapCounter_inj]

private theorem renameLaunchAddrs_initialCount {PC : Type} (φ : AddrBij) (L : Launch PC) (c : Counter) :
    (renameLaunchAddrs φ L).initialCount (φ.mapCounter c) = L.initialCount c := by
  cases c <;> rfl

private theorem renameLaunchAddrs_count? {PC : Type} (φ : AddrBij) (L : Launch PC) (m : Machine) (c : Counter) :
    (φ.mapMachine m).count? (renameLaunchAddrs φ L).initialCount (φ.mapCounter c) =
    m.count? L.initialCount c := by
  cases c with
  | word p =>
    simp [Machine.count?, AddrBij.mapMachine, AddrBij.mapCounter, AddrBij.mapState_cell]
  | phase cta id =>
    simp only [Machine.count?, AddrBij.mapCounter, AddrBij.machine_trace_map]
    congr 1
    exact counter_value_map φ (renameLaunchAddrs φ L).initialCount m.trace (.phase cta id)
      (fun c' => by cases c' <;> rfl)
  | rendezvous id =>
    simp only [Machine.count?, AddrBij.mapCounter, AddrBij.machine_trace_map]
    congr 1
    exact counter_value_map φ (renameLaunchAddrs φ L).initialCount m.trace (.rendezvous id)
      (fun c' => by cases c' <;> rfl)
  | delivered a =>
    simp only [Machine.count?, AddrBij.mapCounter, AddrBij.machine_trace_map]
    congr 1
    exact counter_value_map φ (renameLaunchAddrs φ L).initialCount m.trace (.delivered a)
      (fun c' => by cases c' <;> rfl)

private theorem renameLaunchAddrs_pendingFence (φ : AddrBij) (m : Machine) (x : Emission) :
    PendingFence (φ.mapMachine m) (φ.mapEmission x) ↔ PendingFence m x := by
  unfold PendingFence PendingArrival
  simp only [AddrBij.mapMachine, AddrBij.mapEmission, List.mem_map, List.getElem?_map]
  constructor
  · rintro (⟨_, ⟨old, hOld, rfl⟩, i, mode, b', p', r, hNbi, hCov, hSt, hEvI, hEvX, hBC, hBM, hPSp, _, hDst, hDSp⟩ |
            ⟨⟨n, o, hEvX⟩, _, ⟨old, hOld, rfl⟩, hOwn, hComp⟩)
    · simp only [AddrBij.mapOutstanding, AddrBij.mapTransfer, List.mem_map] at hDst
      obtain ⟨dst, hDst', rfl⟩ := hDst
      left
      cases hx : x.event with
      | bump b =>
        simp only [hx, AddrBij.mapEvent, Event.bump.injEq] at hEvX; subst hEvX
        cases hbc : b.counter with
        | word p =>
          simp only [AddrBij.mapBump, hbc, AddrBij.mapCounter, Counter.word.injEq] at hBC; subst hBC
          cases hgi : m.history[i]? with
          | none => rw [hgi] at hEvI; cases hEvI
          | some occ =>
            rw [hgi] at hEvI
            have hEvI' : (φ.mapOccurrence occ).event? = some (x.actor, .fence (.shmem mode)) := by simpa using hEvI
            rw [AddrBij.occurrence_event?_map, Option.map_eq_some_iff] at hEvI'
            obtain ⟨⟨a0, e0⟩, he0, hEq⟩ := hEvI'
            simp only [Prod.mk.injEq] at hEq; obtain ⟨rfl, hEv0⟩ := hEq
            cases e0 with
            | fence fm =>
              simp only [AddrBij.mapEvent, Event.fence.injEq] at hEv0; subst hEv0
              exact ⟨old, hOld, i, mode, b, p, r, hNbi, hCov, hSt, by simp [hgi, he0], rfl, hbc, hBM,
                by simpa [φ.space_eq] using hPSp, dst, hDst', by simpa [φ.space_eq] using hDSp⟩
            | access _ _ _ => simp [AddrBij.mapEvent] at hEv0
            | bump _ => simp [AddrBij.mapEvent] at hEv0
            | wait _ _ _ _ => simp [AddrBij.mapEvent] at hEv0
            | initiate _ => simp [AddrBij.mapEvent] at hEv0
            | complete _ => simp [AddrBij.mapEvent] at hEv0
        | phase _ _ => simp [AddrBij.mapBump, hbc, AddrBij.mapCounter] at hBC
        | rendezvous _ => simp [AddrBij.mapBump, hbc, AddrBij.mapCounter] at hBC
        | delivered _ => simp [AddrBij.mapBump, hbc, AddrBij.mapCounter] at hBC
      | access _ _ _ => simp [hx, AddrBij.mapEvent] at hEvX
      | fence _ => simp [hx, AddrBij.mapEvent] at hEvX
      | wait _ _ _ _ => simp [hx, AddrBij.mapEvent] at hEvX
      | initiate _ => simp [hx, AddrBij.mapEvent] at hEvX
      | complete _ => simp [hx, AddrBij.mapEvent] at hEvX
    · right
      cases hx : x.event with
      | bump b =>
        cases b with | mk c op amt md =>
        cases c with
        | rendezvous n0 =>
          simp only [hx, AddrBij.mapEvent, AddrBij.mapBump, AddrBij.mapCounter, Event.bump.injEq, Bump.mk.injEq, Counter.rendezvous.injEq] at hEvX
          obtain ⟨rfl, rfl, rfl, rfl⟩ := hEvX
          exact ⟨⟨n0, o, rfl⟩, old, hOld, hOwn, by simpa [AddrBij.mapOutstanding, AddrBij.mapTransfer] using hComp⟩
        | word _ => simp [hx, AddrBij.mapEvent, AddrBij.mapBump, AddrBij.mapCounter] at hEvX
        | phase _ _ => simp [hx, AddrBij.mapEvent, AddrBij.mapBump, AddrBij.mapCounter] at hEvX
        | delivered _ => simp [hx, AddrBij.mapEvent, AddrBij.mapBump, AddrBij.mapCounter] at hEvX
      | access _ _ _ => simp [hx, AddrBij.mapEvent] at hEvX
      | fence _ => simp [hx, AddrBij.mapEvent] at hEvX
      | wait _ _ _ _ => simp [hx, AddrBij.mapEvent] at hEvX
      | initiate _ => simp [hx, AddrBij.mapEvent] at hEvX
      | complete _ => simp [hx, AddrBij.mapEvent] at hEvX
  · rintro (⟨old, hOld, i, mode, b, p, r, hNbi, hCov, hSt, hEvI, hEvX, hBC, hBM, hPSp, dst, hDst, hDSp⟩ |
            ⟨⟨n, o, hEvX⟩, old, hOld, hOwn, hComp⟩)
    · left
      cases hgi : m.history[i]? with
      | none => rw [hgi] at hEvI; cases hEvI
      | some occ =>
        rw [hgi] at hEvI
        have hEvI' : occ.event? = some (x.actor, .fence (.shmem mode)) := by simpa using hEvI
        exact ⟨φ.mapOutstanding old, ⟨old, hOld, rfl⟩, i, mode, φ.mapBump b, φ.equiv p, r, hNbi, hCov, hSt,
          by simp [hgi, AddrBij.occurrence_event?_map, hEvI', AddrBij.mapEvent],
          by simp [hEvX, AddrBij.mapEvent], by simp [AddrBij.mapBump, hBC, AddrBij.mapCounter],
          hBM, by simpa [φ.space_eq] using hPSp, φ.equiv dst,
          List.mem_map.mpr ⟨dst, hDst, rfl⟩,
          by simpa [φ.space_eq] using hDSp⟩
    · right
      exact ⟨⟨n, o, by simp [hEvX, AddrBij.mapEvent, AddrBij.mapBump, AddrBij.mapCounter]⟩,
        φ.mapOutstanding old, ⟨old, hOld, rfl⟩, hOwn, by simpa [AddrBij.mapOutstanding, AddrBij.mapTransfer] using hComp⟩

private theorem renameLaunchAddrs_fencedBefore (φ : AddrBij) (m : Machine) (p o : Outstanding) :
    FencedBefore (φ.mapMachine m) (φ.mapOutstanding p) (φ.mapOutstanding o) ↔ FencedBefore m p o := by
  unfold FencedBefore
  simp only [AddrBij.mapMachine, AddrBij.mapOutstanding, AddrBij.mapTransfer, List.getElem?_map,
    List.mem_map]
  have hDst : (∃ px, (∃ p0 ∈ p.transfer.dst, φ.equiv p0 = px) ∧
      ∃ py, (∃ p1 ∈ o.transfer.dst, φ.equiv p1 = py) ∧
      ∃ r, px.space = .global r ∧ py.space = .global r) ↔
      (∃ px ∈ p.transfer.dst, ∃ py ∈ o.transfer.dst, ∃ r, px.space = .global r ∧ py.space = .global r) := by
    constructor
    · rintro ⟨_, ⟨p0, hp0, rfl⟩, _, ⟨p1, hp1, rfl⟩, r, h1, h2⟩
      exact ⟨p0, hp0, p1, hp1, r, by simpa [φ.space_eq] using h1, by simpa [φ.space_eq] using h2⟩
    · rintro ⟨p0, hp0, p1, hp1, r, h1, h2⟩
      exact ⟨φ.equiv p0, ⟨p0, hp0, rfl⟩, φ.equiv p1, ⟨p1, hp1, rfl⟩, r,
        by simpa [φ.space_eq] using h1, by simpa [φ.space_eq] using h2⟩
  have hMid : (∃ caller i md, FenceCovers caller p.owner ∧ FenceCovers caller o.owner ∧
      p.start < i ∧ i < o.start ∧
      ((m.history[i]?.map φ.mapOccurrence) >>= Occurrence.event?) = some (caller, .fence (.shmem md))) ↔
      (∃ caller i md, FenceCovers caller p.owner ∧ FenceCovers caller o.owner ∧
      p.start < i ∧ i < o.start ∧
      (m.history[i]? >>= Occurrence.event?) = some (caller, .fence (.shmem md))) := by
    constructor
    · rintro ⟨caller, i, md, hc1, hc2, h1, h2, hEx⟩
      cases hgi : m.history[i]? with
      | none => rw [hgi] at hEx; cases hEx
      | some occ =>
        rw [hgi] at hEx
        have hEx' : (φ.mapOccurrence occ).event? = some (caller, .fence (.shmem md)) := by simpa using hEx
        rw [AddrBij.occurrence_event?_map, Option.map_eq_some_iff] at hEx'
        obtain ⟨⟨a0, e0⟩, he0, hEq⟩ := hEx'
        simp only [Prod.mk.injEq] at hEq
        obtain ⟨rfl, hEv⟩ := hEq
        cases e0 with
        | fence fm =>
          simp only [AddrBij.mapEvent, Event.fence.injEq] at hEv; subst hEv
          exact ⟨a0, i, md, hc1, hc2, h1, h2, by simp [hgi, he0]⟩
        | access _ _ _ => simp [AddrBij.mapEvent] at hEv
        | bump _ => simp [AddrBij.mapEvent] at hEv
        | wait _ _ _ _ => simp [AddrBij.mapEvent] at hEv
        | initiate _ => simp [AddrBij.mapEvent] at hEv
        | complete _ => simp [AddrBij.mapEvent] at hEv
    · rintro ⟨caller, i, md, hc1, hc2, h1, h2, hEx⟩
      cases hgi : m.history[i]? with
      | none => rw [hgi] at hEx; cases hEx
      | some occ =>
        rw [hgi] at hEx
        have hEx' : occ.event? = some (caller, .fence (.shmem md)) := by simpa using hEx
        exact ⟨caller, i, md, hc1, hc2, h1, h2,
          by simp [hgi, AddrBij.occurrence_event?_map, hEx', AddrBij.mapEvent]⟩
  rw [hMid, hDst]

open private bumpMem deliverMemory from VeriTile.Dist.Exec

private theorem renameLaunchAddrs_bumpMem (φ : AddrBij) (σ : DistState) (b : Bump) (old : Nat) :
    φ.mapState (bumpMem canonicalCellWrites σ b old) =
    bumpMem canonicalCellWrites (φ.mapState σ) (φ.mapBump b) old := by
  cases b with
  | mk c op amt m =>
    cases c with
    | word p =>
      simp only [bumpMem, AddrBij.mapBump, AddrBij.mapCounter]
      exact φ.mapState_putCell σ p (.of .nat (op.apply old amt))
    | phase | rendezvous | delivered => rfl

private theorem renameLaunchAddrs_deliverMemory (φ : AddrBij) (m : Machine) (o : Outstanding)
    (b : Bump) (old : Nat) :
    φ.mapState (deliverMemory canonicalCellWrites m o b old) =
    deliverMemory canonicalCellWrites (φ.mapMachine m) (φ.mapOutstanding o) (φ.mapBump b) old := by
  unfold deliverMemory
  have hVals : o.values.getD (o.transfer.src.map m.mem.cell) =
      (φ.mapOutstanding o).values.getD ((φ.mapOutstanding o).transfer.src.map (φ.mapMachine m).mem.cell) := by
    cases hv : o.values with
    | some vs => simp [AddrBij.mapOutstanding, hv]
    | none =>
      simp [AddrBij.mapOutstanding, AddrBij.mapTransfer, AddrBij.mapMachine, hv, List.map_map,
        Function.comp_def, AddrBij.mapState_cell]
  rw [← hVals]
  generalize o.values.getD (o.transfer.src.map m.mem.cell) = vals
  have hZip : ∀ (dst : List Addr) (vs : List MemCell) (st : DistState),
      φ.mapState ((dst.zip vs).foldl (fun s (p, v) => canonicalCellWrites.put s p v) st) =
      (((dst.map φ.equiv).zip vs).foldl (fun s (p, v) => canonicalCellWrites.put s p v) (φ.mapState st)) := by
    intro dst
    induction dst with
    | nil => intro vs st; simp
    | cons d ds ih =>
      intro vs st
      cases vs with
      | nil => simp
      | cons v vs' =>
        simp only [List.map_cons, List.zip_cons_cons, List.foldl_cons]
        have hPut : φ.mapState (canonicalCellWrites.put st d v) =
            canonicalCellWrites.put (φ.mapState st) (φ.equiv d) v := φ.mapState_putCell st d v
        rw [← hPut]
        exact ih vs' (canonicalCellWrites.put st d v)
  rw [renameLaunchAddrs_bumpMem, hZip]
  rfl

private theorem renameLaunchAddrs_fire_fwd {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hCells : L.cells = canonicalCellWrites)
    {m : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hF : Fire L m x mem pend v) :
    Fire (renameLaunchAddrs φ L) (φ.mapMachine m) (φ.mapEmission x)
      (φ.mapState mem) (pend.map φ.mapOutstanding) v := by
  cases hF with
  | load a p md =>
    have hCell : (φ.mapMachine m).mem.cell (φ.equiv p) = m.mem.cell p := φ.mapState_cell m.mem p
    rw [← hCell]
    exact Fire.load a (φ.equiv p) md
  | store a p md val =>
    have hPut : φ.mapState (L.cells.put m.mem p val) =
        (renameLaunchAddrs φ L).cells.put (φ.mapMachine m).mem (φ.equiv p) val := by
      rw [hCells]; exact φ.mapState_putCell m.mem p val
    rw [hPut]
    exact Fire.store a (φ.equiv p) md val
  | update a p md f =>
    have hCell : (φ.mapMachine m).mem.cell (φ.equiv p) = m.mem.cell p := φ.mapState_cell m.mem p
    have hPut : φ.mapState (L.cells.put m.mem p (f (m.mem.cell p))) =
        (renameLaunchAddrs φ L).cells.put (φ.mapMachine m).mem (φ.equiv p) (f ((φ.mapMachine m).mem.cell (φ.equiv p))) := by
      rw [hCells, hCell]; exact φ.mapState_putCell m.mem p _
    rw [hPut, ← hCell]
    exact Fire.update a (φ.equiv p) md f
  | fence a md => exact Fire.fence a md
  | wait a c cmp n md old hRead hEn =>
    have hR' : (φ.mapMachine m).count? (renameLaunchAddrs φ L).initialCount (φ.mapCounter c) = some old := by
      rw [renameLaunchAddrs_count?]; exact hRead
    cases c with
    | word p => exact Fire.wait a (.word (φ.equiv p)) cmp n md old hR' hEn
    | phase cta id => exact Fire.wait a (.phase cta id) cmp n md old hR' hEn
    | rendezvous id => exact Fire.wait a (.rendezvous id) cmp n md old hR' hEn
    | delivered ag => exact Fire.wait a (.delivered ag) cmp n md old hR' hEn
  | bump a b old hRead =>
    have hBM : φ.mapState (bumpMem L.cells m.mem b old) =
        bumpMem (renameLaunchAddrs φ L).cells (φ.mapMachine m).mem (φ.mapBump b) old := by
      rw [hCells]; exact renameLaunchAddrs_bumpMem φ m.mem b old
    rw [hBM]
    have hR' : (φ.mapBump b).op = .add →
        (φ.mapMachine m).count? (renameLaunchAddrs φ L).initialCount (φ.mapBump b).counter = some old := by
      intro hop; rw [AddrBij.mapBump, renameLaunchAddrs_count?]; exact hRead hop
    cases b with
    | mk c op amt md =>
      cases c with
      | word p => exact Fire.bump a ⟨.word (φ.equiv p), op, amt, md⟩ old hR'
      | phase cta id => exact Fire.bump a ⟨.phase cta id, op, amt, md⟩ old hR'
      | rendezvous id => exact Fire.bump a ⟨.rendezvous id, op, amt, md⟩ old hR'
      | delivered ag => exact Fire.bump a ⟨.delivered ag, op, amt, md⟩ old hR'
  | discardAdd a p n md old hRead =>
    have hPut : φ.mapState (L.cells.put m.mem p (.of .nat (old + n))) =
        (renameLaunchAddrs φ L).cells.put (φ.mapMachine m).mem (φ.equiv p) (.of .nat (old + n)) := by
      rw [hCells]; exact φ.mapState_putCell m.mem p _
    rw [hPut]
    have hR' : (φ.mapMachine m).count? (renameLaunchAddrs φ L).initialCount (.word (φ.equiv p)) = some old := by
      simpa [AddrBij.mapCounter] using (renameLaunchAddrs_count? φ L m (.word p)).trans hRead
    exact Fire.discardAdd a (φ.equiv p) n md old hR'
  | initiate a t hSizes =>
    have hSizes' : (φ.mapTransfer t).src.length = (φ.mapTransfer t).dst.length := by
      simp [AddrBij.mapTransfer, hSizes]
    have hSnap : (if (φ.mapTransfer t).nbi then none else some ((φ.mapTransfer t).src.map (φ.mapMachine m).mem.cell)) =
        (if t.nbi then none else some (t.src.map m.mem.cell)) := by
      simp [AddrBij.mapTransfer, AddrBij.mapMachine, List.map_map, Function.comp_def, AddrBij.mapState_cell]
    have hLen : (φ.mapMachine m).history.length = m.history.length := by
      simp [AddrBij.mapMachine]
    have hOut : (⟨a, φ.mapTransfer t, (φ.mapMachine m).history.length,
        if (φ.mapTransfer t).nbi then none else some ((φ.mapTransfer t).src.map (φ.mapMachine m).mem.cell)⟩ : Outstanding) =
        φ.mapOutstanding ⟨a, t, m.history.length, if t.nbi then none else some (t.src.map m.mem.cell)⟩ := by
      simp [AddrBij.mapOutstanding, hSnap, hLen]
    rw [List.map_cons, ← hOut]
    exact Fire.initiate a (φ.mapTransfer t) hSizes'

private theorem renameLaunchAddrs_fireGroup_fwd {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hCells : L.cells = canonicalCellWrites)
    {a : Agent} {m final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (hFG : FireGroup L a m es final vs) :
    FireGroup (renameLaunchAddrs φ L) a (φ.mapMachine m) (es.map φ.mapEmission) (φ.mapMachine final) vs := by
  induction hFG with
  | nil s => exact FireGroup.nil (φ.mapMachine s)
  | @cons m' x mem' pend' v xs final' vs' hAcc hFree hNoFence hFire hRest ih =>
    have hAcc' : (φ.mapEmission x).event.AccessibleBy (renameLaunchAddrs φ L).symm (φ.mapEmission x).actor :=
      (φ.accessibleBy_iff L.symm x.actor x.event).mpr hAcc
    have hFree' : ∀ k q md, (k, q, md) ∈ (φ.mapEmission x).event.accesses → ¬ InFlight (φ.mapMachine m').trace q := by
      intro k q md hmem
      rw [AddrBij.mapEmission, AddrBij.event_accesses_map, List.mem_map] at hmem
      obtain ⟨⟨k0, p0, m0⟩, hmem0, hEq⟩ := hmem
      simp only [Prod.mk.injEq] at hEq
      obtain ⟨rfl, rfl, rfl⟩ := hEq
      rw [AddrBij.machine_trace_map, φ.inFlight_iff]
      exact hFree k0 p0 m0 hmem0
    have hNoFence' : ¬ PendingFence (φ.mapMachine m') (φ.mapEmission x) := by
      rw [renameLaunchAddrs_pendingFence]; exact hNoFence
    have hFire' := renameLaunchAddrs_fire_fwd φ L hCells hFire
    have hStep : FireGroup (renameLaunchAddrs φ L) a
        { mem := φ.mapState mem'
          pending := pend'.map φ.mapOutstanding
          history := (φ.mapMachine m').history ++ [.issued a (φ.mapEmission x)] }
        (xs.map φ.mapEmission) (φ.mapMachine final') vs' := by
      simpa [AddrBij.mapMachine, List.map_append] using ih
    exact FireGroup.cons hAcc' hFree' hNoFence' hFire' hStep

private theorem renameLaunchAddrs_step_fwd {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hCells : L.cells = canonicalCellWrites)
    {s t : Config PC} {c : Choice}
    (hStep : step L s c t) :
    step (renameLaunchAddrs φ L) (φ.mapConfig s) c (φ.mapConfig t) := by
  cases hStep with
  | @segment a pc seg mem atPC hCode hOwner hAccess hSuccess =>
    subst hCode
    have atPC' : (φ.mapConfig s).pc a = some (.ready pc) := by simp [AddrBij.mapConfig, atPC, AddrBij.mapCursor]
    have hOwner' : (((renameLaunchAddrs φ L).program a).segment pc).agent = a := hOwner
    have hAccess' : ∀ q, q ∈ (((renameLaunchAddrs φ L).program a).segment pc).reads (φ.mapConfig s).mem ∪
        (((renameLaunchAddrs φ L).program a).segment pc).writes (φ.mapConfig s).mem →
        AccessibleAt (renameLaunchAddrs φ L).symm a q ∧ ¬ InFlight (φ.mapConfig s).trace q := by
      intro q hq
      simp only [renameLaunchAddrs, AddrBij.mapSegment, AddrBij.mapConfig, AddrBij.symm_mapState,
        Set.mem_union, Set.mem_image] at hq
      rcases hq with ⟨p, hp, rfl⟩ | ⟨p, hp, rfl⟩
      · have h := hAccess p (Or.inl hp)
        refine ⟨(φ.accessibleAt_iff L.symm a p).mpr h.1, ?_⟩
        change ¬ InFlight (φ.mapMachine s.toMachine).trace (φ.equiv p)
        rw [AddrBij.machine_trace_map, φ.inFlight_iff]; exact h.2
      · have h := hAccess p (Or.inr hp)
        refine ⟨(φ.accessibleAt_iff L.symm a p).mpr h.1, ?_⟩
        change ¬ InFlight (φ.mapMachine s.toMachine).trace (φ.equiv p)
        rw [AddrBij.machine_trace_map, φ.inFlight_iff]; exact h.2
    have hSuccess' : (((renameLaunchAddrs φ L).program a).segment pc).run (φ.mapConfig s).mem = some (φ.mapState mem) := by
      simp [renameLaunchAddrs, AddrBij.mapSegment, AddrBij.mapConfig, hSuccess]
    have hRaw := step.segment atPC' rfl hOwner' hAccess' hSuccess'
    have hEqCfg : ({ φ.mapConfig s with
        mem := φ.mapState mem
        history := (φ.mapConfig s).history ++ [.segment a
          ((((renameLaunchAddrs φ L).program a).segment pc).reads (φ.mapConfig s).mem)
          ((((renameLaunchAddrs φ L).program a).segment pc).writes (φ.mapConfig s).mem)]
        pc := Function.update (φ.mapConfig s).pc a ((((renameLaunchAddrs φ L).program a).next pc (φ.mapConfig s).mem).cursor) } : Config PC) =
        φ.mapConfig { s with
          mem := mem
          history := s.history ++ [.segment a (((L.program a).segment pc).reads s.mem) (((L.program a).segment pc).writes s.mem)]
          pc := Function.update s.pc a (((L.program a).next pc s.mem).cursor) } := by
      simp only [AddrBij.mapConfig, renameLaunchAddrs, AddrBij.mapSegment, AddrBij.symm_mapState,
        List.map_append, List.map_singleton, AddrBij.mapOccurrence]
      congr 1
      funext b
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self]
        cases (L.program b).next pc s.mem <;> rfl
      · simp [Function.update_of_ne hb]
    rwa [hEqCfg] at hRaw
  | @fire a h tl k final values atPC hOwned hEvents =>
    have atPC' : (φ.mapConfig s).pc a = some (.waiting (φ.mapEmission h) (tl.map φ.mapEmission) k) := by
      simp [AddrBij.mapConfig, atPC, AddrBij.mapCursor]
    have hOwned' : ∀ x ∈ φ.mapEmission h :: tl.map φ.mapEmission, x.actor.within a := by
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact hOwned h List.mem_cons_self
      · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx'
        exact hOwned y (List.mem_cons_of_mem _ hy)
    have hEvents' : FireGroup (renameLaunchAddrs φ L) a (φ.mapConfig s).toMachine
        (φ.mapEmission h :: tl.map φ.mapEmission) (φ.mapMachine final) values := by
      simpa [AddrBij.mapConfig, AddrBij.mapMachine] using renameLaunchAddrs_fireGroup_fwd φ L hCells hEvents
    have hRaw := step.fire atPC' hOwned' hEvents'
    have hEqCfg : ({ φ.mapMachine final with pc := Function.update (φ.mapConfig s).pc a (some (.ready (k values))) } : Config PC) =
        φ.mapConfig { final with pc := Function.update s.pc a (some (.ready (k values))) } := by
      simp only [AddrBij.mapConfig, AddrBij.mapMachine]
      congr 1
      funext b
      by_cases hb : b = a
      · subst hb; simp [AddrBij.mapCursor]
      · simp [Function.update_of_ne hb]
    rwa [hEqCfg] at hRaw
  | @deliver pre post o b old hOut hBound hCounter hOrd hDisj hAcc hFree =>
    have hOut' : (φ.mapConfig s).pending = pre.map φ.mapOutstanding ++ φ.mapOutstanding o :: post.map φ.mapOutstanding := by
      simp [AddrBij.mapConfig, hOut]
    have hBound' : (φ.mapOutstanding o).transfer.completion = some (φ.mapBump b) := by
      simp [AddrBij.mapOutstanding, AddrBij.mapTransfer, hBound]
    have hCounter' : (φ.mapBump b).op = .add →
        (φ.mapConfig s).toMachine.count? (renameLaunchAddrs φ L).initialCount (φ.mapBump b).counter = some old := by
      intro hop
      change (φ.mapMachine s.toMachine).count? (renameLaunchAddrs φ L).initialCount (φ.mapCounter b.counter) = some old
      rw [renameLaunchAddrs_count?]; exact hCounter hop
    have hOrd' : ∀ prior ∈ pre.map φ.mapOutstanding ++ post.map φ.mapOutstanding,
        ¬ FencedBefore (φ.mapConfig s).toMachine prior (φ.mapOutstanding o) := by
      intro prior hp
      rw [← List.map_append, List.mem_map] at hp
      obtain ⟨pr, hpr, rfl⟩ := hp
      change ¬ FencedBefore (φ.mapMachine s.toMachine) (φ.mapOutstanding pr) (φ.mapOutstanding o)
      rw [renameLaunchAddrs_fencedBefore]; exact hOrd pr hpr
    have hDisj' : ∀ q, (φ.mapBump b).counter = .word q → q ∉ (φ.mapOutstanding o).transfer.dst := by
      intro q hq hmem
      cases hc : b.counter with
      | word p =>
        simp only [AddrBij.mapBump, AddrBij.mapCounter, hc, Counter.word.injEq] at hq
        subst hq
        simp only [AddrBij.mapOutstanding, AddrBij.mapTransfer, List.mem_map] at hmem
        obtain ⟨p', hp', hEq⟩ := hmem
        have hpEq : p = p' := (φ.equiv.injective hEq).symm
        subst hpEq
        exact hDisj p hc hp'
      | phase _ _ => simp [AddrBij.mapBump, AddrBij.mapCounter, hc] at hq
      | rendezvous _ => simp [AddrBij.mapBump, AddrBij.mapCounter, hc] at hq
      | delivered _ => simp [AddrBij.mapBump, AddrBij.mapCounter, hc] at hq
    have hAcc' : (Event.complete (φ.mapOutstanding o).transfer).AccessibleBy (renameLaunchAddrs φ L).symm (φ.mapOutstanding o).owner :=
      (φ.accessibleBy_iff L.symm o.owner (.complete o.transfer)).mpr hAcc
    have hFree' : ∀ k q md, (k, q, md) ∈ (Event.complete (φ.mapOutstanding o).transfer).accesses →
        ∀ other ∈ pre.map φ.mapOutstanding ++ post.map φ.mapOutstanding, q ∉ other.transfer.dst := by
      intro k q md hmem other hoth
      change (k, q, md) ∈ (φ.mapEvent (.complete o.transfer)).accesses at hmem
      rw [AddrBij.event_accesses_map, List.mem_map] at hmem
      obtain ⟨⟨k', p', m'⟩, hmem', hEq⟩ := hmem
      simp only [Prod.mk.injEq] at hEq
      obtain ⟨rfl, rfl, rfl⟩ := hEq
      rw [← List.map_append, List.mem_map] at hoth
      obtain ⟨oth, hoth', rfl⟩ := hoth
      simp only [AddrBij.mapOutstanding, AddrBij.mapTransfer, List.mem_map]
      rintro ⟨p'', hp'', hEq'⟩
      have hpEq : p' = p'' := (φ.equiv.injective hEq').symm
      subst hpEq
      exact hFree k' p' m' hmem' oth hoth' hp''
    have hRaw := step.deliver hOut' hBound' hCounter' hOrd' hDisj' hAcc' hFree'
    have hEqCfg : ({ φ.mapConfig s with
        mem := deliverMemory (renameLaunchAddrs φ L).cells (φ.mapConfig s).toMachine (φ.mapOutstanding o) (φ.mapBump b) old
        pending := pre.map φ.mapOutstanding ++ post.map φ.mapOutstanding
        history := (φ.mapConfig s).history ++ [.delivered (φ.mapOutstanding o).owner (φ.mapOutstanding o).transfer (φ.mapOutstanding o).start] } : Config PC) =
        φ.mapConfig { s with
          mem := deliverMemory L.cells s.toMachine o b old
          pending := pre ++ post
          history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
      have hDM : deliverMemory (renameLaunchAddrs φ L).cells (φ.mapConfig s).toMachine (φ.mapOutstanding o) (φ.mapBump b) old =
          φ.mapState (deliverMemory L.cells s.toMachine o b old) := by
        simpa [renameLaunchAddrs, hCells, AddrBij.mapConfig, AddrBij.mapMachine] using
          (renameLaunchAddrs_deliverMemory φ s.toMachine o b old).symm
      cases s with
      | mk m pc =>
        cases m with
        | mk mem hist pend =>
          simp only [AddrBij.mapConfig, List.map_append, List.map_singleton, AddrBij.mapOccurrence,
            AddrBij.mapOutstanding] at hDM ⊢
          congr 1
          congr 1
    rwa [hEqCfg] at hRaw

private theorem renameLaunchAddrs_symm_eq {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites) :
    renameLaunchAddrs φ.symm (renameLaunchAddrs φ L) = L := by
  cases L with
  | mk prog st symm reach gr ai rost cells =>
    simp only at hGlobal hCells
    subst hGlobal; subst hCells
    simp only [renameLaunchAddrs]
    congr 1
    · funext a
      cases hpa : prog a with
      | mk seg nxt =>
        simp only
        congr 1
        · funext pc
          simp only [AddrBij.mapSegment]
          cases hseg : seg pc with
          | mk ag rn rd wr =>
            simp only
            congr 1
            · funext σ
              simp only [AddrBij.symm, Equiv.symm_symm, AddrBij.mapState, transportStateUnderMap,
                Equiv.apply_symm_apply, Option.map_map]
              have hEqσ : ({ numRanks := σ.numRanks, cell := fun q => σ.cell (φ.equiv.symm (φ.equiv q)), context := σ.context } : DistState) = σ := by
                cases σ; simp
              rw [hEqσ]
              cases rn σ with
              | none => rfl
              | some u =>
                simp only [Option.map_some, Option.some.injEq, Function.comp_def,
                  AddrBij.mapState, transportStateUnderMap, Equiv.symm_symm]
                cases u with | mk nr cell ctx =>
                congr 1; funext q; simp [Equiv.symm_apply_apply]
            · funext σ
              have hEqσ : ({ numRanks := σ.numRanks, cell := fun q => σ.cell (φ.equiv.symm (φ.equiv q)), context := σ.context } : DistState) = σ := by
                cases σ; simp
              simp only [AddrBij.symm, Equiv.symm_symm, AddrBij.mapState, transportStateUnderMap,
                hEqσ, Set.image_image]
              ext p; simp
            · funext σ
              have hEqσ : ({ numRanks := σ.numRanks, cell := fun q => σ.cell (φ.equiv.symm (φ.equiv q)), context := σ.context } : DistState) = σ := by
                cases σ; simp
              simp only [AddrBij.symm, Equiv.symm_symm, AddrBij.mapState, transportStateUnderMap,
                hEqσ, Set.image_image]
              ext p; simp
        · funext pc σ
          have hEqσ : φ.symm.mapState (φ.mapState σ) = σ := φ.symm_mapState σ
          have hEqσ' : φ.symm.symm.mapState σ = φ.mapState σ := by
            cases σ; simp [AddrBij.mapState, AddrBij.symm, transportStateUnderMap]
          rw [hEqσ', hEqσ]
          cases hn : nxt pc σ with
          | finish => rfl
          | emitGroup hd tl k =>
            simp only [AddrBij.mapNext, AddrBij.mapEmission_symm, List.map_map, Function.comp_def]
            congr 1
            induction tl <;> simp [AddrBij.mapEmission_symm, *]
    · funext c
      have hEq : φ.symm.mapCounter (φ.symm.symm.mapCounter c) = c := by
        cases c <;> simp [AddrBij.mapCounter, AddrBij.symm]
      rw [hEq]

/-- Exact forward Run transport across `renameLaunchAddrs`. -/
theorem renameLaunchAddrs_run_fwd {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hCells : L.cells = canonicalCellWrites)
    {s f : Config PC} {sched : Schedule}
    (hRun : Run L s sched f) :
    Run (renameLaunchAddrs φ L) (φ.mapConfig s) sched (φ.mapConfig f) := by
  induction hRun with
  | nil => exact Run.nil _
  | cons hStep _ ih => exact Run.cons (renameLaunchAddrs_step_fwd φ L hCells hStep) ih

/-- Exact backward Run transport across `renameLaunchAddrs`. -/
theorem renameLaunchAddrs_run_bwd {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites)
    {σ : DistState} {sched : Schedule} {f' : Config PC}
    (hRun : Run (renameLaunchAddrs φ L) ((renameLaunchAddrs φ L).initial σ) sched f') :
    Run L (L.initial (φ.symm.mapState σ)) sched (φ.symm.mapConfig f') := by
  have h1 := renameLaunchAddrs_run_fwd φ.symm (renameLaunchAddrs φ L) rfl hRun
  rw [renameLaunchAddrs_symm_eq φ L hGlobal hCells] at h1
  have hInit : φ.symm.mapConfig ((renameLaunchAddrs φ L).initial σ) = L.initial (φ.symm.mapState σ) := by
    simp only [AddrBij.mapConfig, Launch.initial, renameLaunchAddrs, List.map_nil]
    congr 1
    funext a
    cases L.start a <;> rfl
  rwa [hInit] at h1

private theorem renameLaunchAddrs_extendsRelease_iff (φ : AddrBij) (x : Occurrence) (c : Counter) :
    (φ.mapOccurrence x).extendsRelease (φ.mapCounter c) ↔ x.extendsRelease c := by
  cases c with
  | word q =>
    simp only [AddrBij.mapCounter, Occurrence.extendsRelease, φ.occurrence_access_iff]
  | phase cta id =>
    simp only [AddrBij.mapCounter, Occurrence.extendsRelease, AddrBij.occurrence_event?_map,
      Option.map_eq_some_iff, Option.mem_def]
    constructor
    · intro h e he b hb hbc
      exact h (e.1, φ.mapEvent e.2) ⟨e, he, rfl⟩ (φ.mapBump b)
        (by rw [AddrBij.event_bump?_map]; exact Option.map_eq_some_iff.mpr ⟨b, hb, rfl⟩)
        (by simp [AddrBij.mapBump, hbc, AddrBij.mapCounter])
    · rintro h _ ⟨e, he, rfl⟩ b' hb' hbc
      rw [AddrBij.event_bump?_map] at hb'
      obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hb'
      have hbc0 : b.counter = .phase cta id := (φ.mapCounter_inj).mp hbc
      exact h e he b hb hbc0
  | rendezvous id =>
    simp only [AddrBij.mapCounter, Occurrence.extendsRelease, AddrBij.occurrence_event?_map,
      Option.map_eq_some_iff, Option.mem_def]
    constructor
    · intro h e he b hb hbc
      exact h (e.1, φ.mapEvent e.2) ⟨e, he, rfl⟩ (φ.mapBump b)
        (by rw [AddrBij.event_bump?_map]; exact Option.map_eq_some_iff.mpr ⟨b, hb, rfl⟩)
        (by simp [AddrBij.mapBump, hbc, AddrBij.mapCounter])
    · rintro h _ ⟨e, he, rfl⟩ b' hb' hbc
      rw [AddrBij.event_bump?_map] at hb'
      obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hb'
      have hbc0 : b.counter = .rendezvous id := (φ.mapCounter_inj).mp hbc
      exact h e he b hb hbc0
  | delivered ag =>
    simp only [AddrBij.mapCounter, Occurrence.extendsRelease, AddrBij.occurrence_event?_map,
      Option.map_eq_some_iff, Option.mem_def]
    constructor
    · intro h e he b hb hbc
      exact h (e.1, φ.mapEvent e.2) ⟨e, he, rfl⟩ (φ.mapBump b)
        (by rw [AddrBij.event_bump?_map]; exact Option.map_eq_some_iff.mpr ⟨b, hb, rfl⟩)
        (by simp [AddrBij.mapBump, hbc, AddrBij.mapCounter])
    · rintro h _ ⟨e, he, rfl⟩ b' hb' hbc
      rw [AddrBij.event_bump?_map] at hb'
      obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp hb'
      have hbc0 : b.counter = .delivered ag := (φ.mapCounter_inj).mp hbc
      exact h e he b hb hbc0

private theorem renameLaunchAddrs_readsFrom_iff (φ : AddrBij) (h : History) (i j : Nat) (c : Counter) :
    ReadsFrom (h.map φ.mapOccurrence) i j (φ.mapCounter c) ↔ ReadsFrom h i j c := by
  unfold ReadsFrom
  simp only [List.getElem?_map, AddrBij.mapCounter_isBarrier]
  constructor
  · rintro ⟨hij, hMid, hNB⟩
    refine ⟨hij, fun k x hik hkj hgk => ?_, hNB⟩
    exact (renameLaunchAddrs_extendsRelease_iff φ x c).mp (hMid k (φ.mapOccurrence x) hik hkj (by simp [hgk]))
  · rintro ⟨hij, hMid, hNB⟩
    refine ⟨hij, fun k x' hik hkj hgk => ?_, hNB⟩
    cases hEq : h[k]? with
    | none => rw [hEq] at hgk; cases hgk
    | some x =>
      rw [hEq] at hgk; simp only [Option.map_some, Option.some.injEq] at hgk
      subst hgk
      exact (renameLaunchAddrs_extendsRelease_iff φ x c).mpr (hMid k x hik hkj hEq)

/-- A launch whose `program` emits no `.bump` and no `.initiate` events.
Every reachable history of such a launch has no async transfer deliveries and no counter bumps,
so `DirectHB` reduces strictly to program order and `SyncEdge` (no `CountingEdge`,
`BarrierCompletionEdge`, `QuietCompletionEdge`, `RoundEdge`, or delivery edges). -/
def NoBumpNoTransferLaunch {PC : Type} (L : Launch PC) : Prop :=
  ∀ a pc σ head tail k, (L.program a).next pc σ = .emitGroup head tail k →
    (head.event.bump? = none ∧ ∀ t, head.event ≠ .initiate t) ∧
    ∀ x ∈ tail, x.event.bump? = none ∧ ∀ t, x.event ≠ .initiate t

private def NoBumpNoTransferHistory (h : History) : Prop :=
  ∀ o ∈ h, (∀ a t s, o ≠ .delivered a t s) ∧
    ∀ ae, o.event? = some ae → ae.2.bump? = none ∧ ∀ t, ae.2 ≠ .initiate t

private theorem noBumpNoTransfer_mapHistory (φ : AddrBij) {h : History}
    (hNB : NoBumpNoTransferHistory h) :
    NoBumpNoTransferHistory (h.map φ.mapOccurrence) := by
  intro o' ho'
  rw [List.mem_map] at ho'
  obtain ⟨o, ho, rfl⟩ := ho'
  obtain ⟨hNoDel, hNoEv⟩ := hNB o ho
  refine ⟨?_, ?_⟩
  · intro a t s hEq
    cases o with
    | segment _ _ _ => simp [AddrBij.mapOccurrence] at hEq
    | issued _ _ => simp [AddrBij.mapOccurrence] at hEq
    | delivered a0 t0 s0 => exact hNoDel a0 t0 s0 rfl
  · intro ae hEv
    rw [AddrBij.occurrence_event?_map, Option.map_eq_some_iff] at hEv
    obtain ⟨⟨a0, e0⟩, hEv0, rfl⟩ := hEv
    obtain ⟨hB0, hI0⟩ := hNoEv (a0, e0) hEv0
    refine ⟨by simp [AddrBij.event_bump?_map, hB0], ?_⟩
    intro t hEq
    cases e0 with
    | initiate t0 => exact hI0 t0 rfl
    | access _ _ _ => simp [AddrBij.mapEvent] at hEq
    | fence _ => simp [AddrBij.mapEvent] at hEq
    | bump _ => simp [AddrBij.mapEvent] at hEq
    | wait _ _ _ _ => simp [AddrBij.mapEvent] at hEq
    | complete _ => simp [AddrBij.mapEvent] at hEq

private theorem fireGroup_history_prefix {PC : Type} {L : Launch PC} {prog : Agent}
    {s1 s2 : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (hFG : FireGroup L prog s1 es s2 vs) : s1.history <+: s2.history := by
  induction hFG with
  | nil _ => exact List.prefix_rfl
  | cons _ _ _ _ _ ih => exact (List.prefix_append _ _).trans ih

private theorem fireGroup_noBumpNoTransfer {PC : Type} {L : Launch PC} {prog : Agent} {s s' : Machine}
    {xs : List Emission} {vs : List (Option MemCell)}
    (hFG : FireGroup L prog s xs s' vs)
    (hXs : ∀ x ∈ xs, x.event.bump? = none ∧ ∀ t, x.event ≠ .initiate t)
    (hPend : s.pending = []) :
    s'.pending = [] ∧
    (∀ o ∈ s'.history.drop s.history.length, (∀ a t s0, o ≠ .delivered a t s0) ∧
      ∀ ae, o.event? = some ae → ae.2.bump? = none ∧ ∀ t, ae.2 ≠ .initiate t) := by
  induction hFG with
  | nil _ => exact ⟨hPend, by simp⟩
  | @cons s0 x mem1 pend1 v xs final1 vs _ _ _ hFire hRest ih =>
    have hx := hXs x (List.mem_cons_self ..)
    have hRestXs : ∀ y ∈ xs, y.event.bump? = none ∧ ∀ t, y.event ≠ .initiate t :=
      fun y hy => hXs y (List.mem_cons_of_mem _ hy)
    have h1 : pend1 = [] := by
      cases hFire with
      | load | store | update | fence | wait => exact hPend
      | bump | discardAdd => simp [Event.bump?] at hx
      | initiate => exact absurd rfl (hx.2 _)
    obtain ⟨hPend2, hDrop2⟩ := ih hRestXs h1
    refine ⟨hPend2, ?_⟩
    intro o ho
    let s1 : Machine := { mem := mem1, pending := pend1, history := s0.history ++ [.issued prog x] }
    have hPref : s1.history <+: final1.history := fireGroup_history_prefix hRest
    obtain ⟨sfx, hSfx⟩ := hPref
    have hDropEq : final1.history.drop s0.history.length = .issued prog x :: sfx := by
      rw [← hSfx]; simp [s1]
    rw [hDropEq, List.mem_cons] at ho
    rcases ho with rfl | ho2
    · refine ⟨(fun a t s0 h => by cases h), ?_⟩
      intro ae hEv
      simp only [Occurrence.event?, Option.some.injEq] at hEv
      subst hEv; exact hx
    · exact hDrop2 o (by rw [← hSfx]; simpa [s1] using ho2)

private theorem noBumpNoTransfer_run_history {PC : Type} {L : Launch PC}
    (hNB : NoBumpNoTransferLaunch L) {σ₀ : DistState} {sched : Schedule} {f : Config PC}
    (hRun : Run L (L.initial σ₀) sched f) :
    NoBumpNoTransferHistory f.history := by
  have hInv : ∀ {s f : Config PC} {sched : Schedule},
      Run L s sched f →
      (NoBumpNoTransferHistory s.history ∧ s.pending = [] ∧
        (∀ a h t k, s.pc a = some (.waiting h t k) →
          (h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr) ∧
          ∀ x ∈ t, x.event.bump? = none ∧ ∀ tr, x.event ≠ .initiate tr)) →
      (NoBumpNoTransferHistory f.history ∧ f.pending = [] ∧
        (∀ a h t k, f.pc a = some (.waiting h t k) →
          (h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr) ∧
          ∀ x ∈ t, x.event.bump? = none ∧ ∀ tr, x.event ≠ .initiate tr)) := by
    intro s f sched hR
    induction hR with
    | nil _ => exact id
    | @cons s t u c cs hStep _ ih =>
      intro ⟨hHist, hPend, hWait⟩
      apply ih
      cases hStep with
      | @segment a pc seg mem atPC hCode _ _ _ =>
        subst hCode
        refine ⟨?_, hPend, ?_⟩
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hHist o ho
          · exact ⟨(fun a0 t0 s0 h => by cases h), (fun ae hEv => by simp [Occurrence.event?] at hEv)⟩
        · intro a' h tl k hpc'
          by_cases ha : a' = a
          · subst ha
            simp only [Function.update_self] at hpc'
            cases hN : (L.program a').next pc s.mem with
            | finish => rw [hN] at hpc'; cases hpc'
            | emitGroup h0 t0 k0 =>
              rw [hN] at hpc'; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
              obtain ⟨rfl, rfl, rfl⟩ := hpc'
              exact hNB a' pc s.mem h0 t0 k0 hN
          · simp only [Function.update_of_ne ha] at hpc'
            exact hWait a' h tl k hpc'
      | @fire a head tail k final values atPC _ hFG =>
        have hW := hWait a head tail k atPC
        have hAll : ∀ x ∈ head :: tail, x.event.bump? = none ∧ ∀ t, x.event ≠ .initiate t := by
          intro x hx; rcases List.mem_cons.mp hx with rfl | hx'; exacts [hW.1, hW.2 x hx']
        obtain ⟨hPend', hDrop'⟩ := fireGroup_noBumpNoTransfer hFG hAll hPend
        refine ⟨?_, hPend', ?_⟩
        · intro o ho
          have hPref : s.history <+: final.history := fireGroup_history_prefix hFG
          obtain ⟨sfx, hSfx⟩ := hPref
          rw [← hSfx, List.mem_append] at ho
          rcases ho with ho1 | ho2
          · exact hHist o ho1
          · exact hDrop' o (by rw [← hSfx]; simpa using ho2)
        · intro a' h tl k' hpc'
          by_cases ha : a' = a
          · subst ha; simp only [Function.update_self] at hpc'; cases hpc'
          · simp only [Function.update_of_ne ha] at hpc'
            exact hWait a' h tl k' hpc'
      | @deliver pre post o _ _ hOut =>
        rw [hPend] at hOut; cases pre <;> cases hOut
  exact (hInv hRun ⟨(fun o ho => nomatch ho), rfl, fun a h t k hpc => by
    simp only [Launch.initial] at hpc; cases L.start a <;> simp at hpc⟩).1

private theorem directHB_noBump_cases {PC : Type} {L : Launch PC} {h : History} {p : Addr} {i j : Nat}
    (hNB : NoBumpNoTransferHistory h) (hD : DirectHB L h p i j) :
    ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
      ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
        (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c, m) ∧
          ReadsFrom h i j c ∧ SyncEdge L.reach p a b)) := by
  rcases hD with ⟨x, y, hxi, hyj, hij, hDisj⟩
  refine ⟨x, y, hxi, hyj, hij, ?_⟩
  rcases hDisj with hP | hR | ⟨a, t, hxe, hyDel⟩ | hS | hCnt | hBar | hQuiet
  · exact Or.inl hP
  · rcases hR with ⟨c, a, b, m, m', members, k, _, _, _, _, _, _, _, _, hbi, _⟩
    rw [hxi] at hbi
    have hbi' : x.event? = some (a, .bump ⟨c, .add, 1, m⟩) := by simpa using hbi
    have ⟨hB, _⟩ := (hNB x (List.mem_of_getElem? hxi)).2 _ hbi'
    simp [Event.bump?] at hB
  · exact absurd hyDel ((hNB y (List.mem_of_getElem? hyj)).1 a t i)
  · exact Or.inr hS
  · rcases hCnt with ⟨a, ev, _, _, _, _, _, _, _, _, hxi', hBump, _, _, _, _, _⟩
    rw [hxi] at hxi'
    have hxi'' : x.event? = some (a, ev) := by simpa using hxi'
    have ⟨hB, _⟩ := (hNB x (List.mem_of_getElem? hxi)).2 _ hxi''
    rw [hB] at hBump; cases hBump
  · rcases hBar with ⟨a, t, s, _, _, _, hDel, _, _, _⟩
    rw [hxi, Option.some.injEq] at hDel
    exact absurd hDel ((hNB x (List.mem_of_getElem? hxi)).1 a t s)
  · rcases hQuiet with ⟨a, t, s, _, _, _, _, _, hDel, _, _, _, _, _, _, _, _, _, _⟩
    rw [hxi, Option.some.injEq] at hDel
    exact absurd hDel ((hNB x (List.mem_of_getElem? hxi)).1 a t s)

private theorem renameLaunchAddrs_directHB_iff_of_noBump {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) {h : History} (hNB : NoBumpNoTransferHistory h)
    (p : Addr) (i j : Nat) :
    DirectHB (renameLaunchAddrs φ L) (h.map φ.mapOccurrence) (φ.equiv p) i j ↔ DirectHB L h p i j := by
  have hNB' := noBumpNoTransfer_mapHistory φ hNB
  constructor
  · intro hD
    obtain ⟨x', y', hx', hy', hij, hCore⟩ := directHB_noBump_cases hNB' hD
    simp only [List.getElem?_map] at hx' hy'
    cases hgi : h[i]? with
    | none => rw [hgi] at hx'; cases hx'
    | some x =>
      cases hgj : h[j]? with
      | none => rw [hgj] at hy'; cases hy'
      | some y =>
        rw [hgi] at hx'; rw [hgj] at hy'
        simp only [Option.map_some, Option.some.injEq] at hx' hy'
        subst hx'; subst hy'
        refine ⟨x, y, hgi, hgj, hij, ?_⟩
        rcases hCore with ⟨a, hxa, hya⟩ | ⟨a, b, c, m, hxa, hyb, hRel, hRF, hSync⟩
        · exact Or.inl ⟨a, by simpa [AddrBij.occurrence_program?_map] using hxa,
            by simpa [AddrBij.occurrence_program?_map] using hya⟩
        · rw [AddrBij.occurrence_event?_map, Option.map_eq_some_iff] at hxa
          rw [AddrBij.occurrence_event?_map, Option.map_eq_some_iff] at hyb
          obtain ⟨⟨ax, ex⟩, hex, rfl⟩ := hxa
          obtain ⟨⟨ay, ey⟩, hey, rfl⟩ := hyb
          rw [AddrBij.event_releaseOf?_map, Option.map_eq_some_iff] at hRel
          obtain ⟨⟨c0, m0⟩, hR0, hREq⟩ := hRel
          simp only [Prod.mk.injEq] at hREq
          obtain ⟨rfl, rfl⟩ := hREq
          exact Or.inr (Or.inr (Or.inr (Or.inl ⟨(ax, ex), (ay, ey), c0, m0, hex, hey, hR0,
            (renameLaunchAddrs_readsFrom_iff φ h i j c0).mp hRF,
            by simpa [hGlobal] using (φ.syncEdge_iff .global p (ax, ex) (ay, ey)).mp (by simpa [renameLaunchAddrs] using hSync)⟩)))
  · intro hD
    obtain ⟨x, y, hxi, hyj, hij, hCore⟩ := directHB_noBump_cases hNB hD
    refine ⟨φ.mapOccurrence x, φ.mapOccurrence y, by simp [hxi], by simp [hyj], hij, ?_⟩
    rcases hCore with ⟨a, hxa, hya⟩ | ⟨a, b, c, m, hxa, hyb, hRel, hRF, hSync⟩
    · exact Or.inl ⟨a, by simpa [AddrBij.occurrence_program?_map] using hxa,
        by simpa [AddrBij.occurrence_program?_map] using hya⟩
    · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨(a.1, φ.mapEvent a.2), (b.1, φ.mapEvent b.2), φ.mapCounter c, m,
        by simp [AddrBij.occurrence_event?_map, hxa], by simp [AddrBij.occurrence_event?_map, hyb],
        by simp [AddrBij.event_releaseOf?_map, hRel],
        (renameLaunchAddrs_readsFrom_iff φ h i j c).mpr hRF,
        by simpa [renameLaunchAddrs] using (φ.syncEdge_iff .global p a b).mpr (by simpa [hGlobal] using hSync)⟩)))

private theorem renameLaunchAddrs_hb_iff {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) {h : History} (hNB : NoBumpNoTransferHistory h)
    (p : Addr) (i j : Nat) :
    HB (renameLaunchAddrs φ L) (h.map φ.mapOccurrence) (φ.equiv p) i j ↔ HB L h p i j := by
  constructor
  · intro hEdge
    induction hEdge with
    | single d => exact .single ((renameLaunchAddrs_directHB_iff_of_noBump φ L hGlobal hNB p _ _).mp d)
    | tail _ d ih => exact .tail ih ((renameLaunchAddrs_directHB_iff_of_noBump φ L hGlobal hNB p _ _).mp d)
  · intro hEdge
    induction hEdge with
    | single d => exact .single ((renameLaunchAddrs_directHB_iff_of_noBump φ L hGlobal hNB p _ _).mpr d)
    | tail _ d ih => exact .tail ih ((renameLaunchAddrs_directHB_iff_of_noBump φ L hGlobal hNB p _ _).mpr d)

private theorem renameLaunchAddrs_dataRace_iff {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) {h : History} (hNB : NoBumpNoTransferHistory h) :
    DataRace (renameLaunchAddrs φ L) (h.map φ.mapOccurrence) ↔ DataRace L h := by
  unfold DataRace
  simp only [List.getElem?_map]
  constructor
  · rintro ⟨i, j, x', y', q, k, k', m, m', hij, hxi, hyj, hax, hay, hWr, hNA, hNoHB⟩
    cases hgi : h[i]? with
    | none => rw [hgi] at hxi; cases hxi
    | some x =>
      cases hgj : h[j]? with
      | none => rw [hgj] at hyj; cases hyj
      | some y =>
        rw [hgi] at hxi; rw [hgj] at hyj
        simp only [Option.map_some, Option.some.injEq] at hxi hyj
        subst hxi; subst hyj
        let p := φ.equiv.symm q
        have hq : φ.equiv p = q := φ.apply_symm_apply q
        rw [← hq] at hax hay hNoHB
        exact ⟨i, j, x, y, p, k, k', m, m', hij, hgi, hgj,
          (φ.occurrence_access_iff x p k m).mp hax,
          (φ.occurrence_access_iff y p k' m').mp hay,
          hWr, by simpa [AddrBij.occurrence_owner_map] using hNA,
          fun hHB => hNoHB ((renameLaunchAddrs_hb_iff φ L hGlobal hNB p i j).mpr hHB)⟩
  · rintro ⟨i, j, x, y, p, k, k', m, m', hij, hgi, hgj, hax, hay, hWr, hNA, hNoHB⟩
    exact ⟨i, j, φ.mapOccurrence x, φ.mapOccurrence y, φ.equiv p, k, k', m, m', hij,
      by simp [hgi], by simp [hgj],
      (φ.occurrence_access_iff x p k m).mpr hax,
      (φ.occurrence_access_iff y p k' m').mpr hay,
      hWr, by simpa [AddrBij.occurrence_owner_map] using hNA,
      fun hHB => hNoHB ((renameLaunchAddrs_hb_iff φ L hGlobal hNB p i j).mp hHB)⟩

private theorem renameLaunchAddrs_complete_iff {PC : Type} (φ : AddrBij) (cfg : Config PC) :
    Dist.Complete (φ.mapConfig cfg) ↔ Dist.Complete cfg := by
  unfold Dist.Complete
  simp only [AddrBij.mapConfig, Option.map_eq_none_iff]
  constructor
  · rintro ⟨hpc, hpend⟩
    refine ⟨hpc, fun o ho => ?_⟩
    have h := hpend (φ.mapOutstanding o) (List.mem_map.mpr ⟨o, ho, rfl⟩)
    simpa [AddrBij.mapOutstanding, AddrBij.mapTransfer] using h
  · rintro ⟨hpc, hpend⟩
    refine ⟨hpc, fun o' ho' => ?_⟩
    obtain ⟨o, ho, rfl⟩ := List.mem_map.mp ho'
    simpa [AddrBij.mapOutstanding, AddrBij.mapTransfer] using hpend o ho

/-- UNSIGNED. **Complete S4 Property Transport across `renameLaunchAddrs`:**
for any `AddrBij` `φ` and any `L : Launch PC` with `L.reach = .global` and `L.cells = canonicalCellWrites`:
- `DRF`, `¬ Fault`, `SoundLaunch`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and
  `ImplementsAll` transfer 1-to-1 from `L` on `φ.symm.mapState σ` to `renameLaunchAddrs φ L` on `σ`! -/
theorem renameLaunchAddrs_drf {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites)
    (hNB : NoBumpNoTransferLaunch L)
    {σ : DistState} (hDRF : DRF L (φ.symm.mapState σ)) :
    DRF (renameLaunchAddrs φ L) σ := by
  intro sched f' hRun hRace
  have hRun0 := renameLaunchAddrs_run_bwd φ L hGlobal hCells hRun
  have hNB0 := noBumpNoTransfer_run_history hNB hRun0
  have hEq : f' = φ.mapConfig (φ.symm.mapConfig f') := by
    have := φ.symm.mapConfig_symm_eq f'
    simpa [AddrBij.symm] using this.symm
  rw [hEq] at hRace
  exact hDRF sched (φ.symm.mapConfig f') hRun0 ((renameLaunchAddrs_dataRace_iff φ L hGlobal hNB0).mp hRace)

theorem renameLaunchAddrs_noFault {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites)
    {σ : DistState}
    (hNF : ∀ sched f, Run L (L.initial (φ.symm.mapState σ)) sched f → ¬ Fault L f) :
    ∀ sched f', Run (renameLaunchAddrs φ L) ((renameLaunchAddrs φ L).initial σ) sched f' →
      ¬ Fault (renameLaunchAddrs φ L) f' := by
  intro sched f' hRun hFault
  have hRun0 := renameLaunchAddrs_run_bwd φ L hGlobal hCells hRun
  apply hNF sched (φ.symm.mapConfig f') hRun0
  have hEq : f' = φ.mapConfig (φ.symm.mapConfig f') := by
    have := φ.symm.mapConfig_symm_eq f'
    simpa [AddrBij.symm] using this.symm
  let f0 := φ.symm.mapConfig f'
  have hF0 : Fault (renameLaunchAddrs φ L) (φ.mapConfig f0) := by rwa [← hEq]
  rcases hF0 with ⟨a, cur', hAt', hNoStep, hCur⟩ | ⟨o', ho', hPF⟩
  · left
    cases hAt : f0.pc a with
    | none => simp [AddrBij.mapConfig, hAt] at hAt'
    | some cur =>
      rw [AddrBij.mapConfig] at hAt'; simp only [hAt, Option.map_some, Option.some.injEq] at hAt'
      subst hAt'
      refine ⟨a, cur, hAt, fun ⟨next, hStep⟩ => hNoStep ⟨φ.mapConfig next, renameLaunchAddrs_step_fwd φ L hCells hStep⟩, ?_⟩
      cases cur with
      | ready _ => trivial
      | waiting h t k =>
        rintro ⟨hOwn, ⟨pre, x, post, mid, vs, hSplit, hFG, hBM⟩⟩
        apply hCur
        have hFG' : FireGroup (renameLaunchAddrs φ L) a (φ.mapConfig f0).toMachine
            (pre.map φ.mapEmission) (φ.mapMachine mid) vs := by
          exact renameLaunchAddrs_fireGroup_fwd φ L hCells hFG
        refine ⟨?_, pre.map φ.mapEmission, φ.mapEmission x, post.map φ.mapEmission, φ.mapMachine mid, vs,
          by simpa [List.map_append] using congrArg (List.map φ.mapEmission) hSplit,
          hFG', ?_⟩
        · intro y hy
          rcases List.mem_cons.mp hy with rfl | hy'
          · exact hOwn h List.mem_cons_self
          · obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hy'
            exact hOwn z (List.mem_cons_of_mem _ hz)
        · obtain ⟨hBA, hBF, hBP⟩ := hBM
          refine ⟨(φ.accessibleBy_iff L.symm x.actor x.event).mpr hBA, ?_, ?_⟩
          · intro k' q m' hmem
            rw [AddrBij.mapEmission, AddrBij.event_accesses_map, List.mem_map] at hmem
            obtain ⟨⟨k0, p0, m0⟩, hmem0, hEq0⟩ := hmem
            simp only [Prod.mk.injEq] at hEq0; obtain ⟨rfl, rfl, rfl⟩ := hEq0
            rw [AddrBij.machine_trace_map, φ.inFlight_iff]
            exact hBF k0 p0 m0 hmem0
          · rcases hBP with hPF' | ⟨c, cmp, n, m', actual, hData, hEv, hCnt, hNotHolds⟩
            · exact Or.inl ((renameLaunchAddrs_pendingFence φ mid x).mpr hPF')
            · right
              exact ⟨φ.mapCounter c, cmp, n, m', actual, hData, by simp [AddrBij.mapEmission, hEv, AddrBij.mapEvent],
                by rw [renameLaunchAddrs_count?]; exact hCnt, hNotHolds⟩
  · right
    simp only [AddrBij.mapConfig, List.mem_map] at ho'
    obtain ⟨o, ho, rfl⟩ := ho'
    refine ⟨o, ho, ?_⟩
    have hRunEq : (φ.mapConfig f0).Running = f0.Running := by
      ext ct
      simp only [Config.Running, AddrBij.mapConfig, ne_eq, Option.map_eq_none_iff]
    rcases hPF with hNoAcc | ⟨k, q, m, hmem, hNotLive⟩ | ⟨b', hComp, hOp, hNone⟩ | ⟨b', q, hComp, hBC, hIn⟩
    · exact Or.inl (fun hA => hNoAcc ((φ.accessibleBy_iff L.symm o.owner (.complete o.transfer)).mpr hA))
    · right; left
      change (k, q, m) ∈ (φ.mapEvent (.complete o.transfer)).accesses at hmem
      rw [AddrBij.event_accesses_map, List.mem_map] at hmem
      obtain ⟨⟨k0, p0, m0⟩, hmem0, hEq0⟩ := hmem
      simp only [Prod.mk.injEq] at hEq0; obtain ⟨rfl, rfl, rfl⟩ := hEq0
      exact ⟨k0, p0, m0, hmem0, by rwa [φ.space_eq, hRunEq] at hNotLive⟩
    · right; right; left
      simp only [AddrBij.mapOutstanding, AddrBij.mapTransfer, Option.map_eq_some_iff] at hComp
      obtain ⟨b, hb, rfl⟩ := hComp
      refine ⟨b, hb, hOp, ?_⟩
      change (φ.mapMachine f0.toMachine).count? (renameLaunchAddrs φ L).initialCount (φ.mapCounter b.counter) = none at hNone
      rwa [renameLaunchAddrs_count?] at hNone
    · right; right; right
      simp only [AddrBij.mapOutstanding, AddrBij.mapTransfer, Option.map_eq_some_iff, List.mem_map] at hComp hIn
      obtain ⟨b, hb, rfl⟩ := hComp
      obtain ⟨p0, hp0, hEq0⟩ := hIn
      cases hbc : b.counter with
      | word p1 =>
        simp only [AddrBij.mapBump, hbc, AddrBij.mapCounter, Counter.word.injEq] at hBC
        have hpEq : p0 = p1 := φ.equiv.injective (hEq0.trans hBC.symm)
        subst hpEq
        exact ⟨b, p0, hb, hbc, hp0⟩
      | phase _ _ => simp [AddrBij.mapBump, hbc, AddrBij.mapCounter] at hBC
      | rendezvous _ => simp [AddrBij.mapBump, hbc, AddrBij.mapCounter] at hBC
      | delivered _ => simp [AddrBij.mapBump, hbc, AddrBij.mapCounter] at hBC

private theorem sameLocal_of_context_eq {σ τ : DistState} {a : Agent}
    (h : σ.context a = τ.context a) : DistState.SameLocal a σ τ := by
  cases a with
  | rank => rfl
  | cta c =>
    show { σ.block c.rank c.pid with mem := (τ.block c.rank c.pid).mem } = τ.block c.rank c.pid
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _
  | group c g =>
    show { σ.subView (.group c g) with mem := (τ.subView (.group c g)).mem } = τ.subView (.group c g)
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _
  | thread c g t =>
    show { σ.subView (.thread c g t) with mem := (τ.subView (.thread c g t)).mem } =
      τ.subView (.thread c g t)
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _

private theorem context_of_sameLocal_ne_rank {σ τ : DistState} {a : Agent}
    (h : DistState.SameLocal a σ τ) (nr : ∀ r, a ≠ .rank r) : σ.context a = τ.context a := by
  have hregs := congrArg (·.regs) h
  have hundef := congrArg (·.undef) h
  have hnum := congrArg (·.numPids) h
  cases a with
  | rank r => exact absurd rfl (nr r)
  | cta c =>
    cases h1 : σ.context (.cta c); cases h2 : τ.context (.cta c)
    simp only [DistState.view, DistState.block] at hregs hundef hnum
    have hr : (σ.context (.cta c)).regs = (τ.context (.cta c)).regs := hregs
    have hu : (σ.context (.cta c)).undef = (τ.context (.cta c)).undef := hundef
    have hn : (σ.context (.cta c)).numPids = (τ.context (.cta c)).numPids := hnum
    rw [h1, h2] at hr hu hn; simp only at hr hu hn; subst hr hu hn; rfl
  | group c g =>
    cases h1 : σ.context (.group c g); cases h2 : τ.context (.group c g)
    have hr : (σ.context (.group c g)).regs = (τ.context (.group c g)).regs := hregs
    have hu : (σ.context (.group c g)).undef = (τ.context (.group c g)).undef := hundef
    have hn : (σ.context (.group c g)).numPids = (τ.context (.group c g)).numPids := hnum
    rw [h1, h2] at hr hu hn; simp only at hr hu hn; subst hr hu hn; rfl
  | thread c g t =>
    cases h1 : σ.context (.thread c g t); cases h2 : τ.context (.thread c g t)
    have hr : (σ.context (.thread c g t)).regs = (τ.context (.thread c g t)).regs := hregs
    have hu : (σ.context (.thread c g t)).undef = (τ.context (.thread c g t)).undef := hundef
    have hn : (σ.context (.thread c g t)).numPids = (τ.context (.thread c g t)).numPids := hnum
    rw [h1, h2] at hr hu hn; simp only at hr hu hn; subst hr hu hn; rfl

private theorem sameLocal_mapState_iff (φ : AddrBij) (a : Agent) (σ₁ σ₂ : DistState) :
    DistState.SameLocal a (φ.mapState σ₁) (φ.mapState σ₂) ↔ DistState.SameLocal a σ₁ σ₂ := by
  cases a with
  | rank _ => exact Iff.rfl
  | cta c =>
    constructor
    · intro h
      have hc : (φ.mapState σ₁).context (.cta c) = (φ.mapState σ₂).context (.cta c) :=
        context_of_sameLocal_ne_rank h (fun _ heq => by cases heq)
      exact sameLocal_of_context_eq hc
    · intro h
      have hc : σ₁.context (.cta c) = σ₂.context (.cta c) :=
        context_of_sameLocal_ne_rank h (fun _ heq => by cases heq)
      exact sameLocal_of_context_eq hc
  | group c g =>
    constructor
    · intro h
      have hc : (φ.mapState σ₁).context (.group c g) = (φ.mapState σ₂).context (.group c g) :=
        context_of_sameLocal_ne_rank h (fun _ heq => by cases heq)
      exact sameLocal_of_context_eq hc
    · intro h
      have hc : σ₁.context (.group c g) = σ₂.context (.group c g) :=
        context_of_sameLocal_ne_rank h (fun _ heq => by cases heq)
      exact sameLocal_of_context_eq hc
  | thread c g t =>
    constructor
    · intro h
      have hc : (φ.mapState σ₁).context (.thread c g t) = (φ.mapState σ₂).context (.thread c g t) :=
        context_of_sameLocal_ne_rank h (fun _ heq => by cases heq)
      exact sameLocal_of_context_eq hc
    · intro h
      have hc : σ₁.context (.thread c g t) = σ₂.context (.thread c g t) :=
        context_of_sameLocal_ne_rank h (fun _ heq => by cases heq)
      exact sameLocal_of_context_eq hc

private theorem mapState_setSubView_of_cta (φ : AddrBij) (σ : DistState) {a : Agent} {ct : Cta}
    (hct : a.cta? = some ct) (hnr : ∀ r, a ≠ .rank r) (b : BlockState) :
    let b' : BlockState := { b with mem := fun n i => b.mem n (φ.equiv.symm (ViewName.address a n i)).offset }
    φ.mapState ((φ.symm.mapState σ).setSubView a b) = σ.setSubView a b' := by
  intro b'
  have hNR : (φ.mapState ((φ.symm.mapState σ).setSubView a b)).numRanks = (σ.setSubView a b').numRanks := by
    cases a with
    | rank r => exact absurd rfl (hnr r)
    | cta _ | group _ _ | thread _ _ _ => rfl
  have hCell : ∀ q : Addr, (φ.mapState ((φ.symm.mapState σ).setSubView a b)).cell q = (σ.setSubView a b').cell q := by
    intro q
    change ((φ.symm.mapState σ).setSubView a b).cell (φ.equiv.symm q) = (σ.setSubView a b').cell q
    have hSp : (φ.equiv.symm q).space = q.space := φ.symm.space_eq q
    have hReg : (φ.equiv.symm q).region = q.region := φ.symm.region_eq q
    by_cases hVis : ViewName.Visible a q
    · have hVis' : ViewName.Visible a (φ.equiv.symm q) := by simpa [ViewName.Visible, hSp] using hVis
      rw [DistState.cell_setSubView_of_visible _ hct b (φ.equiv.symm q) hVis',
          DistState.cell_setSubView_of_visible _ hct b' q hVis]
      have hName : ViewName.name a (φ.equiv.symm q) hVis' = ViewName.name a q hVis := by
        simp [ViewName.name, hSp, hReg]
      rw [hName]
      simp only [b', ViewName.address_name a q hVis]
    · have hVis' : ¬ ViewName.Visible a (φ.equiv.symm q) := by simpa [ViewName.Visible, hSp] using hVis
      rw [DistState.cell_setSubView_of_not_visible _ _ b (φ.equiv.symm q) hVis',
          DistState.cell_setSubView_of_not_visible _ _ b' q hVis]
      simp [AddrBij.mapState, AddrBij.symm, transportStateUnderMap]
  have hCtx : ∀ y : Agent, (φ.mapState ((φ.symm.mapState σ).setSubView a b)).context y = (σ.setSubView a b').context y := by
    intro y
    change ((φ.symm.mapState σ).setSubView a b).context y = (σ.setSubView a b').context y
    by_cases hy : y = a
    · subst hy
      have h1 := DistState.subView_setSubView (φ.symm.mapState σ) hct b
      have h2 := DistState.subView_setSubView σ hct b'
      have hSL : DistState.SameLocal y ((φ.symm.mapState σ).setSubView y b) (σ.setSubView y b') := by
        cases y with
        | rank r => exact absurd rfl (hnr r)
        | cta c =>
          simp only [DistState.SameLocal, DistState.view, DistState.block_eq_subView, h1, h2]; rfl
        | group c g =>
          simp only [DistState.SameLocal, DistState.view, h1, h2]; rfl
        | thread c g t =>
          simp only [DistState.SameLocal, DistState.view, h1, h2]; rfl
      exact context_of_sameLocal_ne_rank hSL hnr
    · rw [DistState.context_setSubView_ne _ hy, DistState.context_setSubView_ne _ hy]
      rfl
  cases hl : φ.mapState ((φ.symm.mapState σ).setSubView a b) with
  | mk nr1 c1 x1 =>
    cases hr : σ.setSubView a b' with
    | mk nr2 c2 x2 =>
      rw [hl, hr] at hNR hCell hCtx
      simp only at hNR hCell hCtx
      subst hNR
      have hCE : c1 = c2 := funext hCell
      have hXE : x1 = x2 := funext hCtx
      subst hCE hXE
      rfl

private theorem mapState_setView (φ : AddrBij) (σ : DistState) (a : Agent) (b : BlockState) :
    ∃ b' : BlockState, φ.mapState ((φ.symm.mapState σ).setView a b) = σ.setView a b' := by
  let b' : BlockState := { b with mem := fun n i => b.mem n (φ.equiv.symm (ViewName.address a n i)).offset }
  refine ⟨b', ?_⟩
  cases a with
  | rank r =>
    simp only [DistState.setView]
    exact φ.mapState_symm σ
  | cta c =>
    exact mapState_setSubView_of_cta φ σ (a := .cta c) (ct := c) rfl (fun _ h => by cases h) b
  | group c g =>
    exact mapState_setSubView_of_cta φ σ (a := .group c g) (ct := c) rfl (fun _ h => by cases h) b
  | thread c g t =>
    exact mapState_setSubView_of_cta φ σ (a := .thread c g t) (ct := c) rfl (fun _ h => by cases h) b

theorem renameLaunchAddrs_soundLaunch {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites)
    (hSL : SoundLaunch L) :
    SoundLaunch (renameLaunchAddrs φ L) where
  localNext a pc s₁ s₂ hRead hLoc := by
    have hRead' : ∀ p ∈ ((L.program a).segment pc).reads (φ.symm.mapState s₁),
        (φ.symm.mapState s₁).cell p = (φ.symm.mapState s₂).cell p := by
      intro p hp
      have h := hRead (φ.equiv p) ⟨p, hp, rfl⟩
      simpa [AddrBij.mapState, AddrBij.symm, transportStateUnderMap] using h
    have hLoc' : DistState.SameLocal ((L.program a).segment pc).agent (φ.symm.mapState s₁) (φ.symm.mapState s₂) :=
      (sameLocal_mapState_iff φ.symm _ s₁ s₂).mpr hLoc
    exact congrArg φ.mapNext (hSL.localNext a pc (φ.symm.mapState s₁) (φ.symm.mapState s₂) hRead' hLoc')
  footprints a pc := by
    have hFP := hSL.footprints a pc
    refine ⟨?_, ?_, ?_⟩
    · intro σ σ' hRun q hNotW
      simp only [renameLaunchAddrs, AddrBij.mapSegment, Option.map_eq_some_iff] at hRun
      obtain ⟨m, hm, rfl⟩ := hRun
      have hNotW' : φ.equiv.symm q ∉ ((L.program a).segment pc).writes (φ.symm.mapState σ) := by
        intro hmem; exact hNotW ⟨φ.equiv.symm q, hmem, φ.apply_symm_apply q⟩
      have hFr := hFP.frame (φ.symm.mapState σ) m hm (φ.equiv.symm q) hNotW'
      simpa [AddrBij.mapState, AddrBij.symm, transportStateUnderMap] using hFr
    · intro σ σ' hRun
      simp only [renameLaunchAddrs, AddrBij.mapSegment, Option.map_eq_some_iff] at hRun
      obtain ⟨m, hm, rfl⟩ := hRun
      obtain ⟨⟨b, hbm⟩, hConf⟩ := hFP.confined (φ.symm.mapState σ) m hm
      refine ⟨?_, fun a' h1 h2 => ?_⟩
      · rw [hbm]; exact mapState_setView φ σ ((L.program a).segment pc).agent b
      · have hSL := hConf a' h1 h2
        rw [← sameLocal_mapState_iff φ a' (φ.symm.mapState σ) m, φ.mapState_symm] at hSL
        exact hSL
    · intro σ₁ σ₂ hRead hCtx
      have hRead' : ∀ p ∈ ((L.program a).segment pc).reads (φ.symm.mapState σ₁),
          (φ.symm.mapState σ₁).cell p = (φ.symm.mapState σ₂).cell p := by
        intro p hp
        have h := hRead (φ.equiv p) ⟨p, hp, rfl⟩
        simpa [AddrBij.mapState, AddrBij.symm, transportStateUnderMap] using h
      have hCtx' : DistState.SameLocal ((L.program a).segment pc).agent (φ.symm.mapState σ₁) (φ.symm.mapState σ₂) :=
        (sameLocal_mapState_iff φ.symm _ σ₁ σ₂).mpr hCtx
      have hDet := hFP.reads_determine (φ.symm.mapState σ₁) (φ.symm.mapState σ₂) hRead' hCtx'
      refine ⟨congrArg (Set.image φ.equiv) hDet.1, congrArg (Set.image φ.equiv) hDet.2.1, ?_⟩
      intro m₁ hm₁
      simp only [renameLaunchAddrs, AddrBij.mapSegment, Option.map_eq_some_iff] at hm₁
      obtain ⟨u₁, hu₁, rfl⟩ := hm₁
      obtain ⟨u₂, hu₂, hW, hC⟩ := hDet.2.2 u₁ hu₁
      refine ⟨φ.mapState u₂, by simp [renameLaunchAddrs, AddrBij.mapSegment, hu₂], ?_,
        (sameLocal_mapState_iff φ _ u₁ u₂).mpr hC⟩
      intro q hq
      obtain ⟨p, hp, rfl⟩ := hq
      simpa [AddrBij.mapState_cell] using hW p hp
  pidLength a c hSt hCta := hSL.pidLength a c hSt hCta
  groups a pc s h t k hNext := by
    simp only [renameLaunchAddrs] at hNext
    cases hn : (L.program a).next pc (φ.symm.mapState s) with
    | finish => rw [hn] at hNext; cases hNext
    | emitGroup h0 t0 k0 =>
      rw [hn] at hNext; simp only [AddrBij.mapNext, Next.emitGroup.injEq] at hNext
      obtain ⟨rfl, rfl, rfl⟩ := hNext
      obtain ⟨hCAS, hOwn⟩ := hSL.groups a pc (φ.symm.mapState s) h0 t0 k0 hn
      refine ⟨?_, ?_⟩
      · rcases hCAS with rfl | ⟨ag, p, exp, nxt, sc, ro, wo, rfl, rfl, hro, hwo⟩
        · exact Or.inl rfl
        · exact Or.inr ⟨ag, φ.equiv p, exp, nxt, sc, ro, wo, rfl, rfl, hro, hwo⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx'
        · exact hOwn h0 List.mem_cons_self
        · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx'
          exact hOwn y (List.mem_cons_of_mem _ hy)
  nestedPath s sched f' hRun x hx y hy a hxa hya := by
    have hRun0 := renameLaunchAddrs_run_bwd φ L hGlobal hCells hRun
    have hx' : φ.symm.mapOccurrence x ∈ (φ.symm.mapConfig f').history := List.mem_map_of_mem hx
    have hy' : φ.symm.mapOccurrence y ∈ (φ.symm.mapConfig f').history := List.mem_map_of_mem hy
    have h := hSL.nestedPath (φ.symm.mapState s) sched (φ.symm.mapConfig f') hRun0
      (φ.symm.mapOccurrence x) hx' (φ.symm.mapOccurrence y) hy' a
      (by simpa [AddrBij.occurrence_program?_map] using hxa)
      (by simpa [AddrBij.occurrence_program?_map] using hya)
    simpa [AddrBij.occurrence_owner_map] using h
  uniqueThreadPath s sched f' hRun x hx y hy c g t hxo hyo a b hxa hyb := by
    have hRun0 := renameLaunchAddrs_run_bwd φ L hGlobal hCells hRun
    have hx' : φ.symm.mapOccurrence x ∈ (φ.symm.mapConfig f').history := List.mem_map_of_mem hx
    have hy' : φ.symm.mapOccurrence y ∈ (φ.symm.mapConfig f').history := List.mem_map_of_mem hy
    exact hSL.uniqueThreadPath (φ.symm.mapState s) sched (φ.symm.mapConfig f') hRun0
      (φ.symm.mapOccurrence x) hx' (φ.symm.mapOccurrence y) hy' c g t
      (by simpa [AddrBij.occurrence_owner_map] using hxo)
      (by simpa [AddrBij.occurrence_owner_map] using hyo) a b
      (by simpa [AddrBij.occurrence_program?_map] using hxa)
      (by simpa [AddrBij.occurrence_program?_map] using hyb)
  rosters s sched f' hRun := by
    have hRun0 := renameLaunchAddrs_run_bwd φ L hGlobal hCells hRun
    have hR0 := hSL.rosters (φ.symm.mapState s) sched (φ.symm.mapConfig f') hRun0
    have hTrEq : f'.trace = (φ.symm.mapConfig f').trace.map (fun (a, e) => (a, φ.mapEvent e)) := by
      have hEq : f' = φ.mapConfig (φ.symm.mapConfig f') := by
        have := φ.symm.mapConfig_symm_eq f'
        simpa [AddrBij.symm] using this.symm
      conv_lhs => rw [hEq]
      exact φ.machine_trace_map (φ.symm.mapConfig f').toMachine
    rw [hTrEq]
    -- `RosterDiscipline` only inspects `.phase` and `.rendezvous` counters, which `φ.mapCounter` fixes!
    have hMapPrefix : ∀ (tr : Trace) (k : Nat),
        (tr.map (fun (a, e) => (a, φ.mapEvent e))).take k =
        (tr.take k).map (fun (a, e) => (a, φ.mapEvent e)) := fun tr k => (List.map_take).symm
    have hArrEq : ∀ (tr : Trace) (who : Agent) (c : Counter),
        Trace.arrivals (tr.map (fun (a, e) => (a, φ.mapEvent e))) who (φ.mapCounter c) = Trace.arrivals tr who c := by
      intro tr who c
      unfold Trace.arrivals
      rw [List.countP_map]
      congr 1; funext ⟨a, e⟩
      simp only [Function.comp_def, AddrBij.event_bump?_map]
      cases e.bump? with
      | none => simp
      | some b => simp [AddrBij.mapBump, AddrBij.mapCounter_inj]
    have hRosterEq : ∀ (c : Counter), (renameLaunchAddrs φ L).roster (φ.mapCounter c) = L.roster c := by
      intro c; simp [renameLaunchAddrs]
    have hInitEq : ∀ (c : Counter), (renameLaunchAddrs φ L).initialCount (φ.mapCounter c) = L.initialCount c :=
      renameLaunchAddrs_initialCount φ L
    intro pre ae post hSplit c hBar
    obtain ⟨pre0, tail0, hTr0, rfl, hTail⟩ := List.map_eq_append_iff.mp hSplit
    cases tail0 with
    | nil => cases hTail
    | cons ae0 post0 =>
      simp only [List.map_cons, List.cons.injEq] at hTail
      obtain ⟨rfl, rfl⟩ := hTail
      let c0 := φ.symm.mapCounter c
      have hcEq : φ.mapCounter c0 = c := φ.mapCounter_apply_symm c
      have hBar0 : c0.IsBarrier := by simpa [c0] using hBar
      have hInst := hR0 pre0 ae0 post0 hTr0 c0 hBar0
      rw [← hcEq]
      refine ⟨?_, ?_⟩
      · intro b hBump hBC
        rw [AddrBij.event_bump?_map, Option.map_eq_some_iff] at hBump
        obtain ⟨b0, hb0, rfl⟩ := hBump
        have hBC0 : b0.counter = c0 := (φ.mapCounter_inj).mp (by simpa [AddrBij.mapBump] using hBC)
        obtain ⟨members, m, hRost, hND, hInit0, hMem, hBEq, hPrior⟩ := hInst.1 b0 hb0 hBC0
        refine ⟨members, m, (hRosterEq c0).trans hRost, hND, (hInitEq c0).trans hInit0, hMem,
          by simp [AddrBij.mapBump, hBEq], ?_⟩
        rw [hArrEq]
        rcases hPrior with hZero | ⟨m', hIn⟩
        · exact Or.inl hZero
        · right; refine ⟨m', List.mem_map.mpr ⟨(ae0.1, .wait c0 .ge (Trace.arrivals pre0 ae0.1 c0 * members.length) m'), hIn, rfl⟩⟩
      · intro cmp n m members hEqW hRost
        cases hAe : ae0.2 with
        | wait c1 cmp1 n1 m1 =>
          simp only [hAe, AddrBij.mapEvent, Event.wait.injEq] at hEqW
          obtain ⟨hc1, rfl, rfl, rfl⟩ := hEqW
          have hc1Eq : c1 = c0 := (φ.mapCounter_inj).mp hc1
          subst hc1Eq
          have hRost0 : L.roster c0 = some members := (hRosterEq c0).symm.trans hRost
          rw [hArrEq]
          exact hInst.2 cmp1 n1 m1 members hAe hRost0
        | access _ _ _ => simp [hAe, AddrBij.mapEvent] at hEqW
        | fence _ => simp [hAe, AddrBij.mapEvent] at hEqW
        | bump _ => simp [hAe, AddrBij.mapEvent] at hEqW
        | initiate _ => simp [hAe, AddrBij.mapEvent] at hEqW
        | complete _ => simp [hAe, AddrBij.mapEvent] at hEqW

theorem renameLaunchAddrs_safe {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites)
    (hNB : NoBumpNoTransferLaunch L)
    {σ : DistState} (hSafe : Safe L (φ.symm.mapState σ)) :
    Safe (renameLaunchAddrs φ L) σ :=
  ⟨renameLaunchAddrs_soundLaunch φ L hGlobal hCells hSafe.1,
   renameLaunchAddrs_drf φ L hGlobal hCells hNB hSafe.2.1,
   renameLaunchAddrs_noFault φ L hGlobal hCells hSafe.2.2⟩

theorem renameLaunchAddrs_canComplete {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites)
    {σ : DistState} (hCC : CanCompleteFromEveryPrefix L (φ.symm.mapState σ)) :
    CanCompleteFromEveryPrefix (renameLaunchAddrs φ L) σ := by
  intro sched f' hRun
  have hRun0 := renameLaunchAddrs_run_bwd φ L hGlobal hCells hRun
  obtain ⟨rest, g, hRest, hComp⟩ := hCC sched (φ.symm.mapConfig f') hRun0
  have hFwd := renameLaunchAddrs_run_fwd φ L hCells hRest
  have hEq : φ.mapConfig (φ.symm.mapConfig f') = f' := by
    have := φ.symm.mapConfig_symm_eq f'
    simpa [AddrBij.symm] using this
  rw [hEq] at hFwd
  exact ⟨rest, φ.mapConfig g, hFwd, (renameLaunchAddrs_complete_iff φ g).mpr hComp⟩

theorem renameLaunchAddrs_completes {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites)
    (hNB : NoBumpNoTransferLaunch L)
    {σ : DistState} (hComp : Completes L (φ.symm.mapState σ)) :
    Completes (renameLaunchAddrs φ L) σ := by
  obtain ⟨sched, f, hRun, hC, hNoR⟩ := hComp
  have hNB0 := noBumpNoTransfer_run_history hNB hRun
  have hFwd := renameLaunchAddrs_run_fwd φ L hCells hRun
  have hInit : φ.mapConfig (L.initial (φ.symm.mapState σ)) = (renameLaunchAddrs φ L).initial σ := by
    simp only [AddrBij.mapConfig, Launch.initial, renameLaunchAddrs, AddrBij.mapState_symm, List.map_nil]
    congr 1; funext a; cases L.start a <;> rfl
  rw [hInit] at hFwd
  exact ⟨sched, φ.mapConfig f, hFwd, (renameLaunchAddrs_complete_iff φ f).mpr hC,
    fun hR => hNoR ((renameLaunchAddrs_dataRace_iff φ L hGlobal hNB0).mp hR)⟩

theorem renameLaunchAddrs_implementsAll {PC : Type} (φ : AddrBij) (L : Launch PC)
    (hGlobal : L.reach = .global) (hCells : L.cells = canonicalCellWrites)
    (hNB : NoBumpNoTransferLaunch L)
    {σ : DistState} {spec : Config PC → Prop}
    (hImpl : ImplementsAll L (φ.symm.mapState σ) spec) :
    ImplementsAll (renameLaunchAddrs φ L) σ (fun f' => spec (φ.symm.mapConfig f')) := by
  refine ⟨renameLaunchAddrs_safe φ L hGlobal hCells hNB hImpl.1, fun sched f' hRun hComp => ?_⟩
  have hRun0 := renameLaunchAddrs_run_bwd φ L hGlobal hCells hRun
  have hEq : f' = φ.mapConfig (φ.symm.mapConfig f') := by
    have := φ.symm.mapConfig_symm_eq f'
    simpa [AddrBij.symm] using this.symm
  rw [hEq] at hComp
  exact hImpl.2 sched (φ.symm.mapConfig f') hRun0 ((renameLaunchAddrs_complete_iff φ _).mp hComp)

/-! ### 2.1 Total Finite-Support Bijection `sendHeadToRowMajorEquiv N T : AddrBij` -/

private def sendHeadBound (N T : Nat) : Nat :=
  max (Nat.pair T N) (T * N) + 1

private theorem nat_pair_lt_bound {N T t d : Nat} (ht : t < T) (hd : d < N) :
    Nat.pair t d < sendHeadBound N T := by
  have h1 : Nat.pair t d < Nat.pair T N := by
    unfold Nat.pair
    split_ifs <;> nlinarith
  exact Nat.lt_of_lt_of_le h1 (Nat.le_trans (le_max_left _ _) (Nat.le_succ _))

private theorem rowMajor_lt_bound {N T t d : Nat} (ht : t < T) (hd : d < N) :
    t * N + d < sendHeadBound N T := by
  have h1 : t * N + d < T * N := by nlinarith
  exact Nat.lt_of_lt_of_le h1 (Nat.le_trans (le_max_right _ _) (Nat.le_succ _))

private def isPairInBox (N T k : Nat) : Bool :=
  decide ((Nat.unpair k).1 < T ∧ (Nat.unpair k).2 < N)

private def isRowMajorInBox (N T k : Nat) : Bool :=
  decide (k < T * N)

/-- Explicit bijection between `Fin (T * N)` and `{k : Fin (sendHeadBound N T) // isPairInBox N T k.val = Bool.true}`. -/
private def pairBoxEquiv (N T : Nat) :
    Fin (T * N) ≃ { k : Fin (sendHeadBound N T) // isPairInBox N T k.val = Bool.true } where
  toFun idx :=
    have hN : 0 < N := by
      by_contra h; simp only [Nat.not_lt, Nat.le_zero] at h; subst h; simp only [Nat.mul_zero] at idx; exact Fin.elim0 idx
    ⟨⟨Nat.pair (idx.val / N) (idx.val % N),
      nat_pair_lt_bound ((Nat.div_lt_iff_lt_mul hN).mpr (by simpa [Nat.mul_comm] using idx.isLt))
        (Nat.mod_lt _ hN)⟩,
     by
      simp only [isPairInBox, Nat.unpair_pair, decide_eq_true_eq]
      exact ⟨(Nat.div_lt_iff_lt_mul hN).mpr (by simpa [Nat.mul_comm] using idx.isLt), Nat.mod_lt _ hN⟩⟩
  invFun k :=
    have hk := of_decide_eq_true k.property
    ⟨(Nat.unpair k.val.val).1 * N + (Nat.unpair k.val.val).2, by nlinarith⟩
  left_inv idx := by
    have hN : 0 < N := by
      by_contra h; simp only [Nat.not_lt, Nat.le_zero] at h; subst h; simp only [Nat.mul_zero] at idx; exact Fin.elim0 idx
    apply Fin.ext
    simp only [Nat.unpair_pair]
    have := Nat.div_add_mod idx.val N
    linarith
  right_inv k := by
    have hk := of_decide_eq_true k.property
    have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hk.2
    apply Subtype.ext; apply Fin.ext
    have hdiv : ((Nat.unpair k.val.val).1 * N + (Nat.unpair k.val.val).2) / N = (Nat.unpair k.val.val).1 := by
      rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt hk.2, Nat.add_zero]
    have hmod : ((Nat.unpair k.val.val).1 * N + (Nat.unpair k.val.val).2) % N = (Nat.unpair k.val.val).2 := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk.2]
    simp only [hdiv, hmod, Nat.pair_unpair]

private def rowMajorBoxEquiv (N T : Nat) :
    Fin (T * N) ≃ { k : Fin (sendHeadBound N T) // isRowMajorInBox N T k.val = Bool.true } where
  toFun idx :=
    ⟨⟨idx.val, Nat.lt_of_lt_of_le idx.isLt (Nat.le_trans (le_max_right _ _) (Nat.le_succ _))⟩,
     by simp [isRowMajorInBox, idx.isLt]⟩
  invFun k := ⟨k.val.val, of_decide_eq_true k.property⟩
  left_inv _ := rfl
  right_inv _ := rfl

private noncomputable def sendHeadFinPerm (N T : Nat) : Equiv.Perm (Fin (sendHeadBound N T)) := by
  let eIn : { k : Fin (sendHeadBound N T) // isPairInBox N T k.val = Bool.true } ≃
            { k : Fin (sendHeadBound N T) // isRowMajorInBox N T k.val = Bool.true } :=
    (pairBoxEquiv N T).symm.trans (rowMajorBoxEquiv N T)
  have hCardIn : Fintype.card { k : Fin (sendHeadBound N T) // isPairInBox N T k.val = Bool.true } =
      Fintype.card { k : Fin (sendHeadBound N T) // isRowMajorInBox N T k.val = Bool.true } :=
    Fintype.card_congr eIn
  have hCardOut : Fintype.card { k : Fin (sendHeadBound N T) // ¬ (isPairInBox N T k.val = Bool.true) } =
      Fintype.card { k : Fin (sendHeadBound N T) // ¬ (isRowMajorInBox N T k.val = Bool.true) } := by
    have h1 := Fintype.card_subtype_compl (fun k : Fin (sendHeadBound N T) => isPairInBox N T k.val = Bool.true)
    have h2 := Fintype.card_subtype_compl (fun k : Fin (sendHeadBound N T) => isRowMajorInBox N T k.val = Bool.true)
    omega
  let eOut := Fintype.equivOfCardEq hCardOut
  exact (Equiv.sumCompl (fun k : Fin (sendHeadBound N T) => isPairInBox N T k.val = Bool.true)).symm.trans
    ((Equiv.sumCongr eIn eOut).trans
      (Equiv.sumCompl (fun k : Fin (sendHeadBound N T) => isRowMajorInBox N T k.val = Bool.true)))

private noncomputable def sendHeadNatPerm (N T : Nat) : Equiv.Perm Nat where
  toFun k := if h : k < sendHeadBound N T then (sendHeadFinPerm N T ⟨k, h⟩).val else k
  invFun k := if h : k < sendHeadBound N T then ((sendHeadFinPerm N T).symm ⟨k, h⟩).val else k
  left_inv k := by
    by_cases h : k < sendHeadBound N T
    · simp only [dif_pos h, Fin.is_lt, dif_pos, Fin.eta, Equiv.symm_apply_apply]
    · simp [dif_neg h]
  right_inv k := by
    by_cases h : k < sendHeadBound N T
    · simp only [dif_pos h, Fin.is_lt, dif_pos, Fin.eta, Equiv.apply_symm_apply]
    · simp [dif_neg h]

private theorem sendHeadNatPerm_apply_pair {N T t d : Nat} (ht : t < T) (hd : d < N) :
    sendHeadNatPerm N T (Nat.pair t d) = t * N + d := by
  have hlt : Nat.pair t d < sendHeadBound N T := nat_pair_lt_bound ht hd
  have hin : isPairInBox N T (Nat.pair t d) = Bool.true := by
    simp [isPairInBox, ht, hd]
  simp only [sendHeadNatPerm, Equiv.coe_fn_mk, dif_pos hlt, sendHeadFinPerm, Equiv.trans_apply]
  have h1 : (Equiv.sumCompl (fun k : Fin (sendHeadBound N T) => isPairInBox N T k.val = Bool.true)).symm
      ⟨Nat.pair t d, hlt⟩ = Sum.inl ⟨⟨Nat.pair t d, hlt⟩, hin⟩ :=
    @Equiv.sumCompl_symm_apply_of_pos _ (fun k : Fin (sendHeadBound N T) => isPairInBox N T k.val = Bool.true) _ ⟨Nat.pair t d, hlt⟩ hin
  rw [h1]
  simp [pairBoxEquiv, rowMajorBoxEquiv]

private theorem sendHeadNatPerm_symm_apply_rowMajor {N T t d : Nat} (ht : t < T) (hd : d < N) :
    (sendHeadNatPerm N T).symm (t * N + d) = Nat.pair t d := by
  rw [← sendHeadNatPerm_apply_pair ht hd, Equiv.symm_apply_apply]

/-- UNSIGNED. **Row-Major `send_head` Address Equivalence (`sendHeadToRowMajorEquiv N T`):**
maps `chSendHeadAddr s t d` (`Nat.pair t d`) to row-major `extSendHeadAddr N s t d` (`t * N + d`)
for all `t < T, d < N`, preserving `space`, `region`, and every non-`send_head` address identically! -/
noncomputable def sendHeadToRowMajorEquiv (N T : Nat) : AddrBij where
  equiv :=
    { toFun := fun p =>
        match p.space with
        | .global r =>
          if p.region.name = "send_head" then ⟨.global r, p.region, sendHeadNatPerm N T p.offset⟩
          else p
        | _ => p
      invFun := fun q =>
        match q.space with
        | .global r =>
          if q.region.name = "send_head" then ⟨.global r, q.region, (sendHeadNatPerm N T).symm q.offset⟩
          else q
        | _ => q
      left_inv := fun p => by
        cases p with
        | mk sp reg off =>
          cases sp <;> simp only []
          split_ifs with h <;> simp [h]
      right_inv := fun q => by
        cases q with
        | mk sp reg off =>
          cases sp <;> simp only []
          split_ifs with h <;> simp [h] }
  space_eq p := by cases p with | mk sp reg off => cases sp <;> simp; split_ifs <;> rfl
  region_eq p := by cases p with | mk sp reg off => cases sp <;> simp; split_ifs <;> rfl

theorem sendHeadToRowMajorEquiv_apply_chSendHead {N T s t d : Nat} (ht : t < T) (hd : d < N) :
    (sendHeadToRowMajorEquiv N T).equiv (chSendHeadAddr s t d) = extSendHeadAddr N s t d := by
  simp only [sendHeadToRowMajorEquiv, chSendHeadAddr, extSendHeadAddr, Equiv.coe_fn_mk, ↓reduceIte,
    sendHeadNatPerm_apply_pair ht hd]

theorem sendHeadToRowMajorEquiv_symm_extSendHead {N T s t d : Nat} (ht : t < T) (hd : d < N) :
    (sendHeadToRowMajorEquiv N T).equiv.symm (extSendHeadAddr N s t d) = chSendHeadAddr s t d := by
  rw [← sendHeadToRowMajorEquiv_apply_chSendHead ht hd, Equiv.symm_apply_apply]

theorem sendHeadToRowMajorEquiv_of_ne_sendHead {N T : Nat} {p : Addr} (h : p.region.name ≠ "send_head") :
    (sendHeadToRowMajorEquiv N T).equiv p = p := by
  cases p with | mk sp reg off => cases sp <;> simp [sendHeadToRowMajorEquiv, h]

theorem sendHeadToRowMajorEquiv_symm_of_ne_sendHead {N T : Nat} {q : Addr} (h : q.region.name ≠ "send_head") :
    (sendHeadToRowMajorEquiv N T).equiv.symm q = q := by
  cases q with | mk sp reg off => cases sp <;> simp [sendHeadToRowMajorEquiv, h]

/-! ### 2.2 Row-Major-`send_head` Memory-Routed K25 & K26 Launches -/

/-- UNSIGNED. Memory-routed K25 launch writing `send_head` directly at row-major
`extSendHeadAddr E.numRanks s t d` (`t * N + d`), obtained by transporting
`memRoutedExtDispatchLaunch E` along `sendHeadToRowMajorEquiv E.numRanks E.numTokens`. -/
noncomputable def rowMajorSHDispatchLaunch (E : ExtendedDispatchParams)
    (v : ExtVariant := repairedExtVariant) : Launch (MemExtPC E.numTokens) :=
  renameLaunchAddrs (sendHeadToRowMajorEquiv E.numRanks E.numTokens)
    (memRoutedExtDispatchLaunch E v)

/-- UNSIGNED. Memory-routed K26 launch writing `send_head` directly at row-major
`extSendHeadAddr E.numRanks s t d` (`t * N + d`), obtained by transporting
`memRoutedExtCachedDispatchLaunch E` along `sendHeadToRowMajorEquiv E.numRanks E.numTokens`. -/
noncomputable def rowMajorSHCachedDispatchLaunch (E : ExtendedDispatchParams)
    (v : ExtVariant := repairedExtVariant) : Launch (MemExtPC E.numTokens) :=
  renameLaunchAddrs (sendHeadToRowMajorEquiv E.numRanks E.numTokens)
    (memRoutedExtCachedDispatchLaunch E v)

/-- Postcondition of `rowMajorSHDispatchLaunch E` with `send_head` directly at row-major
`extSendHeadAddr E.numRanks s t d` (`t * N + d`). -/
def RowMajorSHK25Post (E : ExtendedDispatchParams) (σ₀ : DistState)
    (f : Config (MemExtPC E.numTokens)) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  MoEDispatch E.toDispatchParams.routing E.toDispatchParams.rows E.tokensH
    (extRecvXOfState E.numRanks E.hidden f.mem) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d),
    f.mem.cell (recvSrcIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k)) =
      .of .nat (E.chRouteToken ch s d k hk).val) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks, ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
    f.mem.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
      MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chRecvOffsetAddr ch.val s.val d.val) = .of .nat (E.chStartOffset ch s d)) ∧
  (∀ s d : Fin E.numRanks, ∀ t : Fin E.numTokens,
    f.mem.cell (extSendHeadAddr E.numRanks s.val t.val d.val) = .of .int (E.sendHeadVal (E.tokenChannel t) s t d)) ∧
  (∀ s d : Fin E.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (E.toDispatchParams.endOffset s d)) ∧
  (∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    f.mem.cell (chPrefixAddr s.val d.val ch.val) = .of .nat (E.chEndOffset ch s d)) ∧
  (∀ s : Fin E.numRanks, ∀ t : Fin E.numTokens, ∀ d : Fin E.numRanks,
    f.mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d)) ∧
  (∀ p, (∀ r, p.space ≠ .global r) → f.mem.cell p = σ₀.cell p) ∧
  (∀ r t, r < E.numRanks → t < E.numRanks →
    f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩)

private theorem afterNotifyExtDispatchWithChPrefix_symm_sh (E : ExtendedDispatchParams) (σ : DistState)
    (h : AfterNotifyExtDispatchWithChPrefix E σ) :
    AfterNotifyExtDispatchWithChPrefix E ((sendHeadToRowMajorEquiv E.numRanks E.numTokens).symm.mapState σ) := by
  have hNe : ∀ p : Addr, p.region.name ≠ "send_head" →
      ((sendHeadToRowMajorEquiv E.numRanks E.numTokens).symm.mapState σ).cell p = σ.cell p := by
    intro p hp
    simp only [AddrBij.mapState, AddrBij.symm, transportStateUnderMap, Equiv.symm_symm,
      sendHeadToRowMajorEquiv_of_ne_sendHead hp]
  refine ⟨⟨h.base.numRanksEq,
    ⟨fun c s d => by rw [hNe _ (by simp [chStartOff])]; exact h.base.ringInit.startOffZero c s d,
     fun c s d => by rw [hNe _ (by simp [chEndOff])]; exact h.base.ringInit.endOffZero c s d,
     fun c s d => by rw [hNe _ (by simp [chTailAddr])]; exact h.base.ringInit.tailZero c s d,
     fun c s d => by rw [hNe _ (by simp [chHeadAddr])]; exact h.base.ringInit.headZero c s d,
     fun s d => by rw [hNe _ (by simp [rankPrefixAddr])]; exact h.base.ringInit.rankPrefix s d⟩⟩,
    fun c s d => by rw [hNe _ (by simp [chPrefixAddr])]; exact h.chPrefix c s d,
    fun s t d => by rw [hNe _ (by simp [isTokenInRankAddr])]; exact h.isTokenInRank s t d⟩

private theorem afterNotifyExtCachedDispatchWithChPrefix_symm_sh (E : ExtendedDispatchParams) (σ : DistState)
    (h : AfterNotifyExtCachedDispatchWithChPrefix E σ) :
    AfterNotifyExtCachedDispatchWithChPrefix E ((sendHeadToRowMajorEquiv E.numRanks E.numTokens).symm.mapState σ) := by
  have hNe : ∀ p : Addr, p.region.name ≠ "send_head" →
      ((sendHeadToRowMajorEquiv E.numRanks E.numTokens).symm.mapState σ).cell p = σ.cell p := by
    intro p hp
    simp only [AddrBij.mapState, AddrBij.symm, transportStateUnderMap, Equiv.symm_symm,
      sendHeadToRowMajorEquiv_of_ne_sendHead hp]
  refine ⟨⟨h.base.numRanksEq,
    ⟨fun c s d => by rw [hNe _ (by simp [chStartOff])]; exact h.base.ringInit.startOffZero c s d,
     fun c s d => by rw [hNe _ (by simp [chEndOff])]; exact h.base.ringInit.endOffZero c s d,
     fun c s d => by rw [hNe _ (by simp [chTailAddr])]; exact h.base.ringInit.tailZero c s d,
     fun c s d => by rw [hNe _ (by simp [chHeadAddr])]; exact h.base.ringInit.headZero c s d,
     fun s d => by rw [hNe _ (by simp [rankPrefixAddr])]; exact h.base.ringInit.rankPrefix s d⟩,
    fun c s d k hk j => by rw [hNe _ (by simp [recvTopkIdxAddr])]; exact h.base.cachedRecvTopkIdx c s d k hk j,
    fun c s d k hk j => by rw [hNe _ (by simp [recvTopkWeightAddr])]; exact h.base.cachedRecvTopkWeight c s d k hk j⟩,
    fun c s d => by rw [hNe _ (by simp [chPrefixAddr])]; exact h.chPrefix c s d,
    fun s t d => by rw [hNe _ (by simp [isTokenInRankAddr])]; exact h.isTokenInRank s t d⟩

private theorem memExtRingLaunch_preserves_barrier_signal (S : MemExtRingSchema) (σ₀ : DistState)
    (hNoBS_slot : ∀ c s d slot fld r t, S.slotAddr c s d slot fld ≠ ⟨.global r, ⟨"barrier_signal"⟩, t⟩)
    (hNoBS_out : ∀ d row fld r t, S.outAddr d row fld ≠ ⟨.global r, ⟨"barrier_signal"⟩, t⟩)
    (hInit : MemExtRingInit S σ₀) {sched : Schedule} {f : Config (MemExtPC S.numTokens)}
    (hRun : Run (memExtRingLaunch S repairedExtVariant) ((memExtRingLaunch S repairedExtVariant).initial σ₀) sched f)
    (hComp : Dist.Complete f) (r t : Nat) :
    f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
  have hBase := (memExtRingLaunch_implementsAll S σ₀ hInit).2 sched f hRun hComp
  exact hBase.2.2.2.2.2.2.1 ⟨.global r, ⟨"barrier_signal"⟩, t⟩
    (by simp [IsExtMetaAddr])
    (fun ch s d sl fld => (hNoBS_slot ch.val s.val d.val sl fld r t).symm)
    (fun ch s d row _ fld => (hNoBS_out d.val (S.rankOffsetVal s d + S.chStartVal ch s d + row) fld r t).symm)

open private mLdCell mStNat mStInt mStCell mWaitGe from bench.tilelang.deepep_v1_combine.MemoryRoutedK23K25
open private eStNat eStInt eStCell eLdCell eWaitNeZero eWaitGe from bench.tilelang.deepep_v1.ParametricDispatchLink

private theorem memExtRingLaunch_noBumpNoTransfer (S : MemExtRingSchema) (v : ExtVariant) :
    NoBumpNoTransferLaunch (memExtRingLaunch S v) := by
  intro a pc σ head tail k hNext
  simp only [memExtRingLaunch, memExtRingProgram] at hNext
  cases a with
  | cta _ | thread _ _ | rank _ => cases hNext
  | group cta g =>
    cases cta with | mk r blk =>
    cases blk with
    | nil => cases hNext
    | cons bx rest =>
      cases rest with
      | cons _ _ => cases hNext
      | nil =>
        dsimp only at hNext
        split_ifs at hNext
        · cases pc with
          | sLdChStart | sStStartOff _ | sLdChEnd _ | sStEndOff _ _ | sWaitHead _ _ =>
            cases hNext; exact ⟨⟨by simp [mLdCell, mStNat, mWaitGe, Event.bump?], by intro t h; simp [mLdCell, mStNat, mWaitGe] at h⟩, by simp⟩
          | sScanTok _ _ | sSendHead _ _ _ | sWriteField _ _ _ _ | sTail _ _ =>
            simp only [memExtSenderNext] at hNext
            split_ifs at hNext <;> cases hNext
            all_goals exact ⟨⟨by simp [mLdCell, mStNat, mStInt, mStCell, Event.bump?], by intro t h; simp [mLdCell, mStNat, mStInt, mStCell] at h⟩, by simp⟩
          | rExt _ | done => cases hNext
        · cases pc with
          | rExt rpc =>
            cases rpc <;> simp only [extRecvNext, mapNextExt] at hNext
            all_goals (try split_ifs at hNext) <;> cases hNext
            all_goals exact ⟨⟨by simp [eStNat, eStInt, eStCell, eLdCell, eWaitNeZero, eWaitGe, Event.bump?],
              by intro t h; simp [eStNat, eStInt, eStCell, eLdCell, eWaitNeZero, eWaitGe] at h⟩, by simp⟩
          | sLdChStart | sStStartOff _ | sLdChEnd _ | sStEndOff _ _
          | sScanTok _ _ | sSendHead _ _ _ | sWaitHead _ _ | sWriteField _ _ _ _ | sTail _ _ | done => cases hNext
        all_goals cases hNext

/-- UNSIGNED. `rowMajorSHDispatchLaunch E` satisfies `ImplementsAll` with `send_head` written
directly at row-major `extSendHeadAddr E.numRanks s t d`, and `Completes` under
`AfterNotifyExtDispatchWithChPrefix E σ₀`. -/
theorem rowMajorSHDispatch_implementsAll (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ₀) :
    ImplementsAll (rowMajorSHDispatchLaunch E repairedExtVariant) σ₀ (RowMajorSHK25Post E σ₀) := by
  let φ := sendHeadToRowMajorEquiv E.numRanks E.numTokens
  have hAfter' := afterNotifyExtDispatchWithChPrefix_symm_sh E σ₀ hAfter
  have hImpl0 := memRoutedExtDispatch_implementsAll E (φ.symm.mapState σ₀) hAfter'
  have hImpl1 := renameLaunchAddrs_implementsAll φ (memRoutedExtDispatchLaunch E repairedExtVariant)
    rfl rfl (memExtRingLaunch_noBumpNoTransfer (memExtK25Schema E) repairedExtVariant) hImpl0
  refine ⟨hImpl1.1, fun sched f hRun hComp => ?_⟩
  have hPost0 := hImpl1.2 sched f hRun hComp
  have hNe : ∀ p : Addr, p.region.name ≠ "send_head" →
      (φ.symm.mapConfig f).mem.cell p = f.mem.cell p := by
    intro p hp
    simp only [φ, AddrBij.mapConfig, AddrBij.mapState, AddrBij.symm, transportStateUnderMap,
      Equiv.symm_symm, sendHeadToRowMajorEquiv_of_ne_sendHead hp]
  have hNe0 : ∀ p : Addr, p.region.name ≠ "send_head" →
      (φ.symm.mapState σ₀).cell p = σ₀.cell p := by
    intro p hp
    simp only [φ, AddrBij.mapState, AddrBij.symm, transportStateUnderMap,
      Equiv.symm_symm, sendHeadToRowMajorEquiv_of_ne_sendHead hp]
  have hRecvEq : extRecvXOfState E.numRanks E.hidden f.mem =
      extRecvXOfState E.numRanks E.hidden (φ.symm.mapConfig f).mem := by
    funext d i
    simp only [extRecvXOfState]
    rw [hNe (extRecvXAddr d.val i.1 i.2.val) (by simp [extRecvXAddr])]
  have hRun0 := renameLaunchAddrs_run_bwd φ (memRoutedExtDispatchLaunch E repairedExtVariant) rfl rfl hRun
  have hComp0 : Dist.Complete (φ.symm.mapConfig f) := by
    have hEq : f = φ.mapConfig (φ.symm.mapConfig f) := by
      have := φ.symm.mapConfig_symm_eq f; simpa [AddrBij.symm] using this.symm
    rw [hEq] at hComp
    exact (renameLaunchAddrs_complete_iff φ _).mp hComp
  refine ⟨hPost0.1, by rw [hRecvEq]; exact hPost0.2.1,
    fun ch s d k hk => by rw [← hNe _ (by simp [recvSrcIdxAddr])]; exact hPost0.2.2.1 ch s d k hk,
    fun ch s d k hk j => by rw [← hNe _ (by simp [recvTopkIdxAddr])]; exact hPost0.2.2.2.1 ch s d k hk j,
    fun ch s d k hk j => by rw [← hNe _ (by simp [recvTopkWeightAddr])]; exact hPost0.2.2.2.2.1 ch s d k hk j,
    fun ch s d => by rw [← hNe _ (by simp [chRecvOffsetAddr])]; exact hPost0.2.2.2.2.2.1 ch s d,
    fun s d t => by
      have hSH := hPost0.2.2.2.2.2.2.1 s d t
      simpa [AddrBij.mapConfig, AddrBij.mapState, AddrBij.symm, transportStateUnderMap,
        Equiv.symm_symm, φ, sendHeadToRowMajorEquiv_apply_chSendHead t.isLt d.isLt] using hSH,
    fun s d => by
      have hRP := hPost0.2.2.2.2.2.2.2.1 s d
      rw [hNe _ (by simp [rankPrefixAddr]), hNe0 _ (by simp [rankPrefixAddr])] at hRP
      exact hRP,
    fun ch s d => by
      have hCP := hPost0.2.2.2.2.2.2.2.2.2.1 ch s d
      rw [hNe _ (by simp [chPrefixAddr]), hNe0 _ (by simp [chPrefixAddr])] at hCP
      exact hCP.trans (hAfter.chPrefix ch s d),
    fun s t d => by
      have hTok := hPost0.2.2.2.2.2.2.2.2.2.2.1 s t d
      rw [hNe _ (by simp [isTokenInRankAddr]), hNe0 _ (by simp [isTokenInRankAddr])] at hTok
      exact hTok.trans (hAfter.isTokenInRank s t d),
    fun p hp => by
      have hNG := hPost0.2.2.2.2.2.2.2.2.2.2.2 p hp
      have hEq1 : (φ.symm.mapConfig f).mem.cell p = f.mem.cell p := by
        cases p with | mk sp reg off =>
          cases sp with
          | global r => exact absurd rfl (hp r)
          | shared _ | fragment _ | «local» _ _ | barrier _ | tmem _ => simp [AddrBij.mapConfig, AddrBij.mapState, AddrBij.symm, transportStateUnderMap, φ, sendHeadToRowMajorEquiv]
      have hEq2 : (φ.symm.mapState σ₀).cell p = σ₀.cell p := by
        cases p with | mk sp reg off =>
          cases sp with
          | global r => exact absurd rfl (hp r)
          | shared _ | fragment _ | «local» _ _ | barrier _ | tmem _ => simp [AddrBij.mapState, AddrBij.symm, transportStateUnderMap, φ, sendHeadToRowMajorEquiv]
      rwa [hEq1, hEq2] at hNG,
    fun r t _ _ => by
      have hBS := memExtRingLaunch_preserves_barrier_signal (memExtK25Schema E) (φ.symm.mapState σ₀)
        (fun _ _ _ _ fld r' t' => by unfold memExtK25Schema extK25Schema extK25SlotAddr; dsimp only; split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr, chSlotTopkIdxAddr, chSlotTopkWeightAddr])
        (fun _ _ fld r' t' => by unfold memExtK25Schema extK25Schema extK25OutAddr; dsimp only; split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr])
        ⟨hAfter'.base.ringInit, hAfter'.chPrefix, hAfter'.isTokenInRank⟩ hRun0 hComp0 r t
      rw [hNe _ (by simp), hNe0 _ (by simp)] at hBS
      exact hBS⟩

theorem rowMajorSHDispatch_completes (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtDispatchWithChPrefix E σ₀) :
    Completes (rowMajorSHDispatchLaunch E repairedExtVariant) σ₀ :=
  renameLaunchAddrs_completes (sendHeadToRowMajorEquiv E.numRanks E.numTokens)
    (memRoutedExtDispatchLaunch E repairedExtVariant) rfl rfl
    (memExtRingLaunch_noBumpNoTransfer (memExtK25Schema E) repairedExtVariant)
    (memRoutedExtDispatch_completes E _ (afterNotifyExtDispatchWithChPrefix_symm_sh E σ₀ hAfter))

theorem rowMajorSHCachedDispatch_implementsAll (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ₀) :
    ImplementsAll (rowMajorSHCachedDispatchLaunch E repairedExtVariant) σ₀ (RowMajorSHK25Post E σ₀) := by
  let φ := sendHeadToRowMajorEquiv E.numRanks E.numTokens
  have hAfter' := afterNotifyExtCachedDispatchWithChPrefix_symm_sh E σ₀ hAfter
  have hImpl0 := memRoutedExtCachedDispatch_implementsAll E (φ.symm.mapState σ₀) hAfter'
  have hImpl1 := renameLaunchAddrs_implementsAll φ (memRoutedExtCachedDispatchLaunch E repairedExtVariant)
    rfl rfl (memExtRingLaunch_noBumpNoTransfer (memExtK26Schema E) repairedExtVariant) hImpl0
  refine ⟨hImpl1.1, fun sched f hRun hComp => ?_⟩
  have hPost0 := hImpl1.2 sched f hRun hComp
  have hNe : ∀ p : Addr, p.region.name ≠ "send_head" →
      (φ.symm.mapConfig f).mem.cell p = f.mem.cell p := by
    intro p hp
    simp only [φ, AddrBij.mapConfig, AddrBij.mapState, AddrBij.symm, transportStateUnderMap,
      Equiv.symm_symm, sendHeadToRowMajorEquiv_of_ne_sendHead hp]
  have hNe0 : ∀ p : Addr, p.region.name ≠ "send_head" →
      (φ.symm.mapState σ₀).cell p = σ₀.cell p := by
    intro p hp
    simp only [φ, AddrBij.mapState, AddrBij.symm, transportStateUnderMap,
      Equiv.symm_symm, sendHeadToRowMajorEquiv_of_ne_sendHead hp]
  have hRecvEq : extRecvXOfState E.numRanks E.hidden f.mem =
      extRecvXOfState E.numRanks E.hidden (φ.symm.mapConfig f).mem := by
    funext d i
    simp only [extRecvXOfState]
    rw [hNe (extRecvXAddr d.val i.1 i.2.val) (by simp [extRecvXAddr])]
  have hRun0 := renameLaunchAddrs_run_bwd φ (memRoutedExtCachedDispatchLaunch E repairedExtVariant) rfl rfl hRun
  have hComp0 : Dist.Complete (φ.symm.mapConfig f) := by
    have hEq : f = φ.mapConfig (φ.symm.mapConfig f) := by
      have := φ.symm.mapConfig_symm_eq f; simpa [AddrBij.symm] using this.symm
    rw [hEq] at hComp
    exact (renameLaunchAddrs_complete_iff φ _).mp hComp
  refine ⟨hPost0.1, by rw [hRecvEq]; exact hPost0.2.1,
    fun ch s d k hk => by rw [← hNe _ (by simp [recvSrcIdxAddr])]; exact hPost0.2.2.1 ch s d k hk,
    fun ch s d k hk j => by rw [← hNe _ (by simp [recvTopkIdxAddr])]; exact hPost0.2.2.2.1 ch s d k hk j,
    fun ch s d k hk j => by rw [← hNe _ (by simp [recvTopkWeightAddr])]; exact hPost0.2.2.2.2.1 ch s d k hk j,
    fun ch s d => by rw [← hNe _ (by simp [chRecvOffsetAddr])]; exact hPost0.2.2.2.2.2.1 ch s d,
    fun s d t => by
      have hSH := hPost0.2.2.2.2.2.2.1 s d t
      simpa [AddrBij.mapConfig, AddrBij.mapState, AddrBij.symm, transportStateUnderMap,
        Equiv.symm_symm, φ, sendHeadToRowMajorEquiv_apply_chSendHead t.isLt d.isLt] using hSH,
    fun s d => by
      have hRP := hPost0.2.2.2.2.2.2.2.1 s d
      rw [hNe _ (by simp [rankPrefixAddr]), hNe0 _ (by simp [rankPrefixAddr])] at hRP
      exact hRP,
    fun ch s d => by
      have hCP := hPost0.2.2.2.2.2.2.2.2.2.1 ch s d
      rw [hNe _ (by simp [chPrefixAddr]), hNe0 _ (by simp [chPrefixAddr])] at hCP
      exact hCP.trans (hAfter.chPrefix ch s d),
    fun s t d => by
      have hTok := hPost0.2.2.2.2.2.2.2.2.2.2.1 s t d
      rw [hNe _ (by simp [isTokenInRankAddr]), hNe0 _ (by simp [isTokenInRankAddr])] at hTok
      exact hTok.trans (hAfter.isTokenInRank s t d),
    fun p hp => by
      have hNG := hPost0.2.2.2.2.2.2.2.2.2.2.2 p hp
      have hEq1 : (φ.symm.mapConfig f).mem.cell p = f.mem.cell p := by
        cases p with | mk sp reg off =>
          cases sp with
          | global r => exact absurd rfl (hp r)
          | shared _ | fragment _ | «local» _ _ | barrier _ | tmem _ => simp [AddrBij.mapConfig, AddrBij.mapState, AddrBij.symm, transportStateUnderMap, φ, sendHeadToRowMajorEquiv]
      have hEq2 : (φ.symm.mapState σ₀).cell p = σ₀.cell p := by
        cases p with | mk sp reg off =>
          cases sp with
          | global r => exact absurd rfl (hp r)
          | shared _ | fragment _ | «local» _ _ | barrier _ | tmem _ => simp [AddrBij.mapState, AddrBij.symm, transportStateUnderMap, φ, sendHeadToRowMajorEquiv]
      rwa [hEq1, hEq2] at hNG,
    fun r t _ _ => by
      have hBS := memExtRingLaunch_preserves_barrier_signal (memExtK26Schema E) (φ.symm.mapState σ₀)
        (fun _ _ _ _ fld r' t' => by unfold memExtK26Schema extK26Schema extK26SlotAddr; dsimp only; split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr])
        (fun _ _ fld r' t' => by unfold memExtK26Schema extK26Schema extK26OutAddr; dsimp only; split_ifs <;> simp [extRecvXAddr, recvSrcIdxAddr])
        ⟨hAfter'.base.ringInit, hAfter'.chPrefix, hAfter'.isTokenInRank⟩ hRun0 hComp0 r t
      rw [hNe _ (by simp), hNe0 _ (by simp)] at hBS
      exact hBS⟩

theorem rowMajorSHCachedDispatch_completes (E : ExtendedDispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyExtCachedDispatchWithChPrefix E σ₀) :
    Completes (rowMajorSHCachedDispatchLaunch E repairedExtVariant) σ₀ :=
  renameLaunchAddrs_completes (sendHeadToRowMajorEquiv E.numRanks E.numTokens)
    (memRoutedExtCachedDispatchLaunch E repairedExtVariant) rfl rfl
    (memExtRingLaunch_noBumpNoTransfer (memExtK26Schema E) repairedExtVariant)
    (memRoutedExtCachedDispatch_completes E _ (afterNotifyExtCachedDispatchWithChPrefix_symm_sh E σ₀ hAfter))

/-! ### 2.3 ONE Unified Chain-Wide Row-Major Address Map (`deepepUnifiedAddrMap N C`) -/

/-- UNSIGNED. **ONE unified injective chain-wide row-major address map across all 6 stages
(K22 → K23/K24 → K25/K26 → expert → in-place K27 → K28, Interface Table `8059652563` §5 item 2):**
- `is_token_in_rank`: `Nat.pair t d ↦ t * N + d` (matches `k22RowMajorAddrMap` & `deepepChainAddrMap`)
- `channel_prefix_matrix`: `Nat.pair d c ↦ d * C + c` (matches `deepepChainAddrMap`)
- `channel_start_offset / end_offset / head_idx / tail_idx`: `Nat.pair c s ↦ c * N + s`
  (matches `deepepChainAddrMap`, `deepepCombineAddrMap`, and K24 `ctrlNat` / `K24ExtraCleared`!)
- `rank_prefix_matrix`: `s ↦ s * N + r` (matches `deepepChainAddrMap`)
- `send_head`, `x`, `recv_x`, `barrier_signal`, and all other regions: **IDENTITY** (`send_head` is
  already row-major `t * N + d` across K25, K26, expert, in-place K27, and K28!). -/
def deepepUnifiedAddrMap (N C : Nat) (p : Addr) : Addr :=
  match p.space with
  | .global r =>
    if p.region.name = "is_token_in_rank" then
      let td := Nat.unpair p.offset
      ⟨.global r, p.region, td.1 * N + td.2⟩
    else if p.region.name = "channel_prefix_matrix" then
      let dc := Nat.unpair p.offset
      ⟨.global r, p.region, dc.1 * C + dc.2⟩
    else if p.region.name = "channel_start_offset" ∨
        p.region.name = "channel_end_offset" ∨
        p.region.name = "channel_head_idx" ∨
        p.region.name = "channel_tail_idx" then
      let cs := Nat.unpair p.offset
      ⟨.global r, p.region, cs.1 * N + cs.2⟩
    else if p.region.name = "rank_prefix_matrix" then
      ⟨.global r, p.region, p.offset * N + r⟩
    else p
  | _ => p

/-- Exact left-inverse of `deepepUnifiedAddrMap N C` on `DeepepUnifiedHLayoutDom N C`. -/
def deepepUnifiedAddrMapInv (N C : Nat) (q : Addr) : Addr :=
  match q.space with
  | .global r =>
    if q.region.name = "is_token_in_rank" then
      ⟨.global r, q.region, Nat.pair (q.offset / N) (q.offset % N)⟩
    else if q.region.name = "channel_prefix_matrix" then
      ⟨.global r, q.region, Nat.pair (q.offset / C) (q.offset % C)⟩
    else if q.region.name = "channel_start_offset" ∨
        q.region.name = "channel_end_offset" ∨
        q.region.name = "channel_head_idx" ∨
        q.region.name = "channel_tail_idx" then
      ⟨.global r, q.region, Nat.pair (q.offset / N) (q.offset % N)⟩
    else if q.region.name = "rank_prefix_matrix" then
      ⟨.global r, q.region, q.offset / N⟩
    else q
  | _ => q

/-- In-bounds H-layout domain for `deepepUnifiedAddrMap N C`. -/
def DeepepUnifiedHLayoutDom (N C : Nat) (p : Addr) : Prop :=
  match p.space with
  | .global r =>
    if p.region.name = "is_token_in_rank" then (Nat.unpair p.offset).2 < N
    else if p.region.name = "channel_prefix_matrix" then (Nat.unpair p.offset).2 < C
    else if p.region.name = "channel_start_offset" ∨
        p.region.name = "channel_end_offset" ∨
        p.region.name = "channel_head_idx" ∨
        p.region.name = "channel_tail_idx" then (Nat.unpair p.offset).2 < N
    else if p.region.name = "rank_prefix_matrix" then r < N
    else True
  | _ => True

private theorem unified_div_mod {a b M : Nat} (hb : b < M) :
    (a * M + b) / M = a ∧ (a * M + b) % M = b := by
  have hM : 0 < M := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  exact ⟨by rw [Nat.mul_comm, Nat.mul_add_div hM, Nat.div_eq_of_lt hb, Nat.add_zero],
         by rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]⟩

theorem deepepUnifiedAddrMap_leftInv (N C : Nat) {p : Addr} (hp : DeepepUnifiedHLayoutDom N C p) :
    deepepUnifiedAddrMapInv N C (deepepUnifiedAddrMap N C p) = p := by
  cases p with
  | mk sp reg off =>
    cases sp with
    | shared _ | fragment _ | «local» _ _ | barrier _ | tmem _ => rfl
    | global r =>
      unfold DeepepUnifiedHLayoutDom at hp
      unfold deepepUnifiedAddrMap deepepUnifiedAddrMapInv
      dsimp only at hp ⊢
      split_ifs at hp ⊢ with h1 h2 h3 h4
      · obtain ⟨hd, hm⟩ := unified_div_mod (a := (Nat.unpair off).1) hp
        simp [h1, hd, hm, Nat.pair_unpair]
      · obtain ⟨hd, hm⟩ := unified_div_mod (a := (Nat.unpair off).1) hp
        simp [h1, h2, hd, hm, Nat.pair_unpair]
      · obtain ⟨hd, hm⟩ := unified_div_mod (a := (Nat.unpair off).1) hp
        simp [h1, h2, h3, hd, hm, Nat.pair_unpair]
      · obtain ⟨hd, _⟩ := unified_div_mod (a := off) hp
        simp [h1, h2, h3, h4, hd]
      · simp [h1, h2, h3, h4]

theorem deepepUnifiedAddrMap_inj (N C : Nat) {p₁ p₂ : Addr}
    (h1 : DeepepUnifiedHLayoutDom N C p₁) (h2 : DeepepUnifiedHLayoutDom N C p₂)
    (hEq : deepepUnifiedAddrMap N C p₁ = deepepUnifiedAddrMap N C p₂) : p₁ = p₂ := by
  have := congrArg (deepepUnifiedAddrMapInv N C) hEq
  rwa [deepepUnifiedAddrMap_leftInv N C h1, deepepUnifiedAddrMap_leftInv N C h2] at this

/-- `deepepUnifiedAddrMap` agrees identically with `k22RowMajorAddrMap` on K22's global outputs. -/
theorem deepepUnifiedAddrMap_eq_k22RowMajorAddrMap (N C : Nat) (p : Addr)
    (hGlob : ∃ r, p.space = .global r)
    (hp : p.region.name = "is_token_in_rank" ∨ p.region.name = "num_tokens_per_rank" ∨
          p.region.name = "num_tokens_per_expert") :
    deepepUnifiedAddrMap N C p = k22RowMajorAddrMap N p := by
  obtain ⟨r, hr⟩ := hGlob
  cases p with
  | mk sp reg off =>
    simp only at hr hp
    subst hr
    rcases hp with h | h | h <;> simp [deepepUnifiedAddrMap, k22RowMajorAddrMap, h]

/-- `deepepUnifiedAddrMap` agrees identically with `deepepChainAddrMap` on every non-`send_head` address. -/
theorem deepepUnifiedAddrMap_eq_chain_off_sendHead (N C : Nat) (p : Addr)
    (hp : p.region.name ≠ "send_head") :
    deepepUnifiedAddrMap N C p = deepepChainAddrMap N C p := by
  cases p with
  | mk sp reg off =>
    cases sp with
    | shared _ | fragment _ | «local» _ _ | barrier _ | tmem _ => rfl
    | global r =>
      unfold deepepUnifiedAddrMap deepepChainAddrMap
      dsimp only
      split_ifs <;> rfl

/-- `deepepUnifiedAddrMap` agrees identically with `deepepCombineAddrMap` on combine control,
`send_head`, `x`, `recv_x`, and `barrier_signal` cells! -/
theorem deepepUnifiedAddrMap_eq_combine_on_combineRegions (N C : Nat) (p : Addr)
    (hp : p.region.name = "channel_head_idx" ∨ p.region.name = "channel_tail_idx" ∨
          p.region.name = "send_head" ∨ p.region.name = "x" ∨ p.region.name = "recv_x" ∨
          p.region.name = "barrier_signal") :
    deepepUnifiedAddrMap N C p = deepepCombineAddrMap N p := by
  cases p with
  | mk sp reg off =>
    cases sp with
    | shared _ | fragment _ | «local» _ _ | barrier _ | tmem _ => rfl
    | global r =>
      dsimp only at hp
      rcases hp with h | h | h | h | h | h <;>
        simp [deepepUnifiedAddrMap, deepepCombineAddrMap, h]

/-! ## Section 3: K24 Option (a) `ctrlNat` + `K24ExtraCleared` → K26 Consumption & `barrier_signal` Carry-Over -/

/-- Exact mirror of `#2834`'s `natOfIntCell`: maps non-negative `.int` cells to `.nat` cells and
leaves all other cells unchanged. -/
def k24NatOfIntCell : MemCell → MemCell
  | ⟨.int, z⟩ => if 0 ≤ (z : Int) then .of .nat (z : Int).toNat else ⟨.int, z⟩
  | c => c

theorem k24NatOfIntCell_zero : k24NatOfIntCell (.of .int 0) = .of .nat 0 := rfl

theorem k24NatOfIntCell_nat (n : Nat) : k24NatOfIntCell (.of .nat n) = .of .nat n := rfl

/-- Exact mirror of `#2834`'s `ctrlNat N m`: applies `k24NatOfIntCell` on channel-0 hand control
words (`IsChannelCtrlAddr N`) and leaves every other cell untouched. -/
noncomputable def k24CtrlNat (N : Nat) (m : DistState) : DistState :=
  letI := Classical.propDecidable
  { m with cell := fun p => if IsChannelCtrlAddr N p then k24NatOfIntCell (m.cell p) else m.cell p }

/-- Helper returning the channel control region name for slot `0..3` (matching `#2834`'s `slotRegion`). -/
def k24CtrlSlotRegion : Fin 4 → String
  | ⟨0, _⟩ => "channel_start_offset"
  | ⟨1, _⟩ => "channel_end_offset"
  | ⟨2, _⟩ => "channel_head_idx"
  | ⟨3, _⟩ => "channel_tail_idx"

/-- Exact mirror of `#2834`'s `K24ExtraCleared C N m`: for all extra channels `0 < c < C` and
ranks `r, s < N`, all 4 channel control words at row-major `c * N + s` hold `.of .int 0`. -/
def K24ExtraClearedIntZero (C N : Nat) (m : DistState) : Prop :=
  ∀ r c s : Nat, r < N → 0 < c → c < C → s < N → ∀ slot : Fin 4,
    m.cell ⟨.global r, ⟨k24CtrlSlotRegion slot⟩, c * N + s⟩ = .of .int 0

/-- Exact mirror of `#2834`'s `K24WordInitCounting N σ`: every `barrier_signal[r, t]` holds a
`.nat` counter word. -/
def K24BarrierCounting (N : Nat) (σ : DistState) : Prop :=
  ∀ r t : Nat, r < N → t < N → ∃ n : Nat, σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n

/-- Multi-launch `barrier_signal` headroom (`8059652563` §5 item 8): every `barrier_signal[r, t]`
holds `.of .nat n` with `n + k < 2 ^ 32` so `k` subsequent notify launches stay strictly below
`2 ^ 32`. -/
def K24BarrierHeadroom (N k : Nat) (σ : DistState) : Prop :=
  ∀ r t n : Nat, r < N → t < N → σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
    n + k < 2 ^ 32

/-- Exact mirror of `#2834`'s `K24WordInitBound N σ` (`n < 2 ^ 32 - 1`). -/
def K24BarrierBound1 (N : Nat) (σ : DistState) : Prop :=
  ∀ r t n : Nat, r < N → t < N → σ.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
    n < 2 ^ 32 - 1

theorem k24BarrierHeadroom_one_iff (N : Nat) (σ : DistState) :
    K24BarrierHeadroom N 1 σ ↔ K24BarrierBound1 N σ := by
  constructor <;> intro h r t n hr ht hc <;> have := h r t n hr ht hc <;> omega

theorem k24BarrierHeadroom_mono {N k₁ k₂ : Nat} (hle : k₁ ≤ k₂) {σ : DistState}
    (h : K24BarrierHeadroom N k₂ σ) : K24BarrierHeadroom N k₁ σ :=
  fun r t n hr ht hc => by have := h r t n hr ht hc; omega

/-- Helper predicate for the 4 channel control region names. -/
def isCtrlRegionName (name : String) : Bool :=
  name == "channel_start_offset" || name == "channel_end_offset" ||
  name == "channel_head_idx" || name == "channel_tail_idx"

/-- UNSIGNED. **Multi-channel `ctrlNat` + unified-map pullback (`k24CtrlToExtState N C m`):**
pulls back G-layout memory `m` along `deepepUnifiedAddrMap N C` and applies `k24NatOfIntCell`
on all 4 channel control regions (`0 ≤ c < C`). On channel 0 (`c = 0`), this agrees identically
with `#2834`'s `ctrlNat N m`; on channels `0 < c < C`, it converts `K24ExtraCleared`'s `.of .int 0`
at `c * N + s` to `.of .nat 0` at `Nat.pair c s`. -/
def k24CtrlToExtState (N C : Nat) (m : DistState) : DistState where
  numRanks := m.numRanks
  cell p :=
    let q := deepepUnifiedAddrMap N C p
    if isCtrlRegionName p.region.name then k24NatOfIntCell (m.cell q) else m.cell q
  context := m.context

/-- Helper returning the H-layout multi-channel control address for `(s, d, c, slot)`. -/
def k24ExtCtrlAddr (s d c : Nat) : Fin 4 → Addr
  | ⟨0, _⟩ => chStartOff c s d
  | ⟨1, _⟩ => chEndOff c s d
  | ⟨2, _⟩ => chHeadAddr c s d
  | ⟨3, _⟩ => chTailAddr c s d

theorem k24CtrlToExtState_ch0_eq_ctrlNat (N C : Nat) (m : DistState) (s d : Fin N) (slot : Fin 4) :
    (k24CtrlToExtState N C m).cell (k24ExtCtrlAddr s.val d.val 0 slot) =
    (k24CtrlNat N m).cell (ctrlAddr s.val d.val slot) := by
  fin_cases slot
  · have hIs : IsChannelCtrlAddr N ⟨.global d.val, "channel_start_offset", s.val⟩ := ⟨s, d, ⟨0, by decide⟩, rfl⟩
    simp [k24CtrlToExtState, k24CtrlNat, k24ExtCtrlAddr, ctrlAddr, chStartOff, startOff,
      deepepUnifiedAddrMap, isCtrlRegionName, hIs]
  · have hIs : IsChannelCtrlAddr N ⟨.global d.val, "channel_end_offset", s.val⟩ := ⟨s, d, ⟨1, by decide⟩, rfl⟩
    simp [k24CtrlToExtState, k24CtrlNat, k24ExtCtrlAddr, ctrlAddr, chEndOff, endOff,
      deepepUnifiedAddrMap, isCtrlRegionName, hIs]
  · have hIs : IsChannelCtrlAddr N ⟨.global d.val, "channel_head_idx", s.val⟩ := ⟨s, d, ⟨2, by decide⟩, rfl⟩
    simp [k24CtrlToExtState, k24CtrlNat, k24ExtCtrlAddr, ctrlAddr, chHeadAddr, headAddr,
      deepepUnifiedAddrMap, isCtrlRegionName, hIs]
  · have hIs : IsChannelCtrlAddr N ⟨.global d.val, "channel_tail_idx", s.val⟩ := ⟨s, d, ⟨3, by decide⟩, rfl⟩
    simp [k24CtrlToExtState, k24CtrlNat, k24ExtCtrlAddr, ctrlAddr, chTailAddr, tailAddr,
      deepepUnifiedAddrMap, isCtrlRegionName, hIs]

/-- UNSIGNED. **Named K24 Option (a) Wrapper Postcondition Contract (`K24WrapPostContract`):**
captures `#2834`'s `k24_wrap_claim` postcondition (`AfterNotifyCachedDispatchFrame N σ (k24CtrlNat N m) ∧
K24ExtraClearedIntZero C N m`) plus `barrier_signal` `+1` carry-over (`genK24P_word_value`) and
preservation of cached K23/K22 metadata (`channel_prefix_matrix`, `is_token_in_rank`, `rank_prefix_matrix`,
`recv_topk_*`) in G-layout (`deepepUnifiedAddrMap N C`). -/
structure K24WrapPostContract (C N : Nat) (σ_pre m_post : DistState) : Prop where
  frameCtrlNat : AfterNotifyCachedDispatchFrame N σ_pre (k24CtrlNat N m_post)
  extraCleared : K24ExtraClearedIntZero C N m_post
  barrierStep : ∀ r t n : Nat, r < N → t < N →
    σ_pre.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
    m_post.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1)
  preserveMeta : ∀ p : Addr,
    (p.region.name = "channel_prefix_matrix" ∨ p.region.name = "is_token_in_rank" ∨
     p.region.name = "rank_prefix_matrix" ∨ p.region.name = "recv_topk_idx" ∨
     p.region.name = "recv_topk_weights" ∨ p.region.name = "shared_channel_tail_idx" ∨
     p.region.name = "warp_channel_head_idx" ∨ p.region.name = "warp_retired") →
    m_post.cell p = σ_pre.cell p

/-- Cached G-layout metadata precondition required on `σ_pre` before K24 runs. -/
structure CachedExtMetadataG (E : ExtendedDispatchParams) (σ_G : DistState) : Prop where
  rankPrefix : ∀ s d : Fin E.numRanks,
    σ_G.cell (deepepUnifiedAddrMap E.numRanks E.numChannels (rankPrefixAddr s.val d.val)) =
      .of .nat (E.toDispatchParams.endOffset s d)
  cachedRecvTopkIdx : ∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
      σ_G.cell (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
        .of .int (E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k hk) d j)
  cachedRecvTopkWeight : ∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    ∀ k (hk : k < E.chRouteLen ch s d) (j : Fin E.topK),
      σ_G.cell (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val) =
        MemCell.real (E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k hk) d j)
  chPrefix : ∀ ch : Fin E.numChannels, ∀ s d : Fin E.numRanks,
    σ_G.cell (deepepUnifiedAddrMap E.numRanks E.numChannels (chPrefixAddr s.val d.val ch.val)) =
      .of .nat (E.chEndOffset ch s d)
  isTokenInRank : ∀ s : Fin E.numRanks, ∀ t : Fin E.numTokens, ∀ d : Fin E.numRanks,
    σ_G.cell (deepepUnifiedAddrMap E.numRanks E.numChannels (isTokenInRankAddr s.val t.val d.val)) =
      .of .bool (E.toDispatchParams.tokenToRank s t d)

/-- UNSIGNED (`8059652563` §5 item 8). K24's `+1` step on `barrier_signal` preserves
`K24BarrierCounting` and decrements headroom `k + 1 → k`! -/
theorem k24WrapPost_barrier_carry {C N k : Nat} {σ_pre m_post : DistState}
    (hK24 : K24WrapPostContract C N σ_pre m_post)
    (hCnt : K24BarrierCounting N σ_pre) (hHead : K24BarrierHeadroom N (k + 1) σ_pre) :
    K24BarrierCounting N m_post ∧ K24BarrierHeadroom N k m_post := by
  refine ⟨fun r t hr ht => ?_, fun r t n hr ht hc => ?_⟩
  · obtain ⟨n, hn⟩ := hCnt r t hr ht
    exact ⟨n + 1, hK24.barrierStep r t n hr ht hn⟩
  · obtain ⟨n₀, hn₀⟩ := hCnt r t hr ht
    have hPost := hK24.barrierStep r t n₀ hr ht hn₀
    rw [hPost] at hc
    have hEq : n₀ + 1 = n := by
      have := Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using congrArg (fun c => c.readAs .nat) hc)
      exact this
    have hB := hHead r t n₀ hr ht hn₀
    omega

/-- UNSIGNED (`8059652563` §5 items 1 & 3, K24 option (a)). **K24 `ctrlNat` + `K24ExtraCleared`
discharges multi-channel memory-routed K26 entry `AfterNotifyExtCachedDispatchWithChPrefix`:**
for ANY `E` and ANY post-K24 memory `m_post` satisfying `K24WrapPostContract E.numChannels E.numRanks σ_pre m_post`
over cached metadata `CachedExtMetadataG E σ_pre`, the pulled-back state
`k24CtrlToExtState E.numRanks E.numChannels m_post` (which reads channel 0 strictly through
`k24CtrlNat` and channels `0 < c < C` via `K24ExtraClearedIntZero`) satisfies
`AfterNotifyExtCachedDispatchWithChPrefix E`! -/
theorem k24WrapPost_discharges_afterNotifyExtCachedDispatchWithChPrefix
    (E : ExtendedDispatchParams) {σ_pre m_post : DistState}
    (hMeta : CachedExtMetadataG E σ_pre)
    (hK24 : K24WrapPostContract E.numChannels E.numRanks σ_pre m_post) :
    AfterNotifyExtCachedDispatchWithChPrefix E (k24CtrlToExtState E.numRanks E.numChannels m_post) := by
  have hNum : m_post.numRanks = E.numRanks := hK24.frameCtrlNat.1
  have hRing0 := hK24.frameCtrlNat.2.1
  have hCtrlCell : ∀ (slot : Fin 4) (c : Fin E.numChannels) (s d : Fin E.numRanks),
      k24NatOfIntCell (m_post.cell ⟨.global d.val, ⟨k24CtrlSlotRegion slot⟩, c.val * E.numRanks + s.val⟩) =
        .of .nat 0 := by
    intro slot c s d
    by_cases hc0 : c.val = 0
    · have hIs : IsChannelCtrlAddr E.numRanks (ctrlAddr s.val d.val slot) := ⟨s, d, slot, rfl⟩
      have hOn : (k24CtrlNat E.numRanks m_post).cell (ctrlAddr s.val d.val slot) =
          k24NatOfIntCell (m_post.cell (ctrlAddr s.val d.val slot)) := by
        simp [k24CtrlNat, hIs]
      rw [hc0, Nat.zero_mul, Nat.zero_add]
      fin_cases slot
      · simpa [ctrlAddr, startOff, k24CtrlSlotRegion] using hOn.symm.trans (hRing0 s d).1
      · simpa [ctrlAddr, endOff, k24CtrlSlotRegion] using hOn.symm.trans (hRing0 s d).2.1
      · simpa [ctrlAddr, headAddr, k24CtrlSlotRegion] using hOn.symm.trans (hRing0 s d).2.2.1
      · simpa [ctrlAddr, tailAddr, k24CtrlSlotRegion] using hOn.symm.trans (hRing0 s d).2.2.2
    · have hcPos : 0 < c.val := Nat.pos_of_ne_zero hc0
      rw [hK24.extraCleared d.val c.val s.val d.isLt hcPos c.isLt s.isLt slot]
      rfl
  refine ⟨⟨hNum,
    ⟨fun c s d => by
      simpa [k24CtrlToExtState, chStartOff, deepepUnifiedAddrMap, isCtrlRegionName, k24CtrlSlotRegion]
        using hCtrlCell ⟨0, by decide⟩ c s d,
     fun c s d => by
      simpa [k24CtrlToExtState, chEndOff, deepepUnifiedAddrMap, isCtrlRegionName, k24CtrlSlotRegion]
        using hCtrlCell ⟨1, by decide⟩ c s d,
     fun c s d => by
      simpa [k24CtrlToExtState, chTailAddr, deepepUnifiedAddrMap, isCtrlRegionName, k24CtrlSlotRegion]
        using hCtrlCell ⟨3, by decide⟩ c s d,
     fun c s d => by
      simpa [k24CtrlToExtState, chHeadAddr, deepepUnifiedAddrMap, isCtrlRegionName, k24CtrlSlotRegion]
        using hCtrlCell ⟨2, by decide⟩ c s d,
     fun s d => by
      have hPres := hK24.preserveMeta (deepepUnifiedAddrMap E.numRanks E.numChannels (rankPrefixAddr s.val d.val))
        (by simp [deepepUnifiedAddrMap, rankPrefixAddr])
      simpa [k24CtrlToExtState, rankPrefixAddr, isCtrlRegionName] using hPres.trans (hMeta.rankPrefix s d)⟩,
    fun ch s d k hk j => by
      have hPres := hK24.preserveMeta (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val)
        (by simp [recvTopkIdxAddr])
      simpa [k24CtrlToExtState, deepepUnifiedAddrMap, recvTopkIdxAddr, isCtrlRegionName] using
        hPres.trans (hMeta.cachedRecvTopkIdx ch s d k hk j),
    fun ch s d k hk j => by
      have hPres := hK24.preserveMeta (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k) j.val)
        (by simp [recvTopkWeightAddr])
      simpa [k24CtrlToExtState, deepepUnifiedAddrMap, recvTopkWeightAddr, isCtrlRegionName] using
        hPres.trans (hMeta.cachedRecvTopkWeight ch s d k hk j)⟩,
    fun ch s d => by
      have hPres := hK24.preserveMeta (deepepUnifiedAddrMap E.numRanks E.numChannels (chPrefixAddr s.val d.val ch.val))
        (by simp [deepepUnifiedAddrMap, chPrefixAddr])
      simpa [k24CtrlToExtState, chPrefixAddr, isCtrlRegionName] using hPres.trans (hMeta.chPrefix ch s d),
    fun s t d => by
      have hPres := hK24.preserveMeta (deepepUnifiedAddrMap E.numRanks E.numChannels (isTokenInRankAddr s.val t.val d.val))
        (by simp [deepepUnifiedAddrMap, isTokenInRankAddr])
      simpa [k24CtrlToExtState, isTokenInRankAddr, isCtrlRegionName] using hPres.trans (hMeta.isTokenInRank s t d)⟩

/-- UNSIGNED (`8059652563` §5 item 1). **K24 `ctrlNat` → Row-Major-`send_head` K26 Composition:**
any post-K24 state `m_post` satisfying `K24WrapPostContract` directly feeds
`rowMajorSHCachedDispatchLaunch E` with `ImplementsAll`, `Completes`, and preserved `barrier_signal`
headroom! -/
theorem k24WrapPost_runs_rowMajorSHCachedDispatch (E : ExtendedDispatchParams) {k : Nat}
    {σ_pre m_post : DistState}
    (hMeta : CachedExtMetadataG E σ_pre)
    (hK24 : K24WrapPostContract E.numChannels E.numRanks σ_pre m_post)
    (hCnt : K24BarrierCounting E.numRanks σ_pre) (hHead : K24BarrierHeadroom E.numRanks (k + 1) σ_pre) :
    let σ_k26 := k24CtrlToExtState E.numRanks E.numChannels m_post
    ImplementsAll (rowMajorSHCachedDispatchLaunch E repairedExtVariant) σ_k26 (RowMajorSHK25Post E σ_k26) ∧
    Completes (rowMajorSHCachedDispatchLaunch E repairedExtVariant) σ_k26 ∧
    K24BarrierCounting E.numRanks σ_k26 ∧ K24BarrierHeadroom E.numRanks k σ_k26 := by
  intro σ_k26
  have hAfter := k24WrapPost_discharges_afterNotifyExtCachedDispatchWithChPrefix E hMeta hK24
  obtain ⟨hCnt', hHead'⟩ := k24WrapPost_barrier_carry hK24 hCnt hHead
  have hBSMatch : ∀ r t, σ_k26.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ =
      m_post.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := fun r t => by
    simp [σ_k26, k24CtrlToExtState, deepepUnifiedAddrMap, isCtrlRegionName]
  refine ⟨rowMajorSHCachedDispatch_implementsAll E σ_k26 hAfter,
    rowMajorSHCachedDispatch_completes E σ_k26 hAfter,
    fun r t hr ht => by simpa [hBSMatch] using hCnt' r t hr ht,
    fun r t n hr ht hc => hHead' r t n hr ht (by simpa [hBSMatch] using hc)⟩

/-! ### 3.1 Single-Change Negative Controls for K24 `ctrlNat`, `K24ExtraCleared`, and `barrier_signal` Headroom -/

/-- UNSIGNED (Single-change negative control 1). Omitting `ctrlNat` (feeding raw `.of .int 0` on
channel-0 control words directly into `.nat`-expecting `AfterNotifyExtCachedDispatchWithChPrefix`)
refutes `AfterNotifyExtCachedDispatchWithChPrefix` AND causes `readAs .nat = none`! -/
theorem neg_k26_raw_int32_ctrl_without_ctrlNat (E : ExtendedDispatchParams) (hN : 0 < E.numRanks) (σ : DistState)
    (hRaw : σ.cell (chStartOff 0 0 0) = .of .int 0) :
    ¬ AfterNotifyExtCachedDispatchWithChPrefix E σ ∧
    (σ.cell (chStartOff 0 0 0)).readAs .nat = none := by
  refine ⟨fun hAfter => ?_, by rw [hRaw]; rfl⟩
  have hZero := hAfter.base.ringInit.startOffZero ⟨0, E.hChannels⟩ ⟨0, hN⟩ ⟨0, hN⟩
  rw [hRaw] at hZero
  have hTag := congrArg Sigma.fst hZero
  simp [MemCell.of] at hTag

/-- UNSIGNED (Single-change negative control 2). Omitting `K24ExtraCleared` on channel 1
(leaving channel-1 `channel_head_idx` at dirty `.of .int 7` when `2 ≤ E.numChannels`) refutes
`AfterNotifyExtCachedDispatchWithChPrefix` even AFTER applying `k24CtrlToExtState`! -/
theorem neg_k24_missing_extraCleared_ch1 (E : ExtendedDispatchParams) (hN : 0 < E.numRanks) (hC2 : 2 ≤ E.numChannels)
    (m_post : DistState)
    (hDirty : m_post.cell ⟨.global 0, ⟨"channel_head_idx"⟩, E.numRanks⟩ = .of .int 7) :
    ¬ AfterNotifyExtCachedDispatchWithChPrefix E (k24CtrlToExtState E.numRanks E.numChannels m_post) := by
  intro hAfter
  have hZero := hAfter.base.ringInit.headZero
    ⟨1, by change 1 < E.numChannels; omega⟩ ⟨0, hN⟩ ⟨0, hN⟩
  simp [k24CtrlToExtState, chHeadAddr, deepepUnifiedAddrMap, isCtrlRegionName, hDirty, k24NatOfIntCell] at hZero
  have hVal := congrArg (fun c => c.readAs .nat) hZero
  simp [MemCell.readAs, MemCell.of] at hVal

/-- UNSIGNED (Single-change negative control 3). Exhausted `barrier_signal` headroom: starting
`barrier_signal[0, 0]` at `2 ^ 32 - 1` violates `K24BarrierBound1` (`K24WordInitBound`) and
`K24BarrierHeadroom N 1`! -/
theorem neg_barrier_signal_exhausted_headroom {N : Nat} (hN : 0 < N) (σ : DistState)
    (hFull : σ.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .nat (2 ^ 32 - 1)) :
    ¬ K24BarrierBound1 N σ ∧ ¬ K24BarrierHeadroom N 1 σ := by
  refine ⟨fun hB => ?_, fun hH => ?_⟩
  · have := hB 0 0 (2 ^ 32 - 1) hN hN hFull; omega
  · have := hH 0 0 (2 ^ 32 - 1) hN hN hFull; omega

/-! ### 3.2 Zero-Binder Concrete Witness for G4 & K24 `ctrlNat` Negative Controls -/

/-- UNSIGNED. Zero-binder concrete witness certifying:
1. `#2954` follow-up G4: both `crossRankSingleLaunch 0` and `crossRankSingleLaunch 1` are `DRF`
   alone, rank 1 violates `RankLocalLaunch 1`, and `multiRankDisjointLaunch 2` is NOT `DRF`;
2. `deepepUnifiedAddrMap` agrees with `k22RowMajorAddrMap` on K22 outputs and `deepepCombineAddrMap`
   on combine regions and is left-invertible on `DeepepUnifiedHLayoutDom`;
3. Exhausted `barrier_signal` headroom control at `N = 2`. -/
theorem deepep_g4_and_k24_ctrlNat_controls_witness :
    DRF (crossRankSingleLaunch ⟨0, by decide⟩) Protocol.Examples.exampleState ∧
    DRF (crossRankSingleLaunch ⟨1, by decide⟩) Protocol.Examples.exampleState ∧
    ¬ RankLocalLaunch 1 (crossRankSingleLaunch ⟨1, by decide⟩) ∧
    ¬ DRF (multiRankDisjointLaunch 2 crossRankSingleLaunch crossRankStoreFamily_compat) Protocol.Examples.exampleState ∧
    (∀ p, DeepepUnifiedHLayoutDom 2 2 p → deepepUnifiedAddrMapInv 2 2 (deepepUnifiedAddrMap 2 2 p) = p) ∧
    ¬ K24BarrierBound1 2 (Protocol.Examples.exampleState.putCell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ (.of .nat (2 ^ 32 - 1))) :=
  ⟨crossRankSingleLaunch_drf ⟨0, by decide⟩ Protocol.Examples.exampleState,
   crossRankSingleLaunch_drf ⟨1, by decide⟩ Protocol.Examples.exampleState,
   crossRankSingleLaunch_rank1_not_rankLocal,
   neg_multiRankDisjointLaunch_crossRankStore_not_drf Protocol.Examples.exampleState,
   fun _ hp => deepepUnifiedAddrMap_leftInv 2 2 hp,
   (neg_barrier_signal_exhausted_headroom (N := 2) (by decide) _ (by simp [DistState.putCell])).1⟩

end VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport

#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.crossRankSingleLaunch_drf
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.crossRankSingleLaunch_rank1_not_rankLocal
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.neg_multiRankDisjointLaunch_crossRankStore_not_drf
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.renameLaunchAddrs_implementsAll
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.renameLaunchAddrs_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.rowMajorSHDispatch_implementsAll
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.rowMajorSHCachedDispatch_implementsAll
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.deepepUnifiedAddrMap_leftInv
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.k24WrapPost_discharges_afterNotifyExtCachedDispatchWithChPrefix
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.k24WrapPost_runs_rowMajorSHCachedDispatch
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.neg_k26_raw_int32_ctrl_without_ctrlNat
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.neg_k24_missing_extraCleared_ch1
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.neg_barrier_signal_exhausted_headroom
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.deepep_g4_and_k24_ctrlNat_controls_witness

#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.neg_multiRankDisjointLaunch_crossRankStore_not_drf
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.k24WrapPost_runs_rowMajorSHCachedDispatch
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport.deepep_g4_and_k24_ctrlNat_controls_witness
