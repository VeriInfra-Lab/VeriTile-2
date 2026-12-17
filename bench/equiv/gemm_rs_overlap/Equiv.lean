import bench.equiv.gemm_rs_overlap.Sequential
import bench.dist.tutorials.T08.Correct
import VeriTile.Equiv.Judgment

/-!
# Multi-Rank All-Schedules Equivalence: Overlapped T08 GEMM+RS ≡ Non-Overlapped GEMM then RS (`#256`, V3.8)

Proves that the repaired single-node `N = 4` overlapped T08 GEMM+RS launch
(`RingHandoff.launch w (gemmVals A B)`) and the non-overlapped `GEMM` then
`reduce-scatter` launch (`seqLaunch w (gemmVals A B)`) on the exact same signed
T08 shape and initial state (`ClearedRingFlags init ∧ RingK21Env init`):
1. Are both `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, and `Completes`.
2. Satisfy `DistEquiv` for every output-and-frame observer (and in particular
   `observeOutputs`), and agree cell-for-cell on all 8 S3 `bf16` output cells
   `outAddr r q` and every untouched cell outside `WrittenByRing` across **every**
   pair of complete schedules of both launches, matching signed S7
   `gemmReduceScatter`.
3. Agree on column 0 on all 4 ranks with `T08.Overlap.consumer_gemm_reduce_scatter`
   (`T08.Overlap.tree`, `T08.Overlap.lhs`, `T08.Overlap.rhs`).
4. Genuinely differ in overlap behavior: `overlapped_allows_early_stage0` exhibits
   a reachable prefix of `RingHandoff.launch` where `ring 0` initiates and delivers
   stage 0 while segments `1, 2, 3` still have counter `0`, contrasting with
   `seq_non_overlap`.

All headline theorems pass `#axiomsClean` with `Trust assumptions: none` and
zero `CountingEdge` constructions.
-/

namespace VeriTile.Bench.Equiv.GemmRsOverlap

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff
open scoped BigOperators

noncomputable section

/-! ## Helper lemmas for `AllowedOcc` and `ReadsFrom` transport -/

private theorem prodSet_unique_in_seq {w vals init cSeq sw}
    (sim : SimAt w vals init cSeq sw) {r s : Fin 4} {q1 q2 : Bool} {k1 k2 : Nat}
    (h1 : cSeq.history[k1]? = some (.issued (prod r s q1) (prodSetEmit r s q1)))
    (h2 : cSeq.history[k2]? = some (.issued (prod r s q2) (prodSetEmit r s q2))) :
    k1 = k2 := by
  have toOvl : ∀ {k q}, cSeq.history[k]? = some (.issued (prod r s q) (prodSetEmit r s q)) →
      ∃ i', i' < sw.cOvl.history.length ∧ sw.idxMap i' = k ∧
        sw.cOvl.history[i']? = some (.issued (prod r s q) (prodSetEmit r s q)) := by
    intro k q hk
    rcases sim.seqHistSurj k _ hk with ⟨i', hi', _, hmap⟩ | ⟨r', hseg | ⟨k', hw⟩⟩
    · have hi'S : sw.cOvl.history[i']? = some sw.cOvl.history[i'] := List.getElem?_eq_getElem hi'
      have hocc := sim.mapOcc i' hi' _ hi'S
      rw [hmap, hk] at hocc
      have hrem := Option.some.inj hocc
      cases hco : sw.cOvl.history[i'] with
      | issued a0 e0 =>
        rw [hco] at hrem; simp only [remapOcc] at hrem
        rw [← hrem] at hco; rw [hco] at hi'S
        exact ⟨i', hi', hmap, hi'S⟩
      | segment _ _ _ => rw [hco] at hrem; cases hrem
      | delivered _ _ _ => rw [hco] at hrem; cases hrem
    · cases hseg
    · simp only [Occurrence.issued.injEq] at hw; exact (prod_ne_ring r s r' q hw.1).elim
  obtain ⟨i1, _, hm1, ho1⟩ := toOvl h1
  obtain ⟨i2, _, hm2, ho2⟩ := toOvl h2
  have heq := (sim.invOvl.uniqPubSetEq i1 i2 r s q1 q2 ho1 ho2).1
  rw [← hm1, ← hm2, heq]

private theorem deliv_unique_in_seq {w vals init cSeq sw}
    (sim : SimAt w vals init cSeq sw) {r : Fin 4} {h : Fin 3} {s1 s2 k1 k2 : Nat}
    (h1 : cSeq.history[k1]? = some (.delivered (ring r) (ringTransfer r h) s1))
    (h2 : cSeq.history[k2]? = some (.delivered (ring r) (ringTransfer r h) s2)) :
    k1 = k2 := by
  have toOvl : ∀ {k sI}, cSeq.history[k]? = some (.delivered (ring r) (ringTransfer r h) sI) →
      ∃ i' sI', i' < sw.cOvl.history.length ∧ sw.idxMap i' = k ∧
        sw.cOvl.history[i']? = some (.delivered (ring r) (ringTransfer r h) sI') := by
    intro k sI hk
    rcases sim.seqHistSurj k _ hk with ⟨i', hi', _, hmap⟩ | ⟨r', hseg | ⟨k', hw⟩⟩
    · have hi'S : sw.cOvl.history[i']? = some sw.cOvl.history[i'] := List.getElem?_eq_getElem hi'
      have hocc := sim.mapOcc i' hi' _ hi'S
      rw [hmap, hk] at hocc
      have hrem := Option.some.inj hocc
      cases hco : sw.cOvl.history[i'] with
      | delivered a0 t0 s0 =>
        rw [hco] at hrem; simp only [remapOcc, Occurrence.delivered.injEq] at hrem
        obtain ⟨rfl, rfl, _⟩ := hrem
        rw [hco] at hi'S
        exact ⟨i', s0, hi', hmap, hi'S⟩
      | segment _ _ _ => rw [hco] at hrem; cases hrem
      | issued _ _ => rw [hco] at hrem; cases hrem
    · cases hseg
    · cases hw
  obtain ⟨i1, s1', _, hm1, ho1⟩ := toOvl h1
  obtain ⟨i2, s2', _, hm2, ho2⟩ := toOvl h2
  have hd1 := sim.invOvl.uniqDeliv i1 s1' r h ho1
  have hd2 := sim.invOvl.uniqDeliv i2 s2' r h ho2
  rw [hd1] at hd2
  injection hd2 with _ hiEq
  rw [← hm1, ← hm2, hiEq]

private theorem ringTransfer_complete_accesses {r : Fin 4} {h : Fin 3} {ak p m}
    (hm : (ak, p, m) ∈ (Event.complete (ringTransfer r h)).accesses) :
    (ak = .store ∧ m = .plain ∧ ∃ q : Bool, p = redAddr (toRank r) (segOf r ⟨h.val, by omega⟩) q) ∨
    (ak = .load ∧ m = .plain ∧ ∃ q : Bool,
      (h.val = 0 ∧ p = inAddr r (segOf r ⟨h.val, by omega⟩) q) ∨
      (h.val ≠ 0 ∧ p = redAddr r (segOf r ⟨h.val, by omega⟩) q)) ∨
    (ak = .store ∧ p = redFlagAddr (toRank r) (segOf r ⟨h.val, by omega⟩) ∧ m = .shmem .release) := by
  simp only [Event.accesses, ringTransfer, ↓reduceIte, Option.map_some, Option.getD_some,
    Bump.accesses, SignalOp.kind, List.mem_append, List.mem_map, List.mem_singleton, Prod.mk.injEq] at hm
  rcases hm with (⟨a, ha, rfl, rfl, rfl⟩ | ⟨a, ha, rfl, rfl, rfl⟩) | h1
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · exact Or.inl ⟨rfl, rfl, Bool.false, rfl⟩
    · exact Or.inl ⟨rfl, rfl, Bool.true, rfl⟩
  · by_cases hz : h.val = 0
    · rw [if_pos hz] at ha; simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl
      · exact Or.inr (Or.inl ⟨rfl, rfl, Bool.false, Or.inl ⟨hz, rfl⟩⟩)
      · exact Or.inr (Or.inl ⟨rfl, rfl, Bool.true, Or.inl ⟨hz, rfl⟩⟩)
    · rw [if_neg hz] at ha; simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl
      · exact Or.inr (Or.inl ⟨rfl, rfl, Bool.false, Or.inr ⟨hz, rfl⟩⟩)
      · exact Or.inr (Or.inl ⟨rfl, rfl, Bool.true, Or.inr ⟨hz, rfl⟩⟩)
  · exact Or.inr (Or.inr h1)

private theorem allowed_extendsRelease_cnt (r s : Fin 4) {occ : Occurrence} (h : AllowedOcc occ) :
    occ.extendsRelease (.word (cntAddr r s)) := by
  intro k m hacc hw
  rcases h with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
    ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ | ⟨r', h', sI, rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    exact (inAddr_ne_cntAddr r' s' r s q' hacc.symm).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc
    exact ⟨rfl, .gpu, .acqRel, rfl⟩
  · simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    exact (cntAddr_ne_inFlagAddr r s r' s' hacc.2.1).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    split_ifs at hacc
    · rcases hacc with h0 | h0 <;> exact (outAddr_ne_cntAddr r' r s _ h0.symm).elim
    · rcases hacc with h0 | h0 <;> exact (redAddr_ne_cntAddr r' _ r s _ h0.symm).elim
  · simp [Occurrence.access, waitInEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, waitRedEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, putEmit, ringTransfer, Event.accesses] at hacc
  · rcases ringTransfer_complete_accesses hacc with ⟨_, _, q, hEq⟩ | ⟨rfl, _, _⟩ | ⟨_, hEq, _⟩
    · exact (redAddr_ne_cntAddr _ _ r s q hEq.symm).elim
    · cases hw
    · exact (cntAddr_ne_redFlagAddr r s _ _ hEq).elim

private theorem allowed_writes_inFlag {r s : Fin 4} {occ : Occurrence} (h : AllowedOcc occ)
    {k m} (hacc : occ.access (inFlagAddr r s) k m) (hw : k.writes = Bool.true) :
    ∃ q, occ = .issued (prod r s q) (prodSetEmit r s q) := by
  rcases h with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
    ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ | ⟨r', h', sI, rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    exact (inAddr_ne_inFlagAddr r' s' r s q' hacc.symm).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    exact (cntAddr_ne_inFlagAddr r' s' r s hacc.2.1.symm).elim
  · simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl⟩ := inFlagAddr_inj hacc.2.1
    exact ⟨q', rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    split_ifs at hacc
    · rcases hacc with h0 | h0 <;> exact (outAddr_ne_inFlagAddr r' r s _ h0.symm).elim
    · rcases hacc with h0 | h0 <;> exact (redAddr_ne_inFlagAddr r' _ r s _ h0.symm).elim
  · simp [Occurrence.access, waitInEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, waitRedEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, putEmit, ringTransfer, Event.accesses] at hacc
  · rcases ringTransfer_complete_accesses hacc with ⟨_, _, q, hEq⟩ | ⟨rfl, _, _⟩ | ⟨_, hEq, _⟩
    · exact (redAddr_ne_inFlagAddr _ _ r s q hEq.symm).elim
    · cases hw
    · exact (inFlagAddr_ne_redFlagAddr r s _ _ hEq).elim

private theorem allowed_writes_redFlag {r s : Fin 4} {occ : Occurrence} (h : AllowedOcc occ)
    {k m} (hacc : occ.access (redFlagAddr r s) k m) (hw : k.writes = Bool.true) :
    ∃ (h' : Fin 3) (sI : Nat), segOf (fromRank r) ⟨h'.val, by omega⟩ = s ∧
      occ = .delivered (ring (fromRank r)) (ringTransfer (fromRank r) h') sI := by
  rcases h with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
    ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ | ⟨r', h', sI, rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    exact (inAddr_ne_redFlagAddr r' s' r s q' hacc.symm).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    exact (cntAddr_ne_redFlagAddr r' s' r s hacc.2.1.symm).elim
  · simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    exact (inFlagAddr_ne_redFlagAddr r' s' r s hacc.2.1.symm).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    split_ifs at hacc
    · rcases hacc with h0 | h0 <;> exact (outAddr_ne_redFlagAddr r' r s _ h0.symm).elim
    · rcases hacc with h0 | h0 <;> exact (redAddr_ne_redFlagAddr r' _ r s _ h0.symm).elim
  · simp [Occurrence.access, waitInEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, waitRedEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, putEmit, ringTransfer, Event.accesses] at hacc
  · rcases ringTransfer_complete_accesses hacc with ⟨_, _, q, hEq⟩ | ⟨rfl, _, _⟩ | ⟨_, hEq, _⟩
    · exact (redAddr_ne_redFlagAddr _ _ r s q hEq.symm).elim
    · cases hw
    · obtain ⟨hrEq, hsEq⟩ := redFlagAddr_inj hEq
      have hr' : r' = fromRank r := by rw [← fromRank_toRank r', ← hrEq]
      subst hr'
      exact ⟨h', sI, hsEq.symm, rfl⟩

/-! ## Happens-before transport from `RingHandoff.launch` to `seqLaunch` -/

private theorem no_round_in_ovl {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw)
    {p i j} : ¬ RoundEdge (RingHandoff.launch w vals) sw.cOvl.history p i j := by
  rintro ⟨c, _, _, _, _, _, _, _, hros, _⟩
  simp [RingHandoff.launch] at hros

private theorem no_counting_in_ovl {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw)
    {p i j} : ¬ CountingEdge (RingHandoff.launch w vals) sw.cOvl.history p i j := by
  rintro ⟨a, ev, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩
  obtain ⟨x, hx, hEv⟩ := Option.bind_eq_some_iff.mp hsrc
  rcases sim.invOvl.histAllowed i x hx with
    ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, rfl⟩ |
    ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
  all_goals simp [Occurrence.event?, prodRmwEmit, prodSetEmit, waitInEmit, waitRedEmit, putEmit] at hEv
  all_goals try (obtain ⟨_, rfl⟩ := hEv; simp [Event.bump?, ringTransfer] at hbump)

private theorem no_m6_in_ovl {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw)
    {p i j} : ¬ BarrierCompletionEdge (RingHandoff.launch w vals) sw.cOvl.history p i j := by
  rintro ⟨_, _, _, _, _, _, _, _, _, hround⟩
  exact no_round_in_ovl sim hround

private theorem no_quiet_in_ovl {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw)
    {p i j} : ¬ QuietCompletionEdge (RingHandoff.launch w vals) sw.cOvl.history p i j := by
  rintro ⟨a, t, s, _, _, _, _, _, hat, _, ⟨c, hc, hdel⟩, _⟩
  rcases sim.invOvl.histAllowed i _ hat with
    ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, h⟩ |
    ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨r', h', _, h⟩
  all_goals try cases h
  simp [ringTransfer] at hc; subst hc; cases hdel

private theorem early_out_is_po {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw)
    {p a' b' r} (haLen : a' < sw.cOvl.history.length) (htagA : sw.earlyTag a' = Bool.true)
    (hprogA : (sw.cOvl.history[a']? >>= Occurrence.program?) = some (ring r))
    (edge : DirectHB (RingHandoff.launch w vals) sw.cOvl.history p a' b') :
    a' < b' ∧ b' < sw.cOvl.history.length ∧
      (sw.cOvl.history[b']? >>= Occurrence.program?) = some (ring r) := by
  obtain ⟨x, y, hx, hy, hlt, hdisj⟩ := edge
  have hbLen : b' < sw.cOvl.history.length := (List.getElem?_eq_some_iff.mp hy).1
  obtain ⟨r0, hseg | ⟨k0, hwait⟩⟩ := sim.earlyKind a' haLen htagA
  · rw [hx] at hseg; cases hseg
    rw [hx] at hprogA; simp [Occurrence.program?] at hprogA
    have hrEq : r0 = r := ring_inj hprogA; subst hrEq
    rcases hdisj with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hEv, _⟩ | ⟨a, b, c, m, hEv, _⟩ | hcnt | hm6 | hq
    · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst hpx
      exact ⟨hlt, hbLen, by rw [hy]; exact hpy⟩
    · exact (no_round_in_ovl sim hround).elim
    · simp [Occurrence.event?] at hEv
    · simp [Occurrence.event?] at hEv
    · exact (no_counting_in_ovl sim hcnt).elim
    · exact (no_m6_in_ovl sim hm6).elim
    · exact (no_quiet_in_ovl sim hq).elim
  · rw [hx] at hwait; cases hwait
    rw [hx] at hprogA; simp [Occurrence.program?] at hprogA
    have hrEq : r0 = r := ring_inj hprogA; subst hrEq
    rcases hdisj with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hEv, _⟩ | ⟨a, b, c, m, hEv, _, hrel, _⟩ | hcnt | hm6 | hq
    · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst hpx
      exact ⟨hlt, hbLen, by rw [hy]; exact hpy⟩
    · exact (no_round_in_ovl sim hround).elim
    · simp [Occurrence.event?, waitInEmit] at hEv
    · simp [Occurrence.event?, waitInEmit] at hEv
      obtain ⟨rfl, rfl⟩ := hEv; simp [Event.releaseOf?] at hrel
    · exact (no_counting_in_ovl sim hcnt).elim
    · exact (no_m6_in_ovl sim hm6).elim
    · exact (no_quiet_in_ovl sim hq).elim

private theorem direct_hb_from_nonEarly {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw)
    {p : Addr} {a' b' : Nat} (htagA : sw.earlyTag a' = Bool.false)
    (edge : DirectHB (RingHandoff.launch w vals) sw.cOvl.history p a' b') :
    (sw.earlyTag b' = Bool.false → HB (seqLaunch w vals) cSeq.history p (sw.idxMap a') (sw.idxMap b')) ∧
    (sw.earlyTag b' = Bool.true →
      ∃ r : Fin 4, (sw.cOvl.history[b']? >>= Occurrence.program?) = some (ring r) ∧
        ∀ u', b' < u' → u' < sw.cOvl.history.length → sw.earlyTag u' = Bool.false →
          (sw.cOvl.history[u']? >>= Occurrence.program?) = some (ring r) →
          HB (seqLaunch w vals) cSeq.history p (sw.idxMap a') (sw.idxMap u')) := by
  obtain ⟨x, y, hx, hy, hlt, hdisj⟩ := edge
  have haLen : a' < sw.cOvl.history.length := (List.getElem?_eq_some_iff.mp hx).1
  have hbLen : b' < sw.cOvl.history.length := (List.getElem?_eq_some_iff.mp hy).1
  have hxSeq := sim.mapOcc a' haLen x hx
  have hySeq := sim.mapOcc b' hbLen y hy
  -- Helper: transport a `SyncEdge` + `ReadsFrom` from `(a', b')` in `cOvl` to `(idxMap a', idxMap b')` in `cSeq`
  have hSyncTransport : ∀ (ea eb : Agent × Event) (c : Counter) (m : Mode),
      x.event? = some ea → y.event? = some eb → ea.2.releaseOf? = some (c, m) →
      SyncEdge (RingHandoff.launch w vals).reach p ea eb →
      sw.idxMap a' < sw.idxMap b' →
      HB (seqLaunch w vals) cSeq.history p (sw.idxMap a') (sw.idxMap b') := by
    intro ea eb c m hEx hEy hrel hsync hltSeq
    have hatRel : (cSeq.history[sw.idxMap a']? >>= Occurrence.event?) = some ea := by
      rw [hxSeq]; change (remapOcc sw.idxMap x).event? = some ea; rw [remapOcc_event, hEx]
    have hatAcq : (cSeq.history[sw.idxMap b']? >>= Occurrence.event?) = some eb := by
      rw [hySeq]; change (remapOcc sw.idxMap y).event? = some eb; rw [remapOcc_event, hEy]
    have hrf : ReadsFrom cSeq.history (sw.idxMap a') (sw.idxMap b') c := by
      rcases sim.invOvl.histAllowed a' x hx with
        ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨r0, s0, q0, rfl⟩ | ⟨r0, s0, q0, rfl⟩ | ⟨_, rfl⟩ |
        ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨r0, h0, sI0, rfl⟩
      · simp [Occurrence.event?] at hEx
      · simp [Occurrence.event?] at hEx
      · -- `prodRmwEmit`
        simp only [Occurrence.event?, Option.some.injEq] at hEx; subst hEx
        simp [prodRmwEmit, Event.releaseOf?] at hrel; obtain ⟨_, rfl, rfl⟩ := hrel
        exact ⟨hltSeq, fun k occ _ _ hk => allowed_extendsRelease_cnt r0 s0 (sim.seqHistAllowed k occ hk),
          by simp [Counter.IsBarrier]⟩
      · -- `prodSetEmit`
        simp only [Occurrence.event?, Option.some.injEq] at hEx; subst hEx
        simp [prodSetEmit, Event.releaseOf?] at hrel; obtain ⟨rfl, rfl⟩ := hrel
        refine ⟨hltSeq, fun k occ h1 _ hk => ?_, by simp [Counter.IsBarrier]⟩
        intro ak m' hacc hw
        obtain ⟨q', rfl⟩ := allowed_writes_inFlag (sim.seqHistAllowed k occ hk) hacc hw
        have heq := prodSet_unique_in_seq sim hxSeq hk
        omega
      · simp [Occurrence.event?] at hEx
      · simp [Occurrence.event?] at hEx
      · simp [Occurrence.event?, waitInEmit] at hEx; subst hEx; simp [Event.releaseOf?] at hrel
      · simp [Occurrence.event?, waitRedEmit] at hEx; subst hEx; simp [Event.releaseOf?] at hrel
      · simp [Occurrence.event?, putEmit] at hEx; subst hEx; simp [Event.releaseOf?] at hrel
      · -- `.delivered`
        simp only [Occurrence.event?, Option.some.injEq] at hEx; subst hEx
        simp [ringTransfer, Event.releaseOf?] at hrel; obtain ⟨rfl, rfl⟩ := hrel
        refine ⟨hltSeq, fun k occ h1 _ hk => ?_, by simp [Counter.IsBarrier]⟩
        intro ak m' hacc hw
        obtain ⟨h', sI', hsEq, rfl⟩ := allowed_writes_redFlag (sim.seqHistAllowed k occ hk) hacc hw
        rw [fromRank_toRank] at hsEq
        have hstEq := congrArg (stageOf r0) hsEq
        rw [stageOf_segOf, stageOf_segOf] at hstEq
        have hhEq : h' = h0 := Fin.ext (by simpa using congrArg Fin.val hstEq)
        subst hhEq
        rw [fromRank_toRank] at hk
        have heq := deliv_unique_in_seq sim hxSeq hk
        omega
    exact SyncEdge.hb_of_readsFrom (l := seqLaunch w vals) hsync hatRel hatAcq hrel hrf
  constructor
  · intro htagB
    have hltSeq : sw.idxMap a' < sw.idxMap b' := sim.mapMonoNonEarly a' b' hlt hbLen htagB
    rcases hdisj with ⟨a, hpx, hpy⟩ | hround | ⟨a, t, hEv, rfl⟩ | ⟨ea, eb, c, m, hEx, hEy, hrel, _, hsync⟩ | hcnt | hm6 | hq
    · exact .single ⟨_, _, hxSeq, hySeq, hltSeq, Or.inl ⟨a, by rw [remapOcc_program, hpx], by rw [remapOcc_program, hpy]⟩⟩
    · exact (no_round_in_ovl sim hround).elim
    · exact .single ⟨_, _, hxSeq, hySeq, hltSeq, Or.inr (Or.inr (Or.inl ⟨a, t, by rw [remapOcc_event, hEv], rfl⟩))⟩
    · exact hSyncTransport ea eb c m hEx hEy hrel hsync hltSeq
    · exact (no_counting_in_ovl sim hcnt).elim
    · exact (no_m6_in_ovl sim hm6).elim
    · exact (no_quiet_in_ovl sim hq).elim
  · intro htagB
    obtain ⟨r, hseg | ⟨k, hwait⟩⟩ := sim.earlyKind b' hbLen htagB
    · -- `b'` is early `idleSeg (ring r)`: only `po` can target it
      rw [hy] at hseg; cases hseg
      refine ⟨r, by rw [hy]; rfl, fun u' hbu huLen htagU hprogU => ?_⟩
      rcases hdisj with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, _, hBad⟩ | ⟨_, _, _, _, _, hEy, _⟩ | hcnt | hm6 | hq
      · simp only [Occurrence.program?, Option.some.injEq] at hpy; subst hpy
        have hltU : sw.idxMap a' < sw.idxMap u' := sim.mapMonoNonEarly a' u' (Nat.lt_trans hlt hbu) huLen htagU
        obtain ⟨uOcc, huGet, huProg⟩ := Option.bind_eq_some_iff.mp hprogU
        have huSeq := sim.mapOcc u' huLen uOcc huGet
        exact .single ⟨_, _, hxSeq, huSeq, hltU, Or.inl ⟨ring r, by rw [remapOcc_program, hpx], by rw [remapOcc_program, huProg]⟩⟩
      · exact (no_round_in_ovl sim hround).elim
      · cases hBad
      · simp [Occurrence.event?] at hEy
      · exact (no_counting_in_ovl sim hcnt).elim
      · exact (no_m6_in_ovl sim hm6).elim
      · exact (no_quiet_in_ovl sim hq).elim
    · -- `b'` is early `waitInEmit r (segOf r (k+1))`: either `po` from `ring r` or `sync` from `prodSetEmit`
      rw [hy] at hwait; cases hwait
      refine ⟨r, by rw [hy]; rfl, fun u' hbu huLen htagU hprogU => ?_⟩
      obtain ⟨uOcc, huGet, huProg⟩ := Option.bind_eq_some_iff.mp hprogU
      have huSeq := sim.mapOcc u' huLen uOcc huGet
      rcases hdisj with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, _, hBad⟩ | ⟨ea, eb, c, m, hEx, hEy, hrel, _, hsync⟩ | hcnt | hm6 | hq
      · simp only [Occurrence.program?, Option.some.injEq] at hpy; subst hpy
        have hltU : sw.idxMap a' < sw.idxMap u' := sim.mapMonoNonEarly a' u' (Nat.lt_trans hlt hbu) huLen htagU
        exact .single ⟨_, _, hxSeq, huSeq, hltU, Or.inl ⟨ring r, by rw [remapOcc_program, hpx], by rw [remapOcc_program, huProg]⟩⟩
      · exact (no_round_in_ovl sim hround).elim
      · cases hBad
      · -- `sync` into `waitInEmit`: `a'` MUST be `prodSetEmit r (segOf r (k+1)) q`
        simp only [Occurrence.event?, Option.some.injEq] at hEy; subst hEy
        have hsync' := hsync
        obtain ⟨c', m1, m2, hrel', hacq', _⟩ := hsync'
        simp [waitInEmit, Event.acquireOf?] at hacq'
        obtain ⟨rfl, rfl⟩ := hacq'
        rw [hrel] at hrel'; cases hrel'
        rcases sim.invOvl.histAllowed a' x hx with
          ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨r0, s0, q0, rfl⟩ | ⟨_, rfl⟩ |
          ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
        · simp [Occurrence.event?] at hEx
        · simp [Occurrence.event?] at hEx
        · simp [Occurrence.event?, prodRmwEmit] at hEx; subst hEx; simp [Event.releaseOf?] at hrel
          exact (cntAddr_ne_inFlagAddr _ _ _ _ hrel.2.1).elim
        · simp only [Occurrence.event?, Option.some.injEq] at hEx; subst hEx
          simp [prodSetEmit, Event.releaseOf?] at hrel
          obtain ⟨rfl, rfl⟩ := inFlagAddr_inj hrel.1
          have hltAB : sw.idxMap a' < sw.idxMap b' := sim.pubBeforeWait a' b' r0 (segOf r0 ⟨k.val + 1, by omega⟩) q0 haLen hbLen hx hy
          have hltBU : sw.idxMap b' < sw.idxMap u' := sim.mapMonoNonEarly b' u' hbu huLen htagU
          have hHB1 := hSyncTransport _ _ (.word (inFlagAddr r0 (segOf r0 ⟨k.val + 1, by omega⟩)))
            (.atomic .gpu .release) rfl rfl rfl hsync hltAB
          have hHB2 : HB (seqLaunch w vals) cSeq.history p (sw.idxMap b') (sw.idxMap u') :=
            .single ⟨_, _, hySeq, huSeq, hltBU, Or.inl ⟨ring r0, rfl, by rw [remapOcc_program, huProg]⟩⟩
          exact hHB1.trans hHB2
        · simp [Occurrence.event?] at hEx
        · simp [Occurrence.event?] at hEx
        · simp [Occurrence.event?, waitInEmit] at hEx; subst hEx; simp [Event.releaseOf?] at hrel
        · simp [Occurrence.event?, waitRedEmit] at hEx; subst hEx; simp [Event.releaseOf?] at hrel
        · simp [Occurrence.event?, putEmit] at hEx; subst hEx; simp [Event.releaseOf?] at hrel
        · simp [Occurrence.event?] at hEx; subst hEx; simp [Event.releaseOf?, ringTransfer] at hrel
          exact (inFlagAddr_ne_redFlagAddr _ _ _ _ hrel.1.symm).elim
      · exact (no_counting_in_ovl sim hcnt).elim
      · exact (no_m6_in_ovl sim hm6).elim
      · exact (no_quiet_in_ovl sim hq).elim

/-- Happens-before transport: any `HB` path in the simulated overlapped history between
two non-early occurrences transports to an `HB` path in `seqLaunch`'s history. -/
theorem hb_transport {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw)
    {p : Addr} {x' y' : Nat}
    (htagX : sw.earlyTag x' = Bool.false) (htagY : sw.earlyTag y' = Bool.false)
    (hb : HB (RingHandoff.launch w vals) sw.cOvl.history p x' y') :
    HB (seqLaunch w vals) cSeq.history p (sw.idxMap x') (sw.idxMap y') := by
  have hmain :
      (sw.earlyTag y' = Bool.false → HB (seqLaunch w vals) cSeq.history p (sw.idxMap x') (sw.idxMap y')) ∧
      (sw.earlyTag y' = Bool.true →
        ∃ r : Fin 4, (sw.cOvl.history[y']? >>= Occurrence.program?) = some (ring r) ∧
          ∀ u', y' < u' → u' < sw.cOvl.history.length → sw.earlyTag u' = Bool.false →
            (sw.cOvl.history[u']? >>= Occurrence.program?) = some (ring r) →
            HB (seqLaunch w vals) cSeq.history p (sw.idxMap x') (sw.idxMap u')) := by
    clear htagY
    induction hb with
    | single e => exact direct_hb_from_nonEarly sim htagX e
    | @tail a' b' _ e ih =>
      cases htagA : sw.earlyTag a' with
      | «false» =>
        have hxa := ih.1 htagA
        have hab := direct_hb_from_nonEarly sim htagA e
        exact ⟨fun htb => hxa.trans (hab.1 htb), fun htb => by
          obtain ⟨r, hpr, hcont⟩ := hab.2 htb
          exact ⟨r, hpr, fun u' h1 h2 h3 h4 => hxa.trans (hcont u' h1 h2 h3 h4)⟩⟩
      | «true» =>
        obtain ⟨r, hpa, hcont⟩ := ih.2 htagA
        have haLen : a' < sw.cOvl.history.length := by
          obtain ⟨x0, _, hx0, _⟩ := e; exact (List.getElem?_eq_some_iff.mp hx0).1
        obtain ⟨hltAB, hbLen, hpb⟩ := early_out_is_po sim haLen htagA hpa e
        exact ⟨fun htb => hcont b' hltAB hbLen htb hpb, fun _ =>
          ⟨r, hpb, fun u' hbu huLen htagU hpu => hcont u' (Nat.lt_trans hltAB hbu) huLen htagU hpu⟩⟩
  exact hmain.1 htagY

/-! ## `DRF`, fault freedom, `Safe`, and postcondition for `seqLaunch` -/

/-- All-schedule data-race freedom (`DRF`) of the non-overlapped T08 launch `seqLaunch`. -/
theorem seq_drf {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    DRF (seqLaunch w vals) init := by
  intro sched final run
  obtain ⟨sw, sim⟩ := seq_sim_overlapped hClr hEnv run
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, hnotAt, hnotHB⟩
  -- Neither `x` nor `y` can be an early `idleSeg` or early `waitInEmit`
  have notEarly : ∀ {idx : Nat} {occ other : Occurrence} {ka kb : AccessKind} {ma mb : Mode},
      final.history[idx]? = some occ →
      AllowedOcc other →
      occ.access p ka ma → other.access p kb mb →
      (ka.writes = Bool.true ∨ kb.writes = Bool.true) →
      ¬ Mode.AtomicFor occ.owner other.owner ma mb →
      ∃ i', i' < sw.cOvl.history.length ∧ sw.earlyTag i' = Bool.false ∧ sw.idxMap i' = idx := by
    intro idx occ other ka kb ma mb hget hoth hoa hob hwr' hna
    rcases sim.seqHistSurj idx occ hget with hok | ⟨r, hseg | ⟨k0, hw⟩⟩
    · exact hok
    · subst hseg; cases ka <;> cases ma <;> simp [Occurrence.access] at hoa
    · subst hw
      simp [Occurrence.access, waitInEmit, Event.accesses] at hoa
      obtain ⟨rfl, rfl, rfl⟩ := hoa
      have hwb : kb.writes = Bool.true := by
        rcases hwr' with h | h
        · simp [AccessKind.writes] at h
        · exact h
      obtain ⟨q, rfl⟩ := allowed_writes_inFlag hoth hob hwb
      simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hob
      obtain ⟨_, _, rfl⟩ := hob
      exact (hna (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, Agent.rankOf,
        waitInEmit, prodSetEmit, ring, ringCta, prod, prodCta])).elim
  have hnotAtSym : ¬ Mode.AtomicFor y.owner x.owner m' m := fun h => by
    apply hnotAt
    have hcovSym : ∀ s a b, Scope.covers s a b → Scope.covers s b a := by
      intro s a b hc; cases s <;> simp [Scope.covers] at hc ⊢
      · exact ⟨by rw [← hc.2]; exact hc.1, hc.2.symm⟩
      · exact hc.symm
    cases m <;> cases m' <;> simp [Mode.AtomicFor] at h ⊢
    exact ⟨hcovSym _ _ _ h.2, hcovSym _ _ _ h.1⟩
  obtain ⟨i', hi'Len, htagI, hmapI⟩ := notEarly hi (sim.seqHistAllowed j y hj) hax hay hwr hnotAt
  obtain ⟨j', hj'Len, htagJ, hmapJ⟩ := notEarly hj (sim.seqHistAllowed i x hi) hay hax hwr.symm hnotAtSym
  have hlt' : i' < j' := by
    rcases Nat.lt_trichotomy i' j' with h1 | h2 | h3
    · exact h1
    · subst h2; rw [← hmapI, ← hmapJ] at hlt; exact (Nat.lt_irrefl _ hlt).elim
    · have := sim.mapMonoNonEarly j' i' h3 hi'Len htagI
      rw [hmapI, hmapJ] at this; omega
  have hi'Some : sw.cOvl.history[i']? = some sw.cOvl.history[i'] := List.getElem?_eq_getElem hi'Len
  have hj'Some : sw.cOvl.history[j']? = some sw.cOvl.history[j'] := List.getElem?_eq_getElem hj'Len
  have hoccI := sim.mapOcc i' hi'Len _ hi'Some; rw [hmapI, hi] at hoccI
  have hoccJ := sim.mapOcc j' hj'Len _ hj'Some; rw [hmapJ, hj] at hoccJ
  have hax' : sw.cOvl.history[i'].access p k m := by
    rw [← remapOcc_access sw.idxMap, ← Option.some.inj hoccI]; exact hax
  have hay' : sw.cOvl.history[j'].access p k' m' := by
    rw [← remapOcc_access sw.idxMap, ← Option.some.inj hoccJ]; exact hay
  have hownI : sw.cOvl.history[i'].owner = x.owner := by
    rw [← remapOcc_owner sw.idxMap, ← Option.some.inj hoccI]
  have hownJ : sw.cOvl.history[j'].owner = y.owner := by
    rw [← remapOcc_owner sw.idxMap, ← Option.some.inj hoccJ]
  have hdrfOvl := ring_drf hClr hEnv sw.schedOvl sw.cOvl sim.runOvl
  have hhbOvl : HB (RingHandoff.launch w vals) sw.cOvl.history p i' j' := by
    by_contra hno
    exact hdrfOvl ⟨i', j', _, _, p, k, k', m, m', hlt', hi'Some, hj'Some, hax', hay', hwr,
      by rw [hownI, hownJ]; exact hnotAt, hno⟩
  have hhbSeq := hb_transport sim htagI htagJ hhbOvl
  rw [hmapI, hmapJ] at hhbSeq
  exact hnotHB hhbSeq

/-! ## Step helpers and fault-freedom (`¬ Fault`) for `seqLaunch` -/

private theorem accessibleAt_local_seq (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt isSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

private theorem accessibleAt_symm_seq (a : Agent) (p : Addr) (hsp : ∃ r, p.space = .global r)
    (hsym : isSymm p.region = Bool.true) : AccessibleAt isSymm a p := by
  obtain ⟨r, hr⟩ := hsp
  exact ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inr hsym⟩

private theorem actor_within_self_seq (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem not_inFlight_nonRed_seq {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw) {p : Addr}
    (hne : ∀ r s q, p ≠ redAddr r s q) : ¬ InFlight cSeq.trace p := by
  rw [sim.inFlight_iff]
  exact not_inFlight_of_xfer sim.invOvl (fun _ _ _ _ hm => by
    simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with h1 | h1 <;> exact hne _ _ _ h1)

private theorem seq_step_idle {w vals c} {a : Agent} {pc : SeqPC}
    (atPC : c.pc a = some (.ready pc))
    (hseg : ((seqLaunch w vals).program a).segment pc = idleSeg a) :
    ∃ next, step (seqLaunch w vals) c (.agent a) next :=
  ⟨_, step.segment atPC hseg.symm rfl (fun _ hp => by simp [idleSeg] at hp) rfl⟩

private theorem seq_fire_singleton {w vals c} {a : Agent} {e : Emission} {k : List (Option MemCell) → SeqPC}
    {mem' pend' v} (atPC : c.pc a = some (.waiting e [] k)) (hown : e.actor = a)
    (hacc : e.event.AccessibleBy isSymm e.actor)
    (hfree : ∀ ak p m, (ak, p, m) ∈ e.event.accesses → ¬ InFlight c.trace p)
    (hord : ¬ PendingFence c.toMachine e)
    (hfire : Fire (seqLaunch w vals) c.toMachine e mem' pend' v) :
    ∃ next, step (seqLaunch w vals) c (.agent a) next :=
  ⟨_, step.fire atPC (fun x hx => by simp at hx; subst hx; rw [hown]; exact actor_within_self_seq a)
    (.cons hacc hfree hord hfire (.nil _))⟩

private theorem seq_step_k21 {w vals init cSeq sw} (sim : SimAt w vals init cSeq sw)
    {r : Fin 4} {k : Fin 3}
    (hpc : cSeq.pc (ring r) = some (.ready (.seqRunK21 k)))
    (hph : (sw.seqPh r).val = 12 + 4 * k.val) :
    ∃ next, step (seqLaunch w vals) cSeq (.agent (ring r)) next := by
  let s := segOf r ⟨k.val + 1, by omega⟩
  have hstR : (sw.st.stR r).val = 8 + 6 * k.val := by
    have hpm := sim.phMatch r
    have haux : ∀ p : Fin 22, p.val = 12 + 4 * k.val → (ovlPhOfSeq p).val = 8 + 6 * k.val := by
      intro p hp; fin_cases k <;> fin_cases p <;> simp [ovlPhOfSeq] at hp ⊢
    rw [hpm]; exact haux (sw.seqPh r) hph
  have hpub : pubDone sw.st r s := sim.invOvl.ringWaitIn r ⟨k.val + 1, by omega⟩
    (by fin_cases k <;> simp [waitInDonePh] at hstR ⊢ <;> omega)
  obtain ⟨qw, hw, _⟩ := hpub
  have hws := sim.invOvl.winnerSome r s qw hw
  have hIn : ∀ q : Bool, cSeq.mem.cell (inAddr r s q) = .of .bf16 (some (vals r s q)) := by
    intro q; rw [sim.memEq]
    apply sim.invOvl.inCell r s q
    cases q <;> cases qw <;> simp [prodStored] at hws ⊢ <;> omega
  have hdel : ∃ sI dI, sw.st.xfer (fromRank r) k = .delivered sI dI :=
    sim.invOvl.ringWaitRed r k (by fin_cases k <;> simp [waitRedDonePh] at hstR ⊢ <;> omega)
  have hRed : ∀ q : Bool, cSeq.mem.cell (redAddr r s q) = .of .bf16 (some (partialSum vals s ⟨k.val, by omega⟩ q)) := by
    intro q; rw [sim.memEq]
    exact sim.invOvl.redCellDeliv r k q hdel (by fin_cases k <;> simp [k21DonePh] at hstR ⊢ <;> omega)
  have hK21Env : RingK21Env cSeq.mem := by rw [sim.memEq]; exact sim.invOvl.k21Env
  let outR := if k.val = 2 then outReg else redReg s
  have hOutAddr : ∀ i, ViewName.address (Agent.cta (ringCta r)) outR i =
      { space := .global (ringCta r).rank, region := outR, offset := i } := by
    dsimp only [outR]; split_ifs
    · exact viewAddr_outReg r
    · exact viewAddr_redReg r s
  obtain ⟨σ', hrun, hreads, hwrites, _, _, _, _⟩ :=
    K21.k21_run_two (ringCta r) (inReg s) (redReg s) outR
      (viewAddr_inReg r s) (viewAddr_redReg r s) hOutAddr cSeq.mem
      (vals r s Bool.false) (vals r s Bool.true)
      (partialSum vals s ⟨k.val, by omega⟩ Bool.false) (partialSum vals s ⟨k.val, by omega⟩ Bool.true)
      (hK21Env.pidZero r) (hK21Env.numPidOne r) (hK21Env.nTwo r)
      (hIn Bool.false) (hIn Bool.true) (hRed Bool.false) (hRed Bool.true)
  refine ⟨_, step.segment hpc (by rw [seqLaunch_prog_ring]; rfl) rfl ?_ hrun⟩
  intro p hp
  change p ∈ (K21.segment (ringCta r) (inReg s) (redReg s) outR 2).reads cSeq.mem ∪
             (K21.segment (ringCta r) (inReg s) (redReg s) outR 2).writes cSeq.mem at hp
  rw [hreads, hwrites] at hp
  simp only [Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
  have hnotRed : ∀ q : Bool, ¬ InFlight cSeq.trace (redAddr r s q) := fun q => by
    rw [sim.inFlight_iff]
    refine not_inFlight_of_xfer sim.invOvl (fun r' h' sI hinf hm => ?_)
    simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hm
    have hmatch : toRank r' = r ∧ segOf r' ⟨h'.val, by omega⟩ = s := by
      rcases hm with h1 | h1 <;> exact ⟨(redAddr_inj h1).1.symm, (redAddr_inj h1).2.1.symm⟩
    have hr' : r' = fromRank r := by rw [← fromRank_toRank r', hmatch.1]
    subst hr'
    have hstEq := congrArg (stageOf (fromRank r)) hmatch.2
    rw [stageOf_segOf] at hstEq
    have hsFrom : segOf (fromRank r) ⟨k.val, by omega⟩ = s := segOf_fromRank r k
    have hstEq2 : stageOf (fromRank r) s = ⟨k.val, by omega⟩ := by rw [← hsFrom, stageOf_segOf]
    rw [hstEq2] at hstEq
    have hhEq : h' = k := Fin.ext (by simpa using congrArg Fin.val hstEq)
    subst hhEq
    obtain ⟨_, _, hd⟩ := hdel
    rw [hd] at hinf; cases hinf
  rcases hp with hR | hW
  · rcases hR with rfl | rfl | rfl | rfl
    · exact ⟨accessibleAt_local_seq _ _ rfl, not_inFlight_nonRed_seq sim (fun _ _ _ h => inAddr_ne_redAddr r s _ _ Bool.false _ h)⟩
    · exact ⟨accessibleAt_local_seq _ _ rfl, not_inFlight_nonRed_seq sim (fun _ _ _ h => inAddr_ne_redAddr r s _ _ Bool.true _ h)⟩
    · exact ⟨accessibleAt_local_seq _ _ rfl, hnotRed Bool.false⟩
    · exact ⟨accessibleAt_local_seq _ _ rfl, hnotRed Bool.true⟩
  · dsimp only [outR] at hW
    by_cases hk2 : k.val = 2
    · rw [if_pos hk2] at hW
      rcases hW with rfl | rfl
      · exact ⟨accessibleAt_local_seq _ _ rfl, not_inFlight_nonRed_seq sim (fun _ _ _ h => outAddr_ne_redAddr' (r1 := r) (q1 := Bool.false) h)⟩
      · exact ⟨accessibleAt_local_seq _ _ rfl, not_inFlight_nonRed_seq sim (fun _ _ _ h => outAddr_ne_redAddr' (r1 := r) (q1 := Bool.true) h)⟩
    · rw [if_neg hk2] at hW
      rcases hW with rfl | rfl
      · exact ⟨accessibleAt_local_seq _ _ rfl, hnotRed Bool.false⟩
      · exact ⟨accessibleAt_local_seq _ _ rfl, hnotRed Bool.true⟩
where
  outAddr_ne_redAddr' {r1 r2 s2 : Fin 4} {q1 q2 : Bool} (h : outAddr r1 q1 = redAddr r2 s2 q2) : False :=
    redAddr_ne_outAddr r2 s2 r1 q2 q1 h.symm

/-- Every reachable prefix of `seqLaunch w vals` is fault-free (`¬ Fault`). -/
theorem seq_no_fault {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (seqLaunch w vals) ((seqLaunch w vals).initial init) sched final) :
    ¬ Fault (seqLaunch w vals) final := by
  obtain ⟨sw, sim⟩ := seq_sim_overlapped hClr hEnv run
  rintro (⟨a, cursor, hpc, hnoStep, hbody⟩ | ⟨o, hoMem, hpf⟩)
  · cases hp : prodLookup a with
    | some u =>
      rcases u with ⟨r, s, q⟩
      have haEq := prodLookup_eq_some hp; subst haEq
      have hpcP := sim.pcProd r s q; rw [hpc] at hpcP
      generalize hstP : sw.st.stP r s q = p0 at hpcP
      fin_cases p0 <;> dsimp at hstP <;> simp [seqProdPC] at hpcP
      · subst hpcP
        obtain ⟨σ', hrun, hreads, hwrites, _, _, _⟩ := prodStoreSeg_run r s q (vals r s q) final.mem
        refine hnoStep ⟨_, step.segment hpc (by rw [seqLaunch_prog_prod]; rfl) rfl ?_ hrun⟩
        intro p hpMem
        rw [hreads, hwrites, Set.empty_union] at hpMem; cases hpMem
        exact ⟨accessibleAt_local_seq _ _ rfl, not_inFlight_nonRed_seq sim (fun _ _ _ h => inAddr_ne_redAddr _ _ _ _ _ _ h)⟩
      · subst hpcP
        refine hnoStep (seq_fire_singleton hpc rfl ?_ ?_ ?_ (Fire.update (prod r s q) (cntAddr r s) (.atomic .gpu .acqRel) addOne))
        · intro _ _ _ hm; simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl
        · intro _ _ _ hm; simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact not_inFlight_nonRed_seq sim (fun _ _ _ h => redAddr_ne_cntAddr _ _ _ _ _ h.symm)
        · simp [PendingFence, prodRmwEmit]
      · subst hpcP
        exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_prod]; rfl))
      · subst hpcP
        refine hnoStep (seq_fire_singleton hpc rfl ?_ ?_ ?_
          (Fire.bump (prod r s q) ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩ 0 (fun h => by cases h)))
        · intro _ _ _ hm; simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl
        · intro _ _ _ hm; simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
          exact not_inFlight_nonRed_seq sim (fun _ _ _ h => redAddr_ne_inFlagAddr _ _ _ _ _ h.symm)
        · simp [PendingFence, prodSetEmit]
      · subst hpcP
        exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_prod]; rfl))
    | none =>
      cases hr : ringLookup a with
      | some r =>
        have haEq := ringLookup_eq_some hr; subst haEq
        have hpcR := sim.pcRing r; rw [hpc] at hpcR
        generalize hph : sw.seqPh r = p0 at hpcR
        have hWaitInCase : ∀ (k : Fin 4) (kCont : List (Option MemCell) → SeqPC),
            cursor = .waiting (waitInEmit r (segOf r k)) [] kCont → False := by
          intro k kCont hcur; subst hcur
          have hfl : final.mem.cell (inFlagAddr r (segOf r k)) = .of .nat (inFlagVal sw.st r (segOf r k)) := by
            rw [sim.memEq]; exact sim.invOvl.inFlagCell r (segOf r k)
          have hacc : (waitInEmit r (segOf r k)).event.AccessibleBy isSymm (ring r) := by
            intro _ _ _ hm; simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl
          have hfree : ∀ ak p m, (ak, p, m) ∈ (waitInEmit r (segOf r k)).event.accesses → ¬ InFlight final.trace p := by
            intro _ _ _ hm; simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
            exact not_inFlight_nonRed_seq sim (fun _ _ _ h => redAddr_ne_inFlagAddr _ _ _ _ _ h.symm)
          have hread : final.toMachine.count? (seqLaunch w vals).initialCount (.word (inFlagAddr r (segOf r k))) =
              some (inFlagVal sw.st r (segOf r k)) := by rw [Machine.count?, hfl]; rfl
          by_cases h1 : inFlagVal sw.st r (segOf r k) = 1
          · exact hnoStep (seq_fire_singleton hpc rfl hacc hfree (by simp [PendingFence, waitInEmit])
              (Fire.wait (ring r) (.word (inFlagAddr r (segOf r k))) .eq 1 (.atomic .gpu .acquire) 1
                (by rw [hread, h1]) (by simp [Cmp.holds])))
          · refine hbody ⟨fun x hx => by simp at hx; subst hx; exact actor_within_self_seq _,
              [], waitInEmit r (segOf r k), [], final.toMachine, [], rfl, .nil _,
              hacc, hfree, Or.inr ⟨.word (inFlagAddr r (segOf r k)), .eq, 1, .atomic .gpu .acquire,
                inFlagVal sw.st r (segOf r k), rfl, rfl, hread, by simp [Cmp.holds, h1]⟩⟩
        have hWaitRedCase : ∀ (k : Fin 3) (kCont : List (Option MemCell) → SeqPC),
            cursor = .waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] kCont → False := by
          intro k kCont hcur; subst hcur
          have hrf : final.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) =
              .of .nat (match sw.st.xfer (fromRank r) k with | .delivered _ _ => 1 | _ => 0) := by
            rw [sim.memEq]; exact sim.invOvl.redFlagCell r k
          have hacc : (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)).event.AccessibleBy isSymm (ring r) := by
            intro _ _ _ hm; simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl
          have hfree : ∀ ak p m, (ak, p, m) ∈ (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)).event.accesses → ¬ InFlight final.trace p := by
            intro _ _ _ hm; simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
            exact not_inFlight_nonRed_seq sim (fun _ _ _ h => redAddr_ne_redFlagAddr _ _ _ _ _ h.symm)
          let curVal := match sw.st.xfer (fromRank r) k with | .delivered _ _ => 1 | _ => 0
          have hread : final.toMachine.count? (seqLaunch w vals).initialCount
              (.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) = some curVal := by
            rw [Machine.count?, hrf]; rfl
          by_cases h1 : curVal = 1
          · exact hnoStep (seq_fire_singleton hpc rfl hacc hfree (by simp [PendingFence, waitRedEmit])
              (Fire.wait (ring r) (.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) .eq 1 (.shmem .acquire) 1
                (by rw [hread, h1]) (by simp [Cmp.holds])))
          · refine hbody ⟨fun x hx => by simp at hx; subst hx; exact actor_within_self_seq _,
              [], waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩), [], final.toMachine, [], rfl, .nil _,
              hacc, hfree, Or.inr ⟨.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)), .eq, 1, .shmem .acquire,
                curVal, rfl, rfl, hread, by simp [Cmp.holds, h1]⟩⟩
        have hPutCase : ∀ (h : Fin 3) (kCont : List (Option MemCell) → SeqPC),
            cursor = .waiting (putEmit r h) [] kCont → False := by
          intro h kCont hcur; subst hcur
          exact hnoStep (seq_fire_singleton hpc rfl
            (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
            (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
            (by simp [PendingFence, putEmit])
            (Fire.initiate (ring r) (ringTransfer r h) (by fin_cases h <;> simp [ringTransfer])))
        fin_cases p0 <;> dsimp at hph
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hWaitInCase ⟨0, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hWaitInCase ⟨1, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hWaitInCase ⟨2, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hWaitInCase ⟨3, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hPutCase ⟨0, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hWaitRedCase ⟨0, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_k21 sim hpc (by rw [hph]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hPutCase ⟨1, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hWaitRedCase ⟨1, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_k21 sim hpc (by rw [hph]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hPutCase ⟨2, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl))
        · simp only [seqRingPC, Option.some.injEq] at hpcR; exact hWaitRedCase ⟨2, by decide⟩ _ hpcR
        · simp [seqRingPC] at hpcR; subst hpcR; exact hnoStep (seq_step_k21 sim hpc (by rw [hph]; rfl))
        · simp [seqRingPC] at hpcR
      | none =>
        have hP : ∀ r s q, a ≠ prod r s q := fun r s q h => by subst h; rw [prodLookup_prod] at hp; cases hp
        have hR : ∀ r, a ≠ ring r := fun r h => by subst h; rw [ringLookup_ring] at hr; cases hr
        rw [sim.pcOther a hP hR] at hpc; cases hpc
  · -- Disjunct 2: `PendingFault`
    rw [sim.pendingEq] at hoMem
    obtain ⟨o', ho'Mem, rfl⟩ := List.mem_map.mp hoMem
    obtain ⟨r, h, sI, _, rfl⟩ := (sim.invOvl.pendingMem o').mp ho'Mem
    have hacc : (Event.complete (ringTransfer r h)).AccessibleBy isSymm (ring r) := by
      intro ak p m hm
      rcases ringTransfer_complete_accesses hm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, ⟨_, rfl⟩ | ⟨_, rfl⟩⟩ | ⟨_, rfl, _⟩
      · exact accessibleAt_symm_seq _ _ ⟨_, rfl⟩ (redAddr_symm _ _ _)
      · exact accessibleAt_local_seq _ _ rfl
      · exact accessibleAt_local_seq _ _ rfl
      · exact accessibleAt_symm_seq _ _ ⟨_, rfl⟩ (redFlagAddr_symm _ _)
    rcases hpf with hAcc | ⟨ak, p, m, hm, hLive⟩ | ⟨b, hb, hop, _⟩ | ⟨b, p, hb, hcnt, hdst⟩
    · exact hAcc hacc
    · rcases ringTransfer_complete_accesses hm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, ⟨_, rfl⟩ | ⟨_, rfl⟩⟩ | ⟨_, rfl, _⟩
      · exact hLive trivial
      · exact hLive trivial
      · exact hLive trivial
      · exact hLive trivial
    · simp [ringTransfer] at hb; subst hb; cases hop
    · simp [ringTransfer] at hb; subst hb; simp only [Counter.word.injEq] at hcnt; subst hcnt
      simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hdst
      rcases hdst with h1 | h1 <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm

/-- `Safe` for the non-overlapped T08 launch `seqLaunch`. -/
theorem seq_safe {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    Safe (seqLaunch w vals) init :=
  ⟨seq_sound_launch w vals, seq_drf hClr hEnv, fun _ _ run => seq_no_fault hClr hEnv run⟩

/-- Every complete run of `seqLaunch w vals` produces the exact same S3 `bf16`
outputs `(ringOrder r).eval (fun p => vals p r q)` and frame as `RingHandoff.launch w vals`. -/
theorem seq_post {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (seqLaunch w vals) ((seqLaunch w vals).initial init) sched final)
    (done_ : Complete final) :
    (∀ (r : Fin 4) (q : Bool),
      final.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => vals p r q)))) ∧
    (∀ p, ¬ WrittenByRing p → final.mem.cell p = init.cell p) := by
  obtain ⟨sw, sim⟩ := seq_sim_overlapped hClr hEnv run
  have hOvlDone : Complete sw.cOvl := by
    constructor
    · intro a
      cases hp : prodLookup a with
      | some u =>
        have haEq := prodLookup_eq_some hp; subst haEq
        have h1 := sim.pcProd u.1 u.2.1 u.2.2; rw [done_.1] at h1
        have h5 : sw.st.stP u.1 u.2.1 u.2.2 = ⟨5, by decide⟩ := by
          generalize hp' : sw.st.stP u.1 u.2.1 u.2.2 = p' at h1
          fin_cases p' <;> simp [seqProdPC] at h1 ⊢
        rw [sim.invOvl.pcProd, h5]; rfl
      | none =>
        cases hr : ringLookup a with
        | some r =>
          have haEq := ringLookup_eq_some hr; subst haEq
          have h1 := sim.pcRing r; rw [done_.1] at h1
          have h21 : sw.seqPh r = ⟨21, by decide⟩ := by
            generalize hp' : sw.seqPh r = p' at h1
            fin_cases p' <;> simp [seqRingPC] at h1 ⊢
          rw [sim.invOvl.pcRing r, sim.phMatch r, h21]; rfl
        | none =>
          exact sim.invOvl.pcOther a
            (fun r s q h => by subst h; rw [prodLookup_prod] at hp; cases hp)
            (fun r h => by subst h; rw [ringLookup_ring] at hr; cases hr)
    · intro o ho
      have hoSeq : { o with start := sw.idxMap o.start } ∈ final.pending := by
        rw [sim.pendingEq]; exact List.mem_map_of_mem ho
      exact done_.2 { o with start := sw.idxMap o.start } hoSeq
  rw [sim.memEq]
  exact ring_post hClr hEnv sim.runOvl hOvlDone

/-! ## Deadlock freedom from every reachable prefix (`CanCompleteFromEveryPrefix`) for `seqLaunch` -/

private theorem seqProdPC_inj {r s : Fin 4} {q : Bool} {a b : Fin 6}
    (h : seqProdPC r s q a = seqProdPC r s q b) : a = b := by
  fin_cases a <;> fin_cases b <;>
    first
    | rfl
    | simp [seqProdPC, prodRmwEmit, prodSetEmit] at h

private theorem seqRingPC_inj {r : Fin 4} {a b : Fin 22}
    (h : seqRingPC r a = seqRingPC r b) : a = b := by
  fin_cases a <;> fin_cases b <;>
    first
    | rfl
    | (simp [seqRingPC, waitInEmit, waitRedEmit, putEmit] at h;
       try (have hfn := congrFun h.2 []; simp at hfn))

private theorem run_append_seq {w vals} {c1 c2 c3 : Config SeqPC} {s1 s2 : Schedule}
    (r1 : Run (seqLaunch w vals) c1 s1 c2) (r2 : Run (seqLaunch w vals) c2 s2 c3) :
    Run (seqLaunch w vals) c1 (s1 ++ s2) c3 := by
  induction r1 with
  | nil => exact r2
  | cons stp _ ih => exact .cons stp (ih r2)

private theorem retire_seq_prod {w vals init c sw}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (sim : SimAt w vals init c sw) (r s : Fin 4) (q : Bool) :
    ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
      (sw'.st.stP r s q).val = 5 ∧
      (∀ r' s' q', (r', s', q') ≠ (r, s, q) → sw'.st.stP r' s' q' = sw.st.stP r' s' q') ∧
      (∀ r', sw'.seqPh r' = sw.seqPh r') := by
  suffices ∀ (fuel : Nat) {c sw}, SimAt w vals init c sw → 5 - (sw.st.stP r s q).val ≤ fuel →
      ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
        (sw'.st.stP r s q).val = 5 ∧
        (∀ r' s' q', (r', s', q') ≠ (r, s, q) → sw'.st.stP r' s' q' = sw.st.stP r' s' q') ∧
        (∀ r', sw'.seqPh r' = sw.seqPh r') by
    exact this 5 sim (by omega)
  intro fuel
  induction fuel with
  | zero =>
    intro c sw sim hle
    have h5 : (sw.st.stP r s q).val = 5 := by have := (sw.st.stP r s q).isLt; omega
    exact ⟨[], c, sw, .nil _, sim, h5, fun _ _ _ _ => rfl, fun _ => rfl⟩
  | succ fuel ih =>
    intro c sw sim hle
    by_cases h5 : (sw.st.stP r s q).val = 5
    · exact ⟨[], c, sw, .nil _, sim, h5, fun _ _ _ _ => rfl, fun _ => rfl⟩
    · have hlt5 : (sw.st.stP r s q).val < 5 := by have := (sw.st.stP r s q).isLt; omega
      have hpc := sim.pcProd r s q
      have hstpEx : ∃ c1, step (seqLaunch w vals) c (.agent (prod r s q)) c1 := by
        generalize hp0 : sw.st.stP r s q = p0 at hpc hlt5
        fin_cases p0 <;> dsimp at hp0 hlt5 <;> simp [seqProdPC] at hpc
        · obtain ⟨σ', hrun, hreads, hwrites, _, _, _⟩ := prodStoreSeg_run r s q (vals r s q) c.mem
          exact ⟨_, step.segment hpc (by rw [seqLaunch_prog_prod]; rfl) rfl
            (fun p hpMem => by
              rw [hreads, hwrites, Set.empty_union] at hpMem; cases hpMem
              exact ⟨accessibleAt_local_seq _ _ rfl,
                not_inFlight_nonRed_seq sim (fun _ _ _ h => inAddr_ne_redAddr _ _ _ _ _ _ h)⟩) hrun⟩
        · exact seq_fire_singleton hpc rfl
            (fun _ _ _ hm => by simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl)
            (fun _ _ _ hm => by simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
                                exact not_inFlight_nonRed_seq sim (fun _ _ _ h => redAddr_ne_cntAddr _ _ _ _ _ h.symm))
            (by simp [PendingFence, prodRmwEmit])
            (Fire.update (prod r s q) (cntAddr r s) (.atomic .gpu .acqRel) addOne)
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_prod]; rfl)
        · exact seq_fire_singleton hpc rfl
            (fun _ _ _ hm => by simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl)
            (fun _ _ _ hm => by simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
                                exact not_inFlight_nonRed_seq sim (fun _ _ _ h => redAddr_ne_inFlagAddr _ _ _ _ _ h.symm))
            (by simp [PendingFence, prodSetEmit])
            (Fire.bump (prod r s q) ⟨.word (inFlagAddr r s), .set, 1, .atomic .gpu .release⟩ 0 (fun h => by cases h))
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_prod]; rfl)
        · omega
      obtain ⟨c1, stp⟩ := hstpEx
      obtain ⟨sw1, sim1⟩ := sim_step hClr hEnv sim stp
      have hotherP : ∀ r' s' q', (r', s', q') ≠ (r, s, q) → sw1.st.stP r' s' q' = sw.st.stP r' s' q' := by
        intro r' s' q' hne
        have hneA : prod r' s' q' ≠ prod r s q := fun h => by
          obtain ⟨rfl, rfl, rfl⟩ := prod_inj h; exact hne rfl
        have hpc1 : c1.pc (prod r' s' q') = c.pc (prod r' s' q') := by
          cases stp <;> simp [Function.update_of_ne hneA]
        exact seqProdPC_inj ((sim1.pcProd r' s' q').symm.trans (hpc1.trans (sim.pcProd r' s' q')))
      have hringEq : ∀ r', sw1.seqPh r' = sw.seqPh r' := by
        intro r'
        have hneA : ring r' ≠ prod r s q := (prod_ne_ring r s r' q).symm
        have hpc1 : c1.pc (ring r') = c.pc (ring r') := by
          cases stp <;> simp [Function.update_of_ne hneA]
        exact seqRingPC_inj ((sim1.pcRing r').symm.trans (hpc1.trans (sim.pcRing r')))
      have hinc : (sw.st.stP r s q).val < (sw1.st.stP r s q).val := by
        have hpc1 := sim1.pcProd r s q
        cases stp with
        | segment atPC _ _ _ _ =>
          dsimp only at hpc1; rw [Function.update_self, seqLaunch_prog_prod] at hpc1
          rw [atPC] at hpc
          generalize hp0 : sw.st.stP r s q = p0 at hpc hlt5
          fin_cases p0 <;> dsimp at hp0 hlt5 <;> simp [seqProdPC] at hpc
          · subst hpc; simp only [seqProdProg, Next.cursor] at hpc1
            have h1 := seqProdPC_inj (show seqProdPC r s q (sw1.st.stP r s q) = seqProdPC r s q ⟨1, by decide⟩ from by simpa [seqProdPC] using hpc1.symm); rw [h1]; decide
          · subst hpc; simp only [seqProdProg, Next.cursor] at hpc1
            have h1 := seqProdPC_inj (show seqProdPC r s q (sw1.st.stP r s q) = seqProdPC r s q ⟨3, by decide⟩ from by simpa [seqProdPC] using hpc1.symm); rw [h1]; decide
          · subst hpc; simp only [seqProdProg, Next.cursor] at hpc1
            have h1 := seqProdPC_inj (show seqProdPC r s q (sw1.st.stP r s q) = seqProdPC r s q ⟨5, by decide⟩ from by simpa [seqProdPC] using hpc1.symm); rw [h1]; decide
        | fire atPC _ _ =>
          dsimp only at hpc1; rw [Function.update_self] at hpc1
          rw [atPC] at hpc
          generalize hp0 : sw.st.stP r s q = p0 at hpc hlt5
          fin_cases p0 <;> dsimp at hp0 hlt5 <;> simp [seqProdPC] at hpc
          · obtain ⟨_, _, rfl⟩ := hpc
            have hbr : ∀ vs, seqProdAfterRmw vs = .prodSet ∨ seqProdAfterRmw vs = .prodStop := by
              intro vs; unfold seqProdAfterRmw; split <;> simp
            rcases hbr _ with hbr | hbr
            · rw [hbr] at hpc1
              have h1 := seqProdPC_inj (show seqProdPC r s q (sw1.st.stP r s q) = seqProdPC r s q ⟨2, by decide⟩ from by simpa [seqProdPC] using hpc1.symm)
              rw [h1]; decide
            · rw [hbr] at hpc1
              have h1 := seqProdPC_inj (show seqProdPC r s q (sw1.st.stP r s q) = seqProdPC r s q ⟨4, by decide⟩ from by simpa [seqProdPC] using hpc1.symm)
              rw [h1]; decide
          · obtain ⟨_, _, rfl⟩ := hpc
            dsimp only at hpc1
            have h1 := seqProdPC_inj (show seqProdPC r s q (sw1.st.stP r s q) = seqProdPC r s q ⟨4, by decide⟩ from by simpa [seqProdPC] using hpc1.symm)
            rw [h1]; decide
      obtain ⟨rest, c', sw', hrun, sim', h5', hother', hring'⟩ := ih sim1 (by omega)
      exact ⟨.agent (prod r s q) :: rest, c', sw', .cons stp hrun, sim', h5',
        fun r' s' q' hne => (hother' r' s' q' hne).trans (hotherP r' s' q' hne),
        fun r' => (hring' r').trans (hringEq r')⟩

private theorem retire_all_seq_prods {w vals init c sw}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (sim : SimAt w vals init c sw) :
    ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
      (∀ r s q, (sw'.st.stP r s q).val = 5) ∧ (∀ r s, pubDone sw'.st r s) := by
  let allProds : List (Fin 4 × Fin 4 × Bool) :=
    (List.finRange 4).flatMap fun r => (List.finRange 4).flatMap fun s => [(r, s, Bool.false), (r, s, Bool.true)]
  have hgo : ∀ (xs : List (Fin 4 × Fin 4 × Bool)) {c sw}, SimAt w vals init c sw →
      (∀ u, u ∉ xs → (sw.st.stP u.1 u.2.1 u.2.2).val = 5) →
      ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
        (∀ r s q, (sw'.st.stP r s q).val = 5) := by
    intro xs
    induction xs with
    | nil =>
      intro c sw sim hdone
      exact ⟨[], c, sw, .nil _, sim, fun r s q => hdone (r, s, q) (by simp)⟩
    | cons u rest ih =>
      intro c sw sim hdone
      obtain ⟨s1, c1, sw1, r1, sim1, h5, hoth, _⟩ := retire_seq_prod hClr hEnv sim u.1 u.2.1 u.2.2
      obtain ⟨s2, c2, sw2, r2, sim2, hall⟩ := ih sim1 (fun v hv => by
        by_cases heq : v = u
        · subst heq; exact h5
        · rw [hoth v.1 v.2.1 v.2.2 heq]; exact hdone v (by simp [heq, hv]))
      exact ⟨s1 ++ s2, c2, sw2, run_append_seq r1 r2, sim2, hall⟩
  obtain ⟨rest, c', sw', hrun, sim', hall⟩ := hgo allProds sim (fun ⟨r, s, q⟩ hnot => by
    exfalso; apply hnot
    simp only [allProds, List.mem_flatMap, List.mem_finRange, List.mem_cons, List.not_mem_nil, or_false]
    exact ⟨r, trivial, s, trivial, by cases q <;> simp⟩)
  refine ⟨rest, c', sw', hrun, sim', hall, fun r s => ?_⟩
  cases hw : sw'.st.winner r s with
  | some q => exact ⟨q, hw, by have := hall r s q; omega⟩
  | none =>
    have hwn := sim'.invOvl.winnerNone r s hw Bool.false
    have h5f := hall r s Bool.false; have h5t := hall r s Bool.true
    rcases hwn with h0 | h1 | ⟨_, hle⟩
    · omega
    · omega
    · simp at hle; omega

private theorem deliver_seq_if_inFlight {w vals init c sw}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (sim : SimAt w vals init c sw) (r : Fin 4) (h : Fin 3)
    (hstarted : 10 + 4 * h.val ≤ (sw.seqPh r).val) :
    ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
      (∃ sI dI, sw'.st.xfer r h = .delivered sI dI) ∧
      (∀ r' s' q', sw'.st.stP r' s' q' = sw.st.stP r' s' q') ∧
      (∀ r' s', pubDone sw'.st r' s' ↔ pubDone sw.st r' s') ∧
      (∀ r', sw'.seqPh r' = sw.seqPh r') ∧
      (∀ r' h', (∃ sI dI, sw.st.xfer r' h' = .delivered sI dI) →
        ∃ sI' dI', sw'.st.xfer r' h' = .delivered sI' dI') := by
  have hputOvl : putDonePh h ≤ (sw.st.stR r).val := by
    rw [sim.phMatch r]
    generalize hp : sw.seqPh r = p at hstarted ⊢
    fin_cases h <;> fin_cases p <;> simp [ovlPhOfSeq, putDonePh] at hstarted ⊢
  cases hxf : sw.st.xfer r h with
  | notStarted =>
    have hlt := (sim.invOvl.xferNotStarted r h).mpr hxf; omega
  | delivered sI dI =>
    exact ⟨[], c, sw, .nil _, sim, ⟨sI, dI, hxf⟩, fun _ _ _ => rfl, fun _ _ => Iff.rfl,
      fun _ => rfl, fun _ _ hd => hd⟩
  | inFlight sIdx =>
    let o' : Outstanding := ⟨ring r, ringTransfer r h, sIdx, none⟩
    let o : Outstanding := { o' with start := sw.idxMap sIdx }
    have ho'Mem : o' ∈ sw.cOvl.pending := (sim.invOvl.pendingMem o').mpr ⟨r, h, sIdx, hxf, rfl⟩
    have hoMem : o ∈ c.pending := by rw [sim.pendingEq]; exact List.mem_map_of_mem ho'Mem
    obtain ⟨pre, post, hpend⟩ := List.append_of_mem hoMem
    let b : Bump := ⟨.word (redFlagAddr (toRank r) (segOf r ⟨h.val, by omega⟩)), .set, 1, .shmem .release⟩
    have hacc : (Event.complete (ringTransfer r h)).AccessibleBy isSymm (ring r) := by
      intro ak p m hm
      rcases ringTransfer_complete_accesses hm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, ⟨_, rfl⟩ | ⟨_, rfl⟩⟩ | ⟨_, rfl, _⟩
      · exact accessibleAt_symm_seq _ _ ⟨_, rfl⟩ (redAddr_symm _ _ _)
      · exact accessibleAt_local_seq _ _ rfl
      · exact accessibleAt_local_seq _ _ rfl
      · exact accessibleAt_symm_seq _ _ ⟨_, rfl⟩ (redFlagAddr_symm _ _)
    have hstp : step (seqLaunch w vals) c (.delivery o.start) _ :=
      step.deliver (pre := pre) (post := post) (o := o) (b := b) (old := 0) hpend rfl
        (fun h1 => by cases h1)
        (fun _ _ hfb => by unfold FencedBefore at hfb; simp [o, o', ringTransfer] at hfb)
        (fun p hp => by
          simp only [b, Counter.word.injEq] at hp; subst hp
          simp only [o, o', ringTransfer, List.mem_cons, List.not_mem_nil, or_false]
          rintro (h1 | h1) <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm)
        hacc
        (fun ak p m hm other hoth hpDst => by
          have hothMem : other ∈ c.pending := by
            rw [hpend]; rcases List.mem_append.mp hoth with h1 | h2
            · simp [h1]
            · simp [h2]
          rw [sim.pendingEq] at hothMem
          obtain ⟨oth', hoth'Mem, rfl⟩ := List.mem_map.mp hothMem
          obtain ⟨r2, h2, sI2, hxf2, rfl⟩ := (sim.invOvl.pendingMem oth').mp hoth'Mem
          have hnePair : (r2, h2) ≠ (r, h) := by
            intro hEq; obtain ⟨rfl, rfl⟩ := Prod.mk.inj hEq
            rw [hxf] at hxf2; cases hxf2
            -- `other` equals `o`, contradicting `pendingNodup`
            have hnodup : c.pending.Nodup := by
              rw [sim.pendingEq]
              refine List.Nodup.map_on (fun x hx y hy hxy => ?_) sim.invOvl.pendingNodup
              obtain ⟨rx, hx', sIx, hinfx, rfl⟩ := (sim.invOvl.pendingMem x).mp hx
              obtain ⟨ry, hy', sIy, hinfy, rfl⟩ := (sim.invOvl.pendingMem y).mp hy
              simp only [Outstanding.mk.injEq] at hxy
              have hrEq := ring_inj hxy.1; subst hrEq
              have hdst := congrArg Transfer.dst hxy.2.1
              simp only [ringTransfer, List.cons.injEq] at hdst
              obtain ⟨_, hsEq, _⟩ := redAddr_inj hdst.1
              have hstEq := congrArg (stageOf rx) hsEq
              rw [stageOf_segOf, stageOf_segOf] at hstEq
              have hhEq : hx' = hy' := Fin.ext (by simpa using congrArg Fin.val hstEq)
              subst hhEq
              rw [hinfx] at hinfy; cases hinfy; rfl
            rw [hpend] at hnodup
            have hnotMem := (List.nodup_append.mp hnodup).2.2
            have hnotPost := (List.nodup_cons.mp (List.nodup_append.mp hnodup).2.1).1
            rcases List.mem_append.mp hoth with h1 | h2
            · exact hnotMem _ h1 _ List.mem_cons_self rfl
            · exact hnotPost h2
          simp only [ringTransfer, List.mem_cons, List.not_mem_nil, or_false] at hpDst
          rcases ringTransfer_complete_accesses hm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, ⟨_, rfl⟩ | ⟨hz, rfl⟩⟩ | ⟨_, rfl, _⟩
          · rcases hpDst with h3 | h3
            · obtain ⟨hrE, hsE, _⟩ := redAddr_inj h3
              have hrEq : r = r2 := by rw [← fromRank_toRank r, ← fromRank_toRank r2, hrE]
              subst hrEq
              have hstEq := congrArg (stageOf r) hsE
              rw [stageOf_segOf, stageOf_segOf] at hstEq
              exact hnePair (Prod.ext rfl (Fin.ext (by simpa using (congrArg Fin.val hstEq).symm)))
            · obtain ⟨hrE, hsE, _⟩ := redAddr_inj h3
              have hrEq : r = r2 := by rw [← fromRank_toRank r, ← fromRank_toRank r2, hrE]
              subst hrEq
              have hstEq := congrArg (stageOf r) hsE
              rw [stageOf_segOf, stageOf_segOf] at hstEq
              exact hnePair (Prod.ext rfl (Fin.ext (by simpa using (congrArg Fin.val hstEq).symm)))
          · rcases hpDst with h3 | h3 <;> exact inAddr_ne_redAddr _ _ _ _ _ _ h3
          · rcases hpDst with h3 | h3
            · obtain ⟨hrE, hsE, _⟩ := redAddr_inj h3
              have hr2 : r2 = fromRank r := by rw [← fromRank_toRank r2, ← hrE]
              subst hr2
              have hwr : waitRedDonePh ⟨h.val - 1, by omega⟩ ≤ (sw.st.stR r).val := by
                fin_cases h <;> simp [putDonePh, waitRedDonePh] at hz hputOvl ⊢ <;> omega
              obtain ⟨_, _, hdelIn⟩ := sim.invOvl.ringWaitRed r ⟨h.val - 1, by omega⟩ hwr
              have hs1 : segOf (fromRank r) ⟨h2.val, by omega⟩ = segOf (fromRank r) ⟨h.val - 1, by omega⟩ := by
                rw [← hsE, segOf_fromRank r ⟨h.val - 1, by omega⟩]; congr 1; exact Fin.ext (by dsimp; omega)
              have hstEq := congrArg (stageOf (fromRank r)) hs1
              rw [stageOf_segOf, stageOf_segOf] at hstEq
              have hh2 : h2 = ⟨h.val - 1, by omega⟩ := Fin.ext (by simpa using congrArg Fin.val hstEq)
              rw [hh2] at hxf2; rw [hdelIn] at hxf2; cases hxf2
            · obtain ⟨hrE, hsE, _⟩ := redAddr_inj h3
              have hr2 : r2 = fromRank r := by rw [← fromRank_toRank r2, ← hrE]
              subst hr2
              have hwr : waitRedDonePh ⟨h.val - 1, by omega⟩ ≤ (sw.st.stR r).val := by
                fin_cases h <;> simp [putDonePh, waitRedDonePh] at hz hputOvl ⊢ <;> omega
              obtain ⟨_, _, hdelIn⟩ := sim.invOvl.ringWaitRed r ⟨h.val - 1, by omega⟩ hwr
              have hs1 : segOf (fromRank r) ⟨h2.val, by omega⟩ = segOf (fromRank r) ⟨h.val - 1, by omega⟩ := by
                rw [← hsE, segOf_fromRank r ⟨h.val - 1, by omega⟩]; congr 1; exact Fin.ext (by dsimp; omega)
              have hstEq := congrArg (stageOf (fromRank r)) hs1
              rw [stageOf_segOf, stageOf_segOf] at hstEq
              have hh2 : h2 = ⟨h.val - 1, by omega⟩ := Fin.ext (by simpa using congrArg Fin.val hstEq)
              rw [hh2] at hxf2; rw [hdelIn] at hxf2; cases hxf2
          · rcases hpDst with h3 | h3 <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h3.symm)
    obtain ⟨sw1, sim1⟩ := sim_step hClr hEnv sim hstp
    have hpcPEq : ∀ r' s' q', sw1.st.stP r' s' q' = sw.st.stP r' s' q' := fun r' s' q' =>
      seqProdPC_inj ((sim1.pcProd r' s' q').symm.trans (sim.pcProd r' s' q'))
    have hseqPhEq : ∀ r', sw1.seqPh r' = sw.seqPh r' := fun r' =>
      seqRingPC_inj ((sim1.pcRing r').symm.trans (sim.pcRing r'))
    have hdel1 : ∃ sI dI, sw1.st.xfer r h = .delivered sI dI := by
      have hj : (c.history ++ [.delivered (ring r) (ringTransfer r h) (sw.idxMap sIdx)])[c.history.length]? =
          some (.delivered (ring r) (ringTransfer r h) (sw.idxMap sIdx)) := by simp
      rcases sim1.seqHistSurj c.history.length _ hj with ⟨i', hi', _, hmap⟩ | ⟨_, hseg | ⟨_, hw⟩⟩
      · have hi'S : sw1.cOvl.history[i']? = some sw1.cOvl.history[i'] := List.getElem?_eq_getElem hi'
        have hocc := sim1.mapOcc i' hi' _ hi'S; rw [hmap, hj] at hocc
        have hrem := Option.some.inj hocc
        cases hco : sw1.cOvl.history[i'] with
        | delivered a0 t0 s0 =>
          rw [hco] at hrem; simp only [remapOcc, Occurrence.delivered.injEq] at hrem
          obtain ⟨rfl, rfl, _⟩ := hrem; rw [hco] at hi'S
          exact ⟨s0, i', sim1.invOvl.uniqDeliv i' s0 r h hi'S⟩
        | segment _ _ _ => rw [hco] at hrem; cases hrem
        | issued _ _ => rw [hco] at hrem; cases hrem
      · cases hseg
      · cases hw
    have hpubEq : ∀ r' s', pubDone sw1.st r' s' ↔ pubDone sw.st r' s' := by
      intro r' s'
      have hmemUnch : (let data := o.values.getD (o.transfer.src.map c.mem.cell)
          let copied := (o.transfer.dst.zip data).foldl (fun acc (p, v) => w.put acc p v) c.mem
          w.put copied (redFlagAddr (toRank r) (segOf r ⟨h.val, by omega⟩)) (.of .nat 1)).cell (inFlagAddr r' s') =
          c.mem.cell (inFlagAddr r' s') := by
        dsimp only [o, o', ringTransfer]
        by_cases hz : h.val = 0
        · simp only [hz, ↓reduceIte, Option.getD_none, List.map_cons, List.map_nil, List.zip_cons_cons,
            List.zip_nil_right, List.foldl_cons, List.foldl_nil]
          rw [w.read_other _ _ _ _ (inFlagAddr_ne_redFlagAddr _ _ _ _),
              w.read_other _ _ _ _ (fun h1 => redAddr_ne_inFlagAddr _ _ _ _ _ h1.symm),
              w.read_other _ _ _ _ (fun h1 => redAddr_ne_inFlagAddr _ _ _ _ _ h1.symm)]
        · simp only [hz, ↓reduceIte, Option.getD_none, List.map_cons, List.map_nil, List.zip_cons_cons,
            List.zip_nil_right, List.foldl_cons, List.foldl_nil]
          rw [w.read_other _ _ _ _ (inFlagAddr_ne_redFlagAddr _ _ _ _),
              w.read_other _ _ _ _ (fun h1 => redAddr_ne_inFlagAddr _ _ _ _ _ h1.symm),
              w.read_other _ _ _ _ (fun h1 => redAddr_ne_inFlagAddr _ _ _ _ _ h1.symm)]
      constructor
      · rintro ⟨q', hw', h4'⟩
        have hfl1 := sim1.invOvl.inFlagCell r' s'
        rw [inFlagVal_eq_one_iff.mpr ⟨q', hw', h4'⟩] at hfl1
        rw [← sim1.memEq] at hfl1
        have hfl0 : c.mem.cell (inFlagAddr r' s') = .of .nat 1 := by
          rw [← hmemUnch]; exact hfl1
        rw [sim.memEq, sim.invOvl.inFlagCell r' s'] at hfl0
        exact inFlagVal_eq_one_iff.mp (Option.some.inj (congrArg (·.readAs .nat) hfl0))
      · intro hp
        have hfl0 := sim.invOvl.inFlagCell r' s'
        rw [inFlagVal_eq_one_iff.mpr hp, ← sim.memEq] at hfl0
        have hfl1 : sw1.cOvl.mem.cell (inFlagAddr r' s') = .of .nat 1 := by
          rw [← sim1.memEq]
          exact hmemUnch.trans hfl0
        rw [sim1.invOvl.inFlagCell r' s'] at hfl1
        exact inFlagVal_eq_one_iff.mp (Option.some.inj (congrArg (·.readAs .nat) hfl1))
    have hdelMono : ∀ r' h' sI dI, sw.st.xfer r' h' = .delivered sI dI →
        ∃ sI' dI', sw1.st.xfer r' h' = .delivered sI' dI' := by
      intro r' h' sI dI hd0
      obtain ⟨hdGet, _, _⟩ := sim.invOvl.histXferDeliv r' h' sI dI hd0
      have hdSeq := sim.mapOcc dI (List.getElem?_eq_some_iff.mp hdGet).1 _ hdGet
      have hd1 : (c.history ++ [.delivered (ring r) (ringTransfer r h) (sw.idxMap sIdx)])[sw.idxMap dI]? =
          some (.delivered (ring r') (ringTransfer r' h') (sw.idxMap sI)) := by
        rw [List.getElem?_append_left (sim.mapBound dI (List.getElem?_eq_some_iff.mp hdGet).1)]; exact hdSeq
      rcases sim1.seqHistSurj (sw.idxMap dI) _ hd1 with ⟨i', hi', _, hmap⟩ | ⟨_, hseg | ⟨_, hw⟩⟩
      · have hi'S : sw1.cOvl.history[i']? = some sw1.cOvl.history[i'] := List.getElem?_eq_getElem hi'
        have hocc := sim1.mapOcc i' hi' _ hi'S; rw [hmap, hd1] at hocc
        have hrem := Option.some.inj hocc
        cases hco : sw1.cOvl.history[i'] with
        | delivered a0 t0 s0 =>
          rw [hco] at hrem; simp only [remapOcc, Occurrence.delivered.injEq] at hrem
          obtain ⟨rfl, rfl, _⟩ := hrem; rw [hco] at hi'S
          exact ⟨s0, i', sim1.invOvl.uniqDeliv i' s0 r' h' hi'S⟩
        | segment _ _ _ => rw [hco] at hrem; cases hrem
        | issued _ _ => rw [hco] at hrem; cases hrem
      · cases hseg
      · cases hw
    exact ⟨[.delivery o.start], _, sw1, .cons hstp (.nil _), sim1, hdel1, hpcPEq, hpubEq, hseqPhEq,
      fun r' h' ⟨sI, dI, hd0⟩ => hdelMono r' h' sI dI hd0⟩

/-- Helper: advance `ring r` in `seqLaunch` up to target phase `tgt ≤ 21`. -/
private theorem advance_seq_ring {w vals init c sw}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (sim : SimAt w vals init c sw) (r : Fin 4) (tgt : Nat) (htgt : tgt ≤ 21)
    (hpub : ∀ r' s', pubDone sw.st r' s')
    (hdelNeed : ∀ k : Fin 3, 12 + 4 * k.val ≤ tgt → ∃ sI dI, sw.st.xfer (fromRank r) k = .delivered sI dI) :
    ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
      tgt ≤ (sw'.seqPh r).val ∧
      (∀ r' s' q', sw'.st.stP r' s' q' = sw.st.stP r' s' q') ∧
      (∀ r' s', pubDone sw'.st r' s') ∧
      (∀ r', (sw.seqPh r').val ≤ (sw'.seqPh r').val) ∧
      (∀ r' h', (∃ sI dI, sw.st.xfer r' h' = .delivered sI dI) →
        ∃ sI' dI', sw'.st.xfer r' h' = .delivered sI' dI') := by
  suffices ∀ (fuel : Nat) {c sw}, SimAt w vals init c sw → tgt - (sw.seqPh r).val ≤ fuel →
      (∀ r' s', pubDone sw.st r' s') →
      (∀ k : Fin 3, 12 + 4 * k.val ≤ tgt → ∃ sI dI, sw.st.xfer (fromRank r) k = .delivered sI dI) →
      ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
        tgt ≤ (sw'.seqPh r).val ∧
        (∀ r' s' q', sw'.st.stP r' s' q' = sw.st.stP r' s' q') ∧
        (∀ r' s', pubDone sw'.st r' s') ∧
        (∀ r', (sw.seqPh r').val ≤ (sw'.seqPh r').val) ∧
        (∀ r' h', (∃ sI dI, sw.st.xfer r' h' = .delivered sI dI) →
          ∃ sI' dI', sw'.st.xfer r' h' = .delivered sI' dI') by
    exact this 21 sim (by omega) hpub hdelNeed
  intro fuel
  induction fuel with
  | zero =>
    intro c sw sim hle hpub _
    exact ⟨[], c, sw, .nil _, sim, by omega, fun _ _ _ => rfl, hpub, fun _ => le_refl _, fun _ _ h => h⟩
  | succ fuel ih =>
    intro c sw sim hle hpub hdelNeed
    by_cases hdone : tgt ≤ (sw.seqPh r).val
    · exact ⟨[], c, sw, .nil _, sim, hdone, fun _ _ _ => rfl, hpub, fun _ => le_refl _, fun _ _ h => h⟩
    · have hltTgt : (sw.seqPh r).val < tgt := Nat.lt_of_not_ge hdone
      have hpc := sim.pcRing r
      have hstpEx : ∃ c1, step (seqLaunch w vals) c (.agent (ring r)) c1 := by
        have hWI : ∀ (k : Fin 4) (kCont : List (Option MemCell) → SeqPC),
            c.pc (ring r) = some (.waiting (waitInEmit r (segOf r k)) [] kCont) →
            ∃ c1, step (seqLaunch w vals) c (.agent (ring r)) c1 := by
          intro k kCont hpcW
          have hfl : c.mem.cell (inFlagAddr r (segOf r k)) = .of .nat 1 := by
            rw [sim.memEq, sim.invOvl.inFlagCell, inFlagVal_eq_one_iff.mpr (hpub r (segOf r k))]
          exact seq_fire_singleton hpcW rfl
            (fun _ _ _ hm => by simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl)
            (fun _ _ _ hm => by simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
                                exact not_inFlight_nonRed_seq sim (fun _ _ _ h => redAddr_ne_inFlagAddr _ _ _ _ _ h.symm))
            (by simp [PendingFence, waitInEmit])
            (Fire.wait (ring r) (.word (inFlagAddr r (segOf r k))) .eq 1 (.atomic .gpu .acquire) 1
              (by rw [Machine.count?, hfl]; rfl) (by simp [Cmp.holds]))
        have hWR : ∀ (k : Fin 3) (kCont : List (Option MemCell) → SeqPC),
            12 + 4 * k.val ≤ tgt →
            c.pc (ring r) = some (.waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] kCont) →
            ∃ c1, step (seqLaunch w vals) c (.agent (ring r)) c1 := by
          intro k kCont hneed hpcW
          obtain ⟨sI, dI, hdel⟩ := hdelNeed k hneed
          have hrf : c.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 1 := by
            rw [sim.memEq]; have h0 := sim.invOvl.redFlagCell r k; rw [hdel] at h0; exact h0
          exact seq_fire_singleton hpcW rfl
            (fun _ _ _ hm => by simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl)
            (fun _ _ _ hm => by simp [waitRedEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm
                                exact not_inFlight_nonRed_seq sim (fun _ _ _ h => redAddr_ne_redFlagAddr _ _ _ _ _ h.symm))
            (by simp [PendingFence, waitRedEmit])
            (Fire.wait (ring r) (.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) .eq 1 (.shmem .acquire) 1
              (by rw [Machine.count?, hrf]; rfl) (by simp [Cmp.holds]))
        have hPut : ∀ (h : Fin 3) (kCont : List (Option MemCell) → SeqPC),
            c.pc (ring r) = some (.waiting (putEmit r h) [] kCont) →
            ∃ c1, step (seqLaunch w vals) c (.agent (ring r)) c1 := fun h kCont hpcW =>
          seq_fire_singleton hpcW rfl
            (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
            (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
            (by simp [PendingFence, putEmit])
            (Fire.initiate (ring r) (ringTransfer r h) (by fin_cases h <;> simp [ringTransfer]))
        generalize hp0 : sw.seqPh r = p0 at hpc hltTgt
        fin_cases p0 <;> dsimp at hp0 hltTgt
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl)
        · exact hWI ⟨0, by decide⟩ _ hpc
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl)
        · exact hWI ⟨1, by decide⟩ _ hpc
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl)
        · exact hWI ⟨2, by decide⟩ _ hpc
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl)
        · exact hWI ⟨3, by decide⟩ _ hpc
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl)
        · exact hPut ⟨0, by decide⟩ _ hpc
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl)
        · exact hWR ⟨0, by decide⟩ _ (by dsimp; omega) hpc
        · exact seq_step_k21 sim hpc (by rw [hp0]; rfl)
        · exact hPut ⟨1, by decide⟩ _ hpc
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl)
        · exact hWR ⟨1, by decide⟩ _ (by dsimp; omega) hpc
        · exact seq_step_k21 sim hpc (by rw [hp0]; rfl)
        · exact hPut ⟨2, by decide⟩ _ hpc
        · exact seq_step_idle hpc (by rw [seqLaunch_prog_ring]; rfl)
        · exact hWR ⟨2, by decide⟩ _ (by dsimp; omega) hpc
        · exact seq_step_k21 sim hpc (by rw [hp0]; rfl)
        · omega
      obtain ⟨c1, stp⟩ := hstpEx
      obtain ⟨sw1, sim1⟩ := sim_step hClr hEnv sim stp
      have hstPEq : ∀ r' s' q', sw1.st.stP r' s' q' = sw.st.stP r' s' q' := by
        intro r' s' q'
        have hpc1 : c1.pc (prod r' s' q') = c.pc (prod r' s' q') := by
          cases stp <;> simp [Function.update_of_ne (prod_ne_ring r' s' r q')]
        exact seqProdPC_inj ((sim1.pcProd r' s' q').symm.trans (hpc1.trans (sim.pcProd r' s' q')))
      have hotherR : ∀ r', r' ≠ r → sw1.seqPh r' = sw.seqPh r' := by
        intro r' hne
        have hpc1 : c1.pc (ring r') = c.pc (ring r') := by
          cases stp <;> simp [Function.update_of_ne (fun h => hne (ring_inj h))]
        exact seqRingPC_inj ((sim1.pcRing r').symm.trans (hpc1.trans (sim.pcRing r')))
      have hselfInc : (sw1.seqPh r).val = (sw.seqPh r).val + 1 := by
        have hpc1 := sim1.pcRing r
        cases stp with
        | segment atPC _ _ _ _ =>
          dsimp only at hpc1; rw [Function.update_self, seqLaunch_prog_ring] at hpc1
          rw [atPC] at hpc
          generalize hp0 : sw.seqPh r = p0 at hpc hltTgt
          fin_cases p0 <;> dsimp at hp0 hltTgt <;> simp [seqRingPC] at hpc
          all_goals
            subst hpc
            have hlt22 : (sw.seqPh r).val + 1 < 22 := by omega
            have hnext : seqRingPC r (sw1.seqPh r) = seqRingPC r ⟨(sw.seqPh r).val + 1, hlt22⟩ := by
              rw [← hpc1]; revert hlt22; rw [hp0]; intro _; rfl
            have h1 := seqRingPC_inj hnext; rw [h1]; dsimp; rw [hp0]; rfl
        | fire atPC _ _ =>
          dsimp only at hpc1; rw [Function.update_self] at hpc1
          rw [atPC] at hpc
          generalize hp0 : sw.seqPh r = p0 at hpc hltTgt
          fin_cases p0 <;> dsimp at hp0 hltTgt <;> simp [seqRingPC] at hpc
          all_goals
            obtain ⟨_, _, rfl⟩ := hpc
            have hlt22 : (sw.seqPh r).val + 1 < 22 := by omega
            have hnext : seqRingPC r (sw1.seqPh r) = seqRingPC r ⟨(sw.seqPh r).val + 1, hlt22⟩ := by
              rw [← hpc1]; revert hlt22; rw [hp0]; intro _; rfl
            have h1 := seqRingPC_inj hnext; rw [h1]; dsimp; rw [hp0]; rfl
      have hpub1 : ∀ r' s', pubDone sw1.st r' s' := by
        intro r' s'
        obtain ⟨q', j', hj', _⟩ := sim.invOvl.histPubSet r' s' (hpub r' s')
        have hseqJ := sim.mapOcc j' (List.getElem?_eq_some_iff.mp hj').1 _ hj'
        have hpref : ∃ extra, c1.history = c.history ++ extra := by
          have hfgPref : ∀ {a m1 es m2 vs}, FireGroup (seqLaunch w vals) a m1 es m2 vs → ∃ ex, m2.history = m1.history ++ ex := by
            intro a m1 es m2 vs fg
            induction fg with
            | nil => exact ⟨[], by simp⟩
            | cons _ _ _ _ _ ihf => obtain ⟨ex, hEq⟩ := ihf; exact ⟨_ :: ex, by simpa [List.append_assoc] using hEq⟩
          have hgen : ∀ ch, step (seqLaunch w vals) c ch c1 → ∃ extra, c1.history = c.history ++ extra := by
            intro ch hst
            cases hst with
            | segment _ _ _ _ _ => exact ⟨_, rfl⟩
            | fire _ _ fg => exact hfgPref fg
            | deliver _ _ _ _ _ _ _ => exact ⟨_, rfl⟩
          exact hgen _ stp
        obtain ⟨extra, hEq⟩ := hpref
        have hj1 : c1.history[sw.idxMap j']? = some (.issued (prod r' s' q') (prodSetEmit r' s' q')) := by
          rw [hEq, List.getElem?_append_left (sim.mapBound j' (List.getElem?_eq_some_iff.mp hj').1)]; exact hseqJ
        rcases sim1.seqHistSurj (sw.idxMap j') _ hj1 with ⟨i', hi', _, hmap⟩ | ⟨_, hseg | ⟨_, hw⟩⟩
        · have hi'S : sw1.cOvl.history[i']? = some sw1.cOvl.history[i'] := List.getElem?_eq_getElem hi'
          have hocc := sim1.mapOcc i' hi' _ hi'S; rw [hmap, hj1] at hocc
          have hrem := Option.some.inj hocc
          cases hco : sw1.cOvl.history[i'] with
          | issued a0 e0 =>
            rw [hco] at hrem; simp only [remapOcc] at hrem; rw [← hrem] at hco; rw [hco] at hi'S
            obtain ⟨hw, h4⟩ := sim1.invOvl.uniqPubSet i' r' s' q' hi'S
            exact ⟨q', hw, h4⟩
          | segment _ _ _ => rw [hco] at hrem; cases hrem
          | delivered _ _ _ => rw [hco] at hrem; cases hrem
        · cases hseg
        · simp only [Occurrence.issued.injEq] at hw; exact (prod_ne_ring _ _ _ _ hw.1).elim
      have hdelMono : ∀ r' h', (∃ sI dI, sw.st.xfer r' h' = .delivered sI dI) →
          ∃ sI' dI', sw1.st.xfer r' h' = .delivered sI' dI' := by
        rintro r' h' ⟨sI, dI, hd0⟩
        obtain ⟨hdGet, _, _⟩ := sim.invOvl.histXferDeliv r' h' sI dI hd0
        have hdSeq := sim.mapOcc dI (List.getElem?_eq_some_iff.mp hdGet).1 _ hdGet
        have hpref : ∃ extra, c1.history = c.history ++ extra := by
          have hfgPref : ∀ {a m1 es m2 vs}, FireGroup (seqLaunch w vals) a m1 es m2 vs → ∃ ex, m2.history = m1.history ++ ex := by
            intro a m1 es m2 vs fg
            induction fg with
            | nil => exact ⟨[], by simp⟩
            | cons _ _ _ _ _ ihf => obtain ⟨ex, hEq⟩ := ihf; exact ⟨_ :: ex, by simpa [List.append_assoc] using hEq⟩
          have hgen : ∀ ch, step (seqLaunch w vals) c ch c1 → ∃ extra, c1.history = c.history ++ extra := by
            intro ch hst
            cases hst with
            | segment _ _ _ _ _ => exact ⟨_, rfl⟩
            | fire _ _ fg => exact hfgPref fg
            | deliver _ _ _ _ _ _ _ => exact ⟨_, rfl⟩
          exact hgen _ stp
        obtain ⟨extra, hEq⟩ := hpref
        have hd1 : c1.history[sw.idxMap dI]? = some (.delivered (ring r') (ringTransfer r' h') (sw.idxMap sI)) := by
          rw [hEq, List.getElem?_append_left (sim.mapBound dI (List.getElem?_eq_some_iff.mp hdGet).1)]; exact hdSeq
        rcases sim1.seqHistSurj (sw.idxMap dI) _ hd1 with ⟨i', hi', _, hmap⟩ | ⟨_, hseg | ⟨_, hw⟩⟩
        · have hi'S : sw1.cOvl.history[i']? = some sw1.cOvl.history[i'] := List.getElem?_eq_getElem hi'
          have hocc := sim1.mapOcc i' hi' _ hi'S; rw [hmap, hd1] at hocc
          have hrem := Option.some.inj hocc
          cases hco : sw1.cOvl.history[i'] with
          | delivered a0 t0 s0 =>
            rw [hco] at hrem; simp only [remapOcc, Occurrence.delivered.injEq] at hrem
            obtain ⟨rfl, rfl, _⟩ := hrem; rw [hco] at hi'S
            exact ⟨s0, i', sim1.invOvl.uniqDeliv i' s0 r' h' hi'S⟩
          | segment _ _ _ => rw [hco] at hrem; cases hrem
          | issued _ _ => rw [hco] at hrem; cases hrem
        · cases hseg
        · cases hw
      obtain ⟨rest, c', sw', hrun, sim', hge, hP', hpub', hR', hdel'⟩ :=
        ih sim1 (by omega) hpub1 (fun k hk => hdelMono _ _ (hdelNeed k hk))
      refine ⟨.agent (ring r) :: rest, c', sw', .cons stp hrun, sim', hge,
        fun r' s' q' => (hP' r' s' q').trans (hstPEq r' s' q'), hpub',
        fun r' => ?_, fun r' h' hd => hdel' r' h' (hdelMono r' h' hd)⟩
      by_cases hr' : r' = r
      · subst hr'; have := hR' r'; omega
      · rw [← hotherR r' hr']; exact hR' r'

private theorem advance_all_seq_rings {w vals init c sw}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (sim : SimAt w vals init c sw) (tgt : Nat) (htgt : tgt ≤ 21)
    (hpub : ∀ r s, pubDone sw.st r s)
    (hdelNeed : ∀ (r : Fin 4) (k : Fin 3), 12 + 4 * k.val ≤ tgt → ∃ sI dI, sw.st.xfer r k = .delivered sI dI) :
    ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
      (∀ r, tgt ≤ (sw'.seqPh r).val) ∧
      (∀ r s q, sw'.st.stP r s q = sw.st.stP r s q) ∧
      (∀ r s, pubDone sw'.st r s) ∧
      (∀ r h, (∃ sI dI, sw.st.xfer r h = .delivered sI dI) →
        ∃ sI' dI', sw'.st.xfer r h = .delivered sI' dI') := by
  obtain ⟨s0, c0, sw0, r0, sim0, hge0, hP0, hpub0, hR0, hd0⟩ :=
    advance_seq_ring hClr hEnv sim ⟨0, by decide⟩ tgt htgt hpub (fun k hk => hdelNeed _ k hk)
  obtain ⟨s1, c1, sw1, r1, sim1, hge1, hP1, hpub1, hR1, hd1⟩ :=
    advance_seq_ring hClr hEnv sim0 ⟨1, by decide⟩ tgt htgt hpub0 (fun k hk => hd0 _ _ (hdelNeed _ k hk))
  obtain ⟨s2, c2, sw2, r2, sim2, hge2, hP2, hpub2, hR2, hd2⟩ :=
    advance_seq_ring hClr hEnv sim1 ⟨2, by decide⟩ tgt htgt hpub1 (fun k hk => hd1 _ _ (hd0 _ _ (hdelNeed _ k hk)))
  obtain ⟨s3, c3, sw3, r3, sim3, hge3, hP3, hpub3, hR3, hd3⟩ :=
    advance_seq_ring hClr hEnv sim2 ⟨3, by decide⟩ tgt htgt hpub2 (fun k hk => hd2 _ _ (hd1 _ _ (hd0 _ _ (hdelNeed _ k hk))))
  refine ⟨s0 ++ s1 ++ s2 ++ s3, c3, sw3,
    run_append_seq (run_append_seq (run_append_seq r0 r1) r2) r3, sim3, fun r => ?_,
    fun r s q => (hP3 r s q).trans ((hP2 r s q).trans ((hP1 r s q).trans (hP0 r s q))), hpub3,
    fun r h hd => hd3 _ _ (hd2 _ _ (hd1 _ _ (hd0 _ _ hd)))⟩
  fin_cases r
  · exact Nat.le_trans hge0 (Nat.le_trans (hR1 _) (Nat.le_trans (hR2 _) (hR3 _)))
  · exact Nat.le_trans hge1 (Nat.le_trans (hR2 _) (hR3 _))
  · exact Nat.le_trans hge2 (hR3 _)
  · exact hge3

private theorem deliver_all_seq_stage {w vals init c sw}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (sim : SimAt w vals init c sw) (h : Fin 3)
    (hstarted : ∀ r, 10 + 4 * h.val ≤ (sw.seqPh r).val) :
    ∃ rest c' sw', Run (seqLaunch w vals) c rest c' ∧ SimAt w vals init c' sw' ∧
      (∀ r, ∃ sI dI, sw'.st.xfer r h = .delivered sI dI) ∧
      (∀ r s q, sw'.st.stP r s q = sw.st.stP r s q) ∧
      (∀ r s, pubDone sw'.st r s ↔ pubDone sw.st r s) ∧
      (∀ r, sw'.seqPh r = sw.seqPh r) ∧
      (∀ r h', (∃ sI dI, sw.st.xfer r h' = .delivered sI dI) →
        ∃ sI' dI', sw'.st.xfer r h' = .delivered sI' dI') := by
  obtain ⟨s0, c0, sw0, r0, sim0, hd0, hP0, hpub0, hR0, hm0⟩ :=
    deliver_seq_if_inFlight hClr hEnv sim ⟨0, by decide⟩ h (hstarted _)
  obtain ⟨s1, c1, sw1, r1, sim1, hd1, hP1, hpub1, hR1, hm1⟩ :=
    deliver_seq_if_inFlight hClr hEnv sim0 ⟨1, by decide⟩ h (by rw [hR0]; exact hstarted _)
  obtain ⟨s2, c2, sw2, r2, sim2, hd2, hP2, hpub2, hR2, hm2⟩ :=
    deliver_seq_if_inFlight hClr hEnv sim1 ⟨2, by decide⟩ h (by rw [hR1, hR0]; exact hstarted _)
  obtain ⟨s3, c3, sw3, r3, sim3, hd3, hP3, hpub3, hR3, hm3⟩ :=
    deliver_seq_if_inFlight hClr hEnv sim2 ⟨3, by decide⟩ h (by rw [hR2, hR1, hR0]; exact hstarted _)
  refine ⟨s0 ++ s1 ++ s2 ++ s3, c3, sw3,
    run_append_seq (run_append_seq (run_append_seq r0 r1) r2) r3, sim3, fun r => ?_,
    fun r s q => (hP3 r s q).trans ((hP2 r s q).trans ((hP1 r s q).trans (hP0 r s q))),
    fun r s => (hpub3 r s).trans ((hpub2 r s).trans ((hpub1 r s).trans (hpub0 r s))),
    fun r => (hR3 r).trans ((hR2 r).trans ((hR1 r).trans (hR0 r))),
    fun r h' hd => hm3 _ _ (hm2 _ _ (hm1 _ _ (hm0 _ _ hd)))⟩
  fin_cases r
  · exact hm3 _ _ (hm2 _ _ (hm1 _ _ hd0))
  · exact hm3 _ _ (hm2 _ _ hd1)
  · exact hm3 _ _ hd2
  · exact hd3

/-- Deadlock freedom from every reachable prefix (`CanCompleteFromEveryPrefix`) for `seqLaunch`. -/
theorem seq_can_complete_from_every_prefix {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    CanCompleteFromEveryPrefix (seqLaunch w vals) init := by
  intro sched f run
  obtain ⟨sw0, sim0⟩ := seq_sim_overlapped hClr hEnv run
  obtain ⟨sA, cA, swA, rA, simA, hPA5, hpubA⟩ := retire_all_seq_prods hClr hEnv sim0
  obtain ⟨sB0, cB0, swB0, rB0, simB0, hR10, hPB0, hpubB0, _⟩ :=
    advance_all_seq_rings hClr hEnv simA 10 (by decide) hpubA (fun _ k hk => by fin_cases k <;> omega)
  obtain ⟨sD0, cD0, swD0, rD0, simD0, hDel0, hPD0, hpubD0, hRD0, _⟩ :=
    deliver_all_seq_stage hClr hEnv simB0 ⟨0, by decide⟩ (fun r => by dsimp; exact hR10 r)
  obtain ⟨sB1, cB1, swB1, rB1, simB1, hR14, hPB1, hpubB1, hDel0B1⟩ :=
    advance_all_seq_rings hClr hEnv simD0 14 (by decide) (fun r s => (hpubD0 r s).mpr (hpubB0 r s))
      (fun r ⟨k, hkLt⟩ hk => match k with | 0 => hDel0 r | 1 => by simp at hk | 2 => by simp at hk)
  obtain ⟨sD1, cD1, swD1, rD1, simD1, hDel1, hPD1, hpubD1, hRD1, hDel0D1⟩ :=
    deliver_all_seq_stage hClr hEnv simB1 ⟨1, by decide⟩ (fun r => by dsimp; exact hR14 r)
  obtain ⟨sB2, cB2, swB2, rB2, simB2, hR18, hPB2, hpubB2, hDel01B2⟩ :=
    advance_all_seq_rings hClr hEnv simD1 18 (by decide) (fun r s => (hpubD1 r s).mpr (hpubB1 r s))
      (fun r ⟨k, hkLt⟩ hk => match k with
        | 0 => hDel0D1 _ _ (hDel0B1 _ _ (hDel0 r))
        | 1 => hDel1 r
        | 2 => by simp at hk)
  obtain ⟨sD2, cD2, swD2, rD2, simD2, hDel2, hPD2, hpubD2, hRD2, hDel01D2⟩ :=
    deliver_all_seq_stage hClr hEnv simB2 ⟨2, by decide⟩ (fun r => by dsimp; exact hR18 r)
  obtain ⟨sB3, cB3, swB3, rB3, simB3, hR21, hPB3, _, hDelAll⟩ :=
    advance_all_seq_rings hClr hEnv simD2 21 (by decide) (fun r s => (hpubD2 r s).mpr (hpubB2 r s))
      (fun r k _ => by
        fin_cases k
        · exact hDel01D2 _ _ (hDel01B2 _ _ (hDel0D1 _ _ (hDel0B1 _ _ (hDel0 r))))
        · exact hDel01D2 _ _ (hDel01B2 _ _ (hDel1 r))
        · exact hDel2 r)
  refine ⟨sA ++ sB0 ++ sD0 ++ sB1 ++ sD1 ++ sB2 ++ sD2 ++ sB3, cB3,
    run_append_seq (run_append_seq (run_append_seq (run_append_seq (run_append_seq (run_append_seq (run_append_seq rA rB0) rD0) rB1) rD1) rB2) rD2) rB3,
    ?_, ?_⟩
  · intro a
    cases hp : prodLookup a with
    | some u =>
      rcases u with ⟨r, s, q⟩
      have haEq := prodLookup_eq_some hp; subst haEq
      have h5 : (swB3.st.stP r s q).val = 5 := by
        rw [hPB3, hPD2, hPB2, hPD1, hPB1, hPD0, hPB0]; exact hPA5 r s q
      rw [simB3.pcProd r s q, show swB3.st.stP r s q = ⟨5, by decide⟩ from Fin.ext h5]; rfl
    | none =>
      cases hr : ringLookup a with
      | some r =>
        have haEq := ringLookup_eq_some hr; subst haEq
        have h21 : swB3.seqPh r = ⟨21, by decide⟩ :=
          Fin.ext (by have := (swB3.seqPh r).isLt; have := hR21 r; dsimp; omega)
        rw [simB3.pcRing r, h21]; rfl
      | none =>
        exact simB3.pcOther a (fun r s q h => by subst h; rw [prodLookup_prod] at hp; cases hp)
          (fun r h => by subst h; rw [ringLookup_ring] at hr; cases hr)
  · intro o hoMem
    rw [simB3.pendingEq] at hoMem
    obtain ⟨o', ho'Mem, rfl⟩ := List.mem_map.mp hoMem
    obtain ⟨r, h, sI, hinf, _⟩ := (simB3.invOvl.pendingMem o').mp ho'Mem
    fin_cases h
    · obtain ⟨_, _, h0⟩ := hDelAll r ⟨0, by decide⟩ (hDel01D2 _ _ (hDel01B2 _ _ (hDel0D1 _ _ (hDel0B1 _ _ (hDel0 r)))))
      rw [h0] at hinf; cases hinf
    · obtain ⟨_, _, h1⟩ := hDelAll r ⟨1, by decide⟩ (hDel01D2 _ _ (hDel01B2 _ _ (hDel1 r)))
      rw [h1] at hinf; cases hinf
    · obtain ⟨_, _, h2⟩ := hDelAll r ⟨2, by decide⟩ (hDel2 r)
      rw [h2] at hinf; cases hinf

/-- Race-free completion (`Completes`) for `seqLaunch`. -/
theorem seq_completes {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    Completes (seqLaunch w vals) init := by
  obtain ⟨sched, final, run, done_⟩ := seq_can_complete_from_every_prefix hClr hEnv [] _ (.nil _)
  exact ⟨sched, final, run, done_, seq_drf hClr hEnv sched final run⟩

/-! ## Headline Multi-Rank All-Schedules Equivalence Theorems (`#256`, V3.8) -/

/-- Post-GEMM shard entries computed from rank-local `A` (`[4*1, K]`) and `B` (`[K, 2]`). -/
def gemmVals {K : Nat} (A : RankTensor 4 (TileIndex [4 * 1, K])) (B : RankTensor 4 (TileIndex [K, 2])) :
    Fin 4 → Fin 4 → Bool → ℝ :=
  fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)

/-- Canonical output-cell observer reading all 8 final S3 `bf16` output cells
`outAddr r q` across all 4 ranks and both columns. -/
def observeOutputs (m : Addr → MemCell) (r : Fin 4) (q : Bool) : MemCell :=
  m (outAddr r q)

/-- **Headline Theorem (`#256`, V3.8): Multi-rank all-schedules equivalence of
overlapped T08 GEMM+RS (`RingHandoff.launch`) and non-overlapped GEMM then
reduce-scatter (`seqLaunch`)** on the signed T08 single-node `N = 4` shape.

Establishes for both launches:
- `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`
- `DistEquiv` for every output-and-frame observer (and in particular `observeOutputs`)
- Exact cell-for-cell agreement across **every** pair of complete schedules of
  both launches on all 8 output cells `outAddr r q`, equal to signed S7
  `gemmReduceScatter (fun r' _ => ringOrder r') A B` (and to the exact cross-rank
  contraction sum), plus exact frame agreement on every untouched cell outside
  `WrittenByRing`. -/
theorem gemm_rs_overlap_equiv {K : Nat} (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, K]))
    (B : RankTensor 4 (TileIndex [K, 2]))
    (init : DistState)
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let ovl := RingHandoff.launch w (gemmVals A B)
    let seq := seqLaunch w (gemmVals A B)
    (SoundLaunch ovl ∧ DRF ovl init ∧ Safe ovl init ∧
      CanCompleteFromEveryPrefix ovl init ∧ Completes ovl init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ovl seq init observeOutputs ∧
    (∀ {O : Type} (observe : (Addr → MemCell) → O),
      (∀ m1 m2, (∀ r q, m1 (outAddr r q) = m2 (outAddr r q)) →
        (∀ p, ¬ WrittenByRing p → m1 p = m2 p) → observe m1 = observe m2) →
      DistEquiv ovl seq init observe) ∧
    (∀ sched₁ f₁ sched₂ f₂,
      Run ovl (ovl.initial init) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial init) sched₂ f₂ → Complete f₂ →
      (∀ (r : Fin 4) (q : Bool),
        f₁.mem.cell (outAddr r q) = f₂.mem.cell (outAddr r q) ∧
        f₁.mem.cell (outAddr r q) =
          .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r
            (⟨0, by decide⟩, colFin q, PUnit.unit))) ∧
        f₁.mem.cell (outAddr r q) =
          .of .bf16 (some (∑ p : Fin 4, ∑ k : Fin K,
            A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
              B p (k, colFin q, PUnit.unit)))) ∧
      (∀ p, ¬ WrittenByRing p → f₁.mem.cell p = f₂.mem.cell p)) := by
  intro ovl seq
  have hOvlSafe : Safe ovl init :=
    ⟨sound_launch w (gemmVals A B), ring_drf hClr hEnv, fun _ _ r => ring_no_fault hClr hEnv r⟩
  have hOvlComp : Completes ovl init := ring_completes hClr hEnv hA24
  have hSeqSafe : Safe seq init := seq_safe hClr hEnv
  have hSeqComp : Completes seq init := seq_completes hClr hEnv
  have hAllEq : ∀ sched₁ f₁ sched₂ f₂,
      Run ovl (ovl.initial init) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial init) sched₂ f₂ → Complete f₂ →
      (∀ (r : Fin 4) (q : Bool),
        f₁.mem.cell (outAddr r q) = f₂.mem.cell (outAddr r q) ∧
        f₁.mem.cell (outAddr r q) =
          .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r
            (⟨0, by decide⟩, colFin q, PUnit.unit))) ∧
        f₁.mem.cell (outAddr r q) =
          .of .bf16 (some (∑ p : Fin 4, ∑ k : Fin K,
            A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
              B p (k, colFin q, PUnit.unit)))) ∧
      (∀ p, ¬ WrittenByRing p → f₁.mem.cell p = f₂.mem.cell p) := by
    intro s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂
    obtain ⟨hOut1, hFr1⟩ := ring_gemm_reduce_scatter w A B init hClr hEnv r₁ d₁
    obtain ⟨hOut2, hFr2⟩ := seq_post hClr hEnv r₂ d₂
    refine ⟨fun r q => ?_, fun p hp => by rw [hFr1 p hp, hFr2 p hp]⟩
    have h1 := hOut1 r q
    have h2 : f₂.mem.cell (outAddr r q) =
        .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r
          (⟨0, by decide⟩, colFin q, PUnit.unit))) := hOut2 r q
    exact ⟨h1.1.trans h2.symm, h1.1, h1.2⟩
  have hDistGen : ∀ {O : Type} (observe : (Addr → MemCell) → O),
      (∀ m1 m2, (∀ r q, m1 (outAddr r q) = m2 (outAddr r q)) →
        (∀ p, ¬ WrittenByRing p → m1 p = m2 p) → observe m1 = observe m2) →
      DistEquiv ovl seq init observe := by
    intro O observe hobs out
    constructor
    · rintro ⟨s₁, f₁, r₁, d₁, ho₁⟩
      obtain ⟨s₂, f₂, r₂, d₂, _⟩ := hSeqComp
      obtain ⟨hEqOut, hEqFr⟩ := hAllEq s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂
      exact ⟨s₂, f₂, r₂, d₂, (hobs f₁.mem.cell f₂.mem.cell (fun r q => (hEqOut r q).1) hEqFr).symm.trans ho₁⟩
    · rintro ⟨s₂, f₂, r₂, d₂, ho₂⟩
      obtain ⟨s₁, f₁, r₁, d₁, _⟩ := hOvlComp
      obtain ⟨hEqOut, hEqFr⟩ := hAllEq s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂
      exact ⟨s₁, f₁, r₁, d₁, (hobs f₁.mem.cell f₂.mem.cell (fun r q => (hEqOut r q).1) hEqFr).trans ho₂⟩
  refine ⟨⟨sound_launch w _, ring_drf hClr hEnv, hOvlSafe,
      ring_can_complete_from_every_prefix hClr hEnv, hOvlComp⟩,
    ⟨seq_sound_launch w _, seq_drf hClr hEnv, hSeqSafe,
      seq_can_complete_from_every_prefix hClr hEnv, hSeqComp⟩,
    hDistGen observeOutputs (fun m1 m2 hm _ => funext fun r => funext fun q => hm r q),
    @hDistGen, hAllEq⟩

/-- Two-column RHS lift extending `T08.Overlap.rhs b0` (column 0) with a second column `b1`. -/
def rhs2 {K : Nat} (b0 b1 : Fin 4 → Fin K → Rat) : RankTensor 4 (TileIndex [K, 2]) :=
  fun q i => if i.2.1.val = 0 then (b0 q i.1 : ℝ) else (b1 q i.1 : ℝ)

/-- **Headline Bridge to `T08.Overlap.consumer_gemm_reduce_scatter`**:
On `(T08.Overlap.lhs a, rhs2 b0 b1)`, every complete schedule of BOTH the
overlapped T08 launch (`ovl`) and the non-overlapped sequential launch (`seq`)
produces column-0 outputs equal to `gemmReduceScatter T08.Overlap.tree (T08.Overlap.lhs a) (T08.Overlap.rhs b0) r (0, 0, ())`
on all 4 ranks — the exact mathematical specification certified by
`T08.Overlap.consumer_gemm_reduce_scatter`! -/
theorem gemm_rs_overlap_matches_t08_correct {K : Nat} (w : CellWrites)
    (a : Fin 4 → Fin 4 → Fin K → Rat) (b0 b1 : Fin 4 → Fin K → Rat)
    (init : DistState) (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let ovl := RingHandoff.launch w (gemmVals (T08.Overlap.lhs a) (rhs2 b0 b1))
    let seq := seqLaunch w (gemmVals (T08.Overlap.lhs a) (rhs2 b0 b1))
    DistEquiv ovl seq init observeOutputs ∧
    (∀ sched₁ f₁ sched₂ f₂,
      Run ovl (ovl.initial init) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial init) sched₂ f₂ → Complete f₂ →
      ∀ r : Fin 4,
        f₁.mem.cell (outAddr r Bool.false) = f₂.mem.cell (outAddr r Bool.false) ∧
        f₁.mem.cell (outAddr r Bool.false) =
          .of .bf16 (some (gemmReduceScatter T08.Overlap.tree
            (T08.Overlap.lhs a) (T08.Overlap.rhs b0) r (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)))) := by
  intro ovl seq
  obtain ⟨_, _, hDist, _, hAllEq⟩ :=
    gemm_rs_overlap_equiv w (T08.Overlap.lhs a) (rhs2 b0 b1) init hClr hEnv hA24
  refine ⟨hDist, fun s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂ r => ?_⟩
  obtain ⟨hEq, _, hSum⟩ := (hAllEq s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂).1 r Bool.false
  refine ⟨hEq, hSum.trans ?_⟩
  congr 1; congr 1
  rw [gemmReduceScatter_apply (order := T08.Overlap.tree), T08.Overlap.tree,
      VeriTile.Tests.T06Order.allSources (nodes := 2) (locals := 2) r]
  apply Finset.sum_congr rfl; intro p _
  apply Finset.sum_congr rfl; intro k _
  simp [T08.Overlap.lhs, T08.Overlap.rhs, rhs2, colFin]

/-- Direct composition linking `gemm_rs_overlap_equiv` to the unsigned `T08.Overlap.consumer_gemm_reduce_scatter`:
when the signed `LocalExact`/`NodeExact` BF16 exactness premises hold,
every complete run of `ovl`, every complete run of `seq`, and every complete run of
T06's `FourStream.launch` via the unsigned `T08.Overlap.consumer_gemm_reduce_scatter` agree on all 4 ranks' `gemmReduceScatter` outputs. -/
theorem gemm_rs_overlap_agrees_with_fourStream {K : Nat} (w : CellWrites)
    (a : Fin 4 → Fin 4 → Fin K → Rat) (b : Fin 4 → Fin K → Rat)
    (tma : Bool) (ambient init : DistState)
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (stored : ∀ q r, (T08.Overlap.words a b q r).toRat? = some (T08.Overlap.products a b q r))
    (inner : VeriTile.Bench.T06.SignedOutputs.LocalExact (T08.Overlap.products a b))
    (outer : VeriTile.Bench.T06.SignedOutputs.NodeExact (T08.Overlap.products a b))
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let ovl := RingHandoff.launch w (gemmVals (T08.Overlap.lhs a) (rhs2 b b))
    let seq := seqLaunch w (gemmVals (T08.Overlap.lhs a) (rhs2 b b))
    ∃ s₀ s₁ p s,
      VeriTile.Bench.T06.SourceStages.Execution tma (T08.Overlap.words a b) w
        (VeriTile.Bench.T06.SourceStages.setup (T08.Overlap.words a b) ambient) s₀ s₁ p s ∧
      let m := VeriTile.Bench.T06.SerialK12.late w (T08.Overlap.words a b)
        (VeriTile.Bench.T06.SerialK12.early (T08.Overlap.words a b) s₁.mem)
      Completes (VeriTile.Bench.T06.FourStream.launch tma w) m ∧
      ∀ sched₁ f₁ sched₂ f₂ sched₃ f₃,
        Run ovl (ovl.initial init) sched₁ f₁ → Complete f₁ →
        Run seq (seq.initial init) sched₂ f₂ → Complete f₂ →
        Run (VeriTile.Bench.T06.FourStream.launch tma w)
          ((VeriTile.Bench.T06.FourStream.launch tma w).initial m) sched₃ f₃ → Complete f₃ →
        ∀ r : Fin 4,
          f₁.mem.cell (outAddr r Bool.false) = f₂.mem.cell (outAddr r Bool.false) ∧
          (f₁.mem.cell (outAddr r Bool.false)).readAs .bf16 =
            some (VeriTile.Bench.T06.SignedOutputs.observation f₃ r) := by
  intro ovl seq
  obtain ⟨s₀, s₁, p, s, hexec, himp, hcomp⟩ :=
    T08.Overlap.consumer_gemm_reduce_scatter a b tma w ambient stored inner outer
  obtain ⟨_, hmatch⟩ := gemm_rs_overlap_matches_t08_correct w a b b init hClr hEnv hA24
  refine ⟨s₀, s₁, p, s, hexec, hcomp, fun s₁' f₁ s₂' f₂ s₃' f₃ r₁ d₁ r₂ d₂ r₃ d₃ r => ?_⟩
  obtain ⟨hEq, hVal⟩ := hmatch s₁' f₁ s₂' f₂ r₁ d₁ r₂ d₂ r
  have hObs := himp.2 s₃' f₃ r₃ d₃ r
  refine ⟨hEq, ?_⟩
  rw [hVal, hObs]; rfl

/-! ## Genuine Overlap Witness (Contrasting with `seq_non_overlap`) -/

/-- Genuine overlap contrast: in the overlapped launch `RingHandoff.launch`,
after ONLY the 2 producers for `(0, segOf 0 0)` finish (leaving segments `1, 2, 3`
at counter `0`), `ring 0` already initiates and delivers `ringTransfer 0 0` to
rank `3` (`toRank 0`). By `seq_non_overlap`, no such prefix exists in `seqLaunch`. -/
theorem overlapped_allows_early_stage0 (w : CellWrites)
    (vals : Fin 4 → Fin 4 → Bool → ℝ) (init : DistState)
    (hClr : ClearedRingFlags init) :
    let r0 : Fin 4 := ⟨0, by decide⟩
    let s0 : Fin 4 := segOf r0 ⟨0, by decide⟩
    ∃ sched final,
      Run (RingHandoff.launch w vals) ((RingHandoff.launch w vals).initial init) sched final ∧
      (∀ s : Fin 4, s ≠ s0 → final.mem.cell (cntAddr r0 s) = .of .nat 0) ∧
      (∃ x ∈ final.history, x.event? = some (ring r0, .initiate (ringTransfer r0 ⟨0, by decide⟩))) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ s0 Bool.false) = .of .bf16 (some (vals r0 s0 Bool.false)) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ s0 Bool.true) = .of .bf16 (some (vals r0 s0 Bool.true)) := by
  let r0 : Fin 4 := ⟨0, by decide⟩
  let s0 : Fin 4 := segOf r0 ⟨0, by decide⟩
  let l := RingHandoff.launch w vals
  let c0 := l.initial init
  -- Step 1: prod r0 s0 false store
  obtain ⟨σ1, hr1, hrd1, hwr1, hval1, hfr1, _⟩ := prodStoreSeg_run r0 s0 Bool.false (vals r0 s0 Bool.false) init
  let c1 : Config PC := { c0 with
    mem := σ1
    history := [.segment (prod r0 s0 Bool.false) ∅ {inAddr r0 s0 Bool.false}]
    pc := Function.update c0.pc (prod r0 s0 Bool.false) (some (.waiting (prodRmwEmit r0 s0 Bool.false) [] prodAfterRmw)) }
  have st1 : step l c0 (.agent (prod r0 s0 Bool.false)) c1 := by
    have hpc0 : c0.pc (prod r0 s0 Bool.false) = some (.ready .prodStore) := by
      simp [c0, l, Launch.initial, launch_start_prod]
    have hst : step l c0 (.agent (prod r0 s0 Bool.false)) _ :=
      step.segment (l := l) (seg := prodStoreSeg r0 s0 Bool.false (vals r0 s0 Bool.false)) hpc0
        (by rw [launch_prog_prod]; rfl) rfl
        (fun p hp => by
          change p ∈ (prodStoreSeg r0 s0 Bool.false (vals r0 s0 Bool.false)).reads init ∪
            (prodStoreSeg r0 s0 Bool.false (vals r0 s0 Bool.false)).writes init at hp
          rw [hrd1, hwr1, Set.empty_union] at hp; cases hp
          exact ⟨accessibleAt_local_seq _ _ rfl, fun ⟨t, hpos, _⟩ => by simp [c0, Launch.initial, Machine.trace, Transfer.pending] at hpos⟩)
        hr1
    simpa [c1, c0, l, Launch.initial, hrd1, hwr1, launch_prog_prod, prodProg, Next.cursor] using hst
  -- Step 2: prod r0 s0 false RMW (0 -> 1)
  have hcnt0 : σ1.cell (cntAddr r0 s0) = .of .nat 0 := by
    rw [hfr1 _ (fun h => inAddr_ne_cntAddr _ _ _ _ _ h.symm), hClr.cntZero]
  let σ2 := w.put σ1 (cntAddr r0 s0) (.of .nat 1)
  let c2 : Config PC := { c1 with
    mem := σ2
    history := c1.history ++ [.issued (prod r0 s0 Bool.false) (prodRmwEmit r0 s0 Bool.false)]
    pc := Function.update c1.pc (prod r0 s0 Bool.false) (some (.ready .prodStop)) }
  have st2 : step l c1 (.agent (prod r0 s0 Bool.false)) c2 := by
    have hpc1 : c1.pc (prod r0 s0 Bool.false) = some (.waiting (prodRmwEmit r0 s0 Bool.false) [] prodAfterRmw) := by
      simp [c1]
    have hst : step l c1 (.agent (prod r0 s0 Bool.false)) _ :=
      step.fire (l := l) hpc1
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_seq _)
        (.cons (fun _ _ _ hm => by simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl)
          (fun _ _ _ _ ⟨t, hpos, _⟩ => by simp [c1, Machine.trace, Transfer.pending, Occurrence.event?] at hpos)
          (by simp [PendingFence, prodRmwEmit])
          (Fire.update (prod r0 s0 Bool.false) (cntAddr r0 s0) (.atomic .gpu .acqRel) addOne) (.nil _))
    simpa [c2, c1, σ2, l, RingHandoff.launch, hcnt0, addOne, prodAfterRmw] using hst
  -- Step 3: prod r0 s0 true store
  obtain ⟨σ3, hr3, hrd3, hwr3, hval3, hfr3, _⟩ := prodStoreSeg_run r0 s0 Bool.true (vals r0 s0 Bool.true) σ2
  let c3 : Config PC := { c2 with
    mem := σ3
    history := c2.history ++ [.segment (prod r0 s0 Bool.true) ∅ {inAddr r0 s0 Bool.true}]
    pc := Function.update c2.pc (prod r0 s0 Bool.true) (some (.waiting (prodRmwEmit r0 s0 Bool.true) [] prodAfterRmw)) }
  have hneFT : prod r0 s0 Bool.true ≠ prod r0 s0 Bool.false := fun h => by cases (prod_inj h).2.2
  have st3 : step l c2 (.agent (prod r0 s0 Bool.true)) c3 := by
    have hpc2 : c2.pc (prod r0 s0 Bool.true) = some (.ready .prodStore) := by
      simp [c2, c1, c0, l, Function.update_of_ne hneFT, Launch.initial, launch_start_prod]
    have hst : step l c2 (.agent (prod r0 s0 Bool.true)) _ :=
      step.segment (l := l) (seg := prodStoreSeg r0 s0 Bool.true (vals r0 s0 Bool.true)) hpc2
        (by rw [launch_prog_prod]; rfl) rfl
        (fun p hp => by
          change p ∈ (prodStoreSeg r0 s0 Bool.true (vals r0 s0 Bool.true)).reads σ2 ∪
            (prodStoreSeg r0 s0 Bool.true (vals r0 s0 Bool.true)).writes σ2 at hp
          rw [hrd3, hwr3, Set.empty_union] at hp; cases hp
          exact ⟨accessibleAt_local_seq _ _ rfl, fun ⟨t, hpos, _⟩ => by
            simp [c2, c1, Machine.trace, Transfer.pending, Occurrence.event?, prodRmwEmit] at hpos⟩)
        hr3
    simpa [c3, c2, l, hrd3, hwr3, launch_prog_prod, prodProg, Next.cursor] using hst
  -- Step 4: prod r0 s0 true RMW (1 -> 2, transitions to `.prodSet`)
  have hcnt1 : σ3.cell (cntAddr r0 s0) = .of .nat 1 := by
    rw [hfr3 _ (fun h => inAddr_ne_cntAddr _ _ _ _ _ h.symm), w.read_same]
  let σ4 := w.put σ3 (cntAddr r0 s0) (.of .nat 2)
  let c4 : Config PC := { c3 with
    mem := σ4
    history := c3.history ++ [.issued (prod r0 s0 Bool.true) (prodRmwEmit r0 s0 Bool.true)]
    pc := Function.update c3.pc (prod r0 s0 Bool.true) (some (.ready .prodSet)) }
  have st4 : step l c3 (.agent (prod r0 s0 Bool.true)) c4 := by
    have hpc3 : c3.pc (prod r0 s0 Bool.true) = some (.waiting (prodRmwEmit r0 s0 Bool.true) [] prodAfterRmw) := by
      simp [c3]
    have hst : step l c3 (.agent (prod r0 s0 Bool.true)) _ :=
      step.fire (l := l) hpc3
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_seq _)
        (.cons (fun _ _ _ hm => by simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl)
          (fun _ _ _ _ ⟨t, hpos, _⟩ => by simp [c3, c2, c1, Machine.trace, Transfer.pending, Occurrence.event?, prodRmwEmit] at hpos)
          (by simp [PendingFence, prodRmwEmit])
          (Fire.update (prod r0 s0 Bool.true) (cntAddr r0 s0) (.atomic .gpu .acqRel) addOne) (.nil _))
    simpa [c4, c3, σ4, l, RingHandoff.launch, hcnt1, addOne, prodAfterRmw] using hst
  -- Step 5: prod r0 s0 true idleSeg at `.prodSet`
  let c5 : Config PC := { c4 with
    history := c4.history ++ [.segment (prod r0 s0 Bool.true) ∅ ∅]
    pc := Function.update c4.pc (prod r0 s0 Bool.true) (some (.waiting (prodSetEmit r0 s0 Bool.true) [] (fun _ => .prodStop))) }
  have st5 : step l c4 (.agent (prod r0 s0 Bool.true)) c5 := by
    have hpc4 : c4.pc (prod r0 s0 Bool.true) = some (.ready .prodSet) := by simp [c4]
    have hst : step l c4 (.agent (prod r0 s0 Bool.true)) _ :=
      step.segment (l := l) (seg := idleSeg (prod r0 s0 Bool.true)) hpc4 (by rw [launch_prog_prod]; rfl) rfl
        (fun _ hp => by simp [idleSeg] at hp) rfl
    simpa [c5, l, idleSeg, launch_prog_prod, prodProg, Next.cursor] using hst
  -- Step 6: prod r0 s0 true fires `prodSetEmit` (sets `inFlagAddr r0 s0 := 1`)
  let σ6 := w.put σ4 (inFlagAddr r0 s0) (.of .nat 1)
  let c6 : Config PC := { c5 with
    mem := σ6
    history := c5.history ++ [.issued (prod r0 s0 Bool.true) (prodSetEmit r0 s0 Bool.true)]
    pc := Function.update c5.pc (prod r0 s0 Bool.true) (some (.ready .prodStop)) }
  have st6 : step l c5 (.agent (prod r0 s0 Bool.true)) c6 := by
    have hpc5 : c5.pc (prod r0 s0 Bool.true) = some (.waiting (prodSetEmit r0 s0 Bool.true) [] (fun _ => .prodStop)) := by simp [c5]
    have hst : step l c5 (.agent (prod r0 s0 Bool.true)) _ :=
      step.fire (l := l) hpc5
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_seq _)
        (.cons (fun _ _ _ hm => by simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl)
          (fun _ _ _ _ ⟨t, hpos, _⟩ => by simp [c5, c4, c3, c2, c1, Machine.trace, Transfer.pending, Occurrence.event?, prodRmwEmit] at hpos)
          (by simp [PendingFence, prodSetEmit])
          (Fire.bump (prod r0 s0 Bool.true) ⟨.word (inFlagAddr r0 s0), .set, 1, .atomic .gpu .release⟩ 0 (fun h => by cases h)) (.nil _))
    simpa [c6, σ6] using hst
  -- Now run `ring r0` through `waitIn 0`, `put 0`, and deliver `ringTransfer r0 0`!
  have hflag6 : σ6.cell (inFlagAddr r0 s0) = .of .nat 1 := w.read_same _ _ _
  have hval6F : σ6.cell (inAddr r0 s0 Bool.false) = .of .bf16 (some (vals r0 s0 Bool.false)) := by
    dsimp only [σ6, σ4]
    rw [w.read_other _ _ _ _ (inAddr_ne_inFlagAddr _ _ _ _ _),
        w.read_other _ _ _ _ (inAddr_ne_cntAddr _ _ _ _ _),
        hfr3 _ (fun h => by cases (inAddr_inj h).2.2),
        w.read_other _ _ _ _ (inAddr_ne_cntAddr _ _ _ _ _), hval1]
  have hval6T : σ6.cell (inAddr r0 s0 Bool.true) = .of .bf16 (some (vals r0 s0 Bool.true)) := by
    dsimp only [σ6, σ4]
    rw [w.read_other _ _ _ _ (inAddr_ne_inFlagAddr _ _ _ _ _),
        w.read_other _ _ _ _ (inAddr_ne_cntAddr _ _ _ _ _), hval3]
  -- Step 7: ring r0 idleSeg at `.ringWaitIn 0`
  let c7 : Config PC := { c6 with
    history := c6.history ++ [.segment (ring r0) ∅ ∅]
    pc := Function.update c6.pc (ring r0) (some (.waiting (waitInEmit r0 s0) [] (fun _ => .ringPut0))) }
  have hpc6R : c6.pc (ring r0) = some (.ready (.ringWaitIn ⟨0, by decide⟩)) := by
    simp [c6, c5, c4, c3, c2, c1, c0, l,
      Function.update_of_ne (prod_ne_ring r0 s0 r0 Bool.true).symm,
      Function.update_of_ne (prod_ne_ring r0 s0 r0 Bool.false).symm,
      Launch.initial, launch_start_ring]
  have st7 : step l c6 (.agent (ring r0)) c7 := by
    have hst : step l c6 (.agent (ring r0)) _ :=
      step.segment (l := l) (seg := idleSeg (ring r0)) hpc6R (by rw [launch_prog_ring]; rfl) rfl
        (fun _ hp => by simp [idleSeg] at hp) rfl
    simpa [c7, l, idleSeg, launch_prog_ring, ringProg, Next.cursor] using hst
  -- Step 8: ring r0 fires `waitInEmit r0 s0`
  let c8 : Config PC := { c7 with
    history := c7.history ++ [.issued (ring r0) (waitInEmit r0 s0)]
    pc := Function.update c7.pc (ring r0) (some (.ready .ringPut0)) }
  have st8 : step l c7 (.agent (ring r0)) c8 := by
    have hpc7 : c7.pc (ring r0) = some (.waiting (waitInEmit r0 s0) [] (fun _ => .ringPut0)) := by simp [c7]
    have hst : step l c7 (.agent (ring r0)) _ :=
      step.fire (l := l) hpc7
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_seq _)
        (.cons (fun _ _ _ hm => by simp [waitInEmit, Event.accesses] at hm; obtain ⟨_, rfl, _⟩ := hm; exact accessibleAt_local_seq _ _ rfl)
          (fun _ _ _ _ ⟨t, hpos, _⟩ => by simp [c7, c6, c5, c4, c3, c2, c1, Machine.trace, Transfer.pending, Occurrence.event?, prodRmwEmit, prodSetEmit] at hpos)
          (by simp [PendingFence, waitInEmit])
          (Fire.wait (ring r0) (.word (inFlagAddr r0 s0)) .eq 1 (.atomic .gpu .acquire) 1
            (by simp [c7, c6, Machine.count?, hflag6]) (by simp [Cmp.holds])) (.nil _))
    simpa [c8] using hst
  -- Step 9: ring r0 idleSeg at `.ringPut0`
  let c9 : Config PC := { c8 with
    history := c8.history ++ [.segment (ring r0) ∅ ∅]
    pc := Function.update c8.pc (ring r0) (some (.waiting (putEmit r0 ⟨0, by decide⟩) [] (fun _ => .ringWaitIn ⟨1, by decide⟩))) }
  have st9 : step l c8 (.agent (ring r0)) c9 := by
    have hpc8 : c8.pc (ring r0) = some (.ready .ringPut0) := by simp [c8]
    have hst : step l c8 (.agent (ring r0)) _ :=
      step.segment (l := l) (seg := idleSeg (ring r0)) hpc8 (by rw [launch_prog_ring]; rfl) rfl
        (fun _ hp => by simp [idleSeg] at hp) rfl
    simpa [c9, l, idleSeg, launch_prog_ring, ringProg, Next.cursor] using hst
  -- Step 10: ring r0 fires `putEmit r0 0`
  let o0 : Outstanding := ⟨ring r0, ringTransfer r0 ⟨0, by decide⟩, c9.history.length, none⟩
  let c10 : Config PC := { c9 with
    history := c9.history ++ [.issued (ring r0) (putEmit r0 ⟨0, by decide⟩)]
    pending := [o0]
    pc := Function.update c9.pc (ring r0) (some (.ready (.ringWaitIn ⟨1, by decide⟩))) }
  have st10 : step l c9 (.agent (ring r0)) c10 := by
    have hpc9 : c9.pc (ring r0) = some (.waiting (putEmit r0 ⟨0, by decide⟩) [] (fun _ => .ringWaitIn ⟨1, by decide⟩)) := by simp [c9]
    have hst : step l c9 (.agent (ring r0)) _ :=
      step.fire (l := l) hpc9
        (fun x hx => by simp at hx; subst hx; exact actor_within_self_seq _)
        (.cons (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
          (fun _ _ _ hm => by simp [putEmit, ringTransfer, Event.accesses] at hm)
          (by simp [PendingFence, putEmit])
          (Fire.initiate (ring r0) (ringTransfer r0 ⟨0, by decide⟩) (by simp [ringTransfer])) (.nil _))
    simpa [c10, o0] using hst
  -- Step 11: deliver `o0`
  let b0 : Bump := ⟨.word (redFlagAddr (toRank r0) s0), .set, 1, .shmem .release⟩
  let m11 : DistState :=
    w.put (w.put (w.put σ6 (redAddr (toRank r0) s0 Bool.false) (σ6.cell (inAddr r0 s0 Bool.false)))
      (redAddr (toRank r0) s0 Bool.true) (σ6.cell (inAddr r0 s0 Bool.true)))
      (redFlagAddr (toRank r0) s0) (.of .nat 1)
  let c11 : Config PC := { c10 with
    mem := m11
    history := c10.history ++ [.delivered o0.owner o0.transfer o0.start]
    pending := [] }
  have hacc0 : (Event.complete (ringTransfer r0 ⟨0, by decide⟩)).AccessibleBy isSymm (ring r0) := by
    intro ak p m hm
    rcases ringTransfer_complete_accesses hm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, ⟨_, rfl⟩ | ⟨_, rfl⟩⟩ | ⟨_, rfl, _⟩
    · exact accessibleAt_symm_seq _ _ ⟨_, rfl⟩ (redAddr_symm _ _ _)
    · exact accessibleAt_local_seq _ _ rfl
    · exact accessibleAt_local_seq _ _ rfl
    · exact accessibleAt_symm_seq _ _ ⟨_, rfl⟩ (redFlagAddr_symm _ _)
  have st11 : step l c10 (.delivery o0.start) c11 :=
    step.deliver (pre := []) (post := []) (o := o0) (b := b0) (old := 0) rfl rfl
      (fun h => by cases h) (fun _ hp => by cases hp)
      (fun p hp => by
        simp only [b0, Counter.word.injEq] at hp; subst hp
        simp only [o0, ringTransfer, List.mem_cons, List.not_mem_nil, or_false]
        rintro (h1 | h1) <;> exact redAddr_ne_redFlagAddr _ _ _ _ _ h1.symm)
      hacc0 (fun _ _ _ _ _ hp => by cases hp)
  have htr : toRank r0 = ⟨3, by decide⟩ := by decide
  refine ⟨_, c11, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6
    (.cons st7 (.cons st8 (.cons st9 (.cons st10 (.cons st11 (.nil _))))))))))), ?_, ?_, ?_, ?_⟩
  · intro s hne
    change m11.cell (cntAddr r0 s) = .of .nat 0
    dsimp only [m11, σ6, σ4, σ2]
    rw [w.read_other _ _ _ _ (cntAddr_ne_redFlagAddr _ _ _ _),
        w.read_other _ _ _ _ (fun h => redAddr_ne_cntAddr _ _ _ _ _ h.symm),
        w.read_other _ _ _ _ (fun h => redAddr_ne_cntAddr _ _ _ _ _ h.symm),
        w.read_other _ _ _ _ (cntAddr_ne_inFlagAddr _ _ _ _),
        w.read_other _ _ _ _ (fun h => hne (cntAddr_inj h).2),
        hfr3 _ (fun h => inAddr_ne_cntAddr _ _ _ _ _ h.symm),
        w.read_other _ _ _ _ (fun h => hne (cntAddr_inj h).2),
        hfr1 _ (fun h => inAddr_ne_cntAddr _ _ _ _ _ h.symm),
        hClr.cntZero]
  · exact ⟨.issued (ring r0) (putEmit r0 ⟨0, by decide⟩), by simp [c11, c10], rfl⟩
  · change m11.cell (redAddr ⟨3, by decide⟩ s0 Bool.false) = _
    rw [← htr]; dsimp only [m11]
    rw [w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _),
        w.read_other _ _ _ _ (fun h => by cases (redAddr_inj h).2.2),
        w.read_same, hval6F]
  · change m11.cell (redAddr ⟨3, by decide⟩ s0 Bool.true) = _
    rw [← htr]; dsimp only [m11]
    rw [w.read_other _ _ _ _ (redAddr_ne_redFlagAddr _ _ _ _ _),
        w.read_same, hval6T]

#axiomsClean seq_drf
#axiomsClean seq_no_fault
#axiomsClean seq_safe
#axiomsClean seq_post
#axiomsClean seq_can_complete_from_every_prefix
#axiomsClean seq_completes
#axiomsClean gemm_rs_overlap_equiv
#axiomsClean gemm_rs_overlap_matches_t08_correct
#axiomsClean gemm_rs_overlap_agrees_with_fourStream
#axiomsClean overlapped_allows_early_stage0

#print_trust_assumptions seq_drf
#print_trust_assumptions seq_safe
#print_trust_assumptions seq_can_complete_from_every_prefix
#print_trust_assumptions seq_completes
#print_trust_assumptions gemm_rs_overlap_equiv
#print_trust_assumptions gemm_rs_overlap_matches_t08_correct
#print_trust_assumptions gemm_rs_overlap_agrees_with_fourStream
#print_trust_assumptions overlapped_allows_early_stage0

end
end VeriTile.Bench.Equiv.GemmRsOverlap
