import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingStep
import VeriTile.Dist.Assumptions
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: Parametric Ring End-to-End Theorems

Establishes the full VeriTile judgment stack for `ringLaunch` at **arbitrary** `G : D4Geom`
(`numRanks ≥ 2`, `tokensPerRank ≥ 1`, `topk ≥ 1`, `nChunks ≥ 1`, `nPerChunk ≥ 1`,
`numProdPerChunk ≥ 1`, `numRingCtas ≥ 1` — including the host's 6 ring CTAs/rank at
`moe_reduce_rs_fixed.py:768`), both `persist = false` (ordinary) and `persist = true`
(persistent) producers, and both `reach = .ownRank` and `reach = .global`:

- `ringGeom_drf` (cites A21 `d4_ring_signal_fence_cumulative`, A22 `d4_ring_signal_wait_acquire`)
- `ringGeom_no_fault` & `ringGeom_safe` (A21, A22)
- `ringGeom_can_complete` (`CanCompleteFromEveryPrefix`, **zero** A21/A22 assumptions)
- `ringGeom_completes` (`Completes`, A21, A22)
- `ringGeom_implements_all` (`ImplementsAll` against `Reference.output`, `cntAddr` reset to `0`,
  and exterior frame preservation, A21, A22)
- `ringGeom_chunk_noninterference` (multi-chunk output independence)
- `ringGeom_bf16_exact_coordinate` (multi-rank software BF16 exactness at any `numRanks ≥ 2`)

Uses **zero `CountingEdge`s** (pure PO + CUDA atomic release-sequence `ReadsFrom` + NVSHMEM
signal `ReadsFrom`).
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRing

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

private theorem cntAddr_not_in_prodWriteSet (G : D4Geom) (r r' : Fin G.numRanks)
    (ch ch' : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    G.cntAddr r' ch' ∉ prodWriteSet G r ch p := by
  intro hm
  change (decodeGemm G r ch p (G.cntAddr r' ch')).isSome = true at hm
  simp [decodeGemm, cntAddr] at hm

private theorem cntAddr_not_in_ringWriteSet (G : D4Geom) (r r' : Fin G.numRanks)
    (pid : Fin G.numRingCtas) (ch ch' : Fin G.nChunks) (rid : Fin G.numRanks) :
    G.cntAddr r' ch' ∉ ringWriteSet G r pid ch rid := by
  intro hm
  change (if (rid.val + 1 == G.numRanks) then (decodeOut G r ch pid (G.cntAddr r' ch')).isSome
          else (decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid (G.cntAddr r' ch')).isSome) = true at hm
  split at hm <;> simp [decodeOut, decodeSymmBuf, cntAddr] at hm

/-! ## Uniqueness of Counter RMW Occurrences Along Any Reachable Run -/

private theorem prodCntRmw_unique_aux {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c₀ c : Config (RingPC G)} {sched : Schedule}
    (hinv0 : RingInv G persist vals s₀ c₀)
    (huniq0 : ∀ r ch p (i j : Nat),
      c₀.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) →
      c₀.history[j]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) → i = j)
    (hrun : Run (ringLaunch G persist reach w vals) c₀ sched c) :
    ∀ r ch p (i j : Nat),
      c.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) →
      c.history[j]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) → i = j := by
  induction hrun with
  | nil => exact huniq0
  | @cons s u v ch rest stp _ ih =>
    apply ih (ringInv_step hinv0 stp)
    obtain ⟨ps, rs, inv⟩ := hinv0
    intro r ch' p i j hi hj
    cases stp with
    | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
      have : o ∈ pre ++ o :: post := by simp
      rw [← hout, inv.noPending] at this; cases this
    | @segment a pc seg mem' _ _ _ _ _ =>
      have hne : ∀ k, s.history.length ≠ k → (s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)])[k]? = s.history[k]? := fun k hk => by
        by_cases hlt : k < s.history.length
        · exact List.getElem?_append_left hlt
        · rw [List.getElem?_eq_none (by simp only [List.length_append, List.length_singleton]; omega), List.getElem?_eq_none (by omega)]
      by_cases hiL : i = s.history.length
      · subst hiL; simp at hi
      · by_cases hjL : j = s.history.length
        · subst hjL; simp at hj
        · rw [hne i (Ne.symm hiL)] at hi; rw [hne j (Ne.symm hjL)] at hj
          exact huniq0 r ch' p i j hi hj
    | @fire a e es cont final vals' atPC _ events =>
      have hlen : es = [] := by
        cases hw : ringWho? G a with
        | none => rw [inv.otherNone a hw] at atPC; cases atPC
        | some who =>
          have ha := eq_of_ringWho? hw; subst ha
          cases who with
          | prod r₀ ch₀ p₀ =>
            dsimp only [RingWho.agent] at atPC
            have hpc := inv.prodPC r₀ ch₀ p₀; rw [atPC] at hpc
            rcases hval : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ | _ <;>
              (rw [hval] at hpc; simp [prodCursorAt] at hpc)
            · exact hpc.2.1
            · exact hpc.2.1
          | ring r₀ pid₀ =>
            dsimp only [RingWho.agent] at atPC
            have hpc := inv.ringPC r₀ pid₀; rw [atPC] at hpc
            rcases ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀) (inv.ringNoWait0 r₀ pid₀) hpc.symm with
              ⟨_, _, _, h1, _⟩ | ⟨_, _, ⟨_, _, _, h1, _⟩ | ⟨_, _, h1, _⟩ | ⟨_, _, h1, _⟩ | ⟨_, _, h1, _⟩⟩ <;>
              exact h1
      subst hlen
      cases events with
      | cons _ _ _ fstep rest0 =>
        cases rest0 with
        | nil =>
          change (s.history ++ [Occurrence.issued a e])[i]? = _ at hi
          change (s.history ++ [Occurrence.issued a e])[j]? = _ at hj
          by_cases heq_occ : Occurrence.issued a e = Occurrence.issued (prodAgent G r ch' p) (cntRmwEm G r ch' p)
          · have ha_eq : a = prodAgent G r ch' p := (Occurrence.issued.inj heq_occ).1
            subst ha_eq
            have hpc := inv.prodPC r ch' p; rw [atPC] at hpc
            have hps1 : ps r ch' p = 1 := by
              have hle7 := inv.psBound r ch' p
              rcases hval : ps r ch' p with _ | _ | _ | _ | _ | _ | _ | _
              · rw [hval] at hpc; simp [prodCursorAt] at hpc
              · rfl
              · rw [hval] at hpc; simp [prodCursorAt] at hpc
              · rw [hval] at hpc; simp [prodCursorAt] at hpc
                have he := (Occurrence.issued.inj heq_occ).2
                rw [hpc.1] at he; simp [flagSetEm, cntRmwEm] at he
              · rw [hval] at hpc; simp [prodCursorAt] at hpc
              · rw [hval] at hpc; simp [prodCursorAt] at hpc
              · rw [hval] at hpc; simp [prodCursorAt] at hpc
              · rw [hval] at hpc; simp [prodCursorAt] at hpc
            have hno_old := (inv.prodMilestones r ch' p).2.2.2.2.1 (by omega)
            have hi_eq : i = s.history.length := by
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi; exact (hno_old i hi).elim
              · by_cases he : i = s.history.length
                · exact he
                · rw [List.getElem?_eq_none (by simp; omega)] at hi; cases hi
            have hj_eq : j = s.history.length := by
              by_cases hlt : j < s.history.length
              · rw [List.getElem?_append_left hlt] at hj; exact (hno_old j hj).elim
              · by_cases he : j = s.history.length
                · exact he
                · rw [List.getElem?_eq_none (by simp; omega)] at hj; cases hj
            exact hi_eq.trans hj_eq.symm
          · have hstrip : ∀ k, (s.history ++ [Occurrence.issued a e])[k]? =
                some (Occurrence.issued (prodAgent G r ch' p) (cntRmwEm G r ch' p)) →
                s.history[k]? = some (Occurrence.issued (prodAgent G r ch' p) (cntRmwEm G r ch' p)) := fun k hk => by
              by_cases hlt : k < s.history.length
              · rw [List.getElem?_append_left hlt] at hk; exact hk
              · by_cases he : k = s.history.length
                · subst he; simp at hk; exact (heq_occ (by rw [hk.1, hk.2])).elim
                · rw [List.getElem?_eq_none (by simp; omega)] at hk; cases hk
            exact huniq0 r ch' p i j (hstrip i hi) (hstrip j hj)

theorem prodCntRmw_unique {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {sched : Schedule} {final : Config (RingPC G)}
    (hclr : ClearedRingFlags G s₀)
    (hrun : Run (ringLaunch G persist reach w vals) ((ringLaunch G persist reach w vals).initial s₀) sched final) :
    ∀ r ch p (i j : Nat),
      final.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) →
      final.history[j]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) → i = j :=
  prodCntRmw_unique_aux (ringInv_init G persist reach w vals s₀ hclr)
    (fun _ _ _ _ _ hi => by simp [Launch.initial] at hi) hrun

private theorem rsCntRmw_unique_aux {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {c₀ c : Config (RingPC G)} {sched : Schedule}
    (hinv0 : RingInv G persist vals s₀ c₀)
    (huniq0 : ∀ r pid ch rid (i j : Nat),
      c₀.history[i]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)) →
      c₀.history[j]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)) → i = j)
    (hrun : Run (ringLaunch G persist reach w vals) c₀ sched c) :
    ∀ r pid ch rid (i j : Nat),
      c.history[i]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)) →
      c.history[j]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)) → i = j := by
  induction hrun with
  | nil => exact huniq0
  | @cons s u v ch rest stp _ ih =>
    apply ih (ringInv_step hinv0 stp)
    obtain ⟨ps, rs, inv⟩ := hinv0
    intro r pid ch' rid i j hi hj
    cases stp with
    | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
      have : o ∈ pre ++ o :: post := by simp
      rw [← hout, inv.noPending] at this; cases this
    | @segment a pc seg mem' _ _ _ _ _ =>
      have hne : ∀ k, s.history.length ≠ k → (s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)])[k]? = s.history[k]? := fun k hk => by
        by_cases hlt : k < s.history.length
        · exact List.getElem?_append_left hlt
        · rw [List.getElem?_eq_none (by simp only [List.length_append, List.length_singleton]; omega), List.getElem?_eq_none (by omega)]
      by_cases hiL : i = s.history.length
      · subst hiL; simp at hi
      · by_cases hjL : j = s.history.length
        · subst hjL; simp at hj
        · rw [hne i (Ne.symm hiL)] at hi; rw [hne j (Ne.symm hjL)] at hj
          exact huniq0 r pid ch' rid i j hi hj
    | @fire a e es cont final vals' atPC _ events =>
      have hlen : es = [] := by
        cases hw : ringWho? G a with
        | none => rw [inv.otherNone a hw] at atPC; cases atPC
        | some who =>
          have ha := eq_of_ringWho? hw; subst ha
          cases who with
          | prod r₀ ch₀ p₀ =>
            dsimp only [RingWho.agent] at atPC
            have hpc := inv.prodPC r₀ ch₀ p₀; rw [atPC] at hpc
            rcases hval : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ | _ <;>
              (rw [hval] at hpc; simp [prodCursorAt] at hpc)
            · exact hpc.2.1
            · exact hpc.2.1
          | ring r₀ pid₀ =>
            dsimp only [RingWho.agent] at atPC
            have hpc := inv.ringPC r₀ pid₀; rw [atPC] at hpc
            rcases ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀) (inv.ringNoWait0 r₀ pid₀) hpc.symm with
              ⟨_, _, _, h1, _⟩ | ⟨_, _, ⟨_, _, _, h1, _⟩ | ⟨_, _, h1, _⟩ | ⟨_, _, h1, _⟩ | ⟨_, _, h1, _⟩⟩ <;>
              exact h1
      subst hlen
      cases events with
      | cons _ _ _ fstep rest0 =>
        cases rest0 with
        | nil =>
          change (s.history ++ [Occurrence.issued a e])[i]? = _ at hi
          change (s.history ++ [Occurrence.issued a e])[j]? = _ at hj
          by_cases heq_occ : Occurrence.issued a e = Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch' rid)
          · have ha_eq : a = ringAgent G r pid := (Occurrence.issued.inj heq_occ).1
            subst ha_eq
            have hpc := inv.ringPC r pid; rw [atPC] at hpc
            have hrs_lt : rs r pid < ringRmwThresh G ch' rid := by
              have he := (Occurrence.issued.inj heq_occ).2
              rcases ringCursorAt_waiting_cases (inv.rsBound r pid) (inv.ringNoWait0 r pid) hpc.symm with
                ⟨_, hrs, he1, _, _⟩ | ⟨ch₀, rid₀, ⟨_, hrs, he1, _, _⟩ | ⟨hrs, he1, _, _⟩ | ⟨hrs, he1, _, _⟩ | ⟨hrs, he1, _, _⟩⟩
              · rw [he1] at he; simp [waitFlagEm, rsCntRmwEm] at he
              · rw [he1] at he; simp [waitSigEm, rsCntRmwEm] at he
              · rw [he1] at he
                have hev := congrArg Emission.event he
                simp only [rsCntRmwEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
                obtain ⟨_, hch_eq, hseg_eq⟩ := G.rsCntAddr_inj hev.1
                subst hch_eq
                have hrid_eq := G.ringSegment_inj_right hseg_eq
                subst hrid_eq
                unfold ringRmwThresh; omega
              · rw [he1] at he; simp [fenceEm, rsCntRmwEm] at he
              · rw [he1] at he; simp [sigSetEm, rsCntRmwEm] at he
            have hno_old := (inv.ringMilestones r pid ch' rid).2.2.2.2.2.2 hrs_lt
            have hi_eq : i = s.history.length := by
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi; exact (hno_old i hi).elim
              · by_cases he : i = s.history.length
                · exact he
                · rw [List.getElem?_eq_none (by simp; omega)] at hi; cases hi
            have hj_eq : j = s.history.length := by
              by_cases hlt : j < s.history.length
              · rw [List.getElem?_append_left hlt] at hj; exact (hno_old j hj).elim
              · by_cases he : j = s.history.length
                · exact he
                · rw [List.getElem?_eq_none (by simp; omega)] at hj; cases hj
            exact hi_eq.trans hj_eq.symm
          · have hstrip : ∀ k, (s.history ++ [Occurrence.issued a e])[k]? =
                some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch' rid)) →
                s.history[k]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch' rid)) := fun k hk => by
              by_cases hlt : k < s.history.length
              · rw [List.getElem?_append_left hlt] at hk; exact hk
              · by_cases he : k = s.history.length
                · subst he; simp at hk; exact (heq_occ (by rw [hk.1, hk.2])).elim
                · rw [List.getElem?_eq_none (by simp; omega)] at hk; cases hk
            exact huniq0 r pid ch' rid i j (hstrip i hi) (hstrip j hj)

theorem rsCntRmw_unique {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} {sched : Schedule} {final : Config (RingPC G)}
    (hclr : ClearedRingFlags G s₀)
    (hrun : Run (ringLaunch G persist reach w vals) ((ringLaunch G persist reach w vals).initial s₀) sched final) :
    ∀ r pid ch rid (i j : Nat),
      final.history[i]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)) →
      final.history[j]? = some (Occurrence.issued (ringAgent G r pid) (rsCntRmwEm G r pid ch rid)) → i = j :=
  rsCntRmw_unique_aux (ringInv_init G persist reach w vals s₀ hclr)
    (fun _ _ _ _ _ _ hi => by simp [Launch.initial] at hi) hrun

/-! ## Happens-Before Helpers (Zero `CountingEdge`s) -/

private theorem hb_po {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem hb_trans_le {P : Type} {l : Launch P} {h : History} {p : Addr} {i j k : Nat}
    (h1 : i = j ∨ HB l h p i j) (h2 : HB l h p j k) : HB l h p i k := by
  rcases h1 with rfl | h1
  · exact h2
  · exact Relation.TransGen.trans h1 h2

private theorem hb_trans_le_right {P : Type} {l : Launch P} {h : History} {p : Addr} {i j k : Nat}
    (h1 : HB l h p i j) (h2 : j = k ∨ HB l h p j k) : HB l h p i k := by
  rcases h2 with rfl | h2
  · exact h1
  · exact Relation.TransGen.trans h1 h2

/-- Producer release-sequence edge on `cntAddr r ch` (`.atomic .gpu .acqRel` → `.atomic .gpu .acqRel`). -/
private theorem hb_prod_cnt_rmw {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals} {h : History} {p : Addr} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {p1 p2 : Fin G.numProdPerChunk} {i j : Nat}
    (hlt : i < j)
    (hi : h[i]? = some (Occurrence.issued (prodAgent G r ch p1) (cntRmwEm G r ch p1)))
    (hj : h[j]? = some (Occurrence.issued (prodAgent G r ch p2) (cntRmwEm G r ch p2)))
    (hext : ∀ k y, i < k → k < j → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) :
    HB (ringLaunch G persist reach w vals) h p i j := by
  have hrf : ReadsFrom h i j (.word (G.cntAddr r ch)) := ⟨hlt, hext, by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (ringLaunch G persist reach w vals).reach p
      (prodAgent G r ch p1, (cntRmwEm G r ch p1).event)
      (prodAgent G r ch p2, (cntRmwEm G r ch p2).event) := by
    refine ⟨.word (G.cntAddr r ch), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
      prodAgent, prodCta, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hi, Occurrence.event?, cntRmwEm])
    (by simp [hj, Occurrence.event?, cntRmwEm])
    rfl hrf

/-- Every occurrence in `RingHistEntry` except `flagSetEm r ch _` extends release on `flagAddr r ch`. -/
private theorem ringHistEntry_extends_flag {G : D4Geom} {persist : Bool} {h : History}
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {k : Nat} {x : Occurrence}
    (he : RingHistEntry G persist h k x)
    (hne : ∀ p', x ≠ Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p')) :
    x.extendsRelease (.word (G.flagAddr r ch)) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', ch', p', rfl, _⟩ | ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', ch', rid', _, rfl, _⟩ |
    ⟨r', pid', ch', rid', rfl, _⟩ | ⟨r', pid', ch', rid', rfl, _⟩ | ⟨r', pid', rfl⟩ |
    ⟨r', pid', ch', rid', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' (G.flagAddr r ch)).isSome = true at hacc
    simp [decodeGemm, flagAddr] at hacc
  · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, cntAddr] at this
  · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl⟩ := G.flagAddr_inj hacc.2.1
    exact (hne p' rfl).elim
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc
    have := congrArg Addr.region hacc; simp [flagAddr, cntAddr] at this
  · simp [Occurrence.access, waitFlagEm, Event.accesses] at hacc
    rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, waitSigEm, Event.accesses] at hacc
    rw [hacc.1] at hw; cases hw
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (if (rid'.val + 1 == G.numRanks) then (decodeOut G r' ch' pid' (G.flagAddr r ch)).isSome
            else (decodeSymmBuf G (G.ringPeer r') (G.ringSegment r' rid') ch' pid' (G.flagAddr r ch)).isSome) = true at hacc
    split at hacc <;> simp [decodeOut, decodeSymmBuf, flagAddr] at hacc
  · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, rsCntAddr] at this
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, symmSigAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

/-- Every occurrence in `RingHistEntry` extends release on `rsCntAddr r ch seg`. -/
private theorem ringHistEntry_extends_rsCnt {G : D4Geom} {persist : Bool} {h : History}
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {seg : Fin G.numRanks} {k : Nat} {x : Occurrence}
    (he : RingHistEntry G persist h k x) :
    x.extendsRelease (.word (G.rsCntAddr r ch seg)) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', ch', p', rfl, _⟩ | ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', ch', rid', _, rfl, _⟩ |
    ⟨r', pid', ch', rid', rfl, _⟩ | ⟨r', pid', ch', rid', rfl, _⟩ | ⟨r', pid', rfl⟩ |
    ⟨r', pid', ch', rid', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' (G.rsCntAddr r ch seg)).isSome = true at hacc
    simp [decodeGemm, rsCntAddr] at hacc
  · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [rsCntAddr, cntAddr] at this
  · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [rsCntAddr, flagAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc
    have := congrArg Addr.region hacc; simp [rsCntAddr, cntAddr] at this
  · simp [Occurrence.access, waitFlagEm, Event.accesses] at hacc
    rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, waitSigEm, Event.accesses] at hacc
    rw [hacc.1] at hw; cases hw
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (if (rid'.val + 1 == G.numRanks) then (decodeOut G r' ch' pid' (G.rsCntAddr r ch seg)).isSome
            else (decodeSymmBuf G (G.ringPeer r') (G.ringSegment r' rid') ch' pid' (G.rsCntAddr r ch seg)).isSome) = true at hacc
    split at hacc <;> simp [decodeOut, decodeSymmBuf, rsCntAddr] at hacc
  · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hacc
    exact ⟨hacc.1, .sys, .acqRel, hacc.2.2⟩
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [rsCntAddr, symmSigAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

/-- Every occurrence in `RingHistEntry` except `sigSetEm (ringPrev dst) _ ch ridPrev` extends
release on `symmSigAddr dst ch seg`. -/
private theorem ringHistEntry_extends_symmSig {G : D4Geom} {persist : Bool} {h : History}
    {rPrev : Fin G.numRanks} {ch : Fin G.nChunks} {ridPrev : Fin G.numRanks} {k : Nat} {x : Occurrence}
    (he : RingHistEntry G persist h k x)
    (hne : ∀ pid', x ≠ Occurrence.issued (ringAgent G rPrev pid') (sigSetEm G rPrev pid' ch ridPrev)) :
    x.extendsRelease (.word (G.symmSigAddr (G.ringPeer rPrev) ch (G.ringSegment rPrev ridPrev))) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', ch', p', rfl, _⟩ | ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', ch', rid', _, rfl, _⟩ |
    ⟨r', pid', ch', rid', rfl, _⟩ | ⟨r', pid', ch', rid', rfl, _⟩ | ⟨r', pid', rfl⟩ |
    ⟨r', pid', ch', rid', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' _).isSome = true at hacc
    simp [decodeGemm, symmSigAddr] at hacc
  · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [symmSigAddr, cntAddr] at this
  · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [symmSigAddr, flagAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc
    have := congrArg Addr.region hacc; simp [symmSigAddr, cntAddr] at this
  · simp [Occurrence.access, waitFlagEm, Event.accesses] at hacc
    rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, waitSigEm, Event.accesses] at hacc
    rw [hacc.1] at hw; cases hw
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (if (rid'.val + 1 == G.numRanks) then (decodeOut G r' ch' pid' _).isSome
            else (decodeSymmBuf G (G.ringPeer r') (G.ringSegment r' rid') ch' pid' _).isSome) = true at hacc
    split at hacc <;> simp [decodeOut, decodeSymmBuf, symmSigAddr] at hacc
  · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [symmSigAddr, rsCntAddr] at this
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨hpeer, rfl, hseg⟩ := G.symmSigAddr_inj hacc.2.1
    have hr' := G.ringPeer_inj hpeer
    subst hr'
    have hrid' := G.ringSegment_inj_right hseg
    subst hrid'
    exact (hne pid' rfl).elim
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

/-- Producer `flagSetEm` → ring `waitFlagEm` happens-before edge (both on rank `r`). -/
private theorem hb_flag_to_wait {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps rs} (inv : RingInvAt G persist vals s₀ c ps rs)
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {pLast : Fin G.numProdPerChunk} {pid : Fin G.numRingCtas}
    {iFlag iWF : Nat} {p : Addr}
    (hlt : iFlag < iWF)
    (hiF : c.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (flagSetEm G persist r ch pLast)))
    (hiW : c.history[iWF]? = some (Occurrence.issued (ringAgent G r pid) (waitFlagEm G r pid ch))) :
    HB (ringLaunch G persist reach w vals) c.history p iFlag iWF := by
  have huniq : ∀ p' (k : Nat), c.history[k]? = some (Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p')) → k = iFlag := by
    rcases inv.prodState r ch with ⟨_, _, _, _, _, hnf⟩ | ⟨_, pL, _, _, _, _, _, _, hflYes, hflNo⟩
    · exact (hnf pLast iFlag hiF).elim
    · by_cases h47 : ps r ch pL = 4 ∨ ps r ch pL = 7
      · obtain ⟨iF0, _, hu⟩ := hflYes h47
        have heq := hu pLast iFlag hiF
        subst heq; exact hu
      · exact (hflNo h47 pLast iFlag hiF).elim
  have hrf : ReadsFrom c.history iFlag iWF (.word (G.flagAddr r ch)) := by
    refine ⟨hlt, fun k x hgt _ hkx => ?_, by simp [Counter.IsBarrier]⟩
    exact ringHistEntry_extends_flag (inv.histClass k x hkx) (fun p' heq => by
      subst heq; exact Nat.ne_of_gt hgt (huniq p' k hkx))
  have hsync : SyncEdge (ringLaunch G persist reach w vals).reach p
      (prodAgent G r ch pLast, (flagSetEm G persist r ch pLast).event)
      (ringAgent G r pid, (waitFlagEm G r pid ch).event) := by
    refine ⟨.word (G.flagAddr r ch), .atomic (if persist then .sys else .gpu) .release, .atomic .gpu .acquire, rfl, rfl, ?_⟩
    cases persist <;> simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
      prodAgent, prodCta, ringAgent, ringCta, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hiF, Occurrence.event?, flagSetEm])
    (by simp [hiW, Occurrence.event?, waitFlagEm])
    rfl hrf

/-- Ring `rsCntRmwEm` release-sequence edge (`.atomic .sys .acqRel` → `.atomic .sys .acqRel`). -/
private theorem hb_ring_cnt_rmw {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps rs} (inv : RingInvAt G persist vals s₀ c ps rs)
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {rid : Fin G.numRanks}
    {pid1 pid2 : Fin G.numRingCtas} {i j : Nat} {p : Addr}
    (hlt : i < j)
    (hi : c.history[i]? = some (Occurrence.issued (ringAgent G r pid1) (rsCntRmwEm G r pid1 ch rid)))
    (hj : c.history[j]? = some (Occurrence.issued (ringAgent G r pid2) (rsCntRmwEm G r pid2 ch rid))) :
    HB (ringLaunch G persist reach w vals) c.history p i j := by
  have hrf : ReadsFrom c.history i j (.word (G.rsCntAddr r ch (G.ringSegment r rid))) :=
    ⟨hlt, fun k x _ _ hkx => ringHistEntry_extends_rsCnt (inv.histClass k x hkx), by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (ringLaunch G persist reach w vals).reach p
      (ringAgent G r pid1, (rsCntRmwEm G r pid1 ch rid).event)
      (ringAgent G r pid2, (rsCntRmwEm G r pid2 ch rid).event) := by
    refine ⟨.word (G.rsCntAddr r ch (G.ringSegment r rid)), .atomic .sys .acqRel, .atomic .sys .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hi, Occurrence.event?, rsCntRmwEm])
    (by simp [hj, Occurrence.event?, rsCntRmwEm])
    rfl hrf

/-- Ring `sigSetEm` (from `ringPrev r` at `rid - 1`) → `waitSigEm` (on `r` at `rid`) edge,
valid at ANY `reach` (including `.ownRank`) when `p.space = .global r.val`. -/
private theorem hb_sig_to_wait {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps rs} (inv : RingInvAt G persist vals s₀ c ps rs)
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {rid : Fin G.numRanks} (hpos : 0 < rid.val)
    {pidLast pid : Fin G.numRingCtas} {iSig iWS : Nat} {p : Addr}
    (hp_rank : p.space = .global r.val)
    (hlt : iSig < iWS)
    (hiS : c.history[iSig]? = some (Occurrence.issued (ringAgent G (G.ringPrev r) pidLast)
      (sigSetEm G (G.ringPrev r) pidLast ch ⟨rid.val - 1, by have := rid.isLt; omega⟩)))
    (hiW : c.history[iWS]? = some (Occurrence.issued (ringAgent G r pid) (waitSigEm G r pid ch rid))) :
    HB (ringLaunch G persist reach w vals) c.history p iSig iWS := by
  set rPrev := G.ringPrev r
  set ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
  have huniq : ∀ pid' (k : Nat),
      c.history[k]? = some (Occurrence.issued (ringAgent G rPrev pid') (sigSetEm G rPrev pid' ch ridPrev)) →
      k = iSig := by
    rcases inv.ringState rPrev ch ridPrev with ⟨_, _, _, _, hns⟩ | ⟨_, pidL, _, _, _, hsigSt⟩
    · exact (hns pidLast iSig hiS).elim
    · rcases hsigSt with ⟨_, _, hns⟩ | ⟨_, _, iS0, _, hu⟩
      · exact (hns pidLast iSig hiS).elim
      · have heq := hu pidLast iSig hiS; subst heq; exact hu
  have haddr_eq : G.symmSigAddr (G.ringPeer rPrev) ch (G.ringSegment rPrev ridPrev) =
      G.symmSigAddr r ch (G.ringSegment r rid) := by
    rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r rid hpos]
  have hrf : ReadsFrom c.history iSig iWS (.word (G.symmSigAddr r ch (G.ringSegment r rid))) := by
    refine ⟨hlt, fun k x hgt _ hkx => ?_, by simp [Counter.IsBarrier]⟩
    rw [← haddr_eq]
    exact ringHistEntry_extends_symmSig (inv.histClass k x hkx) (fun pid' heq => by
      subst heq; exact Nat.ne_of_gt hgt (huniq pid' k hkx))
  have hsync : SyncEdge (ringLaunch G persist reach w vals).reach p
      (ringAgent G rPrev pidLast, (sigSetEm G rPrev pidLast ch ridPrev).event)
      (ringAgent G r pid, (waitSigEm G r pid ch rid).event) := by
    refine ⟨.word (G.symmSigAddr r ch (G.ringSegment r rid)), .shmem .release, .shmem .acquire,
      by unfold sigSetEm Event.releaseOf?; dsimp only; rw [haddr_eq], rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, ringAgent, ringCta, Agent.rankOf, hp_rank]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hiS, Occurrence.event?, sigSetEm])
    (by simp [hiW, Occurrence.event?, waitSigEm])
    (by unfold sigSetEm Event.releaseOf?; dsimp only; rw [haddr_eq]) hrf

/-! ## All-Interleavings Data-Race Freedom (`ringGeom_drf`) -/

/-- All-interleavings `DRF` for the parametric D4 ring launch at arbitrary `G : D4Geom`,
both `persist = false/true`, and both `reach = .ownRank / .global`.
Explicitly cites A21 (`d4_ring_signal_fence_cumulative`) and A22 (`d4_ring_signal_wait_acquire`)
for the cross-rank NVSHMEM signal-to-payload visibility boundary. -/
theorem ringGeom_drf (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀)
    (_fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (_wsrc : Assumption.d4_ring_signal_wait_acquire) :
    DRF (ringLaunch G persist reach w vals) s₀ := by
  intro sched final hrun hrace
  obtain ⟨ps, rs, inv⟩ := ringInv_run hclr hrun
  have hcnt_uniq := prodCntRmw_unique hclr hrun
  have hrsc_uniq := rsCntRmw_unique hclr hrun
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hax, hay, hwr, hna, hnhb⟩ := hrace
  have hex := inv.histClass i x hxi
  have hey := inv.histClass j y hyj
  -- Helper: producer store `iSt` → `waitFlagEm` `iWF` (for any address `p`)
  have prod_to_waitFlag : ∀ {r ch p' pid iWF},
      final.history[iWF]? = some (Occurrence.issued (ringAgent G r pid) (waitFlagEm G r pid ch)) →
      ∃ iSt < iWF, final.history[iSt]? = some (Occurrence.segment (prodAgent G r ch p') ∅ (prodWriteSet G r ch p')) ∧
        HB (ringLaunch G persist reach w vals) final.history p iSt iWF := by
    intro r ch p' pid iWF hiWF
    have hclW := inv.histClass iWF _ hiWF
    -- Extract flagSetEm from RingHistEntry of waitFlagEm
    have hfl_ex : ∃ pLast iFlag, iFlag < iWF ∧
        final.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (flagSetEm G persist r ch pLast)) := by
      rcases hclW with
        ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
        ⟨r1, pid1, ch1, h, pL, iF, hltF, hiF⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ |
        ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
      · cases h
      · simp [Occurrence.issued.injEq, waitFlagEm, cntRmwEm] at h
      · simp [Occurrence.issued.injEq, waitFlagEm, flagSetEm] at h
      · cases h
      · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
        obtain ⟨rfl, rfl⟩ := ringAgent_inj ha
        have hev := congrArg Emission.event he
        simp only [waitFlagEm, Event.wait.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl⟩ := G.flagAddr_inj hev.1
        exact ⟨pL, iF, hltF, hiF⟩
      · simp [Occurrence.issued.injEq, waitFlagEm, waitSigEm] at h
      · cases h
      · simp [Occurrence.issued.injEq, waitFlagEm, rsCntRmwEm] at h
      · simp [Occurrence.issued.injEq, waitFlagEm, fenceEm] at h
      · simp [Occurrence.issued.injEq, waitFlagEm, sigSetEm] at h
      · cases h
    obtain ⟨pLast, iFlag, hltF, hiF⟩ := hfl_ex
    -- Extract iLast and iRmw for p' from RingHistEntry of flagSetEm
    have hclF := inv.histClass iFlag _ hiF
    have hlast_ex : ∃ iLast < iFlag,
        final.history[iLast]? = some (Occurrence.issued (prodAgent G r ch pLast) (cntRmwEm G r ch pLast)) ∧
        (∀ q z, q ≤ iLast → final.history[q]? = some z → z.extendsRelease (.word (G.cntAddr r ch))) ∧
        (∀ p1, ∃ iR ≤ iLast, final.history[iR]? = some (Occurrence.issued (prodAgent G r ch p1) (cntRmwEm G r ch p1))) := by
      rcases hclF with
        ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨r1, ch1, p1, h, iL, hltL, hiL, hRel, hAll⟩ | ⟨_, _, _, h, _⟩ |
        ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ |
        ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
      · cases h
      · simp [Occurrence.issued.injEq, flagSetEm, cntRmwEm] at h
      · obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj (Occurrence.issued.inj h).1
        exact ⟨iL, hltL, hiL, hRel, hAll⟩
      · cases h
      · simp [Occurrence.issued.injEq, flagSetEm, waitFlagEm] at h
      · simp [Occurrence.issued.injEq, flagSetEm, waitSigEm] at h
      · cases h
      · simp [Occurrence.issued.injEq, flagSetEm, rsCntRmwEm] at h
      · simp [Occurrence.issued.injEq, flagSetEm, fenceEm] at h
      · simp [Occurrence.issued.injEq, flagSetEm, sigSetEm] at h
      · cases h
    obtain ⟨iLast, hltL, hiL, hRelL, hAllL⟩ := hlast_ex
    obtain ⟨iR, hleR, hiR⟩ := hAllL p'
    -- Extract iSt from RingHistEntry of cntRmwEm p'
    have hclR := inv.histClass iR _ hiR
    have hst_ex : ∃ iSt < iR,
        final.history[iSt]? = some (Occurrence.segment (prodAgent G r ch p') ∅ (prodWriteSet G r ch p')) := by
      rcases hclR with
        ⟨_, _, _, h⟩ | ⟨r1, ch1, p1, h, iS, hltS, hiS⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
        ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ |
        ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
      · cases h
      · obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj (Occurrence.issued.inj h).1
        exact ⟨iS, hltS, hiS⟩
      · simp [Occurrence.issued.injEq, cntRmwEm, flagSetEm] at h
      · cases h
      · simp [Occurrence.issued.injEq, cntRmwEm, waitFlagEm] at h
      · simp [Occurrence.issued.injEq, cntRmwEm, waitSigEm] at h
      · cases h
      · simp [Occurrence.issued.injEq, cntRmwEm, rsCntRmwEm] at h
      · simp [Occurrence.issued.injEq, cntRmwEm, fenceEm] at h
      · simp [Occurrence.issued.injEq, cntRmwEm, sigSetEm] at h
      · cases h
    obtain ⟨iSt, hltS, hiSt⟩ := hst_ex
    have hb_st_rmw : HB (ringLaunch G persist reach w vals) final.history p iSt iR :=
      hb_po hltS hiSt hiR rfl rfl
    have hb_rmw_last : iR = iLast ∨ HB (ringLaunch G persist reach w vals) final.history p iR iLast := by
      by_cases he : iR = iLast
      · exact Or.inl he
      · exact Or.inr (hb_prod_cnt_rmw (by omega) hiR hiL (fun q z _ hql hqz => hRelL q z (Nat.le_of_lt hql) hqz))
    have hb_last_flag : HB (ringLaunch G persist reach w vals) final.history p iLast iFlag :=
      hb_po hltL hiL hiF rfl rfl
    have hb_flag_wf : HB (ringLaunch G persist reach w vals) final.history p iFlag iWF :=
      hb_flag_to_wait inv hltF hiF hiWF
    exact ⟨iSt, by omega, hiSt, Relation.TransGen.trans (hb_trans_le_right hb_st_rmw hb_rmw_last) (Relation.TransGen.trans hb_last_flag hb_flag_wf)⟩
  -- Helper: ring compute (ringPrev r, pid', ch, rid - 1) → waitSigEm (r, pid, ch, rid)
  have ringPrev_to_waitSig : ∀ {r pid pid' ch rid iWS} (hpos : 0 < rid.val),
      p.space = .global r.val →
      final.history[iWS]? = some (Occurrence.issued (ringAgent G r pid) (waitSigEm G r pid ch rid)) →
      ∃ iC < iWS,
        final.history[iC]? = some (Occurrence.segment (ringAgent G (G.ringPrev r) pid')
          (ringReadSet G (G.ringPrev r) pid' ch ⟨rid.val - 1, by have := rid.isLt; omega⟩)
          (ringWriteSet G (G.ringPrev r) pid' ch ⟨rid.val - 1, by have := rid.isLt; omega⟩)) ∧
        HB (ringLaunch G persist reach w vals) final.history p iC iWS := by
    intro r pid pid' ch rid iWS hpos hp_rank hiWS
    set rPrev := G.ringPrev r
    set ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
    have hclW := inv.histClass iWS _ hiWS
    have hsig_ex : ∃ pidLast iSig, iSig < iWS ∧
        final.history[iSig]? = some (Occurrence.issued (ringAgent G rPrev pidLast) (sigSetEm G rPrev pidLast ch ridPrev)) := by
      rcases hclW with
        ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
        ⟨_, _, _, h, _⟩ | ⟨r1, pid1, ch1, rid1, _, h, pidL, iS, hltS, hiS⟩ | ⟨_, _, _, _, h, _⟩ |
        ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
      · cases h
      · simp [Occurrence.issued.injEq, waitSigEm, cntRmwEm] at h
      · simp [Occurrence.issued.injEq, waitSigEm, flagSetEm] at h
      · cases h
      · simp [Occurrence.issued.injEq, waitSigEm, waitFlagEm] at h
      · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
        obtain ⟨rfl, rfl⟩ := ringAgent_inj ha
        have hev := congrArg Emission.event he
        simp only [waitSigEm, Event.wait.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.symmSigAddr_inj hev.1
        have hrid := G.ringSegment_inj_right hseg
        subst hrid
        exact ⟨pidL, iS, hltS, hiS⟩
      · cases h
      · simp [Occurrence.issued.injEq, waitSigEm, rsCntRmwEm] at h
      · simp [Occurrence.issued.injEq, waitSigEm, fenceEm] at h
      · simp [Occurrence.issued.injEq, waitSigEm, sigSetEm] at h
      · cases h
    obtain ⟨pidLast, iSig, hltS, hiS⟩ := hsig_ex
    have hclS := inv.histClass iSig _ hiS
    have hlast_ex : ∃ iLast < iSig,
        final.history[iLast]? = some (Occurrence.issued (ringAgent G rPrev pidLast) (rsCntRmwEm G rPrev pidLast ch ridPrev)) ∧
        (∀ pid1, ∃ iR ≤ iLast, final.history[iR]? = some (Occurrence.issued (ringAgent G rPrev pid1) (rsCntRmwEm G rPrev pid1 ch ridPrev))) := by
      rcases hclS with
        ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
        ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ |
        ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨r1, pid1, ch1, rid1, h, iL, hltL, hiL, hAll⟩ | ⟨_, h⟩
      · cases h
      · simp [Occurrence.issued.injEq, sigSetEm, cntRmwEm] at h
      · simp [Occurrence.issued.injEq, sigSetEm, flagSetEm] at h
      · cases h
      · simp [Occurrence.issued.injEq, sigSetEm, waitFlagEm] at h
      · simp [Occurrence.issued.injEq, sigSetEm, waitSigEm] at h
      · cases h
      · simp [Occurrence.issued.injEq, sigSetEm, rsCntRmwEm] at h
      · simp [Occurrence.issued.injEq, sigSetEm, fenceEm] at h
      · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
        obtain ⟨rfl, rfl⟩ := ringAgent_inj ha
        have hev := congrArg Emission.event he
        simp only [sigSetEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.symmSigAddr_inj hev.1
        have hrid := G.ringSegment_inj_right hseg
        subst hrid
        exact ⟨iL, hltL, hiL, hAll⟩
      · cases h
    obtain ⟨iLast, hltL, hiL, hAllL⟩ := hlast_ex
    obtain ⟨iR, hleR, hiR⟩ := hAllL pid'
    have hclR := inv.histClass iR _ hiR
    have hc_ex : ∃ iC < iR,
        final.history[iC]? = some (Occurrence.segment (ringAgent G rPrev pid')
          (ringReadSet G rPrev pid' ch ridPrev) (ringWriteSet G rPrev pid' ch ridPrev)) := by
      rcases hclR with
        ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
        ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ |
        ⟨r1, pid1, ch1, rid1, h, iC, hltC, hiC⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
      · cases h
      · simp [Occurrence.issued.injEq, rsCntRmwEm, cntRmwEm] at h
      · simp [Occurrence.issued.injEq, rsCntRmwEm, flagSetEm] at h
      · cases h
      · simp [Occurrence.issued.injEq, rsCntRmwEm, waitFlagEm] at h
      · simp [Occurrence.issued.injEq, rsCntRmwEm, waitSigEm] at h
      · cases h
      · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
        obtain ⟨rfl, rfl⟩ := ringAgent_inj ha
        have hev := congrArg Emission.event he
        simp only [rsCntRmwEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.rsCntAddr_inj hev.1
        have hrid := G.ringSegment_inj_right hseg
        subst hrid
        exact ⟨iC, hltC, hiC⟩
      · simp [Occurrence.issued.injEq, rsCntRmwEm, fenceEm] at h
      · simp [Occurrence.issued.injEq, rsCntRmwEm, sigSetEm] at h
      · cases h
    obtain ⟨iC, hltC, hiC⟩ := hc_ex
    have hb_c_rmw : HB (ringLaunch G persist reach w vals) final.history p iC iR :=
      hb_po hltC hiC hiR rfl rfl
    have hb_rmw_last : iR = iLast ∨ HB (ringLaunch G persist reach w vals) final.history p iR iLast := by
      by_cases he : iR = iLast
      · exact Or.inl he
      · exact Or.inr (hb_ring_cnt_rmw inv (by omega) hiR hiL)
    have hb_last_sig : HB (ringLaunch G persist reach w vals) final.history p iLast iSig :=
      hb_po hltL hiL hiS rfl rfl
    have hb_sig_ws : HB (ringLaunch G persist reach w vals) final.history p iSig iWS :=
      hb_sig_to_wait inv hpos hp_rank hltS hiS hiWS
    exact ⟨iC, by omega, hiC, Relation.TransGen.trans (hb_trans_le_right hb_c_rmw hb_rmw_last) (Relation.TransGen.trans hb_last_sig hb_sig_ws)⟩
  -- Helper: classify what region any occurrence `z` can access when `z.access p kz mz`
  -- Now case-split on `x` (`hex`) and `y` (`hey`), eliminating impossible region/atomic pairs immediately.
  rcases hex with
    ⟨rx, chx, px, rfl⟩ | ⟨rx, chx, px, rfl, _⟩ | ⟨rx, chx, px, rfl, _⟩ |
    ⟨rx, chx, px, rfl, iLx, hltLx, hiLx, hRelLx, hAllLx⟩ | ⟨rx, pidx, chx, rfl, _⟩ |
    ⟨rx, pidx, chx, ridx, _, rfl, _⟩ | ⟨rx, pidx, chx, ridx, rfl, ⟨iWFx, hltWFx, hiWFx⟩, hWSx⟩ |
    ⟨rx, pidx, chx, ridx, rfl, _⟩ | ⟨rx, pidx, rfl⟩ | ⟨rx, pidx, chx, ridx, rfl, _⟩ | ⟨ax, rfl⟩
  -- Case x = prodStoreSeg: accesses `p ∈ prodWriteSet G rx chx px` (region `gemm_out`)
  · cases k <;> cases m <;> simp [Occurrence.access] at hax
    have hpx_ne : (prodWriteSet G rx chx px).Nonempty := ⟨p, hax⟩
    cases hd : decodeGemm G rx chx px p with
    | none => change (decodeGemm G rx chx px p).isSome = true at hax; simp [hd] at hax
    | some u =>
      rcases u with ⟨seg, t, slot, cl⟩
      obtain ⟨rfl, hown⟩ := decodeGemm_eq_some_iff.mp hd
      rcases hey with
        ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
        ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
        ⟨ry, pidy, chy, ridy, rfl, ⟨iWFy, hltWFy, hiWFy⟩, _⟩ |
        ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
      · -- prodStore vs prodStore on gemm_out → same (rx, chx, px), unique in history!
        cases k' <;> cases m' <;> simp [Occurrence.access] at hay
        cases hd2 : decodeGemm G ry chy py (G.gemmAddr rx seg t slot chx cl) with
        | none => change (decodeGemm G ry chy py _).isSome = true at hay; simp [hd2] at hay
        | some u2 =>
          obtain ⟨haddr, hown2⟩ := decodeGemm_eq_some_iff.mp hd2
          obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ := G.gemmAddr_inj haddr
          have hp_eq : px = py := hown.symm.trans hown2
          subst hp_eq
          exact Nat.ne_of_lt hij ((inv.prodMilestones rx chx px).2.2.1 hpx_ne i j hxi hyj)
      · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, cntAddr] at this
      · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, flagAddr] at this
      · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
        simp [prodResetSet] at hay
        have := congrArg Addr.region hay; simp [gemmAddr, cntAddr] at this
      · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, flagAddr] at this
      · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, symmSigAddr] at this
      · -- prodStore vs ringCompute reading gemm_out → HB via flagSet/waitFlag!
        cases k' <;> cases m' <;> simp [Occurrence.access] at hay
        · rcases hay with ⟨ty, cly, sloty, _, haddr⟩ | ⟨_, ty, cly, _, haddr⟩
          · obtain ⟨rfl, _, _, _, rfl, _⟩ := G.gemmAddr_inj haddr
            obtain ⟨iSt, _, hiSt, hb_wf⟩ := prod_to_waitFlag (p' := px) hiWFy
            have hi_eq : i = iSt := (inv.prodMilestones rx chx px).2.2.1 hpx_ne i iSt hxi hiSt
            subst hi_eq
            exact hnhb (Relation.TransGen.trans hb_wf (hb_po hltWFy hiWFy hyj rfl rfl))
          · have := congrArg Addr.region haddr; simp [gemmAddr, symmBufAddr] at this
        · change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy _).isSome
                  else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy _).isSome) = true at hay
          split at hay <;> simp [decodeOut, decodeSymmBuf, gemmAddr] at hay
      · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, rsCntAddr] at this
      · simp [Occurrence.access, fenceEm, Event.accesses] at hay
      · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, symmSigAddr] at this
      · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = cntRmwEm: accesses `cntAddr rx chx` with `.atomic .gpu .acqRel`
  · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, iLy, hltLy, hiLy, hRelLy, hAllLy⟩ | ⟨ry, pidy, chy, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, _, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      exact cntAddr_not_in_prodWriteSet G ry rx chy chx py hay
    · -- cntRmwEm vs cntRmwEm on same cntAddr → both on rank rx, AtomicFor holds!
      simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay
      obtain ⟨rfl, rfl⟩ := G.cntAddr_inj haddr
      exact hna (by simp [Occurrence.owner, cntRmwEm, Mode.AtomicFor, Scope.covers, prodAgent, prodCta, Agent.rankOf])
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, flagAddr] at this
    · -- cntRmwEm vs prodResetSeg on same cntAddr → HB via cntRmw release sequence + PO to reset!
      cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay
      obtain ⟨rfl, rfl⟩ := G.cntAddr_inj hay
      obtain ⟨iR, hleR, hiR⟩ := hAllLy px
      have hi_eq : i = iR := hcnt_uniq rx chx px i iR hxi hiR
      subst hi_eq
      have hb_to_last : i = iLy ∨ HB (ringLaunch G persist reach w vals) final.history (G.cntAddr rx chx) i iLy := by
        by_cases he : i = iLy
        · exact Or.inl he
        · exact Or.inr (hb_prod_cnt_rmw (by omega) hiR hiLy (fun q z _ hql hqz => hRelLy q z (Nat.le_of_lt hql) hqz))
      exact hnhb (hb_trans_le hb_to_last (hb_po hltLy hiLy hyj rfl rfl))
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨_, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [cntAddr, gemmAddr, symmBufAddr] at this)
      · exact cntAddr_not_in_ringWriteSet G ry rx pidy chy chx ridy hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = flagSetEm: accesses `flagAddr rx chx` with `.atomic (if persist then .sys else .gpu) .release`
  · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py (G.flagAddr rx chx)).isSome = true at hay; simp [decodeGemm, flagAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay
      obtain ⟨rfl, rfl⟩ := G.flagAddr_inj haddr
      exact hna (by cases persist <;> simp [Occurrence.owner, flagSetEm, Mode.AtomicFor, Scope.covers, prodAgent, prodCta, Agent.rankOf])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [flagAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay
      obtain ⟨rfl, rfl⟩ := G.flagAddr_inj haddr
      exact hna (by cases persist <;> simp [Occurrence.owner, flagSetEm, waitFlagEm, Mode.AtomicFor, Scope.covers,
        prodAgent, prodCta, ringAgent, ringCta, Agent.rankOf])
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨_, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [flagAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy (G.flagAddr rx chx)).isSome
                else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy (G.flagAddr rx chx)).isSome) = true at hay
        split at hay <;> simp [decodeOut, decodeSymmBuf, flagAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = prodResetSeg: accesses `cntAddr rx chx` (plain write)
  · cases k <;> cases m <;> simp [Occurrence.access] at hax
    simp [prodResetSet] at hax; subst hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      exact cntAddr_not_in_prodWriteSet G ry rx chy chx py hay
    · -- prodResetSeg before cntRmwEm? Impossible: all cntRmwEms precede prodResetSeg!
      simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay
      obtain ⟨rfl, rfl⟩ := G.cntAddr_inj haddr
      obtain ⟨iR, hleR, hiR⟩ := hAllLx py
      have hj_eq : j = iR := hcnt_uniq rx chx py j iR hyj hiR
      omega
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, flagAddr] at this
    · -- prodResetSeg vs prodResetSeg on same cntAddr: only unique pLast can reset, unique in history!
      cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay
      obtain ⟨rfl, rfl⟩ := G.cntAddr_inj hay
      have hpx_py : px = py := by
        rcases inv.prodState rx chx with ⟨_, hvals, _⟩ | ⟨_, pL, _, hoth, _⟩
        · have hx7 : ps rx chx px = 7 := by
            by_contra hne7; exact (inv.prodMilestones rx chx px).2.2.2.2.2.1 hne7 i hxi
          have := hvals px; omega
        · have hx7 : ps rx chx px = 7 := by
            by_contra hne7; exact (inv.prodMilestones rx chx px).2.2.2.2.2.1 hne7 i hxi
          have hy7 : ps rx chx py = 7 := by
            by_contra hne7; exact (inv.prodMilestones rx chx py).2.2.2.2.2.1 hne7 j hyj
          have h1 : px = pL := by by_contra hne; have := hoth px hne; omega
          have h2 : py = pL := by by_contra hne; have := hoth py hne; omega
          exact h1.trans h2.symm
      subst hpx_py
      exact Nat.ne_of_lt hij ((inv.prodMilestones rx chx px).2.2.2.2.2.2 i j hxi hyj)
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨_, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [cntAddr, gemmAddr, symmBufAddr] at this)
      · exact cntAddr_not_in_ringWriteSet G ry rx pidy chy chx ridy hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = waitFlagEm: read-only `.atomic .gpu .acquire` on `flagAddr rx chx`
  · simp [Occurrence.access, waitFlagEm, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py (G.flagAddr rx chx)).isSome = true at hay; simp [decodeGemm, flagAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay
      obtain ⟨rfl, rfl⟩ := G.flagAddr_inj haddr
      exact hna (by cases persist <;> simp [Occurrence.owner, flagSetEm, waitFlagEm, Mode.AtomicFor, Scope.covers,
        prodAgent, prodCta, ringAgent, ringCta, Agent.rankOf])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [flagAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      obtain ⟨rfl, _, _⟩ := hay; simp [AccessKind.writes] at hwr
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨_, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [flagAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy (G.flagAddr rx chx)).isSome
                else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy (G.flagAddr rx chx)).isSome) = true at hay
        split at hay <;> simp [decodeOut, decodeSymmBuf, flagAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = waitSigEm: read-only `.shmem .acquire` on `symmSigAddr rx chx (ringSegment rx ridx)`
  · simp [Occurrence.access, waitSigEm, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, symmSigAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, flagAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [symmSigAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      obtain ⟨rfl, _, _⟩ := hay; simp [AccessKind.writes] at hwr
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨_, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [symmSigAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy _).isSome
                else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy _).isSome) = true at hay
        split at hay <;> simp [decodeOut, decodeSymmBuf, symmSigAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, _, rfl⟩ := hay
      exact hna (by simp [Mode.AtomicFor])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = ringComputeSeg: either reads `gemm_out` / `symm_reduced_topk`, or writes `symm_reduced_topk` / `moe_out`
  · cases k <;> cases m <;> simp [Occurrence.access] at hax
    · -- x reads `p ∈ ringReadSet G rx pidx chx ridx` (so y MUST write `p`!)
      have hwy : k'.writes = true := by
        rcases hwr with h | h
        · cases h
        · exact h
      rcases hax with ⟨tx, clx, slotx, hownx, rfl⟩ | ⟨hnezx, tx, clx, hownx, rfl⟩
      · -- x reads `gemmAddr rx (ringSegment rx ridx) tx slotx chx clx` → y must be prodStoreSeg!
        rcases hey with
          ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
          ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
          ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
          ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
        · -- ringCompute reading gemm_out BEFORE prodStore? Impossible: prodStore < waitFlag < ringCompute!
          cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hwy
          have hpy_ne : (prodWriteSet G ry chy py).Nonempty := ⟨_, hay⟩
          cases hd : decodeGemm G ry chy py (G.gemmAddr rx (G.ringSegment rx ridx) tx slotx chx clx) with
          | none => change (decodeGemm G ry chy py _).isSome = true at hay; simp [hd] at hay
          | some u =>
            obtain ⟨haddr, _⟩ := decodeGemm_eq_some_iff.mp hd
            obtain ⟨rfl, _, _, _, rfl, _⟩ := G.gemmAddr_inj haddr
            obtain ⟨iSt, hltSt, hiSt, _⟩ := prod_to_waitFlag (p' := py) hiWFx
            have hj_eq : j = iSt := (inv.prodMilestones rx chx py).2.2.1 hpy_ne j iSt hyj hiSt
            omega
        · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [gemmAddr, cntAddr] at this
        · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [gemmAddr, flagAddr] at this
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
          simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [gemmAddr, cntAddr] at this
        · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay; rw [hay.1] at hwy; cases hwy
        · simp [Occurrence.access, waitSigEm, Event.accesses] at hay; rw [hay.1] at hwy; cases hwy
        · cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hwy
          change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy _).isSome
                  else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy _).isSome) = true at hay
          split at hay <;> simp [decodeOut, decodeSymmBuf, gemmAddr] at hay
        · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [gemmAddr, rsCntAddr] at this
        · simp [Occurrence.access, fenceEm, Event.accesses] at hay
        · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [gemmAddr, symmSigAddr] at this
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · -- x reads `symmBufAddr rx (ringSegment rx ridx) tx chx clx` (ridx > 0) → y must write symmBufAddr!
        have hposx : 0 < ridx.val := by omega
        obtain ⟨iWSx, hltWSx, hiWSx⟩ := hWSx hposx
        rcases hey with
          ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
          ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
          ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
          ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
          change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, symmBufAddr] at hay
        · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [symmBufAddr, cntAddr] at this
        · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [symmBufAddr, flagAddr] at this
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
          simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [symmBufAddr, cntAddr] at this
        · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay; rw [hay.1] at hwy; cases hwy
        · simp [Occurrence.access, waitSigEm, Event.accesses] at hay; rw [hay.1] at hwy; cases hwy
        · -- ringCompute reading symmBuf BEFORE peer ringCompute writes it? Impossible!
          cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hwy
          have hwy_ne : (ringWriteSet G ry pidy chy ridy).Nonempty := ⟨_, hay⟩
          change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy _).isSome
                  else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy _).isSome) = true at hay
          split at hay
          · simp [decodeOut, symmBufAddr] at hay
          · cases hd : decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy
                (G.symmBufAddr rx (G.ringSegment rx ridx) tx chx clx) with
            | none => simp [hd] at hay
            | some u =>
              obtain ⟨haddr, howny⟩ := decodeSymmBuf_eq_some_iff.mp hd
              obtain ⟨hpeer, hseg, _, rfl, _⟩ := G.symmBufAddr_inj haddr
              have hry : ry = G.ringPrev rx := by rw [hpeer, G.ringPrev_ringPeer]
              subst hry
              have hridy : ridy = ⟨ridx.val - 1, by have := ridx.isLt; omega⟩ := by
                have hseg' : G.ringSegment (G.ringPrev rx) ridy =
                    G.ringSegment (G.ringPrev rx) ⟨ridx.val - 1, by have := ridx.isLt; omega⟩ := by
                  rw [← hseg, G.ringSegment_prev_pred rx ridx hposx]
                exact G.ringSegment_inj_right hseg'
              rw [hridy] at hwy_ne hyj
              obtain ⟨iC, hltC, hiC, _⟩ := ringPrev_to_waitSig (pid' := pidy) hposx rfl hiWSx
              have hj_eq : j = iC := (inv.ringMilestones (G.ringPrev rx) pidy chx
                ⟨ridx.val - 1, by have := ridx.isLt; omega⟩).2.2.2.2.1 hwy_ne j iC hyj hiC
              omega
        · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [symmBufAddr, rsCntAddr] at this
        · simp [Occurrence.access, fenceEm, Event.accesses] at hay
        · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [symmBufAddr, symmSigAddr] at this
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    · -- x writes `p ∈ ringWriteSet G rx pidx chx ridx` (either `moe_out` or `symm_reduced_topk`)
      have hwx_ne : (ringWriteSet G rx pidx chx ridx).Nonempty := ⟨p, hax⟩
      change (if (ridx.val + 1 == G.numRanks) then (decodeOut G rx chx pidx p).isSome
              else (decodeSymmBuf G (G.ringPeer rx) (G.ringSegment rx ridx) chx pidx p).isSome) = true at hax
      by_cases hlastx : (ridx.val + 1 == G.numRanks) = true
      · -- x writes `moe_out` (never read; unique writer!)
        simp only [hlastx, ↓reduceIte] at hax
        cases hd : decodeOut G rx chx pidx p with
        | none => simp [hd] at hax
        | some u =>
          rcases u with ⟨tx, clx⟩
          obtain ⟨rfl, hownx⟩ := decodeOut_eq_some_iff.mp hd
          rcases hey with
            ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
            ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
            ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
            ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, outAddr] at hay
          · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, cntAddr] at this
          · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, flagAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [outAddr, cntAddr] at this
          · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, flagAddr] at this
          · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, symmSigAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            · rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨_, _, _, _, haddr⟩ <;>
                (have := congrArg Addr.region haddr; simp [outAddr, gemmAddr, symmBufAddr] at this)
            · change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy _).isSome
                      else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy _).isSome) = true at hay
              by_cases hlasty : (ridy.val + 1 == G.numRanks) = true
              · simp only [hlasty, ↓reduceIte] at hay
                cases hd2 : decodeOut G ry chy pidy (G.outAddr rx tx chx clx) with
                | none => simp [hd2] at hay
                | some u2 =>
                  obtain ⟨haddr, howny⟩ := decodeOut_eq_some_iff.mp hd2
                  obtain ⟨rfl, rfl, rfl, rfl⟩ := G.outAddr_inj haddr
                  have hpid_eq : pidx = pidy := hownx.symm.trans howny
                  have hrid_eq : ridx = ridy := Fin.ext (by simp only [beq_iff_eq] at hlastx hlasty; omega)
                  subst hpid_eq; subst hrid_eq
                  exact Nat.ne_of_lt hij ((inv.ringMilestones rx pidx chx ridx).2.2.2.2.1 hwx_ne i j hxi hyj)
              · simp only [hlasty, Bool.false_eq_true, ↓reduceIte] at hay
                simp [decodeSymmBuf, outAddr] at hay
          · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, rsCntAddr] at this
          · simp [Occurrence.access, fenceEm, Event.accesses] at hay
          · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, symmSigAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · -- x writes `symmBufAddr (ringPeer rx) (ringSegment rx ridx) tx chx clx` (ridx + 1 < numRanks)
        simp only [hlastx, Bool.false_eq_true, ↓reduceIte] at hax
        cases hd : decodeSymmBuf G (G.ringPeer rx) (G.ringSegment rx ridx) chx pidx p with
        | none => simp [hd] at hax
        | some u =>
          rcases u with ⟨tx, clx⟩
          obtain ⟨rfl, hownx⟩ := decodeSymmBuf_eq_some_iff.mp hd
          rcases hey with
            ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
            ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
            ⟨ry, pidy, chy, ridy, rfl, _, hWSy⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
            ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, symmBufAddr] at hay
          · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, cntAddr] at this
          · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, flagAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [symmBufAddr, cntAddr] at this
          · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, flagAddr] at this
          · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, symmSigAddr] at this
          · -- ringCompute writing symmBuf vs ringCompute reading or writing symmBuf!
            cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            · -- y reads symmBuf → HB via rsCntRmw release sequence + sigSetEm/waitSigEm + PO!
              rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨hnezy, ty, cly, howny, haddr⟩
              · have := congrArg Addr.region haddr; simp [symmBufAddr, gemmAddr] at this
              · obtain ⟨hpeer, hseg, _, rfl, _⟩ := G.symmBufAddr_inj haddr
                have hry : ry = G.ringPeer rx := hpeer.symm
                subst hry
                have hposy : 0 < ridy.val := by omega
                obtain ⟨iWSy, hltWSy, hiWSy⟩ := hWSy hposy
                have hrx_prev : rx = G.ringPrev (G.ringPeer rx) := (G.ringPrev_ringPeer rx).symm
                have hridx_eq : ridx = ⟨ridy.val - 1, by have := ridy.isLt; omega⟩ := by
                  have h1 := G.ringSegment_prev_pred (G.ringPeer rx) ridy hposy
                  rw [G.ringPrev_ringPeer] at h1
                  exact G.ringSegment_inj_right (hseg.trans h1.symm)
                obtain ⟨iC, _, hiC, hb_ws⟩ := ringPrev_to_waitSig (pid' := pidx) hposy rfl hiWSy
                rw [← hrx_prev, ← hridx_eq] at hiC
                have hi_eq : i = iC := (inv.ringMilestones rx pidx chx ridx).2.2.2.2.1 hwx_ne i iC hxi hiC
                subst hi_eq
                exact hnhb (Relation.TransGen.trans hb_ws (hb_po hltWSy hiWSy hyj rfl rfl))
            · -- y writes symmBuf → same (rx, pidx, chx, ridx), unique in history!
              change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy _).isSome
                      else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy _).isSome) = true at hay
              split at hay
              · simp [decodeOut, symmBufAddr] at hay
              · cases hd2 : decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy
                    (G.symmBufAddr (G.ringPeer rx) (G.ringSegment rx ridx) tx chx clx) with
                | none => simp [hd2] at hay
                | some u2 =>
                  obtain ⟨haddr, howny⟩ := decodeSymmBuf_eq_some_iff.mp hd2
                  obtain ⟨hpeer, hseg, rfl, rfl, rfl⟩ := G.symmBufAddr_inj haddr
                  have hry := G.ringPeer_inj hpeer
                  subst hry
                  have hridy := G.ringSegment_inj_right hseg
                  subst hridy
                  have hpid_eq : pidx = pidy := hownx.symm.trans howny
                  subst hpid_eq
                  exact Nat.ne_of_lt hij ((inv.ringMilestones rx pidx chx ridx).2.2.2.2.1 hwx_ne i j hxi hyj)
          · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, rsCntAddr] at this
          · simp [Occurrence.access, fenceEm, Event.accesses] at hay
          · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, symmSigAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = rsCntRmwEm: `.atomic .sys .acqRel` on `rsCntAddr rx chx (ringSegment rx ridx)`
  · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, rsCntAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, flagAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [rsCntAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨_, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [rsCntAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy _).isSome
                else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy _).isSome) = true at hay
        split at hay <;> simp [decodeOut, decodeSymmBuf, rsCntAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, _, rfl⟩ := hay
      exact hna (by simp [Mode.AtomicFor, Scope.covers])
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = fenceEm: accesses nothing
  · simp [Occurrence.access, fenceEm, Event.accesses] at hax
  -- Case x = sigSetEm: `.shmem .release` on `symmSigAddr`
  · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ |
      ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, symmSigAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, flagAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [symmSigAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      obtain ⟨rfl, _, rfl⟩ := hay; exact hna (by simp [Mode.AtomicFor])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, haddr⟩ | ⟨_, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [symmSigAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOut G ry chy pidy _).isSome
                else (decodeSymmBuf G (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy _).isSome) = true at hay
        split at hay <;> simp [decodeOut, decodeSymmBuf, symmSigAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, _, rfl⟩ := hay; exact hna (by simp [Mode.AtomicFor])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- Case x = idleSeg: accesses nothing
  · cases k <;> cases m <;> simp [Occurrence.access] at hax

/-! ## Step-Enablement Helpers, `NoFault`, `Safe`, and `CanCompleteFromEveryPrefix` -/

private theorem ringInv_no_inFlight {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs) (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have h0 : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    rw [Machine.trace, List.mem_filterMap] at hae
    obtain ⟨x, hxmem, hxe⟩ := hae
    obtain ⟨idx, hidx⟩ := List.mem_iff_getElem?.mp hxmem
    simp only [decide_eq_true_eq]
    rcases inv.histClass idx x hidx with
      ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ |
      ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, _, _, rfl, _⟩ | ⟨_, _, _, _, rfl, _⟩ |
      ⟨_, _, _, _, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, _, rfl, _⟩ | ⟨_, rfl⟩ <;>
      (simp [Occurrence.event?, cntRmwEm, flagSetEm, waitFlagEm, waitSigEm, rsCntRmwEm, fenceEm, sigSetEm] at hxe;
       try (subst hxe; intro h; cases h))
  omega

private theorem ringInv_no_pendingFence {G : D4Geom} {persist : Bool} {vals s₀ c ps rs}
    (inv : RingInvAt G persist vals s₀ c ps rs) (e : Emission) : ¬ PendingFence c.toMachine e := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [inv.noPending] at ho; cases ho)

private theorem prod_step_exists {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps rs} (inv : RingInvAt G persist vals s₀ c ps rs)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk)
    {cur : Cursor (RingPC G)} (hcur : c.pc (prodAgent G r ch p) = some cur) :
    ∃ next, step (ringLaunch G persist reach w vals) c (.agent (prodAgent G r ch p)) next := by
  have hpc := inv.prodPC r ch p; rw [hcur] at hpc
  have hnoIF := ringInv_no_inFlight inv
  have hnoPF := ringInv_no_pendingFence inv
  rcases hval : ps r ch p with _ | _ | _ | _ | _ | _ | _ | _ <;> (rw [hval] at hpc; simp [prodCursorAt] at hpc)
  · subst hpc
    refine ⟨_, step.segment (seg := prodStoreSeg G vals r ch p) hcur (by rw [ringLaunch_prog_prod]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    refine ⟨?_, hnoIF addr⟩
    rcases hmem with hR | hW
    · cases hR
    · change (decodeGemm G r ch p addr).isSome = true at hW
      cases hd : decodeGemm G r ch p addr with
      | none => simp [hd] at hW
      | some u =>
        rw [(decodeGemm_eq_some_iff.mp hd).1]
        simp [AccessibleAt, Accessible, prodAgent, prodCta, Agent.rankOf, gemmAddr]
  · subst hpc
    have hmc : ∃ old, c.count? (ringLaunch G persist reach w vals).initialCount (.word (G.cntAddr r ch)) = some old := by
      rcases inv.prodState r ch with ⟨_, _, hm, _⟩ | ⟨_, pL, _, _, hm, _⟩
      · exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
      · by_cases h7 : ps r ch pL = 7 <;> simp [h7] at hm <;> exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
    obtain ⟨old, hold⟩ := hmc
    refine ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
      (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ old (fun _ => hold)) (FireGroup.nil _))⟩
    intro _ q _ hq
    simp [cntRmwEm, Event.accesses, Bump.accesses] at hq
    rw [hq.2.1]; simp [AccessibleAt, Accessible, cntRmwEm, prodAgent, prodCta, Agent.rankOf, cntAddr]
  · subst hpc
    refine ⟨_, step.segment (seg := idleSeg (prodCta G r ch p)) hcur (by rw [ringLaunch_prog_prod]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    rcases hmem with hR | hW
    · cases hR
    · simp [idleSeg, mkGlobalSeg] at hW
  · subst hpc
    refine ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
      (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))⟩
    intro _ q _ hq
    simp [flagSetEm, Event.accesses, Bump.accesses] at hq
    rw [hq.2.1]; simp [AccessibleAt, Accessible, flagSetEm, prodAgent, prodCta, Agent.rankOf, flagAddr]
  · subst hpc
    refine ⟨_, step.segment (seg := prodResetSeg G r ch p) hcur (by rw [ringLaunch_prog_prod]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    refine ⟨?_, hnoIF addr⟩
    rcases hmem with hR | hW
    · cases hR
    · simp [prodResetSeg, mkGlobalSeg] at hW
      rw [hW]; simp [AccessibleAt, Accessible, prodAgent, prodCta, Agent.rankOf, cntAddr]
  · subst hpc
    refine ⟨_, step.segment (seg := idleSeg (prodCta G r ch p)) hcur (by rw [ringLaunch_prog_prod]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    rcases hmem with hR | hW
    · cases hR
    · simp [idleSeg, mkGlobalSeg] at hW

private theorem ring_ready_step_exists {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps rs} (inv : RingInvAt G persist vals s₀ c ps rs)
    (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (pc : RingPC G)
    (hcur : c.pc (ringAgent G r pid) = some (.ready pc)) :
    ∃ next, step (ringLaunch G persist reach w vals) c (.agent (ringAgent G r pid)) next := by
  have hnoIF := ringInv_no_inFlight inv
  cases pc with
  | prodStore | prodSetFlag | prodResetCnt | prodDone | ringWaitFlag _ | ringWaitSig _ _ | ringFence _ _ | ringSignal _ _ | ringDone =>
    refine ⟨_, step.segment (seg := idleSeg (ringCta G r pid)) hcur (by rw [ringLaunch_prog_ring]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    rcases hmem with hR | hW
    · cases hR
    · simp [idleSeg, mkGlobalSeg] at hW
  | ringCompute ch rid =>
    refine ⟨_, step.segment (seg := ringComputeSeg G r pid ch rid) hcur (by rw [ringLaunch_prog_ring]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    refine ⟨?_, hnoIF addr⟩
    rcases hmem with hR | hW
    · rcases hR with ⟨t, cl, slot, _, rfl⟩ | ⟨_, t, cl, _, rfl⟩
      · simp [AccessibleAt, Accessible, ringAgent, ringCta, Agent.rankOf, gemmAddr]
      · simp [AccessibleAt, Accessible, ringLaunch, isSymm, symmBufAddr]
    · simp only [ringComputeSeg, mkGlobalSeg, Set.mem_setOf_eq] at hW
      split at hW
      · cases hd : decodeOut G r ch pid addr with
        | none => simp [hd] at hW
        | some _ => rw [(decodeOut_eq_some_iff.mp hd).1]; simp [AccessibleAt, Accessible, ringAgent, ringCta, Agent.rankOf, outAddr]
      · cases hd : decodeSymmBuf G (G.ringPeer r) (G.ringSegment r rid) ch pid addr with
        | none => simp [hd] at hW
        | some _ => rw [(decodeSymmBuf_eq_some_iff.mp hd).1]; simp [AccessibleAt, Accessible, ringLaunch, isSymm, symmBufAddr]

/-- No-fault theorem for `ringLaunch` at arbitrary `G : D4Geom` (zero A21/A22 needed). -/
theorem ringGeom_no_fault (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀) :
    ∀ sched c, Run (ringLaunch G persist reach w vals) ((ringLaunch G persist reach w vals).initial s₀) sched c →
      ¬ Fault (ringLaunch G persist reach w vals) c := by
  intro sched c hrun hfault
  obtain ⟨ps, rs, inv⟩ := ringInv_run hclr hrun
  rcases hfault with ⟨a, cur, hcur, hnostep, hbad⟩ | ⟨o, ho, _⟩
  · cases hw : ringWho? G a with
    | none => rw [inv.otherNone a hw] at hcur; cases hcur
    | some who =>
      have ha := eq_of_ringWho? hw; subst ha
      cases who with
      | prod r ch p =>
        exact hnostep (prod_step_exists inv r ch p hcur)
      | ring r pid =>
        dsimp only [RingWho.agent] at hcur hnostep hbad
        cases cur with
        | ready pc => exact hnostep (ring_ready_step_exists inv r pid pc hcur)
        | waiting h t cont =>
          have hnoIF := ringInv_no_inFlight inv
          have hnoPF := ringInv_no_pendingFence inv
          have hpc := inv.ringPC r pid; rw [hcur] at hpc
          rcases ringCursorAt_waiting_cases (inv.rsBound r pid) (inv.ringNoWait0 r pid) hpc.symm with
            ⟨ch, hrs, rfl, rfl, rfl⟩ | ⟨ch, rid, ⟨hpos, hrs, rfl, rfl, rfl⟩ |
            ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩⟩
          · -- waitFlagEm: flagAddr is 0 (BlockedGroup) or 1 (fires!)
            have hfl_val : c.mem.cell (G.flagAddr r ch) = .of .nat 0 ∨ c.mem.cell (G.flagAddr r ch) = .of .nat 1 := by
              rcases inv.prodState r ch with ⟨_, _, _, hm, _⟩ | ⟨_, pL, _, _, _, hm, _⟩
              · exact Or.inl hm
              · split at hm <;> [exact Or.inr hm; exact Or.inl hm]
            rcases hfl_val with h0 | h1
            · apply hbad; refine ⟨by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl, ?_⟩
              exact ⟨[], waitFlagEm G r pid ch, [], c.toMachine, [], rfl, FireGroup.nil _,
                (fun _ q _ hq => by simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, waitFlagEm, ringAgent, ringCta, Agent.rankOf, flagAddr]),
                (fun _ q _ _ => hnoIF q),
                Or.inr ⟨.word (G.flagAddr r ch), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl, by simp [Machine.count?, h0], by simp [Cmp.holds]⟩⟩
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, waitFlagEm, ringAgent, ringCta, Agent.rankOf, flagAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, h1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
          · -- waitSigEm: symmSigAddr is 0 (BlockedGroup) or 1 (fires!)
            set rPrev := G.ringPrev r
            set ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
            have haddr_eq : G.symmSigAddr (G.ringPeer rPrev) ch (G.ringSegment rPrev ridPrev) =
                G.symmSigAddr r ch (G.ringSegment r rid) := by
              rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r rid hpos]
            have hsig_val : c.mem.cell (G.symmSigAddr r ch (G.ringSegment r rid)) = .of .nat 0 ∨
                c.mem.cell (G.symmSigAddr r ch (G.ringSegment r rid)) = .of .nat 1 := by
              rcases inv.ringState rPrev ch ridPrev with ⟨_, _, _, hm, _⟩ | ⟨_, _, _, _, _, (⟨_, hm, _⟩ | ⟨_, hm, _⟩)⟩ <;>
                rw [haddr_eq] at hm
              · exact Or.inl hm
              · exact Or.inl hm
              · exact Or.inr hm
            rcases hsig_val with h0 | h1
            · apply hbad; refine ⟨by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl, ?_⟩
              exact ⟨[], waitSigEm G r pid ch rid, [], c.toMachine, [], rfl, FireGroup.nil _,
                (fun _ q _ hq => by simp [waitSigEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, ringLaunch, isSymm, symmSigAddr]),
                (fun _ q _ _ => hnoIF q),
                Or.inr ⟨.word (G.symmSigAddr r ch (G.ringSegment r rid)), .eq, 1, .shmem .acquire, 0, rfl, rfl, by simp [Machine.count?, h0], by simp [Cmp.holds]⟩⟩
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [waitSigEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, ringLaunch, isSymm, symmSigAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, h1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
          · -- rsCntRmwEm: always fires!
            have hmc : ∃ old, c.count? (ringLaunch G persist reach w vals).initialCount (.word (G.rsCntAddr r ch (G.ringSegment r rid))) = some old := by
              rcases inv.ringState r ch rid with ⟨_, _, hm, _⟩ | ⟨_, _, _, hm, _⟩ <;> exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
            obtain ⟨old, hold⟩ := hmc
            exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
              (FireGroup.cons (fun _ q _ hq => by simp [rsCntRmwEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, rsCntRmwEm, ringAgent, ringCta, Agent.rankOf, rsCntAddr])
                (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ old (fun _ => hold)) (FireGroup.nil _))⟩
          · -- fenceEm: always fires!
            exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
              (FireGroup.cons (fun _ _ _ hq => by simp [fenceEm, Event.accesses] at hq)
                (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.fence _ _) (FireGroup.nil _))⟩
          · -- sigSetEm: always fires!
            exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
              (FireGroup.cons (fun _ q _ hq => by simp [sigSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, ringLaunch, isSymm, symmSigAddr])
                (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))⟩
  · rw [inv.noPending] at ho; cases ho

/-- Full `Safe` (`DRF ∧ NoFault`) for `ringLaunch` at arbitrary `G : D4Geom`. -/
theorem ringGeom_safe (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Safe (ringLaunch G persist reach w vals) s₀ :=
  ⟨ringGeom_sound G persist reach w vals,
   ringGeom_drf G persist reach w vals s₀ hclr fsrc wsrc,
   ringGeom_no_fault G persist reach w vals s₀ hclr⟩

/-! ## `CanCompleteFromEveryPrefix` & `Completes` (Minimum-Stage Progress) -/

private def prodRem : Nat → Nat
  | 0 => 5
  | 1 => 4
  | 2 => 3
  | 3 => 2
  | 4 => 1
  | 5 => 1
  | _ => 0

private def ringMeasure (G : D4Geom)
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (rs : Fin G.numRanks → Fin G.numRingCtas → Nat) : Nat :=
  (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ p : Fin G.numProdPerChunk, prodRem (ps r ch p)) +
  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, (G.nChunks * chunkStride G + 1 - rs r pid))

private theorem prodRem_zero_iff {k : Nat} : prodRem k = 0 ↔ 6 ≤ k := by
  rcases k with _ | _ | _ | _ | _ | _ | k <;> simp [prodRem]

private theorem sum_prodRem_lt_of_single {G : D4Geom}
    {ps ps' : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk}
    (hlt : prodRem (ps' r₀ ch₀ p₀) < prodRem (ps r₀ ch₀ p₀))
    (hoth : ∀ r ch p, ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) → ps' r ch p = ps r ch p) :
    (∑ r, ∑ ch, ∑ p, prodRem (ps' r ch p)) < ∑ r, ∑ ch, ∑ p, prodRem (ps r ch p) := by
  refine Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun ch _ => Finset.sum_le_sum fun p _ => ?_)
    ⟨r₀, Finset.mem_univ _, Finset.sum_lt_sum (fun ch _ => Finset.sum_le_sum fun p _ => ?_)
      ⟨ch₀, Finset.mem_univ _, Finset.sum_lt_sum (fun p _ => ?_) ⟨p₀, Finset.mem_univ _, hlt⟩⟩⟩
  · by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
    · obtain ⟨rfl, rfl, rfl⟩ := h; exact Nat.le_of_lt hlt
    · rw [hoth r ch p h]
  · by_cases h : ch = ch₀ ∧ p = p₀
    · obtain ⟨rfl, rfl⟩ := h; exact Nat.le_of_lt hlt
    · rw [hoth r₀ ch p (fun ⟨_, h1, h2⟩ => h ⟨h1, h2⟩)]
  · by_cases h : p = p₀
    · subst h; exact Nat.le_of_lt hlt
    · rw [hoth r₀ ch₀ p (fun ⟨_, _, h1⟩ => h h1)]

private theorem sum_ringRem_lt_of_single {G : D4Geom}
    {rs rs' : Fin G.numRanks → Fin G.numRingCtas → Nat}
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numRingCtas}
    (hlt : G.nChunks * chunkStride G + 1 - rs' r₀ pid₀ < G.nChunks * chunkStride G + 1 - rs r₀ pid₀)
    (hoth : ∀ r pid, ¬ (r = r₀ ∧ pid = pid₀) → rs' r pid = rs r pid) :
    (∑ r, ∑ pid, (G.nChunks * chunkStride G + 1 - rs' r pid)) <
      ∑ r, ∑ pid, (G.nChunks * chunkStride G + 1 - rs r pid) := by
  refine Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun pid _ => ?_)
    ⟨r₀, Finset.mem_univ _, Finset.sum_lt_sum (fun pid _ => ?_) ⟨pid₀, Finset.mem_univ _, hlt⟩⟩
  · by_cases h : r = r₀ ∧ pid = pid₀
    · obtain ⟨rfl, rfl⟩ := h; exact Nat.le_of_lt hlt
    · rw [hoth r pid h]
  · by_cases h : pid = pid₀
    · subst h; exact Nat.le_of_lt hlt
    · rw [hoth r₀ pid (fun ⟨_, h1⟩ => h h1)]

private theorem ringCursorAt_inj {G : D4Geom} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    {k1 k2 : Nat}
    (hbd1 : k1 ≤ G.nChunks * chunkStride G + 1) (hbd2 : k2 ≤ G.nChunks * chunkStride G + 1)
    (hnw1 : ∀ ch : Fin G.nChunks, k1 ≠ ch.val * chunkStride G + 2 ∧ k1 ≠ ch.val * chunkStride G + 3)
    (hnw2 : ∀ ch : Fin G.nChunks, k2 ≠ ch.val * chunkStride G + 2 ∧ k2 ≠ ch.val * chunkStride G + 3)
    (hcur : ringCursorAt G r pid k1 = ringCursorAt G r pid k2) : k1 = k2 := by
  have hlt_some : ∀ k, k < G.nChunks * chunkStride G → ringCursorAt G r pid k ≠ none := fun k hlt h => by
    unfold ringCursorAt at h; simp only [hlt, ↓reduceDIte] at h
    split at h
    · cases h
    · split at h
      · cases h
      · split at h
        · have hsub_lt : (k % chunkStride G - 2) % 8 < 8 := Nat.mod_lt _ (by omega)
          rcases hsub : (k % chunkStride G - 2) % 8 with _ | _ | _ | _ | _ | _ | _ | _ <;> simp [hsub] at h
        · rename_i hneg
          have hrem_lt : k % chunkStride G < 2 + 8 * G.numRanks := by
            have := Nat.mod_lt k (chunkStride_pos G); unfold chunkStride at this; exact this
          exact hneg (Nat.div_lt_of_lt_mul (by omega))
  cases hc : ringCursorAt G r pid k2 with
  | none =>
    rw [hc] at hcur
    have h1e : k1 = G.nChunks * chunkStride G + 1 := by
      by_contra hne
      by_cases he : k1 = G.nChunks * chunkStride G
      · rw [he, ringCursorAt_done] at hcur; cases hcur
      · exact hlt_some k1 (by omega) hcur
    have h2e : k2 = G.nChunks * chunkStride G + 1 := by
      by_contra hne
      by_cases he : k2 = G.nChunks * chunkStride G
      · rw [he, ringCursorAt_done] at hc; cases hc
      · exact hlt_some k2 (by omega) hc
    omega
  | some cur =>
    cases cur with
    | ready pc =>
      rw [hc] at hcur
      rcases ringCursorAt_ready_cases hbd1 hnw1 hcur with
        ⟨ch1, e1, hpc1⟩ | ⟨ch1, rid1, ⟨_, e1, hpc1⟩ | ⟨e1, hpc1⟩ | ⟨e1, hpc1⟩ | ⟨e1, hpc1⟩⟩ | ⟨e1, hpc1⟩ <;>
      rcases ringCursorAt_ready_cases hbd2 hnw2 hc with
        ⟨ch2, e2, hpc2⟩ | ⟨ch2, rid2, ⟨_, e2, hpc2⟩ | ⟨e2, hpc2⟩ | ⟨e2, hpc2⟩ | ⟨e2, hpc2⟩⟩ | ⟨e2, hpc2⟩ <;>
      (rw [hpc1] at hpc2; cases hpc2; try omega)
    | waiting e es cont =>
      rw [hc] at hcur
      rcases ringCursorAt_waiting_cases hbd1 hnw1 hcur with
        ⟨ch1, e1, he1, _, hc1⟩ | ⟨ch1, rid1, ⟨_, e1, he1, _, hc1⟩ | ⟨e1, he1, _, hc1⟩ | ⟨e1, he1, _, hc1⟩ | ⟨e1, he1, _, hc1⟩⟩ <;>
      rcases ringCursorAt_waiting_cases hbd2 hnw2 hc with
        ⟨ch2, e2, he2, _, hc2⟩ | ⟨ch2, rid2, ⟨_, e2, he2, _, hc2⟩ | ⟨e2, he2, _, hc2⟩ | ⟨e2, he2, _, hc2⟩ | ⟨e2, he2, _, hc2⟩⟩
      all_goals
        try (have heq := he1.symm.trans he2; simp [waitFlagEm, waitSigEm, rsCntRmwEm, fenceEm, sigSetEm] at heq)
      · have hev := congrArg Emission.event (he1.symm.trans he2)
        simp only [waitFlagEm, Event.wait.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl⟩ := G.flagAddr_inj hev.1; omega
      · have hev := congrArg Emission.event (he1.symm.trans he2)
        simp only [waitSigEm, Event.wait.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.symmSigAddr_inj hev.1
        have := G.ringSegment_inj_right hseg; subst this; omega
      · have hev := congrArg Emission.event (he1.symm.trans he2)
        simp only [rsCntRmwEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.rsCntAddr_inj hev.1
        have := G.ringSegment_inj_right hseg; subst this; omega
      · have := congrFun (hc1.symm.trans hc2) []
        cases this; omega
      · have hev := congrArg Emission.event (he1.symm.trans he2)
        simp only [sigSetEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
        obtain ⟨_, rfl, hseg⟩ := G.symmSigAddr_inj hev.1
        have := G.ringSegment_inj_right hseg; subst this; omega

/-- Every step by a producer strictly decreases `prodRem` of that producer while leaving all
other producers' `ps` and all ring CTAs' `rs` unchanged (modulo any valid `RingInvAt`). -/
private theorem prod_step_measure_lt {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c c' ps rs} (inv : RingInvAt G persist vals s₀ c ps rs)
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk}
    (hlt6 : ps r₀ ch₀ p₀ < 6)
    (stp : step (ringLaunch G persist reach w vals) c (.agent (prodAgent G r₀ ch₀ p₀)) c') :
    ∃ ps' rs', RingInvAt G persist vals s₀ c' ps' rs' ∧ ringMeasure G ps' rs' < ringMeasure G ps rs := by
  obtain ⟨ps', rs', inv'⟩ := ringInv_step ⟨ps, rs, inv⟩ stp
  have hpc_eq : ∀ a, a ≠ prodAgent G r₀ ch₀ p₀ → c'.pc a = c.pc a := fun a hne => by
    cases stp <;> simp [Function.update_of_ne hne]
  -- All ring CTAs keep the same pc, hence the same rs!
  have hrs_eq : ∀ r pid, rs' r pid = rs r pid := by
    intro r pid
    have h1 := inv'.ringPC r pid
    have h2 := inv.ringPC r pid
    rw [hpc_eq _ (prodAgent_ne_ringAgent r₀ ch₀ p₀ r pid).symm] at h1
    have hcur : ringCursorAt G r pid (rs' r pid) = ringCursorAt G r pid (rs r pid) := h1.symm.trans h2
    exact ringCursorAt_inj r pid (inv'.rsBound r pid) (inv.rsBound r pid) (inv'.ringNoWait0 r pid) (inv.ringNoWait0 r pid) hcur
  -- All OTHER producers keep the same `prodRem`
  have hps_oth : ∀ r ch p, ¬ (r = r₀ ∧ ch = ch₀ ∧ p = p₀) → prodRem (ps' r ch p) = prodRem (ps r ch p) := by
    intro r ch p hne
    have hag : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
      obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact hne ⟨rfl, rfl, rfl⟩
    have h1 := inv'.prodPC r ch p; have h2 := inv.prodPC r ch p
    rw [hpc_eq _ hag] at h1
    have hcur : prodCursorAt G persist r ch p (ps' r ch p) = prodCursorAt G persist r ch p (ps r ch p) := h1.symm.trans h2
    rcases hv1 : ps' r ch p with _ | _ | _ | _ | _ | _ | _ <;>
    rcases hv2 : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;>
    (try rw [hv1] at hcur; try rw [hv2] at hcur; simp [prodCursorAt, prodRem, cntRmwEm, flagSetEm] at hcur ⊢)
  -- The active producer `(r₀, ch₀, p₀)` strictly decreases `prodRem`
  have hps_dec : prodRem (ps' r₀ ch₀ p₀) < prodRem (ps r₀ ch₀ p₀) := by
    have h1 := inv'.prodPC r₀ ch₀ p₀; have h2 := inv.prodPC r₀ ch₀ p₀
    cases stp with
    | @segment a pc seg mem' atPC _ _ _ _ =>
      rw [atPC] at h2
      simp only [Function.update_self, ringLaunch_prog_prod] at h1
      rcases hv2 : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _
      · rw [hv2] at h2; simp [prodCursorAt] at h2; subst h2; simp [prodProg, Next.cursor] at h1
        rcases hv1 : ps' r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
          (rw [hv1] at h1; simp [prodCursorAt, prodRem] at h1 ⊢; try simp [cntRmwEm, flagSetEm] at h1)
      · rw [hv2] at h2; simp [prodCursorAt] at h2
      · rw [hv2] at h2; simp [prodCursorAt] at h2; subst h2; simp [prodProg, Next.cursor] at h1
        rcases hv1 : ps' r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
          (rw [hv1] at h1; simp [prodCursorAt, prodRem] at h1 ⊢; try simp [cntRmwEm, flagSetEm] at h1)
      · rw [hv2] at h2; simp [prodCursorAt] at h2
      · rw [hv2] at h2; simp [prodCursorAt] at h2; subst h2; simp [prodProg, Next.cursor] at h1
        rcases hv1 : ps' r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
          (rw [hv1] at h1; simp [prodCursorAt, prodRem] at h1 ⊢)
      · rw [hv2] at h2; simp [prodCursorAt] at h2; subst h2; simp [prodProg, Next.cursor] at h1
        rcases hv1 : ps' r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
          (rw [hv1] at h1; simp [prodCursorAt, prodRem] at h1 ⊢)
      · omega
    | @fire a e es cont final vals' atPC _ events =>
      rw [atPC] at h2
      simp only [Function.update_self] at h1
      have hcnt_cases : prodCntCont G vals' = .prodSetFlag ∨ prodCntCont G vals' = .prodDone := by
        cases vals' with
        | nil => exact Or.inr rfl
        | cons v vs =>
          cases v with
          | none => exact Or.inr rfl
          | some mc =>
            cases vs with
            | nil =>
              cases mc with
              | mk dt val =>
                cases dt <;> simp [prodCntCont]
                dsimp only [TileCarrier] at val
                by_cases hl : val + 1 = G.numProdPerChunk <;> simp [hl]
            | cons _ _ => cases mc with | mk dt _ => cases dt <;> exact Or.inr rfl
      rcases hv2 : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _
      · rw [hv2] at h2; simp [prodCursorAt] at h2
      · rw [hv2] at h2; simp [prodCursorAt] at h2; obtain ⟨rfl, rfl, rfl⟩ := h2
        rcases hcnt_cases with hcf | hcd
        · rw [hcf] at h1
          rcases hv1 : ps' r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
            (rw [hv1] at h1; simp [prodCursorAt, prodRem] at h1 ⊢)
        · rw [hcd] at h1
          rcases hv1 : ps' r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
            (rw [hv1] at h1; simp [prodCursorAt, prodRem] at h1 ⊢)
      · rw [hv2] at h2; simp [prodCursorAt] at h2
      · rw [hv2] at h2; simp [prodCursorAt] at h2; obtain ⟨rfl, rfl, rfl⟩ := h2
        rcases hv1 : ps' r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
          (rw [hv1] at h1; simp [prodCursorAt, prodRem] at h1 ⊢)
      · rw [hv2] at h2; simp [prodCursorAt] at h2
      · rw [hv2] at h2; simp [prodCursorAt] at h2
      · omega
  refine ⟨ps', rs', inv', ?_⟩
  unfold ringMeasure
  have hsum_r : (∑ r, ∑ pid, (G.nChunks * chunkStride G + 1 - rs' r pid)) =
      ∑ r, ∑ pid, (G.nChunks * chunkStride G + 1 - rs r pid) :=
    Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun pid _ => by rw [hrs_eq r pid]
  rw [hsum_r]
  refine Nat.add_lt_add_right ?_ _
  refine Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun ch _ => Finset.sum_le_sum fun p _ => ?_)
    ⟨r₀, Finset.mem_univ _, Finset.sum_lt_sum (fun ch _ => Finset.sum_le_sum fun p _ => ?_)
      ⟨ch₀, Finset.mem_univ _, Finset.sum_lt_sum (fun p _ => ?_) ⟨p₀, Finset.mem_univ _, hps_dec⟩⟩⟩
  · by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
    · obtain ⟨rfl, rfl, rfl⟩ := h; exact Nat.le_of_lt hps_dec
    · rw [hps_oth r ch p h]
  · by_cases h : ch = ch₀ ∧ p = p₀
    · obtain ⟨rfl, rfl⟩ := h; exact Nat.le_of_lt hps_dec
    · rw [hps_oth r₀ ch p (fun ⟨_, h1, h2⟩ => h ⟨h1, h2⟩)]
  · by_cases h : p = p₀
    · subst h; exact Nat.le_of_lt hps_dec
    · rw [hps_oth r₀ ch₀ p (fun ⟨_, _, h1⟩ => h h1)]

/-- Every step by a ring CTA strictly increases its `rs` stage while leaving all other
agents' stages unchanged (when all producers have already finished). -/
private theorem ring_step_measure_lt {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c c' ps rs} (inv : RingInvAt G persist vals s₀ c ps rs)
    (hprod_done : ∀ r ch p, 6 ≤ ps r ch p)
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numRingCtas}
    (hlt_end : rs r₀ pid₀ < G.nChunks * chunkStride G + 1)
    (stp : step (ringLaunch G persist reach w vals) c (.agent (ringAgent G r₀ pid₀)) c') :
    ∃ ps' rs', RingInvAt G persist vals s₀ c' ps' rs' ∧ ringMeasure G ps' rs' < ringMeasure G ps rs := by
  obtain ⟨ps', rs', inv'⟩ := ringInv_step ⟨ps, rs, inv⟩ stp
  have hpc_eq : ∀ a, a ≠ ringAgent G r₀ pid₀ → c'.pc a = c.pc a := fun a hne => by
    cases stp <;> simp [Function.update_of_ne hne]
  have hps_zero : ∀ r ch p, prodRem (ps' r ch p) = 0 := fun r ch p => by
    have h1 := inv'.prodPC r ch p; have h2 := inv.prodPC r ch p
    rw [hpc_eq _ (prodAgent_ne_ringAgent r ch p r₀ pid₀)] at h1
    have hnone : prodCursorAt G persist r ch p (ps r ch p) = none := by
      have := hprod_done r ch p
      rcases hv : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt] at * <;> omega
    rw [hnone] at h2
    have hnone' := h1.symm.trans h2
    rcases hv : ps' r ch p with _ | _ | _ | _ | _ | _ | _ <;> (rw [hv] at hnone'; simp [prodCursorAt, prodRem] at hnone' ⊢)
  have hps_zero0 : ∀ r ch p, prodRem (ps r ch p) = 0 := fun r ch p => prodRem_zero_iff.mpr (hprod_done r ch p)
  let ring_cur_inj := fun r pid k1 k2 h1 h2 h3 h4 hc => @ringCursorAt_inj G r pid k1 k2 h1 h2 h3 h4 hc
  have hrs_oth : ∀ r pid, ¬ (r = r₀ ∧ pid = pid₀) → rs' r pid = rs r pid := fun r pid hne => by
    have hag : ringAgent G r pid ≠ ringAgent G r₀ pid₀ := fun h => by
      obtain ⟨rfl, rfl⟩ := ringAgent_inj h; exact hne ⟨rfl, rfl⟩
    have h1 := inv'.ringPC r pid; have h2 := inv.ringPC r pid
    rw [hpc_eq _ hag] at h1
    exact ring_cur_inj r pid _ _ (inv'.rsBound r pid) (inv.rsBound r pid)
      (inv'.ringNoWait0 r pid) (inv.ringNoWait0 r pid) (h1.symm.trans h2)
  -- Active ring CTA strictly advances `rs r₀ pid₀ < rs' r₀ pid₀`
  have hrs_inc : rs r₀ pid₀ < rs' r₀ pid₀ := by
    have h1 := inv'.ringPC r₀ pid₀; have h2 := inv.ringPC r₀ pid₀
    have hbd1 := inv'.rsBound r₀ pid₀; have hnw1 := inv'.ringNoWait0 r₀ pid₀
    cases stp with
    | @segment a pc seg mem' atPC _ _ _ _ =>
      rw [atPC] at h2
      simp only [Function.update_self, ringLaunch_prog_ring] at h1
      rcases ringCursorAt_ready_cases (inv.rsBound r₀ pid₀) (inv.ringNoWait0 r₀ pid₀) h2.symm with
        ⟨ch, hrs, rfl⟩ | ⟨ch, rid, ⟨hpos, hrs, rfl⟩ | ⟨hrs, rfl⟩ | ⟨hrs, rfl⟩ | ⟨hrs, rfl⟩⟩ | ⟨hrs, rfl⟩
      · simp only [ringProg, Next.cursor] at h1
        have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 1) := by
          exact h1.symm.trans (ringCursorAt_waitFlagW G r₀ pid₀ ch).symm
        have hle_b : ch.val * chunkStride G + 1 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle
          have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 1 ≠ ch'.val * chunkStride G + 2 ∧
            ch.val * chunkStride G + 1 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          constructor <;> intro heq <;>
            (have := congrArg (· % chunkStride G) heq; simp only at this
             rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega),
                 Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
      · simp only [ringProg, Next.cursor] at h1
        have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 2 + rid.val * 8 + 1) := by
          exact h1.symm.trans (ringCursorAt_round G r₀ pid₀ ch rid 1 (by omega)).symm
        have hrem : 2 + rid.val * 8 + 1 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
        have hle_b : ch.val * chunkStride G + 2 + rid.val * 8 + 1 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 2 + rid.val * 8 + 1 ≠ ch'.val * chunkStride G + 2 ∧
            ch.val * chunkStride G + 2 + rid.val * 8 + 1 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          constructor <;> intro heq <;>
            (have := congrArg (· % chunkStride G) heq; simp only at this
             rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 1 = chunkStride G * ch.val + (2 + rid.val * 8 + 1) by rw [Nat.mul_comm]; omega,
                 Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                 Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
      · simp only [ringProg, Next.cursor] at h1
        have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 2 + rid.val * 8 + 3) := by
          exact h1.symm.trans (ringCursorAt_round G r₀ pid₀ ch rid 3 (by omega)).symm
        have hrem : 2 + rid.val * 8 + 3 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
        have hle_b : ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≠ ch'.val * chunkStride G + 2 ∧
            ch.val * chunkStride G + 2 + rid.val * 8 + 3 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          constructor <;> intro heq <;>
            (have := congrArg (· % chunkStride G) heq; simp only at this
             rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 3 = chunkStride G * ch.val + (2 + rid.val * 8 + 3) by rw [Nat.mul_comm]; omega,
                 Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                 Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
      · simp only [ringProg, Next.cursor] at h1
        have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 2 + rid.val * 8 + 5) := by
          exact h1.symm.trans (ringCursorAt_round G r₀ pid₀ ch rid 5 (by omega)).symm
        have hrem : 2 + rid.val * 8 + 5 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
        have hle_b : ch.val * chunkStride G + 2 + rid.val * 8 + 5 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 2 + rid.val * 8 + 5 ≠ ch'.val * chunkStride G + 2 ∧
            ch.val * chunkStride G + 2 + rid.val * 8 + 5 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          constructor <;> intro heq <;>
            (have := congrArg (· % chunkStride G) heq; simp only at this
             rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 5 = chunkStride G * ch.val + (2 + rid.val * 8 + 5) by rw [Nat.mul_comm]; omega,
                 Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                 Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
      · simp only [ringProg, Next.cursor] at h1
        have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 2 + rid.val * 8 + 7) := by
          exact h1.symm.trans (ringCursorAt_round G r₀ pid₀ ch rid 7 (by omega)).symm
        have hrem : 2 + rid.val * 8 + 7 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
        have hle_b : ch.val * chunkStride G + 2 + rid.val * 8 + 7 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 2 + rid.val * 8 + 7 ≠ ch'.val * chunkStride G + 2 ∧
            ch.val * chunkStride G + 2 + rid.val * 8 + 7 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          constructor <;> intro heq <;>
            (have := congrArg (· % chunkStride G) heq; simp only at this
             rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 7 = chunkStride G * ch.val + (2 + rid.val * 8 + 7) by rw [Nat.mul_comm]; omega,
                 Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                 Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
      · simp only [ringProg, Next.cursor] at h1
        have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (G.nChunks * chunkStride G + 1) := by
          exact h1.symm.trans (ringCursorAt_none G r₀ pid₀).symm
        have hnw_b : ∀ ch' : Fin G.nChunks, G.nChunks * chunkStride G + 1 ≠ ch'.val * chunkStride G + 2 ∧
            G.nChunks * chunkStride G + 1 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hle : (ch'.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch'.isLt; rw [Nat.add_mul, Nat.one_mul] at hle
          have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          omega
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 (le_refl _) hnw1 hnw_b hcur; omega
    | @fire a e es cont final vals' atPC _ events =>
      rw [atPC] at h2
      simp only [Function.update_self] at h1
      rcases ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀) (inv.ringNoWait0 r₀ pid₀) h2.symm with
        ⟨ch, hrs, rfl, rfl, rfl⟩ | ⟨ch, rid, ⟨hpos, hrs, rfl, rfl, rfl⟩ |
        ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩⟩
      · have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 4) := by
          have h4 : ch.val * chunkStride G + 4 = ch.val * chunkStride G + 2 + 0 * 8 + 2 := by omega
          rw [h4]; exact h1.symm.trans (ringCursorAt_round G r₀ pid₀ ch ⟨0, G.numRanks_pos⟩ 2 (by omega)).symm
        have h4lt : 4 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
        have hle_b : ch.val * chunkStride G + 4 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 4 ≠ ch'.val * chunkStride G + 2 ∧
            ch.val * chunkStride G + 4 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; constructor <;> intro heq <;>
            (have := congrArg (· % chunkStride G) heq; simp only at this
             rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h4lt,
                 Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
      · have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 2 + rid.val * 8 + 2) := by
          exact h1.symm.trans (ringCursorAt_round G r₀ pid₀ ch rid 2 (by omega)).symm
        have hrem : 2 + rid.val * 8 + 2 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
        have hle_b : ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≠ ch'.val * chunkStride G + 2 ∧
            ch.val * chunkStride G + 2 + rid.val * 8 + 2 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          constructor <;> intro heq <;>
            (have := congrArg (· % chunkStride G) heq; simp only at this
             rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 2 = chunkStride G * ch.val + (2 + rid.val * 8 + 2) by rw [Nat.mul_comm]; omega,
                 Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                 Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
      · -- rsCntRmwEm: cont returns either ringFence ch rid (rs' = th) or ringNextPC ch rid (rs' = th + 4)
        have hcont : rsCntCont G ch rid vals' = .ringFence ch rid ∨ rsCntCont G ch rid vals' = ringNextPC G ch rid := by
          cases vals' with
          | nil => exact Or.inr rfl
          | cons v vs =>
            cases v with
            | none => exact Or.inr rfl
            | some mc =>
              cases vs with
              | nil =>
                cases mc with
                | mk dt val =>
                  cases dt <;> simp [rsCntCont]
                  dsimp only [TileCarrier] at val
                  by_cases hl : val + 1 = G.numRingCtas <;> simp [hl]
              | cons _ _ => cases mc with | mk dt _ => cases dt <;> exact Or.inr rfl
        rcases hcont with hfc | hnx
        · rw [hfc] at h1
          have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 2 + rid.val * 8 + 4) := by
            exact h1.symm.trans (ringCursorAt_round G r₀ pid₀ ch rid 4 (by omega)).symm
          have hrem : 2 + rid.val * 8 + 4 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
          have hle_b : ch.val * chunkStride G + 2 + rid.val * 8 + 4 ≤ G.nChunks * chunkStride G + 1 := by
            have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; omega
          have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 2 + rid.val * 8 + 4 ≠ ch'.val * chunkStride G + 2 ∧
              ch.val * chunkStride G + 2 + rid.val * 8 + 4 ≠ ch'.val * chunkStride G + 3 := by
            intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
            constructor <;> intro heq <;>
              (have := congrArg (· % chunkStride G) heq; simp only at this
               rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 4 = chunkStride G * ch.val + (2 + rid.val * 8 + 4) by rw [Nat.mul_comm]; omega,
                   Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                   Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
          have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
        · rw [hnx] at h1
          have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ringRmwThresh G ch rid + 4) := by
            exact h1.symm.trans (ringCursorAt_next G r₀ pid₀ ch rid).symm
          have hle_b : ringRmwThresh G ch rid + 4 ≤ G.nChunks * chunkStride G + 1 := by
            have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle
            unfold ringRmwThresh; unfold chunkStride at hle ⊢; have := rid.isLt; omega
          have hnw_b : ∀ ch' : Fin G.nChunks, ringRmwThresh G ch rid + 4 ≠ ch'.val * chunkStride G + 2 ∧
              ringRmwThresh G ch rid + 4 ≠ ch'.val * chunkStride G + 3 := by
            intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
            by_cases hlast : rid.val + 1 = G.numRanks
            · have h1e : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
                unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
              rw [h1e]; constructor <;> intro heq <;>
                (have := congrArg (· % chunkStride G) heq; simp only at this
                 rw [Nat.mul_mod_left, Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
            · have hrem : 2 + (rid.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
              constructor <;> intro heq <;>
                (have := congrArg (· % chunkStride G) heq; simp only at this
                 unfold ringRmwThresh at this
                 rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = chunkStride G * ch.val + (2 + (rid.val + 1) * 8) by rw [Nat.mul_comm]; omega,
                     Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                     Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
          have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; unfold ringRmwThresh at this; omega
      · have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ch.val * chunkStride G + 2 + rid.val * 8 + 6) := by
          exact h1.symm.trans (ringCursorAt_round G r₀ pid₀ ch rid 6 (by omega)).symm
        have hrem : 2 + rid.val * 8 + 6 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
        have hle_b : ch.val * chunkStride G + 2 + rid.val * 8 + 6 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle; omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ch.val * chunkStride G + 2 + rid.val * 8 + 6 ≠ ch'.val * chunkStride G + 2 ∧
            ch.val * chunkStride G + 2 + rid.val * 8 + 6 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          constructor <;> intro heq <;>
            (have := congrArg (· % chunkStride G) heq; simp only at this
             rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 6 = chunkStride G * ch.val + (2 + rid.val * 8 + 6) by rw [Nat.mul_comm]; omega,
                 Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                 Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; omega
      · have hcur : ringCursorAt G r₀ pid₀ (rs' r₀ pid₀) = ringCursorAt G r₀ pid₀ (ringRmwThresh G ch rid + 4) := by
          exact h1.symm.trans (ringCursorAt_next G r₀ pid₀ ch rid).symm
        have hle_b : ringRmwThresh G ch rid + 4 ≤ G.nChunks * chunkStride G + 1 := by
          have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle
          unfold ringRmwThresh; unfold chunkStride at hle ⊢; have := rid.isLt; omega
        have hnw_b : ∀ ch' : Fin G.nChunks, ringRmwThresh G ch rid + 4 ≠ ch'.val * chunkStride G + 2 ∧
            ringRmwThresh G ch rid + 4 ≠ ch'.val * chunkStride G + 3 := by
          intro ch'; have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
          by_cases hlast : rid.val + 1 = G.numRanks
          · have h1e : ringRmwThresh G ch rid + 4 = (ch.val + 1) * chunkStride G := by
              unfold ringRmwThresh chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
            rw [h1e]; constructor <;> intro heq <;>
              (have := congrArg (· % chunkStride G) heq; simp only at this
               rw [Nat.mul_mod_left, Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
          · have hrem : 2 + (rid.val + 1) * 8 < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
            constructor <;> intro heq <;>
              (have := congrArg (· % chunkStride G) heq; simp only at this
               unfold ringRmwThresh at this
               rw [show ch.val * chunkStride G + 2 + rid.val * 8 + 4 + 4 = chunkStride G * ch.val + (2 + (rid.val + 1) * 8) by rw [Nat.mul_comm]; omega,
                   Nat.mul_add_mod, Nat.mod_eq_of_lt hrem,
                   Nat.mul_comm ch'.val, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)] at this; omega)
        have := ring_cur_inj r₀ pid₀ _ _ hbd1 hle_b hnw1 hnw_b hcur; unfold ringRmwThresh at this; omega
  refine ⟨ps', rs', inv', ?_⟩
  unfold ringMeasure
  have h01 : (∑ r, ∑ ch, ∑ p, prodRem (ps' r ch p)) = 0 := by simp [hps_zero]
  have h02 : (∑ r, ∑ ch, ∑ p, prodRem (ps r ch p)) = 0 := by simp [hps_zero0]
  rw [h01, h02, Nat.zero_add, Nat.zero_add]
  exact sum_ringRem_lt_of_single (r₀ := r₀) (pid₀ := pid₀) (by omega) hrs_oth

/-- Any configuration satisfying `RingInv` can be driven to `Complete` in finitely many steps
(strong induction on `ringMeasure`, minimum-`rs` ring progress). -/
private theorem ringInv_can_complete_aux {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀} :
    ∀ n (c : Config (RingPC G)) ps rs,
      RingInvAt G persist vals s₀ c ps rs → ringMeasure G ps rs ≤ n →
      ∃ rest g, Run (ringLaunch G persist reach w vals) c rest g ∧ Complete g := by
  intro n
  induction n with
  | zero =>
    intro c ps rs inv hm
    have hps0 : ∀ r ch p, 6 ≤ ps r ch p := fun r ch p => by
      have hsum0 : (∑ r, ∑ ch, ∑ p, prodRem (ps r ch p)) = 0 := by unfold ringMeasure at hm; omega
      have := Finset.sum_eq_zero_iff.mp hsum0 r (Finset.mem_univ _)
      have := Finset.sum_eq_zero_iff.mp this ch (Finset.mem_univ _)
      exact prodRem_zero_iff.mp (Finset.sum_eq_zero_iff.mp this p (Finset.mem_univ _))
    have hrs0 : ∀ r pid, rs r pid = G.nChunks * chunkStride G + 1 := fun r pid => by
      have hsum0 : (∑ r, ∑ pid, (G.nChunks * chunkStride G + 1 - rs r pid)) = 0 := by unfold ringMeasure at hm; omega
      have := Finset.sum_eq_zero_iff.mp hsum0 r (Finset.mem_univ _)
      have hsub := Finset.sum_eq_zero_iff.mp this pid (Finset.mem_univ _)
      have hbd := inv.rsBound r pid; omega
    refine ⟨[], c, Run.nil _, fun a => ?_, fun o ho => by rw [inv.noPending] at ho; cases ho⟩
    cases hw : ringWho? G a with
    | none => exact inv.otherNone a hw
    | some who =>
      have ha := eq_of_ringWho? hw; subst ha
      cases who with
      | prod r ch p =>
        dsimp only [RingWho.agent]; rw [inv.prodPC r ch p]
        have := hps0 r ch p
        rcases hv : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt] at * <;> omega
      | ring r pid =>
        dsimp only [RingWho.agent]; rw [inv.ringPC r pid, hrs0 r pid, ringCursorAt_none]
  | succ n ih =>
    intro c ps rs inv hm
    by_cases hprod : ∃ r ch p, ps r ch p < 6
    · obtain ⟨r₀, ch₀, p₀, hlt6⟩ := hprod
      have hsome : ∃ cur, c.pc (prodAgent G r₀ ch₀ p₀) = some cur := by
        rw [inv.prodPC r₀ ch₀ p₀]
        rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;> (simp [prodCursorAt] at *; try omega)
      obtain ⟨cur, hcur⟩ := hsome
      obtain ⟨c', stp⟩ := prod_step_exists inv r₀ ch₀ p₀ hcur
      obtain ⟨ps', rs', inv', hmlt⟩ := prod_step_measure_lt inv hlt6 stp
      obtain ⟨rest, g, hrun, hcomp⟩ := ih c' ps' rs' inv' (by omega)
      exact ⟨_ :: rest, g, Run.cons stp hrun, hcomp⟩
    · have hprod_done : ∀ r ch p, 6 ≤ ps r ch p := fun r ch p => by
        by_contra hlt; exact hprod ⟨r, ch, p, by omega⟩
      by_cases hring : ∃ r pid, rs r pid < G.nChunks * chunkStride G + 1
      · -- Pick `(r₀, pid₀)` minimizing `rs` across all `(r, pid)`!
        have hne_univ : (Finset.univ : Finset (Fin G.numRanks × Fin G.numRingCtas)).Nonempty :=
          ⟨(⟨0, G.numRanks_pos⟩, ⟨0, G.hRingCtas⟩), Finset.mem_univ _⟩
        obtain ⟨⟨r₀, pid₀⟩, _, hmin⟩ := Finset.exists_min_image Finset.univ (fun u : Fin G.numRanks × Fin G.numRingCtas => rs u.1 u.2) hne_univ
        obtain ⟨rx, pidx, hrlt⟩ := hring
        have hlt_end : rs r₀ pid₀ < G.nChunks * chunkStride G + 1 :=
          Nat.lt_of_le_of_lt (hmin (rx, pidx) (Finset.mem_univ _)) hrlt
        have hsome : ∃ cur, c.pc (ringAgent G r₀ pid₀) = some cur := by
          rw [inv.ringPC r₀ pid₀]
          cases hc : ringCursorAt G r₀ pid₀ (rs r₀ pid₀) with
          | some cur => exact ⟨cur, rfl⟩
          | none =>
            have h1e : rs r₀ pid₀ = G.nChunks * chunkStride G + 1 :=
              ringCursorAt_inj r₀ pid₀ (inv.rsBound r₀ pid₀) (le_refl _) (inv.ringNoWait0 r₀ pid₀)
                (fun ch => by
                  have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle
                  have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
                  omega)
                (hc.trans (ringCursorAt_none G r₀ pid₀).symm)
            omega
        obtain ⟨cur, hcur⟩ := hsome
        have hstep : ∃ c', step (ringLaunch G persist reach w vals) c (.agent (ringAgent G r₀ pid₀)) c' := by
          cases cur with
          | ready pc => exact ring_ready_step_exists inv r₀ pid₀ pc hcur
          | waiting h t cont =>
            have hnoIF := ringInv_no_inFlight inv
            have hnoPF := ringInv_no_pendingFence inv
            have hpc := inv.ringPC r₀ pid₀; rw [hcur] at hpc
            rcases ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀) (inv.ringNoWait0 r₀ pid₀) hpc.symm with
              ⟨ch, hrs, rfl, rfl, rfl⟩ | ⟨ch, rid, ⟨hpos, hrs, rfl, rfl, rfl⟩ |
              ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩⟩
            · -- waitFlagEm: all producers ≥ 6 ⇒ flagAddr = 1!
              have hfl1 : c.mem.cell (G.flagAddr r₀ ch) = .of .nat 1 := by
                rcases inv.prodState r₀ ch with ⟨hdone, _, _⟩ | ⟨_, pL, hpl, _, _, hm, _⟩
                · have hall : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch p) = Finset.univ := by
                    ext p; simp; have := hprod_done r₀ ch p; omega
                  rw [hall, Finset.card_univ, Fintype.card_fin] at hdone; omega
                · have := hprod_done r₀ ch pL
                  have h7 : ps r₀ ch pL = 7 := by rcases hpl with h | h | h | h <;> omega
                  simpa [h7] using hm
              exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, waitFlagEm, ringAgent, ringCta, Agent.rankOf, flagAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hfl1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
            · -- waitSigEm: by minimality of `rs r₀ pid₀`, every CTA on `ringPrev r₀` has `rs ≥ thPrev + 4` ⇒ symmSigAddr = 1!
              set rPrev := G.ringPrev r₀
              set ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
              have hall_prev : ∀ pid', ringRmwThresh G ch ridPrev + 4 ≤ rs rPrev pid' := fun pid' => by
                have hle := hmin (rPrev, pid') (Finset.mem_univ _)
                dsimp only at hle
                unfold ringRmwThresh; show ch.val * chunkStride G + 2 + (rid.val - 1) * 8 + 4 + 4 ≤ rs rPrev pid'
                omega
              have hsig1 : c.mem.cell (G.symmSigAddr r₀ ch (G.ringSegment r₀ rid)) = .of .nat 1 := by
                have haddr_eq : G.symmSigAddr (G.ringPeer rPrev) ch (G.ringSegment rPrev ridPrev) =
                    G.symmSigAddr r₀ ch (G.ringSegment r₀ rid) := by
                  rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r₀ rid hpos]
                rcases inv.ringState rPrev ch ridPrev with ⟨hdone, _, _, _, _⟩ | ⟨_, pidL, _, _, _, (⟨hlt4, _⟩ | ⟨_, hm, _⟩)⟩
                · have hall_th : (Finset.univ.filter fun pid' : Fin G.numRingCtas => ringRmwThresh G ch ridPrev ≤ rs rPrev pid').card = G.numRingCtas := by
                    have heq : (Finset.univ.filter fun pid' : Fin G.numRingCtas => ringRmwThresh G ch ridPrev ≤ rs rPrev pid') = Finset.univ := by
                      ext pid'; simp; have := hall_prev pid'; omega
                    rw [heq, Finset.card_univ, Fintype.card_fin]
                  omega
                · have := hall_prev pidL; omega
                · rw [haddr_eq] at hm; exact hm
              exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [waitSigEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, ringLaunch, isSymm, symmSigAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hsig1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
            · -- rsCntRmwEm: always fires!
              have hmc : ∃ old, c.count? (ringLaunch G persist reach w vals).initialCount (.word (G.rsCntAddr r₀ ch (G.ringSegment r₀ rid))) = some old := by
                rcases inv.ringState r₀ ch rid with ⟨_, _, hm, _⟩ | ⟨_, _, _, hm, _⟩ <;> exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
              obtain ⟨old, hold⟩ := hmc
              exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [rsCntRmwEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, rsCntRmwEm, ringAgent, ringCta, Agent.rankOf, rsCntAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ old (fun _ => hold)) (FireGroup.nil _))⟩
            · -- fenceEm: always fires!
              exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ _ _ hq => by simp [fenceEm, Event.accesses] at hq)
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.fence _ _) (FireGroup.nil _))⟩
            · -- sigSetEm: always fires!
              exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [sigSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, ringLaunch, isSymm, symmSigAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))⟩
        obtain ⟨c', stp⟩ := hstep
        obtain ⟨ps', rs', inv', hmlt⟩ := ring_step_measure_lt inv hprod_done hlt_end stp
        obtain ⟨rest, g, hrun, hcomp⟩ := ih c' ps' rs' inv' (by omega)
        exact ⟨_ :: rest, g, Run.cons stp hrun, hcomp⟩
      · -- Every producer ≥ 6 AND every ring CTA = N*stride + 1 → already Complete!
        have hrs_done : ∀ r pid, rs r pid = G.nChunks * chunkStride G + 1 := fun r pid => by
          have hbd := inv.rsBound r pid
          by_contra hne; exact hring ⟨r, pid, by omega⟩
        refine ⟨[], c, Run.nil _, fun a => ?_, fun o ho => by rw [inv.noPending] at ho; cases ho⟩
        cases hw : ringWho? G a with
        | none => exact inv.otherNone a hw
        | some who =>
          have ha := eq_of_ringWho? hw; subst ha
          cases who with
          | prod r ch p =>
            dsimp only [RingWho.agent]; rw [inv.prodPC r ch p]
            have := hprod_done r ch p
            rcases hv : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt] at * <;> omega
          | ring r pid =>
            dsimp only [RingWho.agent]; rw [inv.ringPC r pid, hrs_done r pid, ringCursorAt_none]

/-- Every reachable finite prefix of `ringLaunch` admits a finite continuation to `Complete`
(holds for arbitrary `G : D4Geom`, zero A21/A22 assumptions!). -/
theorem ringGeom_can_complete (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀) :
    CanCompleteFromEveryPrefix (ringLaunch G persist reach w vals) s₀ := by
  intro sched f hrun
  obtain ⟨ps, rs, inv⟩ := ringInv_run hclr hrun
  exact ringInv_can_complete_aux (ringMeasure G ps rs) f ps rs inv (le_refl _)

/-- `Completes` for `ringLaunch` at arbitrary `G : D4Geom` (cites A21, A22 via `ringGeom_drf`). -/
theorem ringGeom_completes (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Completes (ringLaunch G persist reach w vals) s₀ := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    ringGeom_can_complete G persist reach w vals s₀ hclr [] _ (Run.nil _)
  exact ⟨sched, final, hrun, hcomp,
    ringGeom_drf G persist reach w vals s₀ hclr fsrc wsrc sched final hrun⟩

/-! ## End-to-End Postcondition, `ImplementsAll`, Multi-Chunk Non-Interference & BF16 Exactness -/

/-- Direct postcondition of the parametric D4 ring kernel on `moe_out`:
1. Every `(r, t, ch, cl)` output cell equals `Reference.output` in ring reduction order
   `G.ringReduceOrder r`, with no host `torch.sum`.
2. Every producer counter `cntAddr r ch` is reset to `0`.
3. Every non-D4 cell is preserved equal to `s₀.cell p`. -/
def RingGeomPost (G : D4Geom)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (final : Config (RingPC G)) : Prop :=
  (∀ r t ch cl,
    final.mem.cell (G.outAddr r t ch cl) =
      .of .fp16 (some (Reference.output (fun r _ => G.ringReduceOrder r) (G.toRefRows vals) r (t, G.flatCol ch cl)))) ∧
  (∀ r ch, final.mem.cell (G.cntAddr r ch) = .of .nat 0) ∧
  (∀ p, ¬ G.IsD4GeomCell p → final.mem.cell p = s₀.cell p)

/-- Full `ImplementsAll` for `ringLaunch` at arbitrary `G : D4Geom` (parametric `numRanks ≥ 2`,
multi-token, `N > 1`, `N_CHUNKS > 1`, `numRingCtas ≥ 1` including 6 ring CTAs/rank). -/
theorem ringGeom_implements_all (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringLaunch G persist reach w vals) s₀ (RingGeomPost G vals s₀) := by
  refine ⟨ringGeom_safe G persist reach w vals s₀ hclr fsrc wsrc, fun sched final hrun hcomp => ?_⟩
  obtain ⟨ps, rs, inv⟩ := ringInv_run hclr hrun
  have hps6 : ∀ r ch p, 6 ≤ ps r ch p := fun r ch p => by
    have hn := hcomp.1 (prodAgent G r ch p)
    rw [inv.prodPC r ch p] at hn
    rcases hv : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;> (rw [hv] at hn; simp [prodCursorAt] at hn ⊢)
  have hrs_end : ∀ r pid, rs r pid = G.nChunks * chunkStride G + 1 := fun r pid => by
    have hn := hcomp.1 (ringAgent G r pid)
    rw [inv.ringPC r pid] at hn
    exact ringCursorAt_inj r pid (inv.rsBound r pid) (le_refl _) (inv.ringNoWait0 r pid)
      (fun ch => by
        have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle
        have hcs : 4 ≤ chunkStride G := by unfold chunkStride; have := G.hRanks; omega
        omega)
      (hn.trans (ringCursorAt_none G r pid).symm)
  refine ⟨fun r t ch cl => ?_, fun r ch => ?_, inv.frame⟩
  · set pid := G.ringOwnerCta t cl
    have hge : ch.val * chunkStride G + 2 + (G.numRanks - 1) * 8 + 3 ≤ rs r pid := by
      rw [hrs_end]
      have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt; rw [Nat.add_mul, Nat.one_mul] at hle
      have hlt : 2 + (G.numRanks - 1) * 8 + 3 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
      omega
    have hout := inv.outVal r pid ch t cl rfl hge
    rw [hout, G.ringPartialSum_eq_refOutput vals r t ch cl]
  · rcases inv.prodState r ch with ⟨hdone, _, _⟩ | ⟨_, pL, hpl, _, hm, _⟩
    · have hall : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) = Finset.univ := by
        ext p; simp; have := hps6 r ch p; omega
      rw [hall, Finset.card_univ, Fintype.card_fin] at hdone; omega
    · have := hps6 r ch pL
      have h7 : ps r ch pL = 7 := by rcases hpl with h | h | h | h <;> omega
      simpa [h7] using hm

/-- Multi-chunk output non-interference for completed ring executions: changing GEMM inputs in
chunks `ch' ≠ ch` leaves every completed output cell in chunk `ch` identical. -/
theorem ringGeom_chunk_noninterference (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals₁ vals₂ : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (ch : Fin G.nChunks)
    (hagree : ∀ r seg t slot cl, vals₁ r seg t slot ch cl = vals₂ r seg t slot ch cl)
    {s₀ : DistState} (hclr : ClearedRingFlags G s₀)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config (RingPC G)}
    (hrun₁ : Run (ringLaunch G persist reach w vals₁) ((ringLaunch G persist reach w vals₁).initial s₀) sched₁ f₁)
    (hcomp₁ : Complete f₁)
    (hrun₂ : Run (ringLaunch G persist reach w vals₂) ((ringLaunch G persist reach w vals₂).initial s₀) sched₂ f₂)
    (hcomp₂ : Complete f₂)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ∀ r t cl, f₁.mem.cell (G.outAddr r t ch cl) = f₂.mem.cell (G.outAddr r t ch cl) := by
  intro r t cl
  have h1 := (ringGeom_implements_all G persist reach w vals₁ s₀ hclr fsrc wsrc).2 sched₁ f₁ hrun₁ hcomp₁
  have h2 := (ringGeom_implements_all G persist reach w vals₂ s₀ hclr fsrc wsrc).2 sched₂ f₂ hrun₂ hcomp₂
  rw [h1.1 r t ch cl, h2.1 r t ch cl]
  exact congrArg (fun x => MemCell.of .fp16 (some x))
    (G.refOutput_chunk_noninterference (fun r _ => G.ringReduceOrder r) vals₁ vals₂ r t ch cl
      (G.ringReduceOrder_covers r) (fun q slot => hagree q r t slot cl))

/-- General multi-rank software BF16 exactness on any completed ring execution (`numRanks ≥ 2`,
`topk = 2`) when every rank's two top-k contributions are representable BF16 words whose prefix
sums remain exact. -/
theorem ringGeom_bf16_exact_coordinate (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (htopk : G.topk = 2)
    (values : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin 2 → Fin G.nChunks → Fin G.nPerChunk → Rat)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (hvals : ∀ q dst t (k : Fin 2) ch cl,
      vals q dst t ⟨k.val, by omega⟩ ch cl = (values q dst t k ch cl : ℝ))
    {s₀ : DistState} (hclr : ClearedRingFlags G s₀)
    {sched : Schedule} {final : Config (RingPC G)}
    (hrun : Run (ringLaunch G persist reach w vals) ((ringLaunch G persist reach w vals).initial s₀) sched final)
    (hcomp : Complete final)
    (dst : Fin G.numRanks) (t : Fin G.tokensPerRank) (ch : Fin G.nChunks) (cl : Fin G.nPerChunk)
    (rankList : List (Fin G.numRanks))
    (hnd : rankList.Nodup)
    (hfull : ∀ q : Fin G.numRanks, q ∈ rankList)
    (words : Fin G.numRanks → Fin 2 → T05.BF16.Word)
    (hfin : ∀ q j, (words q j).toRat? = some (values q dst t j ch cl))
    (hlocal : ∀ q, T05.BF16.Representable (values q dst t 0 ch cl + values q dst t 1 ch cl))
    (horder : T05.BF16.ExactOrder (rankList.map fun q =>
      values q dst t 0 ch cl + values q dst t 1 ch cl))
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    let subtotalWord := fun q => FP.add .ieeeValue (words q 0) (words q 1)
    ∃ z : Rat,
      (T05.BF16.addWords (rankList.map subtotalWord)).toRat? = some z ∧
      final.mem.cell (G.outAddr dst t ch cl) = .of .fp16 (some (z : ℝ)) := by
  have hpost := (ringGeom_implements_all G persist reach w vals s₀ hclr fsrc wsrc).2 sched final hrun hcomp
  have hval := hpost.1 dst t ch cl
  rw [G.refOutput_eq_sum (fun r _ => G.ringReduceOrder r) vals dst t ch cl (G.ringReduceOrder_covers dst)] at hval
  obtain ⟨z, hword, hz⟩ := G.exact_bf16_general_ranks rankList hnd hfull values dst t ch cl words hfin hlocal horder
  refine ⟨z, hword, ?_⟩
  rw [hval, hz]
  congr 2
  refine Finset.sum_congr rfl fun q _ => ?_
  have h2_top : (∑ slot : Fin G.topk, vals q dst t slot ch cl) =
      vals q dst t ⟨0, by omega⟩ ch cl + vals q dst t ⟨1, by omega⟩ ch cl := by
    have : (Finset.univ : Finset (Fin G.topk)) = {⟨0, by omega⟩, ⟨1, by omega⟩} := by
      ext s; simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_iff, Fin.ext_iff]
      have := s.isLt; omega
    rw [this, Finset.sum_pair (by intro h; have := congrArg Fin.val h; simp at this)]
  have h0 := hvals q dst t 0 ch cl
  have h1 := hvals q dst t 1 ch cl
  dsimp only [Fin.val_zero, Fin.val_one] at h0 h1
  rw [h2_top, Fin.sum_univ_two, h0, h1]

end

#axiomsClean ringGeom_drf
#axiomsClean ringGeom_no_fault
#axiomsClean ringGeom_safe
#axiomsClean ringGeom_can_complete
#axiomsClean ringGeom_completes
#axiomsClean ringGeom_implements_all
#axiomsClean ringGeom_chunk_noninterference
#axiomsClean ringGeom_bf16_exact_coordinate

end VeriTile.Bench.MoeReduceRS.OtherGeomRing

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_can_complete ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ClearedRingFlags,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.RingPC,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringLaunch, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_implements_all ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ClearedRingFlags,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.RingGeomPost,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.RingPC,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringLaunch,
   VeriTile.Dist.Assumption.d4_ring_signal_fence_cumulative,
   VeriTile.Dist.Assumption.d4_ring_signal_wait_acquire, VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_completes ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ClearedRingFlags,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.RingPC,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringLaunch,
   VeriTile.Dist.Assumption.d4_ring_signal_fence_cumulative,
   VeriTile.Dist.Assumption.d4_ring_signal_wait_acquire, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]
