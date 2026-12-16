import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AStep
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: Parametric All-to-All End-to-End Theorems

Establishes the full VeriTile judgment stack for `a2aLaunch` at **arbitrary** `G : D4Geom`
(`numRanks ≥ 2`, `tokensPerRank ≥ 1`, `topk ≥ 1`, `nChunks ≥ 1`, `nPerChunk ≥ 1`,
`numProdPerChunk ≥ 1`, `numA2ACtas ≥ 1` — including the host's 16 A2A CTAs/rank at
`moe_reduce_rs_fixed.py:741`), both `persist = false` (ordinary) and `persist = true`
(persistent) producers, and any `reach : ShmemReach` (including `.ownRank`):

- `a2aGeom_drf` (pure PO + CUDA `.atomic` release-sequence `ReadsFrom`, **zero** A21/A22)
- `a2aGeom_no_fault` & `a2aGeom_safe` (**zero** A21/A22)
- `a2aGeom_can_complete` (`CanCompleteFromEveryPrefix`, **zero** A21/A22)
- `a2aGeom_completes` (`Completes`, **zero** A21/A22)
- `a2aGeom_implements_all` (`ImplementsAll` against `Reference.output`, `cntAddr` reset to `0`,
  `k11Addr` reset to `0`, and exterior frame preservation, **zero** A21/A22)
- `a2aGeom_chunk_noninterference` (multi-chunk output independence, **zero** A21/A22)

Uses **zero `CountingEdge`s** and **zero** trust assumptions beyond Lean's standard core axioms.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomA2A

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open VeriTile.Bench.MoeReduceRS.OtherGeomRing (prodCta prodAgent prodAgent_inj decodeGemm
  decodeGemm_eq_some_iff prodStoreSeg prodResetSeg prodWriteSet prodResetSet)
open scoped BigOperators

noncomputable section

/-! ## Happens-Before Helpers (Zero `CountingEdge`s, Zero A21/A22) -/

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

private theorem hb_a2a_prod_cnt_rmw {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals} {h : History} {p : Addr} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {p1 p2 : Fin G.numProdPerChunk} {i j : Nat}
    (hlt : i < j)
    (hi : h[i]? = some (Occurrence.issued (prodAgent G r ch p1) (a2aCntRmwEm G r ch p1)))
    (hj : h[j]? = some (Occurrence.issued (prodAgent G r ch p2) (a2aCntRmwEm G r ch p2)))
    (hext : ∀ k y, i < k → k < j → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) :
    HB (a2aLaunch G persist reach w vals) h p i j := by
  have hrf : ReadsFrom h i j (.word (G.cntAddr r ch)) := ⟨hlt, hext, by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (a2aLaunch G persist reach w vals).reach p
      (prodAgent G r ch p1, (a2aCntRmwEm G r ch p1).event)
      (prodAgent G r ch p2, (a2aCntRmwEm G r ch p2).event) := by
    refine ⟨.word (G.cntAddr r ch), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prodAgent, prodCta, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hi, Occurrence.event?, a2aCntRmwEm])
    (by simp [hj, Occurrence.event?, a2aCntRmwEm])
    rfl hrf

private theorem hb_a2a_bar_add {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals} {h : History} {p : Addr} {r : Fin G.numRanks}
    {pid1 pid2 : Fin G.numA2ACtas} {i j : Nat}
    (hlt : i < j)
    (hi : h[i]? = some (Occurrence.issued (a2aAgent G r pid1) (a2aBarAddEm G r pid1)))
    (hj : h[j]? = some (Occurrence.issued (a2aAgent G r pid2) (a2aBarAddEm G r pid2)))
    (hext : ∀ k y, i < k → k < j → h[k]? = some y → y.extendsRelease (.word (a2aBarCntAddr G r))) :
    HB (a2aLaunch G persist reach w vals) h p i j := by
  have hrf : ReadsFrom h i j (.word (a2aBarCntAddr G r)) := ⟨hlt, hext, by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (a2aLaunch G persist reach w vals).reach p
      (a2aAgent G r pid1, (a2aBarAddEm G r pid1).event)
      (a2aAgent G r pid2, (a2aBarAddEm G r pid2).event) := by
    refine ⟨.word (a2aBarCntAddr G r), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, a2aAgent, a2aCta, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hi, Occurrence.event?, a2aBarAddEm])
    (by simp [hj, Occurrence.event?, a2aBarAddEm])
    rfl hrf

private theorem a2aHistEntry_extends_flag {G : D4Geom} {persist : Bool} {h : History}
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {k : Nat} {x : Occurrence}
    (he : A2AHistEntry G persist h k x)
    (hne : ∀ p', x ≠ Occurrence.issued (prodAgent G r ch p') (a2aFlagSetEm G persist r ch p')) :
    x.extendsRelease (.word (G.flagAddr r ch)) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', rfl, _⟩ | ⟨r', pid', rfl, _⟩ |
    ⟨r', rfl, _⟩ | ⟨r', q', rfl⟩ | ⟨r', q', rfl, _⟩ | ⟨r', q', rfl, _⟩ | ⟨r', q', rfl⟩ |
    ⟨r', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' (G.flagAddr r ch)).isSome = true at hacc; simp [decodeGemm, flagAddr] at hacc
  · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, cntAddr] at this
  · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl⟩ := G.flagAddr_inj hacc.2.1; exact (hne p' rfl).elim
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc; have := congrArg Addr.region hacc; simp [flagAddr, cntAddr] at this
  · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (decodeA2ASymm G r' ch' pid' (G.flagAddr r ch)).isSome = true at hacc; simp [decodeA2ASymm, flagAddr] at hacc
  · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, a2aBarCntAddr] at this
  · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, a2aBarFlagAddr] at this
  · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11SetHead, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, k11Addr] at this
  · simp [Occurrence.access, k11ClrHead, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, k11Addr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (decodeA2AOut G r' (G.flagAddr r ch)).isSome = true at hacc; simp [decodeA2AOut, flagAddr] at hacc
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

private theorem a2aHistEntry_extends_barCnt {G : D4Geom} {persist : Bool} {h : History}
    {r : Fin G.numRanks} {k : Nat} {x : Occurrence}
    (he : A2AHistEntry G persist h k x) :
    x.extendsRelease (.word (a2aBarCntAddr G r)) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', rfl, _⟩ | ⟨r', pid', rfl, _⟩ |
    ⟨r', rfl, _⟩ | ⟨r', q', rfl⟩ | ⟨r', q', rfl, _⟩ | ⟨r', q', rfl, _⟩ | ⟨r', q', rfl⟩ |
    ⟨r', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' (a2aBarCntAddr G r)).isSome = true at hacc; simp [decodeGemm, a2aBarCntAddr] at hacc
  · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarCntAddr, cntAddr] at this
  · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarCntAddr, flagAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc; have := congrArg Addr.region hacc; simp [a2aBarCntAddr, cntAddr] at this
  · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (decodeA2ASymm G r' ch' pid' (a2aBarCntAddr G r)).isSome = true at hacc; simp [decodeA2ASymm, a2aBarCntAddr] at hacc
  · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at hacc
    exact ⟨hacc.1, .gpu, .acqRel, hacc.2.2⟩
  · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarCntAddr, a2aBarFlagAddr] at this
  · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11SetHead, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarCntAddr, k11Addr] at this
  · simp [Occurrence.access, k11ClrHead, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarCntAddr, k11Addr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (decodeA2AOut G r' (a2aBarCntAddr G r)).isSome = true at hacc; simp [decodeA2AOut, a2aBarCntAddr] at hacc
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

private theorem a2aHistEntry_extends_barFlag {G : D4Geom} {persist : Bool} {h : History}
    {r : Fin G.numRanks} {k : Nat} {x : Occurrence}
    (he : A2AHistEntry G persist h k x)
    (hne : ∀ pid', x ≠ Occurrence.issued (a2aAgent G r pid') (a2aBarSetEm G r pid')) :
    x.extendsRelease (.word (a2aBarFlagAddr G r)) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', ch', rfl, _⟩ | ⟨r', pid', rfl, _⟩ | ⟨r', pid', rfl, _⟩ |
    ⟨r', rfl, _⟩ | ⟨r', q', rfl⟩ | ⟨r', q', rfl, _⟩ | ⟨r', q', rfl, _⟩ | ⟨r', q', rfl⟩ |
    ⟨r', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' (a2aBarFlagAddr G r)).isSome = true at hacc; simp [decodeGemm, a2aBarFlagAddr] at hacc
  · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarFlagAddr, cntAddr] at this
  · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarFlagAddr, flagAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc; have := congrArg Addr.region hacc; simp [a2aBarFlagAddr, cntAddr] at this
  · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (decodeA2ASymm G r' ch' pid' (a2aBarFlagAddr G r)).isSome = true at hacc; simp [decodeA2ASymm, a2aBarFlagAddr] at hacc
  · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarFlagAddr, a2aBarCntAddr] at this
  · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at hacc
    have hr := a2aBarFlagAddr_inj hacc.2.1; subst hr; exact (hne pid' rfl).elim
  · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11SetHead, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarFlagAddr, k11Addr] at this
  · simp [Occurrence.access, k11ClrHead, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [a2aBarFlagAddr, k11Addr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (decodeA2AOut G r' (a2aBarFlagAddr G r)).isSome = true at hacc; simp [decodeA2AOut, a2aBarFlagAddr] at hacc
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

private theorem hb_a2a_flag_wait {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {p : Addr} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {pLast : Fin G.numProdPerChunk} {pid : Fin G.numA2ACtas} {iF iW : Nat}
    (hlt : iF < iW)
    (hF : c.history[iF]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aFlagSetEm G persist r ch pLast)))
    (hW : c.history[iW]? = some (Occurrence.issued (a2aAgent G r pid) (a2aWaitFlagEm G r pid ch))) :
    HB (a2aLaunch G persist reach w vals) c.history p iF iW := by
  have huniq : ∀ p' k, c.history[k]? = some (Occurrence.issued (prodAgent G r ch p') (a2aFlagSetEm G persist r ch p')) → k = iF := by
    rcases inv.prodState r ch with ⟨_, _, _, _, _, hnf⟩ | ⟨_, pL0, _, _, _, _, _, _, hflY, hflN⟩
    · exact (hnf pLast iF hF).elim
    · by_cases h47 : ps r ch pL0 = 4 ∨ ps r ch pL0 = 7
      · obtain ⟨iF0, _, hu0⟩ := hflY h47
        have heq := hu0 pLast iF hF
        intro p' k hk; exact (hu0 p' k hk).trans heq.symm
      · exact (hflN h47 pLast iF hF).elim
  have hrf : ReadsFrom c.history iF iW (.word (G.flagAddr r ch)) := by
    refine ⟨hlt, fun k y hk1 _ hky => ?_, by simp [Counter.IsBarrier]⟩
    exact a2aHistEntry_extends_flag (inv.histClass k y hky) (fun p' heq => by
      subst heq; have := huniq p' k hky; omega)
  have hsync : SyncEdge (a2aLaunch G persist reach w vals).reach p
      (prodAgent G r ch pLast, (a2aFlagSetEm G persist r ch pLast).event)
      (a2aAgent G r pid, (a2aWaitFlagEm G r pid ch).event) := by
    cases persist
    · refine ⟨.word (G.flagAddr r ch), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl, ?_⟩
      simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
        prodAgent, prodCta, a2aAgent, a2aCta, Agent.rankOf]
    · refine ⟨.word (G.flagAddr r ch), .atomic .sys .release, .atomic .gpu .acquire, rfl, rfl, ?_⟩
      simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
        prodAgent, prodCta, a2aAgent, a2aCta, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hF, Occurrence.event?, a2aFlagSetEm])
    (by simp [hW, Occurrence.event?, a2aWaitFlagEm])
    rfl hrf

private theorem hb_a2a_bar_flag_wait {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {p : Addr} {r : Fin G.numRanks} {pidLast : Fin G.numA2ACtas} {iB iBW : Nat}
    (hlt : iB < iBW)
    (hB : c.history[iB]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarSetEm G r pidLast)))
    (hBW : c.history[iBW]? = some (Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aBarWaitEm G r ⟨0, G.hA2ACtas⟩))) :
    HB (a2aLaunch G persist reach w vals) c.history p iB iBW := by
  have huniq : ∀ pid' k, c.history[k]? = some (Occurrence.issued (a2aAgent G r pid') (a2aBarSetEm G r pid')) → k = iB := by
    rcases inv.barState r with ⟨_, _, _, _, hnb⟩ | ⟨_, _, _, _, _, (⟨_, _, hnb⟩ | ⟨_, _, iB0, _, hu0⟩)⟩
    · exact (hnb pidLast iB hB).elim
    · exact (hnb pidLast iB hB).elim
    · have heq := hu0 pidLast iB hB
      intro pid' k hk; exact (hu0 pid' k hk).trans heq.symm
  have hrf : ReadsFrom c.history iB iBW (.word (a2aBarFlagAddr G r)) := by
    refine ⟨hlt, fun k y hk1 _ hky => ?_, by simp [Counter.IsBarrier]⟩
    exact a2aHistEntry_extends_barFlag (inv.histClass k y hky) (fun pid' heq => by
      subst heq; have := huniq pid' k hky; omega)
  have hsync : SyncEdge (a2aLaunch G persist reach w vals).reach p
      (a2aAgent G r pidLast, (a2aBarSetEm G r pidLast).event)
      (a2aAgent G r ⟨0, G.hA2ACtas⟩, (a2aBarWaitEm G r ⟨0, G.hA2ACtas⟩).event) := by
    refine ⟨.word (a2aBarFlagAddr G r), .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, a2aAgent, a2aCta, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hB, Occurrence.event?, a2aBarSetEm])
    (by simp [hBW, Occurrence.event?, a2aBarWaitEm])
    rfl hrf

private theorem hb_a2a_k11_set_clr {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals} {h : History} {p : Addr} {dst src : Fin G.numRanks} {iS iC : Nat}
    (hlt : iS < iC)
    (hS : h[iS]? = some (Occurrence.issued (a2aAgent G src ⟨0, G.hA2ACtas⟩) (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst)))
    (hC : h[iC]? = some (Occurrence.issued (a2aAgent G dst ⟨0, G.hA2ACtas⟩) (k11ClrHead G dst ⟨0, G.hA2ACtas⟩ src)))
    (hext : ∀ k y, iS < k → k < iC → h[k]? = some y → y.extendsRelease (.word (G.k11Addr dst src))) :
    HB (a2aLaunch G persist reach w vals) h p iS iC := by
  have hrf : ReadsFrom h iS iC (.word (G.k11Addr dst src)) := ⟨hlt, hext, by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (a2aLaunch G persist reach w vals).reach p
      (a2aAgent G src ⟨0, G.hA2ACtas⟩, (k11SetTail G src ⟨0, G.hA2ACtas⟩ dst).event)
      (a2aAgent G dst ⟨0, G.hA2ACtas⟩, (k11ClrHead G dst ⟨0, G.hA2ACtas⟩ src).event) := by
    refine ⟨.word (G.k11Addr dst src), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hS, Occurrence.event?, k11SetTail])
    (by simp [hC, Occurrence.event?, k11ClrHead])
    rfl hrf

private theorem hb_prodRmw_to_reset {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {pAddr : Addr} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {p pLast : Fin G.numProdPerChunk} {iRmw iRst iLast : Nat}
    (hRmw : c.history[iRmw]? = some (Occurrence.issued (prodAgent G r ch p) (a2aCntRmwEm G r ch p)))
    (hRst : c.history[iRst]? = some (Occurrence.segment (prodAgent G r ch pLast) ∅ (prodResetSet G r ch)))
    (hLastLt : iLast < iRst)
    (hLast : c.history[iLast]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aCntRmwEm G r ch pLast)))
    (hRelL : ∀ k y, k ≤ iLast → c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch)))
    (hAllL : ∀ p', ∃ j ≤ iLast, c.history[j]? = some (Occurrence.issued (prodAgent G r ch p') (a2aCntRmwEm G r ch p'))) :
    HB (a2aLaunch G persist reach w vals) c.history pAddr iRmw iRst := by
  obtain ⟨j, hjle, hj⟩ := hAllL p
  have hij : iRmw = j := (inv.prodMilestones r ch p).2.2.2.2.2.1 iRmw j hRmw hj
  subst hij
  have hb_rmw_last : iRmw = iLast ∨ HB (a2aLaunch G persist reach w vals) c.history pAddr iRmw iLast := by
    by_cases he : iRmw = iLast
    · exact Or.inl he
    · exact Or.inr (hb_a2a_prod_cnt_rmw (by omega) hRmw hLast (fun k y _ hlt hky => hRelL k y (Nat.le_of_lt hlt) hky))
  have hb_last_rst : HB (a2aLaunch G persist reach w vals) c.history pAddr iLast iRst :=
    hb_po hLastLt hLast hRst rfl rfl
  exact hb_trans_le hb_rmw_last hb_last_rst

private theorem hb_prodStore_to_a2aScatter {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {pAddr : Addr} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {pProd : Fin G.numProdPerChunk} {pid : Fin G.numA2ACtas} {iSt iSc iWF : Nat}
    (hne_pw : (prodWriteSet G r ch pProd).Nonempty)
    (hSt : c.history[iSt]? = some (Occurrence.segment (prodAgent G r ch pProd) ∅ (prodWriteSet G r ch pProd)))
    (hSc : c.history[iSc]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch)))
    (hWFLt : iWF < iSc)
    (hWF : c.history[iWF]? = some (Occurrence.issued (a2aAgent G r pid) (a2aWaitFlagEm G r pid ch))) :
    HB (a2aLaunch G persist reach w vals) c.history pAddr iSt iSc := by
  have hFlag_ex : ∃ (pLast : Fin G.numProdPerChunk) (iFlag : Nat), iFlag < iWF ∧
      c.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aFlagSetEm G persist r ch pLast)) := by
    rcases inv.histClass iWF _ hWF with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨r1, pid1, ch1, h, pLast, iFlag, hlt, hiF⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, _, h, _⟩ | ⟨_, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aCntRmwEm] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aFlagSetEm] at h
    · cases h
    · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl⟩ := a2aAgent_inj ha
      have hev := congrArg Emission.event he
      simp only [a2aWaitFlagEm, Event.wait.injEq, Counter.word.injEq] at hev
      obtain ⟨_, rfl⟩ := G.flagAddr_inj hev.1
      exact ⟨pLast, iFlag, hlt, hiF⟩
    · cases h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aBarAddEm] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aBarSetEm] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, a2aBarWaitEm] at h
      have := congrArg Addr.region h.2; simp [flagAddr, a2aBarFlagAddr] at this
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11SetHead] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11SetTail] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11ClrHead] at h
    · simp [Occurrence.issued.injEq, a2aWaitFlagEm, k11ClrTail] at h
    · cases h
    · cases h
  obtain ⟨pLast, iFlag, hFlagLt, hFlag⟩ := hFlag_ex
  have hLast_ex : ∃ iLast < iFlag,
      c.history[iLast]? = some (Occurrence.issued (prodAgent G r ch pLast) (a2aCntRmwEm G r ch pLast)) ∧
      (∀ k y, k ≤ iLast → c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
      (∀ p', ∃ j ≤ iLast, c.history[j]? = some (Occurrence.issued (prodAgent G r ch p') (a2aCntRmwEm G r ch p'))) := by
    rcases inv.histClass iFlag _ hFlag with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨r1, ch1, p1, h, iLast, hlt, hiL, hRel, hAll⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · simp [Occurrence.issued.injEq, a2aFlagSetEm, a2aCntRmwEm] at h
    · obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj (Occurrence.issued.inj h).1
      exact ⟨iLast, hlt, hiL, hRel, hAll⟩
    · cases h
    · simp [Occurrence.issued.injEq, a2aFlagSetEm, a2aWaitFlagEm] at h
    · cases h
    · simp [Occurrence.issued.injEq, a2aFlagSetEm, a2aBarAddEm] at h
    · exact (prodAgent_ne_a2aAgent r ch pLast _ _ (Occurrence.issued.inj h).1).elim
    · simp [Occurrence.issued.injEq, a2aFlagSetEm, a2aBarWaitEm] at h
    · simp [Occurrence.issued.injEq, a2aFlagSetEm, k11SetHead] at h
    · exact (prodAgent_ne_a2aAgent r ch pLast _ _ (Occurrence.issued.inj h).1).elim
    · simp [Occurrence.issued.injEq, a2aFlagSetEm, k11ClrHead] at h
    · exact (prodAgent_ne_a2aAgent r ch pLast _ _ (Occurrence.issued.inj h).1).elim
    · cases h
    · cases h
  obtain ⟨iLast, hLastLt, hLast, hRelL, hAllL⟩ := hLast_ex
  obtain ⟨iRmw, hiRmwLe, hiRmw⟩ := hAllL pProd
  have hSt_lt : iSt < iRmw := by
    rcases inv.histClass iRmw _ hiRmw with
      ⟨_, _, _, h⟩ | ⟨r1, ch1, p1, h, iSt', hlt, hiSt'⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj (Occurrence.issued.inj h).1
      have heq := (inv.prodMilestones r ch pProd).2.2.1 hne_pw iSt iSt' hSt hiSt'
      omega
    · simp [Occurrence.issued.injEq, a2aCntRmwEm, a2aFlagSetEm] at h
    · cases h
    · simp [Occurrence.issued.injEq, a2aCntRmwEm, a2aWaitFlagEm] at h
    · cases h
    · exact (prodAgent_ne_a2aAgent r ch pProd _ _ (Occurrence.issued.inj h).1).elim
    · exact (prodAgent_ne_a2aAgent r ch pProd _ _ (Occurrence.issued.inj h).1).elim
    · simp [Occurrence.issued.injEq, a2aCntRmwEm, a2aBarWaitEm] at h
    · simp [Occurrence.issued.injEq, a2aCntRmwEm, k11SetHead] at h
    · exact (prodAgent_ne_a2aAgent r ch pProd _ _ (Occurrence.issued.inj h).1).elim
    · simp [Occurrence.issued.injEq, a2aCntRmwEm, k11ClrHead] at h
    · exact (prodAgent_ne_a2aAgent r ch pProd _ _ (Occurrence.issued.inj h).1).elim
    · cases h
    · cases h
  have h1 : HB (a2aLaunch G persist reach w vals) c.history pAddr iSt iRmw :=
    hb_po hSt_lt hSt hiRmw rfl rfl
  have h2 : iRmw = iLast ∨ HB (a2aLaunch G persist reach w vals) c.history pAddr iRmw iLast := by
    by_cases he : iRmw = iLast
    · exact Or.inl he
    · exact Or.inr (hb_a2a_prod_cnt_rmw (by omega) hiRmw hLast (fun k y _ hlt hky => hRelL k y (Nat.le_of_lt hlt) hky))
  have h3 : HB (a2aLaunch G persist reach w vals) c.history pAddr iLast iFlag :=
    hb_po hLastLt hLast hFlag rfl rfl
  have h4 : HB (a2aLaunch G persist reach w vals) c.history pAddr iFlag iWF :=
    hb_a2a_flag_wait inv hFlagLt hFlag hWF
  have h5 : HB (a2aLaunch G persist reach w vals) c.history pAddr iWF iSc :=
    hb_po hWFLt hWF hSc rfl rfl
  exact Relation.TransGen.trans (hb_trans_le_right h1 h2)
    (Relation.TransGen.trans h3 (Relation.TransGen.trans h4 h5))

private theorem hb_a2aScatter_to_hostSum {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    {pAddr : Addr} {peer r : Fin G.numRanks} {pid : Fin G.numA2ACtas} {ch : Fin G.nChunks} {iSc iHS : Nat}
    (hne_sw : (a2aScatterWriteSet G r pid ch).Nonempty)
    (hSc : c.history[iSc]? = some (Occurrence.segment (a2aAgent G r pid) (a2aScatterReadSet G r pid ch) (a2aScatterWriteSet G r pid ch)))
    (hHS : c.history[iHS]? = some (Occurrence.segment (a2aAgent G peer ⟨0, G.hA2ACtas⟩) (a2aHostSumReadSet G peer) (a2aHostSumWriteSet G peer)))
    (hAllClr : ∀ q, ∃ iClr < iHS, c.history[iClr]? = some (Occurrence.issued (a2aAgent G peer ⟨0, G.hA2ACtas⟩) (k11ClrHead G peer ⟨0, G.hA2ACtas⟩ q))) :
    HB (a2aLaunch G persist reach w vals) c.history pAddr iSc iHS := by
  obtain ⟨iClr, hClrLt, hClr⟩ := hAllClr r
  have hSet_ex : ∃ iSet < iClr,
      c.history[iSet]? = some (Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (k11SetTail G r ⟨0, G.hA2ACtas⟩ peer)) ∧
      (∀ k y, iSet < k → k < iClr → c.history[k]? = some y → y.extendsRelease (.word (G.k11Addr peer r))) := by
    rcases inv.histClass iClr _ hClr with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨r1, q1, h, iSet, hlt, hiS, hRel⟩ |
      ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · simp [Occurrence.issued.injEq, k11ClrHead, a2aCntRmwEm] at h
    · simp [Occurrence.issued.injEq, k11ClrHead, a2aFlagSetEm] at h
    · cases h
    · simp [Occurrence.issued.injEq, k11ClrHead, a2aWaitFlagEm] at h
    · cases h
    · simp [Occurrence.issued.injEq, k11ClrHead, a2aBarAddEm] at h
    · simp [Occurrence.issued.injEq, k11ClrHead, a2aBarSetEm] at h
    · simp [Occurrence.issued.injEq, k11ClrHead, a2aBarWaitEm] at h
    · simp [Occurrence.issued.injEq, k11ClrHead, k11SetHead] at h
    · simp [Occurrence.issued.injEq, k11ClrHead, k11SetTail] at h
    · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, _⟩ := a2aAgent_inj ha
      have hev := congrArg Emission.event he
      simp only [k11ClrHead, Event.wait.injEq, Counter.word.injEq] at hev
      obtain ⟨_, rfl⟩ := G.k11Addr_inj hev.1
      exact ⟨iSet, hlt, hiS, hRel⟩
    · simp [Occurrence.issued.injEq, k11ClrHead, k11ClrTail] at h
    · cases h
    · cases h
  obtain ⟨iSet, hSetLt, hSet, hRelK11⟩ := hSet_ex
  have hBW_ex : ∃ iBW < iSet, c.history[iBW]? = some (Occurrence.issued (a2aAgent G r ⟨0, G.hA2ACtas⟩) (a2aBarWaitEm G r ⟨0, G.hA2ACtas⟩)) := by
    rcases inv.histClass iSet _ hSet with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, h, _⟩ | ⟨_, _, h⟩ | ⟨r1, q1, h, iBW, hlt, hiBW⟩ | ⟨_, _, h, _⟩ |
      ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · exact (prodAgent_ne_a2aAgent _ _ _ r _ (Occurrence.issued.inj h).1.symm).elim
    · exact (prodAgent_ne_a2aAgent _ _ _ r _ (Occurrence.issued.inj h).1.symm).elim
    · cases h
    · simp [Occurrence.issued.injEq, k11SetTail, a2aWaitFlagEm] at h
    · cases h
    · simp [Occurrence.issued.injEq, k11SetTail, a2aBarAddEm] at h
    · simp [Occurrence.issued.injEq, k11SetTail, a2aBarSetEm] at h
    · simp [Occurrence.issued.injEq, k11SetTail, a2aBarWaitEm] at h
    · simp [Occurrence.issued.injEq, k11SetTail, k11SetHead] at h
    · obtain ⟨rfl, _⟩ := a2aAgent_inj (Occurrence.issued.inj h).1; exact ⟨iBW, hlt, hiBW⟩
    · simp [Occurrence.issued.injEq, k11SetTail, k11ClrHead] at h
    · simp [Occurrence.issued.injEq, k11SetTail, k11ClrTail] at h
    · cases h
    · cases h
  obtain ⟨iBW, hBWLt, hBW⟩ := hBW_ex
  have hBar_ex : ∃ (pidLast : Fin G.numA2ACtas) (iBar : Nat), iBar < iBW ∧
      c.history[iBar]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarSetEm G r pidLast)) := by
    rcases inv.histClass iBW _ hBW with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨r1, h, pidLast, iBar, hlt, hiB⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ |
      ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aCntRmwEm] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aFlagSetEm] at h
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aWaitFlagEm] at h
      have := congrArg Addr.region h.2; simp [a2aBarFlagAddr, flagAddr] at this
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aBarAddEm] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, a2aBarSetEm] at h
    · obtain ⟨rfl, _⟩ := a2aAgent_inj (Occurrence.issued.inj h).1; exact ⟨pidLast, iBar, hlt, hiB⟩
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, k11SetHead] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, k11SetTail] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, k11ClrHead] at h
    · simp [Occurrence.issued.injEq, a2aBarWaitEm, k11ClrTail] at h
    · cases h
    · cases h
  obtain ⟨pidLast, iBar, hBarLt, hBar⟩ := hBar_ex
  have hLast_ex : ∃ iLast < iBar,
      c.history[iLast]? = some (Occurrence.issued (a2aAgent G r pidLast) (a2aBarAddEm G r pidLast)) ∧
      (∀ pid', ∃ j ≤ iLast, c.history[j]? = some (Occurrence.issued (a2aAgent G r pid') (a2aBarAddEm G r pid'))) := by
    rcases inv.histClass iBar _ hBar with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨r1, pid1, h, iLast, hlt, hiL, hAll⟩ |
      ⟨_, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · exact (prodAgent_ne_a2aAgent _ _ _ r pidLast (Occurrence.issued.inj h).1.symm).elim
    · exact (prodAgent_ne_a2aAgent _ _ _ r pidLast (Occurrence.issued.inj h).1.symm).elim
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarSetEm, a2aWaitFlagEm] at h
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarSetEm, a2aBarAddEm] at h
    · obtain ⟨rfl, rfl⟩ := a2aAgent_inj (Occurrence.issued.inj h).1; exact ⟨iLast, hlt, hiL, hAll⟩
    · simp [Occurrence.issued.injEq, a2aBarSetEm, a2aBarWaitEm] at h
    · simp [Occurrence.issued.injEq, a2aBarSetEm, k11SetHead] at h
    · simp [Occurrence.issued.injEq, a2aBarSetEm, k11SetTail] at h
    · simp [Occurrence.issued.injEq, a2aBarSetEm, k11ClrHead] at h
    · simp [Occurrence.issued.injEq, a2aBarSetEm, k11ClrTail] at h
    · cases h
    · cases h
  obtain ⟨iLast, hLastLt, hLast, hAllBar⟩ := hLast_ex
  obtain ⟨iAdd, hiAddLe, hiAdd⟩ := hAllBar pid
  have hSc_lt : iSc < iAdd := by
    rcases inv.histClass iAdd _ hiAdd with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨r1, pid1, h, hAllSc⟩ | ⟨_, _, h, _⟩ |
      ⟨_, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, h, _⟩ | ⟨_, h⟩
    · cases h
    · exact (prodAgent_ne_a2aAgent _ _ _ r pid (Occurrence.issued.inj h).1.symm).elim
    · exact (prodAgent_ne_a2aAgent _ _ _ r pid (Occurrence.issued.inj h).1.symm).elim
    · cases h
    · simp [Occurrence.issued.injEq, a2aBarAddEm, a2aWaitFlagEm] at h
    · cases h
    · obtain ⟨rfl, rfl⟩ := a2aAgent_inj (Occurrence.issued.inj h).1
      obtain ⟨iSc', hlt', hiSc'⟩ := hAllSc ch
      have heq := ((inv.a2aMilestones r pid).1 ch).2.2.2 hne_sw iSc iSc' hSc hiSc'
      omega
    · simp [Occurrence.issued.injEq, a2aBarAddEm, a2aBarSetEm] at h
    · simp [Occurrence.issued.injEq, a2aBarAddEm, a2aBarWaitEm] at h
    · simp [Occurrence.issued.injEq, a2aBarAddEm, k11SetHead] at h
    · simp [Occurrence.issued.injEq, a2aBarAddEm, k11SetTail] at h
    · simp [Occurrence.issued.injEq, a2aBarAddEm, k11ClrHead] at h
    · simp [Occurrence.issued.injEq, a2aBarAddEm, k11ClrTail] at h
    · cases h
    · cases h
  have e1 : HB (a2aLaunch G persist reach w vals) c.history pAddr iSc iAdd :=
    hb_po hSc_lt hSc hiAdd rfl rfl
  have e2 : iAdd = iLast ∨ HB (a2aLaunch G persist reach w vals) c.history pAddr iAdd iLast := by
    by_cases he : iAdd = iLast
    · exact Or.inl he
    · exact Or.inr (hb_a2a_bar_add (by omega) hiAdd hLast (fun k y _ _ hky => a2aHistEntry_extends_barCnt (inv.histClass k y hky)))
  have e3 : HB (a2aLaunch G persist reach w vals) c.history pAddr iLast iBar :=
    hb_po hLastLt hLast hBar rfl rfl
  have e4 : HB (a2aLaunch G persist reach w vals) c.history pAddr iBar iBW :=
    hb_a2a_bar_flag_wait inv hBarLt hBar hBW
  have e5 : HB (a2aLaunch G persist reach w vals) c.history pAddr iBW iSet :=
    hb_po hBWLt hBW hSet rfl rfl
  have e6 : HB (a2aLaunch G persist reach w vals) c.history pAddr iSet iClr :=
    hb_a2a_k11_set_clr hSetLt hSet hClr hRelK11
  have e7 : HB (a2aLaunch G persist reach w vals) c.history pAddr iClr iHS :=
    hb_po hClrLt hClr hHS rfl rfl
  exact Relation.TransGen.trans (hb_trans_le_right e1 e2)
    (Relation.TransGen.trans e3 (Relation.TransGen.trans e4
      (Relation.TransGen.trans e5 (Relation.TransGen.trans e6 e7))))

/-! ## Data-Race Freedom (`a2aGeom_drf`, Zero A21/A22, Zero `CountingEdge`s) -/

private theorem hb_lt {P : Type} {l : Launch P} {h : History} {p : Addr} {a b : Nat}
    (hb : HB l h p a b) : a < b := by
  induction hb with
  | single e => rcases e with ⟨_, _, _, _, hlt, _⟩; exact hlt
  | tail _ e ih => rcases e with ⟨_, _, _, _, hlt, _⟩; exact Nat.lt_trans ih hlt

private theorem a2aHistEntry_mode_class {G : D4Geom} {persist : Bool} {h : History}
    {i : Nat} {x : Occurrence} {k : AccessKind} {p : Addr} {m : Mode}
    (he : A2AHistEntry G persist h i x) (ha : x.access p k m) :
    m = .plain ∨
    (∃ s o, m = .atomic s o ∧
      (s = .sys ∨ (s = .gpu ∧ p.space = .global x.owner.rankOf ∧ p.region ≠ ("symm_barrier" : RegionName))) ∧
      (p.region ≠ ("symm_barrier" : RegionName) → p.space = .global x.owner.rankOf)) := by
  rcases he with
    ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ |
    ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ |
    ⟨_, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl⟩ |
    ⟨_, rfl, _⟩ | ⟨_, rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at ha; exact Or.inl rfl
  · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.gpu, .acqRel, rfl, Or.inr ⟨rfl, by simp [cntAddr, Occurrence.owner, a2aCntRmwEm, prodAgent, prodCta, Agent.rankOf], by simp [cntAddr]⟩,
      fun _ => by simp [cntAddr, Occurrence.owner, a2aCntRmwEm, prodAgent, prodCta, Agent.rankOf]⟩
  · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    cases persist
    · exact Or.inr ⟨.gpu, .release, rfl, Or.inr ⟨rfl, by simp [flagAddr, Occurrence.owner, a2aFlagSetEm, prodAgent, prodCta, Agent.rankOf], by simp [flagAddr]⟩,
        fun _ => by simp [flagAddr, Occurrence.owner, a2aFlagSetEm, prodAgent, prodCta, Agent.rankOf]⟩
    · exact Or.inr ⟨.sys, .release, rfl, Or.inl rfl, fun _ => by simp [flagAddr, Occurrence.owner, a2aFlagSetEm, prodAgent, prodCta, Agent.rankOf]⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at ha; exact Or.inl rfl
  · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.gpu, .acquire, rfl, Or.inr ⟨rfl, by simp [flagAddr, Occurrence.owner, a2aWaitFlagEm, a2aAgent, a2aCta, Agent.rankOf], by simp [flagAddr]⟩,
      fun _ => by simp [flagAddr, Occurrence.owner, a2aWaitFlagEm, a2aAgent, a2aCta, Agent.rankOf]⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at ha <;> exact Or.inl rfl
  · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.gpu, .acqRel, rfl, Or.inr ⟨rfl, by simp [a2aBarCntAddr, Occurrence.owner, a2aBarAddEm, a2aAgent, a2aCta, Agent.rankOf], by simp [a2aBarCntAddr]⟩,
      fun _ => by simp [a2aBarCntAddr, Occurrence.owner, a2aBarAddEm, a2aAgent, a2aCta, Agent.rankOf]⟩
  · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.gpu, .release, rfl, Or.inr ⟨rfl, by simp [a2aBarFlagAddr, Occurrence.owner, a2aBarSetEm, a2aAgent, a2aCta, Agent.rankOf], by simp [a2aBarFlagAddr]⟩,
      fun _ => by simp [a2aBarFlagAddr, Occurrence.owner, a2aBarSetEm, a2aAgent, a2aCta, Agent.rankOf]⟩
  · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.gpu, .acquire, rfl, Or.inr ⟨rfl, by simp [a2aBarFlagAddr, Occurrence.owner, a2aBarWaitEm, a2aAgent, a2aCta, Agent.rankOf], by simp [a2aBarFlagAddr]⟩,
      fun _ => by simp [a2aBarFlagAddr, Occurrence.owner, a2aBarWaitEm, a2aAgent, a2aCta, Agent.rankOf]⟩
  · simp [Occurrence.access, k11SetHead, Event.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.sys, .relaxed, rfl, Or.inl rfl, fun h => (h (by simp [k11Addr])).elim⟩
  · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.sys, .release, rfl, Or.inl rfl, fun h => (h (by simp [k11Addr])).elim⟩
  · simp [Occurrence.access, k11ClrHead, Event.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.sys, .acquire, rfl, Or.inl rfl, fun h => (h (by simp [k11Addr])).elim⟩
  · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at ha
    obtain ⟨_, rfl, rfl⟩ := ha
    exact Or.inr ⟨.sys, .relaxed, rfl, Or.inl rfl, fun h => (h (by simp [k11Addr])).elim⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at ha <;> exact Or.inl rfl
  · cases k <;> cases m <;> simp [Occurrence.access] at ha

/-- `a2aLaunch` is data-race-free at arbitrary `G : D4Geom`, both `persist`, and any `reach`,
with **zero** trust assumptions beyond Lean's core axioms and **zero `CountingEdge`s**. -/
theorem a2aGeom_drf (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) :
    DRF (a2aLaunch G persist reach w vals) s₀ := by
  intro sched final hrun
  obtain ⟨ps, as, inv⟩ := a2aInv_run hclr hrun
  intro dr
  obtain ⟨i, j, x, y, p, kx, ky, mx, my, hij, hxi, hyj, haccx, haccy, hwr, hna, hnhb⟩ := dr
  have hclx := inv.histClass i x hxi
  have hcly := inv.histClass j y hyj
  have hplain : mx = .plain ∨ my = .plain := by
    rcases a2aHistEntry_mode_class hclx haccx with h1 | ⟨sx, ox, rfl, hsx, hrx⟩
    · exact Or.inl h1
    · rcases a2aHistEntry_mode_class hcly haccy with h2 | ⟨sy, oy, rfl, hsy, hry⟩
      · exact Or.inr h2
      · exfalso; apply hna
        simp only [Mode.AtomicFor]
        constructor
        · rcases hsx with rfl | ⟨rfl, hpx, hnr⟩
          · simp [Scope.covers]
          · have hpy := hry hnr
            have hrank : x.owner.rankOf = y.owner.rankOf := by rw [hpx] at hpy; injection hpy
            simp [Scope.covers, hrank]
        · rcases hsy with rfl | ⟨rfl, hpy, hnr⟩
          · simp [Scope.covers]
          · have hpx := hrx hnr
            have hrank : x.owner.rankOf = y.owner.rankOf := by rw [hpx] at hpy; injection hpy
            simp [Scope.covers, hrank]
  have plain_vs_any : ∀ {i₁ j₁ : Nat} {x₁ y₁ : Occurrence} {k₁ k₂ : AccessKind} {m₂ : Mode},
      i₁ ≠ j₁ →
      final.history[i₁]? = some x₁ → final.history[j₁]? = some y₁ →
      x₁.access p k₁ .plain → y₁.access p k₂ m₂ →
      (k₁.writes = true ∨ k₂.writes = true) →
      A2AHistEntry G persist final.history i₁ x₁ →
      A2AHistEntry G persist final.history j₁ y₁ →
      HB (a2aLaunch G persist reach w vals) final.history p i₁ j₁ ∨
      HB (a2aLaunch G persist reach w vals) final.history p j₁ i₁ := by
    intro i₁ j₁ x₁ y₁ k₁ k₂ m₂ hne hi₁ hj₁ ha₁ ha₂ hwr' hc₁ hc₂
    rcases hc₁ with
      ⟨r₁, ch₁, p₁, rfl⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨r₁, ch₁, p₁, rfl, iL₁, hL₁Lt, hL₁, hRel₁, hAll₁⟩ |
      ⟨_, _, _, rfl, _⟩ | ⟨r₁, pid₁, ch₁, rfl, iWF₁, hWF₁Lt, hWF₁⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ |
      ⟨_, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl⟩ |
      ⟨r₁, rfl, hAllClr₁⟩ | ⟨_, rfl⟩
    · -- prodStoreSeg
      have hp_mem : p ∈ prodWriteSet G r₁ ch₁ p₁ := by cases k₁ <;> simp [Occurrence.access] at ha₁; exact ha₁
      change (decodeGemm G r₁ ch₁ p₁ p).isSome = true at hp_mem
      cases hd : decodeGemm G r₁ ch₁ p₁ p with
      | none => simp [hd] at hp_mem
      | some u =>
        obtain ⟨hp_eq, hown₁⟩ := decodeGemm_eq_some_iff.mp hd
        have hne_pw : (prodWriteSet G r₁ ch₁ p₁).Nonempty := ⟨p, by change (decodeGemm G r₁ ch₁ p₁ p).isSome = true; simp [hd]⟩
        rcases hc₂ with
          ⟨r₂, ch₂, p₂, rfl⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ |
          ⟨r₂, pid₂, ch₂, rfl, _⟩ | ⟨r₂, pid₂, ch₂, rfl, iWF₂, hWF₂Lt, hWF₂⟩ | ⟨r₂, pid₂, rfl, _⟩ | ⟨r₂, pid₂, rfl, _⟩ |
          ⟨r₂, rfl, _⟩ | ⟨r₂, q₂, rfl⟩ | ⟨r₂, q₂, rfl, _⟩ | ⟨r₂, q₂, rfl, _⟩ | ⟨r₂, q₂, rfl⟩ |
          ⟨r₂, rfl, _⟩ | ⟨_, rfl⟩
        · have hp2 : p ∈ prodWriteSet G r₂ ch₂ p₂ := by cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂; exact ha₂
          change (decodeGemm G r₂ ch₂ p₂ p).isSome = true at hp2
          cases hd2 : decodeGemm G r₂ ch₂ p₂ p with
          | none => simp [hd2] at hp2
          | some u2 =>
            obtain ⟨hp2_eq, hown₂⟩ := decodeGemm_eq_some_iff.mp hd2
            obtain ⟨hr_e, _, _, _, hch_e, _⟩ := G.gemmAddr_inj (hp_eq.symm.trans hp2_eq)
            subst hr_e; subst hch_e
            have hp_eq' : p₁ = p₂ := by
              have h1 := G.gemmAddr_inj (hp_eq.symm.trans hp2_eq)
              rcases h1 with ⟨_, hseg, ht, hsl, _, hcl⟩
              rw [hseg, ht, hsl, hcl] at hown₁; exact hown₁.symm.trans hown₂
            subst hp_eq'
            exact (hne ((inv.prodMilestones r₁ ch₁ p₁).2.2.1 hne_pw i₁ j₁ hi₁ hj₁)).elim
        · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, cntAddr] at this
        · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, flagAddr] at this
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, prodResetSet] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂); simp [gemmAddr, cntAddr] at this
        · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, flagAddr] at this
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
          · obtain ⟨peer, t, slot, cl, _, hpa⟩ := ha₂
            obtain ⟨hr_e, _, _, _, hch_e, _⟩ := G.gemmAddr_inj (hp_eq.symm.trans hpa)
            subst hr_e; subst hch_e
            exact Or.inl (hb_prodStore_to_a2aScatter inv hne_pw hi₁ hj₁ hWF₂Lt hWF₂)
          · change (decodeA2ASymm G r₂ ch₂ pid₂ p).isSome = true at ha₂
            rw [hp_eq] at ha₂; simp [decodeA2ASymm, gemmAddr] at ha₂
        · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, a2aBarCntAddr] at this
        · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, a2aBarFlagAddr] at this
        · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, a2aBarFlagAddr] at this
        · simp [Occurrence.access, k11SetHead, Event.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, k11Addr] at this
        · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, k11Addr] at this
        · simp [Occurrence.access, k11ClrHead, Event.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, k11Addr] at this
        · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, k11Addr] at this
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
          · obtain ⟨q, t, ch, cl, hpa⟩ := ha₂
            have := congrArg Addr.region (hp_eq.symm.trans hpa); simp [gemmAddr, symmBufAddr] at this
          · change (decodeA2AOut G r₂ p).isSome = true at ha₂
            rw [hp_eq] at ha₂; simp [decodeA2AOut, gemmAddr] at ha₂
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
    · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at ha₁
    · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at ha₁
    · -- prodResetSeg
      have hp_eq : p = G.cntAddr r₁ ch₁ := by cases k₁ <;> simp [Occurrence.access, prodResetSet] at ha₁; exact ha₁
      rcases hc₂ with
        ⟨r₂, ch₂, p₂, rfl⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ |
        ⟨r₂, pid₂, ch₂, rfl, _⟩ | ⟨r₂, pid₂, ch₂, rfl, _⟩ | ⟨r₂, pid₂, rfl, _⟩ | ⟨r₂, pid₂, rfl, _⟩ |
        ⟨r₂, rfl, _⟩ | ⟨r₂, q₂, rfl⟩ | ⟨r₂, q₂, rfl, _⟩ | ⟨r₂, q₂, rfl, _⟩ | ⟨r₂, q₂, rfl⟩ |
        ⟨r₂, rfl, _⟩ | ⟨_, rfl⟩
      · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
        change (decodeGemm G r₂ ch₂ p₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeGemm, cntAddr] at ha₂
      · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at ha₂
        obtain ⟨hr_e, hch_e⟩ := G.cntAddr_inj (hp_eq.symm.trans ha₂.2.1)
        subst hr_e; subst hch_e
        exact Or.inr (hb_prodRmw_to_reset inv hj₁ hi₁ hL₁Lt hL₁ hRel₁ hAll₁)
      · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, flagAddr] at this
      · have hp2 : p = G.cntAddr r₂ ch₂ := by cases k₂ <;> cases m₂ <;> simp [Occurrence.access, prodResetSet] at ha₂; exact ha₂
        obtain ⟨hr_e, hch_e⟩ := G.cntAddr_inj (hp_eq.symm.trans hp2)
        subst hr_e; subst hch_e
        have hp1_eq : p₁ = p₂ := by
          rcases inv.prodState r₁ ch₁ with ⟨_, hvals, _⟩ | ⟨_, pL, _, hoth, _⟩
          · have : ps r₁ ch₁ p₁ = 7 := by by_contra hne7; exact (inv.prodMilestones r₁ ch₁ p₁).2.2.2.2.2.2.1 hne7 i₁ hi₁
            have := hvals p₁; omega
          · have hp1L : p₁ = pL := by
              by_contra hneL
              have : ps r₁ ch₁ p₁ = 7 := by by_contra hne7; exact (inv.prodMilestones r₁ ch₁ p₁).2.2.2.2.2.2.1 hne7 i₁ hi₁
              have := hoth p₁ hneL; omega
            have hp2L : p₂ = pL := by
              by_contra hneL
              have : ps r₁ ch₁ p₂ = 7 := by by_contra hne7; exact (inv.prodMilestones r₁ ch₁ p₂).2.2.2.2.2.2.1 hne7 j₁ hj₁
              have := hoth p₂ hneL; omega
            exact hp1L.trans hp2L.symm
        subst hp1_eq
        exact (hne ((inv.prodMilestones r₁ ch₁ p₁).2.2.2.2.2.2.2 i₁ j₁ hi₁ hj₁)).elim
      · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, flagAddr] at this
      · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
        · obtain ⟨_, _, _, _, _, hpa⟩ := ha₂; have := congrArg Addr.region (hp_eq.symm.trans hpa); simp [cntAddr, gemmAddr] at this
        · change (decodeA2ASymm G r₂ ch₂ pid₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeA2ASymm, cntAddr] at ha₂
      · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, a2aBarCntAddr] at this
      · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, a2aBarFlagAddr] at this
      · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, a2aBarFlagAddr] at this
      · simp [Occurrence.access, k11SetHead, Event.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, k11Addr] at this
      · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, k11Addr] at this
      · simp [Occurrence.access, k11ClrHead, Event.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, k11Addr] at this
      · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at ha₂
        have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [cntAddr, k11Addr] at this
      · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
        · obtain ⟨_, _, _, _, hpa⟩ := ha₂; have := congrArg Addr.region (hp_eq.symm.trans hpa); simp [cntAddr, symmBufAddr] at this
        · change (decodeA2AOut G r₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeA2AOut, cntAddr] at ha₂
      · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
    · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at ha₁
    · -- a2aScatterSeg
      cases k₁ <;> simp [Occurrence.access] at ha₁
      · have hkw : k₂.writes = true := by
          rcases hwr' with h | h
          · cases h
          · exact h
        obtain ⟨peer, t, slot, cl, _, hp_eq⟩ := ha₁
        rcases hc₂ with
          ⟨r₂, ch₂, p₂, rfl⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ |
          ⟨_, _, _, rfl, _⟩ | ⟨r₂, pid₂, ch₂, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ |
          ⟨_, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl⟩ |
          ⟨r₂, rfl, _⟩ | ⟨_, rfl⟩
        · have hp2 : p ∈ prodWriteSet G r₂ ch₂ p₂ := by cases k₂ <;> cases m₂ <;> simp [Occurrence.access, AccessKind.writes] at ha₂ hkw; exact ha₂
          change (decodeGemm G r₂ ch₂ p₂ p).isSome = true at hp2
          cases hd2 : decodeGemm G r₂ ch₂ p₂ p with
          | none => simp [hd2] at hp2
          | some u2 =>
            obtain ⟨hp2_eq, _⟩ := decodeGemm_eq_some_iff.mp hd2
            obtain ⟨hr_e, _, _, _, hch_e, _⟩ := G.gemmAddr_inj (hp_eq.symm.trans hp2_eq)
            subst hr_e; subst hch_e
            have hne_pw : (prodWriteSet G r₁ ch₁ p₂).Nonempty := ⟨p, by change (decodeGemm G r₁ ch₁ p₂ p).isSome = true; simp [hd2]⟩
            exact Or.inr (hb_prodStore_to_a2aScatter inv hne_pw hj₁ hi₁ hWF₁Lt hWF₁)
        · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, cntAddr] at this
        · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, flagAddr] at this
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, prodResetSet] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂); simp [gemmAddr, cntAddr] at this
        · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at ha₂; rw [ha₂.1] at hkw; cases hkw
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, AccessKind.writes] at ha₂ hkw
          change (decodeA2ASymm G r₂ ch₂ pid₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeA2ASymm, gemmAddr] at ha₂
        · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, a2aBarCntAddr] at this
        · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, a2aBarFlagAddr] at this
        · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at ha₂; rw [ha₂.1] at hkw; cases hkw
        · simp [Occurrence.access, k11SetHead, Event.accesses] at ha₂; rw [ha₂.1] at hkw; cases hkw
        · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, k11Addr] at this
        · simp [Occurrence.access, k11ClrHead, Event.accesses] at ha₂; rw [ha₂.1] at hkw; cases hkw
        · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [gemmAddr, k11Addr] at this
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, AccessKind.writes] at ha₂ hkw
          change (decodeA2AOut G r₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeA2AOut, gemmAddr] at ha₂
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
      · change (decodeA2ASymm G r₁ ch₁ pid₁ p).isSome = true at ha₁
        cases hd : decodeA2ASymm G r₁ ch₁ pid₁ p with
        | none => simp [hd] at ha₁
        | some u =>
          obtain ⟨hp_eq, hown₁⟩ := decodeA2ASymm_eq_some_iff.mp hd
          have hne_sw : (a2aScatterWriteSet G r₁ pid₁ ch₁).Nonempty := ⟨p, by change (decodeA2ASymm G r₁ ch₁ pid₁ p).isSome = true; simp [hd]⟩
          rcases hc₂ with
            ⟨r₂, ch₂, p₂, rfl⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ |
            ⟨_, _, _, rfl, _⟩ | ⟨r₂, pid₂, ch₂, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ |
            ⟨_, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl⟩ |
            ⟨r₂, rfl, hAllClr₂⟩ | ⟨_, rfl⟩
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
            change (decodeGemm G r₂ ch₂ p₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeGemm, symmBufAddr] at ha₂
          · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, cntAddr] at this
          · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, flagAddr] at this
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, prodResetSet] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂); simp [symmBufAddr, cntAddr] at this
          · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, flagAddr] at this
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
            · obtain ⟨_, _, _, _, _, hpa⟩ := ha₂; have := congrArg Addr.region (hp_eq.symm.trans hpa); simp [symmBufAddr, gemmAddr] at this
            · change (decodeA2ASymm G r₂ ch₂ pid₂ p).isSome = true at ha₂
              cases hd2 : decodeA2ASymm G r₂ ch₂ pid₂ p with
              | none => simp [hd2] at ha₂
              | some u2 =>
                obtain ⟨hp2_eq, hown₂⟩ := decodeA2ASymm_eq_some_iff.mp hd2
                obtain ⟨hpeer_e, hr_e, ht_e, hch_e, hcl_e⟩ := G.symmBufAddr_inj (hp_eq.symm.trans hp2_eq)
                subst hr_e; subst hch_e
                have hpid_eq : pid₁ = pid₂ := by
                  rw [hpeer_e, ht_e, hcl_e] at hown₁; exact hown₁.symm.trans hown₂
                subst hpid_eq
                exact (hne (((inv.a2aMilestones r₁ pid₁).1 ch₁).2.2.2 hne_sw i₁ j₁ hi₁ hj₁)).elim
          · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, a2aBarCntAddr] at this
          · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, a2aBarFlagAddr] at this
          · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, a2aBarFlagAddr] at this
          · simp [Occurrence.access, k11SetHead, Event.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, k11Addr] at this
          · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, k11Addr] at this
          · simp [Occurrence.access, k11ClrHead, Event.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, k11Addr] at this
          · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, k11Addr] at this
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
            · exact Or.inl (hb_a2aScatter_to_hostSum inv hne_sw hi₁ hj₁ hAllClr₂)
            · change (decodeA2AOut G r₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeA2AOut, symmBufAddr] at ha₂
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
    · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at ha₁
    · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at ha₁
    · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at ha₁
    · simp [Occurrence.access, k11SetHead, Event.accesses] at ha₁
    · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at ha₁
    · simp [Occurrence.access, k11ClrHead, Event.accesses] at ha₁
    · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at ha₁
    · -- a2aHostSumSeg
      cases k₁ <;> simp [Occurrence.access] at ha₁
      · have hkw : k₂.writes = true := by
          rcases hwr' with h | h
          · cases h
          · exact h
        obtain ⟨q, t, ch, cl, hp_eq⟩ := ha₁
        rcases hc₂ with
          ⟨r₂, ch₂, p₂, rfl⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ |
          ⟨_, _, _, rfl, _⟩ | ⟨r₂, pid₂, ch₂, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ |
          ⟨_, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl⟩ |
          ⟨r₂, rfl, _⟩ | ⟨_, rfl⟩
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, AccessKind.writes] at ha₂ hkw
          change (decodeGemm G r₂ ch₂ p₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeGemm, symmBufAddr] at ha₂
        · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, cntAddr] at this
        · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, flagAddr] at this
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, prodResetSet] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂); simp [symmBufAddr, cntAddr] at this
        · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at ha₂; rw [ha₂.1] at hkw; cases hkw
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, AccessKind.writes] at ha₂ hkw
          have hne_sw : (a2aScatterWriteSet G r₂ pid₂ ch₂).Nonempty := ⟨p, ha₂⟩
          exact Or.inr (hb_a2aScatter_to_hostSum inv hne_sw hj₁ hi₁ hAllClr₁)
        · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, a2aBarCntAddr] at this
        · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, a2aBarFlagAddr] at this
        · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at ha₂; rw [ha₂.1] at hkw; cases hkw
        · simp [Occurrence.access, k11SetHead, Event.accesses] at ha₂; rw [ha₂.1] at hkw; cases hkw
        · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, k11Addr] at this
        · simp [Occurrence.access, k11ClrHead, Event.accesses] at ha₂; rw [ha₂.1] at hkw; cases hkw
        · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at ha₂
          have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [symmBufAddr, k11Addr] at this
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, AccessKind.writes] at ha₂ hkw
          change (decodeA2AOut G r₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeA2AOut, symmBufAddr] at ha₂
        · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
      · change (decodeA2AOut G r₁ p).isSome = true at ha₁
        cases hd : decodeA2AOut G r₁ p with
        | none => simp [hd] at ha₁
        | some u =>
          have hp_eq := decodeA2AOut_eq_some_iff.mp hd
          rcases hc₂ with
            ⟨r₂, ch₂, p₂, rfl⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨r₂, ch₂, p₂, rfl, _⟩ |
            ⟨_, _, _, rfl, _⟩ | ⟨r₂, pid₂, ch₂, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ |
            ⟨_, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl⟩ |
            ⟨r₂, rfl, _⟩ | ⟨_, rfl⟩
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
            change (decodeGemm G r₂ ch₂ p₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeGemm, outAddr] at ha₂
          · simp [Occurrence.access, a2aCntRmwEm, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, cntAddr] at this
          · simp [Occurrence.access, a2aFlagSetEm, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, flagAddr] at this
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access, prodResetSet] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂); simp [outAddr, cntAddr] at this
          · simp [Occurrence.access, a2aWaitFlagEm, Event.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, flagAddr] at this
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
            · obtain ⟨_, _, _, _, _, hpa⟩ := ha₂; have := congrArg Addr.region (hp_eq.symm.trans hpa); simp [outAddr, gemmAddr] at this
            · change (decodeA2ASymm G r₂ ch₂ pid₂ p).isSome = true at ha₂; rw [hp_eq] at ha₂; simp [decodeA2ASymm, outAddr] at ha₂
          · simp [Occurrence.access, a2aBarAddEm, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, a2aBarCntAddr] at this
          · simp [Occurrence.access, a2aBarSetEm, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, a2aBarFlagAddr] at this
          · simp [Occurrence.access, a2aBarWaitEm, Event.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, a2aBarFlagAddr] at this
          · simp [Occurrence.access, k11SetHead, Event.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, k11Addr] at this
          · simp [Occurrence.access, k11SetTail, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, k11Addr] at this
          · simp [Occurrence.access, k11ClrHead, Event.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, k11Addr] at this
          · simp [Occurrence.access, k11ClrTail, Event.accesses, Bump.accesses] at ha₂
            have := congrArg Addr.region (hp_eq.symm.trans ha₂.2.1); simp [outAddr, k11Addr] at this
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
            · obtain ⟨_, _, _, _, hpa⟩ := ha₂; have := congrArg Addr.region (hp_eq.symm.trans hpa); simp [outAddr, symmBufAddr] at this
            · change (decodeA2AOut G r₂ p).isSome = true at ha₂
              cases hd2 : decodeA2AOut G r₂ p with
              | none => simp [hd2] at ha₂
              | some u2 =>
                obtain ⟨hr_e, _, _, _⟩ := G.outAddr_inj (hp_eq.symm.trans (decodeA2AOut_eq_some_iff.mp hd2))
                subst hr_e
                exact (hne ((inv.zeroMilestones r₁).2.2 i₁ j₁ hi₁ hj₁)).elim
          · cases k₂ <;> cases m₂ <;> simp [Occurrence.access] at ha₂
    · cases k₁ <;> simp [Occurrence.access] at ha₁
  rcases hplain with rfl | rfl
  · rcases plain_vs_any (Nat.ne_of_lt hij) hxi hyj haccx haccy hwr hclx hcly with h1 | h2
    · exact hnhb h1
    · exact absurd (hb_lt h2) (by omega)
  · rcases plain_vs_any (Ne.symm (Nat.ne_of_lt hij)) hyj hxi haccy haccx hwr.symm hcly hclx with h1 | h2
    · exact absurd (hb_lt h1) (by omega)
    · exact hnhb h2

/-! ## Step-Enablement Helpers, No-Fault & Safety (`a2aGeom_no_fault`, `a2aGeom_safe`) -/

private theorem a2aInv_no_inFlight {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as) (p : Addr) : ¬ InFlight c.trace p := by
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
      ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ |
      ⟨_, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl, _⟩ | ⟨_, _, rfl⟩ |
      ⟨_, rfl, _⟩ | ⟨_, rfl⟩ <;>
      (simp [Occurrence.event?, a2aCntRmwEm, a2aFlagSetEm, a2aWaitFlagEm, a2aBarAddEm,
        a2aBarSetEm, a2aBarWaitEm, k11SetHead, k11SetTail, k11ClrHead, k11ClrTail] at hxe;
       try (subst hxe; intro h; cases h))
  omega

private theorem a2aInv_no_pendingFence {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as) (e : Emission) : ¬ PendingFence c.toMachine e := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [inv.noPending] at ho; cases ho)

private theorem a2a_prod_step_exists {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk)
    {cur : Cursor (A2APC G)} (hcur : c.pc (prodAgent G r ch p) = some cur) :
    ∃ next, step (a2aLaunch G persist reach w vals) c (.agent (prodAgent G r ch p)) next := by
  have hpc := inv.prodPC r ch p; rw [hcur] at hpc
  have hnoIF := a2aInv_no_inFlight inv
  have hnoPF := a2aInv_no_pendingFence inv
  rcases hval : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;> (rw [hval] at hpc; simp [a2aProdCursorAt] at hpc)
  · subst hpc
    refine ⟨_, step.segment (seg := prodStoreSeg G vals r ch p) hcur (by rw [a2aLaunch_prog_prod]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    refine ⟨?_, hnoIF addr⟩
    rcases hmem with hR | hW
    · cases hR
    · change (decodeGemm G r ch p addr).isSome = true at hW
      cases hd : decodeGemm G r ch p addr with
      | none => simp [hd] at hW
      | some u => rw [(decodeGemm_eq_some_iff.mp hd).1]; simp [AccessibleAt, Accessible, prodAgent, prodCta, Agent.rankOf, gemmAddr]
  · subst hpc
    have hmc : ∃ old, c.count? (a2aLaunch G persist reach w vals).initialCount (.word (G.cntAddr r ch)) = some old := by
      rcases inv.prodState r ch with ⟨_, _, hm, _⟩ | ⟨_, pL, _, _, hm, _⟩
      · exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
      · by_cases h7 : ps r ch pL = 7 <;> simp [h7] at hm <;>
          exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
    obtain ⟨old, hold⟩ := hmc
    refine ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
      (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ old (fun _ => hold)) (FireGroup.nil _))⟩
    intro _ q _ hq
    simp [a2aCntRmwEm, Event.accesses, Bump.accesses] at hq
    rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aCntRmwEm, prodAgent, prodCta, Agent.rankOf, cntAddr]
  · subst hpc
    refine ⟨_, step.segment (seg := idleSeg (prodCta G r ch p)) hcur (by rw [a2aLaunch_prog_prod]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    rcases hmem with hR | hW
    · cases hR
    · simp [idleSeg, mkGlobalSeg] at hW
  · subst hpc
    refine ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
      (FireGroup.cons ?_ (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))⟩
    intro _ q _ hq
    simp [a2aFlagSetEm, Event.accesses, Bump.accesses] at hq
    rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aFlagSetEm, prodAgent, prodCta, Agent.rankOf, flagAddr]
  · subst hpc
    refine ⟨_, step.segment (seg := prodResetSeg G r ch p) hcur (by rw [a2aLaunch_prog_prod]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    refine ⟨?_, hnoIF addr⟩
    rcases hmem with hR | hW
    · cases hR
    · simp [prodResetSeg, mkGlobalSeg] at hW; rw [hW]; simp [AccessibleAt, Accessible, prodAgent, prodCta, Agent.rankOf, cntAddr]
  · subst hpc
    refine ⟨_, step.segment (seg := idleSeg (prodCta G r ch p)) hcur (by rw [a2aLaunch_prog_prod]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    rcases hmem with hR | hW
    · cases hR
    · simp [idleSeg, mkGlobalSeg] at hW

private theorem a2a_ready_step_exists {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as)
    (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) (pc : A2APC G)
    (hcur : c.pc (a2aAgent G r pid) = some (.ready pc)) :
    ∃ next, step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r pid)) next := by
  have hnoIF := a2aInv_no_inFlight inv
  cases pc with
  | prodStore | prodSetFlag | prodResetCnt | prodDone | a2aInit | a2aBarSetFlag | a2aBarWait | a2aK11Set _ | a2aK11Clear _ | a2aDone =>
    refine ⟨_, step.segment (seg := idleSeg (a2aCta G r pid)) hcur (by rw [a2aLaunch_prog_a2a]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    rcases hmem with hR | hW
    · cases hR
    · simp [idleSeg, mkGlobalSeg] at hW
  | a2aScatter ch =>
    refine ⟨_, step.segment (seg := a2aScatterSeg G r pid ch) hcur (by rw [a2aLaunch_prog_a2a]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    refine ⟨?_, hnoIF addr⟩
    rcases hmem with hR | hW
    · obtain ⟨_, _, _, _, _, rfl⟩ := hR; simp [AccessibleAt, Accessible, a2aAgent, a2aCta, Agent.rankOf, gemmAddr]
    · change (decodeA2ASymm G r ch pid addr).isSome = true at hW
      cases hd : decodeA2ASymm G r ch pid addr with
      | none => simp [hd] at hW
      | some u => rw [(decodeA2ASymm_eq_some_iff.mp hd).1]; simp [AccessibleAt, Accessible, a2aLaunch, a2aIsSymm, symmBufAddr]
  | a2aHostSum =>
    refine ⟨_, step.segment (seg := a2aHostSumSeg G r pid) hcur (by rw [a2aLaunch_prog_a2a]; rfl) rfl ?_ rfl⟩
    intro addr hmem
    refine ⟨?_, hnoIF addr⟩
    rcases hmem with hR | hW
    · obtain ⟨_, _, _, _, rfl⟩ := hR; simp [AccessibleAt, Accessible, a2aLaunch, a2aIsSymm, symmBufAddr]
    · change (decodeA2AOut G r addr).isSome = true at hW
      cases hd : decodeA2AOut G r addr with
      | none => simp [hd] at hW
      | some u => rw [decodeA2AOut_eq_some_iff.mp hd]; simp [AccessibleAt, Accessible, a2aAgent, a2aCta, Agent.rankOf, outAddr]

/-- No reachable configuration of `a2aLaunch` faults. -/
theorem a2aGeom_no_fault (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) :
    ∀ sched c, Run (a2aLaunch G persist reach w vals) ((a2aLaunch G persist reach w vals).initial s₀) sched c →
      ¬ Fault (a2aLaunch G persist reach w vals) c := by
  intro sched c hrun hfault
  obtain ⟨ps, as, inv⟩ := a2aInv_run hclr hrun
  rcases hfault with ⟨a, cur, hcur, hnostep, hbad⟩ | ⟨o, ho, _⟩
  · cases hw : a2aWho? G a with
    | none => rw [inv.otherNone a hw] at hcur; cases hcur
    | some who =>
      have ha := eq_of_a2aWho? hw; subst ha
      cases who with
      | prod r ch p => exact hnostep (a2a_prod_step_exists inv r ch p hcur)
      | a2a r pid =>
        dsimp only [A2AWho.agent] at hcur hnostep hbad
        cases cur with
        | ready pc => exact hnostep (a2a_ready_step_exists inv r pid pc hcur)
        | waiting h t cont =>
          have hnoIF := a2aInv_no_inFlight inv
          have hnoPF := a2aInv_no_pendingFence inv
          have hpc := inv.a2aPC r pid; rw [hcur] at hpc
          rcases a2aCursorAt_waiting_cases hpc.symm with
            ⟨ch, _, rfl, rfl, rfl⟩ | ⟨_, rfl, rfl, rfl⟩ | ⟨_, rfl, rfl, rfl⟩ |
            ⟨_, rfl, rfl, rfl⟩ | ⟨q, _, rfl, rfl, rfl⟩ | ⟨q, _, rfl, rfl, rfl⟩
          · -- a2aWaitFlagEm
            have hfl_val : c.mem.cell (G.flagAddr r ch) = .of .nat 0 ∨ c.mem.cell (G.flagAddr r ch) = .of .nat 1 := by
              rcases inv.prodState r ch with ⟨_, _, _, hm, _⟩ | ⟨_, pL, _, _, _, hm, _⟩
              · exact Or.inl hm
              · split at hm <;> [exact Or.inr hm; exact Or.inl hm]
            rcases hfl_val with h0 | h1
            · apply hbad; refine ⟨by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl, ?_⟩
              exact ⟨[], a2aWaitFlagEm G r pid ch, [], c.toMachine, [], rfl, FireGroup.nil _,
                (fun _ q _ hq => by simp [a2aWaitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aWaitFlagEm, a2aAgent, a2aCta, Agent.rankOf, flagAddr]),
                (fun _ q _ _ => hnoIF q),
                Or.inr ⟨.word (G.flagAddr r ch), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl, by simp [Machine.count?, h0], by simp [Cmp.holds]⟩⟩
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [a2aWaitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aWaitFlagEm, a2aAgent, a2aCta, Agent.rankOf, flagAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, h1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
          · -- a2aBarAddEm
            have hmc : ∃ old, c.count? (a2aLaunch G persist reach w vals).initialCount (.word (a2aBarCntAddr G r)) = some old := by
              rcases inv.barState r with ⟨_, _, hm, _⟩ | ⟨_, _, _, hm, _⟩ <;>
                exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
            obtain ⟨old, hold⟩ := hmc
            exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
              (FireGroup.cons (fun _ q _ hq => by simp [a2aBarAddEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aBarAddEm, a2aAgent, a2aCta, Agent.rankOf, a2aBarCntAddr])
                (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ old (fun _ => hold)) (FireGroup.nil _))⟩
          · -- a2aBarSetEm
            exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
              (FireGroup.cons (fun _ q _ hq => by simp [a2aBarSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aBarSetEm, a2aAgent, a2aCta, Agent.rankOf, a2aBarFlagAddr])
                (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))⟩
          · -- a2aBarWaitEm
            have hfl_val : c.mem.cell (a2aBarFlagAddr G r) = .of .nat 0 ∨ c.mem.cell (a2aBarFlagAddr G r) = .of .nat 1 := by
              rcases inv.barState r with ⟨_, _, _, hm, _⟩ | ⟨_, _, _, _, _, (⟨_, hm, _⟩ | ⟨_, hm, _⟩)⟩
              · exact Or.inl hm
              · exact Or.inl hm
              · exact Or.inr hm
            rcases hfl_val with h0 | h1
            · apply hbad; refine ⟨by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl, ?_⟩
              exact ⟨[], a2aBarWaitEm G r pid, [], c.toMachine, [], rfl, FireGroup.nil _,
                (fun _ q _ hq => by simp [a2aBarWaitEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aBarWaitEm, a2aAgent, a2aCta, Agent.rankOf, a2aBarFlagAddr]),
                (fun _ q _ _ => hnoIF q),
                Or.inr ⟨.word (a2aBarFlagAddr G r), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl, by simp [Machine.count?, h0], by simp [Cmp.holds]⟩⟩
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [a2aBarWaitEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aBarWaitEm, a2aAgent, a2aCta, Agent.rankOf, a2aBarFlagAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, h1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
          · -- k11Set CAS
            have hk_val : c.mem.cell (G.k11Addr q r) = .of .nat 0 ∨ c.mem.cell (G.k11Addr q r) = .of .nat 1 := by
              obtain ⟨_, hm, _⟩ := inv.k11State q r; split at hm <;> [exact Or.inr hm; exact Or.inl hm]
            rcases hk_val with h0 | h1
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> rfl)
                (FireGroup.cons (fun _ p _ hp => by simp [k11SetHead, Event.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, a2aLaunch, a2aIsSymm, k11Addr])
                  (fun _ p _ _ => hnoIF p) (hnoPF _) (Fire.wait _ _ _ _ _ 0 (by simp [Machine.count?, h0]) (by simp [Cmp.holds]))
                  (FireGroup.cons (fun _ p _ hp => by simp [k11SetTail, Event.accesses, Bump.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, a2aLaunch, a2aIsSymm, k11Addr])
                    (fun _ p _ _ => by
                      rintro ⟨tr, hpos, hdst⟩
                      have htr : ({ mem := c.mem, history := c.history ++ [Occurrence.issued (a2aAgent G r pid) (k11SetHead G r pid q)], pending := c.pending } : Machine).trace =
                          c.trace ++ [(a2aAgent G r pid, (k11SetHead G r pid q).event)] := by
                        simp [Machine.trace, List.filterMap_append, Occurrence.event?, k11SetHead]
                      have hpend : tr.pending (c.trace ++ [(a2aAgent G r pid, (k11SetHead G r pid q).event)]) = tr.pending c.trace := by
                        simp [Transfer.pending, List.countP_append, k11SetHead]
                      rw [htr, hpend] at hpos; exact hnoIF p ⟨tr, hpos, hdst⟩)
                    (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [inv.noPending] at ho; cases ho))
                    (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _)))⟩
            · apply hbad; refine ⟨by intro x hx; simp at hx; rcases hx with rfl | rfl <;> rfl, ?_⟩
              exact ⟨[], k11SetHead G r pid q, [k11SetTail G r pid q], c.toMachine, [], rfl, FireGroup.nil _,
                (fun _ p _ hp => by simp [k11SetHead, Event.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, a2aLaunch, a2aIsSymm, k11Addr]),
                (fun _ p _ _ => hnoIF p),
                Or.inr ⟨.word (G.k11Addr q r), .eq, 0, .atomic .sys .relaxed, 1, rfl, rfl, by simp [Machine.count?, h1], by simp [Cmp.holds]⟩⟩
          · -- k11Clear CAS
            have hk_val : c.mem.cell (G.k11Addr r q) = .of .nat 0 ∨ c.mem.cell (G.k11Addr r q) = .of .nat 1 := by
              obtain ⟨_, hm, _⟩ := inv.k11State r q; split at hm <;> [exact Or.inr hm; exact Or.inl hm]
            rcases hk_val with h0 | h1
            · apply hbad; refine ⟨by intro x hx; simp at hx; rcases hx with rfl | rfl <;> rfl, ?_⟩
              exact ⟨[], k11ClrHead G r pid q, [k11ClrTail G r pid q], c.toMachine, [], rfl, FireGroup.nil _,
                (fun _ p _ hp => by simp [k11ClrHead, Event.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, a2aLaunch, a2aIsSymm, k11Addr]),
                (fun _ p _ _ => hnoIF p),
                Or.inr ⟨.word (G.k11Addr r q), .eq, 1, .atomic .sys .acquire, 0, rfl, rfl, by simp [Machine.count?, h0], by simp [Cmp.holds]⟩⟩
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp at hx; rcases hx with rfl | rfl <;> rfl)
                (FireGroup.cons (fun _ p _ hp => by simp [k11ClrHead, Event.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, a2aLaunch, a2aIsSymm, k11Addr])
                  (fun _ p _ _ => hnoIF p) (hnoPF _) (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, h1]) (by simp [Cmp.holds]))
                  (FireGroup.cons (fun _ p _ hp => by simp [k11ClrTail, Event.accesses, Bump.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, a2aLaunch, a2aIsSymm, k11Addr])
                    (fun _ p _ _ => by
                      rintro ⟨tr, hpos, hdst⟩
                      have htr : ({ mem := c.mem, history := c.history ++ [Occurrence.issued (a2aAgent G r pid) (k11ClrHead G r pid q)], pending := c.pending } : Machine).trace =
                          c.trace ++ [(a2aAgent G r pid, (k11ClrHead G r pid q).event)] := by
                        simp [Machine.trace, List.filterMap_append, Occurrence.event?, k11ClrHead]
                      have hpend : tr.pending (c.trace ++ [(a2aAgent G r pid, (k11ClrHead G r pid q).event)]) = tr.pending c.trace := by
                        simp [Transfer.pending, List.countP_append, k11ClrHead]
                      rw [htr, hpend] at hpos; exact hnoIF p ⟨tr, hpos, hdst⟩)
                    (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [inv.noPending] at ho; cases ho))
                    (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _)))⟩
  · rw [inv.noPending] at ho; cases ho

/-- `a2aLaunch` is `Safe` at arbitrary `G : D4Geom`, both `persist`, and any `reach` (**zero** A21/A22). -/
theorem a2aGeom_safe (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) :
    Safe (a2aLaunch G persist reach w vals) s₀ :=
  ⟨a2aGeom_sound G persist reach w vals,
   a2aGeom_drf G persist reach w vals s₀ hclr,
   a2aGeom_no_fault G persist reach w vals s₀ hclr⟩

/-! ## Progress & Completion (`a2aGeom_can_complete`, `a2aGeom_completes`) -/

private theorem a2aProdCursorAt_min6_inj {G : D4Geom} {persist : Bool} {r ch p k1 k2}
    (h : a2aProdCursorAt G persist r ch p k1 = a2aProdCursorAt G persist r ch p k2) :
    min k1 6 = min k2 6 := by
  rcases k1 with _ | _ | _ | _ | _ | _ | _ <;>
    rcases k2 with _ | _ | _ | _ | _ | _ | _ <;>
    simp [a2aProdCursorAt, a2aCntRmwEm, a2aFlagSetEm] at h ⊢

private theorem a2aCursorAt_ne_none_of_lt {G : D4Geom} {r pid k} (hlt : k < a2aEndStage G) :
    a2aCursorAt G r pid k ≠ none := by
  intro h
  unfold a2aCursorAt at h
  split at h; · cases h
  split at h; · cases h
  split at h
  · dsimp only at h; split at h
    · cases h
    · split at h <;> cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h
  · dsimp only at h; split at h <;> cases h
  split at h
  · dsimp only at h; split at h <;> cases h
  split at h; · cases h
  split at h; · cases h
  rename_i h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10
  unfold a2aEndStage at hlt; unfold a2aDoneStage at h10; omega

private theorem a2aCursorAt_inj {G : D4Geom} {r pid k1 k2}
    (h1 : k1 ≤ a2aEndStage G) (h2 : k2 ≤ a2aEndStage G)
    (heq : a2aCursorAt G r pid k1 = a2aCursorAt G r pid k2) : k1 = k2 := by
  cases hc : a2aCursorAt G r pid k1 with
  | none =>
    have hk1 : k1 = a2aEndStage G := by
      by_contra hne; exact a2aCursorAt_ne_none_of_lt (by omega) hc
    have hk2 : k2 = a2aEndStage G := by
      by_contra hne; exact a2aCursorAt_ne_none_of_lt (by omega) (heq.symm.trans hc)
    exact hk1.trans hk2.symm
  | some cur =>
    cases cur with
    | ready pc =>
      rcases a2aCursorAt_ready_cases hc with
        ⟨rfl, rfl⟩ | ⟨ch1, rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨q1, rfl, rfl⟩ | ⟨q1, rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      rcases a2aCursorAt_ready_cases (heq.symm.trans hc) with
        ⟨h', hp⟩ | ⟨ch2, h', hp⟩ | ⟨h', hp⟩ | ⟨h', hp⟩ | ⟨q2, h', hp⟩ | ⟨q2, h', hp⟩ | ⟨h', hp⟩ | ⟨h', hp⟩ <;>
      try cases hp
      all_goals omega
    | waiting e es cont =>
      rcases a2aCursorAt_waiting_cases hc with
        ⟨ch1, rfl, rfl, rfl, _⟩ | ⟨rfl, rfl, rfl, _⟩ | ⟨rfl, rfl, rfl, _⟩ | ⟨rfl, rfl, rfl, _⟩ | ⟨q1, rfl, rfl, rfl, _⟩ | ⟨q1, rfl, rfl, rfl, _⟩ <;>
      rcases a2aCursorAt_waiting_cases (heq.symm.trans hc) with
        ⟨ch2, h', he, _, _⟩ | ⟨h', he, _, _⟩ | ⟨h', he, _, _⟩ | ⟨h', he, _, _⟩ | ⟨q2, h', he, _, _⟩ | ⟨q2, h', he, _, _⟩ <;>
      try simp [a2aWaitFlagEm, a2aBarAddEm, a2aBarSetEm, a2aBarWaitEm, k11SetHead, k11ClrHead] at he
      · obtain ⟨_, rfl⟩ := G.flagAddr_inj he; omega
      · have := congrArg Addr.region he; simp [flagAddr, a2aBarFlagAddr] at this
      · omega
      · omega
      · have := congrArg Addr.region he; simp [a2aBarFlagAddr, flagAddr] at this
      · omega
      · obtain ⟨rfl, _⟩ := G.k11Addr_inj he; omega
      · obtain ⟨_, rfl⟩ := G.k11Addr_inj he; omega

private def a2aMeasure (G : D4Geom)
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (as : Fin G.numRanks → Fin G.numA2ACtas → Nat) : Nat :=
  (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ p : Fin G.numProdPerChunk, (6 - min (ps r ch p) 6)) +
  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, (a2aEndStage G - as r pid))

private theorem a2aProd_pc_none_of_ge6 {G : D4Geom} {persist : Bool} {r ch p k} (h : 6 ≤ k) :
    a2aProdCursorAt G persist r ch p k = none := by
  rcases k with _ | _ | _ | _ | _ | _ | _ <;> [omega; omega; omega; omega; omega; omega; rfl]

private theorem a2a_complete_of_all_terminal {G : D4Geom} {persist : Bool} {vals s₀ c ps as}
    (inv : A2AInvAt G persist vals s₀ c ps as)
    (hp : ∀ r ch p, 6 ≤ ps r ch p) (ha : ∀ r pid, as r pid = a2aEndStage G) :
    Complete c := by
  refine ⟨fun a => ?_, fun o ho => by rw [inv.noPending] at ho; cases ho⟩
  cases hw : a2aWho? G a with
  | none => exact inv.otherNone a hw
  | some who =>
    have heq := eq_of_a2aWho? hw; subst heq
    cases who with
    | prod r ch p =>
      dsimp only [A2AWho.agent]; rw [inv.prodPC r ch p]; exact a2aProd_pc_none_of_ge6 (hp r ch p)
    | a2a r pid =>
      dsimp only [A2AWho.agent]; rw [inv.a2aPC r pid, ha r pid]; exact a2aCursorAt_none G r pid

private theorem a2aMeasure_strict_prod {G : D4Geom} {ps ps' as as'}
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk}
    (hotherP : ∀ r ch p, (r, ch, p) ≠ (r₀, ch₀, p₀) → min (ps' r ch p) 6 = min (ps r ch p) 6)
    (hotherA : ∀ r pid, as' r pid = as r pid)
    (hlt : min (ps r₀ ch₀ p₀) 6 < min (ps' r₀ ch₀ p₀) 6) :
    a2aMeasure G ps' as' < a2aMeasure G ps as := by
  unfold a2aMeasure
  have heqA : (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, (a2aEndStage G - as' r pid)) =
      ∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, (a2aEndStage G - as r pid) :=
    Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun pid _ => by rw [hotherA r pid]
  have hltP : (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ p : Fin G.numProdPerChunk, (6 - min (ps' r ch p) 6)) <
      ∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ p : Fin G.numProdPerChunk, (6 - min (ps r ch p) 6) := by
    apply Finset.sum_lt_sum
    · intro r _; apply Finset.sum_le_sum; intro ch _; apply Finset.sum_le_sum; intro p _
      by_cases he : (r, ch, p) = (r₀, ch₀, p₀)
      · obtain ⟨rfl, rfl, rfl⟩ := Prod.mk.inj he; omega
      · rw [hotherP r ch p he]
    · refine ⟨r₀, Finset.mem_univ _, ?_⟩
      apply Finset.sum_lt_sum
      · intro ch _; apply Finset.sum_le_sum; intro p _
        by_cases he : (r₀, ch, p) = (r₀, ch₀, p₀)
        · obtain ⟨_, rfl, rfl⟩ := Prod.mk.inj he; omega
        · rw [hotherP r₀ ch p he]
      · refine ⟨ch₀, Finset.mem_univ _, ?_⟩
        apply Finset.sum_lt_sum
        · intro p _
          by_cases he : (r₀, ch₀, p) = (r₀, ch₀, p₀)
          · obtain ⟨_, _, rfl⟩ := Prod.mk.inj he; omega
          · rw [hotherP r₀ ch₀ p he]
        · exact ⟨p₀, Finset.mem_univ _, by omega⟩
  omega

private theorem a2aMeasure_strict_a2a {G : D4Geom} {ps ps' as as'}
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numA2ACtas}
    (hotherP : ∀ r ch p, min (ps' r ch p) 6 = min (ps r ch p) 6)
    (hotherA : ∀ r pid, (r, pid) ≠ (r₀, pid₀) → as' r pid = as r pid)
    (hbd' : as' r₀ pid₀ ≤ a2aEndStage G)
    (hlt : as r₀ pid₀ < as' r₀ pid₀) :
    a2aMeasure G ps' as' < a2aMeasure G ps as := by
  unfold a2aMeasure
  have heqP : (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ p : Fin G.numProdPerChunk, (6 - min (ps' r ch p) 6)) =
      ∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ p : Fin G.numProdPerChunk, (6 - min (ps r ch p) 6) :=
    Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ => Finset.sum_congr rfl fun p _ => by rw [hotherP r ch p]
  have hltA : (∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, (a2aEndStage G - as' r pid)) <
      ∑ r : Fin G.numRanks, ∑ pid : Fin G.numA2ACtas, (a2aEndStage G - as r pid) := by
    apply Finset.sum_lt_sum
    · intro r _; apply Finset.sum_le_sum; intro pid _
      by_cases he : (r, pid) = (r₀, pid₀)
      · obtain ⟨rfl, rfl⟩ := Prod.mk.inj he; omega
      · rw [hotherA r pid he]
    · refine ⟨r₀, Finset.mem_univ _, ?_⟩
      apply Finset.sum_lt_sum
      · intro pid _
        by_cases he : (r₀, pid) = (r₀, pid₀)
        · obtain ⟨_, rfl⟩ := Prod.mk.inj he; omega
        · rw [hotherA r₀ pid he]
      · exact ⟨pid₀, Finset.mem_univ _, by omega⟩
  omega

private theorem a2a_progress_one_step {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals s₀ c ps as} (inv : A2AInvAt G persist vals s₀ c ps as) (hnd : ¬ Complete c) :
    ∃ ch c' ps' as', step (a2aLaunch G persist reach w vals) c ch c' ∧
      A2AInvAt G persist vals s₀ c' ps' as' ∧ a2aMeasure G ps' as' < a2aMeasure G ps as := by
  have hnoIF := a2aInv_no_inFlight inv
  have hnoPF := a2aInv_no_pendingFence inv
  have finishProd : ∀ (r₀ : Fin G.numRanks) (ch₀ : Fin G.nChunks) (p₀ : Fin G.numProdPerChunk)
      (ch : Choice) (c' : Config (A2APC G)) (vNew : Nat),
      step (a2aLaunch G persist reach w vals) c ch c' →
      min (ps r₀ ch₀ p₀) 6 < min vNew 6 →
      c'.pc (prodAgent G r₀ ch₀ p₀) = a2aProdCursorAt G persist r₀ ch₀ p₀ vNew →
      (∀ a, a ≠ prodAgent G r₀ ch₀ p₀ → c'.pc a = c.pc a) →
      ∃ ch c' ps' as', step (a2aLaunch G persist reach w vals) c ch c' ∧
        A2AInvAt G persist vals s₀ c' ps' as' ∧ a2aMeasure G ps' as' < a2aMeasure G ps as := by
    intro r₀ ch₀ p₀ ch c' vNew stp hlt hself hoth
    obtain ⟨ps', as', inv'⟩ := a2aInv_step ⟨ps, as, inv⟩ stp
    refine ⟨ch, c', ps', as', stp, inv', a2aMeasure_strict_prod (r₀ := r₀) (ch₀ := ch₀) (p₀ := p₀) ?_ ?_ ?_⟩
    · intro r ch' p hne
      have hne_ag : prodAgent G r ch' p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
        obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; exact hne rfl
      have hcur : a2aProdCursorAt G persist r ch' p (ps' r ch' p) = a2aProdCursorAt G persist r ch' p (ps r ch' p) := by
        rw [← inv'.prodPC, hoth _ hne_ag, inv.prodPC]
      exact a2aProdCursorAt_min6_inj hcur
    · intro r pid
      have hcur : a2aCursorAt G r pid (as' r pid) = a2aCursorAt G r pid (as r pid) := by
        rw [← inv'.a2aPC, hoth _ (prodAgent_ne_a2aAgent r₀ ch₀ p₀ r pid).symm, inv.a2aPC]
      exact a2aCursorAt_inj (inv'.asBound r pid) (inv.asBound r pid) hcur
    · have hcur : a2aProdCursorAt G persist r₀ ch₀ p₀ (ps' r₀ ch₀ p₀) = a2aProdCursorAt G persist r₀ ch₀ p₀ vNew := by
        rw [← inv'.prodPC, hself]
      rw [a2aProdCursorAt_min6_inj hcur]; exact hlt
  have finishA2A : ∀ (r₀ : Fin G.numRanks) (pid₀ : Fin G.numA2ACtas)
      (ch : Choice) (c' : Config (A2APC G)) (vNew : Nat),
      step (a2aLaunch G persist reach w vals) c ch c' →
      as r₀ pid₀ < vNew → vNew ≤ a2aEndStage G →
      c'.pc (a2aAgent G r₀ pid₀) = a2aCursorAt G r₀ pid₀ vNew →
      (∀ a, a ≠ a2aAgent G r₀ pid₀ → c'.pc a = c.pc a) →
      ∃ ch c' ps' as', step (a2aLaunch G persist reach w vals) c ch c' ∧
        A2AInvAt G persist vals s₀ c' ps' as' ∧ a2aMeasure G ps' as' < a2aMeasure G ps as := by
    intro r₀ pid₀ ch c' vNew stp hlt hle hself hoth
    obtain ⟨ps', as', inv'⟩ := a2aInv_step ⟨ps, as, inv⟩ stp
    refine ⟨ch, c', ps', as', stp, inv', a2aMeasure_strict_a2a (r₀ := r₀) (pid₀ := pid₀) ?_ ?_ (inv'.asBound r₀ pid₀) ?_⟩
    · intro r ch' p
      have hcur : a2aProdCursorAt G persist r ch' p (ps' r ch' p) = a2aProdCursorAt G persist r ch' p (ps r ch' p) := by
        rw [← inv'.prodPC, hoth _ (prodAgent_ne_a2aAgent r ch' p r₀ pid₀), inv.prodPC]
      exact a2aProdCursorAt_min6_inj hcur
    · intro r pid hne
      have hne_ag : a2aAgent G r pid ≠ a2aAgent G r₀ pid₀ := fun h => by
        obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; exact hne rfl
      have hcur : a2aCursorAt G r pid (as' r pid) = a2aCursorAt G r pid (as r pid) := by
        rw [← inv'.a2aPC, hoth _ hne_ag, inv.a2aPC]
      exact a2aCursorAt_inj (inv'.asBound r pid) (inv.asBound r pid) hcur
    · have hcur : a2aCursorAt G r₀ pid₀ (as' r₀ pid₀) = a2aCursorAt G r₀ pid₀ vNew := by
        rw [← inv'.a2aPC, hself]
      rw [a2aCursorAt_inj (inv'.asBound r₀ pid₀) hle hcur]; exact hlt
  -- Phase 1: Any producer not yet done (ps r₀ ch₀ p₀ < 6) can step unconditionally!
  by_cases hProd : ∃ r₀ ch₀ p₀, ps r₀ ch₀ p₀ < 6
  · obtain ⟨r₀, ch₀, p₀, hlt6⟩ := hProd
    have hpc := inv.prodPC r₀ ch₀ p₀
    rcases hval : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _
    · rw [hval] at hpc
      have stp : step (a2aLaunch G persist reach w vals) c (.agent (prodAgent G r₀ ch₀ p₀)) _ :=
        step.segment (seg := prodStoreSeg G vals r₀ ch₀ p₀) hpc (by rw [a2aLaunch_prog_prod]; rfl) rfl
          (fun p hp => ⟨by
            rcases hp with hp | hp; · cases hp
            change (decodeGemm G r₀ ch₀ p₀ p).isSome = true at hp
            cases hd : decodeGemm G r₀ ch₀ p₀ p with
            | none => simp [hd] at hp
            | some u => rw [(decodeGemm_eq_some_iff.mp hd).1]; simp [AccessibleAt, Accessible, gemmAddr, prodAgent, prodCta, Agent.rankOf],
            hnoIF p⟩) rfl
      exact finishProd r₀ ch₀ p₀ _ _ 1 stp (by omega)
        (by simp [Function.update_self, a2aLaunch_prog_prod, a2aProdProg, Next.cursor, a2aProdCursorAt])
        (fun a hne => by simp [Function.update_of_ne hne])
    · rw [hval] at hpc
      rcases inv.prodState r₀ ch₀ with ⟨_, _, hmc, _⟩ | ⟨hdone, _⟩
      · let old := (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ p).card
        have fg : FireGroup (a2aLaunch G persist reach w vals) (prodAgent G r₀ ch₀ p₀) c.toMachine [a2aCntRmwEm G r₀ ch₀ p₀] _ _ :=
          .cons (fun _ q _ hq => by simp [a2aCntRmwEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aCntRmwEm, prodAgent, prodCta, Agent.rankOf, cntAddr])
            (fun _ p _ _ => hnoIF p) (hnoPF _)
            (Fire.bump _ _ old (fun _ => by change (c.mem.cell _).readAs .nat = some _; rw [hmc]; exact MemCell.readAs_of_same .nat _)) (.nil _)
        have stp := step.fire hpc (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rfl) fg
        by_cases hl : old + 1 = G.numProdPerChunk
        · exact finishProd r₀ ch₀ p₀ _ _ 2 stp (by omega)
            (by simp [Function.update_self, MemCell.of, a2aProdCntCont, hl, a2aProdCursorAt])
            (fun a hne => by simp [Function.update_of_ne hne])
        · exact finishProd r₀ ch₀ p₀ _ _ 5 stp (by omega)
            (by simp [Function.update_self, MemCell.of, a2aProdCntCont, hl, a2aProdCursorAt])
            (fun a hne => by simp [Function.update_of_ne hne])
      · have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ p).card = Fintype.card (Fin G.numProdPerChunk) := by simpa using hdone
        have hm : p₀ ∈ Finset.univ.filter (fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch₀ p) := by rw [Finset.eq_univ_of_card _ hcard]; exact Finset.mem_univ p₀
        have := (Finset.mem_filter.mp hm).2; omega
    · rw [hval] at hpc
      have stp : step (a2aLaunch G persist reach w vals) c (.agent (prodAgent G r₀ ch₀ p₀)) _ :=
        step.segment (seg := idleSeg (prodCta G r₀ ch₀ p₀)) hpc (by rw [a2aLaunch_prog_prod]; rfl) rfl
          (fun p hp => by rcases hp with hp | hp; exact hp.elim; simp [idleSeg, mkGlobalSeg] at hp) rfl
      exact finishProd r₀ ch₀ p₀ _ _ 3 stp (by omega)
        (by simp [Function.update_self, a2aLaunch_prog_prod, a2aProdProg, Next.cursor, a2aProdCursorAt])
        (fun a hne => by simp [Function.update_of_ne hne])
    · rw [hval] at hpc
      have fg : FireGroup (a2aLaunch G persist reach w vals) (prodAgent G r₀ ch₀ p₀) c.toMachine [a2aFlagSetEm G persist r₀ ch₀ p₀] _ _ :=
        .cons (fun _ q _ hq => by simp [a2aFlagSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aFlagSetEm, prodAgent, prodCta, Agent.rankOf, flagAddr])
          (fun _ p _ _ => hnoIF p) (hnoPF _)
          (Fire.bump _ _ 0 (fun h => by cases h)) (.nil _)
      have stp := step.fire hpc (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rfl) fg
      exact finishProd r₀ ch₀ p₀ _ _ 4 stp (by omega)
        (by simp [Function.update_self, a2aProdCursorAt])
        (fun a hne => by simp [Function.update_of_ne hne])
    · rw [hval] at hpc
      have stp : step (a2aLaunch G persist reach w vals) c (.agent (prodAgent G r₀ ch₀ p₀)) _ :=
        step.segment (seg := prodResetSeg G r₀ ch₀ p₀) hpc (by rw [a2aLaunch_prog_prod]; rfl) rfl
          (fun p hp => ⟨by
            rcases hp with hp | hp; · cases hp
            simp [prodResetSeg, mkGlobalSeg] at hp; subst hp
            simp [AccessibleAt, Accessible, cntAddr, prodAgent, prodCta, Agent.rankOf], hnoIF p⟩) rfl
      exact finishProd r₀ ch₀ p₀ _ _ 7 stp (by omega)
        (by simp [Function.update_self, a2aLaunch_prog_prod, a2aProdProg, Next.cursor, a2aProdCursorAt])
        (fun a hne => by simp [Function.update_of_ne hne])
    · rw [hval] at hpc
      have stp : step (a2aLaunch G persist reach w vals) c (.agent (prodAgent G r₀ ch₀ p₀)) _ :=
        step.segment (seg := idleSeg (prodCta G r₀ ch₀ p₀)) hpc (by rw [a2aLaunch_prog_prod]; rfl) rfl
          (fun p hp => by rcases hp with hp | hp; exact hp.elim; simp [idleSeg, mkGlobalSeg] at hp) rfl
      exact finishProd r₀ ch₀ p₀ _ _ 6 stp (by omega)
        (by simp [Function.update_self, a2aLaunch_prog_prod, a2aProdProg, Next.cursor, a2aProdCursorAt])
        (fun a hne => by simp [Function.update_of_ne hne])
    · omega
  -- All producers done (ps ≥ 6) ⇒ every flagAddr r ch = 1!
  have hProdDone : ∀ r ch p, 6 ≤ ps r ch p := fun r ch p => by
    by_contra hlt; exact hProd ⟨r, ch, p, by omega⟩
  have hFlagOne : ∀ r ch, c.mem.cell (G.flagAddr r ch) = .of .nat 1 := fun r ch => by
    rcases inv.prodState r ch with ⟨hdone, _, _, _, _, _⟩ | ⟨_, pL, hpl, _, _, hmf, _⟩
    · have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card = G.numProdPerChunk := by
        have : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) = Finset.univ := by
          ext p; simp [show 2 ≤ ps r ch p by have := hProdDone r ch p; omega]
        rw [this, Finset.card_univ, Fintype.card_fin]
      omega
    · have hp6 := hProdDone r ch pL
      have h7 : ps r ch pL = 7 := by omega
      simp [h7] at hmf; exact hmf
  -- Phase 2: Any A2A CTA with as r₀ pid₀ < a2aBarThresh G + 2 can step!
  by_cases hBarPhase : ∃ r₀ pid₀, as r₀ pid₀ < a2aBarThresh G + 2
  · obtain ⟨r₀, pid₀, hltB⟩ := hBarPhase
    have hpc := inv.a2aPC r₀ pid₀
    have hne_none := a2aCursorAt_ne_none_of_lt (G := G) (r := r₀) (pid := pid₀) (k := as r₀ pid₀) (by unfold a2aEndStage a2aHostSumStage; omega)
    cases hcur : a2aCursorAt G r₀ pid₀ (as r₀ pid₀) with
    | none => exact (hne_none hcur).elim
    | some cur =>
      rw [hcur] at hpc
      cases cur with
      | ready pc =>
        rcases a2aCursorAt_ready_cases hcur with
          ⟨has0, rfl⟩ | ⟨ch₀, has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨q₀, has0, rfl⟩ | ⟨q₀, has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨has0, rfl⟩
        · have stp : step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r₀ pid₀)) _ :=
            step.segment (seg := idleSeg (a2aCta G r₀ pid₀)) hpc (by rw [a2aLaunch_prog_a2a]; rfl) rfl
              (fun p hp => by rcases hp with hp | hp; exact hp.elim; simp [idleSeg, mkGlobalSeg] at hp) rfl
          exact finishA2A r₀ pid₀ _ _ 1 stp (by omega) (by unfold a2aEndStage a2aHostSumStage a2aBarThresh; omega)
            (by simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor, a2aCursorAt])
            (fun a hne => by simp [Function.update_of_ne hne])
        · have stp : step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r₀ pid₀)) _ :=
            step.segment (seg := a2aScatterSeg G r₀ pid₀ ch₀) hpc (by rw [a2aLaunch_prog_a2a]; rfl) rfl
              (fun p hp => ⟨by
                rcases hp with hp | hp
                · obtain ⟨_, _, _, _, _, rfl⟩ := hp; simp [AccessibleAt, Accessible, gemmAddr, a2aAgent, a2aCta, Agent.rankOf]
                · change (decodeA2ASymm G r₀ ch₀ pid₀ p).isSome = true at hp
                  cases hd : decodeA2ASymm G r₀ ch₀ pid₀ p with
                  | none => simp [hd] at hp
                  | some u => rw [(decodeA2ASymm_eq_some_iff.mp hd).1]; simp [AccessibleAt, Accessible, symmBufAddr, a2aLaunch, a2aIsSymm],
                hnoIF p⟩) rfl
          exact finishA2A r₀ pid₀ _ _ (2 * ch₀.val + 3) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage a2aBarThresh; have := ch₀.isLt; omega)
            (by simp only [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg]; rw [a2aCursorAt_afterScatter]; split <;> rfl)
            (fun a hne => by simp [Function.update_of_ne hne])
        · have stp : step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r₀ pid₀)) _ :=
            step.segment (seg := idleSeg (a2aCta G r₀ pid₀)) hpc (by rw [a2aLaunch_prog_a2a]; rfl) rfl
              (fun p hp => by rcases hp with hp | hp; exact hp.elim; simp [idleSeg, mkGlobalSeg] at hp) rfl
          exact finishA2A r₀ pid₀ _ _ (a2aBarThresh G + 1) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage; omega)
            (by rw [a2aCursorAt_barSetW]; simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
        · omega
        · omega
        · omega
        · unfold a2aHostSumStage at has0; omega
        · unfold a2aDoneStage a2aHostSumStage at has0; omega
      | waiting e es cont =>
        rcases a2aCursorAt_waiting_cases hcur with
          ⟨ch₀, has0, rfl, rfl, rfl⟩ | ⟨has0, rfl, rfl, rfl⟩ | ⟨has0, rfl, rfl, rfl⟩ |
          ⟨has0, rfl, rfl, rfl⟩ | ⟨q₀, has0, rfl, rfl, rfl⟩ | ⟨q₀, has0, rfl, rfl, rfl⟩
        · have fg : FireGroup (a2aLaunch G persist reach w vals) (a2aAgent G r₀ pid₀) c.toMachine [a2aWaitFlagEm G r₀ pid₀ ch₀] _ _ :=
            .cons (fun _ q _ hq => by simp [a2aWaitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aWaitFlagEm, flagAddr, a2aAgent, a2aCta, Agent.rankOf])
              (fun _ p _ _ => hnoIF p) (hnoPF _)
              (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hFlagOne r₀ ch₀]) (by simp [Cmp.holds])) (.nil _)
          have stp := step.fire hpc (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rfl) fg
          exact finishA2A r₀ pid₀ _ _ (2 * ch₀.val + 2) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage a2aBarThresh; have := ch₀.isLt; omega)
            (by simp only [Function.update_self]; exact (a2aCursorAt_scatter G r₀ pid₀ ch₀).symm)
            (fun a hne => by simp [Function.update_of_ne hne])
        · rcases inv.barState r₀ with ⟨_, _, hmc, _⟩ | ⟨hdone, _⟩
          · let old := (Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r₀ pid).card
            have fg : FireGroup (a2aLaunch G persist reach w vals) (a2aAgent G r₀ pid₀) c.toMachine [a2aBarAddEm G r₀ pid₀] _ _ :=
              .cons (fun _ q _ hq => by simp [a2aBarAddEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aBarAddEm, a2aBarCntAddr, a2aAgent, a2aCta, Agent.rankOf])
                (fun _ p _ _ => hnoIF p) (hnoPF _)
                (Fire.bump _ _ old (fun _ => by change (c.mem.cell _).readAs .nat = some _; rw [hmc]; exact MemCell.readAs_of_same .nat _)) (.nil _)
            have stp := step.fire hpc (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rfl) fg
            by_cases hl : old + 1 = G.numA2ACtas
            · exact finishA2A r₀ pid₀ _ _ (a2aBarThresh G) stp (by unfold a2aBarThresh; omega)
                (by unfold a2aEndStage a2aHostSumStage; omega)
                (by simp only [Function.update_self, MemCell.of, a2aBarAddCont, beq_iff_eq, hl, ↓reduceIte]; exact (a2aCursorAt_barSet G r₀ pid₀).symm)
                (fun a hne => by simp [Function.update_of_ne hne])
            · by_cases hz : pid₀.val = 0
              · exact finishA2A r₀ pid₀ _ _ (a2aBarThresh G + 2) stp (by unfold a2aBarThresh; omega)
                  (by unfold a2aEndStage a2aHostSumStage; omega)
                  (by simp only [Function.update_self, MemCell.of, a2aBarAddCont, beq_iff_eq, hl, hz, ↓reduceIte]; exact (a2aCursorAt_barWait G r₀ pid₀).symm)
                  (fun a hne => by simp [Function.update_of_ne hne])
              · exact finishA2A r₀ pid₀ _ _ (a2aDoneStage G) stp (by unfold a2aDoneStage a2aHostSumStage a2aBarThresh; omega)
                  (by unfold a2aEndStage a2aDoneStage; omega)
                  (by simp only [Function.update_self, MemCell.of, a2aBarAddCont, beq_iff_eq, hl, hz, ↓reduceIte]; exact (a2aCursorAt_done G r₀ pid₀).symm)
                  (fun a hne => by simp [Function.update_of_ne hne])
          · have hcard : (Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r₀ pid).card = Fintype.card (Fin G.numA2ACtas) := by simpa using hdone
            have hm : pid₀ ∈ Finset.univ.filter (fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r₀ pid) := by rw [Finset.eq_univ_of_card _ hcard]; exact Finset.mem_univ pid₀
            have := (Finset.mem_filter.mp hm).2; unfold a2aBarThresh at this; omega
        · have fg : FireGroup (a2aLaunch G persist reach w vals) (a2aAgent G r₀ pid₀) c.toMachine [a2aBarSetEm G r₀ pid₀] _ _ :=
            .cons (fun _ q _ hq => by simp [a2aBarSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aBarSetEm, a2aBarFlagAddr, a2aAgent, a2aCta, Agent.rankOf])
              (fun _ p _ _ => hnoIF p) (hnoPF _)
              (Fire.bump _ _ 0 (fun h => by cases h)) (.nil _)
          have stp := step.fire hpc (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rfl) fg
          by_cases hz : pid₀.val = 0
          · exact finishA2A r₀ pid₀ _ _ (a2aBarThresh G + 2) stp (by omega)
              (by unfold a2aEndStage a2aHostSumStage; omega)
              (by simp only [Function.update_self, beq_iff_eq, hz, ↓reduceIte]; exact (a2aCursorAt_barWait G r₀ pid₀).symm)
              (fun a hne => by simp [Function.update_of_ne hne])
          · exact finishA2A r₀ pid₀ _ _ (a2aDoneStage G) stp (by unfold a2aDoneStage a2aHostSumStage; omega)
              (by unfold a2aEndStage a2aDoneStage; omega)
              (by simp only [Function.update_self, beq_iff_eq, hz, ↓reduceIte]; exact (a2aCursorAt_done G r₀ pid₀).symm)
              (fun a hne => by simp [Function.update_of_ne hne])
        · omega
        · omega
        · omega
  -- All A2A CTAs have barThresh + 2 ≤ as r pid ⇒ every a2aBarFlagAddr r = 1!
  have hBarDone : ∀ r pid, a2aBarThresh G + 2 ≤ as r pid := fun r pid => by
    by_contra hlt; exact hBarPhase ⟨r, pid, by omega⟩
  have hBarFlagOne : ∀ r, c.mem.cell (a2aBarFlagAddr G r) = .of .nat 1 := fun r => by
    rcases inv.barState r with ⟨hdone, _, _, _, _⟩ | ⟨_, pidL, _, _, _, (⟨hlt2, _, _⟩ | ⟨_, hmf, _⟩)⟩
    · have hcard : (Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r pid).card = G.numA2ACtas := by
        have : (Finset.univ.filter fun pid : Fin G.numA2ACtas => a2aBarThresh G ≤ as r pid) = Finset.univ := by
          ext pid; simp [show a2aBarThresh G ≤ as r pid by have := hBarDone r pid; omega]
        rw [this, Finset.card_univ, Fintype.card_fin]
      omega
    · have := hBarDone r pidL; omega
    · exact hmf
  -- Phase 3: Any non-zero CTA at a2aDoneStage finishes!
  by_cases hDonePhase : ∃ r₀ pid₀, as r₀ pid₀ = a2aDoneStage G
  · obtain ⟨r₀, pid₀, hasD⟩ := hDonePhase
    have hpc := inv.a2aPC r₀ pid₀; rw [hasD, a2aCursorAt_done] at hpc
    have stp : step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r₀ pid₀)) _ :=
      step.segment (seg := idleSeg (a2aCta G r₀ pid₀)) hpc (by rw [a2aLaunch_prog_a2a]; rfl) rfl
        (fun p hp => by rcases hp with hp | hp; exact hp.elim; simp [idleSeg, mkGlobalSeg] at hp) rfl
    exact finishA2A r₀ pid₀ _ _ (a2aEndStage G) stp (by unfold a2aEndStage; unfold a2aDoneStage at hasD; omega) (le_refl _)
      (by simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor, a2aCursorAt_none])
      (fun a hne => by simp [Function.update_of_ne hne])
  -- Phase 4: Any CTA 0 with as r₀ 0 < a2aBarThresh G + 4 + 2 * G.numRanks (BarWait + K11Set)!
  by_cases hSetPhase : ∃ r₀, as r₀ ⟨0, G.hA2ACtas⟩ < a2aBarThresh G + 4 + 2 * G.numRanks
  · obtain ⟨r₀, hltS⟩ := hSetPhase
    have hpc := inv.a2aPC r₀ ⟨0, G.hA2ACtas⟩
    have hgeB := hBarDone r₀ ⟨0, G.hA2ACtas⟩
    have hne_none := a2aCursorAt_ne_none_of_lt (G := G) (r := r₀) (pid := ⟨0, G.hA2ACtas⟩) (k := as r₀ ⟨0, G.hA2ACtas⟩) (by unfold a2aEndStage a2aHostSumStage; omega)
    cases hcur : a2aCursorAt G r₀ ⟨0, G.hA2ACtas⟩ (as r₀ ⟨0, G.hA2ACtas⟩) with
    | none => exact (hne_none hcur).elim
    | some cur =>
      rw [hcur] at hpc
      cases cur with
      | ready pc =>
        rcases a2aCursorAt_ready_cases hcur with
          ⟨has0, rfl⟩ | ⟨ch₀, has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨q₀, has0, rfl⟩ | ⟨q₀, has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨has0, rfl⟩
        · omega
        · unfold a2aBarThresh at hgeB; have := ch₀.isLt; omega
        · omega
        · have stp : step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩)) _ :=
            step.segment (seg := idleSeg (a2aCta G r₀ ⟨0, G.hA2ACtas⟩)) hpc (by rw [a2aLaunch_prog_a2a]; rfl) rfl
              (fun p hp => by rcases hp with hp | hp; exact hp.elim; simp [idleSeg, mkGlobalSeg] at hp) rfl
          exact finishA2A r₀ ⟨0, G.hA2ACtas⟩ _ _ (a2aBarThresh G + 3) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage; omega)
            (by rw [a2aCursorAt_barWaitW]; simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
        · have stp : step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩)) _ :=
            step.segment (seg := idleSeg (a2aCta G r₀ ⟨0, G.hA2ACtas⟩)) hpc (by rw [a2aLaunch_prog_a2a]; rfl) rfl
              (fun p hp => by rcases hp with hp | hp; exact hp.elim; simp [idleSeg, mkGlobalSeg] at hp) rfl
          exact finishA2A r₀ ⟨0, G.hA2ACtas⟩ _ _ (a2aBarThresh G + 4 + 2 * q₀.val + 1) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega)
            (by rw [a2aCursorAt_k11SetW]; simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
        · omega
        · unfold a2aHostSumStage at has0; omega
        · unfold a2aDoneStage a2aHostSumStage at has0; omega
      | waiting e es cont =>
        rcases a2aCursorAt_waiting_cases hcur with
          ⟨ch₀, has0, rfl, rfl, rfl⟩ | ⟨has0, rfl, rfl, rfl⟩ | ⟨has0, rfl, rfl, rfl⟩ |
          ⟨has0, rfl, rfl, rfl⟩ | ⟨q₀, has0, rfl, rfl, rfl⟩ | ⟨q₀, has0, rfl, rfl, rfl⟩
        · unfold a2aBarThresh at hgeB; have := ch₀.isLt; omega
        · unfold a2aBarThresh at hgeB; omega
        · omega
        · have fg : FireGroup (a2aLaunch G persist reach w vals) (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) c.toMachine [a2aBarWaitEm G r₀ ⟨0, G.hA2ACtas⟩] _ _ :=
            .cons (fun _ q _ hq => by simp [a2aBarWaitEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, a2aBarWaitEm, a2aBarFlagAddr, a2aAgent, a2aCta, Agent.rankOf])
              (fun _ p _ _ => hnoIF p) (hnoPF _)
              (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hBarFlagOne r₀]) (by simp [Cmp.holds])) (.nil _)
          have stp := step.fire hpc (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; rfl) fg
          exact finishA2A r₀ ⟨0, G.hA2ACtas⟩ _ _ (a2aBarThresh G + 4) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage; omega)
            (by simp only [Function.update_self]; have h0 := a2aCursorAt_k11Set G r₀ ⟨0, G.hA2ACtas⟩ ⟨0, G.numRanks_pos⟩; simpa using h0.symm)
            (fun a hne => by simp [Function.update_of_ne hne])
        · obtain ⟨_, hk_cell, _⟩ := inv.k11State q₀ r₀
          have hns : ¬ a2aBarThresh G + 4 + 2 * q₀.val + 2 ≤ as r₀ ⟨0, G.hA2ACtas⟩ := by omega
          simp only [hns, false_and, ↓reduceIte] at hk_cell
          have fg : FireGroup (a2aLaunch G persist reach w vals) (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) c.toMachine [k11SetHead G r₀ ⟨0, G.hA2ACtas⟩ q₀, k11SetTail G r₀ ⟨0, G.hA2ACtas⟩ q₀] _ _ :=
            .cons (fun _ p _ hp => by simp [k11SetHead, Event.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, k11Addr, a2aLaunch, a2aIsSymm])
              (fun _ p _ _ => hnoIF p) (hnoPF _)
              (Fire.wait _ _ _ _ _ 0 (by simp [Machine.count?, hk_cell]) (by simp [Cmp.holds]))
              (.cons (fun _ p _ hp => by simp [k11SetTail, Event.accesses, Bump.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, k11Addr, a2aLaunch, a2aIsSymm])
                (fun _ p _ _ => by
                  rintro ⟨tr, hpos, hdst⟩
                  have htr : ({ mem := c.mem, history := c.history ++ [Occurrence.issued (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) (k11SetHead G r₀ ⟨0, G.hA2ACtas⟩ q₀)], pending := c.pending } : Machine).trace =
                      c.trace ++ [(a2aAgent G r₀ ⟨0, G.hA2ACtas⟩, (k11SetHead G r₀ ⟨0, G.hA2ACtas⟩ q₀).event)] := by
                    simp [Machine.trace, List.filterMap_append, Occurrence.event?, k11SetHead]
                  have hpend : tr.pending (c.trace ++ [(a2aAgent G r₀ ⟨0, G.hA2ACtas⟩, (k11SetHead G r₀ ⟨0, G.hA2ACtas⟩ q₀).event)]) = tr.pending c.trace := by
                    simp [Transfer.pending, List.countP_append, k11SetHead]
                  rw [htr, hpend] at hpos; exact hnoIF p ⟨tr, hpos, hdst⟩)
                (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [inv.noPending] at ho; cases ho))
                (Fire.bump _ _ 0 (fun h => by cases h)) (.nil _))
          have stp := step.fire hpc (fun x hx => by simp at hx; rcases hx with rfl | rfl <;> rfl) fg
          exact finishA2A r₀ ⟨0, G.hA2ACtas⟩ _ _ (a2aBarThresh G + 4 + 2 * q₀.val + 2) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega)
            (by simp only [Function.update_self, a2aNextK11SetPC]
                by_cases hq : q₀.val + 1 < G.numRanks
                · simp only [hq, ↓reduceDIte]
                  have heq2 : a2aBarThresh G + 4 + 2 * q₀.val + 2 = a2aBarThresh G + 4 + 2 * (q₀.val + 1) := by omega
                  rw [heq2]; exact (a2aCursorAt_k11Set G r₀ ⟨0, G.hA2ACtas⟩ ⟨q₀.val + 1, hq⟩).symm
                · simp only [hq, ↓reduceDIte]
                  have heq2 : a2aBarThresh G + 4 + 2 * q₀.val + 2 = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * 0 := by have := q₀.isLt; omega
                  rw [heq2]; exact (a2aCursorAt_k11Clr G r₀ ⟨0, G.hA2ACtas⟩ ⟨0, G.numRanks_pos⟩).symm)
            (fun a hne => by simp [Function.update_of_ne hne])
        · omega
  -- All CTA 0s have completed K11Set!
  have hSetDone : ∀ r, a2aBarThresh G + 4 + 2 * G.numRanks ≤ as r ⟨0, G.hA2ACtas⟩ := fun r => by
    by_contra hlt; exact hSetPhase ⟨r, by omega⟩
  -- Phase 5: Any CTA 0 not yet at a2aEndStage G (K11Clear + HostSum)!
  by_cases hClrPhase : ∃ r₀, as r₀ ⟨0, G.hA2ACtas⟩ < a2aEndStage G
  · obtain ⟨r₀, hltE⟩ := hClrPhase
    have hpc := inv.a2aPC r₀ ⟨0, G.hA2ACtas⟩
    have hgeS := hSetDone r₀
    have hne_none := a2aCursorAt_ne_none_of_lt (G := G) (r := r₀) (pid := ⟨0, G.hA2ACtas⟩) hltE
    cases hcur : a2aCursorAt G r₀ ⟨0, G.hA2ACtas⟩ (as r₀ ⟨0, G.hA2ACtas⟩) with
    | none => exact (hne_none hcur).elim
    | some cur =>
      rw [hcur] at hpc
      cases cur with
      | ready pc =>
        rcases a2aCursorAt_ready_cases hcur with
          ⟨has0, rfl⟩ | ⟨ch₀, has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨q₀, has0, rfl⟩ | ⟨q₀, has0, rfl⟩ | ⟨has0, rfl⟩ | ⟨has0, rfl⟩
        · omega
        · unfold a2aBarThresh at hgeS; have := ch₀.isLt; omega
        · omega
        · omega
        · have := q₀.isLt; omega
        · have stp : step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩)) _ :=
            step.segment (seg := idleSeg (a2aCta G r₀ ⟨0, G.hA2ACtas⟩)) hpc (by rw [a2aLaunch_prog_a2a]; rfl) rfl
              (fun p hp => by rcases hp with hp | hp; exact hp.elim; simp [idleSeg, mkGlobalSeg] at hp) rfl
          exact finishA2A r₀ ⟨0, G.hA2ACtas⟩ _ _ (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 1) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega)
            (by rw [a2aCursorAt_k11ClrW]; simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor])
            (fun a hne => by simp [Function.update_of_ne hne])
        · have stp : step (a2aLaunch G persist reach w vals) c (.agent (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩)) _ :=
            step.segment (seg := a2aHostSumSeg G r₀ ⟨0, G.hA2ACtas⟩) hpc (by rw [a2aLaunch_prog_a2a]; rfl) rfl
              (fun p hp => ⟨by
                rcases hp with hp | hp
                · obtain ⟨_, _, _, _, rfl⟩ := hp; simp [AccessibleAt, Accessible, symmBufAddr, a2aLaunch, a2aIsSymm]
                · change (decodeA2AOut G r₀ p).isSome = true at hp
                  cases hd : decodeA2AOut G r₀ p with
                  | none => simp [hd] at hp
                  | some u => rw [decodeA2AOut_eq_some_iff.mp hd]; simp [AccessibleAt, Accessible, outAddr, a2aAgent, a2aCta, Agent.rankOf],
                hnoIF p⟩) rfl
          exact finishA2A r₀ ⟨0, G.hA2ACtas⟩ _ _ (a2aEndStage G) stp (by unfold a2aEndStage; omega) (le_refl _)
            (by simp [Function.update_self, a2aLaunch_prog_a2a, a2aConsumerProg, Next.cursor, a2aCursorAt_none])
            (fun a hne => by simp [Function.update_of_ne hne])
        · exact (inv.zeroNoDone r₀ has0).elim
      | waiting e es cont =>
        rcases a2aCursorAt_waiting_cases hcur with
          ⟨ch₀, has0, rfl, rfl, rfl⟩ | ⟨has0, rfl, rfl, rfl⟩ | ⟨has0, rfl, rfl, rfl⟩ |
          ⟨has0, rfl, rfl, rfl⟩ | ⟨q₀, has0, rfl, rfl, rfl⟩ | ⟨q₀, has0, rfl, rfl, rfl⟩
        · unfold a2aBarThresh at hgeS; have := ch₀.isLt; omega
        · unfold a2aBarThresh at hgeS; omega
        · omega
        · omega
        · have := q₀.isLt; omega
        · obtain ⟨_, hk_cell, _⟩ := inv.k11State r₀ q₀
          have hs_t : a2aBarThresh G + 4 + 2 * r₀.val + 2 ≤ as q₀ ⟨0, G.hA2ACtas⟩ := by have := hSetDone q₀; have := r₀.isLt; omega
          have hc_f : ¬ a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 2 ≤ as r₀ ⟨0, G.hA2ACtas⟩ := by omega
          simp only [hs_t, hc_f, not_false_eq_true, and_self, ↓reduceIte] at hk_cell
          have fg : FireGroup (a2aLaunch G persist reach w vals) (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) c.toMachine [k11ClrHead G r₀ ⟨0, G.hA2ACtas⟩ q₀, k11ClrTail G r₀ ⟨0, G.hA2ACtas⟩ q₀] _ _ :=
            .cons (fun _ p _ hp => by simp [k11ClrHead, Event.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, k11Addr, a2aLaunch, a2aIsSymm])
              (fun _ p _ _ => hnoIF p) (hnoPF _)
              (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hk_cell]) (by simp [Cmp.holds]))
              (.cons (fun _ p _ hp => by simp [k11ClrTail, Event.accesses, Bump.accesses] at hp; rw [hp.2.1]; simp [AccessibleAt, Accessible, k11Addr, a2aLaunch, a2aIsSymm])
                (fun _ p _ _ => by
                  rintro ⟨tr, hpos, hdst⟩
                  have htr : ({ mem := c.mem, history := c.history ++ [Occurrence.issued (a2aAgent G r₀ ⟨0, G.hA2ACtas⟩) (k11ClrHead G r₀ ⟨0, G.hA2ACtas⟩ q₀)], pending := c.pending } : Machine).trace =
                      c.trace ++ [(a2aAgent G r₀ ⟨0, G.hA2ACtas⟩, (k11ClrHead G r₀ ⟨0, G.hA2ACtas⟩ q₀).event)] := by
                    simp [Machine.trace, List.filterMap_append, Occurrence.event?, k11ClrHead]
                  have hpend : tr.pending (c.trace ++ [(a2aAgent G r₀ ⟨0, G.hA2ACtas⟩, (k11ClrHead G r₀ ⟨0, G.hA2ACtas⟩ q₀).event)]) = tr.pending c.trace := by
                    simp [Transfer.pending, List.countP_append, k11ClrHead]
                  rw [htr, hpend] at hpos; exact hnoIF p ⟨tr, hpos, hdst⟩)
                (by rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [inv.noPending] at ho; cases ho))
                (Fire.bump _ _ 0 (fun h => by cases h)) (.nil _))
          have stp := step.fire hpc (fun x hx => by simp at hx; rcases hx with rfl | rfl <;> rfl) fg
          exact finishA2A r₀ ⟨0, G.hA2ACtas⟩ _ _ (a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 2) stp (by omega)
            (by unfold a2aEndStage a2aHostSumStage; have := q₀.isLt; omega)
            (by simp only [Function.update_self, a2aNextK11ClrPC]
                by_cases hq : q₀.val + 1 < G.numRanks
                · simp only [hq, ↓reduceDIte]
                  have heq2 : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 2 = a2aBarThresh G + 4 + 2 * G.numRanks + 2 * (q₀.val + 1) := by omega
                  rw [heq2]; exact (a2aCursorAt_k11Clr G r₀ ⟨0, G.hA2ACtas⟩ ⟨q₀.val + 1, hq⟩).symm
                · simp only [hq, ↓reduceDIte]
                  have heq2 : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * q₀.val + 2 = a2aHostSumStage G := by unfold a2aHostSumStage; have := q₀.isLt; omega
                  rw [heq2]; exact (a2aCursorAt_hostSum G r₀ ⟨0, G.hA2ACtas⟩).symm)
            (fun a hne => by simp [Function.update_of_ne hne])
  exfalso; apply hnd
  apply a2a_complete_of_all_terminal inv hProdDone
  intro r pid
  by_cases hz : pid.val = 0
  · have hp : pid = ⟨0, G.hA2ACtas⟩ := Fin.ext hz; subst hp
    have hbd := inv.asBound r ⟨0, G.hA2ACtas⟩
    by_contra hne; exact hClrPhase ⟨r, by omega⟩
  · rcases inv.nonZeroNoK11 r pid hz with h1 | h2 | h3
    · have := hBarDone r pid; omega
    · exact (hDonePhase ⟨r, pid, h2⟩).elim
    · exact h3

/-- From every reachable prefix of `a2aLaunch`, a terminating completion exists (**zero** A21/A22). -/
theorem a2aGeom_can_complete (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) :
    CanCompleteFromEveryPrefix (a2aLaunch G persist reach w vals) s₀ := by
  have go : ∀ m {c ps as}, A2AInvAt G persist vals s₀ c ps as → a2aMeasure G ps as ≤ m →
      ∃ rest final, Run (a2aLaunch G persist reach w vals) c rest final ∧ Complete final := by
    intro m
    induction m with
    | zero =>
      intro c ps as inv hle
      by_cases hd : Complete c
      · exact ⟨[], c, .nil _, hd⟩
      · obtain ⟨_, _, ps', as', _, _, hlt⟩ := a2a_progress_one_step (reach := reach) (w := w) inv hd; omega
    | succ m ih =>
      intro c ps as inv hle
      by_cases hd : Complete c
      · exact ⟨[], c, .nil _, hd⟩
      · obtain ⟨ch, c', ps', as', stp, inv', hlt⟩ := a2a_progress_one_step (reach := reach) (w := w) inv hd
        obtain ⟨rest, final, hrun, hfin⟩ := ih inv' (by omega)
        exact ⟨ch :: rest, final, .cons stp hrun, hfin⟩
  intro prefix_ c hrun
  obtain ⟨ps, as, inv⟩ := a2aInv_run hclr hrun
  exact go (a2aMeasure G ps as) inv (le_refl _)

/-- `a2aLaunch` `Completes` at arbitrary `G : D4Geom`, both `persist`, and any `reach` (**zero** A21/A22). -/
theorem a2aGeom_completes (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) :
    Completes (a2aLaunch G persist reach w vals) s₀ := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    a2aGeom_can_complete G persist reach w vals s₀ hclr [] _ (Run.nil _)
  exact ⟨sched, final, hrun, hcomp, a2aGeom_drf G persist reach w vals s₀ hclr sched final hrun⟩

/-! ## End-to-End Postcondition, `ImplementsAll`, & Multi-Chunk Non-Interference -/

/-- Exact end-to-end postcondition for `a2aLaunch` at arbitrary `G : D4Geom`:
1. Every `(r, t, ch, cl)` output cell equals `Reference.output` in A2A reduction order `0 .. numRanks-1`.
2. Every producer counter `cntAddr r ch` is reset to `0`.
3. Every cross-rank K11 barrier slot `k11Addr dst src` is reset to `0`.
4. Every cell outside `IsA2AGeomCell G` is preserved unchanged from `s₀`. -/
def A2AGeomPost (G : D4Geom)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (final : Config (A2APC G)) : Prop :=
  (∀ r t ch cl,
    final.mem.cell (G.outAddr r t ch cl) =
      .of .fp16 (some (Reference.output (fun _ _ => G.a2aReduceOrder) (G.toRefRows vals) r (t, G.flatCol ch cl)))) ∧
  (∀ r ch, final.mem.cell (G.cntAddr r ch) = .of .nat 0) ∧
  (∀ dst src, final.mem.cell (G.k11Addr dst src) = .of .nat 0) ∧
  (∀ p, ¬ IsA2AGeomCell G p → final.mem.cell p = s₀.cell p)

/-- Full `ImplementsAll` theorem for `a2aLaunch` at arbitrary `G : D4Geom`, both `persist`,
and any `reach` (including `.ownRank`), with **zero** A21/A22 assumptions! -/
theorem a2aGeom_implements_all (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) :
    ImplementsAll (a2aLaunch G persist reach w vals) s₀ (A2AGeomPost G vals s₀) := by
  refine ⟨a2aGeom_safe G persist reach w vals s₀ hclr, fun sched final hrun hdone => ?_⟩
  obtain ⟨ps, as, inv⟩ := a2aInv_run hclr hrun
  have hProd6 : ∀ r ch p, 6 ≤ ps r ch p := fun r ch p => by
    have hpc := inv.prodPC r ch p
    rw [hdone.1 (prodAgent G r ch p)] at hpc
    rcases hval : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;>
      (rw [hval] at hpc; simp [a2aProdCursorAt] at hpc)
    omega
  have hA2AEnd : ∀ r pid, as r pid = a2aEndStage G := fun r pid => by
    have hpc := inv.a2aPC r pid
    rw [hdone.1 (a2aAgent G r pid)] at hpc
    have hbd := inv.asBound r pid
    by_contra hne; exact a2aCursorAt_ne_none_of_lt (by omega) hpc.symm
  refine ⟨?_, ?_, ?_, inv.frame⟩
  · intro r t ch cl
    rw [inv.outVal r t ch cl (by rw [hA2AEnd r ⟨0, G.hA2ACtas⟩]),
        G.refOutput_eq_sum (fun _ _ => G.a2aReduceOrder) vals r t ch cl G.a2aReduceOrder_covers]
  · intro r ch
    rcases inv.prodState r ch with ⟨hdoneC, _, _, _, _, _⟩ | ⟨_, pL, hpl, _, hmc, _⟩
    · have hcard : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card = G.numProdPerChunk := by
        have : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) = Finset.univ := by
          ext p; simp [show 2 ≤ ps r ch p by have := hProd6 r ch p; omega]
        rw [this, Finset.card_univ, Fintype.card_fin]
      omega
    · have h6 := hProd6 r ch pL
      have h7 : ps r ch pL = 7 := by omega
      simp [h7] at hmc; exact hmc
  · intro dst src
    obtain ⟨_, hmc, _⟩ := inv.k11State dst src
    have hclr_t : a2aBarThresh G + 4 + 2 * G.numRanks + 2 * src.val + 2 ≤ as dst ⟨0, G.hA2ACtas⟩ := by
      rw [hA2AEnd dst ⟨0, G.hA2ACtas⟩]; unfold a2aEndStage a2aHostSumStage; have := src.isLt; omega
    simp [hclr_t] at hmc; exact hmc

/-- Multi-chunk non-interference for `a2aLaunch`: modifying inputs on chunks `ch' ≠ ch` leaves
every completed output cell `outAddr r t ch cl` identical (**zero** A21/A22). -/
theorem a2aGeom_chunk_noninterference (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals₁ vals₂ : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (ch : Fin G.nChunks)
    (hagree : ∀ r seg t slot cl, vals₁ r seg t slot ch cl = vals₂ r seg t slot ch cl)
    {s₀ : DistState} (hclr : ClearedA2AFlags G s₀)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config (A2APC G)}
    (hrun₁ : Run (a2aLaunch G persist reach w vals₁) ((a2aLaunch G persist reach w vals₁).initial s₀) sched₁ f₁)
    (hdone₁ : Complete f₁)
    (hrun₂ : Run (a2aLaunch G persist reach w vals₂) ((a2aLaunch G persist reach w vals₂).initial s₀) sched₂ f₂)
    (hdone₂ : Complete f₂) :
    ∀ r t cl, f₁.mem.cell (G.outAddr r t ch cl) = f₂.mem.cell (G.outAddr r t ch cl) := by
  intro r t cl
  have h1 := ((a2aGeom_implements_all G persist reach w vals₁ s₀ hclr).2 sched₁ f₁ hrun₁ hdone₁).1 r t ch cl
  have h2 := ((a2aGeom_implements_all G persist reach w vals₂ s₀ hclr).2 sched₂ f₂ hrun₂ hdone₂).1 r t ch cl
  rw [h1, h2]
  exact congrArg (fun x => MemCell.of .fp16 (some x))
    (G.refOutput_chunk_noninterference (fun _ _ => G.a2aReduceOrder) vals₁ vals₂ r t ch cl
      G.a2aReduceOrder_covers (fun q slot => hagree q r t slot cl))

end

#axiomsClean a2aGeom_drf
#axiomsClean a2aGeom_no_fault
#axiomsClean a2aGeom_safe
#axiomsClean a2aGeom_can_complete
#axiomsClean a2aGeom_completes
#axiomsClean a2aGeom_implements_all
#axiomsClean a2aGeom_chunk_noninterference

end VeriTile.Bench.MoeReduceRS.OtherGeomA2A

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_can_complete ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.A2APC,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.ClearedA2AFlags,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aLaunch, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_implements_all ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.A2AGeomPost,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.A2APC,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.ClearedA2AFlags,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll, VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_completes ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.A2APC,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.ClearedA2AFlags,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]
