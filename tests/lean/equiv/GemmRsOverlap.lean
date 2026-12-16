import bench.equiv.gemm_rs_overlap.Concrete
import VeriTile.Staging.Equiv.EquivLibSpec
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Public Client: V3.8 GEMM+RS Overlap Equivalence (`#256`)

Zero-`open private` public client instantiating:
1. Illustrative `#244` `VeriTile.Equiv.Optimization.Chunked.overlap` (`eager` vs `delayed`)
   on two hand-written 4-chunk layouts at T08 cell addresses (taking only
   `cells`/`symm`/`reach`/`gridRank` from `RingHandoff.launch`; **not** linked to the T08
   launch or front end — the headline multi-rank equivalence in Part 2 does **not** use
   `Chunked.overlap`):
   - Same-rank distinct-CTA handoff (`∀ r : Fin 4`, hand-written publisher `⟨r.val, [1]⟩` ≠
     receiver `ringCta r = ⟨r.val, [0]⟩`, leveraging `#1559`),
   - Cross-rank 4-chunk reduce-scatter accumulation into `outAddr r false/true` (hand-written
     single publisher on `fromRank r` → receiver `ringCta r`).
2. Full multi-rank 36-actor T08 overlapped (`RingHandoff.launch`) vs sequential
   (`seqLaunch`, GEMM then reduce-scatter) all-schedules equivalence (`SoundLaunch`,
   `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `DistEquiv`, exact
   output agreement matching `gemmReduceScatter` and T06's `FourStream.launch` via the
   unsigned `T08.Overlap.consumer_gemm_reduce_scatter`), proved directly from signed T08
   without `Chunked.overlap`.
3. Genuine overlap contrast (`seq_non_overlap` vs `overlapped_allows_early_stage0`).
4. Non-vacuous concrete 4-rank nonzero fixtures (`98, 126, 122, 158, 146, 190, 170, 222`
   with frame cell `neighborAddr = 42`, and `38, 50, 62, 74` against `T08.Overlap.tree`,
   all BF16-representable at every input, intermediate, and output).
5. Negative control: removing the ready wait (`noWaitLaunch`) breaks `DRF`, `Safe`,
   and `DistEquiv`, exhibiting a concrete data race and a complete stale-read execution
   producing `0 ≠ 98`.

Every client theorem is audited with `#axiomsClean` and `#print_trust_assumptions` (`none`).
-/

namespace VeriTile.Tests.Equiv.GemmRsOverlap

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv
open VeriTile.Equiv.Optimization VeriTile.Equiv.Optimization.Chunked
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff
open VeriTile.Bench.Equiv.GemmRsOverlap

noncomputable section

/-! ## Part 1: Illustrative `#244` `Chunked.overlap` on hand-written 4-chunk layouts at T08 addresses (not linked to the T08 launch or front end) -/

/-- Exact S3 `bf16` cell addition for chunked reduction accumulation. -/
def bf16AddCell (a b : MemCell) : MemCell :=
  match a.readAs .bf16, b.readAs .bf16 with
  | some (some x), some (some y) => .of .bf16 (some (x + y))
  | some (some x), _ => .of .bf16 (some x)
  | _, _ => b

/-- One T08 same-rank producer-to-consumer chunk for segment `s` on rank `r`:
publishes `(inAddr r s false, inAddr r s true)` guarded by `inFlagAddr r s`,
and copies into rank `r`'s local reduction buffer `(redAddr r s false, redAddr r s true)`. -/
def t08SameRankChunk (r s : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Chunk where
  flag := inFlagAddr r s
  payload :=
    [ (inAddr r s Bool.false, .of .bf16 (some (vals r s Bool.false)))
    , (inAddr r s Bool.true,  .of .bf16 (some (vals r s Bool.true))) ]
  inputs := []
  outputs := [redAddr r s Bool.false, redAddr r s Bool.true]
  value := fun pub _ _ i => pub.getD i.val (.of .bf16 (some 0))

/-- Hand-written same-rank distinct-CTA 4-chunk layout at T08 cell addresses on rank `r`
(leveraging `#1559`): publisher CTA `⟨r.val, [1]⟩` and receiver CTA `ringCta r = ⟨r.val, [0]⟩`
share rank `r`. Not linked to the T08 launch or front end. -/
def t08SameRankLayout (r : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Layout where
  publisher := ⟨r.val, [1]⟩
  receiver := ringCta r
  chunks :=
    [ t08SameRankChunk r ⟨0, by decide⟩ vals
    , t08SameRankChunk r ⟨1, by decide⟩ vals
    , t08SameRankChunk r ⟨2, by decide⟩ vals
    , t08SameRankChunk r ⟨3, by decide⟩ vals ]

theorem t08SameRankLayout_same_rank (r : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    (t08SameRankLayout r vals).publisher.rank = (t08SameRankLayout r vals).receiver.rank := rfl

private theorem accessibleAt_local_client (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt isSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

private theorem accessibleAt_symm_client (a : Agent) (p : Addr) (hsp : ∃ r, p.space = .global r)
    (hsym : isSymm p.region = Bool.true) : AccessibleAt isSymm a p := by
  obtain ⟨r, hr⟩ := hsp
  exact ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inr hsym⟩

/-- `t08SameRankLayout r vals` satisfies every premise of `#244` `Chunked.Layout.Valid`
for every rank `r : Fin 4` using `cells`/`symm`/`reach`/`gridRank` from `RingHandoff.launch`
and `cleanInit` (hand-written layout, not linked to the T08 launch or front end). -/
theorem t08SameRankLayout_valid (r : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    (t08SameRankLayout r vals).Valid (RingHandoff.launch concreteCellWrites vals) cleanInit := by
  refine {
    canonicalWrites := rfl
    different := by intro h; simp [t08SameRankLayout, ringCta] at h
    dims := ⟨rfl, rfl⟩
    fresh := by
      fin_cases r <;>
        simp [t08SameRankLayout, t08SameRankChunk, inFlagAddr, inAddr, inReg, colOff, List.nodup_cons]
    separate := by
      intro c hc p hp hmem
      simp only [t08SameRankLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;>
        (simp only [t08SameRankChunk, List.append_nil, List.mem_cons, List.not_mem_nil, or_false] at hp;
         rcases hp with rfl | rfl <;>
           simp [t08SameRankLayout, t08SameRankChunk, redAddr, inAddr, inFlagAddr, redReg, inReg] at hmem)
    outputVisible := by
      intro c hc p hp
      simp only [t08SameRankLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;>
        (simp only [t08SameRankChunk, List.mem_cons, List.not_mem_nil, or_false] at hp;
         rcases hp with rfl | rfl <;> (dsimp only [t08SameRankLayout]; fin_cases r <;> decide))
    initial := by
      intro c hc
      simp only [t08SameRankLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;> exact cleanInit_cleared.inFlagZero r _
    shared := by
      intro c hc p hp
      simp only [t08SameRankLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;>
        (simp only [t08SameRankChunk, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hp;
         rcases hp with rfl | rfl | rfl <;>
           exact ⟨⟨r.val, rfl⟩, accessibleAt_local_client _ _ rfl, accessibleAt_local_client _ _ rfl⟩)
    localCells := by
      intro c hc p hp
      simp only [t08SameRankLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;>
        (simp only [t08SameRankChunk, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hp;
         rcases hp with rfl | rfl <;> exact accessibleAt_local_client _ _ rfl)
  }

/-- Illustrative `#244` `Chunked.overlap` instantiation on the hand-written same-rank
distinct-CTA 4-chunk layout at T08 cell addresses (`∀ r : Fin 4`, not linked to the T08 launch
or front end): `eager` (overlapped) and `delayed` (sequential) consumers are both `Safe`, both
`Completes`, and `DistEquiv` under every observation. -/
theorem client_chunked_overlap_t08_same_rank (r : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    {O : Type} (observe : (Addr → MemCell) → O) :
    let q := t08SameRankLayout r vals
    let env := RingHandoff.launch concreteCellWrites vals
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    Safe x cleanInit ∧ Completes x cleanInit ∧
    Safe y cleanInit ∧ Completes y cleanInit ∧
    DistEquiv x y cleanInit observe :=
  overlap (t08SameRankLayout r vals) (RingHandoff.launch concreteCellWrites vals)
    cleanInit (t08SameRankLayout_valid r vals) observe

/-- Hand-written cross-rank 4-chunk reduction layout at T08 cell addresses for rank `r`
(not linked to the T08 launch or front end): a single hand-written publisher CTA on rank
`fromRank r` publishes the 4 ranks' 2-column GEMM shards for row `r` into symmetric heap cells
`redAddr r p false/true` guarded by `redFlagAddr r p`, and receiver CTA `ringCta r` accumulates
all 4 shards into `(outAddr r false, outAddr r true)` via `bf16AddCell`. -/
def t08ReduceChunk (r p : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Chunk where
  flag := redFlagAddr r p
  payload :=
    [ (redAddr r p Bool.false, .of .bf16 (some (vals p r Bool.false)))
    , (redAddr r p Bool.true,  .of .bf16 (some (vals p r Bool.true))) ]
  inputs := []
  outputs := [outAddr r Bool.false, outAddr r Bool.true]
  value := fun pub _ acc i =>
    bf16AddCell (pub.getD i.val (.of .bf16 (some 0))) (acc.getD i.val (.of .nat 0))

def t08ReduceLayout (r : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Layout where
  publisher := ⟨(fromRank r).val, [0]⟩
  receiver := ringCta r
  chunks :=
    [ t08ReduceChunk r ⟨0, by decide⟩ vals
    , t08ReduceChunk r ⟨1, by decide⟩ vals
    , t08ReduceChunk r ⟨2, by decide⟩ vals
    , t08ReduceChunk r ⟨3, by decide⟩ vals ]

theorem t08ReduceLayout_valid (r : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    (t08ReduceLayout r vals).Valid (RingHandoff.launch concreteCellWrites vals) cleanInit := by
  refine {
    canonicalWrites := rfl
    different := by
      intro h
      have hr : (fromRank r).val = r.val := congrArg Cta.rank h
      fin_cases r <;> simp [fromRank] at hr
    dims := ⟨rfl, rfl⟩
    fresh := by
      fin_cases r <;>
        simp [t08ReduceLayout, t08ReduceChunk, redFlagAddr, redAddr, redReg, colOff, List.nodup_cons]
    separate := by
      intro c hc p hp hmem
      simp only [t08ReduceLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;>
        (simp only [t08ReduceChunk, List.append_nil, List.mem_cons, List.not_mem_nil, or_false] at hp;
         rcases hp with rfl | rfl <;>
           simp [t08ReduceLayout, t08ReduceChunk, outAddr, redAddr, redFlagAddr, outReg, redReg] at hmem)
    outputVisible := by
      intro c hc p hp
      simp only [t08ReduceLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;>
        (simp only [t08ReduceChunk, List.mem_cons, List.not_mem_nil, or_false] at hp;
         rcases hp with rfl | rfl <;> (dsimp only [t08ReduceLayout]; fin_cases r <;> decide))
    initial := by
      intro c hc
      simp only [t08ReduceLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;> exact cleanInit_cleared.redFlagZero r _
    shared := by
      intro c hc p hp
      simp only [t08ReduceLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;>
        (simp only [t08ReduceChunk, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hp;
         rcases hp with rfl | rfl | rfl
         · exact ⟨⟨r.val, rfl⟩, accessibleAt_symm_client _ _ ⟨_, rfl⟩ (redFlagAddr_symm _ _),
                  accessibleAt_local_client _ _ rfl⟩
         · exact ⟨⟨r.val, rfl⟩, accessibleAt_symm_client _ _ ⟨_, rfl⟩ (redAddr_symm _ _ _),
                  accessibleAt_local_client _ _ rfl⟩
         · exact ⟨⟨r.val, rfl⟩, accessibleAt_symm_client _ _ ⟨_, rfl⟩ (redAddr_symm _ _ _),
                  accessibleAt_local_client _ _ rfl⟩)
    localCells := by
      intro c hc p hp
      simp only [t08ReduceLayout, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl <;>
        (simp only [t08ReduceChunk, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hp;
         rcases hp with rfl | rfl <;> exact accessibleAt_local_client _ _ rfl)
  }

/-- Illustrative `#244` `Chunked.overlap` instantiation on the hand-written cross-rank
4-chunk reduction layout at T08 cell addresses (`∀ r : Fin 4`, not linked to the T08 launch or
front end): `eager` (overlapped) and `delayed` (sequential) consumers are both `Safe`, both
`Completes`, and `DistEquiv` under every observation. -/
theorem client_chunked_overlap_t08_reduce (r : Fin 4) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    {O : Type} (observe : (Addr → MemCell) → O) :
    let q := t08ReduceLayout r vals
    let env := RingHandoff.launch concreteCellWrites vals
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    Safe x cleanInit ∧ Completes x cleanInit ∧
    Safe y cleanInit ∧ Completes y cleanInit ∧
    DistEquiv x y cleanInit observe :=
  overlap (t08ReduceLayout r vals) (RingHandoff.launch concreteCellWrites vals)
    cleanInit (t08ReduceLayout_valid r vals) observe

/-! ## Part 2: Multi-Rank 36-Actor T08 Overlapped vs Sequential Equivalence -/

/-- Public client instantiation of the parametric multi-rank T08 equivalence theorem
(`RingHandoff.launch ≡ seqLaunch` under all schedules). -/
theorem client_gemm_rs_overlap_equiv {K : Nat} (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, K])) (B : RankTensor 4 (TileIndex [K, 2]))
    (init : DistState) (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let ovl := RingHandoff.launch w (gemmVals A B)
    let seq := seqLaunch w (gemmVals A B)
    (SoundLaunch ovl ∧ DRF ovl init ∧ Safe ovl init ∧
      CanCompleteFromEveryPrefix ovl init ∧ Completes ovl init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ovl seq init observeOutputs ∧
    ∀ sched₁ f₁ sched₂ f₂,
      Run ovl (ovl.initial init) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial init) sched₂ f₂ → Complete f₂ →
      ∀ (r : Fin 4) (q : Bool),
        f₁.mem.cell (outAddr r q) = f₂.mem.cell (outAddr r q) ∧
        f₁.mem.cell (outAddr r q) =
          .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r
            (⟨0, by decide⟩, colFin q, PUnit.unit))) := by
  intro ovl seq
  obtain ⟨hOvl, hSeq, hDist, _, hAll⟩ := gemm_rs_overlap_equiv w A B init hClr hEnv hA24
  refine ⟨hOvl, hSeq, hDist, fun s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂ r q => ?_⟩
  obtain ⟨hEq, hRS, _⟩ := (hAll s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂).1 r q
  exact ⟨hEq, hRS⟩

/-- Public client instantiation matching `T08.Overlap.tree` / `gemmReduceScatter`
and composing directly with `T08.Overlap.consumer_gemm_reduce_scatter`. -/
theorem client_matches_t08_correct {K : Nat} (w : CellWrites)
    (a : Fin 4 → Fin 4 → Fin K → Rat) (b : Fin 4 → Fin K → Rat)
    (tma : Bool) (ambient init : DistState)
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (stored : ∀ q r, (Overlap.words a b q r).toRat? = some (Overlap.products a b q r))
    (inner : VeriTile.Bench.T06.SignedOutputs.LocalExact (Overlap.products a b))
    (outer : VeriTile.Bench.T06.SignedOutputs.NodeExact (Overlap.products a b))
    (hA24 : Assumption.t08_ring_wait_acquire) :
    let ovl := RingHandoff.launch w (gemmVals (Overlap.lhs a) (rhs2 b b))
    let seq := seqLaunch w (gemmVals (Overlap.lhs a) (rhs2 b b))
    DistEquiv ovl seq init observeOutputs ∧
    ∃ s₀ s₁ p s,
      VeriTile.Bench.T06.SourceStages.Execution tma (Overlap.words a b) w
        (VeriTile.Bench.T06.SourceStages.setup (Overlap.words a b) ambient) s₀ s₁ p s ∧
      let m := VeriTile.Bench.T06.SerialK12.late w (Overlap.words a b)
        (VeriTile.Bench.T06.SerialK12.early (Overlap.words a b) s₁.mem)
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
  exact ⟨(gemm_rs_overlap_matches_t08_correct w a b b init hClr hEnv hA24).1,
    gemm_rs_overlap_agrees_with_fourStream w a b tma ambient init hClr hEnv stored inner outer hA24⟩

/-- Genuine overlap contrast: `seqLaunch` forbids any ring transfer or K21 reduction
while any local GEMM segment on rank `r` has counter `< 2`, whereas `RingHandoff.launch`
initiates and delivers stage 0 to rank 3 while segments `1, 2, 3` still have counter `0`. -/
theorem client_overlap_contrast (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    (∀ sched final (r s : Fin 4) (n : Nat),
      Run (seqLaunch w vals) ((seqLaunch w vals).initial init) sched final →
      final.mem.cell (cntAddr r s) = .of .nat n → n < 2 →
      (∀ (h : Fin 3) (x : Occurrence), x ∈ final.history →
        x.event? ≠ some (ring r, .initiate (ringTransfer r h))) ∧
      (∀ (k : Fin 3) (j : Nat),
        let sk := segOf r ⟨k.val + 1, by omega⟩
        final.history[j]? ≠ some (.segment (ring r)
          {inAddr r sk Bool.false, inAddr r sk Bool.true, redAddr r sk Bool.false, redAddr r sk Bool.true}
          (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
           else {redAddr r sk Bool.false, redAddr r sk Bool.true})))) ∧
    (let r0 : Fin 4 := ⟨0, by decide⟩
     let s0 : Fin 4 := segOf r0 ⟨0, by decide⟩
     ∃ sched final,
       Run (RingHandoff.launch w vals) ((RingHandoff.launch w vals).initial init) sched final ∧
       (∀ s : Fin 4, s ≠ s0 → final.mem.cell (cntAddr r0 s) = .of .nat 0) ∧
       (∃ x ∈ final.history, x.event? = some (ring r0, .initiate (ringTransfer r0 ⟨0, by decide⟩))) ∧
       final.mem.cell (redAddr ⟨3, by decide⟩ s0 Bool.false) = .of .bf16 (some (vals r0 s0 Bool.false)) ∧
       final.mem.cell (redAddr ⟨3, by decide⟩ s0 Bool.true) = .of .bf16 (some (vals r0 s0 Bool.true))) :=
  ⟨fun _ _ r s _ run hc hn => seq_non_overlap hClr hEnv run r s (by rw [hc]; rfl) hn,
   overlapped_allows_early_stage0 w vals init hClr⟩

/-! ## Part 3: Concrete Nonzero Multi-Rank Equivalence & Negative Control -/

/-- Concrete 4-rank nonzero multi-rank equivalence client: verifies all 8 exact
outputs (`98, 126, 122, 158, 146, 190, 170, 222`, all BF16-representable), `neighborAddr = 42`, and
the `T08.Overlap.tree` rational fixture (`38, 50, 62, 74`). -/
theorem client_concrete_nonzero_equiv (hA24 : Assumption.t08_ring_wait_acquire) :
    (let ovl := RingHandoff.launch concreteCellWrites concreteVals
     let seq := seqLaunch concreteCellWrites concreteVals
     Safe ovl cleanInit ∧ Safe seq cleanInit ∧
     CanCompleteFromEveryPrefix ovl cleanInit ∧ CanCompleteFromEveryPrefix seq cleanInit ∧
     Completes ovl cleanInit ∧ Completes seq cleanInit ∧
     DistEquiv ovl seq cleanInit observeOutputs ∧
     ∀ sched₁ f₁ sched₂ f₂,
       Run ovl (ovl.initial cleanInit) sched₁ f₁ → Complete f₁ →
       Run seq (seq.initial cleanInit) sched₂ f₂ → Complete f₂ →
       f₁.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) ∧
       f₁.mem.cell (outAddr ⟨0, by decide⟩ Bool.true)  = .of .bf16 (some 126) ∧
       f₁.mem.cell (outAddr ⟨1, by decide⟩ Bool.false) = .of .bf16 (some 122) ∧
       f₁.mem.cell (outAddr ⟨1, by decide⟩ Bool.true)  = .of .bf16 (some 158) ∧
       f₁.mem.cell (outAddr ⟨2, by decide⟩ Bool.false) = .of .bf16 (some 146) ∧
       f₁.mem.cell (outAddr ⟨2, by decide⟩ Bool.true)  = .of .bf16 (some 190) ∧
       f₁.mem.cell (outAddr ⟨3, by decide⟩ Bool.false) = .of .bf16 (some 170) ∧
       f₁.mem.cell (outAddr ⟨3, by decide⟩ Bool.true)  = .of .bf16 (some 222) ∧
       (∀ r q, f₁.mem.cell (outAddr r q) = f₂.mem.cell (outAddr r q)) ∧
       f₁.mem.cell neighborAddr = .of .nat 42 ∧
       f₂.mem.cell neighborAddr = .of .nat 42) ∧
    (let ovlR := RingHandoff.launch concreteCellWrites
       (gemmVals (Overlap.lhs concreteA_rat) (rhs2 concreteB_rat concreteB_rat))
     let seqR := seqLaunch concreteCellWrites
       (gemmVals (Overlap.lhs concreteA_rat) (rhs2 concreteB_rat concreteB_rat))
     DistEquiv ovlR seqR cleanInit observeOutputs ∧
     ∀ sched₁ f₁ sched₂ f₂,
       Run ovlR (ovlR.initial cleanInit) sched₁ f₁ → Complete f₁ →
       Run seqR (seqR.initial cleanInit) sched₂ f₂ → Complete f₂ →
       (∀ r : Fin 4, f₁.mem.cell (outAddr r Bool.false) = f₂.mem.cell (outAddr r Bool.false)) ∧
       f₁.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 38) ∧
       f₁.mem.cell (outAddr ⟨1, by decide⟩ Bool.false) = .of .bf16 (some 50) ∧
       f₁.mem.cell (outAddr ⟨2, by decide⟩ Bool.false) = .of .bf16 (some 62) ∧
       f₁.mem.cell (outAddr ⟨3, by decide⟩ Bool.false) = .of .bf16 (some 74)) :=
  ⟨concrete_gemm_rs_equiv hA24, concrete_t08_correct_match hA24⟩

/-- Public client instantiation of the no-ready-wait negative control:
`noWaitLaunch` is well-formed (`SoundLaunch`), has a concrete data race (`¬ DRF`, `¬ Safe`),
is NOT `DistEquiv` to `seqLaunch` or `RingHandoff.launch`, and has a complete run outputting
stale `0` at `(rank 0, col 0)` against `98` on every complete run of both safe launches. -/
theorem client_noWait_negative :
    let nw  := noWaitLaunch concreteCellWrites concreteVals
    let seq := seqLaunch concreteCellWrites concreteVals
    let ovl := RingHandoff.launch concreteCellWrites concreteVals
    SoundLaunch nw ∧
    (∃ sched final, Run nw (nw.initial cleanInit) sched final ∧ DataRace nw final.history) ∧
    ¬ DRF nw cleanInit ∧
    ¬ Safe nw cleanInit ∧
    ¬ DistEquiv nw seq cleanInit observeOutputs ∧
    ¬ DistEquiv nw ovl cleanInit observeOutputs ∧
    (∃ sched₁ f₁,
      Run nw (nw.initial cleanInit) sched₁ f₁ ∧ Complete f₁ ∧
      f₁.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 0) ∧
      (∀ sched₂ f₂, Run seq (seq.initial cleanInit) sched₂ f₂ → Complete f₂ →
        f₂.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) ∧
        observeOutputs f₁.mem.cell ≠ observeOutputs f₂.mem.cell) ∧
      (∀ sched₂ f₂, Run ovl (ovl.initial cleanInit) sched₂ f₂ → Complete f₂ →
        f₂.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) ∧
        observeOutputs f₁.mem.cell ≠ observeOutputs f₂.mem.cell)) :=
  ⟨noWait_sound_launch concreteCellWrites concreteVals,
   noWait_race concreteCellWrites concreteVals cleanInit,
   concrete_noWait_negative⟩

#axiomsClean t08SameRankLayout_valid
#axiomsClean client_chunked_overlap_t08_same_rank
#axiomsClean t08ReduceLayout_valid
#axiomsClean client_chunked_overlap_t08_reduce
#axiomsClean client_gemm_rs_overlap_equiv
#axiomsClean client_matches_t08_correct
#axiomsClean client_overlap_contrast
#axiomsClean client_concrete_nonzero_equiv
#axiomsClean client_noWait_negative

#print_trust_assumptions t08SameRankLayout_valid
#print_trust_assumptions client_chunked_overlap_t08_same_rank
#print_trust_assumptions t08ReduceLayout_valid
#print_trust_assumptions client_chunked_overlap_t08_reduce
#print_trust_assumptions client_gemm_rs_overlap_equiv
#print_trust_assumptions client_matches_t08_correct
#print_trust_assumptions client_overlap_contrast
#print_trust_assumptions client_concrete_nonzero_equiv
#print_trust_assumptions client_noWait_negative

end
end VeriTile.Tests.Equiv.GemmRsOverlap
