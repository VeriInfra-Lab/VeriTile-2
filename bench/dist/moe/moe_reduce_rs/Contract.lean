import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`): 14-Actor Full-Mesh Intra-Node `Dist.Launch` & Contract (#187)

Models the full-mesh intra-node MoE grouped-GEMM + top-k reduction + reduce-scatter
pipeline (`moe_reduce_rs_fixed.py`) for 2 ranks (`r : Fin 2`), 2 token chunks/groups
(`g : Fin 2`), 2 expert slots (`s : Fin 2`), and 2 columns (`c : Fin 2`) in one
14-actor `Dist.Launch` parameterized by `repair : Bool`:

- **8 producer CTAs** `prod r g s`: store post-GEMM BF16 entries to `gemmAddr r g s c`,
  execute the GPU-scoped returning counter ADD on `cntAddr r g` (`.acqRel` when
  `repair = Bool.true` per decision `cs`, original `.release` when `repair = Bool.false`),
  and the last-arriving CTA sets `flagAddr r g := 1` (`.atomic .sys .release`, `:326`)
  then performs the plain counter reset `cntAddr r g := 0` (`:246`/`:327`).
- **4 consumer-scatter CTAs** `cons r g`: wait `.atomic .gpu .acquire` `EQ 1` on
  `flagAddr r g` (`a2aReady` `:583`), read both local expert-slot rows `gemmAddr r g 0/1 c`,
  write their top-k subtotal into destination peer `g`'s symmetric buffer `symmAddr g r c`
  (`dl.symm_at` `:595`/`:615`), and signal local grid-barrier completion `gridFlagAddr r g := 1`
  (`.atomic .gpu .release`).
- **2 final-reduce CTAs** `reduce r`: wait `.atomic .gpu .acquire` `EQ 1` on both local
  grid flags (`gridFlagAddr r 0`, `gridFlagAddr r 1`), execute the authentic two-phase
  K11 intra-node CAS barrier (`CAS(0 → 1, sys, release)` on peer `k11Addr (!r) r` and
  `CAS(1 → 0, sys, acquire)` on own `k11Addr r (!r)`, automatically resetting `symm_barrier`
  to `0` for reuse per owner decision `bq Q3 (a)`), and sum both ranks' scattered subtotals
  from `symmAddr r 0/1 c` into `outAddr r c`.

The model's proofs use zero `CountingEdge`s, and `#print_trust_assumptions` prints
`none` on the hand-built model's theorems because the model takes its primitives as
given; representing the pinned source rests on registered named assumptions A1 (a)/(b),
A3 (b), A8, A9, and A14 (see `REPORT.md`).

**Abstractions relative to the pinned source (`moe_reduce_rs.py` / `moe_reduce_rs_fixed.py`):**
- No machine check ties `Contract.lean` to the pinned source (`check_sources.py` does not check it).
- Post-GEMM scalar producer cut (`prodStoreSeg`); only the persistent producer's
  system-release SET (`:326`) is modelled (the nonpersistent producer uses GPU release at `:245`).
- The flag/counter index `g` serves as destination token row (`cons r g` writes only to peer `g`),
  whereas in source `group_id` is an N-column group whose rows scatter to every peer (`:582-615`,
  `peer = i // blocks_per_chunk_per_rank`).
- The 16-CTA cooperative consumer grid (each CTA waiting on every chunk's flag in a loop)
  becomes four single-wait actors (`cons r g`).
- The source grid barrier (`:617`) is one int32 `grid_barrier` word per rank never reset by the
  host; the model uses four per-`(r, g)` flags `gridFlagAddr r g`.
- Only `pid == 0` runs K11 in source, and the post-kernel `torch.sum` (`:758`, separated by a
  kernel boundary on the reduce stream) is merged into the K11 `reduce r` actor in program order.
- The host prologue (`symm_barrier.zero_()` at `:922`, `nvshmem_barrier_all_on_stream` at `:923`,
  `rs_counter.zero_()` at `:924`, and the stream joins) is not modelled; `ClearedD4Flags` stands
  in for it as a precondition.
-/

namespace VeriTile.Bench.MoeReduceRS.Distributed

open VeriTile VeriTile.Triton VeriTile.Dist

noncomputable section

/-! ## Actors and physical addresses -/

/-- Producer CTA `(r, g, s)`: rank `r`, output group/chunk `g`, expert slot `s`. -/
def prodCta (r g s : Fin 2) : Cta := ⟨r.val, [0, g.val, s.val]⟩
/-- Consumer-scatter CTA `(r, g)`: rank `r`, output group/chunk `g`. -/
def consCta (r g : Fin 2) : Cta := ⟨r.val, [1, g.val, 0]⟩
/-- Final-reduce CTA `r`: rank `r` grid-barrier/K11/reduce actor. -/
def redCta (r : Fin 2) : Cta := ⟨r.val, [2, 0, 0]⟩

def prod (r g s : Fin 2) : Agent := .cta (prodCta r g s)
def cons (r g : Fin 2) : Agent := .cta (consCta r g)
def reduce (r : Fin 2) : Agent := .cta (redCta r)

/-- Other rank in a 2-rank intra-node group. -/
def otherRank (r : Fin 2) : Fin 2 := ⟨1 - r.val, by omega⟩

theorem otherRank_invol (r : Fin 2) : otherRank (otherRank r) = r := by
  fin_cases r <;> decide

theorem otherRank_ne (r : Fin 2) : otherRank r ≠ r := by
  fin_cases r <;> decide

theorem otherRank_inj {r1 r2 : Fin 2} (h : otherRank r1 = otherRank r2) : r1 = r2 := by
  rw [← otherRank_invol r1, ← otherRank_invol r2, h]

theorem prod_inj {r1 g1 s1 r2 g2 s2 : Fin 2}
    (h : prod r1 g1 s1 = prod r2 g2 s2) : r1 = r2 ∧ g1 = g2 ∧ s1 = s2 := by
  simp only [prod, prodCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2.1, Fin.ext h.2.2⟩

theorem cons_inj {r1 g1 r2 g2 : Fin 2}
    (h : cons r1 g1 = cons r2 g2) : r1 = r2 ∧ g1 = g2 := by
  simp only [cons, consCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem red_inj {r1 r2 : Fin 2} (h : reduce r1 = reduce r2) : r1 = r2 := by
  simp only [reduce, redCta, Agent.cta.injEq, Cta.mk.injEq, and_true] at h
  exact Fin.ext h

theorem prod_ne_cons (r1 g1 s1 r2 g2 : Fin 2) : prod r1 g1 s1 ≠ cons r2 g2 := by
  intro h; simp [prod, cons, prodCta, consCta] at h

theorem prod_ne_red (r1 g1 s1 r2 : Fin 2) : prod r1 g1 s1 ≠ reduce r2 := by
  intro h; simp [prod, reduce, prodCta, redCta] at h

theorem cons_ne_red (r1 g1 r2 : Fin 2) : cons r1 g1 ≠ reduce r2 := by
  intro h; simp [cons, reduce, consCta, redCta] at h

/-- Symmetric-heap predicate: only `symm_reduced_topk` and `symm_barrier` are symmetric. -/
def isSymm (reg : RegionName) : Bool :=
  reg == "symm_reduced_topk" || reg == "symm_barrier"

/-- Local grouped-GEMM output cell on rank `r`, group `g`, slot `s`, column `c`. -/
def gemmAddr (r g s c : Fin 2) : Addr := ⟨.global r.val, "gemm_out", g.val * 4 + s.val * 2 + c.val⟩
/-- Local int32 last-tile counter word `gemm_counter[g]` on rank `r`. -/
def cntAddr (r g : Fin 2) : Addr := ⟨.global r.val, "gemm_counter", g.val⟩
/-- Local int32 ready flag `gemm_done_flag[g]` on rank `r`. -/
def flagAddr (r g : Fin 2) : Addr := ⟨.global r.val, "gemm_done_flag", g.val⟩
/-- Symmetric scatter buffer cell on destination rank `dst`, from source rank `src`, column `c`. -/
def symmAddr (dst src c : Fin 2) : Addr := ⟨.global dst.val, "symm_reduced_topk", src.val * 2 + c.val⟩
/-- Local cooperative grid-barrier completion word for `(r, g)`. -/
def gridFlagAddr (r g : Fin 2) : Addr := ⟨.global r.val, "grid_done_flag", g.val⟩
/-- Symmetric K11 intra-node CAS barrier slot on `dst` written by `src`. -/
def k11Addr (dst src : Fin 2) : Addr := ⟨.global dst.val, "symm_barrier", src.val⟩
/-- Local final MoE reduce-scatter output cell on rank `r`, column `c`. -/
def outAddr (r c : Fin 2) : Addr := ⟨.global r.val, "moe_out", c.val⟩

theorem symmAddr_symm (dst src c : Fin 2) : isSymm (symmAddr dst src c).region = Bool.true := by
  simp [isSymm, symmAddr]

theorem k11Addr_symm (dst src : Fin 2) : isSymm (k11Addr dst src).region = Bool.true := by
  simp [isSymm, k11Addr]

theorem gemmAddr_inj {r1 g1 s1 c1 r2 g2 s2 c2 : Fin 2}
    (h : gemmAddr r1 g1 s1 c1 = gemmAddr r2 g2 s2 c2) :
    r1 = r2 ∧ g1 = g2 ∧ s1 = s2 ∧ c1 = c2 := by
  simp only [gemmAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  have hr : r1 = r2 := Fin.ext h.1
  have hidx := h.2
  have hg : g1 = g2 := Fin.ext (by omega)
  have hs : s1 = s2 := Fin.ext (by omega)
  have hc : c1 = c2 := Fin.ext (by omega)
  exact ⟨hr, hg, hs, hc⟩

theorem cntAddr_inj {r1 g1 r2 g2 : Fin 2} (h : cntAddr r1 g1 = cntAddr r2 g2) : r1 = r2 ∧ g1 = g2 := by
  simp only [cntAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem flagAddr_inj {r1 g1 r2 g2 : Fin 2} (h : flagAddr r1 g1 = flagAddr r2 g2) : r1 = r2 ∧ g1 = g2 := by
  simp only [flagAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem symmAddr_inj {d1 s1 c1 d2 s2 c2 : Fin 2}
    (h : symmAddr d1 s1 c1 = symmAddr d2 s2 c2) : d1 = d2 ∧ s1 = s2 ∧ c1 = c2 := by
  simp only [symmAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext (by omega), Fin.ext (by omega)⟩

theorem gridFlagAddr_inj {r1 g1 r2 g2 : Fin 2} (h : gridFlagAddr r1 g1 = gridFlagAddr r2 g2) :
    r1 = r2 ∧ g1 = g2 := by
  simp only [gridFlagAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem k11Addr_inj {d1 s1 d2 s2 : Fin 2} (h : k11Addr d1 s1 = k11Addr d2 s2) : d1 = d2 ∧ s1 = s2 := by
  simp only [k11Addr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem outAddr_inj {r1 c1 r2 c2 : Fin 2} (h : outAddr r1 c1 = outAddr r2 c2) : r1 = r2 ∧ c1 = c2 := by
  simp only [outAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

-- Pairwise region disjointness across all 7 address families
theorem gemmAddr_ne_cntAddr (r1 g1 s1 c1 r2 g2 : Fin 2) : gemmAddr r1 g1 s1 c1 ≠ cntAddr r2 g2 :=
  fun h => by have := congrArg Addr.region h; simp [gemmAddr, cntAddr] at this
theorem gemmAddr_ne_flagAddr (r1 g1 s1 c1 r2 g2 : Fin 2) : gemmAddr r1 g1 s1 c1 ≠ flagAddr r2 g2 :=
  fun h => by have := congrArg Addr.region h; simp [gemmAddr, flagAddr] at this
theorem gemmAddr_ne_symmAddr (r1 g1 s1 c1 d2 s2 c2 : Fin 2) : gemmAddr r1 g1 s1 c1 ≠ symmAddr d2 s2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [gemmAddr, symmAddr] at this
theorem gemmAddr_ne_gridFlagAddr (r1 g1 s1 c1 r2 g2 : Fin 2) : gemmAddr r1 g1 s1 c1 ≠ gridFlagAddr r2 g2 :=
  fun h => by have := congrArg Addr.region h; simp [gemmAddr, gridFlagAddr] at this
theorem gemmAddr_ne_k11Addr (r1 g1 s1 c1 d2 s2 : Fin 2) : gemmAddr r1 g1 s1 c1 ≠ k11Addr d2 s2 :=
  fun h => by have := congrArg Addr.region h; simp [gemmAddr, k11Addr] at this
theorem gemmAddr_ne_outAddr (r1 g1 s1 c1 r2 c2 : Fin 2) : gemmAddr r1 g1 s1 c1 ≠ outAddr r2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [gemmAddr, outAddr] at this

theorem cntAddr_ne_flagAddr (r1 g1 r2 g2 : Fin 2) : cntAddr r1 g1 ≠ flagAddr r2 g2 :=
  fun h => by have := congrArg Addr.region h; simp [cntAddr, flagAddr] at this
theorem cntAddr_ne_symmAddr (r1 g1 d2 s2 c2 : Fin 2) : cntAddr r1 g1 ≠ symmAddr d2 s2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [cntAddr, symmAddr] at this
theorem cntAddr_ne_gridFlagAddr (r1 g1 r2 g2 : Fin 2) : cntAddr r1 g1 ≠ gridFlagAddr r2 g2 :=
  fun h => by have := congrArg Addr.region h; simp [cntAddr, gridFlagAddr] at this
theorem cntAddr_ne_k11Addr (r1 g1 d2 s2 : Fin 2) : cntAddr r1 g1 ≠ k11Addr d2 s2 :=
  fun h => by have := congrArg Addr.region h; simp [cntAddr, k11Addr] at this
theorem cntAddr_ne_outAddr (r1 g1 r2 c2 : Fin 2) : cntAddr r1 g1 ≠ outAddr r2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [cntAddr, outAddr] at this

theorem flagAddr_ne_symmAddr (r1 g1 d2 s2 c2 : Fin 2) : flagAddr r1 g1 ≠ symmAddr d2 s2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [flagAddr, symmAddr] at this
theorem flagAddr_ne_gridFlagAddr (r1 g1 r2 g2 : Fin 2) : flagAddr r1 g1 ≠ gridFlagAddr r2 g2 :=
  fun h => by have := congrArg Addr.region h; simp [flagAddr, gridFlagAddr] at this
theorem flagAddr_ne_k11Addr (r1 g1 d2 s2 : Fin 2) : flagAddr r1 g1 ≠ k11Addr d2 s2 :=
  fun h => by have := congrArg Addr.region h; simp [flagAddr, k11Addr] at this
theorem flagAddr_ne_outAddr (r1 g1 r2 c2 : Fin 2) : flagAddr r1 g1 ≠ outAddr r2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [flagAddr, outAddr] at this

theorem symmAddr_ne_gridFlagAddr (d1 s1 c1 r2 g2 : Fin 2) : symmAddr d1 s1 c1 ≠ gridFlagAddr r2 g2 :=
  fun h => by have := congrArg Addr.region h; simp [symmAddr, gridFlagAddr] at this
theorem symmAddr_ne_k11Addr (d1 s1 c1 d2 s2 : Fin 2) : symmAddr d1 s1 c1 ≠ k11Addr d2 s2 :=
  fun h => by have := congrArg Addr.region h; simp [symmAddr, k11Addr] at this
theorem symmAddr_ne_outAddr (d1 s1 c1 r2 c2 : Fin 2) : symmAddr d1 s1 c1 ≠ outAddr r2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [symmAddr, outAddr] at this

theorem gridFlagAddr_ne_k11Addr (r1 g1 d2 s2 : Fin 2) : gridFlagAddr r1 g1 ≠ k11Addr d2 s2 :=
  fun h => by have := congrArg Addr.region h; simp [gridFlagAddr, k11Addr] at this
theorem gridFlagAddr_ne_outAddr (r1 g1 r2 c2 : Fin 2) : gridFlagAddr r1 g1 ≠ outAddr r2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [gridFlagAddr, outAddr] at this

theorem k11Addr_ne_outAddr (d1 s1 r2 c2 : Fin 2) : k11Addr d1 s1 ≠ outAddr r2 c2 :=
  fun h => by have := congrArg Addr.region h; simp [k11Addr, outAddr] at this

/-! ## Segments with machine-checked `FootprintSound` -/

private theorem setView_self (σ : DistState) (a : Agent) : σ.setView a (σ.view a) = σ := by
  rw [DistState.setView_eq_setSubView, DistState.view_eq_subView]
  exact σ.setSubView_subView a

/-- Any memory-only update to global cells is realizable by `σ.setView (.cta c)`
(since every global cell is visible to every CTA by `ViewName.visible_global`). -/
private theorem globalUpdate_eq_setView (c : Cta) (σ σ' : DistState)
    (hRanks : σ'.numRanks = σ.numRanks)
    (hCtx : σ'.context = σ.context)
    (hNonVis : ∀ p, ¬ ViewName.Visible (.cta c) p → σ'.cell p = σ.cell p) :
    ∃ b, σ' = σ.setView (.cta c) b := by
  let b : BlockState := { σ.view (.cta c) with mem := fun name i => σ'.cell (ViewName.address (.cta c) name i) }
  refine ⟨b, ?_⟩
  have h1 : (σ.setView (.cta c) b).numRanks = σ.numRanks := rfl
  have h2 : (σ.setView (.cta c) b).cell = σ'.cell := by
    funext p
    by_cases hv : ViewName.Visible (.cta c) p
    · have hsub := σ.subView_mem_after_write (w := .cta c) (r := .cta c) (cw := c) (cr := c) rfl rfl b p hv hv
      rw [(σ.setSubView (.cta c) b).subView_mem_visible (a := .cta c) (c := c) rfl p hv] at hsub
      change (σ.setSubView (.cta c) b).cell p = σ'.cell p
      rw [hsub]
      simp only [b, ViewName.address_name]
    · change (σ.setSubView (.cta c) b).cell p = σ'.cell p
      rw [σ.cell_setSubView_of_not_visible (.cta c) b p hv, hNonVis p hv]
  have h3 : (σ.setView (.cta c) b).context = σ.context := by
    funext t
    by_cases ht : t = .cta c
    · subst ht
      have hreg : ((σ.setSubView (.cta c) b).subView (.cta c)).regs = (σ.context (.cta c)).regs := by
        rw [σ.subView_setSubView (a := .cta c) (c := c) rfl b]; rfl
      have hsame : (σ.setSubView (.cta c) b).context (.cta c) = σ.context (.cta c) := by
        have hself := congrArg (fun s : DistState => s.context (.cta c)) (σ.setSubView_subView (.cta c))
        exact hself
      exact hsame
    · exact σ.context_setSubView_ne ht b
  cases σ; cases σ'; dsimp only at hRanks hCtx h1 h2 h3
  subst hRanks; subst hCtx
  congr 1; exact h2.symm; exact h3.symm

/-- No-op segment used before emission-only phases. -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

private theorem sameLocal_putCell (a : Agent) (σ : DistState) (p : Addr) (v : MemCell) :
    DistState.SameLocal a σ (σ.putCell p v) := by
  unfold DistState.SameLocal
  cases a <;> rfl

private theorem sameLocal_putCell₂ (a : Agent) (σ : DistState) (p₁ p₂ : Addr) (v₁ v₂ : MemCell) :
    DistState.SameLocal a σ ((σ.putCell p₁ v₁).putCell p₂ v₂) := by
  unfold DistState.SameLocal
  cases a <;> rfl

private theorem sameLocal_putCell_both (a : Agent) {σ₁ σ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) (p₁ p₂ : Addr) (v₁ v₂ : MemCell) :
    DistState.SameLocal a (σ₁.putCell p₁ v₁) (σ₂.putCell p₂ v₂) := by
  have h1 := sameLocal_putCell a σ₁ p₁ v₁
  have h3 := sameLocal_putCell a σ₂ p₂ v₂
  unfold DistState.SameLocal at h h1 h3 ⊢
  rw [← h1, ← h3, ← h]

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound where
  frame σ σ' h := by cases h; intro _ _; rfl
  confined σ σ' h := by
    cases h
    exact ⟨⟨σ.view a, (setView_self σ a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine σ₁ σ₂ _ hloc := ⟨rfl, rfl, fun σ₁' hrun => by
    cases hrun; exact ⟨σ₂, rfl, (fun _ h => by cases h), hloc⟩⟩

/-- Producer post-GEMM BF16 store segment: writes both columns `c = 0, 1` to `gemmAddr r g s c`. -/
def prodStoreSeg (r g s : Fin 2) (v0 v1 : ℝ) : Segment where
  agent := prod r g s
  run σ := some ((σ.putCell (gemmAddr r g s 0) (.of .bf16 (some v0))).putCell
    (gemmAddr r g s 1) (.of .bf16 (some v1)))
  reads _ := ∅
  writes _ := {gemmAddr r g s 0, gemmAddr r g s 1}

theorem prodStoreSeg_footprintSound (r g s : Fin 2) (v0 v1 : ℝ) :
    (prodStoreSeg r g s v0 v1).FootprintSound where
  frame σ σ' h p hp := by
    cases h
    have h0 : p ≠ gemmAddr r g s 0 := fun e => hp (Or.inl e)
    have h1 : p ≠ gemmAddr r g s 1 := fun e => hp (Or.inr e)
    simp [DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
  confined σ σ' h := by
    cases h
    refine ⟨globalUpdate_eq_setView (prodCta r g s) σ _ rfl rfl (fun p hnv => ?_), fun a _ _ => ?_⟩
    · have h0 : p ≠ gemmAddr r g s 0 := fun e => hnv (e ▸ ViewName.visible_global _ _ _ _)
      have h1 : p ≠ gemmAddr r g s 1 := fun e => hnv (e ▸ ViewName.visible_global _ _ _ _)
      simp [DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
    · exact sameLocal_putCell₂ a σ _ _ _ _
  reads_determine σ₁ σ₂ _ hloc := ⟨rfl, rfl, fun σ₁' hrun => by
    cases hrun
    refine ⟨_, rfl, fun p hp => ?_, ?_⟩
    · rcases hp with rfl | rfl
      · have hne : gemmAddr r g s 0 ≠ gemmAddr r g s 1 := fun h => by cases (gemmAddr_inj h).2.2.2
        simp [DistState.putCell, Function.update_of_ne hne]
      · simp [DistState.putCell]
    · exact sameLocal_putCell_both _ (sameLocal_putCell_both _ hloc _ _ _ _) _ _ _ _⟩

/-- Producer plain counter reset segment (`tl.store(counter_ptr + group_id, 0)` at `:246`/`:327`). -/
def prodResetSeg (r g s : Fin 2) : Segment where
  agent := prod r g s
  run σ := some (σ.putCell (cntAddr r g) (.of .nat 0))
  reads _ := ∅
  writes _ := {cntAddr r g}

theorem prodResetSeg_footprintSound (r g s : Fin 2) :
    (prodResetSeg r g s).FootprintSound where
  frame σ σ' h p hp := by
    cases h
    have hne : p ≠ cntAddr r g := fun e => hp e
    simp [DistState.putCell, Function.update_of_ne hne]
  confined σ σ' h := by
    cases h
    refine ⟨globalUpdate_eq_setView (prodCta r g s) σ _ rfl rfl (fun p hnv => ?_), fun a _ _ => ?_⟩
    · have hne : p ≠ cntAddr r g := fun e => hnv (e ▸ ViewName.visible_global _ _ _ _)
      simp [DistState.putCell, Function.update_of_ne hne]
    · exact sameLocal_putCell a σ _ _
  reads_determine σ₁ σ₂ _ hloc := ⟨rfl, rfl, fun σ₁' hrun => by
    cases hrun
    refine ⟨_, rfl, fun p hp => ?_, ?_⟩
    · simp only [prodResetSeg, Set.mem_singleton_iff] at hp; subst hp; simp [DistState.putCell]
    · exact sameLocal_putCell_both _ hloc _ _ _ _⟩

/-- Read a finite real payload from a BF16 `MemCell`. -/
def readBF16Real? (c : MemCell) : Option ℝ :=
  match c.readAs .bf16 with
  | some (some x) => some x
  | _ => none

/-- Consumer top-k reduction + symmetric scatter segment (`cons r g`):
reads both local expert-slot rows `gemmAddr r g 0/1 c` (`c = 0, 1`), sums across slots,
and stores the subtotal into destination peer `g`'s symmetric buffer `symmAddr g r c`. -/
def consScatterSeg (r g : Fin 2) : Segment where
  agent := cons r g
  run σ :=
    match readBF16Real? (σ.cell (gemmAddr r g 0 0)), readBF16Real? (σ.cell (gemmAddr r g 1 0)),
          readBF16Real? (σ.cell (gemmAddr r g 0 1)), readBF16Real? (σ.cell (gemmAddr r g 1 1)) with
    | some a0, some b0, some a1, some b1 =>
        some ((σ.putCell (symmAddr g r 0) (.of .bf16 (some (a0 + b0)))).putCell
          (symmAddr g r 1) (.of .bf16 (some (a1 + b1))))
    | _, _, _, _ => none
  reads _ := {gemmAddr r g 0 0, gemmAddr r g 1 0, gemmAddr r g 0 1, gemmAddr r g 1 1}
  writes _ := {symmAddr g r 0, symmAddr g r 1}

theorem consScatterSeg_footprintSound (r g : Fin 2) :
    (consScatterSeg r g).FootprintSound where
  frame σ σ' h p hp := by
    simp only [consScatterSeg] at h hp
    split at h <;> try cases h
    have h0 : p ≠ symmAddr g r 0 := fun e => hp (Or.inl e)
    have h1 : p ≠ symmAddr g r 1 := fun e => hp (Or.inr e)
    simp [DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
  confined σ σ' h := by
    simp only [consScatterSeg] at h
    split at h <;> try cases h
    refine ⟨globalUpdate_eq_setView (consCta r g) σ _ rfl rfl (fun p hnv => ?_), fun a _ _ => ?_⟩
    · have h0 : p ≠ symmAddr g r 0 := fun e => hnv (e ▸ ViewName.visible_global _ _ _ _)
      have h1 : p ≠ symmAddr g r 1 := fun e => hnv (e ▸ ViewName.visible_global _ _ _ _)
      simp [DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
    · exact sameLocal_putCell₂ a σ _ _ _ _
  reads_determine σ₁ σ₂ hagree hloc := ⟨rfl, rfl, fun σ₁' hrun => by
    simp only [consScatterSeg] at hagree hrun ⊢
    have e00 : σ₂.cell (gemmAddr r g 0 0) = σ₁.cell (gemmAddr r g 0 0) :=
      (hagree _ (Or.inl rfl)).symm
    have e10 : σ₂.cell (gemmAddr r g 1 0) = σ₁.cell (gemmAddr r g 1 0) :=
      (hagree _ (Or.inr (Or.inl rfl))).symm
    have e01 : σ₂.cell (gemmAddr r g 0 1) = σ₁.cell (gemmAddr r g 0 1) :=
      (hagree _ (Or.inr (Or.inr (Or.inl rfl)))).symm
    have e11 : σ₂.cell (gemmAddr r g 1 1) = σ₁.cell (gemmAddr r g 1 1) :=
      (hagree _ (Or.inr (Or.inr (Or.inr rfl)))).symm
    rw [e00, e10, e01, e11]
    cases h00 : readBF16Real? (σ₁.cell (gemmAddr r g 0 0)) with
    | none => simp [h00] at hrun
    | some a0 =>
      cases h10 : readBF16Real? (σ₁.cell (gemmAddr r g 1 0)) with
      | none => simp [h00, h10] at hrun
      | some b0 =>
        cases h01 : readBF16Real? (σ₁.cell (gemmAddr r g 0 1)) with
        | none => simp [h00, h10, h01] at hrun
        | some a1 =>
          cases h11 : readBF16Real? (σ₁.cell (gemmAddr r g 1 1)) with
          | none => simp [h00, h10, h01, h11] at hrun
          | some b1 =>
            simp only [h00, h10, h01, h11, Option.some.injEq] at hrun ⊢
            subst hrun
            refine ⟨_, rfl, fun p hp => ?_, ?_⟩
            · rcases hp with rfl | rfl
              · have hne : symmAddr g r 0 ≠ symmAddr g r 1 := fun h => by cases (symmAddr_inj h).2.2
                simp [DistState.putCell, Function.update_of_ne hne]
              · simp [DistState.putCell]
            · exact sameLocal_putCell_both _ (sameLocal_putCell_both _ hloc _ _ _ _) _ _ _ _⟩

/-- Final host/reduce segment (`reduce r`): reads both peers' scattered subtotals
`symmAddr r 0/1 c` (`c = 0, 1`) and writes their cross-rank sum into `outAddr r c`. -/
def redSumSeg (r : Fin 2) : Segment where
  agent := reduce r
  run σ :=
    match readBF16Real? (σ.cell (symmAddr r 0 0)), readBF16Real? (σ.cell (symmAddr r 1 0)),
          readBF16Real? (σ.cell (symmAddr r 0 1)), readBF16Real? (σ.cell (symmAddr r 1 1)) with
    | some a0, some b0, some a1, some b1 =>
        some ((σ.putCell (outAddr r 0) (.of .bf16 (some (a0 + b0)))).putCell
          (outAddr r 1) (.of .bf16 (some (a1 + b1))))
    | _, _, _, _ => none
  reads _ := {symmAddr r 0 0, symmAddr r 1 0, symmAddr r 0 1, symmAddr r 1 1}
  writes _ := {outAddr r 0, outAddr r 1}

theorem redSumSeg_footprintSound (r : Fin 2) :
    (redSumSeg r).FootprintSound where
  frame σ σ' h p hp := by
    simp only [redSumSeg] at h hp
    split at h <;> try cases h
    have h0 : p ≠ outAddr r 0 := fun e => hp (Or.inl e)
    have h1 : p ≠ outAddr r 1 := fun e => hp (Or.inr e)
    simp [DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
  confined σ σ' h := by
    simp only [redSumSeg] at h
    split at h <;> try cases h
    refine ⟨globalUpdate_eq_setView (redCta r) σ _ rfl rfl (fun p hnv => ?_), fun a _ _ => ?_⟩
    · have h0 : p ≠ outAddr r 0 := fun e => hnv (e ▸ ViewName.visible_global _ _ _ _)
      have h1 : p ≠ outAddr r 1 := fun e => hnv (e ▸ ViewName.visible_global _ _ _ _)
      simp [DistState.putCell, Function.update_of_ne h1, Function.update_of_ne h0]
    · exact sameLocal_putCell₂ a σ _ _ _ _
  reads_determine σ₁ σ₂ hagree hloc := ⟨rfl, rfl, fun σ₁' hrun => by
    simp only [redSumSeg] at hagree hrun ⊢
    have e00 : σ₂.cell (symmAddr r 0 0) = σ₁.cell (symmAddr r 0 0) :=
      (hagree _ (Or.inl rfl)).symm
    have e10 : σ₂.cell (symmAddr r 1 0) = σ₁.cell (symmAddr r 1 0) :=
      (hagree _ (Or.inr (Or.inl rfl))).symm
    have e01 : σ₂.cell (symmAddr r 0 1) = σ₁.cell (symmAddr r 0 1) :=
      (hagree _ (Or.inr (Or.inr (Or.inl rfl)))).symm
    have e11 : σ₂.cell (symmAddr r 1 1) = σ₁.cell (symmAddr r 1 1) :=
      (hagree _ (Or.inr (Or.inr (Or.inr rfl)))).symm
    rw [e00, e10, e01, e11]
    cases h00 : readBF16Real? (σ₁.cell (symmAddr r 0 0)) with
    | none => simp [h00] at hrun
    | some a0 =>
      cases h10 : readBF16Real? (σ₁.cell (symmAddr r 1 0)) with
      | none => simp [h00, h10] at hrun
      | some b0 =>
        cases h01 : readBF16Real? (σ₁.cell (symmAddr r 0 1)) with
        | none => simp [h00, h10, h01] at hrun
        | some a1 =>
          cases h11 : readBF16Real? (σ₁.cell (symmAddr r 1 1)) with
          | none => simp [h00, h10, h01, h11] at hrun
          | some b1 =>
            simp only [h00, h10, h01, h11, Option.some.injEq] at hrun ⊢
            subst hrun
            refine ⟨_, rfl, fun p hp => ?_, ?_⟩
            · rcases hp with rfl | rfl
              · have hne : outAddr r 0 ≠ outAddr r 1 := fun h => by cases (outAddr_inj h).2
                simp [DistState.putCell, Function.update_of_ne hne]
              · simp [DistState.putCell]
            · exact sameLocal_putCell_both _ (sameLocal_putCell_both _ hloc _ _ _ _) _ _ _ _⟩

/-! ## Emissions, program counters, and 14-actor `Dist.Launch` -/

/-- Atomic increment by 1 on a natural-valued counter cell. -/
def addOne : MemCell → MemCell
  | c => match c.readAs .nat with
         | some n => .of .nat (n + 1)
         | none => c

/-- Producer counter RMW emission (`:243`/`:324`), repaired to `.acqRel` when `repair = true`. -/
def prodRmwEmit (repair : Bool) (r g s : Fin 2) : Emission :=
  ⟨prod r g s, .access .update (cntAddr r g) (.atomic .gpu (if repair then .acqRel else .release)), .update addOne⟩

/-- Last-arriving producer flag publication (`:326`, system-release SET 1 on `gemm_done_flag[g]`). -/
def prodSetEmit (r g s : Fin 2) : Emission :=
  ⟨prod r g s, .bump ⟨.word (flagAddr r g), .set, 1, .atomic .sys .release⟩, .noValue⟩

/-- Consumer GPU-acquire wait on local `gemm_done_flag[g]` (`a2aReady` `:583`). -/
def consWaitEmit (r g : Fin 2) : Emission :=
  ⟨cons r g, .wait (.word (flagAddr r g)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

/-- Consumer GPU-release grid-barrier arrival signal for `(r, g)`. -/
def gridSigEmit (r g : Fin 2) : Emission :=
  ⟨cons r g, .bump ⟨.word (gridFlagAddr r g), .set, 1, .atomic .gpu .release⟩, .noValue⟩

/-- Reduce CTA GPU-acquire grid-barrier wait for local consumer `(r, g)`. -/
def redWaitGridEmit (r g : Fin 2) : Emission :=
  ⟨reduce r, .wait (.word (gridFlagAddr r g)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

/-- K11 release CAS head: wait `0` (relaxed) on peer's `symm_barrier` slot. -/
def k11RelWait (r : Fin 2) : Emission :=
  ⟨reduce r, .wait (.word (k11Addr (otherRank r) r)) .eq 0 (.atomic .sys .relaxed), .noValue⟩

/-- K11 release CAS tail: set `1` (sys-release) on peer's `symm_barrier` slot. -/
def k11RelSet (r : Fin 2) : Emission :=
  ⟨reduce r, .bump ⟨.word (k11Addr (otherRank r) r), .set, 1, .atomic .sys .release⟩, .noValue⟩

/-- K11 acquire-reset CAS head: wait `1` (sys-acquire) on own `symm_barrier` slot. -/
def k11AcqWait (r : Fin 2) : Emission :=
  ⟨reduce r, .wait (.word (k11Addr r (otherRank r))) .eq 1 (.atomic .sys .acquire), .noValue⟩

/-- K11 acquire-reset CAS tail: reset `0` (sys-relaxed) on own `symm_barrier` slot (reuse!). -/
def k11AcqReset (r : Fin 2) : Emission :=
  ⟨reduce r, .bump ⟨.word (k11Addr r (otherRank r)), .set, 0, .atomic .sys .relaxed⟩, .noValue⟩

/-- Program counter across all 14 actors. -/
inductive PC where
  | prodStore
  | prodSet
  | prodReset
  | prodFinish
  | consWait
  | consScatter
  | consFinish
  | redWaitGrid (g : Fin 2)
  | redK11Rel
  | redK11Acq
  | redSum
  deriving DecidableEq

/-- Producer continuation after counter RMW: last arriver (`old = 1`) publishes & resets. -/
def prodAfterRmw (vals : List (Option MemCell)) : PC :=
  match vals with
  | [some c] => if c.readAs .nat = some 1 then .prodSet else .prodFinish
  | _ => .prodFinish

def prodProg (repair : Bool) (r g s : Fin 2) (v0 v1 : ℝ) : AgentProgram PC where
  segment
    | .prodStore => prodStoreSeg r g s v0 v1
    | .prodReset => prodResetSeg r g s
    | _ => idleSeg (prod r g s)
  next
    | .prodStore, _ => .emitGroup (prodRmwEmit repair r g s) [] prodAfterRmw
    | .prodSet, _ => .emitGroup (prodSetEmit r g s) [] (fun _ => .prodReset)
    | .prodReset, _ => .finish
    | _, _ => .finish

def consProg (r g : Fin 2) : AgentProgram PC where
  segment
    | .consScatter => consScatterSeg r g
    | _ => idleSeg (cons r g)
  next
    | .consWait, _ => .emitGroup (consWaitEmit r g) [] (fun _ => .consScatter)
    | .consScatter, _ => .emitGroup (gridSigEmit r g) [] (fun _ => .consFinish)
    | _, _ => .finish

def redProg (r : Fin 2) : AgentProgram PC where
  segment
    | .redSum => redSumSeg r
    | _ => idleSeg (reduce r)
  next
    | .redWaitGrid g, _ =>
        .emitGroup (redWaitGridEmit r g) [] (fun _ => if g.val = 0 then .redWaitGrid 1 else .redK11Rel)
    | .redK11Rel, _ => .emitGroup (k11RelWait r) [k11RelSet r] (fun _ => .redK11Acq)
    | .redK11Acq, _ => .emitGroup (k11AcqWait r) [k11AcqReset r] (fun _ => .redSum)
    | .redSum, _ => .finish
    | _, _ => .finish

def otherProg (a : Agent) : AgentProgram PC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Exact actor lookup helpers (avoiding non-computable `Classical.dec`). -/
def prodLookup : Agent → Option (Fin 2 × Fin 2 × Fin 2)
  | .cta ⟨r, [0, g, s]⟩ =>
      if hr : r < 2 then if hg : g < 2 then if hs : s < 2 then
        some (⟨r, hr⟩, ⟨g, hg⟩, ⟨s, hs⟩)
      else none else none else none
  | _ => none

def consLookup : Agent → Option (Fin 2 × Fin 2)
  | .cta ⟨r, [1, g, 0]⟩ =>
      if hr : r < 2 then if hg : g < 2 then some (⟨r, hr⟩, ⟨g, hg⟩) else none else none
  | _ => none

def redLookup : Agent → Option (Fin 2)
  | .cta ⟨r, [2, 0, 0]⟩ => if hr : r < 2 then some ⟨r, hr⟩ else none
  | _ => none

theorem prodLookup_prod (r g s : Fin 2) : prodLookup (prod r g s) = some (r, g, s) := by
  simp [prodLookup, prod, prodCta, r.isLt, g.isLt, s.isLt]

theorem prodLookup_cons (r g : Fin 2) : prodLookup (cons r g) = none := by
  simp [prodLookup, cons, consCta]

theorem prodLookup_red (r : Fin 2) : prodLookup (reduce r) = none := by
  simp [prodLookup, reduce, redCta]

theorem consLookup_cons (r g : Fin 2) : consLookup (cons r g) = some (r, g) := by
  simp [consLookup, cons, consCta, r.isLt, g.isLt]

theorem consLookup_red (r : Fin 2) : consLookup (reduce r) = none := by
  simp [consLookup, reduce, redCta]

theorem redLookup_red (r : Fin 2) : redLookup (reduce r) = some r := by
  simp [redLookup, reduce, redCta, r.isLt]

theorem prodLookup_eq_some {a : Agent} {r g s : Fin 2}
    (h : prodLookup a = some (r, g, s)) : a = prod r g s := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pid⟩
    cases pid with
    | nil => simp [prodLookup] at h
    | cons p0 rest =>
      cases p0 with
      | zero =>
        cases rest with
        | nil => simp [prodLookup] at h
        | cons p1 rest1 =>
          cases rest1 with
          | nil => simp [prodLookup] at h
          | cons p2 rest2 =>
            cases rest2 with
            | nil =>
              simp only [prodLookup] at h
              by_cases hr : rk < 2
              · simp only [hr, ↓reduceDIte] at h
                by_cases hg : p1 < 2
                · simp only [hg, ↓reduceDIte] at h
                  by_cases hs : p2 < 2
                  · simp only [hs, ↓reduceDIte, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨rfl, rfl, rfl⟩ := h; rfl
                  · simp [hs] at h
                · simp [hg] at h
              · simp [hr] at h
            | cons _ _ => simp [prodLookup] at h
      | succ _ => simp [prodLookup] at h
  | _ => simp [prodLookup] at h

theorem consLookup_eq_some {a : Agent} {r g : Fin 2}
    (h : consLookup a = some (r, g)) : a = cons r g := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pid⟩
    cases pid with
    | nil => simp [consLookup] at h
    | cons p0 rest =>
      cases p0 with
      | zero => simp [consLookup] at h
      | succ p0' =>
        cases p0' with
        | zero =>
          cases rest with
          | nil => simp [consLookup] at h
          | cons p1 rest1 =>
            cases rest1 with
            | nil => simp [consLookup] at h
            | cons p2 rest2 =>
              cases p2 with
              | zero =>
                cases rest2 with
                | nil =>
                  simp only [consLookup] at h
                  by_cases hr : rk < 2
                  · simp only [hr, ↓reduceDIte] at h
                    by_cases hg : p1 < 2
                    · simp only [hg, ↓reduceDIte, Option.some.injEq, Prod.mk.injEq] at h
                      obtain ⟨rfl, rfl⟩ := h; rfl
                    · simp [hg] at h
                  · simp [hr] at h
                | cons _ _ => simp [consLookup] at h
              | succ _ => simp [consLookup] at h
        | succ _ => simp [consLookup] at h
  | _ => simp [consLookup] at h

theorem redLookup_eq_some {a : Agent} {r : Fin 2}
    (h : redLookup a = some r) : a = reduce r := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pid⟩
    cases pid with
    | nil => simp [redLookup] at h
    | cons p0 rest =>
      cases p0 with
      | zero => simp [redLookup] at h
      | succ p0' =>
        cases p0' with
        | zero => simp [redLookup] at h
        | succ p0'' =>
          cases p0'' with
          | zero =>
            cases rest with
            | nil => simp [redLookup] at h
            | cons p1 rest1 =>
              cases p1 with
              | zero =>
                cases rest1 with
                | nil => simp [redLookup] at h
                | cons p2 rest2 =>
                  cases p2 with
                  | zero =>
                    cases rest2 with
                    | nil =>
                      simp only [redLookup] at h
                      by_cases hr : rk < 2
                      · simp only [hr, ↓reduceDIte, Option.some.injEq] at h
                        subst h; rfl
                      · simp [hr] at h
                    | cons _ _ => simp [redLookup] at h
                  | succ _ => simp [redLookup] at h
              | succ _ => simp [redLookup] at h
          | succ _ => simp [redLookup] at h
  | _ => simp [redLookup] at h

/-- Complete 14-actor D4 full-mesh `Dist.Launch`, parameterized by `repair : Bool`,
`reach : ShmemReach`, `w : CellWrites`, and post-GEMM input values `vals r g s c`. -/
def launch (repair : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) : Launch PC where
  program a :=
    match prodLookup a with
    | some (r, g, s) => prodProg repair r g s (vals r g s 0) (vals r g s 1)
    | none =>
      match consLookup a with
      | some (r, g) => consProg r g
      | none =>
        match redLookup a with
        | some r => redProg r
        | none => otherProg a
  start a :=
    match prodLookup a with
    | some _ => some .prodStore
    | none =>
      match consLookup a with
      | some _ => some .consWait
      | none =>
        match redLookup a with
        | some _ => some (.redWaitGrid 0)
        | none => none
  symm := isSymm
  reach := reach
  gridRank _ := 3
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem launch_prog_prod (repair reach w vals r g s) :
    (launch repair reach w vals).program (prod r g s) =
      prodProg repair r g s (vals r g s 0) (vals r g s 1) := by
  simp [launch, prodLookup_prod]

theorem launch_prog_cons (repair reach w vals r g) :
    (launch repair reach w vals).program (cons r g) = consProg r g := by
  simp [launch, prodLookup_cons, consLookup_cons]

theorem launch_prog_red (repair reach w vals r) :
    (launch repair reach w vals).program (reduce r) = redProg r := by
  simp [launch, prodLookup_red, consLookup_red, redLookup_red]

theorem launch_start_prod (repair reach w vals r g s) :
    (launch repair reach w vals).start (prod r g s) = some .prodStore := by
  simp [launch, prodLookup_prod]

theorem launch_start_cons (repair reach w vals r g) :
    (launch repair reach w vals).start (cons r g) = some .consWait := by
  simp [launch, prodLookup_cons, consLookup_cons]

theorem launch_start_red (repair reach w vals r) :
    (launch repair reach w vals).start (reduce r) = some (.redWaitGrid 0) := by
  simp [launch, prodLookup_red, consLookup_red, redLookup_red]

theorem launch_start_other (repair reach w vals a)
    (hP : ∀ r g s, a ≠ prod r g s) (hC : ∀ r g, a ≠ cons r g) (hR : ∀ r, a ≠ reduce r) :
    (launch repair reach w vals).start a = none := by
  simp only [launch]
  cases hp : prodLookup a with
  | some u => exact (hP u.1 u.2.1 u.2.2 (prodLookup_eq_some hp)).elim
  | none =>
    cases hc : consLookup a with
    | some u => exact (hC u.1 u.2 (consLookup_eq_some hc)).elim
    | none =>
      cases hr : redLookup a with
      | some r => exact (hR r (redLookup_eq_some hr)).elim
      | none => rfl

/-- Initial cleared-flag precondition for one D4 full-mesh invocation:
all producer counters, producer ready flags, local grid-barrier flags, and
K11 symmetric barrier slots start at natural `0`. -/
structure ClearedD4Flags (s : DistState) : Prop where
  cntZero : ∀ r g : Fin 2, s.cell (cntAddr r g) = .of .nat 0
  flagZero : ∀ r g : Fin 2, s.cell (flagAddr r g) = .of .nat 0
  gridFlagZero : ∀ r g : Fin 2, s.cell (gridFlagAddr r g) = .of .nat 0
  k11Zero : ∀ d src : Fin 2, s.cell (k11Addr d src) = .of .nat 0

/-! ## `SoundLaunch` proof (hand-built model; `#print_trust_assumptions` prints `none`) -/

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem history_owner_eq_program {repair reach w vals s sched f}
    (run : Run (launch repair reach w vals) ((launch repair reach w vals).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
  have go {c1 c2 cs} (h : (∀ occ ∈ c1.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c1.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a))
      (r : Run (launch repair reach w vals) c1 cs c2) :
      (∀ occ ∈ c2.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c2.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
    induction r with
    | nil => exact h
    | cons stp _ ih =>
      apply ih
      cases stp with
      | @segment a pc seg mem atPC code owner _ _ =>
        refine ⟨fun occ hocc a' ha' => ?_, fun a' e es k hpc x hx => ?_⟩
        · simp only [List.mem_append, List.mem_singleton] at hocc
          rcases hocc with h1 | rfl
          · exact h.1 occ h1 a' ha'
          · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢; exact ha'
        · by_cases heq : a' = a
          · subst heq; simp only [Function.update_self] at hpc
            simp only [launch] at hpc
            cases hp : prodLookup a' with
            | some u =>
              rw [hp] at hpc
              cases pc <;> simp [prodProg, Next.cursor] at hpc
              · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (prodLookup_eq_some hp).symm
              · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (prodLookup_eq_some hp).symm
            | none =>
              rw [hp] at hpc
              cases hc : consLookup a' with
              | some u =>
                rw [hc] at hpc
                cases pc <;> simp [consProg, Next.cursor] at hpc
                · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (consLookup_eq_some hc).symm
                · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (consLookup_eq_some hc).symm
              | none =>
                rw [hc] at hpc
                cases hr : redLookup a' with
                | some r =>
                  rw [hr] at hpc
                  cases pc <;> simp [redProg, Next.cursor] at hpc
                  · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (redLookup_eq_some hr).symm
                  · obtain ⟨rfl, rfl, _⟩ := hpc; simp [k11RelWait, k11RelSet] at hx
                    rcases hx with rfl | rfl <;> exact (redLookup_eq_some hr).symm
                  · obtain ⟨rfl, rfl, _⟩ := hpc; simp [k11AcqWait, k11AcqReset] at hx
                    rcases hx with rfl | rfl <;> exact (redLookup_eq_some hr).symm
                | none => rw [hr] at hpc; simp [otherProg, Next.cursor] at hpc
          · simp only [Function.update_of_ne heq] at hpc
            exact h.2 a' e es k hpc x hx
      | @fire a e es k final vals' atPC _ events =>
        have hown : ∀ x ∈ e :: es, x.actor = a := h.2 a e es k atPC
        have hhist : ∀ occ ∈ final.history, ∀ a', occ.program? = some a' → occ.owner = a' := by
          have hg : ∀ {m1 m2 xs vs}, FireGroup (launch repair reach w vals) a m1 xs m2 vs →
              (∀ occ ∈ m1.history, ∀ a', occ.program? = some a' → occ.owner = a') →
              (∀ x ∈ xs, x.actor = a) →
              (∀ occ ∈ m2.history, ∀ a', occ.program? = some a' → occ.owner = a') := by
            intro m1 m2 xs vs fg
            induction fg with
            | nil _ => intro h1 _; exact h1
            | cons _ _ _ _ _ ihr =>
              intro h1 hxs
              apply ihr _ (fun y hy => hxs y (List.mem_cons_of_mem _ hy))
              intro occ hocc a' ha'
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with ho | rfl
              · exact h1 occ ho a' ha'
              · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢
                rw [← ha']; exact hxs _ List.mem_cons_self
          exact hg events h.1 hown
        refine ⟨hhist, fun a' e' es' k' hpc x hx => ?_⟩
        by_cases heq : a' = a
        · subst heq; simp [Function.update_self] at hpc
        · simp only [Function.update_of_ne heq] at hpc
          exact h.2 a' e' es' k' hpc x hx
      | @deliver pre post o b old _ _ _ _ _ _ _ =>
        refine ⟨fun occ hocc a' ha' => ?_, h.2⟩
        simp only [List.mem_append, List.mem_singleton] at hocc
        rcases hocc with h1 | rfl
        · exact h.1 occ h1 a' ha'
        · simp [Occurrence.program?] at ha'
  refine go ⟨(fun _ h => by cases h), fun a e es k hpc => ?_⟩ run
  simp only [Launch.initial, launch] at hpc
  cases prodLookup a <;> cases consLookup a <;> cases redLookup a <;> simp at hpc

/-- `launch repair reach w vals` satisfies the signed `SoundLaunch` contract for both
`repair = true` and `repair = false`, every `reach : ShmemReach`, every `w : CellWrites`,
and arbitrary post-GEMM real values `vals`. -/
theorem sound_launch (repair : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) :
    SoundLaunch (launch repair reach w vals) where
  localNext a pc σ τ _ _ := by
    simp only [launch]
    cases prodLookup a with
    | some _ => cases pc <;> rfl
    | none =>
      cases consLookup a with
      | some _ => cases pc <;> rfl
      | none =>
        cases redLookup a with
        | some _ => cases pc <;> rfl
        | none => rfl
  footprints a pc := by
    simp only [launch]
    cases prodLookup a with
    | some u =>
      cases pc <;> first | exact prodStoreSeg_footprintSound _ _ _ _ _ | exact prodResetSeg_footprintSound _ _ _ | exact idleSeg_footprintSound _
    | none =>
      cases consLookup a with
      | some u =>
        cases pc <;> first | exact consScatterSeg_footprintSound _ _ | exact idleSeg_footprintSound _
      | none =>
        cases redLookup a with
        | some r =>
          cases pc <;> first | exact redSumSeg_footprintSound _ | exact idleSeg_footprintSound _
        | none => exact idleSeg_footprintSound _
  pidLength a c hst hcta := by
    simp only [launch] at hst ⊢
    cases hp : prodLookup a with
    | some u =>
      have ha := prodLookup_eq_some hp; subst ha
      simp [prod, prodCta, Agent.cta?] at hcta; subst hcta; rfl
    | none =>
      rw [hp] at hst
      cases hc : consLookup a with
      | some u =>
        have ha := consLookup_eq_some hc; subst ha
        simp [cons, consCta, Agent.cta?] at hcta; subst hcta; rfl
      | none =>
        rw [hc] at hst
        cases hr : redLookup a with
        | some r =>
          have ha := redLookup_eq_some hr; subst ha
          simp [reduce, redCta, Agent.cta?] at hcta; subst hcta; rfl
        | none => rw [hr] at hst; simp at hst
  groups a pc s h t k hnext := by
    simp only [launch] at hnext
    cases hp : prodLookup a with
    | some u =>
      have ha := prodLookup_eq_some hp; subst ha
      rw [hp] at hnext
      cases pc <;> simp [prodProg] at hnext
      · obtain ⟨rfl, rfl, _⟩ := hnext
        exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
      · obtain ⟨rfl, rfl, _⟩ := hnext
        exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
    | none =>
      rw [hp] at hnext
      cases hc : consLookup a with
      | some u =>
        have ha := consLookup_eq_some hc; subst ha
        rw [hc] at hnext
        cases pc <;> simp [consProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
      | none =>
        rw [hc] at hnext
        cases hr : redLookup a with
        | some r =>
          have ha := redLookup_eq_some hr; subst ha
          rw [hr] at hnext
          cases pc <;> simp [redProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext
            exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            refine ⟨Or.inr ⟨reduce r, k11Addr (otherRank r) r, 0, 1, .sys, .relaxed, .release, rfl, rfl, rfl, rfl⟩,
              fun x hx => by simp [k11RelWait, k11RelSet] at hx; rcases hx with rfl | rfl <;> exact actor_within_self _⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext
            refine ⟨Or.inr ⟨reduce r, k11Addr r (otherRank r), 1, 0, .sys, .acquire, .relaxed, rfl, rfl, rfl, rfl⟩,
              fun x hx => by simp [k11AcqWait, k11AcqReset] at hx; rcases hx with rfl | rfl <;> exact actor_within_self _⟩
        | none => rw [hr] at hnext; simp [otherProg] at hnext
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have hown := (history_owner_eq_program run).1
    rw [hown x hx a hpx, hown y hy a hpy]
    exact Or.inl (actor_within_self a)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpx hpy := by
    have hown := (history_owner_eq_program run).1
    have ha := hown x hx a hpx
    have hb := hown y hy b hpy
    rw [← ha, hox, ← hoy, hb]
  rosters s sched f run := by
    apply Launch.BarrierFree.rosters (l := launch repair reach w vals) _ s sched f run
    intro e he
    rcases he with ⟨a, pc, st, h, t, k, hnext, hx⟩
    simp only [launch] at hnext
    cases hp : prodLookup a with
    | some u =>
      rw [hp] at hnext; cases pc <;> simp [prodProg] at hnext
      · obtain ⟨rfl, rfl, _⟩ := hnext; simp [prodRmwEmit] at hx; subst hx
        exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
      · obtain ⟨rfl, rfl, _⟩ := hnext; simp [prodSetEmit] at hx; subst hx
        exact ⟨fun _ hb => by simp [Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
          fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
    | none =>
      rw [hp] at hnext
      cases hc' : consLookup a with
      | some u =>
        rw [hc'] at hnext; cases pc <;> simp [consProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext; simp [consWaitEmit] at hx; subst hx
          exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext; simp [gridSigEmit] at hx; subst hx
          exact ⟨fun _ hb => by simp [Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
            fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
      | none =>
        rw [hc'] at hnext
        cases hr : redLookup a with
        | some r =>
          rw [hr] at hnext; cases pc <;> simp [redProg] at hnext
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp [redWaitGridEmit] at hx; subst hx
            exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp [k11RelWait, k11RelSet] at hx
            rcases hx with rfl | rfl
            · exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
            · exact ⟨fun _ hb => by simp [Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
          · obtain ⟨rfl, rfl, _⟩ := hnext; simp [k11AcqWait, k11AcqReset] at hx
            rcases hx with rfl | rfl
            · exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
            · exact ⟨fun _ hb => by simp [Event.bump?] at hb; subst hb; simp [Counter.IsBarrier],
                fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
        | none => rw [hr] at hnext; simp [otherProg] at hnext

#axiomsClean sound_launch
#print_trust_assumptions sound_launch

end
end VeriTile.Bench.MoeReduceRS.Distributed
