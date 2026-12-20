import bench.dist.moe.allgather_group_gemm.Proofs.Grid
import bench.dist.tutorials.T04.Proofs.QuantFinalMemory

/-! The whole launch of the quoted fixed `allgather_group_gemm` consumer (K-M.11, #190, step 4,
owner decision 2026-12-10 item 10, #190-Q4 (a)).

The launch is built on the K8/K9 pattern `pureGridLaunch` (`T04/Proofs/QuantFinalMemory.lean`):
one CTA agent per program `pid < num_block_m * cdiv(N, BLOCK_SIZE_N)` on one rank, each running
the consumer's code as one segment. That code (`consumerStmts`) is the lowered body with the CTA
barrier site erased: the top code, then the early-return branch as a `Stmt.ifThen` around the
code before and after the barrier (`source_launch_body` checks the node shape by `rfl`). The
frontend's launch of the complete body across that barrier site (post-#1432 `agentProgramLocal` /
`Cursor.prepare` / `Cursor.resume`), its full 6-part distributed judgment, and its cell-for-cell
correspondence with `consumerLaunch` are proved in `Proofs/BarrierSite.lean`.

On this launch the file proves, for every schedule: `SoundLaunch`, `DRF`, fault freedom,
`ImplementsAll` against the output specification, `CanCompleteFromEveryPrefix` and
`Completes` (`consumer_launch`). The DRF argument: each CTA writes only the C cells `Stores`
names for its tile (`cta_foot`), `grid_cell_unique`'s `stores_disjoint` makes these disjoint
across programs, and every read is in an input buffer (`LaunchBuffers.out_ne`). The named
premises stay `Gathered` (#190-Q1 (a), registered as A20 `d6_fixed_allgather_gathered`),
`RoutingTables` (#190-Q3 (a), #1446) and `HostLaunch` (#190-Q2 (b1)), with the int32 scope limit
stated at `HostLaunch`. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## The launch -/

/-- The consumer's code for one CTA with the CTA barrier site (fixed listing 581) erased: the
top code (559–566), then the early return (568–569) as a branch around the code before
(571–580) and after (583–599) the barrier. -/
def consumerStmts (a b c sorted experts tiled ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) : List Stmt :=
  topStmts ntiles BN G N ++
    [.ifThen (.ref .bool [] topCond)
      (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak ++
        postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)]

/-- The quoted consumer lowers to the top code and one branch whose then body is the code
before the barrier, the barrier site and the code after it, with an empty else body.
`consumerStmts` is this body with the site erased. -/
theorem source_launch_body (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK GSM TOPK : Nat) (M N K sam sak sbe sbk sbn scm scn : Int) :
    ∃ site, (Fixed.kernel a b c bar sorted experts tiled segS segE ntiles BM BN BK GSM TOPK
      M N K sam sak sbe sbk sbn scm scn).nodes =
      [.code (topStmts ntiles BN GSM N),
       .branch topCond [.code (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak), .site site,
         .code (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)] []] :=
  ⟨_, rfl⟩

/-- The whole launch on rank `rank`: program `p < gridSize` is the CTA `(rank, [p])` and runs
`consumerStmts`; every other agent does nothing (`pureGridLaunch`). -/
noncomputable def consumerLaunch (a b c sorted experts tiled ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) : Launch Unit :=
  pureGridLaunch (consumerStmts a b c sorted experts tiled ntiles BM BN BK G TOPK M N K sam sak sbe
    sbk sbn scm scn) rank gridSize symm reach w

/-- Named premise on the launch's buffers: each is an ordinary buffer name (device memory of
the launching rank), and the output `c` is a different buffer than every input. The host does
not check this. It holds for calls through the public entry `ag_group_gemm`, which allocates
`c` fresh with `torch.empty` (fixed listing 418–422); the inputs are `torch.empty` device
tensors too (431, 183, 218, 219, 222) or the caller's weight `b`. It is not established for a
direct call of `rowise_ag_scatter_group_gemm_dispatcher` (436), which takes `c` from its
caller. -/
structure LaunchBuffers (a b c sorted experts tiled ntiles : RegionName) : Prop where
  plain : ∀ r ∈ [a, b, c, sorted, experts, tiled, ntiles], PlainRegion r
  out_ne : c ∉ [a, b, sorted, experts, tiled, ntiles]

/-- The input buffers the consumer reads. -/
def Inputs (a b sorted experts tiled ntiles r : RegionName) : Prop :=
  r = a ∨ r = b ∨ r = sorted ∨ r = experts ∨ r = tiled ∨ r = ntiles

/-! ## Footprints of one CTA -/

theorem stmtsFoot_append (l1 l2 : List Stmt) {s s' : BlockState} (h : stepStmts l1 s = some s') :
    stmtsFoot (l1 ++ l2) s = Foot.seq (stmtsFoot l1 s) (stmtsFoot l2 s') := by
  induction l1 generalizing s with
  | nil =>
    rw [stepStmts.nil] at h
    cases h
    simp [stmtsFoot, Foot.seq]
  | cons st rest ih =>
    cases hst : stepStmt st s with
    | none => unfold stepStmts at h; rw [hst] at h; cases h
    | some s1 =>
      rw [stepStmts.cons_some hst] at h
      rw [List.cons_append, stmtsFoot_cons_some hst, stmtsFoot_cons_some hst, ih h]
      simp [Foot.seq, Set.union_assoc]

/-- The top code reads only `ntiles_pad[0]` and writes nothing, from every state. -/
theorem top_foot (ntiles : RegionName) (BN G : Nat) (N : Int) (s : BlockState) :
    (stmtsFoot (topStmts ntiles BN G N) s).1 ⊆ {x | x.1 = ntiles} ∧
      (stmtsFoot (topStmts ntiles BN G N) s).2 = ∅ := by
  have h := stmtsFoot_inv (Q := {x : BlockCell | x.1 = ntiles}) (I := fun _ => True)
    (topStmts ntiles BN G N) ?_ s trivial
  · exact ⟨h.1, h.2.1⟩
  · intro st hst t _
    simp only [topStmts, List.mem_cons, List.not_mem_nil, or_false] at hst
    refine ⟨fun x hx => ?_, ?_, fun _ _ => trivial⟩
    · rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals simp only [stmtFoot] at hx
      all_goals (try simp only [opReads, Set.mem_union, Set.mem_empty_iff_false, or_self, or_false,
        false_or] at hx)
      obtain ⟨_, _, _, _, rfl⟩ := hx
      rfl
    · rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [stmtFoot]

/-- The code before the barrier reads only the three routing tables and writes nothing, from
every state. -/
theorem pre_foot (a sorted experts tiled : RegionName) (BM BN BK TOPK : Nat) (M N sam sak : Int)
    (s : BlockState) :
    (stmtsFoot (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s).1 ⊆
        {x | x.1 = tiled ∨ x.1 = sorted ∨ x.1 = experts} ∧
      (stmtsFoot (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s).2 = ∅ := by
  have h := stmtsFoot_inv (Q := {x : BlockCell | x.1 = tiled ∨ x.1 = sorted ∨ x.1 = experts})
    (I := fun _ => True) (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) ?_ s trivial
  · exact ⟨h.1, h.2.1⟩
  · intro st hst t _
    simp only [preStmts, List.mem_cons, List.not_mem_nil, or_false] at hst
    refine ⟨fun x hx => ?_, ?_, fun _ _ => trivial⟩
    · rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      all_goals simp only [stmtFoot] at hx
      all_goals (try simp only [opReads, Set.mem_union, Set.mem_empty_iff_false, or_self, or_false,
        false_or] at hx)
      · obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inl rfl
      · obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inr (Or.inl rfl)
      · rcases hx with hx | hx <;> (repeat unfold opReads at hx) <;> simp at hx
      · obtain ⟨_, _, _, _, rfl⟩ := hx; exact Or.inr (Or.inr rfl)
    · rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [stmtFoot]

/-- One CTA's footprint (step 4, DRF). Program `pid` of the grid reads only the input buffers
and writes only the C cells that `Stores` names for its tile `swizzle_2d(pid, …)`; a program
whose tile is not running writes nothing. The tables are read from the CTA's view before the
launch. -/
theorem cta_foot (sp : BlockState) (g : Shape) (a b c sorted experts tiled ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm pid ntp : Nat) (expertOf : Nat → Nat)
    (host : HostLaunch g BN G N scm scn)
    (hpid : sp.pids 0 = pid) (hnp : sp.numPids 0 = nbm * ((N + BN - 1) / BN))
    (hlt : pid < nbm * ((N + BN - 1) / BN))
    (hntp : tbl sp ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl sp tiled) (tbl sp sorted) (tbl sp experts) expertOf) :
    (stmtsFoot (consumerStmts a b c sorted experts tiled ntiles BM BN g.bk G g.topk g.M N g.K sam sak
        sbe sbk sbn scm scn) sp).1 ⊆ {x | Inputs a b sorted experts tiled ntiles x.1} ∧
      (stmtsFoot (consumerStmts a b c sorted experts tiled ntiles BM BN g.bk G g.topk g.M N g.K sam sak
        sbe sbk sbn scm scn) sp).2 ⊆
        {x | x.1 = c ∧ Stores g.M BM BN N scm scn ntp (tbl sp tiled) (tbl sp sorted)
          (swizzle nbm ((N + BN - 1) / BN) G pid).1 (swizzle nbm ((N + BN - 1) / BN) G pid).2 x.2} := by
  obtain ⟨s0, hrun0, hmem0, -, hpm0, hpn0, hcond0⟩ :=
    top_run sp ntiles BN G N nbm pid host.posN host.posBN host.posG hpid hnp hlt
  have htbl0 := tbl_congr hmem0
  have hT := top_foot ntiles BN G N sp
  unfold consumerStmts
  rw [stmtsFoot_append _ _ hrun0, stmtsFoot_singleton, stmtFoot]
  simp only [opReads, evalOp_ref, hcond0, Foot.seq_fst, Foot.seq_snd, Set.empty_union,
    Set.union_empty]
  set pm := (swizzle nbm ((N + BN - 1) / BN) G pid).1 with hpmdef
  set pn := (swizzle nbm ((N + BN - 1) / BN) G pid).2 with hpndef
  by_cases hrun : pm < ntp
  · have hdec : (Tile.scalar (dtype := .bool) (decide ((pm : Int) < tbl sp ntiles 0))).data PUnit.unit =
        Bool.true := by
      show decide ((pm : Int) < tbl sp ntiles 0) = Bool.true
      rw [hntp]; simp only [decide_eq_true_eq, Nat.cast_lt]; exact hrun
    rw [if_pos hdec]
    have htile : 0 ≤ tbl s0 tiled pm := by rw [htbl0]; exact hroute.tiled_nonneg pm hrun
    obtain ⟨s1, hpre, hmem1, -, hfr1, hbe1, hok1, hbn1, htok1, htm1, aP, haPr1, haReg, haP1⟩ :=
      pre_run s0 a sorted experts tiled BM BN g.bk g.topk g.M N sam sak pm pn hpm0 hpn0 htile g.posTopk host.posN
    have hbe : s1.regs .int [] "offs_be" =
        some (Tile.scalar (((tbl s0 experts pm).toNat : Nat) : Int)) := by
      rw [hbe1, Int.toNat_of_nonneg (by rw [htbl0]; exact hroute.expert_nonneg pm hrun)]
    obtain ⟨s2, -, -, -, hpR, hpW⟩ := post_run s1 a b c BM BN g.bk g.K N sam sak sbe sbk sbn scm scn
      (tbl s0 experts pm).toNat pn
      (fun i => ((tokTile s0 sorted tiled BM pm).data (i, PUnit.unit)).toNat / g.topk)
      (fun j => (pn * BN + j.val) % N) (maskTile g.M (tokTile s0 sorted tiled BM pm))
      (tokTile s0 sorted tiled BM pm) aP hbe hok1 hbn1 haPr1
      (fun i k hi => haP1 i k ((maskTile_true _ i).mp hi).1) htm1 htok1
      ((hfr1 _ _ _ (by simp [preRegs])).trans hpn0) host.sizeBound g.posBk
    have hP := pre_foot a sorted experts tiled BM BN g.bk g.topk g.M N sam sak s0
    rw [stmtsFoot_append _ _ hpre]
    simp only [Foot.seq_fst, Foot.seq_snd, hT.2, hP.2, Set.empty_union]
    refine ⟨fun x hx => ?_, fun x hx => ?_⟩
    · simp only [Set.mem_union] at hx
      rcases hx with hx | hx | hx
      · have := hT.1 hx; simp only [Set.mem_setOf_eq] at this; simp [Inputs, this]
      · rcases hP.1 hx with h | h | h <;> simp [Inputs, h]
      · rcases hpR x hx with h | ⟨y, h⟩
        · simp [Inputs, h]
        · simp [Inputs, h, haReg]
    · obtain ⟨i, j, hi, hj, rfl⟩ := hpW x hx
      obtain ⟨h0, hM⟩ := (maskTile_true _ i).mp hi
      obtain ⟨t, ht⟩ := Int.eq_ofNat_of_zero_le h0
      have htM : t < g.M := by rw [ht] at hM; exact Int.ofNat_lt.mp hM
      refine ⟨rfl, hrun, i.val, i.isLt, j.val, j.isLt, t, htM, ?_, hj, ?_⟩
      · rw [← htbl0]; exact ht
      · simp only [cOff, ht]
        exact toNat_eq (by push_cast; ring)
  · have hdec : ¬ (Tile.scalar (dtype := .bool) (decide ((pm : Int) < tbl sp ntiles 0))).data PUnit.unit =
        Bool.true := by
      show ¬ decide ((pm : Int) < tbl sp ntiles 0) = Bool.true
      rw [hntp]; simp only [decide_eq_true_eq, Nat.cast_lt]; exact hrun
    rw [if_neg hdec]
    simp only [Foot.seq_fst, Foot.seq_snd, hT.2, Set.union_empty, Set.empty_union]
    refine ⟨fun x hx => ?_, fun x hx => by simp at hx⟩
    have := hT.1 hx; simp only [Set.mem_setOf_eq] at this; simp [Inputs, this]

/-! ## One CTA's run -/

/-- One CTA's run of `consumerStmts` (step 4): composes `launch_cta`'s three segments into one
run from the CTA's view. If the tile `swizzle_2d(pid, …)` is running, the run stores `expected`
into the cells `Stores` names; in every case it leaves every other cell unchanged. -/
theorem cta_run (σ : DistState) (cta : Cta) (g : Shape)
    (a b c sorted experts tiled ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm pid ntp : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (host : HostLaunch g BN G N scm scn)
    (hpid : (σ.view (.cta cta)).pids 0 = pid)
    (hnp : (σ.view (.cta cta)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hlt : pid < nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ.view (.cta cta)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ.view (.cta cta)) tiled)
      (tbl (σ.view (.cta cta)) sorted) (tbl (σ.view (.cta cta)) experts) expertOf)
    (hgather : Gathered g x r (bufOf (σ.view (.cta cta)) a sam sak)) :
    ∃ v, stepStmts (consumerStmts a b c sorted experts tiled ntiles BM BN g.bk G g.topk g.M N g.K sam
        sak sbe sbk sbn scm scn) (σ.view (.cta cta)) = some v ∧
      (∀ r' o, ¬ (r' = c ∧ Stores g.M BM BN N scm scn ntp (tbl (σ.view (.cta cta)) tiled)
          (tbl (σ.view (.cta cta)) sorted) (swizzle nbm ((N + BN - 1) / BN) G pid).1
          (swizzle nbm ((N + BN - 1) / BN) G pid).2 o) →
        v.mem r' o = (σ.view (.cta cta)).mem r' o) ∧
      (∀ (i : Fin BM) (j : Fin BN) (t : Fin g.M),
        (swizzle nbm ((N + BN - 1) / BN) G pid).1 < ntp →
        tbl (σ.view (.cta cta)) sorted
          ((tbl (σ.view (.cta cta)) tiled (swizzle nbm ((N + BN - 1) / BN) G pid).1).toNat * BM + i.val) = t.val →
        (swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val < N →
        v.mem c (t.val * scm + ((swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val) * scn) =
          MemCell.of .fp16 (some (expected g x r (wOf (σ.view (.cta cta)) b sbe sbk sbn) expertOf t
            ((swizzle nbm ((N + BN - 1) / BN) G pid).2 * BN + j.val)))) := by
  obtain ⟨σ0, h0, hm0, hc0, hrest⟩ := launch_cta σ cta g a b c sorted experts tiled ntiles BM BN G N sam sak
    sbe sbk sbn scm scn nbm pid ntp x r expertOf host hpid hnp hlt hntp hroute hgather
  rw [Segment.ofStmts_run_view, Option.map_eq_some_iff] at h0
  obtain ⟨v0, hv0, rfl⟩ := h0
  have hview0 := DistState.view_setView_after_stepStmts (c := cta) rfl σ _ hv0
  rw [hview0] at hm0 hc0
  have hstep : ∀ v, stepStmt (.ifThen (.ref .bool [] topCond)
      (preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak ++
        postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)) v0 = some v →
      stepStmts (consumerStmts a b c sorted experts tiled ntiles BM BN g.bk G g.topk g.M N g.K sam
        sak sbe sbk sbn scm scn) (σ.view (.cta cta)) = some v := by
    intro v hv
    unfold consumerStmts
    rw [stepStmts.append_some hv0, stepStmts.cons_some hv, stepStmts.nil]
  by_cases hrun : (swizzle nbm ((N + BN - 1) / BN) G pid).1 < ntp
  · obtain ⟨σ1, σ2, h1, h2, hfr, hst⟩ := hrest hrun
    rw [Segment.ofStmts_run_view, Option.map_eq_some_iff, hview0] at h1
    obtain ⟨v1, hv1, rfl⟩ := h1
    have hview1 := DistState.view_setView_after_stepStmts (c := cta) rfl (σ.setView (.cta cta) v0) _
      (by rw [hview0]; exact hv1)
    rw [Segment.ofStmts_run_view, Option.map_eq_some_iff, hview1] at h2
    obtain ⟨v2, hv2, rfl⟩ := h2
    have hview2 := DistState.view_setView_after_stepStmts (c := cta) rfl
      ((σ.setView (.cta cta) v0).setView (.cta cta) v1) _ (by rw [hview1]; exact hv2)
    rw [hview2] at hfr hst
    refine ⟨v2, hstep v2 ?_, hfr, fun i j t _ ht hj => hst i j t ht hj⟩
    rw [stepStmt]
    simp only [evalOp_ref, hc0, Option.bind_eq_bind, Option.bind_some]
    show (if decide _ = Bool.true then _ else _) = _
    rw [if_pos (by simp only [decide_eq_true_eq]; exact hrun), stepStmts.append_some hv1, hv2]
  · refine ⟨v0, hstep v0 ?_, fun r' o _ => by rw [hm0], fun i j t h => absurd h hrun⟩
    rw [stepStmt]
    simp only [evalOp_ref, hc0, Option.bind_eq_bind, Option.bind_some]
    show (if decide _ = Bool.true then _ else _) = _
    rw [if_neg (by simp only [decide_eq_true_eq]; exact hrun)]

#axiomsClean stmtsFoot_inv
#axiomsClean rangeIntFoot_inv
#axiomsClean loop_foot
#axiomsClean post_run
#axiomsClean top_foot
#axiomsClean pre_foot
#axiomsClean cta_foot
#axiomsClean cta_run

/-! ## The whole launch -/

/-- A CTA of the grid reads a plain buffer at the rank's device-memory cell. -/
theorem view_mem_plain (σ : DistState) (rank : Rank) (p : Nat) {r : RegionName} (hr : PlainRegion r)
    (o : Nat) : (σ.view (gridAgent rank p)).mem r o = σ.cell ⟨.global rank, r, o⟩ := by
  have hv := DistState.subView_mem_visible σ (a := gridAgent rank p) (c := gridCta rank p) rfl
    _ (ViewName.visible_address (gridAgent rank p) r o)
  rw [← DistState.view_eq_subView, ViewName.name_address, address_plain_gridAgent rank p hr] at hv
  exact hv

theorem tbl_region {s t : BlockState} {r : RegionName} (h : s.mem r = t.mem r) : tbl s r = tbl t r := by
  funext o
  simp only [tbl, BlockState.readMemValue, BlockState.readMemTyped, h]

theorem bufOf_region {s t : BlockState} {a : RegionName} (h : s.mem a = t.mem a) (sam sak : Nat) :
    bufOf s a sam sak = bufOf t a sam sak := by
  funext r k
  simp only [bufOf, memVal, BlockState.readMemValue, BlockState.readMemAs, h]

theorem wOf_region {s t : BlockState} {b : RegionName} (h : s.mem b = t.mem b) (sbe sbk sbn : Nat) :
    wOf s b sbe sbk sbn = wOf t b sbe sbk sbn := by
  funext e k n
  simp only [wOf, memVal, BlockState.readMemValue, BlockState.readMemAs, h]

/-- The cell the specification puts at a C address: `expected` for the slot and column the
offset names (unique under `COutLayout`), else the zero cell. -/
noncomputable def expectedCell (g : Shape) (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w)
    (bw : Nat → Nat → Nat → ℝ) (expertOf : Nat → Nat) (N scm scn : Nat) (y : Addr) : MemCell :=
  open Classical in
  if h : ∃ t : Fin g.M, ∃ n, n < N ∧ y.offset = t.val * scm + n * scn then
    MemCell.of .fp16 (some (expected g x r bw expertOf h.choose h.choose_spec.choose))
  else MemCell.real 0

theorem expectedCell_eq (g : Shape) (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w)
    (bw : Nat → Nat → Nat → ℝ) (expertOf : Nat → Nat) {N scm scn : Nat} (hl : COutLayout N scm scn)
    (sp : Space) (c : RegionName) (t : Fin g.M) {n : Nat} (hn : n < N) :
    expectedCell g x r bw expertOf N scm scn ⟨sp, c, t.val * scm + n * scn⟩ =
      MemCell.of .fp16 (some (expected g x r bw expertOf t n)) := by
  have h : ∃ t' : Fin g.M, ∃ n', n' < N ∧ t.val * scm + n * scn = t'.val * scm + n' * scn :=
    ⟨t, n, hn, rfl⟩
  unfold expectedCell
  rw [dif_pos h]
  obtain ⟨hn', ho⟩ := h.choose_spec.choose_spec
  obtain ⟨htt, hnn⟩ := cell_inj hl hn' hn ho
  have : h.choose = t := Fin.ext htt.symm
  rw [← hnn, this]

-- `gsrc` is the opaque A20 registration; as for A15, the proof does not use it.
set_option linter.unusedVariables false in
/-- **Step 4: the whole launch** (#190-Q4 (a)). The grid of `num_block_m * cdiv(N, BLOCK_SIZE_N)`
programs on rank `rank` (`consumerLaunch`), started in `σ₀`. The tables, the gathered buffer and
the weights are read from the rank's memory before the launch (`σ₀.view` of program 0). Under the
named premises `HostLaunch`, `LaunchBuffers`, `RoutingTables` and `Gathered`, and the launch
grid's `numPids`, the launch satisfies on every schedule: `SoundLaunch`, `DRF`, no `Fault`,
`ImplementsAll` against "every output cell `(t, n)` holds `expected` and every other cell keeps
its value", `CanCompleteFromEveryPrefix` and `Completes`. The model runs each CTA's code as one
segment with the barrier site erased (`consumerStmts`); see the module comment. `DRF` rests on
the uniqueness in `RoutingTables.cover` (no slot held by two running lanes): it is a premise,
a property of the unproved routing kernels (#1446); without it two CTAs could store to the same
cell. `gsrc` registers `Gathered` as the named assumption A20 `d6_fixed_allgather_gathered`
(#190-Q1 (a)); as for A15, the proof does not use it. -/
theorem consumer_launch (σ₀ : DistState) (rank : Rank) (g : Shape)
    (a b c sorted experts tiled ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm ntp : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (host : HostLaunch g BN G N scm scn) (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ₀.view (gridAgent rank 0)) tiled)
      (tbl (σ₀.view (gridAgent rank 0)) sorted) (tbl (σ₀.view (gridAgent rank 0)) experts) expertOf)
    (hgather : Gathered g x r (bufOf (σ₀.view (gridAgent rank 0)) a sam sak))
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let l := consumerLaunch a b c sorted experts tiled ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe
      sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w
    SoundLaunch l ∧ DRF l σ₀ ∧ (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
    ImplementsAll l σ₀ (fun f =>
      (∀ (t : Fin g.M) (n : Nat), n < N → f.mem.cell ⟨.global rank, c, t.val * scm + n * scn⟩ =
        MemCell.of .fp16 (some (expected g x r (wOf (σ₀.view (gridAgent rank 0)) b sbe sbk sbn)
          expertOf t n))) ∧
      (∀ y : Addr, (∀ (t : Fin g.M) (n : Nat), n < N → y ≠ ⟨.global rank, c, t.val * scm + n * scn⟩) →
        f.mem.cell y = σ₀.cell y)) ∧
    CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ := by
  intro l
  set nbn := (N + BN - 1) / BN with hnbn
  set v₀ := σ₀.view (gridAgent rank 0) with hv₀
  have hplain := bufs.plain
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hplain
  obtain ⟨pa, pb, pc, ps, pe, pt, pn⟩ := hplain
  have hout := bufs.out_ne
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hout
  obtain ⟨ca, cb, cs, ce, ct, cn⟩ := hout
  have hInPlain : ∀ q, Inputs a b sorted experts tiled ntiles q → PlainRegion q := by
    rintro q (rfl | rfl | rfl | rfl | rfl | rfl) <;> assumption
  have hInNe : ∀ q, Inputs a b sorted experts tiled ntiles q → q ≠ c := by
    rintro q (rfl | rfl | rfl | rfl | rfl | rfl) <;> exact Ne.symm (by assumption)
  have hnbnPos : 0 < nbn := Nat.div_pos (by have := host.posN; omega) host.posBN
  obtain ⟨perm, hperm⟩ := swizzle_perm (nbm := nbm) hnbnPos host.posG
  let R : Nat → Set Addr := fun _ =>
    {y | y.space = .global rank ∧ Inputs a b sorted experts tiled ntiles y.region}
  let W : Nat → Set Addr := fun p =>
    {y | y.space = .global rank ∧ y.region = c ∧
      Stores g.M BM BN N scm scn ntp (tbl v₀ tiled) (tbl v₀ sorted)
        (swizzle nbm nbn G p).1 (swizzle nbm nbn G p).2 y.offset}
  let E := expectedCell g x r (wOf v₀ b sbe sbk sbn) expertOf N scm scn
  -- the views of every program agree with `v₀` on the inputs, in every state agreeing on them
  have hmemIn : ∀ (σ : DistState) p, DistState.AgreesOn (R p) σ₀ σ → ∀ q,
      Inputs a b sorted experts tiled ntiles q → (σ.view (gridAgent rank p)).mem q = v₀.mem q := by
    intro σ p hag q hq
    funext o
    rw [view_mem_plain σ rank p (hInPlain q hq), view_mem_plain σ₀ rank 0 (hInPlain q hq)]
    exact (hag _ ⟨rfl, hq⟩).symm
  have hDisjWW : ∀ p < nbm * nbn, ∀ q < nbm * nbn, p ≠ q → ∀ y, y ∈ W p → y ∈ W q → False := by
    intro p hp q hq hne y ⟨_, _, hyp⟩ ⟨_, _, hyq⟩
    obtain ⟨h1, h2⟩ := stores_disjoint hroute host.layout hyp hyq
    have hpq : perm ⟨q, hq⟩ = perm ⟨p, hp⟩ := by
      have e1 := hperm ⟨p, hp⟩
      have e2 := hperm ⟨q, hq⟩
      apply Prod.ext <;> apply Fin.ext
      · have := congrArg Prod.fst e1; have := congrArg Prod.fst e2; simp_all
      · have := congrArg Prod.snd e1; have := congrArg Prod.snd e2; simp_all
    exact hne (congrArg Fin.val (perm.injective hpq)).symm
  have hDisjWR : ∀ p < nbm * nbn, ∀ q < nbm * nbn, ∀ y, y ∈ W p → y ∈ R q → False := by
    intro p _ q _ y ⟨_, hyc, _⟩ ⟨_, hyin⟩
    exact hInNe _ hyin hyc
  have hAcc : ∀ p < nbm * nbn, ∀ y ∈ R p ∪ W p, AccessibleAt symm (gridAgent rank p) y := by
    rintro p _ ⟨sp, rg, o⟩ (⟨hsp, _⟩ | ⟨hsp, _⟩) <;> (simp only at hsp; subst hsp) <;>
      exact ⟨trivial, Or.inl rfl⟩
  have hSeg : ∀ p < nbm * nbn, ∀ σ : DistState,
      DistState.AgreesOn (R p) σ₀ σ →
      DistState.SameLocal (gridAgent rank p) σ₀ σ →
      (Segment.ofStmts (gridAgent rank p) (consumerStmts a b c sorted experts tiled ntiles BM BN g.bk G
        g.topk g.M N g.K sam sak sbe sbk sbn scm scn)).reads σ ⊆ R p ∧
      (Segment.ofStmts (gridAgent rank p) (consumerStmts a b c sorted experts tiled ntiles BM BN g.bk G
        g.topk g.M N g.K sam sak sbe sbk sbn scm scn)).writes σ ⊆ W p ∧
      ∃ σ', (Segment.ofStmts (gridAgent rank p) (consumerStmts a b c sorted experts tiled ntiles BM BN
        g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn)).run σ = some σ' ∧
        ∀ y ∈ W p, σ'.cell y = E y := by
    intro p hp σ hag hloc
    have hm := hmemIn σ p hag
    have hT : tbl (σ.view (gridAgent rank p)) tiled = tbl v₀ tiled := tbl_region (hm _ (by simp [Inputs]))
    have hS : tbl (σ.view (gridAgent rank p)) sorted = tbl v₀ sorted := tbl_region (hm _ (by simp [Inputs]))
    have hX : tbl (σ.view (gridAgent rank p)) experts = tbl v₀ experts :=
      tbl_region (hm _ (by simp [Inputs]))
    have hN' : tbl (σ.view (gridAgent rank p)) ntiles = tbl v₀ ntiles :=
      tbl_region (hm _ (by simp [Inputs]))
    have hB : wOf (σ.view (gridAgent rank p)) b sbe sbk sbn = wOf v₀ b sbe sbk sbn :=
      wOf_region (hm _ (by simp [Inputs])) _ _ _
    have hA : bufOf (σ.view (gridAgent rank p)) a sam sak = bufOf v₀ a sam sak :=
      bufOf_region (hm _ (by simp [Inputs])) _ _
    have hpid : (σ.view (gridAgent rank p)).pids 0 = p := rfl
    have hnp : (σ.view (gridAgent rank p)).numPids 0 = nbm * nbn := by
      rw [← hgrid p hp]; exact (congrArg (fun s => s.numPids 0) hloc).symm
    have hntp' : tbl (σ.view (gridAgent rank p)) ntiles 0 = ntp := by rw [hN']; exact hntp
    have hroute' : RoutingTables g.M BM ntp nbm (tbl (σ.view (gridAgent rank p)) tiled)
        (tbl (σ.view (gridAgent rank p)) sorted) (tbl (σ.view (gridAgent rank p)) experts) expertOf := by
      rw [hT, hS, hX]; exact hroute
    obtain ⟨hFR, hFW⟩ := cta_foot (σ.view (gridAgent rank p)) g a b c sorted experts tiled ntiles BM BN G
      N sam sak sbe sbk sbn scm scn nbm p ntp expertOf host hpid hnp hp hntp' hroute'
    obtain ⟨v, hv, -, hlane⟩ := cta_run σ (gridCta rank p) g a b c sorted experts tiled ntiles BM BN G N
      sam sak sbe sbk sbn scm scn nbm p ntp x r expertOf host hpid hnp hp hntp' hroute'
      (by change Gathered g x r (bufOf (σ.view (gridAgent rank p)) a sam sak); rw [hA]; exact hgather)
    refine ⟨?_, ?_, σ.setView (gridAgent rank p) v, by rw [Segment.ofStmts_run_view]; exact congrArg (Option.map _) hv, ?_⟩
    · rintro y ⟨q, hq, rfl⟩
      have hq' := hFR hq
      exact ⟨by rw [address_plain_gridAgent rank p (hInPlain _ hq')], by
        rw [address_plain_gridAgent rank p (hInPlain _ hq')]; exact hq'⟩
    · rintro y ⟨q, hq, rfl⟩
      obtain ⟨hqc, hst⟩ := hFW hq
      rw [hT, hS] at hst
      refine ⟨?_, ?_, ?_⟩ <;> rw [address_plain_gridAgent rank p (by rw [hqc]; exact pc)]
      · exact hqc
      · exact hst
    · rintro ⟨sp, rg, o⟩ ⟨hsp, hrg, hst⟩
      simp only at hsp hrg hst
      subst hsp
      rw [hrg]
      have haddr := address_plain_gridAgent rank p pc o
      have hset := DistState.cell_setSubView_of_visible σ (a := gridAgent rank p) (c := gridCta rank p)
        rfl v _ (ViewName.visible_address (gridAgent rank p) c o)
      rw [DistState.setView_eq_setSubView, ← haddr, hset, ViewName.name_address]
      obtain ⟨hrun, i, hi, j, hj, t, ht, hs, hcol, rfl⟩ := hst
      rw [← hT, ← hS] at hs
      have := hlane ⟨i, hi⟩ ⟨j, hj⟩ ⟨t, ht⟩ hrun hs hcol
      have hB' : wOf (σ.view (Agent.cta (gridCta rank p))) b sbe sbk sbn = wOf v₀ b sbe sbk sbn := hB
      rw [hB'] at this
      rw [haddr]
      exact this.trans (expectedCell_eq g x r _ expertOf host.layout _ c ⟨t, ht⟩ hcol).symm
  obtain ⟨hSound, hDRF, hSafe, hImpl, hCan, hComp⟩ :=
    pureGridLaunch_judgment (consumerStmts a b c sorted experts tiled ntiles BM BN g.bk G g.topk g.M N g.K
      sam sak sbe sbk sbn scm scn) rank (nbm * nbn) symm reach w σ₀ R W E hDisjWW hDisjWR hAcc hSeg
  refine ⟨hSound, hDRF, hSafe, ⟨hImpl.1, fun sched f hrun hdone => ?_⟩, hCan, hComp⟩
  obtain ⟨hW, hF⟩ := hImpl.2 sched f hrun hdone
  refine ⟨fun t n hn => ?_, fun y hy => hF y (fun p _ hyW => ?_)⟩
  · obtain ⟨pid, hpid, -⟩ := grid_cell_unique (scm := scm) (scn := scn) hroute host.layout host.posBN
      host.posG t.isLt hn
    have hmem : (⟨.global rank, c, t.val * scm + n * scn⟩ : Addr) ∈ W pid.val := ⟨rfl, rfl, hpid⟩
    rw [hW pid.val pid.isLt _ hmem]
    exact expectedCell_eq g x r _ expertOf host.layout _ c t hn
  · obtain ⟨hsp, hrg, hrun, i, hi, j, hj, t, ht, hs, hcol, ho⟩ := hyW
    apply hy ⟨t, ht⟩ _ hcol
    rcases y with ⟨sp, rg, o⟩
    simp only at hsp hrg ho
    subst hsp hrg ho
    rfl

#axiomsClean consumer_launch

/--
info: Trust assumptions used by consumer_launch:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions consumer_launch

/-! ## Non-vacuous instance -/

/-- Every program's view of `DistState.single s` reads `s`'s memory. -/
theorem view_single_mem (s : BlockState) (p : Nat) :
    ((DistState.single s).view (gridAgent 0 p)).mem = s.mem := by
  have h := congrArg BlockState.mem
    (DistState.block_single { s with pids := DistState.programIds [p] } [p] rfl)
  exact h

/-- Non-vacuous instance of `consumer_launch`: the grid of two programs (`num_block_m = 2`,
`N = BLOCK_SIZE_N = 1`, `GROUP_SIZE_M = 1`) on the Lane fixture's tables (`ntiles_pad = 2`,
`tiled_m = [0, 1]`, `sorted_token_ids = [0, 1]`), with every premise discharged except the
registered assumption A20, which it carries as `gsrc`, as the T05 clients carry A15. Every schedule
is race free, the launch completes, and every complete run stores `expected` for slot 1, the
peer PE's token, at C offset 1. `gridMem` holds zeros in `a` and `b`, so that value is 0 here;
`fixture_lane` checks stored values. -/
theorem launch_instance (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 fixture.bk 1 fixture.topk
      fixture.M 1 fixture.K 1 1 1 1 1 1 1 0 (2 * ((1 + 1 - 1) / 1)) symm reach w
    DRF l (DistState.single gridState) ∧ Completes l (DistState.single gridState) ∧
    ∀ sched f, Run l (l.initial (DistState.single gridState)) sched f → Complete f →
      f.mem.cell ⟨.global 0, ⟨"c"⟩, peerSlot.val * 1 + 0 * 1⟩ =
        MemCell.of .fp16 (some (expected fixture
          (fun q ik => bufOf gridState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
          (wOf gridState ⟨"b"⟩ 1 1 1) (fun _ => 0) peerSlot 0)) := by
  intro l
  have hv : ∀ p, ((DistState.single gridState).view (gridAgent 0 p)).mem = gridState.mem :=
    view_single_mem gridState
  have htbl : tbl ((DistState.single gridState).view (gridAgent 0 0)) = tbl gridState := tbl_congr (hv 0)
  have hs : tbl gridState sortedR = tbl tileState sortedR := tbl_gridState_ne (by decide)
  have ht : tbl gridState tiledR = tbl tileState tiledR := tbl_gridState_ne (by decide)
  have he : tbl gridState expertsR = tbl tileState expertsR := tbl_gridState_ne (by decide)
  obtain ⟨-, hDRF, -, hImpl, -, hComp⟩ := consumer_launch (DistState.single gridState) 0 fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1 1 2 2
    (fun q ik => bufOf gridState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    symm reach w
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
    ⟨by
      intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
     by decide⟩
    (fun _ _ => rfl)
    (by rw [htbl, tbl_gridState, if_pos (⟨rfl, rfl⟩ : ntilesR = ntilesR ∧ 0 = 0)] <;> rfl)
    (by rw [htbl, hs, ht, he]; exact tileState_routing)
    (by rw [bufOf_congr (hv 0)]; exact gathered_of_buf _ _ _) gsrc
  refine ⟨hDRF, hComp, fun sched f hrun hdone => ?_⟩
  have := (hImpl.2 sched f hrun hdone).1 peerSlot 0 (by decide)
  rw [this, wOf_congr (hv 0)]

#axiomsClean launch_instance

/--
info: Trust assumptions used by launch_instance:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions launch_instance

/-- `gridMem` with nonzero inputs: `a` holds `offset + 2` (row `i` of the gathered buffer holds
`i + 2`, so PE 0's token is 2 and PE 1's token is 3) and every weight in `b` is 1. -/
def valMem (r : RegionName) (o : Nat) : MemCell :=
  if r = ⟨"a"⟩ then MemCell.of .fp16 (some ((o : ℝ) + 2))
  else if r = ⟨"b"⟩ then MemCell.of .fp16 (some 1) else gridMem r o

/-- `gridState` with the nonzero inputs of `valMem`; the tables and the grid are unchanged. -/
def valState : BlockState := { gridState with mem := valMem }

theorem memVal_valState_a (o : Nat) : memVal valState ⟨"a"⟩ o = (o : ℝ) + 2 := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, valState, valMem]; rfl

theorem memVal_valState_b (o : Nat) : memVal valState ⟨"b"⟩ o = 1 := by
  simp [memVal, BlockState.readMemValue, BlockState.readMemAs, valState, valMem]; rfl

theorem tbl_valState {r : RegionName} (ha : r ≠ ⟨"a"⟩) (hb : r ≠ ⟨"b"⟩) :
    tbl valState r = tbl gridState r :=
  tbl_region (by show valMem r = gridMem r; funext o; simp [valMem, ha, hb])

/-- Non-vacuous instance of `consumer_launch` with nonzero values: the grid of `launch_instance`
on `valState`. Every schedule is race free, the launch completes, and every complete run stores
2 for slot 0 (PE 0's token) at C offset 0 and 3 for slot 1 (PE 1's token) at C offset 1, the
products of the gathered tokens with the unit weights. It carries the registered assumption A20
as `gsrc`. -/
theorem launch_values (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (gsrc : Assumption.d6_fixed_allgather_gathered) :
    let l := consumerLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 fixture.bk 1 fixture.topk
      fixture.M 1 fixture.K 1 1 1 1 1 1 1 0 (2 * ((1 + 1 - 1) / 1)) symm reach w
    DRF l (DistState.single valState) ∧ Completes l (DistState.single valState) ∧
    ∀ sched f, Run l (l.initial (DistState.single valState)) sched f → Complete f →
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 0⟩ = MemCell.of .fp16 (some 2) ∧
      f.mem.cell ⟨.global 0, ⟨"c"⟩, 1⟩ = MemCell.of .fp16 (some 3) := by
  intro l
  have hv : ∀ p, ((DistState.single valState).view (gridAgent 0 p)).mem = valState.mem :=
    view_single_mem valState
  have htbl : tbl ((DistState.single valState).view (gridAgent 0 0)) = tbl valState := tbl_congr (hv 0)
  have hs : tbl valState sortedR = tbl tileState sortedR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have ht : tbl valState tiledR = tbl tileState tiledR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have he : tbl valState expertsR = tbl tileState expertsR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  obtain ⟨-, hDRF, -, hImpl, -, hComp⟩ := consumer_launch (DistState.single valState) 0 fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR 1 1 1 1 1 1 1 1 1 1 1 2 2
    (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0 (fun _ => 0)
    symm reach w
    ⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
    ⟨by
      intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
     by decide⟩
    (fun _ _ => rfl)
    (by rw [htbl, tbl_valState (by decide) (by decide), tbl_gridState,
      if_pos (⟨rfl, rfl⟩ : ntilesR = ntilesR ∧ 0 = 0)] <;> rfl)
    (by rw [htbl, hs, ht, he]; exact tileState_routing)
    (by rw [bufOf_congr (hv 0)]; exact gathered_of_buf _ _ _) gsrc
  refine ⟨hDRF, hComp, fun sched f hrun hdone => ?_⟩
  have hcell := (hImpl.2 sched f hrun hdone).1
  have hval : ∀ t : Fin fixture.M, expected fixture
      (fun q ik => bufOf valState ⟨"a"⟩ 1 1 (finProdFinEquiv (q, ik.1)).val ik.2.val) pe0
      (wOf ((DistState.single valState).view (gridAgent 0 0)) ⟨"b"⟩ 1 1 1) (fun _ => 0) t 0 =
        (t.val : ℝ) + 2 := by
    intro t
    rw [wOf_congr (hv 0), expected, gemmSum]
    simp only [show fixture.K = 1 from rfl, Finset.range_one, Finset.sum_singleton, dif_pos Nat.one_pos]
    rw [← gathered_of_buf fixture pe0 (bufOf valState ⟨"a"⟩ 1 1) (fixture.tokenRow t) ⟨0, Nat.one_pos⟩]
    simp [bufOf, wOf, memVal_valState_a, memVal_valState_b, Shape.tokenRow, show fixture.topk = 1 from rfl]
  constructor
  · have := hcell ⟨0, by decide⟩ 0 (by decide)
    rw [hval] at this
    simpa using this
  · have := hcell ⟨1, by decide⟩ 0 (by decide)
    rw [hval] at this
    norm_num at this
    exact this

#axiomsClean launch_values

/--
info: Trust assumptions used by launch_values:
  d6_fixed_allgather_gathered (semantic source)
-/
#guard_msgs in
#print_trust_assumptions launch_values


end VeriTile.Bench.MoeAGGroupGemm.Consumer

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_launch ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.HostLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.LaunchBuffers,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.bufOf,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.consumerLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tbl, VeriTile.Bench.MoeAGGroupGemm.Consumer.wOf,
   VeriTile.Bench.MoeAGGroupGemm.Gathered, VeriTile.Bench.MoeAGGroupGemm.RoutingTables,
   VeriTile.Bench.MoeAGGroupGemm.Shape, VeriTile.Bench.MoeAGGroupGemm.Shape.K,
   VeriTile.Bench.MoeAGGroupGemm.Shape.M, VeriTile.Bench.MoeAGGroupGemm.Shape.bk,
   VeriTile.Bench.MoeAGGroupGemm.Shape.rows, VeriTile.Bench.MoeAGGroupGemm.Shape.topk,
   VeriTile.Bench.MoeAGGroupGemm.Shape.w, VeriTile.Bench.MoeAGGroupGemm.expected,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.gridAgent, VeriTile.Dist.Addr, VeriTile.Dist.Addr.mk,
   VeriTile.Dist.Assumption.d6_fixed_allgather_gathered, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Completes, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DRF, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.DistState.view, VeriTile.Dist.Fault,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Rank, VeriTile.Dist.RankTensor, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach, VeriTile.Dist.SoundLaunch,
   VeriTile.Dist.Space.global, VeriTile.Triton.BlockState.numPids, VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.of, VeriTile.Triton.RegionName, VeriTile.Triton.TileDType.fp16]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.source_launch_body ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.postStmts,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.preStmts, VeriTile.Bench.MoeAGGroupGemm.Consumer.topCond,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.topStmts, VeriTile.Bench.MoeAGGroupGemm.Fixed.kernel,
   VeriTile.Dist.Frontend.TritonDist.Body.nodes, VeriTile.Dist.Frontend.TritonDist.CallSite,
   VeriTile.Dist.Frontend.TritonDist.Node, VeriTile.Dist.Frontend.TritonDist.Node.branch,
   VeriTile.Dist.Frontend.TritonDist.Node.code, VeriTile.Dist.Frontend.TritonDist.Node.site,
   VeriTile.Triton.RegionName]
