-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619,758
-- Licence: MIT
-- Changes: the payload values of the launch along every run, and the host reduction on the final `symm`
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerComplete
import bench.dist.moe.moe_reduce_rs.Proofs.Reference

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 4
(`ImplementsAll`), first step: the payload.

- `VInv`, on every run (`vinv_run`): no cell of `gemm_out` changes; once producer `j` of
  rank `r` has run its GEMM store (position 1), rows `2j` and `2j + 1` of rank `r`'s
  `input` hold the FP16 cells of the GEMM rows, and no later segment writes them; once
  the consumer CTA of rank `r` has run its peer-store stage (position 3), peer `p`'s
  `symm[r]` holds the FP16 cell of the sum of rank `r`'s GEMM rows `2p` and `2p + 1`.
- The peer-store stage reads `input` after the chunk-ready wait. When it runs, both
  producers of its rank have fired their counter RMW (`HInv`: wait, ready store,
  `LastAt`), so both have run their GEMM store (`stored_of_fired`).
- `a2a_symm`: on every finished run every `symm` cell holds its sum.
- `hostSum`: the host's `torch.sum(symm.view(num_ranks, -1, N), dim=0)` (pin 758) on the
  final `symm` of rank `p`, as a pure function in the real semantics (rank 0, then rank
  1). `host_output`: it equals `Reference.output` (unsigned: the per-rank top-k sum
  followed by the signed `reduceScatter`) of the model `gemm_out` rows (`rowsOf`), for both
  destination ranks; the GEMM itself and its FP16 conversion are not executed.

Values are the frontend's FP16 readings (`fp16Val`: what `tl.load` reads, a cell of
another type or `⊥` reads 0); sums are real, as everywhere in the frontend (no rounding
is modelled at the stores). Premises: those of `a2a_drf` (`hstart`, `CounterZero`,
`ReadyClear`). -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerPayload
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerCta VeriTile.Bench.MoeReduceRS.A2AConsumerCuts
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.A2AConsumerSound VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
open VeriTile.Bench.MoeReduceRS.A2AConsumerEvents VeriTile.Bench.MoeReduceRS.A2AConsumerHist
open VeriTile.Bench.MoeReduceRS.A2AConsumerRace VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure
open VeriTile.Bench.MoeReduceRS.A2AConsumerWords
noncomputable section

/-! ### Cells and values -/

/-- The FP16 reading of a cell, as `tl.load` reads it (`readMemAs`): a cell of another
type, or `⊥`, reads 0. -/
def fp16Val (c : MemCell) : ℝ :=
  match c.readAs .fp16 with
  | some v => FloatDType.fp16.storeValue v
  | none => 0

/-- The FP16 cell a store writes for the real value `x`. -/
def fp16Cell (x : ℝ) : MemCell := .of .fp16 (FloatDType.fp16.ofReal x)

theorem fp16Val_cell (x : ℝ) : fp16Val (fp16Cell x) = x := rfl

def gemmAddr (r i : Nat) : Addr := ⟨.global r, "gemm_out", i⟩
def inAddr (r i : Nat) : Addr := ⟨.global r, "input", i⟩
def symAddr (p r : Nat) : Addr := ⟨.global p, "symm", r⟩

/-- GEMM row `i` of rank `r` in the launch state. -/
def gv (init : DistState) (r i : Nat) : ℝ := fp16Val (init.cell (gemmAddr r i))

/-- What `tl.load` reads from region `n` at offset `i` of the memory `m`. -/
def ld (m : RegionName → Nat → MemCell) (n : RegionName) (i : Nat) : TileCarrier .fp16 :=
  ({ (default : BlockState) with mem := m }).readMemAs .fp16 n i

theorem ld_eq (m : RegionName → Nat → MemCell) (n : RegionName) (i : Nat) :
    ld m n i = FloatDType.fp16.ofReal (fp16Val (m n i)) := by
  unfold ld BlockState.readMemAs fp16Val
  dsimp only [FloatDType.toTileDType]
  split <;> rename_i h <;> simp only [h]

theorem topkCell_eq (m : RegionName → Nat → MemCell) (p : Nat) :
    topkCell m p = fp16Cell (fp16Val (m "input" (2 * p)) + fp16Val (m "input" (2 * p + 1))) := by
  unfold topkCell
  rw [show inputAt m (2 * p) = ld m "input" (2 * p) from rfl, show inputAt m (2 * p + 1) = ld m "input" (2 * p + 1) from rfl,
    ld_eq, ld_eq]
  rfl

/-- A visible cell is the cell of its name in the agent's view. -/
theorem cell_view {a : Agent} {c : Cta} (hc : a.cta? = some c) (σ : DistState) (q : Addr)
    (hv : ViewName.Visible a q) : σ.cell q = (σ.view a).mem (ViewName.ofSpace a q.space q.region) q.offset := by
  rw [DistState.view_eq_subView]
  exact (DistState.subView_mem_visible σ hc q hv).symm

/-- Visibility depends on the space only. -/
theorem prod_vis (r j : Fin 2) (n : RegionName) (i : Nat) : ViewName.Visible (prodAgent r j) ⟨.global r, n, i⟩ := by
  fin_cases r <;> fin_cases j
  exacts [(by decide : ViewName.Visible (prodAgent 0 0) ⟨.global 0, "", 0⟩),
    (by decide : ViewName.Visible (prodAgent 0 1) ⟨.global 0, "", 0⟩),
    (by decide : ViewName.Visible (prodAgent 1 0) ⟨.global 1, "", 0⟩),
    (by decide : ViewName.Visible (prodAgent 1 1) ⟨.global 1, "", 0⟩)]

theorem cta_vis (r : Fin 2) (n : RegionName) (i : Nat) : ViewName.Visible (ctaAgent r) ⟨.global r, n, i⟩ := by
  fin_cases r
  exacts [(by decide : ViewName.Visible (ctaAgent 0) ⟨.global 0, "", 0⟩),
    (by decide : ViewName.Visible (ctaAgent 1) ⟨.global 1, "", 0⟩)]

theorem cta_name (r : Fin 2) : ViewName.ofSpace (ctaAgent r) (.global r) "input" = "input" := by
  fin_cases r <;> decide

/-! ### Kernel-checked: the GEMM store -/

/-- After the producer's start stage (the model GEMM store, then the elected branch up to
its counter RMW), row `2j + k` of its rank's `input` holds the FP16 cell of the GEMM row
it loaded. -/
@[irreducible] def GemmStore (keep : Bool) (r j k : Nat) (m : RegionName → Nat → MemCell) : Prop :=
  (stateOf ((prodCursor keep r j .start).prepare (prodArgs r j) { prodRegs j with mem := m })).mem
      (ViewName.ofSpace (prodAgent r j) (.global r) "input") (2 * j + k) =
    MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue
      (ld m (ViewName.ofSpace (prodAgent r j) (.global r) "gemm_out") (2 * j + k))))

theorem gemmStore_f000 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 0 0 0 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_f001 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 0 0 1 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_f010 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 0 1 0 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_f011 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 0 1 1 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_f100 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 1 0 0 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_f101 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 1 0 1 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_f110 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 1 1 0 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_f111 (m : RegionName → Nat → MemCell) : GemmStore Bool.false 1 1 1 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_t000 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 0 0 0 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_t001 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 0 0 1 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_t010 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 0 1 0 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_t011 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 0 1 1 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_t100 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 1 0 0 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_t101 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 1 0 1 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_t110 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 1 1 0 m := by
  unfold GemmStore; kernel_rfl

theorem gemmStore_t111 (m : RegionName → Nat → MemCell) : GemmStore Bool.true 1 1 1 m := by
  unfold GemmStore; kernel_rfl

theorem gemm_store (keep : Bool) (r j : Fin 2) (k : Nat) (hk : k < 2) (m : RegionName → Nat → MemCell) :
    GemmStore keep r j k m := by
  obtain rfl | rfl : k = 0 ∨ k = 1 := by omega
  all_goals cases keep <;> fin_cases r <;> fin_cases j
  exacts [gemmStore_f000 m, gemmStore_f010 m, gemmStore_f100 m, gemmStore_f110 m, gemmStore_t000 m, gemmStore_t010 m, gemmStore_t100 m, gemmStore_t110 m, gemmStore_f001 m, gemmStore_f011 m, gemmStore_f101 m, gemmStore_f111 m, gemmStore_t001 m, gemmStore_t011 m, gemmStore_t101 m, gemmStore_t111 m]

/-! ### The segments that write payload cells -/

theorem seg_base {keep : Bool} {x : Who} {p : PC} {σ σ' : DistState}
    (hI : Inv keep x p (σ.view x.agent)) (hrun : ((stagesOf keep x).program.segment p).run σ = some σ') :
    ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).run σ = some σ' := by
  have hgd := inv_guard hI
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  rw [← hag] at hgd
  simpa [Stages.program, hgd] using hrun

/-- A segment leaves every cell outside its stage's write footprint as it was. -/
theorem seg_keep {keep : Bool} {x : Who} {p : PC} {σ σ' : DistState}
    (hI : Inv keep x p (σ.view x.agent)) (hrun : ((stagesOf keep x).program.segment p).run σ = some σ')
    {q : Addr} (hq : footW x p q = Bool.false) : σ'.cell q = σ.cell q :=
  ((stagesOf_good keep x).footprints p).frame _ _ hrun q (fun hm => by
    rw [(seg_foot keep x p σ hI).2 q hm] at hq; cases hq)

theorem footW_gemm (x : Who) (p : PC) (r i : Nat) : footW x p (gemmAddr r i) = Bool.false := by
  rcases x with r' | ⟨r', t⟩ | ⟨r', j⟩ <;> rcases p with s | i' | s <;> (try cases s) <;>
    simp [footW, ctaW, prodW, resetW, counterAddr, gemmAddr]

theorem footW_in {x : Who} {p : PC} {r : Fin 2} {j : Fin 2} {i : Nat} (hi : i / 2 = j)
    (h : footW x p (inAddr r i) = Bool.true) : x = .prod r j ∧ p = .prod .start := by
  rcases foot_roleW h with ⟨r', -, e, -⟩ | ⟨r', j', rfl, rfl, e1, -, e2⟩ | ⟨r', j', -, -, e⟩
  · simp [inAddr] at e
  · simp only [inAddr, Space.global.injEq] at e1 e2
    obtain rfl : r = r' := Fin.ext e1
    obtain rfl : j = j' := Fin.ext (by omega)
    exact ⟨rfl, rfl⟩
  · simp [inAddr, counterAddr] at e

theorem footW_sym {x : Who} {p : PC} {p' r : Fin 2} (h : footW x p (symAddr p' r) = Bool.true) :
    x = .cta r ∧ p = .cta .afterReady := by
  rcases x with r' | ⟨r', t⟩ | ⟨r', j⟩ <;> rcases p with s | i | s <;> (try cases s) <;>
    simp [footW, ctaW, prodW, resetW, counterAddr, symAddr] at h ⊢
  all_goals first | exact h.symm | exact Fin.ext h.symm

/-- The consumer CTA's peer-store stage stores the top-k sum of the memory it ran on into
peer `p`'s `symm[r]` (`cut_store`). -/
theorem cta_store (keep : Bool) (r : Fin 2) {σ σ' : DistState}
    (hI : Inv keep (.cta r) (.cta .afterReady) (σ.view (ctaAgent r)))
    (hrun : ((stagesOf keep (.cta r)).program.segment (.cta .afterReady)).run σ = some σ') (p : Fin 2) :
    σ'.cell (symAddr p r) = topkCell (σ.view (ctaAgent r)).mem p := by
  have hb := seg_base hI hrun
  obtain ⟨cut, hp, hv⟩ := run_view (args := A2AConsumerRun.runArgs r) (c := ⟨r, [0]⟩) rfl hb
  change kA.prepare (A2AConsumerRun.runArgs r) (σ.view (ctaAgent r)) = some cut at hp
  change σ'.view (ctaAgent r) = _ at hv
  rw [cell_view (a := ctaAgent r) (c := ⟨r, [0]⟩) rfl σ' (symAddr p r) (by fin_cases r <;> fin_cases p <;> decide)]
  change (σ'.view (ctaAgent r)).mem (symmView r p) r = _
  rw [hv]
  obtain ⟨m₀, hI⟩ := hI
  generalize σ.view (ctaAgent r) = b at hI hp ⊢
  rw [hI] at hp
  have h := (cta_cuts r m₀ b.mem b.mem).2.1
  rw [hp] at h
  simp only [Option.map, Option.some.injEq, Prod.mk.injEq] at h
  rw [h.1]
  exact cut_store r p m₀ b.mem

/-- The producer's start stage stores the FP16 cells of its GEMM rows into rows `2j` and
`2j + 1` of its rank's `input`. -/
theorem prod_store (keep : Bool) (r j : Fin 2) {σ σ' : DistState}
    (hI : Inv keep (.prod r j) (.prod .start) (σ.view (prodAgent r j)))
    (hrun : ((stagesOf keep (.prod r j)).program.segment (.prod .start)).run σ = some σ')
    (k : Nat) (hk : k < 2) :
    σ'.cell (inAddr r (2 * j + k)) = fp16Cell (fp16Val (σ.cell (gemmAddr r (2 * j + k)))) := by
  have hb := seg_base hI hrun
  obtain ⟨cut, hp, hv⟩ := run_view (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hb
  change (prodCursor keep r j .start).prepare (prodArgs r j) (σ.view (prodAgent r j)) = some cut at hp
  change σ'.view (prodAgent r j) = _ at hv
  rw [cell_view (a := prodAgent r j) (c := ⟨r, [j + 1]⟩) rfl σ' (inAddr r (2 * j + k)) (prod_vis r j _ _),
    cell_view (a := prodAgent r j) (c := ⟨r, [j + 1]⟩) rfl σ (gemmAddr r (2 * j + k)) (prod_vis r j _ _)]
  change (σ'.view (prodAgent r j)).mem (ViewName.ofSpace (prodAgent r j) (.global r) "input") (2 * j + k) =
    fp16Cell (fp16Val ((σ.view (prodAgent r j)).mem (ViewName.ofSpace (prodAgent r j) (.global r) "gemm_out") (2 * j + k)))
  rw [hv]
  change σ.view (prodAgent r j) = { prodRegs j with mem := (σ.view (prodAgent r j)).mem } at hI
  generalize σ.view (prodAgent r j) = b at hI hp ⊢
  rw [hI] at hp
  rw [A2AConsumerGuards.state_of_prepare hp]
  have F := gemm_store keep r j k hk b.mem
  unfold GemmStore at F
  rw [F, ld_eq]
  rfl

/-- The consumer CTA reads rank `r`'s `input` under its plain name. -/
theorem cta_input (r : Fin 2) (σ : DistState) (i : Nat) :
    (σ.view (ctaAgent r)).mem "input" i = σ.cell (inAddr r i) := by
  rw [cell_view (a := ctaAgent r) (c := ⟨r, [0]⟩) rfl σ (inAddr r i) (cta_vis r _ _)]
  show _ = (σ.view (ctaAgent r)).mem (ViewName.ofSpace (ctaAgent r) (.global r) "input") i
  rw [cta_name]

/-! ### The payload invariant -/

/-- The payload values, by the agents' positions. -/
structure VInv (init : DistState) (s : Config PC) : Prop where
  gemm : ∀ r i : Nat, s.mem.cell (gemmAddr r i) = init.cell (gemmAddr r i)
  inp : ∀ r j : Fin 2, 1 ≤ posAt s (.prod r j) → ∀ k, k < 2 →
    s.mem.cell (inAddr r (2 * j + k)) = fp16Cell (gv init r (2 * j + k))
  sym : ∀ r : Fin 2, 3 ≤ posAt s (.cta r) → ∀ p : Fin 2,
    s.mem.cell (symAddr p r) = fp16Cell (gv init r (2 * p) + gv init r (2 * p + 1))

theorem vinv_init (keep : Bool) (w : CellWrites) (init : DistState) : VInv init ((launch keep w).initial init) where
  gemm _ _ := rfl
  inp r j h := by rw [posAt_init] at h; omega
  sym r h := by rw [posAt_init] at h; omega

/-- A producer that has fired its counter RMW has run its GEMM store. -/
theorem stored_of_fired {keep : Bool} {w : CellWrites} {s : Config PC} (hu : UInv keep w s) (hg : GInv keep s)
    (hc : CInv keep s) {r j : Fin 2} (hn : ¬ Pending keep s r j) : 1 ≤ posAt s (.prod r j) := by
  have hx := hg (.prod r j)
  have ha := hu.2.2.2.2 (.prod r j)
  unfold posAt
  change ¬ PendC keep r j (s.pc (Who.prod r j).agent) at hn
  rcases hpc : s.pc (Who.prod r j).agent with _ | c
  · simp [pos, top]
  · cases c with
    | ready p =>
      rw [hpc] at hx hn
      rcases hx with hI | rfl
      · cases p with
        | prod s0 =>
          cases s0 with
          | start => exact (hn trivial).elim
          | _ => simp [pos, ord, ordP]
        | _ => exact hI.elim
      · exact (hc.2.2 _ hpc).elim
    | waiting h t k =>
      rw [hpc] at ha
      obtain ⟨p, hgp, rfl, -⟩ := ha
      have hs : (grpOf keep (.prod r j) p).isSome := by rw [hgp]; rfl
      have := (ord_cont keep (.prod r j) p hs vstar).1
      simp only [pos, this]; omega

/-- When the consumer CTA of rank `r` is at its peer-store stage, both producers of rank
`r` have fired their counter RMW: its wait followed a ready store (`wait_rdy`), and that
store followed both RMWs (`LastAt`). -/
theorem fired_at_store {keep : Bool} {s : Config PC} (hh : HInv keep s) {r : Fin 2}
    (atPC : s.pc (ctaAgent r) = some (.ready (.cta .afterReady))) (j : Fin 2) : ¬ Pending keep s r j := by
  obtain ⟨w0, hw⟩ := hh.cta_wait r (by rw [atPC]; exact id)
  obtain ⟨j0, z, -, hz⟩ := hh.wait_rdy r w0 hw
  obtain ⟨q, -, hq, ho⟩ := hh.last r j0 z (.inl hz)
  intro hp
  by_cases e : j = j0
  · subst e; exact hh.pend_none r j hp q hq
  · obtain ⟨q', -, hq', -⟩ := ho j e
    exact hh.pend_none r j hp q' hq'

/-- The invariant after a segment of agent `x` at stage `p`, run under its invariant. -/
theorem vinv_seg {keep : Bool} {w : CellWrites} {init : DistState} {s u : Config PC} {x : Who} {p : PC}
    (hv : VInv init s) (hu : UInv keep w s) (hg : GInv keep s) (hc : CInv keep s) (hh : HInv keep s)
    (hI : Inv keep x p (s.mem.view x.agent)) (atPC : s.pc x.agent = some (.ready p))
    (success : ((stagesOf keep x).program.segment p).run s.mem = some u.mem)
    (hpc : u.pc = Function.update s.pc x.agent (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor) :
    VInv init u := by
  have hx0 : posAt s x = 2 * ord p := by simp [posAt, atPC, pos]
  have hoth : ∀ y, y ≠ x → posAt u y = posAt s y := fun y hy => posAt_upd s x y _ hy u hpc
  refine ⟨fun r i => ?_, fun r j hpos k hk => ?_, fun r hpos p' => ?_⟩
  · rw [seg_keep hI success (footW_gemm x p r i), hv.gemm]
  · by_cases e : x = .prod r j ∧ p = .prod .start
    · obtain ⟨rfl, rfl⟩ := e
      rw [prod_store keep r j hI success k hk, hv.gemm]; rfl
    · have hq : footW x p (inAddr r (2 * j + k)) = Bool.false := by
        cases h : footW x p (inAddr r (2 * j + k))
        · rfl
        · exact (e (footW_in (by omega) h)).elim
      rw [seg_keep hI success hq]
      refine hv.inp r j ?_ k hk
      by_cases ex : Who.prod r j = x
      · subst ex
        cases p with
        | prod s0 =>
          cases s0 with
          | start => exact (e ⟨rfl, rfl⟩).elim
          | _ => rw [hx0]; simp [ord, ordP]
        | _ => exact hI.elim
      · rw [← hoth _ ex]; exact hpos
  · by_cases e : x = .cta r ∧ p = .cta .afterReady
    · obtain ⟨rfl, rfl⟩ := e
      rw [cta_store keep r hI success p', topkCell_eq, cta_input, cta_input]
      have hst : ∀ j : Fin 2, 1 ≤ posAt s (.prod r j) := fun j =>
        stored_of_fired hu hg hc (fired_at_store hh atPC j)
      have h0 : s.mem.cell (inAddr r (2 * p')) = fp16Cell (gv init r (2 * p')) := hv.inp r p' (hst p') 0 (by omega)
      rw [h0, hv.inp r p' (hst p') 1 (by omega)]
      rfl
    · have hq : footW x p (symAddr p' r) = Bool.false := by
        cases h : footW x p (symAddr p' r)
        · rfl
        · exact (e (footW_sym h)).elim
      rw [seg_keep hI success hq]
      refine hv.sym r ?_ p'
      by_cases ex : Who.cta r = x
      · subst ex
        cases p with
        | cta s0 =>
          cases s0 with
          | start =>
            have hs : (grpOf keep (.cta r) (.cta .start)).isSome := rfl
            rw [posAt_self s _ _ u hpc] at hpos
            change 3 ≤ segPos keep (.cta r) (.cta .start) at hpos
            rw [segPos_some keep _ _ hs] at hpos
            simp [ord, ordC] at hpos
          | afterReady => exact (e ⟨rfl, rfl⟩).elim
          | _ => rw [hx0]; simp [ord, ordC]
        | _ => exact hI.elim
      · rw [← hoth _ ex]; exact hpos

/-- The invariant after agent `x` fires the group of its stage `p`: no event touches a
payload cell, and no agent moves back. -/
theorem vinv_fire {keep : Bool} {w : CellWrites} {init : DistState} {s : Config PC} {x : Who} {p : PC}
    {h : Emission} {t : List Emission} {final : Machine} {vs : List (Option MemCell)}
    (hv : VInv init s) (atPC : s.pc x.agent = some (.waiting h t ((stagesOf keep x).cont p)))
    (hg : grpOf keep x p = some (h, t))
    (events : FireGroup (launch keep w) x.agent s.toMachine (h :: t) final vs) :
    VInv init { final with pc := Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs))) } := by
  generalize hu : ({ final with pc := Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs))) } : Config PC) = u
  have hum : u.mem = final.mem := by rw [← hu]
  have hupc : u.pc = Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs))) := by rw [← hu]
  have hs : (grpOf keep x p).isSome := by rw [hg]; rfl
  have oc := ord_cont keep x p hs vs
  have oc' := (ord_cont keep x p hs vstar).1
  have hx0 : posAt s x = 2 * ord p + 1 := by simp only [posAt, atPC, pos, oc']; omega
  have hx1 : posAt u x = 2 * ord p + 2 := by
    rw [posAt_self s x _ u hupc]; simp only [pos, oc.1]; omega
  have back : ∀ y T, T % 2 = 1 → T ≤ posAt u y → T ≤ posAt s y := by
    intro y T hT h
    by_cases e : y = x
    · subst e; rw [hx1] at h; rw [hx0]; omega
    · rw [posAt_upd s x y _ e u hupc] at h; exact h
  have keepC : ∀ q : Addr, q.region = "input" ∨ q.region = "symm" ∨ q.region = "gemm_out" →
      u.mem.cell q = s.mem.cell q := fun q hq => by
    rw [hum]
    exact fireGroup_cell events (fun e he k md hk =>
      issued_noData (.inr ⟨x, p, h, t, e, rfl, hg, he⟩) hk hq)
  refine ⟨fun r i => ?_, fun r j hpos k hk => ?_, fun r hpos p' => ?_⟩
  · rw [keepC _ (.inr (.inr rfl)), hv.gemm]
  · rw [keepC _ (.inl rfl)]; exact hv.inp r j (back _ 1 rfl hpos) k hk
  · rw [keepC _ (.inr (.inl rfl))]; exact hv.sym r (back _ 3 rfl hpos) p'

/-- The invariant after one step of the launch, on a state with the run invariants. -/
theorem vinv_step {keep : Bool} {w : CellWrites} {init : DistState} {s u : Config PC} {ch : Choice}
    (hu : UInv keep w s) (hi : GInv keep s) (hc : CInv keep s) (hh : HInv keep s) (hv : VInv init s)
    (st : step (launch keep w) s ch u) : VInv init u := by
  have hu0 := hu
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := by
      rcases hx with hx | rfl
      · exact hx
      · exact (hc.2.2 x atPC).elim
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem g
    rw [launch_program] at success
    refine vinv_seg hv hu0 hi hc hh hI atPC success ?_
    simp only [hnx]
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur : ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this
    obtain ⟨p, hg, rfl, -⟩ := hcur
    exact vinv_fire hv atPC hg events
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

/-- **The payload along every run.** -/
theorem vinv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init) (hr : ReadyClear init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : VInv init f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → GInv keep s → CInv keep s →
      HInv keep s → VInv init s → VInv init f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ _ _ _ hv => hv
    | cons st _ ih =>
      exact fun hu hg hc hh hv => ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st)
        (hinv_step hu hg hc hh st) (vinv_step hu hg hc hh hv st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart) (cinv_init keep w init hz)
    (hinv_init keep w init hr) (vinv_init keep w init)

/-! ### The final `symm` and the host reduction -/

/-- **Every finished run** leaves in peer `p`'s `symm[r]` the FP16 cell of the sum of rank
`r`'s GEMM rows `2p` and `2p + 1`. -/
theorem a2a_symm {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init) (hr : ReadyClear init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (hdone : Complete f) (p r : Fin 2) :
    f.mem.cell (symAddr p r) = fp16Cell (gv init r (2 * p) + gv init r (2 * p + 1)) :=
  (vinv_run hstart hz hr run).sym r (by simp [posAt, hdone.1, pos, top]) p

/-- The host's `torch.sum(symm.view(num_ranks, -1, N), dim=0)` (pin 758) on rank `p`, with
one token per rank and `N = 1`: the FP16 readings of `symm[0]` and `symm[1]`, added in
rank order, in the real semantics. -/
def hostSum (m : DistState) (p : Nat) : ℝ := fp16Val (m.cell (symAddr p 0)) + fp16Val (m.cell (symAddr p 1))

/-- The GEMM rows as the reference's input: rank `q`, token `t`, expert slot `k`, the
one column. Row `2t + k` of rank `q`'s `input` (`offs_in`, pin 603, at `TOPK = 2`). -/
def rowsOf (init : DistState) : Fin 2 → Fin (2 * 1) → Fin 2 → Fin 1 → ℝ :=
  fun q t k _ => gv init q (2 * t + k)

/-- The rank order of the host's sum: rank 0, then rank 1. -/
def hostOrder : Fin 2 → Fin 1 × Fin 1 → ReduceOrder (Fin 2) := fun _ _ => .add (.input 0) (.input 1)

/-- **The host output is the reference.** On every finished run, the host reduction on
rank `p` equals `Reference.output` (the signed `reduceScatter` of the per-rank top-k sums)
at rank `p`'s token. -/
theorem host_output {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init) (hr : ReadyClear init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (hdone : Complete f) (p : Fin 2) :
    hostSum f.mem p = Reference.output hostOrder (rowsOf init) p (0, 0) := by
  have h0 : f.mem.cell (symAddr p 0) = fp16Cell (gv init 0 (2 * p) + gv init 0 (2 * p + 1)) :=
    a2a_symm hstart hz hr run hdone p 0
  have h1 : f.mem.cell (symAddr p 1) = fp16Cell (gv init 1 (2 * p) + gv init 1 (2 * p + 1)) :=
    a2a_symm hstart hz hr run hdone p 1
  simp only [hostSum]
  rw [h0, h1, fp16Val_cell, fp16Val_cell]
  unfold Reference.output hostOrder
  rw [reduceScatter_twoRanks]
  fin_cases p <;> simp [Fin.sum_univ_two, rowsOf, finProdFinEquiv]

#axiomsClean gemm_store
#axiomsClean cta_store
#axiomsClean prod_store
#axiomsClean vinv_run
#axiomsClean a2a_symm
#axiomsClean host_output
#print_trust_assumptions vinv_run
#print_trust_assumptions host_output

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerPayload
