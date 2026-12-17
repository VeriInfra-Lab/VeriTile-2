import bench.dist.moe.allgather_group_gemm.Proofs.SwizzleKernel
import VeriTile.Dist.CurrentStreamOrder.Source
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D6 Routing-to-Consumer Stream-Ordered Memory Handoff (#1945)

Sits **beside** the signed D6 rows (`Consumer.consumer_launch`, `Consumer.source_launch_body`) and
the Part 1 / Part 2 functional proofs (`RoutingKernels.lean`, `SwizzleKernel.lean`) without editing
any existing D6 file.

Models the full three-kernel same-stream GPU launch sequence in `allgather_group_gemm_fixed.py`
(L186 → L238 → L456) inside a single `VeriTile.Dist.Launch`:

1. **Kernel 1 (`calc_sorted_gather_index_kernel[(1,)]`, L186):** one CTA (`k1Cta`) with two
   participating thread agents (`k1Thread 0`, `k1Thread 1`) executing the 5 phases (zero-init `hist`,
   atomic histogram `runHistPhase`, prefix sums + `M_pad`, reset `hist` + `0xffffffff` padding of
   `sorted`, atomic scatter into `hist` and `sorted`) separated by 4 explicit CTA `__syncthreads()`
   phase barriers (`.phase k1Cta 0..3`, ordered exclusively by `RoundEdge`), followed by the
   B3(b) stream-completion release markers on `streamWord1`.
2. **Kernel 2 (`threadblock_swizzle_ag_moe_kernel[(1,)]`, L238):** one CTA (`k2Cta`) with two
   participating thread agents (`k2Thread 0`, `k2Thread 1`) acquiring `streamWord1 ≥ 2` under
   signed B3(b) `CurrentStreamOrder.sourceCompletion` (`same_rank_current_stream_order`), executing
   the 5 swizzle phases (reading `hist` written by Kernel 1, zero-init `stageHist`, atomic stage
   histogram `runStageHistPhase`, stage prefix sum `stageAcc`, scatter into `experts`/`tiled`/
   `segS`/`segE` + `ntiles[0]`) separated by 4 explicit CTA `__syncthreads()` phase barriers
   (`.phase k2Cta 0..3`, ordered by `RoundEdge`), followed by the B3(b) stream-completion release
   markers on `streamWord2`.
3. **Kernel 3 (`kernel_consumer_m_parallel_scatter_group_gemm[grid]`, L456):** `gridSize` consumer
   CTAs (`gridAgent rank p`, `p < gridSize`) each acquiring `streamWord2 ≥ 2` under signed B3(b)
   `same_rank_current_stream_order` and then running the exact signed consumer body
   `Consumer.consumerStmts`.

Main results:
- **Discharged memory handoff (`routing_stream_handoff_launch` &
  `routing_stream_handoff_discharges_consumer_launch`):** proves `SoundLaunch`, `DRF`, `¬ Fault`,
  `ImplementsAll`, `CanCompleteFromEveryPrefix`, and `Completes` on the unified stream-ordered
  launch — **discharging all four `hsorted_mem`, `htiled_mem`, `hexperts_mem`, `hntp_mem`
  premises** directly from the stream-ordered execution, with ONLY A20
  `d6_fixed_allgather_gathered` and B3(b) `same_rank_current_stream_order` as trust assumptions
  and ZERO new `CountingEdge`s.
- **Must-fail negatives (`dropped_k1_phase_barrier_not_drf`, `dropped_stream_order_not_drf`):**
  dropping one intra-kernel `__syncthreads()` barrier (L151 between padding and scatter) OR
  dropping the inter-kernel B3(b) stream wait causes `¬ DRF` (explicit `DataRace`) and breaks
  the memory handoff / consumer FP16 output.
- **Non-vacuous concrete instance (`demo_routing_stream_handoff`):** full completing run on
  `demoCfg` starting from stale routing buffers (zero `h*_mem` assumptions!), crossing all 8
  CTA barriers and both B3(b) stream handoffs, yielding non-identity `tiled_m = [1, 0, 2]`,
  `ntiles = 3`, and exact nonzero FP16 output `c = [2, 3, 4, 10]`. -/

namespace VeriTile.Bench.MoeAGGroupGemm.StreamHandoff

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Bench.MoeAGGroupGemm.Routing VeriTile.Bench.MoeAGGroupGemm.Swizzle
open CurrentStreamOrder

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## Section 1: Cell-read/write helpers and generic footprint-sound memory segments -/

/-- Read a `MemCell` as an `.int` value (defaulting to `0`), matching `BlockState.readMemValue .int`. -/
def cellInt (c : MemCell) : Int :=
  match c.readAs .int with
  | some v => v
  | none => 0

@[simp] theorem cellInt_of_int (v : Int) : cellInt (MemCell.of .int v) = v := rfl

/-- Read an `.int` cell from device memory of `rank`. -/
def readCellInt (σ : DistState) (rank : Rank) (r : RegionName) (o : Nat) : Int :=
  cellInt (σ.cell ⟨.global rank, r, o⟩)

/-- Read a nonnegative `.int` cell as `Nat`. -/
def readCellNat (σ : DistState) (rank : Rank) (r : RegionName) (o : Nat) : Nat :=
  (readCellInt σ rank r o).toNat

theorem tbl_eq_readCellInt (σ : DistState) (rank : Rank) (p : Nat) {r : RegionName}
    (hr : PlainRegion r) (o : Nat) :
    tbl (σ.view (gridAgent rank p)) r o = readCellInt σ rank r o := by
  unfold tbl BlockState.readMemValue BlockState.readMemTyped readCellInt cellInt
  rw [view_mem_plain σ rank p hr o]
  rfl

theorem readCellInt_congr {σ₁ σ₂ : DistState} {rank : Rank} {r : RegionName} {o : Nat}
    (h : σ₁.cell ⟨.global rank, r, o⟩ = σ₂.cell ⟨.global rank, r, o⟩) :
    readCellInt σ₁ rank r o = readCellInt σ₂ rank r o := by
  simp [readCellInt, h]

theorem readCellNat_congr {σ₁ σ₂ : DistState} {rank : Rank} {r : RegionName} {o : Nat}
    (h : σ₁.cell ⟨.global rank, r, o⟩ = σ₂.cell ⟨.global rank, r, o⟩) :
    readCellNat σ₁ rank r o = readCellNat σ₂ rank r o := by
  simp [readCellNat, readCellInt, h]

/-- Build a pure no-op `Segment` for any agent `a`. -/
def noopSeg (a : Agent) : Segment where
  agent := a
  run := some
  reads _ := ∅
  writes _ := ∅

theorem noopSeg_footprintSound (a : Agent) : (noopSeg a).FootprintSound where
  frame σ σ' h p _ := by cases h; rfl
  confined σ σ' h := by
    cases h
    refine ⟨⟨σ.view a, ?_⟩, fun b _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => exact (DistState.setBlock_block σ c.rank c.pid).symm
    | group c g => exact (DistState.setSubView_subView σ (.group c g)).symm
    | thread c g t => exact (DistState.setSubView_subView σ (.thread c g t)).symm
  reads_determine σ₁ σ₂ _ hloc := ⟨rfl, rfl, fun σ₁' h => by cases h; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩

/-- Build a pure memory-updating `Segment` for an agent `a` (CTA/group/thread) that writes only
visible global cells via `upd` and preserves every agent's local context. -/
noncomputable def cellSeg (a : Agent) (reads writes : DistState → Set Addr)
    (upd : DistState → Addr → MemCell) : Segment where
  agent := a
  run σ := some (σ.setView a { σ.view a with mem := fun n o => upd σ (ViewName.address a n o) })
  reads := reads
  writes := writes

theorem cellSeg_run_cell {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (writes : DistState → Set Addr) (upd : DistState → Addr → MemCell)
    (hvis : ∀ σ p, p ∈ writes σ → ViewName.Visible a p)
    (hframe : ∀ σ p, p ∉ writes σ → upd σ p = σ.cell p)
    (σ : DistState) (p : Addr) :
    (σ.setView a { σ.view a with mem := fun n o => upd σ (ViewName.address a n o) }).cell p =
      upd σ p := by
  have hsv : σ.setView a { σ.view a with mem := fun n o => upd σ (ViewName.address a n o) } =
      σ.setSubView a { σ.view a with mem := fun n o => upd σ (ViewName.address a n o) } := by
    cases a with
    | rank _ => simp [Agent.cta?] at ha
    | cta _ => rfl
    | group _ _ => rfl
    | thread _ _ _ => rfl
  rw [hsv]
  by_cases hv : ViewName.Visible a p
  · rw [DistState.cell_setSubView_of_visible σ ha _ p hv]
    simp [ViewName.address_name a p hv]
  · rw [DistState.cell_setSubView_of_not_visible σ a _ p hv]
    exact (hframe σ p (fun hw => hv (hvis σ p hw))).symm

theorem sameLocal_of_fields {a : Agent} {σ₁ σ₂ : DistState}
    (hreg : (σ₁.view a).regs = (σ₂.view a).regs)
    (hpid : (σ₁.view a).pids = (σ₂.view a).pids)
    (hundef : (σ₁.view a).undef = (σ₂.view a).undef)
    (hnp : (σ₁.view a).numPids = (σ₂.view a).numPids) :
    DistState.SameLocal a σ₁ σ₂ := by
  unfold DistState.SameLocal
  cases h1 : σ₁.view a
  cases h2 : σ₂.view a
  simp only [h1, h2] at hreg hpid hundef hnp ⊢
  subst hreg hpid hundef hnp
  rfl

theorem cellSeg_sameLocal {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (σ : DistState) (f : RegionName → Nat → MemCell) (b : Agent) :
    DistState.SameLocal b σ (σ.setView a { σ.view a with mem := f }) := by
  by_cases hba : b = a
  · subst hba
    have hset := DistState.subView_setSubView σ ha { σ.view b with mem := f }
    have hpids := DistState.subView_pids σ ha
    have hproj : (σ.subView b).regs = (σ.context b).regs ∧
        (σ.subView b).undef = (σ.context b).undef ∧
        (σ.subView b).numPids = (σ.context b).numPids := by
      cases b with
      | rank _ => simp [Agent.cta?] at ha
      | cta c' => simp [Agent.cta?] at ha; subst ha; exact ⟨rfl, rfl, rfl⟩
      | group c' g => simp [Agent.cta?] at ha; subst ha; exact ⟨rfl, rfl, rfl⟩
      | thread c' g t => simp [Agent.cta?] at ha; subst ha; exact ⟨rfl, rfl, rfl⟩
    have hv1 : (σ.setView b { σ.view b with mem := f }).view b =
        (σ.setSubView b { σ.view b with mem := f }).subView b := by
      rw [DistState.setView_eq_setSubView, DistState.view_eq_subView]
    apply sameLocal_of_fields
    · rw [hv1, hset]
    · rw [hv1, hset, DistState.view_eq_subView]; exact hpids
    · rw [hv1, hset, DistState.view_eq_subView]; exact hproj.2.1
    · rw [hv1, hset, DistState.view_eq_subView]; exact hproj.2.2
  · exact DistState.sameLocal_setView_ne σ hba _

theorem sameLocal_symm {a : Agent} {σ₁ σ₂ : DistState} (h : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a σ₂ σ₁ := by
  unfold DistState.SameLocal at h
  have hr := congrArg BlockState.regs h; dsimp at hr
  have hp := congrArg BlockState.pids h; dsimp at hp
  have hu := congrArg BlockState.undef h; dsimp at hu
  have hn := congrArg BlockState.numPids h; dsimp at hn
  exact sameLocal_of_fields hr.symm hp.symm hu.symm hn.symm

theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at h1 h2
  have hr1 := congrArg BlockState.regs h1; dsimp at hr1
  have hr2 := congrArg BlockState.regs h2; dsimp at hr2
  have hp1 := congrArg BlockState.pids h1; dsimp at hp1
  have hp2 := congrArg BlockState.pids h2; dsimp at hp2
  have hu1 := congrArg BlockState.undef h1; dsimp at hu1
  have hu2 := congrArg BlockState.undef h2; dsimp at hu2
  have hn1 := congrArg BlockState.numPids h1; dsimp at hn1
  have hn2 := congrArg BlockState.numPids h2; dsimp at hn2
  exact sameLocal_of_fields (hr1.trans hr2) (hp1.trans hp2) (hu1.trans hu2) (hn1.trans hn2)

theorem cellSeg_footprintSound {a : Agent} {c : Cta} (ha : a.cta? = some c)
    (reads writes : DistState → Set Addr) (upd : DistState → Addr → MemCell)
    (hvis : ∀ σ p, p ∈ writes σ → ViewName.Visible a p)
    (hframe : ∀ σ p, p ∉ writes σ → upd σ p = σ.cell p)
    (hdet : ∀ σ₁ σ₂, DistState.AgreesOn (reads σ₁) σ₁ σ₂ →
      reads σ₂ = reads σ₁ ∧ writes σ₂ = writes σ₁ ∧
      ∀ p ∈ writes σ₁, upd σ₁ p = upd σ₂ p) :
    (cellSeg a reads writes upd).FootprintSound where
  frame σ σ' hrun p hp := by
    cases hrun
    rw [cellSeg_run_cell ha writes upd hvis hframe σ p]
    exact hframe σ p hp
  confined σ σ' hrun := by
    cases hrun
    exact ⟨⟨_, rfl⟩, fun b _ _ => cellSeg_sameLocal ha σ _ b⟩
  reads_determine σ₁ σ₂ hag hloc := by
    obtain ⟨hr, hw, hu⟩ := hdet σ₁ σ₂ hag
    refine ⟨hr, hw, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨_, rfl, fun p hp => ?_, ?_⟩
    · rw [cellSeg_run_cell ha writes upd hvis hframe σ₁ p,
          cellSeg_run_cell ha writes upd hvis hframe σ₂ p]
      exact hu p hp
    · exact sameLocal_trans (sameLocal_symm (cellSeg_sameLocal ha σ₁ _ a))
        (sameLocal_trans hloc (cellSeg_sameLocal ha σ₂ _ a))

/-! ## Section 2: Buffer layout, agents, CTA barriers, and B3(b) stream bookkeeping -/

/-- All 20 device-memory regions of the three-kernel D6 pipeline (`calc_sorted_gather_index` →
`threadblock_swizzle` → `kernel_consumer_m_parallel_scatter_group_gemm`) plus the 2 private
B3(b) stream-order bookkeeping words (`stream1`, `stream2`). -/
structure StreamBuffers where
  a : RegionName
  b : RegionName
  c : RegionName
  sorted : RegionName
  experts : RegionName
  tiled : RegionName
  ntiles : RegionName
  topk : RegionName
  hist : RegionName
  padAcc : RegionName
  rankAcc : RegionName
  mpad : RegionName
  swizRankAcc : RegionName
  ntilesAcc : RegionName
  ntilesTmp : RegionName
  stageHist : RegionName
  offInStage : RegionName
  stageAcc : RegionName
  segS : RegionName
  segE : RegionName
  stream1 : RegionName
  stream2 : RegionName

/-- Complete list of all 22 regions in `StreamBuffers`. -/
def StreamBuffers.allRegions (B : StreamBuffers) : List RegionName :=
  [B.a, B.b, B.c, B.sorted, B.experts, B.tiled, B.ntiles,
   B.topk, B.hist, B.padAcc, B.rankAcc, B.mpad,
   B.swizRankAcc, B.ntilesAcc, B.ntilesTmp, B.stageHist, B.offInStage, B.stageAcc,
   B.segS, B.segE, B.stream1, B.stream2]

/-- Regions that the three-kernel pipeline may modify (everything except `a`, `b`, `topk`). -/
def StreamBuffers.writableRegions (B : StreamBuffers) : List RegionName :=
  [B.c, B.sorted, B.experts, B.tiled, B.ntiles,
   B.hist, B.padAcc, B.rankAcc, B.mpad,
   B.swizRankAcc, B.ntilesAcc, B.ntilesTmp, B.stageHist, B.offInStage, B.stageAcc,
   B.segS, B.segE, B.stream1, B.stream2]

/-- Every region is a plain device buffer and all 22 region names are pairwise distinct. -/
structure StreamBuffers.Valid (B : StreamBuffers) : Prop where
  plain : ∀ r ∈ B.allRegions, PlainRegion r
  nodup : B.allRegions.Nodup

theorem StreamBuffers.Valid.launchBuffers {B : StreamBuffers} (hB : B.Valid) :
    LaunchBuffers B.a B.b B.c B.sorted B.experts B.tiled B.ntiles where
  plain r hr := by
    apply hB.plain r
    simp only [StreamBuffers.allRegions, List.mem_cons, List.not_mem_nil, or_false] at hr ⊢
    rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> tauto
  out_ne := by
    have hnd := hB.nodup
    simp only [StreamBuffers.allRegions, List.nodup_cons, List.mem_cons, List.not_mem_nil,
      or_false, not_or] at hnd
    obtain ⟨⟨_, hca, _⟩, ⟨hcb, _⟩, ⟨hcs, hce, hct, hcn, _⟩, _⟩ := hnd
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or]
    exact ⟨Ne.symm hca, Ne.symm hcb, hcs, hce, hct, hcn⟩

/-- CTA of Kernel 1 (`calc_sorted_gather_index_kernel[(1,)]`, L186): pid `[gridSize]`, disjoint
from consumer CTAs `p < gridSize`. -/
def k1Cta (rank gridSize : Nat) : Cta := ⟨rank, [gridSize]⟩

/-- CTA of Kernel 2 (`threadblock_swizzle_ag_moe_kernel[(1,)]`, L238): pid `[gridSize + 1]`,
disjoint from consumer CTAs and Kernel 1. -/
def k2Cta (rank gridSize : Nat) : Cta := ⟨rank, [gridSize + 1]⟩

/-- Thread agent `i ∈ {0, 1}` inside Kernel 1's CTA. -/
def k1Thread (rank gridSize : Nat) (i : Fin 2) : Agent :=
  .thread (k1Cta rank gridSize) 0 i.val

/-- Thread agent `i ∈ {0, 1}` inside Kernel 2's CTA. -/
def k2Thread (rank gridSize : Nat) (i : Fin 2) : Agent :=
  .thread (k2Cta rank gridSize) 0 i.val

def k1Roster (rank gridSize : Nat) : List Agent :=
  [k1Thread rank gridSize 0, k1Thread rank gridSize 1]

def k2Roster (rank gridSize : Nat) : List Agent :=
  [k2Thread rank gridSize 0, k2Thread rank gridSize 1]

theorem k1Thread_ne_k2Thread (rank gridSize : Nat) (i j : Fin 2) :
    k1Thread rank gridSize i ≠ k2Thread rank gridSize j := by
  intro h
  simp [k1Thread, k2Thread, k1Cta, k2Cta] at h

theorem k1Thread_ne_gridAgent (rank gridSize p : Nat) (i : Fin 2) :
    k1Thread rank gridSize i ≠ gridAgent rank p := by
  intro h; cases h

theorem k2Thread_ne_gridAgent (rank gridSize p : Nat) (i : Fin 2) :
    k2Thread rank gridSize i ≠ gridAgent rank p := by
  intro h; cases h

theorem k1Thread_0_ne_1 (rank gridSize : Nat) :
    k1Thread rank gridSize 0 ≠ k1Thread rank gridSize 1 := by
  intro h; simp [k1Thread] at h

theorem k2Thread_0_ne_1 (rank gridSize : Nat) :
    k2Thread rank gridSize 0 ≠ k2Thread rank gridSize 1 := by
  intro h; simp [k2Thread] at h

theorem k1Roster_nodup (rank gridSize : Nat) : (k1Roster rank gridSize).Nodup := by
  simp [k1Roster, k1Thread_0_ne_1]

theorem k2Roster_nodup (rank gridSize : Nat) : (k2Roster rank gridSize).Nodup := by
  simp [k2Roster, k2Thread_0_ne_1]

/-- Private B3(b) stream-order word for Kernel 1 → Kernel 2 (L186 → L238). -/
def streamWord1 (B : StreamBuffers) (rank : Rank) : Addr := ⟨.global rank, B.stream1, 0⟩

/-- Private B3(b) stream-order word for Kernel 2 → Consumer (L238 → L456). -/
def streamWord2 (B : StreamBuffers) (rank : Rank) : Addr := ⟨.global rank, B.stream2, 0⟩

/-- B3(b) `CurrentStreamOrder.Bookkeeping` for Kernel 1 → Kernel 2. -/
def book1 (B : StreamBuffers) (rank gridSize : Nat) : Bookkeeping where
  word := streamWord1 B rank
  reserved := {p | p.region ≠ B.stream1}
  participants := k1Roster rank gridSize

/-- B3(b) `CurrentStreamOrder.Bookkeeping` for Kernel 2 → Consumer. -/
def book2 (B : StreamBuffers) (rank gridSize : Nat) : Bookkeeping where
  word := streamWord2 B rank
  reserved := {p | p.region ≠ B.stream2}
  participants := k2Roster rank gridSize

/-- B3(b) `CurrentStreamOrder.Use` for Kernel 1 (L186) → Kernel 2 thread `i` (L238) on the same
rank and current stream. -/
def use12 (rank gridSize streamId : Nat) (i : Fin 2) : Use where
  stream := ⟨rank, streamId⟩
  first := ⟨k1Thread rank gridSize 0, "allgather_group_gemm_fixed.py:186:calc_sorted_gather_index_kernel", 0⟩
  second := ⟨k2Thread rank gridSize i, "allgather_group_gemm_fixed.py:238:threadblock_swizzle_ag_moe_kernel", i.val⟩
  submission := 0
  later := .queued ⟨rank, streamId⟩ 1

/-- B3(b) `CurrentStreamOrder.Use` for Kernel 2 (L238) → Consumer CTA `p` (L456) on the same rank
and current stream. -/
def use23 (rank gridSize streamId p : Nat) : Use where
  stream := ⟨rank, streamId⟩
  first := ⟨k2Thread rank gridSize 0, "allgather_group_gemm_fixed.py:238:threadblock_swizzle_ag_moe_kernel", 0⟩
  second := ⟨gridAgent rank p, "allgather_group_gemm_fixed.py:456:kernel_consumer_m_parallel_scatter_group_gemm", p⟩
  submission := 1
  later := .queued ⟨rank, streamId⟩ 2

theorem use12_admitted (rank gridSize streamId : Nat) (i : Fin 2) :
    (use12 rank gridSize streamId i).Admitted := by
  refine ⟨rfl, rfl, ?_, rfl, Nat.zero_lt_one⟩
  simp [use12]

theorem use23_admitted (rank gridSize streamId p : Nat) :
    (use23 rank gridSize streamId p).Admitted := by
  refine ⟨rfl, rfl, ?_, rfl, Nat.lt_succ_self 1⟩
  simp [use23]

theorem book1_valid (B : StreamBuffers) (rank gridSize streamId : Nat) (i : Fin 2) :
    (book1 B rank gridSize).Valid (use12 rank gridSize streamId i) := by
  refine ⟨rfl, ?_, k1Roster_nodup rank gridSize, by simp [book1, k1Roster], ?_⟩
  · simp [book1, streamWord1]
  · intro a ha
    simp only [book1, k1Roster, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl <;> rfl

theorem book2_valid (B : StreamBuffers) (rank gridSize streamId p : Nat) :
    (book2 B rank gridSize).Valid (use23 rank gridSize streamId p) := by
  refine ⟨rfl, ?_, k2Roster_nodup rank gridSize, by simp [book2, k2Roster], ?_⟩
  · simp [book2, streamWord2]
  · intro a ha
    simp only [book2, k2Roster, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl <;> rfl

/-! ## Section 3: Pure scatter-map helpers linking phase updates to `RoutingKernels` / `SwizzleKernel` -/

/-- Bounded `topk_ids` read from `σ`. -/
def topkOf (cfg : RoutingConfig) (B : StreamBuffers) (rank : Rank) (σ : DistState) : Nat → Nat :=
  fun t => if t < cfg.M then readCellNat σ rank B.topk t else 0

/-- Bounded `hist` (`ntokens_by_rank_by_expert`) read from `σ`. -/
def histOf (cfg : RoutingConfig) (B : StreamBuffers) (rank : Rank) (σ : DistState) : Hist :=
  fun r e => if r < cfg.tpSize ∧ e < cfg.numExperts then
    readCellNat σ rank B.hist (r * cfg.numExperts + e) else 0

/-- Bounded `padAcc` (`ntokens_pad_by_expert_acc`) read from `σ`. -/
def padAccOf (cfg : RoutingConfig) (B : StreamBuffers) (rank : Rank) (σ : DistState) : Nat → Nat :=
  fun e => if e < cfg.numExperts then readCellNat σ rank B.padAcc e else 0

/-- Bounded `rankAcc` (`ntokens_by_expert_by_rank_acc`) read from `σ`. -/
def rankAccOf (cfg : RoutingConfig) (B : StreamBuffers) (rank : Rank) (σ : DistState) : Nat → Nat → Nat :=
  fun e r => if e < cfg.numExperts ∧ r < cfg.tpSize then
    readCellNat σ rank B.rankAcc (e * cfg.tpSize + r) else 0

/-- Bounded K2 `swizRankAcc` read from `σ`. -/
def swizRankAccOf (cfg : RoutingConfig) (B : StreamBuffers) (rank : Rank) (σ : DistState) : Nat → Nat → Nat :=
  fun e r => if e < cfg.numExperts ∧ r < cfg.tpSize then
    readCellNat σ rank B.swizRankAcc (e * cfg.tpSize + r) else 0

/-- Bounded K2 `ntilesAcc` read from `σ`. -/
def ntilesAccOf (cfg : RoutingConfig) (B : StreamBuffers) (rank : Rank) (σ : DistState) : Nat → Nat :=
  fun e => if e < cfg.numExperts then readCellNat σ rank B.ntilesAcc e else 0

/-- Bounded K2 `stageHist` read from `σ`. -/
def stageHistOf (cfg : RoutingConfig) (B : StreamBuffers) (rank : Rank) (σ : DistState) : StageHist :=
  fun e s => if e < cfg.numExperts ∧ s < cfg.tpSize then
    readCellNat σ rank B.stageHist (e * cfg.tpSize + s) else 0

/-- Bounded K2 `stageAcc` read from `σ`. -/
def stageAccOf (cfg : RoutingConfig) (B : StreamBuffers) (rank : Rank) (σ : DistState) : StageHist :=
  fun e s => if e < cfg.numExperts ∧ s < cfg.tpSize then
    readCellNat σ rank B.stageAcc (e * cfg.tpSize + s) else 0

/-- Extract initial stale `SwizzleStale` tables from `σ₀`. -/
def staleSwizOf (σ₀ : DistState) (rank : Rank) (B : StreamBuffers) : SwizzleStale where
  expertIds := readCellInt σ₀ rank B.experts
  tiledM := readCellInt σ₀ rank B.tiled
  segmentStart := readCellInt σ₀ rank B.segS
  segmentEnd := readCellInt σ₀ rank B.segE

/-- Scatter-only map for K1 Phase 5: records `(updatedHist, slot ↦ some tokenId)` without reading
the initial contents of `sorted`. -/
def k1ScatterMapStep (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (padByExpertAcc : Nat → Nat) (byExpertByRankAcc : Nat → Nat → Nat)
    (st : Hist × (Nat → Option Int)) (t : Fin cfg.M) :
    Hist × (Nat → Option Int) :=
  let e := topkIds t.val
  let r := cfg.rankOf t.val
  let offByExpertPad := if e = 0 then 0 else padByExpertAcc (e - 1)
  let offInExpertByRank := if r = 0 then 0 else byExpertByRankAcc e (r - 1)
  let old := st.1 r e
  let slot := offByExpertPad + offInExpertByRank + old
  (fun r' e' => if r' = r ∧ e' = e then st.1 r' e' + 1 else st.1 r' e',
   fun o => if o = slot then some (t.val : Int) else st.2 o)

def runK1ScatterMap (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (padByExpertAcc : Nat → Nat) (byExpertByRankAcc : Nat → Nat → Nat)
    (initHist : Hist) (schedScatter : List (Fin cfg.M)) :
    Hist × (Nat → Option Int) :=
  schedScatter.foldl (k1ScatterMapStep cfg topkIds padByExpertAcc byExpertByRankAcc)
    (initHist, fun _ => none)

theorem runK1ScatterMap_eq_foldl (cfg : RoutingConfig) (topkIds : Nat → Nat)
    (padByExpertAcc : Nat → Nat) (byExpertByRankAcc : Nat → Nat → Nat)
    (initHist : Hist) (initSorted : Nat → Int) (l : List (Fin cfg.M)) :
    let m := l.foldl (k1ScatterMapStep cfg topkIds padByExpertAcc byExpertByRankAcc) (initHist, fun _ => none)
    let f := l.foldl (scatterStep cfg topkIds padByExpertAcc byExpertByRankAcc) (initHist, initSorted)
    m.1 = f.1 ∧ ∀ o, (m.2 o).getD (initSorted o) = f.2 o := by
  suffices h : ∀ (h0 : Hist) (m0 : Nat → Option Int) (s0 : Nat → Int),
      (∀ o, (m0 o).getD (initSorted o) = s0 o) →
      let m := l.foldl (k1ScatterMapStep cfg topkIds padByExpertAcc byExpertByRankAcc) (h0, m0)
      let f := l.foldl (scatterStep cfg topkIds padByExpertAcc byExpertByRankAcc) (h0, s0)
      m.1 = f.1 ∧ ∀ o, (m.2 o).getD (initSorted o) = f.2 o by
    exact h initHist (fun _ => none) initSorted (fun _ => rfl)
  induction l with
  | nil =>
    intro h0 m0 s0 hs
    exact ⟨rfl, hs⟩
  | cons t rest ih =>
    intro h0 m0 s0 hs
    simp only [List.foldl_cons]
    apply ih
    intro o
    simp only [k1ScatterMapStep, scatterStep]
    split_ifs <;> simp [hs]

/-- Scatter-only map for K2 Phase 5: records `pm ↦ some (expertId, tileIdx, segS, segE)` without
reading the initial contents of the output buffers. -/
def runK2ScatterMap (expertOf segStartOf segEndOf dstOf : Nat → Nat)
    (activeLanes : List Nat) : Nat → Option (Int × Int × Int × Int) :=
  activeLanes.foldl
    (fun acc u =>
      let pm := dstOf u
      fun p => if p = pm then some ((expertOf u : Int), (u : Int), (segStartOf u : Int), (segEndOf u : Int))
               else acc p)
    (fun _ => none)

theorem runK2ScatterMap_eq_scatter (expertOf segStartOf segEndOf dstOf : Nat → Nat)
    (stale : SwizzleStale) (nt : Nat) (l : List Nat) :
    let m := runK2ScatterMap expertOf segStartOf segEndOf dstOf l
    let out := scatterSwizzleOutputs expertOf segStartOf segEndOf dstOf stale nt l
    out.ntiles = nt ∧
    (∀ p, (match m p with | some v => v.1 | none => stale.expertIds p) = out.expertIds p) ∧
    (∀ p, (match m p with | some v => v.2.1 | none => stale.tiledM p) = out.tiledM p) ∧
    (∀ p, (match m p with | some v => v.2.2.1 | none => stale.segmentStart p) = out.segmentStart p) ∧
    (∀ p, (match m p with | some v => v.2.2.2 | none => stale.segmentEnd p) = out.segmentEnd p) := by
  suffices h : ∀ (m0 : Nat → Option (Int × Int × Int × Int)) (out0 : SwizzleOutputs),
      out0.ntiles = nt →
      (∀ p, (match m0 p with | some v => v.1 | none => stale.expertIds p) = out0.expertIds p) →
      (∀ p, (match m0 p with | some v => v.2.1 | none => stale.tiledM p) = out0.tiledM p) →
      (∀ p, (match m0 p with | some v => v.2.2.1 | none => stale.segmentStart p) = out0.segmentStart p) →
      (∀ p, (match m0 p with | some v => v.2.2.2 | none => stale.segmentEnd p) = out0.segmentEnd p) →
      let m := l.foldl
        (fun acc u => let pm := dstOf u;
          fun p => if p = pm then some ((expertOf u : Int), (u : Int), (segStartOf u : Int), (segEndOf u : Int))
                   else acc p) m0
      let out := l.foldl
        (fun out u => let pm := dstOf u;
          { expertIds := fun p => if p = pm then (expertOf u : Int) else out.expertIds p
            tiledM := fun p => if p = pm then (u : Int) else out.tiledM p
            segmentStart := fun p => if p = pm then (segStartOf u : Int) else out.segmentStart p
            segmentEnd := fun p => if p = pm then (segEndOf u : Int) else out.segmentEnd p
            ntiles := out.ntiles }) out0
      out.ntiles = nt ∧
      (∀ p, (match m p with | some v => v.1 | none => stale.expertIds p) = out.expertIds p) ∧
      (∀ p, (match m p with | some v => v.2.1 | none => stale.tiledM p) = out.tiledM p) ∧
      (∀ p, (match m p with | some v => v.2.2.1 | none => stale.segmentStart p) = out.segmentStart p) ∧
      (∀ p, (match m p with | some v => v.2.2.2 | none => stale.segmentEnd p) = out.segmentEnd p) by
    exact h (fun _ => none)
      ⟨stale.expertIds, stale.tiledM, stale.segmentStart, stale.segmentEnd, nt⟩
      rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  induction l with
  | nil =>
    intro m0 out0 hnt h1 h2 h3 h4
    exact ⟨hnt, h1, h2, h3, h4⟩
  | cons u rest ih =>
    intro m0 out0 hnt h1 h2 h3 h4
    simp only [List.foldl_cons]
    refine ih _ _ hnt ?_ ?_ ?_ ?_
    · intro p; by_cases hp : p = dstOf u <;> simp [hp, h1]
    · intro p; by_cases hp : p = dstOf u <;> simp [hp, h2]
    · intro p; by_cases hp : p = dstOf u <;> simp [hp, h3]
    · intro p; by_cases hp : p = dstOf u <;> simp [hp, h4]

/-! ## Section 4: Phase segments of Kernel 1 and Kernel 2 -/

/-- Helper cell sets on rank `rank`. -/
def regionRange (rank : Rank) (r : RegionName) (bound : Nat) : Set Addr :=
  {p | p.space = .global rank ∧ p.region = r ∧ p.offset < bound}

theorem regionRange_visible {a : Agent} {rank : Rank} (r : RegionName) (bound : Nat)
    {p : Addr} (hp : p ∈ regionRange rank r bound) : ViewName.Visible a p := by
  rcases p with ⟨sp, rg, o⟩
  simp only [regionRange, Set.mem_setOf_eq] at hp
  rcases hp with ⟨hsp, _, _⟩
  subst hsp
  exact ViewName.visible_global a rank rg o

/-- Kernel 1 Phase 1 (`k1Thread 0`, L120): zero-initialize `hist[0 .. TP*E - 1]`. -/
noncomputable def k1Phase1Seg (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) : Segment :=
  cellSeg (k1Thread rank gridSize 0)
    (fun _ => ∅)
    (fun _ => regionRange rank B.hist (cfg.tpSize * cfg.numExperts))
    (fun σ p =>
      if p.space = .global rank ∧ p.region = B.hist ∧ p.offset < cfg.tpSize * cfg.numExperts
      then MemCell.of .int 0 else σ.cell p)

/-- Kernel 1 Phase 2 (`k1Thread 1`, L122–128): relaxed atomic histogram on `hist`. -/
noncomputable def k1Phase2Seg (cfg : RoutingConfig) (B : StreamBuffers)
    (schedHist : List (Fin cfg.M)) (rank gridSize : Nat) : Segment :=
  cellSeg (k1Thread rank gridSize 1)
    (fun _ => regionRange rank B.topk cfg.M ∪ regionRange rank B.hist (cfg.tpSize * cfg.numExperts))
    (fun _ => regionRange rank B.hist (cfg.tpSize * cfg.numExperts))
    (fun σ p =>
      if p.space = .global rank ∧ p.region = B.hist ∧ p.offset < cfg.tpSize * cfg.numExperts
      then
        let h2 := schedHist.foldl (histStep cfg (topkOf cfg B rank σ)) (histOf cfg B rank σ)
        MemCell.of .int (h2 (p.offset / cfg.numExperts) (p.offset % cfg.numExperts) : Int)
      else σ.cell p)

/-- Kernel 1 Phase 3 (`k1Thread 0`, L130–144): compute `padAcc`, `rankAcc`, `mpad[0]` from `hist`. -/
noncomputable def k1Phase3Seg (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) : Segment :=
  cellSeg (k1Thread rank gridSize 0)
    (fun _ => regionRange rank B.hist (cfg.tpSize * cfg.numExperts))
    (fun _ => regionRange rank B.padAcc cfg.numExperts ∪
              regionRange rank B.rankAcc (cfg.numExperts * cfg.tpSize) ∪
              regionRange rank B.mpad 1)
    (fun σ p =>
      let h := histOf cfg B rank σ
      if p.space = .global rank ∧ p.region = B.padAcc ∧ p.offset < cfg.numExperts then
        MemCell.of .int (ntokensPadByExpertAccFrom cfg h p.offset : Int)
      else if p.space = .global rank ∧ p.region = B.rankAcc ∧ p.offset < cfg.numExperts * cfg.tpSize then
        MemCell.of .int (ntokensByExpertByRankAccFrom h (p.offset / cfg.tpSize) (p.offset % cfg.tpSize) : Int)
      else if p.space = .global rank ∧ p.region = B.mpad ∧ p.offset < 1 then
        MemCell.of .int (mPadFrom cfg h : Int)
      else σ.cell p)

/-- Kernel 1 Phase 4 (`k1Thread 1`, L147–150): reset `hist` to 0 and pad `sorted[0..mpad-1]` with `-1`. -/
noncomputable def k1Phase4Seg (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) : Segment :=
  cellSeg (k1Thread rank gridSize 1)
    (fun _ => regionRange rank B.mpad 1)
    (fun σ => regionRange rank B.hist (cfg.tpSize * cfg.numExperts) ∪
              regionRange rank B.sorted (readCellNat σ rank B.mpad 0))
    (fun σ p =>
      if p.space = .global rank ∧ p.region = B.hist ∧ p.offset < cfg.tpSize * cfg.numExperts then
        MemCell.of .int 0
      else if p.space = .global rank ∧ p.region = B.sorted ∧ p.offset < readCellNat σ rank B.mpad 0 then
        MemCell.of .int padSentinel
      else σ.cell p)

/-- Kernel 1 Phase 5 (`k1Thread 0`, L153–169): atomic scatter into `sorted` and restore `hist`. -/
noncomputable def k1Phase5Seg (cfg : RoutingConfig) (B : StreamBuffers)
    (schedScatter : List (Fin cfg.M)) (rank gridSize : Nat) : Segment :=
  cellSeg (k1Thread rank gridSize 0)
    (fun _ => regionRange rank B.topk cfg.M ∪
              regionRange rank B.padAcc cfg.numExperts ∪
              regionRange rank B.rankAcc (cfg.numExperts * cfg.tpSize) ∪
              regionRange rank B.hist (cfg.tpSize * cfg.numExperts))
    (fun σ =>
      let res := runK1ScatterMap cfg (topkOf cfg B rank σ) (padAccOf cfg B rank σ)
        (rankAccOf cfg B rank σ) (histOf cfg B rank σ) schedScatter
      regionRange rank B.hist (cfg.tpSize * cfg.numExperts) ∪
        {p | p.space = .global rank ∧ p.region = B.sorted ∧ (res.2 p.offset).isSome})
    (fun σ p =>
      let res := runK1ScatterMap cfg (topkOf cfg B rank σ) (padAccOf cfg B rank σ)
        (rankAccOf cfg B rank σ) (histOf cfg B rank σ) schedScatter
      if p.space = .global rank ∧ p.region = B.hist ∧ p.offset < cfg.tpSize * cfg.numExperts then
        MemCell.of .int (res.1 (p.offset / cfg.numExperts) (p.offset % cfg.numExperts) : Int)
      else if p.space = .global rank ∧ p.region = B.sorted then
        match res.2 p.offset with
        | some v => MemCell.of .int v
        | none => σ.cell p
      else σ.cell p)

/-- Kernel 2 Phase 1 (`k2Thread 0`, L151–167): read `hist` written by Kernel 1, store
`swizRankAcc`, `ntilesAcc`, and `ntilesTmp[0]`. -/
noncomputable def k2Phase1Seg (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) : Segment :=
  cellSeg (k2Thread rank gridSize 0)
    (fun _ => regionRange rank B.hist (cfg.tpSize * cfg.numExperts))
    (fun _ => regionRange rank B.swizRankAcc (cfg.numExperts * cfg.tpSize) ∪
              regionRange rank B.ntilesAcc cfg.numExperts ∪
              regionRange rank B.ntilesTmp 1)
    (fun σ p =>
      let h := histOf cfg B rank σ
      if p.space = .global rank ∧ p.region = B.swizRankAcc ∧ p.offset < cfg.numExperts * cfg.tpSize then
        MemCell.of .int (ntokensByExpertByRankAccFrom h (p.offset / cfg.tpSize) (p.offset % cfg.tpSize) : Int)
      else if p.space = .global rank ∧ p.region = B.ntilesAcc ∧ p.offset < cfg.numExperts then
        MemCell.of .int (ntilesByExpertAccFrom cfg h p.offset : Int)
      else if p.space = .global rank ∧ p.region = B.ntilesTmp ∧ p.offset < 1 then
        MemCell.of .int (ntilesFrom cfg h : Int)
      else σ.cell p)

/-- Kernel 2 Phase 2 (`k2Thread 1`, L184): zero-initialize `stageHist`. -/
noncomputable def k2Phase2Seg (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) : Segment :=
  cellSeg (k2Thread rank gridSize 1)
    (fun _ => ∅)
    (fun _ => regionRange rank B.stageHist (cfg.numExperts * cfg.tpSize))
    (fun σ p =>
      if p.space = .global rank ∧ p.region = B.stageHist ∧ p.offset < cfg.numExperts * cfg.tpSize then
        MemCell.of .int 0
      else σ.cell p)

/-- Pure helper computing per-tile `(expertOf, offByExpertOf, stageOf, segStartOf, segEndOf)`
from the K2 Phase 1 tables in `σ`. -/
def k2TileFuncs (cfg : RoutingConfig) (B : StreamBuffers) (swizRank localTpSize : Nat)
    (rank : Rank) (σ : DistState) :
    (Nat → Nat) × (Nat → Nat) × (Nat → Nat) × (Nat → Nat) × (Nat → Nat) :=
  let accTiles := ntilesAccOf cfg B rank σ
  let accRank := swizRankAccOf cfg B rank σ
  let bisectOf := fun u => bisectRightWithOffset accTiles u cfg.numExperts
  let expertOf := fun u => (bisectOf u).1
  let offByExpertOf := fun u => (bisectOf u).2.1
  let offInExpertOf := fun u => (bisectOf u).2.2
  let stageTri := fun u =>
    getTileStage (offInExpertOf u) swizRank cfg.tpSize localTpSize cfg.tileSizeM (accRank (expertOf u))
  (expertOf, offByExpertOf, fun u => (stageTri u).1, fun u => (stageTri u).2.1, fun u => (stageTri u).2.2)

/-- Kernel 2 Phase 3 (`k2Thread 0`, L186–187): relaxed atomic stage histogram on `stageHist`,
recording per-tile `offInStage[u]`. -/
noncomputable def k2Phase3Seg (cfg : RoutingConfig) (B : StreamBuffers)
    (swizRank localTpSize ntilesNextPow2 : Nat) (schedSwizNat : List Nat)
    (rank gridSize : Nat) : Segment :=
  cellSeg (k2Thread rank gridSize 0)
    (fun _ => regionRange rank B.swizRankAcc (cfg.numExperts * cfg.tpSize) ∪
              regionRange rank B.ntilesAcc cfg.numExperts ∪
              regionRange rank B.ntilesTmp 1 ∪
              regionRange rank B.stageHist (cfg.numExperts * cfg.tpSize))
    (fun σ => regionRange rank B.stageHist (cfg.numExperts * cfg.tpSize) ∪
              regionRange rank B.offInStage (readCellNat σ rank B.ntilesTmp 0))
    (fun σ p =>
      let tf := k2TileFuncs cfg B swizRank localTpSize rank σ
      let activeLanes := schedSwizNat.filter (fun u => decide (u < ntilesNextPow2))
      let res := runStageHistPhase tf.1 tf.2.2.1 (stageHistOf cfg B rank σ) activeLanes
      if p.space = .global rank ∧ p.region = B.stageHist ∧ p.offset < cfg.numExperts * cfg.tpSize then
        MemCell.of .int (res.1 (p.offset / cfg.tpSize) (p.offset % cfg.tpSize) : Int)
      else if p.space = .global rank ∧ p.region = B.offInStage ∧ p.offset < readCellNat σ rank B.ntilesTmp 0 then
        MemCell.of .int (res.2 p.offset : Int)
      else σ.cell p)

/-- Kernel 2 Phase 4 (`k2Thread 1`, L191–199): inclusive stage prefix sum `stageAcc`. -/
noncomputable def k2Phase4Seg (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) : Segment :=
  cellSeg (k2Thread rank gridSize 1)
    (fun _ => regionRange rank B.stageHist (cfg.numExperts * cfg.tpSize))
    (fun _ => regionRange rank B.stageAcc (cfg.numExperts * cfg.tpSize))
    (fun σ p =>
      if p.space = .global rank ∧ p.region = B.stageAcc ∧ p.offset < cfg.numExperts * cfg.tpSize then
        let cnt := stageHistOf cfg B rank σ
        MemCell.of .int (ntilesByExpertByStageAccFrom cnt (p.offset / cfg.tpSize) (p.offset % cfg.tpSize) : Int)
      else σ.cell p)

/-- Helper computing the K2 Phase 5 scatter map from `σ`. -/
def k2Phase5Map (cfg : RoutingConfig) (B : StreamBuffers)
    (swizRank localTpSize ntilesNextPow2 : Nat) (schedSwizNat : List Nat)
    (rank : Rank) (σ : DistState) : Nat → Option (Int × Int × Int × Int) :=
  let tf := k2TileFuncs cfg B swizRank localTpSize rank σ
  let expertOf := tf.1
  let offByExpertOf := tf.2.1
  let stageOf := tf.2.2.1
  let segStartOf := tf.2.2.2.1
  let segEndOf := tf.2.2.2.2
  let nt := readCellNat σ rank B.ntilesTmp 0
  let sAcc := stageAccOf cfg B rank σ
  let offInStageOf := fun u => if u < nt then readCellNat σ rank B.offInStage u else 0
  let offByStage := fun e s => if s = 0 then 0 else sAcc e (s - 1)
  let dstOf := fun u => offByExpertOf u + offByStage (expertOf u) (stageOf u) + offInStageOf u
  let activeLanes := schedSwizNat.filter (fun u => decide (u < ntilesNextPow2))
  runK2ScatterMap expertOf segStartOf segEndOf dstOf activeLanes

/-- Kernel 2 Phase 5 (`k2Thread 0`, L202–217): scatter `experts`, `tiled`, `segS`, `segE` and
store `ntiles[0]`. -/
noncomputable def k2Phase5Seg (cfg : RoutingConfig) (B : StreamBuffers)
    (swizRank localTpSize ntilesNextPow2 : Nat) (schedSwizNat : List Nat)
    (rank gridSize : Nat) : Segment :=
  cellSeg (k2Thread rank gridSize 0)
    (fun σ => regionRange rank B.swizRankAcc (cfg.numExperts * cfg.tpSize) ∪
              regionRange rank B.ntilesAcc cfg.numExperts ∪
              regionRange rank B.ntilesTmp 1 ∪
              regionRange rank B.stageAcc (cfg.numExperts * cfg.tpSize) ∪
              regionRange rank B.offInStage (readCellNat σ rank B.ntilesTmp 0))
    (fun σ =>
      let m := k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ
      regionRange rank B.ntiles 1 ∪
        {p | p.space = .global rank ∧
          (p.region = B.experts ∨ p.region = B.tiled ∨ p.region = B.segS ∨ p.region = B.segE) ∧
          (m p.offset).isSome})
    (fun σ p =>
      let m := k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ
      if p.space = .global rank ∧ p.region = B.ntiles ∧ p.offset < 1 then
        MemCell.of .int (readCellNat σ rank B.ntilesTmp 0 : Int)
      else if p.space = .global rank ∧ p.region = B.experts then
        match m p.offset with | some v => MemCell.of .int v.1 | none => σ.cell p
      else if p.space = .global rank ∧ p.region = B.tiled then
        match m p.offset with | some v => MemCell.of .int v.2.1 | none => σ.cell p
      else if p.space = .global rank ∧ p.region = B.segS then
        match m p.offset with | some v => MemCell.of .int v.2.2.1 | none => σ.cell p
      else if p.space = .global rank ∧ p.region = B.segE then
        match m p.offset with | some v => MemCell.of .int v.2.2.2 | none => σ.cell p
      else σ.cell p)

/-! ## Section 5: Unified stream-ordered launch (`routingConsumerLaunch`) -/

/-- Program counter stages for all three kernels in the unified stream-ordered launch. -/
inductive StreamPC where
  | k1Phase1
  | k1Bar1Wait
  | k1Phase2
  | k1Bar2Wait
  | k1Phase3
  | k1Bar3Wait
  | k1Phase4
  | k1Bar4Wait
  | k1Phase5
  | k1Done
  | k2StreamWait
  | k2Phase1
  | k2Bar1Wait
  | k2Phase2
  | k2Bar2Wait
  | k2Phase3
  | k2Bar3Wait
  | k2Phase4
  | k2Bar4Wait
  | k2Phase5
  | k2Done
  | consStreamWait
  | consBody
  deriving DecidableEq

/-- CTA barrier arrival emission on `.phase c idx` (`.atomic .cta .release`). -/
def barArrive (a : Agent) (c : Cta) (idx : Nat) : Emission :=
  ⟨a, .bump ⟨.phase c idx, .add, 1, .atomic .cta .release⟩, .noValue⟩

/-- CTA barrier wait emission on `.phase c idx` waiting for 2 threads (`.atomic .cta .acquire`). -/
def barWait (a : Agent) (c : Cta) (idx : Nat) : Emission :=
  ⟨a, .wait (.phase c idx) .ge 2 (.atomic .cta .acquire), .noValue⟩

/-- B3(b) stream release emission for agent `a`. -/
def streamRel (b : Bookkeeping) (a : Agent) : Emission :=
  ⟨a, b.release, .noValue⟩

/-- B3(b) stream acquire emission for agent `a`. -/
def streamAcq (b : Bookkeeping) (a : Agent) : Emission :=
  ⟨a, b.acquire, .noValue⟩

/-- Next transition of a Kernel 1 thread agent (independent of `σ`). -/
def k1Next (B : StreamBuffers) (rank gridSize : Nat) (a : Agent) : StreamPC → Next StreamPC
  | .k1Phase1 => .emitGroup (barArrive a (k1Cta rank gridSize) 0) [] (fun _ => .k1Bar1Wait)
  | .k1Bar1Wait => .emitGroup (barWait a (k1Cta rank gridSize) 0) [] (fun _ => .k1Phase2)
  | .k1Phase2 => .emitGroup (barArrive a (k1Cta rank gridSize) 1) [] (fun _ => .k1Bar2Wait)
  | .k1Bar2Wait => .emitGroup (barWait a (k1Cta rank gridSize) 1) [] (fun _ => .k1Phase3)
  | .k1Phase3 => .emitGroup (barArrive a (k1Cta rank gridSize) 2) [] (fun _ => .k1Bar3Wait)
  | .k1Bar3Wait => .emitGroup (barWait a (k1Cta rank gridSize) 2) [] (fun _ => .k1Phase4)
  | .k1Phase4 => .emitGroup (barArrive a (k1Cta rank gridSize) 3) [] (fun _ => .k1Bar4Wait)
  | .k1Bar4Wait => .emitGroup (barWait a (k1Cta rank gridSize) 3) [] (fun _ => .k1Phase5)
  | .k1Phase5 => .emitGroup (streamRel (book1 B rank gridSize) a) [] (fun _ => .k1Done)
  | _ => .finish

/-- Next transition of a Kernel 2 thread agent (independent of `σ`). -/
def k2Next (B : StreamBuffers) (rank gridSize : Nat) (a : Agent) : StreamPC → Next StreamPC
  | .k2StreamWait => .emitGroup (streamAcq (book1 B rank gridSize) a) [] (fun _ => .k2Phase1)
  | .k2Phase1 => .emitGroup (barArrive a (k2Cta rank gridSize) 0) [] (fun _ => .k2Bar1Wait)
  | .k2Bar1Wait => .emitGroup (barWait a (k2Cta rank gridSize) 0) [] (fun _ => .k2Phase2)
  | .k2Phase2 => .emitGroup (barArrive a (k2Cta rank gridSize) 1) [] (fun _ => .k2Bar2Wait)
  | .k2Bar2Wait => .emitGroup (barWait a (k2Cta rank gridSize) 1) [] (fun _ => .k2Phase3)
  | .k2Phase3 => .emitGroup (barArrive a (k2Cta rank gridSize) 2) [] (fun _ => .k2Bar3Wait)
  | .k2Bar3Wait => .emitGroup (barWait a (k2Cta rank gridSize) 2) [] (fun _ => .k2Phase4)
  | .k2Phase4 => .emitGroup (barArrive a (k2Cta rank gridSize) 3) [] (fun _ => .k2Bar4Wait)
  | .k2Bar4Wait => .emitGroup (barWait a (k2Cta rank gridSize) 3) [] (fun _ => .k2Phase5)
  | .k2Phase5 => .emitGroup (streamRel (book2 B rank gridSize) a) [] (fun _ => .k2Done)
  | _ => .finish

/-- Next transition of a Consumer CTA (independent of `σ`). -/
def consNext (B : StreamBuffers) (rank gridSize : Nat) (a : Agent) : StreamPC → Next StreamPC
  | .consStreamWait => .emitGroup (streamAcq (book2 B rank gridSize) a) [] (fun _ => .consBody)
  | _ => .finish

/-- Barrier roster table for all 8 CTA `__syncthreads()` phase barriers (4 in K1, 4 in K2). -/
def streamRoster (rank gridSize : Nat) : Counter → Option (List Agent)
  | .phase c idx =>
    if c = k1Cta rank gridSize ∧ idx < 4 then some (k1Roster rank gridSize)
    else if c = k2Cta rank gridSize ∧ idx < 4 then some (k2Roster rank gridSize)
    else none
  | _ => none

/-- Unified stream-ordered `Launch` composing:
- Kernel 1 (`calc_sorted_gather_index_kernel`, CTA `k1Cta`, 2 threads, 4 CTA `__syncthreads()` barriers),
- B3(b) stream handoff 1 (`book1`, `streamWord1`),
- Kernel 2 (`threadblock_swizzle_ag_moe_kernel`, CTA `k2Cta`, 2 threads, 4 CTA `__syncthreads()` barriers),
- B3(b) stream handoff 2 (`book2`, `streamWord2`),
- Kernel 3 (`consumerStmts`, `gridSize = cfg.numBlockM * ((N + BN - 1) / BN)` CTAs `gridAgent rank p`). -/
noncomputable def routingConsumerLaunch
    (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn : Nat)
    (swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    Launch StreamPC :=
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let body := consumerStmts B.a B.b B.c B.sorted B.experts B.tiled B.ntiles
    cfg.tileSizeM BN bk G cfg.topk cfg.M N K sam sak sbe sbk sbn scm scn
  { program := fun a =>
      if a = k1Thread rank gridSize 0 then
        { segment := fun
            | .k1Phase1 => k1Phase1Seg cfg B rank gridSize
            | .k1Phase3 => k1Phase3Seg cfg B rank gridSize
            | .k1Phase5 => k1Phase5Seg cfg B schedScatter rank gridSize
            | _ => noopSeg (k1Thread rank gridSize 0)
          next := fun pc _ => k1Next B rank gridSize (k1Thread rank gridSize 0) pc }
      else if a = k1Thread rank gridSize 1 then
        { segment := fun
            | .k1Phase2 => k1Phase2Seg cfg B schedHist rank gridSize
            | .k1Phase4 => k1Phase4Seg cfg B rank gridSize
            | _ => noopSeg (k1Thread rank gridSize 1)
          next := fun pc _ => k1Next B rank gridSize (k1Thread rank gridSize 1) pc }
      else if a = k2Thread rank gridSize 0 then
        { segment := fun
            | .k2Phase1 => k2Phase1Seg cfg B rank gridSize
            | .k2Phase3 => k2Phase3Seg cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank gridSize
            | .k2Phase5 => k2Phase5Seg cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank gridSize
            | _ => noopSeg (k2Thread rank gridSize 0)
          next := fun pc _ => k2Next B rank gridSize (k2Thread rank gridSize 0) pc }
      else if a = k2Thread rank gridSize 1 then
        { segment := fun
            | .k2Phase2 => k2Phase2Seg cfg B rank gridSize
            | .k2Phase4 => k2Phase4Seg cfg B rank gridSize
            | _ => noopSeg (k2Thread rank gridSize 1)
          next := fun pc _ => k2Next B rank gridSize (k2Thread rank gridSize 1) pc }
      else
        match a with
        | .cta c =>
          if c.rank = rank ∧ ∃ p < gridSize, c.pid = [p] then
            { segment := fun
                | .consBody => Segment.ofStmts (.cta c) body
                | _ => noopSeg (.cta c)
              next := fun pc _ => consNext B rank gridSize (.cta c) pc }
          else
            { segment := fun _ => noopSeg (.cta c), next := fun _ _ => .finish }
        | _ =>
          { segment := fun _ => noopSeg a, next := fun _ _ => .finish }
    start := fun a =>
      if a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1 then some .k1Phase1
      else if a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1 then some .k2StreamWait
      else
        match a with
        | .cta c => if c.rank = rank ∧ ∃ p < gridSize, c.pid = [p] then some .consStreamWait else none
        | _ => none
    symm := symm
    reach := reach
    gridRank := fun _ => 1
    abstractInitial := fun _ => 0
    roster := streamRoster rank gridSize
    cells := w }

/-! ## Section 6: Footprint soundness and `SoundLaunch` -/

private theorem topkOf_congr {cfg B rank σ₁ σ₂}
    (h : DistState.AgreesOn (regionRange rank B.topk cfg.M) σ₁ σ₂) :
    topkOf cfg B rank σ₁ = topkOf cfg B rank σ₂ := by
  funext t
  unfold topkOf
  split_ifs with ht
  · exact readCellNat_congr (h _ ⟨rfl, rfl, ht⟩)
  · rfl

private theorem histOf_congr {cfg B rank σ₁ σ₂}
    (h : DistState.AgreesOn (regionRange rank B.hist (cfg.tpSize * cfg.numExperts)) σ₁ σ₂) :
    histOf cfg B rank σ₁ = histOf cfg B rank σ₂ := by
  funext r e
  unfold histOf
  split_ifs with hre
  · have ho : r * cfg.numExperts + e < cfg.tpSize * cfg.numExperts := by
      have h1 : (r + 1) * cfg.numExperts ≤ cfg.tpSize * cfg.numExperts :=
        Nat.mul_le_mul_right cfg.numExperts hre.1
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    exact readCellNat_congr (h _ ⟨rfl, rfl, ho⟩)
  · rfl

private theorem padAccOf_congr {cfg B rank σ₁ σ₂}
    (h : DistState.AgreesOn (regionRange rank B.padAcc cfg.numExperts) σ₁ σ₂) :
    padAccOf cfg B rank σ₁ = padAccOf cfg B rank σ₂ := by
  funext e
  unfold padAccOf
  split_ifs with he
  · exact readCellNat_congr (h _ ⟨rfl, rfl, he⟩)
  · rfl

private theorem rankAccOf_congr {cfg B rank σ₁ σ₂}
    (h : DistState.AgreesOn (regionRange rank B.rankAcc (cfg.numExperts * cfg.tpSize)) σ₁ σ₂) :
    rankAccOf cfg B rank σ₁ = rankAccOf cfg B rank σ₂ := by
  funext e r
  unfold rankAccOf
  split_ifs with her
  · have ho : e * cfg.tpSize + r < cfg.numExperts * cfg.tpSize := by
      have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize her.1
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    exact readCellNat_congr (h _ ⟨rfl, rfl, ho⟩)
  · rfl

private theorem swizRankAccOf_congr {cfg B rank σ₁ σ₂}
    (h : DistState.AgreesOn (regionRange rank B.swizRankAcc (cfg.numExperts * cfg.tpSize)) σ₁ σ₂) :
    swizRankAccOf cfg B rank σ₁ = swizRankAccOf cfg B rank σ₂ := by
  funext e r
  unfold swizRankAccOf
  split_ifs with her
  · have ho : e * cfg.tpSize + r < cfg.numExperts * cfg.tpSize := by
      have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize her.1
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    exact readCellNat_congr (h _ ⟨rfl, rfl, ho⟩)
  · rfl

private theorem ntilesAccOf_congr {cfg B rank σ₁ σ₂}
    (h : DistState.AgreesOn (regionRange rank B.ntilesAcc cfg.numExperts) σ₁ σ₂) :
    ntilesAccOf cfg B rank σ₁ = ntilesAccOf cfg B rank σ₂ := by
  funext e
  unfold ntilesAccOf
  split_ifs with he
  · exact readCellNat_congr (h _ ⟨rfl, rfl, he⟩)
  · rfl

private theorem stageHistOf_congr {cfg B rank σ₁ σ₂}
    (h : DistState.AgreesOn (regionRange rank B.stageHist (cfg.numExperts * cfg.tpSize)) σ₁ σ₂) :
    stageHistOf cfg B rank σ₁ = stageHistOf cfg B rank σ₂ := by
  funext e s
  unfold stageHistOf
  split_ifs with hes
  · have ho : e * cfg.tpSize + s < cfg.numExperts * cfg.tpSize := by
      have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize hes.1
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    exact readCellNat_congr (h _ ⟨rfl, rfl, ho⟩)
  · rfl

private theorem stageAccOf_congr {cfg B rank σ₁ σ₂}
    (h : DistState.AgreesOn (regionRange rank B.stageAcc (cfg.numExperts * cfg.tpSize)) σ₁ σ₂) :
    stageAccOf cfg B rank σ₁ = stageAccOf cfg B rank σ₂ := by
  funext e s
  unfold stageAccOf
  split_ifs with hes
  · have ho : e * cfg.tpSize + s < cfg.numExperts * cfg.tpSize := by
      have h1 : (e + 1) * cfg.tpSize ≤ cfg.numExperts * cfg.tpSize :=
        Nat.mul_le_mul_right cfg.tpSize hes.1
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    exact readCellNat_congr (h _ ⟨rfl, rfl, ho⟩)
  · rfl

private theorem k1Phase1Seg_sound (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) :
    (k1Phase1Seg cfg B rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k1Cta rank gridSize) rfl
  · intro σ p hp; exact regionRange_visible _ _ hp
  · intro σ p hp; simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]
  · intro σ₁ σ₂ _; exact ⟨rfl, rfl, fun p hp => by simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]⟩

private theorem k1Phase2Seg_sound (cfg : RoutingConfig) (B : StreamBuffers)
    (schedHist : List (Fin cfg.M)) (rank gridSize : Nat) :
    (k1Phase2Seg cfg B schedHist rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k1Cta rank gridSize) rfl
  · intro σ p hp; exact regionRange_visible _ _ hp
  · intro σ p hp; simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]
  · intro σ₁ σ₂ hag
    have ht : topkOf cfg B rank σ₁ = topkOf cfg B rank σ₂ :=
      topkOf_congr (fun p hp => hag p (Or.inl hp))
    have hh : histOf cfg B rank σ₁ = histOf cfg B rank σ₂ :=
      histOf_congr (fun p hp => hag p (Or.inr hp))
    refine ⟨rfl, rfl, fun p hp => ?_⟩
    simp only [regionRange, Set.mem_setOf_eq] at hp
    simp [hp, ht, hh]

private theorem k1Phase3Seg_sound (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) :
    (k1Phase3Seg cfg B rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k1Cta rank gridSize) rfl
  · intro σ p hp
    rcases hp with (hp | hp) | hp <;> exact regionRange_visible _ _ hp
  · intro σ p hp
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
    obtain ⟨⟨h1, h2⟩, h3⟩ := hp
    rw [if_neg h1, if_neg h2, if_neg h3]
  · intro σ₁ σ₂ hag
    have hh : histOf cfg B rank σ₁ = histOf cfg B rank σ₂ := histOf_congr hag
    refine ⟨rfl, rfl, fun p hp => ?_⟩
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
    rcases hp with (hp | hp) | hp
    · simp [hp, hh]
    · by_cases h1 : p.space = .global rank ∧ p.region = B.padAcc ∧ p.offset < cfg.numExperts <;> simp [h1, hp, hh]
    · by_cases h1 : p.space = .global rank ∧ p.region = B.padAcc ∧ p.offset < cfg.numExperts
      · simp [h1, hh]
      · by_cases h2 : p.space = .global rank ∧ p.region = B.rankAcc ∧ p.offset < cfg.numExperts * cfg.tpSize <;>
          simp [h1, h2, hp, hh]

private theorem k1Phase4Seg_sound (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) :
    (k1Phase4Seg cfg B rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k1Cta rank gridSize) rfl
  · intro σ p hp
    rcases hp with hp | hp <;> exact regionRange_visible _ _ hp
  · intro σ p hp
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
    simp [hp.1, hp.2]
  · intro σ₁ σ₂ hag
    have hm : readCellNat σ₁ rank B.mpad 0 = readCellNat σ₂ rank B.mpad 0 :=
      readCellNat_congr (hag _ ⟨rfl, rfl, Nat.zero_lt_one⟩)
    refine ⟨rfl, by simp [hm], fun p hp => ?_⟩
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
    rcases hp with hp | hp
    · simp [hp]
    · rw [hm] at hp
      by_cases h1 : p.space = .global rank ∧ p.region = B.hist ∧ p.offset < cfg.tpSize * cfg.numExperts <;>
        simp [h1, hp, hm]

private theorem k1Phase5Seg_sound (cfg : RoutingConfig) (B : StreamBuffers)
    (schedScatter : List (Fin cfg.M)) (rank gridSize : Nat) :
    (k1Phase5Seg cfg B schedScatter rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k1Cta rank gridSize) rfl
  · intro σ p hp
    rcases hp with hp | hp
    · exact regionRange_visible _ _ hp
    · rcases p with ⟨sp, rg, o⟩; simp only [Set.mem_setOf_eq] at hp
      rcases hp with ⟨hsp, _, _⟩; subst hsp; exact ViewName.visible_global _ _ _ _
  · intro σ p hp
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
    obtain ⟨h1, h2⟩ := hp
    rw [if_neg h1]
    split_ifs with hs
    · cases hm : (runK1ScatterMap cfg (topkOf cfg B rank σ) (padAccOf cfg B rank σ)
          (rankAccOf cfg B rank σ) (histOf cfg B rank σ) schedScatter).2 p.offset with
      | none => rfl
      | some v => exact absurd ⟨hs.1, hs.2, by simp [hm]⟩ h2
    · rfl
  · intro σ₁ σ₂ hag
    have ht : topkOf cfg B rank σ₁ = topkOf cfg B rank σ₂ :=
      topkOf_congr (fun p hp => hag p (Or.inl (Or.inl (Or.inl hp))))
    have hpA : padAccOf cfg B rank σ₁ = padAccOf cfg B rank σ₂ :=
      padAccOf_congr (fun p hp => hag p (Or.inl (Or.inl (Or.inr hp))))
    have hrA : rankAccOf cfg B rank σ₁ = rankAccOf cfg B rank σ₂ :=
      rankAccOf_congr (fun p hp => hag p (Or.inl (Or.inr hp)))
    have hh : histOf cfg B rank σ₁ = histOf cfg B rank σ₂ :=
      histOf_congr (fun p hp => hag p (Or.inr hp))
    refine ⟨rfl, by simp [ht, hpA, hrA, hh], fun p hp => ?_⟩
    rcases hp with hp | hp
    · simp only [regionRange, Set.mem_setOf_eq] at hp
      simp [hp, ht, hpA, hrA, hh]
    · simp only [Set.mem_setOf_eq] at hp
      obtain ⟨hsp, hrg, hsome⟩ := hp
      by_cases h1 : p.space = .global rank ∧ p.region = B.hist ∧ p.offset < cfg.tpSize * cfg.numExperts
      · simp [h1, ht, hpA, hrA, hh]
      · simp only [h1, ↓reduceIte, hsp, hrg, and_self]
        rw [ht, hpA, hrA, hh] at hsome ⊢
        cases hm : (runK1ScatterMap cfg (topkOf cfg B rank σ₂) (padAccOf cfg B rank σ₂)
          (rankAccOf cfg B rank σ₂) (histOf cfg B rank σ₂) schedScatter).2 p.offset with
        | none => simp [hm] at hsome
        | some v => rfl

private theorem k2Phase1Seg_sound (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) :
    (k2Phase1Seg cfg B rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k2Cta rank gridSize) rfl
  · intro σ p hp
    rcases hp with (hp | hp) | hp <;> exact regionRange_visible _ _ hp
  · intro σ p hp
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
    obtain ⟨⟨h1, h2⟩, h3⟩ := hp
    rw [if_neg h1, if_neg h2, if_neg h3]
  · intro σ₁ σ₂ hag
    have hh : histOf cfg B rank σ₁ = histOf cfg B rank σ₂ := histOf_congr hag
    refine ⟨rfl, rfl, fun p hp => ?_⟩
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
    rcases hp with (hp | hp) | hp
    · simp [hp, hh]
    · by_cases h1 : p.space = .global rank ∧ p.region = B.swizRankAcc ∧ p.offset < cfg.numExperts * cfg.tpSize <;>
        simp [h1, hp, hh]
    · by_cases h1 : p.space = .global rank ∧ p.region = B.swizRankAcc ∧ p.offset < cfg.numExperts * cfg.tpSize
      · simp [h1, hh]
      · by_cases h2 : p.space = .global rank ∧ p.region = B.ntilesAcc ∧ p.offset < cfg.numExperts <;>
          simp [h1, h2, hp, hh]

private theorem k2Phase2Seg_sound (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) :
    (k2Phase2Seg cfg B rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k2Cta rank gridSize) rfl
  · intro σ p hp; exact regionRange_visible _ _ hp
  · intro σ p hp; simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]
  · intro σ₁ σ₂ _; exact ⟨rfl, rfl, fun p hp => by simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]⟩

private theorem k2Phase3Seg_sound (cfg : RoutingConfig) (B : StreamBuffers)
    (swizRank localTpSize ntilesNextPow2 : Nat) (schedSwizNat : List Nat) (rank gridSize : Nat) :
    (k2Phase3Seg cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k2Cta rank gridSize) rfl
  · intro σ p hp
    rcases hp with hp | hp <;> exact regionRange_visible _ _ hp
  · intro σ p hp
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
    simp [hp.1, hp.2]
  · intro σ₁ σ₂ hag
    have hsR : swizRankAccOf cfg B rank σ₁ = swizRankAccOf cfg B rank σ₂ :=
      swizRankAccOf_congr (fun p hp => hag p (Or.inl (Or.inl (Or.inl hp))))
    have hnA : ntilesAccOf cfg B rank σ₁ = ntilesAccOf cfg B rank σ₂ :=
      ntilesAccOf_congr (fun p hp => hag p (Or.inl (Or.inl (Or.inr hp))))
    have hnT : readCellNat σ₁ rank B.ntilesTmp 0 = readCellNat σ₂ rank B.ntilesTmp 0 :=
      readCellNat_congr (hag _ (Or.inl (Or.inr ⟨rfl, rfl, Nat.zero_lt_one⟩)))
    have hsH : stageHistOf cfg B rank σ₁ = stageHistOf cfg B rank σ₂ :=
      stageHistOf_congr (fun p hp => hag p (Or.inr hp))
    have htf : k2TileFuncs cfg B swizRank localTpSize rank σ₁ =
        k2TileFuncs cfg B swizRank localTpSize rank σ₂ := by
      simp [k2TileFuncs, hsR, hnA]
    refine ⟨rfl, by simp [hnT], fun p hp => ?_⟩
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq] at hp
    rcases hp with hp | hp
    · simp [hp, htf, hsH]
    · rw [hnT] at hp
      by_cases h1 : p.space = .global rank ∧ p.region = B.stageHist ∧ p.offset < cfg.numExperts * cfg.tpSize <;>
        simp [h1, hp, htf, hsH, hnT]

private theorem k2Phase4Seg_sound (cfg : RoutingConfig) (B : StreamBuffers) (rank gridSize : Nat) :
    (k2Phase4Seg cfg B rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k2Cta rank gridSize) rfl
  · intro σ p hp; exact regionRange_visible _ _ hp
  · intro σ p hp; simp only [regionRange, Set.mem_setOf_eq] at hp; simp [hp]
  · intro σ₁ σ₂ hag
    have hsH : stageHistOf cfg B rank σ₁ = stageHistOf cfg B rank σ₂ := stageHistOf_congr hag
    refine ⟨rfl, rfl, fun p hp => ?_⟩
    simp only [regionRange, Set.mem_setOf_eq] at hp
    simp [hp, hsH]

private theorem k2Phase5Seg_sound (cfg : RoutingConfig) (B : StreamBuffers)
    (swizRank localTpSize ntilesNextPow2 : Nat) (schedSwizNat : List Nat) (rank gridSize : Nat) :
    (k2Phase5Seg cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank gridSize).FootprintSound := by
  apply cellSeg_footprintSound (c := k2Cta rank gridSize) rfl
  · intro σ p hp
    rcases hp with hp | hp
    · exact regionRange_visible _ _ hp
    · rcases p with ⟨sp, rg, o⟩; simp only [Set.mem_setOf_eq] at hp
      rcases hp with ⟨hsp, _, _⟩; subst hsp; exact ViewName.visible_global _ _ _ _
  · intro σ p hp
    simp only [Set.mem_union, regionRange, Set.mem_setOf_eq, not_or] at hp
    obtain ⟨h1, h2⟩ := hp
    rw [if_neg h1]
    split_ifs with he ht hs hse
    · cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ p.offset with
      | none => rfl
      | some v => exact absurd ⟨he.1, Or.inl he.2, by simp [hm]⟩ h2
    · cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ p.offset with
      | none => rfl
      | some v => exact absurd ⟨ht.1, Or.inr (Or.inl ht.2), by simp [hm]⟩ h2
    · cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ p.offset with
      | none => rfl
      | some v => exact absurd ⟨hs.1, Or.inr (Or.inr (Or.inl hs.2)), by simp [hm]⟩ h2
    · cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ p.offset with
      | none => rfl
      | some v => exact absurd ⟨hse.1, Or.inr (Or.inr (Or.inr hse.2)), by simp [hm]⟩ h2
    · rfl
  · intro σ₁ σ₂ hag
    have hsR : swizRankAccOf cfg B rank σ₁ = swizRankAccOf cfg B rank σ₂ :=
      swizRankAccOf_congr (fun p hp => hag p (Or.inl (Or.inl (Or.inl (Or.inl hp)))))
    have hnA : ntilesAccOf cfg B rank σ₁ = ntilesAccOf cfg B rank σ₂ :=
      ntilesAccOf_congr (fun p hp => hag p (Or.inl (Or.inl (Or.inl (Or.inr hp)))))
    have hnT : readCellNat σ₁ rank B.ntilesTmp 0 = readCellNat σ₂ rank B.ntilesTmp 0 :=
      readCellNat_congr (hag _ (Or.inl (Or.inl (Or.inr ⟨rfl, rfl, Nat.zero_lt_one⟩))))
    have hsA : stageAccOf cfg B rank σ₁ = stageAccOf cfg B rank σ₂ :=
      stageAccOf_congr (fun p hp => hag p (Or.inl (Or.inr hp)))
    have hoff : ∀ u, (if u < readCellNat σ₁ rank B.ntilesTmp 0 then readCellNat σ₁ rank B.offInStage u else 0) =
        (if u < readCellNat σ₂ rank B.ntilesTmp 0 then readCellNat σ₂ rank B.offInStage u else 0) := by
      intro u
      rw [← hnT]
      split_ifs with hu
      · exact readCellNat_congr (hag _ (Or.inr ⟨rfl, rfl, hu⟩))
      · rfl
    have hmap : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ₁ =
        k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ₂ := by
      unfold k2Phase5Map
      have htf : k2TileFuncs cfg B swizRank localTpSize rank σ₁ =
          k2TileFuncs cfg B swizRank localTpSize rank σ₂ := by
        simp [k2TileFuncs, hsR, hnA]
      simp only [htf, hsA, hoff]
    refine ⟨by simp [hnT], by simp [hmap], fun p hp => ?_⟩
    rcases hp with hp | hp
    · simp only [regionRange, Set.mem_setOf_eq] at hp
      simp [hp, hnT, hmap]
    · simp only [Set.mem_setOf_eq] at hp
      obtain ⟨hsp, hrg, hsome⟩ := hp
      by_cases h1 : p.space = .global rank ∧ p.region = B.ntiles ∧ p.offset < 1
      · simp [h1, hnT]
      · rw [if_neg h1, if_neg h1]
        rw [hmap] at hsome ⊢
        cases hm : k2Phase5Map cfg B swizRank localTpSize ntilesNextPow2 schedSwizNat rank σ₂ p.offset with
        | none => simp [hm] at hsome
        | some v =>
          rcases hrg with hrg | hrg | hrg | hrg
          · simp [hsp, hrg]
          · by_cases he : p.space = .global rank ∧ p.region = B.experts <;> simp [he, hsp, hrg]
          · by_cases he : p.space = .global rank ∧ p.region = B.experts
            · simp [he]
            · by_cases ht : p.space = .global rank ∧ p.region = B.tiled <;> simp [he, ht, hsp, hrg]
          · by_cases he : p.space = .global rank ∧ p.region = B.experts
            · simp [he]
            · by_cases ht : p.space = .global rank ∧ p.region = B.tiled
              · simp [he, ht]
              · by_cases hs : p.space = .global rank ∧ p.region = B.segS <;> simp [he, ht, hs, hsp, hrg]


/-! ## Section 7: Canonical stage cursors, `PCInv`, `RosterDiscipline`, and `SoundLaunch` -/

/-- Canonical cursor of Kernel 1 thread `i` at stage `s ∈ [0, 19]`. -/
def k1Cursor (B : StreamBuffers) (rank gridSize : Nat) (i : Fin 2) : Nat → Option (Cursor StreamPC)
  | 0 => some (.ready .k1Phase1)
  | 1 => some (.waiting (barArrive (k1Thread rank gridSize i) (k1Cta rank gridSize) 0) [] (fun _ => .k1Bar1Wait))
  | 2 => some (.ready .k1Bar1Wait)
  | 3 => some (.waiting (barWait (k1Thread rank gridSize i) (k1Cta rank gridSize) 0) [] (fun _ => .k1Phase2))
  | 4 => some (.ready .k1Phase2)
  | 5 => some (.waiting (barArrive (k1Thread rank gridSize i) (k1Cta rank gridSize) 1) [] (fun _ => .k1Bar2Wait))
  | 6 => some (.ready .k1Bar2Wait)
  | 7 => some (.waiting (barWait (k1Thread rank gridSize i) (k1Cta rank gridSize) 1) [] (fun _ => .k1Phase3))
  | 8 => some (.ready .k1Phase3)
  | 9 => some (.waiting (barArrive (k1Thread rank gridSize i) (k1Cta rank gridSize) 2) [] (fun _ => .k1Bar3Wait))
  | 10 => some (.ready .k1Bar3Wait)
  | 11 => some (.waiting (barWait (k1Thread rank gridSize i) (k1Cta rank gridSize) 2) [] (fun _ => .k1Phase4))
  | 12 => some (.ready .k1Phase4)
  | 13 => some (.waiting (barArrive (k1Thread rank gridSize i) (k1Cta rank gridSize) 3) [] (fun _ => .k1Bar4Wait))
  | 14 => some (.ready .k1Bar4Wait)
  | 15 => some (.waiting (barWait (k1Thread rank gridSize i) (k1Cta rank gridSize) 3) [] (fun _ => .k1Phase5))
  | 16 => some (.ready .k1Phase5)
  | 17 => some (.waiting (streamRel (book1 B rank gridSize) (k1Thread rank gridSize i)) [] (fun _ => .k1Done))
  | 18 => some (.ready .k1Done)
  | _ => none

/-- Canonical cursor of Kernel 2 thread `i` at stage `s ∈ [0, 21]`. -/
def k2Cursor (B : StreamBuffers) (rank gridSize : Nat) (i : Fin 2) : Nat → Option (Cursor StreamPC)
  | 0 => some (.ready .k2StreamWait)
  | 1 => some (.waiting (streamAcq (book1 B rank gridSize) (k2Thread rank gridSize i)) [] (fun _ => .k2Phase1))
  | 2 => some (.ready .k2Phase1)
  | 3 => some (.waiting (barArrive (k2Thread rank gridSize i) (k2Cta rank gridSize) 0) [] (fun _ => .k2Bar1Wait))
  | 4 => some (.ready .k2Bar1Wait)
  | 5 => some (.waiting (barWait (k2Thread rank gridSize i) (k2Cta rank gridSize) 0) [] (fun _ => .k2Phase2))
  | 6 => some (.ready .k2Phase2)
  | 7 => some (.waiting (barArrive (k2Thread rank gridSize i) (k2Cta rank gridSize) 1) [] (fun _ => .k2Bar2Wait))
  | 8 => some (.ready .k2Bar2Wait)
  | 9 => some (.waiting (barWait (k2Thread rank gridSize i) (k2Cta rank gridSize) 1) [] (fun _ => .k2Phase3))
  | 10 => some (.ready .k2Phase3)
  | 11 => some (.waiting (barArrive (k2Thread rank gridSize i) (k2Cta rank gridSize) 2) [] (fun _ => .k2Bar3Wait))
  | 12 => some (.ready .k2Bar3Wait)
  | 13 => some (.waiting (barWait (k2Thread rank gridSize i) (k2Cta rank gridSize) 2) [] (fun _ => .k2Phase4))
  | 14 => some (.ready .k2Phase4)
  | 15 => some (.waiting (barArrive (k2Thread rank gridSize i) (k2Cta rank gridSize) 3) [] (fun _ => .k2Bar4Wait))
  | 16 => some (.ready .k2Bar4Wait)
  | 17 => some (.waiting (barWait (k2Thread rank gridSize i) (k2Cta rank gridSize) 3) [] (fun _ => .k2Phase5))
  | 18 => some (.ready .k2Phase5)
  | 19 => some (.waiting (streamRel (book2 B rank gridSize) (k2Thread rank gridSize i)) [] (fun _ => .k2Done))
  | 20 => some (.ready .k2Done)
  | _ => none

/-- Canonical cursor of Consumer CTA `p < gridSize` at stage `s ∈ [0, 3]`. -/
def consCursor (B : StreamBuffers) (rank gridSize p : Nat) : Nat → Option (Cursor StreamPC)
  | 0 => some (.ready .consStreamWait)
  | 1 => some (.waiting (streamAcq (book2 B rank gridSize) (gridAgent rank p)) [] (fun _ => .consBody))
  | 2 => some (.ready .consBody)
  | _ => none

theorem owner_eq_append_issued {h : History} {a : Agent} {e : Emission}
    (hprev : ∀ x ∈ h, ∀ b, x.program? = some b → x.owner = b) (hact : e.actor = a) :
    ∀ x ∈ h ++ [Occurrence.issued a e], ∀ b, x.program? = some b → x.owner = b := by
  intro x hx b hb
  rcases List.mem_append.mp hx with hx | hx
  · exact hprev x hx b hb
  · simp only [List.mem_singleton] at hx; subst hx; simp [Occurrence.program?] at hb; subst hb; exact hact

theorem trace_append_segment (h : History) (a : Agent) (r w : Set Addr) :
    (h ++ [Occurrence.segment a r w]).filterMap Occurrence.event? = h.filterMap Occurrence.event? := by
  simp [List.filterMap_append, Occurrence.event?]

theorem trace_append_issued (h : History) (a : Agent) (e : Emission) :
    (h ++ [Occurrence.issued a e]).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ [(e.actor, e.event)] := by
  simp [List.filterMap_append, Occurrence.event?]

theorem counter_value_append_one (init : Counter → Nat) (tr : Trace) (x : Agent × Event) (c : Counter) :
    Counter.value init (tr ++ [x]) c =
      match x.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

theorem trace_arrivals_append_one (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c =
      Trace.arrivals tr who c + (if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0) := by
  unfold Trace.arrivals
  rw [List.countP_append]
  simp only [List.countP_cons, List.countP_nil]
  by_cases h : x.1 = who ∧ x.2.bump?.map Bump.counter = some c <;> simp [h]

private theorem rosterDiscipline_append_one {P : Type} {l : Launch P} {tr : Trace} {e : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, e.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          e.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr e.1 c = 0 ∨
            ∃ m', (e.1, .wait c .ge (Trace.arrivals tr e.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, e.2 = .wait c cmp n m → l.roster c = some members →
        e.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr e.1 c ∧
          n = Trace.arrivals tr e.1 c * members.length) :
    RosterDiscipline l (tr ++ [e]) := by
  intro pre x post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    change tr ++ [e] = pre ++ [x] at heq
    have hpre : pre = tr := (List.append_inj_left' heq rfl).symm
    have hx : [x] = [e] := (List.append_inj_right' heq rfl).symm
    have hxe : x = e := (List.cons.inj hx).1
    subst hpre hxe
    exact hnew c hc
  | append_singleton rest last =>
    have heq' : tr ++ [e] = (pre ++ x :: rest) ++ [last] := by simpa [List.append_assoc] using heq
    exact hprev pre x rest (List.append_inj_left' heq' rfl) c hc

/-- Data carrying the stage numbers of all active agents in `routingConsumerLaunch`. -/
structure PCStages (gridSize : Nat) where
  s1 : Fin 2 → Nat
  s2 : Fin 2 → Nat
  sc : (p : Nat) → p < gridSize → Nat

/-- Stage-only structural invariant of `routingConsumerLaunch` at concrete stage assignment `st`,
holding from **any** initial `DistState`. -/
structure PCInvAt (B : StreamBuffers) (rank gridSize : Nat)
    (l : Launch StreamPC) (f : Config StreamPC) (st : PCStages gridSize) : Prop where
  s1_le : ∀ i, st.s1 i ≤ 19
  s2_le : ∀ i, st.s2 i ≤ 21
  sc_le : ∀ p (hp : p < gridSize), st.sc p hp ≤ 3
  pc_k1 : ∀ i, f.pc (k1Thread rank gridSize i) = k1Cursor B rank gridSize i (st.s1 i)
  pc_k2 : ∀ i, f.pc (k2Thread rank gridSize i) = k2Cursor B rank gridSize i (st.s2 i)
  pc_cons : ∀ p (hp : p < gridSize), f.pc (gridAgent rank p) = consCursor B rank gridSize p (st.sc p hp)
  pc_other : ∀ a, a ≠ k1Thread rank gridSize 0 → a ≠ k1Thread rank gridSize 1 →
    a ≠ k2Thread rank gridSize 0 → a ≠ k2Thread rank gridSize 1 →
    (∀ p < gridSize, a ≠ gridAgent rank p) → f.pc a = none
  pending_nil : f.pending = []
  owner_eq : ∀ x ∈ f.history, ∀ a, x.program? = some a → x.owner = a
  k1_arrivals : ∀ (i : Fin 2) (b : Fin 4),
    Trace.arrivals f.trace (k1Thread rank gridSize i) (.phase (k1Cta rank gridSize) b.val) =
      if 4 * b.val + 2 ≤ st.s1 i then 1 else 0
  k2_arrivals : ∀ (i : Fin 2) (b : Fin 4),
    Trace.arrivals f.trace (k2Thread rank gridSize i) (.phase (k2Cta rank gridSize) b.val) =
      if 4 * b.val + 4 ≤ st.s2 i then 1 else 0
  k1_bar_count : ∀ (b : Fin 4),
    Counter.value l.initialCount f.trace (.phase (k1Cta rank gridSize) b.val) =
      (if 4 * b.val + 2 ≤ st.s1 0 then 1 else 0) + (if 4 * b.val + 2 ≤ st.s1 1 then 1 else 0)
  k2_bar_count : ∀ (b : Fin 4),
    Counter.value l.initialCount f.trace (.phase (k2Cta rank gridSize) b.val) =
      (if 4 * b.val + 4 ≤ st.s2 0 then 1 else 0) + (if 4 * b.val + 4 ≤ st.s2 1 then 1 else 0)
  k1_bar_order : ∀ (i : Fin 2) (b : Fin 4),
    4 * b.val + 4 ≤ st.s1 i → ∀ j : Fin 2, 4 * b.val + 2 ≤ st.s1 j
  k2_bar_order : ∀ (i : Fin 2) (b : Fin 4),
    4 * b.val + 6 ≤ st.s2 i → ∀ j : Fin 2, 4 * b.val + 4 ≤ st.s2 j
  roster_disc : RosterDiscipline l f.trace

def PCInv (B : StreamBuffers) (rank gridSize : Nat)
    (l : Launch StreamPC) (f : Config StreamPC) : Prop :=
  ∃ st : PCStages gridSize, PCInvAt B rank gridSize l f st

theorem k1Thread_inj {rank gridSize : Nat} {i j : Fin 2}
    (h : k1Thread rank gridSize i = k1Thread rank gridSize j) : i = j :=
  Fin.ext (by simp [k1Thread] at h; exact h)

theorem k2Thread_inj {rank gridSize : Nat} {i j : Fin 2}
    (h : k2Thread rank gridSize i = k2Thread rank gridSize j) : i = j :=
  Fin.ext (by simp [k2Thread] at h; exact h)

theorem fireGroup_singleton_inv {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {x : Emission} {vs : List (Option MemCell)} (h : FireGroup l a m [x] final vs) :
    ∃ mem pending v, Fire l m x mem pending v ∧
      final = ⟨mem, m.history ++ [.issued a x], pending⟩ ∧ vs = [v] := by
  cases h with
  | cons _ _ _ hf hrest =>
    cases hrest
    exact ⟨_, _, _, hf, rfl, rfl⟩

theorem fire_pending_of_no_init {P : Type} {l : Launch P} {m : Machine}
    {x : Emission} {mem : DistState} {pending : List Outstanding} {v : Option MemCell}
    (hf : Fire l m x mem pending v) (hno : ∀ t, x.event ≠ .initiate t) :
    pending = m.pending := by
  cases hf with
  | initiate _ t _ => exact absurd rfl (hno t)
  | _ => rfl

theorem k1_seg_cursor (B : StreamBuffers) (rank gridSize : Nat) (i : Fin 2)
    {s : Nat} (hs : s ≤ 19) {pc : StreamPC}
    (hcur : k1Cursor B rank gridSize i s = some (.ready pc)) :
    s % 2 = 0 ∧ s ≤ 18 ∧
    (k1Next B rank gridSize (k1Thread rank gridSize i) pc).cursor =
      k1Cursor B rank gridSize i (s + 1) := by
  interval_cases s <;> simp [k1Cursor] at hcur <;> (subst hcur; exact ⟨rfl, by omega, rfl⟩)

theorem k2_seg_cursor (B : StreamBuffers) (rank gridSize : Nat) (i : Fin 2)
    {s : Nat} (hs : s ≤ 21) {pc : StreamPC}
    (hcur : k2Cursor B rank gridSize i s = some (.ready pc)) :
    s % 2 = 0 ∧ s ≤ 20 ∧
    (k2Next B rank gridSize (k2Thread rank gridSize i) pc).cursor =
      k2Cursor B rank gridSize i (s + 1) := by
  interval_cases s <;> simp [k2Cursor] at hcur <;> (subst hcur; exact ⟨rfl, by omega, rfl⟩)

theorem cons_seg_cursor (B : StreamBuffers) (rank gridSize p : Nat)
    {s : Nat} (hs : s ≤ 3) {pc : StreamPC}
    (hcur : consCursor B rank gridSize p s = some (.ready pc)) :
    s ≤ 2 ∧
    (consNext B rank gridSize (gridAgent rank p) pc).cursor =
      consCursor B rank gridSize p (s + 1) := by
  interval_cases s <;> simp [consCursor] at hcur <;> (subst hcur; exact ⟨by omega, rfl⟩)

theorem k1_wait_shape (B : StreamBuffers) (rank gridSize : Nat) (i : Fin 2)
    {s : Nat} (hs : s ≤ 19) {h : Emission} {t : List Emission} {k : List (Option MemCell) → StreamPC}
    (hcur : k1Cursor B rank gridSize i s = some (.waiting h t k)) :
    (∃ b : Fin 4, s = 4 * b.val + 1 ∧ h = barArrive (k1Thread rank gridSize i) (k1Cta rank gridSize) b.val ∧
      t = [] ∧ ∀ vs, some (.ready (k vs)) = k1Cursor B rank gridSize i (s + 1)) ∨
    (∃ b : Fin 4, s = 4 * b.val + 3 ∧ h = barWait (k1Thread rank gridSize i) (k1Cta rank gridSize) b.val ∧
      t = [] ∧ ∀ vs, some (.ready (k vs)) = k1Cursor B rank gridSize i (s + 1)) ∨
    (s = 17 ∧ h = streamRel (book1 B rank gridSize) (k1Thread rank gridSize i) ∧
      t = [] ∧ ∀ vs, some (.ready (k vs)) = k1Cursor B rank gridSize i (s + 1)) := by
  interval_cases s <;> simp [k1Cursor] at hcur
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inl ⟨⟨0, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inl ⟨⟨0, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩)
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inl ⟨⟨1, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inl ⟨⟨1, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩)
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inl ⟨⟨2, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inl ⟨⟨2, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩)
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inl ⟨⟨3, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inl ⟨⟨3, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩)
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inr ⟨rfl, rfl, rfl, fun _ => rfl⟩)

theorem k2_wait_shape (B : StreamBuffers) (rank gridSize : Nat) (i : Fin 2)
    {s : Nat} (hs : s ≤ 21) {h : Emission} {t : List Emission} {k : List (Option MemCell) → StreamPC}
    (hcur : k2Cursor B rank gridSize i s = some (.waiting h t k)) :
    (s = 1 ∧ h = streamAcq (book1 B rank gridSize) (k2Thread rank gridSize i) ∧
      t = [] ∧ ∀ vs, some (.ready (k vs)) = k2Cursor B rank gridSize i (s + 1)) ∨
    (∃ b : Fin 4, s = 4 * b.val + 3 ∧ h = barArrive (k2Thread rank gridSize i) (k2Cta rank gridSize) b.val ∧
      t = [] ∧ ∀ vs, some (.ready (k vs)) = k2Cursor B rank gridSize i (s + 1)) ∨
    (∃ b : Fin 4, s = 4 * b.val + 5 ∧ h = barWait (k2Thread rank gridSize i) (k2Cta rank gridSize) b.val ∧
      t = [] ∧ ∀ vs, some (.ready (k vs)) = k2Cursor B rank gridSize i (s + 1)) ∨
    (s = 19 ∧ h = streamRel (book2 B rank gridSize) (k2Thread rank gridSize i) ∧
      t = [] ∧ ∀ vs, some (.ready (k vs)) = k2Cursor B rank gridSize i (s + 1)) := by
  interval_cases s <;> simp [k2Cursor] at hcur
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inl ⟨rfl, rfl, rfl, fun _ => rfl⟩
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inl ⟨⟨0, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩)
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inr (Or.inl ⟨⟨0, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩))
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inl ⟨⟨1, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩)
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inr (Or.inl ⟨⟨1, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩))
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inl ⟨⟨2, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩)
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inr (Or.inl ⟨⟨2, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩))
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inl ⟨⟨3, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩)
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inr (Or.inl ⟨⟨3, by decide⟩, rfl, rfl, rfl, fun _ => rfl⟩))
  · obtain ⟨rfl, rfl, rfl⟩ := hcur; exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, fun _ => rfl⟩))

theorem pcInv_init (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (s : DistState) :
    let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
    let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
    PCInvAt B rank gridSize l (l.initial s) ⟨fun _ => 0, fun _ => 0, fun _ _ => 0⟩ := by
  intro gridSize l
  refine
    { s1_le := fun _ => Nat.zero_le _
      s2_le := fun _ => Nat.zero_le _
      sc_le := fun _ _ => Nat.zero_le _
      pc_k1 := fun i => by fin_cases i <;> simp [Launch.initial, l, routingConsumerLaunch, gridSize, k1Cursor]
      pc_k2 := fun i => by
        fin_cases i <;> simp [Launch.initial, l, routingConsumerLaunch, gridSize, k2Cursor,
          Ne.symm (k1Thread_ne_k2Thread rank (cfg.numBlockM * ((N + BN - 1) / BN)) _ _)]
      pc_cons := fun p hp => by
        dsimp only [Launch.initial, l, routingConsumerLaunch, gridSize, consCursor]
        rw [if_neg (by rintro (h | h) <;> [exact k1Thread_ne_gridAgent rank _ p 0 h.symm; exact k1Thread_ne_gridAgent rank _ p 1 h.symm]),
            if_neg (by rintro (h | h) <;> [exact k2Thread_ne_gridAgent rank _ p 0 h.symm; exact k2Thread_ne_gridAgent rank _ p 1 h.symm])]
        have hex : (gridCta rank p).rank = rank ∧ ∃ q < cfg.numBlockM * ((N + BN - 1) / BN), (gridCta rank p).pid = [q] :=
          ⟨rfl, p, hp, rfl⟩
        dsimp only [gridAgent]
        rw [if_pos hex]
        rfl
      pc_other := fun a h0 h1 h2 h3 hc => by
        simp only [Launch.initial, l, routingConsumerLaunch, gridSize] at h0 h1 h2 h3 hc ⊢
        rw [if_neg (by rintro (rfl | rfl) <;> contradiction), if_neg (by rintro (rfl | rfl) <;> contradiction)]
        cases a with
        | cta c =>
          have hnc : ¬ (c.rank = rank ∧ ∃ p < cfg.numBlockM * ((N + BN - 1) / BN), c.pid = [p]) := by
            rintro ⟨hr, p, hp, hpid⟩
            apply hc p hp; rcases c with ⟨rk, pd⟩; simp only at hr hpid; subst hr hpid; rfl
          simp [hnc]
        | _ => rfl
      pending_nil := rfl
      owner_eq := fun x hx => by simp [Launch.initial] at hx
      k1_arrivals := fun _ _ => by simp [Launch.initial, Machine.trace, Trace.arrivals]
      k2_arrivals := fun _ _ => by simp [Launch.initial, Machine.trace, Trace.arrivals]
      k1_bar_count := fun _ => by simp [Launch.initial, Machine.trace, Counter.value, l, routingConsumerLaunch, Launch.initialCount]
      k2_bar_count := fun _ => by simp [Launch.initial, Machine.trace, Counter.value, l, routingConsumerLaunch, Launch.initialCount]
      k1_bar_order := fun _ _ h => by dsimp only at h; omega
      k2_bar_order := fun _ _ h => by dsimp only at h; omega
      roster_disc := fun pre x post heq => by simp [Launch.initial, Machine.trace] at heq }

theorem pcInv_step (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    {f f' : Config StreamPC} {ch : Choice} {st : PCStages (cfg.numBlockM * ((N + BN - 1) / BN))}
    (hinv : PCInvAt B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f st)
    (hstep : step (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f ch f') :
    PCInv B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f' := by
  let gridSize := cfg.numBlockM * ((N + BN - 1) / BN)
  let l := routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w
  cases hstep with
  | deliver hout => rw [hinv.pending_nil] at hout; simp at hout
  | @segment a pc seg mem atPC =>
    have htrace : (f.history ++ [Occurrence.segment a (seg.reads f.mem) (seg.writes f.mem)]).filterMap Occurrence.event? = f.trace :=
      trace_append_segment f.history a _ _
    have hown : ∀ x ∈ f.history ++ [Occurrence.segment a (seg.reads f.mem) (seg.writes f.mem)], ∀ b,
        x.program? = some b → x.owner = b := by
      intro x hx b hb
      rcases List.mem_append.mp hx with hx | hx
      · exact hinv.owner_eq x hx b hb
      · simp only [List.mem_singleton] at hx; subst hx; simp [Occurrence.program?] at hb; subst hb; rfl
    by_cases ha1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
    · obtain ⟨idx, rfl⟩ : ∃ idx : Fin 2, a = k1Thread rank gridSize idx := by
        rcases ha1 with rfl | rfl; exact ⟨0, rfl⟩; exact ⟨1, rfl⟩
      have hcur : k1Cursor B rank gridSize idx (st.s1 idx) = some (.ready pc) := by rw [← hinv.pc_k1 idx, atPC]
      obtain ⟨heven, hle18, hnext⟩ := k1_seg_cursor B rank gridSize idx (hinv.s1_le idx) hcur
      have hprog : ((l.program (k1Thread rank gridSize idx)).next pc f.mem).cursor = k1Cursor B rank gridSize idx (st.s1 idx + 1) := by
        rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
        · dsimp only [l, routingConsumerLaunch]; rw [if_pos rfl]; exact hnext
        · obtain rfl : j = 0 := Subsingleton.elim j 0
          rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hnext ⊢
          dsimp only [l, routingConsumerLaunch]; rw [if_neg (k1Thread_0_ne_1 rank gridSize).symm, if_pos rfl]; exact hnext
      refine ⟨⟨Function.update st.s1 idx (st.s1 idx + 1), st.s2, st.sc⟩,
        { s1_le := fun j => by
            dsimp only
            by_cases hj : j = idx
            · subst hj; rw [Function.update_self]; omega
            · rw [Function.update_of_ne hj]; exact hinv.s1_le j
          s2_le := hinv.s2_le, sc_le := hinv.sc_le
          pc_k1 := fun j => by
            dsimp only
            by_cases hj : j = idx
            · subst hj; rw [Function.update_self, Function.update_self]; exact hprog
            · have hne : k1Thread rank gridSize j ≠ k1Thread rank gridSize idx := fun h => hj (k1Thread_inj h)
              rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k1 j
          pc_k2 := fun j => by
            dsimp only
            rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize idx j).symm]
            exact hinv.pc_k2 j
          pc_cons := fun p hp => by
            dsimp only
            rw [Function.update_of_ne (k1Thread_ne_gridAgent rank gridSize p idx).symm]
            exact hinv.pc_cons p hp
          pc_other := fun x h0 h1 h2 h3 hc => by
            have hne : x ≠ k1Thread rank gridSize idx := by fin_cases idx <;> assumption
            dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
          pending_nil := hinv.pending_nil, owner_eq := hown
          k1_arrivals := fun j b => by
            rw [Machine.trace, htrace, hinv.k1_arrivals j b]
            dsimp only
            by_cases hj : j = idx
            · subst hj; simp only [Function.update_self]
              have : (4 * b.val + 2 ≤ st.s1 j) ↔ (4 * b.val + 2 ≤ st.s1 j + 1) := by omega
              simp [this]
            · simp only [Function.update_of_ne hj]
          k2_arrivals := fun j b => by rw [Machine.trace, htrace]; exact hinv.k2_arrivals j b
          k1_bar_count := fun b => by
            rw [Machine.trace, htrace, hinv.k1_bar_count b]
            dsimp only
            rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
            · simp only [Function.update_self, Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)]
              have he0 : st.s1 0 % 2 = 0 := heven
              have : (4 * b.val + 2 ≤ st.s1 0) ↔ (4 * b.val + 2 ≤ st.s1 0 + 1) := by omega
              simp [this]
            · obtain rfl : j = 0 := Subsingleton.elim j 0
              rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at heven ⊢
              simp only [Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1)]
              have he1 : st.s1 1 % 2 = 0 := heven
              have : (4 * b.val + 2 ≤ st.s1 1) ↔ (4 * b.val + 2 ≤ st.s1 1 + 1) := by omega
              simp [this]
          k2_bar_count := fun b => by rw [Machine.trace, htrace]; exact hinv.k2_bar_count b
          k1_bar_order := fun j b hle k' => by
            dsimp only at hle ⊢
            have hle' : 4 * b.val + 4 ≤ st.s1 j := by
              by_cases hj : j = idx
              · subst hj; rw [Function.update_self] at hle; omega
              · rw [Function.update_of_ne hj] at hle; exact hle
            have hk' := hinv.k1_bar_order j b hle' k'
            by_cases hk : k' = idx
            · subst hk; rw [Function.update_self]; omega
            · rw [Function.update_of_ne hk]; exact hk'
          k2_bar_order := hinv.k2_bar_order
          roster_disc := by change RosterDiscipline l _; rw [Machine.trace, htrace]; exact hinv.roster_disc }⟩
    · push Not at ha1
      by_cases ha2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
      · obtain ⟨idx, rfl⟩ : ∃ idx : Fin 2, a = k2Thread rank gridSize idx := by
          rcases ha2 with rfl | rfl; exact ⟨0, rfl⟩; exact ⟨1, rfl⟩
        have hcur : k2Cursor B rank gridSize idx (st.s2 idx) = some (.ready pc) := by rw [← hinv.pc_k2 idx, atPC]
        obtain ⟨heven, hle20, hnext⟩ := k2_seg_cursor B rank gridSize idx (hinv.s2_le idx) hcur
        have hprog : ((l.program (k2Thread rank gridSize idx)).next pc f.mem).cursor = k2Cursor B rank gridSize idx (st.s2 idx + 1) := by
          rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
          · dsimp only [l, routingConsumerLaunch]
            rw [if_neg (k1Thread_ne_k2Thread rank gridSize 0 0).symm,
                if_neg (k1Thread_ne_k2Thread rank gridSize 1 0).symm, if_pos rfl]
            exact hnext
          · obtain rfl : j = 0 := Subsingleton.elim j 0
            rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hnext ⊢
            dsimp only [l, routingConsumerLaunch]
            rw [if_neg (k1Thread_ne_k2Thread rank gridSize 0 1).symm,
                if_neg (k1Thread_ne_k2Thread rank gridSize 1 1).symm,
                if_neg (k2Thread_0_ne_1 rank gridSize).symm, if_pos rfl]
            exact hnext
        refine ⟨⟨st.s1, Function.update st.s2 idx (st.s2 idx + 1), st.sc⟩,
          { s1_le := hinv.s1_le
            s2_le := fun j => by
              dsimp only
              by_cases hj : j = idx
              · subst hj; rw [Function.update_self]; omega
              · rw [Function.update_of_ne hj]; exact hinv.s2_le j
            sc_le := hinv.sc_le
            pc_k1 := fun j => by
              dsimp only
              rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize j idx)]
              exact hinv.pc_k1 j
            pc_k2 := fun j => by
              dsimp only
              by_cases hj : j = idx
              · subst hj; rw [Function.update_self, Function.update_self]; exact hprog
              · have hne : k2Thread rank gridSize j ≠ k2Thread rank gridSize idx := fun h => hj (k2Thread_inj h)
                rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k2 j
            pc_cons := fun p hp => by
              dsimp only
              rw [Function.update_of_ne (k2Thread_ne_gridAgent rank gridSize p idx).symm]
              exact hinv.pc_cons p hp
            pc_other := fun x h0 h1 h2 h3 hc => by
              have hne : x ≠ k2Thread rank gridSize idx := by fin_cases idx <;> assumption
              dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
            pending_nil := hinv.pending_nil, owner_eq := hown
            k1_arrivals := fun j b => by rw [Machine.trace, htrace]; exact hinv.k1_arrivals j b
            k2_arrivals := fun j b => by
              rw [Machine.trace, htrace, hinv.k2_arrivals j b]
              dsimp only
              by_cases hj : j = idx
              · subst hj; simp only [Function.update_self]
                have : (4 * b.val + 4 ≤ st.s2 j) ↔ (4 * b.val + 4 ≤ st.s2 j + 1) := by omega
                simp [this]
              · simp only [Function.update_of_ne hj]
            k1_bar_count := fun b => by rw [Machine.trace, htrace]; exact hinv.k1_bar_count b
            k2_bar_count := fun b => by
              rw [Machine.trace, htrace, hinv.k2_bar_count b]
              dsimp only
              rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
              · simp only [Function.update_self, Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0)]
                have he0 : st.s2 0 % 2 = 0 := heven
                have : (4 * b.val + 4 ≤ st.s2 0) ↔ (4 * b.val + 4 ≤ st.s2 0 + 1) := by omega
                simp [this]
              · obtain rfl : j = 0 := Subsingleton.elim j 0
                rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at heven ⊢
                simp only [Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1)]
                have he1 : st.s2 1 % 2 = 0 := heven
                have : (4 * b.val + 4 ≤ st.s2 1) ↔ (4 * b.val + 4 ≤ st.s2 1 + 1) := by omega
                simp [this]
            k1_bar_order := hinv.k1_bar_order
            k2_bar_order := fun j b hle k' => by
              dsimp only at hle ⊢
              have hle' : 4 * b.val + 6 ≤ st.s2 j := by
                by_cases hj : j = idx
                · subst hj; rw [Function.update_self] at hle; omega
                · rw [Function.update_of_ne hj] at hle; exact hle
              have hk' := hinv.k2_bar_order j b hle' k'
              by_cases hk : k' = idx
              · subst hk; rw [Function.update_self]; omega
              · rw [Function.update_of_ne hk]; exact hk'
            roster_disc := by change RosterDiscipline l _; rw [Machine.trace, htrace]; exact hinv.roster_disc }⟩
      · push Not at ha2
        obtain ⟨p₀, hp₀, rfl⟩ : ∃ p < gridSize, a = gridAgent rank p := by
          by_contra hnc; push Not at hnc
          rw [hinv.pc_other a ha1.1 ha1.2 ha2.1 ha2.2 hnc] at atPC; cases atPC
        have hcur : consCursor B rank gridSize p₀ (st.sc p₀ hp₀) = some (.ready pc) := by
          rw [← hinv.pc_cons p₀ hp₀, atPC]
        obtain ⟨hle2, hnext⟩ := cons_seg_cursor B rank gridSize p₀ (hinv.sc_le p₀ hp₀) hcur
        refine ⟨⟨st.s1, st.s2, fun p hp => if p = p₀ then st.sc p₀ hp₀ + 1 else st.sc p hp⟩,
          { s1_le := hinv.s1_le, s2_le := hinv.s2_le
            sc_le := fun p hp => by dsimp only; split_ifs <;> [omega; exact hinv.sc_le p hp]
            pc_k1 := fun i => by simp [Function.update, k1Thread_ne_gridAgent]; exact hinv.pc_k1 i
            pc_k2 := fun i => by simp [Function.update, k2Thread_ne_gridAgent]; exact hinv.pc_k2 i
            pc_cons := fun p hp => by
              dsimp only
              by_cases hpp : p = p₀
              · subst hpp
                rw [Function.update_self, if_pos rfl]
                dsimp only [l, routingConsumerLaunch]
                rw [if_neg (k1Thread_ne_gridAgent rank gridSize p 0).symm,
                    if_neg (k1Thread_ne_gridAgent rank gridSize p 1).symm,
                    if_neg (k2Thread_ne_gridAgent rank gridSize p 0).symm,
                    if_neg (k2Thread_ne_gridAgent rank gridSize p 1).symm]
                have hex : (gridCta rank p).rank = rank ∧ ∃ q < gridSize, (gridCta rank p).pid = [q] :=
                  ⟨rfl, p, hp, rfl⟩
                dsimp only [gridAgent]
                rw [if_pos hex]
                exact hnext
              · have hga : gridAgent rank p ≠ gridAgent rank p₀ := fun h => hpp (gridAgent_injective rank h)
                rw [Function.update_of_ne hga, if_neg hpp]
                exact hinv.pc_cons p hp
            pc_other := fun x h0 h1 h2 h3 hc => by simp [Function.update, hc p₀ hp₀]; exact hinv.pc_other x h0 h1 h2 h3 hc
            pending_nil := hinv.pending_nil, owner_eq := hown
            k1_arrivals := fun i b => by rw [Machine.trace, htrace]; exact hinv.k1_arrivals i b
            k2_arrivals := fun i b => by rw [Machine.trace, htrace]; exact hinv.k2_arrivals i b
            k1_bar_count := fun b => by rw [Machine.trace, htrace]; exact hinv.k1_bar_count b
            k2_bar_count := fun b => by rw [Machine.trace, htrace]; exact hinv.k2_bar_count b
            k1_bar_order := hinv.k1_bar_order, k2_bar_order := hinv.k2_bar_order
            roster_disc := by change RosterDiscipline l _; rw [Machine.trace, htrace]; exact hinv.roster_disc }⟩
  | @fire a h t k final values atPC owned events =>
    by_cases ha1 : a = k1Thread rank gridSize 0 ∨ a = k1Thread rank gridSize 1
    · obtain ⟨idx, rfl⟩ : ∃ idx : Fin 2, a = k1Thread rank gridSize idx := by
        rcases ha1 with rfl | rfl; exact ⟨0, rfl⟩; exact ⟨1, rfl⟩
      have hcur : k1Cursor B rank gridSize idx (st.s1 idx) = some (.waiting h t k) := (hinv.pc_k1 idx).symm.trans atPC
      rcases k1_wait_shape B rank gridSize idx (hinv.s1_le idx) hcur with
        ⟨b₀, hs, hheq, hteq, hk⟩ | ⟨b₀, hs, hheq, hteq, hk⟩ | ⟨hs, hheq, hteq, hk⟩
      · subst hheq hteq
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hpend : pending = [] := (fire_pending_of_no_init hf (by intro t; simp [barArrive])).trans hinv.pending_nil
        have htrace : (f.history ++ [Occurrence.issued (k1Thread rank gridSize idx)
            (barArrive (k1Thread rank gridSize idx) (k1Cta rank gridSize) b₀.val)]).filterMap Occurrence.event? =
            f.trace ++ [(k1Thread rank gridSize idx, (barArrive (k1Thread rank gridSize idx) (k1Cta rank gridSize) b₀.val).event)] :=
          trace_append_issued f.history _ _
        refine ⟨⟨Function.update st.s1 idx (st.s1 idx + 1), st.s2, st.sc⟩,
          { s1_le := fun j => by
              dsimp only; by_cases hj : j = idx
              · subst hj; rw [Function.update_self]; omega
              · rw [Function.update_of_ne hj]; exact hinv.s1_le j
            s2_le := hinv.s2_le, sc_le := hinv.sc_le
            pc_k1 := fun j => by
              dsimp only; by_cases hj : j = idx
              · subst hj; rw [Function.update_self, Function.update_self]; exact hk [v]
              · have hne : k1Thread rank gridSize j ≠ k1Thread rank gridSize idx := fun h => hj (k1Thread_inj h)
                rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k1 j
            pc_k2 := fun j => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize idx j).symm]; exact hinv.pc_k2 j
            pc_cons := fun p hp => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank gridSize p idx).symm]; exact hinv.pc_cons p hp
            pc_other := fun x h0 h1 h2 h3 hc => by
              have hne : x ≠ k1Thread rank gridSize idx := by fin_cases idx <;> assumption
              dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
            pending_nil := hpend, owner_eq := owner_eq_append_issued hinv.owner_eq rfl
            k1_arrivals := fun j b => by
              rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k1_arrivals j b]
              dsimp only; by_cases hj : j = idx
              · subst hj; simp only [Function.update_self]
                by_cases hb : b = b₀
                · subst hb; simp [barArrive, Event.bump?, hs, gridSize]
                · have hne : b₀.val ≠ b.val := fun h => hb (Fin.ext h.symm)
                  have heq : (4 * b.val + 2 ≤ st.s1 j) ↔ (4 * b.val + 2 ≤ st.s1 j + 1) := by omega
                  simp [barArrive, Event.bump?, hne, heq, gridSize]
              · have hne : k1Thread rank gridSize idx ≠ k1Thread rank gridSize j := fun h => hj (k1Thread_inj h).symm
                simp [barArrive, Event.bump?, Function.update_of_ne hj, hne, gridSize]
            k2_arrivals := fun j b => by
              rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k2_arrivals j b]
              simp [barArrive, Event.bump?, k1Thread_ne_k2Thread, gridSize]
            k1_bar_count := fun b => by
              rw [Machine.trace, htrace, counter_value_append_one, hinv.k1_bar_count b]
              dsimp only
              by_cases hb : b = b₀
              · subst hb
                rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                · simp [barArrive, Event.bump?, SignalOp.apply, Function.update_self,
                    Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), hs, gridSize, Nat.add_comm]; omega
                · obtain rfl : j = 0 := Subsingleton.elim j 0
                  rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                  simp [barArrive, Event.bump?, SignalOp.apply, Function.update_self,
                    Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), hs, gridSize]
              · have hne : b₀.val ≠ b.val := fun h => hb (Fin.ext h.symm)
                rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                · have heq : (4 * b.val + 2 ≤ st.s1 0) ↔ (4 * b.val + 2 ≤ st.s1 0 + 1) := by omega
                  simp [barArrive, Event.bump?, hne, Function.update_self,
                    Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), heq, gridSize]
                · obtain rfl : j = 0 := Subsingleton.elim j 0
                  rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                  have heq : (4 * b.val + 2 ≤ st.s1 1) ↔ (4 * b.val + 2 ≤ st.s1 1 + 1) := by omega
                  simp [barArrive, Event.bump?, hne, Function.update_self,
                    Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), heq, gridSize]
            k2_bar_count := fun b => by
              rw [Machine.trace, htrace, counter_value_append_one, hinv.k2_bar_count b]
              simp [barArrive, Event.bump?, k1Cta, k2Cta, gridSize]
            k1_bar_order := fun j b hle k' => by
              dsimp only at hle ⊢
              have hle' : 4 * b.val + 4 ≤ st.s1 j := by
                by_cases hj : j = idx
                · subst hj; rw [Function.update_self] at hle; omega
                · rw [Function.update_of_ne hj] at hle; exact hle
              have hk' := hinv.k1_bar_order j b hle' k'
              by_cases hk : k' = idx
              · subst hk; rw [Function.update_self]; omega
              · rw [Function.update_of_ne hk]; exact hk'
            k2_bar_order := hinv.k2_bar_order
            roster_disc := by
              change RosterDiscipline l _; rw [Machine.trace, htrace]
              apply rosterDiscipline_append_one hinv.roster_disc
              intro c hc
              refine ⟨fun b' hb' hbc => ?_, fun _ _ _ _ hw => by simp [barArrive] at hw⟩
              simp [barArrive, Event.bump?] at hb'; subst hb'; subst hbc
              refine ⟨k1Roster rank gridSize, .atomic .cta .release,
                by simp [l, routingConsumerLaunch, streamRoster, k1Cta, b₀.isLt, gridSize],
                k1Roster_nodup rank gridSize, rfl,
                by rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                   · simp [k1Roster, gridSize]
                   · obtain rfl : j = 0 := Subsingleton.elim j 0; simp [k1Roster, gridSize],
                rfl, Or.inl ?_⟩
              have ha := hinv.k1_arrivals idx b₀; simp [hs] at ha; exact ha }⟩
      · subst hheq hteq
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hpend : pending = [] := (fire_pending_of_no_init hf (by intro t; simp [barWait])).trans hinv.pending_nil
        have htrace : (f.history ++ [Occurrence.issued (k1Thread rank gridSize idx)
            (barWait (k1Thread rank gridSize idx) (k1Cta rank gridSize) b₀.val)]).filterMap Occurrence.event? =
            f.trace ++ [(k1Thread rank gridSize idx, (barWait (k1Thread rank gridSize idx) (k1Cta rank gridSize) b₀.val).event)] :=
          trace_append_issued f.history _ _
        have hge2 : 2 ≤ Counter.value l.initialCount f.trace (.phase (k1Cta rank gridSize) b₀.val) := by
          cases hf with | wait _ _ _ _ _ old hread hen => simp [Machine.count?] at hread; subst hread; exact hen
        dsimp only [l, gridSize] at hge2
        have hboth : ∀ k' : Fin 2, 4 * b₀.val + 2 ≤ st.s1 k' := by
          have hc := hinv.k1_bar_count b₀
          intro k'
          rcases Fin.eq_zero_or_eq_succ k' with rfl | ⟨j, rfl⟩
          · by_contra hlt; have : ¬ 4 * b₀.val + 2 ≤ st.s1 0 := hlt; simp [this] at hc; split_ifs at hc <;> omega
          · obtain rfl : j = 0 := Subsingleton.elim j 0
            rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl]
            by_contra hlt; have : ¬ 4 * b₀.val + 2 ≤ st.s1 1 := hlt; simp [this] at hc; split_ifs at hc <;> omega
        refine ⟨⟨Function.update st.s1 idx (st.s1 idx + 1), st.s2, st.sc⟩,
          { s1_le := fun j => by
              dsimp only; by_cases hj : j = idx
              · subst hj; rw [Function.update_self]; omega
              · rw [Function.update_of_ne hj]; exact hinv.s1_le j
            s2_le := hinv.s2_le, sc_le := hinv.sc_le
            pc_k1 := fun j => by
              dsimp only; by_cases hj : j = idx
              · subst hj; rw [Function.update_self, Function.update_self]; exact hk [v]
              · have hne : k1Thread rank gridSize j ≠ k1Thread rank gridSize idx := fun h => hj (k1Thread_inj h)
                rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k1 j
            pc_k2 := fun j => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize idx j).symm]; exact hinv.pc_k2 j
            pc_cons := fun p hp => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank gridSize p idx).symm]; exact hinv.pc_cons p hp
            pc_other := fun x h0 h1 h2 h3 hc => by
              have hne : x ≠ k1Thread rank gridSize idx := by fin_cases idx <;> assumption
              dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
            pending_nil := hpend, owner_eq := owner_eq_append_issued hinv.owner_eq rfl
            k1_arrivals := fun j b => by
              rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k1_arrivals j b]
              dsimp only; by_cases hj : j = idx
              · subst hj; have heq : (4 * b.val + 2 ≤ st.s1 j) ↔ (4 * b.val + 2 ≤ st.s1 j + 1) := by omega
                simp [barWait, Event.bump?, Function.update_self, heq]
              · simp [barWait, Event.bump?, Function.update_of_ne hj]
            k2_arrivals := fun j b => by
              rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k2_arrivals j b]
              simp [barWait, Event.bump?]
            k1_bar_count := fun b => by
              rw [Machine.trace, htrace, counter_value_append_one, hinv.k1_bar_count b]
              dsimp only
              rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
              · have heq : (4 * b.val + 2 ≤ st.s1 0) ↔ (4 * b.val + 2 ≤ st.s1 0 + 1) := by omega
                simp [barWait, Event.bump?, Function.update_self, Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), heq]
              · obtain rfl : j = 0 := Subsingleton.elim j 0
                rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                have heq : (4 * b.val + 2 ≤ st.s1 1) ↔ (4 * b.val + 2 ≤ st.s1 1 + 1) := by omega
                simp [barWait, Event.bump?, Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), heq]
            k2_bar_count := fun b => by
              rw [Machine.trace, htrace, counter_value_append_one, hinv.k2_bar_count b]
              simp [barWait, Event.bump?]
            k1_bar_order := fun j b hle k' => by
              dsimp only at hle ⊢
              by_cases hj : j = idx
              · subst hj; rw [Function.update_self] at hle
                have hble : b.val ≤ b₀.val := by omega
                have hk' := hboth k'
                by_cases hk : k' = j
                · subst hk; rw [Function.update_self]; omega
                · rw [Function.update_of_ne hk]; omega
              · rw [Function.update_of_ne hj] at hle
                have hk' := hinv.k1_bar_order j b hle k'
                by_cases hk : k' = idx
                · subst hk; rw [Function.update_self]; omega
                · rw [Function.update_of_ne hk]; exact hk'
            k2_bar_order := hinv.k2_bar_order
            roster_disc := by
              change RosterDiscipline l _; rw [Machine.trace, htrace]
              apply rosterDiscipline_append_one hinv.roster_disc
              intro c hc
              refine ⟨fun b' hb' => by simp [barWait, Event.bump?] at hb', fun cmp n m members hw hros => ?_⟩
              simp [barWait] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
              simp [l, routingConsumerLaunch, streamRoster, k1Cta, b₀.isLt, gridSize] at hros; subst hros
              have ha := hinv.k1_arrivals idx b₀
              have hle2 : 4 * b₀.val + 2 ≤ st.s1 idx := by omega
              simp [hle2] at ha
              refine ⟨?_, rfl, by simp [gridSize, ha], by simp [k1Roster, gridSize, ha]⟩
              rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
              · simp [k1Roster, gridSize]
              · obtain rfl : j = 0 := Subsingleton.elim j 0; simp [k1Roster, gridSize] }⟩
      · subst hheq hteq
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hpend : pending = [] := (fire_pending_of_no_init hf (by intro t; simp [streamRel, book1, Bookkeeping.release])).trans hinv.pending_nil
        have htrace : (f.history ++ [Occurrence.issued (k1Thread rank gridSize idx)
            (streamRel (book1 B rank gridSize) (k1Thread rank gridSize idx))]).filterMap Occurrence.event? =
            f.trace ++ [(k1Thread rank gridSize idx, (streamRel (book1 B rank gridSize) (k1Thread rank gridSize idx)).event)] :=
          trace_append_issued f.history _ _
        refine ⟨⟨Function.update st.s1 idx 18, st.s2, st.sc⟩,
          { s1_le := fun j => by
              dsimp only; by_cases hj : j = idx
              · subst hj; rw [Function.update_self]; omega
              · rw [Function.update_of_ne hj]; exact hinv.s1_le j
            s2_le := hinv.s2_le, sc_le := hinv.sc_le
            pc_k1 := fun j => by
              dsimp only; by_cases hj : j = idx
              · subst hj; rw [Function.update_self, Function.update_self]; simpa [hs] using hk [v]
              · have hne : k1Thread rank gridSize j ≠ k1Thread rank gridSize idx := fun h => hj (k1Thread_inj h)
                rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k1 j
            pc_k2 := fun j => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize idx j).symm]; exact hinv.pc_k2 j
            pc_cons := fun p hp => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank gridSize p idx).symm]; exact hinv.pc_cons p hp
            pc_other := fun x h0 h1 h2 h3 hc => by
              have hne : x ≠ k1Thread rank gridSize idx := by fin_cases idx <;> assumption
              dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
            pending_nil := hpend, owner_eq := owner_eq_append_issued hinv.owner_eq rfl
            k1_arrivals := fun j b => by
              rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k1_arrivals j b]
              dsimp only; by_cases hj : j = idx
              · subst hj; have h1 : 4 * b.val + 2 ≤ 17 := by omega
                have h2 : 4 * b.val + 2 ≤ 18 := by omega
                simp [streamRel, book1, Bookkeeping.release, Event.bump?, Function.update_self, hs, h1, h2]
              · simp [streamRel, book1, Bookkeeping.release, Event.bump?, Function.update_of_ne hj]
            k2_arrivals := fun j b => by
              rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k2_arrivals j b]
              simp [streamRel, book1, Bookkeeping.release, Event.bump?]
            k1_bar_count := fun b => by
              rw [Machine.trace, htrace, counter_value_append_one, hinv.k1_bar_count b]
              dsimp only
              have h1 : 4 * b.val + 2 ≤ 17 := by omega
              have h2 : 4 * b.val + 2 ≤ 18 := by omega
              rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
              · simp [streamRel, book1, Bookkeeping.release, Event.bump?, Function.update_self,
                  Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), hs, h1, h2]
              · obtain rfl : j = 0 := Subsingleton.elim j 0
                rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                simp [streamRel, book1, Bookkeeping.release, Event.bump?, Function.update_self,
                  Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), hs, h1, h2]
            k2_bar_count := fun b => by
              rw [Machine.trace, htrace, counter_value_append_one, hinv.k2_bar_count b]
              simp [streamRel, book1, Bookkeeping.release, Event.bump?]
            k1_bar_order := fun j b hle k' => by
              dsimp only at hle ⊢
              have hle' : 4 * b.val + 4 ≤ st.s1 j := by
                by_cases hj : j = idx
                · subst hj; omega
                · rw [Function.update_of_ne hj] at hle; exact hle
              have hk' := hinv.k1_bar_order j b hle' k'
              by_cases hk : k' = idx
              · subst hk; rw [Function.update_self]; omega
              · rw [Function.update_of_ne hk]; exact hk'
            k2_bar_order := hinv.k2_bar_order
            roster_disc := by
              change RosterDiscipline l _; rw [Machine.trace, htrace]
              apply rosterDiscipline_append_one hinv.roster_disc
              intro c hc
              refine ⟨fun b' hb' hbc => ?_, fun _ _ _ _ hw => by simp [streamRel, book1, Bookkeeping.release] at hw⟩
              simp [streamRel, book1, Bookkeeping.release, Event.bump?] at hb'; subst hb'; subst hbc
              exact absurd hc (by simp [Counter.IsBarrier]) }⟩
    · push Not at ha1
      by_cases ha2 : a = k2Thread rank gridSize 0 ∨ a = k2Thread rank gridSize 1
      · obtain ⟨idx, rfl⟩ : ∃ idx : Fin 2, a = k2Thread rank gridSize idx := by
          rcases ha2 with rfl | rfl; exact ⟨0, rfl⟩; exact ⟨1, rfl⟩
        have hcur : k2Cursor B rank gridSize idx (st.s2 idx) = some (.waiting h t k) := (hinv.pc_k2 idx).symm.trans atPC
        rcases k2_wait_shape B rank gridSize idx (hinv.s2_le idx) hcur with
          ⟨hs, hheq, hteq, hk⟩ | ⟨b₀, hs, hheq, hteq, hk⟩ | ⟨b₀, hs, hheq, hteq, hk⟩ | ⟨hs, hheq, hteq, hk⟩
        · subst hheq hteq
          obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
          have hpend : pending = [] := (fire_pending_of_no_init hf (by intro t; simp [streamAcq, book1, Bookkeeping.acquire])).trans hinv.pending_nil
          have htrace : (f.history ++ [Occurrence.issued (k2Thread rank gridSize idx)
              (streamAcq (book1 B rank gridSize) (k2Thread rank gridSize idx))]).filterMap Occurrence.event? =
              f.trace ++ [(k2Thread rank gridSize idx, (streamAcq (book1 B rank gridSize) (k2Thread rank gridSize idx)).event)] :=
            trace_append_issued f.history _ _
          refine ⟨⟨st.s1, Function.update st.s2 idx 2, st.sc⟩,
            { s1_le := hinv.s1_le
              s2_le := fun j => by
                dsimp only; by_cases hj : j = idx
                · subst hj; rw [Function.update_self]; omega
                · rw [Function.update_of_ne hj]; exact hinv.s2_le j
              sc_le := hinv.sc_le
              pc_k1 := fun i => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize i idx)]; exact hinv.pc_k1 i
              pc_k2 := fun j => by
                dsimp only; by_cases hj : j = idx
                · subst hj; rw [Function.update_self, Function.update_self]; simpa [hs] using hk [v]
                · have hne : k2Thread rank gridSize j ≠ k2Thread rank gridSize idx := fun h => hj (k2Thread_inj h)
                  rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k2 j
              pc_cons := fun p hp => by dsimp only; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank gridSize p idx).symm]; exact hinv.pc_cons p hp
              pc_other := fun x h0 h1 h2 h3 hc => by
                have hne : x ≠ k2Thread rank gridSize idx := by fin_cases idx <;> assumption
                dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
              pending_nil := hpend, owner_eq := owner_eq_append_issued hinv.owner_eq rfl
              k1_arrivals := fun i b => by
                rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k1_arrivals i b]
                simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?]
              k2_arrivals := fun j b => by
                rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k2_arrivals j b]
                dsimp only; by_cases hj : j = idx
                · subst hj; have h1 : ¬ 4 * b.val + 4 ≤ 1 := by omega
                  have h2 : ¬ 4 * b.val + 4 ≤ 2 := by omega
                  simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?, Function.update_self, hs, h1, h2]
                · simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?, Function.update_of_ne hj]
              k1_bar_count := fun b => by
                rw [Machine.trace, htrace, counter_value_append_one, hinv.k1_bar_count b]
                simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?]
              k2_bar_count := fun b => by
                rw [Machine.trace, htrace, counter_value_append_one, hinv.k2_bar_count b]
                dsimp only
                have h1 : ¬ 4 * b.val + 4 ≤ 1 := by omega
                have h2 : ¬ 4 * b.val + 4 ≤ 2 := by omega
                rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                · simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?, Function.update_self,
                    Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), hs, h1, h2]
                · obtain rfl : j = 0 := Subsingleton.elim j 0
                  rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                  simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?, Function.update_self,
                    Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), hs, h1, h2]
              k1_bar_order := hinv.k1_bar_order
              k2_bar_order := fun j b hle k' => by
                dsimp only at hle ⊢
                by_cases hj : j = idx
                · subst hj; rw [Function.update_self] at hle; omega
                · rw [Function.update_of_ne hj] at hle
                  have hk' := hinv.k2_bar_order j b hle k'
                  by_cases hk : k' = idx
                  · subst hk; omega
                  · rw [Function.update_of_ne hk]; exact hk'
              roster_disc := by
                change RosterDiscipline l _; rw [Machine.trace, htrace]
                apply rosterDiscipline_append_one hinv.roster_disc
                intro c hc
                refine ⟨fun b' hb' => by simp [streamAcq, book1, Bookkeeping.acquire, Event.bump?] at hb',
                  fun _ _ _ _ hw => by simp [streamAcq, book1, Bookkeeping.acquire] at hw; obtain ⟨rfl, _⟩ := hw; exact absurd hc (by simp [Counter.IsBarrier])⟩ }⟩
        · subst hheq hteq
          obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
          have hpend : pending = [] := (fire_pending_of_no_init hf (by intro t; simp [barArrive])).trans hinv.pending_nil
          have htrace : (f.history ++ [Occurrence.issued (k2Thread rank gridSize idx)
              (barArrive (k2Thread rank gridSize idx) (k2Cta rank gridSize) b₀.val)]).filterMap Occurrence.event? =
              f.trace ++ [(k2Thread rank gridSize idx, (barArrive (k2Thread rank gridSize idx) (k2Cta rank gridSize) b₀.val).event)] :=
            trace_append_issued f.history _ _
          refine ⟨⟨st.s1, Function.update st.s2 idx (st.s2 idx + 1), st.sc⟩,
            { s1_le := hinv.s1_le
              s2_le := fun j => by
                dsimp only; by_cases hj : j = idx
                · subst hj; rw [Function.update_self]; omega
                · rw [Function.update_of_ne hj]; exact hinv.s2_le j
              sc_le := hinv.sc_le
              pc_k1 := fun i => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize i idx)]; exact hinv.pc_k1 i
              pc_k2 := fun j => by
                dsimp only; by_cases hj : j = idx
                · subst hj; rw [Function.update_self, Function.update_self]; exact hk [v]
                · have hne : k2Thread rank gridSize j ≠ k2Thread rank gridSize idx := fun h => hj (k2Thread_inj h)
                  rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k2 j
              pc_cons := fun p hp => by dsimp only; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank gridSize p idx).symm]; exact hinv.pc_cons p hp
              pc_other := fun x h0 h1 h2 h3 hc => by
                have hne : x ≠ k2Thread rank gridSize idx := by fin_cases idx <;> assumption
                dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
              pending_nil := hpend, owner_eq := owner_eq_append_issued hinv.owner_eq rfl
              k1_arrivals := fun i b => by
                rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k1_arrivals i b]
                simp [barArrive, Event.bump?, (k1Thread_ne_k2Thread rank gridSize i idx).symm, gridSize]
              k2_arrivals := fun j b => by
                rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k2_arrivals j b]
                dsimp only; by_cases hj : j = idx
                · subst hj; simp only [Function.update_self]
                  by_cases hb : b = b₀
                  · subst hb; simp [barArrive, Event.bump?, hs, gridSize]
                  · have hne : b₀.val ≠ b.val := fun h => hb (Fin.ext h.symm)
                    have heq : (4 * b.val + 4 ≤ st.s2 j) ↔ (4 * b.val + 4 ≤ st.s2 j + 1) := by omega
                    simp [barArrive, Event.bump?, hne, heq, gridSize]
                · have hne : k2Thread rank gridSize idx ≠ k2Thread rank gridSize j := fun h => hj (k2Thread_inj h).symm
                  simp [barArrive, Event.bump?, Function.update_of_ne hj, hne, gridSize]
              k1_bar_count := fun b => by
                rw [Machine.trace, htrace, counter_value_append_one, hinv.k1_bar_count b]
                simp [barArrive, Event.bump?, k1Cta, k2Cta, gridSize]
              k2_bar_count := fun b => by
                rw [Machine.trace, htrace, counter_value_append_one, hinv.k2_bar_count b]
                dsimp only
                by_cases hb : b = b₀
                · subst hb
                  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                  · simp [barArrive, Event.bump?, SignalOp.apply, Function.update_self,
                      Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), hs, gridSize, Nat.add_comm]; omega
                  · obtain rfl : j = 0 := Subsingleton.elim j 0
                    rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                    simp [barArrive, Event.bump?, SignalOp.apply, Function.update_self,
                      Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), hs, gridSize]
                · have hne : b₀.val ≠ b.val := fun h => hb (Fin.ext h.symm)
                  rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                  · have heq : (4 * b.val + 4 ≤ st.s2 0) ↔ (4 * b.val + 4 ≤ st.s2 0 + 1) := by omega
                    simp [barArrive, Event.bump?, hne, Function.update_self,
                      Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), heq, gridSize]
                  · obtain rfl : j = 0 := Subsingleton.elim j 0
                    rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                    have heq : (4 * b.val + 4 ≤ st.s2 1) ↔ (4 * b.val + 4 ≤ st.s2 1 + 1) := by omega
                    simp [barArrive, Event.bump?, hne, Function.update_self,
                      Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), heq, gridSize]
              k1_bar_order := hinv.k1_bar_order
              k2_bar_order := fun j b hle k' => by
                dsimp only at hle ⊢
                have hle' : 4 * b.val + 6 ≤ st.s2 j := by
                  by_cases hj : j = idx
                  · subst hj; rw [Function.update_self] at hle; omega
                  · rw [Function.update_of_ne hj] at hle; exact hle
                have hk' := hinv.k2_bar_order j b hle' k'
                by_cases hk : k' = idx
                · subst hk; rw [Function.update_self]; omega
                · rw [Function.update_of_ne hk]; exact hk'
              roster_disc := by
                change RosterDiscipline l _; rw [Machine.trace, htrace]
                apply rosterDiscipline_append_one hinv.roster_disc
                intro c hc
                refine ⟨fun b' hb' hbc => ?_, fun _ _ _ _ hw => by simp [barArrive] at hw⟩
                simp [barArrive, Event.bump?] at hb'; subst hb'; subst hbc
                refine ⟨k2Roster rank gridSize, .atomic .cta .release,
                  by simp [l, routingConsumerLaunch, streamRoster, k1Cta, k2Cta, b₀.isLt, gridSize],
                  k2Roster_nodup rank gridSize, rfl,
                  by rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                     · simp [k2Roster, gridSize]
                     · obtain rfl : j = 0 := Subsingleton.elim j 0; simp [k2Roster, gridSize],
                  rfl, Or.inl ?_⟩
                have ha := hinv.k2_arrivals idx b₀; simp [hs] at ha; exact ha }⟩
        · subst hheq hteq
          obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
          have hpend : pending = [] := (fire_pending_of_no_init hf (by intro t; simp [barWait])).trans hinv.pending_nil
          have htrace : (f.history ++ [Occurrence.issued (k2Thread rank gridSize idx)
              (barWait (k2Thread rank gridSize idx) (k2Cta rank gridSize) b₀.val)]).filterMap Occurrence.event? =
              f.trace ++ [(k2Thread rank gridSize idx, (barWait (k2Thread rank gridSize idx) (k2Cta rank gridSize) b₀.val).event)] :=
            trace_append_issued f.history _ _
          have hge2 : 2 ≤ Counter.value l.initialCount f.trace (.phase (k2Cta rank gridSize) b₀.val) := by
            cases hf with | wait _ _ _ _ _ old hread hen => simp [Machine.count?] at hread; subst hread; exact hen
          dsimp only [l, gridSize] at hge2
          have hboth : ∀ k' : Fin 2, 4 * b₀.val + 4 ≤ st.s2 k' := by
            have hc := hinv.k2_bar_count b₀
            intro k'
            rcases Fin.eq_zero_or_eq_succ k' with rfl | ⟨j, rfl⟩
            · by_contra hlt; have : ¬ 4 * b₀.val + 4 ≤ st.s2 0 := hlt; simp [this] at hc; split_ifs at hc <;> omega
            · obtain rfl : j = 0 := Subsingleton.elim j 0
              rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl]
              by_contra hlt; have : ¬ 4 * b₀.val + 4 ≤ st.s2 1 := hlt; simp [this] at hc; split_ifs at hc <;> omega
          refine ⟨⟨st.s1, Function.update st.s2 idx (st.s2 idx + 1), st.sc⟩,
            { s1_le := hinv.s1_le
              s2_le := fun j => by
                dsimp only; by_cases hj : j = idx
                · subst hj; rw [Function.update_self]; omega
                · rw [Function.update_of_ne hj]; exact hinv.s2_le j
              sc_le := hinv.sc_le
              pc_k1 := fun i => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize i idx)]; exact hinv.pc_k1 i
              pc_k2 := fun j => by
                dsimp only; by_cases hj : j = idx
                · subst hj; rw [Function.update_self, Function.update_self]; exact hk [v]
                · have hne : k2Thread rank gridSize j ≠ k2Thread rank gridSize idx := fun h => hj (k2Thread_inj h)
                  rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k2 j
              pc_cons := fun p hp => by dsimp only; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank gridSize p idx).symm]; exact hinv.pc_cons p hp
              pc_other := fun x h0 h1 h2 h3 hc => by
                have hne : x ≠ k2Thread rank gridSize idx := by fin_cases idx <;> assumption
                dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
              pending_nil := hpend, owner_eq := owner_eq_append_issued hinv.owner_eq rfl
              k1_arrivals := fun i b => by
                rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k1_arrivals i b]
                simp [barWait, Event.bump?]
              k2_arrivals := fun j b => by
                rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k2_arrivals j b]
                dsimp only; by_cases hj : j = idx
                · subst hj; have heq : (4 * b.val + 4 ≤ st.s2 j) ↔ (4 * b.val + 4 ≤ st.s2 j + 1) := by omega
                  simp [barWait, Event.bump?, Function.update_self, heq]
                · simp [barWait, Event.bump?, Function.update_of_ne hj]
              k1_bar_count := fun b => by
                rw [Machine.trace, htrace, counter_value_append_one, hinv.k1_bar_count b]
                simp [barWait, Event.bump?]
              k2_bar_count := fun b => by
                rw [Machine.trace, htrace, counter_value_append_one, hinv.k2_bar_count b]
                dsimp only
                rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                · have heq : (4 * b.val + 4 ≤ st.s2 0) ↔ (4 * b.val + 4 ≤ st.s2 0 + 1) := by omega
                  simp [barWait, Event.bump?, Function.update_self, Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), heq]
                · obtain rfl : j = 0 := Subsingleton.elim j 0
                  rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                  have heq : (4 * b.val + 4 ≤ st.s2 1) ↔ (4 * b.val + 4 ≤ st.s2 1 + 1) := by omega
                  simp [barWait, Event.bump?, Function.update_self, Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), heq]
              k1_bar_order := hinv.k1_bar_order
              k2_bar_order := fun j b hle k' => by
                dsimp only at hle ⊢
                by_cases hj : j = idx
                · subst hj; rw [Function.update_self] at hle
                  have hble : b.val ≤ b₀.val := by omega
                  have hk' := hboth k'
                  by_cases hk : k' = j
                  · subst hk; rw [Function.update_self]; omega
                  · rw [Function.update_of_ne hk]; omega
                · rw [Function.update_of_ne hj] at hle
                  have hk' := hinv.k2_bar_order j b hle k'
                  by_cases hk : k' = idx
                  · subst hk; rw [Function.update_self]; omega
                  · rw [Function.update_of_ne hk]; exact hk'
              roster_disc := by
                change RosterDiscipline l _; rw [Machine.trace, htrace]
                apply rosterDiscipline_append_one hinv.roster_disc
                intro c hc
                refine ⟨fun b' hb' => by simp [barWait, Event.bump?] at hb', fun cmp n m members hw hros => ?_⟩
                simp [barWait] at hw; obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
                simp [l, routingConsumerLaunch, streamRoster, k1Cta, k2Cta, b₀.isLt, gridSize] at hros; subst hros
                have ha := hinv.k2_arrivals idx b₀
                have hle4 : 4 * b₀.val + 4 ≤ st.s2 idx := by omega
                simp [hle4] at ha
                refine ⟨?_, rfl, by simp [gridSize, ha], by simp [k2Roster, gridSize, ha]⟩
                rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                · simp [k2Roster, gridSize]
                · obtain rfl : j = 0 := Subsingleton.elim j 0; simp [k2Roster, gridSize] }⟩
        · subst hheq hteq
          obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
          have hpend : pending = [] := (fire_pending_of_no_init hf (by intro t; simp [streamRel, book2, Bookkeeping.release])).trans hinv.pending_nil
          have htrace : (f.history ++ [Occurrence.issued (k2Thread rank gridSize idx)
              (streamRel (book2 B rank gridSize) (k2Thread rank gridSize idx))]).filterMap Occurrence.event? =
              f.trace ++ [(k2Thread rank gridSize idx, (streamRel (book2 B rank gridSize) (k2Thread rank gridSize idx)).event)] :=
            trace_append_issued f.history _ _
          refine ⟨⟨st.s1, Function.update st.s2 idx 20, st.sc⟩,
            { s1_le := hinv.s1_le
              s2_le := fun j => by
                dsimp only; by_cases hj : j = idx
                · subst hj; rw [Function.update_self]; omega
                · rw [Function.update_of_ne hj]; exact hinv.s2_le j
              sc_le := hinv.sc_le
              pc_k1 := fun i => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_k2Thread rank gridSize i idx)]; exact hinv.pc_k1 i
              pc_k2 := fun j => by
                dsimp only; by_cases hj : j = idx
                · subst hj; rw [Function.update_self, Function.update_self]; simpa [hs] using hk [v]
                · have hne : k2Thread rank gridSize j ≠ k2Thread rank gridSize idx := fun h => hj (k2Thread_inj h)
                  rw [Function.update_of_ne hne, Function.update_of_ne hj]; exact hinv.pc_k2 j
              pc_cons := fun p hp => by dsimp only; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank gridSize p idx).symm]; exact hinv.pc_cons p hp
              pc_other := fun x h0 h1 h2 h3 hc => by
                have hne : x ≠ k2Thread rank gridSize idx := by fin_cases idx <;> assumption
                dsimp only; rw [Function.update_of_ne hne]; exact hinv.pc_other x h0 h1 h2 h3 hc
              pending_nil := hpend, owner_eq := owner_eq_append_issued hinv.owner_eq rfl
              k1_arrivals := fun i b => by
                rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k1_arrivals i b]
                simp [streamRel, book2, Bookkeeping.release, Event.bump?]
              k2_arrivals := fun j b => by
                rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k2_arrivals j b]
                dsimp only; by_cases hj : j = idx
                · subst hj; have h1 : 4 * b.val + 4 ≤ 19 := by omega
                  have h2 : 4 * b.val + 4 ≤ 20 := by omega
                  simp [streamRel, book2, Bookkeeping.release, Event.bump?, Function.update_self, hs, h1, h2]
                · simp [streamRel, book2, Bookkeeping.release, Event.bump?, Function.update_of_ne hj]
              k1_bar_count := fun b => by
                rw [Machine.trace, htrace, counter_value_append_one, hinv.k1_bar_count b]
                simp [streamRel, book2, Bookkeeping.release, Event.bump?]
              k2_bar_count := fun b => by
                rw [Machine.trace, htrace, counter_value_append_one, hinv.k2_bar_count b]
                dsimp only
                have h1 : 4 * b.val + 4 ≤ 19 := by omega
                have h2 : 4 * b.val + 4 ≤ 20 := by omega
                rcases Fin.eq_zero_or_eq_succ idx with rfl | ⟨j, rfl⟩
                · simp [streamRel, book2, Bookkeeping.release, Event.bump?, Function.update_self,
                    Function.update_of_ne (by decide : (1 : Fin 2) ≠ 0), hs, h1, h2]
                · obtain rfl : j = 0 := Subsingleton.elim j 0
                  rw [show (0 : Fin 1).succ = (1 : Fin 2) from rfl] at hs ⊢
                  simp [streamRel, book2, Bookkeeping.release, Event.bump?, Function.update_self,
                    Function.update_of_ne (by decide : (0 : Fin 2) ≠ 1), hs, h1, h2]
              k1_bar_order := hinv.k1_bar_order
              k2_bar_order := fun j b hle k' => by
                dsimp only at hle ⊢
                have hle' : 4 * b.val + 6 ≤ st.s2 j := by
                  by_cases hj : j = idx
                  · subst hj; omega
                  · rw [Function.update_of_ne hj] at hle; exact hle
                have hk' := hinv.k2_bar_order j b hle' k'
                by_cases hk : k' = idx
                · subst hk; rw [Function.update_self]; omega
                · rw [Function.update_of_ne hk]; exact hk'
              roster_disc := by
                change RosterDiscipline l _; rw [Machine.trace, htrace]
                apply rosterDiscipline_append_one hinv.roster_disc
                intro c hc
                refine ⟨fun b' hb' hbc => ?_, fun _ _ _ _ hw => by simp [streamRel, book2, Bookkeeping.release] at hw⟩
                simp [streamRel, book2, Bookkeeping.release, Event.bump?] at hb'; subst hb'; subst hbc
                exact absurd hc (by simp [Counter.IsBarrier]) }⟩
      · push Not at ha2
        obtain ⟨p₀, hp₀, rfl⟩ : ∃ p < gridSize, a = gridAgent rank p := by
          by_contra hnc; push Not at hnc
          rw [hinv.pc_other a ha1.1 ha1.2 ha2.1 ha2.2 hnc] at atPC; cases atPC
        have hcur : consCursor B rank gridSize p₀ (st.sc p₀ hp₀) = some (.waiting h t k) :=
          (hinv.pc_cons p₀ hp₀).symm.trans atPC
        have hle3 : st.sc p₀ hp₀ ≤ 3 := hinv.sc_le p₀ hp₀
        have hs1 : st.sc p₀ hp₀ = 1 := by
          interval_cases hval : st.sc p₀ hp₀ <;> simp [consCursor] at hcur; rfl
        simp only [hs1, consCursor, Option.some.injEq, Cursor.waiting.injEq] at hcur
        obtain ⟨rfl, rfl, rfl⟩ := hcur
        obtain ⟨mem, pending, v, hf, rfl, rfl⟩ := fireGroup_singleton_inv events
        have hpend : pending = [] :=
          (fire_pending_of_no_init hf (by intro t; simp [streamAcq, book2, Bookkeeping.acquire])).trans hinv.pending_nil
        have htrace : (f.history ++ [Occurrence.issued (gridAgent rank p₀)
            (streamAcq (book2 B rank gridSize) (gridAgent rank p₀))]).filterMap Occurrence.event? =
            f.trace ++ [(gridAgent rank p₀, (streamAcq (book2 B rank gridSize) (gridAgent rank p₀)).event)] :=
          trace_append_issued f.history _ _
        refine ⟨⟨st.s1, st.s2, fun p hp => if p = p₀ then 2 else st.sc p hp⟩,
          { s1_le := hinv.s1_le, s2_le := hinv.s2_le
            sc_le := fun p hp => by dsimp only; split_ifs <;> [omega; exact hinv.sc_le p hp]
            pc_k1 := fun i => by dsimp only; rw [Function.update_of_ne (k1Thread_ne_gridAgent rank gridSize p₀ i)]; exact hinv.pc_k1 i
            pc_k2 := fun i => by dsimp only; rw [Function.update_of_ne (k2Thread_ne_gridAgent rank gridSize p₀ i)]; exact hinv.pc_k2 i
            pc_cons := fun p hp => by
              dsimp only; by_cases hpp : p = p₀
              · subst hpp; rw [Function.update_self, if_pos rfl]; rfl
              · have hga : gridAgent rank p ≠ gridAgent rank p₀ := fun h => hpp (gridAgent_injective rank h)
                rw [Function.update_of_ne hga, if_neg hpp]; exact hinv.pc_cons p hp
            pc_other := fun x h0 h1 h2 h3 hc => by dsimp only; rw [Function.update_of_ne (hc p₀ hp₀)]; exact hinv.pc_other x h0 h1 h2 h3 hc
            pending_nil := hpend, owner_eq := owner_eq_append_issued hinv.owner_eq rfl
            k1_arrivals := fun i b => by
              rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k1_arrivals i b]
              simp [streamAcq, book2, Bookkeeping.acquire, Event.bump?]
            k2_arrivals := fun i b => by
              rw [Machine.trace, htrace, trace_arrivals_append_one, hinv.k2_arrivals i b]
              simp [streamAcq, book2, Bookkeeping.acquire, Event.bump?]
            k1_bar_count := fun b => by
              rw [Machine.trace, htrace, counter_value_append_one, hinv.k1_bar_count b]
              simp [streamAcq, book2, Bookkeeping.acquire, Event.bump?]
            k2_bar_count := fun b => by
              rw [Machine.trace, htrace, counter_value_append_one, hinv.k2_bar_count b]
              simp [streamAcq, book2, Bookkeeping.acquire, Event.bump?]
            k1_bar_order := hinv.k1_bar_order, k2_bar_order := hinv.k2_bar_order
            roster_disc := by
              change RosterDiscipline l _; rw [Machine.trace, htrace]
              apply rosterDiscipline_append_one hinv.roster_disc
              intro c hc
              refine ⟨fun b' hb' => by simp [streamAcq, book2, Bookkeeping.acquire, Event.bump?] at hb',
                fun _ _ _ _ hw => by simp [streamAcq, book2, Bookkeeping.acquire] at hw; obtain ⟨rfl, _⟩ := hw; exact absurd hc (by simp [Counter.IsBarrier])⟩ }⟩

theorem pcInv_run (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (s : DistState) {sched : Schedule} {f : Config StreamPC}
    (hrun : Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w)
      ((routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w).initial s)
      sched f) :
    PCInv B rank (cfg.numBlockM * ((N + BN - 1) / BN))
      (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) f := by
  have go : ∀ {c₁ c₂ : Config StreamPC} {cs : Schedule},
      Run (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) c₁ cs c₂ →
      PCInv B rank (cfg.numBlockM * ((N + BN - 1) / BN))
        (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) c₁ →
      PCInv B rank (cfg.numBlockM * ((N + BN - 1) / BN))
        (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
          swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) c₂ := by
    intro c₁ c₂ cs hr
    induction hr with
    | nil => exact id
    | cons hst _ ih =>
      rintro ⟨st, hi⟩
      exact ih (pcInv_step cfg K bk B BN G N sam sak sbe sbk sbn scm scn
        swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w hi hst)
  exact go hrun ⟨_, pcInv_init cfg K bk B BN G N sam sak sbe sbk sbn scm scn
    swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w s⟩

/-- Unconditional `SoundLaunch` for the unified three-kernel stream-ordered launch
`routingConsumerLaunch` (zero trust assumptions!). -/
theorem routingConsumerLaunch_sound
    (cfg : RoutingConfig) (K bk : Nat) (B : StreamBuffers)
    (BN G N sam sak sbe sbk sbn scm scn swizRank localTpSize ntilesNextPow2 : Nat)
    (schedHist schedScatter : List (Fin cfg.M)) (schedSwizNat : List Nat)
    (rank : Rank) (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (routingConsumerLaunch cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w) where
  localNext a pc σ τ _ _ := by
    dsimp only [routingConsumerLaunch]
    split_ifs <;> try rfl
    cases a <;> dsimp only <;> (try split_ifs) <;> rfl
  footprints a pc := by
    dsimp only [routingConsumerLaunch]
    split_ifs
    · cases pc with
      | k1Phase1 => exact k1Phase1Seg_sound ..
      | k1Phase3 => exact k1Phase3Seg_sound ..
      | k1Phase5 => exact k1Phase5Seg_sound ..
      | _ => exact noopSeg_footprintSound _
    · cases pc with
      | k1Phase2 => exact k1Phase2Seg_sound ..
      | k1Phase4 => exact k1Phase4Seg_sound ..
      | _ => exact noopSeg_footprintSound _
    · cases pc with
      | k2Phase1 => exact k2Phase1Seg_sound ..
      | k2Phase3 => exact k2Phase3Seg_sound ..
      | k2Phase5 => exact k2Phase5Seg_sound ..
      | _ => exact noopSeg_footprintSound _
    · cases pc with
      | k2Phase2 => exact k2Phase2Seg_sound ..
      | k2Phase4 => exact k2Phase4Seg_sound ..
      | _ => exact noopSeg_footprintSound _
    · cases a with
      | cta c =>
        dsimp only
        split_ifs
        · cases pc with
          | consBody => exact Segment.ofStmts_footprintSound c _
          | _ => exact noopSeg_footprintSound _
        · exact noopSeg_footprintSound _
      | _ => exact noopSeg_footprintSound _
  pidLength a c hstart hcta := by
    dsimp only [routingConsumerLaunch] at hstart ⊢
    split_ifs at hstart with h1 h2
    · rcases h1 with rfl | rfl <;> (simp [k1Thread, k1Cta, Agent.cta?] at hcta; subst hcta; rfl)
    · rcases h2 with rfl | rfl <;> (simp [k2Thread, k2Cta, Agent.cta?] at hcta; subst hcta; rfl)
    · cases a with
      | cta c' =>
        simp [Agent.cta?] at hcta; subst hcta
        dsimp only at hstart
        split_ifs at hstart with hc
        · obtain ⟨_, p, _, hpid⟩ := hc; simp [hpid]
        · simp at hstart
      | _ => simp at hstart
  groups a pc s h t k hnext := by
    dsimp only [routingConsumerLaunch] at hnext
    have hwin : ∀ x : Agent, x.within x := fun x => by cases x <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
    split_ifs at hnext with h1 h2 h3 h4
    · subst h1; cases pc <;> simp [k1Next] at hnext <;>
        (obtain ⟨rfl, rfl, _⟩ := hnext; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact hwin _⟩)
    · subst h2; cases pc <;> simp [k1Next] at hnext <;>
        (obtain ⟨rfl, rfl, _⟩ := hnext; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact hwin _⟩)
    · subst h3; cases pc <;> simp [k2Next] at hnext <;>
        (obtain ⟨rfl, rfl, _⟩ := hnext; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact hwin _⟩)
    · subst h4; cases pc <;> simp [k2Next] at hnext <;>
        (obtain ⟨rfl, rfl, _⟩ := hnext; exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact hwin _⟩)
    · cases a with
      | cta c =>
        dsimp only at hnext
        split_ifs at hnext
        · cases pc <;> simp [consNext] at hnext
          obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact hwin _⟩
      | _ => simp at hnext
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    obtain ⟨_, hinv⟩ := pcInv_run cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w s hrun
    have hox := hinv.owner_eq x hx a hpx
    have hoy := hinv.owner_eq y hy a hpy
    rw [hox, hoy]; left; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  uniqueThreadPath s sched f hrun x hx y hy c g t hox hoy a b hpx hpy := by
    obtain ⟨_, hinv⟩ := pcInv_run cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w s hrun
    have ea := hinv.owner_eq x hx a hpx
    have eb := hinv.owner_eq y hy b hpy
    exact ea.symm.trans (hox.trans (hoy.symm.trans eb))
  rosters s sched f hrun := by
    obtain ⟨_, hinv⟩ := pcInv_run cfg K bk B BN G N sam sak sbe sbk sbn scm scn
      swizRank localTpSize ntilesNextPow2 schedHist schedScatter schedSwizNat rank symm reach w s hrun
    exact hinv.roster_disc

#axiomsClean routingConsumerLaunch_sound

/--
info: Trust assumptions used by routingConsumerLaunch_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions routingConsumerLaunch_sound

end VeriTile.Bench.MoeAGGroupGemm.StreamHandoff
