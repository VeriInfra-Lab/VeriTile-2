import VeriTile.Equiv.ChunkedMulti
import bench.dist.tutorials.T07.Proofs.AllSchedules
import bench.dist.tutorials.T07.Correct
import bench.equiv.ag_gemm_overlap.Equiv
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1575). Interface-level link from the Tutorial 07 front-end data, wait, and
output definitions to `VeriTile.Equiv.ChunkedMulti.MultiLayout.overlap`.

For any host-accepted T07 `GlobalShape`, destination rank `dst : Fin g.w`, consumer CTA
`pid : Fin g.activeCtas`, and wait comparison `cmp ∈ {.eq, .ge}`:
1. **What is genuinely linked to T07:**
   - the compiled consumer wait event (`t07ReceiverLayout_wait_eq_frontend`, `rfl` against
     `(g.shape dst).waitEvent src` for `cmp = .eq`, and `.ge g.value` `.shmem .acquire`);
   - the payload addresses, payload values, and `.shmem .release` completion bump of
     `g.copyTransfer` (`t07ReceiverLayout_publish_eq_copyTransfer`, which do not depend on the
     hop's source rank);
   - `gemmSum`, shared with `T07.GemmSegment`, computing signed S7.1 `allGatherGemm`
     (`T07.Correct.expectedC_eq_allGatherGemm`);
   - output agreement with every complete run of the real `g.t07Launch canonicalWriter`
     (`t07_chunked_agrees_with_t07Launch`, under `RelayStreamOrder`).
2. **Scope and modelling limits (not a statement about `g.t07Launch`'s own programs):**
   - **Producers:** every remote shard `src ≠ dst` is modelled as a non-waiting producer at
     `t07ProducerCta dst src = ⟨src, [dst, 1]⟩ = g.intraAgent src dst`. In `g.t07Launch`,
     `classifyAgent` starts `intraAgent` only for same-node pairs (`src / g.l = dst / g.l`);
     cross-node shards follow `writerPath` via `k18Agent` (`.directK18`) or `relayPutAgent`
     (`.relayed`). In the 4-rank `multiNodeShape` witness (`dst = 0`), 2 of the 3 modelled
     producers are agents that `g.t07Launch` never starts.
   - **Launch:** `Safe`, `Completes`, and `DistEquiv` hold for this module's own
     `q.launch (g.t07Launch canonicalWriter) …`, which borrows only the environment fields
     (`symm`, `reach`, `gridRank`, `roster`, `cells`) from `g.t07Launch` and runs generic
     publishers plus the eager/delayed consumer—not K17, K18, or relay programs.
   - **Receiver:** a single receiver CTA (`g.k17Agent dst pid`) computes all remote-shard rows,
     rather than K17's persistent tile split across CTAs.
3. Also proves negative controls (dropped `.shmem` wait → `DataRace` + stale `3575 ≠ 66` +
   `¬ DistEquiv`; `waitVal = 0`, flag aliasing, and mismatched sync modes → `¬ Valid`). -/

namespace VeriTile.Bench.Equiv.AgGemmOverlap.T07ChunkedLink
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Equiv VeriTile.Equiv.ChunkedMulti
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T07.AllSchedules.GlobalShape
open VeriTile.Bench.Equiv.AgGemmOverlap
open VeriTile.Bench.Equiv.AgGemmOverlap.Examples

noncomputable section

/-! ### Section 1: T07-linked `MultiLayout` construction -/

/-- Extract the real value stored in an FP16 `MemCell` (defaulting to `0` if untagged/none). -/
def cellToReal (c : MemCell) : ℝ :=
  match c.readAs .fp16 with
  | some (some x) => x
  | _ => 0

theorem cellToReal_fp16 (x : ℝ) : cellToReal (MemCell.of .fp16 (some x)) = x := by
  simp [cellToReal, MemCell.of, MemCell.readAs]

/-- All remote source ranks `src ≠ dst` in rank order (the local shard `src = dst` is
already initialized in `GlobalShape.InitData`). -/
def remoteRanks (g : GlobalShape) (dst : Fin g.w) : List (Fin g.w) :=
  (List.finRange g.w).filter (· ≠ dst)

theorem mem_remoteRanks {g : GlobalShape} {dst src : Fin g.w} :
    src ∈ remoteRanks g dst ↔ src ≠ dst := by
  simp [remoteRanks]

theorem remoteRanks_nodup (g : GlobalShape) (dst : Fin g.w) : (remoteRanks g dst).Nodup :=
  (List.nodup_finRange g.w).filter _

/-- Producer CTA for remote shard `src` targeting rank `dst` (exact CTA of `g.intraAgent src dst`). -/
def t07ProducerCta {g : GlobalShape} (dst src : Fin g.w) : Cta := ⟨src.val, [dst.val, 1]⟩

/-- Consumer CTA on rank `dst` with program ID `pid` (exact CTA of `g.k17Agent dst pid`). -/
def t07ReceiverCta {g : GlobalShape} (dst : Fin g.w) (pid : Fin g.activeCtas) : Cta :=
  ⟨dst.val, [pid.val, 2]⟩

/-- All local `B` operand cells on rank `dst` in row-major `[N, K]` offset order. -/
def t07BCells (g : GlobalShape) (dst : Fin g.w) : List Addr :=
  (List.range (g.N * g.K)).map fun off => ⟨.global dst.val, "B", off⟩

/-- Output `C` cells on rank `dst` for rows belonging to source shard `src` (`rows × N`). -/
def t07ShardOutputs (g : GlobalShape) (dst src : Fin g.w) : List Addr :=
  (List.range (g.rows * g.N)).map fun off =>
    g.cCell dst.val (src.val * g.rows + off / g.N) (off % g.N)

/-- Exact payload `(Addr × MemCell)` list for remote shard `src` on rank `dst`, pairing
T07's `g.sliceCells dst src` with `g.slicePayload aIn src`. -/
def t07ShardPayload (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ) (dst src : Fin g.w) :
    List (Addr × MemCell) :=
  (g.sliceCells dst.val src.val).zip (g.slicePayload aIn src.val)

/-- Unsigned (#1575). One remote shard chunk for destination rank `dst` and producer rank
`src`: publishes `g.sliceCells dst src`, sets `g.readyCell dst src` to `g.value` with
`.shmem .release`, waits with `cmp g.value (.shmem .acquire)`, and computes the exact T07
FP16 `gemmSum` tile for shard `src`'s `g.rows × g.N` output cells from memory. -/
def t07ShardChunk (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ) (dst src : Fin g.w) (cmp : Cmp) :
    MultiChunk where
  publisher := t07ProducerCta dst src
  flag := g.readyCell dst.val src.val
  waitCmp := cmp
  waitVal := g.value
  releaseMode := .shmem .release
  acquireMode := .shmem .acquire
  payload := t07ShardPayload g aIn dst src
  inputs := t07BCells g dst
  outputs := t07ShardOutputs g dst src
  value := fun payload ins _ i =>
    let r := i.val / g.N
    let col := i.val % g.N
    MemCell.of .fp16 (some (gemmSum
      (fun k => cellToReal (payload.getD (r * g.K + k) (MemCell.of .fp16 none)))
      (fun k => cellToReal (ins.getD (col * g.K + k) (MemCell.of .fp16 none)))
      g.K))

/-- Unsigned (#1575). Multi-producer T07 receiver layout for destination rank `dst` and
consumer CTA `pid`, with `g.w - 1` concurrent remote producer CTAs (`src ≠ dst`). -/
def t07ReceiverLayout (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) : MultiLayout where
  producers := (remoteRanks g dst).map (t07ProducerCta dst)
  receiver := t07ReceiverCta dst pid
  chunks := (remoteRanks g dst).map (t07ShardChunk g aIn dst · cmp)

/-- Observation of all remote-shard output cells of `C[dst]` (every `src ≠ dst`,
`r < g.rows`, `col < g.N`). -/
def observeRemoteC (g : GlobalShape) (dst : Fin g.w) (m : Addr → MemCell) :
    (src : Fin g.w) → src ≠ dst → Fin g.rows → Fin g.N → MemCell :=
  fun src _ r col => m (g.cCell dst.val (src.val * g.rows + r.val) col.val)

/-- Signed S7.1 `allGatherGemm` observation on all remote-shard rows of `C[dst]`. -/
def specRemoteC (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) (dst : Fin g.w) :
    (src : Fin g.w) → src ≠ dst → Fin g.rows → Fin g.N → MemCell :=
  fun src _ r col =>
    specObserveC g aIn bIn dst
      ⟨src.val * g.rows + r.val, by
        have h1 : (src.val + 1) * g.rows ≤ g.w * g.rows := Nat.mul_le_mul_right g.rows src.isLt
        rw [Nat.add_mul, one_mul] at h1
        unfold GlobalShape.M; omega⟩
      col

/-! ### Section 2: Direct bridge to T07's compiled front end -/

theorem t07ShardPayload_fst (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ) (dst src : Fin g.w) :
    (t07ShardPayload g aIn dst src).map Prod.fst = g.sliceCells dst.val src.val := by
  unfold t07ShardPayload
  apply List.map_fst_zip
  simp [GlobalShape.sliceCells, GlobalShape.slicePayload]

theorem t07ShardPayload_snd (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ) (dst src : Fin g.w) :
    (t07ShardPayload g aIn dst src).map Prod.snd = g.slicePayload aIn src.val := by
  unfold t07ShardPayload
  apply List.map_snd_zip
  simp [GlobalShape.sliceCells, GlobalShape.slicePayload]

/-- Unsigned (#1575). Agent-identifier bridge: the receiver CTA is `g.k17Agent dst pid` and
each modelled remote producer uses the `g.intraAgent src dst` identifier (note: `g.t07Launch`
starts `intraAgent` only for same-node pairs `src / g.l = dst / g.l`, routing cross-node shards
through `k18Agent` / `relayPutAgent`). -/
theorem t07ReceiverLayout_agents_eq_t07 (g : GlobalShape) (dst src : Fin g.w)
    (pid : Fin g.activeCtas) :
    Agent.cta (t07ReceiverCta dst pid) = g.k17Agent dst pid ∧
    Agent.cta (t07ProducerCta dst src) = g.intraAgent src dst :=
  ⟨rfl, rfl⟩

/-- Unsigned (#1575). Front-end wait-event bridge: for `cmp = .eq`, `awaitChunk` emits the
EXACT `.shmem .acquire` wait event `(g.shape dst).waitEvent src.val` lowered from the quoted
`repairedConsumer` body (`PersistentTurns.prepare_start` / `prepare_next_wait`). For
`cmp = .ge`, it emits the exact `.ge` threshold wait on the same flag, `g.value`, and mode. -/
theorem t07ReceiverLayout_wait_eq_frontend (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (before : List MultiChunk) :
    (awaitChunk (t07ShardChunk g aIn dst src .eq) before).issue =
      some ((g.shape dst).waitEvent src.val, .noValue) ∧
    (awaitChunk (t07ShardChunk g aIn dst src .ge) before).issue =
      some (.wait (.word (g.readyCell dst.val src.val)) .ge g.value (.shmem .acquire), .noValue) :=
  ⟨rfl, rfl⟩

/-- Unsigned (#1575). Front-end producer bridge: each shard chunk's payload addresses, payload
cells, and `.shmem .release` completion bump match T07's `g.copyTransfer src src dst` and
`g.slicePayload aIn src`. -/
theorem t07ReceiverLayout_publish_eq_copyTransfer (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (cmp : Cmp) :
    let c := t07ShardChunk g aIn dst src cmp
    c.payload.map Prod.fst = (g.copyTransfer src.val src.val dst.val).dst ∧
    c.payload.map Prod.snd = g.slicePayload aIn src.val ∧
    some (⟨.word c.flag, .set, c.waitVal, c.releaseMode⟩ : Bump) =
      (g.copyTransfer src.val src.val dst.val).completion :=
  ⟨t07ShardPayload_fst g aIn dst src, t07ShardPayload_snd g aIn dst src, rfl⟩

/-! ### Section 3: Layout validity (`MultiLayout.Valid`) -/

private theorem t07ProducerCta_inj {g : GlobalShape} (dst : Fin g.w) :
    Function.Injective (t07ProducerCta (g := g) dst) := by
  intro s1 s2 h
  exact Fin.ext (congrArg Cta.rank h)

private theorem sliceCells_nodup (g : GlobalShape) (r src : Nat) : (g.sliceCells r src).Nodup := by
  unfold GlobalShape.sliceCells
  refine List.Nodup.map ?_ List.nodup_range
  intro a b h
  have hoff := congrArg Addr.offset h
  dsimp only at hoff
  omega

private theorem t07ShardOutputs_nodup (g : GlobalShape) (dst src : Fin g.w) :
    (t07ShardOutputs g dst src).Nodup := by
  unfold t07ShardOutputs
  refine List.Nodup.map ?_ List.nodup_range
  intro a b h
  have hoff := congrArg Addr.offset h
  simp only [GlobalShape.cCell] at hoff
  have ha := Nat.div_add_mod a g.N
  have hb := Nat.div_add_mod b g.N
  have h1 : (src.val * g.rows + a / g.N) * g.N + a % g.N =
      src.val * g.rows * g.N + (g.N * (a / g.N) + a % g.N) := by ring
  have h2 : (src.val * g.rows + b / g.N) * g.N + b % g.N =
      src.val * g.rows * g.N + (g.N * (b / g.N) + b % g.N) := by ring
  rw [h1, h2, ha, hb] at hoff
  omega

private theorem t07ShardOutputs_disjoint {g : GlobalShape} {dst s1 s2 : Fin g.w} (hne : s1 ≠ s2)
    {p : Addr} (h1 : p ∈ t07ShardOutputs g dst s1) (h2 : p ∈ t07ShardOutputs g dst s2) : False := by
  unfold t07ShardOutputs at h1 h2
  obtain ⟨a, ha, rfl⟩ := List.mem_map.mp h1
  obtain ⟨b, hb, hEq⟩ := List.mem_map.mp h2
  rw [List.mem_range] at ha hb
  have hoff := congrArg Addr.offset hEq
  simp only [GlobalShape.cCell] at hoff
  have ha_mod : a % g.N < g.N := Nat.mod_lt a g.posN
  have hb_mod : b % g.N < g.N := Nat.mod_lt b g.posN
  have ha_div : a / g.N < g.rows := (Nat.div_lt_iff_lt_mul g.posN).mpr ha
  have hb_div : b / g.N < g.rows := (Nat.div_lt_iff_lt_mul g.posN).mpr hb
  have hrow : s1.val * g.rows + a / g.N = s2.val * g.rows + b / g.N := by
    have hq1 : ((s1.val * g.rows + a / g.N) * g.N + a % g.N) / g.N = s1.val * g.rows + a / g.N := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt ha_mod, Nat.zero_add]
    have hq2 : ((s2.val * g.rows + b / g.N) * g.N + b % g.N) / g.N = s2.val * g.rows + b / g.N := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hb_mod, Nat.zero_add]
    rw [← hq1, ← hq2, hoff]
  have hs : s1.val = s2.val := by
    have hq1 : (s1.val * g.rows + a / g.N) / g.rows = s1.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posRows, Nat.div_eq_of_lt ha_div, Nat.zero_add]
    have hq2 : (s2.val * g.rows + b / g.N) / g.rows = s2.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posRows, Nat.div_eq_of_lt hb_div, Nat.zero_add]
    rw [← hq1, hrow, hq2]
  exact hne (Fin.ext hs)

private theorem t07Chunk_words_nodup (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (cmp : Cmp) :
    ((t07ShardChunk g aIn dst src cmp).flag ::
      (t07ShardChunk g aIn dst src cmp).payload.map Prod.fst).Nodup := by
  simp only [t07ShardChunk, t07ShardPayload_fst, List.nodup_cons]
  refine ⟨?_, sliceCells_nodup g dst.val src.val⟩
  intro hmem
  have hreg := (g.sliceCells_mem_iff dst.val src.val (g.readyCell dst.val src.val)).mp hmem
  exact (by decide : ("ready" : RegionName) ≠ "A") hreg.2.1

private theorem t07Chunk_words_disjoint (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (cmp : Cmp) {s1 s2 : Fin g.w} (hne : s1 ≠ s2) :
    List.Disjoint
      ((t07ShardChunk g aIn dst s1 cmp).flag :: (t07ShardChunk g aIn dst s1 cmp).payload.map Prod.fst)
      ((t07ShardChunk g aIn dst s2 cmp).flag :: (t07ShardChunk g aIn dst s2 cmp).payload.map Prod.fst) := by
  intro p h1 h2
  simp only [t07ShardChunk, t07ShardPayload_fst, List.mem_cons] at h1 h2
  rcases h1 with rfl | h1 <;> rcases h2 with h2 | h2
  · exact hne (Fin.ext (congrArg Addr.offset h2))
  · have hreg := (g.sliceCells_mem_iff dst.val s2.val _).mp h2
    exact (by decide : ("ready" : RegionName) ≠ "A") hreg.2.1
  · have hreg := (g.sliceCells_mem_iff dst.val s1.val _).mp h1
    have hreg' : ("A" : RegionName) = "ready" := by
      have hr := hreg.2.1; rw [h2] at hr; exact hr.symm
    exact (by decide : ("A" : RegionName) ≠ "ready") hreg'
  · exact g.sliceCells_disjoint (Or.inr (fun h => hne (Fin.ext h))) h1 h2

/-- Unsigned (#1575). `t07ReceiverLayout` satisfies `MultiLayout.Valid` under ANY ambient
launch environment `env` with canonical writes, symmetric `"A"`/`"ready"` heaps, and 2D grid
ranks — regardless of whether `env.reach` is `.global` or `.ownRank`! -/
theorem t07ReceiverLayout_valid {P : Type} (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge)
    (env : Launch P)
    (hcanon : env.cells.put = DistState.putCell)
    (hsymmA : env.symm "A" = Bool.true) (hsymmR : env.symm "ready" = Bool.true)
    (hgrid : ∀ r, env.gridRank r = 2) :
    (t07ReceiverLayout g aIn dst pid cmp).Valid env init where
  canonicalWrites := hcanon
  producersNodup := (remoteRanks_nodup g dst).map (t07ProducerCta_inj dst)
  different := by
    intro hmem
    simp only [t07ReceiverLayout, List.mem_map] at hmem
    obtain ⟨src, hsrc, heq⟩ := hmem
    have hrank := congrArg Cta.rank heq
    exact (mem_remoteRanks.mp hsrc) (Fin.ext hrank)
  chunkPublisher := by
    intro c hc
    simp only [t07ReceiverLayout, List.mem_map] at hc ⊢
    obtain ⟨src, hsrc, rfl⟩ := hc
    exact ⟨src, hsrc, rfl⟩
  dims := by
    constructor
    · intro p hp
      simp only [t07ReceiverLayout, List.mem_map] at hp
      obtain ⟨src, -, rfl⟩ := hp
      simp [t07ProducerCta, hgrid]
    · simp [t07ReceiverLayout, t07ReceiverCta, hgrid]
  waitCondition := by
    intro c hc
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨src, -, rfl⟩ := hc
    exact ⟨hcmp, g.valPos⟩
  modeAtomic := by
    intro c hc
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨src, -, rfl⟩ := hc
    trivial
  modePairs := by
    intro c hc pv hpv
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨src, -, rfl⟩ := hc
    have hmem : pv.1 ∈ g.sliceCells dst.val src.val := by
      have hm := List.mem_map_of_mem (f := Prod.fst) hpv
      rwa [show (t07ShardChunk g aIn dst src cmp).payload.map Prod.fst = g.sliceCells dst.val src.val
        from t07ShardPayload_fst g aIn dst src] at hm
    have hsp := (g.sliceCells_mem_iff dst.val src.val pv.1).mp hmem
    exact ⟨rfl, rfl, Or.inr hsp.1⟩
  fresh := by
    simp only [t07ReceiverLayout, List.flatMap_map, List.nodup_flatMap]
    refine ⟨fun src _ => t07Chunk_words_nodup g aIn dst src cmp, ?_⟩
    exact (remoteRanks_nodup g dst).imp fun {s1 s2} hne => t07Chunk_words_disjoint g aIn dst cmp hne
  separate := by
    intro c hc p hp hpub
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨src, -, rfl⟩ := hc
    simp only [t07ReceiverLayout, List.mem_flatMap, List.mem_map] at hpub
    obtain ⟨d, ⟨s', -, rfl⟩, hdw⟩ := hpub
    have hpReg : p.region = "C" ∨ p.region = "B" := by
      simp only [t07ShardChunk, List.mem_append] at hp
      rcases hp with ho | hi
      · unfold t07ShardOutputs at ho
        obtain ⟨off, -, rfl⟩ := List.mem_map.mp ho
        exact .inl rfl
      · unfold t07BCells at hi
        obtain ⟨off, -, rfl⟩ := List.mem_map.mp hi
        exact .inr rfl
    have hdwReg : p.region = "ready" ∨ p.region = "A" := by
      simp only [t07ShardChunk, t07ShardPayload_fst, List.mem_cons] at hdw
      rcases hdw with rfl | hslice
      · exact .inl rfl
      · exact .inr ((g.sliceCells_mem_iff dst.val s'.val p).mp hslice).2.1
    rcases hpReg with hC | hB <;> rcases hdwReg with hR | hA
    · exact (by decide : ("C" : RegionName) ≠ "ready") (hC.symm.trans hR)
    · exact (by decide : ("C" : RegionName) ≠ "A") (hC.symm.trans hA)
    · exact (by decide : ("B" : RegionName) ≠ "ready") (hB.symm.trans hR)
    · exact (by decide : ("B" : RegionName) ≠ "A") (hB.symm.trans hA)
  outputVisible := by
    intro c hc p hp
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨src, -, rfl⟩ := hc
    simp only [t07ShardChunk, t07ShardOutputs, List.mem_map] at hp
    obtain ⟨off, -, rfl⟩ := hp
    exact (ViewName.visible_iff_accessible _ _).mpr trivial
  initial := by
    intro c hc
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨src, hsrc, rfl⟩ := hc
    have hne : src ≠ dst := mem_remoteRanks.mp hsrc
    simpa [t07ShardChunk, hne] using hinit.readyInit dst src
  shared := by
    intro c hc p hp
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨src, -, rfl⟩ := hc
    simp only [t07ShardChunk, t07ShardPayload_fst, List.mem_cons] at hp
    rcases hp with rfl | hslice
    · refine ⟨⟨dst.val, rfl⟩, ?_, ?_⟩
      · exact ⟨trivial, Or.inr (by simp [GlobalShape.readyCell, hsymmR])⟩
      · exact ⟨trivial, Or.inl rfl⟩
    · have hm := (g.sliceCells_mem_iff dst.val src.val p).mp hslice
      cases p with | mk sp reg off =>
      dsimp only at hm
      obtain ⟨rfl, rfl, _, _⟩ := hm
      refine ⟨⟨dst.val, rfl⟩, ?_, ?_⟩
      · exact ⟨trivial, Or.inr hsymmA⟩
      · exact ⟨trivial, Or.inl rfl⟩
  localCells := by
    intro c hc p hp
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨src, -, rfl⟩ := hc
    simp only [t07ShardChunk, List.mem_append] at hp
    rcases hp with hi | ho
    · unfold t07BCells at hi
      obtain ⟨off, -, rfl⟩ := List.mem_map.mp hi
      exact ⟨trivial, Or.inl rfl⟩
    · unfold t07ShardOutputs at ho
      obtain ⟨off, -, rfl⟩ := List.mem_map.mp ho
      exact ⟨trivial, Or.inl rfl⟩

/-- Unsigned (#1575). `t07ReceiverLayout` is valid using the launch environment
(`symm`, `reach`, `gridRank`, `roster`, `cells`) of `g.t07Launch canonicalWriter` (the resulting
`q.launch` runs generic publishers and the eager/delayed consumer, not K17/K18/relay). -/
theorem t07ReceiverLayout_valid_t07Launch (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    (t07ReceiverLayout g aIn dst pid cmp).Valid (g.t07Launch canonicalWriter) init :=
  t07ReceiverLayout_valid g aIn bIn hinit dst pid cmp hcmp (g.t07Launch canonicalWriter)
    rfl rfl rfl (fun _ => rfl)

/-! ### Section 4: Exact symbolic evaluation to signed S7.1 `allGatherGemm` -/

private theorem shardPayload_getElem (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) {r k : Nat} (hr : r < g.rows) (hk : k < g.K) :
    let off := r * g.K + k
    have hoff : off < (t07ShardPayload g aIn dst src).length := by
      have hlen : (t07ShardPayload g aIn dst src).length = g.sliceSize := by
        simp [t07ShardPayload, GlobalShape.sliceCells, GlobalShape.slicePayload]
      rw [hlen]; unfold GlobalShape.sliceSize
      have hle : (r + 1) * g.K ≤ g.rows * g.K := Nat.mul_le_mul_right g.K hr
      rw [Nat.add_mul, one_mul] at hle; omega
    (t07ShardPayload g aIn dst src)[off]'hoff =
      (g.aCell dst.val (src.val * g.rows + r) k, MemCell.of .fp16 (some (aIn src.val r k))) := by
  intro off hoff
  have hoffS : off < g.sliceSize := by
    unfold GlobalShape.sliceSize
    have hle : (r + 1) * g.K ≤ g.rows * g.K := Nat.mul_le_mul_right g.K hr
    rw [Nat.add_mul, one_mul] at hle; omega
  have hdiv : off / g.K = r := by
    change (r * g.K + k) / g.K = r
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
  have hmod : off % g.K = k := by
    change (r * g.K + k) % g.K = k
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hk]
  have hmul : (src.val * g.rows + r) * g.K + k = src.val * g.sliceSize + off := by
    unfold GlobalShape.sliceSize
    change (src.val * g.rows + r) * g.K + k = src.val * (g.rows * g.K) + (r * g.K + k)
    ring
  simp only [t07ShardPayload, List.getElem_zip, GlobalShape.sliceCells, GlobalShape.slicePayload,
    List.getElem_map, List.getElem_range, hdiv, hmod, GlobalShape.aCell, hmul]

private theorem list_getD_eq_getElem {α : Type} {l : List α} {i : Nat} {d : α}
    (h : i < l.length) : l.getD i d = l[i] := by
  simp [List.getD, List.getElem?_eq_getElem h]

private theorem applyAll_chunk_value (cs : List MultiChunk) (t : DistState)
    {c : MultiChunk} (hc : c ∈ cs) (hnd : c.outputs.Nodup)
    (hdisj : ∀ d ∈ cs, d ≠ c → ∀ p ∈ c.outputs, p ∉ d.outputs)
    (hself : ∀ d ∈ cs, ∀ p ∈ c.payload.map Prod.fst ++ c.inputs, p ∉ d.outputs)
    (hnoDupC : cs.Nodup)
    (i : Fin c.outputs.length) :
    (applyAll cs t).cell c.outputs[i] =
      c.value (c.payload.map (fun pv => t.cell pv.1)) (c.inputs.map t.cell)
        (c.outputs.map t.cell) i := by
  induction cs generalizing t with
  | nil => cases hc
  | cons d ds ih =>
    simp only [List.nodup_cons] at hnoDupC
    simp only [applyAll, List.foldl_cons]
    rcases List.mem_cons.mp hc with rfl | hmem
    · have hnotDs : c.outputs[i] ∉ ds.flatMap MultiChunk.outputs := by
        intro hm
        obtain ⟨d', hd', ho⟩ := List.mem_flatMap.mp hm
        have hne : d' ≠ c := fun h => hnoDupC.1 (h ▸ hd')
        exact hdisj d' (List.mem_cons_of_mem _ hd') hne c.outputs[i] (List.getElem_mem _) ho
      change (applyAll ds (applyCanonical c t)).cell c.outputs[i] = _
      rw [applyAll_frame ds hnotDs, applyCanonical_mem hnd i t]
    · have hne : d ≠ c := fun h => hnoDupC.1 (h ▸ hmem)
      change (applyAll ds (applyCanonical d t)).cell c.outputs[i] = _
      rw [ih (applyCanonical d t) hmem
        (fun d' hd' => hdisj d' (List.mem_cons_of_mem _ hd'))
        (fun d' hd' => hself d' (List.mem_cons_of_mem _ hd'))
        hnoDupC.2]
      have hpay : c.payload.map (fun pv => (applyCanonical d t).cell pv.1) =
          c.payload.map (fun pv => t.cell pv.1) :=
        List.map_congr_left fun pv hpv =>
          applyCanonical_frame (hself d (List.mem_cons_self ..) pv.1
            (List.mem_append_left _ (List.mem_map_of_mem hpv))) t
      have hins : c.inputs.map (applyCanonical d t).cell = c.inputs.map t.cell :=
        List.map_congr_left fun p hp =>
          applyCanonical_frame (hself d (List.mem_cons_self ..) p (List.mem_append_right _ hp)) t
      have hout : c.outputs.map (applyCanonical d t).cell = c.outputs.map t.cell :=
        List.map_congr_left fun p hp =>
          applyCanonical_frame (hdisj d (List.mem_cons_self ..) hne p hp) t
      rw [hpay, hins, hout]

private theorem t07ReceiverLayout_fresh (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) :
    ((t07ReceiverLayout g aIn dst pid cmp).chunks.flatMap
      (fun c => c.flag :: c.payload.map Prod.fst)).Nodup := by
  simp only [t07ReceiverLayout, List.flatMap_map, List.nodup_flatMap]
  refine ⟨fun src _ => t07Chunk_words_nodup g aIn dst src cmp, ?_⟩
  exact (remoteRanks_nodup g dst).imp fun {s1 s2} hne => t07Chunk_words_disjoint g aIn dst cmp hne

private theorem t07ShardChunk_inj (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (cmp : Cmp) :
    Function.Injective (fun src : Fin g.w => t07ShardChunk g aIn dst src cmp) := by
  intro s1 s2 h
  have hpub := congrArg MultiChunk.publisher h
  exact t07ProducerCta_inj dst hpub

/-- Unsigned (#1575). Symbolic evaluation of `finalState` for `t07ReceiverLayout`: on every
remote shard `src ≠ dst`, row `r < g.rows`, column `col < g.N`, `finalState` produces
`g.expectedC aIn bIn dst (src * rows + r) col`, which equals signed S7.1 `allGatherGemm`. -/
theorem t07ReceiverLayout_finalCell (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp)
    (src : Fin g.w) (hsrc : src ≠ dst)
    (r col : Nat) (hr : r < g.rows) (hcol : col < g.N) :
    (finalState (t07ReceiverLayout g aIn dst pid cmp).chunks init).cell
        (g.cCell dst.val (src.val * g.rows + r) col) =
      g.expectedC aIn bIn dst.val (src.val * g.rows + r) col := by
  let q := t07ReceiverLayout g aIn dst pid cmp
  let c := t07ShardChunk g aIn dst src cmp
  have hcMem : c ∈ q.chunks := List.mem_map_of_mem (mem_remoteRanks.mpr hsrc)
  have hfresh := t07ReceiverLayout_fresh g aIn dst pid cmp
  have hoffLt : r * g.N + col < c.outputs.length := by
    simp only [c, t07ShardChunk, t07ShardOutputs, List.length_map, List.length_range]
    have hle : (r + 1) * g.N ≤ g.rows * g.N := Nat.mul_le_mul_right g.N hr
    rw [Nat.add_mul, one_mul] at hle; omega
  let idx : Fin c.outputs.length := ⟨r * g.N + col, hoffLt⟩
  have hdiv : idx.val / g.N = r := by
    change (r * g.N + col) / g.N = r
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol, Nat.zero_add]
  have hmod : idx.val % g.N = col := by
    change (r * g.N + col) % g.N = col
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
  have hcellIdx : c.outputs[idx] = g.cCell dst.val (src.val * g.rows + r) col := by
    have hltOut : idx.val < (t07ShardOutputs g dst src).length := idx.isLt
    change (t07ShardOutputs g dst src)[idx.val]'hltOut = _
    simp only [t07ShardOutputs, List.getElem_map, List.getElem_range, hdiv, hmod]
  have hdisj : ∀ d ∈ q.chunks, d ≠ c → ∀ p ∈ c.outputs, p ∉ d.outputs := by
    intro d hd hne p hp1 hp2
    simp only [q, t07ReceiverLayout, List.mem_map] at hd
    obtain ⟨s', -, rfl⟩ := hd
    have hneS : src ≠ s' := fun h => hne (by subst h; rfl)
    exact t07ShardOutputs_disjoint hneS hp1 hp2
  have hself : ∀ d ∈ q.chunks, ∀ p ∈ c.payload.map Prod.fst ++ c.inputs, p ∉ d.outputs := by
    intro d hd p hp ho
    simp only [q, t07ReceiverLayout, List.mem_map] at hd
    obtain ⟨s', -, rfl⟩ := hd
    have hoReg : p.region = "C" := by
      simp only [t07ShardChunk, t07ShardOutputs, List.mem_map] at ho
      obtain ⟨off, -, rfl⟩ := ho; rfl
    simp only [c, t07ShardChunk, t07ShardPayload_fst, List.mem_append] at hp
    rcases hp with hA | hB
    · have hAreg := ((g.sliceCells_mem_iff dst.val src.val p).mp hA).2.1
      exact (by decide : ("C" : RegionName) ≠ "A") (hoReg.symm.trans hAreg)
    · unfold t07BCells at hB
      obtain ⟨off, -, rfl⟩ := List.mem_map.mp hB
      exact (by decide : ("C" : RegionName) ≠ "B") hoReg.symm
  have hnoDupC : q.chunks.Nodup :=
    (remoteRanks_nodup g dst).map (t07ShardChunk_inj g aIn dst cmp)
  rw [← hcellIdx]
  unfold finalState
  rw [applyAll_chunk_value q.chunks (publishedState q.chunks init) hcMem
    (t07ShardOutputs_nodup g dst src) hdisj hself hnoDupC idx]
  -- Evaluate `c.value` on `publishedState q.chunks init`
  simp only [c, t07ShardChunk, hdiv, hmod]
  have hpubA : ∀ k < g.K,
      cellToReal ((List.map (fun pv => (publishedState q.chunks init).cell pv.1)
        (t07ShardPayload g aIn dst src)).getD (r * g.K + k) (MemCell.of .fp16 none)) =
      aIn src.val r k := by
    intro k hk
    have hoff : r * g.K + k < (t07ShardPayload g aIn dst src).length := by
      have hlen : (t07ShardPayload g aIn dst src).length = g.sliceSize := by
        simp [t07ShardPayload, GlobalShape.sliceCells, GlobalShape.slicePayload]
      rw [hlen]; unfold GlobalShape.sliceSize
      have hle : (r + 1) * g.K ≤ g.rows * g.K := Nat.mul_le_mul_right g.K hr
      rw [Nat.add_mul, one_mul] at hle; omega
    have hltM : r * g.K + k < (List.map (fun pv => (publishedState q.chunks init).cell pv.1)
        (t07ShardPayload g aIn dst src)).length := by simpa using hoff
    rw [list_getD_eq_getElem hltM, List.getElem_map]
    have hpvMem : (t07ShardPayload g aIn dst src)[r * g.K + k]'hoff ∈ c.payload :=
      List.getElem_mem hoff
    rw [publishedState_payload hfresh hcMem hpvMem init]
    have hget := shardPayload_getElem g aIn dst src hr hk
    rw [hget]
    exact cellToReal_fp16 _
  have hpubB : ∀ k < g.K,
      cellToReal ((List.map (publishedState q.chunks init).cell (t07BCells g dst)).getD
        (col * g.K + k) (MemCell.of .fp16 none)) =
      bIn dst.val col k := by
    intro k hk
    have hoff : col * g.K + k < (t07BCells g dst).length := by
      simp only [t07BCells, List.length_map, List.length_range]
      have hle : (col + 1) * g.K ≤ g.N * g.K := Nat.mul_le_mul_right g.K hcol
      rw [Nat.add_mul, one_mul] at hle; omega
    have hltM : col * g.K + k < (List.map (publishedState q.chunks init).cell (t07BCells g dst)).length := by
      simpa using hoff
    rw [list_getD_eq_getElem hltM, List.getElem_map]
    have haddr : (t07BCells g dst)[col * g.K + k]'hoff = g.bCell dst.val col k := by
      simp [t07BCells, GlobalShape.bCell]
    rw [haddr]
    have hnotPub : g.bCell dst.val col k ∉ q.chunks.flatMap (fun d => d.flag :: d.payload.map Prod.fst) := by
      intro hm
      simp only [q, t07ReceiverLayout, List.mem_flatMap, List.mem_map] at hm
      obtain ⟨d, ⟨s', -, rfl⟩, hdw⟩ := hm
      simp only [t07ShardChunk, t07ShardPayload_fst, List.mem_cons] at hdw
      rcases hdw with heq | hslice
      · exact (by decide : ("B" : RegionName) ≠ "ready") (congrArg Addr.region heq)
      · exact (by decide : ("B" : RegionName) ≠ "A") ((g.sliceCells_mem_iff dst.val s'.val _).mp hslice).2.1
    rw [publishedState_frame_outside hnotPub init, hinit.localB dst col hcol k hk]
    exact cellToReal_fp16 _
  have hdivR : (src.val * g.rows + r) / g.rows = src.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posRows, Nat.div_eq_of_lt hr, Nat.zero_add]
  have hmodR : (src.val * g.rows + r) % g.rows = r := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
  unfold GlobalShape.expectedC
  rw [hdivR, hmodR]
  congr 1; congr 1
  unfold gemmSum
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [Finset.mem_range] at hk
  have h1 := hpubA k hk
  have h2 := hpubB k hk
  exact congrArg₂ (· * ·) h1 h2

/-! ### Section 5: Headline T07 → `MultiLayout.overlap` theorems -/

/-- Unsigned (#1575). **Interface-level T07 link to `MultiLayout.overlap`**:
for every host-accepted T07 `GlobalShape`, destination rank `dst`, consumer CTA `pid`,
wait comparison `cmp ∈ {.eq, .ge}`, and `InitData` initial state:
1. Both `q.launch (g.t07Launch canonicalWriter) (eager [] q.chunks)` and
   `q.launch (g.t07Launch canonicalWriter) (delayed q.chunks)` (using the T07 environment fields
   with modelled `intraAgent` producers and a single receiver CTA `g.k17Agent dst pid`, not
   K17/K18/relay programs or K17's tile split) are `Safe` and `Completes`.
2. `DistEquiv` holds on all remote-shard output cells of `C[dst]`.
3. Both launches attain `CompleteOutput ... (specRemoteC g aIn bIn dst)`, and EVERY complete
   run of either launch agrees cell-for-cell with signed S7.1 `allGatherGemm`
   (`T07.Correct.expectedC_eq_allGatherGemm`). -/
theorem t07_chunked_overlap (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let q := t07ReceiverLayout g aIn dst pid cmp
    let env := g.t07Launch canonicalWriter
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    Safe x init ∧ Completes x init ∧ Safe y init ∧ Completes y init ∧
    DistEquiv x y init (observeRemoteC g dst) ∧
    CompleteOutput x init (observeRemoteC g dst) (specRemoteC g aIn bIn dst) ∧
    CompleteOutput y init (observeRemoteC g dst) (specRemoteC g aIn bIn dst) ∧
    (∀ sched f, Run x (x.initial init) sched f → Complete f →
      observeRemoteC g dst f.mem.cell = specRemoteC g aIn bIn dst) ∧
    (∀ sched f, Run y (y.initial init) sched f → Complete f →
      observeRemoteC g dst f.mem.cell = specRemoteC g aIn bIn dst) := by
  intro q env x y
  have hv := t07ReceiverLayout_valid_t07Launch g aIn bIn hinit dst pid cmp hcmp
  obtain ⟨sx, cx, fx⟩ := q.eager_correct env init hv
  obtain ⟨sy, cy, fy⟩ := q.delayed_correct env init hv
  obtain ⟨_, _, _, _, heq, hox, hoy⟩ := q.overlap_completeOutput env init hv (observeRemoteC g dst)
  have hobsEq : observeRemoteC g dst (finalState q.chunks init).cell = specRemoteC g aIn bIn dst := by
    funext src hsrc r col
    unfold observeRemoteC specRemoteC
    rw [t07ReceiverLayout_finalCell g aIn bIn hinit dst pid cmp src hsrc r.val col.val r.isLt col.isLt,
      specObserveC_eq_expectedC]
  rw [hobsEq] at hox hoy
  refine ⟨sx, cx, sy, cy, heq, hox, hoy, ?_, ?_⟩
  · intro sched f hr hc
    rw [fx sched f hr hc, hobsEq]
  · intro sched f hr hc
    rw [fy sched f hr hc, hobsEq]

/-- Unsigned (#1575). Direct output agreement between `t07ReceiverLayout` (`eager` and `delayed`)
and the full compiled multi-rank T07 launch `g.t07Launch canonicalWriter` (given `order`). -/
theorem t07_chunked_agrees_with_t07Launch (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let q := t07ReceiverLayout g aIn dst pid cmp
    let env := g.t07Launch canonicalWriter
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    ∀ sx fx, Run x (x.initial init) sx fx → Complete fx →
    ∀ sy fy, Run y (y.initial init) sy fy → Complete fy →
    ∀ st ft, Run env (env.initial init) st ft → Complete ft →
      observeRemoteC g dst fx.mem.cell = observeRemoteC g dst ft.mem.cell ∧
      observeRemoteC g dst fy.mem.cell = observeRemoteC g dst ft.mem.cell := by
  intro q env x y sx fx hrx hcx sy fy hry hcy st ft hrt hct
  obtain ⟨_, _, _, _, _, _, _, hfx, hfy⟩ :=
    t07_chunked_overlap g aIn bIn hinit dst pid cmp hcmp
  obtain ⟨_, hpost⟩ := VeriTile.Bench.T07.t07_implementsAll g canonicalWriter hinit order
  have hft : observeRemoteC g dst ft.mem.cell = specRemoteC g aIn bIn dst := by
    funext src hsrc r col
    unfold observeRemoteC specRemoteC specObserveC
    have hrLt : src.val * g.rows + r.val < g.M := by
      have h1 : (src.val + 1) * g.rows ≤ g.w * g.rows := Nat.mul_le_mul_right g.rows src.isLt
      rw [Nat.add_mul, one_mul] at h1; unfold GlobalShape.M; omega
    exact hpost st ft hrt hct dst (src.val * g.rows + r.val) col.val hrLt col.isLt
  rw [hfx sx fx hrx hcx, hfy sy fy hry hcy, hft]
  exact ⟨rfl, rfl⟩

/-! ### Section 6: Concrete 4-rank non-vacuous witnesses and negative controls -/

/-- Unsigned (#1575). Concrete 4-rank (`2 × 2` multi-node, 3 concurrent remote producers)
non-vacuous witness of `t07_chunked_overlap` on `multiNodeShape` with `nonzeroA`/`nonzeroB`,
supporting BOTH `.eq` (exact compiled T07 wait) and `.ge` `.shmem .acquire` waits, and
verifying exact nonzero FP16 output `C[0][128, 0] = 66` (overwriting sentinel `73`). -/
theorem example4x2_t07_chunked_overlap (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let q := t07ReceiverLayout multiNodeShape nonzeroA dst0 pid1 cmp
    let env := multiNodeShape.t07Launch canonicalWriter
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    q.producers.length = 3 ∧
    Safe x init ∧ Completes x init ∧ Safe y init ∧ Completes y init ∧
    DistEquiv x y init (observeRemoteC multiNodeShape dst0) ∧
    (∀ sched f, Run x (x.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ))) ∧
    (∀ sched f, Run y (y.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ))) := by
  intro dst0 pid1 init q env x y
  obtain ⟨sx, cx, sy, cy, heq, _, _, hfx, hfy⟩ :=
    t07_chunked_overlap multiNodeShape nonzeroA nonzeroB (makeInit_ok multiNodeShape nonzeroA nonzeroB)
      dst0 pid1 cmp hcmp
  obtain ⟨hv0, _⟩ := multiNode_expected_values
  have hprodLen : q.producers.length = 3 := by
    simp only [q, t07ReceiverLayout, List.length_map]
    decide
  refine ⟨hprodLen, sx, cx, sy, cy, heq, ?_, ?_⟩
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (hfx sched f hr hc) ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    simpa [observeRemoteC, specRemoteC, multiNodeShape] using h1.trans hv0
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (hfy sched f hr hc) ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    simpa [observeRemoteC, specRemoteC, multiNodeShape] using h1.trans hv0

private theorem t07ShardChunk_applyCanonical_zero (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (cmp : Cmp) (s : DistState) :
    g.cCell dst.val (src.val * g.rows) 0 ∈ t07ShardOutputs g dst src ∧
    (applyCanonical (t07ShardChunk g aIn dst src cmp) s).cell (g.cCell dst.val (src.val * g.rows) 0) =
      MemCell.of .fp16 (some (gemmSum
        (fun k => cellToReal (((t07ShardPayload g aIn dst src).map (fun pv => s.cell pv.1)).getD k (MemCell.of .fp16 none)))
        (fun k => cellToReal (((t07BCells g dst).map s.cell).getD k (MemCell.of .fp16 none)))
        g.K)) := by
  have hlt0 : 0 < (t07ShardOutputs g dst src).length := by
    simp only [t07ShardOutputs, List.length_map, List.length_range]
    exact Nat.mul_pos g.posRows g.posN
  have hidx0 : (t07ShardOutputs g dst src)[0]'hlt0 = g.cCell dst.val (src.val * g.rows) 0 := by
    simp only [t07ShardOutputs, List.getElem_map, List.getElem_range, Nat.zero_div, Nat.zero_mod,
      Nat.add_zero]
  refine ⟨hidx0 ▸ List.getElem_mem hlt0, ?_⟩
  have hmem := applyCanonical_mem (c := t07ShardChunk g aIn dst src cmp)
    (t07ShardOutputs_nodup g dst src) ⟨0, hlt0⟩ s
  change (applyCanonical (t07ShardChunk g aIn dst src cmp) s).cell ((t07ShardOutputs g dst src)[0]'hlt0) = _ at hmem
  rw [← hidx0, hmem]
  simp only [t07ShardChunk, Nat.zero_div, Nat.zero_mod, Nat.zero_mul, Nat.zero_add]

private theorem t07ShardChunk_outputs (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (cmp : Cmp) :
    (t07ShardChunk g aIn dst src cmp).outputs = t07ShardOutputs g dst src := rfl

private theorem t07BCells_getElem (g : GlobalShape) (dst : Fin g.w) (n k : Nat)
    (hlt : n * g.K + k < (t07BCells g dst).length) :
    (t07BCells g dst)[n * g.K + k]'hlt = g.bCell dst.val n k := by
  simp only [t07BCells, List.getElem_map, List.getElem_range]
  rfl

/-- Unsigned (#1575). Concrete negative control: dropping chunk 0's `.shmem` ready wait
(`eager [c0] cs`) from the 4-rank T07 layout (`dst = 0`, first remote producer `src = 1`)
produces:
1. A concrete 3-step `DataRace` (`¬ DRF`, `¬ Safe`),
2. A concrete completed stale-read run outputting `C[0][128, 0] = 3575 ≠ 66` (reading the
   pre-delivery sentinel `A = 55`: `65 * 55 * 1 = 3575`), and
3. `¬ DistEquiv` against BOTH the properly waited eager and delayed T07 chunked launches! -/
theorem example4x2_t07_chunked_noWait_fails (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let q := t07ReceiverLayout multiNodeShape nonzeroA dst0 pid1 cmp
    let env := multiNodeShape.t07Launch canonicalWriter
    let c0 := t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ cmp
    let cs := [t07ShardChunk multiNodeShape nonzeroA dst0 ⟨2, by decide⟩ cmp,
               t07ShardChunk multiNodeShape nonzeroA dst0 ⟨3, by decide⟩ cmp]
    let bad := q.launch env (eager [c0] cs)
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    (∃ sched f, Run bad (bad.initial init) sched f ∧ DataRace bad f.history) ∧
    ¬ DRF bad init ∧
    ¬ Safe bad init ∧
    (∃ sched f, Run bad (bad.initial init) sched f ∧ Complete f ∧
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (3575 : ℝ)) ∧
      f.mem.cell (multiNodeShape.cCell 0 128 0) ≠ MemCell.of .fp16 (some (66 : ℝ))) ∧
    ¬ DistEquiv bad x init (observeRemoteC multiNodeShape dst0) ∧
    ¬ DistEquiv bad y init (observeRemoteC multiNodeShape dst0) := by
  intro dst0 pid1 init q env c0 cs bad x y
  let s1 : Fin multiNodeShape.w := ⟨1, by decide⟩
  let s2 : Fin multiNodeShape.w := ⟨2, by decide⟩
  let s3 : Fin multiNodeShape.w := ⟨3, by decide⟩
  have hremote : remoteRanks multiNodeShape dst0 = [s1, s2, s3] := by decide
  have hchunks : q.chunks = c0 :: cs := by
    simp only [q, t07ReceiverLayout, hremote, List.map_cons, List.map_nil, c0, cs, s1, s2, s3]
  have hc0Out : c0.outputs = t07ShardOutputs multiNodeShape dst0 s1 :=
    (t07ShardChunk_outputs multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ cmp).trans
      (congrArg (t07ShardOutputs multiNodeShape dst0) (Fin.ext rfl))
  have hpay : ∃ pv0 rest, c0.payload = pv0 :: rest := by
    have hpos : 0 < c0.payload.length := by
      simp only [c0, t07ShardChunk, t07ShardPayload, List.length_zip, GlobalShape.sliceCells,
        GlobalShape.slicePayload, List.length_map, List.length_range, min_self]
      exact multiNodeShape.posSlice
    cases h : c0.payload with
    | nil => simp [h] at hpos
    | cons pv0 rest => exact ⟨pv0, rest, rfl⟩
  obtain ⟨pv0, rest, hpay⟩ := hpay
  have hv := t07ReceiverLayout_valid_t07Launch multiNodeShape nonzeroA nonzeroB
    (makeInit_ok multiNodeShape nonzeroA nonzeroB) dst0 pid1 cmp hcmp
  obtain ⟨hrace, hndrf, hnsafe⟩ := DropWait.dropFirstWait_races q env init hv hchunks hpay
  have hdisjOut : ∀ p ∈ c0.outputs, p ∉ cs.flatMap MultiChunk.outputs := by
    intro p hp hm
    rw [hc0Out] at hp
    simp only [cs, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_append] at hm
    rcases hm with h2 | h3
    · rw [t07ShardChunk_outputs] at h2
      have h2' : p ∈ t07ShardOutputs multiNodeShape dst0 s2 := by
        rwa [show (⟨2, by decide⟩ : Fin multiNodeShape.w) = s2 from Fin.ext rfl] at h2
      exact t07ShardOutputs_disjoint (g := multiNodeShape) (by decide : s1 ≠ s2) hp h2'
    · rw [t07ShardChunk_outputs] at h3
      have h3' : p ∈ t07ShardOutputs multiNodeShape dst0 s3 := by
        rwa [show (⟨3, by decide⟩ : Fin multiNodeShape.w) = s3 from Fin.ext rfl] at h3
      exact t07ShardOutputs_disjoint (g := multiNodeShape) (by decide : s1 ≠ s3) hp h3'
  obtain ⟨scStale, fStale, hrStale, hcStale, houtStale⟩ :=
    DropWait.dropFirstWait_complete_stale q env init hv hchunks hdisjOut
  have hc0Def : c0 = t07ShardChunk multiNodeShape nonzeroA dst0 s1 cmp :=
    congrArg (fun s => t07ShardChunk multiNodeShape nonzeroA dst0 s cmp) (Fin.ext rfl)
  obtain ⟨h0in, hcanon0⟩ :=
    t07ShardChunk_applyCanonical_zero multiNodeShape nonzeroA dst0 s1 cmp init
  have hrow128 : s1.val * multiNodeShape.rows = 128 := by decide
  rw [hrow128] at h0in hcanon0
  have h0inC0 : multiNodeShape.cCell 0 128 0 ∈ c0.outputs := by
    rw [hc0Out]; exact h0in
  have hstaleVal : fStale.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (3575 : ℝ)) := by
    rw [houtStale _ h0inC0, hc0Def, hcanon0]
    have hA55 : ∀ k < 65,
        cellToReal ((List.map (fun pv => init.cell pv.1)
          (t07ShardPayload multiNodeShape nonzeroA dst0 s1)).getD k (MemCell.of .fp16 none)) =
        (55 : ℝ) := by
      intro k hk
      have hoff : k < (t07ShardPayload multiNodeShape nonzeroA dst0 s1).length := by
        simp only [t07ShardPayload, List.length_zip, GlobalShape.sliceCells, GlobalShape.slicePayload,
          List.length_map, List.length_range, min_self]
        change k < 128 * 65; omega
      have hltM : k < (List.map (fun pv => init.cell pv.1)
          (t07ShardPayload multiNodeShape nonzeroA dst0 s1)).length := by simpa using hoff
      rw [list_getD_eq_getElem hltM, List.getElem_map]
      have hget := shardPayload_getElem multiNodeShape nonzeroA dst0 s1
        (r := 0) (k := k) (by decide) hk
      simp only [Nat.zero_mul, Nat.zero_add] at hget
      rw [hget]
      have hcell55 : init.cell (multiNodeShape.aCell 0 128 k) = MemCell.of .fp16 (some (55 : ℝ)) := by
        have hnotlt : ¬ (8320 + k) / 65 < 128 := by omega
        simp [init, makeInit, GlobalShape.aCell, multiNodeShape, hnotlt]
      have h1 : cellToReal (init.cell (multiNodeShape.aCell 0 128 k)) = 55 := by
        rw [hcell55]; exact cellToReal_fp16 55
      simpa [hrow128] using h1
    have hB1 : ∀ k < 65,
        cellToReal ((List.map init.cell (t07BCells multiNodeShape dst0)).getD k (MemCell.of .fp16 none)) =
        (1 : ℝ) := by
      intro k hk
      have hoff : k < (t07BCells multiNodeShape dst0).length := by
        simp only [t07BCells, List.length_map, List.length_range]
        change k < 256 * 65; omega
      have hltM : k < (List.map init.cell (t07BCells multiNodeShape dst0)).length := by simpa using hoff
      rw [list_getD_eq_getElem hltM, List.getElem_map]
      have haddr := t07BCells_getElem multiNodeShape dst0 0 k
        (by simpa [Nat.zero_mul, Nat.zero_add] using hoff)
      simp only [Nat.zero_mul, Nat.zero_add] at haddr
      rw [haddr, (makeInit_ok multiNodeShape nonzeroA nonzeroB).localB dst0 0 (by decide) k hk]
      simp [nonzeroB, cellToReal_fp16]
    have hsum : gemmSum
        (fun k => cellToReal ((List.map (fun pv => init.cell pv.1)
          (t07ShardPayload multiNodeShape nonzeroA dst0 s1)).getD k (MemCell.of .fp16 none)))
        (fun k => cellToReal ((List.map init.cell (t07BCells multiNodeShape dst0)).getD k (MemCell.of .fp16 none)))
        65 = (3575 : ℝ) := by
      unfold gemmSum
      have hcong : ∑ k ∈ Finset.range 65,
          cellToReal ((List.map (fun pv => init.cell pv.1)
            (t07ShardPayload multiNodeShape nonzeroA dst0 s1)).getD k (MemCell.of .fp16 none)) *
          cellToReal ((List.map init.cell (t07BCells multiNodeShape dst0)).getD k (MemCell.of .fp16 none)) =
          ∑ _k ∈ Finset.range 65, (55 : ℝ) * 1 := by
        refine Finset.sum_congr rfl fun k hk => ?_
        rw [Finset.mem_range] at hk
        rw [hA55 k hk, hB1 k hk]
      rw [hcong]
      norm_num [Finset.sum_const, Finset.card_range]
    exact congrArg (fun v => MemCell.of .fp16 (some v)) hsum
  have hne66 : MemCell.of .fp16 (some (3575 : ℝ)) ≠ MemCell.of .fp16 (some (66 : ℝ)) := by
    intro h
    have h1 := congrArg (·.readAs .fp16) h
    simp only [MemCell.of, MemCell.readAs] at h1
    have h2 : (3575 : ℝ) = 66 := Option.some.inj (Option.some.inj h1)
    norm_num at h2
  obtain ⟨_, _, _, _, _, _, hfx66, hfy66⟩ := example4x2_t07_chunked_overlap cmp hcmp
  refine ⟨hrace, hndrf, hnsafe, ⟨scStale, fStale, hrStale, hcStale, hstaleVal, hstaleVal ▸ hne66⟩, ?_, ?_⟩
  · intro heq
    have hco : CompleteOutput bad init (observeRemoteC multiNodeShape dst0)
        (observeRemoteC multiNodeShape dst0 fStale.mem.cell) :=
      ⟨scStale, fStale, hrStale, hcStale, rfl⟩
    obtain ⟨sx', fx', hrx', hcx', hobs⟩ := (heq _).mp hco
    have hcell := congrFun (congrFun (congrFun (congrFun hobs ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    change fx'.mem.cell (multiNodeShape.cCell 0 128 0) =
      fStale.mem.cell (multiNodeShape.cCell 0 128 0) at hcell
    rw [hfx66 sx' fx' hrx' hcx', hstaleVal] at hcell
    exact hne66 hcell.symm
  · intro heq
    have hco : CompleteOutput bad init (observeRemoteC multiNodeShape dst0)
        (observeRemoteC multiNodeShape dst0 fStale.mem.cell) :=
      ⟨scStale, fStale, hrStale, hcStale, rfl⟩
    obtain ⟨sy', fy', hry', hcy', hobs⟩ := (heq _).mp hco
    have hcell := congrFun (congrFun (congrFun (congrFun hobs ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    change fy'.mem.cell (multiNodeShape.cCell 0 128 0) =
      fStale.mem.cell (multiNodeShape.cCell 0 128 0) at hcell
    rw [hfy66 sy' fy' hry' hcy', hstaleVal] at hcell
    exact hne66 hcell.symm

/-- Unsigned (#1575). Negative control (`¬ Valid`): setting `waitVal = 0` on a T07 chunk is
rejected by `MultiLayout.Valid`. -/
theorem t07_zeroWaitVal_invalid :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let cBad := { t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ .ge with waitVal := 0 }
    let qBad : MultiLayout := ⟨[t07ProducerCta dst0 ⟨1, by decide⟩], t07ReceiverCta dst0 pid1, [cBad]⟩
    ¬ qBad.Valid (multiNodeShape.t07Launch canonicalWriter) (makeInit multiNodeShape nonzeroA nonzeroB) := by
  intro dst0 pid1 cBad qBad hv
  have hpos := (hv.waitCondition cBad (List.mem_singleton_self _)).2
  simp [cBad] at hpos

/-- Unsigned (#1575). Negative control (`¬ Valid`): aliasing two remote chunks onto the same
ready flag is rejected by `MultiLayout.Valid.fresh`. -/
theorem t07_aliasedFlag_invalid :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let c1 := t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ .eq
    let c2 := { t07ShardChunk multiNodeShape nonzeroA dst0 ⟨2, by decide⟩ .eq with flag := c1.flag }
    let qBad : MultiLayout :=
      ⟨[t07ProducerCta dst0 ⟨1, by decide⟩, t07ProducerCta dst0 ⟨2, by decide⟩],
       t07ReceiverCta dst0 pid1, [c1, c2]⟩
    ¬ qBad.Valid (multiNodeShape.t07Launch canonicalWriter) (makeInit multiNodeShape nonzeroA nonzeroB) := by
  intro dst0 pid1 c1 c2 qBad hv
  have hfresh := hv.fresh
  simp only [qBad, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.cons_append,
    List.nodup_cons, List.mem_append, List.mem_cons] at hfresh
  exact hfresh.1 (Or.inr (Or.inl rfl))

/-- Unsigned (#1575). Negative control (`¬ Valid`): mixing a CUDA `.atomic .sys .release`
producer with an NVSHMEM `.shmem .acquire` receiver (E-NV12 cross-family conflict) is rejected
by `MultiLayout.Valid.modeAtomic`. -/
theorem t07_mixedFamily_invalid :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let cBad := { t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ .eq with
                  releaseMode := .atomic .sys .release }
    let qBad : MultiLayout := ⟨[t07ProducerCta dst0 ⟨1, by decide⟩], t07ReceiverCta dst0 pid1, [cBad]⟩
    ¬ qBad.Valid (multiNodeShape.t07Launch canonicalWriter) (makeInit multiNodeShape nonzeroA nonzeroB) := by
  intro dst0 pid1 cBad qBad hv
  have hat := hv.modeAtomic cBad (List.mem_singleton_self _)
  exact hat

#axiomsClean t07ReceiverLayout_agents_eq_t07
#axiomsClean t07ReceiverLayout_wait_eq_frontend
#axiomsClean t07ReceiverLayout_publish_eq_copyTransfer
#axiomsClean t07ReceiverLayout_valid
#axiomsClean t07ReceiverLayout_valid_t07Launch
#axiomsClean t07ReceiverLayout_finalCell
#axiomsClean t07_chunked_overlap
#axiomsClean t07_chunked_agrees_with_t07Launch
#axiomsClean example4x2_t07_chunked_overlap
#axiomsClean example4x2_t07_chunked_noWait_fails
#axiomsClean t07_zeroWaitVal_invalid
#axiomsClean t07_aliasedFlag_invalid
#axiomsClean t07_mixedFamily_invalid

#print_trust_assumptions t07_chunked_overlap
#print_trust_assumptions t07_chunked_agrees_with_t07Launch
#print_trust_assumptions example4x2_t07_chunked_overlap
#print_trust_assumptions example4x2_t07_chunked_noWait_fails

end
end VeriTile.Bench.Equiv.AgGemmOverlap.T07ChunkedLink
