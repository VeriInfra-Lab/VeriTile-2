import VeriTile.Equiv.ChunkedMulti
import bench.dist.tutorials.T07.Proofs.AllSchedules
import bench.dist.tutorials.T07.Correct
import bench.equiv.ag_gemm_overlap.Equiv
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1575). Front-end chunk-layout link from Tutorial 07's actual `g.t07Launch`
producer topology (`t07WriterCta`: `intraAgent` / `k18Agent` / `relayPutAgent`) and K17
persistent tile split (`t07K17PidLayout`: `PersistentTurns` `tileId` / `physRow` / `colTile` /
`tileWriteSet`) to `VeriTile.Equiv.ChunkedMulti.MultiLayout.overlap`.

For any host-accepted T07 `GlobalShape`, destination rank `dst : Fin g.w`, K17 consumer CTA
`pid : Fin g.activeCtas`, and wait comparison `cmp ∈ {.eq, .ge}`:
1. **Producer topology linked to `g.t07Launch` (`t07WriterCta`):**
   - Every remote shard `src ≠ dst` maps to its exact `g.t07Launch` writer CTA
     (`g.sliceWriter dst src`): `g.intraAgent src dst` for same-node pairs
     (`src / l = dst / l`), `g.k18Agent src (g.k18Idx dst src hnode hloc)` for cross-node
     direct pairs (`src % l = dst % l`), and `g.relayPutAgent src dst` for cross-node
     relayed pairs.
   - `t07WriterCta_started` proves every producer CTA is genuinely started in `g.t07Launch`;
     `t07WriterCta_inj` and `t07WriterCta_ne_k17` prove distinctness; and
     `t07WriterCta_emits_copyTransfer` proves each producer's `g.t07Launch` program at its
     initiating PC (`.intraStart` / `.k18Start` / `.relayPut`) emits `g.sliceTransfer dst src`
     whose destination cells `g.sliceCells dst src` and `.shmem .release` completion bump on
     `g.readyCell dst src` match the `MultiChunk` payload and flag bump.
2. **Per-CTA K17 persistent tile-split chunk layout (`t07K17PidLayout`):**
   - Each remote chunk's `outputs` (`t07PidShardOutputs g dst pid src`) is the exact subset of
     remote-shard `C[dst]` cells belonging to tiles visited by CTA `pid` in `PersistentTurns`
     (`t07PidShardOutputs_iff_tileWriteSet`).
   - `t07K17PidLayout_outputs_partition_remote` proves the per-CTA output slices form an exact
     partition (coverage + pairwise disjointness across `pid : Fin g.activeCtas`) of all remote
     rows of `C[dst]`.
   - `t07K17PidLayout_valid_t07Launch`, `t07K17PidLayout_overlap`, and
     `t07K17PidLayout_wait_eq_frontend` prove `MultiLayout.Valid`, `Safe`, `Completes`,
     `DistEquiv` (eager vs delayed), exact compiled wait-event matching, and exact S7.1
     `allGatherGemm` output on CTA `pid`'s owned cells.
   - `t07K17PidLayout_agrees_with_t07Launch` proves every complete run of the eager and delayed
     `t07K17PidLayout` launches agrees with every complete run of `g.t07Launch canonicalWriter`
     on every remote-shard output cell owned by `pid` (together with
     `t07K17PidLayout_outputs_partition_remote`, per-`pid` agreement covers every remote-shard
     cell of `C[dst]`, as a consequence rather than a combined multi-CTA theorem).
3. **Remaining scope boundary (honest modelling limit):**
   - Each per-`pid` layout is its own `MultiLayout` (producers plus one K17 CTA); no launch runs
     all active K17 CTAs concurrently and no theorem combines `Safe`/`DistEquiv` across `pid`s.
   - `MultiLayout.launch` runs `ChunkedMulti`'s generic eager/delayed consumer and single-hop
     publisher programs (borrowing `symm`, `reach`, `gridRank`, `roster`, `cells` from
     `g.t07Launch`) rather than `g.t07Launch`'s two-hop `relayWait` → `relayPut` stream handoff
     and `agentProgramLocal` cursor steps; the two launches are linked via shared S7.1 output
     agreement (`t07K17PidLayout_agrees_with_t07Launch`).
   - Also proves per-CTA and whole-receiver negative controls (dropped `.shmem` wait →
     `DataRace` + stale `1040 ≠ 66` + `¬ DistEquiv`; `waitVal = 0`, flag aliasing, and mixed
     sync families → `¬ Valid`). -/

namespace VeriTile.Bench.Equiv.AgGemmOverlap.T07ChunkedLink
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Equiv VeriTile.Equiv.ChunkedMulti
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T07.AllSchedules.GlobalShape
open VeriTile.Bench.Equiv.AgGemmOverlap
open VeriTile.Bench.Equiv.AgGemmOverlap.Examples

noncomputable section

/-! ### Section 1: Actual `g.t07Launch` producer CTAs (`t07WriterCta`) and K17 tile ownership -/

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

/-- Remote source ranks `src ≠ dst` bundled with their distinctness proof `src ≠ dst`. -/
def remoteRanksWithNe (g : GlobalShape) (dst : Fin g.w) : List { src : Fin g.w // src ≠ dst } :=
  (remoteRanks g dst).attach.map fun ⟨src, h⟩ => ⟨src, mem_remoteRanks.mp h⟩

theorem mem_remoteRanksWithNe {g : GlobalShape} {dst : Fin g.w}
    (s : { src : Fin g.w // src ≠ dst }) :
    s ∈ remoteRanksWithNe g dst := by
  unfold remoteRanksWithNe
  exact List.mem_map.mpr ⟨⟨s.1, mem_remoteRanks.mpr s.2⟩, List.mem_attach _ _, rfl⟩

theorem remoteRanksWithNe_nodup (g : GlobalShape) (dst : Fin g.w) :
    (remoteRanksWithNe g dst).Nodup := by
  unfold remoteRanksWithNe
  refine List.Nodup.map ?_ (List.nodup_attach.mpr (remoteRanks_nodup g dst))
  intro ⟨a, ha⟩ ⟨b, hb⟩ h
  dsimp only at h
  exact Subtype.ext (Subtype.mk.inj h)

theorem remoteRanksWithNe_length (g : GlobalShape) (dst : Fin g.w) :
    (remoteRanksWithNe g dst).length = (remoteRanks g dst).length := by
  simp [remoteRanksWithNe]

/-- Unsigned (#1575). Actual producer CTA started in `g.t07Launch` for delivering remote shard
`src ≠ dst` to destination rank `dst`, matching `g.t07Launch`'s exact three-way routing:
- same node (`src / l = dst / l`): `g.intraAgent src dst = ⟨src, [dst, 1]⟩`,
- cross-node direct (`src % l = dst % l`): `g.k18Agent src (g.k18Idx dst src hnode hloc)`,
- cross-node relayed: `g.relayPutAgent src dst = ⟨relayRank, [src * w + dst, 4]⟩`. -/
def t07WriterCta (g : GlobalShape) (dst src : Fin g.w) (_hne : src ≠ dst) : Cta :=
  if hnode : src.val / g.l = dst.val / g.l then
    ⟨src.val, [dst.val, 1]⟩
  else if hloc : src.val % g.l = dst.val % g.l then
    ⟨src.val, [(g.k18Idx dst src hnode hloc).val, 0]⟩
  else
    ⟨(RelayOrder.relayRank g.n g.l g.posL dst src).val, [src.val * g.w + dst.val, 4]⟩

/-- Unsigned (#1575). The initiating `T07PC` at which `t07WriterCta g dst src hne` emits its
`putmem_signal_block` transfer (`copyTransfer`) targeting rank `dst` in `g.t07Launch`. -/
def t07WriterInitPC (g : GlobalShape) (dst src : Fin g.w) (_hne : src ≠ dst) : T07PC :=
  if src.val / g.l = dst.val / g.l then .intraStart
  else if src.val % g.l = dst.val % g.l then .k18Start
  else .relayPut

/-- Consumer CTA on rank `dst` with program ID `pid` (exact CTA of `g.k17Agent dst pid`). -/
def t07ReceiverCta {g : GlobalShape} (dst : Fin g.w) (pid : Fin g.activeCtas) : Cta :=
  ⟨dst.val, [pid.val, 2]⟩

/-- Unsigned (#1575). Exact identity between `t07WriterCta` and `GlobalShape.sliceWriter` on
every remote pair `src ≠ dst`. -/
theorem t07WriterCta_eq_sliceWriter (g : GlobalShape) (dst src : Fin g.w) (hne : src ≠ dst) :
    Agent.cta (t07WriterCta g dst src hne) = g.sliceWriter dst src := by
  unfold t07WriterCta
  split_ifs with hnode hloc
  · exact (g.sliceWriter_directIntra hnode hne).symm
  · have hp : RelayOrder.writerPath g.n g.l g.posL dst src = .directK18 := by
      unfold RelayOrder.writerPath
      split_ifs with h1
      · exact absurd h1 hne
      · rfl
    unfold GlobalShape.sliceWriter
    split <;> rename_i h
    · rw [hp] at h; cases h
    · rw [hp] at h; cases h
    · rfl
    · rw [hp] at h; cases h
  · exact (g.sliceWriter_relayed hnode hloc).symm

/-- Unsigned (#1575). Explicit three-way route characterization for `t07WriterCta` and
`t07WriterInitPC`. -/
theorem t07WriterCta_route_cases (g : GlobalShape) (dst src : Fin g.w) (hne : src ≠ dst) :
    (∀ (_hnode : src.val / g.l = dst.val / g.l),
      Agent.cta (t07WriterCta g dst src hne) = g.intraAgent src dst ∧
      t07WriterInitPC g dst src hne = .intraStart) ∧
    (∀ (hnode : src.val / g.l ≠ dst.val / g.l) (hloc : src.val % g.l = dst.val % g.l),
      Agent.cta (t07WriterCta g dst src hne) = g.k18Agent src (g.k18Idx dst src hnode hloc) ∧
      t07WriterInitPC g dst src hne = .k18Start) ∧
    (∀ (_hnode : src.val / g.l ≠ dst.val / g.l) (_hloc : src.val % g.l ≠ dst.val % g.l),
      Agent.cta (t07WriterCta g dst src hne) = g.relayPutAgent src dst ∧
      t07WriterInitPC g dst src hne = .relayPut) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hnode
    simp [t07WriterCta, t07WriterInitPC, hnode, GlobalShape.intraAgent]
  · intro hnode hloc
    simp [t07WriterCta, t07WriterInitPC, hnode, hloc, GlobalShape.k18Agent]
  · intro hnode hloc
    simp [t07WriterCta, t07WriterInitPC, hnode, hloc, GlobalShape.relayPutAgent]

/-- Unsigned (#1575). Every `t07WriterCta` producer CTA is genuinely started in `g.t07Launch w`. -/
theorem t07WriterCta_started (g : GlobalShape) (w : CellWrites) (dst src : Fin g.w)
    (hne : src ≠ dst) :
    ((g.t07Launch w).start (.cta (t07WriterCta g dst src hne))).isSome = Bool.true := by
  unfold t07WriterCta
  split_ifs with hnode hloc
  · change ((g.t07Launch w).start (g.intraAgent src dst)).isSome = Bool.true
    simp [GlobalShape.t07Launch, g.classify_intra src dst hnode hne]
  · change ((g.t07Launch w).start (g.k18Agent src (g.k18Idx dst src hnode hloc))).isSome = Bool.true
    simp [GlobalShape.t07Launch, g.classify_k18]
  · change ((g.t07Launch w).start (g.relayPutAgent src dst)).isSome = Bool.true
    simp [GlobalShape.t07Launch, g.classify_relayPut src dst hnode hloc]

/-- Unsigned (#1575). Every K17 consumer CTA `t07ReceiverCta dst pid` is genuinely started in
`g.t07Launch w`. -/
theorem t07ReceiverCta_started (g : GlobalShape) (w : CellWrites) (dst : Fin g.w)
    (pid : Fin g.activeCtas) :
    ((g.t07Launch w).start (.cta (t07ReceiverCta dst pid))).isSome = Bool.true := by
  change ((g.t07Launch w).start (g.k17Agent dst pid)).isSome = Bool.true
  simp [GlobalShape.t07Launch, g.classify_k17]

/-- Unsigned (#1575). Distinct remote shards `src₁ ≠ src₂` map to distinct `t07WriterCta`
producer CTAs (even when two routes such as `intraAgent` and `relayPutAgent` share a rank). -/
theorem t07WriterCta_inj (g : GlobalShape) (dst : Fin g.w)
    {src₁ src₂ : Fin g.w} (hne₁ : src₁ ≠ dst) (hne₂ : src₂ ≠ dst)
    (heq : t07WriterCta g dst src₁ hne₁ = t07WriterCta g dst src₂ hne₂) :
    src₁ = src₂ := by
  unfold t07WriterCta at heq
  split_ifs at heq
  · exact Fin.ext (congrArg Cta.rank heq)
  · have hpid := congrArg Cta.pid heq; simp at hpid
  · have hpid := congrArg Cta.pid heq; simp at hpid
  · have hpid := congrArg Cta.pid heq; simp at hpid
  · exact Fin.ext (congrArg Cta.rank heq)
  · have hpid := congrArg Cta.pid heq; simp at hpid
  · have hpid := congrArg Cta.pid heq; simp at hpid
  · have hpid := congrArg Cta.pid heq; simp at hpid
  · have hpid := congrArg Cta.pid heq
    simp only [List.cons.injEq, and_true] at hpid
    have hmul : src₁.val * g.w = src₂.val * g.w := by omega
    exact Fin.ext (Nat.eq_of_mul_eq_mul_right g.posW hmul)

/-- Unsigned (#1575). No `t07WriterCta` producer CTA ever collides with any K17 consumer CTA. -/
theorem t07WriterCta_ne_k17 (g : GlobalShape) (dst src dst' : Fin g.w) (hne : src ≠ dst)
    (pid : Fin g.activeCtas) :
    t07WriterCta g dst src hne ≠ t07ReceiverCta dst' pid := by
  unfold t07WriterCta t07ReceiverCta
  split_ifs <;> intro h <;> (have hpid := congrArg Cta.pid h; simp at hpid)

theorem t07WriterCta_pid_length (g : GlobalShape) (dst src : Fin g.w) (hne : src ≠ dst) :
    (t07WriterCta g dst src hne).pid.length = 2 := by
  unfold t07WriterCta
  split_ifs <;> rfl

/-- Unsigned (#1575). In `g.t07Launch w`, every `t07WriterCta` emits the exact
`putmem_signal_block` transfer (`g.sliceTransfer dst src`, an instance of `g.copyTransfer`)
at its initiating PC (`.intraStart` / `.k18Start` / `.relayPut`), with destination cells
`g.sliceCells dst src`, signal word `g.readyCell dst src`, op `.set`, value `g.value`, and
mode `.shmem .release`. -/
theorem t07WriterCta_emits_copyTransfer (g : GlobalShape) (w : CellWrites)
    (dst src : Fin g.w) (hne : src ≠ dst) (σ : DistState) :
    ∃ tr nextPc,
      ((g.t07Launch w).program (.cta (t07WriterCta g dst src hne))).next
          (t07WriterInitPC g dst src hne) σ =
        .emitGroup ⟨.cta (t07WriterCta g dst src hne), .initiate tr, .noValue⟩ []
          (fun _ => nextPc) ∧
      tr = g.sliceTransfer dst src ∧
      tr.dst = g.sliceCells dst.val src.val ∧
      tr.completion =
        some ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ := by
  unfold t07WriterCta t07WriterInitPC
  split_ifs with hnode hloc
  · have hcls := g.classify_intra src dst hnode hne
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .directIntra := by
      unfold RelayOrder.writerPath
      split_ifs with h1
      · exact absurd h1 hne
      · rfl
    have htr : g.copyTransfer src.val src.val dst.val = g.sliceTransfer dst src := by
      unfold GlobalShape.sliceTransfer; rw [hpath]
    refine ⟨g.copyTransfer src.val src.val dst.val, .intraDone, ?_, htr, rfl, rfl⟩
    change ((g.t07Launch w).program (g.intraAgent src dst)).next .intraStart σ = _
    simp only [GlobalShape.t07Launch, hcls, GlobalShape.intraProgram]
    rfl
  · let i := g.k18Idx dst src hnode hloc
    have hcls := g.classify_k18 src i
    have hpeer := g.k18Idx_peer dst src hnode hloc
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .directK18 := by
      unfold RelayOrder.writerPath
      split_ifs with h1
      · exact absurd h1 hne
      · rfl
    have htr : g.copyTransfer src.val src.val dst.val = g.sliceTransfer dst src := by
      unfold GlobalShape.sliceTransfer; rw [hpath]
    refine ⟨g.copyTransfer src.val src.val dst.val, .k18Done, ?_, htr, rfl, rfl⟩
    change ((g.t07Launch w).program (g.k18Agent src i)).next .k18Start σ = _
    simp only [GlobalShape.t07Launch, hcls, GlobalShape.k18Program, i, hpeer]
    rfl
  · let relay := RelayOrder.relayRank g.n g.l g.posL dst src
    have hcls := g.classify_relayPut src dst hnode hloc
    have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
      unfold RelayOrder.writerPath
      split_ifs with h1
      · exact absurd h1 hne
      · rfl
    have htr : g.copyTransfer relay.val src.val dst.val = g.sliceTransfer dst src := by
      unfold GlobalShape.sliceTransfer; rw [hpath]
    refine ⟨g.copyTransfer relay.val src.val dst.val, .relayPutDone, ?_, htr, rfl, rfl⟩
    change ((g.t07Launch w).program (g.relayPutAgent src dst)).next .relayPut σ = _
    simp only [GlobalShape.t07Launch, hcls, GlobalShape.relayPutProgram, relay]
    rfl

/-! ### Section 2: K17 persistent tile ownership and chunk-layout constructions -/

/-- All local `B` operand cells on rank `dst` in row-major `[N, K]` offset order. -/
def t07BCells (g : GlobalShape) (dst : Fin g.w) : List Addr :=
  (List.range (g.N * g.K)).map fun off => ⟨.global dst.val, "B", off⟩

/-- Output `C` cells on rank `dst` for all rows belonging to source shard `src` (`rows × N`). -/
def t07ShardOutputs (g : GlobalShape) (dst src : Fin g.w) : List Addr :=
  (List.range (g.rows * g.N)).map fun off =>
    g.cCell dst.val (src.val * g.rows + off / g.N) (off % g.N)

/-- Exact payload `(Addr × MemCell)` list for remote shard `src` on rank `dst`, pairing
T07's `g.sliceCells dst src` with `g.slicePayload aIn src`. -/
def t07ShardPayload (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ) (dst src : Fin g.w) :
    List (Addr × MemCell) :=
  (g.sliceCells dst.val src.val).zip (g.slicePayload aIn src.val)

/-- Unsigned (#1575). Decidable K17 persistent-turn ownership predicate: CTA `pid` on rank `dst`
owns output coordinate `(r, col)` iff some turn `turn < ctaTurns pid` visits the `(bm × bn)`
tile `(r / bm, col / bn)` in `PersistentTurns`. -/
def k17PidOwnsCoord (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (r col : Nat) : Bool :=
  (List.range ((g.shape dst).ctaTurns pid.val)).any fun turn =>
    let t := (g.shape dst).tileId pid.val turn
    decide ((g.shape dst).physRow t = r / g.bm ∧ (g.shape dst).colTile t = col / g.bn)

theorem k17PidOwnsCoord_iff (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (r col : Nat) :
    k17PidOwnsCoord g dst pid r col = Bool.true ↔
      ∃ turn < (g.shape dst).ctaTurns pid.val,
        (g.shape dst).physRow ((g.shape dst).tileId pid.val turn) = r / g.bm ∧
        (g.shape dst).colTile ((g.shape dst).tileId pid.val turn) = col / g.bn := by
  simp [k17PidOwnsCoord, List.any_eq_true, List.mem_range]

/-- Unsigned (#1575). Exact equivalence between `k17PidOwnsCoord` and K17's
`PersistentTurns.Shape.tileWriteSet` across all turns of CTA `pid`. -/
theorem k17PidOwnsCoord_iff_tileWriteSet (g : GlobalShape) (dst : Fin g.w)
    (pid : Fin g.activeCtas) {r col : Nat} (hr : r < g.M) (hcol : col < g.N) :
    k17PidOwnsCoord g dst pid r col = Bool.true ↔
      ∃ turn < (g.shape dst).ctaTurns pid.val,
        (("C" : RegionName), r * g.N + col) ∈
          (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val turn) := by
  rw [k17PidOwnsCoord_iff]
  constructor
  · rintro ⟨turn, hturn, hpr, hpc⟩
    refine ⟨turn, hturn, rfl, r, col, rfl, ?_, ?_, hr, ?_, ?_, hcol⟩
    · change (g.shape dst).physRow ((g.shape dst).tileId pid.val turn) * g.bm ≤ r
      rw [hpr, Nat.mul_comm]; exact Nat.mul_div_le r g.bm
    · change r < (g.shape dst).physRow ((g.shape dst).tileId pid.val turn) * g.bm + g.bm
      rw [hpr]
      have hdm := Nat.div_add_mod r g.bm
      have hml := Nat.mod_lt r g.posBM
      rw [Nat.mul_comm] at hdm; omega
    · change (g.shape dst).colTile ((g.shape dst).tileId pid.val turn) * g.bn ≤ col
      rw [hpc, Nat.mul_comm]; exact Nat.mul_div_le col g.bn
    · change col < (g.shape dst).colTile ((g.shape dst).tileId pid.val turn) * g.bn + g.bn
      rw [hpc]
      have hdm := Nat.div_add_mod col g.bn
      have hml := Nat.mod_lt col g.posBN
      rw [Nat.mul_comm] at hdm; omega
  · rintro ⟨turn, hturn, -, r', col', hoff, hrm1, hrm2, _, hcn1, hcn2, hcol'⟩
    have hcol'N : col' < g.N := hcol'
    change r * g.N + col = r' * g.N + col' at hoff
    have hrEq : r = r' := by
      have hq1 : (r * g.N + col) / g.N = r := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol, Nat.zero_add]
      have hq2 : (r' * g.N + col') / g.N = r' := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol'N, Nat.zero_add]
      have hd := congrArg (· / g.N) hoff; dsimp only at hd; rw [hq1, hq2] at hd; exact hd
    have hcEq : col = col' := by
      have hm1 : (r * g.N + col) % g.N = col := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
      have hm2 : (r' * g.N + col') % g.N = col' := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol'N]
      have hm := congrArg (· % g.N) hoff; dsimp only at hm; rw [hm1, hm2] at hm; exact hm
    subst hrEq; subst hcEq
    refine ⟨turn, hturn, ?_, ?_⟩
    · change (g.shape dst).physRow ((g.shape dst).tileId pid.val turn) * g.bm ≤ r at hrm1
      change r < (g.shape dst).physRow ((g.shape dst).tileId pid.val turn) * g.bm + g.bm at hrm2
      have ha := (Nat.le_div_iff_mul_le g.posBM).mpr hrm1
      have hb : r / g.bm < (g.shape dst).physRow ((g.shape dst).tileId pid.val turn) + 1 :=
        (Nat.div_lt_iff_lt_mul g.posBM).mpr (by rw [Nat.add_mul, one_mul]; exact hrm2)
      omega
    · change (g.shape dst).colTile ((g.shape dst).tileId pid.val turn) * g.bn ≤ col at hcn1
      change col < (g.shape dst).colTile ((g.shape dst).tileId pid.val turn) * g.bn + g.bn at hcn2
      have ha := (Nat.le_div_iff_mul_le g.posBN).mpr hcn1
      have hb : col / g.bn < (g.shape dst).colTile ((g.shape dst).tileId pid.val turn) + 1 :=
        (Nat.div_lt_iff_lt_mul g.posBN).mpr (by rw [Nat.add_mul, one_mul]; exact hcn2)
      omega

/-- Unsigned (#1575). Local shard offsets `off ∈ [0, rows * N)` whose output cell `(src * rows +
off / N, off % N)` belongs to a tile visited by K17 CTA `pid` on rank `dst`. -/
def t07PidShardOffs (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (src : Fin g.w) : List Nat :=
  (List.range (g.rows * g.N)).filter fun off =>
    k17PidOwnsCoord g dst pid (src.val * g.rows + off / g.N) (off % g.N)

/-- Unsigned (#1575). Exact subset of remote-shard `C[dst]` output cells owned by K17 CTA
`pid` for source shard `src` in `PersistentTurns`. -/
def t07PidShardOutputs (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (src : Fin g.w) : List Addr :=
  (t07PidShardOffs g dst pid src).map fun off =>
    g.cCell dst.val (src.val * g.rows + off / g.N) (off % g.N)

/-- Unsigned (#1575). Per-CTA K17 remote shard chunk for destination rank `dst`, K17 CTA `pid`,
and remote shard `src ≠ dst`: published by the ACTUAL `g.t07Launch` producer
`t07WriterCta g dst src hne`, synchronized via `g.readyCell dst src` (`cmp g.value`,
`.shmem .release`/`.shmem .acquire`), and writing the exact `gemmSum` FP16 dot products on CTA
`pid`'s persistent-turn output cells `t07PidShardOutputs g dst pid src`. -/
def t07PidShardChunk (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (src : Fin g.w) (hne : src ≠ dst) (cmp : Cmp) :
    MultiChunk where
  publisher := t07WriterCta g dst src hne
  flag := g.readyCell dst.val src.val
  waitCmp := cmp
  waitVal := g.value
  releaseMode := .shmem .release
  acquireMode := .shmem .acquire
  payload := t07ShardPayload g aIn dst src
  inputs := t07BCells g dst
  outputs := t07PidShardOutputs g dst pid src
  value := fun payload ins _ i =>
    let off := (t07PidShardOffs g dst pid src).getD i.val 0
    let r := off / g.N
    let col := off % g.N
    MemCell.of .fp16 (some (gemmSum
      (fun k => cellToReal (payload.getD (r * g.K + k) (MemCell.of .fp16 none)))
      (fun k => cellToReal (ins.getD (col * g.K + k) (MemCell.of .fp16 none)))
      g.K))

/-- Unsigned (#1575). Per-CTA K17 persistent tile-split `MultiLayout` for destination rank `dst`
and K17 CTA `pid`: all `g.w - 1` concurrent remote producers are actual started `g.t07Launch`
writers (`t07WriterCta`), the receiver is `g.k17Agent dst pid`, and each chunk writes exactly
the persistent-turn `C[dst]` cells owned by CTA `pid` for that remote shard. -/
def t07K17PidLayout (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) : MultiLayout where
  producers := (remoteRanksWithNe g dst).map fun s => t07WriterCta g dst s.1 s.2
  receiver := t07ReceiverCta dst pid
  chunks := (remoteRanksWithNe g dst).map fun s => t07PidShardChunk g aIn dst pid s.1 s.2 cmp

/-- Unsigned (#1575). Whole-shard remote chunk (using actual `g.t07Launch` producer
`t07WriterCta g dst src hne`) computing all `rows × N` output cells of shard `src`. -/
def t07ShardChunk (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (hne : src ≠ dst) (cmp : Cmp) : MultiChunk where
  publisher := t07WriterCta g dst src hne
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

/-- Unsigned (#1575). Whole-receiver multi-producer T07 layout using actual `g.t07Launch`
writers (`t07WriterCta`) and consumer CTA `g.k17Agent dst pid` computing all remote rows of
`C[dst]`. -/
def t07ReceiverLayout (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) : MultiLayout where
  producers := (remoteRanksWithNe g dst).map fun s => t07WriterCta g dst s.1 s.2
  receiver := t07ReceiverCta dst pid
  chunks := (remoteRanksWithNe g dst).map fun s => t07ShardChunk g aIn dst s.1 s.2 cmp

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

/-- Unsigned (#1575). Observation of the exact remote-shard `C[dst]` cells owned by K17 CTA
`pid` in `PersistentTurns`. -/
def observePidRemoteC (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (m : Addr → MemCell) :
    (src : Fin g.w) → src ≠ dst → (r : Fin g.rows) → (col : Fin g.N) →
      k17PidOwnsCoord g dst pid (src.val * g.rows + r.val) col.val = Bool.true → MemCell :=
  fun src _ r col _ => m (g.cCell dst.val (src.val * g.rows + r.val) col.val)

/-- Unsigned (#1575). Signed S7.1 `allGatherGemm` specification restricted to the exact
remote-shard `C[dst]` cells owned by K17 CTA `pid` in `PersistentTurns`. -/
def specPidRemoteC (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) :
    (src : Fin g.w) → src ≠ dst → (r : Fin g.rows) → (col : Fin g.N) →
      k17PidOwnsCoord g dst pid (src.val * g.rows + r.val) col.val = Bool.true → MemCell :=
  fun src hsrc r col _ => specRemoteC g aIn bIn dst src hsrc r col

/-! ### Section 3: Direct bridge to T07's compiled front end & K17 persistent tile partition -/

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

/-- Unsigned (#1575). Front-end agent bridge: the receiver CTA is `g.k17Agent dst pid` and
every producer CTA in `t07K17PidLayout` / `t07ReceiverLayout` is the actual started
`g.sliceWriter dst src` CTA of `g.t07Launch`. -/
theorem t07K17PidLayout_agents_eq_t07 (g : GlobalShape) (w : CellWrites)
    (dst src : Fin g.w) (hne : src ≠ dst) (pid : Fin g.activeCtas) :
    Agent.cta (t07ReceiverCta dst pid) = g.k17Agent dst pid ∧
    Agent.cta (t07WriterCta g dst src hne) = g.sliceWriter dst src ∧
    ((g.t07Launch w).start (.cta (t07ReceiverCta dst pid))).isSome = Bool.true ∧
    ((g.t07Launch w).start (.cta (t07WriterCta g dst src hne))).isSome = Bool.true :=
  ⟨rfl, t07WriterCta_eq_sliceWriter g dst src hne,
   t07ReceiverCta_started g w dst pid, t07WriterCta_started g w dst src hne⟩

/-- Unsigned (#1575). Front-end wait-event bridge for `t07K17PidLayout`: for `cmp = .eq`,
`awaitChunk` emits the EXACT `.shmem .acquire` wait event `(g.shape dst).waitEvent src.val`
lowered from the quoted `repairedConsumer` body (`PersistentTurns.prepare_start` /
`prepare_next_wait`). For `cmp = .ge`, it emits the exact `.ge` threshold wait on the same
flag, `g.value`, and mode. -/
theorem t07K17PidLayout_wait_eq_frontend (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (src : Fin g.w) (hne : src ≠ dst)
    (before : List MultiChunk) :
    (awaitChunk (t07PidShardChunk g aIn dst pid src hne .eq) before).issue =
      some ((g.shape dst).waitEvent src.val, .noValue) ∧
    (awaitChunk (t07PidShardChunk g aIn dst pid src hne .ge) before).issue =
      some (.wait (.word (g.readyCell dst.val src.val)) .ge g.value (.shmem .acquire), .noValue) :=
  ⟨rfl, rfl⟩

/-- Unsigned (#1575). Front-end wait-event bridge for `t07ReceiverLayout`. -/
theorem t07ReceiverLayout_wait_eq_frontend (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (hne : src ≠ dst) (before : List MultiChunk) :
    (awaitChunk (t07ShardChunk g aIn dst src hne .eq) before).issue =
      some ((g.shape dst).waitEvent src.val, .noValue) ∧
    (awaitChunk (t07ShardChunk g aIn dst src hne .ge) before).issue =
      some (.wait (.word (g.readyCell dst.val src.val)) .ge g.value (.shmem .acquire), .noValue) :=
  ⟨rfl, rfl⟩

/-- Unsigned (#1575). Front-end producer bridge for `t07K17PidLayout`: each chunk's payload
addresses, payload cells, and `.shmem .release` completion bump match the exact `sliceTransfer`
emitted by `t07WriterCta g dst src hne` in `g.t07Launch`. -/
theorem t07K17PidLayout_publish_eq_copyTransfer (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (src : Fin g.w) (hne : src ≠ dst) (cmp : Cmp) :
    let c := t07PidShardChunk g aIn dst pid src hne cmp
    c.payload.map Prod.fst = (g.sliceTransfer dst src).dst ∧
    c.payload.map Prod.snd = g.slicePayload aIn src.val ∧
    some (⟨.word c.flag, .set, c.waitVal, c.releaseMode⟩ : Bump) =
      (g.sliceTransfer dst src).completion :=
  ⟨(t07ShardPayload_fst g aIn dst src).trans (g.sliceTransfer_dst dst src).symm,
   t07ShardPayload_snd g aIn dst src,
   (g.sliceTransfer_completion dst src).symm⟩

/-- Unsigned (#1575). Front-end producer bridge for `t07ReceiverLayout`. -/
theorem t07ReceiverLayout_publish_eq_copyTransfer (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (hne : src ≠ dst) (cmp : Cmp) :
    let c := t07ShardChunk g aIn dst src hne cmp
    c.payload.map Prod.fst = (g.sliceTransfer dst src).dst ∧
    c.payload.map Prod.snd = g.slicePayload aIn src.val ∧
    some (⟨.word c.flag, .set, c.waitVal, c.releaseMode⟩ : Bump) =
      (g.sliceTransfer dst src).completion :=
  ⟨(t07ShardPayload_fst g aIn dst src).trans (g.sliceTransfer_dst dst src).symm,
   t07ShardPayload_snd g aIn dst src,
   (g.sliceTransfer_completion dst src).symm⟩

/-- Exact membership characterization of `t07PidShardOutputs` on shard `src` coordinates. -/
theorem t07PidShardOutputs_mem_iff (g : GlobalShape) (dst : Fin g.w) (pid : Fin g.activeCtas)
    (src : Fin g.w) {r col : Nat} (hr : r < g.rows) (hcol : col < g.N) :
    g.cCell dst.val (src.val * g.rows + r) col ∈ t07PidShardOutputs g dst pid src ↔
      k17PidOwnsCoord g dst pid (src.val * g.rows + r) col = Bool.true := by
  unfold t07PidShardOutputs t07PidShardOffs
  simp only [List.mem_map, List.mem_filter, List.mem_range]
  constructor
  · rintro ⟨off, ⟨hoff, hown⟩, heq⟩
    have hcell := congrArg Addr.offset heq
    simp only [GlobalShape.cCell] at hcell
    have hmod : off % g.N < g.N := Nat.mod_lt off g.posN
    have hrow : src.val * g.rows + off / g.N = src.val * g.rows + r := by
      have hq1 : ((src.val * g.rows + off / g.N) * g.N + off % g.N) / g.N =
          src.val * g.rows + off / g.N := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hmod, Nat.zero_add]
      have hq2 : ((src.val * g.rows + r) * g.N + col) / g.N = src.val * g.rows + r := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol, Nat.zero_add]
      rw [← hq1, hcell, hq2]
    have hcolEq : off % g.N = col := by
      have hm1 : ((src.val * g.rows + off / g.N) * g.N + off % g.N) % g.N = off % g.N := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hmod]
      have hm2 : ((src.val * g.rows + r) * g.N + col) % g.N = col := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
      rw [← hm1, hcell, hm2]
    rwa [hrow, hcolEq] at hown
  · intro hown
    refine ⟨r * g.N + col, ⟨?_, ?_⟩, ?_⟩
    · have hle : (r + 1) * g.N ≤ g.rows * g.N := Nat.mul_le_mul_right g.N hr
      rw [Nat.add_mul, one_mul] at hle; omega
    · have hdiv : (r * g.N + col) / g.N = r := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol, Nat.zero_add]
      have hmod : (r * g.N + col) % g.N = col := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
      rwa [hdiv, hmod]
    · have hdiv : (r * g.N + col) / g.N = r := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol, Nat.zero_add]
      have hmod : (r * g.N + col) % g.N = col := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
      rw [hdiv, hmod]

/-- Unsigned (#1575). Direct tie to `PersistentTurns.Shape.tileWriteSet`: a shard-`src` output
cell belongs to `t07PidShardOutputs g dst pid src` iff it lies in the K17 write footprint
`tileWriteSet` of some turn `turn < ctaTurns pid` of CTA `pid`. -/
theorem t07PidShardOutputs_iff_tileWriteSet (g : GlobalShape) (dst : Fin g.w)
    (pid : Fin g.activeCtas) (src : Fin g.w) {r col : Nat} (hr : r < g.rows) (hcol : col < g.N) :
    g.cCell dst.val (src.val * g.rows + r) col ∈ t07PidShardOutputs g dst pid src ↔
      ∃ turn < (g.shape dst).ctaTurns pid.val,
        (("C" : RegionName), (src.val * g.rows + r) * g.N + col) ∈
          (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val turn) := by
  have hrowLt : src.val * g.rows + r < g.M := by
    have h1 : (src.val + 1) * g.rows ≤ g.w * g.rows := Nat.mul_le_mul_right g.rows src.isLt
    rw [Nat.add_mul, one_mul] at h1; unfold GlobalShape.M; omega
  rw [t07PidShardOutputs_mem_iff g dst pid src hr hcol,
    k17PidOwnsCoord_iff_tileWriteSet g dst pid hrowLt hcol]

/-- Unsigned (#1575). **Exact K17 persistent tile partition across CTAs:**
1. **Coverage:** every remote-shard output cell `g.cCell dst (src * rows + r) col`
   (`src ≠ dst`, `r < rows`, `col < N`) belongs to `t07PidShardOutputs g dst pid src` for some
   active K17 CTA `pid : Fin g.activeCtas`.
2. **Disjointness:** distinct K17 CTAs `pid₁ ≠ pid₂` own disjoint remote output cells on every
   shard `src`. -/
theorem t07K17PidLayout_outputs_partition_remote (g : GlobalShape) (dst : Fin g.w) :
    (∀ (src : Fin g.w), src ≠ dst → ∀ r < g.rows, ∀ col < g.N,
      ∃ pid : Fin g.activeCtas,
        g.cCell dst.val (src.val * g.rows + r) col ∈ t07PidShardOutputs g dst pid src) ∧
    (∀ (pid₁ pid₂ : Fin g.activeCtas), pid₁ ≠ pid₂ →
      ∀ (src : Fin g.w) (p : Addr),
        p ∈ t07PidShardOutputs g dst pid₁ src →
        p ∈ t07PidShardOutputs g dst pid₂ src → False) := by
  constructor
  · intro src _ r hr col hcol
    have hrowLt : src.val * g.rows + r < g.M := by
      have h1 : (src.val + 1) * g.rows ≤ g.w * g.rows := Nat.mul_le_mul_right g.rows src.isLt
      rw [Nat.add_mul, one_mul] at h1; unfold GlobalShape.M; omega
    obtain ⟨pid, turn, i, j, hturn, hrEq, hcEq⟩ := g.tile_covers_coord dst hrowLt hcol
    refine ⟨pid, (t07PidShardOutputs_mem_iff g dst pid src hr hcol).mpr ?_⟩
    rw [k17PidOwnsCoord_iff]
    refine ⟨turn, hturn, ?_, ?_⟩
    · change (g.shape dst).physRow ((g.shape dst).tileId pid.val turn) * g.bm + i.val =
          src.val * g.rows + r at hrEq
      rw [← hrEq, Nat.add_comm, Nat.add_mul_div_right _ _ g.posBM,
        Nat.div_eq_of_lt i.isLt, Nat.zero_add]
    · change (g.shape dst).colTile ((g.shape dst).tileId pid.val turn) * g.bn + j.val =
          col at hcEq
      rw [← hcEq, Nat.add_comm, Nat.add_mul_div_right _ _ g.posBN,
        Nat.div_eq_of_lt j.isLt, Nat.zero_add]
  · intro pid₁ pid₂ hne src p h1 h2
    unfold t07PidShardOutputs t07PidShardOffs at h1 h2
    simp only [List.mem_map, List.mem_filter, List.mem_range] at h1 h2
    obtain ⟨off₁, ⟨hoff₁, hown₁⟩, rfl⟩ := h1
    obtain ⟨off₂, ⟨hoff₂, hown₂⟩, heq⟩ := h2
    have hcol₁ : off₁ % g.N < g.N := Nat.mod_lt off₁ g.posN
    have hcol₂ : off₂ % g.N < g.N := Nat.mod_lt off₂ g.posN
    have hr₁ : off₁ / g.N < g.rows := (Nat.div_lt_iff_lt_mul g.posN).mpr hoff₁
    have hrow₁Lt : src.val * g.rows + off₁ / g.N < g.M := by
      have h1' : (src.val + 1) * g.rows ≤ g.w * g.rows := Nat.mul_le_mul_right g.rows src.isLt
      rw [Nat.add_mul, one_mul] at h1'; unfold GlobalShape.M; omega
    have hoffEq := congrArg Addr.offset heq
    simp only [GlobalShape.cCell] at hoffEq
    have hrowEq : src.val * g.rows + off₂ / g.N = src.val * g.rows + off₁ / g.N := by
      have hq1 : ((src.val * g.rows + off₂ / g.N) * g.N + off₂ % g.N) / g.N =
          src.val * g.rows + off₂ / g.N := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol₂, Nat.zero_add]
      have hq2 : ((src.val * g.rows + off₁ / g.N) * g.N + off₁ % g.N) / g.N =
          src.val * g.rows + off₁ / g.N := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol₁, Nat.zero_add]
      rw [← hq1, hoffEq, hq2]
    have hcolEq : off₂ % g.N = off₁ % g.N := by
      have hm1 : ((src.val * g.rows + off₂ / g.N) * g.N + off₂ % g.N) % g.N = off₂ % g.N := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol₂]
      have hm2 : ((src.val * g.rows + off₁ / g.N) * g.N + off₁ % g.N) % g.N = off₁ % g.N := by
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol₁]
      rw [← hm1, hoffEq, hm2]
    rw [hrowEq, hcolEq] at hown₂
    obtain ⟨turn₁, ht1, hw1⟩ :=
      (k17PidOwnsCoord_iff_tileWriteSet g dst pid₁ hrow₁Lt hcol₁).mp hown₁
    obtain ⟨turn₂, ht2, hw2⟩ :=
      (k17PidOwnsCoord_iff_tileWriteSet g dst pid₂ hrow₁Lt hcol₁).mp hown₂
    have htid1Lt : (g.shape dst).tileId pid₁.val turn₁ < g.total :=
      (g.shape dst).tile_lt_total pid₁.isLt ht1
    have htid2Lt : (g.shape dst).tileId pid₂.val turn₂ < g.total :=
      (g.shape dst).tile_lt_total pid₂.isLt ht2
    have htidNe : (g.shape dst).tileId pid₁.val turn₁ ≠ (g.shape dst).tileId pid₂.val turn₂ := by
      intro htidEq
      have hp1 : pid₁.val < g.sms.val := lt_of_lt_of_le pid₁.isLt (min_le_left ..)
      have hp2 : pid₂.val < g.sms.val := lt_of_lt_of_le pid₂.isLt (min_le_left ..)
      have hm1 : (pid₁.val + turn₁ * g.sms.val) % g.sms.val = pid₁.val := by
        rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp1]
      have hm2 : (pid₂.val + turn₂ * g.sms.val) % g.sms.val = pid₂.val := by
        rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp2]
      have hm := congrArg (· % g.sms.val) htidEq
      change (pid₁.val + turn₁ * g.sms.val) % g.sms.val =
          (pid₂.val + turn₂ * g.sms.val) % g.sms.val at hm
      rw [hm1, hm2] at hm
      exact hne (Fin.ext hm)
    exact g.tileWriteSet_disjoint dst htid1Lt htid2Lt htidNe hw1 hw2

/-! ### Section 4: Layout validity (`MultiLayout.Valid`) -/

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

private theorem t07PidShardOutputs_nodup (g : GlobalShape) (dst : Fin g.w)
    (pid : Fin g.activeCtas) (src : Fin g.w) :
    (t07PidShardOutputs g dst pid src).Nodup := by
  unfold t07PidShardOutputs t07PidShardOffs
  refine List.Nodup.map ?_ (List.nodup_range.filter _)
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

private theorem t07PidShardOutputs_subset_shard {g : GlobalShape} {dst : Fin g.w}
    {pid : Fin g.activeCtas} {src : Fin g.w} {p : Addr}
    (hp : p ∈ t07PidShardOutputs g dst pid src) :
    p ∈ t07ShardOutputs g dst src := by
  unfold t07PidShardOutputs t07PidShardOffs at hp
  unfold t07ShardOutputs
  obtain ⟨off, hoff, rfl⟩ := List.mem_map.mp hp
  exact List.mem_map.mpr ⟨off, (List.mem_filter.mp hoff).1, rfl⟩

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

private theorem t07PidShardOutputs_disjoint_src {g : GlobalShape} {dst : Fin g.w}
    {pid : Fin g.activeCtas} {s1 s2 : Fin g.w} (hne : s1 ≠ s2)
    {p : Addr} (h1 : p ∈ t07PidShardOutputs g dst pid s1)
    (h2 : p ∈ t07PidShardOutputs g dst pid s2) : False :=
  t07ShardOutputs_disjoint hne (t07PidShardOutputs_subset_shard h1)
    (t07PidShardOutputs_subset_shard h2)

private theorem t07ShardWords_nodup (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) :
    (g.readyCell dst.val src.val :: (t07ShardPayload g aIn dst src).map Prod.fst).Nodup := by
  simp only [t07ShardPayload_fst, List.nodup_cons]
  refine ⟨?_, sliceCells_nodup g dst.val src.val⟩
  intro hmem
  have hreg := (g.sliceCells_mem_iff dst.val src.val (g.readyCell dst.val src.val)).mp hmem
  exact (by decide : ("ready" : RegionName) ≠ "A") hreg.2.1

private theorem t07ShardWords_disjoint (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) {s1 s2 : Fin g.w} (hne : s1 ≠ s2) :
    List.Disjoint
      (g.readyCell dst.val s1.val :: (t07ShardPayload g aIn dst s1).map Prod.fst)
      (g.readyCell dst.val s2.val :: (t07ShardPayload g aIn dst s2).map Prod.fst) := by
  intro p h1 h2
  simp only [t07ShardPayload_fst, List.mem_cons] at h1 h2
  rcases h1 with rfl | h1 <;> rcases h2 with h2 | h2
  · exact hne (Fin.ext (congrArg Addr.offset h2))
  · have hreg := (g.sliceCells_mem_iff dst.val s2.val _).mp h2
    exact (by decide : ("ready" : RegionName) ≠ "A") hreg.2.1
  · have hreg := (g.sliceCells_mem_iff dst.val s1.val _).mp h1
    have hreg' : ("A" : RegionName) = "ready" := by
      have hr := hreg.2.1; rw [h2] at hr; exact hr.symm
    exact (by decide : ("A" : RegionName) ≠ "ready") hreg'
  · exact g.sliceCells_disjoint (Or.inr (fun h => hne (Fin.ext h))) h1 h2

private theorem t07WriterCta_sub_inj (g : GlobalShape) (dst : Fin g.w) :
    Function.Injective (fun s : { src : Fin g.w // src ≠ dst } => t07WriterCta g dst s.1 s.2) := by
  intro s1 s2 h
  exact Subtype.ext (t07WriterCta_inj g dst s1.2 s2.2 h)

/-- Unsigned (#1575). `t07K17PidLayout` satisfies `MultiLayout.Valid` under ANY ambient launch
environment `env` with canonical writes, symmetric `"A"`/`"ready"` heaps, and 2D grid ranks —
regardless of whether `env.reach` is `.global` or `.ownRank`! -/
theorem t07K17PidLayout_valid {P : Type} (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge)
    (env : Launch P)
    (hcanon : env.cells.put = DistState.putCell)
    (hsymmA : env.symm "A" = Bool.true) (hsymmR : env.symm "ready" = Bool.true)
    (hgrid : ∀ r, env.gridRank r = 2) :
    (t07K17PidLayout g aIn dst pid cmp).Valid env init where
  canonicalWrites := hcanon
  producersNodup := (remoteRanksWithNe_nodup g dst).map (t07WriterCta_sub_inj g dst)
  different := by
    intro hmem
    simp only [t07K17PidLayout, List.mem_map] at hmem
    obtain ⟨s, -, heq⟩ := hmem
    exact t07WriterCta_ne_k17 g dst s.1 dst s.2 pid heq
  chunkPublisher := by
    intro c hc
    simp only [t07K17PidLayout, List.mem_map] at hc ⊢
    obtain ⟨s, hs, rfl⟩ := hc
    exact ⟨s, hs, rfl⟩
  dims := by
    constructor
    · intro p hp
      simp only [t07K17PidLayout, List.mem_map] at hp
      obtain ⟨s, -, rfl⟩ := hp
      rw [hgrid, t07WriterCta_pid_length]
    · simp [t07K17PidLayout, t07ReceiverCta, hgrid]
  waitCondition := by
    intro c hc
    simp only [t07K17PidLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    exact ⟨hcmp, g.valPos⟩
  modeAtomic := by
    intro c hc
    simp only [t07K17PidLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    trivial
  modePairs := by
    intro c hc pv hpv
    simp only [t07K17PidLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    have hmem : pv.1 ∈ g.sliceCells dst.val s.1.val := by
      have hm := List.mem_map_of_mem (f := Prod.fst) hpv
      rwa [show (t07PidShardChunk g aIn dst pid s.1 s.2 cmp).payload.map Prod.fst =
          g.sliceCells dst.val s.1.val from t07ShardPayload_fst g aIn dst s.1] at hm
    have hsp := (g.sliceCells_mem_iff dst.val s.1.val pv.1).mp hmem
    exact ⟨rfl, rfl, Or.inr hsp.1⟩
  fresh := by
    simp only [t07K17PidLayout, List.flatMap_map, List.nodup_flatMap]
    refine ⟨fun s _ => t07ShardWords_nodup g aIn dst s.1, ?_⟩
    exact (remoteRanksWithNe_nodup g dst).imp fun {s1 s2} hne =>
      t07ShardWords_disjoint g aIn dst (fun h => hne (Subtype.ext h))
  separate := by
    intro c hc p hp hpub
    simp only [t07K17PidLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simp only [t07K17PidLayout, List.mem_flatMap, List.mem_map] at hpub
    obtain ⟨d, ⟨s', -, rfl⟩, hdw⟩ := hpub
    have hpReg : p.region = "C" ∨ p.region = "B" := by
      simp only [t07PidShardChunk, List.mem_append] at hp
      rcases hp with ho | hi
      · unfold t07PidShardOutputs at ho
        obtain ⟨off, -, rfl⟩ := List.mem_map.mp ho
        exact .inl rfl
      · unfold t07BCells at hi
        obtain ⟨off, -, rfl⟩ := List.mem_map.mp hi
        exact .inr rfl
    have hdwReg : p.region = "ready" ∨ p.region = "A" := by
      simp only [t07PidShardChunk, t07ShardPayload_fst, List.mem_cons] at hdw
      rcases hdw with rfl | hslice
      · exact .inl rfl
      · exact .inr ((g.sliceCells_mem_iff dst.val s'.1.val p).mp hslice).2.1
    rcases hpReg with hC | hB <;> rcases hdwReg with hR | hA
    · exact (by decide : ("C" : RegionName) ≠ "ready") (hC.symm.trans hR)
    · exact (by decide : ("C" : RegionName) ≠ "A") (hC.symm.trans hA)
    · exact (by decide : ("B" : RegionName) ≠ "ready") (hB.symm.trans hR)
    · exact (by decide : ("B" : RegionName) ≠ "A") (hB.symm.trans hA)
  outputVisible := by
    intro c hc p hp
    simp only [t07K17PidLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simp only [t07PidShardChunk, t07PidShardOutputs, List.mem_map] at hp
    obtain ⟨off, -, rfl⟩ := hp
    exact (ViewName.visible_iff_accessible _ _).mpr trivial
  initial := by
    intro c hc
    simp only [t07K17PidLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simpa [t07PidShardChunk, s.2] using hinit.readyInit dst s.1
  shared := by
    intro c hc p hp
    simp only [t07K17PidLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simp only [t07PidShardChunk, t07ShardPayload_fst, List.mem_cons] at hp
    rcases hp with rfl | hslice
    · refine ⟨⟨dst.val, rfl⟩, ?_, ?_⟩
      · exact ⟨trivial, Or.inr (by simp [GlobalShape.readyCell, hsymmR])⟩
      · exact ⟨trivial, Or.inl rfl⟩
    · have hm := (g.sliceCells_mem_iff dst.val s.1.val p).mp hslice
      cases p with | mk sp reg off =>
      dsimp only at hm
      obtain ⟨rfl, rfl, _, _⟩ := hm
      refine ⟨⟨dst.val, rfl⟩, ?_, ?_⟩
      · exact ⟨trivial, Or.inr hsymmA⟩
      · exact ⟨trivial, Or.inl rfl⟩
  localCells := by
    intro c hc p hp
    simp only [t07K17PidLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simp only [t07PidShardChunk, List.mem_append] at hp
    rcases hp with hi | ho
    · unfold t07BCells at hi
      obtain ⟨off, -, rfl⟩ := List.mem_map.mp hi
      exact ⟨trivial, Or.inl rfl⟩
    · unfold t07PidShardOutputs at ho
      obtain ⟨off, -, rfl⟩ := List.mem_map.mp ho
      exact ⟨trivial, Or.inl rfl⟩

/-- Unsigned (#1575). `t07K17PidLayout` is valid under the `g.t07Launch canonicalWriter`
environment (`#print_trust_assumptions: none`). -/
theorem t07K17PidLayout_valid_t07Launch (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    (t07K17PidLayout g aIn dst pid cmp).Valid (g.t07Launch canonicalWriter) init :=
  t07K17PidLayout_valid g aIn bIn hinit dst pid cmp hcmp (g.t07Launch canonicalWriter)
    rfl rfl rfl (fun _ => rfl)

/-- Unsigned (#1575). `t07ReceiverLayout` (using actual `t07WriterCta` producers) satisfies
`MultiLayout.Valid` under ANY ambient launch environment `env` with canonical writes,
symmetric `"A"`/`"ready"` heaps, and 2D grid ranks (both `.global` and `.ownRank` reach). -/
theorem t07ReceiverLayout_valid {P : Type} (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge)
    (env : Launch P)
    (hcanon : env.cells.put = DistState.putCell)
    (hsymmA : env.symm "A" = Bool.true) (hsymmR : env.symm "ready" = Bool.true)
    (hgrid : ∀ r, env.gridRank r = 2) :
    (t07ReceiverLayout g aIn dst pid cmp).Valid env init where
  canonicalWrites := hcanon
  producersNodup := (remoteRanksWithNe_nodup g dst).map (t07WriterCta_sub_inj g dst)
  different := by
    intro hmem
    simp only [t07ReceiverLayout, List.mem_map] at hmem
    obtain ⟨s, -, heq⟩ := hmem
    exact t07WriterCta_ne_k17 g dst s.1 dst s.2 pid heq
  chunkPublisher := by
    intro c hc
    simp only [t07ReceiverLayout, List.mem_map] at hc ⊢
    obtain ⟨s, hs, rfl⟩ := hc
    exact ⟨s, hs, rfl⟩
  dims := by
    constructor
    · intro p hp
      simp only [t07ReceiverLayout, List.mem_map] at hp
      obtain ⟨s, -, rfl⟩ := hp
      rw [hgrid, t07WriterCta_pid_length]
    · simp [t07ReceiverLayout, t07ReceiverCta, hgrid]
  waitCondition := by
    intro c hc
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    exact ⟨hcmp, g.valPos⟩
  modeAtomic := by
    intro c hc
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    trivial
  modePairs := by
    intro c hc pv hpv
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    have hmem : pv.1 ∈ g.sliceCells dst.val s.1.val := by
      have hm := List.mem_map_of_mem (f := Prod.fst) hpv
      rwa [show (t07ShardChunk g aIn dst s.1 s.2 cmp).payload.map Prod.fst =
          g.sliceCells dst.val s.1.val from t07ShardPayload_fst g aIn dst s.1] at hm
    have hsp := (g.sliceCells_mem_iff dst.val s.1.val pv.1).mp hmem
    exact ⟨rfl, rfl, Or.inr hsp.1⟩
  fresh := by
    simp only [t07ReceiverLayout, List.flatMap_map, List.nodup_flatMap]
    refine ⟨fun s _ => t07ShardWords_nodup g aIn dst s.1, ?_⟩
    exact (remoteRanksWithNe_nodup g dst).imp fun {s1 s2} hne =>
      t07ShardWords_disjoint g aIn dst (fun h => hne (Subtype.ext h))
  separate := by
    intro c hc p hp hpub
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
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
      · exact .inr ((g.sliceCells_mem_iff dst.val s'.1.val p).mp hslice).2.1
    rcases hpReg with hC | hB <;> rcases hdwReg with hR | hA
    · exact (by decide : ("C" : RegionName) ≠ "ready") (hC.symm.trans hR)
    · exact (by decide : ("C" : RegionName) ≠ "A") (hC.symm.trans hA)
    · exact (by decide : ("B" : RegionName) ≠ "ready") (hB.symm.trans hR)
    · exact (by decide : ("B" : RegionName) ≠ "A") (hB.symm.trans hA)
  outputVisible := by
    intro c hc p hp
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simp only [t07ShardChunk, t07ShardOutputs, List.mem_map] at hp
    obtain ⟨off, -, rfl⟩ := hp
    exact (ViewName.visible_iff_accessible _ _).mpr trivial
  initial := by
    intro c hc
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simpa [t07ShardChunk, s.2] using hinit.readyInit dst s.1
  shared := by
    intro c hc p hp
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simp only [t07ShardChunk, t07ShardPayload_fst, List.mem_cons] at hp
    rcases hp with rfl | hslice
    · refine ⟨⟨dst.val, rfl⟩, ?_, ?_⟩
      · exact ⟨trivial, Or.inr (by simp [GlobalShape.readyCell, hsymmR])⟩
      · exact ⟨trivial, Or.inl rfl⟩
    · have hm := (g.sliceCells_mem_iff dst.val s.1.val p).mp hslice
      cases p with | mk sp reg off =>
      dsimp only at hm
      obtain ⟨rfl, rfl, _, _⟩ := hm
      refine ⟨⟨dst.val, rfl⟩, ?_, ?_⟩
      · exact ⟨trivial, Or.inr hsymmA⟩
      · exact ⟨trivial, Or.inl rfl⟩
  localCells := by
    intro c hc p hp
    simp only [t07ReceiverLayout, List.mem_map] at hc
    obtain ⟨s, -, rfl⟩ := hc
    simp only [t07ShardChunk, List.mem_append] at hp
    rcases hp with hi | ho
    · unfold t07BCells at hi
      obtain ⟨off, -, rfl⟩ := List.mem_map.mp hi
      exact ⟨trivial, Or.inl rfl⟩
    · unfold t07ShardOutputs at ho
      obtain ⟨off, -, rfl⟩ := List.mem_map.mp ho
      exact ⟨trivial, Or.inl rfl⟩

theorem t07ReceiverLayout_valid_t07Launch (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    (t07ReceiverLayout g aIn dst pid cmp).Valid (g.t07Launch canonicalWriter) init :=
  t07ReceiverLayout_valid g aIn bIn hinit dst pid cmp hcmp (g.t07Launch canonicalWriter)
    rfl rfl rfl (fun _ => rfl)

/-! ### Section 5: Exact symbolic evaluation to signed S7.1 `allGatherGemm` -/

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

private theorem t07K17PidLayout_fresh (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) :
    ((t07K17PidLayout g aIn dst pid cmp).chunks.flatMap
      (fun c => c.flag :: c.payload.map Prod.fst)).Nodup := by
  simp only [t07K17PidLayout, List.flatMap_map, List.nodup_flatMap]
  refine ⟨fun s _ => t07ShardWords_nodup g aIn dst s.1, ?_⟩
  exact (remoteRanksWithNe_nodup g dst).imp fun {s1 s2} hne =>
    t07ShardWords_disjoint g aIn dst (fun h => hne (Subtype.ext h))

private theorem t07PidShardChunk_inj (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) :
    Function.Injective (fun s : { src : Fin g.w // src ≠ dst } =>
      t07PidShardChunk g aIn dst pid s.1 s.2 cmp) := by
  intro s1 s2 h
  exact t07WriterCta_sub_inj g dst (congrArg MultiChunk.publisher h)

private theorem t07ReceiverLayout_fresh (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) :
    ((t07ReceiverLayout g aIn dst pid cmp).chunks.flatMap
      (fun c => c.flag :: c.payload.map Prod.fst)).Nodup := by
  simp only [t07ReceiverLayout, List.flatMap_map, List.nodup_flatMap]
  refine ⟨fun s _ => t07ShardWords_nodup g aIn dst s.1, ?_⟩
  exact (remoteRanksWithNe_nodup g dst).imp fun {s1 s2} hne =>
    t07ShardWords_disjoint g aIn dst (fun h => hne (Subtype.ext h))

private theorem t07ShardChunk_inj (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (cmp : Cmp) :
    Function.Injective (fun s : { src : Fin g.w // src ≠ dst } =>
      t07ShardChunk g aIn dst s.1 s.2 cmp) := by
  intro s1 s2 h
  exact t07WriterCta_sub_inj g dst (congrArg MultiChunk.publisher h)

/-- Unsigned (#1575). Symbolic evaluation of `finalState` for `t07K17PidLayout`: on every remote
shard `src ≠ dst` and every coordinate `(r, col)` owned by K17 CTA `pid`, `finalState`
produces `g.expectedC aIn bIn dst (src * rows + r) col`, which equals signed S7.1
`allGatherGemm`. -/
theorem t07K17PidLayout_finalCell (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp)
    (src : Fin g.w) (hsrc : src ≠ dst)
    (r col : Nat) (hr : r < g.rows) (hcol : col < g.N)
    (hown : k17PidOwnsCoord g dst pid (src.val * g.rows + r) col = Bool.true) :
    (finalState (t07K17PidLayout g aIn dst pid cmp).chunks init).cell
        (g.cCell dst.val (src.val * g.rows + r) col) =
      g.expectedC aIn bIn dst.val (src.val * g.rows + r) col := by
  let q := t07K17PidLayout g aIn dst pid cmp
  let sSub : { s : Fin g.w // s ≠ dst } := ⟨src, hsrc⟩
  let c := t07PidShardChunk g aIn dst pid src hsrc cmp
  have hcMem : c ∈ q.chunks := List.mem_map_of_mem (mem_remoteRanksWithNe sSub)
  have hfresh := t07K17PidLayout_fresh g aIn dst pid cmp
  let off := r * g.N + col
  have hoffLt : off < g.rows * g.N := by
    have hle : (r + 1) * g.N ≤ g.rows * g.N := Nat.mul_le_mul_right g.N hr
    rw [Nat.add_mul, one_mul] at hle; omega
  have hdiv : off / g.N = r := by
    change (r * g.N + col) / g.N = r
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol, Nat.zero_add]
  have hmod : off % g.N = col := by
    change (r * g.N + col) % g.N = col
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
  have hoffMem : off ∈ t07PidShardOffs g dst pid src := by
    unfold t07PidShardOffs
    rw [List.mem_filter, List.mem_range]
    exact ⟨hoffLt, by rwa [hdiv, hmod]⟩
  obtain ⟨idxVal, hidxLtOff, hidxEq⟩ := List.mem_iff_getElem.mp hoffMem
  have hidxLtOut : idxVal < c.outputs.length := by
    simpa [c, t07PidShardChunk, t07PidShardOutputs] using hidxLtOff
  let idx : Fin c.outputs.length := ⟨idxVal, hidxLtOut⟩
  have hcellIdx : c.outputs[idx] = g.cCell dst.val (src.val * g.rows + r) col := by
    change (t07PidShardOutputs g dst pid src)[idxVal]'hidxLtOut = _
    simp only [t07PidShardOutputs, List.getElem_map, hidxEq, hdiv, hmod]
  have hdisj : ∀ d ∈ q.chunks, d ≠ c → ∀ p ∈ c.outputs, p ∉ d.outputs := by
    intro d hd hne p hp1 hp2
    simp only [q, t07K17PidLayout, List.mem_map] at hd
    obtain ⟨s', -, rfl⟩ := hd
    have hneS : src ≠ s'.1 := fun h => hne (by
      have hsub : s' = sSub := Subtype.ext h.symm
      rw [hsub])
    exact t07PidShardOutputs_disjoint_src hneS hp1 hp2
  have hself : ∀ d ∈ q.chunks, ∀ p ∈ c.payload.map Prod.fst ++ c.inputs, p ∉ d.outputs := by
    intro d hd p hp ho
    simp only [q, t07K17PidLayout, List.mem_map] at hd
    obtain ⟨s', -, rfl⟩ := hd
    have hoReg : p.region = "C" := by
      simp only [t07PidShardChunk, t07PidShardOutputs, List.mem_map] at ho
      obtain ⟨o, -, rfl⟩ := ho; rfl
    simp only [c, t07PidShardChunk, t07ShardPayload_fst, List.mem_append] at hp
    rcases hp with hA | hB
    · have hAreg := ((g.sliceCells_mem_iff dst.val src.val p).mp hA).2.1
      exact (by decide : ("C" : RegionName) ≠ "A") (hoReg.symm.trans hAreg)
    · unfold t07BCells at hB
      obtain ⟨o, -, rfl⟩ := List.mem_map.mp hB
      exact (by decide : ("C" : RegionName) ≠ "B") hoReg.symm
  have hnoDupC : q.chunks.Nodup :=
    (remoteRanksWithNe_nodup g dst).map (t07PidShardChunk_inj g aIn dst pid cmp)
  rw [← hcellIdx]
  unfold finalState
  rw [applyAll_chunk_value q.chunks (publishedState q.chunks init) hcMem
    (t07PidShardOutputs_nodup g dst pid src) hdisj hself hnoDupC idx]
  have hgetD : (t07PidShardOffs g dst pid src).getD idx.val 0 = off := by
    rw [list_getD_eq_getElem hidxLtOff, hidxEq]
  simp only [c, t07PidShardChunk, hgetD, hdiv, hmod]
  have hpubA : ∀ k < g.K,
      cellToReal ((List.map (fun pv => (publishedState q.chunks init).cell pv.1)
        (t07ShardPayload g aIn dst src)).getD (r * g.K + k) (MemCell.of .fp16 none)) =
      aIn src.val r k := by
    intro k hk
    have hoffK : r * g.K + k < (t07ShardPayload g aIn dst src).length := by
      have hlen : (t07ShardPayload g aIn dst src).length = g.sliceSize := by
        simp [t07ShardPayload, GlobalShape.sliceCells, GlobalShape.slicePayload]
      rw [hlen]; unfold GlobalShape.sliceSize
      have hle : (r + 1) * g.K ≤ g.rows * g.K := Nat.mul_le_mul_right g.K hr
      rw [Nat.add_mul, one_mul] at hle; omega
    have hltM : r * g.K + k < (List.map (fun pv => (publishedState q.chunks init).cell pv.1)
        (t07ShardPayload g aIn dst src)).length := by simpa using hoffK
    rw [list_getD_eq_getElem hltM, List.getElem_map]
    have hpvMem : (t07ShardPayload g aIn dst src)[r * g.K + k]'hoffK ∈ c.payload :=
      List.getElem_mem hoffK
    rw [publishedState_payload hfresh hcMem hpvMem init]
    have hget := shardPayload_getElem g aIn dst src hr hk
    rw [hget]
    exact cellToReal_fp16 _
  have hpubB : ∀ k < g.K,
      cellToReal ((List.map (publishedState q.chunks init).cell (t07BCells g dst)).getD
        (col * g.K + k) (MemCell.of .fp16 none)) =
      bIn dst.val col k := by
    intro k hk
    have hoffK : col * g.K + k < (t07BCells g dst).length := by
      simp only [t07BCells, List.length_map, List.length_range]
      have hle : (col + 1) * g.K ≤ g.N * g.K := Nat.mul_le_mul_right g.K hcol
      rw [Nat.add_mul, one_mul] at hle; omega
    have hltM : col * g.K + k < (List.map (publishedState q.chunks init).cell (t07BCells g dst)).length := by
      simpa using hoffK
    rw [list_getD_eq_getElem hltM, List.getElem_map]
    have haddr : (t07BCells g dst)[col * g.K + k]'hoffK = g.bCell dst.val col k := by
      simp [t07BCells, GlobalShape.bCell]
    rw [haddr]
    have hnotPub : g.bCell dst.val col k ∉ q.chunks.flatMap (fun d => d.flag :: d.payload.map Prod.fst) := by
      intro hm
      simp only [q, t07K17PidLayout, List.mem_flatMap, List.mem_map] at hm
      obtain ⟨d, ⟨s', -, rfl⟩, hdw⟩ := hm
      simp only [t07PidShardChunk, t07ShardPayload_fst, List.mem_cons] at hdw
      rcases hdw with heq | hslice
      · exact (by decide : ("B" : RegionName) ≠ "ready") (congrArg Addr.region heq)
      · exact (by decide : ("B" : RegionName) ≠ "A") ((g.sliceCells_mem_iff dst.val s'.1.val _).mp hslice).2.1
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
  exact congrArg₂ (· * ·) (hpubA k hk) (hpubB k hk)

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
  let sSub : { s : Fin g.w // s ≠ dst } := ⟨src, hsrc⟩
  let c := t07ShardChunk g aIn dst src hsrc cmp
  have hcMem : c ∈ q.chunks := List.mem_map_of_mem (mem_remoteRanksWithNe sSub)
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
    have hneS : src ≠ s'.1 := fun h => hne (by
      have hsub : s' = sSub := Subtype.ext h.symm
      rw [hsub])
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
    (remoteRanksWithNe_nodup g dst).map (t07ShardChunk_inj g aIn dst cmp)
  rw [← hcellIdx]
  unfold finalState
  rw [applyAll_chunk_value q.chunks (publishedState q.chunks init) hcMem
    (t07ShardOutputs_nodup g dst src) hdisj hself hnoDupC idx]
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
      · exact (by decide : ("B" : RegionName) ≠ "A") ((g.sliceCells_mem_iff dst.val s'.1.val _).mp hslice).2.1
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
  exact congrArg₂ (· * ·) (hpubA k hk) (hpubB k hk)

/-! ### Section 6: Headline T07 → `MultiLayout.overlap` theorems -/

/-- Unsigned (#1575). **Per-CTA K17 persistent tile-split T07 link to `MultiLayout.overlap`**:
for every host-accepted T07 `GlobalShape`, destination rank `dst`, K17 CTA `pid : Fin g.activeCtas`,
wait comparison `cmp ∈ {.eq, .ge}`, and `InitData` initial state:
1. All `g.w - 1` producer CTAs are actual started `g.t07Launch` writers (`t07WriterCta`:
   `intraAgent`, `k18Agent`, `relayPutAgent`), and the receiver is `g.k17Agent dst pid`.
2. Both `q.launch (g.t07Launch canonicalWriter) (eager [] q.chunks)` and
   `q.launch (g.t07Launch canonicalWriter) (delayed q.chunks)` are `Safe` and `Completes`.
3. `DistEquiv` holds on CTA `pid`'s exact K17 persistent-turn remote output slice
   `observePidRemoteC g dst pid`.
4. Both launches attain `CompleteOutput ... (specPidRemoteC g aIn bIn dst pid)`, and EVERY
   complete run agrees cell-for-cell with signed S7.1 `allGatherGemm` on CTA `pid`'s owned
   remote output cells. -/
theorem t07K17PidLayout_overlap (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let q := t07K17PidLayout g aIn dst pid cmp
    let env := g.t07Launch canonicalWriter
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    Safe x init ∧ Completes x init ∧ Safe y init ∧ Completes y init ∧
    DistEquiv x y init (observePidRemoteC g dst pid) ∧
    CompleteOutput x init (observePidRemoteC g dst pid) (specPidRemoteC g aIn bIn dst pid) ∧
    CompleteOutput y init (observePidRemoteC g dst pid) (specPidRemoteC g aIn bIn dst pid) ∧
    (∀ sched f, Run x (x.initial init) sched f → Complete f →
      observePidRemoteC g dst pid f.mem.cell = specPidRemoteC g aIn bIn dst pid) ∧
    (∀ sched f, Run y (y.initial init) sched f → Complete f →
      observePidRemoteC g dst pid f.mem.cell = specPidRemoteC g aIn bIn dst pid) := by
  intro q env x y
  have hv := t07K17PidLayout_valid_t07Launch g aIn bIn hinit dst pid cmp hcmp
  obtain ⟨sx, cx, fx⟩ := q.eager_correct env init hv
  obtain ⟨sy, cy, fy⟩ := q.delayed_correct env init hv
  obtain ⟨_, _, _, _, heq, hox, hoy⟩ :=
    q.overlap_completeOutput env init hv (observePidRemoteC g dst pid)
  have hobsEq : observePidRemoteC g dst pid (finalState q.chunks init).cell =
      specPidRemoteC g aIn bIn dst pid := by
    funext src hsrc r col hown
    unfold observePidRemoteC specPidRemoteC specRemoteC
    rw [t07K17PidLayout_finalCell g aIn bIn hinit dst pid cmp src hsrc r.val col.val r.isLt col.isLt hown,
      specObserveC_eq_expectedC]
  rw [hobsEq] at hox hoy
  refine ⟨sx, cx, sy, cy, heq, hox, hoy, ?_, ?_⟩
  · intro sched f hr hc
    rw [fx sched f hr hc, hobsEq]
  · intro sched f hr hc
    rw [fy sched f hr hc, hobsEq]

/-- Unsigned (#1575). Direct output agreement between per-CTA `t07K17PidLayout` (`eager` and
`delayed`) and the full compiled multi-rank T07 launch `g.t07Launch canonicalWriter` (given
`order`) on every remote-shard output cell owned by CTA `pid` in `PersistentTurns`. -/
theorem t07K17PidLayout_agrees_with_t07Launch (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    {init : DistState} (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let q := t07K17PidLayout g aIn dst pid cmp
    let env := g.t07Launch canonicalWriter
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    ∀ sx fx, Run x (x.initial init) sx fx → Complete fx →
    ∀ sy fy, Run y (y.initial init) sy fy → Complete fy →
    ∀ st ft, Run env (env.initial init) st ft → Complete ft →
      observePidRemoteC g dst pid fx.mem.cell = observePidRemoteC g dst pid ft.mem.cell ∧
      observePidRemoteC g dst pid fy.mem.cell = observePidRemoteC g dst pid ft.mem.cell := by
  intro q env x y sx fx hrx hcx sy fy hry hcy st ft hrt hct
  obtain ⟨_, _, _, _, _, _, _, hfx, hfy⟩ :=
    t07K17PidLayout_overlap g aIn bIn hinit dst pid cmp hcmp
  obtain ⟨_, hpost⟩ := VeriTile.Bench.T07.t07_implementsAll g canonicalWriter hinit order
  have hft : observePidRemoteC g dst pid ft.mem.cell = specPidRemoteC g aIn bIn dst pid := by
    funext src hsrc r col hown
    unfold observePidRemoteC specPidRemoteC specRemoteC specObserveC
    have hrLt : src.val * g.rows + r.val < g.M := by
      have h1 : (src.val + 1) * g.rows ≤ g.w * g.rows := Nat.mul_le_mul_right g.rows src.isLt
      rw [Nat.add_mul, one_mul] at h1; unfold GlobalShape.M; omega
    exact hpost st ft hrt hct dst (src.val * g.rows + r.val) col.val hrLt col.isLt
  rw [hfx sx fx hrx hcx, hfy sy fy hry hcy, hft]
  exact ⟨rfl, rfl⟩

/-- Unsigned (#1575). Whole-receiver T07 link to `MultiLayout.overlap` (using actual started
`t07WriterCta` producers and consumer CTA `g.k17Agent dst pid`). -/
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

/-! ### Section 7: Concrete 4-rank & 2-rank non-vacuous witnesses and negative controls -/

/-- Unsigned (#1575). Concrete 4-rank (`2 × 2` multi-node, `dst = 0`) producer-topology witness:
verifies that the 3 remote shards map to ALL THREE actual `g.t07Launch` producer classes
(`intraAgent 1 0`, `k18Agent 2 0`, `relayPutAgent 3 0`), all started in `t07Launch`, and that
every producer in `t07K17PidLayout` is started in `t07Launch`. -/
theorem example4x2_t07_writer_routes (pid : Fin multiNodeShape.activeCtas) (cmp : Cmp) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let s1 : Fin multiNodeShape.w := ⟨1, by decide⟩
    let s2 : Fin multiNodeShape.w := ⟨2, by decide⟩
    let s3 : Fin multiNodeShape.w := ⟨3, by decide⟩
    let env := multiNodeShape.t07Launch canonicalWriter
    let q := t07K17PidLayout multiNodeShape nonzeroA dst0 pid cmp
    Agent.cta (t07WriterCta multiNodeShape dst0 s1 (by decide)) =
      multiNodeShape.intraAgent s1 dst0 ∧
    Agent.cta (t07WriterCta multiNodeShape dst0 s2 (by decide)) =
      multiNodeShape.k18Agent s2 ⟨0, by decide⟩ ∧
    Agent.cta (t07WriterCta multiNodeShape dst0 s3 (by decide)) =
      multiNodeShape.relayPutAgent s3 dst0 ∧
    (env.start (multiNodeShape.intraAgent s1 dst0)).isSome = Bool.true ∧
    (env.start (multiNodeShape.k18Agent s2 ⟨0, by decide⟩)).isSome = Bool.true ∧
    (env.start (multiNodeShape.relayPutAgent s3 dst0)).isSome = Bool.true ∧
    q.producers.length = 3 ∧
    (∀ p ∈ q.producers, (env.start (.cta p)).isSome = Bool.true) := by
  intro dst0 s1 s2 s3 env q
  have h1 : Agent.cta (t07WriterCta multiNodeShape dst0 s1 (by decide)) =
      multiNodeShape.intraAgent s1 dst0 :=
    ((t07WriterCta_route_cases multiNodeShape dst0 s1 (by decide)).1 (by decide)).1
  have h2 : Agent.cta (t07WriterCta multiNodeShape dst0 s2 (by decide)) =
      multiNodeShape.k18Agent s2 ⟨0, by decide⟩ := by
    have hk := ((t07WriterCta_route_cases multiNodeShape dst0 s2 (by decide)).2.1
      (by decide) (by decide)).1
    have hidx : multiNodeShape.k18Idx dst0 s2 (by decide) (by decide) = ⟨0, by decide⟩ := by
      apply Fin.ext
      have hlt := (multiNodeShape.k18Idx dst0 s2 (by decide) (by decide)).isLt
      change (multiNodeShape.k18Idx dst0 s2 (by decide) (by decide)).val < 2 - 1 at hlt
      dsimp only
      omega
    rwa [hidx] at hk
  have h3 : Agent.cta (t07WriterCta multiNodeShape dst0 s3 (by decide)) =
      multiNodeShape.relayPutAgent s3 dst0 :=
    ((t07WriterCta_route_cases multiNodeShape dst0 s3 (by decide)).2.2
      (by decide) (by decide)).1
  have hlen : q.producers.length = 3 := by
    simp only [q, t07K17PidLayout, List.length_map, remoteRanksWithNe_length]
    decide
  refine ⟨h1, h2, h3, ?_, ?_, ?_, hlen, ?_⟩
  · rw [← h1]; exact t07WriterCta_started multiNodeShape canonicalWriter dst0 s1 (by decide)
  · rw [← h2]; exact t07WriterCta_started multiNodeShape canonicalWriter dst0 s2 (by decide)
  · rw [← h3]; exact t07WriterCta_started multiNodeShape canonicalWriter dst0 s3 (by decide)
  · intro p hp
    simp only [q, t07K17PidLayout, List.mem_map] at hp
    obtain ⟨s, -, rfl⟩ := hp
    exact t07WriterCta_started multiNodeShape canonicalWriter dst0 s.1 s.2

private theorem multiNode_expected_256_384 :
    specObserveC multiNodeShape nonzeroA nonzeroB ⟨0, by decide⟩ ⟨256, by decide⟩ ⟨0, by decide⟩ =
      MemCell.of .fp16 (some (67 : ℝ)) ∧
    specObserveC multiNodeShape nonzeroA nonzeroB ⟨0, by decide⟩ ⟨384, by decide⟩ ⟨0, by decide⟩ =
      MemCell.of .fp16 (some (68 : ℝ)) := by
  constructor
  · rw [specObserveC_eq_expectedC, GlobalShape.expectedC]
    have hsum : gemmSum (fun k => nonzeroA (256 / 128) (256 % 128) k) (nonzeroB 0 0) 65 = (67 : ℝ) := by
      unfold gemmSum nonzeroA nonzeroB
      rw [Finset.sum_range_succ']
      norm_num [Finset.sum_const, Finset.card_range]
    simpa [multiNodeShape] using congrArg (fun x => MemCell.of .fp16 (some x)) hsum
  · rw [specObserveC_eq_expectedC, GlobalShape.expectedC]
    have hsum : gemmSum (fun k => nonzeroA (384 / 128) (384 % 128) k) (nonzeroB 0 0) 65 = (68 : ℝ) := by
      unfold gemmSum nonzeroA nonzeroB
      rw [Finset.sum_range_succ']
      norm_num [Finset.sum_const, Finset.card_range]
    simpa [multiNodeShape] using congrArg (fun x => MemCell.of .fp16 (some x)) hsum

/-- Unsigned (#1575). Concrete 4-rank (`2 × 2` multi-node, `activeCtas = 2`, `dst = 0`)
per-CTA K17 tile-split witness of `t07K17PidLayout_overlap`:
- `pid = 0` owns shard 2 (`C[0][256, 0] = 67`) and NOT shards 1 or 3;
- `pid = 1` owns shard 1 (`C[0][128, 0] = 66`) and shard 3 (`C[0][384, 0] = 68`) and NOT shard 2;
- Both CTAs satisfy `Safe`, `Completes`, `DistEquiv` (eager vs delayed), and exact nonzero FP16
  S7.1 outputs (overwriting sentinel `73`) for both `.eq` and `.ge` `.shmem` waits. -/
theorem example4x2_t07K17Pid_overlap (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid0 : Fin multiNodeShape.activeCtas := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let q0 := t07K17PidLayout multiNodeShape nonzeroA dst0 pid0 cmp
    let q1 := t07K17PidLayout multiNodeShape nonzeroA dst0 pid1 cmp
    let env := multiNodeShape.t07Launch canonicalWriter
    let x0 := q0.launch env (eager [] q0.chunks)
    let y0 := q0.launch env (delayed q0.chunks)
    let x1 := q1.launch env (eager [] q1.chunks)
    let y1 := q1.launch env (delayed q1.chunks)
    multiNodeShape.activeCtas = 2 ∧
    multiNodeShape.cCell 0 256 0 ∈ t07PidShardOutputs multiNodeShape dst0 pid0 ⟨2, by decide⟩ ∧
    multiNodeShape.cCell 0 128 0 ∉ t07PidShardOutputs multiNodeShape dst0 pid0 ⟨1, by decide⟩ ∧
    multiNodeShape.cCell 0 128 0 ∈ t07PidShardOutputs multiNodeShape dst0 pid1 ⟨1, by decide⟩ ∧
    multiNodeShape.cCell 0 384 0 ∈ t07PidShardOutputs multiNodeShape dst0 pid1 ⟨3, by decide⟩ ∧
    multiNodeShape.cCell 0 256 0 ∉ t07PidShardOutputs multiNodeShape dst0 pid1 ⟨2, by decide⟩ ∧
    Safe x0 init ∧ Completes x0 init ∧ Safe y0 init ∧ Completes y0 init ∧
    DistEquiv x0 y0 init (observePidRemoteC multiNodeShape dst0 pid0) ∧
    Safe x1 init ∧ Completes x1 init ∧ Safe y1 init ∧ Completes y1 init ∧
    DistEquiv x1 y1 init (observePidRemoteC multiNodeShape dst0 pid1) ∧
    (∀ sched f, Run x0 (x0.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 256 0) = MemCell.of .fp16 (some (67 : ℝ))) ∧
    (∀ sched f, Run y0 (y0.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 256 0) = MemCell.of .fp16 (some (67 : ℝ))) ∧
    (∀ sched f, Run x1 (x1.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) ∧
      f.mem.cell (multiNodeShape.cCell 0 384 0) = MemCell.of .fp16 (some (68 : ℝ))) ∧
    (∀ sched f, Run y1 (y1.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) ∧
      f.mem.cell (multiNodeShape.cCell 0 384 0) = MemCell.of .fp16 (some (68 : ℝ))) := by
  intro dst0 pid0 pid1 init q0 q1 env x0 y0 x1 y1
  have hinit := makeInit_ok multiNodeShape nonzeroA nonzeroB
  obtain ⟨sx0, cx0, sy0, cy0, heq0, _, _, hfx0, hfy0⟩ :=
    t07K17PidLayout_overlap multiNodeShape nonzeroA nonzeroB hinit dst0 pid0 cmp hcmp
  obtain ⟨sx1, cx1, sy1, cy1, heq1, _, _, hfx1, hfy1⟩ :=
    t07K17PidLayout_overlap multiNodeShape nonzeroA nonzeroB hinit dst0 pid1 cmp hcmp
  obtain ⟨hv128, _⟩ := multiNode_expected_values
  obtain ⟨hv256, hv384⟩ := multiNode_expected_256_384
  have hown0_256 : k17PidOwnsCoord multiNodeShape dst0 pid0 (2 * 128 + 0) 0 = Bool.true := by decide
  have hown1_128 : k17PidOwnsCoord multiNodeShape dst0 pid1 (1 * 128 + 0) 0 = Bool.true := by decide
  have hown1_384 : k17PidOwnsCoord multiNodeShape dst0 pid1 (3 * 128 + 0) 0 = Bool.true := by decide
  have hmem0_256 : multiNodeShape.cCell 0 256 0 ∈
      t07PidShardOutputs multiNodeShape dst0 pid0 ⟨2, by decide⟩ :=
    (t07PidShardOutputs_mem_iff multiNodeShape dst0 pid0 ⟨2, by decide⟩ (r := 0) (col := 0)
      (by decide) (by decide)).mpr hown0_256
  have hmem1_128 : multiNodeShape.cCell 0 128 0 ∈
      t07PidShardOutputs multiNodeShape dst0 pid1 ⟨1, by decide⟩ :=
    (t07PidShardOutputs_mem_iff multiNodeShape dst0 pid1 ⟨1, by decide⟩ (r := 0) (col := 0)
      (by decide) (by decide)).mpr hown1_128
  have hmem1_384 : multiNodeShape.cCell 0 384 0 ∈
      t07PidShardOutputs multiNodeShape dst0 pid1 ⟨3, by decide⟩ :=
    (t07PidShardOutputs_mem_iff multiNodeShape dst0 pid1 ⟨3, by decide⟩ (r := 0) (col := 0)
      (by decide) (by decide)).mpr hown1_384
  have hdisj := (t07K17PidLayout_outputs_partition_remote multiNodeShape dst0).2
  have hnot0_128 : multiNodeShape.cCell 0 128 0 ∉
      t07PidShardOutputs multiNodeShape dst0 pid0 ⟨1, by decide⟩ := fun h =>
    hdisj pid0 pid1 (by decide) ⟨1, by decide⟩ _ h hmem1_128
  have hnot1_256 : multiNodeShape.cCell 0 256 0 ∉
      t07PidShardOutputs multiNodeShape dst0 pid1 ⟨2, by decide⟩ := fun h =>
    hdisj pid0 pid1 (by decide) ⟨2, by decide⟩ _ hmem0_256 h
  refine ⟨by decide, hmem0_256, hnot0_128, hmem1_128, hmem1_384, hnot1_256,
    sx0, cx0, sy0, cy0, heq0, sx1, cx1, sy1, cy1, heq1, ?_, ?_, ?_, ?_⟩
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (congrFun (hfx0 sched f hr hc)
      ⟨2, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown0_256
    simpa [observePidRemoteC, specPidRemoteC, specRemoteC, multiNodeShape] using h1.trans hv256
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (congrFun (hfy0 sched f hr hc)
      ⟨2, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown0_256
    simpa [observePidRemoteC, specPidRemoteC, specRemoteC, multiNodeShape] using h1.trans hv256
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (congrFun (hfx1 sched f hr hc)
      ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_128
    have h3 := congrFun (congrFun (congrFun (congrFun (congrFun (hfx1 sched f hr hc)
      ⟨3, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_384
    exact ⟨by simpa [observePidRemoteC, specPidRemoteC, specRemoteC, multiNodeShape] using h1.trans hv128,
           by simpa [observePidRemoteC, specPidRemoteC, specRemoteC, multiNodeShape] using h3.trans hv384⟩
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (congrFun (hfy1 sched f hr hc)
      ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_128
    have h3 := congrFun (congrFun (congrFun (congrFun (congrFun (hfy1 sched f hr hc)
      ⟨3, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_384
    exact ⟨by simpa [observePidRemoteC, specPidRemoteC, specRemoteC, multiNodeShape] using h1.trans hv128,
           by simpa [observePidRemoteC, specPidRemoteC, specRemoteC, multiNodeShape] using h3.trans hv384⟩

private theorem straddle_expected_129_256 :
    specObserveC straddleShape nonzeroA nonzeroB ⟨0, by decide⟩ ⟨129, by decide⟩ ⟨0, by decide⟩ =
      MemCell.of .fp16 (some (65 : ℝ)) ∧
    specObserveC straddleShape nonzeroA nonzeroB ⟨0, by decide⟩ ⟨256, by decide⟩ ⟨0, by decide⟩ =
      MemCell.of .fp16 (some (65 : ℝ)) := by
  have hsum : gemmSum (fun k => nonzeroA 1 0 k) (nonzeroB 0 0) 64 = (65 : ℝ) := by
    unfold gemmSum nonzeroA nonzeroB
    rw [Finset.sum_range_succ']
    norm_num [Finset.sum_const, Finset.card_range]
  constructor
  · rw [specObserveC_eq_expectedC, GlobalShape.expectedC]
    simpa [straddleShape, nonzeroA] using congrArg (fun x => MemCell.of .fp16 (some x)) hsum
  · rw [specObserveC_eq_expectedC, GlobalShape.expectedC]
    simpa [straddleShape, nonzeroA] using congrArg (fun x => MemCell.of .fp16 (some x)) hsum

/-- Unsigned (#1575). Concrete 2-rank (`1 × 2` straddling-tile, `rows = 129, bm = 128`,
`activeCtas = 2`, `dst = 0`, single remote shard `src = 1`) witness where BOTH CTAs `pid = 0`
and `pid = 1` own non-empty disjoint subsets of the SAME remote shard `src = 1` (`C[0][256, 0]`
owned by `pid = 0` via tile 2; `C[0][129, 0]` owned by `pid = 1` via straddling tile 1), with
`Safe`, `Completes`, `DistEquiv`, exact nonzero FP16 outputs `= 65` (overwriting sentinel `73`),
and direct output agreement with `straddleShape.t07Launch canonicalWriter` (discharging
`RelayStreamOrder` via `straddle_no_relay`). -/
theorem example1x2_straddle_t07K17Pid_split (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin straddleShape.w := ⟨0, by decide⟩
    let src1 : Fin straddleShape.w := ⟨1, by decide⟩
    let pid0 : Fin straddleShape.activeCtas := ⟨0, by decide⟩
    let pid1 : Fin straddleShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit straddleShape nonzeroA nonzeroB
    let q0 := t07K17PidLayout straddleShape nonzeroA dst0 pid0 cmp
    let q1 := t07K17PidLayout straddleShape nonzeroA dst0 pid1 cmp
    let env := straddleShape.t07Launch canonicalWriter
    let x0 := q0.launch env (eager [] q0.chunks)
    let y0 := q0.launch env (delayed q0.chunks)
    let x1 := q1.launch env (eager [] q1.chunks)
    let y1 := q1.launch env (delayed q1.chunks)
    straddleShape.activeCtas = 2 ∧
    straddleShape.cCell 0 256 0 ∈ t07PidShardOutputs straddleShape dst0 pid0 src1 ∧
    straddleShape.cCell 0 129 0 ∉ t07PidShardOutputs straddleShape dst0 pid0 src1 ∧
    straddleShape.cCell 0 129 0 ∈ t07PidShardOutputs straddleShape dst0 pid1 src1 ∧
    straddleShape.cCell 0 256 0 ∉ t07PidShardOutputs straddleShape dst0 pid1 src1 ∧
    Safe x0 init ∧ Completes x0 init ∧ Safe y0 init ∧ Completes y0 init ∧
    DistEquiv x0 y0 init (observePidRemoteC straddleShape dst0 pid0) ∧
    Safe x1 init ∧ Completes x1 init ∧ Safe y1 init ∧ Completes y1 init ∧
    DistEquiv x1 y1 init (observePidRemoteC straddleShape dst0 pid1) ∧
    (∀ sched f, Run x0 (x0.initial init) sched f → Complete f →
      f.mem.cell (straddleShape.cCell 0 256 0) = MemCell.of .fp16 (some (65 : ℝ))) ∧
    (∀ sched f, Run x1 (x1.initial init) sched f → Complete f →
      f.mem.cell (straddleShape.cCell 0 129 0) = MemCell.of .fp16 (some (65 : ℝ))) := by
  intro dst0 src1 pid0 pid1 init q0 q1 env x0 y0 x1 y1
  have hinit := makeInit_ok straddleShape nonzeroA nonzeroB
  obtain ⟨sx0, cx0, sy0, cy0, heq0, _, _, hfx0, _⟩ :=
    t07K17PidLayout_overlap straddleShape nonzeroA nonzeroB hinit dst0 pid0 cmp hcmp
  obtain ⟨sx1, cx1, sy1, cy1, heq1, _, _, hfx1, _⟩ :=
    t07K17PidLayout_overlap straddleShape nonzeroA nonzeroB hinit dst0 pid1 cmp hcmp
  obtain ⟨hv129, hv256⟩ := straddle_expected_129_256
  have hown0_256 : k17PidOwnsCoord straddleShape dst0 pid0 (1 * 129 + 127) 0 = Bool.true := by decide
  have hown1_129 : k17PidOwnsCoord straddleShape dst0 pid1 (1 * 129 + 0) 0 = Bool.true := by decide
  have hmem0_256 : straddleShape.cCell 0 256 0 ∈
      t07PidShardOutputs straddleShape dst0 pid0 src1 :=
    (t07PidShardOutputs_mem_iff straddleShape dst0 pid0 src1 (r := 127) (col := 0)
      (by decide) (by decide)).mpr hown0_256
  have hmem1_129 : straddleShape.cCell 0 129 0 ∈
      t07PidShardOutputs straddleShape dst0 pid1 src1 :=
    (t07PidShardOutputs_mem_iff straddleShape dst0 pid1 src1 (r := 0) (col := 0)
      (by decide) (by decide)).mpr hown1_129
  have hdisj := (t07K17PidLayout_outputs_partition_remote straddleShape dst0).2
  have hnot0_129 : straddleShape.cCell 0 129 0 ∉
      t07PidShardOutputs straddleShape dst0 pid0 src1 := fun h =>
    hdisj pid0 pid1 (by decide) src1 _ h hmem1_129
  have hnot1_256 : straddleShape.cCell 0 256 0 ∉
      t07PidShardOutputs straddleShape dst0 pid1 src1 := fun h =>
    hdisj pid0 pid1 (by decide) src1 _ hmem0_256 h
  refine ⟨by decide, hmem0_256, hnot0_129, hmem1_129, hnot1_256,
    sx0, cx0, sy0, cy0, heq0, sx1, cx1, sy1, cy1, heq1, ?_, ?_⟩
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (congrFun (hfx0 sched f hr hc)
      src1) (by decide)) ⟨127, by decide⟩) ⟨0, by decide⟩) hown0_256
    simpa [observePidRemoteC, specPidRemoteC, specRemoteC, straddleShape] using h1.trans hv256
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (congrFun (hfx1 sched f hr hc)
      src1) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_129
    simpa [observePidRemoteC, specPidRemoteC, specRemoteC, straddleShape] using h1.trans hv129

/-- Unsigned (#1575). Concrete 4-rank (`2 × 2` multi-node, 3 concurrent actual `t07Launch`
producers) non-vacuous witness of `t07_chunked_overlap` on `multiNodeShape` with
`nonzeroA`/`nonzeroB`, supporting BOTH `.eq` and `.ge` `.shmem .acquire` waits, and verifying
exact nonzero FP16 output `C[0][128, 0] = 66` (overwriting sentinel `73`). -/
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
    simp only [q, t07ReceiverLayout, List.length_map, remoteRanksWithNe_length]
    decide
  refine ⟨hprodLen, sx, cx, sy, cy, heq, ?_, ?_⟩
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (hfx sched f hr hc) ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    simpa [observeRemoteC, specRemoteC, multiNodeShape] using h1.trans hv0
  · intro sched f hr hc
    have h1 := congrFun (congrFun (congrFun (congrFun (hfy sched f hr hc) ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    simpa [observeRemoteC, specRemoteC, multiNodeShape] using h1.trans hv0

private theorem t07BCells_getElem (g : GlobalShape) (dst : Fin g.w) (n k : Nat)
    (hlt : n * g.K + k < (t07BCells g dst).length) :
    (t07BCells g dst)[n * g.K + k]'hlt = g.bCell dst.val n k := by
  simp only [t07BCells, List.getElem_map, List.getElem_range]
  rfl

private theorem t07PidShardChunk_applyCanonical_cell (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (src : Fin g.w) (hne : src ≠ dst) (cmp : Cmp)
    (r col : Nat) (hr : r < g.rows) (hcol : col < g.N)
    (hown : k17PidOwnsCoord g dst pid (src.val * g.rows + r) col = Bool.true) (s : DistState) :
    g.cCell dst.val (src.val * g.rows + r) col ∈ t07PidShardOutputs g dst pid src ∧
    (applyCanonical (t07PidShardChunk g aIn dst pid src hne cmp) s).cell
        (g.cCell dst.val (src.val * g.rows + r) col) =
      MemCell.of .fp16 (some (gemmSum
        (fun k => cellToReal (((t07ShardPayload g aIn dst src).map (fun pv => s.cell pv.1)).getD
          (r * g.K + k) (MemCell.of .fp16 none)))
        (fun k => cellToReal (((t07BCells g dst).map s.cell).getD
          (col * g.K + k) (MemCell.of .fp16 none)))
        g.K)) := by
  let off := r * g.N + col
  have hoffLt : off < g.rows * g.N := by
    have hle : (r + 1) * g.N ≤ g.rows * g.N := Nat.mul_le_mul_right g.N hr
    rw [Nat.add_mul, one_mul] at hle; omega
  have hdiv : off / g.N = r := by
    change (r * g.N + col) / g.N = r
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posN, Nat.div_eq_of_lt hcol, Nat.zero_add]
  have hmod : off % g.N = col := by
    change (r * g.N + col) % g.N = col
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcol]
  have hoffMem : off ∈ t07PidShardOffs g dst pid src := by
    unfold t07PidShardOffs
    rw [List.mem_filter, List.mem_range]
    exact ⟨hoffLt, by rwa [hdiv, hmod]⟩
  obtain ⟨idxVal, hidxLtOff, hidxEq⟩ := List.mem_iff_getElem.mp hoffMem
  have hidxLtOut : idxVal < (t07PidShardOutputs g dst pid src).length := by
    simpa [t07PidShardOutputs] using hidxLtOff
  have hcellIdx : (t07PidShardOutputs g dst pid src)[idxVal]'hidxLtOut =
      g.cCell dst.val (src.val * g.rows + r) col := by
    simp only [t07PidShardOutputs, List.getElem_map, hidxEq, hdiv, hmod]
  refine ⟨hcellIdx ▸ List.getElem_mem hidxLtOut, ?_⟩
  have hmem := applyCanonical_mem (c := t07PidShardChunk g aIn dst pid src hne cmp)
    (t07PidShardOutputs_nodup g dst pid src) ⟨idxVal, hidxLtOut⟩ s
  change (applyCanonical (t07PidShardChunk g aIn dst pid src hne cmp) s).cell
      ((t07PidShardOutputs g dst pid src)[idxVal]'hidxLtOut) = _ at hmem
  rw [← hcellIdx, hmem]
  have hgetD : (t07PidShardOffs g dst pid src).getD idxVal 0 = off := by
    rw [list_getD_eq_getElem hidxLtOff, hidxEq]
  simp only [t07PidShardChunk, hgetD, hdiv, hmod]

private theorem t07ShardChunk_applyCanonical_zero (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (hne : src ≠ dst) (cmp : Cmp) (s : DistState) :
    g.cCell dst.val (src.val * g.rows) 0 ∈ t07ShardOutputs g dst src ∧
    (applyCanonical (t07ShardChunk g aIn dst src hne cmp) s).cell (g.cCell dst.val (src.val * g.rows) 0) =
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
  have hmem := applyCanonical_mem (c := t07ShardChunk g aIn dst src hne cmp)
    (t07ShardOutputs_nodup g dst src) ⟨0, hlt0⟩ s
  change (applyCanonical (t07ShardChunk g aIn dst src hne cmp) s).cell ((t07ShardOutputs g dst src)[0]'hlt0) = _ at hmem
  rw [← hidx0, hmem]
  simp only [t07ShardChunk, Nat.zero_div, Nat.zero_mod, Nat.zero_mul, Nat.zero_add]

/-- Representable initial state for negative stale-read controls: identical to `makeInit`
except non-local `A` cells hold FP16-representable sentinel `16` (so `65 * 16 * 1 = 1040`,
exact in FP16 at every accumulation step). -/
def makeRepInit (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) : DistState :=
  { makeInit g aIn bIn with
    cell := fun p =>
      match p with
      | ⟨.global r, reg, off⟩ =>
        if reg = "A" ∧ (off / g.K) / g.rows ≠ r then MemCell.of .fp16 (some 16)
        else (makeInit g aIn bIn).cell p
      | _ => (makeInit g aIn bIn).cell p }

theorem makeRepInit_ok (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ) :
    g.InitData aIn bIn (makeRepInit g aIn bIn) := by
  have hbase := makeInit_ok g aIn bIn
  refine ⟨hbase.numRanks, ?_, ?_, ?_, ?_, hbase.k17Init⟩
  · intro r row hrow k hk
    have hdivK : ((r.val * g.rows + row) * g.K + k) / g.K = r.val * g.rows + row := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hk, Nat.zero_add]
    have hdivR : (r.val * g.rows + row) / g.rows = r.val := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posRows, Nat.div_eq_of_lt hrow, Nat.zero_add]
    have hloc := hbase.localA r row hrow k hk
    simpa [makeRepInit, GlobalShape.aCell, hdivK, hdivR] using hloc
  · intro r col hcol k hk
    have hloc := hbase.localB r col hcol k hk
    simpa [makeRepInit, GlobalShape.bCell] using hloc
  · intro dst src
    have hloc := hbase.readyInit dst src
    simpa [makeRepInit, GlobalShape.readyCell] using hloc
  · intro dst src
    have hloc := hbase.relayMarkInit dst src
    simpa [makeRepInit, GlobalShape.relayMarkWord] using hloc

private theorem multiNode_stale_gemmSum (dst0 s1 : Fin multiNodeShape.w)
    (hdst : dst0.val = 0) (hs1 : s1.val = 1) :
    let init := makeRepInit multiNodeShape nonzeroA nonzeroB
    gemmSum
      (fun k => cellToReal ((List.map (fun pv => init.cell pv.1)
        (t07ShardPayload multiNodeShape nonzeroA dst0 s1)).getD k (MemCell.of .fp16 none)))
      (fun k => cellToReal ((List.map init.cell (t07BCells multiNodeShape dst0)).getD k (MemCell.of .fp16 none)))
      multiNodeShape.K = (1040 : ℝ) := by
  have hdstEq : dst0 = ⟨0, by decide⟩ := Fin.ext hdst
  have hs1Eq : s1 = ⟨1, by decide⟩ := Fin.ext hs1
  subst hdstEq; subst hs1Eq
  intro init
  have hK : multiNodeShape.K = 65 := rfl
  rw [hK]
  have hrow128 : (⟨1, by decide⟩ : Fin multiNodeShape.w).val * multiNodeShape.rows = 128 := by decide
  have hA16 : ∀ k < 65,
      cellToReal ((List.map (fun pv => init.cell pv.1)
        (t07ShardPayload multiNodeShape nonzeroA ⟨0, by decide⟩ ⟨1, by decide⟩)).getD k (MemCell.of .fp16 none)) =
      (16 : ℝ) := by
    intro k hk
    have hoff : k < (t07ShardPayload multiNodeShape nonzeroA ⟨0, by decide⟩ ⟨1, by decide⟩).length := by
      simp only [t07ShardPayload, List.length_zip, GlobalShape.sliceCells, GlobalShape.slicePayload,
        List.length_map, List.length_range, min_self]
      change k < 128 * 65; omega
    have hltM : k < (List.map (fun pv => init.cell pv.1)
        (t07ShardPayload multiNodeShape nonzeroA ⟨0, by decide⟩ ⟨1, by decide⟩)).length := by simpa using hoff
    rw [list_getD_eq_getElem hltM, List.getElem_map]
    have hget := shardPayload_getElem multiNodeShape nonzeroA ⟨0, by decide⟩ ⟨1, by decide⟩
      (r := 0) (k := k) (by decide) hk
    simp only [Nat.zero_mul, Nat.zero_add] at hget
    rw [hget]
    have hcell16 : init.cell (multiNodeShape.aCell 0 128 k) = MemCell.of .fp16 (some (16 : ℝ)) := by
      have hne0 : ((128 * 65 + k) / 65) / 128 ≠ 0 := by omega
      simp [init, makeRepInit, GlobalShape.aCell, multiNodeShape, hne0]
    have h1 : cellToReal (init.cell (multiNodeShape.aCell 0 128 k)) = 16 := by
      rw [hcell16]; exact cellToReal_fp16 16
    simpa [hrow128] using h1
  have hB1 : ∀ k < 65,
      cellToReal ((List.map init.cell (t07BCells multiNodeShape ⟨0, by decide⟩)).getD k (MemCell.of .fp16 none)) =
      (1 : ℝ) := by
    intro k hk
    have hoff : k < (t07BCells multiNodeShape ⟨0, by decide⟩).length := by
      simp only [t07BCells, List.length_map, List.length_range]
      change k < 256 * 65; omega
    have hltM : k < (List.map init.cell (t07BCells multiNodeShape ⟨0, by decide⟩)).length := by simpa using hoff
    rw [list_getD_eq_getElem hltM, List.getElem_map]
    have haddr := t07BCells_getElem multiNodeShape ⟨0, by decide⟩ 0 k
      (by simpa [Nat.zero_mul, Nat.zero_add] using hoff)
    simp only [Nat.zero_mul, Nat.zero_add] at haddr
    rw [haddr, (makeRepInit_ok multiNodeShape nonzeroA nonzeroB).localB ⟨0, by decide⟩ 0 (by decide) k hk]
    simp [nonzeroB, cellToReal_fp16]
  unfold gemmSum
  have hcong : ∑ k ∈ Finset.range 65,
      cellToReal ((List.map (fun pv => init.cell pv.1)
        (t07ShardPayload multiNodeShape nonzeroA ⟨0, by decide⟩ ⟨1, by decide⟩)).getD k (MemCell.of .fp16 none)) *
      cellToReal ((List.map init.cell (t07BCells multiNodeShape ⟨0, by decide⟩)).getD k (MemCell.of .fp16 none)) =
      ∑ _k ∈ Finset.range 65, (16 : ℝ) * 1 := by
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [Finset.mem_range] at hk
    rw [hA16 k hk, hB1 k hk]
  rw [hcong]
  norm_num [Finset.sum_const, Finset.card_range]

private theorem memCell_1040_ne_66 :
    MemCell.of .fp16 (some (1040 : ℝ)) ≠ MemCell.of .fp16 (some (66 : ℝ)) := by
  intro h
  have h1 := congrArg (·.readAs .fp16) h
  simp only [MemCell.of, MemCell.readAs] at h1
  have h2 : (1040 : ℝ) = 66 := Option.some.inj (Option.some.inj h1)
  norm_num at h2

private theorem t07PidShardChunk_outputs (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (pid : Fin g.activeCtas) (src : Fin g.w) (hne : src ≠ dst) (cmp : Cmp) :
    (t07PidShardChunk g aIn dst pid src hne cmp).outputs = t07PidShardOutputs g dst pid src := rfl

private theorem t07ShardChunk_outputs (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ)
    (dst src : Fin g.w) (hne : src ≠ dst) (cmp : Cmp) :
    (t07ShardChunk g aIn dst src hne cmp).outputs = t07ShardOutputs g dst src := rfl

private theorem multiNode_remoteRanksWithNe :
    remoteRanksWithNe multiNodeShape ⟨0, by decide⟩ =
      [⟨⟨1, by decide⟩, by decide⟩,
       ⟨⟨2, by decide⟩, by decide⟩,
       ⟨⟨3, by decide⟩, by decide⟩] := by
  decide

/-- Unsigned (#1575). Concrete per-CTA negative control on `t07K17PidLayout`: dropping chunk 0's
`.shmem` ready wait (`src = 1`, owned by K17 CTA `pid = 1` on `multiNodeShape`, `dst = 0`)
produces:
1. A concrete 3-step `DataRace` (`¬ DRF`, `¬ Safe`),
2. A concrete completed stale-read run outputting `C[0][128, 0] = 1040 ≠ 66` (reading the
   pre-delivery sentinel `A = 16`: `65 * 16 * 1 = 1040`, FP16-representable), and
3. `¬ DistEquiv` against BOTH the properly waited eager and delayed `t07K17PidLayout` launches
   on `observePidRemoteC multiNodeShape dst0 pid1`! -/
theorem example4x2_t07K17Pid_noWait_fails (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeRepInit multiNodeShape nonzeroA nonzeroB
    let q := t07K17PidLayout multiNodeShape nonzeroA dst0 pid1 cmp
    let env := multiNodeShape.t07Launch canonicalWriter
    let c0 := t07PidShardChunk multiNodeShape nonzeroA dst0 pid1 ⟨1, by decide⟩ (by decide) cmp
    let cs := [t07PidShardChunk multiNodeShape nonzeroA dst0 pid1 ⟨2, by decide⟩ (by decide) cmp,
               t07PidShardChunk multiNodeShape nonzeroA dst0 pid1 ⟨3, by decide⟩ (by decide) cmp]
    let bad := q.launch env (eager [c0] cs)
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    (∃ sched f, Run bad (bad.initial init) sched f ∧ DataRace bad f.history) ∧
    ¬ DRF bad init ∧
    ¬ Safe bad init ∧
    (∃ sched f, Run bad (bad.initial init) sched f ∧ Complete f ∧
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (1040 : ℝ)) ∧
      f.mem.cell (multiNodeShape.cCell 0 128 0) ≠ MemCell.of .fp16 (some (66 : ℝ))) ∧
    ¬ DistEquiv bad x init (observePidRemoteC multiNodeShape dst0 pid1) ∧
    ¬ DistEquiv bad y init (observePidRemoteC multiNodeShape dst0 pid1) := by
  intro dst0 pid1 init q env c0 cs bad x y
  have hchunks : q.chunks = c0 :: cs := by
    dsimp only [q, t07K17PidLayout, dst0, c0, cs]
    rw [multiNode_remoteRanksWithNe]
    simp only [List.map_cons, List.map_nil]
  have hpay : ∃ pv0 rest, c0.payload = pv0 :: rest := by
    have hpos : 0 < c0.payload.length := by
      simp only [c0, t07PidShardChunk, t07ShardPayload, List.length_zip, GlobalShape.sliceCells,
        GlobalShape.slicePayload, List.length_map, List.length_range, min_self]
      exact multiNodeShape.posSlice
    cases h : c0.payload with
    | nil => simp [h] at hpos
    | cons pv0 rest => exact ⟨pv0, rest, rfl⟩
  obtain ⟨pv0, rest, hpay⟩ := hpay
  have hv := t07K17PidLayout_valid_t07Launch multiNodeShape nonzeroA nonzeroB
    (makeRepInit_ok multiNodeShape nonzeroA nonzeroB) dst0 pid1 cmp hcmp
  obtain ⟨hrace, hndrf, hnsafe⟩ := DropWait.dropFirstWait_races q env init hv hchunks hpay
  have hdisjOut : ∀ p ∈ c0.outputs, p ∉ cs.flatMap MultiChunk.outputs := by
    intro p hp hm
    simp only [c0, cs, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_append,
      t07PidShardChunk_outputs] at hp hm
    rcases hm with h2 | h3
    · exact t07PidShardOutputs_disjoint_src (g := multiNodeShape)
        (s1 := ⟨1, by decide⟩) (s2 := ⟨2, by decide⟩) (by decide) hp h2
    · exact t07PidShardOutputs_disjoint_src (g := multiNodeShape)
        (s1 := ⟨1, by decide⟩) (s2 := ⟨3, by decide⟩) (by decide) hp h3
  obtain ⟨scStale, fStale, hrStale, hcStale, houtStale⟩ :=
    DropWait.dropFirstWait_complete_stale q env init hv hchunks hdisjOut
  have hown1_128 : k17PidOwnsCoord multiNodeShape dst0 pid1 (1 * 128 + 0) 0 = Bool.true := by decide
  obtain ⟨h0in, hcanon0⟩ :=
    t07PidShardChunk_applyCanonical_cell multiNodeShape nonzeroA dst0 pid1 ⟨1, by decide⟩
      (by decide) cmp 0 0 (by decide) (by decide) hown1_128 init
  have hstaleVal : fStale.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (1040 : ℝ)) := by
    have hcellEq : multiNodeShape.cCell 0 128 0 =
        multiNodeShape.cCell dst0.val ((⟨1, by decide⟩ : Fin multiNodeShape.w).val * multiNodeShape.rows + 0) 0 := rfl
    rw [hcellEq]
    have h0inC : multiNodeShape.cCell dst0.val ((⟨1, by decide⟩ : Fin multiNodeShape.w).val * multiNodeShape.rows + 0) 0 ∈
        c0.outputs := by
      rw [show c0.outputs = t07PidShardOutputs multiNodeShape dst0 pid1 ⟨1, by decide⟩ from
        t07PidShardChunk_outputs ..]
      exact h0in
    rw [houtStale _ h0inC]
    dsimp only [c0]
    rw [hcanon0]
    simp only [Nat.zero_mul, Nat.zero_add]
    exact congrArg (fun v => MemCell.of .fp16 (some v))
      (multiNode_stale_gemmSum dst0 ⟨1, by decide⟩ rfl rfl)
  obtain ⟨_, _, _, _, _, _, _, hfxObs, hfyObs⟩ :=
    t07K17PidLayout_overlap multiNodeShape nonzeroA nonzeroB (makeRepInit_ok multiNodeShape nonzeroA nonzeroB)
      dst0 pid1 cmp hcmp
  obtain ⟨hv128, _⟩ := multiNode_expected_values
  have hfx1 : ∀ sx' fx', Run x (x.initial init) sx' fx' → Complete fx' →
      fx'.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) := by
    intro sx' fx' hrx' hcx'
    have h1 := congrFun (congrFun (congrFun (congrFun (congrFun (hfxObs sx' fx' hrx' hcx')
      ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_128
    simpa [observePidRemoteC, specPidRemoteC, specRemoteC, multiNodeShape] using h1.trans hv128
  have hfy1 : ∀ sy' fy', Run y (y.initial init) sy' fy' → Complete fy' →
      fy'.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) := by
    intro sy' fy' hry' hcy'
    have h1 := congrFun (congrFun (congrFun (congrFun (congrFun (hfyObs sy' fy' hry' hcy')
      ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_128
    simpa [observePidRemoteC, specPidRemoteC, specRemoteC, multiNodeShape] using h1.trans hv128
  refine ⟨hrace, hndrf, hnsafe, ⟨scStale, fStale, hrStale, hcStale, hstaleVal, hstaleVal ▸ memCell_1040_ne_66⟩, ?_, ?_⟩
  · intro heq
    have hco : CompleteOutput bad init (observePidRemoteC multiNodeShape dst0 pid1)
        (observePidRemoteC multiNodeShape dst0 pid1 fStale.mem.cell) :=
      ⟨scStale, fStale, hrStale, hcStale, rfl⟩
    obtain ⟨sx', fx', hrx', hcx', hobs⟩ := (heq _).mp hco
    have hcell := congrFun (congrFun (congrFun (congrFun (congrFun hobs ⟨1, by decide⟩)
      (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_128
    change fx'.mem.cell (multiNodeShape.cCell 0 128 0) =
      fStale.mem.cell (multiNodeShape.cCell 0 128 0) at hcell
    rw [hfx1 sx' fx' hrx' hcx', hstaleVal] at hcell
    exact memCell_1040_ne_66 hcell.symm
  · intro heq
    have hco : CompleteOutput bad init (observePidRemoteC multiNodeShape dst0 pid1)
        (observePidRemoteC multiNodeShape dst0 pid1 fStale.mem.cell) :=
      ⟨scStale, fStale, hrStale, hcStale, rfl⟩
    obtain ⟨sy', fy', hry', hcy', hobs⟩ := (heq _).mp hco
    have hcell := congrFun (congrFun (congrFun (congrFun (congrFun hobs ⟨1, by decide⟩)
      (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩) hown1_128
    change fy'.mem.cell (multiNodeShape.cCell 0 128 0) =
      fStale.mem.cell (multiNodeShape.cCell 0 128 0) at hcell
    rw [hfy1 sy' fy' hry' hcy', hstaleVal] at hcell
    exact memCell_1040_ne_66 hcell.symm

/-- Unsigned (#1575). Whole-receiver concrete negative control: dropping chunk 0's `.shmem`
ready wait from `t07ReceiverLayout` (`dst = 0`, first remote producer `src = 1`) produces a
concrete `DataRace` (`¬ DRF`, `¬ Safe`), stale `1040 ≠ 66`, and `¬ DistEquiv`. -/
theorem example4x2_t07_chunked_noWait_fails (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeRepInit multiNodeShape nonzeroA nonzeroB
    let q := t07ReceiverLayout multiNodeShape nonzeroA dst0 pid1 cmp
    let env := multiNodeShape.t07Launch canonicalWriter
    let c0 := t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ (by decide) cmp
    let cs := [t07ShardChunk multiNodeShape nonzeroA dst0 ⟨2, by decide⟩ (by decide) cmp,
               t07ShardChunk multiNodeShape nonzeroA dst0 ⟨3, by decide⟩ (by decide) cmp]
    let bad := q.launch env (eager [c0] cs)
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    (∃ sched f, Run bad (bad.initial init) sched f ∧ DataRace bad f.history) ∧
    ¬ DRF bad init ∧
    ¬ Safe bad init ∧
    (∃ sched f, Run bad (bad.initial init) sched f ∧ Complete f ∧
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (1040 : ℝ)) ∧
      f.mem.cell (multiNodeShape.cCell 0 128 0) ≠ MemCell.of .fp16 (some (66 : ℝ))) ∧
    ¬ DistEquiv bad x init (observeRemoteC multiNodeShape dst0) ∧
    ¬ DistEquiv bad y init (observeRemoteC multiNodeShape dst0) := by
  intro dst0 pid1 init q env c0 cs bad x y
  have hchunks : q.chunks = c0 :: cs := by
    dsimp only [q, t07ReceiverLayout, dst0, c0, cs]
    rw [multiNode_remoteRanksWithNe]
    simp only [List.map_cons, List.map_nil]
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
    (makeRepInit_ok multiNodeShape nonzeroA nonzeroB) dst0 pid1 cmp hcmp
  obtain ⟨hrace, hndrf, hnsafe⟩ := DropWait.dropFirstWait_races q env init hv hchunks hpay
  have hdisjOut : ∀ p ∈ c0.outputs, p ∉ cs.flatMap MultiChunk.outputs := by
    intro p hp hm
    simp only [c0, cs, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_append,
      t07ShardChunk_outputs] at hp hm
    rcases hm with h2 | h3
    · exact t07ShardOutputs_disjoint (g := multiNodeShape)
        (s1 := ⟨1, by decide⟩) (s2 := ⟨2, by decide⟩) (by decide) hp h2
    · exact t07ShardOutputs_disjoint (g := multiNodeShape)
        (s1 := ⟨1, by decide⟩) (s2 := ⟨3, by decide⟩) (by decide) hp h3
  obtain ⟨scStale, fStale, hrStale, hcStale, houtStale⟩ :=
    DropWait.dropFirstWait_complete_stale q env init hv hchunks hdisjOut
  obtain ⟨h0in, hcanon0⟩ :=
    t07ShardChunk_applyCanonical_zero multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ (by decide) cmp init
  have hstaleVal : fStale.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (1040 : ℝ)) := by
    have hcellEq : multiNodeShape.cCell 0 128 0 =
        multiNodeShape.cCell dst0.val ((⟨1, by decide⟩ : Fin multiNodeShape.w).val * multiNodeShape.rows) 0 := rfl
    rw [hcellEq]
    have h0inC : multiNodeShape.cCell dst0.val ((⟨1, by decide⟩ : Fin multiNodeShape.w).val * multiNodeShape.rows) 0 ∈
        c0.outputs := by
      rw [show c0.outputs = t07ShardOutputs multiNodeShape dst0 ⟨1, by decide⟩ from
        t07ShardChunk_outputs ..]
      exact h0in
    rw [houtStale _ h0inC]
    dsimp only [c0]
    rw [hcanon0]
    exact congrArg (fun v => MemCell.of .fp16 (some v))
      (multiNode_stale_gemmSum dst0 ⟨1, by decide⟩ rfl rfl)
  obtain ⟨_, _, _, _, _, _, _, hfxObs, hfyObs⟩ :=
    t07_chunked_overlap multiNodeShape nonzeroA nonzeroB (makeRepInit_ok multiNodeShape nonzeroA nonzeroB)
      dst0 pid1 cmp hcmp
  obtain ⟨hv0, _⟩ := multiNode_expected_values
  have hfx66 : ∀ sx' fx', Run x (x.initial init) sx' fx' → Complete fx' →
      fx'.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) := by
    intro sx' fx' hrx' hcx'
    have h1 := congrFun (congrFun (congrFun (congrFun (hfxObs sx' fx' hrx' hcx') ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    simpa [observeRemoteC, specRemoteC, multiNodeShape] using h1.trans hv0
  have hfy66 : ∀ sy' fy', Run y (y.initial init) sy' fy' → Complete fy' →
      fy'.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ)) := by
    intro sy' fy' hry' hcy'
    have h1 := congrFun (congrFun (congrFun (congrFun (hfyObs sy' fy' hry' hcy') ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    simpa [observeRemoteC, specRemoteC, multiNodeShape] using h1.trans hv0
  refine ⟨hrace, hndrf, hnsafe, ⟨scStale, fStale, hrStale, hcStale, hstaleVal, hstaleVal ▸ memCell_1040_ne_66⟩, ?_, ?_⟩
  · intro heq
    have hco : CompleteOutput bad init (observeRemoteC multiNodeShape dst0)
        (observeRemoteC multiNodeShape dst0 fStale.mem.cell) :=
      ⟨scStale, fStale, hrStale, hcStale, rfl⟩
    obtain ⟨sx', fx', hrx', hcx', hobs⟩ := (heq _).mp hco
    have hcell := congrFun (congrFun (congrFun (congrFun hobs ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    change fx'.mem.cell (multiNodeShape.cCell 0 128 0) =
      fStale.mem.cell (multiNodeShape.cCell 0 128 0) at hcell
    rw [hfx66 sx' fx' hrx' hcx', hstaleVal] at hcell
    exact memCell_1040_ne_66 hcell.symm
  · intro heq
    have hco : CompleteOutput bad init (observeRemoteC multiNodeShape dst0)
        (observeRemoteC multiNodeShape dst0 fStale.mem.cell) :=
      ⟨scStale, fStale, hrStale, hcStale, rfl⟩
    obtain ⟨sy', fy', hry', hcy', hobs⟩ := (heq _).mp hco
    have hcell := congrFun (congrFun (congrFun (congrFun hobs ⟨1, by decide⟩) (by decide)) ⟨0, by decide⟩) ⟨0, by decide⟩
    change fy'.mem.cell (multiNodeShape.cCell 0 128 0) =
      fStale.mem.cell (multiNodeShape.cCell 0 128 0) at hcell
    rw [hfy66 sy' fy' hry' hcy', hstaleVal] at hcell
    exact memCell_1040_ne_66 hcell.symm

/-- Unsigned (#1575). Negative control (`¬ Valid`): setting `waitVal = 0` on a T07 chunk is
rejected by `MultiLayout.Valid`. -/
theorem t07_zeroWaitVal_invalid :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let cBad := { t07PidShardChunk multiNodeShape nonzeroA dst0 pid1 ⟨1, by decide⟩ (by decide) .ge with waitVal := 0 }
    let qBad : MultiLayout := ⟨[t07WriterCta multiNodeShape dst0 ⟨1, by decide⟩ (by decide)], t07ReceiverCta dst0 pid1, [cBad]⟩
    ¬ qBad.Valid (multiNodeShape.t07Launch canonicalWriter) (makeInit multiNodeShape nonzeroA nonzeroB) := by
  intro dst0 pid1 cBad qBad hv
  have hpos := (hv.waitCondition cBad (List.mem_singleton_self _)).2
  simp [cBad] at hpos

/-- Unsigned (#1575). Negative control (`¬ Valid`): aliasing two remote chunks onto the same
ready flag is rejected by `MultiLayout.Valid.fresh`. -/
theorem t07_aliasedFlag_invalid :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let c1 := t07PidShardChunk multiNodeShape nonzeroA dst0 pid1 ⟨1, by decide⟩ (by decide) .eq
    let c2 := { t07PidShardChunk multiNodeShape nonzeroA dst0 pid1 ⟨2, by decide⟩ (by decide) .eq with flag := c1.flag }
    let qBad : MultiLayout :=
      ⟨[t07WriterCta multiNodeShape dst0 ⟨1, by decide⟩ (by decide),
        t07WriterCta multiNodeShape dst0 ⟨2, by decide⟩ (by decide)],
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
    let cBad := { t07PidShardChunk multiNodeShape nonzeroA dst0 pid1 ⟨1, by decide⟩ (by decide) .eq with
                  releaseMode := .atomic .sys .release }
    let qBad : MultiLayout := ⟨[t07WriterCta multiNodeShape dst0 ⟨1, by decide⟩ (by decide)], t07ReceiverCta dst0 pid1, [cBad]⟩
    ¬ qBad.Valid (multiNodeShape.t07Launch canonicalWriter) (makeInit multiNodeShape nonzeroA nonzeroB) := by
  intro dst0 pid1 cBad qBad hv
  have hat := hv.modeAtomic cBad (List.mem_singleton_self _)
  exact hat

#axiomsClean t07WriterCta_eq_sliceWriter
#axiomsClean t07WriterCta_route_cases
#axiomsClean t07WriterCta_started
#axiomsClean t07ReceiverCta_started
#axiomsClean t07WriterCta_inj
#axiomsClean t07WriterCta_ne_k17
#axiomsClean t07WriterCta_emits_copyTransfer
#axiomsClean t07K17PidLayout_agents_eq_t07
#axiomsClean t07K17PidLayout_wait_eq_frontend
#axiomsClean t07K17PidLayout_publish_eq_copyTransfer
#axiomsClean t07PidShardOutputs_iff_tileWriteSet
#axiomsClean t07K17PidLayout_outputs_partition_remote
#axiomsClean t07K17PidLayout_valid
#axiomsClean t07K17PidLayout_valid_t07Launch
#axiomsClean t07K17PidLayout_finalCell
#axiomsClean t07K17PidLayout_overlap
#axiomsClean t07K17PidLayout_agrees_with_t07Launch
#axiomsClean t07ReceiverLayout_wait_eq_frontend
#axiomsClean t07ReceiverLayout_publish_eq_copyTransfer
#axiomsClean t07ReceiverLayout_valid
#axiomsClean t07ReceiverLayout_valid_t07Launch
#axiomsClean t07ReceiverLayout_finalCell
#axiomsClean t07_chunked_overlap
#axiomsClean t07_chunked_agrees_with_t07Launch
#axiomsClean example4x2_t07_writer_routes
#axiomsClean example4x2_t07K17Pid_overlap
#axiomsClean example1x2_straddle_t07K17Pid_split
#axiomsClean example4x2_t07K17Pid_noWait_fails
#axiomsClean example4x2_t07_chunked_overlap
#axiomsClean example4x2_t07_chunked_noWait_fails
#axiomsClean t07_zeroWaitVal_invalid
#axiomsClean t07_aliasedFlag_invalid
#axiomsClean t07_mixedFamily_invalid

#print_trust_assumptions t07WriterCta_started
#print_trust_assumptions t07WriterCta_emits_copyTransfer
#print_trust_assumptions t07K17PidLayout_outputs_partition_remote
#print_trust_assumptions t07K17PidLayout_valid_t07Launch
#print_trust_assumptions t07K17PidLayout_overlap
#print_trust_assumptions t07K17PidLayout_agrees_with_t07Launch
#print_trust_assumptions t07_chunked_overlap
#print_trust_assumptions t07_chunked_agrees_with_t07Launch
#print_trust_assumptions example4x2_t07_writer_routes
#print_trust_assumptions example4x2_t07K17Pid_overlap
#print_trust_assumptions example1x2_straddle_t07K17Pid_split
#print_trust_assumptions example4x2_t07K17Pid_noWait_fails

end
end VeriTile.Bench.Equiv.AgGemmOverlap.T07ChunkedLink
