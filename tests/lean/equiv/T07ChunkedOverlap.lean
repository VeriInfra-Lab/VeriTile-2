import VeriTile.Equiv.ChunkedMulti
import bench.equiv.ag_gemm_overlap.T07ChunkedLink
import VeriTile.Staging.Equiv.EquivLibSpec
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1575). Public client (zero `open private`) for:
1. Backward specialization of signed `Chunked.Layout` / `Chunked.overlap`
   (`VeriTile.Staging.Equiv.EquivLibSpec`, signed in #244/#1565) into the generalized
   multi-producer / `.shmem`-wait `ChunkedMulti.MultiLayout` (`VeriTile.Equiv.ChunkedMulti`),
   with literal `Launch Nat` equality and concrete witness on `Chunked.Example.layout`.
2. Interface-level link from Tutorial 07's geometry, addresses, initial state, and S7.1
   output definitions (`bench.equiv.ag_gemm_overlap.T07ChunkedLink`) to
   `ChunkedMulti.MultiLayout.overlap` on the 4-rank (`2 × 2` multi-node, 3 concurrent
   modelled remote producers and a single receiver CTA) nonzero FP16 fixture for both `.eq`
   and `.ge` `.shmem` waits, both `.global` and `.ownRank` reach, output agreement with full
   `t07Launch` and signed S7.1 `allGatherGemm` (`C[0][128, 0] = 66`) on the remote-shard
   output slice (not K17/K18/relay control flow, multi-CTA tile splitting, or host launch),
   and negative controls (dropped `.shmem` wait → `DataRace` + stale `3575 ≠ 66` +
   `¬ DistEquiv`; `waitVal = 0`, flag aliasing, and mixed `.atomic .sys`/`.shmem` family →
   `¬ Valid`). -/

namespace VeriTile.Tests.Equiv.T07ChunkedOverlap
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv
open VeriTile.Equiv.ChunkedMulti
open VeriTile.Equiv.Optimization
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.Equiv.AgGemmOverlap
open VeriTile.Bench.Equiv.AgGemmOverlap.Examples
open VeriTile.Bench.Equiv.AgGemmOverlap.T07ChunkedLink

noncomputable section

/-! ### Section 1: Backward specialization from signed `Chunked.Layout` -/

/-- Unsigned (#1575). Embed a signed `Chunked.Chunk` (single producer, `.atomic .sys`,
`.eq 1`) into a generalized `MultiChunk`. -/
def ofSignedChunk (pub : Cta) (c : Chunked.Chunk) : MultiChunk where
  publisher := pub
  flag := c.flag
  waitCmp := .eq
  waitVal := 1
  releaseMode := .atomic .sys .release
  acquireMode := .atomic .sys .acquire
  payload := c.payload
  inputs := c.inputs
  outputs := c.outputs
  value := c.value

/-- Unsigned (#1575). Embed a signed `Chunked.Cut` into a `MultiCut`. -/
def ofSignedCut (pub : Cta) (b : Chunked.Cut) : MultiCut where
  compute := b.compute.map (ofSignedChunk pub)
  issue := b.issue

/-- Unsigned (#1575). Embed a signed single-producer `Chunked.Layout` into a generalized
`MultiLayout`. -/
def ofSignedLayout (q : Chunked.Layout) : MultiLayout where
  producers := [q.publisher]
  receiver := q.receiver
  chunks := q.chunks.map (ofSignedChunk q.publisher)

private theorem ofSignedChunk_apply (pub : Cta) (c : Chunked.Chunk) (w : CellWrites) (s : DistState) :
    (ofSignedChunk pub c).apply w s = c.apply w s := rfl

private theorem ofSignedCut_segment (pub : Cta) (b : Chunked.Cut) (w : CellWrites) (a : Agent) :
    (ofSignedCut pub b).segment w a = b.segment w a := by
  simp only [MultiCut.segment, Chunked.Cut.segment, ofSignedCut]
  congr 1
  · funext s
    rw [List.foldl_map]
    rfl
  · funext s
    ext p
    simp only [Set.mem_setOf_eq, List.mem_map]
    constructor
    · rintro ⟨_, ⟨c, hc, rfl⟩, hp⟩
      exact ⟨c, hc, hp⟩
    · rintro ⟨c, hc, hp⟩
      exact ⟨ofSignedChunk pub c, ⟨c, hc, rfl⟩, hp⟩
  · funext s
    ext p
    simp only [Set.mem_setOf_eq, List.mem_map]
    constructor
    · rintro ⟨_, ⟨c, hc, rfl⟩, hp⟩
      exact ⟨c, hc, hp⟩
    · rintro ⟨c, hc, hp⟩
      exact ⟨ofSignedChunk pub c, ⟨c, hc, rfl⟩, hp⟩

private theorem ofSigned_program (pub : Cta) (xs : List Chunked.Cut) (w : CellWrites) (a : Agent) :
    ChunkedMulti.program (xs.map (ofSignedCut pub)) w a = Chunked.program xs w a := by
  simp only [ChunkedMulti.program, Chunked.program]
  congr 1
  · funext i
    rw [List.getElem?_map]
    cases xs[i]? with
    | none => rfl
    | some b => exact ofSignedCut_segment pub b w a
  · funext i s
    rw [List.getElem?_map]
    cases xs[i]? with
    | none => rfl
    | some b => rfl

private theorem ofSigned_chunksFor (q : Chunked.Layout) :
    (ofSignedLayout q).chunksFor q.publisher = q.chunks.map (ofSignedChunk q.publisher) := by
  unfold MultiLayout.chunksFor ofSignedLayout
  dsimp only
  induction q.chunks with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.map_cons, List.filter_cons, ofSignedChunk, decide_true, ite_true]
    exact congrArg _ ih

private theorem ofSigned_publish (pub : Cta) (cs : List Chunked.Chunk) :
    ChunkedMulti.publish (cs.map (ofSignedChunk pub)) = (Chunked.publish cs).map (ofSignedCut pub) := by
  unfold ChunkedMulti.publish Chunked.publish
  rw [List.flatMap_map, List.map_flatMap]
  congr 1
  funext c
  simp only [ofSignedChunk, ofSignedCut, List.map_append, List.map_map, List.map_cons, List.map_nil]
  rfl

private theorem ofSigned_eager (pub : Cta) (before cs : List Chunked.Chunk) :
    ChunkedMulti.eager (before.map (ofSignedChunk pub)) (cs.map (ofSignedChunk pub)) =
      (Chunked.eager before cs).map (ofSignedCut pub) := by
  induction cs generalizing before with
  | nil => rfl
  | cons c cs ih =>
    simp only [ChunkedMulti.eager, Chunked.eager, List.map_cons]
    exact congrArg₂ List.cons rfl (ih [c])

private theorem ofSigned_delayed (pub : Cta) (cs : List Chunked.Chunk) :
    ChunkedMulti.delayed (cs.map (ofSignedChunk pub)) =
      (Chunked.delayed cs).map (ofSignedCut pub) := by
  unfold ChunkedMulti.delayed Chunked.delayed
  rw [List.map_append, List.map_map, List.map_map]
  rfl

/-- Unsigned (#1575). Backward specialization validity: every valid signed `Chunked.Layout`
embeds into a valid `MultiLayout` under the exact same environment and initial state. -/
theorem ofSignedLayout_valid (q : Chunked.Layout) (env : Launch P) (s : DistState)
    (hv : q.Valid env s) :
    (ofSignedLayout q).Valid env s := by
  have hflat : ((ofSignedLayout q).chunks.flatMap fun c => c.flag :: c.payload.map Prod.fst) =
      q.chunks.flatMap fun c => c.flag :: c.payload.map Prod.fst := by
    simp only [ofSignedLayout, List.flatMap_map]
    rfl
  refine
    { canonicalWrites := hv.canonicalWrites
      producersNodup := List.nodup_singleton q.publisher
      different := by
        simp only [ofSignedLayout, List.mem_singleton]
        exact hv.different.symm
      chunkPublisher := by
        intro c hc
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, _, rfl⟩
        simp [ofSignedLayout, ofSignedChunk]
      dims := ⟨by
        intro p hp
        simp only [ofSignedLayout, List.mem_singleton] at hp
        subst hp
        exact hv.dims.1, hv.dims.2⟩
      waitCondition := by
        intro c hc
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, _, rfl⟩
        exact ⟨Or.inl rfl, Nat.one_pos⟩
      modeAtomic := by
        intro c hc
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, _, rfl⟩
        exact ⟨trivial, trivial⟩
      modePairs := by
        intro c hc pv _
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, _, rfl⟩
        exact ⟨rfl, rfl, trivial, trivial⟩
      fresh := by
        rw [hflat]
        exact hv.fresh
      separate := by
        intro c hc p hp
        rw [hflat]
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, hd, rfl⟩
        exact hv.separate d hd p hp
      outputVisible := by
        intro c hc p hp
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, hd, rfl⟩
        exact hv.outputVisible d hd p hp
      initial := by
        intro c hc
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, hd, rfl⟩
        exact hv.initial d hd
      shared := by
        intro c hc p hp
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, hd, rfl⟩
        exact hv.shared d hd p hp
      localCells := by
        intro c hc p hp
        simp only [ofSignedLayout, List.mem_map] at hc
        rcases hc with ⟨d, hd, rfl⟩
        exact hv.localCells d hd p hp }

/-- Unsigned (#1575). Backward specialization launch identity: for any consumer cut sequence,
launching `ofSignedLayout q` produces the literally identical `Launch Nat` as `q.launch`. -/
theorem ofSignedLayout_launch_eq (q : Chunked.Layout) (env : Launch P)
    (hdiff : q.publisher ≠ q.receiver) (consumer : List Chunked.Cut) :
    (ofSignedLayout q).launch env (consumer.map (ofSignedCut q.publisher)) =
      q.launch env consumer := by
  simp only [MultiLayout.launch, Chunked.Layout.launch]
  congr 1
  · funext a
    by_cases hr : a = .cta q.receiver
    · subst hr
      have hne : (Agent.cta q.receiver = Agent.cta q.publisher) = False :=
        eq_false fun h => hdiff (Agent.cta.inj h).symm
      simp only [ofSignedLayout, ite_true, hne, ite_false]
      exact ofSigned_program q.publisher consumer env.cells (.cta q.receiver)
    · by_cases hp : a = .cta q.publisher
      · subst hp
        have hne : (Agent.cta q.publisher = Agent.cta q.receiver) = False :=
          eq_false fun h => hdiff (Agent.cta.inj h)
        have hmem : q.publisher ∈ (ofSignedLayout q).producers := by
          simp [ofSignedLayout]
        have hrec : (ofSignedLayout q).receiver = q.receiver := rfl
        rw [hrec]
        simp only [hne, ite_false, ite_true]
        rw [if_pos hmem, ofSigned_chunksFor, ofSigned_publish]
        exact ofSigned_program q.publisher (Chunked.publish q.chunks) env.cells (.cta q.publisher)
      · have hrec : (ofSignedLayout q).receiver = q.receiver := rfl
        rw [hrec]
        simp only [hr, hp, ite_false]
        cases a with
        | cta cta =>
          dsimp only
          have hnotmem : cta ∉ (ofSignedLayout q).producers := by
            simp only [ofSignedLayout, List.mem_singleton]
            intro h
            exact hp (congrArg Agent.cta h)
          rw [if_neg hnotmem]
          rfl
        | rank _ => rfl
        | group _ => rfl
        | thread _ => rfl
  · funext a
    simp only [ofSignedLayout, List.any_cons, List.any_nil, Bool.or_false, decide_eq_true_eq]
    by_cases h : a = .cta q.publisher ∨ a = .cta q.receiver
    · have h' : a = .cta q.receiver ∨ a = .cta q.publisher := h.symm
      simp [h, h']
    · have h' : ¬ (a = .cta q.receiver ∨ a = .cta q.publisher) := fun hx => h hx.symm
      simp [h, h']

/-- Unsigned (#1575). Exact launch identity for eager and delayed schedules under `ofSignedLayout`. -/
theorem ofSignedLayout_launch_eager_delayed_eq (q : Chunked.Layout) (env : Launch P)
    (hdiff : q.publisher ≠ q.receiver) :
    (ofSignedLayout q).launch env (ChunkedMulti.eager [] (ofSignedLayout q).chunks) =
      q.launch env (Chunked.eager [] q.chunks) ∧
    (ofSignedLayout q).launch env (ChunkedMulti.delayed (ofSignedLayout q).chunks) =
      q.launch env (Chunked.delayed q.chunks) := by
  constructor
  · have h1 : ChunkedMulti.eager [] (ofSignedLayout q).chunks =
        (Chunked.eager [] q.chunks).map (ofSignedCut q.publisher) :=
      ofSigned_eager q.publisher [] q.chunks
    rw [h1]
    exact ofSignedLayout_launch_eq q env hdiff (Chunked.eager [] q.chunks)
  · have h2 : ChunkedMulti.delayed (ofSignedLayout q).chunks =
        (Chunked.delayed q.chunks).map (ofSignedCut q.publisher) :=
      ofSigned_delayed q.publisher q.chunks
    rw [h2]
    exact ofSignedLayout_launch_eq q env hdiff (Chunked.delayed q.chunks)

/-- Unsigned (#1575). Backward specialization theorem: `MultiLayout.overlap` recovers the exact
conclusion of signed `Chunked.overlap` for every valid signed `Chunked.Layout`. -/
theorem ofSignedLayout_recovers_chunked_overlap (q : Chunked.Layout) (env : Launch P) (s : DistState)
    (hv : q.Valid env s) (observe : (Addr → MemCell) → O) :
    let x := q.launch env (Chunked.eager [] q.chunks)
    let y := q.launch env (Chunked.delayed q.chunks)
    Safe x s ∧ Completes x s ∧ Safe y s ∧ Completes y s ∧ DistEquiv x y s observe := by
  intro x y
  obtain ⟨hxEq, hyEq⟩ := ofSignedLayout_launch_eager_delayed_eq q env hv.different
  have h := MultiLayout.overlap (ofSignedLayout q) env s (ofSignedLayout_valid q env s hv) observe
  dsimp only at h
  rw [hxEq, hyEq] at h
  exact h

/-- Unsigned (#1575). Concrete specialization witness on signed `Chunked.Example.layout`:
proves `MultiLayout.Valid`, `Safe`, `Completes`, `DistEquiv`, and `CompleteOutput ... (some 18)`
via `ofSignedLayout` and `MultiLayout.overlap_completeOutput`. -/
theorem client_signed_chunked_specialization :
    let q := ofSignedLayout Chunked.Example.layout
    let env := Chunked.Example.environment
    let s := Protocol.Examples.exampleState
    let read := fun m : Addr → MemCell => (m (Chunked.Example.cells 4)).readAs .nat
    let x := q.launch env (ChunkedMulti.eager [] q.chunks)
    let y := q.launch env (ChunkedMulti.delayed q.chunks)
    q.Valid env s ∧
    x = Chunked.Example.layout.launch env (Chunked.eager [] Chunked.Example.layout.chunks) ∧
    y = Chunked.Example.layout.launch env (Chunked.delayed Chunked.Example.layout.chunks) ∧
    Safe x s ∧ Completes x s ∧ Safe y s ∧ Completes y s ∧
    DistEquiv x y s read ∧
    CompleteOutput x s read (some 18) ∧
    CompleteOutput y s read (some 18) := by
  intro q env s read x y
  have hv := ofSignedLayout_valid Chunked.Example.layout env s Chunked.Example.valid
  obtain ⟨hxEq, hyEq⟩ := ofSignedLayout_launch_eager_delayed_eq Chunked.Example.layout env
    Chunked.Example.valid.different
  obtain ⟨sx, cx, sy, cy, heq, hcoX, hcoY⟩ := MultiLayout.overlap_completeOutput q env s hv read
  have h18 : read (finalState q.chunks s).cell = some 18 := by
    rfl
  rw [h18] at hcoX hcoY
  exact ⟨hv, hxEq, hyEq, sx, cx, sy, cy, heq, hcoX, hcoY⟩

/-! ### Section 2: T07 front-end link public clients (zero `open private`) -/

/-- Unsigned (#1575). Public client verifying the front-end bridge between `t07ReceiverLayout`
and Tutorial 07's compiled consumer wait event, producer transfer, and CTA agents on the 4-rank
multi-node shape. -/
theorem client_t07_frontend_bridge :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let src1 : Fin multiNodeShape.w := ⟨1, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    Agent.cta (t07ReceiverCta dst0 pid1) =
      multiNodeShape.k17Agent dst0 pid1 ∧
    Agent.cta (t07ProducerCta dst0 src1) =
      multiNodeShape.intraAgent src1 dst0 ∧
    (ChunkedMulti.awaitChunk (t07ShardChunk multiNodeShape nonzeroA dst0 src1 .eq) []).issue =
      some ((multiNodeShape.shape dst0).waitEvent src1.val, .noValue) ∧
    (ChunkedMulti.awaitChunk (t07ShardChunk multiNodeShape nonzeroA dst0 src1 .ge) []).issue =
      some (.wait (.word (multiNodeShape.readyCell dst0.val src1.val)) .ge multiNodeShape.value
        (.shmem .acquire), .noValue) ∧
    (t07ShardChunk multiNodeShape nonzeroA dst0 src1 .eq).payload.map Prod.fst =
      (multiNodeShape.copyTransfer src1.val src1.val dst0.val).dst ∧
    (t07ShardChunk multiNodeShape nonzeroA dst0 src1 .eq).payload.map Prod.snd =
      multiNodeShape.slicePayload nonzeroA src1.val ∧
    some (⟨.word (t07ShardChunk multiNodeShape nonzeroA dst0 src1 .eq).flag, .set,
      (t07ShardChunk multiNodeShape nonzeroA dst0 src1 .eq).waitVal,
      (t07ShardChunk multiNodeShape nonzeroA dst0 src1 .eq).releaseMode⟩ : Bump) =
      (multiNodeShape.copyTransfer src1.val src1.val dst0.val).completion := by
  intro dst0 src1 pid1
  obtain ⟨hr, hp⟩ := t07ReceiverLayout_agents_eq_t07 multiNodeShape dst0 src1 pid1
  obtain ⟨hweq, hwge⟩ := t07ReceiverLayout_wait_eq_frontend multiNodeShape nonzeroA dst0 src1 []
  obtain ⟨hdst, hpay, hcomp⟩ :=
    t07ReceiverLayout_publish_eq_copyTransfer multiNodeShape nonzeroA dst0 src1 .eq
  exact ⟨hr, hp, hweq, hwge, hdst, hpay, hcomp⟩

/-- Unsigned (#1575). Public client on the 4-rank (`2 × 2` multi-node, 3 concurrent remote
producers) T07 shape with `.eq` `.shmem .acquire` waits (`MultiLayout.overlap`): proves `Safe`,
`Completes`, `DistEquiv`, and concrete nonzero FP16 output `C[0][128, 0] = 66` matching S7.1
`allGatherGemm`. -/
theorem client_4x2_t07_chunked_overlap_eq :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let q := t07ReceiverLayout multiNodeShape nonzeroA dst0 pid1 .eq
    let env := multiNodeShape.t07Launch canonicalWriter
    let x := q.launch env (ChunkedMulti.eager [] q.chunks)
    let y := q.launch env (ChunkedMulti.delayed q.chunks)
    q.producers.length = 3 ∧
    Safe x init ∧ Completes x init ∧
    Safe y init ∧ Completes y init ∧
    DistEquiv x y init (observeRemoteC multiNodeShape dst0) ∧
    (∀ sched f, Run x (x.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ))) ∧
    (∀ sched f, Run y (y.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ))) :=
  example4x2_t07_chunked_overlap .eq (Or.inl rfl)

/-- Unsigned (#1575). Same 4-rank T07 client instantiated with `.ge` `.shmem .acquire` waits
(`waitCmp = .ge`, `waitVal = g.value`). -/
theorem client_4x2_t07_chunked_overlap_ge :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let q := t07ReceiverLayout multiNodeShape nonzeroA dst0 pid1 .ge
    let env := multiNodeShape.t07Launch canonicalWriter
    let x := q.launch env (ChunkedMulti.eager [] q.chunks)
    let y := q.launch env (ChunkedMulti.delayed q.chunks)
    q.producers.length = 3 ∧
    Safe x init ∧ Completes x init ∧
    Safe y init ∧ Completes y init ∧
    DistEquiv x y init (observeRemoteC multiNodeShape dst0) ∧
    (∀ sched f, Run x (x.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ))) ∧
    (∀ sched f, Run y (y.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ))) :=
  example4x2_t07_chunked_overlap .ge (Or.inr rfl)

/-- Unsigned (#1575). Public client showing `.shmem` wait validity and `MultiLayout.overlap`
hold for ANY `.ownRank` environment (`env.reach = .ownRank`) satisfying T07's symmetric-region
and grid-rank requirements (no `.global` reach needed because every payload lives in `dst`'s
own global space). -/
theorem client_4x2_t07_chunked_ownRank {P : Type} (env : Launch P)
    (hreach : env.reach = .ownRank)
    (hput : env.cells.put = DistState.putCell)
    (hsymA : env.symm "A" = Bool.true)
    (hsymR : env.symm "ready" = Bool.true)
    (hgrid : ∀ r, env.gridRank r = 2)
    (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let q := t07ReceiverLayout multiNodeShape nonzeroA dst0 pid1 cmp
    let x := q.launch env (ChunkedMulti.eager [] q.chunks)
    let y := q.launch env (ChunkedMulti.delayed q.chunks)
    env.reach = .ownRank ∧
    q.Valid env init ∧
    Safe x init ∧ Completes x init ∧
    Safe y init ∧ Completes y init ∧
    DistEquiv x y init (observeRemoteC multiNodeShape dst0) ∧
    (∀ sched f, Run x (x.initial init) sched f → Complete f →
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (66 : ℝ))) := by
  intro dst0 pid1 init q x y
  have hinit := makeInit_ok multiNodeShape nonzeroA nonzeroB
  have hv := t07ReceiverLayout_valid multiNodeShape nonzeroA nonzeroB hinit dst0 pid1 cmp hcmp env
    hput hsymA hsymR hgrid
  obtain ⟨sx, cx, fx⟩ := MultiLayout.eager_correct q env init hv
  obtain ⟨sy, cy, _⟩ := MultiLayout.delayed_correct q env init hv
  obtain ⟨_, _, _, _, heq⟩ := MultiLayout.overlap q env init hv (observeRemoteC multiNodeShape dst0)
  obtain ⟨_, _, cxG, _, _, _, h66G, _⟩ := example4x2_t07_chunked_overlap cmp hcmp
  have hvG := t07ReceiverLayout_valid_t07Launch multiNodeShape nonzeroA nonzeroB hinit dst0 pid1 cmp hcmp
  obtain ⟨_, _, fxG⟩ := MultiLayout.eager_correct q (multiNodeShape.t07Launch canonicalWriter) init hvG
  obtain ⟨scG, fG, hrG, hcG, _⟩ := cxG
  refine ⟨hreach, hv, sx, cx, sy, cy, heq, fun sched f hr hc => ?_⟩
  have hfinal : (finalState q.chunks init).cell (multiNodeShape.cCell 0 128 0) =
      MemCell.of .fp16 (some (66 : ℝ)) := by
    have h1 := congrFun (fxG scG fG hrG hcG) (multiNodeShape.cCell 0 128 0)
    exact h1.symm.trans (h66G scG fG hrG hcG)
  rw [fx sched f hr hc]
  exact hfinal

/-- Unsigned (#1575). Public client verifying exact output agreement between `t07ReceiverLayout`
(`eager` and `delayed`), full `multiNodeShape.t07Launch canonicalWriter`, and signed S7.1
`allGatherGemm`. -/
theorem client_4x2_t07_chunked_agrees_t07Launch
    (order : multiNodeShape.RelayStreamOrder) (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let q := t07ReceiverLayout multiNodeShape nonzeroA dst0 pid1 cmp
    let env := multiNodeShape.t07Launch canonicalWriter
    let x := q.launch env (ChunkedMulti.eager [] q.chunks)
    let y := q.launch env (ChunkedMulti.delayed q.chunks)
    ∀ sched_x f_x, Run x (x.initial init) sched_x f_x → Complete f_x →
    ∀ sched_y f_y, Run y (y.initial init) sched_y f_y → Complete f_y →
    ∀ sched_t f_t, Run env (env.initial init) sched_t f_t → Complete f_t →
      observeRemoteC multiNodeShape dst0 f_x.mem.cell =
        observeRemoteC multiNodeShape dst0 f_t.mem.cell ∧
      observeRemoteC multiNodeShape dst0 f_y.mem.cell =
        observeRemoteC multiNodeShape dst0 f_t.mem.cell ∧
      observeRemoteC multiNodeShape dst0 f_x.mem.cell =
        specRemoteC multiNodeShape nonzeroA nonzeroB dst0 := by
  intro dst0 pid1 init q env x y sx fx hrx hcx sy fy hry hcy st ft hrt hct
  have hinit := makeInit_ok multiNodeShape nonzeroA nonzeroB
  obtain ⟨hxt, hyt⟩ := t07_chunked_agrees_with_t07Launch multiNodeShape nonzeroA nonzeroB hinit
    order dst0 pid1 cmp hcmp sx fx hrx hcx sy fy hry hcy st ft hrt hct
  obtain ⟨_, _, _, _, _, _, _, hfxSpec, _⟩ :=
    t07_chunked_overlap multiNodeShape nonzeroA nonzeroB hinit dst0 pid1 cmp hcmp
  exact ⟨hxt, hyt, hfxSpec sx fx hrx hcx⟩

/-- Unsigned (#1575). Public negative client: dropping chunk 0's `.shmem` ready wait on the
4-rank T07 layout produces a concrete `DataRace` (`¬ DRF`, `¬ Safe`), a completed stale-read
run outputting `C[0][128, 0] = 3575 ≠ 66`, and `¬ DistEquiv` against both eager and delayed
launches. -/
theorem client_4x2_t07_chunked_noWait_fails (cmp : Cmp) (hcmp : cmp = .eq ∨ cmp = .ge) :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let q := t07ReceiverLayout multiNodeShape nonzeroA dst0 pid1 cmp
    let env := multiNodeShape.t07Launch canonicalWriter
    let c0 := t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ cmp
    let cs := [t07ShardChunk multiNodeShape nonzeroA dst0 ⟨2, by decide⟩ cmp,
               t07ShardChunk multiNodeShape nonzeroA dst0 ⟨3, by decide⟩ cmp]
    let bad := q.launch env (ChunkedMulti.eager [c0] cs)
    let x := q.launch env (ChunkedMulti.eager [] q.chunks)
    let y := q.launch env (ChunkedMulti.delayed q.chunks)
    (∃ sched f, Run bad (bad.initial init) sched f ∧ DataRace bad f.history) ∧
    ¬ DRF bad init ∧
    ¬ Safe bad init ∧
    (∃ sched f, Run bad (bad.initial init) sched f ∧ Complete f ∧
      f.mem.cell (multiNodeShape.cCell 0 128 0) = MemCell.of .fp16 (some (3575 : ℝ)) ∧
      f.mem.cell (multiNodeShape.cCell 0 128 0) ≠ MemCell.of .fp16 (some (66 : ℝ))) ∧
    ¬ DistEquiv bad x init (observeRemoteC multiNodeShape dst0) ∧
    ¬ DistEquiv bad y init (observeRemoteC multiNodeShape dst0) :=
  example4x2_t07_chunked_noWait_fails cmp hcmp

/-- Unsigned (#1575). Public negative client: invalid wait threshold (`waitVal = 0`),
aliased remote ready flags, and mixed `.atomic .sys .release` / `.shmem .acquire` families
all fail `MultiLayout.Valid`. -/
theorem client_t07_invalid_layouts :
    let dst0 : Fin multiNodeShape.w := ⟨0, by decide⟩
    let pid1 : Fin multiNodeShape.activeCtas := ⟨1, by decide⟩
    let init := makeInit multiNodeShape nonzeroA nonzeroB
    let env := multiNodeShape.t07Launch canonicalWriter
    let c1 := t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ .eq
    let cZero := { t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ .ge with waitVal := 0 }
    let cAlias := { t07ShardChunk multiNodeShape nonzeroA dst0 ⟨2, by decide⟩ .eq with flag := c1.flag }
    let cMixed := { t07ShardChunk multiNodeShape nonzeroA dst0 ⟨1, by decide⟩ .eq with
                    releaseMode := .atomic .sys .release }
    let qZero : MultiLayout := ⟨[t07ProducerCta dst0 ⟨1, by decide⟩], t07ReceiverCta dst0 pid1, [cZero]⟩
    let qAlias : MultiLayout :=
      ⟨[t07ProducerCta dst0 ⟨1, by decide⟩, t07ProducerCta dst0 ⟨2, by decide⟩],
       t07ReceiverCta dst0 pid1, [c1, cAlias]⟩
    let qMixed : MultiLayout := ⟨[t07ProducerCta dst0 ⟨1, by decide⟩], t07ReceiverCta dst0 pid1, [cMixed]⟩
    ¬ qZero.Valid env init ∧ ¬ qAlias.Valid env init ∧ ¬ qMixed.Valid env init :=
  ⟨t07_zeroWaitVal_invalid, t07_aliasedFlag_invalid, t07_mixedFamily_invalid⟩

/-! ### Section 3: Axiom and trust-assumption audits -/

#axiomsClean ofSignedLayout_valid
#axiomsClean ofSignedLayout_launch_eq
#axiomsClean ofSignedLayout_launch_eager_delayed_eq
#axiomsClean ofSignedLayout_recovers_chunked_overlap
#axiomsClean client_signed_chunked_specialization
#axiomsClean client_t07_frontend_bridge
#axiomsClean client_4x2_t07_chunked_overlap_eq
#axiomsClean client_4x2_t07_chunked_overlap_ge
#axiomsClean client_4x2_t07_chunked_ownRank
#axiomsClean client_4x2_t07_chunked_agrees_t07Launch
#axiomsClean client_4x2_t07_chunked_noWait_fails
#axiomsClean client_t07_invalid_layouts

#print_trust_assumptions ofSignedLayout_recovers_chunked_overlap
#print_trust_assumptions client_signed_chunked_specialization
#print_trust_assumptions client_4x2_t07_chunked_overlap_eq
#print_trust_assumptions client_4x2_t07_chunked_overlap_ge
#print_trust_assumptions client_4x2_t07_chunked_ownRank
#print_trust_assumptions client_4x2_t07_chunked_agrees_t07Launch
#print_trust_assumptions client_4x2_t07_chunked_noWait_fails
#print_trust_assumptions client_t07_invalid_layouts

end
end VeriTile.Tests.Equiv.T07ChunkedOverlap
