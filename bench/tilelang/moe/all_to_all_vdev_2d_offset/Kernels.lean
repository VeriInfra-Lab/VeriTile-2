import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Interp.Reflect
import VeriTile.Interp.Run.Grid
import VeriTile.Interp.Carrier.FPValue

/-!
# K-M.19 (#284): TileScale `all_to_all_vdev_2d_offset` — Hand-Written Transcription & Interp Execution

**Admission status:** TileScale front-end admission (`#1606`) landed on 2026-12-20 via #2375,
but lowering an admitted program to a `Dist.Launch` is not implemented, so this
module is a **hand-written Lean transcription** checked against the authored TileScale Python
source `bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py` (targeting
the pinned TileScale API `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`) by
`check_sources.py`.

Contents:
1. **TileScale primitive-to-S2 event lowerings** via `VeriTile.TileLang.Scale.Mem` and
   `VeriTile.TileLang.Scale.Comm` for every distributed primitive in
   `all_to_all_vdev_2d_offset.py` (`T.get_rank`, `T.get_num_ranks`, plain and releasing `T.st`,
   acquiring `T.wait_eq`, GPU-scope `T.atom_add`, W1 `T.get_block`), positive cross-rank and
   same-rank `SyncEdge` theorems, and negative controls (downgraded `gpu` scope, `volatile` wait,
   `weak` store, W1 `T.get_block`, and `T.barrier_blocks` E-TS19).
2. **Pure functional reference** for variable-size 2D-offset all-to-all (flat `major_align = 1`
   and per-row aligned `major_align = 4`) plus the concrete asymmetric two-rank fixture
   (`TWO_RANK_FIXTURE`) with exact software BF16 representability.
3. **Reflected local kernels** (`reflect_kernel`) for all four phases — including dynamic
   variable-length row pulls via `Stmt.forRangeDyn`, zero-length splits, round-robin task
   ordering, and the repaired `cw` writeback loop — executed in `VeriTile.Interp.Run.runGrid`
   over the software BF16 carrier (`VeriTile.Interp.FPValue.partialAlgebra .bf16 .ieeeValue`)
   and proved to match the reference output cell for cell.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffset

open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.TileLang.Scale
open VeriTile.Triton VeriTile.Triton.FP VeriTile.Interp

/-! ## 1. TileScale Primitive Lowerings & Synchronization Edges -/

/-- API pin tag used for all TileScale calls in `all_to_all_vdev_2d_offset.py`. -/
def apiPin : Mem.Source := .tileScale71e7145

/-- `T.get_rank()` lowers to the empty event list, identical to `dl.rank`. -/
theorem lower_get_rank (x : Args) :
    Rows.TileScale.«get_rank».instantiate x = some (.events []) :=
  (Comm.get_rank_eq_dl x).1.trans (Comm.get_rank_eq_dl x).2

/-- `T.get_num_ranks()` lowers to the empty event list, identical to `dl.num_ranks`. -/
theorem lower_get_num_ranks (x : Args) :
    Rows.TileScale.«get_num_ranks».instantiate x = some (.events []) :=
  (Comm.get_num_ranks_eq_dl x).1.trans (Comm.get_num_ranks_eq_dl x).2

/-- Phase 2 peer-remapped metadata store `T.st(dst, val, scope="gpu", sem="weak", dst_pe=peer)`
lowers to a W1 plain store on the resolved peer cell. -/
theorem lower_meta_plain_store (p : Addr) (x : Args) :
    Mem.lower apiPin .st "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .store p .plain]]) :=
  rfl

/-- Phase 2 / Phase 4 flag publication `T.st(flag, 1, scope="sys", sem="release", dst_pe=peer)`
lowers to a system-scope atomic release store. -/
theorem lower_sys_release_store (flag : Addr) (x : Args) :
    Mem.lower apiPin .st "sys" "release" { x with cells := [flag] } =
      some (.lanes [[.access .store flag (.atomic .sys .release)]]) :=
  rfl

/-- Phase 2 / Phase 4 flag wait `T.wait_eq(flag, 1, scope="sys", semantics="acquire")`
lowers to a system-scope atomic acquire equality wait (matching `dl.wait`). -/
theorem lower_sys_acquire_wait (flag : Addr) (expected : Nat) (x : Args) :
    Comm.lowerWait .eq "sys" "acquire" { x with word := flag, value := expected } =
      some (.events [.wait (.word flag) .eq expected (.atomic .sys .acquire)]) :=
  rfl

/-- Phase 3 / Phase 4 local grid barrier arrival `T.atom_add(bar, 1, scope="gpu", sem="release")`
lowers to a GPU-scope atomic release update. -/
theorem lower_grid_atom_add_release (bar : Addr) (x : Args) :
    Mem.lower apiPin .atomAdd "gpu" "release" { x with cells := [bar] } =
      some (.lanes [[.access .update bar (.atomic .gpu .release)]]) :=
  rfl

/-- Phase 3 / Phase 4 local grid barrier wait `T.wait_eq(bar, num_ctas, scope="gpu", semantics="acquire")`
lowers to a GPU-scope atomic acquire equality wait. -/
theorem lower_grid_acquire_wait (bar : Addr) (numCtas : Nat) (x : Args) :
    Comm.lowerWait .eq "gpu" "acquire" { x with word := bar, value := numCtas } =
      some (.events [.wait (.word bar) .eq numCtas (.atomic .gpu .acquire)]) :=
  rfl

/-- Phase 4 payload pull `T.get_block(T.address_of(src), T.address_of(dst), count, peer)` lowers to W1 plain per-lane
load-then-store pairs with no built-in completion edge (E-TS1, E-TS3, W1). -/
theorem lower_get_block (x : Args) (h : x.src.length = x.dst.length) :
    Rows.TileScale.«get_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st Rows.TileScale.«get_block» (by simp [Comm.copyRows]) x h).1

/-- Positive control: system-scope release store (`T.st`, `"sys"`, `"release"`) paired with
system-scope acquire wait (`T.wait_eq`, `"sys"`, `"acquire"`) establishes a cross-rank
`SyncEdge` between arbitrary agents (including distinct ranks). -/
theorem sys_release_acquire_crossRank_syncEdge (reach : ShmemReach) (p flag : Addr)
    (writer reader : Agent) (expected : Nat) :
    SyncEdge reach p
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq expected (.atomic .sys .acquire)) :=
  ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- Positive control: GPU-scope `T.atom_add(..., scope="gpu", sem="release")` paired with
`T.wait_eq(..., scope="gpu", semantics="acquire")` establishes a same-rank `SyncEdge`
across CTAs of the same GPU (Phase 3 and Phase 4 grid handoffs). -/
theorem gpu_grid_barrier_sameRank_syncEdge (reach : ShmemReach) (p bar : Addr)
    {cta0 cta1 : Agent} (hsame : cta0.rankOf = cta1.rankOf) (numCtas : Nat) :
    SyncEdge reach p
      (cta0, .access .update bar (.atomic .gpu .release))
      (cta1, .wait (.word bar) .eq numCtas (.atomic .gpu .acquire)) :=
  ⟨.word bar, .atomic .gpu .release, .atomic .gpu .acquire, rfl, rfl,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, hsame]⟩

/-- Negative control 1: downgrading the cross-rank metadata/completion handshake from `"sys"`
to `"gpu"` scope loses `SyncEdge` across distinct ranks. -/
theorem gpu_scope_crossRank_no_syncEdge (reach : ShmemReach) (p flag : Addr)
    {writer reader : Agent} (hne : writer.rankOf ≠ reader.rankOf) (expected : Nat) :
    ¬ SyncEdge reach p
      (writer, .access .store flag (.atomic .gpu .release))
      (reader, .wait (.word flag) .eq expected (.atomic .gpu .acquire)) :=
  not_syncEdge_of_acquire_gpu (c := .word flag) (o := .acquire) rfl hne

/-- Negative control 2: downgrading `T.wait_eq` semantics from `"acquire"` to `"volatile"`
lowers to a W1 plain poll and yields no `SyncEdge`. -/
theorem volatile_wait_no_syncEdge (reach : ShmemReach) (p flag : Addr)
    (writer reader : Agent) (expected : Nat) (x : Args) :
    Comm.lowerWait .eq "sys" "volatile" { x with word := flag, value := expected } =
      some (.events [.wait (.word flag) .eq expected .plain]) ∧
    ¬ SyncEdge reach p
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq expected .plain) := by
  refine ⟨rfl, ?_⟩
  exact not_syncEdge_of_plain (c := .word flag) (.inr rfl)

/-- Negative control 3: downgrading `T.st` semantics from `"release"` to `"weak"` lowers to
a W1 plain store and yields no `SyncEdge`. -/
theorem weak_store_no_syncEdge (reach : ShmemReach) (p flag : Addr)
    (writer reader : Agent) (expected : Nat) (x : Args) :
    Mem.lower apiPin .st "sys" "weak" { x with cells := [flag] } =
      some (.lanes [[.access .store flag .plain]]) ∧
    ¬ SyncEdge reach p
      (writer, .access .store flag .plain)
      (reader, .wait (.word flag) .eq expected (.atomic .sys .acquire)) := by
  refine ⟨rfl, ?_⟩
  exact not_syncEdge_of_plain (c := .word flag) (.inl rfl)

/-- Negative control 4: W1 `T.get_block` lane events are plain accesses and establish no
`SyncEdge` on their own (requiring the explicit completion handshake). -/
theorem get_block_plain_no_syncEdge (reach : ShmemReach) (p src dst : Addr)
    (a b : Agent) (y : Event) :
    ¬ SyncEdge reach p (a, .access .store dst .plain) (b, y) ∧
    ¬ SyncEdge reach p (a, .access .load src .plain) (b, y) := by
  refine ⟨not_syncEdge_of_plain (c := .word dst) (.inl rfl), ?_⟩
  rintro ⟨_, _, _, hr, _, _⟩
  simp [Event.releaseOf?, AccessKind.writes] at hr

/-- Negative control 5: `T.barrier_blocks` has no Triton-distributed counterpart in
`Scale.Comm.noCounterpart` and lacks an exit acquire (E-TS19), so `all_to_all_vdev_2d_offset.py`
deliberately avoids it. -/
theorem barrier_blocks_avoided :
    Rows.TileScale.«barrier_blocks» ∈ Comm.noCounterpart := by
  simp [Comm.noCounterpart]

/-! ## 2. Pure Reference Specification & Asymmetric Two-Rank Fixture -/

/-- Flat exclusive prefix scan (`major_align ≤ 1`). -/
def exclusiveScan (splits : List Nat) : List Nat :=
  let rec go (acc : Nat) : List Nat → List Nat
    | [] => []
    | x :: xs => acc :: go (acc + x) xs
  go 0 splits

/-- Per-row aligned exclusive prefix scan (`major_align > 1`, matching D2:125–133 and
`all_to_all_vdev_2d_offset.py` Phase 3): each row of `minor` entries ends by aligning
the running total to `max(ceil_A(acc), A)`. Structurally recursive so `decide` reduces it. -/
def alignedScan (splits : List Nat) (major minor align : Nat) : List Nat :=
  if align ≤ 1 then exclusiveScan splits
  else
    let rec goCols (rowBase : Nat) : Nat → Nat → Nat → List Nat × Nat
      | 0, _, acc' => ([], acc')
      | rem + 1, c, acc' =>
        let v := splits.getD (rowBase + c) 0
        let (rest, finalAcc) := goCols rowBase rem (c + 1) (acc' + v)
        (acc' :: rest, finalAcc)
    let rec goRows : Nat → Nat → Nat → List Nat
      | 0, _, _ => []
      | rem + 1, r, acc =>
        let (rowOffs, rowEnd) := goCols (r * minor) minor 0 acc
        let rounded := ((rowEnd + align - 1) / align) * align
        let nextAcc := max rounded align
        rowOffs ++ goRows rem (r + 1) nextAcc
    goRows major 0 0

/-- D2 `rank_in_row = true` index mapping: receiver `d` slot `e * W + s` receives sender `s`'s
slot `d * E + e`. -/
def exchangeMatrix (worldSize expertsPerRank : Nat) (inPerRank : List (List Nat)) :
    List (List Nat) :=
  (List.range worldSize).map fun d =>
    (List.range (expertsPerRank * worldSize)).map fun taskId =>
      let e := taskId / worldSize
      let s := taskId % worldSize
      (inPerRank.getD s []).getD (d * expertsPerRank + e) 0

/-- Concrete asymmetric two-rank fixture (`TWO_RANK_FIXTURE` in `all_to_all_vdev_2d_offset.py`):
`world_size = 2`, `num_experts_per_rank = 2`, `token_stride = 2`, `rank_in_row = true`. -/
def fixtureWorldSize : Nat := 2
def fixtureExpertsPerRank : Nat := 2
def fixtureNSplits : Nat := 4
def fixtureTokenStride : Nat := 2
def fixtureMaxSendRows : Nat := 4
def fixtureMaxRecvRows : Nat := 6

/-- Outgoing splits per rank (non-uniform with zero-length splits on both ranks). -/
def fixtureInSplits : List (List Nat) :=
  [[1, 2, 0, 1], [2, 0, 1, 1]]

/-- Outgoing token rows per rank (4 rows × 2 elements = 8 exact BF16 integers per rank). -/
def fixtureSendData : List (List Nat) :=
  [[11, 12, 21, 22, 23, 24, 31, 32],
   [51, 52, 53, 54, 61, 62, 71, 72]]

def expectedInOffsets : List (List Nat) :=
  [[0, 1, 3, 3], [0, 2, 2, 3]]

def expectedOutSplits : List (List Nat) :=
  [[1, 2, 2, 0], [0, 1, 1, 1]]

def expectedSourceOffsetsPreWb : List (List Nat) :=
  [[0, 0, 1, 2], [3, 2, 3, 3]]

def expectedLocalOffsets : List (List Nat) :=
  [[0, 1, 3, 5], [0, 0, 1, 2]]

def expectedLocalOffsetsAlign4 : List (List Nat) :=
  [[0, 1, 4, 6], [0, 0, 4, 5]]

/-- Expected flattened `recv_data` per rank (`major_align = 1`):
rank 0 receives 5 rows (10 elements), rank 1 receives 3 rows (6 elements). -/
def expectedRecvData : List (List Nat) :=
  [[11, 12, 51, 52, 53, 54, 21, 22, 23, 24],
   [61, 62, 31, 32, 71, 72]]

theorem ref_inOffsets_eq :
    fixtureInSplits.map exclusiveScan = expectedInOffsets := by decide

theorem ref_outSplits_eq :
    exchangeMatrix fixtureWorldSize fixtureExpertsPerRank fixtureInSplits = expectedOutSplits := by
  decide

theorem ref_sourceOffsetsPreWb_eq :
    exchangeMatrix fixtureWorldSize fixtureExpertsPerRank expectedInOffsets =
      expectedSourceOffsetsPreWb := by
  decide

theorem ref_localOffsets_eq :
    expectedOutSplits.map exclusiveScan = expectedLocalOffsets := by decide

theorem ref_localOffsets_align4_eq :
    expectedOutSplits.map (fun s => alignedScan s 2 2 4) = expectedLocalOffsetsAlign4 := by decide

/-- D2:130 empty-row alignment witness: an empty expert row `[0, 0]` still reserves
`MAJOR_ALIGN = 4` rows (`[0, 0, 4, 5]`). -/
theorem ref_empty_row_align4 :
    alignedScan [0, 0, 1, 1] 2 2 4 = [0, 0, 4, 5] := by decide

/-- Exact software BF16 representability for every payload cell in the two-rank fixture. -/
def bf16OfNat (n : Nat) : FP.Value .bf16 := FP.round .bf16 .ieeeValue (n : ℚ)

theorem fixture_send_bf16_exact :
    ((fixtureSendData.flatten).all fun n => (bf16OfNat n).toRat? == some (n : ℚ)) = Bool.true := by
  decide +kernel

theorem fixture_recv_bf16_exact :
    ((expectedRecvData.flatten).all fun n => (bf16OfNat n).toRat? == some (n : ℚ)) = Bool.true := by
  decide +kernel

/-! ## 3. Reflected Local Kernels & `VeriTile.Interp.Run.runGrid` Two-Rank Execution -/

private def natAdd (a b : Op .nat []) : Op .nat [] := .add .nat .nil a b
private def natMul (a b : Op .nat []) : Op .nat [] := .mul .nat .nil a b
private def natDiv (a b : Op .nat []) : Op .nat [] := .floorDiv .nat .nil a b
private def natMod (a b : Op .nat []) : Op .nat [] := .mod .nat .nil a b

/-- Phase 1 reflected kernel: exclusive prefix scan of `in_splits[pid * 4 + k]` into
`in_offsets[pid * 4 + k]` for each rank `pid ∈ [0, 2)`. -/
def phase1OutgoingScanKernel : ComputeKernel :=
  let pid := Op.programId 0
  let base := natMul pid (.constNat 4)
  .mk ["in_splits"] ["in_offsets"]
    [ .assign .nat [] "acc" (.alg (.constNat 0)),
      .forLoop "k" 4
        [ .assign .nat [] "addr" (.alg (natAdd base (.ref .nat [] "k"))),
          .assign .nat [] "val" (.alg (.load .nat (.region "in_splits" (.ref .nat [] "addr")) .none)),
          .store .nat [] (.region "in_offsets" (.ref .nat [] "addr")) (.alg (.ref .nat [] "acc")) .none,
          .assign .nat [] "acc" (.alg (natAdd (.ref .nat [] "acc") (.ref .nat [] "val"))) ] ]

/-- Phase 2 reflected kernel: cross-rank split and source-offset transpose routing
(`rank_in_row = true`), matching `all_to_all_vdev_2d_offset.py` Phase 2 and D2:181–197. -/
def phase2MetadataTransposeKernel : ComputeKernel :=
  let rank := Op.programId 0
  let worldSize := Op.constNat 2
  let experts := Op.constNat 2
  let nsplits := Op.constNat 4
  let idx := Op.ref .nat [] "idx"
  let peerOff := natDiv idx experts
  let peer := natMod (natAdd rank peerOff) worldSize
  let e := natMod idx experts
  let dstOff := natAdd (natMul e worldSize) rank
  let ldIdx := natAdd (natMul peer experts) e
  let srcAddr := natAdd (natMul rank nsplits) ldIdx
  let dstAddr := natAdd (natMul peer nsplits) dstOff
  .mk ["in_splits", "in_offsets"] ["out_splits", "source_offset"]
    [ .forLoop "idx" 4
        [ .assign .nat [] "src_addr" (.alg srcAddr),
          .assign .nat [] "dst_addr" (.alg dstAddr),
          .assign .nat [] "split_val"
            (.alg (.load .nat (.region "in_splits" (.ref .nat [] "src_addr")) .none)),
          .assign .nat [] "off_val"
            (.alg (.load .nat (.region "in_offsets" (.ref .nat [] "src_addr")) .none)),
          .store .nat [] (.region "out_splits" (.ref .nat [] "dst_addr"))
            (.alg (.ref .nat [] "split_val")) .none,
          .store .nat [] (.region "source_offset" (.ref .nat [] "dst_addr"))
            (.alg (.ref .nat [] "off_val")) .none ] ]

/-- Phase 3 reflected kernel: local exclusive prefix scan of received `out_splits` into
`local_split_offset` (`major_align = 1`) for each rank `pid ∈ [0, 2)`. -/
def phase3IncomingScanKernel : ComputeKernel :=
  let pid := Op.programId 0
  let base := natMul pid (.constNat 4)
  .mk ["out_splits"] ["local_split_offset"]
    [ .assign .nat [] "acc" (.alg (.constNat 0)),
      .forLoop "k" 4
        [ .assign .nat [] "addr" (.alg (natAdd base (.ref .nat [] "k"))),
          .assign .nat [] "val" (.alg (.load .nat (.region "out_splits" (.ref .nat [] "addr")) .none)),
          .store .nat [] (.region "local_split_offset" (.ref .nat [] "addr"))
            (.alg (.ref .nat [] "acc")) .none,
          .assign .nat [] "acc" (.alg (natAdd (.ref .nat [] "acc") (.ref .nat [] "val"))) ] ]

/-- Phase 4 reflected kernel: Loop 1 pulls variable-size BF16 row slices in D2 round-robin
order `task_id = (idx + rank) % 4` using dynamic `forRangeDyn` over `split_cnt` (skipping
0-length splits cleanly); Loop 2 (`cw` repair) writes `local_split_offset` back into
`source_offset`. -/
def phase4PullAndWritebackKernel : ComputeKernel :=
  let rank := Op.programId 0
  let nsplits := Op.constNat 4
  let worldSize := Op.constNat 2
  let stride := Op.constNat 2
  let sendRankElems := Op.constNat 8
  let recvRankElems := Op.constNat 12
  let metaBase := natMul rank nsplits
  let idx := Op.ref .nat [] "idx"
  let taskId := natMod (natAdd idx rank) nsplits
  let metaAddr := natAdd metaBase (.ref .nat [] "task_id")
  let peer := natMod (.ref .nat [] "task_id") worldSize
  let srcElemAddr :=
    natAdd (natMul (.ref .nat [] "peer") sendRankElems)
      (natAdd (natMul (natAdd (.ref .nat [] "src_row") (.ref .nat [] "r")) stride)
        (.ref .nat [] "c"))
  let dstElemAddr :=
    natAdd (natMul rank recvRankElems)
      (natAdd (natMul (natAdd (.ref .nat [] "dst_row") (.ref .nat [] "r")) stride)
        (.ref .nat [] "c"))
  .mk ["out_splits", "source_offset", "local_split_offset", "send_data"]
      ["recv_data", "source_offset"]
    [ -- Loop 1: variable-size 2D payload pull (no source_offset writeback inside this loop)
      .forLoop "idx" 4
        [ .assign .nat [] "task_id" (.alg taskId),
          .assign .nat [] "meta_addr" (.alg metaAddr),
          .assign .nat [] "peer" (.alg peer),
          .assign .nat [] "split_cnt"
            (.alg (.load .nat (.region "out_splits" (.ref .nat [] "meta_addr")) .none)),
          .assign .nat [] "src_row"
            (.alg (.load .nat (.region "source_offset" (.ref .nat [] "meta_addr")) .none)),
          .assign .nat [] "dst_row"
            (.alg (.load .nat (.region "local_split_offset" (.ref .nat [] "meta_addr")) .none)),
          .forRangeDyn "r" (.constNat 0) (.ref .nat [] "split_cnt") (.constNat 1)
            [ .forLoop "c" 2
                [ .assign .nat [] "src_elem" (.alg srcElemAddr),
                  .assign .nat [] "dst_elem" (.alg dstElemAddr),
                  .assign .bf16 [] "tok"
                    (.alg (.load .bf16 (.region "send_data" (.ref .nat [] "src_elem")) .none)),
                  .store .bf16 [] (.region "recv_data" (.ref .nat [] "dst_elem"))
                    (.alg (.ref .bf16 [] "tok")) .none ] ] ],
      -- Loop 2 (cw repair): write back local_split_offset into source_offset
      .forLoop "idx" 4
        [ .assign .nat [] "task_id" (.alg taskId),
          .assign .nat [] "meta_addr" (.alg metaAddr),
          .assign .nat [] "local_off"
            (.alg (.load .nat (.region "local_split_offset" (.ref .nat [] "meta_addr")) .none)),
          .store .nat [] (.region "source_offset" (.ref .nat [] "meta_addr"))
            (.alg (.ref .nat [] "local_off")) .none ] ]

reflect_kernel phase1OutgoingScanKernel
reflect_kernel phase2MetadataTransposeKernel
reflect_kernel phase3IncomingScanKernel
reflect_kernel phase4PullAndWritebackKernel

theorem phase1_toReal_mirror :
    phase1OutgoingScanKernel.mirror.toReal = phase1OutgoingScanKernel :=
  phase1OutgoingScanKernel.toReal_mirror

theorem phase2_toReal_mirror :
    phase2MetadataTransposeKernel.mirror.toReal = phase2MetadataTransposeKernel :=
  phase2MetadataTransposeKernel.toReal_mirror

theorem phase3_toReal_mirror :
    phase3IncomingScanKernel.mirror.toReal = phase3IncomingScanKernel :=
  phase3IncomingScanKernel.toReal_mirror

theorem phase4_toReal_mirror :
    phase4PullAndWritebackKernel.mirror.toReal = phase4PullAndWritebackKernel :=
  phase4PullAndWritebackKernel.toReal_mirror

/-- Software BF16 interpreter carrier (exact IEEE-754 BF16 words, no arithmetic stubs). -/
def bf16Carrier : CAlgebra (Option (FP.Value .bf16)) :=
  FPValue.partialAlgebra .bf16 .ieeeValue

/-- Initial interpreter state for the asymmetric two-rank fixture:
`in_splits` holds flattened `[1, 2, 0, 1, 2, 0, 1, 1]`, `send_data` holds the 16 exact
BF16 payload elements (`[11, 12, ..., 71, 72]`), and all destination cells start at sentinel 0. -/
def initialInterpState : State (Option (FP.Value .bf16)) where
  init := fun r o =>
    if r == "in_splits" then
      .mk .nat ((fixtureInSplits.flatten).getD o 0)
    else if r == "send_data" then
      .mk .bf16 (some (bf16OfNat ((fixtureSendData.flatten).getD o 0)))
    else if r == "recv_data" then
      .mk .bf16 (some (bf16OfNat 0))
    else
      .mk .nat 0
  pids := fun _ => 0
  numPids := fun _ => 2
  undef := fun d _ _ => Structural.defaultValue d

/-- Execute all four reflected phases sequentially across `dims = [2]` (two ranks) in
`VeriTile.Interp.Run.runGrid`. -/
def runTwoRankInterp : Option (State (Option (FP.Value .bf16))) := do
  let s1 ← Run.runGrid bf16Carrier phase1OutgoingScanKernel.mirror [2] initialInterpState
  let s2 ← Run.runGrid bf16Carrier phase2MetadataTransposeKernel.mirror [2] s1
  let s3 ← Run.runGrid bf16Carrier phase3IncomingScanKernel.mirror [2] s2
  Run.runGrid bf16Carrier phase4PullAndWritebackKernel.mirror [2] s3

def readNatSlice (s : Option (State (Option (FP.Value .bf16)))) (reg : RegionName)
    (start len : Nat) : Option (List Nat) :=
  s.map fun st => (List.range len).map fun i => (st.read reg (start + i)).read .nat

def readBF16RatSlice (s : Option (State (Option (FP.Value .bf16)))) (reg : RegionName)
    (start len : Nat) : Option (List (Option ℚ)) :=
  s.map fun st => (List.range len).map fun i =>
    ((st.read reg (start + i)).read .bf16).bind FP.Value.toRat?

/-- Full 4-phase pure Lean reference for variable-size 2D-offset all-to-all
(`rank_in_row = true`, `major_align = 1`), matching `all_to_all_vdev_2d_offset_python_ref`. -/
def allToAllVdev2DRef (worldSize expertsPerRank tokenStride : Nat)
    (inSplitsPerRank sendDataPerRank : List (List Nat)) : List (List Nat) :=
  let nsplits := worldSize * expertsPerRank
  let inOffs := inSplitsPerRank.map exclusiveScan
  let outSplits := exchangeMatrix worldSize expertsPerRank inSplitsPerRank
  let srcOffs := exchangeMatrix worldSize expertsPerRank inOffs
  (List.range worldSize).map fun d =>
    (List.range nsplits).flatMap fun taskId =>
      let peer := taskId % worldSize
      let cnt := (outSplits.getD d []).getD taskId 0
      let srcRow := (srcOffs.getD d []).getD taskId 0
      (List.range cnt).flatMap fun j =>
        (List.range tokenStride).map fun c =>
          (sendDataPerRank.getD peer []).getD ((srcRow + j) * tokenStride + c) 0

theorem ref_recvData_eq :
    allToAllVdev2DRef fixtureWorldSize fixtureExpertsPerRank fixtureTokenStride
      fixtureInSplits fixtureSendData = expectedRecvData := by
  decide

-- Executable interpreter readbacks of `runTwoRankInterp` (checked via `#guard`, since
-- `VeriTile.Interp.State` stores cells in `Std.HashMap`).
#guard readNatSlice runTwoRankInterp "in_offsets" 0 4 == some (expectedInOffsets.getD 0 [])
#guard readNatSlice runTwoRankInterp "in_offsets" 4 4 == some (expectedInOffsets.getD 1 [])
#guard readNatSlice runTwoRankInterp "out_splits" 0 4 == some (expectedOutSplits.getD 0 [])
#guard readNatSlice runTwoRankInterp "out_splits" 4 4 == some (expectedOutSplits.getD 1 [])
#guard readNatSlice runTwoRankInterp "local_split_offset" 0 4 == some (expectedLocalOffsets.getD 0 [])
#guard readNatSlice runTwoRankInterp "local_split_offset" 4 4 == some (expectedLocalOffsets.getD 1 [])
#guard readNatSlice runTwoRankInterp "source_offset" 0 4 == some (expectedLocalOffsets.getD 0 [])
#guard readNatSlice runTwoRankInterp "source_offset" 4 4 == some (expectedLocalOffsets.getD 1 [])
#guard readBF16RatSlice runTwoRankInterp "recv_data" 0 10 ==
  some ((expectedRecvData.getD 0 []).map fun n => some (n : ℚ))
#guard readBF16RatSlice runTwoRankInterp "recv_data" 12 6 ==
  some ((expectedRecvData.getD 1 []).map fun n => some (n : ℚ))

end VeriTile.Bench.TileScale.AllToAllVdev2DOffset
