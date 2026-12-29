import bench.dist.tutorials.T06.Proofs.Nodes.Grid
import bench.dist.tutorials.T06.Proofs.Nodes.Readers
import bench.dist.tutorials.T05.Proofs.CappedGrid
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2666 ([2635 follow-up]): Line-by-line comparison and symbolic link between
the signed `T06.Nodes.Readers` model and T08's `ring_reduce` at `RS:612`
(`reduce_scatter.py:612-613`, `638-790`), the intra-node reader that consumes
the K20 scatter.

## Line-by-line findings (`T06.Nodes.Readers` vs `RS:612`)
1. **Kernel bodies (`RS:638-707`):** identical. `T06` imports `ring_reduce`
   from `triton_dist.kernels.nvidia.reduce_scatter`, so `RS:612` and `T06:406`
   call the exact same `ring_reduce` / `ring_reduce_tma` / `ring_reduce_non_tma`
   wrappers and `kernel_ring_reduce_non_tma` / `kernel_ring_reduce_tma` bodies
   (`FinalRead.kernel_ring_reduce_non_tma` verbatim, and `T05.ringAt` with
   constexpr-specialized descriptor bounds and initial sender `FIRST`).
2. **Final outer iteration `step = N - 1` (`num_sms = -1`, `SmsMode.unbounded`):**
   `RS:612-613` passes `num_sms = -1`, which matches `T06:406`'s default
   `num_sms = -1` in both dispatches:
   - `tma = false`: `16` CTAs, `BLOCK_SIZE = 32768`, `num_warps = 32`;
   - `tma = true`: `cdiv(rows, 256) * cdiv(cols, 64)` CTAs, `256 × 64` tiles,
     `num_warps = 4`.
   Under the rank-transpose and region-renaming relabelling
   (`transposeRank : Fin (N * L) → Fin (L * N)`, `"scatter" ↦ "p2p"`,
   `"rs_out" ↦ "output"`), `RS:612`'s reader grid, owner map, actor, read/write
   footprints, and BF16 `readerValues` match `T06.Nodes.Readers` exactly
   (`rs612_unbounded_*` theorems below).
3. **Non-final outer iterations `0 ≤ step < N - 1` (`num_sms = num_reduction_sms`,
   default `15`, `SmsMode.capped sms`):** `RS:612-613` passes
   `num_sms = num_reduction_sms` (default `15` at `RS:149`), **NOT** `-1`.
   `T06.Nodes.Readers` does **not** match this launch configuration:
   - `tma = false` (`RS:790, 721`): grid is `(num_reduction_sms,)` (default `15`),
     not `(16,)` (`rs612_non_tma_grid_differs_from_t06`,
     `rs612_non_tma_owner_differs_from_t06`);
   - `tma = true` (`RS:762-776`): enters the `else` branch with
     `BLOCK_SIZE_N = 128` (not `64`), `num_warps = 8` (not `4`), and capped
     persistent grid `min(cdiv(rows, 256) * cdiv(cols, 128), num_reduction_sms)`
     running multiple grid-stride tiles per CTA
     (`rs612_tma_tile_grid_differs_from_t06`,
     `rs612_tma_capped_stride_differs_from_t06`).
4. **Physical regions, rank coordinates, and stream join (`RS:607-612`):**
   - `RS:612` executes on physical rank `r : Fin (N * L)` reading `"scatter"`
     and writing `reduce_out_buf` (`output` when `N = 1`, or the
     `cur_node_id` slice of `rs_per_node_buf` when `N > 1`, modeled here as
     `"rs_out"` at offset `0..rows*cols-1`), with `begin_idx = local_rank`
     (`= node (transposeRank r)`) and `num_splits = L`.
   - `RS:608 → RS:609 → RS:612` crosses from `stream` to `reduction_stream`
     via `reduction_stream.wait_stream(stream)` (`StreamJoinOrder`), whereas
     `T06.Nodes.Grid` models `T06:398 → T06:406` via same-stream
     `CurrentStreamOrder` (`barrierToReduceUse`) and shares CTA `pid = 0`
     between sender and reader.

## What this module proves (zero trust assumptions, zero `CountingEdge`s)
- Machine-checked divergence witnesses for `step < N - 1` (`num_reduction_sms = 15`);
- Exact structural & BF16 `readerValues` correspondence on `step = N - 1`
  (`num_sms = -1`) under the explicit rank/region relabelling;
- Complete source-matched BF16 execution of `RS:612` for **all** `SmsMode`
  (both `.unbounded` and `.capped sms` for every `0 < sms`, in both `tma = false`
  and `tma = true`), proving `rs612_output_eq_t06_readers` (identical BF16 output
  at every rank and coordinate to `T06.Nodes.Readers` on `transposeRank r`),
  plus concurrent all-CTA `rs612ReaderLaunch` safety (`SoundLaunch`, `DRF`,
  `NoFault`), deadlock-freedom (`CanCompleteFromEveryPrefix`), `Completes`, and
  `ImplementsAll` readback/frame, and a concrete `N = 2, L = 2` non-vacuity
  witness exercising both `step = 0` (`capped 15`) and `step = 1` (`unbounded`)
  for both `tma = false` and `tma = true`. -/

namespace VeriTile.Bench.T08.RingReduceLink
open VeriTile VeriTile.Interp VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.T05Pilot (Coordinate tileAction tileAction_sound tileIndex tileIndex_lt_grid senders)
open VeriTile.Tests.T05Pilot.Whole (tiles)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06 (readBF16 bf16Payload read_written_word)
open VeriTile.Bench.T06.ShardReaders (offset index owner)
open VeriTile.Bench.T06.WholeGrid (numReaders paintState offset_inj idle)
open VeriTile.Bench.T06.Nodes (node localRank rankAt node_rankAt localRank_rankAt rankAt_node_localRank)

noncomputable section
set_option maxRecDepth 25000
set_option maxHeartbeats 500000

/-! ### Part 1: Physical-to-transposed rank, region, address, and agent relabelling -/

/-- Rank-transpose bijection exchanging `(node_id, local_rank)` in `Fin (N * L)`
with `(local_rank, node_id)` in `Fin (L * N)`. Matches `K20Repaired.transposeRank`. -/
def transposeRank {N L : Nat} (r : Fin (N * L)) : Fin (L * N) :=
  rankAt (N := L) (L := N) (localRank r) (node r)

theorem node_transposeRank {N L : Nat} (r : Fin (N * L)) :
    node (transposeRank r) = localRank r :=
  node_rankAt _ _

theorem localRank_transposeRank {N L : Nat} (r : Fin (N * L)) :
    localRank (transposeRank r) = node r :=
  localRank_rankAt _ _

theorem transposeRank_involutive {N L : Nat} (r : Fin (N * L)) :
    transposeRank (transposeRank r) = r := by
  simp only [transposeRank, localRank_rankAt, node_rankAt]
  exact rankAt_node_localRank r

theorem transposeRank_inj {N L : Nat} {r₁ r₂ : Fin (N * L)}
    (h : transposeRank r₁ = transposeRank r₂) : r₁ = r₂ := by
  have := congrArg transposeRank h
  simpa only [transposeRank_involutive] using this

/-- Total rank relabelling on `Nat` matching `transposeRank` on `< N * L`. -/
def relabelRank (N L : Nat) (rk : Rank) : Rank :=
  if h : rk < N * L then (transposeRank (N := N) (L := L) ⟨rk, h⟩).val else rk

theorem relabelRank_fin {N L : Nat} (r : Fin (N * L)) :
    relabelRank N L r.val = (transposeRank r).val := by
  simp [relabelRank, r.isLt]

/-- Region renaming linking `RS:612`'s physical reader buffers (`"scatter"`,
`"rs_out"`) to `T06.Nodes.Readers`'s `"p2p"` and `"output"`. -/
def relabelReaderRegion (reg : RegionName) : RegionName :=
  if reg = "scatter" then "p2p"
  else if reg = "rs_out" then "output"
  else reg

/-- Address relabelling for `RS:612` reader cells. -/
def relabelReaderAddr (N L : Nat) (a : Addr) : Addr :=
  match a.space with
  | .global rk => ⟨.global (relabelRank N L rk), relabelReaderRegion a.region, a.offset⟩
  | _ => a

/-- Agent relabelling for `RS:612` reader CTAs. -/
def relabelReaderAgent (N L : Nat) : Agent → Agent
  | .rank rk => .rank (relabelRank N L rk)
  | .cta ⟨rk, pid⟩ => .cta ⟨relabelRank N L rk, pid⟩
  | .group ⟨rk, pid⟩ g => .group ⟨relabelRank N L rk, pid⟩ g
  | .thread ⟨rk, pid⟩ w t => .thread ⟨relabelRank N L rk, pid⟩ w t

/-! ### Part 2: Exact `RS:612` `ring_reduce` launch geometry & reader model -/

/-- The `num_sms` argument passed to `ring_reduce` at `RS:612-613`:
- `.unbounded` models `num_sms = -1` (final outer iteration `n == nnodes - 1`,
  matching `T06:406` / `RS:818`);
- `.capped sms` models `num_sms = ctx.num_reduction_sms` (default `15` at
  `RS:149`, used on every non-final outer iteration `0 ≤ n < nnodes - 1`). -/
inductive SmsMode where
  | unbounded
  | capped (sms : Nat)
  deriving DecidableEq, Repr

/-- Validity condition for a launchable `SmsMode`: positive SM count in the
capped arm (`ctx.num_reduction_sms > 0`, e.g. default `15`). -/
def SmsMode.Valid : SmsMode → Prop
  | .unbounded => True
  | .capped sms => 0 < sms

/-- Exact `RS:613` selector `num_sms = -1 if n == nnodes - 1 else num_reduction_sms`. -/
def rs612Mode {N : Nat} (numReductionSms : Nat) (step : Fin N) : SmsMode :=
  if step.val = N - 1 then .unbounded else .capped numReductionSms

theorem rs612Mode_last {N : Nat} (hn : 1 ≤ N) (numReductionSms : Nat) :
    rs612Mode (N := N) numReductionSms ⟨N - 1, by omega⟩ = .unbounded := by
  simp [rs612Mode]

theorem rs612Mode_nonlast {N : Nat} (numReductionSms : Nat) (step : Fin N)
    (hlt : step.val < N - 1) :
    rs612Mode numReductionSms step = .capped numReductionSms := by
  have hne : step.val ≠ N - 1 := by omega
  simp [rs612Mode, hne]

/-- Tile count for the `256 × 64` TMA specialization (`RS:750`). -/
def tiles64 (rows cols : Nat) : Nat :=
  ((rows + 255) / 256) * ((cols + 63) / 64)

/-- Tile count for the `256 × 128` TMA specialization (`RS:764`). -/
def tiles128 (rows cols : Nat) : Nat :=
  ((rows + 255) / 256) * ((cols + 127) / 128)

theorem tiles64_eq_whole (rows cols : Nat) :
    tiles64 rows cols = tiles rows cols := rfl

/-- Linear `256 × 128` tile index for coordinate `u : Coordinate rows cols`. -/
def tileIndex128 {rows cols : Nat} (u : Coordinate rows cols) : Nat :=
  u.1.val / 256 * ((cols + 127) / 128) + u.2.val / 128

theorem tileIndex128_lt {rows cols : Nat} (u : Coordinate rows cols) :
    tileIndex128 u < tiles128 rows cols := by
  unfold tileIndex128 tiles128
  have hr : u.1.val / 256 < (rows + 255) / 256 := by
    have := u.1.isLt; omega
  have hc : u.2.val / 128 < (cols + 127) / 128 := by
    have := u.2.isLt; omega
  calc
    u.1.val / 256 * ((cols + 127) / 128) + u.2.val / 128
      < (u.1.val / 256 + 1) * ((cols + 127) / 128) := by
          rw [Nat.succ_mul]; exact Nat.add_lt_add_left hc _
    _ ≤ ((rows + 255) / 256) * ((cols + 127) / 128) :=
          Nat.mul_le_mul_right _ hr

/-- Exact CTA grid width launched by `RS:612` (`RS:721, 750, 763-764, 790`). -/
def rs612NumReaders (tma : Bool) (rows cols : Nat) : SmsMode → Nat
  | .unbounded => if tma then tiles64 rows cols else 16
  | .capped sms => if tma then min (tiles128 rows cols) sms else sms

/-- Exact owning CTA PID for coordinate `u` under `RS:612`'s launch dispatch. -/
def rs612Owner (tma : Bool) {rows cols : Nat} (mode : SmsMode) (u : Coordinate rows cols) : Nat :=
  match tma, mode with
  | Bool.false, .unbounded => (offset u / 32768) % 16
  | Bool.false, .capped sms => (offset u / 32768) % sms
  | Bool.true, .unbounded => tileIndex u
  | Bool.true, .capped sms => tileIndex128 u % min (tiles128 rows cols) sms

theorem rs612_owner_lt_numReaders (tma : Bool) {rows cols : Nat} {mode : SmsMode}
    (hvalid : mode.Valid) (u : Coordinate rows cols) :
    rs612Owner tma mode u < rs612NumReaders tma rows cols mode := by
  cases tma
  · cases mode with
    | unbounded => exact Nat.mod_lt _ (by decide)
    | capped sms => exact Nat.mod_lt _ hvalid
  · cases mode with
    | unbounded => exact tileIndex_lt_grid u
    | capped sms =>
      have hpos : 0 < min (tiles128 rows cols) sms :=
        lt_min (Nat.zero_lt_of_lt (tileIndex128_lt u)) hvalid
      exact Nat.mod_lt _ hpos

/-- Physical input slice address at `RS:612` (`scatter_bufs_intra_node[local_rank]`). -/
def rs612Slot {N L : Nat} (r : Fin (N * L)) (q : Fin L) (size j : Nat) : Addr :=
  ⟨.global r.val, "scatter", q.val * size + j⟩

/-- Physical output address at `RS:612` (`reduce_out_buf`: `output` if `N = 1`,
or `rs_per_node_buf[cur_node_id * rows : (cur_node_id + 1) * rows]` if `N > 1`). -/
def rs612Output {N L : Nat} (r : Fin (N * L)) (j : Nat) : Addr :=
  ⟨.global r.val, "rs_out", j⟩

/-- Physical reader CTA actor at `RS:612`. -/
def rs612Actor {N L : Nat} (r : Fin (N * L)) (pid : Nat) : Agent :=
  .cta ⟨r.val, [pid]⟩

theorem relabelReaderAddr_slot {N L : Nat} (r : Fin (N * L)) (q : Fin L) (size j : Nat) :
    relabelReaderAddr N L (rs612Slot r q size j) =
      T06.Nodes.Readers.slot (N := L) (L := N) (transposeRank r) q size j := by
  simp [relabelReaderAddr, relabelReaderRegion, rs612Slot, T06.Nodes.Readers.slot,
    relabelRank_fin]

theorem relabelReaderAddr_output {N L : Nat} (r : Fin (N * L)) (j : Nat) :
    relabelReaderAddr N L (rs612Output r j) =
      T06.Nodes.Readers.output (N := L) (L := N) (transposeRank r) j := by
  simp [relabelReaderAddr, relabelReaderRegion, rs612Output, T06.Nodes.Readers.output,
    relabelRank_fin]

theorem relabelReaderAgent_actor {N L : Nat} (r : Fin (N * L)) (pid : Nat) :
    relabelReaderAgent N L (rs612Actor r pid) =
      T06.Nodes.Readers.actor (N := L) (L := N) (transposeRank r) pid := by
  simp [relabelReaderAgent, rs612Actor, T06.Nodes.Readers.actor, relabelRank_fin]

/-- Exact reflected kernel selected by `RS:612` (`RS:638-790`):
- `tma = false`: `kernel_ring_reduce_non_tma` with `NUM_SPLITS = L`, `BLOCK_SIZE = 32768`;
- `tma = true, .unbounded`: `kernel_ring_reduce_tma` (`T05.ringAt`) with `256 × 64`;
- `tma = true, .capped _`: `kernel_ring_reduce_tma` (`T05.ringAt`) with `256 × 128`. -/
def rs612Kernel (tma : Bool) (L rows cols beginIdx : Nat) (mode : SmsMode) : QKernel :=
  match tma, mode with
  | Bool.false, _ =>
      T06.FinalRead.kernel_ring_reduce_non_tma.mirror "scatter" "output" L 32768
  | Bool.true, .unbounded =>
      T05.ringAt.mirror "scatter" "output" rows cols beginIdx L 256 64
  | Bool.true, .capped _ =>
      T05.ringAt.mirror "scatter" "output" rows cols beginIdx L 256 128

private def rs612FromRaw {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) (get : RegionName → Nat → Option Word) : State (Option Word) :=
  let init : State (Option Word) := {
    init := fun region k => .mk .bf16 (get region k)
    pids := fun _ => pid
    numPids := fun _ => rs612NumReaders tma rows cols mode
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (init.setReg "elems_per_rank" .int [] (fun _ => (rows * cols : Nat))).setReg "begin_idx" .int []
    (fun _ => ((localRank r).val : Int))

/-- Initial BF16 interpreter state for `RS:612` reader CTA `(r, pid)`, reading
physical rank `r`'s `"scatter"` allocation (`L * (rows * cols)` words) and
binding `elems_per_rank = rows * cols`, `begin_idx = localRank r`, and
`num_programs(0) = rs612NumReaders tma rows cols mode`. -/
def rs612SourceState {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) (s : DistState) : State (Option Word) :=
  rs612FromRaw tma r rows cols mode pid fun region k =>
    if region = "scatter" ∧ k < L * (rows * cols) then
      readBF16 (s.cell ⟨.global r.val, region, k⟩)
    else none

/-- Execute the exact quoted `RS:612` kernel under `FPValue.partialAlgebra .bf16`. -/
def rs612Execute {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) (s : DistState) : Option (State (Option Word)) :=
  interp (FPValue.partialAlgebra .bf16)
    (rs612Kernel tma L rows cols (localRank r).val mode)
    (rs612SourceState tma r rows cols mode pid s)

/-- Physical read footprint of `RS:612`: all `L` slices in rank `r`'s `"scatter"`
buffer (including TMA padding rows across split boundaries). -/
def rs612Reads {N L : Nat} (r : Fin (N * L)) (size : Nat) : Set Addr :=
  {p | p.space = .global r.val ∧ p.region = "scatter" ∧ p.offset < L * size}

/-- Physical write footprint of `RS:612` CTA `(r, pid)`: all coordinates owned
by `pid` under `rs612Owner`. -/
def rs612Writes {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) : Set Addr :=
  {p | ∃ u : Coordinate rows cols, rs612Owner tma mode u = pid ∧ p = rs612Output r (offset u)}

/-- Value map computed by `RS:612` CTA `(r, pid)` before committing its segment. -/
def rs612ReaderValues {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) (s : DistState) : Option (Addr → MemCell) := do
  let f ← rs612Execute tma r rows cols mode pid s
  guard ((((List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a, b)))).all fun u =>
    decide (rs612Owner tma mode u ≠ pid) || ((f.read "output" (offset u)).read .bf16).isSome)
  return fun p => bf16Payload (((f.read "output" p.offset).read .bf16).getD (FP.Value.zero .bf16))

/-- S4 `Segment` for `RS:612` reader CTA `(r, pid)`. -/
def rs612Segment {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) : Segment :=
  tileAction ⟨r.val, [pid]⟩ (rs612Reads r (rows * cols))
    (rs612Writes tma r rows cols mode pid)
    (rs612ReaderValues tma r rows cols mode pid)

theorem rs612Segment_run_eq {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) (s : DistState) :
    (rs612Segment tma r rows cols mode pid).run s =
      (rs612ReaderValues tma r rows cols mode pid s).map
        (paintState s (rs612Writes tma r rows cols mode pid)) :=
  rfl

theorem rs612_writes_disjoint {N L : Nat} (tma : Bool) (rows cols : Nat) (mode : SmsMode)
    {r₁ r₂ : Fin (N * L)} {pid₁ pid₂ : Nat} {p : Addr}
    (h₁ : p ∈ rs612Writes tma r₁ rows cols mode pid₁)
    (h₂ : p ∈ rs612Writes tma r₂ rows cols mode pid₂) :
    r₁ = r₂ ∧ pid₁ = pid₂ := by
  obtain ⟨u₁, ho₁, rfl⟩ := h₁
  obtain ⟨u₂, ho₂, heq⟩ := h₂
  have hr : r₁ = r₂ := Fin.ext (by simpa [rs612Output] using congrArg Addr.space heq)
  subst hr
  have hoff : offset u₁ = offset u₂ := by simpa [rs612Output] using congrArg Addr.offset heq
  have hu : u₁ = u₂ := offset_inj hoff
  subst hu
  exact ⟨rfl, ho₁.symm.trans ho₂⟩

theorem rs612_readerValues_congr {N L : Nat} {tma : Bool} {r : Fin (N * L)} {rows cols : Nat}
    {mode : SmsMode} {pid : Nat} {s t : DistState}
    (agree : DistState.AgreesOn (rs612Reads r (rows * cols)) s t) :
    rs612ReaderValues tma r rows cols mode pid s =
      rs612ReaderValues tma r rows cols mode pid t := by
  have same :
      (fun (region : RegionName) (k : Nat) =>
        if region = "scatter" ∧ k < L * (rows * cols) then
          readBF16 (s.cell ⟨.global r.val, region, k⟩) else none) =
      (fun (region : RegionName) (k : Nat) =>
        if region = "scatter" ∧ k < L * (rows * cols) then
          readBF16 (t.cell ⟨.global r.val, region, k⟩) else none) := by
    funext reg k
    split
    next h => rw [agree _ ⟨rfl, h⟩]
    next => rfl
  have src : rs612SourceState tma r rows cols mode pid s =
      rs612SourceState tma r rows cols mode pid t :=
    congrArg (rs612FromRaw tma r rows cols mode pid) same
  simp only [rs612ReaderValues, rs612Execute, src]

theorem rs612_segment_footprint {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) :
    (rs612Segment tma r rows cols mode pid).FootprintSound := by
  apply tileAction_sound
  · intro p h; obtain ⟨u, _, rfl⟩ := h; exact ViewName.visible_global _ _ _ _
  · intro a b agree; exact rs612_readerValues_congr agree

/-! ### Part 3: Concrete divergence witnesses (`T06.Nodes.Readers` vs `RS:612` on `step < N - 1`, `num_reduction_sms = 15`) -/

/-- On every non-final outer iteration (`num_sms = 15`), non-TMA `RS:612` launches
15 CTAs, whereas `T06.Nodes.Readers` hardcodes 16 CTAs (`RS:790` vs `T06:406`). -/
theorem rs612_non_tma_grid_differs_from_t06 (rows cols : Nat) :
    rs612NumReaders Bool.false rows cols (.capped 15) ≠ numReaders Bool.false rows cols := by
  simp [rs612NumReaders, numReaders]

/-- When a shard exceeds `15 * 32768` elements, the owning CTA PID under non-TMA
`RS:612` (`num_sms = 15`) differs from `T06.Nodes.Readers` (`num_sms = 16`). -/
theorem rs612_non_tma_owner_differs_from_t06 :
    let u : Coordinate 1 (15 * 32768 + 1) := (⟨0, by decide⟩, ⟨15 * 32768, by decide⟩)
    rs612Owner Bool.false (.capped 15) u = 0 ∧
      owner Bool.false u = 15 ∧
      rs612Owner Bool.false (.capped 15) u ≠ owner Bool.false u := by
  simp [rs612Owner, owner, offset]

/-- On every non-final outer iteration (`num_sms = 15`), TMA `RS:612` enters the
`BLOCK_SIZE_N = 128` branch (`RS:762-776`), giving 1 tile for `1 × 128` whereas
`T06.Nodes.Readers` uses `BLOCK_SIZE_N = 64` and launches 2 tiles. -/
theorem rs612_tma_tile_grid_differs_from_t06 :
    rs612NumReaders Bool.true 1 128 (.capped 15) = 1 ∧
      numReaders Bool.true 1 128 = 2 ∧
      rs612NumReaders Bool.true 1 128 (.capped 15) ≠ numReaders Bool.true 1 128 := by
  decide

/-- For a `256 × 2048` shard (`16` tiles of `256 × 128`, `32` tiles of `256 × 64`),
capped TMA `RS:612` (`num_sms = 15`) caps the grid at `15` CTAs so CTA `0` visits
two persistent tiles (`[0, 15]`), whereas `T06.Nodes.Readers` launches 32 CTAs
with 1 tile per CTA. -/
theorem rs612_tma_capped_stride_differs_from_t06 :
    rs612NumReaders Bool.true 256 2048 (.capped 15) = 15 ∧
      numReaders Bool.true 256 2048 = 32 ∧
      T05.Capped.Persistent.visits 0 (tiles128 256 2048)
        (rs612NumReaders Bool.true 256 2048 (.capped 15)) = [0, 15] := by
  refine ⟨by decide, by decide, ?_⟩
  have h1 : tiles128 256 2048 = 16 := by decide
  have h2 : rs612NumReaders Bool.true 256 2048 (.capped 15) = 15 := by decide
  rw [h1, h2]
  rw [T05.Capped.Persistent.visits]; simp only [Nat.reduceEqDiff, ↓reduceIte]
  rw [T05.Capped.Persistent.visits]; simp only [Nat.reduceEqDiff, ↓reduceIte, Nat.reduceLT]
  rw [T05.Capped.Persistent.visits]; simp

/-! ### Part 4: Exact structural correspondence on the final outer iteration (`num_sms = -1`, `SmsMode.unbounded`) -/

theorem rs612_unbounded_numReaders_eq_t06 (tma : Bool) (rows cols : Nat) :
    rs612NumReaders tma rows cols .unbounded = numReaders tma rows cols := by
  cases tma <;> rfl

theorem rs612_unbounded_owner_eq_t06 (tma : Bool) {rows cols : Nat} (u : Coordinate rows cols) :
    rs612Owner tma .unbounded u = owner tma u := by
  cases tma <;> rfl

theorem rs612_unbounded_reads_relabel {N L : Nat} (r : Fin (N * L)) (size : Nat) :
    relabelReaderAddr N L '' rs612Reads r size =
      T06.Nodes.Readers.reads (N := L) (L := N) (transposeRank r) size := by
  ext a
  constructor
  · rintro ⟨p, ⟨hs, hr, ho⟩, rfl⟩
    refine ⟨?_, ?_, ?_⟩
    · simp [relabelReaderAddr, hs, relabelRank_fin]
    · simp [relabelReaderAddr, hs, hr, relabelReaderRegion]
    · simp [relabelReaderAddr, hs, ho]
  · rintro ⟨hs, hr, ho⟩
    refine ⟨⟨.global r.val, "scatter", a.offset⟩, ⟨rfl, rfl, ho⟩, ?_⟩
    cases a with
    | mk sp reg off =>
      dsimp only at hs hr ho
      subst hs; subst hr
      simp [relabelReaderAddr, relabelReaderRegion, relabelRank_fin]

theorem rs612_unbounded_writes_relabel {N L : Nat} (tma : Bool) (r : Fin (N * L))
    (rows cols pid : Nat) :
    relabelReaderAddr N L '' rs612Writes tma r rows cols .unbounded pid =
      T06.Nodes.Readers.writes (N := L) (L := N) tma (transposeRank r) rows cols pid := by
  ext a
  constructor
  · rintro ⟨p, ⟨u, hu, rfl⟩, rfl⟩
    exact ⟨u, (rs612_unbounded_owner_eq_t06 tma u) ▸ hu, relabelReaderAddr_output r (offset u)⟩
  · rintro ⟨u, hu, rfl⟩
    exact ⟨rs612Output r (offset u),
      ⟨u, (rs612_unbounded_owner_eq_t06 tma u).trans hu, rfl⟩,
      relabelReaderAddr_output r (offset u)⟩

theorem rs612_unbounded_actor_relabel {N L : Nat} (r : Fin (N * L)) (pid : Nat) :
    relabelReaderAgent N L (rs612Actor r pid) =
      T06.Nodes.Readers.actor (N := L) (L := N) (transposeRank r) pid :=
  relabelReaderAgent_actor r pid

/-! ### Part 5: Source-matched BF16 execution for ALL `SmsMode` (`unbounded` and `capped sms` for all `0 < sms`) -/

section FlatSms

private abbrev M := FPValue.partialAlgebra .bf16
private abbrev S := State (Option Word)
private abbrev flatSh : TileShape := [32768]
private abbrev FlatI := TileIndex flatSh

private theorem getSame (s : S) (d : TileDType) (sh : TileShape) (name : RegName)
    (v : FP.Structural.Values (Option Word) d sh) :
    (s.setReg name d sh v).getReg d sh name = some v := by
  simp [State.getReg, State.setReg]

private theorem getOther (s : S) (d e : TileDType) (sh sh' : TileShape) (name other : RegName)
    (v : FP.Structural.Values (Option Word) d sh) (diff : name ≠ other) :
    (s.setReg name d sh v).getReg e sh' other = s.getReg e sh' other := by
  simp [State.getReg, State.setReg, Std.HashMap.getElem?_insert, diff]

private theorem pidSet (s : S) (n d sh v) : (s.setReg n d sh v).pids = s.pids := rfl
private theorem gridSet (s : S) (n d sh v) : (s.setReg n d sh v).numPids = s.numPids := rfl
private theorem readSet (s : S) (n d sh v) : (s.setReg n d sh v).read = s.read := rfl

private theorem runAppend (xs ys : List QStmt) (s : S) :
    run M (xs ++ ys) s = (run M xs s).bind (fun t => run M ys t) := by
  induction xs generalizing s with
  | nil => simp [run]
  | cons x xs ih =>
    simp only [List.cons_append, run]
    cases Interp.step M x s <;> simp [ih]

private def flatStmts (L : Nat) : List QStmt :=
  let .mk _ _ code := T06.FinalRead.kernel_ring_reduce_non_tma.mirror "scatter" "output" L 32768
  code

private def getLoopBody : QStmt → List QStmt
  | .forRangeInt _ _ _ _ b | .forRangeDyn _ _ _ _ b | .forRange _ _ _ _ b => b
  | _ => []

private def flatBody (L : Nat) := (flatStmts L)[3]?.toList.flatMap getLoopBody
private def flatInside (L : Nat) := (flatBody L)[4]?.toList.flatMap getLoopBody
private def flatMsk (size n : Nat) (i : FlatI) := decide (32768 * n + i.1.val < size)
private def flatLane (s : S) (k : Nat) := (s.read "scatter" k).read .bf16
private def plusOpt (a b : Option Word) : Option Word := do return FP.add .ieeeValue (← a) (← b)
private def flatCount (size : Nat) := (size + 32767) / 32768
private def senderAt {L : Nat} (beg : Fin L) (k : Nat) : Fin L :=
  ⟨(k + beg.val + 1) % L, Nat.mod_lt _ (Nat.zero_lt_of_lt beg.isLt)⟩

private theorem rankedSenders {L : Nat} (beg : Fin L) :
    senderAt beg 0 :: (List.range' 1 (L - 1)).map (senderAt beg) = senders beg := by
  have hpos : 0 < L := Nat.zero_lt_of_lt beg.isLt
  apply List.ext_getElem
  · simp [senders]; omega
  · intro i h₁ h₂
    have hrot : (senders beg)[i]'h₂ = ⟨(i + (beg.val + 1)) % L, Nat.mod_lt _ hpos⟩ := by
      unfold senders
      rw [List.getElem_rotate]
      simp [List.length_finRange]
    rw [hrot]
    cases i with
    | zero =>
      apply Fin.ext
      simp [senderAt]
    | succ k =>
      apply Fin.ext
      simp only [List.getElem_cons_succ, List.getElem_map, List.getElem_range', senderAt]
      congr 1
      omega

private theorem wordBinary (a b : Option Word) : M.binary none .bf16 .add a b = plusOpt a b := by
  cases a <;> cases b <;> rfl

private theorem activeMask (s n i : Nat) (q : Int) :
    (s : Int) * q + 32768 * (n : Int) + (i : Int) < (s : Int) * (q + 1) ↔
      32768 * n + i < s := by
  rw [Int.mul_add, Int.mul_one, Int.add_assoc, Int.add_lt_add_iff_left]
  exact_mod_cast Iff.rfl

private theorem flatSeedRun {L : Nat} (s : S) (beg : Fin L) (size n : Nat)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int))) :
    ∃ t seed, run M ((flatBody L).take 4) s = some t ∧ t.getReg .bf16 flatSh "accum" = some seed ∧
      (∀ i, flatMsk size n i = Bool.true →
        seed i = flatLane s (size * (senderAt beg 0).val + 32768 * n + i.1.val)) ∧
      t.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
      t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
      t.getReg .int [] "n" = some (fun _ => (n : Int)) ∧
      t.getReg .bool flatSh "mask" = some (flatMsk size n) ∧ t.read = s.read := by
  simp [flatBody, flatStmts, getLoopBody, T06.FinalRead.kernel_ring_reduce_non_tma.mirror,
    run, Interp.step, Interp.evalExpr, Interp.evalOp, Interp.numeric, Interp.numericEq,
    (Nat.zero_lt_of_lt beg.isLt).ne', Interp.numericLt, getSame, getOther, readSet,
    el, b, k, FP.Structural.bop, flatSh, flatLane]
  constructor
  · intro i on
    simp [IntegerExpr.sameShape, flatMsk, senderAt] at *
    intro live
    rw [if_neg (show ¬ (beg.val : Int) + 1 < 0 by omega)]
    simp only [FP.Structural.integralFloorDiv, ← Int.emod_def]
    rw [if_pos ((activeMask ..).2 live)]
    congr 2
  · funext i
    simp [FP.Structural.bop, Broadcast.leftIndex, Broadcast.rightIndex, flatMsk]
    exact activeMask ..

private theorem flatAddRun {L : Nat} (s : S) (beg : Fin L) (size n z : Nat)
    (seed : FlatI → Option Word)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int)))
    (one : s.getReg .nat [] "i" = some (fun _ => z))
    (mask : s.getReg .bool flatSh "mask" = some (flatMsk size n))
    (reg : s.getReg .bf16 flatSh "accum" = some seed) :
    ∃ t acc, run M (flatInside L) s = some t ∧ t.getReg .bf16 flatSh "accum" = some acc ∧
      (∀ i, flatMsk size n i = Bool.true →
        acc i = plusOpt (seed i) (flatLane s (size * (senderAt beg z).val + 32768 * n + i.1.val))) ∧
      t.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
      t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
      t.getReg .int [] "n" = some (fun _ => (n : Int)) ∧
      t.getReg .bool flatSh "mask" = some (flatMsk size n) ∧ t.read = s.read := by
  simp [flatInside, flatBody, flatStmts, getLoopBody,
    T06.FinalRead.kernel_ring_reduce_non_tma.mirror, run, Interp.step, Interp.evalExpr, Interp.evalOp,
    Interp.numeric, Interp.numericEq, (Nat.zero_lt_of_lt beg.isLt).ne', Interp.numericLt,
    getSame, getOther, readSet, el, b, k, one, mask, reg, FP.Structural.bop, flatSh, flatLane]
  intro i on
  rw [wordBinary]
  simp [IntegerExpr.sameShape, flatMsk, senderAt] at *
  intro live
  rw [if_pos live, if_neg (show ¬ (z : Int) + beg.val + 1 < 0 by omega)]
  simp only [FP.Structural.integralFloorDiv, ← Int.emod_def]
  congr 3

private def flatFoldAt {L : Nat} (s : S) (beg : Fin L) (size j k len : Nat)
    (a : Option Word) : Option Word :=
  ((List.range' k len).map (fun z => flatLane s (size * (senderAt beg z).val + j))).foldl plusOpt a

private theorem flatInner {L : Nat} (s : S) (beg : Fin L) (size n z len : Nat)
    (seed : FlatI → Option Word) (bound : z + len = L)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int)))
    (mask : s.getReg .bool flatSh "mask" = some (flatMsk size n))
    (reg : s.getReg .bf16 flatSh "accum" = some seed) :
    ∃ t acc, Interp.range M "i" z L 1 (flatInside L) s = some t ∧
      t.getReg .bf16 flatSh "accum" = some acc ∧
      (∀ i, flatMsk size n i = Bool.true →
        acc i = flatFoldAt s beg size (32768 * n + i.1.val) z len (seed i)) ∧
      t.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
      t.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)) ∧
      t.getReg .int [] "n" = some (fun _ => (n : Int)) ∧
      t.getReg .bool flatSh "mask" = some (flatMsk size n) ∧ t.read = s.read := by
  induction len generalizing z s seed with
  | zero =>
    refine ⟨s, seed, ?_, reg, fun _ _ => rfl, el, b, k, mask, rfl⟩
    rw [Interp.range]; simp [show ¬ z < L by omega]
  | succ len ih =>
    let v := s.setReg "i" .nat [] (fun _ => z)
    obtain ⟨u, acc, one, hacc, added, ue, ub, nval, ma, umem⟩ := flatAddRun v beg size n z seed
      (by simpa [v, getOther] using el) (by simpa [v, getOther] using b)
      (by simpa [v, getOther] using k) (by simp [v, getSame])
      (by simpa [v, getOther] using mask) (by simpa [v, getOther] using reg)
    obtain ⟨t, out, rest, hout, sum, te, tb, tn, tm, tmem⟩ :=
      ih u (z + 1) acc (by omega) ue ub nval ma hacc
    refine ⟨t, out, ?_, hout, ?_, te, tb, tn, tm, tmem.trans umem⟩
    · rw [Interp.range]
      simp only [Nat.one_ne_zero, show z < L by omega, ↓reduceIte]
      change (run M (flatInside L) v).bind _ = _
      rw [one]
      exact rest
    · intro i on
      rw [sum i on, added i on]
      simp only [flatFoldAt, List.range'_succ, List.map_cons, List.foldl_cons,
        flatLane, umem, v, readSet, Nat.add_assoc]

private theorem scatterAt {ι : Type} (s : S) (xs : List ι) (hit : ι)
    (en : ι → Bool) (addr : ι → RegionName × Nat) (v : ι → Option Word)
    (atHit : en hit = Bool.true) (h : hit ∈ xs) (out : RegionName) (j : Nat)
    (a : addr hit = (out, j)) (uniq : ∀ i, addr i = (out, j) → i = hit) :
    ((s.scatter xs en addr (fun i _ => .mk .bf16 (v i))).read out j).read .bf16 = v hit := by
  change ((s.scatter xs en addr _).lift.mem out j).read .bf16 = _
  rw [State.lift_scatter]
  suffices go : ∀ (ls : List ι) (t : FP.Structural.State (Option Word)),
      (hit ∈ ls ∨ (t.mem out j).read .bf16 = v hit) →
      ((ls.foldl (fun u i => if en i then u.write (addr i).1 (addr i).2 (.mk .bf16 (v i)) else u)
        t).mem out j).read .bf16 = v hit from
    go xs _ (.inl h)
  intro ls t pre
  induction ls generalizing t with
  | nil => simpa using pre
  | cons i ls ih =>
    rw [List.foldl_cons]
    apply ih
    by_cases hi : i = hit
    · subst i; right; rw [if_pos atHit, a]
      change ((t.write out j _).mem out j).read .bf16 = _
      rw [FP.Structural.State.write_same]; rfl
    · have pre' : hit ∈ ls ∨ (t.mem out j).read .bf16 = v hit := by simpa [Ne.symm hi] using pre
      rcases pre' with hi' | word
      · exact .inl hi'
      · right
        split
        · rw [FP.Structural.State.write_other]
          · exact word
          · by_cases r : out = (addr i).1
            · right; intro offset; exact hi (uniq i (Prod.ext r.symm offset.symm))
            · exact .inl r
        · exact word

private theorem scatterRegs {ι : Type} (s : S) (xs : List ι)
    (en : ι → Bool) (addr : ι → RegionName × Nat) (v : ι → Option Word) :
    (s.scatter xs en addr (fun i _ => .mk .bf16 (v i))).regs = s.regs := by
  induction xs generalizing s with
  | nil => rfl
  | cons i xs ih =>
    unfold State.scatter
    rw [List.foldl_cons]
    change (State.scatter (if en i then s.write (addr i).1 (addr i).2 (.mk .bf16 (v i)) else s)
      xs en addr (fun i _ => .mk .bf16 (v i))).regs = _
    rw [ih]
    split <;> rfl

private theorem flatStoreRun {L : Nat} (s : S) (size n : Nat) (acc : FlatI → Option Word)
    (k : s.getReg .int [] "n" = some (fun _ => (n : Int)))
    (mask : s.getReg .bool flatSh "mask" = some (flatMsk size n))
    (reg : s.getReg .bf16 flatSh "accum" = some acc) :
    ∃ f, run M ((flatBody L).drop 5) s = some f ∧
      (∀ i : FlatI, flatMsk size n i = Bool.true →
        (f.read "output" (32768 * n + i.1.val)).read .bf16 = acc i) ∧
      (∀ r o, (r ≠ "output" ∨ o / 32768 ≠ n ∨ size ≤ o) → f.read r o = s.read r o) ∧
      (∀ d sh' (name : RegName), name ≠ "out_offs" → f.getReg d sh' name = s.getReg d sh' name) := by
  simp [flatBody, flatStmts, getLoopBody, T06.FinalRead.kernel_ring_reduce_non_tma.mirror,
    run, Interp.step, Interp.evalExpr, Interp.evalOp, Interp.numeric,
    getSame, getOther, k, mask, reg, store]
  refine ⟨?_, ?_, ?_⟩
  · intro i tail on
    let hit : FlatI := (i, tail)
    apply scatterAt _ _ hit (flatMsk size n) _ acc on (TileShape.mem_allIndices flatSh hit)
    · simp [hit, FP.Structural.bop, Broadcast.rightIndex]
      omega
    · intro j eq
      apply Prod.ext (Fin.ext ?_) (Subsingleton.elim ..)
      change j.1.val = i.val
      have off := congrArg Prod.snd eq
      simp [FP.Structural.bop, Broadcast.rightIndex] at off
      omega
  · intro r o guard
    apply scatter_read_outside
    intro i _ on eq
    have region := congrArg Prod.fst eq
    have off := congrArg Prod.snd eq
    simp [FP.Structural.bop, Broadcast.rightIndex] at region off
    have bound := i.1.isLt
    simp [flatMsk] at on
    change i.1.val < 32768 at bound
    rcases guard with h | h | h
    · exact h region.symm
    · omega
    · omega
  · intro d sh' name neq
    unfold State.getReg
    rw [scatterRegs]
    simp [State.setReg, Std.HashMap.getElem?_insert, Ne.symm neq]

private def flatAbi {L : Nat} (s : S) (beg : Fin L) (size : Nat) : Prop :=
  s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)) ∧
  s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int))

private def flatTotal {L : Nat} (s : S) (beg : Fin L) (size j : Nat) :=
  flatFoldAt s beg size j 1 (L - 1) (flatLane s (size * (senderAt beg 0).val + j))

private theorem flatBlock {L : Nat} (s : S) (beg : Fin L) (size n : Nat)
    (args : flatAbi s beg size) (k : s.getReg .int [] "n" = some (fun _ => (n : Int))) :
    ∃ f, run M (flatBody L) s = some f ∧ flatAbi f beg size ∧
      (∀ i : FlatI, flatMsk size n i = Bool.true →
        (f.read "output" (32768 * n + i.1.val)).read .bf16 =
          flatTotal s beg size (32768 * n + i.1.val)) ∧
      (∀ r o, (r ≠ "output" ∨ o / 32768 ≠ n ∨ size ≤ o) → f.read r o = s.read r o) := by
  obtain ⟨t, seed, first, hseed, word, hel, hb, hn, hmask, mem⟩ :=
    flatSeedRun s beg size n args.1 args.2 k
  obtain ⟨u, acc, ran, hacc, added, ue, ub, nval, mask, umem⟩ :=
    flatInner t beg size n 1 (L - 1) seed (by have := beg.isLt; omega) hel hb hn hmask hseed
  have it : Interp.step M (.forRange "i" 1 L 1 (flatInside L)) t = some u := by
    rw [Interp.step]; exact ran
  obtain ⟨f, post, value, frame, regs⟩ := flatStoreRun (L := L) u size n acc nval mask hacc
  refine ⟨f, ?_, ⟨?_, ?_⟩, ?_, ?_⟩
  · change run M (((flatBody L).take 4) ++ [.forRange "i" 1 L 1 (flatInside L)] ++
      (flatBody L).drop 5) s = _
    rw [List.append_assoc, runAppend, first, Option.bind_some, List.singleton_append, run]
    change (Interp.step M (.forRange "i" 1 L 1 (flatInside L)) t).bind _ = _
    rw [it]; exact post
  · rw [regs _ _ _ (by decide)]; exact ue
  · rw [regs _ _ _ (by decide)]; exact ub
  · intro i on
    rw [value i on, added i on, word i on]
    simp only [flatTotal, flatFoldAt, flatLane, mem, Nat.add_assoc]
  · intro r o guard
    rw [frame r o guard, umem]
    change t.read r o = s.read r o
    rw [mem]

private theorem flatStart {L : Nat} (s : S) (size id sms : Nat)
    (pid : s.pids 0 = id) (gr : s.numPids 0 = sms)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int))) :
    run M ((flatStmts L).take 3) s =
      some (((s.setReg "num_blocks" .int [] (fun _ => (flatCount size : Int))).setReg
        "pid" .nat [] (fun _ => id)).setReg "npid" .nat [] (fun _ => sms)) := by
  simp [flatStmts, T06.FinalRead.kernel_ring_reduce_non_tma.mirror, run, Interp.step,
    Interp.evalExpr, Interp.evalOp, Interp.numeric, Interp.numericEq,
    FP.Structural.bop, Interp.numericLt, pidSet, gridSet, pid, gr, el]
  congr 4

/-- Generalized grid-stride induction for `kernel_ring_reduce_non_tma` with any
positive grid size `sms > 0` (covering both `sms = 16` for `num_sms = -1` and
`sms = ctx.num_reduction_sms` e.g. `15` on non-final `RS:612` iterations). -/
private theorem flatGridSms {L : Nat} (s : S) (beg : Fin L) (size sms cur : Nat)
    (hsms : 0 < sms) (j : Fin size) (args : flatAbi s beg size) :
    ∃ f, Interp.rangeInt M "n" (cur : Int) (flatCount size : Int) sms (flatBody L) s = some f ∧
      (f.read "output" j).read .bf16 =
        if cur ≤ j.val / 32768 ∧ cur % sms = (j.val / 32768) % sms then flatTotal s beg size j
        else (s.read "output" j).read .bf16 := by
  have lt := j.isLt
  have last : j.val / 32768 < flatCount size := by unfold flatCount; omega
  by_cases more : cur < flatCount size
  · let e := s.setReg "n" .int [] (fun _ => (cur : Int))
    obtain ⟨u, au, reg, hit, frame⟩ := flatBlock e beg size cur
      ⟨by simpa [e, getOther] using args.1, by simpa [e, getOther] using args.2⟩
      (by simp [e, getSame])
    obtain ⟨f, rest, read⟩ := flatGridSms u beg size sms (cur + sms) hsms j reg
    refine ⟨f, ?_, ?_⟩
    · rw [Interp.rangeInt]
      have hne : sms ≠ 0 := by omega
      simp only [hne, ↓reduceIte, Int.ofNat_lt, more]
      change (run M (flatBody L) e).bind _ = _
      rw [au]
      have hcast : (cur : Int) + (sms : Int) = ((cur + sms : Nat) : Int) := by norm_cast
      rw [hcast]
      exact rest
    · have om (off : Nat) : u.read "scatter" off = s.read "scatter" off :=
        frame _ _ (.inl (by decide))
      have same : flatTotal u beg size j = flatTotal s beg size j := by
        simp [flatTotal, flatFoldAt, flatLane, om]
      rw [read, same]
      by_cases here : cur = j.val / 32768
      · have go : ¬ cur + sms ≤ j.val / 32768 := by omega
        rw [if_neg (fun h => go h.1), if_pos ⟨by omega, by rw [here]⟩]
        let i : FlatI := (⟨j.val % 32768, by omega⟩, ())
        have eq : 32768 * cur + i.1.val = j.val := by
          change 32768 * cur + j.val % 32768 = j.val; omega
        have live : flatMsk size cur i = Bool.true := by simp [flatMsk, eq, j.isLt]
        have atJ := hit i live
        rw [eq] at atJ
        simpa only [flatTotal, flatFoldAt, flatLane, e, readSet] using atJ
      · have keep : u.read "output" j = s.read "output" j :=
          frame _ _ (.inr (.inl (Ne.symm here)))
        rw [keep]
        by_cases residue : cur % sms = (j.val / 32768) % sms
        · have sameRange : cur ≤ j.val / 32768 ↔ cur + sms ≤ j.val / 32768 := by
            constructor
            · intro hle
              by_contra hlt
              have hdiff_lt : j.val / 32768 - cur < sms := by omega
              have hdiff_pos : 0 < j.val / 32768 - cur := by omega
              have hmod : (j.val / 32768 - cur) % sms = j.val / 32768 - cur :=
                Nat.mod_eq_of_lt hdiff_lt
              have heq : j.val / 32768 = cur + (j.val / 32768 - cur) := by omega
              have hrm : (j.val / 32768) % sms = (cur + (j.val / 32768 - cur)) % sms :=
                congrArg (· % sms) heq
              rw [Nat.add_mod, ← residue, hmod] at hrm
              have h0 : (cur % sms + (j.val / 32768 - cur)) % sms = cur % sms := hrm.symm
              have hlt1 : cur % sms < sms := Nat.mod_lt _ hsms
              by_cases hsum : cur % sms + (j.val / 32768 - cur) < sms
              · rw [Nat.mod_eq_of_lt hsum] at h0; omega
              · have hsub : (cur % sms + (j.val / 32768 - cur)) % sms =
                    cur % sms + (j.val / 32768 - cur) - sms := by
                  rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
                rw [hsub] at h0; omega
            · intro hle; omega
          simp [residue, sameRange, Nat.add_mod_right]
        · simp [residue, Nat.add_mod_right]
  · refine ⟨s, ?_, ?_⟩
    · rw [Interp.rangeInt]
      have hne : sms ≠ 0 := by omega
      simp [hne, show ¬ (cur : Int) < (flatCount size : Int) by exact_mod_cast more]
    · simp [show ¬ cur ≤ j.val / 32768 by omega]
termination_by flatCount size - cur
decreasing_by omega

private theorem foldWords (ls : List Word) (a : Word) :
    (ls.map some).foldl plusOpt (some a) = some (ls.foldl (FP.add .ieeeValue) a) := by
  induction ls generalizing a with
  | nil => rfl
  | cons x xs ih => exact ih (FP.add .ieeeValue a x)

/-- For ANY positive grid size `sms > 0` (`16` for `num_sms = -1`, or
`ctx.num_reduction_sms` e.g. `15` on `0 ≤ step < N - 1`), the owner CTA of
`kernel_ring_reduce_non_tma` writes the exact rotated BF16 sum at `j`. -/
theorem flat_output_sms {L : Nat} (s : State (Option Word)) (beg : Fin L) (size sms : Nat)
    (hsms : 0 < sms) (j : Fin size)
    (id : s.pids 0 = (j.val / 32768) % sms) (gr : s.numPids 0 = sms)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int)))
    (b : s.getReg .int [] "begin_idx" = some (fun _ => (beg.val : Int)))
    (word : Fin L → Word)
    (placed : ∀ q : Fin L, (s.read "scatter" (size * q.val + j.val)).read .bf16 = some (word q)) :
    ∃ f, interp (FPValue.partialAlgebra .bf16)
        (T06.FinalRead.kernel_ring_reduce_non_tma.mirror "scatter" "output" L 32768) s = some f ∧
      (f.read "output" j).read .bf16 = some (addWords ((senders beg).map word)) := by
  let pid := (j.val / 32768) % sms
  let t := ((s.setReg "num_blocks" .int [] (fun _ => (flatCount size : Int))).setReg
       "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => sms)
  obtain ⟨f, result, read⟩ := flatGridSms t beg size sms pid hsms j
    ⟨by simpa [t, getOther] using el, by simpa [t, getOther] using b⟩
  refine ⟨f, ?_, ?_⟩
  · let lp := (flatStmts L)[3]'(by simp [flatStmts, T06.FinalRead.kernel_ring_reduce_non_tma.mirror])
    change run M ((flatStmts L).take 3 ++ [lp]) s = _
    have first : run M ((flatStmts L).take 3) s = some t := flatStart s size pid sms id gr el
    rw [runAppend, first, Option.bind_some]
    change run M [lp] t = _
    rw [run]
    suffices h : Interp.step M lp t = some f by rw [h]; simp [run]
    change Interp.step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "num_blocks") (.ref .nat [] "npid") (flatBody L)) t = _
    simpa [Interp.step, Interp.evalOp, t, getOther, getSame] using result
  · have owned : pid ≤ j.val / 32768 ∧ pid % sms = (j.val / 32768) % sms := by
      dsimp [pid]; exact ⟨Nat.mod_le _ _, Nat.mod_mod _ _⟩
    rw [if_pos owned] at read
    refine read.trans ?_
    rw [← rankedSenders beg]
    simp only [flatTotal, flatFoldAt, flatLane, t, readSet, List.map_map, Function.comp_def,
      placed, List.map_cons, addWords]
    have eq : ((List.range' 1 (L - 1)).map (fun k => some (word (senderAt beg k)))) =
        (((List.range' 1 (L - 1)).map (fun k => word (senderAt beg k))).map some) := by
      simp [Function.comp_def]
    rw [eq]
    exact foldWords _ _

/-- An idle non-TMA CTA (`flatCount size ≤ pid`) executes the prologue and takes
the zero-trip loop cleanly for any `sms > 0`. -/
theorem flat_idle_sms {L : Nat} (s : State (Option Word)) (size pid sms : Nat)
    (hsms : 0 < sms) (hidle : flatCount size ≤ pid)
    (id : s.pids 0 = pid) (gr : s.numPids 0 = sms)
    (el : s.getReg .int [] "elems_per_rank" = some (fun _ => (size : Int))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16)
        (T06.FinalRead.kernel_ring_reduce_non_tma.mirror "scatter" "output" L 32768) s = some f := by
  let t := ((s.setReg "num_blocks" .int [] (fun _ => (flatCount size : Int))).setReg
    "pid" .nat [] (fun _ => pid)).setReg "npid" .nat [] (fun _ => sms)
  have startRun : run M ((flatStmts L).take 3) s = some t := flatStart s size pid sms id gr el
  refine ⟨t, ?_⟩
  let lp := (flatStmts L)[3]'(by simp [flatStmts, T06.FinalRead.kernel_ring_reduce_non_tma.mirror])
  change run M ((flatStmts L).take 3 ++ [lp]) s = some t
  rw [runAppend, startRun, Option.bind_some]
  have last : Interp.step M lp t = some t := by
    change Interp.step M (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "num_blocks") (.ref .nat [] "npid") (flatBody L)) t = _
    have halt : ¬ (pid : Int) < (flatCount size : Int) := by omega
    have hne : sms ≠ 0 := by omega
    have done_ : Interp.rangeInt M "n" (pid : Int) (flatCount size : Int) sms (flatBody L) t =
        some t := by
      rw [Interp.rangeInt]; simp [hne, halt]
    simpa [Interp.step, Interp.evalOp, t, getSame, getOther] using done_
  simp [run, last]

end FlatSms

section CappedTmaBF16

/-! Complete BF16 (`FPValue.partialAlgebra .bf16`) execution proof for `RS:612`'s
capped `256 × 128` TMA specialization (`RS:762-776`), lifting
`T05.Capped.Persistent.kernel_visits` across all persistent grid-stride rounds. -/

private abbrev TM := FPValue.partialAlgebra .bf16
private abbrev TS := State (Option Word)
private abbrev tmaSh : TileShape := [256, 128]
private abbrev TmaTile := TileIndex tmaSh → Option Word

private def tmaStmts (L rows cols rank : Nat) : List QStmt :=
  let .mk _ _ code := T05.ringAt.mirror "scatter" "output" rows cols rank L 256 128
  code

private def tmaTileBody (L rows cols rank : Nat) : List QStmt :=
  match (tmaStmts L rows cols rank)[7]? with
  | some (QStmt.forRangeDyn _ _ _ _ b) => b
  | _ => []

private def tmaSenderBody (L rows cols rank : Nat) : List QStmt :=
  match (tmaTileBody L rows cols rank)[4]? with
  | some (QStmt.forRange _ _ _ _ b) => b
  | _ => []

private def tmaPlus (a b : Option Word) : Option Word := do
  return FP.add .ieeeValue (← a) (← b)

private def tmaPlusTile (a b : TmaTile) : TmaTile := fun i => tmaPlus (a i) (b i)

private def tmaScaled (name : RegName) (stride : Nat) : QOp .int [] :=
  .mul .int .nil (.castNatToInt (.ref .nat [] name)) (.constInt stride)

private def tmaReadPtr (rows : Nat) : QOp .blockPtr tmaSh :=
  .advanceBlockPtrDyn (.ref .blockPtr tmaSh "c_desc")
    [.add .int .nil (tmaScaled "tile_id_m" 256) (tmaScaled "cur_rank" rows),
     tmaScaled "tile_id_n" 128]

private def tmaWritePtr : QOp .blockPtr tmaSh :=
  .advanceBlockPtrDyn (.ref .blockPtr tmaSh "output_desc")
    [tmaScaled "tile_id_m" 256, tmaScaled "tile_id_n" 128]

private def tmaInputTile (L rows cols tr tc sender : Nat) : BlockPtr :=
  ⟨"scatter", 0, [rows * L, cols], tmaSh, [cols, 1], [tr * 256 + sender * rows, tc * 128]⟩

private def tmaOutputTile (rows cols tr tc : Nat) : BlockPtr :=
  ⟨"output", 0, [rows, cols], tmaSh, [cols, 1], [tr * 256, tc * 128]⟩

private def tmaScalar (s : TS) (name : RegName) (v : Nat) : Prop :=
  s.getReg .nat [] name = some (fun _ => v)

private def tmaIx (i : TileIndex tmaSh) := TileShape.indexToList tmaSh i

private def tmaLoadValues (s : TS) (p : BlockPtr) : TmaTile := fun i =>
  if p.inBounds (tmaIx i) [0, 1] then (s.read p.region (p.address (tmaIx i))).read .bf16
  else some (FP.Value.zero .bf16)

private def tmaPhysicalSender (s : TS) (L rows cols tr tc rank k : Nat) : TmaTile :=
  tmaLoadValues s (tmaInputTile L rows cols tr tc ((k + rank + 1) % L))

private def tmaSourceFold (s : TS) (L rows cols tr tc rank k count : Nat) (a : TmaTile) : TmaTile :=
  ((List.range' k count).map (tmaPhysicalSender s L rows cols tr tc rank)).foldl tmaPlusTile a

private def tmaTileCols (cols : Nat) := (cols + 127) / 128
private def tmaTileRow (cols pid : Nat) := pid / tmaTileCols cols
private def tmaTileCol (cols pid : Nat) := pid % tmaTileCols cols

private structure TmaLayout (s : TS) (L rows cols : Nat) : Prop where
  columns : tmaScalar s "num_tiles_n" (tmaTileCols cols)
  input : s.getReg .blockPtr tmaSh "c_desc" =
    some (fun _ => (⟨"scatter", 0, [rows * L, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr))
  output : s.getReg .blockPtr tmaSh "output_desc" =
    some (fun _ => (⟨"output", 0, [rows, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr))

private structure TmaTileRegs (s : TS) (L rows cols tr tc : Nat) : Prop extends
    TmaLayout s L rows cols where
  row : tmaScalar s "tile_id_m" tr
  col : tmaScalar s "tile_id_n" tc

private def tmaPrepare (L rows cols rank : Nat) (s : TS) : Option TS :=
  run TM ((tmaStmts L rows cols rank).take 7) s

private theorem tmaPrologueLayout (g : T05.Capped.Persistent.Geometry) (r : Fin g.ranks)
    (s t : TS) (pre : T05.Capped.Persistent.prepare g r s = some t) :
    TmaLayout t g.ranks g.rows g.cols ∧ t.read = s.read := by
  change tmaPrepare g.ranks g.rows g.cols r.val s = some t at pre
  simp [tmaPrepare, tmaStmts, T05.ringAt.mirror, run, Interp.step, Interp.evalExpr, Interp.evalOp,
    Interp.numeric, getSame, getOther, pidSet, gridSet] at pre
  subst t
  refine ⟨⟨?_, by simp [getSame, getOther], by simp [getSame, getOther]⟩, by simp [readSet]⟩
  unfold tmaScalar tmaTileCols
  simp only [getSame, getOther, ne_eq, String.reduceEq, not_false_eq_true]
  apply congrArg some
  funext _
  change (g.cols + 128 - 1) / 128 = (g.cols + 127) / 128
  omega

private theorem tmaTileRegsKeep {s : TS} {L rows cols tr tc : Nat}
    (ctl : TmaTileRegs s L rows cols tr tc)
    (name : RegName) (d sh') (v)
    (nonctl : name ∈ (["i", "cur_rank", "accum", "data"] : List RegName)) :
    TmaTileRegs (s.setReg name d sh' v) L rows cols tr tc := by
  simp only [List.mem_cons, List.not_mem_nil, or_false] at nonctl
  obtain ⟨⟨nc, inp, out⟩, r, c⟩ := ctl
  rcases nonctl with h | h | h | h <;> subst name
  all_goals
    refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩ <;>
      first
      | (unfold tmaScalar; rw [getOther _ _ _ _ _ _ _ _ (by decide)]; assumption)
      | (rw [getOther _ _ _ _ _ _ _ _ (by decide)]; assumption)

private theorem tmaReadPtrVal (L rows cols tr tc sender : Nat) (s : TS)
    (row : tmaScalar s "tile_id_m" tr) (col : tmaScalar s "tile_id_n" tc)
    (src : tmaScalar s "cur_rank" sender)
    (desc : s.getReg .blockPtr tmaSh "c_desc" =
      some (fun _ => (⟨"scatter", 0, [rows * L, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr))) :
    Interp.evalOp TM none (tmaReadPtr rows) s =
      some (fun _ => tmaInputTile L rows cols tr tc sender) := by
  unfold tmaScalar at *
  have hr : (tr : Int) * 256 + (sender : Int) * rows = ((tr * 256 + sender * rows : Nat) : Int) := by
    norm_cast
  have hc : (tc : Int) * 128 = ((tc * 128 : Nat) : Int) := by norm_cast
  simp [tmaReadPtr, tmaScaled, Interp.evalOp, Interp.evalDeltas, desc, row, col, src,
    FP.Structural.bop, Interp.numeric, tmaInputTile, tmaSh]
  rw [hr, hc]; rfl

private theorem tmaWritePtrVal (rows cols tr tc : Nat) (s : TS)
    (row : tmaScalar s "tile_id_m" tr) (col : tmaScalar s "tile_id_n" tc)
    (desc : s.getReg .blockPtr tmaSh "output_desc" =
      some (fun _ => (⟨"output", 0, [rows, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr))) :
    Interp.evalOp TM none tmaWritePtr s = some (fun _ => tmaOutputTile rows cols tr tc) := by
  unfold tmaScalar at *
  have hr : (tr : Int) * 256 = ((tr * 256 : Nat) : Int) := by norm_cast
  have hc : (tc : Int) * 128 = ((tc * 128 : Nat) : Int) := by norm_cast
  simp [tmaWritePtr, tmaScaled, Interp.evalOp, Interp.evalDeltas, desc, row, col,
    FP.Structural.bop, Interp.numeric, tmaOutputTile, tmaSh]
  rw [hr, hc]; rfl

private theorem tmaAccumLane (L rows cols rank : Nat) (s : TS) (a b : TmaTile)
    (ha : s.getReg .bf16 tmaSh "accum" = some a) (hb : s.getReg .bf16 tmaSh "data" = some b) :
    (tmaSenderBody L rows cols rank)[2]?.bind (fun st => Interp.step TM st s) =
      some (s.setReg "accum" .bf16 tmaSh (tmaPlusTile a b)) := by
  change Interp.step TM (.assign .bf16 tmaSh "accum" (.alg
    (.add .bf16 (.consSame (.consSame .nil)) (.ref .bf16 tmaSh "accum")
      (.ref .bf16 tmaSh "data")))) s = _
  rw [Interp.step, Interp.evalExpr, Interp.evalOp, Interp.evalOp, Interp.evalOp, ha, hb]
  apply congrArg (fun v => some (s.setReg "accum" .bf16 tmaSh v))
  funext i
  change TM.binary none .bf16 .add (a i) (b i) = tmaPlus (a i) (b i)
  cases a i <;> cases b i <;> rfl

private theorem tmaLoadLane (L rows cols rank tr tc sender : Nat) (s : TS) (first : Bool)
    (row : tmaScalar s "tile_id_m" tr) (col : tmaScalar s "tile_id_n" tc)
    (src : tmaScalar s "cur_rank" sender)
    (desc : s.getReg .blockPtr tmaSh "c_desc" =
      some (fun _ => (⟨"scatter", 0, [rows * L, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr))) :
    (if first then (tmaTileBody L rows cols rank)[3]? else (tmaSenderBody L rows cols rank)[1]?).bind
      (fun st => Interp.step TM st s) =
      some (s.setReg (if first then "accum" else "data") .bf16 tmaSh
        (tmaLoadValues s (tmaInputTile L rows cols tr tc sender))) := by
  have ptr := tmaReadPtrVal L rows cols tr tc sender s row col src desc
  cases first
  all_goals
    change Interp.step TM (.assign .bf16 tmaSh _ (.alg (.load .bf16 (.blockPtr (tmaReadPtr rows) [0, 1]) .none .zero))) s = _
    rw [Interp.step, Interp.evalExpr, Interp.evalOp, ptr]
    rfl

private def tmaRegNat (n : RegName) : QOp .nat [] := .ref .nat [] n
private def tmaCheckedDiv (x : QOp .nat []) : QOp .nat [] :=
  .natRequire (.ne .nat .nil x (.constNat 0)) x

private theorem tmaSenderPos (L rows cols rank k : Nat) (s : TS) (nz : L ≠ 0)
    (idx : tmaScalar s "i" k) :
    (tmaSenderBody L rows cols rank)[0]?.bind (fun st => Interp.step TM st s) =
      some (s.setReg "cur_rank" .nat [] (fun _ => (k + rank + 1) % L)) := by
  change Interp.step TM (.assign .nat [] "cur_rank" (.alg (.mod .nat .nil
    (.add .nat .nil (.add .nat .nil (tmaRegNat "i") (.constNat rank)) (.constNat 1))
    (tmaCheckedDiv (.constNat L))))) s = _
  unfold tmaScalar at idx
  simp [tmaCheckedDiv, tmaRegNat, Interp.step, Interp.evalExpr, Interp.evalOp,
    Interp.numericEq, FP.Structural.bop, idx, nz]
  rfl

private theorem tmaSenderIter (L rows cols tr tc rank k : Nat) (s : TS) (nz : L ≠ 0)
    (ctl : TmaTileRegs s L rows cols tr tc) (a : TmaTile)
    (acc : s.getReg .bf16 tmaSh "accum" = some a) :
    ∃ t, run TM (tmaSenderBody L rows cols rank) (s.setReg "i" .nat [] (fun _ => k)) = some t ∧
      t.getReg .bf16 tmaSh "accum" = some (tmaPlusTile a (tmaPhysicalSender s L rows cols tr tc rank k)) ∧
      t.read = s.read ∧ TmaTileRegs t L rows cols tr tc := by
  let si := s.setReg "i" .nat [] (fun _ => k)
  let sc := si.setReg "cur_rank" .nat [] (fun _ => (k + rank + 1) % L)
  let b := tmaPhysicalSender s L rows cols tr tc rank k
  let sd := sc.setReg "data" .bf16 tmaSh b
  have hread_i : si.read = s.read := readSet ..
  have hread_c : sc.read = s.read := (readSet ..).trans hread_i
  have hread_d : sd.read = s.read := (readSet ..).trans hread_c
  have hread_a : (sd.setReg "accum" .bf16 tmaSh (tmaPlusTile a b)).read = s.read :=
    (readSet ..).trans hread_d
  have ci : TmaTileRegs si L rows cols tr tc := tmaTileRegsKeep ctl "i" _ _ _ (by decide)
  have cc : TmaTileRegs sc L rows cols tr tc := tmaTileRegsKeep ci "cur_rank" _ _ _ (by decide)
  have cd : TmaTileRegs sd L rows cols tr tc := tmaTileRegsKeep cc "data" _ _ _ (by decide)
  have h0 := tmaSenderPos L rows cols rank k si nz (getSame ..)
  have h1 := tmaLoadLane L rows cols rank tr tc ((k + rank + 1) % L) sc Bool.false cc.row cc.col
    (getSame ..) cc.input
  have hb_eq : tmaLoadValues sc (tmaInputTile L rows cols tr tc ((k + rank + 1) % L)) = b := by
    unfold b tmaPhysicalSender tmaLoadValues; rw [hread_c]
  have a_i : si.getReg .bf16 tmaSh "accum" = some a :=
    (getOther s .nat .bf16 [] tmaSh "i" "accum" _ (by decide)).trans acc
  have a_c : sc.getReg .bf16 tmaSh "accum" = some a :=
    (getOther si .nat .bf16 [] tmaSh "cur_rank" "accum" _ (by decide)).trans a_i
  have a' : sd.getReg .bf16 tmaSh "accum" = some a :=
    (getOther sc .bf16 .bf16 tmaSh tmaSh "data" "accum" _ (by decide)).trans a_c
  have h2 := tmaAccumLane L rows cols rank sd a b a' (getSame ..)
  refine ⟨sd.setReg "accum" .bf16 tmaSh (tmaPlusTile a b), ?_, getSame .., hread_a,
    tmaTileRegsKeep cd "accum" _ _ _ (by decide)⟩
  let prog := tmaSenderBody L rows cols rank
  change run TM [(prog.get ⟨0, by change 0 < 3; decide⟩),
    (prog.get ⟨1, by change 1 < 3; decide⟩),
    (prog.get ⟨2, by change 2 < 3; decide⟩)] si = _
  change Interp.step TM (prog.get ⟨0, by change 0 < 3; decide⟩) si = some sc at h0
  change Interp.step TM (prog.get ⟨1, by change 1 < 3; decide⟩) sc =
    some (sc.setReg "data" .bf16 tmaSh
      (tmaLoadValues sc (tmaInputTile L rows cols tr tc ((k + rank + 1) % L)))) at h1
  rw [hb_eq] at h1
  change Interp.step TM (prog.get ⟨2, by change 2 < 3; decide⟩) sd =
    some (sd.setReg "accum" .bf16 tmaSh (tmaPlusTile a b)) at h2
  rw [run, h0]; change run TM _ sc = _
  rw [run, h1]; change run TM _ sd = _
  rw [run, h2]; change run TM [] _ = _; rw [run]

private theorem tmaSenderFold (L rows cols tr tc rank k count : Nat) (stop : k + count = L)
    (s : TS) (ctl : TmaTileRegs s L rows cols tr tc) (a : TmaTile)
    (acc : s.getReg .bf16 tmaSh "accum" = some a) :
    ∃ t, Interp.range TM "i" k L 1 (tmaSenderBody L rows cols rank) s = some t ∧
      t.getReg .bf16 tmaSh "accum" = some (tmaSourceFold s L rows cols tr tc rank k count a) ∧
      t.read = s.read ∧ TmaTileRegs t L rows cols tr tc := by
  induction count generalizing k s a with
  | zero =>
    refine ⟨s, ?_, acc, rfl, ctl⟩
    rw [Interp.range]; simp [show ¬ k < L by omega]
  | succ count ih =>
    have hlt : k < L := by omega
    obtain ⟨t, hst, hacc, hmem, hctl⟩ := tmaSenderIter L rows cols tr tc rank k s (by omega) ctl a acc
    obtain ⟨u, hran, hout, hfr, hregs⟩ := ih (k + 1) (by omega) t hctl _ hacc
    refine ⟨u, ?_, ?_, hfr.trans hmem, hregs⟩
    · rw [Interp.range]; simpa [hlt, hst] using hran
    · have eqIn : tmaPhysicalSender t L rows cols tr tc rank =
          tmaPhysicalSender s L rows cols tr tc rank := by
        funext z; unfold tmaPhysicalSender tmaLoadValues; rw [hmem]
      simpa [tmaSourceFold, List.range'_succ, eqIn] using hout

private def tmaPosted (s : TS) (d : BlockPtr) (values : TmaTile) : TS :=
  s.scatter (TileShape.allIndices tmaSh) (fun i => d.inBounds (tmaIx i) [0, 1])
    (fun i => (d.region, d.address (tmaIx i))) (fun i _ => .mk .bf16 (values i))

private theorem tmaStoreStep (L rows cols rank tr tc : Nat) (s : TS) (values : TmaTile)
    (row : tmaScalar s "tile_id_m" tr) (col : tmaScalar s "tile_id_n" tc)
    (desc : s.getReg .blockPtr tmaSh "output_desc" =
      some (fun _ => (⟨"output", 0, [rows, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr)))
    (acc : s.getReg .bf16 tmaSh "accum" = some values) :
    (tmaTileBody L rows cols rank)[5]?.bind (fun st => Interp.step TM st s) =
      some (tmaPosted s (tmaOutputTile rows cols tr tc) values) := by
  change Interp.step TM (.store .bf16 tmaSh (.blockPtr tmaWritePtr [0, 1])
    (.alg (.ref .bf16 tmaSh "accum")) .none) s = _
  rw [Interp.step, Interp.evalExpr, Interp.evalOp, acc]
  change store TM (.blockPtr (d := .bf16) tmaWritePtr [0, 1]) .none values s = _
  rw [store, tmaWritePtrVal rows cols tr tc s row col desc]
  rfl

private theorem tmaActiveAddr {rows cols tr tc : Nat} (i j : TileIndex tmaSh)
    (ia : (tmaOutputTile rows cols tr tc).inBounds (tmaIx i) [0, 1])
    (ja : (tmaOutputTile rows cols tr tc).inBounds (tmaIx j) [0, 1])
    (eqn : (tmaOutputTile rows cols tr tc).address (tmaIx i) =
      (tmaOutputTile rows cols tr tc).address (tmaIx j)) : i = j := by
  rcases i with ⟨a, b, ⟨⟩⟩
  rcases j with ⟨c, d, ⟨⟩⟩
  simp [tmaOutputTile, tmaIx, TileShape.indexToList] at ia ja eqn
  have hcol : 0 < cols := by omega
  have uniq (r k : Nat) (bound : k < cols) : (r * cols + k) / cols = r ∧ (r * cols + k) % cols = k := by
    constructor
    · rw [Nat.mul_comm r cols, Nat.mul_add_div hcol, Nat.div_eq_of_lt bound, Nat.add_zero]
    · rw [Nat.mul_comm r cols, Nat.mul_add_mod, Nat.mod_eq_of_lt bound]
  have ha := uniq (tr * 256 + a.val) (tc * 128 + b.val) ia.2
  have hc := uniq (tr * 256 + c.val) (tc * 128 + d.val) ja.2
  rw [eqn] at ha
  have ac : a = c := Fin.ext (by omega)
  have bd : b = d := Fin.ext (by omega)
  simp [ac, bd]

private theorem tmaPostedRead (s : TS) (p : BlockPtr) (values : TmaTile)
    (ls : List (TileIndex tmaSh)) (i : TileIndex tmaSh) (memi : i ∈ ls)
    (active : p.inBounds (tmaIx i) [0, 1])
    (uniq : ∀ j, p.inBounds (tmaIx j) [0, 1] → p.address (tmaIx j) = p.address (tmaIx i) → j = i) :
    (s.scatter ls (fun j => p.inBounds (tmaIx j) [0, 1])
      (fun j => (p.region, p.address (tmaIx j)))
      (fun j _ => .mk .bf16 (values j))).read p.region (p.address (tmaIx i)) =
      .mk .bf16 (values i) := by
  change (s.scatter ls _ _ _).lift.mem p.region (p.address (tmaIx i)) = .mk .bf16 (values i)
  rw [State.lift_scatter]
  let off (j : TileIndex tmaSh) := p.address (tmaIx j)
  let en (j : TileIndex tmaSh) := p.inBounds (tmaIx j) [0, 1]
  let val (j : TileIndex tmaSh) : FP.Structural.Cell (Option Word) := .mk .bf16 (values j)
  change (ls.foldl (fun t j => if en j then t.write p.region (off j) (val j) else t) s.lift).mem
    p.region (off i) = val i
  have go (ls : List (TileIndex tmaSh)) (t : FP.Structural.State (Option Word))
      (hit : i ∈ ls ∨ t.mem p.region (off i) = val i) :
      (ls.foldl (fun t j => if en j then t.write p.region (off j) (val j) else t) t).mem
        p.region (off i) = val i := by
    induction ls generalizing t with
    | nil => simpa using hit
    | cons j js ih =>
      rw [List.foldl_cons]
      apply ih
      by_cases same : j = i
      · subst j; right; simp [en, active]
      · by_cases inJs : i ∈ js
        · exact .inl inJs
        · have was := hit.resolve_left (by simp [Ne.symm same, inJs])
          right
          by_cases on : en j
          · have diff : off i ≠ off j := fun h => same (uniq j on h.symm)
            simp [on, FP.Structural.State.write, diff, was]
          · simpa [on] using was
  exact go _ _ (.inl memi)

private theorem tmaTileBody_eq (L rows cols rank : Nat) :
    tmaTileBody L rows cols rank =
      [ .assign .nat [] "tile_id_m" (.alg (.floorDiv .nat .nil
          (tmaRegNat "tile_id") (tmaCheckedDiv (tmaRegNat "num_tiles_n")))),
        .assign .nat [] "tile_id_n" (.alg (.mod .nat .nil
          (tmaRegNat "tile_id") (tmaCheckedDiv (tmaRegNat "num_tiles_n")))),
        .assign .nat [] "cur_rank" (.alg (.constNat ((rank + 1) % L))),
        .assign .bf16 tmaSh "accum" (.alg (.load .bf16 (.blockPtr (tmaReadPtr rows) [0, 1]) .none .zero)),
        .forRange "i" 1 L 1 (tmaSenderBody L rows cols rank),
        .store .bf16 tmaSh (.blockPtr tmaWritePtr [0, 1]) (.alg (.ref .bf16 tmaSh "accum")) .none ] := rfl

private theorem tmaRowStep (cols pid : Nat) (s : TS) (nz : tmaTileCols cols ≠ 0)
    (htid : tmaScalar s "tile_id" pid) (hnc : tmaScalar s "num_tiles_n" (tmaTileCols cols)) :
    Interp.step TM (.assign .nat [] "tile_id_m" (.alg (.floorDiv .nat .nil
      (tmaRegNat "tile_id") (tmaCheckedDiv (tmaRegNat "num_tiles_n"))))) s =
      some (s.setReg "tile_id_m" .nat [] (fun _ => tmaTileRow cols pid)) := by
  unfold tmaScalar at htid hnc
  simp [tmaRegNat, tmaCheckedDiv, Interp.step, Interp.evalExpr, Interp.evalOp,
    Interp.numericEq, FP.Structural.bop, htid, hnc, nz]
  rfl

private theorem tmaColStep (cols pid : Nat) (s : TS) (nz : tmaTileCols cols ≠ 0)
    (htid : tmaScalar s "tile_id" pid) (hnc : tmaScalar s "num_tiles_n" (tmaTileCols cols)) :
    Interp.step TM (.assign .nat [] "tile_id_n" (.alg (.mod .nat .nil
      (tmaRegNat "tile_id") (tmaCheckedDiv (tmaRegNat "num_tiles_n"))))) s =
      some (s.setReg "tile_id_n" .nat [] (fun _ => tmaTileCol cols pid)) := by
  unfold tmaScalar at htid hnc
  simp [tmaRegNat, tmaCheckedDiv, Interp.step, Interp.evalExpr, Interp.evalOp,
    Interp.numericEq, FP.Structural.bop, htid, hnc, nz]
  rfl

private theorem tmaCurRankStep (L rank : Nat) (s : TS) :
    Interp.step TM (.assign .nat [] "cur_rank" (.alg (.constNat ((rank + 1) % L)))) s =
      some (s.setReg "cur_rank" .nat [] (fun _ => (rank + 1) % L)) := by
  rw [Interp.step, Interp.evalExpr, Interp.evalOp]; rfl

private theorem tmaSeedLoadStep (L rows cols tr tc sender : Nat) (s : TS)
    (row : tmaScalar s "tile_id_m" tr) (col : tmaScalar s "tile_id_n" tc)
    (src : tmaScalar s "cur_rank" sender)
    (desc : s.getReg .blockPtr tmaSh "c_desc" =
      some (fun _ => (⟨"scatter", 0, [rows * L, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr))) :
    Interp.step TM (.assign .bf16 tmaSh "accum"
      (.alg (.load .bf16 (.blockPtr (tmaReadPtr rows) [0, 1]) .none .zero))) s =
      some (s.setReg "accum" .bf16 tmaSh
        (tmaLoadValues s (tmaInputTile L rows cols tr tc sender))) := by
  have ptr := tmaReadPtrVal L rows cols tr tc sender s row col src desc
  rw [Interp.step, Interp.evalExpr, Interp.evalOp, ptr]; rfl

private theorem tmaStoreStepDirect (rows cols tr tc : Nat) (s : TS) (values : TmaTile)
    (row : tmaScalar s "tile_id_m" tr) (col : tmaScalar s "tile_id_n" tc)
    (desc : s.getReg .blockPtr tmaSh "output_desc" =
      some (fun _ => (⟨"output", 0, [rows, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr)))
    (acc : s.getReg .bf16 tmaSh "accum" = some values) :
    Interp.step TM (.store .bf16 tmaSh (.blockPtr tmaWritePtr [0, 1])
      (.alg (.ref .bf16 tmaSh "accum")) .none) s =
      some (tmaPosted s (tmaOutputTile rows cols tr tc) values) := by
  rw [Interp.step, Interp.evalExpr, Interp.evalOp, acc]
  change store TM (.blockPtr (d := .bf16) tmaWritePtr [0, 1]) .none values s = _
  rw [store, tmaWritePtrVal rows cols tr tc s row col desc]; rfl

private theorem run_six {a₀ a₁ a₂ a₃ a₄ a₅ : QStmt} {s₀ s₁ s₂ s₃ s₄ s₅ s₆ : TS}
    (h₀ : Interp.step TM a₀ s₀ = some s₁) (h₁ : Interp.step TM a₁ s₁ = some s₂)
    (h₂ : Interp.step TM a₂ s₂ = some s₃) (h₃ : Interp.step TM a₃ s₃ = some s₄)
    (h₄ : Interp.step TM a₄ s₄ = some s₅) (h₅ : Interp.step TM a₅ s₅ = some s₆) :
    run TM [a₀, a₁, a₂, a₃, a₄, a₅] s₀ = some s₆ := by
  simp [run, h₀, h₁, h₂, h₃, h₄, h₅]

private theorem tmaPosted_regs (s : TS) (p : BlockPtr) (values : TmaTile) :
    (tmaPosted s p values).regs = s.regs :=
  scatterRegs s _ _ _ _

private theorem tmaPosted_getReg (s : TS) (p : BlockPtr) (values : TmaTile)
    (d : TileDType) (sh : TileShape) (name : RegName) :
    (tmaPosted s p values).getReg d sh name = s.getReg d sh name := by
  unfold State.getReg
  rw [tmaPosted_regs]

private theorem tmaPosted_layout {L rows cols : Nat} {s : TS} (p : BlockPtr) (values : TmaTile)
    (h : TmaLayout s L rows cols) :
    TmaLayout (tmaPosted s p values) L rows cols :=
  ⟨(tmaPosted_getReg s p values .nat [] "num_tiles_n").trans h.columns,
   (tmaPosted_getReg s p values .blockPtr tmaSh "c_desc").trans h.input,
   (tmaPosted_getReg s p values .blockPtr tmaSh "output_desc").trans h.output⟩

private theorem tmaPosted_read_in (s : TS) (p : BlockPtr) (values : TmaTile)
    (i : TileIndex tmaSh) (active : p.inBounds (tmaIx i) [0, 1])
    (uniq : ∀ j, p.inBounds (tmaIx j) [0, 1] → p.address (tmaIx j) = p.address (tmaIx i) → j = i) :
    (tmaPosted s p values).read p.region (p.address (tmaIx i)) = .mk .bf16 (values i) :=
  tmaPostedRead s p values (TileShape.allIndices tmaSh) i (TileShape.mem_allIndices tmaSh i) active uniq

private theorem tmaPosted_read_out (s : TS) (p : BlockPtr) (values : TmaTile)
    (reg : RegionName) (off : Nat)
    (hout : ∀ i : TileIndex tmaSh, p.inBounds (tmaIx i) [0, 1] → (p.region, p.address (tmaIx i)) ≠ (reg, off)) :
    (tmaPosted s p values).read reg off = s.read reg off :=
  scatter_read_outside (TileShape.allIndices tmaSh)
    (fun i => p.inBounds (tmaIx i) [0, 1])
    (fun i => (p.region, p.address (tmaIx i)))
    (fun i _ => .mk .bf16 (values i)) s reg off (fun i _ hi => hout i hi)

private theorem tmaRoundOutput {L rows cols : Nat} (beg : Fin L) (pid : Nat)
    (nz : tmaTileCols cols ≠ 0) (s : TS) (layout : TmaLayout s L rows cols) :
    ∃ f, run TM (tmaTileBody L rows cols beg.val) (s.setReg "tile_id" .nat [] (fun _ => pid)) =
        some f ∧
      TmaLayout f L rows cols ∧
      (∀ i : TileIndex tmaSh,
        (tmaOutputTile rows cols (tmaTileRow cols pid) (tmaTileCol cols pid)).inBounds (tmaIx i) [0, 1] →
        (f.read "output"
          ((tmaOutputTile rows cols (tmaTileRow cols pid) (tmaTileCol cols pid)).address (tmaIx i))).read .bf16 =
          tmaSourceFold s L rows cols (tmaTileRow cols pid) (tmaTileCol cols pid) beg.val 1 (L - 1)
            (tmaPhysicalSender s L rows cols (tmaTileRow cols pid) (tmaTileCol cols pid) beg.val 0) i) ∧
      (∀ (reg : RegionName) (off : Nat),
        (∀ i : TileIndex tmaSh,
          (tmaOutputTile rows cols (tmaTileRow cols pid) (tmaTileCol cols pid)).inBounds (tmaIx i) [0, 1] →
          (("output" : RegionName), (tmaOutputTile rows cols (tmaTileRow cols pid) (tmaTileCol cols pid)).address (tmaIx i)) ≠
            (reg, off)) →
        f.read reg off = s.read reg off) := by
  let tr := tmaTileRow cols pid
  let tc := tmaTileCol cols pid
  let s0 := s.setReg "tile_id" .nat [] (fun _ => pid)
  let s1 := s0.setReg "tile_id_m" .nat [] (fun _ => tr)
  let s2 := s1.setReg "tile_id_n" .nat [] (fun _ => tc)
  let s3 := s2.setReg "cur_rank" .nat [] (fun _ => (beg.val + 1) % L)
  let seed := tmaPhysicalSender s3 L rows cols tr tc beg.val 0
  let s4 := s3.setReg "accum" .bf16 tmaSh seed
  have hnc0 : tmaScalar s0 "num_tiles_n" (tmaTileCols cols) :=
    (getOther s .nat .nat [] [] "tile_id" "num_tiles_n" _ (by decide)).trans layout.columns
  have hnc1 : tmaScalar s1 "num_tiles_n" (tmaTileCols cols) :=
    (getOther s0 .nat .nat [] [] "tile_id_m" "num_tiles_n" _ (by decide)).trans hnc0
  have hnc2 : tmaScalar s2 "num_tiles_n" (tmaTileCols cols) :=
    (getOther s1 .nat .nat [] [] "tile_id_n" "num_tiles_n" _ (by decide)).trans hnc1
  have htid1 : tmaScalar s1 "tile_id" pid :=
    (getOther s0 .nat .nat [] [] "tile_id_m" "tile_id" _ (by decide)).trans (getSame ..)
  have hrow2 : tmaScalar s2 "tile_id_m" tr :=
    (getOther s1 .nat .nat [] [] "tile_id_n" "tile_id_m" _ (by decide)).trans (getSame ..)
  have hin0 : s0.getReg .blockPtr tmaSh "c_desc" =
      some (fun _ => (⟨"scatter", 0, [rows * L, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr)) :=
    (getOther s .nat .blockPtr [] tmaSh "tile_id" "c_desc" _ (by decide)).trans layout.input
  have hin1 : s1.getReg .blockPtr tmaSh "c_desc" =
      some (fun _ => (⟨"scatter", 0, [rows * L, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr)) :=
    (getOther s0 .nat .blockPtr [] tmaSh "tile_id_m" "c_desc" _ (by decide)).trans hin0
  have hin2 : s2.getReg .blockPtr tmaSh "c_desc" =
      some (fun _ => (⟨"scatter", 0, [rows * L, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr)) :=
    (getOther s1 .nat .blockPtr [] tmaSh "tile_id_n" "c_desc" _ (by decide)).trans hin1
  have hout0 : s0.getReg .blockPtr tmaSh "output_desc" =
      some (fun _ => (⟨"output", 0, [rows, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr)) :=
    (getOther s .nat .blockPtr [] tmaSh "tile_id" "output_desc" _ (by decide)).trans layout.output
  have hout1 : s1.getReg .blockPtr tmaSh "output_desc" =
      some (fun _ => (⟨"output", 0, [rows, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr)) :=
    (getOther s0 .nat .blockPtr [] tmaSh "tile_id_m" "output_desc" _ (by decide)).trans hout0
  have hout2 : s2.getReg .blockPtr tmaSh "output_desc" =
      some (fun _ => (⟨"output", 0, [rows, cols], tmaSh, [cols, 1], [0, 0]⟩ : BlockPtr)) :=
    (getOther s1 .nat .blockPtr [] tmaSh "tile_id_n" "output_desc" _ (by decide)).trans hout1
  have h0 := tmaRowStep cols pid s0 nz (getSame ..) hnc0
  have h1 := tmaColStep cols pid s1 nz htid1 hnc1
  have h2 := tmaCurRankStep L beg.val s2
  have ctl2 : TmaTileRegs s2 L rows cols tr tc := ⟨⟨hnc2, hin2, hout2⟩, hrow2, getSame ..⟩
  have ctl3 : TmaTileRegs s3 L rows cols tr tc := tmaTileRegsKeep ctl2 "cur_rank" _ _ _ (by decide)
  have ctl4 : TmaTileRegs s4 L rows cols tr tc := tmaTileRegsKeep ctl3 "accum" _ _ _ (by decide)
  have h3 := tmaSeedLoadStep L rows cols tr tc ((beg.val + 1) % L) s3
    ctl3.row ctl3.col (getSame ..) ctl3.input
  have hseedVal : seed = tmaLoadValues s3 (tmaInputTile L rows cols tr tc ((beg.val + 1) % L)) := by
    unfold seed tmaPhysicalSender; rw [Nat.zero_add]
  rw [← hseedVal] at h3
  obtain ⟨u, hloop, hacc, hmem, hctl⟩ :=
    tmaSenderFold L rows cols tr tc beg.val 1 (L - 1) (by have := beg.isLt; omega) s4 ctl4 seed (getSame ..)
  have h4 : Interp.step TM (.forRange "i" 1 L 1 (tmaSenderBody L rows cols beg.val)) s4 = some u := by
    rw [Interp.step]; exact hloop
  let res := tmaSourceFold s4 L rows cols tr tc beg.val 1 (L - 1) seed
  have hread0 : s0.read = s.read := readSet ..
  have hread1 : s1.read = s.read := (readSet ..).trans hread0
  have hread2 : s2.read = s.read := (readSet ..).trans hread1
  have hread3 : s3.read = s.read := (readSet ..).trans hread2
  have hread4 : s4.read = s.read := (readSet ..).trans hread3
  have hresEq : res = tmaSourceFold s L rows cols tr tc beg.val 1 (L - 1)
      (tmaPhysicalSender s L rows cols tr tc beg.val 0) := by
    have hsend4 : tmaPhysicalSender s4 L rows cols tr tc beg.val =
        tmaPhysicalSender s L rows cols tr tc beg.val := by
      funext k; unfold tmaPhysicalSender tmaLoadValues; rw [hread4]
    have hseedEq : seed = tmaPhysicalSender s L rows cols tr tc beg.val 0 := by
      unfold seed tmaPhysicalSender tmaLoadValues; rw [hread3]
    unfold res tmaSourceFold; rw [hsend4, hseedEq]
  let dst := tmaOutputTile rows cols tr tc
  have h5 := tmaStoreStepDirect rows cols tr tc u res hctl.row hctl.col hctl.output hacc
  let f := tmaPosted u dst res
  have hrun : run TM (tmaTileBody L rows cols beg.val) s0 = some f := by
    rw [tmaTileBody_eq]
    exact run_six h0 h1 h2 h3 h4 h5
  refine ⟨f, hrun, tmaPosted_layout dst res hctl.toTmaLayout, ?_, ?_⟩
  · intro i hi
    have hcell := tmaPosted_read_in u dst res i hi (fun j hj heq => tmaActiveAddr j i hj hi heq)
    exact (congrArg (fun c => c.read .bf16) hcell).trans (congrFun hresEq i)
  · intro reg off hout
    have hfr := tmaPosted_read_out u dst res reg off (fun i hi => hout i hi)
    exact hfr.trans (congrFun (congrFun (hmem.trans hread4) reg) off)

private theorem tmaCoordLane {rows cols : Nat} (u : Coordinate rows cols) :
    tmaTileRow cols (tileIndex128 u) * 256 + u.1.val % 256 = u.1.val ∧
    tmaTileCol cols (tileIndex128 u) * 128 + u.2.val % 128 = u.2.val := by
  have hc : u.2.val / 128 < tmaTileCols cols := by
    unfold tmaTileCols; have := u.2.isLt; omega
  have hpos : 0 < tmaTileCols cols := by unfold tmaTileCols; have := u.2.isLt; omega
  have heq : tileIndex128 u = tmaTileCols cols * (u.1.val / 256) + u.2.val / 128 := by
    simp [tileIndex128, tmaTileCols, Nat.mul_comm]
  simp only [tmaTileRow, tmaTileCol, heq, Nat.mul_add_div hpos, Nat.div_eq_of_lt hc,
    Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]
  omega

private theorem tmaOwningRound {rows cols k : Nat} (u : Coordinate rows cols)
    (i : TileIndex tmaSh)
    (active : (tmaOutputTile rows cols (tmaTileRow cols k) (tmaTileCol cols k)).inBounds (tmaIx i) [0, 1])
    (eqn : (tmaOutputTile rows cols (tmaTileRow cols k) (tmaTileCol cols k)).address (tmaIx i) =
      u.1.val * cols + u.2.val) : tileIndex128 u = k := by
  rcases i with ⟨a, b, ⟨⟩⟩
  simp [tmaOutputTile, tmaIx, TileShape.indexToList] at active eqn
  have hpos := Nat.zero_lt_of_lt u.2.isLt
  have uniq (r j : Nat) (bound : j < cols) : (r * cols + j) / cols = r ∧ (r * cols + j) % cols = j := by
    constructor
    · rw [Nat.mul_comm r cols, Nat.mul_add_div hpos, Nat.div_eq_of_lt bound, Nat.add_zero]
    · rw [Nat.mul_comm r cols, Nat.mul_add_mod, Nat.mod_eq_of_lt bound]
  have here := uniq (tmaTileRow cols k * 256 + a.val) (tmaTileCol cols k * 128 + b.val) active.2
  rw [eqn] at here
  have there := uniq u.1.val u.2.val u.2.isLt
  have hx : u.1.val / 256 = tmaTileRow cols k := by omega
  have hy : u.2.val / 128 = tmaTileCol cols k := by omega
  unfold tileIndex128
  rw [hx, hy, Nat.mul_comm]
  exact Nat.div_add_mod _ _

private def tmaLaneOf {rows cols : Nat} (u : Coordinate rows cols) : TileIndex tmaSh :=
  (⟨u.1.val % 256, Nat.mod_lt _ (by decide)⟩,
   ⟨u.2.val % 128, Nat.mod_lt _ (by decide)⟩, PUnit.unit)

private theorem tmaFoldLane (ls : List TmaTile) (a : TmaTile) (i : TileIndex tmaSh) :
    (ls.foldl tmaPlusTile a) i = (ls.map (fun x => x i)).foldl tmaPlus (a i) := by
  induction ls generalizing a with
  | nil => rfl
  | cons x xs ih => exact ih (tmaPlusTile a x)

private theorem tmaFoldWords (ls : List Word) (a : Word) :
    (ls.map some).foldl tmaPlus (some a) = some (ls.foldl (FP.add .ieeeValue) a) := by
  induction ls generalizing a with
  | nil => rfl
  | cons x xs ih => exact ih (FP.add .ieeeValue a x)

private theorem tmaSourceFoldWords {L rows cols tr tc : Nat} (beg : Fin L) (s : TS)
    (i : TileIndex tmaSh) (w : Fin L → Word)
    (placed : ∀ k, tmaPhysicalSender s L rows cols tr tc beg.val k i = some (w (senderAt beg k))) :
    tmaSourceFold s L rows cols tr tc beg.val 1 (L - 1)
      (tmaPhysicalSender s L rows cols tr tc beg.val 0) i =
      some (addWords ((senders beg).map w)) := by
  rw [← rankedSenders beg]
  unfold tmaSourceFold
  rw [tmaFoldLane, placed]
  simp only [List.map_map, Function.comp_def, placed, List.map_cons, addWords]
  have eq : ((List.range' 1 (L - 1)).map (fun k => some (w (senderAt beg k)))) =
      (((List.range' 1 (L - 1)).map (fun k => w (senderAt beg k))).map some) := by
    simp [Function.comp_def]
  rw [eq]
  exact tmaFoldWords _ _

private theorem tmaOneRoundWord {L rows cols : Nat} (beg : Fin L) (pid : Nat)
    (nz : tmaTileCols cols ≠ 0) (s : TS) (layout : TmaLayout s L rows cols)
    (words : Fin L → Fin (rows * cols) → Word)
    (hplaced : ∀ (q : Fin L) (j : Fin (rows * cols)),
      (s.read "scatter" (q.val * (rows * cols) + j.val)).read .bf16 = some (words q j)) :
    ∃ f, run TM (tmaTileBody L rows cols beg.val) (s.setReg "tile_id" .nat [] (fun _ => pid)) =
        some f ∧
      TmaLayout f L rows cols ∧
      (∀ (q : Fin L) (j : Fin (rows * cols)),
        (f.read "scatter" (q.val * (rows * cols) + j.val)).read .bf16 = some (words q j)) ∧
      (∀ u : Coordinate rows cols, tileIndex128 u = pid →
        (f.read "output" (offset u)).read .bf16 =
          some (addWords ((senders beg).map (fun q => words q (index u))))) ∧
      (∀ u : Coordinate rows cols, tileIndex128 u ≠ pid →
        f.read "output" (offset u) = s.read "output" (offset u)) := by
  obtain ⟨f, hran, hlay, hout, hframe⟩ := tmaRoundOutput beg pid nz s layout
  refine ⟨f, hran, hlay, ?_, ?_, ?_⟩
  · intro q j
    have hsc : f.read "scatter" (q.val * (rows * cols) + j.val) =
        s.read "scatter" (q.val * (rows * cols) + j.val) :=
      hframe _ _ (fun _ _ h => (by decide : ("output" : RegionName) ≠ "scatter") (congrArg Prod.fst h))
    rw [hsc]; exact hplaced q j
  · intro u heq
    let tr := tmaTileRow cols pid
    let tc := tmaTileCol cols pid
    let i := tmaLaneOf u
    obtain ⟨hrow, hcol⟩ := tmaCoordLane u
    rw [heq] at hrow hcol
    have hact : (tmaOutputTile rows cols tr tc).inBounds (tmaIx i) [0, 1] := by
      simp [tmaOutputTile, tmaIx, i, tmaLaneOf, TileShape.indexToList, tr, tc, hrow, hcol, u.1.isLt, u.2.isLt]
    have haddr : (tmaOutputTile rows cols tr tc).address (tmaIx i) = offset u := by
      simp [tmaOutputTile, tmaIx, i, tmaLaneOf, TileShape.indexToList, tr, tc, hrow, hcol, offset]
    have ha := hout i hact
    rw [haddr] at ha
    refine ha.trans (tmaSourceFoldWords beg s i (fun q => words q (index u)) ?_)
    intro k
    let q := senderAt beg k
    have hreord : tr * 256 + q.val * rows + u.1.val % 256 = q.val * rows + u.1.val := by omega
    have hval : q.val * rows + u.1.val < rows * L := by
      calc
        q.val * rows + u.1.val < (q.val + 1) * rows := by
          rw [Nat.succ_mul]; exact Nat.add_lt_add_left u.1.isLt _
        _ ≤ L * rows := Nat.mul_le_mul_right rows q.isLt
        _ = rows * L := Nat.mul_comm _ _
    have hflat : (q.val * rows + u.1.val) * cols + u.2.val =
        q.val * (rows * cols) + (index u).val := by
      simp only [index, offset]; rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    have hload := hplaced q (index u)
    change tmaLoadValues s (tmaInputTile L rows cols tr tc q) i = some (words q (index u))
    simpa [tmaLoadValues, tmaInputTile, tmaIx, i, tmaLaneOf, TileShape.indexToList,
      tr, tc, hval, hcol, hreord, u.2.isLt, hflat] using hload
  · intro u hne
    apply hframe
    intro i hi heq
    exact hne (tmaOwningRound u i hi (congrArg Prod.snd heq))

private theorem tmaFoldVisits {L rows cols : Nat} (beg : Fin L)
    (ks : List Nat) (hnd : ks.Nodup) (nz : tmaTileCols cols ≠ 0) (s : TS)
    (layout : TmaLayout s L rows cols) (words : Fin L → Fin (rows * cols) → Word)
    (hplaced : ∀ (q : Fin L) (j : Fin (rows * cols)),
      (s.read "scatter" (q.val * (rows * cols) + j.val)).read .bf16 = some (words q j)) :
    ∃ f, ks.foldlM (T05.Capped.Persistent.iteration (tmaTileBody L rows cols beg.val)) s = some f ∧
      (∀ u : Coordinate rows cols, tileIndex128 u ∈ ks →
        (f.read "output" (offset u)).read .bf16 =
          some (addWords ((senders beg).map (fun q => words q (index u))))) ∧
      (∀ u : Coordinate rows cols, tileIndex128 u ∉ ks →
        f.read "output" (offset u) = s.read "output" (offset u)) := by
  induction ks generalizing s with
  | nil =>
    exact ⟨s, rfl, fun _ h => (List.not_mem_nil h).elim, fun _ _ => rfl⟩
  | cons k rest ih =>
    obtain ⟨hnotmem, hnd_rest⟩ := List.nodup_cons.mp hnd
    obtain ⟨t, hstep, hlay, hpl, hhit, hfr⟩ := tmaOneRoundWord beg k nz s layout words hplaced
    obtain ⟨f, hrest, hrest_hit, hrest_fr⟩ := ih hnd_rest t hlay hpl
    refine ⟨f, ?_, ?_, ?_⟩
    · rw [List.foldlM_cons]
      change (run TM (tmaTileBody L rows cols beg.val)
        (s.setReg "tile_id" .nat [] (fun _ => k))).bind _ = _
      rw [hstep, Option.bind_some]
      exact hrest
    · intro u hu
      rcases List.mem_cons.mp hu with hEq | hIn
      · rw [hrest_fr u (hEq ▸ hnotmem)]
        exact hhit u hEq
      · exact hrest_hit u hIn
    · intro u hnot
      have hne : tileIndex128 u ≠ k := fun h => hnot (List.mem_cons.mpr (.inl h))
      have hnot' : tileIndex128 u ∉ rest := fun h => hnot (List.mem_cons.mpr (.inr h))
      exact (hrest_fr u hnot').trans (hfr u hne)

/-- Complete BF16 output theorem for `RS:612`'s capped `256 × 128` TMA kernel
(`RS:762-776`) for arbitrary `L`, `rows`, `cols`, `sms > 0`, and CTA `pid`. -/
theorem k13_capped_rs612_output {N L rows cols sms : Nat}
    (r : Fin (N * L)) {pid : Nat} (hpid : pid < min (tiles128 rows cols) sms)
    (s : DistState) (words : Fin L → Fin (rows * cols) → Word)
    (hplaced : ∀ (q : Fin L) (j : Fin (rows * cols)),
      readBF16 (s.cell (rs612Slot r q (rows * cols) j)) = some (words q j)) :
    ∃ f, rs612Execute Bool.true r rows cols (.capped sms) pid s = some f ∧
      ∀ u : Coordinate rows cols, rs612Owner Bool.true (.capped sms) u = pid →
        (f.read "output" (offset u)).read .bf16 =
          some (addWords ((senders (localRank r)).map (fun q => words q (index u)))) := by
  let g : T05.Capped.Persistent.Geometry := ⟨L, rows, cols, sms⟩
  have hgrid : T05.Capped.Persistent.grid g = min (tiles128 rows cols) sms := rfl
  let p : Fin (T05.Capped.Persistent.grid g) := ⟨pid, hgrid ▸ hpid⟩
  let st := rs612SourceState Bool.true r rows cols (.capped sms) pid s
  obtain ⟨t, hpre, hrun⟩ := T05.Capped.Persistent.kernel_visits g (localRank r) p st rfl rfl
  obtain ⟨hlay, hmem⟩ := tmaPrologueLayout g (localRank r) st t hpre
  have hpos_grid : 0 < T05.Capped.Persistent.grid g := Nat.zero_lt_of_lt p.isLt
  have hnz : tmaTileCols cols ≠ 0 := by
    have hlt := lt_of_lt_of_le hpid (min_le_left _ _)
    intro h0
    unfold tiles128 at hlt
    unfold tmaTileCols at h0
    rw [h0, Nat.mul_zero] at hlt
    omega
  have hpl_t : ∀ (q : Fin L) (j : Fin (rows * cols)),
      (t.read "scatter" (q.val * (rows * cols) + j.val)).read .bf16 = some (words q j) := by
    intro q j
    rw [hmem]
    have hnoWrites : st.read "scatter" (q.val * (rows * cols) + j.val) =
        st.init "scatter" (q.val * (rows * cols) + j.val) := Std.HashMap.getD_empty
    rw [hnoWrites]
    have hlim : q.val * (rows * cols) + j.val < L * (rows * cols) := by
      calc
        q.val * (rows * cols) + j.val < (q.val + 1) * (rows * cols) := by
          rw [Nat.succ_mul]; exact Nat.add_lt_add_left j.isLt _
        _ ≤ L * (rows * cols) := Nat.mul_le_mul_right _ q.isLt
    simpa [st, rs612SourceState, rs612FromRaw, rs612Slot, FP.Structural.Cell.read,
      hlim, State.setReg] using hplaced q j
  have hbody_eq : T05.Capped.Persistent.body g (localRank r) =
      tmaTileBody L rows cols (localRank r).val := rfl
  rw [hbody_eq] at hrun
  obtain ⟨f, hfold, hhit, _⟩ :=
    tmaFoldVisits (localRank r)
      (T05.Capped.Persistent.visits p.val (T05.Capped.Persistent.tiles g)
        (T05.Capped.Persistent.grid g))
      (T05.Capped.Persistent.no_repeat _ _ _ hpos_grid) hnz t hlay words hpl_t
  refine ⟨f, ?_, ?_⟩
  · change interp TM (T05.Capped.Persistent.source g (localRank r)) st = some f
    rw [hrun, hfold]
  · intro u hown
    apply hhit u
    rw [T05.Capped.Persistent.mem_visits hpos_grid]
    refine ⟨tileIndex128_lt u, tileIndex128 u / min (tiles128 rows cols) sms, ?_⟩
    change tileIndex128 u = pid + min (tiles128 rows cols) sms * (tileIndex128 u / min (tiles128 rows cols) sms)
    have hmod : tileIndex128 u % min (tiles128 rows cols) sms = pid := hown
    rw [← hmod, Nat.mod_add_div]

end CappedTmaBF16

/-! ### Part 6: Unified `RS:612` reader theorem & link to `T06.Nodes.Readers` -/

theorem rs612_source_cell {N L : Nat} (tma : Bool) (r : Fin (N * L)) (rows cols : Nat)
    (mode : SmsMode) (pid : Nat) (s : DistState) (q : Fin L) (j : Fin (rows * cols)) :
    ((rs612SourceState tma r rows cols mode pid s).read "scatter"
      (q.val * (rows * cols) + j.val)).read .bf16 =
      readBF16 (s.cell (rs612Slot r q (rows * cols) j)) := by
  let st := rs612SourceState tma r rows cols mode pid s
  have noWrites : st.read "scatter" (q.val * (rows * cols) + j.val) =
      st.init "scatter" (q.val * (rows * cols) + j.val) := Std.HashMap.getD_empty
  change (st.read _ _).read .bf16 = _
  rw [noWrites]
  have hlim : q.val * (rows * cols) + j.val < L * (rows * cols) := by
    calc
      q.val * (rows * cols) + j.val < (q.val + 1) * (rows * cols) := by
        rw [Nat.succ_mul]; exact Nat.add_lt_add_left j.isLt _
      _ ≤ L * (rows * cols) := Nat.mul_le_mul_right _ q.isLt
  simp [st, rs612SourceState, rs612FromRaw, rs612Slot, FP.Structural.Cell.read, hlim, State.setReg]

theorem k13_unbounded_rs612_output {N L rows cols : Nat} (r : Fin (N * L))
    (u : Coordinate rows cols) (s : DistState) (word : Fin L → Word)
    (placed : ∀ q, readBF16 (s.cell (rs612Slot r q (rows * cols) (offset u))) = some (word q)) :
    ∃ f, rs612Execute Bool.true r rows cols .unbounded (rs612Owner Bool.true .unbounded u) s =
        some f ∧
      (f.read "output" (offset u)).read .bf16 =
        some (addWords ((senders (localRank r)).map word)) := by
  let st := rs612SourceState Bool.true r rows cols .unbounded (tileIndex u) s
  let ws (q : Fin L) (_ : Fin (L * rows) × Fin cols) := word q
  have inputs (q : Fin L) : (st.read "scatter" ((q.val * rows + u.1.val) * cols + u.2.val)).read .bf16 =
      some (ws q (finProdFinEquiv (localRank r, u.1), u.2)) := by
    have h := rs612_source_cell Bool.true r rows cols .unbounded (tileIndex u) s q (index u)
    change (st.read "scatter" _).read .bf16 = some (word q)
    rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
    exact h.trans (placed q)
  exact valid_output_of_placement_from (inputRegion := "scatter") (localRank r) u st rfl rfl ws inputs

theorem k14_rs612_output {N L rows cols : Nat} {mode : SmsMode} (hvalid : mode.Valid)
    (r : Fin (N * L)) (u : Coordinate rows cols) (s : DistState) (word : Fin L → Word)
    (placed : ∀ q, readBF16 (s.cell (rs612Slot r q (rows * cols) (offset u))) = some (word q)) :
    ∃ f, rs612Execute Bool.false r rows cols mode (rs612Owner Bool.false mode u) s = some f ∧
      (f.read "output" (offset u)).read .bf16 =
        some (addWords ((senders (localRank r)).map word)) := by
  let sms := rs612NumReaders Bool.false rows cols mode
  have hsms : 0 < sms := by
    cases mode with
    | unbounded => simp [sms, rs612NumReaders]
    | capped k => exact hvalid
  have hown : rs612Owner Bool.false mode u = ((index u).val / 32768) % sms := by
    cases mode <;> rfl
  let st := rs612SourceState Bool.false r rows cols mode (rs612Owner Bool.false mode u) s
  have cell (q : Fin L) :=
    (rs612_source_cell Bool.false r rows cols mode (rs612Owner Bool.false mode u) s q (index u)).trans
      (placed q)
  exact flat_output_sms st (localRank r) (rows * cols) sms hsms (index u) hown rfl
    (by simp [st, rs612SourceState, rs612FromRaw, getSame, getOther])
    (by simp [st, rs612SourceState, rs612FromRaw, getSame])
    word (fun q => by rw [Nat.mul_comm (rows * cols)]; exact cell q)

private theorem rs612_active_or_idle (tma : Bool) (rows cols pid : Nat) {mode : SmsMode}
    (hvalid : mode.Valid) (hpid : pid < rs612NumReaders tma rows cols mode) :
    (∃ u : Coordinate rows cols, rs612Owner tma mode u = pid) ∨
      (tma = Bool.false ∧ flatCount (rows * cols) ≤ pid) := by
  cases tma
  · by_cases hlt : pid < flatCount (rows * cols)
    · left
      have hsz_pos : pid * 32768 < rows * cols := by unfold flatCount at hlt; omega
      have hcols_pos : 0 < cols := by
        by_contra h0; have : cols = 0 := by omega
        rw [this, Nat.mul_zero] at hsz_pos; omega
      have hrow_lt : (pid * 32768) / cols < rows :=
        Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm cols rows]; exact hsz_pos)
      have hcol_lt : (pid * 32768) % cols < cols := Nat.mod_lt _ hcols_pos
      refine ⟨(⟨(pid * 32768) / cols, hrow_lt⟩, ⟨(pid * 32768) % cols, hcol_lt⟩), ?_⟩
      have hoff : offset (⟨(pid * 32768) / cols, hrow_lt⟩, ⟨(pid * 32768) % cols, hcol_lt⟩) =
          pid * 32768 := by
        unfold offset; dsimp only; rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
      cases mode with
      | unbounded =>
        change offset _ / 32768 % 16 = pid
        rw [hoff, Nat.mul_div_cancel _ (by decide)]
        exact Nat.mod_eq_of_lt hpid
      | capped sms =>
        change offset _ / 32768 % sms = pid
        rw [hoff, Nat.mul_div_cancel _ (by decide)]
        exact Nat.mod_eq_of_lt hpid
    · right
      exact ⟨rfl, Nat.le_of_not_lt hlt⟩
  · cases mode with
    | unbounded =>
      left
      let ntc := (cols + 63) / 64
      have hntc_pos : 0 < ntc := by
        by_contra h0
        have : ntc = 0 := by omega
        have hlt : pid < ((rows + 255) / 256) * ntc := hpid
        rw [this, Nat.mul_zero] at hlt; omega
      have htr : pid / ntc < (rows + 255) / 256 := by
        have hlt : pid < ((rows + 255) / 256) * ntc := hpid
        exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
      have htc : pid % ntc < ntc := Nat.mod_lt pid hntc_pos
      have hrow_lt : (pid / ntc) * 256 < rows := by
        have := Nat.mul_le_mul_right 256 htr
        omega
      have hcol_lt : (pid % ntc) * 64 < cols := by
        have := Nat.mul_le_mul_right 64 htc
        unfold ntc at this; omega
      refine ⟨(⟨(pid / ntc) * 256, hrow_lt⟩, ⟨(pid % ntc) * 64, hcol_lt⟩), ?_⟩
      change ((pid / ntc) * 256) / 256 * ntc + ((pid % ntc) * 64) / 64 = pid
      rw [Nat.mul_div_cancel _ (by decide), Nat.mul_div_cancel _ (by decide), Nat.mul_comm]
      exact Nat.div_add_mod pid ntc
    | capped sms =>
      left
      have hlt_tiles : pid < tiles128 rows cols := lt_of_lt_of_le hpid (min_le_left _ _)
      let ntc := (cols + 127) / 128
      have hntc_pos : 0 < ntc := by
        by_contra h0
        have : ntc = 0 := by omega
        have hlt : pid < ((rows + 255) / 256) * ntc := hlt_tiles
        rw [this, Nat.mul_zero] at hlt; omega
      have htr : pid / ntc < (rows + 255) / 256 :=
        Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt_tiles)
      have htc : pid % ntc < ntc := Nat.mod_lt pid hntc_pos
      have hrow_lt : (pid / ntc) * 256 < rows := by
        have := Nat.mul_le_mul_right 256 htr
        omega
      have hcol_lt : (pid % ntc) * 128 < cols := by
        have := Nat.mul_le_mul_right 128 htc
        unfold ntc at this; omega
      refine ⟨(⟨(pid / ntc) * 256, hrow_lt⟩, ⟨(pid % ntc) * 128, hcol_lt⟩), ?_⟩
      change (((pid / ntc) * 256) / 256 * ntc + ((pid % ntc) * 128) / 128) %
          min (tiles128 rows cols) sms = pid
      rw [Nat.mul_div_cancel _ (by decide), Nat.mul_div_cancel _ (by decide), Nat.mul_comm,
        Nat.div_add_mod pid ntc]
      exact Nat.mod_eq_of_lt hpid

/-- **Unified `RS:612` reader theorem:** for ALL `N, L, tma, rows, cols`, ANY
valid `SmsMode` (`unbounded` on `step = N - 1`, or `capped sms` with `0 < sms`
on `step < N - 1`, including default `sms = 15`), and EVERY CTA
`pid < rs612NumReaders tma rows cols mode`, executing the verbatim quoted
`RS:612` kernel yields the exact BF16 rotated sum at every owned coordinate. -/
theorem rs612_readerValues_of_slices {N L : Nat} {tma : Bool} {rows cols pid : Nat}
    {mode : SmsMode} (hvalid : mode.Valid) (hpid : pid < rs612NumReaders tma rows cols mode)
    (r : Fin (N * L)) (s : DistState) (words : Fin L → Fin (rows * cols) → Word)
    (hplaced : ∀ (q : Fin L) (j : Fin (rows * cols)),
      readBF16 (s.cell (rs612Slot r q (rows * cols) j)) = some (words q j)) :
    ∃ val, rs612ReaderValues tma r rows cols mode pid s = some val ∧
      ∀ v : Coordinate rows cols, rs612Owner tma mode v = pid →
        val (rs612Output r (offset v)) =
          bf16Payload (addWords ((senders (localRank r)).map fun q => words q (index v))) := by
  have hcoord (v : Coordinate rows cols) :
      ∃ f, rs612Execute tma r rows cols mode (rs612Owner tma mode v) s = some f ∧
        (f.read "output" (offset v)).read .bf16 =
          some (addWords ((senders (localRank r)).map fun q => words q (index v))) := by
    cases tma
    · exact k14_rs612_output hvalid r v s (fun q => words q (index v)) (fun q => hplaced q (index v))
    · cases mode with
      | unbounded =>
        exact k13_unbounded_rs612_output r v s (fun q => words q (index v)) (fun q => hplaced q (index v))
      | capped sms =>
        have hlt := rs612_owner_lt_numReaders Bool.true hvalid v
        obtain ⟨f, hrun, hout⟩ := k13_capped_rs612_output r hlt s words hplaced
        exact ⟨f, hrun, hout v rfl⟩
  obtain ⟨f, hran⟩ : ∃ f, rs612Execute tma r rows cols mode pid s = some f := by
    rcases rs612_active_or_idle tma rows cols pid hvalid hpid with ⟨u, hu⟩ | ⟨htma, hidle⟩
    · obtain ⟨f, hr, _⟩ := hcoord u
      exact ⟨f, hu ▸ hr⟩
    · subst htma
      have hsms : 0 < rs612NumReaders Bool.false rows cols mode := by
        cases mode with
        | unbounded => simp [rs612NumReaders]
        | capped k => exact hvalid
      exact flat_idle_sms (rs612SourceState Bool.false r rows cols mode pid s)
        (rows * cols) pid (rs612NumReaders Bool.false rows cols mode) hsms hidle rfl rfl
        (by simp [rs612SourceState, rs612FromRaw, getSame, getOther])
  have hout (v : Coordinate rows cols) (hv : rs612Owner tma mode v = pid) :
      (f.read "output" (offset v)).read .bf16 =
        some (addWords ((senders (localRank r)).map fun q => words q (index v))) := by
    obtain ⟨g, hrg, hval⟩ := hcoord v
    rw [hv, hran] at hrg; cases hrg; exact hval
  have hguard :
      (((List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a, b))).all fun v =>
        decide (rs612Owner tma mode v ≠ pid) || ((f.read "output" (offset v)).read .bf16).isSome) =
      Bool.true := by
    apply List.all_eq_true.mpr
    intro v _
    by_cases hv : rs612Owner tma mode v = pid
    · simp [hv, hout v hv]
    · simp [hv]
  unfold rs612ReaderValues
  rw [hran]
  change ∃ val, (guard _ >>= fun _ : Unit => some _) = some val ∧ _
  rw [show guard _ = (some () : Option Unit) from by unfold guard; exact if_pos hguard]
  refine ⟨_, rfl, fun v hv => ?_⟩
  simp [rs612Output, hout v hv]

/-- Signed (#2621, owner list 81 item 8, 2026-12-25; FrozenStatements data row 464, a tutorial row
outside the main result).
**Exact BF16 output equivalence between `RS:612` and `T06.Nodes.Readers`:**
for ALL `N, L`, `tma : Bool`, `rows, cols`, ANY valid `SmsMode` (both final
`num_sms = -1` AND non-final `num_sms = ctx.num_reduction_sms > 0`), rank
`r : Fin (N * L)`, and coordinate `v`, whenever `s` holds physical `"scatter"`
slices `words` on `r` and `s'` holds the relabelled `"p2p"` slices `words` on
`transposeRank r`, the owning `RS:612` reader CTA writes the **exact same**
BF16 payload cell at `rs612Output r (offset v)` as the owning `T06.Nodes.Readers`
CTA writes at `T06.Nodes.Readers.output (transposeRank r) (offset v)`. -/
theorem rs612_output_eq_t06_readers {N L : Nat} {tma : Bool} {rows cols : Nat}
    {mode : SmsMode} (hvalid : mode.Valid) (r : Fin (N * L)) (v : Coordinate rows cols)
    (s s' : DistState) (words : Fin L → Fin (rows * cols) → Word)
    (hphys : ∀ (q : Fin L) (j : Fin (rows * cols)),
      readBF16 (s.cell (rs612Slot r q (rows * cols) j)) = some (words q j))
    (hmodel : ∀ (q : Fin L) (j : Fin (rows * cols)),
      readBF16 (s'.cell (T06.Nodes.Readers.slot (N := L) (L := N) (transposeRank r) q (rows * cols) j)) =
        some (words q j)) :
    ∃ valRS valT06,
      rs612ReaderValues tma r rows cols mode (rs612Owner tma mode v) s = some valRS ∧
      T06.Nodes.Readers.readerValues (N := L) (L := N) tma (transposeRank r) rows cols
        (owner tma v) s' = some valT06 ∧
      valRS (rs612Output r (offset v)) =
        valT06 (T06.Nodes.Readers.output (N := L) (L := N) (transposeRank r) (offset v)) := by
  obtain ⟨valRS, hRS, hRS_at⟩ :=
    rs612_readerValues_of_slices hvalid (rs612_owner_lt_numReaders tma hvalid v) r s words hphys
  obtain ⟨valT06, hT06, hT06_at⟩ :=
    T06.Nodes.Readers.readerValues_of_slices (N := L) (L := N)
      (T06.WholeGrid.owner_lt_numReaders tma v) (transposeRank r) s' words hmodel
  refine ⟨valRS, valT06, hRS, hT06, ?_⟩
  rw [hRS_at v rfl, hT06_at v rfl, node_transposeRank]

/-- **Exact final-iteration (`num_sms = -1`) `readerValues` correspondence:**
on the final outer iteration (`mode = .unbounded`), for EVERY CTA
`pid < numReaders tma rows cols` (including idle non-TMA CTAs), `RS:612` and
`T06.Nodes.Readers` at `transposeRank r` succeed together and agree at every
owned output address under `relabelReaderAddr`. -/
theorem rs612_unbounded_readerValues_eq_t06 {N L : Nat} {tma : Bool} {rows cols pid : Nat}
    (hpid : pid < numReaders tma rows cols) (r : Fin (N * L)) (s s' : DistState)
    (words : Fin L → Fin (rows * cols) → Word)
    (hphys : ∀ (q : Fin L) (j : Fin (rows * cols)),
      readBF16 (s.cell (rs612Slot r q (rows * cols) j)) = some (words q j))
    (hmodel : ∀ (q : Fin L) (j : Fin (rows * cols)),
      readBF16 (s'.cell (T06.Nodes.Readers.slot (N := L) (L := N) (transposeRank r) q (rows * cols) j)) =
        some (words q j)) :
    ∃ valRS valT06,
      rs612ReaderValues tma r rows cols .unbounded pid s = some valRS ∧
      T06.Nodes.Readers.readerValues (N := L) (L := N) tma (transposeRank r) rows cols pid s' =
        some valT06 ∧
      ∀ v : Coordinate rows cols, owner tma v = pid →
        valRS (rs612Output r (offset v)) =
          valT06 (relabelReaderAddr N L (rs612Output r (offset v))) := by
  have hpid' : pid < rs612NumReaders tma rows cols .unbounded := by
    rwa [rs612_unbounded_numReaders_eq_t06]
  obtain ⟨valRS, hRS, hRS_at⟩ :=
    rs612_readerValues_of_slices (mode := .unbounded) trivial hpid' r s words hphys
  obtain ⟨valT06, hT06, hT06_at⟩ :=
    T06.Nodes.Readers.readerValues_of_slices (N := L) (L := N) hpid (transposeRank r) s' words hmodel
  refine ⟨valRS, valT06, hRS, hT06, fun v hv => ?_⟩
  rw [relabelReaderAddr_output,
    hRS_at v ((rs612_unbounded_owner_eq_t06 tma v).trans hv),
    hT06_at v hv, node_transposeRank]

/-! ### Part 7: Concurrent all-CTA `RS:612` reader `Dist.Launch` (S4 safety, DRF, completion, exact readback) -/

/-- Active reader CTA predicate for `rs612ReaderLaunch`. -/
def rs612IsActive (N L : Nat) (tma : Bool) (rows cols : Nat) (mode : SmsMode) : Agent → Bool
  | .cta ⟨rk, [pid]⟩ => decide (rk < N * L ∧ pid < rs612NumReaders tma rows cols mode)
  | _ => Bool.false

/-- Standalone concurrent S4 `Dist.Launch` running ALL `rs612NumReaders tma rows cols mode`
reader CTAs on ALL `N * L` physical ranks simultaneously under `.global` reach. -/
def rs612ReaderLaunch (N L : Nat) (tma : Bool) (rows cols : Nat) (mode : SmsMode)
    (w : CellWrites) : Launch Unit where
  program a :=
    ⟨fun _ =>
      match a with
      | .cta ⟨rk, [pid]⟩ =>
        if h : rk < N * L then
          if pid < rs612NumReaders tma rows cols mode then
            rs612Segment tma ⟨rk, h⟩ rows cols mode pid
          else idle a
        else idle a
      | _ => idle a,
     fun _ _ => .finish⟩
  start a := if rs612IsActive N L tma rows cols mode a then some () else none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Initial-state contract for `rs612ReaderLaunch`: every rank `r` has its `L`
intra-node scatter slices placed in physical `"scatter"` memory. -/
def RS612ValidInit {N L : Nat} (rows cols : Nat) (init : DistState)
    (words : Fin (N * L) → Fin L → Fin (rows * cols) → Word) : Prop :=
  ∀ (r : Fin (N * L)) (q : Fin L) (j : Fin (rows * cols)),
    readBF16 (init.cell (rs612Slot r q (rows * cols) j)) = some (words r q j)

private def rs612AllAgents (N L : Nat) (tma : Bool) (rows cols : Nat) (mode : SmsMode) :
    List Agent :=
  (List.finRange (N * L)).flatMap fun r =>
    (List.range (rs612NumReaders tma rows cols mode)).map (rs612Actor r)

private theorem rs612IsActive_iff {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {a : Agent} :
    rs612IsActive N L tma rows cols mode a = Bool.true ↔
      ∃ (r : Fin (N * L)) (pid : Nat),
        pid < rs612NumReaders tma rows cols mode ∧ a = rs612Actor r pid := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pids⟩
    rcases pids with _ | ⟨pid, _ | ⟨_, _⟩⟩
    · simp [rs612IsActive, rs612Actor]
    · simp only [rs612IsActive, decide_eq_true_eq, rs612Actor]
      constructor
      · rintro ⟨hr, hp⟩; exact ⟨⟨rk, hr⟩, pid, hp, rfl⟩
      · rintro ⟨⟨rk', hr'⟩, pid', hp', heq⟩
        cases heq
        exact ⟨hr', hp'⟩
    · simp [rs612IsActive, rs612Actor]
  | rank _ | group _ _ | thread _ _ _ =>
    simp [rs612IsActive, rs612Actor]

private theorem mem_rs612AllAgents_iff {N L : Nat} {tma : Bool} {rows cols : Nat}
    {mode : SmsMode} {a : Agent} :
    a ∈ rs612AllAgents N L tma rows cols mode ↔
      rs612IsActive N L tma rows cols mode a = Bool.true := by
  rw [rs612IsActive_iff]
  unfold rs612AllAgents
  simp only [List.mem_flatMap, List.mem_finRange, true_and, List.mem_map, List.mem_range, eq_comm]

private theorem rs612Actor_inj {N L : Nat} {r₁ r₂ : Fin (N * L)} {pid₁ pid₂ : Nat}
    (h : rs612Actor r₁ pid₁ = rs612Actor r₂ pid₂) : r₁ = r₂ ∧ pid₁ = pid₂ := by
  have hr : r₁ = r₂ := Fin.ext (by simpa [rs612Actor] using congrArg Agent.rankOf h)
  have hp := congrArg (fun a => a.cta?.map (·.pid)) h
  simp [rs612Actor, Agent.cta?] at hp
  exact ⟨hr, hp⟩

/-- Reachable-state invariant for `rs612ReaderLaunch`. -/
private structure RS612Inv {N L : Nat} (tma : Bool) (rows cols : Nat) (mode : SmsMode)
    (init : DistState) (words : Fin (N * L) → Fin L → Fin (rows * cols) → Word)
    (s : Config Unit) : Prop where
  pendingEmpty : s.pending = []
  traceEmpty : s.trace = []
  pcValid : ∀ a, s.pc a ≠ none →
    rs612IsActive N L tma rows cols mode a = Bool.true ∧ s.pc a = some (.ready ())
  histShape : ∀ occ ∈ s.history, ∃ (r : Fin (N * L)) (pid : Nat),
    pid < rs612NumReaders tma rows cols mode ∧
    occ = .segment (rs612Actor r pid) (rs612Reads r (rows * cols))
      (rs612Writes tma r rows cols mode pid)
  histUnique : ∀ (i j : Nat) (x y : Occurrence), i < j → s.history[i]? = some x → s.history[j]? = some y →
    x.owner ≠ y.owner
  histDone : ∀ (x : Occurrence), x ∈ s.history → s.pc x.owner = none
  scatterPreserved : ∀ (r : Fin (N * L)) (q : Fin L) (j : Fin (rows * cols)),
    s.mem.cell (rs612Slot r q (rows * cols) j) = init.cell (rs612Slot r q (rows * cols) j)
  writtenCorrect : ∀ (r : Fin (N * L)) (v : Coordinate rows cols),
    s.pc (rs612Actor r (rs612Owner tma mode v)) = none →
    readBF16 (s.mem.cell (rs612Output r (offset v))) =
      some (addWords ((senders (localRank r)).map fun q => words r q (index v)))
  frame : ∀ p, (∀ (r : Fin (N * L)) (v : Coordinate rows cols), p ≠ rs612Output r (offset v)) →
    s.mem.cell p = init.cell p

private theorem rs612Inv_init {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) :
    RS612Inv tma rows cols mode init words
      ((rs612ReaderLaunch N L tma rows cols mode w).initial init) := by
  refine ⟨rfl, rfl, ?_, ?_, ?_, ?_, fun _ _ _ => rfl, ?_, fun _ _ => rfl⟩
  · intro a hne
    simp only [Launch.initial, rs612ReaderLaunch] at hne
    cases ha : rs612IsActive N L tma rows cols mode a
    · simp [ha] at hne
    · simp [Launch.initial, rs612ReaderLaunch, ha]
  · intro occ h; cases h
  · intro i j x y _ hx; simp [Launch.initial] at hx
  · intro x h; cases h
  · intro r v hnone
    have hact : rs612IsActive N L tma rows cols mode (rs612Actor r (rs612Owner tma mode v)) =
        Bool.true :=
      rs612IsActive_iff.mpr ⟨r, rs612Owner tma mode v, rs612_owner_lt_numReaders tma hvalid v, rfl⟩
    simp [Launch.initial, rs612ReaderLaunch, hact] at hnone

private theorem rs612Inv_step {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words)
    {s u : Config Unit} {ch : Choice} (inv : RS612Inv tma rows cols mode init words s)
    (hstep : step (rs612ReaderLaunch N L tma rows cols mode w) s ch u) :
    RS612Inv tma rows cols mode init words u := by
  cases hstep with
  | @segment a pc seg mem atPC code _ _ success =>
    have ⟨hact, _⟩ := inv.pcValid a (by rw [atPC]; simp)
    obtain ⟨r, pid, hpid, rfl⟩ := rs612IsActive_iff.mp hact
    have hseg : seg = rs612Segment tma r rows cols mode pid := by
      rw [code]; simp [rs612ReaderLaunch, rs612Actor, r.isLt, hpid]
    subst hseg
    have hplaced : ∀ (q : Fin L) (j : Fin (rows * cols)),
        readBF16 (s.mem.cell (rs612Slot r q (rows * cols) j)) = some (words r q j) := by
      intro q j; rw [inv.scatterPreserved r q j]; exact hinit r q j
    obtain ⟨val, hval, hval_at⟩ := rs612_readerValues_of_slices hvalid hpid r s.mem (words r) hplaced
    rw [rs612Segment_run_eq, hval, Option.map_some, Option.some.injEq] at success
    subst success
    have hnext : ((rs612ReaderLaunch N L tma rows cols mode w).program (rs612Actor r pid)).next pc s.mem =
        .finish := rfl
    have htr' : ({ s with
        mem := paintState s.mem (rs612Writes tma r rows cols mode pid) val
        history := s.history ++ [.segment (rs612Actor r pid)
          ((rs612Segment tma r rows cols mode pid).reads s.mem)
          ((rs612Segment tma r rows cols mode pid).writes s.mem)]
        pc := Function.update s.pc (rs612Actor r pid)
          (((rs612ReaderLaunch N L tma rows cols mode w).program (rs612Actor r pid)).next pc s.mem).cursor } : Config Unit).trace = [] := by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.append_nil]
      exact inv.traceEmpty
    refine ⟨inv.pendingEmpty, htr', ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro b hne
      dsimp only at hne
      rw [hnext] at hne
      by_cases hba : b = rs612Actor r pid
      · subst hba; simp [Next.cursor] at hne
      · rw [Function.update_of_ne hba] at hne
        have ⟨hb_act, hb_pc⟩ := inv.pcValid b hne
        exact ⟨hb_act, by dsimp only; rw [hnext, Function.update_of_ne hba]; exact hb_pc⟩
    · intro occ hocc
      rcases List.mem_append.mp hocc with hpre | hnew
      · exact inv.histShape occ hpre
      · rw [List.mem_singleton] at hnew
        subst hnew
        exact ⟨r, pid, hpid, rfl⟩
    · intro i j x y hlt hx hy
      dsimp only at hx hy
      by_cases hj : j < s.history.length
      · rw [List.getElem?_append_left (lt_trans hlt hj)] at hx
        rw [List.getElem?_append_left hj] at hy
        exact inv.histUnique i j x y hlt hx hy
      · have hj_eq : j = s.history.length := by
          have := (List.getElem?_eq_some_iff.mp hy).1
          rw [List.length_append, List.length_singleton] at this
          omega
        subst hj_eq
        rw [List.getElem?_append_left hlt] at hx
        rw [List.getElem?_append_right le_rfl, Nat.sub_self, List.getElem?_cons_zero,
          Option.some.injEq] at hy
        subst hy
        have hdone := inv.histDone x (List.mem_of_getElem? hx)
        intro heq
        change x.owner = rs612Actor r pid at heq
        rw [heq, atPC] at hdone
        cases hdone
    · intro x hx
      dsimp only
      rw [hnext]
      rcases List.mem_append.mp hx with hpre | hnew
      · by_cases hxa : x.owner = rs612Actor r pid
        · rw [hxa]; exact Function.update_self ..
        · rw [Function.update_of_ne hxa]; exact inv.histDone x hpre
      · rw [List.mem_singleton] at hnew
        subst hnew
        exact Function.update_self ..
    · intro r' q j
      have hnot : rs612Slot r' q (rows * cols) j ∉ rs612Writes tma r rows cols mode pid := by
        rintro ⟨_, _, heq⟩
        exact (by decide : ("scatter" : RegionName) ≠ "rs_out") (congrArg Addr.region heq)
      simp only [paintState, if_neg hnot]
      exact inv.scatterPreserved r' q j
    · intro r' v hnone
      dsimp only at hnone
      rw [hnext] at hnone
      by_cases hsame : rs612Actor r' (rs612Owner tma mode v) = rs612Actor r pid
      · obtain ⟨hr', hpidEq⟩ := rs612Actor_inj hsame
        subst hr'
        have hmem : rs612Output r' (offset v) ∈ rs612Writes tma r' rows cols mode pid :=
          ⟨v, hpidEq, rfl⟩
        simp only [paintState, if_pos hmem, hval_at v hpidEq, read_written_word]
      · rw [Function.update_of_ne hsame] at hnone
        have hnot : rs612Output r' (offset v) ∉ rs612Writes tma r rows cols mode pid := by
          intro hmem
          have hown : rs612Output r' (offset v) ∈
              rs612Writes tma r' rows cols mode (rs612Owner tma mode v) := ⟨v, rfl, rfl⟩
          obtain ⟨hr, hp⟩ := rs612_writes_disjoint tma rows cols mode hown hmem
          exact hsame (by rw [hr, hp])
        simp only [paintState, if_neg hnot]
        exact inv.writtenCorrect r' v hnone
    · intro p hout
      have hnot : p ∉ rs612Writes tma r rows cols mode pid := by
        rintro ⟨v, _, rfl⟩; exact hout r v rfl
      simp only [paintState, if_neg hnot]
      exact inv.frame p hout
  | @fire a _ _ _ _ _ atPC _ _ =>
    have ⟨_, hready⟩ := inv.pcValid a (by rw [atPC]; simp)
    rw [atPC] at hready; cases hready
  | @deliver pre _ _ _ _ hout _ _ _ _ _ _ =>
    rw [inv.pendingEmpty] at hout
    cases pre <;> cases hout

private theorem rs612Inv_run_from {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words)
    {s f : Config Unit} {cs : Schedule}
    (run : Run (rs612ReaderLaunch N L tma rows cols mode w) s cs f)
    (inv : RS612Inv tma rows cols mode init words s) :
    RS612Inv tma rows cols mode init words f := by
  induction run with
  | nil => exact inv
  | cons mv _ ih => exact ih (rs612Inv_step hvalid hinit inv mv)

private theorem rs612Inv_run {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words)
    {cs : Schedule} {f : Config Unit}
    (run : Run (rs612ReaderLaunch N L tma rows cols mode w)
      ((rs612ReaderLaunch N L tma rows cols mode w).initial init) cs f) :
    RS612Inv tma rows cols mode init words f :=
  rs612Inv_run_from hvalid hinit run (rs612Inv_init hvalid)

private def RS612HistShape (N L : Nat) (tma : Bool) (rows cols : Nat) (mode : SmsMode)
    (f : Config Unit) : Prop :=
  f.pending = [] ∧ f.trace = [] ∧
    (∀ a, f.pc a ≠ none → rs612IsActive N L tma rows cols mode a = Bool.true ∧ f.pc a = some (Cursor.ready ())) ∧
    ∀ x ∈ f.history, ∃ a R W, x = .segment a R W ∧ rs612IsActive N L tma rows cols mode a = Bool.true

private theorem rs612Launch_hist_step {N L : Nat} {tma : Bool} {rows cols : Nat}
    {mode : SmsMode} {w : CellWrites} {s u : Config Unit} {ch : Choice}
    (hs : RS612HistShape N L tma rows cols mode s)
    (mv : step (rs612ReaderLaunch N L tma rows cols mode w) s ch u) :
    RS612HistShape N L tma rows cols mode u := by
  obtain ⟨hp, ht, hpc, hhist⟩ := hs
  cases mv with
  | @segment a pc seg mem atPC _ _ _ _ =>
    have ⟨hact, _⟩ := hpc a (by rw [atPC]; simp)
    have htr' : ({ s with
        mem := mem
        history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
        pc := Function.update s.pc a (((rs612ReaderLaunch N L tma rows cols mode w).program a).next pc s.mem).cursor } : Config Unit).trace = [] := by
      simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.append_nil]
      exact ht
    refine ⟨hp, htr', ?_, ?_⟩
    · intro b hne
      dsimp only at hne
      by_cases hba : b = a
      · subst hba; simp [rs612ReaderLaunch, Next.cursor] at hne
      · rw [Function.update_of_ne hba] at hne
        have ⟨hb_act, hb_pc⟩ := hpc b hne
        exact ⟨hb_act, by dsimp only; rw [Function.update_of_ne hba]; exact hb_pc⟩
    · intro x hx
      rcases List.mem_append.mp hx with hpre | hnew
      · exact hhist x hpre
      · rw [List.mem_singleton] at hnew; subst hnew; exact ⟨a, _, _, rfl, hact⟩
  | @fire a _ _ _ _ _ atPC _ _ =>
    have ⟨_, hr⟩ := hpc a (by rw [atPC]; simp)
    rw [atPC] at hr; cases hr
  | @deliver pre _ _ _ _ hout _ _ _ _ _ _ =>
    rw [hp] at hout
    cases pre <;> cases hout

private theorem rs612Launch_hist_from {N L : Nat} {tma : Bool} {rows cols : Nat}
    {mode : SmsMode} {w : CellWrites} {s f : Config Unit} {cs : Schedule}
    (run : Run (rs612ReaderLaunch N L tma rows cols mode w) s cs f)
    (hs : RS612HistShape N L tma rows cols mode s) :
    RS612HistShape N L tma rows cols mode f := by
  induction run with
  | nil => exact hs
  | cons mv _ ih => exact ih (rs612Launch_hist_step hs mv)

/-- Purely structural history invariant independent of initial state (for `SoundLaunch`). -/
private theorem rs612Launch_hist_segments {N L : Nat} {tma : Bool} {rows cols : Nat}
    {mode : SmsMode} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config Unit}
    (run : Run (rs612ReaderLaunch N L tma rows cols mode w)
      ((rs612ReaderLaunch N L tma rows cols mode w).initial init) cs f) :
    RS612HistShape N L tma rows cols mode f := by
  apply rs612Launch_hist_from run
  refine ⟨rfl, rfl, ?_, fun _ h => (List.not_mem_nil h).elim⟩
  intro a hne
  simp only [Launch.initial, rs612ReaderLaunch] at hne
  cases ha : rs612IsActive N L tma rows cols mode a
  · simp [ha] at hne
  · exact ⟨rfl, by simp [Launch.initial, rs612ReaderLaunch, ha]⟩

private theorem idle_sound (a : Agent) : (idle a).FootprintSound := by
  constructor
  · intro s t h p _; cases h; rfl
  · intro s t h; cases h
    refine ⟨⟨s.view a, ?_⟩, fun b _ _ => rfl⟩
    cases a with
    | rank _ => rfl
    | cta c => simp [idle, DistState.setView, DistState.view, DistState.setBlock_block]
    | group c g => simp [idle, DistState.setView, DistState.view, DistState.setSubView_subView]
    | thread c g t => simp [idle, DistState.setView, DistState.view, DistState.setSubView_subView]
  · intro s t _ loc
    exact ⟨rfl, rfl, fun s' h => by cases h; exact ⟨t, rfl, fun _ hp => hp.elim, loc⟩⟩

/-- `rs612ReaderLaunch` satisfies `SoundLaunch` unconditionally for all `N, L, tma,
rows, cols, mode, w`. -/
theorem rs612_launch_sound (N L : Nat) (tma : Bool) (rows cols : Nat) (mode : SmsMode)
    (w : CellWrites) :
    SoundLaunch (rs612ReaderLaunch N L tma rows cols mode w) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a pc s t _ _; rfl
  · intro a pc
    cases a with
    | cta c =>
      rcases c with ⟨rk, pids⟩
      rcases pids with _ | ⟨pid, _ | ⟨_, _⟩⟩
      · exact idle_sound _
      · simp only [rs612ReaderLaunch]
        split
        · split
          · exact rs612_segment_footprint tma ⟨rk, _⟩ rows cols mode pid
          · exact idle_sound _
        · exact idle_sound _
      · exact idle_sound _
    | rank _ | group _ _ | thread _ _ _ =>
      exact idle_sound _
  · intro a c hstart hcta
    cases a with
    | cta c' =>
      cases Option.some.inj hcta
      rcases c with ⟨rk, pids⟩
      rcases pids with _ | ⟨pid, _ | ⟨_, _⟩⟩
      · simp [rs612ReaderLaunch, rs612IsActive] at hstart
      · rfl
      · simp [rs612ReaderLaunch, rs612IsActive] at hstart
    | rank _ => simp [Agent.cta?] at hcta
    | group _ _ => simp [rs612ReaderLaunch, rs612IsActive] at hstart
    | thread _ _ _ => simp [rs612ReaderLaunch, rs612IsActive] at hstart
  · intro a pc s h t k heq; simp [rs612ReaderLaunch] at heq
  · intro s sched f run x hx y hy a hpx hpy
    obtain ⟨_, _, _, hhist⟩ := rs612Launch_hist_segments run
    obtain ⟨ax, Rx, Wx, rfl, _⟩ := hhist x hx
    obtain ⟨ay, Ry, Wy, rfl, hacty⟩ := hhist y hy
    simp [Occurrence.program?] at hpx hpy
    subst hpx; subst hpy
    left
    cases ay with
    | cta c => simp [Occurrence.owner, Agent.within, Agent.cta?]
    | rank _ | group _ _ | thread _ _ _ => simp [rs612IsActive] at hacty
  · intro s sched f run x hx y hy c g t hox _ a b hpx hpy
    obtain ⟨_, _, _, hhist⟩ := rs612Launch_hist_segments run
    obtain ⟨ax, Rx, Wx, rfl, hact⟩ := hhist x hx
    simp [Occurrence.owner] at hox
    subst hox
    simp [rs612IsActive] at hact
  · intro s sched f run pre x post htr
    obtain ⟨_, htrEmpty, _, _⟩ := rs612Launch_hist_segments run
    rw [htrEmpty] at htr
    have := congrArg List.length htr
    simp at this

/-- All concurrent `RS:612` reader CTAs are data-race free on every reachable run. -/
theorem rs612_launch_drf {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words) :
    DRF (rs612ReaderLaunch N L tma rows cols mode w) init := by
  intro cs f run
  have inv := rs612Inv_run hvalid hinit run
  rintro ⟨i, j, x, y, p, kx, ky, mx, my, hlt, hx, hy, hax, hay, hwrite, _, _⟩
  obtain ⟨r₁, pid₁, _, rfl⟩ := inv.histShape x (List.mem_of_getElem? hx)
  obtain ⟨r₂, pid₂, _, rfl⟩ := inv.histShape y (List.mem_of_getElem? hy)
  have hne : rs612Actor r₁ pid₁ ≠ rs612Actor r₂ pid₂ := inv.histUnique i j _ _ hlt hx hy
  cases kx <;> cases mx <;> simp [Occurrence.access] at hax
  · cases ky <;> cases my <;> simp [Occurrence.access] at hay
    · simp [AccessKind.writes] at hwrite
    · obtain ⟨_, hr, _⟩ := hax
      obtain ⟨_, _, rfl⟩ := hay
      exact (by decide : ("rs_out" : RegionName) ≠ "scatter") hr
  · cases ky <;> cases my <;> simp [Occurrence.access] at hay
    · obtain ⟨_, _, rfl⟩ := hax
      obtain ⟨_, hr, _⟩ := hay
      exact (by decide : ("rs_out" : RegionName) ≠ "scatter") hr
    · obtain ⟨hr, hp⟩ := rs612_writes_disjoint tma rows cols mode hax hay
      exact hne (by rw [hr, hp])

/-- No reachable state of `rs612ReaderLaunch` faults. -/
theorem rs612_launch_no_fault {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words)
    {cs : Schedule} {f : Config Unit}
    (run : Run (rs612ReaderLaunch N L tma rows cols mode w)
      ((rs612ReaderLaunch N L tma rows cols mode w).initial init) cs f) :
    ¬ Fault (rs612ReaderLaunch N L tma rows cols mode w) f := by
  have inv := rs612Inv_run hvalid hinit run
  rintro (⟨a, cur, hpc, hnostep, _⟩ | ⟨o, ho, _⟩)
  · have ⟨hact, hready⟩ := inv.pcValid a (by rw [hpc]; simp)
    rw [hpc] at hready; cases Option.some.inj hready
    obtain ⟨r, pid, hpid, rfl⟩ := rs612IsActive_iff.mp hact
    have hplaced : ∀ (q : Fin L) (j : Fin (rows * cols)),
        readBF16 (f.mem.cell (rs612Slot r q (rows * cols) j)) = some (words r q j) := by
      intro q j; rw [inv.scatterPreserved r q j]; exact hinit r q j
    obtain ⟨val, hval, _⟩ := rs612_readerValues_of_slices hvalid hpid r f.mem (words r) hplaced
    let seg := rs612Segment tma r rows cols mode pid
    have hcode : ((rs612ReaderLaunch N L tma rows cols mode w).program (rs612Actor r pid)).segment () = seg := by
      simp [rs612ReaderLaunch, rs612Actor, r.isLt, hpid, seg]
    have hrunSeg : seg.run f.mem = some (paintState f.mem (rs612Writes tma r rows cols mode pid) val) := by
      rw [rs612Segment_run_eq, hval]; rfl
    have hown : seg.agent = rs612Actor r pid := rfl
    have hacc : ∀ p ∈ seg.reads f.mem ∪ seg.writes f.mem,
        AccessibleAt (rs612ReaderLaunch N L tma rows cols mode w).symm (rs612Actor r pid) p ∧
          ¬ InFlight f.trace p := by
      intro p hp
      refine ⟨?_, ?_⟩
      · rcases hp with hR | hW
        · simp [AccessibleAt, Accessible, hR.1, rs612Actor, Agent.rankOf]
        · obtain ⟨_, _, rfl⟩ := hW
          simp [AccessibleAt, Accessible, rs612Output, rs612Actor, Agent.rankOf]
      · rintro ⟨t, hpos, _⟩
        simp [Transfer.pending, inv.traceEmpty] at hpos
    exact hnostep ⟨_, step.segment hpc hcode.symm hown hacc hrunSeg⟩
  · rw [inv.pendingEmpty] at ho; cases ho

private theorem rs612_extend_from_inv {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words)
    (n : Nat) :
    ∀ (f : Config Unit), RS612Inv tma rows cols mode init words f →
      ((rs612AllAgents N L tma rows cols mode).filter fun a => (f.pc a).isSome).length ≤ n →
      ∃ rest g, Run (rs612ReaderLaunch N L tma rows cols mode w) f rest g ∧ Complete g := by
  induction n with
  | zero =>
    intro f inv hlen
    have hzero : ((rs612AllAgents N L tma rows cols mode).filter fun a => (f.pc a).isSome) = [] :=
      List.eq_nil_of_length_eq_zero (Nat.le_zero.mp hlen)
    refine ⟨[], f, .nil f, ?_, fun _ ho => by rw [inv.pendingEmpty] at ho; cases ho⟩
    intro a
    by_contra hne
    have ⟨hact, hready⟩ := inv.pcValid a hne
    have hmem : a ∈ (rs612AllAgents N L tma rows cols mode).filter fun a => (f.pc a).isSome :=
      List.mem_filter.mpr ⟨mem_rs612AllAgents_iff.mpr hact, by simp [hready]⟩
    rw [hzero] at hmem; cases hmem
  | succ n ih =>
    intro f inv hlen
    by_cases hdone : ∀ a, f.pc a = none
    · exact ⟨[], f, .nil f, hdone, fun _ ho => by rw [inv.pendingEmpty] at ho; cases ho⟩
    · have hex : ∃ a, f.pc a ≠ none := Classical.not_forall.mp hdone
      obtain ⟨a, hne⟩ := hex
      have ⟨hact, hready⟩ := inv.pcValid a hne
      obtain ⟨r, pid, hpid, rfl⟩ := rs612IsActive_iff.mp hact
      have hplaced : ∀ (q : Fin L) (j : Fin (rows * cols)),
          readBF16 (f.mem.cell (rs612Slot r q (rows * cols) j)) = some (words r q j) := by
        intro q j; rw [inv.scatterPreserved r q j]; exact hinit r q j
      obtain ⟨val, hval, _⟩ := rs612_readerValues_of_slices hvalid hpid r f.mem (words r) hplaced
      let seg := rs612Segment tma r rows cols mode pid
      have hcode : ((rs612ReaderLaunch N L tma rows cols mode w).program (rs612Actor r pid)).segment () = seg := by
        simp [rs612ReaderLaunch, rs612Actor, r.isLt, hpid, seg]
      have hrunSeg : seg.run f.mem = some (paintState f.mem (rs612Writes tma r rows cols mode pid) val) := by
        rw [rs612Segment_run_eq, hval]; rfl
      have hown : seg.agent = rs612Actor r pid := rfl
      have hacc : ∀ p ∈ seg.reads f.mem ∪ seg.writes f.mem,
          AccessibleAt (rs612ReaderLaunch N L tma rows cols mode w).symm (rs612Actor r pid) p ∧
            ¬ InFlight f.trace p := by
        intro p hp
        refine ⟨?_, ?_⟩
        · rcases hp with hR | hW
          · simp [AccessibleAt, Accessible, hR.1, rs612Actor, Agent.rankOf]
          · obtain ⟨_, _, rfl⟩ := hW
            simp [AccessibleAt, Accessible, rs612Output, rs612Actor, Agent.rankOf]
        · rintro ⟨t, hpos, _⟩
          simp [Transfer.pending, inv.traceEmpty] at hpos
      let u : Config Unit :=
        { f with
          mem := paintState f.mem (rs612Writes tma r rows cols mode pid) val
          history := f.history ++ [.segment (rs612Actor r pid) (seg.reads f.mem) (seg.writes f.mem)]
          pc := Function.update f.pc (rs612Actor r pid)
            (((rs612ReaderLaunch N L tma rows cols mode w).program (rs612Actor r pid)).next () f.mem).cursor }
      have mv : step (rs612ReaderLaunch N L tma rows cols mode w) f (.agent (rs612Actor r pid)) u :=
        step.segment hready hcode.symm hown hacc hrunSeg
      have invU : RS612Inv tma rows cols mode init words u := rs612Inv_step hvalid hinit inv mv
      have hdec : ((rs612AllAgents N L tma rows cols mode).filter fun b => (u.pc b).isSome).length <
          ((rs612AllAgents N L tma rows cols mode).filter fun b => (f.pc b).isSome).length := by
        have hmem_a : rs612Actor r pid ∈ rs612AllAgents N L tma rows cols mode :=
          mem_rs612AllAgents_iff.mpr hact
        have hsub : ∀ (xs : List Agent),
            (xs.filter fun b => (u.pc b).isSome).length ≤ (xs.filter fun b => (f.pc b).isSome).length ∧
            (rs612Actor r pid ∈ xs →
              (xs.filter fun b => (u.pc b).isSome).length < (xs.filter fun b => (f.pc b).isSome).length) := by
          intro xs
          induction xs with
          | nil => exact ⟨le_rfl, fun h => (List.not_mem_nil h).elim⟩
          | cons b bs ihb =>
            by_cases hb : b = rs612Actor r pid
            · subst hb
              have hfu : (u.pc (rs612Actor r pid)).isSome = Bool.false := by
                change ((Function.update f.pc (rs612Actor r pid) none) (rs612Actor r pid)).isSome = Bool.false
                simp
              have hff : (f.pc (rs612Actor r pid)).isSome = Bool.true := by simp [hready]
              simp only [List.filter_cons, hfu, hff, ↓reduceIte, Bool.false_eq_true, List.length_cons]
              exact ⟨Nat.le_succ_of_le ihb.1, fun _ => Nat.lt_succ_of_le ihb.1⟩
            · have hsame : (u.pc b).isSome = (f.pc b).isSome := by
                change ((Function.update f.pc (rs612Actor r pid) none) b).isSome = (f.pc b).isSome
                rw [Function.update_of_ne hb]
              simp only [List.filter_cons, hsame]
              split
              · simp only [List.length_cons]
                refine ⟨Nat.succ_le_succ ihb.1, fun h => ?_⟩
                rcases List.mem_cons.mp h with hEq | hIn
                · exact (hb hEq.symm).elim
                · exact Nat.succ_lt_succ (ihb.2 hIn)
              · refine ⟨ihb.1, fun h => ?_⟩
                rcases List.mem_cons.mp h with hEq | hIn
                · exact (hb hEq.symm).elim
                · exact ihb.2 hIn
        exact (hsub _).2 hmem_a
      obtain ⟨rest, g, hrest, hcomp⟩ := ih u invU (by omega)
      exact ⟨.agent (rs612Actor r pid) :: rest, g, .cons mv hrest, hcomp⟩

/-- Every reachable prefix of `rs612ReaderLaunch` extends to a completed state. -/
theorem rs612_launch_can_complete {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words) :
    CanCompleteFromEveryPrefix (rs612ReaderLaunch N L tma rows cols mode w) init := by
  intro cs f run
  have inv := rs612Inv_run hvalid hinit run
  exact rs612_extend_from_inv hvalid hinit _ f inv le_rfl

/-- `rs612ReaderLaunch` has a race-free completing schedule. -/
theorem rs612_launch_completes {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words) :
    Completes (rs612ReaderLaunch N L tma rows cols mode w) init := by
  obtain ⟨cs, f, run, done⟩ := rs612_launch_can_complete hvalid hinit [] _ (.nil _)
  exact ⟨cs, f, run, done, rs612_launch_drf hvalid hinit cs f run⟩

/-- Signed (#2621, owner list 81 item 8, 2026-12-25; FrozenStatements data row 465, a tutorial row
outside the main result).
**Concurrent all-CTA `RS:612` reader judgment (`ImplementsAll` + `CanCompleteFromEveryPrefix`
+ `Completes`):** for ALL `N, L`, `tma : Bool`, `rows, cols`, ANY valid `SmsMode`
(`unbounded` for `step = N - 1`, or `capped sms` with `0 < sms` for `step < N - 1`,
including default `15`), `rs612ReaderLaunch` is sound, race-free, fault-free,
deadlock-free, completes, preserves every address outside `rs612Output`, and
writes at every `(r, v)` the exact BF16 rotated sum matching `T06.Nodes.Grid`
at `transposeRank r`. -/
theorem rs612_launch_implements_all {N L : Nat} {tma : Bool} {rows cols : Nat} {mode : SmsMode}
    {w : CellWrites} {init : DistState} {words : Fin (N * L) → Fin L → Fin (rows * cols) → Word}
    (hvalid : mode.Valid) (hinit : RS612ValidInit rows cols init words) :
    let l := rs612ReaderLaunch N L tma rows cols mode w
    ImplementsAll l init (fun f =>
      (∀ (r : Fin (N * L)) (v : Coordinate rows cols),
        readBF16 (f.mem.cell (rs612Output r (offset v))) =
          some (addWords ((senders (localRank r)).map fun q => words r q (index v)))) ∧
      (∀ p, (∀ (r : Fin (N * L)) (v : Coordinate rows cols), p ≠ rs612Output r (offset v)) →
        f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init := by
  dsimp only
  refine ⟨⟨⟨rs612_launch_sound N L tma rows cols mode w,
    rs612_launch_drf hvalid hinit,
    fun _ _ run => rs612_launch_no_fault hvalid hinit run⟩,
    fun _ _ run done => ?_⟩,
    rs612_launch_can_complete hvalid hinit,
    rs612_launch_completes hvalid hinit⟩
  have inv := rs612Inv_run hvalid hinit run
  exact ⟨fun r v => inv.writtenCorrect r v (done.1 _), inv.frame⟩

/-! ### Part 8: Concrete non-vacuity witness (`N = 2, L = 2`, both `step = 0` (`capped 15`) and `step = 1` (`unbounded`), both `tma = false` and `tma = true`) -/

private def witnessWord (n : Nat) : Word :=
  FP.round .bf16 .ieeeValue (n : Rat)

private def witnessWords : Fin 4 → Fin 2 → Fin 1 → Word :=
  fun r q _ => witnessWord (r.val * 3 + q.val + 1)

private def witnessInitPhys : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    match p.space, p.region with
    | .global rk, "scatter" =>
      if hr : rk < 4 then
        if hq : p.offset < 2 then
          bf16Payload (witnessWords ⟨rk, hr⟩ ⟨p.offset, hq⟩ ⟨0, by decide⟩)
        else .of .nat 0
      else .of .nat 0
    | _, _ => .of .nat 0

private def witnessInitModel : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    match p.space, p.region with
    | .global rk, "p2p" =>
      if hr : rk < 4 then
        if hq : p.offset < 2 then
          bf16Payload (witnessWords (transposeRank (N := 2) (L := 2) ⟨rk, hr⟩) ⟨p.offset, hq⟩ ⟨0, by decide⟩)
        else .of .nat 0
      else .of .nat 0
    | _, _ => .of .nat 0

private theorem witness_phys_valid :
    RS612ValidInit (N := 2) (L := 2) 1 1 witnessInitPhys witnessWords := by
  intro r q j
  have hj : j = ⟨0, by decide⟩ := Fin.ext (by omega)
  subst hj
  have hq : q.val ≤ 1 := by omega
  simp [witnessInitPhys, rs612Slot, r.isLt, hq, read_written_word]

private theorem witness_model_valid (r : Fin 4) (q : Fin 2) (j : Fin 1) :
    readBF16 (witnessInitModel.cell
      (T06.Nodes.Readers.slot (N := 2) (L := 2) (transposeRank (N := 2) (L := 2) r) q 1 j)) =
      some (witnessWords r q j) := by
  have hj : j = ⟨0, by decide⟩ := Fin.ext (by omega)
  subst hj
  have ht := (transposeRank (N := 2) (L := 2) r).isLt
  have hinv := transposeRank_involutive (N := 2) (L := 2) r
  have hq : q.val ≤ 1 := by omega
  simp [witnessInitModel, T06.Nodes.Readers.slot, ht, hq, read_written_word, hinv]

/-- Concrete non-vacuity witness at `N = 2, L = 2, rows = 1, cols = 1` across
BOTH outer iterations (`step = 0` taking `rs612Mode 15 ⟨0, _⟩ = .capped 15`, and
`step = 1` taking `rs612Mode 15 ⟨1, _⟩ = .unbounded`) and BOTH dispatches
(`tma = false` and `tma = true`), producing completed race-free runs whose
output cells match `T06.Nodes.Readers` at `transposeRank r` on every rank. -/
theorem rs612_link_nonvacuity_witness (tma : Bool) (step : Fin 2) :
    let mode := rs612Mode 15 step
    let l := rs612ReaderLaunch 2 2 tma 1 1 mode VeriTile.Tests.FetchAddObservation.putCellWrites
    ∃ cs f,
      Run l (l.initial witnessInitPhys) cs f ∧
      Complete f ∧
      ¬ DataRace l f.history ∧
      ∀ r : Fin 4,
        let v : Coordinate 1 1 := (⟨0, by decide⟩, ⟨0, by decide⟩)
        ∃ valRS valT06,
          rs612ReaderValues (N := 2) (L := 2) tma r 1 1 mode (rs612Owner tma mode v)
            witnessInitPhys = some valRS ∧
          T06.Nodes.Readers.readerValues (N := 2) (L := 2) tma
            (transposeRank (N := 2) (L := 2) r) 1 1 (owner tma v) witnessInitModel = some valT06 ∧
          valRS (rs612Output (N := 2) (L := 2) r (offset v)) =
            valT06 (T06.Nodes.Readers.output (N := 2) (L := 2) (transposeRank (N := 2) (L := 2) r) (offset v)) ∧
          readBF16 (f.mem.cell (rs612Output (N := 2) (L := 2) r (offset v))) =
            some (addWords ((senders (localRank (N := 2) (L := 2) r)).map fun q =>
              witnessWords r q (index v))) := by
  have hvalid : (rs612Mode 15 step).Valid := by
    fin_cases step <;> simp [rs612Mode, SmsMode.Valid]
  have hall := rs612_launch_implements_all (N := 2) (L := 2) (tma := tma) (rows := 1) (cols := 1)
    (mode := rs612Mode 15 step) (w := VeriTile.Tests.FetchAddObservation.putCellWrites)
    hvalid witness_phys_valid
  obtain ⟨cs, f, hrun, hdone, hdrf⟩ := hall.2.2
  have hpost := (hall.1.2 cs f hrun hdone).1
  refine ⟨cs, f, hrun, hdone, hdrf, fun r => ?_⟩
  let v : Coordinate 1 1 := (⟨0, by decide⟩, ⟨0, by decide⟩)
  obtain ⟨valRS, valT06, hRS, hT06, heq⟩ :=
    rs612_output_eq_t06_readers (N := 2) (L := 2) (tma := tma) (rows := 1) (cols := 1)
      hvalid r v witnessInitPhys witnessInitModel (witnessWords r)
      (fun q j => witness_phys_valid r q j) (fun q j => witness_model_valid r q j)
  exact ⟨valRS, valT06, hRS, hT06, heq, hpost r v⟩

end

/-! ### Axiom & trust-assumption audits (all `none`) -/

#axiomsClean node_transposeRank
#axiomsClean localRank_transposeRank
#axiomsClean transposeRank_involutive
#axiomsClean relabelReaderAddr_slot
#axiomsClean relabelReaderAddr_output
#axiomsClean relabelReaderAgent_actor
#axiomsClean rs612_owner_lt_numReaders
#axiomsClean rs612_writes_disjoint
#axiomsClean rs612_segment_footprint
#axiomsClean rs612_non_tma_grid_differs_from_t06
#axiomsClean rs612_non_tma_owner_differs_from_t06
#axiomsClean rs612_tma_tile_grid_differs_from_t06
#axiomsClean rs612_tma_capped_stride_differs_from_t06
#axiomsClean rs612_unbounded_numReaders_eq_t06
#axiomsClean rs612_unbounded_owner_eq_t06
#axiomsClean rs612_unbounded_reads_relabel
#axiomsClean rs612_unbounded_writes_relabel
#axiomsClean rs612_unbounded_actor_relabel
#axiomsClean flat_output_sms
#axiomsClean flat_idle_sms
#axiomsClean k13_capped_rs612_output
#axiomsClean rs612_readerValues_of_slices
/--
info: Trust assumptions used by rs612_readerValues_of_slices:
  none
-/
#guard_msgs in
#print_trust_assumptions rs612_readerValues_of_slices

#axiomsClean rs612_output_eq_t06_readers
/--
info: Trust assumptions used by rs612_output_eq_t06_readers:
  none
-/
#guard_msgs in
#print_trust_assumptions rs612_output_eq_t06_readers

#axiomsClean rs612_unbounded_readerValues_eq_t06
/--
info: Trust assumptions used by rs612_unbounded_readerValues_eq_t06:
  none
-/
#guard_msgs in
#print_trust_assumptions rs612_unbounded_readerValues_eq_t06

#axiomsClean rs612_launch_sound
/--
info: Trust assumptions used by rs612_launch_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions rs612_launch_sound

#axiomsClean rs612_launch_drf
/--
info: Trust assumptions used by rs612_launch_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions rs612_launch_drf

#axiomsClean rs612_launch_no_fault
/--
info: Trust assumptions used by rs612_launch_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions rs612_launch_no_fault

#axiomsClean rs612_launch_implements_all
/--
info: Trust assumptions used by rs612_launch_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions rs612_launch_implements_all

#axiomsClean rs612_link_nonvacuity_witness
/--
info: Trust assumptions used by rs612_link_nonvacuity_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions rs612_link_nonvacuity_witness

end VeriTile.Bench.T08.RingReduceLink

#stmtSurfaceSubset VeriTile.Bench.T08.RingReduceLink.rs612_output_eq_t06_readers ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T06.Nodes.Readers.output,
   VeriTile.Bench.T06.Nodes.Readers.readerValues, VeriTile.Bench.T06.Nodes.Readers.slot,
   VeriTile.Bench.T06.ShardReaders.offset, VeriTile.Bench.T06.ShardReaders.owner,
   VeriTile.Bench.T06.readBF16, VeriTile.Bench.T08.RingReduceLink.SmsMode,
   VeriTile.Bench.T08.RingReduceLink.SmsMode.Valid, VeriTile.Bench.T08.RingReduceLink.rs612Output,
   VeriTile.Bench.T08.RingReduceLink.rs612Owner,
   VeriTile.Bench.T08.RingReduceLink.rs612ReaderValues,
   VeriTile.Bench.T08.RingReduceLink.rs612Slot, VeriTile.Bench.T08.RingReduceLink.transposeRank,
   VeriTile.Dist.Addr, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.T08.RingReduceLink.rs612_launch_implements_all ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T05.BF16.addWords,
   VeriTile.Bench.T06.Nodes.localRank, VeriTile.Bench.T06.ShardReaders.index,
   VeriTile.Bench.T06.ShardReaders.offset, VeriTile.Bench.T06.readBF16,
   VeriTile.Bench.T08.RingReduceLink.RS612ValidInit, VeriTile.Bench.T08.RingReduceLink.SmsMode,
   VeriTile.Bench.T08.RingReduceLink.SmsMode.Valid, VeriTile.Bench.T08.RingReduceLink.rs612Output,
   VeriTile.Bench.T08.RingReduceLink.rs612ReaderLaunch, VeriTile.Dist.Addr,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Machine.mem, VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Tests.T05Pilot.senders,
   VeriTile.Triton.MemCell]
