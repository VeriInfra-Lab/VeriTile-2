-- Source: bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py (new repaired device ring source, #1300 / #1314 option (b))
-- Licence: MIT
-- Changes: transcribed verbatim to Lean (`ring_reduce_scatter_fused_kernel`) with BF16/int64 CallSignature.
import bench.dist.tutorials.T08.Proofs.RingHandoffLaunch
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Triton.Semantics.Integer
import VeriTile.Meta.StatementAudit

/-!
# Tutorial 08: Repaired Device Ring Source & Per-CTA Single-Cut Exports (#1314, #1859)

Verbatim Lean compilation of `ring_reduce_scatter_fused_kernel` from
`bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py` (option (b) of `#1300` /
`#1314`: our own newly written single-CTA fused ring, not the upstream form from
pinned `Triton-distributed@7908e4ea`, not wired into the tutorial host path, and
not executed on a GPU) together with both:
- the per-CTA solo-execution correspondence check (`#1314`) relating its compiled
  `TritonDist.Body` to `RingHandoffLaunch.ringProg` and `RingHandoffLaunch.ringK21Seg`
  for all 4 ranks `r : Fin 4` at `N = 4` ranks, `grid = (1,)`, `N_cols = 2`,
  `BLOCK_SIZE = 2`, and
- the 15-cut single-step `Cursor.prepare` export (`ringCursor_prepare`, `#1859`) over
  arbitrary memory and local register guards (`RingInitEnv`, `RingLiveRegs`), consumed
  by `Proofs/K21RepairedRingLaunch.lean` to prove the launch-level theorems sitting
  beside the unchanged signed T08 rows (`179–185`).

What is proved (and what is not proved):
1. **Verbatim compilation (`ringReduceScatterFused`)**: the full Python body of
   `ring_reduce_scatter_fused_kernel` (including an inlined copy of the K21
   elementwise BF16 add loop from `add_continuous_kernel`, RS:182–191; no AST
   check compares that inlined copy directly against `K21.addContinuous`)
   elaborates directly to a `TritonDist.Body` under `with_triton_signature signature`.
   `check_sources.py` machine-checks AST and parameter-signature equality against
   `ring_reduce_scatter_repaired.py` plus `exact()` primitive text pins and 6
   built-in mutation controls.
2. **Flat-to-segmented address bijection (`toModelAddr` / `fromModelAddr`)**:
   the device kernel indexes contiguous flat buffers `"in"` and `"red"` by
   `segment * N` (required for NVSHMEM `symmAt` to translate `"red"[2*s + q]` to
   the same symmetric offset on `to_rank`), while `RingHandoffLaunch` names each
   segment as a distinct region `inReg s` / `redReg s` at offset `q`. `"out"`,
   `"in_flag"`, and `"red_flag"` share identical physical addresses.
3. **Per-CTA solo-execution event correspondence
   (`compiled_run_corresponds_to_ringProg`, `filter_map_expectedCompiledEvents`,
   `ringProg_emits_ringProgEvents`)**:
   for every rank `r : Fin 4` and arbitrary real BF16 memory values
   `inVals, redVals : Fin 4 → Bool → ℝ`, running `runCompiledBody` on
   `compiledRingBody` alone from `ringBlockState r mem` (resuming every wait
   group with `none` results, with memory changing only through this CTA's own
   stores, under `ringArgs r` which assumes `collectiveReady := fun _ => true`,
   `wholeCta := true`, and a fixed 4-byte `byteRange`) executes all 15 cuts to
   termination (`next = none`) and emits 14 events:
   - the 10 ring communication/synchronization events of `RingHandoffLaunch.ringProg r`
     (4 `waitInEmit r (segOf r k)`, 3 `waitRedEmit r (segOf r (k+1))`, and 3 `putEmit r h`
     under `mapEventToModel` — identical addresses, `Transfer` `src`/`dst`/`completion`/`nbi`,
     scopes, and memory orders), plus
   - 2 CTA-local `__syncthreads()` phase-barrier pairs on `.phase (ringCta r) 0`
     (stage 1 threshold `1`, stage 2 threshold `2`, 4 events total) inserted between
     the stage-1/2 K21 store and the subsequent block-collective `putmem_signal_nbi_block`,
     which are filtered out by `isCtaPhaseBarrier r` when matching barrier-free
     `RingHandoffLaunch.ringProg`.
4. **Compute-cut correspondence (`compiled_compute_matches_ringK21Seg`)**:
   for every rank `r : Fin 4`, every compute stage `k : Fin 3` (stages 1, 2, 3), and
   arbitrary real values `a0, a1, b0, b1 : ℝ`, the actual `List Stmt` extracted from
   the compiled `Body`'s stage-`(k + 1)` compute cut executes under S3 `Segment.ofStmts`
   with the exact read/write footprints (mapped via `toModelAddr`) and output values
   `a0 + b0, a1 + b1` (plus frame preservation) of `RingHandoffLaunch.ringK21Seg r k`
   and `K21.k21_run_two`.
5. **No launch-level compiled-body theorem**: no theorem in this file or its client
   states anything about a `Dist.Launch` whose ring agents execute `compiledRingBody`.
   `RingHandoff.ring_gemm_reduce_scatter` remains a theorem about `RingHandoffLaunch`
   (which runs `ringProg`, not `compiledRingBody`). Transferring that model theorem to
   `compiledRingBody` rests on an argument outside Lean (memory-value independence of
   emitted groups, dropping CTA-local barrier pairs, region-separation agreement of
   `toModelAddr`, and solo-to-interleaved execution).

All 5 headline theorems pass `#axiomsClean` and print `#print_trust_assumptions` = `none`.
-/

namespace VeriTile.Bench.T08.K21RepairedRing
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff
open scoped VeriTile.Dist.Frontend.TritonDist
open private Advance Advance.more Advance.cut
  visitWork visitNodes visitNode visitIterations visitSite Prefix.run stepPrefixCode stepPrefixStmt
  lowerSite lowerDL lowerShmem shmemEventWork singleton
  bytesAt scalarAddress operandAddress operandValue operandNat nvSignalOperand readOperand
  CallSite.operandType CallSite.checkedReading operandName
  from VeriTile.Dist.Frontend.TritonDist.Segments

/-- Typed call signature of `ring_reduce_scatter_fused_kernel`. -/
def signature : CallSignature where
  pointers := [
    ("input_ptr", .bf16),
    ("input_flag_ptr", .i64),
    ("symm_reduce_ptr", .bf16),
    ("symm_reduce_flag_ptr", .i64),
    ("output_ptr", .bf16)
  ]
  scalars := [("rank", .integer), ("num_ranks", .integer), ("N", .integer)]
  constexpr := ["BLOCK_SIZE"]

/-- Verbatim Lean compilation of `ring_reduce_scatter_fused_kernel` from
`bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py`. -/
def ringReduceScatterFused
    (input_ptr input_flag_ptr symm_reduce_ptr symm_reduce_flag_ptr output_ptr : RegionName)
    (BLOCK_SIZE : Nat) : Body :=
  with_triton_signature signature in triton {
    to_rank = (rank - 1 + num_ranks) % num_ranks
    pid = tl.program_id(axis=0)
    n_blocks = tl.cdiv(N, BLOCK_SIZE)
    num_pid = tl.num_programs(axis=0)
    for stage in range(num_ranks):
        segment = (rank + stage + 1) % num_ranks
        seg_off = segment * N
        in_seg_ptr = input_ptr + seg_off
        red_seg_ptr = symm_reduce_ptr + seg_off
        token = dl.wait(input_flag_ptr + segment, 1, scope="gpu", semantic="acquire", waitValue=1)
        in_seg_ptr = dl.consume_token(in_seg_ptr, token)
        if stage == 0:
            libshmem_device.putmem_signal_nbi_block(
                red_seg_ptr,
                in_seg_ptr,
                N * 2,
                symm_reduce_flag_ptr + segment,
                1,
                libshmem_device.NVSHMEM_SIGNAL_SET,
                to_rank,
            )
        else:
            libshmem_device.signal_wait_until(
                symm_reduce_flag_ptr + segment,
                libshmem_device.NVSHMEM_CMP_EQ,
                1,
            )
            if stage == num_ranks - 1:
                for n in range(pid, n_blocks, num_pid):
                    offs = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask = offs < N
                    lhs = tl.load(in_seg_ptr + offs, mask)
                    rhs = tl.load(red_seg_ptr + offs, mask)
                    tl.store(output_ptr + offs, lhs + rhs, mask)
            else:
                for n in range(pid, n_blocks, num_pid):
                    offs = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask = offs < N
                    lhs = tl.load(in_seg_ptr + offs, mask)
                    rhs = tl.load(red_seg_ptr + offs, mask)
                    tl.store(red_seg_ptr + offs, lhs + rhs, mask)
                __syncthreads()
                libshmem_device.putmem_signal_nbi_block(
                    red_seg_ptr,
                    red_seg_ptr,
                    N * 2,
                    symm_reduce_flag_ptr + segment,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_SET,
                    to_rank,
                )
  }

/-- Instantiated compiled `Body` at `BLOCK_SIZE = 2` with the canonical flat region names. -/
def compiledRingBody : Body :=
  ringReduceScatterFused "in" "in_flag" "red" "red_flag" "out" 2

/-! ## Flat-to-segmented address bijection -/

/-- Flat-buffer address of `(r, s, q)` in `input_ptr = "in"`. -/
def flatInAddr (r s : Fin 4) (q : Bool) : Addr :=
  ⟨.global r.val, "in", 2 * s.val + colOff q⟩

/-- Flat-buffer address of `(r, s, q)` in `symm_reduce_ptr = "red"`. -/
def flatRedAddr (r s : Fin 4) (q : Bool) : Addr :=
  ⟨.global r.val, "red", 2 * s.val + colOff q⟩

/-- Map a flat-buffer physical address (`N = 2` elements per segment in `"in"`/`"red"`)
to `RingHandoffLaunch`'s per-segment `Addr`. Identity on `"out"`, `"in_flag"`, `"red_flag"`,
and every other region. -/
def toModelAddr (p : Addr) : Addr :=
  if h1 : p.region = "in" ∧ p.offset < 8 then
    ⟨p.space, inReg ⟨p.offset / 2, by omega⟩, p.offset % 2⟩
  else if h2 : p.region = "red" ∧ p.offset < 8 then
    ⟨p.space, redReg ⟨p.offset / 2, by omega⟩, p.offset % 2⟩
  else p

/-- Inverse map from `RingHandoffLaunch`'s per-segment `Addr` to the flat-buffer address. -/
def fromModelAddr (p : Addr) : Addr :=
  if p.offset < 2 then
    match p.region with
    | ⟨"in0"⟩ => ⟨p.space, "in", p.offset⟩
    | ⟨"in1"⟩ => ⟨p.space, "in", 2 + p.offset⟩
    | ⟨"in2"⟩ => ⟨p.space, "in", 4 + p.offset⟩
    | ⟨"in3"⟩ => ⟨p.space, "in", 6 + p.offset⟩
    | ⟨"red0"⟩ => ⟨p.space, "red", p.offset⟩
    | ⟨"red1"⟩ => ⟨p.space, "red", 2 + p.offset⟩
    | ⟨"red2"⟩ => ⟨p.space, "red", 4 + p.offset⟩
    | ⟨"red3"⟩ => ⟨p.space, "red", 6 + p.offset⟩
    | _ => p
  else p

theorem toModelAddr_flatIn (r s : Fin 4) (q : Bool) :
    toModelAddr (flatInAddr r s q) = inAddr r s q := by
  fin_cases r <;> fin_cases s <;> cases q <;> rfl

theorem toModelAddr_flatRed (r s : Fin 4) (q : Bool) :
    toModelAddr (flatRedAddr r s q) = redAddr r s q := by
  fin_cases r <;> fin_cases s <;> cases q <;> rfl

theorem toModelAddr_out (r : Fin 4) (q : Bool) :
    toModelAddr (outAddr r q) = outAddr r q := by
  fin_cases r <;> cases q <;> rfl

theorem toModelAddr_inFlag (r s : Fin 4) :
    toModelAddr (inFlagAddr r s) = inFlagAddr r s := by
  fin_cases r <;> fin_cases s <;> rfl

theorem toModelAddr_redFlag (r s : Fin 4) :
    toModelAddr (redFlagAddr r s) = redFlagAddr r s := by
  fin_cases r <;> fin_cases s <;> rfl

theorem fromModelAddr_toModelAddr_flatIn (r s : Fin 4) (q : Bool) :
    fromModelAddr (toModelAddr (flatInAddr r s q)) = flatInAddr r s q := by
  fin_cases r <;> fin_cases s <;> cases q <;> rfl

theorem fromModelAddr_toModelAddr_flatRed (r s : Fin 4) (q : Bool) :
    fromModelAddr (toModelAddr (flatRedAddr r s q)) = flatRedAddr r s q := by
  fin_cases r <;> fin_cases s <;> cases q <;> rfl

theorem toModelAddr_fromModelAddr_in (r s : Fin 4) (q : Bool) :
    toModelAddr (fromModelAddr (inAddr r s q)) = inAddr r s q := by
  fin_cases r <;> fin_cases s <;> cases q <;> rfl

theorem toModelAddr_fromModelAddr_red (r s : Fin 4) (q : Bool) :
    toModelAddr (fromModelAddr (redAddr r s q)) = redAddr r s q := by
  fin_cases r <;> fin_cases s <;> cases q <;> rfl

/-- Map every physical address inside a `Counter`, `Bump`, `Transfer`, or `Event`
via `toModelAddr`. -/
def mapCounterToModel : Counter → Counter
  | .word p => .word (toModelAddr p)
  | c => c

def mapBumpToModel (b : Bump) : Bump :=
  { b with counter := mapCounterToModel b.counter }

def mapTransferToModel (t : Transfer) : Transfer :=
  { t with
    src := t.src.map toModelAddr
    dst := t.dst.map toModelAddr
    completion := t.completion.map mapBumpToModel }

def mapEventToModel : Event → Event
  | .access k p m => .access k (toModelAddr p) m
  | .bump b => .bump (mapBumpToModel b)
  | .wait c cmp n m => .wait (mapCounterToModel c) cmp n m
  | .initiate t => .initiate (mapTransferToModel t)
  | .complete t => .complete (mapTransferToModel t)
  | .fence m => .fence m

/-- Predicate recognizing single-CTA `__syncthreads()` phase-barrier events on `ringCta r`. -/
def isCtaPhaseBarrier (r : Fin 4) : Event → Bool
  | .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩ => c == ringCta r
  | .wait (.phase c 0) .ge _ (.atomic .cta .acquire) => c == ringCta r
  | _ => Bool.false

/-! ## Projection setup (`LaunchArgs` and initial CTA state) -/

/-- Symmetric allocation predicate for the flat-buffer device ring:
only `"red"` (symmetric reduction buffer) and `"red_flag"` (symmetric NVSHMEM signal
array) are NVSHMEM-allocated; `"in"`, `"in_flag"`, and `"out"` are rank-local. -/
def isFlatSymm (reg : RegionName) : Bool :=
  reg == "red" || reg == "red_flag"

/-- `LaunchArgs` instantiating the single fused ring CTA `ring r = .cta ⟨r, [0]⟩`
on `N = 4` ranks with `N_cols = 2` BF16 elements (4 bytes) per segment. -/
def ringArgs (r : Fin 4) : LaunchArgs where
  agent := ring r
  numRanks := 4
  symmetric := isFlatSymm
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  collectiveReady := fun _ => Bool.true
  signalRegion := fun p =>
    if p.region = "in_flag" then some .int64
    else if p.region = "red_flag" then some (.nvshmem Bool.true)
    else none
  byteRange := fun _ addr offset count =>
    if count = 4 then
      let base := addr.offset + offset.getD 0
      some [{ addr with offset := base }, { addr with offset := base + 1 }]
    else none

/-- Initial CTA `BlockState` for rank `r` with arbitrary memory `mem` and launch scalars
(`pid = 0`, `num_pid = 1`, `rank = r`, `num_ranks = 4`, `N = 2`). -/
def ringBlockState (r : Fin 4) (mem : RegionName → Nat → MemCell) : BlockState :=
  let s0 : BlockState := { (default : BlockState) with
    mem := mem
    pids := DistState.programIds [0]
    numPids := fun _ => 1 }
  ((s0.setReg "rank" .int [] (Tile.scalar (r.val : Int)))
    |>.setReg "num_ranks" .int [] (Tile.scalar (4 : Int)))
    |>.setReg "N" .int [] (Tile.scalar (2 : Int))

/-- Flat-buffer `Transfer` corresponding to `RingHandoffLaunch.ringTransfer r h`. -/
def flatRingTransfer (r : Fin 4) (h : Fin 3) : Transfer :=
  let s := segOf r ⟨h.val, by omega⟩
  let srcAddrs := if h.val = 0 then [flatInAddr r s Bool.false, flatInAddr r s Bool.true]
                  else [flatRedAddr r s Bool.false, flatRedAddr r s Bool.true]
  let dstAddrs := [flatRedAddr (toRank r) s Bool.false, flatRedAddr (toRank r) s Bool.true]
  { src := srcAddrs
    dst := dstAddrs
    completion := some ⟨.word (redFlagAddr (toRank r) s), .set, 1, .shmem .release⟩
    nbi := Bool.true }

theorem mapTransferToModel_flatRingTransfer (r : Fin 4) (h : Fin 3) :
    mapTransferToModel (flatRingTransfer r h) = ringTransfer r h := by
  fin_cases r <;> fin_cases h <;> rfl

/-- Exact 14-event trace emitted by `compiledRingBody` for rank `r : Fin 4`
(10 ring communication/sync events + 2 CTA-local `__syncthreads()` phase-barrier pairs). -/
def expectedCompiledEvents (r : Fin 4) : List Event :=
  let c := ringCta r
  [ -- Stage 0: wait in_flag[s0], put in[s0] -> red[s0]@toRank with red_flag[s0]
    (waitInEmit r (segOf r ⟨0, by decide⟩)).event,
    .initiate (flatRingTransfer r ⟨0, by decide⟩),
    -- Stage 1: wait in_flag[s1], wait red_flag[s1], K21 add -> red[s1], __syncthreads(), put red[s1]
    (waitInEmit r (segOf r ⟨1, by decide⟩)).event,
    (waitRedEmit r (segOf r ⟨1, by decide⟩)).event,
    .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩,
    .wait (.phase c 0) .ge 1 (.atomic .cta .acquire),
    .initiate (flatRingTransfer r ⟨1, by decide⟩),
    -- Stage 2: wait in_flag[s2], wait red_flag[s2], K21 add -> red[s2], __syncthreads(), put red[s2]
    (waitInEmit r (segOf r ⟨2, by decide⟩)).event,
    (waitRedEmit r (segOf r ⟨2, by decide⟩)).event,
    .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩,
    .wait (.phase c 0) .ge 2 (.atomic .cta .acquire),
    .initiate (flatRingTransfer r ⟨2, by decide⟩),
    -- Stage 3: wait in_flag[s3], wait red_flag[s3], K21 add -> out, finish
    (waitInEmit r (segOf r ⟨3, by decide⟩)).event,
    (waitRedEmit r (segOf r ⟨3, by decide⟩)).event ]

/-- Exact 10-event sequence emitted by `RingHandoffLaunch.ringProg r` from `.ringWaitIn 0` to `.finish`. -/
def ringProgEvents (r : Fin 4) : List Event :=
  [ (waitInEmit r (segOf r ⟨0, by decide⟩)).event,
    (putEmit r ⟨0, by decide⟩).event,
    (waitInEmit r (segOf r ⟨1, by decide⟩)).event,
    (waitRedEmit r (segOf r ⟨1, by decide⟩)).event,
    (putEmit r ⟨1, by decide⟩).event,
    (waitInEmit r (segOf r ⟨2, by decide⟩)).event,
    (waitRedEmit r (segOf r ⟨2, by decide⟩)).event,
    (putEmit r ⟨2, by decide⟩).event,
    (waitInEmit r (segOf r ⟨3, by decide⟩)).event,
    (waitRedEmit r (segOf r ⟨3, by decide⟩)).event ]

/-- Filtering out the 2 single-CTA `__syncthreads()` phase-barrier pairs from
`expectedCompiledEvents r` and mapping flat addresses via `toModelAddr` yields
literally `ringProgEvents r`. -/
theorem filter_map_expectedCompiledEvents (r : Fin 4) :
    ((expectedCompiledEvents r).filter (fun e => !isCtaPhaseBarrier r e)).map mapEventToModel =
      ringProgEvents r := by
  fin_cases r <;> rfl

/-- Step `RingHandoffLaunch.ringProg r` deterministically from start PC `.ringWaitIn 0`
to `.finish`, collecting every emitted `Event` (its transitions are independent of state
and read values). -/
noncomputable def collectRingProgEvents (r : Fin 4) (s : DistState) : PC → Nat → Option (List Event)
  | _, 0 => none
  | pc, fuel + 1 =>
    match (ringProg r).next pc s with
    | .finish => some []
    | .emitGroup e es k =>
      (collectRingProgEvents r s (k (List.replicate (es.length + 1) none)) fuel).map fun more =>
        (e.event :: es.map (·.event)) ++ more

/-- `RingHandoffLaunch.ringProg r` emits literally `ringProgEvents r` for every rank `r : Fin 4`
and every `DistState`. -/
theorem ringProg_emits_ringProgEvents (r : Fin 4) (s : DistState) :
    collectRingProgEvents r s (.ringWaitIn ⟨0, by decide⟩) 12 = some (ringProgEvents r) := by
  fin_cases r <;> rfl

/-! ## Extracted K21 compute statements and symbolic S3 execution -/

/-- The exact K21 in-place loop `List Stmt` (stages 1 and 2: `in_seg_ptr + red_seg_ptr -> red_seg_ptr`)
extracted directly from `compiledRingBody.nodes`. -/
def k21InPlaceStmts : List Stmt :=
  match compiledRingBody.nodes with
  | [_, .loop _ _ [_, _, _, _, _, .branch _ _ [_, _, _, .branch _ _ (.code sIn :: _)]]] => sIn
  | _ => []

/-- The exact K21 out-of-place loop `List Stmt` (stage 3: `in_seg_ptr + red_seg_ptr -> out`)
extracted directly from `compiledRingBody.nodes`. -/
def k21OutStmts : List Stmt :=
  match compiledRingBody.nodes with
  | [_, .loop _ _ [_, _, _, _, _, .branch _ _ [_, _, _, .branch _ [.code sOut] _]]] => sOut
  | _ => []

private theorem evalOp_castNatToInt {sh : TileShape} (a : Op .nat sh) (s : BlockState) :
    evalOp (.castNatToInt a) s =
      (evalOp a s).bind (fun va => some (Tile.mk (dtype := .int) (shape := sh) fun i => Int.ofNat (va.data i))) := by
  rw [evalOp]; cases evalOp a s <;> rfl

private theorem evalOp_castIntToNat {sh : TileShape} (a : Op .int sh) (s : BlockState) :
    evalOp (.castIntToNat a) s =
      (evalOp a s).bind (fun va => some (Tile.mk (dtype := .nat) (shape := sh) fun i => (va.data i).toNat)) := by
  rw [evalOp]; cases evalOp a s <;> rfl

private theorem evalOp_ptrAdd_scalarL {d : Nat} {ds : TileShape} (p : Op .ptr []) (off : Op .nat (d :: ds)) (s : BlockState) :
    evalOp (.ptrAdd .scalarL p off) s =
      (evalOp p s).bind (fun vp =>
        (evalOp off s).bind (fun vo =>
          some (Tile.mk (dtype := .ptr) (shape := d :: ds) fun i =>
            ((vp.data ()).1, (vp.data ()).2 + vo.data i)))) := by
  rw [evalOp]
  cases evalOp p s with
  | none => rfl
  | some vp =>
    dsimp only [Option.bind_some]
    cases evalOp off s <;> rfl

private theorem evalOp_load_bf16_ptr_mask {sh : TileShape} (ptr : Op .ptr sh)
    (mask : Op .bool sh) (s : BlockState) :
    evalOp (.load .bf16 (.ptr ptr) (.mask mask)) s =
      (evalOp ptr s).bind (fun ptrs =>
        (evalOp mask s).bind (fun masks =>
          some (Tile.mk (dtype := .bf16) (shape := sh) fun i =>
            if masks.data i then s.readMemValue .bf16 (ptrs.data i).1 (ptrs.data i).2
            else FloatDType.bf16.ofReal (s.undef (ptrs.data i).1 (ptrs.data i).2)))) := by
  rw [evalOp]
  cases evalOp ptr s with
  | none => rfl
  | some ptrs =>
    dsimp only [Option.bind_some]
    cases evalOp mask s <;> rfl

/-- Real value read from a BF16 memory cell by total `BlockState.readMemValue .bf16`
(equals `x` when `s.mem reg off = .of .bf16 (some x)`, and `0` on mismatched cells). -/
noncomputable def readBf16Real (s : BlockState) (reg : RegionName) (off : Nat) : ℝ :=
  match (s.mem reg off).readAs .bf16 with
  | some value => FloatDType.bf16.storeValue value
  | none => 0

theorem readMemValue_bf16_eq_some (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .bf16 reg off = some (readBf16Real s reg off) := by
  change s.readMemAs .bf16 reg off = some (readBf16Real s reg off)
  unfold BlockState.readMemAs readBf16Real
  cases h : (s.mem reg off).readAs FloatDType.bf16.toTileDType with
  | none =>
      have h' : (s.mem reg off).readAs .bf16 = none := h
      rw [h']; rfl
  | some v =>
      have h' : (s.mem reg off).readAs .bf16 = some v := h
      rw [h']; rfl

theorem readBf16Real_of_mem {s : BlockState} {reg : RegionName} {off : Nat} {x : ℝ}
    (h : s.mem reg off = .of .bf16 (some x)) : readBf16Real s reg off = x := by
  unfold readBf16Real; rw [h]; rfl

private theorem readMemValue_bf16_of_mem {s : BlockState} {reg : RegionName} {off : Nat} {x : ℝ}
    (h : s.mem reg off = .of .bf16 (some x)) : s.readMemValue .bf16 reg off = some x := by
  rw [readMemValue_bf16_eq_some, readBf16Real_of_mem h]

/-- Helper: symbolic S3 execution + exact footprint of the compiled K21 loop (`k21InPlaceStmts`
or `k21OutStmts`) on any `BlockState` with `pid = 0`, `n_blocks = 1`, `num_pid = 1`, `N = 2`,
`in_seg_ptr = ("in", 2*seg)`, `red_seg_ptr = ("red", 2*seg)`, and arbitrary total BF16 reads
`a0, a1` at `"in"[2*seg, 2*seg+1]` and `b0, b1` at `"red"[2*seg, 2*seg+1]`. -/
private theorem step_k21_loop_core (outToOut : Bool) (seg : Fin 4) (s0 : BlockState)
    (a0 a1 b0 b1 : ℝ)
    (hpid : s0.regs .nat [] "pid" = some (Tile.scalar (0 : Nat)))
    (hnb : s0.regs .int [] "n_blocks" = some (Tile.scalar (1 : Int)))
    (hnp : s0.regs .nat [] "num_pid" = some (Tile.scalar (1 : Nat)))
    (hN : s0.regs .int [] "N" = some (Tile.scalar (2 : Int)))
    (hInPtr : s0.regs .ptr [] "in_seg_ptr" = some (Tile.scalar (⟨"in"⟩, 2 * seg.val)))
    (hRedPtr : s0.regs .ptr [] "red_seg_ptr" = some (Tile.scalar (⟨"red"⟩, 2 * seg.val)))
    (ha0 : s0.readMemValue .bf16 "in" (2 * seg.val) = some a0)
    (ha1 : s0.readMemValue .bf16 "in" (2 * seg.val + 1) = some a1)
    (hb0 : s0.readMemValue .bf16 "red" (2 * seg.val) = some b0)
    (hb1 : s0.readMemValue .bf16 "red" (2 * seg.val + 1) = some b1) :
    let stmts := if outToOut then k21OutStmts else k21InPlaceStmts
    let dstReg : RegionName := if outToOut then "out" else "red"
    let dstOff : Nat := if outToOut then 0 else 2 * seg.val
    let tOffs : Tile .int [2] := ⟨fun i => (i.1.val : Int)⟩
    let tMask : Tile .bool [2] := ⟨fun _ => Bool.true⟩
    let tLhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some a0 else some a1⟩
    let tRhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some b0 else some b1⟩
    let sEnd :=
      ((((((s0.setReg "n" .int [] (Tile.scalar (0 : Int)))
          |>.setReg "offs" .int [2] tOffs)
          |>.setReg "mask" .bool [2] tMask)
          |>.setReg "lhs" .bf16 [2] tLhs)
          |>.setReg "rhs" .bf16 [2] tRhs)
          |>.writeMemTyped .bf16 dstReg dstOff (some (a0 + b0)))
          |>.writeMemTyped .bf16 dstReg (dstOff + 1) (some (a1 + b1))
    stepStmts stmts s0 = some sEnd ∧
      stmtsFoot stmts s0 =
        ({(("in" : RegionName), 2 * seg.val), (("in" : RegionName), 2 * seg.val + 1),
          (("red" : RegionName), 2 * seg.val), (("red" : RegionName), 2 * seg.val + 1)},
         {(dstReg, dstOff), (dstReg, dstOff + 1)}) := by
  let tOffs : Tile .int [2] := ⟨fun i => (i.1.val : Int)⟩
  let tMask : Tile .bool [2] := ⟨fun _ => Bool.true⟩
  let tLhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some a0 else some a1⟩
  let tRhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some b0 else some b1⟩
  let tSum : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some (a0 + b0) else some (a1 + b1)⟩
  let s1 := s0.setReg "n" .int [] (Tile.scalar (0 : Int))
  let s2 := s1.setReg "offs" .int [2] tOffs
  let s3 := s2.setReg "mask" .bool [2] tMask
  let s4 := s3.setReg "lhs" .bf16 [2] tLhs
  let s5 := s4.setReg "rhs" .bf16 [2] tRhs
  let dstReg : RegionName := if outToOut then "out" else "red"
  let dstOff : Nat := if outToOut then 0 else 2 * seg.val
  let s6 := (s5.writeMemTyped .bf16 dstReg dstOff (some (a0 + b0))).writeMemTyped .bf16 dstReg (dstOff + 1) (some (a1 + b1))
  have hConst2 : evalOp (.castNatToInt (.constNat 2)) s1 = some (Tile.scalar (2 : Int)) := by
    rw [evalOp_castNatToInt, evalOp_constNat]; rfl
  have hoffs : evalOp (.add .int .scalarL
      (.mul .int .nil (.ref .int [] "n") (.castNatToInt (.constNat 2)))
      (.castNatToInt (.arange 2))) s1 = some tOffs := by
    have har : evalOp (.castNatToInt (.arange 2)) s1 = some tOffs := by
      rw [evalOp_castNatToInt, evalOp_arange]; congr 1
    have hn1 : s1.regs .int [] "n" = some (Tile.scalar (0 : Int)) := BlockState.setReg_same ..
    rw [evalOp_add, evalOp_mul, evalOp_ref, hn1, hConst2, har]
    apply congrArg some; ext i; rcases i with ⟨⟨v, hv⟩, ⟨⟩⟩; interval_cases v <;> rfl
  have hN2 : s2.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact hN
  have hmask : evalOp (.lt .int .scalarR (.ref .int [2] "offs") (.ref .int [] "N")) s2 = some tMask := by
    have ho2 : s2.regs .int [2] "offs" = some tOffs := BlockState.setReg_same ..
    rw [evalOp_lt, evalOp_ref, ho2, evalOp_ref, hN2]
    apply congrArg some; ext i; rcases i with ⟨⟨v, hv⟩, ⟨⟩⟩; interval_cases v <;> rfl
  have hOffsNat : ∀ st : BlockState, st.regs .int [2] "offs" = some tOffs →
      evalOp (.castIntToNat (.ref .int [2] "offs")) st = some ⟨fun i => i.1.val⟩ := by
    intro st ho
    rw [evalOp_castIntToNat, evalOp_ref, ho]; simp only [Option.bind_some, Option.some.injEq]
    ext i; simp [tOffs]
  have hOffsNat3 : evalOp (.castIntToNat (.ref .int [2] "offs")) s3 = some ⟨fun i => i.1.val⟩ :=
    hOffsNat s3 (by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..)
  have hOffsNat4 : evalOp (.castIntToNat (.ref .int [2] "offs")) s4 = some ⟨fun i => i.1.val⟩ :=
    hOffsNat s4 (by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..)
  have hOffsNat5 : evalOp (.castIntToNat (.ref .int [2] "offs")) s5 = some ⟨fun i => i.1.val⟩ :=
    hOffsNat s5 (by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..)
  have hMask3 : s3.regs .bool [2] "mask" = some tMask := BlockState.setReg_same ..
  have hMask4 : s4.regs .bool [2] "mask" = some tMask := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hMask3
  have hMask5 : s5.regs .bool [2] "mask" = some tMask := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hMask4
  have hInPtr3 : s3.regs .ptr [] "in_seg_ptr" = some (Tile.scalar (⟨"in"⟩, 2 * seg.val)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact hInPtr
  have hRedPtr4 : s4.regs .ptr [] "red_seg_ptr" = some (Tile.scalar (⟨"red"⟩, 2 * seg.val)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact hRedPtr
  have hRedPtr5 : s5.regs .ptr [] "red_seg_ptr" = some (Tile.scalar (⟨"red"⟩, 2 * seg.val)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hRedPtr4
  have hInPtrs3 : evalOp (.ptrAdd .scalarL (.ref .ptr [] "in_seg_ptr")
      (.castIntToNat (.ref .int [2] "offs"))) s3 =
      some ⟨fun i => (⟨"in"⟩, 2 * seg.val + i.1.val)⟩ := by
    rw [evalOp_ptrAdd_scalarL, evalOp_ref, hInPtr3, hOffsNat3]; rfl
  have hRedPtrs4 : evalOp (.ptrAdd .scalarL (.ref .ptr [] "red_seg_ptr")
      (.castIntToNat (.ref .int [2] "offs"))) s4 =
      some ⟨fun i => (⟨"red"⟩, 2 * seg.val + i.1.val)⟩ := by
    rw [evalOp_ptrAdd_scalarL, evalOp_ref, hRedPtr4, hOffsNat4]; rfl
  have hRedPtrs5 : evalOp (.ptrAdd .scalarL (.ref .ptr [] "red_seg_ptr")
      (.castIntToNat (.ref .int [2] "offs"))) s5 =
      some ⟨fun i => (⟨"red"⟩, 2 * seg.val + i.1.val)⟩ := by
    rw [evalOp_ptrAdd_scalarL, evalOp_ref, hRedPtr5, hOffsNat5]; rfl
  have hlhs : evalOp (.load .bf16
      (.ptr (.ptrAdd .scalarL (.ref .ptr [] "in_seg_ptr") (.castIntToNat (.ref .int [2] "offs"))))
      (.mask (.ref .bool [2] "mask"))) s3 = some tLhs := by
    rw [evalOp_load_bf16_ptr_mask, hInPtrs3, evalOp_ref, hMask3]
    simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩
    interval_cases val
    · exact ha0
    · exact ha1
  have hrhs : evalOp (.load .bf16
      (.ptr (.ptrAdd .scalarL (.ref .ptr [] "red_seg_ptr") (.castIntToNat (.ref .int [2] "offs"))))
      (.mask (.ref .bool [2] "mask"))) s4 = some tRhs := by
    rw [evalOp_load_bf16_ptr_mask, hRedPtrs4, evalOp_ref, hMask4]
    simp only [Option.bind_some, Option.some.injEq]
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩
    interval_cases val
    · exact hb0
    · exact hb1
  have hsum : evalOp (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs")) s5 = some tSum := by
    have hl5 : s5.regs .bf16 [2] "lhs" = some tLhs := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..
    have hr5 : s5.regs .bf16 [2] "rhs" = some tRhs := BlockState.setReg_same ..
    rw [evalOp_add, evalOp_ref, hl5, evalOp_ref, hr5]; apply congrArg some
    ext i; rcases i with ⟨⟨val, hlt⟩, ⟨⟩⟩; interval_cases val <;> rfl
  have hAllIdx2 : TileShape.allIndices [2] = [(⟨0, by decide⟩, ()), (⟨1, by decide⟩, ())] := rfl
  have ha0' : evalOp (.castNatToInt (.ref .nat [] "pid")) s0 = some (Tile.scalar (0 : Int)) := by
    rw [evalOp_castNatToInt, evalOp_ref, hpid]; rfl
  have hb0' : evalOp (.ref .int [] "n_blocks") s0 = some (Tile.scalar (1 : Int)) := by
    rw [evalOp_ref, hnb]
  have hc0' : evalOp (.ref .nat [] "num_pid") s0 = some (Tile.scalar (1 : Nat)) := by
    rw [evalOp_ref, hnp]
  have hAccPtr : ∀ (reg : RegionName) (base : Nat) (ptrOp : Op .ptr [2]) (st : BlockState),
      evalOp ptrOp st = some ⟨fun i => (reg, base + i.1.val)⟩ →
      st.regs .bool [2] "mask" = some tMask →
      accessCells (d := .bf16) (.ptr ptrOp) st
        (MaskOpt.Active (dtype := .bf16) st (.mask (.ref .bool [2] "mask"))) =
        {(reg, base), (reg, base + 1)} := by
    intro reg base ptrOp st hp hmk
    ext ⟨r, o⟩
    simp only [accessCells, hp, Option.some.injEq, exists_eq_left', Set.mem_setOf_eq,
      MaskOpt.Active, evalOp_ref, Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq]
    constructor
    · rintro ⟨⟨⟨v, hlt⟩, ⟨⟩⟩, _, hrEq, hoEq⟩
      subst hrEq; subst hoEq
      interval_cases v
      · exact Or.inl ⟨rfl, Nat.add_zero _⟩
      · exact Or.inr ⟨rfl, rfl⟩
    · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
      · exact ⟨(⟨0, by decide⟩, ()), ⟨tMask, hmk, rfl⟩, rfl, by simp⟩
      · exact ⟨(⟨1, by decide⟩, ()), ⟨tMask, hmk, rfl⟩, rfl, rfl⟩
  have hAccReg : ∀ (reg : RegionName) (st : BlockState),
      evalOp (.castIntToNat (.ref .int [2] "offs")) st = some ⟨fun i => i.1.val⟩ →
      st.regs .bool [2] "mask" = some tMask →
      accessCells (d := .bf16) (.region (.cast reg) (.castIntToNat (.ref .int [2] "offs"))) st
        (MaskOpt.Active (dtype := .bf16) st (.mask (.ref .bool [2] "mask"))) =
        {(reg, 0), (reg, 1)} := by
    intro reg st hoff hmk
    ext ⟨r, o⟩
    simp only [accessCells, hoff, Option.some.injEq, exists_eq_left', Set.mem_setOf_eq,
      MaskOpt.Active, evalOp_ref, Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq]
    constructor
    · rintro ⟨⟨⟨v, hlt⟩, ⟨⟩⟩, _, hrEq, hoEq⟩
      subst hrEq; subst hoEq; interval_cases o <;> simp
    · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
      · exact ⟨(⟨0, by decide⟩, ()), ⟨tMask, hmk, rfl⟩, rfl, rfl⟩
      · exact ⟨(⟨1, by decide⟩, ()), ⟨tMask, hmk, rfl⟩, rfl, rfl⟩
  have hStmtsCons : ∀ (st : Stmt) (rest : List Stmt) (st0 st1 : BlockState),
      stepStmt st st0 = some st1 →
      stmtsFoot (st :: rest) st0 = Foot.seq (stmtFoot st st0) (stmtsFoot rest st1) := by
    intro st rest st0 st1 hstep; simp [stmtsFoot, hstep]
  have hAccL := hAccPtr "in" (2 * seg.val) _ s3 hInPtrs3 hMask3
  have hAccR := hAccPtr "red" (2 * seg.val) _ s4 hRedPtrs4 hMask4
  have hmk5 : (evalOp (.ref .bool [2] "mask") s5).map (fun masks (i : TileIndex [2]) => masks.data i) =
      some (fun _ => Bool.true) := by
    rw [evalOp_ref, hMask5]; rfl
  cases outToOut
  · dsimp only [↓reduceIte] at s6 ⊢
    have hstore : stepStmt (.store .bf16 [2]
        (.ptr (.ptrAdd .scalarL (.ref .ptr [] "red_seg_ptr") (.castIntToNat (.ref .int [2] "offs"))))
        (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs"))
        (.mask (.ref .bool [2] "mask"))) s5 = some s6 := by
      unfold stepStmt
      rw [hsum]
      change (some tSum).bind (fun values =>
        ((evalOp (.ref .bool [2] "mask") s5).map (fun masks (i : TileIndex [2]) => masks.data i)).bind (fun active =>
          (evalOp (.ptrAdd .scalarL (.ref .ptr [] "red_seg_ptr") (.castIntToNat (.ref .int [2] "offs"))) s5).bind (fun ptrs =>
            some ((TileShape.allIndices [2]).foldl
              (fun acc i => if active i then acc.writeMemTyped .bf16 (ptrs.data i).1 (ptrs.data i).2 (values.data i) else acc) s5)))) = some s6
      rw [hmk5, hRedPtrs5]
      simp only [Option.bind_some, hAllIdx2, List.foldl_cons, List.foldl_nil, tSum, s6, dstReg, dstOff]
      rfl
    let bodyIn : List Stmt := [
      .assign .int [2] "offs" (.add .int .scalarL (.mul .int .nil (.ref .int [] "n") (.castNatToInt (.constNat 2))) (.castNatToInt (.arange 2))),
      .assign .bool [2] "mask" (.lt .int .scalarR (.ref .int [2] "offs") (.ref .int [] "N")),
      .assign .bf16 [2] "lhs" (.load .bf16 (.ptr (.ptrAdd .scalarL (.ref .ptr [] "in_seg_ptr") (.castIntToNat (.ref .int [2] "offs")))) (.mask (.ref .bool [2] "mask"))),
      .assign .bf16 [2] "rhs" (.load .bf16 (.ptr (.ptrAdd .scalarL (.ref .ptr [] "red_seg_ptr") (.castIntToNat (.ref .int [2] "offs")))) (.mask (.ref .bool [2] "mask"))),
      .store .bf16 [2] (.ptr (.ptrAdd .scalarL (.ref .ptr [] "red_seg_ptr") (.castIntToNat (.ref .int [2] "offs")))) (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs")) (.mask (.ref .bool [2] "mask"))
    ]
    have hbody : stepStmts bodyIn s1 = some s6 := by
      dsimp only [bodyIn]
      rw [stepStmts.cons_some (stepStmt_assign_eq_some hoffs)]
      rw [stepStmts.cons_some (stepStmt_assign_eq_some hmask)]
      rw [stepStmts.cons_some (stepStmt_assign_eq_some hlhs)]
      rw [stepStmts.cons_some (stepStmt_assign_eq_some hrhs)]
      rw [stepStmts.cons_some hstore, stepStmts.nil]
    have hloop : stepStmt (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
        (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") bodyIn) s0 = some s6 := by
      rw [stepForRangeIntAux.forRangeInt_unfold, ha0', hb0', hc0']
      dsimp only [Option.bind_some, Tile.scalar]
      rw [stepForRangeIntAux.eq_1]; simp only [Nat.one_ne_zero, ↓reduceIte, Int.zero_lt_one]
      change (match stepStmts bodyIn s1 with | some s' => _ | none => none) = some s6
      rw [hbody]; dsimp only
      rw [stepForRangeIntAux.eq_1]; simp
    have hrun : stepStmts k21InPlaceStmts s0 = some s6 := by
      change stepStmts [.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
        (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") bodyIn] s0 = some s6
      rw [stepStmts.cons_some hloop, stepStmts.nil]
    refine ⟨hrun, ?_⟩
    have hAccO := hAccPtr "red" (2 * seg.val) _ s5 hRedPtrs5 hMask5
    change stmtsFoot [.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") bodyIn] s0 = _
    rw [hStmtsCons _ _ s0 s6 hloop]
    simp only [stmtsFoot, stmtFoot, Foot.seq, opReads, ha0', hb0', hc0', Tile.scalar,
      Set.empty_union, Set.union_empty]
    rw [rangeIntFoot]; simp only [Nat.one_ne_zero, ↓reduceIte, Int.zero_lt_one]
    change Foot.seq (stmtsFoot bodyIn s1)
      (match stepStmts bodyIn s1 with | some s' => rangeIntFoot "n" (0 + ↑(1 : Nat)) 1 1 bodyIn s' | none => (∅, ∅)) = _
    rw [hbody]; dsimp only
    have hdone : rangeIntFoot "n" (0 + ↑(1 : Nat)) 1 1 bodyIn s6 = (∅, ∅) := by
      rw [rangeIntFoot]; simp
    rw [hdone]
    dsimp only [bodyIn]
    rw [hStmtsCons _ _ s1 s2 (stepStmt_assign_eq_some hoffs),
        hStmtsCons _ _ s2 s3 (stepStmt_assign_eq_some hmask),
        hStmtsCons _ _ s3 s4 (stepStmt_assign_eq_some hlhs),
        hStmtsCons _ _ s4 s5 (stepStmt_assign_eq_some hrhs),
        hStmtsCons _ _ s5 s6 hstore]
    simp only [stmtsFoot, stmtFoot, Foot.seq, opReads, memReads, maskReads,
      hAccL, hAccR, hAccO, Set.empty_union, Set.union_empty, Set.insert_union, Set.singleton_union,
      Bool.false_eq_true, ↓reduceIte]
  · dsimp only [↓reduceIte] at s6 ⊢
    have hstore : stepStmt (.store .bf16 [2]
        (.region (.cast ("out" : RegionName)) (.castIntToNat (.ref .int [2] "offs")))
        (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs"))
        (.mask (.ref .bool [2] "mask"))) s5 = some s6 := by
      unfold stepStmt
      rw [hsum]
      change (some tSum).bind (fun values =>
        ((evalOp (.ref .bool [2] "mask") s5).map (fun masks (i : TileIndex [2]) => masks.data i)).bind (fun active =>
          (evalOp (.castIntToNat (.ref .int [2] "offs")) s5).bind (fun offsets =>
            some ((TileShape.allIndices [2]).foldl
              (fun acc i => if active i then acc.writeMemTyped .bf16 "out" (offsets.data i) (values.data i) else acc) s5)))) = some s6
      rw [hmk5, hOffsNat5]
      simp only [Option.bind_some, hAllIdx2, List.foldl_cons, List.foldl_nil, tSum, s6, dstReg, dstOff]
      rfl
    let bodyOut : List Stmt := [
      .assign .int [2] "offs" (.add .int .scalarL (.mul .int .nil (.ref .int [] "n") (.castNatToInt (.constNat 2))) (.castNatToInt (.arange 2))),
      .assign .bool [2] "mask" (.lt .int .scalarR (.ref .int [2] "offs") (.ref .int [] "N")),
      .assign .bf16 [2] "lhs" (.load .bf16 (.ptr (.ptrAdd .scalarL (.ref .ptr [] "in_seg_ptr") (.castIntToNat (.ref .int [2] "offs")))) (.mask (.ref .bool [2] "mask"))),
      .assign .bf16 [2] "rhs" (.load .bf16 (.ptr (.ptrAdd .scalarL (.ref .ptr [] "red_seg_ptr") (.castIntToNat (.ref .int [2] "offs")))) (.mask (.ref .bool [2] "mask"))),
      .store .bf16 [2] (.region (.cast ("out" : RegionName)) (.castIntToNat (.ref .int [2] "offs"))) (.add .bf16 (.consSame .nil) (.ref .bf16 [2] "lhs") (.ref .bf16 [2] "rhs")) (.mask (.ref .bool [2] "mask"))
    ]
    have hbody : stepStmts bodyOut s1 = some s6 := by
      dsimp only [bodyOut]
      rw [stepStmts.cons_some (stepStmt_assign_eq_some hoffs)]
      rw [stepStmts.cons_some (stepStmt_assign_eq_some hmask)]
      rw [stepStmts.cons_some (stepStmt_assign_eq_some hlhs)]
      rw [stepStmts.cons_some (stepStmt_assign_eq_some hrhs)]
      rw [stepStmts.cons_some hstore, stepStmts.nil]
    have hloop : stepStmt (.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
        (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") bodyOut) s0 = some s6 := by
      rw [stepForRangeIntAux.forRangeInt_unfold, ha0', hb0', hc0']
      dsimp only [Option.bind_some, Tile.scalar]
      rw [stepForRangeIntAux.eq_1]; simp only [Nat.one_ne_zero, ↓reduceIte, Int.zero_lt_one]
      change (match stepStmts bodyOut s1 with | some s' => _ | none => none) = some s6
      rw [hbody]; dsimp only
      rw [stepForRangeIntAux.eq_1]; simp
    have hrun : stepStmts k21OutStmts s0 = some s6 := by
      change stepStmts [.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
        (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") bodyOut] s0 = some s6
      rw [stepStmts.cons_some hloop, stepStmts.nil]
    refine ⟨hrun, ?_⟩
    have hAccO := hAccReg "out" s5 hOffsNat5 hMask5
    change stmtsFoot [.forRangeInt "n" (.castNatToInt (.ref .nat [] "pid"))
      (.ref .int [] "n_blocks") (.ref .nat [] "num_pid") bodyOut] s0 = _
    rw [hStmtsCons _ _ s0 s6 hloop]
    simp only [stmtsFoot, stmtFoot, Foot.seq, opReads, ha0', hb0', hc0', Tile.scalar,
      Set.empty_union, Set.union_empty]
    rw [rangeIntFoot]; simp only [Nat.one_ne_zero, ↓reduceIte, Int.zero_lt_one]
    change Foot.seq (stmtsFoot bodyOut s1)
      (match stepStmts bodyOut s1 with | some s' => rangeIntFoot "n" (0 + ↑(1 : Nat)) 1 1 bodyOut s' | none => (∅, ∅)) = _
    rw [hbody]; dsimp only
    have hdone : rangeIntFoot "n" (0 + ↑(1 : Nat)) 1 1 bodyOut s6 = (∅, ∅) := by
      rw [rangeIntFoot]; simp
    rw [hdone]
    dsimp only [bodyOut]
    rw [hStmtsCons _ _ s1 s2 (stepStmt_assign_eq_some hoffs),
        hStmtsCons _ _ s2 s3 (stepStmt_assign_eq_some hmask),
        hStmtsCons _ _ s3 s4 (stepStmt_assign_eq_some hlhs),
        hStmtsCons _ _ s4 s5 (stepStmt_assign_eq_some hrhs),
        hStmtsCons _ _ s5 s6 hstore]
    simp only [stmtsFoot, stmtFoot, Foot.seq, opReads, memReads, maskReads,
      hAccL, hAccR, hAccO, Set.empty_union, Set.union_empty, Set.insert_union, Set.singleton_union]

/-! ## Compute-cut correspondence with `RingHandoffLaunch.ringK21Seg` -/

/-- For every rank `r : Fin 4`, every compute stage `k : Fin 3` (`stage = k + 1 ∈ {1, 2, 3}`,
`seg = segOf r (k + 1)`), and arbitrary real values `a0, a1, b0, b1 : ℝ`, executing the
compiled K21 loop extracted from `compiledRingBody` (`k21InPlaceStmts` for stages 1–2,
`k21OutStmts` for stage 3) as S3 `Segment.ofStmts (ring r)` matches `RingHandoffLaunch.ringK21Seg r k`
and `K21.k21_run_two`:
- its read set mapped via `toModelAddr` equals `{inAddr r seg false, inAddr r seg true, redAddr r seg false, redAddr r seg true}`,
- its write set mapped via `toModelAddr` equals `{outAddr r false, outAddr r true}` (stage 3)
  or `{redAddr r seg false, redAddr r seg true}` (stages 1–2),
- it stores `.of .bf16 (some (a0 + b0))` and `.of .bf16 (some (a1 + b1))` at those two cells,
  preserving every other physical cell. -/
theorem compiled_compute_matches_ringK21Seg (r : Fin 4) (k : Fin 3) (σ : DistState)
    (a0 a1 b0 b1 : ℝ)
    (hpid : (σ.view (ring r)).regs .nat [] "pid" = some (Tile.scalar (0 : Nat)))
    (hnb : (σ.view (ring r)).regs .int [] "n_blocks" = some (Tile.scalar (1 : Int)))
    (hnp : (σ.view (ring r)).regs .nat [] "num_pid" = some (Tile.scalar (1 : Nat)))
    (hN : (σ.view (ring r)).regs .int [] "N" = some (Tile.scalar (2 : Int)))
    (hInPtr : (σ.view (ring r)).regs .ptr [] "in_seg_ptr" =
      some (Tile.scalar (⟨"in"⟩, 2 * (segOf r ⟨k.val + 1, by omega⟩).val)))
    (hRedPtr : (σ.view (ring r)).regs .ptr [] "red_seg_ptr" =
      some (Tile.scalar (⟨"red"⟩, 2 * (segOf r ⟨k.val + 1, by omega⟩).val)))
    (ha0 : σ.cell (flatInAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) = .of .bf16 (some a0))
    (ha1 : σ.cell (flatInAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true) = .of .bf16 (some a1))
    (hb0 : σ.cell (flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false) = .of .bf16 (some b0))
    (hb1 : σ.cell (flatRedAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true) = .of .bf16 (some b1)) :
    let seg := segOf r ⟨k.val + 1, by omega⟩
    let isLast : Bool := decide (k.val = 2)
    let compiledSeg := Segment.ofStmts (ring r) (if isLast then k21OutStmts else k21InPlaceStmts)
    let dst0 := if isLast then outAddr r Bool.false else flatRedAddr r seg Bool.false
    let dst1 := if isLast then outAddr r Bool.true else flatRedAddr r seg Bool.true
    ∃ σ', compiledSeg.run σ = some σ' ∧
      toModelAddr '' compiledSeg.reads σ =
        {inAddr r seg Bool.false, inAddr r seg Bool.true,
         redAddr r seg Bool.false, redAddr r seg Bool.true} ∧
      toModelAddr '' compiledSeg.writes σ =
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r seg Bool.false, redAddr r seg Bool.true}) ∧
      σ'.cell dst0 = .of .bf16 (some (a0 + b0)) ∧
      σ'.cell dst1 = .of .bf16 (some (a1 + b1)) ∧
      (∀ p, p ≠ dst0 → p ≠ dst1 → σ'.cell p = σ.cell p) := by
  intro seg isLast compiledSeg dst0 dst1
  have hViewIn : ∀ off : Nat, ViewName.address (ring r) "in" off = ⟨.global r.val, "in", off⟩ := by
    intro off; fin_cases r <;> rfl
  have hViewRed : ∀ off : Nat, ViewName.address (ring r) "red" off = ⟨.global r.val, "red", off⟩ := by
    intro off; fin_cases r <;> rfl
  have hViewOut : ∀ off : Nat, ViewName.address (ring r) "out" off = ⟨.global r.val, "out", off⟩ := by
    intro off; fin_cases r <;> rfl
  have hmem : ∀ (reg : RegionName) (off : Nat),
      ViewName.address (ring r) reg off = ⟨.global r.val, reg, off⟩ →
      (σ.view (ring r)).mem reg off = σ.cell ⟨.global r.val, reg, off⟩ := by
    intro reg off ha
    have h := DistState.subView_mem_visible σ (a := ring r) (c := ringCta r) rfl
      (ViewName.address (ring r) reg off) (ViewName.visible_address (ring r) reg off)
    rw [← DistState.view_eq_subView, ViewName.name_address, ha] at h
    exact h
  have hcore := step_k21_loop_core isLast seg (σ.view (ring r)) a0 a1 b0 b1
    hpid hnb hnp hN hInPtr hRedPtr
    (readMemValue_bf16_of_mem (by rw [hmem _ _ (hViewIn _)]; exact ha0))
    (readMemValue_bf16_of_mem (by rw [hmem _ _ (hViewIn _)]; exact ha1))
    (readMemValue_bf16_of_mem (by rw [hmem _ _ (hViewRed _)]; exact hb0))
    (readMemValue_bf16_of_mem (by rw [hmem _ _ (hViewRed _)]; exact hb1))
  obtain ⟨hrunStmts, hfoot⟩ := hcore
  set sEnd := _
  let σ' := σ.setView (ring r) sEnd
  have hrun : compiledSeg.run σ = some σ' := by
    rw [Segment.ofStmts_run_view, hrunStmts]; rfl
  have hreads : compiledSeg.reads σ =
      {flatInAddr r seg Bool.false, flatInAddr r seg Bool.true,
       flatRedAddr r seg Bool.false, flatRedAddr r seg Bool.true} := by
    ext p
    simp only [compiledSeg, Segment.ofStmts, hfoot, Set.mem_setOf_eq,
      Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨q, rfl | rfl | rfl | rfl, rfl⟩
      · exact Or.inl (hViewIn (2 * seg.val))
      · exact Or.inr (Or.inl (hViewIn (2 * seg.val + 1)))
      · exact Or.inr (Or.inr (Or.inl (hViewRed (2 * seg.val))))
      · exact Or.inr (Or.inr (Or.inr (hViewRed (2 * seg.val + 1))))
    · rintro (rfl | rfl | rfl | rfl)
      · exact ⟨("in", 2 * seg.val), Or.inl rfl, hViewIn (2 * seg.val)⟩
      · exact ⟨("in", 2 * seg.val + 1), Or.inr (Or.inl rfl), hViewIn (2 * seg.val + 1)⟩
      · exact ⟨("red", 2 * seg.val), Or.inr (Or.inr (Or.inl rfl)), hViewRed (2 * seg.val)⟩
      · exact ⟨("red", 2 * seg.val + 1), Or.inr (Or.inr (Or.inr rfl)), hViewRed (2 * seg.val + 1)⟩
  have hwrites : compiledSeg.writes σ = {dst0, dst1} := by
    ext p
    simp only [compiledSeg, Segment.ofStmts, hfoot, Set.mem_setOf_eq,
      Set.mem_insert_iff, Set.mem_singleton_iff]
    cases his : isLast
    · simp only [his, Bool.false_eq_true, ↓reduceIte, dst0, dst1, flatRedAddr, colOff]
      constructor
      · rintro ⟨q, rfl | rfl, rfl⟩
        · exact Or.inl (hViewRed (2 * seg.val))
        · exact Or.inr (hViewRed (2 * seg.val + 1))
      · rintro (rfl | rfl)
        · exact ⟨("red", 2 * seg.val), Or.inl rfl, hViewRed (2 * seg.val)⟩
        · exact ⟨("red", 2 * seg.val + 1), Or.inr rfl, hViewRed (2 * seg.val + 1)⟩
    · simp only [his, ↓reduceIte, dst0, dst1, outAddr, outReg, colOff]
      constructor
      · rintro ⟨q, rfl | rfl, rfl⟩
        · exact Or.inl (hViewOut 0)
        · exact Or.inr (hViewOut 1)
      · rintro (rfl | rfl)
        · exact ⟨("out", 0), Or.inl rfl, hViewOut 0⟩
        · exact ⟨("out", 1), Or.inr rfl, hViewOut 1⟩
  refine ⟨σ', hrun, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hreads]
    simp only [Set.image_insert_eq, Set.image_singleton,
      toModelAddr_flatIn, toModelAddr_flatRed]
  · rw [hwrites]
    cases his : isLast
    · have hkNe : k.val ≠ 2 := by simpa [isLast] using his
      simp only [his, Bool.false_eq_true, ↓reduceIte, hkNe, dst0, dst1,
        Set.image_insert_eq, Set.image_singleton, toModelAddr_flatRed]
    · have hkEq : k.val = 2 := by simpa [isLast] using his
      simp only [his, ↓reduceIte, hkEq, dst0, dst1,
        Set.image_insert_eq, Set.image_singleton, toModelAddr_out]
  · have hset := DistState.cell_setSubView_of_visible σ (a := ring r) (c := ringCta r) rfl sEnd
      (ViewName.address (ring r) (if isLast then "out" else "red") (if isLast then 0 else 2 * seg.val))
      (ViewName.visible_address (ring r) _ _)
    have hdst0 : dst0 = ViewName.address (ring r) (if isLast then "out" else "red") (if isLast then 0 else 2 * seg.val) := by
      cases his : isLast <;> simp [dst0, outAddr, outReg, flatRedAddr, colOff, hViewOut, hViewRed, his]
    dsimp only [σ']
    rw [DistState.setView_eq_setSubView, hdst0, hset, ViewName.name_address]
    cases his : isLast
    · simp only [Bool.false_eq_true, ↓reduceIte, hViewRed]
      simp only [sEnd, his, Bool.false_eq_true, ↓reduceIte, BlockState.writeMemTyped, BlockState.writeMemAs]
      simp; rfl
    · simp only [↓reduceIte, hViewOut]
      simp only [sEnd, his, ↓reduceIte, BlockState.writeMemTyped, BlockState.writeMemAs]
      rfl
  · have hset := DistState.cell_setSubView_of_visible σ (a := ring r) (c := ringCta r) rfl sEnd
      (ViewName.address (ring r) (if isLast then "out" else "red") ((if isLast then 0 else 2 * seg.val) + 1))
      (ViewName.visible_address (ring r) _ _)
    have hdst1 : dst1 = ViewName.address (ring r) (if isLast then "out" else "red") ((if isLast then 0 else 2 * seg.val) + 1) := by
      cases his : isLast <;> simp [dst1, outAddr, outReg, flatRedAddr, colOff, hViewOut, hViewRed, his]
    dsimp only [σ']
    rw [DistState.setView_eq_setSubView, hdst1, hset, ViewName.name_address]
    cases his : isLast
    · simp only [Bool.false_eq_true, ↓reduceIte, hViewRed]
      simp only [sEnd, his, Bool.false_eq_true, ↓reduceIte, BlockState.writeMemTyped, BlockState.writeMemAs]
      simp; rfl
    · simp only [↓reduceIte, hViewOut]
      simp only [sEnd, his, ↓reduceIte, BlockState.writeMemTyped, BlockState.writeMemAs]
      simp; rfl
  · intro p hp0 hp1
    exact (Segment.ofStmts_footprintSound (ringCta r) _).frame σ σ' hrun p
      (by change p ∉ compiledSeg.writes σ; rw [hwrites]; simp [hp0, hp1])

/-! ## Full 15-cut execution of `compiledRingBody` via `Cursor.prepare` -/

/-- Execute `Cursor.prepare` repeatedly until termination (`next = none`), collecting
every emitted `Event` in program order and returning `(events, finalState)`. -/
noncomputable def runCompiledBody (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    Nat → Option (List Event × BlockState)
  | 0 => none
  | fuel + 1 => do
    let cut ← pc.prepare args s
    match cut.next with
    | none => return ([], cut.evaluated.state)
    | some (group, rest) =>
      let events : List Event := group.head.event :: group.tail.map (·.event)
      let (more, finalState) ← runCompiledBody args
        (rest.resume group (List.replicate (group.tail.length + 1) none))
        cut.evaluated.state fuel
      return (events ++ more, finalState)

/-- Advance `Cursor.prepare` for exactly `n` cuts, returning `(events, nextCursor, nextState)`. -/
private noncomputable def takeCuts (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    Nat → Option (List Event × Cursor × BlockState)
  | 0 => some ([], pc, s)
  | n + 1 => do
    let cut ← pc.prepare args s
    let (group, rest) ← cut.next
    let events : List Event := group.head.event :: group.tail.map (·.event)
    let (more, pc', s') ← takeCuts args
      (rest.resume group (List.replicate (group.tail.length + 1) none))
      cut.evaluated.state n
    return (events ++ more, pc', s')

private theorem runCompiledBody_of_takeCuts {args pc s n fuel ev1 pc1 s1 ev2 sFinal}
    (ht : takeCuts args pc s n = some (ev1, pc1, s1))
    (hr : runCompiledBody args pc1 s1 fuel = some (ev2, sFinal)) :
    runCompiledBody args pc s (n + fuel) = some (ev1 ++ ev2, sFinal) := by
  induction n generalizing pc s ev1 with
  | zero =>
    simp only [takeCuts, Option.some.injEq, Prod.mk.injEq] at ht
    obtain ⟨rfl, rfl, rfl⟩ := ht
    simpa using hr
  | succ n ih =>
    unfold takeCuts at ht
    cases hprep : pc.prepare args s with
    | none => simp [hprep] at ht
    | some cut =>
      simp only [hprep, Bind.bind, Option.bind] at ht
      cases hnext : cut.next with
      | none => simp [hnext] at ht
      | some gr =>
        rcases gr with ⟨g, rest⟩
        simp only [hnext] at ht
        cases htake : takeCuts args (rest.resume g (List.replicate (g.tail.length + 1) none)) cut.evaluated.state n with
        | none => simp [htake] at ht
        | some res =>
          rcases res with ⟨more, pc', s'⟩
          simp only [htake, pure, Option.some.injEq, Prod.mk.injEq] at ht
          obtain ⟨rfl, rfl, rfl⟩ := ht
          rw [Nat.succ_add, runCompiledBody]
          simp only [hprep, hnext, Bind.bind, Option.bind, ih htake, pure, List.append_assoc]

/-- Structural pieces of `compiledRingBody`'s loop after `signal_wait_until`. -/
private def loopBodyNodes : List Node :=
  match compiledRingBody.nodes with
  | [_, .loop _ _ b] => b
  | _ => []

private def afterWaitRedNodes : List Node :=
  match loopBodyNodes with
  | [_, _, _, _, _, .branch _ _ [_, _, condNode, brNode]] => [condNode, brNode]
  | _ => []

private def afterK21InPlaceNodes : List Node :=
  match loopBodyNodes with
  | [_, _, _, _, _, .branch _ _ [_, _, _, .branch _ _ (_ :: rest)]] => rest
  | _ => []

private def afterSyncNodes : List Node :=
  match afterK21InPlaceNodes with
  | _ :: rest => rest
  | _ => []

private def stageBindStmt (stage : Nat) : Stmt :=
  .assign .int [] "stage" (.constInt (stage : Int))

/-- Exact continuation cursor right after `signal_wait_until` at stage `k ∈ {1, 2, 3}`. -/
private def cursorAtK21 (phase : Nat) (remStages : List Nat) (waits : List Nat) : Cursor where
  work := [.code afterWaitRedNodes, .code [], .iterations (remStages.map stageBindStmt) loopBodyNodes, .code []]
  ctaPhase := phase
  waits := waits

/-- Exact continuation cursor right after `__syncthreads()` bump at stage `k ∈ {1, 2}`. -/
private def cursorAfterSyncBump (r : Fin 4) (phase : Nat) (remStages : List Nat) (waits : List Nat) : Cursor where
  work := [
    .emit { head := .mk (.wait (.phase (ringCta r) 0) .ge phase (.atomic .cta .acquire)) none },
    .code afterSyncNodes,
    .code [],
    .code [],
    .iterations (remStages.map stageBindStmt) loopBodyNodes,
    .code []
  ]
  ctaPhase := phase
  waits := waits

/-- Abstract post-K21 register update (leaving `mem` and the two BF16 tile values opaque so
kernel reduction on subsequent non-K21 cuts never unfolds `ℝ`). -/
private def afterK21State (s : BlockState) (tLhs tRhs : Tile .bf16 [2])
    (mem' : RegionName → Nat → MemCell) : BlockState :=
  let tOffs : Tile .int [2] := ⟨fun i => (i.1.val : Int)⟩
  let tMask : Tile .bool [2] := ⟨fun _ => Bool.true⟩
  { (((((s.setReg "n" .int [] (Tile.scalar (0 : Int)))
      |>.setReg "offs" .int [2] tOffs)
      |>.setReg "mask" .bool [2] tMask)
      |>.setReg "lhs" .bf16 [2] tLhs)
      |>.setReg "rhs" .bf16 [2] tRhs) with mem := mem' }

private def stageCondName : RegName := "__triton_dist_control_4_0_12_1_3_condition"

private def stageCondStmts : List Stmt :=
  match afterWaitRedNodes with
  | [.code ss, _] => ss
  | _ => []

/-- Exact state after evaluating the `stage == num_ranks - 1` branch-condition statement. -/
private noncomputable def evalStageCond (s : BlockState) : Option BlockState :=
  stepPrefixCode stageCondStmts s

private def emptyBlockState : BlockState where
  mem := fun _ _ => .of .nat 0
  regs := fun _ _ _ => none
  pids := fun _ => 0
  undef := fun _ _ => 0
  numPids := fun _ => 1

private def dummyCallSite : CallSite where
  id := 0
  call := .handoff Bool.false
  operands := []
  dest := none
  waitSource := none
  operandTypes := []
  sourceStorage := []

private def site4CallSite : CallSite :=
  match afterK21InPlaceNodes with
  | .site s :: _ => s
  | _ => dummyCallSite

private def site5CallSite : CallSite :=
  match afterSyncNodes with
  | [_, .site s] => s
  | _ => dummyCallSite

private def site0CallSite : CallSite :=
  match loopBodyNodes with
  | _ :: .site s :: _ => s
  | _ => dummyCallSite

private def site1CallSite : CallSite :=
  match loopBodyNodes.drop 2 with
  | _ :: .site s :: _ => s
  | _ => dummyCallSite

private def site3CallSite : CallSite :=
  match loopBodyNodes.drop 5 with
  | [.branch _ _ (_ :: .site s :: _)] => s
  | _ => dummyCallSite

-- Non-looping constructor-specific unfolding lemmas for `visit*`.
private theorem visitNodes_nil (args : LaunchArgs) (p : Prefix) (pc : Cursor) :
    visitNodes args [] p pc = some (Advance.more p pc) := by rw [visitNodes.eq_def]

private theorem visitNodes_cons (args : LaunchArgs) (n : Node) (rest : List Node) (p : Prefix) (pc : Cursor) :
    visitNodes args (n :: rest) p pc =
      (visitNode args n p pc).bind fun
        | Advance.more p' k => visitNodes args rest p' k
        | Advance.cut p' evt k => some (Advance.cut p' evt { k with work := k.work ++ [.code rest] }) := by
  rw [visitNodes.eq_def]; rfl

private theorem visitNode_code (args : LaunchArgs) (ss : List Stmt) (p : Prefix) (pc : Cursor) :
    visitNode args (.code ss) p pc = (Prefix.run p ss).bind fun p' => some (Advance.more p' pc) := by
  rw [visitNode.eq_def]; rfl

private theorem visitNode_site (args : LaunchArgs) (site : CallSite) (p : Prefix) (pc : Cursor) :
    visitNode args (.site site) p pc =
      (lowerSite args pc p.state site).bind fun (next, work) => visitSite p next work := by
  rw [visitNode.eq_def]; rfl

private theorem visitNode_branch (args : LaunchArgs) (cond : RegName) (yes no : List Node) (p : Prefix) (pc : Cursor) :
    visitNode args (.branch cond yes no) p pc =
      (p.state.regs .bool [] cond).bind fun v =>
        if v.data PUnit.unit then visitNodes args yes p pc else visitNodes args no p pc := by
  rw [visitNode.eq_def]; rfl

private theorem visitWork_nil (args : LaunchArgs) (p : Prefix) (pc : Cursor) :
    visitWork args [] p pc = some ⟨p, none⟩ := by rw [visitWork.eq_def]

private theorem visitWork_code (args : LaunchArgs) (ns : List Node) (rest : List Work) (p : Prefix) (pc : Cursor) :
    visitWork args (.code ns :: rest) p pc =
      (visitNodes args ns p pc).bind fun
        | Advance.more p' k => visitWork args rest p' k
        | Advance.cut p' evt k => some ⟨p', some (evt, { k with work := k.work ++ rest })⟩ := by
  rw [visitWork.eq_def]; rfl

private theorem visitWork_emit (args : LaunchArgs) (g : SiteGroup) (rest : List Work) (p : Prefix) (pc : Cursor) :
    visitWork args (.emit g :: rest) p pc = some ⟨p, some (g, { pc with work := rest })⟩ := by
  rw [visitWork.eq_def]; rfl

private theorem visitWork_finishWait (args : LaunchArgs) (id : Nat) (rest : List Work) (p : Prefix) (pc : Cursor) :
    visitWork args (.finishWait id :: rest) p pc =
      visitWork args rest p { pc with waits := id :: pc.waits } := by
  rw [visitWork.eq_def]
  change (visitWork args rest p { pc with waits := id :: pc.waits }).bind some = _
  cases visitWork args rest p { pc with waits := id :: pc.waits } <;> rfl

private theorem visitWork_iterations (args : LaunchArgs) (bs : List Stmt) (body : List Node)
    (rest : List Work) (p : Prefix) (pc : Cursor) :
    visitWork args (.iterations bs body :: rest) p pc =
      (visitIterations (visitNodes args body) body bs p pc).bind fun
        | Advance.more p' k => visitWork args rest p' k
        | Advance.cut p' evt k => some ⟨p', some (evt, { k with work := k.work ++ rest })⟩ := by
  rw [visitWork.eq_def]; rfl

private theorem visitIterations_nil (visit : Prefix → Cursor → Option Advance) (body : List Node)
    (p : Prefix) (pc : Cursor) :
    visitIterations visit body [] p pc = some (Advance.more p pc) := by
  rw [visitIterations.eq_def]

private theorem visitIterations_cons (visit : Prefix → Cursor → Option Advance) (body : List Node)
    (b : Stmt) (bs : List Stmt) (p : Prefix) (pc : Cursor) :
    visitIterations visit body (b :: bs) p pc =
      (Prefix.run p [b]).bind fun p1 =>
        (visit p1 pc).bind fun
          | Advance.more p' k => visitIterations visit body bs p' k
          | Advance.cut p' evt k => some (Advance.cut p' evt { k with work := k.work ++ [.iterations bs body] }) := by
  rw [visitIterations.eq_def]; rfl

private theorem visitSite_nil (p : Prefix) (pc : Cursor) :
    visitSite p pc [] = some (Advance.more p pc) := by rw [visitSite.eq_def]

private theorem visitSite_emit (p : Prefix) (pc : Cursor) (e : SiteGroup) (more : List Work) :
    visitSite p pc (.emit e :: more) = some (Advance.cut p e { pc with work := more }) := by
  rw [visitSite.eq_def]

private theorem visitSite_code (p : Prefix) (pc : Cursor) (ss : List Stmt) (more : List Work) :
    visitSite p pc (.code [.code ss] :: more) =
      (Prefix.run p ss).bind fun p' => visitSite p' pc more := by
  rw [visitSite.eq_def]; rfl

private theorem lowerSite4_any (r : Fin 4) (pc : Cursor) (s : BlockState) :
    lowerSite (ringArgs r) pc s site4CallSite =
      some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [Work.emit { head := .mk (.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩) none },
         Work.emit { head := .mk (.wait (.phase (ringCta r) 0) .ge (pc.ctaPhase + 1) (.atomic .cta .acquire)) none }]) := by
  fin_cases r <;>
    (change some ({ pc with ctaPhase := pc.ctaPhase + 1 },
        [Work.emit { head := .mk (.bump ⟨.phase (ringCta _) 0, .add, 1, .atomic .cta .release⟩) none },
         Work.emit { head := .mk (.wait (.phase (ringCta _) 0) .ge ((pc.ctaPhase + 1) * 1) (.atomic .cta .acquire)) none }]) = _;
     simp only [Nat.mul_one])

private theorem lowerSite1_any (r : Fin 4) (pc : Cursor) (waits : List Nat) (s : BlockState)
    (hw : pc.waits = 0 :: waits) :
    lowerSite (ringArgs r) pc s site1CallSite =
      some (pc, [Work.code [.code [.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")]]]) := by
  cases pc; simp only at hw; subst hw; fin_cases r <;> rfl'

private theorem cursor_prepare_ring (r : Fin 4) (pc : Cursor) (s : BlockState)
    (hinv : pc.invalid = Bool.false) (hret : pc.returned = none) (hsimt : pc.wholeSimt = Bool.false) :
    pc.prepare (ringArgs r) s = visitWork (ringArgs r) pc.work ⟨s, []⟩ { pc with work := [], returned := none } := by
  have hrLt : ((ringArgs r).agent.cta?.isSome && decide ((ringArgs r).agent.rankOf < (ringArgs r).numRanks)) = Bool.true := by
    fin_cases r <;> decide
  unfold Cursor.prepare Cursor.enter
  simp only [hrLt, hinv, hret, hsimt, Bool.not_false, Bool.true_or, Bool.and_true, guard, pure, Bind.bind, Option.bind, ↓reduceIte]

/-- Step Cut 4 (stage 1) or Cut 9 (stage 2): evaluates `stage == num_ranks - 1` (false),
runs `k21InPlaceStmts` symbolically via `step_k21_loop_core`, and emits `__syncthreads()` bump. -/
private theorem step_k21_inplace_cut (r : Fin 4) (seg : Fin 4) (phase : Nat)
    (remStages waits : List Nat) (s0 sCond : BlockState) (a0 a1 b0 b1 : ℝ)
    (hcond : evalStageCond s0 = some sCond)
    (hbranchFalse : sCond.regs .bool [] stageCondName = some (Tile.scalar Bool.false))
    (hpid : sCond.regs .nat [] "pid" = some (Tile.scalar (0 : Nat)))
    (hnb : sCond.regs .int [] "n_blocks" = some (Tile.scalar (1 : Int)))
    (hnp : sCond.regs .nat [] "num_pid" = some (Tile.scalar (1 : Nat)))
    (hN : sCond.regs .int [] "N" = some (Tile.scalar (2 : Int)))
    (hInPtr : sCond.regs .ptr [] "in_seg_ptr" = some (Tile.scalar (⟨"in"⟩, 2 * seg.val)))
    (hRedPtr : sCond.regs .ptr [] "red_seg_ptr" = some (Tile.scalar (⟨"red"⟩, 2 * seg.val)))
    (ha0 : sCond.mem "in" (2 * seg.val) = .of .bf16 (some a0))
    (ha1 : sCond.mem "in" (2 * seg.val + 1) = .of .bf16 (some a1))
    (hb0 : sCond.mem "red" (2 * seg.val) = .of .bf16 (some b0))
    (hb1 : sCond.mem "red" (2 * seg.val + 1) = .of .bf16 (some b1)) :
    let tLhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some a0 else some a1⟩
    let tRhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some b0 else some b1⟩
    let mem' :=
      ((sCond.writeMemTyped .bf16 "red" (2 * seg.val) (some (a0 + b0)))
        |>.writeMemTyped .bf16 "red" (2 * seg.val + 1) (some (a1 + b1))).mem
    ∃ cut, (cursorAtK21 phase remStages waits).prepare (ringArgs r) s0 = some cut ∧
      cut.evaluated.state = afterK21State sCond tLhs tRhs mem' ∧
      cut.next = some (
        { head := .mk (.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩) none },
        cursorAfterSyncBump r (phase + 1) remStages waits) := by
  intro tLhs tRhs mem'
  have hk21 := (step_k21_loop_core Bool.false seg sCond a0 a1 b0 b1
    hpid hnb hnp hN hInPtr hRedPtr
    (readMemValue_bf16_of_mem ha0) (readMemValue_bf16_of_mem ha1)
    (readMemValue_bf16_of_mem hb0) (readMemValue_bf16_of_mem hb1)).1
  simp only [Bool.false_eq_true, ↓reduceIte] at hk21
  have hk21p : stepPrefixCode k21InPlaceStmts sCond = some (afterK21State sCond tLhs tRhs mem') := by
    rw [stepPrefixCode_eq]; exact hk21
  have hcondStmts : afterWaitRedNodes =
      [.code stageCondStmts,
       .branch stageCondName [.code k21OutStmts] (.code k21InPlaceStmts :: .site site4CallSite :: afterSyncNodes)] := rfl
  have hnoAtCond : noAtomicStmts stageCondStmts = Bool.true := rfl
  have hnoAtK21 : noAtomicStmts k21InPlaceStmts = Bool.true := rfl
  refine ⟨⟨⟨afterK21State sCond tLhs tRhs mem', stageCondStmts ++ k21InPlaceStmts⟩,
      some ({ head := .mk (.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩) none },
            cursorAfterSyncBump r (phase + 1) remStages waits)⟩,
    ?_, rfl, rfl⟩
  rw [cursor_prepare_ring r _ _ rfl rfl rfl]
  simp only [cursorAtK21, hcondStmts,
    visitWork_code, visitNodes_cons, visitNode_code, visitNode_branch, visitNode_site,
    Prefix.run, hnoAtCond, show stepPrefixCode stageCondStmts s0 = some sCond from hcond,
    guard, pure, Bind.bind, Option.bind, ↓reduceIte,
    List.nil_append, hbranchFalse, Tile.scalar, Bool.false_eq_true,
    hnoAtK21, hk21p, lowerSite4_any, visitSite_emit, List.cons_append,
    cursorAfterSyncBump]

/-- Step Cut 14 (stage 3): evaluates `stage == num_ranks - 1` (true), runs `k21OutStmts`
symbolically via `step_k21_loop_core`, and terminates cleanly at `next = none`. -/
private theorem step_k21_out_cut (r : Fin 4) (phase : Nat)
    (waits : List Nat) (s0 sCond : BlockState) (a0 a1 b0 b1 : ℝ)
    (hcond : evalStageCond s0 = some sCond)
    (hbranchTrue : sCond.regs .bool [] stageCondName = some (Tile.scalar Bool.true))
    (hpid : sCond.regs .nat [] "pid" = some (Tile.scalar (0 : Nat)))
    (hnb : sCond.regs .int [] "n_blocks" = some (Tile.scalar (1 : Int)))
    (hnp : sCond.regs .nat [] "num_pid" = some (Tile.scalar (1 : Nat)))
    (hN : sCond.regs .int [] "N" = some (Tile.scalar (2 : Int)))
    (hInPtr : sCond.regs .ptr [] "in_seg_ptr" = some (Tile.scalar (⟨"in"⟩, 2 * r.val)))
    (hRedPtr : sCond.regs .ptr [] "red_seg_ptr" = some (Tile.scalar (⟨"red"⟩, 2 * r.val)))
    (ha0 : sCond.mem "in" (2 * r.val) = .of .bf16 (some a0))
    (ha1 : sCond.mem "in" (2 * r.val + 1) = .of .bf16 (some a1))
    (hb0 : sCond.mem "red" (2 * r.val) = .of .bf16 (some b0))
    (hb1 : sCond.mem "red" (2 * r.val + 1) = .of .bf16 (some b1)) :
    let tLhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some a0 else some a1⟩
    let tRhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some b0 else some b1⟩
    let mem' :=
      ((sCond.writeMemTyped .bf16 "out" 0 (some (a0 + b0)))
        |>.writeMemTyped .bf16 "out" 1 (some (a1 + b1))).mem
    ∃ cut, (cursorAtK21 phase [] waits).prepare (ringArgs r) s0 = some cut ∧
      cut.evaluated.state = afterK21State sCond tLhs tRhs mem' ∧
      cut.next = none := by
  intro tLhs tRhs mem'
  have hk21 := (step_k21_loop_core Bool.true r sCond a0 a1 b0 b1
    hpid hnb hnp hN hInPtr hRedPtr
    (readMemValue_bf16_of_mem ha0) (readMemValue_bf16_of_mem ha1)
    (readMemValue_bf16_of_mem hb0) (readMemValue_bf16_of_mem hb1)).1
  simp only [↓reduceIte] at hk21
  have hk21p : stepPrefixCode k21OutStmts sCond = some (afterK21State sCond tLhs tRhs mem') := by
    rw [stepPrefixCode_eq]; exact hk21
  have hcondStmts : afterWaitRedNodes =
      [.code stageCondStmts,
       .branch stageCondName [.code k21OutStmts] (.code k21InPlaceStmts :: afterK21InPlaceNodes)] := rfl
  have hnoAtCond : noAtomicStmts stageCondStmts = Bool.true := rfl
  have hnoAtK21 : noAtomicStmts k21OutStmts = Bool.true := rfl
  refine ⟨⟨⟨afterK21State sCond tLhs tRhs mem', stageCondStmts ++ k21OutStmts⟩, none⟩,
    ?_, rfl, rfl⟩
  rw [cursor_prepare_ring r _ _ rfl rfl rfl]
  simp only [cursorAtK21, hcondStmts, List.map_nil,
    visitWork_code, visitWork_iterations, visitWork_nil, visitIterations_nil,
    visitNodes_cons, visitNodes_nil, visitNode_code, visitNode_branch,
    Prefix.run, hnoAtCond, show stepPrefixCode stageCondStmts s0 = some sCond from hcond,
    guard, pure, Bind.bind, Option.bind, ↓reduceIte,
    List.nil_append, hbranchTrue, Tile.scalar, hnoAtK21, hk21p]

/-- Live scalar & pointer register invariant carried across ring stages `k : Fin 4`. -/
structure RingLiveRegs (r k : Fin 4) (s : BlockState) : Prop where
  rank : s.regs .int [] "rank" = some (Tile.scalar (r.val : Int))
  numRanks : s.regs .int [] "num_ranks" = some (Tile.scalar (4 : Int))
  nVal : s.regs .int [] "N" = some (Tile.scalar (2 : Int))
  toRank : s.regs .int [] "to_rank" = some (Tile.scalar ((toRank r).val : Int))
  pid : s.regs .nat [] "pid" = some (Tile.scalar (0 : Nat))
  nBlocks : s.regs .int [] "n_blocks" = some (Tile.scalar (1 : Int))
  numPid : s.regs .nat [] "num_pid" = some (Tile.scalar (1 : Nat))
  stage : s.regs .int [] "stage" = some (Tile.scalar (k.val : Int))
  segment : s.regs .int [] "segment" = some (Tile.scalar ((segOf r k).val : Int))
  inPtr : s.regs .ptr [] "in_seg_ptr" = some (Tile.scalar (⟨"in"⟩, 2 * (segOf r k).val))
  redPtr : s.regs .ptr [] "red_seg_ptr" = some (Tile.scalar (⟨"red"⟩, 2 * (segOf r k).val))

private theorem RingLiveRegs.afterK21 {r k : Fin 4} {s : BlockState} (h : RingLiveRegs r k s)
    (tLhs tRhs : Tile .bf16 [2]) (mem' : RegionName → Nat → MemCell) :
    RingLiveRegs r k (afterK21State s tLhs tRhs mem') := by
  have hkeep : ∀ dt sh name,
      name ≠ "n" → name ≠ "offs" → name ≠ "mask" → name ≠ "lhs" → name ≠ "rhs" →
      (afterK21State s tLhs tRhs mem').regs dt sh name = s.regs dt sh name := by
    intro dt sh name h1 h2 h3 h4 h5
    change (((((s.setReg "n" _ _ _).setReg "offs" _ _ _).setReg "mask" _ _ _).setReg "lhs" _ _ _).setReg "rhs" _ _ _).regs dt sh name = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h5,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h4,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h3,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h2,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h1]
  exact {
    rank := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.rank
    numRanks := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.numRanks
    nVal := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.nVal
    toRank := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.toRank
    pid := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.pid
    nBlocks := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.nBlocks
    numPid := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.numPid
    stage := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.stage
    segment := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.segment
    inPtr := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.inPtr
    redPtr := by rw [hkeep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide)]; exact h.redPtr
  }

private theorem evalOp_eq_int (a b : Op .int []) (s : BlockState) :
    evalOp (.eq .int .nil a b) s =
      (evalOp a s).bind (fun va =>
        (evalOp b s).bind (fun vb =>
          some (Tile.scalar (decide (va.data () = vb.data ()))))) := by
  rw [evalOp]
  cases evalOp a s with
  | none => rfl
  | some va =>
    dsimp only [Option.bind_some]
    cases evalOp b s <;> rfl

/-- Evaluate `stage == num_ranks - 1` symbolically from `RingLiveRegs r k s`. -/
private theorem evalStageCond_of_live {r k : Fin 4} {s : BlockState} (h : RingLiveRegs r k s) :
    let b : Bool := decide (k.val = 3)
    let s' := s.setReg stageCondName .bool [] (Tile.scalar b)
    evalStageCond s = some s' ∧
    s'.regs .bool [] stageCondName = some (Tile.scalar b) ∧
    RingLiveRegs r k s' ∧
    s'.mem = s.mem := by
  have hev : evalOp (.eq .int .nil (.ref .int [] "stage")
      (.sub .int .nil (.ref .int [] "num_ranks") (.constInt 1))) s =
      some (Tile.scalar (decide (k.val = 3))) := by
    rw [evalOp_eq_int, evalOp_ref, h.stage, evalOp_sub, evalOp_ref, h.numRanks]
    rw [show evalOp (.constInt 1) s = some (Tile.scalar (1 : Int)) from by rw [evalOp]]
    fin_cases k <;> rfl
  have hkeep : ∀ dt sh name, name ≠ stageCondName →
      (s.setReg stageCondName .bool [] (Tile.scalar (decide (k.val = 3)))).regs dt sh name = s.regs dt sh name :=
    fun dt sh name hne => BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne
  refine ⟨?_, BlockState.setReg_same .., ?_, rfl⟩
  · change stepPrefixCode [.assign .bool [] stageCondName _] s = _
    simp only [stepPrefixCode, stepPrefixStmt, hev, Bind.bind, Option.bind, pure]
  · exact {
      rank := by rw [hkeep _ _ _ (by decide)]; exact h.rank
      numRanks := by rw [hkeep _ _ _ (by decide)]; exact h.numRanks
      nVal := by rw [hkeep _ _ _ (by decide)]; exact h.nVal
      toRank := by rw [hkeep _ _ _ (by decide)]; exact h.toRank
      pid := by rw [hkeep _ _ _ (by decide)]; exact h.pid
      nBlocks := by rw [hkeep _ _ _ (by decide)]; exact h.nBlocks
      numPid := by rw [hkeep _ _ _ (by decide)]; exact h.numPid
      stage := by rw [hkeep _ _ _ (by decide)]; exact h.stage
      segment := by rw [hkeep _ _ _ (by decide)]; exact h.segment
      inPtr := by rw [hkeep _ _ _ (by decide)]; exact h.inPtr
      redPtr := by rw [hkeep _ _ _ (by decide)]; exact h.redPtr
    }

/-- Phase 0 (Cuts 0–3): stage 0 `waitIn` + `put`, stage 1 `waitIn` + `waitRed`. -/
private def evs03 (r : Fin 4) : List Event :=
  [ (waitInEmit r (segOf r ⟨0, by decide⟩)).event,
    .initiate (flatRingTransfer r ⟨0, by decide⟩),
    (waitInEmit r (segOf r ⟨1, by decide⟩)).event,
    (waitRedEmit r (segOf r ⟨1, by decide⟩)).event ]

/-- Phase 2 / Phase 4 (Cuts 5–8 for `h = 0`, Cuts 10–13 for `h = 1`):
`__syncthreads()` wait, `put` for stage `h + 1`, then `waitIn` and `waitRed` for stage `h + 2`. -/
private def evsBetween (r : Fin 4) (h : Fin 2) : List Event :=
  [ .wait (.phase (ringCta r) 0) .ge (h.val + 1) (.atomic .cta .acquire),
    .initiate (flatRingTransfer r ⟨h.val + 1, by omega⟩),
    (waitInEmit r (segOf r ⟨h.val + 2, by omega⟩)).event,
    (waitRedEmit r (segOf r ⟨h.val + 2, by omega⟩)).event ]

private noncomputable def phase0Summary (r : Fin 4) (mem : RegionName → Nat → MemCell) :
    Option (List Event × Cursor ×
      Option (Tile .int []) × Option (Tile .int []) × Option (Tile .int []) ×
      Option (Tile .int []) × Option (Tile .nat []) × Option (Tile .int []) ×
      Option (Tile .nat []) × Option (Tile .int []) × Option (Tile .int []) ×
      Option (Tile .ptr []) × Option (Tile .ptr []) × (RegionName → Nat → MemCell)) :=
  match takeCuts (ringArgs r) compiledRingBody.start (ringBlockState r mem) 4 with
  | none => none
  | some (evs, pc, st) =>
    some (evs, pc,
      st.regs .int [] "rank", st.regs .int [] "num_ranks", st.regs .int [] "N",
      st.regs .int [] "to_rank", st.regs .nat [] "pid", st.regs .int [] "n_blocks",
      st.regs .nat [] "num_pid", st.regs .int [] "stage", st.regs .int [] "segment",
      st.regs .ptr [] "in_seg_ptr", st.regs .ptr [] "red_seg_ptr", st.mem)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 4000000 in
private theorem phase0_summary_eq (r : Fin 4) (mem : RegionName → Nat → MemCell) :
    phase0Summary r mem =
      some (evs03 r, cursorAtK21 0 [2, 3] [0, 0],
        some (Tile.scalar (r.val : Int)),
        some (Tile.scalar (4 : Int)),
        some (Tile.scalar (2 : Int)),
        some (Tile.scalar ((toRank r).val : Int)),
        some (Tile.scalar (0 : Nat)),
        some (Tile.scalar (1 : Int)),
        some (Tile.scalar (1 : Nat)),
        some (Tile.scalar (1 : Int)),
        some (Tile.scalar ((segOf r ⟨1, by decide⟩).val : Int)),
        some (Tile.scalar (⟨"in"⟩, 2 * (segOf r ⟨1, by decide⟩).val)),
        some (Tile.scalar (⟨"red"⟩, 2 * (segOf r ⟨1, by decide⟩).val)),
        mem) := by
  fin_cases r <;> rfl'

private theorem phase0_cuts (r : Fin 4) (mem : RegionName → Nat → MemCell) :
    ∃ st4,
      takeCuts (ringArgs r) compiledRingBody.start (ringBlockState r mem) 4 =
        some (evs03 r, cursorAtK21 0 [2, 3] [0, 0], st4) ∧
      RingLiveRegs r ⟨1, by decide⟩ st4 ∧
      st4.mem = mem := by
  have hs := phase0_summary_eq r mem
  unfold phase0Summary at hs
  cases htc : takeCuts (ringArgs r) compiledRingBody.start (ringBlockState r mem) 4 with
  | none => simp [htc] at hs
  | some res =>
    rcases res with ⟨evs, pc, st4⟩
    simp only [htc, Option.some.injEq, Prod.mk.injEq] at hs
    obtain ⟨rfl, rfl, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, hmem⟩ := hs
    exact ⟨st4, rfl, ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11⟩, hmem⟩

private theorem evalOp_ptrBase_region (reg : RegionName) (s : BlockState) :
    evalOp (.ptrBase (d := .real) reg) s = some (Tile.scalar (reg, 0)) := by
  rw [evalOp]; rfl

private theorem evalOp_ptrAdd_nil (p : Op .ptr []) (off : Op .nat []) (s : BlockState) :
    evalOp (.ptrAdd .nil p off) s =
      (evalOp p s).bind (fun vp =>
        (evalOp off s).bind (fun vo =>
          some (Tile.scalar ((vp.data ()).1, (vp.data ()).2 + vo.data ())))) := by
  rw [evalOp]
  cases evalOp p s with
  | none => rfl
  | some vp =>
    dsimp only [Option.bind_some]
    cases evalOp off s <;> rfl

private theorem operandType_mem {site : CallSite} {src : Lean.Syntax} {reg : ResultRegister}
    (h : CallSite.operandType site src = some reg) : reg ∈ site.operandTypes := by
  unfold CallSite.operandType at h
  cases ho : operandName src with
  | none => simp [ho] at h
  | some name =>
    simp [ho] at h
    exact List.mem_of_find?_eq_some h

private theorem lowerDL_eq_of_operands {args : LaunchArgs} {pc : Cursor} {site : CallSite}
    {call : DL.Call} {s t : BlockState}
    (hreg : ∀ reg ∈ site.operandTypes, s.regs reg.dtype reg.shape reg.name = t.regs reg.dtype reg.shape reg.name) :
    lowerDL args pc s site call = lowerDL args pc t site call := by
  have hval : ∀ src lane, operandValue s site src lane = operandValue t site src lane := by
    intro src lane
    unfold operandValue
    cases h : CallSite.operandType site src with
    | none => rfl
    | some reg =>
      simp only [Bind.bind, Option.bind, readOperand, hreg reg (operandType_mem h)]
  have hnat : operandNat s site = operandNat t site := by
    funext src; unfold operandNat
    cases h : CallSite.operandType site src with
    | none => rfl
    | some reg =>
      simp only [Bind.bind, Option.bind, readOperand, hreg reg (operandType_mem h)]
  have hscalar : scalarAddress s site args = scalarAddress t site args := by
    funext src; simp only [scalarAddress, operandAddress, hval]
  simp only [lowerDL, hnat, hscalar]

private theorem bytesAt_eq {args : LaunchArgs} {site : CallSite} {s t : BlockState}
    (hbr : args.byteRange s = args.byteRange t)
    (hsc : scalarAddress s site args = scalarAddress t site args)
    (hn : operandNat s site = operandNat t site) :
    bytesAt s site args = bytesAt t site args := by
  funext src count
  simp only [bytesAt, hbr, hsc, hn]

private theorem lowerShmem_eq {args : LaunchArgs} {pc : Cursor} {site : CallSite} {call : Shmem.Call}
    {s t : BlockState}
    (hnat : operandNat s site = operandNat t site)
    (hnv : nvSignalOperand s site = nvSignalOperand t site)
    (hscalar : scalarAddress s site args = scalarAddress t site args)
    (hbytes : bytesAt s site args = bytesAt t site args) :
    lowerShmem args pc s site call = lowerShmem args pc t site call := by
  unfold lowerShmem
  rw [hnat, hnv, hscalar, hbytes]

private theorem readOperand_eq {s t : BlockState} {reg : ResultRegister} {lane : Nat}
    (h : s.regs reg.dtype reg.shape reg.name = t.regs reg.dtype reg.shape reg.name) :
    readOperand s reg lane = readOperand t reg lane := by
  unfold readOperand; rw [h]

private theorem lowerShmem_eq_of_operands {args : LaunchArgs} {pc : Cursor} {site : CallSite}
    {call : Shmem.Call} {s t : BlockState}
    (hbyte : ∀ a off count, args.byteRange s a off count = args.byteRange t a off count)
    (hreg : ∀ reg ∈ site.operandTypes, s.regs reg.dtype reg.shape reg.name = t.regs reg.dtype reg.shape reg.name) :
    lowerShmem args pc s site call = lowerShmem args pc t site call := by
  have hval : ∀ src lane, operandValue s site src lane = operandValue t site src lane := by
    intro src lane; unfold operandValue
    cases h : CallSite.operandType site src with
    | none => rfl
    | some reg =>
      dsimp only [Bind.bind, Option.bind]
      exact readOperand_eq (hreg reg (operandType_mem h))
  have hnat : operandNat s site = operandNat t site := by
    funext src; unfold operandNat
    cases h : CallSite.operandType site src with
    | none => rfl
    | some reg =>
      dsimp only [Bind.bind, Option.bind]
      rw [readOperand_eq (hreg reg (operandType_mem h))]
  have hnv : nvSignalOperand s site = nvSignalOperand t site := by
    funext src
    unfold nvSignalOperand
    have h1 : ∀ (o : Option ResultRegister),
        (∀ reg, o = some reg → readOperand s reg 0 = readOperand t reg 0) →
        (do
          let reg ← o
          guard reg.shape.isEmpty
          let v ← readOperand s reg 0
          let i : Int ← match v with
            | ⟨.int, i⟩ => some i
            | ⟨.nat, n⟩ => some (Int.ofNat n)
            | _ => none
          return (← Frontend.SignalRegion.nvOperand i).toNat) =
        (do
          let reg ← o
          guard reg.shape.isEmpty
          let v ← readOperand t reg 0
          let i : Int ← match v with
            | ⟨.int, i⟩ => some i
            | ⟨.nat, n⟩ => some (Int.ofNat n)
            | _ => none
          return (← Frontend.SignalRegion.nvOperand i).toNat) := by
      intro o ho
      cases o with
      | none => rfl
      | some reg =>
        have hro := ho reg rfl
        have h2 : ∀ (x y : Option MemCell), x = y →
            (do
              guard reg.shape.isEmpty
              let v ← x
              let i : Int ← match v with
                | ⟨.int, i⟩ => some i
                | ⟨.nat, n⟩ => some (Int.ofNat n)
                | _ => none
              return (← Frontend.SignalRegion.nvOperand i).toNat) =
            (do
              guard reg.shape.isEmpty
              let v ← y
              let i : Int ← match v with
                | ⟨.int, i⟩ => some i
                | ⟨.nat, n⟩ => some (Int.ofNat n)
                | _ => none
              return (← Frontend.SignalRegion.nvOperand i).toNat) := by
          rintro _ _ rfl; rfl
        exact h2 _ _ hro
    exact h1 (CallSite.operandType site src) fun reg hr => readOperand_eq (hreg reg (operandType_mem hr))
  have hscalar : scalarAddress s site args = scalarAddress t site args := by
    funext src; simp only [scalarAddress, operandAddress, hval]
  have hbr : args.byteRange s = args.byteRange t :=
    funext fun a => funext fun off => funext fun c => hbyte a off c
  exact lowerShmem_eq hnat hnv hscalar (bytesAt_eq hbr hscalar hnat)

private theorem site5_operandTypes : site5CallSite.operandTypes = [
    ⟨"__triton_dist_site5_arg0", .ptr, []⟩,
    ⟨"__triton_dist_site5_arg1", .ptr, []⟩,
    ⟨"__triton_dist_site5_arg2", .int, []⟩,
    ⟨"__triton_dist_site5_arg3", .ptr, []⟩,
    ⟨"__triton_dist_site5_arg4", .nat, []⟩,
    ⟨"__triton_dist_site5_arg5", .int, []⟩] := rfl

private theorem site0_operandTypes : site0CallSite.operandTypes = [
    ⟨"__triton_dist_site0_arg0", .ptr, []⟩,
    ⟨"__triton_dist_site0_arg1", .nat, []⟩,
    ⟨"__triton_dist_site0_arg2", .nat, []⟩] := rfl

private theorem site3_operandTypes : site3CallSite.operandTypes = [
    ⟨"__triton_dist_site3_arg0", .ptr, []⟩,
    ⟨"__triton_dist_site3_arg1", .nat, []⟩] := rfl

private def site5State (r : Fin 4) (h : Fin 2) : BlockState :=
  let sPrev := segOf r ⟨h.val + 1, by omega⟩
  ((((((emptyBlockState.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)))
      |>.setReg "__triton_dist_site5_arg1" .ptr [] (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)))
      |>.setReg "__triton_dist_site5_arg2" .int [] (Tile.scalar (4 : Int)))
      |>.setReg "__triton_dist_site5_arg3" .ptr [] (Tile.scalar (⟨"red_flag"⟩, sPrev.val)))
      |>.setReg "__triton_dist_site5_arg4" .nat [] (Tile.scalar (1 : Nat)))
      |>.setReg "__triton_dist_site5_arg5" .int [] (Tile.scalar ((toRank r).val : Int)))

private def site0State (r : Fin 4) (h : Fin 2) : BlockState :=
  let sCur := segOf r ⟨h.val + 2, by omega⟩
  (((emptyBlockState.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (⟨"in_flag"⟩, sCur.val)))
      |>.setReg "__triton_dist_site0_arg1" .nat [] (Tile.scalar (1 : Nat)))
      |>.setReg "__triton_dist_site0_arg2" .nat [] (Tile.scalar (1 : Nat)))

private def site3State (r : Fin 4) (h : Fin 2) : BlockState :=
  let sCur := segOf r ⟨h.val + 2, by omega⟩
  ((emptyBlockState.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar (⟨"red_flag"⟩, sCur.val)))
      |>.setReg "__triton_dist_site3_arg1" .nat [] (Tile.scalar (1 : Nat)))

private theorem lowerSite5_concrete (r : Fin 4) (h : Fin 2) (pc : Cursor) :
    lowerSite (ringArgs r) pc (site5State r h) site5CallSite =
      some (pc, [.emit { head := .mk (.initiate (flatRingTransfer r ⟨h.val + 1, by omega⟩)) none }]) := by
  fin_cases r <;> fin_cases h <;> rfl'

private theorem lowerSite0_concrete (r : Fin 4) (h : Fin 2) (pc : Cursor) :
    lowerSite (ringArgs r) pc (site0State r h) site0CallSite =
      some (pc, [Work.emit { head := .mk (waitInEmit r (segOf r ⟨h.val + 2, by omega⟩)).event none },
                 .finishWait 0,
                 .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]]]) := by
  fin_cases r <;> fin_cases h <;> rfl'

private theorem lowerSite3_concrete (r : Fin 4) (h : Fin 2) (pc : Cursor) :
    lowerSite (ringArgs r) pc (site3State r h) site3CallSite =
      some (pc, [.emit { head := .mk (waitRedEmit r (segOf r ⟨h.val + 2, by omega⟩)).event none }]) := by
  fin_cases r <;> fin_cases h <;> rfl'

set_option maxHeartbeats 800000 in
/-- Symbolic 4-cut step between stage `h + 1` (`h : Fin 2`) K21 and stage `h + 2` K21:
steps `__syncthreads()` wait, `putmem_signal_nbi_block`, next-stage `dl.wait`, and
next-stage `signal_wait_until` from ANY `BlockState` satisfying `RingLiveRegs r (h + 1) s0`. -/
private theorem step_between_stages (r : Fin 4) (h : Fin 2)
    (waits : List Nat) (s0 : BlockState)
    (hlive : RingLiveRegs r ⟨h.val + 1, by omega⟩ s0) :
    let remAfter : List Nat := if h.val = 0 then [3] else []
    let remNow : List Nat := (h.val + 2) :: remAfter
    ∃ sNext,
      takeCuts (ringArgs r) (cursorAfterSyncBump r (h.val + 1) remNow waits) s0 4 =
        some (evsBetween r h, cursorAtK21 (h.val + 1) remAfter (0 :: waits), sNext) ∧
      RingLiveRegs r ⟨h.val + 2, by omega⟩ sNext ∧
      sNext.mem = s0.mem := by
  intro remAfter remNow
  let sPrev := segOf r ⟨h.val + 1, by omega⟩
  let sCur := segOf r ⟨h.val + 2, by omega⟩
  -- Cut A: `__syncthreads()` wait (pure `.emit` head, zero register/memory reads)
  let curAfterSyncWait : Cursor := {
    work := [.code afterSyncNodes, .code [], .code [], .iterations (remNow.map stageBindStmt) loopBodyNodes, .code []]
    ctaPhase := h.val + 1
    waits := waits }
  have hCutA : (cursorAfterSyncBump r (h.val + 1) remNow waits).prepare (ringArgs r) s0 =
      some ⟨⟨s0, []⟩, some ({ head := .mk (.wait (.phase (ringCta r) 0) .ge (h.val + 1) (.atomic .cta .acquire)) none },
        curAfterSyncWait)⟩ := by
    rw [cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [cursorAfterSyncBump, visitWork_emit, curAfterSyncWait]
  -- Cut B: stage `h + 1` `putmem_signal_nbi_block`
  let sB1 := s0.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar (⟨"red"⟩, 2 * sPrev.val))
  let sB2 := sB1.setReg "__triton_dist_site5_arg1" .ptr [] (Tile.scalar (⟨"red"⟩, 2 * sPrev.val))
  let sB3 := sB2.setReg "__triton_dist_site5_arg2" .int [] (Tile.scalar (4 : Int))
  let sB4 := sB3.setReg "__triton_dist_site5_arg3" .ptr [] (Tile.scalar (⟨"red_flag"⟩, sPrev.val))
  let sB5 := sB4.setReg "__triton_dist_site5_arg4" .nat [] (Tile.scalar (1 : Nat))
  let sB6 := sB5.setReg "__triton_dist_site5_arg5" .int [] (Tile.scalar ((toRank r).val : Int))
  have hB_code : stepPrefixCode (match afterSyncNodes with | [.code ss, _] => ss | _ => []) s0 = some sB6 := by
    change stepPrefixCode [
      .assign .ptr [] "__triton_dist_site5_arg0" (.ptrAdd .nil (.ref .ptr [] "red_seg_ptr") (.constNat 0)),
      .assign .ptr [] "__triton_dist_site5_arg1" (.ptrAdd .nil (.ref .ptr [] "red_seg_ptr") (.constNat 0)),
      .assign .int [] "__triton_dist_site5_arg2" (.mul .int .nil (.ref .int [] "N") (.constInt 2)),
      .assign .ptr [] "__triton_dist_site5_arg3" (.ptrAdd .nil (.ptrBase (d := .real) ("red_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))),
      .assign .nat [] "__triton_dist_site5_arg4" (.constNat 1),
      .assign .int [] "__triton_dist_site5_arg5" (.ref .int [] "to_rank")
    ] s0 = some sB6
    have e0 : evalOp (.ptrAdd .nil (.ref .ptr [] "red_seg_ptr") (.constNat 0)) s0 = some (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ref, hlive.redPtr, evalOp_constNat]
      simp only [Option.bind_some, Tile.scalar, Nat.add_zero]; rfl
    have e1 : evalOp (.ptrAdd .nil (.ref .ptr [] "red_seg_ptr") (.constNat 0)) sB1 = some (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.redPtr, evalOp_constNat]
      simp only [Option.bind_some, Tile.scalar, Nat.add_zero]; rfl
    have e2 : evalOp (.mul .int .nil (.ref .int [] "N") (.constInt 2)) sB2 = some (Tile.scalar (4 : Int)) := by
      rw [evalOp_mul, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.nVal]
      rw [show evalOp (.constInt 2) sB2 = some (Tile.scalar (2 : Int)) from by rw [evalOp]]; rfl
    have e3 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("red_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))) sB3 =
        some (Tile.scalar (⟨"red_flag"⟩, sPrev.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.segment]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]; rfl
    have e4 : evalOp (.constNat 1) sB4 = some (Tile.scalar (1 : Nat)) := evalOp_constNat 1 sB4
    have e5 : evalOp (.ref .int [] "to_rank") sB5 = some (Tile.scalar ((toRank r).val : Int)) := by
      rw [evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.toRank]
    rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB1 = _
    rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB2 = _
    rw [stepPrefixCode, stepPrefixStmt, e2]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB3 = _
    rw [stepPrefixCode, stepPrefixStmt, e3]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB4 = _
    rw [stepPrefixCode, stepPrefixStmt, e4]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB5 = _
    rw [stepPrefixCode, stepPrefixStmt, e5]; dsimp only [Bind.bind, Option.bind, pure]
    rfl
  let curAfterPut : Cursor := {
    work := [.code [], .code [], .code [], .iterations (remNow.map stageBindStmt) loopBodyNodes, .code []]
    ctaPhase := h.val + 1
    waits := waits }
  have hCutB : ∃ codeB, curAfterSyncWait.prepare (ringArgs r) s0 =
      some ⟨⟨sB6, codeB⟩, some ({ head := .mk (.initiate (flatRingTransfer r ⟨h.val + 1, by omega⟩)) none },
        curAfterPut)⟩ := by
    refine ⟨?_, ?_⟩; rotate_left
    rw [cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [curAfterSyncWait]
    have hAS : afterSyncNodes = [.code (match afterSyncNodes with | [.code ss, _] => ss | _ => []),
        .site site5CallSite] := rfl
    have hnoAtB : noAtomicStmts (match afterSyncNodes with | [.code ss, _] => ss | _ => []) = Bool.true := rfl
    rw [hAS]
    simp only [visitWork_code, visitNodes_cons, visitNode_code, visitNode_site,
      Prefix.run, hnoAtB, hB_code, guard, pure, Bind.bind, Option.bind, List.nil_append, ↓reduceIte]
    have ha0 : sB6.regs .ptr [] "__triton_dist_site5_arg0" = some (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have ha1 : sB6.regs .ptr [] "__triton_dist_site5_arg1" = some (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have ha2 : sB6.regs .int [] "__triton_dist_site5_arg2" = some (Tile.scalar (4 : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have ha3 : sB6.regs .ptr [] "__triton_dist_site5_arg3" = some (Tile.scalar (⟨"red_flag"⟩, sPrev.val)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have ha4 : sB6.regs .nat [] "__triton_dist_site5_arg4" = some (Tile.scalar (1 : Nat)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have ha5 : sB6.regs .int [] "__triton_dist_site5_arg5" = some (Tile.scalar ((toRank r).val : Int)) :=
      BlockState.setReg_same ..
    have hlowB : lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := waits } sB6 site5CallSite =
        some ({ work := [], ctaPhase := h.val + 1, waits := waits },
              [Work.emit { head := .mk (.initiate (flatRingTransfer r ⟨h.val + 1, by omega⟩)) none }]) := by
      have heq : lowerSite (ringArgs r)
          { work := [], ctaPhase := h.val + 1, waits := waits } sB6 site5CallSite =
          lowerSite (ringArgs r)
          { work := [], ctaPhase := h.val + 1, waits := waits } (site5State r h) site5CallSite := by
        change lowerShmem .. = lowerShmem ..
        exact lowerShmem_eq_of_operands (fun _ _ _ => rfl) fun reg hmem => by
          rw [site5_operandTypes] at hmem
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
          rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl
          · rw [ha0]; fin_cases r <;> fin_cases h <;> rfl
          · rw [ha1]; fin_cases r <;> fin_cases h <;> rfl
          · rw [ha2]; fin_cases r <;> fin_cases h <;> rfl
          · rw [ha3]; fin_cases r <;> fin_cases h <;> rfl
          · rw [ha4]; fin_cases r <;> fin_cases h <;> rfl
          · rw [ha5]; fin_cases r <;> fin_cases h <;> rfl
      rw [heq, lowerSite5_concrete]
    rw [hlowB]
    simp only [visitSite_emit, List.nil_append, List.cons_append, curAfterPut]
    rfl
  -- Cut C: next loop iteration (`stage = h + 2`) -> `dl.wait(in_flag + sCur, ...)`
  have hB6_keep : ∀ dt sh name,
      name ≠ "__triton_dist_site5_arg0" → name ≠ "__triton_dist_site5_arg1" →
      name ≠ "__triton_dist_site5_arg2" → name ≠ "__triton_dist_site5_arg3" →
      name ≠ "__triton_dist_site5_arg4" → name ≠ "__triton_dist_site5_arg5" →
      sB6.regs dt sh name = s0.regs dt sh name := by
    intro dt sh name h0 h1 h2 h3 h4 h5
    change ((((((s0.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).regs dt sh name = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h5,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h4,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h3,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h2,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h1,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h0]
  let sC0 := sB6.setReg "stage" .int [] (Tile.scalar ((h.val + 2 : Nat) : Int))
  let sC1 := sC0.setReg "segment" .int [] (Tile.scalar (sCur.val : Int))
  let sC2 := sC1.setReg "seg_off" .int [] (Tile.scalar ((2 * sCur.val : Nat) : Int))
  let sC3 := sC2.setReg "in_seg_ptr" .ptr [] (Tile.scalar (⟨"in"⟩, 2 * sCur.val))
  let sC4 := sC3.setReg "red_seg_ptr" .ptr [] (Tile.scalar (⟨"red"⟩, 2 * sCur.val))
  let sC5 := sC4.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (⟨"in_flag"⟩, sCur.val))
  let sC6 := sC5.setReg "__triton_dist_site0_arg1" .nat [] (Tile.scalar (1 : Nat))
  let sC7 := sC6.setReg "__triton_dist_site0_arg2" .nat [] (Tile.scalar (1 : Nat))
  have hC_code : stepPrefixCode (match loopBodyNodes with | .code ss :: _ => ss | _ => []) sC0 = some sC7 := by
    let divisor : Op .int [] :=
      let d := Op.ref .int [] "num_ranks"
      .intRequire (.ne .int .nil d (.constInt 0)) d
    change stepPrefixCode [
      .assign .int [] "segment" (Op.truncMod .nil (.add .int .nil (.add .int .nil (.ref .int [] "rank") (.ref .int [] "stage")) (.constInt 1)) divisor),
      .assign .int [] "seg_off" (.mul .int .nil (.ref .int [] "segment") (.ref .int [] "N")),
      .assign .ptr [] "in_seg_ptr" (.ptrAdd .nil (.ptrBase (d := .real) ("in" : RegionName)) (.castIntToNat (.ref .int [] "seg_off"))),
      .assign .ptr [] "red_seg_ptr" (.ptrAdd .nil (.ptrBase (d := .real) ("red" : RegionName)) (.castIntToNat (.ref .int [] "seg_off"))),
      .assign .ptr [] "__triton_dist_site0_arg0" (.ptrAdd .nil (.ptrBase (d := .real) ("in_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))),
      .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1),
      .assign .nat [] "__triton_dist_site0_arg2" (.constNat 1)
    ] sC0 = some sC7
    have hRkC0 : sC0.regs .int [] "rank" = some (Tile.scalar (r.val : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide), hlive.rank]
    have hNRC0 : sC0.regs .int [] "num_ranks" = some (Tile.scalar (4 : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide), hlive.numRanks]
    have hNC1 : sC1.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide), hlive.nVal]
    have e0 : evalOp (Op.truncMod .nil (.add .int .nil (.add .int .nil (.ref .int [] "rank") (.ref .int [] "stage")) (.constInt 1)) divisor) sC0 =
        some (Tile.scalar (sCur.val : Int)) := by
      have hnum : evalOp (.add .int .nil (.add .int .nil (.ref .int [] "rank") (.ref .int [] "stage")) (.constInt 1)) sC0 =
          some (Tile.scalar (((r.val + (h.val + 2) + 1 : Nat) : Int))) := by
        rw [evalOp_add, evalOp_add, evalOp_ref, hRkC0, evalOp_ref, BlockState.setReg_same]
        rw [show evalOp (.constInt 1) sC0 = some (Tile.scalar (1 : Int)) from by rw [evalOp]]
        fin_cases r <;> fin_cases h <;> rfl
      have hden : evalOp divisor sC0 = some (Tile.scalar (4 : Int)) := by
        simp only [divisor, evalOp, hNRC0]
        rfl
      have htm := eval_truncMod_of_eq .nil _ _ sC0 _ _ hnum hden
      rw [htm]
      fin_cases r <;> fin_cases h <;> rfl
    have e1 : evalOp (.mul .int .nil (.ref .int [] "segment") (.ref .int [] "N")) sC1 =
        some (Tile.scalar ((2 * sCur.val : Nat) : Int)) := by
      rw [evalOp_mul, evalOp_ref, BlockState.setReg_same, evalOp_ref, hNC1]
      fin_cases r <;> fin_cases h <;> rfl
    have e2 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("in" : RegionName)) (.castIntToNat (.ref .int [] "seg_off"))) sC2 =
        some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref, BlockState.setReg_same]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]
    have e3 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("red" : RegionName)) (.castIntToNat (.ref .int [] "seg_off"))) sC3 =
        some (Tile.scalar (⟨"red"⟩, 2 * sCur.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]
    have e4 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("in_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))) sC4 =
        some (Tile.scalar (⟨"in_flag"⟩, sCur.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]
    have e5 : evalOp (.constNat 1) sC5 = some (Tile.scalar (1 : Nat)) := evalOp_constNat 1 sC5
    have e6 : evalOp (.constNat 1) sC6 = some (Tile.scalar (1 : Nat)) := evalOp_constNat 1 sC6
    rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC1 = _
    rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC2 = _
    rw [stepPrefixCode, stepPrefixStmt, e2]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC3 = _
    rw [stepPrefixCode, stepPrefixStmt, e3]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC4 = _
    rw [stepPrefixCode, stepPrefixStmt, e4]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC5 = _
    rw [stepPrefixCode, stepPrefixStmt, e5]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC6 = _
    rw [stepPrefixCode, stepPrefixStmt, e6]; dsimp only [Bind.bind, Option.bind, pure]
    rfl
  let curAfterWaitIn : Cursor := {
    work := [.finishWait 0,
      .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]],
      .code (loopBodyNodes.drop 2),
      .iterations (remAfter.map stageBindStmt) loopBodyNodes,
      .code []]
    ctaPhase := h.val + 1
    waits := waits }
  have hCutC : ∃ codeC, curAfterPut.prepare (ringArgs r) sB6 =
      some ⟨⟨sC7, codeC⟩, some ({ head := .mk (waitInEmit r sCur).event none }, curAfterWaitIn)⟩ := by
    refine ⟨?_, ?_⟩; rotate_left
    rw [cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [curAfterPut]
    have hrem : remNow.map stageBindStmt = stageBindStmt (h.val + 2) :: remAfter.map stageBindStmt := rfl
    have hLB : loopBodyNodes = .code (match loopBodyNodes with | .code ss :: _ => ss | _ => []) ::
        .site site0CallSite :: loopBodyNodes.drop 2 := rfl
    have hnoAtC : noAtomicStmts (match loopBodyNodes with | .code ss :: _ => ss | _ => []) = Bool.true := rfl
    have hBind : stepPrefixCode [stageBindStmt (h.val + 2)] sB6 = some sC0 := by
      simp only [stepPrefixCode, stepPrefixStmt, stageBindStmt, Bind.bind, Option.bind]
      rw [show evalOp (.constInt ((h.val + 2 : Nat) : Int)) sB6 = some (Tile.scalar ((h.val + 2 : Nat) : Int)) from by rw [evalOp]]
    have hc0 : sC7.regs .ptr [] "__triton_dist_site0_arg0" = some (Tile.scalar (⟨"in_flag"⟩, sCur.val)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have hc1 : sC7.regs .nat [] "__triton_dist_site0_arg1" = some (Tile.scalar (1 : Nat)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have hc2 : sC7.regs .nat [] "__triton_dist_site0_arg2" = some (Tile.scalar (1 : Nat)) :=
      BlockState.setReg_same ..
    rw [hrem]
    simp only [visitWork_code, visitWork_iterations, visitNodes_nil, visitIterations_cons,
      Prefix.run, guard, pure, Bind.bind, Option.bind, List.nil_append, ↓reduceIte,
      show noAtomicStmts [stageBindStmt (h.val + 2)] = Bool.true from rfl, hBind]
    rw [hLB]
    simp only [visitNodes_cons, visitNode_code, visitNode_site, Prefix.run, hnoAtC, hC_code,
      guard, pure, Bind.bind, Option.bind, ↓reduceIte]
    have hlowC : lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := waits } sC7 site0CallSite =
        some ({ work := [], ctaPhase := h.val + 1, waits := waits },
              [Work.emit { head := .mk (waitInEmit r sCur).event none },
               .finishWait 0,
               .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]]]) := by
      have heq : lowerSite (ringArgs r)
          { work := [], ctaPhase := h.val + 1, waits := waits } sC7 site0CallSite =
          lowerSite (ringArgs r)
          { work := [], ctaPhase := h.val + 1, waits := waits } (site0State r h) site0CallSite := by
        change lowerDL .. = lowerDL ..
        apply lowerDL_eq_of_operands
        intro reg hmem
        rw [site0_operandTypes] at hmem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with rfl | rfl | rfl
        · rw [hc0]; fin_cases r <;> fin_cases h <;> rfl
        · rw [hc1]; fin_cases r <;> fin_cases h <;> rfl
        · rw [hc2]; fin_cases r <;> fin_cases h <;> rfl
      rw [heq, lowerSite0_concrete]
    rw [hlowC]
    simp only [visitSite_emit, List.cons_append, List.nil_append, curAfterWaitIn]
    rfl
  -- Cut D: `dl.consume_token` + `stage == 0` (false) -> `signal_wait_until`
  let sD0 := sC7.setReg "__triton_dist_site0_result" .nat [] (Tile.scalar (0 : Nat))
  let sD1 := sD0.setReg "token" .nat [] (Tile.scalar (0 : Nat))
  let sD2 := sD1.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (⟨"in"⟩, 2 * sCur.val))
  let sD3 := sD2.setReg "__triton_dist_site1_result" .ptr [] (Tile.scalar (⟨"in"⟩, 2 * sCur.val))
  let sD4 := sD3.setReg "in_seg_ptr" .ptr [] (Tile.scalar (⟨"in"⟩, 2 * sCur.val))
  let sD5 := sD4.setReg "__triton_dist_control_4_0_12_condition" .bool [] (Tile.scalar Bool.false)
  let sD6 := sD5.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar (⟨"red_flag"⟩, sCur.val))
  let sD7 := sD6.setReg "__triton_dist_site3_arg1" .nat [] (Tile.scalar (1 : Nat))
  have hCutD : ∃ codeD, curAfterWaitIn.prepare (ringArgs r) sC7 =
      some ⟨⟨sD7, codeD⟩, some ({ head := .mk (waitRedEmit r sCur).event none },
        cursorAtK21 (h.val + 1) remAfter (0 :: waits))⟩ := by
    refine ⟨?_, ?_⟩; rotate_left
    have hInC7 : sC7.regs .ptr [] "in_seg_ptr" = some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have hStgC7 : sC7.regs .int [] "stage" = some (Tile.scalar ((h.val + 2 : Nat) : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have hSegC7 : sC7.regs .int [] "segment" = some (Tile.scalar (sCur.val : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    have hD_pre1 : stepPrefixCode (match loopBodyNodes.drop 2 with | .code ss :: _ => ss | _ => []) sD0 = some sD2 := by
      change stepPrefixCode [
        .assign .nat [] "token" (.ref .nat [] "__triton_dist_site0_result"),
        .assign .ptr [] "__triton_dist_site1_arg0" (.ref .ptr [] "in_seg_ptr")
      ] sD0 = some sD2
      have e0 : evalOp (.ref .nat [] "__triton_dist_site0_result") sD0 = some (Tile.scalar (0 : Nat)) := by
        rw [evalOp_ref, BlockState.setReg_same]
      have e1 : evalOp (.ref .ptr [] "in_seg_ptr") sD1 = some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) := by
        rw [evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hInC7]
      rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
      change stepPrefixCode _ sD1 = _
      rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]; rfl
    have hD_preBr : stepPrefixCode (match loopBodyNodes.drop 4 with | .code ss :: _ => ss | _ => []) sD3 = some sD5 := by
      change stepPrefixCode [
        .assign .ptr [] "in_seg_ptr" (.ref .ptr [] "__triton_dist_site1_result"),
        .assign .bool [] "__triton_dist_control_4_0_12_condition" (.eq .int .nil (.ref .int [] "stage") (.constInt 0))
      ] sD3 = some sD5
      have e0 : evalOp (.ref .ptr [] "__triton_dist_site1_result") sD3 = some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) := by
        rw [evalOp_ref, BlockState.setReg_same]
      have e1 : evalOp (.eq .int .nil (.ref .int [] "stage") (.constInt 0)) sD4 = some (Tile.scalar Bool.false) := by
        rw [evalOp_eq_int, evalOp_ref,
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hStgC7]
        rw [show evalOp (.constInt 0) sD4 = some (Tile.scalar (0 : Int)) from by rw [evalOp]]
        fin_cases h <;> rfl
      rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
      change stepPrefixCode _ sD4 = _
      rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]; rfl
    have hD_pre3 : stepPrefixCode (match loopBodyNodes.drop 5 with
        | [.branch _ _ (.code ss :: _)] => ss | _ => []) sD5 = some sD7 := by
      change stepPrefixCode [
        .assign .ptr [] "__triton_dist_site3_arg0" (.ptrAdd .nil (.ptrBase (d := .real) ("red_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))),
        .assign .nat [] "__triton_dist_site3_arg1" (.constNat 1)
      ] sD5 = some sD7
      have e0 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("red_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))) sD5 =
          some (Tile.scalar (⟨"red_flag"⟩, sCur.val)) := by
        rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref,
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hSegC7]
        simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]
      have e1 : evalOp (.constNat 1) sD6 = some (Tile.scalar (1 : Nat)) := evalOp_constNat 1 sD6
      rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
      change stepPrefixCode _ sD6 = _
      rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]; rfl
    have hd0 : sD7.regs .ptr [] "__triton_dist_site3_arg0" = some (Tile.scalar (⟨"red_flag"⟩, sCur.val)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..
    have hd1 : sD7.regs .nat [] "__triton_dist_site3_arg1" = some (Tile.scalar (1 : Nat)) :=
      BlockState.setReg_same ..
    have hD2_ref : sD2.regs .ptr [] "__triton_dist_site1_arg0" = some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) :=
      BlockState.setReg_same ..
    have hD5_cond : sD5.regs .bool [] "__triton_dist_control_4_0_12_condition" = some (Tile.scalar Bool.false) :=
      BlockState.setReg_same ..
    rw [cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [curAfterWaitIn]
    have hDrop2 : loopBodyNodes.drop 2 =
        .code (match loopBodyNodes.drop 2 with | .code ss :: _ => ss | _ => []) ::
        .site site1CallSite ::
        .code (match loopBodyNodes.drop 4 with | .code ss :: _ => ss | _ => []) ::
        [match loopBodyNodes.drop 5 with | [b] => b | _ => .code []] := rfl
    have hBr5 : (match loopBodyNodes.drop 5 with | [b] => b | _ => .code []) =
        .branch "__triton_dist_control_4_0_12_condition"
          (match loopBodyNodes.drop 5 with | [.branch _ y _] => y | _ => [])
          (.code (match loopBodyNodes.drop 5 with | [.branch _ _ (.code ss :: _)] => ss | _ => []) ::
           .site site3CallSite ::
           afterWaitRedNodes) := rfl
    simp only [visitWork_finishWait, visitWork_code, visitNodes_cons, visitNodes_nil, visitNode_code,
      Prefix.run, guard, pure, Bind.bind, Option.bind, List.nil_append, ↓reduceIte,
      show noAtomicStmts [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)] = Bool.true from rfl,
      show stepPrefixCode [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)] sC7 = some sD0 from by
        simp only [stepPrefixCode, stepPrefixStmt, evalOp_constNat, Bind.bind, Option.bind]; rfl]
    rw [hDrop2]
    have hCons : stepPrefixCode [.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")] sD2 =
        some sD3 := by
      simp only [stepPrefixCode, stepPrefixStmt, evalOp_ref, hD2_ref, Bind.bind, Option.bind]; rfl
    simp only [visitNodes_cons, visitNode_code, visitNode_site, Prefix.run, hD_pre1, guard, pure,
      Bind.bind, Option.bind, ↓reduceIte,
      show noAtomicStmts (match loopBodyNodes.drop 2 with | .code ss :: _ => ss | _ => []) = Bool.true from rfl,
      lowerSite1_any r { work := [], ctaPhase := h.val + 1, waits := 0 :: waits } waits sD2 rfl,
      visitSite_code, visitSite_nil,
      show noAtomicStmts [.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")] = Bool.true from rfl,
      hCons,
      show noAtomicStmts (match loopBodyNodes.drop 4 with | .code ss :: _ => ss | _ => []) = Bool.true from rfl,
      hD_preBr]
    rw [hBr5]
    simp only [visitNodes_cons, visitNode_branch, visitNode_code, visitNode_site,
      hD5_cond, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
      Prefix.run, hD_pre3, guard, pure, Bind.bind, Option.bind,
      show noAtomicStmts (match loopBodyNodes.drop 5 with | [.branch _ _ (.code ss :: _)] => ss | _ => []) = Bool.true from rfl]
    have hlowD : lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := 0 :: waits } sD7 site3CallSite =
        some ({ work := [], ctaPhase := h.val + 1, waits := 0 :: waits },
              [Work.emit { head := .mk (waitRedEmit r sCur).event none }]) := by
      have heq : lowerSite (ringArgs r)
          { work := [], ctaPhase := h.val + 1, waits := 0 :: waits } sD7 site3CallSite =
          lowerSite (ringArgs r)
          { work := [], ctaPhase := h.val + 1, waits := 0 :: waits } (site3State r h) site3CallSite := by
        change lowerShmem .. = lowerShmem ..
        exact lowerShmem_eq_of_operands (fun _ _ _ => rfl) fun reg hmem => by
          rw [site3_operandTypes] at hmem
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
          rcases hmem with rfl | rfl
          · rw [hd0]; fin_cases r <;> fin_cases h <;> rfl
          · rw [hd1]; fin_cases r <;> fin_cases h <;> rfl
      rw [heq, lowerSite3_concrete]
    rw [hlowD]
    simp only [visitSite_emit, List.nil_append, List.cons_append, cursorAtK21]
    rfl
  obtain ⟨codeB, hCutB⟩ := hCutB
  obtain ⟨codeC, hCutC⟩ := hCutC
  obtain ⟨codeD, hCutD⟩ := hCutD
  have hD7_keepC7 : ∀ dt sh name,
      name ≠ "__triton_dist_site0_result" → name ≠ "token" →
      name ≠ "__triton_dist_site1_arg0" → name ≠ "__triton_dist_site1_result" →
      name ≠ "in_seg_ptr" → name ≠ "__triton_dist_control_4_0_12_condition" →
      name ≠ "__triton_dist_site3_arg0" → name ≠ "__triton_dist_site3_arg1" →
      sD7.regs dt sh name = sC7.regs dt sh name := by
    intro dt sh name h0 h1 h2 h3 h4 h5 h6 h7
    change ((((((((sC7.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).regs dt sh name = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h7,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h6,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h5,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h4,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h3,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h2,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h1,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h0]
  have hC7_keepB6 : ∀ dt sh name,
      name ≠ "stage" → name ≠ "segment" → name ≠ "seg_off" → name ≠ "in_seg_ptr" → name ≠ "red_seg_ptr" →
      name ≠ "__triton_dist_site0_arg0" → name ≠ "__triton_dist_site0_arg1" → name ≠ "__triton_dist_site0_arg2" →
      sC7.regs dt sh name = sB6.regs dt sh name := by
    intro dt sh name h1 h2 h3 h4 h5 h6 h7 h8
    change ((((((((sB6.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).regs dt sh name = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h8,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h7,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h6,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h5,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h4,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h3,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h2,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h1]
  have hKeepS0 : ∀ dt sh name,
      name ≠ "__triton_dist_site0_result" → name ≠ "token" →
      name ≠ "__triton_dist_site1_arg0" → name ≠ "__triton_dist_site1_result" →
      name ≠ "in_seg_ptr" → name ≠ "__triton_dist_control_4_0_12_condition" →
      name ≠ "__triton_dist_site3_arg0" → name ≠ "__triton_dist_site3_arg1" →
      name ≠ "stage" → name ≠ "segment" → name ≠ "seg_off" → name ≠ "red_seg_ptr" →
      name ≠ "__triton_dist_site0_arg0" → name ≠ "__triton_dist_site0_arg1" → name ≠ "__triton_dist_site0_arg2" →
      name ≠ "__triton_dist_site5_arg0" → name ≠ "__triton_dist_site5_arg1" → name ≠ "__triton_dist_site5_arg2" →
      name ≠ "__triton_dist_site5_arg3" → name ≠ "__triton_dist_site5_arg4" → name ≠ "__triton_dist_site5_arg5" →
      sD7.regs dt sh name = s0.regs dt sh name := by
    intro dt sh name h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15 h16 h17 h18 h19 h20
    rw [hD7_keepC7 _ _ _ h0 h1 h2 h3 h4 h5 h6 h7,
        hC7_keepB6 _ _ _ h8 h9 h10 h4 h11 h12 h13 h14,
        hB6_keep _ _ _ h15 h16 h17 h18 h19 h20]
  refine ⟨sD7, ?_, ?_, ?_⟩
  · simp only [takeCuts, hCutA, hCutB, hCutC, hCutD, Cursor.resume, Bind.bind, Option.bind,
      List.map_nil, List.singleton_append, pure]
    rfl
  · exact {
      rank := by rw [hKeepS0 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.rank
      numRanks := by rw [hKeepS0 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.numRanks
      nVal := by rw [hKeepS0 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.nVal
      toRank := by rw [hKeepS0 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.toRank
      pid := by rw [hKeepS0 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.pid
      nBlocks := by rw [hKeepS0 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.nBlocks
      numPid := by rw [hKeepS0 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.numPid
      stage := by
        rw [hD7_keepC7 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]
        rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact BlockState.setReg_same ..
      segment := by
        rw [hD7_keepC7 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]
        rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact BlockState.setReg_same ..
      inPtr := by
        rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact BlockState.setReg_same ..
      redPtr := by
        rw [hD7_keepC7 _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]
        rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
            BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
        exact BlockState.setReg_same ..
    }
  · simp only [sD7, sD6, sD5, sD4, sD3, sD2, sD1, sD0, sC7, sC6, sC5, sC4, sC3, sC2, sC1, sC0,
      sB6, sB5, sB4, sB3, sB2, sB1, BlockState.setReg]

/-- **Full 15-cut source-to-model correspondence theorem** for `ring_reduce_scatter_fused_kernel`:
for every rank `r : Fin 4` and arbitrary real BF16 memory contents `inVals, redVals : Fin 4 → Bool → ℝ`:
1. Projecting the verbatim compiled `compiledRingBody` via `Cursor.prepare` terminates cleanly
   at `next = none` after 15 cuts and emits the exact 14-event trace `expectedCompiledEvents r`;
2. Filtering out the 2 CTA-local `__syncthreads()` phase-barrier pairs (`isCtaPhaseBarrier r`)
   and mapping flat addresses via `toModelAddr` yields literally `ringProgEvents r` (which
   `ringProg_emits_ringProgEvents` proves is the exact 10-event sequence of
   `RingHandoffLaunch.ringProg r`);
3. The final block memory holds the exact K21 sums `inVals s q + redVals s q` for stages 1 and 2
   in `"red"` and for stage 3 in `"out"`. -/
theorem compiled_run_corresponds_to_ringProg (r : Fin 4)
    (mem : RegionName → Nat → MemCell)
    (inVals redVals : Fin 4 → Bool → ℝ)
    (hIn : ∀ s q, mem "in" (2 * s.val + colOff q) = .of .bf16 (some (inVals s q)))
    (hRed : ∀ s q, mem "red" (2 * s.val + colOff q) = .of .bf16 (some (redVals s q))) :
    ∃ sFinal,
      runCompiledBody (ringArgs r) compiledRingBody.start (ringBlockState r mem) 16 =
        some (expectedCompiledEvents r, sFinal) ∧
      ((expectedCompiledEvents r).filter (fun e => !isCtaPhaseBarrier r e)).map mapEventToModel =
        ringProgEvents r ∧
      (∀ q : Bool, sFinal.mem "red" (2 * (segOf r ⟨1, by decide⟩).val + colOff q) =
        .of .bf16 (some (inVals (segOf r ⟨1, by decide⟩) q + redVals (segOf r ⟨1, by decide⟩) q))) ∧
      (∀ q : Bool, sFinal.mem "red" (2 * (segOf r ⟨2, by decide⟩).val + colOff q) =
        .of .bf16 (some (inVals (segOf r ⟨2, by decide⟩) q + redVals (segOf r ⟨2, by decide⟩) q))) ∧
      (∀ q : Bool, sFinal.mem "out" (colOff q) =
        .of .bf16 (some (inVals r q + redVals r q))) := by
  let s1 := segOf r ⟨1, by decide⟩
  let s2 := segOf r ⟨2, by decide⟩
  have hs1NeS2 : s1 ≠ s2 := by fin_cases r <;> decide
  have hs1NeR : s1 ≠ r := by fin_cases r <;> decide
  have hs2NeR : s2 ≠ r := by fin_cases r <;> decide
  -- Phase 0: Cuts 0..3
  obtain ⟨st4, ht03, hlive4, hmem4⟩ := phase0_cuts r mem
  obtain ⟨hc4, hbf4, hlive4c, hmem4c⟩ := evalStageCond_of_live hlive4
  -- Phase 1: Cut 4 (Stage 1 K21 in-place + __syncthreads() bump)
  obtain ⟨cut4, hprep4, hst4', hnext4⟩ := step_k21_inplace_cut r s1 0 [2, 3] [0, 0] _ _
    (inVals s1 Bool.false) (inVals s1 Bool.true) (redVals s1 Bool.false) (redVals s1 Bool.true)
    hc4 hbf4 hlive4c.pid hlive4c.nBlocks hlive4c.numPid hlive4c.nVal hlive4c.inPtr hlive4c.redPtr
    (by rw [hmem4c, hmem4]; exact hIn s1 Bool.false) (by rw [hmem4c, hmem4]; exact hIn s1 Bool.true)
    (by rw [hmem4c, hmem4]; exact hRed s1 Bool.false) (by rw [hmem4c, hmem4]; exact hRed s1 Bool.true)
  have hlive5 : RingLiveRegs r ⟨1, by decide⟩ cut4.evaluated.state := by
    rw [hst4']; exact hlive4c.afterK21 _ _ _
  have hmem5_in : ∀ s q, cut4.evaluated.state.mem "in" (2 * s.val + colOff q) = .of .bf16 (some (inVals s q)) := by
    intro s q; rw [hst4']
    simp only [afterK21State, BlockState.writeMemTyped, BlockState.writeMemAs]
    have hne : ("in" : RegionName) ≠ "red" := by decide
    simp [hne, hmem4, hIn s q]
  have hmem5_red_ne : ∀ s q, s ≠ s1 →
      cut4.evaluated.state.mem "red" (2 * s.val + colOff q) = .of .bf16 (some (redVals s q)) := by
    intro s q hne; rw [hst4']
    have h0 : 2 * s.val + colOff q ≠ 2 * s1.val := by cases q <;> simp [colOff] <;> omega
    have h1 : 2 * s.val + colOff q ≠ 2 * s1.val + 1 := by cases q <;> simp [colOff] <;> omega
    simp only [afterK21State, BlockState.writeMemTyped, BlockState.writeMemAs]
    simp [h0, h1, hmem4, hRed s q]
  have hmem5_red_s1 : ∀ q, cut4.evaluated.state.mem "red" (2 * s1.val + colOff q) =
      .of .bf16 (some (inVals s1 q + redVals s1 q)) := by
    intro q; rw [hst4']; cases q
    · simp only [afterK21State, colOff, BlockState.writeMemTyped, BlockState.writeMemAs]
      simp; rfl
    · simp only [afterK21State, colOff, BlockState.writeMemTyped, BlockState.writeMemAs]
      simp; rfl
  -- Phase 2: Cuts 5..8
  obtain ⟨st9, ht58, hlive9, hmem9⟩ := step_between_stages r ⟨0, by decide⟩ [0, 0] cut4.evaluated.state hlive5
  obtain ⟨hc9, hbf9, hlive9c, hmem9c⟩ := evalStageCond_of_live hlive9
  -- Phase 3: Cut 9 (Stage 2 K21 in-place + __syncthreads() bump)
  obtain ⟨cut9, hprep9, hst9', hnext9⟩ := step_k21_inplace_cut r s2 1 [3] [0, 0, 0] _ _
    (inVals s2 Bool.false) (inVals s2 Bool.true) (redVals s2 Bool.false) (redVals s2 Bool.true)
    hc9 hbf9 hlive9c.pid hlive9c.nBlocks hlive9c.numPid hlive9c.nVal hlive9c.inPtr hlive9c.redPtr
    (by rw [hmem9c, hmem9]; exact hmem5_in s2 Bool.false) (by rw [hmem9c, hmem9]; exact hmem5_in s2 Bool.true)
    (by rw [hmem9c, hmem9]; exact hmem5_red_ne s2 Bool.false hs1NeS2.symm)
    (by rw [hmem9c, hmem9]; exact hmem5_red_ne s2 Bool.true hs1NeS2.symm)
  have hlive10 : RingLiveRegs r ⟨2, by decide⟩ cut9.evaluated.state := by
    rw [hst9']; exact hlive9c.afterK21 _ _ _
  have hmem10_in : ∀ s q, cut9.evaluated.state.mem "in" (2 * s.val + colOff q) = .of .bf16 (some (inVals s q)) := by
    intro s q; rw [hst9']
    simp only [afterK21State, BlockState.writeMemTyped, BlockState.writeMemAs]
    have hne : ("in" : RegionName) ≠ "red" := by decide
    simp [hne, hmem9, hmem5_in s q]
  have hmem10_red_r : ∀ q, cut9.evaluated.state.mem "red" (2 * r.val + colOff q) = .of .bf16 (some (redVals r q)) := by
    intro q; rw [hst9']
    have h0 : 2 * r.val + colOff q ≠ 2 * s2.val := by cases q <;> simp [colOff] <;> omega
    have h1 : 2 * r.val + colOff q ≠ 2 * s2.val + 1 := by cases q <;> simp [colOff] <;> omega
    simp only [afterK21State, BlockState.writeMemTyped, BlockState.writeMemAs]
    simp [h0, h1, hmem9, hmem5_red_ne r q hs1NeR.symm]
  have hmem10_red_s1 : ∀ q, cut9.evaluated.state.mem "red" (2 * s1.val + colOff q) =
      .of .bf16 (some (inVals s1 q + redVals s1 q)) := by
    intro q; rw [hst9']
    have h0 : 2 * s1.val + colOff q ≠ 2 * s2.val := by cases q <;> simp [colOff] <;> omega
    have h1 : 2 * s1.val + colOff q ≠ 2 * s2.val + 1 := by cases q <;> simp [colOff] <;> omega
    simp only [afterK21State, BlockState.writeMemTyped, BlockState.writeMemAs]
    simp [h0, h1, hmem9, hmem5_red_s1 q]
  have hmem10_red_s2 : ∀ q, cut9.evaluated.state.mem "red" (2 * s2.val + colOff q) =
      .of .bf16 (some (inVals s2 q + redVals s2 q)) := by
    intro q; rw [hst9']; cases q
    · simp only [afterK21State, colOff, BlockState.writeMemTyped, BlockState.writeMemAs]
      simp; rfl
    · simp only [afterK21State, colOff, BlockState.writeMemTyped, BlockState.writeMemAs]
      simp; rfl
  -- Phase 4: Cuts 10..13
  obtain ⟨st14, ht1013, hlive14, hmem14⟩ := step_between_stages r ⟨1, by decide⟩ [0, 0, 0] cut9.evaluated.state hlive10
  obtain ⟨hc14, hbt14, hlive14c, hmem14c⟩ := evalStageCond_of_live hlive14
  -- Phase 5: Cut 14 (Stage 3 K21 out-of-place -> termination `next = none`)
  have hseg3 : segOf r 3 = r := segOf_last r
  have hInP14 : (st14.setReg stageCondName .bool [] (Tile.scalar Bool.true)).regs .ptr [] "in_seg_ptr" =
      some (Tile.scalar (⟨"in"⟩, 2 * r.val)) := by
    have h0 := hlive14c.inPtr; rw [show segOf r ⟨1 + 2, by omega⟩ = r from hseg3] at h0; exact h0
  have hRedP14 : (st14.setReg stageCondName .bool [] (Tile.scalar Bool.true)).regs .ptr [] "red_seg_ptr" =
      some (Tile.scalar (⟨"red"⟩, 2 * r.val)) := by
    have h0 := hlive14c.redPtr; rw [show segOf r ⟨1 + 2, by omega⟩ = r from hseg3] at h0; exact h0
  obtain ⟨cut14, hprep14, hst14', hnext14⟩ := step_k21_out_cut r 2 [0, 0, 0, 0] _ _
    (inVals r Bool.false) (inVals r Bool.true) (redVals r Bool.false) (redVals r Bool.true)
    hc14 hbt14 hlive14c.pid hlive14c.nBlocks hlive14c.numPid hlive14c.nVal hInP14 hRedP14
    (by rw [hmem14c, hmem14]; exact hmem10_in r Bool.false) (by rw [hmem14c, hmem14]; exact hmem10_in r Bool.true)
    (by rw [hmem14c, hmem14]; exact hmem10_red_r Bool.false) (by rw [hmem14c, hmem14]; exact hmem10_red_r Bool.true)
  -- Stitch all 6 phases together
  have hrun14 : runCompiledBody (ringArgs r) (cursorAtK21 2 [] [0, 0, 0, 0]) st14 2 =
      some ([], cut14.evaluated.state) := by
    simp only [runCompiledBody, hprep14, hnext14, Bind.bind, Option.bind, pure]
  have hrun10 : runCompiledBody (ringArgs r) (cursorAfterSyncBump r 2 [3] [0, 0, 0]) cut9.evaluated.state 6 =
      some (evsBetween r ⟨1, by decide⟩ ++ [], cut14.evaluated.state) :=
    runCompiledBody_of_takeCuts (n := 4) (fuel := 2) ht1013 hrun14
  have hrun9 : runCompiledBody (ringArgs r) (cursorAtK21 1 [3] [0, 0, 0]) st9 7 =
      some ([.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩] ++ (evsBetween r ⟨1, by decide⟩ ++ []),
            cut14.evaluated.state) := by
    rw [runCompiledBody]; simp only [hprep9, hnext9, Cursor.resume, List.map_nil, Bind.bind, Option.bind, pure]
    rw [show cursorAfterSyncBump r (1 + 1) [3] [0, 0, 0] = cursorAfterSyncBump r 2 [3] [0, 0, 0] from rfl, hrun10]
    rfl
  have hrun5 : runCompiledBody (ringArgs r) (cursorAfterSyncBump r 1 [2, 3] [0, 0]) cut4.evaluated.state 11 =
      some (evsBetween r ⟨0, by decide⟩ ++ ([.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩] ++ (evsBetween r ⟨1, by decide⟩ ++ [])),
            cut14.evaluated.state) :=
    runCompiledBody_of_takeCuts (n := 4) (fuel := 7) ht58 hrun9
  have hrun4 : runCompiledBody (ringArgs r) (cursorAtK21 0 [2, 3] [0, 0]) st4 12 =
      some ([.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩] ++
            (evsBetween r ⟨0, by decide⟩ ++ ([.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩] ++ (evsBetween r ⟨1, by decide⟩ ++ []))),
            cut14.evaluated.state) := by
    rw [runCompiledBody]; simp only [hprep4, hnext4, Cursor.resume, List.map_nil, Bind.bind, Option.bind, pure]
    rw [show cursorAfterSyncBump r (0 + 1) [2, 3] [0, 0] = cursorAfterSyncBump r 1 [2, 3] [0, 0] from rfl, hrun5]
    rfl
  have hrun0 : runCompiledBody (ringArgs r) compiledRingBody.start (ringBlockState r mem) 16 =
      some (evs03 r ++ ([.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩] ++
            (evsBetween r ⟨0, by decide⟩ ++ ([.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩] ++ (evsBetween r ⟨1, by decide⟩ ++ [])))),
            cut14.evaluated.state) :=
    runCompiledBody_of_takeCuts (n := 4) (fuel := 12) ht03 hrun4
  have hevsEq : evs03 r ++ ([.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩] ++
      (evsBetween r ⟨0, by decide⟩ ++ ([.bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩] ++ (evsBetween r ⟨1, by decide⟩ ++ [])))) =
      expectedCompiledEvents r := by
    fin_cases r <;> rfl
  rw [hevsEq] at hrun0
  refine ⟨cut14.evaluated.state, hrun0, filter_map_expectedCompiledEvents r, ?_, ?_, ?_⟩
  · intro q
    rw [hst14']
    simp only [afterK21State, BlockState.writeMemTyped, BlockState.writeMemAs]
    have hne : ("red" : RegionName) ≠ "out" := by decide
    simp only [hne, false_and, ↓reduceIte]
    change st14.mem "red" _ = _
    rw [hmem14]
    exact hmem10_red_s1 q
  · intro q
    rw [hst14']
    simp only [afterK21State, BlockState.writeMemTyped, BlockState.writeMemAs]
    have hne : ("red" : RegionName) ≠ "out" := by decide
    simp only [hne, false_and, ↓reduceIte]
    change st14.mem "red" _ = _
    rw [hmem14]
    exact hmem10_red_s2 q
  · intro q
    rw [hst14']
    cases q
    · simp only [afterK21State, colOff, BlockState.writeMemTyped, BlockState.writeMemAs]
      rfl
    · simp only [afterK21State, colOff, BlockState.writeMemTyped, BlockState.writeMemAs]
      simp; rfl

#axiomsClean mapTransferToModel_flatRingTransfer
#axiomsClean filter_map_expectedCompiledEvents
#axiomsClean ringProg_emits_ringProgEvents
#axiomsClean compiled_compute_matches_ringK21Seg
#axiomsClean compiled_run_corresponds_to_ringProg

/--
info: Trust assumptions used by mapTransferToModel_flatRingTransfer:
  none
-/
#guard_msgs in
#print_trust_assumptions mapTransferToModel_flatRingTransfer

/--
info: Trust assumptions used by filter_map_expectedCompiledEvents:
  none
-/
#guard_msgs in
#print_trust_assumptions filter_map_expectedCompiledEvents

/--
info: Trust assumptions used by ringProg_emits_ringProgEvents:
  none
-/
#guard_msgs in
#print_trust_assumptions ringProg_emits_ringProgEvents

/--
info: Trust assumptions used by compiled_compute_matches_ringK21Seg:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_compute_matches_ringK21Seg

/--
info: Trust assumptions used by compiled_run_corresponds_to_ringProg:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_run_corresponds_to_ringProg

/-! ## Single-cut `Cursor.prepare` exports for launch-level verification (#1859)

Exports all 15 cuts of `compiledRingBody` individually over arbitrary memory and
purely local (`MemFree`) register guards, so `Proofs/K21RepairedRingLaunch.lean`
can place the verbatim compiled body directly inside a 36-actor `Dist.Launch`
via `agentProgramLocal (ringArgs r)`. -/

/-- The 15 sequential cuts of `compiledRingBody` (`ring_reduce_scatter_fused_kernel`). -/
inductive RingStage where
  | s0WaitIn
  | s0Put
  | s1WaitIn
  | s1WaitRed
  | s1K21SyncBump
  | s1SyncWait
  | s1Put
  | s2WaitIn
  | s2WaitRed
  | s2K21SyncBump
  | s2SyncWait
  | s2Put
  | s3WaitIn
  | s3WaitRed
  | s3K21Out
  deriving DecidableEq

/-- Successor stage along the 15-cut linear execution of `compiledRingBody`. -/
def RingStage.next : RingStage → RingStage
  | .s0WaitIn => .s0Put
  | .s0Put => .s1WaitIn
  | .s1WaitIn => .s1WaitRed
  | .s1WaitRed => .s1K21SyncBump
  | .s1K21SyncBump => .s1SyncWait
  | .s1SyncWait => .s1Put
  | .s1Put => .s2WaitIn
  | .s2WaitIn => .s2WaitRed
  | .s2WaitRed => .s2K21SyncBump
  | .s2K21SyncBump => .s2SyncWait
  | .s2SyncWait => .s2Put
  | .s2Put => .s3WaitIn
  | .s3WaitIn => .s3WaitRed
  | .s3WaitRed => .s3K21Out
  | .s3K21Out => .s3K21Out

/-- Flat-buffer `putmem_signal_nbi_block` emission for rank `r` at stage `h : Fin 3`. -/
def flatPutEmit (r : Fin 4) (h : Fin 3) : Emission :=
  ⟨ring r, .initiate (flatRingTransfer r h), .noValue⟩

/-- CTA-local `__syncthreads()` phase-barrier arrival on `ringCta r`. -/
def syncBumpEmit (r : Fin 4) : Emission :=
  ⟨ring r, .bump ⟨.phase (ringCta r) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩

/-- CTA-local `__syncthreads()` phase-barrier wait for `round` on `ringCta r`. -/
def syncWaitEmit (r : Fin 4) (round : Nat) : Emission :=
  ⟨ring r, .wait (.phase (ringCta r) 0) .ge round (.atomic .cta .acquire), .noValue⟩

/-- Exact `SiteGroup` emitted at each of the 15 cuts of `compiledRingBody`. -/
def ringStageGroup (r : Fin 4) : RingStage → Option SiteGroup
  | .s0WaitIn => some { head := .mk (waitInEmit r (segOf r ⟨0, by decide⟩)).event none }
  | .s0Put => some { head := .mk (.initiate (flatRingTransfer r ⟨0, by decide⟩)) none }
  | .s1WaitIn => some { head := .mk (waitInEmit r (segOf r ⟨1, by decide⟩)).event none }
  | .s1WaitRed => some { head := .mk (waitRedEmit r (segOf r ⟨1, by decide⟩)).event none }
  | .s1K21SyncBump => some { head := .mk (syncBumpEmit r).event none }
  | .s1SyncWait => some { head := .mk (syncWaitEmit r 1).event none }
  | .s1Put => some { head := .mk (.initiate (flatRingTransfer r ⟨1, by decide⟩)) none }
  | .s2WaitIn => some { head := .mk (waitInEmit r (segOf r ⟨2, by decide⟩)).event none }
  | .s2WaitRed => some { head := .mk (waitRedEmit r (segOf r ⟨2, by decide⟩)).event none }
  | .s2K21SyncBump => some { head := .mk (syncBumpEmit r).event none }
  | .s2SyncWait => some { head := .mk (syncWaitEmit r 2).event none }
  | .s2Put => some { head := .mk (.initiate (flatRingTransfer r ⟨2, by decide⟩)) none }
  | .s3WaitIn => some { head := .mk (waitInEmit r (segOf r ⟨3, by decide⟩)).event none }
  | .s3WaitRed => some { head := .mk (waitRedEmit r (segOf r ⟨3, by decide⟩)).event none }
  | .s3K21Out => none

/-- Exact `Emission` emitted at each of the 15 cuts of `compiledRingBody`. -/
def ringStageEmit (r : Fin 4) (st : RingStage) : Option Emission :=
  match st with
  | .s0WaitIn => some (waitInEmit r (segOf r ⟨0, by decide⟩))
  | .s0Put => some (flatPutEmit r ⟨0, by decide⟩)
  | .s1WaitIn => some (waitInEmit r (segOf r ⟨1, by decide⟩))
  | .s1WaitRed => some (waitRedEmit r (segOf r ⟨1, by decide⟩))
  | .s1K21SyncBump => some (syncBumpEmit r)
  | .s1SyncWait => some (syncWaitEmit r 1)
  | .s1Put => some (flatPutEmit r ⟨1, by decide⟩)
  | .s2WaitIn => some (waitInEmit r (segOf r ⟨2, by decide⟩))
  | .s2WaitRed => some (waitRedEmit r (segOf r ⟨2, by decide⟩))
  | .s2K21SyncBump => some (syncBumpEmit r)
  | .s2SyncWait => some (syncWaitEmit r 2)
  | .s2Put => some (flatPutEmit r ⟨2, by decide⟩)
  | .s3WaitIn => some (waitInEmit r (segOf r ⟨3, by decide⟩))
  | .s3WaitRed => some (waitRedEmit r (segOf r ⟨3, by decide⟩))
  | .s3K21Out => none

private noncomputable def phase0Pair (r : Fin 4) (n : Nat) : Cursor × BlockState :=
  match takeCuts (ringArgs r) compiledRingBody.start (ringBlockState r (fun _ _ => .of .nat 0)) n with
  | some (_, pc, st) => (pc, st)
  | none => (compiledRingBody.start, ringBlockState r (fun _ _ => .of .nat 0))

/-- Initial launch-register environment for rank `r`'s fused ring CTA (`grid = (1,)`,
`rank = r`, `num_ranks = 4`, `N = 2`, arbitrary memory and undef oracle). -/
structure RingInitEnv (r : Fin 4) (s : BlockState) : Prop where
  regs : s.regs = (ringBlockState r (fun _ _ => .of .nat 0)).regs
  pids : s.pids = DistState.programIds [0]
  numPids : s.numPids = fun _ => 1

/-- Purely local (`MemFree`) register guard for each of the 15 cuts of `compiledRingBody`.
Cuts 0–3 carry the memory-independent phase-0 register file; cuts 4–14 carry `RingLiveRegs`. -/
def ringStageGuard (r : Fin 4) (st : RingStage) (s : BlockState) : Prop :=
  match st with
  | .s0WaitIn => RingInitEnv r s
  | .s0Put => s.regs = (phase0Pair r 1).2.regs ∧ s.pids = DistState.programIds [0] ∧ s.numPids = fun _ => 1
  | .s1WaitIn => s.regs = (phase0Pair r 2).2.regs ∧ s.pids = DistState.programIds [0] ∧ s.numPids = fun _ => 1
  | .s1WaitRed => s.regs = (phase0Pair r 3).2.regs ∧ s.pids = DistState.programIds [0] ∧ s.numPids = fun _ => 1
  | .s1K21SyncBump | .s1SyncWait | .s1Put | .s2WaitIn => RingLiveRegs r ⟨1, by decide⟩ s
  | .s2WaitRed | .s2K21SyncBump | .s2SyncWait | .s2Put | .s3WaitIn => RingLiveRegs r ⟨2, by decide⟩ s
  | .s3WaitRed | .s3K21Out => RingLiveRegs r ⟨3, by decide⟩ s

theorem ringStageGuard_memFree (r : Fin 4) (st : RingStage) {b1 b2 : BlockState}
    (hr : b1.regs = b2.regs) (hp : b1.pids = b2.pids) (hn : b1.numPids = b2.numPids) :
    ringStageGuard r st b1 ↔ ringStageGuard r st b2 := by
  cases st <;> simp only [ringStageGuard]
  · constructor <;> rintro ⟨h1, h2, h3⟩
    · exact ⟨hr ▸ h1, hp ▸ h2, hn ▸ h3⟩
    · exact ⟨hr.symm ▸ h1, hp.symm ▸ h2, hn.symm ▸ h3⟩
  · simp [hr, hp, hn]
  · simp [hr, hp, hn]
  · simp [hr, hp, hn]
  all_goals
    constructor <;> intro h
    · exact ⟨hr ▸ h.rank, hr ▸ h.numRanks, hr ▸ h.nVal, hr ▸ h.toRank, hr ▸ h.pid,
        hr ▸ h.nBlocks, hr ▸ h.numPid, hr ▸ h.stage, hr ▸ h.segment, hr ▸ h.inPtr, hr ▸ h.redPtr⟩
    · exact ⟨hr.symm ▸ h.rank, hr.symm ▸ h.numRanks, hr.symm ▸ h.nVal, hr.symm ▸ h.toRank,
        hr.symm ▸ h.pid, hr.symm ▸ h.nBlocks, hr.symm ▸ h.numPid, hr.symm ▸ h.stage,
        hr.symm ▸ h.segment, hr.symm ▸ h.inPtr, hr.symm ▸ h.redPtr⟩

private def curAfterSyncWait (phase : Nat) (remNow waits : List Nat) : Cursor where
  work := [.code afterSyncNodes, .code [], .code [], .iterations (remNow.map stageBindStmt) loopBodyNodes, .code []]
  ctaPhase := phase
  waits := waits

private def curAfterPut (phase : Nat) (remNow waits : List Nat) : Cursor where
  work := [.code [], .code [], .code [], .iterations (remNow.map stageBindStmt) loopBodyNodes, .code []]
  ctaPhase := phase
  waits := waits

private def curAfterWaitIn (phase : Nat) (remAfter waits : List Nat) : Cursor where
  work := [.finishWait 0,
    .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]],
    .code (loopBodyNodes.drop 2),
    .iterations (remAfter.map stageBindStmt) loopBodyNodes,
    .code []]
  ctaPhase := phase
  waits := waits

/-- Exact `Cursor` of `compiledRingBody` at each of the 15 cuts (`ringCursor r .s0WaitIn = compiledRingBody.start`). -/
noncomputable def ringCursor (r : Fin 4) : RingStage → Cursor
  | .s0WaitIn => compiledRingBody.start
  | .s0Put => (phase0Pair r 1).1
  | .s1WaitIn => (phase0Pair r 2).1
  | .s1WaitRed => (phase0Pair r 3).1
  | .s1K21SyncBump => cursorAtK21 0 [2, 3] [0, 0]
  | .s1SyncWait => cursorAfterSyncBump r 1 [2, 3] [0, 0]
  | .s1Put => curAfterSyncWait 1 [2, 3] [0, 0]
  | .s2WaitIn => curAfterPut 1 [2, 3] [0, 0]
  | .s2WaitRed => curAfterWaitIn 1 [3] [0, 0]
  | .s2K21SyncBump => cursorAtK21 1 [3] [0, 0, 0]
  | .s2SyncWait => cursorAfterSyncBump r 2 [3] [0, 0, 0]
  | .s2Put => curAfterSyncWait 2 [3] [0, 0, 0]
  | .s3WaitIn => curAfterPut 2 [3] [0, 0, 0]
  | .s3WaitRed => curAfterWaitIn 2 [] [0, 0, 0]
  | .s3K21Out => cursorAtK21 2 [] [0, 0, 0, 0]

theorem ringArgs_byteRangeRespects (r : Fin 4) (Q : Set BlockCell) :
    (ringArgs r).ByteRangeRespects Q :=
  LaunchArgs.byteRangeRespects_of_static (ringArgs r) _ (fun _ => rfl) Q

theorem ringStageGroup_resume (r : Fin 4) (st : RingStage) (g : SiteGroup)
    (hg : ringStageGroup r st = some g) (vs : List (Option MemCell)) :
    (ringCursor r st.next).resume g vs = ringCursor r st.next := by
  cases st <;> simp only [ringStageGroup, Option.some.injEq] at hg <;>
    (try cases hg) <;> rfl

theorem ringCursor_enter (r : Fin 4) (st : RingStage) (b : BlockState) :
    (ringCursor r st).enter b = some b := by
  have h1 : (phase0Pair r 1).1.invalid = Bool.false ∧ (phase0Pair r 1).1.returned = none := by
    fin_cases r <;> constructor <;> rfl'
  have h2 : (phase0Pair r 2).1.invalid = Bool.false ∧ (phase0Pair r 2).1.returned = none := by
    fin_cases r <;> constructor <;> rfl'
  have h3 : (phase0Pair r 3).1.invalid = Bool.false ∧ (phase0Pair r 3).1.returned = none := by
    fin_cases r <;> constructor <;> rfl'
  cases st <;> simp only [ringCursor, Cursor.enter, compiledRingBody, Body.start,
    cursorAtK21, cursorAfterSyncBump, curAfterSyncWait, curAfterPut, curAfterWaitIn,
    h1.1, h1.2, h2.1, h2.2, h3.1, h3.2, Bool.not_false, guard, pure, Bind.bind, Option.bind, ↓reduceIte]

/-- Pure-op check for `stmtsFoot = (∅, ∅)` on non-K21 prefix code. -/
private def isPureOp : {d : TileDType} → {sh : TileShape} → Op d sh → Bool
  | _, _, .const _ => Bool.true
  | _, _, .constFloat _ _ => Bool.true
  | _, _, .constNat _ => Bool.true
  | _, _, .constInt _ => Bool.true
  | _, _, .constBool _ => Bool.true
  | _, _, .programId _ => Bool.true
  | _, _, .numPrograms _ => Bool.true
  | _, _, .ref _ _ _ => Bool.true
  | _, _, .ptrBase _ => Bool.true
  | _, _, .full _ e => isPureOp e
  | _, _, .castNatToInt e => isPureOp e
  | _, _, .castIntToNat e => isPureOp e
  | _, _, .add _ _ a b => isPureOp a && isPureOp b
  | _, _, .sub _ _ a b => isPureOp a && isPureOp b
  | _, _, .mul _ _ a b => isPureOp a && isPureOp b
  | _, _, .div _ _ a b => isPureOp a && isPureOp b
  | _, _, .floorDiv _ _ a b => isPureOp a && isPureOp b
  | _, _, .mod _ _ a b => isPureOp a && isPureOp b
  | _, _, .intRequire a b | _, _, .ne _ _ a b
  | _, _, .eq _ _ a b => isPureOp a && isPureOp b
  | _, _, .lt _ _ a b => isPureOp a && isPureOp b
  | _, _, .ptrAdd _ a b => isPureOp a && isPureOp b
  | _, _, .where c t f => isPureOp c && isPureOp t && isPureOp f
  | _, _, _ => Bool.false

private def isPureAssignCode : List Stmt → Bool
  | [] => Bool.true
  | .assign _ _ _ e :: rest => isPureOp e && isPureAssignCode rest
  | _ :: _ => Bool.false

set_option maxHeartbeats 800000 in
private theorem opReads_of_isPureOp {d : TileDType} {sh : TileShape} (e : Op d sh) (s : BlockState)
    (h : isPureOp e = Bool.true) : opReads e s = ∅ := by
  suffices ∀ n {d : TileDType} {sh : TileShape} (e : Op d sh),
      sizeOf e ≤ n → isPureOp e = Bool.true → opReads e s = ∅ from this (sizeOf e) e (Nat.le_refl _) h
  intro n
  induction n with
  | zero => intro d sh e hsz; cases e <;> simp at hsz
  | succ n ih =>
    intro d sh e hsz h
    cases e with
    | const _ => simp only [opReads]
    | constFloat _ _ => simp only [opReads]
    | constNat _ => simp only [opReads]
    | constInt _ => simp only [opReads]
    | constBool _ => simp only [opReads]
    | programId _ => simp only [opReads]
    | numPrograms _ => simp only [opReads]
    | ref _ _ _ => simp only [opReads]
    | ptrBase _ => simp only [opReads]
    | «full» _ a => simp only [opReads]; exact ih a (by simp at hsz; omega) h
    | castNatToInt a => simp only [opReads]; exact ih a (by simp at hsz; omega) h
    | castIntToNat a => simp only [opReads]; exact ih a (by simp at hsz; omega) h
    | add _ _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | sub _ _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | mul _ _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | div _ _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | floorDiv _ _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | mod _ _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | intRequire a b | ne _ _ a b | eq _ _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | lt _ _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | ptrAdd _ a b =>
        obtain ⟨ha, hb⟩ := Bool.and_eq_true_iff.mp h
        simp only [opReads]; rw [ih a (by simp at hsz; omega) ha, ih b (by simp at hsz; omega) hb, Set.empty_union]
    | «where» c t f =>
        obtain ⟨hct, hf⟩ := Bool.and_eq_true_iff.mp h
        obtain ⟨hc, ht⟩ := Bool.and_eq_true_iff.mp hct
        simp only [opReads]
        rw [ih c (by simp at hsz; omega) hc, ih t (by simp at hsz; omega) ht,
            ih f (by simp at hsz; omega) hf, Set.empty_union, Set.empty_union]
    | _ => exact Bool.noConfusion h

private theorem stmtsFoot_of_isPureAssignCode : ∀ (code : List Stmt) (s : BlockState),
    isPureAssignCode code = Bool.true → stmtsFoot code s = (∅, ∅)
  | [], _, _ => by simp [stmtsFoot]
  | .assign _ _ _ e :: rest, s, h => by
      simp only [isPureAssignCode, Bool.and_eq_true] at h
      simp only [stmtsFoot, stmtFoot, opReads_of_isPureOp e s h.1, Foot.seq, Set.empty_union]
      cases hst : stepStmt (.assign _ _ _ e) s with
      | none => simp
      | some s' =>
        have hr := stmtsFoot_of_isPureAssignCode rest s' h.2
        simp [hr]

private theorem stmtsFoot_stageCond_append (rest : List Stmt) (s0 sCond : BlockState)
    (hstep : stepPrefixCode stageCondStmts s0 = some sCond) :
    stmtsFoot (stageCondStmts ++ rest) s0 = stmtsFoot rest sCond := by
  have hst : stageCondStmts = [.assign .bool [] stageCondName
      (.eq .int .nil (.ref .int [] "stage") (.sub .int .nil (.ref .int [] "num_ranks") (.constInt 1)))] := rfl
  rw [hst] at hstep ⊢
  have h1 : stepStmt (.assign .bool [] stageCondName
      (.eq .int .nil (.ref .int [] "stage") (.sub .int .nil (.ref .int [] "num_ranks") (.constInt 1)))) s0 =
      some sCond := by
    simp only [stepPrefixCode, stepPrefixStmt, Bind.bind, Option.bind, pure] at hstep
    cases he : evalOp (.eq .int .nil (.ref .int [] "stage") (.sub .int .nil (.ref .int [] "num_ranks") (.constInt 1))) s0 with
    | none => rw [he] at hstep; cases hstep
    | some v =>
      rw [he] at hstep; simp only [Option.some.injEq] at hstep
      unfold stepStmt; rw [he]; simp [hstep]
  simp only [List.singleton_append, stmtsFoot, h1, stmtFoot, Foot.seq]
  have hop : opReads (.eq .int .nil (.ref .int [] "stage") (.sub .int .nil (.ref .int [] "num_ranks") (.constInt 1))) s0 = ∅ :=
    opReads_of_isPureOp _ s0 rfl
  rw [hop]; simp

private theorem blockState_eq_with_mem_undef {b s0 : BlockState}
    (hr : b.regs = s0.regs) (hp : b.pids = s0.pids) (hn : b.numPids = s0.numPids) :
    b = { s0 with mem := b.mem, undef := b.undef } := by
  cases b; cases s0; simp only at hr hp hn; subst hr; subst hp; subst hn; rfl

set_option maxRecDepth 16384 in
set_option maxHeartbeats 4000000 in
private theorem phase0_single_cut_summary (r : Fin 4) (n : Fin 4)
    (m : RegionName → Nat → MemCell) (u : RegionName → Nat → ℝ) :
    let pc := (phase0Pair r n.val).1
    let st0 := { (phase0Pair r n.val).2 with mem := m, undef := u }
    (pc.prepare (ringArgs r) st0).map (fun cut =>
      (cut.next, cut.evaluated.state.regs, cut.evaluated.state.pids, cut.evaluated.state.numPids,
       cut.evaluated.state.mem, isPureAssignCode cut.evaluated.code)) =
    some (
      (ringStageGroup r (match n.val with | 0 => .s0WaitIn | 1 => .s0Put | 2 => .s1WaitIn | _ => .s1WaitRed)).map
        (fun g => (g, ringCursor r (match n.val with | 0 => .s0Put | 1 => .s1WaitIn | 2 => .s1WaitRed | _ => .s1K21SyncBump))),
      (phase0Pair r (n.val + 1)).2.regs,
      DistState.programIds [0],
      fun _ => 1,
      m,
      Bool.true) := by
  fin_cases r <;> fin_cases n <;> rfl'

private theorem phase0Pair4_live (r : Fin 4) :
    RingLiveRegs r ⟨1, by decide⟩ (phase0Pair r 4).2 := by
  obtain ⟨st4, htc, hlive, _⟩ := phase0_cuts r (fun _ _ => .of .nat 0)
  unfold phase0Pair
  rw [htc]
  exact hlive

private theorem phase0_single_cut (r : Fin 4) (n : Fin 4) (b : BlockState)
    (hr : b.regs = (phase0Pair r n.val).2.regs)
    (hp : b.pids = DistState.programIds [0])
    (hn : b.numPids = fun _ => 1) :
    let st : RingStage := match n.val with | 0 => .s0WaitIn | 1 => .s0Put | 2 => .s1WaitIn | _ => .s1WaitRed
    ∃ cut, (ringCursor r st).prepare (ringArgs r) b = some cut ∧
      cut.next = (ringStageGroup r st).map (fun g => (g, ringCursor r st.next)) ∧
      ringStageGuard r st.next cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem ∧
      stmtsFoot cut.evaluated.code b = (∅, ∅) := by
  intro st
  have hp0 : (phase0Pair r n.val).2.pids = DistState.programIds [0] ∧
      (phase0Pair r n.val).2.numPids = fun _ => 1 := by
    fin_cases r <;> fin_cases n <;> constructor <;> rfl'
  have hbEq : b = { (phase0Pair r n.val).2 with mem := b.mem, undef := b.undef } :=
    blockState_eq_with_mem_undef hr (hp.trans hp0.1.symm) (hn.trans hp0.2.symm)
  have hsum := phase0_single_cut_summary r n b.mem b.undef
  dsimp only at hsum
  cases hprep : (phase0Pair r n.val).1.prepare (ringArgs r) { (phase0Pair r n.val).2 with mem := b.mem, undef := b.undef } with
  | none => rw [hprep] at hsum; cases hsum
  | some cut =>
    rw [hprep] at hsum
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hsum
    obtain ⟨hnext, hregs, hpids, hnum, hmem, hpure⟩ := hsum
    have hpcEq : ringCursor r st = (phase0Pair r n.val).1 := by
      fin_cases n <;> rfl
    rw [hpcEq, hbEq]
    refine ⟨cut, hprep, ?_, ?_, hmem, stmtsFoot_of_isPureAssignCode cut.evaluated.code _ hpure⟩
    · fin_cases n <;> exact hnext
    · fin_cases n
      · exact ⟨hregs, hpids, hnum⟩
      · exact ⟨hregs, hpids, hnum⟩
      · exact ⟨hregs, hpids, hnum⟩
      · have hp4 : (phase0Pair r 4).2.pids = DistState.programIds [0] ∧
            (phase0Pair r 4).2.numPids = fun _ => 1 := by
          fin_cases r <;> constructor <;> rfl'
        exact (ringStageGuard_memFree r .s1K21SyncBump hregs (hpids.trans hp4.1.symm) (hnum.trans hp4.2.symm)).mpr
          (phase0Pair4_live r)

/-- Single-cut step for `s1K21SyncBump` (`h = 0`) and `s2K21SyncBump` (`h = 1`) on arbitrary `b.mem`. -/
private theorem cut_k21_inplace_any (r : Fin 4) (h : Fin 2) (b : BlockState)
    (hlive : RingLiveRegs r ⟨h.val + 1, by omega⟩ b) :
    let st : RingStage := if h.val = 0 then .s1K21SyncBump else .s2K21SyncBump
    let seg := segOf r ⟨h.val + 1, by omega⟩
    let a0 := readBf16Real b "in" (2 * seg.val)
    let a1 := readBf16Real b "in" (2 * seg.val + 1)
    let b0 := readBf16Real b "red" (2 * seg.val)
    let b1 := readBf16Real b "red" (2 * seg.val + 1)
    ∃ cut, (ringCursor r st).prepare (ringArgs r) b = some cut ∧
      cut.next = (ringStageGroup r st).map (fun g => (g, ringCursor r st.next)) ∧
      ringStageGuard r st.next cut.evaluated.state ∧
      stmtsFoot cut.evaluated.code b =
        ({(⟨"in"⟩, 2 * seg.val), (⟨"in"⟩, 2 * seg.val + 1), (⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)},
         {(⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)}) ∧
      cut.evaluated.state.mem "red" (2 * seg.val) = .of .bf16 (some (a0 + b0)) ∧
      cut.evaluated.state.mem "red" (2 * seg.val + 1) = .of .bf16 (some (a1 + b1)) ∧
      (∀ (reg : RegionName) (off : Nat), (reg, off) ≠ (⟨"red"⟩, 2 * seg.val) → (reg, off) ≠ (⟨"red"⟩, 2 * seg.val + 1) →
        cut.evaluated.state.mem reg off = b.mem reg off) := by
  intro st seg a0 a1 b0 b1
  obtain ⟨hcond, hbf, hliveC, hmemC⟩ := evalStageCond_of_live hlive
  have hbf' : (b.setReg stageCondName .bool [] (Tile.scalar (decide ((h.val + 1) = 3)))).regs .bool [] stageCondName =
      some (Tile.scalar Bool.false) := by
    have : decide (h.val + 1 = 3) = Bool.false := by fin_cases h <;> rfl
    rw [← this]; exact hbf
  set sCond := b.setReg stageCondName .bool [] (Tile.scalar (decide (h.val + 1 = 3)))
  have hrm : ∀ reg off, sCond.readMemValue .bf16 reg off = some (readBf16Real b reg off) := by
    intro reg off
    change sCond.readMemAs .bf16 reg off = _
    rw [← readMemValue_bf16_eq_some b reg off]
    rfl
  have hcore := step_k21_loop_core Bool.false seg sCond a0 a1 b0 b1
    hliveC.pid hliveC.nBlocks hliveC.numPid hliveC.nVal hliveC.inPtr hliveC.redPtr
    (hrm "in" (2 * seg.val)) (hrm "in" (2 * seg.val + 1))
    (hrm "red" (2 * seg.val)) (hrm "red" (2 * seg.val + 1))
  simp only [Bool.false_eq_true, ↓reduceIte] at hcore
  let tLhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some a0 else some a1⟩
  let tRhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some b0 else some b1⟩
  let mem' :=
    ((sCond.writeMemTyped .bf16 "red" (2 * seg.val) (some (a0 + b0)))
      |>.writeMemTyped .bf16 "red" (2 * seg.val + 1) (some (a1 + b1))).mem
  have hk21p : stepPrefixCode k21InPlaceStmts sCond = some (afterK21State sCond tLhs tRhs mem') := by
    rw [stepPrefixCode_eq]; exact hcore.1
  have hcondStmts : afterWaitRedNodes =
      [.code stageCondStmts,
       .branch stageCondName [.code k21OutStmts] (.code k21InPlaceStmts :: .site site4CallSite :: afterSyncNodes)] := rfl
  have hnoAtCond : noAtomicStmts stageCondStmts = Bool.true := rfl
  have hnoAtK21 : noAtomicStmts k21InPlaceStmts = Bool.true := rfl
  let remStages : List Nat := if h.val = 0 then [2, 3] else [3]
  let waits : List Nat := if h.val = 0 then [0, 0] else [0, 0, 0]
  have hprep : (ringCursor r st).prepare (ringArgs r) b =
      some ⟨⟨afterK21State sCond tLhs tRhs mem', stageCondStmts ++ k21InPlaceStmts⟩,
        some ({ head := .mk (syncBumpEmit r).event none },
          cursorAfterSyncBump r (h.val + 1) remStages waits)⟩ := by
    have hcur : ringCursor r st = cursorAtK21 h.val remStages waits := by
      fin_cases h <;> rfl
    rw [hcur, cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [cursorAtK21, hcondStmts,
      visitWork_code, visitNodes_cons, visitNode_code, visitNode_branch, visitNode_site,
      Prefix.run, hnoAtCond, show stepPrefixCode stageCondStmts b = some sCond from hcond,
      guard, pure, Bind.bind, Option.bind, ↓reduceIte,
      List.nil_append, hbf', Tile.scalar, Bool.false_eq_true,
      hnoAtK21, hk21p, lowerSite4_any, visitSite_emit, List.cons_append,
      cursorAfterSyncBump, syncBumpEmit]
  refine ⟨_, hprep, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · fin_cases h <;> rfl
  · have hliveAfter := hliveC.afterK21 tLhs tRhs mem'
    fin_cases h <;> exact hliveAfter
  · rw [stmtsFoot_stageCond_append _ _ _ hcond]
    exact hcore.2
  · simp only [afterK21State, mem', BlockState.writeMemTyped, BlockState.writeMemAs]
    simp; rfl
  · simp only [afterK21State, mem', BlockState.writeMemTyped, BlockState.writeMemAs]
    simp; rfl
  · intro reg off hne0 hne1
    simp only [afterK21State, mem', BlockState.writeMemTyped, BlockState.writeMemAs]
    have c0 : ¬ (reg = "red" ∧ off = 2 * seg.val) := fun ⟨hr, ho⟩ => hne0 (Prod.ext hr ho)
    have c1 : ¬ (reg = "red" ∧ off = 2 * seg.val + 1) := fun ⟨hr, ho⟩ => hne1 (Prod.ext hr ho)
    simp [c0, c1, hmemC]

/-- Single-cut step for `s3K21Out` on arbitrary `b.mem`. -/
private theorem cut_k21_out_any (r : Fin 4) (b : BlockState)
    (hlive : RingLiveRegs r ⟨3, by decide⟩ b) :
    let a0 := readBf16Real b "in" (2 * r.val)
    let a1 := readBf16Real b "in" (2 * r.val + 1)
    let b0 := readBf16Real b "red" (2 * r.val)
    let b1 := readBf16Real b "red" (2 * r.val + 1)
    ∃ cut, (ringCursor r .s3K21Out).prepare (ringArgs r) b = some cut ∧
      cut.next = none ∧
      ringStageGuard r .s3K21Out cut.evaluated.state ∧
      stmtsFoot cut.evaluated.code b =
        ({(⟨"in"⟩, 2 * r.val), (⟨"in"⟩, 2 * r.val + 1), (⟨"red"⟩, 2 * r.val), (⟨"red"⟩, 2 * r.val + 1)},
         {(⟨"out"⟩, 0), (⟨"out"⟩, 1)}) ∧
      cut.evaluated.state.mem "out" 0 = .of .bf16 (some (a0 + b0)) ∧
      cut.evaluated.state.mem "out" 1 = .of .bf16 (some (a1 + b1)) ∧
      (∀ (reg : RegionName) (off : Nat), (reg, off) ≠ (⟨"out"⟩, 0) → (reg, off) ≠ (⟨"out"⟩, 1) →
        cut.evaluated.state.mem reg off = b.mem reg off) := by
  intro a0 a1 b0 b1
  obtain ⟨hcond, hbt, hliveC, hmemC⟩ := evalStageCond_of_live hlive
  set sCond := b.setReg stageCondName .bool [] (Tile.scalar Bool.true)
  have hseg3 : segOf r ⟨3, by decide⟩ = r := segOf_last r
  have hInP : sCond.regs .ptr [] "in_seg_ptr" = some (Tile.scalar (⟨"in"⟩, 2 * r.val)) := by
    have h0 := hliveC.inPtr; rw [hseg3] at h0; exact h0
  have hRedP : sCond.regs .ptr [] "red_seg_ptr" = some (Tile.scalar (⟨"red"⟩, 2 * r.val)) := by
    have h0 := hliveC.redPtr; rw [hseg3] at h0; exact h0
  have hrm : ∀ reg off, sCond.readMemValue .bf16 reg off = some (readBf16Real b reg off) := by
    intro reg off
    change sCond.readMemAs .bf16 reg off = _
    rw [← readMemValue_bf16_eq_some b reg off]
    rfl
  have hcore := step_k21_loop_core Bool.true r sCond a0 a1 b0 b1
    hliveC.pid hliveC.nBlocks hliveC.numPid hliveC.nVal hInP hRedP
    (hrm "in" (2 * r.val)) (hrm "in" (2 * r.val + 1))
    (hrm "red" (2 * r.val)) (hrm "red" (2 * r.val + 1))
  simp only [↓reduceIte] at hcore
  let tLhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some a0 else some a1⟩
  let tRhs : Tile .bf16 [2] := ⟨fun i => if i.1.val = 0 then some b0 else some b1⟩
  let mem' :=
    ((sCond.writeMemTyped .bf16 "out" 0 (some (a0 + b0)))
      |>.writeMemTyped .bf16 "out" 1 (some (a1 + b1))).mem
  have hk21p : stepPrefixCode k21OutStmts sCond = some (afterK21State sCond tLhs tRhs mem') := by
    rw [stepPrefixCode_eq]; exact hcore.1
  have hcondStmts : afterWaitRedNodes =
      [.code stageCondStmts,
       .branch stageCondName [.code k21OutStmts] (.code k21InPlaceStmts :: afterK21InPlaceNodes)] := rfl
  have hnoAtCond : noAtomicStmts stageCondStmts = Bool.true := rfl
  have hnoAtK21 : noAtomicStmts k21OutStmts = Bool.true := rfl
  have hbt' : sCond.regs .bool [] stageCondName = some (Tile.scalar Bool.true) := hbt
  have hprep : (ringCursor r .s3K21Out).prepare (ringArgs r) b =
      some ⟨⟨afterK21State sCond tLhs tRhs mem', stageCondStmts ++ k21OutStmts⟩, none⟩ := by
    rw [ringCursor, cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [cursorAtK21, hcondStmts, List.map_nil,
      visitWork_code, visitWork_iterations, visitWork_nil, visitIterations_nil,
      visitNodes_cons, visitNodes_nil, visitNode_code, visitNode_branch,
      Prefix.run, hnoAtCond, show stepPrefixCode stageCondStmts b = some sCond from hcond,
      guard, pure, Bind.bind, Option.bind, ↓reduceIte,
      List.nil_append, hbt', Tile.scalar, hnoAtK21, hk21p]
  refine ⟨_, hprep, rfl, hliveC.afterK21 tLhs tRhs mem', ?_, ?_, ?_, ?_⟩
  · rw [stmtsFoot_stageCond_append _ _ _ hcond]
    exact hcore.2
  · simp only [afterK21State, mem', BlockState.writeMemTyped, BlockState.writeMemAs]
    simp; rfl
  · simp only [afterK21State, mem', BlockState.writeMemTyped, BlockState.writeMemAs]
    simp; rfl
  · intro reg off hne0 hne1
    simp only [afterK21State, mem', BlockState.writeMemTyped, BlockState.writeMemAs]
    have c0 : ¬ (reg = "out" ∧ off = 0) := fun ⟨hr, ho⟩ => hne0 (Prod.ext hr ho)
    have c1 : ¬ (reg = "out" ∧ off = 1) := fun ⟨hr, ho⟩ => hne1 (Prod.ext hr ho)
    simp [c0, c1]; rfl

/-- Single-cut step for `s1SyncWait` (`h = 0`) and `s2SyncWait` (`h = 1`). -/
private theorem cut_syncWait_any (r : Fin 4) (h : Fin 2) (b : BlockState)
    (hlive : RingLiveRegs r ⟨h.val + 1, by omega⟩ b) :
    let st : RingStage := if h.val = 0 then .s1SyncWait else .s2SyncWait
    ∃ cut, (ringCursor r st).prepare (ringArgs r) b = some cut ∧
      cut.next = (ringStageGroup r st).map (fun g => (g, ringCursor r st.next)) ∧
      ringStageGuard r st.next cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem ∧
      stmtsFoot cut.evaluated.code b = (∅, ∅) := by
  fin_cases h
  · have hprep : (ringCursor r .s1SyncWait).prepare (ringArgs r) b =
        some ⟨⟨b, []⟩, (ringStageGroup r .s1SyncWait).map (fun g => (g, ringCursor r .s1Put))⟩ := by
      rw [ringCursor, cursor_prepare_ring r _ _ rfl rfl rfl]
      simp only [cursorAfterSyncBump, visitWork_emit, curAfterSyncWait, ringStageGroup, syncWaitEmit, ringCursor]
      rfl
    exact ⟨_, hprep, rfl, hlive, rfl, by simp [stmtsFoot]⟩
  · have hprep : (ringCursor r .s2SyncWait).prepare (ringArgs r) b =
        some ⟨⟨b, []⟩, (ringStageGroup r .s2SyncWait).map (fun g => (g, ringCursor r .s2Put))⟩ := by
      rw [ringCursor, cursor_prepare_ring r _ _ rfl rfl rfl]
      simp only [cursorAfterSyncBump, visitWork_emit, curAfterSyncWait, ringStageGroup, syncWaitEmit, ringCursor]
      rfl
    exact ⟨_, hprep, rfl, hlive, rfl, by simp [stmtsFoot]⟩

/-- Single-cut step for `s1Put` (`h = 0`) and `s2Put` (`h = 1`). -/
private theorem cut_put_any (r : Fin 4) (h : Fin 2) (b : BlockState)
    (hlive : RingLiveRegs r ⟨h.val + 1, by omega⟩ b) :
    let st : RingStage := if h.val = 0 then .s1Put else .s2Put
    ∃ cut, (ringCursor r st).prepare (ringArgs r) b = some cut ∧
      cut.next = (ringStageGroup r st).map (fun g => (g, ringCursor r st.next)) ∧
      ringStageGuard r st.next cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem ∧
      stmtsFoot cut.evaluated.code b = (∅, ∅) := by
  intro st
  let sPrev := segOf r ⟨h.val + 1, by omega⟩
  let sB1 := b.setReg "__triton_dist_site5_arg0" .ptr [] (Tile.scalar (⟨"red"⟩, 2 * sPrev.val))
  let sB2 := sB1.setReg "__triton_dist_site5_arg1" .ptr [] (Tile.scalar (⟨"red"⟩, 2 * sPrev.val))
  let sB3 := sB2.setReg "__triton_dist_site5_arg2" .int [] (Tile.scalar (4 : Int))
  let sB4 := sB3.setReg "__triton_dist_site5_arg3" .ptr [] (Tile.scalar (⟨"red_flag"⟩, sPrev.val))
  let sB5 := sB4.setReg "__triton_dist_site5_arg4" .nat [] (Tile.scalar (1 : Nat))
  let sB6 := sB5.setReg "__triton_dist_site5_arg5" .int [] (Tile.scalar ((toRank r).val : Int))
  let codeB := match afterSyncNodes with | [.code ss, _] => ss | _ => []
  have hB_code : stepPrefixCode codeB b = some sB6 := by
    change stepPrefixCode [
      .assign .ptr [] "__triton_dist_site5_arg0" (.ptrAdd .nil (.ref .ptr [] "red_seg_ptr") (.constNat 0)),
      .assign .ptr [] "__triton_dist_site5_arg1" (.ptrAdd .nil (.ref .ptr [] "red_seg_ptr") (.constNat 0)),
      .assign .int [] "__triton_dist_site5_arg2" (.mul .int .nil (.ref .int [] "N") (.constInt 2)),
      .assign .ptr [] "__triton_dist_site5_arg3" (.ptrAdd .nil (.ptrBase (d := .real) ("red_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))),
      .assign .nat [] "__triton_dist_site5_arg4" (.constNat 1),
      .assign .int [] "__triton_dist_site5_arg5" (.ref .int [] "to_rank")
    ] b = some sB6
    have e0 : evalOp (.ptrAdd .nil (.ref .ptr [] "red_seg_ptr") (.constNat 0)) b = some (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ref, hlive.redPtr, evalOp_constNat]
      simp only [Option.bind_some, Tile.scalar, Nat.add_zero]; rfl
    have e1 : evalOp (.ptrAdd .nil (.ref .ptr [] "red_seg_ptr") (.constNat 0)) sB1 = some (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.redPtr, evalOp_constNat]
      simp only [Option.bind_some, Tile.scalar, Nat.add_zero]; rfl
    have e2 : evalOp (.mul .int .nil (.ref .int [] "N") (.constInt 2)) sB2 = some (Tile.scalar (4 : Int)) := by
      rw [evalOp_mul, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.nVal]
      rw [show evalOp (.constInt 2) sB2 = some (Tile.scalar (2 : Int)) from by rw [evalOp]]; rfl
    have e3 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("red_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))) sB3 =
        some (Tile.scalar (⟨"red_flag"⟩, sPrev.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.segment]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]; rfl
    have e4 : evalOp (.constNat 1) sB4 = some (Tile.scalar (1 : Nat)) := evalOp_constNat 1 sB4
    have e5 : evalOp (.ref .int [] "to_rank") sB5 = some (Tile.scalar ((toRank r).val : Int)) := by
      rw [evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.toRank]
    rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB1 = _
    rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB2 = _
    rw [stepPrefixCode, stepPrefixStmt, e2]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB3 = _
    rw [stepPrefixCode, stepPrefixStmt, e3]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB4 = _
    rw [stepPrefixCode, stepPrefixStmt, e4]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sB5 = _
    rw [stepPrefixCode, stepPrefixStmt, e5]; dsimp only [Bind.bind, Option.bind, pure]; rfl
  have ha0 : sB6.regs .ptr [] "__triton_dist_site5_arg0" = some (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact BlockState.setReg_same ..
  have ha1 : sB6.regs .ptr [] "__triton_dist_site5_arg1" = some (Tile.scalar (⟨"red"⟩, 2 * sPrev.val)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact BlockState.setReg_same ..
  have ha2 : sB6.regs .int [] "__triton_dist_site5_arg2" = some (Tile.scalar (4 : Int)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact BlockState.setReg_same ..
  have ha3 : sB6.regs .ptr [] "__triton_dist_site5_arg3" = some (Tile.scalar (⟨"red_flag"⟩, sPrev.val)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact BlockState.setReg_same ..
  have ha4 : sB6.regs .nat [] "__triton_dist_site5_arg4" = some (Tile.scalar (1 : Nat)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact BlockState.setReg_same ..
  have ha5 : sB6.regs .int [] "__triton_dist_site5_arg5" = some (Tile.scalar ((toRank r).val : Int)) :=
    BlockState.setReg_same ..
  let remNow : List Nat := if h.val = 0 then [2, 3] else [3]
  let waits : List Nat := if h.val = 0 then [0, 0] else [0, 0, 0]
  have hlowB : lowerSite (ringArgs r)
      { work := [], ctaPhase := h.val + 1, waits := waits } sB6 site5CallSite =
      some ({ work := [], ctaPhase := h.val + 1, waits := waits },
            [Work.emit { head := .mk (.initiate (flatRingTransfer r ⟨h.val + 1, by omega⟩)) none }]) := by
    have heq : lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := waits } sB6 site5CallSite =
        lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := waits } (site5State r h) site5CallSite := by
      change lowerShmem .. = lowerShmem ..
      exact lowerShmem_eq_of_operands (fun _ _ _ => rfl) fun reg hmem => by
        rw [site5_operandTypes] at hmem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl
        · rw [ha0]; fin_cases r <;> fin_cases h <;> rfl
        · rw [ha1]; fin_cases r <;> fin_cases h <;> rfl
        · rw [ha2]; fin_cases r <;> fin_cases h <;> rfl
        · rw [ha3]; fin_cases r <;> fin_cases h <;> rfl
        · rw [ha4]; fin_cases r <;> fin_cases h <;> rfl
        · rw [ha5]; fin_cases r <;> fin_cases h <;> rfl
    rw [heq, lowerSite5_concrete]
  have hB6_keep : ∀ dt sh name,
      name ≠ "__triton_dist_site5_arg0" → name ≠ "__triton_dist_site5_arg1" →
      name ≠ "__triton_dist_site5_arg2" → name ≠ "__triton_dist_site5_arg3" →
      name ≠ "__triton_dist_site5_arg4" → name ≠ "__triton_dist_site5_arg5" →
      sB6.regs dt sh name = b.regs dt sh name := by
    intro dt sh name h0 h1 h2 h3 h4 h5
    change ((((((b.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).regs dt sh name = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h5, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h4,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h3, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h2,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h1, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h0]
  have hliveB : RingLiveRegs r ⟨h.val + 1, by omega⟩ sB6 := {
    rank := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.rank
    numRanks := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.numRanks
    nVal := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.nVal
    toRank := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.toRank
    pid := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.pid
    nBlocks := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.nBlocks
    numPid := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.numPid
    stage := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.stage
    segment := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.segment
    inPtr := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.inPtr
    redPtr := by rw [hB6_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.redPtr
  }
  have hAS : afterSyncNodes = [.code codeB, .site site5CallSite] := rfl
  have hnoAtB : noAtomicStmts codeB = Bool.true := rfl
  have hpureB : isPureAssignCode codeB = Bool.true := rfl
  have hprep : (ringCursor r st).prepare (ringArgs r) b =
      some ⟨⟨sB6, [] ++ codeB⟩, some ({ head := .mk (.initiate (flatRingTransfer r ⟨h.val + 1, by omega⟩)) none },
        curAfterPut (h.val + 1) remNow waits)⟩ := by
    have hcur : ringCursor r st = curAfterSyncWait (h.val + 1) remNow waits := by fin_cases h <;> rfl
    rw [hcur, cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [curAfterSyncWait, hAS, visitWork_code, visitNodes_cons, visitNode_code, visitNode_site,
      Prefix.run, hnoAtB, hB_code, guard, pure, Bind.bind, Option.bind, ↓reduceIte, hlowB,
      visitSite_emit, curAfterPut]
    rfl
  refine ⟨_, hprep, ?_, ?_, rfl, stmtsFoot_of_isPureAssignCode _ b hpureB⟩
  · fin_cases h <;> rfl
  · fin_cases h <;> exact hliveB

/-- Single-cut step for `s2WaitIn` (`h = 0`) and `s3WaitIn` (`h = 1`). -/
private theorem cut_waitIn_any (r : Fin 4) (h : Fin 2) (b : BlockState)
    (hlive : RingLiveRegs r ⟨h.val + 1, by omega⟩ b) :
    let st : RingStage := if h.val = 0 then .s2WaitIn else .s3WaitIn
    ∃ cut, (ringCursor r st).prepare (ringArgs r) b = some cut ∧
      cut.next = (ringStageGroup r st).map (fun g => (g, ringCursor r st.next)) ∧
      ringStageGuard r st.next cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem ∧
      stmtsFoot cut.evaluated.code b = (∅, ∅) := by
  intro st
  let sCur := segOf r ⟨h.val + 2, by omega⟩
  let sC0 := b.setReg "stage" .int [] (Tile.scalar ((h.val + 2 : Nat) : Int))
  let sC1 := sC0.setReg "segment" .int [] (Tile.scalar (sCur.val : Int))
  let sC2 := sC1.setReg "seg_off" .int [] (Tile.scalar ((2 * sCur.val : Nat) : Int))
  let sC3 := sC2.setReg "in_seg_ptr" .ptr [] (Tile.scalar (⟨"in"⟩, 2 * sCur.val))
  let sC4 := sC3.setReg "red_seg_ptr" .ptr [] (Tile.scalar (⟨"red"⟩, 2 * sCur.val))
  let sC5 := sC4.setReg "__triton_dist_site0_arg0" .ptr [] (Tile.scalar (⟨"in_flag"⟩, sCur.val))
  let sC6 := sC5.setReg "__triton_dist_site0_arg1" .nat [] (Tile.scalar (1 : Nat))
  let sC7 := sC6.setReg "__triton_dist_site0_arg2" .nat [] (Tile.scalar (1 : Nat))
  let codeC := match loopBodyNodes with | .code ss :: _ => ss | _ => []
  have hC_code : stepPrefixCode codeC sC0 = some sC7 := by
    let divisor : Op .int [] :=
      let d := Op.ref .int [] "num_ranks"
      .intRequire (.ne .int .nil d (.constInt 0)) d
    change stepPrefixCode [
      .assign .int [] "segment" (Op.truncMod .nil (.add .int .nil (.add .int .nil (.ref .int [] "rank") (.ref .int [] "stage")) (.constInt 1)) divisor),
      .assign .int [] "seg_off" (.mul .int .nil (.ref .int [] "segment") (.ref .int [] "N")),
      .assign .ptr [] "in_seg_ptr" (.ptrAdd .nil (.ptrBase (d := .real) ("in" : RegionName)) (.castIntToNat (.ref .int [] "seg_off"))),
      .assign .ptr [] "red_seg_ptr" (.ptrAdd .nil (.ptrBase (d := .real) ("red" : RegionName)) (.castIntToNat (.ref .int [] "seg_off"))),
      .assign .ptr [] "__triton_dist_site0_arg0" (.ptrAdd .nil (.ptrBase (d := .real) ("in_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))),
      .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1),
      .assign .nat [] "__triton_dist_site0_arg2" (.constNat 1)
    ] sC0 = some sC7
    have hRkC0 : sC0.regs .int [] "rank" = some (Tile.scalar (r.val : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hlive.rank
    have hNRC0 : sC0.regs .int [] "num_ranks" = some (Tile.scalar (4 : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hlive.numRanks
    have hNC1 : sC1.regs .int [] "N" = some (Tile.scalar (2 : Int)) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact hlive.nVal
    have e0 : evalOp (Op.truncMod .nil (.add .int .nil (.add .int .nil (.ref .int [] "rank") (.ref .int [] "stage")) (.constInt 1)) divisor) sC0 =
        some (Tile.scalar (sCur.val : Int)) := by
      have hnum : evalOp (.add .int .nil (.add .int .nil (.ref .int [] "rank") (.ref .int [] "stage")) (.constInt 1)) sC0 =
          some (Tile.scalar (((r.val + (h.val + 2) + 1 : Nat) : Int))) := by
        rw [evalOp_add, evalOp_add, evalOp_ref, hRkC0, evalOp_ref, BlockState.setReg_same]
        rw [show evalOp (.constInt 1) sC0 = some (Tile.scalar (1 : Int)) from by rw [evalOp]]
        fin_cases r <;> fin_cases h <;> rfl
      have hden : evalOp divisor sC0 = some (Tile.scalar (4 : Int)) := by
        simp only [divisor, evalOp, hNRC0]
        rfl
      rw [eval_truncMod_of_eq .nil _ _ sC0 _ _ hnum hden]; fin_cases r <;> fin_cases h <;> rfl
    have e1 : evalOp (.mul .int .nil (.ref .int [] "segment") (.ref .int [] "N")) sC1 =
        some (Tile.scalar ((2 * sCur.val : Nat) : Int)) := by
      rw [evalOp_mul, evalOp_ref, BlockState.setReg_same, evalOp_ref, hNC1]; fin_cases r <;> fin_cases h <;> rfl
    have e2 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("in" : RegionName)) (.castIntToNat (.ref .int [] "seg_off"))) sC2 =
        some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref, BlockState.setReg_same]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]
    have e3 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("red" : RegionName)) (.castIntToNat (.ref .int [] "seg_off"))) sC3 =
        some (Tile.scalar (⟨"red"⟩, 2 * sCur.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]
    have e4 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("in_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))) sC4 =
        some (Tile.scalar (⟨"in_flag"⟩, sCur.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_same]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]
    have e5 : evalOp (.constNat 1) sC5 = some (Tile.scalar (1 : Nat)) := evalOp_constNat 1 sC5
    have e6 : evalOp (.constNat 1) sC6 = some (Tile.scalar (1 : Nat)) := evalOp_constNat 1 sC6
    rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC1 = _
    rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC2 = _
    rw [stepPrefixCode, stepPrefixStmt, e2]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC3 = _
    rw [stepPrefixCode, stepPrefixStmt, e3]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC4 = _
    rw [stepPrefixCode, stepPrefixStmt, e4]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC5 = _
    rw [stepPrefixCode, stepPrefixStmt, e5]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sC6 = _
    rw [stepPrefixCode, stepPrefixStmt, e6]; dsimp only [Bind.bind, Option.bind, pure]; rfl
  let remAfter : List Nat := if h.val = 0 then [3] else []
  let remNow : List Nat := (h.val + 2) :: remAfter
  let waits : List Nat := if h.val = 0 then [0, 0] else [0, 0, 0]
  have hc0 : sC7.regs .ptr [] "__triton_dist_site0_arg0" = some (Tile.scalar (⟨"in_flag"⟩, sCur.val)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
    exact BlockState.setReg_same ..
  have hc1 : sC7.regs .nat [] "__triton_dist_site0_arg1" = some (Tile.scalar (1 : Nat)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..
  have hc2 : sC7.regs .nat [] "__triton_dist_site0_arg2" = some (Tile.scalar (1 : Nat)) :=
    BlockState.setReg_same ..
  have hlowC : lowerSite (ringArgs r)
      { work := [], ctaPhase := h.val + 1, waits := waits } sC7 site0CallSite =
      some ({ work := [], ctaPhase := h.val + 1, waits := waits },
            [Work.emit { head := .mk (waitInEmit r sCur).event none },
             .finishWait 0,
             .code [.code [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]]]) := by
    have heq : lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := waits } sC7 site0CallSite =
        lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := waits } (site0State r h) site0CallSite := by
      change lowerDL .. = lowerDL ..
      apply lowerDL_eq_of_operands
      intro reg hmem
      rw [site0_operandTypes] at hmem
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl
      · rw [hc0]; fin_cases r <;> fin_cases h <;> rfl
      · rw [hc1]; fin_cases r <;> fin_cases h <;> rfl
      · rw [hc2]; fin_cases r <;> fin_cases h <;> rfl
    rw [heq, lowerSite0_concrete]
  have hC7_keep : ∀ dt sh name,
      name ≠ "stage" → name ≠ "segment" → name ≠ "seg_off" → name ≠ "in_seg_ptr" → name ≠ "red_seg_ptr" →
      name ≠ "__triton_dist_site0_arg0" → name ≠ "__triton_dist_site0_arg1" → name ≠ "__triton_dist_site0_arg2" →
      sC7.regs dt sh name = b.regs dt sh name := by
    intro dt sh name h1 h2 h3 h4 h5 h6 h7 h8
    change ((((((((b.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).regs dt sh name = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h8, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h7,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h6, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h5,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h4, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h3,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h2, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h1]
  have hliveC : RingLiveRegs r ⟨h.val + 2, by omega⟩ sC7 := {
    rank := by rw [hC7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.rank
    numRanks := by rw [hC7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.numRanks
    nVal := by rw [hC7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.nVal
    toRank := by rw [hC7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.toRank
    pid := by rw [hC7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.pid
    nBlocks := by rw [hC7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.nBlocks
    numPid := by rw [hC7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.numPid
    stage := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    segment := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    inPtr := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    redPtr := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
  }
  have hLB : loopBodyNodes = .code codeC :: .site site0CallSite :: loopBodyNodes.drop 2 := rfl
  have hnoAtC : noAtomicStmts codeC = Bool.true := rfl
  have hBind : stepPrefixCode [stageBindStmt (h.val + 2)] b = some sC0 := by
    simp only [stepPrefixCode, stepPrefixStmt, stageBindStmt, Bind.bind, Option.bind]
    rw [show evalOp (.constInt ((h.val + 2 : Nat) : Int)) b = some (Tile.scalar ((h.val + 2 : Nat) : Int)) from by rw [evalOp]]
  have hprep : (ringCursor r st).prepare (ringArgs r) b =
      some ⟨⟨sC7, [stageBindStmt (h.val + 2)] ++ codeC⟩,
        some ({ head := .mk (waitInEmit r sCur).event none },
          curAfterWaitIn (h.val + 1) remAfter waits)⟩ := by
    have hcur : ringCursor r st = curAfterPut (h.val + 1) remNow waits := by fin_cases h <;> rfl
    have hrem : remNow.map stageBindStmt = stageBindStmt (h.val + 2) :: remAfter.map stageBindStmt := rfl
    rw [hcur, cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [curAfterPut, hrem, visitWork_code, visitWork_iterations, visitNodes_nil, visitIterations_cons,
      Prefix.run, guard, pure, Bind.bind, Option.bind, List.nil_append, ↓reduceIte,
      show noAtomicStmts [stageBindStmt (h.val + 2)] = Bool.true from rfl, hBind]
    rw [hLB]
    simp only [visitNodes_cons, visitNode_code, visitNode_site, Prefix.run, hnoAtC, hC_code,
      guard, pure, Bind.bind, Option.bind, ↓reduceIte, hlowC, visitSite_emit,
      List.cons_append, List.nil_append, curAfterWaitIn]
    rfl
  have hpureC : isPureAssignCode ([stageBindStmt (h.val + 2)] ++ codeC) = Bool.true := by
    fin_cases h <;> rfl
  refine ⟨_, hprep, ?_, ?_, rfl, stmtsFoot_of_isPureAssignCode _ b hpureC⟩
  · fin_cases h <;> rfl
  · fin_cases h <;> exact hliveC

/-- Single-cut step for `s2WaitRed` (`h = 0`) and `s3WaitRed` (`h = 1`). -/
private theorem cut_waitRed_any (r : Fin 4) (h : Fin 2) (b : BlockState)
    (hlive : RingLiveRegs r ⟨h.val + 2, by omega⟩ b) :
    let st : RingStage := if h.val = 0 then .s2WaitRed else .s3WaitRed
    ∃ cut, (ringCursor r st).prepare (ringArgs r) b = some cut ∧
      cut.next = (ringStageGroup r st).map (fun g => (g, ringCursor r st.next)) ∧
      ringStageGuard r st.next cut.evaluated.state ∧
      cut.evaluated.state.mem = b.mem ∧
      stmtsFoot cut.evaluated.code b = (∅, ∅) := by
  intro st
  let sCur := segOf r ⟨h.val + 2, by omega⟩
  let sD0 := b.setReg "__triton_dist_site0_result" .nat [] (Tile.scalar (0 : Nat))
  let sD1 := sD0.setReg "token" .nat [] (Tile.scalar (0 : Nat))
  let sD2 := sD1.setReg "__triton_dist_site1_arg0" .ptr [] (Tile.scalar (⟨"in"⟩, 2 * sCur.val))
  let sD3 := sD2.setReg "__triton_dist_site1_result" .ptr [] (Tile.scalar (⟨"in"⟩, 2 * sCur.val))
  let sD4 := sD3.setReg "in_seg_ptr" .ptr [] (Tile.scalar (⟨"in"⟩, 2 * sCur.val))
  let sD5 := sD4.setReg "__triton_dist_control_4_0_12_condition" .bool [] (Tile.scalar Bool.false)
  let sD6 := sD5.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar (⟨"red_flag"⟩, sCur.val))
  let sD7 := sD6.setReg "__triton_dist_site3_arg1" .nat [] (Tile.scalar (1 : Nat))
  let codeD1 := match loopBodyNodes.drop 2 with | .code ss :: _ => ss | _ => []
  let codeD2 := match loopBodyNodes.drop 4 with | .code ss :: _ => ss | _ => []
  let codeD3 := match loopBodyNodes.drop 5 with | [.branch _ _ (.code ss :: _)] => ss | _ => []
  have hD_pre1 : stepPrefixCode codeD1 sD0 = some sD2 := by
    change stepPrefixCode [
      .assign .nat [] "token" (.ref .nat [] "__triton_dist_site0_result"),
      .assign .ptr [] "__triton_dist_site1_arg0" (.ref .ptr [] "in_seg_ptr")
    ] sD0 = some sD2
    have e0 : evalOp (.ref .nat [] "__triton_dist_site0_result") sD0 = some (Tile.scalar (0 : Nat)) := by
      rw [evalOp_ref, BlockState.setReg_same]
    have e1 : evalOp (.ref .ptr [] "in_seg_ptr") sD1 = some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) := by
      rw [evalOp_ref, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.inPtr]
    rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sD1 = _
    rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]; rfl
  have hD_preBr : stepPrefixCode codeD2 sD3 = some sD5 := by
    change stepPrefixCode [
      .assign .ptr [] "in_seg_ptr" (.ref .ptr [] "__triton_dist_site1_result"),
      .assign .bool [] "__triton_dist_control_4_0_12_condition" (.eq .int .nil (.ref .int [] "stage") (.constInt 0))
    ] sD3 = some sD5
    have e0 : evalOp (.ref .ptr [] "__triton_dist_site1_result") sD3 = some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) := by
      rw [evalOp_ref, BlockState.setReg_same]
    have e1 : evalOp (.eq .int .nil (.ref .int [] "stage") (.constInt 0)) sD4 = some (Tile.scalar Bool.false) := by
      rw [evalOp_eq_int, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hlive.stage]
      rw [show evalOp (.constInt 0) sD4 = some (Tile.scalar (0 : Int)) from by rw [evalOp]]
      fin_cases h <;> rfl
    rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sD4 = _
    rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]; rfl
  have hD_pre3 : stepPrefixCode codeD3 sD5 = some sD7 := by
    change stepPrefixCode [
      .assign .ptr [] "__triton_dist_site3_arg0" (.ptrAdd .nil (.ptrBase (d := .real) ("red_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))),
      .assign .nat [] "__triton_dist_site3_arg1" (.constNat 1)
    ] sD5 = some sD7
    have e0 : evalOp (.ptrAdd .nil (.ptrBase (d := .real) ("red_flag" : RegionName)) (.castIntToNat (.ref .int [] "segment"))) sD5 =
        some (Tile.scalar (⟨"red_flag"⟩, sCur.val)) := by
      rw [evalOp_ptrAdd_nil, evalOp_ptrBase_region, evalOp_castIntToNat, evalOp_ref,
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          hlive.segment]
      simp only [Option.bind_some, Tile.scalar, Int.toNat_natCast, Nat.zero_add]; rfl
    have e1 : evalOp (.constNat 1) sD6 = some (Tile.scalar (1 : Nat)) := evalOp_constNat 1 sD6
    rw [stepPrefixCode, stepPrefixStmt, e0]; dsimp only [Bind.bind, Option.bind, pure]
    change stepPrefixCode _ sD6 = _
    rw [stepPrefixCode, stepPrefixStmt, e1]; dsimp only [Bind.bind, Option.bind, pure]; rfl
  have hd0 : sD7.regs .ptr [] "__triton_dist_site3_arg0" = some (Tile.scalar (⟨"red_flag"⟩, sCur.val)) := by
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact BlockState.setReg_same ..
  have hd1 : sD7.regs .nat [] "__triton_dist_site3_arg1" = some (Tile.scalar (1 : Nat)) :=
    BlockState.setReg_same ..
  have hD2_ref : sD2.regs .ptr [] "__triton_dist_site1_arg0" = some (Tile.scalar (⟨"in"⟩, 2 * sCur.val)) :=
    BlockState.setReg_same ..
  have hD5_cond : sD5.regs .bool [] "__triton_dist_control_4_0_12_condition" = some (Tile.scalar Bool.false) :=
    BlockState.setReg_same ..
  let remAfter : List Nat := if h.val = 0 then [3] else []
  let waits : List Nat := if h.val = 0 then [0, 0] else [0, 0, 0]
  have hlowD : lowerSite (ringArgs r)
      { work := [], ctaPhase := h.val + 1, waits := 0 :: waits } sD7 site3CallSite =
      some ({ work := [], ctaPhase := h.val + 1, waits := 0 :: waits },
            [Work.emit { head := .mk (waitRedEmit r sCur).event none }]) := by
    have heq : lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := 0 :: waits } sD7 site3CallSite =
        lowerSite (ringArgs r)
        { work := [], ctaPhase := h.val + 1, waits := 0 :: waits } (site3State r h) site3CallSite := by
      change lowerShmem .. = lowerShmem ..
      exact lowerShmem_eq_of_operands (fun _ _ _ => rfl) fun reg hmem => by
        rw [site3_operandTypes] at hmem
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with rfl | rfl
        · rw [hd0]; fin_cases r <;> fin_cases h <;> rfl
        · rw [hd1]; fin_cases r <;> fin_cases h <;> rfl
    rw [heq, lowerSite3_concrete]
  have hD7_keep : ∀ dt sh name,
      name ≠ "__triton_dist_site0_result" → name ≠ "token" →
      name ≠ "__triton_dist_site1_arg0" → name ≠ "__triton_dist_site1_result" →
      name ≠ "in_seg_ptr" → name ≠ "__triton_dist_control_4_0_12_condition" →
      name ≠ "__triton_dist_site3_arg0" → name ≠ "__triton_dist_site3_arg1" →
      sD7.regs dt sh name = b.regs dt sh name := by
    intro dt sh name h0 h1 h2 h3 h4 h5 h6 h7
    change ((((((((b.setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).setReg _ _ _ _).regs dt sh name = _
    rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h7, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h6,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h5, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h4,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h3, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h2,
        BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h1, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ h0]
  have hliveD : RingLiveRegs r ⟨h.val + 2, by omega⟩ sD7 := {
    rank := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.rank
    numRanks := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.numRanks
    nVal := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.nVal
    toRank := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.toRank
    pid := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.pid
    nBlocks := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.nBlocks
    numPid := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.numPid
    stage := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.stage
    segment := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.segment
    inPtr := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
          BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      exact BlockState.setReg_same ..
    redPtr := by rw [hD7_keep _ _ _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)]; exact hlive.redPtr
  }
  have hDrop2 : loopBodyNodes.drop 2 =
      .code codeD1 :: .site site1CallSite :: .code codeD2 ::
      [match loopBodyNodes.drop 5 with | [x] => x | _ => .code []] := rfl
  have hBr5 : (match loopBodyNodes.drop 5 with | [x] => x | _ => .code []) =
      .branch "__triton_dist_control_4_0_12_condition"
        (match loopBodyNodes.drop 5 with | [.branch _ y _] => y | _ => [])
        (.code codeD3 :: .site site3CallSite :: afterWaitRedNodes) := rfl
  have hCons : stepPrefixCode [.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")] sD2 =
      some sD3 := by
    simp only [stepPrefixCode, stepPrefixStmt, evalOp_ref, hD2_ref, Bind.bind, Option.bind]; rfl
  let fullCodeD :=
    ((([.assign .nat [] "__triton_dist_site0_result" (.constNat 0)] ++ codeD1) ++
      [.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")]) ++ codeD2) ++ codeD3
  have hprep : (ringCursor r st).prepare (ringArgs r) b =
      some ⟨⟨sD7, fullCodeD⟩,
        some ({ head := .mk (waitRedEmit r sCur).event none },
          cursorAtK21 (h.val + 1) remAfter (0 :: waits))⟩ := by
    have hcur : ringCursor r st = curAfterWaitIn (h.val + 1) remAfter waits := by fin_cases h <;> rfl
    rw [hcur, cursor_prepare_ring r _ _ rfl rfl rfl]
    simp only [curAfterWaitIn, visitWork_finishWait, visitWork_code, visitNodes_cons, visitNodes_nil, visitNode_code,
      Prefix.run, guard, pure, Bind.bind, Option.bind, List.nil_append, ↓reduceIte,
      show noAtomicStmts [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)] = Bool.true from rfl,
      show stepPrefixCode [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)] b = some sD0 from by
        simp only [stepPrefixCode, stepPrefixStmt, evalOp_constNat, Bind.bind, Option.bind]; rfl]
    rw [hDrop2]
    simp only [visitNodes_cons, visitNode_code, visitNode_site, Prefix.run, hD_pre1, guard, pure,
      Bind.bind, Option.bind, ↓reduceIte,
      show noAtomicStmts codeD1 = Bool.true from rfl,
      lowerSite1_any r { work := [], ctaPhase := h.val + 1, waits := 0 :: waits } waits sD2 rfl,
      visitSite_code, visitSite_nil,
      show noAtomicStmts [.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")] = Bool.true from rfl,
      hCons, show noAtomicStmts codeD2 = Bool.true from rfl, hD_preBr]
    rw [hBr5]
    simp only [visitNodes_cons, visitNode_branch, visitNode_code, visitNode_site,
      hD5_cond, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
      Prefix.run, hD_pre3, guard, pure, Bind.bind, Option.bind,
      show noAtomicStmts codeD3 = Bool.true from rfl, hlowD,
      visitSite_emit, List.cons_append, cursorAtK21, fullCodeD]
    rfl
  have hpureD : isPureAssignCode fullCodeD = Bool.true := rfl
  refine ⟨_, hprep, ?_, ?_, rfl, stmtsFoot_of_isPureAssignCode _ b hpureD⟩
  · fin_cases h <;> rfl
  · fin_cases h <;> exact hliveD

/-- Master single-cut `Cursor.prepare` theorem covering all 15 cuts of `compiledRingBody`
(`ring_reduce_scatter_fused_kernel`, our own newly written single-CTA fused ring) across
all 4 ranks `r : Fin 4` and arbitrary `BlockState` memory under the `MemFree` local guard
`ringStageGuard r st b`. -/
theorem ringCursor_prepare (r : Fin 4) (st : RingStage) (b : BlockState)
    (hg : ringStageGuard r st b) :
    ∃ cut, (ringCursor r st).prepare (ringArgs r) b = some cut ∧
      cut.next = (ringStageGroup r st).map (fun g => (g, ringCursor r st.next)) ∧
      ringStageGuard r st.next cut.evaluated.state ∧
      (match st with
      | .s1K21SyncBump =>
          let seg := segOf r ⟨1, by decide⟩
          stmtsFoot cut.evaluated.code b =
            ({(⟨"in"⟩, 2 * seg.val), (⟨"in"⟩, 2 * seg.val + 1), (⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)},
             {(⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)}) ∧
          cut.evaluated.state.mem "red" (2 * seg.val) =
            .of .bf16 (some (readBf16Real b "in" (2 * seg.val) + readBf16Real b "red" (2 * seg.val))) ∧
          cut.evaluated.state.mem "red" (2 * seg.val + 1) =
            .of .bf16 (some (readBf16Real b "in" (2 * seg.val + 1) + readBf16Real b "red" (2 * seg.val + 1))) ∧
          (∀ (reg : RegionName) (off : Nat), (reg, off) ≠ (⟨"red"⟩, 2 * seg.val) → (reg, off) ≠ (⟨"red"⟩, 2 * seg.val + 1) →
            cut.evaluated.state.mem reg off = b.mem reg off)
      | .s2K21SyncBump =>
          let seg := segOf r ⟨2, by decide⟩
          stmtsFoot cut.evaluated.code b =
            ({(⟨"in"⟩, 2 * seg.val), (⟨"in"⟩, 2 * seg.val + 1), (⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)},
             {(⟨"red"⟩, 2 * seg.val), (⟨"red"⟩, 2 * seg.val + 1)}) ∧
          cut.evaluated.state.mem "red" (2 * seg.val) =
            .of .bf16 (some (readBf16Real b "in" (2 * seg.val) + readBf16Real b "red" (2 * seg.val))) ∧
          cut.evaluated.state.mem "red" (2 * seg.val + 1) =
            .of .bf16 (some (readBf16Real b "in" (2 * seg.val + 1) + readBf16Real b "red" (2 * seg.val + 1))) ∧
          (∀ (reg : RegionName) (off : Nat), (reg, off) ≠ (⟨"red"⟩, 2 * seg.val) → (reg, off) ≠ (⟨"red"⟩, 2 * seg.val + 1) →
            cut.evaluated.state.mem reg off = b.mem reg off)
      | .s3K21Out =>
          stmtsFoot cut.evaluated.code b =
            ({(⟨"in"⟩, 2 * r.val), (⟨"in"⟩, 2 * r.val + 1), (⟨"red"⟩, 2 * r.val), (⟨"red"⟩, 2 * r.val + 1)},
             {(⟨"out"⟩, 0), (⟨"out"⟩, 1)}) ∧
          cut.evaluated.state.mem "out" 0 =
            .of .bf16 (some (readBf16Real b "in" (2 * r.val) + readBf16Real b "red" (2 * r.val))) ∧
          cut.evaluated.state.mem "out" 1 =
            .of .bf16 (some (readBf16Real b "in" (2 * r.val + 1) + readBf16Real b "red" (2 * r.val + 1))) ∧
          (∀ (reg : RegionName) (off : Nat), (reg, off) ≠ (⟨"out"⟩, 0) → (reg, off) ≠ (⟨"out"⟩, 1) →
            cut.evaluated.state.mem reg off = b.mem reg off)
      | _ => cut.evaluated.state.mem = b.mem ∧ stmtsFoot cut.evaluated.code b = (∅, ∅)) := by
  cases st with
  | s0WaitIn =>
    obtain ⟨h1, h2, h3⟩ := hg
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := phase0_single_cut r ⟨0, by decide⟩ b h1 h2 h3
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s0Put =>
    obtain ⟨h1, h2, h3⟩ := hg
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := phase0_single_cut r ⟨1, by decide⟩ b h1 h2 h3
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s1WaitIn =>
    obtain ⟨h1, h2, h3⟩ := hg
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := phase0_single_cut r ⟨2, by decide⟩ b h1 h2 h3
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s1WaitRed =>
    obtain ⟨h1, h2, h3⟩ := hg
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := phase0_single_cut r ⟨3, by decide⟩ b h1 h2 h3
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s1K21SyncBump =>
    obtain ⟨cut, hp, hn, hg', hf, hm0, hm1, hfr⟩ := cut_k21_inplace_any r ⟨0, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hf, hm0, hm1, hfr⟩
  | s1SyncWait =>
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := cut_syncWait_any r ⟨0, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s1Put =>
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := cut_put_any r ⟨0, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s2WaitIn =>
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := cut_waitIn_any r ⟨0, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s2WaitRed =>
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := cut_waitRed_any r ⟨0, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s2K21SyncBump =>
    obtain ⟨cut, hp, hn, hg', hf, hm0, hm1, hfr⟩ := cut_k21_inplace_any r ⟨1, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hf, hm0, hm1, hfr⟩
  | s2SyncWait =>
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := cut_syncWait_any r ⟨1, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s2Put =>
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := cut_put_any r ⟨1, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s3WaitIn =>
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := cut_waitIn_any r ⟨1, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s3WaitRed =>
    obtain ⟨cut, hp, hn, hg', hm, hf⟩ := cut_waitRed_any r ⟨1, by decide⟩ b hg
    exact ⟨cut, hp, hn, hg', hm, hf⟩
  | s3K21Out =>
    obtain ⟨cut, hp, hn, hg', hf, hm0, hm1, hfr⟩ := cut_k21_out_any r b hg
    exact ⟨cut, hp, hn, hg', hf, hm0, hm1, hfr⟩

#axiomsClean ringCursor_prepare

/--
info: Trust assumptions used by ringCursor_prepare:
  none
-/
#guard_msgs in
#print_trust_assumptions ringCursor_prepare

end VeriTile.Bench.T08.K21RepairedRing
