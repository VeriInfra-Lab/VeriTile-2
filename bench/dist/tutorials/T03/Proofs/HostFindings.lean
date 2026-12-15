import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import bench.dist.tutorials.T03.Proofs.K3Grid
import bench.dist.tutorials.T03.Proofs.K4Grid
import bench.dist.tutorials.T03.Proofs.HostOverlapResult
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Tutorial 03 host-side and under-threaded execution findings (N1 and N5, #1709)

This module proves two `model counterexample` (1b) findings in the Lean model of
the pinned Tutorial 03 (`K3` `all_gather_push_1d_kernel` and `K4`
`all_gather_push_2d_kernel`) source with zero trust assumptions (no registered
reading required; model-level results, not hardware observations):

1. **N1 — Host `(1,)` signal buffer OOB (`T03:277`)**:
   The pinned host (`03-inter-node-allgather.py:277`) allocates
   `nvshmem_create_tensor((1, ), NVSHMEM_SIGNAL_DTYPE)` (`hostSignalAllocWords = 1`
   `int64` word, 8 bytes) per double-buffer bank, whereas both K3 (`T03:73,91`)
   and K4 (`T03:143,151,163,173`) index `symm_flag + peer` for every
   `0 ≤ peer < WORLD_SIZE`.
   - **Source connection (verbatim `SourceCases` bodies; classed 1b overall because
     `hostSignalAllocWords = 1` is hand-bound)**: `t03_source_host_signal_oob`
     extracts concrete K3 and K4 sender/wait/relay events at `WORLD_SIZE = 2` and
     `WORLD_SIZE = 4` and checks them with `VeriTile.Dist.Frontend.TritonExt.PointerCasts`.
     Every access at offset `1` fails with `"pointer view: access outside allocation"`
     and every access at offset `≥ 2` fails with `"pointer view: pointer outside allocation"`
     under the 1-word host allocation, while passing under the repaired `WORLD_SIZE`-word
     allocation (`03-inter-node-allgather-fixed.py:277`).
   - **Model launches (1b)**: `t03_grid_host_signal_oob` proves for EVERY
     `WORLD_SIZE = n * l ≥ 2` and EVERY complete run of `RoundOrder.Grid.launch`
     (both K3 and K4, plus concrete non-vacuous completing-run witnesses via
     `grid_completes`) that every non-zero peer `1 ≤ rank (src p) < n * l` executes
     both a signal write (`.initiate`) and a signal wait (`pollEv`) that fail
     `checkedSignalEvent 1` and pass `checkedSignalEvent (n * l)`, while EVERY
     signal event emitted in the run passes `checkedSignalEvent (n * l)`.
     `k3_host_signal_oob` and `k4_host_signal_oob` state the matching result on
     the signed 4-rank launches `K3Grid.k3Launch` and `K4Grid.k4Launch`.

2. **N5 — Under-threaded waiting CTA when `WORLD_SIZE > threads` (`T03:69,149`)**:
   In both K3 (`T03:68-78`) and K4 (`T03:149-155`), each rank's self CTA launches
   `threads` lanes (`0 .. threads - 1`) and lane `t` polls `symm_flag + t` only
   when `t < WORLD_SIZE ∧ t ≠ rank`. When `WORLD_SIZE > threads`, **PE 0 does NOT
   stall in a single round** (no lane at PE 0 waits for peer `p ≥ threads`).
   Instead, in the Lean model of the pinned source (not a hardware observation),
   two violations are exhibited on the scaled-down hand-written
   `RoundOrder.Grid.launch` (`WORLD_SIZE = 3, threads = 2`; both K3 `n = 1, l = 3, k4 = false`
   and K4 `n = 3, l = 1, k4 = true`; pinned widths are `128` for K3 and `1024` for K4
   at `T03:190`, where only `T03Overlap.off_roster` is proved at `WORLD_SIZE ≥ 129/1025`):
   - **N5a (1b; early return & stale output at PE 0, `rounds = 1`, with verbatim
     `SourceCases` connection)**: `t03_underthreaded_pe0_early_return` exhibits a reachable run
     where EVERY actor on PE 0 (waiting parent CTA, both waiting lanes, and both
     sender CTAs) retires (`pc = none`) without polling PE 2 and before PE 2
     delivers, leaving PE 0's output slot for PE 2 at its stale pre-kernel value
     (`¬ RoundOrder.Grid.Result 1 x f`).
   - **N5b (Permanent stuck run / `¬ CanCompleteFromEveryPrefix`, `rounds = 3`,
     double-buffered `flag0`/`flag1`, class 1b)**: `t03_underthreaded_doublebuf_stuck`
     and `t03_underthreaded_not_canCompleteFromEveryPrefix` show that because PE 0
     and PE 1 return early from Calls 0 and 1 without waiting for PE 2, PE 0
     advances two rounds ahead and delivers Call 2's `SET 14` onto PE 2's
     `flag0[0]` slot while PE 2's Call 0 waiting lane 0 is parked at `EQ 12`.
     From that reachable configuration `stuck`, `flag0[0]` remains `14` forever,
     PE 2's Call 0 lane 0 can never step again (`∀ u, ¬ step L g (.agent lane) u`),
     and NO continuation can ever complete (`∀ ds g, Run L stuck ds g → ¬ Complete g`).
   - **N5c (Positive contrast at `threads = 3 ≥ WORLD_SIZE`)**:
     `t03_covered_threads_positive` contrasts with `threads = 3`, where
     `grid_implementsAll`, `grid_canCompleteFromEveryPrefix`, and `grid_completes`
     hold and PE 0's Call 0 waiting parent cannot release its local stream counter
     until PE 0 has polled PE 2 and PE 2 has delivered.
-/

namespace VeriTile.Bench.T03.HostFindings
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Dist.Frontend.TritonExt
open VeriTile.Bench.T03 VeriTile.Bench.T03.RoundOrder VeriTile.Bench.T03.RoundOrder.Grid
open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private byteWidth natIndex Pointer.checkAlignment Pointer.advance Pointer.range
  Pointer.signalRange signalValue indexValue ptrValue eval remote
  from VeriTile.Dist.Frontend.TritonExt.PointerCasts
noncomputable section

/-! ## 1. N1 — Host `(1,)` signal buffer allocation OOB (`T03:277`) -/

/-- Pinned T03 host signal allocation per double-buffer bank (`T03:277`:
`nvshmem_create_tensor((1, ), NVSHMEM_SIGNAL_DTYPE)` = 1 `int64` word). -/
def hostSignalAllocWords : Nat := 1

/-- Validate the NVSHMEM `int64` (`NVSHMEM_SIGNAL_DTYPE`) signal address accessed
by a T03 `Event` — either a `signal_wait_until` acquire wait on `symm_flag + offset`
or a `putmem_signal[_nbi]_block` completion write to `symm_flag + offset` — against
a symmetric `int64` allocation of `words` words (`8 * words` bytes), using the
typed pointer-view checker `PointerCasts.project` (mirroring
`VeriTile.Bench.T06.Fallback.checkedWord`). -/
def checkedSignalEvent (words : Nat) (e : Event) : Except String (List PointerCasts.Access) :=
  match e with
  | .wait (.word a) cmp target _ =>
      let alloc : PointerCasts.Allocation := ⟨a.space, a.region, 0, 8 * words, .i64, Bool.true⟩
      let ptr := PointerCasts.AddressExpr.add (.var "symm_flag") (.literal a.offset)
      PointerCasts.project
        { pointers := [⟨"symm_flag", alloc, .i64⟩], signalRegions := [a.region] }
        [.wait ptr cmp (.literal target)]
  | .initiate tr =>
      match tr.completion with
      | some b =>
          match b.counter with
          | .word a =>
              let dummyBuf : PointerCasts.Allocation :=
                ⟨.global 0, "__payload__", 0, 0, .i8, Bool.true⟩
              let sigAlloc : PointerCasts.Allocation :=
                ⟨a.space, a.region, 0, 8 * words, .i64, Bool.true⟩
              let peer := match a.space with | .global r => r | _ => 0
              let ptr := PointerCasts.AddressExpr.add (.var "symm_flag") (.literal a.offset)
              PointerCasts.project
                { pointers := [⟨"symm_ptr", dummyBuf, .i8⟩, ⟨"symm_flag", sigAlloc, .i64⟩]
                  signalRegions := [a.region] }
                [.putSignal tr.nbi (.var "symm_ptr") (.var "symm_ptr") (.literal 0)
                  ptr (.literal b.amount) b.op (.literal peer)]
          | _ => .error "expected a word signal completion"
      | none => .error "expected a T03 put-with-signal event"
  | _ => .error "expected a T03 signal wait or put-with-signal event"

private theorem eraseDups_singleton {α : Type} [BEq α] (x : α) :
    [x].eraseDups = [x] := rfl

private theorem eraseDups_pair {α : Type} [BEq α] [LawfulBEq α] {x y : α} (h : x ≠ y) :
    [x, y].eraseDups = [x, y] := by
  have hne' : (y == x) = Bool.false := beq_eq_false_iff_ne.mpr h.symm
  simp [List.eraseDups, List.eraseDupsBy, List.eraseDupsBy.loop, hne']

private theorem nvOperand_nat {target : Nat} (htarg : target < 2 ^ 64) :
    Frontend.SignalRegion.nvOperand (target : Int) = some (BitVec.ofNat 64 target) := by
  unfold Frontend.SignalRegion.nvOperand
  have hlt : target < 18446744073709551616 := htarg
  simp [hlt, guard, BitVec.ofInt_natCast]

private theorem signalValue_of_eq {n : Int} {msg : String} {bits : BitVec 64}
    (h : Frontend.SignalRegion.nvOperand n = some bits) :
    signalValue n msg = .ok bits := by
  unfold signalValue
  rw [h]
  rfl

private theorem signalValue_nat {target : Nat} (msg : String) (htarg : target < 2 ^ 64) :
    signalValue (target : Int) msg = .ok (BitVec.ofNat 64 target) :=
  signalValue_of_eq (nvOperand_nat htarg)

private theorem int_mul_8_nonneg (k : Nat) : ¬ ((k : Int) * 8 < 0) := by omega
private theorem int_mul_8_toNat (k : Nat) : ((k : Int) * 8).toNat = k * 8 := by omega
private theorem int_zero_add_mul8 (k : Nat) :
    (Int.ofNat 0 + (k : Int) * Int.ofNat 8) = (k : Int) * 8 := by simp

private theorem bind_eq_left {α β : Type} {x : Except String α} {a : α}
    {f : α → Except String β} {rhs : Except String β}
    (hx : x = .ok a) (hf : f a = rhs) : (x >>= f) = rhs := by
  rw [hx]; exact hf

private theorem bind_eq_err {α β : Type} {x : Except String α} {e : String}
    {f : α → Except String β} (hx : x = .error e) : (x >>= f) = .error e := by
  rw [hx]; rfl

private theorem forIn_one_ok {α β : Type} {x : α} {init b : β}
    {f : α → β → Except String (ForInStep β)} (h : f x init = .ok (.yield b)) :
    forIn ([x] : List α) init f = .ok b := by
  simp [List.forIn_cons, List.forIn_nil, h, bind, pure, Except.bind, Except.pure]

private theorem forIn_one_err {α β : Type} {x : α} {init : β} {e : String}
    {f : α → β → Except String (ForInStep β)} (h : f x init = .error e) :
    forIn ([x] : List α) init f = .error e := by
  simp [List.forIn_cons, h, bind, Except.bind]

private theorem forIn_two_ok {α β : Type} {x y : α} {init b1 b2 : β}
    {f : α → β → Except String (ForInStep β)}
    (h1 : f x init = .ok (.yield b1)) (h2 : f y b1 = .ok (.yield b2)) :
    forIn ([x, y] : List α) init f = .ok b2 := by
  simp [List.forIn_cons, List.forIn_nil, h1, h2, bind, pure, Except.bind, Except.pure]

private theorem forIn_array_one_ok {α β : Type} {x : α} {init b : β}
    {f : α → β → Except String (ForInStep β)} (h : f x init = .ok (.yield b)) :
    forIn (#[x] : Array α) init f = .ok b := by
  rw [← Array.forIn_toList]
  exact forIn_one_ok h

private theorem wait_alloc_check (words : Nat) (a : Addr) :
    let alloc : PointerCasts.Allocation := ⟨a.space, a.region, 0, 8 * words, .i64, Bool.true⟩
    forIn [alloc].eraseDups PUnit.unit (fun x _ => do
      if [a.region].contains x.region && !(x.unit == .i64 || x.unit == .u64) then
        throw "signal region: expected int64 or uint64 storage"
      let w ← byteWidth x.unit
      unless x.baseByte % w == 0 && x.extentBytes % w == 0 do
        throw "pointer view: allocation is not aligned to its cell unit"
      if [alloc].eraseDups.any (fun b => b != x && b.space == x.space && b.region == x.region) then
        throw "pointer view: inconsistent allocation for aliased arguments"
      if [alloc].eraseDups.any (fun b => b != x && b.space == x.space &&
          max x.baseByte b.baseByte < min (x.baseByte + x.extentBytes) (b.baseByte + b.extentBytes)) then
        throw "pointer view: distinct allocations overlap in one address space"
      pure (ForInStep.yield PUnit.unit)) =
    (Except.ok PUnit.unit : Except String PUnit) := by
  have h1 : (8 * words) % 8 = 0 := Nat.mul_mod_right 8 words
  simp [eraseDups_singleton, byteWidth, h1, bind, pure, Except.bind, Except.pure]

private theorem put_alloc_check (words peer : Nat) (reg : RegionName) (hreg : reg ≠ "__payload__") :
    let payloadAlloc : PointerCasts.Allocation := ⟨.global 0, "__payload__", 0, 0, .i8, Bool.true⟩
    let flagAlloc : PointerCasts.Allocation := ⟨.global peer, reg, 0, 8 * words, .i64, Bool.true⟩
    forIn [payloadAlloc, flagAlloc].eraseDups PUnit.unit (fun x _ => do
      if [reg].contains x.region && !(x.unit == .i64 || x.unit == .u64) then
        throw "signal region: expected int64 or uint64 storage"
      let w ← byteWidth x.unit
      unless x.baseByte % w == 0 && x.extentBytes % w == 0 do
        throw "pointer view: allocation is not aligned to its cell unit"
      if [payloadAlloc, flagAlloc].eraseDups.any (fun b => b != x && b.space == x.space && b.region == x.region) then
        throw "pointer view: inconsistent allocation for aliased arguments"
      if [payloadAlloc, flagAlloc].eraseDups.any (fun b => b != x && b.space == x.space &&
          max x.baseByte b.baseByte < min (x.baseByte + x.extentBytes) (b.baseByte + b.extentBytes)) then
        throw "pointer view: distinct allocations overlap in one address space"
      pure (ForInStep.yield PUnit.unit)) =
    (Except.ok PUnit.unit : Except String PUnit) := by
  have h1 : (8 * words) % 8 = 0 := Nat.mul_mod_right 8 words
  have hne : (⟨.global 0, "__payload__", 0, 0, .i8, Bool.true⟩ : PointerCasts.Allocation) ≠
      ⟨.global peer, reg, 0, 8 * words, .i64, Bool.true⟩ := fun e => by
    injection e with _ hr; exact hreg hr.symm
  dsimp only []
  rw [eraseDups_pair hne]
  simp [hreg, hreg.symm, h1, byteWidth, bind, pure, Except.bind, Except.pure]

private theorem eval_symm_flag_ok (allocs : List PointerCasts.Allocation)
    (sp : Space) (reg : RegionName) (words off : Nat)
    (tail : List (String × PointerCasts.Operand)) (hle : off * 8 ≤ 8 * words) :
    let alloc : PointerCasts.Allocation := ⟨sp, reg, 0, 8 * words, .i64, Bool.true⟩
    let p0 : PointerCasts.Pointer := ⟨alloc, 0, some .i64, Bool.false⟩
    let p1 : PointerCasts.Pointer := ⟨alloc, off * 8, some .i64, Bool.false⟩
    eval allocs (("symm_flag", .pointer p0) :: tail)
      (.add (.var "symm_flag") (.literal off)) = .ok (.pointer p1) := by
  simp only [eval, List.lookup, beq_self_eq_true, Option.elim, Pointer.advance, byteWidth,
    natIndex, int_zero_add_mul8, int_mul_8_nonneg, int_mul_8_toNat, hle, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

private theorem eval_symm_flag_gt (allocs : List PointerCasts.Allocation)
    (sp : Space) (reg : RegionName) (words off : Nat)
    (tail : List (String × PointerCasts.Operand)) (hgt : words < off) :
    let alloc : PointerCasts.Allocation := ⟨sp, reg, 0, 8 * words, .i64, Bool.true⟩
    let p0 : PointerCasts.Pointer := ⟨alloc, 0, some .i64, Bool.false⟩
    eval allocs (("symm_flag", .pointer p0) :: tail)
      (.add (.var "symm_flag") (.literal off)) =
      .error "pointer view: pointer outside allocation" := by
  have h2 : ¬ (off * 8 ≤ 8 * words) := by omega
  simp only [eval, List.lookup, beq_self_eq_true, Option.elim, Pointer.advance, byteWidth,
    natIndex, int_zero_add_mul8, int_mul_8_nonneg, int_mul_8_toNat, h2, ↓reduceIte,
    bind, Except.bind]

private theorem signalRange_exact (sp : Space) (reg : RegionName) (words : Nat) (msg : String) :
    let alloc : PointerCasts.Allocation := ⟨sp, reg, 0, 8 * words, .i64, Bool.true⟩
    let p1 : PointerCasts.Pointer := ⟨alloc, words * 8, some .i64, Bool.false⟩
    Pointer.signalRange p1 msg = .error "pointer view: access outside allocation" := by
  have h2 : ¬ (8 * words + 8 ≤ 8 * words) := by omega
  have h3 : words * 8 = 8 * words := Nat.mul_comm words 8
  simp only [Pointer.signalRange, Pointer.range, byteWidth, beq_self_eq_true, Bool.true_or,
    h3, Nat.mul_mod_right, h2, ↓reduceIte, bind, pure, Except.bind, Except.pure]

private theorem signalRange_ok (sp : Space) (reg : RegionName) (words off : Nat) (msg : String)
    (hlt : off < words) :
    let alloc : PointerCasts.Allocation := ⟨sp, reg, 0, 8 * words, .i64, Bool.true⟩
    let p1 : PointerCasts.Pointer := ⟨alloc, off * 8, some .i64, Bool.false⟩
    Pointer.signalRange p1 msg = .ok ⟨⟨sp, reg, off⟩, 1⟩ := by
  have h3 : (off * 8) % 8 = 0 := Nat.mul_mod_left off 8
  have h4 : off * 8 + 8 ≤ 8 * words := by omega
  have h5 : (off * 8) / 8 = off := Nat.mul_div_cancel off (by decide)
  simp only [Pointer.signalRange, Pointer.range, byteWidth, beq_self_eq_true, Bool.true_or,
    h3, h4, h5, ↓reduceIte, bind, pure, Except.bind, Except.pure]

/-- Any `signal_wait_until` at exact boundary offset `a.offset = words` passes
one-past-end pointer formation (`8 * words ≤ 8 * words`) and fails the 8-byte
word dereference (`"pointer view: access outside allocation"`). -/
theorem checkedSignalEvent_wait_oob_exact (words : Nat) (a : Addr) (cmp : Cmp)
    (target : Nat) (mode : Mode) (hoff : a.offset = words) :
    checkedSignalEvent words (.wait (.word a) cmp target mode) =
      .error "pointer view: access outside allocation" := by
  let alloc : PointerCasts.Allocation := ⟨a.space, a.region, 0, 8 * words, .i64, Bool.true⟩
  let p0 : PointerCasts.Pointer := ⟨alloc, 0, some .i64, Bool.false⟩
  dsimp only [checkedSignalEvent]
  rw [hoff]
  unfold PointerCasts.project PointerCasts.projectMulticast
  dsimp only [List.map, List.nil_append, List.append_nil]
  rw [if_pos (by decide : (["symm_flag"] : List String).Nodup)]
  apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
  apply bind_eq_left (wait_alloc_check words a)
  apply bind_eq_left (forIn_one_ok (b := [("symm_flag", .pointer p0)]) (by
    simp [p0, alloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure]))
  apply bind_eq_err (forIn_one_err (by
    dsimp only []
    apply bind_eq_left (bind_eq_left (eval_symm_flag_ok _ a.space a.region words words [] (by omega))
      (f := ptrValue) rfl)
    simp only [List.contains_cons, beq_self_eq_true, Bool.true_or, ↓reduceIte]
    apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
    exact bind_eq_err (signalRange_exact a.space a.region words "signal wait")))

/-- Any `signal_wait_until` strictly past `words` (`words < a.offset`) fails
already at pointer arithmetic (`"pointer view: pointer outside allocation"`). -/
theorem checkedSignalEvent_wait_oob_gt (words : Nat) (a : Addr) (cmp : Cmp)
    (target : Nat) (mode : Mode) (hoff : words < a.offset) :
    checkedSignalEvent words (.wait (.word a) cmp target mode) =
      .error "pointer view: pointer outside allocation" := by
  let alloc : PointerCasts.Allocation := ⟨a.space, a.region, 0, 8 * words, .i64, Bool.true⟩
  let p0 : PointerCasts.Pointer := ⟨alloc, 0, some .i64, Bool.false⟩
  dsimp only [checkedSignalEvent]
  unfold PointerCasts.project PointerCasts.projectMulticast
  dsimp only [List.map, List.nil_append, List.append_nil]
  rw [if_pos (by decide : (["symm_flag"] : List String).Nodup)]
  apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
  apply bind_eq_left (wait_alloc_check words a)
  apply bind_eq_left (forIn_one_ok (b := [("symm_flag", .pointer p0)]) (by
    simp [p0, alloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure]))
  apply bind_eq_err (forIn_one_err (by
    dsimp only []
    exact bind_eq_err (bind_eq_err (eval_symm_flag_gt _ a.space a.region words a.offset [] hoff))))

/-- Any `signal_wait_until` at `words ≤ a.offset` is rejected (`isOk = false`). -/
theorem checkedSignalEvent_wait_oob (words : Nat) (a : Addr) (cmp : Cmp)
    (target : Nat) (mode : Mode) (hoff : words ≤ a.offset) :
    (checkedSignalEvent words (.wait (.word a) cmp target mode)).isOk = Bool.false := by
  rcases eq_or_lt_of_le hoff with h | h
  · rw [checkedSignalEvent_wait_oob_exact words a cmp target mode h.symm]; rfl
  · rw [checkedSignalEvent_wait_oob_gt words a cmp target mode h]; rfl

/-- Any `signal_wait_until` strictly within `words` (`a.offset < words`) with an
in-range 64-bit signal target is accepted by `checkedSignalEvent words`. -/
theorem checkedSignalEvent_wait_ok (words : Nat) (a : Addr) (cmp : Cmp)
    (target : Nat) (mode : Mode) (hoff : a.offset < words)
    (htarg : target < 2 ^ 64) :
    checkedSignalEvent words (.wait (.word a) cmp target mode) =
      .ok [.wait ⟨a, Bool.true, cmp, BitVec.ofNat 64 target⟩] := by
  let alloc : PointerCasts.Allocation := ⟨a.space, a.region, 0, 8 * words, .i64, Bool.true⟩
  let p0 : PointerCasts.Pointer := ⟨alloc, 0, some .i64, Bool.false⟩
  dsimp only [checkedSignalEvent]
  unfold PointerCasts.project PointerCasts.projectMulticast
  dsimp only [List.map, List.nil_append, List.append_nil]
  rw [if_pos (by decide : (["symm_flag"] : List String).Nodup)]
  apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
  apply bind_eq_left (wait_alloc_check words a)
  apply bind_eq_left (forIn_one_ok (b := [("symm_flag", .pointer p0)]) (by
    simp [p0, alloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure]))
  apply bind_eq_left (forIn_one_ok (b := ⟨#[.wait ⟨a, Bool.true, cmp, BitVec.ofNat 64 target⟩],
    [("symm_flag", .pointer p0)]⟩) (by
    dsimp only []
    apply bind_eq_left (bind_eq_left (eval_symm_flag_ok _ a.space a.region words a.offset [] (by omega))
      (f := ptrValue) rfl)
    simp only [List.contains_cons, beq_self_eq_true, Bool.true_or, ↓reduceIte]
    apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
    apply bind_eq_left (signalRange_ok a.space a.region words a.offset "signal wait" hoff)
    apply bind_eq_left (by rfl : eval [alloc].eraseDups [("symm_flag", .pointer p0)] (.literal target) = .ok (.index (target : Int)))
    apply bind_eq_left (by rfl : indexValue (.index (target : Int)) = .ok (target : Int))
    apply bind_eq_left (signalValue_nat "signal wait: target" htarg)
    apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
    rfl))
  apply bind_eq_left (forIn_array_one_ok (b := PUnit.unit) (by
    simp [List.forIn_nil, bind, pure, Except.bind, Except.pure]))
  rfl

private theorem put_transfer_step (allocs : List PointerCasts.Allocation)
    (pFlag : PointerCasts.Pointer) (peer : Nat) :
    let payloadAlloc : PointerCasts.Allocation := ⟨.global 0, "__payload__", 0, 0, .i8, Bool.true⟩
    let pPay : PointerCasts.Pointer := ⟨payloadAlloc, 0, some .i8, Bool.false⟩
    let env : List (String × PointerCasts.Operand) := [("symm_flag", .pointer pFlag), ("symm_ptr", .pointer pPay)]
    (do
      let dst ← eval allocs env (.var "symm_ptr") >>= ptrValue
      let src ← eval allocs env (.var "symm_ptr") >>= ptrValue
      unless dst.allocation.unit == src.allocation.unit do
        throw "pointer view: cell transfers require the same dtype at both endpoints"
      let bytes ← natIndex (← indexValue (← eval allocs env (.literal 0)))
      let pr ← natIndex (← indexValue (← eval allocs env (.literal peer)))
      let dr ← Pointer.range dst bytes
      let sr ← Pointer.range src bytes
      if Bool.true then pure (← remote dst dr pr, sr, pr)
      else pure (dr, ← remote src sr pr, pr)) =
      .ok (⟨⟨.global peer, "__payload__", 0⟩, 0⟩, ⟨⟨.global 0, "__payload__", 0⟩, 0⟩, peer) := by
  have hpeerNonneg : ¬ ((peer : Int) < 0) := by omega
  simp [eval, List.lookup, ptrValue, indexValue, natIndex, Pointer.range, byteWidth,
    remote, symmAt, hpeerNonneg, bind, pure, Except.bind, Except.pure]

/-- Any `putmem_signal[_nbi]_block` completion write at exact boundary offset
`a.offset = words` (`a.region ≠ "__payload__"`) fails with
`"pointer view: access outside allocation"`. -/
theorem checkedSignalEvent_put_oob_exact (words : Nat) (tr : Transfer) (a : Addr)
    (op : SignalOp) (amount : Nat) (mode : Mode) (peer : Nat)
    (hcomp : tr.completion = some ⟨.word a, op, amount, mode⟩)
    (hspace : a.space = .global peer) (hreg : a.region ≠ "__payload__")
    (hoff : a.offset = words) :
    checkedSignalEvent words (.initiate tr) =
      .error "pointer view: access outside allocation" := by
  let payloadAlloc : PointerCasts.Allocation := ⟨.global 0, "__payload__", 0, 0, .i8, Bool.true⟩
  let flagAlloc : PointerCasts.Allocation := ⟨.global peer, a.region, 0, 8 * words, .i64, Bool.true⟩
  let pPay : PointerCasts.Pointer := ⟨payloadAlloc, 0, some .i8, Bool.false⟩
  let pFlag : PointerCasts.Pointer := ⟨flagAlloc, 0, some .i64, Bool.false⟩
  dsimp only [checkedSignalEvent]
  rw [hcomp]
  dsimp only []
  rw [hspace, hoff]
  unfold PointerCasts.project PointerCasts.projectMulticast
  dsimp only [List.map, List.nil_append, List.append_nil]
  rw [if_pos (by decide : (["symm_ptr", "symm_flag"] : List String).Nodup)]
  apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
  apply bind_eq_left (put_alloc_check words peer a.region hreg)
  apply bind_eq_left (forIn_two_ok (b1 := [("symm_ptr", .pointer pPay)])
    (b2 := [("symm_flag", .pointer pFlag), ("symm_ptr", .pointer pPay)])
    (by simp [pPay, payloadAlloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure])
    (by simp [pFlag, flagAlloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure]))
  apply bind_eq_err (forIn_one_err (by
    dsimp only []
    apply bind_eq_left (put_transfer_step _ pFlag peer)
    apply bind_eq_left (bind_eq_left (eval_symm_flag_ok _ (.global peer) a.region words words
      [("symm_ptr", .pointer pPay)] (by omega)) (f := ptrValue) rfl)
    simp only [List.contains_cons, beq_self_eq_true, Bool.true_or, ↓reduceIte]
    apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
    exact bind_eq_err (signalRange_exact (.global peer) a.region words "signal write")))

/-- Any `putmem_signal[_nbi]_block` completion write strictly past `words`
(`words < a.offset`, `a.region ≠ "__payload__"`) fails with
`"pointer view: pointer outside allocation"`. -/
theorem checkedSignalEvent_put_oob_gt (words : Nat) (tr : Transfer) (a : Addr)
    (op : SignalOp) (amount : Nat) (mode : Mode) (peer : Nat)
    (hcomp : tr.completion = some ⟨.word a, op, amount, mode⟩)
    (hspace : a.space = .global peer) (hreg : a.region ≠ "__payload__")
    (hoff : words < a.offset) :
    checkedSignalEvent words (.initiate tr) =
      .error "pointer view: pointer outside allocation" := by
  let payloadAlloc : PointerCasts.Allocation := ⟨.global 0, "__payload__", 0, 0, .i8, Bool.true⟩
  let flagAlloc : PointerCasts.Allocation := ⟨.global peer, a.region, 0, 8 * words, .i64, Bool.true⟩
  let pPay : PointerCasts.Pointer := ⟨payloadAlloc, 0, some .i8, Bool.false⟩
  let pFlag : PointerCasts.Pointer := ⟨flagAlloc, 0, some .i64, Bool.false⟩
  dsimp only [checkedSignalEvent]
  rw [hcomp]
  dsimp only []
  rw [hspace]
  unfold PointerCasts.project PointerCasts.projectMulticast
  dsimp only [List.map, List.nil_append, List.append_nil]
  rw [if_pos (by decide : (["symm_ptr", "symm_flag"] : List String).Nodup)]
  apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
  apply bind_eq_left (put_alloc_check words peer a.region hreg)
  apply bind_eq_left (forIn_two_ok (b1 := [("symm_ptr", .pointer pPay)])
    (b2 := [("symm_flag", .pointer pFlag), ("symm_ptr", .pointer pPay)])
    (by simp [pPay, payloadAlloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure])
    (by simp [pFlag, flagAlloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure]))
  apply bind_eq_err (forIn_one_err (by
    dsimp only []
    apply bind_eq_left (put_transfer_step _ pFlag peer)
    exact bind_eq_err (bind_eq_err (eval_symm_flag_gt _ (.global peer) a.region words a.offset
      [("symm_ptr", .pointer pPay)] hoff))))

/-- Any `putmem_signal[_nbi]_block` completion write at `words ≤ a.offset` is
rejected (`isOk = false`). -/
theorem checkedSignalEvent_put_oob (words : Nat) (tr : Transfer) (a : Addr)
    (op : SignalOp) (amount : Nat) (mode : Mode) (peer : Nat)
    (hcomp : tr.completion = some ⟨.word a, op, amount, mode⟩)
    (hspace : a.space = .global peer) (hreg : a.region ≠ "__payload__")
    (hoff : words ≤ a.offset) :
    (checkedSignalEvent words (.initiate tr)).isOk = Bool.false := by
  rcases eq_or_lt_of_le hoff with h | h
  · rw [checkedSignalEvent_put_oob_exact words tr a op amount mode peer hcomp hspace hreg h.symm]; rfl
  · rw [checkedSignalEvent_put_oob_gt words tr a op amount mode peer hcomp hspace hreg h]; rfl

/-- Any `putmem_signal[_nbi]_block` completion write strictly within `words`
(`a.offset < words`, `amount < 2^64`, `a.region ≠ "__payload__"`) is accepted
by `checkedSignalEvent words`. -/
theorem checkedSignalEvent_put_ok (words : Nat) (tr : Transfer) (a : Addr)
    (op : SignalOp) (amount : Nat) (mode : Mode) (peer : Nat)
    (hcomp : tr.completion = some ⟨.word a, op, amount, mode⟩)
    (hspace : a.space = .global peer) (hreg : a.region ≠ "__payload__")
    (hoff : a.offset < words) (hamt : amount < 2 ^ 64) :
    (checkedSignalEvent words (.initiate tr)).isOk = Bool.true := by
  let payloadAlloc : PointerCasts.Allocation := ⟨.global 0, "__payload__", 0, 0, .i8, Bool.true⟩
  let flagAlloc : PointerCasts.Allocation := ⟨.global peer, a.region, 0, 8 * words, .i64, Bool.true⟩
  let pPay : PointerCasts.Pointer := ⟨payloadAlloc, 0, some .i8, Bool.false⟩
  let pFlag : PointerCasts.Pointer := ⟨flagAlloc, 0, some .i64, Bool.false⟩
  let acc : PointerCasts.Access := .putSignal tr.nbi
    ⟨⟨.global peer, "__payload__", 0⟩, 0⟩
    ⟨⟨.global 0, "__payload__", 0⟩, 0⟩
    ⟨⟨.global peer, a.region, a.offset⟩, Bool.true, op, BitVec.ofNat 64 amount⟩
  have hok : checkedSignalEvent words (.initiate tr) = .ok [acc] := by
    dsimp only [checkedSignalEvent]
    rw [hcomp]
    dsimp only []
    rw [hspace]
    unfold PointerCasts.project PointerCasts.projectMulticast
    dsimp only [List.map, List.nil_append, List.append_nil]
    rw [if_pos (by decide : (["symm_ptr", "symm_flag"] : List String).Nodup)]
    apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
    apply bind_eq_left (put_alloc_check words peer a.region hreg)
    apply bind_eq_left (forIn_two_ok (b1 := [("symm_ptr", .pointer pPay)])
      (b2 := [("symm_flag", .pointer pFlag), ("symm_ptr", .pointer pPay)])
      (by simp [pPay, payloadAlloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure])
      (by simp [pFlag, flagAlloc, Pointer.checkAlignment, byteWidth, bind, pure, Except.bind, Except.pure]))
    apply bind_eq_left (forIn_one_ok (b := ⟨#[acc],
      [("symm_flag", .pointer pFlag), ("symm_ptr", .pointer pPay)]⟩) (by
      dsimp only []
      apply bind_eq_left (put_transfer_step _ pFlag peer)
      apply bind_eq_left (bind_eq_left (eval_symm_flag_ok _ (.global peer) a.region words a.offset
        [("symm_ptr", .pointer pPay)] (by omega)) (f := ptrValue) rfl)
      simp only [List.contains_cons, beq_self_eq_true, Bool.true_or, ↓reduceIte]
      apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
      apply bind_eq_left (signalRange_ok (.global peer) a.region words a.offset "signal write" hoff)
      apply bind_eq_left (a := ⟨⟨.global peer, a.region, a.offset⟩, 1⟩)
        (by simp [remote, symmAt, pure, Except.pure])
      apply bind_eq_left (by rfl : eval [payloadAlloc, flagAlloc].eraseDups
        [("symm_flag", .pointer pFlag), ("symm_ptr", .pointer pPay)] (.literal amount) =
        .ok (.index (amount : Int)))
      apply bind_eq_left (by rfl : indexValue (.index (amount : Int)) = .ok (amount : Int))
      apply bind_eq_left (signalValue_nat "signal write: value" hamt)
      apply bind_eq_left (by rfl : (pure PUnit.unit : Except String PUnit) = .ok ())
      rfl))
    apply bind_eq_left (forIn_array_one_ok (b := PUnit.unit) (by
      dsimp only [acc]
      apply bind_eq_left (forIn_one_ok (b := PUnit.unit) (by
        simp [bind, pure, Except.bind, Except.pure]))
      rfl))
    rfl
  rw [hok]; rfl

/-! ### 1a. Source connection: verbatim `SourceCases` bodies emit OOB events under `hostSignalAllocWords = 1` -/

private def srcSenderArgs (world threads rank pid : Nat) : LaunchArgs :=
  { (typedArgs rank pid) with numRanks := world, threadCount := threads }

private def srcLaneArgs (world threads rank lane : Nat) : LaunchArgs :=
  { (typedArgs rank rank) with
    agent := .thread ⟨rank, [rank]⟩ 0 lane
    numRanks := world
    threadCount := threads
    wholeCta := Bool.false
    handoffWords := some ⟨perCta, perCta_separated⟩ }

private def srcState (rank pid : Nat) (sigVal : Int := 11) (bpr : Int := 2) : BlockState :=
  (((typedState pid).setReg "rank" .int [] (Tile.scalar (rank : Int))).setReg
    "signal_value" .int [] (Tile.scalar sigVal)).setReg
    "bytes_per_rank" .int [] (Tile.scalar bpr)

/-- Extract the event stream of the verbatim K3 (`k4 = false`) or K4 (`k4 = true`)
body in `SourceCases` for a sender/relay CTA. -/
def sourceCtaEvents (k4 : Bool) (nodes world threads rank pid : Nat) : Option (List Event) :=
  let body := if k4 then SourceCases.all_gather_push_2d_kernel "buf" "flag" nodes world
    else SourceCases.all_gather_push_1d_kernel "buf" "flag" world
  collectEvents (srcSenderArgs world threads rank pid) body.start (srcState rank pid) 6

/-- Extract the event stream of the verbatim K3 (`k4 = false`) or K4 (`k4 = true`)
body in `SourceCases` for a self-CTA waiting lane. -/
def sourceLaneEvents (k4 : Bool) (nodes world threads rank lane : Nat) : Option (List Event) :=
  let body := if k4 then SourceCases.all_gather_push_2d_kernel "buf" "flag" nodes world
    else SourceCases.all_gather_push_1d_kernel "buf" "flag" world
  collectEvents (srcLaneArgs world threads rank lane) body.start (srcState rank rank) 8

/-- Check the `k`-th extracted event against an `int64` signal allocation of `words` words. -/
def checkedSourceAt (words : Nat) (evs : List Event) (k : Nat) :
    Option (Except String (List PointerCasts.Access)) :=
  (evs[k]?).map (checkedSignalEvent words)

set_option maxRecDepth 32000 in
set_option maxHeartbeats 6000000 in
/-- **N1 source connection (`model counterexample` (1b); verbatim `SourceCases` bodies against hand-bound `hostSignalAllocWords = 1`)**: directly on the pinned K3
(`all_gather_push_1d_kernel`) and K4 (`all_gather_push_2d_kernel`) bodies:
1. At minimal `WORLD_SIZE = 2`: PE 1's sender CTA (`pid = 0`) and PE 0's waiting
   lane 1 both access `flag[1]` (`offset = 1 = hostSignalAllocWords`), failing
   `checkedSignalEvent 1` with `"pointer view: access outside allocation"` and
   passing `checkedSignalEvent 2`.
2. At `WORLD_SIZE = 4` (`NNODES = 2`, matching the signed `K3Grid`/`K4Grid`
   geometry): PE 1 accesses `flag[1]` (`"pointer view: access outside allocation"`
   at 1 word), PE 2 and K4's intra-node relay CTA (`rank = 0, pid = 3`, both
   thread-0 wait and blocking put) access `flag[2]` (`"pointer view: pointer
   outside allocation"` at 1 word), and all pass `checkedSignalEvent 4`. -/
theorem t03_source_host_signal_oob :
    -- 1. Minimal WORLD_SIZE = 2 (both K3 and K4): offset 1 fails 1-word host alloc, passes 2-word alloc.
    (∀ k4 : Bool,
      (∃ evs, sourceCtaEvents k4 2 2 (if k4 then 1024 else 128) 1 0 = some evs ∧
        checkedSourceAt hostSignalAllocWords evs 0 =
          some (.error "pointer view: access outside allocation") ∧
        (checkedSourceAt 2 evs 0).map Except.isOk = some Bool.true) ∧
      (∃ evs, sourceLaneEvents k4 2 2 (if k4 then 1024 else 128) 0 1 = some evs ∧
        checkedSourceAt hostSignalAllocWords evs 1 =
          some (.error "pointer view: access outside allocation") ∧
        (checkedSourceAt 2 evs 1).map Except.isOk = some Bool.true)) ∧
    -- 2. WORLD_SIZE = 4, NNODES = 2 (both K3 and K4): offset 2 fails pointer arithmetic at 1 word, passes 4 words.
    (∀ k4 : Bool,
      (∃ evs, sourceCtaEvents k4 2 4 (if k4 then 1024 else 128) 2 0 = some evs ∧
        checkedSourceAt hostSignalAllocWords evs 0 =
          some (.error "pointer view: pointer outside allocation") ∧
        (checkedSourceAt 4 evs 0).map Except.isOk = some Bool.true) ∧
      (∃ evs, sourceLaneEvents k4 2 4 (if k4 then 1024 else 128) 0 2 = some evs ∧
        checkedSourceAt hostSignalAllocWords evs 1 =
          some (.error "pointer view: pointer outside allocation") ∧
        (checkedSourceAt 4 evs 1).map Except.isOk = some Bool.true)) ∧
    -- 3. K4 intra-node relay CTA (rank 0, pid 3, WORLD_SIZE = 4): both thread-0 wait and relay put on flag[2] fail 1 word, pass 4 words.
    (∃ evs, sourceCtaEvents Bool.true 2 4 1024 0 3 = some evs ∧
      checkedSourceAt hostSignalAllocWords evs 0 =
        some (.error "pointer view: pointer outside allocation") ∧
      checkedSourceAt hostSignalAllocWords evs 3 =
        some (.error "pointer view: pointer outside allocation") ∧
      (checkedSourceAt 4 evs 0).map Except.isOk = some Bool.true ∧
      (checkedSourceAt 4 evs 3).map Except.isOk = some Bool.true) := by
  refine ⟨?_, ?_, ?_⟩
  · intro k4; cases k4
    · exact ⟨⟨_, by rfl', rfl, rfl⟩, ⟨_, by rfl', rfl, rfl⟩⟩
    · exact ⟨⟨_, by rfl', rfl, rfl⟩, ⟨_, by rfl', rfl, rfl⟩⟩
  · intro k4; cases k4
    · exact ⟨⟨_, by rfl', rfl, rfl⟩, ⟨_, by rfl', rfl, rfl⟩⟩
    · exact ⟨⟨_, by rfl', rfl, rfl⟩, ⟨_, by rfl', rfl, rfl⟩⟩
  · exact ⟨_, by rfl', rfl, rfl, rfl, rfl⟩

/-! ### 1b. Class 1b launch-level OOB for every `WORLD_SIZE ≥ 2` (`RoundOrder.Grid.launch`) -/

private theorem rank_symm {n l : Nat} (k : Nat) (hk : k < n * l) :
    rank (finProdFinEquiv.symm ⟨k, hk⟩ : PE n l) = k := by
  unfold rank
  rw [Equiv.apply_symm_apply]

private theorem word_region_ne_dummy {n l rounds : Nat} (q : Fin rounds) (p : Pair n l) :
    (word q p).region ≠ "__payload__" := by
  unfold word bankName
  split_ifs <;> simp

private theorem count_lt_u64 {rounds : Nat} (q : Fin rounds) (hq : rounds ≤ 1000) :
    count q < 2 ^ 64 := by
  unfold count
  have := q.isLt
  omega

/-- **N1 (Class 1b, parametric `RoundOrder.Grid.launch` for EVERY `WORLD_SIZE ≥ 2`)**:
for every geometry `n * l ≥ 2`, `n * l ≤ threads`, kernel `k4 ∈ {false, true}`,
width, reach, cell writer `w`, and EVERY complete run of the single-round T03
grid launch `RoundOrder.Grid.launch n l 1 k4 width threads reach w`:
1. There exists a peer pair `p` with `rank (src p) = 1` (so the OOB set is
   always non-empty for `WORLD_SIZE ≥ 2`), and for EVERY peer pair `p` with
   `1 ≤ rank (src p)`:
   - the sender CTA emits `.initiate (packet k4 width 0 p)` at some history index
     `idxSend` that fails `checkedSignalEvent hostSignalAllocWords` (`1` word;
     specifically `"pointer view: access outside allocation"` when `rank (src p) = 1`
     and `"pointer view: pointer outside allocation"` when `2 ≤ rank (src p)`)
     and passes `checkedSignalEvent (n * l)`;
   - the receiver waiting lane emits `pollEv 0 p` at some history index `idxWait`
     that fails `checkedSignalEvent hostSignalAllocWords` and passes
     `checkedSignalEvent (n * l)`.
2. **Positive contrast**: under the repaired `WORLD_SIZE`-word allocation
   (`checkedSignalEvent (n * l)`), EVERY `.initiate` and every peer `pollEv`
   emitted by any actor in `f.history` passes (`isOk = true`). -/
theorem t03_grid_host_signal_oob {n l width threads : Nat} (hW : 2 ≤ n * l)
    (cover : n * l ≤ threads) (k4 : Bool) (reach : ShmemReach) (w : CellWrites)
    (m : DistState) {cs : Schedule} {f : Config Nat}
    (run : Run (launch n l 1 k4 width threads reach w)
      ((launch n l 1 k4 width threads reach w).initial m) cs f)
    (done_ : Complete f) :
    (∃ p : Pair n l, rank (src p) = 1) ∧
    (∀ p : Pair n l, 1 ≤ rank (src p) →
      ∃ idxSend idxWait : Nat,
        f.history[idxSend]? = some (.issued (sender k4 (0 : Fin 1) p)
          ⟨sender k4 (0 : Fin 1) p, .initiate (packet k4 width (0 : Fin 1) p), .noValue⟩) ∧
        f.history[idxWait]? = some (.issued (lane (0 : Fin 1) (dst p) (rank (src p)))
          ⟨lane (0 : Fin 1) (dst p) (rank (src p)), pollEv (0 : Fin 1) p, .noValue⟩) ∧
        (checkedSignalEvent hostSignalAllocWords (.initiate (packet k4 width (0 : Fin 1) p))).isOk = Bool.false ∧
        (checkedSignalEvent hostSignalAllocWords (pollEv (0 : Fin 1) p)).isOk = Bool.false ∧
        (rank (src p) = 1 →
          checkedSignalEvent hostSignalAllocWords (.initiate (packet k4 width (0 : Fin 1) p)) =
            .error "pointer view: access outside allocation" ∧
          checkedSignalEvent hostSignalAllocWords (pollEv (0 : Fin 1) p) =
            .error "pointer view: access outside allocation") ∧
        (2 ≤ rank (src p) →
          checkedSignalEvent hostSignalAllocWords (.initiate (packet k4 width (0 : Fin 1) p)) =
            .error "pointer view: pointer outside allocation" ∧
          checkedSignalEvent hostSignalAllocWords (pollEv (0 : Fin 1) p) =
            .error "pointer view: pointer outside allocation") ∧
        (checkedSignalEvent (n * l) (.initiate (packet k4 width (0 : Fin 1) p))).isOk = Bool.true ∧
        (checkedSignalEvent (n * l) (pollEv (0 : Fin 1) p)).isOk = Bool.true) ∧
    (∀ idx : Nat, ∀ a : Agent, ∀ em : Emission,
      f.history[idx]? = some (.issued a em) →
      ((∃ tr, em.event = .initiate tr) ∨
        (∃ (q : Fin 1) (p : Pair n l), em.event = pollEv q p)) →
      (checkedSignalEvent (n * l) em.event).isOk = Bool.true) := by
  have finished (i : Role n l 1 threads) :
      actual (actor k4 i) f.history = emits k4 width i := by
    rcases actual_cursor run i with ⟨_, hist⟩ | ⟨_, _, _, pos | ⟨_, _, pos⟩⟩
    · exact hist
    all_goals rw [done_.1 _] at pos; cases pos
  refine ⟨?_, ?_, ?_⟩
  · let r0 : PE n l := finProdFinEquiv.symm ⟨0, by omega⟩
    let r1 : PE n l := finProdFinEquiv.symm ⟨1, by omega⟩
    have hne : r1 ≠ r0 := fun heq => by
      have h : rank r1 = rank r0 := congrArg rank heq
      rw [rank_symm 1 _, rank_symm 0 _] at h
      omega
    exact ⟨⟨(r1, r0), hne⟩, rank_symm 1 _⟩
  · intro p hr1
    have hsendMem : ⟨sender k4 (0 : Fin 1) p, .initiate (packet k4 width (0 : Fin 1) p), .noValue⟩ ∈
        actual (sender k4 (0 : Fin 1) p) f.history := by
      have h := finished (.put 0 p)
      change actual (sender k4 (0 : Fin 1) p) f.history = _ at h
      rw [h]; simp [emits]
    obtain ⟨idxSend, hiSend, hgetSend⟩ := List.mem_iff_getElem.mp (actual_mem_iff.mp hsendMem)
    let t : Fin threads := ⟨rank (src p), lt_of_lt_of_le (rank_lt _) cover⟩
    have hwaitMem : ⟨lane (0 : Fin 1) (dst p) (rank (src p)), pollEv (0 : Fin 1) p, .noValue⟩ ∈
        actual (lane (0 : Fin 1) (dst p) (rank (src p))) f.history := by
      have h := finished (.poll 0 (dst p) t)
      change actual (lane (0 : Fin 1) (dst p) (rank (src p))) f.history = _ at h
      rw [h]; simp [emits, t, lanePoll_of_pair]
    obtain ⟨idxWait, hiWait, hgetWait⟩ := List.mem_iff_getElem.mp (actual_mem_iff.mp hwaitMem)
    have hcomp : (packet k4 width 0 p).completion =
        some ⟨.word (word 0 p), .set, count (0 : Fin 1), .shmem .release⟩ := rfl
    have hspace : (word (0 : Fin 1) p).space = .global (rank (dst p)) := rfl
    have hreg : (word (0 : Fin 1) p).region ≠ "__payload__" := word_region_ne_dummy 0 p
    have hoffLt : (word (0 : Fin 1) p).offset < n * l := rank_lt (src p)
    have hcnt : count (0 : Fin 1) < 2 ^ 64 := count_lt_u64 0 (by decide)
    refine ⟨idxSend, idxWait,
      by rw [List.getElem?_eq_getElem hiSend, hgetSend],
      by rw [List.getElem?_eq_getElem hiWait, hgetWait],
      checkedSignalEvent_put_oob hostSignalAllocWords _ _ _ _ _ _ hcomp hspace hreg hr1,
      checkedSignalEvent_wait_oob hostSignalAllocWords _ _ _ _ hr1,
      fun heq =>
        ⟨checkedSignalEvent_put_oob_exact hostSignalAllocWords _ _ _ _ _ _ hcomp hspace hreg heq,
         checkedSignalEvent_wait_oob_exact hostSignalAllocWords _ _ _ _ heq⟩,
      fun hge2 =>
        ⟨checkedSignalEvent_put_oob_gt hostSignalAllocWords _ _ _ _ _ _ hcomp hspace hreg (by dsimp [hostSignalAllocWords, word]; omega),
         checkedSignalEvent_wait_oob_gt hostSignalAllocWords _ _ _ _ (by dsimp [hostSignalAllocWords, word]; omega)⟩,
      checkedSignalEvent_put_ok (n * l) _ _ _ _ _ _ hcomp hspace hreg hoffLt hcnt,
      by rw [pollEv, checkedSignalEvent_wait_ok (n * l) _ _ _ _ hoffLt hcnt]; rfl⟩
  · intro idx a em hidx hkind
    have hmem : Occurrence.issued a em ∈ f.history := List.mem_of_getElem? hidx
    obtain ⟨i, _, hin⟩ := role_of_issued run hmem
    rcases hkind with ⟨tr, htr⟩ | ⟨q, p, hpoll⟩
    · obtain ⟨q, p, _, _, rfl⟩ := emits_contains_packet hin htr
      rw [htr]
      exact checkedSignalEvent_put_ok (n * l) _ (word q p) .set (count q) (.shmem .release)
        (rank (dst p)) rfl rfl (word_region_ne_dummy q p) (rank_lt (src p))
        (count_lt_u64 q (by decide))
    · rw [hpoll, pollEv,
        checkedSignalEvent_wait_ok (n * l) _ _ _ _ (rank_lt (src p)) (count_lt_u64 q (by decide))]
      rfl

/-- Concrete non-vacuous completing-run witness for `t03_grid_host_signal_oob`
at `WORLD_SIZE = 2` (and any `2 ≤ n * l ≤ threads`, `MarkerZero 1 m`, `Fresh 1 m`):
a race-free complete run exists (`grid_completes`) and hits the host `(1,)` OOB
signal accesses for both K3 (`k4 = false`) and K4 (`k4 = true`). -/
theorem t03_grid_host_signal_oob_witness {n l width threads : Nat} (hW : 2 ≤ n * l)
    (cover : n * l ≤ threads) (k4 : Bool) (reach : ShmemReach) (w : CellWrites)
    (m : DistState) (zero : MarkerZero (n := n) (l := l) 1 m)
    (fresh : Fresh (n := n) (l := l) 1 m) :
    ∃ cs f,
      Run (launch n l 1 k4 width threads reach w)
        ((launch n l 1 k4 width threads reach w).initial m) cs f ∧
      Complete f ∧
      ¬ DataRace (launch n l 1 k4 width threads reach w) f.history ∧
      ∃ p : Pair n l, rank (src p) = 1 ∧
        ∃ idxSend idxWait : Nat,
          f.history[idxSend]? = some (.issued (sender k4 (0 : Fin 1) p)
            ⟨sender k4 (0 : Fin 1) p, .initiate (packet k4 width (0 : Fin 1) p), .noValue⟩) ∧
          f.history[idxWait]? = some (.issued (lane (0 : Fin 1) (dst p) 1)
            ⟨lane (0 : Fin 1) (dst p) 1, pollEv (0 : Fin 1) p, .noValue⟩) ∧
          checkedSignalEvent hostSignalAllocWords (.initiate (packet k4 width (0 : Fin 1) p)) =
            .error "pointer view: access outside allocation" ∧
          checkedSignalEvent hostSignalAllocWords (pollEv (0 : Fin 1) p) =
            .error "pointer view: access outside allocation" ∧
          (checkedSignalEvent (n * l) (.initiate (packet k4 width (0 : Fin 1) p))).isOk = Bool.true ∧
          (checkedSignalEvent (n * l) (pollEv (0 : Fin 1) p)).isOk = Bool.true := by
  obtain ⟨cs, f, run, done_, hnr⟩ :=
    grid_completes (n := n) (l := l) (rounds := 1) (threads := threads) (width := width)
      (k4 := k4) (reach := reach) (w := w) (by decide) cover zero fresh
  obtain ⟨⟨p, hp1⟩, hoob, _⟩ := t03_grid_host_signal_oob hW cover k4 reach w m run done_
  obtain ⟨iS, iW, hS, hW', _, _, hex, _, hokS, hokW⟩ := hoob p (by omega)
  obtain ⟨hexS, hexW⟩ := hex hp1
  rw [hp1] at hW'
  exact ⟨cs, f, run, done_, hnr, p, hp1, iS, iW, hS, hW', hexS, hexW, hokS, hokW⟩

/-! ### 1c. Class 1b OOB on the signed 4-rank `K3Grid.k3Launch` and `K4Grid.k4Launch` -/

/-- **N1 on the signed 4-rank K3 launch (`K3Grid.k3Launch`, class 1b)**:
on EVERY complete run of `k3Launch numThreads reach w` (`4 ≤ numThreads`) from
`InitK3 init` and `Inputs x init`, every non-zero peer `src ∈ {1, 2, 3}` (`src ≠ dst`)
executes a waiting-lane `k3Poll dst src` (at `signalAt dst src`) and a sender
`k3Put src dst` delivery whose signal write and wait fail `checkedSignalEvent 1`
(the pinned host's `(1,)` buffer at `T03:277`) and pass `checkedSignalEvent 4`
(the repaired `(WORLD_SIZE,)` buffer); furthermore, `k3_completes` witnesses that
such complete runs exist. -/
theorem k3_host_signal_oob (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : K3Grid.InitK3 init)
    (x : Fin 4 → Fin 2 → Byte) (inputs : Inputs x init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (K3Grid.k3Launch numThreads reach w)
      ((K3Grid.k3Launch numThreads reach w).initial init) sched f)
    (done_ : Complete f) :
    (∀ (dst src : Fin 4), src ≠ dst → 1 ≤ src.val →
      ∃ iDeliv iPoll start : Nat,
        f.history[iDeliv]? = some (.delivered (K3Grid.senderCta src dst) (K3Grid.k3Put src dst) start) ∧
        f.history[iPoll]? = some (.issued (K3Grid.waitLane dst src.val)
          ⟨K3Grid.waitLane dst src.val, K3Grid.k3Poll dst src, .noValue⟩) ∧
        (checkedSignalEvent hostSignalAllocWords (.initiate (K3Grid.k3Put src dst))).isOk = Bool.false ∧
        (checkedSignalEvent hostSignalAllocWords (K3Grid.k3Poll dst src)).isOk = Bool.false ∧
        (checkedSignalEvent 4 (.initiate (K3Grid.k3Put src dst))).isOk = Bool.true ∧
        (checkedSignalEvent 4 (K3Grid.k3Poll dst src)).isOk = Bool.true) ∧
    (∀ (dst src : Fin 4), src ≠ dst →
      (checkedSignalEvent 4 (.initiate (K3Grid.k3Put src dst))).isOk = Bool.true ∧
      (checkedSignalEvent 4 (K3Grid.k3Poll dst src)).isOk = Bool.true) := by
  have hhb := (K3Grid.k3_all_completed numThreads hT reach w init hinit x inputs run done_).2.2.2.2
  have hreg : ∀ (dst src : Fin 4), (signalAt dst src).region ≠ "__payload__" := fun _ _ => by
    simp [signalAt]
  constructor
  · intro dst src hne hge1
    obtain ⟨iD, iP, _, _, st, _, _, _, hD, hP, _, _, _⟩ := hhb dst src hne
    refine ⟨iD, iP, st, hD, hP,
      checkedSignalEvent_put_oob hostSignalAllocWords _ _ _ _ _ _ rfl rfl (hreg dst src) hge1,
      checkedSignalEvent_wait_oob hostSignalAllocWords _ _ _ _ hge1,
      checkedSignalEvent_put_ok 4 _ _ _ _ _ _ rfl rfl (hreg dst src) src.isLt (by decide),
      by rw [K3Grid.k3Poll, checkedSignalEvent_wait_ok 4 _ _ _ _ src.isLt (by decide)]; rfl⟩
  · intro dst src _
    exact ⟨checkedSignalEvent_put_ok 4 _ _ _ _ _ _ rfl rfl (hreg dst src) src.isLt (by decide),
      by rw [K3Grid.k3Poll, checkedSignalEvent_wait_ok 4 _ _ _ _ src.isLt (by decide)]; rfl⟩

/-- **N1 on the signed 4-rank K4 launch (`K4Grid.k4Launch`, class 1b)**:
on EVERY complete run of `k4Launch numThreads reach w` (`4 ≤ numThreads`) from
`InitK4 init` and `Inputs x init`, every non-zero peer `src ∈ {1, 2, 3}` (`src ≠ dst`)
executes both an issued sender `.initiate job.transfer` and a waiting-lane
`k4Poll dst src` whose signal accesses fail `checkedSignalEvent 1` and pass
`checkedSignalEvent 4`, AND every relay CTA `r` forwarding `otherNode r ∈ {2, 3}`
(`r ∈ {0, 1}`) executes both its thread-0 `k4Poll` and its `k4RelayPut` at
offsets `≥ 2` (`"pointer view: pointer outside allocation"` at 1 word, `.ok` at
4 words); furthermore, `k4_completes` witnesses non-vacuity. -/
theorem k4_host_signal_oob (numThreads : Nat) (hT : 4 ≤ numThreads)
    (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (hinit : K4Grid.InitK4 init)
    (x : Fin 4 → Fin 2 → Byte) (inputs : Inputs x init)
    {sched : Schedule} {f : Config Nat}
    (run : Run (K4Grid.k4Launch numThreads reach w)
      ((K4Grid.k4Launch numThreads reach w).initial init) sched f)
    (done_ : Complete f) :
    (∀ (dst src : Fin 4), src ≠ dst → 1 ≤ src.val →
      let job := K4Grid.jobOfPair dst src
      ∃ iInit iPoll : Nat,
        f.history[iInit]? = some (.issued job.owner ⟨job.owner, .initiate job.transfer, .noValue⟩) ∧
        f.history[iPoll]? = some (.issued (K4Grid.waitLane dst src.val)
          ⟨K4Grid.waitLane dst src.val, K4Grid.k4Poll dst src, .noValue⟩) ∧
        (checkedSignalEvent hostSignalAllocWords (.initiate job.transfer)).isOk = Bool.false ∧
        (checkedSignalEvent hostSignalAllocWords (K4Grid.k4Poll dst src)).isOk = Bool.false ∧
        (checkedSignalEvent 4 (.initiate job.transfer)).isOk = Bool.true ∧
        (checkedSignalEvent 4 (K4Grid.k4Poll dst src)).isOk = Bool.true) ∧
    (∀ r : Fin 4, 2 ≤ (K4Grid.otherNode r).val →
      ∃ iRelayWait iRelayInit : Nat,
        f.history[iRelayWait]? = some (.issued (K4Grid.relayCta r)
          ⟨K4Grid.relayThread0 r, K4Grid.k4Poll r (K4Grid.otherNode r), .noValue⟩) ∧
        f.history[iRelayInit]? = some (.issued (K4Grid.relayCta r)
          ⟨K4Grid.relayCta r, .initiate (K4Grid.k4RelayPut r), .noValue⟩) ∧
        checkedSignalEvent hostSignalAllocWords (K4Grid.k4Poll r (K4Grid.otherNode r)) =
          .error "pointer view: pointer outside allocation" ∧
        checkedSignalEvent hostSignalAllocWords (.initiate (K4Grid.k4RelayPut r)) =
          .error "pointer view: pointer outside allocation" ∧
        (checkedSignalEvent 4 (K4Grid.k4Poll r (K4Grid.otherNode r))).isOk = Bool.true ∧
        (checkedSignalEvent 4 (.initiate (K4Grid.k4RelayPut r))).isOk = Bool.true) := by
  have hhb := (K4Grid.k4_all_completed numThreads hT reach w init hinit x inputs run done_).2.2.2.2.2
  have hreg : ∀ (d s : Fin 4), (signalAt d s).region ≠ "__payload__" := fun _ _ => by
    simp [signalAt]
  constructor
  · intro dst src hne hge1
    obtain ⟨iI, _, iP, _, _, _, _, _, _, hI, _, hP, _, _, _⟩ := hhb.1 dst src hne
    have hcomp : (K4Grid.jobOfPair dst src).transfer.completion =
        some ⟨.word (signalAt dst src), .set, 11, .shmem .release⟩ := by
      fin_cases dst <;> fin_cases src <;> first | exact (hne rfl).elim | rfl
    refine ⟨iI, iP, hI, hP,
      checkedSignalEvent_put_oob hostSignalAllocWords _ _ _ _ _ _ hcomp rfl (hreg dst src) hge1,
      checkedSignalEvent_wait_oob hostSignalAllocWords _ _ _ _ hge1,
      checkedSignalEvent_put_ok 4 _ _ _ _ _ _ hcomp rfl (hreg dst src) src.isLt (by decide),
      by rw [K4Grid.k4Poll, checkedSignalEvent_wait_ok 4 _ _ _ _ src.isLt (by decide)]; rfl⟩
  · intro r hge2
    obtain ⟨_, _, iRW, _, _, iRI, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hRW, _, _, hRI, _, _, _, _, _⟩ :=
      hhb.2 r
    refine ⟨iRW, iRI, hRW, hRI,
      checkedSignalEvent_wait_oob_gt hostSignalAllocWords _ _ _ _ (by dsimp [hostSignalAllocWords, signalAt]; omega),
      checkedSignalEvent_put_oob_gt hostSignalAllocWords _ _ _ _ _ _ rfl rfl
        (hreg (K4Grid.intraPeer r) (K4Grid.otherNode r)) (by dsimp [hostSignalAllocWords, signalAt]; omega),
      by rw [K4Grid.k4Poll, checkedSignalEvent_wait_ok 4 _ _ _ _ (K4Grid.otherNode r).isLt (by decide)]; rfl,
      checkedSignalEvent_put_ok 4 _ _ _ _ _ _ rfl rfl
        (hreg (K4Grid.intraPeer r) (K4Grid.otherNode r)) (K4Grid.otherNode r).isLt (by decide)⟩

/-! ## 2. N5 — Under-threaded waiting CTA (`WORLD_SIZE > threads`, `T03:69,149`) -/

/-! ### 2a. Source connection: verbatim `SourceCases` events at `WORLD_SIZE = 3, threads = 2` -/

set_option maxRecDepth 32000 in
set_option maxHeartbeats 6000000 in
/-- **N5 source connection (`model counterexample` (1b); verbatim `SourceCases` bodies at `WORLD_SIZE = 3, threads = 2`)**:
for both K3 (`all_gather_push_1d_kernel`, `nodes = 1, world = 3`) and K4
(`all_gather_push_2d_kernel`, `nodes = 3, world = 3`), with `threads = 2 < 3`:
- PE 0's lane 0 emits `[threadEntry, threadExit]` (no peer wait);
- PE 0's lane 1 emits `[threadEntry, wait flag[1], threadExit]` (polls PE 1 only);
- NO lane in PE 0's 2-thread CTA polls `flag[2]`;
- yet PE 2's sender CTA (`pid = 0`) emits a real `putmem_signal` writing PE 0's
  `buf[4..5]` and `flag[2]`. -/
theorem t03_source_underthreaded_pe0 :
    let cta0 : Cta := ⟨0, [0]⟩
    ∀ k4 : Bool,
      let nodes := if k4 then 3 else 1
      sourceLaneEvents k4 nodes 3 2 0 0 =
        some [threadEntry perCta cta0 1, threadExit perCta cta0] ∧
      sourceLaneEvents k4 nodes 3 2 0 1 =
        some [threadEntry perCta cta0 1,
          .wait (.word (signalAt 0 1)) .eq 11 (.shmem .acquire),
          threadExit perCta cta0] ∧
      sourceCtaEvents k4 nodes 3 2 2 0 =
        some [.initiate ⟨[byteAt 2 4, byteAt 2 5], [byteAt 0 4, byteAt 0 5], k4,
          some ⟨.word (signalAt 0 2), .set, 11, .shmem .release⟩⟩] := by
  intro cta0 k4
  cases k4 <;> exact ⟨by rfl', by rfl', by rfl'⟩

/-! ### 2b. Step-execution helpers for `RoundOrder.Grid.launch` -/

private theorem grid_step_seg {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {c : Config Nat} {a : Agent} {pc : Nat}
    (atPC : c.pc a = some (.ready pc)) :
    step (launch n l rounds k4 width threads reach w) c (.agent a)
      { c with
        history := c.history ++ [.segment a ∅ ∅]
        pc := Function.update c.pc a
          (((launch n l rounds k4 width threads reach w).program a).next pc c.mem).cursor } := by
  exact step.segment atPC rfl rfl (by simp [launch]) rfl

private theorem grid_step_fire_single {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {c : Config Nat} {a : Agent}
    {em : Emission} {k : List (Option MemCell) → Nat}
    (atPC : c.pc a = some (.waiting em [] k))
    (hact : em.actor = a)
    (hacc : em.event.AccessibleBy (launch n l rounds k4 width threads reach w).symm a)
    (hfree : ∀ kind p mode, (kind, p, mode) ∈ em.event.accesses → ¬ InFlight c.trace p)
    (hpend : c.pending = [])
    {mem' pend' rv}
    (hfire : Fire (launch n l rounds k4 width threads reach w) c.toMachine em mem' pend' rv) :
    step (launch n l rounds k4 width threads reach w) c (.agent a)
      { mem := mem'
        history := c.history ++ [.issued a em]
        pending := pend'
        pc := Function.update c.pc a (some (.ready (k [rv]))) } := by
  have hwithin : ∀ x ∈ em :: [], x.actor.within a := by
    intro x hx; simp at hx; subst x; rw [hact]; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]
  have hnf : ¬ PendingFence c.toMachine em := by
    rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho)
  have hfg : FireGroup (launch n l rounds k4 width threads reach w) a c.toMachine [em]
      ⟨mem', c.history ++ [.issued a em], pend'⟩ [rv] :=
    FireGroup.cons (by rw [hact]; exact hacc) hfree hnf hfire (FireGroup.nil _)
  exact step.fire atPC hwithin hfg

private theorem grid_not_inFlight_of_pending_nil {n l rounds threads width : Nat}
    {k4 : Bool} {reach : ShmemReach} {w : CellWrites} {m : DistState} {cs : Schedule}
    {c : Config Nat}
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs c)
    (hpend : c.pending = []) (p : Addr) : ¬ InFlight c.trace p := by
  intro hinf
  obtain ⟨tr, hpos, _⟩ := hinf
  rw [Transfer.pending, packet_balance run, hpend] at hpos
  simp at hpos

/-- Advance a single actor `a = actor k4 i` through one emission step (`segment` + `fire`),
assuming `c.pending = []` and `Fire` holds. -/
private theorem grid_do_emit {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState} {cs : Schedule}
    {c : Config Nat} (i : Role n l rounds threads) {pc : Nat} {em : Emission}
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs c)
    (atPC : c.pc (actor k4 i) = some (.ready pc))
    (hget : (emits k4 width i)[pc]? = some em)
    (hact : em.actor = actor k4 i)
    (hacc : em.event.AccessibleBy (launch n l rounds k4 width threads reach w).symm (actor k4 i))
    (hpend : c.pending = [])
    {mem' pend' rv}
    (hfire : Fire (launch n l rounds k4 width threads reach w)
      { mem := c.mem, history := c.history ++ [.segment (actor k4 i) ∅ ∅], pending := [] }
      em mem' pend' rv) :
    let d : Config Nat :=
      { mem := mem'
        history := (c.history ++ [.segment (actor k4 i) ∅ ∅]) ++ [.issued (actor k4 i) em]
        pending := pend'
        pc := Function.update c.pc (actor k4 i) (some (.ready (pc + 1))) }
    Run (launch n l rounds k4 width threads reach w) c
      [.agent (actor k4 i), .agent (actor k4 i)] d := by
  let L := launch n l rounds k4 width threads reach w
  have hs1 := grid_step_seg (n := n) (l := l) (rounds := rounds) (threads := threads)
    (width := width) (k4 := k4) (reach := reach) (w := w) atPC
  have hnext : ((L.program (actor k4 i)).next pc c.mem).cursor =
      some (.waiting em [] (fun _ => pc + 1)) := by
    simp [L, launch, script_actor, hget, Next.cursor]
  let c1 : Config Nat :=
    { c with
      history := c.history ++ [.segment (actor k4 i) ∅ ∅]
      pc := Function.update c.pc (actor k4 i) (some (.waiting em [] (fun _ => pc + 1))) }
  have hs1' : step L c (.agent (actor k4 i)) c1 := by
    simpa [L, c1, hnext] using hs1
  have run1 : Run L (L.initial m) (cs ++ [.agent (actor k4 i)]) c1 := run_snoc run hs1'
  have hpend1 : c1.pending = [] := hpend
  have hs2 := grid_step_fire_single (n := n) (l := l) (rounds := rounds) (threads := threads)
    (width := width) (k4 := k4) (reach := reach) (w := w) (c := c1)
    (atPC := Function.update_self (actor k4 i) _ c.pc)
    (hact := hact) (hacc := hacc)
    (hfree := fun _ p _ _ => grid_not_inFlight_of_pending_nil run1 hpend1 p)
    (hpend := hpend1)
    (hfire := by simpa [c1, Config.toMachine, hpend] using hfire)
  have hupd : Function.update (Function.update c.pc (actor k4 i)
      (some (.waiting em [] (fun _ => pc + 1)))) (actor k4 i) (some (.ready (pc + 1))) =
      Function.update c.pc (actor k4 i) (some (.ready (pc + 1))) := by
    funext b
    by_cases hba : b = actor k4 i
    · subst b; simp
    · simp [Function.update_of_ne hba]
  have hs2' : step L c1 (.agent (actor k4 i))
      { mem := mem'
        history := (c.history ++ [.segment (actor k4 i) ∅ ∅]) ++ [.issued (actor k4 i) em]
        pending := pend'
        pc := Function.update c.pc (actor k4 i) (some (.ready (pc + 1))) } := by
    simpa [c1, hupd] using hs2
  exact .cons hs1' (.cons hs2' (.nil _))

/-- Finish an actor `a = actor k4 i` at `pc = (emits k4 width i).length` (`pc ↦ none`). -/
private theorem grid_do_finish {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {c : Config Nat}
    (i : Role n l rounds threads) {pc : Nat}
    (atPC : c.pc (actor k4 i) = some (.ready pc))
    (hend : (emits k4 width i)[pc]? = none) :
    step (launch n l rounds k4 width threads reach w) c (.agent (actor k4 i))
      { c with
        history := c.history ++ [.segment (actor k4 i) ∅ ∅]
        pc := Function.update c.pc (actor k4 i) none } := by
  have hs := grid_step_seg (n := n) (l := l) (rounds := rounds) (threads := threads)
    (width := width) (k4 := k4) (reach := reach) (w := w) atPC
  have hnext : (((launch n l rounds k4 width threads reach w).program (actor k4 i)).next pc c.mem).cursor =
      none := by
    simp [launch, script_actor, hend, Next.cursor]
  simpa [hnext] using hs

/-- Deliver a singleton pending transfer `[o]` with `.set` word completion `z` (`pending ↦ []`). -/
private theorem grid_do_deliver {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {c : Config Nat} {o : Outstanding} {z : Bump}
    {old : Nat}
    (hpend : c.pending = [o])
    (hcomp : o.transfer.completion = some z)
    (hset : z.op = .set)
    (hdisj : ∀ p, z.counter = .word p → p ∉ o.transfer.dst)
    (hacc : (Event.complete o.transfer).AccessibleBy
      (launch n l rounds k4 width threads reach w).symm o.owner) :
    step (launch n l rounds k4 width threads reach w) c (.delivery o.start)
      { mem := deliverMemory w c.toMachine o z old
        history := c.history ++ [.delivered o.owner o.transfer o.start]
        pending := []
        pc := c.pc } := by
  exact step.deliver (pre := []) (post := []) (o := o) (b := z) (old := old)
    (by simpa using hpend) hcomp (fun hadd => by rw [hset] at hadd; cases hadd)
    (by simp) hdisj hacc (by simp)

private theorem accessible_global_word {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} (a : Agent) (r : Nat) (reg : RegionName) (off : Nat) :
    AccessibleAt (launch n l rounds k4 width threads reach w).symm a ⟨.global r, reg, off⟩ :=
  ⟨trivial, Or.inr rfl⟩

private theorem initial_parent {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState} (q : Fin rounds) (r : PE n l) :
    ((launch n l rounds k4 width threads reach w).initial m).pc (parent q r) = some (.ready 0) := by
  have hact : parent q r = actor k4 (Role.wait (threads := threads) q r) := rfl
  rw [hact]
  simp [Launch.initial, launch]

private theorem initial_lane {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState}
    (q : Fin rounds) (r : PE n l) (t : Fin threads) :
    ((launch n l rounds k4 width threads reach w).initial m).pc (lane q r t.val) = some (.ready 0) := by
  have hact : lane q r t.val = actor k4 (Role.poll (threads := threads) q r t) := rfl
  rw [hact]
  simp [Launch.initial, launch]

private theorem initial_sender {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState} (q : Fin rounds) (p : Pair n l) :
    ((launch n l rounds k4 width threads reach w).initial m).pc (sender k4 q p) = some (.ready 0) := by
  have hact : sender k4 q p = actor k4 (Role.put (threads := threads) q p) := rfl
  rw [hact]
  simp [Launch.initial, launch]

/-- Helper: execute a direct (no-relay) sender CTA `.put q p` (with `src p = issuer k4 p`),
delivering its packet immediately and retiring the CTA. -/
private theorem grid_run_direct_put {n l rounds threads width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState} {cs : Schedule}
    {c : Config Nat} (q : Fin rounds) (p : Pair n l)
    (hdirect : src p = issuer k4 p)
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs c)
    (atPC : c.pc (sender k4 q p) = some (.ready 0))
    (hpend : c.pending = [])
    (hgate : ∀ hpos : 0 < q.val, ∃ v : Nat,
      (c.mem.cell (hostWord (rounds := rounds) ⟨q.val - 1, by have := q.isLt; omega⟩ (issuer k4 p))).readAs .nat = some v ∧
      n * l ≤ v)
    (hhostRead : ∃ oldH : Nat, (c.mem.cell (hostWord q (issuer k4 p))).readAs .nat = some oldH) :
    ∃ ds d,
      Run (launch n l rounds k4 width threads reach w) c ds d ∧
      d.pending = [] ∧
      d.pc = Function.update c.pc (sender k4 q p) none ∧
      d.mem.cell (word q p) = .of .nat (count q) ∧
      (∀ a, a ≠ word q p → a ≠ hostWord q (issuer k4 p) →
        a ∉ payload width q (dst p) (src p) → d.mem.cell a = c.mem.cell a) ∧
      (∀ oldH, (c.mem.cell (hostWord q (issuer k4 p))).readAs .nat = some oldH →
        d.mem.cell (hostWord q (issuer k4 p)) = .of .nat (oldH + 1)) ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), published k4 width q' p' d.history ↔
        published k4 width q' p' c.history ∨ (q' = q ∧ p' = p)) ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), polled q' p' d.history ↔ polled q' p' c.history) := by
  let L := launch n l rounds k4 width threads reach w
  have hrel : relay k4 q p = [] := by simp [relay, hdirect]
  have hnotInitAcc : ∀ (s : DistState),
      (Event.initiate (packet k4 width q p)).AccessibleBy L.symm (sender k4 q p) := by
    intro _ kind a mode hacc
    rw [Event.accesses] at hacc
    split at hacc
    · cases hacc
    · obtain ⟨_, hs, heq⟩ := List.mem_map.mp hacc
      cases heq
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp hs
      exact accessible_global_word _ _ _ _
  have hrelAcc : (release (sender k4 q p) q (issuer k4 p)).event.AccessibleBy L.symm (sender k4 q p) := by
    intro kind a mode hacc
    simp [release, Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩
    exact accessible_global_word _ _ _ _
  have hgateAcc : ∀ hpos : 0 < q.val,
      (Event.wait (.word (hostWord (rounds := rounds) ⟨q.val - 1, by omega⟩ (issuer k4 p)))
        .ge (n * l) (.atomic .gpu .acquire)).AccessibleBy L.symm (sender k4 q p) := by
    intro hpos kind a mode hacc
    simp [Event.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩
    exact accessible_global_word _ _ _ _
  -- Step 0 (optional gate when 0 < q.val)
  have hstepGate : ∃ ds0 c0 pc0,
      Run L c ds0 c0 ∧ c0.mem = c.mem ∧ c0.pending = [] ∧
      c0.pc = Function.update c.pc (sender k4 q p) (some (.ready pc0)) ∧
      (emits k4 width (Role.put (threads := threads) q p))[pc0]? =
        some ⟨sender k4 q p, .initiate (packet k4 width q p), .noValue⟩ ∧
      (emits k4 width (Role.put (threads := threads) q p))[pc0 + 1]? =
        some (release (sender k4 q p) q (issuer k4 p)) ∧
      (emits k4 width (Role.put (threads := threads) q p))[pc0 + 2]? = none ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), published k4 width q' p' c0.history ↔
        published k4 width q' p' c.history) ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), polled q' p' c0.history ↔ polled q' p' c.history) := by
    by_cases hpos : 0 < q.val
    · obtain ⟨v, hv, hge⟩ := hgate hpos
      have hg0 : (emits k4 width (Role.put (threads := threads) q p))[0]? =
          some ⟨sender k4 q p, .wait (.word (hostWord (rounds := rounds) ⟨q.val - 1, by have := q.isLt; omega⟩ (issuer k4 p)))
            .ge (n * l) (.atomic .gpu .acquire), .noValue⟩ := by
        simp [emits, gate, hpos, hrel]
      have hr0 := grid_do_emit (.put q p) run atPC hg0 rfl (hgateAcc hpos) hpend
        (Fire.wait _ _ _ _ _ v (by simpa [Machine.count?] using hv) hge)
      refine ⟨_, _, 1, hr0, rfl, rfl, rfl,
        by simp [emits, gate, hpos, hrel],
        by simp [emits, gate, hpos, hrel],
        by simp [emits, gate, hpos, hrel],
        fun _ _ => by simp [published],
        fun q' p' => ?_⟩
      simp [polled, actual, actor, sender, lane]
    · refine ⟨[], c, 0, .nil _, rfl, hpend, ?_,
        by simp [emits, gate, hpos, hrel],
        by simp [emits, gate, hpos, hrel],
        by simp [emits, gate, hpos, hrel],
        fun _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩
      funext b
      by_cases hba : b = sender k4 q p
      · subst b; simp [atPC]
      · simp [Function.update_of_ne hba]
  obtain ⟨ds0, c0, pc0, r0, hmem0, hpend0, hpc0, hgetInit, hgetRel, hgetEnd, hpub0, hpoll0⟩ :=
    hstepGate
  have run0 := link run r0
  -- Step 1: initiate packet
  have r1 := grid_do_emit (.put q p) run0 (by rw [hpc0]; exact Function.update_self _ _ _) hgetInit rfl (hnotInitAcc c0.mem) hpend0
    (Fire.initiate _ _ (packet_sizes k4 width q p))
  let c1 : Config Nat :=
    { mem := c0.mem
      history := (c0.history ++ [Occurrence.segment (sender k4 q p) ∅ ∅]) ++
        [Occurrence.issued (sender k4 q p) ⟨sender k4 q p, .initiate (packet k4 width q p), .noValue⟩]
      pending := [{ owner := sender k4 q p, transfer := packet k4 width q p,
                    values := if (packet k4 width q p).nbi then none
                              else some ((packet k4 width q p).src.map c0.mem.cell),
                    start := (c0.history ++ [Occurrence.segment (sender k4 q p) ∅ ∅]).length }]
      pc := Function.update c0.pc (sender k4 q p) (some (.ready (pc0 + 1))) }
  have r1' : Run L c0 _ c1 := r1
  -- Step 2: deliver packet
  have hcomp : (packet k4 width q p).completion = some (signal q p) := rfl
  have hdisj : ∀ a, (signal q p).counter = .word a → a ∉ (packet k4 width q p).dst := by
    intro a ha hm
    cases Counter.word.inj ha
    obtain ⟨i, _, heq⟩ := List.mem_map.mp hm
    exact word_ne_addr q q p width i (dst p) (src p) heq.symm
  have hcompAcc : (Event.complete (packet k4 width q p)).AccessibleBy L.symm (sender k4 q p) := by
    intro kind a mode hacc
    rcases completion_cases hacc with rfl | ⟨i, rfl | rfl⟩
    · exact accessible_global_word _ _ _ _
    · exact accessible_global_word _ _ _ _
    · exact accessible_global_word _ _ _ _
  have s2 := grid_do_deliver (n := n) (l := l) (rounds := rounds) (threads := threads)
    (width := width) (k4 := k4) (reach := reach) (w := w) (c := c1) (z := signal q p)
    (old := 0) rfl hcomp rfl hdisj hcompAcc
  let c2 : Config Nat :=
    { mem := deliverMemory w c1.toMachine
        { owner := sender k4 q p, transfer := packet k4 width q p,
          values := if (packet k4 width q p).nbi then none
                    else some ((packet k4 width q p).src.map c0.mem.cell),
          start := (c0.history ++ [Occurrence.segment (sender k4 q p) ∅ ∅]).length }
        (signal q p) 0
      history := c1.history ++ [Occurrence.delivered (sender k4 q p) (packet k4 width q p)
        (c0.history ++ [Occurrence.segment (sender k4 q p) ∅ ∅]).length]
      pending := []
      pc := c1.pc }
  have s2' : step L c1 _ c2 := s2
  have run2 := run_snoc (link run0 r1') s2'
  -- Memory facts after delivery
  have hdelivWord : c2.mem.cell (word q p) = .of .nat (count q) := by
    simp [c2, deliverMemory, bumpMem, signal, SignalOp.apply, CellWrites.read_same]
  have hdelivOther : ∀ a, a ≠ word q p → a ∉ payload width q (dst p) (src p) →
      c2.mem.cell a = c.mem.cell a := by
    intro a hneW hnotPay
    have hfold : ∀ (xs : List Addr) (vs : List MemCell) (s : DistState),
        a ∉ xs → ((xs.zip vs).foldl (fun acc (p, v) => w.put acc p v) s).cell a = s.cell a := by
      intro xs
      induction xs with
      | nil => intro vs s _; simp
      | cons x xs ih =>
        intro vs s hna
        cases vs with
        | nil => simp
        | cons v vs =>
          simp only [List.zip_cons_cons, List.foldl_cons]
          rw [ih vs _ (fun hm => hna (.tail _ hm))]
          exact w.read_other _ _ _ _ (fun heq => hna (heq ▸ .head _))
    change (deliverMemory w c1.toMachine _ (signal q p) 0).cell a = c.mem.cell a
    simp only [deliverMemory, bumpMem, signal, packet]
    rw [w.read_other _ _ _ _ hneW, hfold _ _ _ hnotPay]
    exact hmem0 ▸ rfl
  have hhostNeW : hostWord q (issuer k4 p) ≠ word q p := by
    intro heq
    have h := congrArg (fun x : Addr => x.region.name) heq
    simp [hostWord, word, bankName] at h
    split_ifs at h <;> contradiction
  have hhostNotPay : hostWord q (issuer k4 p) ∉ payload width q (dst p) (src p) := by
    intro hm
    obtain ⟨_, _, heq⟩ := List.mem_map.mp hm
    have h := congrArg (fun x : Addr => x.region.name) heq
    simp [hostWord, addr, bankName] at h
    split_ifs at h <;> contradiction
  have hhostC2 : c2.mem.cell (hostWord q (issuer k4 p)) = c.mem.cell (hostWord q (issuer k4 p)) :=
    hdelivOther _ hhostNeW hhostNotPay
  -- Step 3: release hostWord
  obtain ⟨oldH, holdH⟩ := hhostRead
  have r3 := grid_do_emit (.put q p) run2 (by exact Function.update_self _ _ _) hgetRel rfl hrelAcc rfl
    (Fire.bump _ _ oldH (fun _ => by rw [Machine.count?, hhostC2]; exact holdH))
  let c3 : Config Nat :=
    { mem := bumpMem w c2.mem ⟨.word (hostWord q (issuer k4 p)), .add, 1, .atomic .gpu .release⟩ oldH
      history := (c2.history ++ [Occurrence.segment (sender k4 q p) ∅ ∅]) ++
        [Occurrence.issued (sender k4 q p) (release (sender k4 q p) q (issuer k4 p))]
      pending := []
      pc := Function.update c2.pc (sender k4 q p) (some (.ready (pc0 + 2))) }
  have r3' : Run L c2 _ c3 := r3
  -- Step 4: finish CTA
  have s4 := grid_do_finish (n := n) (l := l) (rounds := rounds) (threads := threads)
    (width := width) (k4 := k4) (reach := reach) (w := w) (.put q p) (c := c3)
    (by exact Function.update_self _ _ _) hgetEnd
  let c4 : Config Nat := { c3 with
    history := c3.history ++ [Occurrence.segment (sender k4 q p) ∅ ∅]
    pc := Function.update c3.pc (sender k4 q p) none }
  have hrunAll : Run L c _ c4 :=
    link (link (link (link r0 r1') (.cons s2' (.nil _))) r3') (.cons s4 (.nil _))
  have hpc4 : c4.pc = Function.update c.pc (sender k4 q p) none := by
    funext b
    by_cases hba : b = sender k4 q p
    · subst b; simp [c4]
    · simp [c4, c3, c2, c1, hpc0, Function.update_of_ne hba]
  refine ⟨_, c4, hrunAll, rfl, hpc4, ?_, ?_, ?_, ?_, ?_⟩
  · change (bumpMem w c2.mem _ oldH).cell (word q p) = .of .nat (count q)
    simp only [bumpMem]
    rw [w.read_other _ _ _ _ hhostNeW.symm]
    exact hdelivWord
  · intro a hneW hneH hnotPay
    change (bumpMem w c2.mem _ oldH).cell a = c.mem.cell a
    simp only [bumpMem]
    rw [w.read_other _ _ _ _ hneH]
    exact hdelivOther a hneW hnotPay
  · intro oldH' holdH'
    have heq : oldH = oldH' := Option.some.inj (holdH.symm.trans holdH')
    subst heq
    change (bumpMem w c2.mem _ oldH).cell (hostWord q (issuer k4 p)) = .of .nat (oldH + 1)
    simp [bumpMem, SignalOp.apply, CellWrites.read_same]
  · intro q' p'
    constructor
    · rintro ⟨st, hmem⟩
      simp only [c4, c3, c2, c1, List.mem_append, List.mem_singleton] at hmem
      rcases hmem with ((((((h0 | h) | h) | h) | h) | h) | h)
      · exact Or.inl ((hpub0 q' p').mp ⟨st, h0⟩)
      · cases h
      · cases h
      · obtain ⟨_, hpk, _⟩ := Occurrence.delivered.inj h
        obtain ⟨rfl, rfl⟩ := packet_inj hpk
        exact Or.inr ⟨rfl, rfl⟩
      · cases h
      · cases h
      · cases h
    · rintro (hprev | ⟨rfl, rfl⟩)
      · obtain ⟨st, h0⟩ := (hpub0 q' p').mpr hprev
        exact ⟨st, by simp [c4, c3, c2, c1, h0]⟩
      · exact ⟨(c0.history ++ [Occurrence.segment (sender k4 q' p') ∅ ∅]).length, by simp [c4, c3, c2, c1]⟩
  · intro q' p'
    have hneSL : sender k4 q p ≠ lane q' (dst p') (rank (src p')) := by
      simp [sender, lane]
    simpa [polled, c4, c3, c2, c1, actual, hneSL] using hpoll0 q' p'

/-- Helper: execute a waiting parent CTA `.wait q r` together with its `threads = 2`
lanes (where `rank r < 2 < n * l`, so lane `rank r` skips waiting and the other
lane `1 - rank r` polls `word q (other → r)`), retiring the parent CTA and both lanes. -/
private theorem grid_run_wait_2threads {n l rounds width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState} {cs : Schedule}
    {c : Config Nat} (q : Fin rounds) (r : PE n l) (other : PE n l)
    (hr : rank r < 2) (hoth : rank other < 2) (hne : other ≠ r)
    (run : Run (launch n l rounds k4 width 2 reach w)
      ((launch n l rounds k4 width 2 reach w).initial m) cs c)
    (atPar : c.pc (parent q r) = some (.ready 0))
    (atL0 : c.pc (lane q r 0) = some (.ready 0))
    (atL1 : c.pc (lane q r 1) = some (.ready 0))
    (hpend : c.pending = [])
    (hgate : ∀ hpos : 0 < q.val, ∃ v : Nat,
      (c.mem.cell (hostWord (rounds := rounds) ⟨q.val - 1, by have := q.isLt; omega⟩ r)).readAs .nat = some v ∧
      n * l ≤ v)
    (hflag : (c.mem.cell (word q ⟨(other, r), hne⟩)).readAs .nat = some (count q))
    (hzeroEn : (c.mem.cell (perCta.entry (waitCtaId q r))).readAs .nat = some 0)
    (hzeroEx : (c.mem.cell (perCta.exit (waitCtaId q r))).readAs .nat = some 0)
    (hhostRead : ∃ oldH : Nat, (c.mem.cell (hostWord q r)).readAs .nat = some oldH) :
    ∃ ds d,
      Run (launch n l rounds k4 width 2 reach w) c ds d ∧
      d.pending = [] ∧
      d.pc (parent q r) = none ∧
      d.pc (lane q r 0) = none ∧
      d.pc (lane q r 1) = none ∧
      (∀ a, a ≠ parent q r → a ≠ lane q r 0 → a ≠ lane q r 1 → d.pc a = c.pc a) ∧
      (∀ a, a ≠ perCta.entry (waitCtaId q r) → a ≠ perCta.exit (waitCtaId q r) →
        a ≠ hostWord q r → d.mem.cell a = c.mem.cell a) ∧
      (∀ oldH, (c.mem.cell (hostWord q r)).readAs .nat = some oldH →
        d.mem.cell (hostWord q r) = .of .nat (oldH + 1)) ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), published k4 width q' p' d.history ↔
        published k4 width q' p' c.history) ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), polled q' p' d.history ↔
        polled q' p' c.history ∨ (q' = q ∧ p' = ⟨(other, r), hne⟩)) := by
  let L := launch n l rounds k4 width 2 reach w
  have hneRank : rank other ≠ rank r := fun e => hne (rank_inj e)
  have hneEnEx : perCta.entry (waitCtaId q r) ≠ perCta.exit (waitCtaId q r) := by
    intro e; exact absurd (congrArg Addr.offset e) (by simp [perCta])
  have hneEnHost : perCta.entry (waitCtaId q r) ≠ hostWord q r := by
    intro e; exact absurd (congrArg (fun x : Addr => x.region.name) e) (by simp [perCta, hostWord])
  have hneExHost : perCta.exit (waitCtaId q r) ≠ hostWord q r := by
    intro e; exact absurd (congrArg (fun x : Addr => x.region.name) e) (by simp [perCta, hostWord])
  have hneEnFlag : perCta.entry (waitCtaId q r) ≠ word q ⟨(other, r), hne⟩ := by
    intro e
    have h := congrArg (fun x : Addr => x.region.name) e
    simp [perCta, word, bankName] at h; split_ifs at h <;> contradiction
  have hneExFlag : perCta.exit (waitCtaId q r) ≠ word q ⟨(other, r), hne⟩ := by
    intro e
    have h := congrArg (fun x : Addr => x.region.name) e
    simp [perCta, word, bankName] at h; split_ifs at h <;> contradiction
  have hparNeL : ∀ t, parent q r ≠ lane q r t := fun _ => by simp [parent, lane]
  have hL0NeL1 : lane q r 0 ≠ lane q r 1 := by simp [lane]
  -- Helper: run one lane `t : Fin 2` when entry = 1 and exit = exVal
  have runLane : ∀ (t : Fin 2) (csX : Schedule) (s : Config Nat) (exVal : Nat),
      Run L (L.initial m) csX s →
      s.pc (lane q r t.val) = some (.ready 0) →
      s.pending = [] →
      (s.mem.cell (perCta.entry (waitCtaId q r))).readAs .nat = some 1 →
      (s.mem.cell (perCta.exit (waitCtaId q r))).readAs .nat = some exVal →
      (s.mem.cell (word q ⟨(other, r), hne⟩)).readAs .nat = some (count q) →
      ∃ dsL u,
        Run L s dsL u ∧ u.pending = [] ∧
        u.pc = Function.update s.pc (lane q r t.val) none ∧
        u.mem.cell (perCta.exit (waitCtaId q r)) = .of .nat (exVal + 1) ∧
        (∀ a, a ≠ perCta.exit (waitCtaId q r) → u.mem.cell a = s.mem.cell a) ∧
        (∀ (q' : Fin rounds) (p' : Pair n l), published k4 width q' p' u.history ↔
          published k4 width q' p' s.history) ∧
        (∀ (q' : Fin rounds) (p' : Pair n l), polled q' p' u.history ↔
          polled q' p' s.history ∨ (t.val = rank other ∧ q' = q ∧ p' = ⟨(other, r), hne⟩)) := by
    intro t csX s exVal runS atL hpS hEn1 hExS hFlS
    have hteAcc : (threadEntry perCta (waitCtaId q r) 1).AccessibleBy L.symm (lane q r t.val) := by
      intro _ _ _ h; simp [threadEntry, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, lane, Agent.cta?, Agent.within, perCta]
    have htxAcc : (threadExit perCta (waitCtaId q r)).AccessibleBy L.symm (lane q r t.val) := by
      intro _ _ _ h; simp [threadExit, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, lane, Agent.cta?, Agent.within, perCta]
    -- step 0: threadEntry
    have hg0 : (emits k4 width (Role.poll (threads := 2) q r t))[0]? =
        some ⟨lane q r t.val, threadEntry perCta (waitCtaId q r) 1, .noValue⟩ := by
      simp [emits]
    have rA := grid_do_emit (.poll q r t) runS atL hg0 rfl hteAcc hpS
      (Fire.wait _ _ _ _ _ 1 (by simpa [Machine.count?] using hEn1) (le_refl _))
    let s1 : Config Nat :=
      { mem := s.mem
        history := (s.history ++ [.segment (lane q r t.val) ∅ ∅]) ++
          [.issued (lane q r t.val) ⟨lane q r t.val, threadEntry perCta (waitCtaId q r) 1, .noValue⟩]
        pending := []
        pc := Function.update s.pc (lane q r t.val) (some (.ready 1)) }
    have rA' : Run L s _ s1 := rA
    have runA := link runS rA'
    by_cases htOth : t.val = rank other
    · -- this lane polls `other`!
      have hlp : lanePoll q r t.val = [⟨lane q r t.val, pollEv q ⟨(other, r), hne⟩, .noValue⟩] := by
        rw [htOth]
        exact lanePoll_of_pair q ⟨(other, r), hne⟩
      have hg1 : (emits k4 width (Role.poll (threads := 2) q r t))[1]? =
          some ⟨lane q r t.val, pollEv q ⟨(other, r), hne⟩, .noValue⟩ := by
        simp [emits, hlp]
      have hg2 : (emits k4 width (Role.poll (threads := 2) q r t))[2]? =
          some ⟨lane q r t.val, threadExit perCta (waitCtaId q r), .noValue⟩ := by
        simp [emits, hlp]
      have hg3 : (emits k4 width (Role.poll (threads := 2) q r t))[3]? = none := by
        simp [emits, hlp]
      have hpAcc : (pollEv q ⟨(other, r), hne⟩).AccessibleBy L.symm (lane q r t.val) := by
        intro _ _ _ h; simp [pollEv, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩
        exact accessible_global_word _ _ _ _
      have rB := grid_do_emit (.poll q r t) runA (by exact Function.update_self _ _ _) hg1 rfl hpAcc rfl
        (Fire.wait _ _ _ _ _ (count q) (by simpa [s1, Machine.count?] using hFlS) rfl)
      let s2 : Config Nat :=
        { mem := s.mem
          history := (s1.history ++ [Occurrence.segment (lane q r t.val) ∅ ∅]) ++
            [Occurrence.issued (lane q r t.val) ⟨lane q r t.val, pollEv q ⟨(other, r), hne⟩, .noValue⟩]
          pending := []
          pc := Function.update s1.pc (lane q r t.val) (some (.ready 2)) }
      have rB' : Run L s1 _ s2 := rB
      have runB := link runA rB'
      have rC := grid_do_emit (.poll q r t) runB (by exact Function.update_self _ _ _) hg2 rfl htxAcc rfl
        (Fire.bump _ _ exVal (fun _ => by simpa [s2, Machine.count?] using hExS))
      let s3 : Config Nat :=
        { mem := bumpMem w s.mem ⟨.word (perCta.exit (waitCtaId q r)), .add, 1, .atomic .cta .release⟩ exVal
          history := (s2.history ++ [Occurrence.segment (lane q r t.val) ∅ ∅]) ++
            [Occurrence.issued (lane q r t.val) ⟨lane q r t.val, threadExit perCta (waitCtaId q r), .noValue⟩]
          pending := []
          pc := Function.update s2.pc (lane q r t.val) (some (.ready 3)) }
      have rC' : Run L s2 _ s3 := rC
      have sD := grid_do_finish (n := n) (l := l) (rounds := rounds) (threads := 2)
        (width := width) (k4 := k4) (reach := reach) (w := w) (.poll q r t) (c := s3)
        (by exact Function.update_self _ _ _) hg3
      let s4 : Config Nat := { s3 with
        history := s3.history ++ [Occurrence.segment (lane q r t.val) ∅ ∅]
        pc := Function.update s3.pc (lane q r t.val) none }
      have hpc4 : s4.pc = Function.update s.pc (lane q r t.val) none := by
        funext b; by_cases h : b = lane q r t.val <;> simp [s4, s3, s2, s1, h]
      refine ⟨_, s4, link (link (link rA' rB') rC') (.cons sD (.nil _)), rfl, hpc4,
        by simp [s4, s3, bumpMem, SignalOp.apply, CellWrites.read_same],
        fun a hne => by simp [s4, s3, bumpMem, w.read_other _ _ _ _ hne],
        fun _ _ => by simp [published, s4, s3, s2, s1],
        fun q' p' => ?_⟩
      constructor
      · intro hp
        simp only [polled, s4, s3, s2, s1, actual, List.filterMap_append, List.map_append,
          List.mem_append, List.filterMap_cons, List.filterMap_nil, List.map_nil,
          List.not_mem_nil, or_false] at hp
        rcases hp with ((h0 | h) | h) | h
        · exact Or.inl h0
        · split_ifs at h <;> simp [threadEntry, pollEv] at h
        · split_ifs at h with hlane
          · simp only [List.map_cons, List.map_nil, List.mem_singleton,
              pollEv, Event.wait.injEq, Counter.word.injEq] at h
            exact Or.inr ⟨htOth, Fin.ext (Nat.add_left_cancel h.2.2.1), (word_inj h.1).2⟩
          · simp at h
        · split_ifs at h <;> simp [threadExit, pollEv] at h
      · rintro (hprev | ⟨_, rfl, rfl⟩)
        · simp only [polled, s4, s3, s2, s1, actual, List.filterMap_append, List.map_append,
            List.mem_append]
          exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl hprev))))))
        · simp [polled, s4, s3, s2, s1, actual, List.filterMap_append, List.map_append, htOth]
    · -- this lane is `rank r` (skips poll!)
      have htR : t.val = rank r := by omega
      have hlp : lanePoll q r t.val = [] := by simp [lanePoll, htR]
      have hg1 : (emits k4 width (Role.poll (threads := 2) q r t))[1]? =
          some ⟨lane q r t.val, threadExit perCta (waitCtaId q r), .noValue⟩ := by
        simp [emits, hlp]
      have hg2 : (emits k4 width (Role.poll (threads := 2) q r t))[2]? = none := by
        simp [emits, hlp]
      have rB := grid_do_emit (.poll q r t) runA (by exact Function.update_self _ _ _) hg1 rfl htxAcc rfl
        (Fire.bump _ _ exVal (fun _ => by simpa [s1, Machine.count?] using hExS))
      let s2 : Config Nat :=
        { mem := bumpMem w s.mem ⟨.word (perCta.exit (waitCtaId q r)), .add, 1, .atomic .cta .release⟩ exVal
          history := (s1.history ++ [Occurrence.segment (lane q r t.val) ∅ ∅]) ++
            [Occurrence.issued (lane q r t.val) ⟨lane q r t.val, threadExit perCta (waitCtaId q r), .noValue⟩]
          pending := []
          pc := Function.update s1.pc (lane q r t.val) (some (.ready 2)) }
      have rB' : Run L s1 _ s2 := rB
      have sC := grid_do_finish (n := n) (l := l) (rounds := rounds) (threads := 2)
        (width := width) (k4 := k4) (reach := reach) (w := w) (.poll q r t) (c := s2)
        (by exact Function.update_self _ _ _) hg2
      let s3 : Config Nat := { s2 with
        history := s2.history ++ [Occurrence.segment (lane q r t.val) ∅ ∅]
        pc := Function.update s2.pc (lane q r t.val) none }
      have hpc3 : s3.pc = Function.update s.pc (lane q r t.val) none := by
        funext b; by_cases h : b = lane q r t.val <;> simp [s3, s2, s1, h]
      refine ⟨_, s3, link (link rA' rB') (.cons sC (.nil _)), rfl, hpc3,
        by simp [s3, s2, bumpMem, SignalOp.apply, CellWrites.read_same],
        fun a hne => by simp [s3, s2, bumpMem, w.read_other _ _ _ _ hne],
        fun _ _ => by simp [published, s3, s2, s1],
        fun q' p' => ?_⟩
      simp only [htOth, false_and, or_false]
      constructor
      · intro hp
        simp only [polled, s3, s2, s1, actual, List.filterMap_append, List.map_append,
          List.mem_append, List.filterMap_cons, List.filterMap_nil, List.map_nil,
          List.not_mem_nil, or_false] at hp
        rcases hp with (h0 | h) | h
        · exact h0
        · split_ifs at h <;> simp [threadEntry, pollEv] at h
        · split_ifs at h <;> simp [threadExit, pollEv] at h
      · intro hp
        simp only [polled, s3, s2, s1, actual, List.filterMap_append, List.map_append,
          List.mem_append]
        exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inl hp))))
  -- Parent step 0 (optional gate) + ctaEntry
  have hgateAcc : ∀ hpos : 0 < q.val,
      (Event.wait (.word (hostWord (rounds := rounds) ⟨q.val - 1, by omega⟩ r))
        .ge (n * l) (.atomic .gpu .acquire)).AccessibleBy L.symm (parent q r) := by
    intro _ _ _ _ h; simp [Event.accesses] at h; rcases h with ⟨_, rfl, _⟩
    exact accessible_global_word _ _ _ _
  have hceAcc : (ctaEntry perCta (waitCtaId q r)).AccessibleBy L.symm (parent q r) := by
    intro _ _ _ h; simp [ctaEntry, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩
    simp [AccessibleAt, Accessible, parent, Agent.cta?, Agent.within, perCta]
  have hcxAcc : (ctaExit perCta (waitCtaId q r) 1 2).AccessibleBy L.symm (parent q r) := by
    intro _ _ _ h; simp [ctaExit, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩
    simp [AccessibleAt, Accessible, parent, Agent.cta?, Agent.within, perCta]
  have hrelAcc : (release (parent q r) q r).event.AccessibleBy L.symm (parent q r) := by
    intro _ _ _ h; simp [release, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩
    exact accessible_global_word _ _ _ _
  have hparGate : ∃ ds0 c0 pc0,
      Run L c ds0 c0 ∧ c0.mem = c.mem ∧ c0.pending = [] ∧
      c0.pc = Function.update c.pc (parent q r) (some (.ready pc0)) ∧
      (emits k4 width (Role.wait (threads := 2) q r))[pc0]? =
        some ⟨parent q r, ctaEntry perCta (waitCtaId q r), .noValue⟩ ∧
      (emits k4 width (Role.wait (threads := 2) q r))[pc0 + 1]? =
        some ⟨parent q r, ctaExit perCta (waitCtaId q r) 1 2, .noValue⟩ ∧
      (emits k4 width (Role.wait (threads := 2) q r))[pc0 + 2]? =
        some (release (parent q r) q r) ∧
      (emits k4 width (Role.wait (threads := 2) q r))[pc0 + 3]? = none ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), published k4 width q' p' c0.history ↔
        published k4 width q' p' c.history) ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), polled q' p' c0.history ↔ polled q' p' c.history) := by
    by_cases hpos : 0 < q.val
    · obtain ⟨v, hv, hge⟩ := hgate hpos
      have hg0 : (emits k4 width (Role.wait (threads := 2) q r))[0]? =
          some ⟨parent q r, .wait (.word (hostWord (rounds := rounds) ⟨q.val - 1, by have := q.isLt; omega⟩ r))
            .ge (n * l) (.atomic .gpu .acquire), .noValue⟩ := by
        simp [emits, gate, hpos]
      have r0 := grid_do_emit (.wait q r) run atPar hg0 rfl (hgateAcc hpos) hpend
        (Fire.wait _ _ _ _ _ v (by simpa [Machine.count?] using hv) hge)
      refine ⟨_, _, 1, r0, rfl, rfl, rfl,
        by simp [emits, gate, hpos], by simp [emits, gate, hpos],
        by simp [emits, gate, hpos], by simp [emits, gate, hpos],
        fun _ _ => by simp [published], fun _ _ => by simp [polled, actual, actor, parent, lane]⟩
    · refine ⟨[], c, 0, .nil _, rfl, hpend, ?_,
        by simp [emits, gate, hpos], by simp [emits, gate, hpos],
        by simp [emits, gate, hpos], by simp [emits, gate, hpos],
        fun _ _ => Iff.rfl, fun _ _ => Iff.rfl⟩
      funext b; by_cases h : b = parent q r
      · subst b; simp [atPar]
      · simp [Function.update_of_ne h]
  obtain ⟨ds0, c0, pc0, r0, hmem0, hpend0, hpc0, hgetEn, hgetEx, hgetRel, hgetEnd, hpub0, hpoll0⟩ :=
    hparGate
  have run0 := link run r0
  -- Parent emits ctaEntry (entry: 0 → 1)
  have r1 := grid_do_emit (.wait q r) run0 (by rw [hpc0]; exact Function.update_self _ _ _) hgetEn rfl hceAcc hpend0
    (Fire.bump _ _ 0 (fun _ => by simpa [Machine.count?, hmem0] using hzeroEn))
  let c1 : Config Nat :=
    { mem := bumpMem w c0.mem ⟨.word (perCta.entry (waitCtaId q r)), .add, 1, .atomic .cta .release⟩ 0
      history := (c0.history ++ [Occurrence.segment (parent q r) ∅ ∅]) ++
        [Occurrence.issued (parent q r) ⟨parent q r, ctaEntry perCta (waitCtaId q r), .noValue⟩]
      pending := []
      pc := Function.update c0.pc (parent q r) (some (.ready (pc0 + 1))) }
  have r1' : Run L c0 _ c1 := r1
  have run1 := link run0 r1'
  have hc1En : (c1.mem.cell (perCta.entry (waitCtaId q r))).readAs .nat = some 1 := by
    simp [c1, bumpMem, SignalOp.apply, CellWrites.read_same]
  have hc1Other : ∀ a, a ≠ perCta.entry (waitCtaId q r) → c1.mem.cell a = c.mem.cell a := fun a h => by
    simp [c1, bumpMem, w.read_other _ _ _ _ h, hmem0]
  -- Lane 0 runs (exit: 0 → 1)
  have atL0_1 : c1.pc (lane q r 0) = some (.ready 0) := by
    simp [c1, hpc0, Function.update_of_ne (hparNeL 0).symm, atL0]
  obtain ⟨dsL0, c2, r2, hp2, hpc2, hEx2, hmem2, hpub2, hpoll2⟩ :=
    runLane 0 _ c1 0 run1 atL0_1 rfl hc1En
      (by rw [hc1Other _ hneEnEx.symm]; exact hzeroEx)
      (by rw [hc1Other _ hneEnFlag.symm]; exact hflag)
  have run2 := link run1 r2
  -- Lane 1 runs (exit: 1 → 2)
  have atL1_2 : c2.pc (lane q r 1) = some (.ready 0) := by
    rw [hpc2]
    dsimp only [Fin.val_zero]
    rw [Function.update_of_ne hL0NeL1.symm]
    simp [c1, hpc0, Function.update_of_ne (hparNeL 1).symm, atL1]
  obtain ⟨dsL1, c3, r3, hp3, hpc3, hEx3, hmem3, hpub3, hpoll3⟩ :=
    runLane 1 _ c2 1 run2 atL1_2 hp2
      (by rw [hmem2 _ hneEnEx]; exact hc1En)
      (by rw [hEx2]; rfl)
      (by rw [hmem2 _ hneExFlag.symm, hc1Other _ hneEnFlag.symm]; exact hflag)
  have run3 := link run2 r3
  -- Parent emits ctaExit (ge 2)
  have atPar3 : c3.pc (parent q r) = some (.ready (pc0 + 1)) := by
    rw [hpc3]
    dsimp only [Fin.val_one]
    rw [Function.update_of_ne (hparNeL 1), hpc2]
    dsimp only [Fin.val_zero]
    rw [Function.update_of_ne (hparNeL 0)]
    exact Function.update_self _ _ _
  have r4 := grid_do_emit (.wait q r) run3 atPar3 hgetEx rfl hcxAcc hp3
    (Fire.wait _ _ _ _ _ 2 (by simp [Machine.count?, hEx3]) (by simp [Cmp.holds]))
  let c4 : Config Nat :=
    { mem := c3.mem
      history := (c3.history ++ [Occurrence.segment (parent q r) ∅ ∅]) ++
        [Occurrence.issued (parent q r) ⟨parent q r, ctaExit perCta (waitCtaId q r) 1 2, .noValue⟩]
      pending := []
      pc := Function.update c3.pc (parent q r) (some (.ready (pc0 + 2))) }
  have r4' : Run L c3 _ c4 := r4
  have run4 := link run3 r4'
  -- Parent emits release hostWord
  obtain ⟨oldH, holdH⟩ := hhostRead
  have hhostC4 : c4.mem.cell (hostWord q r) = c.mem.cell (hostWord q r) := by
    change c3.mem.cell (hostWord q r) = _
    rw [hmem3 _ hneExHost.symm, hmem2 _ hneExHost.symm, hc1Other _ hneEnHost.symm]
  have r5 := grid_do_emit (.wait q r) run4 (by exact Function.update_self _ _ _) hgetRel rfl hrelAcc rfl
    (Fire.bump _ _ oldH (fun _ => by simpa [Machine.count?, hhostC4] using holdH))
  let c5 : Config Nat :=
    { mem := bumpMem w c4.mem ⟨.word (hostWord q r), .add, 1, .atomic .gpu .release⟩ oldH
      history := (c4.history ++ [Occurrence.segment (parent q r) ∅ ∅]) ++
        [Occurrence.issued (parent q r) (release (parent q r) q r)]
      pending := []
      pc := Function.update c4.pc (parent q r) (some (.ready (pc0 + 3))) }
  have r5' : Run L c4 _ c5 := r5
  -- Parent finishes
  have s6 := grid_do_finish (n := n) (l := l) (rounds := rounds) (threads := 2)
    (width := width) (k4 := k4) (reach := reach) (w := w) (.wait q r) (c := c5)
    (by exact Function.update_self _ _ _) hgetEnd
  let c6 : Config Nat := { c5 with
    history := c5.history ++ [Occurrence.segment (parent q r) ∅ ∅]
    pc := Function.update c5.pc (parent q r) none }
  have hrunAll := link (link (link (link (link r0 r1') r2) r3) r4') (link r5' (.cons s6 (.nil _)))
  refine ⟨_, c6, hrunAll, rfl,
    by simp [c6],
    by simp [c6, c5, c4, hpc3, hpc2, Function.update_of_ne (hparNeL 0).symm, Function.update_of_ne hL0NeL1],
    by simp [c6, c5, c4, hpc3, Function.update_of_ne (hparNeL 1).symm],
    fun a hp0 hl0 hl1 => by
      simp [c6, c5, c4, hpc3, hpc2, c1, hpc0, Function.update_of_ne hp0,
        Function.update_of_ne hl0, Function.update_of_ne hl1],
    fun a h1 h2 h3 => by
      change (bumpMem w c3.mem _ oldH).cell a = c.mem.cell a
      simp only [bumpMem]
      rw [w.read_other _ _ _ _ h3, hmem3 _ h2, hmem2 _ h2, hc1Other _ h1],
    fun oldH' holdH' => by
      have heq : oldH = oldH' := Option.some.inj (holdH.symm.trans holdH')
      subst heq
      change (bumpMem w c3.mem _ oldH).cell (hostWord q r) = .of .nat (oldH + 1)
      simp [bumpMem, SignalOp.apply, CellWrites.read_same],
    fun q' p' => by
      have hp4 : published k4 width q' p' c6.history ↔ published k4 width q' p' c3.history := by
        simp [published, c6, c5, c4]
      rw [hp4, hpub3, hpub2]
      have hp1 : published k4 width q' p' c1.history ↔ published k4 width q' p' c0.history := by
        simp [published, c1]
      rw [hp1, hpub0],
    fun q' p' => ?_⟩
  have hnePL : parent q r ≠ lane q' (dst p') (rank (src p')) := by simp [parent, lane]
  have hpl6 : polled q' p' c6.history ↔ polled q' p' c3.history := by
    simp [polled, c6, c5, c4, actual, hnePL]
  have hpl1 : polled q' p' c1.history ↔ polled q' p' c0.history := by
    simp [polled, c1, actual, hnePL]
  rw [hpl6, hpoll3, hpoll2, hpl1, hpoll0]
  have h01 : (0 : Nat) = rank other ∨ (1 : Nat) = rank other := by omega
  rcases h01 with h0 | h1
  · simp [← h0]
  · simp [← h1]

/-! ### 2c. N5a — Early return & stale output at PE 0 (`WORLD_SIZE = 3, threads = 2`, 1 round) -/

/-- Helper: execute one full round `q` on PE 0 and PE 1 ONLY (for `WORLD_SIZE = 3, threads = 2`,
direct-only topology `n = 1, l = 3, k4 = false` or `n = 3, l = 1, k4 = true`), leaving PE 2
completely untouched while retiring every PE 0 and PE 1 actor of round `q` and setting
`hostWord q pe0 = 3` and `hostWord q pe1 = 3`. -/
private theorem grid_run_pe01_round {n l rounds width : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState} {cs : Schedule}
    {c : Config Nat} (q : Fin rounds)
    (hW : n * l = 3) (hdirect : ∀ p : Pair n l, src p = issuer k4 p)
    (run : Run (launch n l rounds k4 width 2 reach w)
      ((launch n l rounds k4 width 2 reach w).initial m) cs c)
    (hpend : c.pending = [])
    (hzero : MarkerZero (n := n) (l := l) rounds m)
    (hfresh : Fresh (n := n) (l := l) rounds m)
    (hclean : ∀ r : PE n l, rank r < 2 →
      c.pc (parent q r) = some (.ready 0) ∧
      c.pc (lane q r 0) = some (.ready 0) ∧
      c.pc (lane q r 1) = some (.ready 0) ∧
      (∀ p : Pair n l, src p = r → c.pc (sender k4 q p) = some (.ready 0)) ∧
      (c.mem.cell (perCta.entry (waitCtaId q r))).readAs .nat = some 0 ∧
      (c.mem.cell (perCta.exit (waitCtaId q r))).readAs .nat = some 0 ∧
      (c.mem.cell (hostWord q r)).readAs .nat = some 0 ∧
      (∀ hpos : 0 < q.val, ∃ v : Nat,
        (c.mem.cell (hostWord (rounds := rounds) ⟨q.val - 1, by have := q.isLt; omega⟩ r)).readAs .nat = some v ∧ 3 ≤ v)) :
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by omega⟩
    let pe1 : PE n l := finProdFinEquiv.symm ⟨1, by omega⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by omega⟩
    let p02 : Pair n l := ⟨(pe0, pe2), fun e => by
      have h : rank pe0 = rank pe2 := congrArg rank e
      rw [rank_symm 0 _, rank_symm 2 _] at h; omega⟩
    let p20 : Pair n l := ⟨(pe2, pe0), fun e => by
      have h : rank pe2 = rank pe0 := congrArg rank e
      rw [rank_symm 2 _, rank_symm 0 _] at h; omega⟩
    ∃ ds d,
      Run (launch n l rounds k4 width 2 reach w) c ds d ∧
      d.pending = [] ∧
      d.pc (parent q pe0) = none ∧ d.pc (lane q pe0 0) = none ∧ d.pc (lane q pe0 1) = none ∧
      d.pc (parent q pe1) = none ∧ d.pc (lane q pe1 0) = none ∧ d.pc (lane q pe1 1) = none ∧
      (∀ p : Pair n l, rank (src p) < 2 → d.pc (sender k4 q p) = none) ∧
      (∀ a, (∀ r : PE n l, rank r < 2 →
        a ≠ parent q r ∧ a ≠ lane q r 0 ∧ a ≠ lane q r 1) →
        (∀ p : Pair n l, rank (src p) < 2 → a ≠ sender k4 q p) →
        d.pc a = c.pc a) ∧
      d.mem.cell (word q p02) = .of .nat (count q) ∧
      (d.mem.cell (hostWord q pe0)).readAs .nat = some 3 ∧
      (d.mem.cell (hostWord q pe1)).readAs .nat = some 3 ∧
      (∀ i : Fin width, d.mem.cell (addr width q pe0 pe2 i) = c.mem.cell (addr width q pe0 pe2 i)) ∧
      (∀ a, a ≠ hostWord q pe0 → a ≠ hostWord q pe1 →
        a ≠ perCta.entry (waitCtaId q pe0) → a ≠ perCta.exit (waitCtaId q pe0) →
        a ≠ perCta.entry (waitCtaId q pe1) → a ≠ perCta.exit (waitCtaId q pe1) →
        (∀ p : Pair n l, rank (src p) < 2 → a ≠ word q p ∧ a ∉ payload width q (dst p) (src p)) →
        d.mem.cell a = c.mem.cell a) ∧
      (∀ (q' : Fin rounds) (p' : Pair n l), published k4 width q' p' d.history ↔
        published k4 width q' p' c.history ∨ (q' = q ∧ rank (src p') < 2)) ∧
      (¬ polled q p20 c.history → ¬ polled q p20 d.history) := by
  let _ := hzero; let _ := hfresh
  let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by omega⟩
  let pe1 : PE n l := finProdFinEquiv.symm ⟨1, by omega⟩
  let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by omega⟩
  have hr0 : rank pe0 = 0 := rank_symm 0 _
  have hr1 : rank pe1 = 1 := rank_symm 1 _
  have hr2 : rank pe2 = 2 := rank_symm 2 _
  have h01 : pe0 ≠ pe1 := fun e => by have := congrArg rank e; omega
  have h02 : pe0 ≠ pe2 := fun e => by have := congrArg rank e; omega
  have h10 : pe1 ≠ pe0 := h01.symm
  have h12 : pe1 ≠ pe2 := fun e => by have := congrArg rank e; omega
  have h20 : pe2 ≠ pe0 := h02.symm
  let p01 : Pair n l := ⟨(pe0, pe1), h01⟩
  let p02 : Pair n l := ⟨(pe0, pe2), h02⟩
  let p10 : Pair n l := ⟨(pe1, pe0), h10⟩
  let p12 : Pair n l := ⟨(pe1, pe2), h12⟩
  let p20 : Pair n l := ⟨(pe2, pe0), h20⟩
  have hpeCases : ∀ r : PE n l, r = pe0 ∨ r = pe1 ∨ r = pe2 := by
    intro r
    have hlt : rank r < 3 := by rw [← hW]; exact rank_lt r
    rcases (show rank r = 0 ∨ rank r = 1 ∨ rank r = 2 by omega) with h | h | h
    · exact Or.inl (rank_inj (h.trans hr0.symm))
    · exact Or.inr (Or.inl (rank_inj (h.trans hr1.symm)))
    · exact Or.inr (Or.inr (rank_inj (h.trans hr2.symm)))
  have hpairCases : ∀ p : Pair n l, rank (src p) < 2 →
      p = p01 ∨ p = p02 ∨ p = p10 ∨ p = p12 := by
    intro p hlt
    rcases hpeCases (src p) with hs | hs | hs <;> rcases hpeCases (dst p) with hd | hd | hd
    · exact (p.property (hs.trans hd.symm)).elim
    · exact Or.inl (pair_inj hs hd)
    · exact Or.inr (Or.inl (pair_inj hs hd))
    · exact Or.inr (Or.inr (Or.inl (pair_inj hs hd)))
    · exact (p.property (hs.trans hd.symm)).elim
    · exact Or.inr (Or.inr (Or.inr (pair_inj hs hd)))
    · rw [hs, hr2] at hlt; omega
    · rw [hs, hr2] at hlt; omega
    · rw [hs, hr2] at hlt; omega
  have h0Clean := hclean pe0 (by omega)
  have h1Clean := hclean pe1 (by omega)
  have hneH01 : hostWord q pe0 ≠ hostWord q pe1 := fun e =>
    h01 (rank_inj (Space.global.inj (congrArg Addr.space e)))
  have hnePrevH : ∀ (hpos : 0 < q.val) (r r' : PE n l),
      hostWord (rounds := rounds) ⟨q.val - 1, by omega⟩ r ≠ hostWord q r' := by
    intro hpos r r' e
    have ho := congrArg Addr.offset e
    simp [hostWord] at ho; omega
  have hneW_host : ∀ (q1 q2 : Fin rounds) (p : Pair n l) (r : PE n l),
      word q1 p ≠ hostWord q2 r := by
    intro q1 q2 p r e
    have h := congrArg (fun x : Addr => x.region.name) e
    simp [word, bankName, hostWord] at h; split_ifs at h <;> contradiction
  have hneW_perCta : ∀ (q1 q2 : Fin rounds) (p : Pair n l) (r : PE n l),
      word q1 p ≠ perCta.entry (waitCtaId q2 r) ∧ word q1 p ≠ perCta.exit (waitCtaId q2 r) := by
    intro q1 q2 p r
    constructor
    all_goals
      intro e
      have h := congrArg (fun x : Addr => x.region.name) e
      simp [word, bankName, perCta] at h; split_ifs at h <;> contradiction
  have hnotPay_host : ∀ (q1 q2 : Fin rounds) (p : Pair n l) (r : PE n l),
      hostWord q2 r ∉ payload width q1 (dst p) (src p) := by
    intro q1 q2 p r hm
    obtain ⟨_, _, heq⟩ := List.mem_map.mp hm
    have h := congrArg (fun x : Addr => x.region.name) heq
    simp [addr, bankName, hostWord] at h; split_ifs at h <;> contradiction
  have hnotPay_perCta : ∀ (q1 q2 : Fin rounds) (p : Pair n l) (r : PE n l),
      perCta.entry (waitCtaId q2 r) ∉ payload width q1 (dst p) (src p) ∧
      perCta.exit (waitCtaId q2 r) ∉ payload width q1 (dst p) (src p) := by
    intro q1 q2 p r
    constructor
    all_goals
      intro hm
      obtain ⟨_, _, heq⟩ := List.mem_map.mp hm
      have h := congrArg (fun x : Addr => x.region.name) heq
      simp [addr, bankName, perCta] at h; split_ifs at h <;> contradiction
  have hnotPay_word : ∀ (q1 q2 : Fin rounds) (p b : Pair n l),
      word q2 b ∉ payload width q1 (dst p) (src p) := by
    intro q1 q2 p b hm
    obtain ⟨i, _, heq⟩ := List.mem_map.mp hm
    exact word_ne_addr q2 q1 b width i (dst p) (src p) heq.symm
  have hnotPay_pe2 : ∀ (p : Pair n l) (i : Fin width), rank (src p) < 2 →
      addr width q pe0 pe2 i ∉ payload width q (dst p) (src p) := by
    intro p i hlt hm
    obtain ⟨j, hj, heq⟩ := List.mem_map.mp hm
    obtain ⟨_, _, hs, _⟩ := addr_inj (i := ⟨j, List.mem_range.mp hj⟩) (j := i) heq
    rw [hs, hr2] at hlt; omega
  -- 1. put q p01
  obtain ⟨ds1, c1, r1, hp1, hpc1, hw01_1, hoth1, hhost1, hpub1, hpoll1⟩ :=
    grid_run_direct_put q p01 (hdirect p01) run (h0Clean.2.2.2.1 p01 rfl) hpend
      (fun hpos => by simpa [← hdirect p01, hW] using h0Clean.2.2.2.2.2.2.2 hpos)
      ⟨0, by simpa [← hdirect p01] using h0Clean.2.2.2.2.2.2.1⟩
  have run1 := link run r1
  have hhost1_0 : c1.mem.cell (hostWord q pe0) = .of .nat 1 := by
    simpa [← hdirect p01] using hhost1 0 (by simpa [← hdirect p01] using h0Clean.2.2.2.2.2.2.1)
  -- 2. put q p02
  have hne01_02 : sender k4 q p02 ≠ sender k4 q p01 := fun e => by
    have := (senderCtaId_inj (Agent.cta.inj e)).2; exact h12 (congrArg dst this).symm
  obtain ⟨ds2, c2, r2, hp2, hpc2, hw02_2, hoth2, hhost2, hpub2, hpoll2⟩ :=
    grid_run_direct_put q p02 (hdirect p02) run1
      (by rw [hpc1, Function.update_of_ne hne01_02]; exact h0Clean.2.2.2.1 p02 rfl) hp1
      (fun hpos => by
        obtain ⟨v, hv, hge⟩ := h0Clean.2.2.2.2.2.2.2 hpos
        refine ⟨v, ?_, by omega⟩
        rw [← hdirect p02, hoth1 _ (hneW_host q _ p01 pe0).symm (hnePrevH hpos pe0 (issuer k4 p01))
          (hnotPay_host q _ p01 pe0)]
        exact hv)
      ⟨1, by rw [← hdirect p02, hhost1_0]; rfl⟩
  have run2 := link run1 r2
  have hhost2_0 : c2.mem.cell (hostWord q pe0) = .of .nat 2 := by
    simpa [← hdirect p02] using hhost2 1 (by rw [← hdirect p02, hhost1_0]; rfl)
  -- 3. put q p10
  have hne10_01 : sender k4 q p10 ≠ sender k4 q p01 := fun e => by
    have := (senderCtaId_inj (Agent.cta.inj e)).2; exact h10 (congrArg src this)
  have hne10_02 : sender k4 q p10 ≠ sender k4 q p02 := fun e => by
    have := (senderCtaId_inj (Agent.cta.inj e)).2; exact h10 (congrArg src this)
  have hhost2_1 : (c2.mem.cell (hostWord q pe1)).readAs .nat = some 0 := by
    rw [hoth2 _ (hneW_host q q p02 pe1).symm (by simpa [← hdirect p02] using hneH01.symm)
      (hnotPay_host q q p02 pe1),
      hoth1 _ (hneW_host q q p01 pe1).symm (by simpa [← hdirect p01] using hneH01.symm)
      (hnotPay_host q q p01 pe1)]
    exact h1Clean.2.2.2.2.2.2.1
  obtain ⟨ds3, c3, r3, hp3, hpc3, hw10_3, hoth3, hhost3, hpub3, hpoll3⟩ :=
    grid_run_direct_put q p10 (hdirect p10) run2
      (by rw [hpc2, Function.update_of_ne hne10_02, hpc1, Function.update_of_ne hne10_01]
          exact h1Clean.2.2.2.1 p10 rfl) hp2
      (fun hpos => by
        obtain ⟨v, hv, hge⟩ := h1Clean.2.2.2.2.2.2.2 hpos
        refine ⟨v, ?_, by omega⟩
        rw [← hdirect p10,
          hoth2 _ (hneW_host q _ p02 pe1).symm (hnePrevH hpos pe1 (issuer k4 p02)) (hnotPay_host q _ p02 pe1),
          hoth1 _ (hneW_host q _ p01 pe1).symm (hnePrevH hpos pe1 (issuer k4 p01)) (hnotPay_host q _ p01 pe1)]
        exact hv)
      ⟨0, by simpa [← hdirect p10] using hhost2_1⟩
  have run3 := link run2 r3
  have hhost3_1 : c3.mem.cell (hostWord q pe1) = .of .nat 1 := by
    simpa [← hdirect p10] using hhost3 0 (by simpa [← hdirect p10] using hhost2_1)
  -- 4. put q p12
  have hne12_01 : sender k4 q p12 ≠ sender k4 q p01 := fun e => by
    have := (senderCtaId_inj (Agent.cta.inj e)).2; exact h10 (congrArg src this)
  have hne12_02 : sender k4 q p12 ≠ sender k4 q p02 := fun e => by
    have := (senderCtaId_inj (Agent.cta.inj e)).2; exact h10 (congrArg src this)
  have hne12_10 : sender k4 q p12 ≠ sender k4 q p10 := fun e => by
    have := (senderCtaId_inj (Agent.cta.inj e)).2; exact h02 (congrArg dst this).symm
  obtain ⟨ds4, c4, r4, hp4, hpc4, hw12_4, hoth4, hhost4, hpub4, hpoll4⟩ :=
    grid_run_direct_put q p12 (hdirect p12) run3
      (by rw [hpc3, Function.update_of_ne hne12_10, hpc2, Function.update_of_ne hne12_02,
              hpc1, Function.update_of_ne hne12_01]
          exact h1Clean.2.2.2.1 p12 rfl) hp3
      (fun hpos => by
        obtain ⟨v, hv, hge⟩ := h1Clean.2.2.2.2.2.2.2 hpos
        refine ⟨v, ?_, by omega⟩
        rw [← hdirect p12,
          hoth3 _ (hneW_host q _ p10 pe1).symm (hnePrevH hpos pe1 (issuer k4 p10)) (hnotPay_host q _ p10 pe1),
          hoth2 _ (hneW_host q _ p02 pe1).symm (hnePrevH hpos pe1 (issuer k4 p02)) (hnotPay_host q _ p02 pe1),
          hoth1 _ (hneW_host q _ p01 pe1).symm (hnePrevH hpos pe1 (issuer k4 p01)) (hnotPay_host q _ p01 pe1)]
        exact hv)
      ⟨1, by rw [← hdirect p12, hhost3_1]; rfl⟩
  have run4 := link run3 r4
  have hhost4_1 : c4.mem.cell (hostWord q pe1) = .of .nat 2 := by
    simpa [← hdirect p12] using hhost4 1 (by rw [← hdirect p12, hhost3_1]; rfl)
  have hhost4_0 : c4.mem.cell (hostWord q pe0) = .of .nat 2 := by
    rw [hoth4 _ (hneW_host q q p12 pe0).symm (by simpa [← hdirect p12] using hneH01)
      (hnotPay_host q q p12 pe0),
      hoth3 _ (hneW_host q q p10 pe0).symm (by simpa [← hdirect p10] using hneH01)
      (hnotPay_host q q p10 pe0)]
    exact hhost2_0
  have hpc4_nonSender : ∀ a, (∀ p : Pair n l, rank (src p) < 2 → a ≠ sender k4 q p) → c4.pc a = c.pc a := by
    intro a ha
    rw [hpc4, Function.update_of_ne (ha p12 (by simp [p12, hr1])),
        hpc3, Function.update_of_ne (ha p10 (by simp [p10, hr1])),
        hpc2, Function.update_of_ne (ha p02 (by simp [p02, hr0])),
        hpc1, Function.update_of_ne (ha p01 (by simp [p01, hr0]))]
  have hneParS : ∀ (r : PE n l) (p : Pair n l), parent q r ≠ sender k4 q p := fun r p e =>
    sender_ne_wait k4 q q p r (Agent.cta.inj e).symm
  have hneLaneS : ∀ (r : PE n l) (t : Nat) (p : Pair n l), lane q r t ≠ sender k4 q p :=
    fun _ _ _ => by simp [lane, sender]
  -- 5. wait q pe0 + its 2 lanes
  have hfl4_10 : c4.mem.cell (word q p10) = .of .nat (count q) := by
    rw [hoth4 _ (fun e => h02 (congrArg dst (word_inj e).2))
      (hneW_host q q p10 (issuer k4 p12)) (hnotPay_word q q p12 p10)]
    exact hw10_3
  have hmem4_aux : ∀ a, a ≠ hostWord q pe0 → a ≠ hostWord q pe1 →
      (∀ p : Pair n l, rank (src p) < 2 → a ≠ word q p ∧ a ∉ payload width q (dst p) (src p)) →
      c4.mem.cell a = c.mem.cell a := by
    intro a hH0 hH1 hp
    rw [hoth4 _ (hp p12 (by simp [p12, hr1])).1 (by simpa [← hdirect p12] using hH1) (hp p12 (by simp [p12, hr1])).2,
        hoth3 _ (hp p10 (by simp [p10, hr1])).1 (by simpa [← hdirect p10] using hH1) (hp p10 (by simp [p10, hr1])).2,
        hoth2 _ (hp p02 (by simp [p02, hr0])).1 (by simpa [← hdirect p02] using hH0) (hp p02 (by simp [p02, hr0])).2,
        hoth1 _ (hp p01 (by simp [p01, hr0])).1 (by simpa [← hdirect p01] using hH0) (hp p01 (by simp [p01, hr0])).2]
  have hneCtaH : ∀ r1 r2 : PE n l,
      perCta.entry (waitCtaId q r1) ≠ hostWord q r2 ∧ perCta.exit (waitCtaId q r1) ≠ hostWord q r2 := by
    intro r1 r2
    constructor <;> (intro e; exact absurd (congrArg (fun x : Addr => x.region.name) e) (by simp [perCta, hostWord]))
  obtain ⟨ds5, c5, r5, hp5, hpar5_0, hl5_00, hl5_01, hpc5_oth, hmem5, hhost5, hpub5, hpoll5⟩ :=
    grid_run_wait_2threads q pe0 pe1 (by omega) (by omega) h10 run4
      (by rw [hpc4_nonSender _ (fun p _ => hneParS pe0 p)]; exact h0Clean.1)
      (by rw [hpc4_nonSender _ (fun p _ => hneLaneS pe0 0 p)]; exact h0Clean.2.1)
      (by rw [hpc4_nonSender _ (fun p _ => hneLaneS pe0 1 p)]; exact h0Clean.2.2.1)
      hp4
      (fun hpos => by
        obtain ⟨v, hv, hge⟩ := h0Clean.2.2.2.2.2.2.2 hpos
        refine ⟨v, ?_, by omega⟩
        rw [hmem4_aux _ (hnePrevH hpos pe0 pe0) (hnePrevH hpos pe0 pe1)
          (fun p _ => ⟨(hneW_host q _ p pe0).symm, hnotPay_host q _ p pe0⟩)]
        exact hv)
      (by simp [p10] at hfl4_10; simp [hfl4_10])
      (by rw [hmem4_aux _ (hneCtaH pe0 pe0).1 (hneCtaH pe0 pe1).1
            (fun p _ => ⟨(hneW_perCta q q p pe0).1.symm, (hnotPay_perCta q q p pe0).1⟩)]
          exact h0Clean.2.2.2.2.1)
      (by rw [hmem4_aux _ (hneCtaH pe0 pe0).2 (hneCtaH pe0 pe1).2
            (fun p _ => ⟨(hneW_perCta q q p pe0).2.symm, (hnotPay_perCta q q p pe0).2⟩)]
          exact h0Clean.2.2.2.2.2.1)
      ⟨2, by simp [hhost4_0]⟩
  have run5 := link run4 r5
  have hhost5_0 : c5.mem.cell (hostWord q pe0) = .of .nat 3 := hhost5 2 (by simp [hhost4_0])
  -- 6. wait q pe1 + its 2 lanes
  have hneW01_Cta0 : word q p01 ≠ perCta.entry (waitCtaId q pe0) ∧
      word q p01 ≠ perCta.exit (waitCtaId q pe0) := hneW_perCta q q p01 pe0
  have hfl5_01 : c5.mem.cell (word q p01) = .of .nat (count q) := by
    rw [hmem5 _ hneW01_Cta0.1 hneW01_Cta0.2 (hneW_host q q p01 pe0),
        hoth4 _ (fun e => h10 (congrArg src (word_inj e).2).symm)
          (hneW_host q q p01 (issuer k4 p12)) (hnotPay_word q q p12 p01),
        hoth3 _ (fun e => h10 (congrArg src (word_inj e).2).symm)
          (hneW_host q q p01 (issuer k4 p10)) (hnotPay_word q q p10 p01),
        hoth2 _ (fun e => h12 (congrArg dst (word_inj e).2))
          (hneW_host q q p01 (issuer k4 p02)) (hnotPay_word q q p02 p01)]
    exact hw01_1
  have hneCta01 : perCta.entry (waitCtaId q pe1) ≠ perCta.entry (waitCtaId q pe0) ∧
      perCta.entry (waitCtaId q pe1) ≠ perCta.exit (waitCtaId q pe0) ∧
      perCta.exit (waitCtaId q pe1) ≠ perCta.entry (waitCtaId q pe0) ∧
      perCta.exit (waitCtaId q pe1) ≠ perCta.exit (waitCtaId q pe0) := by
    refine ⟨fun e => h10 (cta_inj (perCta_separated.entry_injective e)).2.1,
      fun e => perCta_separated.distinct (waitCtaId q pe1) (waitCtaId q pe0) e,
      fun e => perCta_separated.distinct (waitCtaId q pe0) (waitCtaId q pe1) e.symm,
      fun e => h10 (cta_inj (perCta_separated.exit_injective e)).2.1⟩
  have hne10_par : parent q pe1 ≠ parent q pe0 := fun e => h10 (cta_inj (Agent.cta.inj e)).2.1
  have hne10_l : ∀ t1 t2, lane q pe1 t1 ≠ lane q pe0 t2 := fun _ _ e =>
    h10 (cta_inj (Agent.thread.inj e).1).2.1
  have hneP_L : ∀ (r1 r2 : PE n l) (t : Nat), parent q r1 ≠ lane q r2 t := fun _ _ _ => by simp [parent, lane]
  obtain ⟨ds6, c6, r6, hp6, hpar6_1, hl6_10, hl6_11, hpc6_oth, hmem6, hhost6, hpub6, hpoll6⟩ :=
    grid_run_wait_2threads q pe1 pe0 (by omega) (by omega) h01 run5
      (by rw [hpc5_oth _ hne10_par (hneP_L pe1 pe0 0) (hneP_L pe1 pe0 1),
              hpc4_nonSender _ (fun p _ => hneParS pe1 p)]; exact h1Clean.1)
      (by rw [hpc5_oth _ (hneP_L pe0 pe1 0).symm (hne10_l 0 0) (hne10_l 0 1),
              hpc4_nonSender _ (fun p _ => hneLaneS pe1 0 p)]; exact h1Clean.2.1)
      (by rw [hpc5_oth _ (hneP_L pe0 pe1 1).symm (hne10_l 1 0) (hne10_l 1 1),
              hpc4_nonSender _ (fun p _ => hneLaneS pe1 1 p)]; exact h1Clean.2.2.1)
      hp5
      (fun hpos => by
        obtain ⟨v, hv, hge⟩ := h1Clean.2.2.2.2.2.2.2 hpos
        refine ⟨v, ?_, by omega⟩
        rw [hmem5 _ (by intro e; exact absurd (congrArg (fun x : Addr => x.region.name) e) (by simp [perCta, hostWord]))
              (by intro e; exact absurd (congrArg (fun x : Addr => x.region.name) e) (by simp [perCta, hostWord]))
              (hnePrevH hpos pe1 pe0),
            hmem4_aux _ (hnePrevH hpos pe1 pe0) (hnePrevH hpos pe1 pe1)
              (fun p _ => ⟨(hneW_host q _ p pe1).symm, hnotPay_host q _ p pe1⟩)]
        exact hv)
      (by simp [p01] at hfl5_01; simp [hfl5_01])
      (by rw [hmem5 _ hneCta01.1 hneCta01.2.1 (hneCtaH pe1 pe0).1,
              hmem4_aux _ (hneCtaH pe1 pe0).1 (hneCtaH pe1 pe1).1
                (fun p _ => ⟨(hneW_perCta q q p pe1).1.symm, (hnotPay_perCta q q p pe1).1⟩)]
          exact h1Clean.2.2.2.2.1)
      (by rw [hmem5 _ hneCta01.2.2.1 hneCta01.2.2.2 (hneCtaH pe1 pe0).2,
              hmem4_aux _ (hneCtaH pe1 pe0).2 (hneCtaH pe1 pe1).2
                (fun p _ => ⟨(hneW_perCta q q p pe1).2.symm, (hnotPay_perCta q q p pe1).2⟩)]
          exact h1Clean.2.2.2.2.2.1)
      ⟨2, by
        rw [hmem5 _ (hneCtaH pe0 pe1).1.symm (hneCtaH pe0 pe1).2.symm hneH01.symm, hhost4_1]; rfl⟩
  have hhost6_1 : c6.mem.cell (hostWord q pe1) = .of .nat 3 := by
    exact hhost6 2 (by rw [hmem5 _ (hneCtaH pe0 pe1).1.symm (hneCtaH pe0 pe1).2.symm hneH01.symm, hhost4_1]; rfl)
  have hhost6_0 : c6.mem.cell (hostWord q pe0) = .of .nat 3 := by
    rw [hmem6 _ (hneCtaH pe1 pe0).1.symm (hneCtaH pe1 pe0).2.symm hneH01]
    exact hhost5_0
  have hrunAll := link (link (link (link (link r1 r2) r3) r4) r5) r6
  refine ⟨_, c6, hrunAll, hp6,
    by rw [hpc6_oth _ hne10_par.symm (hneP_L pe0 pe1 0) (hneP_L pe0 pe1 1)]; exact hpar5_0,
    by rw [hpc6_oth _ (hneP_L pe1 pe0 0).symm (hne10_l 0 0).symm (hne10_l 1 0).symm]; exact hl5_00,
    by rw [hpc6_oth _ (hneP_L pe1 pe0 1).symm (hne10_l 0 1).symm (hne10_l 1 1).symm]; exact hl5_01,
    hpar6_1, hl6_10, hl6_11, ?_, ?_, ?_,
    by rw [hhost6_0]; rfl, by rw [hhost6_1]; rfl, ?_, ?_, ?_, ?_⟩
  · intro p hlt
    rw [hpc6_oth _ (hneParS pe1 p).symm (hneLaneS pe1 0 p).symm (hneLaneS pe1 1 p).symm,
        hpc5_oth _ (hneParS pe0 p).symm (hneLaneS pe0 0 p).symm (hneLaneS pe0 1 p).symm]
    rcases hpairCases p hlt with rfl | rfl | rfl | rfl
    · rw [hpc4, Function.update_of_ne hne12_01.symm, hpc3, Function.update_of_ne hne10_01.symm,
          hpc2, Function.update_of_ne hne01_02.symm, hpc1, Function.update_self]
    · rw [hpc4, Function.update_of_ne hne12_02.symm, hpc3, Function.update_of_ne hne10_02.symm,
          hpc2, Function.update_self]
    · rw [hpc4, Function.update_of_ne hne12_10.symm, hpc3, Function.update_self]
    · rw [hpc4, Function.update_self]
  · intro a hwait hsend
    have h0 := hwait pe0 (by omega)
    have h1 := hwait pe1 (by omega)
    rw [hpc6_oth _ h1.1 h1.2.1 h1.2.2, hpc5_oth _ h0.1 h0.2.1 h0.2.2, hpc4_nonSender _ hsend]
  · rw [hmem6 _ (hneW_perCta q q p02 pe1).1 (hneW_perCta q q p02 pe1).2 (hneW_host q q p02 pe1),
        hmem5 _ (hneW_perCta q q p02 pe0).1 (hneW_perCta q q p02 pe0).2 (hneW_host q q p02 pe0),
        hoth4 _ (fun e => h10 (congrArg src (word_inj e).2).symm)
          (hneW_host q q p02 (issuer k4 p12)) (hnotPay_word q q p12 p02),
        hoth3 _ (fun e => h10 (congrArg src (word_inj e).2).symm)
          (hneW_host q q p02 (issuer k4 p10)) (hnotPay_word q q p10 p02)]
    exact hw02_2
  · intro i
    have hneA : ∀ (r : PE n l), addr width q pe0 pe2 i ≠ hostWord q r ∧
        addr width q pe0 pe2 i ≠ perCta.entry (waitCtaId q r) ∧
        addr width q pe0 pe2 i ≠ perCta.exit (waitCtaId q r) := fun r => by
      refine ⟨?_, ?_, ?_⟩
      all_goals
        intro e
        have h := congrArg (fun x : Addr => x.region.name) e
        simp [addr, bankName, hostWord, perCta] at h; split_ifs at h <;> contradiction
    rw [hmem6 _ (hneA pe1).2.1 (hneA pe1).2.2 (hneA pe1).1,
        hmem5 _ (hneA pe0).2.1 (hneA pe0).2.2 (hneA pe0).1,
        hmem4_aux _ (hneA pe0).1 (hneA pe1).1
          (fun p hlt => ⟨(word_ne_addr q q p width i pe0 pe2).symm, hnotPay_pe2 p i hlt⟩)]
  · intro a hH0 hH1 hEn0 hEx0 hEn1 hEx1 hp
    rw [hmem6 _ hEn1 hEx1 hH1, hmem5 _ hEn0 hEx0 hH0, hmem4_aux _ hH0 hH1 hp]
  · intro q' p'
    rw [hpub6, hpub5, hpub4, hpub3, hpub2, hpub1]
    constructor
    · rintro ((((h0 | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩)
      · exact Or.inl h0
      · exact Or.inr ⟨rfl, by simp [p01, hr0]⟩
      · exact Or.inr ⟨rfl, by simp [p02, hr0]⟩
      · exact Or.inr ⟨rfl, by simp [p10, hr1]⟩
      · exact Or.inr ⟨rfl, by simp [p12, hr1]⟩
    · rintro (h0 | ⟨rfl, hlt⟩)
      · exact Or.inl (Or.inl (Or.inl (Or.inl h0)))
      · rcases hpairCases p' hlt with rfl | rfl | rfl | rfl
        · exact Or.inl (Or.inl (Or.inl (Or.inr ⟨rfl, rfl⟩)))
        · exact Or.inl (Or.inl (Or.inr ⟨rfl, rfl⟩))
        · exact Or.inl (Or.inr ⟨rfl, rfl⟩)
        · exact Or.inr ⟨rfl, rfl⟩
  · intro hnot hp
    rw [hpoll6, hpoll5, hpoll4, hpoll3, hpoll2, hpoll1] at hp
    rcases hp with (hprev | ⟨_, heq⟩) | ⟨_, heq⟩
    · exact hnot hprev
    · exact h12 (congrArg src heq).symm
    · exact h02 (congrArg src heq).symm

/-- **N5a (Class 1b, `WORLD_SIZE = 3, threads = 2`, 1 round)**:
on the actual T03 launch `RoundOrder.Grid.launch` (for BOTH K3 `n = 1, l = 3, k4 = false`
and K4 `n = 3, l = 1, k4 = true`, any `width`, `reach`, `w : CellWrites`),
starting from any valid initialized state (`MarkerZero 1 m`, `Fresh 1 m`), there
exists a reachable run `Run L (L.initial m) cs f` in which **PE 0's entire kernel
completes and retires** (PE 0's waiting parent CTA, both waiting lanes `0, 1`,
and both PE 0 sender CTAs have `pc = none`, and PE 0's local stream counter
`hostWord 0 pe0 = 3 = WORLD_SIZE`), YET:
1. PE 0 NEVER polled PE 2 (`¬ polled 0 p20 f.history`);
2. PE 2 NEVER delivered to PE 0 (`¬ published k4 width 0 p20 f.history`);
3. Every byte of PE 0's received slice for PE 2 (`addr width 0 pe0 pe2 i`) STILL
   holds its stale pre-kernel value `m.cell ...`;
4. Consequently, whenever `width ≥ 1` and PE 0's initial remote slot differs
   from PE 2's input `x`, **`¬ RoundOrder.Grid.Result 1 x f`** at PE 0's return! -/
theorem t03_underthreaded_pe0_early_return (k4 : Bool) (width : Nat)
    (reach : ShmemReach) (w : CellWrites) (m : DistState)
    (zero : MarkerZero (n := if k4 then 3 else 1) (l := if k4 then 1 else 3) 1 m)
    (fresh : Fresh (n := if k4 then 3 else 1) (l := if k4 then 1 else 3) 1 m) :
    let n := if k4 then 3 else 1
    let l := if k4 then 1 else 3
    let L := launch n l 1 k4 width 2 reach w
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by cases k4 <;> decide⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by cases k4 <;> decide⟩
    let p20 : Pair n l := ⟨(pe2, pe0), fun e => by
      have h : rank pe2 = rank pe0 := congrArg rank e
      rw [rank_symm 2 _, rank_symm 0 _] at h; omega⟩
    ∃ cs f,
      Run L (L.initial m) cs f ∧
      f.pending = [] ∧
      f.pc (parent (0 : Fin 1) pe0) = none ∧
      f.pc (lane (0 : Fin 1) pe0 0) = none ∧
      f.pc (lane (0 : Fin 1) pe0 1) = none ∧
      (∀ p : Pair n l, src p = pe0 → f.pc (sender k4 (0 : Fin 1) p) = none) ∧
      (f.mem.cell (hostWord (0 : Fin 1) pe0)).readAs .nat = some 3 ∧
      ¬ polled (0 : Fin 1) p20 f.history ∧
      ¬ published k4 width (0 : Fin 1) p20 f.history ∧
      (∀ i : Fin width, f.mem.cell (addr width (0 : Fin 1) pe0 pe2 i) = m.cell (addr width (0 : Fin 1) pe0 pe2 i)) ∧
      (∀ (x : Source n l width) (i : Fin width),
        (m.cell (addr width (0 : Fin 1) pe0 pe2 i)).readAs .int ≠ some (signedByte (x (dataBank (0 : Fin 1)) pe2 i)) →
        ¬ RoundOrder.Grid.Result 1 x f) := by
  have build : ∀ (n l : Nat) (hW : n * l = 3)
      (hdir : ∀ p : Pair n l, src p = issuer k4 p)
      (zero' : MarkerZero (n := n) (l := l) 1 m)
      (fresh' : Fresh (n := n) (l := l) 1 m),
      let L := launch n l 1 k4 width 2 reach w
      let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by omega⟩
      let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by omega⟩
      let p20 : Pair n l := ⟨(pe2, pe0), fun e => by
        have h : rank pe2 = rank pe0 := congrArg rank e
        rw [rank_symm 2 _, rank_symm 0 _] at h; omega⟩
      ∃ cs f,
        Run L (L.initial m) cs f ∧
        f.pending = [] ∧
        f.pc (parent (0 : Fin 1) pe0) = none ∧
        f.pc (lane (0 : Fin 1) pe0 0) = none ∧
        f.pc (lane (0 : Fin 1) pe0 1) = none ∧
        (∀ p : Pair n l, src p = pe0 → f.pc (sender k4 (0 : Fin 1) p) = none) ∧
        (f.mem.cell (hostWord (0 : Fin 1) pe0)).readAs .nat = some 3 ∧
        ¬ polled (0 : Fin 1) p20 f.history ∧
        ¬ published k4 width (0 : Fin 1) p20 f.history ∧
        (∀ i : Fin width, f.mem.cell (addr width (0 : Fin 1) pe0 pe2 i) = m.cell (addr width (0 : Fin 1) pe0 pe2 i)) ∧
        (∀ (x : Source n l width) (i : Fin width),
          (m.cell (addr width (0 : Fin 1) pe0 pe2 i)).readAs .int ≠ some (signedByte (x (dataBank (0 : Fin 1)) pe2 i)) →
          ¬ RoundOrder.Grid.Result 1 x f) := by
    intro n l hW hdir zero' fresh'
    let L := launch n l 1 k4 width 2 reach w
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by omega⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by omega⟩
    have hr0 : rank pe0 = 0 := rank_symm 0 _
    have hr2 : rank pe2 = 2 := rank_symm 2 _
    obtain ⟨ds, f, run, hp, hpar0, hl00, hl01, _, _, _, hsend, _, _, hH0, _, hstale, _, hpub, hnpoll⟩ :=
      grid_run_pe01_round (n := n) (l := l) (rounds := 1) (width := width) (k4 := k4)
        (reach := reach) (w := w) (m := m) (cs := []) (c := L.initial m)
        0 hW hdir (.nil _) rfl zero' fresh'
        (fun r _ => ⟨initial_parent 0 r, initial_lane 0 r ⟨0, by decide⟩,
          initial_lane 0 r ⟨1, by decide⟩, fun p _ => initial_sender 0 p,
          zero' (.entry 0 r), zero' (.exit 0 r), zero' (.host 0 r), fun hpos => by omega⟩)
    refine ⟨ds, f, run, hp, hpar0, hl00, hl01,
      fun p hs => hsend p (by rw [hs, hr0]; omega), hH0,
      hnpoll (by simp [polled, actual, Launch.initial]),
      fun h => by
        rcases (hpub 0 _).mp h with h0 | ⟨_, hlt⟩
        · simp [published, Launch.initial] at h0
        · simp only [src] at hlt; rw [hr2] at hlt; omega,
      hstale, ?_⟩
    intro x i hne hres
    have hr := hres 0 ⟨0, by omega⟩ ⟨2, by omega⟩ i
    have hs := hstale i
    dsimp only [Launch.initial] at hs
    rw [hs, allGather_apply] at hr
    cases hcell : (m.cell (addr width (0 : Fin 1) (finProdFinEquiv.symm (⟨0, by omega⟩ : Fin (n * l)))
        (finProdFinEquiv.symm (⟨2, by omega⟩ : Fin (n * l))) i)).readAs .int with
    | none => rw [hcell] at hr; simp at hr
    | some z =>
      rw [hcell] at hr
      simp [tensor, input] at hr
      exact hne (by rw [hcell]; exact congrArg some hr)
  cases k4
  · exact build 1 3 (by decide) (fun _ => rfl) zero fresh
  · exact build 3 1 (by decide) (fun p => by
      have heq : (src p).2 = (dst p).2 := Subsingleton.elim _ _
      simp [issuer, heq]) zero fresh

/-! ### 2d. N5b — Permanent stuck run / `¬ CanCompleteFromEveryPrefix` (`rounds = 3`, double-buffered) -/

/-- Stuckness invariant for `rounds = 3`: once `sender k4 0 p02` and `sender k4 2 p02`
have both retired (`pc = none`), `pending` contains neither `packet 0 p02` nor
`packet 2 p02`, `word 0 p02` holds `14`, and PE 2's Call 0 waiting lane 0 is
parked at `pollEv 0 p02` (`EQ 12`), NO subsequent step of `RoundOrder.Grid.launch`
can ever change `word 0 p02` or unblock PE 2's lane 0. -/
private structure StuckInv {n l width threads : Nat} (k4 : Bool)
    (p02 : Pair n l) (lane0 : Agent) (s : Config Nat) : Prop where
  word14 : s.mem.cell (word (0 : Fin 3) p02) = .of .nat 14
  s0done : s.pc (sender k4 (0 : Fin 3) p02) = none
  s2done : s.pc (sender k4 (2 : Fin 3) p02) = none
  noPend : ∀ o ∈ s.pending,
    o.transfer ≠ packet k4 width (0 : Fin 3) p02 ∧
    o.transfer ≠ packet k4 width (2 : Fin 3) p02
  parked : s.pc lane0 = some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2))

private theorem stuckInv_lane_blocked {n l width threads : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {p02 : Pair n l} {lane0 : Agent}
    {s : Config Nat} (inv : StuckInv (width := width) (threads := threads) k4 p02 lane0 s) :
    ∀ u, ¬ step (launch n l 3 k4 width threads reach w) s (.agent lane0) u := by
  intro u st
  cases st with
  | segment pos => rw [inv.parked] at pos; cases pos
  | fire pos _ fg =>
    rw [inv.parked] at pos; cases pos
    have hblock : ∀ m' p' v', ¬ Fire (launch n l 3 k4 width threads reach w) s.toMachine
        ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ m' p' v' := by
      intro m' p' v' hf
      cases hf with
      | wait _ _ _ _ _ old hread hen =>
        change (s.mem.cell (word (0 : Fin 3) p02)).readAs .nat = some old at hread
        rw [inv.word14] at hread
        simp [MemCell.readAs, MemCell.of] at hread
        rw [← hread] at hen
        exact (by decide : (14 : Nat) ≠ 12) hen
    cases fg with
    | cons _ _ _ fire _ => exact hblock _ _ _ fire

private theorem stuckInv_step {n l width threads : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState} {cs : Schedule}
    {p02 : Pair n l} {lane0 : Agent} {s t : Config Nat} {d : Choice}
    (run : Run (launch n l 3 k4 width threads reach w)
      ((launch n l 3 k4 width threads reach w).initial m) cs s)
    (inv : StuckInv (width := width) (threads := threads) k4 p02 lane0 s)
    (st : step (launch n l 3 k4 width threads reach w) s d t) :
    StuckInv (width := width) (threads := threads) k4 p02 lane0 t := by
  cases st with
  | @segment b pc seg mem pos hseg _ _ hrun =>
    have hmemEq : mem = s.mem := by
      rw [hseg] at hrun; cases hrun; rfl
    have hne0 : sender k4 (0 : Fin 3) p02 ≠ b := fun e => by subst e; rw [inv.s0done] at pos; cases pos
    have hne2 : sender k4 (2 : Fin 3) p02 ≠ b := fun e => by subst e; rw [inv.s2done] at pos; cases pos
    have hneL : lane0 ≠ b := fun e => by subst e; rw [inv.parked] at pos; cases pos
    exact
      ⟨hmemEq ▸ inv.word14,
       by simp [Function.update_of_ne hne0, inv.s0done],
       by simp [Function.update_of_ne hne2, inv.s2done],
       inv.noPend,
       by simp [Function.update_of_ne hneL, inv.parked]⟩
  | @fire b h tail k final vs pos _ fg =>
    have hne0 : sender k4 (0 : Fin 3) p02 ≠ b := fun e => by subst e; rw [inv.s0done] at pos; cases pos
    have hne2 : sender k4 (2 : Fin 3) p02 ≠ b := fun e => by subst e; rw [inv.s2done] at pos; cases pos
    have hneL : lane0 ≠ b := fun e => by
      subst e; exact stuckInv_lane_blocked inv _ (step.fire pos (by assumption) fg)
    obtain ⟨rfl, i, hact, hin⟩ := waiting_script run pos
    cases fg with
    | @cons _ _ mem' pend' _ _ _ _ _ _ _ fire tailFg =>
      cases tailFg
      have hcell : mem'.cell (word (0 : Fin 3) p02) = s.mem.cell (word (0 : Fin 3) p02) :=
        fire_frame hin fire (word_packet 0 p02)
      refine
        ⟨hcell.trans inv.word14,
         by simp [Function.update_of_ne hne0, inv.s0done],
         by simp [Function.update_of_ne hne2, inv.s2done],
         ?_,
         by simp [Function.update_of_ne hneL, inv.parked]⟩
      intro o ho
      cases fire with
      | load | store | update | bump | discardAdd | fence | wait =>
        exact inv.noPend o ho
      | initiate tr _ =>
        rcases List.mem_cons.mp ho with rfl | hold
        · obtain ⟨q', p', rfl, _, rfl⟩ := emits_contains_packet hin rfl
          constructor <;> (intro heq; obtain ⟨rfl, rfl⟩ := packet_inj heq)
          · exact hne0 hact.symm
          · exact hne2 hact.symm
        · exact inv.noPend o hold
  | @deliver pre post o z old hpendEq hcomp _ =>
    have hoMem : o ∈ s.pending := by rw [hpendEq]; simp
    obtain ⟨q', p', _, htr⟩ := pending_packet run hoMem
    have hne02 := inv.noPend o hoMem
    have hneW : word q' p' ≠ word (0 : Fin 3) p02 := by
      intro heq
      obtain ⟨hbank, rfl⟩ := word_inj heq
      fin_cases q'
      · exact hne02.1 htr
      · simp [flagBank] at hbank
      · exact hne02.2 htr
    have hcompEq : z = signal q' p' := by rw [htr] at hcomp; exact Option.some.inj hcomp.symm
    have hcell : (deliverMemory w s.toMachine o z old).cell (word (0 : Fin 3) p02) =
        s.mem.cell (word (0 : Fin 3) p02) := by
      subst z
      simp only [deliverMemory, bumpMem, signal, htr, packet]
      rw [w.read_other _ _ _ _ hneW.symm]
      have hnotPay : word (0 : Fin 3) p02 ∉ payload width q' (dst p') (src p') := by
        intro hm
        obtain ⟨i, _, heq⟩ := List.mem_map.mp hm
        exact word_ne_addr (0 : Fin 3) q' p02 width i (dst p') (src p') heq.symm
      have hfold : ∀ (xs : List Addr) (vs : List MemCell) (st : DistState),
          word (0 : Fin 3) p02 ∉ xs →
          ((xs.zip vs).foldl (fun acc (p, v) => w.put acc p v) st).cell (word (0 : Fin 3) p02) =
            st.cell (word (0 : Fin 3) p02) := by
        intro xs
        induction xs with
        | nil => intro vs st _; simp
        | cons x xs ih =>
          intro vs st hna
          cases vs with
          | nil => simp
          | cons v vs =>
            simp only [List.zip_cons_cons, List.foldl_cons]
            rw [ih vs _ (fun hm => hna (.tail _ hm))]
            exact w.read_other _ _ _ _ (fun heq => hna (heq ▸ .head _))
      exact hfold _ _ _ hnotPay
    refine ⟨hcell.trans inv.word14, inv.s0done, inv.s2done, ?_, inv.parked⟩
    intro u hu
    apply inv.noPend u
    rw [hpendEq]
    rcases List.mem_append.mp hu with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (.tail _ h)

private theorem stuckInv_run {n l width threads : Nat} {k4 : Bool}
    {reach : ShmemReach} {w : CellWrites} {m : DistState} {cs ds : Schedule}
    {p02 : Pair n l} {lane0 : Agent} {s g : Config Nat}
    (run : Run (launch n l 3 k4 width threads reach w)
      ((launch n l 3 k4 width threads reach w).initial m) cs s)
    (inv : StuckInv (width := width) (threads := threads) k4 p02 lane0 s)
    (more : Run (launch n l 3 k4 width threads reach w) s ds g) :
    StuckInv (width := width) (threads := threads) k4 p02 lane0 g := by
  induction more generalizing cs with
  | nil => exact inv
  | cons st _ ih => exact ih (run_snoc run st) (stuckInv_step run inv st)

/-- **N5b (Class 1b, permanent stuck run in 3 double-buffered calls when `WORLD_SIZE = 3 > 2 = threads`)**:
on the actual T03 launch `RoundOrder.Grid.launch` with `rounds = 3` (reusing
`flag0`/`flag1` by parity, matching `03-inter-node-allgather.py:103,185,277`)
and `threads = 2 < 3 = WORLD_SIZE` (for BOTH K3 `n = 1, l = 3, k4 = false` and K4
`n = 3, l = 1, k4 = true`, any `width`, `reach`, `w : CellWrites`, and any valid
`MarkerZero 3 m`, `Fresh 3 m`):
1. Because PE 0 and PE 1 lack a waiting lane for PE 2 (`2 ≥ threads`), PE 0 and
   PE 1 finish Calls 0 and 1 without waiting for PE 2, and PE 0 delivers Call 2's
   `SET 14` onto PE 2's `flag0[0]` slot (`word 0 p02 = word 2 p02`), overwriting
   Call 0's `12` with `14` while PE 2's Call 0 waiting lane 0 is parked at
   `EQ 12`.
2. From the reached configuration `stuck`, for EVERY future continuation
   `Run L stuck ds g`:
   - `g.mem.cell (word 0 p02) = .of .nat 14`,
   - PE 2's Call 0 waiting lane 0 remains parked at `EQ 12`,
   - PE 2's Call 0 waiting lane 0 is permanently blocked (`∀ u, ¬ step L g (.agent lane0) u`),
   - and `¬ Complete g`. -/
theorem t03_underthreaded_doublebuf_stuck (k4 : Bool) (width : Nat)
    (reach : ShmemReach) (w : CellWrites) (m : DistState)
    (zero : MarkerZero (n := if k4 then 3 else 1) (l := if k4 then 1 else 3) 3 m)
    (fresh : Fresh (n := if k4 then 3 else 1) (l := if k4 then 1 else 3) 3 m) :
    let n := if k4 then 3 else 1
    let l := if k4 then 1 else 3
    let L := launch n l 3 k4 width 2 reach w
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by cases k4 <;> decide⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by cases k4 <;> decide⟩
    let p02 : Pair n l := ⟨(pe0, pe2), fun e => by
      have h : rank pe0 = rank pe2 := congrArg rank e
      rw [rank_symm 0 _, rank_symm 2 _] at h; omega⟩
    let lane0 : Agent := lane (0 : Fin 3) pe2 0
    ∃ cs stuck,
      Run L (L.initial m) cs stuck ∧
      stuck.mem.cell (word (0 : Fin 3) p02) = .of .nat 14 ∧
      stuck.pc lane0 = some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2)) ∧
      ∀ ds g, Run L stuck ds g →
        g.mem.cell (word (0 : Fin 3) p02) = .of .nat 14 ∧
        g.pc lane0 = some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2)) ∧
        (∀ u, ¬ step L g (.agent lane0) u) ∧
        ¬ Complete g := by
  -- Shared construction for (n, l) with n * l = 3 and all sends direct
  have build : ∀ (n l : Nat) (hW : n * l = 3) (hdir : ∀ p : Pair n l, src p = issuer k4 p)
      (zero' : MarkerZero (n := n) (l := l) 3 m)
      (fresh' : Fresh (n := n) (l := l) 3 m),
      let L := launch n l 3 k4 width 2 reach w
      let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by omega⟩
      let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by omega⟩
      let p02 : Pair n l := ⟨(pe0, pe2), fun e => by
        have h : rank pe0 = rank pe2 := congrArg rank e
        rw [rank_symm 0 _, rank_symm 2 _] at h; omega⟩
      let lane0 : Agent := lane (0 : Fin 3) pe2 0
      ∃ cs stuck,
        Run L (L.initial m) cs stuck ∧
        stuck.mem.cell (word (0 : Fin 3) p02) = .of .nat 14 ∧
        stuck.pc lane0 = some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2)) ∧
        ∀ ds g, Run L stuck ds g →
          g.mem.cell (word (0 : Fin 3) p02) = .of .nat 14 ∧
          g.pc lane0 = some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2)) ∧
          (∀ u, ¬ step L g (.agent lane0) u) ∧
          ¬ Complete g := by
    intro n l hW hdir zero' fresh'
    let L := launch n l 3 k4 width 2 reach w
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by omega⟩
    let pe1 : PE n l := finProdFinEquiv.symm ⟨1, by omega⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by omega⟩
    have hr0 : rank pe0 = 0 := rank_symm 0 _
    have hr1 : rank pe1 = 1 := rank_symm 1 _
    have hr2 : rank pe2 = 2 := rank_symm 2 _
    have h02 : pe0 ≠ pe2 := fun e => by have := congrArg rank e; omega
    let p02 : Pair n l := ⟨(pe0, pe2), h02⟩
    let lane0 : Agent := lane (0 : Fin 3) pe2 0
    have hpe01 : ∀ r : PE n l, rank r < 2 → r = pe0 ∨ r = pe1 := by
      intro r hlt
      rcases (show rank r = 0 ∨ rank r = 1 by omega) with h | h
      · exact Or.inl (rank_inj (h.trans hr0.symm))
      · exact Or.inr (rank_inj (h.trans hr1.symm))
    have hneHostQ : ∀ (q1 q2 : Fin 3) (r1 r2 : PE n l), q1 ≠ q2 → hostWord q1 r1 ≠ hostWord q2 r2 := by
      intro q1 q2 r1 r2 hne e; exact hne (Fin.ext (congrArg Addr.offset e))
    have hneCtaQ : ∀ (q1 q2 : Fin 3) (r1 r2 : PE n l), q1 ≠ q2 →
        perCta.entry (waitCtaId q1 r1) ≠ perCta.entry (waitCtaId q2 r2) ∧
        perCta.entry (waitCtaId q1 r1) ≠ perCta.exit (waitCtaId q2 r2) ∧
        perCta.exit (waitCtaId q1 r1) ≠ perCta.entry (waitCtaId q2 r2) ∧
        perCta.exit (waitCtaId q1 r1) ≠ perCta.exit (waitCtaId q2 r2) := by
      intro q1 q2 r1 r2 hne
      exact
        ⟨fun e => hne (cta_inj (perCta_separated.entry_injective e)).1,
         perCta_separated.distinct _ _,
         (perCta_separated.distinct _ _).symm,
         fun e => hne (cta_inj (perCta_separated.exit_injective e)).1⟩
    have hneCtaPE : ∀ (q1 q2 : Fin 3) (r1 r2 : PE n l), r1 ≠ r2 →
        perCta.entry (waitCtaId q1 r1) ≠ perCta.entry (waitCtaId q2 r2) ∧
        perCta.entry (waitCtaId q1 r1) ≠ perCta.exit (waitCtaId q2 r2) ∧
        perCta.exit (waitCtaId q1 r1) ≠ perCta.entry (waitCtaId q2 r2) ∧
        perCta.exit (waitCtaId q1 r1) ≠ perCta.exit (waitCtaId q2 r2) := by
      intro q1 q2 r1 r2 hne
      exact
        ⟨fun e => hne (cta_inj (perCta_separated.entry_injective e)).2.1,
         perCta_separated.distinct _ _,
         (perCta_separated.distinct _ _).symm,
         fun e => hne (cta_inj (perCta_separated.exit_injective e)).2.1⟩
    have hneCtaHost : ∀ (q1 q2 : Fin 3) (r1 r2 : PE n l),
        perCta.entry (waitCtaId q1 r1) ≠ hostWord q2 r2 ∧
        perCta.exit (waitCtaId q1 r1) ≠ hostWord q2 r2 := by
      intro q1 q2 r1 r2
      constructor <;> (intro e; exact absurd (congrArg (fun x : Addr => x.region.name) e) (by simp [perCta, hostWord]))
    have hneHostWord : ∀ (q1 q2 : Fin 3) (r : PE n l) (p : Pair n l),
        hostWord q1 r ≠ word q2 p := by
      intro q1 q2 r p e
      have h := congrArg (fun x : Addr => x.region.name) e
      simp [hostWord, word, bankName] at h; split_ifs at h <;> contradiction
    have hneCtaWord : ∀ (q1 q2 : Fin 3) (r : PE n l) (p : Pair n l),
        perCta.entry (waitCtaId q1 r) ≠ word q2 p ∧ perCta.exit (waitCtaId q1 r) ≠ word q2 p := by
      intro q1 q2 r p
      constructor
      all_goals
        intro e
        have h := congrArg (fun x : Addr => x.region.name) e
        simp [perCta, word, bankName] at h; split_ifs at h <;> contradiction
    have hnotPayHost : ∀ (q1 q2 : Fin 3) (r : PE n l) (p : Pair n l),
        hostWord q1 r ∉ payload width q2 (dst p) (src p) := by
      intro q1 q2 r p hm
      obtain ⟨_, _, heq⟩ := List.mem_map.mp hm
      have h := congrArg (fun x : Addr => x.region.name) heq
      simp [hostWord, addr, bankName] at h; split_ifs at h <;> contradiction
    have hnotPayCta : ∀ (q1 q2 : Fin 3) (r : PE n l) (p : Pair n l),
        perCta.entry (waitCtaId q1 r) ∉ payload width q2 (dst p) (src p) ∧
        perCta.exit (waitCtaId q1 r) ∉ payload width q2 (dst p) (src p) := by
      intro q1 q2 r p
      constructor
      all_goals
        intro hm
        obtain ⟨_, _, heq⟩ := List.mem_map.mp hm
        have h := congrArg (fun x : Addr => x.region.name) heq
        simp [perCta, addr, bankName] at h; split_ifs at h <;> contradiction
    have hnotPayWord : ∀ (q1 q2 : Fin 3) (p b : Pair n l),
        word q1 b ∉ payload width q2 (dst p) (src p) := by
      intro q1 q2 p b hm
      obtain ⟨i, _, heq⟩ := List.mem_map.mp hm
      exact word_ne_addr q1 q2 b width i (dst p) (src p) heq.symm
    have hneWord01 : ∀ (p b : Pair n l), word (1 : Fin 3) b ≠ word (0 : Fin 3) p := by
      intro p b e
      have h := congrArg (fun x : Addr => x.region.name) e
      simp [word, bankName, count] at h
    have hneWord21 : ∀ (p b : Pair n l), word (2 : Fin 3) b ≠ word (1 : Fin 3) p := by
      intro p b e
      have h := congrArg (fun x : Addr => x.region.name) e
      simp [word, bankName, count] at h
    have hword20 : word (2 : Fin 3) p02 = word (0 : Fin 3) p02 := by
      simp [word, bankName, count]
    -- Phase 1: Call 0 on PE 0 and PE 1
    obtain ⟨ds1, c1, r1, hp1, _, _, _, _, _, _, hsend1, hpc1_oth, hw0_1, hH0_1, hH1_1, _, hmem1, _, _⟩ :=
      grid_run_pe01_round (n := n) (l := l) (rounds := 3) (width := width) (k4 := k4)
        (reach := reach) (w := w) (m := m) (cs := []) (c := L.initial m)
        0 hW hdir (.nil _) rfl zero' fresh'
        (fun r _ => ⟨initial_parent 0 r, initial_lane 0 r ⟨0, by decide⟩,
          initial_lane 0 r ⟨1, by decide⟩, fun p _ => initial_sender 0 p,
          zero' (.entry 0 r), zero' (.exit 0 r), zero' (.host 0 r), fun hpos => by omega⟩)
    -- Phase 2: Call 1 on PE 0 and PE 1
    have hneRoundA : ∀ (q1 q2 : Fin 3), q1 ≠ q2 → ∀ (r1 r2 : PE n l) (t1 t2 : Nat) (p1 p2 : Pair n l),
        parent q1 r1 ≠ parent q2 r2 ∧ parent q1 r1 ≠ lane q2 r2 t2 ∧ parent q1 r1 ≠ sender k4 q2 p2 ∧
        lane q1 r1 t1 ≠ parent q2 r2 ∧ lane q1 r1 t1 ≠ lane q2 r2 t2 ∧ lane q1 r1 t1 ≠ sender k4 q2 p2 ∧
        sender k4 q1 p1 ≠ parent q2 r2 ∧ sender k4 q1 p1 ≠ lane q2 r2 t2 ∧ sender k4 q1 p1 ≠ sender k4 q2 p2 := by
      intro q1 q2 hne r1 r2 t1 t2 p1 p2
      refine ⟨fun e => hne (cta_inj (Agent.cta.inj e)).1, by simp [parent, lane],
        fun e => hne (cta_inj (Agent.cta.inj e)).1, by simp [lane, parent],
        fun e => hne (cta_inj (Agent.thread.inj e).1).1, by simp [lane, sender],
        fun e => hne (cta_inj (Agent.cta.inj e)).1, by simp [sender, lane],
        fun e => hne (cta_inj (Agent.cta.inj e)).1⟩
    have hq10 : (1 : Fin 3) ≠ (0 : Fin 3) := by decide
    have hq20 : (2 : Fin 3) ≠ (0 : Fin 3) := by decide
    have hq21 : (2 : Fin 3) ≠ (1 : Fin 3) := by decide
    obtain ⟨ds2, c2, r2, hp2, _, _, _, _, _, _, hsend2, hpc2_oth, _, hH0_2, _, _, hmem2, _, _⟩ :=
      grid_run_pe01_round (n := n) (l := l) (rounds := 3) (width := width) (k4 := k4)
        (reach := reach) (w := w) (m := m) (cs := ds1) (c := c1)
        1 hW hdir r1 hp1 zero' fresh'
        (fun r hlt => by
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · rw [hpc1_oth _ (fun r' _ => ⟨(hneRoundA 1 0 hq10 r r' 0 0 p02 p02).1,
              (hneRoundA 1 0 hq10 r r' 0 0 p02 p02).2.1, (hneRoundA 1 0 hq10 r r' 0 1 p02 p02).2.1⟩)
              (fun p _ => (hneRoundA 1 0 hq10 r pe0 0 0 p02 p).2.2.1)]
            exact initial_parent 1 r
          · rw [hpc1_oth _ (fun r' _ => ⟨(hneRoundA 1 0 hq10 r r' 0 0 p02 p02).2.2.2.1,
              (hneRoundA 1 0 hq10 r r' 0 0 p02 p02).2.2.2.2.1, (hneRoundA 1 0 hq10 r r' 0 1 p02 p02).2.2.2.2.1⟩)
              (fun p _ => (hneRoundA 1 0 hq10 r pe0 0 0 p02 p).2.2.2.2.2.1)]
            exact initial_lane 1 r ⟨0, by decide⟩
          · rw [hpc1_oth _ (fun r' _ => ⟨(hneRoundA 1 0 hq10 r r' 1 0 p02 p02).2.2.2.1,
              (hneRoundA 1 0 hq10 r r' 1 0 p02 p02).2.2.2.2.1, (hneRoundA 1 0 hq10 r r' 1 1 p02 p02).2.2.2.2.1⟩)
              (fun p _ => (hneRoundA 1 0 hq10 r pe0 1 0 p02 p).2.2.2.2.2.1)]
            exact initial_lane 1 r ⟨1, by decide⟩
          · intro p _
            rw [hpc1_oth _ (fun r' _ => ⟨(hneRoundA 1 0 hq10 r r' 0 0 p p02).2.2.2.2.2.2.1,
              (hneRoundA 1 0 hq10 r r' 0 0 p p02).2.2.2.2.2.2.2.1,
              (hneRoundA 1 0 hq10 r r' 0 1 p p02).2.2.2.2.2.2.2.1⟩)
              (fun p' _ => (hneRoundA 1 0 hq10 r pe0 0 0 p p').2.2.2.2.2.2.2.2)]
            exact initial_sender 1 p
          · rw [hmem1 _ (hneCtaHost 1 0 r pe0).1 (hneCtaHost 1 0 r pe1).1
              (hneCtaQ 1 0 r pe0 hq10).1 (hneCtaQ 1 0 r pe0 hq10).2.1
              (hneCtaQ 1 0 r pe1 hq10).1 (hneCtaQ 1 0 r pe1 hq10).2.1
              (fun p _ => ⟨(hneCtaWord 1 0 r p).1, (hnotPayCta 1 0 r p).1⟩)]
            exact zero' (.entry 1 r)
          · rw [hmem1 _ (hneCtaHost 1 0 r pe0).2 (hneCtaHost 1 0 r pe1).2
              (hneCtaQ 1 0 r pe0 hq10).2.2.1 (hneCtaQ 1 0 r pe0 hq10).2.2.2
              (hneCtaQ 1 0 r pe1 hq10).2.2.1 (hneCtaQ 1 0 r pe1 hq10).2.2.2
              (fun p _ => ⟨(hneCtaWord 1 0 r p).2, (hnotPayCta 1 0 r p).2⟩)]
            exact zero' (.exit 1 r)
          · rw [hmem1 _ (hneHostQ 1 0 r pe0 hq10) (hneHostQ 1 0 r pe1 hq10)
              (hneCtaHost 0 1 pe0 r).1.symm (hneCtaHost 0 1 pe0 r).2.symm
              (hneCtaHost 0 1 pe1 r).1.symm (hneCtaHost 0 1 pe1 r).2.symm
              (fun p _ => ⟨hneHostWord 1 0 r p, hnotPayHost 1 0 r p⟩)]
            exact zero' (.host 1 r)
          · intro _
            rcases hpe01 r hlt with rfl | rfl
            · exact ⟨3, hH0_1, le_refl _⟩
            · exact ⟨3, hH1_1, le_refl _⟩)
    have run2 := link r1 r2
    -- Phase 3: Call 2 put from PE 0 to PE 2 (overwrites word 0 p02 = word 2 p02 from 12 to 14!)
    have hpc2_s2 : c2.pc (sender k4 (2 : Fin 3) p02) = some (.ready 0) := by
      rw [hpc2_oth _ (fun r' _ => ⟨(hneRoundA 2 1 hq21 pe0 r' 0 0 p02 p02).2.2.2.2.2.2.1,
          (hneRoundA 2 1 hq21 pe0 r' 0 0 p02 p02).2.2.2.2.2.2.2.1,
          (hneRoundA 2 1 hq21 pe0 r' 0 1 p02 p02).2.2.2.2.2.2.2.1⟩)
          (fun p' _ => (hneRoundA 2 1 hq21 pe0 pe0 0 0 p02 p').2.2.2.2.2.2.2.2),
        hpc1_oth _ (fun r' _ => ⟨(hneRoundA 2 0 hq20 pe0 r' 0 0 p02 p02).2.2.2.2.2.2.1,
          (hneRoundA 2 0 hq20 pe0 r' 0 0 p02 p02).2.2.2.2.2.2.2.1,
          (hneRoundA 2 0 hq20 pe0 r' 0 1 p02 p02).2.2.2.2.2.2.2.1⟩)
          (fun p' _ => (hneRoundA 2 0 hq20 pe0 pe0 0 0 p02 p').2.2.2.2.2.2.2.2)]
      exact initial_sender 2 p02
    have hw0_2 : c2.mem.cell (word (0 : Fin 3) p02) = .of .nat 12 := by
      rw [hmem2 _ (hneHostWord 1 0 pe0 p02).symm (hneHostWord 1 0 pe1 p02).symm
        (hneCtaWord 1 0 pe0 p02).1.symm (hneCtaWord 1 0 pe0 p02).2.symm
        (hneCtaWord 1 0 pe1 p02).1.symm (hneCtaWord 1 0 pe1 p02).2.symm
        (fun b _ => ⟨(hneWord01 p02 b).symm, hnotPayWord 0 1 b p02⟩)]
      exact hw0_1
    have hhost2_2 : (c2.mem.cell (hostWord (2 : Fin 3) pe0)).readAs .nat = some 0 := by
      rw [hmem2 _ (hneHostQ 2 1 pe0 pe0 hq21) (hneHostQ 2 1 pe0 pe1 hq21)
        (hneCtaHost 1 2 pe0 pe0).1.symm (hneCtaHost 1 2 pe0 pe0).2.symm
        (hneCtaHost 1 2 pe1 pe0).1.symm (hneCtaHost 1 2 pe1 pe0).2.symm
        (fun b _ => ⟨hneHostWord 2 1 pe0 b, hnotPayHost 2 1 pe0 b⟩),
        hmem1 _ (hneHostQ 2 0 pe0 pe0 hq20) (hneHostQ 2 0 pe0 pe1 hq20)
        (hneCtaHost 0 2 pe0 pe0).1.symm (hneCtaHost 0 2 pe0 pe0).2.symm
        (hneCtaHost 0 2 pe1 pe0).1.symm (hneCtaHost 0 2 pe1 pe0).2.symm
        (fun b _ => ⟨hneHostWord 2 0 pe0 b, hnotPayHost 2 0 pe0 b⟩)]
      exact zero' (.host 2 pe0)
    obtain ⟨ds3, c3, r3, hp3, hpc3, hw2_3, hoth3, _, _, _⟩ :=
      grid_run_direct_put (2 : Fin 3) p02 (hdir p02) run2 hpc2_s2 hp2
        (fun _ => ⟨3, by simpa [← hdir p02] using hH0_2, by omega⟩)
        ⟨0, by simpa [← hdir p02] using hhost2_2⟩
    have run3 := link run2 r3
    -- Phase 4: Advance PE 2's Call 0 parent CTA through ctaEntry, then advance PE 2's Call 0 lane 0
    -- through threadEntry and one segment step so it parks right at `EQ 12` on `word 0 p02`!
    have hpe2Ne01 : ∀ r : PE n l, rank r < 2 → pe2 ≠ r := fun r hlt e => by rw [← e, hr2] at hlt; omega
    have hpc3_par2 : c3.pc (parent (0 : Fin 3) pe2) = some (.ready 0) := by
      rw [hpc3, Function.update_of_ne (hneRoundA 0 2 hq20.symm pe2 pe0 0 0 p02 p02).2.2.1,
          hpc2_oth (parent (0 : Fin 3) pe2) (fun r' _ => ⟨(hneRoundA 0 1 hq10.symm pe2 r' 0 0 p02 p02).1,
            (hneRoundA 0 1 hq10.symm pe2 r' 0 0 p02 p02).2.1,
            (hneRoundA 0 1 hq10.symm pe2 r' 0 1 p02 p02).2.1⟩)
            (fun p' _ => (hneRoundA 0 1 hq10.symm pe2 pe0 0 0 p02 p').2.2.1),
          hpc1_oth (parent (0 : Fin 3) pe2) (fun r' hlt => ⟨fun e => hpe2Ne01 r' hlt (cta_inj (Agent.cta.inj e)).2.1,
            by simp [parent, lane], by simp [parent, lane]⟩)
            (fun p' _ e => sender_ne_wait k4 0 0 p' pe2 (Agent.cta.inj e).symm)]
      exact initial_parent 0 pe2
    have hpc3_l2 : c3.pc lane0 = some (.ready 0) := by
      rw [hpc3, Function.update_of_ne (by simp [lane0, lane, sender]),
          hpc2_oth lane0 (fun r' _ => ⟨by simp [lane0, lane, parent],
            (hneRoundA 0 1 hq10.symm pe2 r' 0 0 p02 p02).2.2.2.2.1,
            (hneRoundA 0 1 hq10.symm pe2 r' 0 1 p02 p02).2.2.2.2.1⟩)
            (fun _ _ => by simp [lane0, lane, sender]),
          hpc1_oth lane0 (fun r' hlt => ⟨by simp [lane0, lane, parent],
            fun e => hpe2Ne01 r' hlt (cta_inj (Agent.thread.inj e).1).2.1,
            fun e => hpe2Ne01 r' hlt (cta_inj (Agent.thread.inj e).1).2.1⟩)
            (fun _ _ => by simp [lane0, lane, sender])]
      exact initial_lane 0 pe2 ⟨0, by decide⟩
    have hzeroEn2 : (c3.mem.cell (perCta.entry (waitCtaId (0 : Fin 3) pe2))).readAs .nat = some 0 := by
      rw [hoth3 _ (hneCtaWord 0 2 pe2 p02).1 (hneCtaHost 0 2 pe2 (issuer k4 p02)).1 (hnotPayCta 0 2 pe2 p02).1,
          hmem2 _ (hneCtaHost 0 1 pe2 pe0).1 (hneCtaHost 0 1 pe2 pe1).1
            (hneCtaQ 0 1 pe2 pe0 hq10.symm).1 (hneCtaQ 0 1 pe2 pe0 hq10.symm).2.1
            (hneCtaQ 0 1 pe2 pe1 hq10.symm).1 (hneCtaQ 0 1 pe2 pe1 hq10.symm).2.1
            (fun b _ => ⟨(hneCtaWord 0 1 pe2 b).1, (hnotPayCta 0 1 pe2 b).1⟩),
          hmem1 _ (hneCtaHost 0 0 pe2 pe0).1 (hneCtaHost 0 0 pe2 pe1).1
            (hneCtaPE 0 0 pe2 pe0 (hpe2Ne01 pe0 (by omega))).1
            (hneCtaPE 0 0 pe2 pe0 (hpe2Ne01 pe0 (by omega))).2.1
            (hneCtaPE 0 0 pe2 pe1 (hpe2Ne01 pe1 (by omega))).1
            (hneCtaPE 0 0 pe2 pe1 (hpe2Ne01 pe1 (by omega))).2.1
            (fun b _ => ⟨(hneCtaWord 0 0 pe2 b).1, (hnotPayCta 0 0 pe2 b).1⟩)]
      exact zero' (.entry 0 pe2)
    have hceAcc2 : (ctaEntry perCta (waitCtaId (0 : Fin 3) pe2)).AccessibleBy L.symm (parent (0 : Fin 3) pe2) := by
      intro _ _ _ h; simp [ctaEntry, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, parent, Agent.cta?, Agent.within, perCta]
    have hgetEn : (emits k4 width (Role.wait (threads := 2) (0 : Fin 3) pe2))[0]? =
        some ⟨parent (0 : Fin 3) pe2, ctaEntry perCta (waitCtaId (0 : Fin 3) pe2), .noValue⟩ := by
      simp [emits, gate]
    have r4 := grid_do_emit (.wait (0 : Fin 3) pe2) run3 hpc3_par2 hgetEn rfl hceAcc2 hp3
      (Fire.bump _ _ 0 (fun _ => by simpa [Machine.count?] using hzeroEn2))
    let c4 : Config Nat :=
      { mem := bumpMem w c3.mem ⟨.word (perCta.entry (waitCtaId (0 : Fin 3) pe2)), .add, 1, .atomic .cta .release⟩ 0
        history := (c3.history ++ [Occurrence.segment (parent (0 : Fin 3) pe2) ∅ ∅]) ++
          [Occurrence.issued (parent (0 : Fin 3) pe2) ⟨parent (0 : Fin 3) pe2, ctaEntry perCta (waitCtaId (0 : Fin 3) pe2), .noValue⟩]
        pending := []
        pc := Function.update c3.pc (parent (0 : Fin 3) pe2) (some (.ready 1)) }
    have r4' : Run L c3 _ c4 := r4
    have run4 := link run3 r4'
    have hEn2_4 : (c4.mem.cell (perCta.entry (waitCtaId (0 : Fin 3) pe2))).readAs .nat = some 1 := by
      simp [c4, bumpMem, SignalOp.apply, CellWrites.read_same]
    have hteAcc2 : (threadEntry perCta (waitCtaId (0 : Fin 3) pe2) 1).AccessibleBy L.symm lane0 := by
      intro _ _ _ h; simp [threadEntry, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩
      simp [AccessibleAt, Accessible, lane0, lane, Agent.cta?, Agent.within, perCta]
    have hpc4_l2 : c4.pc lane0 = some (.ready 0) := by
      dsimp only [c4]
      rw [Function.update_of_ne (by simp [lane0, lane, parent])]
      exact hpc3_l2
    have hgetTe : (emits k4 width (Role.poll (threads := 2) (0 : Fin 3) pe2 (0 : Fin 2)))[0]? =
        some ⟨lane0, threadEntry perCta (waitCtaId (0 : Fin 3) pe2) 1, .noValue⟩ := by
      simp [emits, lane0]
    have r5 := grid_do_emit (.poll (0 : Fin 3) pe2 (0 : Fin 2)) run4 hpc4_l2 hgetTe rfl hteAcc2 rfl
      (Fire.wait _ _ _ _ _ 1 (by simpa [Machine.count?] using hEn2_4) (le_refl _))
    let c5 : Config Nat :=
      { mem := c4.mem
        history := (c4.history ++ [Occurrence.segment lane0 ∅ ∅]) ++
          [Occurrence.issued lane0 ⟨lane0, threadEntry perCta (waitCtaId (0 : Fin 3) pe2) 1, .noValue⟩]
        pending := []
        pc := Function.update c4.pc lane0 (some (.ready 1)) }
    have r5' : Run L c4 _ c5 := r5
    have run5 := link run4 r5'
    -- Final segment step on `lane0` parks it at `pollEv 0 p02` (`EQ 12`)
    have hlp2 : lanePoll (0 : Fin 3) pe2 0 = [⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩] := by
      have h := lanePoll_of_pair (0 : Fin 3) p02
      simpa [p02, hr0, lane0] using h
    have hgetPoll : (emits k4 width (Role.poll (threads := 2) (0 : Fin 3) pe2 (0 : Fin 2)))[1]? =
        some ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ := by
      simp [emits, hlp2]
    have s6 := grid_step_seg (n := n) (l := l) (rounds := 3) (threads := 2)
      (width := width) (k4 := k4) (reach := reach) (w := w) (c := c5) (a := lane0) (pc := 1)
      (by simp [c5])
    have hnext6 : ((L.program lane0).next 1 c5.mem).cursor =
        some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2)) := by
      have hact : actor k4 (Role.poll (threads := 2) (0 : Fin 3) pe2 (0 : Fin 2)) = lane0 := rfl
      rw [← hact]
      simp [L, launch, script_actor, hgetPoll, Next.cursor]
      exact hact.symm
    let stuck : Config Nat :=
      { c5 with
        history := c5.history ++ [Occurrence.segment lane0 ∅ ∅]
        pc := Function.update c5.pc lane0
          (some (.waiting ⟨lane0, pollEv (0 : Fin 3) p02, .noValue⟩ [] (fun _ => 2))) }
    have s6' : step L c5 (.agent lane0) stuck := by simpa [L, stuck, hnext6] using s6
    have runStuck : Run L (L.initial m) _ stuck := run_snoc run5 s6'
    have hword14 : stuck.mem.cell (word (0 : Fin 3) p02) = .of .nat 14 := by
      change (bumpMem w c3.mem _ 0).cell (word (0 : Fin 3) p02) = .of .nat 14
      simp only [bumpMem]
      rw [w.read_other _ _ _ _ (hneCtaWord 0 0 pe2 p02).1.symm, ← hword20]
      exact hw2_3
    have hs0done : stuck.pc (sender k4 (0 : Fin 3) p02) = none := by
      have hneL : sender k4 (0 : Fin 3) p02 ≠ lane0 := by simp [sender, lane0, lane]
      have hneP : sender k4 (0 : Fin 3) p02 ≠ parent 0 pe2 := fun e =>
        sender_ne_wait k4 0 0 p02 pe2 (Agent.cta.inj e)
      have hneS2 : sender k4 (0 : Fin 3) p02 ≠ sender k4 2 p02 :=
        (hneRoundA 0 2 hq20.symm pe0 pe0 0 0 p02 p02).2.2.2.2.2.2.2.2
      simp only [stuck, c5, c4, Function.update_of_ne hneL, Function.update_of_ne hneP]
      rw [hpc3, Function.update_of_ne hneS2,
          hpc2_oth _ (fun r' _ => ⟨(hneRoundA 0 1 hq10.symm pe0 r' 0 0 p02 p02).2.2.2.2.2.2.1,
            (hneRoundA 0 1 hq10.symm pe0 r' 0 0 p02 p02).2.2.2.2.2.2.2.1,
            (hneRoundA 0 1 hq10.symm pe0 r' 0 1 p02 p02).2.2.2.2.2.2.2.1⟩)
            (fun p' _ => (hneRoundA 0 1 hq10.symm pe0 pe0 0 0 p02 p').2.2.2.2.2.2.2.2)]
      exact hsend1 p02 (by simp [p02, hr0])
    have hs2done : stuck.pc (sender k4 (2 : Fin 3) p02) = none := by
      have hneL : sender k4 (2 : Fin 3) p02 ≠ lane0 := by simp [sender, lane0, lane]
      have hneP : sender k4 (2 : Fin 3) p02 ≠ parent 0 pe2 :=
        (hneRoundA 2 0 hq20 pe0 pe2 0 0 p02 p02).2.2.2.2.2.2.1
      simp only [stuck, c5, c4, Function.update_of_ne hneL, Function.update_of_ne hneP, hpc3,
        Function.update_self]
    have hinv : StuckInv (width := width) (threads := 2) k4 p02 lane0 stuck :=
      ⟨hword14, hs0done, hs2done, by simp [stuck, c5], by simp [stuck]⟩
    refine ⟨_, stuck, runStuck, hinv.word14, hinv.parked, ?_⟩
    intro ds g more
    have hinvG := stuckInv_run runStuck hinv more
    exact ⟨hinvG.word14, hinvG.parked, stuckInv_lane_blocked hinvG,
      fun hcomp => by have hnone := hcomp.1 lane0; rw [hinvG.parked] at hnone; cases hnone⟩
  cases k4
  · exact build 1 3 (by decide) (fun _ => rfl) zero fresh
  · exact build 3 1 (by decide) (fun p => by
      have heq : (src p).2 = (dst p).2 := Subsingleton.elim _ _
      simp [issuer, heq]) zero fresh

/-- **N5b corollary (`¬ CanCompleteFromEveryPrefix`)**: for both K3 (`n = 1, l = 3, k4 = false`)
and K4 (`n = 3, l = 1, k4 = true`) with `rounds = 3` and `threads = 2 < 3 = WORLD_SIZE`,
`RoundOrder.Grid.launch` does NOT satisfy `CanCompleteFromEveryPrefix`. -/
theorem t03_underthreaded_not_canCompleteFromEveryPrefix (k4 : Bool) (width : Nat)
    (reach : ShmemReach) (w : CellWrites) (m : DistState)
    (zero : MarkerZero (n := if k4 then 3 else 1) (l := if k4 then 1 else 3) 3 m)
    (fresh : Fresh (n := if k4 then 3 else 1) (l := if k4 then 1 else 3) 3 m) :
    ¬ CanCompleteFromEveryPrefix
        (launch (if k4 then 3 else 1) (if k4 then 1 else 3) 3 k4 width 2 reach w) m := by
  intro hcan
  obtain ⟨cs, stuck, hrun, _, _, hforever⟩ :=
    t03_underthreaded_doublebuf_stuck k4 width reach w m zero fresh
  obtain ⟨ds, g, hmore, hcomp⟩ := hcan cs stuck hrun
  exact (hforever ds g hmore).2.2.2 hcomp

/-! ### 2e. N5c — Positive contrast at `threads = 3 ≥ WORLD_SIZE = 3` -/

/-- **N5c (Positive contrast when `threads = 3 ≥ WORLD_SIZE`)**:
restoring CTA thread coverage (`threads = 3` for `WORLD_SIZE = 3`, both K3 and K4,
`rounds ≤ 2`) restores `ImplementsAll`, `CanCompleteFromEveryPrefix`, `Completes`,
and guarantees that on every complete run PE 0's Call 0 waiting lane 2 polls PE 2
(`polled 0 p20 f.history`). -/
theorem t03_covered_threads_positive (k4 : Bool) (rounds width : Nat)
    (hsmall : rounds ≤ 2) (hpos : 0 < rounds)
    (reach : ShmemReach) (w : CellWrites) (m : DistState)
    (x : Source (if k4 then 3 else 1) (if k4 then 1 else 3) width)
    (init : Sources rounds x m)
    (zero : MarkerZero (n := if k4 then 3 else 1) (l := if k4 then 1 else 3) rounds m)
    (fresh : Fresh (n := if k4 then 3 else 1) (l := if k4 then 1 else 3) rounds m) :
    let n := if k4 then 3 else 1
    let l := if k4 then 1 else 3
    let L := launch n l rounds k4 width 3 reach w
    let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by cases k4 <;> decide⟩
    let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by cases k4 <;> decide⟩
    let p20 : Pair n l := ⟨(pe2, pe0), fun e => by
      have h : rank pe2 = rank pe0 := congrArg rank e
      rw [rank_symm 2 _, rank_symm 0 _] at h; omega⟩
    ImplementsAll L m (RoundOrder.Grid.Result rounds x) ∧
    CanCompleteFromEveryPrefix L m ∧
    Completes L m ∧
    ∀ cs f, Run L (L.initial m) cs f → Complete f →
      polled ⟨0, hpos⟩ p20 f.history := by
  have hcov : (if k4 then 3 else 1) * (if k4 then 1 else 3) ≤ 3 := by cases k4 <;> decide
  refine
    ⟨grid_implementsAll hsmall hcov init zero fresh,
     grid_canCompleteFromEveryPrefix hsmall hcov zero fresh,
     grid_completes hsmall hcov zero fresh,
     fun cs f run done_ => ?_⟩
  let n := if k4 then 3 else 1
  let l := if k4 then 1 else 3
  let pe0 : PE n l := finProdFinEquiv.symm ⟨0, by cases k4 <;> decide⟩
  let pe2 : PE n l := finProdFinEquiv.symm ⟨2, by cases k4 <;> decide⟩
  let p20 : Pair n l := ⟨(pe2, pe0), fun e => by
    have h : rank pe2 = rank pe0 := congrArg rank e
    rw [rank_symm 2 _, rank_symm 0 _] at h; omega⟩
  have hr2 : rank pe2 = 2 := rank_symm 2 _
  let t : Fin 3 := ⟨rank pe2, by omega⟩
  have hcur := actual_cursor run (Role.poll (threads := 3) ⟨0, hpos⟩ pe0 t)
  rcases hcur with ⟨_, hist⟩ | ⟨_, _, _, bad | ⟨_, _, bad⟩⟩
  · change pollEv ⟨0, hpos⟩ p20 ∈ (actual (lane ⟨0, hpos⟩ pe0 (rank pe2)) f.history).map Emission.event
    change actual (lane ⟨0, hpos⟩ pe0 (rank pe2)) f.history = _ at hist
    have hlp := lanePoll_of_pair (n := n) (l := l) ⟨0, hpos⟩ p20
    rw [hist]
    simp only [emits, t, List.map_append, List.map_cons, List.mem_append, List.mem_cons]
    rw [hlp]
    simp
  all_goals rw [done_.1 _] at bad; cases bad

/-! ## 3. Trust and axiom audit -/

#axiomsClean checkedSignalEvent_wait_oob_exact
#axiomsClean checkedSignalEvent_wait_oob_gt
#axiomsClean checkedSignalEvent_wait_oob
#axiomsClean checkedSignalEvent_wait_ok
#axiomsClean checkedSignalEvent_put_oob_exact
#axiomsClean checkedSignalEvent_put_oob_gt
#axiomsClean checkedSignalEvent_put_oob
#axiomsClean checkedSignalEvent_put_ok
#axiomsClean t03_source_host_signal_oob
#axiomsClean t03_grid_host_signal_oob
#axiomsClean t03_grid_host_signal_oob_witness
#axiomsClean k3_host_signal_oob
#axiomsClean k4_host_signal_oob
#axiomsClean t03_source_underthreaded_pe0
#axiomsClean t03_underthreaded_pe0_early_return
#axiomsClean t03_underthreaded_doublebuf_stuck
#axiomsClean t03_underthreaded_not_canCompleteFromEveryPrefix
#axiomsClean t03_covered_threads_positive

/--
info: Trust assumptions used by t03_source_host_signal_oob:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_source_host_signal_oob

/--
info: Trust assumptions used by t03_grid_host_signal_oob:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_grid_host_signal_oob

/--
info: Trust assumptions used by t03_grid_host_signal_oob_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_grid_host_signal_oob_witness

/--
info: Trust assumptions used by k3_host_signal_oob:
  none
-/
#guard_msgs in
#print_trust_assumptions k3_host_signal_oob

/--
info: Trust assumptions used by k4_host_signal_oob:
  none
-/
#guard_msgs in
#print_trust_assumptions k4_host_signal_oob

/--
info: Trust assumptions used by t03_source_underthreaded_pe0:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_source_underthreaded_pe0

/--
info: Trust assumptions used by t03_underthreaded_pe0_early_return:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_underthreaded_pe0_early_return

/--
info: Trust assumptions used by t03_underthreaded_doublebuf_stuck:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_underthreaded_doublebuf_stuck

/--
info: Trust assumptions used by t03_underthreaded_not_canCompleteFromEveryPrefix:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_underthreaded_not_canCompleteFromEveryPrefix

/--
info: Trust assumptions used by t03_covered_threads_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions t03_covered_threads_positive

end
end VeriTile.Bench.T03.HostFindings
