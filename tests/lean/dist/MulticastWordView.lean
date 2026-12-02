-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:76,81-83,102-105,113,125,130-132,176-178,217-224
-- Licence: MIT
-- Changes: rewritten as a minimal example; compare the public pointer adapter with the pinned grid-barrier operands
import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import VeriTile.Dist.Frontend.TritonExt.WordPayload
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.MulticastWordView
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonExt.PointerCasts
open VeriTile.Dist.Frontend.TritonExt.WordPayload

private def wordView (unit : SourceDType) : Launch := { pointers := [
  ⟨"ptr", ⟨.global 0, "scratch", 4096, 16, unit, Bool.true⟩, .i8⟩] }
private def readWord (unit : SourceDType) := with_pointer_views (wordView unit) in triton {
  word = ptr.to(tl.pointer_type(tl.uint64))
  value = tl.load(word)
}
theorem mixedWidthRejected : readWord .bf16 = .error "pointer view: mixed access widths or incorrect launch unit for this buffer" := rfl
theorem wholeWordAccepted : readWord .u64 = .ok [.read .u64 ⟨⟨.global 0, "scratch", 0⟩, 1⟩] := rfl

#axiomsClean mixedWidthRejected
#axiomsClean wholeWordAccepted

/-! ## Root 22 64-bit / four 16-bit-lane payload relation (#890) -/

/-- Four distinct non-zero BF16 bit patterns (1.0, -2.0, 3.0, -0.0078125) for word 0. -/
private def root22Lanes0 : Fin 4 → BitVec 16
  | 0 => 0x3F80#16
  | 1 => 0xC000#16
  | 2 => 0x4040#16
  | 3 => 0xBC00#16

/-- Four distinct non-zero BF16 bit patterns (4.0, 5.0, -0.5, 10.0) for word 1. -/
private def root22Lanes1 : Fin 4 → BitVec 16
  | 0 => 0x4080#16
  | 1 => 0x40A0#16
  | 2 => 0xBF00#16
  | 3 => 0x4120#16

private def root22Word0 : BitVec 64 := 0xBC004040C0003F80#64
private def root22Word1 : BitVec 64 := 0x4120BF0040A04080#64

/-- Non-degenerate concrete instance for word 0: four distinct 16-bit lanes pack
into `0xBC004040C0003F80` byte-for-byte in little-endian order. -/
theorem root22Word0Relation : WordOverLanes16 root22Word0 root22Lanes0 := by
  rw [wordOverLanes16_iff_eq_pack]
  rfl

/-- Non-degenerate concrete instance for word 1 (+8 bytes in Root 22). -/
theorem root22Word1Relation : WordOverLanes16 root22Word1 root22Lanes1 := by
  rw [wordOverLanes16_iff_eq_pack]
  rfl

/-- Swapping lanes 0 and 1 breaks `WordOverLanes16` (lane-order sensitivity). -/
private def swappedLanes0 : Fin 4 → BitVec 16
  | 0 => 0xC000#16
  | 1 => 0x3F80#16
  | 2 => 0x4040#16
  | 3 => 0xBC00#16

theorem root22SwappedLanesRejected : ¬ WordOverLanes16 root22Word0 swappedLanes0 := by
  intro h
  have hbyte := h 0 0
  contradiction

/-- Swapping the two bytes within lane 0 (`0x3F80` vs `0x803F`) breaks
`WordOverLanes16` (little-endian byte-order sensitivity). -/
private def byteSwappedLanes0 : Fin 4 → BitVec 16
  | 0 => 0x803F#16
  | 1 => 0xC000#16
  | 2 => 0x4040#16
  | 3 => 0xBC00#16

theorem root22ByteSwappedLaneRejected : ¬ WordOverLanes16 root22Word0 byteSwappedLanes0 := by
  intro h
  have hbyte := h 0 0
  contradiction

/-- End-to-end Root 22 two-word multicast instance: copying word 0 (`+0`) and
word 1 (`+8`) between rank 0's scratch buffer and rank 1's multicast buffer
preserves all eight 16-bit lanes under `WordCellOverLanes16`. -/
theorem root22MulticastPreservesEightLanes :
    let src0 : Addr := ⟨.global 0, "scratch", 0⟩
    let src1 : Addr := ⟨.global 0, "scratch", 1⟩
    let dst0 : Addr := ⟨.global 1, "scratch", 0⟩
    let dst1 : Addr := ⟨.global 1, "scratch", 1⟩
    let init : DistState :=
      ((DistState.single default).putCell src0 (MemCell.of .nat root22Word0.toNat)).putCell
        src1 (MemCell.of .nat root22Word1.toNat)
    let after := (init.putCell dst0 (init.cell src0)).putCell dst1 (init.cell src1)
    WordCellOverLanes16 (after.cell dst0) root22Lanes0 ∧
      WordCellOverLanes16 (after.cell dst1) root22Lanes1 := by
  dsimp only
  apply multicastPair_preserves_lanes16
  · decide
  · refine ⟨root22Word0, ?_, root22Word0Relation⟩
    simp [DistState.putCell]
  · refine ⟨root22Word1, ?_, root22Word1Relation⟩
    simp [DistState.putCell]

#axiomsClean unpackLanes16_packLanes16
#axiomsClean packLanes16_unpackLanes16
#axiomsClean wordOverLanes16_iff_eq_pack
#axiomsClean wordOverLanes16_iff_unpack_eq
#axiomsClean wordOverLanes16_unique_word
#axiomsClean wordOverLanes16_unique_lanes
#axiomsClean multicastPair_preserves_lanes16
#axiomsClean root22Word0Relation
#axiomsClean root22Word1Relation
#axiomsClean root22SwappedLanesRejected
#axiomsClean root22ByteSwappedLaneRejected
#axiomsClean root22MulticastPreservesEightLanes

end VeriTile.Tests.MulticastWordView

namespace VeriTile.Tests.GridBarrierViews
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonExt.PointerCasts

private def commonLaunch (unit : SourceDType) (address : Int := 4096) : Launch :=
  ⟨[⟨"ptr", ⟨.global 0, "grid", 4096, 24, unit, Bool.true⟩, unit⟩],
   [("grid_ws_abi_address", address), ("local_rank", 1), ("thread_idx", 0), ("num_ranks", 2)]⟩
private def slot (offset : Nat) : CellRange := ⟨⟨.global 0, "grid", offset⟩, 1⟩

-- Same spelling used on CO 76 and 125.
example : (with_pointer_views (commonLaunch .u32) in triton {
    u = ptr.to(tl.pointer_type(tl.uint32))
    x = tl.load(u)
  }) = .ok [.read .u32 (slot 0)] := rfl
example : (with_pointer_views (commonLaunch .i32) in triton {
    u = ptr.to(tl.pointer_type(tl.uint32))
  }) = .ok [] := rfl
example : (with_pointer_views (commonLaunch .i32) in triton {
    u = ptr.to(tl.pointer_type(tl.uint32))
    x = tl.load(u)
  }) = .error "pointer view: access dtype reinterprets the allocation unit" := rfl

-- Integer/address semantics on supplied provenance (the source keyword is checked separately).
example : (with_pointer_views (commonLaunch .u32) in triton {
    p = tl.cast(grid_ws_abi_address, tl.pointer_type(tl.uint32))
    q = p + 1
    x = tl.load(q)
  }) = .ok [.read .u32 (slot 1)] := rfl
example : (with_pointer_views (commonLaunch .u32 4119) in triton {
    p = tl.cast(grid_ws_abi_address, tl.pointer_type(tl.uint32))
  }) = .error "pointer view: offset or base is not aligned to the target element width" := rfl
example : (with_pointer_views (commonLaunch .u32 0) in triton {
    p = tl.cast(grid_ws_abi_address, tl.pointer_type(tl.uint32))
  }) = .error "pointer view: integer address needs a unique allocation provenance" := rfl

-- Reachable CO 176, 178, 217, 221 and 224 offsets at two ranks per node.
example : (with_pointer_views (commonLaunch .i32) in triton {
    p = ptr + local_rank
    q = ptr + thread_idx
    b = ptr + 2 * num_ranks
    phase = ptr + num_ranks
    x = tl.load(p)
    x = tl.load(q)
    x = tl.load(b)
    x = tl.load(phase)
  }) = .ok [.read .i32 (slot 1), .read .i32 (slot 0), .read .i32 (slot 4), .read .i32 (slot 2)] := rfl

-- Feed the literal barrier forms to the public adapter parser. The discarded
-- forms cannot be represented by an ordinary typed read or write.
run_cmd
  let refusals := [
    ("p = tl.cast(grid_ws_abi_address, tl.pointer_type(tl.uint32), bitcast=True)", "expected '_semantic'"),
    ("envreg1 = load_envreg(tl.constexpr(1))", "expected viewExpr or viewTarget"),
    ("old_arrive = atomic_add(ptr.to(tl.pointer_type(tl.uint32)), nb, scope=\"gpu\", semantic=\"release\")", "expected ')'"),
    ("current_arrive = ld_acquire(ptr, scope=tl.constexpr(\"gpu\"))", "expected ','"),
    ("st(remote_ptr, target_value, scope=\"sys\", semantic=\"release\")", "expected ')' or ','"),
    ("current_arrive = ld(symm_flags + thread_idx, scope=\"sys\", semantic=\"acquire\")", "expected ','")]
  for (body, diagnostic) in refusals do
    let source := "with_pointer_views (commonLaunch .u32) in triton { " ++ body ++ " }"
    match Lean.Parser.runParserCategory (← Lean.getEnv) `term source with
    | .error msg => unless msg.endsWith diagnostic do throwError "{body}: {msg}"
    | .ok _ => throwError "expected the pointer adapter to reject {body}"

-- CO:81/130 parse as a one-argument call. The address elaborator then rejects
-- the callee before it can yield any access.
/-- error: pointer view: expected a .to method -/
#guard_msgs in
example := with_pointer_views (commonLaunch .u32) in triton {
  current_arrive = ld_acquire(ptr)
}

end VeriTile.Tests.GridBarrierViews
