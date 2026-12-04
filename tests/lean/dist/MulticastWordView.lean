-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:76,81-83,102-105,113,125,130-132,176-178,217-224; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allreduce.py:586-594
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

/-! ## Root 22 projected AR:589-594 byte view, `load_v2_b64`, and all-replica `multimem_st_b64` (#934) -/

private def root22Alloc : Allocation := ⟨.global 0, "symm_out", 4096, 128, .i8, Bool.true⟩

private def root22Launch : Launch := {
  pointers := [⟨"symm_out_ptr", root22Alloc, .bf16⟩]
  integers := [("tile_id", 1), ("BLOCK_SIZE", 16), ("n", 1), ("team_id", 0)]
}

private def root22Team : List Rank := [0, 1, 2]

/-- Projected AR:589-594 fragment via `with_multicast_views` (Option 1a/2a on #934):
`symm_out_ptr` advances by `tile_id * BLOCK_SIZE` in 16-bit units (32 bytes), casts to
the `int8` byte view, derives `mc_ptr`, loads 16 bytes at `+ n * 16` (`48..63`), and
multicast-stores word 0 (`48..55`) and word 1 (`56..63`) to all three team replicas. -/
private def root22Projected : Except String (List Access) :=
  with_multicast_views root22Launch, root22Team in triton {
    ptr = tl.cast(symm_out_ptr + tile_id * BLOCK_SIZE, tl.pointer_type(tl.int8))
    mc_ptr = libshmem_device.remote_mc_ptr(team_id, ptr)
    val0, val1 = load_v2_b64(ptr + n * 16)
    multimem_st_b64(mc_ptr + n * 16, val0)
    multimem_st_b64(mc_ptr + n * 16 + 8, val1)
  }

private def root22Src0 : CellRange := ⟨⟨.global 0, "symm_out", 48⟩, 8⟩
private def root22Src1 : CellRange := ⟨⟨.global 0, "symm_out", 56⟩, 8⟩
private def root22Reps0 : List CellRange :=
  root22Team.map fun r => ⟨⟨.global r, "symm_out", 48⟩, 8⟩
private def root22Reps1 : List CellRange :=
  root22Team.map fun r => ⟨⟨.global r, "symm_out", 56⟩, 8⟩

theorem root22Projected_eq :
    root22Projected =
      .ok [.loadV2B64 root22Src0 root22Src1,
           .multimemStB64 root22Reps0,
           .multimemStB64 root22Reps1] := rfl

private def root22SentinelAddr : Addr := ⟨.global 2, "symm_out", 0⟩
private def root22SentinelCell : MemCell := MemCell.of .int 99

/-- Initial 3-rank distributed state satisfying the AR:586 byte-view precondition
at rank 0 offsets `48..63`, plus an exterior sentinel cell at rank 2 offset 0. -/
private def root22InitState : DistState :=
  { numRanks := 3
    cell := fun a =>
      if h : a.space = .global 0 ∧ a.region = "symm_out" ∧ 48 ≤ a.offset ∧ a.offset < 56 then
        int8ByteCell (wordByte root22Word0 ⟨a.offset - 48, by omega⟩)
      else if h2 : a.space = .global 0 ∧ a.region = "symm_out" ∧ 56 ≤ a.offset ∧ a.offset < 64 then
        int8ByteCell (wordByte root22Word1 ⟨a.offset - 56, by omega⟩)
      else if a = root22SentinelAddr then
        root22SentinelCell
      else
        MemCell.of .int 0
    context := fun _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩ }

private theorem root22Init_src0 :
    ByteRangeHoldsLanes16 root22InitState.cell root22Src0 root22Lanes0 := by
  refine ⟨rfl, fun k b => ?_⟩
  fin_cases k <;> fin_cases b <;>
    simp [root22InitState, root22Src0, byteAddr, readInt8Byte_int8ByteCell,
      root22Word0, root22Lanes0, wordByte, laneByte]

private theorem root22Init_src1 :
    ByteRangeHoldsLanes16 root22InitState.cell root22Src1 root22Lanes1 := by
  refine ⟨rfl, fun k b => ?_⟩
  fin_cases k <;> fin_cases b <;>
    simp [root22InitState, root22Src1, byteAddr, readInt8Byte_int8ByteCell,
      root22Word1, root22Lanes1, wordByte, laneByte]

/-- Non-degenerate 3-replica Root 22 instance (#934): executing the projected
AR:589-594 accesses yields the exact two 64-bit words `root22Word0` and
`root22Word1` (including negative signed `int8` bytes such as `0x80 = -128` and
`0xC0 = -64`), writes both words and their 16-bit lane byte patterns to every
replica `r ∈ [0, 1, 2]`, and preserves the exterior sentinel cell on rank 2. -/
theorem root22MultiReplicaInstance :
    ∃ (accesses : List Access) (sFinal : DistState),
      root22Projected = .ok accesses ∧
      execProjectedRoot22 root22InitState accesses = .ok (root22Word0, root22Word1, sFinal) ∧
      (∀ r ∈ root22Team,
        readWord64OverBytes sFinal.cell ⟨⟨.global r, "symm_out", 48⟩, 8⟩ = some root22Word0 ∧
        ByteRangeHoldsLanes16 sFinal.cell ⟨⟨.global r, "symm_out", 48⟩, 8⟩ root22Lanes0 ∧
        readWord64OverBytes sFinal.cell ⟨⟨.global r, "symm_out", 56⟩, 8⟩ = some root22Word1 ∧
        ByteRangeHoldsLanes16 sFinal.cell ⟨⟨.global r, "symm_out", 56⟩, 8⟩ root22Lanes1) ∧
      sFinal.cell root22SentinelAddr = root22SentinelCell := by
  have hcells0 : ∀ r ∈ root22Reps0, r.cells = 8 := by
    intro r hr
    simp only [root22Reps0, root22Team, List.map, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl <;> rfl
  have hcells1 : ∀ r ∈ root22Reps1, r.cells = 8 := by
    intro r hr
    simp only [root22Reps1, root22Team, List.map, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl <;> rfl
  have hdisj0 : root22Reps0.Pairwise ByteRangeDisjoint := by
    dsimp [root22Reps0, root22Team]
    refine List.Pairwise.cons ?_ (List.Pairwise.cons ?_ (List.Pairwise.cons ?_ List.Pairwise.nil))
    · intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl <;> exact byteRangeDisjoint_of_space_ne (by decide)
    · intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      subst hr; exact byteRangeDisjoint_of_space_ne (by decide)
    · intro r hr; cases hr
  have hdisj1 : root22Reps1.Pairwise ByteRangeDisjoint := by
    dsimp [root22Reps1, root22Team]
    refine List.Pairwise.cons ?_ (List.Pairwise.cons ?_ (List.Pairwise.cons ?_ List.Pairwise.nil))
    · intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl <;> exact byteRangeDisjoint_of_space_ne (by decide)
    · intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      subst hr; exact byteRangeDisjoint_of_space_ne (by decide)
    · intro r hr; cases hr
  have hdisj01 : ∀ r0 ∈ root22Reps0, ∀ r1 ∈ root22Reps1, ByteRangeDisjoint r0 r1 := by
    intro r0 hr0 r1 hr1
    simp only [root22Reps0, root22Reps1, root22Team, List.map, List.mem_cons, List.not_mem_nil,
      or_false] at hr0 hr1
    rcases hr0 with rfl | rfl | rfl <;> rcases hr1 with rfl | rfl | rfl <;>
      exact byteRangeDisjoint_of_offset_sep (Or.inl (by decide))
  obtain ⟨w0, w1, sFinal, hexec, hw0, hw1, hreps0, hreps1, hframe⟩ :=
    root22_projected_multicast_preserves_wordOverLanes16
      root22InitState root22Src0 root22Src1 root22Reps0 root22Reps1 root22Lanes0 root22Lanes1
      root22Init_src0 root22Init_src1 hcells0 hcells1 hdisj0 hdisj1 hdisj01
  have hw0eq : w0 = root22Word0 := wordOverLanes16_unique_word hw0 root22Word0Relation
  have hw1eq : w1 = root22Word1 := wordOverLanes16_unique_word hw1 root22Word1Relation
  subst hw0eq; subst hw1eq
  refine ⟨_, sFinal, root22Projected_eq, hexec, ?_, ?_⟩
  · intro r hr
    have h0 := hreps0 ⟨⟨.global r, "symm_out", 48⟩, 8⟩ (List.mem_map_of_mem hr)
    have h1 := hreps1 ⟨⟨.global r, "symm_out", 56⟩, 8⟩ (List.mem_map_of_mem hr)
    exact ⟨h0.1, h0.2, h1.1, h1.2⟩
  · have hout : ∀ r ∈ root22Reps0 ++ root22Reps1, ∀ b : Fin 8,
        root22SentinelAddr ≠ byteAddr r b := by
      intro r hr b heq
      have hoff := congrArg Addr.offset heq
      simp only [root22SentinelAddr, root22Reps0, root22Reps1, root22Team, List.map,
        List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
        or_false] at hr hoff
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl <;>
        (dsimp [byteAddr] at hoff; omega)
    rw [hframe root22SentinelAddr hout]
    rfl

-- Negative witnesses for the #934 pointer-view and byte-lift checks:
/-- `multimem_st_b64` rejects a non-multicast local pointer. -/
theorem root22NonMulticastPtrRejected :
    (with_multicast_views root22Launch, root22Team in triton {
      ptr = tl.cast(symm_out_ptr + tile_id * BLOCK_SIZE, tl.pointer_type(tl.int8))
      val0, val1 = load_v2_b64(ptr + n * 16)
      multimem_st_b64(ptr + n * 16, val0)
    }) = .error "multimem_st_b64: expected a multicast pointer from remote_mc_ptr" := rfl

/-- `remote_mc_ptr` rejects a non-symmetric allocation. -/
private def nonSymmLaunch : Launch := {
  pointers := [⟨"symm_out_ptr", { root22Alloc with symmetric := Bool.false }, .bf16⟩]
  integers := [("tile_id", 1), ("BLOCK_SIZE", 16), ("n", 1), ("team_id", 0)]
}

theorem root22NonSymmetricRejected :
    (with_multicast_views nonSymmLaunch, root22Team in triton {
      ptr = tl.cast(symm_out_ptr + tile_id * BLOCK_SIZE, tl.pointer_type(tl.int8))
      mc_ptr = libshmem_device.remote_mc_ptr(team_id, ptr)
    }) = .error "remote_mc_ptr: requires symmetric global storage" := rfl

/-- `load_v2_b64` rejects a misaligned byte offset (`+ 4`). -/
theorem root22MisalignedLoadRejected :
    (with_multicast_views root22Launch, root22Team in triton {
      ptr = tl.cast(symm_out_ptr + tile_id * BLOCK_SIZE, tl.pointer_type(tl.int8))
      val0, val1 = load_v2_b64(ptr + 4)
    }) = .error "load_v2_b64: offset or base is not 16-byte aligned" := rfl

/-- `load_v2_b64` (`ld.volatile.global.v2.b64`) requires full 16-byte vector
alignment and therefore rejects an 8-byte-only aligned offset (`ptr + 8`, byte 40). -/
theorem root22Misaligned8ByteLoadRejected :
    (with_multicast_views root22Launch, root22Team in triton {
      ptr = tl.cast(symm_out_ptr + tile_id * BLOCK_SIZE, tl.pointer_type(tl.int8))
      val0, val1 = load_v2_b64(ptr + 8)
    }) = .error "load_v2_b64: offset or base is not 16-byte aligned" := rfl

/-- `multimem_st_b64` rejects a team with duplicate ranks. -/
theorem root22DuplicateTeamRejected :
    (with_multicast_views root22Launch, [0, 1, 1] in triton {
      ptr = tl.cast(symm_out_ptr + tile_id * BLOCK_SIZE, tl.pointer_type(tl.int8))
      mc_ptr = libshmem_device.remote_mc_ptr(team_id, ptr)
      val0, val1 = load_v2_b64(ptr + n * 16)
      multimem_st_b64(mc_ptr + n * 16, val0)
    }) = .error "multimem_st_b64: requires a non-empty duplicate-free team" := rfl

/-- `readWord64OverBytes` rejects an out-of-range integer (`200 ∉ [-128, 128)`) in an `int8` cell. -/
theorem root22OutOfRangeInt8Rejected :
    readWord64OverBytes (fun _ => MemCell.of .int 200) root22Src0 = none := by
  simp [readWord64OverBytes, root22Src0, readInt8Byte]

#axiomsClean unpackLanes16_packLanes16
#axiomsClean packLanes16_unpackLanes16
#axiomsClean wordOverLanes16_packLanes16
#axiomsClean wordOverLanes16_eq_pack
#axiomsClean wordOverLanes16_iff_eq_pack
#axiomsClean wordOverLanes16_iff_unpack_eq
#axiomsClean wordOverLanes16_unique_word
#axiomsClean wordOverLanes16_unique_lanes
#axiomsClean root22Word0Relation
#axiomsClean root22Word1Relation
#axiomsClean root22SwappedLanesRejected
#axiomsClean root22ByteSwappedLaneRejected
#axiomsClean readInt8Byte_int8ByteCell
#axiomsClean wordByte_packBytes
#axiomsClean packBytes_wordByte
#axiomsClean readWord64OverBytes_of_lanes16
#axiomsClean commitMultimemStB64_preserves_wordOverLanes16
#axiomsClean root22_projected_multicast_preserves_wordOverLanes16
#axiomsClean root22Projected_eq
#axiomsClean root22MultiReplicaInstance
#axiomsClean root22NonMulticastPtrRejected
#axiomsClean root22NonSymmetricRejected
#axiomsClean root22MisalignedLoadRejected
#axiomsClean root22Misaligned8ByteLoadRejected
#axiomsClean root22DuplicateTeamRejected
#axiomsClean root22OutOfRangeInt8Rejected

end VeriTile.Tests.MulticastWordView

namespace VeriTile.Tests.GridBarrierViews
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonExt.PointerCasts

private def commonLaunch (unit : SourceDType) (address : Int := 4096) : Launch :=
  ⟨[⟨"ptr", ⟨.global 0, "grid", 4096, 24, unit, Bool.true⟩, unit⟩],
   [("grid_ws_abi_address", address), ("local_rank", 1), ("thread_idx", 0), ("num_ranks", 2)], []⟩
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
