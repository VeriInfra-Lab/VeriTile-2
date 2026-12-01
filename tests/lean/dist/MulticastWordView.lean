import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.MulticastWordView
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonExt.PointerCasts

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

end VeriTile.Tests.GridBarrierViews
