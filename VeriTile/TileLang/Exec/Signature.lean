import VeriTile.TileLang.DSL.TileOps

/-! Operator binding for the two pinned front ends (#2594). Program admission
remains a separate check. A bound call need not have a local A5 contract. -/
namespace VeriTile.TileLang
open Lean

/-- Public parameter order at tile-ai/tilescale@71e71457, under tilelang/language.
The admitted prefix excludes tuning parameters. Copy peers are keyword-only
and are retained so a remote transfer cannot turn into a local one. -/
def tileSignatureAt : Mode → Name → Option TileSignature
  | .tileLang, n => tileSignature? n
  | .tileScale, n => match n with
    -- copy_op.py:54
    | `T.copy => some ⟨[`src, `dst, `coalesced_width, `disable_tma, `eviction_policy,
        `prefer_instruction, `src_pe, `dst_pe, `annotations, `loop_layout], 2, 8⟩
    -- gemm_op.py:149. wg_wait is internal to _gemm_impl (:32).
    | `T.gemm => some ⟨[`A, `B, `C, `transpose_A, `transpose_B, `policy, `clear_accum,
        `k_pack, `mbar], 3, 7⟩
    -- reduce_op.py:139,168,190,216,232,300
    | `T.reduce_max | `T.reduce_min | `T.reduce_absmax =>
      some ⟨[`buffer, `out, `dim, `clear, `batch, `nan_propagate], 2, 4⟩
    | `T.reduce_sum => some ⟨[`buffer, `out, `dim, `clear, `batch], 2, 4⟩
    | `T.reduce_abssum => some ⟨[`buffer, `out, `dim, `batch], 2, 3⟩
    | `T.finalize_reducer => some ⟨[`reducer, `batch], 1, 1⟩
    -- scan_op.py:84, fill_op.py:10,40
    | `T.cumsum => some ⟨[`src, `dst, `dim, `reverse], 1, 4⟩
    | `T.fill => some ⟨[`buffer, `value], 2, 2⟩
    | `T.clear => some ⟨[`buffer], 1, 1⟩
    -- atomic.py and annotations.py. Atomics have no local executor entry.
    | `T.atomic_add => some ⟨[`dst, `value, `memory_order, `return_prev, `use_tma,
        `tma_wait_complete, `dst_pe, `tma_wait], 2, 2⟩
    | `T.atomic_max | `T.atomic_min => some ⟨[`dst, `value, `memory_order, `return_prev], 2, 2⟩
    | `T.use_swizzle => some ⟨[`panel_size, `order, `enable], 1, 3⟩
    | `T.annotate_layout => some ⟨[`layout_map], 1, 1⟩
    -- #2804 P6. builtin.py:1082-1084 at 9ba8a605: no operand (`tl.sync_warp`, builtin.cc:389,
    -- `set_num_inputs(0)`), printed as `__syncwarp()` (codegen_cuda.cc:2752-2753).
    | `T.sync_warp => some ⟨[], 0, 0⟩
    | _ => none

/-- Bind source operands without assigning defaults. The local copy builder
refuses peer operands, which belong to the communication cursor. -/
def Statement.tileOpAt (s : Statement) (mode : Mode) : Except String TileOpCall := do
  if mode == .tileLang then return ← s.tileOp
  let .invoke n args := s | throw "not a call statement"
  let some sig := tileSignatureAt mode n | throw s!"{n} is not a tile operator"
  unless sig.binds args do throw s!"{n}: operands do not bind the admitted parameters"
  let pos := args.filterMap fun | .pos v => some v | _ => none
  if n == `T.copy then
    unless pos.length ≤ 2 && args.all (fun
      | .pos _ => true
      | .keyword k _ => [`src, `dst, `src_pe, `dst_pe].contains k) do
      throw "T.copy: expected src, dst and optional keyword peers"
  return ⟨n, (sig.params.take sig.admitted).zipIdx.map fun (p, i) =>
    (p, pos[i]? <|> args.findSome? fun | .keyword k v => if k == p then some v else none | _ => none)⟩

theorem Statement.tileOpAt_tileLang (s : Statement) : s.tileOpAt .tileLang = s.tileOp := by
  simp [Statement.tileOpAt, show (Mode.tileLang == Mode.tileLang) = true from rfl]

end VeriTile.TileLang
