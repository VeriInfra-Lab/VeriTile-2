import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.Scale.Scoped
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.DL85Insertion

/-! #3020 tests: kernel-provable `K22EscapeLabels` and `LoweredAllocs`.

1. **`K22EscapeLabels`:** `VeriTile.TileLang.DSL.escapePart_eq_some` and
   `VeriTile.TileLang.DSL.atomicName_toString_eq` evaluate `Lean.Name.escapePart s false = some s`
   and `(Lean.Name.str .anonymous s).toString = s` (default `escape := true`) in the Lean kernel
   without `native_decide` or new axioms, covering `rank_begin_idx`, `rank_end_idx`, and all
   identifier literals (including single-character names).
2. **`LoweredAllocs cfg`:** `Scale.lower`, `Scale.firstStores`, and `Scale.zeroDecls` are
   structural fuel-indexed recursions (`Nat.rec` driven by `listDepth`) using kernel-reducible
   structural equality (`Scale.allocEq`, `Scale.allocListEq`), so `(genProgram cfg).threadBody`
   reduces in the kernel via `decide +kernel` for all four `Layout.K22BarrierCfg` configurations
   with zero frozen-table moves. -/

namespace VeriTile.Tests.TileScaleKernelLoweredAllocs
open Lean VeriTile.TileLang VeriTile.TileLang.DSL VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1

/-! ## Part 1: `K22EscapeLabels` -/

theorem escapePart_rank_begin_idx :
    Lean.Name.escapePart "rank_begin_idx" Bool.false = some "rank_begin_idx" :=
  escapePart_eq_some

theorem escapePart_rank_end_idx :
    Lean.Name.escapePart "rank_end_idx" Bool.false = some "rank_end_idx" :=
  escapePart_eq_some

theorem rank_begin_idx_toString :
    (`rank_begin_idx).toString = "rank_begin_idx" :=
  atomicName_toString_eq

theorem rank_end_idx_toString :
    (`rank_end_idx).toString = "rank_end_idx" :=
  atomicName_toString_eq

/-- The K22 escape-label fact (`#3020`, `#2597`): both labels print unchanged under default
`Name.toString` (`escape := true`). -/
theorem k22EscapeLabels :
    (`rank_begin_idx).toString = "rank_begin_idx" ∧
    (`rank_end_idx).toString = "rank_end_idx" :=
  ⟨atomicName_toString_eq, atomicName_toString_eq⟩

theorem singleChar_toString : (`x).toString = "x" :=
  atomicName_toString_eq

theorem k22OtherLabels_toString :
    (`tokens_per_expert_per_thread).toString = "tokens_per_expert_per_thread" ∧
    (`tokens_per_rank_per_thread).toString = "tokens_per_rank_per_thread" ∧
    (`is_in_rank).toString = "is_in_rank" :=
  ⟨atomicName_toString_eq, atomicName_toString_eq, atomicName_toString_eq⟩

/-! ## Part 2: `LoweredAllocs cfg` -/

def genProgram (cfg : Layout.K22BarrierCfg) : Program :=
  DL85Insertion.dl85Insert cfg VeriTile.Bench.References.GetDispatchLayout.program

/-- The exact 15-record allocation list lowered from K22 across all four `K22BarrierCfg` settings. -/
def k22Allocs : List Allocation :=
  [⟨`tokens_per_expert_per_thread,
      .shared (.list [.ident `threads, .ident `experts_per_sm]) (.string "int32")⟩,
   ⟨`expert_begin_idx, .var (.string "int32") none⟩,
   ⟨`expert_end_idx, .var (.string "int32") none⟩,
   ⟨`expert_idx, .var (.string "int32") none⟩,
   ⟨`sum, .var (.string "int32") none⟩,
   ⟨`sm_begin, .var (.string "int32") none⟩,
   ⟨`rank_begin_idx, .var (.string "int32") none⟩,
   ⟨`rank_end_idx, .var (.string "int32") none⟩,
   ⟨`tokens_per_rank_per_thread,
      .shared (.list [.ident `threads, .ident `ranks_per_sm]) (.string "int32")⟩,
   ⟨`expert_begin, .var (.string "int32") none⟩,
   ⟨`expert_end, .var (.string "int32") none⟩,
   ⟨`is_in_rank, .local (.list [.ident `ranks_per_sm]) (.string "int32")⟩,
   ⟨`expert_idx, .var (.string "int32") none⟩,
   ⟨`rank_idx, .var (.string "int32") none⟩,
   ⟨`sum, .var (.string "int32") none⟩]

/-- Existence + exact allocation list for all four `K22BarrierCfg` configurations, checked in
the Lean kernel via `decide +kernel`. -/
theorem k22LoweredAllocs_ok (cfg : Layout.K22BarrierCfg) :
    ∃ b, (genProgram cfg).threadBody = .ok b ∧ b.allocs = k22Allocs := by
  cases cfg with
  | mk eb rb =>
    cases eb <;> cases rb <;> exact Program.threadBody_ok_allocs_of_eq (by decide +kernel)

/-- `Except.map (·.allocs)` form of `LoweredAllocs cfg` for all four configurations. -/
theorem k22LoweredAllocs_map (cfg : Layout.K22BarrierCfg) :
    (genProgram cfg).threadBody.map (·.allocs) = .ok k22Allocs := by
  cases cfg with
  | mk eb rb =>
    cases eb <;> cases rb <;> exact Program.threadBody_allocs_of_eq (by decide +kernel)

/-- Implication form of `LoweredAllocs cfg` for callers that already hold `threadBody = .ok b`. -/
theorem k22LoweredAllocs_eq (cfg : Layout.K22BarrierCfg) {b : ThreadBody}
    (h : (genProgram cfg).threadBody = .ok b) : b.allocs = k22Allocs := by
  rcases k22LoweredAllocs_ok cfg with ⟨b', hb', ha⟩
  rw [hb'] at h
  cases h
  exact ha

/-- Direct `Scale.scopedBody_allocs_of_eq` witness on a standalone scalar body. -/
private def tinyScalarBody : List Statement :=
  [.assign (.variable `x) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.variable `x) (.integer 1)]

theorem tinyScalarBody_allocs :
    ∃ b, Scale.scopedBody .tileScale [] tinyScalarBody = .ok b ∧
      b.allocs = [⟨`x, .var (.string "int32") none⟩] :=
  Scale.scopedBody_allocs_of_eq (by decide +kernel)

/-- Negative check: `allocListEq` distinguishes a truncated list from `k22Allocs`. -/
theorem allocListEq_rejects_truncated :
    Scale.allocListEq k22Allocs k22Allocs.tail = Bool.false := by
  decide +kernel

/-! ## Axiom cleanliness audit -/

#axiomsClean VeriTile.TileLang.DSL.escapePart_eq_some
#axiomsClean VeriTile.TileLang.DSL.atomicName_toString_eq
#axiomsClean VeriTile.TileLang.Scale.allocFormEq_iff
#axiomsClean VeriTile.TileLang.Scale.allocEq_iff
#axiomsClean VeriTile.TileLang.Scale.allocListEq_iff
#axiomsClean VeriTile.TileLang.Scale.scopedBody_allocs_of_eq
#axiomsClean VeriTile.TileLang.Program.threadBody_ok_allocs_of_eq
#axiomsClean VeriTile.TileLang.Program.threadBody_allocs_of_eq
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.escapePart_rank_begin_idx
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.escapePart_rank_end_idx
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.k22EscapeLabels
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.singleChar_toString
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.k22OtherLabels_toString
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.k22LoweredAllocs_ok
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.k22LoweredAllocs_map
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.k22LoweredAllocs_eq
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.tinyScalarBody_allocs
#axiomsClean VeriTile.Tests.TileScaleKernelLoweredAllocs.allocListEq_rejects_truncated

end VeriTile.Tests.TileScaleKernelLoweredAllocs
