import VeriTile.TileLang
import VeriTile.TileLang.Ops.Copy
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! A5.2 (#96) `T.copy`. Worked examples of the acceptance: a shared-to-fragment copy then read
returns the source; a global-to-shared copy then read returns the source rounded at the
destination dtype (O3 (ii)); a converting fragment copy rounds at the destination dtype
(Q96-1 (b)); a copy that drops an axis of extent 1 reads through `expand`; an overlapping
source and destination fails; a fragment-to-fragment copy with different layouts fails; and
conversions outside `float32`, `float16` and `bfloat16` fail. Every example holds for every
rounding model `R`. -/
namespace TileLangCopyTests
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton (TileDType RoundingModel)

private def cta : Cta := ⟨0, [0]⟩
private def agent : Agent := .cta cta

/-- A dense region of `shape` at `offset` of buffer `x` in space `s`. -/
private def dense (s : Space) (x : String) (shape : List Nat) (offset : Nat := 0)
    (dtype : TileDType := .fp16) : Region :=
  { base := ⟨s, ⟨x⟩, offset⟩, axes := denseAxes shape, dtype := dtype }

private def gA : Region := dense (.global 0) "A" [2, 2]
private def sA : Region := dense (.shared cta) "A_shared" [2, 2]
private def rA : Region := dense (.fragment cta) "A_local" [2, 2]

variable (R : RoundingModel)

/-! ## Copy then read (global → shared, shared → fragment) -/

theorem global_shared_admitted : copyAdmits agent gA sA = true := by decide

/-- Copy then read: element `[1, 0]` of the shared tile holds element `[1, 0]` of the global
tile with `⊥` stored as 0, rounded at `float16` (O3 (ii)), for every starting state. -/
theorem global_shared_read (σ : DistState) :
    ∃ σ', (copyContract R agent gA sA).run σ = some σ' ∧
      σ'.cell ⟨.shared cta, ⟨"A_shared"⟩, 2⟩ = floatCell .fp16
        (some (R.round .fp16 ((readFloat .fp16 (σ.cell ⟨.global 0, ⟨"A"⟩, 2⟩)).unbotD 0))) := by
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome R agent gA sA σ).trans global_shared_admitted)
  have hs : gA.select ([1, 0].map fun i => .point (Int.ofNat i)) =
      .ok { gA with base := gA.addrAt [1, 0], axes := [] } := select_points.2 ⟨rfl, rfl⟩
  have hd : sA.select ([1, 0].map fun i => .point (Int.ofNat i)) =
      .ok { sA with base := sA.addrAt [1, 0], axes := [] } := select_points.2 ⟨rfl, rfl⟩
  exact ⟨σ', h, copyContract_read_store R agent (src := gA) (dst := sA) rfl rfl rfl h hs hd⟩

/-- And the cells outside the shared tile keep their content (`Contract.Sound.frame`). -/
theorem global_shared_frame (σ : DistState) :
    ∃ σ', (copyContract R agent gA sA).run σ = some σ' ∧
      σ'.cell ⟨.shared cta, ⟨"A_shared"⟩, 4⟩ = σ.cell ⟨.shared cta, ⟨"A_shared"⟩, 4⟩ := by
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome R agent gA sA σ).trans global_shared_admitted)
  refine ⟨σ', h, (copyContract_sound R agent gA sA).frame h fun hp => ?_⟩
  have := mem_cells.1 (copyContract_writes_subset R agent gA sA σ hp)
  revert this; decide

theorem shared_fragment_admitted : copyAdmits agent sA rA = true := by decide

/-- Copy then read into a fragment of the same dtype: when element `[1, 0]` of the shared tile
holds the `float16` value `v`, element `[1, 0]` of the fragment holds it unchanged. -/
theorem shared_fragment_read (σ₀ : DistState) (v : WithBot ℝ) :
    let σ := σ₀.putCell ⟨.shared cta, ⟨"A_shared"⟩, 2⟩ ⟨.fp16, v⟩
    ∃ σ', (copyContract R agent sA rA).run σ = some σ' ∧
      σ'.cell ⟨.fragment cta, ⟨"A_local"⟩, 2⟩ = ⟨.fp16, v⟩ := by
  intro σ
  have hcell : (σ.cell ⟨.shared cta, ⟨"A_shared"⟩, 2⟩).1 = .fp16 := by simp [σ]
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome R agent sA rA σ).trans shared_fragment_admitted)
  have hs : sA.select ([1, 0].map fun i => .point (Int.ofNat i)) =
      .ok { sA with base := sA.addrAt [1, 0], axes := [] } := select_points.2 ⟨rfl, rfl⟩
  have hd : rA.select ([1, 0].map fun i => .point (Int.ofNat i)) =
      .ok { rA with base := rA.addrAt [1, 0], axes := [] } := select_points.2 ⟨rfl, rfl⟩
  have hsrc : σ.cell ⟨.shared cta, ⟨"A_shared"⟩, 2⟩ = ⟨.fp16, v⟩ := by simp [σ]
  exact ⟨σ', h, (copyContract_read R agent (src := sA) (dst := rA) rfl (.inl rfl) h hs hd hcell).trans
    hsrc⟩

/-! ## A converting copy (fragment `float32` → fragment `float16`), as `T.copy(acc_s, acc_s_cast)` -/

private def acc : Region := dense (.fragment cta) "acc_s" [2, 2] (dtype := .fp32)
private def accCast : Region := dense (.fragment cta) "acc_s_cast" [2, 2]

theorem cast_admitted : copyAdmits agent acc accCast = true := by decide

/-- Element `[0, 1]` of the `float16` fragment holds the `float32` value rounded at `float16`;
`⊥` stays `⊥` (Q96-1 (b)). -/
theorem cast_read (σ : DistState) :
    ∃ σ', (copyContract R agent acc accCast).run σ = some σ' ∧
      σ'.cell ⟨.fragment cta, ⟨"acc_s_cast"⟩, 1⟩ = floatCell .fp16
        (R.roundW .fp16 (readFloat .fp32 (σ.cell ⟨.fragment cta, ⟨"acc_s"⟩, 1⟩))) := by
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome R agent acc accCast σ).trans cast_admitted)
  have hs : acc.select ([0, 1].map fun i => .point (Int.ofNat i)) =
      .ok { acc with base := acc.addrAt [0, 1], axes := [] } := select_points.2 ⟨rfl, rfl⟩
  have hd : accCast.select ([0, 1].map fun i => .point (Int.ofNat i)) =
      .ok { accCast with base := accCast.addrAt [0, 1], axes := [] } :=
    select_points.2 ⟨rfl, rfl⟩
  exact ⟨σ', h, copyContract_read_cast R agent (src := acc) (dst := accCast) rfl rfl
    (by decide) rfl h hs hd⟩

/-! ## Dropping an axis of extent 1 (shared `[1, 4]` → fragment `[4]`) -/

private def sRow : Region := dense (.shared cta) "S" [1, 4]
private def fRow : Region := dense (.fragment cta) "F" [4]

theorem unit_axis_admitted : copyAdmits agent sRow fRow = true := by decide

theorem unit_axis_read (σ : DistState) :
    ∃ σ', (copyContract R agent sRow fRow).run σ = some σ' ∧
      σ'.cell ⟨.fragment cta, ⟨"F"⟩, 3⟩ =
        copyCell R (.fragment cta) .fp16 .fp16 (σ.cell ⟨.shared cta, ⟨"S"⟩, 3⟩) := by
  obtain ⟨σ', h⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome R agent sRow fRow σ).trans unit_axis_admitted)
  exact ⟨σ', h, copyContract_read_expand agent h (j := [3]) rfl⟩

/-- Equal rank with the unit axis in another place fails (owner question Q96-2 on #96). Here
only `[0, 0]` is in bounds on both sides, so the staged `copyContract_read` would still hold;
`moved_unit_axes_fails` below is a copy it would not hold for. -/
theorem unit_axis_moved_fails (σ : DistState) :
    (copyContract R agent sRow (dense (.fragment cta) "F" [4, 1])).run σ = none := by
  have h := copyContract_run_isSome R agent sRow (dense (.fragment cta) "F" [4, 1]) σ
  rw [show copyAdmits agent sRow (dense (.fragment cta) "F" [4, 1]) = false by decide] at h
  simpa using h

/-- The lowering of `[2, 2, 1] → [1, 2, 2]` copies source `[a, b, 0]` to destination
`[0, a, b]`: destination `[0, 1, 0]` gets source `[1, 0, 0]`, not source `[0, 1, 0]`. Admitting
it would make the staged `copyContract_read` false, so it fails (Q96-2 (a) on #96). -/
theorem moved_unit_axes_pairing :
    expand [1, 2, 2] [1, 0] = [0, 1, 0] ∧ expand [2, 2, 1] [1, 0] = [1, 0, 0] := by decide

theorem moved_unit_axes_fails (σ : DistState) :
    (copyContract R agent (dense (.shared cta) "S" [2, 2, 1])
      (dense (.fragment cta) "F" [1, 2, 2])).run σ = none := by
  have h := copyContract_run_isSome R agent (dense (.shared cta) "S" [2, 2, 1])
    (dense (.fragment cta) "F" [1, 2, 2]) σ
  rw [show copyAdmits agent (dense (.shared cta) "S" [2, 2, 1])
    (dense (.fragment cta) "F" [1, 2, 2]) = false by decide] at h
  simpa using h

/-! ## Negative examples -/

/-- An overlapping source and destination fails: rows 0–1 of `A` into rows 1–2 of `A`. -/
theorem overlap_fails (σ : DistState) :
    (copyContract R agent (dense (.global 0) "A" [2, 2]) (dense (.global 0) "A" [2, 2] 2)).run σ =
      none :=
  copyContract_overlap_fails R agent ⟨⟨.global 0, ⟨"A"⟩, 2⟩,
    mem_cells.2 (by decide), mem_cells.2 (by decide)⟩ σ

/-- A fragment-to-fragment copy with different layouts fails: row-major into column-major. -/
theorem fragment_layout_fails (σ : DistState) :
    (copyContract R agent (dense (.fragment cta) "F" [2, 2])
      { base := ⟨.fragment cta, ⟨"G"⟩, 0⟩, axes := [⟨2, 1⟩, ⟨2, 2⟩], dtype := .fp16 }).run σ = none :=
  copyContract_fragment_layout_fails R agent rfl rfl
    (fun h => absurd (congrArg (List.map Axis.stride) h) (by decide)) σ

/-- The same two fragments with the same layout copy. -/
theorem fragment_same_layout_admitted :
    copyAdmits agent (dense (.fragment cta) "F" [2, 2]) (dense (.fragment cta) "G" [2, 2]) =
      true := by decide

/-- A conversion to an 8-bit float fails: it is not a cast of the scalar evaluator. -/
theorem fp8_cast_fails (σ : DistState) :
    (copyContract R agent (dense (.fragment cta) "acc" [2, 2] (dtype := .fp32))
      (dense (.fragment cta) "cast" [2, 2] (dtype := .f8e4))).run σ = none :=
  copyContract_dtype_fails R agent (by decide) σ

/-- An int32 to int64 copy fails: a change of integer width. -/
theorem int_width_fails (σ : DistState) :
    (copyContract R agent (dense (.fragment cta) "i" [2, 2] (dtype := .int))
      { dense (.fragment cta) "j" [2, 2] (dtype := .int) with int64 := true }).run σ = none :=
  copyContract_dtype_fails R agent (by decide) σ

/-- A copy into a peer rank's global memory is communication, not a contract: it fails. -/
theorem peer_global_fails (σ : DistState) :
    (copyContract R agent sA (dense (.global 1) "B" [2, 2])).run σ = none :=
  copyContract_space_fails R agent (fun c hc => by cases hc; decide) σ

/-- A whole rank runs no copy. -/
theorem rank_agent_fails (σ : DistState) : (copyContract R (.rank 0) gA sA).run σ = none :=
  copyContract_space_fails R _ (fun _ hc => by cases hc) σ

#axiomsClean global_shared_read
#axiomsClean global_shared_frame
#axiomsClean shared_fragment_read
#axiomsClean cast_read
#axiomsClean unit_axis_read
#axiomsClean unit_axis_moved_fails
#axiomsClean moved_unit_axes_pairing
#axiomsClean moved_unit_axes_fails
#axiomsClean overlap_fails
#axiomsClean fragment_layout_fails
#axiomsClean fp8_cast_fails
#axiomsClean int_width_fails
#axiomsClean peer_global_fails
#axiomsClean rank_agent_fails
#axiomsClean VeriTile.TileLang.Ops.copyContract_sound
#axiomsClean VeriTile.TileLang.Ops.copyContract_read
#axiomsClean VeriTile.TileLang.Ops.copyContract_read_store
#axiomsClean VeriTile.TileLang.Ops.copyContract_read_cast
#axiomsClean VeriTile.TileLang.Ops.copyContract_read_expand
#axiomsClean VeriTile.TileLang.Ops.copyContract_run_isSome
#axiomsClean VeriTile.TileLang.Ops.copyContract_writes_subset
#axiomsClean VeriTile.TileLang.Ops.copyContract_overlap_fails
#axiomsClean VeriTile.TileLang.Ops.copyContract_fragment_layout_fails
#axiomsClean VeriTile.TileLang.Ops.copyContract_dtype_fails
#axiomsClean VeriTile.TileLang.Ops.copyContract_space_fails
#print_trust_assumptions VeriTile.TileLang.Ops.copyContract_sound
#print_trust_assumptions global_shared_read

end TileLangCopyTests
