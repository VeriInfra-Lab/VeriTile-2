import VeriTile.TileLang.Exec.Stmt
import VeriTile.TileLang.Exec.Footprint

/-! UNSIGNED (#2804 P1/P2 gap 1). Zero-move normalization of non-`int32` `T.alloc_var(d)`
allocations to 1-element thread-local allocations `.local (.list [.integer 1]) d` before
`Exec.allocate`, without modifying `VeriTile/TileLang/Exec/Stmt.lean`.

`Scale.scopedBody` already lowers `T.alloc_var("int64")` (K25 `DD:382` `idx_value`),
`T.alloc_var("float32")` (K25 `DD:394` `weight_value`; K28 `DC:206` & `DC:332` `weight`, `DC:329`
`weight_sum`), and `T.alloc_var("bool")` (K28 `DC:244` `retired`) into cell accesses `name[0]`
with record `⟨name, .var d none⟩`. However, `Exec.allocate` only accepts `.var` for `"int32"` /
`T.int32`, while its `.local sh ty` arm already accepts any dtype admitted by `Exec.region`
(`"int32"`, `"int64"`, `"uint32"`, `"bool"`, `"float32"`, `"float16"`, `"bfloat16"`). Note: on
quoted K28 (`CombinePatched`), the K28 rows clear end-to-end only after gap 2 (shaped
`T.alloc_local` inside `DC:276`).

In `DSL/Alloc.lean`, `.var d none` and `.local (.list [.integer 1]) d` have the exact same S1
space (`Space.local c t`), lifetime (`Lifetime.thread`), and address (`Allocation.addr`).
Mapping non-`int32` `.var d none` records through `ScalarAlloc.execAlloc` in `Scale/` (at
`Nested.withAllocs` / `Nested.entry`) therefore:
- keeps `Exec.allocate` and `Exec/Stmt.lean` untouched (0 frozen moves on `fork/main` and `#2887`);
- keeps `Program.threadBody` / `Scale.scopedBody` records untouched (preserving `#2983` and
  `UniformCells.Cells.scalarCells`);
- leaves `int32` `.var` records, initialized `.var d (some i)` records, and all shaped/shared/
  fragment/barrier/reducer allocations byte-identical (`execAlloc a = a`);
- preserves `AllocForm.space`, `AllocForm.lifetime`, `Allocation.addr`, and `AllocsScoped`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace ScalarAlloc

/-- Normalize an uninitialized non-`int32` `T.alloc_var(d)` allocation into its equivalent
1-element thread-local allocation `.local (.list [.integer 1]) d` so `Exec.allocate` admits it
through its `.local` arm without touching `Exec/Stmt.lean`. Leaves `int32` `.var`, initialized
`.var`, and every other allocation form unchanged. -/
def execAlloc (a : Allocation) : Allocation :=
  match a.form with
  | .var (.string "int32") none | .var (.ident `T.int32) none => a
  | .var d none => ⟨a.name, .local (.list [.integer 1]) d⟩
  | _ => a

/-- Apply `execAlloc` to a list of allocations. -/
def execAllocs (allocs : List Allocation) : List Allocation :=
  allocs.map execAlloc

/-- `execAlloc` preserves the allocation name. -/
theorem execAlloc_name (a : Allocation) : (execAlloc a).name = a.name := by
  unfold execAlloc; split <;> rfl

/-- `execAlloc` preserves the S1 space (`Space.local c t`) identically. -/
theorem execAlloc_space (a : Allocation) (c : Cta) (t : Nat) :
    (execAlloc a).form.space c t = a.form.space c t := by
  unfold execAlloc
  split <;> simp_all [AllocForm.space]

/-- `execAlloc` preserves the S1 lifetime (`Lifetime.thread`) identically. -/
theorem execAlloc_lifetime (a : Allocation) :
    (execAlloc a).form.lifetime = a.form.lifetime := by
  unfold execAlloc
  split <;> simp_all [AllocForm.lifetime]

/-- `execAlloc` preserves `Allocation.addr` identically at every offset. -/
theorem execAlloc_addr (a : Allocation) (c : Cta) (t offset : Nat) :
    (execAlloc a).addr c t offset = a.addr c t offset := by
  simp only [Allocation.addr, execAlloc_space, execAlloc_name]

/-- On `int32` `T.alloc_var` (`havocLocal := false`), `execAlloc` is the identity, and even its
`.local [1] d` form gives the exact same `Exec.allocate` frame as `.var d none` for every thread
`tid = some t`. -/
theorem allocate_local1_eq_var_int32 (st : Name → String) (cta : Cta) (f : Expr.Frame)
    (n : Name) (t : Nat) (consts : List (Name × Expr.Scalar)) :
    Exec.allocate st cta f ⟨n, .local (.list [.integer 1]) (.string "int32")⟩ (some t) consts
        (havocLocal := Bool.false) =
      Exec.allocate st cta f ⟨n, .var (.string "int32") none⟩ (some t) consts
        (havocLocal := Bool.false) := by
  simp [Exec.allocate, Exec.region, Allocation.addr, AllocForm.space, bind, Except.bind, pure, Except.pure]

/-- `Exec.allocate` (`havocLocal := false`, as used for `T.alloc_var`) succeeds on
`execAlloc ⟨n, .var (.string "int64") none⟩`, producing a 1-element `int64` region in
`Space.local cta t`. -/
theorem allocate_execAlloc_int64 (st : Name → String) (cta : Cta) (f : Expr.Frame)
    (n : Name) (t : Nat) (consts : List (Name × Expr.Scalar)) :
    Exec.allocate st cta f (execAlloc ⟨n, .var (.string "int64") none⟩) (some t) consts
        (havocLocal := Bool.false) =
      .ok { f with
        names := (n, .region ⟨⟨.local cta t, ⟨st n⟩, 0⟩, Expr.denseAxes [1], .int, true⟩) :: f.names,
        fixed := n :: f.fixed } := by
  simp [execAlloc, Exec.allocate, Exec.region, Allocation.addr, AllocForm.space,
    bind, Except.bind, pure, Except.pure]

/-- `Exec.allocate` (`havocLocal := false`, as used for `T.alloc_var`) succeeds on
`execAlloc ⟨n, .var (.string "float32") none⟩`, producing a 1-element `fp32` region in
`Space.local cta t`. -/
theorem allocate_execAlloc_float32 (st : Name → String) (cta : Cta) (f : Expr.Frame)
    (n : Name) (t : Nat) (consts : List (Name × Expr.Scalar)) :
    Exec.allocate st cta f (execAlloc ⟨n, .var (.string "float32") none⟩) (some t) consts
        (havocLocal := Bool.false) =
      .ok { f with
        names := (n, .region ⟨⟨.local cta t, ⟨st n⟩, 0⟩, Expr.denseAxes [1], .fp32, false⟩) :: f.names,
        fixed := n :: f.fixed } := by
  simp [execAlloc, Exec.allocate, Exec.region, Allocation.addr, AllocForm.space,
    bind, Except.bind, pure, Except.pure]

/-- `Exec.allocate` (`havocLocal := false`, as used for `T.alloc_var`) succeeds on
`execAlloc ⟨n, .var (.string "bool") none⟩`, producing a 1-element `bool` region in
`Space.local cta t`. -/
theorem allocate_execAlloc_bool (st : Name → String) (cta : Cta) (f : Expr.Frame)
    (n : Name) (t : Nat) (consts : List (Name × Expr.Scalar)) :
    Exec.allocate st cta f (execAlloc ⟨n, .var (.string "bool") none⟩) (some t) consts
        (havocLocal := Bool.false) =
      .ok { f with
        names := (n, .region ⟨⟨.local cta t, ⟨st n⟩, 0⟩, Expr.denseAxes [1], .bool, false⟩) :: f.names,
        fixed := n :: f.fixed } := by
  simp [execAlloc, Exec.allocate, Exec.region, Allocation.addr, AllocForm.space,
    bind, Except.bind, pure, Except.pure]

/-- An unsupported dtype (e.g., `"int8"`) is still refused by `Exec.allocate` after `execAlloc`. -/
theorem allocate_execAlloc_unsupported (st : Name → String) (cta : Cta) (f : Expr.Frame)
    (n : Name) (t : Nat) (consts : List (Name × Expr.Scalar)) :
    Exec.allocate st cta f (execAlloc ⟨n, .var (.string "int8") none⟩) (some t) consts =
      .error "unsupported tensor dtype" := by
  simp [execAlloc, Exec.allocate, Exec.region, bind, Except.bind, pure, Except.pure]

end ScalarAlloc
end VeriTile.TileLang.Scale
