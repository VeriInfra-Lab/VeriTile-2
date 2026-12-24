import VeriTile.TileLang
import VeriTile.TileLang.Scale.PutCutMeta
import VeriTile.Meta.StatementAudit

/-! #2804 F3. The `T.put_warp` cut arm of the TileScale cursor on DeepEP sites, at TileScale
`9ba8a605` (the DeepEP pin), where `put_warp` lowers to `tl::cp_warp` (`remote_copy.cc:91–122`,
`copy.h:198–220`). The closure constant `hidden` is a Python int, which TVMScript folds to a
literal when it parses the kernel; here it is the literal 64. Every DeepEP `put_warp` site passes
`enable_aggressive_vectorize=True`, which the cut refuses (DL-113); the positive tests below
quote the sites with that flag dropped. They also bind the `T.alloc_var` locals (`token_idx`,
`dst_slot_idx`, `total_offset`) as names: that is the form before the thread-body rewrite of
`Scale/Scoped.lean`, which turns each use into the cell read `x[0]`. The cut refuses that
rewritten form ("expected scalar put_warp indices", `dd363_rewritten`, DL-113).

- **Lane footprint, int cells, K25 `DD:363–370`.** `T.put_warp(T.address_of(x[token_idx, 0]),
  T.address_of(channel_x_buffers[responsible_channel, rank, dst_slot_idx, 0]), hidden,
  dst_pe=responsible_rank, unroll_factor=4)` on int32 buffers. Thread 35 (lane 3) of rank 1
  loads `x[1, 3]`, stores the loaded value to `channel_x_buffers[0, 1, 1, 3]` on rank 2, then
  does the same for column 35, and then resumes with the rest, without the reserved bindings.
- **Lane footprint, local, K25 `DD:471–478`.** `T.put_warp(..., recv_x[total_offset + chunk_idx, 0],
  hidden, -1, 5)`: the destination stays on rank 1.
- **bf16, symbolic, pre-rewrite form** (`dd363_bf16`, `dc189_bf16`): for every value `v` of the
  bf16 cell, the load of `x[1, 3]` is followed by the store of exactly `v`, at `DD:363` and at K28
  `DC:189–196`, with the locals bound as names.
- **As written.** Both sites pass `enable_aggressive_vectorize=True`; for every cursor and
  thread the F3 arm `resolvePutWarp` refuses them (`dd363_as_written`, `dc189_as_written`, DL-113);
  `resolveCut` sends them to the F3b arm (`TileLangScalePutVecCut`).
- **Rewritten.** `DD:363` without the flag but with the locals as the cell reads `token_idx[0]`
  and `dst_slot_idx[0]` is refused (`dd363_rewritten`, DL-113).
- **Refusals.** A non-literal size; a size past the end of the row; overlapping ranges; a
  non-literal peer `-1`; a CTA agent; a lane with no element; mixed dtypes; uint32 and pointer
  cells.
- **Mutation.** Dropping `dst_pe` keeps the store on rank 1, which the `DD:363` test rules out. -/

namespace VeriTile.Tests.TileLangScalePutCut
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

private def thread : Agent := .thread cta 1 35

def ctx : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (1, 35)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Rank 1 of 4, thread 35. -/
def frame (dtype : TileDType) : Expr.Frame :=
  { memory := .single default, fixed := [], floats := none,
    names := [(`rank, .integer 1), (`responsible_channel, .integer 0), (`responsible_rank, .integer 2),
      (`send_rank_id, .integer 2), (`token_idx, .integer 1), (`i, .integer 0), (`dst_slot_idx, .integer 1),
      (`total_offset, .integer 0), (`chunk_idx, .integer 1), (`token_idx_in_buffer, .integer 0),
      (`m1, .integer (-1)), (MemCut.ranksName, .integer 4),
      (`x, global "x" [2, 64] dtype), (`channel_x_buffers, global "channel_x_buffers" [1, 4, 2, 64] dtype),
      (`recv_x, global "recv_x" [2, 64] dtype), (`y, global "y" [2, 64] .fp32)] }

def addr (b : Name) (cs : List Value) : Value := .call `T.address_of [.pos (.index b (cs.map .atIndex))]

def xSrc : Value := addr `x [.ident `token_idx, .integer 0]

def slot : Value := addr `channel_x_buffers
  [.ident `responsible_channel, .ident `rank, .ident `dst_slot_idx, .integer 0]

def vectorized : List Argument := [.keyword `enable_aggressive_vectorize (.boolean Bool.true)]

/-- `DD:363–370`, with the given size operand and trailing arguments. -/
def dd363 (size : Value) (tail : List Argument) : Statement :=
  .invoke `T.put_warp ([.pos xSrc, .pos slot, .pos size, .keyword `dst_pe (.ident `responsible_rank),
    .keyword `unroll_factor (.integer 4)] ++ tail)

/-- `DC:189–196`, with the given size operand and trailing arguments. -/
def dc189 (size : Value) (tail : List Argument) : Statement :=
  .invoke `T.put_warp ([.pos (addr `x [.binary .add (.ident `token_idx) (.ident `i), .integer 0]), .pos slot,
    .pos size, .keyword `dst_pe (.ident `send_rank_id), .keyword `unroll_factor (.integer 4)] ++ tail)

/-- `DD:471–478`: a local copy, `dst_pe` the literal `-1`, unroll factor 5. -/
def dd471 : Statement :=
  .invoke `T.put_warp [.pos (addr `channel_x_buffers
      [.ident `responsible_channel, .ident `responsible_rank, .ident `token_idx_in_buffer, .integer 0]),
    .pos (addr `recv_x [.binary .add (.ident `total_offset) (.ident `chunk_idx), .integer 0]),
    .pos (.integer 64), .pos (.neg (.integer 1)), .pos (.integer 5)]

/-- `z = 1`, a statement after the call. -/
def z1 : Statement := .assign (.variable `z) (.integer 1)

/-- Drive the cursor: each cut is resolved after its (empty) segment and given one result list.
Returns the events with their payloads and the final rest and reserved step binding. -/
noncomputable def trace : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PutCut.stepName).isSome))
  | vs :: rest, p =>
    match p.cutAfter ctx layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := trace rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def int (i : Int) : Option MemCell := some (.of .int i)

/-! ## Lane footprint on int cells -/

/-- **K25 `DD:363–370`, int cells.** Lane 3 copies columns 3 and 35 of `x[1]`, each as a plain
load and then a plain store of the loaded cell to the slot on rank 2, then resumes at `z = 1`
with no reserved binding left. -/
theorem dd363_lane :
    trace [[int 7], [], [int (-5)], []] (Cursor.start (frame .int) [dd363 (.integer 64) [], z1]) =
      ([(.access .load ⟨.global 1, ⟨"x"⟩, 67⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"channel_x_buffers"⟩, 195⟩ .plain, .store (.of .int 7)),
        (.access .load ⟨.global 1, ⟨"x"⟩, 99⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"channel_x_buffers"⟩, 227⟩ .plain, .store (.of .int (-5)))],
       some ([z1], Bool.false)) := by
  rfl'

/-- The lane has exactly two pairs: a fifth cut finds no further event. -/
example : (trace [[int 7], [], [int (-5)], [], []]
    (Cursor.start (frame .int) [dd363 (.integer 64) []])).1.length = 4 := by
  rfl'

/-- **K25 `DD:471–478`, int cells.** The literal `-1` keeps the destination `recv_x[1, 3]` on
rank 1. -/
theorem dd471_lane :
    (trace [[int 9], []] (Cursor.start (frame .int) [dd471])).1 =
      [(.access .load ⟨.global 1, ⟨"channel_x_buffers"⟩, 259⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"recv_x"⟩, 67⟩ .plain, .store (.of .int 9))] := by
  rfl'

/-- The load needs exactly one returned cell. -/
example : (trace [[]] (Cursor.start (frame .int) [dd363 (.integer 64) []])).2 = none := by
  rfl'

/-! ## bf16, symbolic in the value -/

private theorem plan363 : (Cursor.start (frame .bf16) [] []).putDone.putPlan thread
      [.pos xSrc, .pos slot, .pos (.integer 64), .keyword `dst_pe (.ident `responsible_rank),
       .keyword `unroll_factor (.integer 4)] =
    .ok ⟨⟨.global 1, ⟨"x"⟩, 64⟩, ⟨.global 2, ⟨"channel_x_buffers"⟩, 192⟩, 64⟩ := by
  rfl'

private theorem plan189 : (Cursor.start (frame .bf16) [] []).putDone.putPlan thread
      [.pos (addr `x [.binary .add (.ident `token_idx) (.ident `i), .integer 0]), .pos slot,
       .pos (.integer 64), .keyword `dst_pe (.ident `send_rank_id), .keyword `unroll_factor (.integer 4)] =
    .ok ⟨⟨.global 1, ⟨"x"⟩, 64⟩, ⟨.global 2, ⟨"channel_x_buffers"⟩, 192⟩, 64⟩ := by
  rfl'

/-- **K25 `DD:363–370`, bf16, pre-rewrite form** (the locals bound as names). For every bf16 value `v`: thread 35 loads `x[1, 3]`, and for the
returned cell `v` the next cut stores exactly `v` to `channel_x_buffers[0, 1, 1, 3]` on rank 2. -/
theorem dd363_bf16 (v : WithBot ℝ) :
    ∃ k1, (Cursor.start (frame .bf16) [dd363 (.integer 64) []]).cutAfter ctx layout (frame .bf16) =
        .ok (.emitGroup ⟨thread, .access .load ⟨.global 1, ⟨"x"⟩, 67⟩ .plain, .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.bf16, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
        .ok (.emitGroup ⟨thread, .access .store ⟨.global 2, ⟨"channel_x_buffers"⟩, 195⟩ .plain,
          .store ⟨.bf16, v⟩⟩ [] k2) := by
  obtain ⟨k1, h1, h2⟩ := Cursor.putWarp_pair (ctx := ctx) (p := Cursor.start (frame .bf16) [dd363 (.integer 64) []])
    (layout := layout) (f := frame .bf16) (ss := []) (j := 0) rfl rfl rfl plan363 rfl (by decide)
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.bf16, v⟩ (.float .bf16 v) rfl
  exact ⟨k1, h1, p1, hp1, fun σ => (h3 σ).imp fun _ h => h.1⟩

/-- **K28 `DC:189–196`, bf16, pre-rewrite form.** The same pair for the combine sender, with `x[token_idx + i, 0]`
and `dst_pe=send_rank_id`. -/
theorem dc189_bf16 (v : WithBot ℝ) :
    ∃ k1, (Cursor.start (frame .bf16) [dc189 (.integer 64) []]).cutAfter ctx layout (frame .bf16) =
        .ok (.emitGroup ⟨thread, .access .load ⟨.global 1, ⟨"x"⟩, 67⟩ .plain, .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.bf16, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
        .ok (.emitGroup ⟨thread, .access .store ⟨.global 2, ⟨"channel_x_buffers"⟩, 195⟩ .plain,
          .store ⟨.bf16, v⟩⟩ [] k2) := by
  obtain ⟨k1, h1, h2⟩ := Cursor.putWarp_pair (ctx := ctx) (p := Cursor.start (frame .bf16) [dc189 (.integer 64) []])
    (layout := layout) (f := frame .bf16) (ss := []) (j := 0) rfl rfl rfl plan189 rfl (by decide)
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.bf16, v⟩ (.float .bf16 v) rfl
  exact ⟨k1, h1, p1, hp1, fun σ => (h3 σ).imp fun _ h => h.1⟩

/-! ## The sites as written -/

/-- **`DD:363–370` as written** passes `enable_aggressive_vectorize=True`: for every cursor, size
operand and thread, the F3 arm `resolvePutWarp` refuses it (DL-113). `resolveCut` sends it to
the vectorized arm `resolvePutWarpVec` (F3b, `TileLangScalePutVecCut`). -/
theorem dd363_as_written (q : Cursor) (size : Value) (c : Cta) (g t : Nat) :
    q.resolvePutWarp (dd363 size vectorized) (.thread c g t) ([.pos xSrc, .pos slot, .pos size, .keyword `dst_pe (.ident `responsible_rank),
        .keyword `unroll_factor (.integer 4)] ++ vectorized) =
      .error "vectorized put_warp is not modelled (DL-113)" := by
  simp only [Cursor.resolvePutWarp, Cursor.putPlan_vectorized (q := q.putDone) (by rfl) rfl]
  rfl

/-- **`DC:189–196` as written** is refused in the same way. -/
theorem dc189_as_written (q : Cursor) (size : Value) (c : Cta) (g t : Nat) :
    q.resolvePutWarp (dc189 size vectorized) (.thread c g t) ([.pos (addr `x [.binary .add (.ident `token_idx) (.ident `i), .integer 0]), .pos slot,
        .pos size, .keyword `dst_pe (.ident `send_rank_id), .keyword `unroll_factor (.integer 4)] ++ vectorized) =
      .error "vectorized put_warp is not modelled (DL-113)" := by
  simp only [Cursor.resolvePutWarp, Cursor.putPlan_vectorized (q := q.putDone) (by rfl) rfl]
  rfl

/-! ## Refusals -/

noncomputable def cutOf (f : Expr.Frame) (s : Statement) (a : Agent := thread) : Except String Unit :=
  match (Cursor.start f [] []).resolveCut s a layout with
  | .ok _ => .ok ()
  | .error e => .error e

/-- The closure constant left as a name: the size must be a literal. -/
example : cutOf (frame .int) (dd363 (.ident `hidden) []) = .error "expected a literal put_warp size" := by
  rfl'

/-- A size past the end of the row of `x`. -/
example : cutOf (frame .int) (dd363 (.integer 65) []) = .error "slice outside region" := by
  rfl'

/-- Overlapping ranges: a local copy of `x[1, 0:64]` onto `x[1, 0:64]` shifted by sixteen, after a copy past the end of the row. -/
example : cutOf (frame .int) (.invoke `T.put_warp [.pos (addr `x [.integer 1, .integer 0]),
      .pos (addr `x [.integer 0, .integer 1]), .pos (.integer 64)]) = .error "slice outside region" ∧
    cutOf (frame .int) (.invoke `T.put_warp [.pos (addr `x [.integer 1, .integer 0]),
      .pos (addr `x [.integer 1, .integer 16]), .pos (.integer 32)]) =
      .error "put_warp ranges are not disjoint" := by
  refine ⟨by rfl', by rfl'⟩

/-- A non-literal peer operand equal to `-1`. -/
example : cutOf (frame .int) (.invoke `T.put_warp [.pos xSrc, .pos slot, .pos (.integer 64),
      .keyword `dst_pe (.ident `m1)]) = .error "non-literal peer -1" := by
  rfl'

/-- A CTA agent: each thread is its own actor. -/
example : cutOf (frame .int) (dd363 (.integer 64) []) (.cta cta) = .error "put_warp needs a thread agent" := by
  rfl'

/-- Lane 3 has no element of a 3-element copy. -/
example : cutOf (frame .int) (dd363 (.integer 3) []) = .error "put_warp lane has no element" := by
  rfl'

/-- **`DD:363` after the thread-body rewrite** (flag dropped): the `T.alloc_var` locals
`token_idx` and `dst_slot_idx` are read as the cells `token_idx[0]` and `dst_slot_idx[0]`, which
the cut refuses as indices (DL-113). -/
theorem dd363_rewritten :
    cutOf (frame .int) (.invoke `T.put_warp
      [.pos (addr `x [.index `token_idx [.atIndex (.integer 0)], .integer 0]),
       .pos (addr `channel_x_buffers [.ident `responsible_channel, .ident `rank,
         .index `dst_slot_idx [.atIndex (.integer 0)], .integer 0]),
       .pos (.integer 64), .keyword `dst_pe (.ident `responsible_rank),
       .keyword `unroll_factor (.integer 4)]) =
      .error "expected scalar put_warp indices" := by
  rfl'

/-- uint32 cells (`.nat`): `toScalar` has no scalar for them. -/
example : cutOf (frame .nat) (dd363 (.integer 64) []) = .error "unsupported put_warp dtype" := by
  rfl'

/-- Pointer cells. -/
example : cutOf (frame .ptr) (dd363 (.integer 64) []) = .error "unsupported put_warp dtype" := by
  rfl'

/-- A bf16 source and an fp32 destination. -/
example : cutOf (frame .bf16) (.invoke `T.put_warp [.pos xSrc, .pos (addr `y [.integer 0, .integer 0]),
      .pos (.integer 64)]) = .error "put_warp source and destination dtypes differ" := by
  rfl'

/-- **Mutation.** Without `dst_pe`, the same store stays on rank 1, so it is not the `DD:363`
event. -/
example :
    (trace [[int 7], []] (Cursor.start (frame .int) [.invoke `T.put_warp
        [.pos xSrc, .pos slot, .pos (.integer 64)]])).1 =
      [(.access .load ⟨.global 1, ⟨"x"⟩, 67⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"channel_x_buffers"⟩, 195⟩ .plain, .store (.of .int 7))] ∧
    (Event.access .store ⟨.global 1, ⟨"channel_x_buffers"⟩, 195⟩ .plain : Event) ≠
      .access .store ⟨.global 2, ⟨"channel_x_buffers"⟩, 195⟩ .plain := by
  refine ⟨by rfl', by decide⟩

#axiomsClean VeriTile.TileLang.Scale.PutCut.ofScalar_toScalar
#axiomsClean VeriTile.TileLang.Scale.PutCut.disjoint_ne
#axiomsClean VeriTile.TileLang.Scale.PutCut.lane_elem_iff
#axiomsClean VeriTile.TileLang.Scale.PutCut.step_load
#axiomsClean VeriTile.TileLang.Scale.PutCut.step_store
#axiomsClean VeriTile.TileLang.Scale.PutCut.step_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_putWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.putPlan_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.putPlan_vectorized
#axiomsClean VeriTile.TileLang.Scale.Cursor.putPlan_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.putPlan_disjoint
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutWarp_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutWarp_nonThread
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutWarp_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutWarp_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.putWarp_pair
#axiomsClean VeriTile.Tests.TileLangScalePutCut.dd363_lane
#axiomsClean VeriTile.Tests.TileLangScalePutCut.dd471_lane
#axiomsClean VeriTile.Tests.TileLangScalePutCut.dd363_bf16
#axiomsClean VeriTile.Tests.TileLangScalePutCut.dc189_bf16
#axiomsClean VeriTile.Tests.TileLangScalePutCut.dd363_as_written
#axiomsClean VeriTile.Tests.TileLangScalePutCut.dc189_as_written
#axiomsClean VeriTile.Tests.TileLangScalePutCut.dd363_rewritten

end VeriTile.Tests.TileLangScalePutCut
