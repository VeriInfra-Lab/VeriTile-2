import VeriTile.TileLang
import VeriTile.TileLang.Scale.PutVecCutMeta
import VeriTile.Meta.StatementAudit

/-! #2804 F3b. The vectorized `T.put_warp` cut arm (`Cursor.resolvePutWarpVec`) and the hoisting
of `T.alloc_var` cell indices (`PutVec.hoistList`) on the DeepEP sites as written, at TileScale
`9ba8a605` (`cp_warp<N, U, true>`, `copy.h:230–242`).

Every DeepEP `put_warp` site needs the three parts of the row:
- `enable_aggressive_vectorize=True`: 16-byte chunks, chunk `j` on lane `j % 32`;
- the size `hidden`, a factory argument, bound by the launch (`hidden` is a fixed name bound to
  a natural, the #2580 admission style);
- indices that read `T.alloc_var` locals: after the thread-body rewrite of `Scale/Scoped.lean`
  each is the cell read `x[0]`, which `hoistList` moves into a local assignment before the call.

The sites: K25 `DD:363–370` (the cached dispatch `DD:632–639` is the same text), K25
`DD:471–478` (`DD:712–719` is the same text) and K28 `DC:189–196`, each in its post-rewrite form.

- **Lane footprints, int32 cells** (`dd363_lane`, `dd471_lane`, `dc189_lane`), with
  `hidden = 256`: 64 chunks of 4. Thread 35 (lane 3) of rank 1 first runs the hoisted reads of
  its own cells, then copies chunks 3 and 35 (elements 12–15 and 140–143), each element a
  plain load and then a plain store of the loaded cell, and then resumes with no reserved binding.
- **bf16, symbolic** (`dd363_bf16`): for every value `v`, at `hidden = 64` (8 chunks of 8), the
  load of element 24 is followed by the store of exactly `v`.
- **Refusals:** a misaligned start, a size that is not a multiple of 16 bytes, an unbound size,
  a size bound to a name that is not a launch binder, a dtype with no byte size, and the
  unhoisted cell index.
- **Mutation:** with chunk `j` on lane `j % 16` in `PutVec.elem`, `dd363_lane` fails (the second
  chunk of lane 3 would be chunk 19). -/

namespace VeriTile.Tests.TileLangScalePutVecCut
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

/-- The thread's own `T.alloc_var` cell, as `Scale/Scoped.lean` allocates it. -/
private def cell (name : String) : Expr.Scalar :=
  .region ⟨⟨.local cta 35, ⟨name⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩

/-- Rank 1 of 4, thread 35, with `hidden` a launch binder bound to `h`. -/
def frame (dtype : TileDType) (h : Nat) (fixed : List Name := [`hidden]) : Expr.Frame :=
  { memory := .single default, fixed, floats := none,
    names := [(`hidden, .integer h), (`rank, .integer 1), (`responsible_channel, .integer 0),
      (`responsible_rank, .integer 2), (`send_rank_id, .integer 2), (`i, .integer 0),
      (`chunk_idx, .integer 1), (`token_idx_in_buffer, .integer 0), (MemCut.ranksName, .integer 4),
      (`token_idx, cell "token_idx"), (`dst_slot_idx, cell "dst_slot_idx"),
      (`total_offset, cell "total_offset"),
      (`x, global "x" [2, h] dtype), (`channel_x_buffers, global "channel_x_buffers" [1, 4, 2, h] dtype),
      (`recv_x, global "recv_x" [2, h] dtype)] }

/-- The cells hold `token_idx = 1`, `dst_slot_idx = 1` and `total_offset = 0`. -/
def memory : DistState :=
  (((DistState.single default).putCell ⟨.local cta 35, ⟨"token_idx"⟩, 0⟩ (.of .int 1)).putCell
    ⟨.local cta 35, ⟨"dst_slot_idx"⟩, 0⟩ (.of .int 1)).putCell ⟨.local cta 35, ⟨"total_offset"⟩, 0⟩ (.of .int 0)

def addr (b : Name) (cs : List Value) : Value := .call `T.address_of [.pos (.index b (cs.map .atIndex))]

/-- The post-rewrite read of the local `x`. -/
def rd (x : Name) : Value := .index x PutVec.zero

def vec : Argument := .keyword `enable_aggressive_vectorize (.boolean Bool.true)

/-- `DD:363–370` after the rewrite (and `DD:632–639`). -/
def dd363 (size : Value := .ident `hidden) (src : List Value := [rd `token_idx, .integer 0]) : Statement :=
  .invoke `T.put_warp [.pos (addr `x src),
    .pos (addr `channel_x_buffers [.ident `responsible_channel, .ident `rank, rd `dst_slot_idx, .integer 0]),
    .pos size, .keyword `dst_pe (.ident `responsible_rank), .keyword `unroll_factor (.integer 4), vec]

/-- `DD:471–478` after the rewrite (and `DD:712–719`): a local copy, unroll factor 5. -/
def dd471 : Statement :=
  .invoke `T.put_warp [.pos (addr `channel_x_buffers
      [.ident `responsible_channel, .ident `responsible_rank, .ident `token_idx_in_buffer, .integer 0]),
    .pos (addr `recv_x [.binary .add (rd `total_offset) (.ident `chunk_idx), .integer 0]),
    .pos (.ident `hidden), .pos (.neg (.integer 1)), .pos (.integer 5), vec]

/-- K28 `DC:189–196` after the rewrite. -/
def dc189 : Statement :=
  .invoke `T.put_warp [.pos (addr `x [.binary .add (rd `token_idx) (.ident `i), .integer 0]),
    .pos (addr `channel_x_buffers [.ident `responsible_channel, .ident `rank, rd `dst_slot_idx, .integer 0]),
    .pos (.ident `hidden), .keyword `dst_pe (.ident `send_rank_id), .keyword `unroll_factor (.integer 4), vec]

def z1 : Statement := .assign (.variable `z) (.integer 1)

/-- Drive the cursor as `Cursor.program` does: run the segment from `memory`, resolve the cut in
the post-segment frame, and feed it one result list. -/
noncomputable def trace : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PutCut.stepName).isSome))
  | vs :: rest, p =>
    match p.after ctx memory with
    | .ok f => match p.cutAfter ctx layout f with
      | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
        | .ok p' => let r := trace rest p'; ((e, d) :: r.1, r.2)
        | .error _ => ([(e, d)], none)
      | _ => ([], none)
    | .error _ => ([], none)

def int (i : Int) : Option MemCell := some (.of .int i)

/-! ## Hoisting -/

/-- The two cell reads of `DD:363` move into assignments before the call. -/
theorem dd363_hoist : PutVec.hoistList [dd363] =
    [.assign (.variable (PutVec.cellName `token_idx)) (rd `token_idx),
     .assign (.variable (PutVec.cellName `dst_slot_idx)) (rd `dst_slot_idx),
     .invoke `T.put_warp [.pos (addr `x [.ident (PutVec.cellName `token_idx), .integer 0]),
      .pos (addr `channel_x_buffers [.ident `responsible_channel, .ident `rank,
        .ident (PutVec.cellName `dst_slot_idx), .integer 0]),
      .pos (.ident `hidden), .keyword `dst_pe (.ident `responsible_rank),
      .keyword `unroll_factor (.integer 4), vec]] := by
  rfl

/-! ## Lane footprints on int32 cells -/

private def ld (b : String) (r o : Nat) : Event × AccessValue := (.access .load ⟨.global r, ⟨b⟩, o⟩ .plain, .noValue)

private def st (b : String) (r o : Nat) (v : Int) : Event × AccessValue :=
  (.access .store ⟨.global r, ⟨b⟩, o⟩ .plain, .store (.of .int v))

private def vals : List (List (Option MemCell)) := (List.range 8).flatMap fun k => [[int k], []]

private def pairs (sb db : String) (sr dr so d0 : Nat) : List (Event × AccessValue) :=
  ((List.range 4).map (12 + ·) ++ (List.range 4).map (140 + ·)).zipIdx.flatMap fun (p : Nat × Nat) =>
    [ld sb sr (so + p.1), st db dr (d0 + p.1) p.2]

/-- **K25 `DD:363–370`.** Thread 35 reads `token_idx = 1` and `dst_slot_idx = 1` from its own
cells, then copies `x[1, e]` to `channel_x_buffers[0, 1, 1, e]` on rank 2 for the elements
`e` of chunks 3 and 35, and resumes at `z = 1` with no reserved binding. -/
theorem dd363_lane :
    trace vals (Cursor.start (frame .int 256) (PutVec.hoistList [dd363] ++ [z1])) =
      (pairs "x" "channel_x_buffers" 1 2 256 (3 * 256), some ([z1], Bool.false)) := by
  rfl'

/-- The lane has exactly eight pairs: a seventeenth cut finds no further event. -/
example : (trace (vals ++ [[int 0]]) (Cursor.start (frame .int 256) (PutVec.hoistList [dd363]))).1.length
    = 16 := by
  rfl'

/-- **K25 `DD:471–478`.** From `channel_x_buffers[0, 2, 0, e]`, the literal `-1` keeps `recv_x[0 + 1, e]` on rank 1; the row index reads
`total_offset = 0` from the thread's cell. -/
theorem dd471_lane :
    (trace vals (Cursor.start (frame .int 256) (PutVec.hoistList [dd471]))).1 =
      pairs "channel_x_buffers" "recv_x" 1 1 1024 256 := by
  rfl'

/-- **K28 `DC:189–196`.** `x[token_idx + i, e]` with `token_idx = 1` from the cell and `i = 0`. -/
theorem dc189_lane :
    (trace vals (Cursor.start (frame .int 256) (PutVec.hoistList [dc189]))).1 =
      pairs "x" "channel_x_buffers" 1 2 256 (3 * 256) := by
  rfl'

/-- **Mutation.** With chunk `j` on lane `j % 16`, the fifth element of lane 3 would be element
`(3 + 16) * 4 = 76` (chunk 19); the cut issues element 140 (chunk 35) instead. -/
example : (trace (vals.take 9) (Cursor.start (frame .int 256) (PutVec.hoistList [dd363]))).1.getLast? =
      some (ld "x" 1 (256 + 140)) ∧
    (ld "x" 1 (256 + 140)).1 ≠ (ld "x" 1 (256 + (3 + 16 * 1) * 4)).1 := by
  refine ⟨by rfl', by decide⟩

/-! ## bf16, symbolic in the value -/

/-- The frame after the hoisted reads of `DD:363`. -/
def hoisted (h : Nat) : Expr.Frame :=
  {frame .bf16 h with names := (PutVec.cellName `dst_slot_idx, .integer 1) ::
    (PutVec.cellName `token_idx, .integer 1) :: (frame .bf16 h).names}

def dd363h : Statement := (PutVec.hoistList [dd363]).getLast!

private theorem args363 : dd363h = .invoke `T.put_warp
    [.pos (addr `x [.ident (PutVec.cellName `token_idx), .integer 0]),
     .pos (addr `channel_x_buffers [.ident `responsible_channel, .ident `rank,
       .ident (PutVec.cellName `dst_slot_idx), .integer 0]),
     .pos (.ident `hidden), .keyword `dst_pe (.ident `responsible_rank),
     .keyword `unroll_factor (.integer 4), vec] := by
  rfl

private theorem plan363 : (Cursor.start (hoisted 64) [] []).putDone.putPlanVec thread
    [.pos (addr `x [.ident (PutVec.cellName `token_idx), .integer 0]),
     .pos (addr `channel_x_buffers [.ident `responsible_channel, .ident `rank,
       .ident (PutVec.cellName `dst_slot_idx), .integer 0]),
     .pos (.ident `hidden), .keyword `dst_pe (.ident `responsible_rank),
     .keyword `unroll_factor (.integer 4), vec] =
    .ok (⟨⟨.global 1, ⟨"x"⟩, 64⟩, ⟨.global 2, ⟨"channel_x_buffers"⟩, 192⟩, 64⟩, 8) := by
  rfl'

/-- **K25 `DD:363–370`, bf16.** For every bf16 value `v`: in the frame after the hoisted reads,
thread 35 loads `x[1, 24]` (element 0 of chunk 3), and for the returned cell `v` the next cut
stores exactly `v` to `channel_x_buffers[0, 1, 1, 24]` on rank 2. -/
theorem dd363_bf16 (v : WithBot ℝ) :
    ∃ k1, (Cursor.start (hoisted 64) [dd363h]).cutAfter ctx layout (hoisted 64) =
        .ok (.emitGroup ⟨thread, .access .load ⟨.global 1, ⟨"x"⟩, 88⟩ .plain, .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.bf16, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
        .ok (.emitGroup ⟨thread, .access .store ⟨.global 2, ⟨"channel_x_buffers"⟩, 216⟩ .plain,
          .store ⟨.bf16, v⟩⟩ [] k2) := by
  rw [args363]
  obtain ⟨k1, h1, h2⟩ := Cursor.putWarpVec_pair (ctx := ctx) (layout := layout) (f := hoisted 64)
    (p := Cursor.start (hoisted 64) [.invoke `T.put_warp _]) (ss := []) (j := 0)
    rfl rfl rfl rfl plan363 rfl (by decide)
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.bf16, v⟩ (.float .bf16 v) rfl
  exact ⟨k1, h1, p1, hp1, fun σ => (h3 σ).imp fun _ h => h.1⟩

/-! ## Refusals -/

noncomputable def cutOf (f : Expr.Frame) (s : Statement) : Except String Unit :=
  match (Cursor.start f [] []).resolveCut s thread layout with
  | .ok _ => .ok ()
  | .error e => .error e

/-- The frame after the hoisted reads, int32 cells. -/
def hoistedInt (h : Nat) (fixed : List Name := [`hidden]) : Expr.Frame :=
  {frame .int h fixed with names := (PutVec.cellName `dst_slot_idx, .integer 1) ::
    (PutVec.cellName `token_idx, .integer 1) :: (frame .int h).names}

private def src363 (col : Nat) : List Value := [.ident (PutVec.cellName `token_idx), .integer col]

private def dd363n (size : Value) (col : Nat := 0) : Statement :=
  .invoke `T.put_warp [.pos (addr `x (src363 col)),
    .pos (addr `channel_x_buffers [.ident `responsible_channel, .ident `rank,
      .ident (PutVec.cellName `dst_slot_idx), .integer 0]),
    .pos size, .keyword `dst_pe (.ident `responsible_rank), .keyword `unroll_factor (.integer 4), vec]

/-- The admitted control: the same call from column 0. -/
example : cutOf (hoistedInt 256) (dd363n (.ident `hidden)) = .ok () := by rfl'

/-- **Misaligned:** from column 1, `x[1, 1]` is not on a 16-byte boundary. -/
example : cutOf (hoistedInt 256) (dd363n (.integer 8) 1) =
    .error "vectorized put_warp range is not 16-byte aligned" := by rfl'

/-- **Not a multiple of 16 bytes:** six int32 cells are 24 bytes. -/
example : cutOf (hoistedInt 256) (dd363n (.integer 6)) =
    .error "vectorized put_warp size is not a multiple of 16 bytes" := by rfl'

/-- **Unbound size:** `hidden` bound, but not a launch binder. -/
example : cutOf (hoistedInt 256 []) (dd363n (.ident `hidden)) = .error "unbound put_warp size" := by rfl'

/-- **Unbound size:** a name with no binding. -/
example : cutOf (hoistedInt 256) (dd363n (.ident `num_hidden)) = .error "unbound put_warp size" := by rfl'

/-- A size that is not a literal or a name. -/
example : cutOf (hoistedInt 256) (dd363n (.binary .mul (.ident `hidden) (.integer 2))) =
    .error "expected a literal or launch-bound put_warp size" := by rfl'

/-- A dtype with no byte size (the exact reals). -/
example : cutOf {hoistedInt 256 with names := (hoistedInt 256).names.map fun
      | (n, .region r) => (n, .region {r with dtype := .real}) | x => x}
    (dd363n (.ident `hidden)) = .error "unsupported vectorized put_warp dtype" := by rfl'

/-- **Unhoisted:** the post-rewrite cell read in an index is refused by the cut itself. -/
example : cutOf (frame .int 256) dd363 = .error "expected scalar put_warp indices" := by rfl'

/-- Without the flag, the F3 arm still requires a literal size. -/
example : cutOf (hoistedInt 256) (.invoke `T.put_warp [.pos (addr `x (src363 0)),
    .pos (addr `recv_x [.integer 0, .integer 0]), .pos (.ident `hidden)]) =
    .error "expected a literal put_warp size" := by rfl'

#axiomsClean VeriTile.TileLang.Scale.PutVec.chunk_pos
#axiomsClean VeriTile.TileLang.Scale.PutVec.elem_one
#axiomsClean VeriTile.TileLang.Scale.PutVec.lane_elem_iff
#axiomsClean VeriTile.TileLang.Scale.PutVec.step_load
#axiomsClean VeriTile.TileLang.Scale.PutVec.step_store
#axiomsClean VeriTile.TileLang.Scale.PutVec.hoistPut_of_nil
#axiomsClean VeriTile.TileLang.Scale.PutVec.hoist_binds
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_putWarpVec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_putWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.putPlan_scalar
#axiomsClean VeriTile.TileLang.Scale.Cursor.putPlanVec_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.putPlanVec_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.putPlanVec_disjoint
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutWarpVec_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolvePutWarpVec_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.putWarpVec_pair
#axiomsClean VeriTile.Tests.TileLangScalePutVecCut.dd363_hoist
#axiomsClean VeriTile.Tests.TileLangScalePutVecCut.dd363_lane
#axiomsClean VeriTile.Tests.TileLangScalePutVecCut.dd471_lane
#axiomsClean VeriTile.Tests.TileLangScalePutVecCut.dc189_lane
#axiomsClean VeriTile.Tests.TileLangScalePutVecCut.dd363_bf16

end VeriTile.Tests.TileLangScalePutVecCut
