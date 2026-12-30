import VeriTile.TileLang.Scale.BuilderHome
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Additive CTA-level point-origin `T.copy` builder and library for TileScale `.tileScale` mode
(`#2596`), leaving all existing `VeriTile/` modules untouched.

## Pin grounding (`tile-ai/tilescale@71e7145` / TileLang `35850c06`)

At `tilelang/language/copy_op.py:17-51` (`_normalize_copy_regions`) and
`tilelang/utils/language.py:220-233` at `tilescale@71e7145` (lines 219-232 at TileLang `35850c06`,
`to_buffer_region`), a local `T.copy` where one side is a
point-indexed buffer expression `buf[i_0, ..., i_{d-1}]` (all point subscripts, no slices) and the
other side is a whole buffer identifier `tile` derives the missing extents from `tile.shape` and
selects the half-open slice `[i_0 : i_0 + tile.shape[0], ..., i_{d-1} : i_{d-1} + tile.shape[d-1]]`
(used directly in K19 `examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:47-51`:
`T.copy(A[pid_m * block_M, k * block_K], A_shared)`,
`T.copy(B[k * block_K, pid_n * block_N], B_shared)`, and
`T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])`).

Existing `Ops.copySide` (`VeriTile/TileLang/Exec/Library.lean`) enables this tile-origin expansion
only when `mode == .tileLang`, causing `.tileScale` CTA-level execution of point-origin tile copies
to select a 0-dimensional point and fail the A5.2 `copyAdmits` shape check.

## Design and fail-closed boundaries

1. **CTA-only guard (preserving DL-131 / DL-133 by construction):**
   `ctaTileOriginCopyBuilder` admits only `.cta _` agents and refuses every non-CTA agent
   (`.thread`, `.group`, `.rank`) fail-closed with `ctaOnlyTileOriginRefusal`. Per-thread
   `Ops.threadLibraryAt` refusals (`Ops.fillPartitionFragmentRefusal`, `Ops.threadCopyRefusal`,
   `Ops.threadCopyFragmentRefusal`) remain completely intact and cannot be bypassed through this
   builder.
2. **Peer-copy exclusion:**
   Any `T.copy` carrying `src_pe` or `dst_pe` is refused with the exact existing error
   `"T.copy: peer transfer requires a communication step"`, matching `Ops.copyBuilder`.
3. **TileScale scalar same-dtype check preserved:**
   When both operands resolve to 0-dimensional scalars (e.g. `T.copy(A[i], B[j])`) in `.tileScale`
   mode, mismatched dtype or integer width is still refused with
   `"T.copy: TileScale scalar copy requires the same dtype"`.
4. **Exact agreement with existing `Ops.copyBuilder`:**
   - In `.tileLang` mode on any `.cta _` agent, `ctaTileOriginCopyBuilder` equals `Ops.copyBuilder`.
   - In `.tileScale` mode on any `.cta _` agent, whenever neither `(src, dst)` nor `(dst, src)` is
     a point-indexed buffer opposite a whole buffer identifier (`isOriginOperandPair = false`),
     `ctaTileOriginCopyBuilder` equals `Ops.copyBuilder`.
   - Outside `T.copy`, `ctaLibraryWithTileOriginCopy` equals `Ops.libraryAt`.
5. **Soundness, `BuilderHome`, and cursor `FootprintSound`:**
   Proves `BuilderSound`, `ContractsSoundAt`, `BuilderHome`, `ContractsHome`, and
   `Cursor.program_sound_lib` for `ctaLibraryWithTileOriginCopy`. -/

namespace VeriTile.TileLang.Scale.TileOriginCopy
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Triton (RoundingModel)

/-! ## Exact refusal string and origin-pair classifier -/

/-- Exact fail-closed refusal when `ctaTileOriginCopyBuilder` is called on a non-CTA agent
(`.thread`, `.group`, `.rank`), keeping per-thread DL-131 / DL-133 boundaries intact. -/
def ctaOnlyTileOriginRefusal : String :=
  "CTA tile-origin T.copy refuses non-CTA agent (per-thread lowering requires DL-131/DL-133)"

/-- Whether `(arg, other)` is a point-indexed buffer expression opposite a whole buffer identifier
(`buf[i_0, ..., i_{d-1}]` opposite `tile`), the exact case where `Ops.copySide .tileLang` expands
tile-origin ranges beyond `Ops.copySide .tileScale`. -/
def isOriginOperandPair (arg other : Option Value) : Bool :=
  match arg, other with
  | some (.index _ indices), some (.ident _) =>
    indices.all fun
      | .atIndex _ => Bool.true
      | _ => Bool.false
  | _, _ => Bool.false

/-- Outside point-origin pairs (`isOriginOperandPair = false`), `Ops.copySide .tileLang` agrees
identically with `Ops.copySide mode` for every `mode`. -/
theorem copySide_tileLang_eq_mode (mode : Mode) (names : List (Name × Expr.Scalar))
    (arg other : Option Value) (h : isOriginOperandPair arg other = Bool.false) :
    Ops.copySide .tileLang names arg other = Ops.copySide mode names arg other := by
  cases mode with
  | tileLang => rfl
  | tileScale =>
    unfold Ops.copySide
    have ht : (Mode.tileLang == Mode.tileLang) = Bool.true := rfl
    have hf : (Mode.tileScale == Mode.tileLang) = Bool.false := rfl
    simp only [ht, hf, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    rcases arg with _ | v
    · rfl
    · cases v
      all_goals try rfl
      dsimp only
      split
      · rename_i hall
        rcases other with _ | w
        · rfl
        · cases w
          all_goals try rfl
          simp only [isOriginOperandPair] at h
          have hfalse : ∀ (f g : Index → Bool) (l : List Index),
              (∀ x, f x = g x) → l.all f = Bool.true → l.all g = Bool.false → False := by
            intro f g l hfg h1 h2
            rw [show f = g from funext hfg] at h1
            rw [h1] at h2
            cases h2
          exact (hfalse _ _ _ (fun | .atIndex _ => rfl | .slice _ _ => rfl) hall h).elim
      · rfl

/-! ## Public symbolic helpers for `Ops.copySide` (avoiding `open private` in downstream clients) -/

open private copyOperand from VeriTile.TileLang.Exec.Library in
/-- Resolving a whole buffer identifier through `Ops.copySide` yields the bound region directly. -/
theorem copySide_ident_ok (mode : Mode) {names : List (Name × Expr.Scalar)} {n : Name}
    {r : Expr.Region} (h : names.lookup n = some (.region r)) (other : Option Value) :
    Ops.copySide mode names (some (.ident n)) other = .ok r := by
  unfold Ops.copySide
  cases mode with
  | tileLang =>
    have ht : (Mode.tileLang == Mode.tileLang) = Bool.true := rfl
    simp only [ht, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.Exec.Library VeriTile.TileLang.Ops.copyOperand
    simp [h, pure, Except.pure]
  | tileScale =>
    have hf : (Mode.tileScale == Mode.tileLang) = Bool.false := rfl
    simp only [hf, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.Exec.Library VeriTile.TileLang.Ops.copyOperand
    simp [h, pure, Except.pure]

open private copyOperand originRanges from VeriTile.TileLang.Exec.Library in
/-- Resolving a 2D point-origin operand `buf[rExpr, cExpr]` opposite a 2D whole buffer `tile`
through `Ops.copySide .tileLang` selects the half-open slice
`[i0 : i0 + t0, i1 : i1 + t1]`. -/
theorem copySide_origin2_ok {names : List (Name × Expr.Scalar)}
    {bufName tileName : Name} {buf tile sliced : Expr.Region}
    {rExpr cExpr : Value} {i0 i1 : Int} {t0 t1 : Nat}
    (hbuf : names.lookup bufName = some (.region buf))
    (htile : names.lookup tileName = some (.region tile))
    (hext : tile.extents = [t0, t1])
    (hr : Ops.evalIndexInt names rExpr = .ok i0)
    (hc : Ops.evalIndexInt names cExpr = .ok i1)
    (hsel : buf.select [.range (some i0) (some (i0 + t0)),
                        .range (some i1) (some (i1 + t1))] = .ok sliced) :
    Ops.copySide .tileLang names
      (some (.index bufName [.atIndex rExpr, .atIndex cExpr]))
      (some (.ident tileName)) = .ok sliced := by
  have hcopyTile : copyOperand names (some (.ident tileName)) = .ok tile := by
    unfold_private VeriTile.TileLang.Exec.Library VeriTile.TileLang.Ops.copyOperand
    simp [htile, pure, Except.pure]
  have hcopyBuf : copyOperand names (some (.ident bufName)) = .ok buf := by
    unfold_private VeriTile.TileLang.Exec.Library VeriTile.TileLang.Ops.copyOperand
    simp [hbuf, pure, Except.pure]
  have horig : originRanges names [.atIndex rExpr, .atIndex cExpr] tile.extents =
      .ok [.range (some i0) (some (i0 + t0)), .range (some i1) (some (i1 + t1))] := by
    rw [hext]
    change (do
      let i ← Ops.evalIndexInt names rExpr
      return Expr.Subscript.range (some i) (some (i + t0)) ::
        (← do
          let j ← Ops.evalIndexInt names cExpr
          return Expr.Subscript.range (some j) (some (j + t1)) :: [])) = _
    simp [hr, hc, bind, Except.bind, pure, Except.pure]
  unfold Ops.copySide
  have ht : (Mode.tileLang == Mode.tileLang) = Bool.true := rfl
  simp only [ht, ↓reduceIte, List.all_cons, List.all_nil, Bool.and_self]
  rw [hcopyTile]
  simp only [bind, Except.bind]
  rw [hcopyBuf]
  rw [horig]
  simp only [hsel, pure, Except.pure]

open private copyOperand from VeriTile.TileLang.Exec.Library in
/-- Resolving a 2D point-indexed operand `buf[rExpr, cExpr]` through `Ops.copySide .tileScale`
(without tile-origin expansion) selects a 0-dimensional point region. -/
theorem copySide_tileScale_point2_ok {names : List (Name × Expr.Scalar)}
    {bufName : Name} {buf pt : Expr.Region}
    {rExpr cExpr : Value} {i0 i1 : Int}
    (hbuf : names.lookup bufName = some (.region buf))
    (hr : Ops.evalIndexInt names rExpr = .ok i0)
    (hc : Ops.evalIndexInt names cExpr = .ok i1)
    (hsel : buf.select [.point i0, .point i1] = .ok pt) (other : Option Value) :
    Ops.copySide .tileScale names
      (some (.index bufName [.atIndex rExpr, .atIndex cExpr])) other = .ok pt := by
  have hsub : Ops.evalSubscripts names [.atIndex rExpr, .atIndex cExpr] =
      .ok [.point i0, .point i1] := by
    simp [Ops.evalSubscripts, hr, hc, bind, Except.bind, pure, Except.pure]
  unfold Ops.copySide
  have hmode : (Mode.tileScale == Mode.tileLang) = Bool.false := rfl
  simp only [hmode, Bool.false_eq_true, ↓reduceIte]
  change copyOperand names (some (.index bufName [.atIndex rExpr, .atIndex cExpr])) = _
  unfold_private VeriTile.TileLang.Exec.Library VeriTile.TileLang.Ops.copyOperand
  simp [hbuf, hsub, hsel, bind, Except.bind]

/-! ## CTA-level tile-origin `T.copy` builder and additive library -/

/-- Additive CTA-level `T.copy` builder that enables tile-origin expansion
(`Ops.copySide .tileLang`, matching `tilelang/language/copy_op.py:17-51`) in `.tileScale` mode.
Refuses every non-`.cta` agent fail-closed with `ctaOnlyTileOriginRefusal`, refuses any `src_pe` /
`dst_pe` peer operand with `"T.copy: peer transfer requires a communication step"`, and preserves
TileScale's 0D scalar same-dtype check. -/
def ctaTileOriginCopyBuilder (mode : Mode) (R : RoundingModel) : Ops.Builder :=
    fun agent names c =>
  match agent with
  | .cta _ => do
    if (c.operand? `src_pe).isSome || (c.operand? `dst_pe).isSome then
      throw "T.copy: peer transfer requires a communication step"
    let src ← Ops.copySide .tileLang names (c.operand? `src) (c.operand? `dst)
    let dst ← Ops.copySide .tileLang names (c.operand? `dst) (c.operand? `src)
    if mode == .tileScale && src.axes.isEmpty && dst.axes.isEmpty &&
        (src.dtype != dst.dtype || src.int64 != dst.int64) then
      throw "T.copy: TileScale scalar copy requires the same dtype"
    return Ops.copyContract R agent src dst
  | _ => .error ctaOnlyTileOriginRefusal

/-- Additive CTA-level library replacing only `T.copy` with `ctaTileOriginCopyBuilder`, leaving
every other operator identical to `Ops.libraryAt`. -/
noncomputable def ctaLibraryWithTileOriginCopy (mode : Mode) (support : Ops.GemmSupport)
    (R : RoundingModel) : Ops.Library
  | `T.copy => some (ctaTileOriginCopyBuilder mode R)
  | n => Ops.libraryAt mode support R n

/-! ## Universal fail-closed refusals and agreement with `Ops.copyBuilder` / `Ops.libraryAt` -/

/-- Any non-`.cta` agent (including every `.thread`, `.group`, and `.rank`) is refused fail-closed
with `ctaOnlyTileOriginRefusal`. -/
theorem ctaTileOriginCopyBuilder_nonCta_error (mode : Mode) (R : RoundingModel) {agent : Agent}
    (h : ∀ c, agent ≠ .cta c) (names : List (Name × Expr.Scalar)) (c : TileOpCall) :
    ctaTileOriginCopyBuilder mode R agent names c = .error ctaOnlyTileOriginRefusal := by
  cases agent with
  | cta x => exact absurd rfl (h x)
  | rank _ | group _ _ | thread _ _ _ => rfl

/-- Any `.thread` agent is refused fail-closed with `ctaOnlyTileOriginRefusal`, ensuring per-thread
DL-131 / DL-133 boundaries cannot be weakened through `ctaTileOriginCopyBuilder`. -/
theorem ctaTileOriginCopyBuilder_thread_error (mode : Mode) (R : RoundingModel)
    (cta : Cta) (g t : Nat) (names : List (Name × Expr.Scalar)) (c : TileOpCall) :
    ctaTileOriginCopyBuilder mode R (.thread cta g t) names c = .error ctaOnlyTileOriginRefusal :=
  rfl

/-- Any `T.copy` carrying `src_pe` or `dst_pe` on a `.cta` agent is refused with the exact same
peer-transfer error as `Ops.copyBuilder`. -/
theorem ctaTileOriginCopyBuilder_peer_error (mode : Mode) (R : RoundingModel)
    (cta : Cta) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hpe : ((c.operand? `src_pe).isSome || (c.operand? `dst_pe).isSome) = Bool.true) :
    ctaTileOriginCopyBuilder mode R (.cta cta) names c =
      .error "T.copy: peer transfer requires a communication step" := by
  unfold ctaTileOriginCopyBuilder
  simp [hpe, bind, Except.bind]

/-- Exact evaluation lemma for `ctaTileOriginCopyBuilder` on a `.cta` agent when operands resolve
and the scalar dtype check passes. -/
theorem ctaTileOriginCopyBuilder_ok (mode : Mode) (R : RoundingModel)
    (cta : Cta) (names : List (Name × Expr.Scalar)) {c : TileOpCall} {src dst : Expr.Region}
    (hsrc_pe : c.operand? `src_pe = none) (hdst_pe : c.operand? `dst_pe = none)
    (hsrc : Ops.copySide .tileLang names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide .tileLang names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hscalar : (mode == .tileScale && src.axes.isEmpty && dst.axes.isEmpty &&
      (src.dtype != dst.dtype || src.int64 != dst.int64)) = Bool.false) :
    ctaTileOriginCopyBuilder mode R (.cta cta) names c =
      .ok (Ops.copyContract R (.cta cta) src dst) := by
  simp [ctaTileOriginCopyBuilder, hsrc_pe, hdst_pe, hsrc, hdst, hscalar,
    bind, Except.bind, pure, Except.pure]

/-- In `.tileLang` mode on any `.cta` agent, `ctaTileOriginCopyBuilder` agrees identically with
existing `Ops.copyBuilder`. -/
theorem ctaTileOriginCopyBuilder_eq_copyBuilder_tileLang (R : RoundingModel) (cta : Cta)
    (names : List (Name × Expr.Scalar)) (c : TileOpCall) :
    ctaTileOriginCopyBuilder .tileLang R (.cta cta) names c =
      Ops.copyBuilder .tileLang R (.cta cta) names c := by
  rfl

/-- In any mode on any `.cta` agent, whenever neither `(src, dst)` nor `(dst, src)` is a
point-origin operand pair, `ctaTileOriginCopyBuilder` agrees identically with existing
`Ops.copyBuilder`. -/
theorem ctaTileOriginCopyBuilder_eq_copyBuilder_nonOrigin (mode : Mode) (R : RoundingModel)
    (cta : Cta) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (h1 : isOriginOperandPair (c.operand? `src) (c.operand? `dst) = Bool.false)
    (h2 : isOriginOperandPair (c.operand? `dst) (c.operand? `src) = Bool.false) :
    ctaTileOriginCopyBuilder mode R (.cta cta) names c =
      Ops.copyBuilder mode R (.cta cta) names c := by
  unfold ctaTileOriginCopyBuilder Ops.copyBuilder
  dsimp only
  rw [copySide_tileLang_eq_mode mode names (c.operand? `src) (c.operand? `dst) h1,
      copySide_tileLang_eq_mode mode names (c.operand? `dst) (c.operand? `src) h2]

/-- Outside `T.copy`, `ctaLibraryWithTileOriginCopy` agrees identically with `Ops.libraryAt`. -/
theorem ctaLibraryWithTileOriginCopy_eq_libraryAt_nonCopy (mode : Mode)
    (support : Ops.GemmSupport) (R : RoundingModel) {n : Name} (hn : n ≠ `T.copy) :
    ctaLibraryWithTileOriginCopy mode support R n = Ops.libraryAt mode support R n := by
  unfold ctaLibraryWithTileOriginCopy
  split
  · exact absurd rfl hn
  · rfl

/-! ## Soundness, `BuilderHome`, `ContractsHome`, and Cursor `FootprintSound` -/

/-- Every contract built by `ctaTileOriginCopyBuilder` is footprint-sound for its agent. -/
theorem ctaTileOriginCopyBuilder_sound (mode : Mode) (R : RoundingModel) :
    BuilderSound (ctaTileOriginCopyBuilder mode R) := by
  intro a names c k h
  unfold ctaTileOriginCopyBuilder at h
  cases a with
  | cta cta =>
    dsimp only at h
    split at h
    · cases h
    · simp only [pure_bind] at h
      obtain ⟨src, -, h⟩ := Expr.bind_ok h
      obtain ⟨dst, -, h⟩ := Expr.bind_ok h
      split at h
      · cases h
      · cases h
        exact ⟨Ops.copyContract_sound R (.cta cta) src dst, rfl⟩
  | rank _ | group _ _ | thread _ _ _ => cases h

/-- Every entry of `ctaLibraryWithTileOriginCopy` builds sound contracts. -/
theorem ctaLibraryWithTileOriginCopy_sound (mode : Mode) (support : Ops.GemmSupport)
    (R : RoundingModel) (n : Name) (B : Ops.Builder)
    (h : ctaLibraryWithTileOriginCopy mode support R n = some B) : BuilderSound B := by
  unfold ctaLibraryWithTileOriginCopy at h
  split at h
  · cases h; exact ctaTileOriginCopyBuilder_sound mode R
  · exact libraryAt_sound mode support R _ B h

/-- `ContractsSoundAt` for `ctaLibraryWithTileOriginCopy` in every worker context. -/
theorem contractsSoundAt_ctaLibraryWithTileOriginCopy (ctx : Worker) :
    ContractsSoundAt ctx (ctaLibraryWithTileOriginCopy ctx.mode ctx.support ctx.rounding) :=
  contractsSoundAt_of_builders ctx
    (ctaLibraryWithTileOriginCopy_sound ctx.mode ctx.support ctx.rounding)

/-- Every cell read or written by a contract from `ctaTileOriginCopyBuilder` is accessible when the
lexical environment is `Home`. -/
theorem ctaTileOriginCopyBuilder_home {symm : VeriTile.Triton.RegionName → Bool} {a : Agent}
    (mode : Mode) (R : RoundingModel) :
    BuilderHome symm a (ctaTileOriginCopyBuilder mode R) := by
  intro names c k hs h
  unfold ctaTileOriginCopyBuilder at h
  cases a with
  | cta cta =>
    dsimp only at h
    split at h
    · cases h
    · simp only [pure_bind] at h
      obtain ⟨src, hsrc, h⟩ := Expr.bind_ok h
      obtain ⟨dst, hdst, h⟩ := Expr.bind_ok h
      split at h
      · cases h
      · cases h
        exact update_home (fun p hp => cells_home (copySide_home hs hsrc) hp)
          (fun j _ => addrAt_home (copySide_home hs hdst) _)
  | rank _ | group _ _ | thread _ _ _ => cases h

/-- Every entry of `ctaLibraryWithTileOriginCopy` satisfies `BuilderHome`. -/
theorem ctaLibraryWithTileOriginCopy_builderHome {symm : VeriTile.Triton.RegionName → Bool}
    {a : Agent} (mode : Mode) (support : Ops.GemmSupport) (R : RoundingModel)
    (n : Name) (B : Ops.Builder)
    (h : ctaLibraryWithTileOriginCopy mode support R n = some B) : BuilderHome symm a B := by
  unfold ctaLibraryWithTileOriginCopy at h
  split at h
  · cases h; exact ctaTileOriginCopyBuilder_home mode R
  · exact libraryAt_builderHome mode support R _ B h

/-- `ContractsHome` for `ctaLibraryWithTileOriginCopy`. -/
theorem ctaLibraryWithTileOriginCopy_contractsHome (symm : VeriTile.Triton.RegionName → Bool)
    (ctx : Worker) (mode : Mode) (support : Ops.GemmSupport) (R : RoundingModel) :
    ContractsHome symm ctx (ctaLibraryWithTileOriginCopy mode support R) :=
  contractsHome_of_builders fun n B h =>
    ctaLibraryWithTileOriginCopy_builderHome mode support R n B h

/-- Footprint soundness of `Cursor.program` using `ctaLibraryWithTileOriginCopy` on any scoped
cursor and scoped worker allocations. -/
theorem ctaLibraryWithTileOriginCopy_cursor_sound {ctx : Worker}
    (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((Cursor.program ctx layout
        (ctaLibraryWithTileOriginCopy ctx.mode ctx.support ctx.rounding)).segment
      pc).FootprintSound :=
  Cursor.program_sound_lib (contractsSoundAt_ctaLibraryWithTileOriginCopy ctx) ha layout pc hs

/-! ## Symbolic 2D selection, distinct-address, and `T.Pipelined` loop-plan helpers -/

/-- Selecting a 2D half-open subtile `[r0 : r0 + bM, c0 : c0 + bN]` from a dense `[M, N]` region. -/
theorem select_range2_dense (base : Addr) (M N r0 bM c0 bN : Nat)
    (dt : VeriTile.Triton.TileDType) (i64 : Bool)
    (hr : r0 + bM ≤ M) (hc : c0 + bN ≤ N) :
    Expr.Region.select ⟨base, Expr.denseAxes [M, N], dt, i64⟩
      [.range (some (r0 : Int)) (some ((r0 : Int) + bM)),
       .range (some (c0 : Int)) (some ((c0 : Int) + bN))] =
      .ok ⟨{ base with offset := base.offset + r0 * N + c0 },
           [⟨bM, N⟩, ⟨bN, 1⟩], dt, i64⟩ := by
  have hr0 : (0 : Int) ≤ (r0 : Int) := Int.natCast_nonneg r0
  have hrb : (r0 : Int) ≤ (r0 : Int) + bM := by omega
  have hrM : (r0 : Int) + bM ≤ (M : Int) := by omega
  have hc0 : (0 : Int) ≤ (c0 : Int) := Int.natCast_nonneg c0
  have hcb : (c0 : Int) ≤ (c0 : Int) + bN := by omega
  have hcN : (c0 : Int) + bN ≤ (N : Int) := by omega
  simp [Expr.Region.select, Expr.denseAxes, hr0, hrb, hrM, hc0, hcb, hcN,
    bind, Except.bind, pure, Except.pure]

/-- Selecting a 2D point `[r0, c0]` from a dense `[M, N]` region yields a 0D region. -/
theorem select_point2_dense (base : Addr) (M N r0 c0 : Nat)
    (dt : VeriTile.Triton.TileDType) (i64 : Bool)
    (hr : r0 < M) (hc : c0 < N) :
    Expr.Region.select ⟨base, Expr.denseAxes [M, N], dt, i64⟩
      [.point (r0 : Int), .point (c0 : Int)] =
      .ok ⟨{ base with offset := base.offset + r0 * N + c0 }, [], dt, i64⟩ := by
  have hr0 : (0 : Int) ≤ (r0 : Int) := Int.natCast_nonneg r0
  have hrM : (r0 : Int) < (M : Int) := Int.ofNat_lt.mpr hr
  have hc0 : (0 : Int) ≤ (c0 : Int) := Int.natCast_nonneg c0
  have hcN : (c0 : Int) < (N : Int) := Int.ofNat_lt.mpr hc
  simp [Expr.Region.select, Expr.denseAxes, hr0, hrM, hc0, hcN,
    bind, Except.bind, pure, Except.pure]

private theorem indices_nodup_local (shape : List Nat) : (Expr.indices shape).Nodup := by
  induction shape with
  | nil => simp [Expr.indices]
  | cons n ns ih =>
    rw [Expr.indices, List.nodup_flatMap]
    refine ⟨fun _ _ => ih.map (fun _ _ h => (List.cons.inj h).2), ?_⟩
    apply List.nodup_range.imp
    intro a b ne p ha hb
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp ha
    obtain ⟨_, _, eq⟩ := List.mem_map.mp hb
    exact ne (List.cons.inj eq).1.symm

private theorem mem_indices_two_local {o : List Nat} {m k : Nat} :
    o ∈ Expr.indices [m, k] ↔ ∃ a b, o = [a, b] ∧ a < m ∧ b < k := by
  rw [Expr.mem_indices]
  match o with
  | [a, b] => simp [Expr.inBounds]
  | [] | [_] | _ :: _ :: _ :: _ => simp [Expr.inBounds]

/-- Any 2D strided subtile `[⟨bM, stride⟩, ⟨bN, 1⟩]` with `bN ≤ stride` reaches a distinct cell at
every coordinate (`r.addrs.Nodup`), generalizing `Ops.addrs_nodup_dense2` to global tile slices. -/
theorem addrs_nodup_sub2 {r : Expr.Region} {bM bN stride : Nat}
    (hax : r.axes = [⟨bM, stride⟩, ⟨bN, 1⟩]) (hstr : bN ≤ stride) :
    r.addrs.Nodup := by
  have hext : r.extents = [bM, bN] := by simp [Expr.Region.extents, hax]
  unfold Expr.Region.addrs
  rw [hext]
  apply (indices_nodup_local _).map_on
  intro x hx y hy eq
  obtain ⟨a, b, rfl, -, hb⟩ := mem_indices_two_local.1 hx
  obtain ⟨a', b', rfl, -, hb'⟩ := mem_indices_two_local.1 hy
  have off : a * stride + b = a' * stride + b' := by
    have := congrArg Addr.offset eq
    simpa [Expr.Region.addrAt, Expr.offsetOf, hax] using this
  have hst : 0 < stride := by omega
  have hbS : b < stride := by omega
  have hbS' : b' < stride := by omega
  have e1 : (a * stride + b) / stride = a := by
    rw [Nat.mul_comm, Nat.mul_add_div hst, Nat.div_eq_of_lt hbS, Nat.add_zero]
  have e2 : (a' * stride + b') / stride = a' := by
    rw [Nat.mul_comm, Nat.mul_add_div hst, Nat.div_eq_of_lt hbS', Nat.add_zero]
  have h1 : a = a' := by rw [← e1, ← e2, off]
  subst h1
  rw [Nat.add_left_cancel off]

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- Exact `Exec.loopPlan` for a `T.Pipelined(T.ceildiv(K // numLocalRank, blockK), num_stages=s)`
loop (K19 statement `[13]`), avoiding `open private intBound` in downstream clients. -/
theorem loopPlan_pipelined_ceildiv_div (f : Expr.Frame) (binder : Name) (code : List Statement)
    {K numLocalRank blockK stages : Nat}
    (hfixed : f.fixed.contains binder = Bool.false)
    (hK : K < 2^31) (hR0 : 0 < numLocalRank) (hR : numLocalRank < 2^31)
    (hBK0 : 0 < blockK) (hBK : blockK < 2^31)
    (hSum : K / numLocalRank + blockK - 1 < 2^31)
    (hSt : stages < 2^31) :
    Exec.loopPlan f
      ⟨.pipelined (.integer stages),
       [⟨binder, .integer 0,
         .call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                           .pos (.integer blockK)],
         .integer 1⟩],
       code⟩ =
      .ok ((List.range ((K / numLocalRank + blockK - 1) / blockK)).map fun k =>
        [(binder, Expr.Scalar.integer (k : Int))]) := by
  have hK' : K < 2147483648 := hK
  have hR' : numLocalRank < 2147483648 := hR
  have hBK' : blockK < 2147483648 := hBK
  have hdiv' : K / numLocalRank < 2147483648 := lt_of_le_of_lt (Nat.div_le_self K numLocalRank) hK'
  have hSum' : K / numLocalRank + blockK - 1 < 2147483648 := hSum
  have hceil' : (K / numLocalRank + blockK - 1) / blockK < 2147483648 :=
    lt_of_le_of_lt (Nat.div_le_self _ blockK) hSum'
  have hRnz : (Dim.static numLocalRank == Dim.static 0) = Bool.false := by
    change (numLocalRank == 0) = Bool.false
    simp [hR0.ne']
  have hBKnz : (Dim.static blockK == Dim.static 0) = Bool.false := by
    change (blockK == 0) = Bool.false
    simp [hBK0.ne']
  have hdim : Exec.staticDim
      (.call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                         .pos (.integer blockK)]) =
      .ok ((K / numLocalRank + blockK - 1) / blockK) := by
    simp [Exec.staticDim, Params.dim, Params.arith, hRnz, hBKnz, hK', hR', hdiv', hBK', hSum',
      hceil', Params.ceilDiv, bind, Except.bind, pure, Except.pure]
  have hhi : intBound f
      (.call `T.ceildiv [.pos (.binary .floorDiv (.integer K) (.integer numLocalRank)),
                         .pos (.integer blockK)]) =
      .ok (((K / numLocalRank + blockK - 1) / blockK : Nat) : Int) := by
    unfold_private VeriTile.TileLang.Exec.Stmt VeriTile.TileLang.Exec.intBound
    rw [hdim]
    rfl
  have hlit : ∀ n : Nat, n < 2^31 → intBound f (.integer n) = .ok (n : Int) := by
    intro n hn
    unfold_private VeriTile.TileLang.Exec.Stmt VeriTile.TileLang.Exec.intBound
    have hn' : n < 2147483648 := hn
    simp [Expr.eval, hn', bind, Except.bind, pure, Except.pure]
  have hst := hlit stages hSt
  have hlo : intBound f (.integer 0) = .ok 0 := hlit 0 (by decide)
  have hstep : intBound f (.integer 1) = .ok 1 := hlit 1 (by decide)
  have hst0 : ¬ ((stages : Int) < 0) := by omega
  have hfm : ∀ l : List Nat,
      List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
    intro l; induction l <;> simp_all
  unfold Exec.loopPlan Exec.loopPlanWith
  simp only [List.map_cons, List.map_nil, List.nodup_cons, List.not_mem_nil, not_false_eq_true,
    List.nodup_nil, and_self, decide_true, List.all_cons, List.all_nil, hfixed, Bool.not_false,
    Bool.and_self, ↓reduceIte, hst, hst0, hlo, hhi, hstep, bind, Except.bind,
    pure, Except.pure]
  have hne0 : ((1 : Int) == 0) = Bool.false := rfl
  have hpos1 : (1 : Int) > 0 := by omega
  simp only [hne0, Bool.false_eq_true, ↓reduceIte, hpos1, sub_zero, Int.toNat_natCast,
    Int.natAbs_one, Nat.add_sub_cancel, Nat.div_one, hfm, List.map_map, Function.comp_def,
    one_mul, zero_add]

/-! ## Axiom and trust-assumption checks -/

#axiomsClean ctaTileOriginCopyBuilder_sound
#axiomsClean contractsSoundAt_ctaLibraryWithTileOriginCopy
#axiomsClean ctaLibraryWithTileOriginCopy_contractsHome
#axiomsClean ctaLibraryWithTileOriginCopy_cursor_sound
#axiomsClean ctaTileOriginCopyBuilder_nonCta_error
#axiomsClean ctaTileOriginCopyBuilder_peer_error
#axiomsClean ctaTileOriginCopyBuilder_eq_copyBuilder_tileLang
#axiomsClean ctaTileOriginCopyBuilder_eq_copyBuilder_nonOrigin

/--
info: Trust assumptions used by ctaTileOriginCopyBuilder_sound:
  none
-/
#guard_msgs in #print_trust_assumptions ctaTileOriginCopyBuilder_sound
/--
info: Trust assumptions used by contractsSoundAt_ctaLibraryWithTileOriginCopy:
  none
-/
#guard_msgs in #print_trust_assumptions contractsSoundAt_ctaLibraryWithTileOriginCopy
/--
info: Trust assumptions used by ctaLibraryWithTileOriginCopy_contractsHome:
  none
-/
#guard_msgs in #print_trust_assumptions ctaLibraryWithTileOriginCopy_contractsHome
/--
info: Trust assumptions used by ctaLibraryWithTileOriginCopy_cursor_sound:
  none
-/
#guard_msgs in #print_trust_assumptions ctaLibraryWithTileOriginCopy_cursor_sound

end VeriTile.TileLang.Scale.TileOriginCopy
