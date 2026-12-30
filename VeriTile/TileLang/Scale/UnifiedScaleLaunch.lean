import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.BlockTransferProgramMeta
import VeriTile.TileLang.Scale.GetWarpCutMeta
import VeriTile.TileLang.Scale.FenceSysCut
import VeriTile.TileLang.Scale.CastRewrite
import VeriTile.TileLang.Scale.Uint32GuardCut
import VeriTile.TileLang.Scale.Uint32StoreCut
import VeriTile.TileLang.Scale.LocalNormalCopy
import VeriTile.TileLang.Scale.PeerCopyCut
import VeriTile.TileLang.Scale.MultimemCutMeta
import VeriTile.TileLang.Scale.LaunchRewrite

/-! TileScale (#2596): Unified extensible TileScale launch and cut-table layer (`ScaleCutTable`)
composing all 11 cuts landed on `fork/main` (`728c3356c`):

1. `PutBlockCut` (`#3087`): `T.put_block`
2. `GetBlockCut` (`#3109`): `T.get_block`
3. `BlockTransferProgram` (`#3116`): mixed block transfers and widened `PutCut.reserved`
   loop-iteration progress exit (`Unroll.exitAtWithBlockTransfer`)
4. `GetWarpCut` (`#3127`): `T.get_warp`
5. `FenceSysCut` (`#3130`): `T.fence_sys()` and `T.fence_gpu()`
6. `Uint32GuardCut` (`#3125`): explicit `uint32 -> int32` cast branch/while guards (both
   thread-private local cells and global `uint32` signal words)
7. `CastRewrite` (`#3118`): `CastRewrite.rewriteCastL` composed at the `rewrittenLaunchAtWithTable`
   / `rewrittenLaunchAtWithScale` launch boundary
8. `PeerCopyCut` (`#3131`): peer-keyword `T.copy` (`src_pe` / `dst_pe` with remote PE) and named
   W6 unscoped refusal for `T.atomic_add` (both statement `.invoke `T.atomic_add _` and assignment
   `.assign _ (.call `T.atomic_add _)` forms returning `PeerCopyCut.atomicAddRefusal`)
9. `MultimemCut` (`#3128`): `T.multimem_st` (typed bit-copy broadcast across peer replicas via
   `Scale.Mem.lowerMultimem .st` for `.fp32`/`.fp16`/`.bf16`) and universal fail-closed refusal
   of `T.multimem_ld_reduce` (returning `MultimemCut.ldReduceRefusal` until floating-point
   reduction semantics land)
10. `Uint32StoreCut` (`#3139`): global `uint32` (`.nat`, `!int64`) declared signal-word `T.st`
    storing `MemCell.of .nat i.toNat` for `.integer i` in `[0, 2^32)` when `(layout p).isNone`,
    refusing `.int64 _` with `"int64 T.st value lowers to a 64-bit store"` and out-of-range
    `.integer` values (including negative values, a documented coverage gap) with
    `"uint32 T.st value outside [0, 2^32)"`, while delegating non-`uint32` and non-signal `T.st`
    unchanged to frozen `Cursor.resolveCut`
11. `LocalNormalCopy` (`#3143`): local-segment `LowerNormal` `T.copy` composed via
    `scaleLibraryAt` (`LocalNormalCopy.libraryWithLocalNormalCopy`, CTA-level) and
    `scaleThreadLibraryAt` (`LocalNormalCopy.threadLibraryWithLocalNormalCopy`, per-thread Regime A
    `global -> global` / `shared -> shared` and Regime B non-singleton `-> .local c t`), plus
    `LocalNormalCopy.normalizeLocalNormalCopyBody` at `threadLaunchAtWithScale` and
    `rewrittenLaunchAtWithScale` (stripping only literal `-1` `src_pe`/`dst_pe` while leaving
    remote/symbolic peer `T.copy` untouched for `PeerCopyCut`). Refuses one-element `.local`
    destinations (`T.alloc_var` / `local.var`) with `LocalNormalCopy.threadLocalSingletonDstRefusal`,
    CTA `global <-> shared` with `LocalNormalCopy.ctaLocalNormalCopyRefusal`, and remote/symbolic
    PEs with `LocalNormalCopy.remotePeRefusal`

**Strictly additive:** leaves `Cursor.lean`, `CursorNested.lean`, `CursorLoop.lean`,
`ResolverProgram.lean`, `NestedLaunchAt.lean`, `LaunchRewrite.lean`, every cut module, and every
frozen definition completely untouched.

**Weakening & Scope Notes (#2596):**
- `T.fence_sys()` and `T.fence_gpu()` lower to `.fence .plain` (W6, no standalone `SyncEdge` on
  either side), which is strictly weaker than the pin's `acq_rel` system/device fence.
- `T.multimem_st` lowers to W1 `.plain` loads and per-replica stores (no standalone `SyncEdge`);
  `T.multimem_ld_reduce` is universally refused fail-closed via `MultimemCut.ldReduceRefusal`.
- `Uint32StoreCut` (`#3139`) refuses negative `.integer` values fail-closed (`"uint32 T.st value
  outside [0, 2^32)"`, a documented coverage gap vs. modulo-`2^32` wrap) and refuses every
  `.int64 _` value (`"int64 T.st value lowers to a 64-bit store"`).
- `LocalNormalCopy` (`#3143`) refuses one-element `.local` destinations (`T.alloc_var` /
  `local.var`, `LocalNormalCopy.threadLocalSingletonDstRefusal`), `global <-> shared` copies
  (`Ops.threadCopyRefusal` / `LocalNormalCopy.ctaLocalNormalCopyRefusal`), `.local -> .shared`/
  `.global` (`LocalNormalCopy.threadLocalToSharedGlobalRefusal`), `.fragment` src/dst, and
  non-`kNormal` hints fail-closed.
- Exact frozen agreement is proved in this PR for `Cursor` (`cursorProgramWithScale_eq_program`,
  `cursorProgramWithScale_default_eq_program`) and `Nested` (`nestedProgramWithScale_eq_program`,
  `nestedProgramWithScale_default_eq_program`). Exact frozen agreement for `Unroll`
  (`unrollProgramWithScale_eq_program`) is not proved in this PR; footprint soundness
  (`unrollProgramWithScale_sound`) and frame/determinism (`Unroll.programWithTable_frame`) are
  proved for `Unroll`.
- Unmodeled operations outside the 11 landed cuts remain refused fail-closed by frozen
  `Cursor.resolveCut` and the local libraries; future landed cuts plug into `ScaleCutTable` cleanly
  without duplicating the `Cursor` / `Nested` / `Unroll` execution stack. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec

/-! ## Part A: Generic Extensible `ScaleCutTable` Layer -/

/-- Extensible site-and-resolver configuration for composing TileScale
communication cuts over frozen `Cursor`, `Nested`, and `Unroll` without duplicating the execution
stack. Future landed cuts extend `site` and `resolve` in a single table record. -/
structure ScaleCutTable where
  /-- Communication-site classifier extending frozen `Cursor.site`. -/
  site : List Name → Statement → Bool
  /-- Every frozen `Cursor.site` remains a site under `site`. -/
  site_superset : ∀ sigs s, Cursor.site sigs s = Bool.true → site sigs s = Bool.true
  /-- Loops are never classified as direct cut sites (loop-nested cuts are entered by `Unroll`). -/
  site_loop_false : ∀ sigs bs it args body, site sigs (.loop bs it args body) = Bool.false
  /-- Cut resolver taking the continuation cursor, site statement, acting agent, and signal layout. -/
  resolve : CutResolver
  /-- Whether `Nested` and `Unroll` evaluate thread-private explicit `uint32 -> int32` cast branch
  guards locally via `Uint32GuardCut.evalLocalUint32CastCond`. -/
  enableLocalUint32Guard : Bool := Bool.true
  /-- Whether a unit-iteration loop body carries `PutCut.reserved` progress bindings across cuts
  and therefore uses `Unroll.exitAtWithBlockTransfer` instead of `Unroll.exitAt`. -/
  widenProgressExit : Statement → Bool := fun _ => Bool.false

/-- Soundness contract for a `ScaleCutTable`: every cut where `table.resolve`
diverges from frozen `Cursor.resolveCut` emits a valid `Dist.CASGroup` by the acting agent `a`
and preserves `Expr.Scoped a` on every continuation cursor. -/
structure ScaleCutTable.Sound (table : ScaleCutTable) : Prop where
  casGroup_on_override :
    ∀ q s a layout hd tl k,
      table.resolve q s a layout ≠ q.resolveCut s a layout →
      table.resolve q s a layout = .ok (.emitGroup hd tl k) →
      hd.actor = a ∧ Dist.CASGroup hd tl
  scoped_on_override :
    ∀ q s a layout n,
      table.resolve q s a layout ≠ q.resolveCut s a layout →
      Expr.Scoped a q.names →
      table.resolve q s a layout = .ok n →
      Cursor.Conts (fun q' => Expr.Scoped a q'.names) n

private theorem fx_ext_usl {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem dropWhile_head_usl {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α} {ss : List α}, l.dropWhile P = s :: ss → P s = Bool.false
  | [], _, _, h => by simp at h
  | x :: xs, s, ss, h => by
    by_cases hx : P x
    · rw [List.dropWhile_cons_of_pos hx] at h
      exact dropWhile_head_usl h
    · rw [List.dropWhile_cons_of_neg hx] at h
      cases h
      simpa using hx

private theorem mem_of_dropWhile_eq_cons_usl {α : Type} {p : α → Bool} {l : List α}
    {t : α} {S : List α} (h : l.dropWhile p = t :: S) : t ∈ l := by
  have h1 : t ∈ l.dropWhile p := by rw [h]; simp
  rw [← List.takeWhile_append_dropWhile (p := p) (l := l)]
  exact List.mem_append_right _ h1

private theorem sizeOf_append_right_usl {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem takeWhile_all_usl (p : Statement → Bool) :
    ∀ l : List Statement, (l.takeWhile p).all p = Bool.true
  | [] => rfl
  | s :: ss => by
    cases h : p s
    · simp [List.takeWhile, h]
    · simp [List.takeWhile, h, takeWhile_all_usl p ss]

private theorem leaf_ok_usl {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_usl {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private def mapNextUSL {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)

/-! ### Generic AST agreement helpers -/

mutual
/-- `P` holds on every statement anywhere inside `s`. -/
def allStmtsS (P : Statement → Prop) : Statement → Prop
  | s@(.branch _ yes no) => P s ∧ allStmtsL P yes ∧ allStmtsL P no
  | s@(.loop _ _ _ body) => P s ∧ allStmtsL P body
  | s@(.whileLoop _ body) => P s ∧ allStmtsL P body
  | s@(.role _ body) => P s ∧ allStmtsL P body
  | s@(.kernel _ _ body) => P s ∧ allStmtsL P body
  | s => P s

/-- `P` holds on every statement anywhere inside `ss`. -/
def allStmtsL (P : Statement → Prop) : List Statement → Prop
  | [] => True
  | s :: ss => allStmtsS P s ∧ allStmtsL P ss
end

private theorem allStmtsS_head {P : Statement → Prop} {s : Statement} (h : allStmtsS P s) : P s := by
  cases s <;> first | exact h | exact h.1

private theorem allStmtsL_append {P : Statement → Prop} {xs ys : List Statement}
    (hx : allStmtsL P xs) (hy : allStmtsL P ys) : allStmtsL P (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons s ss ih => exact ⟨hx.1, ih hx.2⟩

private theorem allStmtsL_takeWhile {P : Statement → Prop} {p : Statement → Bool}
    {ss : List Statement} (h : allStmtsL P ss) : allStmtsL P (ss.takeWhile p) := by
  induction ss with
  | nil => trivial
  | cons x xs ih =>
    by_cases hx : p x
    · rw [List.takeWhile_cons_of_pos hx]; exact ⟨h.1, ih h.2⟩
    · rw [List.takeWhile_cons_of_neg hx]; trivial

private theorem allStmtsL_dropWhile {P : Statement → Prop} {p : Statement → Bool}
    {ss : List Statement} (h : allStmtsL P ss) : allStmtsL P (ss.dropWhile p) := by
  induction ss with
  | nil => trivial
  | cons x xs ih =>
    by_cases hx : p x
    · rw [List.dropWhile_cons_of_pos hx]; exact ih h.2
    · rw [List.dropWhile_cons_of_neg hx]; exact h

private theorem takeWhile_congr_allStmts {P : Statement → Prop} {p q : Statement → Bool}
    (heq : ∀ s, P s → p s = q s) :
    ∀ {ss : List Statement}, allStmtsL P ss → ss.takeWhile p = ss.takeWhile q
  | [], _ => rfl
  | s :: ss, h => by
    have hs : p s = q s := heq s (allStmtsS_head h.1)
    cases hq : q s
    · rw [List.takeWhile_cons_of_neg (by rw [hs, hq]; decide),
          List.takeWhile_cons_of_neg (by rw [hq]; decide)]
    · rw [List.takeWhile_cons_of_pos (by rw [hs, hq]),
          List.takeWhile_cons_of_pos hq, takeWhile_congr_allStmts heq h.2]

private theorem dropWhile_congr_allStmts {P : Statement → Prop} {p q : Statement → Bool}
    (heq : ∀ s, P s → p s = q s) :
    ∀ {ss : List Statement}, allStmtsL P ss → ss.dropWhile p = ss.dropWhile q
  | [], _ => rfl
  | s :: ss, h => by
    have hs : p s = q s := heq s (allStmtsS_head h.1)
    cases hq : q s
    · rw [List.dropWhile_cons_of_neg (by rw [hs, hq]; decide),
          List.dropWhile_cons_of_neg (by rw [hq]; decide)]
    · rw [List.dropWhile_cons_of_pos (by rw [hs, hq]),
          List.dropWhile_cons_of_pos hq, dropWhile_congr_allStmts heq h.2]

mutual
private theorem anyNested_congr_allStmts {P : Statement → Prop} {p q : Statement → Bool}
    (heq : ∀ s, P s → p s = q s) :
    (s : Statement) → allStmtsS P s → Macro.anyNested p s = Macro.anyNested q s
  | .branch c yes no, h => by
    simp only [Macro.anyNested, heq _ h.1, anyNestedList_congr_allStmts heq yes h.2.1,
      anyNestedList_congr_allStmts heq no h.2.2]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, heq _ h.1, anyNestedList_congr_allStmts heq body h.2]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, heq _ h.1, anyNestedList_congr_allStmts heq body h.2]
  | .role n body, h => by
    simp only [Macro.anyNested, heq _ h.1, anyNestedList_congr_allStmts heq body h.2]
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, heq _ h.1, anyNestedList_congr_allStmts heq body h.2]
  | .assign .., h | .annotate .., h | .update .., h | .invoke .., h | .ret _, h
  | .assertStatic .., h | .breakLoop, h | .continueLoop, h => by
    simp only [Macro.anyNested, heq _ h]

private theorem anyNestedList_congr_allStmts {P : Statement → Prop} {p q : Statement → Bool}
    (heq : ∀ s, P s → p s = q s) :
    (ss : List Statement) → allStmtsL P ss → Macro.anyNestedList p ss = Macro.anyNestedList q ss
  | [], _ => rfl
  | s :: ss, h => by
    simp only [Macro.anyNestedList, anyNested_congr_allStmts heq s h.1,
      anyNestedList_congr_allStmts heq ss h.2]
end

/-! ## 1. Generic `Cursor` Layer (`Cursor.*WithTable`) -/

namespace Cursor

/-- Local prefix before the first `table.site` communication site. -/
def codeWithTable (table : ScaleCutTable) (p : Cursor) : List Statement :=
  p.todo.takeWhile fun s => !table.site p.signals s

/-- Remainder starting at the first `table.site` communication site. -/
def restWithTable (table : ScaleCutTable) (p : Cursor) : List Statement :=
  p.todo.dropWhile fun s => !table.site p.signals s

theorem restWithTable_head {table : ScaleCutTable} {p : Cursor} {s : Statement}
    {ss : List Statement} (h : p.restWithTable table = s :: ss) :
    table.site p.signals s = Bool.true := by
  have := dropWhile_head_usl (P := fun s => !table.site p.signals s) h
  simpa using this

/-- A local prefix cannot hide a `table.site` site inside local control flow. -/
def localPrefixWithTable (table : ScaleCutTable) (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (table.site p.signals) (p.codeWithTable table) then
    .error "nested communication site inside local control flow"
  else .ok (p.codeWithTable table)

/-- Local segment effect using `localPrefixWithTable`. -/
noncomputable def effectWithTable (table : ScaleCutTable) (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  match p.localPrefixWithTable table with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

/-- Post-segment frame using `effectWithTable`. -/
noncomputable def afterWithTable (table : ScaleCutTable) (ctx : Worker) (p : Cursor)
    (σ : DistState) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    Except String Expr.Frame :=
  (p.effectWithTable table ctx lib).run (p.frame σ)

/-- `Cursor.cutAfter` parametrized by a `ScaleCutTable`. -/
noncomputable def cutAfterWithTable (table : ScaleCutTable) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.restWithTable table with
  | none, [] => .ok .finish
  | none, s :: ss => table.resolve (start f ss p.signals) s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

/-- Resolving a cut reads no memory, for any `ScaleCutTable`. -/
theorem cutAfterWithTable_memory (table : ScaleCutTable) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    p.cutAfterWithTable table ctx layout { f with memory := σ } =
      p.cutAfterWithTable table ctx layout f := rfl

/-- Checked local effect using `effectWithTable` and `cutAfterWithTable`. -/
noncomputable def checkedEffectWithTable (table : ScaleCutTable) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (p.effectWithTable table ctx lib)
    (Fx.cond (p.cutAfterWithTable table ctx layout) (fun _ => ∅) (fun _ => Fx.ok))

/-- Cursor `AgentProgram` parametrized by a `ScaleCutTable`. -/
noncomputable def programWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p =>
      (p.checkedEffectWithTable table ctx layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (p.effectWithTable table ctx lib).run (p.frame σ) >>=
      p.cutAfterWithTable table ctx layout).toOption.getD .finish

/-- Footprint soundness of `Cursor.effectWithTable`. -/
theorem effectWithTable_sound_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor) :
    (p.effectWithTable table ctx lib).Sound ctx := by
  unfold effectWithTable
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

/-- Footprint soundness of `Cursor.checkedEffectWithTable`. -/
theorem checkedEffectWithTable_sound_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (p.checkedEffectWithTable table ctx layout lib).Sound ctx :=
  Fx.seq_sound (p.effectWithTable_sound_lib table hk ha)
    (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))

/-- Footprint soundness of `Cursor.programWithTable` for any sound library. -/
theorem programWithTable_sound_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithTable table ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithTable]
  | ok p => exact (p.checkedEffectWithTable_sound_lib table hk ha layout).segment _ (hs p rfl)

/-- Default-library footprint soundness of `Cursor.programWithTable`. -/
theorem programWithTable_sound (table : ScaleCutTable) {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithTable table ctx layout).segment pc).FootprintSound :=
  programWithTable_sound_lib table (contractsSound ctx) ha layout pc hs

/-- Every executable segment of `Cursor.programWithTable` resolves its next event
through `cutAfterWithTable`. -/
theorem programWithTable_run_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithTable table ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ (p.effectWithTable table ctx lib).run (p.frame σ) = .ok f ∧
      f.memory = τ ∧
      p.cutAfterWithTable table ctx layout f =
        .ok ((programWithTable table ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((p.checkedEffectWithTable table ctx layout lib).run (p.frame σ)).toOption.map
      (·.memory) = some τ at h
    cases hc : (p.checkedEffectWithTable table ctx layout lib).run (p.frame σ) with
    | error _ => rw [hc] at h; cases h
    | ok f =>
      rw [hc] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨x, hx, h1⟩ := Expr.bind_ok hc
      obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
      have hxf : x = f := Except.ok.inj h2
      subst hxf
      refine ⟨p, x, rfl, hx, hm, ?_⟩
      show p.cutAfterWithTable table ctx layout x = Except.ok
        (((p.effectWithTable table ctx lib).run (p.frame σ) >>=
          p.cutAfterWithTable table ctx layout).toOption.getD .finish)
      rw [hx]
      show p.cutAfterWithTable table ctx layout x =
        Except.ok ((p.cutAfterWithTable table ctx layout x).toOption.getD .finish)
      rw [he]; rfl

/-- Full frame & next-event determinism theorem for `Cursor.programWithTable`. -/
theorem programWithTable_frame (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithTable table ctx layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn
      (((programWithTable table ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) :
    (∀ q, q ∉ ((programWithTable table ctx layout lib).segment (.ok p)).writes σ →
      σ'.cell q = σ.cell q) ∧
    ((programWithTable table ctx layout lib).segment (.ok p)).reads τ =
      ((programWithTable table ctx layout lib).segment (.ok p)).reads σ ∧
    ((programWithTable table ctx layout lib).segment (.ok p)).writes τ =
      ((programWithTable table ctx layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((programWithTable table ctx layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        (((programWithTable table ctx layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal ctx.agent σ' τ') ∧
    (programWithTable table ctx layout lib).next (.ok p) τ =
      (programWithTable table ctx layout lib).next (.ok p) σ := by
  have hfs := programWithTable_sound_lib table hk ha layout (.ok p) (fun _ h => by cases h; exact hs)
  have hfx := p.checkedEffectWithTable_sound_lib table hk ha layout
  obtain ⟨p', f, hp', hfxσ, hmem, hcutσ⟩ := programWithTable_run_lib table hrun
  cases hp'
  have hchkσ : (p.checkedEffectWithTable table ctx layout lib).run (p.frame σ) = .ok f := by
    change ((p.effectWithTable table ctx lib).run (p.frame σ) >>= fun x =>
      p.cutAfterWithTable table ctx layout x >>= fun _ => .ok x) = .ok f
    rw [hfxσ]; dsimp only [bind, Except.bind]; rw [hcutσ]
  obtain ⟨hreads, hwrites, hd⟩ := hfx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, hwr, hsl'⟩ := hd f hchkσ
  have hfr : { p.frame σ with memory := τ } = p.frame τ := rfl
  rw [hfr] at hυ
  have hrunτ : ((programWithTable table ctx layout lib).segment (.ok p)).run τ = some υ := by
    change ((p.checkedEffectWithTable table ctx layout lib).run (p.frame τ)).toOption.map
      (·.memory) = some υ
    rw [hυ]; rfl
  refine ⟨fun q hq => hfs.frame σ σ' hrun q hq, hreads, hwrites,
    ⟨υ, hrunτ, by rw [← hmem]; exact hwr, by rw [← hmem]; exact hsl'⟩, ?_⟩
  obtain ⟨x, hx, h1⟩ := Expr.bind_ok hυ
  obtain ⟨_, _, h2⟩ := Expr.bind_ok h1
  have hxf : x = { f with memory := υ } := Except.ok.inj h2
  subst hxf
  show ((p.effectWithTable table ctx lib).run (p.frame τ) >>=
      p.cutAfterWithTable table ctx layout).toOption.getD .finish =
    ((p.effectWithTable table ctx lib).run (p.frame σ) >>=
      p.cutAfterWithTable table ctx layout).toOption.getD .finish
  rw [hx, hfxσ]
  dsimp only [bind, Except.bind]
  rw [cutAfterWithTable_memory]

/-- Generic frozen agreement (`Cursor`): whenever `table.site` agrees with
`Cursor.site` and `table.resolve` agrees with `Cursor.resolveCut` on every statement in `p.todo`,
`Cursor.programWithTable` agrees identically with frozen `Cursor.program`. -/
theorem programWithTable_eq_program (table : ScaleCutTable) {P : Statement → Prop}
    (hsite : ∀ sigs s, P s → table.site sigs s = Cursor.site sigs s)
    (hres : ∀ q s a layout, P s → table.resolve q s a layout = q.resolveCut s a layout)
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : allStmtsL P p.todo) :
    (programWithTable table ctx layout lib).segment (.ok p) =
      (Cursor.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithTable table ctx layout lib).next (.ok p) σ =
      (Cursor.program ctx layout lib).next (.ok p) σ := by
  have hcode : p.codeWithTable table = p.code :=
    takeWhile_congr_allStmts (fun s hs => by rw [hsite p.signals s hs]) hp
  have hrest : p.restWithTable table = p.rest :=
    dropWhile_congr_allStmts (fun s hs => by rw [hsite p.signals s hs]) hp
  have hpref : p.localPrefixWithTable table = p.localPrefix := by
    unfold localPrefixWithTable Cursor.localPrefix
    rw [hcode, anyNestedList_congr_allStmts (fun s hs => hsite p.signals s hs) p.code
      (by rw [← hcode]; exact allStmtsL_takeWhile hp)]
  have heff : p.effectWithTable table ctx lib = p.effect ctx lib := by
    unfold effectWithTable Cursor.effect; rw [hpref]; rfl
  have hcut : ∀ f, p.cutAfterWithTable table ctx layout f = p.cutAfter ctx layout f := by
    intro f
    unfold cutAfterWithTable Cursor.cutAfter
    rw [hrest]
    cases p.terminal with
    | some _ => cases p.rest <;> rfl
    | none =>
      cases hr : p.rest with
      | nil => rfl
      | cons s ss =>
        have hrestP : allStmtsL P (s :: ss) := by
          rw [← hr]; exact allStmtsL_dropWhile hp
        exact hres _ s ctx.agent layout (allStmtsS_head hrestP.1)
  refine ⟨?_, fun σ => ?_⟩
  · show (p.checkedEffectWithTable table ctx layout lib).segment ctx (p.frame (.single default)) =
      (p.checkedEffect ctx layout lib).segment ctx (p.frame (.single default))
    have hcutF : p.cutAfterWithTable table ctx layout = p.cutAfter ctx layout := funext hcut
    have hchk : p.checkedEffectWithTable table ctx layout lib = p.checkedEffect ctx layout lib := by
      simp only [checkedEffectWithTable, Cursor.checkedEffect, heff, hcutF]
    rw [hchk]
  · simp only [programWithTable, Cursor.program, Cursor.after, heff, bind, Except.bind]
    cases (p.effect ctx lib).run (p.frame σ) with
    | error _ => rfl
    | ok f => dsimp only; rw [hcut f]

end Cursor

/-! ## 2. Generic `Nested` Layer (`Nested.*WithTable`, with `Uint32GuardCut` local guard support) -/

namespace Nested

/-- Blocked agent program for non-participating or mismatched actors. -/
def blockedWithTable (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- `Nested.check` parametrized by a `ScaleCutTable`. -/
noncomputable def checkWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> (resume p r).cutAfterWithTable table ctx layout f

private theorem checkWithTable_memory (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithTable table ctx layout p r { f with memory := σ } =
      checkWithTable table ctx layout p r f := rfl

/-- `Nested.flat` parametrized by a `ScaleCutTable`. -/
noncomputable def flatWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  ⟨fun f => (·, p.restWithTable table) <$> (p.checkedEffectWithTable table ctx layout lib).run f,
    (p.checkedEffectWithTable table ctx layout lib).reads,
    (p.checkedEffectWithTable table ctx layout lib).writes⟩

private theorem flatWithTable_fx_lib (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library) :
    (flatWithTable table ctx layout p lib).fx = p.checkedEffectWithTable table ctx layout lib :=
  fx_ext_usl (fun f => by
    simp only [Walk.fx, flatWithTable]
    cases (p.checkedEffectWithTable table ctx layout lib).run f <;> rfl) rfl rfl

private theorem resume_restWithTable (table : ScaleCutTable) (p : Cursor) :
    (resume p (p.restWithTable table)).restWithTable table = p.restWithTable table := by
  cases h : p.restWithTable table with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !table.site p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [Cursor.restWithTable_head h])

private theorem resume_cutAfterWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    (resume p (p.restWithTable table)).cutAfterWithTable table ctx layout f =
      p.cutAfterWithTable table ctx layout f := by
  unfold Cursor.cutAfterWithTable
  rw [resume_restWithTable]
  rfl

section
variable (table : ScaleCutTable) (ctx : Worker) (signals : List Name)
  (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Nested.plain` using `table.site`. -/
noncomputable def plainWithTable (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if table.site signals s then .leaf (chk (s :: after)) (s :: after)
  else if Macro.anyNested (table.site signals) s then .fail loopRefusal
  else .seq (stmtFx ctx s lib) K

mutual
/-- `Nested.walkS` parametrized by `ScaleCutTable` (supporting both `table.site`
and optional thread-private `Uint32GuardCut.evalLocalUint32CastCond` branch guards). -/
noncomputable def walkSWithTable : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if table.site signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else
      match (if table.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) with
      | some g =>
        .cond (Uint32GuardCut.evalLocalUint32CastCond ctx · g)
          (Uint32GuardCut.guardReads · g) fun
            | Bool.true => walkLWithTable yes after K lib
            | Bool.false => walkLWithTable no after K lib
      | none =>
        if Macro.anyNestedList (table.site signals) yes ||
            Macro.anyNestedList (table.site signals) no ||
            (table.enableLocalUint32Guard &&
              (Uint32GuardCut.hasUint32GuardList yes || Uint32GuardCut.hasUint32GuardList no)) then
          .cond (Expr.eval · c) (Expr.evalReads · c) fun
            | .boolean Bool.true => walkLWithTable yes after K lib
            | .boolean Bool.false => walkLWithTable no after K lib
            | _ => .fail "expected a boolean condition"
        else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.loop ..), after, K, lib | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithTable table ctx signals chk s after K lib

/-- `Nested.walkL` parametrized by `ScaleCutTable`. -/
noncomputable def walkLWithTable : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithTable s (ss ++ after) (walkLWithTable ss after K lib) lib
end

/-- Induction principle for `Nested.walkLWithTable`. -/
theorem walkLWithTable_rec_lib (lib : Ops.Library) (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, table.site signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) =
        walkLWithTable table ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithTable table ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (uint32Branch : ∀ c g yes no after K (k : Bool → Walk),
      Uint32GuardCut.uint32CastGuard? c = some g →
      (∀ b : Bool, k b =
        walkLWithTable table ctx signals chk (if b then yes else no) after K lib) →
      (∀ b : Bool, P (walkLWithTable table ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Uint32GuardCut.evalLocalUint32CastCond ctx · g)
        (Uint32GuardCut.guardReads · g) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after → P (walkLWithTable table ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithTable table ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithTable table ctx signals chk s (ss ++ after)
      (walkLWithTable table ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithTable]
      split
      · exact leaf _ _ (by assumption)
      · cases hm : (if table.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) with
        | some g =>
          dsimp only
          have hg : Uint32GuardCut.uint32CastGuard? c = some g := by
            by_cases he : table.enableLocalUint32Guard = Bool.true
            · simpa [he] using hm
            · simp [he] at hm
          refine uint32Branch c g yes no _ _ _ hg (fun b => by cases b <;> rfl) (fun b => ?_)
          have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
        | none =>
          dsimp only
          split
          · refine branch c yes no _ _ _ (fun b => by cases b <;> rfl)
              (fun v hv => ?_) (fun b => ?_)
            · cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl
            · have hy : sizeOf yes < n := by
                subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
              have hno : sizeOf no < n := by
                subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
              cases b
              · exact ih _ hno no rfl _ _ hss
              · exact ih _ hy yes rfl _ _ hss
          · exact step _ _ _ hss
    all_goals
      simp only [walkSWithTable, plainWithTable]
      split
      · exact leaf _ _ (by assumption)
      split
      · exact fail _ _
      · exact step _ _ _ hss

end

/-- `Nested.walk` parametrized by `ScaleCutTable`. -/
noncomputable def walkWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (table.site p.signals) (p.codeWithTable table) ||
      (table.enableLocalUint32Guard && Uint32GuardCut.hasUint32GuardList (p.codeWithTable table)) then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithTable table ctx p.signals (checkWithTable table ctx layout p) p.todo []
        (.leaf (checkWithTable table ctx layout p []) []) lib)
  else flatWithTable table ctx layout p lib

/-- `Nested.program` parametrized by `ScaleCutTable`. -/
noncomputable def programWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithTable table ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithTable table ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithTable table ctx layout fr.1).toOption.getD .finish

/-- `Nested.threadLaunch` parametrized by `ScaleCutTable`. -/
noncomputable def threadLaunchWithTable (table : ScaleCutTable) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  { Nested.threadLaunch env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithTable table a.worker a.signalRegion (lib a)
        else blockedWithTable actor
      | none => blockedWithTable actor }

/-- Footprint soundness of `Nested.walkWithTable`. -/
theorem walkWithTable_sound_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithTable table ctx layout p lib).Sound ctx := by
  unfold walkWithTable
  split
  · refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithTable_rec_lib table ctx p.signals (checkWithTable table ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun _ _ _ => Walk.leaf_sound (checkWithTable_memory table ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ g _ _ _ _ k _ hb hP => ?_)
      p.todo [] _
      (Walk.leaf_sound (checkWithTable_memory table ctx layout p _) _)
    · refine Walk.cond_sound
        (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'; rw [hb]; exact hP b
      · rw [hv v fun b h => hv' ⟨b, h⟩]; exact Walk.fail_sound _ _
    · refine Walk.cond_sound
        (fun f σ h => Uint32GuardCut.evalLocalUint32CastCond_congr ctx f σ g h) fun b => ?_
      rw [hb]; exact hP b
  · have hs := p.checkedEffectWithTable_sound_lib table hk ha layout
    refine ⟨by rw [flatWithTable_fx_lib]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithTable table) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithTable table) <$>
      (p.checkedEffectWithTable table ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl

/-- Footprint soundness of `Nested.programWithTable` for any sound library. -/
theorem programWithTable_sound_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithTable table ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithTable]
  | ok p => exact (walkWithTable_sound_lib table hk ha layout p).fx.segment _ (hs p rfl)

/-- Default-library footprint soundness of `Nested.programWithTable`. -/
theorem programWithTable_sound (table : ScaleCutTable) {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithTable table ctx layout).segment pc).FootprintSound :=
  programWithTable_sound_lib table (contractsSound ctx) ha layout pc hs

/-- A successful `walkWithTable` stops only at a resolved `table.site` (or `[]`). -/
theorem walkWithTable_cut_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithTable table ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfterWithTable table ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → table.site p.signals s = Bool.true := by
  unfold walkWithTable at h
  split at h
  · have key := walkLWithTable_rec_lib table ctx p.signals (checkWithTable table ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfterWithTable table ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → table.site p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_usl h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c _ _ _ _ k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_usl hv h
        rw [hb] at h; exact hP b f g r h)
      (fun _ _ _ _ _ _ k _ hb hP f g r h => by
        obtain ⟨b, -, h⟩ := Expr.bind_ok h
        rw [hb] at h; exact hP b f g r h)
      p.todo [] (.leaf (checkWithTable table ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_usl h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h
  · obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithTable table) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨x, hx, h1⟩ := Expr.bind_ok hrun
    obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
    cases h2
    exact ⟨⟨e, by rw [resume_cutAfterWithTable]; exact he⟩,
      fun s ss h => Cursor.restWithTable_head h⟩

/-- Every executable segment of `Nested.programWithTable` resolves its next event
through `cutAfterWithTable`. -/
theorem programWithTable_run_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithTable table ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithTable table ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      (resume p r).cutAfterWithTable table ctx layout f =
        .ok ((programWithTable table ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithTable table ctx layout p lib).run (p.frame σ)).toOption.map
      (·.memory) = some τ at h
    cases hw : (walkWithTable table ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithTable_cut_lib table hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithTable table ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithTable table ctx layout fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfterWithTable table ctx layout f).toOption.getD .finish)
      rw [he]; rfl

/-- Next-event determinism for `Nested.programWithTable`. -/
theorem nextWithTable_determine_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithTable table ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithTable table ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithTable table ctx layout lib).next (.ok p) τ =
      (programWithTable table ctx layout lib).next (.ok p) σ := by
  have hs := walkWithTable_sound_lib table hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithTable table ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithTable table ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithTable table ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWithTable table ctx layout fr.1).toOption.getD .finish =
    ((walkWithTable table ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithTable table ctx layout fr.1).toOption.getD .finish
  rw [hτ, h, hg]; rfl

/-- Full frame & next-event determinism theorem for `Nested.programWithTable`. -/
theorem programWithTable_frame (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithTable table ctx layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn
      (((programWithTable table ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) :
    (∀ q, q ∉ ((programWithTable table ctx layout lib).segment (.ok p)).writes σ →
      σ'.cell q = σ.cell q) ∧
    ((programWithTable table ctx layout lib).segment (.ok p)).reads τ =
      ((programWithTable table ctx layout lib).segment (.ok p)).reads σ ∧
    ((programWithTable table ctx layout lib).segment (.ok p)).writes τ =
      ((programWithTable table ctx layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((programWithTable table ctx layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        (((programWithTable table ctx layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal ctx.agent σ' τ') ∧
    (programWithTable table ctx layout lib).next (.ok p) τ =
      (programWithTable table ctx layout lib).next (.ok p) σ := by
  have hfs := programWithTable_sound_lib table hk ha layout (.ok p) (fun _ h => by cases h; exact hs)
  have hwSound := walkWithTable_sound_lib table hk ha layout p
  obtain ⟨p', f, r, hp', hw, hmem, _⟩ := programWithTable_run_lib table hrun
  cases hp'
  obtain ⟨hreads, hwrites, hd⟩ := hwSound.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, hwr, hsl'⟩ := hd f (by show Prod.fst <$> _ = _; rw [hw]; rfl)
  have hfr : { p.frame σ with memory := τ } = p.frame τ := rfl
  rw [hfr] at hυ
  have hrunτ : ((programWithTable table ctx layout lib).segment (.ok p)).run τ = some υ := by
    change ((walkWithTable table ctx layout p lib).fx.run (p.frame τ)).toOption.map (·.memory) =
      some υ
    rw [hυ]; rfl
  exact ⟨fun q hq => hfs.frame σ σ' hrun q hq, hreads, hwrites,
    ⟨υ, hrunτ, by rw [← hmem]; exact hwr, by rw [← hmem]; exact hsl'⟩,
    nextWithTable_determine_lib table hk ha hag hl hw⟩

/-- Footprint soundness for every actor of `Nested.threadLaunchWithTable`. -/
theorem threadLaunchWithTable_footprints_lib (table : ScaleCutTable) {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library}
    (actor : Agent) (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithTable table env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithTable]
  cases h : threads actor with
  | none => constructor <;> simp [blockedWithTable]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithTable_sound_lib table (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blockedWithTable]

private theorem walkLWithTable_eq_walkL (table : ScaleCutTable) {P : Statement → Prop}
    (hsite : ∀ sigs s, P s → table.site sigs s = Cursor.site sigs s)
    (hnoU32 : ∀ s, P s → Uint32GuardCut.hasUint32Guard s = Bool.false)
    (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, allStmtsL P r → chk₁ r = chk₂ r) :
    ∀ l after K, allStmtsL P l → allStmtsL P after →
      walkLWithTable table ctx signals chk₁ l after K lib =
        Nested.walkL ctx signals chk₂ l after K lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl hafter
  cases l with
  | nil => rfl
  | cons s ss =>
    have hss_eq := ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
      after K hl.2 hafter
    have htail : allStmtsL P (s :: (ss ++ after)) := ⟨hl.1, allStmtsL_append hl.2 hafter⟩
    have hss_after : allStmtsL P (ss ++ after) := allStmtsL_append hl.2 hafter
    show walkSWithTable table ctx signals chk₁ s (ss ++ after)
        (walkLWithTable table ctx signals chk₁ ss after K lib) lib =
      Nested.walkS ctx signals chk₂ s (ss ++ after)
        (Nested.walkL ctx signals chk₂ ss after K lib) lib
    rw [hss_eq]
    have hs_u32 : Uint32GuardCut.hasUint32Guard s = Bool.false := hnoU32 s (allStmtsS_head hl.1)
    have hs_site : table.site signals s = Cursor.site signals s := hsite signals s (allStmtsS_head hl.1)
    cases s with
    | branch c yes no =>
      have hbc : Uint32GuardCut.uint32CastGuard? c = none := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_u32; exact hs_u32.1.1
      have hy_u32 : Uint32GuardCut.hasUint32GuardList yes = Bool.false := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_u32; exact hs_u32.1.2
      have hno_u32 : Uint32GuardCut.hasUint32GuardList no = Bool.false := by
        simp [Uint32GuardCut.hasUint32Guard] at hs_u32; exact hs_u32.2
      have hy_lt : sizeOf yes < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
      have hno_lt : sizeOf no < n := by
        subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
      have hy_eq := ih _ hy_lt yes rfl (ss ++ after)
        (Nested.walkL ctx signals chk₂ ss after K lib) hl.1.2.1 hss_after
      have hno_eq := ih _ hno_lt no rfl (ss ++ after)
        (Nested.walkL ctx signals chk₂ ss after K lib) hl.1.2.2 hss_after
      have hany_y : Macro.anyNestedList (table.site signals) yes =
          Macro.anyNestedList (Cursor.site signals) yes :=
        anyNestedList_congr_allStmts (fun u hu => hsite signals u hu) yes hl.1.2.1
      have hany_n : Macro.anyNestedList (table.site signals) no =
          Macro.anyNestedList (Cursor.site signals) no :=
        anyNestedList_congr_allStmts (fun u hu => hsite signals u hu) no hl.1.2.2
      have hm_none : (if table.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) = none := by
        rw [hbc]; cases table.enableLocalUint32Guard <;> rfl
      simp only [walkSWithTable, Nested.walkS, hs_site, hm_none, hy_u32, hno_u32, hany_y, hany_n,
        Bool.or_false, Bool.and_false]
      split
      · rw [hchk _ htail]
      · split
        · congr 1; funext v
          cases v with
          | boolean b => cases b <;> simp [hy_eq, hno_eq]
          | _ => rfl
        · rfl
    | _ =>
      have hany : Macro.anyNested (table.site signals) _ = Macro.anyNested (Cursor.site signals) _ :=
        anyNested_congr_allStmts (fun u hu => hsite signals u hu) _ hl.1
      simp only [walkSWithTable, Nested.walkS, plainWithTable, Nested.plain, hs_site, hany]
      split
      · rw [hchk _ htail]
      · rfl

private theorem walk_rest_allStmts {P : Statement → Prop} {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (hp : allStmtsL P p.todo)
    (hw : (Nested.walk ctx layout p lib).run f = .ok (g, r)) :
    allStmtsL P r := by
  unfold Nested.walk at hw
  split at hw
  · have key := Nested.walkL_rec_lib ctx p.signals (Nested.check ctx layout p) lib
      (fun W list => allStmtsL P list → ∀ f g r, W.run f = .ok (g, r) → allStmtsL P r)
      (fun _ _ _ hl _ _ _ h => by obtain ⟨-, -, rfl⟩ := leaf_ok_usl h; exact hl)
      (fun _ _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK hl _ _ _ h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h; exact hK hl.2 g₁ _ _ h)
      (fun c yes no after _ k hb hv hP hl f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_usl hv h
        rw [hb] at h
        have hbr : allStmtsL P ((if b then yes else no) ++ after) := by
          cases b
          · exact allStmtsL_append hl.1.2.2 hl.2
          · exact allStmtsL_append hl.1.2.1 hl.2
        exact hP b hbr f g r h)
      p.todo [] (.leaf (Nested.check ctx layout p []) [])
      (fun _ _ _ _ h => by obtain ⟨-, -, rfl⟩ := leaf_ok_usl h; trivial)
    obtain ⟨g₁, -, hw⟩ := Expr.bind_ok hw
    exact key (by simpa using hp) g₁ g r hw
  · obtain ⟨g₀, -, hg⟩ := Walk.map_ok hw
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    exact allStmtsL_dropWhile hp

/-- Generic frozen agreement (`Nested`): whenever `table.site` agrees with
`Cursor.site`, `table.resolve` agrees with `Cursor.resolveCut`, and no `uint32` cast guard occurs
in `p.todo`, `Nested.programWithTable` agrees identically with frozen `Nested.program`. -/
theorem programWithTable_eq_program (table : ScaleCutTable) {P : Statement → Prop}
    (hsite : ∀ sigs s, P s → table.site sigs s = Cursor.site sigs s)
    (hres : ∀ q s a layout, P s → table.resolve q s a layout = q.resolveCut s a layout)
    (hnoU32 : ∀ s, P s → Uint32GuardCut.hasUint32Guard s = Bool.false)
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : allStmtsL P p.todo) :
    (programWithTable table ctx layout lib).segment (.ok p) =
      (Nested.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithTable table ctx layout lib).next (.ok p) σ =
      (Nested.program ctx layout lib).next (.ok p) σ := by
  have hnoU32L : ∀ l, allStmtsL P l → Uint32GuardCut.hasUint32GuardList l = Bool.false := by
    intro l hl
    induction l with
    | nil => rfl
    | cons s ss ih =>
      simp [Uint32GuardCut.hasUint32GuardList, hnoU32 s (allStmtsS_head hl.1), ih hl.2]
  have hcut : ∀ (q : Cursor) (f : Expr.Frame), allStmtsL P q.todo →
      q.cutAfterWithTable table ctx layout f = q.cutAfter ctx layout f := by
    intro q f hq
    have hrest : q.restWithTable table = q.rest :=
      dropWhile_congr_allStmts (fun s hs => by rw [hsite q.signals s hs]) hq
    unfold Cursor.cutAfterWithTable Cursor.cutAfter
    rw [hrest]
    cases q.terminal with
    | some _ => cases q.rest <;> rfl
    | none =>
      cases hr : q.rest with
      | nil => rfl
      | cons s ss =>
        have hrestP : allStmtsL P (s :: ss) := by rw [← hr]; exact allStmtsL_dropWhile hq
        exact hres _ s ctx.agent layout (allStmtsS_head hrestP.1)
  have hchk : ∀ r, allStmtsL P r →
      checkWithTable table ctx layout p r = Nested.check ctx layout p r := by
    intro r hr; funext f; simp only [checkWithTable, Nested.check]; congr 1
    exact hcut (resume p r) f hr
  have hcode : p.codeWithTable table = p.code :=
    takeWhile_congr_allStmts (fun s hs => by rw [hsite p.signals s hs]) hp
  have hrest : p.restWithTable table = p.rest :=
    dropWhile_congr_allStmts (fun s hs => by rw [hsite p.signals s hs]) hp
  have hcodeP : allStmtsL P p.code := by rw [← hcode]; exact allStmtsL_takeWhile hp
  have hwalk : walkWithTable table ctx layout p lib = Nested.walk ctx layout p lib := by
    unfold walkWithTable Nested.walk
    rw [hcode, hnoU32L p.code hcodeP, Bool.and_false, Bool.or_false,
      anyNestedList_congr_allStmts (fun s hs => hsite p.signals s hs) p.code hcodeP]
    split
    · rw [hchk [] trivial]
      congr 1
      exact walkLWithTable_eq_walkL table hsite hnoU32 ctx p.signals _ _ lib hchk p.todo [] _
        hp trivial
    · have hpref : p.localPrefixWithTable table = p.localPrefix := by
        unfold Cursor.localPrefixWithTable Cursor.localPrefix
        rw [hcode, anyNestedList_congr_allStmts (fun s hs => hsite p.signals s hs) p.code hcodeP]
      have heff : p.effectWithTable table ctx lib = p.effect ctx lib := by
        unfold Cursor.effectWithTable Cursor.effect; rw [hpref]; rfl
      have hcutF : p.cutAfterWithTable table ctx layout = p.cutAfter ctx layout :=
        funext fun f => hcut p f hp
      have hchkE : p.checkedEffectWithTable table ctx layout lib =
          p.checkedEffect ctx layout lib := by
        simp only [Cursor.checkedEffectWithTable, Cursor.checkedEffect, heff, hcutF]
      simp only [flatWithTable, Nested.flat, hrest, hchkE]
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWithTable table ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (Nested.walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [hwalk]
  · show ((walkWithTable table ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithTable table ctx layout fr.1).toOption.getD .finish =
      ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
    rw [hwalk]
    cases hrun : (Nested.walk ctx layout p lib).run (p.frame σ) with
    | error => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      have hr := walk_rest_allStmts hp hrun
      show ((resume p r).cutAfterWithTable table ctx layout g).toOption.getD .finish =
        ((resume p r).cutAfter ctx layout g).toOption.getD .finish
      rw [hcut (resume p r) g hr]

end Nested

/-! ## 3. Generic `Unroll` Layer (`Unroll.*WithTable`, with `T.serial` loop unrolling + `Uint32GuardCut`) -/

namespace Unroll

/-- `Unroll.unitHead?` parametrized by `ScaleCutTable`. -/
def unitHeadWithTable? (table : ScaleCutTable) (signals : List Name) :
    Statement → Option (Name × Nat × List Statement × Statement × List Statement)
  | .loop [i] `T.serial [.pos (.integer v), .pos (.integer w)] body =>
    match hdrop : body.dropWhile replayable with
    | t :: S =>
      if w == v + 1 && v + 1 < 2^31 &&
          ((table.site signals t && (Macro.rebinds t).isEmpty) ||
           (unitHeadWithTable? table signals t).isSome) then
        some (i, v, body.takeWhile replayable, t, S)
      else none
    | [] => none
  | _ => none
termination_by s => sizeOf s
decreasing_by
  have hlt := List.sizeOf_lt_of_mem (mem_of_dropWhile_eq_cons_usl hdrop)
  simp only [Statement.loop.sizeOf_spec]
  omega

/-- Where `Unroll` stops under `table`: a `table.site` or a unit iteration around one. -/
def stopWithTable (table : ScaleCutTable) (signals : List Name) (s : Statement) : Bool :=
  table.site signals s || (unitHeadWithTable? table signals s).isSome

theorem unitHeadWithTable_char {table : ScaleCutTable} {signals : List Name} {s : Statement}
    {i : Name} {v : Nat} {Rb : List Statement} {t : Statement} {S : List Statement}
    (h : unitHeadWithTable? table signals s = some (i, v, Rb, t, S)) :
    s = unit i v (Rb ++ t :: S) ∧ Rb.all replayable = Bool.true ∧ v + 1 < 2^31 := by
  unfold unitHeadWithTable? at h
  split at h
  · rename_i i' v' w body
    split at h
    · rename_i t' S' hd
      split at h
      · rename_i hc
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
        obtain ⟨⟨hw, hv⟩, -⟩ := hc
        cases h
        refine ⟨?_, takeWhile_all_usl _ _, hv⟩
        rw [← hd, List.takeWhile_append_dropWhile, hw]; rfl
      · cases h
    · cases h
  · cases h

theorem unitHeadWithTable_site {table : ScaleCutTable} {signals : List Name} {s : Statement}
    (h : table.site signals s = Bool.true) :
    unitHeadWithTable? table signals s = none := by
  cases s
  case loop bs it args body =>
    rw [table.site_loop_false] at h; cases h
  all_goals simp [unitHeadWithTable?]

/-- `Unroll.dynamicCells?` parametrized by `ScaleCutTable`. -/
def dynamicCellsWithTable? (table : ScaleCutTable) (cells signals : List Name) :
    Statement → Option (LoopForm × Name × List Statement)
  | s@(.loop _ _ _ body) =>
    match s.loopForm with
    | .ok l => match l.schedule, l.ranges with
      | .serial, [r] =>
        if Macro.anyNestedList (stopWithTable table signals) body && headerAdmitted cells l body &&
            constantStep r.step
        then some (l, r.binder, body) else none
      | _, _ => none
    | .error _ => none
  | _ => none

/-- `Unroll.cutIn` parametrized by `ScaleCutTable`. Uses
`exitAtWithBlockTransfer` when `table.widenProgressExit s = true` and `exitAt` otherwise. -/
noncomputable def cutInWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, _htodo : p.todo with
  | none, s :: ss => match _hu : unitHeadWithTable? table p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (enter f i v) with
        | .ok g =>
            let exitFn :=
              if table.widenProgressExit s then exitAtWithBlockTransfer f g i v Rb ss
              else exitAt f g i v Rb ss
            mapNextUSL (fun c => c >>= exitFn) <$>
            if (unitHeadWithTable? table p.signals t).isSome then
              cutInWithTable table ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              table.resolve (Cursor.start g S p.signals) t ctx.agent layout
        | .error e => .error e
    | none => p.cutAfterWithTable table ctx layout f
  | _, _ => p.cutAfterWithTable table ctx layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (unitHeadWithTable_char _hu).1
  have hle := sizeOf_append_right_usl Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [_htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]; omega
  omega

/-- Resolving a loop-nested cut via `cutInWithTable` reads no memory. -/
theorem cutInWithTable_memory (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutInWithTable table ctx layout p { f with memory := σ } =
      cutInWithTable table ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutInWithTable, cutInWithTable]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHeadWithTable? table p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hch := unitHeadWithTable_char hu
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi]
          rw [show enter { f with memory := σ } i v = { enter f i v with memory := σ } from rfl,
            (replay_run ctx _ Rb hch.2.1 (enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (unitHeadWithTable? table p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_usl Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hch.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) <
                    sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]; rfl

/-- `Unroll.check` for `cutInWithTable`. -/
noncomputable def checkWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWithTable table ctx layout (Nested.resume p r) f

private theorem checkWithTable_memory (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithTable table ctx layout p r { f with memory := σ } =
      checkWithTable table ctx layout p r f := by
  unfold checkWithTable
  rw [cutInWithTable_memory]

section
variable (table : ScaleCutTable) (ctx : Worker) (signals : List Name)
  (chk : List Statement → Expr.Frame → Except String Unit)

/-- `Unroll.iterCont` parametrized by `ScaleCutTable`. -/
noncomputable def iterContWithTable (i : Name) (v : Nat) (rest : List Statement) (K : Walk)
    (g : Expr.Frame) : List Statement → Walk
  | [] => K
  | t :: S =>
    if (table.site signals t && (Macro.rebinds t).isEmpty) ||
        (unitHeadWithTable? table signals t).isSome then
      .cond (fun h => scopeStop ctx i v h g (t :: S)) (fun _ => ∅) fun B =>
        .leaf (chk (unit i v B :: rest)) (unit i v B :: rest)
    else .fail Nested.loopRefusal

/-- `Unroll.dynK` parametrized by `ScaleCutTable`. -/
noncomputable def dynKWithTable (i : Name) (B : List Statement) (Wb : Walk)
    (after : List Statement) (K : Walk) : List Nat → Walk
  | [] => K
  | v :: vs =>
    scopeW i v Wb (iterContWithTable table ctx signals chk i v (units i B vs ++ after)
      (dynKWithTable i B Wb after K vs))

/-- `Unroll.plain` parametrized by `ScaleCutTable`. -/
noncomputable def plainWithTable (s : Statement) (after : List Statement) (K : Walk)
    (lib : Ops.Library) (Wb : Walk) : Walk :=
  if stopWithTable table signals s then .leaf (chk (s :: after)) (s :: after)
  else match dynamicCellsWithTable? table (threadScalarCells ctx.allocs) signals s with
    | some (l, i, B) =>
      .cond (dynPlan l i) (planReads · l) (dynKWithTable table ctx signals chk i B Wb after K)
    | none =>
      if Macro.anyNested (stopWithTable table signals) s then .fail Nested.loopRefusal
      else .seq (stmtFx ctx s lib) K

mutual
/-- `Unroll.walkS` parametrized by `ScaleCutTable` (supporting `T.serial` loop
unrolling, `table.site`, and optional thread-private `Uint32GuardCut.evalLocalUint32CastCond`
branch guards). -/
noncomputable def walkSWithTable : Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | .branch c yes no, after, K, lib =>
    if stopWithTable table signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else
      match (if table.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) with
      | some g =>
        .cond (Uint32GuardCut.evalLocalUint32CastCond ctx · g)
          (Uint32GuardCut.guardReads · g) fun
            | Bool.true => walkLWithTable yes after K lib
            | Bool.false => walkLWithTable no after K lib
      | none =>
        if Macro.anyNestedList (stopWithTable table signals) yes ||
            Macro.anyNestedList (stopWithTable table signals) no ||
            (table.enableLocalUint32Guard &&
              (Uint32GuardCut.hasUint32GuardList yes || Uint32GuardCut.hasUint32GuardList no)) then
          .cond (Expr.eval · c) (Expr.evalReads · c) fun
            | .boolean Bool.true => walkLWithTable yes after K lib
            | .boolean Bool.false => walkLWithTable no after K lib
            | _ => .fail "expected a boolean condition"
        else .seq (stmtFx ctx (.branch c yes no) lib) K
  | s@(.loop _ _ _ body), after, K, lib =>
    plainWithTable table ctx signals chk s after K lib
      (walkLWithTable body [] (.leaf (chk []) []) lib)
  | s@(.assign ..), after, K, lib | s@(.annotate ..), after, K, lib
  | s@(.update ..), after, K, lib | s@(.invoke ..), after, K, lib | s@(.ret _), after, K, lib
  | s@(.kernel ..), after, K, lib | s@(.role ..), after, K, lib
  | s@(.assertStatic ..), after, K, lib | s@(.whileLoop ..), after, K, lib
  | s@.breakLoop, after, K, lib | s@.continueLoop, after, K, lib =>
    plainWithTable table ctx signals chk s after K lib (.fail Nested.loopRefusal)

/-- `Unroll.walkL` parametrized by `ScaleCutTable`. -/
noncomputable def walkLWithTable : List Statement → List Statement → Walk →
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Walk
  | [], _, K, _ => K
  | s :: ss, after, K, lib =>
    walkSWithTable s (ss ++ after) (walkLWithTable ss after K lib) lib
end

private theorem iterContWithTable_sound (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f)
    (i : Name) (v : Nat) (rest : List Statement) {K : Walk} (hK : K.Sound ctx)
    (g : Expr.Frame) : ∀ r, (iterContWithTable table ctx signals chk i v rest K g r).Sound ctx
  | [] => hK
  | t :: S => by
    dsimp only [iterContWithTable]
    split
    · exact Walk.cond_sound (fun h σ _ => ⟨rfl, scopeStop_memory ctx i v h g σ (t :: S)⟩)
        (fun B => Walk.leaf_sound (hchk (unit i v B :: rest)) _)
    · exact Walk.fail_sound _ _

private theorem dynKWithTable_sound (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f)
    (i : Name) (B : List Statement) {Wb : Walk} (hWb : Wb.Sound ctx)
    (after : List Statement) {K : Walk} (hK : K.Sound ctx) :
    ∀ vs, (dynKWithTable table ctx signals chk i B Wb after K vs).Sound ctx
  | [] => hK
  | v :: vs =>
    scopeW_sound hWb (fun g r =>
      iterContWithTable_sound table ctx signals chk hchk i v (units i B vs ++ after)
        (dynKWithTable_sound hchk i B hWb after hK vs) g r)
      (fun _ _ r => by cases r <;> rfl)

private theorem walkLWithTable_sound_lib {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f) :
    ∀ l after K, K.Sound ctx → (walkLWithTable table ctx signals chk l after K lib).Sound ctx := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : (walkLWithTable table ctx signals chk ss after K lib).Sound ctx :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show (walkSWithTable table ctx signals chk s (ss ++ after)
      (walkLWithTable table ctx signals chk ss after K lib) lib).Sound ctx
    cases s
    case branch c yes no =>
      simp only [walkSWithTable]
      split
      · exact Walk.leaf_sound (hchk _) _
      · cases hm : (if table.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) with
        | some g =>
          dsimp only
          refine Walk.cond_sound
            (fun f σ h => Uint32GuardCut.evalLocalUint32CastCond_congr ctx f σ g h) fun b => ?_
          have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
        | none =>
          dsimp only
          split
          · refine Walk.cond_sound
              (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
            cases v with
            | boolean b =>
              have hy : sizeOf yes < n := by
                subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
              have hno : sizeOf no < n := by
                subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
              cases b
              · exact ih _ hno no rfl _ _ hss
              · exact ih _ hy yes rfl _ _ hss
            | _ => exact Walk.fail_sound _ _
          · exact Walk.seq_sound (stmtFx_sound_lib ctx hk ha _) hss
    case loop bs it args body =>
      simp only [walkSWithTable, plainWithTable]
      split
      · exact Walk.leaf_sound (hchk _) _
      · split
        · rename_i l' i B _
          have hbody : sizeOf body < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega
          have hWb : (walkLWithTable table ctx signals chk body [] (.leaf (chk []) []) lib).Sound ctx :=
            ih _ hbody body rfl [] _ (Walk.leaf_sound (hchk []) _)
          exact Walk.cond_sound (fun f σ h => dynPlan_congr l' i f σ h)
            (fun vs => dynKWithTable_sound table ctx signals chk hchk i B hWb _ hss vs)
        · split
          · exact Walk.fail_sound _ _
          · exact Walk.seq_sound (stmtFx_sound_lib ctx hk ha _) hss
    all_goals
      simp only [walkSWithTable, plainWithTable]
      split
      · exact Walk.leaf_sound (hchk _) _
      · split
        · rename_i l' i B _
          exact Walk.cond_sound (fun f σ h => dynPlan_congr l' i f σ h)
            (fun vs => dynKWithTable_sound table ctx signals chk hchk i B (Walk.fail_sound _ _) _ hss vs)
        · split
          · exact Walk.fail_sound _ _
          · exact Walk.seq_sound (stmtFx_sound_lib ctx hk ha _) hss

private theorem iterContWithTable_chk (i : Name) (v : Nat) (rest : List Statement) {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) → ∃ u, chk r g = .ok u)
    (g : Expr.Frame) :
    ∀ r f' g' r', (iterContWithTable table ctx signals chk i v rest K g r).run f' = .ok (g', r') →
      ∃ u, chk r' g' = .ok u
  | [], f', g', r', h => hK f' g' r' h
  | t :: S, f', g', r', h => by
    dsimp only [iterContWithTable] at h
    split at h
    · obtain ⟨B, -, h⟩ := Expr.bind_ok h
      obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_usl h
      exact ⟨u, hu⟩
    · cases h

private theorem dynKWithTable_chk (i : Name) (B : List Statement) (Wb : Walk)
    (after : List Statement) {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) → ∃ u, chk r g = .ok u) :
    ∀ vs f g r, (dynKWithTable table ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      ∃ u, chk r g = .ok u
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    dsimp only [dynKWithTable, scopeW] at h
    obtain ⟨⟨g₁, r₁⟩, -, h⟩ := Expr.bind_ok h
    exact iterContWithTable_chk table ctx signals chk i v (units i B vs ++ after)
      (dynKWithTable_chk i B Wb after hK vs) g₁ r₁ _ _ _ h

private theorem walkLWithTable_chk (lib : Ops.Library) :
    ∀ l after K, (∀ f g r, K.run f = .ok (g, r) → ∃ u, chk r g = .ok u) →
      ∀ f g r, (walkLWithTable table ctx signals chk l after K lib).run f = .ok (g, r) →
        ∃ u, chk r g = .ok u := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK f g r h
  cases l with
  | nil => exact hK f g r h
  | cons s ss =>
    have hss : ∀ f g r, (walkLWithTable table ctx signals chk ss after K lib).run f = .ok (g, r) →
        ∃ u, chk r g = .ok u :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    change (walkSWithTable table ctx signals chk s (ss ++ after)
      (walkLWithTable table ctx signals chk ss after K lib) lib).run f = .ok (g, r) at h
    cases s
    case branch c yes no =>
      simp only [walkSWithTable] at h
      split at h
      · obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_usl h; exact ⟨u, hu⟩
      · cases hm : (if table.enableLocalUint32Guard then Uint32GuardCut.uint32CastGuard? c else none) with
        | some grp =>
          rw [hm] at h; dsimp only at h
          obtain ⟨b, -, h⟩ := Expr.bind_ok h
          have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss f g r h
          · exact ih _ hy yes rfl _ _ hss f g r h
        | none =>
          rw [hm] at h; dsimp only at h
          split at h
          · obtain ⟨b, -, h⟩ := cond_ok_usl (fun v hv => by cases v with | boolean b => exact absurd rfl (hv b) | _ => rfl) h
            have hy : sizeOf yes < n := by
              subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
            have hno : sizeOf no < n := by
              subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
            cases b
            · exact ih _ hno no rfl _ _ hss f g r h
            · exact ih _ hy yes rfl _ _ hss f g r h
          · obtain ⟨g₁, -, h⟩ := Expr.bind_ok h; exact hss g₁ g r h
    case loop bs it args body =>
      simp only [walkSWithTable, plainWithTable] at h
      split at h
      · obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_usl h; exact ⟨u, hu⟩
      · split at h
        · obtain ⟨vs, -, h⟩ := Expr.bind_ok h
          exact dynKWithTable_chk table ctx signals chk _ _ _ _ hss vs f g r h
        · split at h
          · cases h
          · obtain ⟨g₁, -, h⟩ := Expr.bind_ok h; exact hss g₁ g r h
    all_goals
      simp only [walkSWithTable, plainWithTable] at h
      split at h
      · obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_usl h; exact ⟨u, hu⟩
      · split at h
        · obtain ⟨vs, -, h⟩ := Expr.bind_ok h
          exact dynKWithTable_chk table ctx signals chk _ _ _ _ hss vs f g r h
        · split at h
          · cases h
          · obtain ⟨g₁, -, h⟩ := Expr.bind_ok h; exact hss g₁ g r h

end

/-- `Unroll.walk` parametrized by `ScaleCutTable`. -/
noncomputable def walkWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (table.site p.signals) (p.codeWithTable table) ||
      (table.enableLocalUint32Guard && Uint32GuardCut.hasUint32GuardList (p.codeWithTable table)) then
    .seq (LocalWord.writeback ctx p.pending)
      (walkLWithTable table ctx p.signals (checkWithTable table ctx layout p) p.todo []
        (.leaf (checkWithTable table ctx layout p []) []) lib)
  else Nested.flatWithTable table ctx layout p lib

/-- `Unroll.program` parametrized by `ScaleCutTable`. -/
noncomputable def programWithTable (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWithTable table ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWithTable table ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithTable table ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

/-- `Unroll.threadLaunch` parametrized by `ScaleCutTable`. -/
noncomputable def threadLaunchWithTable (table : ScaleCutTable) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithTable table a.worker a.signalRegion
        else Nested.blockedWithTable actor
      | none => Nested.blockedWithTable actor }

/-- `Unroll.threadLaunchLib` parametrized by `ScaleCutTable`. -/
noncomputable def threadLaunchLibWithTable (table : ScaleCutTable) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunchLib env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWithTable table a.worker a.signalRegion (lib a)
        else Nested.blockedWithTable actor
      | none => Nested.blockedWithTable actor }

private theorem cutInWithTable_rest (table : ScaleCutTable) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithTable table ctx layout (Nested.resume p (p.restWithTable table)) f =
      p.cutAfterWithTable table ctx layout f := by
  have hres : (Nested.resume p (p.restWithTable table)).restWithTable table =
      p.restWithTable table := by
    cases h : p.restWithTable table with
    | nil => rfl
    | cons s ss =>
      show List.dropWhile (fun s => !table.site p.signals s) (s :: ss) = s :: ss
      exact List.dropWhile_cons_of_neg (by simp [Cursor.restWithTable_head h])
  rw [cutInWithTable]
  cases hterm : p.terminal with
  | some resolve =>
    simp only [Nested.resume, hterm]
    unfold Cursor.cutAfterWithTable
    simp only [Nested.resume, hterm] at hres ⊢
    rw [hres]
  | none =>
    cases hrest : p.restWithTable table with
    | nil =>
      simp only [Nested.resume, hterm]
      unfold Cursor.cutAfterWithTable
      simp only [Nested.resume, hterm, hrest] at hres ⊢
      rw [hres]
    | cons s ss =>
      have hs : table.site p.signals s = Bool.true := Cursor.restWithTable_head hrest
      have hu : unitHeadWithTable? table p.signals s = none := unitHeadWithTable_site hs
      simp only [Nested.resume, hterm]
      split
      · rename_i hsome; rw [hu] at hsome; cases hsome
      · unfold Cursor.cutAfterWithTable
        simp only [Nested.resume, hterm, hrest] at hres ⊢
        rw [hres]

/-- Footprint soundness of `Unroll.walkWithTable`. -/
theorem walkWithTable_sound_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithTable table ctx layout p lib).Sound ctx := by
  unfold walkWithTable
  split
  · refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    exact walkLWithTable_sound_lib table ctx p.signals (checkWithTable table ctx layout p) hk ha
      (fun r f σ => checkWithTable_memory table ctx layout p r f σ) p.todo [] _
      (Walk.leaf_sound (checkWithTable_memory table ctx layout p []) _)
  · have hs := p.checkedEffectWithTable_sound_lib table hk ha layout
    refine ⟨?_, fun f σ hag hsl g r hr => ?_⟩
    · have hfx : (Nested.flatWithTable table ctx layout p lib).fx =
          p.checkedEffectWithTable table ctx layout lib :=
        fx_ext_usl (fun f => by
          simp only [Walk.fx, Nested.flatWithTable]
          cases (p.checkedEffectWithTable table ctx layout lib).run f <;> rfl) rfl rfl
      rw [hfx]; exact hs
    · obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
      have hg' : (g₀, p.restWithTable table) = (g, r) := hg
      obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
      obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
      obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
      refine ⟨{ g₀ with memory := τ }, ?_⟩
      show (·, p.restWithTable table) <$>
        (p.checkedEffectWithTable table ctx layout lib).run { f with memory := σ } = _
      rw [hτ]; rfl

/-- Footprint soundness of `Unroll.programWithTable` for any sound library. -/
theorem programWithTable_sound_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithTable table ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithTable]
  | ok p => exact (walkWithTable_sound_lib table hk ha layout p).fx.segment _ (hs p rfl)

/-- Default-library footprint soundness of `Unroll.programWithTable`. -/
theorem programWithTable_sound (table : ScaleCutTable) {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithTable table ctx layout).segment pc).FootprintSound :=
  programWithTable_sound_lib table (contractsSound ctx) ha layout pc hs

/-- Every executable segment of `Unroll.programWithTable` resolves its next event
through `cutInWithTable`. -/
theorem programWithTable_run_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithTable table ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithTable table ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      cutInWithTable table ctx layout (Nested.resume p r) f =
        .ok ((programWithTable table ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithTable table ctx layout p lib).run (p.frame σ)).toOption.map
      (·.memory) = some τ at h
    cases hw : (walkWithTable table ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      have he : ∃ e, cutInWithTable table ctx layout (Nested.resume p r) f = .ok e := by
        unfold walkWithTable at hw
        split at hw
        · obtain ⟨g₁, -, hw⟩ := Expr.bind_ok hw
          have ⟨u, hu⟩ := walkLWithTable_chk table ctx p.signals (checkWithTable table ctx layout p)
            lib p.todo [] (.leaf (checkWithTable table ctx layout p []) [])
            (fun _ _ _ h => by obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_usl h; exact ⟨u, hu⟩)
            g₁ f r hw
          obtain ⟨e, he, -⟩ := Walk.map_ok hu
          exact ⟨e, he⟩
        · obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hw
          have hg' : (g₀, p.restWithTable table) = (f, r) := hg
          obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
          obtain ⟨_, _, h1⟩ := Expr.bind_ok hrun
          obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
          cases h2
          exact ⟨e, by rw [cutInWithTable_rest]; exact he⟩
      obtain ⟨e, he⟩ := he
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithTable table ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithTable table ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok ((cutInWithTable table ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]; rfl

/-- Next-event determinism for `Unroll.programWithTable`. -/
theorem nextWithTable_determine_lib (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithTable table ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithTable table ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithTable table ctx layout lib).next (.ok p) τ =
      (programWithTable table ctx layout lib).next (.ok p) σ := by
  have hs := walkWithTable_sound_lib table hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithTable table ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithTable table ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithTable table ctx layout p lib).run (p.frame τ) >>= fun fr =>
      cutInWithTable table ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWithTable table ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithTable table ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  dsimp only [bind, Except.bind]
  rw [cutInWithTable_memory]

/-- Full frame & next-event determinism theorem for `Unroll.programWithTable`. -/
theorem programWithTable_frame (table : ScaleCutTable) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithTable table ctx layout lib).segment (.ok p)).run σ = some σ')
    (hag : DistState.AgreesOn
      (((programWithTable table ctx layout lib).segment (.ok p)).reads σ) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ) :
    (∀ q, q ∉ ((programWithTable table ctx layout lib).segment (.ok p)).writes σ →
      σ'.cell q = σ.cell q) ∧
    ((programWithTable table ctx layout lib).segment (.ok p)).reads τ =
      ((programWithTable table ctx layout lib).segment (.ok p)).reads σ ∧
    ((programWithTable table ctx layout lib).segment (.ok p)).writes τ =
      ((programWithTable table ctx layout lib).segment (.ok p)).writes σ ∧
    (∃ τ', ((programWithTable table ctx layout lib).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        (((programWithTable table ctx layout lib).segment (.ok p)).writes σ) σ' τ' ∧
      DistState.SameLocal ctx.agent σ' τ') ∧
    (programWithTable table ctx layout lib).next (.ok p) τ =
      (programWithTable table ctx layout lib).next (.ok p) σ := by
  have hfs := programWithTable_sound_lib table hk ha layout (.ok p) (fun _ h => by cases h; exact hs)
  have hwSound := walkWithTable_sound_lib table hk ha layout p
  obtain ⟨p', f, r, hp', hw, hmem, _⟩ := programWithTable_run_lib table hrun
  cases hp'
  obtain ⟨hreads, hwrites, hd⟩ := hwSound.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, hwr, hsl'⟩ := hd f (by show Prod.fst <$> _ = _; rw [hw]; rfl)
  have hfr : { p.frame σ with memory := τ } = p.frame τ := rfl
  rw [hfr] at hυ
  have hrunτ : ((programWithTable table ctx layout lib).segment (.ok p)).run τ = some υ := by
    change ((walkWithTable table ctx layout p lib).fx.run (p.frame τ)).toOption.map (·.memory) =
      some υ
    rw [hυ]; rfl
  exact ⟨fun q hq => hfs.frame σ σ' hrun q hq, hreads, hwrites,
    ⟨υ, hrunτ, by rw [← hmem]; exact hwr, by rw [← hmem]; exact hsl'⟩,
    nextWithTable_determine_lib table hk ha hag hl hw⟩

/-- Footprint soundness for every actor of `Unroll.threadLaunchLibWithTable`. -/
theorem threadLaunchLibWithTable_footprints (table : ScaleCutTable) {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library}
    (actor : Agent) (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchLibWithTable table env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchLibWithTable]
  cases h : threads actor with
  | none => constructor <;> simp [Nested.blockedWithTable]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithTable_sound_lib table (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [Nested.blockedWithTable]

end Unroll

/-! ## 4. Generic `Nested.threadLaunchAtWithTable` & `CastRewrite`-Composed Launch -/

namespace Nested

/-- `Nested.threadLaunchAt` parametrized by both `ScaleCutTable` and per-thread `Ops.Library`
builder `lib` (backed by `Unroll.threadLaunchLibWithTable` so top-level, branch-nested, local
`uint32`-guarded, and `T.serial` loop-nested cuts all execute through one launch entry point). -/
noncomputable def threadLaunchAtLibWithTable (table : ScaleCutTable)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  let base := Unroll.threadLaunchLibWithTable table env σ threads body signals floats lib
  { base with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch" }

/-- Participating-thread program of `Nested.threadLaunchAtLibWithTable`. -/
theorem threadLaunchAtLibWithTable_program (table : ScaleCutTable)
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtLibWithTable table env σ threads body signals floats lib).program a.threadAgent =
      Unroll.programWithTable table a.worker a.signalRegion (lib a) := by
  simp only [threadLaunchAtLibWithTable, Unroll.threadLaunchLibWithTable, h, if_true]

/-- Footprint soundness for every actor of `Nested.threadLaunchAtLibWithTable`. -/
theorem threadLaunchAtLibWithTable_footprints (table : ScaleCutTable)
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} (actor : Agent) (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound :=
  Unroll.threadLaunchLibWithTable_footprints table (env := env) (σ := σ) (body := body)
    (signals := signals) (floats := floats) actor pc hk hs

/-- Frame & next-event determinism lifted to `Nested.threadLaunchAtLibWithTable`. -/
theorem threadLaunchAtLibWithTable_frame (table : ScaleCutTable)
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a)) {p : Cursor}
    (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
      a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
      a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
      a.threadAgent).segment (.ok p)).reads τ =
      (((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
      a.threadAgent).segment (.ok p)).writes τ =
      (((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
      a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
          a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
      a.threadAgent).next (.ok p) τ =
      ((threadLaunchAtLibWithTable table env σ threads body signals floats lib).program
        a.threadAgent).next (.ok p) σ₁ := by
  rw [threadLaunchAtLibWithTable_program table h] at hrun hag ⊢
  exact Unroll.programWithTable_frame table hk (thread_allocsScoped _ _ _) hs hrun hag hl

/-- `Nested.threadLaunchAt` parametrized by `ScaleCutTable` (backed by
`Unroll.threadLaunchLibWithTable` with `Ops.threadLibraryAt`). -/
noncomputable def threadLaunchAtWithTable (table : ScaleCutTable) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  threadLaunchAtLibWithTable table env σ threads body signals floats fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan

/-- Participating-thread program of `Nested.threadLaunchAtWithTable`. -/
theorem threadLaunchAtWithTable_program (table : ScaleCutTable) {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithTable table plan env σ threads body signals floats).program a.threadAgent =
      Unroll.programWithTable table a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  threadLaunchAtLibWithTable_program table h

/-- Footprint soundness for every actor of `Nested.threadLaunchAtWithTable`. -/
theorem threadLaunchAtWithTable_footprints (table : ScaleCutTable) {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithTable table plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  threadLaunchAtLibWithTable_footprints table actor pc
    (fun a _ => contractsSoundAt_threadLibraryAt a.worker plan) hs

/-- Frame & next-event determinism lifted to `Nested.threadLaunchAtWithTable`. -/
theorem threadLaunchAtWithTable_frame (table : ScaleCutTable) {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) {p : Cursor}
    (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((threadLaunchAtWithTable table plan env σ threads body signals floats).program
      a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((threadLaunchAtWithTable table plan env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((threadLaunchAtWithTable table plan env σ threads body signals floats).program
      a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((threadLaunchAtWithTable table plan env σ threads body signals floats).program
      a.threadAgent).segment (.ok p)).reads τ =
      (((threadLaunchAtWithTable table plan env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((threadLaunchAtWithTable table plan env σ threads body signals floats).program
      a.threadAgent).segment (.ok p)).writes τ =
      (((threadLaunchAtWithTable table plan env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((threadLaunchAtWithTable table plan env σ threads body signals floats).program
      a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((threadLaunchAtWithTable table plan env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((threadLaunchAtWithTable table plan env σ threads body signals floats).program
      a.threadAgent).next (.ok p) τ =
      ((threadLaunchAtWithTable table plan env σ threads body signals floats).program
        a.threadAgent).next (.ok p) σ₁ :=
  threadLaunchAtLibWithTable_frame table h (contractsSoundAt_threadLibraryAt a.worker plan)
    hs hrun hag hl

end Nested

namespace UnifiedScaleLaunch

/-- `CastRewrite`-composed rewritten launch parametrized by `ScaleCutTable`:
prepends `CastRewrite.rewriteCastL`, runs `Nested.launchBody` (`ScalarRewrite`,
`VectorizedDesugar`, `Scoped`, hoists), and executes via `Nested.threadLaunchAtWithTable`. -/
noncomputable def rewrittenLaunchAtWithTable (table : ScaleCutTable) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (outer : List Name) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  match Nested.launchBody outer (CastRewrite.rewriteCastL body) with
  | .ok (allocs, code) =>
    Nested.threadLaunchAtWithTable table plan env σ (Nested.withAllocs allocs threads) code signals
      floats
  | .error e =>
    { Nested.threadLaunchAtWithTable table plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

/-- Participating-thread program of `rewrittenLaunchAtWithTable`. -/
theorem rewrittenLaunchAtWithTable_program (table : ScaleCutTable) {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {allocs : Option (List Allocation)} {code : List Statement}
    {a : ScaleArgs}
    (hb : Nested.launchBody outer (CastRewrite.rewriteCastL body) = .ok (allocs, code))
    (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAtWithTable table plan env σ threads outer body signals floats).program
        a.threadAgent =
      Unroll.programWithTable table (Nested.entry allocs a).worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [rewrittenLaunchAtWithTable, hb]
  rw [← Nested.entry_agent allocs a,
    Nested.threadLaunchAtWithTable_program table (Nested.withAllocs_entry h)]
  cases allocs <;> rfl

/-- Footprint soundness for every actor of `rewrittenLaunchAtWithTable`. -/
theorem rewrittenLaunchAtWithTable_footprints (table : ScaleCutTable) {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAtWithTable table plan env σ threads outer body signals floats).program
      actor).segment pc).FootprintSound := by
  unfold rewrittenLaunchAtWithTable
  cases hb : Nested.launchBody outer (CastRewrite.rewriteCastL body) with
  | error e =>
    exact Nested.threadLaunchAtWithTable_footprints table (plan := plan) (env := env) (σ := σ)
      (body := []) (signals := signals) (floats := floats) actor pc hs
  | ok ac =>
    obtain ⟨allocs, code⟩ := ac
    refine Nested.threadLaunchAtWithTable_footprints table (plan := plan) (env := env) (σ := σ)
      (body := code) (signals := signals) (floats := floats) actor pc fun a' p ha' hp => ?_
    cases allocs with
    | none => exact hs a' p ha' hp
    | some l =>
      simp only [Nested.withAllocs, Option.map_eq_some_iff] at ha'
      obtain ⟨a, ha, rfl⟩ := ha'
      have hag : (Nested.entry (some l) a).threadAgent = a.threadAgent :=
        Nested.entry_agent (some l) a
      simpa only [Nested.entry, hag] using hs a p ha hp

/-- Frame & next-event determinism lifted to `rewrittenLaunchAtWithTable`. -/
theorem rewrittenLaunchAtWithTable_frame (table : ScaleCutTable) {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {allocs : Option (List Allocation)} {code : List Statement}
    {a : ScaleArgs}
    (hb : Nested.launchBody outer (CastRewrite.rewriteCastL body) = .ok (allocs, code))
    (h : threads a.threadAgent = some a) {p : Cursor}
    (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).reads τ =
      (((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).writes τ =
      (((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
          floats).program a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).next (.ok p) τ =
      ((rewrittenLaunchAtWithTable table plan env σ threads outer body signals
        floats).program a.threadAgent).next (.ok p) σ₁ := by
  have hp := rewrittenLaunchAtWithTable_program table (plan := plan) (env := env) (σ := σ)
    (signals := signals) (floats := floats) hb h
  rw [hp] at hrun hag ⊢
  have hk : ContractsSoundAt (Nested.entry allocs a).worker
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
    have hm : (Nested.entry allocs a).worker.mode = a.worker.mode := by cases allocs <;> rfl
    have hsup : (Nested.entry allocs a).worker.support = a.worker.support := by cases allocs <;> rfl
    have hrnd : (Nested.entry allocs a).worker.rounding = a.worker.rounding := by cases allocs <;> rfl
    rw [← hm, ← hsup, ← hrnd]
    exact contractsSoundAt_threadLibraryAt (Nested.entry allocs a).worker plan
  have hagent : (Nested.entry allocs a).worker.agent = a.threadAgent := by cases allocs <;> rfl
  have hs' : Expr.Scoped (Nested.entry allocs a).worker.agent p.names := hagent.symm ▸ hs
  have hl' : DistState.SameLocal (Nested.entry allocs a).worker.agent σ₁ τ := hagent.symm ▸ hl
  simpa only [hagent] using
    Unroll.programWithTable_frame table hk (thread_allocsScoped _ _ _) hs' hrun hag hl'

end UnifiedScaleLaunch

/-! ## Part B: Concrete `landedScaleTable` (All 11 Landed Cuts on `fork/main` `728c3356c`) -/

namespace Cursor

/-- Site classifier extending frozen `Cursor.site` with the landed cuts:
`T.put_block`, `T.get_block`, `T.get_warp`, `T.fence_sys`, `T.fence_gpu`, peer-keyword
`T.copy` (`src_pe` / `dst_pe`), assignment-form `T.atomic_add` (statement-form
`.invoke `T.atomic_add _` is already claimed by frozen `Cursor.site`), `T.multimem_st`, and
`T.multimem_ld_reduce`. Non-peer local `T.copy` delegates unchanged to frozen `Cursor.site`. -/
def siteWithScale (signals : List Name) : Statement → Bool
  | .invoke `T.put_block _ => Bool.true
  | .invoke `T.get_block _ => Bool.true
  | .invoke `T.get_warp _ => Bool.true
  | .invoke `T.fence_sys _ => Bool.true
  | .invoke `T.fence_gpu _ => Bool.true
  | .invoke `T.copy args =>
    if PeerCopyCut.isPeerCopyArgs args then Bool.true
    else Cursor.site signals (.invoke `T.copy args)
  | .assign _ (.call `T.atomic_add _) => Bool.true
  | .invoke `T.multimem_st _ => Bool.true
  | .invoke `T.multimem_ld_reduce _ => Bool.true
  | s => Cursor.site signals s

theorem siteWithScale_putBlock (signals : List Name) (args : List Argument) :
    siteWithScale signals (.invoke `T.put_block args) = Bool.true := rfl

theorem siteWithScale_getBlock (signals : List Name) (args : List Argument) :
    siteWithScale signals (.invoke `T.get_block args) = Bool.true := rfl

theorem siteWithScale_getWarp (signals : List Name) (args : List Argument) :
    siteWithScale signals (.invoke `T.get_warp args) = Bool.true := rfl

theorem siteWithScale_fenceSys (signals : List Name) (args : List Argument) :
    siteWithScale signals (.invoke `T.fence_sys args) = Bool.true := rfl

theorem siteWithScale_fenceGpu (signals : List Name) (args : List Argument) :
    siteWithScale signals (.invoke `T.fence_gpu args) = Bool.true := rfl

theorem siteWithScale_peerCopy (signals : List Name) {args : List Argument}
    (h : PeerCopyCut.isPeerCopyArgs args = Bool.true) :
    siteWithScale signals (.invoke `T.copy args) = Bool.true := by
  simp [siteWithScale, h]

theorem siteWithScale_atomicAdd (signals : List Name) (args : List Argument) :
    siteWithScale signals (.invoke `T.atomic_add args) = Bool.true := by
  simp [siteWithScale, Cursor.site]

theorem siteWithScale_atomicAdd_assign (signals : List Name) (lhs : Place)
    (args : List Argument) :
    siteWithScale signals (.assign lhs (.call `T.atomic_add args)) = Bool.true := rfl

theorem siteWithScale_multimemSt (signals : List Name) (args : List Argument) :
    siteWithScale signals (.invoke `T.multimem_st args) = Bool.true := rfl

theorem siteWithScale_multimemLdReduce (signals : List Name) (args : List Argument) :
    siteWithScale signals (.invoke `T.multimem_ld_reduce args) = Bool.true := rfl

theorem siteWithScale_superset (signals : List Name) (s : Statement)
    (h : Cursor.site signals s = Bool.true) : siteWithScale signals s = Bool.true := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.put_block
    · subst h1; rfl
    · by_cases h2 : fn = `T.get_block
      · subst h2; rfl
      · by_cases h3 : fn = `T.get_warp
        · subst h3; rfl
        · by_cases h4 : fn = `T.fence_sys
          · subst h4; rfl
          · by_cases h5 : fn = `T.fence_gpu
            · subst h5; rfl
            · by_cases h6 : fn = `T.copy
              · subst h6
                by_cases hp : PeerCopyCut.isPeerCopyArgs args = Bool.true <;>
                  simp [siteWithScale, hp, h]
              · by_cases h7 : fn = `T.multimem_st
                · subst h7; rfl
                · by_cases h8 : fn = `T.multimem_ld_reduce
                  · subst h8; rfl
                  · simpa [siteWithScale, h1, h2, h3, h4, h5, h6, h7, h8] using h
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases h7 : fn = `T.atomic_add
      · subst h7; rfl
      · simpa [siteWithScale, h7] using h
    | _ => exact h
  | _ => exact h

theorem siteWithScale_loop_false (signals : List Name) (bs : List Name) (it : Name)
    (args : List Argument) (body : List Statement) :
    siteWithScale signals (.loop bs it args body) = Bool.false := rfl

/-- Strictly-disjoint unified cut resolver composing the communication cuts landed on
`fork/main` (`728c3356c`): `PutBlockCut`, `GetBlockCut`, `GetWarpCut`, `FenceSysCut`, `PeerCopyCut`
(strictly peer-keyword `T.copy` with `src_pe`/`dst_pe`, plus named W6 unscoped refusal for
`T.atomic_add` in both statement and assignment forms), `MultimemCut` (`T.multimem_st` and
fail-closed `T.multimem_ld_reduce`), `Uint32StoreCut` (global `uint32` declared signal-word
`T.st`, refusing `.int64` and negative/out-of-range values fail-closed), and `Uint32GuardCut` ->
frozen `Cursor.resolveCut`.
Non-peer local `T.copy` is never classified as a communication cut (`siteWithScale = false`) and
executes in the local segment through `LocalNormalCopy` (`scaleLibraryAt` /
`scaleThreadLibraryAt`). -/
noncomputable def resolveCutWithScale (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.put_block args => q.resolvePutBlock s a args
  | .invoke `T.get_block args => q.resolveGetBlock s a args
  | .invoke `T.get_warp args => q.resolveGetWarp s a args
  | .invoke `T.fence_sys args => q.resolveFenceSys `T.fence_sys a args
  | .invoke `T.fence_gpu args => q.resolveFenceSys `T.fence_gpu a args
  | .invoke `T.copy args =>
    if PeerCopyCut.isPeerCopyArgs args then q.resolvePeerCopy s a args
    else q.resolveCutWithUint32GuardAndStore s a layout
  | .invoke `T.atomic_add _ | .assign _ (.call `T.atomic_add _) => resolveAtomicAddRefusal
  | .invoke `T.multimem_st args => q.resolveMultimemSt s a args
  | .invoke `T.multimem_ld_reduce args => q.resolveMultimemLdReduce s a args
  | _ => q.resolveCutWithUint32GuardAndStore s a layout

end Cursor

namespace Unroll

/-- Whether `s` is a loop whose body contains a multi-step block/warp transfer
(`T.put_block`, `T.get_block`, or `T.get_warp`) that carries `PutCut.reserved` progress bindings
across unit-iteration boundaries. -/
def hasLoopProgressTransfer : Statement → Bool
  | .loop _ _ _ body =>
    Macro.anyNestedList (fun
      | .invoke `T.put_block _ | .invoke `T.get_block _ | .invoke `T.get_warp _ => Bool.true
      | _ => Bool.false) body
  | _ => Bool.false

end Unroll

namespace UnifiedScaleLaunch

/-- Concrete `ScaleCutTable` composing all landed communication cuts on `fork/main` (`728c3356c`),
paired with `LocalNormalCopy` (`#3143`) local libraries (`scaleLibraryAt` /
`scaleThreadLibraryAt`). -/
noncomputable def landedScaleTable : ScaleCutTable where
  site := Cursor.siteWithScale
  site_superset := Cursor.siteWithScale_superset
  site_loop_false := Cursor.siteWithScale_loop_false
  resolve := Cursor.resolveCutWithScale
  enableLocalUint32Guard := Bool.true
  widenProgressExit := Unroll.hasLoopProgressTransfer

/-! ## Part C: Per-Cut Non-Fallback, Exact Refusal Preservation, W1/W6 No-`SyncEdge`, & Frozen Agreement -/

/-- Exact dispatch for `T.put_block` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_putBlock (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.put_block args) a layout =
      q.resolvePutBlock (.invoke `T.put_block args) a args := rfl

/-- Non-fallback exact refusal preservation for `T.put_block`. -/
theorem resolveCutWithScale_putBlock_error {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (h : q.resolvePutBlock (.invoke `T.put_block args) a args = .error e) :
    q.resolveCutWithScale (.invoke `T.put_block args) a layout = .error e := h

/-- Exact dispatch for `T.get_block` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_getBlock (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.get_block args) a layout =
      q.resolveGetBlock (.invoke `T.get_block args) a args := rfl

/-- Non-fallback exact refusal preservation for `T.get_block`. -/
theorem resolveCutWithScale_getBlock_error {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (h : q.resolveGetBlock (.invoke `T.get_block args) a args = .error e) :
    q.resolveCutWithScale (.invoke `T.get_block args) a layout = .error e := h

/-- Exact dispatch for `T.get_warp` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_getWarp (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.get_warp args) a layout =
      q.resolveGetWarp (.invoke `T.get_warp args) a args := rfl

/-- Non-fallback exact refusal preservation for `T.get_warp`. -/
theorem resolveCutWithScale_getWarp_error {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (h : q.resolveGetWarp (.invoke `T.get_warp args) a args = .error e) :
    q.resolveCutWithScale (.invoke `T.get_warp args) a layout = .error e := h

/-- Exact dispatch for `T.fence_sys` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_fenceSys (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.fence_sys args) a layout =
      q.resolveFenceSys `T.fence_sys a args := rfl

/-- Non-fallback exact refusal preservation for `T.fence_sys`. -/
theorem resolveCutWithScale_fenceSys_error {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (h : q.resolveFenceSys `T.fence_sys a args = .error e) :
    q.resolveCutWithScale (.invoke `T.fence_sys args) a layout = .error e := h

/-- Exact dispatch for `T.fence_gpu` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_fenceGpu (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.fence_gpu args) a layout =
      q.resolveFenceSys `T.fence_gpu a args := rfl

/-- Non-fallback exact refusal preservation for `T.fence_gpu`. -/
theorem resolveCutWithScale_fenceGpu_error {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (h : q.resolveFenceSys `T.fence_gpu a args = .error e) :
    q.resolveCutWithScale (.invoke `T.fence_gpu args) a layout = .error e := h

/-- Exact dispatch for peer-keyword `T.copy` (`src_pe` / `dst_pe`) in
`resolveCutWithScale`. -/
theorem resolveCutWithScale_peerCopy (q : Cursor) {args : List Argument} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : PeerCopyCut.isPeerCopyArgs args = Bool.true) :
    q.resolveCutWithScale (.invoke `T.copy args) a layout =
      q.resolvePeerCopy (.invoke `T.copy args) a args := by
  simp [Cursor.resolveCutWithScale, h]

/-- Non-fallback exact refusal preservation for peer-keyword `T.copy`
(preserving exact `PeerCopyCut` refusal strings, including `PeerCopyCut.noRemotePeRefusal`). -/
theorem resolveCutWithScale_peerCopy_error {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (h : PeerCopyCut.isPeerCopyArgs args = Bool.true)
    (herr : q.resolvePeerCopy (.invoke `T.copy args) a args = .error e) :
    q.resolveCutWithScale (.invoke `T.copy args) a layout = .error e := by
  rw [resolveCutWithScale_peerCopy q a layout h, herr]

/-- Exact named W6 unscoped-atomic refusal for statement-form `T.atomic_add` in
`resolveCutWithScale` (matching `#3131` `PeerCopyCut`, never falling back to frozen `Cursor`). -/
theorem resolveCutWithScale_atomicAdd (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.atomic_add args) a layout =
      .error PeerCopyCut.atomicAddRefusal := rfl

/-- Exact named W6 unscoped-atomic refusal for assignment-form `old = T.atomic_add(...)` in
`resolveCutWithScale` (matching `#3131` `PeerCopyCut`, never falling back to frozen `Cursor`). -/
theorem resolveCutWithScale_atomicAdd_assign (q : Cursor) (lhs : Place) (args : List Argument)
    (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.assign lhs (.call `T.atomic_add args)) a layout =
      .error PeerCopyCut.atomicAddRefusal := rfl

/-- Non-peer local `T.copy` (no `src_pe`/`dst_pe`) is NOT intercepted by
`PeerCopyCut` and delegates directly to frozen `Cursor.resolveCut`. -/
theorem resolveCutWithScale_localCopy_fallback (q : Cursor) {args : List Argument} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : PeerCopyCut.isPeerCopyArgs args = Bool.false) :
    q.resolveCutWithScale (.invoke `T.copy args) a layout =
      q.resolveCut (.invoke `T.copy args) a layout := by
  simp [Cursor.resolveCutWithScale, Cursor.resolveCutWithUint32GuardAndStore,
    Cursor.resolveCutWithUint32Guard, h]

/-- Exact dispatch for `T.multimem_st` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_multimemSt (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.multimem_st args) a layout =
      q.resolveMultimemSt (.invoke `T.multimem_st args) a args := rfl

/-- Non-fallback exact refusal preservation for `T.multimem_st`. -/
theorem resolveCutWithScale_multimemSt_error {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (h : q.resolveMultimemSt (.invoke `T.multimem_st args) a args = .error e) :
    q.resolveCutWithScale (.invoke `T.multimem_st args) a layout = .error e := h

/-- Exact dispatch for `T.multimem_ld_reduce` in `resolveCutWithScale`
(delegating to `Cursor.resolveMultimemLdReduce`, which refuses fail-closed with
`MultimemCut.ldReduceRefusal`). -/
theorem resolveCutWithScale_multimemLdReduce (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.multimem_ld_reduce args) a layout =
      q.resolveMultimemLdReduce (.invoke `T.multimem_ld_reduce args) a args := rfl

/-- Non-fallback exact refusal preservation for `T.multimem_ld_reduce`
(preserving `MultimemCut.ldReduceRefusal`). -/
theorem resolveCutWithScale_multimemLdReduce_error (q : Cursor) (args : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCutWithScale (.invoke `T.multimem_ld_reduce args) a layout =
      .error MultimemCut.ldReduceRefusal := rfl

/-- Exact dispatch for `Uint32StoreCut` (`#3139`): when `T.st` targets a declared `uint32`
(`.nat`) signal buffer (`Uint32StoreCut.isUint32SignalSt q args = true`), `resolveCutWithScale`
delegates directly to `Cursor.resolveUint32St`. -/
theorem resolveCutWithScale_uint32St (q : Cursor) {args : List Argument} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : Uint32StoreCut.isUint32SignalSt q args = Bool.true) :
    q.resolveCutWithScale (.invoke `T.st args) a layout =
      q.resolveUint32St a args layout := by
  simp [Cursor.resolveCutWithScale, Cursor.resolveCutWithUint32GuardAndStore, h]

/-- Non-fallback exact refusal preservation for `Uint32StoreCut` (`#3139`): when `T.st` targets a
declared `uint32` (`.nat`) signal buffer and `Cursor.resolveUint32St` fails with exact string `e`
(e.g., `"int64 T.st value lowers to a 64-bit store"`, `"uint32 T.st value outside [0, 2^32)"`,
`"expected an integer uint32 T.st value"`, or `"uint32 conflicts with a signed signal layout"`),
`resolveCutWithScale` returns that exact `.error e` without falling back to frozen `Cursor`. -/
theorem resolveCutWithScale_uint32St_error {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (h : Uint32StoreCut.isUint32SignalSt q args = Bool.true)
    (herr : q.resolveUint32St a args layout = .error e) :
    q.resolveCutWithScale (.invoke `T.st args) a layout = .error e := by
  rw [resolveCutWithScale_uint32St q a layout h, herr]

/-- ValidWork / emission characterization for `Uint32StoreCut` (`#3139`) through
`resolveCutWithScale`: every successful `uint32` signal `T.st` cut emits a single store by `a`
to the peer-resolved global `uint32` signal cell `p` with `(layout p).isNone = true` and a `.nat`
cell value `< 2^32`, continuing with `q`. -/
theorem resolveCutWithScale_uint32St_emit {q : Cursor} {args : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hu : Uint32StoreCut.isUint32SignalSt q args = Bool.true)
    (h : q.resolveCutWithScale (.invoke `T.st args) a layout = .ok n) :
    ∃ dst r pe p m k,
      Uint32StoreCut.stArg? args `dst 0 = some dst ∧
      q.uint32SignalCell dst = .ok r ∧
      MemCut.peer a q.names r.base pe = .ok p ∧
      (layout p).isNone = Bool.true ∧
      k < 2^32 ∧
      n = .emitGroup ⟨a, .access .store p m, .store (.of .nat k)⟩ [] (fun _ => .ok q) := by
  rw [resolveCutWithScale_uint32St q a layout hu] at h
  exact Cursor.resolveUint32St_emit h

/-- Non-`uint32` or non-signal `T.st` (including `.int` signal `T.st`) is NOT intercepted by
`Uint32StoreCut` and delegates directly to frozen `Cursor.resolveCut`. -/
theorem resolveCutWithScale_st_nonUint32_fallback (q : Cursor) {args : List Argument} (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : Uint32StoreCut.isUint32SignalSt q args = Bool.false) :
    q.resolveCutWithScale (.invoke `T.st args) a layout =
      q.resolveCut (.invoke `T.st args) a layout := by
  simp [Cursor.resolveCutWithScale, Cursor.resolveCutWithUint32GuardAndStore,
    Cursor.resolveCutWithUint32Guard, h]

/-- Predicate identifying the landed direct cut heads handled explicitly in
`resolveCutWithScale`: `T.put_block`, `T.get_block`, `T.get_warp`, `T.fence_sys`, `T.fence_gpu`,
peer-keyword `T.copy` (`src_pe` / `dst_pe`), `T.atomic_add` (both statement and assignment forms),
`T.multimem_st`, and `T.multimem_ld_reduce`. -/
def isLandedInvokeCut : Statement → Bool
  | .invoke `T.put_block _ => Bool.true
  | .invoke `T.get_block _ => Bool.true
  | .invoke `T.get_warp _ => Bool.true
  | .invoke `T.fence_sys _ => Bool.true
  | .invoke `T.fence_gpu _ => Bool.true
  | .invoke `T.copy args => PeerCopyCut.isPeerCopyArgs args
  | .invoke `T.atomic_add _ => Bool.true
  | .assign _ (.call `T.atomic_add _) => Bool.true
  | .invoke `T.multimem_st _ => Bool.true
  | .invoke `T.multimem_ld_reduce _ => Bool.true
  | _ => Bool.false

/-- Exact fallback to `Cursor.resolveCutWithUint32GuardAndStore` on any statement whose
head is none of `{T.put_block, T.get_block, T.get_warp, T.fence_sys, T.fence_gpu, peer T.copy,
T.atomic_add (statement or assignment), T.multimem_st, T.multimem_ld_reduce}`. -/
theorem resolveCutWithScale_uint32GuardAndStore_fallback (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : isLandedInvokeCut s = Bool.false) :
    q.resolveCutWithScale s a layout = q.resolveCutWithUint32GuardAndStore s a layout := by
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.put_block
    · subst h1; simp [isLandedInvokeCut] at h
    · by_cases h2 : fn = `T.get_block
      · subst h2; simp [isLandedInvokeCut] at h
      · by_cases h3 : fn = `T.get_warp
        · subst h3; simp [isLandedInvokeCut] at h
        · by_cases h4 : fn = `T.fence_sys
          · subst h4; simp [isLandedInvokeCut] at h
          · by_cases h5 : fn = `T.fence_gpu
            · subst h5; simp [isLandedInvokeCut] at h
            · by_cases h6 : fn = `T.copy
              · subst h6
                have hp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by
                  simpa [isLandedInvokeCut] using h
                simp [Cursor.resolveCutWithScale, hp]
              · by_cases h7 : fn = `T.atomic_add
                · subst h7; simp [isLandedInvokeCut] at h
                · by_cases h8 : fn = `T.multimem_st
                  · subst h8; simp [isLandedInvokeCut] at h
                  · by_cases h9 : fn = `T.multimem_ld_reduce
                    · subst h9; simp [isLandedInvokeCut] at h
                    · unfold Cursor.resolveCutWithScale
                      simp [h1, h2, h3, h4, h5, h6, h7, h8, h9]
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases h7 : fn = `T.atomic_add
      · subst h7; simp [isLandedInvokeCut] at h
      · unfold Cursor.resolveCutWithScale; simp [h7]
    | _ => rfl
  | _ => rfl

/-- Exact fallback to `Cursor.resolveCutWithUint32Guard` on any statement whose head is neither in
`isLandedInvokeCut` nor a `T.st` invocation. -/
theorem resolveCutWithScale_uint32Guard_fallback (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (h : isLandedInvokeCut s = Bool.false)
    (hst : Uint32StoreCut.hasSt s = Bool.false) :
    q.resolveCutWithScale s a layout = q.resolveCutWithUint32Guard s a layout := by
  rw [resolveCutWithScale_uint32GuardAndStore_fallback q s a layout h]
  exact q.resolveCutWithUint32GuardAndStore_of_not_hasSt s a layout hst

/-- Non-fallback exact refusal preservation for `Uint32GuardCut` branch guards. -/
theorem resolveCutWithScale_uint32Guard_branch_error {q : Cursor} {c : Value}
    {yes no : List Statement} {a : Agent} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {g : Uint32GuardCut.Uint32CastGuard} {e : String}
    (hg : Uint32GuardCut.uint32CastGuard? c = some g)
    (herr : q.resolveUint32GuardCut (.branch c yes no) a layout = .error e) :
    q.resolveCutWithScale (.branch c yes no) a layout = .error e := by
  simp only [Cursor.resolveCutWithScale, Cursor.resolveCutWithUint32GuardAndStore,
    Cursor.resolveCutWithUint32Guard, hg, herr]

/-- Non-fallback exact refusal preservation for `Uint32GuardCut` while guards. -/
theorem resolveCutWithScale_uint32Guard_while_error {q : Cursor} {c : Value}
    {body : List Statement} {a : Agent} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {g : Uint32GuardCut.Uint32CastGuard} {e : String}
    (hg : Uint32GuardCut.uint32CastGuard? c = some g)
    (herr : q.resolveUint32GuardCut (.whileLoop c body) a layout = .error e) :
    q.resolveCutWithScale (.whileLoop c body) a layout = .error e := by
  simp only [Cursor.resolveCutWithScale, Cursor.resolveCutWithUint32GuardAndStore,
    Cursor.resolveCutWithUint32Guard, hg, herr]

/-- Exact fallback to frozen `Cursor.resolveCut` on any statement that is neither
one of the landed direct cuts (`isLandedInvokeCut`), an explicit `uint32 -> int32` cast guard,
nor a `T.st` invocation (preserving exact frozen refusals for excluded cuts). -/
theorem resolveCutWithScale_frozen_fallback (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hinv : isLandedInvokeCut s = Bool.false)
    (hu32 : Uint32GuardCut.hasUint32Guard s = Bool.false)
    (hst : Uint32StoreCut.hasSt s = Bool.false) :
    q.resolveCutWithScale s a layout = q.resolveCut s a layout := by
  rw [resolveCutWithScale_uint32Guard_fallback q s a layout hinv hst]
  exact q.resolveCutWithUint32Guard_of_not_hasUint32Guard s a layout hu32

/-- Exact fallback to frozen `Cursor.resolveCut` whenever `q` has no declared `.nat` (`uint32`)
signal buffer (so even `.int` signal `T.st` agrees identically with frozen `Cursor.resolveCut`). -/
theorem resolveCutWithScale_frozen_fallback_of_not_uint32Signal (q : Cursor) (s : Statement)
    (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hinv : isLandedInvokeCut s = Bool.false)
    (hu32 : Uint32GuardCut.hasUint32Guard s = Bool.false)
    (hnosig : Uint32StoreCut.hasUint32Signal q.signals q.names = Bool.false) :
    q.resolveCutWithScale s a layout = q.resolveCut s a layout := by
  rw [resolveCutWithScale_uint32GuardAndStore_fallback q s a layout hinv]
  cases s with
  | invoke fn args =>
    by_cases hst : fn = `T.st
    · subst hst
      rw [q.resolveCutWithUint32GuardAndStore_of_not_uint32SignalSt args a layout
        (Uint32StoreCut.isUint32SignalSt_false_of_not_hasUint32Signal hnosig)]
      exact q.resolveCutWithUint32Guard_of_not_hasUint32Guard _ a layout hu32
    · rw [q.resolveCutWithUint32GuardAndStore_of_not_st _ a layout (fun _ heq => by cases heq; exact hst rfl)]
      exact q.resolveCutWithUint32Guard_of_not_hasUint32Guard _ a layout hu32
  | _ =>
    rw [q.resolveCutWithUint32GuardAndStore_of_not_st _ a layout (fun _ heq => by cases heq)]
    exact q.resolveCutWithUint32Guard_of_not_hasUint32Guard _ a layout hu32

/-- Exact refusal preservation for frozen `Cursor.resolveCut` statements (including
unmodeled calls and cuts not yet composed into `landedScaleTable`). -/
theorem resolveCutWithScale_frozen_error {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {e : String}
    (hinv : isLandedInvokeCut s = Bool.false)
    (hu32 : Uint32GuardCut.hasUint32Guard s = Bool.false)
    (hst : Uint32StoreCut.hasSt s = Bool.false)
    (herr : q.resolveCut s a layout = .error e) :
    q.resolveCutWithScale s a layout = .error e := by
  rw [resolveCutWithScale_frozen_fallback q s a layout hinv hu32 hst, herr]

/-! ### W1 / W6 No-`SyncEdge` Preservation & `landedScaleTable_sound` -/

/-- W1 no-`SyncEdge` preservation for `T.put_block` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_putBlock_no_syncEdge {q : Cursor} {a a' : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveCutWithScale (.invoke `T.put_block args) a layout =
      .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧ ¬ SyncEdge reach p x (a', e) :=
  Cursor.resolvePutBlock_no_syncEdge h

/-- W1 no-`SyncEdge` preservation for `T.get_block` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_getBlock_no_syncEdge {q : Cursor} {a a' : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveCutWithScale (.invoke `T.get_block args) a layout =
      .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧ ¬ SyncEdge reach p x (a', e) :=
  Cursor.resolveGetBlock_no_syncEdge h

/-- W1 no-`SyncEdge` preservation for `T.get_warp` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_getWarp_no_syncEdge {q : Cursor} {a a' : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveCutWithScale (.invoke `T.get_warp args) a layout =
      .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧ ¬ SyncEdge reach p x (a', e) :=
  Cursor.resolveGetWarp_no_syncEdge h

/-- W6 no-`SyncEdge` preservation for `T.fence_sys` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_fenceSys_no_syncEdge {q : Cursor} {a : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {hd : Emission} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveCutWithScale (.invoke `T.fence_sys args) a layout =
      .ok (.emitGroup hd ms cont)) :
    ms = [] ∧ Dist.CASGroup hd ms ∧ hd = ⟨a, .fence .plain, .noValue⟩ ∧
      ∀ reach p x, ¬ SyncEdge reach p (hd.actor, hd.event) x ∧
        ¬ SyncEdge reach p x (hd.actor, hd.event) :=
  Cursor.resolveFenceSys_no_syncEdge h

/-- W6 no-`SyncEdge` preservation for `T.fence_gpu` in `resolveCutWithScale`. -/
theorem resolveCutWithScale_fenceGpu_no_syncEdge {q : Cursor} {a : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {hd : Emission} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveCutWithScale (.invoke `T.fence_gpu args) a layout =
      .ok (.emitGroup hd ms cont)) :
    ms = [] ∧ Dist.CASGroup hd ms ∧ hd = ⟨a, .fence .plain, .noValue⟩ ∧
      ∀ reach p x, ¬ SyncEdge reach p (hd.actor, hd.event) x ∧
        ¬ SyncEdge reach p x (hd.actor, hd.event) :=
  Cursor.resolveFenceSys_no_syncEdge h

/-- W1 no-`SyncEdge` preservation for peer-keyword `T.copy` in
`resolveCutWithScale`. -/
theorem resolveCutWithScale_peerCopy_no_syncEdge {q : Cursor} {a a' : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hp : PeerCopyCut.isPeerCopyArgs args = Bool.true)
    (h : q.resolveCutWithScale (.invoke `T.copy args) a layout =
      .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ Dist.CASGroup ⟨a', e, d⟩ ms ∧ a' = a ∧
      (∃ ak p, e = .access ak p .plain) ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧ ¬ SyncEdge reach p x (a', e) := by
  rw [resolveCutWithScale_peerCopy q a layout hp] at h
  exact Cursor.resolvePeerCopy_no_syncEdge h

/-- W1 no-`SyncEdge` and `CASGroup` preservation for `T.multimem_st` in
`resolveCutWithScale`. -/
theorem resolveCutWithScale_multimemSt_no_syncEdge {q : Cursor} {a : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {hd : Emission} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveCutWithScale (.invoke `T.multimem_st args) a layout =
      .ok (.emitGroup hd ms cont)) :
    hd.actor = a ∧ ms = [] ∧ Dist.CASGroup hd ms ∧
      (∃ kind p, hd.event = .access kind p .plain) ∧
      ∀ reach qAddr other,
        ¬ SyncEdge reach qAddr (hd.actor, hd.event) other ∧
        ¬ SyncEdge reach qAddr other (hd.actor, hd.event) :=
  Cursor.resolveMultimemSt_no_syncEdge h

/-- W1 no-`SyncEdge` and `CASGroup` preservation for `T.multimem_ld_reduce` in
`resolveCutWithScale` (vacuous, since `T.multimem_ld_reduce` is universally refused fail-closed). -/
theorem resolveCutWithScale_multimemLdReduce_no_syncEdge {q : Cursor} {a : Agent}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {hd : Emission} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : q.resolveCutWithScale (.invoke `T.multimem_ld_reduce args) a layout =
      .ok (.emitGroup hd ms cont)) :
    hd.actor = a ∧ ms = [] ∧ Dist.CASGroup hd ms ∧
      ∀ reach qAddr other,
        ¬ SyncEdge reach qAddr (hd.actor, hd.event) other ∧
        ¬ SyncEdge reach qAddr other (hd.actor, hd.event) := by
  cases h

/-- Combined W1/W6 no-`SyncEdge` preservation across all landed direct cuts
(`T.put_block`, `T.get_block`, `T.get_warp`, `T.fence_sys`, `T.fence_gpu`, peer `T.copy`,
`T.atomic_add` statement/assignment forms, `T.multimem_st`, and fail-closed
`T.multimem_ld_reduce`). -/
theorem resolveCutWithScale_landed_no_syncEdge {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {hd : Emission} {ms : List Emission}
    {cont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hinv : isLandedInvokeCut s = Bool.true)
    (h : q.resolveCutWithScale s a layout = .ok (.emitGroup hd ms cont)) :
    ms = [] ∧ hd.actor = a ∧ Dist.CASGroup hd ms ∧
      ∀ reach p x, ¬ SyncEdge reach p (hd.actor, hd.event) x ∧
        ¬ SyncEdge reach p x (hd.actor, hd.event) := by
  cases hd with
  | mk a' e d =>
    cases s with
    | invoke fn args =>
      by_cases h1 : fn = `T.put_block
      · subst h1
        obtain ⟨rfl, rfl, hns⟩ := resolveCutWithScale_putBlock_no_syncEdge h
        exact ⟨rfl, rfl, Or.inl rfl, hns⟩
      · by_cases h2 : fn = `T.get_block
        · subst h2
          obtain ⟨rfl, rfl, hns⟩ := resolveCutWithScale_getBlock_no_syncEdge h
          exact ⟨rfl, rfl, Or.inl rfl, hns⟩
        · by_cases h3 : fn = `T.get_warp
          · subst h3
            obtain ⟨rfl, rfl, hns⟩ := resolveCutWithScale_getWarp_no_syncEdge h
            exact ⟨rfl, rfl, Or.inl rfl, hns⟩
          · by_cases h4 : fn = `T.fence_sys
            · subst h4
              obtain ⟨rfl, hcas, hhd, hns⟩ := resolveCutWithScale_fenceSys_no_syncEdge h
              cases hhd; exact ⟨rfl, rfl, hcas, hns⟩
            · by_cases h5 : fn = `T.fence_gpu
              · subst h5
                obtain ⟨rfl, hcas, hhd, hns⟩ := resolveCutWithScale_fenceGpu_no_syncEdge h
                cases hhd; exact ⟨rfl, rfl, hcas, hns⟩
              · by_cases h6 : fn = `T.copy
                · subst h6
                  have hp : PeerCopyCut.isPeerCopyArgs args = Bool.true := by
                    simpa [isLandedInvokeCut] using hinv
                  obtain ⟨rfl, hcas, rfl, -, hns⟩ := resolveCutWithScale_peerCopy_no_syncEdge hp h
                  exact ⟨rfl, rfl, hcas, hns⟩
                · by_cases h7 : fn = `T.atomic_add
                  · subst h7
                    simp [Cursor.resolveCutWithScale, Cursor.resolveAtomicAddRefusal] at h
                  · by_cases h8 : fn = `T.multimem_st
                    · subst h8
                      obtain ⟨hact, rfl, hcas, -, hns⟩ := resolveCutWithScale_multimemSt_no_syncEdge h
                      exact ⟨rfl, hact, hcas, hns⟩
                    · by_cases h9 : fn = `T.multimem_ld_reduce
                      · subst h9; cases h
                      · simp [isLandedInvokeCut, h1, h2, h3, h4, h5, h6, h7, h8, h9] at hinv
    | assign lhs rhs =>
      cases rhs with
      | call fn args =>
        by_cases h7 : fn = `T.atomic_add
        · subst h7
          simp [Cursor.resolveCutWithScale, Cursor.resolveAtomicAddRefusal] at h
        · simp [isLandedInvokeCut, h7] at hinv
      | _ => simp [isLandedInvokeCut] at hinv
    | _ => simp [isLandedInvokeCut] at hinv

private theorem resolveUint32GuardCut_scoped {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hs : Expr.Scoped a q.names) (h : q.resolveUint32GuardCut s a layout = .ok n) :
    Cursor.Conts (fun q' => Expr.Scoped a q'.names) n := by
  unfold Cursor.resolveUint32GuardCut at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; swap; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h; swap; · cases h
  split at h; · cases h
  split at h; · cases h
  cases h
  intro rs x hx
  cases rs with
  | nil => cases hx
  | cons cell rest =>
    cases cell with
    | none => cases hx
    | some c =>
      cases rest with
      | cons _ _ => cases hx
      | nil =>
        obtain ⟨b, -, hx'⟩ := Expr.bind_ok hx
        cases hx'
        exact hs

/-- `landedScaleTable` satisfies the `ScaleCutTable.Sound` contract across all
overridden and extended cuts (`PutBlock`, `GetBlock`, `GetWarp`, `FenceSys`, `FenceGpu`,
`PeerCopy`, `MultimemSt`, `MultimemLdReduce`, `Uint32StoreCut`, and `Uint32GuardCut`). -/
theorem landedScaleTable_sound : landedScaleTable.Sound where
  casGroup_on_override := by
    intro q s a layout hd tl k hne hok
    by_cases hinv : isLandedInvokeCut s = Bool.true
    · obtain ⟨_, hact, hcas, _⟩ := resolveCutWithScale_landed_no_syncEdge hinv hok
      exact ⟨hact, hcas⟩
    · have hinvF : isLandedInvokeCut s = Bool.false := by
        cases hc : isLandedInvokeCut s <;> simp_all
      have hfb := resolveCutWithScale_uint32GuardAndStore_fallback q s a layout hinvF
      change q.resolveCutWithScale s a layout = .ok (.emitGroup hd tl k) at hok
      change q.resolveCutWithScale s a layout ≠ q.resolveCut s a layout at hne
      rw [hfb] at hok hne
      cases s with
      | invoke fn args =>
        by_cases hst : fn = `T.st
        · subst hst
          by_cases hu : Uint32StoreCut.isUint32SignalSt q args = Bool.true
          · simp only [Cursor.resolveCutWithUint32GuardAndStore, hu, ↓reduceIte] at hok
            obtain ⟨_, _, _, _, _, _, _, _, _, _, _, heq⟩ := Cursor.resolveUint32St_emit hok
            cases heq
            exact ⟨rfl, Or.inl rfl⟩
          · have huF : Uint32StoreCut.isUint32SignalSt q args = Bool.false := by
              cases hc : Uint32StoreCut.isUint32SignalSt q args <;> simp_all
            simp only [Cursor.resolveCutWithUint32GuardAndStore, huF, Bool.false_eq_true, ↓reduceIte,
              Cursor.resolveCutWithUint32Guard] at hne
            exact absurd rfl hne
        · have heq : q.resolveCutWithUint32GuardAndStore (.invoke fn args) a layout =
              q.resolveCut (.invoke fn args) a layout := by
            rw [q.resolveCutWithUint32GuardAndStore_of_not_st _ a layout
              (fun _ h => by cases h; exact hst rfl)]
            rfl
          exact absurd heq hne
      | branch c yes no =>
        cases hg : Uint32GuardCut.uint32CastGuard? c with
        | none =>
          simp only [Cursor.resolveCutWithUint32GuardAndStore,
            Cursor.resolveCutWithUint32Guard, hg] at hne
          exact absurd rfl hne
        | some g =>
          simp only [Cursor.resolveCutWithUint32GuardAndStore,
            Cursor.resolveCutWithUint32Guard, hg] at hok
          obtain ⟨⟨_, rfl, rfl⟩, -, -⟩ :=
            Cursor.resolveUint32GuardCut_no_syncEdge hok .global
              ⟨.global 0, ⟨""⟩, 0⟩ (a, .fence .plain) (a, .fence .plain)
          exact ⟨rfl, Or.inl rfl⟩
      | whileLoop c body =>
        cases hg : Uint32GuardCut.uint32CastGuard? c with
        | none =>
          simp only [Cursor.resolveCutWithUint32GuardAndStore,
            Cursor.resolveCutWithUint32Guard, hg] at hne
          exact absurd rfl hne
        | some g =>
          simp only [Cursor.resolveCutWithUint32GuardAndStore,
            Cursor.resolveCutWithUint32Guard, hg] at hok
          obtain ⟨⟨_, rfl, rfl⟩, -, -⟩ :=
            Cursor.resolveUint32GuardCut_no_syncEdge hok .global
              ⟨.global 0, ⟨""⟩, 0⟩ (a, .fence .plain) (a, .fence .plain)
          exact ⟨rfl, Or.inl rfl⟩
      | _ =>
        exact absurd rfl hne
  scoped_on_override := by
    intro q s a layout n hne hs hok
    by_cases hinv : isLandedInvokeCut s = Bool.true
    · cases s with
      | invoke fn args =>
        by_cases h1 : fn = `T.put_block
        · subst h1; exact Cursor.resolvePutBlock_scoped hs hok
        · by_cases h2 : fn = `T.get_block
          · subst h2; exact Cursor.resolveGetBlock_scoped hs hok
          · by_cases h3 : fn = `T.get_warp
            · subst h3; exact Cursor.resolveGetWarp_scoped hs hok
            · by_cases h4 : fn = `T.fence_sys
              · subst h4; exact Cursor.resolveFenceSys_scoped hs hok
              · by_cases h5 : fn = `T.fence_gpu
                · subst h5; exact Cursor.resolveFenceSys_scoped hs hok
                · by_cases h6 : fn = `T.copy
                  · subst h6
                    have hp : PeerCopyCut.isPeerCopyArgs args = Bool.true := by
                      simpa [isLandedInvokeCut] using hinv
                    change q.resolveCutWithScale (.invoke `T.copy args) a layout = .ok n at hok
                    rw [resolveCutWithScale_peerCopy q a layout hp] at hok
                    exact Cursor.resolvePeerCopy_scoped hs hok
                  · by_cases h7 : fn = `T.atomic_add
                    · subst h7
                      change q.resolveCutWithScale (.invoke `T.atomic_add args) a layout = .ok n at hok
                      simp [Cursor.resolveCutWithScale, Cursor.resolveAtomicAddRefusal] at hok
                    · by_cases h8 : fn = `T.multimem_st
                      · subst h8; exact Cursor.resolveMultimemSt_scoped hs hok
                      · by_cases h9 : fn = `T.multimem_ld_reduce
                        · subst h9; cases hok
                        · simp [isLandedInvokeCut, h1, h2, h3, h4, h5, h6, h7, h8, h9] at hinv
      | assign lhs rhs =>
        cases rhs with
        | call fn args =>
          by_cases h7 : fn = `T.atomic_add
          · subst h7
            change q.resolveCutWithScale (.assign lhs (.call `T.atomic_add args)) a layout = .ok n at hok
            simp [Cursor.resolveCutWithScale, Cursor.resolveAtomicAddRefusal] at hok
          · simp [isLandedInvokeCut, h7] at hinv
        | _ => simp [isLandedInvokeCut] at hinv
      | _ => simp [isLandedInvokeCut] at hinv
    · have hinvF : isLandedInvokeCut s = Bool.false := by
        cases hc : isLandedInvokeCut s <;> simp_all
      have hfb := resolveCutWithScale_uint32GuardAndStore_fallback q s a layout hinvF
      change q.resolveCutWithScale s a layout = .ok n at hok
      change q.resolveCutWithScale s a layout ≠ q.resolveCut s a layout at hne
      rw [hfb] at hok hne
      cases s with
      | invoke fn args =>
        by_cases hst : fn = `T.st
        · subst hst
          by_cases hu : Uint32StoreCut.isUint32SignalSt q args = Bool.true
          · simp only [Cursor.resolveCutWithUint32GuardAndStore, hu, ↓reduceIte] at hok
            obtain ⟨_, _, _, _, _, _, _, _, _, _, _, rfl⟩ := Cursor.resolveUint32St_emit hok
            intro _ x hx
            cases hx
            exact hs
          · have huF : Uint32StoreCut.isUint32SignalSt q args = Bool.false := by
              cases hc : Uint32StoreCut.isUint32SignalSt q args <;> simp_all
            simp only [Cursor.resolveCutWithUint32GuardAndStore, huF, Bool.false_eq_true, ↓reduceIte,
              Cursor.resolveCutWithUint32Guard] at hne
            exact absurd rfl hne
        · have heq : q.resolveCutWithUint32GuardAndStore (.invoke fn args) a layout =
              q.resolveCut (.invoke fn args) a layout := by
            rw [q.resolveCutWithUint32GuardAndStore_of_not_st _ a layout
              (fun _ h => by cases h; exact hst rfl)]
            rfl
          exact absurd heq hne
      | branch c yes no =>
        cases hg : Uint32GuardCut.uint32CastGuard? c with
        | none =>
          simp only [Cursor.resolveCutWithUint32GuardAndStore,
            Cursor.resolveCutWithUint32Guard, hg] at hne
          exact absurd rfl hne
        | some g =>
          simp only [Cursor.resolveCutWithUint32GuardAndStore,
            Cursor.resolveCutWithUint32Guard, hg] at hok
          exact resolveUint32GuardCut_scoped hs hok
      | whileLoop c body =>
        cases hg : Uint32GuardCut.uint32CastGuard? c with
        | none =>
          simp only [Cursor.resolveCutWithUint32GuardAndStore,
            Cursor.resolveCutWithUint32Guard, hg] at hne
          exact absurd rfl hne
        | some g =>
          simp only [Cursor.resolveCutWithUint32GuardAndStore,
            Cursor.resolveCutWithUint32Guard, hg] at hok
          exact resolveUint32GuardCut_scoped hs hok
      | _ =>
        exact absurd rfl hne

/-! ### Local `T.copy` Libraries (`LocalNormalCopy`, `#3143`) & Exact Frozen Agreement -/

/-- Whether a statement is any `T.copy` invocation (local or peer). -/
def isCopyStmt : Statement → Bool
  | .invoke `T.copy _ => Bool.true
  | _ => Bool.false

/-- Concrete CTA-level local library for `UnifiedScaleLaunch`: replaces `T.copy` with
`LocalNormalCopy.localNormalCopyBuilder` (`#3143`) while preserving all other `Ops.libraryAt`
builders unchanged. -/
noncomputable abbrev scaleLibraryAt (ctx : Worker) : Ops.Library :=
  LocalNormalCopy.libraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding

/-- Concrete per-thread local library for `UnifiedScaleLaunch`: replaces `T.copy` with
`LocalNormalCopy.threadLocalNormalCopyBuilder` (`#3143`, Regime A `global -> global` /
`shared -> shared` partitioned copy and Regime B non-singleton `-> .local c t`, refusing
one-element `.local` / `T.alloc_var` with `LocalNormalCopy.threadLocalSingletonDstRefusal`) while
preserving all other `Ops.threadLibraryAt` builders unchanged. -/
noncomputable abbrev scaleThreadLibraryAt (ctx : Worker) (plan : Ops.FillPlan) : Ops.Library :=
  LocalNormalCopy.threadLibraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding plan

/-! ### Per-Cut Disjointness & Non-Fallback Exact Refusal Preservation for `LocalNormalCopy` (`#3143`) -/

/-- Non-peer `T.copy` (`PeerCopyCut.isPeerCopyArgs args = false`) is NEVER classified as a
communication cut by `Cursor.siteWithScale` and executes in the local segment via
`LocalNormalCopy`. -/
theorem siteWithScale_localCopy_false (signals : List Name) {args : List Argument}
    (h : PeerCopyCut.isPeerCopyArgs args = Bool.false) :
    Cursor.siteWithScale signals (.invoke `T.copy args) = Bool.false := by
  simp only [Cursor.siteWithScale, h, Bool.false_eq_true, ↓reduceIte]
  exact h

/-- Normalizing a local `T.copy` (plain or literal `-1` `src_pe`/`dst_pe`,
`LocalNormalCopy.isLocalNormalCopyArgs args = true`) strips `src_pe`/`dst_pe` so that
`PeerCopyCut` never intercepts it (`siteWithScale = false`). -/
theorem siteWithScale_normalizeLocalNormalCopy_local_false (signals : List Name)
    {args : List Argument} (h : LocalNormalCopy.isLocalNormalCopyArgs args = Bool.true) :
    Cursor.siteWithScale signals (LocalNormalCopy.normalizeLocalNormalCopyStmt (.invoke `T.copy args)) =
      Bool.false := by
  have hpe : PeerCopyCut.isPeerCopyArgs (LocalNormalCopy.stripLocalPeArgs args) = Bool.false :=
    LocalNormalCopy.hasPeKeyword_stripLocalPeArgs args
  simp only [LocalNormalCopy.normalizeLocalNormalCopyStmt, beq_self_eq_true, h, Bool.and_self,
    ↓reduceIte]
  exact siteWithScale_localCopy_false signals hpe

/-- A remote or symbolic peer `T.copy` (`hasPeKeyword = true`, `isLocalNormalCopyArgs = false`)
is left untouched by `LocalNormalCopy.normalizeLocalNormalCopyStmt` and remains a `PeerCopyCut`
communication site (`Cursor.siteWithScale = true`). -/
theorem normalizeLocalNormalCopyStmt_remote_siteWithScale_true (signals : List Name)
    {args : List Argument} (hhas : LocalNormalCopy.hasPeKeyword args = Bool.true)
    (hnot : LocalNormalCopy.isLocalNormalCopyArgs args = Bool.false) :
    LocalNormalCopy.normalizeLocalNormalCopyStmt (.invoke `T.copy args) = .invoke `T.copy args ∧
      Cursor.siteWithScale signals (.invoke `T.copy args) = Bool.true := by
  refine ⟨by simp [LocalNormalCopy.normalizeLocalNormalCopyStmt, hnot], ?_⟩
  exact Cursor.siteWithScale_peerCopy signals hhas

/-- Exact `T.copy` dispatch in `scaleLibraryAt` (CTA-level `LocalNormalCopy` builder). -/
theorem scaleLibraryAt_copy (ctx : Worker) :
    scaleLibraryAt ctx `T.copy =
      some (LocalNormalCopy.localNormalCopyBuilder ctx.mode ctx.rounding) := rfl

/-- Exact `T.copy` dispatch in `scaleThreadLibraryAt` (per-thread `LocalNormalCopy` builder). -/
theorem scaleThreadLibraryAt_copy (ctx : Worker) (plan : Ops.FillPlan) :
    scaleThreadLibraryAt ctx plan `T.copy =
      some (LocalNormalCopy.threadLocalNormalCopyBuilder plan ctx.mode ctx.rounding) := rfl

/-- Outside `T.copy`, `scaleLibraryAt` agrees identically with `Ops.libraryAt`. -/
theorem scaleLibraryAt_ne_copy (ctx : Worker) {n : Name} (hn : n ≠ `T.copy) :
    scaleLibraryAt ctx n = Ops.libraryAt ctx.mode ctx.support ctx.rounding n := by
  unfold scaleLibraryAt LocalNormalCopy.libraryWithLocalNormalCopy
  split
  · exact absurd rfl hn
  · rfl

/-- Outside `T.copy`, `scaleThreadLibraryAt` agrees identically with `Ops.threadLibraryAt`. -/
theorem scaleThreadLibraryAt_ne_copy (ctx : Worker) (plan : Ops.FillPlan) {n : Name}
    (hn : n ≠ `T.copy) :
    scaleThreadLibraryAt ctx plan n =
      Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan n := by
  unfold scaleThreadLibraryAt LocalNormalCopy.threadLibraryWithLocalNormalCopy
  split
  · exact absurd rfl hn
  · rfl

/-- Per-cut non-fallback refusal preservation (`LocalNormalCopy`, `#3143`): any remote or symbolic
`src_pe`/`dst_pe` passed to `scaleLibraryAt` or `scaleThreadLibraryAt` is refused fail-closed with
`LocalNormalCopy.remotePeRefusal` (mutually disjoint from `PeerCopyCut`). -/
theorem scaleLibraryAt_remote_pe_refused (ctx : Worker) (plan : Ops.FillPlan)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall} {k : Name} {v : Value}
    (hm : (k, some v) ∈ c.operands) (hk : k = `src_pe ∨ k = `dst_pe)
    (hlit : LocalNormalCopy.isLiteralNegOne v = Bool.false) :
    (scaleLibraryAt ctx `T.copy).map (fun b => b agent names c) =
      some (.error LocalNormalCopy.remotePeRefusal) ∧
    (scaleThreadLibraryAt ctx plan `T.copy).map (fun b => b agent names c) =
      some (.error LocalNormalCopy.remotePeRefusal) := by
  refine ⟨?_, ?_⟩
  · simp [scaleLibraryAt_copy, LocalNormalCopy.localNormalCopyBuilder_remote_pe_refused _ _ _ _ hm hk hlit]
  · simp [scaleThreadLibraryAt_copy, LocalNormalCopy.threadLocalNormalCopyBuilder_remote_pe_refused _ _ _ _ _ hm hk hlit]

/-- Per-cut non-fallback refusal preservation (`LocalNormalCopy`, `#3143`, `local.var` /
`T.alloc_var` refused): any one-element `.local` destination (`(Expr.squeeze dst.extents).isEmpty`)
is refused fail-closed through `scaleThreadLibraryAt` with
`LocalNormalCopy.threadLocalSingletonDstRefusal` (never falling back to `Ops.threadLibraryAt`). -/
theorem scaleThreadLibraryAt_local_singleton_refused (ctx : Worker) (plan : Ops.FillPlan)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : LocalNormalCopy.validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {cta : Cta} {t : Nat}
    (hsrc : Ops.copySide ctx.mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide ctx.mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : (src.base.space matches .fragment _ | .barrier _ | .tmem _) = Bool.false)
    (hd : dst.base.space = .local cta t)
    (hsq : (Expr.squeeze dst.extents).isEmpty = Bool.true) :
    (scaleThreadLibraryAt ctx plan `T.copy).map (fun b => b agent names c) =
      some (.error LocalNormalCopy.threadLocalSingletonDstRefusal) := by
  simp [scaleThreadLibraryAt_copy,
    LocalNormalCopy.threadLocalNormalCopyBuilder_local_singleton_refused plan ctx.mode ctx.rounding
      agent names hv hsrc hdst hs hd hsq]

/-- Per-cut non-fallback refusal preservation (`LocalNormalCopy`, `#3143`): CTA `global <-> shared`
copies are refused fail-closed through `scaleLibraryAt` with
`LocalNormalCopy.ctaLocalNormalCopyRefusal` (narrower than `Ops.libraryAt` / A5, never falling
back). -/
theorem scaleLibraryAt_cta_crossSpace_refused (ctx : Worker)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : LocalNormalCopy.validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region}
    (hsrc : Ops.copySide ctx.mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide ctx.mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hcross : (∃ r cta, src.base.space = .global r ∧ dst.base.space = .shared cta) ∨
      (∃ cta r, src.base.space = .shared cta ∧ dst.base.space = .global r)) :
    (scaleLibraryAt ctx `T.copy).map (fun b => b agent names c) =
      some (.error LocalNormalCopy.ctaLocalNormalCopyRefusal) := by
  rcases hcross with ⟨r, cta, hs, hd⟩ | ⟨cta, r, hs, hd⟩
  · simp [scaleLibraryAt_copy,
      LocalNormalCopy.localNormalCopyBuilder_global_shared_refused ctx.mode ctx.rounding agent names
        hv hsrc hdst hs hd]
  · simp [scaleLibraryAt_copy,
      LocalNormalCopy.localNormalCopyBuilder_shared_global_refused ctx.mode ctx.rounding agent names
        hv hsrc hdst hs hd]

/-- Per-cut non-fallback refusal preservation (`LocalNormalCopy`, `#3143`): per-thread
`global <-> shared` copies are refused fail-closed through `scaleThreadLibraryAt` with
`Ops.threadCopyRefusal`. -/
theorem scaleThreadLibraryAt_crossSpace_refused (ctx : Worker) (plan : Ops.FillPlan)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : LocalNormalCopy.validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region}
    (hsrc : Ops.copySide ctx.mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide ctx.mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hcross : (∃ r cta, src.base.space = .global r ∧ dst.base.space = .shared cta) ∨
      (∃ cta r, src.base.space = .shared cta ∧ dst.base.space = .global r)) :
    (scaleThreadLibraryAt ctx plan `T.copy).map (fun b => b agent names c) =
      some (.error Ops.threadCopyRefusal) := by
  rcases hcross with ⟨r, cta, hs, hd⟩ | ⟨cta, r, hs, hd⟩
  · simp [scaleThreadLibraryAt_copy,
      LocalNormalCopy.threadLocalNormalCopyBuilder_global_shared_refused plan ctx.mode ctx.rounding
        agent names hv hsrc hdst hs hd]
  · simp [scaleThreadLibraryAt_copy,
      LocalNormalCopy.threadLocalNormalCopyBuilder_shared_global_refused plan ctx.mode ctx.rounding
        agent names hv hsrc hdst hs hd]

/-- Statement contains none of the landed extension cuts (including `T.atomic_add`
statement and assignment forms), explicit `uint32 -> int32` cast guards, `T.st` invocations,
or `T.copy` invocations. -/
def noScaleExtAtom (s : Statement) : Prop :=
  isLandedInvokeCut s = Bool.false ∧
  Uint32GuardCut.hasUint32Guard s = Bool.false ∧
  Uint32StoreCut.hasSt s = Bool.false ∧
  isCopyStmt s = Bool.false

/-- Statement list contains none of the landed extension cuts (including `T.atomic_add`
statement and assignment forms), explicit `uint32 -> int32` cast guards, `T.st` invocations,
or `T.copy` invocations at any AST depth. -/
abbrev noScaleExtList (ss : List Statement) : Prop := allStmtsL noScaleExtAtom ss

private theorem siteWithScale_eq_site_of_noScaleExt (signals : List Name) {s : Statement}
    (h : noScaleExtAtom s) : Cursor.siteWithScale signals s = Cursor.site signals s := by
  have hinv := h.1
  cases s with
  | invoke fn args =>
    by_cases h1 : fn = `T.put_block
    · subst h1; simp [isLandedInvokeCut] at hinv
    · by_cases h2 : fn = `T.get_block
      · subst h2; simp [isLandedInvokeCut] at hinv
      · by_cases h3 : fn = `T.get_warp
        · subst h3; simp [isLandedInvokeCut] at hinv
        · by_cases h4 : fn = `T.fence_sys
          · subst h4; simp [isLandedInvokeCut] at hinv
          · by_cases h5 : fn = `T.fence_gpu
            · subst h5; simp [isLandedInvokeCut] at hinv
            · by_cases h6 : fn = `T.copy
              · subst h6
                have hp : PeerCopyCut.isPeerCopyArgs args = Bool.false := by
                  simpa [isLandedInvokeCut] using hinv
                simp [Cursor.siteWithScale, hp]
              · by_cases h7 : fn = `T.multimem_st
                · subst h7; simp [isLandedInvokeCut] at hinv
                · by_cases h8 : fn = `T.multimem_ld_reduce
                  · subst h8; simp [isLandedInvokeCut] at hinv
                  · unfold Cursor.siteWithScale; simp [h1, h2, h3, h4, h5, h6, h7, h8]
  | assign lhs rhs =>
    cases rhs with
    | call fn args =>
      by_cases h7 : fn = `T.atomic_add
      · subst h7; simp [isLandedInvokeCut] at hinv
      · unfold Cursor.siteWithScale; simp [h7]
    | _ => rfl
  | _ => rfl

/-! ### Concrete `Scale` Instantiations (`*WithScale`) -/

/-- `Cursor.cutAfterWithTable` instantiated with `landedScaleTable`. -/
noncomputable abbrev cutAfterWithScale (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :=
  p.cutAfterWithTable landedScaleTable ctx layout f

/-- `Cursor.programWithTable` instantiated with `landedScaleTable` and defaulting to
`scaleLibraryAt ctx` (`LocalNormalCopy.libraryWithLocalNormalCopy`, `#3143`). -/
noncomputable abbrev cursorProgramWithScale (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := scaleLibraryAt ctx) :=
  Cursor.programWithTable landedScaleTable ctx layout lib

/-- `Nested.walkWithTable` instantiated with `landedScaleTable` and defaulting to
`scaleLibraryAt ctx` (`LocalNormalCopy.libraryWithLocalNormalCopy`, `#3143`). -/
noncomputable abbrev nestedWalkWithScale (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := scaleLibraryAt ctx) :=
  Nested.walkWithTable landedScaleTable ctx layout p lib

/-- `Nested.programWithTable` instantiated with `landedScaleTable` and defaulting to
`scaleLibraryAt ctx` (`LocalNormalCopy.libraryWithLocalNormalCopy`, `#3143`). -/
noncomputable abbrev nestedProgramWithScale (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := scaleLibraryAt ctx) :=
  Nested.programWithTable landedScaleTable ctx layout lib

/-- `Unroll.programWithTable` instantiated with `landedScaleTable` and defaulting to
`scaleLibraryAt ctx` (`LocalNormalCopy.libraryWithLocalNormalCopy`, `#3143`). -/
noncomputable abbrev unrollProgramWithScale (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := scaleLibraryAt ctx) :=
  Unroll.programWithTable landedScaleTable ctx layout lib

/-- Per-thread TileScale launch instantiated with `landedScaleTable`,
`LocalNormalCopy.normalizeLocalNormalCopyBody` (stripping only literal `-1` `src_pe`/`dst_pe`
while leaving remote peer `T.copy` untouched for `PeerCopyCut`), and `scaleThreadLibraryAt`
(`LocalNormalCopy.threadLibraryWithLocalNormalCopy`, `#3143`). -/
noncomputable abbrev threadLaunchAtWithScale (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :=
  Nested.threadLaunchAtLibWithTable landedScaleTable env σ threads
    (LocalNormalCopy.normalizeLocalNormalCopyBody body) signals floats
    (fun a => scaleThreadLibraryAt a.worker plan)

/-- `CastRewrite`-composed unified launch instantiated with `landedScaleTable` and
`LocalNormalCopy` (`#3143`). Handles all 11 landed cuts on `fork/main` (`728c3356c`):
`T.put_block`, `T.get_block`, `T.get_warp`, `T.fence_sys`/`T.fence_gpu`, peer-keyword `T.copy`,
local normal `T.copy` (Regime A `global -> global` / `shared -> shared` and Regime B non-singleton
`-> .local c t`, plain or literal `-1` PE), `T.multimem_st` (and fail-closed
`T.multimem_ld_reduce`), global `uint32` signal `T.st` (`Uint32StoreCut`),
`T.cast(..., "int32")` / `T.cast(..., "int64")`, explicit `uint32 -> int32` cast guards, and all
frozen `Cursor` operations through a single launch entry point. -/
noncomputable def rewrittenLaunchAtWithScale (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (outer : List Name) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  match Nested.launchBody outer (CastRewrite.rewriteCastL body) with
  | .ok (allocs, code) =>
    threadLaunchAtWithScale plan env σ (Nested.withAllocs allocs threads) code signals floats
  | .error e =>
    { threadLaunchAtWithScale plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

/-- On cast-free bodies, `rewrittenLaunchAtWithScale` skips `CastRewrite`
identically. -/
theorem rewrittenLaunchAtWithScale_of_not_hasCast {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (h : CastRewrite.hasCastL body = Bool.false) :
    rewrittenLaunchAtWithScale plan env σ threads outer body signals floats =
      match Nested.launchBody outer body with
      | .ok (allocs, code) =>
        threadLaunchAtWithScale plan env σ (Nested.withAllocs allocs threads) code signals floats
      | .error e =>
        { threadLaunchAtWithScale plan env σ threads [] signals floats with
          start := fun actor => (threads actor).map fun _ => .error e } := by
  simp only [rewrittenLaunchAtWithScale, CastRewrite.rewriteCastL_of_not_hasCast body h]

private theorem contractFor_scaleLibraryAt (ctx : Worker) (hm : ctx.mode = .tileScale)
    (n : Name) (args : List Argument) (f : Expr.Frame)
    (hn : isCopyStmt (.invoke n args) = Bool.false) :
    contractFor ctx.toContext f (.invoke n args) ctx.agent (scaleLibraryAt ctx) =
      contractFor ctx.toContext f (.invoke n args) ctx.agent
        (Ops.libraryAt ctx.mode ctx.support ctx.rounding) := by
  have hne : n ≠ `T.copy := by
    intro h; subst h; simp [isCopyStmt] at hn
  unfold contractFor
  cases hc : (Statement.invoke n args).tileOpAt ctx.mode with
  | error e => rfl
  | ok call =>
    have he : call.contract = n := tileOpAt_tileScale_contract (hm ▸ hc)
    simp only [bind, Except.bind, he, scaleLibraryAt_ne_copy ctx hne]

private theorem anyNested_isCopyStmt_false_of_noScaleExtS {s : Statement}
    (h : allStmtsS noScaleExtAtom s) : Macro.anyNested isCopyStmt s = Bool.false := by
  have aux : ∀ s, allStmtsS noScaleExtAtom s → Macro.anyNested isCopyStmt s = Bool.false := by
    intro s
    induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
    | _ m ih =>
    intro hs
    have hL : ∀ l : List Statement, sizeOf l < m → allStmtsL noScaleExtAtom l →
        Macro.anyNestedList isCopyStmt l = Bool.false := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons x xs ihl =>
        intro hsz hxs
        have hxlt : sizeOf x < m := by
          simp only [List.cons.sizeOf_spec] at hsz; omega
        have hxslt : sizeOf xs < m := by
          simp only [List.cons.sizeOf_spec] at hsz; omega
        simp only [Macro.anyNestedList, ih _ hxlt x rfl hxs.1, ihl hxslt hxs.2, Bool.or_self]
    cases s
    case branch c yes no =>
      have hy : sizeOf yes < m := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
      have hno : sizeOf no < m := by subst hn; simp only [Statement.branch.sizeOf_spec]; omega
      simp only [Macro.anyNested, hs.1.2.2.2, hL yes hy hs.2.1, hL no hno hs.2.2, Bool.or_self]
    case loop bs it args body =>
      have hb : sizeOf body < m := by subst hn; simp only [Statement.loop.sizeOf_spec]; omega
      simp only [Macro.anyNested, hs.1.2.2.2, hL body hb hs.2, Bool.or_self]
    case whileLoop c body =>
      have hb : sizeOf body < m := by subst hn; simp only [Statement.whileLoop.sizeOf_spec]; omega
      simp only [Macro.anyNested, hs.1.2.2.2, hL body hb hs.2, Bool.or_self]
    case role n body =>
      have hb : sizeOf body < m := by subst hn; simp only [Statement.role.sizeOf_spec]; omega
      simp only [Macro.anyNested, hs.1.2.2.2, hL body hb hs.2, Bool.or_self]
    case kernel g bs body =>
      have hb : sizeOf body < m := by subst hn; simp only [Statement.kernel.sizeOf_spec]; omega
      simp only [Macro.anyNested, hs.1.2.2.2, hL body hb hs.2, Bool.or_self]
    all_goals
      simp only [Macro.anyNested, hs.2.2.2]
  exact aux s h

private theorem anyNestedList_isCopyStmt_false_of_noScaleExt {ss : List Statement}
    (h : noScaleExtList ss) : Macro.anyNestedList isCopyStmt ss = Bool.false := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    simp only [Macro.anyNestedList, anyNested_isCopyStmt_false_of_noScaleExtS h.1, ih h.2,
      Bool.or_self]

private theorem nestedWalkL_lib_congr (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) {lib₁ lib₂ : Ops.Library}
    (bad : Statement → Bool)
    (h : ∀ n args f, bad (.invoke n args) = Bool.false →
      contractFor ctx.toContext f (.invoke n args) ctx.agent lib₁ =
        contractFor ctx.toContext f (.invoke n args) ctx.agent lib₂) :
    ∀ l after K, Macro.anyNestedList bad l = Bool.false →
      Nested.walkL ctx signals chk l after K lib₁ =
        Nested.walkL ctx signals chk l after K lib₂ := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl
  cases l with
  | nil => rfl
  | cons s ss =>
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hl
    have hss : Nested.walkL ctx signals chk ss after K lib₁ =
        Nested.walkL ctx signals chk ss after K lib₂ :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hl.2
    show Nested.walkS ctx signals chk s (ss ++ after)
        (Nested.walkL ctx signals chk ss after K lib₁) lib₁ =
      Nested.walkS ctx signals chk s (ss ++ after)
        (Nested.walkL ctx signals chk ss after K lib₂) lib₂
    rw [hss]
    cases s
    case branch c yes no =>
      have hbr := hl.1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at hbr
      have hy : Nested.walkL ctx signals chk yes (ss ++ after)
          (Nested.walkL ctx signals chk ss after K lib₂) lib₁ =
        Nested.walkL ctx signals chk yes (ss ++ after)
          (Nested.walkL ctx signals chk ss after K lib₂) lib₂ :=
        ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
          yes rfl _ _ hbr.1.2
      have hno : Nested.walkL ctx signals chk no (ss ++ after)
          (Nested.walkL ctx signals chk ss after K lib₂) lib₁ =
        Nested.walkL ctx signals chk no (ss ++ after)
          (Nested.walkL ctx signals chk ss after K lib₂) lib₂ :=
        ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
          no rfl _ _ hbr.2
      simp only [Nested.walkS]
      split
      · rfl
      · split
        · congr 1; funext v
          cases v with
          | boolean b => cases b <;> simp [hy, hno]
          | _ => rfl
        · rw [stmtFx_lib_congr ctx bad h _ hl.1]
    all_goals
      simp only [Nested.walkS, Nested.plain]
      split
      · rfl
      · split
        · rfl
        · rw [stmtFx_lib_congr ctx bad h _ hl.1]

private theorem nestedProgram_lib_congr (ctx : Worker) {lib₁ lib₂ : Ops.Library}
    (bad : Statement → Bool)
    (h : ∀ n args f, bad (.invoke n args) = Bool.false →
      contractFor ctx.toContext f (.invoke n args) ctx.agent lib₁ =
        contractFor ctx.toContext f (.invoke n args) ctx.agent lib₂)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (hp : Macro.anyNestedList bad p.todo = Bool.false) :
    (Nested.program ctx layout lib₁).segment (.ok p) =
      (Nested.program ctx layout lib₂).segment (.ok p) ∧
    ∀ σ, (Nested.program ctx layout lib₁).next (.ok p) σ =
      (Nested.program ctx layout lib₂).next (.ok p) σ := by
  have hw : Nested.walk ctx layout p lib₁ = Nested.walk ctx layout p lib₂ := by
    unfold Nested.walk
    split
    · rw [nestedWalkL_lib_congr ctx p.signals (Nested.check ctx layout p) bad h p.todo [] _ hp]
    · have he := Cursor.effect_lib_congr ctx bad h p hp
      simp only [Nested.flat, Cursor.checkedEffect, he]
  refine ⟨?_, fun σ => ?_⟩
  · show (Nested.walk ctx layout p lib₁).fx.segment ctx (p.frame (.single default)) =
      (Nested.walk ctx layout p lib₂).fx.segment ctx (p.frame (.single default))
    rw [hw]
  · show ((Nested.walk ctx layout p lib₁).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish =
      ((Nested.walk ctx layout p lib₂).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
    rw [hw]

/-- Exact frozen agreement (`Cursor`, parametric in `lib`) for `landedScaleTable`. -/
theorem cursorProgramWithScale_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : noScaleExtList p.todo) :
    (cursorProgramWithScale ctx layout lib).segment (.ok p) =
      (Cursor.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (cursorProgramWithScale ctx layout lib).next (.ok p) σ =
      (Cursor.program ctx layout lib).next (.ok p) σ :=
  Cursor.programWithTable_eq_program landedScaleTable
    (fun sigs _ h => siteWithScale_eq_site_of_noScaleExt sigs h)
    (fun q s a layout h => resolveCutWithScale_frozen_fallback q s a layout h.1 h.2.1 h.2.2.1)
    ctx layout lib hp

/-- Exact frozen agreement (`Cursor`, default `scaleLibraryAt` vs frozen `Ops.libraryAt`)
for TileScale workers on `T.copy`-free and extension-free cursors. -/
theorem cursorProgramWithScale_default_eq_program (ctx : Worker) (hm : ctx.mode = .tileScale)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (hp : noScaleExtList p.todo) :
    (cursorProgramWithScale ctx layout).segment (.ok p) =
      (Cursor.program ctx layout).segment (.ok p) ∧
    ∀ σ, (cursorProgramWithScale ctx layout).next (.ok p) σ =
      (Cursor.program ctx layout).next (.ok p) σ := by
  have h1 := cursorProgramWithScale_eq_program ctx layout (scaleLibraryAt ctx) hp
  have h2 := Cursor.program_lib_congr ctx isCopyStmt (contractFor_scaleLibraryAt ctx hm)
    layout (.ok p) (fun _ h => by cases h; exact anyNestedList_isCopyStmt_false_of_noScaleExt hp)
  exact ⟨h1.1.trans h2.1, fun σ => (h1.2 σ).trans (h2.2 σ)⟩

/-- Exact frozen agreement (`Nested`, parametric in `lib`) for `landedScaleTable`. -/
theorem nestedProgramWithScale_eq_program (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding)
    {p : Cursor} (hp : noScaleExtList p.todo) :
    (nestedProgramWithScale ctx layout lib).segment (.ok p) =
      (Nested.program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (nestedProgramWithScale ctx layout lib).next (.ok p) σ =
      (Nested.program ctx layout lib).next (.ok p) σ :=
  Nested.programWithTable_eq_program landedScaleTable
    (fun sigs _ h => siteWithScale_eq_site_of_noScaleExt sigs h)
    (fun q s a layout h => resolveCutWithScale_frozen_fallback q s a layout h.1 h.2.1 h.2.2.1)
    (fun _ h => h.2.1)
    ctx layout lib hp

/-- Exact frozen agreement (`Nested`, default `scaleLibraryAt` vs frozen `Ops.libraryAt`)
for TileScale workers on `T.copy`-free and extension-free cursors. -/
theorem nestedProgramWithScale_default_eq_program (ctx : Worker) (hm : ctx.mode = .tileScale)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} (hp : noScaleExtList p.todo) :
    (nestedProgramWithScale ctx layout).segment (.ok p) =
      (Nested.program ctx layout).segment (.ok p) ∧
    ∀ σ, (nestedProgramWithScale ctx layout).next (.ok p) σ =
      (Nested.program ctx layout).next (.ok p) σ := by
  have h1 := nestedProgramWithScale_eq_program ctx layout (scaleLibraryAt ctx) hp
  have h2 := nestedProgram_lib_congr ctx isCopyStmt (contractFor_scaleLibraryAt ctx hm)
    layout (anyNestedList_isCopyStmt_false_of_noScaleExt hp)
  exact ⟨h1.1.trans h2.1, fun σ => (h1.2 σ).trans (h2.2 σ)⟩

/-- Footprint soundness of `cursorProgramWithScale`. -/
theorem cursorProgramWithScale_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((cursorProgramWithScale ctx layout).segment pc).FootprintSound :=
  Cursor.programWithTable_sound_lib landedScaleTable
    (LocalNormalCopy.contractsSoundAt_libraryWithLocalNormalCopy ctx) ha layout pc hs

/-- Footprint soundness of `nestedProgramWithScale`. -/
theorem nestedProgramWithScale_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((nestedProgramWithScale ctx layout).segment pc).FootprintSound :=
  Nested.programWithTable_sound_lib landedScaleTable
    (LocalNormalCopy.contractsSoundAt_libraryWithLocalNormalCopy ctx) ha layout pc hs

/-- Footprint soundness of `unrollProgramWithScale`. -/
theorem unrollProgramWithScale_sound {ctx : Worker} (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((unrollProgramWithScale ctx layout).segment pc).FootprintSound :=
  Unroll.programWithTable_sound_lib landedScaleTable
    (LocalNormalCopy.contractsSoundAt_libraryWithLocalNormalCopy ctx) ha layout pc hs

/-- Footprint soundness for every actor of `threadLaunchAtWithScale`. -/
theorem threadLaunchAtWithScale_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithScale plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  Nested.threadLaunchAtLibWithTable_footprints landedScaleTable actor pc
    (fun a _ => LocalNormalCopy.contractsSoundAt_threadLibraryWithLocalNormalCopy a.worker plan) hs

/-- Footprint soundness for every actor of `rewrittenLaunchAtWithScale`. -/
theorem rewrittenLaunchAtWithScale_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAtWithScale plan env σ threads outer body signals floats).program
      actor).segment pc).FootprintSound := by
  unfold rewrittenLaunchAtWithScale
  cases hb : Nested.launchBody outer (CastRewrite.rewriteCastL body) with
  | error e =>
    exact threadLaunchAtWithScale_footprints (plan := plan) (env := env) (σ := σ)
      (body := []) (signals := signals) (floats := floats) actor pc hs
  | ok ac =>
    obtain ⟨allocs, code⟩ := ac
    refine threadLaunchAtWithScale_footprints (plan := plan) (env := env) (σ := σ)
      (body := code) (signals := signals) (floats := floats) actor pc fun a' p ha' hp => ?_
    cases allocs with
    | none => exact hs a' p ha' hp
    | some l =>
      simp only [Nested.withAllocs, Option.map_eq_some_iff] at ha'
      obtain ⟨a, ha, rfl⟩ := ha'
      have hag : (Nested.entry (some l) a).threadAgent = a.threadAgent :=
        Nested.entry_agent (some l) a
      simpa only [Nested.entry, hag] using hs a p ha hp

end UnifiedScaleLaunch
end VeriTile.TileLang.Scale
