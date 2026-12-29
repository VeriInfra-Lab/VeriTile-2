import VeriTile.TileLang.Scale.WriteFootprint
import VeriTile.TileLang.Scale.UniformCells

/-! UNSIGNED (#3019, #2804, DL-135 (1) step half). Every machine step of a launch whose program is
`Nested.threadLaunchAt` / `Nested.threadLaunchAtCells` preserves `ScopedCursorsW` (both ready
cursors and `.ok` continuations of waiting cursors remain `Expr.Scoped` to their thread agent).

This proves the named premise `DL135StepScoped` consumed by the K22 simulation (`#2597`/`#2833`),
with zero modifications to any existing or frozen definition:

- `home_true_iff_scoped`: `Expr.Home (fun _ => Bool.true) a names ↔ Expr.Scoped a names`.
- `Cursor.resolveCut_regionsIn`, `Cursor.cutAfter_regionsIn`, `Unroll.cutIn_regionsIn`: every cut
  arm of `Cursor.resolveCut` (including `T.atom_add` and `T.put_warp` / vectorized `T.put_warp`,
  extending `WriteFootprint.resolveCut_names`) and `Unroll.cutIn` binds a buffer only where the
  pre-cut frame did (`RegionsIn`).
- `Unroll.program_next_scoped`: combining `Unroll.walk_keeps` (at `symm := fun _ => Bool.true`)
  with `Unroll.cutIn_regionsIn` shows every `.ok` continuation returned by
  `(Unroll.program ctx layout lib).next (.ok p) σ` is `Expr.Scoped ctx.agent`.
- `Nested.threadLaunchAt_step_scoped`, `Nested.dl135StepScoped`, `Nested.dl135StepScoped_run`:
  every `Dist.step` (segment, fire, or deliver) and every `Dist.Run` preserves `ScopedCursorsW`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-! ## 1. Equivalence between `Expr.Home (fun _ => Bool.true)` and `Expr.Scoped` -/

theorem accessibleAt_true_iff_visible (a : Agent) (p : Addr) :
    AccessibleAt (fun _ => Bool.true) a p ↔ ViewName.Visible a p := by
  rw [ViewName.visible_iff_accessible]
  unfold AccessibleAt
  cases p.space <;> simp

theorem home_true_iff_scoped (a : Agent) (names : List (Name × Expr.Scalar)) :
    Expr.Home (fun _ => Bool.true) a names ↔ Expr.Scoped a names := by
  constructor
  · intro h n r hm
    exact (accessibleAt_true_iff_visible a r.base).1 (h n r hm)
  · intro h n r hm
    exact (accessibleAt_true_iff_visible a r.base).2 (h n r hm)

namespace RegionsIn

theorem toScoped {a : Agent} {names names' : List (Name × Expr.Scalar)}
    (h : RegionsIn names names') (hs : Expr.Scoped a names) : Expr.Scoped a names' :=
  fun n r hm => hs n r (h n r hm)

end RegionsIn

/-! ## 2. Unconditional `RegionsIn` through every `Cursor.resolveCut` arm -/

namespace Cursor

theorem conts_mono {P P' : Cursor → Prop} {n : Next (Except String Cursor)}
    (h : ∀ q, P q → P' q) (hc : Conts P n) : Conts P' n := by
  cases n with
  | finish => trivial
  | emitGroup _ _ _ => exact fun vs q hq => h q (hc vs q hq)

private theorem bind_ok {α β : Type} {x : Except String α} {f : α → Except String β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error _ => cases h
  | ok a => exact ⟨a, rfl, h⟩

open private result from VeriTile.TileLang.Scale.CursorEvent in
private theorem conts_of_atomAdd {a : Agent} {p : Addr} {scope sem : String} {delta : BitVec 32}
    {k : BitVec 32 → Except String Cursor} {n : Next (Except String Cursor)}
    {P : Cursor → Prop} (h : CursorEvent.atomAdd a p scope sem delta k = some n)
    (hk : ∀ old q', k old = .ok q' → P q') : Conts P n := by
  unfold CursorEvent.atomAdd at h
  split at h
  · dsimp only [Pure.pure] at h
    cases h
    intro vs q' hq
    cases vs with
    | nil => simp [result] at hq
    | cons x xs =>
      cases xs with
      | cons _ _ => simp [result] at hq
      | nil =>
        cases x with
        | none => simp [result] at hq
        | some c =>
          simp only [result] at hq
          cases hread : c.readAs .nat with
          | none => rw [hread] at hq; cases hq
          | some m =>
            rw [hread] at hq
            dsimp only [Bind.bind, Except.bind] at hq
            split at hq
            · exact hk _ _ hq
            · cases hq
  · cases h

open private assign from VeriTile.TileLang.DSL.Expr in
private theorem step_assign_int_regionsIn {f f' : Expr.Frame} {n : Name} {z : Nat}
    (h : Expr.step f (.assign (.variable n) (.integer z)) = .ok f') :
    RegionsIn f.names f'.names := by
  unfold Expr.step at h
  simp only [Expr.eval, Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  by_cases hz : z < 2 ^ 31
  · simp only [hz, ↓reduceIte] at h
    unfold assign at h
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    split at h
    · cases h
    · cases hlu : f.names.lookup n with
      | none =>
        rw [hlu] at h
        cases h
        exact RegionsIn.cons_integer n (Int.ofNat z)
      | some old =>
        rw [hlu] at h
        cases old with
        | integer _ =>
          cases h
          exact RegionsIn.cons_integer n (Int.ofNat z)
        | _ => cases h
  · simp only [hz, ↓reduceIte] at h
    cases h

private theorem atomCut_regionsIn {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {scope sem : String} {delta : BitVec 32} {n : Next (Except String Cursor)}
    (h : q.atomCut s a p scope sem delta = some n) :
    Conts (fun q' => RegionsIn q.names q'.names) n := by
  unfold atomCut at h
  split at h
  · exact conts_of_atomAdd h fun _ q' hq => by cases hq; exact RegionsIn.refl _
  · exact conts_of_atomAdd h fun old q' hq => by
      dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at hq
      by_cases hlt : old.toNat < 2 ^ 31
      · simp only [hlt, ↓reduceIte] at hq
        obtain ⟨f', hf', hret⟩ := bind_ok hq
        cases hret
        exact step_assign_int_regionsIn hf'
      · simp only [hlt, ↓reduceIte] at hq
        cases hq
  · cases h

private theorem resolveAtom_tail {q : Cursor} {s : Statement} {a : Agent} {r : Expr.Region}
    {value : Value} {scope sem : String} {n : Next (Except String Cursor)}
    (h0 : (do
      unless (Params.valueNames value).isEmpty do throw "expected a scalar atom_add value"
      let .integer delta ← Expr.eval (q.frame (.single default)) value
        | throw "expected an integer atom_add value"
      if let .assign (.unpack _) _ := s then throw "atom_add cannot unpack its result"
      let word := BitVec.ofInt 32 delta
      if let .assign (.index nm cs) _ := s then
        let .thread c _ t := a | throw "atomic result needs a thread"
        unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do throw "expected scalar result indices"
        let some (.region dst) := q.names.lookup nm | throw "unbound atomic result buffer"
        let slot ← dst.select (← Expr.subscripts (q.frame (.single default)) cs)
        unless slot.axes.isEmpty && slot.dtype == VeriTile.Triton.TileDType.nat &&
            slot.base.space == Space.local c t do
          throw "expected a thread-private uint32 result cell"
        let some cut := CursorEvent.atomAdd a r.base scope sem word (fun old =>
            .ok {q with pending := some ⟨slot.base, old⟩})
          | throw "unsupported atom_add order or scope"
        return cut
      let some cut := q.atomCut s a r.base scope sem word
        | throw "unsupported atom_add order, scope or destination"
      return cut) = .ok n) :
    Conts (fun q' => RegionsIn q.names q'.names) n := by
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h0
  split at h0; swap; · cases h0
  obtain ⟨val, -, h0⟩ := bind_ok h0
  cases val with
  | integer delta =>
    dsimp only at h0
    split at h0; · cases h0
    split at h0
    · split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      split at h0; swap; · cases h0
      obtain ⟨subs, -, h0⟩ := bind_ok h0
      obtain ⟨slot, -, h0⟩ := bind_ok h0
      split at h0; swap; · cases h0
      split at h0
      · rename_i cut hcut
        cases h0
        exact conts_of_atomAdd hcut fun _ q' hq => by cases hq; exact RegionsIn.refl _
      · cases h0
    · split at h0
      · rename_i cut hcut
        cases h0
        exact atomCut_regionsIn hcut
      · cases h0
  | _ => cases h0

open private resolveAtom from VeriTile.TileLang.Scale.Cursor in
theorem resolveAtom_regionsIn {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (h : resolveAtom q s a args layout = .ok n) :
    Conts (fun q' => RegionsIn q.names q'.names) n := by
  unfold resolveAtom at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  obtain ⟨r, -, h⟩ := bind_ok h
  split at h; · cases h
  split at h
  · split at h
    · exact resolveAtom_tail h
    · cases h
  · split at h
    · exact resolveAtom_tail h
    · cases h

private theorem toScalar_ne_region {c : VeriTile.Triton.MemCell} {v : Expr.Scalar}
    (h : PutCut.toScalar c = some v) (r : Expr.Region) : v ≠ .region r := by
  obtain ⟨d, x⟩ := c
  cases d <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at h <;>
    subst h <;> intro hr <;> cases hr

private theorem clear_regionsIn (names : List (Name × Expr.Scalar)) :
    RegionsIn names (PutCut.clear names) := by
  intro n r hm
  exact (List.mem_filter.1 hm).1

private theorem bind_regionsIn {names : List (Name × Expr.Scalar)} {k : Nat}
    {v : Option Expr.Scalar} (hv : ∀ r, v ≠ some (.region r)) :
    RegionsIn names (PutCut.bind k v names) := by
  intro n r hm
  cases v with
  | none =>
    simp only [PutCut.bind, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hm
    exact hm
  | some w =>
    simp only [PutCut.bind, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hm
    rcases hm with ⟨-, hwr⟩ | hm
    · exact False.elim (hv r (congrArg some hwr.symm))
    · exact hm

private theorem putDone_regionsIn (q : Cursor) : RegionsIn q.names q.putDone.names :=
  clear_regionsIn q.names

private theorem putNext_regionsIn (q : Cursor) (s : Statement) (k : Nat)
    {v : Option Expr.Scalar} (hv : ∀ r, v ≠ some (.region r)) :
    RegionsIn q.names (q.putNext s k v).names := by
  intro n r hm
  exact clear_regionsIn q.names n r (bind_regionsIn hv n r hm)

private theorem loadResult_regionsIn {q : Cursor} {s : Statement} {k : Nat}
    {vs : List (Option VeriTile.Triton.MemCell)} {q' : Cursor}
    (h : PutCut.loadResult (q.putNext s k) vs = .ok q') :
    RegionsIn q.names q'.names := by
  cases vs with
  | nil => simp [PutCut.loadResult] at h
  | cons x xs =>
    cases xs with
    | cons _ _ => simp [PutCut.loadResult] at h
    | nil =>
      cases x with
      | none => simp [PutCut.loadResult] at h
      | some c =>
        simp only [PutCut.loadResult] at h
        cases hs : PutCut.toScalar c with
        | none => rw [hs] at h; cases h
        | some v =>
          rw [hs] at h
          cases h
          exact putNext_regionsIn q s k fun r hr =>
            toScalar_ne_region hs r (Option.some.inj hr)

theorem resolvePutWarp_regionsIn {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePutWarp s a args = .ok n) :
    Conts (fun q' => RegionsIn q.names q'.names) n := by
  unfold resolvePutWarp at h
  cases a with
  | cta _ | rank _ | group _ => cases h
  | thread c w t =>
    dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    obtain ⟨P, -, h⟩ := bind_ok h
    obtain ⟨k, -, h⟩ := bind_ok h
    unfold PutCut.step at h
    dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    by_cases hi : t % 32 + 32 * (k / 2) < P.size
    · simp only [hi, ↓reduceIte, PutCut.row_args] at h
      by_cases hk : k % 2 = 0
      · simp only [hk, ↓reduceIte] at h
        cases h
        intro vs q' hq
        exact loadResult_regionsIn hq
      · simp only [hk, ↓reduceIte] at h
        cases hv : List.lookup PutCut.valueName q.names with
        | none => rw [hv] at h; cases h
        | some v =>
          rw [hv] at h
          dsimp only at h
          cases hsc : PutCut.ofScalar v with
          | none => rw [hsc] at h; cases h
          | some mc =>
            rw [hsc] at h
            cases h
            intro vs q' hq
            cases hq
            split
            · exact putNext_regionsIn q s (k + 1) fun _ hr => by cases hr
            · exact putDone_regionsIn q
    · simp only [hi, ↓reduceIte] at h
      cases h

theorem resolvePutWarpVec_regionsIn {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolvePutWarpVec s a args = .ok n) :
    Conts (fun q' => RegionsIn q.names q'.names) n := by
  unfold resolvePutWarpVec at h
  cases a with
  | cta _ | rank _ | group _ => cases h
  | thread c w t =>
    dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    obtain ⟨Pc, -, h⟩ := bind_ok h
    obtain ⟨P, ch⟩ := Pc
    obtain ⟨k, -, h⟩ := bind_ok h
    unfold PutVec.step at h
    dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    by_cases hi : PutVec.elem ch (t % 32) (k / 2) < P.size
    · simp only [hi, ↓reduceIte, PutCut.row_args] at h
      by_cases hk : k % 2 = 0
      · simp only [hk, ↓reduceIte] at h
        cases h
        intro vs q' hq
        exact loadResult_regionsIn hq
      · simp only [hk, ↓reduceIte] at h
        cases hv : List.lookup PutCut.valueName q.names with
        | none => rw [hv] at h; cases h
        | some v =>
          rw [hv] at h
          dsimp only at h
          cases hsc : PutCut.ofScalar v with
          | none => rw [hsc] at h; cases h
          | some mc =>
            rw [hsc] at h
            cases h
            intro vs q' hq
            cases hq
            split
            · exact putNext_regionsIn q s (k + 1) fun _ hr => by cases hr
            · exact putDone_regionsIn q
    · simp only [hi, ↓reduceIte] at h
      cases h

/-- UNSIGNED (#3019). **Every cut of `Cursor.resolveCut` keeps region bindings within `q.names`**
(extends `WriteFootprint.resolveCut_names` to cover `T.atom_add`, `T.put_warp`, and vectorized
`T.put_warp` with no `namesCut` restriction). -/
theorem resolveCut_regionsIn {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (h : q.resolveCut s a layout = .ok n) :
    Conts (fun q' => RegionsIn q.names q'.names) n := by
  by_cases hnc : s.namesCut = Bool.true
  · exact resolveCut_names hnc h
  · unfold resolveCut at h
    split at h
    · exact resolveAtom_regionsIn h
    · exact resolveAtom_regionsIn h
    · exact resolveAtom_regionsIn h
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · split at h
      · exact resolvePutWarpVec_regionsIn h
      · exact resolvePutWarp_regionsIn h
    · simp [Statement.namesCut] at hnc
    · cases h
    · cases h
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · simp [Statement.namesCut] at hnc
    · cases h

/-- UNSIGNED (#3019). **`Cursor.cutAfter` keeps region bindings within `f.names`** unconditionally
(no `namesCut` premise). -/
theorem cutAfter_regionsIn {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame}
    {n : Next (Except String Cursor)} (h : p.cutAfter ctx layout f = .ok n) :
    Conts (fun q' => RegionsIn f.names q'.names) n := by
  unfold cutAfter at h
  split at h
  · cases h
    trivial
  · exact resolveCut_regionsIn h
  · cases h
  · obtain ⟨ops, -, hk⟩ := bind_ok h
    cases hk
    exact conts_mono (fun x hx => by intro m r hm; rw [hx.2] at hm; cases hm) (emitActions_todo _ ops)

end Cursor

/-! ## 3. Unconditional `RegionsIn` through `Unroll.cutIn` and `Expr.Scoped` through `Unroll.program.next` -/

namespace Unroll

private theorem bind_ok {α β : Type} {x : Except String α} {f : α → Except String β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error _ => cases h
  | ok a => exact ⟨a, rfl, h⟩

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- UNSIGNED (#3019). **`Unroll.cutIn` keeps region bindings within `f.names`** unconditionally
(no `namesCut` premise). -/
theorem cutIn_regionsIn {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (h : cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => RegionsIn f.names q'.names) n := by
  unfold cutIn at h
  split at h
  · split at h
    · split at h
      · cases h
      · split at h
        · obtain ⟨n0, -, rfl⟩ := Walk.map_ok h
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, -, hx⟩ := bind_ok hx
            unfold exitAt at hx
            split at hx
            · cases hx
              exact RegionsIn.refl _
            · cases hx
        · cases h
    · exact Cursor.cutAfter_regionsIn h
  · exact Cursor.cutAfter_regionsIn h

/-- UNSIGNED (#3019). **Every `.ok` continuation of `(Unroll.program ctx layout lib).next (.ok p) σ`
stays `Expr.Scoped ctx.agent`** whenever `p` is scoped, `AllocsScoped ctx`, and
`ContractsHome (fun _ => Bool.true) ctx lib`. -/
theorem program_next_scoped {ctx : Worker} {lib : Ops.Library}
    (hk : Exec.ContractsHome (fun _ => Bool.true) ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hs : Expr.Scoped ctx.agent p.names) (σ : DistState) :
    Cursor.Conts (fun q' => Expr.Scoped ctx.agent q'.names)
      ((program ctx layout lib).next (.ok p) σ) := by
  dsimp only [program]
  cases hw : (walk ctx layout p lib).run (p.frame σ) with
  | error _ =>
    simp only [Bind.bind, Except.bind, hw, Except.toOption, Option.getD]
    trivial
  | ok fr =>
    obtain ⟨f, r⟩ := fr
    have hf_home : Expr.Home (fun _ => Bool.true) ctx.agent f.names :=
      walk_keeps hk ha layout p ((home_true_iff_scoped ctx.agent p.names).2 hs) hw
    have hf_scoped : Expr.Scoped ctx.agent f.names :=
      (home_true_iff_scoped ctx.agent f.names).1 hf_home
    simp only [Bind.bind, Except.bind, hw]
    cases hc : cutIn ctx layout (Nested.resume p r) f with
    | error _ =>
      simp only [Except.toOption, Option.getD]
      trivial
    | ok n =>
      simp only [Except.toOption, Option.getD]
      exact Cursor.conts_mono (fun _ hreg => hreg.toScoped hf_scoped) (cutIn_regionsIn hc)

end Unroll

/-! ## 4. `ScopedCursorsW` and `DL135StepScoped` (DL-135 (1) step half) -/

/-- UNSIGNED (#3019, DL-135 (1)). Ready cursors and every `.ok` continuation of a waiting cursor of
a launch thread have names scoped to that thread. Matches `GeneratedLayoutLaunch.ScopedCursorsW`
on `#2833`. -/
def ScopedCursorsW (threads : Agent → Option ScaleArgs) (x : Dist.Config (Except String Cursor)) :
    Prop :=
  ∀ actor a, threads actor = some a →
    (∀ p, x.pc actor = some (.ready (.ok p)) → Expr.Scoped a.threadAgent p.names) ∧
    (∀ hd tl k, x.pc actor = some (.waiting hd tl k) →
      ∀ vs p, k vs = .ok p → Expr.Scoped a.threadAgent p.names)

/-- UNSIGNED (#3019, DL-135 (1)). Every step of a launch with a `Nested.threadLaunchAtCells`
program keeps `ScopedCursorsW`, for a thread table whose entries are their own agents and whose
workers are `AllocsScoped`. Matches `GeneratedLayoutLaunch.DL135StepScoped` on `#2833`. -/
def DL135StepScoped : Prop :=
  ∀ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (allocs : List Allocation) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats) (l : Dist.Launch (Except String Cursor)),
    l.program = (Nested.threadLaunchAtCells plan env σ threads allocs body signals floats).program →
    (∀ actor a, threads actor = some a → actor = a.threadAgent) →
    (∀ a : ScaleArgs, threads a.threadAgent = some a → AllocsScoped a.worker) →
    ∀ x ch y, ScopedCursorsW threads x → Dist.step l x ch y → ScopedCursorsW threads y

/-- UNSIGNED (#3019). At an initial configuration (no waiting cursor), `ScopedCursorsW` holds
whenever every initial ready `.ok` cursor is scoped. -/
theorem scopedCursorsW_initial {threads : Agent → Option ScaleArgs}
    {l : Dist.Launch (Except String Cursor)} {σ0 : DistState}
    (h : ∀ actor a p, threads actor = some a →
      (l.initial σ0).pc actor = some (.ready (.ok p)) → Expr.Scoped a.threadAgent p.names) :
    ScopedCursorsW threads (l.initial σ0) := by
  intro actor a ht
  refine ⟨fun p hp => h actor a p ht hp, fun hd tl k hk => ?_⟩
  simp [Dist.Launch.initial] at hk

namespace Nested

/-- UNSIGNED (#3019, DL-135 (1)). Every machine step of a launch whose program is
`Nested.threadLaunchAt`'s preserves `ScopedCursorsW`. -/
theorem threadLaunchAt_step_scoped {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {l : Dist.Launch (Except String Cursor)}
    (hprog : l.program = (threadLaunchAt plan env σ threads body signals floats).program)
    (hagent : ∀ actor a, threads actor = some a → actor = a.threadAgent)
    (hallocs : ∀ a : ScaleArgs, threads a.threadAgent = some a → AllocsScoped a.worker)
    {x y : Dist.Config (Except String Cursor)} {ch : Dist.Choice}
    (hsc : ScopedCursorsW threads x) (hst : Dist.step l x ch y) :
    ScopedCursorsW threads y := by
  cases hst with
  | deliver => exact hsc
  | @fire act hd tl k final vals atPC _ _ =>
    intro actor a ht
    by_cases hact : actor = act
    · subst hact
      simp only [Function.update_self]
      refine ⟨fun p hp => ?_, fun _ _ _ hw => by cases hw⟩
      have hkv : k vals = .ok p := by simpa using hp
      exact (hsc actor a ht).2 hd tl k atPC vals p hkv
    · simp only [Function.update_of_ne hact]
      exact hsc actor a ht
  | @segment act pc seg mem atPC _ _ _ _ =>
    intro actor a ht
    by_cases hact : actor = act
    · subst hact
      simp only [Function.update_self]
      have hag : actor = a.threadAgent := hagent actor a ht
      have ht' : threads a.threadAgent = some a := hag ▸ ht
      have hprog_a : l.program actor =
          Unroll.program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
        rw [hprog, hag]
        exact threadLaunchAt_program ht'
      rw [hprog_a]
      cases pc with
      | error e =>
        have hfin : (Unroll.program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).next
            (.error e) x.mem = .finish := rfl
        rw [hfin]
        simp [Dist.Next.cursor]
      | ok p =>
        have hp_scoped : Expr.Scoped a.threadAgent p.names := (hsc actor a ht).1 p atPC
        have hk : Exec.ContractsHome (fun _ => Bool.true) a.worker
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
          threadLibraryAt_contractsHome (fun _ => Bool.true) a.worker
            a.worker.mode a.worker.support a.worker.rounding plan
        have ha : AllocsScoped a.worker := hallocs a ht'
        have hcont := Unroll.program_next_scoped hk ha a.signalRegion p
          (by simpa [ScaleArgs.worker, Worker.agent, ScaleArgs.threadAgent] using hp_scoped) x.mem
        cases hn : (Unroll.program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).next
            (.ok p) x.mem with
        | finish =>
          simp [Dist.Next.cursor]
        | emitGroup e es k =>
          rw [hn] at hcont
          simp only [Dist.Next.cursor, Option.some.injEq, reduceCtorEq, false_implies,
            implies_true, true_and]
          intro hd tl k' hw vs q' hq
          cases hw
          simpa [ScaleArgs.worker, Worker.agent, ScaleArgs.threadAgent] using hcont vs q' hq
    · simp only [Function.update_of_ne hact]
      exact hsc actor a ht

/-- UNSIGNED (#3019, DL-135 (1)). **Proof of `DL135StepScoped`**: every step of any launch with a
`Nested.threadLaunchAtCells` program preserves `ScopedCursorsW`. -/
theorem dl135StepScoped : DL135StepScoped :=
  fun _plan _env _σ _threads _allocs _body _signals _floats _l hprog hagent hallocs _x _ch _y hsc hst =>
    threadLaunchAt_step_scoped (hprog.trans threadLaunchAtCells_program) hagent hallocs hsc hst

/-- UNSIGNED (#3019, DL-135 (1)). Multi-step `Dist.Run` closure of `dl135StepScoped`. -/
theorem dl135StepScoped_run {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {allocs : List Allocation} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {l : Dist.Launch (Except String Cursor)}
    (hprog : l.program = (threadLaunchAtCells plan env σ threads allocs body signals floats).program)
    (hagent : ∀ actor a, threads actor = some a → actor = a.threadAgent)
    (hallocs : ∀ a : ScaleArgs, threads a.threadAgent = some a → AllocsScoped a.worker)
    {x y : Dist.Config (Except String Cursor)} {sched : Dist.Schedule}
    (hsc : ScopedCursorsW threads x) (hrun : Dist.Run l x sched y) :
    ScopedCursorsW threads y := by
  induction hrun with
  | nil _ => exact hsc
  | cons hst _ ih =>
    exact ih (dl135StepScoped plan env σ threads allocs body signals floats l hprog hagent hallocs
      _ _ _ hsc hst)

end Nested
end VeriTile.TileLang.Scale
