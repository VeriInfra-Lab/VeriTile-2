import VeriTile.TileLang.Scale.BlockSend
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596, DL-89 follow-up). Discharges the `Expr.Scoped s.worker.agent s.localPart.names`
premise of `BlockSend.program_sound` and `BlockSend.cursor_sound` for every `BlockSend` built by
`BlockSend.prepare` / `BlockSend.prepareCursor`, without modifying `BlockSend.lean` or `Args.lean`.

- `ScaleArgs.ofProgramCore_tensors_global`, `ScaleArgs.ofProgramCore_tensors_scoped`,
  `ScaleArgs.toExecFrame_scoped`: every tensor region created by `ScaleArgs.ofProgramCore`
  (and hence `ofSpecializedKernel` / `ofProgram`) lives in `.global rank`, which is `ViewName.Visible`
  to every agent (`ViewName.visible_global`); `toExecFrame` prepends only `.integer` grid coordinates.
- `BlockSend.prepare_localPart_regions_global`, `BlockSend.prepare_localPart_scoped`:
  `BlockSend.prepare` prepends only `.integer` bindings (`tgt_rank`, `rank`, `world_size`, `tx`)
  to `toExecFrame` before `Cursor.start`, so every region in `s.localPart.names` lies in
  `.global rank` and `Expr.Scoped s.worker.agent s.localPart.names` holds unconditionally.
- `BlockSend.prepare_program_sound`, `BlockSend.prepare_cursor_sound`,
  `BlockSend.prepareCursor_cursor_sound`: discharge the `Expr.Scoped` premise of
  `BlockSend.program_sound` and `BlockSend.cursor_sound` directly (and for `prepareCursor`, also
  `s.localPart.rest = []`).
- `BlockSend.prepare_numRanks_congr`, `BlockSend.prepareCursor_numRanks_congr`: `prepare` and
  `prepareCursor` inspect `σ` only through `σ.numRanks`, allowing concrete source checks at one
  state to lift to arbitrary `σ : DistState` with the same `numRanks`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (RegionName RoundingModel)

namespace ScaleArgs

private theorem bind_ok {α β : Type} {x : Except String α} {f : α → Except String β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error _ => cases h
  | ok a => exact ⟨a, rfl, h⟩

private theorem mapM_mem {α β : Type} {f : α → Except String β} :
    ∀ {xs : List α} {ys : List β}, xs.mapM f = .ok ys →
      ∀ y ∈ ys, ∃ x ∈ xs, f x = .ok y
  | [], ys, h => by
    simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h
    intro y hy
    cases hy
  | x :: xs, ys, h => by
    simp only [List.mapM_cons] at h
    obtain ⟨y₀, hy₀, h⟩ := bind_ok h
    obtain ⟨rest, hrest, h⟩ := bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    intro y hy
    rcases List.mem_cons.mp hy with rfl | hy
    · exact ⟨x, List.mem_cons_self .., hy₀⟩
    · obtain ⟨x', hx', hf'⟩ := mapM_mem hrest y hy
      exact ⟨x', List.mem_cons_of_mem _ hx', hf'⟩

/-- Every region produced by `scaleRegion base shape ty` keeps `base`. -/
theorem scaleRegion_base {base : Addr} {shape ty : Value} {r : Expr.Region}
    (h : scaleRegion base shape ty = .ok r) : r.base = base := by
  unfold scaleRegion at h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  simp only [pure, Except.pure, Except.ok.injEq] at h
  subst h
  rfl

open private scaleTensorsAt from VeriTile.TileLang.Scale.Args in
private theorem scaleTensorsAt_regions_global {rank : Rank} {params : List Parameter}
    {pre : List Statement} {tensors : List (Name × Expr.Scalar)}
    (h : scaleTensorsAt rank params pre = .ok tensors) :
    ∀ n r, (n, Expr.Scalar.region r) ∈ tensors → r.base = ⟨.global rank, ⟨n.toString⟩, 0⟩ := by
  unfold scaleTensorsAt at h
  split at h
  · cases h
  · obtain ⟨decls, -, h⟩ := bind_ok h
    obtain ⟨inputs, -, h⟩ := bind_ok h
    dsimp only at h
    split at h
    · cases h
    · intro n r hmem
      obtain ⟨⟨n', sh, ty⟩, -, hf⟩ := mapM_mem h (n, .region r) hmem
      obtain ⟨r', hr', hret⟩ := bind_ok hf
      simp only [pure, Except.pure, Except.ok.injEq, Prod.mk.injEq,
        Expr.Scalar.region.injEq] at hret
      rcases hret with ⟨rfl, rfl⟩
      exact scaleRegion_base hr'

open private validateArgs from VeriTile.TileLang.Scale.Args in
private theorem validateArgs_eq {args out : ScaleArgs} (h : validateArgs args = .ok out) :
    out = args := by
  unfold validateArgs at h
  split at h
  · cases h
  · split at h
    · exact (Except.ok.inj h).symm
    · cases h

open private scaleTensorsAt validateArgs from VeriTile.TileLang.Scale.Args in
/-- Every tensor binding produced by `ScaleArgs.ofProgramCore` is a global region on `rank`. -/
theorem ofProgramCore_tensors_global {req : Bool} {p : Program} {rank numRanks : Nat}
    {pid threadCoord : List Nat} {symm : RegionName → Bool}
    {sigReg : Addr → Option Frontend.SignalRegion.Reading} {R : RoundingModel}
    {sup : Ops.GemmSupport} {a : ScaleArgs}
    (h : ofProgramCore req p rank numRanks pid threadCoord symm sigReg R sup = .ok a) :
    a.rank = rank ∧ a.cta = ⟨rank, pid⟩ ∧
      ∀ n r, (n, Expr.Scalar.region r) ∈ a.tensors → r.base = ⟨.global rank, ⟨n.toString⟩, 0⟩ := by
  unfold ofProgramCore at h
  split at h
  · cases h
  · split at h
    · cases h
    · obtain ⟨⟨params, pre⟩, -, h⟩ := bind_ok h
      obtain ⟨ctx, -, h⟩ := bind_ok h
      obtain ⟨grid, -, h⟩ := bind_ok h
      obtain ⟨threads, -, h⟩ := bind_ok h
      obtain ⟨tensors, ht, h⟩ := bind_ok h
      obtain ⟨allocs, -, h⟩ := bind_ok h
      have heq := validateArgs_eq h
      subst heq
      exact ⟨rfl, rfl, scaleTensorsAt_regions_global ht⟩

/-- Every tensor binding produced by `ScaleArgs.ofSpecializedKernel` is a global region on `rank`. -/
theorem ofSpecializedKernel_tensors_global {p : Program} {rank numRanks : Nat}
    {pid threadCoord : List Nat} {symm : RegionName → Bool}
    {sigReg : Addr → Option Frontend.SignalRegion.Reading} {R : RoundingModel}
    {sup : Ops.GemmSupport} {a : ScaleArgs}
    (h : ofSpecializedKernel p rank numRanks pid threadCoord symm sigReg R sup = .ok a) :
    a.rank = rank ∧ a.cta = ⟨rank, pid⟩ ∧
      ∀ n r, (n, Expr.Scalar.region r) ∈ a.tensors → r.base = ⟨.global rank, ⟨n.toString⟩, 0⟩ :=
  ofProgramCore_tensors_global h

/-- Every tensor binding produced by `ScaleArgs.ofProgram` is a global region on `rank`. -/
theorem ofProgram_tensors_global {p : Program} {rank numRanks : Nat}
    {pid threadCoord : List Nat} {symm : RegionName → Bool}
    {sigReg : Addr → Option Frontend.SignalRegion.Reading} {R : RoundingModel}
    {sup : Ops.GemmSupport} {a : ScaleArgs}
    (h : ofProgram p rank numRanks pid threadCoord symm sigReg R sup = .ok a) :
    a.rank = rank ∧ a.cta = ⟨rank, pid⟩ ∧
      ∀ n r, (n, Expr.Scalar.region r) ∈ a.tensors → r.base = ⟨.global rank, ⟨n.toString⟩, 0⟩ :=
  ofProgramCore_tensors_global h

/-- The tensor bindings produced by `ScaleArgs.ofProgramCore` are `Expr.Scoped` to every agent. -/
theorem ofProgramCore_tensors_scoped {req : Bool} {p : Program} {rank numRanks : Nat}
    {pid threadCoord : List Nat} {symm : RegionName → Bool}
    {sigReg : Addr → Option Frontend.SignalRegion.Reading} {R : RoundingModel}
    {sup : Ops.GemmSupport} {a : ScaleArgs}
    (h : ofProgramCore req p rank numRanks pid threadCoord symm sigReg R sup = .ok a)
    (ag : Agent) : Expr.Scoped ag a.tensors := by
  obtain ⟨-, -, hreg⟩ := ofProgramCore_tensors_global h
  intro n r hm
  rw [hreg n r hm]
  exact ViewName.visible_global ag rank ⟨n.toString⟩ 0

private theorem mem_zip_map_integer_ne_region {bs : List Name} {ps : List Nat}
    {n : Name} {r : Expr.Region}
    (h : (n, Expr.Scalar.region r) ∈ bs.zip (ps.map fun i => Expr.Scalar.integer (Int.ofNat i))) :
    False := by
  have hm := (List.of_mem_zip h).2
  obtain ⟨i, -, hi⟩ := List.mem_map.mp hm
  cases hi

/-- Every region in a `ScaleArgs.toExecFrame` frame comes from `a.tensors`. -/
theorem toExecFrame_region_mem {a : ScaleArgs} {σ : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrame σ fl = .ok f)
    {n : Name} {r : Expr.Region} (hm : (n, Expr.Scalar.region r) ∈ f.names) :
    (n, Expr.Scalar.region r) ∈ a.tensors := by
  unfold toExecFrame at h
  split at h
  · cases h
  · split at h
    · cases h
    · simp only [Except.ok.injEq] at h
      subst h
      rcases List.mem_append.mp hm with hc | ht
      · exact False.elim (mem_zip_map_integer_ne_region hc)
      · exact ht

/-- `ScaleArgs.toExecFrame` preserves `Expr.Scoped` from `a.tensors`. -/
theorem toExecFrame_scoped {a : ScaleArgs} {σ : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrame σ fl = .ok f)
    {ag : Agent} (ht : Expr.Scoped ag a.tensors) : Expr.Scoped ag f.names :=
  fun n r hm => ht n r (toExecFrame_region_mem h hm)

/-- `ScaleArgs.toExecFrame` depends on `σ` only through `σ.numRanks` (up to the stored `memory`). -/
theorem toExecFrame_numRanks_congr (a : ScaleArgs) {σ₁ σ₂ : DistState}
    (fl : Option Expr.Floats) (hnum : σ₁.numRanks = σ₂.numRanks) :
    a.toExecFrame σ₁ fl = (fun f => { f with memory := σ₁ }) <$> a.toExecFrame σ₂ fl := by
  unfold toExecFrame
  rw [hnum]
  split
  · rfl
  · split <;> rfl

end ScaleArgs

namespace Cursor.BlockSend

private theorem bind_ok {α β : Type} {x : Except String α} {f : α → Except String β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error _ => cases h
  | ok a => exact ⟨a, rfl, h⟩

open private lower from VeriTile.TileLang.Scale.BlockSend in
private theorem lower_regions_global {p : Program} {b : ThreadBody} {rank world bx tx : Nat}
    {symmetric : RegionName → Bool} {support : Ops.GemmSupport} {σ : DistState}
    {s : BlockSend}
    (h : lower p b rank world bx tx symmetric support σ = .ok s) :
    s.args.rank = rank ∧ s.args.cta = ⟨rank, [bx]⟩ ∧
      ∀ n r, (n, Expr.Scalar.region r) ∈ s.localPart.names →
        r.base = ⟨.global rank, ⟨n.toString⟩, 0⟩ := by
  unfold lower at h
  dsimp only [Bind.bind, Except.bind, Pure.pure, Except.pure, throw, throwThe,
    MonadExceptOf.throw] at h
  split at h; swap; · cases h
  split at h; swap; · cases h
  obtain ⟨a₀, ha₀, h⟩ := bind_ok h
  obtain ⟨f, hf, h⟩ := bind_ok h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  split at h; swap; · cases h
  simp only [Except.ok.injEq] at h
  subst h
  obtain ⟨hrank, hcta, hreg⟩ := ScaleArgs.ofSpecializedKernel_tensors_global ha₀
  refine ⟨hrank, hcta, fun n r hm => ?_⟩
  simp only [Cursor.start, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
    Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hm
  exact hreg n r (ScaleArgs.toExecFrame_region_mem hf hm)

/-- Every region in `s.localPart.names` for a `BlockSend` built by `BlockSend.prepare` is a
global region on `rank`. -/
theorem prepare_localPart_regions_global {p : Program} {rank world bx tx : Nat}
    {symmetric : RegionName → Bool} {support : Ops.GemmSupport} {σ : DistState}
    {s : BlockSend}
    (h : prepare p rank world bx tx symmetric support σ = .ok s) :
    s.args.rank = rank ∧ s.args.cta = ⟨rank, [bx]⟩ ∧
      ∀ n r, (n, Expr.Scalar.region r) ∈ s.localPart.names →
        r.base = ⟨.global rank, ⟨n.toString⟩, 0⟩ := by
  unfold prepare at h
  obtain ⟨b, -, hl⟩ := bind_ok h
  exact lower_regions_global hl

/-- Every `BlockSend` built by `BlockSend.prepare` has `s.localPart.names` scoped to
`s.worker.agent` (discharging the `Expr.Scoped` premise of `program_sound` and `cursor_sound`). -/
theorem prepare_localPart_scoped {p : Program} {rank world bx tx : Nat}
    {symmetric : RegionName → Bool} {support : Ops.GemmSupport} {σ : DistState}
    {s : BlockSend}
    (h : prepare p rank world bx tx symmetric support σ = .ok s) :
    Expr.Scoped s.worker.agent s.localPart.names := by
  obtain ⟨-, -, hreg⟩ := prepare_localPart_regions_global h
  intro n r hm
  rw [hreg n r hm]
  exact ViewName.visible_global s.worker.agent rank ⟨n.toString⟩ 0

/-- `BlockSend.program_sound` with the `Expr.Scoped` premise discharged for `BlockSend.prepare`. -/
theorem prepare_program_sound {p : Program} {rank world bx tx : Nat}
    {symmetric : RegionName → Bool} {support : Ops.GemmSupport} {σ : DistState}
    {s : BlockSend}
    (h : prepare p rank world bx tx symmetric support σ = .ok s) (pc : PC) :
    (s.program.segment pc).FootprintSound :=
  s.program_sound pc (prepare_localPart_scoped h)

/-- `BlockSend.cursor_sound` with the `Expr.Scoped` premise discharged for `BlockSend.prepare`. -/
theorem prepare_cursor_sound {p : Program} {rank world bx tx : Nat}
    {symmetric : RegionName → Bool} {support : Ops.GemmSupport} {σ : DistState}
    {s : BlockSend}
    (h : prepare p rank world bx tx symmetric support σ = .ok s)
    (hr : s.localPart.rest = []) (pc : PC) :
    ((Cursor.program s.worker s.args.signalRegion).segment (s.toCursor pc)).FootprintSound :=
  s.cursor_sound hr pc (prepare_localPart_scoped h)

/-- End-to-end soundness for `BlockSend.prepareCursor`: discharges both `s.localPart.rest = []`
and `Expr.Scoped s.worker.agent s.localPart.names`, yielding `FootprintSound` at every `pc`. -/
theorem prepareCursor_cursor_sound {p : Program} {rank world bx tx : Nat}
    {symmetric : RegionName → Bool} {support : Ops.GemmSupport} {σ : DistState}
    {a : ScaleArgs} {initial : Cursor}
    (h : prepareCursor p rank world bx tx symmetric support σ = .ok (a, initial)) :
    ∃ s, prepare p rank world bx tx symmetric support σ = .ok s ∧
      s.args = a ∧ s.localPart.rest = [] ∧ s.toCursor (.ok none) = .ok initial ∧
      Expr.Scoped s.worker.agent s.localPart.names ∧
      ∀ pc, ((Cursor.program s.worker s.args.signalRegion).segment (s.toCursor pc)).FootprintSound := by
  obtain ⟨s, hp, hargs, hrest, hinit⟩ := prepareCursor_spec h
  exact ⟨s, hp, hargs, hrest, hinit, prepare_localPart_scoped hp,
    fun pc => prepare_cursor_sound hp hrest pc⟩

open private lower from VeriTile.TileLang.Scale.BlockSend in
private theorem lower_numRanks_congr (p : Program) (b : ThreadBody) (rank world bx tx : Nat)
    (symmetric : RegionName → Bool) (support : Ops.GemmSupport)
    {σ₁ σ₂ : DistState} (hnum : σ₁.numRanks = σ₂.numRanks) :
    lower p b rank world bx tx symmetric support σ₁ =
      lower p b rank world bx tx symmetric support σ₂ := by
  unfold lower
  split; swap; · rfl
  split; swap; · rfl
  dsimp only [Bind.bind, Except.bind]
  cases ha : ScaleArgs.ofSpecializedKernel _ rank world [bx] [tx, 0, 0] symmetric
      (support := support) with
  | error _ => rfl
  | ok a₀ =>
    dsimp only
    rw [ScaleArgs.toExecFrame_numRanks_congr {a₀ with allocs := b.allocs} none hnum]
    cases hf : ({a₀ with allocs := b.allocs} : ScaleArgs).toExecFrame σ₂ none with
    | error _ => rfl
    | ok f => rfl

/-- `BlockSend.prepare` depends on `σ` only through `σ.numRanks`. -/
theorem prepare_numRanks_congr (p : Program) (rank world bx tx : Nat)
    (symmetric : RegionName → Bool) (support : Ops.GemmSupport)
    {σ₁ σ₂ : DistState} (hnum : σ₁.numRanks = σ₂.numRanks) :
    prepare p rank world bx tx symmetric support σ₁ =
      prepare p rank world bx tx symmetric support σ₂ := by
  unfold prepare
  dsimp only [Bind.bind, Except.bind]
  cases p.threadBody with
  | error _ => rfl
  | ok b => exact lower_numRanks_congr p b rank world bx tx symmetric support hnum

/-- `BlockSend.prepareCursor` depends on `σ` only through `σ.numRanks`. -/
theorem prepareCursor_numRanks_congr (p : Program) (rank world bx tx : Nat)
    (symmetric : RegionName → Bool) (support : Ops.GemmSupport)
    {σ₁ σ₂ : DistState} (hnum : σ₁.numRanks = σ₂.numRanks) :
    prepareCursor p rank world bx tx symmetric support σ₁ =
      prepareCursor p rank world bx tx symmetric support σ₂ := by
  unfold prepareCursor
  rw [prepare_numRanks_congr p rank world bx tx symmetric support hnum]

end Cursor.BlockSend

/-! ## Axiom audit -/

#axiomsClean VeriTile.TileLang.Scale.ScaleArgs.scaleRegion_base
#axiomsClean VeriTile.TileLang.Scale.ScaleArgs.ofProgramCore_tensors_global
#axiomsClean VeriTile.TileLang.Scale.ScaleArgs.ofSpecializedKernel_tensors_global
#axiomsClean VeriTile.TileLang.Scale.ScaleArgs.ofProgram_tensors_global
#axiomsClean VeriTile.TileLang.Scale.ScaleArgs.ofProgramCore_tensors_scoped
#axiomsClean VeriTile.TileLang.Scale.ScaleArgs.toExecFrame_region_mem
#axiomsClean VeriTile.TileLang.Scale.ScaleArgs.toExecFrame_scoped
#axiomsClean VeriTile.TileLang.Scale.ScaleArgs.toExecFrame_numRanks_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.BlockSend.prepare_localPart_regions_global
#axiomsClean VeriTile.TileLang.Scale.Cursor.BlockSend.prepare_localPart_scoped
#axiomsClean VeriTile.TileLang.Scale.Cursor.BlockSend.prepare_program_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.BlockSend.prepare_cursor_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.BlockSend.prepareCursor_cursor_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.BlockSend.prepare_numRanks_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.BlockSend.prepareCursor_numRanks_congr

end VeriTile.TileLang.Scale
