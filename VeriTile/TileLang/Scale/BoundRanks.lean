import VeriTile.TileLang.Scale.BoundConsts
import VeriTile.TileLang.Scale.MemCutMeta

/-! UNSIGNED (#2804). Generated launches bind the world size.

A peer operand (`dst_pe`/`src_pe`) of a `T.ld`/`T.st` cut reads the world size from the cursor's
binding of `MemCut.ranksName` (`MemCut.ranksOf`). P9's `bindLaunch` binds only the captures that
are not reserved lowering names (`isBoundConst`), and `#num_ranks` is one, so in a generated launch
every peer access fails with `peer access needs the world size`.

`bindLaunchR` is `bindLaunch` with `(MemCut.ranksName, .integer a.numRanks)` appended after the
captures of each participant `a` and fixed. The value is `ScaleArgs.numRanks`, the participant's own
world size: `ScaleArgs.toExecFrame` refuses a state whose `DistState.numRanks` differs from it, so a
participant that starts at its `initialCursor σ` has `a.numRanks = σ.numRanks`
(`bindLaunchR_start_frame`). `Dist.Launch` itself carries no world size. The program is unchanged
(`bindLaunchR_program`), and `bindLaunch` and `toExecFrameBound` are left as they are.

Named limits: the lookup needs that no tensor is named `#num_ranks` (`ht`), since a tensor binding
precedes the appended name (`ScaleArgs.valid` refuses lowering names only as grid binders); and an
allocation (`Exec.allocate`) does not check `fixed` while `isStorageIdentName` admits a leading
`#`, so an allocation named `#num_ranks` prepends a region that shadows the world size after the
start cursor, causing `ranksOf` and `MemCut.peer` to fail closed with `peer access needs the world
size` (as `BoundConsts.lean` notes for captures). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- UNSIGNED (#2804). The world-size binding of a participant. -/
def ScaleArgs.ranksConst (a : ScaleArgs) : Name × Expr.Scalar :=
  (MemCut.ranksName, .integer a.numRanks)

/-- UNSIGNED (#2804). `bindLaunch`, with each participant's start cursor also binding the world
size `MemCut.ranksName` after its captures, fixed. -/
def bindLaunchR (threads : Agent → Option ScaleArgs) (L : Dist.Launch (Except String Cursor)) :
    Dist.Launch (Except String Cursor) :=
  { L with start := fun actor => (L.start actor).map fun pc =>
      match threads actor with
      | some a => pc.map (Cursor.bindConsts (a.boundConsts ++ [a.ranksConst]))
      | none => pc }

theorem bindLaunchR_program (threads : Agent → Option ScaleArgs)
    (L : Dist.Launch (Except String Cursor)) : (bindLaunchR threads L).program = L.program := rfl

theorem bindLaunchR_start (threads : Agent → Option ScaleArgs)
    (L : Dist.Launch (Except String Cursor)) {a : ScaleArgs} {actor : Agent}
    (h : threads actor = some a) :
    (bindLaunchR threads L).start actor =
      (L.start actor).map (Except.map (Cursor.bindConsts (a.boundConsts ++ [a.ranksConst]))) := by
  simp only [bindLaunchR, h]

/-- The world size is `bindLaunch`'s start with one more binding. -/
theorem bindLaunchR_start_eq_bindLaunch (threads : Agent → Option ScaleArgs)
    (L : Dist.Launch (Except String Cursor)) {a : ScaleArgs} {actor : Agent}
    (h : threads actor = some a) :
    (bindLaunchR threads L).start actor =
      ((bindLaunch threads L).start actor).map (Except.map (Cursor.bindConsts [a.ranksConst])) := by
  rw [bindLaunchR_start threads L h, bindLaunch_start threads L h]
  cases L.start actor with
  | none => rfl
  | some pc =>
    cases pc <;> simp [Except.map, Cursor.bindConsts]

private theorem lookup_append_of_none' {α β : Type} [BEq α] [LawfulBEq α]
    {xs ys : List (α × β)} {k : α} (h : xs.lookup k = none) :
    (xs ++ ys).lookup k = ys.lookup k := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    simp only [List.cons_append, List.lookup] at h ⊢
    cases hk : (k == a)
    · simp only [hk] at h ⊢; exact ih h
    · simp [hk] at h

private theorem lookup_none_of_fst {α β : Type} [BEq α] [LawfulBEq α] {xs : List (α × β)} {k : α}
    (h : ∀ e ∈ xs, e.1 ≠ k) : xs.lookup k = none := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    have hk : (k == a) = Bool.false := by
      simpa using fun e => h (a, b) (by simp) e.symm
    simp only [List.lookup, hk]
    exact ih fun e he => h e (List.mem_cons_of_mem _ he)

theorem ranksName_isLoweringName : isLoweringName MemCut.ranksName = Bool.true := by decide

/-- No bound capture is the world size. -/
theorem boundConsts_lookup_ranksName (a : ScaleArgs) :
    a.boundConsts.lookup MemCut.ranksName = none := by
  apply lookup_none_of_fst
  intro e he hn
  have hq := (List.mem_filter.1 he).2
  obtain ⟨n, v⟩ := e
  simp only at hn
  subst hn
  cases v <;> simp_all [isBoundConst, ranksName_isLoweringName]

/-- **The world size reaches the start cursor.** If `L` starts a participant at its
`initialCursor σ` and no tensor is named `#num_ranks`, `bindLaunchR` starts it at a cursor whose
names bind `MemCut.ranksName` to `σ.numRanks`, fixed. This is the premise of `Cursor.ranksOf_eq`. -/
theorem bindLaunchR_start_frame {threads : Agent → Option ScaleArgs}
    {L : Dist.Launch (Except String Cursor)} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : threads a.threadAgent = some a)
    (hs : L.start a.threadAgent = some (a.initialCursor σ body signals floats))
    {p : Cursor} (hp : a.initialCursor σ body signals floats = .ok p)
    (ht : a.tensors.lookup MemCut.ranksName = none) :
    a.numRanks = σ.numRanks ∧
      (bindLaunchR threads L).start a.threadAgent =
        some (.ok (p.bindConsts (a.boundConsts ++ [a.ranksConst]))) ∧
      (p.bindConsts (a.boundConsts ++ [a.ranksConst])).names.lookup MemCut.ranksName =
        some (.integer σ.numRanks) ∧
      MemCut.ranksName ∈ (p.bindConsts (a.boundConsts ++ [a.ranksConst])).fixed := by
  obtain ⟨f, hf, hn, -⟩ := initialCursor_frame hp
  obtain ⟨hv, hN, -⟩ := ScaleArgs.toExecFrame_spec hf
  have hz : (a.binders.zip (a.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i))).lookup
      MemCut.ranksName = none := by
    apply lookup_none_of_fst
    intro e he hk
    exact ScaleArgs.not_mem_binders_of_reserved hv ranksName_isLoweringName
      (hk ▸ (List.of_mem_zip he).1)
  have hfn : f.names.lookup MemCut.ranksName = none := by
    unfold ScaleArgs.toExecFrame at hf
    split at hf
    · cases hf
    · split at hf
      · cases hf
      · simp only [Except.ok.injEq] at hf
        subst hf
        exact (lookup_append_of_none' hz).trans ht
  refine ⟨hN, ?_, ?_, ?_⟩
  · rw [bindLaunchR_start threads L h, hs, hp]; rfl
  · simp only [Cursor.bindConsts, hn]
    rw [lookup_append_of_none' hfn, lookup_append_of_none' (boundConsts_lookup_ranksName a)]
    simp [ScaleArgs.ranksConst, hN]
  · simp [Cursor.bindConsts, ScaleArgs.ranksConst]

/-- A peer operand of the bound start cursor reads the world size `σ.numRanks`. -/
theorem bindLaunchR_ranksOf {threads : Agent → Option ScaleArgs}
    {L : Dist.Launch (Except String Cursor)} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : threads a.threadAgent = some a)
    (hs : L.start a.threadAgent = some (a.initialCursor σ body signals floats))
    {p : Cursor} (hp : a.initialCursor σ body signals floats = .ok p)
    (ht : a.tensors.lookup MemCut.ranksName = none) :
    MemCut.ranksOf (p.bindConsts (a.boundConsts ++ [a.ranksConst])).names = .ok σ.numRanks := by
  obtain ⟨hN, -, hl, -⟩ := bindLaunchR_start_frame h hs hp ht
  obtain ⟨f, hf, -⟩ := initialCursor_frame hp
  have hv := (ScaleArgs.toExecFrame_spec hf).1
  exact Cursor.ranksOf_eq hl (hN ▸ Nat.lt_of_le_of_lt (Nat.zero_le _) hv.rank_lt)

end VeriTile.TileLang.Scale
