import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Unsigned (#1552, #102 Q3 (b)). Tests for `VeriTile.TileLang.Persistent`:
* Quoted admitted `tilelang { ... T.Persistent(...) ... }` programs and `PersistentConfig` decoding.
* 2D positive witness (`domain = [2, 3]`, `wave_size = 2`, `group_size = 2`): exercises
  last-dimension grouping, padding (`padded_domain_size = 8 > 6`), multiple waves (`numWaves = 4`),
  and out-of-range tail skips (`rem = 5, 7`), proving block-major, wave-major, and interleaved
  persistent launches match the plain grid launch with exact concrete output values.
* 1D (`domain = [5]`, `wave_size = 2`, `group_size = 2`) and 3D
  (`domain = [2, 2, 3]`, `wave_size = 2`, `group_size = 2`) positive witnesses.
* Negative witness on `domain = [2, 3]`, `wave_size = 2`, `group_size = 2`: a tile-dependent body
  writing `1` (tile `[0, 2]`) and `2` (tile `[1, 0]`) to the same cell breaks `TileIndependent`
  and yields `1 ≠ 2` between persistent (block-major and wave-major) and plain grid execution. -/
namespace TileLangPersistentTests
open Lean VeriTile.TileLang VeriTile.TileLang.Erase VeriTile.TileLang.Persistent

/-! ## Quoted admitted `T.Persistent` programs and decoding -/

private def persistentFixture : Program := tilelang {
  @tilelang.jit def persistent_copy(): {
    @T.prim_func def main(A: T.Tensor([6], T.int32), B: T.Tensor([6], T.int32)): {
      with T.Kernel(2, threads=128) as bx: {
        for x, y in T.Persistent([2, 3], 2, bx, group_size=2): {
          B[x * 3 + y] = A[x * 3 + y]
        }
      }
    }; return main
  }
}

private def symbolicPersistentFixture : Program := tilelang {
  @tilelang.jit def persistent_sym(sm): {
    @T.prim_func def main(A: T.Tensor([6], T.int32), B: T.Tensor([6], T.int32)): {
      with T.Kernel(sm, threads=128) as bx: {
        for x, y in T.Persistent([2, 3], sm, bx): {
          B[x * 3 + y] = A[x * 3 + y]
        }
      }
    }; return main
  }
}

private def firstLoop? (p : Program) : Option LoopForm :=
  match p.loops with
  | .ok (l :: _) => some l
  | _ => none

private def cfg2D : PersistentConfig := ⟨[2, 3], 2, 2⟩

#guard persistentFixture.accepted
#guard (firstLoop? persistentFixture).bind PersistentConfig.ofLoopForm? == some cfg2D
#guard (firstLoop? persistentFixture).bind (PersistentConfig.ofLoopFormWith? (fun _ => none)) ==
  some (cfg2D, Value.ident `bx)

#guard symbolicPersistentFixture.accepted
#guard (firstLoop? symbolicPersistentFixture).bind PersistentConfig.ofLoopForm? == none
#guard (firstLoop? symbolicPersistentFixture).bind
    (PersistentConfig.ofLoopFormWith? (fun n => if n == `sm then some 2 else none)) ==
  some (⟨[2, 3], 2, 8⟩, Value.ident `bx)

private def persistentStmt2D : Statement :=
  .loop [`x, `y] `T.Persistent
    [.pos (.list [.integer 2, .integer 3]), .pos (.integer 2), .pos (.ident `bx),
     .keyword `group_size (.integer 2)]
    [.assign
      (.index `B [.atIndex (.binary .add (.binary .mul (.ident `x) (.integer 3)) (.ident `y))])
      (.index `A [.atIndex (.binary .add (.binary .mul (.ident `x) (.integer 3)) (.ident `y))])]

#guard (Statement.loopForm persistentStmt2D).toOption == firstLoop? persistentFixture

/-- Unsigned (#1552, #102 Q3 (b)). Kernel-checked decoding of `persistentStmt2D` (which matches
the quoted `T.Persistent([2, 3], 2, bx, group_size=2)` loop in `persistentFixture`) to `cfg2D`
and index expression `bx`. -/
theorem decode_persistent_stmt_eq_cfg2D :
    PersistentConfig.ofLoop? persistentStmt2D = some cfg2D ∧
      (Statement.loopForm persistentStmt2D).toOption.bind
          (PersistentConfig.ofLoopFormWith? (fun _ => none)) =
        some (cfg2D, Value.ident `bx) :=
  ⟨rfl, rfl⟩

/-! ## 2D positive witness (`domain = [2, 3]`, `wave_size = 2`, `group_size = 2`) -/

#guard cfg2D.effGroupSize == 2
#guard cfg2D.groupedDomain == [2, 2, 2]
#guard cfg2D.paddedDomainSize == 8
#guard cfg2D.numWaves == 4
#guard persistentVisit? cfg2D 1 2 == none
#guard persistentVisit? cfg2D 1 3 == none
#guard blockTiles cfg2D 0 == [[0, 0], [1, 0], [0, 2], [1, 2]]
#guard blockTiles cfg2D 1 == [[0, 1], [1, 1]]
#guard domainTiles [2, 3] == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
#guard persistentBlockMajorTiles cfg2D == [[0, 0], [1, 0], [0, 2], [1, 2], [0, 1], [1, 1]]
-- Pins the `min group_size last_extent` clamp (`src/ir.cc:171-172`) when `group_size = 8 > 3`.
#guard blockTiles ⟨[2, 3], 2, 8⟩ 0 == [[0, 0], [0, 2], [1, 1]]
#guard persistentWaveMajorTiles cfg2D == [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [1, 2]]

private theorem cfg2D_valid : cfg2D.Valid := by
  refine ⟨by decide, ?_, by decide⟩
  intro d hd
  simp only [cfg2D, List.mem_cons, List.not_mem_nil, or_false] at hd
  rcases hd with rfl | rfl <;> omega

/-- Cell address: `false` = input tensor `A`, `true` = output tensor `B`. -/
private abbrev Cell := Bool × Nat

/-- Copy tile `[x, y]` from `A[x * 3 + y]` to `B[x * 3 + y]` (leaving all other cells intact). -/
private def copyTile2D (c : List Nat) (s : Cell → Nat) : Cell → Nat :=
  match c with
  | [x, y] =>
    let idx := x * 3 + y
    fun p => if p == (true, idx) then s (false, idx) else s p
  | _ => s

private def copyReads2D (c : List Nat) (p : Cell) : Prop :=
  match c with
  | [x, y] => p = (false, x * 3 + y)
  | _ => False

private def copyWrites2D (c : List Nat) (p : Cell) : Prop :=
  match c with
  | [x, y] => p = (true, x * 3 + y)
  | _ => False

private theorem tileInBounds_2d_elim {c : List Nat} (h : TileInBounds [2, 3] c) :
    ∃ x y, x < 2 ∧ y < 3 ∧ c = [x, y] := by
  cases h with
  | cons hx hrest =>
    cases hrest with
    | cons hy hnil =>
      cases hnil
      exact ⟨_, _, hx, hy, rfl⟩

private theorem copyTile2D_disjointFootprints :
    DisjointFootprints copyTile2D [2, 3] copyReads2D copyWrites2D where
  frame c hc s p hnw := by
    obtain ⟨x, y, _, _, rfl⟩ := tileInBounds_2d_elim hc
    have hne : p ≠ (true, x * 3 + y) := hnw
    simp [copyTile2D, hne]
  readsDetermine c hc s₁ s₂ hag p hw := by
    obtain ⟨x, y, _, _, rfl⟩ := tileInBounds_2d_elim hc
    have hp : p = (true, x * 3 + y) := hw
    subst hp
    simp only [copyTile2D, beq_self_eq_true, ↓reduceIte]
    exact hag (false, x * 3 + y) rfl
  disjointWriteRead c₁ c₂ hc₁ hc₂ _ p hw hr := by
    obtain ⟨x₁, y₁, _, _, rfl⟩ := tileInBounds_2d_elim hc₁
    obtain ⟨x₂, y₂, _, _, rfl⟩ := tileInBounds_2d_elim hc₂
    have hp1 : p = (true, x₁ * 3 + y₁) := hw
    have hp2 : p = (false, x₂ * 3 + y₂) := hr
    have hcontra : (true, x₁ * 3 + y₁) = (false, x₂ * 3 + y₂) := hp1.symm.trans hp2
    cases hcontra
  disjointWriteWrite c₁ c₂ hc₁ hc₂ hne p hw₁ hw₂ := by
    obtain ⟨x₁, y₁, hx₁, hy₁, rfl⟩ := tileInBounds_2d_elim hc₁
    obtain ⟨x₂, y₂, hx₂, hy₂, rfl⟩ := tileInBounds_2d_elim hc₂
    have hp1 : p = (true, x₁ * 3 + y₁) := hw₁
    have hp2 : p = (true, x₂ * 3 + y₂) := hw₂
    have heq : x₁ * 3 + y₁ = x₂ * 3 + y₂ := (Prod.mk.inj (hp1.symm.trans hp2)).2
    have hxy : x₁ = x₂ ∧ y₁ = y₂ := by omega
    exact hne (by rw [hxy.1, hxy.2])

/-- Unsigned (#1552, #102 Q3 (b)). Block-major persistent launch on `cfg2D` equals plain grid
launch for any initial state `s`. -/
theorem pos2D_blockMajor_eq_plainGrid (s : Cell → Nat) :
    runSteps copyTile2D (persistentBlockMajorTiles cfg2D) s =
      runSteps copyTile2D (domainTiles [2, 3]) s :=
  runPersistent_eq_plainGrid_of_disjointFootprints cfg2D copyTile2D copyReads2D copyWrites2D
    cfg2D_valid (List.Perm.refl _) copyTile2D_disjointFootprints s

/-- Unsigned (#1552, #102 Q3 (b)). Wave-major persistent launch on `cfg2D` equals plain grid
launch for any initial state `s`. -/
theorem pos2D_waveMajor_eq_plainGrid (s : Cell → Nat) :
    runSteps copyTile2D (persistentWaveMajorTiles cfg2D) s =
      runSteps copyTile2D (domainTiles [2, 3]) s :=
  runPersistent_eq_plainGrid_of_disjointFootprints cfg2D copyTile2D copyReads2D copyWrites2D
    cfg2D_valid (persistentWaveMajorTiles_perm_blockMajor cfg2D cfg2D_valid)
    copyTile2D_disjointFootprints s

private def interleaved2D : List (List Nat) :=
  [[0, 0], [0, 1], [1, 0], [0, 2], [1, 1], [1, 2]]

/-- Unsigned (#1552, #102 Q3 (b)). Arbitrary valid interleaving of the two persistent blocks'
loops also equals the plain grid launch. -/
theorem pos2D_interleaved_eq_plainGrid (s : Cell → Nat) :
    runSteps copyTile2D interleaved2D s = runSteps copyTile2D (domainTiles [2, 3]) s :=
  runPersistent_of_perm cfg2D copyTile2D cfg2D_valid (by decide)
    (tileIndependent_of_disjointFootprints copyTile2D_disjointFootprints) s

private def init2D : Cell → Nat
  | (false, i) => 10 * (i + 1)
  | (true, _) => 0

private def readOut (n : Nat) (s : Cell → Nat) : List Nat :=
  (List.range n).map fun i => s (true, i)

/-- Unsigned (#1552, #102 Q3 (b)). Concrete output witness for `cfg2D`: block-major, wave-major,
and plain grid all produce `[10, 20, 30, 40, 50, 60]` on `B[0..5]`. -/
theorem pos2D_concrete_outputs :
    readOut 6 (runSteps copyTile2D (persistentBlockMajorTiles cfg2D) init2D) =
      [10, 20, 30, 40, 50, 60] ∧
    readOut 6 (runSteps copyTile2D (persistentWaveMajorTiles cfg2D) init2D) =
      [10, 20, 30, 40, 50, 60] ∧
    readOut 6 (runSteps copyTile2D (domainTiles [2, 3]) init2D) =
      [10, 20, 30, 40, 50, 60] := by
  decide

/-- Every in-domain tile reads its own input cell. -/
theorem copyReads2D_nonempty (c : List Nat) (h : TileInBounds [2, 3] c) :
    ∃ p, copyReads2D c p := by
  obtain ⟨x, y, _, _, rfl⟩ := tileInBounds_2d_elim h
  exact ⟨(false, x * 3 + y), rfl⟩

/-- Changing A[5] alone reaches B[5] in the two-block launch. -/
theorem pos2D_input_matters :
    let changed := fun p => if p == (false, 5) then 77 else init2D p
    readOut 6 (runSteps copyTile2D (persistentBlockMajorTiles cfg2D) init2D) =
      [10, 20, 30, 40, 50, 60] ∧
    readOut 6 (runSteps copyTile2D (persistentBlockMajorTiles cfg2D) changed) =
      [10, 20, 30, 40, 50, 77] := by
  decide

/-! ## 1D (`[5]`) and 3D (`[2, 2, 3]`) positive witnesses -/

private def cfg1D : PersistentConfig := ⟨[5], 2, 2⟩
private def cfg3D : PersistentConfig := ⟨[2, 2, 3], 2, 2⟩

#guard cfg1D.effGroupSize == 2
#guard cfg1D.groupedDomain == [3, 2]
#guard cfg1D.paddedDomainSize == 6
#guard cfg1D.numWaves == 3
#guard persistentVisit? cfg1D 1 2 == none
#guard blockTiles cfg1D 0 == [[0], [2], [4]]
#guard blockTiles cfg1D 1 == [[1], [3]]
#guard persistentBlockMajorTiles cfg1D == [[0], [2], [4], [1], [3]]
#guard persistentWaveMajorTiles cfg1D == [[0], [1], [2], [3], [4]]

#guard cfg3D.effGroupSize == 2
#guard cfg3D.groupedDomain == [2, 2, 2, 2]
#guard cfg3D.paddedDomainSize == 16
#guard cfg3D.numWaves == 8
#guard (domainTiles [2, 2, 3]).length == 12
#guard (persistentBlockMajorTiles cfg3D).length == 12
#guard (persistentWaveMajorTiles cfg3D).length == 12
#guard persistentVisit? cfg3D 1 4 == none
#guard persistentVisit? cfg3D 1 5 == none
#guard persistentVisit? cfg3D 1 6 == none
#guard persistentVisit? cfg3D 1 7 == none

private theorem cfg1D_valid : cfg1D.Valid := by
  refine ⟨by decide, ?_, by decide⟩
  intro d hd
  simp only [cfg1D, List.mem_cons, List.not_mem_nil, or_false] at hd
  subst hd; omega

private theorem cfg3D_valid : cfg3D.Valid := by
  refine ⟨by decide, ?_, by decide⟩
  intro d hd
  simp only [cfg3D, List.mem_cons, List.not_mem_nil, or_false] at hd
  rcases hd with rfl | rfl | rfl <;> omega

private def copyTile1D (c : List Nat) (s : Cell → Nat) : Cell → Nat :=
  match c with
  | [x] => fun p => if p == (true, x) then s (false, x) else s p
  | _ => s

private def copyTile3D (c : List Nat) (s : Cell → Nat) : Cell → Nat :=
  match c with
  | [x, y, z] =>
    let idx := (x * 2 + y) * 3 + z
    fun p => if p == (true, idx) then s (false, idx) else s p
  | _ => s

private theorem copyTile1D_independent : TileIndependent copyTile1D [5] := by
  intro c₁ c₂ hc₁ hc₂ hne s
  cases hc₁ with
  | @cons _ x₁ _ _ _ hnil₁ =>
    cases hnil₁
    cases hc₂ with
    | @cons _ x₂ _ _ _ hnil₂ =>
      cases hnil₂
      funext p
      have hneq : x₁ ≠ x₂ := fun h => hne (by rw [h])
      simp only [copyTile1D]
      split <;> split <;> simp_all

private theorem copyTile3D_independent : TileIndependent copyTile3D [2, 2, 3] := by
  intro c₁ c₂ hc₁ hc₂ hne s
  cases hc₁ with
  | @cons _ x₁ _ _ hx₁ h1 =>
    cases h1 with
    | @cons _ y₁ _ _ hy₁ h2 =>
      cases h2 with
      | @cons _ z₁ _ _ hz₁ h3 =>
        cases h3
        cases hc₂ with
        | @cons _ x₂ _ _ hx₂ h4 =>
          cases h4 with
          | @cons _ y₂ _ _ hy₂ h5 =>
            cases h5 with
            | @cons _ z₂ _ _ hz₂ h6 =>
              cases h6
              funext p
              have hidx_ne : (x₁ * 2 + y₁) * 3 + z₁ ≠ (x₂ * 2 + y₂) * 3 + z₂ := by
                intro heq
                have hxyz : x₁ = x₂ ∧ y₁ = y₂ ∧ z₁ = z₂ := by omega
                exact hne (by rw [hxyz.1, hxyz.2.1, hxyz.2.2])
              simp only [copyTile3D]
              split <;> split <;> simp_all

/-- Unsigned (#1552, #102 Q3 (b)). 1D positive equivalence (`domain = [5]`, `wave_size = 2`,
`group_size = 2`): both block-major and wave-major persistent launches match the plain grid
and produce `[10, 20, 30, 40, 50]`. -/
theorem pos1D_persistent_eq_plainGrid (s : Cell → Nat) :
    runSteps copyTile1D (persistentBlockMajorTiles cfg1D) s =
      runSteps copyTile1D (domainTiles [5]) s ∧
    runSteps copyTile1D (persistentWaveMajorTiles cfg1D) s =
      runSteps copyTile1D (domainTiles [5]) s :=
  ⟨runPersistentBlockMajor_eq_plainGrid cfg1D copyTile1D cfg1D_valid copyTile1D_independent s,
   runPersistentWaveMajor_eq_plainGrid cfg1D copyTile1D cfg1D_valid copyTile1D_independent s⟩

theorem pos1D_concrete_outputs :
    readOut 5 (runSteps copyTile1D (persistentBlockMajorTiles cfg1D) init2D) =
      [10, 20, 30, 40, 50] ∧
    readOut 5 (runSteps copyTile1D (persistentWaveMajorTiles cfg1D) init2D) =
      [10, 20, 30, 40, 50] ∧
    readOut 5 (runSteps copyTile1D (domainTiles [5]) init2D) =
      [10, 20, 30, 40, 50] := by
  decide

/-- Unsigned (#1552, #102 Q3 (b)). 3D positive equivalence (`domain = [2, 2, 3]`, `wave_size = 2`,
`group_size = 2`): both block-major and wave-major persistent launches match the plain grid. -/
theorem pos3D_persistent_eq_plainGrid (s : Cell → Nat) :
    runSteps copyTile3D (persistentBlockMajorTiles cfg3D) s =
      runSteps copyTile3D (domainTiles [2, 2, 3]) s ∧
    runSteps copyTile3D (persistentWaveMajorTiles cfg3D) s =
      runSteps copyTile3D (domainTiles [2, 2, 3]) s :=
  ⟨runPersistentBlockMajor_eq_plainGrid cfg3D copyTile3D cfg3D_valid copyTile3D_independent s,
   runPersistentWaveMajor_eq_plainGrid cfg3D copyTile3D cfg3D_valid copyTile3D_independent s⟩

theorem pos3D_concrete_outputs :
    readOut 12 (runSteps copyTile3D (persistentBlockMajorTiles cfg3D) init2D) =
      [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120] ∧
    readOut 12 (runSteps copyTile3D (persistentWaveMajorTiles cfg3D) init2D) =
      [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120] ∧
    readOut 12 (runSteps copyTile3D (domainTiles [2, 2, 3]) init2D) =
      [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120] := by
  decide

/-! ## Negative witness (`domain = [2, 3]`, `wave_size = 2`, `group_size = 2`) -/

/-- A tile-dependent body: tile `[0, 2]` writes `1` to cell `0`, tile `[1, 0]` writes `2` to
cell `0`, and every other tile is a no-op. In plain row-major order `[0, 2]` runs before `[1, 0]`
(ending in `2`); under both block-major and wave-major persistent schedules, grouping swaps them
so `[1, 0]` runs before `[0, 2]` (ending in `1`). -/
private def conflictTile2D (c : List Nat) (s : Nat → Nat) : Nat → Nat :=
  if c == [0, 2] then fun p => if p == 0 then 1 else s p
  else if c == [1, 0] then fun p => if p == 0 then 2 else s p
  else s

/-- Unsigned (#1552, #102 Q3 (b)). `conflictTile2D` violates `TileIndependent` on `[2, 3]`. -/
theorem neg2D_not_tileIndependent : ¬ TileIndependent conflictTile2D [2, 3] := by
  intro hind
  have hcomm := hind [0, 2] [1, 0] (by decide) (by decide) (by decide) (fun _ => 0)
  have h0 := congrFun hcomm 0
  simp [conflictTile2D] at h0

/-- Unsigned (#1552, #102 Q3 (b)). Concrete values: both persistent launches end with `1` in
cell `0`, whereas plain grid execution ends with `2`. -/
theorem neg2D_concrete_values :
    runSteps conflictTile2D (persistentBlockMajorTiles cfg2D) (fun _ => 0) 0 = 1 ∧
    runSteps conflictTile2D (persistentWaveMajorTiles cfg2D) (fun _ => 0) 0 = 1 ∧
    runSteps conflictTile2D (domainTiles [2, 3]) (fun _ => 0) 0 = 2 := by
  decide

/-- Unsigned (#1552, #102 Q3 (b)). Without `TileIndependent`, block-major persistent execution
differs from plain grid execution (`1 ≠ 2`). -/
theorem neg2D_blockMajor_ne_plainGrid :
    runSteps conflictTile2D (persistentBlockMajorTiles cfg2D) (fun _ => 0) ≠
      runSteps conflictTile2D (domainTiles [2, 3]) (fun _ => 0) := by
  intro heq
  have h0 := congrFun heq 0
  have ⟨h1, _, h2⟩ := neg2D_concrete_values
  rw [h1, h2] at h0
  omega

/-- Unsigned (#1552, #102 Q3 (b)). Without `TileIndependent`, wave-major persistent execution
differs from plain grid execution (`1 ≠ 2`). -/
theorem neg2D_waveMajor_ne_plainGrid :
    runSteps conflictTile2D (persistentWaveMajorTiles cfg2D) (fun _ => 0) ≠
      runSteps conflictTile2D (domainTiles [2, 3]) (fun _ => 0) := by
  intro heq
  have h0 := congrFun heq 0
  have ⟨_, h1, h2⟩ := neg2D_concrete_values
  rw [h1, h2] at h0
  omega

/-! ## Axiom and trust-assumption audits -/

#axiomsClean rem_lt_paddedDomainSize_of_lastCoord_lt
#axiomsClean lastCoord_lt_iff_guarded
#axiomsClean persistentVisit?_eq_guarded
#axiomsClean mem_domainTiles_iff
#axiomsClean nodup_domainTiles
#axiomsClean encodePersistentTile_bounds
#axiomsClean persistentVisit?_encode
#axiomsClean encode_persistentVisit?
#axiomsClean persistentBlockMajorTiles_perm
#axiomsClean persistentWaveMajorTiles_perm
#axiomsClean persistentWaveMajorTiles_perm_blockMajor
#axiomsClean tileIndependent_of_disjointFootprints
#axiomsClean runPersistent_of_perm
#axiomsClean runPersistentBlockMajor_eq_plainGrid
#axiomsClean runPersistentWaveMajor_eq_plainGrid
#axiomsClean runPersistent_eq_plainGrid_of_disjointFootprints
#axiomsClean decode_persistent_stmt_eq_cfg2D
#axiomsClean pos2D_blockMajor_eq_plainGrid
#axiomsClean pos2D_waveMajor_eq_plainGrid
#axiomsClean pos2D_interleaved_eq_plainGrid
#axiomsClean pos2D_concrete_outputs
#axiomsClean copyReads2D_nonempty
#axiomsClean pos2D_input_matters
#axiomsClean pos1D_persistent_eq_plainGrid
#axiomsClean pos1D_concrete_outputs
#axiomsClean pos3D_persistent_eq_plainGrid
#axiomsClean pos3D_concrete_outputs
#axiomsClean neg2D_not_tileIndependent
#axiomsClean neg2D_concrete_values
#axiomsClean neg2D_blockMajor_ne_plainGrid
#axiomsClean neg2D_waveMajor_ne_plainGrid

#print_trust_assumptions rem_lt_paddedDomainSize_of_lastCoord_lt
#print_trust_assumptions persistentVisit?_eq_guarded
#print_trust_assumptions persistentBlockMajorTiles_perm
#print_trust_assumptions persistentWaveMajorTiles_perm
#print_trust_assumptions runPersistent_of_perm
#print_trust_assumptions runPersistentBlockMajor_eq_plainGrid
#print_trust_assumptions runPersistentWaveMajor_eq_plainGrid
#print_trust_assumptions runPersistent_eq_plainGrid_of_disjointFootprints
#print_trust_assumptions pos2D_blockMajor_eq_plainGrid
#print_trust_assumptions pos2D_waveMajor_eq_plainGrid
#print_trust_assumptions copyReads2D_nonempty
#print_trust_assumptions pos2D_input_matters
#print_trust_assumptions pos1D_persistent_eq_plainGrid
#print_trust_assumptions pos3D_persistent_eq_plainGrid
#print_trust_assumptions neg2D_not_tileIndependent
#print_trust_assumptions neg2D_blockMajor_ne_plainGrid
#print_trust_assumptions neg2D_waveMajor_ne_plainGrid

end TileLangPersistentTests
