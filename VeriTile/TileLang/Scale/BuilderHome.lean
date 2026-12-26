import VeriTile.TileLang.Scale.WalkFootprint
import VeriTile.TileLang.Exec.ThreadFill

/-! UNSIGNED (#2804, for K27 #2597). `BuilderHome` for every entry of `Ops.threadLibraryAt` and
`Ops.libraryAt`.

`WalkFootprint` keeps `ContractsHome symm ctx lib` as a premise and reduces it, through
`contractsHome_of_builders`, to one `BuilderHome` fact per library entry. This module proves
those facts. It adds lemmas only; no definition changes.

Every builder resolves its buffer operands from the names in scope: a bound buffer
(`List.lookup`), or a slice of one (`Region.select`). A resolved operand keeps the space and
region name of the bound buffer (`Expr.select_base`), and every footprint cell of every contract
is a cell, an `addrAt` or a `pointAddr` of a resolved operand, which keep them too. Since
`AccessibleAt` depends on nothing else (`Expr.accessibleAt_of_base`), every footprint cell is
accessible when the names are `Home`. No builder reads or writes a buffer that is not one of its
operands.

- Operands: `lookup_home`, `regionOperand_home`, `copyOperand_home`, `copySide_home`,
  `gemmOperand_home`.
- Footprint shapes: `writeContract_home` (A5.5 contracts), `update_home` (A5.2/A5.3 contracts).
- Builders: `threadFillBuilder_home`, `threadClearBuilder_home`, `threadCopyBuilder_home` (F10),
  `copyBuilder_home`, `syncWarp_home`, `gemmBuilder_home`, `reduceBuilder_home`,
  `cumsumBuilder_home`, `fillBuilder_home`, `clearBuilder_home`, and the TileScale wrapper
  `scaleBuilder_home`.
- Libraries: `libraryAt_builderHome`, `threadLibraryAt_builderHome`, and
  `threadLibraryAt_contractsHome`, `libraryAt_contractsHome`, which discharge `ContractsHome`. -/

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist Expr

section
variable {symm : Triton.RegionName → Bool} {a : Agent}

private theorem ok_of_bind_const' {α β : Type} {x : Except String α} {y : Except String β} {k : β}
    (h : (x >>= fun _ => y) = .ok k) : y = .ok k := by
  cases x with
  | error e => cases h
  | ok _ => exact h

/-- UNSIGNED (#2804). A buffer bound in `Home` names has an accessible base. -/
theorem lookup_home {names : List (Name × Scalar)} (hs : Home symm a names) {n : Name}
    {r : Region} (h : names.lookup n = some (.region r)) : AccessibleAt symm a r.base := by
  induction names with
  | nil => simp at h
  | cons x xs ih =>
    obtain ⟨k, w⟩ := x
    simp only [List.lookup] at h
    split at h
    · cases h; exact hs k r (by simp)
    · exact ih (fun m q hm => hs m q (by simp [hm])) h

/-- UNSIGNED (#2804). A selected view of an accessible buffer has an accessible base. -/
theorem select_home {v d : Region} {subs : List Subscript} (hv : AccessibleAt symm a v.base)
    (h : v.select subs = .ok d) : AccessibleAt symm a d.base :=
  accessibleAt_of_base (select_base h).1 (select_base h).2 hv

theorem addrAt_home {r : Region} (h : AccessibleAt symm a r.base) (idx : List Nat) :
    AccessibleAt symm a (r.addrAt idx) :=
  accessibleAt_of_base rfl rfl h

theorem pointAddr_home {r : Region} (h : AccessibleAt symm a r.base) (idx : List Nat) :
    AccessibleAt symm a (r.pointAddr idx) :=
  accessibleAt_of_base rfl rfl h

/-- UNSIGNED (#2804). Every cell of a region with an accessible base is accessible. -/
theorem cells_home {r : Region} (h : AccessibleAt symm a r.base) {p : Addr} (hp : p ∈ r.cells) :
    AccessibleAt symm a p := by
  obtain ⟨_, _, hd, rfl⟩ := hp
  exact select_home h hd

theorem regionCells_home {r : Region} (h : AccessibleAt symm a r.base) {p : Addr}
    (hp : p ∈ Ops.regionCells r) : AccessibleAt symm a p := by
  obtain ⟨o, -, rfl⟩ := hp
  exact pointAddr_home h o

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- UNSIGNED (#2804). The A5.5 buffer operand resolves to a buffer bound in the names. -/
theorem regionOperand_home {names : List (Name × Scalar)} (hs : Home symm a names)
    {v : Option Value} {r : Region} (h : regionOperand names v = .ok r) :
    AccessibleAt symm a r.base := by
  revert h
  unfold_private VeriTile.TileLang.Ops.Reduce VeriTile.TileLang.Ops.regionOperand
  intro h
  split at h
  · split at h
    · cases h; exact lookup_home hs ‹_›
    · cases h
  · cases h

open private copyOperand from VeriTile.TileLang.Exec.Library in
/-- UNSIGNED (#2804). A copy operand is a bound buffer or a slice of one. -/
theorem copyOperand_home {names : List (Name × Scalar)} (hs : Home symm a names)
    {v : Option Value} {r : Region} (h : copyOperand names v = .ok r) :
    AccessibleAt symm a r.base := by
  revert h
  unfold_private VeriTile.TileLang.Exec.Library VeriTile.TileLang.Ops.copyOperand
  intro h
  split at h
  · split at h
    · cases h; exact lookup_home hs ‹_›
    · cases h
  · split at h
    · obtain ⟨_, -, h⟩ := bind_ok h
      exact select_home (lookup_home hs ‹_›) h
    · cases h
  · cases h

open private copyOperand from VeriTile.TileLang.Exec.Library in
/-- UNSIGNED (#2804). A side of `T.copy`, also a tile origin selected from a bound buffer. -/
theorem copySide_home {names : List (Name × Scalar)} (hs : Home symm a names) {mode : Mode}
    {arg other : Option Value} {r : Region} (h : Ops.copySide mode names arg other = .ok r) :
    AccessibleAt symm a r.base := by
  unfold Ops.copySide at h
  repeat' split at h
  all_goals (try dsimp only at h)
  all_goals (try simp only [pure_bind] at h)
  all_goals first
    | exact copyOperand_home hs h
    | (obtain ⟨_, -, h⟩ := bind_ok h
       obtain ⟨buf, hb, h⟩ := bind_ok h
       obtain ⟨_, -, h⟩ := bind_ok h
       obtain ⟨_, hd, h⟩ := bind_ok h
       cases h
       exact select_home (copyOperand_home hs hb) hd)

/-- UNSIGNED (#2804). A GEMM operand is a bound buffer or a slice of one. -/
theorem gemmOperand_home {names : List (Name × Scalar)} (hs : Home symm a names)
    {v : Option Value} {r : Region} {alloc : List Nat}
    (h : Ops.gemmOperand names v = .ok (r, alloc)) : AccessibleAt symm a r.base := by
  unfold Ops.gemmOperand at h
  split at h
  · split at h
    · cases h; exact lookup_home hs ‹_›
    · cases h
  · split at h
    · obtain ⟨_, -, h⟩ := bind_ok h
      obtain ⟨_, hd, h⟩ := bind_ok h
      cases h
      exact select_home (lookup_home hs ‹_›) hd
    · cases h
  · cases h

/-- UNSIGNED (#2804). An A5.5 write contract whose read and write sets are accessible. -/
theorem writeContract_home {ag : Agent} {ok : Prop} [Decidable ok] {R W : Set Addr}
    {g : (Addr → VeriTile.Triton.MemCell) → Addr → VeriTile.Triton.MemCell}
    (hR : ∀ p ∈ R, AccessibleAt symm a p) (hW : ∀ p ∈ W, AccessibleAt symm a p) (σ : DistState) :
    ∀ p ∈ (Ops.writeContract ag ok R W g).reads σ ∪ (Ops.writeContract ag ok R W g).writes σ,
      AccessibleAt symm a p := by
  rintro p (hp | hp)
  · exact hR p hp
  · exact hW p hp

/-- UNSIGNED (#2804). An A5.2/A5.3 update contract whose reads and written cells are
accessible. -/
theorem update_home {ι : Type} {ag : Agent} {pre : Prop} [Decidable pre] {R : Set Addr}
    {js : List ι} {dst : ι → Addr} {val : DistState → ι → VeriTile.Triton.MemCell}
    (hR : ∀ p ∈ R, AccessibleAt symm a p) (hW : ∀ j ∈ js, AccessibleAt symm a (dst j))
    (σ : DistState) :
    ∀ p ∈ (Ops.Contract.update ag pre R js dst val).reads σ ∪
        (Ops.Contract.update ag pre R js dst val).writes σ, AccessibleAt symm a p := by
  rintro p (hp | hp)
  · exact hR p hp
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
    exact hW j hj

end

/-! ## Builders -/

section
variable {symm : Triton.RegionName → Bool} {a : Agent}

private theorem threadFillFor_home {plan : Ops.FillPlan} {buffer : Region}
    {value : VeriTile.Triton.MemCell} {k : Ops.Contract} (hb : AccessibleAt symm a buffer.base)
    (h : Ops.threadFillFor plan a buffer value = .ok k) (σ : DistState) :
    ∀ p ∈ k.reads σ ∪ k.writes σ, AccessibleAt symm a p := by
  unfold Ops.threadFillFor at h
  split at h <;> cases h
  · exact writeContract_home (by simp) (fun p hp => cells_home hb hp) σ
  all_goals
    refine writeContract_home (by simp) (fun p hp => ?_) σ
    obtain ⟨o, -, -, rfl⟩ := Ops.mem_fillShare.1 hp
    exact addrAt_home hb o

open private regionOperand fillValue from VeriTile.TileLang.Ops.Reduce in
/-- UNSIGNED (#2804). F10 `T.fill`: the thread's share lies in the buffer operand. -/
theorem threadFillBuilder_home (plan : Ops.FillPlan) :
    BuilderHome symm a (Ops.threadFillBuilder plan) := by
  intro names c k hs h
  simp only [Ops.threadFillBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  exact threadFillFor_home (regionOperand_home hs hbuf) h

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- UNSIGNED (#2804). F10 `T.clear`: the thread's share lies in the buffer operand. -/
theorem threadClearBuilder_home (plan : Ops.FillPlan) :
    BuilderHome symm a (Ops.threadClearBuilder plan) := by
  intro names c k hs h
  simp only [Ops.threadClearBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := bind_ok h
  exact threadFillFor_home (regionOperand_home hs hbuf) h

/-- UNSIGNED (#2804). A5.2 `T.copy`: it reads the source cells and writes destination cells. -/
theorem copyBuilder_home (mode : Mode) (R : VeriTile.Triton.RoundingModel) :
    BuilderHome symm a (Ops.copyBuilder mode R) := by
  intro names c k hs h
  simp only [Ops.copyBuilder] at h
  split at h
  · cases h
  simp only [pure_bind] at h
  obtain ⟨src, hsrc, h⟩ := bind_ok h
  obtain ⟨dst, hdst, h⟩ := bind_ok h
  split at h
  · cases h
  cases h
  exact update_home (fun p hp => cells_home (copySide_home hs hsrc) hp)
    (fun j _ => addrAt_home (copySide_home hs hdst) _)

/-- UNSIGNED (#2804). F10 `T.copy`: the thread's share, the A5.2 copy, or a refusal. -/
theorem threadCopyBuilder_home (plan : Ops.FillPlan) (mode : Mode)
    (R : VeriTile.Triton.RoundingModel) : BuilderHome symm a (Ops.threadCopyBuilder plan mode R) := by
  intro names c k hs h
  simp only [Ops.threadCopyBuilder] at h
  obtain ⟨src, hsrc, h⟩ := bind_ok h
  obtain ⟨dst, hdst, h⟩ := bind_ok h
  split at h
  · obtain ⟨_, -, h⟩ := bind_ok h
    cases h
    refine update_home (fun p hp => ?_) (fun j _ => addrAt_home (copySide_home hs hdst) _)
    obtain ⟨j, -, rfl⟩ := hp
    exact addrAt_home (copySide_home hs hsrc) _
  · split at h
    · cases h
    · split at h
      · cases h
      · exact copyBuilder_home mode R names c k hs h

/-- UNSIGNED (#2804). `T.sync_warp` reads and writes nothing. -/
theorem syncWarp_home : BuilderHome symm a fun a _ _ => .ok (Ops.syncWarpContract a) := by
  intro names c k _ h σ p hp
  cases h
  simp [Ops.syncWarpContract] at hp

/-- UNSIGNED (#2804). A5.3-b `T.gemm`: it reads `A`, `B`, `C` and writes `C`. -/
theorem gemmBuilder_home (support : Ops.GemmSupport) :
    BuilderHome symm a (Ops.gemmBuilder support) := by
  intro names c k hs h
  simp only [Ops.gemmBuilder] at h
  obtain ⟨⟨A, _⟩, hA, h⟩ := bind_ok h
  obtain ⟨⟨B, _⟩, hB, h⟩ := bind_ok h
  obtain ⟨⟨C, _⟩, hC, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  cases h
  have hA := gemmOperand_home hs hA
  have hB := gemmOperand_home hs hB
  have hC := gemmOperand_home hs hC
  refine update_home (fun p hp => ?_) (fun j _ => addrAt_home hC j)
  rcases hp with (hp | hp) | hp
  · exact cells_home hA hp
  · exact cells_home hB hp
  · exact cells_home hC hp

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- UNSIGNED (#2804). A5.5 `T.reduce_<kind>`: it reads `buffer` (and `out` without `clear`)
and writes `out`. -/
theorem reduceBuilder_home (kind : Ops.ReduceKind) :
    BuilderHome symm a (Ops.reduceBuilder kind) := by
  intro names c k hs h
  simp only [Ops.reduceBuilder] at h
  obtain ⟨src, hsrc, h⟩ := bind_ok h
  obtain ⟨dst, hdst, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  cases h
  have hsrc := regionOperand_home hs hsrc
  have hdst := regionOperand_home hs hdst
  refine writeContract_home (fun p hp => ?_) (fun p hp => regionCells_home hdst hp)
  obtain ⟨o, -, ⟨j, -, rfl⟩ | ⟨-, rfl⟩⟩ := hp
  · exact pointAddr_home hsrc _
  · exact pointAddr_home hdst _

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- UNSIGNED (#2804). A5.5 `T.cumsum`: it reads `src` and writes `dst`. -/
theorem cumsumBuilder_home : BuilderHome symm a Ops.cumsumBuilder := by
  intro names c k hs h
  simp only [Ops.cumsumBuilder] at h
  obtain ⟨src, hsrc, h⟩ := bind_ok h
  have hsrc := regionOperand_home hs hsrc
  split at h
  all_goals
    obtain ⟨dst, hdst, h⟩ := bind_ok h
    obtain ⟨_, -, h⟩ := bind_ok h
    obtain ⟨_, -, h⟩ := bind_ok h
    cases h
  · cases hdst
    refine writeContract_home (fun p hp => ?_) (fun p hp => regionCells_home hsrc hp)
    obtain ⟨o, -, j, -, rfl⟩ := hp
    exact pointAddr_home hsrc _
  · have hdst := regionOperand_home hs hdst
    refine writeContract_home (fun p hp => ?_) (fun p hp => regionCells_home hdst hp)
    obtain ⟨o, -, j, -, rfl⟩ := hp
    exact pointAddr_home hsrc _

open private regionOperand fillValue from VeriTile.TileLang.Ops.Reduce in
/-- UNSIGNED (#2804). A5.5 `T.fill`: it writes the buffer's cells. -/
theorem fillBuilder_home : BuilderHome symm a Ops.fillBuilder := by
  intro names c k hs h
  simp only [Ops.fillBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := bind_ok h
  obtain ⟨_, -, h⟩ := bind_ok h
  cases h
  exact writeContract_home (by simp) (fun p hp => cells_home (regionOperand_home hs hbuf) hp)

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- UNSIGNED (#2804). A5.5 `T.clear`: it writes the buffer's cells. -/
theorem clearBuilder_home : BuilderHome symm a Ops.clearBuilder := by
  intro names c k hs h
  simp only [Ops.clearBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := bind_ok h
  cases h
  unfold Ops.clearContract
  exact writeContract_home (by simp) (fun p hp => cells_home (regionOperand_home hs hbuf) hp)

open private scaleBuilder from VeriTile.TileLang.Exec.Library in
/-- UNSIGNED (#2804). The TileScale source checks build nothing; the wrapped builder does. -/
theorem scaleBuilder_home {B : Ops.Builder} (hB : BuilderHome symm a B) :
    BuilderHome symm a (scaleBuilder B) := by
  intro names c k hs h
  apply hB names c k hs
  simp only [scaleBuilder] at h
  split at h <;> exact ok_of_bind_const' h

/-- UNSIGNED (#2804). Every entry of the pinned library (`Ops.libraryAt`) is `BuilderHome`. -/
theorem libraryAt_builderHome (mode : Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (n : Name) (B : Ops.Builder)
    (h : Ops.libraryAt mode support R n = some B) : BuilderHome symm a B := by
  have hlib : ∀ B, (Ops.gemmLibrary support n <|> Ops.reduceLibrary n) = some B →
      BuilderHome symm a B := by
    intro B hB
    cases hg : Ops.gemmLibrary support n with
    | some G =>
      rw [hg] at hB; cases hB
      unfold Ops.gemmLibrary at hg; split at hg <;> cases hg
      exact gemmBuilder_home support
    | none =>
      rw [hg] at hB
      change Ops.reduceLibrary n = some B at hB
      unfold Ops.reduceLibrary at hB
      split at hB <;> cases hB
      all_goals first
        | exact reduceBuilder_home _
        | exact cumsumBuilder_home
        | exact fillBuilder_home
        | exact clearBuilder_home
  unfold Ops.libraryAt at h
  split at h
  · cases h; exact copyBuilder_home mode R
  · cases h; exact syncWarp_home
  · cases hb : (Ops.gemmLibrary support n <|> Ops.reduceLibrary n) with
    | none => rw [hb] at h; cases h
    | some G =>
      rw [hb] at h
      cases h
      split
      · exact scaleBuilder_home (hlib G hb)
      · exact hlib G hb

/-- UNSIGNED (#2804). Every entry of the per-thread library (`Ops.threadLibraryAt`) is
`BuilderHome`. -/
theorem threadLibraryAt_builderHome (mode : Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (plan : Ops.FillPlan) (n : Name) (B : Ops.Builder)
    (h : Ops.threadLibraryAt mode support R plan n = some B) : BuilderHome symm a B := by
  unfold Ops.threadLibraryAt at h
  split at h
  · cases h; exact threadFillBuilder_home plan
  · cases h; exact threadClearBuilder_home plan
  · cases h; exact threadCopyBuilder_home plan mode R
  · exact libraryAt_builderHome mode support R _ B h

end

/-- UNSIGNED (#2804). **`ContractsHome` for the per-thread library**, for every worker,
symmetric-heap predicate, mode, GEMM support, rounding model and fill plan. -/
theorem threadLibraryAt_contractsHome (symm : Triton.RegionName → Bool) (ctx : Worker)
    (mode : Mode) (support : Ops.GemmSupport) (R : VeriTile.Triton.RoundingModel)
    (plan : Ops.FillPlan) : ContractsHome symm ctx (Ops.threadLibraryAt mode support R plan) :=
  contractsHome_of_builders fun n B h => threadLibraryAt_builderHome mode support R plan n B h

/-- UNSIGNED (#2804). `ContractsHome` for the pinned library. -/
theorem libraryAt_contractsHome (symm : Triton.RegionName → Bool) (ctx : Worker) (mode : Mode)
    (support : Ops.GemmSupport) (R : VeriTile.Triton.RoundingModel) :
    ContractsHome symm ctx (Ops.libraryAt mode support R) :=
  contractsHome_of_builders fun n B h => libraryAt_builderHome mode support R n B h

end VeriTile.TileLang.Exec
