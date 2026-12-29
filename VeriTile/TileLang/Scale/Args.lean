import VeriTile.TileLang.Exec.Cta
import VeriTile.TileLang.Scale.Mem
import VeriTile.Dist.Frontend.SignalRegion

/-! Per-agent TileScale launch arguments, rank/thread queries, `T.address_of`
resolution, and symmetric-heap peer remapping (#2595, sub-step 2.2).

Downstream sub-steps (2.4 cursor, 2.5 `agentProgram`/`Launch`, 2.6 adequacy,
2.7 `one_shot` pilot) import `VeriTile.TileLang.Scale.Args` directly without
modifying `VeriTile/TileLang.lean` or any frozen definition.

## Fixed in this model / scope disclosure
- **World and block geometry:** Concrete specialized `numRanks`, 1D–3D `grid`
  extents, and 3D `threads` extents (padded with `1` as in `Program.kernelContext`),
  all bounded below `2^31` so rank, block, and thread queries fit in TileLang's
  signed `int32` scalar carrier without wrapping.
- **Queries covered:** `T.get_rank`, `T.get_num_ranks`, `T.get_thread_binding`,
  `T.get_thread_extent`, `T.get_thread_bindings`, `T.get_thread_extents`,
  `T.get_block_binding`, `T.get_block_extent`, `T.get_block_bindings`,
  `T.get_block_extents`, `T.get_lane_idx`, `T.get_warp_idx`, and
  `T.get_warp_idx_sync` (with CUDA warp size 32 and x-fastest linear thread
  index `tx + nx * (ty + ny * tz)`). TileScale 71e71457 uses `T.get_rank()` /
  `T.get_num_ranks()` rather than separate PE-query names.
- **`T.address_of` and slices:** `evalAddressOf` follows `Program.accepted`
  (single indexed cell `T.address_of(buf[i_0, ..., i_{k-1}])`, no slices, no
  unindexed buffer names) using `Expr.Region.select` with full bounds and rank
  checking. `evalRegionOperand` resolves whole buffers and sliced views
  (`buf[lo:hi, ...]`) for copy/multimem operands.
- **Peer remapping:** `mapPeerAddr` / `mapPeerRegion` enforce `dstRank < numRanks`,
  local `.global args.rank` space, and `args.symmetric region = true`, delegating
  to S1's `VeriTile.Dist.symmAt`. `resolvePeAddr` / `resolvePeRegion` also handle
  TileScale's omitted / `-1` local-PE convention without remapping.
- **Deferred to later sub-steps:** Cursor stepping and `while` loops belong to
  sub-steps 2.4–2.6; full `one_shot` S4 `Launch` construction and equivalence
  belong to sub-step 2.7. -/
namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Frontend
open VeriTile.Triton (MemCell RegionName RoundingModel TileDType)

/-- CUDA warp width used for `warpIdx` and `laneIdx`. -/
def warpSize : Nat := 32

/-- Signed int32 upper bound (`2^31`), matching `VeriTile.TileLang.Expr`. -/
def int32Limit : Nat := 2^31

/-! ## 1. `ScaleArgs` structure and validation -/

/-- #2804 P11. A name the lowering reserves for its own state: one of its components begins
with `#`. This covers every internal name the TileScale lowering introduces (`SyncCut.phaseName`,
`SyncCut.threadsName`, `BlocksCut.keyName n`, `PutVecCut.cellName x`, `WarpShuffle.exchangeName`,
...). No Python identifier contains `#`, so no source binder is refused. -/
def isLoweringName : Name → Bool
  | .anonymous => Bool.false
  | .str p s => s.toList.head? == some '#' || isLoweringName p
  | .num p _ => isLoweringName p

/-- #2804 P18 follow-up. A single `Name` string component whose unescaped
`Name.toString (escape := false)` label is unambiguous: non-empty, starts with an ASCII letter,
`_`, or `#` (admitting both Python identifiers and lowering names such as `#warp_exchange`), and
contains only ASCII letters, digits, or `_`. In particular it contains no `.` (refusing `«a.b»`
vs `a.b`) and cannot start with a digit (refusing `Name.mkStr \`x "1"` vs `Name.mkNum \`x 1`);
non-ASCII and primed identifiers (such as `x'`) are also refused fail-closed. -/
def isStorageIdentPart (s : String) : Bool :=
  match s.toList with
  | [] => Bool.false
  | c :: cs =>
    (c.isAlpha || c == '_' || c == '#') &&
    cs.all fun ch => ch.isAlphanum || ch == '_'

/-- #2804 P18 follow-up. Every component of `n` is a plain `.str` storage identifier (never
`.num`, never top-level `.anonymous`, never containing `.` or starting with a digit), so
`n.toString (escape := false)` is injective on accepted names (`storageLabel_injective`). -/
def isStorageIdentName : Name → Bool
  | .anonymous => Bool.false
  | .str .anonymous s => isStorageIdentPart s
  | .str p s => isStorageIdentPart s && isStorageIdentName p
  | .num _ _ => Bool.false

/-- #2804 P18 follow-up. Fail-closed refusal when an allocation name is not a plain storage
identifier (so `escape := false` storage labels would not be guaranteed injective). -/
def invalidStorageNameRefusal : String :=
  "allocation name is not a plain storage identifier"

private theorem not_dot_mem_of_isStorageIdentPart {s : String} (h : isStorageIdentPart s = Bool.true) :
    '.' ∉ s.toList := by
  unfold isStorageIdentPart at h
  cases hs : s.toList with
  | nil => simp [hs] at h
  | cons c cs =>
    rw [hs] at h
    simp only [Bool.and_eq_true, List.all_eq_true] at h
    intro hmem
    rcases List.mem_cons.mp hmem with rfl | hmem
    · simp at h
    · have hch := h.2 '.' hmem
      simp at hch

private theorem list_append_sep_inj {α : Type} (sep : α)
    {a₁ a₂ b₁ b₂ : List α} (hb₁ : sep ∉ b₁) (hb₂ : sep ∉ b₂)
    (heq : a₁ ++ sep :: b₁ = a₂ ++ sep :: b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have hrev : b₁.reverse ++ sep :: a₁.reverse = b₂.reverse ++ sep :: a₂.reverse := by
    have := congrArg List.reverse heq
    simpa [List.reverse_append, List.append_assoc] using this
  have hrb₁ : sep ∉ b₁.reverse := by simpa using hb₁
  have hrb₂ : sep ∉ b₂.reverse := by simpa using hb₂
  have aux : ∀ {x₁ x₂ y₁ y₂ : List α}, sep ∉ x₁ → sep ∉ x₂ →
      x₁ ++ sep :: y₁ = x₂ ++ sep :: y₂ → x₁ = x₂ ∧ y₁ = y₂ := by
    intro x₁
    induction x₁ with
    | nil =>
      intro x₂ y₁ y₂ _ hx₂ h
      cases x₂ with
      | nil => cases h; exact ⟨rfl, rfl⟩
      | cons c cs =>
        cases h
        exact absurd (List.mem_cons_self ..) hx₂
    | cons c₁ cs₁ ih =>
      intro x₂ y₁ y₂ hx₁ hx₂ h
      cases x₂ with
      | nil =>
        cases h
        exact absurd (List.mem_cons_self ..) hx₁
      | cons c₂ cs₂ =>
        injection h with hc hrest
        subst hc
        obtain ⟨hcs, hy⟩ := ih
          (fun hm => hx₁ (List.mem_cons_of_mem _ hm))
          (fun hm => hx₂ (List.mem_cons_of_mem _ hm)) hrest
        exact ⟨congrArg (c₁ :: ·) hcs, hy⟩
  obtain ⟨hb, ha⟩ := aux hrb₁ hrb₂ hrev
  exact ⟨by simpa using congrArg List.reverse ha, by simpa using congrArg List.reverse hb⟩

/-- #2804 P18 follow-up. On names accepted by `isStorageIdentName`, `Name.toString (escape := false)`
is injective (ruling out both `«a.b»`/`a.b` and `x.«1»`/`x.1` collisions). -/
theorem storageLabel_injective :
    ∀ {n₁ n₂ : Name}, isStorageIdentName n₁ = Bool.true → isStorageIdentName n₂ = Bool.true →
      n₁.toString (escape := Bool.false) = n₂.toString (escape := Bool.false) → n₁ = n₂
  | .anonymous, _, h₁, _, _ => by simp [isStorageIdentName] at h₁
  | .num _ _, _, h₁, _, _ => by simp [isStorageIdentName] at h₁
  | _, .anonymous, _, h₂, _ => by simp [isStorageIdentName] at h₂
  | _, .num _ _, _, h₂, _ => by simp [isStorageIdentName] at h₂
  | .str .anonymous s₁, .str .anonymous s₂, _, _, heq => by
    change s₁ = s₂ at heq
    rw [heq]
  | .str .anonymous s₁, .str (.str p₂ s₂') s₂, h₁, h₂, heq => by
    have hs₁ : '.' ∉ s₁.toList := not_dot_mem_of_isStorageIdentPart (by simpa [isStorageIdentName] using h₁)
    have hstr : s₁ = (Name.str p₂ s₂').toString (escape := Bool.false) ++ "." ++ s₂ := heq
    have hmem : '.' ∈ s₁.toList := by
      rw [hstr]
      simp [String.toList_append]
    exact absurd hmem hs₁
  | .str (.str p₁ s₁') s₁, .str .anonymous s₂, h₁, h₂, heq => by
    have hs₂ : '.' ∉ s₂.toList := not_dot_mem_of_isStorageIdentPart (by simpa [isStorageIdentName] using h₂)
    have hstr : (Name.str p₁ s₁').toString (escape := Bool.false) ++ "." ++ s₁ = s₂ := heq
    have hmem : '.' ∈ s₂.toList := by
      rw [← hstr]
      simp [String.toList_append]
    exact absurd hmem hs₂
  | .str (.str p₁ s₁') s₁, .str (.str p₂ s₂') s₂, h₁, h₂, heq => by
    simp only [isStorageIdentName, Bool.and_eq_true] at h₁ h₂
    have hs₁ : '.' ∉ s₁.toList := not_dot_mem_of_isStorageIdentPart h₁.1
    have hs₂ : '.' ∉ s₂.toList := not_dot_mem_of_isStorageIdentPart h₂.1
    have hstr : (Name.str p₁ s₁').toString (escape := Bool.false) ++ "." ++ s₁ =
        (Name.str p₂ s₂').toString (escape := Bool.false) ++ "." ++ s₂ := heq
    have hlist :
        ((Name.str p₁ s₁').toString (escape := Bool.false)).toList ++ '.' :: s₁.toList =
        ((Name.str p₂ s₂').toString (escape := Bool.false)).toList ++ '.' :: s₂.toList := by
      have := congrArg String.toList hstr
      simpa [String.toList_append, List.append_assoc] using this
    obtain ⟨hpList, hsList⟩ := list_append_sep_inj '.' hs₁ hs₂ hlist
    have hsEq : s₁ = s₂ := String.ext_iff.mpr hsList
    have hpStr : (Name.str p₁ s₁').toString (escape := Bool.false) =
        (Name.str p₂ s₂').toString (escape := Bool.false) := String.ext_iff.mpr hpList
    have hpEq := storageLabel_injective h₁.2 h₂.2 hpStr
    rw [hpEq, hsEq]
  | .str (.num _ _) _, _, h₁, _, _ => by simp [isStorageIdentName] at h₁
  | _, .str (.num _ _) _, _, h₂, _ => by simp [isStorageIdentName] at h₂

/-- Per-agent launch and execution arguments for the TileScale front end (#2595, §2.2).
Extends the local `Exec.Context` parameters with rank/world geometry, 3D thread
coordinates, symmetric-heap membership, and signal-region metadata. -/
structure ScaleArgs where
  /-- Executing rank (`0 ≤ rank < numRanks`). -/
  rank : Rank
  /-- World size (`0 < numRanks < 2^31`). -/
  numRanks : Nat
  /-- Executing CTA (`cta.rank = rank`, `cta.pid` in bounds of `grid`). -/
  cta : Cta
  /-- Specialized grid extents (1 to 3 positive extents). -/
  grid : List Nat
  /-- Grid block binders from `with T.Kernel(...) as ...`. -/
  binders : List Name := []
  /-- Three specialized positive thread extents `[nx, ny, nz]`. -/
  threads : List Nat := [128, 1, 1]
  /-- 3D thread coordinates `[tx, ty, tz]` within `threads`. -/
  threadCoord : List Nat := [0, 0, 0]
  /-- Symmetric-heap predicate, matching `VeriTile.Dist.symmAt`. -/
  symmetric : RegionName → Bool := fun _ => Bool.false
  /-- Optional signal-region layout for typed/NVSHMEM word waits and releases. -/
  signalRegion : Addr → Option SignalRegion.Reading := fun _ => none
  /-- Global tensor and prelude buffer bindings for `rank`. -/
  tensors : List (Name × Expr.Scalar) := []
  /-- Top-level launch allocations (`T.alloc_shared`, `T.alloc_fragment`, etc.). -/
  allocs : List Allocation := []
  /-- Floating-point rounding model for local arithmetic and stores. -/
  rounding : RoundingModel := .triv
  /-- Hardware GEMM support table for local `T.gemm` contracts. -/
  support : Ops.GemmSupport
  /-- #2804. The factory captures that allocation extents may name (`Exec.captures`). -/
  consts : List (Name × Expr.Scalar) := []

namespace ScaleArgs

/-- Front-end mode is fixed to `.tileScale`. -/
def mode (_ : ScaleArgs) : Mode := .tileScale

/-- Projection to step 1's local `Exec.Context` (#2804 P18: `escape := false` keeps ASCII labels
unchanged while allowing `Unroll.scopeStop` region-name comparisons to reduce in the kernel;
labels are injective on `isStorageIdentName` — `storageLabel_injective` — not on names whose
components contain `.` or are digit strings, such as `«a.b»`/`a.b` or `x.«1»`/`x.1`). Use
`execContextChecked` (or `toExecFrame` / `valid`, which enforce `isStorageIdentName` fail-closed
on `args.allocs`) when constructing a validated launch context. -/
def execContext (args : ScaleArgs) : Exec.Context :=
  { mode := .tileScale, rounding := args.rounding, support := args.support,
    allocs := args.allocs, cta := args.cta, consts := args.consts,
    storage := fun n => n.toString (escape := Bool.false) }

/-- #2804 P18 follow-up. Fail-closed projection to `Exec.Context`: refuses any `ScaleArgs` whose
allocation names include a non-identifier component (`!isStorageIdentName`), guaranteeing
`storageLabel_injective` on every allocation label in the returned context. -/
def execContextChecked (args : ScaleArgs) : Except String Exec.Context :=
  if args.allocs.all (fun al => isStorageIdentName al.name) then
    .ok args.execContext
  else
    .error invalidStorageNameRefusal

/-- CUDA linear thread index within the CTA (`tx + nx * (ty + ny * tz)`). -/
def linearThreadIdx (args : ScaleArgs) : Nat :=
  match args.threadCoord, args.threads with
  | [tx, ty, tz], [nx, ny, _] => tx + nx * (ty + ny * tz)
  | _, _ => 0

/-- Warp index within the CTA (`linearThreadIdx / 32`). -/
def warpIdx (args : ScaleArgs) : Nat :=
  args.linearThreadIdx / warpSize

/-- Lane index within the warp (`linearThreadIdx % 32`). -/
def laneIdx (args : ScaleArgs) : Nat :=
  args.linearThreadIdx % warpSize

/-- CTA-level S1 agent for `args`. -/
def ctaAgent (args : ScaleArgs) : Agent :=
  .cta args.cta

/-- Warp-level S1 agent for `args`. -/
def warpAgent (args : ScaleArgs) : Agent :=
  .group args.cta args.warpIdx

/-- Thread-level S1 agent for `args`. -/
def threadAgent (args : ScaleArgs) : Agent :=
  .thread args.cta args.warpIdx args.linearThreadIdx

/-- Decompose a linear CUDA thread index `tid < nx * ny * nz` into 3D coordinates `[tx, ty, tz]`. -/
def coordOfLinear (threads : List Nat) (tid : Nat) : Except String (List Nat) :=
  match threads with
  | [nx, ny, nz] =>
    if 0 < nx ∧ 0 < ny ∧ 0 < nz then
      if tid < nx * ny * nz then
        .ok [tid % nx, (tid / nx) % ny, tid / (nx * ny)]
      else .error "linear thread index outside block"
    else .error "thread extents must be positive"
  | _ => .error "expected three thread extents"

/-- Helper checking that every tensor binding stores an `Expr.Scalar.region`. -/
def isRegionEntry : Name × Expr.Scalar → Bool
  | (_, .region _) => Bool.true
  | _ => Bool.false

/-- Decidable validity check for `ScaleArgs`. -/
def valid (args : ScaleArgs) : Bool :=
  decide (args.rank < args.numRanks) &&
  decide (args.numRanks < int32Limit) &&
  (args.cta.rank == args.rank) &&
  decide (1 ≤ args.grid.length && args.grid.length ≤ 3) &&
  (args.cta.pid.length == args.grid.length) &&
  (args.binders.length == args.grid.length) &&
  args.grid.all (fun n => decide (0 < n && n < int32Limit)) &&
  Expr.inBounds args.cta.pid args.grid &&
  (args.threads.length == 3) &&
  (args.threadCoord.length == 3) &&
  args.threads.all (fun n => decide (0 < n && n < int32Limit)) &&
  decide (args.threads.prod < int32Limit) &&
  Expr.inBounds args.threadCoord args.threads &&
  decide (args.tensors.map Prod.fst ++ args.binders).Nodup &&
  args.tensors.all isRegionEntry &&
  args.binders.all (fun b => !isLoweringName b) &&
  args.allocs.all (fun al => isStorageIdentName al.name)

/-- Propositional validity of `ScaleArgs`. -/
structure Valid (args : ScaleArgs) : Prop where
  rank_lt : args.rank < args.numRanks
  numRanks_lt : args.numRanks < int32Limit
  cta_rank : args.cta.rank = args.rank
  grid_len_lo : 1 ≤ args.grid.length
  grid_len_hi : args.grid.length ≤ 3
  pid_len : args.cta.pid.length = args.grid.length
  binders_len : args.binders.length = args.grid.length
  grid_bounds : ∀ n ∈ args.grid, 0 < n ∧ n < int32Limit
  pid_inBounds : Expr.inBounds args.cta.pid args.grid = Bool.true
  threads_len : args.threads.length = 3
  threadCoord_len : args.threadCoord.length = 3
  threads_bounds : ∀ n ∈ args.threads, 0 < n ∧ n < int32Limit
  threads_prod_lt : args.threads.prod < int32Limit
  threadCoord_inBounds : Expr.inBounds args.threadCoord args.threads = Bool.true
  names_nodup : (args.tensors.map Prod.fst ++ args.binders).Nodup
  tensors_regions : ∀ e ∈ args.tensors, isRegionEntry e = Bool.true
  /-- #2804 P11. No grid binder is a reserved internal name. -/
  binders_unreserved : ∀ b ∈ args.binders, isLoweringName b = Bool.false
  /-- #2804 P18 follow-up. Every allocation name is a plain storage identifier (`storageLabel_injective`). -/
  allocs_storageIdent : ∀ al ∈ args.allocs, isStorageIdentName al.name = Bool.true

theorem valid_iff (args : ScaleArgs) : args.valid = Bool.true ↔ args.Valid := by
  unfold valid
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true,
    Bool.not_eq_true']
  constructor
  · rintro ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩, h14⟩, h15⟩, h16⟩, h17⟩, h18⟩
    exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17, h18⟩
  · intro h
    exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h.rank_lt, h.numRanks_lt⟩, h.cta_rank⟩, ⟨h.grid_len_lo, h.grid_len_hi⟩⟩,
      h.pid_len⟩, h.binders_len⟩, h.grid_bounds⟩, h.pid_inBounds⟩, h.threads_len⟩,
      h.threadCoord_len⟩, h.threads_bounds⟩, h.threads_prod_lt⟩, h.threadCoord_inBounds⟩,
      h.names_nodup⟩, h.tensors_regions⟩, h.binders_unreserved⟩, h.allocs_storageIdent⟩

/-- #2804 P11. A valid `ScaleArgs` binds no reserved internal name as a grid binder. -/
theorem not_mem_binders_of_reserved {args : ScaleArgs} (hv : args.Valid) {n : Name}
    (hn : isLoweringName n = Bool.true) : n ∉ args.binders := fun hm => by
  simp [hv.binders_unreserved n hm] at hn

theorem laneIdx_lt_warpSize (args : ScaleArgs) : args.laneIdx < warpSize :=
  Nat.mod_lt _ (by decide)

theorem warpIdx_mul_add_laneIdx (args : ScaleArgs) :
    warpSize * args.warpIdx + args.laneIdx = args.linearThreadIdx :=
  Nat.div_add_mod _ _

theorem threadAgent_within_warp (args : ScaleArgs) :
    args.threadAgent.within args.warpAgent :=
  ⟨rfl, rfl⟩

theorem warpAgent_within_cta (args : ScaleArgs) :
    args.warpAgent.within args.ctaAgent :=
  rfl

theorem threadAgent_within_cta (args : ScaleArgs) :
    args.threadAgent.within args.ctaAgent :=
  rfl

theorem agents_rankOf (args : ScaleArgs) (h : args.cta.rank = args.rank) :
    args.ctaAgent.rankOf = args.rank ∧
    args.warpAgent.rankOf = args.rank ∧
    args.threadAgent.rankOf = args.rank :=
  ⟨h, h, h⟩

theorem linearThreadIdx_lt_prod (args : ScaleArgs)
    (ht : args.threads.length = 3)
    (hc : args.threadCoord.length = 3)
    (hb : Expr.inBounds args.threadCoord args.threads = Bool.true) :
    args.linearThreadIdx < args.threads.prod := by
  obtain ⟨nx, ny, nz, hth⟩ := List.length_eq_three.1 ht
  obtain ⟨tx, ty, tz, hco⟩ := List.length_eq_three.1 hc
  rw [hth, hco] at hb
  simp only [Expr.inBounds, Bool.and_eq_true, decide_eq_true_eq] at hb
  rcases hb with ⟨htx, hty, htz, -⟩
  simp only [linearThreadIdx, hth, hco, List.prod_cons, List.prod_nil, Nat.mul_one]
  have h1 : ty + ny * tz + 1 ≤ ny * nz := by nlinarith
  have h2 : nx * (ty + ny * tz + 1) ≤ nx * (ny * nz) := Nat.mul_le_mul_left nx h1
  nlinarith

theorem coordOfLinear_spec {nx ny nz tid : Nat} {coord : List Nat}
    (h : coordOfLinear [nx, ny, nz] tid = .ok coord) :
    ∃ tx ty tz, coord = [tx, ty, tz] ∧ tx < nx ∧ ty < ny ∧ tz < nz ∧
      tx + nx * (ty + ny * tz) = tid := by
  unfold coordOfLinear at h
  by_cases hpos : 0 < nx ∧ 0 < ny ∧ 0 < nz
  · rcases hpos with ⟨hnx, hny, hnz⟩
    by_cases htid : tid < nx * ny * nz
    · simp only [hnx, hny, hnz, htid, and_self, ↓reduceIte, Except.ok.injEq] at h
      subst h
      refine ⟨tid % nx, (tid / nx) % ny, tid / (nx * ny), rfl, Nat.mod_lt _ hnx,
        Nat.mod_lt _ hny, ?_, ?_⟩
      · exact (Nat.div_lt_iff_lt_mul (Nat.mul_pos hnx hny)).2
          (by simpa [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using htid)
      · have hdiv1 : tid / (nx * ny) = (tid / nx) / ny := (Nat.div_div_eq_div_mul tid nx ny).symm
        rw [hdiv1]
        have hstep1 : (tid / nx) % ny + ny * ((tid / nx) / ny) = tid / nx := by
          rw [Nat.add_comm]; exact Nat.div_add_mod (tid / nx) ny
        rw [hstep1, Nat.add_comm]
        exact Nat.div_add_mod tid nx
    · simp [hnx, hny, hnz, htid] at h
  · simp [hpos] at h

/-! ## 2. Projection to `Expr.Frame` and construction from `Exec.Launch` / `Program` -/

/-- Build an executable `Expr.Frame` from validated `ScaleArgs` and a `DistState`
matching `args.numRanks`. Grid binders precede tensor bindings and both are marked
fixed so body assignments cannot shadow launch bindings. -/
def toExecFrame (args : ScaleArgs) (s : DistState)
    (floats : Option Expr.Floats := none) : Except String Expr.Frame :=
  if !args.valid then
    .error (if args.allocs.all (fun al => isStorageIdentName al.name) then
      "invalid TileScale launch arguments"
    else invalidStorageNameRefusal)
  else if args.numRanks != s.numRanks then
    .error "ScaleArgs.numRanks differs from DistState.numRanks"
  else
    let coords := args.binders.zip (args.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i))
    .ok (Expr.Frame.mk s (coords ++ args.tensors) (args.tensors.map Prod.fst ++ args.binders) floats)

/-- Build the full floating-point `Expr.Frame` (using `args.rounding`, matching `Exec.Cta`). -/
noncomputable def toFloatFrame (args : ScaleArgs) (s : DistState) : Except String Expr.Frame :=
  args.toExecFrame s (some (.real args.rounding))

private theorem lookup_append_left {α β : Type} [BEq α] [LawfulBEq α]
    {xs ys : List (α × β)} {k : α} {v : β} (h : xs.lookup k = some v) :
    (xs ++ ys).lookup k = some v := by
  induction xs with
  | nil => simp at h
  | cons p ps ih =>
    rcases p with ⟨a, b⟩
    simp only [List.cons_append, List.lookup] at h ⊢
    cases hk : (k == a)
    · simp only [hk] at h ⊢; exact ih h
    · simp only [hk] at h ⊢; exact h

private theorem lookup_append_right {α β : Type} [BEq α] [LawfulBEq α]
    {xs ys : List (α × β)} {k : α} (h : k ∉ xs.map Prod.fst) :
    (xs ++ ys).lookup k = ys.lookup k := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    rcases p with ⟨a, b⟩
    simp only [List.map_cons, List.mem_cons, not_or] at h
    have hne : (k == a) = Bool.false := beq_false_of_ne h.1
    simp only [List.cons_append, List.lookup, hne]
    exact ih h.2

private theorem lookup_of_nodup_mem {α β : Type} [BEq α] [LawfulBEq α]
    {xs : List (α × β)} (hnd : (xs.map Prod.fst).Nodup) {k : α} {v : β}
    (hmem : (k, v) ∈ xs) : xs.lookup k = some v := by
  induction xs with
  | nil => cases hmem
  | cons p ps ih =>
    rcases p with ⟨a, b⟩
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.mem_cons, Prod.mk.injEq] at hmem
    rcases hmem with ⟨rfl, rfl⟩ | hmem
    · simp [List.lookup]
    · have hne : k ≠ a := fun heq => hnd.1 (heq ▸ List.mem_map.2 ⟨(k, v), hmem, rfl⟩)
      simp only [List.lookup, beq_false_of_ne hne]
      exact ih hnd.2 hmem

private theorem map_fst_zip_eq {α β : Type} {xs : List α} {ys : List β}
    (h : xs.length = ys.length) : (xs.zip ys).map Prod.fst = xs := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp at h ⊢
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp [List.zip_cons_cons, ih h]

private theorem zip_getElem_mem {α β : Type} {xs : List α} {ys : List β}
    {i : Nat} (hi : i < xs.length) (h : xs.length = ys.length) :
    (xs[i], ys[i]'(h ▸ hi)) ∈ xs.zip ys := by
  induction xs generalizing ys i with
  | nil => simp at hi
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      cases i with
      | zero => simp
      | succ j =>
        simp only [List.zip_cons_cons, List.mem_cons]
        exact Or.inr (ih (Nat.lt_of_succ_lt_succ hi) h)

theorem toExecFrame_spec {args : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : args.toExecFrame s fl = .ok f) :
    args.Valid ∧ args.numRanks = s.numRanks ∧
    f.memory = s ∧ f.floats = fl ∧
    f.fixed = args.tensors.map Prod.fst ++ args.binders := by
  unfold toExecFrame at h
  cases hv : args.valid with
  | «false» =>
    simp only [hv, Bool.not_false, ↓reduceIte] at h
    split at h <;> cases h
  | «true» =>
    cases hn : (args.numRanks == s.numRanks) with
    | «false» => simp [hv, bne, hn] at h
    | «true» =>
      simp only [hv, bne, hn, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at h
      subst h
      exact ⟨(valid_iff args).1 hv, beq_iff_eq.1 hn, rfl, rfl, rfl⟩

/-- Every grid binder is bound deterministically to its `cta.pid` coordinate in `toExecFrame`. -/
theorem toExecFrame_lookup_binder {args : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : args.toExecFrame s fl = .ok f)
    {i : Nat} (hi : i < args.binders.length) :
    f.names.lookup args.binders[i] =
      some (.integer (Int.ofNat (args.cta.pid[i]'(by
        have hv := (toExecFrame_spec h).1
        rw [hv.pid_len, ← hv.binders_len]; exact hi)))) := by
  obtain ⟨hv, hn, -, -, -⟩ := toExecFrame_spec h
  have hvB : args.valid = Bool.true := (valid_iff args).2 hv
  have hnB : (args.numRanks == s.numRanks) = Bool.true := beq_iff_eq.2 hn
  unfold toExecFrame at h
  simp only [hvB, bne, hnB, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at h
  subst h
  have hlen : args.binders.length = (args.cta.pid.map fun j => Expr.Scalar.integer (Int.ofNat j)).length := by
    simp [hv.binders_len, hv.pid_len]
  have hndB : args.binders.Nodup := (List.nodup_append.1 hv.names_nodup).2.1
  have hndCoords : ((args.binders.zip (args.cta.pid.map fun j => Expr.Scalar.integer (Int.ofNat j))).map Prod.fst).Nodup := by
    rw [map_fst_zip_eq hlen]; exact hndB
  have hmem := zip_getElem_mem hi hlen
  have hlk := lookup_of_nodup_mem hndCoords hmem
  simpa using lookup_append_left (ys := args.tensors) hlk

/-- Every tensor binding in `args.tensors` is preserved in `toExecFrame` without binder shadowing. -/
theorem toExecFrame_lookup_tensor {args : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : args.toExecFrame s fl = .ok f)
    {n : Name} {v : Expr.Scalar} (hmem : (n, v) ∈ args.tensors) :
    f.names.lookup n = some v := by
  obtain ⟨hv, hn, -, -, -⟩ := toExecFrame_spec h
  have hvB : args.valid = Bool.true := (valid_iff args).2 hv
  have hnB : (args.numRanks == s.numRanks) = Bool.true := beq_iff_eq.2 hn
  unfold toExecFrame at h
  simp only [hvB, bne, hnB, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at h
  subst h
  have hlen : args.binders.length = (args.cta.pid.map fun j => Expr.Scalar.integer (Int.ofNat j)).length := by
    simp [hv.binders_len, hv.pid_len]
  have ⟨hndT, _, hdisj⟩ := List.nodup_append.1 hv.names_nodup
  have hnMemT : n ∈ args.tensors.map Prod.fst := List.mem_map.2 ⟨(n, v), hmem, rfl⟩
  have hnotB : n ∉ (args.binders.zip (args.cta.pid.map fun j => Expr.Scalar.integer (Int.ofNat j))).map Prod.fst := by
    rw [map_fst_zip_eq hlen]
    intro hb
    exact hdisj n hnMemT n hb rfl
  change ((args.binders.zip (args.cta.pid.map fun j => Expr.Scalar.integer (Int.ofNat j))) ++ args.tensors).lookup n = some v
  rw [lookup_append_right hnotB]
  exact lookup_of_nodup_mem hndT hmem

/-- Admit `args` when `valid`. A reserved internal name as a grid binder gets its own message
(#2804 P11). -/
private def validateArgs (args : ScaleArgs) : Except String ScaleArgs :=
  if args.binders.any isLoweringName then .error "grid binder uses a reserved internal name"
  else if args.valid then .ok args else .error "invalid TileScale launch arguments"

private theorem validateArgs_valid {args out : ScaleArgs}
    (h : validateArgs args = .ok out) : out.Valid := by
  unfold validateArgs at h
  split at h
  · cases h
  · cases hv : args.valid with
    | «false» => simp [hv] at h
    | «true» => simp [hv] at h; subst h; exact (valid_iff args).1 hv

/-- Construct validated `ScaleArgs` from step 1's `Exec.Launch`. -/
def fromLaunch (l : Exec.Launch) (rank numRanks : Nat) (cta : Cta)
    (threads threadCoord : List Nat) (symmetric : RegionName → Bool)
    (signalRegion : Addr → Option SignalRegion.Reading := fun _ => none)
    (rounding : RoundingModel := .triv) (support : Ops.GemmSupport) :
    Except String ScaleArgs :=
  let args : ScaleArgs := {
    rank, numRanks, cta,
    grid := l.grid,
    binders := l.binders,
    threads, threadCoord,
    symmetric, signalRegion,
    tensors := l.tensors,
    allocs := l.allocs,
    rounding, support
  }
  validateArgs args

/-- Evaluate a static specialized dimension expression (including `T.ceildiv`, `//`, `*`, `+`). -/
private def evalStaticDim (v : Value) : Except String Nat := do
  match ← Params.dim [] v with
  | .static n => pure n
  | _ => .error "dimension expression needs specialization"

/-- Convert a `Params.DType` (supporting both `T.<dtype>` and `"<dtype>"`) to `(TileDType, int64)`. -/
private def tileDTypeOf : DType → TileDType × Bool
  | .int32 => (.int, Bool.false)
  | .int64 => (.int, Bool.true)
  | .bool => (.bool, Bool.false)
  | .float32 => (.fp32, Bool.false)
  | .float16 => (.fp16, Bool.false)
  | .bfloat16 => (.bf16, Bool.false)

/-- Build a global `Expr.Region` for a TileScale tensor declaration, supporting both
`T.<dtype>` and string `"<dtype>"` spellings as well as folded static shape expressions. -/
def scaleRegion (base : Addr) (shape ty : Value) : Except String Expr.Region := do
  let dims ← Params.shape [] (Params.annotatedShape shape)
  let ns ← dims.mapM fun
    | .static n => pure n
    | _ => .error "tensor shape needs specialization"
  let (dtype, int64) := tileDTypeOf (← Params.dtypeOf ty)
  return ⟨base, Expr.denseAxes ns, dtype, int64⟩

/-- Validate scalar `prim_func` parameters (`#2880` Option (a)) and bind `rank` to `rank`
under the declared host premise (`DB:53`, `DD:168`/`799`/`858`/`895`, `DC:398`). Fails closed on
any scalar parameter other than `rank`, any dtype other than `int32` (`T.int32` or `"int32"`),
duplicate scalar parameters, or `rank ≥ 2^31`. -/
def scaleScalarParamsAt (rank : Rank) : List Parameter → Except String (List (Name × Expr.Scalar))
  | [] => .ok []
  | .scalar n ty :: ps =>
    if n != `rank then .error s!"unsupported scalar parameter {n}"
    else match Params.dtypeOf ty with
      | .ok .int32 =>
        if rank < int32Limit then do
          let rest ← scaleScalarParamsAt rank ps
          if rest.any (·.1 == n) then .error s!"duplicate scalar parameter {n}"
          else .ok ((n, .integer (Int.ofNat rank)) :: rest)
        else .error "rank outside signed int32"
      | _ => .error s!"unsupported scalar parameter dtype for {n}"
  | _ :: ps => scaleScalarParamsAt rank ps

private def scaleTensorsAt (rank : Rank) (params : List Parameter) (pre : List Statement) :
    Except String (List (Name × Expr.Scalar)) := do
  if !pre.all (fun
    | .annotate .. | .assign (.variable _) (.call `T.empty _) => Bool.true
    | _ => Bool.false) then .error "specialize the kernel prelude first"
  else
    let decls ← Params.readPrelude {} pre
    let nonScalar := params.filter fun | .scalar .. => Bool.false | _ => Bool.true
    let inputs ← nonScalar.mapM fun
      | .tensor n sh ty => pure (n, sh, ty)
      | .required n =>
        match decls.annotations.lookup n with
        | some (sh, ty) => pure (n, sh, ty)
        | none => .error s!"missing tensor declaration {n}"
      | _ => .error "specialize kernel parameters first"
    let inferred := nonScalar.filterMap fun | .required n => some n | _ => none
    if decls.annotations.length != inferred.length then .error "extra tensor declaration"
    else
      (inputs ++ decls.created).mapM fun (n, sh, ty) => do
        return (n, .region (← scaleRegion ⟨.global rank, ⟨n.toString⟩, 0⟩ sh ty))

def extractLaunchParams (p : Program) :
    Except String (List Parameter × List Statement) :=
  match p.definition with
  | .direct f =>
    let pre := Params.preludeOf f.body
    match f.body.drop pre.length with
    | [.kernel _ _ _, .ret _] => .ok (f.params, pre)
    | _ => .error "expected one eager launch"
  | .factory f [] prim _ =>
    if !f.params.isEmpty || !f.body.isEmpty then
      .error "specialize the kernel factory first"
    else match prim.body with
      | [.kernel _ _ _] => .ok (prim.params, [])
      | _ => .error "specialize the prim_func prelude first"
  | _ => .error "expand macros first"

/-- Extract `ScaleArgs` from a specialized `.tileScale` `Program`'s kernel header,
allocations, and tensor parameters. When `requireAccepted = true` (default in
`ofProgram`), full `Program.accepted` admission is enforced; `ofSpecializedKernel`
allows kernels whose header/tensors are specialized while containing statements
(such as `T.multimem_ld_reduce`) outside `Program.accepted`. -/
def ofProgramCore (requireAccepted : Bool) (p : Program) (rank numRanks : Nat)
    (pid threadCoord : List Nat) (symmetric : RegionName → Bool)
    (signalRegion : Addr → Option SignalRegion.Reading := fun _ => none)
    (rounding : RoundingModel := .triv) (support : Ops.GemmSupport) :
    Except String ScaleArgs := do
  if p.mode != .tileScale then .error "expected a TileScale program"
  else if requireAccepted && !p.accepted then .error "program outside the admitted TileScale syntax"
  else
    let (params, pre) ← extractLaunchParams p
    let ctx ← p.kernelContext
    let grid ← ctx.grid.mapM evalStaticDim
    let threads ← ctx.threads.mapM evalStaticDim
    let scalarConsts ← scaleScalarParamsAt rank params
    let tensors ← scaleTensorsAt rank params pre
    if scalarConsts.any (fun (n, _) => tensors.any (·.1 == n) || ctx.binders.contains n) then
      .error "scalar parameter shadows tensor or grid binder"
    else
      let allocs ← p.allocations
      validateArgs {
        rank, numRanks,
        cta := ⟨rank, pid⟩,
        grid,
        binders := ctx.binders,
        threads, threadCoord,
        symmetric, signalRegion,
        tensors, allocs,
        rounding, support,
        consts := scalarConsts
      }

/-- Strict `Program` → `ScaleArgs` builder enforcing `p.mode == .tileScale` and `p.accepted`. -/
def ofProgram (p : Program) (rank numRanks : Nat) (pid threadCoord : List Nat)
    (symmetric : RegionName → Bool)
    (signalRegion : Addr → Option SignalRegion.Reading := fun _ => none)
    (rounding : RoundingModel := .triv) (support : Ops.GemmSupport) :
    Except String ScaleArgs :=
  ofProgramCore Bool.true p rank numRanks pid threadCoord symmetric signalRegion rounding support

/-- Header-specialized `.tileScale` `Program` → `ScaleArgs` builder (for kernels like
`oneShotProgram` / `twoShotProgram` whose body contains `T.multimem_ld_reduce`). -/
def ofSpecializedKernel (p : Program) (rank numRanks : Nat) (pid threadCoord : List Nat)
    (symmetric : RegionName → Bool)
    (signalRegion : Addr → Option SignalRegion.Reading := fun _ => none)
    (rounding : RoundingModel := .triv) (support : Ops.GemmSupport) :
    Except String ScaleArgs :=
  ofProgramCore Bool.false p rank numRanks pid threadCoord symmetric signalRegion rounding support

private theorem bind_eq_ok_iff {α β : Type} {x : Except String α} {f : α → Except String β}
    {b : β} : (x >>= f) = .ok b ↔ ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x <;> simp [Bind.bind, Except.bind]

theorem ofProgramCore_valid {req : Bool} {p : Program} {rank numRanks : Nat}
    {pid threadCoord : List Nat} {symm : RegionName → Bool}
    {sigReg : Addr → Option SignalRegion.Reading} {R : RoundingModel}
    {sup : Ops.GemmSupport} {args : ScaleArgs}
    (h : ofProgramCore req p rank numRanks pid threadCoord symm sigReg R sup = .ok args) :
    args.Valid := by
  unfold ofProgramCore at h
  split at h
  · cases h
  · split at h
    · cases h
    · obtain ⟨_, _, h1⟩ := bind_eq_ok_iff.1 h
      obtain ⟨_, _, h2⟩ := bind_eq_ok_iff.1 h1
      obtain ⟨_, _, h3⟩ := bind_eq_ok_iff.1 h2
      obtain ⟨_, _, h4⟩ := bind_eq_ok_iff.1 h3
      obtain ⟨_, _, h5⟩ := bind_eq_ok_iff.1 h4
      obtain ⟨_, _, h6⟩ := bind_eq_ok_iff.1 h5
      split at h6
      · cases h6
      · obtain ⟨_, _, h7⟩ := bind_eq_ok_iff.1 h6
        exact validateArgs_valid h7

private theorem scaleScalarParamsAt_all_rank {rank : Rank}
    {params : List Parameter} {cs : List (Name × Expr.Scalar)}
    (h : scaleScalarParamsAt rank params = .ok cs) :
    ∀ e ∈ cs, e = (`rank, .integer (Int.ofNat rank)) := by
  induction params generalizing cs with
  | nil =>
    cases h
    intro e he; cases he
  | cons p ps ih =>
    cases p with
    | scalar n ty =>
      simp only [scaleScalarParamsAt] at h
      split at h
      · cases h
      · rename_i hneq
        have hnr : n = `rank := by simpa [bne_iff_ne] using hneq
        subst hnr
        split at h
        · split at h
          · obtain ⟨rest, hrest, h2⟩ := bind_eq_ok_iff.1 h
            split at h2
            · cases h2
            · cases h2
              intro e he
              rcases List.mem_cons.mp he with rfl | hmem
              · rfl
              · exact ih hrest e hmem
          · cases h
        · cases h
    | required _ | optional _ _ | tensor _ _ _ =>
      exact ih h

theorem scaleScalarParamsAt_eq_singleton {rank : Rank}
    {params : List Parameter} {n : Name} {ty : Value} {cs : List (Name × Expr.Scalar)}
    (hm : Parameter.scalar n ty ∈ params)
    (hok : scaleScalarParamsAt rank params = .ok cs) :
    n = `rank ∧ Params.dtypeOf ty = .ok .int32 ∧ rank < int32Limit ∧
      cs = [(`rank, .integer (Int.ofNat rank))] := by
  induction params generalizing cs with
  | nil => cases hm
  | cons p ps ih =>
    rcases List.mem_cons.mp hm with rfl | hm'
    · simp only [scaleScalarParamsAt] at hok
      split at hok
      · cases hok
      · rename_i hneq
        have hnr : n = `rank := by simpa [bne_iff_ne] using hneq
        subst hnr
        cases hdt : Params.dtypeOf ty with
        | error e => simp [hdt] at hok
        | ok d =>
          cases d with
          | int32 =>
            simp only [hdt] at hok
            split at hok
            · rename_i hlt
              obtain ⟨rest, hrest, h2⟩ := bind_eq_ok_iff.1 hok
              split at h2
              · cases h2
              · rename_i hnot
                cases h2
                have hnil : rest = [] := by
                  cases rest with
                  | nil => rfl
                  | cons e es =>
                    have heq := scaleScalarParamsAt_all_rank hrest e (List.mem_cons_self ..)
                    subst heq
                    exact absurd (List.any_eq_true.mpr ⟨_, List.mem_cons_self .., rfl⟩) hnot
                subst hnil
                exact ⟨rfl, rfl, hlt, rfl⟩
            · cases hok
          | float16 | float32 | bfloat16 | int64 | bool => simp [hdt] at hok
    · cases p with
      | scalar m ty' =>
        simp only [scaleScalarParamsAt] at hok
        split at hok
        · cases hok
        · rename_i hneq
          have hmr : m = `rank := by simpa [bne_iff_ne] using hneq
          subst hmr
          split at hok
          · split at hok
            · obtain ⟨rest, hrest, h2⟩ := bind_eq_ok_iff.1 hok
              split at h2
              · cases h2
              · rename_i hnot
                obtain ⟨hn, hdt, hlt, hcs⟩ := ih hm' hrest
                subst hcs
                exact absurd (List.any_eq_true.mpr ⟨_, List.mem_cons_self .., rfl⟩) hnot
            · cases hok
          · cases hok
      | required _ | optional _ _ | tensor _ _ _ =>
        exact ih hm' hok

/-- #2880 Option (a). When `ofProgramCore` admits a program whose entry procedure declares
`Parameter.scalar `rank ty`, the resulting `ScaleArgs` binds `rank` to `args.rank` in
`args.consts`, disjoint from `args.tensors` and `args.binders`. -/
theorem ofProgramCore_scalarRank {req : Bool} {p : Program} {rank numRanks : Nat}
    {pid threadCoord : List Nat} {symm : RegionName → Bool}
    {sigReg : Addr → Option SignalRegion.Reading} {R : RoundingModel}
    {sup : Ops.GemmSupport} {args : ScaleArgs}
    {params : List Parameter} {pre : List Statement} {ty : Value}
    (hex : extractLaunchParams p = .ok (params, pre))
    (hmem : Parameter.scalar `rank ty ∈ params)
    (h : ofProgramCore req p rank numRanks pid threadCoord symm sigReg R sup = .ok args) :
    args.rank = rank ∧
    args.consts = [(`rank, .integer (Int.ofNat rank))] ∧
    `rank ∉ args.tensors.map Prod.fst ∧
    `rank ∉ args.binders := by
  unfold ofProgramCore at h
  split at h
  · cases h
  · split at h
    · cases h
    · rw [hex] at h
      simp only [bind, Except.bind] at h
      obtain ⟨ctx, _, h2⟩ := bind_eq_ok_iff.1 h
      obtain ⟨grid, _, h3⟩ := bind_eq_ok_iff.1 h2
      obtain ⟨threads, _, h4⟩ := bind_eq_ok_iff.1 h3
      obtain ⟨sc, hsc, h5⟩ := bind_eq_ok_iff.1 h4
      obtain ⟨ts, _, h6⟩ := bind_eq_ok_iff.1 h5
      obtain ⟨_, _, _, hscEq⟩ := scaleScalarParamsAt_eq_singleton hmem hsc
      subst hscEq
      split at h6
      · cases h6
      · rename_i hnoShadow
        obtain ⟨allocs, _, h7⟩ := bind_eq_ok_iff.1 h6
        unfold validateArgs at h7
        split at h7
        · cases h7
        · split at h7
          · cases h7
            have hns : ¬ (ts.any (fun x => x.1 == `rank) || ctx.binders.contains `rank) = Bool.true := by
              simpa [List.any_cons] using hnoShadow
            refine ⟨rfl, rfl, ?_, ?_⟩
            · intro hm
              rcases List.mem_map.mp hm with ⟨⟨k, v⟩, he, hfst⟩
              dsimp at hfst
              subst hfst
              apply hns
              simp only [Bool.or_eq_true, List.any_eq_true]
              exact Or.inl ⟨(`rank, v), he, rfl⟩
            · intro hm
              apply hns
              simp [hm]
          · cases h7

theorem fromLaunch_valid {l : Exec.Launch} {rank numRanks : Nat} {cta : Cta}
    {threads threadCoord : List Nat} {symm : RegionName → Bool}
    {sigReg : Addr → Option SignalRegion.Reading} {R : RoundingModel}
    {sup : Ops.GemmSupport} {args : ScaleArgs}
    (h : fromLaunch l rank numRanks cta threads threadCoord symm sigReg R sup = .ok args) :
    args.Valid := by
  unfold fromLaunch at h
  exact validateArgs_valid h

end ScaleArgs

/-! ## 3. Rank, thread, block, warp, and lane query evaluation -/

/-- Scalar-valued TileScale rank, thread, block, warp, and lane query callees. -/
def isScaleScalarQuery : Name → Bool
  | `T.get_rank | `T.get_num_ranks
  | `T.get_thread_binding | `T.get_thread_extent
  | `T.get_block_binding | `T.get_block_extent
  | `T.get_lane_idx | `T.get_warp_idx | `T.get_warp_idx_sync => Bool.true
  | _ => Bool.false

/-- Tuple-valued plural TileScale query callees. -/
def isScaleTupleQuery : Name → Bool
  | `T.get_thread_bindings | `T.get_thread_extents
  | `T.get_block_bindings | `T.get_block_extents => Bool.true
  | _ => Bool.false

private def checkedNat (label : String) (n : Nat) : Except String Nat :=
  if n < int32Limit then .ok n else .error s!"{label}: value outside signed int32"

/-- Evaluate a single scalar TileScale query given an evaluated optional axis `dim`.
Pure and completely independent of `DistState` memory and local variable frames. -/
def evalQueryNat (args : ScaleArgs) (callee : Name) (dim : Option Int) : Except String Nat :=
  match callee with
  | `T.get_rank =>
    if dim.isSome then .error "T.get_rank takes no arguments"
    else if args.rank < args.numRanks then checkedNat "T.get_rank" args.rank
    else .error "rank outside world size"
  | `T.get_num_ranks =>
    if dim.isSome then .error "T.get_num_ranks takes no arguments"
    else if 0 < args.numRanks then checkedNat "T.get_num_ranks" args.numRanks
    else .error "numRanks must be positive"
  | `T.get_thread_binding =>
    let d := dim.getD 0
    if 0 ≤ d ∧ d < 3 then
      if args.threads.length == 3 && args.threadCoord.length == 3 then
        match args.threadCoord[d.toNat]?, args.threads[d.toNat]? with
        | some coord, some ext =>
          if coord < ext then checkedNat "T.get_thread_binding" coord
          else .error "T.get_thread_binding: coordinate outside thread extent"
        | _, _ => .error "T.get_thread_binding: missing coordinate or extent"
      else .error "T.get_thread_binding: expected 3D thread geometry"
    else .error "T.get_thread_binding: axis must be 0, 1, or 2"
  | `T.get_thread_extent =>
    let d := dim.getD 0
    if 0 ≤ d ∧ d < 3 then
      if args.threads.length == 3 then
        match args.threads[d.toNat]? with
        | some ext =>
          if 0 < ext then checkedNat "T.get_thread_extent" ext
          else .error "T.get_thread_extent: non-positive thread extent"
        | none => .error "T.get_thread_extent: missing thread extent"
      else .error "T.get_thread_extent: expected 3D thread geometry"
    else .error "T.get_thread_extent: axis must be 0, 1, or 2"
  | `T.get_block_binding =>
    let d := dim.getD 0
    if 0 ≤ d ∧ d.toNat < args.grid.length then
      if args.cta.pid.length == args.grid.length then
        match args.cta.pid[d.toNat]?, args.grid[d.toNat]? with
        | some pid, some ext =>
          if pid < ext then checkedNat "T.get_block_binding" pid
          else .error "T.get_block_binding: pid outside grid extent"
        | _, _ => .error "T.get_block_binding: missing pid or extent"
      else .error "T.get_block_binding: pid rank mismatch"
    else .error "T.get_block_binding: axis outside grid rank"
  | `T.get_block_extent =>
    let d := dim.getD 0
    if 0 ≤ d ∧ d.toNat < args.grid.length then
      match args.grid[d.toNat]? with
      | some ext =>
        if 0 < ext then checkedNat "T.get_block_extent" ext
        else .error "T.get_block_extent: non-positive grid extent"
      | none => .error "T.get_block_extent: missing grid extent"
    else .error "T.get_block_extent: axis outside grid rank"
  | `T.get_lane_idx =>
    if dim.isSome then .error "T.get_lane_idx takes no arguments"
    else if args.threads.length == 3 && args.threadCoord.length == 3 &&
        Expr.inBounds args.threadCoord args.threads then
      checkedNat "T.get_lane_idx" args.laneIdx
    else .error "T.get_lane_idx: invalid thread geometry"
  | `T.get_warp_idx | `T.get_warp_idx_sync =>
    if dim.isSome then .error s!"{callee} takes no arguments"
    else if args.threads.length == 3 && args.threadCoord.length == 3 &&
        Expr.inBounds args.threadCoord args.threads && decide (args.threads.prod < int32Limit) then
      checkedNat callee.toString args.warpIdx
    else .error s!"{callee}: invalid thread geometry"
  | _ => .error s!"{callee} is not a scalar TileScale query"

/-- Evaluate a plural tuple-returning TileScale query (`T.get_thread_bindings()`,
`T.get_thread_extents()`, `T.get_block_bindings()`, `T.get_block_extents()`). -/
def evalTupleQuery (args : ScaleArgs) (callee : Name) (callArgs : List Argument) :
    Except String (List Nat) :=
  if !callArgs.isEmpty then .error s!"{callee} takes no arguments"
  else match callee with
  | `T.get_thread_bindings =>
    if args.threads.length == 3 && args.threadCoord.length == 3 &&
        Expr.inBounds args.threadCoord args.threads then
      args.threadCoord.mapM (checkedNat "T.get_thread_bindings")
    else .error "T.get_thread_bindings: invalid thread geometry"
  | `T.get_thread_extents =>
    if args.threads.length == 3 && args.threads.all (fun n => decide (0 < n)) then
      args.threads.mapM (checkedNat "T.get_thread_extents")
    else .error "T.get_thread_extents: invalid thread extents"
  | `T.get_block_bindings =>
    if decide (1 ≤ args.grid.length && args.grid.length ≤ 3) &&
        args.cta.pid.length == args.grid.length && Expr.inBounds args.cta.pid args.grid then
      args.cta.pid.mapM (checkedNat "T.get_block_bindings")
    else .error "T.get_block_bindings: invalid block geometry"
  | `T.get_block_extents =>
    if decide (1 ≤ args.grid.length && args.grid.length ≤ 3) &&
        args.grid.all (fun n => decide (0 < n)) then
      args.grid.mapM (checkedNat "T.get_block_extents")
    else .error "T.get_block_extents: invalid grid extents"
  | _ => .error s!"{callee} is not a tuple TileScale query"

mutual
/-- Does `v` contain any scalar TileScale rank/thread/block/warp/lane query call? -/
def hasScaleQuery : Value → Bool
  | .call n xs => isScaleScalarQuery n || argsHaveScaleQuery xs
  | .list xs | .tuple xs => valuesHaveScaleQuery xs
  | .index _ xs => indicesHaveScaleQuery xs
  | .neg x | .not x => hasScaleQuery x
  | .binary _ x y => hasScaleQuery x || hasScaleQuery y
  | .conditional a b c => hasScaleQuery a || hasScaleQuery b || hasScaleQuery c
  | _ => Bool.false
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def valuesHaveScaleQuery : List Value → Bool
  | [] => Bool.false
  | x :: xs => hasScaleQuery x || valuesHaveScaleQuery xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def argsHaveScaleQuery : List Argument → Bool
  | [] => Bool.false
  | .pos x :: xs | .keyword _ x :: xs => hasScaleQuery x || argsHaveScaleQuery xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def indicesHaveScaleQuery : List Index → Bool
  | [] => Bool.false
  | .atIndex x :: xs => hasScaleQuery x || indicesHaveScaleQuery xs
  | .slice lo hi :: xs =>
    (match lo with | none => Bool.false | some x => hasScaleQuery x) ||
    (match hi with | none => Bool.false | some x => hasScaleQuery x) ||
    indicesHaveScaleQuery xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic
end

mutual
/-- Does `v` contain any buffer element read (`.index`)? Expressions with
`readsMemory v = false` are memory-independent. -/
def readsMemory : Value → Bool
  | .index _ _ => Bool.true
  | .call _ xs => argsReadMemory xs
  | .list xs | .tuple xs => valuesReadMemory xs
  | .neg x | .not x => readsMemory x
  | .binary _ x y => readsMemory x || readsMemory y
  | .conditional a b c => readsMemory a || readsMemory b || readsMemory c
  | _ => Bool.false
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def valuesReadMemory : List Value → Bool
  | [] => Bool.false
  | x :: xs => readsMemory x || valuesReadMemory xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def argsReadMemory : List Argument → Bool
  | [] => Bool.false
  | .pos x :: xs | .keyword _ x :: xs => readsMemory x || argsReadMemory xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic
end

private def evalScalarInt (s : Expr.Scalar) : Except String Int :=
  match s with
  | .integer i | .int64 i => .ok i
  | _ => .error "expected signed integer"

mutual
/-- Replace every scalar TileScale query call in `v` with its evaluated `.integer` literal,
leaving all other AST nodes untouched so `Expr.eval` supplies the exact scalar semantics. -/
def lowerScaleQueries (args : ScaleArgs) (f : Expr.Frame) : Value → Except String Value
  | .call callee callArgs =>
    if isScaleScalarQuery callee then
      match callee with
      | `T.get_rank | `T.get_num_ranks | `T.get_lane_idx | `T.get_warp_idx | `T.get_warp_idx_sync =>
        if callArgs.isEmpty then do
          let n ← evalQueryNat args callee none
          return .integer n
        else .error s!"{callee} takes no arguments"
      | _ =>
        match callArgs with
        | [] => do
          let n ← evalQueryNat args callee none
          return .integer n
        | [.pos d] | [.keyword `dim d] => do
          let d' ← lowerScaleQueries args f d
          let k ← evalScalarInt (← Expr.eval f d')
          let n ← evalQueryNat args callee (some k)
          return .integer n
        | _ => .error s!"{callee}: expected at most one dim argument"
    else do
      return .call callee (← lowerScaleQueriesArgs args f callArgs)
  | .list xs => do return .list (← lowerScaleQueriesValues args f xs)
  | .tuple xs => do return .tuple (← lowerScaleQueriesValues args f xs)
  | .index buf coords => do return .index buf (← lowerScaleQueriesIndices args f coords)
  | .neg x => do return .neg (← lowerScaleQueries args f x)
  | .not x => do return .not (← lowerScaleQueries args f x)
  | .binary op x y => do
    return .binary op (← lowerScaleQueries args f x) (← lowerScaleQueries args f y)
  | .conditional a b c => do
    return .conditional (← lowerScaleQueries args f a)
      (← lowerScaleQueries args f b) (← lowerScaleQueries args f c)
  | v => .ok v
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def lowerScaleQueriesValues (args : ScaleArgs) (f : Expr.Frame) :
    List Value → Except String (List Value)
  | [] => .ok []
  | x :: xs => do return (← lowerScaleQueries args f x) :: (← lowerScaleQueriesValues args f xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def lowerScaleQueriesArgs (args : ScaleArgs) (f : Expr.Frame) :
    List Argument → Except String (List Argument)
  | [] => .ok []
  | .pos x :: xs => do
    return .pos (← lowerScaleQueries args f x) :: (← lowerScaleQueriesArgs args f xs)
  | .keyword k x :: xs => do
    return .keyword k (← lowerScaleQueries args f x) :: (← lowerScaleQueriesArgs args f xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

def lowerScaleQueriesIndices (args : ScaleArgs) (f : Expr.Frame) :
    List Index → Except String (List Index)
  | [] => .ok []
  | .atIndex x :: xs => do
    return .atIndex (← lowerScaleQueries args f x) :: (← lowerScaleQueriesIndices args f xs)
  | .slice lo hi :: xs => do
    let lo' ← match lo with
      | none => pure none
      | some x => some <$> lowerScaleQueries args f x
    let hi' ← match hi with
      | none => pure none
      | some x => some <$> lowerScaleQueries args f x
    return .slice lo' hi' :: (← lowerScaleQueriesIndices args f xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic
end

/-- Evaluate a TileScale scalar expression in frame `f` under launch arguments `args`.
Rewrites all admitted rank/thread/block/warp/lane queries and delegates to `Expr.eval`. -/
def evalScaleExpr (args : ScaleArgs) (f : Expr.Frame) (v : Value) : Except String Expr.Scalar := do
  Expr.eval f (← lowerScaleQueries args f v)

/-- Evaluate an integer-valued TileScale expression. -/
def evalScaleInt (args : ScaleArgs) (f : Expr.Frame) (v : Value) : Except String Int := do
  evalScalarInt (← evalScaleExpr args f v)

/-- Evaluate a list of index/slice subscripts under `args` and `f`. -/
def evalScaleSubscripts (args : ScaleArgs) (f : Expr.Frame) :
    List Index → Except String (List Expr.Subscript)
  | [] => .ok []
  | .atIndex x :: xs => do
    return .point (← evalScaleInt args f x) :: (← evalScaleSubscripts args f xs)
  | .slice lo hi :: xs => do
    let i ← match lo with | none => pure none | some x => some <$> evalScaleInt args f x
    let j ← match hi with | none => pure none | some x => some <$> evalScaleInt args f x
    return .range i j :: (← evalScaleSubscripts args f xs)

/-! ### Exact query evaluation, purity, and memory-independence theorems -/

mutual
theorem lowerScaleQueries_pure (args : ScaleArgs) (f : Expr.Frame) (v : Value)
    (h : hasScaleQuery v = Bool.false) : lowerScaleQueries args f v = .ok v := by
  cases v with
  | call n xs =>
    simp only [hasScaleQuery, Bool.or_eq_false_iff] at h
    rw [lowerScaleQueries.eq_def]
    simp only [h.1, Bool.false_eq_true, ↓reduceIte]
    rw [lowerScaleQueriesArgs_pure args f xs h.2]; rfl
  | list xs =>
    simp only [hasScaleQuery] at h
    rw [lowerScaleQueries, lowerScaleQueriesValues_pure args f xs h]; rfl
  | tuple xs =>
    simp only [hasScaleQuery] at h
    rw [lowerScaleQueries, lowerScaleQueriesValues_pure args f xs h]; rfl
  | index buf xs =>
    simp only [hasScaleQuery] at h
    rw [lowerScaleQueries, lowerScaleQueriesIndices_pure args f xs h]; rfl
  | neg x =>
    simp only [hasScaleQuery] at h
    rw [lowerScaleQueries, lowerScaleQueries_pure args f x h]; rfl
  | «not» x =>
    simp only [hasScaleQuery] at h
    rw [lowerScaleQueries, lowerScaleQueries_pure args f x h]; rfl
  | binary op x y =>
    simp only [hasScaleQuery, Bool.or_eq_false_iff] at h
    rw [lowerScaleQueries, lowerScaleQueries_pure args f x h.1,
      lowerScaleQueries_pure args f y h.2]; rfl
  | conditional a b c =>
    simp only [hasScaleQuery, Bool.or_eq_false_iff] at h
    rw [lowerScaleQueries, lowerScaleQueries_pure args f a h.1.1,
      lowerScaleQueries_pure args f b h.1.2, lowerScaleQueries_pure args f c h.2]; rfl
  | ident _ | integer _ | decimal _ | string _ | boolean _ | layout _ _ _ | layoutMap _ _ =>
    simp [lowerScaleQueries]
termination_by sizeOf v
decreasing_by all_goals decreasing_tactic

theorem lowerScaleQueriesValues_pure (args : ScaleArgs) (f : Expr.Frame) (xs : List Value)
    (h : valuesHaveScaleQuery xs = Bool.false) : lowerScaleQueriesValues args f xs = .ok xs := by
  cases xs with
  | nil => simp [lowerScaleQueriesValues]
  | cons x xs =>
    simp only [valuesHaveScaleQuery, Bool.or_eq_false_iff] at h
    rw [lowerScaleQueriesValues, lowerScaleQueries_pure args f x h.1,
      lowerScaleQueriesValues_pure args f xs h.2]; rfl
termination_by sizeOf xs
decreasing_by all_goals decreasing_tactic

theorem lowerScaleQueriesArgs_pure (args : ScaleArgs) (f : Expr.Frame) (xs : List Argument)
    (h : argsHaveScaleQuery xs = Bool.false) : lowerScaleQueriesArgs args f xs = .ok xs := by
  cases xs with
  | nil => simp [lowerScaleQueriesArgs]
  | cons a xs =>
    cases a with
    | pos x =>
      simp only [argsHaveScaleQuery, Bool.or_eq_false_iff] at h
      rw [lowerScaleQueriesArgs, lowerScaleQueries_pure args f x h.1,
        lowerScaleQueriesArgs_pure args f xs h.2]; rfl
    | keyword k x =>
      simp only [argsHaveScaleQuery, Bool.or_eq_false_iff] at h
      rw [lowerScaleQueriesArgs, lowerScaleQueries_pure args f x h.1,
        lowerScaleQueriesArgs_pure args f xs h.2]; rfl
termination_by sizeOf xs
decreasing_by all_goals decreasing_tactic

theorem lowerScaleQueriesIndices_pure (args : ScaleArgs) (f : Expr.Frame) (xs : List Index)
    (h : indicesHaveScaleQuery xs = Bool.false) : lowerScaleQueriesIndices args f xs = .ok xs := by
  cases xs with
  | nil => simp [lowerScaleQueriesIndices]
  | cons idx xs =>
    cases idx with
    | atIndex x =>
      simp only [indicesHaveScaleQuery, Bool.or_eq_false_iff] at h
      rw [lowerScaleQueriesIndices, lowerScaleQueries_pure args f x h.1,
        lowerScaleQueriesIndices_pure args f xs h.2]; rfl
    | slice lo hi =>
      cases lo with
      | none =>
        cases hi with
        | none =>
          simp only [indicesHaveScaleQuery, Bool.false_or] at h
          rw [lowerScaleQueriesIndices.eq_def]
          simp [lowerScaleQueriesIndices_pure args f xs h, bind, Except.bind, pure, Except.pure]
        | some y =>
          simp only [indicesHaveScaleQuery, Bool.false_or, Bool.or_eq_false_iff] at h
          rw [lowerScaleQueriesIndices.eq_def]
          simp [lowerScaleQueries_pure args f y h.1, lowerScaleQueriesIndices_pure args f xs h.2,
            bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
      | some x =>
        cases hi with
        | none =>
          simp only [indicesHaveScaleQuery, Bool.or_false, Bool.or_eq_false_iff] at h
          rw [lowerScaleQueriesIndices.eq_def]
          simp [lowerScaleQueries_pure args f x h.1, lowerScaleQueriesIndices_pure args f xs h.2,
            bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
        | some y =>
          simp only [indicesHaveScaleQuery, Bool.or_eq_false_iff] at h
          rw [lowerScaleQueriesIndices.eq_def]
          simp [lowerScaleQueries_pure args f x h.1.1, lowerScaleQueries_pure args f y h.1.2,
            lowerScaleQueriesIndices_pure args f xs h.2,
            bind, Except.bind, pure, Except.pure, Functor.map, Except.map]
termination_by sizeOf xs
decreasing_by all_goals decreasing_tactic
end

/-- `evalScaleExpr` agrees identically with `Expr.eval` on every pure TileLang expression. -/
theorem evalScaleExpr_eq_eval_of_pure (args : ScaleArgs) (f : Expr.Frame) (v : Value)
    (h : hasScaleQuery v = Bool.false) :
    evalScaleExpr args f v = Expr.eval f v := by
  unfold evalScaleExpr
  rw [lowerScaleQueries_pure args f v h]
  rfl

/-- `Expr.eval` is independent of `DistState` memory on expressions without buffer reads. -/
theorem eval_memory_indep (f : Expr.Frame) (σ₁ σ₂ : DistState) (v : Value)
    (h : readsMemory v = Bool.false) :
    Expr.eval { f with memory := σ₁ } v = Expr.eval { f with memory := σ₂ } v := by
  rw [Expr.eval.eq_def, Expr.eval.eq_def]
  split
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
  · rename_i x _
    simp only [readsMemory] at h
    rw [eval_memory_indep f σ₁ σ₂ x h]
  · rename_i x
    simp only [readsMemory] at h
    rw [eval_memory_indep f σ₁ σ₂ x h]
  · rename_i x y
    simp only [readsMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1, eval_memory_indep f σ₁ σ₂ y h.2]
  · rename_i x y
    simp only [readsMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1, eval_memory_indep f σ₁ σ₂ y h.2]
  · rename_i op x y _ _
    simp only [readsMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1, eval_memory_indep f σ₁ σ₂ y h.2]
  · rename_i yes cond no
    simp only [readsMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ cond h.1.2, eval_memory_indep f σ₁ σ₂ yes h.1.1,
      eval_memory_indep f σ₁ σ₂ no h.2]
  · rename_i cond yes no
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ cond h.1, eval_memory_indep f σ₁ σ₂ yes h.2.1,
      eval_memory_indep f σ₁ σ₂ no h.2.2.1]
  · rename_i x
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1]; rfl
  · rename_i x
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1]; rfl
  · rename_i x
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1]; rfl
  · rename_i x
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1]; rfl
  · rename_i x
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1]; rfl
  · rename_i x y
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1, eval_memory_indep f σ₁ σ₂ y h.2.1]; rfl
  · rename_i x y
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1, eval_memory_indep f σ₁ σ₂ y h.2.1]; rfl
  · rfl -- `T.shuffle_elect` reads only the reserved bindings (#2804 P4)
  · rename_i x y
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1, eval_memory_indep f σ₁ σ₂ y h.2.1]
  · rename_i x y
    simp only [readsMemory, argsReadMemory, Bool.or_eq_false_iff] at h
    rw [eval_memory_indep f σ₁ σ₂ x h.1, eval_memory_indep f σ₁ σ₂ y h.2.1]
  · simp [readsMemory] at h
  · rfl
termination_by sizeOf v
decreasing_by all_goals decreasing_tactic

mutual
private theorem lowerScaleQueries_preserves_readsMemory (args : ScaleArgs) (f : Expr.Frame)
    (v v' : Value) (hm : readsMemory v = Bool.false)
    (hl : lowerScaleQueries args f v = .ok v') : readsMemory v' = Bool.false := by
  cases v with
  | call callee callArgs =>
    rw [lowerScaleQueries.eq_def] at hl
    dsimp only at hl
    by_cases hq : isScaleScalarQuery callee = Bool.true
    · simp only [hq, ↓reduceIte] at hl
      have zeroArg : ∀ c,
          (if callArgs.isEmpty = Bool.true then
              (evalQueryNat args c none >>= fun n => pure (Value.integer n))
            else .error s!"{c} takes no arguments") = .ok v' →
          readsMemory v' = Bool.false := by
        intro c hc
        split at hc
        · obtain ⟨n, -, hn⟩ := ScaleArgs.bind_eq_ok_iff.1 hc
          cases hn; simp [readsMemory]
        · cases hc
      split at hl
      · exact zeroArg _ hl
      · exact zeroArg _ hl
      · exact zeroArg _ hl
      · exact zeroArg _ hl
      · exact zeroArg _ hl
      · split at hl
        · obtain ⟨n, -, hn⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
          cases hn; simp [readsMemory]
        · obtain ⟨_, _, h1⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
          obtain ⟨_, _, h2⟩ := ScaleArgs.bind_eq_ok_iff.1 h1
          obtain ⟨_, _, h3⟩ := ScaleArgs.bind_eq_ok_iff.1 h2
          obtain ⟨_, _, h4⟩ := ScaleArgs.bind_eq_ok_iff.1 h3
          cases h4; simp [readsMemory]
        · obtain ⟨_, _, h1⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
          obtain ⟨_, _, h2⟩ := ScaleArgs.bind_eq_ok_iff.1 h1
          obtain ⟨_, _, h3⟩ := ScaleArgs.bind_eq_ok_iff.1 h2
          obtain ⟨_, _, h4⟩ := ScaleArgs.bind_eq_ok_iff.1 h3
          cases h4; simp [readsMemory]
        · cases hl
    · simp only [hq, Bool.false_eq_true, ↓reduceIte] at hl
      obtain ⟨as', ha, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
      cases heq
      simp only [readsMemory] at hm ⊢
      exact lowerScaleQueriesArgs_preserves_readsMemory args f callArgs as' hm ha
  | index _ _ => simp [readsMemory] at hm
  | list xs =>
    simp only [readsMemory] at hm
    rw [lowerScaleQueries] at hl
    obtain ⟨xs', hx, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
    cases heq
    simp only [readsMemory]
    exact lowerScaleQueriesValues_preserves_readsMemory args f xs xs' hm hx
  | tuple xs =>
    simp only [readsMemory] at hm
    rw [lowerScaleQueries] at hl
    obtain ⟨xs', hx, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
    cases heq
    simp only [readsMemory]
    exact lowerScaleQueriesValues_preserves_readsMemory args f xs xs' hm hx
  | neg x =>
    simp only [readsMemory] at hm
    rw [lowerScaleQueries] at hl
    obtain ⟨x', hx, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
    cases heq
    simp only [readsMemory]
    exact lowerScaleQueries_preserves_readsMemory args f x x' hm hx
  | «not» x =>
    simp only [readsMemory] at hm
    rw [lowerScaleQueries] at hl
    obtain ⟨x', hx, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
    cases heq
    simp only [readsMemory]
    exact lowerScaleQueries_preserves_readsMemory args f x x' hm hx
  | binary op x y =>
    simp only [readsMemory, Bool.or_eq_false_iff] at hm
    rw [lowerScaleQueries] at hl
    obtain ⟨x', hx, h1⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
    obtain ⟨y', hy, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 h1
    cases heq
    simp [readsMemory, lowerScaleQueries_preserves_readsMemory args f x x' hm.1 hx,
      lowerScaleQueries_preserves_readsMemory args f y y' hm.2 hy]
  | conditional a b c =>
    simp only [readsMemory, Bool.or_eq_false_iff] at hm
    rw [lowerScaleQueries] at hl
    obtain ⟨a', ha, h1⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
    obtain ⟨b', hb, h2⟩ := ScaleArgs.bind_eq_ok_iff.1 h1
    obtain ⟨c', hc, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 h2
    cases heq
    simp [readsMemory, lowerScaleQueries_preserves_readsMemory args f a a' hm.1.1 ha,
      lowerScaleQueries_preserves_readsMemory args f b b' hm.1.2 hb,
      lowerScaleQueries_preserves_readsMemory args f c c' hm.2 hc]
  | ident _ | integer _ | decimal _ | string _ | boolean _ | layout _ _ _ | layoutMap _ _ =>
    rw [lowerScaleQueries.eq_def] at hl; cases hl; exact hm
termination_by sizeOf v
decreasing_by all_goals decreasing_tactic

private theorem lowerScaleQueriesValues_preserves_readsMemory (args : ScaleArgs) (f : Expr.Frame)
    (xs xs' : List Value) (hm : valuesReadMemory xs = Bool.false)
    (hl : lowerScaleQueriesValues args f xs = .ok xs') : valuesReadMemory xs' = Bool.false := by
  cases xs with
  | nil => rw [lowerScaleQueriesValues.eq_def] at hl; cases hl; exact hm
  | cons x xs =>
    simp only [valuesReadMemory, Bool.or_eq_false_iff] at hm
    rw [lowerScaleQueriesValues] at hl
    obtain ⟨x', hx, h1⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
    obtain ⟨rest', hxs, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 h1
    cases heq
    simp [valuesReadMemory, lowerScaleQueries_preserves_readsMemory args f x x' hm.1 hx,
      lowerScaleQueriesValues_preserves_readsMemory args f xs rest' hm.2 hxs]
termination_by sizeOf xs
decreasing_by all_goals decreasing_tactic

private theorem lowerScaleQueriesArgs_preserves_readsMemory (args : ScaleArgs) (f : Expr.Frame)
    (xs xs' : List Argument) (hm : argsReadMemory xs = Bool.false)
    (hl : lowerScaleQueriesArgs args f xs = .ok xs') : argsReadMemory xs' = Bool.false := by
  cases xs with
  | nil => rw [lowerScaleQueriesArgs.eq_def] at hl; cases hl; exact hm
  | cons a xs =>
    cases a with
    | pos x =>
      simp only [argsReadMemory, Bool.or_eq_false_iff] at hm
      rw [lowerScaleQueriesArgs] at hl
      obtain ⟨x', hx, h1⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
      obtain ⟨rest', hxs, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 h1
      cases heq
      simp [argsReadMemory, lowerScaleQueries_preserves_readsMemory args f x x' hm.1 hx,
        lowerScaleQueriesArgs_preserves_readsMemory args f xs rest' hm.2 hxs]
    | keyword k x =>
      simp only [argsReadMemory, Bool.or_eq_false_iff] at hm
      rw [lowerScaleQueriesArgs] at hl
      obtain ⟨x', hx, h1⟩ := ScaleArgs.bind_eq_ok_iff.1 hl
      obtain ⟨rest', hxs, heq⟩ := ScaleArgs.bind_eq_ok_iff.1 h1
      cases heq
      simp [argsReadMemory, lowerScaleQueries_preserves_readsMemory args f x x' hm.1 hx,
        lowerScaleQueriesArgs_preserves_readsMemory args f xs rest' hm.2 hxs]
termination_by sizeOf xs
decreasing_by all_goals decreasing_tactic
end

mutual
private theorem lowerScaleQueries_memory_indep (args : ScaleArgs) (f : Expr.Frame)
    (σ₁ σ₂ : DistState) (v : Value) (h : readsMemory v = Bool.false) :
    lowerScaleQueries args { f with memory := σ₁ } v =
      lowerScaleQueries args { f with memory := σ₂ } v := by
  cases v with
  | call callee callArgs =>
    rw [lowerScaleQueries.eq_def, lowerScaleQueries.eq_def]
    dsimp only
    by_cases hq : isScaleScalarQuery callee = Bool.true
    · simp only [hq, ↓reduceIte]
      split
      · rfl
      · rfl
      · rfl
      · rfl
      · rfl
      · split
        · rfl
        · rename_i d
          simp only [readsMemory, argsReadMemory, Bool.or_false] at h
          rw [lowerScaleQueries_memory_indep args f σ₁ σ₂ d h]
          cases hd : lowerScaleQueries args { f with memory := σ₂ } d with
          | error _ => rfl
          | ok d' =>
            have hmd' := lowerScaleQueries_preserves_readsMemory args _ d d' h hd
            simp only [bind, Except.bind]
            rw [eval_memory_indep f σ₁ σ₂ d' hmd']
        · rename_i d
          simp only [readsMemory, argsReadMemory, Bool.or_false] at h
          rw [lowerScaleQueries_memory_indep args f σ₁ σ₂ d h]
          cases hd : lowerScaleQueries args { f with memory := σ₂ } d with
          | error _ => rfl
          | ok d' =>
            have hmd' := lowerScaleQueries_preserves_readsMemory args _ d d' h hd
            simp only [bind, Except.bind]
            rw [eval_memory_indep f σ₁ σ₂ d' hmd']
        · rfl
    · simp only [hq, Bool.false_eq_true, ↓reduceIte]
      simp only [readsMemory] at h
      rw [lowerScaleQueriesArgs_memory_indep args f σ₁ σ₂ callArgs h]
  | index _ _ => simp [readsMemory] at h
  | list xs =>
    simp only [readsMemory] at h
    rw [lowerScaleQueries, lowerScaleQueries,
      lowerScaleQueriesValues_memory_indep args f σ₁ σ₂ xs h]
  | tuple xs =>
    simp only [readsMemory] at h
    rw [lowerScaleQueries, lowerScaleQueries,
      lowerScaleQueriesValues_memory_indep args f σ₁ σ₂ xs h]
  | neg x =>
    simp only [readsMemory] at h
    rw [lowerScaleQueries, lowerScaleQueries, lowerScaleQueries_memory_indep args f σ₁ σ₂ x h]
  | «not» x =>
    simp only [readsMemory] at h
    rw [lowerScaleQueries, lowerScaleQueries, lowerScaleQueries_memory_indep args f σ₁ σ₂ x h]
  | binary op x y =>
    simp only [readsMemory, Bool.or_eq_false_iff] at h
    rw [lowerScaleQueries, lowerScaleQueries,
      lowerScaleQueries_memory_indep args f σ₁ σ₂ x h.1,
      lowerScaleQueries_memory_indep args f σ₁ σ₂ y h.2]
  | conditional a b c =>
    simp only [readsMemory, Bool.or_eq_false_iff] at h
    rw [lowerScaleQueries, lowerScaleQueries,
      lowerScaleQueries_memory_indep args f σ₁ σ₂ a h.1.1,
      lowerScaleQueries_memory_indep args f σ₁ σ₂ b h.1.2,
      lowerScaleQueries_memory_indep args f σ₁ σ₂ c h.2]
  | ident _ | integer _ | decimal _ | string _ | boolean _ | layout _ _ _ | layoutMap _ _ =>
    simp [lowerScaleQueries]
termination_by sizeOf v
decreasing_by all_goals decreasing_tactic

private theorem lowerScaleQueriesValues_memory_indep (args : ScaleArgs) (f : Expr.Frame)
    (σ₁ σ₂ : DistState) (xs : List Value) (h : valuesReadMemory xs = Bool.false) :
    lowerScaleQueriesValues args { f with memory := σ₁ } xs =
      lowerScaleQueriesValues args { f with memory := σ₂ } xs := by
  cases xs with
  | nil => simp [lowerScaleQueriesValues]
  | cons x xs =>
    simp only [valuesReadMemory, Bool.or_eq_false_iff] at h
    rw [lowerScaleQueriesValues, lowerScaleQueriesValues,
      lowerScaleQueries_memory_indep args f σ₁ σ₂ x h.1,
      lowerScaleQueriesValues_memory_indep args f σ₁ σ₂ xs h.2]
termination_by sizeOf xs
decreasing_by all_goals decreasing_tactic

private theorem lowerScaleQueriesArgs_memory_indep (args : ScaleArgs) (f : Expr.Frame)
    (σ₁ σ₂ : DistState) (xs : List Argument) (h : argsReadMemory xs = Bool.false) :
    lowerScaleQueriesArgs args { f with memory := σ₁ } xs =
      lowerScaleQueriesArgs args { f with memory := σ₂ } xs := by
  cases xs with
  | nil => simp [lowerScaleQueriesArgs]
  | cons a xs =>
    cases a with
    | pos x =>
      simp only [argsReadMemory, Bool.or_eq_false_iff] at h
      rw [lowerScaleQueriesArgs, lowerScaleQueriesArgs,
        lowerScaleQueries_memory_indep args f σ₁ σ₂ x h.1,
        lowerScaleQueriesArgs_memory_indep args f σ₁ σ₂ xs h.2]
    | keyword k x =>
      simp only [argsReadMemory, Bool.or_eq_false_iff] at h
      rw [lowerScaleQueriesArgs, lowerScaleQueriesArgs,
        lowerScaleQueries_memory_indep args f σ₁ σ₂ x h.1,
        lowerScaleQueriesArgs_memory_indep args f σ₁ σ₂ xs h.2]
termination_by sizeOf xs
decreasing_by all_goals decreasing_tactic
end

/-- Every memory-free TileScale expression (including all rank, thread, block, warp, and lane
queries with pure axis operands) is completely independent of `DistState` memory. -/
theorem evalScaleExpr_memory_indep (args : ScaleArgs) (f : Expr.Frame) (σ₁ σ₂ : DistState)
    (v : Value) (h : readsMemory v = Bool.false) :
    evalScaleExpr args { f with memory := σ₁ } v =
      evalScaleExpr args { f with memory := σ₂ } v := by
  unfold evalScaleExpr
  rw [lowerScaleQueries_memory_indep args f σ₁ σ₂ v h]
  cases hl : lowerScaleQueries args { f with memory := σ₂ } v with
  | error _ => rfl
  | ok v' =>
    have hmv' := lowerScaleQueries_preserves_readsMemory args _ v v' h hl
    exact eval_memory_indep f σ₁ σ₂ v' hmv'

/-! ### Exact evaluation theorems for individual rank/thread/block/warp/lane queries -/

private theorem eval_integer_of_lt (f : Expr.Frame) {n : Nat} (h : n < int32Limit) :
    Expr.eval f (.integer n) = .ok (.integer (Int.ofNat n)) := by
  have h' : n < 2147483648 := by unfold int32Limit at h; omega
  rw [Expr.eval.eq_def]
  simp [h', bind, Except.bind, pure, Except.pure]

theorem evalScaleExpr_get_rank {args : ScaleArgs} (hv : args.Valid) (f : Expr.Frame) :
    evalScaleExpr args f (.call `T.get_rank []) = .ok (.integer (Int.ofNat args.rank)) := by
  have hr : args.rank < int32Limit := Nat.lt_trans hv.rank_lt hv.numRanks_lt
  simp [evalScaleExpr, lowerScaleQueries, isScaleScalarQuery, evalQueryNat, checkedNat,
    hv.rank_lt, hr, bind, Except.bind, pure, Except.pure, eval_integer_of_lt f hr]

theorem evalScaleExpr_get_num_ranks {args : ScaleArgs} (hv : args.Valid) (f : Expr.Frame) :
    evalScaleExpr args f (.call `T.get_num_ranks []) = .ok (.integer (Int.ofNat args.numRanks)) := by
  have hpos : 0 < args.numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) hv.rank_lt
  simp [evalScaleExpr, lowerScaleQueries, isScaleScalarQuery, evalQueryNat, checkedNat,
    hpos, hv.numRanks_lt, bind, Except.bind, pure, Except.pure, eval_integer_of_lt f hv.numRanks_lt]

private theorem getElem_lt_of_inBounds {xs bs : List Nat} (hb : Expr.inBounds xs bs = Bool.true)
    {i : Nat} (hi : i < xs.length) (hbl : xs.length = bs.length) :
    xs[i] < bs[i]'(hbl ▸ hi) := by
  induction xs generalizing bs i with
  | nil => simp at hi
  | cons x xs ih =>
    cases bs with
    | nil => simp at hbl
    | cons b bs =>
      simp only [Expr.inBounds, Bool.and_eq_true, decide_eq_true_eq] at hb
      cases i with
      | zero => exact hb.1
      | succ j => exact ih hb.2 (Nat.lt_of_succ_lt_succ hi) (by simpa using hbl)

theorem evalScaleExpr_get_thread_binding {args : ScaleArgs} (hv : args.Valid) (f : Expr.Frame)
    {d : Nat} (hd : d < 3) :
    evalScaleExpr args f (.call `T.get_thread_binding [.pos (.integer d)]) =
      .ok (.integer (Int.ofNat (args.threadCoord[d]'(by rw [hv.threadCoord_len]; exact hd)))) := by
  have hd31 : d < int32Limit := by unfold int32Limit; omega
  have hlen : args.threadCoord.length = args.threads.length := by
    rw [hv.threadCoord_len, hv.threads_len]
  have hci : d < args.threadCoord.length := by rw [hv.threadCoord_len]; exact hd
  have hti : d < args.threads.length := by rw [hv.threads_len]; exact hd
  have hlt : args.threadCoord[d]'hci < args.threads[d]'hti :=
    getElem_lt_of_inBounds hv.threadCoord_inBounds hci hlen
  have hext : args.threads[d]'hti < int32Limit :=
    (hv.threads_bounds _ (List.getElem_mem hti)).2
  have hclt : args.threadCoord[d]'hci < int32Limit := Nat.lt_trans hlt hext
  have hdInt : (0 : Int) ≤ (d : Int) ∧ (d : Int) < 3 := by omega
  simp [evalScaleExpr, lowerScaleQueries, isScaleScalarQuery, eval_integer_of_lt f hd31,
    evalScalarInt, evalQueryNat, checkedNat, hdInt.1, hdInt.2, hv.threads_len,
    hv.threadCoord_len, List.getElem?_eq_getElem hci, List.getElem?_eq_getElem hti,
    hlt, hclt, bind, Except.bind, pure, Except.pure, eval_integer_of_lt f hclt]

theorem evalScaleExpr_get_thread_binding_default {args : ScaleArgs} (hv : args.Valid)
    (f : Expr.Frame) :
    evalScaleExpr args f (.call `T.get_thread_binding []) =
      .ok (.integer (Int.ofNat (args.threadCoord[0]'(by rw [hv.threadCoord_len]; omega)))) := by
  have hlen : args.threadCoord.length = args.threads.length := by
    rw [hv.threadCoord_len, hv.threads_len]
  have hci : 0 < args.threadCoord.length := by rw [hv.threadCoord_len]; omega
  have hti : 0 < args.threads.length := by rw [hv.threads_len]; omega
  have hlt : args.threadCoord[0]'hci < args.threads[0]'hti :=
    getElem_lt_of_inBounds hv.threadCoord_inBounds hci hlen
  have hext : args.threads[0]'hti < int32Limit :=
    (hv.threads_bounds _ (List.getElem_mem hti)).2
  have hclt : args.threadCoord[0]'hci < int32Limit := Nat.lt_trans hlt hext
  simp [evalScaleExpr, lowerScaleQueries, isScaleScalarQuery, evalQueryNat, checkedNat,
    hv.threads_len, hv.threadCoord_len, hlt, hclt, bind, Except.bind, pure, Except.pure,
    eval_integer_of_lt f hclt]

theorem evalScaleExpr_get_thread_extent {args : ScaleArgs} (hv : args.Valid) (f : Expr.Frame)
    {d : Nat} (hd : d < 3) :
    evalScaleExpr args f (.call `T.get_thread_extent [.keyword `dim (.integer d)]) =
      .ok (.integer (Int.ofNat (args.threads[d]'(by rw [hv.threads_len]; exact hd)))) := by
  have hd31 : d < int32Limit := by unfold int32Limit; omega
  have hti : d < args.threads.length := by rw [hv.threads_len]; exact hd
  have ⟨hpos, hext⟩ := hv.threads_bounds _ (List.getElem_mem hti)
  have hdInt : (0 : Int) ≤ (d : Int) ∧ (d : Int) < 3 := by omega
  simp [evalScaleExpr, lowerScaleQueries, isScaleScalarQuery, eval_integer_of_lt f hd31,
    evalScalarInt, evalQueryNat, checkedNat, hdInt.1, hdInt.2, hv.threads_len,
    List.getElem?_eq_getElem hti, hpos, hext, bind, Except.bind, pure, Except.pure,
    eval_integer_of_lt f hext]

theorem evalScaleExpr_get_block_binding {args : ScaleArgs} (hv : args.Valid) (f : Expr.Frame)
    {d : Nat} (hd : d < args.grid.length) :
    evalScaleExpr args f (.call `T.get_block_binding [.pos (.integer d)]) =
      .ok (.integer (Int.ofNat (args.cta.pid[d]'(by rw [hv.pid_len]; exact hd)))) := by
  have hd31 : d < int32Limit := by unfold int32Limit; have := hv.grid_len_hi; omega
  have hpi : d < args.cta.pid.length := by rw [hv.pid_len]; exact hd
  have hlt : args.cta.pid[d]'hpi < args.grid[d]'hd :=
    getElem_lt_of_inBounds hv.pid_inBounds hpi hv.pid_len
  have hext : args.grid[d]'hd < int32Limit :=
    (hv.grid_bounds _ (List.getElem_mem hd)).2
  have hplt : args.cta.pid[d]'hpi < int32Limit := Nat.lt_trans hlt hext
  have hdInt : (0 : Int) ≤ (d : Int) := by omega
  simp [evalScaleExpr, lowerScaleQueries, isScaleScalarQuery, eval_integer_of_lt f hd31,
    evalScalarInt, evalQueryNat, checkedNat, hdInt, hd, hv.pid_len, hlt, hplt,
    bind, Except.bind, pure, Except.pure, eval_integer_of_lt f hplt]

theorem evalScaleExpr_get_lane_idx {args : ScaleArgs} (hv : args.Valid) (f : Expr.Frame) :
    evalScaleExpr args f (.call `T.get_lane_idx []) = .ok (.integer (Int.ofNat args.laneIdx)) := by
  have hl : args.laneIdx < int32Limit := by
    have := args.laneIdx_lt_warpSize; unfold warpSize int32Limit at *; omega
  simp [evalScaleExpr, lowerScaleQueries, isScaleScalarQuery, evalQueryNat, checkedNat,
    hv.threads_len, hv.threadCoord_len, hv.threadCoord_inBounds, hl, bind, Except.bind,
    pure, Except.pure, eval_integer_of_lt f hl]

theorem evalScaleExpr_get_warp_idx {args : ScaleArgs} (hv : args.Valid) (f : Expr.Frame) :
    evalScaleExpr args f (.call `T.get_warp_idx []) = .ok (.integer (Int.ofNat args.warpIdx)) := by
  have htid : args.linearThreadIdx < args.threads.prod :=
    args.linearThreadIdx_lt_prod hv.threads_len hv.threadCoord_len hv.threadCoord_inBounds
  have hw : args.warpIdx < int32Limit := by
    unfold ScaleArgs.warpIdx warpSize
    have hdiv : args.linearThreadIdx / 32 ≤ args.linearThreadIdx := Nat.div_le_self _ _
    exact Nat.lt_of_le_of_lt hdiv (Nat.lt_trans htid hv.threads_prod_lt)
  simp [evalScaleExpr, lowerScaleQueries, isScaleScalarQuery, evalQueryNat, checkedNat,
    hv.threads_len, hv.threadCoord_len, hv.threadCoord_inBounds, hv.threads_prod_lt,
    hw, bind, Except.bind, pure, Except.pure, eval_integer_of_lt f hw]

theorem evalQueryNat_invalid_thread_axis (args : ScaleArgs) {d : Int} (h : d < 0 ∨ 3 ≤ d) :
    (evalQueryNat args `T.get_thread_binding (some d)).toOption = none := by
  have hf : ¬ (0 ≤ d ∧ d < 3) := by omega
  unfold evalQueryNat
  simp [hf, Except.toOption]

theorem evalScaleExpr_get_rank_rejects_arg (args : ScaleArgs) (f : Expr.Frame) (a : Argument)
    (as : List Argument) :
    (evalScaleExpr args f (.call `T.get_rank (a :: as))).toOption = none := by
  unfold evalScaleExpr lowerScaleQueries
  simp [isScaleScalarQuery, bind, Except.bind, Except.toOption]

/-! ## 4. `T.address_of` and buffer/slice operand resolution -/

/-- Resolve a whole buffer (`buf`) or sliced buffer view (`buf[lo:hi, ...]`) under `args` and `f`. -/
def evalRegionOperand (args : ScaleArgs) (f : Expr.Frame) : Value → Except String Expr.Region
  | .ident n =>
    match f.names.lookup n with
    | some (.region r) => .ok r
    | _ => .error s!"unknown buffer {n}"
  | .index n coords => do
    let r ← match f.names.lookup n with
      | some (.region r) => .ok r
      | _ => .error s!"unknown buffer {n}"
    r.select (← evalScaleSubscripts args f coords)
  | _ => .error "expected a buffer name or indexed view"

/-- Evaluate `T.address_of(buf[i_0, ..., i_{k-1}])`, returning both the resolved physical
cell `Addr` and the source buffer's `Expr.Region`. Follows `Program.accepted`: rejects
bare buffer identifiers, slices, empty index lists, non-buffer operands, rank mismatches,
and out-of-bounds indices. -/
def evalAddressOfWithRegion (args : ScaleArgs) (f : Expr.Frame) :
    Value → Except String (Addr × Expr.Region)
  | .call `T.address_of [.pos (.index buf coords)] =>
    if coords.isEmpty then .error "T.address_of requires at least one element index"
    else match f.names.lookup buf with
      | some (.region view) => do
        let idx ← coords.mapM fun
          | .atIndex x => do
            let i ← evalScaleInt args f x
            if 0 ≤ i then .ok i.toNat else .error "T.address_of: negative element index"
          | .slice .. => .error "T.address_of does not admit slice subscripts"
        let selected ← view.select (idx.map fun i => Expr.Subscript.point (Int.ofNat i))
        if selected.axes.isEmpty then .ok (selected.base, view)
        else .error "T.address_of must select a single element"
      | _ => .error s!"T.address_of: unknown buffer {buf}"
  | .call `T.address_of _ =>
    .error "T.address_of requires a single indexed buffer element buf[i, ...]"
  | _ => .error "expected a T.address_of(...) expression"

/-- Evaluate `T.address_of(buf[i_0, ..., i_{k-1}])` to its physical `VeriTile.Dist.Addr`. -/
def evalAddressOf (args : ScaleArgs) (f : Expr.Frame) (v : Value) : Except String Addr :=
  Prod.fst <$> evalAddressOfWithRegion args f v

/-- Build the contiguous list of `count` physical addresses starting at `start` inside a
dense buffer `view`, validating that `[start.offset, start.offset + count)` stays within
`[view.base.offset, view.base.offset + view.extents.prod)`. -/
def denseCellRange (view : Expr.Region) (start : Addr) (count : Nat) :
    Except String (List Addr) :=
  if view.layout != (Expr.denseAxes view.extents).map (fun ax => (ax.extent, ax.stride)) then
    .error "contiguous address range requires a dense row-major buffer"
  else if start.space != view.base.space || start.region != view.base.region then
    .error "address does not belong to buffer"
  else if view.base.offset ≤ start.offset ∧
      start.offset + count ≤ view.base.offset + view.extents.prod then
    .ok ((List.range count).map fun k => { start with offset := start.offset + k })
  else .error "address range extends outside buffer bounds"

/-- Resolve `T.address_of(buf[i, ...])` together with a contiguous element count `count`
(as used by `T.put_block`, `T.get_block`, `T.put_warp`, `T.get_warp`). -/
def evalAddressRange (args : ScaleArgs) (f : Expr.Frame) (addrExpr : Value) (count : Nat) :
    Except String (List Addr) := do
  let (start, view) ← evalAddressOfWithRegion args f addrExpr
  denseCellRange view start count

/-! ### `address_of` bounds, space preservation, injectivity, and rejection theorems -/

/-- Soundness of `evalAddressOf`: any successful `T.address_of(buf[...])` resolves to an
in-bounds cell of `buf`, lying in `view.cells` and `view.addrs`, preserving `space` and
`region`, at offset `view.base.offset + offsetOf idx view.axes`. -/
theorem evalAddressOfWithRegion_spec {args : ScaleArgs} {f : Expr.Frame} {v : Value}
    {p : Addr} {view : Expr.Region} (h : evalAddressOfWithRegion args f v = .ok (p, view)) :
    ∃ buf coords idx,
      v = .call `T.address_of [.pos (.index buf coords)] ∧
      f.names.lookup buf = some (.region view) ∧
      Expr.inBounds idx view.extents = Bool.true ∧
      p = view.addrAt idx ∧
      p ∈ view.cells ∧
      p ∈ view.addrs ∧
      p.space = view.base.space ∧
      p.region = view.base.region := by
  unfold evalAddressOfWithRegion at h
  split at h
  · rename_i buf coords
    cases hne : coords.isEmpty with
    | «true» => simp [hne] at h
    | «false» =>
      simp only [hne, Bool.false_eq_true, ↓reduceIte] at h
      cases hlk : f.names.lookup buf with
      | none => simp [hlk] at h
      | some sc =>
        cases sc with
        | region r =>
          simp only [hlk] at h
          obtain ⟨idx, -, h1⟩ := ScaleArgs.bind_eq_ok_iff.1 h
          obtain ⟨sel, hsel, h2⟩ := ScaleArgs.bind_eq_ok_iff.1 h1
          cases hax : sel.axes.isEmpty with
          | «false» => simp [hax] at h2
          | «true» =>
            simp only [hax, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at h2
            rcases h2 with ⟨rfl, rfl⟩
            obtain ⟨hb, hselEq⟩ := Expr.select_points.1 hsel
            have hbase : sel.base = r.addrAt idx := by rw [hselEq]
            have hmemAddrs : r.addrAt idx ∈ r.addrs :=
              List.mem_map.2 ⟨idx, Expr.mem_indices.2 hb, rfl⟩
            have hmemCells : r.addrAt idx ∈ r.cells := Expr.mem_cells.2 hmemAddrs
            exact ⟨buf, coords, idx, rfl, hlk, hb, hbase,
              hbase ▸ hmemCells, hbase ▸ hmemAddrs, by rw [hbase]; rfl,
              by rw [hbase]; rfl⟩
        | _ => simp [hlk] at h
  · cases h
  · cases h

/-- Bounds of `Expr.offsetOf` on a dense row-major region. -/
theorem offsetOf_denseAxes_lt : ∀ {shape idx : List Nat},
    Expr.inBounds idx shape = Bool.true →
    Expr.offsetOf idx (Expr.denseAxes shape) < shape.prod
  | [], [], _ => by simp [Expr.offsetOf]
  | [], _ :: _, h => by simp [Expr.inBounds] at h
  | _ :: _, [], h => by simp [Expr.inBounds] at h
  | n :: ns, i :: is, h => by
    simp only [Expr.inBounds, Bool.and_eq_true, decide_eq_true_eq] at h
    have ih := offsetOf_denseAxes_lt h.2
    simp only [Expr.denseAxes, Expr.offsetOf, List.prod_cons]
    have hmul : (i + 1) * ns.prod ≤ n * ns.prod := Nat.mul_le_mul_right ns.prod h.1
    nlinarith

/-- Injectivity of `Expr.offsetOf` on a dense row-major region: distinct in-bounds
index tuples yield distinct flat offsets. -/
theorem offsetOf_denseAxes_inj : ∀ {shape idx₁ idx₂ : List Nat},
    Expr.inBounds idx₁ shape = Bool.true →
    Expr.inBounds idx₂ shape = Bool.true →
    Expr.offsetOf idx₁ (Expr.denseAxes shape) = Expr.offsetOf idx₂ (Expr.denseAxes shape) →
    idx₁ = idx₂
  | [], [], [], _, _, _ => rfl
  | [], _ :: _, _, h, _, _ => by simp [Expr.inBounds] at h
  | [], _, _ :: _, _, h, _ => by simp [Expr.inBounds] at h
  | _ :: _, [], _, h, _, _ => by simp [Expr.inBounds] at h
  | _ :: _, _, [], _, h, _ => by simp [Expr.inBounds] at h
  | n :: ns, i₁ :: is₁, i₂ :: is₂, h₁, h₂, heq => by
    simp only [Expr.inBounds, Bool.and_eq_true, decide_eq_true_eq] at h₁ h₂
    simp only [Expr.denseAxes, Expr.offsetOf] at heq
    have ho₁ := offsetOf_denseAxes_lt h₁.2
    have ho₂ := offsetOf_denseAxes_lt h₂.2
    have hprodPos : 0 < ns.prod := Nat.lt_of_le_of_lt (Nat.zero_le _) ho₁
    have hq := congrArg (· / ns.prod) heq
    dsimp only at hq
    rw [Nat.mul_comm i₁, Nat.mul_comm i₂, Nat.mul_add_div hprodPos, Nat.mul_add_div hprodPos,
      Nat.div_eq_of_lt ho₁, Nat.div_eq_of_lt ho₂] at hq
    simp only [Nat.add_zero] at hq
    subst hq
    have hrem := Nat.add_left_cancel heq
    exact congrArg (i₁ :: ·) (offsetOf_denseAxes_inj h₁.2 h₂.2 hrem)

/-- Injectivity of `Region.addrAt` on a dense row-major region. -/
theorem addrAt_dense_inj {r : Expr.Region} {shape idx₁ idx₂ : List Nat}
    (hd : r.axes = Expr.denseAxes shape)
    (h₁ : Expr.inBounds idx₁ shape = Bool.true)
    (h₂ : Expr.inBounds idx₂ shape = Bool.true)
    (heq : r.addrAt idx₁ = r.addrAt idx₂) :
    idx₁ = idx₂ := by
  have hoff : r.base.offset + Expr.offsetOf idx₁ r.axes =
      r.base.offset + Expr.offsetOf idx₂ r.axes := congrArg Addr.offset heq
  rw [hd] at hoff
  exact offsetOf_denseAxes_inj h₁ h₂ (Nat.add_left_cancel hoff)

theorem evalAddressOf_rejects_ident (args : ScaleArgs) (f : Expr.Frame) (buf : Name) :
    (evalAddressOf args f (.call `T.address_of [.pos (.ident buf)])).toOption = none := rfl

theorem evalAddressOf_rejects_slice (args : ScaleArgs) (f : Expr.Frame) (buf : Name)
    (lo hi : Option Value) (rest : List Index) :
    (evalAddressOf args f (.call `T.address_of [.pos (.index buf (.slice lo hi :: rest))])).toOption =
      none := by
  unfold evalAddressOf evalAddressOfWithRegion
  cases hlk : f.names.lookup buf with
  | none => simp [hlk, Except.toOption, Functor.map, Except.map]
  | some sc => cases sc <;> simp [hlk, Except.toOption, Functor.map, Except.map, bind, Except.bind]

theorem evalAddressOf_rejects_nonBuffer (args : ScaleArgs) (f : Expr.Frame) (buf : Name)
    (coords : List Index) (h : ∀ r, f.names.lookup buf ≠ some (.region r)) :
    (evalAddressOf args f (.call `T.address_of [.pos (.index buf coords)])).toOption = none := by
  unfold evalAddressOf evalAddressOfWithRegion
  cases hne : coords.isEmpty with
  | «true» => simp [hne, Except.toOption, Functor.map, Except.map]
  | «false» =>
    cases hlk : f.names.lookup buf with
    | none => simp [hne, hlk, Except.toOption, Functor.map, Except.map]
    | some sc =>
      cases sc with
      | region r => exact absurd hlk (h r)
      | _ => simp [hne, hlk, Except.toOption, Functor.map, Except.map]

theorem denseCellRange_spec {view : Expr.Region} {start : Addr} {count : Nat} {cells : List Addr}
    (h : denseCellRange view start count = .ok cells) :
    cells = (List.range count).map (fun k => { start with offset := start.offset + k }) ∧
    cells.length = count ∧
    (∀ p ∈ cells, p.space = view.base.space ∧ p.region = view.base.region ∧
      view.base.offset ≤ p.offset ∧ p.offset < view.base.offset + view.extents.prod) := by
  unfold denseCellRange at h
  split at h
  · cases h
  · split at h
    · cases h
    · rename_i hneSame
      split at h
      · rename_i hbounds
        cases h
        simp only [Bool.or_eq_true, bne_iff_ne, not_or, not_ne_iff] at hneSame
        refine ⟨rfl, by simp, ?_⟩
        intro p hp
        obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hp
        rw [List.mem_range] at hk
        dsimp only
        exact ⟨hneSame.1, hneSame.2, by omega, by omega⟩
      · cases h

/-! ## 5. Peer mapping (`mapPeerAddr`, `mapPeerRegion`, `resolvePeAddr`, `mapAllPeersAddr`) -/

/-- Map a local symmetric global address to target peer rank `dstRank`.
Enforces `dstRank < args.numRanks`, `p.space = .global args.rank`, and
`args.symmetric p.region = true`, matching `VeriTile.Dist.symmAt`. -/
def mapPeerAddr (args : ScaleArgs) (p : Addr) (dstRank : Rank) : Except String Addr :=
  if !(dstRank < args.numRanks) then .error "peer rank outside world size"
  else if p.space != .global args.rank then
    .error "peer mapping requires a global address on the local rank"
  else match symmAt args.symmetric p dstRank with
    | some q => .ok q
    | none => .error "peer mapping requires a symmetric-heap region"

/-- Map a local symmetric global region to target peer rank `dstRank`,
preserving `axes`, `dtype`, and `int64`. -/
def mapPeerRegion (args : ScaleArgs) (r : Expr.Region) (dstRank : Rank) :
    Except String Expr.Region := do
  let base' ← mapPeerAddr args r.base dstRank
  return { r with base := base' }

/-- Map a list of local symmetric global addresses to target peer rank `dstRank`. -/
def mapPeerAddrs (args : ScaleArgs) (ps : List Addr) (dstRank : Rank) :
    Except String (List Addr) :=
  ps.mapM fun p => mapPeerAddr args p dstRank

/-- Resolve a TileScale optional PE operand (`none` or `some (-1)` means local
access without symmetric-heap remapping; `some k` with `0 ≤ k < numRanks` applies
`mapPeerAddr`; `some k` with `k < -1` or `k ≥ numRanks` fails). -/
def resolvePeAddr (args : ScaleArgs) (p : Addr) (pe : Option Int) : Except String Addr :=
  match pe with
  | none | some (-1) =>
    let localOK := match p.space with
      | .global r => r == args.rank
      | s => s.cta? == some args.cta
    if localOK then .ok p else .error "local address is not accessible to this CTA"
  | some k =>
    if k < 0 then .error "invalid negative peer rank"
    else mapPeerAddr args p k.toNat

/-- Resolve a TileScale optional PE operand on a region (used for `T.copy(..., src_pe=, dst_pe=)`). -/
def resolvePeRegion (args : ScaleArgs) (r : Expr.Region) (pe : Option Int) :
    Except String Expr.Region := do
  let base' ← resolvePeAddr args r.base pe
  return { r with base := base' }

/-- Evaluate a peer expression (e.g. `1 - rank`, `tgt_rank`, `-1`) under `args` and `f`. -/
def evalPeerOperand (args : ScaleArgs) (f : Expr.Frame) (v : Value) : Except String Int :=
  evalScaleInt args f v

/-- Map a symmetric global address across all participating ranks `0 .. args.numRanks - 1`
(used for `T.multimem_ld_reduce` and `T.multimem_st` replica lists). -/
def mapAllPeersAddr (args : ScaleArgs) (p : Addr) : Except String (List Addr) :=
  if 0 < args.numRanks then
    (List.range args.numRanks).mapM fun q => mapPeerAddr args p q
  else .error "numRanks must be positive"

/-- Map a symmetric global region across all participating ranks `0 .. args.numRanks - 1`. -/
def mapAllPeersRegion (args : ScaleArgs) (r : Expr.Region) : Except String (List Expr.Region) :=
  if 0 < args.numRanks then
    (List.range args.numRanks).mapM fun q => mapPeerRegion args r q
  else .error "numRanks must be positive"

/-! ### Algebraic properties of peer mapping -/

theorem mapPeerAddr_eq_ok_iff {args : ScaleArgs} {p q : Addr} {dstRank : Rank} :
    mapPeerAddr args p dstRank = .ok q ↔
      dstRank < args.numRanks ∧
      p.space = .global args.rank ∧
      args.symmetric p.region = Bool.true ∧
      q = { p with space := .global dstRank } := by
  unfold mapPeerAddr
  by_cases hlt : dstRank < args.numRanks
  · by_cases hsp : p.space = .global args.rank
    · cases hsym : args.symmetric p.region with
      | «true» =>
        have hsm : symmAt args.symmetric p dstRank = some { p with space := .global dstRank } := by
          rw [symmAt_eq_some_iff]; exact ⟨hsym, ⟨args.rank, hsp⟩, rfl⟩
        simp [hlt, hsp, hsm, eq_comm]
      | «false» =>
        have hsm : symmAt args.symmetric p dstRank = none := by
          cases p with | mk sp reg off =>
            dsimp only at hsp; subst hsp; simp [symmAt, hsym]
        simp [hlt, hsp, hsm]
    · simp [hlt, hsp]
  · simp [hlt]

/-- Exact compatibility with S1's `VeriTile.Dist.symmAt` and `AccessibleAt`. -/
theorem mapPeerAddr_eq_symmAt {args : ScaleArgs} {p q : Addr} {dstRank : Rank}
    (h : mapPeerAddr args p dstRank = .ok q) :
    symmAt args.symmetric p dstRank = some q ∧
    ∀ a : Agent, AccessibleAt args.symmetric a q := by
  obtain ⟨-, hsp, hsym, rfl⟩ := mapPeerAddr_eq_ok_iff.1 h
  have hsm : symmAt args.symmetric p dstRank = some { p with space := .global dstRank } := by
    rw [symmAt_eq_some_iff]; exact ⟨hsym, ⟨args.rank, hsp⟩, rfl⟩
  exact ⟨hsm, fun a => accessibleAt_of_symmAt hsm⟩

/-- Self-peer identity: mapping a valid symmetric global address to `args.rank` returns `p`. -/
theorem mapPeerAddr_self {args : ScaleArgs} {p : Addr}
    (hr : args.rank < args.numRanks) (hsp : p.space = .global args.rank)
    (hsym : args.symmetric p.region = Bool.true) :
    mapPeerAddr args p args.rank = .ok p := by
  rw [mapPeerAddr_eq_ok_iff]
  refine ⟨hr, hsp, hsym, ?_⟩
  cases p; simp_all

/-- `mapPeerAddr` preserves `region` and `offset`, changing only `space` to `.global dstRank`. -/
theorem mapPeerAddr_preserves {args : ScaleArgs} {p q : Addr} {dstRank : Rank}
    (h : mapPeerAddr args p dstRank = .ok q) :
    q.space = .global dstRank ∧ q.region = p.region ∧ q.offset = p.offset := by
  obtain ⟨-, -, -, rfl⟩ := mapPeerAddr_eq_ok_iff.1 h
  exact ⟨rfl, rfl, rfl⟩

/-- Peer mapping rejects out-of-range target ranks (`dstRank ≥ numRanks`). -/
theorem mapPeerAddr_oob_err {args : ScaleArgs} {p : Addr} {dstRank : Rank}
    (h : args.numRanks ≤ dstRank) :
    (mapPeerAddr args p dstRank).toOption = none := by
  cases hm : mapPeerAddr args p dstRank with
  | error _ => rfl
  | ok q =>
    have hlt := (mapPeerAddr_eq_ok_iff.1 hm).1
    exact absurd hlt (Nat.not_lt.2 h)

/-- Peer mapping rejects non-symmetric global regions (`args.symmetric p.region = false`). -/
theorem mapPeerAddr_nonSymm_err {args : ScaleArgs} {p : Addr} {dstRank : Rank}
    (h : args.symmetric p.region = Bool.false) :
    (mapPeerAddr args p dstRank).toOption = none := by
  cases hm : mapPeerAddr args p dstRank with
  | error _ => rfl
  | ok q =>
    have hsym := (mapPeerAddr_eq_ok_iff.1 hm).2.2.1
    simp [h] at hsym

/-- Peer mapping rejects non-global spaces (`.shared`, `.fragment`, `.local`, `.barrier`, `.tmem`). -/
theorem mapPeerAddr_nonGlobal_err {args : ScaleArgs} {p : Addr} {dstRank : Rank}
    (h : ∀ r, p.space ≠ .global r) :
    (mapPeerAddr args p dstRank).toOption = none := by
  cases hm : mapPeerAddr args p dstRank with
  | error _ => rfl
  | ok q =>
    have hsp := (mapPeerAddr_eq_ok_iff.1 hm).2.1
    exact absurd hsp (h args.rank)

/-- Peer mapping rejects a global address belonging to a rank other than `args.rank`. -/
theorem mapPeerAddr_wrongLocalRank_err {args : ScaleArgs} {p : Addr} {dstRank : Rank}
    (h : p.space ≠ .global args.rank) :
    (mapPeerAddr args p dstRank).toOption = none := by
  cases hm : mapPeerAddr args p dstRank with
  | error _ => rfl
  | ok q => exact absurd (mapPeerAddr_eq_ok_iff.1 hm).2.1 h

theorem mapPeerRegion_eq_ok_iff {args : ScaleArgs} {r r' : Expr.Region} {dstRank : Rank} :
    mapPeerRegion args r dstRank = .ok r' ↔
      dstRank < args.numRanks ∧
      r.base.space = .global args.rank ∧
      args.symmetric r.base.region = Bool.true ∧
      r' = { r with base := { r.base with space := .global dstRank } } := by
  unfold mapPeerRegion
  cases hm : mapPeerAddr args r.base dstRank with
  | error e =>
    simp only [bind, Except.bind, reduceCtorEq, false_iff]
    rintro ⟨hlt, hsp, hsym, -⟩
    have hok := mapPeerAddr_eq_ok_iff.2 ⟨hlt, hsp, hsym, rfl⟩
    rw [hm] at hok; cases hok
  | ok b =>
    obtain ⟨hlt, hsp, hsym, rfl⟩ := mapPeerAddr_eq_ok_iff.1 hm
    simp [hlt, hsp, hsym, eq_comm]

theorem mapPeerRegion_self {args : ScaleArgs} {r : Expr.Region}
    (hr : args.rank < args.numRanks) (hsp : r.base.space = .global args.rank)
    (hsym : args.symmetric r.base.region = Bool.true) :
    mapPeerRegion args r args.rank = .ok r := by
  rw [mapPeerRegion_eq_ok_iff]
  refine ⟨hr, hsp, hsym, ?_⟩
  cases r with | mk b ax dt i64 => cases b; simp_all

theorem mapPeerRegion_preserves {args : ScaleArgs} {r r' : Expr.Region} {dstRank : Rank}
    (h : mapPeerRegion args r dstRank = .ok r') :
    r'.base.space = .global dstRank ∧ r'.base.region = r.base.region ∧
    r'.base.offset = r.base.offset ∧ r'.axes = r.axes ∧ r'.extents = r.extents ∧
    r'.dtype = r.dtype ∧ r'.int64 = r.int64 ∧ r'.addrs.length = r.addrs.length := by
  obtain ⟨-, -, -, rfl⟩ := mapPeerRegion_eq_ok_iff.1 h
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
  simp [Expr.Region.addrs, Expr.Region.extents]

theorem mapPeerRegion_addrAt {args : ScaleArgs} {r r' : Expr.Region} {dstRank : Rank}
    (h : mapPeerRegion args r dstRank = .ok r') (idx : List Nat) :
    r'.addrAt idx = { r.addrAt idx with space := .global dstRank } := by
  obtain ⟨-, -, -, rfl⟩ := mapPeerRegion_eq_ok_iff.1 h
  rfl

theorem mapPeerRegion_addrs {args : ScaleArgs} {r r' : Expr.Region} {dstRank : Rank}
    (h : mapPeerRegion args r dstRank = .ok r') :
    r'.addrs = r.addrs.map (fun p => { p with space := .global dstRank }) ∧
    mapPeerAddrs args r.addrs dstRank = .ok r'.addrs := by
  obtain ⟨hlt, hsp, hsym, rfl⟩ := mapPeerRegion_eq_ok_iff.1 h
  refine ⟨?_, ?_⟩
  · simp [Expr.Region.addrs, Expr.Region.extents, Expr.Region.addrAt, List.map_map, Function.comp_def]
  · unfold mapPeerAddrs
    suffices hs : ∀ ps : List Addr,
        (∀ p ∈ ps, p.space = .global args.rank ∧ args.symmetric p.region = Bool.true) →
        ps.mapM (fun p => mapPeerAddr args p dstRank) =
          .ok (ps.map fun p => { p with space := .global dstRank }) by
      rw [hs r.addrs]
      · simp [Expr.Region.addrs, Expr.Region.extents, Expr.Region.addrAt, List.map_map,
          Function.comp_def]
      · intro p hp
        obtain ⟨idx, -, rfl⟩ := List.mem_map.1 hp
        exact ⟨hsp, hsym⟩
    intro ps hps
    induction ps with
    | nil => rfl
    | cons p ps ih =>
      have hp := hps p (List.mem_cons_self ..)
      have hmp : mapPeerAddr args p dstRank = .ok { p with space := .global dstRank } :=
        mapPeerAddr_eq_ok_iff.2 ⟨hlt, hp.1, hp.2, rfl⟩
      simp only [List.mapM_cons, hmp, bind, Except.bind, pure, Except.pure]
      rw [ih (fun q hq => hps q (List.mem_cons_of_mem p hq))]
      rfl

/-- `mapPeerRegion` commutes with `Expr.Region.select`: selecting a slice or element and
remapping to `dstRank` produces the exact same region as remapping first and then selecting. -/
theorem mapPeerRegion_select_comm {args : ScaleArgs} {r r' : Expr.Region} {dstRank : Rank}
    (h : mapPeerRegion args r dstRank = .ok r') (subs : List Expr.Subscript) :
    (r.select subs >>= fun s => mapPeerRegion args s dstRank) = r'.select subs := by
  obtain ⟨hlt, hsp, hsym, rfl⟩ := mapPeerRegion_eq_ok_iff.1 h
  have hsel : ∀ (v : Expr.Region) (sp' : Space),
      ({ v with base := { v.base with space := sp' } } : Expr.Region).select subs =
        (v.select subs).map fun d => { d with base := { d.base with space := sp' } } := by
    intro v sp'
    unfold Expr.Region.select
    by_cases hlen : subs.length = v.axes.length
    · simp only [hlen, beq_self_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure,
        Except.map]
      split <;> rfl
    · simp [hlen, Except.map, bind, Except.bind]
  rw [hsel r (.global dstRank)]
  cases hs : r.select subs with
  | error _ => rfl
  | ok d =>
    obtain ⟨hdsp, hdreg, -⟩ := Expr.Region.select_base hs
    have hmp : mapPeerRegion args d dstRank = .ok { d with base := { d.base with space := .global dstRank } } :=
      mapPeerRegion_eq_ok_iff.2 ⟨hlt, hdsp.trans hsp, hdreg.symm ▸ hsym, rfl⟩
    simp [bind, Except.bind, Except.map, hmp]

theorem resolvePeAddr_negOne {args : ScaleArgs} {p : Addr} (hsp : p.space = .global args.rank) :
    resolvePeAddr args p (some (-1)) = .ok p := by
  simp [resolvePeAddr, hsp]

theorem resolvePeAddr_none {args : ScaleArgs} {p : Addr} (hsp : p.space = .global args.rank) :
    resolvePeAddr args p none = .ok p := by
  simp [resolvePeAddr, hsp]

theorem resolvePeAddr_nonneg {args : ScaleArgs} {p : Addr} {k : Nat} :
    resolvePeAddr args p (some (Int.ofNat k)) = mapPeerAddr args p k := by
  unfold resolvePeAddr
  simp

theorem resolvePeAddr_invalid_neg {args : ScaleArgs} {p : Addr} {k : Int} (h : k < -1) :
    (resolvePeAddr args p (some k)).toOption = none := by
  have hne : k ≠ -1 := by omega
  have hneg : k < 0 := by omega
  unfold resolvePeAddr
  split
  · rename_i he; cases he
  · rename_i he; cases he; exact (hne rfl).elim
  · rename_i m hm; cases hm; simp [hneg, Except.toOption]

theorem mapAllPeersAddr_spec {args : ScaleArgs} {p : Addr}
    (hpos : 0 < args.numRanks) (hsp : p.space = .global args.rank)
    (hsym : args.symmetric p.region = Bool.true) :
    mapAllPeersAddr args p =
      .ok ((List.range args.numRanks).map fun q => { p with space := .global q }) := by
  unfold mapAllPeersAddr
  simp only [hpos, ↓reduceIte]
  suffices hs : ∀ qs : List Nat, (∀ q ∈ qs, q < args.numRanks) →
      qs.mapM (fun q => mapPeerAddr args p q) = .ok (qs.map fun q => { p with space := .global q }) by
    exact hs (List.range args.numRanks) (fun q hq => List.mem_range.1 hq)
  intro qs hqs
  induction qs with
  | nil => rfl
  | cons q qs ih =>
    have hq := hqs q (List.mem_cons_self ..)
    have hmp : mapPeerAddr args p q = .ok { p with space := .global q } :=
      mapPeerAddr_eq_ok_iff.2 ⟨hq, hsp, hsym, rfl⟩
    simp only [List.mapM_cons, hmp, bind, Except.bind, pure, Except.pure]
    rw [ih (fun r hr => hqs r (List.mem_cons_of_mem q hr))]
    rfl

/-! ## 6. Compatibility with `Scale.Comm` and `Scale.Mem` -/

/-- Build `Primitive.Args` for a TileScale wait (`T.wait_eq`/`ne`/`ge`/`le`/`gt`/`lt`)
after resolving any optional peer operand on `word`. -/
def ScaleArgs.waitArgs (args : ScaleArgs) (word : Addr) (expected : Nat)
    (pe : Option Int := none) (issuer : Agent := args.ctaAgent) :
    Except String Primitive.Args := do
  let w ← resolvePeAddr args word pe
  let tr := match w.space with | .global r => r | _ => args.rank
  return { issuer, cells := [w], src := [], dst := [], word := w, value := expected, targetRank := tr }

/-- Build `Primitive.Args` for a TileScale peer put (`T.put_block`, `T.put_warp`),
remapping destination cells via `pe` (or keeping local for `pe = none` / `some (-1)`). -/
def ScaleArgs.putArgs (args : ScaleArgs) (srcCells dstCells : List Addr)
    (pe : Option Int := none) (issuer : Agent := args.ctaAgent) :
    Except String Primitive.Args :=
  if srcCells.length != dstCells.length then .error "put source and destination lengths differ"
  else do
    let src' ← srcCells.mapM fun p => resolvePeAddr args p none
    let dst' ← dstCells.mapM fun p => resolvePeAddr args p pe
    let word := dst'.headD ⟨.global args.rank, ⟨""⟩, 0⟩
    let tr := match word.space with | .global r => r | _ => args.rank
    return { issuer, cells := dst', src := src', dst := dst', word, targetRank := tr }

/-- Build `Primitive.Args` for a TileScale peer get (`T.get_block`, `T.get_warp`),
remapping source cells via `pe` (or keeping local for `pe = none` / `some (-1)`). -/
def ScaleArgs.getArgs (args : ScaleArgs) (srcCells dstCells : List Addr)
    (pe : Option Int := none) (issuer : Agent := args.ctaAgent) :
    Except String Primitive.Args :=
  if srcCells.length != dstCells.length then .error "get source and destination lengths differ"
  else do
    let src' ← srcCells.mapM fun p => resolvePeAddr args p pe
    let dst' ← dstCells.mapM fun p => resolvePeAddr args p none
    let word := src'.headD ⟨.global args.rank, ⟨""⟩, 0⟩
    let tr := match word.space with | .global r => r | _ => args.rank
    return { issuer, cells := src', src := src', dst := dst', word, targetRank := tr }

/-- Build `Primitive.Args` for a TileScale memory op (`T.ld`, `T.st`, `T.atom_add`)
after resolving any optional peer operand on `cell`. -/
def ScaleArgs.memArgs (args : ScaleArgs) (cell : Addr)
    (pe : Option Int := none) (issuer : Agent := args.ctaAgent) :
    Except String Primitive.Args := do
  let target ← resolvePeAddr args cell pe
  let tr := match target.space with | .global r => r | _ => args.rank
  return { issuer, cells := [target], src := [], dst := [], word := target, targetRank := tr }

/-- Build `Primitive.Args` for a TileScale multimem operation (`T.multimem_ld_reduce`,
`T.multimem_st`) on one symmetric cell `p`, populating `cells` with all `numRanks` replicas. -/
def ScaleArgs.multimemArgs (args : ScaleArgs) (p : Addr)
    (issuer : Agent := args.ctaAgent) : Except String Primitive.Args := do
  let replicas ← mapAllPeersAddr args p
  return { issuer, cells := replicas, src := [], dst := [], word := p, targetRank := args.rank }

/-- `ScaleArgs.waitArgs` lowers through `Scale.Comm.lowerWait` to the exact wait event on
the peer-resolved word, and matches `DL.Wait` for `ACQUIRE` on `.eq`/`.ge`. -/
theorem ScaleArgs.waitArgs_lowerWait {args : ScaleArgs} {word : Addr} {expected : Nat}
    {pe : Option Int} {issuer : Agent} {pArgs : Primitive.Args}
    (hw : args.waitArgs word expected pe issuer = .ok pArgs)
    {rel : Comm.Relation} {scope semantics : String} {m : CudaMode}
    (hm : Comm.waitMode scope semantics = some m) :
    Comm.lowerWait rel scope semantics pArgs =
      some (.events [.wait (.word pArgs.word) rel.cmp expected (Ordering.cuda.mode m)]) ∧
    resolvePeAddr args word pe = .ok pArgs.word := by
  unfold waitArgs at hw
  cases hr : resolvePeAddr args word pe with
  | error _ => simp [hr] at hw
  | ok w =>
    simp only [hr, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hw
    subst hw
    exact ⟨Comm.lowerWait_eq hm rel _, rfl⟩

/-- `ScaleArgs.putArgs` lowers through `Scale.Comm.copy_lane_eq_ld_st` for `put_block` and
`put_warp` with peer-remapped destination cells. -/
theorem ScaleArgs.putArgs_copy_lane {args : ScaleArgs} {srcCells dstCells : List Addr}
    {dstRank : Rank} {issuer : Agent} {pArgs : Primitive.Args}
    (hp : args.putArgs srcCells dstCells (some (Int.ofNat dstRank)) issuer = .ok pArgs)
    (r : Row) (hr : r ∈ Comm.copyRows) :
    r.instantiate pArgs = some (.lanes ((pArgs.src.zip pArgs.dst).map fun (s, d) =>
      [.access .load s .plain, .access .store d .plain])) ∧
    pArgs.src.length = pArgs.dst.length ∧
    mapPeerAddrs args dstCells dstRank = .ok pArgs.dst := by
  unfold putArgs at hp
  by_cases hlen : srcCells.length = dstCells.length
  · simp only [hlen, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte,
      bind, Except.bind, pure, Except.pure] at hp
    cases hs : srcCells.mapM (fun p => resolvePeAddr args p none) with
    | error _ => simp [hs] at hp
    | ok s' =>
      rw [hs] at hp
      have hmapEq : (fun p => resolvePeAddr args p (some (Int.ofNat dstRank))) =
          (fun p => mapPeerAddr args p dstRank) := by
        funext p; exact resolvePeAddr_nonneg
      rw [hmapEq] at hp
      cases hd : dstCells.mapM (fun p => mapPeerAddr args p dstRank) with
      | error _ => simp [hd] at hp
      | ok d' =>
        rw [hd] at hp
        simp only [Except.ok.injEq] at hp
        subst hp
        have hlenS : s'.length = srcCells.length := (mapM_eq_ok_length hs).symm
        have hlenD : d'.length = dstCells.length := (mapM_eq_ok_length hd).symm
        have hsd : s'.length = d'.length := by omega
        exact ⟨(Comm.copy_lane_eq_ld_st r hr _ hsd).1, hsd, hd⟩
  · simp [hlen] at hp
where
  mapM_eq_ok_length {α β : Type} {f : α → Except String β} {xs : List α} {ys : List β}
      (h : xs.mapM f = .ok ys) : xs.length = ys.length := by
    induction xs generalizing ys with
    | nil => cases h; rfl
    | cons x xs ih =>
      simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
      cases hx : f x with
      | error _ => simp [hx] at h
      | ok y =>
        rw [hx] at h
        cases hxs : xs.mapM f with
        | error _ => simp [hxs] at h
        | ok rest => rw [hxs] at h; cases h; simp [ih hxs]

/-- `ScaleArgs.memArgs` with a peer rank `dstRank` lowers `T.st("sys", "release")` through
`Scale.Mem.lower` to a system-scope release store on `symmAt args.symmetric cell dstRank`. -/
theorem ScaleArgs.memArgs_lower_st_sys_release {args : ScaleArgs} {cell : Addr}
    {dstRank : Rank} {issuer : Agent} {pArgs : Primitive.Args}
    (hm : args.memArgs cell (some (Int.ofNat dstRank)) issuer = .ok pArgs)
    (source : Mem.Source) :
    Mem.lower source .st "sys" "release" pArgs =
      some (.lanes [[.access .store pArgs.word (.atomic .sys .release)]]) ∧
    symmAt args.symmetric cell dstRank = some pArgs.word := by
  unfold memArgs at hm
  rw [resolvePeAddr_nonneg] at hm
  cases hmp : mapPeerAddr args cell dstRank with
  | error _ => simp [hmp] at hm
  | ok q =>
    simp only [hmp, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hm
    subst hm
    refine ⟨?_, (mapPeerAddr_eq_symmAt hmp).1⟩
    cases source <;> rfl

/-- `ScaleArgs.memArgs` lowers `T.ld("sys", "acquire")` through `Scale.Mem.lower` to a
system-scope acquire load on the peer-resolved cell. -/
theorem ScaleArgs.memArgs_lower_ld_sys_acquire {args : ScaleArgs} {cell : Addr}
    {pe : Option Int} {issuer : Agent} {pArgs : Primitive.Args}
    (hm : args.memArgs cell pe issuer = .ok pArgs)
    (source : Mem.Source) :
    Mem.lower source (.ld Bool.false) "sys" "acquire" pArgs =
      some (.lanes [[.access .load pArgs.word (.atomic .sys .acquire)]]) ∧
    resolvePeAddr args cell pe = .ok pArgs.word := by
  unfold memArgs at hm
  cases hr : resolvePeAddr args cell pe with
  | error _ => simp [hr] at hm
  | ok q =>
    simp only [hr, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hm
    subst hm
    refine ⟨?_, rfl⟩
    cases source <;> rfl

/-- `ScaleArgs.memArgs` lowers `T.atom_add("sys", "acq_rel")` through `Scale.Mem.lower`
to a system-scope `acq_rel` atomic update on the resolved cell. -/
theorem ScaleArgs.memArgs_lower_atomAdd_sys {args : ScaleArgs} {cell : Addr}
    {pe : Option Int} {issuer : Agent} {pArgs : Primitive.Args}
    (hm : args.memArgs cell pe issuer = .ok pArgs)
    (source : Mem.Source) :
    Mem.lower source .atomAdd "sys" "acq_rel" pArgs =
      some (.lanes [[.access .update pArgs.word (.atomic .sys .acqRel)]]) ∧
    resolvePeAddr args cell pe = .ok pArgs.word := by
  unfold memArgs at hm
  cases hr : resolvePeAddr args cell pe with
  | error _ => simp [hr] at hm
  | ok q =>
    simp only [hr, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hm
    subst hm
    refine ⟨?_, rfl⟩
    cases source <;> rfl

/-- `ScaleArgs.multimemArgs` lowers `T.multimem_ld_reduce(ADD)` and `T.multimem_st`
through `Scale.Mem.lowerMultimem` to W1 plain per-replica loads/stores across all `numRanks`
replicas of a symmetric global cell (directly matching `oneShotStep` / `twoShotStep`). -/
theorem ScaleArgs.multimemArgs_lower {args : ScaleArgs} {p : Addr} {issuer : Agent}
    (hpos : 0 < args.numRanks) (hsp : p.space = .global args.rank)
    (hsym : args.symmetric p.region = Bool.true) :
    ∃ pArgs, args.multimemArgs p issuer = .ok pArgs ∧
      Mem.lowerMultimem (.ldReduce .add) pArgs =
        some (.lanes ((List.range args.numRanks).map fun q =>
          [.access .load { p with space := .global q } .plain])) ∧
      Mem.lowerMultimem .st pArgs =
        some (.lanes ((List.range args.numRanks).map fun q =>
          [.access .store { p with space := .global q } .plain])) := by
  have hall := mapAllPeersAddr_spec hpos hsp hsym
  refine ⟨{ issuer := issuer
            cells := (List.range args.numRanks).map fun q => { p with space := .global q }
            src := [], dst := [], word := p, targetRank := args.rank },
    ?_, ?_, ?_⟩
  · simp [multimemArgs, hall]
  · simp [Mem.lowerMultimem_ldReduce_add_eq, List.map_map, Function.comp_def]
  · simp [Mem.lowerMultimem_st_eq, List.map_map, Function.comp_def]

end VeriTile.TileLang.Scale
