import VeriTile.TileLang.Scale.BuilderHome
import VeriTile.TileLang.Scale.NestedLaunchAt

/-! UNSIGNED (#2596). Additive local `T.copy` coverage on the TileScale `71e7145` `LowerNormal`
path, leaving all existing `VeriTile/` modules and frozen definitions untouched.

At `tile-ai/tilescale@71e7145` (`src/cuda/op/copy.cc:977-1031`, `src/op/copy.cc:31-83`,
`src/cuda/op/copy_analysis.cc:618-704`, `src/op/utils.h:58-115`, `src/op/distributed_utils.h:21-26`):

1. **No-remote-PE normalization (fail-closed):**
   When `T.copy` has no `src_pe`/`dst_pe`, or has `src_pe` and/or `dst_pe` equal to literal `-1`
   (`!IsRemotePE(src_pe) && !IsRemotePE(dst_pe)` at `src/op/distributed_utils.h:21-26`), it does
   not lower to `cp_block`; it enters `Copy::SelectInst` -> `Copy::LowerNormal` ->
   `tl::LowerNormalCopy` when `CopyInst::kNormal` is selected. Any non-literal-`-1` `src_pe` or
   `dst_pe` (literal `!= -1`, variable, or expression) is refused with `remotePeRefusal`, keeping
   this module strictly disjoint from remote peer-copy lowering. Any non-`kNormal` instruction or
   layout hint (`prefer_instruction` other than absent / `"sync"`, `annotations`, `loop_layout`,
   `coalesced_width`, `disable_tma`, `eviction_policy`, `cluster_mask`, `dst_block`, etc.) is
   refused with `nonNormalHintRefusal`.

2. **Admitted `LowerNormal` regimes (fail-closed outside these two regimes):**
   - **Regime A (`global -> global` and `shared -> shared`,
     `Ops.copyPartitionSpaces src.base.space dst.base.space = true`):**
     `copy_analysis.cc:618-704` always selects `CopyInst::kNormal` -> `tl::LowerNormalCopy`
     (`copy.cc:65-82`) -> `ParallelOp::InferLayout` (`kCommon`/`kStrict`/`kFree`) ->
     `PlanLoopPartition`.
     - CTA-level (`localNormalCopyBuilder` / `libraryWithLocalNormalCopy`): delegates to
       `Ops.copyBuilder` (`Ops.copyContract`).
     - Per-thread (`threadLocalNormalCopyBuilder` / `threadLibraryWithLocalNormalCopy`): delegates
       to `Ops.threadCopyContract` (each thread's exact `PlanLoopPartition` share from
       `CopyPartition.lean`).
   - **Regime B (`global`/`shared`/`local -> .local c t`, scope `local` (`T.alloc_local`,
     non-singleton squeezed extents), NOT `.fragment _` and NOT `local.var`):**
     At `src/op/copy.cc:40-63`, `IsLocalBuffer(op.dst)` (`src/op/utils.h:104-112`, called with
     default `allow_var = false`) matches scope `"local"` (`T.alloc_local`) and excludes both
     `"local.fragment"` and `"local.var"` (`T.alloc_var`). When `IsLocalBuffer(op.dst)` holds,
     `LowerNormalCopy` skips `InferLayout` and runs `VectorizeLoop(fused_loop)` whole per thread.
     Because `Expr.Region` stores both `T.alloc_local` and `T.alloc_var` in `.local c t` without
     a separate scope tag, `localDstCopyAdmits` and `threadLocalNormalCopyBuilder` fail closed on
     every one-element `.local` destination (`(Expr.squeeze dst.extents).isEmpty`, covering every
     `T.alloc_var` / `local.var` cell) with `threadLocalSingletonDstRefusal`.
     `localDstCopyContract` models the admitted non-singleton whole per-thread copy into the
     calling thread's own `.local c t` buffer with `Ops.copyCell` (register semantics via
     `Expr.storeCell`). `.fragment _` sources are refused fail-closed
     (`threadLocalFragmentSrcRefusal`).

3. **Explicit fail-closed refusals:**
   - Remote or symbolic `src_pe`/`dst_pe` -> `remotePeRefusal`.
   - Non-`kNormal` instruction or layout hints -> `nonNormalHintRefusal`.
   - `global <-> shared` (plain or with `src_pe=-1`/`dst_pe=-1`, DL-131 TMA / `cp.async`
     selection at `copy_analysis.cc:618-704`) -> `Ops.threadCopyRefusal` on the per-thread
     builder and `ctaLocalNormalCopyRefusal` on the CTA builder.
   - Destination in `.fragment _` (DL-133) -> `Ops.threadCopyFragmentRefusal`.
   - Source in `.fragment _` -> `threadLocalFragmentSrcRefusal`.
   - One-element `.local` destination (`(Expr.squeeze dst.extents).isEmpty`, covering every
     `T.alloc_var` / `local.var` cell) -> `threadLocalSingletonDstRefusal` (and
     `localDstCopyAdmits = false`).
   - `.local -> .global` and `.local -> .shared` (`src/op/copy.cc:40-63` runs `VectorizeLoop`
     unpartitioned per thread) -> `threadLocalToSharedGlobalRefusal`.
   - `.barrier` or `.tmem` spaces -> `localNormalUnsupportedSpaceRefusal`.

4. **Known coverage gaps (intentional, fail-closed):**
   - Bodies mixing remote `src_pe`/`dst_pe` copies and literal `-1` copies are not jointly
     covered by `LocalNormalCopy` alone: remote/symbolic PE copies remain communication cut sites
     (`PeerCopyCut`) and are refused by `LocalNormalCopy` builders with `remotePeRefusal`.
   - CTA-level `global <-> shared` is refused here (`ctaLocalNormalCopyRefusal`), making
     `localNormalCopyBuilder` / `libraryWithLocalNormalCopy` strictly narrower than
     `Ops.libraryAt` (A5). -/

namespace VeriTile.TileLang.Scale.LocalNormalCopy
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell RoundingModel)

/-! ## Exact refusal strings -/

/-- Exact refusal for any remote or symbolic `src_pe`/`dst_pe` operand. -/
def remotePeRefusal : String :=
  "local LowerNormal T.copy refuses remote or symbolic src_pe/dst_pe (use PeerCopyCut)"

/-- Exact refusal for any non-`kNormal` instruction or layout hint keyword. -/
def nonNormalHintRefusal : String :=
  "local LowerNormal T.copy refuses non-kNormal instruction or layout hint"

/-- Exact refusal for a `local.fragment` source on the per-thread `LowerNormal` path. -/
def threadLocalFragmentSrcRefusal : String :=
  "per-thread LowerNormal T.copy refuses local.fragment source (inferred fragment layout)"

/-- Exact refusal for `.local -> .shared`/`.global` on the per-thread `LowerNormal` path. -/
def threadLocalToSharedGlobalRefusal : String :=
  "per-thread LowerNormal T.copy refuses local -> shared/global " ++
    "(src/op/copy.cc runs VectorizeLoop unpartitioned per thread)"

/-- Exact refusal for a one-element `.local` destination on the per-thread `LowerNormal` path
(covers `T.alloc_var` / `local.var`, which skips `IsLocalBuffer(dst)` at `src/op/copy.cc:40`). -/
def threadLocalSingletonDstRefusal : String :=
  "per-thread LowerNormal T.copy refuses one-element local destination " ++
    "(covers T.alloc_var / local.var, which skips IsLocalBuffer)"

/-- Exact refusal for a thread-private `.local` destination on the CTA-level builder. -/
def ctaLocalNormalLocalRefusal : String :=
  "CTA LowerNormal T.copy refuses thread-private local destination " ++
    "(use threadLocalNormalCopyBuilder)"

/-- Exact refusal for cross-space or non-partitionable copies (`global <-> shared`) on the
CTA-level `LowerNormal` path (narrower than `Ops.libraryAt` / A5, since TileScale may select TMA,
`cp.async`, or matrix copy). -/
def ctaLocalNormalCopyRefusal : String :=
  "CTA LowerNormal T.copy refuses cross-space or non-partitionable copy " ++
    "(may select TMA, cp.async, or matrix copy; narrower than A5)"

/-- Exact refusal for `.barrier` or `.tmem` spaces on the local `LowerNormal` path. -/
def localNormalUnsupportedSpaceRefusal : String :=
  "local LowerNormal T.copy refuses barrier or tmem space"

/-! ## No-remote-PE operand validation and normalization -/

/-- Literal `-1` in the TileLang AST (`Value.neg (Value.integer 1)`).
Matches `!IsRemotePE(pe)` at `src/op/distributed_utils.h:21-26` (literal `-1` only). -/
def isLiteralNegOne : Value → Bool
  | .neg (.integer 1) => Bool.true
  | _ => Bool.false

/-- First validation pass over `TileOpCall.operands`: every present `src_pe`/`dst_pe` must be
literal `-1`; any remote or symbolic value fails with `remotePeRefusal`. -/
def checkLocalNormalPes : List (Name × Option Value) → Except String Unit
  | [] => .ok ()
  | (k, some v) :: rest =>
    if k == `src_pe || k == `dst_pe then
      if isLiteralNegOne v then checkLocalNormalPes rest
      else .error remotePeRefusal
    else checkLocalNormalPes rest
  | (_, none) :: rest => checkLocalNormalPes rest

/-- Second validation pass over `TileOpCall.operands`: reject any present keyword outside
`src`, `dst`, `src_pe`, `dst_pe`, except `prefer_instruction = "sync"`. -/
def checkLocalNormalHints : List (Name × Option Value) → Except String Unit
  | [] => .ok ()
  | (k, some v) :: rest =>
    if k == `src || k == `dst || k == `src_pe || k == `dst_pe then
      checkLocalNormalHints rest
    else if k == `prefer_instruction then
      match v with
      | .string "sync" => checkLocalNormalHints rest
      | _ => .error nonNormalHintRefusal
    else .error nonNormalHintRefusal
  | (_, none) :: rest => checkLocalNormalHints rest

/-- Fail-closed validation of `T.copy` operands for the `LowerNormal` path. Checks remote/symbolic
PEs first (so remote-PE calls always receive `remotePeRefusal`), then non-`kNormal` hints. -/
def validateLocalNormalCopyCall (c : TileOpCall) : Except String Unit := do
  checkLocalNormalPes c.operands
  checkLocalNormalHints c.operands

/-- Strip `src_pe` and `dst_pe` slots from a validated local `T.copy` call before delegating to
the local `Ops.copyBuilder` / `Ops.threadCopyBuilder`. -/
def stripLocalPeOperands (c : TileOpCall) : TileOpCall :=
  { c with operands := c.operands.filter fun e => e.1 != `src_pe && e.1 != `dst_pe }

private theorem lookup_filter_eq_none {α : Type} (p : Name × α → Bool) (k : Name)
    (h : ∀ x, p x = Bool.true → x.1 ≠ k) :
    ∀ l : List (Name × α), (l.filter p).lookup k = none
  | [] => rfl
  | (k', v) :: rest => by
    simp only [List.filter_cons]
    cases hp : p (k', v)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      exact lookup_filter_eq_none p k h rest
    · simp only [↓reduceIte, List.lookup]
      have hne : (k == k') = Bool.false := by
        rw [beq_eq_false_iff_ne]
        exact (h (k', v) hp).symm
      rw [hne]
      exact lookup_filter_eq_none p k h rest

private theorem lookup_filter_eq_of_true {α : Type} (p : Name × α → Bool) (k : Name)
    (h : ∀ v, p (k, v) = Bool.true) :
    ∀ l : List (Name × α), (l.filter p).lookup k = l.lookup k
  | [] => rfl
  | (k', v) :: rest => by
    by_cases hk : k = k'
    · subst hk
      simp [h v, List.lookup]
    · have hne : (k == k') = Bool.false := beq_eq_false_iff_ne.2 hk
      simp only [List.filter_cons, List.lookup, hne]
      cases p (k', v)
      · exact lookup_filter_eq_of_true p k h rest
      · simp only [↓reduceIte, List.lookup, hne]
        exact lookup_filter_eq_of_true p k h rest

theorem stripLocalPeOperands_src_pe_none (c : TileOpCall) :
    (stripLocalPeOperands c).operand? `src_pe = none := by
  unfold TileOpCall.operand? stripLocalPeOperands
  rw [lookup_filter_eq_none _ `src_pe (fun x hx => by
    simp only [Bool.and_eq_true, bne_iff_ne] at hx
    exact hx.1)]
  rfl

theorem stripLocalPeOperands_dst_pe_none (c : TileOpCall) :
    (stripLocalPeOperands c).operand? `dst_pe = none := by
  unfold TileOpCall.operand? stripLocalPeOperands
  rw [lookup_filter_eq_none _ `dst_pe (fun x hx => by
    simp only [Bool.and_eq_true, bne_iff_ne] at hx
    exact hx.2)]
  rfl

theorem stripLocalPeOperands_src (c : TileOpCall) :
    (stripLocalPeOperands c).operand? `src = c.operand? `src := by
  unfold TileOpCall.operand? stripLocalPeOperands
  rw [lookup_filter_eq_of_true _ `src (fun _ => rfl)]

theorem stripLocalPeOperands_dst (c : TileOpCall) :
    (stripLocalPeOperands c).operand? `dst = c.operand? `dst := by
  unfold TileOpCall.operand? stripLocalPeOperands
  rw [lookup_filter_eq_of_true _ `dst (fun _ => rfl)]

theorem stripLocalPeOperands_idempotent (c : TileOpCall) :
    stripLocalPeOperands (stripLocalPeOperands c) = stripLocalPeOperands c := by
  unfold stripLocalPeOperands
  congr 1
  induction c.operands with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.filter_cons]
    cases hx : (x.1 != `src_pe && x.1 != `dst_pe)
    · simp [ih]
    · simp [hx, ih]

theorem checkLocalNormalPes_strip_ok (c : TileOpCall) :
    checkLocalNormalPes (stripLocalPeOperands c).operands = .ok () := by
  unfold stripLocalPeOperands
  dsimp only
  induction c.operands with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨k, ov⟩ := x
    simp only [List.filter_cons]
    cases hf : (k != `src_pe && k != `dst_pe)
    · exact ih
    · simp only [Bool.and_eq_true, bne_iff_ne] at hf
      simp only [↓reduceIte]
      cases ov with
      | none => exact ih
      | some v =>
        simp only [checkLocalNormalPes]
        have h1 : (k == `src_pe) = Bool.false := beq_eq_false_iff_ne.2 hf.1
        have h2 : (k == `dst_pe) = Bool.false := beq_eq_false_iff_ne.2 hf.2
        simp only [h1, h2, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
        exact ih

theorem checkLocalNormalHints_strip_eq (c : TileOpCall) :
    checkLocalNormalHints (stripLocalPeOperands c).operands = checkLocalNormalHints c.operands := by
  unfold stripLocalPeOperands
  dsimp only
  induction c.operands with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨k, ov⟩ := x
    simp only [List.filter_cons]
    cases hf : (k != `src_pe && k != `dst_pe)
    · simp only [Bool.and_eq_false_iff, bne_eq_false_iff_eq] at hf
      simp only [Bool.false_eq_true, ↓reduceIte]
      cases ov with
      | none => exact ih
      | some v =>
        simp only [checkLocalNormalHints]
        rcases hf with rfl | rfl <;> simp [ih]
    · simp only [↓reduceIte]
      cases ov with
      | none => exact ih
      | some v =>
        simp only [checkLocalNormalHints]
        split
        · exact ih
        · split
          · cases v with
            | string s =>
              by_cases hs : s = "sync"
              · subst hs; exact ih
              · simp [hs]
            | _ => rfl
          · rfl

theorem validateLocalNormalCopyCall_strip_of_ok {c : TileOpCall}
    (h : validateLocalNormalCopyCall c = .ok ()) :
    validateLocalNormalCopyCall (stripLocalPeOperands c) = .ok () := by
  unfold validateLocalNormalCopyCall at h ⊢
  rw [checkLocalNormalPes_strip_ok, checkLocalNormalHints_strip_eq]
  cases hp : checkLocalNormalPes c.operands with
  | error e => simp [hp, bind, Except.bind] at h
  | ok u =>
    simp only [hp, bind, Except.bind] at h
    exact h

/-- Any `src_pe` or `dst_pe` operand whose value is not literal `-1` fails `checkLocalNormalPes`
with `remotePeRefusal`, regardless of operand order. -/
theorem checkLocalNormalPes_remote_error {ops : List (Name × Option Value)} {k : Name} {v : Value}
    (hm : (k, some v) ∈ ops) (hk : k = `src_pe ∨ k = `dst_pe)
    (hlit : isLiteralNegOne v = Bool.false) :
    checkLocalNormalPes ops = .error remotePeRefusal := by
  induction ops with
  | nil => cases hm
  | cons x rest ih =>
    obtain ⟨k', ov⟩ := x
    simp only [List.mem_cons, Prod.mk.injEq] at hm
    rcases hm with ⟨rfl, rfl⟩ | hmem
    · have hpe : (k == `src_pe || k == `dst_pe) = Bool.true := by
        rcases hk with rfl | rfl <;> simp
      simp [checkLocalNormalPes, hpe, hlit]
    · cases ov with
      | none => exact ih hmem
      | some v' =>
        simp only [checkLocalNormalPes]
        split
        · split
          · exact ih hmem
          · rfl
        · exact ih hmem

/-- Any `TileOpCall` carrying a remote or symbolic `src_pe`/`dst_pe` fails
`validateLocalNormalCopyCall` with `remotePeRefusal`. -/
theorem validateLocalNormalCopyCall_remote_error {c : TileOpCall} {k : Name} {v : Value}
    (hm : (k, some v) ∈ c.operands) (hk : k = `src_pe ∨ k = `dst_pe)
    (hlit : isLiteralNegOne v = Bool.false) :
    validateLocalNormalCopyCall c = .error remotePeRefusal := by
  unfold validateLocalNormalCopyCall
  rw [checkLocalNormalPes_remote_error hm hk hlit]
  rfl

/-- Any present non-`kNormal` hint operand (outside `src`/`dst`/`src_pe`/`dst_pe` and not
`prefer_instruction = "sync"`) fails `checkLocalNormalHints` with `nonNormalHintRefusal`. -/
theorem checkLocalNormalHints_error {ops : List (Name × Option Value)} {k : Name} {v : Value}
    (hm : (k, some v) ∈ ops)
    (h1 : k ≠ `src) (h2 : k ≠ `dst) (h3 : k ≠ `src_pe) (h4 : k ≠ `dst_pe)
    (h5 : ¬ (k = `prefer_instruction ∧ v = .string "sync")) :
    checkLocalNormalHints ops = .error nonNormalHintRefusal := by
  induction ops with
  | nil => cases hm
  | cons x rest ih =>
    obtain ⟨k', ov⟩ := x
    simp only [List.mem_cons, Prod.mk.injEq] at hm
    rcases hm with ⟨rfl, rfl⟩ | hmem
    · simp only [checkLocalNormalHints]
      have hskip : (k == `src || k == `dst || k == `src_pe || k == `dst_pe) = Bool.false := by
        simp [beq_eq_false_iff_ne, h1, h2, h3, h4]
      rw [if_neg (by simp [hskip])]
      by_cases hp : k = `prefer_instruction
      · subst hp
        simp only [beq_self_eq_true, ↓reduceIte]
        cases v with
        | string s =>
          have hs : s ≠ "sync" := fun he => h5 ⟨rfl, by rw [he]⟩
          simp [hs]
        | _ => rfl
      · simp [beq_eq_false_iff_ne.2 hp]
    · cases ov with
      | none => exact ih hmem
      | some v' =>
        simp only [checkLocalNormalHints]
        split
        · exact ih hmem
        · split
          · cases v' with
            | string s =>
              by_cases hs : s = "sync"
              · subst hs; exact ih hmem
              · simp [hs]
            | _ => rfl
          · rfl

/-- A call with valid PE operands and a present non-`kNormal` hint fails
`validateLocalNormalCopyCall` with `nonNormalHintRefusal`. -/
theorem validateLocalNormalCopyCall_hint_error {c : TileOpCall} {k : Name} {v : Value}
    (hpe : checkLocalNormalPes c.operands = .ok ())
    (hm : (k, some v) ∈ c.operands)
    (h1 : k ≠ `src) (h2 : k ≠ `dst) (h3 : k ≠ `src_pe) (h4 : k ≠ `dst_pe)
    (h5 : ¬ (k = `prefer_instruction ∧ v = .string "sync")) :
    validateLocalNormalCopyCall c = .error nonNormalHintRefusal := by
  unfold validateLocalNormalCopyCall
  rw [hpe]
  exact checkLocalNormalHints_error hm h1 h2 h3 h4 h5

/-! ## Regime B: per-thread whole copy into a thread-private `.local c t` buffer -/

/-- Source spaces admitted for a per-thread `LowerNormal` copy into a thread-private `.local c t`
buffer (`src/op/copy.cc:40-63`): global memory of `c.rank`, shared memory of `c`, or thread
`(c, t)`'s own local memory. `.fragment _` is explicitly excluded. -/
def localDstSrcSpace (c : Cta) (t : Nat) : Space → Bool
  | .global r => r == c.rank
  | .shared c' => c' == c
  | .local c' t' => c' == c && t' == t
  | _ => Bool.false

/-- Decidable precondition for a per-thread whole copy into a thread-private `.local c t` buffer
(scope `local` / `T.alloc_local`, non-singleton squeezed extents; `src/op/copy.cc:40-63`,
`IsLocalBuffer(dst)` -> `VectorizeLoop(fused_loop)`):
- `agent` is `.thread c g t` and `dst.base.space = .local c t`;
- `src.base.space` satisfies `localDstSrcSpace c t` (never `.fragment`, `.barrier`, `.tmem`, or
  a foreign rank/CTA/thread);
- `(Expr.squeeze dst.extents).isEmpty = false` (`local.var` / `T.alloc_var`, and any one-element
  `.local` destination, is refused fail-closed);
- dtypes satisfy `Ops.copyDTypes src dst`;
- shapes satisfy the A5.2 extent/squeeze check;
- source and destination cells are disjoint;
- destination loop addresses are pairwise distinct. -/
def localDstCopyAdmits (agent : Agent) (src dst : Expr.Region) : Bool :=
  (match agent with
    | .thread c _ t =>
      (dst.base.space == .local c t) && localDstSrcSpace c t src.base.space
    | _ => Bool.false) &&
  !(Expr.squeeze dst.extents).isEmpty &&
  Ops.copyDTypes src dst &&
  (src.extents == dst.extents ||
    (src.axes.length != dst.axes.length && Expr.squeeze src.extents == Expr.squeeze dst.extents)) &&
  src.addrs.all (fun p => !dst.addrs.contains p) &&
  decide ((Ops.copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup

/-- Per-thread whole copy contract into a thread-private `.local c t` buffer
(scope `local` / `T.alloc_local`, non-singleton squeezed extents; `src/op/copy.cc:40-63`,
`LowerNormalCopy` when `IsLocalBuffer(dst)`). `local.var` (`T.alloc_var`) and any one-element
`.local` destination are refused fail-closed by `localDstCopyAdmits`.
Uses `Ops.copyCell` so `Expr.storeCell` applies register semantics on `.local c t` (keeps `⊥`,
rounds only on floating dtype conversion). -/
def localDstCopyContract (R : RoundingModel) (agent : Agent) (src dst : Expr.Region) :
    Ops.Contract :=
  Ops.Contract.update agent (localDstCopyAdmits agent src dst = Bool.true) src.cells
    (Ops.copyIndices dst)
    (fun j => dst.addrAt (Expr.expand dst.extents j))
    (fun σ j => Ops.copyCell R dst.base.space src.dtype dst.dtype
      (σ.cell (src.addrAt (Expr.expand src.extents j))))

private theorem localDstCopyAdmits_parts {agent : Agent} {src dst : Expr.Region}
    (h : localDstCopyAdmits agent src dst = Bool.true) :
    (∃ c g t, agent = .thread c g t ∧ dst.base.space = .local c t ∧
      localDstSrcSpace c t src.base.space = Bool.true) ∧
    Ops.copyDTypes src dst = Bool.true ∧
    (src.extents = dst.extents ∨
      (src.axes.length ≠ dst.axes.length ∧
        Expr.squeeze src.extents = Expr.squeeze dst.extents)) ∧
    (∀ p ∈ src.addrs, p ∉ dst.addrs) ∧
    ((Ops.copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup := by
  unfold localDstCopyAdmits at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨hsp, -⟩, hty⟩, hsh⟩, hdis⟩, hnd⟩ := h
  refine ⟨?_, by simpa using hty, by simpa using hsh, fun p hp hq => ?_, by simpa using hnd⟩
  · cases agent with
    | thread c g t =>
      simp only [Bool.and_eq_true, beq_iff_eq] at hsp
      exact ⟨c, g, t, rfl, hsp.1, hsp.2⟩
    | _ => simp at hsp
  · have := List.all_eq_true.1 hdis p hp
    simp_all

/-- Soundness of the per-thread whole copy contract into `.local c t`. -/
theorem localDstCopyContract_sound (R : RoundingModel) (agent : Agent) (src dst : Expr.Region) :
    (localDstCopyContract R agent src dst).Sound := by
  refine Ops.Contract.update_sound fun h => ?_
  obtain ⟨⟨c, g, t, rfl, hdst, -⟩, -, hsh, -, hnd⟩ := localDstCopyAdmits_parts h
  refine ⟨⟨c, rfl⟩, fun j _ => ?_, hnd, fun σ₁ σ₂ hag j hj => ?_⟩
  · rw [ViewName.visible_iff_accessible]
    change Accessible (.thread c g t) dst.base.space
    rw [hdst]
    exact ⟨rfl, rfl⟩
  · refine congrArg (Ops.copyCell R dst.base.space src.dtype dst.dtype) (hag _ ?_)
    rw [Expr.mem_cells, Expr.Region.addrs]
    refine List.mem_map.2 ⟨_, Expr.mem_indices.2 (Expr.inBounds_expand ?_), rfl⟩
    have hj := Expr.mem_indices.1 hj
    rcases hsh with hsh | ⟨-, hsh⟩
    · rwa [hsh]
    · rwa [hsh]

theorem localDstCopyContract_agent (R : RoundingModel) (agent : Agent) (src dst : Expr.Region) :
    (localDstCopyContract R agent src dst).agent = agent := rfl

theorem localDstCopyContract_writes_subset (R : RoundingModel) (agent : Agent)
    (src dst : Expr.Region) (σ : DistState) :
    (localDstCopyContract R agent src dst).writes σ ⊆ dst.cells := by
  intro p hp
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
  rw [Expr.mem_cells, Expr.Region.addrs]
  exact List.mem_map.2 ⟨_, Expr.mem_indices.2 (Expr.inBounds_expand (Expr.mem_indices.1 hj)), rfl⟩

theorem localDstCopyContract_run_isSome (R : RoundingModel) (agent : Agent)
    (src dst : Expr.Region) (σ : DistState) :
    ((localDstCopyContract R agent src dst).run σ).isSome = localDstCopyAdmits agent src dst := by
  cases h : localDstCopyAdmits agent src dst <;>
    simp [Ops.Contract.run, localDstCopyContract, Ops.Contract.update, h]

theorem localDstCopyContract_read_expand {R : RoundingModel} (agent : Agent)
    {src dst : Expr.Region} {σ σ' : DistState}
    (h : (localDstCopyContract R agent src dst).run σ = some σ') {j : List Nat}
    (hj : Expr.inBounds j (Expr.squeeze dst.extents) = Bool.true) :
    σ'.cell (dst.addrAt (Expr.expand dst.extents j)) =
      Ops.copyCell R dst.base.space src.dtype dst.dtype
        (σ.cell (src.addrAt (Expr.expand src.extents j))) := by
  have hpre := ((Ops.Contract.run_eq_some_iff _).1 h).1
  obtain ⟨-, -, -, -, hnd⟩ := localDstCopyAdmits_parts hpre
  exact Ops.Contract.update_read h hnd (Expr.mem_indices.2 hj)

theorem localDstCopyContract_read_at {R : RoundingModel} {agent : Agent}
    {src dst : Expr.Region} {σ σ' : DistState}
    (h : (localDstCopyContract R agent src dst).run σ = some σ')
    (hext : src.extents = dst.extents) {idx : List Nat}
    (hidx : Expr.inBounds idx dst.extents = Bool.true) :
    σ'.cell (dst.addrAt idx) =
      Ops.copyCell R dst.base.space src.dtype dst.dtype (σ.cell (src.addrAt idx)) := by
  obtain ⟨hj, he⟩ := Expr.squeezeIdx_spec hidx
  have hr := localDstCopyContract_read_expand agent h hj
  rw [he, hext, he] at hr
  exact hr

theorem localDstCopyContract_frame {R : RoundingModel} {agent : Agent}
    {src dst : Expr.Region} {σ σ' : DistState}
    (h : (localDstCopyContract R agent src dst).run σ = some σ')
    {p : Addr} (hp : p ∉ dst.cells) :
    σ'.cell p = σ.cell p :=
  (localDstCopyContract_sound R agent src dst).frame h fun hw =>
    hp (localDstCopyContract_writes_subset R agent src dst σ hw)

theorem localDstCopyAdmits_cta_false (c : Cta) (src dst : Expr.Region) :
    localDstCopyAdmits (.cta c) src dst = Bool.false := by
  simp [localDstCopyAdmits]

theorem localDstCopyAdmits_foreign_thread_false {c c' : Cta} {g t t' : Nat}
    {src dst : Expr.Region} (hdst : dst.base.space = .local c' t')
    (hne : c ≠ c' ∨ t ≠ t') :
    localDstCopyAdmits (.thread c g t) src dst = Bool.false := by
  unfold localDstCopyAdmits
  have hneq : (dst.base.space == .local c t) = Bool.false := by
    rw [hdst, beq_eq_false_iff_ne]
    intro heq
    cases heq
    exact hne.elim (fun h => h rfl) (fun h => h rfl)
  simp [hneq]

theorem localDstCopyAdmits_foreign_rank_src_false {c : Cta} {g t : Nat} {r : Rank}
    {src dst : Expr.Region} (hsrc : src.base.space = .global r) (hne : r ≠ c.rank) :
    localDstCopyAdmits (.thread c g t) src dst = Bool.false := by
  unfold localDstCopyAdmits
  have hsp : localDstSrcSpace c t src.base.space = Bool.false := by
    rw [hsrc]
    simp [localDstSrcSpace, beq_eq_false_iff_ne, hne]
  simp [hsp]

theorem localDstCopyAdmits_fragment_src_false {c c' : Cta} {g t : Nat}
    {src dst : Expr.Region} (hsrc : src.base.space = .fragment c') :
    localDstCopyAdmits (.thread c g t) src dst = Bool.false := by
  simp [localDstCopyAdmits, localDstSrcSpace, hsrc]

/-- Any one-element `.local` destination (`(Expr.squeeze dst.extents).isEmpty = true`, covering
every `T.alloc_var` / `local.var` cell) is refused fail-closed by `localDstCopyAdmits`. -/
theorem localDstCopyAdmits_singleton_false (agent : Agent) {src dst : Expr.Region}
    (hsq : (Expr.squeeze dst.extents).isEmpty = Bool.true) :
    localDstCopyAdmits agent src dst = Bool.false := by
  simp [localDstCopyAdmits, hsq]

/-! ## Builders and additive libraries -/

/-- CTA-level `LowerNormal` `T.copy` builder (narrower than `Ops.libraryAt` / A5).
Admits `global -> global` and `shared -> shared` (Regime A) with absent or literal `-1`
`src_pe`/`dst_pe`, delegating to `Ops.copyBuilder` (`Ops.copyContract`). Refuses remote/symbolic
PEs, non-`kNormal` hints, `global <-> shared` (`ctaLocalNormalCopyRefusal`, narrower than A5
because TileScale may select TMA, `cp.async`, or matrix copy), `.fragment`, `.local`, `.barrier`,
and `.tmem` fail-closed with exact refusal strings. -/
def localNormalCopyBuilder (mode : Mode) (R : RoundingModel) : Ops.Builder :=
    fun agent names c => do
  validateLocalNormalCopyCall c
  let c' := stripLocalPeOperands c
  let src ← Ops.copySide mode names (c'.operand? `src) (c'.operand? `dst)
  let dst ← Ops.copySide mode names (c'.operand? `dst) (c'.operand? `src)
  if Ops.copyPartitionSpaces src.base.space dst.base.space then
    Ops.copyBuilder mode R agent names c'
  else if dst.base.space matches .fragment _ then
    .error Ops.threadCopyFragmentRefusal
  else if src.base.space matches .fragment _ then
    .error threadLocalFragmentSrcRefusal
  else if dst.base.space matches .local _ _ then
    .error ctaLocalNormalLocalRefusal
  else if src.base.space matches .local _ _ then
    .error threadLocalToSharedGlobalRefusal
  else if Ops.partitionSpace dst.base.space then
    .error ctaLocalNormalCopyRefusal
  else
    .error localNormalUnsupportedSpaceRefusal

/-- Per-thread `LowerNormal` `T.copy` builder.
- Regime A (`global -> global` and `shared -> shared`): `Ops.threadCopyContract` (each thread's
  `PlanLoopPartition` share from `CopyPartition.lean`), after running `Ops.copyBuilder`'s operand
  and TileScale scalar-dtype checks.
- Regime B (`global`/`shared`/`local -> .local c t`, scope `local` (`T.alloc_local`,
  non-singleton squeezed extents); `local.var` (`T.alloc_var`, and any one-element `.local`
  destination) refused fail-closed with `threadLocalSingletonDstRefusal`): `localDstCopyContract`
  (whole per-thread copy into the calling thread's private local buffer, `src/op/copy.cc:40-63`).
- Refuses remote/symbolic `src_pe`/`dst_pe`, non-`kNormal` hints, `global <-> shared`,
  `.fragment` dst/src, one-element `.local` dst, `.local -> .shared`/`.global`, `.barrier`, and
  `.tmem` fail-closed. -/
def threadLocalNormalCopyBuilder (plan : Ops.FillPlan) (mode : Mode) (R : RoundingModel) :
    Ops.Builder := fun agent names c => do
  validateLocalNormalCopyCall c
  let c' := stripLocalPeOperands c
  let src ← Ops.copySide mode names (c'.operand? `src) (c'.operand? `dst)
  let dst ← Ops.copySide mode names (c'.operand? `dst) (c'.operand? `src)
  if Ops.copyPartitionSpaces src.base.space dst.base.space then
    let _ ← Ops.copyBuilder mode R agent names c'
    return Ops.threadCopyContract R agent src dst (plan dst).1 (plan dst).2.1 (plan dst).2.2
  else if dst.base.space matches .fragment _ then
    .error Ops.threadCopyFragmentRefusal
  else if src.base.space matches .fragment _ then
    .error threadLocalFragmentSrcRefusal
  else if dst.base.space matches .local _ _ then
    if src.base.space matches .barrier _ | .tmem _ then
      .error localNormalUnsupportedSpaceRefusal
    else if (Expr.squeeze dst.extents).isEmpty then
      .error threadLocalSingletonDstRefusal
    else
      .ok (localDstCopyContract R agent src dst)
  else if Ops.partitionSpace dst.base.space then
    if src.base.space matches .local _ _ then
      .error threadLocalToSharedGlobalRefusal
    else
      .error Ops.threadCopyRefusal
  else
    .error localNormalUnsupportedSpaceRefusal

/-- Additive CTA-level library replacing only `T.copy` with `localNormalCopyBuilder`. -/
noncomputable def libraryWithLocalNormalCopy (mode : Mode) (support : Ops.GemmSupport)
    (R : RoundingModel) : Ops.Library
  | `T.copy => some (localNormalCopyBuilder mode R)
  | n => Ops.libraryAt mode support R n

/-- Additive per-thread library replacing only `T.copy` with `threadLocalNormalCopyBuilder`. -/
noncomputable def threadLibraryWithLocalNormalCopy (mode : Mode) (support : Ops.GemmSupport)
    (R : RoundingModel) (plan : Ops.FillPlan) : Ops.Library
  | `T.copy => some (threadLocalNormalCopyBuilder plan mode R)
  | n => Ops.threadLibraryAt mode support R plan n

/-! ## Soundness and `BuilderHome` / `ContractsHome` -/

theorem localNormalCopyBuilder_sound (mode : Mode) (R : RoundingModel) :
    BuilderSound (localNormalCopyBuilder mode R) := by
  intro a names c k h
  simp only [localNormalCopyBuilder] at h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  obtain ⟨src, -, h⟩ := Expr.bind_ok h
  obtain ⟨dst, -, h⟩ := Expr.bind_ok h
  split at h
  · exact copyBuilder_sound mode R a names (stripLocalPeOperands c) k h
  · repeat' split at h
    all_goals cases h

theorem threadLocalNormalCopyBuilder_sound (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) : BuilderSound (threadLocalNormalCopyBuilder plan mode R) := by
  intro a names c k h
  simp only [threadLocalNormalCopyBuilder] at h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  obtain ⟨src, -, h⟩ := Expr.bind_ok h
  obtain ⟨dst, -, h⟩ := Expr.bind_ok h
  split at h
  · obtain ⟨_, -, h⟩ := Expr.bind_ok h
    cases h
    exact ⟨Ops.threadCopyContract_sound R a src dst _ _ _, rfl⟩
  · split_ifs at h
    all_goals cases h
    exact ⟨localDstCopyContract_sound R a src dst, rfl⟩

theorem libraryWithLocalNormalCopy_sound (mode : Mode) (support : Ops.GemmSupport)
    (R : RoundingModel) (n : Name) (B : Ops.Builder)
    (h : libraryWithLocalNormalCopy mode support R n = some B) : BuilderSound B := by
  unfold libraryWithLocalNormalCopy at h
  split at h
  · cases h; exact localNormalCopyBuilder_sound mode R
  · exact libraryAt_sound mode support R _ B h

theorem threadLibraryWithLocalNormalCopy_sound (mode : Mode) (support : Ops.GemmSupport)
    (R : RoundingModel) (plan : Ops.FillPlan) (n : Name) (B : Ops.Builder)
    (h : threadLibraryWithLocalNormalCopy mode support R plan n = some B) : BuilderSound B := by
  unfold threadLibraryWithLocalNormalCopy at h
  split at h
  · cases h; exact threadLocalNormalCopyBuilder_sound plan mode R
  · exact threadLibraryAt_sound mode support R plan _ B h

theorem contractsSoundAt_libraryWithLocalNormalCopy (ctx : Worker) :
    ContractsSoundAt ctx (libraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding) :=
  contractsSoundAt_of_builders ctx
    (libraryWithLocalNormalCopy_sound ctx.mode ctx.support ctx.rounding)

theorem contractsSoundAt_threadLibraryWithLocalNormalCopy (ctx : Worker) (plan : Ops.FillPlan) :
    ContractsSoundAt ctx
      (threadLibraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding plan) :=
  contractsSoundAt_of_builders ctx
    (threadLibraryWithLocalNormalCopy_sound ctx.mode ctx.support ctx.rounding plan)

theorem localNormalCopyBuilder_home {symm : VeriTile.Triton.RegionName → Bool} {a : Agent}
    (mode : Mode) (R : RoundingModel) :
    BuilderHome symm a (localNormalCopyBuilder mode R) := by
  intro names c k hs h
  simp only [localNormalCopyBuilder] at h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  obtain ⟨src, -, h⟩ := Expr.bind_ok h
  obtain ⟨dst, -, h⟩ := Expr.bind_ok h
  split at h
  · exact copyBuilder_home mode R names (stripLocalPeOperands c) k hs h
  · repeat' split at h
    all_goals cases h

theorem threadLocalNormalCopyBuilder_home {symm : VeriTile.Triton.RegionName → Bool} {a : Agent}
    (plan : Ops.FillPlan) (mode : Mode) (R : RoundingModel) :
    BuilderHome symm a (threadLocalNormalCopyBuilder plan mode R) := by
  intro names c k hs h
  simp only [threadLocalNormalCopyBuilder] at h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  obtain ⟨src, hsrc, h⟩ := Expr.bind_ok h
  obtain ⟨dst, hdst, h⟩ := Expr.bind_ok h
  split at h
  · obtain ⟨_, -, h⟩ := Expr.bind_ok h
    cases h
    refine update_home (fun p hp => ?_) (fun j _ => addrAt_home (copySide_home hs hdst) _)
    obtain ⟨j, -, rfl⟩ := hp
    exact addrAt_home (copySide_home hs hsrc) _
  · split_ifs at h
    all_goals cases h
    exact update_home (fun p hp => cells_home (copySide_home hs hsrc) hp)
      (fun j _ => addrAt_home (copySide_home hs hdst) _)

theorem libraryWithLocalNormalCopy_builderHome {symm : VeriTile.Triton.RegionName → Bool}
    {a : Agent} (mode : Mode) (support : Ops.GemmSupport) (R : RoundingModel) (n : Name)
    (B : Ops.Builder) (h : libraryWithLocalNormalCopy mode support R n = some B) :
    BuilderHome symm a B := by
  unfold libraryWithLocalNormalCopy at h
  split at h
  · cases h; exact localNormalCopyBuilder_home mode R
  · exact libraryAt_builderHome mode support R _ B h

theorem threadLibraryWithLocalNormalCopy_builderHome {symm : VeriTile.Triton.RegionName → Bool}
    {a : Agent} (mode : Mode) (support : Ops.GemmSupport) (R : RoundingModel)
    (plan : Ops.FillPlan) (n : Name) (B : Ops.Builder)
    (h : threadLibraryWithLocalNormalCopy mode support R plan n = some B) :
    BuilderHome symm a B := by
  unfold threadLibraryWithLocalNormalCopy at h
  split at h
  · cases h; exact threadLocalNormalCopyBuilder_home plan mode R
  · exact threadLibraryAt_builderHome mode support R plan _ B h

theorem libraryWithLocalNormalCopy_contractsHome (symm : VeriTile.Triton.RegionName → Bool)
    (ctx : Worker) (mode : Mode) (support : Ops.GemmSupport) (R : RoundingModel) :
    ContractsHome symm ctx (libraryWithLocalNormalCopy mode support R) :=
  contractsHome_of_builders fun n B h => libraryWithLocalNormalCopy_builderHome mode support R n B h

theorem threadLibraryWithLocalNormalCopy_contractsHome (symm : VeriTile.Triton.RegionName → Bool)
    (ctx : Worker) (mode : Mode) (support : Ops.GemmSupport) (R : RoundingModel)
    (plan : Ops.FillPlan) :
    ContractsHome symm ctx (threadLibraryWithLocalNormalCopy mode support R plan) :=
  contractsHome_of_builders fun n B h =>
    threadLibraryWithLocalNormalCopy_builderHome mode support R plan n B h

/-! ## Stripping equivalence, agreement with `Ops.threadCopyBuilder`, and universal refusals -/

/-- For any validated call `c`, stripping literal `-1` `src_pe`/`dst_pe` produces the exact same
result in `localNormalCopyBuilder`. -/
theorem localNormalCopyBuilder_strip_pe (mode : Mode) (R : RoundingModel) (agent : Agent)
    (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ()) :
    localNormalCopyBuilder mode R agent names c =
      localNormalCopyBuilder mode R agent names (stripLocalPeOperands c) := by
  unfold localNormalCopyBuilder
  rw [hv, validateLocalNormalCopyCall_strip_of_ok hv, stripLocalPeOperands_idempotent]

/-- For any validated call `c`, stripping literal `-1` `src_pe`/`dst_pe` produces the exact same
result in `threadLocalNormalCopyBuilder`. -/
theorem threadLocalNormalCopyBuilder_strip_pe (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ()) :
    threadLocalNormalCopyBuilder plan mode R agent names c =
      threadLocalNormalCopyBuilder plan mode R agent names (stripLocalPeOperands c) := by
  unfold threadLocalNormalCopyBuilder
  rw [hv, validateLocalNormalCopyCall_strip_of_ok hv, stripLocalPeOperands_idempotent]

/-- Agreement with `Ops.copyBuilder` on Regime A (`global -> global`, `shared -> shared`) when
the call has no `src_pe`/`dst_pe` and passes `validateLocalNormalCopyCall`. -/
theorem localNormalCopyBuilder_eq_copyBuilder_partition (mode : Mode) (R : RoundingModel)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    (hsrc_pe : c.operand? `src_pe = none) (hdst_pe : c.operand? `dst_pe = none)
    {src dst : Expr.Region}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hpart : Ops.copyPartitionSpaces src.base.space dst.base.space = Bool.true) :
    localNormalCopyBuilder mode R agent names c = Ops.copyBuilder mode R agent names c := by
  simp only [localNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hpart, ↓reduceIte, Ops.copyBuilder,
    stripLocalPeOperands_src_pe_none, stripLocalPeOperands_dst_pe_none, hsrc_pe, hdst_pe,
    Option.isSome_none, Bool.or_self, Bool.false_eq_true, pure, Except.pure]

/-- Agreement with `Ops.threadCopyBuilder` on Regime A (`global -> global`, `shared -> shared`)
when the call has no `src_pe`/`dst_pe` and passes `validateLocalNormalCopyCall`. -/
theorem threadLocalNormalCopyBuilder_eq_threadCopyBuilder_partition (plan : Ops.FillPlan)
    (mode : Mode) (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar))
    {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    (hsrc_pe : c.operand? `src_pe = none) (hdst_pe : c.operand? `dst_pe = none)
    {src dst : Expr.Region}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hpart : Ops.copyPartitionSpaces src.base.space dst.base.space = Bool.true) :
    threadLocalNormalCopyBuilder plan mode R agent names c =
      Ops.threadCopyBuilder plan mode R agent names c := by
  simp only [threadLocalNormalCopyBuilder, Ops.threadCopyBuilder, hv, bind, Except.bind,
    stripLocalPeOperands_src, stripLocalPeOperands_dst, hsrc, hdst, hpart, ↓reduceIte,
    Ops.copyBuilder, stripLocalPeOperands_src_pe_none, stripLocalPeOperands_dst_pe_none,
    hsrc_pe, hdst_pe, Option.isSome_none, Bool.or_self, Bool.false_eq_true, pure, Except.pure]

/-- Universal disjointness from remote-PE `T.copy` (`PeerCopyCut`): any call with a non-`-1`
`src_pe` or `dst_pe` is refused with `remotePeRefusal` by `localNormalCopyBuilder`. -/
theorem localNormalCopyBuilder_remote_pe_refused (mode : Mode) (R : RoundingModel)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall} {k : Name} {v : Value}
    (hm : (k, some v) ∈ c.operands) (hk : k = `src_pe ∨ k = `dst_pe)
    (hlit : isLiteralNegOne v = Bool.false) :
    localNormalCopyBuilder mode R agent names c = .error remotePeRefusal := by
  simp [localNormalCopyBuilder, validateLocalNormalCopyCall_remote_error hm hk hlit,
    bind, Except.bind]

/-- Universal disjointness from remote-PE `T.copy` (`PeerCopyCut`): any call with a non-`-1`
`src_pe` or `dst_pe` is refused with `remotePeRefusal` by `threadLocalNormalCopyBuilder`. -/
theorem threadLocalNormalCopyBuilder_remote_pe_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    {k : Name} {v : Value}
    (hm : (k, some v) ∈ c.operands) (hk : k = `src_pe ∨ k = `dst_pe)
    (hlit : isLiteralNegOne v = Bool.false) :
    threadLocalNormalCopyBuilder plan mode R agent names c = .error remotePeRefusal := by
  simp [threadLocalNormalCopyBuilder, validateLocalNormalCopyCall_remote_error hm hk hlit,
    bind, Except.bind]

/-- Any non-`kNormal` hint is refused with `nonNormalHintRefusal` by `localNormalCopyBuilder`. -/
theorem localNormalCopyBuilder_hint_refused (mode : Mode) (R : RoundingModel)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall} {k : Name} {v : Value}
    (hpe : checkLocalNormalPes c.operands = .ok ())
    (hm : (k, some v) ∈ c.operands)
    (h1 : k ≠ `src) (h2 : k ≠ `dst) (h3 : k ≠ `src_pe) (h4 : k ≠ `dst_pe)
    (h5 : ¬ (k = `prefer_instruction ∧ v = .string "sync")) :
    localNormalCopyBuilder mode R agent names c = .error nonNormalHintRefusal := by
  simp [localNormalCopyBuilder, validateLocalNormalCopyCall_hint_error hpe hm h1 h2 h3 h4 h5,
    bind, Except.bind]

/-- Any non-`kNormal` hint is refused with `nonNormalHintRefusal` by
`threadLocalNormalCopyBuilder`. -/
theorem threadLocalNormalCopyBuilder_hint_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    {k : Name} {v : Value}
    (hpe : checkLocalNormalPes c.operands = .ok ())
    (hm : (k, some v) ∈ c.operands)
    (h1 : k ≠ `src) (h2 : k ≠ `dst) (h3 : k ≠ `src_pe) (h4 : k ≠ `dst_pe)
    (h5 : ¬ (k = `prefer_instruction ∧ v = .string "sync")) :
    threadLocalNormalCopyBuilder plan mode R agent names c = .error nonNormalHintRefusal := by
  simp [threadLocalNormalCopyBuilder, validateLocalNormalCopyCall_hint_error hpe hm h1 h2 h3 h4 h5,
    bind, Except.bind]

/-- Universal refusal of `global -> shared` on the per-thread `LowerNormal` path (DL-131,
TMA / `cp.async` selection at `copy_analysis.cc:618-704`). -/
theorem threadLocalNormalCopyBuilder_global_shared_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {r : Rank} {cta : Cta}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : src.base.space = .global r) (hd : dst.base.space = .shared cta) :
    threadLocalNormalCopyBuilder plan mode R agent names c = .error Ops.threadCopyRefusal := by
  simp [threadLocalNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hs, hd, Ops.copyPartitionSpaces, Ops.partitionSpace]

/-- Universal refusal of `shared -> global` on the per-thread `LowerNormal` path (DL-131). -/
theorem threadLocalNormalCopyBuilder_shared_global_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {cta : Cta} {r : Rank}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : src.base.space = .shared cta) (hd : dst.base.space = .global r) :
    threadLocalNormalCopyBuilder plan mode R agent names c = .error Ops.threadCopyRefusal := by
  simp [threadLocalNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hs, hd, Ops.copyPartitionSpaces, Ops.partitionSpace]

/-- Universal refusal of `global -> shared` on the CTA-level `LowerNormal` path (narrower than
`Ops.libraryAt` / A5, DL-131). -/
theorem localNormalCopyBuilder_global_shared_refused (mode : Mode) (R : RoundingModel)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {r : Rank} {cta : Cta}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : src.base.space = .global r) (hd : dst.base.space = .shared cta) :
    localNormalCopyBuilder mode R agent names c = .error ctaLocalNormalCopyRefusal := by
  simp [localNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hs, hd, Ops.copyPartitionSpaces, Ops.partitionSpace]

/-- Universal refusal of `shared -> global` on the CTA-level `LowerNormal` path (narrower than
`Ops.libraryAt` / A5, DL-131). -/
theorem localNormalCopyBuilder_shared_global_refused (mode : Mode) (R : RoundingModel)
    (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {cta : Cta} {r : Rank}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : src.base.space = .shared cta) (hd : dst.base.space = .global r) :
    localNormalCopyBuilder mode R agent names c = .error ctaLocalNormalCopyRefusal := by
  simp [localNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hs, hd, Ops.copyPartitionSpaces, Ops.partitionSpace]

/-- Universal refusal of `.fragment` destination on the per-thread `LowerNormal` path (DL-133). -/
theorem threadLocalNormalCopyBuilder_fragment_dst_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {cta : Cta}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hd : dst.base.space = .fragment cta) :
    threadLocalNormalCopyBuilder plan mode R agent names c =
      .error Ops.threadCopyFragmentRefusal := by
  have hpart : Ops.copyPartitionSpaces src.base.space (.fragment cta) = Bool.false := by
    cases src.base.space <;> rfl
  simp [threadLocalNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hd, hpart]

/-- Universal refusal of `.fragment` source (for any non-fragment destination, including `.local`)
on the per-thread `LowerNormal` path. -/
theorem threadLocalNormalCopyBuilder_fragment_src_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {cta : Cta}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : src.base.space = .fragment cta) (hd : ∀ c', dst.base.space ≠ .fragment c') :
    threadLocalNormalCopyBuilder plan mode R agent names c =
      .error threadLocalFragmentSrcRefusal := by
  have hpart : Ops.copyPartitionSpaces src.base.space dst.base.space = Bool.false := by
    rw [hs]; cases dst.base.space <;> rfl
  simp only [threadLocalNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hpart, Bool.false_eq_true, ↓reduceIte]
  cases hds : dst.base.space with
  | fragment c' => exact absurd hds (hd c')
  | _ => simp [hs]

/-- Universal refusal of `.local -> .global` on the per-thread `LowerNormal` path. -/
theorem threadLocalNormalCopyBuilder_local_to_global_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {cta : Cta} {t : Nat} {r : Rank}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : src.base.space = .local cta t) (hd : dst.base.space = .global r) :
    threadLocalNormalCopyBuilder plan mode R agent names c =
      .error threadLocalToSharedGlobalRefusal := by
  simp [threadLocalNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hs, hd, Ops.copyPartitionSpaces, Ops.partitionSpace]

/-- Universal refusal of `.local -> .shared` on the per-thread `LowerNormal` path. -/
theorem threadLocalNormalCopyBuilder_local_to_shared_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {cta cta' : Cta} {t : Nat}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : src.base.space = .local cta t) (hd : dst.base.space = .shared cta') :
    threadLocalNormalCopyBuilder plan mode R agent names c =
      .error threadLocalToSharedGlobalRefusal := by
  simp [threadLocalNormalCopyBuilder, hv, bind, Except.bind, stripLocalPeOperands_src,
    stripLocalPeOperands_dst, hsrc, hdst, hs, hd, Ops.copyPartitionSpaces, Ops.partitionSpace]

/-- Universal refusal of any one-element `.local` destination (`(Expr.squeeze dst.extents).isEmpty`,
covering every `T.alloc_var` / `local.var` cell, which skips `IsLocalBuffer(dst)` at
`src/op/copy.cc:40`) on the per-thread `LowerNormal` path, for any non-fragment, non-barrier,
non-tmem source. -/
theorem threadLocalNormalCopyBuilder_local_singleton_refused (plan : Ops.FillPlan) (mode : Mode)
    (R : RoundingModel) (agent : Agent) (names : List (Name × Expr.Scalar)) {c : TileOpCall}
    (hv : validateLocalNormalCopyCall c = .ok ())
    {src dst : Expr.Region} {cta : Cta} {t : Nat}
    (hsrc : Ops.copySide mode names (c.operand? `src) (c.operand? `dst) = .ok src)
    (hdst : Ops.copySide mode names (c.operand? `dst) (c.operand? `src) = .ok dst)
    (hs : (src.base.space matches .fragment _ | .barrier _ | .tmem _) = Bool.false)
    (hd : dst.base.space = .local cta t)
    (hsq : (Expr.squeeze dst.extents).isEmpty = Bool.true) :
    threadLocalNormalCopyBuilder plan mode R agent names c =
      .error threadLocalSingletonDstRefusal := by
  have hpart : Ops.copyPartitionSpaces src.base.space (.local cta t) = Bool.false := by
    cases src.base.space <;> rfl
  cases hss : src.base.space <;>
    simp_all [threadLocalNormalCopyBuilder, bind, Except.bind, stripLocalPeOperands_src,
      stripLocalPeOperands_dst]

/-! ## Statement / Cursor / Nested / Launch integration -/

/-- Whether a `T.copy` argument list mentions a `src_pe` or `dst_pe` keyword. -/
def hasPeKeyword (args : List Argument) : Bool :=
  args.any fun
    | .keyword n _ => n == `src_pe || n == `dst_pe
    | _ => Bool.false

/-- Whether a `T.copy` argument list has well-ordered unique keywords whose `src_pe`/`dst_pe`
entries (if any) are all literal `-1` (`!IsRemotePE(src_pe) && !IsRemotePE(dst_pe)`). -/
def isLocalNormalCopyArgs (args : List Argument) : Bool :=
  let rest := args.dropWhile fun | .pos _ => Bool.true | _ => Bool.false
  let keys := rest.filterMap fun | .keyword k _ => some k | _ => none
  keys.length == rest.length && keys.Nodup &&
  rest.all fun
    | .keyword n v =>
      if n == `src_pe || n == `dst_pe then isLiteralNegOne v else Bool.true
    | .pos _ => Bool.false

/-- Strip `src_pe` and `dst_pe` keywords from a validated local `T.copy` argument list. -/
def stripLocalPeArgs (args : List Argument) : List Argument :=
  args.filter fun
    | .keyword n _ => n != `src_pe && n != `dst_pe
    | .pos _ => Bool.true

/-- Additive site classifier: agrees with `Cursor.site` everywhere except that a `T.copy` whose
`src_pe`/`dst_pe` keywords are well-formed literal `-1` stays in the local segment instead of
cutting as a communication site. Any remote or symbolic `src_pe`/`dst_pe` still cuts (`true`). -/
def siteWithLocalNormalCopy (signals : List Name) : Statement → Bool
  | .invoke fn args =>
    if fn == `T.copy then hasPeKeyword args && !isLocalNormalCopyArgs args
    else Cursor.site signals (.invoke fn args)
  | s => Cursor.site signals s

mutual
/-- Normalize local literal-`-1` `T.copy` calls by stripping only `src_pe=-1`/`dst_pe=-1` when
`isLocalNormalCopyArgs args = true`. Remote/symbolic `T.copy` calls and all other statements are
left untouched. -/
def normalizeLocalNormalCopyStmt : Statement → Statement
  | .invoke fn args =>
    if fn == `T.copy && isLocalNormalCopyArgs args then .invoke `T.copy (stripLocalPeArgs args)
    else .invoke fn args
  | .branch c yes no =>
    .branch c (normalizeLocalNormalCopyBody yes) (normalizeLocalNormalCopyBody no)
  | .loop bs iter args body => .loop bs iter args (normalizeLocalNormalCopyBody body)
  | .kernel grid bs body => .kernel grid bs (normalizeLocalNormalCopyBody body)
  | .role n body => .role n (normalizeLocalNormalCopyBody body)
  | .whileLoop c body => .whileLoop c (normalizeLocalNormalCopyBody body)
  | s => s

/-- List form of `normalizeLocalNormalCopyStmt`. -/
def normalizeLocalNormalCopyBody : List Statement → List Statement
  | [] => []
  | s :: ss => normalizeLocalNormalCopyStmt s :: normalizeLocalNormalCopyBody ss
end

theorem hasPeKeyword_stripLocalPeArgs (args : List Argument) :
    hasPeKeyword (stripLocalPeArgs args) = Bool.false := by
  unfold hasPeKeyword stripLocalPeArgs
  induction args with
  | nil => rfl
  | cons a rest ih =>
    cases a with
    | pos v => simpa using ih
    | keyword n v =>
      simp only [List.filter_cons]
      by_cases h : (n != `src_pe && n != `dst_pe) = Bool.true
      · rw [if_pos h]
        simp only [Bool.and_eq_true, bne_iff_ne] at h
        simp only [List.any_cons, beq_eq_false_iff_ne.2 h.1, beq_eq_false_iff_ne.2 h.2,
          Bool.or_self, Bool.false_or]
        exact ih
      · rw [if_neg h]
        exact ih

/-- Unconditional site equivalence: frozen `Cursor.site` on a normalized statement equals
`siteWithLocalNormalCopy` on the original statement. -/
theorem cursor_site_normalizeLocalNormalCopyStmt (signals : List Name) (s : Statement) :
    Cursor.site signals (normalizeLocalNormalCopyStmt s) = siteWithLocalNormalCopy signals s := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.copy
    · subst hfn
      simp only [normalizeLocalNormalCopyStmt, siteWithLocalNormalCopy, beq_self_eq_true,
        Bool.true_and, ↓reduceIte]
      cases hl : isLocalNormalCopyArgs args
      · simp only [Bool.false_eq_true, ↓reduceIte, Bool.not_false, Bool.and_true]
        rfl
      · simp only [↓reduceIte, Bool.not_true, Bool.and_false]
        exact hasPeKeyword_stripLocalPeArgs args
    · have hne : (fn == `T.copy) = Bool.false := beq_eq_false_iff_ne.2 hfn
      simp [normalizeLocalNormalCopyStmt, siteWithLocalNormalCopy, hne]
  | branch c yes no => rfl
  | loop bs iter args body => rfl
  | kernel grid bs body => rfl
  | role n body => rfl
  | whileLoop c body => rfl
  | assign _ _ => rfl
  | annotate _ _ _ => rfl
  | update _ _ _ => rfl
  | ret _ => rfl
  | assertStatic _ _ => rfl
  | breakLoop => rfl
  | continueLoop => rfl

mutual
theorem anyNested_cursor_site_normalizeLocalNormalCopyStmt (signals : List Name) :
    ∀ s : Statement,
      Macro.anyNested (Cursor.site signals) (normalizeLocalNormalCopyStmt s) =
        Macro.anyNested (siteWithLocalNormalCopy signals) s
  | .invoke fn args => by
    have hs := cursor_site_normalizeLocalNormalCopyStmt signals (.invoke fn args)
    by_cases hfn : fn = `T.copy
    · subst hfn
      simp only [normalizeLocalNormalCopyStmt, beq_self_eq_true, Bool.true_and] at hs ⊢
      cases hl : isLocalNormalCopyArgs args <;> simp_all [Macro.anyNested]
    · have hne : (fn == `T.copy) = Bool.false := beq_eq_false_iff_ne.2 hfn
      simp only [normalizeLocalNormalCopyStmt, hne, Bool.false_and, Bool.false_eq_true,
        ↓reduceIte] at hs ⊢
      simp [Macro.anyNested, hs]
  | .branch c yes no => by
    simp only [normalizeLocalNormalCopyStmt, Macro.anyNested,
      anyNestedList_cursor_site_normalizeLocalNormalCopyBody signals yes,
      anyNestedList_cursor_site_normalizeLocalNormalCopyBody signals no]
    rfl
  | .loop bs iter args body => by
    simp only [normalizeLocalNormalCopyStmt, Macro.anyNested,
      anyNestedList_cursor_site_normalizeLocalNormalCopyBody signals body]
    rfl
  | .kernel grid bs body => by
    simp only [normalizeLocalNormalCopyStmt, Macro.anyNested,
      anyNestedList_cursor_site_normalizeLocalNormalCopyBody signals body]
    rfl
  | .role n body => by
    simp only [normalizeLocalNormalCopyStmt, Macro.anyNested,
      anyNestedList_cursor_site_normalizeLocalNormalCopyBody signals body]
    rfl
  | .whileLoop c body => by
    simp only [normalizeLocalNormalCopyStmt, Macro.anyNested,
      anyNestedList_cursor_site_normalizeLocalNormalCopyBody signals body]
    rfl
  | .assign _ _ => rfl
  | .annotate _ _ _ => rfl
  | .update _ _ _ => rfl
  | .ret _ => rfl
  | .assertStatic _ _ => rfl
  | .breakLoop => rfl
  | .continueLoop => rfl

theorem anyNestedList_cursor_site_normalizeLocalNormalCopyBody (signals : List Name) :
    ∀ ss : List Statement,
      Macro.anyNestedList (Cursor.site signals) (normalizeLocalNormalCopyBody ss) =
        Macro.anyNestedList (siteWithLocalNormalCopy signals) ss
  | [] => rfl
  | s :: ss => by
    simp only [normalizeLocalNormalCopyBody, Macro.anyNestedList,
      anyNested_cursor_site_normalizeLocalNormalCopyStmt signals s,
      anyNestedList_cursor_site_normalizeLocalNormalCopyBody signals ss]
end

/-- A `T.copy` statement with a remote or symbolic `src_pe`/`dst_pe` is left unchanged by
`normalizeLocalNormalCopyStmt` and remains a communication cut site (`Cursor.site = true`). -/
theorem normalizeLocalNormalCopyStmt_remote_pe_unchanged (signals : List Name)
    (args : List Argument) (hhas : hasPeKeyword args = Bool.true)
    (hnot : isLocalNormalCopyArgs args = Bool.false) :
    normalizeLocalNormalCopyStmt (.invoke `T.copy args) = .invoke `T.copy args ∧
      Cursor.site signals (.invoke `T.copy args) = Bool.true := by
  refine ⟨by simp [normalizeLocalNormalCopyStmt, hnot], ?_⟩
  exact hhas

/-- Normalize a cursor's remaining statements by stripping literal `-1` `src_pe`/`dst_pe` from
well-formed local `T.copy` calls. -/
def normalizeCursor (p : Cursor) : Cursor :=
  { p with todo := normalizeLocalNormalCopyBody p.todo }

/-- Direct site-aware `Cursor.code` using `siteWithLocalNormalCopy` (without normalizing `p.todo`). -/
def cursorCode (p : Cursor) : List Statement :=
  p.todo.takeWhile fun s => !siteWithLocalNormalCopy p.signals s

/-- Direct site-aware `Cursor.rest` using `siteWithLocalNormalCopy`. -/
def cursorRest (p : Cursor) : List Statement :=
  p.todo.dropWhile fun s => !siteWithLocalNormalCopy p.signals s

/-- Direct site-aware `Cursor.localPrefix` using `siteWithLocalNormalCopy`. -/
def cursorLocalPrefix (p : Cursor) : Except String (List Statement) :=
  if Macro.anyNestedList (siteWithLocalNormalCopy p.signals) (cursorCode p) then
    .error "nested communication site inside local control flow"
  else .ok (cursorCode p)

/-- Direct site-aware `Cursor.effect` using `siteWithLocalNormalCopy` and `lib`. -/
noncomputable def cursorEffect (ctx : Worker) (p : Cursor)
    (lib : Ops.Library := libraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding) : Fx :=
  match cursorLocalPrefix p with
  | .error reason => Fx.fail reason
  | .ok code => Fx.seq (LocalWord.writeback ctx p.pending) (stmtsFx ctx code lib)

theorem cursorEffect_sound {ctx : Worker} {lib : Ops.Library} (p : Cursor)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) :
    (cursorEffect ctx p lib).Sound ctx := by
  unfold cursorEffect
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

/-- Direct site-aware `Cursor.cutAfter` using `cursorRest`. -/
noncomputable def cursorCutAfter (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, cursorRest p with
  | none, [] => .ok .finish
  | none, s :: ss => (Cursor.start f ss p.signals).resolveCut s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return Cursor.emitActions ctx.agent ops

/-- Direct site-aware `Cursor.checkedEffect` using `siteWithLocalNormalCopy`. -/
noncomputable def cursorCheckedEffect (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := libraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (cursorEffect ctx p lib)
    (Fx.cond (cursorCutAfter ctx p layout) (fun _ => ∅) (fun _ => Fx.ok))

theorem cursorCheckedEffect_sound {ctx : Worker} {lib : Ops.Library} (p : Cursor)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (cursorCheckedEffect ctx p layout lib).Sound ctx :=
  Fx.seq_sound (cursorEffect_sound p hk ha)
    (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))

/-- Direct site-aware `Cursor.program` executing literal-`-1` `T.copy` calls inside the local
segment via `lib` (defaulting to `libraryWithLocalNormalCopy`). -/
noncomputable def cursorProgram (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := libraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (cursorCheckedEffect ctx p layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (do let p ← pc
        let f ← (cursorEffect ctx p lib).run (p.frame σ)
        cursorCutAfter ctx p layout f).toOption.getD .finish

/-- Footprint soundness of `cursorProgram` for any sound library `lib`. -/
theorem cursorProgram_sound {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((cursorProgram ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [cursorProgram]
  | ok p => exact (cursorCheckedEffect_sound p hk ha layout).segment _ (hs p rfl)

/-- Frame preservation of `cursorProgram`: cells outside the segment's write footprint are
unchanged. -/
theorem cursorProgram_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {pc : Except String Cursor}
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names)
    {σ σ' : DistState}
    (hrun : ((cursorProgram ctx layout lib).segment pc).run σ = some σ')
    {p : Addr} (hp : p ∉ ((cursorProgram ctx layout lib).segment pc).writes σ) :
    σ'.cell p = σ.cell p :=
  (cursorProgram_sound hk ha layout pc hs).frame σ σ' hrun p hp

/-- `Nested.program` with `threadLibraryWithLocalNormalCopy` has sound footprints at every scoped
cursor (for plain `T.copy` and normalized literal-`-1` `T.copy` bodies). -/
theorem nestedProgram_thread_sound {ctx : Worker} (plan : Ops.FillPlan)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((Nested.program ctx layout
        (threadLibraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding plan)).segment
      pc).FootprintSound :=
  Nested.program_sound_lib (contractsSoundAt_threadLibraryWithLocalNormalCopy ctx plan) ha layout
    pc hs

/-- Frame preservation of `Nested.program` with `threadLibraryWithLocalNormalCopy`. -/
theorem nestedProgram_thread_frame {ctx : Worker} (plan : Ops.FillPlan)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    {pc : Except String Cursor} (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names)
    {σ σ' : DistState}
    (hrun : ((Nested.program ctx layout
        (threadLibraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding plan)).segment
      pc).run σ = some σ')
    {p : Addr}
    (hp : p ∉ ((Nested.program ctx layout
        (threadLibraryWithLocalNormalCopy ctx.mode ctx.support ctx.rounding plan)).segment
      pc).writes σ) :
    σ'.cell p = σ.cell p :=
  (nestedProgram_thread_sound plan ha layout pc hs).frame σ σ' hrun p hp

/-- Additive per-thread nested launch combining `normalizeLocalNormalCopyBody` with
`threadLibraryWithLocalNormalCopy`. -/
noncomputable def threadLaunchWithLocalNormalCopy (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  Nested.threadLaunch env σ threads (normalizeLocalNormalCopyBody body) signals floats fun a =>
    threadLibraryWithLocalNormalCopy a.worker.mode a.worker.support a.worker.rounding plan

/-- Footprint soundness of `threadLaunchWithLocalNormalCopy` for every actor and scoped cursor. -/
theorem threadLaunchWithLocalNormalCopy_footprints (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithLocalNormalCopy plan env σ threads body signals floats).program
      actor).segment pc).FootprintSound :=
  Nested.threadLaunch_footprints_lib actor pc
    (fun a _ => contractsSoundAt_threadLibraryWithLocalNormalCopy a.worker plan) hs

/-- Frame preservation of `threadLaunchWithLocalNormalCopy` for every actor and scoped cursor. -/
theorem threadLaunchWithLocalNormalCopy_frame (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats)
    {actor : Agent} {pc : Except String Cursor}
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names)
    {σ₁ σ₂ : DistState}
    (hrun : (((threadLaunchWithLocalNormalCopy plan env σ threads body signals floats).program
      actor).segment pc).run σ₁ = some σ₂)
    {p : Addr}
    (hp : p ∉ (((threadLaunchWithLocalNormalCopy plan env σ threads body signals floats).program
      actor).segment pc).writes σ₁) :
    σ₂.cell p = σ₁.cell p :=
  (threadLaunchWithLocalNormalCopy_footprints plan env σ threads body signals floats actor pc
    hs).frame σ₁ σ₂ hrun p hp

end VeriTile.TileLang.Scale.LocalNormalCopy
