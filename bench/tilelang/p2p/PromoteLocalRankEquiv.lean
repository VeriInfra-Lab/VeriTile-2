import bench.tilelang.p2p.GeneratedLaunchLink

/-! Equivalence analysis of `promoteLocalRank` (`GeneratedLaunchLink.lean`)
between the verbatim TileScale `_kernel_get_block` body (`verbatimBody`, extracted by `rfl` from
`References.P2PGetBlock.program`) and the promoted body (`promotedBody = promoteLocalRank
verbatimBody`), #2596.

### Summary of findings
Under the stated `rank[0] = T.get_rank()` single-write premise (together with `rank < 2^31`,
which `ScaleArgs.Valid` guarantees via `rank < numRanks < Scale.int32Limit = 2^31`, and a flat
kernel body without nested branches/loops), the rewritten body `promotedBody` and the verbatim
body `verbatimBody` **agree identically on every observable S4 event** across every schedule.

Concretely, this module defines a bench-local thread-private 1-element `uint64` cell
semantics (`VerbatimCursor`, `programVerbatim`, `p2pVerbatimLaunch`) inside `bench/tilelang/p2p/`
without modifying `VeriTile/` or any existing file. The equivalence holds relative to these
trusted bench-local `uint64` definitions: `u64Cell`, `readU64Cell`, `evalU64`,
`VerbatimCursor.peArgU64`, `getBlockPlanVerbatim`, and the two extra `uint64`-cell cases in
`verbatimStmtFx`:
1. `rank = T.alloc_local([1], "uint64")` binds a 1-element thread-private `uint64` cell at
   `rankLocalAddr cta t = ⟨.local cta t, ⟨"rank"⟩, 0⟩` (`Space.local cta t`, lifetime `.thread`,
   accessible only by `.thread cta _ t`), emitting zero `Dist.Event`s and touching zero memory.
2. `rank[0] = T.get_rank()` writes `MemCell.of .nat (BitVec.ofNat 64 pe.val).toNat` solely to
   `rankLocalAddr cta t`, emitting zero `Dist.Event`s and leaving every other cell unchanged.
3. `T.get_block(..., src_pe = rank[0] ^ 1)` reads `rankLocalAddr cta t` from thread-local memory
   and computes 64-bit unsigned XOR `(BitVec.ofNat 64 u ^^^ BitVec.ofNat 64 1).toNat`. Because
   `pe.val < 2^31`, 64-bit unsigned XOR agrees identically with `Expr.eval`'s signed 32-bit XOR
   (`u64_xor_eq_int32_xor_of_lt`).
4. `T.fence_sys()` emits `.fence .plain` (W6, weaker than the TileScale pin's `acq_rel`
   system fence) and terminates identically.

### Exact observable agreement and honest non-observable distinction
- **Two-way lockstep S4 `Dist.Run` bisimulation (`p2pVerbatimLaunch_bisim_p2pGenLaunch`)**: for
  arbitrary `numBlocks`, `block_M` (`0 < block_M`, `block_M % 4 = 0`, `numBlocks * block_M < 2^31`),
  `threads` (`numBlocks, threads < Scale.int32Limit`), `w : CellWrites`, `init : DistState`
  (`init.numRanks = 2`), and arbitrary `sched : Schedule`, `p2pVerbatimLaunch` and `p2pGenLaunch`
  execute the exact same schedules with:
  - identical observable event trace (`sV.trace = sP.trace`),
  - identical issued `Emission` stream (`(program, actor, event, data : AccessValue)`),
  - identical memory on every cell outside `rankLocalAddr c t` (in particular every `.global`,
    `.shared`, `.fragment`, `.barrier`, `.tmem`, and non-`rank` `.local` cell),
  - identical `Complete`, `DataRace`, `DRF`, `CanCompleteFromEveryPrefix`, and `Completes`.
- **Single non-observable difference**: `p2pVerbatimLaunch` writes `MemCell.of .nat pe.val` to the
  thread-private cell `rankLocalAddr cta t` in `Space.local cta t` (inaccessible to all other
  agents, dead after completion: `¬ (rankLocalAddr cta t).space.live sV.Running`), whereas
  `p2pGenLaunch` keeps `rank` in the thread's lexical scalar frame and never writes
  `rankLocalAddr cta t`.
- **Boundary counterexamples** (proving why each stated premise is necessary):
  1. `counterexample_uint64_vs_int32_overflow`: at `rank = 2^31`, 64-bit unsigned `rank[0] ^ 1`
     gives `+2147483649`, whereas signed `int32` XOR wraps to `-2147483647` and `Expr.eval`
     rejects literal `2^31`.
  2. `counterexample_second_write_breaks_equiv`: adding a second write `rank[0] = 0` before
     `T.get_block` violates the single-write premise; on rank `1`, verbatim semantics loads from
     `src_pe = 0 ^ 1 = 1` (self-rank), while `promoteLocalRank` fails closed on the unpromoted
     indexed LHS `rank[0] = 0` (and dropping the second write loads from `src_pe = 1 ^ 1 = 0`).
  3. `counterexample_nested_branch_not_rewritten`: `substZeroIndexStmt` does not recurse into
     `.branch`, leaving `rank[0] ^ 1` unrewritten inside a branch where `Cursor.peArg` refuses it
     while verbatim `peArgU64` evaluates it to `peer pe`. -/

namespace VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv
open Lean VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (BlockState MemCell TileDType)
open VeriTile.Bench.TileScaleP2P
open VeriTile.Bench.TileScaleP2P.References.P2PGetBlock
open VeriTile.Bench.TileScaleP2P.GeneratedLaunchLink

/-! ## 1. Thread-local 1-element `uint64` cell model, privacy, and 64-bit vs 32-bit XOR -/

/-- Physical address of a thread-local 1-element `uint64` cell allocated as
`nm = T.alloc_local([1], "uint64")` in thread `(cta, t)`. -/
def localU64Addr (c : Cta) (t : Nat) (nm : Name) : Addr :=
  ⟨.local c t, ⟨nm.toString⟩, 0⟩

/-- Physical address of `rank[0]` from `rank = T.alloc_local([1], "uint64")` in thread `(cta, t)`. -/
def rankLocalAddr (c : Cta) (t : Nat) : Addr :=
  localU64Addr c t `rank

/-- The `uint64` storage cell encoding an unsigned 64-bit integer `u`. -/
def u64Cell (u : Nat) : MemCell :=
  .of .nat (BitVec.ofNat 64 u).toNat

/-- Read an unsigned 64-bit integer from a `MemCell` stored at `p` in `σ`. -/
def readU64Cell (σ : DistState) (p : Addr) : Except String Nat :=
  match (σ.cell p).readAs .nat with
  | some u => if u < 2 ^ 64 then .ok u else .error "uint64 cell outside 64-bit range"
  | none => .error "expected a uint64 cell"

theorem readU64Cell_u64Cell (σ : DistState) (p : Addr) (u : Nat) (hu : u < 2 ^ 64)
    (h : σ.cell p = u64Cell u) :
    readU64Cell σ p = .ok u := by
  have hmod : (BitVec.ofNat 64 u).toNat = u := by
    simp only [BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt hu
  have hu' : u < 18446744073709551616 := hu
  simp [readU64Cell, h, u64Cell, hmod, hu']

/-- Thread `(c, g, t)` can address its own `localU64Addr c t nm`. -/
theorem localU64Addr_visible (c : Cta) (g t : Nat) (nm : Name) :
    ViewName.Visible (.thread c g t) (localU64Addr c t nm) := by
  rw [ViewName.visible_iff_accessible]
  simp [localU64Addr, Accessible]

/-- Thread-local `uint64` cells are accessible exclusively by the owning thread `(c, _, t)`. -/
theorem localU64Addr_accessible_iff (a : Agent) (c : Cta) (t : Nat) (nm : Name) :
    Accessible a (localU64Addr c t nm).space ↔ ∃ g, a = .thread c g t :=
  accessible_local_iff

/-- Thread-local `uint64` cells are `AccessibleAt` exclusively by the owning thread `(c, _, t)`. -/
theorem localU64Addr_accessibleAt_iff (symm : VeriTile.Triton.RegionName → Bool)
    (a : Agent) (c : Cta) (t : Nat) (nm : Name) :
    AccessibleAt symm a (localU64Addr c t nm) ↔ ∃ g, a = .thread c g t := by
  simp [AccessibleAt, localU64Addr, accessible_local_iff]

/-- Every thread-local `uint64` cell is distinct from every global address. -/
theorem localU64Addr_ne_global (c : Cta) (t : Nat) (nm : Name) (r : Rank)
    (reg : VeriTile.Triton.RegionName) (off : Nat) :
    localU64Addr c t nm ≠ ⟨.global r, reg, off⟩ := by
  intro h; cases h

/-- Every thread-local `uint64` cell is distinct from every shared address. -/
theorem localU64Addr_ne_shared (c c' : Cta) (t : Nat) (nm : Name)
    (reg : VeriTile.Triton.RegionName) (off : Nat) :
    localU64Addr c t nm ≠ ⟨.shared c', reg, off⟩ := by
  intro h; cases h

theorem rankLocalAddr_ne_srcAddr (c : Cta) (t : Nat) (pe : Fin 2) (i : Nat) :
    rankLocalAddr c t ≠ srcAddr pe i := by
  intro h; cases h

theorem rankLocalAddr_ne_dstAddr (c : Cta) (t : Nat) (pe : Fin 2) (i : Nat) :
    rankLocalAddr c t ≠ dstAddr pe i := by
  intro h; cases h

/-- Distinct `(cta, t)` pairs have disjoint `rankLocalAddr` cells. -/
theorem rankLocalAddr_inj {c₁ c₂ : Cta} {t₁ t₂ : Nat}
    (h : rankLocalAddr c₁ t₁ = rankLocalAddr c₂ t₂) : c₁ = c₂ ∧ t₁ = t₂ := by
  simp only [rankLocalAddr, localU64Addr, Addr.mk.injEq, Space.local.injEq, and_true] at h
  exact h

/-- `rankLocalAddr` has thread lifetime. -/
theorem rankLocalAddr_lifetime (c : Cta) (t : Nat) :
    (rankLocalAddr c t).space.lifetime = .thread :=
  rfl

/-- Once a configuration reaches `Complete`, no thread-local `rank` cell is live. -/
theorem rankLocalAddr_not_live_of_complete {P : Type} {cfg : Config P}
    (hcomp : Complete cfg) (c : Cta) (t : Nat) :
    ¬ (rankLocalAddr c t).space.live cfg.Running := by
  intro hlive
  obtain ⟨a, _, hrun, _⟩ := hlive
  exact hrun (hcomp.1 a)

/-- Thread-confined single-cell write into a thread-local address `p` (`p.space = .local c t`),
implemented directly via `DistState.setView` so `Within`, `frame`, `SameLocal`, and
`FootprintSound` hold for arbitrary 64-bit `MemCell` values using only the public API. -/
noncomputable def writeLocalCell (c : Cta) (g t : Nat) (p : Addr) (hp : p.space = .local c t)
    (v : MemCell) (σ : DistState) : DistState :=
  let a : Agent := .thread c g t
  let hv : ViewName.Visible a p := by
    rw [ViewName.visible_iff_accessible]; simp [a, hp, Accessible]
  let b : BlockState :=
    { σ.view a with
      mem := fun r o =>
        if r = ViewName.name a p hv ∧ o = p.offset then v else (σ.view a).mem r o }
  σ.setView a b

theorem writeLocalCell_within (ctx : Worker) (c : Cta) (g t : Nat)
    (hctx : ctx.agent = .thread c g t) (p : Addr) (hp : p.space = .local c t)
    (v : MemCell) (σ : DistState) :
    Within ctx σ (writeLocalCell c g t p hp v σ) := by
  unfold Within writeLocalCell
  rw [hctx]
  exact ⟨_, rfl⟩

theorem writeLocalCell_cell_eq (c : Cta) (g t : Nat) (p : Addr) (hp : p.space = .local c t)
    (v : MemCell) (σ : DistState) :
    (writeLocalCell c g t p hp v σ).cell p = v := by
  unfold writeLocalCell
  dsimp only
  rw [DistState.setView_eq_setSubView]
  have ha : (Agent.thread c g t).cta? = some c := rfl
  have hv : ViewName.Visible (.thread c g t) p := by
    rw [ViewName.visible_iff_accessible]; simp [hp, Accessible]
  rw [DistState.cell_setSubView_of_visible σ ha _ p hv]
  simp

theorem writeLocalCell_cell_ne (c : Cta) (g t : Nat) (p : Addr) (hp : p.space = .local c t)
    (v : MemCell) (σ : DistState) {q : Addr} (hne : q ≠ p) :
    (writeLocalCell c g t p hp v σ).cell q = σ.cell q := by
  unfold writeLocalCell
  dsimp only
  rw [DistState.setView_eq_setSubView]
  have ha : (Agent.thread c g t).cta? = some c := rfl
  by_cases hvq : ViewName.Visible (.thread c g t) q
  · rw [DistState.cell_setSubView_of_visible σ ha _ q hvq]
    dsimp only
    have hneq : ¬ (ViewName.name (.thread c g t) q hvq =
        ViewName.name (.thread c g t) p (by rw [ViewName.visible_iff_accessible]; simp [hp, Accessible]) ∧
        q.offset = p.offset) := by
      rintro ⟨hr, ho⟩
      apply hne
      have h1 := ViewName.address_name (.thread c g t) q hvq
      have h2 := ViewName.address_name (.thread c g t) p
        (by rw [ViewName.visible_iff_accessible]; simp [hp, Accessible])
      rw [← h1, ← h2, hr, ho]
    rw [if_neg hneq, DistState.view_eq_subView, DistState.subView_mem_visible σ ha q hvq]
  · exact DistState.cell_setSubView_of_not_visible σ (.thread c g t) _ q hvq

theorem writeLocalCell_sameLocal_self (c : Cta) (g t : Nat) (p : Addr) (hp : p.space = .local c t)
    (v : MemCell) (σ : DistState) :
    DistState.SameLocal (.thread c g t) σ (writeLocalCell c g t p hp v σ) := by
  unfold DistState.SameLocal writeLocalCell
  dsimp only
  have ha : (Agent.thread c g t).cta? = some c := rfl
  rw [DistState.view_eq_subView, DistState.view_eq_subView, DistState.setView_eq_setSubView,
    DistState.subView_setSubView σ ha]
  apply BlockState.ext
  · intro _ _; rfl
  · intro _ _ _; rfl
  · intro ax; exact congrFun (DistState.subView_pids σ ha) ax
  · intro _ _; rfl
  · intro _; rfl

theorem writeLocalCell_sameLocal_ne (c : Cta) (g t : Nat) (p : Addr) (hp : p.space = .local c t)
    (v : MemCell) (σ : DistState) {a : Agent} (hne : a ≠ .thread c g t) :
    DistState.SameLocal a σ (writeLocalCell c g t p hp v σ) :=
  DistState.sameLocal_setView_ne σ hne _

theorem writeLocalCell_sameLocal_pres (c : Cta) (g t : Nat) (p : Addr) (hp : p.space = .local c t)
    (v : MemCell) {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal (.thread c g t) σ₁ σ₂) :
    DistState.SameLocal (.thread c g t)
      (writeLocalCell c g t p hp v σ₁) (writeLocalCell c g t p hp v σ₂) := by
  have h1 := writeLocalCell_sameLocal_self c g t p hp v σ₁
  have h2 := writeLocalCell_sameLocal_self c g t p hp v σ₂
  unfold DistState.SameLocal at hl h1 h2 ⊢
  cases hv1 : σ₁.view (.thread c g t)
  cases hv2 : σ₂.view (.thread c g t)
  cases hw1 : (writeLocalCell c g t p hp v σ₁).view (.thread c g t)
  cases hw2 : (writeLocalCell c g t p hp v σ₂).view (.thread c g t)
  rw [hv1, hv2] at hl
  rw [hv1, hw1] at h1
  rw [hv2, hw2] at h2
  simp_all

/-- **Arithmetic agreement (`uint64` vs `int32` XOR on `< 2^31`)**: for any natural numbers
`a, b < 2^31`, unsigned 64-bit XOR and signed 32-bit `Int32` XOR both equal `a ^^^ b < 2^31`. -/
theorem u64_xor_eq_int32_xor_of_lt {a b : Nat} (ha : a < 2 ^ 31) (hb : b < 2 ^ 31) :
    (BitVec.ofNat 64 a ^^^ BitVec.ofNat 64 b).toNat = a ^^^ b ∧
    a ^^^ b < 2 ^ 31 ∧
    (Int32.ofInt (Int.ofNat a) ^^^ Int32.ofInt (Int.ofNat b)).toInt = Int.ofNat (a ^^^ b) := by
  have hlt : a ^^^ b < 2 ^ 31 := Nat.xor_lt_two_pow ha hb
  have hlt64 : a < 2 ^ 64 := by omega
  have hlt64b : b < 2 ^ 64 := by omega
  have hlt32a : a < 2 ^ 32 := by omega
  have hlt32b : b < 2 ^ 32 := by omega
  have hu64 : (BitVec.ofNat 64 a ^^^ BitVec.ofNat 64 b).toNat = a ^^^ b := by
    rw [BitVec.toNat_xor, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hlt64, Nat.mod_eq_of_lt hlt64b]
  have hi32 : (Int32.ofInt (Int.ofNat a) ^^^ Int32.ofInt (Int.ofNat b)).toInt = Int.ofNat (a ^^^ b) := by
    have hbv : (Int32.ofInt (Int.ofNat a) ^^^ Int32.ofInt (Int.ofNat b)).toBitVec =
        BitVec.ofNat 32 (a ^^^ b) := by
      apply BitVec.eq_of_toNat_eq
      simp only [Int32.toBitVec_xor, BitVec.toNat_xor, Int32.toBitVec_ofInt,
        Int.ofNat_eq_natCast, BitVec.ofInt_natCast, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt hlt32a, Nat.mod_eq_of_lt hlt32b, Nat.mod_eq_of_lt (by omega : a ^^^ b < 2 ^ 32)]
    change (Int32.ofInt (Int.ofNat a) ^^^ Int32.ofInt (Int.ofNat b)).toBitVec.toInt = Int.ofNat (a ^^^ b)
    rw [hbv, BitVec.toInt_eq_toNat_cond]
    have hbvNat : (BitVec.ofNat 32 (a ^^^ b)).toNat = a ^^^ b := by
      rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
    rw [hbvNat]
    have hlt2 : 2 * (a ^^^ b) < 4294967296 := by omega
    simp [hlt2]
  exact ⟨hu64, hlt, hi32⟩

/-! ## 2. Bench-local verbatim thread-local `uint64` operational semantics (`p2pVerbatimLaunch`) -/

/-- Cursor extended with thread-local 1-element `uint64` cell bindings `(nm, addr)` allocated by
`nm = T.alloc_local([1], "uint64")`. -/
structure VerbatimCursor extends Cursor where
  u64Cells : List (Name × Addr) := []

/-- Lift a standard `Cursor` to a `VerbatimCursor` with no thread-local `uint64` cells. -/
def VerbatimCursor.ofCursor (c : Cursor) : VerbatimCursor :=
  { toCursor := c, u64Cells := [] }

/-- Value produced by `evalU64`: either a standard signed `int32` scalar or a 64-bit unsigned
integer (`BitVec 64`) read from a thread-local `uint64` cell or 64-bit literal. -/
inductive U64Val where
  | i32 (v : Int)
  | u64 (v : BitVec 64)
  deriving DecidableEq, Repr

/-- Convert a `U64Val` to its mathematical integer value. -/
def U64Val.toInt : U64Val → Int
  | .i32 v => v
  | .u64 v => Int.ofNat v.toNat

/-- Convert a `U64Val` to a `BitVec 64` when non-negative. -/
def U64Val.toBitVec64 : U64Val → Except String (BitVec 64)
  | .u64 w => .ok w
  | .i32 (.ofNat n) =>
    if n < 2 ^ 64 then .ok (BitVec.ofNat 64 n)
    else .error "integer exceeds uint64"
  | .i32 (.negSucc _) => .error "negative integer in uint64 operand"

/-- Evaluate an integer / peer expression in a frame that also tracks thread-local 1-element
`uint64` cells `u64s`. Reads of `nm[0]` for `(nm, addr) ∈ u64s` read `f.memory.cell addr` as a
64-bit unsigned integer; all other indexed buffer reads fail closed. -/
def evalU64 (u64s : List (Name × Addr)) (f : TileLang.Expr.Frame) :
    Value → Except String U64Val
  | .index nm [.atIndex (.integer 0)] =>
    match u64s.lookup nm with
    | some addr => do
      let u ← readU64Cell f.memory addr
      return .u64 (BitVec.ofNat 64 u)
    | none => .error "expected a scalar or thread-local uint64 operand"
  | .integer n =>
    if n < 2 ^ 31 then .ok (.i32 (Int.ofNat n))
    else if n < 2 ^ 64 then .ok (.u64 (BitVec.ofNat 64 n))
    else .error "integer literal outside uint64"
  | .neg (.integer n) =>
    if n ≤ 2 ^ 31 then .ok (.i32 (- Int.ofNat n))
    else .error "signed int32 overflow"
  | .ident nm =>
    match f.names.lookup nm with
    | some (.integer i) => .ok (.i32 i)
    | some (.int64 i) =>
      if 0 ≤ i ∧ i < 2 ^ 64 then .ok (.u64 (BitVec.ofNat 64 i.toNat))
      else .error "int64 binding outside uint64"
    | _ => .error s!"unbound integer name {nm}"
  | .binary .xor x y => do
    let vx ← evalU64 u64s f x
    let vy ← evalU64 u64s f y
    match vx, vy with
    | .i32 a, .i32 b => return .i32 (Int32.ofInt a ^^^ Int32.ofInt b).toInt
    | _, _ => do
      let wx ← vx.toBitVec64
      let wy ← vy.toBitVec64
      return .u64 (wx ^^^ wy)
  | _ => .error "unsupported uint64 peer expression"

/-- Exact memory read footprint of `evalU64`. -/
def evalU64Reads (u64s : List (Name × Addr)) : Value → Set Addr
  | .index nm [.atIndex (.integer 0)] =>
    match u64s.lookup nm with
    | some addr => {addr}
    | none => ∅
  | .binary .xor x y => evalU64Reads u64s x ∪ evalU64Reads u64s y
  | _ => ∅

/-- `evalU64` depends only on the cells in `evalU64Reads`. -/
theorem evalU64_congr (u64s : List (Name × Addr)) (f : TileLang.Expr.Frame) (σ : DistState)
    (v : Value) (hag : DistState.AgreesOn (evalU64Reads u64s v) f.memory σ) :
    evalU64 u64s { f with memory := σ } v = evalU64 u64s f v := by
  cases v with
  | index nm cs =>
    cases cs with
    | nil => rfl
    | cons c rest =>
      cases c with
      | atIndex idx =>
        cases idx with
        | integer n =>
          cases n with
          | zero =>
            cases rest with
            | nil =>
              simp only [evalU64, evalU64Reads] at hag ⊢
              cases hlk : u64s.lookup nm with
              | none => rfl
              | some addr =>
                rw [hlk] at hag
                have hcell : f.memory.cell addr = σ.cell addr := hag addr rfl
                simp [readU64Cell, hcell]
            | cons _ _ => rfl
          | succ _ => rfl
        | _ => rfl
      | slice _ _ => rfl
  | integer _ => rfl
  | neg x => cases x <;> rfl
  | ident _ => rfl
  | binary op x y =>
    cases op with
    | xor =>
      simp only [evalU64Reads] at hag
      have hx := evalU64_congr u64s f σ x (fun p hp => hag p (Or.inl hp))
      have hy := evalU64_congr u64s f σ y (fun p hp => hag p (Or.inr hp))
      simp only [evalU64, hx, hy]
    | _ => rfl
  | _ => rfl

/-- Peer operand evaluation extending `Cursor.peArg` with thread-local `uint64` cell reads:
when the operand has no indexed buffer reads, delegates verbatim to `Cursor.peArg`; otherwise
evaluates through `evalU64` reading only declared `u64Cells` from `σ`. -/
noncomputable def VerbatimCursor.peArgU64 (q : VerbatimCursor) (σ : DistState) :
    Option Value → Except String (Option Int)
  | none => .ok none
  | some v =>
    if (Params.valueNames v).isEmpty then
      q.toCursor.peArg (some v)
    else do
      let val ← evalU64 q.u64Cells (q.toCursor.frame σ) v
      return some val.toInt

noncomputable abbrev peArgU64 := VerbatimCursor.peArgU64

/-- Exact memory read footprint of `peArgU64`. -/
def peArgU64Reads (q : VerbatimCursor) : Option Value → Set Addr
  | none => ∅
  | some v =>
    if (Params.valueNames v).isEmpty then ∅ else evalU64Reads q.u64Cells v

theorem peArgU64_congr (q : VerbatimCursor) {σ₁ σ₂ : DistState} (o : Option Value)
    (hag : DistState.AgreesOn (peArgU64Reads q o) σ₁ σ₂) :
    q.peArgU64 σ₂ o = q.peArgU64 σ₁ o := by
  cases o with
  | none => rfl
  | some v =>
    dsimp only [VerbatimCursor.peArgU64]
    dsimp only [peArgU64Reads] at hag
    by_cases hne : (Params.valueNames v).isEmpty = Bool.true
    · simp only [hne, ↓reduceIte]
    · simp only [hne] at hag ⊢
      have hev := evalU64_congr q.u64Cells (q.toCursor.frame σ₁) σ₂ v hag
      change (do let val ← evalU64 q.u64Cells { q.toCursor.frame σ₁ with memory := σ₂ } v; return some val.toInt) =
        (do let val ← evalU64 q.u64Cells (q.toCursor.frame σ₁) v; return some val.toInt)
      rw [hev]

/-- Local helper replicating private `GetBlockCut.scaleArg?` lookup by keyword or positional index
using only the public API; `kwOrPosArg?` and `scaleArg?` agree whenever `TileSignature.binds`
succeeds (including the keyword-only `T.get_block` arguments used here). -/
def kwOrPosArg? (args : List Argument) (key : Name) (posIdx : Nat) : Option Value :=
  let kw := args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | _ => none
  match kw with
  | some v => some v
  | none =>
    let pos := args.filterMap fun
      | .pos v => some v
      | .keyword _ _ => none
    pos[posIdx]?

/-- `Cursor.putNext` lifted to `VerbatimCursor`, preserving `u64Cells`. -/
def VerbatimCursor.putNext (q : VerbatimCursor) (s : Statement) (k : Nat)
    (v : Option TileLang.Expr.Scalar) : VerbatimCursor :=
  { toCursor := q.toCursor.putNext s k v, u64Cells := q.u64Cells }

/-- `Cursor.putDone` lifted to `VerbatimCursor`, preserving `u64Cells`. -/
def VerbatimCursor.putDone (q : VerbatimCursor) : VerbatimCursor :=
  { toCursor := q.toCursor.putDone, u64Cells := q.u64Cells }

/-- Verbatim `T.get_block` plan resolution: identical to `Cursor.getBlockPlan` except `src_pe` is
evaluated via `peArgU64` (allowing thread-local `uint64` cell reads such as `rank[0] ^ 1`). -/
noncomputable def getBlockPlanVerbatim (q : VerbatimCursor) (σ : DistState) (a : Agent)
    (args : List Argument) : Except String (PutCut.Plan × Nat) := do
  unless (TileSignature.binds ⟨[`src, `dst, `size, `src_pe], 3, 4⟩ args) do
    throw "invalid get_block arguments"
  let some src := kwOrPosArg? args `src 0 | throw "missing get_block source"
  let some dst := kwOrPosArg? args `dst 1 | throw "missing get_block destination"
  let n ← q.toCursor.getBlockSize (kwOrPosArg? args `size 2)
  unless 0 < n do throw "get_block size must be positive"
  let s ← PutCut.range (q.toCursor.frame (.single default)) src n
  let d ← PutCut.range (q.toCursor.frame (.single default)) dst n
  unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
    throw "get_block source and destination dtypes differ"
  let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported get_block dtype"
  let peerArg := kwOrPosArg? args `src_pe 3
  let pe ← q.peArgU64 σ peerArg
  let literal := match peerArg with | none | some (.neg (.integer 1)) => Bool.true | _ => Bool.false
  if pe == some (-1) && !literal then throw "non-literal peer -1"
  let s0 ← MemCut.peer a q.names s.base pe
  let d0 ← MemCut.peer a q.names d.base none
  unless s0.offset % c = 0 && d0.offset % c = 0 do throw "get_block range is not 16-byte aligned"
  unless PutCut.disjoint s0 d0 n do throw "get_block ranges are not disjoint"
  return (⟨s0, d0, n⟩, c)

/-- Read footprint of `getBlockPlanVerbatim`. -/
def getBlockPlanVerbatimReads (q : VerbatimCursor) (args : List Argument) : Set Addr :=
  peArgU64Reads q (kwOrPosArg? args `src_pe 3)

theorem getBlockPlanVerbatim_congr_mem (q : VerbatimCursor) {σ₁ σ₂ : DistState} (a : Agent)
    (args : List Argument) (hag : DistState.AgreesOn (getBlockPlanVerbatimReads q args) σ₁ σ₂) :
    getBlockPlanVerbatim q σ₂ a args = getBlockPlanVerbatim q σ₁ a args := by
  unfold getBlockPlanVerbatim
  have hpe := peArgU64_congr q (kwOrPosArg? args `src_pe 3) hag
  simp only [hpe]

theorem getBlockPlanVerbatim_congr_cursor (q q' : VerbatimCursor) (σ : DistState) (a : Agent)
    (args : List Argument)
    (hnames : q.names = q'.names) (hfixed : q.fixed = q'.fixed)
    (hfloats : q.floats = q'.floats) (hu64 : q.u64Cells = q'.u64Cells) :
    getBlockPlanVerbatim q σ a args = getBlockPlanVerbatim q' σ a args := by
  have hframe : ∀ τ, q.toCursor.frame τ = q'.toCursor.frame τ := fun τ => by
    simp [Cursor.frame, hnames, hfixed, hfloats]
  have hsz : q.toCursor.getBlockSize (kwOrPosArg? args `size 2) =
      q'.toCursor.getBlockSize (kwOrPosArg? args `size 2) := by
    unfold Cursor.getBlockSize
    cases kwOrPosArg? args `size 2 with
    | none => rfl
    | some v => cases v <;> simp [hnames, hfixed, hframe]
  have hpe : q.peArgU64 σ (kwOrPosArg? args `src_pe 3) =
      q'.peArgU64 σ (kwOrPosArg? args `src_pe 3) := by
    unfold VerbatimCursor.peArgU64 Cursor.peArg
    cases kwOrPosArg? args `src_pe 3 with
    | none => rfl
    | some v => simp [hframe, hu64]
  unfold getBlockPlanVerbatim
  simp only [hsz, hframe, hpe, hnames]

/-- Map a `Next` continuation over `Except String`. -/
def mapNextVerbatim {α β : Type} (f : α → β) : Next α → Next β
  | .finish => .finish
  | .emitGroup hd tl k => .emitGroup hd tl fun vs => f (k vs)

/-- Resolve `T.get_block` on a `VerbatimCursor`, reading `src_pe` via `getBlockPlanVerbatim`. -/
noncomputable def resolveGetBlockVerbatim (q : VerbatimCursor) (σ : DistState) (s : Statement)
    (a : Agent) (args : List Argument) : Except String (Next (Except String VerbatimCursor)) := do
  let .thread _ _ t := a | throw "get_block needs a thread agent"
  let B ← SyncCut.threadsOf q.names
  unless t < B do throw "get_block thread outside the block"
  let (P, c) ← getBlockPlanVerbatim q.putDone σ a args
  GetBlockCut.step a P (GetBlockCut.elems B c P.size t) (← PutCut.stepOf q.names)
    (q.names.lookup PutCut.valueName) (q.putNext s) q.putDone

/-- Verbatim cut resolver composing `resolveGetBlockVerbatim`, `Cursor.resolveFenceSys`, and
`resolveCutWithP2P`, carrying `u64Cells` across continuations. -/
noncomputable def resolveCutVerbatim (q : VerbatimCursor) (σ : DistState) (s : Statement)
    (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String VerbatimCursor)) :=
  match s with
  | .invoke `T.get_block args => resolveGetBlockVerbatim q σ s a args
  | _ =>
    (resolveCutWithP2P q.toCursor s a layout).map
      (mapNextVerbatim (Except.map fun c => { toCursor := c, u64Cells := q.u64Cells }))

/-- Exact read footprint of `resolveCutVerbatim`. -/
def resolveCutVerbatimReads (q : VerbatimCursor) : Statement → Set Addr
  | .invoke `T.get_block args => getBlockPlanVerbatimReads q.putDone args
  | _ => ∅

theorem resolveCutVerbatim_congr_mem (q : VerbatimCursor) {σ₁ σ₂ : DistState} (s : Statement)
    (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (hag : DistState.AgreesOn (resolveCutVerbatimReads q s) σ₁ σ₂) :
    resolveCutVerbatim q σ₂ s a layout = resolveCutVerbatim q σ₁ s a layout := by
  cases s with
  | invoke fn args =>
    by_cases hgb : fn = `T.get_block
    · subst hgb
      simp only [resolveCutVerbatim, resolveGetBlockVerbatim,
        getBlockPlanVerbatim_congr_mem q.putDone a args hag]
    · simp [resolveCutVerbatim, hgb]
  | _ => rfl

/-- Frame carrying both the standard `Expr.Frame` and thread-local `uint64` cell bindings. -/
structure VerbatimFrame where
  frame : TileLang.Expr.Frame
  u64Cells : List (Name × Addr)

/-- Start a `VerbatimCursor` from a post-prefix `VerbatimFrame` and remaining statements. -/
def VerbatimCursor.start (vf : VerbatimFrame) (code : List Statement) (signals : List Name := []) :
    VerbatimCursor :=
  { toCursor := Cursor.start vf.frame code signals, u64Cells := vf.u64Cells }

/-- Construct the `VerbatimFrame` of a `VerbatimCursor` in memory `σ`. -/
def VerbatimCursor.vframe (p : VerbatimCursor) (σ : DistState) : VerbatimFrame :=
  ⟨p.toCursor.frame σ, p.u64Cells⟩

/-- Frame transformer with state-dependent read and write footprints over `VerbatimFrame`. -/
structure VFx where
  run : VerbatimFrame → Except String VerbatimFrame
  reads : VerbatimFrame → Set Addr
  writes : VerbatimFrame → Set Addr

/-- Every declared thread-local `uint64` cell lies in `a`'s own `Space.local c t`. -/
def U64Scoped (a : Agent) (u64s : List (Name × Addr)) : Prop :=
  ∀ nm addr, (nm, addr) ∈ u64s →
    ∃ c g t, a = .thread c g t ∧ addr.space = .local c t

/-- Soundness of a `VFx` transformer (mirroring `Exec.Fx.Sound`). -/
structure VFx.Sound (ctx : Worker) (F : VFx) : Prop where
  keeps : ∀ vf vf', TileLang.Expr.Scoped ctx.agent vf.frame.names →
    U64Scoped ctx.agent vf.u64Cells → F.run vf = .ok vf' →
    TileLang.Expr.Scoped ctx.agent vf'.frame.names ∧ U64Scoped ctx.agent vf'.u64Cells
  frame : ∀ vf vf', F.run vf = .ok vf' →
    ∀ p, p ∉ F.writes vf → vf'.frame.memory.cell p = vf.frame.memory.cell p
  within : ∀ vf vf', TileLang.Expr.Scoped ctx.agent vf.frame.names →
    U64Scoped ctx.agent vf.u64Cells → F.run vf = .ok vf' →
    Within ctx vf.frame.memory vf'.frame.memory
  determine : ∀ vf σ,
    DistState.AgreesOn (F.reads vf) vf.frame.memory σ →
    DistState.SameLocal ctx.agent vf.frame.memory σ →
    F.reads ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ = F.reads vf ∧
    F.writes ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ = F.writes vf ∧
    ∀ vf', F.run vf = .ok vf' →
      ∃ τ, F.run ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ =
          .ok ⟨{ vf'.frame with memory := τ }, vf'.u64Cells⟩ ∧
        DistState.AgreesOn (F.writes vf) vf'.frame.memory τ ∧
        DistState.SameLocal ctx.agent vf'.frame.memory τ

def VFx.ok : VFx := ⟨fun vf => .ok vf, fun _ => ∅, fun _ => ∅⟩
def VFx.fail (e : String) : VFx := ⟨fun _ => .error e, fun _ => ∅, fun _ => ∅⟩

def VFx.seq (a b : VFx) : VFx where
  run vf := a.run vf >>= b.run
  reads vf := a.reads vf ∪ (match a.run vf with | .ok vg => b.reads vg | .error _ => ∅)
  writes vf := a.writes vf ∪ (match a.run vf with | .ok vg => b.writes vg | .error _ => ∅)

def VFx.cond {α : Type} (g : VerbatimFrame → Except String α) (G : VerbatimFrame → Set Addr)
    (k : α → VFx) : VFx where
  run vf := g vf >>= fun x => (k x).run vf
  reads vf := G vf ∪ (match g vf with | .ok x => (k x).reads vf | .error _ => ∅)
  writes vf := match g vf with | .ok x => (k x).writes vf | .error _ => ∅

/-- Lift a standard `Fx` to `VFx` (leaving `u64Cells` unchanged). -/
def VFx.ofFx (F : Fx) : VFx where
  run vf := (F.run vf.frame).map fun f' => ⟨f', vf.u64Cells⟩
  reads vf := F.reads vf.frame
  writes vf := F.writes vf.frame

/-- Local statement semantics extending `stmtFx` with:
1. `nm = T.alloc_local([1], "uint64")`: allocates a 1-element thread-local `uint64` cell at
   `localU64Addr ctx.cta t nm` in `vf.u64Cells` (zero memory accesses, zero events).
2. `nm[0] = rhs` when `(nm, addr) ∈ vf.u64Cells`: evaluates `rhs` via `evalU64` and writes
   `u64Cell u` to `addr` via `writeLocalCell`.
All other statements delegate directly to `stmtFx ctx s lib`. -/
noncomputable def verbatimStmtFx (ctx : Worker) (s : Statement)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : VFx :=
  match s with
  | .assign (.variable nm) (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]) =>
    { run := fun vf =>
        match ctx.thread with
        | some (_, t) =>
          if nm ∈ vf.frame.fixed || (vf.u64Cells.lookup nm).isSome then
            .error s!"uint64 alloc shadows existing binding {nm}"
          else
            .ok ⟨{ vf.frame with fixed := nm :: vf.frame.fixed },
              (nm, localU64Addr ctx.cta t nm) :: vf.u64Cells⟩
        | none => .error "uint64 alloc_local needs a thread agent"
      reads := fun _ => ∅
      writes := fun _ => ∅ }
  | .assign (.index nm [.atIndex (.integer 0)]) rhs =>
    { run := fun vf =>
        match vf.u64Cells.lookup nm with
        | some addr =>
          match ctx.thread with
          | some (g, t) =>
            if hsp : addr.space = .local ctx.cta t then do
              let val ← evalU64 vf.u64Cells vf.frame rhs
              let w ← val.toBitVec64
              return ⟨{ vf.frame with memory := writeLocalCell ctx.cta g t addr hsp (u64Cell w.toNat) vf.frame.memory },
                vf.u64Cells⟩
            else .error "foreign thread-local uint64 cell"
          | none => .error "uint64 store needs a thread agent"
        | none => ((stmtFx ctx s lib).run vf.frame).map fun f' => ⟨f', vf.u64Cells⟩
      reads := fun vf =>
        match vf.u64Cells.lookup nm with
        | some _ => evalU64Reads vf.u64Cells rhs
        | none => (stmtFx ctx s lib).reads vf.frame
      writes := fun vf =>
        match vf.u64Cells.lookup nm with
        | some addr => {addr}
        | none => (stmtFx ctx s lib).writes vf.frame }
  | _ => VFx.ofFx (stmtFx ctx s lib)

/-- Sequential composition of `verbatimStmtFx` over a flat statement list. -/
noncomputable def verbatimStmtsFx (ctx : Worker)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    List Statement → VFx
  | [] => VFx.ok
  | s :: ss => VFx.seq (verbatimStmtFx ctx s lib) (verbatimStmtsFx ctx lib ss)

/-- Local prefix effect for `VerbatimCursor`. -/
noncomputable def effectVerbatim (ctx : Worker) (p : VerbatimCursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : VFx :=
  match localPrefixWithP2P p.toCursor with
  | .error reason => VFx.fail reason
  | .ok code => VFx.seq (VFx.ofFx (LocalWord.writeback ctx p.pending)) (verbatimStmtsFx ctx lib code)

/-- Cut resolution after the local prefix for `VerbatimCursor`. -/
noncomputable def cutAfterVerbatim (ctx : Worker) (p : VerbatimCursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (vf : VerbatimFrame) :
    Except String (Next (Except String VerbatimCursor)) :=
  match p.terminal, restWithP2P p.toCursor with
  | none, [] => .ok .finish
  | none, s :: ss =>
    resolveCutVerbatim (VerbatimCursor.start vf ss p.signals) vf.frame.memory s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { vf.frame with memory := .single default }
    return mapNextVerbatim (Except.map fun c => { toCursor := c, u64Cells := vf.u64Cells })
      (Cursor.emitActions ctx.agent ops)

/-- Exact read footprint of `cutAfterVerbatim`. -/
def cutAfterVerbatimReads (p : VerbatimCursor) (vf : VerbatimFrame) : Set Addr :=
  match p.terminal, restWithP2P p.toCursor with
  | none, s :: ss => resolveCutVerbatimReads (VerbatimCursor.start vf ss p.signals) s
  | _, _ => ∅

theorem cutAfterVerbatim_congr_mem (ctx : Worker) (p : VerbatimCursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (vf : VerbatimFrame) (σ : DistState)
    (hag : DistState.AgreesOn (cutAfterVerbatimReads p vf) vf.frame.memory σ) :
    cutAfterVerbatimReads p ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ =
      cutAfterVerbatimReads p vf ∧
    cutAfterVerbatim ctx p layout ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ =
      cutAfterVerbatim ctx p layout vf := by
  unfold cutAfterVerbatim cutAfterVerbatimReads
  cases hp : p.terminal with
  | some _ => cases restWithP2P p.toCursor <;> exact ⟨rfl, rfl⟩
  | none =>
    cases hr : restWithP2P p.toCursor with
    | nil => exact ⟨rfl, rfl⟩
    | cons s ss =>
      simp only [cutAfterVerbatimReads, hp, hr] at hag
      refine ⟨rfl, ?_⟩
      change resolveCutVerbatim (VerbatimCursor.start vf ss p.signals) σ s ctx.agent layout =
        resolveCutVerbatim (VerbatimCursor.start vf ss p.signals) vf.frame.memory s ctx.agent layout
      exact resolveCutVerbatim_congr_mem (VerbatimCursor.start vf ss p.signals) s ctx.agent layout hag

/-- Checked local effect for `VerbatimCursor`: runs the local prefix and checks that the following
cut resolves, charging `cutAfterVerbatimReads` to the segment's read footprint. -/
noncomputable def checkedEffectVerbatim (ctx : Worker) (p : VerbatimCursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : VFx :=
  VFx.seq (effectVerbatim ctx p lib)
    (VFx.cond (cutAfterVerbatim ctx p layout) (cutAfterVerbatimReads p) (fun _ => VFx.ok))

/-- Build an S3 `Segment` from a `VFx` transformer and template `VerbatimFrame`. -/
noncomputable def VFx.segment (F : VFx) (ctx : Worker) (template : VerbatimFrame) : Segment where
  agent := ctx.agent
  run σ := (F.run ⟨{ template.frame with memory := σ }, template.u64Cells⟩).toOption.map (·.frame.memory)
  reads σ := F.reads ⟨{ template.frame with memory := σ }, template.u64Cells⟩
  writes σ := F.writes ⟨{ template.frame with memory := σ }, template.u64Cells⟩

/-- Verbatim `AgentProgram` executing raw thread-local `uint64` allocations, `T.get_block` with
`src_pe` reading `u64Cells`, `T.fence_sys`/`T.fence_gpu`, and all `programWithP2P` cuts. -/
noncomputable def programVerbatim (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String VerbatimCursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (checkedEffectVerbatim ctx p layout lib).segment ctx (p.vframe (.single default))
  next pc σ :=
    (pc >>= fun p => (effectVerbatim ctx p lib).run (p.vframe σ) >>=
      cutAfterVerbatim ctx p layout).toOption.getD .finish

/-- Blocked agent program for non-participating or mismatched actors in a verbatim launch. -/
def blockedVerbatim (actor : Agent) : AgentProgram (Except String VerbatimCursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Per-thread verbatim S4 `Dist.Launch` built on `programVerbatim` and `bindLaunchR`-style
constant/rank binding, running `body` directly without `promoteLocalRank`. -/
noncomputable def boundLaunchVerbatim (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option TileLang.Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String VerbatimCursor) where
  program actor := match threads actor with
    | some a =>
      if actor = a.threadAgent then programVerbatim a.worker a.signalRegion (lib a)
      else blockedVerbatim actor
    | none => blockedVerbatim actor
  start actor := (threads actor).map fun a =>
    if actor = a.threadAgent then
      (a.initialCursor σ body signals floats).map fun c =>
        VerbatimCursor.ofCursor (c.bindConsts (a.boundConsts ++ [a.ranksConst]))
    else .error "TileScale thread identity mismatch"
  symm := env.symm
  reach := .global
  gridRank := env.gridRank
  abstractInitial := env.abstractInitial
  roster := env.roster
  cells := env.cells

/-- Verbatim launch body prepending `#threads = threads` ahead of `verbatimBody` (no
`promoteLocalRank` rewrite). -/
def verbatimLaunchBody : List Statement :=
  .assign (.variable SyncCut.threadsName) (.ident `threads) :: verbatimBody

/-- Exact 5-statement syntactic shape of `verbatimLaunchBody`. -/
theorem verbatimLaunchBody_eq :
    verbatimLaunchBody =
      [.assign (.variable SyncCut.threadsName) (.ident `threads),
       .assign (.variable `rank)
         (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
       .assign (.index `rank [.atIndex (.integer 0)]) (.call `T.get_rank []),
       .invoke `T.get_block
         [.keyword `src (.call `T.address_of
             [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
          .keyword `dst (.call `T.address_of
             [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
          .keyword `size (.ident `block_M),
          .keyword `src_pe (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))],
       .invoke `T.fence_sys []] :=
  rfl

/-- Verbatim per-thread S4 `Dist.Launch` for `_kernel_get_block`: identical environment, grid,
thread arguments, and `#threads` prefix as `p2pGenLaunch`, but executing the unrewritten
`verbatimBody` (`rank = T.alloc_local([1], "uint64"); rank[0] = T.get_rank(); T.get_block(...,
src_pe = rank[0] ^ 1); T.fence_sys()`). -/
noncomputable def p2pVerbatimLaunch (numBlocks block_M threads : Nat) (w : CellWrites)
    (σ : DistState) : Dist.Launch (Except String VerbatimCursor) :=
  boundLaunchVerbatim (p2pEnv w) σ (p2pThreads numBlocks block_M threads) verbatimLaunchBody []

/-! ### `VFx.Sound`, `FootprintSound`, and `NextLocal` for `programVerbatim` -/

private theorem sameLocal_symm' {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ) :
    DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at h ⊢
  cases h1 : σ.view a
  cases h2 : τ.view a
  rw [h1, h2] at h
  simp_all

private theorem within_refl' (ctx : Worker) (σ : DistState) : Within ctx σ σ :=
  ⟨σ.view ctx.agent, (σ.setView_view ctx.agent).symm⟩

private def setViewFx (ctx : Worker) (b : BlockState) : Fx where
  run f := .ok { f with memory := f.memory.setView ctx.agent b }
  reads _ := Set.univ
  writes _ := Set.univ

private theorem setViewFx_sound (ctx : Worker) (b : BlockState) : (setViewFx ctx b).Sound ctx where
  keeps f f' hs hr := by cases hr; exact hs
  frame _ _ _ p hp := absurd (Set.mem_univ p) hp
  within f f' _ hr := by cases hr; exact ⟨b, rfl⟩
  determine f σ hag hsl := by
    refine ⟨rfl, rfl, fun f' hr => ?_⟩
    cases hr
    have hcta : ctx.agent.cta? = some ctx.cta := ctx.hasCta
    refine ⟨σ.setView ctx.agent b, rfl, ?_, ?_⟩
    · intro p _
      rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
      by_cases hv : ViewName.Visible ctx.agent p
      · rw [DistState.cell_setSubView_of_visible f.memory hcta b p hv,
          DistState.cell_setSubView_of_visible σ hcta b p hv]
      · rw [DistState.cell_setSubView_of_not_visible f.memory ctx.agent b p hv,
          DistState.cell_setSubView_of_not_visible σ ctx.agent b p hv]
        exact hag p trivial
    · unfold DistState.SameLocal at hsl ⊢
      rw [DistState.view_eq_subView, DistState.view_eq_subView] at hsl ⊢
      rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView,
        DistState.subView_setSubView f.memory hcta b,
        DistState.subView_setSubView σ hcta b]
      have hu : (f.memory.context ctx.agent).undef = (σ.context ctx.agent).undef := by
        have h : (f.memory.subView ctx.agent).undef = (σ.subView ctx.agent).undef := by
          simpa using congrArg BlockState.undef hsl
        cases hctx : ctx.agent
        · rw [hctx] at hcta; cases hcta
        · rw [hctx] at h; exact h
        · rw [hctx] at h; exact h
        · rw [hctx] at h; exact h
      have hg : (f.memory.context ctx.agent).numPids = (σ.context ctx.agent).numPids := by
        have h : (f.memory.subView ctx.agent).numPids = (σ.subView ctx.agent).numPids := by
          simpa using congrArg BlockState.numPids hsl
        cases hctx : ctx.agent
        · rw [hctx] at hcta; cases hcta
        · rw [hctx] at h; exact h
        · rw [hctx] at h; exact h
        · rw [hctx] at h; exact h
      rw [hu, hg]

private theorem within_trans' {ctx : Worker} {σ₁ σ₂ σ₃ : DistState}
    (h₁ : Within ctx σ₁ σ₂) (h₂ : Within ctx σ₂ σ₃) : Within ctx σ₁ σ₃ := by
  obtain ⟨b₁, rfl⟩ := h₁
  obtain ⟨b₂, rfl⟩ := h₂
  have hseq := Fx.seq_sound (setViewFx_sound ctx b₁) (setViewFx_sound ctx b₂)
  exact hseq.within ⟨σ₁, [], [], none⟩ ⟨(σ₁.setView ctx.agent b₁).setView ctx.agent b₂, [], [], none⟩
    (fun _ _ h => by simp at h) rfl

private theorem vfx_no_run {ctx : Worker} {F : VFx} (hF : F.Sound ctx) {vf : VerbatimFrame}
    {σ : DistState} (hag : DistState.AgreesOn (F.reads vf) vf.frame.memory σ)
    (hsl : DistState.SameLocal ctx.agent vf.frame.memory σ)
    (h : ∀ vf', F.run vf ≠ .ok vf') :
    ∀ vg, F.run ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ ≠ .ok vg := by
  intro vg hg
  have hr := (hF.determine vf σ hag hsl).1
  obtain ⟨-, -, hrun⟩ := hF.determine ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ vf.frame.memory
    (fun p hp => by rw [hr] at hp; exact (hag p hp).symm) (sameLocal_symm' hsl)
  obtain ⟨τ, hτ, -⟩ := hrun vg hg
  exact h _ (by simpa using hτ)

theorem VFx.ok_sound (ctx : Worker) : VFx.ok.Sound ctx where
  keeps vf vf' hs hu hr := by cases hr; exact ⟨hs, hu⟩
  frame vf vf' hr p _ := by cases hr; rfl
  within vf vf' _ _ hr := by cases hr; exact within_refl' ctx _
  determine vf σ _ hsl := ⟨rfl, rfl, fun vf' hr => by
    cases hr; exact ⟨σ, rfl, fun _ h => h.elim, hsl⟩⟩

theorem VFx.fail_sound (ctx : Worker) (e : String) : (VFx.fail e).Sound ctx where
  keeps _ _ _ _ hr := by cases hr
  frame _ _ hr := by cases hr
  within _ _ _ _ hr := by cases hr
  determine _ _ _ _ := ⟨rfl, rfl, fun _ hr => by cases hr⟩

theorem VFx.ofFx_sound {ctx : Worker} {F : Fx} (hF : F.Sound ctx) : (VFx.ofFx F).Sound ctx where
  keeps vf vf' hs hu hr := by
    simp only [VFx.ofFx, Except.map] at hr
    cases hrun : F.run vf.frame with
    | error _ => rw [hrun] at hr; cases hr
    | ok f' =>
      rw [hrun] at hr; cases hr
      exact ⟨hF.keeps vf.frame f' hs hrun, hu⟩
  frame vf vf' hr p hp := by
    simp only [VFx.ofFx, Except.map] at hr
    cases hrun : F.run vf.frame with
    | error _ => rw [hrun] at hr; cases hr
    | ok f' =>
      rw [hrun] at hr; cases hr
      exact hF.frame vf.frame f' hrun p hp
  within vf vf' hs _ hr := by
    simp only [VFx.ofFx, Except.map] at hr
    cases hrun : F.run vf.frame with
    | error _ => rw [hrun] at hr; cases hr
    | ok f' =>
      rw [hrun] at hr; cases hr
      exact hF.within vf.frame f' hs hrun
  determine vf σ hag hsl := by
    obtain ⟨hr, hw, hrun⟩ := hF.determine vf.frame σ hag hsl
    refine ⟨hr, hw, fun vf' hvf' => ?_⟩
    simp only [VFx.ofFx, Except.map] at hvf'
    cases hf : F.run vf.frame with
    | error _ => rw [hf] at hvf'; cases hvf'
    | ok f' =>
      rw [hf] at hvf'; cases hvf'
      obtain ⟨τ, hτ, hwa, hsl'⟩ := hrun f' hf
      exact ⟨τ, by simp [VFx.ofFx, Except.map, hτ], hwa, hsl'⟩

theorem VFx.seq_sound {ctx : Worker} {a b : VFx} (ha : a.Sound ctx) (hb : b.Sound ctx) :
    (VFx.seq a b).Sound ctx where
  keeps vf vf' hs hu hr := by
    obtain ⟨vg, hg, hr⟩ := TileLang.Expr.bind_ok hr
    obtain ⟨hs1, hu1⟩ := ha.keeps vf vg hs hu hg
    exact hb.keeps vg vf' hs1 hu1 hr
  frame vf vf' hr p hp := by
    obtain ⟨vg, hg, hr⟩ := TileLang.Expr.bind_ok hr
    simp only [VFx.seq, hg, Set.mem_union, not_or] at hp
    rw [hb.frame vg vf' hr p hp.2, ha.frame vf vg hg p hp.1]
  within vf vf' hs hu hr := by
    obtain ⟨vg, hg, hr⟩ := TileLang.Expr.bind_ok hr
    obtain ⟨hs1, hu1⟩ := ha.keeps vf vg hs hu hg
    exact within_trans' (ha.within vf vg hs hu hg) (hb.within vg vf' hs1 hu1 hr)
  determine vf σ hag hsl := by
    have hag₁ : DistState.AgreesOn (a.reads vf) vf.frame.memory σ :=
      fun p hp => hag p (by simp [VFx.seq, hp])
    obtain ⟨hra, hwa, hruna⟩ := ha.determine vf σ hag₁ hsl
    cases hg : a.run vf with
    | error e =>
      have hσ := vfx_no_run ha hag₁ hsl (fun vg h => by rw [hg] at h; cases h)
      cases hgσ : a.run ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ with
      | error e' =>
        refine ⟨by simp only [VFx.seq, hra, hg, hgσ], by simp only [VFx.seq, hwa, hg, hgσ],
          fun vf' hr => by simp [VFx.seq, hg, bind, Except.bind] at hr⟩
      | ok vg' => exact absurd hgσ (hσ vg')
    | ok vg =>
      obtain ⟨τ₁, hτ₁, hw₁, hsl₁⟩ := hruna vg hg
      have hag₂ : DistState.AgreesOn (b.reads vg) vg.frame.memory τ₁ := by
        intro p hp
        by_cases hpw : p ∈ a.writes vf
        · exact hw₁ p hpw
        · have e1 := ha.frame vf vg hg p hpw
          have e2 := ha.frame ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩
            ⟨{ vg.frame with memory := τ₁ }, vg.u64Cells⟩ hτ₁ p (by rw [hwa]; exact hpw)
          simp only at e2
          rw [e1, e2]
          exact hag p (by simp [VFx.seq, hg, hp])
      obtain ⟨hrb, hwb, hrunb⟩ := hb.determine vg τ₁ hag₂ hsl₁
      refine ⟨by simp only [VFx.seq, hra, hg, hτ₁, hrb],
              by simp only [VFx.seq, hwa, hg, hτ₁, hwb], fun vf' hr => ?_⟩
      obtain ⟨vg₁, hg₁, hr⟩ := TileLang.Expr.bind_ok hr
      rw [hg] at hg₁; cases hg₁
      obtain ⟨τ₂, hτ₂, hw₂, hsl₂⟩ := hrunb vf' hr
      refine ⟨τ₂, by simp only [VFx.seq, hτ₁, bind, Except.bind, hτ₂], fun p hp => ?_, hsl₂⟩
      simp only [VFx.seq, hg, Set.mem_union] at hp
      by_cases hpb : p ∈ b.writes vg
      · exact hw₂ p hpb
      · have e1 := hb.frame vg vf' hr p hpb
        have e2 := hb.frame ⟨{ vg.frame with memory := τ₁ }, vg.u64Cells⟩
          ⟨{ vf'.frame with memory := τ₂ }, vf'.u64Cells⟩ hτ₂ p (by rw [hwb]; exact hpb)
        simp only at e2
        rw [e1, e2]
        exact hw₁ p (hp.resolve_right hpb)

theorem VFx.cond_sound {ctx : Worker} {α : Type} {g : VerbatimFrame → Except String α}
    {G : VerbatimFrame → Set Addr} {k : α → VFx}
    (hg : ∀ vf σ, DistState.AgreesOn (G vf) vf.frame.memory σ →
      G ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ = G vf ∧
      g ⟨{ vf.frame with memory := σ }, vf.u64Cells⟩ = g vf)
    (hk : ∀ x, (∃ vf, g vf = .ok x) → (k x).Sound ctx) : (VFx.cond g G k).Sound ctx where
  keeps vf vf' hs hu hr := by
    obtain ⟨x, hx, hr⟩ := TileLang.Expr.bind_ok hr
    exact (hk x ⟨vf, hx⟩).keeps vf vf' hs hu hr
  frame vf vf' hr p hp := by
    obtain ⟨x, hx, hr⟩ := TileLang.Expr.bind_ok hr
    simp only [VFx.cond, hx] at hp
    exact (hk x ⟨vf, hx⟩).frame vf vf' hr p hp
  within vf vf' hs hu hr := by
    obtain ⟨x, hx, hr⟩ := TileLang.Expr.bind_ok hr
    exact (hk x ⟨vf, hx⟩).within vf vf' hs hu hr
  determine vf σ hag hsl := by
    obtain ⟨hG, hgσ⟩ := hg vf σ (fun p hp => hag p (by simp [VFx.cond, hp]))
    cases hx : g vf with
    | error e =>
      refine ⟨by simp only [VFx.cond, hG, hgσ, hx], by simp only [VFx.cond, hgσ, hx],
        fun vf' hr => by simp [VFx.cond, hx, bind, Except.bind] at hr⟩
    | ok x =>
      obtain ⟨hr, hw, hrun⟩ := (hk x ⟨vf, hx⟩).determine vf σ
        (fun p hp => hag p (by simp [VFx.cond, hx, hp])) hsl
      refine ⟨by simp only [VFx.cond, hG, hgσ, hx, hr], by simp only [VFx.cond, hgσ, hx, hw],
        fun vf' hrf => ?_⟩
      obtain ⟨x', hx', hrf⟩ := TileLang.Expr.bind_ok hrf
      rw [hx] at hx'; cases hx'
      obtain ⟨τ, hτ, hw', hsl'⟩ := hrun vf' hrf
      exact ⟨τ, by simp only [VFx.cond, hgσ, hx, bind, Except.bind, hτ],
        by simpa only [VFx.cond, hx] using hw', hsl'⟩

private theorem lookup_mem_u64 {u64s : List (Name × Addr)} {nm : Name} {addr : Addr}
    (h : u64s.lookup nm = some addr) : (nm, addr) ∈ u64s := by
  induction u64s with
  | nil => simp at h
  | cons p ps ih =>
    obtain ⟨k, v⟩ := p
    simp only [List.lookup] at h
    split at h
    · rename_i heq
      simp only [beq_iff_eq] at heq
      cases h; subst heq; simp
    · exact List.mem_cons_of_mem _ (ih h)

theorem verbatimStmtFx_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (s : Statement) :
    (verbatimStmtFx ctx s lib).Sound ctx := by
  unfold verbatimStmtFx
  split
  · rename_i nm
    refine
      { keeps := fun vf vf' hs hu hr => by
          cases ht : ctx.thread with
          | none => simp [ht] at hr
          | some gt =>
            obtain ⟨g, t⟩ := gt
            simp only [ht] at hr
            split at hr
            · cases hr
            · cases hr
              refine ⟨hs, ?_⟩
              intro nm' addr' hmem
              simp only [List.mem_cons, Prod.mk.injEq] at hmem
              rcases hmem with ⟨rfl, rfl⟩ | hmem
              · exact ⟨ctx.cta, g, t, by simp [Worker.agent, ht], rfl⟩
              · exact hu nm' addr' hmem
        frame := fun vf vf' hr p _ => by
          cases ht : ctx.thread with
          | none => simp [ht] at hr
          | some gt =>
            simp only [ht] at hr
            split at hr <;> cases hr; rfl
        within := fun vf vf' _ _ hr => by
          cases ht : ctx.thread with
          | none => simp [ht] at hr
          | some gt =>
            simp only [ht] at hr
            split at hr <;> cases hr; exact within_refl' ctx _
        determine := fun vf σ _ hsl => by
          refine ⟨rfl, rfl, fun vf' hr => ?_⟩
          cases ht : ctx.thread with
          | none => simp [ht] at hr
          | some gt =>
            simp only [ht] at hr
            split at hr
            · cases hr
            · cases hr
              exact ⟨σ, by simp [‹_›], fun _ h => h.elim, hsl⟩ }
  · rename_i nm rhs
    have hbase := stmtFx_sound_lib ctx hk ha (.assign (.index nm [.atIndex (.integer 0)]) rhs)
    refine
      { keeps := fun vf vf' hs hu hr => by
          cases hlk : vf.u64Cells.lookup nm with
          | none =>
            simp only [hlk, Except.map] at hr
            cases hrun : (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) rhs) lib).run vf.frame with
            | error _ => rw [hrun] at hr; cases hr
            | ok f' => rw [hrun] at hr; cases hr; exact ⟨hbase.keeps vf.frame f' hs hrun, hu⟩
          | some addr =>
            simp only [hlk] at hr
            cases ht : ctx.thread with
            | none => simp [ht] at hr
            | some gt =>
              obtain ⟨g, t⟩ := gt
              simp only [ht] at hr
              split at hr
              · obtain ⟨val, hval, hr⟩ := TileLang.Expr.bind_ok hr
                obtain ⟨w, hw, hr⟩ := TileLang.Expr.bind_ok hr
                cases hr
                exact ⟨hs, hu⟩
              · cases hr
        frame := fun vf vf' hr p hp => by
          cases hlk : vf.u64Cells.lookup nm with
          | none =>
            simp only [hlk, Except.map] at hr hp
            cases hrun : (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) rhs) lib).run vf.frame with
            | error _ => rw [hrun] at hr; cases hr
            | ok f' => rw [hrun] at hr; cases hr; exact hbase.frame vf.frame f' hrun p hp
          | some addr =>
            simp only [hlk, Set.mem_singleton_iff] at hr hp
            cases ht : ctx.thread with
            | none => simp [ht] at hr
            | some gt =>
              obtain ⟨g, t⟩ := gt
              simp only [ht] at hr
              split at hr
              · rename_i hsp
                obtain ⟨val, _, hr⟩ := TileLang.Expr.bind_ok hr
                obtain ⟨w, _, hr⟩ := TileLang.Expr.bind_ok hr
                cases hr
                exact writeLocalCell_cell_ne ctx.cta g t addr hsp _ vf.frame.memory hp
              · cases hr
        within := fun vf vf' hs _ hr => by
          cases hlk : vf.u64Cells.lookup nm with
          | none =>
            simp only [hlk, Except.map] at hr
            cases hrun : (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) rhs) lib).run vf.frame with
            | error _ => rw [hrun] at hr; cases hr
            | ok f' => rw [hrun] at hr; cases hr; exact hbase.within vf.frame f' hs hrun
          | some addr =>
            simp only [hlk] at hr
            cases ht : ctx.thread with
            | none => simp [ht] at hr
            | some gt =>
              obtain ⟨g, t⟩ := gt
              simp only [ht] at hr
              split at hr
              · rename_i hsp
                obtain ⟨val, _, hr⟩ := TileLang.Expr.bind_ok hr
                obtain ⟨w, _, hr⟩ := TileLang.Expr.bind_ok hr
                cases hr
                exact writeLocalCell_within ctx ctx.cta g t (by simp [Worker.agent, ht]) addr hsp _ _
              · cases hr
        determine := fun vf σ hag hsl => by
          cases hlk : vf.u64Cells.lookup nm with
          | none =>
            simp only [hlk] at hag ⊢
            obtain ⟨hr, hw, hrun⟩ := hbase.determine vf.frame σ hag hsl
            refine ⟨hr, hw, fun vf' hvf' => ?_⟩
            simp only [Except.map] at hvf'
            cases hf : (stmtFx ctx (.assign (.index nm [.atIndex (.integer 0)]) rhs) lib).run vf.frame with
            | error _ => rw [hf] at hvf'; cases hvf'
            | ok f' =>
              rw [hf] at hvf'; cases hvf'
              obtain ⟨τ, hτ, hwa, hsl'⟩ := hrun f' hf
              exact ⟨τ, by simp [Except.map, hτ], hwa, hsl'⟩
          | some addr =>
            refine ⟨by simp [hlk], by simp [hlk], fun vf' hr => ?_⟩
            simp only [hlk] at hag hr ⊢
            cases ht : ctx.thread with
            | none => simp [ht] at hr
            | some gt =>
              obtain ⟨g, t⟩ := gt
              simp only [ht] at hr
              split at hr
              · rename_i hsp
                obtain ⟨val, hval, hr⟩ := TileLang.Expr.bind_ok hr
                obtain ⟨w, hw, hr⟩ := TileLang.Expr.bind_ok hr
                cases hr
                have hev := evalU64_congr vf.u64Cells vf.frame σ rhs hag
                have hctx : ctx.agent = .thread ctx.cta g t := by simp [Worker.agent, ht]
                rw [hctx] at hsl ⊢
                refine ⟨writeLocalCell ctx.cta g t addr hsp (u64Cell w.toNat) σ, ?_, ?_, ?_⟩
                · simp only [hsp, ↓reduceDIte, hev, hval, hw, bind, Except.bind, pure, Except.pure]
                · intro p hp
                  simp only [Set.mem_singleton_iff] at hp
                  subst hp
                  rw [writeLocalCell_cell_eq, writeLocalCell_cell_eq]
                · exact writeLocalCell_sameLocal_pres ctx.cta g t addr hsp (u64Cell w.toNat) hsl
              · cases hr }
  · exact VFx.ofFx_sound (stmtFx_sound_lib ctx hk ha s)

theorem verbatimStmtsFx_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) :
    ∀ ss : List Statement, (verbatimStmtsFx ctx lib ss).Sound ctx
  | [] => VFx.ok_sound ctx
  | s :: ss => VFx.seq_sound (verbatimStmtFx_sound_lib hk ha s) (verbatimStmtsFx_sound_lib hk ha ss)

theorem effectVerbatim_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : VerbatimCursor) :
    (effectVerbatim ctx p lib).Sound ctx := by
  unfold effectVerbatim
  split
  · exact VFx.fail_sound _ _
  · exact VFx.seq_sound (VFx.ofFx_sound (LocalWord.writeback_sound _ _))
      (verbatimStmtsFx_sound_lib hk ha _)

theorem checkedEffectVerbatim_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : VerbatimCursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (checkedEffectVerbatim ctx p layout lib).Sound ctx :=
  VFx.seq_sound (effectVerbatim_sound_lib hk ha p)
    (VFx.cond_sound (fun vf σ hag => cutAfterVerbatim_congr_mem ctx p layout vf σ hag)
      (fun _ _ => VFx.ok_sound _))

/-- **`FootprintSound` for `VFx.segment`**. -/
theorem VFx.Sound.segment {ctx : Worker} {F : VFx} (hF : F.Sound ctx) (template : VerbatimFrame)
    (hs : TileLang.Expr.Scoped ctx.agent template.frame.names)
    (hu : U64Scoped ctx.agent template.u64Cells) :
    (F.segment ctx template).FootprintSound where
  frame σ σ' hrun p hp := by
    simp only [VFx.segment] at hrun hp
    cases hr : F.run ⟨{ template.frame with memory := σ }, template.u64Cells⟩ with
    | error _ => rw [hr] at hrun; cases hrun
    | ok vf' =>
      rw [hr] at hrun
      simp only [Except.toOption, Option.map_some, Option.some.injEq] at hrun
      subst hrun
      exact hF.frame _ vf' hr p hp
  confined σ σ' hrun := by
    simp only [VFx.segment] at hrun
    cases hr : F.run ⟨{ template.frame with memory := σ }, template.u64Cells⟩ with
    | error _ => rw [hr] at hrun; cases hrun
    | ok vf' =>
      rw [hr] at hrun
      simp only [Except.toOption, Option.map_some, Option.some.injEq] at hrun
      subst hrun
      obtain ⟨b, hb⟩ := hF.within ⟨{ template.frame with memory := σ }, template.u64Cells⟩ vf' hs hu hr
      refine ⟨⟨b, hb⟩, fun a hna _ => ?_⟩
      have hne : a ≠ ctx.agent := by
        intro heq; subst heq
        have hcta := ctx.hasCta
        cases hctx : ctx.agent
        · rw [hctx] at hcta; cases hcta
        · exact hna (by simp [VFx.segment, hctx, Agent.within, Agent.cta?])
        · exact hna (by simp [VFx.segment, hctx, Agent.within])
        · exact hna (by simp [VFx.segment, hctx, Agent.within])
      rw [hb]
      exact DistState.sameLocal_setView_ne σ hne b
  reads_determine σ₁ σ₂ hag hsl := by
    obtain ⟨hr, hw, hrun⟩ := hF.determine ⟨{ template.frame with memory := σ₁ }, template.u64Cells⟩ σ₂ hag hsl
    refine ⟨hr, hw, fun σ₁' hσ₁' => ?_⟩
    simp only [VFx.segment] at hσ₁'
    cases h1 : F.run ⟨{ template.frame with memory := σ₁ }, template.u64Cells⟩ with
    | error _ => rw [h1] at hσ₁'; cases hσ₁'
    | ok vf' =>
      rw [h1] at hσ₁'
      simp only [Except.toOption, Option.map_some, Option.some.injEq] at hσ₁'
      subst hσ₁'
      obtain ⟨τ, hτ, hwa, hsl'⟩ := hrun vf' h1
      exact ⟨τ, by simp only [VFx.segment, hτ, Except.toOption, Option.map_some], hwa, hsl'⟩

/-- **`FootprintSound` for `programVerbatim` (arbitrary library).** -/
theorem programVerbatim_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String VerbatimCursor)
    (hs : ∀ p, pc = .ok p → TileLang.Expr.Scoped ctx.agent p.names)
    (hu : ∀ p, pc = .ok p → U64Scoped ctx.agent p.u64Cells) :
    ((programVerbatim ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programVerbatim]
  | ok p => exact (checkedEffectVerbatim_sound_lib hk ha p layout).segment _ (hs p rfl) (hu p rfl)

/-- **`AgentProgram.NextLocal` for `programVerbatim` (arbitrary library).** -/
theorem programVerbatim_nextLocal_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (programVerbatim ctx layout lib).NextLocal := by
  intro pc σ τ hag hsl
  cases pc with
  | error _ => rfl
  | ok p =>
    have heff := effectVerbatim_sound_lib hk ha p
    have hag₁ : DistState.AgreesOn ((effectVerbatim ctx p lib).reads (p.vframe σ)) σ τ :=
      fun q hq => hag q (by
        change q ∈ (checkedEffectVerbatim ctx p layout lib).reads (p.vframe σ)
        simp [checkedEffectVerbatim, VFx.seq, hq])
    obtain ⟨_, hwa, hrun⟩ := heff.determine (p.vframe σ) τ hag₁ hsl
    change ((effectVerbatim ctx p lib).run (p.vframe σ) >>= cutAfterVerbatim ctx p layout).toOption.getD .finish =
      ((effectVerbatim ctx p lib).run (p.vframe τ) >>= cutAfterVerbatim ctx p layout).toOption.getD .finish
    cases hf : (effectVerbatim ctx p lib).run (p.vframe σ) with
    | error _ =>
      have hno := vfx_no_run heff hag₁ hsl (fun vg h => by rw [hf] at h; cases h)
      cases hf2 : (effectVerbatim ctx p lib).run (p.vframe τ) with
      | error _ => rfl
      | ok vg => exact absurd hf2 (hno vg)
    | ok vf =>
      obtain ⟨υ, hυ, hwa', _⟩ := hrun vf hf
      have hυ' : (effectVerbatim ctx p lib).run (p.vframe τ) =
          .ok ⟨{ vf.frame with memory := υ }, vf.u64Cells⟩ := hυ
      rw [hυ']
      simp only [bind, Except.bind]
      have hag₂ : DistState.AgreesOn (cutAfterVerbatimReads p vf) vf.frame.memory υ := by
        intro q hq
        by_cases hqw : q ∈ (effectVerbatim ctx p lib).writes (p.vframe σ)
        · exact hwa' q hqw
        · have e1 := heff.frame (p.vframe σ) vf hf q hqw
          have hqw' : q ∉ (effectVerbatim ctx p lib).writes (p.vframe τ) := by
            change q ∉ (effectVerbatim ctx p lib).writes ⟨{ (p.vframe σ).frame with memory := τ }, (p.vframe σ).u64Cells⟩
            rw [hwa]; exact hqw
          have e2 := heff.frame (p.vframe τ) ⟨{ vf.frame with memory := υ }, vf.u64Cells⟩ hυ' q hqw'
          simp only at e1 e2
          rw [e1, e2]
          exact hag q (by
            change q ∈ (checkedEffectVerbatim ctx p layout lib).reads (p.vframe σ)
            simp [checkedEffectVerbatim, VFx.seq, VFx.cond, hf, hq])
      rw [(cutAfterVerbatim_congr_mem ctx p layout vf υ hag₂).2]

/-! ## 3. Symbolic verbatim prefix, `T.get_block`, and `T.fence_sys()` correspondence -/

/-- Exact verbatim `T.get_block` arguments from `References.P2PGetBlock.program` (containing
`src_pe = rank[0] ^ 1`). -/
def verbatimGetBlockArgs : List Argument :=
  [.keyword `src (.call `T.address_of
      [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
   .keyword `dst (.call `T.address_of
      [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
   .keyword `size (.ident `block_M),
   .keyword `src_pe (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))]

/-- Exact verbatim `T.get_block` statement. -/
def verbatimGetBlockStmt : Statement :=
  .invoke `T.get_block verbatimGetBlockArgs

/-- Exact start `VerbatimCursor` of `p2pVerbatimLaunch` for thread `(pe, bx, t)` before the
initial local prefix runs. -/
def verbatimStartCursor (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks) :
    VerbatimCursor where
  names :=
    [(`bx, .integer bx.val),
     (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`block_M, .integer block_M),
     (`threads, .integer threads),
     (MemCut.ranksName, .integer 2)]
  fixed := [`dst, `src, `bx, `block_M, `threads, MemCut.ranksName]
  floats := none
  todo :=
    [.assign (.variable SyncCut.threadsName) (.ident `threads),
     .assign (.variable `rank)
       (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
     .assign (.index `rank [.atIndex (.integer 0)]) (.integer pe.val),
     verbatimGetBlockStmt,
     promotedFenceSysStmt]
  signals := []
  pending := none
  terminal := none
  u64Cells := []

/-- Exact post-prefix `VerbatimCursor` of `p2pVerbatimLaunch` right at `T.get_block` for thread
`(pe, bx, t)`: binds `u64Cells = [(`rank, rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val)]` and keeps the
verbatim `verbatimGetBlockStmt` (`src_pe = rank[0] ^ 1`). -/
def verbatimPostPrefixCursor (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) : VerbatimCursor where
  names :=
    [(SyncCut.threadsName, .integer threads),
     (`bx, .integer bx.val),
     (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
     (`block_M, .integer block_M),
     (`threads, .integer threads),
     (MemCut.ranksName, .integer 2)]
  fixed := [`rank, `dst, `src, `bx, `block_M, `threads, MemCut.ranksName]
  floats := none
  todo := [verbatimGetBlockStmt, promotedFenceSysStmt]
  signals := []
  pending := none
  terminal := none
  u64Cells := [(`rank, rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val)]

private theorem verbatim_initialCursor_eq (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (σ : DistState)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : σ.numRanks = 2) :
    (p2pScaleArgs numBlocks block_M threads pe bx t).initialCursor σ verbatimLaunchBody [] none = .ok
      { names :=
          [(`bx, .integer bx.val),
           (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
           (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩)]
        fixed := [`dst, `src, `bx]
        floats := none
        todo :=
          [.assign (.variable SyncCut.threadsName) (.ident `threads),
           .assign (.variable `rank)
             (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
           .assign (.index `rank [.atIndex (.integer 0)]) (.integer pe.val),
           verbatimGetBlockStmt,
           promotedFenceSysStmt]
        signals := []
        pending := none
        terminal := none } := by
  have hvalid := p2pScaleArgs_valid numBlocks block_M threads pe bx t hnb hth
  have htf : (p2pScaleArgs numBlocks block_M threads pe bx t).toExecFrame σ none = .ok
      { memory := σ
        names :=
          [(`bx, .integer bx.val),
           (`dst, .region ⟨dstAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩),
           (`src, .region ⟨srcAddr pe 0, TileLang.Expr.denseAxes [numBlocks * block_M], .fp32, Bool.false⟩)]
        fixed := [`dst, `src, `bx]
        floats := none } := by
    unfold ScaleArgs.toExecFrame
    rw [hvalid]
    simp [p2pScaleArgs, hranks]
  unfold ScaleArgs.initialCursor
  rw [htf, verbatimLaunchBody_eq]
  rcases pe with ⟨r, hr⟩
  have hr01 : r = 0 ∨ r = 1 := by omega
  rcases hr01 with rfl | rfl <;> rfl'

/-- **Symbolic verbatim prefix execution**: starting from `p2pVerbatimLaunch`'s start cursor on
any state `σ` with `σ.numRanks = 2`, the initial local segment runs `#threads = threads`,
`rank = T.alloc_local([1], "uint64")`, and `rank[0] = pe.val` with:
- read footprint `∅`,
- write footprint `{rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val}`,
- post-prefix memory `writeLocalCell ⟨pe.val, [bx.val]⟩ (t.val / 32) t.val (rankLocalAddr ...) rfl (u64Cell pe.val) τ`,
  so `rank[0]` holds `u64Cell pe.val` (`MemCell.of .nat pe.val`) and every other cell is unchanged,
- and `restWithP2P = [verbatimGetBlockStmt, promotedFenceSysStmt]`. -/
theorem p2pVerbatimLaunch_start_prefix (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (w : CellWrites) (σ : DistState)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : σ.numRanks = 2) :
    let a := p2pScaleArgs numBlocks block_M threads pe bx t
    let L := p2pVerbatimLaunch numBlocks block_M threads w σ
    let v0 := verbatimStartCursor numBlocks block_M threads pe bx
    let vPost := verbatimPostPrefixCursor numBlocks block_M threads pe bx t
    let rAddr := rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val
    L.start a.threadAgent = some (.ok v0) ∧
    (∀ τ, (effectVerbatim a.worker v0).run (v0.vframe τ) =
      .ok (vPost.vframe (writeLocalCell ⟨pe.val, [bx.val]⟩ (t.val / 32) t.val rAddr rfl (u64Cell pe.val) τ))) ∧
    (∀ τ, (effectVerbatim a.worker v0).reads (v0.vframe τ) = ∅ ∧
      (effectVerbatim a.worker v0).writes (v0.vframe τ) = {rAddr}) ∧
    restWithP2P v0.toCursor = vPost.todo := by
  intro a L v0 vPost rAddr
  have hpe_lt : pe.val < 2 ^ 31 :=
    Nat.lt_trans (by have := pe.isLt; omega : pe.val < 31) (Nat.lt_pow_self (by omega : 1 < 2))
  have hpe_lt64 : pe.val < 2 ^ 64 :=
    Nat.lt_trans (by have := pe.isLt; omega : pe.val < 64) (Nat.lt_pow_self (by omega : 1 < 2))
  have hstart : L.start a.threadAgent = some (.ok v0) := by
    have hinit := verbatim_initialCursor_eq numBlocks block_M threads pe bx t σ hnb hth hranks
    have hat : p2pThreads numBlocks block_M threads a.threadAgent = some a := by
      rw [p2pScaleArgs_threadAgent]; exact p2pThreads_at numBlocks block_M threads pe bx t
    simp only [L, p2pVerbatimLaunch, boundLaunchVerbatim, hat, Option.map_some, ↓reduceIte]
    dsimp only [a]
    rw [hinit]
    rfl
  have hpref0 : localPrefixWithP2P v0.toCursor =
      .ok [.assign (.variable SyncCut.threadsName) (.ident `threads),
           .assign (.variable `rank)
             (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
           .assign (.index `rank [.atIndex (.integer 0)]) (.integer pe.val)] := rfl
  have hworker_thread : a.worker.thread = some (t.val / 32, t.val) := by
    simp [a, ScaleArgs.worker, p2pScaleArgs, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
      Scale.warpSize]
  have hworker_cta : a.worker.cta = ⟨pe.val, [bx.val]⟩ := rfl
  have hstep1 : ∀ τ,
      let vf1 : VerbatimFrame :=
        ⟨{ (v0.toCursor.frame τ) with names := (SyncCut.threadsName, .integer threads) :: v0.names }, []⟩
      (verbatimStmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).run (v0.vframe τ) =
        .ok vf1 ∧
      (verbatimStmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).reads (v0.vframe τ) = ∅ ∧
      (verbatimStmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).writes (v0.vframe τ) = ∅ := by
    intro τ vf1
    have hev : TileLang.Expr.eval (v0.toCursor.frame τ) (.ident `threads) = .ok (.integer threads) := by
      rw [TileLang.Expr.eval]; rfl
    refine ⟨?_, ?_, ?_⟩
    · change Except.map (fun f' => VerbatimFrame.mk f' [])
        (TileLang.Expr.step (v0.toCursor.frame τ) (.assign (.variable SyncCut.threadsName) (.ident `threads))) = _
      simp only [TileLang.Expr.step, hev, Except.map, bind, Except.bind]; rfl
    · simp [verbatimStmtFx, VFx.ofFx, stmtFx, stepFx, TileLang.Expr.stepReads, TileLang.Expr.evalReads]
    · simp [verbatimStmtFx, VFx.ofFx, stmtFx, stepFx, TileLang.Expr.stepWrites]
  have hstep2 : ∀ τ,
      let vf1 : VerbatimFrame :=
        ⟨{ (v0.toCursor.frame τ) with names := (SyncCut.threadsName, .integer threads) :: v0.names }, []⟩
      let vf2 : VerbatimFrame := vPost.vframe τ
      (verbatimStmtFx a.worker (.assign (.variable `rank)
          (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]))).run vf1 = .ok vf2 ∧
      (verbatimStmtFx a.worker (.assign (.variable `rank)
          (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]))).reads vf1 = ∅ ∧
      (verbatimStmtFx a.worker (.assign (.variable `rank)
          (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]))).writes vf1 = ∅ := by
    intro τ vf1 vf2
    refine ⟨?_, rfl, rfl⟩
    simp only [verbatimStmtFx, hworker_thread, hworker_cta]
    rfl
  have hstep3 : ∀ τ,
      let vf2 : VerbatimFrame := vPost.vframe τ
      let τ' := writeLocalCell ⟨pe.val, [bx.val]⟩ (t.val / 32) t.val rAddr rfl (u64Cell pe.val) τ
      (verbatimStmtFx a.worker (.assign (.index `rank [.atIndex (.integer 0)]) (.integer pe.val))).run vf2 =
        .ok (vPost.vframe τ') ∧
      (verbatimStmtFx a.worker (.assign (.index `rank [.atIndex (.integer 0)]) (.integer pe.val))).reads vf2 = ∅ ∧
      (verbatimStmtFx a.worker (.assign (.index `rank [.atIndex (.integer 0)]) (.integer pe.val))).writes vf2 = {rAddr} := by
    intro τ vf2 τ'
    have hbv : (BitVec.ofNat 64 pe.val).toNat = pe.val := by
      simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt hpe_lt64
    have hev : evalU64 vf2.u64Cells vf2.frame (.integer pe.val) = .ok (.i32 (Int.ofNat pe.val)) := by
      unfold evalU64; rw [if_pos hpe_lt]
    have hto : (U64Val.i32 (Int.ofNat pe.val)).toBitVec64 = .ok (BitVec.ofNat 64 pe.val) := by
      dsimp only [U64Val.toBitVec64]
      rw [if_pos hpe_lt64]
    refine ⟨?_, rfl, rfl⟩
    dsimp only [verbatimStmtFx]
    have hlk : vf2.u64Cells.lookup `rank = some rAddr := rfl
    have hrsp : rAddr.space = Space.local ⟨pe.val, [bx.val]⟩ t.val := rfl
    rw [hlk, hworker_thread]
    simp only [hworker_cta, hrsp, ↓reduceDIte, hev, hto, hbv, bind, Except.bind, pure, Except.pure]
    rfl
  have hpend0 : v0.pending = none := rfl
  refine ⟨hstart, fun τ => ?_, fun τ => ?_, rfl⟩
  · have h1 := (hstep1 τ).1
    have h2 := (hstep2 τ).1
    have h3 := (hstep3 τ).1
    unfold effectVerbatim
    rw [hpref0]
    simp only [hpend0, LocalWord.writeback, VFx.seq, VFx.ofFx, VFx.ok, verbatimStmtsFx, Fx.ok,
      bind, Except.bind, Except.map]
    rw [h1]
    dsimp only [Except.bind]
    rw [h2]
    dsimp only [Except.bind]
    rw [h3]
  · have h1 := hstep1 τ
    have h2 := hstep2 τ
    have h3 := hstep3 τ
    unfold effectVerbatim
    rw [hpref0]
    refine ⟨?_, ?_⟩
    · simp only [hpend0, LocalWord.writeback, VFx.seq, VFx.ofFx, VFx.ok, verbatimStmtsFx, Fx.ok,
        Except.map, h1.1, h1.2.1, h2.1, h2.2.1, h3.1, h3.2.1, Set.empty_union, Set.union_empty]
    · simp only [hpend0, LocalWord.writeback, VFx.seq, VFx.ofFx, VFx.ok, verbatimStmtsFx, Fx.ok,
        Except.map, h1.1, h1.2.2, h2.1, h2.2.2, h3.1, h3.2.2, Set.empty_union, Set.union_empty]

private theorem eval_ident_ok' (f : TileLang.Expr.Frame) (n : Name) (v : TileLang.Expr.Scalar)
    (h : f.names.lookup n = some v) :
    TileLang.Expr.eval f (.ident n) = .ok v := by
  rw [TileLang.Expr.eval]
  simp [h]; rfl

private theorem eval_mul_int_ok' (f : TileLang.Expr.Frame) (e1 e2 : Value) (i j : Int)
    (h1 : TileLang.Expr.eval f e1 = .ok (.integer i))
    (h2 : TileLang.Expr.eval f e2 = .ok (.integer j))
    (hlo : -(2 ^ 31 : Int) ≤ i * j) (hhi : i * j < 2 ^ 31) :
    TileLang.Expr.eval f (.binary .mul e1 e2) = .ok (.integer (i * j)) := by
  have hstep : TileLang.Expr.eval f (.binary .mul e1 e2) =
      if -(2 ^ 31 : Int) ≤ i * j && i * j < 2 ^ 31 then .ok (.integer (i * j))
      else .error "signed int32 overflow" := by
    rw [TileLang.Expr.eval]
    · rw [h1, h2]; with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hstep]
  simp only [hlo, hhi, decide_true, Bool.and_self, ↓reduceIte]

private theorem eval_mul_nat_ok' (f : TileLang.Expr.Frame) (e1 e2 : Value) (a b : Nat)
    (h1 : TileLang.Expr.eval f e1 = .ok (.integer (Int.ofNat a)))
    (h2 : TileLang.Expr.eval f e2 = .ok (.integer (Int.ofNat b)))
    (hab : a * b < 2 ^ 31) :
    TileLang.Expr.eval f (.binary .mul e1 e2) = .ok (.integer (Int.ofNat (a * b))) := by
  have hnat : Int.ofNat (a * b) = Int.ofNat a * Int.ofNat b := by
    simp only [Int.ofNat_eq_natCast, Int.natCast_mul]
  rw [hnat]
  apply eval_mul_int_ok' f e1 e2 (Int.ofNat a) (Int.ofNat b) h1 h2
  · rw [← hnat]; simp only [Int.ofNat_eq_natCast]; omega
  · rw [← hnat]; simp only [Int.ofNat_eq_natCast]; omega

private theorem subscripts_singleton_ok' (f : TileLang.Expr.Frame) (e : Value) (i : Int)
    (h : TileLang.Expr.eval f e = .ok (.integer i)) :
    TileLang.Expr.subscripts f [.atIndex e] = .ok [.point i] := by
  have hnil : TileLang.Expr.subscripts f [] = .ok [] := by rw [TileLang.Expr.subscripts]; rfl
  rw [TileLang.Expr.subscripts]
  simp only [h, hnil, bind, Except.bind, pure, Except.pure]; rfl

private theorem range_addrOf_1d' (f : TileLang.Expr.Frame) (buf : Name) (idxExpr : Value)
    (sp : Space) (reg : VeriTile.Triton.RegionName) (total idx len : Nat)
    (hnames : (Params.indicesNames [.atIndex idxExpr]).isEmpty = Bool.true)
    (hlk : f.names.lookup buf =
      some (.region ⟨⟨sp, reg, 0⟩, TileLang.Expr.denseAxes [total], .fp32, Bool.false⟩))
    (hsub : TileLang.Expr.subscripts f [.atIndex idxExpr] = .ok [.point (Int.ofNat idx)])
    (hle : idx + len ≤ total) :
    PutCut.range f (.call `T.address_of [.pos (.index buf [.atIndex idxExpr])]) len =
      .ok ⟨⟨sp, reg, idx⟩, [{ extent := len, stride := 1 }], .fp32, Bool.false⟩ := by
  unfold PutCut.range
  simp only [hnames, bind, Except.bind, hlk]
  rw [hsub]
  simp only [List.isEmpty, Bool.not_false, Bool.and_true, ↓reduceIte, pure, Except.pure,
    List.getLast?, List.getLast_singleton, List.dropLast, List.nil_append]
  have hsel : (⟨⟨sp, reg, 0⟩, TileLang.Expr.denseAxes [total], .fp32, Bool.false⟩ : TileLang.Expr.Region).select
      [.range (some (Int.ofNat idx)) (some (Int.ofNat idx + ↑len))] =
      .ok ⟨⟨sp, reg, idx⟩, [{ extent := len, stride := 1 }], .fp32, Bool.false⟩ := by
    have hle' : (idx : Int) + (len : Int) ≤ (total : Int) := by omega
    unfold TileLang.Expr.Region.select
    simp [TileLang.Expr.denseAxes, hle']; rfl
  rw [hsel]; simp

private theorem indicesNames_bx_mul_blockM' :
    (Params.indicesNames [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))]).isEmpty = Bool.true := by
  rw [Params.indicesNames, Params.indicesNames, Params.valueNames, Params.valueNames, Params.valueNames]
  rfl

private theorem valueNames_rank0_xor_1 :
    (Params.valueNames (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))).isEmpty = Bool.false := by
  decide

/-- Under the single-write invariant `σ.cell (rankLocalAddr cta t) = u64Cell pe.val`, `peArgU64`
on verbatim `rank[0] ^ 1` evaluates to the exact peer rank `Int.ofNat (peer pe).val`. -/
theorem verbatimPostPrefix_peArgU64_ok (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (σ : DistState)
    (hrank : σ.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
    (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).putDone.peArgU64 σ
        (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))) =
      .ok (some (Int.ofNat (peer pe).val)) := by
  have hpe_lt : pe.val < 2 ^ 31 := by have := pe.isLt; omega
  have hpe_lt64 : pe.val < 2 ^ 64 := by have := pe.isLt; omega
  have hread : readU64Cell σ (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = .ok pe.val :=
    readU64Cell_u64Cell σ _ pe.val hpe_lt64 hrank
  have hxor := (u64_xor_eq_int32_xor_of_lt hpe_lt (by decide : 1 < 2 ^ 31)).1
  have hpeer : pe.val ^^^ 1 = (peer pe).val := by
    fin_cases pe <;> decide
  dsimp only [VerbatimCursor.peArgU64]
  rw [valueNames_rank0_xor_1]
  simp only [Bool.false_eq_true, ↓reduceIte, evalU64, VerbatimCursor.putDone, verbatimPostPrefixCursor,
    Cursor.frame, List.lookup, beq_self_eq_true, hread, bind, Except.bind, pure, Except.pure,
    U64Val.toBitVec64, U64Val.toInt]
  simp [hxor, hpeer]

private theorem getBlockPlanVerbatim_verbatimArgs (q : VerbatimCursor) (σ : DistState) (a : Agent) :
    getBlockPlanVerbatim q σ a verbatimGetBlockArgs = (do
      let n ← q.toCursor.getBlockSize (some (.ident `block_M))
      unless 0 < n do throw "get_block size must be positive"
      let s ← PutCut.range (q.toCursor.frame (.single default))
        (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n
      let d ← PutCut.range (q.toCursor.frame (.single default))
        (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n
      unless decide (s.dtype = d.dtype) && s.int64 == d.int64 do
        throw "get_block source and destination dtypes differ"
      let some c := PutVec.chunk s.dtype s.int64 | throw "unsupported get_block dtype"
      let pe' ← q.peArgU64 σ (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1)))
      if pe' == some (-1) && !Bool.false then throw "non-literal peer -1"
      let s0 ← MemCut.peer a q.names s.base pe'
      let d0 ← MemCut.peer a q.names d.base none
      unless s0.offset % c = 0 && d0.offset % c = 0 do throw "get_block range is not 16-byte aligned"
      unless PutCut.disjoint s0 d0 n do throw "get_block ranges are not disjoint"
      return (({ src := s0, dst := d0, size := n } : PutCut.Plan), c)) := by
  have hsig : TileSignature.binds ⟨[`src, `dst, `size, `src_pe], 3, 4⟩ verbatimGetBlockArgs = Bool.true := by
    decide
  have hk0 : kwOrPosArg? verbatimGetBlockArgs `src 0 =
      some (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) := rfl
  have hk1 : kwOrPosArg? verbatimGetBlockArgs `dst 1 =
      some (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) := rfl
  have hk2 : kwOrPosArg? verbatimGetBlockArgs `size 2 = some (.ident `block_M) := rfl
  have hk3 : kwOrPosArg? verbatimGetBlockArgs `src_pe 3 =
      some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1)) := rfl
  unfold getBlockPlanVerbatim
  simp only [hsig, ↓reduceIte, hk0, hk1, hk2, hk3]
  rfl

private theorem getBlockPlanVerbatim_of (q : VerbatimCursor) (σ : DistState) (a : Agent)
    (n : Nat) (s d : TileLang.Expr.Region) (pe' : Option Int) (s0 d0 : Addr)
    (hsz : q.toCursor.getBlockSize (some (.ident `block_M)) = .ok n)
    (hn : 0 < n)
    (hs : PutCut.range (q.toCursor.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n = .ok s)
    (hd : PutCut.range (q.toCursor.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) n = .ok d)
    (hdt : s.dtype = .fp32) (hdt' : d.dtype = .fp32)
    (hi64 : s.int64 = Bool.false) (hi64' : d.int64 = Bool.false)
    (hpe : q.peArgU64 σ (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))) = .ok pe')
    (hneNeg1 : (pe' == some (-1 : Int)) = Bool.false)
    (hs0 : MemCut.peer a q.names s.base pe' = .ok s0)
    (hd0 : MemCut.peer a q.names d.base none = .ok d0)
    (hmodS : s0.offset % 4 = 0) (hmodD : d0.offset % 4 = 0)
    (hdisj : PutCut.disjoint s0 d0 n = Bool.true) :
    getBlockPlanVerbatim q σ a verbatimGetBlockArgs = .ok (⟨s0, d0, n⟩, 4) := by
  rw [getBlockPlanVerbatim_verbatimArgs]
  simp only [hsz, hn, ↓reduceIte, bind, Except.bind, pure, Except.pure, hs, hd,
    hdt, hdt', hi64, hi64', PutVec.chunk, hpe, hneNeg1, Bool.false_and, Bool.false_eq_true,
    hs0, hd0, hmodS, hmodD, hdisj, beq_self_eq_true, decide_true, Bool.and_self]

/-- **Verbatim vs promoted `T.get_block` plan equality**: under the single-write invariant
`σ.cell (rankLocalAddr cta t) = u64Cell pe.val`, verbatim `getBlockPlanVerbatim` on
`verbatimGetBlockArgs` (`src_pe = rank[0] ^ 1`) produces the **exact same** `(Plan, 4)` as
promoted `Cursor.getBlockPlan` on `promotedGetBlockArgs` (`src_pe = rank ^ 1`). -/
theorem verbatim_getBlockPlan_eq_promoted (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (σ : DistState)
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2 ^ 31)
    (hrank : σ.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
    let vq := verbatimPostPrefixCursor numBlocks block_M threads pe bx t
    let pq := postPrefixCursor numBlocks block_M threads pe bx
    let a := p2pThreadAgent pe bx.val t.val
    let P : PutCut.Plan :=
      { src := srcAddr (peer pe) (blockIndex block_M bx.val 0)
        dst := dstAddr pe (blockIndex block_M bx.val 0)
        size := block_M }
    getBlockPlanVerbatim vq.putDone σ a verbatimGetBlockArgs = .ok (P, 4) ∧
    getBlockPlanVerbatim vq.putDone σ a verbatimGetBlockArgs =
      pq.putDone.getBlockPlan a promotedGetBlockArgs := by
  intro vq pq a P
  have hprom := postPrefix_getBlockPlan numBlocks block_M threads pe bx t hb halign hlim
  have hbx_mul_lt : bx.val * block_M < 2 ^ 31 := by
    have h1 : bx.val * block_M ≤ numBlocks * block_M :=
      Nat.mul_le_mul_right block_M (Nat.le_of_lt bx.isLt)
    omega
  have hbx_add_le : bx.val * block_M + block_M ≤ numBlocks * block_M := by
    have h1 : (bx.val + 1) * block_M ≤ numBlocks * block_M :=
      Nat.mul_le_mul_right block_M bx.isLt
    simpa [Nat.add_mul, Nat.one_mul] using h1
  have hmod : (bx.val * block_M) % 4 = 0 := by
    rw [Nat.mul_mod, halign, Nat.mul_zero, Nat.zero_mod]
  have hpeer_ne : (peer pe).val ≠ pe.val := by fin_cases pe <;> decide
  have hsub : TileLang.Expr.subscripts (vq.putDone.toCursor.frame (.single default))
      [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))] =
      .ok [.point (Int.ofNat (bx.val * block_M))] :=
    subscripts_singleton_ok' _ _ _
      (eval_mul_nat_ok' _ _ _ bx.val block_M
        (eval_ident_ok' _ `bx _ rfl)
        (eval_ident_ok' _ `block_M _ rfl)
        hbx_mul_lt)
  have hrangeSrc : PutCut.range (vq.putDone.toCursor.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M =
      .ok ⟨srcAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩ :=
    range_addrOf_1d' _ `src _ (.global pe.val) ⟨"src"⟩ (numBlocks * block_M) (bx.val * block_M) block_M
      indicesNames_bx_mul_blockM' rfl hsub hbx_add_le
  have hrangeDst : PutCut.range (vq.putDone.toCursor.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])])
      block_M =
      .ok ⟨dstAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩ :=
    range_addrOf_1d' _ `dst _ (.global pe.val) ⟨"dst"⟩ (numBlocks * block_M) (bx.val * block_M) block_M
      indicesNames_bx_mul_blockM' rfl hsub hbx_add_le
  have hpeArg := verbatimPostPrefix_peArgU64_ok numBlocks block_M threads pe bx t σ hrank
  have hsz : vq.putDone.toCursor.getBlockSize (some (.ident `block_M)) = .ok block_M := by
    unfold Cursor.getBlockSize
    have hmem : `block_M ∈ vq.putDone.fixed := by
      simp [vq, VerbatimCursor.putDone, Cursor.putDone, verbatimPostPrefixCursor]
    have hlk : vq.putDone.names.lookup `block_M = some (.integer (Int.ofNat block_M)) := rfl
    simp [hmem, hlk]
  have hpeerSrc : MemCut.peer a vq.putDone.names (srcAddr pe (bx.val * block_M))
      (some (Int.ofNat (peer pe).val)) = .ok (srcAddr (peer pe) (bx.val * block_M)) := by
    have hlkR : vq.putDone.names.lookup MemCut.ranksName = some (.integer 2) := rfl
    rcases pe with ⟨r, hr⟩
    have hr01 : r = 0 ∨ r = 1 := by omega
    rcases hr01 with rfl | rfl <;>
      simp [MemCut.peer, MemCut.ranksOf, hlkR, srcAddr, peer, a, p2pThreadAgent, Agent.rankOf,
        bind, Except.bind, pure, Except.pure]
  have hpeerDst : MemCut.peer a vq.putDone.names (dstAddr pe (bx.val * block_M)) none =
      .ok (dstAddr pe (bx.val * block_M)) := by
    simp [MemCut.peer, dstAddr, a, p2pThreadAgent, Agent.rankOf]
  have hdisj : PutCut.disjoint (srcAddr (peer pe) (bx.val * block_M))
      (dstAddr pe (bx.val * block_M)) block_M = Bool.true := by
    simp [PutCut.disjoint, srcAddr, dstAddr, hpeer_ne]
  have hneNeg1 : (some (Int.ofNat (peer pe).val) == some (-1 : Int)) = Bool.false := by
    fin_cases pe <;> decide
  have hres0 := getBlockPlanVerbatim_of vq.putDone σ a block_M
    ⟨srcAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩
    ⟨dstAddr pe (bx.val * block_M), [{ extent := block_M, stride := 1 }], .fp32, Bool.false⟩
    (some (Int.ofNat (peer pe).val))
    (srcAddr (peer pe) (bx.val * block_M))
    (dstAddr pe (bx.val * block_M))
    hsz hb hrangeSrc hrangeDst rfl rfl rfl rfl hpeArg hneNeg1 hpeerSrc hpeerDst
    hmod hmod hdisj
  have hres : getBlockPlanVerbatim vq.putDone σ a verbatimGetBlockArgs = .ok (P, 4) := by
    simpa [P, blockIndex, Nat.add_zero] using hres0
  exact ⟨hres, hres.trans hprom.symm⟩

/-! ## 4. Full two-way lockstep S4 `Dist.Run` bisimulation (`p2pVerbatimLaunch` ↔ `p2pGenLaunch`) -/

/-- Record of an issued S4 communication event `(program, emission)`, preserving both the issuing
program agent and the full `Emission = ⟨actor, event, data : AccessValue⟩`. -/
def issuedRec? : Occurrence → Option (Agent × Emission)
  | .issued prog em => some (prog, em)
  | _ => none

/-- Non-local / non-`rankLocalAddr` cell predicate: holds for every `.global`, `.shared`,
`.fragment`, `.barrier`, `.tmem` address and every `.local` address other than `rankLocalAddr c t`. -/
def NotRankLocal (p : Addr) : Prop :=
  ∀ c t, p ≠ rankLocalAddr c t

theorem global_notRankLocal (r : Rank) (reg : VeriTile.Triton.RegionName) (off : Nat) :
    NotRankLocal ⟨.global r, reg, off⟩ :=
  fun c t h => localU64Addr_ne_global c t `rank r reg off h.symm

theorem shared_notRankLocal (c' : Cta) (reg : VeriTile.Triton.RegionName) (off : Nat) :
    NotRankLocal ⟨.shared c', reg, off⟩ :=
  fun c t h => localU64Addr_ne_shared c c' t `rank reg off h.symm

/-- Canonical cursor builders at each phase of a participant `(pe, bx, t)`. -/
def vCursorAt (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks)
    (t : Fin threads) (k : Nat) (val : Option TileLang.Expr.Scalar) : VerbatimCursor :=
  let v0 := verbatimPostPrefixCursor numBlocks block_M threads pe bx t
  { toCursor := { v0.toCursor with names := PutCut.bind k val (PutCut.clear v0.names) }
    u64Cells := v0.u64Cells }

def pCursorAt (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks)
    (k : Nat) (val : Option TileLang.Expr.Scalar) : Cursor :=
  let p0 := postPrefixCursor numBlocks block_M threads pe bx
  { p0 with names := PutCut.bind k val (PutCut.clear p0.names) }

def vCursorFence (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks)
    (t : Fin threads) : VerbatimCursor :=
  let v0 := verbatimPostPrefixCursor numBlocks block_M threads pe bx t
  { toCursor := { v0.toCursor with names := PutCut.clear v0.names, todo := [promotedFenceSysStmt] }
    u64Cells := v0.u64Cells }

def pCursorFence (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks) : Cursor :=
  let p0 := postPrefixCursor numBlocks block_M threads pe bx
  { p0 with names := PutCut.clear p0.names, todo := [promotedFenceSysStmt] }

def vCursorDone (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks)
    (t : Fin threads) : VerbatimCursor :=
  let v0 := verbatimPostPrefixCursor numBlocks block_M threads pe bx t
  { toCursor := { v0.toCursor with names := PutCut.clear v0.names, todo := [] }
    u64Cells := v0.u64Cells }

def pCursorDone (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks) : Cursor :=
  let p0 := postPrefixCursor numBlocks block_M threads pe bx
  { p0 with names := PutCut.clear p0.names, todo := [] }

/-- Per-thread lockstep state correspondence between `p2pVerbatimLaunch` and `p2pGenLaunch`.
Every post-prefix phase additionally enforces the **single-write invariant**
`memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val`. -/
inductive ThreadPhase (numBlocks block_M threads : Nat) (pe : Fin 2) (bx : Fin numBlocks)
    (t : Fin threads) (memV : DistState) :
    Option (Dist.Cursor (Except String VerbatimCursor)) →
    Option (Dist.Cursor (Except String Cursor)) → Prop where
  | start :
      ThreadPhase numBlocks block_M threads pe bx t memV
        (some (.ready (.ok (verbatimStartCursor numBlocks block_M threads pe bx))))
        (some (.ready (.ok (startCursor numBlocks block_M threads pe bx))))
  | readyGetBlock (k : Nat) (val : Option TileLang.Expr.Scalar)
      (hrank : memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
      ThreadPhase numBlocks block_M threads pe bx t memV
        (some (.ready (.ok (vCursorAt numBlocks block_M threads pe bx t k val))))
        (some (.ready (.ok (pCursorAt numBlocks block_M threads pe bx k val))))
  | waitingLoad (j off : Nat)
      (hrank : memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val)
      (hoff : (GetBlockCut.elems threads 4 block_M t.val)[j]? = some off) :
      ThreadPhase numBlocks block_M threads pe bx t memV
        (some (.waiting
          ⟨p2pThreadAgent pe bx.val t.val,
            .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain, .noValue⟩
          []
          (PutCut.loadResult fun mv => vCursorAt numBlocks block_M threads pe bx t (2 * j + 1) mv)))
        (some (.waiting
          ⟨p2pThreadAgent pe bx.val t.val,
            .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain, .noValue⟩
          []
          (PutCut.loadResult fun mv => pCursorAt numBlocks block_M threads pe bx (2 * j + 1) mv)))
  | waitingStore (j off : Nat) (cell : MemCell)
      (hrank : memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val)
      (hoff : (GetBlockCut.elems threads 4 block_M t.val)[j]? = some off) :
      ThreadPhase numBlocks block_M threads pe bx t memV
        (some (.waiting
          ⟨p2pThreadAgent pe bx.val t.val,
            .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain, .store cell⟩
          []
          fun _ => .ok (if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
            vCursorAt numBlocks block_M threads pe bx t (2 * j + 2) none
          else vCursorFence numBlocks block_M threads pe bx t)))
        (some (.waiting
          ⟨p2pThreadAgent pe bx.val t.val,
            .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain, .store cell⟩
          []
          fun _ => .ok (if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
            pCursorAt numBlocks block_M threads pe bx (2 * j + 2) none
          else pCursorFence numBlocks block_M threads pe bx)))
  | readyFence
      (hrank : memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
      ThreadPhase numBlocks block_M threads pe bx t memV
        (some (.ready (.ok (vCursorFence numBlocks block_M threads pe bx t))))
        (some (.ready (.ok (pCursorFence numBlocks block_M threads pe bx))))
  | waitingFence
      (hrank : memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
      ThreadPhase numBlocks block_M threads pe bx t memV
        (some (.waiting ⟨p2pThreadAgent pe bx.val t.val, .fence .plain, .noValue⟩ []
          fun _ => .ok (vCursorDone numBlocks block_M threads pe bx t)))
        (some (.waiting ⟨p2pThreadAgent pe bx.val t.val, .fence .plain, .noValue⟩ []
          fun _ => .ok (pCursorDone numBlocks block_M threads pe bx)))
  | readyDone
      (hrank : memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
      ThreadPhase numBlocks block_M threads pe bx t memV
        (some (.ready (.ok (vCursorDone numBlocks block_M threads pe bx t))))
        (some (.ready (.ok (pCursorDone numBlocks block_M threads pe bx))))
  | finished
      (hrank : memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
      ThreadPhase numBlocks block_M threads pe bx t memV none none
  | blocked (eV eP : String)
      (hrank : memV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
      ThreadPhase numBlocks block_M threads pe bx t memV
        (some (.ready (.error eV)))
        (some (.ready (.error eP)))

/-- Index-wise history correspondence between `p2pVerbatimLaunch` and `p2pGenLaunch`:
- Every `.issued` occurrence is byte-for-byte identical `(prog, em)` (and never an `.initiate`),
- Every `.segment` occurrence belongs to the same thread `a`, has `∅, ∅` in `sP`, and touches at
  most `a`'s own `rankLocalAddr` in `sV`. -/
def OccRel (occV occP : Occurrence) : Prop :=
  (∃ (pe : Fin 2) (bx t : Nat) (rV wV : Set Addr),
    let a := p2pThreadAgent pe bx t
    occV = .segment a rV wV ∧ occP = .segment a ∅ ∅ ∧
    (∀ q ∈ rV ∪ wV, q = rankLocalAddr ⟨pe.val, [bx]⟩ t)) ∨
  (∃ (a : Agent) (em : Emission),
    occV = .issued a em ∧ occP = .issued a em ∧
    (∀ tr, em.event ≠ .initiate tr) ∧
    (∀ k p m, (k, p, m) ∈ em.event.accesses → NotRankLocal p) ∧
    em.event.bump? = none ∧
    (∀ c m, em.event.releaseOf? = some (c, m) → ∃ q, c = .word q ∧ NotRankLocal q))

/-- Pointwise history relation `List.Forall₂ OccRel`. -/
abbrev HistoryRel (hV hP : History) : Prop := List.Forall₂ OccRel hV hP

/-- Full S4 configuration bisimulation relation between `p2pVerbatimLaunch` and `p2pGenLaunch`. -/
structure ConfigRel (numBlocks block_M threads : Nat)
    (sV : Config (Except String VerbatimCursor))
    (sP : Config (Except String Cursor)) : Prop where
  pendingV : sV.pending = []
  pendingP : sP.pending = []
  hist : HistoryRel sV.history sP.history
  mem_nonlocal : ∀ p, NotRankLocal p → sV.mem.cell p = sP.mem.cell p
  thread_phase : ∀ (pe : Fin 2) (bx : Fin numBlocks) (t : Fin threads),
    ThreadPhase numBlocks block_M threads pe bx t sV.mem
      (sV.pc (p2pThreadAgent pe bx.val t.val))
      (sP.pc (p2pThreadAgent pe bx.val t.val))
  other_none : ∀ a, p2pThreads numBlocks block_M threads a = none →
    sV.pc a = none ∧ sP.pc a = none

/-! ### Derived observable properties of `HistoryRel` and `ConfigRel` -/

theorem historyRel_trace {hV hP : History} (h : HistoryRel hV hP) :
    hV.filterMap Occurrence.event? = hP.filterMap Occurrence.event? := by
  induction h with
  | nil => rfl
  | cons ho _ ih =>
    rcases ho with ⟨_, _, _, _, _, rfl, rfl, _⟩ | ⟨_, _, rfl, rfl, _, _⟩
    · simpa [Occurrence.event?] using ih
    · simpa [Occurrence.event?] using ih

theorem historyRel_issuedRec {hV hP : History} (h : HistoryRel hV hP) :
    hV.filterMap issuedRec? = hP.filterMap issuedRec? := by
  induction h with
  | nil => rfl
  | cons ho _ ih =>
    rcases ho with ⟨_, _, _, _, _, rfl, rfl, _⟩ | ⟨_, _, rfl, rfl, _, _⟩
    · simpa [issuedRec?] using ih
    · simpa [issuedRec?] using ih

theorem historyRel_no_initiate_V {hV hP : History} (h : HistoryRel hV hP) :
    ∀ occ ∈ hV, ∀ a tr, occ.event? ≠ some (a, .initiate tr) := by
  induction h with
  | nil => intro _ hm; cases hm
  | cons ho _ ih =>
    intro occ hm a tr hev
    simp only [List.mem_cons] at hm
    rcases hm with rfl | hm
    · rcases ho with ⟨_, _, _, _, _, rfl, _, _⟩ | ⟨_, _, rfl, _, hni, _⟩
      · simp [Occurrence.event?] at hev
      · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
        exact hni tr hev.2
    · exact ih occ hm a tr hev

theorem historyRel_not_inFlight_V {hV hP : History} (h : HistoryRel hV hP) (p : Addr) :
    ¬ InFlight (hV.filterMap Occurrence.event?) p := by
  intro ⟨tr, _, hpos⟩
  have hzero : Transfer.pending tr (hV.filterMap Occurrence.event?) = 0 := by
    unfold Transfer.pending
    have hcnt : (hV.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
      rw [List.countP_eq_zero]
      intro x hx
      obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hx
      simp only [decide_eq_true_eq]
      intro heq
      have : occ.event? = some (x.1, .initiate tr) := by rw [hev, ← heq]
      exact historyRel_no_initiate_V h occ hocc x.1 tr this
    rw [hcnt]; exact Nat.zero_sub _
  omega

private theorem historyRel_getElem? {hV hP : History} (h : HistoryRel hV hP) (i : Nat) :
    (hV[i]? = none ∧ hP[i]? = none) ∨
    (∃ xV xP, hV[i]? = some xV ∧ hP[i]? = some xP ∧ OccRel xV xP) := by
  induction h generalizing i with
  | nil => left; simp
  | cons ho _ ih =>
    cases i with
    | zero => right; exact ⟨_, _, rfl, rfl, ho⟩
    | succ k => exact ih k

private theorem occRel_program? {xV xP : Occurrence} (h : OccRel xV xP) :
    xV.program? = xP.program? := by
  rcases h with ⟨_, _, _, _, _, rfl, rfl, _⟩ | ⟨_, _, rfl, rfl, _, _⟩ <;> rfl

private theorem occRel_event? {xV xP : Occurrence} (h : OccRel xV xP) :
    xV.event? = xP.event? := by
  rcases h with ⟨_, _, _, _, _, rfl, rfl, _⟩ | ⟨_, _, rfl, rfl, _, _⟩ <;> rfl

private theorem occRel_owner {xV xP : Occurrence} (h : OccRel xV xP) :
    xV.owner = xP.owner := by
  rcases h with ⟨_, _, _, _, _, rfl, rfl, _⟩ | ⟨_, _, rfl, rfl, _, _⟩ <;> rfl

private theorem occRel_not_delivered {xV xP : Occurrence} (h : OccRel xV xP) :
    (∀ a t s, xV ≠ .delivered a t s) ∧ (∀ a t s, xP ≠ .delivered a t s) := by
  rcases h with ⟨_, _, _, _, _, rfl, rfl, _⟩ | ⟨_, _, rfl, rfl, _, _⟩ <;>
    exact ⟨(fun _ _ _ hc => by cases hc), (fun _ _ _ hc => by cases hc)⟩

private theorem occRel_access_of_notRankLocal {xV xP : Occurrence} (h : OccRel xV xP)
    {p : Addr} (hp : NotRankLocal p) (k : AccessKind) (m : Dist.Mode) :
    xV.access p k m ↔ xP.access p k m := by
  rcases h with ⟨pe, bx, t, rV, wV, rfl, rfl, hsub⟩ | ⟨a, em, rfl, rfl, _, _⟩
  · cases k <;> cases m <;> simp only [Occurrence.access, Set.mem_empty_iff_false, iff_false]
    · intro hr; exact hp ⟨pe.val, [bx]⟩ t (hsub p (Or.inl hr))
    · intro hw; exact hp ⟨pe.val, [bx]⟩ t (hsub p (Or.inr hw))
  · exact Iff.rfl

private theorem occRel_access_rankLocal_owner {xV xP : Occurrence} (h : OccRel xV xP)
    {c : Cta} {t : Nat} {k : AccessKind} {m : Dist.Mode}
    (hacc : xV.access (rankLocalAddr c t) k m) :
    ∃ pe : Fin 2, ∃ bx : Nat, c = ⟨pe.val, [bx]⟩ ∧ xV.program? = some (p2pThreadAgent pe bx t) := by
  rcases h with ⟨pe, bx, t', rV, wV, rfl, rfl, hsub⟩ | ⟨a, em, rfl, rfl, _, hnl, _⟩
  · have hmem : rankLocalAddr c t ∈ rV ∪ wV := by
      cases k <;> cases m <;> simp [Occurrence.access] at hacc
      · exact Or.inl hacc
      · exact Or.inr hacc
    have heq := hsub _ hmem
    obtain ⟨hc, ht⟩ := rankLocalAddr_inj heq
    subst ht
    exact ⟨pe, bx, hc, rfl⟩
  · simp only [Occurrence.access] at hacc
    exact absurd rfl (hnl k _ m hacc c t)

private theorem occRel_no_bump {xV xP : Occurrence} (h : OccRel xV xP) :
    (∀ ae, xV.event? = some ae → ae.2.bump? = none) ∧
    (∀ ae, xP.event? = some ae → ae.2.bump? = none) := by
  rcases h with ⟨_, _, _, _, _, rfl, rfl, _⟩ | ⟨_, _, rfl, rfl, _, _, hnb, _⟩
  · exact ⟨(fun _ hc => by cases hc), (fun _ hc => by cases hc)⟩
  · constructor <;> (intro ae h; simp only [Occurrence.event?, Option.some.injEq] at h; rw [← h]; exact hnb)

private theorem occRel_release_word_nonlocal {xV xP : Occurrence} (h : OccRel xV xP) :
    (∀ ae c m, xV.event? = some ae → ae.2.releaseOf? = some (c, m) → ∃ q, c = .word q ∧ NotRankLocal q) ∧
    (∀ ae c m, xP.event? = some ae → ae.2.releaseOf? = some (c, m) → ∃ q, c = .word q ∧ NotRankLocal q) := by
  rcases h with ⟨_, _, _, _, _, rfl, rfl, _⟩ | ⟨_, _, rfl, rfl, _, _, _, hrel⟩
  · exact ⟨(fun _ _ _ hc => by cases hc), (fun _ _ _ hc => by cases hc)⟩
  · constructor <;> (intro ae c m h; simp only [Occurrence.event?, Option.some.injEq] at h; rw [← h]; exact hrel c m)

private theorem occRel_extendsRelease_word {xV xP : Occurrence} (h : OccRel xV xP)
    {q : Addr} (hq : NotRankLocal q) :
    xV.extendsRelease (.word q) ↔ xP.extendsRelease (.word q) := by
  simp only [Occurrence.extendsRelease]
  constructor
  · intro hx k m hacc hw
    exact hx k m ((occRel_access_of_notRankLocal h hq k m).mpr hacc) hw
  · intro hx k m hacc hw
    exact hx k m ((occRel_access_of_notRankLocal h hq k m).mp hacc) hw

private theorem historyRel_directHB_iff {P Q : Type} {lV : Dist.Launch P} {lP : Dist.Launch Q}
    (hreach : lV.reach = lP.reach) (_hroster : lV.roster = lP.roster)
    (_habs : lV.abstractInitial = lP.abstractInitial)
    {hV hP : History} (hrel : HistoryRel hV hP) (p : Addr) (i j : Nat) :
    DirectHB lV hV p i j ↔ DirectHB lP hP p i j := by
  have hstep : ∀ {P1 P2 : Type} (l1 : Dist.Launch P1) (l2 : Dist.Launch P2)
      (h1 : History) (h2 : History),
      l1.reach = l2.reach →
      (∀ (u : Nat), (h1[u]? = none ∧ h2[u]? = none) ∨
        ∃ (x1 x2 : Occurrence), h1[u]? = some x1 ∧ h2[u]? = some x2 ∧
          x1.program? = x2.program? ∧ x1.event? = x2.event? ∧
          (∀ a t s, x1 ≠ Occurrence.delivered a t s) ∧
          (∀ ae, x1.event? = some ae → ae.2.bump? = none) ∧
          (∀ ae c m, x1.event? = some ae → ae.2.releaseOf? = some (c, m) → ∃ q, c = .word q ∧ NotRankLocal q) ∧
          (∀ q, NotRankLocal q → (x1.extendsRelease (.word q) → x2.extendsRelease (.word q)))) →
      DirectHB l1 h1 p i j → DirectHB l2 h2 p i j := by
    intro P1 P2 l1 l2 h1 h2 hrch hidx hdhb
    obtain ⟨x1, y1, hx1, hy1, hlt, hcase⟩ := hdhb
    rcases hidx i with ⟨h1n, _⟩ | ⟨x1', x2, hx1', hx2, hpx, hex, hnd1, hnb1, hrel1, _⟩
    · rw [hx1] at h1n; cases h1n
    rcases hidx j with ⟨h1n, _⟩ | ⟨y1', y2, hy1', hy2, hpy, hey, hnd2, _, _, _⟩
    · rw [hy1] at h1n; cases h1n
    have := Option.some.inj (hx1.symm.trans hx1'); subst this
    have := Option.some.inj (hy1.symm.trans hy1'); subst this
    refine ⟨x2, y2, hx2, hy2, hlt, ?_⟩
    rcases hcase with
      ⟨a, hpx1, hpy1⟩ | hround | ⟨a, tr, _, hd1⟩ |
      ⟨a, b, c, m, hex1, hey1, hrelA, haq, hsync⟩ |
      hcount | hbar | hquiet
    · exact Or.inl ⟨a, hpx.symm.trans hpx1, hpy.symm.trans hpy1⟩
    · exfalso
      obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
      rw [hx1] at hsrc
      have hsrc' : x1.event? = some _ := hsrc
      have hnb := hnb1 _ hsrc'
      simp [Event.bump?] at hnb
    · exfalso; exact hnd2 a tr i hd1
    · refine Or.inr (Or.inr (Or.inr (Or.inl ?_)))
      obtain ⟨q, rfl, hqnl⟩ := hrel1 a c m hex1 hrelA
      have haq2 : ReadsFrom h2 i j (.word q) := by
        refine ⟨haq.1, fun k x hk1 hk2 hxk => ?_, haq.2.2⟩
        rcases hidx k with ⟨_, h2n⟩ | ⟨z1, z2, hz1, hz2, _, _, _, _, _, hext⟩
        · rw [hxk] at h2n; cases h2n
        · have := Option.some.inj (hxk.symm.trans hz2); subst this
          exact hext q hqnl (haq.2.1 k z1 hk1 hk2 hz1)
      exact ⟨a, b, .word q, m, hex.symm.trans hex1, hey.symm.trans hey1, hrelA, haq2, hrch ▸ hsync⟩
    · exfalso
      obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩ := hcount
      rw [hx1] at hsrc
      have hsrc' : x1.event? = some _ := hsrc
      have hnb := hnb1 _ hsrc'
      rw [hnb] at hbump; cases hbump
    · exfalso
      obtain ⟨a, t, s, hdel⟩ := BarrierCompletionEdge.delivered hbar
      rw [hx1] at hdel; cases hdel; exact hnd1 a t s rfl
    · exfalso
      obtain ⟨a, t, s, hdel⟩ := QuietCompletionEdge.delivered hquiet
      rw [hx1] at hdel; cases hdel; exact hnd1 a t s rfl
  constructor
  · exact hstep lV lP hV hP hreach fun u => by
      rcases historyRel_getElem? hrel u with hnone | ⟨xV, xP, hxV, hxP, ho⟩
      · exact Or.inl hnone
      · exact Or.inr ⟨xV, xP, hxV, hxP, occRel_program? ho, occRel_event? ho,
          (occRel_not_delivered ho).1, (occRel_no_bump ho).1, (occRel_release_word_nonlocal ho).1,
          fun q hq => (occRel_extendsRelease_word ho hq).mp⟩
  · exact hstep lP lV hP hV hreach.symm fun u => by
      rcases historyRel_getElem? hrel u with hnone | ⟨xV, xP, hxV, hxP, ho⟩
      · exact Or.inl ⟨hnone.2, hnone.1⟩
      · exact Or.inr ⟨xP, xV, hxP, hxV, (occRel_program? ho).symm, (occRel_event? ho).symm,
          (occRel_not_delivered ho).2, (occRel_no_bump ho).2, (occRel_release_word_nonlocal ho).2,
          fun q hq => (occRel_extendsRelease_word ho hq).mpr⟩

theorem historyRel_hb_iff {P Q : Type} {lV : Dist.Launch P} {lP : Dist.Launch Q}
    (hreach : lV.reach = lP.reach) (hroster : lV.roster = lP.roster)
    (habs : lV.abstractInitial = lP.abstractInitial)
    {hV hP : History} (hrel : HistoryRel hV hP) (p : Addr) (i j : Nat) :
    HB lV hV p i j ↔ HB lP hP p i j := by
  constructor
  · intro h
    induction h with
    | single e => exact .single ((historyRel_directHB_iff hreach hroster habs hrel p _ _).mp e)
    | tail _ e ih => exact .tail ih ((historyRel_directHB_iff hreach hroster habs hrel p _ _).mp e)
  · intro h
    induction h with
    | single e => exact .single ((historyRel_directHB_iff hreach hroster habs hrel p _ _).mpr e)
    | tail _ e ih => exact .tail ih ((historyRel_directHB_iff hreach hroster habs hrel p _ _).mpr e)

/-- **`DataRace` equivalence across `HistoryRel`**: `rankLocalAddr` accesses are strictly
thread-private (always program-ordered within a single thread), and all non-`rankLocalAddr`
accesses and `HB` edges agree identically. -/
theorem historyRel_dataRace_iff {P Q : Type} {lV : Dist.Launch P} {lP : Dist.Launch Q}
    (hreach : lV.reach = lP.reach) (hroster : lV.roster = lP.roster)
    (habs : lV.abstractInitial = lP.abstractInitial)
    {hV hP : History} (hrel : HistoryRel hV hP) :
    DataRace lV hV ↔ DataRace lP hP := by
  constructor
  · rintro ⟨i, j, xV, yV, p, k, k', m, m', hlt, hxi, hyj, haccx, haccy, hw, hna, hnohb⟩
    rcases historyRel_getElem? hrel i with ⟨hnone, _⟩ | ⟨xV', xP, hxV', hxP, hox⟩
    · rw [hxi] at hnone; cases hnone
    rcases historyRel_getElem? hrel j with ⟨hnone, _⟩ | ⟨yV', yP, hyV', hyP, hoy⟩
    · rw [hyj] at hnone; cases hnone
    have := Option.some.inj (hxi.symm.trans hxV'); subst this
    have := Option.some.inj (hyj.symm.trans hyV'); subst this
    by_cases hnl : NotRankLocal p
    · refine ⟨i, j, xP, yP, p, k, k', m, m', hlt, hxP, hyP,
        (occRel_access_of_notRankLocal hox hnl k m).mp haccx,
        (occRel_access_of_notRankLocal hoy hnl k' m').mp haccy,
        hw, ?_, ?_⟩
      · rwa [← occRel_owner hox, ← occRel_owner hoy]
      · intro hbp
        exact hnohb ((historyRel_hb_iff hreach hroster habs hrel p i j).mpr hbp)
    · -- `p` is `rankLocalAddr c t`: both occurrences belong to the exact same thread, hence PO/HB!
      exfalso
      have hEx : ∃ c t, p = rankLocalAddr c t := by
        by_contra hnone'
        apply hnl
        intro c t heq
        exact hnone' ⟨c, t, heq⟩
      obtain ⟨c, t, rfl⟩ := hEx
      obtain ⟨pe1, bx1, hc1, hp1⟩ := occRel_access_rankLocal_owner hox haccx
      obtain ⟨pe2, bx2, hc2, hp2⟩ := occRel_access_rankLocal_owner hoy haccy
      have heqC : (⟨pe1.val, [bx1]⟩ : Cta) = ⟨pe2.val, [bx2]⟩ := hc1.symm.trans hc2
      have hpe : pe1 = pe2 := Fin.ext (Cta.mk.inj heqC).1
      have hbx : bx1 = bx2 := (List.cons.inj (Cta.mk.inj heqC).2).1
      subst hpe hbx
      have hpo : DirectHB lV hV (rankLocalAddr ⟨pe1.val, [bx1]⟩ t) i j :=
        ⟨xV, yV, hxi, hyj, hlt, Or.inl ⟨p2pThreadAgent pe1 bx1 t, hp1, hp2⟩⟩
      rw [hc1] at hnohb
      exact hnohb (.single hpo)
  · rintro ⟨i, j, xP, yP, p, k, k', m, m', hlt, hxi, hyj, haccx, haccy, hw, hna, hnohb⟩
    rcases historyRel_getElem? hrel i with ⟨_, hnone⟩ | ⟨xV, xP', hxV, hxP', hox⟩
    · rw [hxi] at hnone; cases hnone
    rcases historyRel_getElem? hrel j with ⟨_, hnone⟩ | ⟨yV, yP', hyV, hyP', hoy⟩
    · rw [hyj] at hnone; cases hnone
    have := Option.some.inj (hxi.symm.trans hxP'); subst this
    have := Option.some.inj (hyj.symm.trans hyP'); subst this
    have hnl : NotRankLocal p := by
      rcases hox with ⟨_, _, _, _, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _, hnl', _, _⟩
      · cases k <;> cases m <;> simp [Occurrence.access] at haccx
      · exact hnl' k p m haccx
    refine ⟨i, j, xV, yV, p, k, k', m, m', hlt, hxV, hyV,
      (occRel_access_of_notRankLocal hox hnl k m).mpr haccx,
      (occRel_access_of_notRankLocal hoy hnl k' m').mpr haccy,
      hw, ?_, ?_⟩
    · rwa [occRel_owner hox, occRel_owner hoy]
    · intro hbv
      exact hnohb ((historyRel_hb_iff hreach hroster habs hrel p i j).mp hbv)

theorem configRel_complete_iff {numBlocks block_M threads : Nat}
    {sV : Config (Except String VerbatimCursor)} {sP : Config (Except String Cursor)}
    (hrel : ConfigRel numBlocks block_M threads sV sP) :
    Complete sV ↔ Complete sP := by
  have hpc : ∀ a, sV.pc a = none ↔ sP.pc a = none := by
    intro a
    cases ht : p2pThreads numBlocks block_M threads a with
    | none =>
      obtain ⟨hV, hP⟩ := hrel.other_none a ht
      simp [hV, hP]
    | some sa =>
      cases a with
      | thread c g tid =>
        rcases c with ⟨r, pids⟩
        cases pids with
        | nil => simp [p2pThreads] at ht
        | cons bx xs =>
          cases xs with
          | cons _ _ => simp [p2pThreads] at ht
          | nil =>
            simp only [p2pThreads] at ht
            split at ht; swap; · cases ht
            split at ht; swap; · cases ht
            split at ht; swap; · cases ht
            split at ht; swap; · cases ht
            rename_i hr hbx htid hg
            subst hg
            have hph := hrel.thread_phase ⟨r, hr⟩ ⟨bx, hbx⟩ ⟨tid, htid⟩
            generalize hpcV : sV.pc (p2pThreadAgent ⟨r, hr⟩ bx tid) = cV at hph
            generalize hpcP : sP.pc (p2pThreadAgent ⟨r, hr⟩ bx tid) = cP at hph
            unfold p2pThreadAgent at hpcV hpcP
            rw [hpcV, hpcP]
            cases hph <;> simp
      | _ => simp [p2pThreads] at ht
  simp only [Complete, hrel.pendingV, hrel.pendingP, hpc]

/-! ### Helper lemmas for step-level bisimulation -/

private theorem p2pThreads_some_iff (numBlocks block_M threads : Nat) (a : Agent) :
    (∃ sa, p2pThreads numBlocks block_M threads a = some sa) ↔
    ∃ (pe : Fin 2) (bx : Fin numBlocks) (t : Fin threads), a = p2pThreadAgent pe bx.val t.val := by
  constructor
  · rintro ⟨sa, h⟩
    cases a with
    | thread c g tid =>
      rcases c with ⟨r, pids⟩
      cases pids with
      | nil => simp [p2pThreads] at h
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp [p2pThreads] at h
        | nil =>
          simp only [p2pThreads] at h
          split at h; swap; · cases h
          split at h; swap; · cases h
          split at h; swap; · cases h
          split at h; swap; · cases h
          rename_i hr hbx htid hg
          subst hg
          exact ⟨⟨r, hr⟩, ⟨bx, hbx⟩, ⟨tid, htid⟩, rfl⟩
    | _ => simp [p2pThreads] at h
  · rintro ⟨pe, bx, t, rfl⟩
    exact ⟨_, p2pThreads_at numBlocks block_M threads pe bx t⟩

private theorem p2pThreadAgent_inj {pe₁ pe₂ : Fin 2} {bx₁ bx₂ t₁ t₂ : Nat}
    (h : p2pThreadAgent pe₁ bx₁ t₁ = p2pThreadAgent pe₂ bx₂ t₂) :
    pe₁ = pe₂ ∧ bx₁ = bx₂ ∧ t₁ = t₂ := by
  simp only [p2pThreadAgent, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1.1, h.1.2, h.2.2⟩

private theorem threadPhase_pres_mem {numBlocks block_M threads : Nat}
    {pe : Fin 2} {bx : Fin numBlocks} {t : Fin threads}
    {mem₁ mem₂ : DistState} {cV cP}
    (h : ThreadPhase numBlocks block_M threads pe bx t mem₁ cV cP)
    (heq : mem₂.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) =
      mem₁.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val)) :
    ThreadPhase numBlocks block_M threads pe bx t mem₂ cV cP := by
  cases h with
  | start => exact .start
  | readyGetBlock k val hr => exact .readyGetBlock k val (heq.trans hr)
  | waitingLoad j off hr hoff => exact .waitingLoad j off (heq.trans hr) hoff
  | waitingStore j off cell hr hoff => exact .waitingStore j off cell (heq.trans hr) hoff
  | readyFence hr => exact .readyFence (heq.trans hr)
  | waitingFence hr => exact .waitingFence (heq.trans hr)
  | readyDone hr => exact .readyDone (heq.trans hr)
  | finished hr => exact .finished (heq.trans hr)
  | blocked eV eP hr => exact .blocked eV eP (heq.trans hr)

private theorem historyRel_append_one {hV hP : History} {oV oP : Occurrence}
    (h : HistoryRel hV hP) (ho : OccRel oV oP) :
    HistoryRel (hV ++ [oV]) (hP ++ [oP]) := by
  induction h with
  | nil => exact .cons ho .nil
  | cons h1 _ ih => exact .cons h1 ih

private theorem getBlock_step_eval_pair (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (k : Nat) (val : Option TileLang.Expr.Scalar)
    (σV : DistState) (hb : 0 < block_M) (halign : block_M % 4 = 0)
    (hlim : numBlocks * block_M < 2 ^ 31)
    (hrank : σV.cell (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) = u64Cell pe.val) :
    let a := p2pScaleArgs numBlocks block_M threads pe bx t
    let vq := vCursorAt numBlocks block_M threads pe bx t k val
    let pq := pCursorAt numBlocks block_M threads pe bx k val
    let P : PutCut.Plan :=
      { src := srcAddr (peer pe) (blockIndex block_M bx.val 0)
        dst := dstAddr pe (blockIndex block_M bx.val 0)
        size := block_M }
    let es := GetBlockCut.elems threads 4 block_M t.val
    cutAfterVerbatim a.worker vq a.signalRegion (vq.vframe σV) =
      GetBlockCut.step a.threadAgent P es k val
        (fun k' v' => vCursorAt numBlocks block_M threads pe bx t k' v')
        (vCursorFence numBlocks block_M threads pe bx t) ∧
    cutAfterWithP2P a.worker pq a.signalRegion (pq.frame (.single default)) =
      GetBlockCut.step a.threadAgent P es k val
        (fun k' v' => pCursorAt numBlocks block_M threads pe bx k' v')
        (pCursorFence numBlocks block_M threads pe bx) := by
  intro a vq pq P es
  have hth0 : 0 < threads := Nat.lt_of_le_of_lt (Nat.zero_le _) t.isLt
  have hag : a.worker.agent = p2pThreadAgent pe bx.val t.val := by
    rw [ScaleArgs.worker_agent, p2pScaleArgs_threadAgent]
  have hvplan := (verbatim_getBlockPlan_eq_promoted numBlocks block_M threads pe bx t σV hb halign hlim hrank).1
  have hpplan := postPrefix_getBlockPlan numBlocks block_M threads pe bx t hb halign hlim
  have hvB : SyncCut.threadsOf vq.names = .ok threads := by
    have hlk : vq.names.lookup SyncCut.threadsName = some (.integer threads) := by
      cases val <;> rfl
    simp [SyncCut.threadsOf, hlk, hth0]
  have hpB : SyncCut.threadsOf pq.names = .ok threads := by
    have hlk : pq.names.lookup SyncCut.threadsName = some (.integer threads) := by
      cases val <;> rfl
    simp [SyncCut.threadsOf, hlk, hth0]
  have hvStep : PutCut.stepOf vq.names = .ok k := by cases val <;> rfl
  have hpStep : PutCut.stepOf pq.names = .ok k := by cases val <;> rfl
  have hvVal : vq.names.lookup PutCut.valueName = val := by cases val <;> rfl
  have hpVal : pq.names.lookup PutCut.valueName = val := by cases val <;> rfl
  have hvClear : PutCut.clear vq.names = PutCut.clear (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names := by
    cases val <;> rfl
  have hpClear : PutCut.clear pq.names = PutCut.clear (postPrefixCursor numBlocks block_M threads pe bx).names := by
    cases val <;> rfl
  have hvDonePlan : getBlockPlanVerbatim
      (VerbatimCursor.start (vq.vframe σV) [promotedFenceSysStmt] []).putDone σV a.worker.agent
      verbatimGetBlockArgs = .ok (P, 4) := by
    rw [hag]
    rw [getBlockPlanVerbatim_congr_cursor
      (q := (VerbatimCursor.start (vq.vframe σV) [promotedFenceSysStmt] []).putDone)
      (q' := (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).putDone)
      σV (p2pThreadAgent pe bx.val t.val) verbatimGetBlockArgs
      (by simp only [VerbatimCursor.putDone, Cursor.putDone, VerbatimCursor.start, Cursor.start,
        VerbatimCursor.vframe, Cursor.frame, hvClear]) rfl rfl rfl]
    exact hvplan
  have hpDonePlan : (Cursor.start (pq.frame (.single default)) [promotedFenceSysStmt] []).putDone.getBlockPlan
      a.worker.agent promotedGetBlockArgs = .ok (P, 4) := by
    rw [hag]
    rw [Cursor.getBlockPlan_congr
      (q := (Cursor.start (pq.frame (.single default)) [promotedFenceSysStmt] []).putDone)
      (q' := (postPrefixCursor numBlocks block_M threads pe bx).putDone)
      (p2pThreadAgent pe bx.val t.val) promotedGetBlockArgs
      (by simp [Cursor.putDone, Cursor.start, Cursor.frame, hpClear]) rfl rfl]
    exact hpplan
  have hvNextEq : (VerbatimCursor.start (vq.vframe σV) [promotedFenceSysStmt] []).putNext verbatimGetBlockStmt =
      fun k' v' => vCursorAt numBlocks block_M threads pe bx t k' v' := by
    funext k' v'
    simp only [VerbatimCursor.putNext, Cursor.putNext, VerbatimCursor.start, Cursor.start,
      VerbatimCursor.vframe, Cursor.frame, vCursorAt, hvClear]
    rfl
  have hpNextEq : (Cursor.start (pq.frame (.single default)) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt =
      fun k' v' => pCursorAt numBlocks block_M threads pe bx k' v' := by
    funext k' v'
    simp only [Cursor.putNext, Cursor.start, Cursor.frame, pCursorAt, hpClear]
    rfl
  have hvDoneEq : (VerbatimCursor.start (vq.vframe σV) [promotedFenceSysStmt] []).putDone =
      vCursorFence numBlocks block_M threads pe bx t := by
    simp only [VerbatimCursor.putDone, Cursor.putDone, VerbatimCursor.start, Cursor.start,
      VerbatimCursor.vframe, Cursor.frame, vCursorFence, hvClear]
    rfl
  have hpDoneEq : (Cursor.start (pq.frame (.single default)) [promotedFenceSysStmt] []).putDone =
      pCursorFence numBlocks block_M threads pe bx := by
    simp only [Cursor.putDone, Cursor.start, Cursor.frame, pCursorFence, hpClear]
    rfl
  constructor
  · change resolveCutVerbatim (VerbatimCursor.start (vq.vframe σV) [promotedFenceSysStmt] []) σV
      verbatimGetBlockStmt a.worker.agent a.signalRegion = _
    unfold resolveCutVerbatim verbatimGetBlockStmt resolveGetBlockVerbatim
    rw [hag] at hvDonePlan ⊢
    simp only [p2pThreadAgent, bind, Except.bind, VerbatimCursor.start, Cursor.start,
      VerbatimCursor.vframe, Cursor.frame, hvB, t.isLt, ↓reduceIte, hvStep, hvVal]
    change (do
      let (P', c') ← getBlockPlanVerbatim
        (VerbatimCursor.start (vq.vframe σV) [promotedFenceSysStmt] []).putDone σV
        (p2pThreadAgent pe bx.val t.val) verbatimGetBlockArgs
      GetBlockCut.step (p2pThreadAgent pe bx.val t.val) P'
        (GetBlockCut.elems threads c' P'.size t.val) k val
        ((VerbatimCursor.start (vq.vframe σV) [promotedFenceSysStmt] []).putNext verbatimGetBlockStmt)
        (VerbatimCursor.start (vq.vframe σV) [promotedFenceSysStmt] []).putDone) = _
    rw [hvDonePlan, hvNextEq, hvDoneEq, p2pScaleArgs_threadAgent]
    rfl
  · change resolveCutWithP2P (Cursor.start (pq.frame (.single default)) [promotedFenceSysStmt] [])
      promotedGetBlockStmt a.worker.agent a.signalRegion = _
    rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock]
    unfold Cursor.resolveGetBlock
    rw [hag] at hpDonePlan ⊢
    simp only [p2pThreadAgent, bind, Except.bind, Cursor.start, Cursor.frame, hpB, t.isLt, ↓reduceIte,
      hpStep, hpVal]
    change (do
      let (P', c') ← (Cursor.start (pq.frame (.single default)) [promotedFenceSysStmt] []).putDone.getBlockPlan
        (p2pThreadAgent pe bx.val t.val) promotedGetBlockArgs
      GetBlockCut.step (p2pThreadAgent pe bx.val t.val) P'
        (GetBlockCut.elems threads c' P'.size t.val) k val
        ((Cursor.start (pq.frame (.single default)) [promotedFenceSysStmt] []).putNext promotedGetBlockStmt)
        (Cursor.start (pq.frame (.single default)) [promotedFenceSysStmt] []).putDone) = _
    rw [hpDonePlan, hpNextEq, hpDoneEq, p2pScaleArgs_threadAgent]
    rfl

private theorem getBlockCut_step_cases {α β : Type} (a : Agent) (P : PutCut.Plan)
    (es : List Nat) (k : Nat) (val : Option TileLang.Expr.Scalar)
    (againA : Nat → Option TileLang.Expr.Scalar → α) (doneA : α)
    (againB : Nat → Option TileLang.Expr.Scalar → β) (doneB : β) :
    (∃ err, GetBlockCut.step a P es k val againA doneA = .error err ∧
            GetBlockCut.step a P es k val againB doneB = .error err) ∨
    (∃ j off, k = 2 * j ∧ es[j]? = some off ∧
      GetBlockCut.step a P es k val againA doneA =
        .ok (.emitGroup ⟨a, .access .load (PutCut.shift P.src off) .plain, .noValue⟩ []
          (PutCut.loadResult (againA (2 * j + 1)))) ∧
      GetBlockCut.step a P es k val againB doneB =
        .ok (.emitGroup ⟨a, .access .load (PutCut.shift P.src off) .plain, .noValue⟩ []
          (PutCut.loadResult (againB (2 * j + 1))))) ∨
    (∃ j off cell, k = 2 * j + 1 ∧ es[j]? = some off ∧
      GetBlockCut.step a P es k val againA doneA =
        .ok (.emitGroup ⟨a, .access .store (PutCut.shift P.dst off) .plain, .store cell⟩ []
          fun _ => .ok (if j + 1 < es.length then againA (2 * j + 2) none else doneA)) ∧
      GetBlockCut.step a P es k val againB doneB =
        .ok (.emitGroup ⟨a, .access .store (PutCut.shift P.dst off) .plain, .store cell⟩ []
          fun _ => .ok (if j + 1 < es.length then againB (2 * j + 2) none else doneB))) := by
  unfold GetBlockCut.step
  cases hoff : es[k / 2]? with
  | none => left; exact ⟨_, rfl, rfl⟩
  | some off =>
    simp only [GetBlockCut.row_args, pure, Except.pure]
    by_cases hev : k % 2 = 0
    · right; left
      refine ⟨k / 2, off, by omega, hoff, ?_, ?_⟩ <;>
        simp [hev, show k + 1 = 2 * (k / 2) + 1 by omega]
    · cases val with
      | none =>
        left
        refine ⟨"missing get_block value", ?_, ?_⟩ <;>
          simp [hev, throw, throwThe, MonadExceptOf.throw]
      | some v =>
        cases hc : PutCut.ofScalar v with
        | none =>
          left
          refine ⟨"unsupported get_block value", ?_, ?_⟩ <;>
            simp [hev, hc, throw, throwThe, MonadExceptOf.throw]
        | some cell =>
          right; right
          refine ⟨k / 2, off, cell, by omega, hoff, ?_, ?_⟩ <;>
            simp [hev, hc, show k + 1 = 2 * (k / 2) + 2 by omega]

private theorem empty_effect_verbatim {ctx : Worker} {p : VerbatimCursor}
    (hcode : codeWithP2P p.toCursor = []) (hpend : p.pending = none) (σ : DistState) :
    (effectVerbatim ctx p).run (p.vframe σ) = .ok (p.vframe σ) ∧
    (effectVerbatim ctx p).reads (p.vframe σ) = ∅ ∧
    (effectVerbatim ctx p).writes (p.vframe σ) = ∅ := by
  have hpref : localPrefixWithP2P p.toCursor = .ok [] := by
    simp [localPrefixWithP2P, hcode, Macro.anyNestedList]
  refine ⟨?_, ?_, ?_⟩
  · simp [effectVerbatim, hpref, hpend, LocalWord.writeback, VFx.seq, VFx.ofFx, VFx.ok,
      verbatimStmtsFx, Fx.ok, bind, Except.bind, Except.map]
  · simp [effectVerbatim, hpref, hpend, LocalWord.writeback, VFx.seq, VFx.ofFx, VFx.ok,
      verbatimStmtsFx, Fx.ok, Except.map]
  · simp [effectVerbatim, hpref, hpend, LocalWord.writeback, VFx.seq, VFx.ofFx, VFx.ok,
      verbatimStmtsFx, Fx.ok, Except.map]

private theorem empty_effect_p2p' {ctx : Worker} {p : Cursor}
    (hcode : codeWithP2P p = []) (hpend : p.pending = none) (σ : DistState) :
    (effectWithP2P ctx p).run (p.frame σ) = .ok (p.frame σ) ∧
    (effectWithP2P ctx p).reads (p.frame σ) = ∅ ∧
    (effectWithP2P ctx p).writes (p.frame σ) = ∅ := by
  have hpref : localPrefixWithP2P p = .ok [] := by
    simp [localPrefixWithP2P, hcode, Macro.anyNestedList]
  refine ⟨?_, ?_, ?_⟩
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]
  · simp [effectWithP2P, hpref, hpend, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]

private theorem cutAfterVerbatimReads_getBlock (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (k : Nat) (val : Option TileLang.Expr.Scalar)
    (σ : DistState) :
    let vq := vCursorAt numBlocks block_M threads pe bx t k val
    cutAfterVerbatimReads vq (vq.vframe σ) = {rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val} := by
  intro vq
  have hrest : restWithP2P vq.toCursor = [verbatimGetBlockStmt, promotedFenceSysStmt] := rfl
  have hk3 : kwOrPosArg? verbatimGetBlockArgs `src_pe 3 =
      some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1)) := rfl
  have hvn := valueNames_rank0_xor_1
  unfold cutAfterVerbatimReads
  rw [hrest]
  simp only [vq, vCursorAt, verbatimPostPrefixCursor, resolveCutVerbatimReads, verbatimGetBlockStmt,
    getBlockPlanVerbatimReads, hk3, peArgU64Reads, hvn, Bool.false_eq_true, ↓reduceIte,
    evalU64Reads, VerbatimCursor.putDone, VerbatimCursor.start, VerbatimCursor.vframe,
    List.lookup, beq_self_eq_true, Set.union_empty]

private theorem cutAfterVerbatimReads_start (numBlocks block_M threads : Nat) (pe : Fin 2)
    (bx : Fin numBlocks) (t : Fin threads) (σ : DistState) :
    cutAfterVerbatimReads (verbatimStartCursor numBlocks block_M threads pe bx)
      ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe σ) =
      {rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val} := by
  have hrest : restWithP2P (verbatimStartCursor numBlocks block_M threads pe bx).toCursor =
      [verbatimGetBlockStmt, promotedFenceSysStmt] := rfl
  have hk3 : kwOrPosArg? verbatimGetBlockArgs `src_pe 3 =
      some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1)) := rfl
  have hvn := valueNames_rank0_xor_1
  unfold cutAfterVerbatimReads
  rw [hrest]
  simp only [verbatimStartCursor, verbatimPostPrefixCursor, resolveCutVerbatimReads, verbatimGetBlockStmt,
    getBlockPlanVerbatimReads, hk3, peArgU64Reads, hvn, Bool.false_eq_true, ↓reduceIte,
    evalU64Reads, VerbatimCursor.putDone, VerbatimCursor.start, VerbatimCursor.vframe,
    List.lookup, beq_self_eq_true, Set.union_empty]

private theorem seg_step_verbatim_of {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : VerbatimCursor} {mem mem' : DistState} {vf : VerbatimFrame}
    {nx : Next (Except String VerbatimCursor)} {r w : Set Addr}
    (heff : (effectVerbatim ctx p).run (p.vframe mem) = .ok vf)
    (hfmem : vf.frame.memory = mem')
    (hreads : (effectVerbatim ctx p).reads (p.vframe mem) = r)
    (hwrites : (effectVerbatim ctx p).writes (p.vframe mem) = w)
    (hcut : cutAfterVerbatim ctx p layout vf = .ok nx) :
    ((programVerbatim ctx layout).segment (.ok p)).agent = ctx.agent ∧
    ((programVerbatim ctx layout).segment (.ok p)).run mem = some mem' ∧
    ((programVerbatim ctx layout).segment (.ok p)).reads mem = r ∪ cutAfterVerbatimReads p vf ∧
    ((programVerbatim ctx layout).segment (.ok p)).writes mem = w ∧
    (programVerbatim ctx layout).next (.ok p) mem = nx := by
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · change ((checkedEffectVerbatim ctx p layout).run (p.vframe mem)).toOption.map (·.frame.memory) = some mem'
    simp only [checkedEffectVerbatim, VFx.seq, VFx.cond, VFx.ok, bind, Except.bind, heff, hcut,
      hfmem, Option.map, Except.toOption]
  · change (checkedEffectVerbatim ctx p layout).reads (p.vframe mem) = r ∪ cutAfterVerbatimReads p vf
    simp only [checkedEffectVerbatim, VFx.seq, VFx.cond, VFx.ok, hreads, heff, hcut, Set.union_empty]
  · change (checkedEffectVerbatim ctx p layout).writes (p.vframe mem) = w
    simp only [checkedEffectVerbatim, VFx.seq, VFx.cond, VFx.ok, hwrites, heff, hcut, Set.union_empty]
  · show (((effectVerbatim ctx p).run (p.vframe mem) >>= cutAfterVerbatim ctx p layout).toOption.getD .finish) = nx
    rw [heff]
    show ((cutAfterVerbatim ctx p layout vf).toOption.getD .finish) = nx
    rw [hcut]; rfl

private theorem seg_step_p2p_of {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {mem : DistState} {f : TileLang.Expr.Frame} {nx : Next (Except String Cursor)}
    (heff : (effectWithP2P ctx p).run (p.frame mem) = .ok f)
    (hfmem : f.memory = mem)
    (hreads : (effectWithP2P ctx p).reads (p.frame mem) = ∅)
    (hwrites : (effectWithP2P ctx p).writes (p.frame mem) = ∅)
    (hcut : cutAfterWithP2P ctx p layout f = .ok nx) :
    ((programWithP2P ctx layout).segment (.ok p)).agent = ctx.agent ∧
    ((programWithP2P ctx layout).segment (.ok p)).run mem = some mem ∧
    ((programWithP2P ctx layout).segment (.ok p)).reads mem = ∅ ∧
    ((programWithP2P ctx layout).segment (.ok p)).writes mem = ∅ ∧
    (programWithP2P ctx layout).next (.ok p) mem = nx := by
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · change ((checkedEffectWithP2P ctx p layout).run (p.frame mem)).toOption.map (·.memory) = some mem
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind, heff, hcut, hfmem,
      Option.map, Except.toOption]
  · change (checkedEffectWithP2P ctx p layout).reads (p.frame mem) = ∅
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, hreads, heff, hcut, Set.union_empty,
      Set.empty_union]
  · change (checkedEffectWithP2P ctx p layout).writes (p.frame mem) = ∅
    simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, hwrites, heff, hcut, Set.union_empty,
      Set.empty_union]
  · show (((effectWithP2P ctx p).run (p.frame mem) >>= cutAfterWithP2P ctx p layout).toOption.getD .finish) = nx
    rw [heff]
    show ((cutAfterWithP2P ctx p layout f).toOption.getD .finish) = nx
    rw [hcut]; rfl

private theorem seg_fail_verbatim {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : VerbatimCursor} {mem : DistState} {vf : VerbatimFrame} {err : String}
    (heff : (effectVerbatim ctx p).run (p.vframe mem) = .ok vf)
    (hcut : cutAfterVerbatim ctx p layout vf = .error err) :
    ((programVerbatim ctx layout).segment (.ok p)).run mem = none := by
  change ((checkedEffectVerbatim ctx p layout).run (p.vframe mem)).toOption.map (·.frame.memory) = none
  simp only [checkedEffectVerbatim, VFx.seq, VFx.cond, VFx.ok, bind, Except.bind, heff, hcut,
    Option.map, Except.toOption]

private theorem seg_fail_p2p {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {mem : DistState} {f : TileLang.Expr.Frame} {err : String}
    (heff : (effectWithP2P ctx p).run (p.frame mem) = .ok f)
    (hcut : cutAfterWithP2P ctx p layout f = .error err) :
    ((programWithP2P ctx layout).segment (.ok p)).run mem = none := by
  change ((checkedEffectWithP2P ctx p layout).run (p.frame mem)).toOption.map (·.memory) = none
  simp only [checkedEffectWithP2P, Fx.seq, Fx.cond, Fx.ok, bind, Except.bind, heff, hcut,
    Option.map, Except.toOption]

private theorem initial_configRel (numBlocks block_M threads : Nat) (w : CellWrites)
    (init : DistState) (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2) :
    ConfigRel numBlocks block_M threads
      ((p2pVerbatimLaunch numBlocks block_M threads w init).initial init)
      ((p2pGenLaunch numBlocks block_M threads w init).initial init) where
  pendingV := rfl
  pendingP := rfl
  hist := .nil
  mem_nonlocal _ _ := rfl
  thread_phase pe bx t := by
    have hv := (p2pVerbatimLaunch_start_prefix numBlocks block_M threads pe bx t w init hnb hth hranks).1
    have hp := (p2pGenLaunch_start_prefix numBlocks block_M threads pe bx t w init hnb hth hranks).1
    rw [p2pScaleArgs_threadAgent] at hv hp
    simp only [Launch.initial, hv, hp, Option.map_some]
    exact .start
  other_none a ha := by
    simp [Launch.initial, p2pVerbatimLaunch, p2pGenLaunch, boundLaunchVerbatim, boundLaunchWithP2P,
      bindLaunchR, threadLaunchWithP2P, threadLaunch, ha]

/-- Single-step forward simulation (`p2pVerbatimLaunch` → `p2pGenLaunch`). -/
private theorem step_forward {numBlocks block_M threads : Nat} {w : CellWrites} {init : DistState}
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2 ^ 31)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2)
    {sV sV' : Config (Except String VerbatimCursor)} {sP : Config (Except String Cursor)}
    {ch : Choice}
    (hrel : ConfigRel numBlocks block_M threads sV sP)
    (hstep : Dist.step (p2pVerbatimLaunch numBlocks block_M threads w init) sV ch sV') :
    ∃ sP', Dist.step (p2pGenLaunch numBlocks block_M threads w init) sP ch sP' ∧
      ConfigRel numBlocks block_M threads sV' sP' := by
  set lV := p2pVerbatimLaunch numBlocks block_M threads w init
  set lP := p2pGenLaunch numBlocks block_M threads w init
  cases hstep with
  | deliver at_ _ _ _ _ _ _ =>
    rw [hrel.pendingV] at at_
    exact (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _) at_.symm).elim
  | @segment a pcV segV memV' atPC code owner _ success =>
    -- Identify the participating thread `(pe, bx, t)`
    cases hthA : p2pThreads numBlocks block_M threads a with
    | none =>
      rw [(hrel.other_none a hthA).1] at atPC; cases atPC
    | some sa =>
      obtain ⟨pe, bx, t, rfl⟩ := (p2pThreads_some_iff numBlocks block_M threads a).mp ⟨sa, hthA⟩
      have hsa : sa = p2pScaleArgs numBlocks block_M threads pe bx t :=
        Option.some.inj (hthA.symm.trans (p2pThreads_at numBlocks block_M threads pe bx t))
      subst hsa
      let sa := p2pScaleArgs numBlocks block_M threads pe bx t
      set ag := p2pThreadAgent pe bx.val t.val
      have hag : sa.threadAgent = ag := p2pScaleArgs_threadAgent numBlocks block_M threads pe bx t
      have hprogV : lV.program ag = programVerbatim sa.worker sa.signalRegion := by
        dsimp only [lV, p2pVerbatimLaunch, boundLaunchVerbatim]
        rw [hthA]
        simp [sa, hag]
      have hprogP : lP.program ag = programWithP2P sa.worker sa.signalRegion := by
        dsimp only [lP, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P]
        rw [hthA]
        simp [sa, hag]
      have hph := hrel.thread_phase pe bx t
      rw [atPC] at hph
      generalize hpcP : sP.pc ag = cP at hph
      cases hph with
      | blocked eV eP _ =>
        rw [code, hprogV] at success
        simp [programVerbatim] at success
      | start =>
        -- Initial prefix segment: `#threads = threads`, `rank = T.alloc_local`, `rank[0] = pe.val`
        have hpreV := p2pVerbatimLaunch_start_prefix numBlocks block_M threads pe bx t w init hnb hth hranks
        have hpreP := p2pGenLaunch_start_prefix numBlocks block_M threads pe bx t w init hnb hth hranks
        let v0 := verbatimStartCursor numBlocks block_M threads pe bx
        let p0 := startCursor numBlocks block_M threads pe bx
        let rAddr := rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val
        let memW := writeLocalCell ⟨pe.val, [bx.val]⟩ (t.val / 32) t.val rAddr rfl (u64Cell pe.val) sV.mem
        have hrkW : memW.cell rAddr = u64Cell pe.val := writeLocalCell_cell_eq _ _ _ _ _ _ _
        -- Both cuts reduce to `GetBlockCut.step ... 0 none`
        have hcutEq := getBlock_step_eval_pair numBlocks block_M threads pe bx t 0 none memW hb halign hlim hrkW
        have hcutV0 : cutAfterVerbatim sa.worker v0 sa.signalRegion
            ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW) =
            cutAfterVerbatim sa.worker (vCursorAt numBlocks block_M threads pe bx t 0 none) sa.signalRegion
              ((vCursorAt numBlocks block_M threads pe bx t 0 none).vframe memW) := by
          unfold cutAfterVerbatim
          have hr1 : restWithP2P v0.toCursor = [verbatimGetBlockStmt, promotedFenceSysStmt] := rfl
          have hr2 : restWithP2P (vCursorAt numBlocks block_M threads pe bx t 0 none).toCursor =
              [verbatimGetBlockStmt, promotedFenceSysStmt] := rfl
          rw [hr1, hr2]
          dsimp only [v0, verbatimStartCursor, vCursorAt]
          unfold resolveCutVerbatim verbatimGetBlockStmt resolveGetBlockVerbatim
          have hcl : PutCut.clear (PutCut.bind 0 none (PutCut.clear
              (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names)) =
              PutCut.clear (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names := rfl
          have hst : PutCut.stepOf (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names = .ok 0 := rfl
          have hst' : PutCut.stepOf (PutCut.bind 0 none (PutCut.clear
              (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names)) = .ok 0 := rfl
          have hvl : (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names.lookup PutCut.valueName = none := rfl
          have hvl' : (PutCut.bind 0 none (PutCut.clear
              (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names)).lookup PutCut.valueName = none := rfl
          have hgp : getBlockPlanVerbatim
              (VerbatimCursor.start ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW)
                [promotedFenceSysStmt] []).putDone memW sa.worker.agent verbatimGetBlockArgs =
              getBlockPlanVerbatim
              (VerbatimCursor.start ((vCursorAt numBlocks block_M threads pe bx t 0 none).vframe memW)
                [promotedFenceSysStmt] []).putDone memW sa.worker.agent verbatimGetBlockArgs :=
            getBlockPlanVerbatim_congr_cursor _ _ _ _ _
              (by simp [VerbatimCursor.putDone, Cursor.putDone, VerbatimCursor.start, Cursor.start,
                VerbatimCursor.vframe, Cursor.frame, vCursorAt, hcl]) rfl rfl rfl
          have hnx : (VerbatimCursor.start ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW)
              [promotedFenceSysStmt] []).putNext (.invoke `T.get_block verbatimGetBlockArgs) =
            (VerbatimCursor.start ((vCursorAt numBlocks block_M threads pe bx t 0 none).vframe memW)
              [promotedFenceSysStmt] []).putNext (.invoke `T.get_block verbatimGetBlockArgs) := by
            funext k' v'; simp [VerbatimCursor.putNext, Cursor.putNext, VerbatimCursor.start,
              Cursor.start, VerbatimCursor.vframe, Cursor.frame, vCursorAt, hcl]
          have hdn : (VerbatimCursor.start ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW)
              [promotedFenceSysStmt] []).putDone =
            (VerbatimCursor.start ((vCursorAt numBlocks block_M threads pe bx t 0 none).vframe memW)
              [promotedFenceSysStmt] []).putDone := by
            simp [VerbatimCursor.putDone, Cursor.putDone, VerbatimCursor.start, Cursor.start,
              VerbatimCursor.vframe, Cursor.frame, vCursorAt, hcl]
          rw [ScaleArgs.worker_agent, hag] at hgp ⊢
          dsimp only [ag, p2pThreadAgent] at hgp ⊢
          simp only [VerbatimCursor.start, Cursor.start, VerbatimCursor.vframe, Cursor.frame,
            vCursorAt] at hgp hnx hdn ⊢
          rw [hgp, hnx, hdn, hst, hst', hvl, hvl']
          rfl
        have hcutP0 : cutAfterWithP2P sa.worker p0 sa.signalRegion
            ((postPrefixCursor numBlocks block_M threads pe bx).frame sP.mem) =
            cutAfterWithP2P sa.worker (pCursorAt numBlocks block_M threads pe bx 0 none) sa.signalRegion
              ((pCursorAt numBlocks block_M threads pe bx 0 none).frame (.single default)) := by
          have hmemP : cutAfterWithP2P sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame sP.mem) =
              cutAfterWithP2P sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default)) :=
            cutAfterWithP2P_memory sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default)) sP.mem
          rw [hmemP]
          unfold cutAfterWithP2P
          have hr1 : restWithP2P p0 = [promotedGetBlockStmt, promotedFenceSysStmt] := rfl
          have hr2 : restWithP2P (pCursorAt numBlocks block_M threads pe bx 0 none) =
              [promotedGetBlockStmt, promotedFenceSysStmt] := rfl
          rw [hr1, hr2]
          dsimp only [p0, startCursor, pCursorAt]
          have hterm : (postPrefixCursor numBlocks block_M threads pe bx).terminal = none := rfl
          have hsig0 : (postPrefixCursor numBlocks block_M threads pe bx).signals = [] := rfl
          rw [hterm, hsig0]
          dsimp only
          rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock, resolveCutWithP2P_getBlock]
          unfold Cursor.resolveGetBlock
          have hcl : PutCut.clear (PutCut.bind 0 none (PutCut.clear
              (postPrefixCursor numBlocks block_M threads pe bx).names)) =
              PutCut.clear (postPrefixCursor numBlocks block_M threads pe bx).names := rfl
          have hgp := Cursor.getBlockPlan_congr
            (q := (Cursor.start ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default))
              [promotedFenceSysStmt] []).putDone)
            (q' := (Cursor.start ((pCursorAt numBlocks block_M threads pe bx 0 none).frame (.single default))
              [promotedFenceSysStmt] []).putDone)
            sa.worker.agent promotedGetBlockArgs
            (by simp [Cursor.putDone, Cursor.start, Cursor.frame, pCursorAt, hcl]) rfl rfl
          have hnx : (Cursor.start ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default))
              [promotedFenceSysStmt] []).putNext (.invoke `T.get_block promotedGetBlockArgs) =
            (Cursor.start ((pCursorAt numBlocks block_M threads pe bx 0 none).frame (.single default))
              [promotedFenceSysStmt] []).putNext (.invoke `T.get_block promotedGetBlockArgs) := by
            funext k' v'; simp [Cursor.putNext, Cursor.start, Cursor.frame, pCursorAt, hcl]
          have hdn : (Cursor.start ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default))
              [promotedFenceSysStmt] []).putDone =
            (Cursor.start ((pCursorAt numBlocks block_M threads pe bx 0 none).frame (.single default))
              [promotedFenceSysStmt] []).putDone := by
            simp [Cursor.putDone, Cursor.start, Cursor.frame, pCursorAt, hcl]
          have hst : PutCut.stepOf (postPrefixCursor numBlocks block_M threads pe bx).names = .ok 0 := rfl
          have hst' : PutCut.stepOf (PutCut.bind 0 none (PutCut.clear
              (postPrefixCursor numBlocks block_M threads pe bx).names)) = .ok 0 := rfl
          have hvl : (postPrefixCursor numBlocks block_M threads pe bx).names.lookup PutCut.valueName = none := rfl
          have hvl' : (PutCut.bind 0 none (PutCut.clear
              (postPrefixCursor numBlocks block_M threads pe bx).names)).lookup PutCut.valueName = none := rfl
          rw [ScaleArgs.worker_agent, hag] at hgp ⊢
          dsimp only [ag, p2pThreadAgent] at hgp ⊢
          simp only [Cursor.start, Cursor.frame, pCursorAt] at hgp hnx hdn ⊢
          rw [hgp, hnx, hdn, hst, hst', hvl, hvl']
          rfl
        rcases getBlockCut_step_cases sa.threadAgent
            { src := srcAddr (peer pe) (blockIndex block_M bx.val 0)
              dst := dstAddr pe (blockIndex block_M bx.val 0)
              size := block_M }
            (GetBlockCut.elems threads 4 block_M t.val) 0 none
            (fun k' v' => vCursorAt numBlocks block_M threads pe bx t k' v')
            (vCursorFence numBlocks block_M threads pe bx t)
            (fun k' v' => pCursorAt numBlocks block_M threads pe bx k' v')
            (pCursorFence numBlocks block_M threads pe bx) with
          ⟨err, herrV, _⟩ | ⟨j, off, hj0, hoff, hokV, hokP⟩ | ⟨j, _, _, hj1, _, _, _⟩
        · -- Empty thread: segment fails in verbatim, contradicting `success`!
          have herrV' : cutAfterVerbatim sa.worker v0 sa.signalRegion
              ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW) = .error err := by
            rw [hcutV0, hcutEq.1, herrV]
          have hfail := seg_fail_verbatim (hpreV.2.1 sV.mem) herrV'
          rw [code, hprogV] at success
          rw [hfail] at success; cases success
        · have hjz : j = 0 := by omega
          subst hjz
          have hcutV' : cutAfterVerbatim sa.worker v0 sa.signalRegion
              ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW) =
              .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
                .noValue⟩ [] (PutCut.loadResult fun mv => vCursorAt numBlocks block_M threads pe bx t 1 mv)) := by
            rw [hcutV0, hcutEq.1, hokV, hag]
            simp [PutCut.shift, srcAddr, blockIndex]
          have hcutP' : cutAfterWithP2P sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame sP.mem) =
              .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
                .noValue⟩ [] (PutCut.loadResult fun mv => pCursorAt numBlocks block_M threads pe bx 1 mv)) := by
            rw [hcutP0, hcutEq.2, hokP, hag]
            simp [PutCut.shift, srcAddr, blockIndex]
          have hsegV := seg_step_verbatim_of (hpreV.2.1 sV.mem) rfl (hpreV.2.2.1 sV.mem).1
            (hpreV.2.2.1 sV.mem).2 hcutV'
          have hsegP := seg_step_p2p_of (hpreP.2.1 sP.mem) rfl (hpreP.2.2.1 sP.mem).1
            (hpreP.2.2.1 sP.mem).2 hcutP'
          rw [code, hprogV] at success
          rw [hsegV.2.1] at success
          have hmemEq : memW = memV' := Option.some.inj success
          subst hmemEq
          have hreadsV : cutAfterVerbatimReads v0
              ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW) = {rAddr} :=
            cutAfterVerbatimReads_start numBlocks block_M threads pe bx t memW
          refine ⟨_, Dist.step.segment (l := lP) (s := sP) (a := ag) (pc := .ok p0)
              (seg := (lP.program ag).segment (.ok p0)) (mem := sP.mem)
              (by assumption) rfl (by rw [hprogP, hsegP.1, ScaleArgs.worker_agent, hag])
              (fun p hp => by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1] at hp; simp at hp)
              (by rw [hprogP]; exact hsegP.2.1), ?_⟩
          refine
            { pendingV := hrel.pendingV
              pendingP := hrel.pendingP
              hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
                segV.reads sV.mem, segV.writes sV.mem, rfl,
                by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
                fun q hq => by
                  rw [code, hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                  simp only [rAddr, Set.empty_union, Set.union_self, Set.mem_singleton_iff] at hq
                  exact hq⟩)
              mem_nonlocal := fun q hnl => by
                rw [writeLocalCell_cell_ne _ _ _ _ _ _ _ (hnl ⟨pe.val, [bx.val]⟩ t.val)]
                exact hrel.mem_nonlocal q hnl
              thread_phase := fun pe' bx' t' => by
                by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                · dsimp only [v0, p0]; rw [heq, Function.update_self, Function.update_self]
                  rw [hprogV, hprogP]; dsimp only [sa]
                  rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                  simp only [Next.cursor]
                  obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                  have : bx' = bx := Fin.ext hbxEq; subst this
                  have : t' = t := Fin.ext htEq; subst this
                  exact .waitingLoad 0 off hrkW hoff
                · simp only [Function.update_of_ne heq]
                  apply threadPhase_pres_mem (hrel.thread_phase pe' bx' t')
                  apply writeLocalCell_cell_ne
                  intro haddr
                  obtain ⟨hc, ht'⟩ := rankLocalAddr_inj haddr
                  have ⟨hpeV, hpidV⟩ := Cta.mk.inj hc
                  have hpe' : pe' = pe := Fin.ext hpeV
                  have hbx' : bx'.val = bx.val := (List.cons.inj hpidV).1
                  exact heq (by subst hpe'; rw [hbx', ht'])
              other_none := fun a' ha' => by
                have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
        · omega
      | readyGetBlock k val hrk =>
        let vq := vCursorAt numBlocks block_M threads pe bx t k val
        let pq := pCursorAt numBlocks block_M threads pe bx k val
        have heffV := empty_effect_verbatim (ctx := sa.worker) (p := vq) rfl rfl sV.mem
        have heffP := empty_effect_p2p' (ctx := sa.worker) (p := pq) rfl rfl sP.mem
        have hcutEq := getBlock_step_eval_pair numBlocks block_M threads pe bx t k val sV.mem
          hb halign hlim hrk
        have hcutPmem : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) =
            cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame (.single default)) := rfl
        rcases getBlockCut_step_cases sa.threadAgent
            { src := srcAddr (peer pe) (blockIndex block_M bx.val 0)
              dst := dstAddr pe (blockIndex block_M bx.val 0)
              size := block_M }
            (GetBlockCut.elems threads 4 block_M t.val) k val
            (fun k' v' => vCursorAt numBlocks block_M threads pe bx t k' v')
            (vCursorFence numBlocks block_M threads pe bx t)
            (fun k' v' => pCursorAt numBlocks block_M threads pe bx k' v')
            (pCursorFence numBlocks block_M threads pe bx) with
          ⟨err, herrV, _⟩ | ⟨j, off, rfl, hoff, hokV, hokP⟩ | ⟨j, off, cell, rfl, hoff, hokV, hokP⟩
        · rw [← hcutEq.1] at herrV
          have hfail := seg_fail_verbatim heffV.1 herrV
          rw [code, hprogV, hfail] at success; cases success
        · have hcutV' : cutAfterVerbatim sa.worker vq sa.signalRegion (vq.vframe sV.mem) =
              .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
                .noValue⟩ [] (PutCut.loadResult fun mv => vCursorAt numBlocks block_M threads pe bx t (2 * j + 1) mv)) := by
            rw [hcutEq.1, hokV, hag]; simp [PutCut.shift, srcAddr, blockIndex]
          have hcutP' : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) =
              .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
                .noValue⟩ [] (PutCut.loadResult fun mv => pCursorAt numBlocks block_M threads pe bx (2 * j + 1) mv)) := by
            rw [hcutPmem, hcutEq.2, hokP, hag]; simp [PutCut.shift, srcAddr, blockIndex]
          have hsegV := seg_step_verbatim_of heffV.1 rfl heffV.2.1 heffV.2.2 hcutV'
          have hsegP := seg_step_p2p_of heffP.1 rfl heffP.2.1 heffP.2.2 hcutP'
          rw [code, hprogV, hsegV.2.1] at success
          have hmemEq : sV.mem = memV' := Option.some.inj success
          subst hmemEq
          have hreadsV := cutAfterVerbatimReads_getBlock numBlocks block_M threads pe bx t (2 * j) val sV.mem
          refine ⟨_, Dist.step.segment (l := lP) (s := sP) (a := ag) (pc := .ok pq)
              (seg := (lP.program ag).segment (.ok pq)) (mem := sP.mem)
              (by assumption) rfl (by rw [hprogP, hsegP.1, ScaleArgs.worker_agent, hag])
              (fun p hp => by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1] at hp; simp at hp)
              (by rw [hprogP]; exact hsegP.2.1), ?_⟩
          refine
            { pendingV := hrel.pendingV
              pendingP := hrel.pendingP
              hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
                segV.reads sV.mem, segV.writes sV.mem, rfl,
                by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
                fun q hq => by
                  rw [code, hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                  simp only [Set.empty_union, Set.union_empty, Set.mem_singleton_iff] at hq
                  exact hq⟩)
              mem_nonlocal := hrel.mem_nonlocal
              thread_phase := fun pe' bx' t' => by
                by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                · dsimp only; rw [heq, Function.update_self, Function.update_self]
                  rw [hprogV, hprogP]
                  change ThreadPhase _ _ _ _ _ _ _
                    ((programVerbatim sa.worker sa.signalRegion).next (.ok vq) sV.mem).cursor
                    ((programWithP2P sa.worker sa.signalRegion).next (.ok pq) sP.mem).cursor
                  rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                  simp only [Next.cursor]
                  obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                  have : bx' = bx := Fin.ext hbxEq; subst this
                  have : t' = t := Fin.ext htEq; subst this
                  exact .waitingLoad j off hrk hoff
                · simp only [Function.update_of_ne heq]
                  exact hrel.thread_phase pe' bx' t'
              other_none := fun a' ha' => by
                have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
        · have hcutV' : cutAfterVerbatim sa.worker vq sa.signalRegion (vq.vframe sV.mem) =
              .ok (.emitGroup ⟨ag, .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain,
                .store cell⟩ []
                fun _ => .ok (if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
                  vCursorAt numBlocks block_M threads pe bx t (2 * j + 2) none
                else vCursorFence numBlocks block_M threads pe bx t)) := by
            rw [hcutEq.1, hokV, hag]; simp [PutCut.shift, dstAddr, blockIndex]
          have hcutP' : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) =
              .ok (.emitGroup ⟨ag, .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain,
                .store cell⟩ []
                fun _ => .ok (if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
                  pCursorAt numBlocks block_M threads pe bx (2 * j + 2) none
                else pCursorFence numBlocks block_M threads pe bx)) := by
            rw [hcutPmem, hcutEq.2, hokP, hag]; simp [PutCut.shift, dstAddr, blockIndex]
          have hsegV := seg_step_verbatim_of heffV.1 rfl heffV.2.1 heffV.2.2 hcutV'
          have hsegP := seg_step_p2p_of heffP.1 rfl heffP.2.1 heffP.2.2 hcutP'
          rw [code, hprogV, hsegV.2.1] at success
          have hmemEq : sV.mem = memV' := Option.some.inj success
          subst hmemEq
          have hreadsV := cutAfterVerbatimReads_getBlock numBlocks block_M threads pe bx t (2 * j + 1) val sV.mem
          refine ⟨_, Dist.step.segment (l := lP) (s := sP) (a := ag) (pc := .ok pq)
              (seg := (lP.program ag).segment (.ok pq)) (mem := sP.mem)
              (by assumption) rfl (by rw [hprogP, hsegP.1, ScaleArgs.worker_agent, hag])
              (fun p hp => by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1] at hp; simp at hp)
              (by rw [hprogP]; exact hsegP.2.1), ?_⟩
          refine
            { pendingV := hrel.pendingV
              pendingP := hrel.pendingP
              hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
                segV.reads sV.mem, segV.writes sV.mem, rfl,
                by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
                fun q hq => by
                  rw [code, hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                  simp only [Set.empty_union, Set.union_empty, Set.mem_singleton_iff] at hq
                  exact hq⟩)
              mem_nonlocal := hrel.mem_nonlocal
              thread_phase := fun pe' bx' t' => by
                by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                · dsimp only; rw [heq, Function.update_self, Function.update_self]
                  rw [hprogV, hprogP]
                  change ThreadPhase _ _ _ _ _ _ _
                    ((programVerbatim sa.worker sa.signalRegion).next (.ok vq) sV.mem).cursor
                    ((programWithP2P sa.worker sa.signalRegion).next (.ok pq) sP.mem).cursor
                  rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                  simp only [Next.cursor]
                  obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                  have : bx' = bx := Fin.ext hbxEq; subst this
                  have : t' = t := Fin.ext htEq; subst this
                  exact .waitingStore j off cell hrk hoff
                · simp only [Function.update_of_ne heq]
                  exact hrel.thread_phase pe' bx' t'
              other_none := fun a' ha' => by
                have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
      | readyFence hrk =>
        let vq := vCursorFence numBlocks block_M threads pe bx t
        let pq := pCursorFence numBlocks block_M threads pe bx
        have heffV := empty_effect_verbatim (ctx := sa.worker) (p := vq) rfl rfl sV.mem
        have heffP := empty_effect_p2p' (ctx := sa.worker) (p := pq) rfl rfl sP.mem
        have hcutV : cutAfterVerbatim sa.worker vq sa.signalRegion (vq.vframe sV.mem) =
            .ok (.emitGroup ⟨ag, .fence .plain, .noValue⟩ []
              fun _ => .ok (vCursorDone numBlocks block_M threads pe bx t)) := by
          simp [cutAfterVerbatim, restWithP2P, vq, vCursorFence, vCursorDone, verbatimPostPrefixCursor,
            promotedFenceSysStmt, siteWithP2P, resolveCutVerbatim, resolveCutWithP2P,
            Cursor.resolveFenceSys, VerbatimCursor.start, Cursor.start,
            VerbatimCursor.vframe, Cursor.frame, ScaleArgs.worker_agent, hag]
          rfl
        have hcutP : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) =
            .ok (.emitGroup ⟨ag, .fence .plain, .noValue⟩ []
              fun _ => .ok (pCursorDone numBlocks block_M threads pe bx)) := by
          simp [cutAfterWithP2P, restWithP2P, pq, pCursorFence, pCursorDone, postPrefixCursor,
            promotedFenceSysStmt, siteWithP2P, resolveCutWithP2P, Cursor.resolveFenceSys,
            Cursor.start, Cursor.frame, ScaleArgs.worker_agent, hag]
          rfl
        have hsegV := seg_step_verbatim_of heffV.1 rfl heffV.2.1 heffV.2.2 hcutV
        have hsegP := seg_step_p2p_of heffP.1 rfl heffP.2.1 heffP.2.2 hcutP
        rw [code, hprogV, hsegV.2.1] at success
        have hmemEq : sV.mem = memV' := Option.some.inj success
        subst hmemEq
        have hreadsV : cutAfterVerbatimReads vq (vq.vframe sV.mem) = ∅ := rfl
        refine ⟨_, Dist.step.segment (l := lP) (s := sP) (a := ag) (pc := .ok pq)
            (seg := (lP.program ag).segment (.ok pq)) (mem := sP.mem)
            (by assumption) rfl (by rw [hprogP, hsegP.1, ScaleArgs.worker_agent, hag])
            (fun p hp => by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1] at hp; simp at hp)
            (by rw [hprogP]; exact hsegP.2.1), ?_⟩
        refine
          { pendingV := hrel.pendingV
            pendingP := hrel.pendingP
            hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
              segV.reads sV.mem, segV.writes sV.mem, rfl,
              by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
              fun q hq => by
                rw [code, hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                simp at hq⟩)
            mem_nonlocal := hrel.mem_nonlocal
            thread_phase := fun pe' bx' t' => by
              by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
              · dsimp only; rw [heq, Function.update_self, Function.update_self]
                rw [hprogV, hprogP]
                change ThreadPhase _ _ _ _ _ _ _
                  ((programVerbatim sa.worker sa.signalRegion).next (.ok vq) sV.mem).cursor
                  ((programWithP2P sa.worker sa.signalRegion).next (.ok pq) sP.mem).cursor
                rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                simp only [Next.cursor]
                obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                have : bx' = bx := Fin.ext hbxEq; subst this
                have : t' = t := Fin.ext htEq; subst this
                exact .waitingFence hrk
              · simp only [Function.update_of_ne heq]
                exact hrel.thread_phase pe' bx' t'
            other_none := fun a' ha' => by
              have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
              simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
      | readyDone hrk =>
        let vq := vCursorDone numBlocks block_M threads pe bx t
        let pq := pCursorDone numBlocks block_M threads pe bx
        have heffV := empty_effect_verbatim (ctx := sa.worker) (p := vq) rfl rfl sV.mem
        have heffP := empty_effect_p2p' (ctx := sa.worker) (p := pq) rfl rfl sP.mem
        have hcutV : cutAfterVerbatim sa.worker vq sa.signalRegion (vq.vframe sV.mem) = .ok .finish := rfl
        have hcutP : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) = .ok .finish := rfl
        have hsegV := seg_step_verbatim_of heffV.1 rfl heffV.2.1 heffV.2.2 hcutV
        have hsegP := seg_step_p2p_of heffP.1 rfl heffP.2.1 heffP.2.2 hcutP
        rw [code, hprogV, hsegV.2.1] at success
        have hmemEq : sV.mem = memV' := Option.some.inj success
        subst hmemEq
        have hreadsV : cutAfterVerbatimReads vq (vq.vframe sV.mem) = ∅ := rfl
        refine ⟨_, Dist.step.segment (l := lP) (s := sP) (a := ag) (pc := .ok pq)
            (seg := (lP.program ag).segment (.ok pq)) (mem := sP.mem)
            (by assumption) rfl (by rw [hprogP, hsegP.1, ScaleArgs.worker_agent, hag])
            (fun p hp => by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1] at hp; simp at hp)
            (by rw [hprogP]; exact hsegP.2.1), ?_⟩
        refine
          { pendingV := hrel.pendingV
            pendingP := hrel.pendingP
            hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
              segV.reads sV.mem, segV.writes sV.mem, rfl,
              by rw [hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
              fun q hq => by
                rw [code, hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                simp at hq⟩)
            mem_nonlocal := hrel.mem_nonlocal
            thread_phase := fun pe' bx' t' => by
              by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
              · dsimp only; rw [heq, Function.update_self, Function.update_self]
                rw [hprogV, hprogP]
                change ThreadPhase _ _ _ _ _ _ _
                  ((programVerbatim sa.worker sa.signalRegion).next (.ok vq) sV.mem).cursor
                  ((programWithP2P sa.worker sa.signalRegion).next (.ok pq) sP.mem).cursor
                rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                simp only [Next.cursor]
                obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                have : bx' = bx := Fin.ext hbxEq; subst this
                have : t' = t := Fin.ext htEq; subst this
                exact .finished hrk
              · simp only [Function.update_of_ne heq]
                exact hrel.thread_phase pe' bx' t'
            other_none := fun a' ha' => by
              have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
              simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
  | @fire a hd tl kV finalV valsV atPC owned events =>
    cases hthA : p2pThreads numBlocks block_M threads a with
    | none =>
      rw [(hrel.other_none a hthA).1] at atPC; cases atPC
    | some sa =>
      obtain ⟨pe, bx, t, rfl⟩ := (p2pThreads_some_iff numBlocks block_M threads a).mp ⟨sa, hthA⟩
      set ag := p2pThreadAgent pe bx.val t.val
      have hph := hrel.thread_phase pe bx t
      rw [atPC] at hph
      have htrEq : sV.trace = sP.trace := historyRel_trace hrel.hist
      generalize hpcP : sP.pc ag = cP at hph
      cases hph with
      | waitingLoad j off hrk hoff =>
        cases events with
        | cons hacc havail _ hfire hrest =>
          cases hrest
          cases hfire with
          | load =>
            set srcA := srcAddr (peer pe) (blockIndex block_M bx.val off)
            have hcellEq : sV.mem.cell srcA = sP.mem.cell srcA :=
              hrel.mem_nonlocal srcA (global_notRankLocal _ _ _)
            let em : Emission := ⟨ag, .access .load srcA .plain, .noValue⟩
            have hfgP : FireGroup lP ag sP.toMachine [em]
                ⟨sP.mem, sP.history ++ [.issued ag em], sP.pending⟩ [some (sP.mem.cell srcA)] := by
              refine FireGroup.cons hacc ?_ ?_ (Fire.load _ _ _) (FireGroup.nil _)
              · rw [← htrEq]; exact havail
              · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hrel.pendingP] at ho <;> cases ho
            refine ⟨_, Dist.step.fire (l := lP) (s := sP) (a := ag) hpcP owned hfgP, ?_⟩
            refine
              { pendingV := hrel.pendingV
                pendingP := hrel.pendingP
                hist := historyRel_append_one hrel.hist (Or.inr ⟨ag, em, rfl, rfl,
                  (fun _ hc => by cases hc),
                  (fun _ p _ hp => by
                    simp only [em, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
                    rcases hp with ⟨_, rfl, _⟩; exact global_notRankLocal _ _ _),
                  rfl, (fun _ _ hc => by cases hc)⟩)
                mem_nonlocal := hrel.mem_nonlocal
                thread_phase := fun pe' bx' t' => by
                  by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                  · dsimp only; rw [heq, Function.update_self, Function.update_self]
                    simp only [PutCut.loadResult, ← hcellEq]
                    obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                    have : bx' = bx := Fin.ext hbxEq; subst this
                    have : t' = t := Fin.ext htEq; subst this
                    cases PutCut.toScalar (sV.mem.cell srcA) with
                    | some v => exact .readyGetBlock (2 * j + 1) (some v) hrk
                    | none => exact .blocked _ _ hrk
                  · simp only [Function.update_of_ne heq]
                    exact hrel.thread_phase pe' bx' t'
                other_none := fun a' ha' => by
                  have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                  simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
      | waitingStore j off cell hrk hoff =>
        cases events with
        | cons hacc havail _ hfire hrest =>
          cases hrest
          cases hfire with
          | store =>
            set dstA := dstAddr pe (blockIndex block_M bx.val off)
            let em : Emission := ⟨ag, .access .store dstA .plain, .store cell⟩
            have hfgP : FireGroup lP ag sP.toMachine [em]
                ⟨w.put sP.mem dstA cell, sP.history ++ [.issued ag em], sP.pending⟩ [none] := by
              refine FireGroup.cons hacc ?_ ?_ (Fire.store _ _ _ _) (FireGroup.nil _)
              · rw [← htrEq]; exact havail
              · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hrel.pendingP] at ho <;> cases ho
            refine ⟨_, Dist.step.fire (l := lP) (s := sP) (a := ag) hpcP owned hfgP, ?_⟩
            refine
              { pendingV := hrel.pendingV
                pendingP := hrel.pendingP
                hist := historyRel_append_one hrel.hist (Or.inr ⟨ag, em, rfl, rfl,
                  (fun _ hc => by cases hc),
                  (fun _ p _ hp => by
                    simp only [em, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
                    rcases hp with ⟨_, rfl, _⟩; exact global_notRankLocal _ _ _),
                  rfl, (fun c m hc => by
                    simp only [em, Event.releaseOf?, AccessKind.writes, ↓reduceIte,
                      Option.some.injEq, Prod.mk.injEq] at hc
                    exact ⟨dstA, hc.1.symm, global_notRankLocal _ _ _⟩)⟩)
                mem_nonlocal := fun q hnl => by
                  have hcellsV : lV.cells = w := rfl
                  dsimp only; rw [hcellsV]
                  by_cases hq : q = dstA
                  · subst hq; simp [w.read_same]
                  · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq]
                    exact hrel.mem_nonlocal q hnl
                thread_phase := fun pe' bx' t' => by
                  have hrkPres : (w.put sV.mem dstA cell).cell (rankLocalAddr ⟨pe'.val, [bx'.val]⟩ t'.val) =
                      sV.mem.cell (rankLocalAddr ⟨pe'.val, [bx'.val]⟩ t'.val) :=
                    w.read_other _ _ _ _ (rankLocalAddr_ne_dstAddr _ _ _ _)
                  by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                  · dsimp only; rw [heq, Function.update_self, Function.update_self]
                    have hcellsV : lV.cells = w := rfl
                    rw [hcellsV]
                    obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                    have : bx' = bx := Fin.ext hbxEq; subst this
                    have : t' = t := Fin.ext htEq; subst this
                    split
                    · exact .readyGetBlock (2 * j + 2) none (hrkPres.trans hrk)
                    · exact .readyFence (hrkPres.trans hrk)
                  · have hcellsV : lV.cells = w := rfl
                    dsimp only; rw [Function.update_of_ne heq, Function.update_of_ne heq, hcellsV]
                    exact threadPhase_pres_mem (hrel.thread_phase pe' bx' t') hrkPres
                other_none := fun a' ha' => by
                  have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                  simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
      | waitingFence hrk =>
        cases events with
        | cons hacc havail _ hfire hrest =>
          cases hrest
          cases hfire with
          | fence =>
            let em : Emission := ⟨ag, .fence .plain, .noValue⟩
            have hfgP : FireGroup lP ag sP.toMachine [em]
                ⟨sP.mem, sP.history ++ [.issued ag em], sP.pending⟩ [none] := by
              refine FireGroup.cons hacc ?_ ?_ (Fire.fence _ _) (FireGroup.nil _)
              · rw [← htrEq]; exact havail
              · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hrel.pendingP] at ho <;> cases ho
            refine ⟨_, Dist.step.fire (l := lP) (s := sP) (a := ag) hpcP owned hfgP, ?_⟩
            refine
              { pendingV := hrel.pendingV
                pendingP := hrel.pendingP
                hist := historyRel_append_one hrel.hist (Or.inr ⟨ag, em, rfl, rfl,
                  (fun _ hc => by cases hc),
                  (fun _ _ _ hp => by simp [em, Event.accesses] at hp),
                  rfl, (fun _ _ hc => by cases hc)⟩)
                mem_nonlocal := hrel.mem_nonlocal
                thread_phase := fun pe' bx' t' => by
                  by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                  · dsimp only; rw [heq, Function.update_self, Function.update_self]
                    obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                    have : bx' = bx := Fin.ext hbxEq; subst this
                    have : t' = t := Fin.ext htEq; subst this
                    exact .readyDone hrk
                  · simp only [Function.update_of_ne heq]
                    exact hrel.thread_phase pe' bx' t'
                other_none := fun a' ha' => by
                  have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                  simp [Function.update_of_ne hne, hrel.other_none a' ha'] }

/-- Single-step backward simulation (`p2pGenLaunch` → `p2pVerbatimLaunch`). -/
private theorem step_backward {numBlocks block_M threads : Nat} {w : CellWrites} {init : DistState}
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2 ^ 31)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2)
    {sV : Config (Except String VerbatimCursor)} {sP sP' : Config (Except String Cursor)}
    {ch : Choice}
    (hrel : ConfigRel numBlocks block_M threads sV sP)
    (hstep : Dist.step (p2pGenLaunch numBlocks block_M threads w init) sP ch sP') :
    ∃ sV', Dist.step (p2pVerbatimLaunch numBlocks block_M threads w init) sV ch sV' ∧
      ConfigRel numBlocks block_M threads sV' sP' := by
  set lV := p2pVerbatimLaunch numBlocks block_M threads w init
  set lP := p2pGenLaunch numBlocks block_M threads w init
  cases hstep with
  | deliver at_ _ _ _ _ _ _ =>
    rw [hrel.pendingP] at at_
    exact (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _) at_.symm).elim
  | @segment a pcP segP memP' atPC code owner _ success =>
    cases hthA : p2pThreads numBlocks block_M threads a with
    | none =>
      rw [(hrel.other_none a hthA).2] at atPC; cases atPC
    | some sa =>
      obtain ⟨pe, bx, t, rfl⟩ := (p2pThreads_some_iff numBlocks block_M threads a).mp ⟨sa, hthA⟩
      have hsa : sa = p2pScaleArgs numBlocks block_M threads pe bx t :=
        Option.some.inj (hthA.symm.trans (p2pThreads_at numBlocks block_M threads pe bx t))
      subst hsa
      let sa := p2pScaleArgs numBlocks block_M threads pe bx t
      set ag := p2pThreadAgent pe bx.val t.val
      have hag : sa.threadAgent = ag := p2pScaleArgs_threadAgent numBlocks block_M threads pe bx t
      have hprogV : lV.program ag = programVerbatim sa.worker sa.signalRegion := by
        dsimp only [lV, p2pVerbatimLaunch, boundLaunchVerbatim]
        rw [hthA]
        simp [sa, hag]
      have hprogP : lP.program ag = programWithP2P sa.worker sa.signalRegion := by
        dsimp only [lP, p2pGenLaunch, boundLaunchWithP2P, bindLaunchR, threadLaunchWithP2P]
        rw [hthA]
        simp [sa, hag]
      have hph := hrel.thread_phase pe bx t
      rw [atPC] at hph
      have haccLocal : AccessibleAt lV.symm ag (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val) :=
        (localU64Addr_accessibleAt_iff lV.symm ag _ _ _).mpr ⟨t.val / 32, rfl⟩
      have hnotInFl := historyRel_not_inFlight_V hrel.hist (rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val)
      generalize hpcV : sV.pc ag = cV at hph
      cases hph with
      | blocked eV eP _ =>
        rw [code, hprogP] at success
        simp [programWithP2P] at success
      | start =>
        have hpreV := p2pVerbatimLaunch_start_prefix numBlocks block_M threads pe bx t w init hnb hth hranks
        have hpreP := p2pGenLaunch_start_prefix numBlocks block_M threads pe bx t w init hnb hth hranks
        let v0 := verbatimStartCursor numBlocks block_M threads pe bx
        let p0 := startCursor numBlocks block_M threads pe bx
        let rAddr := rankLocalAddr ⟨pe.val, [bx.val]⟩ t.val
        let memW := writeLocalCell ⟨pe.val, [bx.val]⟩ (t.val / 32) t.val rAddr rfl (u64Cell pe.val) sV.mem
        have hrkW : memW.cell rAddr = u64Cell pe.val := writeLocalCell_cell_eq _ _ _ _ _ _ _
        have hcutEq := getBlock_step_eval_pair numBlocks block_M threads pe bx t 0 none memW hb halign hlim hrkW
        have hcutV0 : cutAfterVerbatim sa.worker v0 sa.signalRegion
            ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW) =
            cutAfterVerbatim sa.worker (vCursorAt numBlocks block_M threads pe bx t 0 none) sa.signalRegion
              ((vCursorAt numBlocks block_M threads pe bx t 0 none).vframe memW) := by
          unfold cutAfterVerbatim
          have hr1 : restWithP2P v0.toCursor = [verbatimGetBlockStmt, promotedFenceSysStmt] := rfl
          have hr2 : restWithP2P (vCursorAt numBlocks block_M threads pe bx t 0 none).toCursor =
              [verbatimGetBlockStmt, promotedFenceSysStmt] := rfl
          rw [hr1, hr2]
          dsimp only [v0, verbatimStartCursor, vCursorAt]
          unfold resolveCutVerbatim verbatimGetBlockStmt resolveGetBlockVerbatim
          have hcl : PutCut.clear (PutCut.bind 0 none (PutCut.clear
              (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names)) =
              PutCut.clear (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names := rfl
          have hst : PutCut.stepOf (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names = .ok 0 := rfl
          have hst' : PutCut.stepOf (PutCut.bind 0 none (PutCut.clear
              (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names)) = .ok 0 := rfl
          have hvl : (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names.lookup PutCut.valueName = none := rfl
          have hvl' : (PutCut.bind 0 none (PutCut.clear
              (verbatimPostPrefixCursor numBlocks block_M threads pe bx t).names)).lookup PutCut.valueName = none := rfl
          have hgp := getBlockPlanVerbatim_congr_cursor
            (VerbatimCursor.start ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW)
              [promotedFenceSysStmt] []).putDone
            (VerbatimCursor.start ((vCursorAt numBlocks block_M threads pe bx t 0 none).vframe memW)
              [promotedFenceSysStmt] []).putDone
            memW sa.worker.agent verbatimGetBlockArgs
            (by simp [VerbatimCursor.putDone, Cursor.putDone, VerbatimCursor.start, Cursor.start,
              VerbatimCursor.vframe, Cursor.frame, vCursorAt, hcl]) rfl rfl rfl
          have hnx : (VerbatimCursor.start ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW)
              [promotedFenceSysStmt] []).putNext (.invoke `T.get_block verbatimGetBlockArgs) =
            (VerbatimCursor.start ((vCursorAt numBlocks block_M threads pe bx t 0 none).vframe memW)
              [promotedFenceSysStmt] []).putNext (.invoke `T.get_block verbatimGetBlockArgs) := by
            funext k' v'; simp [VerbatimCursor.putNext, Cursor.putNext, VerbatimCursor.start,
              Cursor.start, VerbatimCursor.vframe, Cursor.frame, vCursorAt, hcl]
          have hdn : (VerbatimCursor.start ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW)
              [promotedFenceSysStmt] []).putDone =
            (VerbatimCursor.start ((vCursorAt numBlocks block_M threads pe bx t 0 none).vframe memW)
              [promotedFenceSysStmt] []).putDone := by
            simp [VerbatimCursor.putDone, Cursor.putDone, VerbatimCursor.start, Cursor.start,
              VerbatimCursor.vframe, Cursor.frame, vCursorAt, hcl]
          rw [ScaleArgs.worker_agent, hag] at hgp ⊢
          dsimp only [ag, p2pThreadAgent] at hgp ⊢
          simp only [VerbatimCursor.start, Cursor.start, VerbatimCursor.vframe, Cursor.frame,
            vCursorAt] at hgp hnx hdn ⊢
          rw [hgp, hnx, hdn, hst, hst', hvl, hvl']
          rfl
        have hcutP0 : cutAfterWithP2P sa.worker p0 sa.signalRegion
            ((postPrefixCursor numBlocks block_M threads pe bx).frame sP.mem) =
            cutAfterWithP2P sa.worker (pCursorAt numBlocks block_M threads pe bx 0 none) sa.signalRegion
              ((pCursorAt numBlocks block_M threads pe bx 0 none).frame (.single default)) := by
          have hmemP : cutAfterWithP2P sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame sP.mem) =
              cutAfterWithP2P sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default)) :=
            cutAfterWithP2P_memory sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default)) sP.mem
          rw [hmemP]
          unfold cutAfterWithP2P
          have hr1 : restWithP2P p0 = [promotedGetBlockStmt, promotedFenceSysStmt] := rfl
          have hr2 : restWithP2P (pCursorAt numBlocks block_M threads pe bx 0 none) =
              [promotedGetBlockStmt, promotedFenceSysStmt] := rfl
          rw [hr1, hr2]
          dsimp only [p0, startCursor, pCursorAt]
          have hterm : (postPrefixCursor numBlocks block_M threads pe bx).terminal = none := rfl
          have hsig0 : (postPrefixCursor numBlocks block_M threads pe bx).signals = [] := rfl
          rw [hterm, hsig0]
          dsimp only
          rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock, resolveCutWithP2P_getBlock]
          unfold Cursor.resolveGetBlock
          have hcl : PutCut.clear (PutCut.bind 0 none (PutCut.clear
              (postPrefixCursor numBlocks block_M threads pe bx).names)) =
              PutCut.clear (postPrefixCursor numBlocks block_M threads pe bx).names := rfl
          have hgp := Cursor.getBlockPlan_congr
            (q := (Cursor.start ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default))
              [promotedFenceSysStmt] []).putDone)
            (q' := (Cursor.start ((pCursorAt numBlocks block_M threads pe bx 0 none).frame (.single default))
              [promotedFenceSysStmt] []).putDone)
            sa.worker.agent promotedGetBlockArgs
            (by simp [Cursor.putDone, Cursor.start, Cursor.frame, pCursorAt, hcl]) rfl rfl
          have hnx : (Cursor.start ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default))
              [promotedFenceSysStmt] []).putNext (.invoke `T.get_block promotedGetBlockArgs) =
            (Cursor.start ((pCursorAt numBlocks block_M threads pe bx 0 none).frame (.single default))
              [promotedFenceSysStmt] []).putNext (.invoke `T.get_block promotedGetBlockArgs) := by
            funext k' v'; simp [Cursor.putNext, Cursor.start, Cursor.frame, pCursorAt, hcl]
          have hdn : (Cursor.start ((postPrefixCursor numBlocks block_M threads pe bx).frame (.single default))
              [promotedFenceSysStmt] []).putDone =
            (Cursor.start ((pCursorAt numBlocks block_M threads pe bx 0 none).frame (.single default))
              [promotedFenceSysStmt] []).putDone := by
            simp [Cursor.putDone, Cursor.start, Cursor.frame, pCursorAt, hcl]
          have hst : PutCut.stepOf (postPrefixCursor numBlocks block_M threads pe bx).names = .ok 0 := rfl
          have hst' : PutCut.stepOf (PutCut.bind 0 none (PutCut.clear
              (postPrefixCursor numBlocks block_M threads pe bx).names)) = .ok 0 := rfl
          have hvl : (postPrefixCursor numBlocks block_M threads pe bx).names.lookup PutCut.valueName = none := rfl
          have hvl' : (PutCut.bind 0 none (PutCut.clear
              (postPrefixCursor numBlocks block_M threads pe bx).names)).lookup PutCut.valueName = none := rfl
          rw [ScaleArgs.worker_agent, hag] at hgp ⊢
          dsimp only [ag, p2pThreadAgent] at hgp ⊢
          simp only [Cursor.start, Cursor.frame, pCursorAt] at hgp hnx hdn ⊢
          rw [hgp, hnx, hdn, hst, hst', hvl, hvl']
          rfl
        rcases getBlockCut_step_cases sa.threadAgent
            { src := srcAddr (peer pe) (blockIndex block_M bx.val 0)
              dst := dstAddr pe (blockIndex block_M bx.val 0)
              size := block_M }
            (GetBlockCut.elems threads 4 block_M t.val) 0 none
            (fun k' v' => vCursorAt numBlocks block_M threads pe bx t k' v')
            (vCursorFence numBlocks block_M threads pe bx t)
            (fun k' v' => pCursorAt numBlocks block_M threads pe bx k' v')
            (pCursorFence numBlocks block_M threads pe bx) with
          ⟨err, _, herrP⟩ | ⟨j, off, hj0, hoff, hokV, hokP⟩ | ⟨j, _, _, hj1, _, _, _⟩
        · have herrP' : cutAfterWithP2P sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame sP.mem) = .error err := by
            rw [hcutP0, hcutEq.2, herrP]
          have hfail := seg_fail_p2p (hpreP.2.1 sP.mem) herrP'
          rw [code, hprogP, hfail] at success; cases success
        · have hjz : j = 0 := by omega
          subst hjz
          have hcutV' : cutAfterVerbatim sa.worker v0 sa.signalRegion
              ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW) =
              .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
                .noValue⟩ [] (PutCut.loadResult fun mv => vCursorAt numBlocks block_M threads pe bx t 1 mv)) := by
            rw [hcutV0, hcutEq.1, hokV, hag]
            simp [PutCut.shift, srcAddr, blockIndex]
          have hcutP' : cutAfterWithP2P sa.worker p0 sa.signalRegion
              ((postPrefixCursor numBlocks block_M threads pe bx).frame sP.mem) =
              .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
                .noValue⟩ [] (PutCut.loadResult fun mv => pCursorAt numBlocks block_M threads pe bx 1 mv)) := by
            rw [hcutP0, hcutEq.2, hokP, hag]
            simp [PutCut.shift, srcAddr, blockIndex]
          have hsegV := seg_step_verbatim_of (hpreV.2.1 sV.mem) rfl (hpreV.2.2.1 sV.mem).1
            (hpreV.2.2.1 sV.mem).2 hcutV'
          have hsegP := seg_step_p2p_of (hpreP.2.1 sP.mem) rfl (hpreP.2.2.1 sP.mem).1
            (hpreP.2.2.1 sP.mem).2 hcutP'
          rw [code, hprogP, hsegP.2.1] at success
          have hmemEq : sP.mem = memP' := Option.some.inj success
          subst hmemEq
          have hreadsV : cutAfterVerbatimReads v0
              ((verbatimPostPrefixCursor numBlocks block_M threads pe bx t).vframe memW) = {rAddr} :=
            cutAfterVerbatimReads_start numBlocks block_M threads pe bx t memW
          refine ⟨_, Dist.step.segment (l := lV) (s := sV) (a := ag) (pc := .ok v0)
              (seg := (lV.program ag).segment (.ok v0)) (mem := memW)
              (by assumption) rfl (by rw [hprogV, hsegV.1, ScaleArgs.worker_agent, hag])
              (fun p hp => by
                rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hp
                simp only [rAddr, Set.empty_union, Set.union_self, Set.mem_singleton_iff] at hp
                subst hp; exact ⟨haccLocal, hnotInFl⟩)
              (by rw [hprogV]; exact hsegV.2.1), ?_⟩
          refine
            { pendingV := hrel.pendingV
              pendingP := hrel.pendingP
              hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
                ((lV.program ag).segment (.ok v0)).reads sV.mem,
                ((lV.program ag).segment (.ok v0)).writes sV.mem, rfl,
                by rw [code, hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
                fun q hq => by
                  rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                  simp only [rAddr, Set.empty_union, Set.union_self, Set.mem_singleton_iff] at hq
                  exact hq⟩)
              mem_nonlocal := fun q hnl => by
                rw [writeLocalCell_cell_ne _ _ _ _ _ _ _ (hnl ⟨pe.val, [bx.val]⟩ t.val)]
                exact hrel.mem_nonlocal q hnl
              thread_phase := fun pe' bx' t' => by
                by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                · dsimp only [v0, p0]; rw [heq, Function.update_self, Function.update_self]
                  rw [hprogV, hprogP]; dsimp only [sa]
                  rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                  simp only [Next.cursor]
                  obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                  have : bx' = bx := Fin.ext hbxEq; subst this
                  have : t' = t := Fin.ext htEq; subst this
                  exact .waitingLoad 0 off hrkW hoff
                · simp only [Function.update_of_ne heq]
                  apply threadPhase_pres_mem (hrel.thread_phase pe' bx' t')
                  apply writeLocalCell_cell_ne
                  intro haddr
                  obtain ⟨hc, ht'⟩ := rankLocalAddr_inj haddr
                  have ⟨hpeV, hpidV⟩ := Cta.mk.inj hc
                  have hpe' : pe' = pe := Fin.ext hpeV
                  have hbx' : bx'.val = bx.val := (List.cons.inj hpidV).1
                  exact heq (by subst hpe'; rw [hbx', ht'])
              other_none := fun a' ha' => by
                have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
        · omega
      | readyGetBlock k val hrk =>
        let vq := vCursorAt numBlocks block_M threads pe bx t k val
        let pq := pCursorAt numBlocks block_M threads pe bx k val
        have heffV := empty_effect_verbatim (ctx := sa.worker) (p := vq) rfl rfl sV.mem
        have heffP := empty_effect_p2p' (ctx := sa.worker) (p := pq) rfl rfl sP.mem
        have hcutEq := getBlock_step_eval_pair numBlocks block_M threads pe bx t k val sV.mem
          hb halign hlim hrk
        have hcutPmem : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) =
            cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame (.single default)) := rfl
        rcases getBlockCut_step_cases sa.threadAgent
            { src := srcAddr (peer pe) (blockIndex block_M bx.val 0)
              dst := dstAddr pe (blockIndex block_M bx.val 0)
              size := block_M }
            (GetBlockCut.elems threads 4 block_M t.val) k val
            (fun k' v' => vCursorAt numBlocks block_M threads pe bx t k' v')
            (vCursorFence numBlocks block_M threads pe bx t)
            (fun k' v' => pCursorAt numBlocks block_M threads pe bx k' v')
            (pCursorFence numBlocks block_M threads pe bx) with
          ⟨err, _, herrP⟩ | ⟨j, off, rfl, hoff, hokV, hokP⟩ | ⟨j, off, cell, rfl, hoff, hokV, hokP⟩
        · rw [← hcutEq.2, ← hcutPmem] at herrP
          have hfail := seg_fail_p2p heffP.1 herrP
          rw [code, hprogP, hfail] at success; cases success
        · have hcutV' : cutAfterVerbatim sa.worker vq sa.signalRegion (vq.vframe sV.mem) =
              .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
                .noValue⟩ [] (PutCut.loadResult fun mv => vCursorAt numBlocks block_M threads pe bx t (2 * j + 1) mv)) := by
            rw [hcutEq.1, hokV, hag]; simp [PutCut.shift, srcAddr, blockIndex]
          have hcutP' : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) =
              .ok (.emitGroup ⟨ag, .access .load (srcAddr (peer pe) (blockIndex block_M bx.val off)) .plain,
                .noValue⟩ [] (PutCut.loadResult fun mv => pCursorAt numBlocks block_M threads pe bx (2 * j + 1) mv)) := by
            rw [hcutPmem, hcutEq.2, hokP, hag]; simp [PutCut.shift, srcAddr, blockIndex]
          have hsegV := seg_step_verbatim_of heffV.1 rfl heffV.2.1 heffV.2.2 hcutV'
          have hsegP := seg_step_p2p_of heffP.1 rfl heffP.2.1 heffP.2.2 hcutP'
          rw [code, hprogP, hsegP.2.1] at success
          have hmemEq : sP.mem = memP' := Option.some.inj success
          subst hmemEq
          have hreadsV := cutAfterVerbatimReads_getBlock numBlocks block_M threads pe bx t (2 * j) val sV.mem
          refine ⟨_, Dist.step.segment (l := lV) (s := sV) (a := ag) (pc := .ok vq)
              (seg := (lV.program ag).segment (.ok vq)) (mem := sV.mem)
              (by assumption) rfl (by rw [hprogV, hsegV.1, ScaleArgs.worker_agent, hag])
              (fun p hp => by
                rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hp
                simp only [Set.empty_union, Set.union_empty, Set.mem_singleton_iff] at hp
                subst hp; exact ⟨haccLocal, hnotInFl⟩)
              (by rw [hprogV]; exact hsegV.2.1), ?_⟩
          refine
            { pendingV := hrel.pendingV
              pendingP := hrel.pendingP
              hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
                ((lV.program ag).segment (.ok vq)).reads sV.mem,
                ((lV.program ag).segment (.ok vq)).writes sV.mem, rfl,
                by rw [code, hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
                fun q hq => by
                  rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                  simp only [Set.empty_union, Set.union_empty, Set.mem_singleton_iff] at hq
                  exact hq⟩)
              mem_nonlocal := hrel.mem_nonlocal
              thread_phase := fun pe' bx' t' => by
                by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                · dsimp only; rw [heq, Function.update_self, Function.update_self]
                  rw [hprogV, hprogP]
                  change ThreadPhase _ _ _ _ _ _ _
                    ((programVerbatim sa.worker sa.signalRegion).next (.ok vq) sV.mem).cursor
                    ((programWithP2P sa.worker sa.signalRegion).next (.ok pq) sP.mem).cursor
                  rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                  simp only [Next.cursor]
                  obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                  have : bx' = bx := Fin.ext hbxEq; subst this
                  have : t' = t := Fin.ext htEq; subst this
                  exact .waitingLoad j off hrk hoff
                · simp only [Function.update_of_ne heq]
                  exact hrel.thread_phase pe' bx' t'
              other_none := fun a' ha' => by
                have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
        · have hcutV' : cutAfterVerbatim sa.worker vq sa.signalRegion (vq.vframe sV.mem) =
              .ok (.emitGroup ⟨ag, .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain,
                .store cell⟩ []
                fun _ => .ok (if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
                  vCursorAt numBlocks block_M threads pe bx t (2 * j + 2) none
                else vCursorFence numBlocks block_M threads pe bx t)) := by
            rw [hcutEq.1, hokV, hag]; simp [PutCut.shift, dstAddr, blockIndex]
          have hcutP' : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) =
              .ok (.emitGroup ⟨ag, .access .store (dstAddr pe (blockIndex block_M bx.val off)) .plain,
                .store cell⟩ []
                fun _ => .ok (if j + 1 < (GetBlockCut.elems threads 4 block_M t.val).length then
                  pCursorAt numBlocks block_M threads pe bx (2 * j + 2) none
                else pCursorFence numBlocks block_M threads pe bx)) := by
            rw [hcutPmem, hcutEq.2, hokP, hag]; simp [PutCut.shift, dstAddr, blockIndex]
          have hsegV := seg_step_verbatim_of heffV.1 rfl heffV.2.1 heffV.2.2 hcutV'
          have hsegP := seg_step_p2p_of heffP.1 rfl heffP.2.1 heffP.2.2 hcutP'
          rw [code, hprogP, hsegP.2.1] at success
          have hmemEq : sP.mem = memP' := Option.some.inj success
          subst hmemEq
          have hreadsV := cutAfterVerbatimReads_getBlock numBlocks block_M threads pe bx t (2 * j + 1) val sV.mem
          refine ⟨_, Dist.step.segment (l := lV) (s := sV) (a := ag) (pc := .ok vq)
              (seg := (lV.program ag).segment (.ok vq)) (mem := sV.mem)
              (by assumption) rfl (by rw [hprogV, hsegV.1, ScaleArgs.worker_agent, hag])
              (fun p hp => by
                rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hp
                simp only [Set.empty_union, Set.union_empty, Set.mem_singleton_iff] at hp
                subst hp; exact ⟨haccLocal, hnotInFl⟩)
              (by rw [hprogV]; exact hsegV.2.1), ?_⟩
          refine
            { pendingV := hrel.pendingV
              pendingP := hrel.pendingP
              hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
                ((lV.program ag).segment (.ok vq)).reads sV.mem,
                ((lV.program ag).segment (.ok vq)).writes sV.mem, rfl,
                by rw [code, hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
                fun q hq => by
                  rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                  simp only [Set.empty_union, Set.union_empty, Set.mem_singleton_iff] at hq
                  exact hq⟩)
              mem_nonlocal := hrel.mem_nonlocal
              thread_phase := fun pe' bx' t' => by
                by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                · dsimp only; rw [heq, Function.update_self, Function.update_self]
                  rw [hprogV, hprogP]
                  change ThreadPhase _ _ _ _ _ _ _
                    ((programVerbatim sa.worker sa.signalRegion).next (.ok vq) sV.mem).cursor
                    ((programWithP2P sa.worker sa.signalRegion).next (.ok pq) sP.mem).cursor
                  rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                  simp only [Next.cursor]
                  obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                  have : bx' = bx := Fin.ext hbxEq; subst this
                  have : t' = t := Fin.ext htEq; subst this
                  exact .waitingStore j off cell hrk hoff
                · simp only [Function.update_of_ne heq]
                  exact hrel.thread_phase pe' bx' t'
              other_none := fun a' ha' => by
                have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
      | readyFence hrk =>
        let vq := vCursorFence numBlocks block_M threads pe bx t
        let pq := pCursorFence numBlocks block_M threads pe bx
        have heffV := empty_effect_verbatim (ctx := sa.worker) (p := vq) rfl rfl sV.mem
        have heffP := empty_effect_p2p' (ctx := sa.worker) (p := pq) rfl rfl sP.mem
        have hcutV : cutAfterVerbatim sa.worker vq sa.signalRegion (vq.vframe sV.mem) =
            .ok (.emitGroup ⟨ag, .fence .plain, .noValue⟩ []
              fun _ => .ok (vCursorDone numBlocks block_M threads pe bx t)) := by
          simp [cutAfterVerbatim, restWithP2P, vq, vCursorFence, vCursorDone, verbatimPostPrefixCursor,
            promotedFenceSysStmt, siteWithP2P, resolveCutVerbatim, resolveCutWithP2P,
            Cursor.resolveFenceSys, VerbatimCursor.start, Cursor.start,
            VerbatimCursor.vframe, Cursor.frame, ScaleArgs.worker_agent, hag]
          rfl
        have hcutP : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) =
            .ok (.emitGroup ⟨ag, .fence .plain, .noValue⟩ []
              fun _ => .ok (pCursorDone numBlocks block_M threads pe bx)) := by
          simp [cutAfterWithP2P, restWithP2P, pq, pCursorFence, pCursorDone, postPrefixCursor,
            promotedFenceSysStmt, siteWithP2P, resolveCutWithP2P, Cursor.resolveFenceSys,
            Cursor.start, Cursor.frame, ScaleArgs.worker_agent, hag]
          rfl
        have hsegV := seg_step_verbatim_of heffV.1 rfl heffV.2.1 heffV.2.2 hcutV
        have hsegP := seg_step_p2p_of heffP.1 rfl heffP.2.1 heffP.2.2 hcutP
        rw [code, hprogP, hsegP.2.1] at success
        have hmemEq : sP.mem = memP' := Option.some.inj success
        subst hmemEq
        have hreadsV : cutAfterVerbatimReads vq (vq.vframe sV.mem) = ∅ := rfl
        refine ⟨_, Dist.step.segment (l := lV) (s := sV) (a := ag) (pc := .ok vq)
            (seg := (lV.program ag).segment (.ok vq)) (mem := sV.mem)
            (by assumption) rfl (by rw [hprogV, hsegV.1, ScaleArgs.worker_agent, hag])
            (fun p hp => by rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hp; simp at hp)
            (by rw [hprogV]; exact hsegV.2.1), ?_⟩
        refine
          { pendingV := hrel.pendingV
            pendingP := hrel.pendingP
            hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
              ((lV.program ag).segment (.ok vq)).reads sV.mem,
              ((lV.program ag).segment (.ok vq)).writes sV.mem, rfl,
              by rw [code, hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
              fun q hq => by
                rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                simp at hq⟩)
            mem_nonlocal := hrel.mem_nonlocal
            thread_phase := fun pe' bx' t' => by
              by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
              · dsimp only; rw [heq, Function.update_self, Function.update_self]
                rw [hprogV, hprogP]
                change ThreadPhase _ _ _ _ _ _ _
                  ((programVerbatim sa.worker sa.signalRegion).next (.ok vq) sV.mem).cursor
                  ((programWithP2P sa.worker sa.signalRegion).next (.ok pq) sP.mem).cursor
                rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                simp only [Next.cursor]
                obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                have : bx' = bx := Fin.ext hbxEq; subst this
                have : t' = t := Fin.ext htEq; subst this
                exact .waitingFence hrk
              · simp only [Function.update_of_ne heq]
                exact hrel.thread_phase pe' bx' t'
            other_none := fun a' ha' => by
              have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
              simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
      | readyDone hrk =>
        let vq := vCursorDone numBlocks block_M threads pe bx t
        let pq := pCursorDone numBlocks block_M threads pe bx
        have heffV := empty_effect_verbatim (ctx := sa.worker) (p := vq) rfl rfl sV.mem
        have heffP := empty_effect_p2p' (ctx := sa.worker) (p := pq) rfl rfl sP.mem
        have hcutV : cutAfterVerbatim sa.worker vq sa.signalRegion (vq.vframe sV.mem) = .ok .finish := rfl
        have hcutP : cutAfterWithP2P sa.worker pq sa.signalRegion (pq.frame sP.mem) = .ok .finish := rfl
        have hsegV := seg_step_verbatim_of heffV.1 rfl heffV.2.1 heffV.2.2 hcutV
        have hsegP := seg_step_p2p_of heffP.1 rfl heffP.2.1 heffP.2.2 hcutP
        rw [code, hprogP, hsegP.2.1] at success
        have hmemEq : sP.mem = memP' := Option.some.inj success
        subst hmemEq
        have hreadsV : cutAfterVerbatimReads vq (vq.vframe sV.mem) = ∅ := rfl
        refine ⟨_, Dist.step.segment (l := lV) (s := sV) (a := ag) (pc := .ok vq)
            (seg := (lV.program ag).segment (.ok vq)) (mem := sV.mem)
            (by assumption) rfl (by rw [hprogV, hsegV.1, ScaleArgs.worker_agent, hag])
            (fun p hp => by rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hp; simp at hp)
            (by rw [hprogV]; exact hsegV.2.1), ?_⟩
        refine
          { pendingV := hrel.pendingV
            pendingP := hrel.pendingP
            hist := historyRel_append_one hrel.hist (Or.inl ⟨pe, bx.val, t.val,
              ((lV.program ag).segment (.ok vq)).reads sV.mem,
              ((lV.program ag).segment (.ok vq)).writes sV.mem, rfl,
              by rw [code, hprogP, hsegP.2.2.1, hsegP.2.2.2.1],
              fun q hq => by
                rw [hprogV, hsegV.2.2.1, hsegV.2.2.2.1, hreadsV] at hq
                simp at hq⟩)
            mem_nonlocal := hrel.mem_nonlocal
            thread_phase := fun pe' bx' t' => by
              by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
              · dsimp only; rw [heq, Function.update_self, Function.update_self]
                rw [hprogV, hprogP]
                change ThreadPhase _ _ _ _ _ _ _
                  ((programVerbatim sa.worker sa.signalRegion).next (.ok vq) sV.mem).cursor
                  ((programWithP2P sa.worker sa.signalRegion).next (.ok pq) sP.mem).cursor
                rw [hsegV.2.2.2.2, hsegP.2.2.2.2]
                simp only [Next.cursor]
                obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                have : bx' = bx := Fin.ext hbxEq; subst this
                have : t' = t := Fin.ext htEq; subst this
                exact .finished hrk
              · simp only [Function.update_of_ne heq]
                exact hrel.thread_phase pe' bx' t'
            other_none := fun a' ha' => by
              have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
              simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
  | @fire a hd tl kP finalP valsP atPC owned events =>
    cases hthA : p2pThreads numBlocks block_M threads a with
    | none =>
      rw [(hrel.other_none a hthA).2] at atPC; cases atPC
    | some sa =>
      obtain ⟨pe, bx, t, rfl⟩ := (p2pThreads_some_iff numBlocks block_M threads a).mp ⟨sa, hthA⟩
      set ag := p2pThreadAgent pe bx.val t.val
      have hph := hrel.thread_phase pe bx t
      rw [atPC] at hph
      have htrEq : sV.trace = sP.trace := historyRel_trace hrel.hist
      generalize hpcV : sV.pc ag = cV at hph
      cases hph with
      | waitingLoad j off hrk hoff =>
        cases events with
        | cons hacc havail _ hfire hrest =>
          cases hrest
          cases hfire with
          | load =>
            set srcA := srcAddr (peer pe) (blockIndex block_M bx.val off)
            have hcellEq : sV.mem.cell srcA = sP.mem.cell srcA :=
              hrel.mem_nonlocal srcA (global_notRankLocal _ _ _)
            let em : Emission := ⟨ag, .access .load srcA .plain, .noValue⟩
            have hfgV : FireGroup lV ag sV.toMachine [em]
                ⟨sV.mem, sV.history ++ [.issued ag em], sV.pending⟩ [some (sV.mem.cell srcA)] := by
              refine FireGroup.cons hacc ?_ ?_ (Fire.load _ _ _) (FireGroup.nil _)
              · rw [htrEq]; exact havail
              · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hrel.pendingV] at ho <;> cases ho
            refine ⟨_, Dist.step.fire (l := lV) (s := sV) (a := ag) hpcV owned hfgV, ?_⟩
            refine
              { pendingV := hrel.pendingV
                pendingP := hrel.pendingP
                hist := historyRel_append_one hrel.hist (Or.inr ⟨ag, em, rfl, rfl,
                  (fun _ hc => by cases hc),
                  (fun _ p _ hp => by
                    simp only [em, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
                    rcases hp with ⟨_, rfl, _⟩; exact global_notRankLocal _ _ _),
                  rfl, (fun _ _ hc => by cases hc)⟩)
                mem_nonlocal := hrel.mem_nonlocal
                thread_phase := fun pe' bx' t' => by
                  by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                  · dsimp only; rw [heq, Function.update_self, Function.update_self]
                    simp only [PutCut.loadResult, ← hcellEq]
                    obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                    have : bx' = bx := Fin.ext hbxEq; subst this
                    have : t' = t := Fin.ext htEq; subst this
                    cases PutCut.toScalar (sV.mem.cell srcA) with
                    | some v => exact .readyGetBlock (2 * j + 1) (some v) hrk
                    | none => exact .blocked _ _ hrk
                  · simp only [Function.update_of_ne heq]
                    exact hrel.thread_phase pe' bx' t'
                other_none := fun a' ha' => by
                  have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                  simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
      | waitingStore j off cell hrk hoff =>
        cases events with
        | cons hacc havail _ hfire hrest =>
          cases hrest
          cases hfire with
          | store =>
            set dstA := dstAddr pe (blockIndex block_M bx.val off)
            let em : Emission := ⟨ag, .access .store dstA .plain, .store cell⟩
            have hfgV : FireGroup lV ag sV.toMachine [em]
                ⟨w.put sV.mem dstA cell, sV.history ++ [.issued ag em], sV.pending⟩ [none] := by
              refine FireGroup.cons hacc ?_ ?_ (Fire.store _ _ _ _) (FireGroup.nil _)
              · rw [htrEq]; exact havail
              · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hrel.pendingV] at ho <;> cases ho
            refine ⟨_, Dist.step.fire (l := lV) (s := sV) (a := ag) hpcV owned hfgV, ?_⟩
            refine
              { pendingV := hrel.pendingV
                pendingP := hrel.pendingP
                hist := historyRel_append_one hrel.hist (Or.inr ⟨ag, em, rfl, rfl,
                  (fun _ hc => by cases hc),
                  (fun _ p _ hp => by
                    simp only [em, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hp
                    rcases hp with ⟨_, rfl, _⟩; exact global_notRankLocal _ _ _),
                  rfl, (fun c m hc => by
                    simp only [em, Event.releaseOf?, AccessKind.writes, ↓reduceIte,
                      Option.some.injEq, Prod.mk.injEq] at hc
                    exact ⟨dstA, hc.1.symm, global_notRankLocal _ _ _⟩)⟩)
                mem_nonlocal := fun q hnl => by
                  have hcellsP : lP.cells = w := rfl
                  dsimp only; rw [hcellsP]
                  by_cases hq : q = dstA
                  · subst hq; simp [w.read_same]
                  · rw [w.read_other _ _ _ _ hq, w.read_other _ _ _ _ hq]
                    exact hrel.mem_nonlocal q hnl
                thread_phase := fun pe' bx' t' => by
                  have hrkPres : (w.put sV.mem dstA cell).cell (rankLocalAddr ⟨pe'.val, [bx'.val]⟩ t'.val) =
                      sV.mem.cell (rankLocalAddr ⟨pe'.val, [bx'.val]⟩ t'.val) :=
                    w.read_other _ _ _ _ (rankLocalAddr_ne_dstAddr _ _ _ _)
                  by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                  · dsimp only; rw [heq, Function.update_self, Function.update_self]
                    obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                    have : bx' = bx := Fin.ext hbxEq; subst this
                    have : t' = t := Fin.ext htEq; subst this
                    split
                    · exact .readyGetBlock (2 * j + 2) none (hrkPres.trans hrk)
                    · exact .readyFence (hrkPres.trans hrk)
                  · simp only [Function.update_of_ne heq]
                    exact threadPhase_pres_mem (hrel.thread_phase pe' bx' t') hrkPres
                other_none := fun a' ha' => by
                  have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                  simp [Function.update_of_ne hne, hrel.other_none a' ha'] }
      | waitingFence hrk =>
        cases events with
        | cons hacc havail _ hfire hrest =>
          cases hrest
          cases hfire with
          | fence =>
            let em : Emission := ⟨ag, .fence .plain, .noValue⟩
            have hfgV : FireGroup lV ag sV.toMachine [em]
                ⟨sV.mem, sV.history ++ [.issued ag em], sV.pending⟩ [none] := by
              refine FireGroup.cons hacc ?_ ?_ (Fire.fence _ _) (FireGroup.nil _)
              · rw [htrEq]; exact havail
              · rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> rw [hrel.pendingV] at ho <;> cases ho
            refine ⟨_, Dist.step.fire (l := lV) (s := sV) (a := ag) hpcV owned hfgV, ?_⟩
            refine
              { pendingV := hrel.pendingV
                pendingP := hrel.pendingP
                hist := historyRel_append_one hrel.hist (Or.inr ⟨ag, em, rfl, rfl,
                  (fun _ hc => by cases hc),
                  (fun _ _ _ hp => by simp [em, Event.accesses] at hp),
                  rfl, (fun _ _ hc => by cases hc)⟩)
                mem_nonlocal := hrel.mem_nonlocal
                thread_phase := fun pe' bx' t' => by
                  by_cases heq : p2pThreadAgent pe' bx'.val t'.val = ag
                  · dsimp only; rw [heq, Function.update_self, Function.update_self]
                    obtain ⟨rfl, hbxEq, htEq⟩ := p2pThreadAgent_inj heq
                    have : bx' = bx := Fin.ext hbxEq; subst this
                    have : t' = t := Fin.ext htEq; subst this
                    exact .readyDone hrk
                  · simp only [Function.update_of_ne heq]
                    exact hrel.thread_phase pe' bx' t'
                other_none := fun a' ha' => by
                  have hne : a' ≠ ag := fun heq => by subst heq; rw [hthA] at ha'; cases ha'
                  simp [Function.update_of_ne hne, hrel.other_none a' ha'] }

private theorem run_forward {numBlocks block_M threads : Nat} {w : CellWrites} {init : DistState}
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2 ^ 31)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2)
    {sV sV' : Config (Except String VerbatimCursor)} {sP : Config (Except String Cursor)}
    {sched : Schedule}
    (hrel : ConfigRel numBlocks block_M threads sV sP)
    (hrun : Run (p2pVerbatimLaunch numBlocks block_M threads w init) sV sched sV') :
    ∃ sP', Run (p2pGenLaunch numBlocks block_M threads w init) sP sched sP' ∧
      ConfigRel numBlocks block_M threads sV' sP' := by
  induction hrun generalizing sP with
  | nil => exact ⟨sP, .nil _, hrel⟩
  | cons mv _ ih =>
    obtain ⟨sP1, mvP, hrel1⟩ := step_forward hb halign hlim hnb hth hranks hrel mv
    obtain ⟨sP2, hrunP, hrel2⟩ := ih hrel1
    exact ⟨sP2, .cons mvP hrunP, hrel2⟩

private theorem run_backward {numBlocks block_M threads : Nat} {w : CellWrites} {init : DistState}
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2 ^ 31)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2)
    {sV : Config (Except String VerbatimCursor)} {sP sP' : Config (Except String Cursor)}
    {sched : Schedule}
    (hrel : ConfigRel numBlocks block_M threads sV sP)
    (hrun : Run (p2pGenLaunch numBlocks block_M threads w init) sP sched sP') :
    ∃ sV', Run (p2pVerbatimLaunch numBlocks block_M threads w init) sV sched sV' ∧
      ConfigRel numBlocks block_M threads sV' sP' := by
  induction hrun generalizing sV with
  | nil => exact ⟨sV, .nil _, hrel⟩
  | cons mv _ ih =>
    obtain ⟨sV1, mvV, hrel1⟩ := step_backward hb halign hlim hnb hth hranks hrel mv
    obtain ⟨sV2, hrunV, hrel2⟩ := ih hrel1
    exact ⟨sV2, .cons mvV hrunV, hrel2⟩

/-- **Headline Theorem 1 (Two-way lockstep S4 observable-event bisimulation between verbatim
`_kernel_get_block` and `promoteLocalRank`)**:
For arbitrary `numBlocks`, `block_M` (`0 < block_M`, `block_M % 4 = 0`,
`numBlocks * block_M < 2^31`), `threads` (`numBlocks, threads < Scale.int32Limit`),
`w : CellWrites`, `init : DistState` (`init.numRanks = 2`), and arbitrary schedule `sched`:
1. Every S4 `Dist.Run` of `p2pVerbatimLaunch` (executing unrewritten `verbatimBody` with
   thread-local 1-element `uint64` cell `rank[0]`) is matched step-for-step under the exact same
   `sched` by a `Dist.Run` of `p2pGenLaunch` (executing `promotedBody = promoteLocalRank verbatimBody`),
2. Conversely, every `Dist.Run` of `p2pGenLaunch` is matched step-for-step under the exact same
   `sched` by a `Dist.Run` of `p2pVerbatimLaunch`,
with:
- identical observable event trace (`sV.trace = sP.trace`),
- identical issued `Emission` stream (`(program, actor, event, data : AccessValue)`),
- identical memory on every cell outside `rankLocalAddr c t` (every `.global`, `.shared`,
  `.fragment`, `.barrier`, `.tmem`, and non-`rank` `.local` cell),
- identical `Complete`, and
- identical `DataRace`. -/
theorem p2pVerbatimLaunch_bisim_p2pGenLaunch (numBlocks block_M threads : Nat)
    (w : CellWrites) (init : DistState)
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2 ^ 31)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2) :
    let lV := p2pVerbatimLaunch numBlocks block_M threads w init
    let lP := p2pGenLaunch numBlocks block_M threads w init
    (∀ sched sV, Run lV (lV.initial init) sched sV →
      ∃ sP, Run lP (lP.initial init) sched sP ∧
        sV.trace = sP.trace ∧
        sV.history.filterMap issuedRec? = sP.history.filterMap issuedRec? ∧
        (∀ p, NotRankLocal p → sV.mem.cell p = sP.mem.cell p) ∧
        (Complete sV ↔ Complete sP) ∧
        (DataRace lV sV.history ↔ DataRace lP sP.history)) ∧
    (∀ sched sP, Run lP (lP.initial init) sched sP →
      ∃ sV, Run lV (lV.initial init) sched sV ∧
        sV.trace = sP.trace ∧
        sV.history.filterMap issuedRec? = sP.history.filterMap issuedRec? ∧
        (∀ p, NotRankLocal p → sV.mem.cell p = sP.mem.cell p) ∧
        (Complete sV ↔ Complete sP) ∧
        (DataRace lV sV.history ↔ DataRace lP sP.history)) := by
  intro lV lP
  have hinit := initial_configRel numBlocks block_M threads w init hnb hth hranks
  refine ⟨fun sched sV hrunV => ?_, fun sched sP hrunP => ?_⟩
  · obtain ⟨sP, hrunP, hrel⟩ := run_forward hb halign hlim hnb hth hranks hinit hrunV
    exact ⟨sP, hrunP, historyRel_trace hrel.hist, historyRel_issuedRec hrel.hist,
      hrel.mem_nonlocal, configRel_complete_iff hrel,
      historyRel_dataRace_iff rfl rfl rfl hrel.hist⟩
  · obtain ⟨sV, hrunV, hrel⟩ := run_backward hb halign hlim hnb hth hranks hinit hrunP
    exact ⟨sV, hrunV, historyRel_trace hrel.hist, historyRel_issuedRec hrel.hist,
      hrel.mem_nonlocal, configRel_complete_iff hrel,
      historyRel_dataRace_iff rfl rfl rfl hrel.hist⟩

/-- **Headline Theorem 2 (`DRF`, `Completes`, and `CanCompleteFromEveryPrefix` equivalence)**:
`p2pVerbatimLaunch` and `p2pGenLaunch` have identical `DRF`, `Completes`, and
`CanCompleteFromEveryPrefix` judgments on every initial state `init` with `init.numRanks = 2`. -/
theorem p2pVerbatimLaunch_judgments_iff_p2pGenLaunch (numBlocks block_M threads : Nat)
    (w : CellWrites) (init : DistState)
    (hb : 0 < block_M) (halign : block_M % 4 = 0) (hlim : numBlocks * block_M < 2 ^ 31)
    (hnb : numBlocks < Scale.int32Limit) (hth : threads < Scale.int32Limit)
    (hranks : init.numRanks = 2) :
    let lV := p2pVerbatimLaunch numBlocks block_M threads w init
    let lP := p2pGenLaunch numBlocks block_M threads w init
    (DRF lV init ↔ DRF lP init) ∧
    (Completes lV init ↔ Completes lP init) ∧
    (CanCompleteFromEveryPrefix lV init ↔ CanCompleteFromEveryPrefix lP init) := by
  intro lV lP
  have hinit := initial_configRel numBlocks block_M threads w init hnb hth hranks
  have hbisim := p2pVerbatimLaunch_bisim_p2pGenLaunch numBlocks block_M threads w init
    hb halign hlim hnb hth hranks
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro hV sched sP hrunP hraceP
      obtain ⟨sV, hrunV, _, _, _, _, hdr⟩ := hbisim.2 sched sP hrunP
      exact hV sched sV hrunV (hdr.mpr hraceP)
    · intro hP sched sV hrunV hraceV
      obtain ⟨sP, hrunP, _, _, _, _, hdr⟩ := hbisim.1 sched sV hrunV
      exact hP sched sP hrunP (hdr.mp hraceV)
  · constructor
    · rintro ⟨sched, sV, hrunV, hcompV, hnoV⟩
      obtain ⟨sP, hrunP, _, _, _, hcomp, hdr⟩ := hbisim.1 sched sV hrunV
      exact ⟨sched, sP, hrunP, hcomp.mp hcompV, fun h => hnoV (hdr.mpr h)⟩
    · rintro ⟨sched, sP, hrunP, hcompP, hnoP⟩
      obtain ⟨sV, hrunV, _, _, _, hcomp, hdr⟩ := hbisim.2 sched sP hrunP
      exact ⟨sched, sV, hrunV, hcomp.mpr hcompP, fun h => hnoP (hdr.mp h)⟩
  · constructor
    · intro hV sched sP hrunP
      obtain ⟨sV, hrunV, hrel1⟩ := run_backward hb halign hlim hnb hth hranks hinit hrunP
      obtain ⟨rest, gV, hcontV, hcompV⟩ := hV sched sV hrunV
      obtain ⟨gP, hcontP, hrel2⟩ := run_forward hb halign hlim hnb hth hranks hrel1 hcontV
      exact ⟨rest, gP, hcontP, (configRel_complete_iff hrel2).mp hcompV⟩
    · intro hP sched sV hrunV
      obtain ⟨sP, hrunP, hrel1⟩ := run_forward hb halign hlim hnb hth hranks hinit hrunV
      obtain ⟨rest, gP, hcontP, hcompP⟩ := hP sched sP hrunP
      obtain ⟨gV, hcontV, hrel2⟩ := run_backward hb halign hlim hnb hth hranks hrel1 hcontP
      exact ⟨rest, gV, hcontV, (configRel_complete_iff hrel2).mpr hcompP⟩

/-- **`FootprintSound` and `NextLocal` for `p2pVerbatimLaunch`**. -/
theorem p2pVerbatimLaunch_sound_program (numBlocks block_M threads : Nat) (w : CellWrites)
    (σ : DistState) (actor : Agent) :
    let lV := p2pVerbatimLaunch numBlocks block_M threads w σ
    (lV.program actor).NextLocal ∧
    ∀ pc, (∀ a p, p2pThreads numBlocks block_M threads actor = some a → pc = .ok p →
        TileLang.Expr.Scoped a.threadAgent p.names ∧ U64Scoped a.threadAgent p.u64Cells) →
      ((lV.program actor).segment pc).FootprintSound := by
  intro lV
  have halloc : ∀ a, p2pThreads numBlocks block_M threads actor = some a → AllocsScoped a.worker := by
    intro a ha
    obtain ⟨pe, bx, t, rfl⟩ := (p2pThreads_some_iff numBlocks block_M threads actor).mp ⟨a, ha⟩
    have hsa : a = p2pScaleArgs numBlocks block_M threads pe bx t :=
      Option.some.inj (ha.symm.trans (p2pThreads_at numBlocks block_M threads pe bx t))
    subst hsa
    intro al hal
    simp [p2pScaleArgs, ScaleArgs.worker, ScaleArgs.execContext] at hal
  cases ht : p2pThreads numBlocks block_M threads actor with
  | none =>
    have hprog : lV.program actor = blockedVerbatim actor := by
      simp [lV, p2pVerbatimLaunch, boundLaunchVerbatim, ht]
    rw [hprog]
    refine ⟨fun _ _ _ _ _ => rfl, fun _ _ => ?_⟩
    constructor <;> simp [blockedVerbatim]
  | some a =>
    by_cases heq : actor = a.threadAgent
    · have hprog : lV.program actor = programVerbatim a.worker a.signalRegion := by
        dsimp only [lV, p2pVerbatimLaunch, boundLaunchVerbatim]
        rw [ht]
        simp [heq]
      rw [hprog]
      refine ⟨programVerbatim_nextLocal_lib (contractsSoundAt_libraryAt a.worker) (halloc a ht) a.signalRegion,
        fun pc hsc => programVerbatim_sound_lib (contractsSoundAt_libraryAt a.worker) (halloc a ht)
          a.signalRegion pc (fun p hp => (hsc a p rfl hp).1) (fun p hp => (hsc a p rfl hp).2)⟩
    · have hprog : lV.program actor = blockedVerbatim actor := by
        simp [lV, p2pVerbatimLaunch, boundLaunchVerbatim, ht, heq]
      rw [hprog]
      refine ⟨fun _ _ _ _ _ => rfl, fun _ _ => ?_⟩
      constructor <;> simp [blockedVerbatim]

/-! ## 5. General single-write peer expression promotion theorem and 3 boundary counterexamples -/

/-- Predicate characterizing pure XOR-over-literals-and-`nm[0]` peer expressions in `< 2^31`
(generalizing `rank[0] ^ 1`). -/
inductive PeerXorExpr (nm : Name) : Value → Prop where
  | rankCell : PeerXorExpr nm (.index nm [.atIndex (.integer 0)])
  | lit (n : Nat) (hn : n < 2 ^ 31) : PeerXorExpr nm (.integer n)
  | xor {x y : Value} (hx : PeerXorExpr nm x) (hy : PeerXorExpr nm y) :
      PeerXorExpr nm (.binary .xor x y)

/-- General expression-level equivalence under the single-write invariant (`σ.cell addr = u64Cell r`)
and `r < 2^31`: any `PeerXorExpr nm e` evaluates under `evalU64` (reading `nm[0]` from `σ`) to the
exact same mathematical integer `< 2^31` as `Expr.eval` on `substZeroIndexVal nm e` (reading
lexical scalar `nm = r`). -/
theorem evalU64_eq_eval_substZeroIndex {nm : Name} {addr : Addr} {r : Nat}
    {u64s : List (Name × Addr)} {fV fP : TileLang.Expr.Frame}
    (hnm : (Params.attributeBase nm).isEmpty = Bool.true)
    (hr : r < 2 ^ 31)
    (hu : u64s.lookup nm = some addr)
    (hcell : fV.memory.cell addr = u64Cell r)
    (hname : fP.names.lookup nm = some (.integer (Int.ofNat r)))
    {e : Value} (he : PeerXorExpr nm e) :
    ∃ k : Nat, k < 2 ^ 31 ∧
      (evalU64 u64s fV e).map U64Val.toInt = .ok (Int.ofNat k) ∧
      (evalU64 u64s fV e = .ok (.i32 (Int.ofNat k)) ∨
       evalU64 u64s fV e = .ok (.u64 (BitVec.ofNat 64 k))) ∧
      TileLang.Expr.eval fP (substZeroIndexVal nm e) = .ok (.integer (Int.ofNat k)) ∧
      (Params.valueNames (substZeroIndexVal nm e)).isEmpty = Bool.true := by
  induction he with
  | rankCell =>
    have hr64 : r < 2 ^ 64 := by omega
    have hread := readU64Cell_u64Cell fV.memory addr r hr64 hcell
    have hmod : (BitVec.ofNat 64 r).toNat = r := by
      simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt hr64
    refine ⟨r, hr, ?_, Or.inr ?_, ?_, ?_⟩
    · simp [evalU64, hu, hread, Except.map, U64Val.toInt, hmod]
    · simp [evalU64, hu, hread]
    · simp only [substZeroIndexVal, beq_self_eq_true, ↓reduceIte]
      exact eval_ident_ok' fP nm _ hname
    · simp only [substZeroIndexVal, beq_self_eq_true, ↓reduceIte, Params.valueNames]
      exact hnm
  | lit n hn =>
    have hevV : evalU64 u64s fV (.integer n) = .ok (.i32 (Int.ofNat n)) := by
      rw [evalU64, if_pos hn]
    have hevP : TileLang.Expr.eval fP (.integer n) = .ok (.integer (Int.ofNat n)) := by
      rw [TileLang.Expr.eval]; simp only [hn, ↓reduceIte]; rfl
    refine ⟨n, hn, ?_, Or.inl hevV, ?_, by simp [substZeroIndexVal, Params.valueNames]⟩
    · rw [hevV]; rfl
    · simpa [substZeroIndexVal] using hevP
  | @xor x y hx hy ihx ihy =>
    obtain ⟨kx, hkx, _, hvx, hepx, hvnx⟩ := ihx
    obtain ⟨ky, hky, _, hvy, hepy, hvny⟩ := ihy
    obtain ⟨hu64, hlt, hi32⟩ := u64_xor_eq_int32_xor_of_lt hkx hky
    have hkx64 : kx < 2 ^ 64 := by omega
    have hky64 : ky < 2 ^ 64 := by omega
    have hmodXor : (BitVec.ofNat 64 kx ^^^ BitVec.ofNat 64 ky).toNat = kx ^^^ ky := hu64
    have hbvEq : BitVec.ofNat 64 kx ^^^ BitVec.ofNat 64 ky = BitVec.ofNat 64 (kx ^^^ ky) := by
      apply BitVec.eq_of_toNat_eq
      rw [hmodXor, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : kx ^^^ ky < 2 ^ 64)]
    have hevalP : TileLang.Expr.eval fP (substZeroIndexVal nm (.binary .xor x y)) =
        .ok (.integer (Int.ofNat (kx ^^^ ky))) := by
      simp only [substZeroIndexVal]
      rw [TileLang.Expr.eval]
      · rw [hepx, hepy]
        show Except.ok (TileLang.Expr.Scalar.integer
          (Int32.ofInt (Int.ofNat kx) ^^^ Int32.ofInt (Int.ofNat ky)).toInt) = _
        rw [hi32]
      all_goals intro h; cases h
    have hvn : (Params.valueNames (substZeroIndexVal nm (.binary .xor x y))).isEmpty = Bool.true := by
      simp only [substZeroIndexVal, Params.valueNames]
      have happ : ∀ (l1 l2 : List Name), l1.isEmpty = Bool.true → l2.isEmpty = Bool.true →
          (l1 ++ l2).isEmpty = Bool.true := fun l1 l2 h1 h2 => by
        cases l1 <;> cases l2 <;> simp [List.isEmpty] at h1 h2 ⊢
      exact happ _ _ hvnx hvny
    have hkxTo : (U64Val.i32 (Int.ofNat kx)).toBitVec64 = .ok (BitVec.ofNat 64 kx) := by
      dsimp only [U64Val.toBitVec64]; rw [if_pos hkx64]
    have hkyTo : (U64Val.i32 (Int.ofNat ky)).toBitVec64 = .ok (BitVec.ofNat 64 ky) := by
      dsimp only [U64Val.toBitVec64]; rw [if_pos hky64]
    have hu64To : ∀ w, (U64Val.u64 w).toBitVec64 = .ok w := fun _ => rfl
    rcases hvx with hvx | hvx <;> rcases hvy with hvy | hvy
    · refine ⟨kx ^^^ ky, hlt, ?_, Or.inl ?_, hevalP, hvn⟩
      · simp only [evalU64, hvx, hvy, bind, Except.bind, pure, Except.pure, Except.map, U64Val.toInt, hi32]
      · simp only [evalU64, hvx, hvy, bind, Except.bind, pure, Except.pure, hi32]
    · refine ⟨kx ^^^ ky, hlt, ?_, Or.inr ?_, hevalP, hvn⟩
      · simp only [evalU64, hvx, hvy, bind, Except.bind, pure, Except.pure, hkxTo, hu64To,
          Except.map, U64Val.toInt, hmodXor]
      · simp only [evalU64, hvx, hvy, bind, Except.bind, pure, Except.pure, hkxTo, hu64To, hbvEq]
    · refine ⟨kx ^^^ ky, hlt, ?_, Or.inr ?_, hevalP, hvn⟩
      · simp only [evalU64, hvx, hvy, bind, Except.bind, pure, Except.pure, hkyTo, hu64To,
          Except.map, U64Val.toInt, hmodXor]
      · simp only [evalU64, hvx, hvy, bind, Except.bind, pure, Except.pure, hkyTo, hu64To, hbvEq]
    · refine ⟨kx ^^^ ky, hlt, ?_, Or.inr ?_, hevalP, hvn⟩
      · simp only [evalU64, hvx, hvy, bind, Except.bind, pure, Except.pure, hu64To,
          Except.map, U64Val.toInt, hmodXor]
      · simp only [evalU64, hvx, hvy, bind, Except.bind, pure, Except.pure, hu64To, hbvEq]

/-- **General single-write `peArg` equivalence**: for ANY `PeerXorExpr nm e` (with `r < 2^31`,
`vq.u64Cells.lookup nm = some addr`, `σ.cell addr = u64Cell r`, `pq.names.lookup nm = some (.integer r)`),
`peArgU64 vq σ (some e)` agrees identically with `pq.peArg (some (substZeroIndexVal nm e))`
(assuming `vq` and `pq` agree on scalar bindings if `e` has no indexed read). -/
theorem peArgU64_eq_peArg_substZeroIndex {nm : Name} {addr : Addr} {r : Nat}
    {vq : VerbatimCursor} {pq : Cursor} {σ : DistState}
    (hnm : (Params.attributeBase nm).isEmpty = Bool.true)
    (hr : r < 2 ^ 31)
    (hu : vq.u64Cells.lookup nm = some addr)
    (hcell : σ.cell addr = u64Cell r)
    (hname : pq.names.lookup nm = some (.integer (Int.ofNat r)))
    {e : Value} (he : PeerXorExpr nm e) :
    peArgU64 vq σ (some e) = pq.peArg (some (substZeroIndexVal nm e)) := by
  obtain ⟨k, hk, hmap, hval, hevalP, hvnP⟩ :=
    evalU64_eq_eval_substZeroIndex (fV := vq.toCursor.frame σ) (fP := pq.frame (.single default))
      hnm hr hu hcell hname he
  have hP : pq.peArg (some (substZeroIndexVal nm e)) = .ok (some (Int.ofNat k)) := by
    simp [Cursor.peArg, hvnP, hevalP, bind, Except.bind, pure, Except.pure]
  rw [hP]
  dsimp only [peArgU64, VerbatimCursor.peArgU64]
  by_cases hvn : (Params.valueNames e).isEmpty = Bool.true
  · simp only [hvn, ↓reduceIte]
    have hpure : ∀ {v : Value}, PeerXorExpr nm v → (Params.valueNames v).isEmpty = Bool.true →
        ∃ m : Nat, m < 2 ^ 31 ∧ substZeroIndexVal nm v = v ∧
          TileLang.Expr.eval (vq.toCursor.frame (.single default)) v = .ok (.integer (Int.ofNat m)) ∧
          TileLang.Expr.eval (pq.frame (.single default)) v = .ok (.integer (Int.ofNat m)) := by
      intro v hv hvne
      induction hv with
      | rankCell => simp [Params.valueNames, Params.indicesNames] at hvne
      | lit n hn =>
        have hn' : n < 2147483648 := hn
        refine ⟨n, hn, by simp [substZeroIndexVal], ?_, ?_⟩
        · simp [TileLang.Expr.eval, hn', pure, Except.pure, bind, Except.bind]
        · simp [TileLang.Expr.eval, hn', pure, Except.pure, bind, Except.bind]
      | xor hx hy ihx ihy =>
        simp only [Params.valueNames] at hvne
        have hsplit : ∀ (l1 l2 : List Name), (l1 ++ l2).isEmpty = Bool.true →
            l1.isEmpty = Bool.true ∧ l2.isEmpty = Bool.true := fun l1 l2 h => by
          cases l1 <;> cases l2 <;> simp_all
        obtain ⟨hvnx, hvny⟩ := hsplit _ _ hvne
        obtain ⟨mx, hmx, hsx, hxv, hxp⟩ := ihx hvnx
        obtain ⟨my, hmy, hsy, hyv, hyp⟩ := ihy hvny
        obtain ⟨_, hlt, hi32⟩ := u64_xor_eq_int32_xor_of_lt hmx hmy
        refine ⟨mx ^^^ my, hlt, by simp [substZeroIndexVal, hsx, hsy], ?_, ?_⟩
        · rw [TileLang.Expr.eval]
          · rw [hxv, hyv]
            show Except.ok (TileLang.Expr.Scalar.integer
              (Int32.ofInt (Int.ofNat mx) ^^^ Int32.ofInt (Int.ofNat my)).toInt) = _
            rw [hi32]
          all_goals intro h; cases h
        · rw [TileLang.Expr.eval]
          · rw [hxp, hyp]
            show Except.ok (TileLang.Expr.Scalar.integer
              (Int32.ofInt (Int.ofNat mx) ^^^ Int32.ofInt (Int.ofNat my)).toInt) = _
            rw [hi32]
          all_goals intro h; cases h
    obtain ⟨m, _, hsub, hmv, hmp⟩ := hpure he hvn
    rw [hsub] at hevalP
    have hmk : Int.ofNat m = Int.ofNat k :=
      TileLang.Expr.Scalar.integer.inj (Except.ok.inj (hmp.symm.trans hevalP))
    rw [hmk] at hmv
    simp [Cursor.peArg, hvn, hmv, bind, Except.bind, pure, Except.pure]
  · simp only [hvn]
    rcases hval with hval | hval
    · rw [hval]; rfl
    · rw [hval]
      have hmod : (BitVec.ofNat 64 k).toNat = k := by
        simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
      simp [U64Val.toInt, hmod]

/-! ### Boundary Counterexamples (proving necessity of each stated premise) -/

/-- **Boundary Counterexample 1 (violating `rank < 2^31`: `uint64` vs `int32` overflow)**:
At `rank = 2^31 = 2147483648`:
1. Under verbatim `uint64` cell semantics (`evalU64`), `rank[0] ^ 1` succeeds and equals
   `+2147483649` (`2^31 + 1`),
2. Under `Expr.eval` signed `int32` semantics, literal `2^31` is refused with
   `"literal outside signed int32"`, and even if `rank` were bound directly to `.integer (2^31)`,
   signed 32-bit `rank ^ 1` wraps to `-2147483647 ≠ +2147483649`. -/
theorem counterexample_uint64_vs_int32_overflow :
    let r : Nat := 2 ^ 31
    let rAddr := rankLocalAddr ⟨0, [0]⟩ 0
    let σ : DistState := (DistState.single default).putCell rAddr (u64Cell r)
    let fV : TileLang.Expr.Frame := ⟨σ, [], [], none⟩
    let fP : TileLang.Expr.Frame := ⟨.single default, [(`rank, .integer (Int.ofNat r))], [], none⟩
    (evalU64 [(`rank, rAddr)] fV (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))).map U64Val.toInt =
      .ok (2147483649 : Int) ∧
    TileLang.Expr.eval fP (.integer r) = .error "literal outside signed int32" ∧
    TileLang.Expr.eval fP (.binary .xor (.ident `rank) (.integer 1)) = .ok (.integer (-2147483647)) ∧
    ((2147483649 : Int) ≠ (-2147483647 : Int)) := by
  intro r rAddr σ fV fP
  have hcell : σ.cell rAddr = u64Cell r := DistState.cell_putCell _ _ _
  have hread : readU64Cell σ rAddr = .ok r :=
    readU64Cell_u64Cell σ rAddr r (by decide) hcell
  refine ⟨?_, ?_, ?_, by decide⟩
  · simp [evalU64, fV, hread, U64Val.toBitVec64, r]
    decide
  · rw [TileLang.Expr.eval]; simp [r]; rfl
  · have hident : TileLang.Expr.eval fP (.ident `rank) = .ok (.integer (Int.ofNat r)) :=
      eval_ident_ok' fP `rank _ rfl
    have hone : TileLang.Expr.eval fP (.integer 1) = .ok (.integer 1) := by
      rw [TileLang.Expr.eval]; simp; rfl
    rw [TileLang.Expr.eval]
    · rw [hident, hone]
      show Except.ok (TileLang.Expr.Scalar.integer (Int32.ofInt (Int.ofNat r) ^^^ Int32.ofInt 1).toInt) =
        Except.ok (TileLang.Expr.Scalar.integer (-2147483647))
      decide
    all_goals intro h; cases h

/-- Kernel body violating the single-write premise: writes `rank[0] = T.get_rank()` and then
overwrites `rank[0] = 0` before `T.get_block(..., src_pe = rank[0] ^ 1)`. -/
def secondWriteBody : List Statement :=
  [.assign (.variable SyncCut.threadsName) (.ident `threads),
   .assign (.variable `rank)
     (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
   .assign (.index `rank [.atIndex (.integer 0)]) (.call `T.get_rank []),
   .assign (.index `rank [.atIndex (.integer 0)]) (.integer 0),
   verbatimGetBlockStmt,
   promotedFenceSysStmt]

private theorem getBlockPlanVerbatim_rank1_self (m : DistState)
    (hpe1 : (verbatimPostPrefixCursor 1 4 1 ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).putDone.peArgU64 m
      (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))) = .ok (some 1)) :
    getBlockPlanVerbatim
      (VerbatimCursor.start
        ((verbatimPostPrefixCursor 1 4 1 ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).vframe m)
        [promotedFenceSysStmt] []).putDone
      m (p2pThreadAgent ⟨1, by decide⟩ 0 0) verbatimGetBlockArgs =
      .ok ({ src := srcAddr ⟨1, by decide⟩ 0, dst := dstAddr ⟨1, by decide⟩ 0, size := 4 }, 4) := by
  let pe1 : Fin 2 := ⟨1, by decide⟩
  let bx0 : Fin 1 := ⟨0, by decide⟩
  let t0 : Fin 1 := ⟨0, by decide⟩
  let vPost := verbatimPostPrefixCursor 1 4 1 pe1 bx0 t0
  let qS := (VerbatimCursor.start (vPost.vframe m) [promotedFenceSysStmt] []).putDone
  have hsub : TileLang.Expr.subscripts (qS.toCursor.frame (.single default))
      [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))] = .ok [.point 0] :=
    subscripts_singleton_ok' _ _ _
      (eval_mul_nat_ok' _ _ _ 0 4 (eval_ident_ok' _ `bx _ rfl) (eval_ident_ok' _ `block_M _ rfl) (by decide))
  have hsrc : PutCut.range (qS.toCursor.frame (.single default))
      (.call `T.address_of [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) 4 =
      .ok { base := srcAddr pe1 0, axes := [{ extent := 4, stride := 1 }], dtype := .fp32 } :=
    range_addrOf_1d' (qS.toCursor.frame (.single default)) `src _ (.global 1) ⟨"src"⟩ 4 0 4
      indicesNames_bx_mul_blockM' rfl hsub (by decide)
  have hdst : PutCut.range (qS.toCursor.frame (.single default))
      (.call `T.address_of [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]) 4 =
      .ok { base := dstAddr pe1 0, axes := [{ extent := 4, stride := 1 }], dtype := .fp32 } :=
    range_addrOf_1d' (qS.toCursor.frame (.single default)) `dst _ (.global 1) ⟨"dst"⟩ 4 0 4
      indicesNames_bx_mul_blockM' rfl hsub (by decide)
  have hpe1' : qS.peArgU64 m
      (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))) = .ok (some 1) := hpe1
  have hsz : qS.toCursor.getBlockSize (some (.ident `block_M)) = .ok 4 := by
    unfold Cursor.getBlockSize
    have hmem : `block_M ∈ qS.fixed := by
      simp [qS, VerbatimCursor.putDone, Cursor.putDone, VerbatimCursor.start, Cursor.start,
        VerbatimCursor.vframe, Cursor.frame, vPost, verbatimPostPrefixCursor]
    have hlk : qS.names.lookup `block_M = some (.integer 4) := rfl
    simp [hmem, hlk]
  have hpeerS : MemCut.peer (p2pThreadAgent pe1 0 0) qS.names (srcAddr pe1 0) (some 1) =
      .ok (srcAddr pe1 0) := by
    have hlkR : qS.names.lookup MemCut.ranksName = some (.integer 2) := rfl
    simp [MemCut.peer, MemCut.ranksOf, hlkR, srcAddr, p2pThreadAgent, Agent.rankOf, pe1,
      bind, Except.bind, pure, Except.pure]
  have hpeerD : MemCut.peer (p2pThreadAgent pe1 0 0) qS.names (dstAddr pe1 0) none =
      .ok (dstAddr pe1 0) := by
    simp [MemCut.peer, dstAddr, p2pThreadAgent, Agent.rankOf, pe1]
  have hdisj : PutCut.disjoint (srcAddr pe1 0) (dstAddr pe1 0) 4 = Bool.true := by
    simp [PutCut.disjoint, srcAddr, dstAddr]
  have hneNeg1 : (some (1 : Int) == some (-1)) = Bool.false := by decide
  have hsrcOff : (srcAddr pe1 0).offset % 4 = 0 := by decide
  have hdstOff : (dstAddr pe1 0).offset % 4 = 0 := by decide
  exact getBlockPlanVerbatim_of qS m (p2pThreadAgent pe1 0 0) 4
    { base := srcAddr pe1 0, axes := [{ extent := 4, stride := 1 }], dtype := .fp32 }
    { base := dstAddr pe1 0, axes := [{ extent := 4, stride := 1 }], dtype := .fp32 }
    (some 1) (srcAddr pe1 0) (dstAddr pe1 0)
    hsz (by decide) hsrc hdst rfl rfl rfl rfl hpe1' hneNeg1 hpeerS hpeerD hsrcOff hdstOff hdisj

/-- **Boundary Counterexample 2 (violating the single-write premise — second write `rank[0] = 0`)**:
On rank `pe = 1` (`numBlocks = 1, block_M = 4, threads = 1`):
1. Under verbatim `uint64` cell semantics, `rank[0]` is overwritten from `1` to `0`, so
   `src_pe = rank[0] ^ 1 = 0 ^ 1 = 1` (self-rank!), and `T.get_block` emits a load from
   **rank 1** (`srcAddr ⟨1, _⟩ 0`).
2. Under `promoteLocalRank` on `secondWriteBody` (after prepending `#threads`), `substZeroIndexStmt`
   leaves the LHS `rank[0] = 0` indexed while promoting `rank` to a scalar, so `effectWithP2P`
   **fails closed** with `.error "unknown buffer rank"`.
3. Even if the second write were ignored/dropped (so scalar `rank` stayed `1`), `promotedBody`
   loads from **rank 0** (`srcAddr ⟨0, _⟩ 0`), which is a strictly different observable event
   (`srcAddr ⟨1, _⟩ 0 ≠ srcAddr ⟨0, _⟩ 0`). -/
theorem counterexample_second_write_breaks_equiv :
    let pe1 : Fin 2 := ⟨1, by decide⟩
    let pe0 : Fin 2 := ⟨0, by decide⟩
    let bx0 : Fin 1 := ⟨0, by decide⟩
    let t0 : Fin 1 := ⟨0, by decide⟩
    let a := p2pScaleArgs 1 4 1 pe1 bx0 t0
    let bodyV :=
      [.assign (.variable SyncCut.threadsName) (.ident `threads),
       .assign (.variable `rank)
         (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
       .assign (.index `rank [.atIndex (.integer 0)]) (.integer 1),
       .assign (.index `rank [.atIndex (.integer 0)]) (.integer 0),
       verbatimGetBlockStmt,
       promotedFenceSysStmt]
    let bodyP :=
      .assign (.variable SyncCut.threadsName) (.ident `threads) ::
      promoteLocalRank
        [.assign (.variable `rank)
           (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
         .assign (.index `rank [.atIndex (.integer 0)]) (.call `T.get_rank []),
         .assign (.index `rank [.atIndex (.integer 0)]) (.integer 0),
         verbatimGetBlockStmt,
         promotedFenceSysStmt]
    let vCur : VerbatimCursor := { (verbatimStartCursor 1 4 1 pe1 bx0) with todo := bodyV }
    let pCur : Cursor :=
      { (startCursor 1 4 1 pe1 bx0) with
        todo :=
          [.assign (.variable SyncCut.threadsName) (.ident `threads),
           .assign (.variable `rank) (.integer 1),
           .assign (.index `rank [.atIndex (.integer 0)]) (.integer 0),
           promotedGetBlockStmt,
           promotedFenceSysStmt] }
    bodyP =
      [.assign (.variable SyncCut.threadsName) (.ident `threads),
       .assign (.variable `rank) (.call `T.get_rank []),
       .assign (.index `rank [.atIndex (.integer 0)]) (.integer 0),
       promotedGetBlockStmt,
       promotedFenceSysStmt] ∧
    -- 1. Verbatim semantics executes `rank[0] = 0` and emits a load from rank 1 (src_pe = 0 ^ 1 = 1)
    (∃ vf kV,
      (effectVerbatim a.worker vCur).run (vCur.vframe genWitnessInit) = .ok vf ∧
      cutAfterVerbatim a.worker vCur a.signalRegion vf =
        .ok (.emitGroup ⟨a.threadAgent, .access .load (srcAddr pe1 0) .plain, .noValue⟩ [] kV)) ∧
    -- 2. `promoteLocalRank` fails closed on the unpromoted indexed LHS `rank[0] = 0`
    (effectWithP2P a.worker pCur).run (pCur.frame genWitnessInit) = .error s!"unknown buffer {`rank}" ∧
    -- 3. Meanwhile, scalar `rank = 1` (without the second write) emits a load from rank 0 ≠ rank 1
    (∃ kP, cutAfterWithP2P a.worker (postPrefixCursor 1 4 1 pe1 bx0) a.signalRegion
        ((postPrefixCursor 1 4 1 pe1 bx0).frame genWitnessInit) =
        .ok (.emitGroup ⟨a.threadAgent, .access .load (srcAddr pe0 0) .plain, .noValue⟩ [] kP)) ∧
    srcAddr pe1 0 ≠ srcAddr pe0 0 := by
  intro pe1 pe0 bx0 t0 a bodyV bodyP vCur pCur
  refine ⟨by rfl', ?_, ?_, ?_, by intro h; cases h⟩
  · -- Verbatim executes all 4 local statements leaving `rank[0] = 0`, then `src_pe = 0 ^ 1 = 1`
    let rAddr := rankLocalAddr ⟨1, [0]⟩ 0
    let mem1 := writeLocalCell ⟨1, [0]⟩ 0 0 rAddr rfl (u64Cell 1) genWitnessInit
    let mem2 := writeLocalCell ⟨1, [0]⟩ 0 0 rAddr rfl (u64Cell 0) mem1
    let vPost := verbatimPostPrefixCursor 1 4 1 pe1 bx0 t0
    have heff : (effectVerbatim a.worker vCur).run (vCur.vframe genWitnessInit) =
        .ok (vPost.vframe mem2) := by
      have h1 : (verbatimStmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).run
          (vCur.vframe genWitnessInit) =
          .ok ⟨{ (vCur.toCursor.frame genWitnessInit) with
            names := (SyncCut.threadsName, .integer 1) :: vCur.names }, []⟩ := by
        have hev : TileLang.Expr.eval (vCur.toCursor.frame genWitnessInit) (.ident `threads) = .ok (.integer 1) := by
          rw [TileLang.Expr.eval]; rfl
        change Except.map (fun f' => VerbatimFrame.mk f' [])
          (TileLang.Expr.step (vCur.toCursor.frame genWitnessInit)
            (.assign (.variable SyncCut.threadsName) (.ident `threads))) = _
        simp only [TileLang.Expr.step, hev, Except.map, bind, Except.bind]; rfl
      have hth : a.worker.thread = some (0, 0) := by
        simp [a, p2pScaleArgs, ScaleArgs.worker, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
          Scale.warpSize]
      have h2 : (verbatimStmtFx a.worker (.assign (.variable `rank)
            (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]))).run
          ⟨{ (vCur.toCursor.frame genWitnessInit) with
            names := (SyncCut.threadsName, .integer 1) :: vCur.names }, []⟩ =
          .ok (vPost.vframe genWitnessInit) := by
        simp only [verbatimStmtFx, hth]; rfl
      have h3 : (verbatimStmtFx a.worker (.assign (.index `rank [.atIndex (.integer 0)]) (.integer 1))).run
          (vPost.vframe genWitnessInit) = .ok (vPost.vframe mem1) := by
        dsimp only [verbatimStmtFx]
        have hlk : (vPost.vframe genWitnessInit).u64Cells.lookup `rank = some rAddr := rfl
        have hcta : a.worker.cta = ⟨1, [0]⟩ := rfl
        have hrsp : rAddr.space = Space.local ⟨1, [0]⟩ 0 := rfl
        rw [hlk, hth]
        simp only [hcta, hrsp, ↓reduceDIte, evalU64, U64Val.toBitVec64, bind, Except.bind, pure, Except.pure, mem1]
        rfl
      have h4 : (verbatimStmtFx a.worker (.assign (.index `rank [.atIndex (.integer 0)]) (.integer 0))).run
          (vPost.vframe mem1) = .ok (vPost.vframe mem2) := by
        dsimp only [verbatimStmtFx]
        have hlk : (vPost.vframe mem1).u64Cells.lookup `rank = some rAddr := rfl
        have hcta : a.worker.cta = ⟨1, [0]⟩ := rfl
        have hrsp : rAddr.space = Space.local ⟨1, [0]⟩ 0 := rfl
        rw [hlk, hth]
        simp only [hcta, hrsp, ↓reduceDIte, evalU64, U64Val.toBitVec64, bind, Except.bind, pure, Except.pure, mem2]
        rfl
      have hpref : localPrefixWithP2P vCur.toCursor =
          .ok [.assign (.variable SyncCut.threadsName) (.ident `threads),
               .assign (.variable `rank)
                 (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
               .assign (.index `rank [.atIndex (.integer 0)]) (.integer 1),
               .assign (.index `rank [.atIndex (.integer 0)]) (.integer 0)] := rfl
      have hpend : vCur.pending = none := rfl
      unfold effectVerbatim
      rw [hpref]
      simp only [hpend, LocalWord.writeback, VFx.seq, VFx.ofFx, VFx.ok,
        verbatimStmtsFx, Fx.ok, bind, Except.bind, Except.map]
      rw [h1]; dsimp only [Except.bind]
      rw [h2]; dsimp only [Except.bind]
      rw [h3]; dsimp only [Except.bind]
      rw [h4]
    have hcell0 : mem2.cell rAddr = u64Cell 0 := writeLocalCell_cell_eq _ _ _ _ _ _ _
    have hread0 : readU64Cell mem2 (rankLocalAddr ⟨pe1.val, [bx0.val]⟩ t0.val) = .ok 0 :=
      readU64Cell_u64Cell mem2 rAddr 0 (by decide) hcell0
    have hpe1 : vPost.putDone.peArgU64 mem2
        (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))) = .ok (some 1) := by
      dsimp only [VerbatimCursor.peArgU64]
      rw [valueNames_rank0_xor_1]
      simp only [Bool.false_eq_true, ↓reduceIte, evalU64, VerbatimCursor.putDone, vPost,
        verbatimPostPrefixCursor, Cursor.frame, List.lookup, beq_self_eq_true]
      rw [hread0]
      decide
    have hag : a.worker.agent = p2pThreadAgent pe1 0 0 := by
      rw [ScaleArgs.worker_agent, p2pScaleArgs_threadAgent]
    have hplan1 := getBlockPlanVerbatim_rank1_self mem2 hpe1
    let kV : List (Option MemCell) → Except String VerbatimCursor :=
      PutCut.loadResult (fun mv => (VerbatimCursor.start (vPost.vframe mem2) [promotedFenceSysStmt] []).putNext
        verbatimGetBlockStmt 1 mv)
    have hcut1 : cutAfterVerbatim a.worker vCur a.signalRegion (vPost.vframe mem2) =
        .ok (.emitGroup ⟨a.threadAgent, .access .load (srcAddr pe1 0) .plain, .noValue⟩ [] kV) := by
      change resolveGetBlockVerbatim (VerbatimCursor.start (vPost.vframe mem2) [promotedFenceSysStmt] [])
        mem2 verbatimGetBlockStmt a.worker.agent verbatimGetBlockArgs = _
      rw [hag]
      unfold resolveGetBlockVerbatim
      have hB : SyncCut.threadsOf (VerbatimCursor.start (vPost.vframe mem2) [promotedFenceSysStmt] []).names = .ok 1 := by
        have hlk : (VerbatimCursor.start (vPost.vframe mem2) [promotedFenceSysStmt] []).names.lookup
            SyncCut.threadsName = some (.integer 1) := rfl
        simp [SyncCut.threadsOf, hlk]
      have hst : PutCut.stepOf (VerbatimCursor.start (vPost.vframe mem2) [promotedFenceSysStmt] []).names = .ok 0 := rfl
      have hplan1' : getBlockPlanVerbatim (VerbatimCursor.start (vPost.vframe mem2) [promotedFenceSysStmt] []).putDone
          mem2 (p2pThreadAgent pe1 0 0) verbatimGetBlockArgs =
          .ok ({ src := srcAddr pe1 0, dst := dstAddr pe1 0, size := 4 }, 4) := hplan1
      dsimp only [p2pThreadAgent] at hplan1'
      have hagEq : a.threadAgent = p2pThreadAgent pe1 0 0 := p2pScaleArgs_threadAgent 1 4 1 pe1 bx0 t0
      rw [hagEq]
      simp only [p2pThreadAgent, hB, show (0 : Nat) < 1 by decide, ↓reduceIte, pure, Except.pure,
        bind, Except.bind, hplan1', hst]
      rfl
    exact ⟨vPost.vframe mem2, kV, heff, hcut1⟩
  · -- Promoted fails closed on `rank[0] = 0` because `rank` is a scalar, not a buffer
    have hpref : localPrefixWithP2P pCur =
        .ok [.assign (.variable SyncCut.threadsName) (.ident `threads),
             .assign (.variable `rank) (.integer 1),
             .assign (.index `rank [.atIndex (.integer 0)]) (.integer 0)] := rfl
    have h1 : (stmtFx a.worker (.assign (.variable SyncCut.threadsName) (.ident `threads))).run
        (pCur.frame genWitnessInit) =
        .ok { (pCur.frame genWitnessInit) with
          names := (SyncCut.threadsName, .integer 1) :: pCur.names } := by
      have hev : TileLang.Expr.eval (pCur.frame genWitnessInit) (.ident `threads) = .ok (.integer 1) := by
        rw [TileLang.Expr.eval]; rfl
      simp only [stmtFx, stepFx, TileLang.Expr.step, hev]; rfl
    let f1 := { (pCur.frame genWitnessInit) with names := (SyncCut.threadsName, .integer 1) :: pCur.names }
    have h2 : (stmtFx a.worker (.assign (.variable `rank) (.integer 1))).run f1 =
        .ok ((postPrefixCursor 1 4 1 pe1 bx0).frame genWitnessInit) := by
      have hev : TileLang.Expr.eval f1 (.integer 1) = .ok (.integer 1) := by
        rw [TileLang.Expr.eval]; simp; rfl
      simp only [stmtFx, stepFx, TileLang.Expr.step, hev]; rfl
    have h3 : (stmtFx a.worker (.assign (.index `rank [.atIndex (.integer 0)]) (.integer 0))).run
        ((postPrefixCursor 1 4 1 pe1 bx0).frame genWitnessInit) = .error s!"unknown buffer {`rank}" := by
      have h3gen : ∀ m : DistState,
          (stmtFx a.worker (.assign (.index `rank [.atIndex (.integer 0)]) (.integer 0))).run
            ((postPrefixCursor 1 4 1 pe1 bx0).frame m) = .error s!"unknown buffer {`rank}" := fun m => by
        have hev : TileLang.Expr.eval ((postPrefixCursor 1 4 1 pe1 bx0).frame m) (.integer 0) =
            .ok (.integer 0) := by
          simp [TileLang.Expr.eval, pure, Except.pure, bind, Except.bind]
        simp only [stmtFx, stepFx, TileLang.Expr.step, hev, bind, Except.bind]
        rfl
      exact h3gen genWitnessInit
    unfold effectWithP2P
    rw [hpref]
    have hpendP : pCur.pending = none := rfl
    simp only [hpendP, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
    rw [h1]; dsimp only [Except.bind]
    rw [h2]; dsimp only [Except.bind]
    rw [h3]
  · -- Standard promoted body (without the second write) loads from `srcAddr pe0 0` (`1 ^ 1 = 0`)
    have hpair := p2pGenLaunch_getBlock_pair_step 1 4 1 pe1 bx0 t0 0 0
      (by decide) (by decide) (by decide) rfl
    obtain ⟨kP, hcut, _⟩ := hpair
    refine ⟨kP, ?_⟩
    have hcutEq : cutAfterWithP2P a.worker (postPrefixCursor 1 4 1 pe1 bx0) a.signalRegion
        ((postPrefixCursor 1 4 1 pe1 bx0).frame genWitnessInit) =
        cutAfterWithP2P a.worker
          { postPrefixCursor 1 4 1 pe1 bx0 with
            names := PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names) }
          a.signalRegion
          ({ postPrefixCursor 1 4 1 pe1 bx0 with
            names := PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names) }.frame
            (.single default)) := by
      have hmemP : cutAfterWithP2P a.worker (postPrefixCursor 1 4 1 pe1 bx0) a.signalRegion
          ((postPrefixCursor 1 4 1 pe1 bx0).frame genWitnessInit) =
          cutAfterWithP2P a.worker (postPrefixCursor 1 4 1 pe1 bx0) a.signalRegion
          ((postPrefixCursor 1 4 1 pe1 bx0).frame (.single default)) :=
        cutAfterWithP2P_memory a.worker (postPrefixCursor 1 4 1 pe1 bx0) a.signalRegion
          ((postPrefixCursor 1 4 1 pe1 bx0).frame (.single default)) genWitnessInit
      rw [hmemP]
      unfold cutAfterWithP2P
      have hr1 : restWithP2P (postPrefixCursor 1 4 1 pe1 bx0) =
          [promotedGetBlockStmt, promotedFenceSysStmt] := rfl
      have hr2 : restWithP2P { postPrefixCursor 1 4 1 pe1 bx0 with
            names := PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names) } =
          [promotedGetBlockStmt, promotedFenceSysStmt] := rfl
      rw [hr1, hr2]
      have hterm : (postPrefixCursor 1 4 1 pe1 bx0).terminal = none := rfl
      have hsig0 : (postPrefixCursor 1 4 1 pe1 bx0).signals = [] := rfl
      rw [hterm, hsig0]
      dsimp only
      rw [promotedGetBlockStmt, resolveCutWithP2P_getBlock, resolveCutWithP2P_getBlock]
      unfold Cursor.resolveGetBlock
      have hcl : PutCut.clear (PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names)) =
          PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names := rfl
      have hgp := Cursor.getBlockPlan_congr
        (q := (Cursor.start ((postPrefixCursor 1 4 1 pe1 bx0).frame (.single default))
          [promotedFenceSysStmt] []).putDone)
        (q' := (Cursor.start ({ postPrefixCursor 1 4 1 pe1 bx0 with
            names := PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names) }.frame
            (.single default)) [promotedFenceSysStmt] []).putDone)
        a.worker.agent promotedGetBlockArgs
        (by simp [Cursor.putDone, Cursor.start, Cursor.frame, hcl]) rfl rfl
      have hnx : (Cursor.start ((postPrefixCursor 1 4 1 pe1 bx0).frame (.single default))
          [promotedFenceSysStmt] []).putNext (.invoke `T.get_block promotedGetBlockArgs) =
        (Cursor.start ({ postPrefixCursor 1 4 1 pe1 bx0 with
            names := PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names) }.frame
            (.single default)) [promotedFenceSysStmt] []).putNext (.invoke `T.get_block promotedGetBlockArgs) := by
        funext k' v'; simp [Cursor.putNext, Cursor.start, Cursor.frame, hcl]
      have hdn : (Cursor.start ((postPrefixCursor 1 4 1 pe1 bx0).frame (.single default))
          [promotedFenceSysStmt] []).putDone =
        (Cursor.start ({ postPrefixCursor 1 4 1 pe1 bx0 with
            names := PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names) }.frame
            (.single default)) [promotedFenceSysStmt] []).putDone := by
        simp [Cursor.putDone, Cursor.start, Cursor.frame, hcl]
      have hst : PutCut.stepOf (postPrefixCursor 1 4 1 pe1 bx0).names = .ok 0 := rfl
      have hst' : PutCut.stepOf (PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names)) = .ok 0 := rfl
      have hvl : (postPrefixCursor 1 4 1 pe1 bx0).names.lookup PutCut.valueName = none := rfl
      have hvl' : (PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names)).lookup PutCut.valueName = none := rfl
      have hth1 : SyncCut.threadsOf (postPrefixCursor 1 4 1 pe1 bx0).names =
          SyncCut.threadsOf (PutCut.bind 0 none (PutCut.clear (postPrefixCursor 1 4 1 pe1 bx0).names)) := rfl
      rw [ScaleArgs.worker_agent, p2pScaleArgs_threadAgent] at hgp ⊢
      dsimp only [p2pThreadAgent] at hgp ⊢
      simp only [Cursor.start, Cursor.frame] at hgp hnx hdn ⊢
      rw [hgp, hnx, hdn, hst, hst', hvl, hvl', hth1]
    rw [hcutEq]
    simpa [peer, blockIndex, pe1, pe0] using hcut

/-- **Boundary Counterexample 3 (flat-body limitation of `promoteLocalRank` — nested `.branch`)**:
`substZeroIndexStmt` does not recurse into `.branch`, so when `T.get_block(..., src_pe = rank[0] ^ 1)`
sits inside a branch, `promoteLocalRank` leaves `rank[0] ^ 1` unrewritten; `Cursor.peArg` refuses it
with `"expected a scalar peer operand"`, whereas verbatim `peArgU64` evaluates it to `peer pe`. -/
theorem counterexample_nested_branch_not_rewritten (pe : Fin 2) :
    let branchedBody : List Statement :=
      [.assign (.variable `rank)
         (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "uint64")]),
       .assign (.index `rank [.atIndex (.integer 0)]) (.call `T.get_rank []),
       .branch (.boolean Bool.true) [verbatimGetBlockStmt] []]
    let rAddr := rankLocalAddr ⟨pe.val, [0]⟩ 0
    let σ := (DistState.single default).putCell rAddr (u64Cell pe.val)
    let vq := verbatimPostPrefixCursor 1 4 1 pe ⟨0, by decide⟩ ⟨0, by decide⟩
    let pq := postPrefixCursor 1 4 1 pe ⟨0, by decide⟩
    promoteLocalRank branchedBody =
      [.assign (.variable `rank) (.call `T.get_rank []),
       .branch (.boolean Bool.true) [verbatimGetBlockStmt] []] ∧
    pq.peArg (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))) =
      .error "expected a scalar peer operand" ∧
    vq.putDone.peArgU64 σ (some (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))) =
      .ok (some (Int.ofNat (peer pe).val)) := by
  intro branchedBody rAddr σ vq pq
  refine ⟨rfl, raw_peArg_indexed_rank_refused pq, ?_⟩
  exact verbatimPostPrefix_peArgU64_ok 1 4 1 pe ⟨0, by decide⟩ ⟨0, by decide⟩ σ
    (DistState.cell_putCell _ _ _)

/-! ## 6. Concrete non-vacuous full-launch S4 `Dist.Run` + `Complete` equivalence witness -/

/-- **Concrete multi-thread full-launch S4 equivalence witness (`numBlocks = 1, block_M = 8,
threads = 2`)**:
Applying our backward bisimulation (`p2pVerbatimLaunch_bisim_p2pGenLaunch`) to the concrete S4
execution of `p2pGenLaunch 1 8 2 Examples.writes genWitnessInit`
(`witness_full_s4_run_satisfies_correct_post`) produces a concrete completing S4 `Dist.Run` of
`p2pVerbatimLaunch` under the exact same schedule `sched` with:
1. identical observable event trace (`finalV.trace = finalP.trace`),
2. identical issued `Emission` stream,
3. `Complete finalV ∧ Complete finalP`,
4. identical global/shared/non-`rankLocalAddr` final memory (satisfying `Post` copy on all 16
   `dst` elements across both ranks and frame preservation on every non-`dst`, non-`rankLocalAddr`
   cell),
5. non-vacuous proof that `finalV` actually wrote the thread-local `uint64` cells
   `rank[0] = 0` on rank 0 and `rank[0] = 1` on rank 1 (`finalV.mem.cell (rankLocalAddr ...) =
   u64Cell ...`), and that those cells are dead upon completion (`¬ (rankLocalAddr ...).space.live
   finalV.Running`). -/
theorem witness_verbatim_promoted_s4_run_equiv :
    let lV := p2pVerbatimLaunch 1 8 2 Examples.writes genWitnessInit
    let lP := p2pGenLaunch 1 8 2 Examples.writes genWitnessInit
    ∃ sched finalV finalP,
      Run lV (lV.initial genWitnessInit) sched finalV ∧
      Run lP (lP.initial genWitnessInit) sched finalP ∧
      Complete finalV ∧ Complete finalP ∧
      finalV.trace = finalP.trace ∧
      finalV.history.filterMap issuedRec? = finalP.history.filterMap issuedRec? ∧
      (∀ p, NotRankLocal p → finalV.mem.cell p = finalP.mem.cell p) ∧
      (∀ pe : Fin 2, ∀ i < 8,
        finalV.mem.cell (dstAddr pe i) = genWitnessInit.cell (srcAddr (peer pe) i)) ∧
      finalV.mem.cell (dstAddr ⟨0, by decide⟩ 0) = .of .int 200 ∧
      finalV.mem.cell (dstAddr ⟨1, by decide⟩ 7) = .of .int 107 ∧
      finalV.mem.cell (rankLocalAddr ⟨0, [0]⟩ 0) = u64Cell 0 ∧
      finalV.mem.cell (rankLocalAddr ⟨1, [0]⟩ 0) = u64Cell 1 ∧
      ¬ (rankLocalAddr ⟨1, [0]⟩ 0).space.live finalV.Running := by
  intro lV lP
  obtain ⟨sched, finalP, hrunP, hcompP, hpostCopy, _, _, hd00, _, _, hd17, _⟩ :=
    witness_full_s4_run_satisfies_correct_post
  have hinit := initial_configRel 1 8 2 Examples.writes genWitnessInit (by decide) (by decide) rfl
  obtain ⟨finalV, hrunV, hrel⟩ :=
    run_backward (by decide) (by decide) (by decide) (by decide) (by decide) rfl hinit hrunP
  have hcompV : Complete finalV := (configRel_complete_iff hrel).mpr hcompP
  have hph0 : ThreadPhase 1 8 2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ finalV.mem
      (finalV.pc (p2pThreadAgent ⟨0, by decide⟩ 0 0))
      (finalP.pc (p2pThreadAgent ⟨0, by decide⟩ 0 0)) :=
    hrel.thread_phase ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
  have hph1 : ThreadPhase 1 8 2 ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ finalV.mem
      (finalV.pc (p2pThreadAgent ⟨1, by decide⟩ 0 0))
      (finalP.pc (p2pThreadAgent ⟨1, by decide⟩ 0 0)) :=
    hrel.thread_phase ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
  rw [hcompV.1 _, hcompP.1 _] at hph0 hph1
  cases hph0 with | finished hrk0 =>
  cases hph1 with | finished hrk1 =>
  refine ⟨sched, finalV, finalP, hrunV, hrunP, hcompV, hcompP,
    historyRel_trace hrel.hist, historyRel_issuedRec hrel.hist, hrel.mem_nonlocal,
    fun pe i hi => by
      rw [hrel.mem_nonlocal (dstAddr pe i) (global_notRankLocal _ _ _)]
      exact hpostCopy pe i hi,
    by rw [hrel.mem_nonlocal (dstAddr ⟨0, by decide⟩ 0) (global_notRankLocal _ _ _)]; exact hd00,
    by rw [hrel.mem_nonlocal (dstAddr ⟨1, by decide⟩ 7) (global_notRankLocal _ _ _)]; exact hd17,
    hrk0, hrk1, rankLocalAddr_not_live_of_complete hcompV ⟨1, [0]⟩ 0⟩

/-! ## 7. Axiom and trust-assumption audits -/

#axiomsClean readU64Cell_u64Cell
#axiomsClean localU64Addr_visible
#axiomsClean localU64Addr_accessible_iff
#axiomsClean localU64Addr_accessibleAt_iff
#axiomsClean localU64Addr_ne_global
#axiomsClean localU64Addr_ne_shared
#axiomsClean rankLocalAddr_ne_srcAddr
#axiomsClean rankLocalAddr_ne_dstAddr
#axiomsClean rankLocalAddr_inj
#axiomsClean rankLocalAddr_lifetime
#axiomsClean rankLocalAddr_not_live_of_complete
#axiomsClean writeLocalCell_within
#axiomsClean writeLocalCell_cell_eq
#axiomsClean writeLocalCell_cell_ne
#axiomsClean writeLocalCell_sameLocal_self
#axiomsClean writeLocalCell_sameLocal_ne
#axiomsClean writeLocalCell_sameLocal_pres
#axiomsClean u64_xor_eq_int32_xor_of_lt
#axiomsClean evalU64_congr
#axiomsClean peArgU64_congr
#axiomsClean getBlockPlanVerbatim_congr_mem
#axiomsClean getBlockPlanVerbatim_congr_cursor
#axiomsClean resolveCutVerbatim_congr_mem
#axiomsClean cutAfterVerbatim_congr_mem
#axiomsClean verbatimLaunchBody_eq
#axiomsClean VFx.ok_sound
#axiomsClean VFx.fail_sound
#axiomsClean VFx.ofFx_sound
#axiomsClean VFx.seq_sound
#axiomsClean VFx.cond_sound
#axiomsClean verbatimStmtFx_sound_lib
#axiomsClean verbatimStmtsFx_sound_lib
#axiomsClean effectVerbatim_sound_lib
#axiomsClean checkedEffectVerbatim_sound_lib
#axiomsClean VFx.Sound.segment
#axiomsClean programVerbatim_sound_lib
#axiomsClean programVerbatim_nextLocal_lib
#axiomsClean p2pVerbatimLaunch_start_prefix
#axiomsClean verbatimPostPrefix_peArgU64_ok
#axiomsClean verbatim_getBlockPlan_eq_promoted
#axiomsClean global_notRankLocal
#axiomsClean shared_notRankLocal
#axiomsClean historyRel_trace
#axiomsClean historyRel_issuedRec
#axiomsClean historyRel_no_initiate_V
#axiomsClean historyRel_not_inFlight_V
#axiomsClean historyRel_hb_iff
#axiomsClean historyRel_dataRace_iff
#axiomsClean configRel_complete_iff
#axiomsClean p2pVerbatimLaunch_bisim_p2pGenLaunch
#axiomsClean p2pVerbatimLaunch_judgments_iff_p2pGenLaunch
#axiomsClean p2pVerbatimLaunch_sound_program
#axiomsClean evalU64_eq_eval_substZeroIndex
#axiomsClean peArgU64_eq_peArg_substZeroIndex
#axiomsClean counterexample_uint64_vs_int32_overflow
#axiomsClean counterexample_second_write_breaks_equiv
#axiomsClean counterexample_nested_branch_not_rewritten
#axiomsClean witness_verbatim_promoted_s4_run_equiv

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.p2pVerbatimLaunch_bisim_p2pGenLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.p2pVerbatimLaunch_bisim_p2pGenLaunch

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.p2pVerbatimLaunch_judgments_iff_p2pGenLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.p2pVerbatimLaunch_judgments_iff_p2pGenLaunch

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.peArgU64_eq_peArg_substZeroIndex:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.peArgU64_eq_peArg_substZeroIndex

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.counterexample_uint64_vs_int32_overflow:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.counterexample_uint64_vs_int32_overflow

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.counterexample_second_write_breaks_equiv:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.counterexample_second_write_breaks_equiv

/--
info: Trust assumptions used by VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.witness_verbatim_promoted_s4_run_equiv:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv.witness_verbatim_promoted_s4_run_equiv

end VeriTile.Bench.TileScaleP2P.PromoteLocalRankEquiv
