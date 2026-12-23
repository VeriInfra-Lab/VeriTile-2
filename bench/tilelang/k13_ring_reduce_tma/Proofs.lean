import bench.tilelang.k13_ring_reduce_tma.References
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Protocol.Basic
import VeriTile.Dist.FiniteRuns
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Dedicated TileScale K13 (`kernel_ring_reduce_tma`) formal verification.

Pinned source: `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`examples/distributed/gemm_reducescatter/reduce_scatter_utils.py:172-198`,
quoted verbatim in `bench/tilelang/k13_ring_reduce_tma/References.lean` and
checked for full Python AST parity by `check_sources.py`.

Contents:
1. Direct elaborated AST inspection of `References.program`: `.tileScale` mode,
   E-TS5 `noncoherentLoadsAccepted`, exact `T.copy` / `T.Pipelined` / `T.Parallel` /
   `accum[i, j] += data_local[i, j]` / `cur_rank` structure, and zero distributed
   communication or synchronization calls.
2. Exact cyclic shard bijection, zero-duplicate/zero-omission coverage, and in-bounds
   disjoint 2D tile indexing for arbitrary `num_splits ≥ 1`, `begin_idx`, `M_per_rank`,
   `N`, `block_M`, `block_N`.
3. Symbolic exact reduction semantics over `ℝ` and `ℤ` (plus signed `ReduceOrder`
   coverage bridge). FP16/FP32 rounding is outside scope (owned by `#1677`–`#1691`).
4. Multi-CTA single-rank S4 distributed launch (`reach := .global`) with `SoundLaunch`,
   `DRF`, `NoFault`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll`
   under the precondition that `C` already holds the gathered shards before launch
   (matching `reduce_scatter_2d_op`'s stream wait).
5. Symbolic and launch-level negative controls: dropped loop iteration (`num_splits - 2`)
   and off-by-one `cur_rank` formula (`(i + begin_idx + 1) % num_splits`).
6. Closed zero-binder concrete positive and negative witnesses (`num_splits = 4, begin_idx = 2`).

Public-API-only proofs, complete derivations, standard Lean axioms only, `#print_trust_assumptions: none`. -/
namespace VeriTile.Bench.TileScale.K13RingReduceTMA
open Lean VeriTile.TileLang
open VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)
open scoped BigOperators

/-! ## 1. Direct Elaborated AST Inspection of `References.program` -/

/-- Fuel-bounded structural traversal of statement-level `(callee, args)` invocations. -/
def collectInvokesFuel : Nat → Statement → List (Name × List Argument)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .invoke f as => [(f, as)]
    | .branch _ yes no => yes.flatMap (collectInvokesFuel fuel) ++ no.flatMap (collectInvokesFuel fuel)
    | .loop _ _ _ body => body.flatMap (collectInvokesFuel fuel)
    | .kernel _ _ body => body.flatMap (collectInvokesFuel fuel)
    | .role _ body | .whileLoop _ body => body.flatMap (collectInvokesFuel fuel)
    | _ => []

/-- Fuel-bounded structural traversal of expression-level call names. -/
def collectValCallsFuel : Nat → Value → List Name
  | 0, _ => []
  | fuel + 1, v =>
    match v with
    | .call f as =>
      f :: as.flatMap fun
        | .pos x | .keyword _ x => collectValCallsFuel fuel x
    | .list xs | .tuple xs => xs.flatMap (collectValCallsFuel fuel)
    | .neg x | .not x | .layoutMap _ x => collectValCallsFuel fuel x
    | .binary _ x y | .layout x _ y =>
      collectValCallsFuel fuel x ++ collectValCallsFuel fuel y
    | .conditional a b c =>
      collectValCallsFuel fuel a ++ collectValCallsFuel fuel b ++ collectValCallsFuel fuel c
    | .index _ idxs =>
      idxs.flatMap fun
        | .atIndex x => collectValCallsFuel fuel x
        | .slice lo hi =>
          (lo.map (collectValCallsFuel fuel)).getD [] ++
          (hi.map (collectValCallsFuel fuel)).getD []
    | _ => []

/-- Fuel-bounded traversal of expression-level call names across statements. -/
def collectStmtValCallsFuel : Nat → Statement → List Name
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .assign _ x | .update _ _ x | .ret x | .assertStatic x _ => collectValCallsFuel 8 x
    | .invoke _ as => as.flatMap fun | .pos x | .keyword _ x => collectValCallsFuel 8 x
    | .kernel as _ body =>
      (as.flatMap fun | .pos x | .keyword _ x => collectValCallsFuel 8 x) ++
      body.flatMap (collectStmtValCallsFuel fuel)
    | .branch c yes no =>
      collectValCallsFuel 8 c ++ yes.flatMap (collectStmtValCallsFuel fuel) ++
      no.flatMap (collectStmtValCallsFuel fuel)
    | .loop _ _ as body =>
      (as.flatMap fun | .pos x | .keyword _ x => collectValCallsFuel 8 x) ++
      body.flatMap (collectStmtValCallsFuel fuel)
    | .role c body | .whileLoop c body =>
      collectValCallsFuel 8 c ++ body.flatMap (collectStmtValCallsFuel fuel)
    | _ => []

/-- Fuel-bounded traversal of loop headers `(binders, iterator, args)`. -/
def collectLoopsFuel : Nat → Statement → List (List Name × Name × List Argument)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .loop bs it as body => (bs, it, as) :: body.flatMap (collectLoopsFuel fuel)
    | .branch _ yes no => yes.flatMap (collectLoopsFuel fuel) ++ no.flatMap (collectLoopsFuel fuel)
    | .kernel _ _ body | .role _ body | .whileLoop _ body => body.flatMap (collectLoopsFuel fuel)
    | _ => []

/-- Fuel-bounded traversal of augmented updates `(dst, op, rhs)`. -/
def collectUpdatesFuel : Nat → Statement → List (Place × Binary × Value)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .update dst op rhs => [(dst, op, rhs)]
    | .branch _ yes no => yes.flatMap (collectUpdatesFuel fuel) ++ no.flatMap (collectUpdatesFuel fuel)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (collectUpdatesFuel fuel)
    | _ => []

/-- Fuel-bounded traversal of assignments to a specific variable name. -/
def collectAssignsOfFuel : Nat → Name → Statement → List Value
  | 0, _, _ => []
  | fuel + 1, target, s =>
    match s with
    | .assign (.variable v) rhs => if v == target then [rhs] else []
    | .branch _ yes no =>
      yes.flatMap (collectAssignsOfFuel fuel target) ++ no.flatMap (collectAssignsOfFuel fuel target)
    | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body =>
      body.flatMap (collectAssignsOfFuel fuel target)
    | _ => []

/-- Primary body statements of a parsed `Program`. -/
def primBody : Program → List Statement
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body
  | ⟨_, _, _, .direct proc⟩ => proc.body

def programInvokes (p : Program) : List (Name × List Argument) :=
  (primBody p).flatMap (collectInvokesFuel 16)

def programValueCalls (p : Program) : List Name :=
  (primBody p).flatMap (collectStmtValCallsFuel 16)

def programLoops (p : Program) : List (List Name × Name × List Argument) :=
  (primBody p).flatMap (collectLoopsFuel 16)

def programUpdates (p : Program) : List (Place × Binary × Value) :=
  (primBody p).flatMap (collectUpdatesFuel 16)

def programAssignsOf (p : Program) (target : Name) : List Value :=
  (primBody p).flatMap (collectAssignsOfFuel 16 target)

/-- Distributed communication and synchronization primitives in TileScale. -/
def distCommAndSyncNames : List Name :=
  [ `T.get_rank, `T.get_num_ranks,
    `T.put_block, `T.put_warp, `T.get_block, `T.get_warp,
    `T.st, `T.ld, `T.atom_add, `T.atomic_add, `T.atomic_addx2,
    `T.wait_eq, `T.wait_ne, `T.wait_ge, `T.wait_le, `T.wait_gt, `T.wait_lt,
    `T.sync_blocks, `T.barrier_blocks,
    `T.multimem_ld_reduce, `T.multimem_st ]

def hasRemotePeKeyword (as : List Argument) : Bool :=
  as.any fun
    | .keyword k _ => k == `dst_pe || k == `src_pe || k == `peer
    | .pos _ => false

/-- `References.program` elaborates in `.tileScale` mode and passes the E-TS5
noncoherent-load admission gate with zero violations. -/
theorem program_mode_and_noncoherent :
    program.mode = .tileScale ∧
    program.noncoherentLoadsAccepted = Bool.true ∧
    program.noncoherentViolations = [] ∧
    program.checkNoncoherentLoads = .ok () :=
  ⟨rfl, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- Exact structural properties extracted directly from the elaborated `References.program` AST:
1. Five `T.copy` invocations (`C -> init_shared`, `init_shared -> accum`,
   `C -> data_shared`, `data_shared -> data_local`, `accum -> output`).
2. Expression calls are purely local grid/buffer setup (`T.ceildiv`, `T.alloc_shared`,
   `T.alloc_fragment`).
3. Exactly two loops: outer `for i in T.Pipelined(num_splits - 1, num_stages=0)` and
   inner `for i, j in T.Parallel(block_M, block_N)`.
4. Exactly one augmented update: `accum[i, j] += data_local[i, j]`.
5. Exact pre-loop `cur_rank = (begin_idx + 1) % num_splits` and in-loop
   `cur_rank = (i + 1 + begin_idx + 1) % num_splits` expressions. -/
theorem program_ast_structure :
    (programInvokes program).map Prod.fst =
      [`T.copy, `T.copy, `T.copy, `T.copy, `T.copy] ∧
    programValueCalls program =
      [`T.ceildiv, `T.ceildiv, `T.alloc_shared, `T.alloc_shared, `T.alloc_fragment, `T.alloc_fragment] ∧
    programLoops program =
      [ ([`i], `T.Pipelined,
          [.pos (.binary .sub (.ident `num_splits) (.integer 1)),
           .keyword `num_stages (.integer 0)]),
        ([`i, `j], `T.Parallel,
          [.pos (.ident `block_M), .pos (.ident `block_N)]) ] ∧
    programUpdates program =
      [ (.index `accum [.atIndex (.ident `i), .atIndex (.ident `j)],
         .add,
         .index `data_local [.atIndex (.ident `i), .atIndex (.ident `j)]) ] ∧
    programAssignsOf program `cur_rank =
      [ .binary .mod (.binary .add (.ident `begin_idx) (.integer 1)) (.ident `num_splits),
        .binary .mod
          (.binary .add (.binary .add (.binary .add (.ident `i) (.integer 1)) (.ident `begin_idx))
            (.integer 1))
          (.ident `num_splits) ] :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- `References.program` contains zero distributed communication or synchronization calls,
and none of its five `T.copy` calls carry `dst_pe`, `src_pe`, or `peer` keywords:
`kernel_ring_reduce_tma` is a purely local TMA shard-reduction kernel consuming an
already-gathered local buffer `C[num_splits * M_per_rank, N]`. -/
theorem program_zero_dist_comm_or_sync :
    (programInvokes program).all (fun c => !distCommAndSyncNames.contains c.1) = Bool.true ∧
    (programValueCalls program).all (fun f => !distCommAndSyncNames.contains f) = Bool.true ∧
    (programInvokes program).all (fun c => !hasRemotePeKeyword c.2) = Bool.true := by
  decide +kernel

/-! ## 2. Exact Cyclic Shard Bijection, Coverage, and 2D Tile Bounds -/

/-- Unified cyclic shard index for step `s ∈ {0, ..., num_splits - 1}`. -/
def ringShard (num_splits begin_idx s : Nat) : Nat :=
  (begin_idx + 1 + s) % num_splits

/-- Pre-loop shard formula at line 187: `cur_rank = (begin_idx + 1) % num_splits`. -/
def initShard (num_splits begin_idx : Nat) : Nat :=
  (begin_idx + 1) % num_splits

/-- In-loop shard formula at line 191: `cur_rank = (i + 1 + begin_idx + 1) % num_splits`. -/
def loopShard (num_splits begin_idx i : Nat) : Nat :=
  (i + 1 + begin_idx + 1) % num_splits

theorem initShard_eq_ringShard_zero (num_splits begin_idx : Nat) :
    initShard num_splits begin_idx = ringShard num_splits begin_idx 0 := by
  simp [initShard, ringShard]

theorem loopShard_eq_ringShard_succ (num_splits begin_idx i : Nat) :
    loopShard num_splits begin_idx i = ringShard num_splits begin_idx (i + 1) := by
  unfold loopShard ringShard
  congr 1
  omega

/-- Cyclic shard map on `Fin num_splits`. -/
def ringShardFin (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    Fin num_splits → Fin num_splits :=
  fun s => ⟨ringShard num_splits begin_idx s.val, Nat.mod_lt _ hS⟩

/-- Explicit inverse of `ringShardFin` on `Fin num_splits`. -/
def ringShardInv (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    Fin num_splits → Fin num_splits :=
  fun r => ⟨(r.val + num_splits - (begin_idx + 1) % num_splits) % num_splits, Nat.mod_lt _ hS⟩

private theorem ringShard_left_inv {num_splits : Nat} (hS : 0 < num_splits)
    (begin_idx : Nat) (s : Fin num_splits) :
    ringShardInv num_splits hS begin_idx (ringShardFin num_splits hS begin_idx s) = s := by
  apply Fin.ext
  dsimp [ringShardInv, ringShardFin, ringShard]
  set b := (begin_idx + 1) % num_splits
  have hb : b < num_splits := Nat.mod_lt _ hS
  have hmod : (begin_idx + 1 + s.val) % num_splits = (b + s.val) % num_splits := by
    rw [Nat.add_mod]
    conv_rhs => rw [Nat.add_mod, Nat.mod_eq_of_lt hb]
  rw [hmod]
  by_cases hlt : b + s.val < num_splits
  · rw [Nat.mod_eq_of_lt hlt]
    have hsub : b + s.val + num_splits - b = num_splits + s.val := by omega
    rw [hsub, Nat.add_mod_left, Nat.mod_eq_of_lt s.isLt]
  · have hge : num_splits ≤ b + s.val := by omega
    have hlt2 : b + s.val - num_splits < num_splits := by omega
    have heq : (b + s.val) % num_splits = b + s.val - num_splits := by
      have : b + s.val = num_splits + (b + s.val - num_splits) := by omega
      conv_lhs => rw [this]
      rw [Nat.add_mod_left, Nat.mod_eq_of_lt hlt2]
    rw [heq]
    have hsub : b + s.val - num_splits + num_splits - b = s.val := by omega
    rw [hsub, Nat.mod_eq_of_lt s.isLt]

private theorem ringShard_right_inv {num_splits : Nat} (hS : 0 < num_splits)
    (begin_idx : Nat) (r : Fin num_splits) :
    ringShardFin num_splits hS begin_idx (ringShardInv num_splits hS begin_idx r) = r := by
  apply Fin.ext
  dsimp [ringShardInv, ringShardFin, ringShard]
  set b := (begin_idx + 1) % num_splits
  have hb : b < num_splits := Nat.mod_lt _ hS
  have hmod : (begin_idx + 1 + (r.val + num_splits - b) % num_splits) % num_splits =
      (b + (r.val + num_splits - b)) % num_splits := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    conv_rhs => rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [hmod]
  have hadd : b + (r.val + num_splits - b) = num_splits + r.val := by omega
  rw [hadd, Nat.add_mod_left, Nat.mod_eq_of_lt r.isLt]

/-- Equivalence `Fin num_splits ≃ Fin num_splits` realizing K13's cyclic shard order. -/
def ringShardEquiv (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    Fin num_splits ≃ Fin num_splits where
  toFun := ringShardFin num_splits hS begin_idx
  invFun := ringShardInv num_splits hS begin_idx
  left_inv := ringShard_left_inv hS begin_idx
  right_inv := ringShard_right_inv hS begin_idx

theorem ringShardFin_bijective (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    Function.Bijective (ringShardFin num_splits hS begin_idx) :=
  (ringShardEquiv num_splits hS begin_idx).bijective

/-- Exact ordered list of rank shards visited by `kernel_ring_reduce_tma`. -/
def ringShardSeq (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    List (Fin num_splits) :=
  (List.finRange num_splits).map (ringShardFin num_splits hS begin_idx)

theorem ringShardSeq_nodup (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    (ringShardSeq num_splits hS begin_idx).Nodup :=
  (List.nodup_finRange num_splits).map (ringShardFin_bijective num_splits hS begin_idx).1

theorem ringShardSeq_mem (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat)
    (r : Fin num_splits) :
    r ∈ ringShardSeq num_splits hS begin_idx := by
  obtain ⟨s, hs⟩ := (ringShardFin_bijective num_splits hS begin_idx).2 r
  exact List.mem_map.mpr ⟨s, List.mem_finRange s, hs⟩

/-- Every rank shard `r ∈ Fin num_splits` is read **exact once** (zero duplicates, zero omissions). -/
theorem ringShardSeq_count (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat)
    (r : Fin num_splits) :
    (ringShardSeq num_splits hS begin_idx).count r = 1 :=
  List.count_eq_one_of_mem (ringShardSeq_nodup num_splits hS begin_idx)
    (ringShardSeq_mem num_splits hS begin_idx r)

theorem ringShardSeq_perm (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    (ringShardSeq num_splits hS begin_idx).Perm (List.finRange num_splits) := by
  rw [List.perm_ext_iff_of_nodup (ringShardSeq_nodup num_splits hS begin_idx)
    (List.nodup_finRange num_splits)]
  intro r
  exact ⟨fun _ => List.mem_finRange r, fun _ => ringShardSeq_mem num_splits hS begin_idx r⟩

/-- Ceiling division matching `T.ceildiv(a, b)`. -/
def cdiv (a b : Nat) : Nat := (a + b - 1) / b

theorem cdiv_eq_div_of_dvd {a b : Nat} (hb : 0 < b) (hdvd : b ∣ a) :
    cdiv a b = a / b := by
  obtain ⟨k, rfl⟩ := hdvd
  unfold cdiv
  have h1 : b * k + b - 1 = b * k + (b - 1) := by omega
  rw [h1, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega), Nat.add_zero, Nat.mul_div_right _ hb]

/-- Symbolic launch geometry for `kernel_ring_reduce_tma` on a single rank `rank`. -/
structure RingGeom where
  rank : Nat
  num_splits : Nat
  begin_idx : Nat
  M_per_rank : Nat
  N : Nat
  block_M : Nat
  block_N : Nat
  gridM : Nat
  gridN : Nat
  hSplits : 0 < num_splits
  hM : 0 < M_per_rank
  hN : 0 < N
  hBM : 0 < block_M
  hBN : 0 < block_N
  hGM : 0 < gridM
  hGN : 0 < gridN

/-- Exact tile-divisibility precondition (`block_M ∣ M_per_rank`, `block_N ∣ N`) matching
the unmasked TMA `T.copy` tiles of `kernel_ring_reduce_tma` (`gridM = T.ceildiv(M_per_rank, block_M)`,
`gridN = T.ceildiv(N, block_N)`). -/
def ValidGeom (G : RingGeom) : Prop :=
  G.block_M ∣ G.M_per_rank ∧ G.gridM = G.M_per_rank / G.block_M ∧
  G.block_N ∣ G.N ∧ G.gridN = G.N / G.block_N

theorem ValidGeom.gridM_eq_cdiv {G : RingGeom} (hV : ValidGeom G) :
    G.gridM = cdiv G.M_per_rank G.block_M := by
  rw [hV.2.1, cdiv_eq_div_of_dvd G.hBM hV.1]

theorem ValidGeom.gridN_eq_cdiv {G : RingGeom} (hV : ValidGeom G) :
    G.gridN = cdiv G.N G.block_N := by
  rw [hV.2.2.2, cdiv_eq_div_of_dvd G.hBN hV.2.2.1]

theorem ValidGeom.gridM_mul_blockM {G : RingGeom} (hV : ValidGeom G) :
    G.gridM * G.block_M = G.M_per_rank := by
  rw [hV.2.1, Nat.div_mul_cancel hV.1]

theorem ValidGeom.gridN_mul_blockN {G : RingGeom} (hV : ValidGeom G) :
    G.gridN * G.block_N = G.N := by
  rw [hV.2.2.2, Nat.div_mul_cancel hV.2.2.1]

/-- Output row index `bx * block_M + li` for CTA `bx` and tile-local row `li`. -/
def tileRow (G : RingGeom) (bx li : Nat) : Nat := bx * G.block_M + li

/-- Output column index `by_ * block_N + lj` for CTA `by_` and tile-local column `lj`. -/
def tileCol (G : RingGeom) (by_ lj : Nat) : Nat := by_ * G.block_N + lj

/-- Input row in `C[num_splits * M_per_rank, N]` for shard `cur_rank`, CTA `bx`, local row `li`. -/
def cSliceRow (G : RingGeom) (cur_rank bx li : Nat) : Nat :=
  cur_rank * G.M_per_rank + tileRow G bx li

theorem tileRow_lt {G : RingGeom} (hV : ValidGeom G) {bx li : Nat}
    (hbx : bx < G.gridM) (hli : li < G.block_M) :
    tileRow G bx li < G.M_per_rank := by
  have hmul := hV.gridM_mul_blockM
  have hle : (bx + 1) * G.block_M ≤ G.gridM * G.block_M := Nat.mul_le_mul_right G.block_M hbx
  unfold tileRow
  nlinarith

theorem tileCol_lt {G : RingGeom} (hV : ValidGeom G) {by_ lj : Nat}
    (hby : by_ < G.gridN) (hlj : lj < G.block_N) :
    tileCol G by_ lj < G.N := by
  have hmul := hV.gridN_mul_blockN
  have hle : (by_ + 1) * G.block_N ≤ G.gridN * G.block_N := Nat.mul_le_mul_right G.block_N hby
  unfold tileCol
  nlinarith

/-- Every shard slice offset `cur_rank * M_per_rank + bx * block_M + li` stays strictly in
bounds `[0, num_splits * M_per_rank)`. -/
theorem cSliceRow_lt {G : RingGeom} (hV : ValidGeom G) {s bx li : Nat}
    (hbx : bx < G.gridM) (hli : li < G.block_M) :
    cSliceRow G (ringShard G.num_splits G.begin_idx s) bx li < G.num_splits * G.M_per_rank := by
  have hr : ringShard G.num_splits G.begin_idx s < G.num_splits := Nat.mod_lt _ G.hSplits
  have hrow : tileRow G bx li < G.M_per_rank := tileRow_lt hV hbx hli
  have hle : (ringShard G.num_splits G.begin_idx s + 1) * G.M_per_rank ≤
      G.num_splits * G.M_per_rank := Nat.mul_le_mul_right G.M_per_rank hr
  unfold cSliceRow
  nlinarith

theorem tileRow_inj {G : RingGeom} {bx₁ li₁ bx₂ li₂ : Nat}
    (hli₁ : li₁ < G.block_M) (hli₂ : li₂ < G.block_M)
    (heq : tileRow G bx₁ li₁ = tileRow G bx₂ li₂) :
    bx₁ = bx₂ ∧ li₁ = li₂ := by
  unfold tileRow at heq
  have hq := congrArg (· / G.block_M) heq
  dsimp only at hq
  rw [Nat.mul_comm bx₁, Nat.mul_comm bx₂, Nat.mul_add_div G.hBM, Nat.mul_add_div G.hBM,
    Nat.div_eq_of_lt hli₁, Nat.div_eq_of_lt hli₂] at hq
  simp only [Nat.add_zero] at hq
  subst hq
  exact ⟨rfl, Nat.add_left_cancel heq⟩

theorem tileCol_inj {G : RingGeom} {by₁ lj₁ by₂ lj₂ : Nat}
    (hlj₁ : lj₁ < G.block_N) (hlj₂ : lj₂ < G.block_N)
    (heq : tileCol G by₁ lj₁ = tileCol G by₂ lj₂) :
    by₁ = by₂ ∧ lj₁ = lj₂ := by
  unfold tileCol at heq
  have hq := congrArg (· / G.block_N) heq
  dsimp only at hq
  rw [Nat.mul_comm by₁, Nat.mul_comm by₂, Nat.mul_add_div G.hBN, Nat.mul_add_div G.hBN,
    Nat.div_eq_of_lt hlj₁, Nat.div_eq_of_lt hlj₂] at hq
  simp only [Nat.add_zero] at hq
  subst hq
  exact ⟨rfl, Nat.add_left_cancel heq⟩

/-- Row-major flat offset `row * N + col` is injective on `col < N`. -/
theorem rowMajor_inj {N r₁ c₁ r₂ c₂ : Nat} (hN : 0 < N)
    (hc₁ : c₁ < N) (hc₂ : c₂ < N) (heq : r₁ * N + c₁ = r₂ * N + c₂) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  have hq := congrArg (· / N) heq
  dsimp only at hq
  rw [Nat.mul_comm r₁, Nat.mul_comm r₂, Nat.mul_add_div hN, Nat.mul_add_div hN,
    Nat.div_eq_of_lt hc₁, Nat.div_eq_of_lt hc₂] at hq
  simp only [Nat.add_zero] at hq
  subst hq
  exact ⟨rfl, Nat.add_left_cancel heq⟩

/-! ## 3. Symbolic Exact Reduction Semantics (`ℝ`, `ℤ`, and `ReduceOrder` Bridge) -/

/-- Exact real accumulator following K13 lines 187–195:
initial `T.copy` of shard `initShard` into `accum`, followed by `num_splits - 1`
`T.Pipelined` iterations accumulating shard `loopShard i`. -/
def kernelAccumReal (num_splits begin_idx : Nat) (val : Nat → ℝ) : ℝ :=
  (List.range (num_splits - 1)).foldl
    (fun acc i => acc + val (loopShard num_splits begin_idx i))
    (val (initShard num_splits begin_idx))

/-- Exact integer accumulator following K13 lines 187–195. -/
def kernelAccumInt (num_splits begin_idx : Nat) (val : Nat → ℤ) : ℤ :=
  (List.range (num_splits - 1)).foldl
    (fun acc i => acc + val (loopShard num_splits begin_idx i))
    (val (initShard num_splits begin_idx))

private theorem foldl_add_real (l : List Nat) (f : Nat → ℝ) (init : ℝ) :
    l.foldl (fun acc i => acc + f i) init = init + (l.map f).sum := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih]
    ring

private theorem foldl_add_int (l : List Nat) (f : Nat → ℤ) (init : ℤ) :
    l.foldl (fun acc i => acc + f i) init = init + (l.map f).sum := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ih]
    ring

private theorem finRange_map_eq_cons_range {n : Nat} (hn : 0 < n) {α : Type} (f : Fin n → α) :
    (List.finRange n).map f =
      f ⟨0, hn⟩ :: (List.range (n - 1)).map (fun i =>
        if hi : i + 1 < n then f ⟨i + 1, hi⟩ else f ⟨0, hn⟩) := by
  apply List.ext_getElem
  · simp; omega
  · intro k hk₁ hk₂
    cases k with
    | zero => simp
    | succ m =>
      have hm : m < n - 1 := by simp at hk₁; omega
      have hm1 : m + 1 < n := by omega
      simp [hm1]

/-- Exact real reduction theorem: for any `num_splits ≥ 1`, `begin_idx`, and per-shard real
values `C : Fin num_splits → ℝ`, the K13 accumulator equals the order-independent sum
`∑ r : Fin num_splits, C r`. -/
theorem kernelAccumReal_eq_sum {num_splits : Nat} (hS : 0 < num_splits)
    (begin_idx : Nat) (C : Fin num_splits → ℝ) :
    kernelAccumReal num_splits begin_idx (fun r => if h : r < num_splits then C ⟨r, h⟩ else 0) =
      ∑ r : Fin num_splits, C r := by
  unfold kernelAccumReal
  rw [foldl_add_real]
  dsimp only
  set f : Fin num_splits → ℝ := fun s => C (ringShardFin num_splits hS begin_idx s)
  have hhead : (if h : initShard num_splits begin_idx < num_splits then C ⟨_, h⟩ else 0) =
      f ⟨0, hS⟩ := by
    have hlt : initShard num_splits begin_idx < num_splits := Nat.mod_lt _ hS
    rw [dif_pos hlt]
    exact congrArg C (Fin.ext (initShard_eq_ringShard_zero num_splits begin_idx))
  have htail :
      (List.range (num_splits - 1)).map
        (fun i => if h : loopShard num_splits begin_idx i < num_splits then C ⟨_, h⟩ else 0) =
      (List.range (num_splits - 1)).map
        (fun i => if hi : i + 1 < num_splits then f ⟨i + 1, hi⟩ else f ⟨0, hS⟩) := by
    apply List.map_congr_left
    intro i hi
    have hiLt : i < num_splits - 1 := List.mem_range.mp hi
    have hi1 : i + 1 < num_splits := by omega
    have hlt : loopShard num_splits begin_idx i < num_splits := Nat.mod_lt _ hS
    rw [dif_pos hlt, dif_pos hi1]
    congr 1; apply Fin.ext
    exact loopShard_eq_ringShard_succ num_splits begin_idx i
  rw [hhead, htail, ← List.sum_cons, ← finRange_map_eq_cons_range hS f]
  have hmap : (List.finRange num_splits).map f = (ringShardSeq num_splits hS begin_idx).map C := by
    simp [ringShardSeq, f, List.map_map, Function.comp]
  rw [hmap]
  have hperm := (ringShardSeq_perm num_splits hS begin_idx).map C
  rw [hperm.sum_eq]
  rw [← Fin.sum_univ_def]

/-- Exact integer reduction theorem: for any `num_splits ≥ 1`, `begin_idx`, and per-shard
integer values `C : Fin num_splits → ℤ`, the K13 accumulator equals `∑ r : Fin num_splits, C r`. -/
theorem kernelAccumInt_eq_sum {num_splits : Nat} (hS : 0 < num_splits)
    (begin_idx : Nat) (C : Fin num_splits → ℤ) :
    kernelAccumInt num_splits begin_idx (fun r => if h : r < num_splits then C ⟨r, h⟩ else 0) =
      ∑ r : Fin num_splits, C r := by
  unfold kernelAccumInt
  rw [foldl_add_int]
  dsimp only
  set f : Fin num_splits → ℤ := fun s => C (ringShardFin num_splits hS begin_idx s)
  have hhead : (if h : initShard num_splits begin_idx < num_splits then C ⟨_, h⟩ else 0) =
      f ⟨0, hS⟩ := by
    have hlt : initShard num_splits begin_idx < num_splits := Nat.mod_lt _ hS
    rw [dif_pos hlt]
    exact congrArg C (Fin.ext (initShard_eq_ringShard_zero num_splits begin_idx))
  have htail :
      (List.range (num_splits - 1)).map
        (fun i => if h : loopShard num_splits begin_idx i < num_splits then C ⟨_, h⟩ else 0) =
      (List.range (num_splits - 1)).map
        (fun i => if hi : i + 1 < num_splits then f ⟨i + 1, hi⟩ else f ⟨0, hS⟩) := by
    apply List.map_congr_left
    intro i hi
    have hiLt : i < num_splits - 1 := List.mem_range.mp hi
    have hi1 : i + 1 < num_splits := by omega
    have hlt : loopShard num_splits begin_idx i < num_splits := Nat.mod_lt _ hS
    rw [dif_pos hlt, dif_pos hi1]
    congr 1; apply Fin.ext
    exact loopShard_eq_ringShard_succ num_splits begin_idx i
  rw [hhead, htail, ← List.sum_cons, ← finRange_map_eq_cons_range hS f]
  have hmap : (List.finRange num_splits).map f = (ringShardSeq num_splits hS begin_idx).map C := by
    simp [ringShardSeq, f, List.map_map, Function.comp]
  rw [hmap]
  have hperm := (ringShardSeq_perm num_splits hS begin_idx).map C
  rw [hperm.sum_eq]
  rw [← Fin.sum_univ_def]

/-- Signed S7 `ReduceOrder` tree matching K13's exact left-associated reduction order:
`initShard` folded with `loopShard 0, ..., loopShard (num_splits - 2)`. -/
def k13ReduceOrder (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    ReduceOrder (Fin num_splits) :=
  (List.range (num_splits - 1)).foldl
    (fun acc i => .add acc (.input ⟨loopShard num_splits begin_idx i, Nat.mod_lt _ hS⟩))
    (.input ⟨initShard num_splits begin_idx, Nat.mod_lt _ hS⟩)

private theorem foldl_reduceOrder_leaves {α : Type} (l : List Nat) (g : Nat → α)
    (init : ReduceOrder α) :
    (l.foldl (fun acc i => ReduceOrder.add acc (.input (g i))) init).leaves =
      init.leaves ++ l.map g := by
  induction l generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp [List.foldl_cons, ih, ReduceOrder.leaves]

theorem k13ReduceOrder_leaves (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    (k13ReduceOrder num_splits hS begin_idx).leaves = ringShardSeq num_splits hS begin_idx := by
  unfold k13ReduceOrder ringShardSeq
  rw [foldl_reduceOrder_leaves, ReduceOrder.leaves, List.singleton_append]
  rw [finRange_map_eq_cons_range hS (ringShardFin num_splits hS begin_idx)]
  congr 1
  apply List.map_congr_left
  intro i hi
  have hiLt : i < num_splits - 1 := List.mem_range.mp hi
  have hi1 : i + 1 < num_splits := by omega
  rw [dif_pos hi1]
  apply Fin.ext; exact loopShard_eq_ringShard_succ num_splits begin_idx i

theorem k13ReduceOrder_covers (num_splits : Nat) (hS : 0 < num_splits) (begin_idx : Nat) :
    (k13ReduceOrder num_splits hS begin_idx).Covers := by
  rw [ReduceOrder.covers_iff_perm_finRange, k13ReduceOrder_leaves]
  exact ringShardSeq_perm num_splits hS begin_idx

theorem k13ReduceOrder_eval_eq_sum {num_splits : Nat} (hS : 0 < num_splits)
    (begin_idx : Nat) (C : Fin num_splits → ℝ) :
    (k13ReduceOrder num_splits hS begin_idx).eval C = ∑ r : Fin num_splits, C r :=
  ReduceOrder.eval_eq_sum_of_covers C (k13ReduceOrder_covers num_splits hS begin_idx)

/-! ## 4. Multi-CTA Single-Rank S4 Distributed Launch (`reach := .global`) -/

/-- Local regions for `kernel_ring_reduce_tma`: `C` (gathered input shards, read-only)
and `output` (reduced output, written by disjoint 2D CTA tiles). -/
def cReg : RegionName := ⟨"C"⟩
def outReg : RegionName := ⟨"output"⟩

def cAddr (rank row col N : Nat) : Addr := ⟨.global rank, cReg, row * N + col⟩
def outAddr (rank row col N : Nat) : Addr := ⟨.global rank, outReg, row * N + col⟩

theorem cAddr_ne_outAddr (r₁ row₁ col₁ N₁ r₂ row₂ col₂ N₂ : Nat) :
    cAddr r₁ row₁ col₁ N₁ ≠ outAddr r₂ row₂ col₂ N₂ := by
  intro h
  have := congrArg Addr.region h
  simp [cAddr, outAddr, cReg, outReg] at this

theorem outAddr_inj {r₁ row₁ col₁ r₂ row₂ col₂ N : Nat} (hN : 0 < N)
    (hc₁ : col₁ < N) (hc₂ : col₂ < N)
    (h : outAddr r₁ row₁ col₁ N = outAddr r₂ row₂ col₂ N) :
    r₁ = r₂ ∧ row₁ = row₂ ∧ col₁ = col₂ := by
  simp only [outAddr, Addr.mk.injEq, Space.global.injEq] at h
  obtain ⟨hrow, hcol⟩ := rowMajor_inj hN hc₁ hc₂ h.2.2
  exact ⟨h.1, hrow, hcol⟩

/-- Real-valued projection of a `MemCell`. -/
def cellReal (v : MemCell) : ℝ :=
  match v.readAs .real with
  | some (some x) => x
  | _ => 0

@[simp] theorem cellReal_real (x : ℝ) : cellReal (MemCell.real x) = x := rfl

/-- 2D CTA agent `(rank, [bx, by_])`, matching `with T.Kernel(gridM, gridN, threads=threads) as (bx, by)`. -/
def ctaAgent (rank bx by_ : Nat) : Agent := .cta ⟨rank, [bx, by_]⟩

theorem ctaAgent_inj {r₁ bx₁ by₁ r₂ bx₂ by₂ : Nat}
    (h : ctaAgent r₁ bx₁ by₁ = ctaAgent r₂ bx₂ by₂) :
    r₁ = r₂ ∧ bx₁ = bx₂ ∧ by₁ = by₂ := by
  simp only [ctaAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨h.1, h.2.1, h.2.2⟩

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem idleSegment_sound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h _ _; cases h; rfl
  · intro s s' h; cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ hloc; refine ⟨rfl, rfl, fun u hu => ?_⟩
    cases hu; exact ⟨t, rfl, fun _ hp => False.elim hp, hloc⟩

/-- Parameterized shard-visit schedule for K13 and its single-mutation negative controls. -/
structure RingSchedule where
  steps : Nat
  hSteps : 0 < steps
  shardAt : Nat → Nat

/-- Exact K13 shard schedule matching `References.lean`:
step `0` reads `initShard`, step `s + 1` reads `loopShard s` for `s < num_splits - 1`. -/
def k13Schedule (G : RingGeom) : RingSchedule where
  steps := G.num_splits
  hSteps := G.hSplits
  shardAt s :=
    if s = 0 then initShard G.num_splits G.begin_idx
    else loopShard G.num_splits G.begin_idx (s - 1)

/-- Number of elements per CTA tile (`block_M * block_N`). -/
def tileSize (G : RingGeom) : Nat := G.block_M * G.block_N

theorem tileSize_pos (G : RingGeom) : 0 < tileSize G :=
  Nat.mul_pos G.hBM G.hBN

/-- Row of linear tile element `t < block_M * block_N` within CTA `(bx, by_)`. -/
def elemRow (G : RingGeom) (bx t : Nat) : Nat := tileRow G bx (t / G.block_N)

/-- Column of linear tile element `t < block_M * block_N` within CTA `(bx, by_)`. -/
def elemCol (G : RingGeom) (by_ t : Nat) : Nat := tileCol G by_ (t % G.block_N)

theorem elemRow_lt {G : RingGeom} (hV : ValidGeom G) {bx t : Nat}
    (hbx : bx < G.gridM) (ht : t < tileSize G) :
    elemRow G bx t < G.M_per_rank :=
  tileRow_lt hV hbx (Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm]))

theorem elemCol_lt {G : RingGeom} (hV : ValidGeom G) {by_ t : Nat}
    (hby : by_ < G.gridN) :
    elemCol G by_ t < G.N :=
  tileCol_lt hV hby (Nat.mod_lt _ G.hBN)

theorem elemCoord_inj {G : RingGeom} (hV : ValidGeom G)
    {bx₁ by₁ t₁ bx₂ by₂ t₂ : Nat}
    (_hbx₁ : bx₁ < G.gridM) (hby₁ : by₁ < G.gridN) (ht₁ : t₁ < tileSize G)
    (_hbx₂ : bx₂ < G.gridM) (hby₂ : by₂ < G.gridN) (ht₂ : t₂ < tileSize G)
    (heq : outAddr G.rank (elemRow G bx₁ t₁) (elemCol G by₁ t₁) G.N =
           outAddr G.rank (elemRow G bx₂ t₂) (elemCol G by₂ t₂) G.N) :
    bx₁ = bx₂ ∧ by₁ = by₂ ∧ t₁ = t₂ := by
  have hc₁ : elemCol G by₁ t₁ < G.N := elemCol_lt hV hby₁
  have hc₂ : elemCol G by₂ t₂ < G.N := elemCol_lt hV hby₂
  obtain ⟨_, hrow, hcol⟩ := outAddr_inj G.hN hc₁ hc₂ heq
  have hli₁ : t₁ / G.block_N < G.block_M := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have hli₂ : t₂ / G.block_N < G.block_M := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  obtain ⟨hbx, hdiv⟩ := tileRow_inj hli₁ hli₂ hrow
  obtain ⟨hby, hmod⟩ := tileCol_inj (Nat.mod_lt _ G.hBN) (Nat.mod_lt _ G.hBN) hcol
  have ht : t₁ = t₂ := by
    rw [← Nat.div_add_mod t₁ G.block_N, ← Nat.div_add_mod t₂ G.block_N, hdiv, hmod]
  exact ⟨hbx, hby, ht⟩

/-- Distinct CTAs `(bx₁, by₁) ≠ (bx₂, by₂)` write strictly disjoint output addresses. -/
theorem distinct_cta_disjoint_output_tiles {G : RingGeom} (hV : ValidGeom G)
    {bx₁ by₁ t₁ bx₂ by₂ t₂ : Nat}
    (hbx₁ : bx₁ < G.gridM) (hby₁ : by₁ < G.gridN) (ht₁ : t₁ < tileSize G)
    (hbx₂ : bx₂ < G.gridM) (hby₂ : by₂ < G.gridN) (ht₂ : t₂ < tileSize G)
    (hne : (bx₁, by₁) ≠ (bx₂, by₂)) :
    outAddr G.rank (elemRow G bx₁ t₁) (elemCol G by₁ t₁) G.N ≠
    outAddr G.rank (elemRow G bx₂ t₂) (elemCol G by₂ t₂) G.N := by
  intro heq
  obtain ⟨hbx, hby, _⟩ := elemCoord_inj hV hbx₁ hby₁ ht₁ hbx₂ hby₂ ht₂ heq
  exact hne (Prod.ext hbx hby)

/-- Partial exact real sum over steps `0 .. q - 1` of schedule `S`. -/
def schedPrefixSum (G : RingGeom) (S : RingSchedule) (init : DistState)
    (row col : Nat) : Nat → ℝ
  | 0 => 0
  | q + 1 =>
    schedPrefixSum G S init row col q +
      cellReal (init.cell (cAddr G.rank (S.shardAt q * G.M_per_rank + row) col G.N))

theorem k13_schedPrefixSum_eq_kernelAccumReal (G : RingGeom) (init : DistState)
    (row col : Nat) :
    schedPrefixSum G (k13Schedule G) init row col G.num_splits =
      kernelAccumReal G.num_splits G.begin_idx
        (fun r => cellReal (init.cell (cAddr G.rank (r * G.M_per_rank + row) col G.N))) := by
  set val : Nat → ℝ := fun r =>
    cellReal (init.cell (cAddr G.rank (r * G.M_per_rank + row) col G.N))
  have hgen : ∀ k : Nat,
      schedPrefixSum G (k13Schedule G) init row col (k + 1) =
        (List.range k).foldl (fun acc i => acc + val (loopShard G.num_splits G.begin_idx i))
          (val (initShard G.num_splits G.begin_idx)) := by
    intro k
    induction k with
    | zero =>
      simp [schedPrefixSum, k13Schedule, val]
    | succ m ih =>
      rw [schedPrefixSum, ih, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      simp [k13Schedule, val]
  have hn : G.num_splits = (G.num_splits - 1) + 1 := by have := G.hSplits; omega
  conv_lhs => rw [hn]
  exact hgen (G.num_splits - 1)

theorem k13_schedPrefixSum_eq_sum (G : RingGeom) (init : DistState) (row col : Nat) :
    schedPrefixSum G (k13Schedule G) init row col G.num_splits =
      ∑ r : Fin G.num_splits,
        cellReal (init.cell (cAddr G.rank (r.val * G.M_per_rank + row) col G.N)) := by
  rw [k13_schedPrefixSum_eq_kernelAccumReal]
  have hEq :
      kernelAccumReal G.num_splits G.begin_idx
        (fun r => cellReal (init.cell (cAddr G.rank (r * G.M_per_rank + row) col G.N))) =
      kernelAccumReal G.num_splits G.begin_idx
        (fun r => if h : r < G.num_splits then
          cellReal (init.cell (cAddr G.rank (r * G.M_per_rank + row) col G.N)) else 0) := by
    unfold kernelAccumReal
    dsimp only
    have h0 : initShard G.num_splits G.begin_idx < G.num_splits := Nat.mod_lt _ G.hSplits
    rw [dif_pos h0]
    congr 1
    funext acc i
    have hi : loopShard G.num_splits G.begin_idx i < G.num_splits := Nat.mod_lt _ G.hSplits
    rw [dif_pos hi]
  rw [hEq]
  exact kernelAccumReal_eq_sum G.hSplits G.begin_idx
    (fun r => cellReal (init.cell (cAddr G.rank (r.val * G.M_per_rank + row) col G.N)))

/-- Program counter for one CTA `(bx, by_)` in `ringLaunch`. -/
inductive RingPC where
  | loadShard (bx by_ t q : Nat) (acc : ℝ)
  | storeOut (bx by_ t : Nat) (val : ℝ)
  | done

noncomputable def ringStep (G : RingGeom) (S : RingSchedule) (a : Agent) : RingPC → Next RingPC
  | .loadShard bx by_ t q acc =>
    if bx < G.gridM ∧ by_ < G.gridN ∧ t < tileSize G ∧ q < S.steps then
      let row := elemRow G bx t
      let col := elemCol G by_ t
      .emitGroup ⟨a, .access .load (cAddr G.rank (S.shardAt q * G.M_per_rank + row) col G.N) .plain,
          .noValue⟩ []
        fun vs =>
          let acc' := match vs with | [some v] => acc + cellReal v | _ => acc
          if q + 1 < S.steps then .loadShard bx by_ t (q + 1) acc'
          else .storeOut bx by_ t acc'
    else .finish
  | .storeOut bx by_ t val =>
    if bx < G.gridM ∧ by_ < G.gridN ∧ t < tileSize G then
      let row := elemRow G bx t
      let col := elemCol G by_ t
      .emitGroup ⟨a, .access .store (outAddr G.rank row col G.N) .plain,
          .store (MemCell.real val)⟩ []
        fun _ =>
          if t + 1 < tileSize G then .loadShard bx by_ (t + 1) 0 0 else .done
    else .finish
  | .done => .finish

def ringStart (G : RingGeom) : Agent → Option RingPC
  | .cta ⟨r, [bx, by_]⟩ =>
    if r = G.rank ∧ bx < G.gridM ∧ by_ < G.gridN then some (.loadShard bx by_ 0 0 0) else none
  | _ => none

/-- Multi-CTA single-rank S4 launch for `kernel_ring_reduce_tma` (and its schedule variants).
Uses `reach := .global` and `gridRank _ := 2` matching the 2D `(bx, by)` grid. -/
noncomputable def ringLaunch (G : RingGeom) (S : RingSchedule) (w : CellWrites) : Launch RingPC where
  program a := ⟨fun _ => idleSegment a, fun pc _ => ringStep G S a pc⟩
  start := ringStart G
  symm _ := false
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- The canonical K13 S4 launch (`ringLaunch` instantiated with `k13Schedule`). -/
noncomputable def k13Launch (G : RingGeom) (w : CellWrites) : Launch RingPC :=
  ringLaunch G (k13Schedule G) w

/-- No transfer initiation appears in `h`. -/
def NoInitiates (h : History) : Prop :=
  ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)

private theorem not_inFlight_of_noInitiates {h : History} (hno : NoInitiates h) (q : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) q := by
  rintro ⟨t, hpos, _⟩
  have hzero : t.pending (h.filterMap Occurrence.event?) = 0 := by
    unfold Transfer.pending
    have hcnt : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
      rw [List.countP_eq_zero]
      intro y hy
      simp only [List.mem_filterMap] at hy
      obtain ⟨occ, hocc, hev⟩ := hy
      simp only [decide_eq_true_eq]
      intro heq
      cases y with
      | mk a ev =>
        simp only at heq
        subst heq
        exact hno occ hocc a t hev
    omega
  omega

/-- `SoundLaunch` holds for `ringLaunch G S w` for every geometry `G`, schedule `S`,
and `CellWrites` `w`. -/
theorem ringLaunch_sound (G : RingGeom) (S : RingSchedule) (w : CellWrites) :
    SoundLaunch (ringLaunch G S w) := by
  let l := ringLaunch G S w
  have hStartCta : ∀ a pc, ringStart G a = some pc → ∃ c, a = .cta c := by
    intro a pc h
    cases a with
    | cta c => exact ⟨c, rfl⟩
    | _ => simp [ringStart] at h
  have hStartLen : ∀ a c, (ringStart G a).isSome → a.cta? = some c → c.pid.length = 2 := by
    intro a c hs hc
    cases a with
    | cta k =>
      simp only [Agent.cta?, Option.some.injEq] at hc
      subst hc
      cases k with
      | mk r pid =>
        cases pid with
        | nil => simp [ringStart] at hs
        | cons x xs =>
          cases xs with
          | nil => simp [ringStart] at hs
          | cons y ys =>
            cases ys with
            | nil => rfl
            | cons _ _ => simp [ringStart] at hs
    | rank _ => simp [Agent.cta?] at hc
    | group _ _ => simp [ringStart] at hs
    | thread _ _ _ => simp [ringStart] at hs
  have hStep : ∀ a pc h t k, ringStep G S a pc = .emitGroup h t k →
      h.actor = a ∧ t = [] ∧
      (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
      (∀ tr, h.event ≠ .initiate tr) := by
    intro a pc h t k heq
    cases pc with
    | loadShard bx by_ ti q acc =>
      simp only [ringStep] at heq
      split at heq
      · cases heq
        exact ⟨rfl, rfl, (fun b hb => by simp [Event.bump?] at hb),
          (fun _ _ _ _ hw => by cases hw), (fun _ hi => by cases hi)⟩
      · cases heq
    | storeOut bx by_ ti val =>
      simp only [ringStep] at heq
      split at heq
      · cases heq
        exact ⟨rfl, rfl, (fun b hb => by simp [Event.bump?] at hb),
          (fun _ _ _ _ hw => by cases hw), (fun _ hi => by cases hi)⟩
      · cases heq
    | done => cases heq
  let Inv : Config RingPC → Prop := fun s =>
    (∀ a h t k, s.pc a = some (.waiting h t k) →
      h.actor = a ∧ t = [] ∧
      (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
      (∀ tr, h.event ≠ .initiate tr)) ∧
    (∀ x ∈ s.history, ∀ a, x.program? = some a → x.owner = a) ∧
    (∀ x ∈ s.history, ∀ e, x.event? = some e →
      (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, e.2 = .wait c cmp n m → ¬ c.IsBarrier)) ∧
    s.pending = [] ∧
    (∀ x ∈ s.history, ∀ a, x.program? = some a → ∃ c, a = .cta c) ∧
    (∀ a, (s.pc a).isSome → ∃ c, a = .cta c)
  have hInit : ∀ s : DistState, Inv (l.initial s) := fun s => by
    refine ⟨fun a h t k hp => ?_, by simp [Launch.initial, l], by simp [Launch.initial, l],
      rfl, by simp [Launch.initial, l], fun a ha => ?_⟩
    · simp only [Launch.initial, l, ringLaunch] at hp
      cases hs : ringStart G a <;> simp [hs] at hp
    · simp only [Launch.initial, l, ringLaunch] at ha
      cases hs : ringStart G a with
      | none => simp [hs] at ha
      | some pc => exact hStartCta a pc hs
  have hStepInv : ∀ {s u : Config RingPC} {c : Choice}, Inv s → step l s c u → Inv u := by
    intro s u c inv mv
    rcases inv with ⟨hwait, hown, hnobar, hpend, hhistCta, hcta⟩
    cases mv with
    | @segment a pc seg mem atPC segEq =>
      have hactCta : ∃ k, a = .cta k := hcta a (by simp [atPC])
      refine ⟨fun b h t k hp => ?_, fun x hx b hpb => ?_, fun x hx e he => ?_,
        hpend, fun x hx b hpb => ?_, fun b hb => ?_⟩
      · by_cases hba : b = a
        · subst hba
          simp only [Function.update_self] at hp
          cases hnx : ringStep G S b pc <;> simp [l, ringLaunch, hnx, Next.cursor] at hp
          rcases hp with ⟨rfl, rfl, rfl⟩
          exact hStep b pc _ _ _ hnx
        · simp only [Function.update_of_ne hba] at hp
          exact hwait b h t k hp
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hown x hx b hpb
        · simp only [l, ringLaunch, idleSegment] at segEq; subst segEq
          simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb; rfl
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hnobar x hx e he
        · simp [Occurrence.event?] at he
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hhistCta x hx b hpb
        · simp only [l, ringLaunch, idleSegment] at segEq; subst segEq
          simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb; exact hactCta
      · by_cases hba : b = a
        · subst hba; exact hactCta
        · simp only [Function.update_of_ne hba] at hb; exact hcta b hb
    | @fire a h t k mFinal values atPC owned events =>
      have hactCta : ∃ k, a = .cta k := hcta a (by simp [atPC])
      obtain ⟨hact, rfl, hnb1, hnb2, hni⟩ := hwait a h t k atPC
      cases events with
      | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
        cases rest with
        | nil =>
          have hpend' : pend' = [] := by
            cases fire with
            | initiate _ tr _ => exact (hni tr rfl).elim
            | _ => exact hpend
          refine ⟨fun b h' t' k' hp => ?_, fun x hx b hpb => ?_, fun x hx e he => ?_,
            hpend', fun x hx b hpb => ?_, fun b hb => ?_⟩
          · by_cases hba : b = a
            · subst hba; simp at hp
            · simp only [Function.update_of_ne hba] at hp; exact hwait b h' t' k' hp
          · simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hown x hx b hpb
            · simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb; exact hact
          · simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hnobar x hx e he
            · simp only [Occurrence.event?, Option.some.injEq] at he; subst he; exact ⟨hnb1, hnb2⟩
          · simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hhistCta x hx b hpb
            · simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb; exact hactCta
          · by_cases hba : b = a
            · subst hba; exact hactCta
            · simp only [Function.update_of_ne hba] at hb; exact hcta b hb
    | @deliver pre post o b old outstanding =>
      rw [hpend] at outstanding; simp at outstanding
  have hRunInv : ∀ {s : DistState} {cs : Schedule} {f : Config RingPC},
      Run l (l.initial s) cs f → Inv f := by
    intro s cs f run
    have h0 := hInit s
    generalize hinit : l.initial s = c0 at run h0
    clear hinit
    induction run with
    | nil => exact h0
    | cons first _ ih => exact ih (hStepInv h0 first)
  exact {
    localNext := fun _ _ _ _ _ _ => rfl
    footprints := fun a _ => idleSegment_sound a
    pidLength := fun a c hs hc => hStartLen a c hs hc
    groups := fun a pc _ h t k heq => by
      obtain ⟨rfl, rfl, _⟩ := hStep a pc h t k heq
      exact ⟨Or.inl rfl, fun x hx => by
        simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _⟩
    nestedPath := fun _ _ _ run x hx y hy a hxa hya => by
      have inv := hRunInv run
      rw [inv.2.1 x hx a hxa, inv.2.1 y hy a hya]
      exact Or.inl (agent_within_self _)
    uniqueThreadPath := fun _ _ _ run x hx _ _ c g t hxt _ a _ hxa _ => by
      have inv := hRunInv run
      have hown := inv.2.1 x hx a hxa
      obtain ⟨k, rfl⟩ := inv.2.2.2.2.1 x hx a hxa
      rw [hown] at hxt; cases hxt
    rosters := fun _ _ f run => by
      have inv := hRunInv run
      intro pre x post htr c hbar
      have hxtr : x ∈ f.trace := by rw [htr]; simp
      simp only [Machine.trace, List.mem_filterMap] at hxtr
      obtain ⟨occ, hocc, hev⟩ := hxtr
      obtain ⟨hnb1, hnb2⟩ := inv.2.2.1 occ hocc x hev
      exact ⟨fun b hb hbc => (hnb1 b hb (hbc ▸ hbar)).elim,
        fun cmp n m members hw _ => (hnb2 c cmp n m hw hbar).elim⟩
  }

/-! ### Generic S4 Invariant & Operational Correctness for `ringLaunch` -/

private theorem getElem?_append_cases {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) :
    (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hi : i < l.length
  · rw [List.getElem?_append_left hi] at h
    exact Or.inl ⟨hi, h⟩
  · by_cases heq : i = l.length
    · subst heq; simp at h; exact Or.inr ⟨rfl, h.symm⟩
    · have hge : (l ++ [x]).length ≤ i := by simp; omega
      rw [List.getElem?_eq_none hge] at h
      cases h

private theorem sum_update_sub_lt {M N : Nat} (st : Fin M → Fin N → Nat) (cap : Nat)
    (bx : Fin M) (by_ : Fin N) (hlt : st bx by_ < cap) :
    (∑ bx' : Fin M, ∑ by' : Fin N, (cap - (if bx' = bx ∧ by' = by_ then st bx by_ + 1 else st bx' by'))) <
    (∑ bx' : Fin M, ∑ by' : Fin N, (cap - st bx' by')) := by
  apply Finset.sum_lt_sum
  · intro bx' _
    apply Finset.sum_le_sum
    intro by' _
    by_cases h : bx' = bx ∧ by' = by_
    · rcases h with ⟨rfl, rfl⟩; simp; omega
    · simp [h]
  · refine ⟨bx, Finset.mem_univ bx, ?_⟩
    apply Finset.sum_lt_sum
    · intro by' _
      by_cases h : by' = by_
      · subst h; simp; omega
      · simp [h]
    · exact ⟨by_, Finset.mem_univ by_, by simp; omega⟩

private theorem hb_of_same_program {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i j : Nat} {x y : Occurrence} {a : Agent}
    (hij : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem not_pendingFence_of_no_pend {P : Type} {c : Config P}
    (hpend : c.pending = []) (x : Emission) :
    ¬ PendingFence c.toMachine x := by
  rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
    (change old ∈ c.pending at hold; rw [hpend] at hold; simp at hold)

private theorem mk_singleton_fire_step {P : Type} {l : Launch P} {s : Config P}
    {a : Agent} {h : Emission} {k : List (Option MemCell) → P}
    {mem' : DistState} {pend' : List Outstanding} {v : Option MemCell}
    (atPC : s.pc a = some (.waiting h [] k))
    (hact : h.actor = a)
    (hacc : h.event.AccessibleBy l.symm h.actor)
    (hfree : ∀ k' p m, (k', p, m) ∈ h.event.accesses → ¬ InFlight s.trace p)
    (hord : ¬ PendingFence s.toMachine h)
    (hfire : Fire l s.toMachine h mem' pend' v) :
    ∃ next, step l s (.agent a) next :=
  ⟨_, step.fire atPC (fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx; rw [hact]; exact agent_within_self a)
    (FireGroup.cons hacc hfree hord hfire (FireGroup.nil _))⟩

private def rStride (S : RingSchedule) : Nat := 2 * (S.steps + 1)
private def rMaxStage (G : RingGeom) (S : RingSchedule) : Nat := tileSize G * rStride S + 1

private theorem rStride_pos (S : RingSchedule) : 0 < rStride S := by
  unfold rStride; omega

private noncomputable def rCursor (G : RingGeom) (S : RingSchedule) (init : DistState)
    (bx : Fin G.gridM) (by_ : Fin G.gridN) (s : Nat) : Option (Cursor RingPC) :=
  if s < tileSize G * rStride S then
    let t := s / rStride S
    let rem := s % rStride S
    let row := elemRow G bx.val t
    let col := elemCol G by_.val t
    if rem < 2 * S.steps then
      let q := rem / 2
      let acc := schedPrefixSum G S init row col q
      if rem % 2 = 0 then
        some (.ready (.loadShard bx.val by_.val t q acc))
      else
        some (.waiting
          ⟨ctaAgent G.rank bx.val by_.val,
           .access .load (cAddr G.rank (S.shardAt q * G.M_per_rank + row) col G.N) .plain,
           .noValue⟩ []
          fun vs =>
            let acc' := match vs with | [some v] => acc + cellReal v | _ => acc
            if q + 1 < S.steps then .loadShard bx.val by_.val t (q + 1) acc'
            else .storeOut bx.val by_.val t acc')
    else
      let val := schedPrefixSum G S init row col S.steps
      if rem % 2 = 0 then
        some (.ready (.storeOut bx.val by_.val t val))
      else
        some (.waiting
          ⟨ctaAgent G.rank bx.val by_.val,
           .access .store (outAddr G.rank row col G.N) .plain,
           .store (MemCell.real val)⟩ []
          fun _ =>
            if t + 1 < tileSize G then .loadShard bx.val by_.val (t + 1) 0 0 else .done)
  else if s = tileSize G * rStride S then
    some (.ready .done)
  else
    none

private abbrev rSlotWritten (S : RingSchedule) (s t : Nat) : Prop :=
  (t + 1) * rStride S ≤ s

private structure RingInvAt (G : RingGeom) (S : RingSchedule) (init : DistState)
    (c : Config RingPC) (st : Fin G.gridM → Fin G.gridN → Nat) : Prop where
  pending_empty : c.pending = []
  no_init : NoInitiates c.history
  st_le : ∀ bx by_, st bx by_ ≤ rMaxStage G S
  pc_active : ∀ bx by_, c.pc (ctaAgent G.rank bx.val by_.val) = rCursor G S init bx by_ (st bx by_)
  pc_inactive : ∀ a,
    (∀ bx : Fin G.gridM, ∀ by_ : Fin G.gridN, a ≠ ctaAgent G.rank bx.val by_.val) → c.pc a = none
  out_mem : ∀ bx : Fin G.gridM, ∀ by_ : Fin G.gridN, ∀ t < tileSize G,
    if rSlotWritten S (st bx by_) t then
      c.mem.cell (outAddr G.rank (elemRow G bx.val t) (elemCol G by_.val t) G.N) =
        MemCell.real (schedPrefixSum G S init (elemRow G bx.val t) (elemCol G by_.val t) S.steps)
    else
      c.mem.cell (outAddr G.rank (elemRow G bx.val t) (elemCol G by_.val t) G.N) =
        init.cell (outAddr G.rank (elemRow G bx.val t) (elemCol G by_.val t) G.N)
  frame : ∀ addr,
    (∀ bx : Fin G.gridM, ∀ by_ : Fin G.gridN, ∀ t < tileSize G,
      addr ≠ outAddr G.rank (elemRow G bx.val t) (elemCol G by_.val t) G.N) →
    c.mem.cell addr = init.cell addr
  hist_access : ∀ (i : Nat) (occ : Occurrence) (addr : Addr) (k : AccessKind) (m : Dist.Mode),
    c.history[i]? = some occ → occ.access addr k m →
    (∃ r c0, addr = cAddr G.rank r c0 G.N ∧ k = .load ∧ m = .plain) ∨
    (∃ bx : Fin G.gridM, ∃ by_ : Fin G.gridN, ∃ t < tileSize G,
      addr = outAddr G.rank (elemRow G bx.val t) (elemCol G by_.val t) G.N ∧
      occ.program? = some (ctaAgent G.rank bx.val by_.val) ∧ k = .store ∧ m = .plain)

private theorem rCursor_zero (G : RingGeom) (S : RingSchedule) (init : DistState)
    (bx : Fin G.gridM) (by_ : Fin G.gridN) :
    rCursor G S init bx by_ 0 = some (.ready (.loadShard bx.val by_.val 0 0 0)) := by
  have hpos : 0 < tileSize G * rStride S := Nat.mul_pos (tileSize_pos G) (rStride_pos S)
  have h2S : 0 < 2 * S.steps := by have := S.hSteps; omega
  simp [rCursor, hpos, h2S, schedPrefixSum]

private theorem RingInvAt.init (G : RingGeom) (S : RingSchedule) (w : CellWrites)
    (init : DistState) :
    RingInvAt G S init ((ringLaunch G S w).initial init) (fun _ _ => 0) where
  pending_empty := rfl
  no_init := by simp [NoInitiates, Launch.initial]
  st_le _ _ := Nat.zero_le _
  pc_active bx by_ := by
    simp only [Launch.initial, ringLaunch, ringStart, ctaAgent, bx.isLt, by_.isLt,
      and_self, ↓reduceIte, Option.map_some]
    exact (rCursor_zero G S init bx by_).symm
  pc_inactive a hne := by
    simp only [Launch.initial, ringLaunch, ringStart]
    cases a with
    | cta c =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => rfl
        | cons bx xs =>
          cases xs with
          | nil => rfl
          | cons by_ ys =>
            cases ys with
            | cons _ _ => rfl
            | nil =>
              by_cases h : r = G.rank ∧ bx < G.gridM ∧ by_ < G.gridN
              · rcases h with ⟨rfl, hbx, hby⟩
                exact (hne ⟨bx, hbx⟩ ⟨by_, hby⟩ rfl).elim
              · simp [h]
    | _ => rfl
  out_mem bx by_ t _ := by
    have hnot : ¬ rSlotWritten S 0 t := by
      unfold rSlotWritten
      have : 0 < (t + 1) * rStride S := Nat.mul_pos (Nat.succ_pos t) (rStride_pos S)
      omega
    rw [if_neg hnot]; rfl
  frame _ _ := rfl
  hist_access _ _ _ _ _ h := by simp [Launch.initial] at h

private theorem ring_agent_cases {G : RingGeom} {S : RingSchedule} {init : DistState}
    {c : Config RingPC} {st} (inv : RingInvAt G S init c st)
    {a : Agent} {cur : Cursor RingPC} (hpc : c.pc a = some cur) :
    ∃ bx : Fin G.gridM, ∃ by_ : Fin G.gridN, a = ctaAgent G.rank bx.val by_.val := by
  by_contra h
  push Not at h
  rw [inv.pc_inactive a h] at hpc
  cases hpc

private theorem ring_cAddr_eq_init {G : RingGeom} {S : RingSchedule} {init : DistState}
    {c : Config RingPC} {st} (inv : RingInvAt G S init c st) (row col : Nat) :
    c.mem.cell (cAddr G.rank row col G.N) = init.cell (cAddr G.rank row col G.N) :=
  inv.frame (cAddr G.rank row col G.N)
    (fun _ _ _ _ => cAddr_ne_outAddr G.rank row col G.N G.rank _ _ G.N)

private theorem ring_step_preserves {G : RingGeom} (hV : ValidGeom G) {S : RingSchedule}
    {w : CellWrites} {init : DistState} {c u : Config RingPC} {ch : Choice} {st}
    (inv : RingInvAt G S init c st) (mv : step (ringLaunch G S w) c ch u) :
    ∃ st', RingInvAt G S init u st' ∧
      (∑ bx : Fin G.gridM, ∑ by_ : Fin G.gridN, (rMaxStage G S - st' bx by_)) <
      (∑ bx : Fin G.gridM, ∑ by_ : Fin G.gridN, (rMaxStage G S - st bx by_)) := by
  have hstridePos := rStride_pos S
  cases mv with
  | @deliver _ _ _ _ _ hpend =>
    rw [inv.pending_empty] at hpend; simp at hpend
  | @segment a pc seg mem atPC segEq hmem hacc hrun =>
    simp only [ringLaunch, idleSegment] at segEq; subst segEq
    simp only [Option.some.injEq] at hrun; subst hrun
    obtain ⟨bx, by_, rfl⟩ := ring_agent_cases inv atPC
    have hcur : rCursor G S init bx by_ (st bx by_) = some (.ready pc) := by
      rw [← inv.pc_active bx by_]; exact atPC
    let st' : Fin G.gridM → Fin G.gridN → Nat :=
      fun bx' by' => if bx' = bx ∧ by' = by_ then st bx by_ + 1 else st bx' by'
    have hltMax : st bx by_ < rMaxStage G S := by
      have hle := inv.st_le bx by_
      by_contra hge
      have heq : st bx by_ = rMaxStage G S := by omega
      rw [heq] at hcur
      unfold rCursor rMaxStage at hcur
      have h1 : ¬ tileSize G * rStride S + 1 < tileSize G * rStride S := by omega
      simp [h1] at hcur
    have hNextEq : (ringStep G S (ctaAgent G.rank bx.val by_.val) pc).cursor =
        rCursor G S init bx by_ (st bx by_ + 1) := by
      unfold rCursor at hcur ⊢
      by_cases hlt : st bx by_ < tileSize G * rStride S
      · rw [if_pos hlt] at hcur
        set t := st bx by_ / rStride S
        set rem := st bx by_ % rStride S
        have ht : t < tileSize G := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
        have hremLt : rem < rStride S := Nat.mod_lt _ hstridePos
        have hdm : rStride S * t + rem = st bx by_ := Nat.div_add_mod (st bx by_) (rStride S)
        have hremNotLast : rem + 1 < rStride S := by
          by_cases h2s : rem < 2 * S.steps
          · unfold rStride; omega
          · rw [if_neg h2s] at hcur
            by_cases hev : rem % 2 = 0
            · unfold rStride at hremLt ⊢; omega
            · rw [if_neg hev] at hcur; cases hcur
        have hdecomp : st bx by_ + 1 = rStride S * t + (rem + 1) := by omega
        have hdivSucc : (st bx by_ + 1) / rStride S = t := by
          rw [hdecomp, Nat.mul_add_div hstridePos, Nat.div_eq_of_lt hremNotLast, Nat.add_zero]
        have hmodSucc : (st bx by_ + 1) % rStride S = rem + 1 := by
          rw [hdecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt hremNotLast]
        have hlt1 : st bx by_ + 1 < tileSize G * rStride S := by
          have : (t + 1) * rStride S ≤ tileSize G * rStride S := Nat.mul_le_mul_right _ ht
          nlinarith
        rw [if_pos hlt1]; dsimp only; rw [hdivSucc, hmodSucc]
        by_cases h2s : rem < 2 * S.steps
        · rw [if_pos h2s] at hcur
          by_cases hev : rem % 2 = 0
          · rw [if_pos hev] at hcur; cases hcur
            have h2s1 : rem + 1 < 2 * S.steps := by omega
            have hodd : (rem + 1) % 2 ≠ 0 := by omega
            have hq : (rem + 1) / 2 = rem / 2 := by omega
            have hqLt : rem / 2 < S.steps := by omega
            rw [if_pos h2s1, if_neg hodd, hq]
            simp [ringStep, bx.isLt, by_.isLt, ht, hqLt, Next.cursor]
          · rw [if_neg hev] at hcur; cases hcur
        · rw [if_neg h2s] at hcur
          by_cases hev : rem % 2 = 0
          · rw [if_pos hev] at hcur; cases hcur
            have h2s1 : ¬ rem + 1 < 2 * S.steps := by omega
            have hodd : (rem + 1) % 2 ≠ 0 := by omega
            rw [if_neg h2s1, if_neg hodd]
            simp [ringStep, bx.isLt, by_.isLt, ht, Next.cursor]
          · rw [if_neg hev] at hcur; cases hcur
      · rw [if_neg hlt] at hcur
        by_cases heq : st bx by_ = tileSize G * rStride S
        · rw [if_pos heq] at hcur; cases hcur
          have h1 : ¬ st bx by_ + 1 < tileSize G * rStride S := by omega
          have h2 : st bx by_ + 1 ≠ tileSize G * rStride S := by omega
          rw [if_neg h1, if_neg h2]
          rfl
        · rw [if_neg heq] at hcur; cases hcur
    have hSlotEq : ∀ t', rSlotWritten S (st bx by_ + 1) t' ↔ rSlotWritten S (st bx by_) t' := by
      intro t'
      unfold rSlotWritten
      constructor
      · intro hge
        by_contra hltt
        have heq : st bx by_ + 1 = (t' + 1) * rStride S := by omega
        have hltB : st bx by_ < tileSize G * rStride S := by
          by_contra hgeB
          have : st bx by_ = tileSize G * rStride S := by unfold rMaxStage at hltMax; omega
          have hmod0 : (st bx by_ + 1) % rStride S = 0 := by rw [heq]; exact Nat.mul_mod_left _ _
          rw [this, Nat.add_mod, Nat.mul_mod_left, Nat.zero_add, Nat.mod_mod] at hmod0
          have : 1 % rStride S = 1 := Nat.mod_eq_of_lt (by unfold rStride; omega)
          omega
        rw [rCursor, if_pos hltB] at hcur
        have hmod : st bx by_ % rStride S = rStride S - 1 := by
          have : st bx by_ = t' * rStride S + (rStride S - 1) := by
            have : (t' + 1) * rStride S = t' * rStride S + rStride S := by ring
            omega
          rw [this, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
        have hnot2s : ¬ st bx by_ % rStride S < 2 * S.steps := by rw [hmod]; unfold rStride; omega
        have hodd : st bx by_ % rStride S % 2 ≠ 0 := by rw [hmod]; unfold rStride; omega
        simp [hnot2s, hodd] at hcur
      · intro h; omega
    refine ⟨st', {
      pending_empty := inv.pending_empty
      no_init := fun x hx b t hev => by
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.no_init x hx b t hev
        · simp [Occurrence.event?] at hev
      st_le := fun bx' by' => by
        dsimp only [st']
        by_cases h : bx' = bx ∧ by' = by_
        · rcases h with ⟨rfl, rfl⟩; simp; omega
        · simp [h]; exact inv.st_le bx' by'
      pc_active := fun bx' by' => by
        dsimp only [st', ringLaunch]
        by_cases h : bx' = bx ∧ by' = by_
        · rcases h with ⟨rfl, rfl⟩
          simp only [Function.update_self, and_self, ↓reduceIte]
          exact hNextEq
        · have hne : ctaAgent G.rank bx'.val by'.val ≠ ctaAgent G.rank bx.val by_.val := fun heq => by
            obtain ⟨_, h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
          simp only [Function.update_of_ne hne, h, ↓reduceIte]
          exact inv.pc_active bx' by'
      pc_inactive := fun b hne => by
        dsimp only [ringLaunch]
        rw [Function.update_of_ne (hne bx by_)]
        exact inv.pc_inactive b hne
      out_mem := fun bx' by' t' ht' => by
        dsimp only [st']
        by_cases h : bx' = bx ∧ by' = by_
        · rcases h with ⟨h1, h2⟩; subst h1; subst h2
          simp only [and_self, ↓reduceIte]
          have hm := inv.out_mem bx' by' t' ht'
          by_cases hw : rSlotWritten S (st bx' by') t'
          · rw [if_pos hw] at hm; rw [if_pos ((hSlotEq t').mpr hw)]; exact hm
          · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw ((hSlotEq t').mp hx))]; exact hm
        · simp only [h, ↓reduceIte]; exact inv.out_mem bx' by' t' ht'
      frame := inv.frame
      hist_access := fun i occ addr k m hi hacc' => by
        rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
        · exact inv.hist_access i occ addr k m hget hacc'
        · cases k <;> cases m <;> simp [Occurrence.access] at hacc'
    }, sum_update_sub_lt st (rMaxStage G S) bx by_ hltMax⟩
  | @fire a h t k mFinal values atPC owned events =>
    obtain ⟨bx, by_, rfl⟩ := ring_agent_cases inv atPC
    have hcur : rCursor G S init bx by_ (st bx by_) = some (.waiting h t k) := by
      rw [← inv.pc_active bx by_]; exact atPC
    have hltB : st bx by_ < tileSize G * rStride S := by
      by_contra hge
      unfold rCursor at hcur
      rw [if_neg hge] at hcur
      split at hcur <;> cases hcur
    set ti := st bx by_ / rStride S
    set rem := st bx by_ % rStride S
    have hti : ti < tileSize G := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hremLt : rem < rStride S := Nat.mod_lt _ hstridePos
    have hltMax : st bx by_ < rMaxStage G S := by unfold rMaxStage; omega
    let st' : Fin G.gridM → Fin G.gridN → Nat :=
      fun bx' by' => if bx' = bx ∧ by' = by_ then st bx by_ + 1 else st bx' by'
    unfold rCursor at hcur
    rw [if_pos hltB] at hcur
    dsimp only at hcur
    by_cases h2s : rem < 2 * S.steps
    · -- Firing a plain load from `C`
      rw [if_pos h2s] at hcur
      by_cases hev : rem % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur
        cases hcur
        cases events with
        | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | load =>
              have hval :
                  c.mem.cell (cAddr G.rank (S.shardAt (rem / 2) * G.M_per_rank + elemRow G bx.val ti)
                    (elemCol G by_.val ti) G.N) =
                  init.cell (cAddr G.rank (S.shardAt (rem / 2) * G.M_per_rank + elemRow G bx.val ti)
                    (elemCol G by_.val ti) G.N) :=
                ring_cAddr_eq_init inv _ _
              have hNextPC :
                  some (.ready (
                    let acc' := schedPrefixSum G S init (elemRow G bx.val ti) (elemCol G by_.val ti) (rem / 2) +
                      cellReal (c.mem.cell (cAddr G.rank (S.shardAt (rem / 2) * G.M_per_rank + elemRow G bx.val ti)
                        (elemCol G by_.val ti) G.N))
                    if rem / 2 + 1 < S.steps then RingPC.loadShard bx.val by_.val ti (rem / 2 + 1) acc'
                    else RingPC.storeOut bx.val by_.val ti acc')) =
                  rCursor G S init bx by_ (st bx by_ + 1) := by
                rw [hval]
                have hremNotLast : rem + 1 < rStride S := by unfold rStride; omega
                have hdm : rStride S * ti + rem = st bx by_ := Nat.div_add_mod (st bx by_) (rStride S)
                have hdecomp : st bx by_ + 1 = rStride S * ti + (rem + 1) := by omega
                have hdivSucc : (st bx by_ + 1) / rStride S = ti := by
                  rw [hdecomp, Nat.mul_add_div hstridePos, Nat.div_eq_of_lt hremNotLast, Nat.add_zero]
                have hmodSucc : (st bx by_ + 1) % rStride S = rem + 1 := by
                  rw [hdecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt hremNotLast]
                have hlt1 : st bx by_ + 1 < tileSize G * rStride S := by
                  have : (ti + 1) * rStride S ≤ tileSize G * rStride S := Nat.mul_le_mul_right _ hti
                  nlinarith
                unfold rCursor
                rw [if_pos hlt1]; dsimp only; rw [hdivSucc, hmodSucc]
                by_cases hqNext : rem / 2 + 1 < S.steps
                · have h2s1 : rem + 1 < 2 * S.steps := by omega
                  have hev1 : (rem + 1) % 2 = 0 := by omega
                  have hq1 : (rem + 1) / 2 = rem / 2 + 1 := by omega
                  rw [if_pos hqNext, if_pos h2s1, if_pos hev1, hq1]
                  rfl
                · have h2s1 : ¬ rem + 1 < 2 * S.steps := by omega
                  have hev1 : (rem + 1) % 2 = 0 := by omega
                  have hqEnd : rem / 2 + 1 = S.steps := by omega
                  rw [if_neg hqNext, if_neg h2s1, if_pos hev1]
                  simp only [← hqEnd, schedPrefixSum]
              have hSlotEq : ∀ t', rSlotWritten S (st bx by_ + 1) t' ↔ rSlotWritten S (st bx by_) t' := by
                intro t'
                unfold rSlotWritten
                have hdm : rStride S * ti + rem = st bx by_ := Nat.div_add_mod (st bx by_) (rStride S)
                have hdecomp : st bx by_ = ti * rStride S + rem := by nlinarith
                have hremSmall : rem + 1 < rStride S := by unfold rStride; omega
                constructor
                · intro hge
                  by_contra hltt
                  have : (t' + 1) * rStride S = ti * rStride S + (rem + 1) := by omega
                  have hmod0 : (ti * rStride S + (rem + 1)) % rStride S = 0 := by
                    rw [← this]; exact Nat.mul_mod_left _ _
                  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hremSmall] at hmod0
                  omega
                · intro h; omega
              refine ⟨st', {
                pending_empty := inv.pending_empty
                no_init := fun x hx b tr hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b tr hev
                  · simp [Occurrence.event?] at hev
                st_le := fun bx' by' => by
                  dsimp only [st']
                  by_cases h : bx' = bx ∧ by' = by_
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2; simp; omega
                  · simp [h]; exact inv.st_le bx' by'
                pc_active := fun bx' by' => by
                  dsimp only [st']
                  by_cases h : bx' = bx ∧ by' = by_
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [Function.update_self, and_self, ↓reduceIte]
                    exact hNextPC
                  · have hne : ctaAgent G.rank bx'.val by'.val ≠ ctaAgent G.rank bx.val by_.val := fun heq => by
                      obtain ⟨_, h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
                    simp only [Function.update_of_ne hne, h, ↓reduceIte]
                    exact inv.pc_active bx' by'
                pc_inactive := fun b hne => by
                  dsimp only
                  rw [Function.update_of_ne (hne bx by_)]
                  exact inv.pc_inactive b hne
                out_mem := fun bx' by' t' ht' => by
                  dsimp only [st']
                  by_cases h : bx' = bx ∧ by' = by_
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [and_self, ↓reduceIte]
                    have hm := inv.out_mem bx' by' t' ht'
                    by_cases hw : rSlotWritten S (st bx' by') t'
                    · rw [if_pos hw] at hm; rw [if_pos ((hSlotEq t').mpr hw)]; exact hm
                    · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw ((hSlotEq t').mp hx))]; exact hm
                  · simp only [h, ↓reduceIte]; exact inv.out_mem bx' by' t' ht'
                frame := inv.frame
                hist_access := fun i occ addr k m hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
                  · exact inv.hist_access i occ addr k m hget hacc'
                  · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                    rcases hacc' with ⟨rfl, rfl, rfl⟩
                    exact Or.inl ⟨S.shardAt (rem / 2) * G.M_per_rank + elemRow G bx.val ti,
                      elemCol G by_.val ti, rfl, rfl, rfl⟩
              }, sum_update_sub_lt st (rMaxStage G S) bx by_ hltMax⟩
    · -- Firing a plain store to `output`
      rw [if_neg h2s] at hcur
      by_cases hev : rem % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur
        cases hcur
        cases events with
        | @cons _ _ _ pend' _ _ _ _ _ _ _ fire rest =>
          cases rest with
          | nil =>
            cases fire with
            | store =>
              have hremLast : rem = rStride S - 1 := by unfold rStride at hremLt ⊢; omega
              have hdm : rStride S * ti + rem = st bx by_ := Nat.div_add_mod (st bx by_) (rStride S)
              have hNextSt : st bx by_ + 1 = (ti + 1) * rStride S := by
                have : (ti + 1) * rStride S = rStride S * ti + rStride S := by ring
                omega
              have hNextPC :
                  some (.ready (if ti + 1 < tileSize G then RingPC.loadShard bx.val by_.val (ti + 1) 0 0 else .done)) =
                  rCursor G S init bx by_ (st bx by_ + 1) := by
                unfold rCursor
                rw [hNextSt]
                by_cases htNext : ti + 1 < tileSize G
                · have hlt1 : (ti + 1) * rStride S < tileSize G * rStride S :=
                    Nat.mul_lt_mul_of_pos_right htNext hstridePos
                  have h2Spos : 0 < 2 * S.steps := by have := S.hSteps; omega
                  rw [if_pos htNext, if_pos hlt1]
                  simp [Nat.mul_div_cancel _ hstridePos, Nat.mul_mod_left, h2Spos, schedPrefixSum]
                · have htEq : ti + 1 = tileSize G := by omega
                  rw [if_neg htNext, htEq]
                  simp
              refine ⟨st', {
                pending_empty := inv.pending_empty
                no_init := fun x hx b tr hev => by
                  simp only [List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact inv.no_init x hx b tr hev
                  · simp [Occurrence.event?] at hev
                st_le := fun bx' by' => by
                  dsimp only [st']
                  by_cases h : bx' = bx ∧ by' = by_
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2; simp; omega
                  · simp [h]; exact inv.st_le bx' by'
                pc_active := fun bx' by' => by
                  dsimp only [st']
                  by_cases h : bx' = bx ∧ by' = by_
                  · rcases h with ⟨h1, h2⟩; subst h1; subst h2
                    simp only [Function.update_self, and_self, ↓reduceIte]
                    exact hNextPC
                  · have hne : ctaAgent G.rank bx'.val by'.val ≠ ctaAgent G.rank bx.val by_.val := fun heq => by
                      obtain ⟨_, h1, h2⟩ := ctaAgent_inj heq; exact h ⟨Fin.ext h1, Fin.ext h2⟩
                    simp only [Function.update_of_ne hne, h, ↓reduceIte]
                    exact inv.pc_active bx' by'
                pc_inactive := fun b hne => by
                  dsimp only
                  rw [Function.update_of_ne (hne bx by_)]
                  exact inv.pc_inactive b hne
                out_mem := fun bx' by' t' ht' => by
                  dsimp only [st', ringLaunch]
                  by_cases hsame : bx' = bx ∧ by' = by_ ∧ t' = ti
                  · rcases hsame with ⟨h1, h2, h3⟩; subst h1; subst h2; subst h3
                    simp only [and_self, ↓reduceIte]
                    have hw : rSlotWritten S (st bx' by' + 1) ti := by
                      unfold rSlotWritten; omega
                    rw [if_pos hw, w.read_same]
                  · have hneAddr :
                        outAddr G.rank (elemRow G bx'.val t') (elemCol G by'.val t') G.N ≠
                        outAddr G.rank (elemRow G bx.val ti) (elemCol G by_.val ti) G.N := by
                      intro heq
                      obtain ⟨h1, h2, h3⟩ := elemCoord_inj hV bx'.isLt by'.isLt ht' bx.isLt by_.isLt hti heq
                      exact hsame ⟨Fin.ext h1, Fin.ext h2, h3⟩
                    rw [w.read_other _ _ _ _ hneAddr]
                    by_cases hbb : bx' = bx ∧ by' = by_
                    · rcases hbb with ⟨h1, h2⟩; subst h1; subst h2
                      have htne : t' ≠ ti := fun hx => hsame ⟨rfl, rfl, hx⟩
                      simp only [and_self, ↓reduceIte]
                      have hiff : rSlotWritten S (st bx' by' + 1) t' ↔ rSlotWritten S (st bx' by') t' := by
                        unfold rSlotWritten
                        rw [hNextSt]
                        constructor
                        · intro hle
                          have htle : t' + 1 ≤ ti + 1 := Nat.le_of_mul_le_mul_right hle hstridePos
                          have htlt : t' + 1 ≤ ti := by omega
                          have : (t' + 1) * rStride S ≤ ti * rStride S := Nat.mul_le_mul_right _ htlt
                          nlinarith
                        · intro h; omega
                      have hm := inv.out_mem bx' by' t' ht'
                      by_cases hw : rSlotWritten S (st bx' by') t'
                      · rw [if_pos hw] at hm; rw [if_pos (hiff.mpr hw)]; exact hm
                      · rw [if_neg hw] at hm; rw [if_neg (fun hx => hw (hiff.mp hx))]; exact hm
                    · simp only [hbb, ↓reduceIte]; exact inv.out_mem bx' by' t' ht'
                frame := fun addr haddr => by
                  dsimp only [ringLaunch]
                  rw [w.read_other _ _ _ _ (haddr bx by_ ti hti)]
                  exact inv.frame addr haddr
                hist_access := fun i occ addr k m hi hacc' => by
                  rcases getElem?_append_cases hi with ⟨_, hget⟩ | ⟨_, rfl⟩
                  · exact inv.hist_access i occ addr k m hget hacc'
                  · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc'
                    rcases hacc' with ⟨rfl, rfl, rfl⟩
                    exact Or.inr ⟨bx, by_, ti, hti, rfl, rfl, rfl, rfl⟩
              }, sum_update_sub_lt st (rMaxStage G S) bx by_ hltMax⟩

private theorem ring_inv_run {G : RingGeom} (hV : ValidGeom G) {S : RingSchedule}
    {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config RingPC}
    (run : Run (ringLaunch G S w) ((ringLaunch G S w).initial init) sched f) :
    ∃ st, RingInvAt G S init f st := by
  have h0 : ∃ st, RingInvAt G S init ((ringLaunch G S w).initial init) st :=
    ⟨fun _ _ => 0, RingInvAt.init G S w init⟩
  generalize hinit : (ringLaunch G S w).initial init = c0 at run h0
  clear hinit
  induction run with
  | nil => exact h0
  | cons mv _ ih =>
    obtain ⟨st, inv⟩ := h0
    obtain ⟨st', inv', _⟩ := ring_step_preserves hV inv mv
    exact ih ⟨st', inv'⟩

private theorem ring_active_has_step {G : RingGeom} {S : RingSchedule}
    {w : CellWrites} {init : DistState} {c : Config RingPC} {st}
    (inv : RingInvAt G S init c st) {a : Agent} {cur : Cursor RingPC}
    (hpc : c.pc a = some cur) :
    ∃ next, step (ringLaunch G S w) c (.agent a) next := by
  obtain ⟨bx, by_, rfl⟩ := ring_agent_cases inv hpc
  cases cur with
  | ready pc =>
    exact ⟨_, step.segment (seg := idleSegment (ctaAgent G.rank bx.val by_.val))
      hpc rfl rfl (by simp [idleSegment]) rfl⟩
  | waiting h t k =>
    have hcur : rCursor G S init bx by_ (st bx by_) = some (.waiting h t k) := by
      rw [← inv.pc_active bx by_]; exact hpc
    have hltB : st bx by_ < tileSize G * rStride S := by
      by_contra hge
      unfold rCursor at hcur; rw [if_neg hge] at hcur; split at hcur <;> cases hcur
    unfold rCursor at hcur; rw [if_pos hltB] at hcur; dsimp only at hcur
    by_cases h2s : st bx by_ % rStride S < 2 * S.steps
    · rw [if_pos h2s] at hcur
      by_cases hev : st bx by_ % rStride S % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur; cases hcur
        refine mk_singleton_fire_step hpc rfl ?_ ?_
          (not_pendingFence_of_no_pend inv.pending_empty _)
          (Fire.load _ _ _)
        · intro k' p m hm
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
          rcases hm with ⟨rfl, rfl, rfl⟩
          simp [AccessibleAt, Accessible, cAddr, ctaAgent, Agent.rankOf]
        · intro k' p m _
          exact not_inFlight_of_noInitiates inv.no_init p
    · rw [if_neg h2s] at hcur
      by_cases hev : st bx by_ % rStride S % 2 = 0
      · rw [if_pos hev] at hcur; cases hcur
      · rw [if_neg hev] at hcur; cases hcur
        refine mk_singleton_fire_step hpc rfl ?_ ?_
          (not_pendingFence_of_no_pend inv.pending_empty _)
          (Fire.store _ _ _ _)
        · intro k' p m hm
          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
          rcases hm with ⟨rfl, rfl, rfl⟩
          simp [AccessibleAt, Accessible, outAddr, ctaAgent, Agent.rankOf]
        · intro k' p m _
          exact not_inFlight_of_noInitiates inv.no_init p

theorem ringLaunch_noFault (G : RingGeom) (hV : ValidGeom G) (S : RingSchedule)
    (w : CellWrites) (init : DistState) :
    ∀ sched f, Run (ringLaunch G S w) ((ringLaunch G S w).initial init) sched f →
      ¬ Fault (ringLaunch G S w) f := by
  intro sched f run hfault
  obtain ⟨st, inv⟩ := ring_inv_run hV run
  rcases hfault with ⟨a, cur, hpc, hnostep, _⟩ | ⟨o, ho, _⟩
  · exact hnostep (ring_active_has_step inv hpc)
  · rw [inv.pending_empty] at ho; simp at ho

theorem ringLaunch_canComplete (G : RingGeom) (hV : ValidGeom G) (S : RingSchedule)
    (w : CellWrites) (init : DistState) :
    CanCompleteFromEveryPrefix (ringLaunch G S w) init := by
  let B : (Fin G.gridM → Fin G.gridN → Nat) → Nat := fun st =>
    ∑ bx : Fin G.gridM, ∑ by_ : Fin G.gridN, (rMaxStage G S - st bx by_)
  have hBound : ∀ {c0 : Config RingPC} {cs : Schedule} {f : Config RingPC} {st0},
      RingInvAt G S init c0 st0 → Run (ringLaunch G S w) c0 cs f →
      ∃ st, RingInvAt G S init f st ∧ cs.length + B st ≤ B st0 := by
    intro c0 cs f st0 inv0 run
    induction run generalizing st0 with
    | nil => exact ⟨st0, inv0, by simp⟩
    | cons mv _ ih =>
      obtain ⟨st1, inv1, hlt⟩ := ring_step_preserves hV inv0 mv
      obtain ⟨stF, invF, hle⟩ := ih inv1
      exact ⟨stF, invF, by dsimp only [B] at hle ⊢; simp only [List.length_cons]; omega⟩
  refine canComplete_of_bounded (B (fun _ _ => 0)) (fun cs f run => ?_) (fun cs f run hterm => ?_)
  · obtain ⟨st, _, hle⟩ := hBound (RingInvAt.init G S w init) run
    omega
  · obtain ⟨st, inv⟩ := ring_inv_run hV run
    refine ⟨fun a => ?_, fun o ho => by rw [inv.pending_empty] at ho; simp at ho⟩
    cases hpc : f.pc a with
    | none => rfl
    | some cur =>
      obtain ⟨next, hstep⟩ := ring_active_has_step inv hpc
      exact (hterm (.agent a) next hstep).elim

theorem ringLaunch_drf (G : RingGeom) (hV : ValidGeom G) (S : RingSchedule)
    (w : CellWrites) (init : DistState) :
    DRF (ringLaunch G S w) init := by
  intro sched f run hrace
  obtain ⟨st, inv⟩ := ring_inv_run hV run
  rcases hrace with ⟨i, j, x, y, p, kx, ky, mx, my, hij, hx, hy, hax, hay, hwr, _, hnohb⟩
  rcases inv.hist_access i x p kx mx hx hax with
    ⟨r₁, c₁, rfl, rfl, rfl⟩ | ⟨bx₁, by₁, t₁, ht₁, rfl, hpx, rfl, rfl⟩
  · rcases inv.hist_access j y (cAddr G.rank r₁ c₁ G.N) ky my hy hay with
      ⟨_, _, _, rfl, _⟩ | ⟨bx₂, by₂, t₂, _, hEq, _, _, _⟩
    · simp [AccessKind.writes] at hwr
    · exact (cAddr_ne_outAddr G.rank r₁ c₁ G.N G.rank _ _ G.N hEq).elim
  · rcases inv.hist_access j y (outAddr G.rank (elemRow G bx₁.val t₁) (elemCol G by₁.val t₁) G.N)
        ky my hy hay with
      ⟨r₂, c₂, hEq, _, _⟩ | ⟨bx₂, by₂, t₂, ht₂, hEq, hpy, _, _⟩
    · exact (cAddr_ne_outAddr G.rank r₂ c₂ G.N G.rank _ _ G.N hEq.symm).elim
    · obtain ⟨hbx, hby, _⟩ := elemCoord_inj hV bx₁.isLt by₁.isLt ht₁ bx₂.isLt by₂.isLt ht₂ hEq
      have hsame : ctaAgent G.rank bx₁.val by₁.val = ctaAgent G.rank bx₂.val by₂.val := by
        rw [hbx, hby]
      rw [← hsame] at hpy
      exact hnohb (hb_of_same_program hij hx hy hpx hpy)

theorem ringLaunch_completes (G : RingGeom) (hV : ValidGeom G) (S : RingSchedule)
    (w : CellWrites) (init : DistState) :
    Completes (ringLaunch G S w) init := by
  obtain ⟨sched, final, run, comp⟩ := ringLaunch_canComplete G hV S w init [] _ (.nil _)
  exact ⟨sched, final, run, comp, ringLaunch_drf G hV S w init sched final run⟩

/-- Exact final memory state of any completing run of `ringLaunch G S w`. -/
theorem ringLaunch_complete_mem {G : RingGeom} (hV : ValidGeom G) {S : RingSchedule}
    {w : CellWrites} {init : DistState} {sched : Schedule} {final : Config RingPC}
    (run : Run (ringLaunch G S w) ((ringLaunch G S w).initial init) sched final)
    (hcomp : Complete final) :
    (∀ row : Fin G.M_per_rank, ∀ col : Fin G.N,
      final.mem.cell (outAddr G.rank row.val col.val G.N) =
        MemCell.real (schedPrefixSum G S init row.val col.val S.steps)) ∧
    (∀ addr, (∀ row : Fin G.M_per_rank, ∀ col : Fin G.N,
      addr ≠ outAddr G.rank row.val col.val G.N) →
      final.mem.cell addr = init.cell addr) := by
  obtain ⟨st, inv⟩ := ring_inv_run hV run
  have hstMax : ∀ bx by_, st bx by_ = rMaxStage G S := by
    intro bx by_
    have hnone : final.pc (ctaAgent G.rank bx.val by_.val) = none :=
      hcomp.1 (ctaAgent G.rank bx.val by_.val)
    rw [inv.pc_active bx by_] at hnone
    have hle := inv.st_le bx by_
    by_contra hne
    unfold rCursor at hnone
    unfold rMaxStage at hle hne
    by_cases hlt : st bx by_ < tileSize G * rStride S
    · rw [if_pos hlt] at hnone; dsimp only at hnone
      split at hnone <;> split at hnone <;> cases hnone
    · have heq : st bx by_ = tileSize G * rStride S := by omega
      rw [if_neg hlt, if_pos heq] at hnone
      cases hnone
  refine ⟨fun row col => ?_, fun addr haddr => ?_⟩
  · have hbxLt : row.val / G.block_M < G.gridM := by
      have hmul := hV.gridM_mul_blockM
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hmul]; exact row.isLt)
    have hbyLt : col.val / G.block_N < G.gridN := by
      have hmul := hV.gridN_mul_blockN
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hmul]; exact col.isLt)
    let bx : Fin G.gridM := ⟨row.val / G.block_M, hbxLt⟩
    let by_ : Fin G.gridN := ⟨col.val / G.block_N, hbyLt⟩
    let li := row.val % G.block_M
    let lj := col.val % G.block_N
    have hli : li < G.block_M := Nat.mod_lt _ G.hBM
    have hlj : lj < G.block_N := Nat.mod_lt _ G.hBN
    let t := li * G.block_N + lj
    have ht : t < tileSize G := by
      dsimp only [t, tileSize]
      have h1 : (li + 1) * G.block_N ≤ G.block_M * G.block_N := Nat.mul_le_mul_right _ hli
      nlinarith
    have htDiv : t / G.block_N = li := by
      dsimp only [t]
      rw [Nat.mul_comm li, Nat.mul_add_div G.hBN, Nat.div_eq_of_lt hlj, Nat.add_zero]
    have htMod : t % G.block_N = lj := by
      dsimp only [t]
      rw [Nat.mul_comm li, Nat.mul_add_mod, Nat.mod_eq_of_lt hlj]
    have hrow : elemRow G bx.val t = row.val := by
      unfold elemRow tileRow
      rw [htDiv]
      dsimp only [bx, li]
      have := Nat.div_add_mod row.val G.block_M
      nlinarith
    have hcol : elemCol G by_.val t = col.val := by
      unfold elemCol tileCol
      rw [htMod]
      dsimp only [by_, lj]
      have := Nat.div_add_mod col.val G.block_N
      nlinarith
    have hm := inv.out_mem bx by_ t ht
    rw [hstMax bx by_] at hm
    have hw : rSlotWritten S (rMaxStage G S) t := by
      unfold rSlotWritten rMaxStage
      have : (t + 1) * rStride S ≤ tileSize G * rStride S := Nat.mul_le_mul_right _ ht
      omega
    rw [if_pos hw, hrow, hcol] at hm
    exact hm
  · exact inv.frame addr (fun bx by_ t ht =>
      haddr ⟨elemRow G bx.val t, elemRow_lt hV bx.isLt ht⟩
        ⟨elemCol G by_.val t, elemCol_lt hV by_.isLt⟩)

/-- Postcondition for `k13Launch G w`:
1. Every output cell `(row, col) ∈ Fin G.M_per_rank × Fin G.N` holds the exact order-independent
   sum across all `G.num_splits` shards in `C` (and matches `k13ReduceOrder.eval`).
2. Every cell outside `output[0..M_per_rank-1, 0..N-1]` (including all of `C`) is preserved. -/
def K13Post (G : RingGeom) (init : DistState) (final : Config RingPC) : Prop :=
  (∀ row : Fin G.M_per_rank, ∀ col : Fin G.N,
    let shardVal : Fin G.num_splits → ℝ :=
      fun r => cellReal (init.cell (cAddr G.rank (r.val * G.M_per_rank + row.val) col.val G.N))
    final.mem.cell (outAddr G.rank row.val col.val G.N) = MemCell.real (∑ r : Fin G.num_splits, shardVal r) ∧
    final.mem.cell (outAddr G.rank row.val col.val G.N) =
      MemCell.real ((k13ReduceOrder G.num_splits G.hSplits G.begin_idx).eval shardVal)) ∧
  (∀ addr, (∀ row : Fin G.M_per_rank, ∀ col : Fin G.N,
    addr ≠ outAddr G.rank row.val col.val G.N) →
    final.mem.cell addr = init.cell addr)

/-- Full S4 safety, progress, and exact-sum postcondition for `k13Launch G w` for arbitrary
valid geometry `G`, arbitrary `CellWrites` `w`, and arbitrary pre-gathered state `init`. -/
theorem k13_correct (G : RingGeom) (hV : ValidGeom G) (w : CellWrites) (init : DistState) :
    SoundLaunch (k13Launch G w) ∧
    DRF (k13Launch G w) init ∧
    (∀ sched f, Run (k13Launch G w) ((k13Launch G w).initial init) sched f → ¬ Fault (k13Launch G w) f) ∧
    CanCompleteFromEveryPrefix (k13Launch G w) init ∧
    Completes (k13Launch G w) init ∧
    ImplementsAll (k13Launch G w) init (K13Post G init) := by
  have hS := ringLaunch_sound G (k13Schedule G) w
  have hD := ringLaunch_drf G hV (k13Schedule G) w init
  have hN := ringLaunch_noFault G hV (k13Schedule G) w init
  have hC := ringLaunch_canComplete G hV (k13Schedule G) w init
  have hComp := ringLaunch_completes G hV (k13Schedule G) w init
  refine ⟨hS, hD, hN, hC, hComp, ⟨hS, hD, hN⟩, fun sched final run comp => ?_⟩
  obtain ⟨hout, hframe⟩ := ringLaunch_complete_mem hV run comp
  refine ⟨fun row col => ?_, hframe⟩
  have hcell : final.mem.cell (outAddr G.rank row.val col.val G.N) =
      MemCell.real (schedPrefixSum G (k13Schedule G) init row.val col.val G.num_splits) :=
    hout row col
  rw [k13_schedPrefixSum_eq_sum] at hcell
  exact ⟨hcell, hcell.trans (congrArg MemCell.real
    (k13ReduceOrder_eval_eq_sum G.hSplits G.begin_idx _).symm)⟩

/-! ## 5. Negative Controls (Symbolic & Launch-Level Failure Theorems) -/

/-- Negative control A: dropping one loop iteration (`num_splits - 2` instead of `num_splits - 1`). -/
def droppedIterAccumReal (num_splits begin_idx : Nat) (val : Nat → ℝ) : ℝ :=
  (List.range (num_splits - 2)).foldl
    (fun acc i => acc + val (loopShard num_splits begin_idx i))
    (val (initShard num_splits begin_idx))

/-- Mutated schedule for Negative Control A (`num_splits - 1` total shard reads instead of `num_splits`). -/
def droppedIterSchedule (G : RingGeom) (h2 : 2 ≤ G.num_splits) : RingSchedule where
  steps := G.num_splits - 1
  hSteps := by omega
  shardAt := (k13Schedule G).shardAt

noncomputable def k13DroppedIterLaunch (G : RingGeom) (h2 : 2 ≤ G.num_splits) (w : CellWrites) :
    Launch RingPC :=
  ringLaunch G (droppedIterSchedule G h2) w

/-- Symbolic negative control A: dropping the final `T.Pipelined` iteration omits shard
`begin_idx % num_splits`, reducing the accumulated sum by `C (begin_idx % num_splits)`. -/
theorem droppedIter_omits_begin_idx {num_splits : Nat} (h2 : 2 ≤ num_splits)
    (begin_idx : Nat) (C : Fin num_splits → ℝ) :
    let hS : 0 < num_splits := by omega
    let missing : Fin num_splits := ⟨begin_idx % num_splits, Nat.mod_lt _ hS⟩
    droppedIterAccumReal num_splits begin_idx (fun r => if h : r < num_splits then C ⟨r, h⟩ else 0) +
        C missing =
      ∑ r : Fin num_splits, C r := by
  intro hS missing
  have hlast : loopShard num_splits begin_idx (num_splits - 2) = begin_idx % num_splits := by
    unfold loopShard
    have hadd : num_splits - 2 + 1 + begin_idx + 1 = begin_idx + num_splits := by omega
    rw [hadd, Nat.add_mod_right]
  have hr : num_splits - 1 = (num_splits - 2) + 1 := by omega
  have hfull := kernelAccumReal_eq_sum hS begin_idx C
  unfold kernelAccumReal at hfull
  rw [hr, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil] at hfull
  dsimp only at hfull
  have hlt : loopShard num_splits begin_idx (num_splits - 2) < num_splits := Nat.mod_lt _ hS
  rw [dif_pos hlt] at hfull
  have hfin : (⟨loopShard num_splits begin_idx (num_splits - 2), hlt⟩ : Fin num_splits) = missing := by
    apply Fin.ext; exact hlast
  rw [hfin] at hfull
  exact hfull

/-- Negative control B: off-by-one `cur_rank` formula `(i + begin_idx + 1) % num_splits`
(missing `+ 1`), duplicating `initShard = (begin_idx + 1) % num_splits` and omitting
`begin_idx % num_splits`. -/
def offByOneLoopShard (num_splits begin_idx i : Nat) : Nat :=
  (i + begin_idx + 1) % num_splits

def offByOneAccumReal (num_splits begin_idx : Nat) (val : Nat → ℝ) : ℝ :=
  (List.range (num_splits - 1)).foldl
    (fun acc i => acc + val (offByOneLoopShard num_splits begin_idx i))
    (val (initShard num_splits begin_idx))

def offByOneSchedule (G : RingGeom) : RingSchedule where
  steps := G.num_splits
  hSteps := G.hSplits
  shardAt s :=
    if s = 0 then initShard G.num_splits G.begin_idx
    else offByOneLoopShard G.num_splits G.begin_idx (s - 1)

noncomputable def k13OffByOneLaunch (G : RingGeom) (w : CellWrites) : Launch RingPC :=
  ringLaunch G (offByOneSchedule G) w

/-- Symbolic negative control B: the off-by-one loop formula duplicates shard
`(begin_idx + 1) % num_splits` at `i = 0` and omits shard `begin_idx % num_splits`,
producing `(∑ r, C r) + C ((begin_idx + 1) % num_splits) - C (begin_idx % num_splits)`. -/
theorem offByOne_duplicates_init_and_omits_begin_idx {num_splits : Nat} (h2 : 2 ≤ num_splits)
    (begin_idx : Nat) (C : Fin num_splits → ℝ) :
    let hS : 0 < num_splits := by omega
    let dup : Fin num_splits := ⟨(begin_idx + 1) % num_splits, Nat.mod_lt _ hS⟩
    let missing : Fin num_splits := ⟨begin_idx % num_splits, Nat.mod_lt _ hS⟩
    offByOneLoopShard num_splits begin_idx 0 = initShard num_splits begin_idx ∧
    offByOneAccumReal num_splits begin_idx (fun r => if h : r < num_splits then C ⟨r, h⟩ else 0) +
        C missing =
      (∑ r : Fin num_splits, C r) + C dup := by
  intro hS dup missing
  refine ⟨by simp [offByOneLoopShard, initShard], ?_⟩
  set val : Nat → ℝ := fun r => if h : r < num_splits then C ⟨r, h⟩ else 0
  have hshift : ∀ m : Nat,
      (List.range (m + 1)).map (fun i => val (offByOneLoopShard num_splits begin_idx i)) =
        val (initShard num_splits begin_idx) ::
          (List.range m).map (fun i => val (loopShard num_splits begin_idx i)) := by
    intro m
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    congr 1
    simp [offByOneLoopShard, initShard]
  have hr : num_splits - 1 = (num_splits - 2) + 1 := by omega
  unfold offByOneAccumReal
  rw [foldl_add_real, hr, hshift (num_splits - 2), List.sum_cons]
  have hdrop := droppedIter_omits_begin_idx h2 begin_idx C
  unfold droppedIterAccumReal at hdrop
  rw [foldl_add_real] at hdrop
  have hdup : val (initShard num_splits begin_idx) = C dup := by
    have hlt : initShard num_splits begin_idx < num_splits := Nat.mod_lt _ hS
    simp only [val, dif_pos hlt]
    rfl
  dsimp only [val] at hdup hdrop ⊢
  linarith

/-! ## 6. Closed Zero-Binder Non-Vacuity Witnesses (Positive & Negative) -/

/-- Standard `CellWrites` backed by `DistState.putCell`. -/
def plainCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s _ _ a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Concrete multi-CTA geometry: `num_splits = 4`, `begin_idx = 2`, `M_per_rank = 4`, `N = 4`,
`block_M = 2`, `block_N = 2` (2×2 = 4 concurrent CTAs on rank 2, visiting shards `[3, 0, 1, 2]`). -/
def witnessGeom : RingGeom where
  rank := 2
  num_splits := 4
  begin_idx := 2
  M_per_rank := 4
  N := 4
  block_M := 2
  block_N := 2
  gridM := 2
  gridN := 2
  hSplits := by omega
  hM := by omega
  hN := by omega
  hBM := by omega
  hBN := by omega
  hGM := by omega
  hGN := by omega

/-- Concrete pre-gathered initial memory on rank 2:
shard `0 ↦ 1`, shard `1 ↦ 2`, shard `2 ↦ 4`, shard `3 ↦ 8` (full sum = `15`);
output cells initially hold sentinel `-99`. -/
def witnessShardVal (s : Nat) : ℝ :=
  match s with
  | 0 => 1
  | 1 => 2
  | 2 => 4
  | _ => 8

def witnessInit : DistState where
  numRanks := 4
  cell p :=
    if p.space = .global 2 ∧ p.region = cReg then
      MemCell.real (witnessShardVal (p.offset / 16))
    else
      MemCell.real (-99)
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

private theorem witnessInit_cAddr (s row col : Nat) (hrow : row < 4) (hcol : col < 4) :
    witnessInit.cell (cAddr 2 (s * 4 + row) col 4) = MemCell.real (witnessShardVal s) := by
  have hoff : ((s * 4 + row) * 4 + col) / 16 = s := by omega
  simp [witnessInit, cAddr, hoff]

/-- Closed zero-binder positive witness (`num_splits = 4, begin_idx = 2, M_per_rank = 4, N = 4,
block_M = 2, block_N = 2`):
1. `ValidGeom witnessGeom` and exact cyclic visit sequence `[3, 0, 1, 2]`.
2. `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix` for `k13Launch`.
3. Every completing run writes `15` (`1 + 2 + 4 + 8`) to every output cell `(row, col) ∈ Fin 4 × Fin 4`
   while preserving all of `C` unchanged. -/
theorem k13_concrete_witness :
    let G := witnessGeom
    ValidGeom G ∧
    (ringShardSeq G.num_splits G.hSplits G.begin_idx).map Fin.val = [3, 0, 1, 2] ∧
    ImplementsAll (k13Launch G plainCellWrites) witnessInit (K13Post G witnessInit) ∧
    Completes (k13Launch G plainCellWrites) witnessInit ∧
    CanCompleteFromEveryPrefix (k13Launch G plainCellWrites) witnessInit ∧
    (∀ sched final,
      Run (k13Launch G plainCellWrites) ((k13Launch G plainCellWrites).initial witnessInit) sched final →
      Complete final →
      (∀ row : Fin 4, ∀ col : Fin 4,
        final.mem.cell (outAddr 2 row.val col.val 4) = MemCell.real 15) ∧
      (∀ s : Fin 4, ∀ row : Fin 4, ∀ col : Fin 4,
        final.mem.cell (cAddr 2 (s.val * 4 + row.val) col.val 4) =
          witnessInit.cell (cAddr 2 (s.val * 4 + row.val) col.val 4))) := by
  intro G
  have hV : ValidGeom G := ⟨by decide, by decide, by decide, by decide⟩
  have hSeq : (ringShardSeq G.num_splits G.hSplits G.begin_idx).map Fin.val = [3, 0, 1, 2] := by
    decide
  have ⟨_, _, _, hCan, hComp, hImp⟩ := k13_correct G hV plainCellWrites witnessInit
  refine ⟨hV, hSeq, hImp, hComp, hCan, fun sched final run comp => ?_⟩
  have ⟨hout, hframe⟩ := hImp.2 sched final run comp
  refine ⟨fun row col => ?_, fun s row col => ?_⟩
  · have hcell := (hout row col).1
    have hsum : (∑ r : Fin 4,
        cellReal (witnessInit.cell (cAddr 2 (r.val * 4 + row.val) col.val 4))) = 15 := by
      rw [Fin.sum_univ_four]
      simp only [Fin.val_zero, Fin.val_one, Fin.val_two]
      change cellReal (witnessInit.cell (cAddr 2 (0 * 4 + row.val) col.val 4)) +
        cellReal (witnessInit.cell (cAddr 2 (1 * 4 + row.val) col.val 4)) +
        cellReal (witnessInit.cell (cAddr 2 (2 * 4 + row.val) col.val 4)) +
        cellReal (witnessInit.cell (cAddr 2 (3 * 4 + row.val) col.val 4)) = 15
      rw [witnessInit_cAddr 0 row.val col.val row.isLt col.isLt,
          witnessInit_cAddr 1 row.val col.val row.isLt col.isLt,
          witnessInit_cAddr 2 row.val col.val row.isLt col.isLt,
          witnessInit_cAddr 3 row.val col.val row.isLt col.isLt]
      norm_num [witnessShardVal]
    exact hcell.trans (congrArg MemCell.real hsum)
  · exact hframe _ (fun r' c' => cAddr_ne_outAddr 2 _ _ 4 2 r'.val c'.val 4)

/-- Closed zero-binder negative witness A: dropping one iteration (`num_splits - 2 = 2` loop
iterations) omits shard `2` (value `4`), completes with `11 ≠ 15` at `(0, 0)`, and fails
`ImplementsAll` against `K13Post`. -/
theorem k13_dropped_iter_witness :
    let G := witnessGeom
    let h2 : 2 ≤ G.num_splits := by decide
    Completes (k13DroppedIterLaunch G h2 plainCellWrites) witnessInit ∧
    (∃ sched final,
      Run (k13DroppedIterLaunch G h2 plainCellWrites)
        ((k13DroppedIterLaunch G h2 plainCellWrites).initial witnessInit) sched final ∧
      Complete final ∧
      final.mem.cell (outAddr 2 0 0 4) = MemCell.real 11) ∧
    ¬ ImplementsAll (k13DroppedIterLaunch G h2 plainCellWrites) witnessInit (K13Post G witnessInit) := by
  intro G h2
  have hV : ValidGeom G := ⟨by decide, by decide, by decide, by decide⟩
  have hComp := ringLaunch_completes G hV (droppedIterSchedule G h2) plainCellWrites witnessInit
  have ⟨sched, final, run, comp, _⟩ := hComp
  have hmem := (ringLaunch_complete_mem hV run comp).1 ⟨0, by decide⟩ ⟨0, by decide⟩
  have h11 : schedPrefixSum G (droppedIterSchedule G h2) witnessInit 0 0 3 = 11 := by
    simp only [schedPrefixSum, droppedIterSchedule, k13Schedule, initShard, loopShard, G, witnessGeom]
    norm_num [witnessInit, cAddr, cReg, witnessShardVal]
  have hcell11 : final.mem.cell (outAddr 2 0 0 4) = MemCell.real 11 := hmem.trans (congrArg MemCell.real h11)
  refine ⟨hComp, ⟨sched, final, run, comp, hcell11⟩, fun hImp => ?_⟩
  have hpost := ((hImp.2 sched final run comp).1 ⟨0, by decide⟩ ⟨0, by decide⟩).1
  have h15 : (∑ r : Fin 4,
      cellReal (witnessInit.cell (cAddr 2 (r.val * 4 + 0) 0 4))) = 15 := by
    rw [Fin.sum_univ_four]
    change cellReal (witnessInit.cell (cAddr 2 (0 * 4 + 0) 0 4)) +
      cellReal (witnessInit.cell (cAddr 2 (1 * 4 + 0) 0 4)) +
      cellReal (witnessInit.cell (cAddr 2 (2 * 4 + 0) 0 4)) +
      cellReal (witnessInit.cell (cAddr 2 (3 * 4 + 0) 0 4)) = 15
    norm_num [witnessInit, cAddr, cReg, witnessShardVal]
  have hcell15 : final.mem.cell (outAddr 2 0 0 4) = MemCell.real 15 := hpost.trans (congrArg MemCell.real h15)
  have heq : (MemCell.real 11 : MemCell) = MemCell.real 15 := hcell11.symm.trans hcell15
  have := congrArg cellReal heq
  simp at this

/-- Closed zero-binder negative witness B: off-by-one `cur_rank = (i + begin_idx + 1) % num_splits`
double-counts shard `3` (value `8`) and omits shard `2` (value `4`), completing with
`19 ≠ 15` at `(0, 0)` and failing `ImplementsAll` against `K13Post`. -/
theorem k13_off_by_one_witness :
    let G := witnessGeom
    Completes (k13OffByOneLaunch G plainCellWrites) witnessInit ∧
    (∃ sched final,
      Run (k13OffByOneLaunch G plainCellWrites)
        ((k13OffByOneLaunch G plainCellWrites).initial witnessInit) sched final ∧
      Complete final ∧
      final.mem.cell (outAddr 2 0 0 4) = MemCell.real 19) ∧
    ¬ ImplementsAll (k13OffByOneLaunch G plainCellWrites) witnessInit (K13Post G witnessInit) := by
  intro G
  have hV : ValidGeom G := ⟨by decide, by decide, by decide, by decide⟩
  have hComp := ringLaunch_completes G hV (offByOneSchedule G) plainCellWrites witnessInit
  have ⟨sched, final, run, comp, _⟩ := hComp
  have hmem := (ringLaunch_complete_mem hV run comp).1 ⟨0, by decide⟩ ⟨0, by decide⟩
  have h19 : schedPrefixSum G (offByOneSchedule G) witnessInit 0 0 4 = 19 := by
    simp only [schedPrefixSum, offByOneSchedule, initShard, offByOneLoopShard, G, witnessGeom]
    norm_num [witnessInit, cAddr, cReg, witnessShardVal]
  have hcell19 : final.mem.cell (outAddr 2 0 0 4) = MemCell.real 19 := hmem.trans (congrArg MemCell.real h19)
  refine ⟨hComp, ⟨sched, final, run, comp, hcell19⟩, fun hImp => ?_⟩
  have hpost := ((hImp.2 sched final run comp).1 ⟨0, by decide⟩ ⟨0, by decide⟩).1
  have h15 : (∑ r : Fin 4,
      cellReal (witnessInit.cell (cAddr 2 (r.val * 4 + 0) 0 4))) = 15 := by
    rw [Fin.sum_univ_four]
    change cellReal (witnessInit.cell (cAddr 2 (0 * 4 + 0) 0 4)) +
      cellReal (witnessInit.cell (cAddr 2 (1 * 4 + 0) 0 4)) +
      cellReal (witnessInit.cell (cAddr 2 (2 * 4 + 0) 0 4)) +
      cellReal (witnessInit.cell (cAddr 2 (3 * 4 + 0) 0 4)) = 15
    norm_num [witnessInit, cAddr, cReg, witnessShardVal]
  have hcell15 : final.mem.cell (outAddr 2 0 0 4) = MemCell.real 15 := hpost.trans (congrArg MemCell.real h15)
  have heq : (MemCell.real 19 : MemCell) = MemCell.real 15 := hcell19.symm.trans hcell15
  have := congrArg cellReal heq
  simp at this

/-! ## 7. Axiom Cleanliness and Trust-Assumption Audit -/

#axiomsClean program_mode_and_noncoherent
#axiomsClean program_ast_structure
#axiomsClean program_zero_dist_comm_or_sync
#axiomsClean initShard_eq_ringShard_zero
#axiomsClean loopShard_eq_ringShard_succ
#axiomsClean ringShardFin_bijective
#axiomsClean ringShardSeq_nodup
#axiomsClean ringShardSeq_mem
#axiomsClean ringShardSeq_count
#axiomsClean ringShardSeq_perm
#axiomsClean cSliceRow_lt
#axiomsClean distinct_cta_disjoint_output_tiles
#axiomsClean kernelAccumReal_eq_sum
#axiomsClean kernelAccumInt_eq_sum
#axiomsClean k13ReduceOrder_covers
#axiomsClean k13ReduceOrder_eval_eq_sum
#axiomsClean ringLaunch_sound
#axiomsClean ringLaunch_noFault
#axiomsClean ringLaunch_canComplete
#axiomsClean ringLaunch_drf
#axiomsClean ringLaunch_completes
#axiomsClean ringLaunch_complete_mem
#axiomsClean k13_correct
#axiomsClean droppedIter_omits_begin_idx
#axiomsClean offByOne_duplicates_init_and_omits_begin_idx
#axiomsClean k13_concrete_witness
#axiomsClean k13_dropped_iter_witness
#axiomsClean k13_off_by_one_witness

/--
info: Trust assumptions used by program_mode_and_noncoherent:
  none
-/
#guard_msgs in
#print_trust_assumptions program_mode_and_noncoherent

/--
info: Trust assumptions used by program_ast_structure:
  none
-/
#guard_msgs in
#print_trust_assumptions program_ast_structure

/--
info: Trust assumptions used by program_zero_dist_comm_or_sync:
  none
-/
#guard_msgs in
#print_trust_assumptions program_zero_dist_comm_or_sync

/--
info: Trust assumptions used by ringShardFin_bijective:
  none
-/
#guard_msgs in
#print_trust_assumptions ringShardFin_bijective

/--
info: Trust assumptions used by ringShardSeq_count:
  none
-/
#guard_msgs in
#print_trust_assumptions ringShardSeq_count

/--
info: Trust assumptions used by cSliceRow_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions cSliceRow_lt

/--
info: Trust assumptions used by distinct_cta_disjoint_output_tiles:
  none
-/
#guard_msgs in
#print_trust_assumptions distinct_cta_disjoint_output_tiles

/--
info: Trust assumptions used by kernelAccumReal_eq_sum:
  none
-/
#guard_msgs in
#print_trust_assumptions kernelAccumReal_eq_sum

/--
info: Trust assumptions used by kernelAccumInt_eq_sum:
  none
-/
#guard_msgs in
#print_trust_assumptions kernelAccumInt_eq_sum

/--
info: Trust assumptions used by k13ReduceOrder_covers:
  none
-/
#guard_msgs in
#print_trust_assumptions k13ReduceOrder_covers

/--
info: Trust assumptions used by k13ReduceOrder_eval_eq_sum:
  none
-/
#guard_msgs in
#print_trust_assumptions k13ReduceOrder_eval_eq_sum

/--
info: Trust assumptions used by ringLaunch_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions ringLaunch_sound

/--
info: Trust assumptions used by ringLaunch_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions ringLaunch_drf

/--
info: Trust assumptions used by k13_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions k13_correct

/--
info: Trust assumptions used by droppedIter_omits_begin_idx:
  none
-/
#guard_msgs in
#print_trust_assumptions droppedIter_omits_begin_idx

/--
info: Trust assumptions used by offByOne_duplicates_init_and_omits_begin_idx:
  none
-/
#guard_msgs in
#print_trust_assumptions offByOne_duplicates_init_and_omits_begin_idx

/--
info: Trust assumptions used by k13_concrete_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k13_concrete_witness

/--
info: Trust assumptions used by k13_dropped_iter_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k13_dropped_iter_witness

/--
info: Trust assumptions used by k13_off_by_one_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k13_off_by_one_witness

end VeriTile.Bench.TileScale.K13RingReduceTMA
