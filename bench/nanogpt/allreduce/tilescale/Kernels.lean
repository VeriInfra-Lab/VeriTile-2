-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b examples/distributed/allreduce/example_multimem_allreduce.py:48-126
-- Licence: MIT
-- Changes: transcribed to Lean; verbatim `tilescale { ... }` quotations of all three kernels, §5.5 `Scale.Mem` lowering ties, S7 `AllReduce` / `Contract` bridge, and hand-written S4 launches
import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Dist.Spec.AllReduce
import VeriTile.Dist.Protocol.Basic
import VeriTile.Dist.FiniteRuns
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.nanogpt.allreduce.triton_dist.Contract

/-! TileScale DDP gradient allreduce (K-N.24, `#221`):
verbatim `tilescale { ... }` quotations of all three kernels in pinned
`examples/distributed/allreduce/example_multimem_allreduce.py`
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, git blob
`42acdb1167c584848622fe168c0d4acaceb6b6d2`), AST-checked §5.5 `Scale.Mem`
W1 / S6.6 lowering ties, S7 `AllReduce` + `Contract` (`ddpMean`) bridge,
and hand-written S4 distributed launches (`oneShotLaunch`, `twoShotLaunch`)
with `SoundLaunch`.

Key boundaries documented directly in code:
- `#1606` (TileScale front-end admission) landed on 2026-12-20 via #2375, but there is no
  lowering from an admitted program to a `Dist.Launch`, so the S4 launches
  are hand-written transcriptions tied to the parsed `tilescale { ... }` ASTs
  via `parsed_multimem_calls_lower` and `check_sources.py`.
- `#65` (`VeriTile.TileLang.Scale.Mem`): `lowerMultimemCollective (.ldReduce .add) = none`.
  `T.multimem_ld_reduce` lowers to W1 plain per-replica loads only (no S6 collective);
  the hardware sum-reduction over the loaded replica values is modeled explicitly in
  the CTA continuation (`cellReal` accumulation), whereas `T.multimem_st` uses
  `Scale.Mem` W1 plain replica stores and has the S6.6 sys-scope collective.
- Host barriers (`torch.cuda.synchronize(); dist.barrier(group)`) before and after
  each kernel launch are external to the device kernels and modeled as preconditions
  (and tested via negative controls in `Negatives.lean`).

Zero `open private`, zero staging imports, zero `CountingEdge`s. -/

namespace VeriTile.Bench.NanoGPT.AllReduceTileScale
open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

/-! ## 1. Verbatim `tilescale { ... }` quotations of all three pinned kernels -/

/-- Verbatim `tilescale { ... }` quotation of `multimem_allreduce_one_shot_kernel`
from `example_multimem_allreduce.py:48-63`. Checked by `check_sources.py`. -/
def oneShotProgram : Program := tilescale {
  def multimem_allreduce_one_shot_kernel(N, block_N, threads, dtype=T.bfloat16): {
    @T.prim_func def main(
      mcast_buf: T.Tensor((N,), dtype),
      result: T.Tensor((N,), dtype)
    ): {
      with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx: {
        acc = T.alloc_fragment((block_N,), dtype);
        T.multimem_ld_reduce(
          mcast_buf[bx * block_N : (bx + 1) * block_N],
          acc,
          reduce_op=T.MultimemReduceOp.ADD
        );
        T.copy(acc, result[bx * block_N : (bx + 1) * block_N])
      }
    };
    return main
  }
}

/-- Verbatim `tilescale { ... }` quotation of `multimem_allreduce_two_shot_kernel`
from `example_multimem_allreduce.py:73-91`. Checked by `check_sources.py`. -/
def twoShotProgram : Program := tilescale {
  def multimem_allreduce_two_shot_kernel(N, num_ranks, block_N, threads, dtype=T.bfloat16): {
    N_per_rank = N // num_ranks;
    @T.prim_func def main(
      mcast_buf: T.Tensor((N,), dtype)
    ): {
      with T.Kernel(T.ceildiv(N_per_rank, block_N), threads=threads) as bx: {
        local_rank = T.get_rank();
        offset = local_rank * N_per_rank + bx * block_N;
        acc = T.alloc_fragment((block_N,), dtype);
        T.multimem_ld_reduce(
          mcast_buf[offset : offset + block_N],
          acc,
          reduce_op=T.MultimemReduceOp.ADD
        );
        T.multimem_st(acc, mcast_buf[offset : offset + block_N])
      }
    };
    return main
  }
}

/-- Verbatim `tilescale { ... }` quotation of `multimem_allreduce_two_shot_tma_copy_kernel`
from `example_multimem_allreduce.py:101-125`. Checked by `check_sources.py`. -/
def twoShotTmaCopyProgram : Program := tilescale {
  def multimem_allreduce_two_shot_tma_copy_kernel(N, num_ranks, block_N, threads, dtype=T.bfloat16): {
    N_per_rank = N // num_ranks;
    @T.prim_func def main(
      mcast_buf: T.Tensor((N,), dtype)
    ): {
      with T.Kernel(T.ceildiv(N_per_rank, block_N), threads=threads) as bx: {
        local_rank = T.get_rank();
        offset = local_rank * N_per_rank + bx * block_N;
        acc = T.alloc_fragment((block_N,), dtype);
        shard = T.alloc_shared((block_N,), dtype);
        T.multimem_ld_reduce(
          mcast_buf[offset : offset + block_N],
          acc,
          reduce_op=T.MultimemReduceOp.ADD
        );
        T.copy(acc, shard);
        T.sync_threads();
        T.tma_copy(shard, mcast_buf[offset : offset + block_N]);
        T.tma_store_wait(0, False)
      }
    };
    return main
  }
}

/-- All three verbatim `tilescale { ... }` quotations pass the E-TS5 noncoherent-load gate. -/
theorem programs_noncoherent_ok :
    oneShotProgram.noncoherentLoadsAccepted = Bool.true ∧
    oneShotProgram.noncoherentViolations = [] ∧
    oneShotProgram.checkNoncoherentLoads = .ok () ∧
    twoShotProgram.noncoherentLoadsAccepted = Bool.true ∧
    twoShotProgram.noncoherentViolations = [] ∧
    twoShotProgram.checkNoncoherentLoads = .ok () ∧
    twoShotTmaCopyProgram.noncoherentLoadsAccepted = Bool.true ∧
    twoShotTmaCopyProgram.noncoherentViolations = [] ∧
    twoShotTmaCopyProgram.checkNoncoherentLoads = .ok () := by
  decide +kernel

/-! ## 2. AST call-site extraction and §5.5 `Scale.Mem` lowering ties -/

/-- Fuel-bounded structural traversal of statement-level `(callee, args)` invocations. -/
def collectStmtFuel : Nat → Statement → List (Name × List Argument)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .invoke f as => [(f, as)]
    | .branch _ yes no => yes.flatMap (collectStmtFuel fuel) ++ no.flatMap (collectStmtFuel fuel)
    | .loop _ _ _ body => body.flatMap (collectStmtFuel fuel)
    | .kernel _ _ body => body.flatMap (collectStmtFuel fuel)
    | .role _ body => body.flatMap (collectStmtFuel fuel)
    | .whileLoop _ body => body.flatMap (collectStmtFuel fuel)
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

/-- Extract all statement-level `T.*` invocations from a parsed `Program`. -/
def programInvokes : Program → List (Name × List Argument)
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body.flatMap (collectStmtFuel 16)
  | ⟨_, _, _, .direct proc⟩ => proc.body.flatMap (collectStmtFuel 16)

/-- Extract all expression-level `T.*` calls from a parsed `Program`. -/
def programValueCalls : Program → List Name
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body.flatMap (collectStmtValCallsFuel 16)
  | ⟨_, _, _, .direct proc⟩ => proc.body.flatMap (collectStmtValCallsFuel 16)

/-- Parse `reduce_op=T.MultimemReduceOp.<OP>` from a parsed `T.multimem_ld_reduce` call. -/
def reduceOpArg (as : List Argument) : Option Mem.MultimemReduceOp :=
  match as.findSome? fun
    | .keyword `reduce_op (.ident (.str (.str `T "MultimemReduceOp") s)) => some s
    | _ => none with
  | some s => Mem.parseMultimemReduceOp s
  | none => some .add

/-- Lower a parsed statement-level `T.multimem_ld_reduce` or `T.multimem_st` call
through `VeriTile.TileLang.Scale.Mem.lowerMultimem`. -/
def lowerParsedMultimemCall (call : Name × List Argument) (args : Args) : Option Instance :=
  match call.1 with
  | `T.multimem_st => Mem.lowerMultimem .st args
  | `T.multimem_ld_reduce => do
    let r ← reduceOpArg call.2
    Mem.lowerMultimem (.ldReduce r) args
  | _ => none

/-- Exact statement-level and expression-level call sites of `oneShotProgram`. -/
theorem oneShotProgram_calls :
    (programInvokes oneShotProgram).map Prod.fst = [`T.multimem_ld_reduce, `T.copy] ∧
    programValueCalls oneShotProgram = [`T.ceildiv, `T.alloc_fragment] := by
  decide +kernel

/-- Exact statement-level and expression-level call sites of `twoShotProgram`. -/
theorem twoShotProgram_calls :
    (programInvokes twoShotProgram).map Prod.fst = [`T.multimem_ld_reduce, `T.multimem_st] ∧
    programValueCalls twoShotProgram = [`T.ceildiv, `T.get_rank, `T.alloc_fragment] := by
  decide +kernel

/-- Exact statement-level and expression-level call sites of `twoShotTmaCopyProgram`. -/
theorem twoShotTmaCopyProgram_calls :
    (programInvokes twoShotTmaCopyProgram).map Prod.fst =
      [`T.multimem_ld_reduce, `T.copy, `T.sync_threads, `T.tma_copy, `T.tma_store_wait] ∧
    programValueCalls twoShotTmaCopyProgram =
      [`T.ceildiv, `T.get_rank, `T.alloc_fragment, `T.alloc_shared] := by
  decide +kernel

/-- Every `T.multimem_ld_reduce(..., reduce_op=T.MultimemReduceOp.ADD)` and
`T.multimem_st(...)` call extracted from all three parsed `tilescale { ... }`
ASTs lowers through `Scale.Mem.lowerMultimem` to W1 plain per-replica loads/stores
matching `Rows.TileScale.«multimem_ld_reduce»` and `Rows.TileScale.«multimem_st»`. -/
theorem parsed_multimem_calls_lower (args : Args) :
    ((programInvokes oneShotProgram).filter (·.1 == `T.multimem_ld_reduce)).map
        (fun c => lowerParsedMultimemCall c args) =
      [Rows.TileScale.«multimem_ld_reduce».instantiate args] ∧
    ((programInvokes twoShotProgram).filter (·.1 == `T.multimem_ld_reduce)).map
        (fun c => lowerParsedMultimemCall c args) =
      [Rows.TileScale.«multimem_ld_reduce».instantiate args] ∧
    ((programInvokes twoShotProgram).filter (·.1 == `T.multimem_st)).map
        (fun c => lowerParsedMultimemCall c args) =
      [Rows.TileScale.«multimem_st».instantiate args] ∧
    ((programInvokes twoShotTmaCopyProgram).filter (·.1 == `T.multimem_ld_reduce)).map
        (fun c => lowerParsedMultimemCall c args) =
      [Rows.TileScale.«multimem_ld_reduce».instantiate args] := by
  refine ⟨rfl, rfl, rfl, rfl⟩

/-- Explicit `#65` S6 boundary: `T.multimem_ld_reduce` has NO S6 collective
(`lowerMultimemCollective (.ldReduce .add) = none`), only W1 plain per-replica loads. -/
theorem multimemLdReduce_no_s6_collective (source : Mem.Source)
    (rs rsem ws wsem : String) (writer : Agent) (readers : List Agent)
    (replica result : Agent → Addr) (value : MemCell) (flag : Addr) :
    Mem.lowerMultimemCollective (.ldReduce .add) source rs rsem ws wsem
      writer readers replica result value flag = none :=
  Mem.lowerMultimemCollective_ldReduce_none .add source rs rsem ws wsem
    writer readers replica result value flag

/-- W1 non-synchronization: neither `multimem_st` nor `multimem_ld_reduce` forms
a `SyncEdge` on its own. -/
theorem multimem_w1_no_syncEdge (args : Args) (p q : Addr) (hp : p ∈ args.cells)
    (reach : ShmemReach) (a : Agent) (other : Agent × Event) :
    ¬ SyncEdge reach q (a, .access .store p .plain) other ∧
    ¬ SyncEdge reach q other (a, .access .load p .plain) :=
  ⟨Mem.lowerMultimem_no_syncEdge_left (op := .st) (args := args)
      (lane := [.access .store p .plain]) (Mem.lowerMultimem_st_eq args)
      (List.mem_map.mpr ⟨p, hp, rfl⟩) (by simp) reach q a other,
   Mem.lowerMultimem_no_syncEdge_right (op := .ldReduce .add) (args := args)
      (lane := [.access .load p .plain]) (Mem.lowerMultimem_ldReduce_add_eq args)
      (List.mem_map.mpr ⟨p, hp, rfl⟩) (by simp) reach q other a⟩

/-- S6.6 positive sync tie for `multimem_st`: sys-scope `T.st("sys", "release")` +
`T.wait_eq("sys", "acquire")` forms a cross-rank `SyncEdge`. -/
theorem multimemSt_s6_sys_syncEdge (writer reader : Agent) (readers : List Agent)
    (replica result : Agent → Addr) (value : MemCell) (flag p : Addr) (reach : ShmemReach) :
    ∃ c, Mem.lowerMultimemCollective .st .tileScale71e7145 "sys" "release" "sys" "acquire"
        writer readers replica result value flag = some c ∧
      Mode.Pairs reach p writer reader c.release c.acquire ∧
      SyncEdge reach p
        (writer, .bump ⟨.word flag, .set, 1, c.release⟩)
        (reader, .wait (.word flag) .eq 1 c.acquire) :=
  Mem.lowerMultimemCollective_sys_syncEdge .tileScale71e7145
    writer reader readers replica result value flag p reach

/-- S6.6 reverse control for `multimem_st`: GPU-scope release/acquire forms NO
`SyncEdge` when writer and reader reside on distinct ranks. -/
theorem multimemSt_s6_gpu_crossRank_no_syncEdge {writer reader : Agent}
    (hne : writer.rankOf ≠ reader.rankOf) (readers : List Agent)
    (replica result : Agent → Addr) (value : MemCell) (flag p : Addr) (reach : ShmemReach) :
    ∃ c, Mem.lowerMultimemCollective .st .tileScale71e7145 "gpu" "release" "gpu" "acquire"
        writer readers replica result value flag = some c ∧
      ¬ Mode.Pairs reach p writer reader c.release c.acquire ∧
      ¬ SyncEdge reach p
        (writer, .bump ⟨.word flag, .set, 1, c.release⟩)
        (reader, .wait (.word flag) .eq 1 c.acquire) :=
  Mem.lowerMultimemCollective_gpu_crossRank_no_syncEdge .tileScale71e7145 hne
    readers replica result value flag p reach

/-! ## 3. Geometry, shard arithmetic, and S7 `AllReduce` / `Contract` bridge -/

/-- Ceiling division matching `T.ceildiv(a, b)`. -/
def cdiv (a b : Nat) : Nat := (a + b - 1) / b

/-- Symbolic launch geometry for TileScale multimem allreduce kernels. -/
structure Geom where
  W : Nat
  numCtas : Nat
  blockN : Nat
  nElems : Nat
  hW : 0 < W
  hCtas : 0 < numCtas
  hBlock : 0 < blockN
  hN : 0 < nElems

/-- Exact divisibility precondition enforced by `example_multimem_allreduce.py:167`
for `multimem_allreduce_one_shot_kernel`. -/
def OneShotValid (G : Geom) : Prop :=
  G.blockN ∣ G.nElems ∧ G.numCtas = G.nElems / G.blockN

/-- Exact divisibility precondition enforced by `example_multimem_allreduce.py:166,168`
for `multimem_allreduce_two_shot_kernel` (and `two_shot_tma_copy_kernel`). -/
def TwoShotValid (G : Geom) : Prop :=
  G.W ∣ G.nElems ∧ G.blockN ∣ (G.nElems / G.W) ∧ G.numCtas = (G.nElems / G.W) / G.blockN

/-- Global element index accessed by CTA `bx` at lane offset `j` in `one_shot`. -/
def oneShotOffset (G : Geom) (bx j : Nat) : Nat :=
  bx * G.blockN + j

/-- Global element index accessed by rank `r`, CTA `bx`, lane offset `j` in `two_shot`
(`N_per_rank = N // num_ranks`, `offset = local_rank * N_per_rank + bx * block_N`). -/
def twoShotOffset (G : Geom) (r bx j : Nat) : Nat :=
  r * (G.nElems / G.W) + bx * G.blockN + j

theorem cdiv_eq_div_of_dvd {a b : Nat} (hb : 0 < b) (hdvd : b ∣ a) :
    cdiv a b = a / b := by
  obtain ⟨k, rfl⟩ := hdvd
  unfold cdiv
  have h1 : b * k + b - 1 = b * k + (b - 1) := by omega
  rw [h1, Nat.mul_add_div hb, Nat.div_eq_of_lt (by omega), Nat.add_zero, Nat.mul_div_right _ hb]

theorem oneShotOffset_lt {G : Geom} (hV : OneShotValid G) {bx j : Nat}
    (hbx : bx < G.numCtas) (hj : j < G.blockN) :
    oneShotOffset G bx j < G.nElems := by
  rcases hV with ⟨hdvd, hctas⟩
  have hmul : G.numCtas * G.blockN = G.nElems := by
    rw [hctas, Nat.div_mul_cancel hdvd]
  unfold oneShotOffset
  have hle : (bx + 1) * G.blockN ≤ G.numCtas * G.blockN := Nat.mul_le_mul_right G.blockN hbx
  have : bx * G.blockN + G.blockN ≤ G.nElems := by linarith
  omega

theorem oneShotOffset_inj {G : Geom} {bx₁ j₁ bx₂ j₂ : Nat}
    (hj₁ : j₁ < G.blockN) (hj₂ : j₂ < G.blockN)
    (heq : oneShotOffset G bx₁ j₁ = oneShotOffset G bx₂ j₂) :
    bx₁ = bx₂ ∧ j₁ = j₂ := by
  unfold oneShotOffset at heq
  have hq := congrArg (· / G.blockN) heq
  dsimp only at hq
  rw [Nat.mul_comm bx₁, Nat.mul_comm bx₂, Nat.mul_add_div G.hBlock, Nat.mul_add_div G.hBlock,
    Nat.div_eq_of_lt hj₁, Nat.div_eq_of_lt hj₂] at hq
  simp only [Nat.add_zero] at hq
  subst hq
  exact ⟨rfl, Nat.add_left_cancel heq⟩

theorem twoShotOffset_lt {G : Geom} (hV : TwoShotValid G) {r bx j : Nat}
    (hr : r < G.W) (hbx : bx < G.numCtas) (hj : j < G.blockN) :
    twoShotOffset G r bx j < G.nElems := by
  rcases hV with ⟨hdvdW, hdvdB, hctas⟩
  have hnpr : G.W * (G.nElems / G.W) = G.nElems := Nat.mul_div_cancel' hdvdW
  have hcb : G.numCtas * G.blockN = G.nElems / G.W := by rw [hctas, Nat.div_mul_cancel hdvdB]
  unfold twoShotOffset
  have h1 : (bx + 1) * G.blockN ≤ G.numCtas * G.blockN := Nat.mul_le_mul_right G.blockN hbx
  have hinner : bx * G.blockN + j < G.nElems / G.W := by nlinarith
  have h2 : (r + 1) * (G.nElems / G.W) ≤ G.W * (G.nElems / G.W) :=
    Nat.mul_le_mul_right (G.nElems / G.W) hr
  nlinarith

theorem twoShotOffset_inj {G : Geom} (hV : TwoShotValid G)
    {r₁ bx₁ j₁ r₂ bx₂ j₂ : Nat}
    (hbx₁ : bx₁ < G.numCtas) (hj₁ : j₁ < G.blockN)
    (hbx₂ : bx₂ < G.numCtas) (hj₂ : j₂ < G.blockN)
    (heq : twoShotOffset G r₁ bx₁ j₁ = twoShotOffset G r₂ bx₂ j₂) :
    r₁ = r₂ ∧ bx₁ = bx₂ ∧ j₁ = j₂ := by
  rcases hV with ⟨_, hdvdB, hctas⟩
  have hcb : G.numCtas * G.blockN = G.nElems / G.W := by rw [hctas, Nat.div_mul_cancel hdvdB]
  have hin₁ : bx₁ * G.blockN + j₁ < G.nElems / G.W := by
    have : (bx₁ + 1) * G.blockN ≤ G.numCtas * G.blockN := Nat.mul_le_mul_right G.blockN hbx₁
    nlinarith
  have hin₂ : bx₂ * G.blockN + j₂ < G.nElems / G.W := by
    have : (bx₂ + 1) * G.blockN ≤ G.numCtas * G.blockN := Nat.mul_le_mul_right G.blockN hbx₂
    nlinarith
  have hnprPos : 0 < G.nElems / G.W := lt_of_le_of_lt (Nat.zero_le _) hin₁
  unfold twoShotOffset at heq
  have heq' : (G.nElems / G.W) * r₁ + (bx₁ * G.blockN + j₁) =
      (G.nElems / G.W) * r₂ + (bx₂ * G.blockN + j₂) := by linarith
  have hr : r₁ = r₂ := by
    have hq := congrArg (· / (G.nElems / G.W)) heq'
    dsimp only at hq
    rw [Nat.mul_add_div hnprPos, Nat.mul_add_div hnprPos,
      Nat.div_eq_of_lt hin₁, Nat.div_eq_of_lt hin₂] at hq
    simpa using hq
  subst hr
  have hrem : bx₁ * G.blockN + j₁ = bx₂ * G.blockN + j₂ := Nat.add_left_cancel heq'
  obtain ⟨hbx, hj⟩ := oneShotOffset_inj hj₁ hj₂ hrem
  exact ⟨rfl, hbx, hj⟩

/-- Symmetric and local regions for TileScale multimem allreduce.
`mcast_buf` is multicast-mapped across all ranks (symmetric); `result` is local per rank. -/
def mcastReg : RegionName := ⟨"mcast_buf"⟩
def resultReg : RegionName := ⟨"result"⟩
def flagReg : RegionName := ⟨"sync_flags"⟩

def isSymm (reg : RegionName) : Bool :=
  reg == mcastReg || reg == flagReg

def mcastAddr (r e : Nat) : Addr := ⟨.global r, mcastReg, e⟩
def resultAddr (r e : Nat) : Addr := ⟨.global r, resultReg, e⟩
def flagAddr (r idx : Nat) : Addr := ⟨.global r, flagReg, idx⟩

theorem mcastAddr_ne_resultAddr (r₁ e₁ r₂ e₂ : Nat) :
    mcastAddr r₁ e₁ ≠ resultAddr r₂ e₂ := by
  intro h
  have := congrArg Addr.region h
  simp [mcastAddr, resultAddr, mcastReg, resultReg] at this

theorem mcastAddr_inj {r₁ e₁ r₂ e₂ : Nat} (h : mcastAddr r₁ e₁ = mcastAddr r₂ e₂) :
    r₁ = r₂ ∧ e₁ = e₂ := by
  simp only [mcastAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

theorem resultAddr_inj {r₁ e₁ r₂ e₂ : Nat} (h : resultAddr r₁ e₁ = resultAddr r₂ e₂) :
    r₁ = r₂ ∧ e₁ = e₂ := by
  simp only [resultAddr, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨h.1, h.2.2⟩

/-- Real-valued projection of a `MemCell` (dtype-erased real semantics). -/
def cellReal (v : MemCell) : ℝ :=
  match v.readAs .real with
  | some (some x) => x
  | _ => 0

@[simp] theorem cellReal_real (x : ℝ) : cellReal (MemCell.real x) = x := rfl

/-- Rank tensor view of `mcast_buf` across `W` ranks and `nElems` elements. -/
def mcastTensor (W nElems : Nat) (σ : DistState) : RankTensor W (Fin nElems) :=
  fun r e => cellReal (σ.cell (mcastAddr r.val e.val))

/-- Rank tensor view of `result` across `W` ranks and `nElems` elements. -/
def resultTensor (W nElems : Nat) (σ : DistState) : RankTensor W (Fin nElems) :=
  fun r e => cellReal (σ.cell (resultAddr r.val e.val))

/-- Canonical left-to-right reduction tree over `Fin W` (`0 + x_0 + x_1 + ... + x_{W-1}`),
matching the rank-indexed accumulation over the `W` W1 plain replica loads emitted for
`T.multimem_ld_reduce(..., reduce_op=T.MultimemReduceOp.ADD)`. -/
def multimemOrder (W : Nat) : ReduceOrder (Fin W) :=
  (List.finRange W).foldl (fun acc q => .add acc (.input q)) .zero

theorem multimemOrder_leaves (W : Nat) :
    (multimemOrder W).leaves = List.finRange W := by
  suffices h : ∀ (l : List (Fin W)) (acc : ReduceOrder (Fin W)),
      (l.foldl (fun acc q => ReduceOrder.add acc (.input q)) acc).leaves = acc.leaves ++ l by
    simpa [multimemOrder, ReduceOrder.leaves] using h (List.finRange W) .zero
  intro l
  induction l with
  | nil => intro acc; simp
  | cons q rest ih => intro acc; simp [ih, ReduceOrder.leaves]

theorem multimemOrder_covers (W : Nat) : (multimemOrder W).Covers := by
  rw [ReduceOrder.covers_iff_perm_finRange, multimemOrder_leaves]

/-- Over `ℝ`, `allReduce` with `multimemOrder` equals the S7.3 rank sum and agrees
with `AllReduceTritonDist.ringOrder` (and `ddpMean` upon dividing by `W`). -/
theorem multimemOrder_allReduce_eq_sum {W : Nat} {ι : Type} (x : RankTensor W ι)
    (r : Fin W) (i : ι) :
    allReduce (fun _ _ => multimemOrder W) x r i = ∑ q : Fin W, x q i :=
  allReduce_eq_sum_of_covers _ x r i (multimemOrder_covers W)

theorem multimemOrder_eq_ringOrder {W : Nat} {ι : Type} (x : RankTensor W ι)
    (r : Fin W) (i : ι) :
    allReduce (fun _ _ => multimemOrder W) x r i =
      allReduce (fun r _ => ringOrder W r) x r i ∧
    allReduce (fun _ _ => multimemOrder W) x r i / W = ddpMean x r i := by
  rw [multimemOrder_allReduce_eq_sum, ring_allReduce_eq_sum, ddpMean_eq]
  exact ⟨rfl, rfl⟩

/-! ## 4. Hand-written S4 distributed launches (`oneShotLaunch`, `twoShotLaunch`) -/

/-- CTA agent `(r, bx)`: rank `r`, block index `bx`. -/
def ctaAgent (r bx : Nat) : Agent := .cta ⟨r, [bx]⟩

theorem ctaAgent_inj {r₁ bx₁ r₂ bx₂ : Nat} (h : ctaAgent r₁ bx₁ = ctaAgent r₂ bx₂) :
    r₁ = r₂ ∧ bx₁ = bx₂ := by
  simp only [ctaAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact h

theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem idleSegment_sound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h _ _; cases h; rfl
  · intro s s' h; cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ hloc; refine ⟨rfl, rfl, fun u hu => ?_⟩
    cases hu; exact ⟨t, rfl, fun _ hp => False.elim hp, hloc⟩

/-! ### 4a. `one_shot` S4 Launch -/

/-- Program counter for one CTA in `oneShotLaunch`.
Each element `j ∈ [0, blockN)` emits `W` W1 plain loads (`Rows.TileScale.«multimem_ld_reduce»`)
followed by one plain store (`T.copy`) into private `result[bx * blockN + j]`. -/
inductive OneShotPC where
  | ldReduce (r bx j q : Nat) (acc : ℝ)
  | storeResult (r bx j : Nat) (val : ℝ)
  | done

noncomputable def oneShotStep (G : Geom) (a : Agent) : OneShotPC → Next OneShotPC
  | .ldReduce r bx j q acc =>
    if r < G.W ∧ bx < G.numCtas ∧ j < G.blockN ∧ q < G.W then
      .emitGroup ⟨a, .access .load (mcastAddr q (oneShotOffset G bx j)) .plain, .noValue⟩ []
        fun vs =>
          let acc' := match vs with | [some v] => acc + cellReal v | _ => acc
          if q + 1 < G.W then .ldReduce r bx j (q + 1) acc' else .storeResult r bx j acc'
    else .finish
  | .storeResult r bx j val =>
    if r < G.W ∧ bx < G.numCtas ∧ j < G.blockN then
      .emitGroup ⟨a, .access .store (resultAddr r (oneShotOffset G bx j)) .plain,
        .store (MemCell.real val)⟩ []
        fun _ =>
          if j + 1 < G.blockN then .ldReduce r bx (j + 1) 0 0 else .done
    else .finish
  | .done => .finish

def oneShotStart (G : Geom) : Agent → Option OneShotPC
  | .cta ⟨r, [bx]⟩ =>
    if r < G.W ∧ bx < G.numCtas then some (.ldReduce r bx 0 0 0) else none
  | _ => none

/-- Hand-written S4 distributed launch for `multimem_allreduce_one_shot_kernel`.
Uses `reach := .global` (TileScale single-node NVSwitch/CUDA IPC multicast mapping, E-TS1).
Pre-launch host barrier (`torch.cuda.synchronize(); dist.barrier(group)`) is assumed in `init`. -/
noncomputable def oneShotLaunch (G : Geom) (w : CellWrites) : Launch OneShotPC where
  program a := ⟨fun _ => idleSegment a, fun pc _ => oneShotStep G a pc⟩
  start := oneShotStart G
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-! ### 4b. `two_shot` S4 Launch -/

/-- Program counter for one CTA in `twoShotLaunch`.
Each element `j ∈ [0, blockN)` at `offset = r * (N / W) + bx * blockN + j` emits
`W` W1 plain loads (`Rows.TileScale.«multimem_ld_reduce»`) followed by `W` W1 plain stores
(`Rows.TileScale.«multimem_st»`) across all `W` replicas of `mcast_buf`. -/
inductive TwoShotPC where
  | ldReduce (r bx j q : Nat) (acc : ℝ)
  | mmStore (r bx j q : Nat) (val : ℝ)
  | done

noncomputable def twoShotStep (G : Geom) (a : Agent) : TwoShotPC → Next TwoShotPC
  | .ldReduce r bx j q acc =>
    if r < G.W ∧ bx < G.numCtas ∧ j < G.blockN ∧ q < G.W then
      .emitGroup ⟨a, .access .load (mcastAddr q (twoShotOffset G r bx j)) .plain, .noValue⟩ []
        fun vs =>
          let acc' := match vs with | [some v] => acc + cellReal v | _ => acc
          if q + 1 < G.W then .ldReduce r bx j (q + 1) acc' else .mmStore r bx j 0 acc'
    else .finish
  | .mmStore r bx j q val =>
    if r < G.W ∧ bx < G.numCtas ∧ j < G.blockN ∧ q < G.W then
      .emitGroup ⟨a, .access .store (mcastAddr q (twoShotOffset G r bx j)) .plain,
        .store (MemCell.real val)⟩ []
        fun _ =>
          if q + 1 < G.W then .mmStore r bx j (q + 1) val
          else if j + 1 < G.blockN then .ldReduce r bx (j + 1) 0 0
          else .done
    else .finish
  | .done => .finish

def twoShotStart (G : Geom) : Agent → Option TwoShotPC
  | .cta ⟨r, [bx]⟩ =>
    if r < G.W ∧ bx < G.numCtas then some (.ldReduce r bx 0 0 0) else none
  | _ => none

/-- Hand-written S4 distributed launch for `multimem_allreduce_two_shot_kernel`.
Uses the exact unguarded shard formula `r * (N / W) + bx * blockN + j`, so the very
same launch serves both the positive correctness proof (under `TwoShotValid G`) and
the negative counterexamples when divisibility fails (`N % W ≠ 0` or `(N / W) % blockN ≠ 0`). -/
noncomputable def twoShotLaunch (G : Geom) (w : CellWrites) : Launch TwoShotPC where
  program a := ⟨fun _ => idleSegment a, fun pc _ => twoShotStep G a pc⟩
  start := twoShotStart G
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-! ## 5. Generic `SoundLaunch` helper for plain singleton CTA launches -/

section PlainSoundLaunch

variable {P : Type}

/-- Helper proving `SoundLaunch` for any CTA-only launch whose `stepFn` emits only
singleton plain/word-access groups (no barriers, no initiates, `idleSegment` segments). -/
theorem plainCtaLaunch_sound
    (stepFn : Agent → P → Next P)
    (startFn : Agent → Option P)
    (symmFn : RegionName → Bool)
    (w : CellWrites)
    (hStartCta : ∀ a pc, startFn a = some pc → ∃ c, a = .cta c)
    (hStartLen : ∀ a c, (startFn a).isSome → a.cta? = some c → c.pid.length = 1)
    (hStep : ∀ a pc h t k, stepFn a pc = .emitGroup h t k →
      h.actor = a ∧ t = [] ∧
      (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
      (∀ tr, h.event ≠ .initiate tr)) :
    SoundLaunch ({
      program := fun a => ⟨fun _ => idleSegment a, fun pc _ => stepFn a pc⟩
      start := startFn
      symm := symmFn
      reach := .global
      gridRank := fun _ => 1
      abstractInitial := fun _ => 0
      roster := fun _ => none
      cells := w
    } : Launch P) := by
  let l : Launch P := {
    program := fun a => ⟨fun _ => idleSegment a, fun pc _ => stepFn a pc⟩
    start := startFn
    symm := symmFn
    reach := .global
    gridRank := fun _ => 1
    abstractInitial := fun _ => 0
    roster := fun _ => none
    cells := w
  }
  let Inv : Config P → Prop := fun s =>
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
    · simp only [Launch.initial, l] at hp
      cases hs : startFn a <;> simp [hs] at hp
    · simp only [Launch.initial, l] at ha
      cases hs : startFn a with
      | none => simp [hs] at ha
      | some pc => exact hStartCta a pc hs
  have hStepInv : ∀ {s u : Config P} {c : Choice}, Inv s → step l s c u → Inv u := by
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
          cases hnx : stepFn b pc <;> simp [l, hnx, Next.cursor] at hp
          rcases hp with ⟨rfl, rfl, rfl⟩
          exact hStep b pc _ _ _ hnx
        · simp only [Function.update_of_ne hba] at hp
          exact hwait b h t k hp
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hown x hx b hpb
        · simp only [l, idleSegment] at segEq; subst segEq
          simp only [Occurrence.program?, Option.some.injEq] at hpb; subst hpb; rfl
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hnobar x hx e he
        · simp [Occurrence.event?] at he
      · simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hhistCta x hx b hpb
        · simp only [l, idleSegment] at segEq; subst segEq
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
  have hStartCtaLen : ∀ a c, (startFn a).isSome → a.cta? = some c → c.pid.length = 1 :=
    hStartLen
  have hRunInv : ∀ {s : DistState} {cs : Schedule} {f : Config P},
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
    pidLength := fun a c hs hc => hStartCtaLen a c hs hc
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

end PlainSoundLaunch

/-- `SoundLaunch` holds for `oneShotLaunch` for every geometry and `CellWrites`. -/
theorem oneShotLaunch_sound (G : Geom) (w : CellWrites) :
    SoundLaunch (oneShotLaunch G w) := by
  refine plainCtaLaunch_sound (oneShotStep G) (oneShotStart G) isSymm w ?_ ?_ ?_
  · intro a pc h
    cases a with
    | cta c => exact ⟨c, rfl⟩
    | _ => simp [oneShotStart] at h
  · intro a c hs hc
    cases a with
    | cta k =>
      simp only [Agent.cta?, Option.some.injEq] at hc
      subst hc
      cases k with
      | mk r pid =>
        cases pid with
        | nil => simp [oneShotStart] at hs
        | cons x xs =>
          cases xs with
          | nil => rfl
          | cons _ _ => simp [oneShotStart] at hs
    | rank _ => simp [Agent.cta?] at hc
    | group _ _ => simp [oneShotStart] at hs
    | thread _ _ _ => simp [oneShotStart] at hs
  · intro a pc h t k heq
    cases pc with
    | ldReduce r bx j q acc =>
      simp only [oneShotStep] at heq
      split at heq
      · cases heq
        exact ⟨rfl, rfl, (fun b hb => by simp [Event.bump?] at hb),
          (fun _ _ _ _ hw => by cases hw), (fun _ hi => by cases hi)⟩
      · cases heq
    | storeResult r bx j val =>
      simp only [oneShotStep] at heq
      split at heq
      · cases heq
        exact ⟨rfl, rfl, (fun b hb => by simp [Event.bump?] at hb),
          (fun _ _ _ _ hw => by cases hw), (fun _ hi => by cases hi)⟩
      · cases heq
    | done => cases heq

/-- `SoundLaunch` holds for `twoShotLaunch` for every geometry and `CellWrites`. -/
theorem twoShotLaunch_sound (G : Geom) (w : CellWrites) :
    SoundLaunch (twoShotLaunch G w) := by
  refine plainCtaLaunch_sound (twoShotStep G) (twoShotStart G) isSymm w ?_ ?_ ?_
  · intro a pc h
    cases a with
    | cta c => exact ⟨c, rfl⟩
    | _ => simp [twoShotStart] at h
  · intro a c hs hc
    cases a with
    | cta k =>
      simp only [Agent.cta?, Option.some.injEq] at hc
      subst hc
      cases k with
      | mk r pid =>
        cases pid with
        | nil => simp [twoShotStart] at hs
        | cons x xs =>
          cases xs with
          | nil => rfl
          | cons _ _ => simp [twoShotStart] at hs
    | rank _ => simp [Agent.cta?] at hc
    | group _ _ => simp [twoShotStart] at hs
    | thread _ _ _ => simp [twoShotStart] at hs
  · intro a pc h t k heq
    cases pc with
    | ldReduce r bx j q acc =>
      simp only [twoShotStep] at heq
      split at heq
      · cases heq
        exact ⟨rfl, rfl, (fun b hb => by simp [Event.bump?] at hb),
          (fun _ _ _ _ hw => by cases hw), (fun _ hi => by cases hi)⟩
      · cases heq
    | mmStore r bx j q val =>
      simp only [twoShotStep] at heq
      split at heq
      · cases heq
        exact ⟨rfl, rfl, (fun b hb => by simp [Event.bump?] at hb),
          (fun _ _ _ _ hw => by cases hw), (fun _ hi => by cases hi)⟩
      · cases heq
    | done => cases heq

/-- No transfer initiation appears in `h`. -/
def NoInitiates (h : History) : Prop :=
  ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)

theorem not_inFlight_of_noInitiates {h : History} (hno : NoInitiates h) (q : Addr) :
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

#axiomsClean programs_noncoherent_ok
#axiomsClean oneShotProgram_calls
#axiomsClean twoShotProgram_calls
#axiomsClean twoShotTmaCopyProgram_calls
#axiomsClean parsed_multimem_calls_lower
#axiomsClean multimemLdReduce_no_s6_collective
#axiomsClean multimem_w1_no_syncEdge
#axiomsClean multimemSt_s6_sys_syncEdge
#axiomsClean multimemSt_s6_gpu_crossRank_no_syncEdge
#axiomsClean multimemOrder_allReduce_eq_sum
#axiomsClean multimemOrder_eq_ringOrder
#axiomsClean oneShotLaunch_sound
#axiomsClean twoShotLaunch_sound

#print_trust_assumptions parsed_multimem_calls_lower
#print_trust_assumptions multimemOrder_allReduce_eq_sum
#print_trust_assumptions oneShotLaunch_sound
#print_trust_assumptions twoShotLaunch_sound

end VeriTile.Bench.NanoGPT.AllReduceTileScale
