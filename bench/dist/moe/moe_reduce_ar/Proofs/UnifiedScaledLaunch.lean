import bench.dist.moe.moe_reduce_ar.Proofs.CounterRepair
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumerProofs
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Unified Parametric `P`-CTA Producer + Consumer Launch for MoE D5 (`moe_reduce_ar`, `#1517`)

Combines into a **single** parametric `VeriTile.Dist.Launch` (`unifiedScaledLaunch P hP twoChunks persistent w`)
for **arbitrary grid width `P ≥ 1` CTAs per rank (`NUM_COMM_SM = P`, e.g. `P = 32`)** and
**`N_CHUNKS ∈ {1, 2}` (`twoChunks : Bool`, total columns `N = chunkCount twoChunks * P`, `N_per_chunk = P`)**:

1. **Compiled repaired elected producer bodies (`prodWithTileBody P persistent`)**:
   `2 × chunkCount twoChunks × 2` producer agents (`prod P r ch k`, `r : Fin 2`,
   `ch : Fin (chunkCount twoChunks)`, `k : Fin 2`). Each producer executes ONE typed 1-D BF16
   vector tile store (`gemmTileStmt P`, writing all `P` columns of chunk `ch`, expert slot `k`
   into `grouped_gemm_out_ptr[k * N + (ch * P + p)]` from its `"gemm_tile"` accumulator register)
   followed verbatim by `CounterRepair.nonPersistentElected` (`persistent = false`) or
   `CounterRepair.persistentElected` (`persistent = true`) through `agentProgramLocal`:
   - GPU-scope `acq_rel` atomic add `+1` on `gemm_counter[ch]`;
   - on the second arriver (`old = 1`), SYS-scope `release` atomic add `+1` on
     `gemm_done_flag_ptr[ch]` (`0 → 1`), releasing the waiting `P` consumer CTAs;
   - plain `tl.store(gemm_counter + ch, 0)` reset.
2. **Compiled repaired `P`-CTA consumer (`ScaledConsumer.scaledLaunch P hP twoChunks w`)**:
   `2 × P` consumer CTAs (`cta r p`, `r : Fin 2`, `p : Fin P`) executing
   `RepairedSourceConsumer.arFixedBody` (`reduceTopkAllreduceFixedBody`, BF16 cooperative
   specialization) directly through `agentProgramLocal` on the frontend's single-counter
   cooperative grid barrier `gridBar r` (2 phases at `P, 2*P` for `N_CHUNKS = 1`;
   4 phases at `P, 2*P, 3*P, 4*P` for `N_CHUNKS = 2`).

Crucially, `UnifiedScaledValidInit` starts with **`gemm_done_flag_ptr[ch] = 0`**,
`gemm_counter[ch] = 0`, and `topk_done_ptr[ch] = 0` (NOT preset to `1`), with arbitrary
initial contents in `grouped_gemm_out_ptr`, `symm_reduce_buffer`, and `symm_output_buffer`.
Zero `open private` and zero `CountingEdge`s. -/

namespace VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.CounterRepair
open VeriTile.Bench.MoeReduceAR.ScaledConsumer

set_option linter.unusedVariables false

noncomputable section

/-! ### Section 1: Actors, addresses, producer `Body`, and compiled producer cuts -/

/-- Producer elected-thread agent for rank `r`, chunk `ch`, expert slot `k`
(`pid = [P + 2 * ch + k]`, thread 0, disjoint from all `P` consumer CTAs `cta r p` at `pid = [p]`). -/
def prod (P : Nat) {twoChunks : Bool} (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) : Agent :=
  .thread ⟨r.val, [P + 2 * ch.val + k.val]⟩ 0 0

/-- Producer arrival counter cell `gemm_counter[ch]` on rank `r`. -/
def cntCell (r ch : Nat) : Addr := ⟨.global r, "gemm_counter", ch⟩

/-- Compiled repaired elected producer body (`persistent = false`: `nonPersistentElected`;
`persistent = true`: `persistentElected`), bound to `"gemm_counter"` and `"gemm_done_flag_ptr"`. -/
def prodBody (persistent : Bool) : Body :=
  (if persistent then persistentElected else nonPersistentElected)
    "gemm_counter" "gemm_done_flag_ptr"

private theorem prodBody_eq (persistent : Bool) :
    prodBody persistent = nonPersistentElected "gemm_counter" "gemm_done_flag_ptr" := by
  cases persistent <;> rfl

/-- Single 1-D vector BF16 GEMM output tile store writing all `P` columns of one
`(chunk, expert)` tile from register `"gemm_tile"` to `grouped_gemm_out_ptr[tile_base + 0..P-1]`. -/
def gemmTileStmt (P : Nat) : Stmt :=
  .store .bf16 [P]
    (.region ⟨"grouped_gemm_out_ptr"⟩
      (.add .nat .scalarL (.ref .nat [] "tile_base") (.arange P)))
    (.ref .bf16 [P] "gemm_tile")
    .none

/-- Composed producer kernel `Body`: BF16 `[P]`-column GEMM tile store followed verbatim by the
compiled repaired elected producer synchronization body (`nonPersistentElected`/`persistentElected`). -/
def prodWithTileBody (P : Nat) (persistent : Bool) : Body :=
  let base := prodBody persistent
  { base with nodes := .code [gemmTileStmt P] :: base.nodes }

/-- Producer launch arguments for `prod P r ch k` with typed `int32` `"gemm_counter"`
and `"gemm_done_flag_ptr"` signal regions. -/
def prodArgs (P : Nat) {twoChunks : Bool} (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    LaunchArgs where
  agent := prod P r ch k
  numRanks := 2
  symmetric := RepairedSourceConsumer.isSymm
  signalRegion := fun p =>
    if p.region == "gemm_counter" || p.region == "gemm_done_flag_ptr" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

/-- Construct the `[P]`-element BF16 accumulator tile holding `inp r k (colOf P twoChunks ch p)`. -/
def prodGemmTile (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) : Tile .bf16 [P] :=
  ⟨fun ⟨p, _⟩ => some (inp r k (colOf P twoChunks ch p))⟩

/-- Initial scalar + tile registers for producer `(r, ch, k)`:
- `group_id = ch`, `num_block_m = 1`, `tiles_n_this_group = 2` (2-slot tile group per chunk);
- `tile_base = k * totalCols P twoChunks + ch * P` (base offset in `grouped_gemm_out_ptr`);
- `gemm_tile = prodGemmTile P twoChunks inp r ch k` (`[P]`-column BF16 GEMM output tile). -/
def prodInitRegs (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) : RegFile :=
  let s : BlockState := default
  let s := s.setReg "group_id" .int [] (Tile.scalar (ch.val : Int))
  let s := s.setReg "num_block_m" .int [] (Tile.scalar (1 : Int))
  let s := s.setReg "tiles_n_this_group" .int [] (Tile.scalar (2 : Int))
  let s := s.setReg "tile_base" .nat [] (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P))
  let s := s.setReg "gemm_tile" .bf16 [P] (prodGemmTile P twoChunks inp r ch k)
  s.regs

/-- Addresses written by any producer or consumer step of `unifiedScaledLaunch`. -/
def UnifiedScaledWritten (P : Nat) (twoChunks : Bool) (q : Addr) : Prop :=
  (∃ (r k : Fin 2) (c : Fin (totalCols P twoChunks)), q = gemmCell P twoChunks r.val k.val c.val) ∨
  (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q = cntCell r.val ch.val) ∨
  (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)), q = gemmDoneCell r.val ch.val) ∨
  ScaledWritten P twoChunks q

/-- Initial-state precondition for the unified parametric `P`-CTA producer + consumer launch.
Crucially, `gemm_done_flag_ptr[ch]` starts at **`0`** (NOT preset to `1`), alongside
`gemm_counter[ch] = 0` and `topk_done_ptr[ch] = 0`, and `grouped_gemm_out_ptr` is unconstrained. -/
def UnifiedScaledValidInit (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) (init : DistState) : Prop :=
  init.numRanks = 2 ∧
  (∀ (r : Fin 2) (p : Fin P),
    init.context (cta r p) = ⟨scaledInitRegs P twoChunks r.val, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    init.context (prod P r ch k) = ⟨prodInitRegs P twoChunks inp r ch k, fun _ _ => 0, fun _ => 1⟩) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    init.cell (cntCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    init.cell (gemmDoneCell r.val ch.val) = .of .nat 0) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    init.cell (topkDoneCell r.val ch.val) = .of .nat 0)

/-- Universal functional postcondition on every completed schedule of `unifiedScaledLaunch`:
1. Exact signed S7.3 `Reference.output` on all `N = chunkCount twoChunks * P` columns on both ranks;
2. Exact local top-k reduced sums in `symm_reduce_buffer`;
3. Exact producer GEMM tiles in `grouped_gemm_out_ptr`;
4. Every rank/chunk counter `gemm_counter[ch]` reset back to `.of .int 0` and
   `gemm_done_flag_ptr[ch]` published to `.of .nat 1`;
5. Exterior frame preservation for every address outside `UnifiedScaledWritten`. -/
def unifiedScaledPost (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) (init final : DistState) : Prop :=
  (∀ (dst : Fin 2) (c : Fin (totalCols P twoChunks)),
    final.cell (outCell dst.val c.val) = .of .bf16 (some (expectedOutput inp dst c))) ∧
  (∀ (r : Fin 2) (c : Fin (totalCols P twoChunks)),
    final.cell (reduceCell r.val c.val) = .of .bf16 (some (inp r 0 c + inp r 1 c))) ∧
  (∀ (r k : Fin 2) (c : Fin (totalCols P twoChunks)),
    final.cell (gemmCell P twoChunks r.val k.val c.val) = .of .bf16 (some (inp r k c))) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)),
    final.cell (cntCell r.val ch.val) = .of .int 0 ∧
    final.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
  (∀ q : Addr, ¬ UnifiedScaledWritten P twoChunks q → final.cell q = init.cell q)

/-- Program counter for each compiled producer actor. -/
inductive ProdPC where
  | counter
  | afterFirst
  | afterLast
  | reset
  deriving DecidableEq

/-- Unified program counter: `Sum.inl` for compiled producers, `Sum.inr` for compiled `P`-CTA consumers. -/
abbrev UnifiedScaledPC (twoChunks : Bool) := ProdPC ⊕ ScaledPC twoChunks

/-! #### Producer register guards and `step_code` reduction helper -/

def ProdGuard (ch : Nat) (b : BlockState) : Prop :=
  HasReg b "group_id" .int [] (Tile.scalar (ch : Int)) ∧
  HasReg b "num_block_m" .int [] (Tile.scalar (1 : Int)) ∧
  HasReg b "tiles_n_this_group" .int [] (Tile.scalar (2 : Int))

def ProdStartGuard (P : Nat) (ch : Nat) (b : BlockState) : Prop :=
  ProdGuard ch b ∧
  (b.regs .nat [] "tile_base").isSome ∧
  (b.regs .bf16 [P] "gemm_tile").isSome

def ProdPcGuard (P : Nat) (ch : Nat) : ProdPC → BlockState → Prop
  | .counter, b => ProdStartGuard P ch b
  | _, b => ProdGuard ch b

private def withProdGuard (ch : Nat) (b : BlockState) : BlockState :=
  let s := b.setReg "group_id" .int [] (Tile.scalar (ch : Int))
  let s := s.setReg "num_block_m" .int [] (Tile.scalar (1 : Int))
  s.setReg "tiles_n_this_group" .int [] (Tile.scalar (2 : Int))

private theorem setReg_idempotent {s : BlockState} {dt : TileDType} {sh : TileShape}
    {nm : RegName} {v : Tile dt sh} (h : HasReg s nm dt sh v) :
    s.setReg nm dt sh v = s := by
  cases s with
  | mk mem regs pids undef numPids =>
    simp only [BlockState.setReg]
    congr 1
    funext dt' sh' nm'
    by_cases he : nm' = nm
    · subst he
      by_cases hd : dt' = dt
      · subst hd
        by_cases hs : sh' = sh
        · subst hs; simpa using h.1.symm
        · simp [hs]; exact (h.2 dt' sh' (by simp [hs])).symm
      · simp [hd]; exact (h.2 dt' sh' (by simp [hd])).symm
    · simp [he]

private theorem withProdGuard_eq {ch : Nat} {b : BlockState} (h : ProdGuard ch b) :
    withProdGuard ch b = b := by
  rcases h with ⟨h1, h2, h3⟩
  unfold withProdGuard; dsimp only
  rw [setReg_idempotent h1, setReg_idempotent h2, setReg_idempotent h3]

theorem prodGuard_of_sameLocal {a : Agent} {ch : Nat} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) :
    ProdGuard ch (σ₁.view a) ↔ ProdGuard ch (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  simp only [ProdGuard, HasReg, hr]

theorem prodStartGuard_of_sameLocal {a : Agent} {P ch : Nat} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) :
    ProdStartGuard P ch (σ₁.view a) ↔ ProdStartGuard P ch (σ₂.view a) := by
  have hl' : { σ₁.view a with mem := (σ₂.view a).mem } = σ₂.view a := hl
  have hr : (σ₁.view a).regs = (σ₂.view a).regs := by simpa using congrArg BlockState.regs hl'
  simp only [ProdStartGuard, prodGuard_of_sameLocal hl, hr]

theorem prodPcGuard_of_sameLocal {a : Agent} {P ch : Nat} {pc : ProdPC} {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal a σ₁ σ₂) :
    ProdPcGuard P ch pc (σ₁.view a) ↔ ProdPcGuard P ch pc (σ₂.view a) := by
  cases pc with
  | counter => exact prodStartGuard_of_sameLocal hl
  | _ => exact prodGuard_of_sameLocal hl

private theorem hasReg_setReg_same (s : BlockState) (nm : RegName) (dt : TileDType)
    (sh : TileShape) (v : Tile dt sh) :
    HasReg (s.setReg nm dt sh v) nm dt sh v := by
  refine ⟨by simp [BlockState.setReg], fun dt' sh' hne => ?_⟩
  simp only [BlockState.setReg]
  by_cases hd : dt' = dt
  · subst hd
    have hs : sh' ≠ sh := fun h => hne ⟨rfl, h⟩
    simp [hs]
  · simp [hd]

private theorem hasReg_setReg_ne {s : BlockState} {nm nm' : RegName} {dt dt' : TileDType}
    {sh sh' : TileShape} {v : Tile dt sh} (v' : Tile dt' sh') (hne : nm ≠ nm')
    (h : HasReg s nm dt sh v) :
    HasReg (s.setReg nm' dt' sh' v') nm dt sh v :=
  ⟨by simpa [BlockState.setReg, hne] using h.1,
   fun dt'' sh'' hne' => by simpa [BlockState.setReg, hne] using h.2 dt'' sh'' hne'⟩

theorem prodStartGuard_of_validInit {P : Nat} {twoChunks : Bool} {inp : Inputs P twoChunks}
    {init : DistState} (hv : UnifiedScaledValidInit P twoChunks inp init)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    ProdStartGuard P ch.val (init.view (prod P r ch k)) ∧
    (init.view (prod P r ch k)).regs .nat [] "tile_base" =
      some (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P)) ∧
    (init.view (prod P r ch k)).regs .bf16 [P] "gemm_tile" =
      some (prodGemmTile P twoChunks inp r ch k) := by
  have hctx := hv.2.2.1 r ch k
  have hregs : (init.view (prod P r ch k)).regs = prodInitRegs P twoChunks inp r ch k := by
    change (init.context (prod P r ch k)).regs = _
    rw [hctx]
  have htb : (init.view (prod P r ch k)).regs .nat [] "tile_base" =
      some (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P)) := by
    rw [hregs]; simp [prodInitRegs, BlockState.setReg]
  have hgt : (init.view (prod P r ch k)).regs .bf16 [P] "gemm_tile" =
      some (prodGemmTile P twoChunks inp r ch k) := by
    rw [hregs]; simp [prodInitRegs, BlockState.setReg]
  have hpg : ProdGuard ch.val (init.view (prod P r ch k)) := by
    have hbase : ProdGuard ch.val
        ((((((default : BlockState).setReg "group_id" .int [] (Tile.scalar (ch.val : Int))).setReg
            "num_block_m" .int [] (Tile.scalar (1 : Int))).setReg
            "tiles_n_this_group" .int [] (Tile.scalar (2 : Int))).setReg
            "tile_base" .nat [] (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P))).setReg
            "gemm_tile" .bf16 [P] (prodGemmTile P twoChunks inp r ch k)) := by
      refine ⟨?_, ?_, ?_⟩
      all_goals
        repeat (first | exact hasReg_setReg_same .. | apply hasReg_setReg_ne _ (by decide))
    rcases hbase with ⟨h1, h2, h3⟩
    have hregs' : (init.view (prod P r ch k)).regs =
        ((((((default : BlockState).setReg "group_id" .int [] (Tile.scalar (ch.val : Int))).setReg
            "num_block_m" .int [] (Tile.scalar (1 : Int))).setReg
            "tiles_n_this_group" .int [] (Tile.scalar (2 : Int))).setReg
            "tile_base" .nat [] (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P))).setReg
            "gemm_tile" .bf16 [P] (prodGemmTile P twoChunks inp r ch k)).regs := hregs
    exact ⟨⟨by rw [hregs']; exact h1.1, fun dt sh hne => by rw [hregs']; exact h1.2 dt sh hne⟩,
           ⟨by rw [hregs']; exact h2.1, fun dt sh hne => by rw [hregs']; exact h2.2 dt sh hne⟩,
           ⟨by rw [hregs']; exact h3.1, fun dt sh hne => by rw [hregs']; exact h3.2 dt sh hne⟩⟩
  exact ⟨⟨hpg, by simp [htb], by simp [hgt]⟩, htb, hgt⟩

/-! #### `gemmTileStmt` symbolic execution and footprint -/

/-- Memory update produced by `gemmTileStmt P` writing `tile` at `base..base+P-1`. -/
def writeGemmTileMem (P : Nat) (b : BlockState) (base : Nat) (tile : Tile .bf16 [P]) : BlockState :=
  (TileShape.allIndices [P]).foldl
    (fun acc i => acc.writeMemTyped .bf16 "grouped_gemm_out_ptr" (base + i.1.val) (tile.data i)) b

private theorem foldl_writeMemTyped_meta {α : Type} (l : List α) (f : α → Nat × Option ℝ) (b : BlockState) :
    let res := l.foldl (fun acc x => acc.writeMemTyped .bf16 "grouped_gemm_out_ptr" (f x).1 (f x).2) b
    res.regs = b.regs ∧ res.pids = b.pids ∧ res.undef = b.undef ∧ res.numPids = b.numPids := by
  induction l generalizing b with
  | nil => exact ⟨rfl, rfl, rfl, rfl⟩
  | cons x xs ih =>
    simp only [List.foldl_cons]
    exact ih (b.writeMemTyped .bf16 "grouped_gemm_out_ptr" (f x).1 (f x).2)

private theorem foldl_writeMemTyped_mem_other {α : Type} (l : List α) (f : α → Nat × Option ℝ)
    (b : BlockState) (reg : RegionName) (off : Nat)
    (hne : ∀ x ∈ l, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = (f x).1)) :
    (l.foldl (fun acc x => acc.writeMemTyped .bf16 "grouped_gemm_out_ptr" (f x).1 (f x).2) b).mem reg off =
      b.mem reg off := by
  induction l generalizing b with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ih _ (fun y hy => hne y (List.mem_cons_of_mem x hy))]
    have hx := hne x (List.mem_cons_self ..)
    simp only [BlockState.writeMemTyped, BlockState.writeMemAs]
    by_cases h1 : reg = "grouped_gemm_out_ptr" ∧ off = (f x).1
    · exact False.elim (hx h1)
    · rw [if_neg h1]

private theorem foldl_writeMemTyped_mem_hit {α : Type} (l : List α) (f : α → Nat × Option ℝ)
    (b : BlockState) (x0 : α) (hmem : x0 ∈ l)
    (hinj : ∀ x ∈ l, (f x).1 = (f x0).1 → x = x0)
    (hsome : ∃ v, (f x0).2 = some v) :
    (l.foldl (fun acc x => acc.writeMemTyped .bf16 "grouped_gemm_out_ptr" (f x).1 (f x).2) b).mem
      "grouped_gemm_out_ptr" (f x0).1 = .of .bf16 (f x0).2 := by
  induction l generalizing b with
  | nil => cases hmem
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hmem with hxeq | hxt
    · subst hxeq
      by_cases hdup : ∃ y ∈ xs, (f y).1 = (f x0).1
      · rcases hdup with ⟨y, hyt, hfy⟩
        have hyx : y = x0 := hinj y (List.mem_cons_of_mem x0 hyt) hfy
        subst hyx
        exact ih _ hyt (fun z hz => hinj z (List.mem_cons_of_mem y hz))
      · rw [foldl_writeMemTyped_mem_other xs f _ "grouped_gemm_out_ptr" (f x0).1
          (fun y hy ⟨_, heq⟩ => hdup ⟨y, hy, heq.symm⟩)]
        rcases hsome with ⟨v, hv⟩
        simp [BlockState.writeMemTyped, BlockState.writeMemAs, hv, FloatDType.storeValue, FloatDType.ofReal]
    · exact ih _ hxt (fun z hz => hinj z (List.mem_cons_of_mem x hz))

theorem writeGemmTileMem_meta (P : Nat) (b : BlockState) (base : Nat) (tile : Tile .bf16 [P]) :
    (writeGemmTileMem P b base tile).regs = b.regs ∧
    (writeGemmTileMem P b base tile).pids = b.pids ∧
    (writeGemmTileMem P b base tile).undef = b.undef ∧
    (writeGemmTileMem P b base tile).numPids = b.numPids :=
  foldl_writeMemTyped_meta (TileShape.allIndices [P]) (fun i => (base + i.1.val, tile.data i)) b

theorem writeGemmTileMem_prodGuard {P ch : Nat} {b : BlockState} {base : Nat} {tile : Tile .bf16 [P]}
    (hg : ProdGuard ch b) : ProdGuard ch (writeGemmTileMem P b base tile) := by
  have hr := (writeGemmTileMem_meta P b base tile).1
  simpa only [ProdGuard, HasReg, hr] using hg

theorem writeGemmTileMem_hit (P : Nat) (b : BlockState) (base : Nat) (tile : Tile .bf16 [P])
    (p : Fin P) {v : ℝ} (hv : tile.data (p, PUnit.unit) = some v) :
    (writeGemmTileMem P b base tile).mem "grouped_gemm_out_ptr" (base + p.val) =
      .of .bf16 (some v) := by
  have hmem : ((p, PUnit.unit) : TileIndex [P]) ∈ TileShape.allIndices [P] := by
    simp [TileShape.allIndices, List.mem_finRange]
  have h := foldl_writeMemTyped_mem_hit (TileShape.allIndices [P])
    (fun i => (base + i.1.val, tile.data i)) b (p, PUnit.unit) hmem
    (fun x _ hx => by
      rcases x with ⟨px, u⟩; cases u
      dsimp only at hx
      have hval : px.val = p.val := by omega
      exact Prod.ext (Fin.ext hval) rfl)
    ⟨v, hv⟩
  simpa [writeGemmTileMem, hv] using h

theorem writeGemmTileMem_other (P : Nat) (b : BlockState) (base : Nat) (tile : Tile .bf16 [P])
    (reg : RegionName) (off : Nat)
    (hne : ∀ p : Fin P, ¬ (reg = "grouped_gemm_out_ptr" ∧ off = base + p.val)) :
    (writeGemmTileMem P b base tile).mem reg off = b.mem reg off :=
  foldl_writeMemTyped_mem_other (TileShape.allIndices [P])
    (fun i => (base + i.1.val, tile.data i)) b reg off
    (fun x _ => hne x.1)

private theorem evalOp_gemmTileOff {P : Nat} {b : BlockState} {base : Nat}
    (hb : b.regs .nat [] "tile_base" = some (Tile.scalar base)) :
    evalOp (.add .nat .scalarL (.ref .nat [] "tile_base") (.arange P)) b =
      some ⟨fun i => base + i.1.val⟩ := by
  simp only [evalOp, hb, bind, Option.bind_some]
  congr 1

theorem gemmTileStmt_step {P : Nat} {b : BlockState} {base : Nat} {tile : Tile .bf16 [P]}
    (hb : b.regs .nat [] "tile_base" = some (Tile.scalar base))
    (ht : b.regs .bf16 [P] "gemm_tile" = some tile) :
    stepStmt (gemmTileStmt P) b = some (writeGemmTileMem P b base tile) ∧
    stmtFoot (gemmTileStmt P) b =
      (∅, { c : BlockCell | ∃ p : Fin P, c = (("grouped_gemm_out_ptr" : RegionName), base + p.val) }) := by
  have hoff := evalOp_gemmTileOff (P := P) hb
  have hval : evalOp (.ref .bf16 [P] "gemm_tile") b = some tile := by rw [evalOp]; exact ht
  constructor
  · simp only [gemmTileStmt, stepStmt, hoff, hval, bind, Option.bind_some, ↓reduceIte, writeGemmTileMem]
    rfl
  · simp only [gemmTileStmt, stmtFoot, memReads, maskReads, accessCells, MaskOpt.Active,
      opReads, hoff, Set.union_empty]
    ext ⟨reg, off⟩
    · simp
    · simp only [Set.mem_setOf_eq, Option.some.injEq, exists_eq_left']
      constructor
      · rintro ⟨⟨p, u⟩, _, h⟩; cases u
        exact ⟨p, h⟩
      · rintro ⟨p, h⟩
        exact ⟨(p, PUnit.unit), trivial, h⟩

/-! #### Compiled `prodWithTileBody` cursors, site groups, and symbolic cut preparation -/

private def prodBaseBody : Body :=
  nonPersistentElected "gemm_counter" "gemm_done_flag_ptr"

private def prodBranchYes : List Node :=
  match (prodBaseBody.nodes[3]? : Option Node) with
  | some (.branch _ yes _) => yes
  | _ => []

/-- Exact producer `SiteGroup` emitted at Cut 0 for chunk `ch`:
GPU `acq_rel` atomic add `+1` on `gemm_counter[ch]`. -/
def gProdCounter (r : Fin 2) (ch : Nat) : SiteGroup :=
  { head := .atomic (cntCell r.val ch) (.atomic .gpu .acqRel) (.add .nat 1)
    readLane := some { dest := { name := "__triton_dist_site0_result", dtype := .int, shape := [] }
                       lane := 0, last := Bool.true, counting := some .int32 } }

/-- Exact producer `SiteGroup` emitted at Cut 1 (second arriver) for chunk `ch`:
SYS `release` atomic add `+1` on `gemm_done_flag_ptr[ch]`. -/
def gProdBarrier (r : Fin 2) (ch : Nat) : SiteGroup :=
  { head := .atomic (gemmDoneCell r.val ch) (.atomic .sys .release) (.add .nat 1) }

def prodAfterCounterCursor : Cursor :=
  { work := [.code (prodBaseBody.nodes.drop 2)] }

private def prodAfterFirstCursor (r : Fin 2) (ch : Nat) : Cursor :=
  prodAfterCounterCursor.resume (gProdCounter r ch) [some (.of .nat 0)]

private def prodAfterLastCursor (r : Fin 2) (ch : Nat) : Cursor :=
  prodAfterCounterCursor.resume (gProdCounter r ch) [some (.of .nat 1)]

def prodAfterBarrierCursor : Cursor :=
  { work := [.code (prodBranchYes.drop 2), .code []] }

private def prodResetCursor (r : Fin 2) (ch : Nat) : Cursor :=
  prodAfterBarrierCursor.resume (gProdBarrier r ch) [some (.of .nat 0)]

/-- Exact compiled `prodWithTileBody P persistent` cursor for each `ProdPC`. -/
def prodCursorOf (P : Nat) (persistent : Bool) (r : Fin 2) (ch : Nat) : ProdPC → Cursor
  | .counter => (prodWithTileBody P persistent).start
  | .afterFirst => prodAfterFirstCursor r ch
  | .afterLast => prodAfterLastCursor r ch
  | .reset => prodResetCursor r ch

private theorem prodCursorOf_eq (P : Nat) (persistent : Bool) (r : Fin 2) (ch : Nat) (pc : ProdPC) :
    prodCursorOf P persistent r ch pc = prodCursorOf P Bool.false r ch pc := by
  cases pc <;> simp [prodCursorOf, prodWithTileBody, prodBody_eq]

private def prodCut0Code : List Stmt :=
  match (prodBaseBody.nodes[0]? : Option Node) with
  | some (.code ss) => ss
  | _ => []

private def prodCut1FirstCode : List Stmt :=
  match (prodAfterFirstCursor 0 0).prepare
      { agent := .thread ⟨0, [0]⟩ 0 0, numRanks := 2, symmetric := RepairedSourceConsumer.isSymm,
        signalRegion := fun p => if p.region == "gemm_counter" || p.region == "gemm_done_flag_ptr" then some .int32 else none,
        waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.false }
      (withProdGuard 0 default) with
  | some c => c.evaluated.code
  | none => []

private def prodCut1LastCode : List Stmt :=
  match (prodAfterLastCursor 0 0).prepare
      { agent := .thread ⟨0, [0]⟩ 0 0, numRanks := 2, symmetric := RepairedSourceConsumer.isSymm,
        signalRegion := fun p => if p.region == "gemm_counter" || p.region == "gemm_done_flag_ptr" then some .int32 else none,
        waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.false }
      (withProdGuard 0 default) with
  | some c => c.evaluated.code
  | none => []

private def prodResetStmts : List Stmt :=
  match (prodBranchYes[2]? : Option Node) with
  | some (.code stmts) => stmts
  | _ => []

local syntax "step_code " term : conv
local macro_rules
  | `(conv| step_code $h) =>
    `(conv| (first
      | (rw [stepPrefixCode_eq]; tactic => exact $h)
      | (whnf; arg @4; first
          | (rw [stepPrefixCode_eq]; tactic => exact $h)
          | (whnf; arg @4; first
              | (rw [stepPrefixCode_eq]; tactic => exact $h)
              | (whnf; arg @4; first
                  | (rw [stepPrefixCode_eq]; tactic => exact $h)
                  | (whnf; arg @4; first
                      | (rw [stepPrefixCode_eq]; tactic => exact $h)
                      | (whnf; arg @4; (rw [stepPrefixCode_eq]; tactic => exact $h))))))))

private theorem chunk_cases {twoChunks : Bool} (ch : Fin (chunkCount twoChunks)) :
    ch.val = 0 ∨ ch.val = 1 := by
  have h := ch.isLt
  cases twoChunks
  · simp only [chunkCount, Bool.false_eq_true, ↓reduceIte] at h; omega
  · simp only [chunkCount, ↓reduceIte] at h; omega

private theorem prod_cut0_prepare_aux (P : Nat) {twoChunks : Bool} (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (b b1 : BlockState)
    (hstep : stepStmts [gemmTileStmt P] b = some (withProdGuard ch.val b1)) :
    ∃ cut,
      (prodCursorOf P Bool.false r ch.val .counter).prepare (prodArgs P r ch k) b = some cut ∧
      cut.evaluated.code = gemmTileStmt P :: prodCut0Code ∧
      cut.next = some (gProdCounter r ch.val, prodAfterCounterCursor) := by
  have hnx : ((prodCursorOf P Bool.false r ch.val .counter).prepare (prodArgs P r ch k) b).map
      (fun c => (c.evaluated.code, c.next)) =
      some (gemmTileStmt P :: prodCut0Code, some (gProdCounter r ch.val, prodAfterCounterCursor)) := by
    have hch := chunk_cases ch
    rcases hch with h0 | h1
    · rw [h0] at hstep ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hstep
        rfl'
    · rw [h1] at hstep ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hstep
        rfl'
  cases h : (prodCursorOf P Bool.false r ch.val .counter).prepare (prodArgs P r ch k) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

theorem prod_cut0_prepare (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (b : BlockState)
    (hg : ProdStartGuard P ch.val b) :
    ∃ cut,
      (prodCursorOf P persistent r ch.val .counter).prepare (prodArgs P r ch k) b = some cut ∧
      cut.evaluated.code = gemmTileStmt P :: prodCut0Code ∧
      cut.next = some (gProdCounter r ch.val, prodAfterCounterCursor) := by
  rw [prodCursorOf_eq]
  rcases hg with ⟨hpg, htb, hgt⟩
  obtain ⟨baseTile, hbase⟩ := Option.isSome_iff_exists.mp htb
  obtain ⟨tile, htile⟩ := Option.isSome_iff_exists.mp hgt
  have hbase' : b.regs .nat [] "tile_base" = some (Tile.scalar (baseTile.data PUnit.unit)) := by
    rw [hbase]; congr 1
  have hst : stepStmts [gemmTileStmt P] b = some (writeGemmTileMem P b (baseTile.data PUnit.unit) tile) := by
    rw [stepStmts, (gemmTileStmt_step hbase' htile).1]; dsimp only; rw [stepStmts]
  have hpg1 : ProdGuard ch.val (writeGemmTileMem P b (baseTile.data PUnit.unit) tile) :=
    writeGemmTileMem_prodGuard hpg
  rw [← withProdGuard_eq hpg1] at hst
  exact prod_cut0_prepare_aux P r ch k b (writeGemmTileMem P b (baseTile.data PUnit.unit) tile) hst

set_option maxRecDepth 20000 in
theorem prod_cut1_first_prepare (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (b : BlockState)
    (hg : ProdGuard ch.val b) :
    ∃ cut,
      (prodCursorOf P persistent r ch.val .afterFirst).prepare (prodArgs P r ch k) b = some cut ∧
      cut.evaluated.code = prodCut1FirstCode ∧
      cut.next = none := by
  rw [prodCursorOf_eq, ← withProdGuard_eq hg]
  have hnx : ((prodCursorOf P Bool.false r ch.val .afterFirst).prepare (prodArgs P r ch k) (withProdGuard ch.val b)).map
      (fun c => (c.evaluated.code, c.next)) = some (prodCut1FirstCode, none) := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl'
    · rw [h1]; fin_cases r <;> rfl'
  cases h : (prodCursorOf P Bool.false r ch.val .afterFirst).prepare (prodArgs P r ch k) (withProdGuard ch.val b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

set_option maxRecDepth 20000 in
theorem prod_cut1_last_prepare (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (b : BlockState)
    (hg : ProdGuard ch.val b) :
    ∃ cut,
      (prodCursorOf P persistent r ch.val .afterLast).prepare (prodArgs P r ch k) b = some cut ∧
      cut.evaluated.code = prodCut1LastCode ∧
      cut.next = some (gProdBarrier r ch.val, prodAfterBarrierCursor) := by
  rw [prodCursorOf_eq, ← withProdGuard_eq hg]
  have hnx : ((prodCursorOf P Bool.false r ch.val .afterLast).prepare (prodArgs P r ch k) (withProdGuard ch.val b)).map
      (fun c => (c.evaluated.code, c.next)) =
      some (prodCut1LastCode, some (gProdBarrier r ch.val, prodAfterBarrierCursor)) := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl'
    · rw [h1]; fin_cases r <;> rfl'
  cases h : (prodCursorOf P Bool.false r ch.val .afterLast).prepare (prodArgs P r ch k) (withProdGuard ch.val b) with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

private def pureOp {d : TileDType} {sh : TileShape} : Op d sh → Bool
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _
  | .ref .. | .programId _ | .numPrograms _ | .ptrBase _ | .arange _ => Bool.true
  | .boolNot a | .full _ a | .broadcast a _ | .castNatToInt a | .castIntToNat a
  | .castFloat _ _ a | .withPrecision _ _ a | .expandDim _ a => pureOp a
  | .eq _ _ a b | .ne _ _ a b | .le _ _ a b | .ge _ _ a b | .gt _ _ a b | .lt _ _ a b
  | .boolAnd _ a b | .boolOr _ a b | .ptrAdd _ a b
  | .add _ _ a b | .sub _ _ a b | .mul _ _ a b
  | .floorDiv _ _ a b | .mod _ _ a b => pureOp a && pureOp b
  | .where c a b => pureOp c && pureOp a && pureOp b
  | _ => Bool.false

private def isPureAssign : Stmt → Bool
  | .assign _ _ _ op => pureOp op
  | _ => Bool.false

private def isPureAssignGuardPres : Stmt → Bool
  | .assign _ _ nm op =>
    pureOp op && (nm != "group_id") && (nm != "num_block_m") && (nm != "tiles_n_this_group")
  | _ => Bool.false

private theorem opReads_pureOp :
    ∀ {d : TileDType} {sh : TileShape} (o : Op d sh), pureOp o = Bool.true → ∀ b, opReads o b = ∅
  | _, _, .const _, _, _ | _, _, .constFloat _ _, _, _ | _, _, .constNat _, _, _
  | _, _, .constInt _, _, _ | _, _, .constBool _, _, _
  | _, _, .ref .., _, _ | _, _, .programId _, _, _ | _, _, .numPrograms _, _, _
  | _, _, .ptrBase _, _, _ | _, _, .arange _, _, _ => by rw [opReads]
  | _, _, .boolNot a, h, b | _, _, .full _ a, h, b | _, _, .broadcast a _, h, b
  | _, _, .castNatToInt a, h, b | _, _, .castIntToNat a, h, b
  | _, _, .castFloat _ _ a, h, b | _, _, .withPrecision _ _ a, h, b
  | _, _, .expandDim _ a, h, b => by rw [opReads]; exact opReads_pureOp a h b
  | _, _, .eq _ _ a c, h, b | _, _, .ne _ _ a c, h, b | _, _, .le _ _ a c, h, b
  | _, _, .ge _ _ a c, h, b | _, _, .gt _ _ a c, h, b | _, _, .lt _ _ a c, h, b
  | _, _, .boolAnd _ a c, h, b | _, _, .boolOr _ a c, h, b | _, _, .ptrAdd _ a c, h, b
  | _, _, .add _ _ a c, h, b | _, _, .sub _ _ a c, h, b | _, _, .mul _ _ a c, h, b
  | _, _, .floorDiv _ _ a c, h, b | _, _, .mod _ _ a c, h, b => by
    have ⟨ha, hc⟩ := Bool.and_eq_true_iff.mp h
    rw [opReads, opReads_pureOp a ha b, opReads_pureOp c hc b, Set.empty_union]
  | _, _, .where c x y, h, b => by
    have ⟨h1, hy⟩ := Bool.and_eq_true_iff.mp h
    have ⟨hc, hx⟩ := Bool.and_eq_true_iff.mp h1
    rw [opReads, opReads_pureOp c hc b, opReads_pureOp x hx b, opReads_pureOp y hy b,
      Set.empty_union, Set.empty_union]
  | _, _, .negInf, h, _ | _, _, .rand .., h, _ | _, _, .randTensor .., h, _ | _, _, .philox4x32 .., h, _
  | _, _, .uniform32 .., h, _ | _, _, .negFloat .., h, _ | _, _, .absFloat .., h, _ | _, _, .floatToInt .., h, _
  | _, _, .floatToNat .., h, _ | _, _, .castRealToInt8 .., h, _ | _, _, .decodeFloat8E5 .., h, _ | _, _, .div .., h, _
  | _, _, .divRN .., h, _ | _, _, .bitAnd .., h, _ | _, _, .bitOr .., h, _ | _, _, .bitXor .., h, _
  | _, _, .shiftLeft .., h, _ | _, _, .shiftRight .., h, _ | _, _, .exp .., h, _ | _, _, .libdeviceExp .., h, _
  | _, _, .libdeviceLog .., h, _ | _, _, .libdeviceExpm1 .., h, _ | _, _, .libdeviceLog1p .., h, _
  | _, _, .libdeviceTanh .., h, _ | _, _, .exp2 .., h, _ | _, _, .log .., h, _ | _, _, .log2 .., h, _
  | _, _, .sigmoid .., h, _ | _, _, .sqrt .., h, _ | _, _, .rsqrt .., h, _ | _, _, .libdeviceRsqrt .., h, _
  | _, _, .tanh .., h, _ | _, _, .sin .., h, _ | _, _, .cos .., h, _ | _, _, .tan .., h, _ | _, _, .atan .., h, _
  | _, _, .cosh .., h, _ | _, _, .sinh .., h, _ | _, _, .erf .., h, _ | _, _, .minPosInf .., h, _
  | _, _, .max2 .., h, _ | _, _, .maximumFloat .., h, _ | _, _, .pow .., h, _ | _, _, .libdevicePowi .., h, _
  | _, _, .ite .., h, _ | _, _, .reduceMin .., h, _ | _, _, .reduceMax .., h, _ | _, _, .reduceMaxNat .., h, _
  | _, _, .reduceMaxInt .., h, _ | _, _, .reduceSum .., h, _ | _, _, .reduceSumBool .., h, _
  | _, _, .reduceSumTyped .., h, _ | _, _, .reduceMaxTyped .., h, _ | _, _, .scan .., h, _ | _, _, .argMax .., h, _
  | _, _, .argMaxInt .., h, _ | _, _, .indexedMaxValue .., h, _ | _, _, .argMaxTyped .., h, _ | _, _, .argMin .., h, _
  | _, _, .sort .., h, _ | _, _, .dot .., h, _ | _, _, .dotTyped .., h, _ | _, _, .dotAcc .., h, _
  | _, _, .dotInt .., h, _ | _, _, .transpose .., h, _ | _, _, .reshape .., h, _ | _, _, .remap .., h, _
  | _, _, .join .., h, _ | _, _, .split .., h, _ | _, _, .ptrSub .., h, _ | _, _, .makeBlockPtr .., h, _
  | _, _, .makeBlockPtrDyn .., h, _ | _, _, .makeBlockPtrDynOffsets .., h, _ | _, _, .makeBlockPtrDynMetadata .., h, _
  | _, _, .advanceBlockPtr .., h, _ | _, _, .advanceBlockPtrDyn .., h, _ | _, _, .load .., h, _
  | _, _, .natToReal .., h, _ | _, _, .intToReal .., h, _ | _, _, .minimumFloat .., h, _ => Bool.noConfusion h

private theorem stmtsFoot_of_pureAssign (code : List Stmt) (h : code.all isPureAssign = Bool.true)
    (b : BlockState) : stmtsFoot code b = (∅, ∅) := by
  induction code generalizing b with
  | nil => simp [stmtsFoot]
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    cases st with
    | assign d sh nm op =>
      have hr : opReads op b = ∅ := opReads_pureOp op h.1 b
      rw [stmtsFoot]; simp only [stmtFoot, hr, Foot.seq]
      cases stepStmt (.assign d sh nm op) b <;> simp [ih h.2]
    | _ => simp [isPureAssign] at h

private theorem stepStmts_pureAssign_preserves {code : List Stmt} (h : code.all isPureAssign = Bool.true)
    {b b' : BlockState} (hrun : stepStmts code b = some b') :
    b'.mem = b.mem ∧ b'.pids = b.pids ∧ b'.undef = b.undef ∧ b'.numPids = b.numPids := by
  induction code generalizing b with
  | nil => rw [stepStmts] at hrun; cases hrun; exact ⟨rfl, rfl, rfl, rfl⟩
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      obtain ⟨hm, hp, hu, hn⟩ := ih h.2 hrun
      cases st with
      | assign d sh nm op =>
        simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hst
        obtain ⟨_, _, rfl⟩ := hst
        exact ⟨hm, hp, hu, hn⟩
      | _ => simp [isPureAssign] at h

private theorem stepStmts_pureAssignGuardPres {code : List Stmt}
    (h : code.all isPureAssignGuardPres = Bool.true)
    {b b' : BlockState} (hrun : stepStmts code b = some b') :
    ∀ dt sh nm, (nm = "group_id" ∨ nm = "num_block_m" ∨ nm = "tiles_n_this_group") →
      b'.regs dt sh nm = b.regs dt sh nm := by
  induction code generalizing b with
  | nil => rw [stepStmts] at hrun; cases hrun; intro _ _ _ _; rfl
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [stepStmts] at hrun
    cases hst : stepStmt st b with
    | none => simp [hst] at hrun
    | some mid =>
      simp only [hst] at hrun
      intro dt sh nm hnm
      rw [ih h.2 hrun dt sh nm hnm]
      cases st with
      | assign d s n op =>
        simp only [isPureAssignGuardPres, Bool.and_eq_true, bne_iff_ne] at h
        simp only [stepStmt, bind, Option.bind_eq_some_iff, Option.some.injEq] at hst
        obtain ⟨_, _, rfl⟩ := hst
        have hne : nm ≠ n := by
          rcases hnm with rfl | rfl | rfl
          · exact Ne.symm h.1.1.1.2
          · exact Ne.symm h.1.1.2
          · exact Ne.symm h.1.2
        simp [BlockState.setReg, hne]
      | _ => simp [isPureAssignGuardPres] at h

private theorem prodGuard_of_pureAssignGuardPres {ch : Nat} {code : List Stmt}
    (h : code.all isPureAssignGuardPres = Bool.true) {b b' : BlockState}
    (hg : ProdGuard ch b) (hrun : stepStmts code b = some b') :
    ProdGuard ch b' := by
  have hp := stepStmts_pureAssignGuardPres h hrun
  rcases hg with ⟨⟨h1a, h1b⟩, ⟨h2a, h2b⟩, ⟨h3a, h3b⟩⟩
  exact ⟨⟨by rw [hp _ _ _ (.inl rfl)]; exact h1a, fun dt sh hne => by rw [hp _ _ _ (.inl rfl)]; exact h1b dt sh hne⟩,
         ⟨by rw [hp _ _ _ (.inr (.inl rfl))]; exact h2a, fun dt sh hne => by rw [hp _ _ _ (.inr (.inl rfl))]; exact h2b dt sh hne⟩,
         ⟨by rw [hp _ _ _ (.inr (.inr rfl))]; exact h3a, fun dt sh hne => by rw [hp _ _ _ (.inr (.inr rfl))]; exact h3b dt sh hne⟩⟩

set_option maxRecDepth 20000 in
private theorem prodCut0_allPure : prodCut0Code.all isPureAssign = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem prodCut0_guardPres : prodCut0Code.all isPureAssignGuardPres = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem prodCut1_allPure (code : List Stmt) (hcode : code = prodCut1FirstCode ∨ code = prodCut1LastCode) :
    code.all isPureAssign = Bool.true := by
  rcases hcode with rfl | rfl <;> rfl'

set_option maxRecDepth 20000 in
private theorem prodCut1Last_guardPres : prodCut1LastCode.all isPureAssignGuardPres = Bool.true := by rfl'

private def prodResetOff : Op .nat [] :=
  match prodResetStmts with
  | [.store .int [] (.region _ off) _ .none] => off
  | _ => .constNat 0

private def prodResetVal : Op .int [] :=
  match prodResetStmts with
  | [.store .int [] (.region _ _) val .none] => val
  | _ => .constInt 0

set_option maxRecDepth 20000 in
private theorem prodResetStmts_eq :
    prodResetStmts = [.store .int [] (.region ⟨"gemm_counter"⟩ prodResetOff) prodResetVal .none] := by rfl'

set_option maxRecDepth 20000 in
private theorem prodResetOff_pure : pureOp prodResetOff = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem prodResetVal_pure : pureOp prodResetVal = Bool.true := by rfl'

set_option maxRecDepth 20000 in
private theorem prodResetOff_eval (ch : Nat) (hch : ch = 0 ∨ ch = 1) (b : BlockState) :
    evalOp prodResetOff (withProdGuard ch b) = some (Tile.scalar ch) := by
  rcases hch with rfl | rfl <;> rfl'

set_option maxRecDepth 20000 in
private theorem prodResetVal_eval (ch : Nat) (hch : ch = 0 ∨ ch = 1) (b : BlockState) :
    evalOp prodResetVal (withProdGuard ch b) = some (Tile.scalar (0 : Int)) := by
  have h : prodResetVal = (Op.lt ComparableDType.nat Broadcast.nil
      (Op.mul NumericDType.nat Broadcast.nil (Op.full [] (Op.constNat 2))
        (Op.mod IntegralDType.nat Broadcast.nil
          (Op.mod IntegralDType.int Broadcast.nil (Op.constInt (Int.ofNat 0))
              (Op.full [] (Op.constInt (Int.ofNat 4294967296)))).castIntToNat
          (Op.full [] (Op.constNat 4294967296))))
      (Op.full [] (Op.constNat 4294967296))).where
    (Op.mod IntegralDType.nat Broadcast.nil
        (Op.mod IntegralDType.int Broadcast.nil (Op.constInt (Int.ofNat 0))
            (Op.full [] (Op.constInt (Int.ofNat 4294967296)))).castIntToNat
        (Op.full [] (Op.constNat 4294967296))).castNatToInt
    (Op.sub NumericDType.int Broadcast.nil
      (Op.mod IntegralDType.nat Broadcast.nil
          (Op.mod IntegralDType.int Broadcast.nil (Op.constInt (Int.ofNat 0))
              (Op.full [] (Op.constInt (Int.ofNat 4294967296)))).castIntToNat
          (Op.full [] (Op.constNat 4294967296))).castNatToInt
      (Op.full [] (Op.constInt (Int.ofNat 4294967296)))) := by rfl'
  rw [h]
  simp [evalOp, -Tile.scalar_eta]
  ext ⟨⟩; rfl

theorem prod_cut2_reset_step {ch : Nat} (hch : ch = 0 ∨ ch = 1) (b : BlockState) (hg : ProdGuard ch b) :
    stepStmts prodResetStmts b = some (b.writeMemTyped .int "gemm_counter" ch 0) ∧
    stmtsFoot prodResetStmts b = (∅, {(("gemm_counter" : RegionName), ch)}) := by
  have heq := withProdGuard_eq hg
  rw [← heq, prodResetStmts_eq]
  have heOff := prodResetOff_eval ch hch b
  have heVal := prodResetVal_eval ch hch b
  constructor
  · rw [stepStmts, stepStmt]
    simp only [heOff, heVal, bind, Option.bind_some, TileShape.allIndices, List.foldl_cons,
      List.foldl_nil, Tile.scalar, ↓reduceIte, stepStmts]
    rfl
  · rw [stmtsFoot, stmtFoot]
    simp only [memReads, maskReads, accessCells, MaskOpt.Active,
      opReads_pureOp prodResetOff prodResetOff_pure,
      opReads_pureOp prodResetVal prodResetVal_pure,
      heOff, Foot.seq, Set.empty_union, Set.union_empty]
    simp only [stepStmt, heOff, heVal, bind, Option.bind_some, TileShape.allIndices,
      List.foldl_cons, List.foldl_nil, Tile.scalar, ↓reduceIte, stmtsFoot, Set.union_empty]
    ext ⟨reg, idx⟩
    · simp
    · simp only [Set.mem_setOf_eq, Set.mem_singleton_iff, Prod.mk.injEq,
        Option.some.injEq, exists_eq_left']
      constructor
      · rintro ⟨_, _, h1, h2⟩; exact ⟨h1, h2⟩
      · rintro ⟨rfl, rfl⟩; exact ⟨PUnit.unit, trivial, rfl, rfl⟩

theorem prod_cut2_reset_prepare (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (b : BlockState)
    (hg : ProdGuard ch.val b) :
    ∃ cut,
      (prodCursorOf P persistent r ch.val .reset).prepare (prodArgs P r ch k) b = some cut ∧
      cut.evaluated.code = prodResetStmts ∧
      cut.next = none := by
  rw [prodCursorOf_eq]
  have hst := (prod_cut2_reset_step (chunk_cases ch) b hg).1
  have hnx : ((prodCursorOf P Bool.false r ch.val .reset).prepare (prodArgs P r ch k) b).map
      (fun c => (c.evaluated.code, c.next)) = some (prodResetStmts, none) := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0] at hst ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hst
        rfl'
    · rw [h1] at hst ⊢
      fin_cases r
      all_goals
        conv_lhs => arg 2; step_code hst
        rfl'
  cases h : (prodCursorOf P Bool.false r ch.val .reset).prepare (prodArgs P r ch k) b with
  | none => simp [h] at hnx
  | some cut =>
    simp only [h, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hnx
    exact ⟨cut, rfl, hnx.1, hnx.2⟩

/-! #### Producer program reduction, `FootprintSound`, `NextLocal`, and raw `agentProgram` bridge -/

private theorem prod_enter_afterFirst (r : Fin 2) (ch : Nat) (hch : ch = 0 ∨ ch = 1) (b : BlockState) :
    (prodAfterFirstCursor r ch).enter b =
      some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int))) := by
  rcases hch with rfl | rfl <;> fin_cases r <;> rfl'

private theorem prod_enter_afterLast (r : Fin 2) (ch : Nat) (hch : ch = 0 ∨ ch = 1) (b : BlockState) :
    (prodAfterLastCursor r ch).enter b =
      some (b.setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int))) := by
  rcases hch with rfl | rfl <;> fin_cases r <;> rfl'

private theorem prod_enter_counter (P : Nat) (persistent : Bool) (r : Fin 2) (ch : Nat) (b : BlockState) :
    (prodCursorOf P persistent r ch .counter).enter b = some b := by
  rw [prodCursorOf_eq]; rfl

private theorem prod_enter_reset (r : Fin 2) (ch : Nat) (hch : ch = 0 ∨ ch = 1) (b : BlockState) :
    (prodResetCursor r ch).enter b = some b := by
  rcases hch with rfl | rfl <;> fin_cases r <;> rfl'

private def prodEntered (P : Nat) {twoChunks : Bool} (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (v : Int) (σ : DistState) : DistState :=
  σ.setView (prod P r ch k)
    ((σ.view (prod P r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v))

private theorem setView_numRanks (σ : DistState) (a : Agent) (b : BlockState) :
    (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂) (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  have h1' := congrArg (fun b => { b with mem := (σ₃.view a).mem }) h1
  dsimp only at h1'
  exact h1'.trans h2

private theorem prodEntered_props (P : Nat) {twoChunks : Bool} (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState) (v : Int) :
    (∀ q, (prodEntered P r ch k v σ).cell q = σ.cell q) ∧
    (∀ a, a ≠ prod P r ch k → DistState.SameLocal a σ (prodEntered P r ch k v σ)) ∧
    (prodEntered P r ch k v σ).numRanks = σ.numRanks := by
  have hseg := Segment.ofStmts_footprintSound_of_cta
    (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl
    [.assign .int [] "__triton_dist_site0_result" (.constInt v)]
  have hrun : (Segment.ofStmts (prod P r ch k)
      [.assign .int [] "__triton_dist_site0_result" (.constInt v)]).run σ =
      some (prodEntered P r ch k v σ) := by
    rw [Segment.ofStmts_run_view]
    simp [stepStmts, stepStmt, evalOp, prodEntered]
  have hwrites : (Segment.ofStmts (prod P r ch k)
      [.assign .int [] "__triton_dist_site0_result" (.constInt v)]).writes σ = ∅ := by
    ext q; simp [Segment.ofStmts, stmtFoot, opReads]
  exact ⟨fun q => hseg.frame σ _ hrun q (by rw [hwrites]; exact Set.notMem_empty q),
         fun a hne => DistState.sameLocal_setView_ne σ hne _, setView_numRanks ..⟩

private theorem prodEntered_sameLocal_congr (P : Nat) {twoChunks : Bool} (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) {σ₁ σ₂ : DistState} (v : Int)
    (hl : DistState.SameLocal (prod P r ch k) σ₁ σ₂) :
    DistState.SameLocal (prod P r ch k) (prodEntered P r ch k v σ₁) (prodEntered P r ch k v σ₂) := by
  have hv1 : (prodEntered P r ch k v σ₁).view (prod P r ch k) =
      (σ₁.view (prod P r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ₁ _ rfl rfl rfl
  have hv2 : (prodEntered P r ch k v σ₂).view (prod P r ch k) =
      (σ₂.view (prod P r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ₂ _ rfl rfl rfl
  have hl' : { σ₁.view (prod P r ch k) with mem := (σ₂.view (prod P r ch k)).mem } =
      σ₂.view (prod P r ch k) := hl
  have hr : (σ₁.view (prod P r ch k)).regs = (σ₂.view (prod P r ch k)).regs := by
    simpa using congrArg BlockState.regs hl'
  have hp : (σ₁.view (prod P r ch k)).pids = (σ₂.view (prod P r ch k)).pids := by
    simpa using congrArg BlockState.pids hl'
  have hu : (σ₁.view (prod P r ch k)).undef = (σ₂.view (prod P r ch k)).undef := by
    simpa using congrArg BlockState.undef hl'
  have hn : (σ₁.view (prod P r ch k)).numPids = (σ₂.view (prod P r ch k)).numPids := by
    simpa using congrArg BlockState.numPids hl'
  unfold DistState.SameLocal
  rw [hv1, hv2]
  simp only [BlockState.setReg]
  cases h1 : σ₁.view (prod P r ch k)
  cases h2 : σ₂.view (prod P r ch k)
  rw [h1, h2] at hr hp hu hn
  dsimp only at hr hp hu hn
  cases hr; cases hp; cases hu; cases hn; rfl

private theorem setView_prodEntered_eq (P : Nat) {twoChunks : Bool} (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState) (v : Int) (b : BlockState)
    (hp : b.pids = DistState.programIds [P + 2 * ch.val + k.val])
    (hu : b.undef = (σ.context (prod P r ch k)).undef)
    (hn : b.numPids = (σ.context (prod P r ch k)).numPids)
    (hcell1 : ∀ q, ((prodEntered P r ch k v σ).setView (prod P r ch k) b).cell q =
      (prodEntered P r ch k v σ).cell q)
    (hcell2 : ∀ q, (σ.setView (prod P r ch k) b).cell q = σ.cell q) :
    (prodEntered P r ch k v σ).setView (prod P r ch k) b = σ.setView (prod P r ch k) b := by
  have hvEnt : (prodEntered P r ch k v σ).view (prod P r ch k) =
      (σ.view (prod P r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
    DistState.view_setView (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ _ rfl rfl rfl
  have huEnt : ((prodEntered P r ch k v σ).context (prod P r ch k)).undef = (σ.context (prod P r ch k)).undef := by
    have h := congrArg BlockState.undef hvEnt
    change ((prodEntered P r ch k v σ).context (prod P r ch k)).undef = _ at h; exact h
  have hnEnt : ((prodEntered P r ch k v σ).context (prod P r ch k)).numPids = (σ.context (prod P r ch k)).numPids := by
    have h := congrArg BlockState.numPids hvEnt
    change ((prodEntered P r ch k v σ).context (prod P r ch k)).numPids = _ at h; exact h
  have hvA : ((prodEntered P r ch k v σ).setView (prod P r ch k) b).view (prod P r ch k) = b :=
    DistState.view_setView (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl
      (prodEntered P r ch k v σ) b hp (hu.trans huEnt.symm) (hn.trans hnEnt.symm)
  have hvB : (σ.setView (prod P r ch k) b).view (prod P r ch k) = b :=
    DistState.view_setView (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ b hp hu hn
  have hnum : ((prodEntered P r ch k v σ).setView (prod P r ch k) b).numRanks =
      (σ.setView (prod P r ch k) b).numRanks := by
    rw [setView_numRanks, setView_numRanks]; exact (prodEntered_props P r ch k σ v).2.2
  have hcell : ((prodEntered P r ch k v σ).setView (prod P r ch k) b).cell =
      (σ.setView (prod P r ch k) b).cell := by
    funext q; rw [hcell1 q, (prodEntered_props P r ch k σ v).1 q, hcell2 q]
  have hctx : ((prodEntered P r ch k v σ).setView (prod P r ch k) b).context =
      (σ.setView (prod P r ch k) b).context := by
    funext y
    by_cases hy : y = prod P r ch k
    · subst hy
      have hr : (((prodEntered P r ch k v σ).setView (prod P r ch k) b).context (prod P r ch k)).regs =
          ((σ.setView (prod P r ch k) b).context (prod P r ch k)).regs :=
        (congrArg BlockState.regs hvA).trans (congrArg BlockState.regs hvB).symm
      have hu' : (((prodEntered P r ch k v σ).setView (prod P r ch k) b).context (prod P r ch k)).undef =
          ((σ.setView (prod P r ch k) b).context (prod P r ch k)).undef :=
        (congrArg BlockState.undef hvA).trans (congrArg BlockState.undef hvB).symm
      have hn' : (((prodEntered P r ch k v σ).setView (prod P r ch k) b).context (prod P r ch k)).numPids =
          ((σ.setView (prod P r ch k) b).context (prod P r ch k)).numPids :=
        (congrArg BlockState.numPids hvA).trans (congrArg BlockState.numPids hvB).symm
      cases c1 : ((prodEntered P r ch k v σ).setView (prod P r ch k) b).context (prod P r ch k)
      cases c2 : (σ.setView (prod P r ch k) b).context (prod P r ch k)
      rw [c1, c2] at hr hu' hn'; simp only at hr hu' hn'
      cases hr; cases hu'; cases hn'; rfl
    · have hctx_ne : ∀ (τ : DistState) (b' : BlockState), (τ.setView (prod P r ch k) b').context y = τ.context y := by
        intro τ b'; change Function.update τ.context (prod P r ch k) _ y = τ.context y
        exact Function.update_of_ne hy _ _
      rw [hctx_ne, hctx_ne]; unfold prodEntered; exact hctx_ne σ _
  cases hA : (prodEntered P r ch k v σ).setView (prod P r ch k) b
  cases hB : σ.setView (prod P r ch k) b
  rw [hA, hB] at hnum hcell hctx; simp only at hnum hcell hctx
  subst hnum; subst hcell; subst hctx; rfl

private theorem prod_seg_counter_eq (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : ProdStartGuard P ch.val (σ.view (prod P r ch k))) :
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .counter)).run σ =
      (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).run σ ∧
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .counter)).reads σ =
      (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).reads σ ∧
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .counter)).writes σ =
      (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).writes σ ∧
    (agentProgramLocal (prodArgs P r ch k)).next (prodCursorOf P persistent r ch.val .counter) σ =
      .emitGroup ((gProdCounter r ch.val).head.emission (prod P r ch k)) []
        (prodAfterCounterCursor.resume (gProdCounter r ch.val)) := by
  obtain ⟨cut, hp, hcode, hnext⟩ := prod_cut0_prepare P persistent r ch k (σ.view (prod P r ch k)) hg
  have hret : (prodCursorOf P persistent r ch.val .counter).returned = none := by
    rw [prodCursorOf_eq]; rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((prodCursorOf P persistent r ch.val .counter).prepare (prodArgs P r ch k) (σ.view (prod P r ch k))).bind
      (fun c => (if (prodCursorOf P persistent r ch.val .counter).returned.isNone then some σ else none).bind
        fun st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).run st) = _
    rw [hp, hret]; simp [hcode]
  · change (match (prodCursorOf P persistent r ch.val .counter).prepare (prodArgs P r ch k) (σ.view (prod P r ch k)),
        (if (prodCursorOf P persistent r ch.val .counter).returned.isNone then some σ else none) with
      | some c, some st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hp, hret]; simp [hcode]
  · change (match (prodCursorOf P persistent r ch.val .counter).prepare (prodArgs P r ch k) (σ.view (prod P r ch k)),
        (if (prodCursorOf P persistent r ch.val .counter).returned.isNone then some σ else none) with
      | some c, some st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hp, hret]; simp [hcode]
  · change (match ((prodCursorOf P persistent r ch.val .counter).prepare (prodArgs P r ch k) (σ.view (prod P r ch k))).bind (·.next) with
      | none => Next.finish
      | some (group, rest) =>
        Next.emitGroup (group.head.emission (prod P r ch k)) (group.tail.map (SiteEvent.emission (prod P r ch k)))
          (rest.resume group)) = _
    rw [hp, Option.bind_some, hnext]; rfl

private theorem prod_seg_afterFirst_eq (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : ProdGuard ch.val (σ.view (prod P r ch k))) :
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .afterFirst)).run σ =
      (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).run (prodEntered P r ch k 0 σ) ∧
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .afterFirst)).reads σ =
      (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).reads (prodEntered P r ch k 0 σ) ∧
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .afterFirst)).writes σ =
      (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).writes (prodEntered P r ch k 0 σ) ∧
    (agentProgramLocal (prodArgs P r ch k)).next (prodCursorOf P persistent r ch.val .afterFirst) σ = .finish := by
  obtain ⟨cut, hp, hcode, hnext⟩ := prod_cut1_first_prepare P persistent r ch k (σ.view (prod P r ch k)) hg
  have hent := prod_enter_afterFirst r ch.val (chunk_cases ch) (σ.view (prod P r ch k))
  have hret : (prodAfterFirstCursor r ch.val).returned.isNone = Bool.false := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl
    · rw [h1]; fin_cases r <;> rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((prodCursorOf P persistent r ch.val .afterFirst).prepare (prodArgs P r ch k) (σ.view (prod P r ch k))).bind
      (fun c => (if (prodAfterFirstCursor r ch.val).returned.isNone then some σ
                 else ((prodAfterFirstCursor r ch.val).enter (σ.view (prod P r ch k))).map (σ.setView (prod P r ch k))).bind
        fun st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).run st) = _
    rw [hp, hret, hent]; simp [hcode, prodEntered]
  · change (match (prodCursorOf P persistent r ch.val .afterFirst).prepare (prodArgs P r ch k) (σ.view (prod P r ch k)),
        (if (prodAfterFirstCursor r ch.val).returned.isNone then some σ
         else ((prodAfterFirstCursor r ch.val).enter (σ.view (prod P r ch k))).map (σ.setView (prod P r ch k))) with
      | some c, some st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hp, hret, hent]; simp [hcode, prodEntered]
  · change (match (prodCursorOf P persistent r ch.val .afterFirst).prepare (prodArgs P r ch k) (σ.view (prod P r ch k)),
        (if (prodAfterFirstCursor r ch.val).returned.isNone then some σ
         else ((prodAfterFirstCursor r ch.val).enter (σ.view (prod P r ch k))).map (σ.setView (prod P r ch k))) with
      | some c, some st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hp, hret, hent]; simp [hcode, prodEntered]
  · change (match ((prodCursorOf P persistent r ch.val .afterFirst).prepare (prodArgs P r ch k) (σ.view (prod P r ch k))).bind (·.next) with
      | none => Next.finish
      | some (group, rest) =>
        Next.emitGroup (group.head.emission (prod P r ch k)) (group.tail.map (SiteEvent.emission (prod P r ch k)))
          (rest.resume group)) = _
    rw [hp, Option.bind_some, hnext]

private theorem prod_seg_afterLast_eq (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : ProdGuard ch.val (σ.view (prod P r ch k))) :
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .afterLast)).run σ =
      (Segment.ofStmts (prod P r ch k) prodCut1LastCode).run (prodEntered P r ch k 1 σ) ∧
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .afterLast)).reads σ =
      (Segment.ofStmts (prod P r ch k) prodCut1LastCode).reads (prodEntered P r ch k 1 σ) ∧
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .afterLast)).writes σ =
      (Segment.ofStmts (prod P r ch k) prodCut1LastCode).writes (prodEntered P r ch k 1 σ) ∧
    (agentProgramLocal (prodArgs P r ch k)).next (prodCursorOf P persistent r ch.val .afterLast) σ =
      .emitGroup ((gProdBarrier r ch.val).head.emission (prod P r ch k)) []
        (prodAfterBarrierCursor.resume (gProdBarrier r ch.val)) := by
  obtain ⟨cut, hp, hcode, hnext⟩ := prod_cut1_last_prepare P persistent r ch k (σ.view (prod P r ch k)) hg
  have hent := prod_enter_afterLast r ch.val (chunk_cases ch) (σ.view (prod P r ch k))
  have hret : (prodAfterLastCursor r ch.val).returned.isNone = Bool.false := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl
    · rw [h1]; fin_cases r <;> rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((prodCursorOf P persistent r ch.val .afterLast).prepare (prodArgs P r ch k) (σ.view (prod P r ch k))).bind
      (fun c => (if (prodAfterLastCursor r ch.val).returned.isNone then some σ
                 else ((prodAfterLastCursor r ch.val).enter (σ.view (prod P r ch k))).map (σ.setView (prod P r ch k))).bind
        fun st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).run st) = _
    rw [hp, hret, hent]; simp [hcode, prodEntered]
  · change (match (prodCursorOf P persistent r ch.val .afterLast).prepare (prodArgs P r ch k) (σ.view (prod P r ch k)),
        (if (prodAfterLastCursor r ch.val).returned.isNone then some σ
         else ((prodAfterLastCursor r ch.val).enter (σ.view (prod P r ch k))).map (σ.setView (prod P r ch k))) with
      | some c, some st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hp, hret, hent]; simp [hcode, prodEntered]
  · change (match (prodCursorOf P persistent r ch.val .afterLast).prepare (prodArgs P r ch k) (σ.view (prod P r ch k)),
        (if (prodAfterLastCursor r ch.val).returned.isNone then some σ
         else ((prodAfterLastCursor r ch.val).enter (σ.view (prod P r ch k))).map (σ.setView (prod P r ch k))) with
      | some c, some st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hp, hret, hent]; simp [hcode, prodEntered]
  · change (match ((prodCursorOf P persistent r ch.val .afterLast).prepare (prodArgs P r ch k) (σ.view (prod P r ch k))).bind (·.next) with
      | none => Next.finish
      | some (group, rest) =>
        Next.emitGroup (group.head.emission (prod P r ch k)) (group.tail.map (SiteEvent.emission (prod P r ch k)))
          (rest.resume group)) = _
    rw [hp, Option.bind_some, hnext]; rfl

private theorem prod_seg_reset_eq (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : ProdGuard ch.val (σ.view (prod P r ch k))) :
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .reset)).run σ =
      (Segment.ofStmts (prod P r ch k) prodResetStmts).run σ ∧
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .reset)).reads σ =
      (Segment.ofStmts (prod P r ch k) prodResetStmts).reads σ ∧
    ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val .reset)).writes σ =
      (Segment.ofStmts (prod P r ch k) prodResetStmts).writes σ ∧
    (agentProgramLocal (prodArgs P r ch k)).next (prodCursorOf P persistent r ch.val .reset) σ = .finish := by
  obtain ⟨cut, hp, hcode, hnext⟩ := prod_cut2_reset_prepare P persistent r ch k (σ.view (prod P r ch k)) hg
  have hret : (prodResetCursor r ch.val).returned = none := by
    rcases chunk_cases ch with h0 | h1
    · rw [h0]; fin_cases r <;> rfl
    · rw [h1]; fin_cases r <;> rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · change ((prodCursorOf P persistent r ch.val .reset).prepare (prodArgs P r ch k) (σ.view (prod P r ch k))).bind
      (fun c => (if (prodResetCursor r ch.val).returned.isNone then some σ else none).bind
        fun st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).run st) = _
    rw [hp, hret]; simp [hcode]
  · change (match (prodCursorOf P persistent r ch.val .reset).prepare (prodArgs P r ch k) (σ.view (prod P r ch k)),
        (if (prodResetCursor r ch.val).returned.isNone then some σ else none) with
      | some c, some st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).reads st
      | _, _ => ∅) = _
    rw [hp, hret]; simp [hcode]
  · change (match (prodCursorOf P persistent r ch.val .reset).prepare (prodArgs P r ch k) (σ.view (prod P r ch k)),
        (if (prodResetCursor r ch.val).returned.isNone then some σ else none) with
      | some c, some st => (Segment.ofStmts (prod P r ch k) c.evaluated.code).writes st
      | _, _ => ∅) = _
    rw [hp, hret]; simp [hcode]
  · change (match ((prodCursorOf P persistent r ch.val .reset).prepare (prodArgs P r ch k) (σ.view (prod P r ch k))).bind (·.next) with
      | none => Next.finish
      | some (group, rest) =>
        Next.emitGroup (group.head.emission (prod P r ch k)) (group.tail.map (SiteEvent.emission (prod P r ch k)))
          (rest.resume group)) = _
    rw [hp, Option.bind_some, hnext]

private def mapProdNext (pc : ProdPC) : Next Cursor → Next ProdPC
  | .finish => .finish
  | .emitGroup h t _ =>
    match pc with
    | .counter => .emitGroup h t (fun vs => match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)
    | .afterLast => .emitGroup h t (fun _ => .reset)
    | .afterFirst | .reset => .finish

open Classical in
/-- Guarded `agentProgramLocal`-backed producer program for `(P, twoChunks, persistent, r, ch, k)`. -/
def prodProgram (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) : AgentProgram ProdPC where
  segment pc :=
    let base := (agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)
    { agent := prod P r ch k
      run := fun σ => if ProdPcGuard P ch.val pc (σ.view (prod P r ch k)) then base.run σ else none
      reads := fun σ => if ProdPcGuard P ch.val pc (σ.view (prod P r ch k)) then base.reads σ else ∅
      writes := fun σ => if ProdPcGuard P ch.val pc (σ.view (prod P r ch k)) then base.writes σ else ∅ }
  next pc σ :=
    if ProdPcGuard P ch.val pc (σ.view (prod P r ch k)) then
      mapProdNext pc ((agentProgramLocal (prodArgs P r ch k)).next (prodCursorOf P persistent r ch.val pc) σ)
    else .finish

theorem prodProgram_next_of_guard (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (pc : ProdPC) (σ : DistState)
    (hg : ProdPcGuard P ch.val pc (σ.view (prod P r ch k))) :
    (prodProgram P persistent r ch k).next pc σ =
      match pc with
      | .counter => .emitGroup ((gProdCounter r ch.val).head.emission (prod P r ch k)) []
          (fun vs => match vs with | [some (.of .nat 1)] => .afterLast | _ => .afterFirst)
      | .afterFirst => .finish
      | .afterLast => .emitGroup ((gProdBarrier r ch.val).head.emission (prod P r ch k)) [] (fun _ => .reset)
      | .reset => .finish := by
  cases pc with
  | counter =>
    have h := prod_seg_counter_eq P persistent r ch k σ hg
    simp only [prodProgram, hg, ↓reduceIte, h.2.2.2, mapProdNext]
  | afterFirst =>
    have h := prod_seg_afterFirst_eq P persistent r ch k σ hg
    simp only [prodProgram, hg, ↓reduceIte, h.2.2.2, mapProdNext]
  | afterLast =>
    have h := prod_seg_afterLast_eq P persistent r ch k σ hg
    simp only [prodProgram, hg, ↓reduceIte, h.2.2.2, mapProdNext]
  | reset =>
    have h := prod_seg_reset_eq P persistent r ch k σ hg
    simp only [prodProgram, hg, ↓reduceIte, h.2.2.2, mapProdNext]

theorem prodProgram_nextLocal (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    (prodProgram P persistent r ch k).NextLocal := by
  intro pc σ τ _ hloc
  have hiff := prodPcGuard_of_sameLocal (a := prod P r ch k) (P := P) (ch := ch.val) (pc := pc) hloc
  by_cases hg : ProdPcGuard P ch.val pc (σ.view (prod P r ch k))
  · have hg2 := hiff.mp hg
    rw [prodProgram_next_of_guard P persistent r ch k pc σ hg,
        prodProgram_next_of_guard P persistent r ch k pc τ hg2]
    cases pc <;> rfl
  · have hg2 : ¬ ProdPcGuard P ch.val pc (τ.view (prod P r ch k)) := fun h => hg (hiff.mpr h)
    simp [prodProgram, hg, hg2]

private theorem entered_pure_footprintSound (P : Nat) {twoChunks : Bool} (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (v : Int) (code : List Stmt)
    (hcode : code = prodCut1FirstCode ∨ code = prodCut1LastCode) :
    ({ agent := prod P r ch k
       run := fun σ => (Segment.ofStmts (prod P r ch k) code).run (prodEntered P r ch k v σ)
       reads := fun σ => (Segment.ofStmts (prod P r ch k) code).reads (prodEntered P r ch k v σ)
       writes := fun σ => (Segment.ofStmts (prod P r ch k) code).writes (prodEntered P r ch k v σ) } : Segment).FootprintSound := by
  have hseg := Segment.ofStmts_footprintSound_of_cta
    (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl code
  have hfoot : ∀ b, stmtsFoot code b = (∅, ∅) := stmtsFoot_of_pureAssign code (prodCut1_allPure code hcode)
  constructor
  · intro σ σ' hrun q hq
    exact (hseg.frame (prodEntered P r ch k v σ) σ' hrun q hq).trans ((prodEntered_props P r ch k σ v).1 q)
  · intro σ σ' hrun
    constructor
    · rw [Segment.ofStmts_run_view] at hrun
      obtain ⟨b', hb', rfl⟩ := Option.map_eq_some_iff.mp hrun
      have hv0 : (prodEntered P r ch k v σ).view (prod P r ch k) =
          (σ.view (prod P r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v) :=
        DistState.view_setView (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ _ rfl rfl rfl
      have hpres := stepStmts_pureAssign_preserves (prodCut1_allPure code hcode) hb'
      rw [hv0] at hpres
      have hwA : (Segment.ofStmts (prod P r ch k) code).writes (prodEntered P r ch k v σ) = ∅ := by
        ext q; simp [Segment.ofStmts, hfoot]
      have hcell1 : ∀ q, ((prodEntered P r ch k v σ).setView (prod P r ch k) b').cell q =
          (prodEntered P r ch k v σ).cell q :=
        fun q => hseg.frame (prodEntered P r ch k v σ) _ (by rw [Segment.ofStmts_run_view, hb']; rfl) q
          (by rw [hwA]; exact Set.notMem_empty q)
      have hcell2 : ∀ q, (σ.setView (prod P r ch k) b').cell q = σ.cell q := by
        have hstep2 : stepStmts (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)
            (σ.view (prod P r ch k)) = some b' := by
          rw [stepStmts]
          have hs0 : stepStmt (.assign .int [] "__triton_dist_site0_result" (.constInt v)) (σ.view (prod P r ch k)) =
              some ((σ.view (prod P r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar v)) := by
            simp [stepStmt, evalOp]
          rw [hs0]; dsimp only; rw [← hv0]; exact hb'
        have hseg2 := Segment.ofStmts_footprintSound_of_cta
          (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl
          (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)
        have hrun2 : (Segment.ofStmts (prod P r ch k)
            (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)).run σ =
            some (σ.setView (prod P r ch k) b') := by
          rw [Segment.ofStmts_run_view, hstep2]; rfl
        have hw2 : (Segment.ofStmts (prod P r ch k)
            (.assign .int [] "__triton_dist_site0_result" (.constInt v) :: code)).writes σ = ∅ := by
          ext q; simp [Segment.ofStmts, stmtsFoot, stmtFoot, opReads, stepStmt, evalOp, Foot.seq, hfoot]
        exact fun q => hseg2.frame σ _ hrun2 q (by rw [hw2]; exact Set.notMem_empty q)
      exact ⟨b', setView_prodEntered_eq P r ch k σ v b' hpres.2.1 hpres.2.2.1 hpres.2.2.2 hcell1 hcell2⟩
    · intro b hb1 hb2
      have hne : b ≠ prod P r ch k := fun heq => hb1 (by subst heq; simp [prod, Agent.within])
      exact sameLocal_trans ((prodEntered_props P r ch k σ v).2.1 b hne)
        ((hseg.confined (prodEntered P r ch k v σ) σ' hrun).2 b hb1 hb2)
  · intro σ₁ σ₂ hag hloc
    have hag' : DistState.AgreesOn ((Segment.ofStmts (prod P r ch k) code).reads (prodEntered P r ch k v σ₁))
        (prodEntered P r ch k v σ₁) (prodEntered P r ch k v σ₂) := fun q hq => by
      rw [(prodEntered_props P r ch k σ₁ v).1 q, (prodEntered_props P r ch k σ₂ v).1 q]
      exact hag q hq
    exact hseg.reads_determine (prodEntered P r ch k v σ₁) (prodEntered P r ch k v σ₂) hag'
      (prodEntered_sameLocal_congr P r ch k v hloc)

open Classical in
private theorem guarded_footprintSound (a : Agent) (Q : DistState → Prop)
    (hQ : ∀ σ₁ σ₂, DistState.SameLocal a σ₁ σ₂ → (Q σ₁ ↔ Q σ₂))
    (base : Segment) (hagent : base.agent = a) (hfs : base.FootprintSound) :
    ({ agent := a
       run := fun σ => if Q σ then base.run σ else none
       reads := fun σ => if Q σ then base.reads σ else ∅
       writes := fun σ => if Q σ then base.writes σ else ∅ } : Segment).FootprintSound := by
  constructor
  · intro σ σ' hrun q hq
    by_cases hp : Q σ
    · simp only [hp, ↓reduceIte] at hrun hq; exact hfs.frame σ σ' hrun q hq
    · simp [hp] at hrun
  · intro σ σ' hrun
    by_cases hp : Q σ
    · simp only [hp, ↓reduceIte] at hrun; simpa [hagent] using hfs.confined σ σ' hrun
    · simp [hp] at hrun
  · intro σ₁ σ₂ hag hloc
    have hiff := hQ σ₁ σ₂ hloc
    by_cases hp : Q σ₁
    · have hp2 := hiff.mp hp
      simp only [hp, hp2, ↓reduceIte] at hag ⊢
      have hloc' : DistState.SameLocal base.agent σ₁ σ₂ := by simpa [hagent] using hloc
      obtain ⟨hr, hw, hdet⟩ := hfs.reads_determine σ₁ σ₂ hag hloc'
      exact ⟨hr, hw, fun σ₁' hrun₁ => by
        obtain ⟨σ₂', hrun₂, hagW, hlocW⟩ := hdet σ₁' hrun₁
        exact ⟨σ₂', hrun₂, hagW, by simpa [hagent] using hlocW⟩⟩
    · have hp2 : ¬ Q σ₂ := fun h => hp (hiff.mpr h)
      refine ⟨by simp [hp, hp2], by simp [hp, hp2], fun σ₁' hrun₁ => by simp [hp] at hrun₁⟩

open Classical in
theorem prodProgram_footprintSound (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (pc : ProdPC) :
    ((prodProgram P persistent r ch k).segment pc).FootprintSound := by
  have hP0 : ∀ σ₁ σ₂, DistState.SameLocal (prod P r ch k) σ₁ σ₂ →
      (ProdStartGuard P ch.val (σ₁.view (prod P r ch k)) ↔ ProdStartGuard P ch.val (σ₂.view (prod P r ch k))) :=
    fun _ _ hl => prodStartGuard_of_sameLocal hl
  have hP1 : ∀ σ₁ σ₂, DistState.SameLocal (prod P r ch k) σ₁ σ₂ →
      (ProdGuard ch.val (σ₁.view (prod P r ch k)) ↔ ProdGuard ch.val (σ₂.view (prod P r ch k))) :=
    fun _ _ hl => prodGuard_of_sameLocal hl
  cases pc with
  | counter =>
    have heq : (prodProgram P persistent r ch k).segment .counter =
        { agent := prod P r ch k
          run := fun σ => if ProdStartGuard P ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).run σ else none
          reads := fun σ => if ProdStartGuard P ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).reads σ else ∅
          writes := fun σ => if ProdStartGuard P ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).writes σ else ∅ } := by
      simp only [prodProgram, ProdPcGuard]
      congr 1 <;> (funext σ; by_cases hg : ProdStartGuard P ch.val (σ.view (prod P r ch k)) <;>
        simp [hg, prod_seg_counter_eq P persistent r ch k σ])
    rw [heq]
    exact guarded_footprintSound (prod P r ch k) (fun σ => ProdStartGuard P ch.val (σ.view (prod P r ch k))) hP0
      (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)) rfl
      (Segment.ofStmts_footprintSound_of_cta (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl _)
  | afterFirst =>
    have heq : (prodProgram P persistent r ch k).segment .afterFirst =
        { agent := prod P r ch k
          run := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).run (prodEntered P r ch k 0 σ) else none
          reads := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).reads (prodEntered P r ch k 0 σ) else ∅
          writes := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).writes (prodEntered P r ch k 0 σ) else ∅ } := by
      simp only [prodProgram, ProdPcGuard]
      congr 1 <;> (funext σ; by_cases hg : ProdGuard ch.val (σ.view (prod P r ch k)) <;>
        simp [hg, prod_seg_afterFirst_eq P persistent r ch k σ])
    rw [heq]
    exact guarded_footprintSound (prod P r ch k) (fun σ => ProdGuard ch.val (σ.view (prod P r ch k))) hP1 _ rfl
      (entered_pure_footprintSound P r ch k 0 prodCut1FirstCode (.inl rfl))
  | afterLast =>
    have heq : (prodProgram P persistent r ch k).segment .afterLast =
        { agent := prod P r ch k
          run := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodCut1LastCode).run (prodEntered P r ch k 1 σ) else none
          reads := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodCut1LastCode).reads (prodEntered P r ch k 1 σ) else ∅
          writes := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodCut1LastCode).writes (prodEntered P r ch k 1 σ) else ∅ } := by
      simp only [prodProgram, ProdPcGuard]
      congr 1 <;> (funext σ; by_cases hg : ProdGuard ch.val (σ.view (prod P r ch k)) <;>
        simp [hg, prod_seg_afterLast_eq P persistent r ch k σ])
    rw [heq]
    exact guarded_footprintSound (prod P r ch k) (fun σ => ProdGuard ch.val (σ.view (prod P r ch k))) hP1 _ rfl
      (entered_pure_footprintSound P r ch k 1 prodCut1LastCode (.inr rfl))
  | reset =>
    have heq : (prodProgram P persistent r ch k).segment .reset =
        { agent := prod P r ch k
          run := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodResetStmts).run σ else none
          reads := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodResetStmts).reads σ else ∅
          writes := fun σ => if ProdGuard ch.val (σ.view (prod P r ch k)) then
            (Segment.ofStmts (prod P r ch k) prodResetStmts).writes σ else ∅ } := by
      simp only [prodProgram, ProdPcGuard]
      congr 1 <;> (funext σ; by_cases hg : ProdGuard ch.val (σ.view (prod P r ch k)) <;>
        simp [hg, prod_seg_reset_eq P persistent r ch k σ])
    rw [heq]
    exact guarded_footprintSound (prod P r ch k) (fun σ => ProdGuard ch.val (σ.view (prod P r ch k))) hP1
      (Segment.ofStmts (prod P r ch k) prodResetStmts) rfl
      (Segment.ofStmts_footprintSound_of_cta (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl _)

/-! ### Section 2: Unified parametric `P`-CTA launch and unconditional 7-field `SoundLaunch` -/

private theorem emptySegment_footprintSound (a : Agent) :
    ({ agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ } : Segment).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · intro _ _ h; cases h
  · intro _ _ h; cases h
  · intro _ _ _ _; exact ⟨rfl, rfl, fun _ h => by cases h⟩

/-- Lift a `ProdPC` program to `UnifiedScaledPC twoChunks` (`Sum.inl`). -/
def liftProd {twoChunks : Bool} (p : AgentProgram ProdPC) (a : Agent) :
    AgentProgram (UnifiedScaledPC twoChunks) where
  segment
    | .inl pc => p.segment pc
    | .inr _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next
    | .inl pc, σ => match p.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inl (k vs))
    | .inr _, _ => .finish

/-- Lift a `ScaledPC twoChunks` consumer program to `UnifiedScaledPC twoChunks` (`Sum.inr`). -/
def liftCons {twoChunks : Bool} (q : AgentProgram (ScaledPC twoChunks)) (a : Agent) :
    AgentProgram (UnifiedScaledPC twoChunks) where
  segment
    | .inr pc => q.segment pc
    | .inl _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next
    | .inr pc, σ => match q.next pc σ with
      | .finish => .finish
      | .emitGroup h t k => .emitGroup h t (fun vs => .inr (k vs))
    | .inl _, _ => .finish

def idleUnifiedScaled {twoChunks : Bool} (a : Agent) : AgentProgram (UnifiedScaledPC twoChunks) where
  segment _ := { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next _ _ := .finish

private theorem liftProd_nextLocal {twoChunks : Bool} {p : AgentProgram ProdPC} {a : Agent}
    (hp : p.NextLocal) : (liftProd (twoChunks := twoChunks) p a).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | inl pc => simp [liftProd, hp pc σ τ hag hloc]
  | inr _ => rfl

private theorem liftCons_nextLocal {twoChunks : Bool} {q : AgentProgram (ScaledPC twoChunks)} {a : Agent}
    (hq : q.NextLocal) : (liftCons q a).NextLocal := by
  intro pc σ τ hag hloc
  cases pc with
  | inl _ => rfl
  | inr pc => simp [liftCons, hq pc σ τ hag hloc]

private theorem liftProd_footprintSound {twoChunks : Bool} {p : AgentProgram ProdPC} {a : Agent}
    (hp : ∀ pc, (p.segment pc).FootprintSound) (pc : UnifiedScaledPC twoChunks) :
    ((liftProd p a).segment pc).FootprintSound := by
  cases pc with
  | inl pc => exact hp pc
  | inr _ => exact emptySegment_footprintSound a

private theorem liftCons_footprintSound {twoChunks : Bool} {q : AgentProgram (ScaledPC twoChunks)} {a : Agent}
    (hq : ∀ pc, (q.segment pc).FootprintSound) (pc : UnifiedScaledPC twoChunks) :
    ((liftCons q a).segment pc).FootprintSound := by
  cases pc with
  | inl _ => exact emptySegment_footprintSound a
  | inr pc => exact hq pc

/-- Decode a producer thread coordinate `[pid]` back to `(ch, k)` when `P ≤ pid < P + 2 * chunkCount twoChunks`. -/
def decodeProdPid (P : Nat) (twoChunks : Bool) (pid : Nat) :
    Option (Fin (chunkCount twoChunks) × Fin 2) :=
  if hlo : P ≤ pid then
    let d := pid - P
    if hhi : d < 2 * chunkCount twoChunks then
      some (⟨d / 2, by omega⟩, ⟨d % 2, by omega⟩)
    else none
  else none

theorem decodeProdPid_spec (P : Nat) (twoChunks : Bool)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    decodeProdPid P twoChunks (P + 2 * ch.val + k.val) = some (ch, k) := by
  have hch := ch.isLt; have hk := k.isLt
  unfold decodeProdPid
  rw [dif_pos (by omega), dif_pos (by omega)]
  congr 1; ext <;> dsimp only <;> omega

theorem decodeProdPid_eq_some_iff (P : Nat) (twoChunks : Bool) (pid : Nat)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    decodeProdPid P twoChunks pid = some (ch, k) ↔ pid = P + 2 * ch.val + k.val := by
  constructor
  · intro h
    unfold decodeProdPid at h
    split at h
    · dsimp only at h
      split at h
      · simp only [Option.some.injEq, Prod.mk.injEq, Fin.ext_iff] at h
        omega
      · cases h
    · cases h
  · rintro rfl; exact decodeProdPid_spec P twoChunks ch k

/-- **Unified parametric `P`-CTA compiled producer + consumer `Dist.Launch`**
for arbitrary `P ≥ 1` (`NUM_COMM_SM = P`) and `N_CHUNKS ∈ {1, 2}` (`twoChunks : Bool`),
combining `2 × chunkCount twoChunks × 2` compiled producer agents (`prodWithTileBody P persistent`)
with `2 × P` compiled consumer CTAs (`ScaledConsumer.scaledLaunch P hP twoChunks w`)
on the single cooperative grid barrier `gridBar r`. -/
def unifiedScaledLaunch (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) : Launch (UnifiedScaledPC twoChunks) where
  start a :=
    match a with
    | .thread ⟨r, [pid]⟩ 0 0 =>
      if hr : r < 2 then
        match decodeProdPid P twoChunks pid with
        | some _ => some (.inl .counter)
        | none => none
      else none
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then if hp : p < P then some (.inr .start) else none else none
    | _ => none
  program a :=
    match a with
    | .thread ⟨r, [pid]⟩ 0 0 =>
      if hr : r < 2 then
        match decodeProdPid P twoChunks pid with
        | some (ch, k) => liftProd (prodProgram P persistent ⟨r, hr⟩ ch k) (prod P ⟨r, hr⟩ ch k)
        | none => idleUnifiedScaled a
      else idleUnifiedScaled a
    | .cta ⟨r, [p]⟩ =>
      if hr : r < 2 then
        if hp : p < P then
          liftCons ((scaledLaunch P hP twoChunks w).program (cta ⟨r, hr⟩ ⟨p, hp⟩)) (cta ⟨r, hr⟩ ⟨p, hp⟩)
        else idleUnifiedScaled a
      else idleUnifiedScaled a
    | _ => idleUnifiedScaled a
  symm := RepairedSourceConsumer.isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    match c with
    | .rendezvous 0 => some (gridRoster P 0)
    | .rendezvous 2 => some (gridRoster P 1)
    | _ => none
  cells := w

theorem prod_ne_cta {P : Nat} {twoChunks : Bool} (r : Fin 2) (ch : Fin (chunkCount twoChunks))
    (k : Fin 2) (r' : Fin 2) (p : Fin P) :
    prod P r ch k ≠ cta r' p := by
  simp [prod, cta]

theorem prod_inj {P : Nat} {twoChunks : Bool} {r₁ r₂ : Fin 2}
    {ch₁ ch₂ : Fin (chunkCount twoChunks)} {k₁ k₂ : Fin 2}
    (h : prod P r₁ ch₁ k₁ = prod P r₂ ch₂ k₂) :
    r₁ = r₂ ∧ ch₁ = ch₂ ∧ k₁ = k₂ := by
  unfold prod at h
  injection h with hc
  have hr : r₁.val = r₂.val := congrArg Cta.rank hc
  have hpid : P + 2 * ch₁.val + k₁.val = P + 2 * ch₂.val + k₂.val :=
    (List.cons.inj (congrArg Cta.pid hc)).1
  have hk1 := k₁.isLt; have hk2 := k₂.isLt
  exact ⟨Fin.ext hr, Fin.ext (by omega), Fin.ext (by omega)⟩

theorem unifiedScaledLaunch_start_prod (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    (unifiedScaledLaunch P hP twoChunks persistent w).start (prod P r ch k) = some (.inl .counter) := by
  unfold unifiedScaledLaunch prod; dsimp only
  rw [dif_pos r.isLt, decodeProdPid_spec]

theorem unifiedScaledLaunch_start_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (r : Fin 2) (p : Fin P) :
    (unifiedScaledLaunch P hP twoChunks persistent w).start (cta r p) = some (.inr .start) := by
  unfold unifiedScaledLaunch cta; dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem unifiedScaledLaunch_program_prod (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) :
    (unifiedScaledLaunch P hP twoChunks persistent w).program (prod P r ch k) =
      liftProd (prodProgram P persistent r ch k) (prod P r ch k) := by
  unfold unifiedScaledLaunch prod; dsimp only
  rw [dif_pos r.isLt, decodeProdPid_spec]

theorem unifiedScaledLaunch_program_cta (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (r : Fin 2) (p : Fin P) :
    (unifiedScaledLaunch P hP twoChunks persistent w).program (cta r p) =
      liftCons ((scaledLaunch P hP twoChunks w).program (cta r p)) (cta r p) := by
  unfold unifiedScaledLaunch cta; dsimp only
  rw [dif_pos r.isLt, dif_pos p.isLt]

theorem unifiedScaledLaunch_start_iff (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (a : Agent) :
    ((unifiedScaledLaunch P hP twoChunks persistent w).start a).isSome ↔
      (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
      (∃ (r : Fin 2) (p : Fin P), a = cta r p) := by
  constructor
  · intro h
    cases a with
    | thread c w' t =>
      rcases c with ⟨r, pids⟩
      match pids, w', t with
      | [pid], 0, 0 =>
        unfold unifiedScaledLaunch at h; dsimp only at h
        split at h
        · rename_i hr
          cases hd : decodeProdPid P twoChunks pid with
          | none => rw [hd] at h; cases h
          | some chk =>
            rcases chk with ⟨ch, k⟩
            have hpid := (decodeProdPid_eq_some_iff P twoChunks pid ch k).mp hd
            exact Or.inl ⟨⟨r, hr⟩, ch, k, by simp [prod, hpid]⟩
        · cases h
      | [], _, _ | _ :: _ :: _, _, _ | [_], _ + 1, _ | [_], 0, _ + 1 =>
        simp [unifiedScaledLaunch] at h
    | cta c =>
      rcases c with ⟨r, pids⟩
      match pids with
      | [p] =>
        unfold unifiedScaledLaunch at h; dsimp only at h
        split at h
        · rename_i hr
          split at h
          · rename_i hp; exact Or.inr ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩
          · cases h
        · cases h
      | [] | _ :: _ :: _ => simp [unifiedScaledLaunch] at h
    | rank _ | group _ _ => simp [unifiedScaledLaunch] at h
  · rintro (⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩)
    · rw [unifiedScaledLaunch_start_prod]; rfl
    · rw [unifiedScaledLaunch_start_cta]; rfl

theorem unifiedScaledLaunch_program_idle (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (a : Agent)
    (h : ¬ ((∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
            (∃ (r : Fin 2) (p : Fin P), a = cta r p))) :
    (unifiedScaledLaunch P hP twoChunks persistent w).program a = idleUnifiedScaled a := by
  cases a with
  | thread c w' t =>
    rcases c with ⟨r, pids⟩
    match pids, w', t with
    | [pid], 0, 0 =>
      unfold unifiedScaledLaunch; dsimp only
      by_cases hr : r < 2
      · rw [dif_pos hr]
        cases hd : decodeProdPid P twoChunks pid with
        | none => rfl
        | some chk =>
          rcases chk with ⟨ch, k⟩
          have hpid := (decodeProdPid_eq_some_iff P twoChunks pid ch k).mp hd
          exact False.elim (h (Or.inl ⟨⟨r, hr⟩, ch, k, by simp [prod, hpid]⟩))
      · rw [dif_neg hr]
    | [], _, _ | _ :: _ :: _, _, _ | [_], _ + 1, _ | [_], 0, _ + 1 => rfl
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [p] =>
      unfold unifiedScaledLaunch; dsimp only
      by_cases hr : r < 2
      · rw [dif_pos hr]
        by_cases hp : p < P
        · exact False.elim (h (Or.inr ⟨⟨r, hr⟩, ⟨p, hp⟩, rfl⟩))
        · rw [dif_neg hp]
      · rw [dif_neg hr]
    | [] | _ :: _ :: _ => rfl
  | rank _ | group _ _ => rfl

/-! #### Unconditional invariant for 7-field `SoundLaunch` (including M2 `RosterDiscipline`) -/

private def liftConsCursor {twoChunks : Bool} :
    Option (VeriTile.Dist.Cursor (ScaledPC twoChunks)) →
    Option (VeriTile.Dist.Cursor (UnifiedScaledPC twoChunks))
  | none => none
  | some (.ready pc) => some (.ready (.inr pc))
  | some (.waiting h t k) => some (.waiting h t (fun vs => .inr (k vs)))

private theorem fireGroup_singleton {Q : Type} {l : Launch Q} {a : Agent} {m final : Machine}
    {e : Emission} {vs} (fg : FireGroup l a m [e] final vs) :
    ∃ mem pending v, Fire l m e mem pending v ∧
      final = { mem := mem, history := m.history ++ [.issued a e], pending := pending } := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl⟩

private theorem fireGroup_transfer {P1 P2 : Type} {l1 : Launch P1} {l2 : Launch P2}
    (hsymm : l1.symm = l2.symm) (hinit : l1.initialCount = l2.initialCount) (hcells : l1.cells = l2.cells)
    {a : Agent} {s final : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l1 a s es final vs) : FireGroup l2 a s es final vs := by
  induction fg with
  | nil => exact .nil _
  | cons acc avail ord fire _ ih =>
    refine .cons (by rw [← hsymm]; exact acc) avail ord ?_ ih
    cases fire with
    | load a p m => exact .load a p m
    | store a p m v => rw [hcells]; exact .store a p m v
    | update a p m f => rw [hcells]; exact .update a p m f
    | fence a m => exact .fence a m
    | wait a c cmp n m old read en => exact .wait a c cmp n m old (by rw [← hinit]; exact read) en
    | bump a b old read => rw [hcells]; exact .bump a b old (fun h => by rw [← hinit]; exact read h)
    | discardAdd a p n m old read => rw [hcells]; exact .discardAdd a p n m old (by rw [← hinit]; exact read)
    | initiate a t sz => exact .initiate a t sz

private theorem trace_arrivals_append_one (tr : Trace) (e : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [e]) who c =
      Trace.arrivals tr who c + if e.1 = who ∧ e.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp only [Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil]
  by_cases h : e.1 = who ∧ e.2.bump?.map Bump.counter = some c <;> simp [h]

private theorem rosterDiscipline_append_one {Q : Type} {l : Launch Q} {tr : Trace} {e : Agent × Event}
    (hprev : RosterDiscipline l tr)
    (hnew : ∀ c, c.IsBarrier →
      (∀ b, e.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          e.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr e.1 c = 0 ∨
            ∃ m', (e.1, .wait c .ge (Trace.arrivals tr e.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, e.2 = .wait c cmp n m → l.roster c = some members →
        e.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr e.1 c ∧
          n = Trace.arrivals tr e.1 c * members.length) :
    RosterDiscipline l (tr ++ [e]) := by
  intro pre x post heq c hc
  cases post with
  | nil =>
    have hpre : tr = pre := List.append_inj_left' heq (by simp)
    have hsuf : [e] = [x] := List.append_inj_right' heq (by simp)
    have hxe : e = x := List.cons.inj hsuf |>.1
    subst hpre; subst hxe; exact hnew c hc
  | cons y ys =>
    have hpre : pre ++ x :: (y :: ys).dropLast = tr := by
      have hdl := congrArg List.dropLast heq
      simp only [List.dropLast_append_of_ne_nil (by simp : [e] ≠ []), List.dropLast_singleton,
        List.append_nil, List.dropLast_append_of_ne_nil (by simp : x :: y :: ys ≠ []),
        List.dropLast_cons_of_ne_nil (by simp : y :: ys ≠ [])] at hdl
      exact hdl.symm
    exact hprev pre x (y :: ys).dropLast hpre.symm c hc

private def ArrProp (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (tr : Trace) :
    ScaledPC twoChunks → Prop
  | .start => Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 0
  | .inChunk ch .localReduce =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val ∧
    (ch.val = 0 ∨ (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val) * P) (.atomic .gpu .acquire)) ∈ tr)
  | .inChunk ch .preWait =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 1
  | .inChunk ch .afterPre | .inChunk ch .poll0 | .inChunk ch .poll1 | .inChunk ch .postArrive =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 1 ∧
    (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val + 1) * P) (.atomic .gpu .acquire)) ∈ tr
  | .inChunk ch .postWait =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 2
  | .inChunk ch .allreduce =>
    Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r) = 2 * ch.val + 2 ∧
    (cta r p, .wait (RepairedSourceConsumer.gridBar r) .ge ((2 * ch.val + 2) * P) (.atomic .gpu .acquire)) ∈ tr

private theorem arrProp_append_left {P : Nat} {twoChunks : Bool} {r : Fin 2} {p : Fin P}
    {tr : Trace} {x : Agent × Event} {pc : ScaledPC twoChunks}
    (harr : Trace.arrivals (tr ++ [x]) (cta r p) (RepairedSourceConsumer.gridBar r) =
            Trace.arrivals tr (cta r p) (RepairedSourceConsumer.gridBar r))
    (hp : ArrProp P twoChunks r p tr pc) :
    ArrProp P twoChunks r p (tr ++ [x]) pc := by
  cases pc with
  | start => simpa [ArrProp, harr] using hp
  | inChunk ch st =>
    cases st with
    | localReduce => exact ⟨by simpa [harr] using hp.1, hp.2.imp id (fun h => List.mem_append_left _ h)⟩
    | preWait | postWait => simpa [ArrProp, harr] using hp
    | afterPre | poll0 | poll1 | postArrive | allreduce =>
      exact ⟨by simpa [harr] using hp.1, List.mem_append_left _ hp.2⟩

private def UncondInv (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool) (w : CellWrites)
    (s : Config (UnifiedScaledPC twoChunks)) : Prop :=
  (∀ x ∈ s.history,
    (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
      x.program? = some (prod P r ch k) ∧ x.owner = prod P r ch k) ∨
    (∃ (r : Fin 2) (p : Fin P), x.program? = some (cta r p) ∧ x.owner = cta r p)) ∧
  (∀ a, (s.pc a).isSome →
    (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
    (∃ (r : Fin 2) (p : Fin P), a = cta r p)) ∧
  (∀ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2),
    match s.pc (prod P r ch k) with
    | none => True
    | some (.ready (.inl _)) => True
    | some (.ready (.inr _)) => False
    | some (.waiting h t fn) =>
      t = [] ∧ h.actor = prod P r ch k ∧
      (h = (gProdCounter r ch.val).head.emission (prod P r ch k) ∨
       h = (gProdBarrier r ch.val).head.emission (prod P r ch k)) ∧
      (∀ vs, ∃ ppc, fn vs = .inl ppc)) ∧
  (∀ (r : Fin 2) (p : Fin P),
    match s.pc (cta r p) with
    | none => True
    | some (.ready (.inl _)) => False
    | some (.ready (.inr pc)) => activePC p pc = Bool.true ∧ ArrProp P twoChunks r p s.trace pc
    | some (.waiting h t fn) =>
      t = [] ∧ h.actor = cta r p ∧
      ∃ pc g, activePC p pc = Bool.true ∧
        fixedGroup P twoChunks r p pc = some g ∧
        h = g.head.emission (cta r p) ∧
        (∀ vs, fn vs = .inr (fixedCont p pc)) ∧
        ArrProp P twoChunks r p s.trace pc) ∧
  s.pending = [] ∧
  RosterDiscipline (unifiedScaledLaunch P hP twoChunks persistent w) s.trace

private theorem uncondInv_init (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (init : DistState) :
    UncondInv P hP twoChunks persistent w
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) := by
  refine ⟨by simp [Launch.initial], fun a ha => ?_, fun r ch k => ?_, fun r p => ?_, rfl, ?_⟩
  · have hsome : ((unifiedScaledLaunch P hP twoChunks persistent w).start a).isSome := by
      simp only [Launch.initial] at ha
      cases hs : (unifiedScaledLaunch P hP twoChunks persistent w).start a <;> simp [hs] at ha ⊢
    exact (unifiedScaledLaunch_start_iff P hP twoChunks persistent w a).mp hsome
  · simp [Launch.initial, unifiedScaledLaunch_start_prod]
  · simp [Launch.initial, unifiedScaledLaunch_start_cta, activePC, ArrProp, Trace.arrivals, Machine.trace]
  · intro pre x post h; cases pre <;> simp [Launch.initial, Machine.trace] at h

private theorem gridRoster_gridBar_uni (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) (r : Fin 2) :
    (unifiedScaledLaunch P hP twoChunks persistent w).roster (RepairedSourceConsumer.gridBar r) =
      some (gridRoster P r) := by
  fin_cases r <;> rfl

set_option maxHeartbeats 800000 in
private theorem uncondInv_step (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) {s u : Config (UnifiedScaledPC twoChunks)} {chC : Choice}
    (hi : UncondInv P hP twoChunks persistent w s)
    (st : step (unifiedScaledLaunch P hP twoChunks persistent w) s chC u) :
    UncondInv P hP twoChunks persistent w u := by
  rcases hi with ⟨hhist, hdom, hprod, hcons, hpend, hrost⟩
  cases st with
  | @deliver _ _ _ _ _ outstanding => simp [hpend] at outstanding
  | @segment a pc seg mem atPC hcode _ _ success =>
    subst hcode
    have htr : (Machine.mk mem
        (s.history ++ [.segment a
          ((((unifiedScaledLaunch P hP twoChunks persistent w).program a).segment pc).reads s.mem)
          ((((unifiedScaledLaunch P hP twoChunks persistent w).program a).segment pc).writes s.mem)])
        s.pending).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · have hcur := hprod r ch k; rw [atPC] at hcur
      cases pc with
      | inr _ => exact False.elim hcur
      | inl ppc =>
        rw [unifiedScaledLaunch_program_prod] at success
        have hg : ProdPcGuard P ch.val ppc (s.mem.view (prod P r ch k)) := by
          by_contra hnot; simp [liftProd, prodProgram, hnot] at success
        have hnx := prodProgram_next_of_guard P persistent r ch k ppc s.mem hg
        refine ⟨?_, ?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
        · intro x hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hhist x hx
          · rw [List.mem_singleton] at hx; subst hx; exact Or.inl ⟨r, ch, k, rfl, rfl⟩
        · intro b hb
          by_cases hba : b = prod P r ch k
          · exact Or.inl ⟨r, ch, k, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
        · intro r' ch' k'
          by_cases heq : prod P r' ch' k' = prod P r ch k
          · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq
            simp only [Function.update_self, unifiedScaledLaunch_program_prod, liftProd, hnx]
            cases ppc with
            | counter => exact ⟨rfl, rfl, Or.inl rfl, fun vs => ⟨_, rfl⟩⟩
            | afterFirst => trivial
            | afterLast => exact ⟨rfl, rfl, Or.inr rfl, fun vs => ⟨_, rfl⟩⟩
            | reset => trivial
          · simp only [Function.update_of_ne heq]; exact hprod r' ch' k'
        · intro r' p'
          simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p')), htr]
          exact hcons r' p'
    · have hcur := hcons r p; rw [atPC] at hcur
      cases pc with
      | inl _ => exact False.elim hcur
      | inr cpc =>
        rw [unifiedScaledLaunch_program_cta] at success
        obtain ⟨hact, hg, _, _, _⟩ := scaled_segment_preserves_guard (hP := hP) (w := w) success
        have hnx := scaled_prog_next_of_guard (hP := hP) (w := w) hact hg
        refine ⟨?_, ?_, ?_, ?_, hpend, by simpa [htr] using hrost⟩
        · intro x hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hhist x hx
          · rw [List.mem_singleton] at hx; subst hx; exact Or.inr ⟨r, p, rfl, rfl⟩
        · intro b hb
          by_cases hba : b = cta r p
          · exact Or.inr ⟨r, p, hba⟩
          · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
        · intro r' ch' k'
          simp only [Function.update_of_ne (prod_ne_cta r' ch' k' r p)]
          exact hprod r' ch' k'
        · intro r' p'
          by_cases heq : cta r' p' = cta r p
          · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
            simp only [Function.update_self, unifiedScaledLaunch_program_cta, liftCons, hnx]
            cases hfg : fixedGroup P twoChunks r p cpc with
            | none => simp only [Next.cursor]
            | some g =>
              simp only [Next.cursor]
              refine ⟨trivial, ?_, cpc, g, hact, hfg, rfl, fun _ => rfl, ?_⟩
              · cases cpc with
                | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; rfl
                | inChunk c s' =>
                  cases s' with
                  | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; rfl
                  | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; rfl
                  | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg <;> rfl
                  | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; rfl
                  | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; rfl
              · have htrC : (Machine.mk mem
                    (s.history ++ [.segment (cta r p)
                      ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).reads s.mem)
                      ((((scaledLaunch P hP twoChunks w).program (cta r p)).segment cpc).writes s.mem)])
                    s.pending).trace = s.trace := by
                  simp [Machine.trace, List.filterMap_append, Occurrence.event?]
                simpa [htrC] using hcur.2
          · simp only [Function.update_of_ne heq, htr]; exact hcons r' p'
  | @fire a h t fn final vs atPC owned events =>
    rcases hdom a (by simp [atPC]) with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · have hcur := hprod r ch k; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, hwhich, hfn⟩
      obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton events
      have hpend' : pend' = [] := by
        rcases hwhich with rfl | rfl <;> (cases hf; exact hpend)
      have htr : (Machine.mk mem' (s.history ++ [.issued (prod P r ch k) h]) pend').trace =
          s.trace ++ [(prod P r ch k, h.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have hnoBar : h.event.bump? = none ∧ ∀ c cmp n m, h.event ≠ .wait c cmp n m := by
        rcases hwhich with rfl | rfl <;>
          simp [gProdCounter, gProdBarrier, SiteEvent.emission, Event.bump?]
      have hrost' : RosterDiscipline (unifiedScaledLaunch P hP twoChunks persistent w)
          (s.trace ++ [(prod P r ch k, h.event)]) := by
        apply rosterDiscipline_append_one hrost
        intro c _
        exact ⟨fun b hb _ => by simp [hnoBar.1] at hb,
               fun cmp n m _ hev _ => False.elim (hnoBar.2 c cmp n m hev)⟩
      refine ⟨?_, ?_, ?_, ?_, hpend', by simpa [htr] using hrost'⟩
      · intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · rw [List.mem_singleton] at hx; subst hx; exact Or.inl ⟨r, ch, k, rfl, hactA⟩
      · intro b hb
        by_cases hba : b = prod P r ch k
        · exact Or.inl ⟨r, ch, k, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
      · intro r' ch' k'
        by_cases heq : prod P r' ch' k' = prod P r ch k
        · obtain ⟨rfl, rfl, rfl⟩ := prod_inj heq
          obtain ⟨ppc, hppc⟩ := hfn vs
          simp [Function.update_self, hppc]
        · simp only [Function.update_of_ne heq]; exact hprod r' ch' k'
      · intro r' p'
        simp only [Function.update_of_ne (Ne.symm (prod_ne_cta r ch k r' p')), htr]
        have harrSame : Trace.arrivals (s.trace ++ [(prod P r ch k, h.event)]) (cta r' p')
            (RepairedSourceConsumer.gridBar r') =
            Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := by
          rw [trace_arrivals_append_one]; simp [hnoBar.1]
        have hother := hcons r' p'
        cases hpc' : s.pc (cta r' p') with
        | none => simp [hpc'] at hother ⊢
        | some cur =>
          rw [hpc'] at hother
          cases cur with
          | ready pc' =>
            cases pc' with
            | inl _ => exact False.elim hother
            | inr cpc' => exact ⟨hother.1, arrProp_append_left harrSame hother.2⟩
          | waiting h' t' k' =>
            rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
            exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', arrProp_append_left harrSame hrest⟩
    · have hcur := hcons r p; rw [atPC] at hcur
      rcases hcur with ⟨rfl, hactA, cpc, g, hactPC, hfg, rfl, hkEq, harr⟩
      obtain ⟨mem', pend', v, hf, rfl⟩ := fireGroup_singleton events
      have hpend' : pend' = [] := by
        cases cpc with
        | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; cases hf; exact hpend
        | inChunk c s' =>
          cases s' with
          | localReduce | postArrive => simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; cases hf; exact hpend
          | preWait | postWait => simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; cases hf; exact hpend
          | afterPre => simp only [fixedGroup] at hfg; split at hfg <;> (cases hfg; cases hf; exact hpend)
          | poll0 | poll1 => simp [fixedGroup, gPollTopkS] at hfg; subst hfg; cases hf; exact hpend
          | allreduce => simp only [fixedGroup] at hfg; split at hfg <;> cases hfg; cases hf; exact hpend
      have htr : (Machine.mk mem' (s.history ++ [.issued (cta r p) (g.head.emission (cta r p))]) pend').trace =
          s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactA]
      have hrost' : RosterDiscipline (unifiedScaledLaunch P hP twoChunks persistent w)
          (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)]) := by
        apply rosterDiscipline_append_one hrost
        intro c hc
        constructor
        · intro b hb hbc
          cases cpc with
          | start => simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
          | inChunk ck s' =>
            cases s' with
            | localReduce =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
              refine ⟨gridRoster P r, .atomic .gpu .release, gridRoster_gridBar_uni P hP twoChunks persistent w r,
                gridRoster_nodup P r, rfl, cta_mem_gridRoster r p, rfl, ?_⟩
              rcases harr.2 with h0 | hwait
              · exact Or.inl (by simp [harr.1, h0])
              · exact Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using hwait⟩
            | preWait | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
                simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
                exact ⟨gridRoster P r, .atomic .gpu .release, gridRoster_gridBar_uni P hP twoChunks persistent w r,
                  gridRoster_nodup P r, rfl, cta_mem_gridRoster r p, rfl,
                  Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission, Event.bump?] at hb
            | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              simp [SiteEvent.emission, Event.bump?] at hb; subst hb; subst hbc
              exact ⟨gridRoster P r, .atomic .gpu .release, gridRoster_gridBar_uni P hP twoChunks persistent w r,
                gridRoster_nodup P r, rfl, cta_mem_gridRoster r p, rfl,
                Or.inr ⟨.atomic .gpu .acquire, by simpa [harr.1, gridRoster_length] using harr.2⟩⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg <;> cases hfg
              simp [SiteEvent.emission, Event.bump?, gWaitGemmS] at hb
        · intro cmp n m' members hev hros
          cases cpc with
          | start =>
            simp [fixedGroup, gWaitGemmS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
          | inChunk ck s' =>
            cases s' with
            | localReduce | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            | preWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩
              rw [gridRoster_gridBar_uni] at hros; cases hros
              exact ⟨cta_mem_gridRoster r p, rfl, by unfold ArrProp at harr; rw [harr]; omega,
                     by unfold ArrProp at harr; rw [harr, gridRoster_length]⟩
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
            | poll0 | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
            | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg; simp [SiteEvent.emission] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩
              rw [gridRoster_gridBar_uni] at hros; cases hros
              exact ⟨cta_mem_gridRoster r p, rfl, by unfold ArrProp at harr; rw [harr]; omega,
                     by unfold ArrProp at harr; rw [harr, gridRoster_length]⟩
            | allreduce =>
              simp only [fixedGroup] at hfg; split at hfg <;> cases hfg
              simp [SiteEvent.emission, gWaitGemmS] at hev
              rcases hev with ⟨rfl, rfl, rfl, rfl⟩; exact False.elim hc
      refine ⟨?_, ?_, ?_, ?_, hpend', by simpa [htr] using hrost'⟩
      · intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · rw [List.mem_singleton] at hx; subst hx; exact Or.inr ⟨r, p, rfl, hactA⟩
      · intro b hb
        by_cases hba : b = cta r p
        · exact Or.inr ⟨r, p, hba⟩
        · simp only [Function.update_of_ne hba] at hb; exact hdom b hb
      · intro r' ch' k'
        simp only [Function.update_of_ne (prod_ne_cta r' ch' k' r p)]
        exact hprod r' ch' k'
      · intro r' p'
        have harrUpd : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)])
            (cta r' p') (RepairedSourceConsumer.gridBar r') =
            Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') +
              if cta r p = cta r' p' ∧ (g.head.emission (cta r p)).event.bump?.map Bump.counter =
                some (RepairedSourceConsumer.gridBar r') then 1 else 0 :=
          trace_arrivals_append_one s.trace (cta r p, (g.head.emission (cta r p)).event)
            (cta r' p') (RepairedSourceConsumer.gridBar r')
        rw [htr]
        by_cases heq : cta r' p' = cta r p
        · obtain ⟨rfl, rfl⟩ := cta_inj heq.symm
          simp only [Function.update_self, hkEq]
          cases cpc with
          | start =>
            simp [fixedGroup, gWaitGemmS] at hfg; subst hfg
            refine ⟨by simp [fixedCont, activePC], ?_, Or.inl rfl⟩
            unfold ArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd
          | inChunk ck s' =>
            cases s' with
            | localReduce =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              refine ⟨by simp [fixedCont, activePC], ?_⟩
              simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd
            | preWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              refine ⟨by simp [fixedCont, activePC], ?_, List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
              unfold ArrProp at harr; simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd
            | afterPre =>
              by_cases hp0 : p.val = 0
              · simp [fixedGroup, hp0, gStoreTopkS] at hfg; subst hfg
                refine ⟨by simp [fixedCont, activePC, hp0], ?_⟩
                simp only [fixedCont, hp0, ArrProp]
                exact ⟨by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd,
                       List.mem_append_left _ harr.2⟩
              · simp [fixedGroup, hp0, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
                refine ⟨by simp [fixedCont, hp0, activePC], ?_⟩
                simpa [fixedCont, hp0, ArrProp, SiteEvent.emission, Event.bump?, harr.1] using harrUpd
            | poll0 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg
              exact ⟨by simpa [fixedCont, activePC] using hactPC,
                     by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd,
                     List.mem_append_left _ harr.2⟩
            | poll1 =>
              simp [fixedGroup, gPollTopkS] at hfg; subst hfg
              exact ⟨by simpa [fixedCont, activePC] using hactPC,
                     by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd,
                     List.mem_append_left _ harr.2⟩
            | postArrive =>
              simp [fixedGroup, RepairedSourceConsumer.gBumpGrid] at hfg; subst hfg
              exact ⟨by simp [fixedCont, activePC],
                     by simpa [SiteEvent.emission, Event.bump?, harr.1] using harrUpd⟩
            | postWait =>
              simp [fixedGroup, RepairedSourceConsumer.gWaitGrid] at hfg; subst hfg
              unfold ArrProp at harr
              exact ⟨by simp [fixedCont, activePC],
                     by simpa [SiteEvent.emission, Event.bump?, harr] using harrUpd,
                     List.mem_append_right _ (List.mem_singleton.mpr rfl)⟩
            | allreduce =>
              simp only [fixedGroup] at hfg
              split at hfg
              · rename_i hlt; cases hfg
                refine ⟨by simp [fixedCont, hlt, activePC], ?_⟩
                simp only [fixedCont, hlt, ArrProp]
                refine ⟨?_, Or.inr ?_⟩
                · simp only [SiteEvent.emission, gWaitGemmS] at harrUpd ⊢
                  rw [harrUpd]; simp [Event.bump?, harr.1]; omega
                · have hmul : 2 * (ck.val + 1) * P = (2 * ck.val + 2) * P := by ring
                  rw [hmul]; exact List.mem_append_left _ harr.2
              · cases hfg
        · simp only [Function.update_of_ne heq]
          have harrSame : Trace.arrivals (s.trace ++ [(cta r p, (g.head.emission (cta r p)).event)])
              (cta r' p') (RepairedSourceConsumer.gridBar r') =
              Trace.arrivals s.trace (cta r' p') (RepairedSourceConsumer.gridBar r') := by
            simp [harrUpd, Ne.symm heq]
          have hother := hcons r' p'
          cases hpc' : s.pc (cta r' p') with
          | none => simp [hpc'] at hother ⊢
          | some cur =>
            rw [hpc'] at hother
            cases cur with
            | ready pc' =>
              cases pc' with
              | inl _ => exact False.elim hother
              | inr cpc' => exact ⟨hother.1, arrProp_append_left harrSame hother.2⟩
            | waiting h' t' k' =>
              rcases hother with ⟨ht', ha', cpc', g', hact', hfg', hh', hk', hrest⟩
              exact ⟨ht', ha', cpc', g', hact', hfg', hh', hk', arrProp_append_left harrSame hrest⟩

private theorem uncondInv_of_run {P : Nat} {hP : 0 < P} {twoChunks : Bool} {persistent : Bool}
    {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config (UnifiedScaledPC twoChunks)}
    (run : Run (unifiedScaledLaunch P hP twoChunks persistent w)
      ((unifiedScaledLaunch P hP twoChunks persistent w).initial init) sched f) :
    UncondInv P hP twoChunks persistent w f := by
  have go : ∀ {s t : Config (UnifiedScaledPC twoChunks)} {cs},
      Run (unifiedScaledLaunch P hP twoChunks persistent w) s cs t →
      UncondInv P hP twoChunks persistent w s → UncondInv P hP twoChunks persistent w t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hi => ih (uncondInv_step P hP twoChunks persistent w hi st)
  exact go run (uncondInv_init P hP twoChunks persistent w init)

/-- **Unconditional 7-field `SoundLaunch`** for the unified parametric `P`-CTA ×
`N_CHUNKS ∈ {1, 2}` compiled producer + consumer launch `unifiedScaledLaunch P hP twoChunks persistent w`
(including M2 `RosterDiscipline` on the single-counter cooperative grid barrier across all 2 or 4 phases). -/
theorem unifiedScaled_sound (P : Nat) (hP : 0 < P) (twoChunks : Bool) (persistent : Bool)
    (w : CellWrites) :
    SoundLaunch (unifiedScaledLaunch P hP twoChunks persistent w) where
  localNext a := by
    by_cases h : (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
                 (∃ (r : Fin 2) (p : Fin P), a = cta r p)
    · rcases h with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · rw [unifiedScaledLaunch_program_prod]
        exact liftProd_nextLocal (prodProgram_nextLocal P persistent r ch k)
      · rw [unifiedScaledLaunch_program_cta]
        exact liftCons_nextLocal ((scaled_sound P hP twoChunks w).localNext (cta r p))
    · rw [unifiedScaledLaunch_program_idle P hP twoChunks persistent w a h]
      intro _ _ _ _ _; rfl
  footprints a pc := by
    by_cases h : (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
                 (∃ (r : Fin 2) (p : Fin P), a = cta r p)
    · rcases h with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · rw [unifiedScaledLaunch_program_prod]
        exact liftProd_footprintSound (prodProgram_footprintSound P persistent r ch k) pc
      · rw [unifiedScaledLaunch_program_cta]
        exact liftCons_footprintSound ((scaled_sound P hP twoChunks w).footprints (cta r p)) pc
    · rw [unifiedScaledLaunch_program_idle P hP twoChunks persistent w a h]
      exact emptySegment_footprintSound a
  pidLength a c hs hcta := by
    rcases (unifiedScaledLaunch_start_iff P hP twoChunks persistent w a).mp hs with
      ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
    · simp [prod, Agent.cta?] at hcta; subst hcta; rfl
    · simp [cta, Agent.cta?] at hcta; subst hcta; rfl
  groups a pc s h t fn hnext := by
    by_cases hdom : (∃ (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2), a = prod P r ch k) ∨
                    (∃ (r : Fin 2) (p : Fin P), a = cta r p)
    · rcases hdom with ⟨r, ch, k, rfl⟩ | ⟨r, p, rfl⟩
      · rw [unifiedScaledLaunch_program_prod] at hnext
        cases pc with
        | inr _ => simp [liftProd] at hnext
        | inl ppc =>
          simp only [liftProd] at hnext
          by_cases hg : ProdPcGuard P ch.val ppc (s.view (prod P r ch k))
          · rw [prodProgram_next_of_guard P persistent r ch k ppc s hg] at hnext
            cases ppc with
            | counter =>
              simp only [Next.emitGroup.injEq] at hnext
              rcases hnext with ⟨rfl, rfl, _⟩
              exact ⟨.inl rfl, fun x hx => by simp at hx; subst hx; simp [gProdCounter, SiteEvent.emission, prod, Agent.within]⟩
            | afterLast =>
              simp only [Next.emitGroup.injEq] at hnext
              rcases hnext with ⟨rfl, rfl, _⟩
              exact ⟨.inl rfl, fun x hx => by simp at hx; subst hx; simp [gProdBarrier, SiteEvent.emission, prod, Agent.within]⟩
            | afterFirst | reset => simp at hnext
          · simp [prodProgram, hg] at hnext
      · rw [unifiedScaledLaunch_program_cta] at hnext
        cases pc with
        | inl _ => simp [liftCons] at hnext
        | inr cpc =>
          simp only [liftCons] at hnext
          cases hnx : ((scaledLaunch P hP twoChunks w).program (cta r p)).next cpc s with
          | finish => simp [hnx] at hnext
          | emitGroup h' t' k' =>
            simp only [hnx, Next.emitGroup.injEq] at hnext
            rcases hnext with ⟨rfl, rfl, _⟩
            exact (scaled_sound P hP twoChunks w).groups (cta r p) cpc s h' t' k' hnx
    · rw [unifiedScaledLaunch_program_idle P hP twoChunks persistent w a hdom] at hnext; cases hnext
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have hi := (uncondInv_of_run run).1
    rcases hi x hx with ⟨r1, ch1, k1, hpx1, hox1⟩ | ⟨r1, p1, hpx1, hox1⟩ <;>
    rcases hi y hy with ⟨r2, ch2, k2, hpy1, hoy1⟩ | ⟨r2, p2, hpy1, hoy1⟩
    · rw [hpx1] at hpx; rw [hpy1] at hpy
      have heq : prod P r1 ch1 k1 = prod P r2 ch2 k2 := (Option.some.inj hpx).trans (Option.some.inj hpy).symm
      rw [hox1, hoy1, heq]; left; simp [prod, Agent.within]
    · rw [hpx1] at hpx; rw [hpy1] at hpy
      exact False.elim (prod_ne_cta r1 ch1 k1 r2 p2 ((Option.some.inj hpx).trans (Option.some.inj hpy).symm))
    · rw [hpx1] at hpx; rw [hpy1] at hpy
      exact False.elim (prod_ne_cta r2 ch2 k2 r1 p1 ((Option.some.inj hpy).trans (Option.some.inj hpx).symm))
    · rw [hpx1] at hpx; rw [hpy1] at hpy
      have heq : cta r1 p1 = cta r2 p2 := (Option.some.inj hpx).trans (Option.some.inj hpy).symm
      rw [hox1, hoy1, heq]; left; simp [cta, Agent.within, Agent.cta?]
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpx hpy := by
    have hi := (uncondInv_of_run run).1
    rcases hi x hx with ⟨r1, ch1, k1, hpx1, hox1⟩ | ⟨r1, p1, hpx1, hox1⟩
    · rcases hi y hy with ⟨r2, ch2, k2, hpy1, hoy1⟩ | ⟨r2, p2, hpy1, hoy1⟩
      · rw [hox1] at hox; rw [hoy1] at hoy
        have heq : prod P r1 ch1 k1 = prod P r2 ch2 k2 := hox.trans hoy.symm
        rw [hpx1] at hpx; rw [hpy1] at hpy
        cases Option.some.inj hpx; cases Option.some.inj hpy; exact heq
      · rw [hoy1] at hoy; simp [cta] at hoy
    · rw [hox1] at hox; simp [cta] at hox
  rosters s sched f run := (uncondInv_of_run run).2.2.2.2.2

#axiomsClean unifiedScaled_sound
#print_trust_assumptions unifiedScaled_sound

/-! ### Section 3: Public producer segment bridge & raw `agentProgram` equality lemmas -/

private theorem prod_viewAddr_plain (P : Nat) {twoChunks : Bool} (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (reg : RegionName) (off : Nat)
    (h : reg = "grouped_gemm_out_ptr" ∨ reg = "gemm_counter") :
    ViewName.address (prod P r ch k) reg off = ⟨.global r.val, reg, off⟩ := by
  rcases h with rfl | rfl <;> fin_cases r <;> rfl

private theorem prod_setView_cell_addr (P : Nat) {twoChunks : Bool} (σ : DistState) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (b : BlockState) (reg : RegionName) (off : Nat) :
    (σ.setView (prod P r ch k) b).cell (ViewName.address (prod P r ch k) reg off) = b.mem reg off := by
  have ha : (prod P r ch k).cta? = some ⟨r.val, [P + 2 * ch.val + k.val]⟩ := rfl
  rw [DistState.setView_eq_setSubView,
      DistState.cell_setSubView_of_visible σ ha b _ (ViewName.visible_address (prod P r ch k) reg off),
      ViewName.name_address]
  rfl

/-- Stepping producer `(r, ch, k)` at `.counter`: writes all `P` BF16 cells of `(r, ch, k)`
into `grouped_gemm_out_ptr`, reads `∅`, preserves all other cells, preserves `ProdGuard ch`,
preserves `SameLocal` for all other agents, and preserves `numRanks`. -/
theorem prod_cut_segment_counter (P : Nat) (twoChunks : Bool) (persistent : Bool)
    {inp : Inputs P twoChunks} (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2)
    (σ : DistState)
    (hpg : ProdGuard ch.val (σ.view (prod P r ch k)))
    (htb : (σ.view (prod P r ch k)).regs .nat [] "tile_base" =
      some (Tile.scalar (k.val * totalCols P twoChunks + ch.val * P)))
    (hgt : (σ.view (prod P r ch k)).regs .bf16 [P] "gemm_tile" =
      some (prodGemmTile P twoChunks inp r ch k)) :
    ∃ σ',
      ((prodProgram P persistent r ch k).segment .counter).run σ = some σ' ∧
      ((prodProgram P persistent r ch k).segment .counter).reads σ = ∅ ∧
      ((prodProgram P persistent r ch k).segment .counter).writes σ =
        { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks r.val k.val (ch.val * P + p.val) } ∧
      ProdGuard ch.val (σ'.view (prod P r ch k)) ∧
      (∀ p : Fin P, σ'.cell (gemmCell P twoChunks r.val k.val (ch.val * P + p.val)) =
        .of .bf16 (some (inp r k (colOf P twoChunks ch p)))) ∧
      (∀ q : Addr, (∀ p : Fin P, q ≠ gemmCell P twoChunks r.val k.val (ch.val * P + p.val)) →
        σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ prod P r ch k → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hsg : ProdStartGuard P ch.val (σ.view (prod P r ch k)) := ⟨hpg, by simp [htb], by simp [hgt]⟩
  have hred := prod_seg_counter_eq P persistent r ch k σ hsg
  obtain ⟨cut, hp, hcode, _⟩ := prod_cut0_prepare P persistent r ch k (σ.view (prod P r ch k)) hsg
  have hrun0 : stepStmts (gemmTileStmt P :: prodCut0Code) (σ.view (prod P r ch k)) = some cut.evaluated.state := by
    rw [← hcode]; exact Cursor.prepare_code_runs hp (prod_enter_counter P persistent r ch.val _)
  have htile := gemmTileStmt_step (P := P) htb hgt
  have hrest : stepStmts prodCut0Code (writeGemmTileMem P (σ.view (prod P r ch k))
      (k.val * totalCols P twoChunks + ch.val * P) (prodGemmTile P twoChunks inp r ch k)) =
      some cut.evaluated.state := by
    rw [stepStmts, htile.1] at hrun0; exact hrun0
  have hpres := stepStmts_pureAssign_preserves prodCut0_allPure hrest
  have hfootPure := stmtsFoot_of_pureAssign prodCut0Code prodCut0_allPure
    (writeGemmTileMem P (σ.view (prod P r ch k))
      (k.val * totalCols P twoChunks + ch.val * P) (prodGemmTile P twoChunks inp r ch k))
  have hfoot : stmtsFoot (gemmTileStmt P :: prodCut0Code) (σ.view (prod P r ch k)) =
      (∅, { c : BlockCell | ∃ p : Fin P, c = (("grouped_gemm_out_ptr" : RegionName),
            k.val * totalCols P twoChunks + ch.val * P + p.val) }) := by
    rw [stmtsFoot, htile.1, htile.2]; dsimp only; rw [hfootPure]; simp [Foot.seq]
  have hseg := Segment.ofStmts_footprintSound_of_cta
    (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl (gemmTileStmt P :: prodCut0Code)
  have hsegRun : (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).run σ =
      some (σ.setView (prod P r ch k) cut.evaluated.state) := by
    rw [Segment.ofStmts_run_view, hrun0]; rfl
  have hreadsE : (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).reads σ = ∅ := by
    ext q; simp [Segment.ofStmts, hfoot]
  have hwritesE : (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).writes σ =
      { q : Addr | ∃ p : Fin P, q = gemmCell P twoChunks r.val k.val (ch.val * P + p.val) } := by
    ext q
    simp only [Segment.ofStmts, hfoot, Set.mem_setOf_eq]
    constructor
    · rintro ⟨⟨reg, off⟩, ⟨p, hce⟩, rfl⟩
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj hce
      rw [prod_viewAddr_plain P r ch k _ _ (Or.inl rfl)]
      exact ⟨p, by simp [gemmCell, Nat.add_assoc]⟩
    · rintro ⟨p, rfl⟩
      refine ⟨("grouped_gemm_out_ptr", k.val * totalCols P twoChunks + ch.val * P + p.val), ⟨p, rfl⟩, ?_⟩
      rw [prod_viewAddr_plain P r ch k _ _ (Or.inl rfl)]
      simp [gemmCell, Nat.add_assoc]
  refine ⟨σ.setView (prod P r ch k) cut.evaluated.state,
    by simp only [prodProgram, ProdPcGuard, hsg, ↓reduceIte]; exact hred.1.trans hsegRun,
    by simp only [prodProgram, ProdPcGuard, hsg, ↓reduceIte]; exact hred.2.1.trans hreadsE,
    by simp only [prodProgram, ProdPcGuard, hsg, ↓reduceIte]; exact hred.2.2.1.trans hwritesE,
    ?_, ?_, ?_, fun a hne => DistState.sameLocal_setView_ne σ hne _, setView_numRanks ..⟩
  · rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ _ hrun0]
    exact prodGuard_of_pureAssignGuardPres prodCut0_guardPres (writeGemmTileMem_prodGuard hpg) hrest
  · intro p
    have haddr : ViewName.address (prod P r ch k) "grouped_gemm_out_ptr"
        (k.val * totalCols P twoChunks + ch.val * P + p.val) =
        gemmCell P twoChunks r.val k.val (ch.val * P + p.val) := by
      rw [prod_viewAddr_plain P r ch k _ _ (Or.inl rfl)]; simp [gemmCell, Nat.add_assoc]
    rw [← haddr, prod_setView_cell_addr, hpres.1]
    exact writeGemmTileMem_hit P (σ.view (prod P r ch k))
      (k.val * totalCols P twoChunks + ch.val * P) (prodGemmTile P twoChunks inp r ch k) p rfl
  · intro q hne
    exact hseg.frame σ _ hsegRun q (by rw [hwritesE]; rintro ⟨p, rfl⟩; exact hne p rfl)

/-- Stepping producer `(r, ch, k)` at `.afterFirst`: pure segment (`reads = ∅`, `writes = ∅`),
preserves all cells, preserves `SameLocal` for all other agents, preserves `numRanks`. -/
theorem prod_cut_segment_afterFirst (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : ProdGuard ch.val (σ.view (prod P r ch k))) :
    ∃ σ',
      ((prodProgram P persistent r ch k).segment .afterFirst).run σ = some σ' ∧
      ((prodProgram P persistent r ch k).segment .afterFirst).reads σ = ∅ ∧
      ((prodProgram P persistent r ch k).segment .afterFirst).writes σ = ∅ ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ prod P r ch k → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hred := prod_seg_afterFirst_eq P persistent r ch k σ hg
  obtain ⟨cut, hp, hcode, _⟩ := prod_cut1_first_prepare P persistent r ch k (σ.view (prod P r ch k)) hg
  have hent := prod_enter_afterFirst r ch.val (chunk_cases ch) (σ.view (prod P r ch k))
  have hrunB : stepStmts prodCut1FirstCode ((prodEntered P r ch k 0 σ).view (prod P r ch k)) =
      some cut.evaluated.state := by
    have hv : (prodEntered P r ch k 0 σ).view (prod P r ch k) =
        (σ.view (prod P r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (0 : Int)) :=
      DistState.view_setView (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ _ rfl rfl rfl
    rw [hv, ← hcode]; exact Cursor.prepare_code_runs hp hent
  have hfoot := stmtsFoot_of_pureAssign prodCut1FirstCode (prodCut1_allPure _ (.inl rfl))
    ((prodEntered P r ch k 0 σ).view (prod P r ch k))
  have hseg := Segment.ofStmts_footprintSound_of_cta
    (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl prodCut1FirstCode
  have hsegRun : (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).run (prodEntered P r ch k 0 σ) =
      some ((prodEntered P r ch k 0 σ).setView (prod P r ch k) cut.evaluated.state) := by
    rw [Segment.ofStmts_run_view, hrunB]; rfl
  have hreadsE : (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).reads (prodEntered P r ch k 0 σ) = ∅ := by
    ext q; simp [Segment.ofStmts, hfoot]
  have hwritesE : (Segment.ofStmts (prod P r ch k) prodCut1FirstCode).writes (prodEntered P r ch k 0 σ) = ∅ := by
    ext q; simp [Segment.ofStmts, hfoot]
  refine ⟨(prodEntered P r ch k 0 σ).setView (prod P r ch k) cut.evaluated.state,
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.1.trans hsegRun,
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.2.1.trans hreadsE,
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.2.2.1.trans hwritesE,
    fun q => (hseg.frame _ _ hsegRun q (by rw [hwritesE]; exact Set.notMem_empty q)).trans
      ((prodEntered_props P r ch k σ 0).1 q),
    fun a hne => sameLocal_trans ((prodEntered_props P r ch k σ 0).2.1 a hne)
      (DistState.sameLocal_setView_ne _ hne _),
    by rw [setView_numRanks, (prodEntered_props P r ch k σ 0).2.2]⟩

/-- Stepping producer `(r, ch, k)` at `.afterLast`: pure segment (`reads = ∅`, `writes = ∅`),
preserves all cells, preserves `ProdGuard ch`, preserves `SameLocal` for all other agents, preserves `numRanks`. -/
theorem prod_cut_segment_afterLast (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : ProdGuard ch.val (σ.view (prod P r ch k))) :
    ∃ σ',
      ((prodProgram P persistent r ch k).segment .afterLast).run σ = some σ' ∧
      ((prodProgram P persistent r ch k).segment .afterLast).reads σ = ∅ ∧
      ((prodProgram P persistent r ch k).segment .afterLast).writes σ = ∅ ∧
      ProdGuard ch.val (σ'.view (prod P r ch k)) ∧
      (∀ q, σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ prod P r ch k → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hred := prod_seg_afterLast_eq P persistent r ch k σ hg
  obtain ⟨cut, hp, hcode, _⟩ := prod_cut1_last_prepare P persistent r ch k (σ.view (prod P r ch k)) hg
  have hent := prod_enter_afterLast r ch.val (chunk_cases ch) (σ.view (prod P r ch k))
  have hvEnt : (prodEntered P r ch k 1 σ).view (prod P r ch k) =
      (σ.view (prod P r ch k)).setReg "__triton_dist_site0_result" .int [] (Tile.scalar (1 : Int)) :=
    DistState.view_setView (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ _ rfl rfl rfl
  have hrunB : stepStmts prodCut1LastCode ((prodEntered P r ch k 1 σ).view (prod P r ch k)) =
      some cut.evaluated.state := by
    rw [hvEnt, ← hcode]; exact Cursor.prepare_code_runs hp hent
  have hpgEnt : ProdGuard ch.val ((prodEntered P r ch k 1 σ).view (prod P r ch k)) := by
    rw [hvEnt]
    rcases hg with ⟨h1, h2, h3⟩
    exact ⟨hasReg_setReg_ne _ (by decide) h1,
           hasReg_setReg_ne _ (by decide) h2,
           hasReg_setReg_ne _ (by decide) h3⟩
  have hfoot := stmtsFoot_of_pureAssign prodCut1LastCode (prodCut1_allPure _ (.inr rfl))
    ((prodEntered P r ch k 1 σ).view (prod P r ch k))
  have hseg := Segment.ofStmts_footprintSound_of_cta
    (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl prodCut1LastCode
  have hsegRun : (Segment.ofStmts (prod P r ch k) prodCut1LastCode).run (prodEntered P r ch k 1 σ) =
      some ((prodEntered P r ch k 1 σ).setView (prod P r ch k) cut.evaluated.state) := by
    rw [Segment.ofStmts_run_view, hrunB]; rfl
  have hreadsE : (Segment.ofStmts (prod P r ch k) prodCut1LastCode).reads (prodEntered P r ch k 1 σ) = ∅ := by
    ext q; simp [Segment.ofStmts, hfoot]
  have hwritesE : (Segment.ofStmts (prod P r ch k) prodCut1LastCode).writes (prodEntered P r ch k 1 σ) = ∅ := by
    ext q; simp [Segment.ofStmts, hfoot]
  refine ⟨(prodEntered P r ch k 1 σ).setView (prod P r ch k) cut.evaluated.state,
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.1.trans hsegRun,
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.2.1.trans hreadsE,
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.2.2.1.trans hwritesE,
    ?_,
    fun q => (hseg.frame _ _ hsegRun q (by rw [hwritesE]; exact Set.notMem_empty q)).trans
      ((prodEntered_props P r ch k σ 1).1 q),
    fun a hne => sameLocal_trans ((prodEntered_props P r ch k σ 1).2.1 a hne)
      (DistState.sameLocal_setView_ne _ hne _),
    by rw [setView_numRanks, (prodEntered_props P r ch k σ 1).2.2]⟩
  · rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl _ _ hrunB]
    exact prodGuard_of_pureAssignGuardPres prodCut1Last_guardPres hpgEnt hrunB

/-- Stepping producer `(r, ch, k)` at `.reset`: writes `.of .int 0` to `cntCell r ch`,
reads `∅`, preserves all other cells, preserves `SameLocal` for all other agents, preserves `numRanks`. -/
theorem prod_cut_segment_reset (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (σ : DistState)
    (hg : ProdGuard ch.val (σ.view (prod P r ch k))) :
    ∃ σ',
      ((prodProgram P persistent r ch k).segment .reset).run σ = some σ' ∧
      ((prodProgram P persistent r ch k).segment .reset).reads σ = ∅ ∧
      ((prodProgram P persistent r ch k).segment .reset).writes σ = {cntCell r.val ch.val} ∧
      σ'.cell (cntCell r.val ch.val) = .of .int 0 ∧
      (∀ q, q ≠ cntCell r.val ch.val → σ'.cell q = σ.cell q) ∧
      (∀ a, a ≠ prod P r ch k → DistState.SameLocal a σ σ') ∧
      σ'.numRanks = σ.numRanks := by
  have hred := prod_seg_reset_eq P persistent r ch k σ hg
  have hst := prod_cut2_reset_step (chunk_cases ch) (σ.view (prod P r ch k)) hg
  have hseg := Segment.ofStmts_footprintSound_of_cta
    (a := prod P r ch k) (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl prodResetStmts
  have hsegRun : (Segment.ofStmts (prod P r ch k) prodResetStmts).run σ =
      some (σ.setView (prod P r ch k) ((σ.view (prod P r ch k)).writeMemTyped .int "gemm_counter" ch.val 0)) := by
    rw [Segment.ofStmts_run_view, hst.1]; rfl
  have hreadsE : (Segment.ofStmts (prod P r ch k) prodResetStmts).reads σ = ∅ := by
    ext q; simp [Segment.ofStmts, hst.2]
  have hwritesE : (Segment.ofStmts (prod P r ch k) prodResetStmts).writes σ = {cntCell r.val ch.val} := by
    ext q
    simp only [Segment.ofStmts, hst.2, Set.mem_setOf_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨⟨reg, off⟩, hmem, rfl⟩
      cases hmem; rw [prod_viewAddr_plain P r ch k _ _ (Or.inr rfl)]; rfl
    · rintro rfl
      exact ⟨("gemm_counter", ch.val), rfl, by rw [prod_viewAddr_plain P r ch k _ _ (Or.inr rfl)]; rfl⟩
  refine ⟨σ.setView (prod P r ch k) ((σ.view (prod P r ch k)).writeMemTyped .int "gemm_counter" ch.val 0),
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.1.trans hsegRun,
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.2.1.trans hreadsE,
    by simp only [prodProgram, ProdPcGuard, hg, ↓reduceIte]; exact hred.2.2.1.trans hwritesE,
    ?_,
    fun q hne => hseg.frame σ _ hsegRun q (by rw [hwritesE]; exact hne),
    fun a hne => DistState.sameLocal_setView_ne σ hne _, setView_numRanks ..⟩
  · have haddr : ViewName.address (prod P r ch k) "gemm_counter" ch.val = cntCell r.val ch.val := by
      rw [prod_viewAddr_plain P r ch k _ _ (Or.inr rfl)]; rfl
    rw [← haddr, prod_setView_cell_addr]
    simp [BlockState.writeMemTyped]

/-- Public bridge lemma for raw `agentProgram` transfer: when `σ.numRanks = 2` and
`ProdPcGuard P ch.val pc (σ.view (prod P r ch k))` holds, raw `agentProgram (prodArgs P r ch k)`
at `prodCursorOf P persistent r ch.val pc` agrees identically on `run`, `reads`, `writes`, and
`next` with `prodProgram P persistent r ch k` at `pc`. -/
theorem prod_program_eq_agentProgram_of_guard (P : Nat) {twoChunks : Bool} (persistent : Bool)
    (r : Fin 2) (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (pc : ProdPC) (σ : DistState)
    (hnum : σ.numRanks = 2) (hg : ProdPcGuard P ch.val pc (σ.view (prod P r ch k))) :
    ((agentProgram (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).run σ =
      ((prodProgram P persistent r ch k).segment pc).run σ ∧
    ((agentProgram (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).reads σ =
      ((prodProgram P persistent r ch k).segment pc).reads σ ∧
    ((agentProgram (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).writes σ =
      ((prodProgram P persistent r ch k).segment pc).writes σ ∧
    (agentProgram (prodArgs P r ch k)).next (prodCursorOf P persistent r ch.val pc) σ =
      match pc with
      | .counter => .emitGroup ((gProdCounter r ch.val).head.emission (prod P r ch k)) []
          (prodAfterCounterCursor.resume (gProdCounter r ch.val))
      | .afterFirst => .finish
      | .afterLast => .emitGroup ((gProdBarrier r ch.val).head.emission (prod P r ch k)) []
          (prodAfterBarrierCursor.resume (gProdBarrier r ch.val))
      | .reset => .finish := by
  have hnr : σ.numRanks = (prodArgs P r ch k).numRanks := hnum
  have hrunS : ((agentProgram (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).run σ =
      ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).run σ := by
    simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr]
  have hreadsS : ((agentProgram (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).reads σ =
      ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).reads σ := by
    simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr]
  have hwritesS : ((agentProgram (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).writes σ =
      ((agentProgramLocal (prodArgs P r ch k)).segment (prodCursorOf P persistent r ch.val pc)).writes σ := by
    simp [agentProgram, agentProgramLocal, prepareLocal_eq_prepareIn hnr]
  refine ⟨by rw [hrunS]; simp [prodProgram, hg],
          by rw [hreadsS]; simp [prodProgram, hg],
          by rw [hwritesS]; simp [prodProgram, hg], ?_⟩
  rw [← agentProgramLocal_next_eq_agentProgram hnr]
  cases pc with
  | counter => exact (prod_seg_counter_eq P persistent r ch k σ hg).2.2.2
  | afterFirst => exact (prod_seg_afterFirst_eq P persistent r ch k σ hg).2.2.2
  | afterLast => exact (prod_seg_afterLast_eq P persistent r ch k σ hg).2.2.2
  | reset => exact (prod_seg_reset_eq P persistent r ch k σ hg).2.2.2

/-- Resuming `prodAfterCounterCursor` with `0` or `1` produces the exact compiled cursor for
`.afterFirst` or `.afterLast`. -/
theorem prodAfterCounter_resume_eq (P : Nat) (persistent : Bool) (r : Fin 2) (ch : Nat)
    (v : Nat) (hv : v = 0 ∨ v = 1) :
    prodAfterCounterCursor.resume (gProdCounter r ch) [some (.of .nat v)] =
      prodCursorOf P persistent r ch (if v = 1 then .afterLast else .afterFirst) := by
  rcases hv with rfl | rfl <;> rfl

/-- Resuming `prodAfterBarrierCursor` with any result produces the exact compiled cursor for `.reset`. -/
theorem prodAfterBarrier_resume_eq (P : Nat) (persistent : Bool) (r : Fin 2) (ch : Nat)
    (vs : List (Option MemCell)) :
    prodAfterBarrierCursor.resume (gProdBarrier r ch) vs =
      prodCursorOf P persistent r ch .reset := by
  rfl

/-- Public bridge lemma: any successful segment step of `prodProgram P persistent r ch k`
implies `ProdPcGuard`, preserves `ProdGuard ch` in the post-state (when `pc = .counter` or `.afterLast`),
preserves `SameLocal` for all other agents, and preserves `numRanks`. -/
theorem prod_segment_preserves_guard (P : Nat) {twoChunks : Bool} (persistent : Bool) (r : Fin 2)
    (ch : Fin (chunkCount twoChunks)) (k : Fin 2) (pc : ProdPC) {σ σ' : DistState}
    (hrun : ((prodProgram P persistent r ch k).segment pc).run σ = some σ') :
    ProdPcGuard P ch.val pc (σ.view (prod P r ch k)) ∧
    ((pc = .counter ∨ pc = .afterLast) → ProdGuard ch.val (σ'.view (prod P r ch k))) ∧
    (∀ a, a ≠ prod P r ch k → DistState.SameLocal a σ σ') ∧
    σ'.numRanks = σ.numRanks := by
  have hg : ProdPcGuard P ch.val pc (σ.view (prod P r ch k)) := by
    by_contra hnot; simp [prodProgram, hnot] at hrun
  refine ⟨hg, ?_, ?_, ?_⟩
  all_goals
    cases pc with
    | counter =>
      have hred := prod_seg_counter_eq P persistent r ch k σ hg
      obtain ⟨cut, hp, hcode, _⟩ := prod_cut0_prepare P persistent r ch k (σ.view (prod P r ch k)) hg
      have hrun0 : stepStmts (gemmTileStmt P :: prodCut0Code) (σ.view (prod P r ch k)) = some cut.evaluated.state := by
        rw [← hcode]; exact Cursor.prepare_code_runs hp (prod_enter_counter P persistent r ch.val _)
      have hsegRun : (Segment.ofStmts (prod P r ch k) (gemmTileStmt P :: prodCut0Code)).run σ =
          some (σ.setView (prod P r ch k) cut.evaluated.state) := by
        rw [Segment.ofStmts_run_view, hrun0]; rfl
      simp only [prodProgram] at hrun
      rw [if_pos hg, hred.1, hsegRun] at hrun; cases Option.some.inj hrun
      first
      | (intro _
         rw [DistState.view_setView_after_stepStmts (c := ⟨r.val, [P + 2 * ch.val + k.val]⟩) rfl σ _ hrun0]
         rcases hg with ⟨hpg, htb, hgt⟩
         obtain ⟨bt, hbase⟩ := Option.isSome_iff_exists.mp htb
         obtain ⟨tl, htile⟩ := Option.isSome_iff_exists.mp hgt
         have hbase' : (σ.view (prod P r ch k)).regs .nat [] "tile_base" = some (Tile.scalar (bt.data PUnit.unit)) := by
           rw [hbase]; congr 1
         have hst := (gemmTileStmt_step hbase' htile).1
         rw [stepStmts, hst] at hrun0
         exact prodGuard_of_pureAssignGuardPres prodCut0_guardPres (writeGemmTileMem_prodGuard hpg) hrun0)
      | (intro a hne; exact DistState.sameLocal_setView_ne σ hne _)
      | exact setView_numRanks ..
    | afterFirst =>
      obtain ⟨σ1, h1, _, _, _, hloc, hnum⟩ := prod_cut_segment_afterFirst P persistent r ch k σ hg
      cases Option.some.inj (hrun.symm.trans h1)
      first | (rintro (h | h) <;> cases h) | exact hloc | exact hnum
    | afterLast =>
      obtain ⟨σ1, h1, _, _, hpg1, _, hloc, hnum⟩ := prod_cut_segment_afterLast P persistent r ch k σ hg
      cases Option.some.inj (hrun.symm.trans h1)
      first | (intro _; exact hpg1) | exact hloc | exact hnum
    | reset =>
      obtain ⟨σ1, h1, _, _, _, _, hloc, hnum⟩ := prod_cut_segment_reset P persistent r ch k σ hg
      cases Option.some.inj (hrun.symm.trans h1)
      first | (rintro (h | h) <;> cases h) | exact hloc | exact hnum

end
end VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
