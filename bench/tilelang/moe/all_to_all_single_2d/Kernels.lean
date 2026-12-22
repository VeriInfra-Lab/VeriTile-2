import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.TileLang.Scale.Mem
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Dist.Protocol.Basic
import VeriTile.Dist.FiniteRuns
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! TileScale `all_to_all_single_2d` (K-M.14, `#193`): verbatim `tilescale { ... }`
quotations of `all_to_all_single_2d_tilescale.py`, AST-checked §5.5 primitive lowerings,
hand-written S4 distributed transcription (`#1606` TileScale admission landed via #2375, but
there is no lowering from an admitted program to a `Dist.Launch`), `SoundLaunch`, and executable deterministic schedule runner.

Zero `open private`, zero staging imports, zero `CountingEdge`s. -/

namespace VeriTile.Bench.TileScaleAllToAllSingle2D
open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)

/-! ## 1. Verbatim `tilescale { ... }` quotations checked against `all_to_all_single_2d_tilescale.py` -/

/-- Verbatim `tilescale { ... }` quotation of `all_to_all_single_2d_send` from
`all_to_all_single_2d_tilescale.py`. Checked by `check_sources.py`. -/
def sendProgram : Program := tilescale {
  def all_to_all_single_2d_send(WORLD_SIZE, MAX_M, HIDDEN_DIM, NUM_SM, THREADS=128): {
    @T.prim_func def main(
      send_buf: T.Tensor((WORLD_SIZE * MAX_M, HIDDEN_DIM), "bfloat16"),
      recv_buf: T.Tensor((WORLD_SIZE * MAX_M, HIDDEN_DIM), "bfloat16"),
      input_splits: T.Tensor((WORLD_SIZE,), "int32"),
      sync_flags: T.Tensor((WORLD_SIZE,), "int32")
    ): {
      with T.Kernel(NUM_SM, threads=THREADS) as bx: {
        rank = T.get_rank();
        world_size = T.get_num_ranks();
        tx = T.get_thread_binding();
        for tgt_rank in T.serial(bx, world_size, NUM_SM): {
          input_row_start = T.alloc_var("int32");
          input_row_start = 0;
          for k in T.serial(tgt_rank): {
            input_row_start += input_splits[k]
          };
          n_rows = input_splits[tgt_rank];
          for row in T.serial(n_rows): {
            T.put_block(
              T.address_of(send_buf[input_row_start + row, 0]),
              T.address_of(recv_buf[rank * MAX_M + row, 0]),
              HIDDEN_DIM,
              dst_pe=tgt_rank
            )
          };
          T.sync_threads();
          if tx == 0: {
            T.st(sync_flags[rank], 1, scope="sys", sem="release", dst_pe=tgt_rank)
          }
        }
      }
    };
    return main
  }
}

/-- Verbatim `tilescale { ... }` quotation of `cp_from_recv_buf` from
`all_to_all_single_2d_tilescale.py`. Checked by `check_sources.py`. -/
def recvProgram : Program := tilescale {
  def cp_from_recv_buf(WORLD_SIZE, MAX_M, HIDDEN_DIM, THREADS=128): {
    @T.prim_func def main(
      recv_buf: T.Tensor((WORLD_SIZE * MAX_M, HIDDEN_DIM), "bfloat16"),
      output: T.Tensor((WORLD_SIZE * MAX_M, HIDDEN_DIM), "bfloat16"),
      output_splits: T.Tensor((WORLD_SIZE,), "int32"),
      sync_flags: T.Tensor((WORLD_SIZE,), "int32"),
      done_flags: T.Tensor((WORLD_SIZE,), "int32")
    ): {
      with T.Kernel(WORLD_SIZE, threads=THREADS) as pid: {
        rank = T.get_rank();
        tx = T.get_thread_binding();
        if tx == 0: {
          T.wait_eq(sync_flags[pid], 1, scope="sys", semantics="acquire")
        };
        T.sync_threads();
        output_row_offset = T.alloc_var("int32");
        output_row_offset = 0;
        for k in T.serial(pid): {
          output_row_offset += output_splits[k]
        };
        n_rows = output_splits[pid];
        for row in T.serial(n_rows): {
          T.put_block(
            T.address_of(recv_buf[pid * MAX_M + row, 0]),
            T.address_of(output[output_row_offset + row, 0]),
            HIDDEN_DIM,
            dst_pe=-1
          )
        };
        T.sync_threads();
        if tx == 0: {
          T.st(done_flags[rank], 1, scope="sys", sem="release", dst_pe=pid);
          T.wait_eq(done_flags[pid], 1, scope="sys", semantics="acquire")
        }
      }
    };
    return main
  }
}

/-- Both verbatim `tilescale { ... }` quotations pass the E-TS5 noncoherent-load check. -/
theorem programs_noncoherent_ok :
    sendProgram.noncoherentLoadsAccepted = Bool.true ∧
    sendProgram.noncoherentViolations = [] ∧
    sendProgram.checkNoncoherentLoads = .ok () ∧
    recvProgram.noncoherentLoadsAccepted = Bool.true ∧
    recvProgram.noncoherentViolations = [] ∧
    recvProgram.checkNoncoherentLoads = .ok () := by
  decide +kernel

/-! ## 2. AST inspection & §5.5 primitive lowering ties (`Scale.Comm` / `Scale.Mem`) -/

/-- Fuel-bounded structural traversal of statement-level `(callee, args)` invocations,
so kernel reduction (`decide +kernel` / `rfl`) evaluates directly on parsed `Program`s. -/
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

/-- Extract all statement-level `T.*` calls from a `Program`. -/
def programInvokes : Program → List (Name × List Argument)
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body.flatMap (collectStmtFuel 16)
  | ⟨_, _, _, .direct proc⟩ => proc.body.flatMap (collectStmtFuel 16)

/-- Look up a string-valued keyword argument in a parsed call's argument list. -/
def kwString? (key : Name) (args : List Argument) : Option String :=
  args.findSome? fun
    | .keyword k (.string s) => if k == key then some s else none
    | _ => none

/-- Lower a parsed `T.st` invocation through `Scale.Mem.lower .tileScale71e7145 .st`. -/
def lowerParsedSt (args : List Argument) (a : Args) : Option Instance := do
  let sc ← kwString? `scope args
  let sm ← kwString? `sem args
  Mem.lower .tileScale71e7145 .st sc sm a

/-- Lower a parsed `T.wait_eq` invocation through `Scale.Comm.lowerWait .eq`. -/
def lowerParsedWaitEq (args : List Argument) (a : Args) : Option Instance := do
  let sc ← kwString? `scope args
  let sm ← kwString? `semantics args
  Comm.lowerWait .eq sc sm a

/-- `sendProgram` contains the exact statement-level TileScale calls
`T.put_block`, `T.sync_threads`, and `T.st(..., scope="sys", sem="release", ...)`. -/
theorem sendProgram_calls_shape :
    (programInvokes sendProgram).map Prod.fst = [`T.put_block, `T.sync_threads, `T.st] := by
  decide +kernel

/-- `recvProgram` contains the exact statement-level TileScale calls
`T.wait_eq`, `T.sync_threads`, `T.put_block`, `T.sync_threads`, `T.st`, and `T.wait_eq`. -/
theorem recvProgram_calls_shape :
    (programInvokes recvProgram).map Prod.fst =
      [`T.wait_eq, `T.sync_threads, `T.put_block, `T.sync_threads, `T.st, `T.wait_eq] := by
  decide +kernel

/-- The parsed `T.st` calls in `sendProgram` and `recvProgram` lower through
`Scale.Mem.lower .tileScale71e7145 .st` to system-scope release stores, and the parsed
`T.wait_eq` calls in `recvProgram` lower through `Scale.Comm.lowerWait .eq` to
system-scope acquire waits. -/
theorem parsed_sync_calls_lower (flag : Addr) (issuer : Agent) :
    let stArgs : Args := { issuer, cells := [flag], src := [], dst := [], word := flag, value := 1 }
    let waitArgs : Args := { issuer, cells := [], src := [], dst := [], word := flag, value := 1 }
    ((programInvokes sendProgram).filter (·.1 == `T.st)).map (fun p => lowerParsedSt p.2 stArgs) =
      [some (.lanes [[.access .store flag (.atomic .sys .release)]])] ∧
    ((programInvokes recvProgram).filter (·.1 == `T.st)).map (fun p => lowerParsedSt p.2 stArgs) =
      [some (.lanes [[.access .store flag (.atomic .sys .release)]])] ∧
    ((programInvokes recvProgram).filter (·.1 == `T.wait_eq)).map
        (fun p => lowerParsedWaitEq p.2 waitArgs) =
      [some (.events [.wait (.word flag) .eq 1 (.atomic .sys .acquire)]),
       some (.events [.wait (.word flag) .eq 1 (.atomic .sys .acquire)])] := by
  refine ⟨?_, ?_, ?_⟩ <;> rfl

/-- `T.put_block` lowers through `Rows.TileScale.«put_block»` (`Scale.Comm.copy_lane_eq_ld_st`)
to plain per-cell load then store accesses (W1). -/
theorem put_block_lowers_to_plain_ld_st (x : Args) (h : x.src.length = x.dst.length) :
    Rows.TileScale.«put_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st Rows.TileScale.«put_block» (by simp [Comm.copyRows]) x h).1

/-- System-scope `T.st` release and `T.wait_eq` acquire form a `SyncEdge` across arbitrary
agents (including distinct ranks) and arbitrary `ShmemReach`. -/
theorem sys_st_wait_syncEdge (reach : ShmemReach) (p flag : Addr) (sender receiver : Agent) :
    SyncEdge reach p
      (sender, .access .store flag (.atomic .sys .release))
      (receiver, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) :=
  ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- Negative control on scope: GPU-scope `T.st` release and `T.wait_eq` acquire form NO
`SyncEdge` across distinct ranks (`sender.rankOf ≠ receiver.rankOf`). -/
theorem gpu_st_wait_crossRank_no_syncEdge (reach : ShmemReach) (p flag : Addr)
    {sender receiver : Agent} (hne : sender.rankOf ≠ receiver.rankOf) :
    ¬ SyncEdge reach p
      (sender, .access .store flag (.atomic .gpu .release))
      (receiver, .wait (.word flag) .eq 1 (.atomic .gpu .acquire)) := by
  rintro ⟨c, m, m', hr, ha, hp⟩
  simp [Event.releaseOf?, AccessKind.writes] at hr
  simp [Event.acquireOf?] at ha
  rcases hr with ⟨rfl, rfl⟩
  rcases ha with ⟨_, rfl⟩
  simp [Mode.Pairs, Scope.covers, hne] at hp

/-! ## 3. Layout, S7 `AllToAllV` specification, and geometry (matching D1) -/

/-- Exclusive prefix sum `∑_{k < n} f k`. -/
def prefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => prefixSum f n + f n

theorem prefixSum_mono (f : Nat → Nat) : Monotone (prefixSum f) := by
  intro a b hab
  induction hab with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (Nat.le_add_right _ _)

/-- Geometry and variable-length split matrix matching D1's `Params`. -/
structure Params where
  W : Nat
  M : Nat
  H : Nat
  count : Fin W → Fin W → Nat

/-- Each per-peer chunk fits inside the symmetric receive slot capacity `MAX_M`. -/
def Params.FitsCapacity (p : Params) : Prop :=
  ∀ s d : Fin p.W, p.count s d ≤ p.M

/-- Exclusive row offset of rank `s`'s outgoing chunk for peer `d` in `send_buf`. -/
def Params.sendOffset (p : Params) (s d : Fin p.W) : Nat :=
  prefixSum (fun k => if h : k < p.W then p.count s ⟨k, h⟩ else 0) d.val

/-- Exclusive row offset of source `s`'s unpacked chunk in rank `d`'s compact `output`. -/
def Params.recvOffset (p : Params) (d s : Fin p.W) : Nat :=
  prefixSum (fun k => if h : k < p.W then p.count ⟨k, h⟩ d else 0) s.val

/-- Signed S7 `AllToAllLayout` for slotted `recv_buf`. -/
def Params.slottedLayout (p : Params) : AllToAllLayout p.W where
  count := p.count
  sendOffset := p.sendOffset
  recvOffset := fun _ s => s.val * p.M

/-- Signed S7 `AllToAllLayout` for compact `output`. -/
def Params.compactLayout (p : Params) : AllToAllLayout p.W where
  count := p.count
  sendOffset := p.sendOffset
  recvOffset := p.recvOffset

theorem Params.slottedLayout_wellFormed (p : Params) (cap : p.FitsCapacity) :
    p.slottedLayout.WellFormed :=
  AllToAllLayout.slotted_wellFormed p.slottedLayout p.M (fun _ _ => rfl) cap

theorem Params.compactLayout_wellFormed (p : Params) :
    p.compactLayout.WellFormed := by
  let boundary : Fin p.W → Fin (p.W + 1) → Nat := fun d k =>
    prefixSum (fun i => if h : i < p.W then p.count ⟨i, h⟩ d else 0) k.val
  refine AllToAllLayout.prefix_wellFormed p.compactLayout boundary ?_ ?_ ?_
  · intro d a b hab
    exact prefixSum_mono _ (Fin.le_iff_val_le_val.mp hab)
  · intro d s; rfl
  · intro s d
    change p.count s d ≤
      prefixSum (fun i => if h : i < p.W then p.count ⟨i, h⟩ d else 0) (s.val + 1) -
      prefixSum (fun i => if h : i < p.W then p.count ⟨i, h⟩ d else 0) s.val
    simp only [prefixSum, dif_pos s.isLt]
    exact Nat.le_of_eq (Nat.add_sub_cancel_left _ _).symm

/-- Real-valued dtype-erased BF16 tensor projection matching D1's S7 `AllToAllV`. -/
noncomputable def tensor {W H : Nat} (σ : DistState) (reg : RegionName) :
    Fin W → (Nat × Fin H) → ℝ :=
  fun r ij =>
    match (σ.cell ⟨.global r.val, reg, ij.1 * H + ij.2.val⟩).readAs .bf16 with
    | some (some x) => x
    | _ => 0

/-! ## 4. Hand-written S4 event-level transcription of TileScale `all_to_all_single_2d`

Because `#1606` (TileScale admission, landed via #2375) has no lowering to a `Dist.Launch`,
this section provides a
hand-written S4 `Launch` transcription of `sendProgram` and `recvProgram` whose
emissions match the §5.5 rows (`Rows.TileScale.put_block`, `Scale.Mem.lower .st`,
`Scale.Comm.lowerWait .eq`) event-for-event. TileScale peer operations use single-node
CUDA IPC/VMM mappings and never invoke NVSHMEM (E-TS1), so `reach := .global`. -/

/-- Symmetric regions allocated for TileScale `all_to_all_single_2d`.
`output` is local (non-symmetric) on each rank. -/
def isSymm : RegionName → Bool
  | "send_buf" | "recv_buf" | "sync_flags" | "done_flags" => Bool.true
  | _ => Bool.false

def sendAddr {W : Nat} (r : Fin W) (idx : Nat) : Addr := ⟨.global r.val, "send_buf", idx⟩
def recvAddr {W : Nat} (r : Fin W) (idx : Nat) : Addr := ⟨.global r.val, "recv_buf", idx⟩
def outAddr {W : Nat} (r : Fin W) (idx : Nat) : Addr := ⟨.global r.val, "output", idx⟩
def syncFlagAddr {W : Nat} (r s : Fin W) : Addr := ⟨.global r.val, "sync_flags", s.val⟩
def doneFlagAddr {W : Nat} (r s : Fin W) : Addr := ⟨.global r.val, "done_flags", s.val⟩

def Params.sendCell (p : Params) (s d : Fin p.W) (k : Nat) : Addr :=
  sendAddr s (p.sendOffset s d * p.H + k)

def Params.recvCell (p : Params) (s d : Fin p.W) (k : Nat) : Addr :=
  recvAddr d (s.val * p.M * p.H + k)

def Params.outCell (p : Params) (d s : Fin p.W) (k : Nat) : Addr :=
  outAddr d (p.recvOffset d s * p.H + k)

/-- Phase-1 sender CTA `(s, d)`: CTA `d` on rank `s` (`NUM_SM = W`). -/
def sendAgent (p : Params) (s d : Fin p.W) : Agent := .cta ⟨s.val, [d.val]⟩

/-- Phase-2 receiver CTA `(d, s)`: CTA `W + s` on rank `d`. -/
def recvAgent (p : Params) (d s : Fin p.W) : Agent := .cta ⟨d.val, [p.W + s.val]⟩

theorem sendAgent_ne_recvAgent (p : Params) (s d d' s' : Fin p.W) :
    sendAgent p s d ≠ recvAgent p d' s' := by
  intro h
  simp only [sendAgent, recvAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq] at h
  have := d.isLt
  omega

theorem sendAgent_inj {p : Params} {s₁ d₁ s₂ d₂ : Fin p.W}
    (h : sendAgent p s₁ d₁ = sendAgent p s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  simp only [sendAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem recvAgent_inj {p : Params} {d₁ s₁ d₂ s₂ : Fin p.W}
    (h : recvAgent p d₁ s₁ = recvAgent p d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [recvAgent, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true] at h
  exact ⟨Fin.ext h.1, Fin.ext (by omega)⟩

/-- Reflexivity of `Agent.within`. -/
theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Injectivity of `recvCell` under `FitsCapacity`. -/
theorem Params.recvCell_inj {p : Params} (cap : p.FitsCapacity)
    {s₁ d₁ s₂ d₂ : Fin p.W} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : p.recvCell s₁ d₁ k₁ = p.recvCell s₂ d₂ k₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ k₁ = k₂ := by
  simp only [recvCell, recvAddr, Addr.mk.injEq, Space.global.injEq] at heq
  rcases heq with ⟨hd, _, hoff⟩
  have hd' : d₁ = d₂ := Fin.ext hd
  subst hd'
  have h1 : k₁ < p.M * p.H := lt_of_lt_of_le hk₁ (Nat.mul_le_mul_right p.H (cap s₁ d₁))
  have h2 : k₂ < p.M * p.H := lt_of_lt_of_le hk₂ (Nat.mul_le_mul_right p.H (cap s₂ d₁))
  have hMH : 0 < p.M * p.H := Nat.lt_of_le_of_lt (Nat.zero_le _) h1
  have hdiv : s₁.val = s₂.val := by
    have hq := congrArg (· / (p.M * p.H)) hoff
    dsimp only at hq
    have ha1 : s₁.val * p.M * p.H + k₁ = p.M * p.H * s₁.val + k₁ := by ring
    have ha2 : s₂.val * p.M * p.H + k₂ = p.M * p.H * s₂.val + k₂ := by ring
    rw [ha1, ha2, Nat.mul_add_div hMH, Nat.mul_add_div hMH, Nat.div_eq_of_lt h1, Nat.div_eq_of_lt h2] at hq
    simpa using hq
  have hs' : s₁ = s₂ := Fin.ext hdiv
  subst hs'
  exact ⟨rfl, rfl, Nat.add_left_cancel hoff⟩

/-- Injectivity of `outCell` under `0 < H`. -/
theorem Params.outCell_inj {p : Params} (hH : 0 < p.H)
    {d₁ s₁ d₂ s₂ : Fin p.W} {k₁ k₂ : Nat}
    (hk₁ : k₁ < p.count s₁ d₁ * p.H) (hk₂ : k₂ < p.count s₂ d₂ * p.H)
    (heq : p.outCell d₁ s₁ k₁ = p.outCell d₂ s₂ k₂) :
    d₁ = d₂ ∧ s₁ = s₂ ∧ k₁ = k₂ := by
  simp only [outCell, outAddr, Addr.mk.injEq, Space.global.injEq] at heq
  rcases heq with ⟨hd, _, hoff⟩
  have hd' : d₁ = d₂ := Fin.ext hd
  subst hd'
  have hrow₁ : k₁ / p.H < p.count s₁ d₁ := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have hrow₂ : k₂ / p.H < p.count s₂ d₁ := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have hwf := p.compactLayout_wellFormed
  have hdiv : p.recvOffset d₁ s₁ + k₁ / p.H = p.recvOffset d₁ s₂ + k₂ / p.H := by
    have hq := congrArg (· / p.H) hoff
    dsimp only at hq
    rw [Nat.mul_comm (p.recvOffset d₁ s₁), Nat.mul_comm (p.recvOffset d₁ s₂),
      Nat.mul_add_div hH, Nat.mul_add_div hH] at hq
    exact hq
  have hs : s₁ = s₂ :=
    hwf d₁ s₁ s₂ (p.recvOffset d₁ s₁ + k₁ / p.H)
      ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hrow₁ _⟩
      ⟨by change p.recvOffset d₁ s₂ ≤ _; rw [hdiv]; exact Nat.le_add_right _ _,
       by change _ < p.recvOffset d₁ s₂ + p.count s₂ d₁; rw [hdiv]; exact Nat.add_lt_add_left hrow₂ _⟩
  subst hs
  exact ⟨rfl, rfl, Nat.add_left_cancel hoff⟩

/-- Launch synchronization mode: standard TileScale (`sys` release/acquire with `wait_eq`),
or one of the two negative-control variants (dropped `wait_eq`, or `gpu`-scope flags). -/
structure SyncConfig where
  flagScope : Scope := .sys
  dropSyncWait : Bool := Bool.false
  deriving DecidableEq

/-- Default TileScale synchronization config (`scope="sys"`, `wait_eq` enabled). -/
def defaultSyncConfig : SyncConfig := ⟨.sys, Bool.false⟩

/-- Negative-control config 1: `T.wait_eq(sync_flags[pid], 1, ...)` omitted. -/
def noWaitSyncConfig : SyncConfig := ⟨.sys, Bool.true⟩

/-- Negative-control config 2: `scope="gpu"` instead of `scope="sys"`. -/
def gpuScopeSyncConfig : SyncConfig := ⟨.gpu, Bool.false⟩

/-- Program counter for one TileScale CTA in the hand-written S4 transcription. -/
inductive PC where
  | sendLoad (s d k : Nat)
  | sendStore (s d k : Nat) (val : MemCell)
  | sendRelease (s d : Nat)
  | recvWaitSync (d s : Nat)
  | recvLoad (d s k : Nat)
  | recvStore (d s k : Nat) (val : MemCell)
  | recvReleaseDone (d s : Nat)
  | recvWaitDone (d s : Nat)
  | done

/-- Next-event transition for one agent in `launchCfg`. Every emission is a singleton group
matching `Rows.TileScale.put_block`, `Scale.Mem.lower .st`, or `Scale.Comm.lowerWait .eq`. -/
def stepNext (p : Params) (cfg : SyncConfig) (a : Agent) : PC → Next PC
  | .sendLoad s d k =>
    if hs : s < p.W then
      if hd : d < p.W then
        let sf : Fin p.W := ⟨s, hs⟩
        let df : Fin p.W := ⟨d, hd⟩
        if k < p.count sf df * p.H then
          .emitGroup ⟨a, .access .load (p.sendCell sf df k) .plain, .noValue⟩ [] fun vs =>
            match vs with
            | [some v] => .sendStore s d k v
            | _ => .done
        else
          .emitGroup ⟨a, .access .store (syncFlagAddr df sf) (.atomic cfg.flagScope .release),
            .store (.of .nat 1)⟩ [] fun _ => .done
      else .finish
    else .finish
  | .sendStore s d k val =>
    if hs : s < p.W then
      if hd : d < p.W then
        let sf : Fin p.W := ⟨s, hs⟩
        let df : Fin p.W := ⟨d, hd⟩
        .emitGroup ⟨a, .access .store (p.recvCell sf df k) .plain, .store val⟩ [] fun _ =>
          if k + 1 < p.count sf df * p.H then .sendLoad s d (k + 1) else .sendRelease s d
      else .finish
    else .finish
  | .sendRelease s d =>
    if hs : s < p.W then
      if hd : d < p.W then
        let sf : Fin p.W := ⟨s, hs⟩
        let df : Fin p.W := ⟨d, hd⟩
        .emitGroup ⟨a, .access .store (syncFlagAddr df sf) (.atomic cfg.flagScope .release),
          .store (.of .nat 1)⟩ [] fun _ => .done
      else .finish
    else .finish
  | .recvWaitSync d s =>
    if hd : d < p.W then
      if hs : s < p.W then
        let df : Fin p.W := ⟨d, hd⟩
        let sf : Fin p.W := ⟨s, hs⟩
        let afterWait : PC :=
          if 0 < p.count sf df * p.H then .recvLoad d s 0 else .recvReleaseDone d s
        .emitGroup ⟨a, .wait (.word (syncFlagAddr df sf)) .eq 1 (.atomic cfg.flagScope .acquire),
          .noValue⟩ [] fun _ => afterWait
      else .finish
    else .finish
  | .recvLoad d s k =>
    if hd : d < p.W then
      if hs : s < p.W then
        let df : Fin p.W := ⟨d, hd⟩
        let sf : Fin p.W := ⟨s, hs⟩
        .emitGroup ⟨a, .access .load (p.recvCell sf df k) .plain, .noValue⟩ [] fun vs =>
          match vs with
          | [some v] => .recvStore d s k v
          | _ => .done
      else .finish
    else .finish
  | .recvStore d s k val =>
    if hd : d < p.W then
      if hs : s < p.W then
        let df : Fin p.W := ⟨d, hd⟩
        let sf : Fin p.W := ⟨s, hs⟩
        .emitGroup ⟨a, .access .store (p.outCell df sf k) .plain, .store val⟩ [] fun _ =>
          if k + 1 < p.count sf df * p.H then .recvLoad d s (k + 1) else .recvReleaseDone d s
      else .finish
    else .finish
  | .recvReleaseDone d s =>
    if hd : d < p.W then
      if hs : s < p.W then
        let df : Fin p.W := ⟨d, hd⟩
        let sf : Fin p.W := ⟨s, hs⟩
        .emitGroup ⟨a, .access .store (doneFlagAddr sf df) (.atomic cfg.flagScope .release),
          .store (.of .nat 1)⟩ [] fun _ => .recvWaitDone d s
      else .finish
    else .finish
  | .recvWaitDone d s =>
    if hd : d < p.W then
      if hs : s < p.W then
        let df : Fin p.W := ⟨d, hd⟩
        let sf : Fin p.W := ⟨s, hs⟩
        .emitGroup ⟨a, .wait (.word (doneFlagAddr df sf)) .eq 1 (.atomic cfg.flagScope .acquire),
          .noValue⟩ [] fun _ => .done
      else .finish
    else .finish
  | .done => .finish

/-- Starting PC for each agent in `launchCfg`. -/
def startPC (p : Params) (cfg : SyncConfig) : Agent → Option PC
  | .cta ⟨r, [pid]⟩ =>
    if hr : r < p.W then
      if hp : pid < p.W then
        let sf : Fin p.W := ⟨r, hr⟩
        let df : Fin p.W := ⟨pid, hp⟩
        some (if 0 < p.count sf df * p.H then .sendLoad r pid 0 else .sendRelease r pid)
      else if hp2 : pid < 2 * p.W then
        let s := pid - p.W
        let hs : s < p.W := by omega
        let df : Fin p.W := ⟨r, hr⟩
        let sf : Fin p.W := ⟨s, hs⟩
        if cfg.dropSyncWait then
          some (if 0 < p.count sf df * p.H then .recvLoad r s 0 else .recvReleaseDone r s)
        else
          some (.recvWaitSync r s)
      else none
    else none
  | _ => none

/-- Parameterized S4 `Launch` for TileScale `all_to_all_single_2d`.
Uses `reach := .global` (TileScale peer operations are single-node CUDA IPC/VMM accesses
with no NVSHMEM events, E-TS1). -/
def launchCfg (p : Params) (cfg : SyncConfig) (w : CellWrites) : Launch PC where
  program a := ⟨fun _ => idleSegment a, fun pc _ => stepNext p cfg a pc⟩
  start := startPC p cfg
  symm := isSymm
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Standard TileScale `all_to_all_single_2d` S4 launch (`scope="sys"`, `wait_eq` enabled). -/
abbrev launch (p : Params) (w : CellWrites) : Launch PC :=
  launchCfg p defaultSyncConfig w

/-- Negative control 1: TileScale launch with `T.wait_eq(sync_flags[pid], 1, ...)` omitted. -/
abbrev noWaitLaunch (p : Params) (w : CellWrites) : Launch PC :=
  launchCfg p noWaitSyncConfig w

/-- Negative control 2: TileScale launch with `scope="gpu"` instead of `scope="sys"`. -/
abbrev gpuScopeLaunch (p : Params) (w : CellWrites) : Launch PC :=
  launchCfg p gpuScopeSyncConfig w

/-! ## 5. `SoundLaunch` for all `launchCfg` instances -/

private theorem idleSegment_sound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h _ _; cases h; rfl
  · intro s s' h; cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ hloc; refine ⟨rfl, rfl, fun u hu => ?_⟩
    cases hu; exact ⟨t, rfl, fun _ hp => False.elim hp, hloc⟩

private theorem stepNext_singleton {p : Params} {cfg : SyncConfig} {a : Agent} {pc : PC}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    (heq : stepNext p cfg a pc = .emitGroup h t k) : h.actor = a ∧ t = [] := by
  cases pc with
  | sendLoad s d idx =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · split at heq <;> cases heq <;> exact ⟨rfl, rfl⟩
      · cases heq
    · cases heq
  | sendStore s d idx val =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    · cases heq
  | sendRelease s d =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    · cases heq
  | recvWaitSync d s =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    · cases heq
  | recvLoad d s idx =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    · cases heq
  | recvStore d s idx val =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    · cases heq
  | recvReleaseDone d s =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    · cases heq
  | recvWaitDone d s =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact ⟨rfl, rfl⟩
      · cases heq
    · cases heq
  | done => cases heq

private theorem stepNext_no_barrier {p : Params} {cfg : SyncConfig} {a : Agent} {pc : PC}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    (heq : stepNext p cfg a pc = .emitGroup h t k) :
    (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
    (∀ tr, h.event ≠ .initiate tr) := by
  have hgoal : ∀ ev : Event,
      ((∃ k q m, ev = .access k q m) ∨ (∃ q cmp n m, ev = .wait (.word q) cmp n m)) →
      (∀ b, ev.bump? = some b → ¬ b.counter.IsBarrier) ∧
      (∀ c cmp n m, ev = .wait c cmp n m → ¬ c.IsBarrier) ∧
      (∀ tr, ev ≠ .initiate tr) := by
    rintro ev (⟨k', q, m, rfl⟩ | ⟨q, cmp, n, m, rfl⟩)
    · exact ⟨fun b hb => (by simp [Event.bump?] at hb),
        fun _ _ _ _ hw => (by cases hw),
        fun _ hi => (by cases hi)⟩
    · exact ⟨fun b hb => (by simp [Event.bump?] at hb),
        fun _ _ _ _ hw => (by cases hw; simp [Counter.IsBarrier]),
        fun _ hi => (by cases hi)⟩
  apply hgoal h.event
  cases pc with
  | sendLoad s d idx =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · split at heq <;> cases heq <;> exact Or.inl ⟨_, _, _, rfl⟩
      · cases heq
    · cases heq
  | sendStore s d idx val =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact Or.inl ⟨_, _, _, rfl⟩
      · cases heq
    · cases heq
  | sendRelease s d =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact Or.inl ⟨_, _, _, rfl⟩
      · cases heq
    · cases heq
  | recvWaitSync d s =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact Or.inr ⟨_, _, _, _, rfl⟩
      · cases heq
    · cases heq
  | recvLoad d s idx =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact Or.inl ⟨_, _, _, rfl⟩
      · cases heq
    · cases heq
  | recvStore d s idx val =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact Or.inl ⟨_, _, _, rfl⟩
      · cases heq
    · cases heq
  | recvReleaseDone d s =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact Or.inl ⟨_, _, _, rfl⟩
      · cases heq
    · cases heq
  | recvWaitDone d s =>
    simp only [stepNext] at heq
    split at heq
    · split at heq
      · cases heq; exact Or.inr ⟨_, _, _, _, rfl⟩
      · cases heq
    · cases heq
  | done => cases heq

private def LaunchLocalInv (_p : Params) (_cfg : SyncConfig) (s : Config PC) : Prop :=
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
  (∀ x ∈ s.history, ∀ a, x.program? = some a → ∃ c, a = .cta c)

private theorem LaunchLocalInv.init {p : Params} {cfg : SyncConfig} {w : CellWrites} (s : DistState) :
    LaunchLocalInv p cfg ((launchCfg p cfg w).initial s) := by
  refine ⟨fun a h t k hp => ?_, by simp [Launch.initial], by simp [Launch.initial],
    rfl, by simp [Launch.initial]⟩
  simp only [Launch.initial, launchCfg] at hp
  cases hs : startPC p cfg a <;> simp [hs] at hp

private theorem startPC_isCta {p : Params} {cfg : SyncConfig} {a : Agent} {pc : PC}
    (h : startPC p cfg a = some pc) : ∃ c, a = .cta c := by
  cases a with
  | cta c => exact ⟨c, rfl⟩
  | _ => simp [startPC] at h

private theorem LaunchLocalInv.step {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {s u : Config PC} {c : Choice}
    (inv : LaunchLocalInv p cfg s) (hcta : ∀ a, (s.pc a).isSome → ∃ k, a = .cta k)
    (mv : VeriTile.Dist.step (launchCfg p cfg w) s c u) :
    LaunchLocalInv p cfg u ∧ (∀ a, (u.pc a).isSome → ∃ k, a = .cta k) := by
  rcases inv with ⟨hwait, hown, hnobar, hpend, hhistCta⟩
  cases mv with
  | @segment a pc seg mem atPC segEq =>
    have hactCta : ∃ k, a = .cta k := hcta a (by simp [atPC])
    refine ⟨⟨fun b h t k hp => ?_, fun x hx b hpb => ?_, fun x hx e he => ?_,
      hpend, fun x hx b hpb => ?_⟩, fun b hb => ?_⟩
    · by_cases hba : b = a
      · subst hba
        simp only [Function.update_self] at hp
        cases hnx : stepNext p cfg b pc <;> simp [launchCfg, hnx, Next.cursor] at hp
        rcases hp with ⟨rfl, rfl, rfl⟩
        have hs := stepNext_singleton hnx
        have hnb := stepNext_no_barrier hnx
        exact ⟨hs.1, hs.2, hnb.1, hnb.2.1, hnb.2.2⟩
      · simp only [Function.update_of_ne hba] at hp
        exact hwait b h t k hp
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hown x hx b hpb
      · simp only [launchCfg, idleSegment] at segEq
        subst segEq
        simp only [Occurrence.program?, Option.some.injEq] at hpb
        subst hpb; rfl
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hnobar x hx e he
      · simp [Occurrence.event?] at he
    · simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hhistCta x hx b hpb
      · simp only [launchCfg, idleSegment] at segEq
        subst segEq
        simp only [Occurrence.program?, Option.some.injEq] at hpb
        subst hpb; exact hactCta
    · by_cases hba : b = a
      · subst hba; exact hactCta
      · simp only [Function.update_of_ne hba] at hb
        exact hcta b hb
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
        refine ⟨⟨fun b h' t' k' hp => ?_, fun x hx b hpb => ?_, fun x hx e he => ?_,
          hpend', fun x hx b hpb => ?_⟩, fun b hb => ?_⟩
        · by_cases hba : b = a
          · subst hba; simp at hp
          · simp only [Function.update_of_ne hba] at hp
            exact hwait b h' t' k' hp
        · simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hown x hx b hpb
          · simp only [Occurrence.program?, Option.some.injEq] at hpb
            subst hpb; exact hact
        · simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hnobar x hx e he
          · simp only [Occurrence.event?, Option.some.injEq] at he
            subst he; exact ⟨hnb1, hnb2⟩
        · simp only [List.mem_append, List.mem_singleton] at hx
          rcases hx with hx | rfl
          · exact hhistCta x hx b hpb
          · simp only [Occurrence.program?, Option.some.injEq] at hpb
            subst hpb; exact hactCta
        · by_cases hba : b = a
          · subst hba; exact hactCta
          · simp only [Function.update_of_ne hba] at hb
            exact hcta b hb
  | @deliver pre post o b old outstanding =>
    rw [hpend] at outstanding
    simp at outstanding

private theorem LaunchLocalInv.run {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {s : DistState} {sched : Schedule} {f : Config PC}
    (run : Run (launchCfg p cfg w) ((launchCfg p cfg w).initial s) sched f) :
    LaunchLocalInv p cfg f := by
  suffices h : LaunchLocalInv p cfg f ∧ (∀ a, (f.pc a).isSome → ∃ k, a = .cta k) from h.1
  have hinit : LaunchLocalInv p cfg ((launchCfg p cfg w).initial s) ∧
      (∀ a, (((launchCfg p cfg w).initial s).pc a).isSome → ∃ k, a = .cta k) := by
    refine ⟨LaunchLocalInv.init s, fun a ha => ?_⟩
    simp only [Launch.initial, launchCfg] at ha
    cases hs : startPC p cfg a with
    | none => simp [hs] at ha
    | some pc => exact startPC_isCta hs
  generalize h0 : (launchCfg p cfg w).initial s = c0 at run hinit
  clear h0
  induction run with
  | nil => exact hinit
  | cons first _ ih => exact ih (LaunchLocalInv.step hinit.1 hinit.2 first)

/-- `SoundLaunch` holds for `launchCfg` across all parameters, sync configs, and `CellWrites`. -/
theorem launchCfg_sound (p : Params) (cfg : SyncConfig) (w : CellWrites) :
    SoundLaunch (launchCfg p cfg w) where
  localNext a _ _ _ _ _ := rfl
  footprints a _ := idleSegment_sound a
  pidLength a c hs hc := by
    cases a with
    | cta k =>
      simp only [Agent.cta?, Option.some.injEq] at hc
      subst hc
      cases k with
      | mk r pid =>
        cases pid with
        | nil => simp [launchCfg, startPC] at hs
        | cons x xs =>
          cases xs with
          | nil => rfl
          | cons _ _ => simp [launchCfg, startPC] at hs
    | rank _ => simp [Agent.cta?] at hc
    | group _ _ => simp [launchCfg, startPC] at hs
    | thread _ _ _ => simp [launchCfg, startPC] at hs
  groups a pc _ h t k heq := by
    obtain ⟨rfl, rfl⟩ := stepNext_singleton heq
    exact ⟨Or.inl rfl, fun x hx => by
      simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _⟩
  nestedPath s sched f run x hx y hy a hxa hya := by
    have inv := LaunchLocalInv.run run
    rw [inv.2.1 x hx a hxa, inv.2.1 y hy a hya]
    exact Or.inl (agent_within_self _)
  uniqueThreadPath s sched f run x hx _ _ c g t hxt _ a _ hxa _ := by
    have inv := LaunchLocalInv.run run
    have hown := inv.2.1 x hx a hxa
    obtain ⟨k, rfl⟩ := inv.2.2.2.2 x hx a hxa
    rw [hown] at hxt; cases hxt
  rosters s sched f run := by
    have inv := LaunchLocalInv.run run
    intro pre x post htr c hbar
    have hxtr : x ∈ f.trace := by rw [htr]; simp
    simp only [Machine.trace, List.mem_filterMap] at hxtr
    obtain ⟨occ, hocc, hev⟩ := hxtr
    obtain ⟨hnb1, hnb2⟩ := inv.2.2.1 occ hocc x hev
    exact ⟨fun b hb hbc => (hnb1 b hb (hbc ▸ hbar)).elim,
      fun cmp n m members hw _ => (hnb2 c cmp n m hw hbar).elim⟩

/-! ## 6. Concrete deterministic schedule interpreter (`execSchedule`)

Runs any concrete schedule of `launchCfg` step-by-step and constructs a genuine
`VeriTile.Dist.Run` directly in VeriTile's distributed semantics. -/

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

/-- Boolean accessibility check for global-address accesses. -/
def globalAccessible (a : Agent) (addr : Addr) : Bool :=
  match addr.space with
  | .global r => decide (r = a.rankOf) || isSymm addr.region
  | _ => Bool.false

theorem globalAccessible_sound {a : Agent} {addr : Addr}
    (h : globalAccessible a addr = Bool.true) : AccessibleAt isSymm a addr := by
  unfold AccessibleAt
  cases hsp : addr.space with
  | global r =>
    simp only [globalAccessible, hsp, Bool.or_eq_true, decide_eq_true_eq] at h
    exact ⟨by cases a <;> simp [Accessible], h⟩
  | _ => simp [globalAccessible, hsp] at h

/-- One deterministic scheduler action in the executable interpreter: either advance an
agent's idle segment or fire its waiting singleton event. -/
inductive StepAct where
  | seg (a : Agent)
  | fire (a : Agent)

/-- Run a single `StepAct` on `launchCfg`. -/
noncomputable def execStep (p : Params) (cfg : SyncConfig) (w : CellWrites)
    (c : Config PC) (act : StepAct) : Option (Config PC) :=
  match act with
  | .seg a =>
    match c.pc a with
    | some (.ready pc) =>
      some {
        mem := c.mem
        history := c.history ++ [.segment a ∅ ∅]
        pending := c.pending
        pc := Function.update c.pc a ((stepNext p cfg a pc).cursor)
      }
    | _ => none
  | .fire a =>
    match c.pc a with
    | some (.waiting h [] k) =>
      if h.actor == a then
        match h.event, h.data with
        | .access .load addr .plain, .noValue =>
          if globalAccessible a addr then
            let v := c.mem.cell addr
            some {
              mem := c.mem
              history := c.history ++ [.issued a h]
              pending := c.pending
              pc := Function.update c.pc a (some (.ready (k [some v])))
            }
          else none
        | .access .store addr _, .store v =>
          if globalAccessible a addr then
            some {
              mem := w.put c.mem addr v
              history := c.history ++ [.issued a h]
              pending := c.pending
              pc := Function.update c.pc a (some (.ready (k [none])))
            }
          else none
        | .wait (.word addr) .eq n _, .noValue =>
          if globalAccessible a addr then
            match (c.mem.cell addr).readAs .nat with
            | some old =>
              if old == n then
                some {
                  mem := c.mem
                  history := c.history ++ [.issued a h]
                  pending := c.pending
                  pc := Function.update c.pc a (some (.ready (k [some (.of .nat old)])))
                }
              else none
            | none => none
          else none
        | _, _ => none
      else none
    | _ => none

/-- Run a list of `StepAct`s sequentially in the interpreter. -/
noncomputable def execSchedule (p : Params) (cfg : SyncConfig) (w : CellWrites)
    (c : Config PC) : List StepAct → Option (Config PC)
  | [] => some c
  | act :: rest =>
    match execStep p cfg w c act with
    | some c' => execSchedule p cfg w c' rest
    | none => none

/-- Map a `StepAct` list to a `VeriTile.Dist.Schedule`. -/
def toDistSchedule : List StepAct → Schedule
  | [] => []
  | .seg a :: rest => .agent a :: toDistSchedule rest
  | .fire a :: rest => .agent a :: toDistSchedule rest

/-- Every `execStep` success corresponds to a genuine `VeriTile.Dist.step` of `launchCfg`. -/
theorem execStep_sound {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {c c' : Config PC} {act : StepAct}
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hstep : execStep p cfg w c act = some c') :
    VeriTile.Dist.step (launchCfg p cfg w) c
      (match act with | .seg a | .fire a => .agent a) c' ∧
    c'.pending = [] ∧ NoInitiates c'.history := by
  cases act with
  | seg a =>
    simp only [execStep] at hstep
    cases hpc : c.pc a with
    | none => simp [hpc] at hstep
    | some cur =>
      cases cur with
      | waiting _ _ _ => simp [hpc] at hstep
      | ready pc =>
        simp only [hpc, Option.some.injEq] at hstep
        subst hstep
        refine ⟨VeriTile.Dist.step.segment (seg := idleSegment a) hpc rfl rfl
          (fun _ hp => by simp [idleSegment] at hp) rfl, hpend, ?_⟩
        intro x hx b t hev
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hno x hx b t hev
        · simp [Occurrence.event?] at hev
  | fire a =>
    simp only [execStep] at hstep
    cases hpc : c.pc a with
    | none => simp [hpc] at hstep
    | some cur =>
      cases cur with
      | ready _ => simp [hpc] at hstep
      | waiting h tail k =>
        cases tail with
        | cons _ _ => simp [hpc] at hstep
        | nil =>
          simp only [hpc] at hstep
          split at hstep
          · rename_i hactEq
            have hact : h.actor = a := by simpa using hactEq
            have hnoPendFence : ¬ PendingFence c.toMachine h := by
              rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;> simp [hpend] at hold
            have hnoInf : ∀ k' q m, (k', q, m) ∈ h.event.accesses →
                ¬ InFlight c.toMachine.trace q :=
              fun _ q _ _ => not_inFlight_of_noInitiates hno q
            cases h with
            | mk actor ev data =>
              simp only at hact
              subst hact
              cases ev with
              | access kind addr mode =>
                cases kind with
                | load =>
                  cases mode with
                  | plain =>
                    cases data with
                    | noValue =>
                      simp only at hstep
                      split at hstep
                      · rename_i hga
                        simp only [Option.some.injEq] at hstep
                        subst hstep
                        have hacc : (Event.access .load addr .plain).AccessibleBy isSymm actor := by
                          intro k' q m hmem
                          simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
                          rcases hmem with ⟨_, rfl, _⟩
                          exact globalAccessible_sound hga
                        refine ⟨VeriTile.Dist.step.fire hpc
                          (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
                          (.cons hacc hnoInf hnoPendFence (.load actor addr .plain) (.nil _)),
                          hpend, ?_⟩
                        intro x hx b t hev
                        simp only [List.mem_append, List.mem_singleton] at hx
                        rcases hx with hx | rfl
                        · exact hno x hx b t hev
                        · simp [Occurrence.event?] at hev
                      · simp at hstep
                    | _ => simp at hstep
                  | _ => simp at hstep
                | store =>
                  cases data with
                  | store v =>
                    simp only at hstep
                    split at hstep
                    · rename_i hga
                      simp only [Option.some.injEq] at hstep
                      subst hstep
                      have hacc : (Event.access .store addr mode).AccessibleBy isSymm actor := by
                        intro k' q m hmem
                        simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
                        rcases hmem with ⟨_, rfl, _⟩
                        exact globalAccessible_sound hga
                      refine ⟨VeriTile.Dist.step.fire hpc
                        (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
                        (.cons hacc hnoInf hnoPendFence (.store actor addr mode v) (.nil _)),
                        hpend, ?_⟩
                      intro x hx b t hev
                      simp only [List.mem_append, List.mem_singleton] at hx
                      rcases hx with hx | rfl
                      · exact hno x hx b t hev
                      · simp [Occurrence.event?] at hev
                    · simp at hstep
                  | _ => simp at hstep
                | update => simp at hstep
              | wait ctr cmp n mode =>
                cases ctr with
                | word addr =>
                  cases cmp with
                  | eq =>
                    cases data with
                    | noValue =>
                      simp only at hstep
                      split at hstep
                      · rename_i hga
                        cases hread : (c.mem.cell addr).readAs .nat with
                        | none => simp [hread] at hstep
                        | some old =>
                          simp only [hread] at hstep
                          split at hstep
                          · rename_i heq
                            have holdEq : old = n := by simpa using heq
                            simp only [Option.some.injEq] at hstep
                            subst hstep
                            have hacc : (Event.wait (.word addr) .eq n mode).AccessibleBy isSymm actor := by
                              intro k' q m hmem
                              simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
                              rcases hmem with ⟨_, rfl, _⟩
                              exact globalAccessible_sound hga
                            have hfire : Fire (launchCfg p cfg w) c.toMachine
                                ⟨actor, .wait (.word addr) .eq n mode, .noValue⟩
                                c.mem c.pending (some (.of .nat old)) :=
                              .wait actor (.word addr) .eq n mode old
                                (by simp [Machine.count?, hread]) (by simp [Cmp.holds, holdEq])
                            refine ⟨VeriTile.Dist.step.fire hpc
                              (fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _)
                              (.cons hacc hnoInf hnoPendFence hfire (.nil _)),
                              hpend, ?_⟩
                            intro x hx b t hev
                            simp only [List.mem_append, List.mem_singleton] at hx
                            rcases hx with hx | rfl
                            · exact hno x hx b t hev
                            · simp [Occurrence.event?] at hev
                          · simp at hstep
                      · simp at hstep
                    | _ => simp at hstep
                  | _ => simp at hstep
                | _ => simp at hstep
              | _ => simp at hstep
          · simp at hstep

/-- Every `execSchedule` success from `c` yields a genuine `VeriTile.Dist.Run`. -/
theorem execSchedule_sound {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {c final : Config PC} {acts : List StepAct}
    (hpend : c.pending = []) (hno : NoInitiates c.history)
    (hexec : execSchedule p cfg w c acts = some final) :
    Run (launchCfg p cfg w) c (toDistSchedule acts) final := by
  induction acts generalizing c with
  | nil =>
    simp only [execSchedule, Option.some.injEq] at hexec
    subst hexec
    exact .nil _
  | cons act rest ih =>
    simp only [execSchedule] at hexec
    cases h1 : execStep p cfg w c act with
    | none => simp [h1] at hexec
    | some c' =>
      simp only [h1] at hexec
      obtain ⟨hstep, hpend', hno'⟩ := execStep_sound hpend hno h1
      cases act <;> exact .cons hstep (ih hpend' hno' hexec)

/-- Corollary starting directly from `Launch.initial init`. -/
theorem execSchedule_run {p : Params} {cfg : SyncConfig} {w : CellWrites}
    {init : DistState} {acts : List StepAct} {final : Config PC}
    (hexec : execSchedule p cfg w ((launchCfg p cfg w).initial init) acts = some final) :
    Run (launchCfg p cfg w) ((launchCfg p cfg w).initial init)
      (toDistSchedule acts) final :=
  execSchedule_sound rfl (by simp [NoInitiates, Launch.initial]) hexec

#axiomsClean programs_noncoherent_ok
#axiomsClean sendProgram_calls_shape
#axiomsClean recvProgram_calls_shape
#axiomsClean parsed_sync_calls_lower
#axiomsClean put_block_lowers_to_plain_ld_st
#axiomsClean sys_st_wait_syncEdge
#axiomsClean gpu_st_wait_crossRank_no_syncEdge
#axiomsClean launchCfg_sound
#axiomsClean execSchedule_run

end VeriTile.Bench.TileScaleAllToAllSingle2D
