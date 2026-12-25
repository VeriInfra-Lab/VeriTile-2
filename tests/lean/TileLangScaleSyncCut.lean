import VeriTile.TileLang
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! #2804 F5. The `T.sync_threads()` cut arm of the TileScale cursor on DeepEP sites.

- **Positive, K23 `DD:87`.** The statements `DD:87`–`DD:99` of `notify_dispatch_main` at
  TileScale `9ba8a605` (the barrier, the copy `DD:91`, the clears `DD:94`–`DD:97` and the
  block barrier `DD:99`), quoted as a `tilescale` body. The enclosing `if bx == 0:` branch
  is left out, since a nested site is F7a. For thread 5 of a 128-thread block, the cursor
  cuts at `DD:87` with an empty prefix, issues the D8 arrival, then the D8 return at
  threshold 128, and continues with `DD:91`. The events are D8's; at TileScale
  `9ba8a605` the memory order of `DD:87`, `DD:114` and `DC:237` rests on the
  registered assumption A5 (a), not on documented D8.
- **Positive, second call.** At phase 3 the return threshold is `2 * 128`, as the K22
  plan needs for the second inserted barrier.
- **Refusals.** The named call of K25 `DD:410` is refused by name (DL-110); a cursor
  without the block thread count and a CTA agent are refused.
- **Mutation.** The arrival and the return of one call are different events, so a cut that
  issued the return twice or skipped the arrival would fail `dd87_round`. -/

namespace VeriTile.Tests.TileLangScaleSyncCut
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

/-- `DD:87`–`DD:99`, with the kernel signature cut down to the tensors these lines use. -/
def dd87Program : Program := tilescale {
  def notify_dispatch_kernel(num_ranks, num_channels): {
    @T.prim_func def notify_dispatch_main(per_rank_buffer: T.Tensor((num_ranks, num_ranks), "int32"), barrier_signal: T.Tensor((num_ranks,), "int32"), rank_prefix_matrix: T.Tensor((num_ranks, num_ranks), "int32"), channel_start_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_end_offset: T.Tensor([num_channels, num_ranks], "int32"), channel_head_idx: T.Tensor([num_channels, num_ranks], "int32"), channel_tail_idx: T.Tensor([num_channels, num_ranks], "int32")): {
      with T.Kernel(num_ranks + 1, threads=128) as bx: {
        T.sync_threads();
        T.copy(per_rank_buffer, rank_prefix_matrix);
        T.clear(channel_start_offset);
        T.clear(channel_end_offset);
        T.clear(channel_head_idx);
        T.clear(channel_tail_idx);
        T.barrier_blocks(barrier_signal)
      }
    };
    return notify_dispatch_main
  }
}

def dd87Body : List Statement :=
  match dd87Program.definition with
  | .factory _ _ ⟨_, _, [.kernel _ _ body]⟩ _ => body
  | _ => []

theorem dd87Body_head : dd87Body.head? = some Cursor.syncThreads := by rfl

/-- K25 `DD:410`. -/
def dd410 : Statement :=
  .invoke `T.sync_threads [.pos (.ident `responsible_rank), .pos (.ident `num_threads_per_rank)]

private def cta : Cta := ⟨0, [1]⟩

def ctx : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, 5)⟩

private def thread : Agent := .thread cta 0 5

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

/-- The launch binds `threads=128` once. -/
def input : Expr.Frame :=
  { memory := .single default, names := [(SyncCut.threadsName, .integer 128)], fixed := [],
    floats := none }

def pc : Cursor := Cursor.start input dd87Body

theorem pc_rest : pc.rest = Cursor.syncThreads :: dd87Body.tail := by rfl

/-- **K23 `DD:87`.** Arrival, an empty segment, the return at threshold 128, then `DD:91`. -/
theorem dd87_round :
    ∃ k1, pc.cutAfter ctx layout input = .ok (.emitGroup
        ⟨thread, .bump ⟨SyncCut.phaseObject cta 128, .add, 1, .atomic .cta .release⟩, .noValue⟩ [] k1) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) = .ok (.emitGroup
          ⟨thread, .wait (SyncCut.phaseObject cta 128) .ge 128 (.atomic .cta .acquire), .noValue⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = dd87Body.tail := by
  obtain ⟨k1, h1, hk⟩ := Cursor.syncThreads_round (m := 0) (layout := layout) (g := 0) (t := 5)
    (ctx := ctx) (p := pc) (f := input) rfl rfl pc_rest rfl rfl
  rw [Cursor.half_even] at h1
  refine ⟨k1, h1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, hw⟩ := hk vs
  refine ⟨p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, h2, hk2⟩ := hw σ
  rw [Cursor.half_odd] at h2
  refine ⟨k2, h2, fun ws => ?_⟩
  obtain ⟨p2, hp2, htodo, -⟩ := hk2 ws
  exact ⟨p2, hp2, htodo⟩

theorem dd87_tail : dd87Body.tail.head? =
    some (.invoke `T.copy [.pos (.ident `per_rank_buffer), .pos (.ident `rank_prefix_matrix)]) := by
  rfl

/-- The second call of a thread returns at `2 * threads`. -/
example : (match (Cursor.start {input with names := (SyncCut.phaseName, .integer 3) :: input.names}
      []).resolveCut Cursor.syncThreads thread layout with
    | .ok (.emitGroup e [] _) => some e.event
    | _ => none) = some (.wait (SyncCut.phaseObject cta 128) .ge 256 (.atomic .cta .acquire)) := by
  rfl

/-! ## Refusals -/

/-- **K25 `DD:410`** is refused by name (DL-110). -/
example : pc.resolveCut dd410 thread layout = .error "named sync_threads has no signed reading" :=
  Cursor.resolveCut_namedSync _ _ _ _ _

example : (Cursor.start {input with names := []} []).resolveCut Cursor.syncThreads thread layout =
    .error "sync_threads needs the block thread count" := by rfl

example : pc.resolveCut Cursor.syncThreads (.cta cta) layout =
    .error "sync_threads needs a thread agent" := by rfl

/-- The mutation that the round theorem rules out: one call's arrival is not its return. -/
example : SyncCut.half cta 128 0 ≠ SyncCut.half cta 128 1 := by decide

#axiomsClean VeriTile.TileLang.Scale.SyncCut.blockEvent_eq
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveBlockBarrier_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.syncThreads_round
#axiomsClean VeriTile.TileLang.Scale.Cursor.barrierNext_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCut_namedSync
#axiomsClean VeriTile.Tests.TileLangScaleSyncCut.dd87_round

end VeriTile.Tests.TileLangScaleSyncCut
