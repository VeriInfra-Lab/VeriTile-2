-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,573-619
-- Licence: MIT
-- Changes: run the compiled complete a2a consumer and the repaired elected producer branches at their source cuts
import bench.dist.moe.moe_reduce_rs.Proofs.RepairedProducers
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! First part of the source-level D4 consumer obligations (#187): the complete
`reduce_topk_reduce_scatter_a2a_intra_node_kernel` (`Kernels.a2aConsumerBody`,
pin 573-619, with the three edits documented there), and the publication chain
from the repaired producers' counter updates to the consumer's chunk-ready wait.

- `consumer_first_event`: on a 2-rank launch with one consumer CTA per rank,
  the compiled consumer's first event is the GPU-acquire `EQ 1` wait on its own
  rank's `gemm_done_flag[0]` (pin 583). No event of the consumer precedes it.
- `publication_chain`: in either repaired producer (`keep`) and either arrival
  order (`swap`), the four source emissions (first counter update, last counter
  update, last CTA's ready store, consumer wait) form a signed `HB` chain from the
  first producer CTA's counter update to the consumer's wait, on every payload
  address, provided each acquire reads from the preceding release.

Scope: the history is a projection of source emissions, not a launch run; the
chunk loop body after the wait (top-k sum and peer stores), the cooperative grid
barrier, K11 and the host `torch.sum` are not yet executed here. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
noncomputable section
set_option maxRecDepth 20000

/-- The compiled complete consumer at `num_ranks = 2`, `TOPK = 2`,
`BLOCK_SIZE_M = BLOCK_SIZE_N = 1`, cooperative launch. -/
def consumer : Body := a2aConsumerBody "input" "symm" "ready" "grid" "symm_barrier" 2 2 1 1

/-- One consumer CTA on rank `r`; the ready and grid words are the host's int32
allocations and `symm_barrier` is the int64 NVSHMEM word. -/
def consumerArgs (r : Nat) : LaunchArgs where
  agent := .cta ⟨r, [0]⟩
  numRanks := 2
  symmetric := fun x => x == "symm" || x == "symm_barrier"
  signalRegion := fun p =>
    if p.region = "ready" ∨ p.region = "grid" then some .int32
    else if p.region = "symm_barrier" then some .int64 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  cooperativeGrid := some (r, 1)

/-- Scalar arguments of the launch: `ntokens = 2`, `N = 1`, unit strides, one chunk. -/
def consumerRegs (r : Nat) : BlockState :=
  let s : BlockState := default
  let s := s.setReg "ntokens" .int [] (Tile.scalar 2)
  let s := s.setReg "N" .int [] (Tile.scalar 1)
  let s := s.setReg "stride_m" .int [] (Tile.scalar 1)
  let s := s.setReg "stride_n" .int [] (Tile.scalar 1)
  let s := s.setReg "rank" .int [] (Tile.scalar (r : Int))
  let s := s.setReg "N_CHUNKS" .int [] (Tile.scalar 1)
  { s with pids := fun _ => 0 }

def readyAddr (r : Nat) : Addr := ⟨.global r, "ready", 0⟩

/-- The consumer's chunk-ready wait (pin 583). -/
def readyWait (r : Nat) : Event := .wait (.word (readyAddr r)) .eq 1 (.atomic .gpu .acquire)

/-- The first source emission of the compiled consumer. -/
def consumerFirst (r : Nat) : Option (Agent × Emission) := do
  let launch := consumerArgs r
  let cut ← consumer.start.prepare launch (consumerRegs r)
  let (g, _) ← cut.next
  return (launch.agent, g.head.emission launch.agent)

theorem consumer_first_event :
    (consumerFirst 0).map (fun x => x.2.event) = some (readyWait 0) ∧
    (consumerFirst 1).map (fun x => x.2.event) = some (readyWait 1) := by
  exact ⟨by rfl', by rfl'⟩

/-! ### Publication chain from the repaired producers to the consumer wait -/

/-- The elected producer thread of CTA `pid` on rank 0 (as in `CounterRepair`). -/
def issuer (pid : Nat) : Agent := .thread ⟨0, [pid]⟩ 0 0

private def producerArgs (pid : Nat) : LaunchArgs where
  agent := issuer pid
  numRanks := 2
  symmetric := fun _ => Bool.false
  signalRegion := fun p => if p.region = "counter" ∨ p.region = "ready" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

/-- Two-tile group 0 (`num_block_m = 1`, `tiles_n_this_group = 2`). -/
private def producerLocals : BlockState :=
  let s := (default : BlockState).setReg "group_id" .int [] (Tile.scalar 0)
  (s.setReg "num_block_m" .int [] (Tile.scalar 1)).setReg "tiles_n_this_group" .int [] (Tile.scalar 2)

/-- Repaired elected branch of the ordinary (`keep = false`) or persistent producer. -/
def producer (keep : Bool) : Body :=
  (if keep then CounterRepair.persistent else CounterRepair.ordinary) "counter" "ready"

/-- The counter RMW emission of CTA `pid`, and the emission that follows when the RMW
returns `old`. -/
def producerSteps (keep : Bool) (pid old : Nat) : Option (Emission × Option Emission) := do
  let launch := producerArgs pid
  let cut ← (producer keep).start.prepare launch producerLocals
  let (g, k) ← cut.next
  let after ← (k.resume g [some (.of .nat old)]).prepare launch cut.evaluated.state
  return (g.head.emission launch.agent, after.next.map (·.1.head.emission launch.agent))

/-- Four source emissions in order: the first CTA's counter RMW (old 0), the last
CTA's counter RMW (old 1), the last CTA's ready store, and the consumer's wait on
rank 0. CTA `first` arrives first; `swap` exchanges the two CTAs. -/
def chainHistory (keep swap : Bool) : History :=
  let first := if swap then 1 else 0
  let last := if swap then 0 else 1
  [(producerSteps keep first 0).map (fun x => Occurrence.issued (issuer first) x.1),
   (producerSteps keep last 1).map (fun x => Occurrence.issued (issuer last) x.1),
   ((producerSteps keep last 1).bind (·.2)).map (Occurrence.issued (issuer last)),
   (consumerFirst 0).map (fun x => Occurrence.issued x.1 x.2)].reduceOption

def counterRmw : Event := .access .update ⟨.global 0, "counter", 0⟩ (.atomic .gpu .acqRel)
def readySet (keep : Bool) : Event :=
  .access .store (readyAddr 0) (.atomic (if keep then .sys else .gpu) .release)

/-- The four positions carry the expected source events. -/
theorem chain_events (keep swap : Bool) :
    (chainHistory keep swap).map Occurrence.event? =
      [some (issuer (if swap then 1 else 0), counterRmw), some (issuer (if swap then 0 else 1), counterRmw),
       some (issuer (if swap then 0 else 1), readySet keep), some (.cta ⟨0, [0]⟩, readyWait 0)] := by
  cases keep <;> cases swap <;> rfl'

/-- The producer positions are on the last CTA's elected thread, in source order. -/
theorem chain_programs (keep swap : Bool) :
    (chainHistory keep swap).map Occurrence.program? =
      [some (issuer (if swap then 1 else 0)), some (issuer (if swap then 0 else 1)),
       some (issuer (if swap then 0 else 1)), some (.cta ⟨0, [0]⟩)] := by
  cases keep <;> cases swap <;> rfl'

private theorem bind_at {h : History} {f : Occurrence → Option (Agent × Event)} {i : Nat} {e : Agent × Event}
    (hm : (h.map f)[i]? = some (some e)) : (h[i]? >>= f) = some e := by
  rw [List.getElem?_map] at hm
  cases hx : h[i]? with
  | none => simp [hx] at hm
  | some x => simp only [hx, Option.map_some, Option.some.injEq] at hm; simpa [hx] using hm

private theorem program_at {h : History} {i : Nat} {a : Agent}
    (hm : (h.map Occurrence.program?)[i]? = some (some a)) :
    ∃ x, h[i]? = some x ∧ x.program? = some a := by
  rw [List.getElem?_map] at hm
  cases hx : h[i]? with
  | none => simp [hx] at hm
  | some x => simp only [hx, Option.map_some, Option.some.injEq] at hm; exact ⟨x, rfl, hm⟩

/-- In either repaired producer and either arrival order, the first producer CTA's
counter update happens before the consumer's chunk-ready wait, on every payload
address: counter reads-from (`acq_rel` to `acq_rel`), the last CTA's program order,
and ready reads-from (release store to GPU-acquire wait). -/
theorem publication_chain {P : Type} (l : Launch P) (payload : Addr) (keep swap : Bool) :
    HB l (chainHistory keep swap) payload 0 3 := by
  have ev := chain_events keep swap
  have pr := chain_programs keep swap
  have at0 := bind_at (i := 0) (by rw [ev]; rfl)
  have at1 := bind_at (i := 1) (by rw [ev]; rfl)
  have at2 := bind_at (i := 2) (by rw [ev]; rfl)
  have at3 := bind_at (i := 3) (by rw [ev]; rfl)
  have h01 : HB l (chainHistory keep swap) payload 0 1 := by
    refine SyncEdge.hb_of_readsFrom (m := .atomic .gpu .acqRel) ?edge at0 at1 rfl ?src
    case src => exact ⟨by decide, by intro k _ _ _; omega, by simp [Counter.IsBarrier]⟩
    case edge =>
      exact ⟨_, .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, rfl, rfl,
        by cases swap <;> decide, by cases swap <;> decide⟩
  have h12 : HB l (chainHistory keep swap) payload 1 2 := by
    obtain ⟨x, hx, px⟩ := program_at (i := 1) (by rw [pr]; rfl)
    obtain ⟨y, hy, py⟩ := program_at (i := 2) (by rw [pr]; rfl)
    exact .single ⟨x, y, hx, hy, by decide, Or.inl ⟨_, px, py⟩⟩
  have h23 : HB l (chainHistory keep swap) payload 2 3 := by
    refine SyncEdge.hb_of_readsFrom (m := .atomic (if keep then .sys else .gpu) .release)
      ?edge at2 at3 (by cases keep <;> rfl) ?src
    case src => exact ⟨by decide, by intro k _ _ _; omega, by simp [Counter.IsBarrier]⟩
    case edge =>
      cases keep <;> cases swap <;> exact ⟨_, _, _, rfl, rfl, rfl, rfl, by decide, by decide⟩
  exact (h01.trans h12).trans h23

#axiomsClean consumer_first_event
#axiomsClean chain_events
#axiomsClean chain_programs
#axiomsClean publication_chain
#print_trust_assumptions consumer_first_event
#print_trust_assumptions publication_chain

end
end VeriTile.Bench.MoeReduceRS.A2AConsumer
