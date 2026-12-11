-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: run the compiled a2a consumer CTA's cuts on the views a launch gives it
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerCta
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Step 2 of the source-level D4 consumer obligations (#187), part 1: the
compiled consumer CTA's cuts on the views a launch gives it.

In a launch, memory changes between two cuts of the CTA, while its registers
are only written by its own cuts. `A2AConsumerCta.cta_states` runs every cut
on one memory `m`; here each cut reads the memory of its own moment:

- `cta_cuts`: cut A runs on the launch registers with memory `m₀`; cut B on
  cut A's registers with memory `m₁` (`mixA r m₀ m₁`); cut D on cut B's
  registers with memory `m₃`; cuts C, E and F on any state. Each cut emits the
  same group as in `cta_trace`.
- `cutB_code`, `cutD_code`: the statements cut B and cut D run do not depend on
  the view (`codeB r`, and the `pid == 0` block); cut A runs `codeA` and the
  other cuts run none (`cta_cuts`).
- `cut_store`: after cut B, peer `p`'s `symm[r]` holds the FP16 sum of rows
  `2p` and `2p + 1` of `m₁`, the memory cut B read.

Cut B's 15 code blocks are discharged again on the mixed view (`q5`-`q19`);
the registers of cut A do not reduce to a memory-free form by `rfl'`, so the
chain is restated from any start state (`g5`-`gArr`).

Scope: still one CTA; the launch over both ranks, the lanes and the producers
comes next. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerCuts
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
set_option maxRecDepth 30000
noncomputable section

/-! The chain of cut B from any start state `X`. -/
section gen
variable (r : Nat) (X : BlockState)
def g5 := runT cSite0Res X
def g6 := runT (nodeCode chunkNodes 2) (g5 X)
def g7 := runT cSite1Res (g6 X)
def g8 := runT (nodeCode chunkNodes 4) (g7 X)
def g9 := runT cSite2Res (g8 X)
def h10 := runT ((nodeCode chunkNodes 6).take 1) (g9 X)
def g11 := runT (cBindPeer 0) (withCtl (h10 X) "8_0_12" 0 2)
def h12 := runT ((nodeCode peerNodes 0).take 4) (g11 X)
def g13 := runT (cSite3Res r 0) (withSite3 (h12 X) 0)
def g14 := runT (nodeCode peerNodes 2) (g13 r X)
def g15 := runT (cBindPeer 1) (g14 r X)
def h16 := runT ((nodeCode peerNodes 0).take 4) (g15 r X)
def g17 := runT (cSite3Res r 1) (withSite3 (h16 r X) 1)
def g18 := runT (nodeCode peerNodes 2) (g17 r X)
def gArr := withSite4 (g18 r X)
end gen

/-- The view at cut B: the registers of the first cut, with the memory of the moment. -/
def mixA (r : Nat) (m₀ m₁ : RegionName → Nat → MemCell) : BlockState := { sA r m₀ with mem := m₁ }

section prem
variable (r : Fin 2) (m₀ m₁ : RegionName → Nat → MemCell)
local notation "X" => mixA r m₀ m₁
theorem q5 : stepStmts cSite0Res X = some (g5 X) := by fin_cases r <;> exact run_sound (by rfl')
theorem q6 : stepStmts (nodeCode chunkNodes 2) (g5 X) = some (g6 X) := by fin_cases r <;> exact run_sound (by rfl')
theorem q7 : stepStmts cSite1Res (g6 X) = some (g7 X) := by fin_cases r <;> exact run_sound (by rfl')
theorem q8 : stepStmts (nodeCode chunkNodes 4) (g7 X) = some (g8 X) := by fin_cases r <;> exact run_sound (by rfl')
theorem q9 : stepStmts cSite2Res (g8 X) = some (g9 X) := by fin_cases r <;> exact run_sound (by rfl')
theorem q10 : stepStmts (nodeCode chunkNodes 6) (g9 X) = some (withCtl (h10 X) "8_0_12" 0 2) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')
theorem q11 : stepStmts (cBindPeer 0) (withCtl (h10 X) "8_0_12" 0 2) = some (g11 X) := by
  fin_cases r <;> exact run_sound (by rfl')
theorem q12 : stepStmts (nodeCode peerNodes 0) (g11 X) = some (withSite3 (h12 X) 0) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')
theorem q13 : stepStmts (cSite3Res r 0) (withSite3 (h12 X) 0) = some (g13 r X) := by
  fin_cases r <;> exact run_sound (by rfl')
theorem q14 : stepStmts (nodeCode peerNodes 2) (g13 r X) = some (g14 r X) := by fin_cases r <;> exact run_sound (by rfl')
theorem q15 : stepStmts (cBindPeer 1) (g14 r X) = some (g15 r X) := by fin_cases r <;> exact run_sound (by rfl')
theorem q16 : stepStmts (nodeCode peerNodes 0) (g15 r X) = some (withSite3 (h16 r X) 1) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')
theorem q17 : stepStmts (cSite3Res r 1) (withSite3 (h16 r X) 1) = some (g17 r X) := by
  fin_cases r <;> exact run_sound (by rfl')
theorem q18 : stepStmts (nodeCode peerNodes 2) (g17 r X) = some (g18 r X) := by fin_cases r <;> exact run_sound (by rfl')
theorem q19 : stepStmts (nodeCode ctaNodes 2) (g18 r X) = some (gArr r X) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')

/-- Cut B from the view the launch gives it: the first cut's registers and any later memory. -/
theorem cutB_mixed :
    (kA.prepare (runArgs r) X).map (fun c => (c.evaluated.state, c.next)) =
      some (gArr r X, some (gArrive r, kB r)) :=
  cutB_aux r X (g5 X) (g6 X) (g7 X) (g8 X) (g9 X) (h10 X) (g11 X) (h12 X) (g13 r X) (g14 r X)
    (g15 r X) (h16 r X) (g17 r X) (g18 r X) (g18 r X)
    (q5 r m₀ m₁) (q6 r m₀ m₁) (q7 r m₀ m₁) (q8 r m₀ m₁) (q9 r m₀ m₁) (q10 r m₀ m₁) (q11 r m₀ m₁)
    (q12 r m₀ m₁) (q13 r m₀ m₁) (q14 r m₀ m₁) (q15 r m₀ m₁) (q16 r m₀ m₁) (q17 r m₀ m₁)
    (q18 r m₀ m₁) (q19 r m₀ m₁)
end prem

theorem q20 (r : Fin 2) (m₀ m₁ m₃ : RegionName → Nat → MemCell) :
    stepStmts (nodeCode ctaNodes 4) { gArr r (mixA r m₀ m₁) with mem := m₃ } =
      some (withCond { gArr r (mixA r m₀ m₁) with mem := m₃ }) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')

/-! ### The peer stores of cut B from the mixed view -/

theorem preG1_mem (r : Nat) (X : BlockState) : (preStore (g17 r X)).mem = (g14 r X).mem := by
  rw [preStore, runT_mem pre_regsOnly, g17, runT_mem rfl, withSite3, setReg_mem, setReg_mem, h16,
    runT_mem peer0_regsOnly, g15, runT_mem rfl]

section
variable (r : Fin 2) (m₀ m₁ : RegionName → Nat → MemCell)
local notation "X" => mixA r m₀ m₁

set_option maxHeartbeats 4000000 in
theorem preG_sum0 : ((preStore (g13 r X)).regs .fp16 [1, 1] "reduced_topk").map (·.data idx11) =
    some (NumericDType.fp16.add (inputAt m₁ 0) (inputAt m₁ 1)) := by
  fin_cases r <;> exact add_congr (by rfl') (by rfl') (by rfl')

-- The loads of the second block read through the first block's store.
set_option maxHeartbeats 40000000 in
theorem preG_sum1 : ((preStore (g17 r X)).regs .fp16 [1, 1] "reduced_topk").map (·.data idx11) =
    some (NumericDType.fp16.add (inputAt m₁ 2) (inputAt m₁ 3)) := by
  fin_cases r <;> exact add_congr (by rfl') (by rfl') (by rfl')

set_option maxHeartbeats 2000000 in
theorem preG_mask :
    ((preStore (g13 r X)).regs .bool [1, 1] "mask").map (·.data idx11) = some Bool.true ∧
    ((preStore (g17 r X)).regs .bool [1, 1] "mask").map (·.data idx11) = some Bool.true := by
  fin_cases r <;> exact ⟨by rfl', by rfl'⟩

set_option maxHeartbeats 2000000 in
theorem preG_ptr :
    ((preStore (g13 r X)).regs .ptr [1, 1] "output_ptrs").map (·.data idx11) =
      some ((symmView r 0, (r : Nat)) : TileCarrier .ptr) ∧
    ((preStore (g17 r X)).regs .ptr [1, 1] "output_ptrs").map (·.data idx11) =
      some ((symmView r 1, (r : Nat)) : TileCarrier .ptr) := by
  fin_cases r <;> exact ⟨by rfl', by rfl'⟩
end

/-- After cut B from the mixed view, peer `p`'s `symm[r]` holds the FP16 sum of
rows `2p` and `2p + 1` of the memory `m₁` that cut B read. -/
theorem cut_store (r p : Fin 2) (m₀ m₁ : RegionName → Nat → MemCell) :
    (gArr r (mixA r m₀ m₁)).mem (symmView r p) r = topkCell m₁ p := by
  rw [gArr, withSite4, setReg_mem, setReg_mem, g18, peer2_mem]
  rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl
  · change (peerStore (preStore (g17 r (mixA r m₀ m₁)))).mem (symmView r 0) r = topkCell m₁ 0
    rw [storeT_miss (preG_sum1 r m₀ m₁) (preG_mask r m₀ m₁).2 (preG_ptr r m₀ m₁).2 (symmView_ne r),
      preG1_mem, g14, peer2_mem, storeT_hit (preG_sum0 r m₀ m₁) (preG_mask r m₀ m₁).1 (preG_ptr r m₀ m₁).1]
    rfl
  · change (peerStore (preStore (g17 r (mixA r m₀ m₁)))).mem (symmView r 1) r = topkCell m₁ 1
    rw [storeT_hit (preG_sum1 r m₀ m₁) (preG_mask r m₀ m₁).2 (preG_ptr r m₀ m₁).2]
    rfl

/-- The cuts of rank `r`'s CTA on the views of a launch: cut A on memory `m₀`,
cut B on cut A's registers with memory `m₁`, cut D on cut B's registers with
memory `m₃`, and cuts C, E and F on any state. -/
theorem cta_cuts (r : Fin 2) (m₀ m₁ m₃ : RegionName → Nat → MemCell) :
    consumer.start.prepare (runArgs r) (ctaInit r m₀) = some ⟨⟨sA r m₀, codeA⟩, some (gReady r, kA)⟩ ∧
    (kA.prepare (runArgs r) (mixA r m₀ m₁)).map (fun c => (c.evaluated.state, c.next)) =
      some (gArr r (mixA r m₀ m₁), some (gArrive r, kB r)) ∧
    (∀ b, (kB r).prepare (runArgs r) b = some ⟨⟨b, []⟩, some (gGridWait r, kC)⟩) ∧
    (kC.prepare (runArgs r) { gArr r (mixA r m₀ m₁) with mem := m₃ }).map
        (fun c => (c.evaluated.state, c.next)) =
      some (withCond { gArr r (mixA r m₀ m₁) with mem := m₃ }, some (gEntry r, kD)) ∧
    (∀ b, kD.prepare (runArgs r) b = some ⟨⟨b, []⟩, some (gExit r, kE)⟩) ∧
    (∀ b, kE.prepare (runArgs r) b = some ⟨⟨b, []⟩, none⟩) :=
  ⟨cutA r m₀, cutB_mixed r m₀ m₁, cutC r, cutD r _ _ (q20 r m₀ m₁ m₃), cutE r, cutF r⟩


/-! ### The statements each cut runs

A launch segment replays the statements of its cut on the distributed state,
so each cut's statement list must not depend on the view. -/

/-- The statements cut B runs, in order. -/
def codeB (r : Nat) : List Stmt :=
  cSite0Res ++ nodeCode chunkNodes 2 ++ cSite1Res ++ nodeCode chunkNodes 4 ++ cSite2Res ++
  nodeCode chunkNodes 6 ++ cBindPeer 0 ++ nodeCode peerNodes 0 ++ cSite3Res r 0 ++
  nodeCode peerNodes 2 ++ cBindPeer 1 ++ nodeCode peerNodes 0 ++ cSite3Res r 1 ++
  nodeCode peerNodes 2 ++ nodeCode ctaNodes 2

set_option maxHeartbeats 8000000 in
theorem cutB_code_aux (r : Fin 2)
    (S Y5 Y6 Y7 Y8 Y9 Z10 Y11 Z12 Y13 Y14 Y15 Z16 Y17 Y18 Z19 : BlockState)
    (h5 : stepStmts cSite0Res S = some Y5)
    (h6 : stepStmts (nodeCode chunkNodes 2) Y5 = some Y6)
    (h7 : stepStmts cSite1Res Y6 = some Y7)
    (h8 : stepStmts (nodeCode chunkNodes 4) Y7 = some Y8)
    (h9 : stepStmts cSite2Res Y8 = some Y9)
    (h10 : stepStmts (nodeCode chunkNodes 6) Y9 = some (withCtl Z10 "8_0_12" 0 2))
    (h11 : stepStmts (cBindPeer 0) (withCtl Z10 "8_0_12" 0 2) = some Y11)
    (h12 : stepStmts (nodeCode peerNodes 0) Y11 = some (withSite3 Z12 0))
    (h13 : stepStmts (cSite3Res r 0) (withSite3 Z12 0) = some Y13)
    (h14 : stepStmts (nodeCode peerNodes 2) Y13 = some Y14)
    (h15 : stepStmts (cBindPeer 1) Y14 = some Y15)
    (h16 : stepStmts (nodeCode peerNodes 0) Y15 = some (withSite3 Z16 1))
    (h17 : stepStmts (cSite3Res r 1) (withSite3 Z16 1) = some Y17)
    (h18 : stepStmts (nodeCode peerNodes 2) Y17 = some Y18)
    (h19 : stepStmts (nodeCode ctaNodes 2) Y18 = some (withSite4 Z19)) :
    (kA.prepare (runArgs r) S).map (·.evaluated.code) = some (codeB r) := by
  fin_cases r
  all_goals
    step_chunks h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17, h18, h19
    rfl'

theorem cutB_code (r : Fin 2) (m₀ m₁ : RegionName → Nat → MemCell) :
    (kA.prepare (runArgs r) (mixA r m₀ m₁)).map (·.evaluated.code) = some (codeB r) :=
  cutB_code_aux r _ (g5 _) (g6 _) (g7 _) (g8 _) (g9 _) (h10 _) (g11 _) (h12 _) (g13 r _) (g14 r _)
    (g15 r _) (h16 r _) (g17 r _) (g18 r _) (g18 r _)
    (q5 r m₀ m₁) (q6 r m₀ m₁) (q7 r m₀ m₁) (q8 r m₀ m₁) (q9 r m₀ m₁) (q10 r m₀ m₁) (q11 r m₀ m₁)
    (q12 r m₀ m₁) (q13 r m₀ m₁) (q14 r m₀ m₁) (q15 r m₀ m₁) (q16 r m₀ m₁) (q17 r m₀ m₁)
    (q18 r m₀ m₁) (q19 r m₀ m₁)

theorem cutD_code (r : Fin 2) (b Z : BlockState)
    (h : stepStmts (nodeCode ctaNodes 4) b = some (withCond Z)) :
    (kC.prepare (runArgs r) b).map (·.evaluated.code) = some (nodeCode ctaNodes 4) := by
  fin_cases r
  all_goals
    step_chunks h
    rfl'

/-- None of the consumer cursors used by the launch has returned. -/
theorem cursors_returned (r : Nat) :
    consumer.start.returned = none ∧ kA.returned = none ∧ (kB r).returned = none ∧
    kC.returned = none ∧ kD.returned = none ∧ kE.returned = none := by
  refine ⟨by rfl', rfl, rfl, rfl, rfl, rfl⟩

/-! ### Non-vacuous instance and audits -/

/-- Rank 1 reads its inputs from `m₁`, not from the memory `m₀` of its first cut. -/
example (m₀ m₁ : RegionName → Nat → MemCell) :
    (gArr 1 (mixA 1 m₀ m₁)).mem (symmView 1 0) 1 = topkCell m₁ 0 := cut_store 1 0 m₀ m₁

#axiomsClean cta_cuts
#axiomsClean cut_store
#axiomsClean cutB_code
#axiomsClean cutD_code
#print_trust_assumptions cta_cuts
#print_trust_assumptions cut_store

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerCuts
