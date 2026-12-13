import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerNegative
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerImplements
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Ring Consumer Public Client (`#187`, Option A2)

Public client (**zero `open private`**) instantiating all Step 1 + Step 2 positive
theorems and all four required negative / must-fail controls for the 2-CTA/rank (`npid = 2`)
D4 ring consumer launch (`RingConsumerSound.launch`, `reach := .ownRank`, both `keep = false`
ordinary and `keep = true` persistent repaired producers).

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than the
vendored files with their 3-line header).

- **2-CTA scale-down:** each rank launches 2 ring consumer CTAs (`npid = 2`, `pid ∈ {0, 1}`),
  scaled down from the pinned host's 6 cooperative CTAs with `num_warps=32`
  (`moe_reduce_rs.py:764, 782–783`), alongside 2 repaired producer CTAs per rank on 2 ranks,
  1 token/rank, `TOPK = 2`, `N = 1`, `N_CHUNKS = 1`.
- **Direct output postcondition:** `RingPost` reads rank `r`'s `output[0]` directly
  (written in-kernel by `reduceTopkBiasBody` in round `rid = 1`, `moe_utils.py:396–435`
  called at `moe_reduce_rs.py:707–718`) without any post-kernel `torch.sum`, matching
  `Reference.output` in both ring order and canonical `(0 + 1)` order.
- **Question B (NVSHMEM payload visibility caveat):** `moe_reduce_rs_fixed.py` now inserts
  `libshmem_device.fence()` directly before `signal_op` in the `if value == npid - 1:` branch
  (compiled as its own `.fence (.shmem .release)` stage before `signal_op`). In VeriTile's
  signed model, that fence adds no `HB` edge and no write (cross-rank payload ordering still
  uses the signed `.shmem .release` / `.shmem .acquire` `Mode.Pairs` reading of `signal_op` /
  `signal_wait_until` under `.ownRank`, which NVSHMEM 3.6.5 does not document — neither for
  `signal_op` nor as an acquire on `signal_wait_until`, E-NV10/E-NV27/E-NV3/E-NV8/E-NV28),
  and no "remove the fence, must fail" negative control exists. The write side (the fence
  on the signalling thread covers other CTAs' earlier P2P writes via the `acq_rel` counter
  chain) is the named assumption A21 `d4_ring_signal_fence_cumulative`; the read side (the
  peer's loads after `signal_wait_until` see them) is A22 `d4_ring_signal_wait_acquire`.
  Every client below that goes through `ring_drf` carries both as premises `fsrc` and `wsrc`;
  `d4_ring_sound`, `d4_ring_can_complete_firstCall`, the a2a witnesses and the negatives do not.
- **Pinned trust prints:** the six D4 sign rows (`ring_implements_all`, `ring_completes`,
  `ring_can_complete`, `a2a_implements_all`, `a2a_completes`, `a2a_can_complete`) have their
  `#print_trust_assumptions` output pinned by `#guard_msgs` at the end of this file.
-/

section

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.RingConsumerSound
open VeriTile.Bench.MoeReduceRS.RingConsumerFoot
open VeriTile.Bench.MoeReduceRS.RingConsumerHist
open VeriTile.Bench.MoeReduceRS.RingConsumerDRF
open VeriTile.Bench.MoeReduceRS.RingConsumerComplete
open VeriTile.Bench.MoeReduceRS.RingConsumerImplements
open VeriTile.Bench.MoeReduceRS.RingConsumerNegative

private noncomputable def putCellWrites : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := by simp [DistState.putCell]
  read_other s p q v hne := by simp [DistState.putCell, Function.update_of_ne hne]
  local_frame s p v a := by unfold DistState.SameLocal; cases a <;> rfl
  commute s p q u v hne := by
    cases s
    simp only [DistState.putCell]
    congr 1
    funext x
    by_cases hxp : x = p
    · subst hxp; simp [Function.update_of_ne hne]
    · by_cases hxq : x = q
      · subst hxq; simp [Function.update_of_ne (Ne.symm hne)]
      · simp [Function.update_of_ne hxp, Function.update_of_ne hxq]

/-! ### Positive theorems (both `keep = false` ordinary and `keep = true` persistent) -/

/-- 1. `SoundLaunch` for the 2-CTA/rank D4 ring consumer + repaired producer launch. -/
theorem d4_ring_sound (keep : Bool) :
    SoundLaunch (RingConsumerSound.launch keep putCellWrites) :=
  launch_sound keep putCellWrites

/-- 2. All-interleavings `DRF` on the installed first-call state (subject to Question B). -/
theorem d4_ring_drf (keep : Bool) (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    DRF (RingConsumerSound.launch keep putCellWrites) (ringInstalled firstCall) := by
  obtain ⟨hst, hcz, hrz, hsz, hrsz⟩ := ringInstalled_premises (keep := keep) firstCall (firstCall_hstart keep)
  exact ring_drf hst hcz hrsz (readyClear_of_zero hrz) (symmSignalClear_of_zero hsz) fsrc wsrc

/-- 3. `CanCompleteFromEveryPrefix` and `Completes` on the concrete first-call state. -/
theorem d4_ring_completes (keep : Bool) (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    CanCompleteFromEveryPrefix (RingConsumerSound.launch keep putCellWrites) (ringInstalled firstCall) ∧
    Completes (RingConsumerSound.launch keep putCellWrites) (ringInstalled firstCall) :=
  firstCall_completes keep putCellWrites fsrc wsrc

/-- 4. `ImplementsAll` against `Reference.output` directly on rank `r`'s `output[0]`
(first-call all-zero witness, both producer variants). -/
theorem d4_ring_firstCall_implements_all (keep : Bool) (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (RingConsumerSound.launch keep putCellWrites) (ringInstalled firstCall) (RingPost firstCall) ∧
    Completes (RingConsumerSound.launch keep putCellWrites) (ringInstalled firstCall) :=
  firstCall_implements_all keep putCellWrites fsrc wsrc

/-- 5. Non-zero GEMM payload witness (`[2, 3, 5, 7]` / `[11, 13, 17, 19]` → `output[0] = 29`
on rank 0 and `output[0] = 48` on rank 1 directly, matching `Reference.output` with NO
post-kernel `torch.sum`). -/
theorem d4_ring_nonzero_implements_all (keep : Bool) (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (RingConsumerSound.launch keep putCellWrites) (ringInstalled nonzeroCall)
      (fun f => fp16Val (f.mem.cell (outAddr 0 0)) = 29 ∧
                fp16Val (f.mem.cell (outAddr 1 0)) = 48 ∧
                RingPost nonzeroCall f) ∧
    Completes (RingConsumerSound.launch keep putCellWrites) (ringInstalled nonzeroCall) :=
  nonzero_implements_all keep putCellWrites fsrc wsrc

/-- 6. Explicit instantiation of the general host-install theorem `ring_implements_all_host`
(including the chained 4-region signed host install equation `ringHostInstall firstCall = .ok (ringInstalled firstCall)`)
for both `keep = false` (ordinary) and `keep = true` (persistent). -/
theorem d4_ring_host_both_producers (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    (ringHostInstall firstCall = .ok (ringInstalled firstCall) ∧
     ImplementsAll (RingConsumerSound.launch Bool.false putCellWrites) (ringInstalled firstCall) (RingPost firstCall) ∧
     Completes (RingConsumerSound.launch Bool.false putCellWrites) (ringInstalled firstCall)) ∧
    (ringHostInstall firstCall = .ok (ringInstalled firstCall) ∧
     ImplementsAll (RingConsumerSound.launch Bool.true putCellWrites) (ringInstalled firstCall) (RingPost firstCall) ∧
     Completes (RingConsumerSound.launch Bool.true putCellWrites) (ringInstalled firstCall)) :=
  ⟨ring_implements_all_host firstCall (fun _ => rfl) (fun _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (firstCall_hstart Bool.false) fsrc wsrc,
   ring_implements_all_host firstCall (fun _ => rfl) (fun _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) (firstCall_hstart Bool.true) fsrc wsrc⟩

/-- 7. `ring_can_complete` on the concrete first-call state. It uses only `ring_can_complete`
(not `ring_drf`), so it witnesses that row with exactly that row's premises. -/
theorem d4_ring_can_complete_firstCall (keep : Bool) :
    CanCompleteFromEveryPrefix (RingConsumerSound.launch keep putCellWrites) (ringInstalled firstCall) := by
  obtain ⟨hst, hcz, _, _, hrsz⟩ := ringInstalled_premises (keep := keep) firstCall (firstCall_hstart keep)
  exact ring_can_complete hst hcz hrsz

/-! ### Four required negative / must-fail controls (each with `SoundLaunch`) -/

/-- Negative 1 (upstream pin `723`): unrepaired `.sys .release` `rs_counter` RMW breaks `DRF`. -/
theorem d4_ring_neg_unrepaired_counter (keep : Bool) :
    SoundLaunch (negRelLaunch keep putCellWrites) ∧
    ¬ DRF (negRelLaunch keep putCellWrites) (ringInstalled firstCall) :=
  ⟨negRelLaunch_sound keep putCellWrites, unrepaired_ring_counter_not_drf keep putCellWrites⟩

/-- Negative 2a (upstream pin `686`): deleting round-1 `signal_wait_until` breaks `DRF`. -/
theorem d4_ring_neg_dropped_wait (keep : Bool) :
    SoundLaunch (negNoWaitLaunch keep putCellWrites) ∧
    ¬ DRF (negNoWaitLaunch keep putCellWrites) (ringInstalled firstCall) :=
  ⟨negNoWaitLaunch_sound keep putCellWrites, dropped_ring_wait_not_drf keep putCellWrites⟩

/-- Negative 3 (pre-review (i)): stage-transition mutation equivalent to `value == 0` in round 0
(`negElectCont`; compiled guard and round 1 unchanged) breaks `DRF`. -/
theorem d4_ring_neg_broken_election (keep : Bool) :
    SoundLaunch (negElectLaunch keep putCellWrites) ∧
    ¬ DRF (negElectLaunch keep putCellWrites) (ringInstalled firstCall) :=
  ⟨negElectLaunch_sound keep putCellWrites, broken_election_not_drf keep putCellWrites⟩

/-- Negative 4 (pre-review (ii)): wrong wait threshold (`CMP_EQ, 2`) breaks `CanCompleteFromEveryPrefix`. -/
theorem d4_ring_neg_wrong_wait (keep : Bool) :
    SoundLaunch (negWait2Launch keep putCellWrites) ∧
    ¬ CanCompleteFromEveryPrefix (negWait2Launch keep putCellWrites) (ringInstalled firstCall) :=
  ⟨negWait2Launch_sound keep putCellWrites, wrong_wait_not_can_complete keep putCellWrites⟩

#axiomsClean d4_ring_sound
#axiomsClean d4_ring_drf
#axiomsClean d4_ring_completes
#axiomsClean d4_ring_firstCall_implements_all
#axiomsClean d4_ring_nonzero_implements_all
#axiomsClean d4_ring_host_both_producers
#axiomsClean d4_ring_can_complete_firstCall
#axiomsClean d4_ring_neg_unrepaired_counter
#axiomsClean d4_ring_neg_dropped_wait
#axiomsClean d4_ring_neg_broken_election
#axiomsClean d4_ring_neg_wrong_wait
#print_trust_assumptions d4_ring_sound
#print_trust_assumptions d4_ring_drf
#print_trust_assumptions d4_ring_completes
#print_trust_assumptions d4_ring_firstCall_implements_all
#print_trust_assumptions d4_ring_nonzero_implements_all
#print_trust_assumptions d4_ring_host_both_producers
#print_trust_assumptions d4_ring_can_complete_firstCall
#print_trust_assumptions d4_ring_neg_unrepaired_counter
#print_trust_assumptions d4_ring_neg_dropped_wait
#print_trust_assumptions d4_ring_neg_broken_election
#print_trust_assumptions d4_ring_neg_wrong_wait

end

/-! ### D4 a2a consumer: non-zero payload witnesses (`#187` sign package, S5 (a)) -/

section

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerSound VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open VeriTile.Bench.MoeReduceRS.A2AConsumerComplete VeriTile.Bench.MoeReduceRS.A2AConsumerPayload
open VeriTile.Bench.MoeReduceRS.A2AConsumerImplements VeriTile.Bench.MoeReduceRS.A2AConsumerWords

/-- First-call state with distinct non-zero FP16 GEMM rows: rank 0 `[2, 3, 5, 7]`,
rank 1 `[11, 13, 17, 19]`; every other cell and every context as `symmInstalled firstCall`. -/
noncomputable def d4A2aNonzeroCall : DistState where
  numRanks := 2
  cell
    | ⟨.global 0, ⟨"gemm_out"⟩, 0⟩ => fp16Cell 2
    | ⟨.global 0, ⟨"gemm_out"⟩, 1⟩ => fp16Cell 3
    | ⟨.global 0, ⟨"gemm_out"⟩, 2⟩ => fp16Cell 5
    | ⟨.global 0, ⟨"gemm_out"⟩, 3⟩ => fp16Cell 7
    | ⟨.global 1, ⟨"gemm_out"⟩, 0⟩ => fp16Cell 11
    | ⟨.global 1, ⟨"gemm_out"⟩, 1⟩ => fp16Cell 13
    | ⟨.global 1, ⟨"gemm_out"⟩, 2⟩ => fp16Cell 17
    | ⟨.global 1, ⟨"gemm_out"⟩, 3⟩ => fp16Cell 19
    | q => (symmInstalled firstCall).cell q
  context := (symmInstalled firstCall).context

private theorem nz_start (keep : Bool) :
    ∀ x : Who, Inv keep x (startOf x) (d4A2aNonzeroCall.view x.agent) := by
  intro x
  have hsame : DistState.SameLocal x.agent (symmInstalled firstCall) d4A2aNonzeroCall := by
    unfold DistState.SameLocal; cases x <;> rfl
  exact (inv_memFree keep x (startOf x)).sameLocal hsame (firstCall_start keep x)

private theorem nz_wordsZero : WordsZero d4A2aNonzeroCall :=
  ⟨fun r => by fin_cases r <;> exact ⟨rfl, rfl⟩,
   fun q i => by
     fin_cases q <;> fin_cases i
     · exact firstCall_wordsZero.2 0 0
     · exact firstCall_wordsZero.2 0 1
     · exact firstCall_wordsZero.2 1 0
     · exact firstCall_wordsZero.2 1 1⟩

/-- 8. Non-zero a2a payload witness: every finished run of the a2a launch from
`installed d4A2aNonzeroCall` leaves host sums `29` on rank 0 and `48` on rank 1 and meets
`Post`; a race-free finished run exists. -/
theorem d4_a2a_nonzero_implements_all (keep : Bool) :
    ImplementsAll (A2AConsumerSound.launch keep putCellWrites) (installed d4A2aNonzeroCall)
      (fun f => hostSum f.mem 0 = 29 ∧ hostSum f.mem 1 = 48 ∧ Post d4A2aNonzeroCall f) ∧
    Completes (A2AConsumerSound.launch keep putCellWrites) (installed d4A2aNonzeroCall) := by
  obtain ⟨_, ⟨hsafe, hpost⟩, hcomp⟩ :=
    a2a_implements_all_host (keep := keep) (w := putCellWrites) d4A2aNonzeroCall rfl rfl rfl rfl
      (nz_start keep) nz_wordsZero
  refine ⟨⟨hsafe, fun sched f run hdone => ?_⟩, hcomp⟩
  have hp := hpost sched f run hdone
  have hs := hp.1
  refine ⟨?_, ?_, hp⟩
  · have h0 : f.mem.cell (symAddr 0 0) = fp16Cell (gv d4A2aNonzeroCall 0 0 + gv d4A2aNonzeroCall 0 1) := hs 0 0
    have h1 : f.mem.cell (symAddr 0 1) = fp16Cell (gv d4A2aNonzeroCall 1 0 + gv d4A2aNonzeroCall 1 1) := hs 0 1
    unfold hostSum
    rw [h0, h1, fp16Val_cell, fp16Val_cell]
    change (fp16Val (fp16Cell 2) + fp16Val (fp16Cell 3)) + (fp16Val (fp16Cell 11) + fp16Val (fp16Cell 13)) = 29
    simp only [fp16Val_cell]; norm_num
  · have h0 : f.mem.cell (symAddr 1 0) = fp16Cell (gv d4A2aNonzeroCall 0 2 + gv d4A2aNonzeroCall 0 3) := hs 1 0
    have h1 : f.mem.cell (symAddr 1 1) = fp16Cell (gv d4A2aNonzeroCall 1 2 + gv d4A2aNonzeroCall 1 3) := hs 1 1
    unfold hostSum
    rw [h0, h1, fp16Val_cell, fp16Val_cell]
    change (fp16Val (fp16Cell 5) + fp16Val (fp16Cell 7)) + (fp16Val (fp16Cell 17) + fp16Val (fp16Cell 19)) = 48
    simp only [fp16Val_cell]; norm_num

/-- 9. `a2a_can_complete` on the same non-zero state. -/
theorem d4_a2a_nonzero_can_complete (keep : Bool) :
    CanCompleteFromEveryPrefix (A2AConsumerSound.launch keep putCellWrites) (installed d4A2aNonzeroCall) :=
  (a2a_completes_installed (w := putCellWrites) d4A2aNonzeroCall rfl rfl rfl rfl (nz_start keep) nz_wordsZero).1

#axiomsClean d4_a2a_nonzero_implements_all
#axiomsClean d4_a2a_nonzero_can_complete
#print_trust_assumptions d4_a2a_nonzero_implements_all
#print_trust_assumptions d4_a2a_nonzero_can_complete

end

/-! ### Pinned trust prints of the six D4 sign rows (owner answer S3, as D6) -/

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingConsumerImplements.ring_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingConsumerImplements.ring_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingConsumerComplete.ring_completes:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingConsumerComplete.ring_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingConsumerComplete.ring_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingConsumerComplete.ring_can_complete

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerImplements.a2a_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerImplements.a2a_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerComplete.a2a_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerComplete.a2a_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.A2AConsumerComplete.a2a_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.A2AConsumerComplete.a2a_can_complete
