import bench.nanogpt.allreduce.triton_dist.Proofs.Correct

/-!
# Lean Witnesses for Counted Findings 1, 2, 4 and Candidate Finding 3 (`REPORT.md`, K-N.23, #220)

All four items live in methods excluded by Q2(b) (not auto-selected on two H800 PCIe GPUs;
multimem kernels also remain blocked on `#65`). Per owner list 45 item 18 (option (a)),
Findings 1, 2, and 4 are counted (`F31`–`F33`); Finding 3 stays an uncounted candidate.
Pinned upstream line numbers (`AR:n`) follow `REPORT.md`. Each item carries a machine-checked
theorem (zero axioms, zero trust assumptions):

1. **Finding 1 (`OneShot_Multimem`, `AR:603-657`, blocked on `#65`):**
   `oneShotMultimem_missing_preBarrier_dataRace` / `_not_drf`: S4 model counterexample
   (arbitrary `reach`) showing that running `barrier_all` before `barrier_on_this_grid`
   (`AR:634-639`) permits rank 1 to read rank 0's `symm_in` cell before rank 0's CTA 1
   writes it (under W1 plain replica access).
2. **Finding 2 (`TwoShot`, `AR:448-525`, never auto-selected):**
   `twoShot_cdiv_oob_and_overlap` (all `W ≥ 2`, `¬ (W ∣ n)`: every rank's put of chunk
   `peer = W - 1` at `AR:477-480` reads `input[(W - 1)*s, W*s)` past `n`, and rank `W - 1`'s
   `symm_out` slice overlaps `symm_recv = symm_out + n`), `twoShot_w2_n3_witness`, and
   `twoShot_overlap_dataRace` / `_not_drf` on the aliased cell `symm_out[n] = symm_recv[0]`
   (2-CTA model standing for kernel `BLOCK_SIZE = 1` at `n = 3` or host-launched sizes with
   `n - s*(W - 1) ≥ BLOCK_SIZE`; at `n = 3` with host `BLOCK_SIZE`, both accesses fall in CTA 0).
3. **Finding 3 (`TwoShot_Multimem_ST`, `AR:529-598`, deprecated & blocked on `#65`, uncounted):**
   `twoShotMultimemSt_dropped_tiles` (all `W ≥ 2`, `¬ (W ∣ totalTiles)`) and
   `twoShotMultimemSt_w2_t3_witness`.
4. **Finding 4 (`DoubleTree`, `AR:216-330`, prototype & never auto-selected):**
   `doubleTree_ownRank_no_syncEdge` (from `SyncEdge.shmem_ownRank`) and
   `doubleTree_ownRank_dataRace` / `_not_drf`: S4 model counterexample under `reach = .ownRank`
   only, matching the `tree_b` down-pass at `W = 2` (`AR:291,303,312,324`; up-pass `AR:287,289`
   needs an interior child at `W ≥ 4`; matches `PrimitiveSources.md` D9 and E-NV10).
-/

namespace VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.NanoGPT.AllReduceTritonDist

noncomputable section

private abbrev stepTarget' {P : Type} {l : Launch P} {s t : Config P} {c : Choice} (_ : step l s c t) : Config P := t

private theorem agent_within_self' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem not_pendingFence_nil' {s : Machine} {x : Emission} (hp : s.pending = []) :
    ¬ PendingFence s x := by
  rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> rw [hp] at ho <;> cases ho

private def segWrite (a : Agent) (p : Addr) (v : MemCell) : Segment where
  agent := a
  run σ := some (DistState.putCell σ p v)
  reads _ := ∅
  writes _ := {p}

private def segRead (a : Agent) (p : Addr) : Segment where
  agent := a
  run σ := some σ
  reads _ := {p}
  writes _ := ∅

/-! ## Finding 1: `OneShot_Multimem` (`AR:606-660`) Missing Pre-Barrier Grid Sync -/

private def mmCta (r pid : Nat) : Agent := .cta ⟨r, [pid]⟩
private def mmSymmInReg : RegionName := ⟨"mm_symm_in"⟩
private def mmSymmInCell : Addr := ⟨.global 0, mmSymmInReg, 1⟩
private def mmBarCounter : Counter := .rendezvous 0

private def mmBarArr (r : Nat) : Emission :=
  ⟨mmCta r 0, .bump ⟨mmBarCounter, .add, 1, .shmem .release⟩, .noValue⟩

private def mmBarWait (r : Nat) : Emission :=
  ⟨mmCta r 0, .wait mmBarCounter .ge 2 (.shmem .acquire), .noValue⟩

private def mmWriteSeg : Segment := segWrite (mmCta 0 1) mmSymmInCell (MemCell.real 1)
private def mmReadSeg : Segment := segRead (mmCta 1 0) mmSymmInCell

inductive OneShotMMPC where
  | r0c0Arr | r0c0Wait | r0c0Done
  | r0c1Copy
  | r1c0Arr | r1c0Wait | r1c0Read
  deriving DecidableEq

private def oneShotMMProg (a : Agent) : AgentProgram OneShotMMPC where
  segment
    | .r0c1Copy => mmWriteSeg
    | .r1c0Read => mmReadSeg
    | _ => idleSeg a
  next pc _ :=
    match pc with
    | .r0c0Arr => .emitGroup (mmBarArr 0) [] (fun _ => .r0c0Wait)
    | .r0c0Wait => .emitGroup (mmBarWait 0) [] (fun _ => .r0c0Done)
    | .r0c0Done => .finish
    | .r0c1Copy => .finish
    | .r1c0Arr => .emitGroup (mmBarArr 1) [] (fun _ => .r1c0Wait)
    | .r1c0Wait => .emitGroup (mmBarWait 1) [] (fun _ => .r1c0Read)
    | .r1c0Read => .finish

/-- Two-rank × 2-CTA S4 model of `AR:626-650` (`OneShot_Multimem`): CTA 0 on rank 0
enters `barrier_all` before CTA 1 on rank 0 finishes copying its shard into `symm_in`,
while rank 1 reads rank 0's `symm_in` replica right after `barrier_all` (W1 plain load). -/
def oneShotMMLaunch (reach : ShmemReach) : Launch OneShotMMPC where
  gridRank := fun _ => 1
  symm := fun r => r == mmSymmInReg
  reach := reach
  program := oneShotMMProg
  start a :=
    if a = mmCta 0 0 then some .r0c0Arr
    else if a = mmCta 0 1 then some .r0c1Copy
    else if a = mmCta 1 0 then some .r1c0Arr
    else none
  roster c := if c = mmBarCounter then some [mmCta 0 0, mmCta 1 0] else none
  abstractInitial _ := 0
  cells := plainCellWrites

def mmInit : DistState :=
  { numRanks := 2, cell := fun _ => MemCell.real 0, context := fun _ => plainAgentCtx }

private theorem mmCta_ne_00_01 : mmCta 0 0 ≠ mmCta 0 1 := by simp [mmCta]
private theorem mmCta_ne_00_10 : mmCta 0 0 ≠ mmCta 1 0 := by simp [mmCta]
private theorem mmCta_ne_01_10 : mmCta 0 1 ≠ mmCta 1 0 := by simp [mmCta]

/-- Finding 1 S4 counterexample (holds for BOTH `.global` and `.ownRank`):
rank 1 CTA 0 reads `mmSymmInCell` after `barrier_all` before rank 0 CTA 1 writes it. -/
theorem oneShotMultimem_missing_preBarrier_dataRace (reach : ShmemReach) :
    ∃ sched final,
      Run (oneShotMMLaunch reach) ((oneShotMMLaunch reach).initial mmInit) sched final ∧
      DataRace (oneShotMMLaunch reach) final.history := by
  let L := oneShotMMLaunch reach
  let s0 := L.initial mmInit
  have h1 : step L s0 (.agent (mmCta 0 0)) _ :=
    step.segment (pc := .r0c0Arr) (seg := idleSeg (mmCta 0 0))
      (by simp [s0, L, Launch.initial, oneShotMMLaunch]) rfl rfl (by intro p hp; simp [idleSeg] at hp) rfl
  let s1 := stepTarget' h1
  have h2 : step L s1 (.agent (mmCta 0 0)) _ :=
    step.fire (h := mmBarArr 0) (k := fun _ => .r0c0Wait)
      (by simp [s1, L, oneShotMMLaunch, oneShotMMProg, Next.cursor])
      (fun x hx => by simp at hx; subst hx; exact agent_within_self' _)
      (FireGroup.cons (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, mmBarArr, mmBarCounter])
        (by simp [Event.accesses, Bump.accesses, mmBarArr, mmBarCounter])
        (not_pendingFence_nil' rfl)
        (Fire.bump _ _ 0 (fun _ => by
          simp [Machine.count?, mmBarCounter, Counter.value, s1, s0, Launch.initial,
            Machine.trace, Occurrence.event?, L, oneShotMMLaunch, Launch.initialCount]))
        (FireGroup.nil _))
  let s2 := stepTarget' h2
  have h3 : step L s2 (.agent (mmCta 1 0)) _ :=
    step.segment (pc := .r1c0Arr) (seg := idleSeg (mmCta 1 0))
      (by simp [s2, s1, s0, L, Launch.initial, oneShotMMLaunch, mmCta_ne_00_10.symm, mmCta_ne_01_10.symm])
      rfl rfl (by intro p hp; simp [idleSeg] at hp) rfl
  let s3 := stepTarget' h3
  have h4 : step L s3 (.agent (mmCta 1 0)) _ :=
    step.fire (h := mmBarArr 1) (k := fun _ => .r1c0Wait)
      (by simp [s3, L, oneShotMMLaunch, oneShotMMProg, Next.cursor])
      (fun x hx => by simp at hx; subst hx; exact agent_within_self' _)
      (FireGroup.cons (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, mmBarArr, mmBarCounter])
        (by simp [Event.accesses, Bump.accesses, mmBarArr, mmBarCounter])
        (not_pendingFence_nil' rfl)
        (Fire.bump _ _ 1 (fun _ => by
          simp [Machine.count?, mmBarCounter, Counter.value, s3, s2, s1, s0, Launch.initial,
            Machine.trace, Occurrence.event?, mmBarArr, Event.bump?, SignalOp.apply,
            L, oneShotMMLaunch, Launch.initialCount]))
        (FireGroup.nil _))
  let s4 := stepTarget' h4
  have h5 : step L s4 (.agent (mmCta 1 0)) _ :=
    step.segment (pc := .r1c0Wait) (seg := idleSeg (mmCta 1 0))
      (by simp [s4]) rfl rfl (by intro p hp; simp [idleSeg] at hp) rfl
  let s5 := stepTarget' h5
  have h6 : step L s5 (.agent (mmCta 1 0)) _ :=
    step.fire (h := mmBarWait 1) (k := fun _ => .r1c0Read)
      (by simp [s5, L, oneShotMMLaunch, oneShotMMProg, Next.cursor])
      (fun x hx => by simp at hx; subst hx; exact agent_within_self' _)
      (FireGroup.cons (by simp [Event.AccessibleBy, Event.accesses, mmBarWait, mmBarCounter])
        (by simp [Event.accesses, mmBarWait, mmBarCounter])
        (not_pendingFence_nil' rfl)
        (Fire.wait _ _ _ _ _ 2
          (by simp [Machine.count?, mmBarCounter, Counter.value, s5, s4, s3, s2, s1, s0, Launch.initial,
                Machine.trace, Occurrence.event?, mmBarArr, Event.bump?, SignalOp.apply,
                L, oneShotMMLaunch, Launch.initialCount])
          (by simp [Cmp.holds]))
        (FireGroup.nil _))
  let s6 := stepTarget' h6
  have h7 : step L s6 (.agent (mmCta 1 0)) _ :=
    step.segment (pc := .r1c0Read) (seg := mmReadSeg) (by simp [s6]) rfl rfl (by
      intro p hp
      simp only [mmReadSeg, segRead, Set.mem_union, Set.mem_singleton_iff, Set.mem_empty_iff_false, or_false] at hp
      subst hp
      refine ⟨?_, ?_⟩
      · simp [AccessibleAt, Accessible, L, oneShotMMLaunch, mmSymmInCell]
      · intro hin
        simp [InFlight, Transfer.pending, s6, s5, s4, s3, s2, s1, s0, Launch.initial,
          Machine.trace, Occurrence.event?, mmBarArr, mmBarWait] at hin) rfl
  let s7 := stepTarget' h7
  have h8 : step L s7 (.agent (mmCta 0 1)) _ :=
    step.segment (pc := .r0c1Copy) (seg := mmWriteSeg)
      (by simp [s7, s6, s5, s4, s3, s2, s1, s0, L, Launch.initial, oneShotMMLaunch, mmCta_ne_00_01.symm, mmCta_ne_01_10])
      rfl rfl (by
      intro p hp
      simp only [mmWriteSeg, segWrite, Set.mem_union, Set.mem_singleton_iff, Set.mem_empty_iff_false, false_or] at hp
      subst hp
      refine ⟨?_, ?_⟩
      · simp [AccessibleAt, Accessible, mmSymmInCell, mmCta, Agent.rankOf]
      · intro hin
        simp [InFlight, Transfer.pending, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial,
          Machine.trace, Occurrence.event?, mmBarArr, mmBarWait] at hin) rfl
  let s8 := stepTarget' h8
  refine ⟨_, s8,
    .cons h1 (.cons h2 (.cons h3 (.cons h4 (.cons h5 (.cons h6 (.cons h7 (.cons h8 (.nil _)))))))), ?_⟩
  refine ⟨6, 7,
    Occurrence.segment (mmCta 1 0) {mmSymmInCell} ∅,
    Occurrence.segment (mmCta 0 1) ∅ {mmSymmInCell},
    mmSymmInCell, .load, .store, .plain, .plain, by omega, ?_, ?_, ?_, ?_, Or.inr rfl, id, ?_⟩
  · simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, mmReadSeg, segRead]
  · simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, mmWriteSeg, segWrite]
  · simp [Occurrence.access]
  · simp [Occurrence.access]
  · intro hb
    have hfirst : ∀ k, HB L s8.history mmSymmInCell 6 k → ∃ j, DirectHB L s8.history mmSymmInCell 6 j := by
      intro k hk; induction hk with
      | single e => exact ⟨_, e⟩
      | tail _ _ ih => exact ih
    obtain ⟨j, x, y, hx, hy, hlt, hkind⟩ := hfirst 7 hb
    have hlen : s8.history.length = 8 := by simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial]
    have hjlt : j < 8 := by rw [← hlen]; exact lt_length_of_getElem?_eq_some hy
    have hj7 : j = 7 := by omega
    subst hj7
    have h6' : s8.history[6]? = some (Occurrence.segment (mmCta 1 0) {mmSymmInCell} ∅) := by
      simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, mmReadSeg, segRead]
    have h7' : s8.history[7]? = some (Occurrence.segment (mmCta 0 1) ∅ {mmSymmInCell}) := by
      simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, mmWriteSeg, segWrite]
    rw [h6'] at hx; cases hx
    rw [h7'] at hy; cases hy
    rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hcnt | hbar | hq
    · simp only [Occurrence.program?, Option.some.injEq] at hpx hpy
      exact mmCta_ne_01_10 (hpy.trans hpx.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hev, _⟩ := hround
      rw [h6'] at hev; simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hev, _⟩ := hcnt
      rw [h6'] at hev; simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
      rw [h6'] at hdel; cases hdel
    · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hq
      rw [h6'] at hdel; cases hdel

theorem oneShotMultimem_missing_preBarrier_not_drf (reach : ShmemReach) :
    ¬ DRF (oneShotMMLaunch reach) mmInit := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := oneShotMultimem_missing_preBarrier_dataRace reach
  exact hdrf sched final run hrace

/-! ## Finding 2: `TwoShot` (`AR:451-528`) Non-Divisible `cdiv` OOB & `symm_out`/`symm_recv` Overlap -/

/-- For every `W ≥ 2` and every element count `n` not divisible by `W`, `two_shot`'s
per-rank chunk size `s = cdiv n W = (n + W - 1) / W` (`AR:458`) satisfies:
1. `n < W * s` (rank `W - 1`'s `putmem_signal_block` reads past `input_ptr[0..n)`);
2. the final cell `idx := W * s - 1` of rank `W - 1`'s `symm_out` slice `[(W - 1)*s, W*s)`
   satisfies `n ≤ idx`, aliasing `symm_recv[idx - n]` (since `symm_recv = symm_out + n`, `AR:462`). -/
theorem twoShot_cdiv_oob_and_overlap (W n : Nat) (hW : 2 ≤ W) (hndiv : ¬ (W ∣ n)) :
    let s := (n + W - 1) / W
    n < W * s ∧ 0 < s ∧ (W - 1) * s ≤ W * s - 1 ∧ n ≤ W * s - 1 := by
  intro s
  have hmod : 0 < n % W := Nat.pos_of_ne_zero (fun h => hndiv (Nat.dvd_of_mod_eq_zero h))
  have hlt : n % W < W := Nat.mod_lt n (by omega)
  have hdiv : n = W * (n / W) + n % W := (Nat.div_add_mod n W).symm
  have hmul : W * (n / W + 1) = W * (n / W) + W := Nat.mul_succ W (n / W)
  have hs : s = n / W + 1 := by
    have h1 : n + W - 1 = W * (n / W + 1) + (n % W - 1) := by omega
    have hrem : (n % W - 1) / W = 0 := Nat.div_eq_of_lt (by omega)
    show (n + W - 1) / W = n / W + 1
    rw [h1, Nat.mul_add_div (by omega), hrem, Nat.add_zero]
  rw [hs]
  have hWs : n < W * (n / W + 1) := by omega
  have hle : (W - 1) * (n / W + 1) ≤ W * (n / W + 1) - 1 := by
    have hsub : W * (n / W + 1) = (W - 1) * (n / W + 1) + (n / W + 1) := by
      cases W with | zero => omega | succ k => simp [Nat.succ_mul]
    have hpos : 1 ≤ n / W + 1 := Nat.succ_le_succ (Nat.zero_le _)
    omega
  exact ⟨hWs, Nat.succ_pos _, hle, by omega⟩

/-- Concrete `W = 2, n = 3` witness for Finding 2: `s = cdiv 3 2 = 2`, so rank 1's slice
`[2, 4)` hits flat offset `3 = n + 0` (`symm_recv[0]`). -/
theorem twoShot_w2_n3_witness :
    let s := (3 + 2 - 1) / 2
    s = 2 ∧ 3 < 2 * s ∧ 1 * s < 3 ∧ 3 < 2 * s := by
  decide

private def tsAliasedReg : RegionName := ⟨"two_shot_symm_buf"⟩
private def tsAliasedCell : Addr := ⟨.global 1, tsAliasedReg, 3⟩
private def tsReadSeg : Segment := segRead (mmCta 1 0) tsAliasedCell
private def tsWriteSeg : Segment := segWrite (mmCta 1 1) tsAliasedCell (MemCell.real 1)

inductive TwoShotOverlapPC where
  | cta0ReadRecv0 | cta1WriteOut3
  deriving DecidableEq

private def twoShotOverlapProg (_a : Agent) : AgentProgram TwoShotOverlapPC where
  segment
    | .cta0ReadRecv0 => tsReadSeg
    | .cta1WriteOut3 => tsWriteSeg
  next _ _ := .finish

/-- 2-CTA S4 operational model of the `TwoShot` overlap on rank 1 inside
`kernel_ring_reduce_non_tma` (`AR:494`): CTA 0 reads `symm_recv[0]` while CTA 1 writes the
aliased cell `symm_out[n]`. Stands for the kernel with `BLOCK_SIZE = 1` at `W = 2, n = 3`
(flat offset 3), or for host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE` (e.g., `W = 2,
n = 2*B + 1`, where CTA 1 writes `symm_out[n]` in block 1 while CTA 0 reads `symm_recv[0]`
in block 0). At `n = 3` with the host's `BLOCK_SIZE` (`AR:772`), both accesses fall in CTA 0. -/
def twoShotOverlapLaunch (reach : ShmemReach) : Launch TwoShotOverlapPC where
  gridRank := fun _ => 1
  symm := fun r => r == tsAliasedReg
  reach := reach
  program := twoShotOverlapProg
  start a :=
    if a = mmCta 1 0 then some .cta0ReadRecv0
    else if a = mmCta 1 1 then some .cta1WriteOut3
    else none
  roster _ := none
  abstractInitial _ := 0
  cells := plainCellWrites

private theorem mmCta_ne_10_11 : mmCta 1 0 ≠ mmCta 1 1 := by simp [mmCta]

theorem twoShot_overlap_dataRace (reach : ShmemReach) :
    ∃ sched final,
      Run (twoShotOverlapLaunch reach) ((twoShotOverlapLaunch reach).initial mmInit) sched final ∧
      DataRace (twoShotOverlapLaunch reach) final.history := by
  let L := twoShotOverlapLaunch reach
  let s0 := L.initial mmInit
  have h1 : step L s0 (.agent (mmCta 1 0)) _ :=
    step.segment (pc := .cta0ReadRecv0) (seg := tsReadSeg)
      (by simp [s0, L, Launch.initial, twoShotOverlapLaunch]) rfl rfl (by
      intro p hp
      simp only [tsReadSeg, segRead, Set.mem_union, Set.mem_singleton_iff, Set.mem_empty_iff_false, or_false] at hp
      subst hp
      exact ⟨by simp [AccessibleAt, Accessible, tsAliasedCell, mmCta, Agent.rankOf],
        by intro hin; simp [InFlight, Transfer.pending, s0, Launch.initial, Machine.trace] at hin⟩) rfl
  let s1 := stepTarget' h1
  have h2 : step L s1 (.agent (mmCta 1 1)) _ :=
    step.segment (pc := .cta1WriteOut3) (seg := tsWriteSeg)
      (by simp [s1, s0, L, Launch.initial, twoShotOverlapLaunch, mmCta_ne_10_11.symm]) rfl rfl (by
      intro p hp
      simp only [tsWriteSeg, segWrite, Set.mem_union, Set.mem_singleton_iff, Set.mem_empty_iff_false, false_or] at hp
      subst hp
      exact ⟨by simp [AccessibleAt, Accessible, tsAliasedCell, mmCta, Agent.rankOf],
        by intro hin; simp [InFlight, Transfer.pending, s1, s0, Launch.initial, Machine.trace, Occurrence.event?] at hin⟩) rfl
  let s2 := stepTarget' h2
  refine ⟨[.agent (mmCta 1 0), .agent (mmCta 1 1)], s2, .cons h1 (.cons h2 (.nil _)), ?_⟩
  refine ⟨0, 1,
    Occurrence.segment (mmCta 1 0) {tsAliasedCell} ∅,
    Occurrence.segment (mmCta 1 1) ∅ {tsAliasedCell},
    tsAliasedCell, .load, .store, .plain, .plain, by omega, ?_, ?_, ?_, ?_, Or.inr rfl, id, ?_⟩
  · simp [s2, s1, s0, Launch.initial, tsReadSeg, segRead]
  · simp [s2, s1, s0, Launch.initial, tsWriteSeg, segWrite]
  · simp [Occurrence.access]
  · simp [Occurrence.access]
  · intro hb
    have hfirst : ∀ k, HB L s2.history tsAliasedCell 0 k → ∃ j, DirectHB L s2.history tsAliasedCell 0 j := by
      intro k hk; induction hk with
      | single e => exact ⟨_, e⟩
      | tail _ _ ih => exact ih
    obtain ⟨j, x, y, hx, hy, hlt, hkind⟩ := hfirst 1 hb
    have hlen : s2.history.length = 2 := by simp [s2, s1, s0, Launch.initial]
    have hjlt : j < 2 := by rw [← hlen]; exact lt_length_of_getElem?_eq_some hy
    have hj1 : j = 1 := by omega
    subst hj1
    have h0' : s2.history[0]? = some (Occurrence.segment (mmCta 1 0) {tsAliasedCell} ∅) := by
      simp [s2, s1, s0, Launch.initial, tsReadSeg, segRead]
    have h1' : s2.history[1]? = some (Occurrence.segment (mmCta 1 1) ∅ {tsAliasedCell}) := by
      simp [s2, s1, s0, Launch.initial, tsWriteSeg, segWrite]
    rw [h0'] at hx; cases hx
    rw [h1'] at hy; cases hy
    rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hcnt | hbar | hq
    · simp only [Occurrence.program?, Option.some.injEq] at hpx hpy
      exact mmCta_ne_10_11 (hpx.trans hpy.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hev, _⟩ := hround
      rw [h0'] at hev; simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hev, _⟩ := hcnt
      rw [h0'] at hev; simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar
      rw [h0'] at hdel; cases hdel
    · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hq
      rw [h0'] at hdel; cases hdel

theorem twoShot_overlap_not_drf (reach : ShmemReach) :
    ¬ DRF (twoShotOverlapLaunch reach) mmInit := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := twoShot_overlap_dataRace reach
  exact hdrf sched final run hrace

/-! ## Finding 3: `TwoShot_Multimem_ST` (`AR:532-601`) Floor Division Drops Remainder Tiles -/

/-- For every `W ≥ 2` and every `totalTiles` not divisible by `W`, `two_shot_multimem_st`'s
floor division `tilesPerRank = totalTiles / W` (`AR:549`) covers strictly fewer than
`totalTiles` tiles, leaving tile `totalTiles - 1` visited by no rank. -/
theorem twoShotMultimemSt_dropped_tiles (W totalTiles : Nat) (_hW : 2 ≤ W) (hndiv : ¬ (W ∣ totalTiles)) :
    let tilesPerRank := totalTiles / W
    W * tilesPerRank < totalTiles ∧
    (0 < totalTiles) ∧
    ∀ (r : Fin W) (localIdx : Nat), localIdx < tilesPerRank →
      r.val * tilesPerRank + localIdx ≠ totalTiles - 1 := by
  intro tilesPerRank
  have hmod : 0 < totalTiles % W := Nat.pos_of_ne_zero (fun h => hndiv (Nat.dvd_of_mod_eq_zero h))
  have hdiv : totalTiles = W * tilesPerRank + totalTiles % W := (Nat.div_add_mod totalTiles W).symm
  have hlt : W * tilesPerRank < totalTiles := by omega
  refine ⟨hlt, by omega, fun r localIdx hloc heq => ?_⟩
  have hbound : r.val * tilesPerRank + localIdx < W * tilesPerRank := by
    have hr : r.val + 1 ≤ W := r.isLt
    have hmul : (r.val + 1) * tilesPerRank ≤ W * tilesPerRank := Nat.mul_le_mul_right tilesPerRank hr
    have : r.val * tilesPerRank + tilesPerRank = (r.val + 1) * tilesPerRank := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  omega

/-- Concrete `W = 2, totalTiles = 3` witness for Finding 3: `tilesPerRank = 1`,
ranks cover tiles 0 and 1, dropping tile 2. -/
theorem twoShotMultimemSt_w2_t3_witness :
    let tilesPerRank := 3 / 2
    tilesPerRank = 1 ∧ 2 * tilesPerRank < 3 ∧
    ∀ (r : Fin 2) (localIdx : Nat), localIdx < tilesPerRank → r.val * tilesPerRank + localIdx ≠ 2 := by
  have := twoShotMultimemSt_dropped_tiles 2 3 (by omega) (by decide)
  exact ⟨by decide, this.1, this.2.2⟩

/-! ## Finding 4: `DoubleTree` (`AR:219-333`) Remote-Pull Reliance Under `reach = .ownRank` -/

private def dtDataReg : RegionName := ⟨"dt_symm_data"⟩
private def dtSigReg : RegionName := ⟨"dt_symm_sig"⟩
private def dtChildCell : Addr := ⟨.global 1, dtDataReg, 0⟩
private def dtParentSig : Addr := ⟨.global 0, dtSigReg, 0⟩
private def dtSigOp : Emission :=
  ⟨mmCta 1 0, .bump ⟨.word dtParentSig, .set, 1, .shmem .release⟩, .noValue⟩
private def dtWaitSig : Emission :=
  ⟨mmCta 0 0, .wait (.word dtParentSig) .eq 1 (.shmem .acquire), .noValue⟩

/-- Scope-level theorem for Finding 4: under `reach = .ownRank`, `signal_op` (child rank 1)
to `signal_wait_until` (parent rank 0) creates NO `SyncEdge` for the child's data cell
`dtChildCell` in `.global 1` (by `SyncEdge.shmem_ownRank`). -/
theorem doubleTree_ownRank_no_syncEdge :
    ¬ SyncEdge .ownRank dtChildCell (dtSigOp.actor, dtSigOp.event) (dtWaitSig.actor, dtWaitSig.event) := by
  intro hs
  have hsp := SyncEdge.shmem_ownRank hs (c := .word dtParentSig) (o := .acquire) (by simp [dtWaitSig, Event.acquireOf?])
  simp [dtChildCell, dtWaitSig, mmCta, Agent.rankOf] at hsp

private def dtChildWriteSeg : Segment := segWrite (mmCta 1 0) dtChildCell (MemCell.real 1)
private def dtParentPullSeg : Segment := segRead (mmCta 0 0) dtChildCell

inductive DoubleTreePC where
  | childWrite | childDone
  | parentWait | parentPull
  deriving DecidableEq

private def doubleTreeProg (a : Agent) : AgentProgram DoubleTreePC where
  segment
    | .childWrite => dtChildWriteSeg
    | .parentPull => dtParentPullSeg
    | _ => idleSeg a
  next pc _ :=
    match pc with
    | .childWrite => .emitGroup dtSigOp [] (fun _ => .childDone)
    | .childDone => .finish
    | .parentWait => .emitGroup dtWaitSig [] (fun _ => .parentPull)
    | .parentPull => .finish

/-- Minimal 2-rank S4 model of `DoubleTree` under `reach = .ownRank` only, matching the
down-pass of `tree_b` at `W = 2` (`AR:291,303,312,324`): root rank 1 writes `dtChildCell`
(`symm_input_ptr` in `.global 1`, `AR:291`) and signals `dtParentSig` (in `.global 0`, `AR:324`);
child rank 0 waits on `dtParentSig` (`AR:303`) and pulls `dtChildCell` via `remote_ptr` (`AR:312`).
(The up-pass remote-pull sites `AR:287,289` follow the same pattern once an interior child exists
at `W ≥ 4`.) -/
def doubleTreeOwnRankLaunch : Launch DoubleTreePC where
  gridRank := fun _ => 1
  symm := fun r => r == dtDataReg || r == dtSigReg
  reach := .ownRank
  program := doubleTreeProg
  start a :=
    if a = mmCta 1 0 then some .childWrite
    else if a = mmCta 0 0 then some .parentWait
    else none
  roster _ := none
  abstractInitial _ := 0
  cells := plainCellWrites

def dtInit : DistState :=
  { numRanks := 2, cell := fun _ => MemCell.of .nat 0, context := fun _ => plainAgentCtx }

/-- Finding 4 S4 model counterexample at `reach = .ownRank`:
even though child signals before parent waits, under `.ownRank` no `HB` edge on `dtChildCell`
(`Space.global 1`) crosses from child (rank 1) to parent (rank 0), yielding a `DataRace`.
(Classified as an undocumented reliance / model counterexample under `.ownRank`, matching
`PrimitiveSources.md` D9 and E-NV10, not a confirmed hardware defect.) -/
theorem doubleTree_ownRank_dataRace :
    ∃ sched final,
      Run doubleTreeOwnRankLaunch (doubleTreeOwnRankLaunch.initial dtInit) sched final ∧
      DataRace doubleTreeOwnRankLaunch final.history := by
  let L := doubleTreeOwnRankLaunch
  let s0 := L.initial dtInit
  -- Step 1: child (1,0) writes dtChildCell -> waiting dtSigOp
  have h1 : step L s0 (.agent (mmCta 1 0)) _ :=
    step.segment (pc := .childWrite) (seg := dtChildWriteSeg)
      (by simp [s0, L, Launch.initial, doubleTreeOwnRankLaunch]) rfl rfl (by
      intro p hp
      simp only [dtChildWriteSeg, segWrite, Set.mem_union, Set.mem_singleton_iff, Set.mem_empty_iff_false, false_or] at hp
      subst hp
      exact ⟨by simp [AccessibleAt, Accessible, dtChildCell, mmCta, Agent.rankOf],
        by intro hin; simp [InFlight, Transfer.pending, s0, Launch.initial, Machine.trace] at hin⟩) rfl
  let s1 := stepTarget' h1
  -- Step 2: child (1,0) fires dtSigOp (sets dtParentSig = 1)
  have h2 : step L s1 (.agent (mmCta 1 0)) _ :=
    step.fire (h := dtSigOp) (k := fun _ => .childDone)
      (by simp [s1, L, doubleTreeOwnRankLaunch, doubleTreeProg, Next.cursor])
      (fun x hx => by simp at hx; subst hx; exact agent_within_self' _)
      (FireGroup.cons
        (fun k p m hmem => by
          simp only [dtSigOp, Event.accesses, Bump.accesses, List.mem_singleton] at hmem; cases hmem
          simp [AccessibleAt, Accessible, L, doubleTreeOwnRankLaunch, dtParentSig])
        (by intro k p m _ hin
            simp [InFlight, Transfer.pending, s1, s0, Launch.initial, Machine.trace, Occurrence.event?] at hin)
        (not_pendingFence_nil' rfl)
        (Fire.bump _ _ 0 (fun h => by cases h))
        (FireGroup.nil _))
  let s2 := stepTarget' h2
  -- Step 3: parent (0,0) idle -> waiting dtWaitSig
  have h3 : step L s2 (.agent (mmCta 0 0)) _ :=
    step.segment (pc := .parentWait) (seg := idleSeg (mmCta 0 0))
      (by simp [s2, s1, s0, L, Launch.initial, doubleTreeOwnRankLaunch, mmCta_ne_00_10]) rfl rfl
      (by intro p hp; simp [idleSeg] at hp) rfl
  let s3 := stepTarget' h3
  -- Step 4: parent (0,0) fires dtWaitSig (reads dtParentSig = 1)
  have hs3_sig : s3.mem.cell dtParentSig = MemCell.of .nat 1 := by
    change (DistState.putCell s1.mem dtParentSig (MemCell.of .nat 1)).cell dtParentSig = MemCell.of .nat 1
    exact DistState.cell_putCell _ _ _
  have h4 : step L s3 (.agent (mmCta 0 0)) _ :=
    step.fire (h := dtWaitSig) (k := fun _ => .parentPull)
      (by simp [s3, L, doubleTreeOwnRankLaunch, doubleTreeProg, Next.cursor])
      (fun x hx => by simp at hx; subst hx; exact agent_within_self' _)
      (FireGroup.cons
        (fun k p m hmem => by
          simp only [dtWaitSig, Event.accesses, List.mem_singleton] at hmem; cases hmem
          simp [AccessibleAt, Accessible, dtParentSig, dtWaitSig, mmCta, Agent.rankOf])
        (by intro k p m _ hin
            simp [InFlight, Transfer.pending, s3, s2, s1, s0, Launch.initial, Machine.trace,
              Occurrence.event?, dtSigOp] at hin)
        (not_pendingFence_nil' rfl)
        (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hs3_sig, MemCell.readAs_of_same]) (by simp [Cmp.holds]))
        (FireGroup.nil _))
  let s4 := stepTarget' h4
  -- Step 5: parent (0,0) executes dtParentPullSeg (plain remote_ptr load of dtChildCell in .global 1)
  have h5 : step L s4 (.agent (mmCta 0 0)) _ :=
    step.segment (pc := .parentPull) (seg := dtParentPullSeg) (by simp [s4]) rfl rfl (by
      intro p hp
      simp only [dtParentPullSeg, segRead, Set.mem_union, Set.mem_singleton_iff, Set.mem_empty_iff_false, or_false] at hp
      subst hp
      exact ⟨by simp [AccessibleAt, Accessible, L, doubleTreeOwnRankLaunch, dtChildCell],
        by intro hin
           simp [InFlight, Transfer.pending, s4, s3, s2, s1, s0, Launch.initial, Machine.trace,
             Occurrence.event?, dtSigOp, dtWaitSig] at hin⟩) rfl
  let s5 := stepTarget' h5
  refine ⟨_, s5, .cons h1 (.cons h2 (.cons h3 (.cons h4 (.cons h5 (.nil _))))), ?_⟩
  -- Race between index 0 (childWrite) and index 4 (parentPull) on dtChildCell
  refine ⟨0, 4,
    Occurrence.segment (mmCta 1 0) ∅ {dtChildCell},
    Occurrence.segment (mmCta 0 0) {dtChildCell} ∅,
    dtChildCell, .store, .load, .plain, .plain, by omega, ?_, ?_, ?_, ?_, Or.inl rfl, id, ?_⟩
  · simp [s5, s4, s3, s2, s1, s0, Launch.initial, dtChildWriteSeg, segWrite]
  · simp [s5, s4, s3, s2, s1, s0, Launch.initial, dtParentPullSeg, segRead]
  · simp [Occurrence.access]
  · simp [Occurrence.access]
  · -- Prove ¬ HB L s5.history dtChildCell 0 4: every DirectHB edge from {0, 1} stays in {0, 1}!
    have h0' : s5.history[0]? = some (Occurrence.segment (mmCta 1 0) ∅ {dtChildCell}) := by
      simp [s5, s4, s3, s2, s1, s0, Launch.initial, dtChildWriteSeg, segWrite]
    have h1' : s5.history[1]? = some (Occurrence.issued (mmCta 1 0) dtSigOp) := by
      simp [s5, s4, s3, s2, s1, s0, Launch.initial]
    have h2' : s5.history[2]? = some (Occurrence.segment (mmCta 0 0) ∅ ∅) := by
      simp [s5, s4, s3, s2, s1, s0, Launch.initial, idleSeg]
    have h3' : s5.history[3]? = some (Occurrence.issued (mmCta 0 0) dtWaitSig) := by
      simp [s5, s4, s3, s2, s1, s0, Launch.initial]
    have h4' : s5.history[4]? = some (Occurrence.segment (mmCta 0 0) {dtChildCell} ∅) := by
      simp [s5, s4, s3, s2, s1, s0, Launch.initial, dtParentPullSeg, segRead]
    have hlen : s5.history.length = 5 := by simp [s5, s4, s3, s2, s1, s0, Launch.initial]
    have hclosed : ∀ i j, i ≤ 1 → DirectHB L s5.history dtChildCell i j → j ≤ 1 := by
      intro i j hi1 hd
      obtain ⟨x, y, hx, hy, hlt, hkind⟩ := hd
      have hjlt : j < 5 := by rw [← hlen]; exact lt_length_of_getElem?_eq_some hy
      by_contra hgt
      have hj234 : j = 2 ∨ j = 3 ∨ j = 4 := by omega
      have hi01 : i = 0 ∨ i = 1 := by omega
      rcases hi01 with rfl | rfl
      · -- From i = 0 (segment of mmCta 1 0) to j ∈ {2,3,4} (all mmCta 0 0): impossible
        rw [h0'] at hx; cases hx
        rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hcnt | hbar | hq
        · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst hpx
          rcases hj234 with rfl | rfl | rfl
          · rw [h2'] at hy; cases hy; simp [Occurrence.program?] at hpy; exact mmCta_ne_00_10 hpy
          · rw [h3'] at hy; cases hy; simp [Occurrence.program?] at hpy; exact mmCta_ne_00_10 hpy
          · rw [h4'] at hy; cases hy; simp [Occurrence.program?] at hpy; exact mmCta_ne_00_10 hpy
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hev, _⟩ := hround
          rw [h0'] at hev; simp [Occurrence.event?] at hev
        · simp [Occurrence.event?] at hev
        · simp [Occurrence.event?] at hev
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, hev, _⟩ := hcnt
          rw [h0'] at hev; simp [Occurrence.event?] at hev
        · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar; rw [h0'] at hdel; cases hdel
        · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hq; rw [h0'] at hdel; cases hdel
      · -- From i = 1 (dtSigOp by mmCta 1 0) to j ∈ {2,3,4}:
        -- PO fails (mmCta 0 0 ≠ mmCta 1 0); RoundEdge fails (word, not barrier);
        -- deliver fails (not initiate); SyncEdge fails by doubleTree_ownRank_no_syncEdge!;
        -- CountingEdge fails (dtSigOp is .set, not .add!); Barrier/Quiet fail (not delivered).
        rw [h1'] at hx; cases hx
        rcases hkind with ⟨a, hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨a, b, c, m, hev, hevy, _, _, hsync⟩ | hcnt | hbar | hq
        · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst hpx
          rcases hj234 with rfl | rfl | rfl
          · rw [h2'] at hy; cases hy; simp [Occurrence.program?] at hpy; exact mmCta_ne_00_10 hpy
          · rw [h3'] at hy; cases hy; simp [Occurrence.program?] at hpy; exact mmCta_ne_00_10 hpy
          · rw [h4'] at hy; cases hy; simp [Occurrence.program?] at hpy; exact mmCta_ne_00_10 hpy
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hev, _⟩ := hround
          rw [h1'] at hev; simp [Occurrence.event?, dtSigOp] at hev
        · simp [Occurrence.event?, dtSigOp] at hev
        · simp only [Occurrence.event?, Option.some.injEq] at hev; subst hev
          rcases hj234 with rfl | rfl | rfl
          · rw [h2'] at hy; cases hy; simp [Occurrence.event?] at hevy
          · rw [h3'] at hy; cases hy; simp only [Occurrence.event?, Option.some.injEq] at hevy; subst hevy
            exact doubleTree_ownRank_no_syncEdge hsync
          · rw [h4'] at hy; cases hy; simp [Occurrence.event?] at hevy
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, hev, hbmp, _⟩ := hcnt
          rw [h1'] at hev; simp [Occurrence.event?, dtSigOp] at hev
          obtain ⟨rfl, rfl⟩ := hev
          simp [Event.bump?] at hbmp
        · obtain ⟨_, _, _, _, _, _, hdel, _⟩ := hbar; rw [h1'] at hdel; cases hdel
        · obtain ⟨_, _, _, _, _, _, _, _, hdel, _⟩ := hq; rw [h1'] at hdel; cases hdel
    intro hb
    have hle1 : ∀ k, HB L s5.history dtChildCell 0 k → k ≤ 1 := by
      intro k hk
      induction hk with
      | single e => exact hclosed 0 _ (by omega) e
      | tail _ e ih => exact hclosed _ _ ih e
    have := hle1 4 hb
    omega

theorem doubleTree_ownRank_not_drf : ¬ DRF doubleTreeOwnRankLaunch dtInit := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := doubleTree_ownRank_dataRace
  exact hdrf sched final run hrace

end
end VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs
