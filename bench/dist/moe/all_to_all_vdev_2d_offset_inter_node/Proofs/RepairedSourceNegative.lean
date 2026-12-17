-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: must-fail negative controls on the primitive-body D3 launch, which is not derived from the compiled slices (dropping the primitive relay-signal waits refutes DRF/Safe/ImplementsAll; dropping C2 quiet from verbatim hop1PushTailSlice removes the delivery wait before signal_op) (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceCorresp
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D3 Negative Controls: Primitive-Body Launch & Compiled C2 Slice (`#1534`)

Two independent must-fail controls:

1. **Launch-level negative control (`repairedSliceDropRelayLaunch`):**
   On the primitive-body re-expression of `ForwardingNoIntraBar` (`repairedSliceLaunch`), drops
   ONLY the C4 relay-signal wait steps at `metaCta` steps 32 and 33 (replacing them with
   `stepPlainMembarBody` while keeping `computeOutMetaSeg`, Hop-1/Hop-2 `quiet`, C8 zeroing,
   C12/C14 waits, and all barrier rosters identical to `repairedSliceLaunch`, mirroring
   `fwdNoIntraBarDropRelayWaitLaunch`).
   Proves for arbitrary `reach : ShmemReach` (including `.ownRank`) and arbitrary `w : CellWrites`:
   - `repairedSliceDropRelayLaunch_sound` (unconditional 7-field `SoundLaunch`)
   - `repairedSliceDropRelay_stale_and_race`: reaches a concrete prefix with `dataPut 0 3` still
     `InFlight` and stale `relayCell 2 0 = noIntraBf16Cell 7` while `metaCta 2` has already
     initiated `fwdPut 0 3`, AND reaches a concrete signed `DataRace` on `relayDataCell 0 0 3 0`,
     refuting `DRF`, `Safe`, and `ImplementsAll`.
   - Contrasts on the exact same `(noIntraNegParams, noIntraNegInit)` against `repairedSliceLaunch`,
     which passes the full positive bundle (`repairedSlice_noIntraNeg_positive`).

2. **Syntactic compiled C2 slice-level control (`hop1PushTailNoQuietSlice`):**
   Drops `libshmem_device.quiet()` from the verbatim compiled `hop1PushTailSlice` (`fixed.py:239-249`,
   reproducing the unpatched pinned L222–226 push tail) and proves via `flatEvents` that the
   compiled `triton_dist` lowering emits NO `.wait (.delivered ...)` event before the
   `per_node_data_signal` `ADD 1`, contrasting directly with `verbatim_hop1PushTail_lowers`
   (syntactic event-list check; no launch-level bundle failure is proved for this slice control). -/

namespace VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceNegative
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCuts
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceCorresp

/-! ## 1. Launch-Level Must-Fail Control: Dropping the Primitive Relay Waits -/

/-- **Must-Fail Control on `repairedSliceDropRelayLaunch` (arbitrary `reach`, arbitrary `w`):**
Starting from the primitive-body launch `repairedSliceLaunch` (the model re-expressed; not derived from the compiled slices) with every other repair
intact and dropping ONLY the primitive relay-signal waits at `metaCta` steps 32–33 (`stepSignalWaitGe1Body "relay_signal" 0/1`, replaced by `stepPlainMembarBody`; `c4RelayWaitSlice` is not used by the launch):
1. reaches a prefix `mid` where `dataPut 0 noIntraNegParams 0 3` is still `InFlight` with stale
   `relayCell 2 0 = noIntraBf16Cell 7 ≠ noIntraBf16Cell 9 = inputCell 0 0` while `metaCta 2` has
   already initiated `fwdPut 0 noIntraNegParams 0 3`;
2. reaches a concrete signed `DataRace` on `noIntraNegParams.relayDataCell 0 0 3 0`;
3. refutes `DRF`, `Safe`, and `ImplementsAll` against `Postcondition 1 noIntraNegParams noIntraNegInit`. -/
theorem repairedSliceDropRelay_stale_and_race (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w)
        ((repairedSliceDropRelayLaunch 1 reach noIntraNegParams w).initial noIntraNegInit) sched mid ∧
      InFlight mid.trace (noIntraNegParams.relayDataCell 0 0 3 0) ∧
      mid.mem.cell (noIntraNegParams.relayDataCell 0 0 3 0) = noIntraBf16Cell 7 ∧
      noIntraNegInit.cell (noIntraNegParams.sendDataCell 0 3 0) = noIntraBf16Cell 9 ∧
      ∃ o ∈ mid.pending, o.transfer = fwdPut 0 noIntraNegParams 0 3) ∧
    (∃ sched final,
      Run (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w)
        ((repairedSliceDropRelayLaunch 1 reach noIntraNegParams w).initial noIntraNegInit) sched final ∧
      DataRace (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) final.history) ∧
    ¬ DRF (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) noIntraNegInit ∧
    ¬ Safe (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) noIntraNegInit ∧
    ¬ ImplementsAll (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) := by
  have hm := launch_meta_eq Bool.true 1 reach noIntraNegParams w
  obtain ⟨⟨schedMid, mid₂, runMid₂, hInF₂, hStale₂, hSrc, ⟨oF, hoF, htrF⟩⟩,
          ⟨schedFin, fin₂, runFin₂, hRace₂⟩, _, _, _⟩ :=
    fwdNoIntraBarDropRelay_stale_and_race reach w
  obtain ⟨mid₁, runMid₁, hsimMid⟩ :=
    sliceSim_run_bwd (dropRelay := Bool.true)
      (sliceSim_initial Bool.true 1 reach noIntraNegParams w noIntraNegInit) runMid₂
  obtain ⟨fin₁, runFin₁, hsimFin⟩ :=
    sliceSim_run_bwd (dropRelay := Bool.true)
      (sliceSim_initial Bool.true 1 reach noIntraNegParams w noIntraNegInit) runFin₂
  have hRace₁ : DataRace (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) fin₁.history := by
    rw [dataRace_eq_of_meta hm.2.2.1 hm.2.2.2.2.2.1 hm.2.2.2.2.2.2.2, hsimFin.history_eq]
    exact hRace₂
  have hNotDrf : ¬ DRF (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) noIntraNegInit :=
    fun h => h schedFin fin₁ runFin₁ hRace₁
  refine ⟨⟨schedMid, mid₁, runMid₁, ?_, ?_, hSrc, ⟨oF, hsimMid.pending_eq.symm ▸ hoF, htrF⟩⟩,
          ⟨schedFin, fin₁, runFin₁, hRace₁⟩,
          hNotDrf, fun h => hNotDrf h.2.1, fun h => hNotDrf h.1.2.1⟩
  · simpa only [Machine.trace, hsimMid.history_eq] using hInF₂
  · rw [hsimMid.cell_eq]; exact hStale₂

/-- Concrete reachable `DataRace` on `repairedSliceDropRelayLaunch` (arbitrary `reach`). -/
theorem repairedSliceDropRelay_race (reach : ShmemReach) (w : CellWrites) :
    ∃ sched final,
      Run (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w)
        ((repairedSliceDropRelayLaunch 1 reach noIntraNegParams w).initial noIntraNegInit) sched final ∧
      DataRace (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) final.history :=
  (repairedSliceDropRelay_stale_and_race reach w).2.1

/-- `¬ DRF` on `repairedSliceDropRelayLaunch` (arbitrary `reach`). -/
theorem repairedSliceDropRelay_not_drf (reach : ShmemReach) (w : CellWrites) :
    ¬ DRF (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) noIntraNegInit :=
  (repairedSliceDropRelay_stale_and_race reach w).2.2.1

/-- `¬ Safe` on `repairedSliceDropRelayLaunch` (arbitrary `reach`). -/
theorem repairedSliceDropRelay_not_safe (reach : ShmemReach) (w : CellWrites) :
    ¬ Safe (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) noIntraNegInit :=
  (repairedSliceDropRelay_stale_and_race reach w).2.2.2.1

/-- `¬ ImplementsAll` on `repairedSliceDropRelayLaunch` (arbitrary `reach`). -/
theorem repairedSliceDropRelay_not_implements_all (reach : ShmemReach) (w : CellWrites) :
    ¬ ImplementsAll (repairedSliceDropRelayLaunch 1 reach noIntraNegParams w) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) :=
  (repairedSliceDropRelay_stale_and_race reach w).2.2.2.2

/-- Exact contrast on `(noIntraNegParams, noIntraNegInit)`: the full repaired primitive-body launch
`repairedSliceSingleLaunch` passes `SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`,
`Completes`, and `ImplementsAll` on the exact same instance where dropping C4 races! -/
theorem repairedSlice_noIntraNeg_positive (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (repairedSliceSingleLaunch reach noIntraNegParams w) ∧
    DRF (repairedSliceSingleLaunch reach noIntraNegParams w) noIntraNegInit ∧
    CanCompleteFromEveryPrefix (repairedSliceSingleLaunch reach noIntraNegParams w) noIntraNegInit ∧
    Completes (repairedSliceSingleLaunch reach noIntraNegParams w) noIntraNegInit ∧
    ImplementsAll (repairedSliceSingleLaunch reach noIntraNegParams w) noIntraNegInit
      (Postcondition 1 noIntraNegParams noIntraNegInit) := by
  have host : D3HostLaunch2x2 noIntraNegParams 40 8
      (7 * (noIntraNegParams.maxNumToken * noIntraNegParams.H)) :=
    D3HostLaunch2x2.canonical noIntraNegParams (by decide)
      (by intro s tn; fin_cases s <;> fin_cases tn <;> decide) (by decide)
  have hb := repairedSlice_single_bundle reach noIntraNegParams w host noIntraNegInit_valid
  exact ⟨hb.1, hb.2.1, hb.2.2.2.1, hb.2.2.2.2.1, hb.2.2.2.2.2⟩

/-! ## 2. Compiled C2 Slice-Level Negative Control: Dropping `quiet()` from `hop1PushTailSlice` -/

section c2_neg
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Unpatched C2 push-tail slice: identical to `hop1PushTailSlice` (`fixed.py:239-249`) EXCEPT
`libshmem_device.quiet()` (repair C2, `fixed.py:240`) is deleted (reproducing pinned L222–226). -/
def hop1PushTailNoQuietSlice (signal_pad : RegionName) (local_world_size : Nat) : Body :=
  with_triton_signature c2TailSliceSig in triton {
    rank = dl.rank()
    node_id = rank // local_world_size
    per_node_data_signal = signal_pad + 1
    membar(scope="gl")
    libshmem_device.fence()
    libshmem_device.signal_op(
        per_node_data_signal + node_id,
        1,
        libshmem_device.NVSHMEM_SIGNAL_ADD,
        tgt_relay,
    )
  }

end c2_neg

/-- Predicate checking whether a projected event list contains any `.wait (.delivered ...)`
(NVSHMEM `quiet` delivery wait). -/
def hasDeliveredWait (es : List Event) : Bool :=
  es.any fun e => match e with
    | .wait (.delivered _) _ _ _ => Bool.true
    | _ => Bool.false

/-- Compiled C2 negative control: dropping `quiet()` from `hop1PushTailSlice` yields a real
`triton_dist` lowering `[.fence .plain, .fence (.shmem .release), .bump (relay_signal ADD 1)]`
with **no** `.wait (.delivered ...)` event before the relay signal (contrasted against
`verbatim_hop1PushTail_lowers`, whose lowering has `hasDeliveredWait = true` before the signal). -/
theorem hop1PushTailNoQuiet_lacks_quiet (r : Fin 4) (tn : Fin 2) :
    let evs := flatEvents (verbatimSliceArgs r 1) 6 (hop1PushTailNoQuietSlice "signal_pad" 2)
      (verbatimBlock 1 (relayOf r tn).val)
    evs = some [
      .fence .plain,
      .fence (.shmem .release),
      .bump ⟨.word ⟨.global (relayOf r tn).val, "signal_pad", 1 + (nodeOf r).val⟩,
        .add, 1, .shmem .release⟩
    ] ∧
    evs.map hasDeliveredWait = some Bool.false := by
  have hev :
      flatEvents (verbatimSliceArgs r 1) 6 (hop1PushTailNoQuietSlice "signal_pad" 2)
        (verbatimBlock 1 (relayOf r tn).val) =
      some [
        .fence .plain,
        .fence (.shmem .release),
        .bump ⟨.word ⟨.global (relayOf r tn).val, "signal_pad", 1 + (nodeOf r).val⟩,
          .add, 1, .shmem .release⟩
      ] := by
    rcases r with ⟨rv, hrv⟩; rcases tn with ⟨tv, htv⟩
    interval_cases rv <;> interval_cases tv <;> d3_kernel_rfl
  exact ⟨hev, by rw [hev]; rfl⟩

/-- Contrast: the repaired `hop1PushTailSlice` DOES emit `.wait (.delivered (pushCta r))` before
the relay signal (`hasDeliveredWait = true`). -/
theorem hop1PushTail_has_quiet (r : Fin 4) (tn : Fin 2) :
    (flatEvents (verbatimSliceArgs r 1) 6 (hop1PushTailSlice "signal_pad" 2)
      (verbatimBlock 1 (relayOf r tn).val)).map hasDeliveredWait = some Bool.true := by
  rw [verbatim_hop1PushTail_lowers r tn]
  rfl

#axiomsClean repairedSliceDropRelay_stale_and_race
#axiomsClean repairedSliceDropRelay_race
#axiomsClean repairedSliceDropRelay_not_drf
#axiomsClean repairedSliceDropRelay_not_safe
#axiomsClean repairedSliceDropRelay_not_implements_all
#axiomsClean repairedSlice_noIntraNeg_positive
#axiomsClean hop1PushTailNoQuiet_lacks_quiet
#axiomsClean hop1PushTail_has_quiet

#print_trust_assumptions repairedSliceDropRelay_stale_and_race
#print_trust_assumptions repairedSliceDropRelay_not_drf
#print_trust_assumptions repairedSliceDropRelay_not_implements_all
#print_trust_assumptions repairedSlice_noIntraNeg_positive
#print_trust_assumptions hop1PushTailNoQuiet_lacks_quiet

end VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceNegative
