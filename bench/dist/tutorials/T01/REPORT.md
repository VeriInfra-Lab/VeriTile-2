# Tutorial 01 — distributed notify and wait

A producer stores a tile into a peer GPU's queue. The consumer copies it to its output and signals that the slot can be reused. In repetition `q`, the producer waits for `2*q` and publishes `2*q+1`. The consumer waits for `2*q+1` and publishes `2*q+2`. [Pinned original](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/01-distributed-notify-wait.py#L78-L148)

## Source defects and the Appendix A changes

| Defect | Original | Appendix A |
| --- | --- | --- |
| Device scope excludes the peer | Both waits use device scope on a flag also accessed from the peer GPU. CUDA device scope relates threads on one device in the same memory synchronization domain. The participants must fall in each other's synchronization scope. | Both waits specify system scope. System-scope atomicity of GPU memory also depends on the platform requirements in the CUDA guide. [Original producer](01-distributed-notify-wait.py#L88-L96) · [Original consumer](01-distributed-notify-wait.py#L126-L133) · [Patched producer](01-distributed-notify-wait-fixed.py#L111-L119) · [Patched consumer](01-distributed-notify-wait-fixed.py#L154-L161) · [CUDA C++ memory model, scope and atomicity](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) |
| Consumer loads lack a release on the empty edge | After loading the old tile the consumer executes a CTA barrier and `libshmem_device.fence()`, then sets the empty flag. The barrier has local participants. The NVSHMEM fence orders delivery to the same PE and covers stores issued by the calling thread. This leaves the consumer’s ordinary loads without a release to the next producer. We infer that the producer could reuse the slot while the consumer is still reading. The formal scope finding checks the hand-transcribed events. [E-NV1](../../../../documents/dist/PrimitiveSources.md#L336) · [E-NV28](../../../../documents/dist/PrimitiveSources.md#L453) · [Scope finding](../../../../documents/dist/ScopeReport.md#L3-L14) | The variant inserts `__fence("acq_rel", "sys")` before notifying on both paths. Its intended empty-edge effect is to release the consumer's accesses before reuse. The project's W2 interpretation assigns no synchronization edge to this undocumented helper. [Original barrier, fence and notify](01-distributed-notify-wait.py#L137-L146) · [Patched producer fence](01-distributed-notify-wait-fixed.py#L135) · [Patched consumer fence](01-distributed-notify-wait-fixed.py#L168) · [Primitive sources, W2](../../../../documents/dist/PrimitiveSources.md#L889) |
| The producer's store address lacks the wait-token dependency | The producer consumes the token into `input_ptr`. Its remote store independently computes its address from `dl.symm_at(queue_ptr, peer_rank)` and offsets. The token dependency on the input load leaves the store address independent. | The variant also consumes the token into `remote_queue_ptr`, then uses that pointer to calculate the store address. [Original input dependency](01-distributed-notify-wait.py#L97-L100) · [Original store](01-distributed-notify-wait.py#L102-L104) · [Patched alias](01-distributed-notify-wait-fixed.py#L123-L125) · [Store through alias](01-distributed-notify-wait-fixed.py#L128-L130) |

## Source identity and replay

The original is byte-identical to the pinned tutorial. The variant is the output of Appendix A of the project's November 10 handoff. The source allocates FP32 data buffers and the pinned signal dtype is `torch.int64`. [Tutorial allocation](01-distributed-notify-wait.py#L159) · [Pinned signal dtype](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L572)

| Artifact | SHA-256 |
| --- | --- |
| Original | `e14944ca567312c74923e3fd5750301c3a6914a034f8c3c37d7c742dd384c913` |
| Appendix A patch | `220372dc483efa00f0cbaee83dfbe1337166821a83cfa641cc9764c2dfe6a050` |
| Patched file | `70bcc8e9831a1334685df455c598722065c9a67539bf5c8b1a69b1fa809875d2` |

From this directory, reconstruct the exact handoff patch, apply it to a clean copy, and compare the entire output.

```sh
set -eu
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
original=01-distributed-notify-wait.py
fixed=01-distributed-notify-wait-fixed.py
git diff --no-index --abbrev=7 -U1 -- "$original" "$fixed" > "$scratch/appendix.patch" || test "$?" -eq 1
cp "$original" "$scratch/"
(cd "$scratch" && echo "220372dc483efa00f0cbaee83dfbe1337166821a83cfa641cc9764c2dfe6a050  appendix.patch" | sha256sum -c - &&
 git apply --check appendix.patch && git apply appendix.patch)
cmp "$fixed" "$scratch/$fixed"
```

## Transcription status

Both Python files contain one top-level `@triton_dist.jit` function named `producer_consumer_kernel`. The complete quotations retain respectively 28 and 31 Python statements, including the final `else: pass`. Parsing the two quoted bodies as Python yields the identical statement AST in each case. [Kernels.lean](Kernels.lean)

The shared checker discovers one actual kernel in each listing. It compares the complete body against its named typed definition, using the reviewed FP32 payload, 64-bit signal and integer runtime ABI. Both checks pass with #852's checker. The public `with_triton_signature` frontend from #853 elaborates both functions. Pointer aliases retain their element dtype, their wait-token dependency and the destination PE. The two extra calls in the patched listing lower only to the documented W2 plain fences. Run from the repository root:

```bash
python3 bench/dist/tutorials/T01/check_sources.py
lake build bench.dist.tutorials.T01.Kernels
```

The integration evidence uses the implementations in [#852](https://github.com/VeriInfra-Lab/VeriTile-2/issues/852) and [#853](https://github.com/VeriInfra-Lab/VeriTile-2/issues/853). Both are required in the base for the standard gate. A changed peer scope and a changed signal-pointer dtype independently fail the shared checker.

The existing two-round producer and consumer excerpts verify selected distributed events. Full fixed-variant correctness and liveness across schedules belong to the subsequent proof. [Excerpt client](../../../../tests/lean/dist/TritonDistFrontend.lean#L920-L960) · [K-T01.2](https://github.com/VeriInfra-Lab/VeriTile-2/issues/149)

## Output from physical signal observations

For either wait reading, a classified role-local `GridStep` prefix (for any `Launch` parameter) whose physical signal for item `i` is at least `2*(i/32)+2` has already copied all 128 lanes from the predecessor PE, even if that slot has since been reused. Reading all 64 terminal words (128 on slots 0–8, 126 on slots 9–31 of each PE) certifies every output cell for arbitrary finite inputs. The public client discards the completion witness's internal cursor bounds and checks both ring directions with lane-dependent inputs. An interrupted execution reaches the first publication with 17 in the queue and −7 in the output. [Theorems](Proofs/PrefixExtension.lean) · [Client](../../../../tests/lean/dist/T01SignalPayload.lean)

## Source return and the terminal table

A successful return in a compiled S4 run gives a specific last selection for each launched CTA. Its ready cursor prepared a terminal cut, the segment actually ran, and the suffix has no further selection of that CTA. The last source item using slot 8 is 2024; on slot 9 it is 1993. For both PEs and wait readings, replaying each slot's last consumer binding and final notify site gives a system-release SET to its own signal address, with the physical terminal count 128 or 126. A parked cursor can fire this SET when the signal is free. [Source exits and terminal SETs](Proofs/SourceExit.lean)

For the signed progress property, it is sufficient and necessary that every reachable prefix can be extended to retire each individual CTA (the choices can include helpers), and that once the forty CTAs have retired, a continuation reaches a state in which no pending transfer still carries a completion signal. Independent continuations compose because an exited cursor cannot reappear. [Progress reduction](Proofs/SourceExit.lean) · [Public client](../../../../tests/lean/dist/T01SourceExit.lean)

## Whole-source S4 bridge and all-prefix progress

[WholeBridge.lean](Proofs/WholeBridge.lean) connects the compiled two-rank fixed launch (`hostLaunch rd physicalWriter`) directly to `SlotProtocol.GridStep`, `OutputMatches 2`, and signed `CanCompleteFromEveryPrefix` under both `EQ` and `GE` wait readings for every admissible host initialization (`HostInit`, instantiated at `hostState` and at a non-constant, lane-dependent, sign-flipped fixture). Every reachable S4 prefix maintains a discrete phase invariant across all 40 launched CTAs, refines `GridStep`, and keeps `pending = []` with no transfer initiations (`whole_source_grid_bridge`). Every completed S4 run (`Complete f`) retires all 40 CTAs, ends at the exact terminal physical signal table (`128` on slots 0–8, `126` on slots 9–31 on both PEs; `complete_terminal_words`), certifies `OutputMatches 2` on all 2,025 × 128 cells per PE (`complete_output_matches`, `host_complete_output_matches`), and gives checked FP32 readback on `typedFixture` (`host_complete_fp32_output`). Because every S4 step strictly decreases the total remaining-phase measure and a least-unfinished-turn argument guarantees an exact enabled word wait whenever all active CTAs are parked at `dl.wait`, signed all-prefix progress holds (`canComplete_of_hostInit`, `host_canComplete`), discharging all 40 `CanRetireCTA` obligations and `CanDrainAfterRoster` and showing that a complete run exists (`host_completes`, derived from progress at the empty prefix) with non-trivial `SourceExit` witnesses. [Whole-source bridge](Proofs/WholeBridge.lean) · [Public client](../../../../tests/lean/dist/T01WholeBridge.lean)

## Full distributed judgment on the fixed two-rank launch

[WholeJudgment.lean](Proofs/WholeJudgment.lean) completes the distributed judgment for the compiled 40-CTA two-rank fixed launch under both `EQ` and `GE` wait readings for every admissible host initialization (`HostInit`, zero trust assumptions, zero new `CountingEdge`s, no floating-point claim beyond exact finite copy):

- **Directly on `hostLaunch rd physicalWriter`:** every reachable prefix is fault-free (`hostLaunch_noFault`) and data-race-free (`hostLaunch_drf`, using same-CTA program order and `ReadsFrom` + `SyncEdge` on the `sys`-scope release SET / acquire wait pairs), and a complete run exists (`hostLaunch_completes`, derived from progress at the empty prefix) alongside `CanCompleteFromEveryPrefix`. As a negative control (#1047), `hostLaunch_not_soundLaunch` proves that raw `agentProgram` fails `AgentProgram.NextLocal` (and hence `SoundLaunch`) across states differing in `numRanks`.
- **On the lockstep-equivalent reachable-cursor launch `hostLocalLaunch rd physicalWriter`:** wrapping the same 40 compiled CTAs `(body 2 r).start` with `agentProgramLocal` on reachable cursors yields unconditional `SoundLaunch` across all 7 fields (`hostLocalLaunch_sound`, including `localNext`, `footprints`, and M2 `rosters`), forward lockstep simulation with `hostLaunch rd physicalWriter` on every admissible run (`hostLocal_sim_forward`; the backward direction is used internally for `noFault` and `CanCompleteFromEveryPrefix`), and full `Safe`, `DRF`, `noFault`, `ImplementsAll`, `Completes` (a complete run exists, derived from progress at the empty prefix), and `CanCompleteFromEveryPrefix` (`hostLocal_judgment`, `host_local_judgment`). The public client instantiates both `EQ` and `GE` on `hostState` (`typedFixture` checked FP32 readback) and on a non-constant, lane-dependent, sign-flipped fixture (`variedFixture`). [Full distributed judgment](Proofs/WholeJudgment.lean) · [Public client](../../../../tests/lean/dist/T01WholeJudgment.lean)

**Scope limits:** the judgment covers the fixed two-rank 2,025-item host launch geometry (`producers = 16`, `consumers = 4`, `slots = 32`, `tileWidth = 128`), uses the `agentProgramLocal` reachable-cursor wrapper `hostLocalLaunch` for unconditional `SoundLaunch`, and makes no floating-point claim beyond exact finite copy. Six statements are signed (K-T01.2, [#149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/149), 2026-12-09): `WholeBridge.complete_output_matches`, `WholeBridge.host_complete_output_matches`, `WholeBridge.canComplete_of_hostInit`, `WholeJudgment.hostLocal_judgment`, `WholeJudgment.hostLaunch_drf` and `WholeJudgment.hostLaunch_noFault`; the other theorems named in this section, including `hostLocal_sim_forward`, are not signed rows. Whole-launch `DetRaceFree` (absence of unordered atomic races beyond `DRF`), correspondence of the global interleaved sequence across CTAs or slots (only per-entry — per-CTA and per-slot — whole-run Appendix A word-event correspondence is proved below), and launches with more than two ranks remain open.

## Per-entry (per-CTA and per-slot) whole-run Appendix A correspondence

[WholeAppendixCorrespondence.lean](Proofs/WholeAppendixCorrespondence.lean) establishes a **per-entry (per-CTA and per-slot) correspondence** — NOT a correspondence of the global interleaved sequence across distinct CTAs or physical slots — between every finite S4 run of the fixed two-rank launch (`hostLaunch rd physicalWriter` and `hostLocalLaunch rd physicalWriter`, for both `EQ` and `GE` wait readings and every admissible `HostInit initial`) and the generalized geometry-placed Appendix A word scripts (zero trust assumptions, zero `sorry`):

- **Generalized `cg (a)` phase map and geometry-placed Appendix A scripts:** `slotSourcePhase` and `slotHandCount` extend `AppendixProjection`'s `sourcePhase` and `handCount` (under `spacing`: 2 for producers, 8 for consumers) across all 40 CTAs and all 64 physical signal slots (`slot_geometry`, `slot_phase_firing`, `slotHandCount_complete`, reducing literally to `AppendixProjection` at slot 0). `placeAppendixTurn_eq` places `Tutorial01.produce` / `Tutorial01.consume` under `ScopeCheckTutorial01.variant .sys .sys` and `AppendixProjection.words` onto every CTA (`ctaFullWordScript`, `ctaWordScript`) and every physical slot (`slotFullWordScript`, `slotWordScript`: 128 alternating turns / 256 word events on slots 0–8 and 126 turns / 252 word events on slots 9–31 per PE), with exact literal compatibility with `AppendixProjection.source_words` and `AppendixProjection.related_replay` on destination PE 1, slot 0, generations 0–1 (`slot0_prefix_eq_appendix_words`, `slot0_compat_source_words`, `cta_slot0_compat_source_words`, `slot0_compat_related_replay`).
- **Per-CTA, per-slot, and whole-run `sys`-scope reliance correspondence:** for every finite S4 `Run` of `hostLaunch rd physicalWriter` (`hostLaunch_prefix_appendix_correspondence`) and every `Complete` S4 `Run` (`hostLaunch_complete_appendix_correspondence`), filtering the word-event subsequence of `f.history` (`f.trace`) to each CTA `ctaAgent q` yields `ctaWordScript rd q (ph q)` (and `ctaFullWordScript rd q` at completion), and filtering to each physical signal slot `sig d p` yields `slotWordScript rd d p (gridOf ph (d, p.val))` (and `slotFullWordScript rd d p` at completion). Full-trace and word-projected extraction (`ScopeCheckTutorial01.extract`, `AppendixProjection.extract_words`, `AppendixProjection.scopes_of_projection`) succeeds across the entire run (8,036 cross-rank `sys`-scope release/acquire handoffs at completion: 127 on each of slots 0–8 and 125 on each of slots 9–31 per PE) and every reliance pair passes `scopeConsistent .global` and `SyncEdge .global`.
- **Lifted to `hostLocalLaunch rd physicalWriter`:** `hostLocal_prefix_appendix_correspondence` and `hostLocal_complete_appendix_correspondence` transport all per-entry (per-CTA and per-slot) correspondence and scope-reliance theorems to `hostLocalLaunch` via `WholeJudgment.hostLocal_sim_forward`. The public client instantiates both `EQ` and `GE` on `hostState` and on the non-constant, lane-dependent, sign-flipped `variedFixture` with non-vacuous complete-run witnesses. [Per-entry correspondence](Proofs/WholeAppendixCorrespondence.lean) · [Public client](../../../../tests/lean/dist/T01WholeAppendixCorrespondence.lean)

## Races on the compiled original launch

[OriginalLaunch.lean](Proofs/OriginalLaunch.lean) and [OriginalRace.lean](Proofs/OriginalRace.lean) ([#1375](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1375)) run the quoted original body (`gpu`-scoped waits) on `originalHostLaunch .eq physicalWriter`, a copy of `hostLaunch` with only the body replaced, from `hostState`. `hostLaunch` and every fixed definition are unchanged. Ten choices of PE0/PID0 reach its system-scope SET of PE1 `signal[0]`, two choices of PE1/PID16 fire its `gpu`-scoped EQ1 wait on that word, and a third runs its copy segment. On these runs:

- **Race B** (`original_signal_race`, twelve choices): the SET (T01:109-116) and the wait (T01:126-133) are not ordered by happens-before and are not atomic for each other.
- **Race A** (`original_queue_race`, thirteen choices): the producer's plain store of PE1 `queue[0]` (T01:102-104) and the consumer's plain load of it (T01:135) are not ordered.
- Hence `originalHostLaunch_not_drf` and `originalHostLaunch_not_safe`, and `originalHostLaunch_not_detRaceFree` in the [public client](../../../../tests/lean/dist/T01OriginalRace.lean). With `hostLaunch_drf` this is a positive/negative pair on the same geometry and initial state.

**Scope of the result.** The races follow from the model's scope reading (E-CU2): a `gpu` scope covers no pair of agents on different ranks, so the consumer's acquires pair with no release of the producer. The no-order lemma (`first_stays`) uses only that fact, the singleton CTA rosters and the absence of deliveries. Inference (argued from the HB edge kinds, not proved): in the model only Appendix A change 1 (`gpu` to `sys` waits) restores the edge, since `__fence` gives no synchronization edge (W2) and the token dependency of change 3 is not an HB edge. No theorem shows that the original with change 1 alone is DRF. The result therefore shows that the judgment detects the scope defect; it does not separate defects 2 and 3 and makes no hardware claim. It covers `hostState` under EQ only; GE is a follow-up. The statements are unsigned.

## Negative results for the original

[Negative.lean](Negative.lean) ([#150](https://github.com/VeriInfra-Lab/VeriTile-2/issues/150)) runs the signed S5 extraction on the twelve-choice run above. The run ends right after the first full-slot handoff, and the producer's EQ0 wait reads the initial zero, so the extraction finds one scope reliance: the producer's system-release SET 1 of PE1 `signal[0]` read by the consumer's `gpu`-acquire EQ1 wait, relied on for PE1 `queue[0]`. The empty-slot edge also fails, on the signed hand trace (`original_handoffs`). The signed checker rejects that edge, and the run has race B at the same edge (`original_negative`). With the wait at system scope (Appendix A change 1) the checker admits the edge (`scope_fix_admits_edge`). On the signed one-slot hand trace, under EQ and GE, Appendix A without change 1 fails all three handoffs again (`without_scope_fix`). Without change 2 all three still pass (`without_fence_fix`): the model gives the fence helper no synchronization edge (W2), and change 3 emits no event. No completed run of the original with a wrong final output is shown. The S4 `step` semantics interleaves with one value per cell, so the scope defect appears as a race and a failed scope check, not as a different final state. The C-I2.1 explorer finds only the correct final state for the original on the one-slot hand instance ([DistExploreTutorial01.lean](../../../../tests/lean/DistExploreTutorial01.lean), by `#guard`). A data race of the CUDA C++ model is undefined behaviour, which this model reports as an execution failure ([LitmusTable.md](../../../../documents/dist/LitmusTable.md), "Outcomes"; [#14](https://github.com/VeriInfra-Lab/VeriTile-2/issues/14)). The racy run of `original_negative` is therefore the model's form of "the original may produce any output". The statements are unsigned.

## Appendix A word events in the two-slot prefix

On the fixed two-rank EQ host, PE1/PID16 consumes item zero, retires slot zero and parks on slot four. PE0/PID4 then publishes item four, and the same consumer's EQ1 fires. The 38 scheduler choices issue seven physical word events. The projected Appendix A scripts derive the producer and consumer PID, slot and generation from the item. They account for all seven events in order, including the three SETs. Replaying the full trace with its phase waits finds exactly two publication/acquire pairs, one for each producer. The signed scope check covers each scalar in the PE1 queue tiles at offsets 0–127 and 512–639. Removing the second publication disables the last EQ1 even though the earlier slot still had a publication. [Proof](Proofs/TwoSlot.lean) · [Import client](../../../../tests/lean/dist/Tutorial01TwoSlot.lean)

This 38-choice run ends before the consumer stores item four. On the same schedule, choice 39 copies the tile to PE1's output and choice 48 retires slot four with SET2. [`SecondCopy.slot_four_output`](Proofs/SecondCopy.lean#L374) · [`SecondRetire.slot_four_retirement`](Proofs/SecondRetire.lean#L145)

Each rank supplies a constant input, so these prefixes cannot distinguish within-tile permutations. Output of all completed schedules and progress from every reachable prefix are proved in [WholeBridge.lean](Proofs/WholeBridge.lean). Source events after choice 48 match the Appendix A scripts per entry (per CTA and per slot, not as one global interleaved sequence), as proved in [WholeAppendixCorrespondence.lean](Proofs/WholeAppendixCorrespondence.lean) (section above).

On the two-rank EQ fixture, the second successful consumer wait on slot four
releases PE1/PID16. The scheduler's next selection executes its quoted load
and store. Its history records exactly 128 PE1 queue reads and 128 PE1 output
writes, at offsets 512–639. Each output reconstructs the FP32 value installed
at the matching PE0 input address. Every other memory cell retains its value
across this step. This fixture uses one constant per input rank. The 48-choice
prefix below reaches retirement. Arbitrary finite payloads and completion across schedules are covered by [WholeBridge.lean](Proofs/WholeBridge.lean).
[Consumer source proof](Proofs/SecondCopy.lean) · [Boundary readback](../../../../tests/lean/dist/Tutorial01SecondCopy.lean)

In the same fixed EQ launch, PE1/PID16 takes nine more choices after storing
item four. The source second CTA phase accumulates two arrivals and its actual
GE2 wait fires at two. The NVSHMEM fence and the system fence precede the
system-release SET2 to PE1 slot four. This moves the physical word from one to
two and preserves every other cell, including all 128 copied FP32 outputs.
The final word meets the source-derived EQ2 threshold for the next use of this
slot by item 36. The witness stops at SET2, before that producer runs. Across
the 48 choices, all eight word events match the two complete Appendix A
producer/consumer pairs on items zero and four.
[Source retirement](Proofs/SecondRetire.lean) · [Reached witness and word projection](../../../../tests/lean/dist/Tutorial01SecondRetire.lean)
