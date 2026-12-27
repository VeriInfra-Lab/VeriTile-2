import bench.tilelang.deepep_v1.GeneratedLayoutLaunch
import VeriTile.TileLang.Scale.WalkFacts

/-! # K22: data-race freedom of the generated launch, the rank segment (#2597, writer 2)

UNSIGNED. Second writer of the K22 split (owner list 81 item 6e): the `DRF` half of
`GenK22Correct`, on **the barrier-inserted version** only (every result is under
`RankClearBarrier`, owner list 80 item 4). It imports the K22 simulation module and changes no
statement there, no signed statement and no hand-model definition. It makes no `SoundLaunch`
claim.

`DRF` of the launch is a statement about every run. It needs the run-level argument (the
simulation `sim_run_fwd`, or a run invariant of the generated launch) that the simulation module
does not have yet. This module proves the two per-occurrence ingredients that argument consumes,
for the rank CTAs up to the DL-85 rank barrier, from the frames already proved there
(`genK22C_rankSeg_framed`, `genK22C_rankSeg_read`, §§17–18):

1. **Footprint disjointness between threads.** `k22HandRankStores_disjoint`: the hand rank-block
   store sets of two different rank-CTA threads are disjoint (different tokens through
   `stridedTokens`, different rank columns through `rankBegin`, different rows of the shared
   buffer). `k22φ_handRankStores_inj`: `k22φ` is one-to-one on the union of those sets.
   `k22φ_handRankStore_not_extra`, `k22φ_handRankStore_not_local`: their images are neither
   `k22Extra` nor thread-local. Hence `genK22C_rankSeg_footprint_disjoint`: a cell written by the
   rank segment of thread `(bx, tx)` and read or written by the rank segment of a different thread
   `(bx', tx')` is a thread-local cell. `genK22C_rankSeg_noConflict` is the same fact in the
   vocabulary of `DataRace` (`Occurrence.access` of two segment occurrences).
2. **The clear class meets each segment in its own row.** `genK22C_rankSeg_cleared_ownRow`: every
   cell of `k22RankCleared` that the rank segment of `(bx, tx)` reads or writes is the `k22φ` image
   of `shRankAddr rank bx tx col` for some `col < rankCount bx`. So, outside thread-local cells, the
   only cross-thread conflict before the DL-85 rank barrier is the `DL:120` clear share of one thread
   against the own row of another, which the clear barrier orders.
3. **Ordering at the barriers.** `syncCut_roundEdge`: the generated halves `SyncCut.half c 256 (2m)`
   and `SyncCut.half c 256 (2m + 1)` of one barrier call form a `RoundEdge` on the block phase
   object with round `m + 1`, once the roster has 256 members and the counting clauses hold (the
   return threshold `(m + 1) * 256` is `RoundEdge`'s `k * members.length`). `hb_across_round`:
   program order to the arrival, the round edge, and program order from the return give `HB`.
   With `m = 0` this is the clear barrier of a rank-CTA thread (`genK22C_rank_barrier_events`,
   the clear barrier is its first barrier); with `m = 1` the DL-85 rank barrier.

**Named premises (unchanged):** `RankClearBarrier`, `LoweredAllocs` (through the workers'
`k22Allocs` records), `k22RankSegFrame` and the frame facts `K22SegInv` and
`RegionsIn k22SegReadNames (k22Extra L rank)` at the segment start, and `K22TopkInput` (under which
§24 shows the segment has no successful run for `topK > 0`; the footprint facts here do not need a
successful run).

**Round 2 (§§6–8).**

4. **Thread-scoped local bound (§6).** `LocalAllocsAt` is the thread-scoped `LocalAllocsIn`: only
   the worker's own `.local c.cta (c.tid.getD 0)` cells of each name's storage region must lie in
   the bound. `ownCells c` (every non-local cell and the worker's own local cells) satisfies it, and
   the read calculus `stmtFx_boundedRAt` carries it, so `genK22C_rankSeg_own`: the rank segment
   reads and writes only inside `ownCells c` from a frame scoped to the worker
   (`regionsIn_ownCells_of_scoped`). Hence `genK22C_rankSeg_disjoint` (full disjointness, a new
   theorem that strengthens `genK22C_rankSeg_footprint_disjoint`): no cell is written by the rank
   segment of one rank-CTA thread and read or written by that of another;
   `genK22C_rankSeg_noConflict_full` is the `DataRace` form.
5. **Rank-CTA run invariant (§7).** `K22RankRound l h c members` packages, for the block phase
   object of CTA `c` on a history, the roster, the zero initial count, the counting clauses and the
   pairing; the round of an arrival is read from its count in the witness `ArriveAt` (every arrival
   half is the same bump). Under it, `K22RankRound.arrive_lt_return`: a round-`m` arrival precedes every round-`m`
   return; `K22RankRound.roundEdge`: the barrier witnesses `ArriveAt` and `ReturnAt` form a
   `RoundEdge`; `K22RankRound.hb`: every occurrence before a thread's round-`m` arrival happens
   before every occurrence after another thread's round-`m` return (`hb_across_round`).
   `k22RankRound_nonvacuous` (§9): on any launch with the roster `k22Members c` and zero initial
   counts, a history with one arrival satisfies the invariant and gives a round-0 witness.
6. **Run-level DRF of the rank segment and the clear barrier (§8).** `genK22C_rankRound_noRace`:
   in one rank CTA, under `K22RankRound`, every conflicting pair of two threads' occurrences in which
   one is a rank-segment occurrence (`K22SegOcc`, after its round-0 return) and the other a
   pre-barrier occurrence or a rank-segment occurrence is ordered by `HB`.

**Round 3 (§§10–13).**

7. **`K22RankRound` on runs (§10).** The named per-thread premise `K22PhaseProgram tr c members`:
   every block-barrier event of CTA `c` on the trace is a member's, and a member's event after `k`
   earlier ones of its own is `SyncCut.half c 256 k` (what `Cursor.syncThreads_round` gives one
   thread at a time; writer 1's head run is to discharge it). From it, `K22PhaseProgram.bump`
   (`only`), `K22PhaseProgram.arrivals` (a member's arrivals are its barrier phase halved, rounded
   up), `K22PhaseProgram.arriveAt` / `.returnAt` (barrier phase `2 m` is the round-`m` arrival,
   `2 m + 1` the round-`m` return) and, with the enabled waits of every run
   (`k22WaitsHeld_of_run`, from `Run.waits_held`), the counting argument
   `K22PhaseProgram.no_lag` (`ret`). Hence `k22RankRound_of_trace`, `k22RankRound_of_run` and
   `genK22C_rankRound_of_run`: on every run of `genLaunchC`, `K22RankRound` holds under the
   environment premises (roster of 256 distinct threads of `c`, initial count 0; `genLaunchC`
   copies both from the environment) and `K22PhaseProgram` on the run's trace.
8. **A full round (§11).** `k22RankRound_fullRound`: the 512-event history in which all 256
   threads arrive and then all return satisfies `K22PhaseProgram` and the enabled-wait condition,
   so `K22RankRound`, and every arrival with every return forms a `RoundEdge`.
9. **Round 1 (§12).** `genK22C_rankRound1_noRace`: the `m = 1` case (the DL-85 rank barrier, the
   second barrier with the clear barrier): a rank-segment occurrence before its thread's round-1
   arrival and an occurrence after another thread's round-1 return are `HB`-ordered.
10. **Generated-agent witness (§14).** Adapted from the delegated review's W1–W3: on a history
    whose clear-barrier wait fires, with members `.thread c (t / 32) t`, `K22RankRound` holds with
    a non-vacuous `ret` (`k22w3`) and class 1 of `genK22C_rankRound_noRace` fires (`k22wH3_noRace`).
    `genK22C_roundEdge_of_run` (§10) derives every clause of the round edge on runs.
11. **Barrier events (§13).** `syncCut_half_noAccess`, `dataRace_not_barrier`: the halves act on
    a phase counter, not a memory word, so they access no cell and are in no `DataRace` witness.

**Vacuity (round 3 note, out of date since round 4).** Round 3 found every thread refusing at the
shaped allocation `DL:88`. With #2922 and #2928 in the stack, the shaped records allocate and a
rank-CTA thread's head runs through `DL:120` to the clear barrier (§§25–29 of the simulation
module, per thread from a start frame). This module does not yet show a whole generated run that
meets the premises of §§8, 10, 12 or 16; §§11 and 14 show them satisfiable on abstract histories.

**Round 4 (§§15–16).**

13. **Thread-local cells on runs (§15).** Every step checks that its agent may make each access
   it records, and `.local c t` is accessible only to thread `t` of `c`. So on every run of
   `genLaunchC`, an occurrence that reads or writes a cell the allocation layout gives thread `t`
   is owned by thread `t` (`genK22C_local_private`, no premise). Every segment of `genLaunchC`
   changes only its writes at every program state (`genK22C_segFrame`, from `Fx.Sound.frame`,
   which needs no scoping), so a stretch of a run in which thread `t` owns no occurrence keeps
   every local cell of `t` (`genK22C_local_frame`, no premise beyond the run). The generic steps
   are `run_appended_accessible`, `run_cell_frame` and `run_local_frame`.
14. **The phase-object premise from a configuration invariant (§16).** `K22PhaseReady`: every
   waiting group that holds a block-barrier event of `c` is that one event, by a member, at the
   member's barrier phase on the trace; no pending transfer completes on the phase object.
   `k22PhaseProgram_of_run_inv`: an invariant kept by steps that implies `K22PhaseReady` gives
   `K22PhaseProgram` on every run; `genK22C_rankRound_of_inv` is `genK22C_rankRound_of_run` with
   that invariant in place of the trace premise. `k22PhaseReady_initial`: it holds at the start.

**Round 5 (§15 addition, §§17–18).**

15. **Local cells across the thread's own barrier halves (§15).** `genK22C_local_frame_barrier`:
   `genK22C_local_frame` with thread `t` allowed to own issued halves `SyncCut.half c 256 k` in
   the stretch (they access no cell); `genK22C_var_frame_barrier` is its form on the `int32` scalar
   cell `k22Var w n` when `w.storage n = n.toString` (for writer 1's `K22SegInv`).
16. **The configuration invariant (§17).** `K22PhaseInv c members ph G`: every member's program
   state is in the cursor invariant `G` and its barrier phase `ph`, when defined, is its
   `phaseCount` on the trace; every waiting group satisfies `K22GroupPhase` (the three facts on
   one cut) at the phase it was cut from; no pending transfer completes on the phase object.
   `k22PhaseInv_initial` (under `K22StartPhase`), `k22PhaseInv_step` (under the per-cut premise
   `K22CutPhase`), `k22PhaseInv_ready` (it implies `K22PhaseReady`). Hence
   `k22PhaseProgram_of_cut` and `genK22C_rankRound_of_cut`.
17. **The per-cut premise of `genLaunchC` (§18).** `k22GroupPhase_barrier`: the F5 cut satisfies
   the three facts at thread count 256. `genK22C_cutPhase`: `K22CutPhase` of `genLaunchC` at the
   cursor phase `k22Ph` (`SyncCut.phaseOf` of the names) follows from the candidate per-cursor
   premise `K22WalkSync` (the walk stops only at `T.sync_threads()`, keeps the barrier phase, has
   no terminal resolver, and sees thread count 256 at the cut) and two roster premises.
   `genK22C_rankRound_of_walk`: `K22RankRound` on every run from them and `K22StartPhase`.

**Round 6 (§19, stacked on the walk facts of #2944).**

18. **Both run-level premises for the cursor invariant `k22WalkG` (§19).**
   `k22WalkSync_of_walkFacts`: `K22WalkSync` holds for `k22WalkG` (a start cursor of the lowered
   body, or statements left over from it after `declareThreads 256` with thread count 256), with no
   premise on the participants. `genK22C_startPhase`: `K22StartPhase` holds for `k22WalkG` when no
   participant's grid binder is `SyncCut.phaseName`; `k22_startFrame_phase_binder` is the
   counter-statement without that premise (such a binder sets the start phase to the block
   coordinate). `genK22C_rankRound_generated`: `K22RankRound` on every run of `genLaunchC` with
   only the roster and environment premises. Round 8 (after #2955, #2804 P11): the binder premise is
   discharged, because a start frame exists only for valid arguments and `ScaleArgs.valid` refuses
   reserved names as grid binders (`k22_phase_not_binder`).

**Round 9 (§§23–24).**

19. **The statement position at every segment occurrence (§23).** `run_segment_origin`: on a run,
   a segment occurrence at position `i` was appended at a configuration whose history is the first
   `i` occurrences, from a ready cursor, with that cursor's segment footprint; any step invariant
   holds there. With writer 1's `K22SimRel` as the invariant (under its named premise
   `LocalStep`), `genK22C_segOcc_position` reads the cursor's position from `CurSim` and `K22Seen`:
   the lowered body at issued-event count 0, `k22RankRest` at count 2 on a rank CTA, no site left
   past the DL-85 barrier. `genK22C_segOcc_classify` makes the count-2 occurrence a `K22SegOcc`
   under the frame facts at the rank-segment start (`hfr`); `genK22C_segOcc_rank2` does so for
   every count-2 occurrence (round 11: a cursor past the DL-85 barrier has issued
   `2 · k22J L bx + 2` events, `K22Seen` clause 5), and `genK22C_run_seg2_noConflict` discharges class 3 of
   `genK22C_run_noRace` on runs.
20. **`K22TensorsAvoid` (§24).** It reads on the tensor list (`k22TensorsAvoid_topk_iff`) and does
   not follow from valid launch arguments (`k22TensorsAvoid_not_of_valid`), so it stays a named
   premise: the output tensors do not alias the `topk_idx` input.

**Round 10 (§25).**

21. **Issued events and the barrier rounds on runs (§25).** `run_issued_origin`: on a run, an
   issued occurrence at position `w` came from a fired group at a configuration with any step
   invariant, at which its agent waited at that group. With `K22SimRel` as the invariant,
   `genK22C_issued_half`: every issued event of a run is a barrier half `SyncCut.half c 256 k` of
   its own thread (`CurSim.atClearBarrier`, or `CurSim.atBarrier` through `EventSim`). Hence
   `genK22C_seen_eq_phaseCount`: `seenOf` is `phaseCount` on every prefix. The counts give the
   rounds (`k22_afterRound_of_seen`, `k22_seen_of_return`, `k22_beforeRound_of_seen`), and
   `genK22C_run_noRace_seen` and `genK22C_run1_noRace_seen` replace `hcls` of
   `genK22C_run_noRace` and `genK22C_run1_noRace` by the issued-event counts of the two
   occurrences (classes 1 to 3, and both round-1 classes), under `LocalStep` and `hfr`.
   `genK22C_hfr_of_frame`: the signal clause of `hfr` holds on every run (`genK22C_run_walkG`:
   every ready cursor meets `k22WalkG`), so `hfr` reduces to its frame clauses `hfrF`.

**Round 11 (§§23, 26, on #2833 round 32).**

22. **The count pins (§23).** `genK22C_segOcc_position` takes the six-part `K22Seen` and the
   `CurSim` cases `betweenHalves` and `afterExpBarrier`: a ready cursor at count 1 has an empty
   local prefix and no pending word (clause 6, and the `betweenHalves` fields), and a cursor past
   the DL-85 barrier is at count `2 · k22J L bx + 2` (clause 5). So the round-9 count premise
   `hpin` is derived and dropped from `genK22C_segOcc_rank2`, `genK22C_run_seg2_noConflict`,
   `genK22C_run_noRace_seen` and `genK22C_run1_noRace_seen`.
23. **`K22SegInv` from the head walk (§26).** `genK22C_segInv_head`: the end frame `g3` of the
   head walk `DL:78–120` from a start frame meets `K22SegInv` at `k22TokLoopW` (the rank head's
   range scalars, `genK22_rankHead6_frame` and `genK22_rankHead6_values`; the shared view of
   `DL:119–120`, `genK22_rankArm2_frame`). `k22SegInv_resume` carries it to the resumed cursor
   `p2` of the clear barrier when the two range scalars read as in `g3` (writer 1's join).

**Round 12 (§27, on #2833 round 33).**

24. **The count-2 frame fact (§27).** `K22ChainInv` follows a launch thread by its issued-event
   count through the head segment and both clear-barrier halves; `genK22C_run_chainInv` proves it
   on every run from the initial configuration, under the named premise `hown` (no step of
   another choice appends an occurrence owned by a thread `(c, ·, t)`). So a ready cursor at
   count 2 is the resumed cursor of the thread's own head walk (`genK22C_run_count2_frame`), and
   `genK22C_run_count2_segInv` gives `hfrF`'s pending and `K22SegInv` clauses there, with the
   join restated for the empty segment between the halves (`genK22C_seg_scalar_join_runQ`).

**Round 13 (§28).**

25. **`hfr` at count 2, discharged.** The frame premise `hfr` of `genK22C_segOcc_classify`,
   `genK22C_segOcc_rank2`, `genK22C_run_seg2_noConflict`, `genK22C_run_noRace_seen`,
   `genK22C_run1_noRace_seen` and `genK22C_hfr_of_frame` is asked only at count 2. On runs from
   the initial configuration, `genK22C_run_count2_hfr` gives all five clauses: the read premise
   and the scope clause from the head walk's exact bindings (`genK22_head_names`,
   `k22_count2_read_scoped`) under the named launch premises `K22TensorsRead` and
   `K22TensorsScoped`. `hown` is asked only at reachable configurations and follows from
   `K22SimRel` under `LocalStep` (`genK22C_hown_sim`); `genK22C_segOcc_rank2_init` composes them.

**Round 14 (§29).**

26. **The two-thread consumers from the initial configuration.** `K22Count2Prem` bundles one
   thread's start-frame, storage and launch premises of `genK22C_run_count2_hfr`;
   `genK22C_hfr_init` gives that thread's `hfr` from the bundle, with `hown` from
   `genK22C_hown_sim`. `genK22C_run_seg2_noConflict_init`, `genK22C_run_noRace_seen_init` and
   `genK22C_run1_noRace_seen_init` are the three consumers with `hfr` (and `hfr'`) discharged for
   both threads; `AllocsScoped` comes from `k22Worker_allocsScoped`.
27. **The two tensor premises from the pinned argument shape.** `K22PinnedTensors rank a`: every
   region argument is one of the four kernel parameters (`DL:78`), bound to rank `rank`'s global
   tensor of that name. It gives `K22TensorsScoped` (`k22TensorsScoped_of_pinned`: global
   addresses are visible to every agent) and `K22TensorsRead` (`k22TensorsRead_of_pinned`: of the
   read names only `topk_idx` is a parameter, and its region is in `k22Extra`).
   `k22PinTensors_pinned` shows the shape for the four-parameter list followed by integer
   captures. `genBodyC_noWarp` (writer 1's, in the layout module) discharges the no-site premise
   #2804 P14 added to `threadLaunchAtCells_start`, where §§19 and 22 read the launch's start.
28. **The count-3 cursor (§30).** The rank segment binds only `expert_begin` and `expert_end`,
   so its run keeps the phase and thread-count lookups. If the count-2 cursor's next step emits a
   group, the segment ran (`genK22C_rankRest_next_run`), so the group is the DL-85 rank barrier's
   arrival at phase 2 with 256 threads, and `genK22C_rankBarrier_round` gives the count-3 cursor
   between the halves and the return (`genK22C_rankRest_round`; along runs `genK22C_run_count3`).
29. **The bound start frame (round 19, #2804 P9).** The launch starts at
   `ScaleArgs.toExecFrameBound` (writer 1's round 40). Every start-frame premise `hf0` of this file
   is on that frame (each docstring says so); `genLaunchC_start_cases` gives every start state, and
   `genK22C_segExtra_launchBound` puts `K22SegExtra` at the launch with `experts_per_rank` a
   capture. `k22Bound_witness_segExtra` and `k22Bound_witness_count2` show the argument and
   start-frame premises satisfiable together; `k22SegExtraLaunch_hepr_false` and the restated
   `k22Count2Prem_false` keep the unbound-frame obstructions (§§33, 35). Round 22 (#2804 P16, item
   35): the launch now starts at the dynamic frame, and the start-frame premises moved there.
30. **`hfr4` discharged (round 20, §36).** `K22ChainInvW` strengthens `K22ChainInv4` with the
   count-2 segment step (`K22Seg2`), the resumptions after it and the agreement of the thread's
   local cells with the configuration after that step (`K22LocalEq`, kept by
   `genK22C_local_frame_barrierE` across other threads, the thread's barrier halves and its empty
   count-3 segment); `genK22C_run_chainInvW` proves it on runs. `genK22C_run_hfr4` composes it with
   `genK22C_run_count2_segInv`, `genK22C_rankSeg_framed`, `genK22C_rankBarrier_resume_names` and
   `k22TailInv_of_segInv` under the bundle `K22Count2Prem` and the named premises `ha`, `hL`,
   `hsum`, `hout` and `hown`. `genK22C_run_seg4_frameW` and `genK22C_run_seg4_noConflictW` are the
   round-18 statements without `hfr4`; the round-18 statements stay.
31. **A witness with the four tensors (round 20, §37).** `k22WArgsT 8 2` is writer 1's witness
   launch with the four kernel parameters as rank 0's global tensors for two tokens.
   `k22Bound_witness_tensors` shows on its bound start frame, at a memory holding the `topk_idx`
   values, `K22TopkInput` (`htopk` of `genK22C_segExtra_launchBound`), `hept` and `hfree` there,
   `htok` of `K22Count2Prem`, `hout` of `genK22C_run_hfr4` and `K22PinnedTensors` (so `hTr` and
   `hTs`). `hnt` stays open (`num_tokens` is not bound, #2804 P16).
32. **Count 0 against count 0, under a named footprint premise (round 20, §38).** Writer 1's
   `genK22C_head_fp` bounds the head segment by `k22Extra ∪ k22Cleared`, which holds every
   thread's clear share, so it does not separate two threads. `K22HeadFp` is the thread-precise
   bound, a named premise not derived here: thread-local cells and the thread's shares of the two
   views `k22HeadViews` written, thread-local and global cells read. `genK22C_run_seg0_fp` reads it
   at every count-0 segment occurrence, and `genK22C_run_seg0_noConflict` excludes a conflict
   between two threads' count-0 segments: local cells by accessibility, shares by
   `Ops.fillShare_disjoint` and by region name (`k22HeadViews_share_disjoint`).
33. **`K22HeadFp` derived (round 21, §39).** `k22HeadTStmts_bounded` is the thread-precise form of
   `k22HeadStmts_bounded`: with the invariant `RegionsIn k22HeadTNames localCells`, the head's
   scalar statements write and read only thread-local cells. The clears `DL:89` and `DL:120` write
   thread `t`'s share of their view by `genK22_sharedClear_contract` (`k22HeadT8_fp`,
   `k22RankArm2_walkAtT`). `genK22C_head_fpT` bounds the rank-CTA head segment by them, and
   `genK22C_headFp_of` derives `K22HeadFp` from the start-frame premise `hfree0` (no name of
   `k22HeadTNames` bound) and the head runs. `k22View_shared_congr` (a shared view does not depend
   on the thread id) gives `hviews` for two threads of one CTA (`k22HeadViews_eq`).
   `genK22C_run_seg0_noConflictT` is §38's statement without `K22HeadFp`, `hviews` and `hsv`.
34. **Same-count pairs over a whole run (round 21, §40).** `genK22C_run_rankCta_noConflict`
   composes the count-0, count-1, count-2, count-3 and count-4 pair statements for two threads of one
   rank CTA, with `hown` from `LocalStep` and `K22SimRel` (`genK22C_hown_sim`).
35. **The dynamic start frame (round 22, #2804 P16).** Writer 1's round-41 `genLaunchC` takes the
   launch values `vals` and starts at `ScaleArgs.toExecFrameDyn ((genProgram cfg).launchDims vals)`.
   Every launch theorem of this file takes an implicit `vals`, the definitions over `genLaunchC`
   (`K22HeadStretch`, `K22ChainInv*`, `K22Seg2`, `K22HeadFp`) and `K22Count2Prem` take it
   explicitly, and the 24 start-frame premises `hf0` (with `K22Count2Prem.hf0`) are on the dynamic
   frame. The helpers `k22Dyn_lookup_ne` (the launch dimensions bind only `num_tokens`),
   `k22_toExecFrameDyn_memory`, `k22_regionsIn_startDyn`, `k22_startFrameDyn_phase` and
   `genK22C_segExtra_launchDyn` carry the bound-frame facts over. No statement changes meaning: each
   `hf0` still names the frame the launch starts at.
36. **The rank post-barrier `LocalStep` (round 22, §41).** `genK22C_rankPost_localStep` is the
   step writer 1's `hloc` inventory found missing: a rank-CTA thread after the DL-85 rank barrier,
   against the hand reduction `DL:147–152` and the `num_tokens_per_rank` store
   (`k22Launch_rankRedRun`), with the named premises `hnest`, `hfin` and `hocc`.
37. **`hfree0` on a witness; `hstX` (round 22, §42).** `k22Dyn_witness_hfree0` shows `hfree0` on
   writer 1's four-tensor witness. The literal storage premises (`hstX`, `hstR`, `hstE`) are not
   provable on any launch, since the kernel cannot evaluate `Name.toString`;
   `genK22C_run_rankCta_noConflictD` drops `hstX`.
38. **`hocc` and `hfin` at a count-4 cursor (round 23, §43).** `genK22C_rankPost_localStep_tail`
   is §41's step with `hnest`, `hfin` and `hocc` discharged from `K22TailCur`, `K22TailInv` and the
   tensor-value premise `K22RankRedSums`.
39. **The counts behind `K22RankRedSums`; the token bound (round 24, §44).**
   `genK22C_rankCounts_rows` carries each row's hand counts from its own configuration to the
   count-4 frame, `genK22C_rankPost_noShWrite` discharges the count-4 segments, and
   `genK22C_rankPost_localStep_rows` is §43's step with `hsums` from the per-row premise
   `K22RankRowSegs`. `k22_numTokens_lt_of_dyn`: `numTokens < 2^31` follows from the start-frame
   binding of `num_tokens` by #2804 P16's `int32` guard. The value of the generated count at the
   row's own configuration stays named.
40. **The DL-85 arrival; cross-count pairs (round 24, §45).** `genK22C_run_rankArrived`: once one
   thread is past the DL-85 return, every thread of its rank CTA has arrived.
   `genK22C_run_rankCta_crossCount_hb`: conflicting segment occurrences at different counts up to 4
   are `HB`-ordered.
41. **The rank count value run (round 25, §46).** `genK22C_rankSeg_counts`: from zero counts, every
   successful run of the rank segment leaves count `[tx, col]` equal to `threadRankCount bx tx col`
   (the no-hit zero `InMemZ`, the `DL:140` value run `genK22_dl140_val`, the token loop
   `genK22_tokLoop_counts`). `genK22C_rankSeg_rowCount`: so does the configuration after the
   count-2 step (`genK22C_rankSeg_segMem`). `K22ChainInvW'` adds a run from that configuration;
   `genK22C_run_seg2_onRun` puts it on the run to every later configuration.
42. **The rank post-barrier step read off the relation; the `DL:120` zero (round 26, §47).**
   `genK22C_rankPost_localStep_pin`: §43's step with `K22TailCur` and the names part of
   `K22TailInv` from writer 1's tenth `K22Seen` clause (`k22Seen_rankPostPin`,
   `k22TailInv_of_rankPostPin`); `genK22C_casePostR` is writer 1's `hPR` slot, with the two range
   values and `hsums` named at every reachable post-barrier pair. For `hz`:
   `genK22C_clearStep_zero` (the share owner's count-0 step leaves the zero),
   `genK22C_run_clearArrived` (that step is behind a count-2 step of the CTA) and
   `genK22C_rankCell_carry` (the value is kept along the run where no in-CTA segment writes it).
43. **The `DL:120` zero composed (round 27, §48).** `genK22C_seg2_zero`: at the configuration of a
   row's count-2 step, its counts cells hold the zero. The share owner's count-0 step is found on
   the run (`run_split_first`, `step_keep_other`, `genK22C_run_clearArrived`) and the zero is
   carried to the row's step (`genK22C_rankCell_carryJ`) under a no-write premise asked only at
   counts up to 3 (`genK22C_run_rankArrived`), never at the owner's count 0 or the row's own count 2
   (`run_pastPin`). `genK22C_seg2_zero_c2` and `genK22C_seg2_zeroR` discharge that premise by the
   writing thread's count (counts 0, 1, 2 and 3: `genK22C_run_seg0_fp`, `genK22C_run_seg1_noAccess`,
   `genK22C_segOcc_rank2`, `genK22C_run_seg3_noAccess`) from every thread's `K22Count2Prem` and
   `hfree0`; `genK22C_rankSeg_rowCountZ` is `genK22C_rankSeg_rowCount` without `hz`.
44. **The range values at the count-4 frame; the tail's `topk_idx` footprint (round 28, §49).**
   `genK22C_rangeVals4_frame`: from writer 1's count-2 table `K22RankSegAt`, the region
   `K22Base.rb` (`.re`) names at the rank segment's end frame is `k22LocalVar c tx rank_begin_idx`
   (`rank_end_idx`), and the post-barrier cursor evaluates both scalars to the head's values at
   every memory agreeing with that frame on their cells. `genK22C_rangeVals4_cfg` takes the memory
   from the count-2 step (`genK22C_rankSeg_segMem`) and `K22LocalEq`; `genK22C_rangeVals4_chainW`
   reads its premises off `K22ChainInvW'`. `genK22C_rankRed_writes_named` and
   `genK22C_tailTopkFpW`: writer 1's `K22TailTopkFp` for workers with the launch allocations, a
   thread index and scoped allocations.
45. **The `DL:120` zero and `LocalStepR` on chains, with no `hloc` (round 29, §49 end, §50).**
   `genK22C_hown_rel` and `k22LocalEq_step_rel`: `hown` and the local-cell carry at one step from
   the relation. §50 restates §48 on `K22Reach` chains: the origins of occurrences
   (`simReach_segment_origin`, `simReach_issued_origin`), the counts and the round arrivals
   (`genK22C_thread_countsR`, `genK22C_roundArrivedR`), the thread invariants
   (`genK22C_reach_chainInv`, `genK22C_reach_chainInv3`), the per-count footprints at a chain
   configuration (`genK22C_reach_seg0_fp`, `_seg1_nil`, `_seg3_nil`, `genK22C_reach_count2_hfr`,
   `genK22C_reach_seg2_noWrite`), then `genK22C_seg2_zeroC`, `genK22C_seg2_zero_c2C`,
   `genK22C_seg2_zeroRC` and writer 1's `hz` (`genK22C_hzC`). `genK22C_localStepR_initCasesZC` is
   `genK22C_localStepR_initCasesZ` with `hz` from `genK22C_hzC` and `hPR` from `genK22C_casePostR`.
46. **`hmem`'s range values on chains; `K22TailTopkFpW` (round 30, §51).**
   `genK22C_tailTopkFpW_launch` discharges writer 1's `K22TailTopkFpW` by `genK22C_tailTopkFpW`.
   `genK22C_rangeValsR` proves the two range values of `hmem` at every chain pair from the initial
   configuration: the chain is split back to the count-2 step (`simReach_split`,
   `simReach_fire_split`, `simReach_seg_split`), where `k22Ready2_start` puts the hand thread at its
   start PC, writer 1's `genK22C_rankSegAt_splitZ` (with `hz` from `genK22C_hzC`) gives
   `K22RankSegAt`, and `genK22C_localEq_chain24` carries the local cells to count 4.
   `genK22C_rowCountR` is `genK22C_rankSeg_rowCount` at a chain's count-2 step with `hz` from
   `genK22C_hzC`. `genK22C_hmemR` gives all of `hmem` from the range values, the dtype premise
   `hdt4` and the per-row counts `hcells`; `genK22C_localStepR_initCasesZR` is
   `genK22C_localStepR_initCasesZC` with that `hmem`.

**Not covered:** that every rank-CTA occurrence
of a run is classified as pre-barrier, `K22SegOcc` or after the round-1 return. §§23 and 25 give
the classes from the counts under `LocalStep` and the frame premise `hfr`, which §28 discharges
at count 2 under `LocalStep`, the start-frame premises and two named launch premises on the tensor
arguments; segments after count 4 (§40 stops at count 4);
the footprint of the reductions after the DL-85 barrier
(§12 orders every occurrence after the round-1 return, whatever it accesses); pre-barrier against
pre-barrier pairs of one rank CTA beyond the named premises of §§39–40 (`hfree0`, shown on a
witness in §42, and the literal storage premise `hstR` of `K22Count2Prem`);
cross-CTA pairs with a pre-barrier occurrence; the expert segment and its barrier; the expert
CTAs; and so `DRF` itself; `SoundLaunch`. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (K22BarrierCfg LayoutParams K22PC k22StartPC DL85CompilerBarrier)

/-! ## 1. Hand-side disjointness -/

/-- Two rank-CTA columns `rankBegin bx + col` meet only for the same CTA and column. -/
theorem rankBegin_add_inj (L : LayoutParams) {bx bx' col col' : Nat}
    (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx')
    (hc : col < L.rankCount bx) (hc' : col' < L.rankCount bx')
    (h : L.rankBegin bx + col = L.rankBegin bx' + col') : bx = bx' ∧ col = col' := by
  have hR := L.hRanksPerSM
  have h1 := Nat.lt_of_lt_of_le hc (L.rankCount_le_ranksPerSM bx)
  have h2 := Nat.lt_of_lt_of_le hc' (L.rankCount_le_ranksPerSM bx')
  have e1 : (L.rankBegin bx + col) / L.ranksPerSM = bx - L.smBegin := by
    rw [Layout.LayoutParams.rankBegin, Nat.add_comm, Nat.add_mul_div_right _ _ hR,
      Nat.div_eq_of_lt h1, Nat.zero_add]
  have e2 : (L.rankBegin bx' + col') / L.ranksPerSM = bx' - L.smBegin := by
    rw [Layout.LayoutParams.rankBegin, Nat.add_comm, Nat.add_mul_div_right _ _ hR,
      Nat.div_eq_of_lt h2, Nat.zero_add]
  have hbx : bx = bx' := by
    have := congrArg (· / L.ranksPerSM) h
    simp only at this
    rw [e1, e2] at this
    omega
  subst hbx
  exact ⟨rfl, Nat.add_left_cancel h⟩

/-- UNSIGNED. **The hand rank-block stores of two different rank-CTA threads are disjoint:**
`is_token_in_rank` cells differ in the token (`stridedTokens`, `t % threads = tx`) or in the rank
column (`rankBegin_add_inj`), `tokens_per_rank_per_thread` cells in the CTA or the row. -/
theorem k22HandRankStores_disjoint (L : LayoutParams) (rank : Rank) {bx tx bx' tx' : Nat}
    (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (hne : bx ≠ bx' ∨ tx ≠ tx') {q : Addr}
    (hq : q ∈ k22HandRankStores L rank bx tx) (hq' : q ∈ k22HandRankStores L rank bx' tx') :
    False := by
  rcases hq with ⟨t, ht, col, hc, rfl⟩ | ⟨col, hc, rfl⟩ <;>
    rcases hq' with ⟨t', ht', col', hc', h⟩ | ⟨col', hc', h⟩
  · simp only [Layout.isTokenInRankAddr, Addr.mk.injEq, Nat.pair_eq_pair, true_and] at h
    obtain ⟨htt, hr⟩ := h
    obtain ⟨rfl, -⟩ := rankBegin_add_inj L hb hb' hc hc' hr
    rw [Layout.LayoutParams.mem_stridedTokens] at ht ht'
    have : tx = tx' := by rw [← ht, ← ht', htt]
    omega
  · simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at h
  · simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at h
  · simp only [Layout.shRankAddr, Layout.layoutCta, Addr.mk.injEq, Space.shared.injEq,
      Cta.mk.injEq, List.cons.injEq, and_true, true_and, Nat.pair_eq_pair] at h
    omega

/-! ## 2. Through `k22φ` -/

/-- `k22φ` is one-to-one on the union of the hand rank-block store sets of all rank-CTA threads. -/
theorem k22φ_handRankStores_inj (L : LayoutParams) (rank : Rank) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' : Nat} {q q' : Addr} (hq : q ∈ k22HandRankStores L rank bx tx)
    (hq' : q' ∈ k22HandRankStores L rank bx' tx') (h : k22φ L q = k22φ L q') : q = q' := by
  have hregion := congrArg Addr.region h
  rw [(k22φ_space_region L q).2, (k22φ_space_region L q').2] at hregion
  rcases hq with ⟨t, -, col, hc, rfl⟩ | ⟨col, hc, rfl⟩ <;>
    rcases hq' with ⟨t', -, col', hc', rfl⟩ | ⟨col', hc', rfl⟩
  · obtain ⟨h1, h2⟩ := k22φ_tok_inj (L.rankBegin_add_lt_numRanks hc)
      (L.rankBegin_add_lt_numRanks hc') h
    rw [h1, h2]
  · simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at hregion
  · simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at hregion
  · obtain ⟨rfl, rfl, rfl⟩ := k22φ_shRank_inj
      (Nat.lt_of_lt_of_le hc (Nat.le_trans (L.rankCount_le_ranksPerSM bx) h8))
      (Nat.lt_of_lt_of_le hc' (Nat.le_trans (L.rankCount_le_ranksPerSM bx') h8)) h
    rfl

/-- The image of a hand rank-block store is not a thread-local cell. -/
theorem k22φ_handRankStore_not_local (L : LayoutParams) (rank : Rank) {bx tx : Nat} {q : Addr}
    (hq : q ∈ k22HandRankStores L rank bx tx) : ¬ ∃ c t, (k22φ L q).space = .local c t := by
  rw [(k22φ_space_region L q).1]
  rintro ⟨c, t, h⟩
  rcases hq with ⟨_, -, _, -, rfl⟩ | ⟨_, -, rfl⟩ <;>
    simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at h

/-- The image of a hand rank-block store is not in `k22Extra`: it keeps the buffer name
`is_token_in_rank` or `tokens_per_rank_per_thread` and its global or shared space. -/
theorem k22φ_handRankStore_not_extra (L : LayoutParams) (rank : Rank) {bx tx : Nat} {q : Addr}
    (hq : q ∈ k22HandRankStores L rank bx tx) : k22φ L q ∉ k22Extra L rank := by
  obtain ⟨-, hr⟩ := k22φ_space_region L q
  rintro (hl | ⟨b, -, -, h⟩ | ⟨-, h⟩)
  · exact k22φ_handRankStore_not_local L rank hq hl
  all_goals
    rw [hr] at h
    rcases hq with ⟨_, -, _, -, rfl⟩ | ⟨_, -, rfl⟩ <;>
      simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at h

/-- A hand rank-block store image of thread `(bx, tx)` lies in no access bound of the rank segment
of a different thread `(bx', tx')`. -/
theorem k22φ_handRankStore_excl (L : LayoutParams) (rank : Rank) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx')
    (hne : bx ≠ bx' ∨ tx ≠ tx') (storage : Name → String) {q : Addr}
    (hq : q ∈ k22HandRankStores L rank bx tx)
    (h : k22φ L q ∈ k22Extra L rank ∪ k22TokLoopW L rank bx' tx' storage) : False := by
  rcases h with he | (hl | ⟨t, ht, col, hc, he⟩) | ⟨col, hc, he⟩
  · exact k22φ_handRankStore_not_extra L rank hq he
  · exact k22φ_handRankStore_not_local L rank hq hl.1
  · have hq' : Layout.isTokenInRankAddr rank t.val (L.rankBegin bx' + col) ∈
        k22HandRankStores L rank bx' tx' := .inl ⟨t, ht, col, hc, rfl⟩
    rw [k22φ_handRankStores_inj L rank h8 hq hq' he] at hq
    exact k22HandRankStores_disjoint L rank hb hb' hne hq hq'
  · have hq' : Layout.shRankAddr rank bx' tx' col ∈ k22HandRankStores L rank bx' tx' :=
      .inr ⟨col, hc, rfl⟩
    rw [k22φ_handRankStores_inj L rank h8 hq hq' he] at hq
    exact k22HandRankStores_disjoint L rank hb hb' hne hq hq'

/-! ## 3. The generated rank segments of two threads -/

/-- UNSIGNED. **Footprint disjointness of the rank segment between threads.** Under
`RankClearBarrier` and the lowering's records, let two different rank-CTA threads `(bx, tx)` and
`(bx', tx')` start the rank segment `DL:122–145` from frames with the segment invariant (and, for
the second, the read premise). A cell that the first writes and the second reads or writes is a
thread-local cell. -/
theorem genK22C_rankSeg_footprint_disjoint (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (htx : tx < 256)
    (htx' : tx' < 256) (hne : bx ≠ bx' ∨ tx ≠ tx') (c c' : Worker)
    (hctx : c.allocs = k22Allocs) (hctx' : c'.allocs = k22Allocs) (ha : AllocsScoped c)
    (ha' : AllocsScoped c') (f f' : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hf' : K22SegInv L rank bx' tx' (k22TokLoopW L rank bx' tx' c'.storage) f')
    (hs' : RegionsIn k22SegReadNames (k22Extra L rank) f') {p : Addr}
    (hw : p ∈ (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)
    (hw' : p ∈ (stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f' ∨
      p ∈ (stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f') :
    ∃ cta t, p.space = .local cta t := by
  have hW := (genK22C_rankSeg_framed cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 f hf).1 hw
  have hB : p ∈ k22Extra L rank ∪ k22TokLoopW L rank bx' tx' c'.storage := by
    rcases hw' with hw' | hr'
    · exact .inr ((genK22C_rankSeg_framed cfg clearCfg h hr L rank bx' tx' c' hctx' ha' h256 htx'
        h8 f' hf').1 hw')
    · exact (genK22C_rankSeg_read cfg clearCfg h hr L rank bx' tx' c' hctx' ha' h256 htx' h8 f'
        ⟨hf', hs'⟩).2.1 hr'
  rcases hW with (hl | ⟨t, ht, col, hc, rfl⟩) | ⟨col, hc, rfl⟩
  · exact hl.1
  · exact (k22φ_handRankStore_excl L rank h8 hb hb' hne c'.storage
      (.inl ⟨t, ht, col, hc, rfl⟩) hB).elim
  · exact (k22φ_handRankStore_excl L rank h8 hb hb' hne c'.storage (.inr ⟨col, hc, rfl⟩) hB).elim

/-- UNSIGNED. **`genK22C_rankSeg_footprint_disjoint` in the vocabulary of `DataRace`.** Let `x` and
`y` be the segment occurrences of the rank segments of two different rank-CTA threads, with the
generated footprints (`Fx.segment`: reads and writes of the effect from the frame). If they access
one cell, at least one of them writing it, the cell is thread-local. -/
theorem genK22C_rankSeg_noConflict (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (htx : tx < 256)
    (htx' : tx' < 256) (hne : bx ≠ bx' ∨ tx ≠ tx') (c c' : Worker)
    (hctx : c.allocs = k22Allocs) (hctx' : c'.allocs = k22Allocs) (ha : AllocsScoped c)
    (ha' : AllocsScoped c') (f f' : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hf' : K22SegInv L rank bx' tx' (k22TokLoopW L rank bx' tx' c'.storage) f')
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f)
    (hs' : RegionsIn k22SegReadNames (k22Extra L rank) f') (a a' : Agent)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hx : (Occurrence.segment a
      ((stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
      ((stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)).access p k m)
    (hy : (Occurrence.segment a'
      ((stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f')
      ((stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f')).access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) :
    ∃ cta t, p.space = .local cta t := by
  have seg : ∀ {R W : Set Addr} {b : Agent} {k : AccessKind} {m : Dist.Mode},
      (Occurrence.segment b R W).access p k m → (k = .load ∧ p ∈ R) ∨ (k = .store ∧ p ∈ W) := by
    intro R W b k m hacc
    cases k <;> cases m <;> simp only [Occurrence.access] at hacc
    · exact .inl ⟨rfl, hacc⟩
    · exact .inr ⟨rfl, hacc⟩
  rcases hwr with hk | hk
  · rcases seg hx with ⟨rfl, -⟩ | ⟨-, hpx⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_rankSeg_footprint_disjoint cfg clearCfg h hr L rank h256 h8 hb hb' htx htx'
        hne c c' hctx hctx' ha ha' f f' hf hf' hs' hpx
        ((seg hy).elim (fun h => .inr h.2) (fun h => .inl h.2))
  · rcases seg hy with ⟨rfl, -⟩ | ⟨-, hpy⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_rankSeg_footprint_disjoint cfg clearCfg h hr L rank h256 h8 hb' hb htx' htx
        (hne.imp Ne.symm Ne.symm) c' c hctx' hctx ha' ha f' f hf' hf hs hpy
        ((seg hx).elim (fun h => .inr h.2) (fun h => .inl h.2))

/-! ## 4. The clear class against the rank segment -/

/-- Every cell of the clear class is a `tokens_per_rank_per_thread` cell in shared space. -/
theorem k22RankCleared_region {L : LayoutParams} {rank : Rank} {p : Addr}
    (hp : p ∈ k22RankCleared L rank) :
    p.region = "tokens_per_rank_per_thread" ∧ ∃ bx, p.space = .shared (Layout.layoutCta rank bx) := by
  obtain ⟨bx, t, col, -, -, -, -, rfl⟩ := hp
  rw [φSh_rank]
  exact ⟨rfl, bx, rfl⟩

/-- UNSIGNED. **The clear class meets the rank segment of `(bx, tx)` only in its own row.** Every
cell of `k22RankCleared` that the rank segment reads or writes (from a frame with the segment
invariant and the read premise) is the `k22φ` image of `shRankAddr rank bx tx col`, `col <
rankCount bx`. With `genK22C_rankSeg_footprint_disjoint`, the `DL:120` clear share of one thread
against the own row of another is the only cross-thread conflict of the rank segments outside
thread-local cells before the DL-85 rank barrier; the clear barrier orders it (§5). -/
theorem genK22C_rankSeg_cleared_ownRow (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (f : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f) {p : Addr}
    (hp : p ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f ∨
      p ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
    (hc : p ∈ k22RankCleared L rank) :
    ∃ col, col < L.rankCount bx ∧ p = k22φ L (Layout.shRankAddr rank bx tx col) := by
  have hB : p ∈ k22Extra L rank ∪ k22TokLoopW L rank bx tx c.storage := by
    rcases hp with hw | hr'
    · exact .inr ((genK22C_rankSeg_framed cfg clearCfg h hr L rank bx tx c hctx ha h256 htx
        h8 f hf).1 hw)
    · exact (genK22C_rankSeg_read cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 f
        ⟨hf, hs⟩).2.1 hr'
  obtain ⟨hreg, b, hsp⟩ := k22RankCleared_region hc
  rcases hB with (⟨c', t', hl⟩ | ⟨b', -, -, h'⟩ | ⟨-, h'⟩) | (hl | ⟨t, -, col, -, rfl⟩) |
      ⟨col, hcol, rfl⟩
  · rw [hsp] at hl; cases hl
  · rw [hreg] at h'; exact absurd h' (by decide)
  · rw [hreg] at h'; exact absurd h' (by decide)
  · obtain ⟨c', t', hl⟩ := hl.1; rw [hsp] at hl; cases hl
  · rw [k22φ_tok] at hreg; simp at hreg
  · exact ⟨col, hcol, rfl⟩

/-! ## 5. Ordering at the barriers -/

/-- UNSIGNED. **The generated halves of one barrier call form a round edge.** On a launch whose
roster of the block phase object of CTA `c` has 256 distinct members and whose initial count is 0,
the arrival `SyncCut.half c 256 (2m)` of `a` at position `i` and the return
`SyncCut.half c 256 (2m + 1)` of `b` at position `j` form a `RoundEdge` with round `m + 1`, given
`RoundEdge`'s counting clauses: the return threshold `(m + 1) * 256` is `k * members.length`.
This RESTATES nine of `RoundEdge`'s clauses for the block phase object (delegated review on #2915);
its own content is `half_even`/`half_odd` and the threshold. `genK22C_roundEdge_of_run` (§10)
derives every clause on the runs of the generated launch. -/
theorem syncCut_roundEdge {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {c : Cta} {m : Nat} {a b : Agent} {members : List Agent}
    (hros : l.roster (SyncCut.phaseObject c 256) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (ha : a ∈ members) (hb : b ∈ members)
    (hinit : l.initialCount (SyncCut.phaseObject c 256) = 0) (hij : i < j)
    (hi : (h[i]? >>= Occurrence.event?) = some (a, SyncCut.half c 256 (2 * m)))
    (hj : (h[j]? >>= Occurrence.event?) = some (b, SyncCut.half c 256 (2 * m + 1)))
    (honly : ∀ x ∈ h.take j, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = SyncCut.phaseObject c 256 → ae.1 ∈ members ∧
        ae.2 = .bump ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩)
    (harr : let arrivals := (fun (n : Nat) (who : Agent) =>
        ((h.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧
            ae.2.bump? = some ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩)));
      arrivals (i + 1) a = m + 1 ∧ ∀ who ∈ members, m + 1 ≤ arrivals j who)
    (hpairs : Mode.Pairs l.reach p a b (.atomic .cta .release) (.atomic .cta .acquire)) :
    RoundEdge l h p i j := by
  rw [Cursor.half_even] at hi
  rw [Cursor.half_odd] at hj
  exact ⟨SyncCut.phaseObject c 256, a, b, .atomic .cta .release, .atomic .cta .acquire, members,
    m + 1, by simp [SyncCut.phaseObject], hros, hnd, ha, hb, hinit, Nat.succ_pos m, hij, hi,
    by rw [hlen]; exact hj, honly, harr, hpairs⟩

/-- UNSIGNED. **Ordering across a barrier.** If `x` precedes the arrival of its thread in program
order, the arrival and the return of another thread form a round edge, and the return precedes `y`
in that thread's program order, then `x` happens before `y`. -/
theorem hb_across_round {P : Type} {l : Launch P} {h : History} {p : Addr} {i a w j : Nat}
    {x xa xw y : Occurrence} {A B : Agent}
    (hia : i < a) (hx : h[i]? = some x) (hxa : h[a]? = some xa)
    (hpx : x.program? = some A) (hpa : xa.program? = some A)
    (hRE : RoundEdge l h p a w)
    (hwj : w < j) (hxw : h[w]? = some xw) (hy : h[j]? = some y)
    (hpw : xw.program? = some B) (hpy : y.program? = some B) :
    HB l h p i j := by
  have hround : HB l h p a w := by
    have ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, haw, _⟩ := hRE
    exact .single ⟨xa, xw, hxa, hxw, haw, Or.inr (Or.inl hRE)⟩
  exact Relation.TransGen.trans (.single ⟨x, xa, hx, hxa, hia, Or.inl ⟨A, hpx, hpa⟩⟩)
    (Relation.TransGen.trans hround (.single ⟨xw, y, hxw, hy, hwj, Or.inl ⟨B, hpw, hpy⟩⟩))

/-! ## 6. The thread-scoped local bound (round 2, step 1) -/

/-- UNSIGNED. The cells worker `c` may touch: every cell that is not thread-local, and the
thread-local cells of `c`'s own thread. Two threads' sets meet only outside thread-local cells. -/
def ownCells (c : Worker) : Set Addr :=
  {p | ∀ cta t, p.space = .local cta t → cta = c.cta ∧ t = c.tid.getD 0}

/-- UNSIGNED. **The thread-scoped form of `LocalAllocsIn`.** Only the thread-local cells of `c`'s
own thread (`.local c.cta (c.tid.getD 0)`) in each name's storage region must lie in `W`; the
allocation rule `Fx.bounded_allocLocalAt` needs no more. -/
def LocalAllocsAt (c : Worker) (Ns : List Name) (W : Set Addr) : Prop :=
  ∀ n ∈ Ns, ∀ p : Addr, p.space = .local c.cta (c.tid.getD 0) → p.region = ⟨c.storage n⟩ → p ∈ W

theorem localAllocsAt_ownCells (c : Worker) (Ns : List Name) :
    LocalAllocsAt c Ns (ownCells c) := by
  intro n _ p hp _ cta t h
  rw [hp] at h
  injection h with h1 h2
  exact ⟨h1.symm, h2.symm⟩

/-- A thread-local allocation binds a region in its own thread's storage (`Fx.bounded_allocLocalL`
with the thread-scoped premise). -/
theorem Fx.bounded_allocLocalAt {Ns : List Name} {W : Set Addr} (c : Worker)
    (hW : LocalAllocsAt c Ns W) (a : Allocation) (ha : threadLocalForm a.form = Bool.true) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (allocFx c a) := by
  intro f hf
  refine ⟨fun _ h => h.elim, fun _ _ => trivial, fun g hg => ?_⟩
  obtain ⟨r, rfl, hb⟩ := allocate_eq c f g a hg
  intro m hm r' hmem
  rcases List.mem_cons.1 hmem with he | hmem
  · simp only [Prod.mk.injEq, Expr.Scalar.region.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    intro p ⟨hs, hreg⟩
    rw [hb] at hs hreg
    refine hW _ hm p ?_ hreg
    rw [hs]
    obtain ⟨n, form⟩ := a
    cases form <;> simp_all [threadLocalForm, Allocation.addr, AllocForm.space]
  · exact hf m hm r' hmem

theorem stmtFx_boundedAt_assign {Nr : List Name} {X : Set Addr} (ctx : Worker)
    (hW : LocalAllocsAt ctx Nr X) (lib : Ops.Library) (dst : Place) (x : Value)
    (h : segOk ctx.allocs Nr (.assign dst x) = Bool.true)
    (hr : stmtReadsOk Nr (.assign dst x) = Bool.true) :
    Fx.Bounded (RegionsIn Nr X) X X (stmtFx ctx (.assign dst x) lib) := by
  refine Fx.bounded_reads (R' := Set.univ) ?_ fun f hf p hp => ?_
  · rcases dst with n | ⟨n, cs⟩ | _
    · cases x
      case call callee args =>
        simp only [segOk] at h
        simp only [stmtFx]
        split
        · rename_i a ha
          rw [ha] at h
          exact Fx.bounded_allocLocalAt ctx hW a h
        · exact Fx.bounded_assignVar
      all_goals exact Fx.bounded_assignVar
    · simp only [segOk, List.contains_iff_mem] at h
      exact Fx.bounded_regionStore h
    · simp [segOk] at h
  · rcases dst with n | ⟨n, cs⟩ | _
    · exact valReads_sub hf x (by simpa [stmtReadsOk] using hr)
        (stmtFx_assignVar_reads ctx lib n x f hp)
    · simp only [stmtReadsOk, Bool.and_eq_true] at hr
      have hp' : p ∈ Expr.evalReads f x ∪ Expr.indexReads f cs := hp
      exact Set.union_subset (valReads_sub hf x hr.1) (idxReads_sub hf cs hr.2) hp'
    · simp [segOk] at h

mutual
/-- UNSIGNED helper. **The read calculus with the thread-scoped premise** (`stmtFx_boundedR` with
`LocalAllocsAt` for `localCells ⊆ X`). -/
theorem stmtFx_boundedRAt {Nr : List Name} {X : Set Addr} (ctx : Worker)
    (hW : LocalAllocsAt ctx Nr X) (plan : Ops.FillPlan) : ∀ s : Statement,
      segOk ctx.allocs Nr s = Bool.true → stmtReadsOk Nr s = Bool.true →
      Fx.Bounded (RegionsIn Nr X) X X
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | .assign dst x, h, hr => stmtFx_boundedAt_assign ctx hW _ dst x h hr
  | .update dst op x, h, hr => by
    rcases dst with n | ⟨n, cs⟩ | _
    · simp [segOk] at h
    · simp only [segOk, List.contains_iff_mem] at h
      simp only [stmtReadsOk, Bool.and_eq_true] at hr
      refine Fx.bounded_reads (Fx.bounded_regionUpdate h) fun f hf p hp => ?_
      have hp' : p ∈ Expr.evalReads f x ∪ Expr.evalReads f (.index n cs) := hp
      exact Set.union_subset (valReads_sub hf x hr.1) (valReads_sub hf _ hr.2) hp'
    · simp [segOk] at h
  | .invoke g args, h, _ => by
    simp only [segOk] at h
    split at h
    · rename_i n hc
      rw [clearTarget?_eq hc]
      simp only [List.contains_iff_mem] at h
      refine Fx.bounded_reads (Fx.bounded_clear ctx plan h) fun f _ p hp => ?_
      simp only [stmtFx, invokeFx] at hp
      split at hp
      · rename_i k hk
        rw [clear_contract_reads ctx plan hk] at hp
        exact hp.elim
      · exact hp.elim
    · cases h
  | .loop bs iter args code, h, hr => by
    simp only [stmtReadsOk, Bool.and_eq_true] at hr
    exact Fx.bounded_loopR ctx _ hr.1
      (stmtsFx_boundedRAt ctx hW plan code (by simpa [segOk] using h) hr.2)
  | .branch c y n, h, hr => by
    simp only [segOk, Bool.and_eq_true] at h
    simp only [stmtReadsOk, Bool.and_eq_true] at hr
    exact Fx.bounded_branchR ctx _ hr.1.1 (stmtsFx_boundedRAt ctx hW plan y h.1 hr.1.2)
      (stmtsFx_boundedRAt ctx hW plan n h.2 hr.2)
  | .annotate .., h, _ | .ret .., h, _ | .kernel .., h, _ | .role .., h, _ | .assertStatic .., h, _
  | .breakLoop, h, _ | .continueLoop, h, _ | .whileLoop .., h, _ => by simp [segOk] at h

theorem stmtsFx_boundedRAt {Nr : List Name} {X : Set Addr} (ctx : Worker)
    (hW : LocalAllocsAt ctx Nr X) (plan : Ops.FillPlan) : ∀ ss : List Statement,
      segOkL ctx.allocs Nr ss = Bool.true → stmtsReadsOk Nr ss = Bool.true →
      Fx.Bounded (RegionsIn Nr X) X X
        (stmtsFx ctx ss (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | [], _, _ => by simp only [stmtsFx]; exact Fx.bounded_ok _ _ _
  | s :: ss, h, hr => by
    simp only [segOkL, Bool.and_eq_true] at h
    simp only [stmtsReadsOk, Bool.and_eq_true] at hr
    simp only [stmtsFx]
    exact Fx.bounded_seq (stmtFx_boundedRAt ctx hW plan s h.1 hr.1)
      (stmtsFx_boundedRAt ctx hW plan ss h.2 hr.2)
end

/-- The names the rank segment writes, allocates or reads through an index. -/
def k22SegAllNames : List Name := rankSegNames ++ k22SegReadNames

/-- `rankSeg` is covered by the write and the read rules on `k22SegAllNames` (kernel `decide`). -/
theorem genK22C_rankSeg_okAll (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    segOkL k22Allocs k22SegAllNames (rankSeg cfg clearCfg) = Bool.true ∧
      stmtsReadsOk k22SegAllNames (rankSeg cfg clearCfg) = Bool.true := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> decide +kernel

/-- UNSIGNED. **The rank segment stays in its own thread.** Under `RankClearBarrier`, with the
lowering's records, from every frame whose regions bound to the segment's names lie in
`ownCells c`, the rank segment reads and writes only inside `ownCells c`. -/
theorem genK22C_rankSeg_own (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (c : Worker)
    (hctx : c.allocs = k22Allocs) :
    Fx.Bounded (RegionsIn k22SegAllNames (ownCells c)) (ownCells c) (ownCells c)
      (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  obtain ⟨h1, h2⟩ := genK22C_rankSeg_okAll cfg clearCfg h hr
  exact stmtsFx_boundedRAt c (localAllocsAt_ownCells c _) k22Plan _ (by rw [hctx]; exact h1) h2

/-- A frame scoped to a thread agent binds no region of another thread's local space. -/
theorem regionsIn_ownCells_of_scoped {c : Worker} {g t : Nat} (hth : c.thread = some (g, t))
    {f : Expr.Frame} (hs : Expr.Scoped c.agent f.names) (Ns : List Name) :
    RegionsIn Ns (ownCells c) f := by
  intro n _ r hmem p hp cta u hl
  have hsp := hp.1
  have hv := hs n r hmem
  rw [ViewName.visible_iff_accessible, ← hsp, hl] at hv
  simp only [Worker.agent, hth, Accessible] at hv
  simp only [Worker.tid, hth, Option.map_some, Option.getD_some]
  exact ⟨hv.1.symm, hv.2.symm⟩

/-- UNSIGNED. **Full footprint disjointness of the rank segment between threads** (strengthens
`genK22C_rankSeg_footprint_disjoint`). Let workers `c` and `c'` be threads `tx` and `tx'` of rank
CTAs `bx` and `bx'` (`bx ≠ bx' ∨ tx ≠ tx'`), each starting the rank segment from a frame with the
segment invariant, scoped to its own agent (and, for the second, the read premise). No cell is
written by the first and read or written by the second. -/
theorem genK22C_rankSeg_disjoint (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' g g' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (htx : tx < 256)
    (htx' : tx' < 256) (hne : bx ≠ bx' ∨ tx ≠ tx') (c c' : Worker)
    (hth : c.thread = some (g, tx)) (hth' : c'.thread = some (g', tx'))
    (hcta : c.cta = Layout.layoutCta rank bx) (hcta' : c'.cta = Layout.layoutCta rank bx')
    (hctx : c.allocs = k22Allocs) (hctx' : c'.allocs = k22Allocs) (ha : AllocsScoped c)
    (ha' : AllocsScoped c') (f f' : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hf' : K22SegInv L rank bx' tx' (k22TokLoopW L rank bx' tx' c'.storage) f')
    (hs' : RegionsIn k22SegReadNames (k22Extra L rank) f')
    (hsc : Expr.Scoped c.agent f.names) (hsc' : Expr.Scoped c'.agent f'.names) {p : Addr}
    (hw : p ∈ (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)
    (hw' : p ∈ (stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f' ∨
      p ∈ (stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f') : False := by
  obtain ⟨cta, t, hl⟩ := genK22C_rankSeg_footprint_disjoint cfg clearCfg h hr L rank h256 h8 hb hb'
    htx htx' hne c c' hctx hctx' ha ha' f f' hf hf' hs' hw hw'
  have ho := (genK22C_rankSeg_own cfg clearCfg h hr c hctx f
    (regionsIn_ownCells_of_scoped hth hsc _)).1 hw cta t hl
  have hB := genK22C_rankSeg_own cfg clearCfg h hr c' hctx' f'
    (regionsIn_ownCells_of_scoped hth' hsc' _)
  have ho' : p ∈ ownCells c' := hw'.elim (fun h => hB.1 h) (fun h => hB.2.1 h)
  obtain ⟨e1, e2⟩ := ho
  obtain ⟨e1', e2'⟩ := ho' cta t hl
  simp only [Worker.tid, hth, hth', Option.map_some, Option.getD_some] at e2 e2'
  rw [hcta] at e1
  rw [hcta'] at e1'
  have hbx : bx = bx' := by
    have := e1.symm.trans e1'
    simp only [Layout.layoutCta, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at this
    exact this
  rcases hne with hne | hne
  · exact hne hbx
  · exact hne (e2.symm.trans e2')

/-- UNSIGNED. **`genK22C_rankSeg_disjoint` in the vocabulary of `DataRace`**: two segment
occurrences of the rank segments of two different rank-CTA threads never conflict. -/
theorem genK22C_rankSeg_noConflict_full (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' g g' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (htx : tx < 256)
    (htx' : tx' < 256) (hne : bx ≠ bx' ∨ tx ≠ tx') (c c' : Worker)
    (hth : c.thread = some (g, tx)) (hth' : c'.thread = some (g', tx'))
    (hcta : c.cta = Layout.layoutCta rank bx) (hcta' : c'.cta = Layout.layoutCta rank bx')
    (hctx : c.allocs = k22Allocs) (hctx' : c'.allocs = k22Allocs) (ha : AllocsScoped c)
    (ha' : AllocsScoped c') (f f' : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hf' : K22SegInv L rank bx' tx' (k22TokLoopW L rank bx' tx' c'.storage) f')
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f)
    (hs' : RegionsIn k22SegReadNames (k22Extra L rank) f')
    (hsc : Expr.Scoped c.agent f.names) (hsc' : Expr.Scoped c'.agent f'.names) (a a' : Agent)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hx : (Occurrence.segment a
      ((stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
      ((stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)).access p k m)
    (hy : (Occurrence.segment a'
      ((stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f')
      ((stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f')).access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  have seg : ∀ {R W : Set Addr} {b : Agent} {k : AccessKind} {m : Dist.Mode},
      (Occurrence.segment b R W).access p k m → (k = .load ∧ p ∈ R) ∨ (k = .store ∧ p ∈ W) := by
    intro R W b k m hacc
    cases k <;> cases m <;> simp only [Occurrence.access] at hacc
    · exact .inl ⟨rfl, hacc⟩
    · exact .inr ⟨rfl, hacc⟩
  rcases hwr with hk | hk
  · rcases seg hx with ⟨rfl, -⟩ | ⟨-, hpx⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_rankSeg_disjoint cfg clearCfg h hr L rank h256 h8 hb hb' htx htx' hne c c'
        hth hth' hcta hcta' hctx hctx' ha ha' f f' hf hf' hs' hsc hsc' hpx
        ((seg hy).elim (fun h => .inr h.2) (fun h => .inl h.2))
  · rcases seg hy with ⟨rfl, -⟩ | ⟨-, hpy⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_rankSeg_disjoint cfg clearCfg h hr L rank h256 h8 hb' hb htx' htx
        (hne.imp Ne.symm Ne.symm) c' c hth' hth hcta' hcta hctx' hctx ha' ha f' f hf' hf hs
        hsc' hsc hpy ((seg hx).elim (fun h => .inr h.2) (fun h => .inl h.2))

/-! ## 7. The rank-CTA run invariant (round 2, step 2) -/

/-- The arrivals of `who` on the block phase object of CTA `c` among the first `n` occurrences of
`h`, as `RoundEdge` counts them. -/
def phaseArrivals (h : History) (c : Cta) (n : Nat) (who : Agent) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧
      ae.2.bump? = some ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩))

/-- UNSIGNED. **The rank-CTA run invariant** of CTA `c` on launch `l` and history `h`, for the
generated `T.sync_threads()` halves (`SyncCut.half c 256`). It supplies what `syncCut_roundEdge`
needs on every pair of positions: the roster (256 distinct members), the zero initial count, the
counting clauses (only members bump the phase object, and only with the release add of one; a
round-`m` return sees `m + 1` arrivals of every member) and the pairing of every member's release
with every member's acquire. The round of an arrival is not part of the event (every arrival half
`SyncCut.half c 256 (2 * m)` is the same bump), so it is read from the count in `ArriveAt`. -/
structure K22RankRound {P : Type} (l : Launch P) (h : History) (c : Cta) (members : List Agent) :
    Prop where
  roster : l.roster (SyncCut.phaseObject c 256) = some members
  length : members.length = 256
  nodup : members.Nodup
  init : l.initialCount (SyncCut.phaseObject c 256) = 0
  only : ∀ x ∈ h, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
    bump.counter = SyncCut.phaseObject c 256 → ae.1 ∈ members ∧
      ae.2 = .bump ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩
  ret : ∀ j b m, (h[j]? >>= Occurrence.event?) = some (b, SyncCut.half c 256 (2 * m + 1)) →
    ∀ who ∈ members, m + 1 ≤ phaseArrivals h c j who
  pairs : ∀ p a b, a ∈ members → b ∈ members →
    Mode.Pairs l.reach p a b (.atomic .cta .release) (.atomic .cta .acquire)

/-- The barrier witness of an arrival: thread `A` issues an arrival on CTA `c`'s block barrier at
position `a`, and it is its `(m + 1)`-th, so its round-`m` arrival. -/
def ArriveAt (h : History) (c : Cta) (A : Agent) (m a : Nat) : Prop :=
  ∃ x, h[a]? = some x ∧ x.program? = some A ∧ x.event? = some (A, SyncCut.half c 256 (2 * m)) ∧
    phaseArrivals h c (a + 1) A = m + 1

/-- The barrier witness of a return: thread `A` issues its round-`m` return at position `w`. -/
def ReturnAt (h : History) (c : Cta) (A : Agent) (m w : Nat) : Prop :=
  ∃ x, h[w]? = some x ∧ x.program? = some A ∧
    x.event? = some (A, SyncCut.half c 256 (2 * m + 1))

/-- Position `i` comes before thread `A`'s round-`m` arrival. -/
def BeforeRound (h : History) (c : Cta) (A : Agent) (m i : Nat) : Prop :=
  ∃ a, i < a ∧ ArriveAt h c A m a

/-- Position `i` comes after thread `A`'s round-`m` return. -/
def AfterRound (h : History) (c : Cta) (A : Agent) (m i : Nat) : Prop :=
  ∃ w, w < i ∧ ReturnAt h c A m w

theorem phaseArrivals_mono (h : History) (c : Cta) (who : Agent) {n n' : Nat} (hle : n ≤ n') :
    phaseArrivals h c n who ≤ phaseArrivals h c n' who := by
  unfold phaseArrivals
  rw [show h.take n = (h.take n').take n by rw [List.take_take, Nat.min_eq_left hle]]
  exact ((List.take_sublist _ _).filterMap _).countP_le

theorem phaseArrivals_arrive {h : History} {c : Cta} {A : Agent} {m a : Nat}
    (hA : ArriveAt h c A m a) : phaseArrivals h c (a + 1) A = phaseArrivals h c a A + 1 := by
  obtain ⟨x, hx, -, he, -⟩ := hA
  unfold phaseArrivals
  rw [List.take_add_one, hx]
  simp [List.filterMap_append, List.countP_append, he, Cursor.half_even, Event.bump?]

/-- **The counting clauses order the halves.** Under the run invariant, the round-`m` arrival of a
member precedes the round-`m` return of every thread. -/
theorem K22RankRound.arrive_lt_return {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members) {A B : Agent} {m a w : Nat}
    (hAm : A ∈ members) (hA : ArriveAt h c A m a) (hB : ReturnAt h c B m w) : a < w := by
  have hs := phaseArrivals_arrive hA
  obtain ⟨xa, hxa, -, hea, h1⟩ := hA
  obtain ⟨xw, hxw, -, hew⟩ := hB
  have h2 := R.ret w B m (by rw [hxw]; exact hew) A hAm
  refine Nat.lt_of_not_le fun hle => ?_
  have := phaseArrivals_mono h c A hle
  omega

/-- UNSIGNED. **The rank-CTA run invariant supplies the round edge.** Under `K22RankRound`, the
round-`m` arrival of member `A` at `a` and the round-`m` return of member `B` at `w` form a
`RoundEdge` (`syncCut_roundEdge`, with `a < w` from the counting clauses). -/
theorem K22RankRound.roundEdge {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members) {A B : Agent} {m a w : Nat} (p : Addr)
    (hAm : A ∈ members) (hBm : B ∈ members) (hA : ArriveAt h c A m a) (hB : ReturnAt h c B m w) :
    RoundEdge l h p a w := by
  have hlt := R.arrive_lt_return hAm hA hB
  obtain ⟨xa, hxa, -, hea, hcount⟩ := hA
  obtain ⟨xw, hxw, -, hew⟩ := hB
  have hi : (h[a]? >>= Occurrence.event?) = some (A, SyncCut.half c 256 (2 * m)) := by
    rw [hxa]; exact hea
  have hj : (h[w]? >>= Occurrence.event?) = some (B, SyncCut.half c 256 (2 * m + 1)) := by
    rw [hxw]; exact hew
  exact syncCut_roundEdge R.roster R.length R.nodup hAm hBm R.init hlt hi hj
    (fun x hx => R.only x (List.mem_of_mem_take hx))
    ⟨hcount, fun who hw => R.ret w B m hj who hw⟩ (R.pairs p A B hAm hBm)

/-- UNSIGNED. **Every pair across one barrier round is ordered.** Under `K22RankRound`, if `x` at
`i` is an occurrence of member `A` before its round-`m` arrival and `y` at `j` an occurrence of
member `B` after its round-`m` return, then `x` happens before `y` (`hb_across_round`). -/
theorem K22RankRound.hb {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members) {A B : Agent} {m i j : Nat}
    {x y : Occurrence} (p : Addr) (hAm : A ∈ members) (hBm : B ∈ members)
    (hx : h[i]? = some x) (hpx : x.program? = some A) (hbx : BeforeRound h c A m i)
    (hy : h[j]? = some y) (hpy : y.program? = some B) (hay : AfterRound h c B m j) :
    HB l h p i j := by
  obtain ⟨a, hia, hA⟩ := hbx
  obtain ⟨w, hwj, hB⟩ := hay
  have hRE := R.roundEdge p hAm hBm hA hB
  obtain ⟨xa, hxa, hpa, -⟩ := hA
  obtain ⟨xw, hxw, hpw, -⟩ := hB
  exact hb_across_round hia hx hxa hpx hpa hRE hwj hxw hy hpw hpy

/-- **No position is after one member's round-`m` return and before an earlier-or-equal one of
another member's round-`m` arrival.** -/
theorem K22RankRound.not_after_before {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members) {A B : Agent} {m i j : Nat}
    (hBm : B ∈ members) (hai : AfterRound h c A m i) (hbj : BeforeRound h c B m j) (hij : i ≤ j) :
    False := by
  obtain ⟨w, hwi, hA⟩ := hai
  obtain ⟨a, hja, hB⟩ := hbj
  have := R.arrive_lt_return hBm hB hA
  omega

/-! ## 8. DRF of the rank segment and its clear barrier, at run level (round 2, step 3) -/

/-- UNSIGNED. A rank-segment occurrence of worker `cw` (thread `tx` of rank CTA `bx`): the
generated footprint of `rankSeg` from a frame with the segment invariant, the read premise and the
worker's scope. -/
def K22SegOcc (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams)
    (rank : Rank) (bx tx : Nat) (cw : Worker) (x : Occurrence) : Prop :=
  ∃ f : Expr.Frame, K22SegInv L rank bx tx (k22TokLoopW L rank bx tx cw.storage) f ∧
    RegionsIn k22SegReadNames (k22Extra L rank) f ∧ Expr.Scoped cw.agent f.names ∧
    x = .segment cw.agent
      ((stmtsFx cw (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt cw.mode cw.support cw.rounding k22Plan)).reads f)
      ((stmtsFx cw (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt cw.mode cw.support cw.rounding k22Plan)).writes f)

/-- UNSIGNED. **Run-level DRF of the rank segment and its clear barrier in one rank CTA.** On a
history with the rank-CTA run invariant of CTA `layoutCta rank bx`, let `x` at `i < j` and `y` at
`j` be occurrences of two different threads `tx ≠ tx'` of that CTA (workers `cw`, `cw'`, members
of the roster) that access one cell `p`, one of them writing it. If the pair is

- a pre-barrier occurrence (before its thread's round-0 arrival, the clear barrier, any footprint)
  against a rank-segment occurrence after the other thread's round-0 return, or
- a rank-segment occurrence after its thread's round-0 return against a pre-barrier occurrence, or
- two rank-segment occurrences,

then it is not a race: `x` happens before `y` (the first class, `K22RankRound.hb` with `m = 0`),
and the other two classes do not occur (`K22RankRound.not_after_before`,
`genK22C_rankSeg_noConflict_full`). No whole generated run is yet shown to meet
its premises (see the module's vacuity note). §14 instantiates class 1 on an abstract history
whose clear-barrier wait fires. -/
theorem genK22C_rankRound_noRace (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {P : Type} {l : Launch P} {hist : History} {members : List Agent} {bx : Nat}
    (R : K22RankRound l hist (Layout.layoutCta rank bx) members)
    {tx tx' g g' : Nat} (hb : L.smBegin ≤ bx) (htx : tx < 256) (htx' : tx' < 256)
    (hne : tx ≠ tx') (cw cw' : Worker)
    (hth : cw.thread = some (g, tx)) (hth' : cw'.thread = some (g', tx'))
    (hcta : cw.cta = Layout.layoutCta rank bx) (hcta' : cw'.cta = Layout.layoutCta rank bx)
    (hctx : cw.allocs = k22Allocs) (hctx' : cw'.allocs = k22Allocs) (ha : AllocsScoped cw)
    (ha' : AllocsScoped cw') (hAm : cw.agent ∈ members) (hBm : cw'.agent ∈ members)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : hist[i]? = some x) (hy : hist[j]? = some y)
    (hpx : x.program? = some cw.agent) (hpy : y.program? = some cw'.agent)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode} (hax : x.access p k m)
    (hay : y.access p k' m') (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hcls : (BeforeRound hist (Layout.layoutCta rank bx) cw.agent 0 i ∧
        AfterRound hist (Layout.layoutCta rank bx) cw'.agent 0 j ∧
        K22SegOcc cfg clearCfg L rank bx tx' cw' y) ∨
      (AfterRound hist (Layout.layoutCta rank bx) cw.agent 0 i ∧
        K22SegOcc cfg clearCfg L rank bx tx cw x ∧
        BeforeRound hist (Layout.layoutCta rank bx) cw'.agent 0 j) ∨
      (K22SegOcc cfg clearCfg L rank bx tx cw x ∧ K22SegOcc cfg clearCfg L rank bx tx' cw' y)) :
    HB l hist p i j := by
  rcases hcls with ⟨hbx, hay', -⟩ | ⟨hai, -, hbj⟩ | ⟨⟨f, hf, hs, hsc, rfl⟩, ⟨f', hf', hs', hsc', rfl⟩⟩
  · exact R.hb p hAm hBm hx hpx hbx hy hpy hay'
  · exact (R.not_after_before hBm hai hbj hij.le).elim
  · exact (genK22C_rankSeg_noConflict_full cfg clearCfg h hr L rank h256 h8 hb hb htx htx'
      (.inr hne) cw cw' hth hth' hcta hcta' hctx hctx' ha ha' f f' hf hf' hs hs' hsc hsc'
      cw.agent cw'.agent hax hay hwr).elim

/-! ## 9. The run invariant is satisfiable with an arrival -/

/-- The 256 threads `0 … 255` of group 0 of CTA `c`. -/
def k22Members (c : Cta) : List Agent := (List.range 256).map fun t => .thread c 0 t

/-- UNSIGNED. **Non-vacuity of `K22RankRound`** (weak: no return, so `ret` holds vacuously, and
warp field 0; §11 and §14 give witnesses with returns and the generated warp field `t / 32`). On
any launch, once its roster is `k22Members c`
and its initial counts are zero, the history of one arrival of thread 0 satisfies the run invariant,
and that arrival is a round-0 witness (`ArriveAt`). -/
theorem k22RankRound_nonvacuous {P : Type} (l : Launch P) (c : Cta) :
    K22RankRound { l with roster := fun _ => some (k22Members c), abstractInitial := fun _ => 0 }
        [.issued (.thread c 0 0) ⟨.thread c 0 0, SyncCut.half c 256 0, .noValue⟩] c
        (k22Members c) ∧
      ArriveAt [.issued (.thread c 0 0) ⟨.thread c 0 0, SyncCut.half c 256 0, .noValue⟩] c
        (.thread c 0 0) 0 0 := by
  have hmem : ∀ a ∈ k22Members c, ∃ t, a = .thread c 0 t := by
    intro a ha
    obtain ⟨t, -, rfl⟩ := List.mem_map.1 ha
    exact ⟨t, rfl⟩
  refine ⟨⟨rfl, by simp [k22Members], List.Nodup.map (fun a b e => by injection e)
      List.nodup_range, by simp [Launch.initialCount, SyncCut.phaseObject], ?_, ?_, ?_⟩, ?_⟩
  · intro x hx ae hae bump hb _
    simp only [List.mem_singleton] at hx
    subst hx
    simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
    subst hae
    exact ⟨by simp [k22Members], by simp [SyncCut.half]⟩
  · intro j b m hj
    rw [Cursor.half_odd] at hj
    cases j with
    | zero => simp [Occurrence.event?, SyncCut.half] at hj
    | succ j => simp at hj
  · intro p a b ha hb
    obtain ⟨t, rfl⟩ := hmem a ha
    obtain ⟨u, rfl⟩ := hmem b hb
    simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, Agent.cta?]
  · exact ⟨_, rfl, rfl, by simp [Occurrence.event?, SyncCut.half],
      by simp [phaseArrivals, Occurrence.event?, SyncCut.half, Event.bump?]⟩

/-! ## 10. The rank-CTA run invariant on runs (round 3, step 1) -/

/-- The block phase object of CTA `c` (`T.sync_threads()` with 256 threads). -/
abbrev k22Phase (c : Cta) : Counter := SyncCut.phaseObject c 256

/-- Event `e` is a block-barrier event of CTA `c`: a write of its phase object or a wait on it. -/
def IsPhaseEv (c : Cta) : Event → Bool
  | .wait o _ _ _ => decide (o = k22Phase c)
  | e => decide (e.bump?.map Bump.counter = some (k22Phase c))

/-- The block-barrier events of CTA `c` that `A` issued in `tr`: the barrier phase of the F5 cut. -/
def phaseCount (tr : Trace) (c : Cta) (A : Agent) : Nat :=
  tr.countP fun x => decide (x.1 = A) && IsPhaseEv c x.2

/-- UNSIGNED. **The per-thread program-order premise of the block barrier.** On the trace `tr`,
every block-barrier event of CTA `c` is issued by a member, and a member's event after `k` earlier
block-barrier events of its own is `SyncCut.half c 256 k`. This is what `Cursor.syncThreads_round`
says one thread at a time (the F5 cut issues event `k` at barrier phase `k`; the phase is 0 at the
start and grows by one per event), stated on the trace so that a run invariant of the head run of
writer 1 can discharge it. -/
def K22PhaseProgram (tr : Trace) (c : Cta) (members : List Agent) : Prop :=
  ∀ pre x post, tr = pre ++ x :: post → IsPhaseEv c x.2 = Bool.true →
    x.1 ∈ members ∧ x.2 = SyncCut.half c 256 (phaseCount pre c x.1)

/-- Every wait on the block phase object of CTA `c` in `tr` held on the count before it. -/
def K22WaitsHeld (init : Counter → Nat) (tr : Trace) (c : Cta) : Prop :=
  ∀ pre x post, tr = pre ++ x :: post → ∀ cmp n m, x.2 = .wait (k22Phase c) cmp n m →
    cmp.holds (Counter.value init pre (k22Phase c)) n

/-- The premise checked entry by entry, each against the entries before it. -/
theorem K22PhaseProgram.of_entries {tr : Trace} {c : Cta} {members : List Agent}
    (each : ∀ i (hi : i < tr.length), IsPhaseEv c tr[i].2 = Bool.true →
      tr[i].1 ∈ members ∧ tr[i].2 = SyncCut.half c 256 (phaseCount (tr.take i) c tr[i].1)) :
    K22PhaseProgram tr c members := by
  intro pre x post e
  subst e
  have lt : pre.length < (pre ++ x :: post).length := by simp
  have hx : (pre ++ x :: post)[pre.length] = x := by simp
  have ht : (pre ++ x :: post).take pre.length = pre := by simp
  simpa only [hx, ht] using each pre.length lt

/-- **Enabled waits.** On every run of a launch, every wait on a block phase object held. -/
theorem k22WaitsHeld_of_run {P : Type} {l : Launch P} {σ : DistState} {sched : Schedule}
    {f : Config P} (run : Run l (l.initial σ) sched f) (c : Cta) :
    K22WaitsHeld l.initialCount f.trace c := by
  intro pre x post e cmp n m hw
  obtain ⟨a, ev⟩ := x
  simp only at hw
  subst hw
  exact Run.waits_held run e (by intro p h; simp [SyncCut.phaseObject] at h)

theorem isPhaseEv_half (c : Cta) (k : Nat) : IsPhaseEv c (SyncCut.half c 256 k) = Bool.true := by
  unfold SyncCut.half; split <;> simp [IsPhaseEv, Event.bump?]

theorem isPhaseEv_of_bump {c : Cta} {e : Event} {b : Bump} (hb : e.bump? = some b)
    (hc : b.counter = k22Phase c) : IsPhaseEv c e = Bool.true := by
  cases e <;> simp_all [IsPhaseEv, Event.bump?]

theorem half_bump_counter (c : Cta) (k : Nat) :
    (SyncCut.half c 256 k).bump?.map Bump.counter =
      if k % 2 = 0 then some (k22Phase c) else none := by
  by_cases hk : k % 2 = 0 <;> simp [SyncCut.half, hk, Event.bump?]

/-- Under the premise, every write of the phase object in `tr` is a member's arrival half. -/
theorem K22PhaseProgram.bump {tr : Trace} {c : Cta} {members : List Agent}
    (hp : K22PhaseProgram tr c members) {x : Agent × Event} (hx : x ∈ tr) {b : Bump}
    (hb : x.2.bump? = some b) (hc : b.counter = k22Phase c) :
    x.1 ∈ members ∧ x.2 = .bump ⟨k22Phase c, .add, 1, .atomic .cta .release⟩ := by
  obtain ⟨pre, post, e⟩ := List.append_of_mem hx
  obtain ⟨hm, hh⟩ := hp pre x post e (isPhaseEv_of_bump hb hc)
  refine ⟨hm, ?_⟩
  rw [hh] at hb ⊢
  unfold SyncCut.half at hb ⊢
  split
  · rfl
  · rename_i hk; simp [hk, Event.bump?] at hb

theorem K22PhaseProgram.prefix {tr pre rest : Trace} {c : Cta} {members : List Agent}
    (hp : K22PhaseProgram tr c members) (e : tr = pre ++ rest) : K22PhaseProgram pre c members := by
  intro p x q e' hx
  exact hp p x (q ++ rest) (by simp [e, e']) hx

private theorem countP_snoc' (tr : Trace) (x : Agent × Event) (q : Agent × Event → Bool) :
    (tr ++ [x]).countP q = tr.countP q + if q x then 1 else 0 := by
  simp [List.countP_append]

private theorem k22_arrivals_snoc (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c = Trace.arrivals tr who c +
      if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals, List.countP_append]

theorem phaseCount_snoc (tr : Trace) (x : Agent × Event) (c : Cta) (A : Agent) :
    phaseCount (tr ++ [x]) c A = phaseCount tr c A +
      if (decide (x.1 = A) && IsPhaseEv c x.2) then 1 else 0 :=
  countP_snoc' tr x _

/-- **Arrival counts from the barrier phase.** Under the premise, a member's arrivals on the phase
object in a prefix are half its barrier phase, rounded up. -/
theorem K22PhaseProgram.arrivals {tr : Trace} {c : Cta} {members : List Agent}
    (hp : K22PhaseProgram tr c members) (A : Agent) :
    Trace.arrivals tr A (k22Phase c) = (phaseCount tr c A + 1) / 2 := by
  induction tr using List.reverseRecOn with
  | nil => simp [Trace.arrivals, phaseCount]
  | append_singleton tr x ih =>
    have ih' := ih (hp.prefix rfl)
    rw [k22_arrivals_snoc, phaseCount_snoc, ih']
    by_cases hA : x.1 = A
    · by_cases hph : IsPhaseEv c x.2 = Bool.true
      · obtain ⟨-, hh⟩ := hp tr x [] rfl hph
        rw [hA] at hh
        rw [hh, half_bump_counter, isPhaseEv_half]
        generalize phaseCount tr c A = k
        by_cases hk : k % 2 = 0 <;> simp [hA, hk] <;> omega
      · have hn : x.2.bump?.map Bump.counter ≠ some (k22Phase c) := by
          intro h
          obtain ⟨b, hb, hc⟩ := Option.map_eq_some_iff.1 h
          exact hph (isPhaseEv_of_bump hb hc)
        simp [hA, hph, hn]
    · simp [hA]

/-- A member's block-barrier event after `k` earlier ones of its own. -/
theorem phaseCount_nth {tr : Trace} {c : Cta} {A : Agent} {k : Nat}
    (more : k < phaseCount tr c A) :
    ∃ p1 x p2, tr = p1 ++ x :: p2 ∧ x.1 = A ∧ IsPhaseEv c x.2 = Bool.true ∧
      phaseCount p1 c A = k := by
  induction tr using List.reverseRecOn with
  | nil => simp [phaseCount] at more
  | append_singleton tr x ih =>
    rw [phaseCount_snoc] at more
    by_cases lt : k < phaseCount tr c A
    · obtain ⟨p1, y, p2, rfl, h⟩ := ih lt
      exact ⟨p1, y, p2 ++ [x], by simp, h⟩
    · split at more
      · rename_i hx
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hx
        exact ⟨tr, x, [], by simp, hx.1, hx.2, by omega⟩
      · omega

private theorem k22_sum_indicator {members : List Agent} (nodup : members.Nodup) {a : Agent}
    (mem : a ∈ members) : (members.map fun z => if a = z then 1 else 0).sum = 1 := by
  induction members with
  | nil => cases mem
  | cons z zs ih =>
    rw [List.nodup_cons] at nodup
    simp only [List.map_cons, List.sum_cons]
    by_cases az : a = z
    · subst az
      have : (zs.map fun z => if a = z then 1 else 0).sum = 0 := by
        rw [List.sum_eq_zero_iff]; intro k hk
        obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hk
        rw [if_neg (fun e => nodup.1 (by rw [e]; exact hz))]
      simp [this]
    · rw [if_neg az, ih nodup.2 ((List.mem_cons.1 mem).resolve_left az)]

/-- On a trace in which every write of `c` is an `add 1` by a member, the count of `c` is its
initial count plus the members' arrivals (a copy of a private lemma of `Dist/Roster.lean`). -/
private theorem k22_value_eq_sum {init : Counter → Nat} {c : Counter} {members : List Agent}
    (nodup : members.Nodup) {tr : Trace}
    (adds : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = c →
      x.1 ∈ members ∧ b.op = .add ∧ b.amount = 1) :
    Counter.value init tr c = init c + (members.map fun z => Trace.arrivals tr z c).sum := by
  induction tr using List.reverseRecOn with
  | nil => simp [Counter.value, Trace.arrivals]
  | append_singleton tr x ih =>
    have ih' := ih (fun y hy => adds y (by simp [hy]))
    have hv : Counter.value init (tr ++ [x]) c =
        match x.2.bump? with
        | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
          else Counter.value init tr c
        | none => Counter.value init tr c := by
      unfold Counter.value; rw [List.foldl_append]; rfl
    rw [hv]
    simp only [k22_arrivals_snoc, List.sum_map_add]
    cases hb : x.2.bump? with
    | none => simp [ih']
    | some b =>
      by_cases hc : b.counter = c
      · obtain ⟨mem, op, amount⟩ := adds x (by simp) b hb hc
        simp only [hc, if_true, Option.map_some, and_true, op, amount, SignalOp.apply]
        rw [k22_sum_indicator nodup mem, ih']
        exact Nat.add_assoc _ _ _
      · simp [hc, ih']

private theorem k22_sum_le {members : List Agent} {f : Agent → Nat} {k : Nat}
    (le : ∀ z ∈ members, f z ≤ k) : (members.map f).sum ≤ k * members.length := by
  induction members with
  | nil => simp
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have := ih (fun u hu => le u (.tail _ hu)); have := le z (.head _); omega

private theorem k22_sum_lt {members : List Agent} {f : Agent → Nat} {k : Nat} {y : Agent}
    (le : ∀ z ∈ members, f z ≤ k) (mem : y ∈ members) (lt : f y < k) :
    (members.map f).sum < k * members.length := by
  induction members with
  | nil => cases mem
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have hz := le z (.head _)
    have rest := k22_sum_le (fun u hu => le u (List.mem_cons_of_mem z hu))
    rcases List.mem_cons.1 mem with rfl | hy
    · omega
    · have := ih (fun u hu => le u (.tail _ hu)) hy; omega

/-- UNSIGNED. **The counting argument on the enabled waits.** Under the per-thread premise, with
256 distinct members, initial count 0 and every block-phase wait held: when any thread issues a
round-`m` return, every member has made at least `m + 1` arrivals. A member that ran ahead passed
its own round-`m` return earlier, and there (by induction) nobody was behind. -/
theorem K22PhaseProgram.no_lag {init : Counter → Nat} {tr : Trace} {c : Cta}
    {members : List Agent} (hp : K22PhaseProgram tr c members) (hw : K22WaitsHeld init tr c)
    (hlen : members.length = 256) (hnd : members.Nodup) (hinit : init (k22Phase c) = 0) :
    ∀ pre x post (m : Nat), tr = pre ++ x :: post → x.2 = SyncCut.half c 256 (2 * m + 1) →
      ∀ y ∈ members, m + 1 ≤ Trace.arrivals pre y (k22Phase c) := by
  intro pre
  induction h : pre.length using Nat.strong_induction_on generalizing pre with
  | _ len ih =>
  intro x post m e hx y hy
  have held := hw pre x post e .ge _ _ (by rw [hx, Cursor.half_odd])
  have adds : ∀ z ∈ pre, ∀ b, z.2.bump? = some b → b.counter = k22Phase c →
      z.1 ∈ members ∧ b.op = .add ∧ b.amount = 1 := by
    intro z hz b hb hc
    obtain ⟨hm, hh⟩ := hp.bump (by rw [e]; exact List.mem_append_left _ hz) hb hc
    rw [hh] at hb; cases hb
    exact ⟨hm, rfl, rfl⟩
  simp only [Cmp.holds] at held
  rw [k22_value_eq_sum hnd adds, hinit, Nat.zero_add] at held
  by_contra lag
  have lt : Trace.arrivals pre y (k22Phase c) < m + 1 := Nat.lt_of_not_le lag
  obtain ⟨z, hz, ahead⟩ : ∃ z ∈ members, m + 1 < Trace.arrivals pre z (k22Phase c) := by
    by_contra none
    simp only [not_exists, not_and, Nat.not_lt] at none
    have := k22_sum_lt none hy lt
    rw [hlen] at this
    omega
  have hpre := hp.prefix (rest := x :: post) e
  rw [hpre.arrivals] at ahead
  obtain ⟨p1, x', p2, e1, hx1, hph, hcount⟩ :=
    phaseCount_nth (tr := pre) (c := c) (A := z) (k := 2 * m + 1) (by omega)
  have e' : tr = p1 ++ x' :: (p2 ++ x :: post) := by simp [e, e1]
  obtain ⟨-, hh⟩ := hp p1 x' _ e' hph
  rw [hx1, hcount] at hh
  have shorter : p1.length < len := by
    rw [← h, e1]; simp only [List.length_append, List.length_cons]; omega
  have caught := ih p1.length shorter p1 rfl x' _ m e' hh y hy
  have mono : Trace.arrivals p1 y (k22Phase c) ≤ Trace.arrivals pre y (k22Phase c) :=
    (List.IsPrefix.sublist ⟨x' :: p2, e1.symm⟩).countP_le
  omega

/-- Under `only`, the arrivals as `RoundEdge` counts them are the arrivals as the roster
discipline counts them. -/
theorem phaseArrivals_eq_arrivals {h : History} {c : Cta} {members : List Agent}
    (hp : K22PhaseProgram (h.filterMap Occurrence.event?) c members) (n : Nat) (who : Agent) :
    phaseArrivals h c n who =
      Trace.arrivals ((h.take n).filterMap Occurrence.event?) who (k22Phase c) := by
  unfold phaseArrivals Trace.arrivals
  apply List.countP_congr
  intro ae hae
  have hmem : ae ∈ h.filterMap Occurrence.event? := by
    obtain ⟨x, hx, he⟩ := List.mem_filterMap.1 hae
    exact List.mem_filterMap.2 ⟨x, List.mem_of_mem_take hx, he⟩
  simp only [decide_eq_true_eq]
  constructor
  · rintro ⟨h1, h2⟩; exact ⟨h1, by rw [h2]; rfl⟩
  · rintro ⟨h1, h2⟩
    obtain ⟨b, hb, hc⟩ := Option.map_eq_some_iff.1 h2
    obtain ⟨-, hh⟩ := hp.bump hmem hb hc
    exact ⟨h1, by rw [hh]; rfl⟩

/-- The trace of a history splits at a position with an event. -/
theorem filterMap_split {h : History} {j : Nat} {ae : Agent × Event}
    (hj : (h[j]? >>= Occurrence.event?) = some ae) :
    h.filterMap Occurrence.event? = (h.take j).filterMap Occurrence.event? ++ ae ::
      (h.drop (j + 1)).filterMap Occurrence.event? := by
  cases hx : h[j]? with
  | none => rw [hx] at hj; cases hj
  | some x =>
    rw [hx] at hj
    obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hx
    have hj' : h[j].event? = some ae := hj
    conv_lhs => rw [← List.take_append_drop j h, ← List.getElem_cons_drop hlt]
    rw [List.filterMap_append, List.filterMap_cons_some hj']

/-- UNSIGNED. **`K22RankRound` from the per-thread premise and the enabled waits.** On a history
whose trace satisfies the per-thread premise `K22PhaseProgram` and whose block-phase waits held,
the run invariant holds once the launch's roster of the phase object has 256 distinct threads of
CTA `c` and its initial count is 0 (the environment premises). `only` comes from the premise,
`ret` from the counting argument `K22PhaseProgram.no_lag`, `pairs` from the threads' CTA scope. -/
theorem k22RankRound_of_trace {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (hros : l.roster (k22Phase c) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t) (hinit : l.initialCount (k22Phase c) = 0)
    (hp : K22PhaseProgram (h.filterMap Occurrence.event?) c members)
    (hw : K22WaitsHeld l.initialCount (h.filterMap Occurrence.event?) c) :
    K22RankRound l h c members := by
  refine ⟨hros, hlen, hnd, hinit, ?_, ?_, ?_⟩
  · intro x hx ae hae b hb hc
    exact hp.bump (List.mem_filterMap.2 ⟨x, hx, hae⟩) hb hc
  · intro j b m hj who hwho
    rw [phaseArrivals_eq_arrivals hp]
    exact hp.no_lag hw hlen hnd hinit _ _ _ m (filterMap_split hj) rfl who hwho
  · intro p a b ha hb
    obtain ⟨g, t, rfl⟩ := hthr a ha
    obtain ⟨g', t', rfl⟩ := hthr b hb
    simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, Agent.cta?]

/-- UNSIGNED. **`K22RankRound` on every run.** On every run of any launch whose roster of CTA `c`'s
block phase object has 256 distinct threads of `c` and whose initial count is 0, the run invariant
holds on the final history, given the per-thread premise `K22PhaseProgram` on its trace. -/
theorem k22RankRound_of_run {P : Type} {l : Launch P} {σ : DistState} {sched : Schedule}
    {f : Config P} (run : Run l (l.initial σ) sched f) {c : Cta} {members : List Agent}
    (hros : l.roster (k22Phase c) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    (hinit : l.initialCount (k22Phase c) = 0) (hp : K22PhaseProgram f.trace c members) :
    K22RankRound l f.history c members :=
  k22RankRound_of_trace hros hlen hnd hthr hinit hp (k22WaitsHeld_of_run run c)

/-- UNSIGNED. **`K22RankRound` on the runs of the generated launch.** `genLaunchC` copies the
environment's roster and initial counts (`Scale.threadLaunch`), so on every run of it the run
invariant of rank CTA `c` holds under the environment premises and the per-thread premise. -/
theorem genK22C_rankRound_of_run (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent}
    (hros : env.roster (k22Phase c) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    (hinit : env.initialCount (k22Phase c) = 0) (hp : K22PhaseProgram f.trace c members) :
    K22RankRound (genLaunchC env σ threads vals cfg clearCfg) f.history c members :=
  k22RankRound_of_run run hros hlen hnd hthr hinit hp

/-- UNSIGNED. **The round of an arrival from the barrier phase.** Under the premise, a block-barrier
event of thread `A` at position `a` whose barrier phase (its earlier block-barrier events) is `2 m`
is its round-`m` arrival (`ArriveAt`). -/
theorem K22PhaseProgram.arriveAt {h : History} {c : Cta} {members : List Agent}
    (hp : K22PhaseProgram (h.filterMap Occurrence.event?) c members) {A : Agent} {a m : Nat}
    {x : Occurrence} (hx : h[a]? = some x) (hpx : x.program? = some A) {e : Event}
    (he : x.event? = some (A, e)) (hph : IsPhaseEv c e = Bool.true)
    (hk : phaseCount ((h.take a).filterMap Occurrence.event?) c A = 2 * m) :
    ArriveAt h c A m a := by
  have hj : (h[a]? >>= Occurrence.event?) = some (A, e) := by rw [hx]; exact he
  have hs := filterMap_split hj
  obtain ⟨-, hh⟩ := hp _ _ _ hs hph
  simp only at hh
  rw [hk] at hh
  subst hh
  refine ⟨x, hx, hpx, he, ?_⟩
  rw [phaseArrivals_eq_arrivals hp, List.take_add_one, hx]
  simp only [Option.toList_some, List.filterMap_append, List.filterMap_cons, he,
    List.filterMap_nil]
  rw [k22_arrivals_snoc, (hp.prefix hs).arrivals, hk, Cursor.half_even]
  simp [Event.bump?]
  omega

/-- UNSIGNED. **The round of a return from the barrier phase.** Under the premise, a block-barrier
event of thread `A` at position `w` whose barrier phase is `2 m + 1` is its round-`m` return. -/
theorem K22PhaseProgram.returnAt {h : History} {c : Cta} {members : List Agent}
    (hp : K22PhaseProgram (h.filterMap Occurrence.event?) c members) {A : Agent} {w m : Nat}
    {x : Occurrence} (hx : h[w]? = some x) (hpx : x.program? = some A) {e : Event}
    (he : x.event? = some (A, e)) (hph : IsPhaseEv c e = Bool.true)
    (hk : phaseCount ((h.take w).filterMap Occurrence.event?) c A = 2 * m + 1) :
    ReturnAt h c A m w := by
  have hj : (h[w]? >>= Occurrence.event?) = some (A, e) := by rw [hx]; exact he
  obtain ⟨-, hh⟩ := hp _ _ _ (filterMap_split hj) hph
  simp only at hh
  rw [hk] at hh
  subst hh
  exact ⟨x, hx, hpx, he⟩

/-- UNSIGNED. **The round edge on the runs of the generated launch, with every clause derived.**
`syncCut_roundEdge` (§5) takes nine of `RoundEdge`'s clauses as hypotheses (it restates them for
the block phase object). Here none is a hypothesis beyond the environment premises and the
per-thread premise: on every run of `genLaunchC`, a member's block-barrier event at barrier phase
`2 m` and a member's at barrier phase `2 m + 1` form a `RoundEdge`; the roster, initial count,
`only`, both counting clauses and the pairing come from `genK22C_rankRound_of_run`. -/
theorem genK22C_roundEdge_of_run (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent}
    (hros : env.roster (k22Phase c) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    (hinit : env.initialCount (k22Phase c) = 0) (hp : K22PhaseProgram f.trace c members)
    {A B : Agent} (hAm : A ∈ members) (hBm : B ∈ members) {a w m : Nat} {x y : Occurrence}
    {e e' : Event} (hx : f.history[a]? = some x) (hpx : x.program? = some A)
    (he : x.event? = some (A, e)) (hph : IsPhaseEv c e = Bool.true)
    (hk : phaseCount ((f.history.take a).filterMap Occurrence.event?) c A = 2 * m)
    (hy : f.history[w]? = some y) (hpy : y.program? = some B)
    (he' : y.event? = some (B, e')) (hph' : IsPhaseEv c e' = Bool.true)
    (hk' : phaseCount ((f.history.take w).filterMap Occurrence.event?) c B = 2 * m + 1)
    (p : Addr) : RoundEdge (genLaunchC env σ threads vals cfg clearCfg) f.history p a w :=
  (genK22C_rankRound_of_run env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit hp).roundEdge p
    hAm hBm (K22PhaseProgram.arriveAt hp hx hpx he hph hk)
    (K22PhaseProgram.returnAt hp hy hpy he' hph' hk')

/-! ## 11. The run invariant on a full round of 256 threads (round 3, step 2) -/

/-- The 256 threads of CTA `c` with the warp field `t / 32` of the generated thread agents. -/
def k22GenMembers (c : Cta) : List Agent := (List.range 256).map fun t => .thread c (t / 32) t

/-- The events of `T.sync_threads()` event `k` of threads `0 … n - 1` of CTA `c` (warp `t / 32`). -/
def roundBlock (c : Cta) (k n : Nat) : Trace :=
  (List.range n).map fun t => (Agent.thread c (t / 32) t, SyncCut.half c 256 k)

/-- One full round of the 256 threads of CTA `c`: every thread arrives, then every thread returns. -/
def k22RoundTrace (c : Cta) : Trace := roundBlock c 0 256 ++ roundBlock c 1 256

/-- The history issuing that trace, one program occurrence per event. -/
def k22RoundHistory (c : Cta) : History :=
  (k22RoundTrace c).map fun ae => .issued ae.1 ⟨ae.1, ae.2, .noValue⟩

theorem k22RoundHistory_take (c : Cta) (n : Nat) :
    ((k22RoundHistory c).take n).filterMap Occurrence.event? = (k22RoundTrace c).take n := by
  simp [k22RoundHistory, ← List.map_take, List.filterMap_map, Occurrence.event?]

theorem k22RoundHistory_trace (c : Cta) :
    (k22RoundHistory c).filterMap Occurrence.event? = k22RoundTrace c := by
  have := k22RoundHistory_take c (k22RoundHistory c).length
  rwa [List.take_length, show (k22RoundHistory c).length = (k22RoundTrace c).length by
    simp [k22RoundHistory], List.take_length] at this

theorem phaseCount_append (A B : Trace) (c : Cta) (u : Agent) :
    phaseCount (A ++ B) c u = phaseCount A c u + phaseCount B c u := List.countP_append ..

theorem phaseCount_roundBlock (c : Cta) (k u : Nat) : ∀ n,
    phaseCount (roundBlock c k n) c (.thread c (u / 32) u) = if u < n then 1 else 0
  | 0 => by simp [roundBlock, phaseCount]
  | n + 1 => by
    rw [roundBlock, List.range_succ, List.map_append, List.map_singleton, phaseCount_snoc,
      ← roundBlock, phaseCount_roundBlock c k u n, isPhaseEv_half]
    by_cases h1 : u < n
    · have : n ≠ u := by omega
      simp [h1, this, show u < n + 1 by omega]
    · by_cases h2 : u = n
      · subst h2; simp
      · simp [h1, Ne.symm h2, show ¬ u < n + 1 by omega]

theorem roundBlock_take (c : Cta) (k n t : Nat) :
    (roundBlock c k n).take t = roundBlock c k (min t n) := by
  simp [roundBlock, ← List.map_take, List.take_range]

private theorem k22_splits_snoc {Q : Trace → Agent × Event → Prop} {tr : Trace}
    {x : Agent × Event} (h : ∀ pre y post, tr = pre ++ y :: post → Q pre y) (hx : Q tr x) :
    ∀ pre y post, tr ++ [x] = pre ++ y :: post → Q pre y := by
  intro pre y post e
  rcases List.eq_nil_or_concat post with rfl | ⟨post', w, rfl⟩
  · obtain ⟨e1, e2⟩ := List.append_inj' e rfl
    simp only [List.cons.injEq, and_true] at e2
    subst e1; subst e2; exact hx
  · have e' : tr ++ [x] = (pre ++ y :: post') ++ [w] := by simpa using e
    exact h pre y post' (List.append_inj' e' rfl).1

theorem K22PhaseProgram.append_block {A : Trace} {c : Cta} {k : Nat}
    (hA : K22PhaseProgram A c (k22GenMembers c))
    (hk : ∀ u < 256, phaseCount A c (.thread c (u / 32) u) = k) :
    ∀ n ≤ 256, K22PhaseProgram (A ++ roundBlock c k n) c (k22GenMembers c)
  | 0, _ => by simpa [roundBlock] using hA
  | n + 1, hn => by
    have ih := K22PhaseProgram.append_block hA hk n (by omega)
    rw [roundBlock, List.range_succ, List.map_append, List.map_singleton, ← List.append_assoc,
      ← roundBlock]
    refine k22_splits_snoc ih fun _ => ⟨?_, ?_⟩
    · simp only [k22GenMembers, List.mem_map, List.mem_range, Agent.thread.injEq]
      exact ⟨n, by omega, by simp⟩
    · simp only
      rw [phaseCount_append, hk n (by omega), phaseCount_roundBlock]
      simp

/-- `Counter.value` after a block. -/
theorem value_roundBlock (init : Counter → Nat) (A : Trace) (c : Cta) (k : Nat) : ∀ n,
    Counter.value init (A ++ roundBlock c k n) (k22Phase c) =
      Counter.value init A (k22Phase c) + if k % 2 = 0 then n else 0
  | 0 => by simp [roundBlock]
  | n + 1 => by
    rw [roundBlock, List.range_succ, List.map_append, List.map_singleton, ← List.append_assoc,
      ← roundBlock]
    have hv : ∀ (tr : Trace) (x : Agent × Event), Counter.value init (tr ++ [x]) (k22Phase c) =
        match x.2.bump? with
        | some b => if b.counter = k22Phase c then
            b.op.apply (Counter.value init tr (k22Phase c)) b.amount
          else Counter.value init tr (k22Phase c)
        | none => Counter.value init tr (k22Phase c) := by
      intro tr x; unfold Counter.value; rw [List.foldl_append]; rfl
    rw [hv, value_roundBlock init A c k n]
    by_cases hk : k % 2 = 0 <;> simp [SyncCut.half, hk, Event.bump?, SignalOp.apply]
    all_goals rfl

theorem K22WaitsHeld.append_block {init : Counter → Nat} {A : Trace} {c : Cta} {k : Nat}
    (hA : K22WaitsHeld init A c)
    (hk : k % 2 = 1 → (k / 2 + 1) * 256 ≤ Counter.value init A (k22Phase c)) :
    ∀ n, K22WaitsHeld init (A ++ roundBlock c k n) c
  | 0 => by simpa [roundBlock] using hA
  | n + 1 => by
    have ih := K22WaitsHeld.append_block hA hk n
    rw [roundBlock, List.range_succ, List.map_append, List.map_singleton, ← List.append_assoc,
      ← roundBlock]
    refine k22_splits_snoc ih fun cmp n' m hw => ?_
    rw [value_roundBlock]
    simp only at hw
    unfold SyncCut.half at hw
    split at hw
    · cases hw
    · rename_i hodd
      simp only [Event.wait.injEq] at hw
      obtain ⟨-, rfl, rfl, -⟩ := hw
      simp only [Cmp.holds, hodd, if_false, Nat.add_zero]
      exact hk (by omega)

/-- Launch `l` with the roster `k22GenMembers c` for every counter and zero initial counts. -/
def k22RoundLaunch {P : Type} (l : Launch P) (c : Cta) : Launch P :=
  { l with roster := fun _ => some (k22GenMembers c), abstractInitial := fun _ => 0 }

/-- UNSIGNED. **Non-vacuity of `K22RankRound` on a full round.** On any launch with the roster
`k22GenMembers c` and zero initial counts, the history of one full round of all 256 threads (every
thread arrives, then every thread returns) satisfies the per-thread premise `K22PhaseProgram` and
the enabled-wait condition, hence (`k22RankRound_of_trace`) the run invariant; every thread's
arrival is its round-0 arrival, every thread's return its round-0 return, and every arrival with
every return forms a `RoundEdge`. -/
theorem k22RankRound_fullRound {P : Type} (l : Launch P) (c : Cta) :
    K22PhaseProgram (k22RoundTrace c) c (k22GenMembers c) ∧
      K22WaitsHeld (k22RoundLaunch l c).initialCount (k22RoundTrace c) c ∧
      K22RankRound (k22RoundLaunch l c)
        (k22RoundHistory c) c (k22GenMembers c) ∧
      ∀ t < 256, ∀ t' < 256,
        ArriveAt (k22RoundHistory c) c (.thread c (t / 32) t) 0 t ∧
        ReturnAt (k22RoundHistory c) c (.thread c (t' / 32) t') 0 (256 + t') ∧
        ∀ p, RoundEdge (k22RoundLaunch l c) (k22RoundHistory c) p t (256 + t') := by
  have h0 : K22PhaseProgram ([] ++ roundBlock c 0 256) c (k22GenMembers c) :=
    K22PhaseProgram.append_block (fun pre x post e => by simp at e)
      (fun u _ => by simp [phaseCount]) 256 le_rfl
  have hp : K22PhaseProgram (k22RoundTrace c) c (k22GenMembers c) :=
    K22PhaseProgram.append_block (by simpa using h0)
      (fun u hu => by rw [phaseCount_roundBlock]; simp [hu]) 256 le_rfl
  have w0 : K22WaitsHeld (k22RoundLaunch l c).initialCount ([] ++ roundBlock c 0 256) c :=
    K22WaitsHeld.append_block (fun pre x post e => by simp at e) (by simp) 256
  have hv0 : 1 % 2 = 1 → (1 / 2 + 1) * 256 ≤
      Counter.value (k22RoundLaunch l c).initialCount (roundBlock c 0 256) (k22Phase c) := by
    intro _
    rw [← List.nil_append (roundBlock c 0 256), value_roundBlock]
    simp [Counter.value, k22RoundLaunch, Launch.initialCount, SyncCut.phaseObject]
  have hw : K22WaitsHeld (k22RoundLaunch l c).initialCount (k22RoundTrace c) c :=
    K22WaitsHeld.append_block (by simpa using w0) hv0 256
  have hmem : ∀ a ∈ k22GenMembers c, ∃ g t, a = .thread c g t := by
    intro a ha
    obtain ⟨t, -, rfl⟩ := List.mem_map.1 ha
    exact ⟨t / 32, t, rfl⟩
  have hp' : K22PhaseProgram ((k22RoundHistory c).filterMap Occurrence.event?) c (k22GenMembers c) := by
    rw [k22RoundHistory_trace]; exact hp
  have R : K22RankRound (k22RoundLaunch l c)
      (k22RoundHistory c) c (k22GenMembers c) :=
    k22RankRound_of_trace rfl (by simp [k22GenMembers])
      (List.Nodup.map (fun a b e => by injection e) List.nodup_range) hmem
      (by simp [k22RoundLaunch, Launch.initialCount, SyncCut.phaseObject])
      hp' (by rw [k22RoundHistory_trace]; exact hw)
  refine ⟨hp, hw, R, fun t ht t' ht' => ?_⟩
  have hA : ArriveAt (k22RoundHistory c) c (.thread c (t / 32) t) 0 t := by
    refine hp'.arriveAt (x := .issued (.thread c (t / 32) t) ⟨.thread c (t / 32) t, SyncCut.half c 256 0, .noValue⟩)
      ?_ rfl rfl (isPhaseEv_half c 0) ?_
    · simp [k22RoundHistory, k22RoundTrace, roundBlock, List.getElem?_append_left, ht]
    · rw [k22RoundHistory_take, k22RoundTrace, List.take_append_of_le_length (by simp [roundBlock]; omega),
        roundBlock_take, phaseCount_roundBlock]
      simp
  have hB : ReturnAt (k22RoundHistory c) c (.thread c (t' / 32) t') 0 (256 + t') := by
    refine hp'.returnAt (x := .issued (.thread c (t' / 32) t') ⟨.thread c (t' / 32) t', SyncCut.half c 256 1, .noValue⟩)
      ?_ rfl rfl (isPhaseEv_half c 1) ?_
    · simp [k22RoundHistory, k22RoundTrace, roundBlock, List.getElem?_append_right, ht']
    · rw [k22RoundHistory_take, k22RoundTrace, List.take_append, roundBlock_take, roundBlock_take,
        phaseCount_append, phaseCount_roundBlock, phaseCount_roundBlock]
      simp [roundBlock, ht']
  refine ⟨hA, hB, fun p => R.roundEdge p ?_ ?_ hA hB⟩
  · simp only [k22GenMembers, List.mem_map, List.mem_range, Agent.thread.injEq]
    exact ⟨t, ht, by simp⟩
  · simp only [k22GenMembers, List.mem_map, List.mem_range, Agent.thread.injEq]
    exact ⟨t', ht', by simp⟩

/-! ## 12. The reductions after the DL-85 barrier against the rank segment (round 3, step 3) -/

/-- UNSIGNED. **The DL-85 rank barrier orders the rank segment and the reductions after it.** With
the clear barrier, the DL-85 rank barrier is a rank-CTA thread's second barrier (phases 2 and 3,
`genK22C_rank_barrier_events`), so round 1 of the block phase object. Under `K22RankRound`, let
`x` at `i < j` and `y` at `j` be occurrences of members `cw`, `cw'` of rank CTA `layoutCta rank bx`,
one a rank-segment occurrence (`K22SegOcc`) before its thread's round-1 arrival and the other an
occurrence after its thread's round-1 return (any access of the reductions after the DL-85
barrier). Then `x` happens before `y` at every cell: the rank segment first is
`K22RankRound.hb` with `m = 1`; the other order cannot happen (`K22RankRound.not_after_before`).
The class of the reduction occurrence is a premise; it is not derived from the run here. -/
theorem genK22C_rankRound1_noRace (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) {P : Type} {l : Launch P} {hist : History}
    {members : List Agent} {bx : Nat} (R : K22RankRound l hist (Layout.layoutCta rank bx) members)
    {tx tx' : Nat} (cw cw' : Worker) (hAm : cw.agent ∈ members) (hBm : cw'.agent ∈ members)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : hist[i]? = some x)
    (hy : hist[j]? = some y) (hpx : x.program? = some cw.agent)
    (hpy : y.program? = some cw'.agent) (p : Addr)
    (hcls : (K22SegOcc cfg clearCfg L rank bx tx cw x ∧
        BeforeRound hist (Layout.layoutCta rank bx) cw.agent 1 i ∧
        AfterRound hist (Layout.layoutCta rank bx) cw'.agent 1 j) ∨
      (AfterRound hist (Layout.layoutCta rank bx) cw.agent 1 i ∧
        K22SegOcc cfg clearCfg L rank bx tx' cw' y ∧
        BeforeRound hist (Layout.layoutCta rank bx) cw'.agent 1 j)) :
    HB l hist p i j := by
  rcases hcls with ⟨-, hbx, hay⟩ | ⟨hai, -, hbj⟩
  · exact R.hb p hAm hBm hx hpx hbx hy hpy hay
  · exact (R.not_after_before hBm hai hbj hij.le).elim

/-! ## 13. The barrier events are not data races (round 3, step 4) -/

/-- UNSIGNED. **A block-barrier event accesses no cell.** Both halves of the generated
`T.sync_threads()` act on the block phase object, a phase counter and not a memory word, so their
`Event.accesses` are empty (the atomic release add and the atomic acquire wait are synchronization,
not memory accesses): an occurrence whose event is a half of the barrier is no access of any cell
in any kind and mode. -/
theorem syncCut_half_noAccess {x : Occurrence} {a : Agent} {c : Cta} {n k : Nat}
    (hx : x.event? = some (a, SyncCut.half c n k)) (p : Addr) (kind : AccessKind)
    (m : Dist.Mode) : ¬ x.access p kind m := by
  cases x with
  | segment => simp [Occurrence.event?] at hx
  | issued b e =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hx
    simp only [Occurrence.access, hx.2]
    unfold SyncCut.half
    split <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject]
  | delivered o t s =>
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hx
    obtain ⟨-, he⟩ := hx
    unfold SyncCut.half at he
    split at he <;> cases he

/-- UNSIGNED. **No data race involves a barrier event.** In every `DataRace` witness of every
launch and history, neither occurrence is a half of a generated `T.sync_threads()` barrier. -/
theorem dataRace_not_barrier {x y : Occurrence} {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : x.access p k m) (hay : y.access p k' m') :
    (∀ a c n r, x.event? ≠ some (a, SyncCut.half c n r)) ∧
      ∀ a c n r, y.event? ≠ some (a, SyncCut.half c n r) :=
  ⟨fun _ _ _ _ he => syncCut_half_noAccess he p k m hax,
    fun _ _ _ _ he => syncCut_half_noAccess he p k' m' hay⟩

/-! ## 14. A generated-agent witness whose clear-barrier wait fires (round 3, review follow-up)

Adapted from the delegated reviewer's witnesses W1, W1′, W2 and W3 (review comment 8059885938 on
#2915), names prefixed `k22`. Members are the 256 agents `.thread c (t / 32) t`, the warp field of
the generated thread agents. `k22w3`: on the 259-position history `k22wH3` (thread 1's pre-barrier
occurrence, the 256 arrivals, thread 0's round-0 return, thread 0's rank-segment occurrence from a
frame satisfying `K22SegInv`, the read premise and `Expr.Scoped`), `K22RankRound` holds with a
non-vacuous `ret`. `k22wH3_noRace`: class 1 of `genK22C_rankRound_noRace` fires on it, with only
the two access facts as hypotheses. `k22w_roundEdge`: `syncCut_roundEdge` with its clauses proved.
These are abstract histories, not runs of the generated launch (see §15). -/

/-- Witness W1 of the delegated review (comment 8059885938 on #2915): one rank, CTA bx = 0 (smBegin = 0), threads tx = 0 and tx = 1. -/

def k22wL : LayoutParams where
  numRanks := 2
  numTokens := 2
  numExperts := 0
  topK := 0
  threads := 256
  hThreads := by decide
  hExpertsPerSMLe := by decide
  hRanksPerSMLe := by decide
  topkIdx := fun _ j => j.elim0

example : k22wL.smBegin = 0 ∧ k22wL.rankBegin 0 = 0 ∧ k22wL.rankCount 0 = 2 := by decide

def k22wCtx : Context :=
  { mode := .tileScale, rounding := .triv, support := Ops.supportConservative,
    allocs := k22Allocs, cta := Layout.layoutCta 0 0,
    -- the default `n.toString` on these one-component names, in a form the kernel reduces
    storage := fun | .str .anonymous s => s | _ => "" }

def k22wC (tx : Nat) : Worker := ⟨k22wCtx, some (tx / 32, tx)⟩

def k22wScal (tx : Nat) (name : String) : Expr.Region :=
  ⟨⟨.local (Layout.layoutCta 0 0) tx, ⟨name⟩, 0⟩, [⟨1, 1⟩], .int, Bool.false⟩

def k22wMem : DistState where
  numRanks := 2
  cell p := if p.region = (⟨"rei"⟩ : VeriTile.Triton.RegionName) then VeriTile.Triton.MemCell.of .int (2 : Int) else VeriTile.Triton.MemCell.of .int (0 : Int)
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

def k22wTok : Expr.Region := ⟨⟨.global 0, "is_token_in_rank", 0⟩, Expr.denseAxes [2, 2], .bool, Bool.false⟩
def k22wSh : Expr.Region :=
  ⟨⟨.shared (Layout.layoutCta 0 0), "tokens_per_rank_per_thread", 0⟩, Expr.denseAxes [256, 8], .int, Bool.false⟩

set_option hygiene false in
macro "k22wlk" : tactic =>
  `(tactic| (simp only [k22wF]; (repeat rw [lookup_cons_ne (by decide)]); try simp [List.lookup, k22wL]))

def k22wF (tx : Nat) : Expr.Frame where
  memory := k22wMem
  names := [
    (`is_token_in_rank, .region k22wTok), (`tokens_per_rank_per_thread, .region k22wSh),
    (`tx, .integer tx), (`rank_begin_idx, .region (k22wScal tx "rbi")),
    (`rank_end_idx, .region (k22wScal tx "rei")), (`num_tokens, .integer 2), (`threads, .integer 256)]

open private lookupView read narrow from VeriTile.TileLang.DSL.Expr in
theorem k22wF_eval (tx : Nat) (n : Name) (s : String) (v : Int)
    (hl : (k22wF tx).names.lookup n = some (.region (k22wScal tx s)))
    (hv : k22wMem.cell ⟨.local (Layout.layoutCta 0 0) tx, ⟨s⟩, 0⟩ = VeriTile.Triton.MemCell.of .int v)
    (hr : Int.bmod v Int32.size = v) :
    Expr.eval (k22wF tx) (sc n) = .ok (.integer v) := by
  have hs : Expr.subscripts (k22wF tx) [.atIndex (.integer 0)] = .ok [.point 0] := by
    simp [Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  simp only [sc, Expr.eval, lookupView, hl, hs, select_cell0 (k22wScal tx s) rfl, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [k22wScal, k22wF, hv, hr, pure, Except.pure]
  rfl

theorem k22wNotW (tx : Nat) (s : String)
    (hs : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      (⟨s⟩ : VeriTile.Triton.RegionName) ≠ ⟨(k22wC tx).storage n⟩) :
    ∀ p ∈ regionSet (k22wScal tx s), p ∉ k22TokLoopW k22wL 0 0 tx (k22wC tx).storage := by
  rintro p ⟨hsp, hreg⟩ ((⟨-, n, hn, hr⟩ | ⟨t, -, col, -, rfl⟩) | ⟨col, -, rfl⟩)
  · exact hs n hn (hreg.symm.trans hr)
  · rw [k22φ_tok] at hsp; simp [k22wScal] at hsp
  · rw [k22φ_shRank, φSh_rank] at hsp; simp [k22wScal] at hsp

theorem k22wHs (tx : Nat) (s : String) (h : s = "rbi" ∨ s = "rei") :
    ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      (⟨s⟩ : VeriTile.Triton.RegionName) ≠ ⟨(k22wC tx).storage n⟩ := by
  intro n hn he
  have : s = k22wCtx.storage n := by cases he; rfl
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hn
  rcases h with rfl | rfl <;> rcases hn with rfl | rfl | rfl | rfl | rfl <;> revert this <;> decide

theorem k22wF_inv (tx : Nat) :
    K22SegInv k22wL 0 0 tx (k22TokLoopW k22wL 0 0 tx (k22wC tx).storage) (k22wF tx) := by
  refine ⟨⟨⟨⟨k22wTok, by k22wlk, rfl, rfl⟩, ⟨k22wSh, by k22wlk, rfl, rfl⟩, by k22wlk,
      ⟨k22wScal tx "rbi", by k22wlk, k22wNotW tx "rbi" (k22wHs tx _ (by simp)), ?_⟩,
      ⟨k22wScal tx "rei", by k22wlk, k22wNotW tx "rei" (k22wHs tx _ (by simp)), ?_⟩⟩, by simp [k22wF], by simp [k22wF], ?_,
      by k22wlk, by k22wlk⟩, ?_⟩
  · exact k22wF_eval tx _ "rbi" 0 (by k22wlk) (by simp [k22wMem]) (by decide)
  · exact k22wF_eval tx _ "rei" 2 (by k22wlk) (by simp [k22wMem]) (by decide)
  all_goals
    intro n hn r hr
    simp [k22TokNames, rankHeadScalars] at hn
    simp [k22wF] at hr
    rcases hn with rfl | rfl | rfl <;> simp_all

theorem k22wF_read (tx : Nat) : RegionsIn k22SegReadNames (k22Extra k22wL 0) (k22wF tx) := by
  intro n hn r hr p hp
  simp only [k22wF, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hr
  rcases hr with ⟨rfl, h⟩ | ⟨rfl, h⟩ | ⟨rfl, h⟩ | ⟨rfl, h⟩ | ⟨rfl, h⟩ | ⟨rfl, h⟩ | ⟨rfl, h⟩
  all_goals first
    | (cases h; exact .inl ⟨Layout.layoutCta 0 0, tx, hp.1⟩)
    | exact absurd hn (by simp [k22SegReadNames])

/-! Witness 2: `syncCut_roundEdge` with m = 0, 256 threads of one CTA, each arriving once,
then thread 0 returns. -/

def k22wCta : Cta := Layout.layoutCta 0 0
def k22wMembers : List Agent := (List.range 256).map fun t => .thread k22wCta (t / 32) t
def k22wBump : Event := .bump ⟨SyncCut.phaseObject k22wCta 256, .add, 1, .atomic .cta .release⟩
def k22wH : History :=
  k22wMembers.map (fun a => .issued a ⟨a, k22wBump, .noValue⟩) ++
    [.issued (.thread k22wCta 0 0) ⟨.thread k22wCta 0 0, SyncCut.half k22wCta 256 1, .noValue⟩]

def k22wl (env : Launch Unit) : Launch Unit :=
  { env with roster := fun _ => some k22wMembers, abstractInitial := fun _ => 0 }

theorem k22wH_take : k22wH.take 256 = k22wMembers.map (fun a => .issued a ⟨a, k22wBump, .noValue⟩) := by
  simp [k22wH, k22wMembers]

/-- For every environment launch, with the roster and initial count set, the arrival of thread 0
at position 0 and its return at position 256 form the round edge of `syncCut_roundEdge`. -/
theorem k22w_roundEdge (env : Launch Unit) (p : Addr) : RoundEdge (k22wl env) k22wH p 0 256 := by
  have ha : Agent.thread k22wCta 0 0 ∈ k22wMembers := List.mem_map.2 ⟨0, by simp, rfl⟩
  refine syncCut_roundEdge (c := k22wCta) (m := 0) (members := k22wMembers) rfl (by simp [k22wMembers])
    ((List.nodup_range).map fun x y h => by injection h) ha ha rfl (by decide)
    (by rfl) (by rfl) ?_ ?_ ?_
  · intro x hx ae hae bump _ _
    rw [k22wH_take, List.mem_map] at hx
    obtain ⟨a, ha, rfl⟩ := hx
    simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
    subst hae
    exact ⟨ha, rfl⟩
  · refine ⟨by decide, fun who hw => ?_⟩
    dsimp only
    rw [k22wH_take]
    refine List.countP_pos_iff.2 ⟨(who, k22wBump), ?_, by simp [k22wBump, Event.bump?]⟩
    exact List.mem_filterMap.2 ⟨_, List.mem_map.2 ⟨who, hw, rfl⟩, rfl⟩
  · exact ⟨rfl, rfl, ⟨by simp [Agent.cta?], rfl⟩, ⟨by simp [Agent.cta?], rfl⟩⟩

theorem k22wF_scoped (tx : Nat) : Expr.Scoped (k22wC tx).agent (k22wF tx).names := by
  intro n r hmem
  rw [ViewName.visible_iff_accessible]
  simp only [k22wF, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hmem
  rcases hmem with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ <;> cases h <;>
    simp [k22wTok, k22wSh, k22wScal, k22wC, k22wCtx, Worker.agent, Accessible, Agent.within, Agent.cta?]

/-- The rank segment occurrence of thread 0 from `wF 0`. -/
def k22kSeg0 : Occurrence :=
  .segment (k22wC 0).agent
    ((stmtsFx (k22wC 0) (rankSeg {} {})
      (Ops.threadLibraryAt (k22wC 0).mode (k22wC 0).support (k22wC 0).rounding k22Plan)).reads (k22wF 0))
    ((stmtsFx (k22wC 0) (rankSeg {} {})
      (Ops.threadLibraryAt (k22wC 0).mode (k22wC 0).support (k22wC 0).rounding k22Plan)).writes (k22wF 0))

/-- A pre-barrier occurrence of thread 1 at 0, the 256 arrivals at 1 … 256, thread 0's return at
257 and thread 0's rank segment at 258. -/
def k22wPre (q : Addr) : History :=
  .segment (k22wC 1).agent {q} {q} :: k22wMembers.map (fun a => .issued a ⟨a, k22wBump, .noValue⟩)
def k22wRet : Occurrence := .issued (.thread k22wCta 0 0) ⟨.thread k22wCta 0 0, SyncCut.half k22wCta 256 1, .noValue⟩
def k22wH3 (q : Addr) : History := k22wPre q ++ [k22wRet, k22kSeg0]

theorem k22wPre_len (q : Addr) : (k22wPre q).length = 257 := by simp [k22wPre, k22wMembers]

theorem k22wPre_noWait (q : Addr) : ∀ x ∈ k22wPre q, ∀ b m,
    x.event? ≠ some (b, SyncCut.half k22wCta 256 (2 * m + 1)) := by
  intro x hx b m he
  rw [Cursor.half_odd] at he
  simp only [k22wPre, List.mem_cons, List.mem_map] at hx
  rcases hx with rfl | ⟨a, -, rfl⟩
  · simp [Occurrence.event?] at he
  · simp [Occurrence.event?, k22wBump] at he

theorem k22w3 (env : Launch Unit) (q : Addr) : K22RankRound (k22wl env) (k22wH3 q) k22wCta k22wMembers := by
  refine ⟨rfl, by simp [k22wMembers], (List.nodup_range).map fun x y h => by injection h,
    by simp [k22wl, Launch.initialCount, SyncCut.phaseObject], ?_, ?_, ?_⟩
  · intro x hx ae hae bump hb _
    simp only [k22wH3, k22wPre, List.mem_append, List.mem_cons, List.mem_map, List.not_mem_nil,
      or_false] at hx
    rcases hx with (rfl | ⟨a, ha, rfl⟩) | rfl | rfl
    · simp [Occurrence.event?] at hae
    · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae
      exact ⟨ha, rfl⟩
    · simp only [k22wRet, Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
      subst hae
      simp [SyncCut.half, Event.bump?] at hb
    · simp [k22kSeg0, Occurrence.event?] at hae
  · intro j b m hj who hw
    cases hx : (k22wH3 q)[j]? with
    | none => simp [hx] at hj
    | some x =>
      rw [hx] at hj
      change x.event? = some (b, SyncCut.half k22wCta 256 (2 * m + 1)) at hj
      have hjx : 257 ≤ j := by
        refine Nat.le_of_not_lt fun hlt => ?_
        rw [k22wH3, List.getElem?_append_left (by rw [k22wPre_len]; exact hlt)] at hx
        exact k22wPre_noWait q x (List.mem_of_getElem? hx) b m hj
      have hm : m = 0 := by
        have hmem : x ∈ [k22wRet, k22kSeg0] := by
          rw [k22wH3, List.getElem?_append_right (by rw [k22wPre_len]; exact hjx)] at hx
          exact List.mem_of_getElem? hx
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
        rcases hmem with rfl | rfl
        · simp only [k22wRet, Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hj
          have h2 := hj.2
          rw [show (1 : Nat) = 2 * 0 + 1 from rfl, Cursor.half_odd, Cursor.half_odd] at h2
          simp only [Event.wait.injEq] at h2
          omega
        · simp [k22kSeg0, Occurrence.event?] at hj
      subst hm
      refine Nat.le_trans ?_ (phaseArrivals_mono _ _ _ hjx)
      have ht : (k22wH3 q).take 257 = k22wPre q := by
        rw [k22wH3, List.take_append_of_le_length (by rw [k22wPre_len]), ← k22wPre_len q, List.take_length]
      simp only [phaseArrivals, ht]
      refine List.countP_pos_iff.2 ⟨(who, k22wBump), ?_, by simp [k22wBump, Event.bump?]⟩
      exact List.mem_filterMap.2 ⟨_, List.mem_cons_of_mem _ (List.mem_map.2 ⟨who, hw, rfl⟩), rfl⟩
  · intro p a b ha hb
    obtain ⟨t, -, rfl⟩ := List.mem_map.1 ha
    obtain ⟨u, -, rfl⟩ := List.mem_map.1 hb
    simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, Agent.cta?]

/-- Class 1 of `genK22C_rankRound_noRace` on a history whose clear-barrier wait fires: thread 1's
pre-barrier occurrence at 0 happens before thread 0's rank segment at 258. Only the two access
facts stay hypotheses. -/
theorem k22wH3_noRace (env : Launch Unit) {p q : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment (k22wC 1).agent {q} {q}).access p k m) (hay : k22kSeg0.access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : HB (k22wl env) (k22wH3 q) p 0 258 := by
  have hA : (k22wC 1).agent ∈ k22wMembers := List.mem_map.2 ⟨1, by simp, rfl⟩
  have hB : (k22wC 0).agent ∈ k22wMembers := List.mem_map.2 ⟨0, by simp, rfl⟩
  exact genK22C_rankRound_noRace {} {} ⟨rfl⟩ rfl k22wL 0 rfl (by decide) (R := k22w3 env q) (bx := 0)
    (g := 0) (g' := 0) (by decide) (by decide) (by decide) (by decide) (k22wC 1) (k22wC 0) rfl rfl rfl rfl
    rfl rfl (thread_allocsScoped k22wCtx 0 1) (thread_allocsScoped k22wCtx 0 0) hA hB (by decide)
    rfl rfl rfl rfl hax hay hwr
    (.inl ⟨⟨2, by decide, _, rfl, rfl, by simp [Occurrence.event?, k22wBump, SyncCut.half, k22wC, k22wCtx,
        Worker.agent, k22wCta], rfl⟩,
      ⟨257, by decide, _, rfl, rfl, rfl⟩, ⟨k22wF 0, k22wF_inv 0, k22wF_read 0, k22wF_scoped 0, rfl⟩⟩)


/-! ## 15. Thread-local cells along every run (round 4, step 1)

Every step checks that its agent may make each access it records (`step.segment`'s `access`,
`FireGroup.cons`'s `access`, `step.deliver`'s `access`), and a cell of the local space
`.local c t` is accessible only to thread `t` of CTA `c` (`accessible_local_iff`). So on every
run, an occurrence that reads or writes a thread's local cell is owned by that thread
(`run_appended_accessible`, `genK22C_local_private`). When every segment changes only its writes
(`SegFrame`, which `genK22C_segFrame` proves for every program state of the generated launch), a
cell that no appended occurrence accesses keeps its value (`run_cell_frame`); together, a stretch of a run
in which thread `t` of CTA `c` owns no occurrence leaves every local cell of that thread as it was
(`run_local_frame`, `genK22C_local_frame`). -/

open private bumpMem deliverMemory from VeriTile.Dist.Exec

/-- Occurrence `o` accesses only cells that its owner may access. -/
def OccAccessible (symm : VeriTile.Triton.RegionName → Bool) (o : Occurrence) : Prop :=
  ∀ p k m, o.access p k m → AccessibleAt symm o.owner p

theorem occAccessible_segment {symm : VeriTile.Triton.RegionName → Bool} {a : Agent}
    {R W : Set Addr} (h : ∀ p, p ∈ R ∪ W → AccessibleAt symm a p) :
    OccAccessible symm (.segment a R W) := by
  intro p k m hp
  cases k <;> cases m <;> simp only [Occurrence.access] at hp
  · exact h p (.inl hp)
  · exact h p (.inr hp)

/-- A fired group appends exactly its emissions, each under the program that fires it. -/
theorem fireGroup_history_eq {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {xs : List Emission} {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s xs final vs) :
    final.history = s.history ++ xs.map (Occurrence.issued a) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => rw [ih]; simp

theorem fireGroup_appended_accessible {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {xs : List Emission} {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s xs final vs) :
    ∀ o ∈ xs.map (Occurrence.issued a), OccAccessible l.symm o := by
  induction g with
  | nil => simp
  | cons access _ _ _ _ ih =>
    intro o ho
    rcases List.mem_cons.1 ho with rfl | ho
    · intro p k m hp; exact access k p m hp
    · exact ih o ho

/-- **One step.** Every occurrence a step appends accesses only cells its owner may access. -/
theorem step_appended_accessible {P : Type} {l : Launch P} {s u : Config P} {c : Choice}
    (mv : step l s c u) :
    ∃ ext, u.history = s.history ++ ext ∧ ∀ o ∈ ext, OccAccessible l.symm o := by
  cases mv with
  | segment _ _ _ access _ =>
    refine ⟨_, rfl, fun o ho => ?_⟩
    obtain rfl := List.mem_singleton.1 ho
    exact occAccessible_segment fun p hp => (access p hp).1
  | fire _ _ events => exact ⟨_, fireGroup_history_eq events, fireGroup_appended_accessible events⟩
  | deliver _ _ _ _ _ access _ =>
    refine ⟨_, rfl, fun o ho => ?_⟩
    obtain rfl := List.mem_singleton.1 ho
    intro p k m hp; exact access k p m hp

/-- **Every run.** Every occurrence a run appends accesses only cells its owner may access. -/
theorem run_appended_accessible {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule}
    (r : Run l s cs u) :
    ∃ ext, u.history = s.history ++ ext ∧ ∀ o ∈ ext, OccAccessible l.symm o := by
  induction r with
  | nil => exact ⟨[], by simp, by simp⟩
  | cons first _ ih =>
    obtain ⟨e1, h1, a1⟩ := step_appended_accessible first
    obtain ⟨e2, h2, a2⟩ := ih
    refine ⟨e1 ++ e2, by rw [h2, h1, List.append_assoc], fun o ho => ?_⟩
    rcases List.mem_append.1 ho with ho | ho
    exacts [a1 o ho, a2 o ho]

/-- From the initial configuration, every occurrence of the history. -/
theorem run_history_accessible {P : Type} {l : Launch P} {σ : DistState} {sched : Schedule}
    {f : Config P} (run : Run l (l.initial σ) sched f) :
    ∀ o ∈ f.history, OccAccessible l.symm o := by
  obtain ⟨ext, he, ha⟩ := run_appended_accessible run
  intro o ho
  rw [he] at ho
  simp only [Launch.initial, List.nil_append] at ho
  exact ha o ho

/-- The cell `off` of a thread-lifetime allocation for thread `t` of CTA `c` is in `.local c t`. -/
theorem Allocation.addr_space_thread {a : Allocation} (hl : a.form.lifetime = .thread) (c : Cta)
    (t off : Nat) : (a.addr c t off).space = .local c t := by
  cases h : a.form <;> simp [AllocForm.lifetime, h] at hl <;>
    simp [Allocation.addr, AllocForm.space, h]

/-- UNSIGNED. **Thread-local cells are private on every run of the generated launch.** On every
run of `genLaunchC`, an occurrence that reads or writes cell `off` of a thread-lifetime allocation
of thread `t` of CTA `c` (the cell `Allocation.addr` gives it) is owned by thread `t` of CTA `c`:
no other thread reads or writes it. -/
theorem genK22C_local_private (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {o : Occurrence} (ho : o ∈ f.history) {a : Allocation} (hl : a.form.lifetime = .thread)
    {c : Cta} {t off : Nat} {k : AccessKind} {m : Dist.Mode} (hacc : o.access (a.addr c t off) k m) :
    ∃ g, o.owner = .thread c g t :=
  accessibleAt_local (Allocation.addr_space_thread hl c t off) (run_history_accessible run o ho _ k m hacc)

/-! ### The memory frame -/

theorem fire_cell_frame {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pending : List Outstanding} {v : Option VeriTile.Triton.MemCell} (fi : Fire l s x mem pending v) {p : Addr}
    (hp : ∀ k m, (k, p, m) ∉ x.event.accesses) : mem.cell p = s.mem.cell p := by
  cases fi with
  | load => rfl
  | fence => rfl
  | wait => rfl
  | initiate => rfl
  | store a q m w =>
    exact l.cells.read_other _ _ _ _ (by rintro rfl; exact hp .store m (by simp [Event.accesses]))
  | update a q m g =>
    exact l.cells.read_other _ _ _ _ (by rintro rfl; exact hp .update m (by simp [Event.accesses]))
  | discardAdd a q n m old _ =>
    exact l.cells.read_other _ _ _ _
      (by rintro rfl; exact hp SignalOp.add.kind m (by simp [Event.accesses, Bump.accesses]))
  | bump a b old _ =>
    unfold bumpMem
    split
    · next q hq =>
      exact l.cells.read_other _ _ _ _
        (by rintro rfl; exact hp b.op.kind b.mode (by simp [Event.accesses, Bump.accesses, hq]))
    · rfl

theorem fireGroup_cell_frame {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {xs : List Emission} {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s xs final vs) {p : Addr} :
    (∀ x ∈ xs, ∀ k m, (k, p, m) ∉ x.event.accesses) → final.mem.cell p = s.mem.cell p := by
  induction g with
  | nil => intro _; rfl
  | cons _ _ _ fi _ ih =>
    intro hp
    exact (ih fun x hx => hp x (List.mem_cons_of_mem _ hx)).trans
      (fire_cell_frame fi (hp _ List.mem_cons_self))

theorem foldl_put_cell (w : CellWrites) {p : Addr} :
    ∀ (L : List (Addr × VeriTile.Triton.MemCell)) (σ : DistState), p ∉ L.map Prod.fst →
      (L.foldl (fun acc (q, v) => w.put acc q v) σ).cell p = σ.cell p
  | [], _, _ => rfl
  | (q, v) :: L, σ, h => by
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp only [List.foldl_cons]
    rw [foldl_put_cell w L _ h.2]
    exact w.read_other _ _ _ _ h.1

theorem deliverMemory_cell (w : CellWrites) (s : Machine) (o : Outstanding) (b : Bump) (old : Nat)
    {p : Addr} (hdst : p ∉ o.transfer.dst) (hb : ∀ q, b.counter = .word q → q ≠ p) :
    (deliverMemory w s o b old).cell p = s.mem.cell p := by
  have hz : p ∉ (o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))).map Prod.fst := by
    intro hm
    obtain ⟨⟨q, v⟩, hq, rfl⟩ := List.mem_map.1 hm
    exact hdst (List.of_mem_zip hq).1
  unfold deliverMemory bumpMem
  simp only
  split
  · next q hq =>
    rw [w.read_other _ _ _ _ (fun e => hb q hq e.symm)]
    exact foldl_put_cell w _ _ hz
  · exact foldl_put_cell w _ _ hz

/-- A segment changes no cell outside its write footprint: the `frame` field of
`Segment.FootprintSound` alone, which needs no scoping of the cursor's names. -/
def SegFrame (seg : Segment) : Prop :=
  ∀ σ σ', seg.run σ = some σ' → ∀ p, p ∉ seg.writes σ → σ'.cell p = σ.cell p

/-- **One step keeps an unaccessed cell**, when the launch's segments change only their writes. -/
theorem step_cell_frameSeg {P : Type} {l : Launch P} {s u : Config P} {c : Choice} (mv : step l s c u)
    (hfs : ∀ a pc, SegFrame ((l.program a).segment pc))
    {p : Addr} (hno : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext, ∀ k m, ¬ o.access p k m) :
    u.mem.cell p = s.mem.cell p := by
  cases mv with
  | @segment a pc seg mem atPC code _ _ success =>
    subst code
    exact hfs a pc _ _ success p (hno _ rfl _ List.mem_cons_self .store .plain)
  | fire _ _ events =>
    exact fireGroup_cell_frame events fun x hx k m hk =>
      hno _ (fireGroup_history_eq events) _ (List.mem_map_of_mem hx) k m hk
  | @deliver pre post o b old _ bound _ _ _ _ _ =>
    have hn := hno _ rfl _ List.mem_cons_self
    refine deliverMemory_cell _ _ _ _ _ (fun hd => hn .store .plain ?_) (fun q hq e => ?_)
    · simp [Occurrence.access, Event.accesses, hd]
    · subst e
      exact hn b.op.kind b.mode (by simp [Occurrence.access, Event.accesses, bound, Bump.accesses, hq])

/-- **Every run keeps an unaccessed cell**, when the launch's segments change only their writes. -/
theorem run_cell_frame {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule}
    (r : Run l s cs u) (hfs : ∀ a pc, SegFrame ((l.program a).segment pc)) {p : Addr} :
    (∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext, ∀ k m, ¬ o.access p k m) →
      u.mem.cell p = s.mem.cell p := by
  induction r with
  | nil => intro _; rfl
  | @cons s t u c cs first rest ih =>
    intro hno
    obtain ⟨e1, h1⟩ := first.keeps.1
    obtain ⟨e2, h2⟩ := rest.history_ext
    have hu : u.history = s.history ++ (e1 ++ e2) := by rw [h2, h1, List.append_assoc]
    refine (ih fun ext he o ho => ?_).trans (step_cell_frameSeg first hfs ?_)
    · have : ext = e2 := List.append_cancel_left (he.symm.trans h2)
      subst this
      exact hno _ hu o (List.mem_append_right _ ho)
    · intro ext he o ho
      have : ext = e1 := List.append_cancel_left (he.symm.trans h1)
      subst this
      exact hno _ hu o (List.mem_append_left _ ho)

/-- **A stretch of a run without thread `t` keeps its local cells.** If no occurrence that the
run appends is owned by thread `t` of CTA `c`, every cell of `.local c t` keeps its value. -/
theorem run_local_frame {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule}
    (r : Run l s cs u) (hfs : ∀ a pc, SegFrame ((l.program a).segment pc)) {c : Cta} {t : Nat}
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext, ∀ g, o.owner ≠ .thread c g t)
    {p : Addr} (hp : p.space = .local c t) : u.mem.cell p = s.mem.cell p := by
  obtain ⟨ext', he', hacc'⟩ := run_appended_accessible r
  refine run_cell_frame r hfs fun ext he o ho k m hacc => ?_
  have : ext = ext' := List.append_cancel_left (he.symm.trans he')
  subst this
  obtain ⟨g, hg⟩ := accessibleAt_local hp (hacc' o ho p k m hacc)
  exact hnt _ he o ho g hg

theorem fxSound_segFrame {F : Fx} {ctx : Worker} (hF : F.Sound ctx) (f : Expr.Frame) :
    SegFrame (F.segment ctx f) := by
  intro σ σ' h p hp
  simp only [Fx.segment] at h hp
  cases hr : F.run { f with memory := σ } with
  | error e => simp [hr, Except.toOption] at h
  | ok g =>
    simp only [hr, Except.toOption, Option.map_some, Option.some.injEq] at h
    subst h
    exact hF.frame _ g hr p hp

/-- UNSIGNED. **Every segment of the generated launch changes only its writes**, at every program
state of every actor (no scoping of the cursor's names is needed for this field). -/
theorem genK22C_segFrame (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (actor : Agent) (pc : Except String Cursor) :
    SegFrame (((genLaunchC env σ threads vals cfg clearCfg).program actor).segment pc) := by
  simp only [genLaunchC, Scale.bindLaunchDims_program, Nested.threadLaunchAtCells, Nested.threadLaunchAt, Unroll.threadLaunchLib]
  split
  · next a _ =>
    split
    · cases pc with
      | error _ => intro σ σ' h; simp [Unroll.program] at h
      | ok p =>
        exact fxSound_segFrame (Unroll.walk_sound_lib
          (contractsSoundAt_threadLibraryAt a.worker _) (thread_allocsScoped _ _ _) _ p).fx _
    · intro σ σ' h; exact nomatch h
  · intro σ σ' h; exact nomatch h

/-- UNSIGNED. **The local-cells fact on the generated launch.** Along any stretch of a run of
`genLaunchC` in which thread `t` of CTA `c` owns no occurrence, every cell that the allocation
layout gives thread `t` (cell `off` of a thread-lifetime allocation, in `.local c t`) keeps its
value: no other thread writes it. No premise beyond the run. -/
theorem genK22C_local_frame (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {s u : Config (Except String Cursor)} {cs : Schedule}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u) {c : Cta} {t : Nat}
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext, ∀ g, o.owner ≠ .thread c g t)
    {a : Allocation} (hl : a.form.lifetime = .thread) (off : Nat) :
    u.mem.cell (a.addr c t off) = s.mem.cell (a.addr c t off) :=
  run_local_frame r (genK22C_segFrame env σ threads (vals := vals) cfg clearCfg) hnt
    (Allocation.addr_space_thread hl c t off)

/-- UNSIGNED. **The local-cells fact across the thread's own barrier events** (round 5, for
writer 1's `K22SegInv`). `genK22C_local_frame` with its premise relaxed: thread `t` of CTA `c`
may own occurrences in the stretch, provided each is an issued half `SyncCut.half c 256 k` of a
block barrier. Those halves access no cell (`syncCut_half_noAccess`), so `run_cell_frame` applies
directly. -/
theorem genK22C_local_frame_barrier (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {s u : Config (Except String Cursor)} {cs : Schedule}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u) {c : Cta} {g t : Nat}
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext,
      (∀ g', o.owner ≠ .thread c g' t) ∨
        ∃ e k, o = .issued (.thread c g t) e ∧ e.event = SyncCut.half c 256 k)
    {a : Allocation} (hl : a.form.lifetime = .thread) (off : Nat) :
    u.mem.cell (a.addr c t off) = s.mem.cell (a.addr c t off) := by
  obtain ⟨ext', he', hacc'⟩ := run_appended_accessible r
  refine run_cell_frame r (genK22C_segFrame env σ threads (vals := vals) cfg clearCfg) fun ext he o ho k m hacc => ?_
  have : ext = ext' := List.append_cancel_left (he.symm.trans he')
  subst this
  rcases hnt _ he o ho with hno | ⟨e, k', rfl, hev⟩
  · obtain ⟨g', hg⟩ := accessibleAt_local (Allocation.addr_space_thread hl c t off)
      (hacc' o ho _ k m hacc)
    exact hno g' hg
  · exact syncCut_half_noAccess (x := .issued (.thread c g t) e) (a := e.actor) (c := c) (n := 256)
      (k := k') (by simp [Occurrence.event?, hev]) _ k m hacc

/-- UNSIGNED. **The form writer 1 joins**: the `int32` scalar cell `k22Var w n` (offset 0) of a
worker of thread `t` of CTA `c` whose storage region of `n` is `n.toString`, across the thread's
own barrier halves. -/
theorem genK22C_var_frame_barrier (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {s u : Config (Except String Cursor)} {cs : Schedule}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u) {w : Worker} {g t : Nat}
    (htid : w.tid = some t)
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext,
      (∀ g', o.owner ≠ .thread w.cta g' t) ∨
        ∃ e k, o = .issued (.thread w.cta g t) e ∧ e.event = SyncCut.half w.cta 256 k)
    {n : Name} (hst : w.storage n = n.toString) :
    u.mem.cell { (k22Var w n).base with offset := 0 } =
      s.mem.cell { (k22Var w n).base with offset := 0 } := by
  have he : ({ (k22Var w n).base with offset := 0 } : Addr) =
      (⟨n, .var (.string "int32") none⟩ : Allocation).addr w.cta t 0 := by
    simp [k22Var, Allocation.addr, htid, hst]
  rw [he]
  exact genK22C_local_frame_barrier env σ threads (vals := vals) cfg clearCfg r hnt rfl 0

/-- UNSIGNED (round 19, item (b) of round 18's next steps). **`genK22C_local_frame_barrier` with
the thread's own empty segments allowed**: thread `t` of CTA `c` may also own segment occurrences
with empty reads and writes in the stretch (an error cursor's segment, or the empty count-3
segment of the rank barrier), which access no cell. -/
theorem genK22C_local_frame_barrierE (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {s u : Config (Except String Cursor)} {cs : Schedule}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u) {c : Cta} {g t : Nat}
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext,
      (∀ g', o.owner ≠ .thread c g' t) ∨
        (∃ e k, o = .issued (.thread c g t) e ∧ e.event = SyncCut.half c 256 k) ∨
        o = .segment (.thread c g t) ∅ ∅)
    {a : Allocation} (hl : a.form.lifetime = .thread) (off : Nat) :
    u.mem.cell (a.addr c t off) = s.mem.cell (a.addr c t off) := by
  obtain ⟨ext', he', hacc'⟩ := run_appended_accessible r
  refine run_cell_frame r (genK22C_segFrame env σ threads (vals := vals) cfg clearCfg) fun ext he o ho k m hacc => ?_
  have : ext = ext' := List.append_cancel_left (he.symm.trans he')
  subst this
  rcases hnt _ he o ho with hno | ⟨e, k', rfl, hev⟩ | rfl
  · obtain ⟨g', hg⟩ := accessibleAt_local (Allocation.addr_space_thread hl c t off)
      (hacc' o ho _ k m hacc)
    exact hno g' hg
  · exact syncCut_half_noAccess (x := .issued (.thread c g t) e) (a := e.actor) (c := c) (n := 256)
      (k := k') (by simp [Occurrence.event?, hev]) _ k m hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc

/-- UNSIGNED (round 19). **`genK22C_var_frame_barrier` with the thread's own empty segments
allowed** (`genK22C_local_frame_barrierE`): the `int32` scalar cell `k22Var w n` (offset 0) is kept
across the thread's own barrier halves and its own empty segments. -/
theorem genK22C_var_frame_barrierE (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {s u : Config (Except String Cursor)} {cs : Schedule}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u) {w : Worker} {g t : Nat}
    (htid : w.tid = some t)
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext,
      (∀ g', o.owner ≠ .thread w.cta g' t) ∨
        (∃ e k, o = .issued (.thread w.cta g t) e ∧ e.event = SyncCut.half w.cta 256 k) ∨
        o = .segment (.thread w.cta g t) ∅ ∅)
    {n : Name} (hst : w.storage n = n.toString) :
    u.mem.cell { (k22Var w n).base with offset := 0 } =
      s.mem.cell { (k22Var w n).base with offset := 0 } := by
  have he : ({ (k22Var w n).base with offset := 0 } : Addr) =
      (⟨n, .var (.string "int32") none⟩ : Allocation).addr w.cta t 0 := by
    simp [k22Var, Allocation.addr, htid, hst]
  rw [he]
  exact genK22C_local_frame_barrierE env σ threads (vals := vals) cfg clearCfg r hnt rfl 0

/-! ## 16. The phase-object premise on runs, from a configuration invariant (round 4, step 2)

`K22PhaseProgram` is a statement about a whole trace. A step appends to the trace only the
events of the group it fires (a segment appends none, a delivery one completion), so the premise
holds on every run once each reachable configuration satisfies `K22PhaseReady`: every waiting
group that holds a block-barrier event of CTA `c` is that one event, issued by a member, and it is
`SyncCut.half c 256` at the member's current barrier phase (its block-barrier events so far on the
trace); and no pending transfer completes on the phase object. This is what the F5 cut gives one
thread at a time (`Cursor.syncThreads_round`: one group of one member, event `k` at barrier phase
`k`), stated on the configuration, so that a cursor invariant of the generated launch can
discharge it. -/

/-- `K22PhaseProgram` extends by entries that each satisfy it against the whole trace before. -/
theorem K22PhaseProgram.append_of {A B : Trace} {c : Cta} {members : List Agent}
    (hA : K22PhaseProgram A c members)
    (hB : ∀ pre x post, B = pre ++ x :: post → IsPhaseEv c x.2 = Bool.true →
      x.1 ∈ members ∧ x.2 = SyncCut.half c 256 (phaseCount (A ++ pre) c x.1)) :
    K22PhaseProgram (A ++ B) c members := by
  intro pre x post e hph
  rcases List.append_eq_append_iff.1 e with ⟨a', rfl, hb⟩ | ⟨c', ha, hx⟩
  · exact hB a' x post hb hph
  · cases c' with
    | nil =>
      simp only [List.append_nil] at ha
      subst ha
      simpa using hB [] x post (by simpa using hx.symm) hph
    | cons y c'' =>
      simp only [List.cons_append, List.cons.injEq] at hx
      obtain ⟨rfl, -⟩ := hx
      exact hA pre x c'' ha hph

/-- UNSIGNED. **The configuration premise.** Every waiting group of configuration `s` that holds a
block-barrier event of CTA `c` is that one event, issued by a member, at the member's barrier phase
on the trace of `s`; and no pending transfer of `s` completes on the phase object. -/
def K22PhaseReady {P : Type} (c : Cta) (members : List Agent) (s : Config P) : Prop :=
  (∀ a h t k, s.pc a = some (.waiting h t k) → ∀ x ∈ h :: t, IsPhaseEv c x.event = Bool.true →
    t = [] ∧ x.actor ∈ members ∧ x.event = SyncCut.half c 256 (phaseCount s.trace c x.actor)) ∧
  ∀ o ∈ s.pending, IsPhaseEv c (.complete o.transfer) = Bool.false

/-- One step keeps `K22PhaseProgram` on the trace, from a configuration that satisfies
`K22PhaseReady`. -/
theorem k22PhaseProgram_step {P : Type} {l : Launch P} {s u : Config P} {ch : Choice}
    (mv : step l s ch u) {c : Cta} {members : List Agent} (hr : K22PhaseReady c members s)
    (hp : K22PhaseProgram s.trace c members) : K22PhaseProgram u.trace c members := by
  cases mv with
  | segment =>
    simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hp
  | @fire a h t k final values atPC _ events =>
    have ht : final.trace = s.trace ++ (h :: t).map fun x => (x.actor, x.event) := by
      simp only [Machine.trace, fireGroup_history_eq events, List.filterMap_append,
        List.filterMap_map]
      congr 1
      generalize h :: t = L
      induction L with
      | nil => rfl
      | cons y ys ih =>
        simp only [List.filterMap_cons, List.map_cons, Function.comp, Occurrence.event?] at ih ⊢
        rw [ih]
    show K22PhaseProgram final.trace c members
    rw [ht]
    refine K22PhaseProgram.append_of hp fun pre x post e hph => ?_
    obtain ⟨y, hy, rfl⟩ : ∃ y ∈ h :: t, (y.actor, y.event) = x := by
      rw [← List.mem_map, e]; simp
    obtain ⟨rfl, hm, hev⟩ := hr.1 a h t k atPC y hy hph
    have hpre : pre = [] := by
      have := congrArg List.length e
      simp only [List.map_cons, List.map_nil, List.length_cons, List.length_nil, List.length_append]
        at this
      exact List.eq_nil_of_length_eq_zero (by omega)
    subst hpre
    simpa using ⟨hm, hev⟩
  | @deliver pre post o b old outstanding =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have ht : ∀ m : DistState,
        Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start], pre ++ post⟩ =
          s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    show K22PhaseProgram
      (Machine.trace ⟨_, s.history ++ [.delivered o.owner o.transfer o.start], pre ++ post⟩) c members
    rw [ht]
    refine K22PhaseProgram.append_of hp fun pre' x post' e hph => ?_
    have hx : x = (o.owner, .complete o.transfer) := by
      have : x ∈ [(o.owner, Event.complete o.transfer)] := by rw [e]; simp
      simpa using this
    subst hx
    simp [hr.2 o ho] at hph

/-- UNSIGNED. **`K22PhaseProgram` on every run, from an invariant.** If an invariant `J` of the
configurations is kept by every step and implies `K22PhaseReady`, then every run from a
configuration that satisfies `J` and `K22PhaseProgram` ends with `K22PhaseProgram` on its trace. -/
theorem k22PhaseProgram_of_run_inv {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule}
    (r : Run l s cs u) {c : Cta} {members : List Agent} (J : Config P → Prop)
    (hJ : ∀ {s t : Config P} {ch}, J s → step l s ch t → J t)
    (hready : ∀ s, J s → K22PhaseReady c members s) :
    J s → K22PhaseProgram s.trace c members → K22PhaseProgram u.trace c members := by
  induction r with
  | nil => exact fun _ h => h
  | cons first _ ih =>
    exact fun hs hp => ih (hJ hs first) (k22PhaseProgram_step first (hready _ hs) hp)

/-- `K22PhaseReady` holds at the start of every launch: no cursor waits and nothing is pending. -/
theorem k22PhaseReady_initial {P : Type} (l : Launch P) (σ : DistState) (c : Cta)
    (members : List Agent) : K22PhaseReady c members (l.initial σ) :=
  ⟨fun a h t k hpc => by cases e : l.start a <;> simp [Launch.initial, e] at hpc,
    fun o ho => by simp [Launch.initial] at ho⟩

theorem k22PhaseProgram_nil (c : Cta) (members : List Agent) : K22PhaseProgram [] c members := by
  intro pre x post e
  simp at e

/-- UNSIGNED. **`K22RankRound` on the runs of the generated launch, from a configuration
invariant.** `genK22C_rankRound_of_run` with its trace premise `K22PhaseProgram` replaced by an
invariant `J` of the configurations of `genLaunchC` that holds initially, is kept by every step and
implies `K22PhaseReady` (named premises `hJ0`, `hJ`, `hready`). -/
theorem genK22C_rankRound_of_inv (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent}
    (hros : env.roster (k22Phase c) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    (hinit : env.initialCount (k22Phase c) = 0)
    (J : Config (Except String Cursor) → Prop)
    (hJ0 : J ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hJ : ∀ {s t : Config (Except String Cursor)} {ch}, J s →
      step (genLaunchC env σ threads vals cfg clearCfg) s ch t → J t)
    (hready : ∀ s, J s → K22PhaseReady c members s) :
    K22RankRound (genLaunchC env σ threads vals cfg clearCfg) f.history c members :=
  genK22C_rankRound_of_run env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit
    (k22PhaseProgram_of_run_inv run J hJ hready hJ0 (by
      simpa [Launch.initial, Machine.trace] using k22PhaseProgram_nil c members))

/-! ## 17. The configuration invariant from a per-cut premise (round 5)

`K22PhaseReady` is discharged on every run by the configuration invariant `K22PhaseInv`: each
member's program state carries a barrier phase `ph pc` (for the cursor, `SyncCut.phaseOf` of its
names), and that phase, when defined, is the member's block-barrier count on the trace
(`phaseCount`); each waiting group satisfies `K22GroupPhase` at the phase of the state it was cut
from; and no pending transfer completes on the phase object. The invariant holds initially
(`k22PhaseInv_initial`, under `K22StartPhase`) and every step keeps it (`k22PhaseInv_step`, under
`K22CutPhase`). `K22CutPhase` is the per-cut premise of a launch: every group a program state emits
satisfies `K22GroupPhase`, which is the three facts of the brief stated on one cut:

1. a block-barrier event of CTA `c` in the group is the group's only member, it is issued by the
   program's own agent, a member, and it is `SyncCut.half c 256 j` at the state's phase `j` (the F5
   cut is the only cut that emits one, `Cursor.resolveBlockBarrier_spec`);
2. the continuation's phase is `j + 1` after a barrier half and, for a member, unchanged after any
   other group (or undefined, for a refused continuation): so `phaseOf` follows `phaseCount`;
3. no transfer the group initiates completes on the phase object. -/

/-- Appending events whose block-barrier events of CTA `c` are not `A`'s keeps `A`'s count. -/
theorem phaseCount_append_of {tr ev : Trace} {c : Cta} {A : Agent}
    (h : ∀ x ∈ ev, IsPhaseEv c x.2 = Bool.true → x.1 ≠ A) :
    phaseCount (tr ++ ev) c A = phaseCount tr c A := by
  unfold phaseCount
  rw [List.countP_append]
  have hz : ev.countP (fun x => decide (x.1 = A) && IsPhaseEv c x.2) = 0 :=
    List.countP_eq_zero.2 fun x hx => by
      by_cases hp : IsPhaseEv c x.2 = Bool.true
      · simp [h x hx hp]
      · simp [hp]
  omega

/-- UNSIGNED. **What one cut may emit**, for program agent `a` cut from a state with barrier phase
`o`: facts 1–3 of the section note. -/
def K22GroupPhase {P : Type} (c : Cta) (members : List Agent) (ph : P → Option Nat) (a : Agent)
    (o : Option Nat) (h : Emission) (t : List Emission) (k : List (Option VeriTile.Triton.MemCell) → P) : Prop :=
  (∀ x ∈ h :: t, ∀ tf, x.event = .initiate tf → IsPhaseEv c (.complete tf) = Bool.false) ∧
  (∀ x ∈ h :: t, IsPhaseEv c x.event = Bool.true → ∃ j, o = some j ∧ t = [] ∧ x.actor = a ∧
    a ∈ members ∧ x.event = SyncCut.half c 256 j ∧
    ∀ vs, ph (k vs) = some (j + 1) ∨ ph (k vs) = none) ∧
  (a ∈ members → (∀ x ∈ h :: t, IsPhaseEv c x.event = Bool.false) →
    ∀ vs, ph (k vs) = o ∨ ph (k vs) = none)

/-- UNSIGNED. **The per-cut premise of a launch**: every group that a program state in `G` emits
satisfies `K22GroupPhase` at that state's phase, and its continuations are in `G`. (`G` is the
cursor invariant; over all states the premise would be false, since a cursor at a put site may
emit anything.) -/
def K22CutPhase {P : Type} (l : Launch P) (c : Cta) (members : List Agent) (ph : P → Option Nat)
    (G : P → Prop) : Prop :=
  ∀ a pc σ h t k, G pc → (l.program a).next pc σ = .emitGroup h t k →
    K22GroupPhase c members ph a (ph pc) h t k ∧ ∀ vs, G (k vs)

/-- UNSIGNED. Every start state is in `G`, and a member starts at barrier phase 0 (or an
undefined phase). -/
def K22StartPhase {P : Type} (l : Launch P) (_c : Cta) (members : List Agent)
    (ph : P → Option Nat) (G : P → Prop) : Prop :=
  ∀ a pc, l.start a = some pc → G pc ∧ (a ∈ members → ph pc = some 0 ∨ ph pc = none)

/-- A member's phase `o`, when defined, is its block-barrier count on `tr`. -/
def PhaseAt (c : Cta) (members : List Agent) (tr : Trace) (a : Agent) (o : Option Nat) : Prop :=
  a ∈ members → ∀ j, o = some j → j = phaseCount tr c a

/-- The invariant of one agent's program counter. -/
def K22AgentPhase {P : Type} (c : Cta) (members : List Agent) (ph : P → Option Nat)
    (G : P → Prop) (tr : Trace) (a : Agent) : Option (Dist.Cursor P) → Prop
  | some (.ready pc) => G pc ∧ PhaseAt c members tr a (ph pc)
  | some (.waiting h t k) => ∃ o, PhaseAt c members tr a o ∧ K22GroupPhase c members ph a o h t k ∧
      ∀ vs, G (k vs)
  | none => True

/-- UNSIGNED. **The configuration invariant.** -/
def K22PhaseInv {P : Type} (c : Cta) (members : List Agent) (ph : P → Option Nat) (G : P → Prop)
    (s : Config P) : Prop :=
  (∀ a, K22AgentPhase c members ph G s.trace a (s.pc a)) ∧
  ∀ o ∈ s.pending, IsPhaseEv c (.complete o.transfer) = Bool.false

theorem K22AgentPhase.congr {P : Type} {c : Cta} {members : List Agent} {ph : P → Option Nat}
    {G : P → Prop} {tr tr' : Trace} {a : Agent} {q : Option (Dist.Cursor P)}
    (h : phaseCount tr' c a = phaseCount tr c a) (hq : K22AgentPhase c members ph G tr a q) :
    K22AgentPhase c members ph G tr' a q := by
  rcases q with _ | ⟨pc⟩ | ⟨h', t, k⟩
  · trivial
  · simpa [K22AgentPhase, PhaseAt, h] using hq
  · simpa [K22AgentPhase, PhaseAt, h] using hq

/-- **The invariant gives the configuration premise.** -/
theorem k22PhaseInv_ready {P : Type} {c : Cta} {members : List Agent} {ph : P → Option Nat}
    {G : P → Prop} {s : Config P} (hi : K22PhaseInv c members ph G s) : K22PhaseReady c members s := by
  refine ⟨fun a h t k hpc x hx hph => ?_, hi.2⟩
  have ha := hi.1 a
  rw [hpc] at ha
  obtain ⟨o, hat, ⟨-, hg, -⟩, -⟩ := ha
  obtain ⟨j, rfl, ht, hact, hm, hev, -⟩ := hg x hx hph
  refine ⟨ht, hact ▸ hm, ?_⟩
  rw [hev, hact, ← hat hm j rfl]

/-- **The invariant holds at the start**, when every member starts at phase 0. -/
theorem k22PhaseInv_initial {P : Type} (l : Launch P) (σ : DistState) {c : Cta}
    {members : List Agent} {ph : P → Option Nat} {G : P → Prop}
    (hs : K22StartPhase l c members ph G) : K22PhaseInv c members ph G (l.initial σ) := by
  refine ⟨fun a => ?_, fun o ho => by simp [Launch.initial] at ho⟩
  cases e : l.start a with
  | none => simp [Launch.initial, e, K22AgentPhase]
  | some p =>
    simp only [Launch.initial, e, Option.map_some, K22AgentPhase]
    refine ⟨(hs a p e).1, fun hm j hj => ?_⟩
    rcases (hs a p e).2 hm with h0 | h0 <;> rw [h0] at hj <;> cases hj
    simp [phaseCount, Machine.trace]

/-- A fired group adds to the pending list only the transfers it initiates. -/
theorem fireGroup_pending {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l a s es final vs) :
    ∀ o ∈ final.pending, o ∈ s.pending ∨ ∃ x ∈ es, x.event = .initiate o.transfer := by
  induction g with
  | nil => exact fun o ho => .inl ho
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    intro o ho
    rcases ih o ho with h | ⟨y, hy, he⟩
    · change o ∈ pending at h
      cases fire with
      | initiate b tf _ =>
        rcases List.mem_cons.1 h with rfl | h
        · exact .inr ⟨_, List.mem_cons_self, rfl⟩
        · exact .inl h
      | _ => exact .inl h
    · exact .inr ⟨y, List.mem_cons_of_mem _ hy, he⟩

/-- **Every step keeps the invariant**, under the per-cut premise. -/
theorem k22PhaseInv_step {P : Type} {l : Launch P} {s u : Config P} {ch : Choice}
    (mv : step l s ch u) {c : Cta} {members : List Agent} {ph : P → Option Nat} {G : P → Prop}
    (hcut : K22CutPhase l c members ph G) (hi : K22PhaseInv c members ph G s) :
    K22PhaseInv c members ph G u := by
  obtain ⟨hA, hP⟩ := hi
  cases mv with
  | @segment a pc seg mem atPC code _ _ _ =>
    have ht : Machine.trace ⟨mem, s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)],
        s.pending⟩ = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    refine ⟨fun b => ?_, hP⟩
    show K22AgentPhase c members ph G (Machine.trace ⟨mem, _, s.pending⟩) b
      (Function.update s.pc a (((l.program a).next pc s.mem).cursor) b)
    rw [ht]
    by_cases hb : b = a
    · subst hb
      have ha := hA b
      rw [atPC] at ha
      rw [Function.update_self]
      cases e : (l.program b).next pc s.mem with
      | finish => simp [Next.cursor, K22AgentPhase]
      | emitGroup h t k =>
        simp only [Next.cursor, K22AgentPhase]
        obtain ⟨hgp, hk⟩ := hcut b pc s.mem h t k ha.1 e
        exact ⟨ph pc, ha.2, hgp, hk⟩
    · rw [Function.update_of_ne hb]; exact hA b
  | @fire a h t k final values atPC _ events =>
    have ht : final.trace = s.trace ++ (h :: t).map fun x => (x.actor, x.event) := by
      simp only [Machine.trace, fireGroup_history_eq events, List.filterMap_append,
        List.filterMap_map]
      congr 1
      generalize h :: t = L
      induction L with
      | nil => rfl
      | cons y ys ih =>
        simp only [List.filterMap_cons, List.map_cons, Function.comp, Occurrence.event?] at ih ⊢
        rw [ih]
    have ha := hA a
    rw [atPC] at ha
    obtain ⟨o, hat, ⟨hinit, hph, hnph⟩, hG⟩ := ha
    have hother : ∀ b, b ≠ a → phaseCount final.trace c b = phaseCount s.trace c b := by
      intro b hb
      rw [ht]
      refine phaseCount_append_of fun x hx hx' => ?_
      obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
      obtain ⟨-, -, -, hact, -⟩ := hph y hy hx'
      exact hact ▸ Ne.symm hb
    refine ⟨fun b => ?_, fun o' ho' => ?_⟩
    · show K22AgentPhase c members ph G final.trace b (Function.update s.pc a _ b)
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self, K22AgentPhase]
        refine ⟨hG values, fun hm j' hj' => ?_⟩
        by_cases hex : ∃ x ∈ h :: t, IsPhaseEv c x.event = Bool.true
        · obtain ⟨x, hx, hx'⟩ := hex
          obtain ⟨j, rfl, rfl, hact, -, hev, hk⟩ := hph x hx hx'
          have hxh : x = h := by simpa using hx
          subst hxh
          have hc : phaseCount final.trace c x.actor = phaseCount s.trace c x.actor + 1 := by
            rw [ht]
            simpa [hx'] using phaseCount_snoc s.trace (x.actor, x.event) c x.actor
          rcases hk values with h1 | h1 <;> rw [h1] at hj' <;> cases hj'
          rw [← hact, hc, hact]
          have := hat hm j rfl
          omega
        · have hall : ∀ x ∈ h :: t, IsPhaseEv c x.event = Bool.false := fun x hx => by
            simpa using fun h' => hex ⟨x, hx, h'⟩
          have hc : phaseCount final.trace c b = phaseCount s.trace c b := by
            rw [ht]
            refine phaseCount_append_of fun x hx hx' => ?_
            obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
            simp [hall y hy] at hx'
          rcases hnph hm hall values with h1 | h1 <;> rw [h1] at hj'
          · rw [hc]; exact hat hm j' hj'
          · cases hj'
      · rw [Function.update_of_ne hb]
        exact (hA b).congr (hother b hb)
    · rcases fireGroup_pending events o' ho' with h1 | ⟨x, hx, he⟩
      · exact hP o' h1
      · exact hinit x hx _ he
  | @deliver pre post o b old outstanding =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have ht : ∀ m : DistState,
        Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start], pre ++ post⟩ =
          s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    refine ⟨fun a => ?_, fun o' ho' => hP o' (by rw [outstanding]; simp at ho' ⊢; tauto)⟩
    show K22AgentPhase c members ph G (Machine.trace ⟨_, _, pre ++ post⟩) a (s.pc a)
    rw [ht]
    refine (hA a).congr (phaseCount_append_of fun x hx hx' => ?_)
    simp only [List.mem_singleton] at hx
    subst hx
    simp [hP o ho] at hx'

/-- UNSIGNED. **`K22PhaseProgram` on every run from the per-cut premise.** -/
theorem k22PhaseProgram_of_cut {P : Type} {l : Launch P} {σ : DistState} {cs : Schedule}
    {u : Config P} (r : Run l (l.initial σ) cs u) {c : Cta} {members : List Agent}
    {ph : P → Option Nat} {G : P → Prop} (hstart : K22StartPhase l c members ph G)
    (hcut : K22CutPhase l c members ph G) : K22PhaseProgram u.trace c members :=
  k22PhaseProgram_of_run_inv r (K22PhaseInv c members ph G) (fun hs st => k22PhaseInv_step st hcut hs)
    (fun _ hs => k22PhaseInv_ready hs) (k22PhaseInv_initial l σ hstart)
    (by simpa [Launch.initial, Machine.trace] using k22PhaseProgram_nil c members)

/-- The cursor's barrier phase: `SyncCut.phaseOf` of its names; a refused state has none. -/
def k22Ph : Except String Cursor → Option Nat
  | .ok p => (SyncCut.phaseOf p.names).toOption
  | .error _ => none

/-- UNSIGNED. **`K22RankRound` on every run of the generated launch from the per-cut premise.**
`genK22C_rankRound_of_inv` with `J := K22PhaseInv`; the named premises are now `K22StartPhase` and
`K22CutPhase` of `genLaunchC` at the cursor phase `k22Ph`, plus the environment premises. -/
theorem genK22C_rankRound_of_cut (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent}
    (hros : env.roster (k22Phase c) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    (hinit : env.initialCount (k22Phase c) = 0)
    (G : Except String Cursor → Prop)
    (hstart : K22StartPhase (genLaunchC env σ threads vals cfg clearCfg) c members k22Ph G)
    (hcut : K22CutPhase (genLaunchC env σ threads vals cfg clearCfg) c members k22Ph G) :
    K22RankRound (genLaunchC env σ threads vals cfg clearCfg) f.history c members :=
  genK22C_rankRound_of_run env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit
    (k22PhaseProgram_of_cut run hstart hcut)

/-! ## 18. The per-cut premise of the generated launch from a per-cursor walk premise (round 5)

`K22CutPhase` of `genLaunchC` at the cursor phase `k22Ph` is reduced to one named per-cursor
premise, `K22WalkSync`, plus two environment premises (the roster holds every participating thread
of CTA `c`, and only threads of `c`). The F5 part is proved here: `k22GroupPhase_barrier` shows that
a `T.sync_threads()` cut whose thread count is 256 satisfies all three facts (its one half is
`SyncCut.half c 256 j` at the cursor's phase `j`, its continuation is at phase `j + 1`, and it
initiates no transfer). `K22WalkSync` says what remains, for every cursor of the invariant `G`:

- (fact 1) the walk stops only at a `T.sync_threads()` site, and the cursor has no terminal
  resolver, so no other cut arm (`resolveAtom`, `resolveWait`, the put cuts, `resolveRendezvous`,
  `emitActions`) is reached (the K22 body has no other site, and `genLaunchC` passes no signals);
- (fact 2) the walk keeps `SyncCut.phaseOf` of the names, and the thread count at the cut is 256
  (`declareThreads 256` heads the lowered body, `k22LowBody_take8`);
- `G` holds at the barrier continuation.

Fact 3 needs no premise: with only the F5 cut reached, no transfer is ever initiated. -/

theorem isPhaseEv_half_cta {c c' : Cta} {j : Nat}
    (h : IsPhaseEv c (SyncCut.half c' 256 j) = Bool.true) : c' = c := by
  unfold SyncCut.half at h
  split at h <;> simp [IsPhaseEv, Event.bump?, SyncCut.phaseObject] at h <;>
    exact h

theorem half_not_initiate {c : Cta} {n j : Nat} {tf : Transfer} :
    SyncCut.half c n j ≠ .initiate tf := by
  unfold SyncCut.half; split <;> simp

/-- UNSIGNED. **The F5 cut satisfies the per-cut facts**, at thread count 256, when the roster
holds the issuing thread if it is a thread of `c` and holds only threads of `c`. -/
theorem k22GroupPhase_barrier {q : Cursor} {s : Statement} {ag : Agent} {c : Cta}
    {members : List Agent} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hr : q.resolveBlockBarrier s ag = .ok (.emitGroup h t k))
    (hn : ∀ th, SyncCut.threadsOf q.names = .ok th → th = 256)
    (hm : ∀ g t', ag = .thread c g t' → ag ∈ members)
    (hc : ag ∈ members → ∃ g t', ag = .thread c g t') :
    K22GroupPhase c members k22Ph ag (SyncCut.phaseOf q.names).toOption h t k ∧
      ∀ vs, ∃ j, SyncCut.phaseOf q.names = .ok j ∧ k vs = .ok (q.barrierNext s j) := by
  obtain ⟨c', g, t', th, j, rfl, -, hth, hj, he⟩ := Cursor.resolveBlockBarrier_spec hr
  cases he
  obtain rfl := hn th hth
  have hk : k22Ph (.ok (q.barrierNext s j)) = some (j + 1) := by
    show (SyncCut.phaseOf (q.barrierNext s j).names).toOption = _
    rw [(Cursor.barrierNext_keeps q s j).2.2.2.2.2.1, Cursor.phaseOf_cons]
    rfl
  rw [hj]
  refine ⟨⟨fun x hx tf he => ?_, fun x hx hph => ?_, fun hmem hall _ => ?_⟩,
    fun _ => ⟨j, rfl, rfl⟩⟩
  · simp only [List.mem_singleton] at hx; subst hx
    exact absurd he half_not_initiate
  · simp only [List.mem_singleton] at hx; subst hx
    obtain rfl := isPhaseEv_half_cta hph
    exact ⟨j, rfl, rfl, rfl, hm g t' rfl, rfl, fun _ => .inl hk⟩
  · obtain ⟨g', t'', he⟩ := hc hmem
    cases he
    have := hall _ List.mem_cons_self
    simp [isPhaseEv_half] at this

/-- UNSIGNED candidate premise. **The per-cursor walk premise of the generated launch**, for the
cursor invariant `G`: from every cursor in `G`, the walk of a participant (with its library) keeps
the barrier phase, the cursor has no terminal resolver, and the walk stops only at a
`T.sync_threads()` site with thread count 256, whose continuation is again in `G`. -/
def K22WalkSync (threads : Agent → Option ScaleArgs) (G : Except String Cursor → Prop) : Prop :=
  ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ p σ' g r, G (.ok p) →
    (Nested.walk x.worker x.signalRegion p
      (Ops.threadLibraryAt x.worker.mode x.worker.support x.worker.rounding k22Plan)).run
        (p.frame σ') = .ok (g, r) →
    p.terminal = none ∧ SyncCut.phaseOf g.names = SyncCut.phaseOf p.names ∧
    ∀ s ss, r = s :: ss → s = Cursor.syncThreads ∧
      (∀ th, SyncCut.threadsOf g.names = .ok th → th = 256) ∧
      ∀ j, G (.ok ((Cursor.start g ss p.signals).barrierNext s j))

/-- UNSIGNED candidate premise (round 8, after #2946). **No cursor in `G` holds a loop that hides a
site**, so a participant of `genLaunchC` (stated with `Unroll.program`) has the segment and next
event of `Nested.program` there (`genLaunchC_program_nested`). -/
def K22NoLoopHide (G : Except String Cursor → Prop) : Prop :=
  ∀ p, G (.ok p) → TileLang.Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false

/-- UNSIGNED. **The per-cut premise of `genLaunchC` from the walk premise.** -/
theorem genK22C_cutPhase (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {c : Cta} {members : List Agent} {G : Except String Cursor → Prop}
    (hw : K22WalkSync threads G) (hl : K22NoLoopHide G)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread c g t → x.threadAgent ∈ members)
    (hc : ∀ a ∈ members, ∃ g t, a = .thread c g t) :
    K22CutPhase (genLaunchC env σ threads vals cfg clearCfg) c members k22Ph G := by
  intro a pc σ' h t k hG hnext
  by_cases hpart : ∃ x, threads a = some x ∧ a = x.threadAgent
  · obtain ⟨x, hx, rfl⟩ := hpart
    cases pc with
    | error e =>
      rw [genLaunchC_program hx] at hnext
      simp [Unroll.program, bind, Except.bind, Except.toOption] at hnext
    | ok p =>
      rw [(genLaunchC_program_nested hx (.inl (hl p hG))).2] at hnext
      simp only [Nested.program, bind, Except.bind] at hnext
      cases hwr : (Nested.walk x.worker x.signalRegion p
          (Ops.threadLibraryAt x.worker.mode x.worker.support x.worker.rounding k22Plan)).run
            (p.frame σ') with
      | error e => simp [hwr, Except.toOption] at hnext
      | ok fr =>
        obtain ⟨g, r⟩ := fr
        rw [hwr] at hnext
        obtain ⟨hterm, hph, hsync⟩ := hw x hx p σ' g r hG hwr
        have hrest : (Nested.resume p r).rest = r := by
          cases r with
          | nil => rfl
          | cons s ss =>
            simp [Cursor.rest, Nested.resume, Nested.walk_rest_site_lib hwr]
        cases hcut : (Nested.resume p r).cutAfter x.worker x.signalRegion g with
        | error e => simp [hcut, Except.toOption] at hnext
        | ok n =>
          simp only [hcut, Except.toOption, Option.getD_some] at hnext
          subst hnext
          have hterm' : (Nested.resume p r).terminal = none := hterm
          unfold Cursor.cutAfter at hcut
          rw [hterm', hrest] at hcut
          cases r with
          | nil => cases hcut
          | cons s ss =>
            obtain ⟨rfl, hn, hG'⟩ := hsync s ss rfl
            simp only at hcut
            rw [Cursor.resolveCut_syncThreads] at hcut
            obtain ⟨hgp, hk⟩ := k22GroupPhase_barrier (q := Cursor.start g ss p.signals)
              (members := members) hcut hn (hm x hx) (hc _)
            refine ⟨?_, fun vs => ?_⟩
            · simpa [k22Ph, hph, Cursor.start] using hgp
            · obtain ⟨j, -, hkv⟩ := hk vs
              rw [hkv]
              exact hG' j
  · simp only [genLaunchC, Scale.bindLaunchDims_program, Nested.threadLaunchAtCells, Nested.threadLaunchAt,
      Unroll.threadLaunchLib] at hnext
    split at hnext
    · next x hx =>
      split at hnext
      · next hax => exact absurd ⟨x, hx, hax⟩ hpart
      · exact nomatch hnext
    · exact nomatch hnext

/-- UNSIGNED. **`K22RankRound` on every run of the generated launch from the walk premise.**
The named premises are the cursor invariant `G` with `K22StartPhase` and `K22WalkSync`, the two
roster premises, and the environment premises of `genK22C_rankRound_of_run`. -/
theorem genK22C_rankRound_of_walk (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent}
    (hros : env.roster (k22Phase c) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    (hinit : env.initialCount (k22Phase c) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread c g t → x.threadAgent ∈ members)
    (G : Except String Cursor → Prop)
    (hstart : K22StartPhase (genLaunchC env σ threads vals cfg clearCfg) c members k22Ph G)
    (hw : K22WalkSync threads G) (hl : K22NoLoopHide G) :
    K22RankRound (genLaunchC env σ threads vals cfg clearCfg) f.history c members :=
  genK22C_rankRound_of_cut env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit G hstart
    (genK22C_cutPhase env σ threads (vals := vals) cfg clearCfg hw hl hm hthr)

/-! ## 19. Both run-level premises discharged on the generated launch (round 6)

`K22WalkSync` holds for the cursor invariant `k22WalkG` (after the derivation of #2597 comment
8072653762, from the walk facts of `Scale.WalkFacts`): a cursor is a start cursor of the lowered
body, or holds statements left over from the body after `declareThreads 256` with thread count 256.
`K22StartPhase` holds for `k22WalkG` when no participant's grid binder is the internal phase name
(`genK22C_startPhase`); without that premise the phase-0 clause fails
(`k22_startFrame_phase_binder`: a binder named `SyncCut.phaseName` sets the start phase to the
block coordinate). `genK22C_rankRound_generated` is `K22RankRound` on every run with only roster
and environment premises: since round 8 (#2955, #2804 P11) a start frame exists only for valid
arguments, which refuse the phase name as a binder (`k22_phase_not_binder`). -/

def isSyncS : Statement → Bool
  | .invoke n [] => n == `T.sync_threads
  | _ => Bool.false

/-- A site of the K22 launch (no signals) other than `T.sync_threads()`. -/
def k22OtherSite (s : Statement) : Bool := Cursor.site [] s && !isSyncS s

/-- UNSIGNED. **The cursor invariant**: a start cursor of the lowered body, or a cursor whose
statements are left from the body after `declareThreads 256` and whose thread count is 256. -/
def k22WalkG (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : Except String Cursor → Prop
  | .ok p => p.terminal = none ∧ p.signals = [] ∧ ∃ tx : Nat,
      p.todo = k22LowBody cfg clearCfg tx ∨
      (Leaves ((k22LowBody cfg clearCfg tx).drop 1) p.todo ∧ SyncCut.threadsOf p.names = .ok 256)
  | .error _ => True

theorem k22D_noOther (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    TileLang.Macro.anyNestedList k22OtherSite ((genBodyC cfg clearCfg).drop 2) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

theorem k22D_noPhase (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    SyncCut.phaseName ∉ TileLang.Macro.rebindsList ((genBodyC cfg clearCfg).drop 2) := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

theorem k22D_noThreads (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    SyncCut.threadsName ∉ TileLang.Macro.rebindsList ((genBodyC cfg clearCfg).drop 2) := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

theorem k22Low_noOther (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    TileLang.Macro.anyNestedList k22OtherSite (k22LowBody cfg clearCfg tx) = Bool.false := by
  have := k22D_noOther cfg clearCfg
  simp only [k22LowBody, TileLang.Macro.anyNestedList, TileLang.Macro.anyNested, this]
  rfl

theorem k22D_noLoopHide (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    TileLang.Macro.anyNestedList (Unroll.loopHides []) ((genBodyC cfg clearCfg).drop 2) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

/-- UNSIGNED (round 8). The start cursor's body holds no loop that hides a site. -/
theorem k22Low_noLoopHide (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    TileLang.Macro.anyNestedList (Unroll.loopHides []) (k22LowBody cfg clearCfg tx) = Bool.false := by
  have := k22D_noLoopHide cfg clearCfg
  simp only [k22LowBody, TileLang.Macro.anyNestedList, TileLang.Macro.anyNested, this]
  rfl

/-- UNSIGNED (round 8). **`K22NoLoopHide` for `k22WalkG`**: what a cursor in `k22WalkG` holds is
left from the lowered body (`Leaves`), which hides no site in a loop. -/
theorem k22WalkG_noLoopHide (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    K22NoLoopHide (k22WalkG cfg clearCfg) := by
  rintro p ⟨-, hsig, tx, hp⟩
  rw [hsig]
  rcases hp with hp | ⟨hl, -⟩
  · rw [hp]; exact k22Low_noLoopHide cfg clearCfg tx
  · have h0 : Leaves (k22LowBody cfg clearCfg tx) ((k22LowBody cfg clearCfg tx).drop 1) :=
      .drop (.refl _)
    exact (h0.trans hl).anyNestedList (k22Low_noLoopHide cfg clearCfg tx)

theorem k22Low_rebinds (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    TileLang.Macro.rebindsList (k22LowBody cfg clearCfg tx) =
      SyncCut.threadsName :: `tx :: TileLang.Macro.rebindsList ((genBodyC cfg clearCfg).drop 2) := rfl

theorem k22Low1_rebinds (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    TileLang.Macro.rebindsList ((k22LowBody cfg clearCfg tx).drop 1) =
      `tx :: TileLang.Macro.rebindsList ((genBodyC cfg clearCfg).drop 2) := rfl

theorem k22Low_noPhase (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    SyncCut.phaseName ∉ TileLang.Macro.rebindsList (k22LowBody cfg clearCfg tx) := by
  rw [k22Low_rebinds]
  simp only [List.mem_cons, not_or]
  exact ⟨by decide, by decide, k22D_noPhase cfg clearCfg⟩

theorem k22Low1_noThreads (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    SyncCut.threadsName ∉ TileLang.Macro.rebindsList ((k22LowBody cfg clearCfg tx).drop 1) := by
  rw [k22Low1_rebinds]
  simp only [List.mem_cons, not_or]
  exact ⟨by decide, k22D_noThreads cfg clearCfg⟩

/-- UNSIGNED. **`K22WalkSync` from the walk facts and the K22 cursor shapes**, for the invariant
`k22WalkG`, with no premise on the participants. -/
theorem k22WalkSync_of_walkFacts (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) : K22WalkSync threads (k22WalkG cfg clearCfg) := by
  intro x hx p σ' g r hG hw
  obtain ⟨hterm, hsig, tx, hcase⟩ := hG
  have hcons : k22LowBody cfg clearCfg tx =
      SyncCut.declareThreads 256 :: (k22LowBody cfg clearCfg tx).drop 1 := rfl
  have hL : Leaves (k22LowBody cfg clearCfg tx) p.todo := by
    rcases hcase with h | ⟨h, -⟩
    · rw [h]; exact .refl _
    · rw [hcons]; exact .drop h
  have hph : SyncCut.phaseName ∉ TileLang.Macro.rebindsList p.todo :=
    fun hm => k22Low_noPhase cfg clearCfg tx (hL.rebindsList _ hm)
  refine ⟨hterm, Nested.walk_phaseOf hw hph, fun s ss hr => ?_⟩
  subst hr
  obtain ⟨hq, hsite⟩ := Nested.walk_head hw (q := k22OtherSite)
    (hL.anyNestedList (k22Low_noOther cfg clearCfg tx))
  rw [hsig] at hsite
  have key : SyncCut.threadsOf g.names = .ok 256 ∧
      Leaves ((k22LowBody cfg clearCfg tx).drop 1) (s :: ss) := by
    rcases hcase with h | ⟨h, hth⟩
    · obtain ⟨f₀, -, hwk⟩ := Nested.walk_walked hw
      rw [h, hcons] at hwk
      cases hwk with
      | stop => simp [Cursor.site, SyncCut.declareThreads] at hsite
      | step h1 h2 =>
        refine ⟨?_, h2.leaves⟩
        have hl := stmtFx_assign_integer h1
        have hk := h2.names.lookup (k22Low1_noThreads cfg clearCfg tx)
        simp only [SyncCut.threadsOf, hk, hl]
        rfl
    · refine ⟨?_, h.trans (Nested.walk_leaves hw)⟩
      rw [Nested.walk_threadsOf hw fun hm => k22Low1_noThreads cfg clearCfg tx (h.rebindsList _ hm)]
      exact hth
  have hs : s = Cursor.syncThreads := by
    simp only [k22OtherSite, hsite, Bool.true_and, Bool.not_eq_eq_eq_not, Bool.not_false] at hq
    cases s <;> simp [isSyncS] at hq
    rename_i n args
    cases args with
    | nil => simp at hq; subst hq; rfl
    | cons => simp at hq
  refine ⟨hs, fun th hth => ?_, fun j => ?_⟩
  · rw [key.1] at hth; cases hth; rfl
  · refine ⟨rfl, hsig, tx, .inr ⟨?_, ?_⟩⟩
    · show Leaves _ (if j % 2 = 0 then s :: ss else ss)
      split
      · exact key.2
      · exact key.2.trans (.drop (.refl _))
    · show SyncCut.threadsOf ((SyncCut.phaseName, _) :: g.names) = _
      rw [Cursor.threadsOf_cons]
      exact key.1

/-- UNSIGNED. **`K22RankRound` on every run with the walk premise discharged**: the named premises
are `K22StartPhase` for `k22WalkG`, the two roster premises and the environment premises. -/
theorem genK22C_rankRound_of_walkG (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent}
    (hros : env.roster (k22Phase c) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    (hinit : env.initialCount (k22Phase c) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread c g t → x.threadAgent ∈ members)
    (hstart : K22StartPhase (genLaunchC env σ threads vals cfg clearCfg) c members k22Ph
      (k22WalkG cfg clearCfg)) :
    K22RankRound (genLaunchC env σ threads vals cfg clearCfg) f.history c members :=
  genK22C_rankRound_of_walk env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit hm
    (k22WalkG cfg clearCfg) hstart (k22WalkSync_of_walkFacts threads cfg clearCfg)
    (k22WalkG_noLoopHide cfg clearCfg)

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
namespace VeriTile.Bench.TileScaleDeepEPV1.K22Lowering
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open private lowerStmt lowerBody lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout (genBodyC genBodyC_cons txStmt k22LowBody
  genBodyC_rest_noQuery)
open VeriTile.Bench.TileScaleDeepEPV1.Layout (K22BarrierCfg)

/-- **Every successful start cursor of `genLaunchC`'s body** is `Cursor.start` of the frame on the
lowered body at some coordinate `tx` (a failing `T.get_thread_binding()` refuses the start). -/
theorem k22_initialCursor_ok (a : ScaleArgs) (σ : DistState) (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) {p : Cursor}
    (h : a.initialCursor σ (genBodyC cfg clearCfg) [] none = .ok p) :
    ∃ f tx, a.toExecFrame σ none = .ok f ∧ p = Cursor.start f (k22LowBody cfg clearCfg tx) [] := by
  cases hq : evalQueryNat a `T.get_thread_binding none with
  | ok tx =>
    rw [genBodyC_cons, txStmt, initialCursor_txHead a σ 256 _ (genBodyC_rest_noQuery cfg clearCfg) hq] at h
    cases hf : a.toExecFrame σ none with
    | error e => simp [hf, Functor.map, Except.map] at h
    | ok f =>
      simp only [hf, Functor.map, Except.map, Except.ok.injEq] at h
      exact ⟨f, tx, rfl, h.symm⟩
  | error e =>
    have h0 : stmtNoQuery (SyncCut.declareThreads 256) = Bool.true := by
      simp [stmtNoQuery, SyncCut.declareThreads, placeNoQuery, hasScaleQuery]
    have hb : ∃ e', lowerBody a (genBodyC cfg clearCfg) = .error e' := by
      rw [genBodyC_cons]
      simp only [lowerBody, lowerStmt_pure a _ h0, txStmt, lowerStmt,
        lowerPlace_pure a (.variable `tx) rfl]
      rw [lowerScaleQueries.eq_def]
      simp [isScaleScalarQuery, hq, bind, Except.bind]
    obtain ⟨e', he'⟩ := hb
    unfold ScaleArgs.initialCursor at h
    rw [he'] at h
    cases hf : a.toExecFrame σ none <;> simp [hf, bind, Except.bind] at h
end VeriTile.Bench.TileScaleDeepEPV1.K22Lowering

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout

theorem k22_toExecFrame_names {a : ScaleArgs} {σ : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrame σ fl = .ok f) :
    f.names = a.binders.zip (a.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i)) ++
      a.tensors := by
  unfold ScaleArgs.toExecFrame at h
  split at h
  · cases h
  · split at h
    · cases h
    · cases h; rfl

theorem k22_lookup_mem {l : List (Name × Expr.Scalar)} {n : Name} {v : Expr.Scalar}
    (h : l.lookup n = some v) : (n, v) ∈ l := by
  induction l with
  | nil => simp at h
  | cons q qs ih =>
    obtain ⟨m, w⟩ := q
    by_cases hm : n = m
    · subst hm
      simp [List.lookup] at h
      subst h
      exact List.mem_cons_self
    · have hne : (n == m) = Bool.false := beq_false_of_ne hm
      simp only [List.lookup, hne] at h
      exact List.mem_cons_of_mem _ (ih h)

/-- **The start phase is 0 or undefined** when no grid binder is the phase name: the coordinates
then miss it, and a tensor binding is a region. -/
theorem k22_startFrame_phase {a : ScaleArgs} {σ : DistState} {f : Expr.Frame}
    (h : a.toExecFrame σ none = .ok f) (hb : SyncCut.phaseName ∉ a.binders) :
    (SyncCut.phaseOf f.names).toOption = some 0 ∨ (SyncCut.phaseOf f.names).toOption = none := by
  cases hl : f.names.lookup SyncCut.phaseName with
  | none => left; simp [SyncCut.phaseOf, hl, Except.toOption]
  | some v =>
    right
    have hm := k22_lookup_mem hl
    rw [k22_toExecFrame_names h, List.mem_append] at hm
    rcases hm with hz | ht
    · exact absurd (List.of_mem_zip hz).1 hb
    · have hr := (ScaleArgs.toExecFrame_spec h).1.tensors_regions _ ht
      cases v <;>
        first
        | (simp [ScaleArgs.isRegionEntry] at hr; done)
        | simp [SyncCut.phaseOf, hl, Except.toOption]

/-- UNSIGNED. **Counter-statement to the phase-0 clause without the binder premise**: a grid
binder named `SyncCut.phaseName` sets the start phase to the block coordinate `k`, so for `k ≠ 0`
a member starts at a defined phase other than 0. -/
theorem k22_startFrame_phase_binder {a : ScaleArgs} {σ : DistState} {f : Expr.Frame}
    (h : a.toExecFrame σ none = .ok f) (hb : a.binders = [SyncCut.phaseName]) {k : Nat}
    (hp : a.cta.pid = [k]) : SyncCut.phaseOf f.names = .ok k := by
  rw [k22_toExecFrame_names h, hb, hp]
  simp [SyncCut.phaseOf]

/-- UNSIGNED candidate premise (coordinator tier-A decision on #2944's review). **No participant's
grid binder is the reserved barrier-phase name.** `ScaleArgs.valid` admits a binder named
`SyncCut.phaseName`, and then the thread starts at its block coordinate as phase
(`k22_startFrame_phase_binder`). A front-end refusal of reserved names as binders would discharge
it. Only the phase name is needed here: `k22WalkSync_of_walkFacts` already covers the thread-count
name. -/
def K22NoReservedBinder (threads : Agent → Option ScaleArgs) : Prop :=
  ∀ x : ScaleArgs, threads x.threadAgent = some x → SyncCut.phaseName ∉ x.binders

/-- UNSIGNED (round 8, after #2955). **A start frame excludes the reserved binder**: a frame
exists only for valid arguments, and (#2804 P11) `ScaleArgs.valid` refuses reserved internal names,
`SyncCut.phaseName` among them, as grid binders. -/
theorem k22_phase_not_binder {a : ScaleArgs} {σ : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrame σ fl = .ok f) : SyncCut.phaseName ∉ a.binders := by
  have hv : a.valid = Bool.true := by
    cases hv : a.valid with
    | «false» => simp [ScaleArgs.toExecFrame, hv] at h
    | «true» => rfl
  exact ScaleArgs.not_mem_binders_of_reserved ((ScaleArgs.valid_iff a).1 hv)
    phaseName_isLoweringName

/-- UNSIGNED (round 8). `K22NoReservedBinder` from valid participant arguments
(`noReservedBinder_of_valid`, #2955). The run-level theorems no longer need it. -/
theorem k22NoReservedBinder_of_valid {threads : Agent → Option ScaleArgs}
    (hv : ∀ x : ScaleArgs, threads x.threadAgent = some x → x.valid = Bool.true) :
    K22NoReservedBinder threads :=
  noReservedBinder_of_valid hv

/-! ### Round 19: the bound start frame (#2804 P9)

Since round 40 of writer 1, `genLaunchC` is under `Scale.bindLaunch`, so a participant starts at
`ScaleArgs.toExecFrameBound`: the frame of `ScaleArgs.toExecFrame` with the integer captures
`ScaleArgs.boundConsts` after its names, and fixed. The lemmas below move the start-frame facts of
this file to that frame. A bound capture is an integer under a name that is not a lowering name,
so it binds no region and not the phase name. -/

/-- UNSIGNED helper (round 19). The bound start frame's names: the grid coordinates, the tensors,
then the bound captures. -/
theorem k22_toExecFrameBound_names {a : ScaleArgs} {σ : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrameBound σ fl = .ok f) :
    f.names = a.binders.zip (a.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i)) ++
      a.tensors ++ a.boundConsts := by
  obtain ⟨f', hf', hn, -⟩ := toExecFrameBound_spec h
  rw [hn, k22_toExecFrame_names hf']

/-- UNSIGNED helper (round 19). A bound capture is an integer under a name that is not a lowering
name. -/
theorem k22_mem_boundConsts {a : ScaleArgs} {n : Name} {v : Expr.Scalar}
    (h : (n, v) ∈ a.boundConsts) : (∃ i, v = .integer i) ∧ isLoweringName n = Bool.false := by
  simp only [ScaleArgs.boundConsts, List.mem_filter] at h
  obtain ⟨-, hq⟩ := h
  cases v <;> simp_all [isBoundConst]

/-- UNSIGNED helper (round 19). A lookup in an appended list. -/
theorem k22_lookup_append {xs ys : List (Name × Expr.Scalar)} {k : Name} :
    (xs ++ ys).lookup k = (xs.lookup k).or (ys.lookup k) := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨m, w⟩ := p
    simp only [List.cons_append, List.lookup]
    cases (k == m) <;> simp [ih]

/-- UNSIGNED helper (round 19). The bound captures do not bind a lowering name. -/
theorem k22_boundConsts_lookup_lowering {a : ScaleArgs} {n : Name}
    (hn : isLoweringName n = Bool.true) : a.boundConsts.lookup n = none := by
  cases hl : a.boundConsts.lookup n with
  | none => rfl
  | some v =>
    have h := (k22_mem_boundConsts (k22_lookup_mem hl)).2
    rw [hn] at h
    cases h

/-- UNSIGNED helper (round 19). The bound captures do not bind a name that has no capture. -/
theorem k22_boundConsts_lookup_none {a : ScaleArgs} {n : Name} (h : a.consts.lookup n = none) :
    a.boundConsts.lookup n = none := by
  cases hl : a.boundConsts.lookup n with
  | none => rfl
  | some v =>
    have hm := k22_lookup_mem hl
    simp only [ScaleArgs.boundConsts, List.mem_filter] at hm
    exact absurd h (lookup_ne_none_of_mem hm.1)

/-- UNSIGNED (round 19, #2804 P9). **`k22_startFrame_phase` on the bound start frame**: the start
phase is 0 or undefined. The phase name is a lowering name, so no bound capture binds it, and
valid arguments refuse it as a grid binder (`k22_phase_not_binder`). -/
theorem k22_startFrameBound_phase {a : ScaleArgs} {σ : DistState} {f : Expr.Frame}
    (h : a.toExecFrameBound σ none = .ok f) :
    (SyncCut.phaseOf f.names).toOption = some 0 ∨ (SyncCut.phaseOf f.names).toOption = none := by
  obtain ⟨f', hf', hn, -⟩ := toExecFrameBound_spec h
  have he : SyncCut.phaseOf f.names = SyncCut.phaseOf f'.names := by
    unfold SyncCut.phaseOf
    rw [hn, k22_lookup_append, k22_boundConsts_lookup_lowering phaseName_isLoweringName]
    cases f'.names.lookup SyncCut.phaseName <;> rfl
  rw [he]
  exact k22_startFrame_phase hf' (k22_phase_not_binder hf')

/-- UNSIGNED helper (round 22). A list none of whose keys is `n` does not bind `n`. -/
theorem k22_lookup_none_of_keys {l : List (Name × Expr.Scalar)} {n : Name}
    (h : ∀ x ∈ l, x.1 ≠ n) : l.lookup n = none := by
  induction l with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨m, w⟩ := p
    have hm : (n == m) = Bool.false := beq_false_of_ne fun e => h (m, w) (by simp) e.symm
    simp only [List.lookup, hm]
    exact ih fun x hx => h x (by simp [hx])

/-- UNSIGNED helper (round 22, #2804 P16). The launch dimensions of `genProgram` bind only
`num_tokens`. -/
theorem k22_launchDims_keys (cfg : K22BarrierCfg) (vals : List (Name × Int)) :
    ∀ x ∈ (genProgram cfg).launchDims vals, x.1 = `num_tokens := fun x hx => by
  obtain ⟨m, hm, hdv⟩ := List.mem_filterMap.1 hx
  rw [genProgram_dynamicDims, List.mem_singleton] at hm
  subst hm; exact dimValue_fst hdv

/-- UNSIGNED helper (round 22, #2804 P16). On the dynamic start frame of `genProgram`, a name other
than `num_tokens` looks up as on the bound frame. -/
theorem k22Dyn_lookup_ne {cfg : K22BarrierCfg} {vals : List (Name × Int)} {a : ScaleArgs}
    {s : DistState} {fl : Option Expr.Floats} {g : Expr.Frame}
    (h : a.toExecFrameDyn ((genProgram cfg).launchDims vals) s fl = .ok g) :
    ∃ f, a.toExecFrameBound s fl = .ok f ∧
      ∀ {n : Name}, n ≠ `num_tokens → g.names.lookup n = f.names.lookup n := by
  obtain ⟨f, hf, hn, -⟩ := toExecFrameDyn_spec h
  refine ⟨f, hf, fun {n} hne => ?_⟩
  have hd : ((genProgram cfg).launchDims vals).lookup n = none :=
    k22_lookup_none_of_keys fun x hx e => hne (e.symm.trans (k22_launchDims_keys cfg vals x hx))
  rw [hn, k22_lookup_append, hd]
  cases f.names.lookup n <;> rfl

/-- UNSIGNED helper (round 22, #2804 P16). `k22_startFrameBound_phase` on the dynamic start frame of
`genProgram`: the launch dimensions bind only `num_tokens`, not the phase name. -/
theorem k22_startFrameDyn_phase {a : ScaleArgs} {σ : DistState} {f : Expr.Frame}
    {cfg : K22BarrierCfg} {vals : List (Name × Int)}
    (h : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f) :
    (SyncCut.phaseOf f.names).toOption = some 0 ∨ (SyncCut.phaseOf f.names).toOption = none := by
  obtain ⟨fb, hfb, hne⟩ := k22Dyn_lookup_ne h
  have he : SyncCut.phaseOf f.names = SyncCut.phaseOf fb.names := by
    unfold SyncCut.phaseOf
    rw [hne (by decide)]
  rw [he]
  exact k22_startFrameBound_phase hfb

/-- UNSIGNED helper (round 19, #2804 P9). **Every start state of `genLaunchC`** is an error cursor
or, for a participant `x`, the start cursor on the lowered body at some coordinate `tx` over the
bound start frame `ScaleArgs.toExecFrameBound`. It replaces the unfolding of the launch's start in
`genK22C_startPhase` and `genK22C_topkG_start`. -/
theorem genLaunchC_start_cases (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {a : Agent} {pc : Except String Cursor}
    (hs : (genLaunchC env σ threads vals cfg clearCfg).start a = some pc) :
    (∃ e, pc = .error e) ∨ ∃ x f tx, threads a = some x ∧ a = x.threadAgent ∧
      x.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f ∧
      pc = .ok (Cursor.start f (k22LowBody cfg clearCfg tx) []) := by
  simp only [genLaunchC, Scale.bindLaunchDims] at hs
  cases h0 : (Nested.threadLaunchAtCells k22Plan env σ threads (genLowered cfg).allocs
      (genBodyC cfg clearCfg) []).start a with
  | none => rw [h0] at hs; cases hs
  | some pc0 =>
    rw [h0] at hs
    simp only [Option.map_some, Option.some.injEq] at hs
    subst hs
    have hcase : (∃ e, pc0 = .error e) ∨ ∃ x f tx, threads a = some x ∧ a = x.threadAgent ∧
        x.toExecFrame σ none = .ok f ∧
        pc0 = .ok (Cursor.start f (k22LowBody cfg clearCfg tx) []) := by
      simp only [Nested.threadLaunchAtCells] at h0
      split at h0
      · cases hx : threads a with
        | none => simp [hx] at h0
        | some x =>
          simp only [hx, Option.map_some, Option.some.injEq] at h0
          subst h0
          split
          · next hax =>
            subst hax
            rw [WarpShuffle.generatedStart_none (genBodyC_noWarp cfg clearCfg)]
            cases hi : x.initialCursor σ (genBodyC cfg clearCfg) [] none with
            | error e => exact .inl ⟨e, rfl⟩
            | ok p =>
              obtain ⟨f, tx, hf, rfl⟩ := K22Lowering.k22_initialCursor_ok x σ cfg clearCfg hi
              exact .inr ⟨x, f, tx, rfl, rfl, hf, rfl⟩
          · exact .inl ⟨_, rfl⟩
      · cases hx : threads a with
        | none => simp [hx] at h0
        | some x =>
          simp only [hx, Option.map_some, Option.some.injEq] at h0
          subst h0
          exact .inl ⟨_, rfl⟩
    rcases hcase with ⟨e, rfl⟩ | ⟨x, f, tx, hx, rfl, hf, rfl⟩
    · left
      cases threads a <;> exact ⟨e, rfl⟩
    · right
      refine ⟨x, ?fr, tx, hx, rfl, ?h1, ?h2⟩
      case h1 =>
        unfold ScaleArgs.toExecFrameDyn ScaleArgs.toExecFrameBound
        rw [hf]
        exact rfl
      case h2 =>
        rw [hx]
        rfl

/-- UNSIGNED. **`K22StartPhase` for `k22WalkG` on the generated launch.** Since round 8 it needs no
binder premise: a participant's start frame exists only for valid arguments, whose grid binders
avoid the internal phase name (`k22_phase_not_binder`). A refused start (failed cell check, identity mismatch, invalid
arguments or a failed query) is an `.error` cursor, in `k22WalkG` with an undefined phase. -/
theorem genK22C_startPhase (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {c : Cta} {members : List Agent} :
    K22StartPhase (genLaunchC env σ threads vals cfg clearCfg) c members k22Ph
      (k22WalkG cfg clearCfg) := by
  intro a pc hs
  rcases genLaunchC_start_cases env σ threads (vals := vals) cfg clearCfg hs with ⟨e, rfl⟩ | ⟨x, f, tx, -, -, hf, rfl⟩
  · exact ⟨trivial, fun _ => .inr rfl⟩
  · exact ⟨⟨rfl, rfl, tx, .inl rfl⟩, fun _ => k22_startFrameDyn_phase hf⟩

/-- UNSIGNED. **`K22RankRound` on every run of the generated launch, with both run-level premises
discharged.** The remaining premises are the roster and the environment (the binder premise is
discharged by `k22_phase_not_binder` since round 8). -/
theorem genK22C_rankRound_generated (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent}
    (hros : env.roster (k22Phase c) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    (hinit : env.initialCount (k22Phase c) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread c g t → x.threadAgent ∈ members) :
    K22RankRound (genLaunchC env σ threads vals cfg clearCfg) f.history c members :=
  genK22C_rankRound_of_walkG env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit hm
    (genK22C_startPhase env σ threads (vals := vals) cfg clearCfg)

/-- UNSIGNED. **Run-level DRF of the rank segment and its clear barrier on the generated launch**:
`genK22C_rankRound_noRace` on the history of every run of `genLaunchC`, with `K22RankRound`
discharged by `genK22C_rankRound_generated`. The class of the pair (`hcls`) is still a premise. -/
theorem genK22C_run_noRace (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {tx tx' g g' : Nat} (hb : L.smBegin ≤ bx) (htx : tx < 256) (htx' : tx' < 256)
    (hne : tx ≠ tx') (cw cw' : Worker)
    (hth : cw.thread = some (g, tx)) (hth' : cw'.thread = some (g', tx'))
    (hcta : cw.cta = Layout.layoutCta rank bx) (hcta' : cw'.cta = Layout.layoutCta rank bx)
    (hctx : cw.allocs = k22Allocs) (hctx' : cw'.allocs = k22Allocs) (ha : AllocsScoped cw)
    (ha' : AllocsScoped cw') (hAm : cw.agent ∈ members) (hBm : cw'.agent ∈ members)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : f.history[i]? = some x)
    (hy : f.history[j]? = some y)
    (hpx : x.program? = some cw.agent) (hpy : y.program? = some cw'.agent)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode} (hax : x.access p k m)
    (hay : y.access p k' m') (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hcls : (BeforeRound f.history (Layout.layoutCta rank bx) cw.agent 0 i ∧
        AfterRound f.history (Layout.layoutCta rank bx) cw'.agent 0 j ∧
        K22SegOcc cfg clearCfg L rank bx tx' cw' y) ∨
      (AfterRound f.history (Layout.layoutCta rank bx) cw.agent 0 i ∧
        K22SegOcc cfg clearCfg L rank bx tx cw x ∧
        BeforeRound f.history (Layout.layoutCta rank bx) cw'.agent 0 j) ∨
      (K22SegOcc cfg clearCfg L rank bx tx cw x ∧ K22SegOcc cfg clearCfg L rank bx tx' cw' y)) :
    HB (genLaunchC env σ threads vals cfg clearCfg) f.history p i j :=
  genK22C_rankRound_noRace cfg clearCfg h hr L rank h256 h8
    (genK22C_rankRound_generated env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit hm)
    hb htx htx' hne cw cw' hth hth' hcta hcta' hctx hctx' ha ha' hAm hBm hij hx hy hpx hpy hax hay
    hwr hcls

/-- UNSIGNED. **The DL-85 rank barrier orders the rank segment and the reductions after it, on the
generated launch**: `genK22C_rankRound1_noRace` on the history of every run of `genLaunchC`, with
`K22RankRound` discharged. The class of the pair is still a premise. -/
theorem genK22C_run1_noRace (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)}
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {tx tx' : Nat} (cw cw' : Worker) (hAm : cw.agent ∈ members) (hBm : cw'.agent ∈ members)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : f.history[i]? = some x)
    (hy : f.history[j]? = some y) (hpx : x.program? = some cw.agent)
    (hpy : y.program? = some cw'.agent) (p : Addr)
    (hcls : (K22SegOcc cfg clearCfg L rank bx tx cw x ∧
        BeforeRound f.history (Layout.layoutCta rank bx) cw.agent 1 i ∧
        AfterRound f.history (Layout.layoutCta rank bx) cw'.agent 1 j) ∨
      (AfterRound f.history (Layout.layoutCta rank bx) cw.agent 1 i ∧
        K22SegOcc cfg clearCfg L rank bx tx' cw' y ∧
        BeforeRound f.history (Layout.layoutCta rank bx) cw'.agent 1 j)) :
    HB (genLaunchC env σ threads vals cfg clearCfg) f.history p i j :=
  genK22C_rankRound1_noRace cfg clearCfg L rank
    (genK22C_rankRound_generated env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit hm)
    cw cw' hAm hBm hij hx hy hpx hpy p hcls


/-! ## 20. The head scalars carried to the rank segment (round 7, writer 1's join)

Writer 1's join (#2597 comment 8074795895), landed here with its `genK22C_var_frame_barrier`
hypothesis discharged: thread `a`'s first step from its start cursor runs the head segment
`DL:78–120` (`genK22C_clearBarrier_segMem`); along a later stretch in which `a` owns only its
barrier halves, a head scalar bound to its `int32` cell reads in the later memory as in the head
walk's end frame `g3`. `genK22C_seg_scalar_join_rank` instantiates it at `rank_begin_idx` and
`rank_end_idx`. -/

/-- UNSIGNED. **The join, from the start cursor** (writer 1 round 24). Thread `a`'s first step
`hstep` from its start cursor `p` in `s0` (the head segment `DL:78–120`) ends in `s`. Along a
later stretch `r` from `s` to `u` the thread owns only its barrier halves. At the resumed cursor
`p2` of the clear barrier (`genK22C_clearBarrier_resume_names`), a head scalar `n` (bound in `g3`
to its `int32` cell, with storage `n.toString`) read in `u.mem` evaluates as in `g3`. -/
theorem genK22C_seg_scalar_join_run (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    {s0 s u : Config (Except String Cursor)} {cs : Schedule} {p : Cursor}
    (hpc : s0.pc a.threadAgent = some (.ready (.ok p))) {g t tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (hag : a.worker.agent = .thread a.worker.cta g t) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s0.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx a.worker (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (h3 : (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g2 = .ok g3)
    (hn : SyncCut.threadsOf g3.names = .ok 256) (hk : SyncCut.phaseOf g3.names = .ok 0)
    (hstep : step (genLaunchC env σ threads vals cfg clearCfg) s0 (.agent a.threadAgent) s)
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u)
    (htid : a.worker.tid = some t)
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext,
      (∀ g', o.owner ≠ .thread a.worker.cta g' t) ∨
        ∃ e k, o = .issued (.thread a.worker.cta g t) e ∧ e.event = SyncCut.half a.worker.cta 256 k)
    {n : Name} (hstn : a.worker.storage n = n.toString) (hnp : (n == SyncCut.phaseName) = Bool.false)
    {p2 : Cursor}
    (hnames : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (hfl : p2.floats = g3.floats)
    (hl : g3.names.lookup n = some (.region (k22Var a.worker n))) :
    Expr.eval (p2.frame u.mem) (sc n) = Expr.eval g3 (sc n) := by
  have e0 : ({ (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } : Addr) =
      { (k22Var a.worker n).base with offset := 0 } := by
    simp [k22Var, Allocation.addr]
  have hs : s.mem = g3.memory :=
    genK22C_clearBarrier_segMem env σ threads (vals := vals) cfg clearCfg h he hr hth hpc htodo hsig hpend hterm
      hag (by rw [hsig, htodo]; exact k22Low_noLoopHide cfg clearCfg tx) h1 hg1 h2 hg2 h3 hn hk hstep
  refine eval_sc_cell0 hl rfl ?_ hfl ?_
  · show p2.names.lookup n = _
    rw [hnames, lookup_cons_ne hnp, lookup_cons_ne hnp]
  · rw [e0, hs.symm]
    exact genK22C_var_frame_barrier env σ threads (vals := vals) cfg clearCfg r htid hnt hstn

/-- UNSIGNED. **The join at the two rank-range scalars**: `genK22C_seg_scalar_join_run` at
`rank_begin_idx` and `rank_end_idx`; neither is the reserved phase name. -/
theorem genK22C_seg_scalar_join_rank (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    {s0 s u : Config (Except String Cursor)} {cs : Schedule} {p : Cursor}
    (hpc : s0.pc a.threadAgent = some (.ready (.ok p))) {g t tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (hag : a.worker.agent = .thread a.worker.cta g t) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s0.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx a.worker (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (h3 : (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g2 = .ok g3)
    (hn : SyncCut.threadsOf g3.names = .ok 256) (hk : SyncCut.phaseOf g3.names = .ok 0)
    (hstep : step (genLaunchC env σ threads vals cfg clearCfg) s0 (.agent a.threadAgent) s)
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u)
    (htid : a.worker.tid = some t)
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext,
      (∀ g', o.owner ≠ .thread a.worker.cta g' t) ∨
        ∃ e k, o = .issued (.thread a.worker.cta g t) e ∧ e.event = SyncCut.half a.worker.cta 256 k)
    (hsb : a.worker.storage `rank_begin_idx = (`rank_begin_idx : Name).toString)
    (hse : a.worker.storage `rank_end_idx = (`rank_end_idx : Name).toString)
    {p2 : Cursor}
    (hnames : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (hfl : p2.floats = g3.floats)
    (hlb : g3.names.lookup `rank_begin_idx = some (.region (k22Var a.worker `rank_begin_idx)))
    (hle : g3.names.lookup `rank_end_idx = some (.region (k22Var a.worker `rank_end_idx))) :
    Expr.eval (p2.frame u.mem) (sc `rank_begin_idx) = Expr.eval g3 (sc `rank_begin_idx) ∧
      Expr.eval (p2.frame u.mem) (sc `rank_end_idx) = Expr.eval g3 (sc `rank_end_idx) :=
  ⟨genK22C_seg_scalar_join_run env σ threads (vals := vals) cfg clearCfg h he hr hth hpc htodo hsig hpend hterm
      hag h1 hg1 h2 hg2 h3 hn hk hstep r htid hnt hsb (by decide) hnames hfl hlb,
    genK22C_seg_scalar_join_run env σ threads (vals := vals) cfg clearCfg h he hr hth hpc htodo hsig hpend hterm
      hag h1 hg1 h2 hg2 h3 hn hk hstep r htid hnt hse (by decide) hnames hfl hle⟩


/-! ## 21. A cell kept along every run, from a per-cursor premise (round 7, `hcells`)

The premise `hcells` of writer 1's `genK22C_segExtra_launch` says that the `topk_idx` cells at
the rank segment start are those of the start frame. On a run of `genLaunchC` from `σ`, the start
frame of `ScaleArgs.toExecFrame σ` has memory `σ`, so `hcells` is "the `topk_idx` cells are
unchanged along the run". `run_cell_keep` gives this for any launch and cell `p` from a cursor
invariant `G` (`CellKeepCut`): every segment from a state in `G` keeps `p`, every group a state in
`G` emits accesses no cell and initiates no transfer, and its continuations are in `G`. Then no
transfer is ever pending, so no delivery happens. For `genLaunchC` (`genK22C_cellKeepCut`), the
group part follows from `K22WalkSync` (the only cut is the F5 barrier, whose half accesses no
cell), and the segment part is the named per-cursor premise `K22WalkKeeps`: the walk of a
participant from a cursor in `G` keeps `p`. `genK22C_topk_hcells` is `hcells` on every run. -/

/-- The cell-frame invariant of one agent's program counter. -/
def KeepAgent {P : Type} (G : P → Prop) : Option (Dist.Cursor P) → Prop
  | some (.ready pc) => G pc
  | some (.waiting h t k) => (∀ x ∈ h :: t, (∀ kd q m, (kd, q, m) ∉ x.event.accesses) ∧
      ∀ tf, x.event ≠ .initiate tf) ∧ ∀ vs, G (k vs)
  | none => True

/-- The cell-frame configuration invariant: nothing pending, every agent in `KeepAgent G`. -/
def KeepInv {P : Type} (G : P → Prop) (s : Config P) : Prop :=
  s.pending = [] ∧ ∀ a, KeepAgent G (s.pc a)

/-- UNSIGNED. **The per-state premise of the cell frame** for cell `p` and cursor invariant `G`. -/
def CellKeepCut {P : Type} (l : Launch P) (p : Addr) (G : P → Prop) : Prop :=
  (∀ a pc σ σ', G pc → ((l.program a).segment pc).run σ = some σ' → σ'.cell p = σ.cell p) ∧
  ∀ a pc σ h t k, G pc → (l.program a).next pc σ = .emitGroup h t k →
    (∀ x ∈ h :: t, (∀ kd q m, (kd, q, m) ∉ x.event.accesses) ∧ ∀ tf, x.event ≠ .initiate tf) ∧
      ∀ vs, G (k vs)

theorem keepInv_step {P : Type} {l : Launch P} {s u : Config P} {ch : Choice} (mv : step l s ch u)
    {p : Addr} {G : P → Prop} (hc : CellKeepCut l p G) (hi : KeepInv G s) :
    KeepInv G u ∧ u.mem.cell p = s.mem.cell p := by
  obtain ⟨hP, hA⟩ := hi
  cases mv with
  | @segment a pc seg mem atPC code _ _ success =>
    have ha := hA a
    rw [atPC] at ha
    refine ⟨⟨hP, fun b => ?_⟩, ?_⟩
    · show KeepAgent G (Function.update s.pc a (((l.program a).next pc s.mem).cursor) b)
      by_cases hb : b = a
      · subst hb
        rw [Function.update_self]
        cases e : (l.program b).next pc s.mem with
        | finish => simp [Next.cursor, KeepAgent]
        | emitGroup h t k => exact hc.2 b pc s.mem h t k ha e
      · rw [Function.update_of_ne hb]; exact hA b
    · subst code; exact hc.1 a pc _ _ ha success
  | @fire a h t k final values atPC _ events =>
    have ha := hA a
    rw [atPC] at ha
    obtain ⟨hx, hG⟩ := ha
    refine ⟨⟨List.eq_nil_iff_forall_not_mem.2 fun o ho => ?_, fun b => ?_⟩, ?_⟩
    · rcases fireGroup_pending events o ho with h1 | ⟨x, hx', he⟩
      · change o ∈ s.pending at h1
        rw [hP] at h1
        cases h1
      · exact (hx x hx').2 _ he
    · show KeepAgent G (Function.update s.pc a _ b)
      by_cases hb : b = a
      · subst hb; simp only [Function.update_self, KeepAgent]; exact hG values
      · rw [Function.update_of_ne hb]; exact hA b
    · exact fireGroup_cell_frame events fun x hx' kd m hk => (hx x hx').1 kd p m hk
  | deliver outstanding =>
    rw [hP] at outstanding
    simp at outstanding

theorem keepInv_run {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule} (r : Run l s cs u)
    {p : Addr} {G : P → Prop} (hc : CellKeepCut l p G) :
    KeepInv G s → KeepInv G u ∧ u.mem.cell p = s.mem.cell p := by
  induction r with
  | nil => exact fun hi => ⟨hi, rfl⟩
  | cons first _ ih =>
    intro hi
    obtain ⟨h1, e1⟩ := keepInv_step first hc hi
    obtain ⟨h2, e2⟩ := ih h1
    exact ⟨h2, e2.trans e1⟩

theorem keepInv_initial {P : Type} (l : Launch P) (σ : DistState) {G : P → Prop}
    (hs : ∀ a pc, l.start a = some pc → G pc) : KeepInv G (l.initial σ) := by
  refine ⟨by simp [Launch.initial], fun a => ?_⟩
  cases e : l.start a with
  | none => simp [Launch.initial, e, KeepAgent]
  | some pc =>
    simp only [Launch.initial, e, Option.map_some, KeepAgent]
    exact hs a pc e

/-- UNSIGNED. **A cell kept along every run** of any launch, from the per-state premise. -/
theorem run_cell_keep {P : Type} {l : Launch P} {σ : DistState} {cs : Schedule} {u : Config P}
    (r : Run l (l.initial σ) cs u) {p : Addr} {G : P → Prop}
    (hs : ∀ a pc, l.start a = some pc → G pc) (hc : CellKeepCut l p G) :
    u.mem.cell p = σ.cell p :=
  (keepInv_run r hc (keepInv_initial l σ hs)).2

/-- UNSIGNED candidate premise. **The per-cursor cell premise**: from every cursor in `G`, the walk
of a participant (with its library) ends in a frame whose memory keeps cell `p`. -/
def K22WalkKeeps (threads : Agent → Option ScaleArgs) (G : Except String Cursor → Prop) (p : Addr) :
    Prop :=
  ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ q σ' g r, G (.ok q) →
    (Nested.walk x.worker x.signalRegion q
      (Ops.threadLibraryAt x.worker.mode x.worker.support x.worker.rounding k22Plan)).run
        (q.frame σ') = .ok (g, r) → g.memory.cell p = σ'.cell p

/-- A segment of `genLaunchC` from a cursor in `G` keeps `p`, under `K22WalkKeeps`. -/
theorem genK22C_seg_keep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {G : Except String Cursor → Prop} {p : Addr} (hk : K22WalkKeeps threads G p)
    (hl : K22NoLoopHide G) (a : Agent) (pc : Except String Cursor) (σ1 σ2 : DistState) (hG : G pc)
    (hrun : (((genLaunchC env σ threads vals cfg clearCfg).program a).segment pc).run σ1 = some σ2) :
    σ2.cell p = σ1.cell p := by
  by_cases hpart : ∃ x, threads a = some x ∧ a = x.threadAgent
  · obtain ⟨x, hx, rfl⟩ := hpart
    cases pc with
    | error e =>
      rw [genLaunchC_program hx] at hrun
      simp [Unroll.program] at hrun
    | ok q =>
      rw [(genLaunchC_program_nested hx (.inl (hl q hG))).1] at hrun
      simp only [Nested.program, Fx.segment, Walk.fx] at hrun
      change (Prod.fst <$> (Nested.walk x.worker x.signalRegion q
        (Ops.threadLibraryAt x.worker.mode x.worker.support x.worker.rounding k22Plan)).run
          (q.frame σ1)).toOption.map (·.memory) = _ at hrun
      cases hwr : (Nested.walk x.worker x.signalRegion q
          (Ops.threadLibraryAt x.worker.mode x.worker.support x.worker.rounding k22Plan)).run
            (q.frame σ1) with
      | error e => simp [hwr, Functor.map, Except.map, Except.toOption] at hrun
      | ok fr =>
        rw [hwr] at hrun
        simp only [Functor.map, Except.map, Except.toOption, Option.map_some,
          Option.some.injEq] at hrun
        subst hrun
        exact hk x hx q σ1 fr.1 fr.2 hG hwr
  · simp only [genLaunchC, Scale.bindLaunchDims_program, Nested.threadLaunchAtCells, Nested.threadLaunchAt,
      Unroll.threadLaunchLib] at hrun
    split at hrun
    · next x hx =>
      split at hrun
      · next hax => exact absurd ⟨x, hx, hax⟩ hpart
      · exact nomatch hrun
    · exact nomatch hrun

/-- UNSIGNED. **The per-state premise of the cell frame on `genLaunchC`**, from `K22WalkSync`
and `K22WalkKeeps`. -/
theorem genK22C_cellKeepCut (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {G : Except String Cursor → Prop} (hw : K22WalkSync threads G) {p : Addr}
    (hk : K22WalkKeeps threads G p) (hl : K22NoLoopHide G) :
    CellKeepCut (genLaunchC env σ threads vals cfg clearCfg) p G := by
  refine ⟨fun a pc σ1 σ2 hG hrun =>
    genK22C_seg_keep env σ threads (vals := vals) cfg clearCfg hk hl a pc σ1 σ2 hG hrun,
    fun a pc σ' h t k hG hnext => ?_⟩
  by_cases hpart : ∃ x, threads a = some x ∧ a = x.threadAgent
  · obtain ⟨x, hx, rfl⟩ := hpart
    cases pc with
    | error e =>
      rw [genLaunchC_program hx] at hnext
      simp [Unroll.program, bind, Except.bind, Except.toOption] at hnext
    | ok q =>
      rw [(genLaunchC_program_nested hx (.inl (hl q hG))).2] at hnext
      simp only [Nested.program, bind, Except.bind] at hnext
      cases hwr : (Nested.walk x.worker x.signalRegion q
          (Ops.threadLibraryAt x.worker.mode x.worker.support x.worker.rounding k22Plan)).run
            (q.frame σ') with
      | error e => simp [hwr, Except.toOption] at hnext
      | ok fr =>
        obtain ⟨g, r⟩ := fr
        rw [hwr] at hnext
        obtain ⟨hterm, -, hsync⟩ := hw x hx q σ' g r hG hwr
        have hrest : (Nested.resume q r).rest = r := by
          cases r with
          | nil => rfl
          | cons s ss =>
            simp [Cursor.rest, Nested.resume, Nested.walk_rest_site_lib hwr]
        cases hcut : (Nested.resume q r).cutAfter x.worker x.signalRegion g with
        | error e => simp [hcut, Except.toOption] at hnext
        | ok n =>
          simp only [hcut, Except.toOption, Option.getD_some] at hnext
          subst hnext
          have hterm' : (Nested.resume q r).terminal = none := hterm
          unfold Cursor.cutAfter at hcut
          rw [hterm', hrest] at hcut
          cases r with
          | nil => cases hcut
          | cons s ss =>
            obtain ⟨rfl, -, hG'⟩ := hsync s ss rfl
            simp only at hcut
            rw [Cursor.resolveCut_syncThreads] at hcut
            obtain ⟨c', g', t', th, j, -, -, -, -, he⟩ := Cursor.resolveBlockBarrier_spec hcut
            cases he
            refine ⟨fun y hy => ?_, fun _ => hG' j⟩
            simp only [List.mem_singleton] at hy
            subst hy
            refine ⟨fun kd q' m => ?_, fun tf => half_not_initiate⟩
            unfold SyncCut.half
            split <;> simp [Event.accesses, Bump.accesses, SyncCut.phaseObject]
  · simp only [genLaunchC, Scale.bindLaunchDims_program, Nested.threadLaunchAtCells, Nested.threadLaunchAt,
      Unroll.threadLaunchLib] at hnext
    split at hnext
    · next x hx =>
      split at hnext
      · next hax => exact absurd ⟨x, hx, hax⟩ hpart
      · exact nomatch hnext
    · exact nomatch hnext

theorem k22_toExecFrame_memory {a : ScaleArgs} {σ : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrame σ fl = .ok f) : f.memory = σ := by
  unfold ScaleArgs.toExecFrame at h
  split at h
  · cases h
  · split at h
    · cases h
    · cases h; rfl

/-- UNSIGNED helper (round 19, #2804 P9). The bound start frame's memory is the start memory. -/
theorem k22_toExecFrameBound_memory {a : ScaleArgs} {σ : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrameBound σ fl = .ok f) : f.memory = σ := by
  obtain ⟨f', hf', -, -, hm, -⟩ := toExecFrameBound_spec h
  rw [hm, k22_toExecFrame_memory hf']

/-- UNSIGNED helper (round 22, #2804 P16). The dynamic start frame keeps the launch memory. -/
theorem k22_toExecFrameDyn_memory {a : ScaleArgs} {dims : List (Name × Expr.Scalar)} {σ : DistState}
    {fl : Option Expr.Floats} {f : Expr.Frame} (h : a.toExecFrameDyn dims σ fl = .ok f) :
    f.memory = σ := by
  obtain ⟨g, hg, -, -, hm, -⟩ := toExecFrameDyn_spec h
  rw [hm]; exact k22_toExecFrameBound_memory hg

/-- UNSIGNED. **`hcells` on every run of the generated launch.** On a run of `genLaunchC` from
`σ` to `u`, for a cursor invariant `G` that holds at every start state, under `K22WalkSync` and
`K22WalkKeeps` at every `topk_idx` cell of rank `rank`: the `topk_idx` cells of `u.mem` are those
of any start frame `f0` of `ScaleArgs.toExecFrame σ`. This is the premise `hcells` of
`genK22C_segExtra_launch` at the memory `u.mem`.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_topk_hcells (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {u : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched u)
    {G : Except String Cursor → Prop}
    (hstart : ∀ a pc, (genLaunchC env σ threads vals cfg clearCfg).start a = some pc → G pc)
    (hw : K22WalkSync threads G) (hl : K22NoLoopHide G) (rank : Rank)
    (hk : ∀ o, K22WalkKeeps threads G ⟨.global rank, "topk_idx", o⟩)
    {a : ScaleArgs} {f0 : Expr.Frame} (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) :
    ∀ o, u.mem.cell ⟨.global rank, "topk_idx", o⟩ = f0.memory.cell ⟨.global rank, "topk_idx", o⟩ :=
  fun o => by
    rw [k22_toExecFrameDyn_memory hf0]
    exact run_cell_keep run hstart (genK22C_cellKeepCut env σ threads (vals := vals) cfg clearCfg hw (hk o) hl)


/-! ## 22. `K22WalkKeeps` and `K22WalkSync` for a cursor invariant with a names frame (round 7)

The cursor invariant `k22TopkG p` refines `k22WalkG` for a global cell `p`: the cursor has no
pending write-back, its statements pass `segOkTL k22WriteNames` (writes only to the regions bound
to the body's write targets `k22WriteNames`; `topk_idx` is not one), and every region its names
bind to a write target misses `p`. `segOkT` is the write rule `segOk` widened by the two statement
kinds of the K22 body that `segOk` refuses: any allocation (no allocation form is in global space,
so its region misses `p`) and `T.sync_threads()` (which has no tile contract, so its effect fails).
By the bound calculus (`stmtsFx_boundedT`) and `Fx.Sound.frame`, a walk from a cursor in
`k22TopkG p` keeps `p` and the names frame (`walked_keepT`), so `K22WalkKeeps` and `K22WalkSync`
hold for `k22TopkG p`. The start cursors are in it under one named candidate premise on the launch
arguments, `K22TensorsAvoid`: no write target is bound by `ScaleArgs.tensors` to a region holding
`p`. `genK22C_topk_hcells_generated` is `hcells` on every run with only that premise. -/

/-- The write targets of the K22 body (indexed stores, updates and clears). -/
def k22WriteNames : List Name :=
  [`tokens_per_expert_per_thread, `expert_begin_idx, `expert_end_idx, `expert_idx, `sum,
    `num_tokens_per_expert, `sm_begin, `rank_begin_idx, `rank_end_idx, `tokens_per_rank_per_thread,
    `expert_begin, `expert_end, `is_in_rank, `rank_idx, `is_token_in_rank, `num_tokens_per_rank]

mutual
/-- The write rule `segOk` with allocations of every form and `T.sync_threads()` admitted. -/
def segOkT (Ns : List Name) : Statement → Bool
  | .assign (.variable _) _ => Bool.true
  | .assign (.index n _) _ => Ns.contains n
  | .update (.index n _) _ _ => Ns.contains n
  | .invoke f args =>
    match clearTarget? (.invoke f args) with
    | some n => Ns.contains n
    | none => isSyncS (.invoke f args)
  | .loop _ _ _ body => segOkTL Ns body
  | .branch _ y n => segOkTL Ns y && segOkTL Ns n
  | _ => Bool.false

def segOkTL (Ns : List Name) : List Statement → Bool
  | [] => Bool.true
  | s :: ss => segOkT Ns s && segOkTL Ns ss
end

theorem segOkTL_append (Ns : List Name) :
    ∀ a b : List Statement, segOkTL Ns (a ++ b) = (segOkTL Ns a && segOkTL Ns b)
  | [], b => by simp [segOkTL]
  | s :: a, b => by simp [segOkTL, segOkTL_append Ns a b, Bool.and_assoc]

/-- An allocation binds a region outside global space, so it misses a global cell `p`. -/
theorem Fx.bounded_allocT {Ns : List Name} {p : Addr} {rank : Rank} (hp : p.space = .global rank)
    (c : Worker) (a : Allocation) :
    Fx.Bounded (RegionsIn Ns {q | q ≠ p}) {q | q ≠ p} Set.univ (allocFx c a) := by
  intro f hf
  refine ⟨fun _ h => h.elim, fun _ _ => trivial, fun g hg => ?_⟩
  obtain ⟨r, rfl, hb⟩ := allocate_eq c f g a hg
  intro m hm r' hmem
  rcases List.mem_cons.1 hmem with he | hmem
  · simp only [Prod.mk.injEq, Expr.Scalar.region.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    intro q hq' hq
    obtain ⟨hs, -⟩ := hq'
    subst hq
    rw [hb, hp] at hs
    obtain ⟨n, form⟩ := a
    cases form <;> simp [Allocation.addr, AllocForm.space] at hs
  · exact hf m hm r' hmem

/-- `T.sync_threads()` has no tile contract, so its effect fails and writes nothing. -/
theorem Fx.bounded_syncT {P : Expr.Frame → Prop} {W : Set Addr} (ctx : Worker) (lib : Ops.Library) :
    Fx.Bounded P W Set.univ (stmtFx ctx (.invoke `T.sync_threads []) lib) := by
  obtain ⟨e, he⟩ : ∃ e, (Statement.invoke `T.sync_threads []).tileOpAt ctx.mode = .error e := by
    cases ctx.mode <;> exact ⟨_, rfl⟩
  have hc : ∀ f, contractFor ctx.toContext f (.invoke `T.sync_threads []) ctx.agent lib = .error e :=
    fun f => by unfold contractFor; rw [he]; rfl
  intro f _
  refine ⟨fun q hq => ?_, fun _ _ => trivial, fun g hg => ?_⟩
  · simp only [stmtFx, invokeFx, hc] at hq
    exact hq.elim
  · simp [stmtFx, invokeFx, hc, bind, Except.bind] at hg

mutual
/-- UNSIGNED helper. **The bound calculus for `segOkT`**: a statement that passes `segOkT Ns`
writes only inside `{q | q ≠ p}` and keeps `RegionsIn Ns {q | q ≠ p}`, for a global cell `p`. -/
theorem stmtFx_boundedT {Ns : List Name} {p : Addr} {rank : Rank} (hp : p.space = .global rank)
    (ctx : Worker) (plan : Ops.FillPlan) : ∀ s : Statement, segOkT Ns s = Bool.true →
      Fx.Bounded (RegionsIn Ns {q | q ≠ p}) {q | q ≠ p} Set.univ
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | .assign dst x, h => by
    rcases dst with n | ⟨n, cs⟩ | _
    · cases x
      case call callee args =>
        simp only [stmtFx]
        split
        · rename_i a _
          exact Fx.bounded_allocT hp ctx a
        · exact Fx.bounded_assignVar
      all_goals exact Fx.bounded_assignVar
    · simp only [segOkT, List.contains_iff_mem] at h
      exact Fx.bounded_regionStore h
    · simp [segOkT] at h
  | .update dst op x, h => by
    rcases dst with n | ⟨n, cs⟩ | _
    · simp [segOkT] at h
    · simp only [segOkT, List.contains_iff_mem] at h
      exact Fx.bounded_regionUpdate h
    · simp [segOkT] at h
  | .invoke g args, h => by
    simp only [segOkT] at h
    split at h
    · rename_i n hc
      rw [clearTarget?_eq hc]
      simp only [List.contains_iff_mem] at h
      exact Fx.bounded_clear ctx plan h
    · cases args with
      | nil =>
        simp only [isSyncS, beq_iff_eq] at h
        subst h
        exact Fx.bounded_syncT ctx _
      | cons => simp [isSyncS] at h
  | .loop bs iter args code, h =>
    Fx.bounded_loop ctx _ (stmtsFx_boundedT hp ctx plan code (by simpa [segOkT] using h))
  | .branch c y n, h => by
    simp only [segOkT, Bool.and_eq_true] at h
    exact Fx.bounded_branch ctx _ (stmtsFx_boundedT hp ctx plan y h.1)
      (stmtsFx_boundedT hp ctx plan n h.2)
  | .annotate .., h | .ret .., h | .kernel .., h | .role .., h | .assertStatic .., h
  | .breakLoop, h | .continueLoop, h | .whileLoop .., h => by simp [segOkT] at h

theorem stmtsFx_boundedT {Ns : List Name} {p : Addr} {rank : Rank} (hp : p.space = .global rank)
    (ctx : Worker) (plan : Ops.FillPlan) : ∀ ss : List Statement, segOkTL Ns ss = Bool.true →
      Fx.Bounded (RegionsIn Ns {q | q ≠ p}) {q | q ≠ p} Set.univ
        (stmtsFx ctx ss (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | [], _ => by simp only [stmtsFx]; exact Fx.bounded_ok _ _ _
  | s :: ss, h => by
    simp only [segOkTL, Bool.and_eq_true] at h
    simp only [stmtsFx]
    exact Fx.bounded_seq (stmtFx_boundedT hp ctx plan s h.1) (stmtsFx_boundedT hp ctx plan ss h.2)
end

/-- UNSIGNED helper. **A walk path keeps a global cell and the names frame**, from statements that
pass `segOkTL`; the statements it leaves pass it too. -/
theorem walked_keepT {Ns : List Name} {p : Addr} {rank : Rank} (hp : p.space = .global rank)
    {ctx : Worker} {plan : Ops.FillPlan} (hk : ContractsSoundAt ctx
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan)) (ha : AllocsScoped ctx)
    {l r : List Statement} {f g : Expr.Frame}
    (hw : Walked ctx (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan) l f r g) :
    segOkTL Ns l = Bool.true → RegionsIn Ns {q | q ≠ p} f →
      g.memory.cell p = f.memory.cell p ∧ RegionsIn Ns {q | q ≠ p} g ∧ segOkTL Ns r = Bool.true := by
  induction hw with
  | stop => exact fun hl hf => ⟨rfl, hf, hl⟩
  | @step s ss r f f' g h1 _ ih =>
    intro hl hf
    simp only [segOkTL, Bool.and_eq_true] at hl
    obtain ⟨hW, -, hP⟩ := stmtFx_boundedT hp ctx plan s hl.1 f hf
    obtain ⟨e, hg, hr⟩ := ih hl.2 (hP f' h1)
    exact ⟨e.trans ((stmtFx_sound_lib ctx hk ha s).frame f f' h1 p fun hm => hW hm rfl), hg, hr⟩
  | @branch c yes no ss r f g b _ _ ih =>
    intro hl hf
    simp only [segOkTL, segOkT, Bool.and_eq_true] at hl
    refine ih ?_ hf
    rw [segOkTL_append, hl.2, Bool.and_true]
    cases b
    · exact hl.1.2
    · exact hl.1.1

/-- UNSIGNED. **The cursor invariant with a names frame** for a global cell `p`. -/
def k22TopkG (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (p : Addr) :
    Except String Cursor → Prop
  | .ok q => k22WalkG cfg clearCfg (.ok q) ∧ q.pending = none ∧
      segOkTL k22WriteNames q.todo = Bool.true ∧ ∀ σ', RegionsIn k22WriteNames {a | a ≠ p} (q.frame σ')
  | .error _ => True

/-- The walk of a participant from a cursor in `k22TopkG p` keeps `p` and the names frame. -/
theorem k22_walk_keepT (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {p : Addr} {rank : Rank}
    (hp : p.space = .global rank) (x : ScaleArgs) {q : Cursor} {σ' : DistState} {g : Expr.Frame}
    {r : List Statement} (hG : k22TopkG cfg clearCfg p (.ok q))
    (hw : (Nested.walk x.worker x.signalRegion q
      (Ops.threadLibraryAt x.worker.mode x.worker.support x.worker.rounding k22Plan)).run
        (q.frame σ') = .ok (g, r)) :
    g.memory.cell p = σ'.cell p ∧ RegionsIn k22WriteNames {a | a ≠ p} g ∧
      segOkTL k22WriteNames r = Bool.true := by
  obtain ⟨-, hpend, hok, hreg⟩ := hG
  obtain ⟨f₀, h₀, hwk⟩ := Nested.walk_walked hw
  rw [hpend] at h₀
  have h₀' : (Except.ok (q.frame σ') : Except String Expr.Frame) = .ok f₀ := h₀
  cases h₀'
  exact walked_keepT hp (contractsSoundAt_threadLibraryAt x.worker _) (thread_allocsScoped _ _ _)
    hwk hok (hreg σ')

/-- UNSIGNED. **`K22WalkKeeps` for `k22TopkG p`.** -/
theorem k22WalkKeeps_topkG (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) {p : Addr} {rank : Rank} (hp : p.space = .global rank) :
    K22WalkKeeps threads (k22TopkG cfg clearCfg p) p :=
  fun x _ _ _ _ _ hG hw => (k22_walk_keepT cfg clearCfg hp x hG hw).1

/-- UNSIGNED. **`K22WalkSync` for `k22TopkG p`.** -/
theorem k22WalkSync_topkG (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) {p : Addr} {rank : Rank} (hp : p.space = .global rank) :
    K22WalkSync threads (k22TopkG cfg clearCfg p) := by
  intro x hx q σ' g r hG hw
  obtain ⟨hterm, hph, hsync⟩ := k22WalkSync_of_walkFacts threads cfg clearCfg x hx q σ' g r hG.1 hw
  obtain ⟨-, hreg, hok⟩ := k22_walk_keepT cfg clearCfg hp x hG hw
  refine ⟨hterm, hph, fun s ss hr => ?_⟩
  obtain ⟨hs, hth, hG'⟩ := hsync s ss hr
  subst hr
  refine ⟨hs, hth, fun j => ⟨hG' j, rfl, ?_, fun σ'' n hn r' hmem => ?_⟩⟩
  · show segOkTL k22WriteNames (if j % 2 = 0 then s :: ss else ss) = Bool.true
    simp only [segOkTL, Bool.and_eq_true] at hok
    split
    · simp only [segOkTL, Bool.and_eq_true]; exact hok
    · exact hok.2
  · change (n, Expr.Scalar.region r') ∈ (SyncCut.phaseName, Expr.Scalar.integer (j + 1)) :: g.names
      at hmem
    rcases List.mem_cons.1 hmem with he | hmem
    · simp at he
    · exact hreg n hn r' hmem

/-- UNSIGNED candidate premise. **No write target of the K22 body is bound by the launch
arguments to a region holding `p`.** (The output tensors do not alias the cell.) -/
def K22TensorsAvoid (threads : Agent → Option ScaleArgs) (p : Addr) : Prop :=
  ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ n ∈ k22WriteNames, ∀ r : Expr.Region,
    (n, Expr.Scalar.region r) ∈ x.tensors → p ∉ regionSet r

theorem k22Low_segOkT (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    segOkTL k22WriteNames (k22LowBody cfg clearCfg tx) = Bool.true := by
  have h : segOkTL k22WriteNames ((genBodyC cfg clearCfg).drop 2) = Bool.true := by
    obtain ⟨e, r⟩ := cfg
    unfold genBodyC
    split <;> cases e <;> cases r <;> decide +kernel
  simp only [k22LowBody, segOkTL, h, Bool.and_true]
  rfl

/-- UNSIGNED. **Every start state of `genLaunchC` is in `k22TopkG p`**, under `K22TensorsAvoid`. -/
theorem genK22C_topkG_start (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {p : Addr} (hav : K22TensorsAvoid threads p) :
    ∀ a pc, (genLaunchC env σ threads vals cfg clearCfg).start a = some pc → k22TopkG cfg clearCfg p pc := by
  intro a pc hs
  rcases genLaunchC_start_cases env σ threads (vals := vals) cfg clearCfg hs with ⟨e, rfl⟩ | ⟨x, f, tx, hx, rfl, hf, rfl⟩
  · trivial
  · refine ⟨⟨rfl, rfl, tx, .inl rfl⟩, rfl, k22Low_segOkT cfg clearCfg tx,
      fun σ' n hn r hmem => ?_⟩
    change (n, Expr.Scalar.region r) ∈ f.names at hmem
    obtain ⟨fb, hfb, hnb, -⟩ := toExecFrameDyn_spec hf
    replace hmem : (n, Expr.Scalar.region r) ∈ fb.names := by
      rw [hnb] at hmem
      refine (List.mem_append.1 hmem).resolve_right fun hd => ?_
      simp only [Program.launchDims, List.mem_filterMap, dimValue] at hd
      obtain ⟨m, -, hm'⟩ := hd
      split at hm'
      · split at hm' <;> simp at hm'
      · simp at hm'
    rw [k22_toExecFrameBound_names hfb] at hmem
    rcases List.mem_append.1 hmem with hzt | hb
    · rcases List.mem_append.1 hzt with hz | ht
      · have := (List.of_mem_zip hz).2
        simp only [List.mem_map] at this
        obtain ⟨i, -, hi'⟩ := this
        exact absurd hi' (by simp)
      · intro q hq hqp
        subst hqp
        exact hav x hx n hn r ht hq
    · obtain ⟨i, hi⟩ := (k22_mem_boundConsts hb).1
      cases hi

/-- UNSIGNED. **`hcells` on every run of the generated launch, with the per-cursor premises
discharged.** On a run of `genLaunchC` from `σ` to `u`, if no write target of the K22 body is bound
by the launch arguments to a region holding a `topk_idx` cell of rank `rank` (`K22TensorsAvoid`),
the `topk_idx` cells of `u.mem` are those of every start frame `f0` of `ScaleArgs.toExecFrame σ`:
the premise `hcells` of `genK22C_segExtra_launch` at `u.mem`.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_topk_hcells_generated (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {u : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched u) (rank : Rank)
    (hav : ∀ o, K22TensorsAvoid threads ⟨.global rank, "topk_idx", o⟩)
    {a : ScaleArgs} {f0 : Expr.Frame} (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) :
    ∀ o, u.mem.cell ⟨.global rank, "topk_idx", o⟩ = f0.memory.cell ⟨.global rank, "topk_idx", o⟩ :=
  fun o => by
    rw [k22_toExecFrameDyn_memory hf0]
    exact run_cell_keep run (genK22C_topkG_start env σ threads (vals := vals) cfg clearCfg (hav o))
      (genK22C_cellKeepCut env σ threads (vals := vals) cfg clearCfg (k22WalkSync_topkG threads cfg clearCfg rfl)
        (k22WalkKeeps_topkG threads cfg clearCfg rfl)
        (fun q hq => k22WalkG_noLoopHide cfg clearCfg q hq.1))

/-- UNSIGNED (round 19, #2804 P9). **`K22SegExtra` at the rank segment start of a launch thread,
on the bound start frame.** Writer 1's `genK22C_segExtra_launch` moved to
`ScaleArgs.toExecFrameBound`, the frame the launch starts at (`genLaunchC_start_lowered`). The
conclusion is unchanged. Premise changes: `hf0` is on `toExecFrameBound`; `hepr` asks the
captures `a.consts` (not `a.tensors`) to hold `experts_per_rank`, and the new `hept` that no tensor
is named `experts_per_rank`; `hfree` asks, besides the tensors, that no capture binds a body name
of `k22TokNames`. `hk` is as before; on `genLaunchC`'s arguments it follows from the captures
(`k22Consts_of_captures`). -/
theorem genK22C_segExtra_launchBound (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (L : LayoutParams) (rank : Rank) (bx : Nat) {tx g : Nat}
    (htx : tx < 256) (a : ScaleArgs) (hctx : a.worker.allocs = k22Allocs) (hk : K22Consts a.consts)
    (hag : a.worker.agent = .thread a.worker.cta g tx) (htid : a.worker.tid.isSome = Bool.true)
    {σ0 : DistState} {f0 : Expr.Frame} (hf0 : a.toExecFrameBound σ0 none = .ok f0)
    (hbs : a.binders = [`bx]) (hf : K22StartFrame f0) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run f0 = .ok g1)
    (h2 : (stmtsFx a.worker (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (h3 : (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g2 = .ok g3)
    {p2 : Cursor}
    (hnames : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (σ : DistState) (htopk : K22TopkInput L rank f0)
    (hcells : ∀ o, σ.cell ⟨.global rank, "topk_idx", o⟩ = f0.memory.cell ⟨.global rank, "topk_idx", o⟩)
    (hept : a.tensors.lookup `experts_per_rank = none)
    (hepr : a.consts.lookup `experts_per_rank = some (.integer L.expertsPerRank))
    (hfree : ∀ m ∈ k22TokNames, a.tensors.lookup m = none ∧ a.consts.lookup m = none)
    (hbound : L.topK < 2^31) (hrange : (L.rankBegin bx + L.rankCount bx) * L.expertsPerRank < 2^31) :
    K22SegExtra L rank bx tx a.worker.storage (p2.frame σ) :=
  genK22C_segExtra_start cfg clearCfg h L rank bx htx a.worker hctx (by rw [k22Worker_consts]; exact hk)
    hag htid f0 hf h1 h2 h3 hnames σ htopk hcells
    (toExecFrameBound_lookup_const hf0 (by rw [hbs]; decide) hept hepr rfl)
    (fun m hm => by
      obtain ⟨f, hf', hn, -⟩ := toExecFrameBound_spec hf0
      have hmb : m ≠ `bx := by
        simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl <;> decide
      rw [hn, k22_lookup_append, k22Frame_lookup hf' hbs hmb, (hfree m hm).1,
        k22_boundConsts_lookup_none (hfree m hm).2]
      rfl)
    hbound hrange


/-- UNSIGNED (round 22, #2804 P16). **`genK22C_segExtra_launchBound` on the dynamic start frame**
`ScaleArgs.toExecFrameDyn` of `genProgram`, where the launch now starts (`genLaunchC_start_lowered`).
The premises and the conclusion are those of `genK22C_segExtra_launchBound`; the launch dimensions
bind only `num_tokens`, which is not a name the segment reads here. -/
theorem genK22C_segExtra_launchDyn (cfg : K22BarrierCfg) {vals : List (Name × Int)} (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (L : LayoutParams) (rank : Rank) (bx : Nat) {tx g : Nat}
    (htx : tx < 256) (a : ScaleArgs) (hctx : a.worker.allocs = k22Allocs) (hk : K22Consts a.consts)
    (hag : a.worker.agent = .thread a.worker.cta g tx) (htid : a.worker.tid.isSome = Bool.true)
    {σ0 : DistState} {f0 : Expr.Frame} (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ0 none = .ok f0)
    (hbs : a.binders = [`bx]) (hf : K22StartFrame f0) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run f0 = .ok g1)
    (h2 : (stmtsFx a.worker (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (h3 : (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g2 = .ok g3)
    {p2 : Cursor}
    (hnames : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (σ : DistState) (htopk : K22TopkInput L rank f0)
    (hcells : ∀ o, σ.cell ⟨.global rank, "topk_idx", o⟩ = f0.memory.cell ⟨.global rank, "topk_idx", o⟩)
    (hept : a.tensors.lookup `experts_per_rank = none)
    (hepr : a.consts.lookup `experts_per_rank = some (.integer L.expertsPerRank))
    (hfree : ∀ m ∈ k22TokNames, a.tensors.lookup m = none ∧ a.consts.lookup m = none)
    (hbound : L.topK < 2^31) (hrange : (L.rankBegin bx + L.rankCount bx) * L.expertsPerRank < 2^31) :
    K22SegExtra L rank bx tx a.worker.storage (p2.frame σ) :=
  genK22C_segExtra_start cfg clearCfg h L rank bx htx a.worker hctx (by rw [k22Worker_consts]; exact hk)
    hag htid f0 hf h1 h2 h3 hnames σ htopk hcells
    (by
      obtain ⟨f, hfb, hl⟩ := k22Dyn_lookup hf0
      exact hl (toExecFrameBound_lookup_const hfb (by rw [hbs]; decide) hept hepr rfl))
    (fun m hm => by
      obtain ⟨fb, hfb, hne⟩ := k22Dyn_lookup_ne hf0
      obtain ⟨f, hf', hn, -⟩ := toExecFrameBound_spec hfb
      have hmb : m ≠ `bx ∧ m ≠ `num_tokens := by
        simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl <;> decide
      rw [hne hmb.2, hn, k22_lookup_append, k22Frame_lookup hf' hbs hmb.1, (hfree m hm).1,
        k22_boundConsts_lookup_none (hfree m hm).2]
      rfl)
    hbound hrange

/-- UNSIGNED. **`genK22C_segExtra_launchBound` on a run, with `hcells` discharged**: on a run
of `genLaunchC` from `σ` to `u`, `K22SegExtra` holds at the resumed cursor `p2` in the run's memory
`u.mem`, for the start frame `f0` of `ScaleArgs.toExecFrameBound σ`, under `K22TensorsAvoid` at the
`topk_idx` cells in place of `hcells`. Round 19 (#2804 P9): it used writer 1's
`genK22C_segExtra_launch` on `ScaleArgs.toExecFrame`, whose `hepr` no valid arguments meet
(`k22SegExtraLaunch_hepr_false`); it now uses `genK22C_segExtra_launchBound`, so `hepr` is on the
captures, with the new `hept`, and `hfree` covers the captures too.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_segExtra_run (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {sched : Schedule} {u : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched u)
    (h : RankClearBarrier clearCfg) (L : LayoutParams) (rank : Rank) (bx : Nat) {tx g : Nat}
    (htx : tx < 256) (a : ScaleArgs) (hctx : a.worker.allocs = k22Allocs) (hk : K22Consts a.consts)
    (hag : a.worker.agent = .thread a.worker.cta g tx) (htid : a.worker.tid.isSome = Bool.true)
    {f0 : Expr.Frame} (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hbs : a.binders = [`bx]) (hf : K22StartFrame f0) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run f0 = .ok g1)
    (h2 : (stmtsFx a.worker (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (h3 : (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g2 = .ok g3)
    {p2 : Cursor}
    (hnames : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (htopk : K22TopkInput L rank f0)
    (hav : ∀ o, K22TensorsAvoid threads ⟨.global rank, "topk_idx", o⟩)
    (hept : a.tensors.lookup `experts_per_rank = none)
    (hepr : a.consts.lookup `experts_per_rank = some (.integer L.expertsPerRank))
    (hfree : ∀ m ∈ k22TokNames, a.tensors.lookup m = none ∧ a.consts.lookup m = none)
    (hbound : L.topK < 2^31) (hrange : (L.rankBegin bx + L.rankCount bx) * L.expertsPerRank < 2^31) :
    K22SegExtra L rank bx tx a.worker.storage (p2.frame u.mem) :=
  genK22C_segExtra_launchDyn cfg clearCfg h L rank bx htx a hctx hk hag htid hf0 hbs hf h1 h2 h3
    hnames u.mem htopk (genK22C_topk_hcells_generated env σ threads (vals := vals) cfg clearCfg run rank hav hf0)
    hept hepr hfree hbound hrange

/-! ## 23. The statement position at every segment occurrence of a run (round 9)

A segment occurrence enters the history only through a `step.segment` of its own agent, so on a
run every segment occurrence at position `i` was appended at a configuration `s` whose history is
the first `i` occurrences, with the agent ready at a cursor `pc` and the occurrence the footprint of
`pc`'s segment in `s.mem` (`run_segment_origin`, for any step invariant). With writer 1's
simulation relation `K22SimRel` as the invariant (preserved under the named premise `LocalStep`,
`genK22C_sim_step_fwd`), the cursor's statement position follows from `CurSim` and the count pin
`K22Seen` (`genK22C_segOcc_position`): on a rank CTA, at count 0 the cursor holds the lowered body
(the head `DL:78–120`), at count 2 it holds `k22RankRest` (the rank segment `DL:122–145`), and a
cursor past its DL-85 barrier holds no site. At count 2 the occurrence is a `K22SegOcc` under the
frame facts at the rank-segment start (`genK22C_segOcc_classify`). -/

/-- A run only extends the history. -/
theorem run_history_ext {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule}
    (r : Run l s cs u) : ∃ ext, u.history = s.history ++ ext :=
  let ⟨ext, he, _⟩ := run_appended_accessible r
  ⟨ext, he⟩

/-- UNSIGNED. **The origin of a segment occurrence on a run.** For any invariant `Inv` that every
step keeps, a segment occurrence of agent `A` at position `i` (at or after the run's start history)
was appended at a configuration `t` with `Inv t`, whose history is the first `i` occurrences, at
which `A` was ready at `pc`; its reads and writes are those of `pc`'s segment in `t.mem`. -/
theorem run_segment_origin {P : Type} {l : Launch P} (Inv : Config P → Prop)
    (hinv : ∀ s ch t, Inv s → step l s ch t → Inv t)
    {s f : Config P} {cs : Schedule} (r : Run l s cs f) (hs : Inv s)
    {i : Nat} {A : Agent} {R W : Set Addr} (hi : s.history.length ≤ i)
    (hx : f.history[i]? = some (.segment A R W)) :
    ∃ t pc, Inv t ∧ t.history = f.history.take i ∧ t.pc A = some (.ready pc) ∧
      R = ((l.program A).segment pc).reads t.mem ∧
      W = ((l.program A).segment pc).writes t.mem := by
  induction r with
  | nil =>
    have := (List.getElem?_eq_some_iff.1 hx).1
    omega
  | @cons s t u c cs st r' ih =>
    obtain ⟨ext, he⟩ := run_history_ext r'
    by_cases hlt : t.history.length ≤ i
    · exact ih (hinv _ _ _ hs st) hlt hx
    · rw [he, List.getElem?_append_left (by omega)] at hx
      cases st with
      | @segment a pc seg mem atPC code _ _ _ =>
        simp only [List.length_append, List.length_singleton] at hlt
        obtain rfl : i = s.history.length := by omega
        rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at hx
        simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.segment.injEq] at hx
        obtain ⟨rfl, rfl, rfl⟩ := hx
        refine ⟨s, pc, hs, ?_, atPC, by rw [code], by rw [code]⟩
        rw [he]
        simp
      | fire _ _ events =>
        rw [fireGroup_history_eq events, List.getElem?_append_right hi] at hx
        generalize i - s.history.length = k at hx
        cases k <;> simp [List.getElem?_map] at hx
      | deliver =>
        rw [List.getElem?_append_right hi] at hx
        generalize i - s.history.length = k at hx
        cases k <;> simp at hx

/-- UNSIGNED. **The statement position of every segment occurrence on a run of the generated
launch**, under writer 1's `LocalStep` premise. On a run of `genLaunchC` from a configuration
related by `K22SimRel` (for instance the initial pair, `genK22C_simRel_init`), a segment
occurrence of thread `(layoutCta rank bx, tx / 32, tx)` at position `i` was appended at a
configuration `s` reachable on the run, with history the first `i` occurrences, at which the thread
was ready at a cursor `p` whose segment has the occurrence's footprint in `s.mem`, and either

- the hand thread is at its start PC, and the cursor holds the lowered body when the thread has
  issued no event before `i`, and `k22RankRest` when it has issued two on a rank CTA, or
- the cursor is past its DL-85 barrier and holds no site. -/
theorem genK22C_segOcc_position (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {s0 f : Config (Except String Cursor)} {u0 : Config K22PC} {cs : Schedule}
    (hR : K22SimRel cfg clearCfg L rank initH s0 u0)
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs f)
    {i bx tx : Nat} {R W : Set Addr} (hi : s0.history.length ≤ i)
    (hx : f.history[i]? = some (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx) R W)) :
    ∃ s p, (∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs' s) ∧
      s.history = f.history.take i ∧
      s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) ∧
      R = (((genLaunchC env σ threads vals cfg clearCfg).program
        (.thread (Layout.layoutCta rank bx) (tx / 32) tx)).segment (.ok p)).reads s.mem ∧
      W = (((genLaunchC env σ threads vals cfg clearCfg).program
        (.thread (Layout.layoutCta rank bx) (tx / 32) tx)).segment (.ok p)).writes s.mem ∧
      (((seenOf (f.history.take i) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0 →
            p.todo = k22LowBody cfg clearCfg tx) ∧
          (seenOf (f.history.take i) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2 →
            k22J L bx = 1 → p.todo = k22RankRest cfg clearCfg)) ∧
          (seenOf (f.history.take i) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 1 →
            p.code = [] ∧ p.pending = none) ∨
        TileLang.Macro.anyNestedList (Cursor.site []) p.todo = Bool.false ∧
          seenOf (f.history.take i) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
            2 * k22J L bx + 2) := by
  obtain ⟨s, pc, ⟨⟨u, hRs⟩, hreach⟩, hh, hpc, hR', hW'⟩ := run_segment_origin
    (fun s => (∃ u, K22SimRel cfg clearCfg L rank initH s u) ∧
      ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs' s)
    (fun _ _ _ ⟨⟨_, hu⟩, cs', hr⟩ st =>
      let ⟨_, u', _, hu'⟩ := genK22C_sim_step_fwd env σ threads (vals := vals) cfg clearCfg L rank initH hloc hu st
      ⟨⟨u', hu'⟩, cs' ++ [_], run_append' hr (.cons st (.nil _))⟩)
    r ⟨⟨u0, hR⟩, [], .nil _⟩ hi hx
  have hT := hRs.pcSim (Layout.layoutCta rank bx) tx
  rw [hpc] at hT
  rcases hT with ⟨h0, -⟩ | ⟨bx', body, hc, hcs, hseen⟩
  · cases h0
  · obtain rfl : bx' = bx := by
      simp only [Layout.layoutCta, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at hc
      exact hc.symm
    rw [hh] at hseen
    generalize u.pc (.thread (Layout.layoutCta rank bx') 0 tx) = hcur at hcs hseen
    cases hcs with
    | start p _ =>
      exact ⟨s, p, hreach, hh, hpc, hR', hW', .inl ⟨hseen.1 p rfl rfl, hseen.2.2.2.2.2.1 p rfl rfl⟩⟩
    | betweenHalves p hu hcode hpend _ _ _ _ hmid =>
      have h3 := hseen.2.2.1 p rfl hmid
      exact ⟨s, p, hreach, hh, hpc, hR', hW',
        .inl ⟨⟨fun _ => by omega, fun _ _ => by omega⟩, fun _ => ⟨hcode, hpend⟩⟩⟩
    | afterExpBarrier p _ _ _ =>
      have h4 := hseen.2.2.2.2.1 p rfl rfl
      exact ⟨s, p, hreach, hh, hpc, hR', hW',
        .inl ⟨⟨fun _ => by omega, fun _ _ => by omega⟩, fun _ => by omega⟩⟩
    | afterBarrier p hp =>
      exact ⟨s, p, hreach, hh, hpc, hR', hW', .inr ⟨hp, hseen.2.2.2.2.1 p rfl rfl⟩⟩

/-- UNSIGNED. **The occurrence classification on a rank CTA of the generated launch**, under
writer 1's `LocalStep` premise and the frame facts at the rank-segment start. On a run of
`genLaunchC` from a configuration related by `K22SimRel`, let thread `(layoutCta rank bx, tx / 32,
tx)` of a rank CTA (`L.smBegin ≤ bx`) be the agent of participant `a`. If at every configuration
reachable on the run at which the thread has issued two events and is ready at a cursor holding
`k22RankRest` that cursor has no signals and no pending resolver and its frame meets `K22SegInv`, the read premise and the
worker's scope (`hfr`, a candidate premise; round 13 asks it only at count 2, where
`genK22C_run_count2_hfr` discharges it on runs from the initial configuration), then each segment occurrence of the thread at position
`i` is

- a rank-segment occurrence `K22SegOcc` (two events issued before `i`), or
- the segment of a cursor holding the lowered body (no event issued before `i`, the head
  `DL:78–120`) or of a cursor with no site left (past the DL-85 barrier), or
- at an issued-event count other than 0 and 2 that `K22Seen` does not pin (count 1 is the empty
  segment between the clear-barrier halves). -/
theorem genK22C_segOcc_classify (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {s0 f : Config (Except String Cursor)} {u0 : Config K22PC} {cs : Schedule}
    (hR : K22SimRel cfg clearCfg L rank initH s0 u0)
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs f)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {bx tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hbx : L.smBegin ≤ bx)
    (hfr : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names)
    {i : Nat} {R W : Set Addr} (hi : s0.history.length ≤ i)
    (hx : f.history[i]? = some (.segment a.threadAgent R W)) :
    (seenOf (f.history.take i) a.threadAgent = 2 ∧
        K22SegOcc cfg clearCfg L rank bx tx a.worker (.segment a.threadAgent R W)) ∨
      (∃ (s : Config (Except String Cursor)) (p : Cursor),
        (∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs' s) ∧ s.history = f.history.take i ∧
        s.pc a.threadAgent = some (.ready (.ok p)) ∧
        R = (((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).segment
          (.ok p)).reads s.mem ∧
        W = (((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).segment
          (.ok p)).writes s.mem ∧
        ((seenOf (f.history.take i) a.threadAgent = 0 ∧ p.todo = k22LowBody cfg clearCfg tx) ∨
          TileLang.Macro.anyNestedList (Cursor.site []) p.todo = Bool.false ∧
            seenOf (f.history.take i) a.threadAgent = 2 * k22J L bx + 2)) ∨
      (seenOf (f.history.take i) a.threadAgent ≠ 0 ∧
        seenOf (f.history.take i) a.threadAgent ≠ 2) := by
  rw [hagt] at hx hfr ⊢
  obtain ⟨s, p, hreach, hh, hpc, hR', hW', hpos⟩ :=
    genK22C_segOcc_position env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR r hi hx
  rcases hpos with ⟨⟨h0, h2⟩, -⟩ | hno
  · by_cases hs2 : seenOf (f.history.take i)
        (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2
    · have htodo := h2 hs2 (by simp [k22J, Nat.not_lt.2 hbx])
      have ⟨cs', hrun⟩ := hreach
      obtain ⟨hsig, hpend, hf, hs, hsc⟩ := hfr s p cs' hrun hpc (by rw [hh]; exact hs2) htodo
      obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
        (clearCfg := clearCfg) hth (p := p) (.inr (genK22C_rankRest_code cfg clearCfg h hr htodo hsig).2)
      rw [hagt] at hseg
      obtain ⟨hrd, hwr⟩ := genK22C_rankSeg_segFp cfg clearCfg h hr a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) htodo hsig
        hpend s.mem
      refine .inl ⟨hs2, p.frame s.mem, hf, hs, hsc, ?_⟩
      rw [hR', hW', hseg, hrd, hwr, hwag]
    · by_cases hs0 : seenOf (f.history.take i)
          (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0
      · exact .inr (.inl ⟨s, p, hreach, hh, hpc, hR', hW', .inl ⟨hs0, h0 hs0⟩⟩)
      · exact .inr (.inr ⟨hs0, hs2⟩)
  · exact .inr (.inl ⟨s, p, hreach, hh, hpc, hR', hW', .inr hno⟩)

/-- UNSIGNED. **Count 2 is the rank segment.** A cursor past the DL-85 barrier has issued
`2 · k22J L bx + 2 = 4` events on a rank CTA (`K22Seen` clause 5, round 11: this replaces the
round-9 count premise `hpin`). Under the
premises of `genK22C_segOcc_classify`, a segment occurrence of the thread at position `i`, with two
events issued before `i`, is a `K22SegOcc`. -/
theorem genK22C_segOcc_rank2 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {s0 f : Config (Except String Cursor)} {u0 : Config K22PC} {cs : Schedule}
    (hR : K22SimRel cfg clearCfg L rank initH s0 u0)
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs f)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {bx tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hbx : L.smBegin ≤ bx)
    (hfr : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names)
    {i : Nat} {R W : Set Addr} (hi : s0.history.length ≤ i)
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h2 : seenOf (f.history.take i) a.threadAgent = 2) :
    K22SegOcc cfg clearCfg L rank bx tx a.worker (.segment a.threadAgent R W) := by
  rcases genK22C_segOcc_classify env σ threads (vals := vals) cfg clearCfg h hr L rank initH hloc hR r hth hagt
    hwag hbx hfr hi hx with ⟨-, hocc⟩ | ⟨-, -, -, -, -, -, -, ⟨h0, -⟩ | ⟨-, h4⟩⟩ | ⟨-, h2'⟩
  · exact hocc
  · omega
  · have hj : k22J L bx = 1 := by simp [k22J, Nat.not_lt.2 hbx]
    omega
  · exact absurd h2 h2'

/-- UNSIGNED. **Two rank-segment occurrences on a run do not conflict** (class 3 of
`genK22C_run_noRace`, on runs): on a run of `genLaunchC` from a configuration related by
`K22SimRel`, under `LocalStep`, segment occurrences of two different threads `tx ≠ tx'` of rank CTA
`bx`, each with two events issued before it, never access one cell with one of them writing it,
under the frame premise `hfr` of each thread
(`genK22C_segOcc_rank2`, `genK22C_rankSeg_noConflict_full`). -/
theorem genK22C_run_seg2_noConflict (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {s0 f : Config (Except String Cursor)} {u0 : Config K22PC} {cs : Schedule}
    (hR : K22SimRel cfg clearCfg L rank initH s0 u0)
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs f)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {bx tx tx' g g' : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hbx : L.smBegin ≤ bx) (htx : tx < 256) (htx' : tx' < 256) (hne : tx ≠ tx')
    (hwt : a.worker.thread = some (g, tx)) (hwt' : a'.worker.thread = some (g', tx'))
    (hcta : a.worker.cta = Layout.layoutCta rank bx) (hcta' : a'.worker.cta = Layout.layoutCta rank bx)
    (hctx : a.worker.allocs = k22Allocs) (hctx' : a'.worker.allocs = k22Allocs)
    (ha : AllocsScoped a.worker) (ha' : AllocsScoped a'.worker)
    (hfr : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names)
    (hfr' : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs' s →
      s.pc a'.threadAgent = some (.ready (.ok p)) → seenOf s.history a'.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx' (k22TokLoopW L rank bx tx' a'.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a'.worker.agent (p.frame s.mem).names)
    {i j : Nat} {R W R' W' : Set Addr} (hi : s0.history.length ≤ i) (hj : s0.history.length ≤ j)
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (h2 : seenOf (f.history.take i) a.threadAgent = 2)
    (h2' : seenOf (f.history.take j) a'.threadAgent = 2)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  obtain ⟨f1, hf1, hs1, hsc1, he1⟩ := genK22C_segOcc_rank2 env σ threads (vals := vals) cfg clearCfg h hr L rank
    initH hloc hR r hth hagt hwag hbx hfr hi hx h2
  obtain ⟨f2, hf2, hs2, hsc2, he2⟩ := genK22C_segOcc_rank2 env σ threads (vals := vals) cfg clearCfg h hr L rank
    initH hloc hR r hth' hagt' hwag' hbx hfr' hj hy h2'
  rw [he1] at hax
  rw [he2] at hay
  exact genK22C_rankSeg_noConflict_full cfg clearCfg h hr L rank h256 h8 hbx hbx htx htx' (.inr hne)
    a.worker a'.worker hwt hwt' hcta hcta' hctx hctx' ha ha' f1 f2 hf1 hf2 hs1 hs2 hsc1 hsc2 _ _
    hax hay hwr

/-! ## 24. `K22TensorsAvoid` and the launch arguments (round 9)

At a `topk_idx` cell of rank `rank`, `K22TensorsAvoid` says that no participant binds a write name
of the K22 body (`k22WriteNames`) as a tensor to the `topk_idx` region of `rank`
(`k22TensorsAvoid_topk_iff`; it does not depend on the offset, and names bound by allocations are
not tensors). It does not follow from the validity of the launch arguments: `ScaleArgs.Valid` asks
the tensor names to be distinct and bound to regions, but says nothing about which regions they
are, so a valid participant may bind `num_tokens_per_rank` to `topk_idx`
(`k22TensorsAvoid_not_of_valid`). It stays a named premise on the launch arguments: the output
tensors do not alias the `topk_idx` input. -/

/-- UNSIGNED. `K22TensorsAvoid` at a `topk_idx` cell, read on the tensor list. -/
theorem k22TensorsAvoid_topk_iff (threads : Agent → Option ScaleArgs) (rank : Rank) (o : Nat) :
    K22TensorsAvoid threads ⟨.global rank, "topk_idx", o⟩ ↔
      ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ n ∈ k22WriteNames, ∀ r : Expr.Region,
        (n, Expr.Scalar.region r) ∈ x.tensors →
          ¬ (r.base.space = .global rank ∧ r.base.region = "topk_idx") := by
  unfold K22TensorsAvoid regionSet
  simp only [Set.mem_setOf_eq]
  constructor
  · intro H x hx n hn r hr ⟨h1, h2⟩
    exact H x hx n hn r hr ⟨h1.symm, h2.symm⟩
  · intro H x hx n hn r hr ⟨h1, h2⟩
    exact H x hx n hn r hr ⟨h1.symm, h2.symm⟩

/-- The `topk_idx` region of rank 0. -/
def k22AliasRegion : Expr.Region := { base := ⟨.global 0, "topk_idx", 0⟩, axes := [], dtype := .fp32 }

/-- A participant whose `num_tokens_per_rank` tensor is the `topk_idx` region of rank 0. -/
def k22AliasArgs : ScaleArgs :=
  { rank := 0, numRanks := 1, cta := ⟨0, [0]⟩, grid := [1], binders := [`bx],
    threads := [256, 1, 1], threadCoord := [0, 0, 0],
    tensors := [(`num_tokens_per_rank, .region k22AliasRegion)],
    support := Ops.supportConservative }

theorem k22AliasArgs_valid : k22AliasArgs.Valid :=
  (ScaleArgs.valid_iff _).1 (by decide +kernel)

/-- UNSIGNED. **`K22TensorsAvoid` does not follow from valid launch arguments**: with the valid
participant `k22AliasArgs` alone, it fails at the first `topk_idx` cell of rank 0. -/
theorem k22TensorsAvoid_not_of_valid :
    k22AliasArgs.Valid ∧
      ¬ K22TensorsAvoid (fun b => if b = k22AliasArgs.threadAgent then some k22AliasArgs else none)
        ⟨.global 0, "topk_idx", 0⟩ := by
  refine ⟨k22AliasArgs_valid, fun H => ?_⟩
  exact H k22AliasArgs (by simp) `num_tokens_per_rank (by simp [k22WriteNames])
    k22AliasRegion (by simp [k22AliasArgs]) ⟨rfl, rfl⟩


/-! ## 25. Issued events on a run, and the classes of the run-level DRF from the counts (round 10)

An issued event enters the history only through a `step.fire` of its own program agent, so on a
run every issued occurrence at position `w` came from a fired group at a configuration `t` with
any step invariant, whose history is a prefix of the run's and at which the agent was waiting at
that group (`run_issued_origin`). With writer 1's `K22SimRel` as the invariant (under `LocalStep`),
`CurSim` puts a waiting generated cursor at a clear-barrier half or at a DL-85 half, a single
emission `SyncCut.half c 256 k` of the thread itself (`genK22C_issued_half`). So on every run from
the initial configuration the issued-event count `seenOf` (the count `K22Seen` reads) is the
barrier phase `phaseCount` (the count `K22PhaseProgram` reads, `genK22C_seen_eq_phaseCount`), and
the counts give the barrier rounds: a thread that has issued more than `2 m + 1` events is past
its round-`m` return (`k22_afterRound_of_seen`); at a return every member has issued more than
`2 m` events (`k22_seen_of_return`); a segment at count at most `2 m` of a thread that issues more
than `2 m` events is before its round-`m` arrival (`k22_beforeRound_of_seen`). Hence the classes of
`genK22C_run_noRace` (`genK22C_run_noRace_seen`) and `genK22C_run1_noRace`
(`genK22C_run1_noRace_seen`) follow from the counts of the two occurrences. -/

/-- UNSIGNED. **The origin of an issued event on a run.** For any invariant `Inv` that every step
keeps, an issued occurrence of program agent `A` at position `w` (at or after the run's start
history) was appended by a fired group at a configuration `t` with `Inv t`, whose history is a
prefix of the final one and no longer than `w`, at which `A` was waiting at that group; every
member of the group has an actor within `A`, and the occurrence is member `w - |t.history|`. -/
theorem run_issued_origin {P : Type} {l : Launch P} (Inv : Config P → Prop)
    (hinv : ∀ s ch t, Inv s → step l s ch t → Inv t)
    {s f : Config P} {cs : Schedule} (r : Run l s cs f) (hs : Inv s)
    {w : Nat} {A : Agent} {x : Emission} (hw : s.history.length ≤ w)
    (hx : f.history[w]? = some (.issued A x)) :
    ∃ (t : Config P) (e0 : Emission) (tl : List Emission)
      (kont : List (Option VeriTile.Triton.MemCell) → P),
      Inv t ∧ t.history.length ≤ w ∧ t.history <+: f.history ∧
      t.pc A = some (.waiting e0 tl kont) ∧ (∀ y ∈ e0 :: tl, y.actor.within A) ∧
      (e0 :: tl)[w - t.history.length]? = some x := by
  induction r with
  | nil =>
    have := (List.getElem?_eq_some_iff.1 hx).1
    omega
  | @cons s t u c cs st r' ih =>
    obtain ⟨ext, he⟩ := run_history_ext r'
    by_cases hlt : t.history.length ≤ w
    · exact ih (hinv _ _ _ hs st) hlt hx
    · rw [he, List.getElem?_append_left (by omega)] at hx
      cases st with
      | segment =>
        simp only [List.length_append, List.length_singleton] at hlt
        obtain rfl : w = s.history.length := by omega
        rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self] at hx
        simp at hx
      | @fire a e0 tl kont final values atPC owned events =>
        have hfh := fireGroup_history_eq events
        rw [hfh, List.getElem?_append_right hw, List.getElem?_map] at hx
        obtain ⟨y, hy, hyx⟩ := Option.map_eq_some_iff.1 hx
        simp only [Occurrence.issued.injEq] at hyx
        obtain ⟨rfl, rfl⟩ := hyx
        refine ⟨s, e0, tl, kont, hs, hw, ⟨(e0 :: tl).map (Occurrence.issued a) ++ ext, ?_⟩, atPC,
          owned, hy⟩
        rw [he]
        show s.history ++ _ = final.history ++ ext
        rw [hfh, List.append_assoc]
      | deliver =>
        rw [List.getElem?_append_right hw] at hx
        generalize w - s.history.length = k at hx
        cases k <;> simp at hx

/-- UNSIGNED. **Every issued event of a run of the generated launch is a barrier half of its own
thread**, under writer 1's `LocalStep` premise. On a run of `genLaunchC` from a configuration
related by `K22SimRel`, an issued occurrence `.issued a e` at position `w` has actor `a`, `a` is a
thread `(c, tx / 32, tx)` and `e.event` is `SyncCut.half c 256 k` for some `k`: the firing cursor
is waiting at a clear-barrier half (`CurSim.atClearBarrier`) or at a DL-85 half
(`CurSim.atBarrier`, through `EventSim`), each a single emission. -/
theorem genK22C_issued_half (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {s0 f : Config (Except String Cursor)} {u0 : Config K22PC} {cs : Schedule}
    (hR : K22SimRel cfg clearCfg L rank initH s0 u0)
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs f)
    {w : Nat} {a : Agent} {e : Emission} (hw : s0.history.length ≤ w)
    (hx : f.history[w]? = some (.issued a e)) :
    e.actor = a ∧ ∃ c tx k, a = .thread c (tx / 32) tx ∧ e.event = SyncCut.half c 256 k := by
  obtain ⟨t, e0, tl, kont, ⟨u, hRt⟩, -, -, hpc, hown, hix⟩ := run_issued_origin
    (fun s => ∃ u, K22SimRel cfg clearCfg L rank initH s u)
    (fun _ _ _ ⟨_, hu⟩ st =>
      let ⟨_, u', _, hu'⟩ := genK22C_sim_step_fwd env σ threads (vals := vals) cfg clearCfg L rank initH hloc hu st
      ⟨u', hu'⟩)
    r ⟨u0, hR⟩ hw hx
  obtain ⟨c, tx, rfl⟩ := hRt.pcDomG _ (by rw [hpc]; rfl)
  have hT := hRt.pcSim c tx
  rw [hpc] at hT
  rcases hT with ⟨h0, -⟩ | ⟨bx, body, -, hcs, -⟩
  · cases h0
  · generalize u.pc (.thread c 0 tx) = hcur at hcs
    have key : tl = [] ∧ ∃ k, e0.event = SyncCut.half c 256 k := by
      cases hcs with
      | atClearBarrier _ _ k _ he => exact ⟨rfl, k, he⟩
      | atBarrier _ _ _ _ _ hev =>
        obtain ⟨k, -, hk, -⟩ := hev
        exact ⟨rfl, k, hk⟩
    obtain ⟨rfl, k, hk⟩ := key
    have h0 : w - t.history.length = 0 := by
      cases hw' : w - t.history.length with
      | zero => rfl
      | succ n => rw [hw'] at hix; simp at hix
    rw [h0] at hix
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hix
    subst hix
    have ho := hown _ (List.mem_cons_self ..)
    exact ⟨by simpa [Agent.within] using ho, c, tx, k, rfl, hk⟩

theorem seenOf_take_mono (h : History) (A : Agent) {n n' : Nat} (hle : n ≤ n') :
    seenOf (h.take n) A ≤ seenOf (h.take n') A := by
  unfold seenOf
  rw [show h.take n = (h.take n').take n by rw [List.take_take, Nat.min_eq_left hle]]
  exact (List.take_sublist _ _).countP_le

theorem seenOf_take_succ {h : History} {A : Agent} {w : Nat} {x : Occurrence}
    (hx : h[w]? = some x) :
    seenOf (h.take (w + 1)) A = seenOf (h.take w) A + if issuedBy A x then 1 else 0 := by
  rw [List.take_add_one, hx, seenOf_append]
  simp [seenOf, List.countP_cons]

/-- **The position of the `n`-th event.** If `A` issued more than `n` events among the first `j`
occurrences, it issued one at some `w < j` after exactly `n` earlier ones. -/
theorem seenOf_reach {h : History} {A : Agent} {n : Nat} :
    ∀ {j : Nat}, n < seenOf (h.take j) A →
      ∃ w e, w < j ∧ h[w]? = some (.issued A e) ∧ seenOf (h.take w) A = n
  | 0, hj => by simp [seenOf] at hj
  | j + 1, hj => by
    by_cases hlt : n < seenOf (h.take j) A
    · obtain ⟨w, e, hw, hx, hs⟩ := seenOf_reach hlt
      exact ⟨w, e, by omega, hx, hs⟩
    · cases hx : h[j]? with
      | none =>
        rw [List.take_add_one, hx] at hj
        simp at hj
        omega
      | some x =>
        rw [seenOf_take_succ hx] at hj
        cases x with
        | issued b e =>
          by_cases hb : b = A
          · subst hb
            simp [issuedBy] at hj
            exact ⟨j, e, by omega, hx, by omega⟩
          · simp [issuedBy, hb] at hj; omega
        | segment => simp [issuedBy] at hj; omega
        | delivered => simp [issuedBy] at hj; omega

/-- **The issued-event count is the barrier phase** on a list of occurrences whose issued events
have their program agent as actor and, for `A`, are block-barrier events of CTA `c`, and whose
deliveries complete on no phase object of `c`. -/
theorem seenOf_eq_phaseCount {c : Cta} {A : Agent} :
    ∀ {l : List Occurrence},
      (∀ a e, Occurrence.issued a e ∈ l → e.actor = a ∧ (a = A → IsPhaseEv c e.event = Bool.true)) →
      (∀ o tf st, Occurrence.delivered o tf st ∈ l → IsPhaseEv c (.complete tf) = Bool.false) →
      seenOf l A = phaseCount (l.filterMap Occurrence.event?) c A
  | [], _, _ => rfl
  | x :: l, hi, hd => by
    have ih := seenOf_eq_phaseCount (l := l) (fun a e h => hi a e (List.mem_cons_of_mem _ h))
      (fun o tf st h => hd o tf st (List.mem_cons_of_mem _ h))
    unfold seenOf phaseCount at ih ⊢
    cases x with
    | segment b R W => simpa [issuedBy, Occurrence.event?] using ih
    | issued b e =>
      obtain ⟨hact, hph⟩ := hi b e (List.mem_cons_self ..)
      simp only [List.countP_cons, List.filterMap_cons, Occurrence.event?, issuedBy, ih, hact]
      by_cases hb : b = A
      · subst hb; simp [hph rfl]
      · simp [hb]
    | delivered o tf st =>
      have := hd o tf st (List.mem_cons_self ..)
      simp [issuedBy, Occurrence.event?, ih, this]

/-- UNSIGNED. **`seenOf` is `phaseCount` on every run of the generated launch**, under
`LocalStep`: on a run of `genLaunchC` from its initial configuration related by `K22SimRel`, whose
trace meets `K22PhaseProgram` for CTA `c` (`k22PhaseProgram_of_cut`, discharged on the generated
launch since round 6), the events thread `(c, g, t)` issued among the first `n` occurrences are its
block-barrier events there (`genK22C_issued_half`; a delivery is never a block-barrier event, by
`K22PhaseProgram`). -/
theorem genK22C_seen_eq_phaseCount (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC} {sched : Schedule} {f : Config (Except String Cursor)}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent} (hp : K22PhaseProgram f.trace c members) (g t n : Nat) :
    seenOf (f.history.take n) (.thread c g t) =
      phaseCount ((f.history.take n).filterMap Occurrence.event?) c (.thread c g t) := by
  apply seenOf_eq_phaseCount
  · intro a e hmem
    obtain ⟨w, hw⟩ := List.mem_iff_getElem?.1 (List.mem_of_mem_take hmem)
    obtain ⟨hact, c', tx, k, rfl, hk⟩ := genK22C_issued_half env σ threads (vals := vals) cfg clearCfg L rank
      initH hloc hR run (by simp [Launch.initial]) hw
    refine ⟨hact, fun hA => ?_⟩
    simp only [Agent.thread.injEq] at hA
    obtain ⟨rfl, -, -⟩ := hA
    rw [hk]
    exact isPhaseEv_half _ _
  · intro o tf st hmem
    by_contra hph
    have hmem' : (o, Event.complete tf) ∈ f.history.filterMap Occurrence.event? :=
      List.mem_filterMap.2 ⟨_, List.mem_of_mem_take hmem, rfl⟩
    obtain ⟨pre, post, e⟩ := List.append_of_mem hmem'
    have hh := (hp pre _ post e (by simpa using hph)).2
    simp only at hh
    unfold SyncCut.half at hh
    split at hh <;> cases hh

/-- **A thread past `2 m + 1` events is past its round-`m` return.** -/
theorem k22_afterRound_of_seen {h : History} {c : Cta} {members : List Agent}
    (hp : K22PhaseProgram (h.filterMap Occurrence.event?) c members) {A : Agent}
    (hiss : ∀ (w : Nat) (e : Emission), h[w]? = some (.issued A e) → e.actor = A ∧ IsPhaseEv c e.event = Bool.true)
    (hlink : ∀ n, seenOf (h.take n) A = phaseCount ((h.take n).filterMap Occurrence.event?) c A)
    {m j : Nat} (hj : 2 * m + 1 < seenOf (h.take j) A) : AfterRound h c A m j := by
  obtain ⟨w, e, hw, hx, hs⟩ := seenOf_reach hj
  obtain ⟨hact, hph⟩ := hiss w e hx
  exact ⟨w, hw, K22PhaseProgram.returnAt hp hx rfl (by simp [Occurrence.event?, hact]) hph
    (by rw [← hlink, hs])⟩

/-- **At a round-`m` return every member has issued more than `2 m` events.** -/
theorem k22_seen_of_return {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members)
    (hp : K22PhaseProgram (h.filterMap Occurrence.event?) c members) {A B : Agent}
    (hlink : ∀ n, seenOf (h.take n) A = phaseCount ((h.take n).filterMap Occurrence.event?) c A)
    {m w : Nat} (hB : ReturnAt h c B m w) (hA : A ∈ members) : 2 * m < seenOf (h.take w) A := by
  obtain ⟨x, hx, -, he⟩ := hB
  have hret := R.ret w B m (by rw [hx]; exact he) A hA
  have hsplit : h.filterMap Occurrence.event? =
      (h.take w).filterMap Occurrence.event? ++ (h.drop w).filterMap Occurrence.event? := by
    rw [← List.filterMap_append, List.take_append_drop]
  rw [phaseArrivals_eq_arrivals hp, (hp.prefix hsplit).arrivals] at hret
  rw [hlink]
  omega

/-- **A segment at count at most `2 m` of a thread that issues more than `2 m` events comes before
its round-`m` arrival.** -/
theorem k22_beforeRound_of_seen {h : History} {c : Cta} {members : List Agent}
    (hp : K22PhaseProgram (h.filterMap Occurrence.event?) c members) {A : Agent}
    (hiss : ∀ (w : Nat) (e : Emission), h[w]? = some (.issued A e) → e.actor = A ∧ IsPhaseEv c e.event = Bool.true)
    (hlink : ∀ n, seenOf (h.take n) A = phaseCount ((h.take n).filterMap Occurrence.event?) c A)
    {m i n : Nat} {R W : Set Addr} (hxi : h[i]? = some (.segment A R W))
    (hi : seenOf (h.take i) A ≤ 2 * m) (hn : 2 * m < seenOf (h.take n) A) :
    BeforeRound h c A m i := by
  obtain ⟨a, e, -, hx, hs⟩ := seenOf_reach hn
  obtain ⟨hact, hph⟩ := hiss a e hx
  refine ⟨a, ?_, K22PhaseProgram.arriveAt hp hx rfl (by simp [Occurrence.event?, hact]) hph
    (by rw [← hlink, hs])⟩
  rcases Nat.lt_trichotomy i a with hlt | rfl | hgt
  · exact hlt
  · rw [hxi] at hx; cases hx
  · have h1 := seenOf_take_mono h A (show a + 1 ≤ i by omega)
    rw [seenOf_take_succ hx] at h1
    simp [issuedBy] at h1
    omega

/-- The per-thread facts of `k22_afterRound_of_seen` and friends for a participant thread of the
generated launch, on a run from the initial configuration related by `K22SimRel`. -/
theorem genK22C_thread_counts (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC} {sched : Schedule} {f : Config (Except String Cursor)}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {c : Cta} {members : List Agent} (hp : K22PhaseProgram f.trace c members)
    {A : Agent} {g t : Nat} (hA : A = .thread c g t) :
    (∀ (w : Nat) (e : Emission), f.history[w]? = some (.issued A e) → e.actor = A ∧ IsPhaseEv c e.event = Bool.true) ∧
      ∀ n, seenOf (f.history.take n) A =
        phaseCount ((f.history.take n).filterMap Occurrence.event?) c A := by
  subst hA
  refine ⟨fun w e hx => ?_, genK22C_seen_eq_phaseCount env σ threads (vals := vals) cfg clearCfg L rank initH hloc
    hR run hp g t⟩
  obtain ⟨hact, c', tx, k, he, hk⟩ := genK22C_issued_half env σ threads (vals := vals) cfg clearCfg L rank initH
    hloc hR run (by simp [Launch.initial]) hx
  simp only [Agent.thread.injEq] at he
  obtain ⟨rfl, -, -⟩ := he
  exact ⟨hact, by rw [hk]; exact isPhaseEv_half _ _⟩

/-- UNSIGNED. **Run-level DRF of the rank segment and its clear barrier on the generated launch,
with the classes from the counts.** `genK22C_run_noRace` with `hcls` replaced by the issued-event
counts of the two segment occurrences, under writer 1's `LocalStep` and the frame premise `hfr`
of each thread (a candidate premise, as in `genK22C_run_seg2_noConflict`). On a run of `genLaunchC` from its initial configuration related by
`K22SimRel`, let `x` at `i < j` and `y` at `j` be segment occurrences of two different threads
`tx ≠ tx'` of rank CTA `bx` that access one cell, one of them writing it. If the first thread had
issued no event before `i` (the head `DL:78–120`) and the second two before `j` (the rank segment
`DL:122–145`), then `x` happens before `y` (class 1: `x` is before the first thread's clear-barrier
arrival and `y` after the second's return, from the counts). The other two orders do not occur:
count 2 then count 0 contradicts the counting clause at the first thread's return (class 2), and
two count-2 segments do not conflict (class 3, `genK22C_run_seg2_noConflict`). -/
theorem genK22C_run_noRace_seen (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)}
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {tx tx' g g' : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hbx : L.smBegin ≤ bx) (htx : tx < 256) (htx' : tx' < 256) (hne : tx ≠ tx')
    (hwt : a.worker.thread = some (g, tx)) (hwt' : a'.worker.thread = some (g', tx'))
    (hcta : a.worker.cta = Layout.layoutCta rank bx) (hcta' : a'.worker.cta = Layout.layoutCta rank bx)
    (hctx : a.worker.allocs = k22Allocs) (hctx' : a'.worker.allocs = k22Allocs)
    (ha : AllocsScoped a.worker) (ha' : AllocsScoped a'.worker)
    (hfr : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names)
    (hfr' : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs' s →
      s.pc a'.threadAgent = some (.ready (.ok p)) → seenOf s.history a'.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx' (k22TokLoopW L rank bx tx' a'.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a'.worker.agent (p.frame s.mem).names)
    {i j : Nat} {R W R' W' : Set Addr} (hij : i < j)
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hcnt : (seenOf (f.history.take i) a.threadAgent = 0 ∧
        seenOf (f.history.take j) a'.threadAgent = 2) ∨
      (seenOf (f.history.take i) a.threadAgent = 2 ∧
        seenOf (f.history.take j) a'.threadAgent = 0) ∨
      (seenOf (f.history.take i) a.threadAgent = 2 ∧
        seenOf (f.history.take j) a'.threadAgent = 2)) :
    HB (genLaunchC env σ threads vals cfg clearCfg) f.history p i j := by
  have Rr := genK22C_rankRound_generated env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit hm
  have hp : K22PhaseProgram (f.history.filterMap Occurrence.event?) (Layout.layoutCta rank bx)
      members :=
    k22PhaseProgram_of_cut run (genK22C_startPhase env σ threads (vals := vals) cfg clearCfg)
      (genK22C_cutPhase env σ threads (vals := vals) cfg clearCfg (k22WalkSync_of_walkFacts threads cfg clearCfg)
        (k22WalkG_noLoopHide cfg clearCfg) hm hthr)
  obtain ⟨hissA, hlA⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR run
    hp hagt
  obtain ⟨hissB, hlB⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR run
    hp hagt'
  have hAm := hm a hth _ _ hagt
  have hBm := hm a' hth' _ _ hagt'
  have hAW : a.worker.agent = a.threadAgent := hwag.trans hagt.symm
  have hBW : a'.worker.agent = a'.threadAgent := hwag'.trans hagt'.symm
  have h0 : ((genLaunchC env σ threads vals cfg clearCfg).initial σ).history.length ≤ i := by
    simp [Launch.initial]
  have h0' : ((genLaunchC env σ threads vals cfg clearCfg).initial σ).history.length ≤ j := by
    simp [Launch.initial]
  rcases hcnt with ⟨hi0, hj2⟩ | ⟨hi2, hj0⟩ | ⟨hi2, hj2⟩
  · -- class 1
    have hAft := k22_afterRound_of_seen hp hissB hlB (m := 0) (j := j) (by omega)
    obtain ⟨w, -, hret⟩ := hAft
    have hn := k22_seen_of_return Rr hp hlA hret hAm
    have hBef := k22_beforeRound_of_seen hp hissA hlA (m := 0) hx (by omega) hn
    have hseg := genK22C_segOcc_rank2 env σ threads (vals := vals) cfg clearCfg h hr L rank initH hloc hR run hth'
      hagt' hwag' hbx hfr' h0' hy hj2
    refine genK22C_run_noRace cfg clearCfg h hr L rank h256 h8 env σ threads run hros hlen hnd hthr
      hinit hm hbx htx htx' hne a.worker a'.worker hwt hwt' hcta hcta' hctx hctx' ha ha'
      (by rw [hAW]; exact hAm) (by rw [hBW]; exact hBm) hij hx hy (by rw [hAW]; rfl)
      (by rw [hBW]; rfl) hax hay hwr (.inl ⟨?_, ?_, hseg⟩)
    · rw [hAW]; exact hBef
    · rw [hBW]; exact k22_afterRound_of_seen hp hissB hlB (by omega)
  · -- class 2: the first thread's return at `w < i` saw an arrival of the second
    exfalso
    obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissA hlA (m := 0) (j := i) (by omega)
    have hn := k22_seen_of_return Rr hp hlB hret hBm
    have := seenOf_take_mono f.history a'.threadAgent (show w ≤ j by omega)
    omega
  · -- class 3
    exact (genK22C_run_seg2_noConflict env σ threads (vals := vals) cfg clearCfg h hr L rank h256 h8 initH hloc hR
      run hth hth' hagt hagt' hwag hwag' hbx htx htx' hne hwt hwt' hcta hcta' hctx hctx' ha ha' hfr
      hfr' h0 h0' hx hy hi2 hj2 hax hay hwr).elim

/-- UNSIGNED. **The DL-85 rank barrier orders the rank segment and the reductions after it, on the
generated launch, with the classes from the counts.** `genK22C_run1_noRace` with `hcls` replaced
by the issued-event counts, under writer 1's `LocalStep` and the premise `hfr` of the
first thread. On a run of `genLaunchC` from its initial configuration related by `K22SimRel`, let
`x` at `i < j` be an occurrence of thread `tx` of rank CTA `bx` and `y` at `j` one of thread `tx'`
of that CTA. If `x` is a segment at count 2 (the rank segment) and the second thread had issued at
least four events before `j` (past its DL-85 return), then `x` happens before `y` at every cell.
The other order, count at least 4 then count 2, does not occur (the counting clause at the first
thread's DL-85 return). -/
theorem genK22C_run1_noRace_seen (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)}
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {tx tx' : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hbx : L.smBegin ≤ bx)
    (hfr : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : f.history[i]? = some x)
    (hy : f.history[j]? = some y) (hpy : y.program? = some a'.threadAgent) (p : Addr)
    (hcnt : ((∃ R W, x = .segment a.threadAgent R W) ∧
        seenOf (f.history.take i) a.threadAgent = 2 ∧
        4 ≤ seenOf (f.history.take j) a'.threadAgent) ∨
      (4 ≤ seenOf (f.history.take i) a.threadAgent ∧
        seenOf (f.history.take j) a'.threadAgent = 2)) :
    HB (genLaunchC env σ threads vals cfg clearCfg) f.history p i j := by
  have Rr := genK22C_rankRound_generated env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit hm
  have hp : K22PhaseProgram (f.history.filterMap Occurrence.event?) (Layout.layoutCta rank bx)
      members :=
    k22PhaseProgram_of_cut run (genK22C_startPhase env σ threads (vals := vals) cfg clearCfg)
      (genK22C_cutPhase env σ threads (vals := vals) cfg clearCfg (k22WalkSync_of_walkFacts threads cfg clearCfg)
        (k22WalkG_noLoopHide cfg clearCfg) hm hthr)
  obtain ⟨hissA, hlA⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR run
    hp hagt
  obtain ⟨hissB, hlB⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR run
    hp hagt'
  have hAm := hm a hth _ _ hagt
  have hBm := hm a' hth' _ _ hagt'
  have hAW : a.worker.agent = a.threadAgent := hwag.trans hagt.symm
  have hBW : a'.worker.agent = a'.threadAgent := hwag'.trans hagt'.symm
  rcases hcnt with ⟨⟨R, W, rfl⟩, hi2, hj4⟩ | ⟨hi4, hj2⟩
  · -- class 1
    obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissB hlB (m := 1) (j := j) (by omega)
    have hn := k22_seen_of_return Rr hp hlA hret hAm
    have hBef := k22_beforeRound_of_seen hp hissA hlA (m := 1) hx (by omega) hn
    have hseg := genK22C_segOcc_rank2 env σ threads (vals := vals) cfg clearCfg h hr L rank initH hloc hR run hth
      hagt hwag hbx hfr (by simp [Launch.initial]) hx hi2
    refine genK22C_run1_noRace cfg clearCfg L rank env σ threads run hros hlen hnd hthr hinit hm
      (tx := tx) (tx' := tx') a.worker a'.worker (by rw [hAW]; exact hAm) (by rw [hBW]; exact hBm)
      hij hx hy (by rw [hAW]; rfl) (by rw [hBW]; exact hpy) p (.inl ⟨hseg, ?_, ?_⟩)
    · rw [hAW]; exact hBef
    · rw [hBW]; exact ⟨w, hw, hret⟩
  · -- class 2: the first thread's DL-85 return at `w < i` saw two arrivals of the second
    exfalso
    obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissA hlA (m := 1) (j := i) (by omega)
    have hn := k22_seen_of_return Rr hp hlB hret hBm
    have := seenOf_take_mono f.history a'.threadAgent (show w ≤ j by omega)
    omega

/-- An invariant kept by every step holds at the end of every run. -/
theorem run_keeps {P : Type} {l : Launch P} (J : Config P → Prop)
    (hJ : ∀ s ch u, J s → step l s ch u → J u) {s u : Config P} {cs : Schedule}
    (r : Run l s cs u) (hs : J s) : J u := by
  induction r with
  | nil => exact hs
  | cons st _ ih => exact ih (hJ _ _ _ hs st)

/-- UNSIGNED. **Every ready cursor of a run of the generated launch has no signals and no terminal
resolver** (part of `hfr`). On every run of `genLaunchC` from its initial configuration, the
configuration invariant `K22PhaseInv` at the cursor invariant `k22WalkG` holds (§§17–19, with
`genK22C_startPhase` and `genK22C_cutPhase`), and `k22WalkG` asks both of every ready cursor. -/
theorem genK22C_run_walkG (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {c : Cta} {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread c g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread c g t)
    {cs : Schedule} {u : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs u)
    {a : Agent} {p : Cursor} (hpc : u.pc a = some (.ready (.ok p))) :
    p.terminal = none ∧ p.signals = [] := by
  have hJ := run_keeps (K22PhaseInv c members k22Ph (k22WalkG cfg clearCfg))
    (fun _ _ _ hs st => k22PhaseInv_step st
      (genK22C_cutPhase env σ threads (vals := vals) cfg clearCfg (k22WalkSync_of_walkFacts threads cfg clearCfg)
        (k22WalkG_noLoopHide cfg clearCfg) hm hthr) hs)
    r (k22PhaseInv_initial _ σ (genK22C_startPhase env σ threads (vals := vals) cfg clearCfg))
  have ha := hJ.1 a
  rw [hpc] at ha
  exact ⟨ha.1.1, ha.1.2.1⟩

/-- UNSIGNED. **`hfr` with its signal clause discharged.** The frame premise `hfr` of
`genK22C_segOcc_rank2`, `genK22C_run_seg2_noConflict`, `genK22C_run_noRace_seen` and
`genK22C_run1_noRace_seen` follows from its other clauses (`hfrF`: no pending resolver,
`K22SegInv`, the read premise and the worker's scope at the rank-segment start), since every ready
cursor of a run has no signals (`genK22C_run_walkG`). -/
theorem genK22C_hfr_of_frame (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) {bx tx : Nat} {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) (a : ScaleArgs)
    (hfrF : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names) :
    ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names :=
  fun s p cs' r hpc h2 ht =>
    ⟨(genK22C_run_walkG env σ threads (vals := vals) cfg clearCfg hm hthr r hpc).2, hfrF s p cs' r hpc h2 ht⟩

/-! ## 26. `K22SegInv` from the head walk (round 11)

The frame premise `hfrF` asks `K22SegInv` at the rank-segment start. The clear barrier's round
resumes at a cursor `p2` whose names are the head walk's end frame `g3`'s under the two phase
bindings (`genK22C_clearBarrier_resume_names`). Here `K22SegInv` is proved at `g3` from the head
walk `DL:78–120`: the rank head `DL:111–116` binds `rank_begin_idx` and `rank_end_idx` to their
one-cell views (`genK22_rankHead6_frame`), and `DL:119–120` binds the shared view of
`tokens_per_rank_per_thread` and writes only shared cells of the CTA (`genK22_rankArm2_frame`). -/

/-- A thread clear writes only cells in its buffer's space. -/
theorem threadClear_effect_cell {a : Agent} {r : Expr.Region} {lo n v : Nat} {σ : DistState}
    {p : Addr} (hp : p.space ≠ r.base.space) :
    ((Ops.threadClearContract a r lo n v).effect σ).cell p = σ.cell p := by
  apply Ops.overlay_cell_of_not_mem
  intro h
  exact hp (Expr.Region.space_of_mem_cells (Ops.fillShare_subset_cells h))

/-- UNSIGNED helper. **The rank head `DL:111–116` binds its two range scalars** to their one-cell
views, adds the three fixed names, and binds nothing else. -/
theorem genK22_rankHead6_frame (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs)
    (htid : c.tid.isSome = Bool.true) {f g : Expr.Frame}
    (h : (stmtsFx c [dl111, dl112, dl113, dl114, dl115, dl116] lib).run f = .ok g) :
    g.names.lookup `rank_begin_idx = some (.region (k22Var c `rank_begin_idx)) ∧
      g.names.lookup `rank_end_idx = some (.region (k22Var c `rank_end_idx)) ∧
      g.fixed = `rank_end_idx :: `rank_begin_idx :: `sm_begin :: f.fixed ∧
      g.floats = f.floats ∧ NamesExt k22RankHeadNames f g := by
  obtain ⟨g1, e1, h⟩ := stmtsFx_cons_inv c lib h
  obtain ⟨g2, e2, h⟩ := stmtsFx_cons_inv c lib h
  obtain ⟨g3, e3, h⟩ := stmtsFx_cons_inv c lib h
  obtain ⟨g4, e4, h⟩ := stmtsFx_cons_inv c lib h
  obtain ⟨g5, e5, h⟩ := stmtsFx_cons_inv c lib h
  obtain ⟨g6, e6, h⟩ := stmtsFx_cons_inv c lib h
  obtain rfl : g6 = g := Except.ok.inj h
  obtain ⟨_, v1, n1, -, fl1⟩ := stmtFx_var_ok c lib htid `sm_begin (by rw [hctx]; rfl) f
  obtain rfl := Except.ok.inj (v1.symm.trans e1)
  obtain ⟨_, v3, n3, -, fl3⟩ := stmtFx_var_ok c lib htid `rank_begin_idx (by rw [hctx]; rfl) g2
  obtain rfl := Except.ok.inj (v3.symm.trans e3)
  obtain ⟨_, v5, n5, -, fl5⟩ := stmtFx_var_ok c lib htid `rank_end_idx (by rw [hctx]; rfl) g4
  obtain rfl := Except.ok.inj (v5.symm.trans e5)
  have x1 := stmtFx_var_fixed c lib htid `sm_begin (by rw [hctx]; rfl) e1
  have x3 := stmtFx_var_fixed c lib htid `rank_begin_idx (by rw [hctx]; rfl) e3
  have x5 := stmtFx_var_fixed c lib htid `rank_end_idx (by rw [hctx]; rfl) e5
  simp only [dl112, dl114, dl116, stmtFx, stepFx] at e2 e4 e6
  have n2 := step_assign_index_names e2
  have n4 := step_assign_index_names e4
  have n6 := step_assign_index_names e6
  have y2 := step_fields e2
  have y4 := step_fields e4
  have y6 := step_fields e6
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [n6, n5, lookup_cons_ne (by decide), n4, n3]; simp [List.lookup]
  · rw [n6, n5]; simp [List.lookup]
  · rw [y6.1, x5, y4.1, x3, y2.1, x1]
  · rw [y6.2, fl5, y4.2, fl3, y2.2, fl1]
  · exact ⟨[(`rank_end_idx, .region (k22Var c `rank_end_idx)),
      (`rank_begin_idx, .region (k22Var c `rank_begin_idx)), (`sm_begin, .region (k22Var c `sm_begin))],
      by rw [n6, n5, n4, n3, n2, n1]; rfl, by
        intro x hx
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl <;> simp [k22RankHeadNames]⟩

/-- UNSIGNED helper. **`DL:119–120` binds the shared view of `tokens_per_rank_per_thread`** and
writes only shared cells of the worker's CTA. -/
theorem genK22_rankArm2_frame (c : Worker) {g t : Nat} (hag : c.agent = .thread c.cta g t)
    (ht : t < 256) (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) {f f' : Expr.Frame}
    (h : (stmtsFx c [dl119, dl120Stmt]
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok f') :
    f'.names = (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) ::
        f.names ∧ f'.fixed = rankShAlloc.name :: f.fixed ∧ f'.floats = f.floats ∧
      ∀ p, p.space ≠ .shared c.cta → f'.memory.cell p = f.memory.cell p := by
  have hfind : c.allocs.find? (·.name == `tokens_per_rank_per_thread) = some rankShAlloc := by
    rw [hctx]; rfl
  obtain ⟨g1, e1, h⟩ := stmtsFx_cons_inv c _ h
  obtain ⟨g2, e2, h⟩ := stmtsFx_cons_inv c _ h
  obtain rfl : g2 = f' := Except.ok.inj h
  have v1 : (stmtFx c dl119 (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
      .ok { f with
        names := (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) ::
          f.names,
        fixed := rankShAlloc.name :: f.fixed } := by
    simp only [dl119, stmtFx, hfind, allocFx]
    exact allocate_rankSh_ok _ _ _ _ _ hk
  obtain rfl := Except.ok.inj (v1.symm.trans e1)
  have v2 := genK22_sharedClear_ok c hag ht rankShAlloc [256, 8] { f with
    names := (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) :: f.names,
    fixed := rankShAlloc.name :: f.fixed } (by simp [List.lookup, rankShAlloc]) rfl
  obtain rfl := Except.ok.inj (v2.symm.trans e2)
  refine ⟨rfl, rfl, rfl, fun p hp => threadClear_effect_cell ?_⟩
  simpa [k22View, Allocation.addr, rankShAlloc, AllocForm.space] using hp

/-- A thread-local scalar of storage other than the token loop's local names lies outside
`k22TokLoopW`. -/
theorem k22Var_notW (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker) {m : Name}
    (hm : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      c.storage m ≠ c.storage n) :
    ∀ p ∈ regionSet (k22Var c m), p ∉ k22TokLoopW L rank bx tx c.storage := by
  rintro p ⟨hs, hr⟩ ((⟨-, n, hn, hr'⟩ | ⟨t, -, col, -, rfl⟩) | ⟨col, -, rfl⟩)
  · rw [hr] at hr'
    simp [k22Var] at hr'
    exact hm n hn hr'
  · rw [(k22φ_space_region L _).1] at hs
    simp [k22Var, Allocation.addr, AllocForm.space, Layout.isTokenInRankAddr] at hs
  · rw [(k22φ_space_region L _).1] at hs
    simp [k22Var, Allocation.addr, AllocForm.space, Layout.shRankAddr] at hs

/-- UNSIGNED helper. **The rank head's two range values** in the hand model's terms: on a rank CTA
(`L.smBegin ≤ bx`) with the closure constants 4 and 8, `DL:111–116` stores `L.rankBegin bx` in
`rank_begin_idx` and `L.rankBegin bx + L.rankCount bx` in `rank_end_idx` (when the rank range is
not empty, `L.rankBegin bx < L.numRanks`). -/
theorem genK22_rankHead6_values (L : LayoutParams) (bx : Nat) (c : Worker) (lib : Ops.Library)
    (hctx : c.allocs = k22Allocs) (htid : c.tid.isSome = Bool.true)
    (hst : c.storage `rank_begin_idx ≠ c.storage `rank_end_idx) {f g : Expr.Frame}
    (h : (stmtsFx c [dl111, dl112, dl113, dl114, dl115, dl116] lib).run f = .ok g)
    (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer L.numExperts))
    (hrps : f.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : f.names.lookup `num_ranks = some (.integer L.numRanks))
    (h4 : L.expertsPerSM = 4) (h8 : L.ranksPerSM = 8) (hsm : L.smBegin ≤ bx)
    (hlt : L.rankBegin bx < L.numRanks) (hner : L.numExperts + 4 < 2^31)
    (hnrr : L.numRanks < 2^31) (hrb8 : L.rankBegin bx + 8 < 2^31) :
    Expr.eval g (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) ∧
      Expr.eval g (sc `rank_end_idx) = .ok (.integer (L.rankBegin bx + L.rankCount bx)) := by
  have hsm' : (L.numExperts + 4 - 1) / 4 ≤ bx := by
    simpa [LayoutParams.smBegin, h4] using hsm
  have key : ((bx : Int) - ((L.numExperts : Int) + 3) / 4) * 8 = (L.rankBegin bx : Int) := by
    simp only [LayoutParams.rankBegin, LayoutParams.smBegin, h4, h8]
    omega
  have hlt' : (L.rankBegin bx : Int) < L.numRanks := by exact_mod_cast hlt
  obtain ⟨g', e, hb, he, -⟩ := genK22_rankHead6_ok c lib hctx htid hst f hbx heps hne hrps hnr
    ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ ⟨by rw [key]; omega, by rw [key]; exact_mod_cast hrb8⟩
  obtain rfl := Except.ok.inj (e.symm.trans h)
  rw [key] at hb he
  refine ⟨hb, he.trans ?_⟩
  congr 2
  simp only [LayoutParams.rankCount, LayoutParams.rankEnd, h8]
  omega

/-- UNSIGNED. **`K22SegInv` at the end frame of the head walk** (round 11, `hfrF`). For the head
runs `h1`, `h2`, `h3` of `genK22C_clearBarrier_curSim` (`DL:78–120`) from a `K22StartFrame` `f0`
of a thread worker of rank CTA `bx` (`c.cta = layoutCta rank bx`), the end frame `g3` meets
`K22SegInv` at `k22TokLoopW`, when `f0` binds the `is_token_in_rank` input view, `num_tokens`,
`threads`, the closure constants and the two counts, leaves `i` and `j` free and binds none of the
token loop's or the rank head's local names, and the storage of the two range scalars differs from
the token loop's local names (every launch thread: storage is the name). -/
theorem genK22C_segInv_head (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (L : LayoutParams) (rank : Rank) (bx : Nat) {tx g : Nat}
    (htx : tx < 256) (c : Worker) (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts)
    (hag : c.agent = .thread c.cta g tx) (htid : c.tid.isSome = Bool.true)
    (hcta : c.cta = Layout.layoutCta rank bx)
    (hstR : c.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hstE : c.storage `expert_begin_idx ≠ c.storage `expert_end_idx)
    (hst : c.storage `rank_begin_idx ≠ c.storage `rank_end_idx)
    (hsb : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      c.storage `rank_begin_idx ≠ c.storage n)
    (hse : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      c.storage `rank_end_idx ≠ c.storage n)
    (f0 : Expr.Frame) (hf : K22StartFrame f0) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx c ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f0 = .ok g1)
    (h2 : (stmtsFx c (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run g1 = .ok g2)
    (h3 : (stmtsFx c ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run g2 = .ok g3)
    (hbx : f0.names.lookup `bx = some (.integer bx))
    (heps : f0.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f0.names.lookup `num_experts = some (.integer L.numExperts))
    (hrps : f0.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : f0.names.lookup `num_ranks = some (.integer L.numRanks))
    (htok : ∃ r, f0.names.lookup `is_token_in_rank = some (.region r) ∧
      r.base = ⟨.global rank, "is_token_in_rank", 0⟩ ∧
      r.axes = Expr.denseAxes [L.numTokens, L.numRanks])
    (hnt : f0.names.lookup `num_tokens = some (.integer L.numTokens))
    (hth : f0.names.lookup `threads = some (.integer 256))
    (hfi : f0.fixed.contains `i = Bool.false) (hfj : f0.fixed.contains `j = Bool.false)
    (hfree : ∀ m ∈ k22TokNames ++ rankHeadScalars, f0.names.lookup m = none)
    (h4 : L.expertsPerSM = 4) (h8 : L.ranksPerSM = 8) (hsm : L.smBegin ≤ bx)
    (hlt : L.rankBegin bx < L.numRanks) (hb : bx * 4 + 4 < 2^31) (hner : L.numExperts + 4 < 2^31)
    (hnrr : L.numRanks < 2^31) (hrb8 : L.rankBegin bx + 8 < 2^31) :
    K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) g3 := by
  obtain ⟨g1', e1, -, -, -, -, hl1, hfx1, htx1, -⟩ := genK22_lowHead8_ok cfg clearCfg htx c hctx hk
    hag htid hstE f0 hf hbx heps hne ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
  obtain rfl := Except.ok.inj (e1.symm.trans h1)
  have hX := genK22_head_namesExt cfg clearCfg h htx c hctx hk hag htid f0 hf h1 h2 h3
  rw [k22RankHead_eq] at h2
  obtain ⟨hlb, hle, hfx2, -, hX2⟩ := genK22_rankHead6_frame c _ hctx htid h2
  obtain ⟨hvb, hve⟩ := genK22_rankHead6_values L bx c _ hctx htid hst h2
    ((hl1 _ (by decide)).trans hbx) ((hl1 _ (by decide)).trans heps)
    ((hl1 _ (by decide)).trans hne) ((hl1 _ (by decide)).trans hrps)
    ((hl1 _ (by decide)).trans hnr) h4 h8 hsm hlt hner hnrr hrb8
  rw [k22RankArm_take2 cfg clearCfg h] at h3
  obtain ⟨hn3, hfx3, hfl3, hm3⟩ := genK22_rankArm2_frame c hag htx hctx hk h3
  have hl3 : ∀ n, (n == rankShAlloc.name) = Bool.false → g3.names.lookup n = g2.names.lookup n :=
    fun n hn => by rw [hn3]; exact lookup_cons_ne hn
  have hev : ∀ n, (n == rankShAlloc.name) = Bool.false →
      g2.names.lookup n = some (.region (k22Var c n)) →
      Expr.eval g3 (sc n) = Expr.eval g2 (sc n) := fun n hn hl =>
    eval_sc_cell0 hl rfl (hl3 n hn) hfl3 (hm3 _ (by simp [k22Var, Allocation.addr, AllocForm.space]))
  have hfree' : ∀ m ∈ k22TokNames ++ rankHeadScalars, ∀ r, (m, Expr.Scalar.region r) ∉ g3.names := by
    intro m hm r hmem
    have hmH : m ∉ k22HeadNames := by
      simp only [k22TokNames, rankHeadScalars, List.mem_append, List.mem_cons, List.not_mem_nil,
        or_false] at hm
      rcases hm with (rfl | rfl | rfl) | (rfl | rfl) <;> decide
    exact absurd (hfree m hm) (lookup_ne_none_of_mem (hX.mem hmH hmem))
  obtain ⟨r, hr, hrb, hra⟩ := htok
  refine ⟨⟨⟨⟨r, (hX.lookup (by decide)).trans hr, hrb, hra⟩, ⟨k22View c.storage c.cta c.tid rankShAlloc [256, 8], ?_, ?_, rfl⟩, ?_,
      ⟨_, (hl3 _ (by decide)).trans hlb, k22Var_notW L rank bx tx c hsb,
        (hev _ (by decide) hlb).trans hvb⟩,
      ⟨_, (hl3 _ (by decide)).trans hle, k22Var_notW L rank bx tx c hse,
        (hev _ (by decide) hle).trans hve⟩⟩, ?_, ?_,
      fun m hm r hmem _ => absurd hmem (hfree' m (List.mem_append_left _ hm) r),
      (hX.lookup (by decide)).trans hnt, (hX.lookup (by decide)).trans hth⟩,
    fun m hm r hmem _ => absurd hmem (hfree' m (List.mem_append_right _ hm) r)⟩
  · rw [hn3]; simp [List.lookup, rankShAlloc]
  · simp [k22View, Allocation.addr, rankShAlloc, AllocForm.space, hcta, hstR]
  · rw [hl3 _ (by decide), hX2.lookup (by decide)]; exact htx1
  · rw [hfx3, hfx2, hfx1]; simpa [rankShAlloc, expShAlloc] using hfj
  · rw [hfx3, hfx2, hfx1]; simpa [rankShAlloc, expShAlloc] using hfi

/-- UNSIGNED. **`K22SegInv` carried to the resumed cursor.** If the head walk's end frame `g3`
meets `K22SegInv`, so does the frame of a cursor `p2` whose names are `g3`'s under the two phase
bindings and whose fixed names are `g3`'s (`genK22C_clearBarrier_resume_names`), in any memory `σ`
where the two range scalars read as in `g3` (`genK22C_seg_scalar_join_rank` on runs). -/
theorem k22SegInv_resume {L : LayoutParams} {rank : Rank} {bx tx : Nat} {W : Set Addr}
    {g3 : Expr.Frame} {p2 : Cursor} {σ : DistState} (hS : K22SegInv L rank bx tx W g3)
    (hnames : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (hfx : p2.fixed = g3.fixed)
    (hb : Expr.eval (p2.frame σ) (sc `rank_begin_idx) = Expr.eval g3 (sc `rank_begin_idx))
    (he : Expr.eval (p2.frame σ) (sc `rank_end_idx) = Expr.eval g3 (sc `rank_end_idx)) :
    K22SegInv L rank bx tx W (p2.frame σ) := by
  have hl : ∀ n, (n == SyncCut.phaseName) = Bool.false →
      (p2.frame σ).names.lookup n = g3.names.lookup n := fun n hn => by
    show p2.names.lookup n = _
    rw [hnames, lookup_cons_ne hn, lookup_cons_ne hn]
  have hR : ∀ {Ns : List Name}, RegionsIn Ns W g3 → RegionsIn Ns W (p2.frame σ) := by
    intro Ns h m hm r hmem
    change (m, Expr.Scalar.region r) ∈ p2.names at hmem
    rw [hnames] at hmem
    rcases List.mem_cons.1 hmem with hq | hmem
    · cases hq
    rcases List.mem_cons.1 hmem with hq | hmem
    · cases hq
    exact h m hm r hmem
  have hfx' : (p2.frame σ).fixed = g3.fixed := hfx
  obtain ⟨⟨⟨⟨r1, h1, h1'⟩, ⟨r2, h2, h2'⟩, h3, ⟨r4, h4, h4w, h4e⟩, ⟨r5, h5, h5w, h5e⟩⟩, hj, hi, hT,
    hnt, hth⟩, hH⟩ := hS
  exact ⟨⟨⟨⟨r1, (hl _ (by decide)).trans h1, h1'⟩, ⟨r2, (hl _ (by decide)).trans h2, h2'⟩,
      (hl _ (by decide)).trans h3, ⟨r4, (hl _ (by decide)).trans h4, h4w, hb.trans h4e⟩,
      ⟨r5, (hl _ (by decide)).trans h5, h5w, he.trans h5e⟩⟩, by rw [hfx']; exact hj,
      by rw [hfx']; exact hi, hR hT, (hl _ (by decide)).trans hnt, (hl _ (by decide)).trans hth⟩,
    hR hH⟩


/-! ## 27. The count-2 frame fact along runs (round 12, `hfrF`)

Coordinator decision (tier A, round 12): a run invariant of this module, not a clause of writer
1's `K22Seen`. `K22ChainInv` follows one launch thread `a` of a rank CTA from its start cursor
`p0` through the head segment `DL:78–120` and both halves of the clear barrier, by its issued-event
count: at count 0 it is at `p0` or waits at half 0 with the continuation the head segment produced;
at count 1 it is at that continuation's cursor `p1` or waits at half 1 with `p1`'s cut; at count 2
a ready cursor is the continuation `p2` of that cut. A ready cursor arises only from a fired group
(a segment step leaves the thread waiting or finished), so the count-2 clause covers every ready
cursor at count 2. Each clause keeps the head stretch `K22HeadStretch`: the configuration `s0` at
`p0`, the head step from it, and a run from there in which the thread owns only its barrier halves
and the empty segment between them (`K22OwnQ`). The stretch is what the join needs
(`genK22C_seg_scalar_join_runQ`). The steps of other choices are bounded by the named premise
`hown`: they append no occurrence owned by a thread `(c, ·, t)`. -/

/-- The seven facts of the head walk `DL:78–120` from frame `f` that
`genK22C_clearBarrier_curSim` asks. -/
def K22HeadRuns (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (w : Worker) (tx : Nat)
    (f g1 g2 g3 : Expr.Frame) : Prop :=
  (stmtsFx w ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt w.mode w.support w.rounding k22Plan)).run f = .ok g1 ∧
    Expr.eval g1 expertGuard = .ok (.boolean Bool.false) ∧
    (stmtsFx w (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt w.mode w.support w.rounding k22Plan)).run g1 = .ok g2 ∧
    Expr.eval g2 rankGuard = .ok (.boolean Bool.true) ∧
    (stmtsFx w ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt w.mode w.support w.rounding k22Plan)).run g2 = .ok g3 ∧
    SyncCut.threadsOf g3.names = .ok 256 ∧ SyncCut.phaseOf g3.names = .ok 0

/-- UNSIGNED helper. **The cursor between the clear-barrier halves has no pending word**: under
the premises of `genK22C_clearBarrier_resume_names`, the cursor `p1` the arrival resumes with has
an empty local prefix and no pending word (`syncThreads_round_mid`). -/
theorem genK22C_clearBarrier_midD (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {c : Cta} {g t : Nat}
    {tx : Nat} (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {g1 g2 g3 : Expr.Frame} (hH : K22HeadRuns cfg clearCfg ctx tx (p.frame σ) g1 g2 g3)
    {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half c 256 0, .noValue⟩ [] k1)
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k1 vs = .ok p1) :
    p1.code = [] ∧ p1.pending = none := by
  obtain ⟨h1, hg1, h2, hg2, h3, hn, hk⟩ := hH
  obtain ⟨-, -, -, -, -, -, -, -, -, hsite⟩ := genK22C_body_split cfg clearCfg h he hr
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  let rest := (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16
  have hres : (Nested.resume p (DL85Insertion.barrier :: rest)).rest = Cursor.syncThreads :: rest := by
    show (DL85Insertion.barrier :: rest).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hk0 : SyncCut.phaseOf g3.names = .ok (2 * 0) := hk
  have hterm' : (Nested.resume p (DL85Insertion.barrier :: rest)).terminal = none := by
    simp [Nested.resume, hterm]
  obtain ⟨k1', hk1, -⟩ := Cursor.syncThreads_round (p := Nested.resume p (DL85Insertion.barrier :: rest))
    (layout := layout) hag hterm' hres hn hk0
  have hnext' : (Nested.program ctx layout
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup ⟨ctx.agent, SyncCut.half c 256 0, .noValue⟩ [] k1' := by
    have hw : Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
        .seq (LocalWord.writeback ctx p.pending)
          (Nested.walkL ctx p.signals (Nested.check ctx layout p) p.todo []
            (.leaf (Nested.check ctx layout p []) [])
            (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) := by
      unfold Nested.walk
      rw [if_pos hnest]
    have hwalk := genK22C_clearBarrier_walk cfg clearCfg h he hr ctx (Nested.check ctx layout p)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)
      (.leaf (Nested.check ctx layout p []) []) _ _ (k22LowBody_split cfg clearCfg tx)
      (k22LowBody_head_free cfg clearCfg tx) h1 hg1 h2 hg2 h3
    have hchk : Nested.check ctx layout p (DL85Insertion.barrier :: rest) g3 = .ok () := by
      simp only [Nested.check, hk1]
      rfl
    show ((Except.ok p : Except String Cursor) >>= fun p => (Nested.walk ctx layout p _).run (p.frame σ) >>=
      fun fr => (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
    simp only [bind, Except.bind]
    rw [hw]
    simp only [Walk.seq, hpend, LocalWord.writeback, Fx.ok]
    have hb1 : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String (Expr.Frame × List Statement)),
        (Except.ok x >>= k) = k x := fun _ _ => rfl
    rw [hb1, htodo, hsig]
    erw [hwalk]
    simp only [Functor.map, Except.map]
    erw [hchk]
    show ((Cursor.cutAfter ctx (Nested.resume p (DL85Insertion.barrier :: rest)) layout g3).toOption.getD .finish) = _
    rw [hk1]
    rfl
  rw [hnext'] at hnext
  injection hnext with _ _ hkk
  subst hkk
  obtain ⟨hc, hp, -⟩ := syncThreads_round_mid (m := 0) hag hterm' hres hn hk0 hk1 hp1
  exact ⟨hc, hp⟩

/-- A fired group appends one issued occurrence of its program per member. -/
theorem fireGroup_seen {P : Type} {l : Launch P} {b : Agent} {m final : Machine}
    {xs : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (h : FireGroup l b m xs final vs) (a : Agent) :
    seenOf final.history a = seenOf m.history a + (if b = a then xs.length else 0) := by
  induction h with
  | nil => simp
  | cons _ _ _ _ _ ih =>
    rw [ih]
    show seenOf (_ ++ _) a + _ = _
    rw [seenOf_append]
    by_cases hb : b = a
    · simp [seenOf, issuedBy, hb]
      omega
    · simp [seenOf, issuedBy, hb]

/-- A run extended by one step. -/
theorem k22_run_snoc {P : Type} {l : Launch P} {s t u : Config P} {cs : Schedule} {ch : Choice}
    (r : Run l s cs t) (st : step l t ch u) : Run l s (cs ++ [ch]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons first _ ih => exact .cons first (ih st)

/-- A step of another choice leaves agent `a`'s cursor and count unchanged. -/
theorem k22_step_other {P : Type} {l : Launch P} {x y : Config P} {ch : Choice} {a : Agent}
    (st : step l x ch y) (hch : ch ≠ .agent a) :
    y.pc a = x.pc a ∧ seenOf y.history a = seenOf x.history a := by
  cases st with
  | @segment b _ _ _ atPC _ _ _ _ =>
    have hb : a ≠ b := fun e => hch (by rw [e])
    exact ⟨Function.update_of_ne hb _ _, seenOf_seg _ _ _ _ _⟩
  | @fire b _ _ _ fin _ atPC _ events =>
    have hb : b ≠ a := fun e => hch (by rw [e])
    refine ⟨Function.update_of_ne (Ne.symm hb) _ _, ?_⟩
    show seenOf fin.history a = _
    rw [fireGroup_seen events a, if_neg hb, Nat.add_zero]
  | deliver =>
    refine ⟨rfl, ?_⟩
    show seenOf (_ ++ _) a = _
    simp [seenOf, issuedBy]

/-- UNSIGNED. The occurrences thread `(w.cta, g, t)` may own in its head stretch: none owned by a
thread `(w.cta, ·, t)`, an issued block-barrier half of the thread, or an empty segment of `A`. -/
def K22OwnQ (w : Worker) (g t : Nat) (A : Agent) (o : Occurrence) : Prop :=
  (∀ g', o.owner ≠ .thread w.cta g' t) ∨
    (∃ e k, o = .issued (.thread w.cta g t) e ∧ e.event = SyncCut.half w.cta 256 k) ∨
    o = .segment A ∅ ∅

/-- UNSIGNED. **The local-cells fact across the thread's barrier halves and empty segments**:
`genK22C_local_frame_barrier` with empty segments of any agent allowed too (they access no
cell). -/
theorem genK22C_local_frame_barrierQ (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {s u : Config (Except String Cursor)} {cs : Schedule}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u) {w : Worker} {g t : Nat} {A : Agent}
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext, K22OwnQ w g t A o)
    {a : Allocation} (hl : a.form.lifetime = .thread) (off : Nat) :
    u.mem.cell (a.addr w.cta t off) = s.mem.cell (a.addr w.cta t off) := by
  obtain ⟨ext', he', hacc'⟩ := run_appended_accessible r
  refine run_cell_frame r (genK22C_segFrame env σ threads (vals := vals) cfg clearCfg) fun ext he o ho k m hacc => ?_
  have : ext = ext' := List.append_cancel_left (he.symm.trans he')
  subst this
  rcases hnt _ he o ho with hno | ⟨e, k', rfl, hev⟩ | rfl
  · obtain ⟨g', hg⟩ := accessibleAt_local (Allocation.addr_space_thread hl w.cta t off)
      (hacc' o ho _ k m hacc)
    exact hno g' hg
  · exact syncCut_half_noAccess (x := .issued (.thread w.cta g t) e) (a := e.actor) (c := w.cta)
      (n := 256) (k := k') (by simp [Occurrence.event?, hev]) _ k m hacc
  · revert hacc
    cases k <;> cases m <;> simp [Occurrence.access]

/-- UNSIGNED. **The join with empty segments allowed** (`genK22C_seg_scalar_join_run` under
`K22OwnQ`): along a stretch after the head step in which thread `a` owns only its barrier halves
and empty segments, a head scalar bound to its `int32` cell reads at the resumed cursor `p2` as in
the head walk's end frame `g3`. -/
theorem genK22C_seg_scalar_join_runQ (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    {s0 s u : Config (Except String Cursor)} {cs : Schedule} {p : Cursor}
    (hpc : s0.pc a.threadAgent = some (.ready (.ok p))) {g t tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (hag : a.worker.agent = .thread a.worker.cta g t) {g1 g2 g3 : Expr.Frame}
    (hH : K22HeadRuns cfg clearCfg a.worker tx (p.frame s0.mem) g1 g2 g3)
    (hstep : step (genLaunchC env σ threads vals cfg clearCfg) s0 (.agent a.threadAgent) s)
    (r : Run (genLaunchC env σ threads vals cfg clearCfg) s cs u)
    (htid : a.worker.tid = some t)
    (hnt : ∀ ext, u.history = s.history ++ ext → ∀ o ∈ ext, K22OwnQ a.worker g t a.threadAgent o)
    {n : Name} (hstn : a.worker.storage n = n.toString) (hnp : (n == SyncCut.phaseName) = Bool.false)
    {p2 : Cursor}
    (hnames : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (hfl : p2.floats = g3.floats)
    (hl : g3.names.lookup n = some (.region (k22Var a.worker n))) :
    Expr.eval (p2.frame u.mem) (sc n) = Expr.eval g3 (sc n) := by
  obtain ⟨h1, hg1, h2, hg2, h3, hn, hk⟩ := hH
  have e0 : ({ (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } : Addr) =
      (⟨n, .var (.string "int32") none⟩ : Allocation).addr a.worker.cta t 0 := by
    simp [k22Var, Allocation.addr, htid, hstn]
  have hs : s.mem = g3.memory :=
    genK22C_clearBarrier_segMem env σ threads (vals := vals) cfg clearCfg h he hr hth hpc htodo hsig hpend hterm
      hag (by rw [hsig, htodo]; exact k22Low_noLoopHide cfg clearCfg tx) h1 hg1 h2 hg2 h3 hn hk hstep
  refine eval_sc_cell0 hl rfl ?_ hfl ?_
  · show p2.names.lookup n = _
    rw [hnames, lookup_cons_ne hnp, lookup_cons_ne hnp]
  · rw [e0, hs.symm]
    exact genK22C_local_frame_barrierQ env σ threads (vals := vals) cfg clearCfg r hnt rfl 0

/-- The start cursor of a launch thread of K22 (`genLaunchC_start_lowered`). -/
abbrev k22P0 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (f0 : Expr.Frame) (tx : Nat) :
    Cursor :=
  Cursor.start f0 (k22LowBody cfg clearCfg tx) []

/-- The clear-barrier half `k` of launch thread `a`. -/
abbrev k22Half (a : ScaleArgs) (k : Nat) : Emission :=
  ⟨a.worker.agent, SyncCut.half a.worker.cta 256 k, .noValue⟩

/-- UNSIGNED. **The head stretch** of launch thread `a` up to configuration `x`: a configuration
`s0` with memory `σ0` where `a` is at its start cursor, the head step from `s0` (whose next event
is half 0 with continuation `k1`), and a run from its end to `x` in which every appended
occurrence meets `K22OwnQ`. -/
def K22HeadStretch (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int))
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (a : ScaleArgs) (g t tx : Nat)
    (f0 : Expr.Frame) (x : Config (Except String Cursor)) (σ0 : DistState)
    (k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  ∃ s0 s cs, s0.pc a.threadAgent = some (.ready (.ok (k22P0 cfg clearCfg f0 tx))) ∧ s0.mem = σ0 ∧
    step (genLaunchC env σ threads vals cfg clearCfg) s0 (.agent a.threadAgent) s ∧
    Run (genLaunchC env σ threads vals cfg clearCfg) s cs x ∧
    (∀ ext, x.history = s.history ++ ext → ∀ o ∈ ext, K22OwnQ a.worker g t a.threadAgent o) ∧
    (Nested.program a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
        (.ok (k22P0 cfg clearCfg f0 tx)) σ0 = .emitGroup (k22Half a 0) [] k1

theorem k22HeadStretch_step {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {vals : List (Name × Int)} {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    {a : ScaleArgs} {g t tx : Nat} {f0 : Expr.Frame} {x y : Config (Except String Cursor)}
    {σ0 : DistState} {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {ch : Choice} (hS : K22HeadStretch env σ threads vals cfg clearCfg a g t tx f0 x σ0 k1)
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y)
    (hq : ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext, K22OwnQ a.worker g t a.threadAgent o) :
    K22HeadStretch env σ threads vals cfg clearCfg a g t tx f0 y σ0 k1 := by
  obtain ⟨s0, s, cs, h0, hm, hs, r, hQ, hn⟩ := hS
  obtain ⟨e1, he1⟩ := st.keeps.1
  obtain ⟨e0, he0⟩ := r.history_ext
  refine ⟨s0, s, cs ++ [ch], h0, hm, hs, k22_run_snoc r st, fun ext he o ho => ?_, hn⟩
  rw [he1, he0, List.append_assoc] at he
  obtain rfl := List.append_cancel_left he
  rcases List.mem_append.1 ho with ho | ho
  · exact hQ e0 he0 o ho
  · exact hq e1 (by rw [he1]) o ho

/-- UNSIGNED. **The clear-barrier chain** of launch thread `a` at configuration `x`, by its count
of issued events (see the section note). -/
def K22ChainInv (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int))
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (a : ScaleArgs) (g t tx : Nat)
    (f0 : Expr.Frame) (x : Config (Except String Cursor)) : Prop :=
  (seenOf x.history a.threadAgent = 0 →
    x.pc a.threadAgent = some (.ready (.ok (k22P0 cfg clearCfg f0 tx))) ∨
      ∃ σ0 k1, K22HeadStretch env σ threads vals cfg clearCfg a g t tx f0 x σ0 k1 ∧
        x.pc a.threadAgent = some (.waiting (k22Half a 0) [] k1)) ∧
  (seenOf x.history a.threadAgent = 1 → ∃ σ0 k1 vs p1,
    K22HeadStretch env σ threads vals cfg clearCfg a g t tx f0 x σ0 k1 ∧ k1 vs = .ok p1 ∧
      (x.pc a.threadAgent = some (.ready (.ok p1)) ∨
        ∃ σ1 k2, p1.cutAfter a.worker a.signalRegion (p1.frame σ1) =
            .ok (.emitGroup (k22Half a 1) [] k2) ∧
          x.pc a.threadAgent = some (.waiting (k22Half a 1) [] k2))) ∧
  (seenOf x.history a.threadAgent = 2 → ∀ p, x.pc a.threadAgent = some (.ready (.ok p)) →
    ∃ σ0 k1 vs p1 σ1 k2 ws, K22HeadStretch env σ threads vals cfg clearCfg a g t tx f0 x σ0 k1 ∧
      k1 vs = .ok p1 ∧
      p1.cutAfter a.worker a.signalRegion (p1.frame σ1) = .ok (.emitGroup (k22Half a 1) [] k2) ∧
      k2 ws = .ok p)

/-- UNSIGNED helper. **The head segment's next event and the cursor between the halves**, at
every memory, from the head facts (`genK22C_clearBarrier_curSim`, `genK22C_clearBarrier_midD`). -/
theorem genK22C_chain_cur (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (a : ScaleArgs) {g t tx : Nat}
    (hag : a.worker.agent = .thread a.worker.cta g t) (f0 : Expr.Frame) (σ' : DistState)
    {g1 g2 g3 : Expr.Frame}
    (hH : K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3) :
    ∃ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok (k22P0 cfg clearCfg f0 tx)) σ' = .emitGroup (k22Half a 0) [] k1 ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ p1.pending = none ∧
        ∀ σ1, ∃ k2, p1.cutAfter a.worker a.signalRegion (p1.frame σ1) =
            .ok (.emitGroup (k22Half a 1) [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = k22RankRest cfg clearCfg ∧ p2.pending = none := by
  obtain ⟨h1, hg1, h2, hg2, h3, hn, hk⟩ := hH
  obtain ⟨k1, hk1, -, hp⟩ := genK22C_clearBarrier_curSim cfg clearCfg h he hr L 0 tx a.worker
    a.signalRegion (k22P0 cfg clearCfg f0 tx) rfl rfl rfl rfl hag σ' h1 hg1 h2 hg2 h3 hn hk [] 0
  refine ⟨k1, hk1, fun vs => ?_⟩
  obtain ⟨p1, hp1, hc, -, hcut⟩ := hp vs
  have hm := genK22C_clearBarrier_midD cfg clearCfg h he hr a.worker a.signalRegion _ rfl rfl rfl rfl
    hag σ' ⟨h1, hg1, h2, hg2, h3, hn, hk⟩ hk1 hp1
  refine ⟨p1, hp1, hc, hm.2, fun σ1 => ?_⟩
  obtain ⟨k2, hk2, hp2⟩ := hcut σ1
  exact ⟨k2, hk2, fun ws => (hp2 ws).imp fun _ h => ⟨h.1, h.2.1, h.2.2.2.1⟩⟩

/-- A segment step of agent `a` from a ready cursor: the next cursor and the appended segment. -/
theorem k22_step_segment {P : Type} {l : Launch P} {x y : Config P} {a : Agent} {pc : P}
    (st : step l x (.agent a) y) (hpc : x.pc a = some (.ready pc)) :
    y.pc a = ((l.program a).next pc x.mem).cursor ∧
      y.history = x.history ++ [.segment a (((l.program a).segment pc).reads x.mem)
        (((l.program a).segment pc).writes x.mem)] := by
  cases st with
  | segment atPC code _ _ _ =>
    rw [hpc] at atPC
    cases atPC
    subst code
    exact ⟨Function.update_self _ _ _, rfl⟩
  | fire atPC => rw [hpc] at atPC; cases atPC

/-- A fired singleton bump or wait of agent `a`: the resumed cursor and the appended event. -/
theorem k22_step_fire {P : Type} {l : Launch P} {x y : Config P} {a : Agent} {e : Emission}
    {k : List (Option VeriTile.Triton.MemCell) → P} (st : step l x (.agent a) y)
    (hpc : x.pc a = some (.waiting e [] k))
    (hev : (∃ b, e.event = .bump b) ∨ ∃ c cmp n md, e.event = .wait c cmp n md) :
    ∃ vs, y.pc a = some (.ready (k vs)) ∧ y.history = x.history ++ [.issued a e] := by
  cases st with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | @fire _ _ _ _ fin vals atPC _ events =>
    rw [hpc] at atPC
    cases atPC
    exact ⟨vals, Function.update_self _ _ _, (fireGroup_single_sync hev events).1⟩

/-- A fired group of agent `a` raises its count. -/
theorem k22_step_fire_seen {P : Type} {l : Launch P} {x y : Config P} {a : Agent} {e : Emission}
    {tl : List Emission} {k : List (Option VeriTile.Triton.MemCell) → P}
    (st : step l x (.agent a) y) (hpc : x.pc a = some (.waiting e tl k)) :
    seenOf x.history a < seenOf y.history a := by
  cases st with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | @fire _ _ _ _ fin vals atPC _ events =>
    rw [hpc] at atPC
    cases atPC
    show _ < seenOf fin.history a
    rw [fireGroup_seen events a, if_pos rfl]
    simp

/-- UNSIGNED helper. **`K22ChainInv` is kept by every step**, under the head facts at every
memory (`hhead`) and the named premise `hown`: a step of another choice appends no occurrence
owned by a thread `(a.worker.cta, ·, t)`. -/
theorem k22ChainInv_step (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    {x y : Config (Except String Cursor)} {ch : Choice}
    (hown : ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hI : K22ChainInv env σ threads vals cfg clearCfg a g t tx f0 x)
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y) :
    K22ChainInv env σ threads vals cfg clearCfg a g t tx f0 y := by
  obtain ⟨I0, I1, I2⟩ := hI
  by_cases hch : ch = .agent a.threadAgent
  swap
  · obtain ⟨hpc, hsn⟩ := k22_step_other st hch
    have hq : ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext, K22OwnQ a.worker g t a.threadAgent o :=
      fun ext he o ho => .inl (hown hch ext he o ho)
    refine ⟨fun h0 => ?_, fun h1 => ?_, fun h2 p hp => ?_⟩
    · rw [hsn] at h0
      rw [hpc]
      rcases I0 h0 with hp0 | ⟨σ0, k1, hS, hw⟩
      · exact .inl hp0
      · exact .inr ⟨σ0, k1, k22HeadStretch_step hS st hq, hw⟩
    · rw [hsn] at h1
      rw [hpc]
      obtain ⟨σ0, k1, vs, p1, hS, hp1, hor⟩ := I1 h1
      exact ⟨σ0, k1, vs, p1, k22HeadStretch_step hS st hq, hp1, hor⟩
    · rw [hsn] at h2
      rw [hpc] at hp
      obtain ⟨σ0, k1, vs, p1, σ1, k2, ws, hS, r1, r2, r3⟩ := I2 h2 p hp
      exact ⟨σ0, k1, vs, p1, σ1, k2, ws, k22HeadStretch_step hS st hq, r1, r2, r3⟩
  subst hch
  have hq1 : ∀ {o : Occurrence}, K22OwnQ a.worker g t a.threadAgent o →
      ∀ ext, y.history = x.history ++ ext → y.history = x.history ++ [o] →
        ∀ o' ∈ ext, K22OwnQ a.worker g t a.threadAgent o' := by
    intro o ho ext he he' o' ho'
    rw [he'] at he
    obtain rfl := List.append_cancel_left he.symm
    rw [List.mem_singleton.1 ho']
    exact ho
  have hissued : ∀ k, K22OwnQ a.worker g t a.threadAgent (.issued a.threadAgent (k22Half a k)) :=
    fun k => .inr (.inl ⟨k22Half a k, k, by rw [hA], rfl⟩)
  by_cases h0 : seenOf x.history a.threadAgent = 0
  · rcases I0 h0 with hpc | ⟨σ0, k1, hS, hw⟩
    · -- the head segment
      obtain ⟨hy, hyh⟩ := k22_step_segment st hpc
      obtain ⟨-, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
        (clearCfg := clearCfg) hth (p := k22P0 cfg clearCfg f0 tx)
        (.inl (k22Low_noLoopHide cfg clearCfg tx))
      obtain ⟨_, _, _, hH⟩ := hhead x.mem
      obtain ⟨k1, hk1, -⟩ := genK22C_chain_cur cfg clearCfg h he hr L a hag f0 x.mem hH
      rw [hnx, hk1] at hy
      have hsy : seenOf y.history a.threadAgent = 0 := by rw [hyh, seenOf_seg, h0]
      refine ⟨fun _ => .inr ⟨x.mem, k1, ⟨x, y, [], hpc, rfl, st, .nil _, fun ext he o ho => ?_, hk1⟩,
        hy⟩, fun h1 => absurd (hsy.symm.trans h1) (by decide),
        fun h2 => absurd (hsy.symm.trans h2) (by decide)⟩
      obtain rfl := List.append_cancel_left (he.symm.trans (List.append_nil _).symm)
      cases ho
    · -- the arrival
      obtain ⟨vs, hy, hyh⟩ := k22_step_fire st hw (half_sync a.worker.cta 256 0)
      have hsy : seenOf y.history a.threadAgent = 1 := by
        rw [hyh, seenOf_append, h0]; simp [seenOf, issuedBy]
      have hS2 := hS
      obtain ⟨-, -, -, -, -, -, -, -, hnext⟩ := hS2
      obtain ⟨_, _, _, hH⟩ := hhead σ0
      obtain ⟨k1', hk1', hp⟩ := genK22C_chain_cur cfg clearCfg h he hr L a hag f0 σ0 hH
      rw [hnext] at hk1'
      injection hk1' with _ _ hkk
      subst hkk
      obtain ⟨p1, hp1, -⟩ := hp vs
      refine ⟨fun h0' => absurd (hsy.symm.trans h0') (by decide), fun _ => ⟨σ0, k1, vs, p1,
        k22HeadStretch_step hS st (hq1 (hissued 0) · · hyh), hp1, .inl (by rw [hy, hp1])⟩,
        fun h2 => absurd (hsy.symm.trans h2) (by decide)⟩
  by_cases h1 : seenOf x.history a.threadAgent = 1
  · obtain ⟨σ0, k1, vs, p1, hS, hp1, hor⟩ := I1 h1
    obtain ⟨_, _, _, hH⟩ := hhead σ0
    obtain ⟨k1', hk1', hp⟩ := genK22C_chain_cur cfg clearCfg h he hr L a hag f0 σ0 hH
    have hS2 := hS
    obtain ⟨-, -, -, -, -, -, -, -, hnext⟩ := hS2
    rw [hnext] at hk1'
    injection hk1' with _ _ hkk
    subst hkk
    obtain ⟨p1', hp1', hc, hpend, hcut⟩ := hp vs
    rw [hp1] at hp1'
    injection hp1' with hpp
    subst hpp
    rcases hor with hpc | ⟨σ1, k2, hk2, hw⟩
    · -- the empty segment between the halves
      obtain ⟨hy, hyh⟩ := k22_step_segment st hpc
      obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
        (clearCfg := clearCfg) hth (p := p1) (.inr (by simp [hc, Macro.anyNestedList]))
      obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc hpend x.mem
      obtain ⟨k2, hk2, -⟩ := hcut x.mem
      have hn2 := Nested.program_next_nil a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc hpend x.mem hk2
      rw [hnx, hn2] at hy
      rw [hseg, hrd, hwr] at hyh
      have hsy : seenOf y.history a.threadAgent = 1 := by rw [hyh, seenOf_seg, h1]
      refine ⟨fun h0' => absurd (hsy.symm.trans h0') (by decide), fun _ => ⟨σ0, k1, vs, p1,
        k22HeadStretch_step hS st (hq1 (.inr (.inr rfl)) · · hyh), hp1, .inr ⟨x.mem, k2, hk2, hy⟩⟩,
        fun h2 => absurd (hsy.symm.trans h2) (by decide)⟩
    · -- the return
      obtain ⟨ws, hy, hyh⟩ := k22_step_fire st hw (half_sync a.worker.cta 256 1)
      have hsy : seenOf y.history a.threadAgent = 2 := by
        rw [hyh, seenOf_append, h1]; simp [seenOf, issuedBy]
      refine ⟨fun h0' => absurd (hsy.symm.trans h0') (by decide),
        fun h1' => absurd (hsy.symm.trans h1') (by decide), fun _ p hp => ?_⟩
      rw [hy] at hp
      injection hp with hp
      injection hp with hp
      exact ⟨σ0, k1, vs, p1, σ1, k2, ws, k22HeadStretch_step hS st (hq1 (hissued 1) · · hyh), hp1,
        hk2, hp⟩
  · -- count 2 or more: a segment leaves the thread not ready, a fired group raises the count
    have hge : 2 ≤ seenOf x.history a.threadAgent := by omega
    rcases hx : x.pc a.threadAgent with _ | (⟨pc⟩ | ⟨e, tl, k⟩)
    · exfalso
      cases st with
      | segment atPC => rw [hx] at atPC; cases atPC
      | fire atPC => rw [hx] at atPC; cases atPC
    · obtain ⟨hy, hyh⟩ := k22_step_segment st hx
      have hsy : seenOf y.history a.threadAgent = seenOf x.history a.threadAgent := by
        rw [hyh, seenOf_seg]
      refine ⟨fun h0' => absurd (hsy.symm.trans h0') (by omega),
        fun h1' => absurd (hsy.symm.trans h1') (by omega), fun _ p hp => ?_⟩
      rw [hy] at hp
      cases hn : ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).next pc x.mem <;>
        rw [hn] at hp <;> simp [Next.cursor] at hp
    · have hlt := k22_step_fire_seen st hx
      exact ⟨fun h0' => absurd h0' (by omega), fun h1' => absurd h1' (by omega),
        fun h2 => absurd h2 (by omega)⟩

/-- UNSIGNED helper. **`K22ChainInv` at the initial configuration**: the thread is at its start
cursor (`genLaunchC_start_lowered`) and has issued nothing.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem k22ChainInv_initial (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (hc : LoweredAllocs cfg) {a : ScaleArgs} (hth : threads a.threadAgent = some a) {g t tx : Nat}
    {f0 : Expr.Frame} (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (σI : DistState) :
    K22ChainInv env σ threads vals cfg clearCfg a g t tx f0
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) := by
  have hst := genLaunchC_start_lowered env σ threads (vals := vals) cfg clearCfg hc hth htxq
  rw [hf0] at hst
  refine ⟨fun _ => .inl ?_, fun h1 => absurd h1 (by simp [Launch.initial, seenOf]),
    fun h2 => absurd h2 (by simp [Launch.initial, seenOf])⟩
  show Option.map _ _ = _
  rw [hst]
  rfl

/-- UNSIGNED. **`K22ChainInv` on every run** of the generated launch from its initial
configuration, for a launch thread `a` of a rank CTA, under the head facts `hhead` and the named
premise `hown`.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_chainInv (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s) :
    K22ChainInv env σ threads vals cfg clearCfg a g t tx f0 s :=
  (run_keeps (fun x => K22ChainInv env σ threads vals cfg clearCfg a g t tx f0 x ∧
      ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x)
    (fun x ch y ⟨hI, cs', rx⟩ st => ⟨k22ChainInv_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA hag
      hhead (hown x ch y cs' rx st) hI st, cs' ++ [ch], run_append' rx (.cons st (.nil _))⟩)
    r ⟨k22ChainInv_initial env σ threads (vals := vals) cfg clearCfg hc hth htxq hf0 σI, [], .nil _⟩).1

/-- UNSIGNED. **The count-2 frame fact** (round 12, coordinator decision tier A). On every run of
the generated launch from its initial configuration, a ready cursor `p` of launch thread `a` at
count 2 is the resumed cursor of the clear barrier for the thread's own head walk: for the head
walk's end frame `g3` from the start cursor at the head step's memory `σ0`, `p` binds the phases 2
and 1 over `g3`'s names, keeps `g3`'s fixed names and float layer, holds `k22RankRest`, and has no
pending word. The head stretch to the run's end is returned too, for the join.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_count2_frame (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s) {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) (h2 : seenOf s.history a.threadAgent = 2) :
    ∃ σ0 k1, K22HeadStretch env σ threads vals cfg clearCfg a g t tx f0 s σ0 k1 ∧ ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ0) g1 g2 g3 ∧
      p.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names ∧
      p.fixed = g3.fixed ∧ p.floats = g3.floats ∧ p.todo = k22RankRest cfg clearCfg ∧
      p.pending = none := by
  obtain ⟨σ0, k1, vs, p1, σ1, k2, ws, hS, hp1, hcut, hp⟩ :=
    (genK22C_run_chainInv env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0 hhead σI hown
      r).2.2 h2 p hpc
  have hS2 := hS
  obtain ⟨-, -, -, -, -, -, -, -, hnext⟩ := hS2
  obtain ⟨g1, g2, g3, hH⟩ := hhead σ0
  obtain ⟨k1', hk1', hq⟩ := genK22C_chain_cur cfg clearCfg h he hr L a hag f0 σ0 hH
  rw [hnext] at hk1'
  injection hk1' with _ _ hkk
  subst hkk
  obtain ⟨p1', hp1', -, -, hc2⟩ := hq vs
  rw [hp1] at hp1'
  injection hp1' with hpp
  subst hpp
  obtain ⟨k2', hk2', hq2⟩ := hc2 σ1
  rw [hcut] at hk2'
  injection hk2' with hk2'
  injection hk2' with _ _ hkk
  subst hkk
  obtain ⟨p2, hp2, htodo, hpend⟩ := hq2 ws
  rw [hp] at hp2
  injection hp2 with hpp
  subst hpp
  obtain ⟨h1, hg1, h2', hg2, h3, hn, hk⟩ := hH
  obtain ⟨hnm, hfx, hfl⟩ := genK22C_clearBarrier_resume_names cfg clearCfg h he hr a.worker
    a.signalRegion (k22P0 cfg clearCfg f0 tx) rfl rfl rfl rfl hag σ0 h1 hg1 h2' hg2 h3 hn hk hnext hp1
    hcut hp
  exact ⟨σ0, k1, hS, g1, g2, g3, ⟨h1, hg1, h2', hg2, h3, hn, hk⟩, hnm, hfx, hfl, htodo, hpend⟩

/-- UNSIGNED helper. **The head facts from the frame premises** (the first part of
`genK22C_clearBarrier_curSim_head`): from a start frame `f` of a thread worker that binds `bx`, the
closure constants and the counts, with no phase binding, the head walk `DL:78–120` runs with
both guard values the rank arm needs. -/
theorem genK22C_headRuns_of_frame (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (bx tx g : Nat) (ctx : Worker) (htx : tx < 256)
    (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts)
    (hag : ctx.agent = .thread ctx.cta g tx) (htid : ctx.tid.isSome = Bool.true)
    (hst : ctx.storage `expert_begin_idx ≠ ctx.storage `expert_end_idx)
    (hst2 : ctx.storage `rank_begin_idx ≠ ctx.storage `rank_end_idx) (f : Expr.Frame)
    (hf : K22StartFrame f) (hph : f.names.lookup SyncCut.phaseName = none)
    {ne nr : Int} (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer ne))
    (hrps : f.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : f.names.lookup `num_ranks = some (.integer nr))
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne + 4 < 2^31)
    (hnrr : -2^31 ≤ nr ∧ nr < 2^31) (hrb : ((bx : Int) - (ne + 3) / 4) * 8 + 8 < 2^31)
    (hrank : 0 ≤ ((bx : Int) - (ne + 3) / 4) * 8 ∧ ((bx : Int) - (ne + 3) / 4) * 8 < nr) :
    ∃ g1 g2 g3, K22HeadRuns cfg clearCfg ctx tx f g1 g2 g3 := by
  obtain ⟨g1, h1, hb1, he1, hn1, -, hl1, -⟩ := genK22_lowHead8_ok cfg clearCfg htx ctx hctx hk hag htid
    hst f hf hbx heps hne ⟨by omega, hb⟩ ⟨hner.1, by omega⟩
  have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false) := by
    rw [eval_expertGuard hb1 he1, decide_eq_false (by rw [lt_min_iff]; omega)]
  have hbx1 : g1.names.lookup `bx = some (.integer bx) := by rw [hl1 _ (by decide)]; exact hbx
  have heps1 : g1.names.lookup `experts_per_sm = some (.integer 4) := by
    rw [hl1 _ (by decide)]; exact heps
  have hne1 : g1.names.lookup `num_experts = some (.integer ne) := by rw [hl1 _ (by decide)]; exact hne
  have hrps1 : g1.names.lookup `ranks_per_sm = some (.integer 8) := by
    rw [hl1 _ (by decide)]; exact hrps
  have hnr1 : g1.names.lookup `num_ranks = some (.integer nr) := by rw [hl1 _ (by decide)]; exact hnr
  obtain ⟨g2, h2, hrb2, hre2, hl2⟩ := genK22_rankHead6_ok ctx
    (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) hctx htid hst2 g1 hbx1 heps1
    hne1 hrps1 hnr1 hner hnrr ⟨by omega, hrb⟩
  have hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true) := by
    rw [eval_rankGuard hrb2 hre2]
    have : (decide (((bx : Int) - (ne + 3) / 4) * 8 ≥ 0) &&
        decide (((bx : Int) - (ne + 3) / 4) * 8 < min (((bx : Int) - (ne + 3) / 4) * 8 + 8) nr)) =
        Bool.true := by
      simp only [Bool.and_eq_true, decide_eq_true_eq, lt_min_iff]; omega
    rw [this]
  obtain ⟨g3, h3, hn3⟩ := genK22_rankArm2_ok ctx hag htx hctx hk g2
  have hl3 : ∀ n, n ∉ k22Head8Names → n ∉ k22RankHeadNames → n ≠ `tokens_per_rank_per_thread →
      g3.names.lookup n = f.names.lookup n := by
    intro n h8 hrh hne'
    rw [hn3]; simp only [rankShAlloc]
    rw [lookup_cons_ne (beq_false_of_ne hne'), hl2 n hrh, hl1 n h8]
  have hT : g3.names.lookup SyncCut.threadsName = g1.names.lookup SyncCut.threadsName := by
    rw [hn3]; simp (disch := decide) only [rankShAlloc, lookup_cons_ne]; exact hl2 _ (by decide)
  have hn : SyncCut.threadsOf g3.names = .ok 256 := by
    unfold SyncCut.threadsOf; rw [hT]; exact hn1
  have hk0 : SyncCut.phaseOf g3.names = .ok 0 := by
    unfold SyncCut.phaseOf; rw [hl3 _ (by decide) (by decide) (by decide), hph]
  exact ⟨g1, g2, g3, h1, hg1, by rw [k22RankHead_eq]; exact h2, hg2,
    by rw [k22RankArm_take2 cfg clearCfg h]; exact h3, hn, hk0⟩

/-- UNSIGNED helper. **The two range scalars at the head walk's end frame** are bound to their
one-cell views (`genK22_rankHead6_frame`; `DL:119–120` binds only the shared view). -/
theorem genK22C_head_rangeLookups (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) {g tx : Nat} (htx : tx < 256) (c : Worker)
    (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) (hag : c.agent = .thread c.cta g tx)
    (htid : c.tid.isSome = Bool.true) {f g1 g2 g3 : Expr.Frame}
    (hH : K22HeadRuns cfg clearCfg c tx f g1 g2 g3) :
    g3.names.lookup `rank_begin_idx = some (.region (k22Var c `rank_begin_idx)) ∧
      g3.names.lookup `rank_end_idx = some (.region (k22Var c `rank_end_idx)) := by
  obtain ⟨-, -, h2, -, h3, -, -⟩ := hH
  rw [k22RankHead_eq] at h2
  obtain ⟨hlb, hle, -, -, -⟩ := genK22_rankHead6_frame c _ hctx htid h2
  rw [k22RankArm_take2 cfg clearCfg h] at h3
  obtain ⟨hn3, -, -, -⟩ := genK22_rankArm2_frame c hag htx hctx hk h3
  have hl3 : ∀ n, (n == rankShAlloc.name) = Bool.false → g3.names.lookup n = g2.names.lookup n :=
    fun n hn => by rw [hn3]; exact lookup_cons_ne hn
  exact ⟨(hl3 _ (by decide)).trans hlb, (hl3 _ (by decide)).trans hle⟩

/-- UNSIGNED helper (round 13). The nine bindings the head `DL:78–120` adds, innermost first. -/
def k22HeadPre (c : Worker) (tx : Nat) : List (Name × Expr.Scalar) :=
  [(rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])),
    (`rank_end_idx, .region (k22Var c `rank_end_idx)),
    (`rank_begin_idx, .region (k22Var c `rank_begin_idx)),
    (`sm_begin, .region (k22Var c `sm_begin)),
    (`expert_end_idx, .region (k22Var c `expert_end_idx)),
    (`expert_begin_idx, .region (k22Var c `expert_begin_idx)),
    (expShAlloc.name, .region (k22View c.storage c.cta c.tid expShAlloc [256, 4])),
    (`tx, .integer (tx : Int)), (SyncCut.threadsName, .integer ((256 : Nat) : Int))]

/-- UNSIGNED helper (round 13). **The head walk's bindings, exactly**: the end frame `g3` of the
head walk `DL:78–120` from a `K22StartFrame` `f` binds `k22HeadPre` over `f`'s bindings. -/
theorem genK22_head_names (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) {tx : Nat} (htx : tx < 256) (c : Worker)
    (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) {g : Nat}
    (hag : c.agent = .thread c.cta g tx) (htid : c.tid.isSome = Bool.true)
    (f : Expr.Frame) (hf : K22StartFrame f) {g1 g2 g3 : Expr.Frame}
    (hH : K22HeadRuns cfg clearCfg c tx f g1 g2 g3) : g3.names = k22HeadPre c tx ++ f.names := by
  obtain ⟨h1, -, h2, -, h3, -, -⟩ := hH
  let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  obtain ⟨f3, e3, hn3, -⟩ := genK22_lowHead3_frame cfg clearCfg htx c lib hctx hk f hf
  rw [k22LowBody_take8_split, stmtsFx_append_run, e3] at h1
  change (stmtsFx c [dl89, dl90a, dl91, dl93a, dl93] lib).run f3 = .ok g1 at h1
  obtain ⟨a1, e1, h1⟩ := stmtsFx_cons_inv c lib h1
  obtain ⟨a2, e2, h1⟩ := stmtsFx_cons_inv c lib h1
  obtain ⟨a3, e3', h1⟩ := stmtsFx_cons_inv c lib h1
  obtain ⟨a4, e4, h1⟩ := stmtsFx_cons_inv c lib h1
  obtain ⟨a5, e5, h1⟩ := stmtsFx_cons_inv c lib h1
  have ha5 : a5 = g1 := Except.ok.inj h1
  rw [dl89_eq] at e1
  have m1 := (invoke_fields c _ _ e1).1
  obtain ⟨_, v2, m2, -, -⟩ := stmtFx_var_ok c lib htid `expert_begin_idx (by rw [hctx]; rfl) a1
  obtain rfl := Except.ok.inj (v2.symm.trans e2)
  obtain ⟨_, v4, m4, -, -⟩ := stmtFx_var_ok c lib htid `expert_end_idx (by rw [hctx]; rfl) a3
  obtain rfl := Except.ok.inj (v4.symm.trans e4)
  simp only [dl91, dl93, stmtFx, stepFx] at e3' e5
  have m3 := step_assign_index_names e3'
  have m5 := step_assign_index_names e5
  rw [k22RankHead_eq] at h2
  obtain ⟨b1, d1, h2⟩ := stmtsFx_cons_inv c lib h2
  obtain ⟨b2, d2, h2⟩ := stmtsFx_cons_inv c lib h2
  obtain ⟨b3, d3, h2⟩ := stmtsFx_cons_inv c lib h2
  obtain ⟨b4, d4, h2⟩ := stmtsFx_cons_inv c lib h2
  obtain ⟨b5, d5, h2⟩ := stmtsFx_cons_inv c lib h2
  obtain ⟨b6, d6, h2⟩ := stmtsFx_cons_inv c lib h2
  have hb6 : b6 = g2 := Except.ok.inj h2
  obtain ⟨_, w1, n1, -, -⟩ := stmtFx_var_ok c lib htid `sm_begin (by rw [hctx]; rfl) g1
  obtain rfl := Except.ok.inj (w1.symm.trans d1)
  obtain ⟨_, w3, n3, -, -⟩ := stmtFx_var_ok c lib htid `rank_begin_idx (by rw [hctx]; rfl) b2
  obtain rfl := Except.ok.inj (w3.symm.trans d3)
  obtain ⟨_, w5, n5, -, -⟩ := stmtFx_var_ok c lib htid `rank_end_idx (by rw [hctx]; rfl) b4
  obtain rfl := Except.ok.inj (w5.symm.trans d5)
  simp only [dl112, dl114, dl116, stmtFx, stepFx] at d2 d4 d6
  have n2 := step_assign_index_names d2
  have n4 := step_assign_index_names d4
  have n6 := step_assign_index_names d6
  rw [k22RankArm_take2 cfg clearCfg h] at h3
  obtain ⟨g', e', hn'⟩ := genK22_rankArm2_ok c hag htx hctx hk g2
  rw [e'] at h3
  cases h3
  rw [hn', ← hb6, n6, n5, n4, n3, n2, n1, ← ha5, m5, m4, m3, m2, m1, hn3]
  rfl

/-- UNSIGNED. **`hfrF`'s pending and `K22SegInv` clauses at count 2, on every run** (round 12).
On every run of the generated launch from its initial configuration, a ready cursor `p` at count
2 of a launch thread `a` (thread `tx` of rank CTA `bx`, `c.cta = layoutCta rank bx`) holds
`k22RankRest`, has no pending word, and its frame in the run's memory meets `K22SegInv` at
`k22TokLoopW`. From `genK22C_run_count2_frame` (the thread's own head walk), the head facts at
every memory (`genK22C_headRuns_of_frame`), `K22SegInv` at the head walk's end frame
(`genK22C_segInv_head`), the join along the head stretch (`genK22C_seg_scalar_join_runQ`) and
`k22SegInv_resume`. The premises are those of `genK22C_segInv_head` on the start frame `f0`, the
storage of the two range scalars, and the named premise `hown`.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_count2_segInv (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (hc : LoweredAllocs cfg) {a : ScaleArgs} (hth : threads a.threadAgent = some a) {g tx : Nat}
    {f0 : Expr.Frame} (hA : a.threadAgent = .thread a.worker.cta g tx)
    (hag : a.worker.agent = .thread a.worker.cta g tx)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (htx : tx < 256) (hctx : a.worker.allocs = k22Allocs)
    (hk : K22Consts a.worker.consts) (htid : a.worker.tid = some tx)
    (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hstR : a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hstE : a.worker.storage `expert_begin_idx ≠ a.worker.storage `expert_end_idx)
    (hst : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx)
    (hsb : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      a.worker.storage `rank_begin_idx ≠ a.worker.storage n)
    (hse : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      a.worker.storage `rank_end_idx ≠ a.worker.storage n)
    (hstb : a.worker.storage `rank_begin_idx = (`rank_begin_idx : Name).toString)
    (hste : a.worker.storage `rank_end_idx = (`rank_end_idx : Name).toString)
    (hf : K22StartFrame f0) (hph : f0.names.lookup SyncCut.phaseName = none)
    (hbx : f0.names.lookup `bx = some (.integer bx))
    (heps : f0.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f0.names.lookup `num_experts = some (.integer L.numExperts))
    (hrps : f0.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : f0.names.lookup `num_ranks = some (.integer L.numRanks))
    (htok : ∃ r, f0.names.lookup `is_token_in_rank = some (.region r) ∧
      r.base = ⟨.global rank, "is_token_in_rank", 0⟩ ∧
      r.axes = Expr.denseAxes [L.numTokens, L.numRanks])
    (hnt : f0.names.lookup `num_tokens = some (.integer L.numTokens))
    (hth' : f0.names.lookup `threads = some (.integer 256))
    (hfi : f0.fixed.contains `i = Bool.false) (hfj : f0.fixed.contains `j = Bool.false)
    (hfree : ∀ m ∈ k22TokNames ++ rankHeadScalars, f0.names.lookup m = none)
    (h4 : L.expertsPerSM = 4) (h8 : L.ranksPerSM = 8) (hsm : L.smBegin ≤ bx)
    (hlt : L.rankBegin bx < L.numRanks) (hb : bx * 4 + 4 < 2^31) (hner : L.numExperts + 4 < 2^31)
    (hnrr : L.numRanks < 2^31) (hrb8 : L.rankBegin bx + 8 < 2^31)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' tx) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s) {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) (h2 : seenOf s.history a.threadAgent = 2) :
    p.todo = k22RankRest cfg clearCfg ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      p.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) ::
        (k22HeadPre a.worker tx ++ f0.names) := by
  have htid' : a.worker.tid.isSome = Bool.true := by rw [htid]; rfl
  have hsm' : (L.numExperts + 4 - 1) / 4 ≤ bx := by
    simpa [LayoutParams.smBegin, h4] using hsm
  have key : ((bx : Int) - ((L.numExperts : Int) + 3) / 4) * 8 = (L.rankBegin bx : Int) := by
    simp only [LayoutParams.rankBegin, LayoutParams.smBegin, h4, h8]
    omega
  have hlt' : (L.rankBegin bx : Int) < L.numRanks := by exact_mod_cast hlt
  have hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3 :=
    fun σ' => genK22C_headRuns_of_frame cfg clearCfg h bx tx g a.worker htx hctx hk hag htid' hstE hst
      _ hf hph hbx heps hne hrps hnr (by omega) ⟨by omega, by omega⟩ ⟨by omega, by omega⟩
      (by rw [key]; exact_mod_cast hrb8) ⟨by rw [key]; omega, by rw [key]; exact hlt'⟩
  obtain ⟨σ0, k1, hS, g1, g2, g3, hH, hnm, hfx, hfl, htodo, hpend⟩ :=
    genK22C_run_count2_frame env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0 hhead σI hown
      r hpc h2
  obtain ⟨s0, s', cs', hs0, hm, hstep, r', hQ, -⟩ := hS
  subst hm
  have hH' := hH
  have hpn := genK22_head_names cfg clearCfg h htx a.worker hctx hk hag htid'
    ((k22P0 cfg clearCfg f0 tx).frame s0.mem) hf hH
  obtain ⟨h1, -, h2', -, h3, -, -⟩ := hH
  have hseg := genK22C_segInv_head cfg clearCfg h L rank bx htx a.worker hctx hk hag htid' hcta hstR
    hstE hst hsb hse ((k22P0 cfg clearCfg f0 tx).frame s0.mem) hf h1 h2' h3 hbx heps hne hrps hnr htok
    hnt hth' hfi hfj hfree h4 h8 hsm hlt hb hner hnrr hrb8
  obtain ⟨hlb, hle⟩ := genK22C_head_rangeLookups cfg clearCfg h htx a.worker hctx hk hag htid' hH'
  have hjb := genK22C_seg_scalar_join_runQ env σ threads (vals := vals) cfg clearCfg h he hr hth hs0 rfl rfl rfl rfl
    hag hH' hstep r' htid hQ hstb (by decide) hnm hfl hlb
  have hje := genK22C_seg_scalar_join_runQ env σ threads (vals := vals) cfg clearCfg h he hr hth hs0 rfl rfl rfl rfl
    hag hH' hstep r' htid hQ hste (by decide) hnm hfl hle
  exact ⟨htodo, hpend, k22SegInv_resume hseg hnm hfx hjb hje, by rw [hnm, hpn]; rfl⟩

/-! ## 28. The count-2 premise `hfr` discharged (round 13)

Round 13 restates the frame premise `hfr` of `genK22C_segOcc_classify` and its consumers at count
2: it is asked only at configurations at which the thread has issued two events, which is where
the classification uses it. On runs from the initial configuration, all five clauses then follow
(`genK22C_run_count2_hfr`): the signal clause from `genK22C_run_walkG`, the pending and
`K22SegInv` clauses from `genK22C_run_count2_segInv`, and the read premise and the scope clause from
the exact bindings of the head walk (`genK22_head_names`): the count-2 cursor binds the two phases,
the head's nine bindings `k22HeadPre`, and the start frame's, which are integers for the grid
binders and the launch's tensor arguments. The tensor arguments meet two named launch premises:
those named in `k22SegReadNames` lie in `k22Extra` (`K22TensorsRead`) and every tensor region is
visible to the thread (`K22TensorsScoped`). The named premise `hown` of §27 is restated over
reachable configurations and discharged from writer 1's relation `K22SimRel` under its `LocalStep`
premise (`genK22C_hown_sim`): every agent with a cursor is a thread `(c, tx / 32, tx)`, so one
agent per `(c, tx)`, and the pending list is empty, so no transfer is outstanding. -/

/-- UNSIGNED helper (round 13). The view of an allocation of a scoped worker is visible to it. -/
theorem k22_alloc_visible {c : Worker} (hs : AllocsScoped c) {A : Allocation} (hA : A ∈ c.allocs)
    (n : String) : ViewName.Visible c.agent { A.addr c.cta (c.tid.getD 0) 0 with region := ⟨n⟩ } := by
  have := hs A hA
  unfold ViewName.Visible at this ⊢
  exact this

/-- UNSIGNED named launch premise (round 13). **`K22TensorsRead`**: every tensor argument of the
launch thread named in `k22SegReadNames` lies in `k22Extra` (the read-only input `topk_idx`). By
`k22_regionsIn_start` it is exactly the read premise at the start cursor. -/
def K22TensorsRead (L : LayoutParams) (rank : Rank) (a : ScaleArgs) : Prop :=
  ∀ n ∈ k22SegReadNames, ∀ r : Expr.Region, (n, Expr.Scalar.region r) ∈ a.tensors →
    regionSet r ⊆ k22Extra L rank

/-- UNSIGNED named launch premise (round 13). **`K22TensorsScoped`**: every tensor argument of the
launch thread is visible to its worker. -/
def K22TensorsScoped (a : ScaleArgs) : Prop := Expr.Scoped a.worker.agent a.tensors

/-- UNSIGNED helper (round 19, #2804 P9). `k22_regionsIn_start` (the direction from the tensors)
on the bound start frame: the bound captures are integers, so they bind no region. -/
theorem k22_regionsIn_startBound {a : ScaleArgs} {σ0 : DistState} {g0 : Expr.Frame}
    (hg0 : a.toExecFrameBound σ0 none = .ok g0) (Ns : List Name) (W : Set Addr)
    (code : List Statement) (σ : DistState)
    (h : ∀ n ∈ Ns, ∀ r : Expr.Region, (n, Expr.Scalar.region r) ∈ a.tensors → regionSet r ⊆ W) :
    RegionsIn Ns W ((Cursor.start g0 code []).frame σ) := by
  obtain ⟨f0, hf0, hn, -⟩ := toExecFrameBound_spec hg0
  intro n hm r hr
  have hr' : (n, Expr.Scalar.region r) ∈ g0.names := hr
  rw [hn] at hr'
  rcases List.mem_append.1 hr' with hr' | hr'
  · exact (k22_regionsIn_start hf0 Ns W code σ).2 h n hm r hr'
  · obtain ⟨i, hi⟩ := (k22_mem_boundConsts hr').1
    cases hi

/-- UNSIGNED helper (round 22, #2804 P16). `k22_regionsIn_startBound` on the dynamic start frame:
the launch dimensions are integers, so they bind no region. -/
theorem k22_regionsIn_startDyn {a : ScaleArgs} {σ0 : DistState} {g0 : Expr.Frame} {q : Program}
    {vals : List (Name × Int)} (hg0 : a.toExecFrameDyn (q.launchDims vals) σ0 none = .ok g0)
    (Ns : List Name) (W : Set Addr) (code : List Statement) (σ : DistState)
    (h : ∀ n ∈ Ns, ∀ r : Expr.Region, (n, Expr.Scalar.region r) ∈ a.tensors → regionSet r ⊆ W) :
    RegionsIn Ns W ((Cursor.start g0 code []).frame σ) := by
  obtain ⟨f0, hf0, hn, -⟩ := toExecFrameDyn_spec hg0
  intro n hm r hr
  have hr' : (n, Expr.Scalar.region r) ∈ g0.names := hr
  rw [hn] at hr'
  rcases List.mem_append.1 hr' with hr' | hr'
  · exact k22_regionsIn_startBound hf0 Ns W code σ h n hm r hr'
  · simp only [Program.launchDims, List.mem_filterMap, dimValue] at hr'
    obtain ⟨m, -, hm'⟩ := hr'
    split at hm'
    · split at hm' <;> simp at hm'
    · simp at hm'

/-- UNSIGNED (round 13). **The read premise and the scope clause at the count-2 cursor.** A cursor
`p` that binds the two phases over the head's bindings `k22HeadPre` and the start frame `f0` of
`ScaleArgs.toExecFrame` meets the read premise `RegionsIn k22SegReadNames (k22Extra L rank)` and
is scoped to the worker, in every memory, under `K22TensorsRead` and `K22TensorsScoped`. The head
binds the two range scalars to thread-local one-cell views and its other regions under names
outside `k22SegReadNames`; all of its views are the worker's allocations (`AllocsScoped`).
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem k22_count2_read_scoped (L : LayoutParams) (rank : Rank) (a : ScaleArgs) (tx : Nat)
    (hctx : a.worker.allocs = k22Allocs) {σ0 : DistState} {f0 : Expr.Frame} {q : Program}
    {vals : List (Name × Int)}
    (hf0 : a.toExecFrameDyn (q.launchDims vals) σ0 none = .ok f0) (hTr : K22TensorsRead L rank a)
    (hTs : K22TensorsScoped a) {p : Cursor}
    (hnames : p.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) ::
      (k22HeadPre a.worker tx ++ f0.names)) (σ : DistState) :
    RegionsIn k22SegReadNames (k22Extra L rank) (p.frame σ) ∧
      Expr.Scoped a.worker.agent (p.frame σ).names := by
  have h0 := k22_regionsIn_startDyn hf0 _ _ [] σ0 hTr
  have hS0 : ∀ n r, (n, Expr.Scalar.region r) ∈ f0.names →
      ViewName.Visible a.worker.agent r.base := by
    intro n r hm
    have := k22_regionsIn_startDyn hf0 [n] {q | ViewName.Visible a.worker.agent q} [] σ0
      (fun n' _ r' hr' q hq => by
        have hv := hTs n' r' hr'
        show ViewName.Visible _ q
        unfold ViewName.Visible at hv ⊢
        rw [hq.1]
        exact hv) n (List.mem_singleton_self _) r hm
    exact this ⟨rfl, rfl⟩
  have hsc := k22Worker_allocsScoped a
  have hv : ∀ n, a.worker.allocs.find? (·.name == n) = some ⟨n, .var (.string "int32") none⟩ →
      ViewName.Visible a.worker.agent (k22Var a.worker n).base :=
    fun n hn => k22_alloc_visible hsc (List.mem_of_find?_eq_some hn) _
  have hE : expShAlloc ∈ a.worker.allocs := by
    rw [hctx]; exact List.mem_of_getElem? k22Allocs_shaped.1
  have hRk : rankShAlloc ∈ a.worker.allocs := by
    rw [hctx]; exact List.mem_of_getElem? k22Allocs_shaped.2.1
  have hloc : ∀ n, regionSet (k22Var a.worker n) ⊆ k22Extra L rank :=
    fun n q hq => .inl ⟨_, _, hq.1⟩
  constructor
  · intro n hn r hmem
    change (n, Expr.Scalar.region r) ∈ p.names at hmem
    rw [hnames] at hmem
    simp only [k22HeadPre, List.cons_append, List.mem_cons, Prod.mk.injEq, reduceCtorEq,
      and_false, false_or, Expr.Scalar.region.injEq] at hmem
    rcases hmem with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
      ⟨rfl, rfl⟩ | hmem
    · exact absurd hn (by decide)
    · exact hloc _
    · exact hloc _
    · exact absurd hn (by decide)
    · exact absurd hn (by decide)
    · exact absurd hn (by decide)
    · exact absurd hn (by decide)
    · exact h0 n hn r hmem
  · intro n r hmem
    change (n, Expr.Scalar.region r) ∈ p.names at hmem
    rw [hnames] at hmem
    simp only [k22HeadPre, List.cons_append, List.mem_cons, Prod.mk.injEq, reduceCtorEq,
      and_false, false_or, Expr.Scalar.region.injEq] at hmem
    rcases hmem with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
      ⟨rfl, rfl⟩ | hmem
    · exact k22_alloc_visible hsc hRk _
    · exact hv _ (by rw [hctx]; rfl)
    · exact hv _ (by rw [hctx]; rfl)
    · exact hv _ (by rw [hctx]; rfl)
    · exact hv _ (by rw [hctx]; rfl)
    · exact hv _ (by rw [hctx]; rfl)
    · exact k22_alloc_visible hsc hE _
    · exact hS0 n r hmem

/-- UNSIGNED (round 13). **`hown` from the launch shape.** Under writer 1's `LocalStep` premise, on
every run of `genLaunchC` from a configuration related by `K22SimRel` (for instance the initial
pair, `genK22C_simRel_init`), a step of a choice other than thread `A = (c, t / 32, t)` appends no
occurrence owned by a thread `(c, ·, t)`: every agent with a cursor is a thread `(c', tx / 32, tx)`
(`K22SimRel.pcDomG`), so `A` is the only one at `(c, t)`, a fired group's members act as their
thread, and no transfer is outstanding (`K22SimRel.pendG`), so no delivery steps. -/
theorem genK22C_hown_sim (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {s0 : Config (Except String Cursor)} {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH s0 u0) {A : Agent} {c : Cta} {t : Nat}
    (hA : A = .thread c (t / 32) t) :
    ∀ x ch y cs, Run (genLaunchC env σ threads vals cfg clearCfg) s0 cs x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent A → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread c g' t := by
  intro x ch y cs r st hch ext he o ho g' hog
  obtain ⟨-, u, -, hRx⟩ := genK22C_sim_run_fwd env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR r
  have hdom : ∀ b, (x.pc b).isSome → b ≠ A → ∀ g'', b ≠ .thread c g'' t := by
    intro b hb hbA g'' hbe
    obtain ⟨c', tx', rfl⟩ := hRx.pcDomG b hb
    simp only [Agent.thread.injEq] at hbe
    obtain ⟨rfl, -, rfl⟩ := hbe
    exact hbA hA.symm
  cases st with
  | @segment b pc seg mem atPC code _ _ _ =>
    have hb : b ≠ A := fun e => hch (by rw [e])
    have := List.append_cancel_left he.symm
    subst this
    simp only [List.mem_singleton] at ho
    subst ho
    exact hdom b (by rw [atPC]; rfl) hb g' hog
  | @fire b hd tl k final values atPC owned events =>
    have hb : b ≠ A := fun e => hch (by rw [e])
    have hh := fireGroup_history_eq events
    have := List.append_cancel_left (he.symm.trans hh)
    subst this
    obtain ⟨e, hem, rfl⟩ := List.mem_map.1 ho
    have hw := owned e hem
    obtain ⟨c', tx', hbe⟩ := hRx.pcDomG b (by rw [atPC]; rfl)
    subst hbe
    simp only [Agent.within] at hw
    exact hdom _ (by rw [atPC]; rfl) hb g' (hw ▸ hog)
  | deliver outstanding =>
    rw [hRx.pendG] at outstanding
    simp at outstanding

/-- UNSIGNED (round 13). **`hfr` at count 2, discharged on runs from the initial configuration.**
For a launch thread `a` (thread `tx` of rank CTA `bx`), every ready cursor at count 2 on a run of
the generated launch from its initial configuration has no signals (`genK22C_run_walkG`), no
pending word and `K22SegInv` (`genK22C_run_count2_segInv`), and meets the read premise and the
scope clause (`k22_count2_read_scoped`). The premises are those of `genK22C_run_count2_segInv`
with `hown` over reachable configurations, the CTA's roster facts of `genK22C_run_walkG`, and the
two named launch premises `K22TensorsRead` and `K22TensorsScoped`.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_count2_hfr (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (hc : LoweredAllocs cfg) {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    {f0 : Expr.Frame} (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (htx : tx < 256) (hctx : a.worker.allocs = k22Allocs)
    (hk : K22Consts a.worker.consts) (htid : a.worker.tid = some tx)
    (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hstR : a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hstE : a.worker.storage `expert_begin_idx ≠ a.worker.storage `expert_end_idx)
    (hst : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx)
    (hsb : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      a.worker.storage `rank_begin_idx ≠ a.worker.storage n)
    (hse : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      a.worker.storage `rank_end_idx ≠ a.worker.storage n)
    (hstb : a.worker.storage `rank_begin_idx = (`rank_begin_idx : Name).toString)
    (hste : a.worker.storage `rank_end_idx = (`rank_end_idx : Name).toString)
    (hf : K22StartFrame f0) (hph : f0.names.lookup SyncCut.phaseName = none)
    (hbx : f0.names.lookup `bx = some (.integer bx))
    (heps : f0.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f0.names.lookup `num_experts = some (.integer L.numExperts))
    (hrps : f0.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : f0.names.lookup `num_ranks = some (.integer L.numRanks))
    (htok : ∃ r, f0.names.lookup `is_token_in_rank = some (.region r) ∧
      r.base = ⟨.global rank, "is_token_in_rank", 0⟩ ∧
      r.axes = Expr.denseAxes [L.numTokens, L.numRanks])
    (hnt : f0.names.lookup `num_tokens = some (.integer L.numTokens))
    (hth' : f0.names.lookup `threads = some (.integer 256))
    (hfi : f0.fixed.contains `i = Bool.false) (hfj : f0.fixed.contains `j = Bool.false)
    (hfree : ∀ m ∈ k22TokNames ++ rankHeadScalars, f0.names.lookup m = none)
    (h4 : L.expertsPerSM = 4) (h8 : L.ranksPerSM = 8) (hsm : L.smBegin ≤ bx)
    (hlt : L.rankBegin bx < L.numRanks) (hb : bx * 4 + 4 < 2^31) (hner : L.numExperts + 4 < 2^31)
    (hnrr : L.numRanks < 2^31) (hrb8 : L.rankBegin bx + 8 < 2^31)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' tx)
    {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hTr : K22TensorsRead L rank a) (hTs : K22TensorsScoped a) :
    ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names := by
  intro s p cs' r hpc h2 _
  have hA : a.threadAgent = .thread a.worker.cta (tx / 32) tx := by rw [hagt, hcta]
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by rw [hwag, hcta]
  obtain ⟨-, hpend, hinv, hnames⟩ := genK22C_run_count2_segInv env σ threads (vals := vals) cfg clearCfg h he hr L
    rank bx hc hth hA hag htxq hf0 htx hctx hk htid hcta hstR hstE hst hsb hse hstb hste hf hph hbx
    heps hne hrps hnr htok hnt hth' hfi hfj hfree h4 h8 hsm hlt hb hner hnrr hrb8 σ hown r hpc h2
  obtain ⟨hrd, hsc⟩ := k22_count2_read_scoped L rank a tx hctx hf0 hTr hTs hnames s.mem
  exact ⟨(genK22C_run_walkG env σ threads (vals := vals) cfg clearCfg hm hthr r hpc).2, hpend, hinv, hrd, hsc⟩

/-- UNSIGNED (round 13). **A count-2 segment occurrence on a run from the initial configuration is a
rank-segment occurrence**, with `hfr` discharged: `genK22C_segOcc_rank2` from the initial pair
related by `K22SimRel` (for instance `genK22C_simRel_init`), under writer 1's `LocalStep` premise,
with `hfr` from `genK22C_run_count2_hfr` and its `hown` from `genK22C_hown_sim`. What stays named
is `LocalStep`, the start-frame and storage premises of `genK22C_run_count2_segInv`, and the launch
premises `K22TensorsRead` and `K22TensorsScoped`.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_segOcc_rank2_init (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {cs : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs f)
    (hc : LoweredAllocs cfg) {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    {f0 : Expr.Frame} (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (htx : tx < 256) (hctx : a.worker.allocs = k22Allocs)
    (hk : K22Consts a.worker.consts) (htid : a.worker.tid = some tx)
    (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hstR : a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hstE : a.worker.storage `expert_begin_idx ≠ a.worker.storage `expert_end_idx)
    (hst : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx)
    (hsb : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      a.worker.storage `rank_begin_idx ≠ a.worker.storage n)
    (hse : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
      a.worker.storage `rank_end_idx ≠ a.worker.storage n)
    (hstb : a.worker.storage `rank_begin_idx = (`rank_begin_idx : Name).toString)
    (hste : a.worker.storage `rank_end_idx = (`rank_end_idx : Name).toString)
    (hf : K22StartFrame f0) (hph : f0.names.lookup SyncCut.phaseName = none)
    (hbx : f0.names.lookup `bx = some (.integer bx))
    (heps : f0.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f0.names.lookup `num_experts = some (.integer L.numExperts))
    (hrps : f0.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : f0.names.lookup `num_ranks = some (.integer L.numRanks))
    (htok : ∃ r, f0.names.lookup `is_token_in_rank = some (.region r) ∧
      r.base = ⟨.global rank, "is_token_in_rank", 0⟩ ∧
      r.axes = Expr.denseAxes [L.numTokens, L.numRanks])
    (hnt : f0.names.lookup `num_tokens = some (.integer L.numTokens))
    (hth' : f0.names.lookup `threads = some (.integer 256))
    (hfi : f0.fixed.contains `i = Bool.false) (hfj : f0.fixed.contains `j = Bool.false)
    (hfree : ∀ m ∈ k22TokNames ++ rankHeadScalars, f0.names.lookup m = none)
    (h4 : L.expertsPerSM = 4) (h8 : L.ranksPerSM = 8) (hsm : L.smBegin ≤ bx)
    (hlt : L.rankBegin bx < L.numRanks) (hb : bx * 4 + 4 < 2^31) (hner : L.numExperts + 4 < 2^31)
    (hnrr : L.numRanks < 2^31) (hrb8 : L.rankBegin bx + 8 < 2^31)
    {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hTr : K22TensorsRead L rank a) (hTs : K22TensorsScoped a)
    {i : Nat} {R W : Set Addr} (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h2 : seenOf (f.history.take i) a.threadAgent = 2) :
    K22SegOcc cfg clearCfg L rank bx tx a.worker (.segment a.threadAgent R W) :=
  genK22C_segOcc_rank2 env σ threads (vals := vals) cfg clearCfg h hr L rank initH hloc hR run hth hagt hwag hsm
    (genK22C_run_count2_hfr env σ threads (vals := vals) cfg clearCfg h he hr L rank bx hc hth hagt hwag htxq hf0 htx
      hctx hk htid hcta hstR hstE hst hsb hse hstb hste hf hph hbx heps hne hrps hnr htok hnt hth' hfi
      hfj hfree h4 h8 hsm hlt hb hner hnrr hrb8
      (genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR (by rw [hagt, hcta]))
      hm hthr hTr hTs)
    (by simp [Launch.initial]) hx h2

/-! ## 29. The two-thread consumers from the initial configuration, and the tensor premises (round 14)

`K22Count2Prem` bundles the per-thread premises of `genK22C_run_count2_hfr` other than the CTA's
roster facts and `hown`. With it, `genK22C_hfr_init` discharges `hfr` for one thread on runs from
the initial configuration, and the three two-thread consumers of §§23 and 25 are restated with
`hfr` (and `hfr'`) discharged for both threads. The named launch premises `K22TensorsRead` and
`K22TensorsScoped` follow from the pinned shape of the tensor arguments, `K22PinnedTensors`: every
region argument is one of the kernel's four parameters
`get_dispatch_layout_main(topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank)`,
bound to the global tensor of that name on the thread's rank. -/

/-- UNSIGNED (round 14). **One thread's premises of `genK22C_run_count2_hfr`**, other than the
CTA's roster facts (`hm`, `hthr`) and `hown` (discharged by `genK22C_hown_sim`): the lowering's
allocations, the thread's start frame `f0`, its storage, the layout bounds at `bx`, and the two
named launch premises on its tensors.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
structure K22Count2Prem (σ : DistState) (cfg : K22BarrierCfg) (vals : List (Name × Int)) (L : LayoutParams) (rank : Rank)
    (bx : Nat) (a : ScaleArgs) (tx : Nat) (f0 : Expr.Frame) : Prop where
  hc : LoweredAllocs cfg
  htxq : evalQueryNat a `T.get_thread_binding none = .ok tx
  hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0
  htx : tx < 256
  hctx : a.worker.allocs = k22Allocs
  hk : K22Consts a.worker.consts
  htid : a.worker.tid = some tx
  hcta : a.worker.cta = Layout.layoutCta rank bx
  hstR : a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread"
  hstE : a.worker.storage `expert_begin_idx ≠ a.worker.storage `expert_end_idx
  hst : a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx
  hsb : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
    a.worker.storage `rank_begin_idx ≠ a.worker.storage n
  hse : ∀ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
    a.worker.storage `rank_end_idx ≠ a.worker.storage n
  hstb : a.worker.storage `rank_begin_idx = (`rank_begin_idx : Name).toString
  hste : a.worker.storage `rank_end_idx = (`rank_end_idx : Name).toString
  hf : K22StartFrame f0
  hph : f0.names.lookup SyncCut.phaseName = none
  hbx : f0.names.lookup `bx = some (.integer bx)
  heps : f0.names.lookup `experts_per_sm = some (.integer 4)
  hne : f0.names.lookup `num_experts = some (.integer L.numExperts)
  hrps : f0.names.lookup `ranks_per_sm = some (.integer 8)
  hnr : f0.names.lookup `num_ranks = some (.integer L.numRanks)
  htok : ∃ r, f0.names.lookup `is_token_in_rank = some (.region r) ∧
    r.base = ⟨.global rank, "is_token_in_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numTokens, L.numRanks]
  hnt : f0.names.lookup `num_tokens = some (.integer L.numTokens)
  hth' : f0.names.lookup `threads = some (.integer 256)
  hfi : f0.fixed.contains `i = Bool.false
  hfj : f0.fixed.contains `j = Bool.false
  hfree : ∀ m ∈ k22TokNames ++ rankHeadScalars, f0.names.lookup m = none
  h4 : L.expertsPerSM = 4
  h8 : L.ranksPerSM = 8
  hsm : L.smBegin ≤ bx
  hlt : L.rankBegin bx < L.numRanks
  hb : bx * 4 + 4 < 2^31
  hner : L.numExperts + 4 < 2^31
  hnrr : L.numRanks < 2^31
  hrb8 : L.rankBegin bx + 8 < 2^31
  hTr : K22TensorsRead L rank a
  hTs : K22TensorsScoped a

/-- UNSIGNED (round 14). **`hfr` of one thread on runs from the initial configuration, from its
bundle**: `genK22C_run_count2_hfr` with `hown` from `genK22C_hown_sim`, under writer 1's
`LocalStep` and `K22SimRel` at the initial configuration (for instance `genK22C_simRel_init`). -/
theorem genK22C_hfr_init (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat} {f0 : Expr.Frame}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0) :
    ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 2 →
      p.todo = k22RankRest cfg clearCfg →
      p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names :=
  genK22C_run_count2_hfr env σ threads (vals := vals) cfg clearCfg h he hr L rank bx P.hc hth hagt hwag P.htxq
    P.hf0 P.htx P.hctx P.hk P.htid P.hcta P.hstR P.hstE P.hst P.hsb P.hse P.hstb P.hste P.hf P.hph
    P.hbx P.heps P.hne P.hrps P.hnr P.htok P.hnt P.hth' P.hfi P.hfj P.hfree P.h4 P.h8 P.hsm P.hlt
    P.hb P.hner P.hnrr P.hrb8
    (genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR (by rw [hagt, P.hcta]))
    hm hthr P.hTr P.hTs

/-- UNSIGNED (round 14). **Two rank-segment occurrences on a run from the initial configuration do
not conflict**, with `hfr` discharged for both threads: `genK22C_run_seg2_noConflict` with
`genK22C_hfr_init` for each thread. What stays named is `LocalStep`, `K22SimRel` at the initial
configuration, the CTA's roster facts and each thread's bundle `K22Count2Prem`. -/
theorem genK22C_run_seg2_noConflict_init (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256)
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs f)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {bx tx tx' g g' : Nat} {f0 f0' : Expr.Frame}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hne : tx ≠ tx') (hwt : a.worker.thread = some (g, tx)) (hwt' : a'.worker.thread = some (g', tx'))
    {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0) (P' : K22Count2Prem σ cfg vals L rank bx a' tx' f0')
    {i j : Nat} {R W R' W' : Set Addr}
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (h2 : seenOf (f.history.take i) a.threadAgent = 2)
    (h2' : seenOf (f.history.take j) a'.threadAgent = 2)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False :=
  genK22C_run_seg2_noConflict env σ threads (vals := vals) cfg clearCfg h hr L rank h256 P.h8.le initH hloc hR r
    hth hth' hagt hagt' hwag hwag' P.hsm P.htx P'.htx hne hwt hwt' P.hcta P'.hcta P.hctx P'.hctx
    (k22Worker_allocsScoped a) (k22Worker_allocsScoped a')
    (genK22C_hfr_init env σ threads (vals := vals) cfg clearCfg h he hr L rank bx initH hloc hR hth hagt hwag hm
      hthr P)
    (genK22C_hfr_init env σ threads (vals := vals) cfg clearCfg h he hr L rank bx initH hloc hR hth' hagt' hwag' hm
      hthr P')
    (by simp [Launch.initial]) (by simp [Launch.initial]) hx hy h2 h2' hax hay hwr

/-- UNSIGNED (round 14). **The run-level DRF classes from the counts, with `hfr` discharged for
both threads**: `genK22C_run_noRace_seen` with `genK22C_hfr_init` for each thread. -/
theorem genK22C_run_noRace_seen_init (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)}
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {tx tx' g g' : Nat} {f0 f0' : Expr.Frame}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hne : tx ≠ tx') (hwt : a.worker.thread = some (g, tx)) (hwt' : a'.worker.thread = some (g', tx'))
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0) (P' : K22Count2Prem σ cfg vals L rank bx a' tx' f0')
    {i j : Nat} {R W R' W' : Set Addr} (hij : i < j)
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hcnt : (seenOf (f.history.take i) a.threadAgent = 0 ∧
        seenOf (f.history.take j) a'.threadAgent = 2) ∨
      (seenOf (f.history.take i) a.threadAgent = 2 ∧
        seenOf (f.history.take j) a'.threadAgent = 0) ∨
      (seenOf (f.history.take i) a.threadAgent = 2 ∧
        seenOf (f.history.take j) a'.threadAgent = 2)) :
    HB (genLaunchC env σ threads vals cfg clearCfg) f.history p i j :=
  genK22C_run_noRace_seen cfg clearCfg h hr L rank h256 P.h8.le env σ threads initH hloc hR run hros
    hlen hnd hthr hinit hm hth hth' hagt hagt' hwag hwag' P.hsm P.htx P'.htx hne hwt hwt' P.hcta
    P'.hcta P.hctx P'.hctx (k22Worker_allocsScoped a) (k22Worker_allocsScoped a')
    (genK22C_hfr_init env σ threads (vals := vals) cfg clearCfg h he hr L rank bx initH hloc hR hth hagt hwag hm
      hthr P)
    (genK22C_hfr_init env σ threads (vals := vals) cfg clearCfg h he hr L rank bx initH hloc hR hth' hagt' hwag' hm
      hthr P')
    hij hx hy hax hay hwr hcnt

/-- UNSIGNED (round 14). **The DL-85 rank barrier orders the rank segment and the reductions after
it, with `hfr` discharged**: `genK22C_run1_noRace_seen` with `genK22C_hfr_init` for the first
thread (the second thread's premise there is its count, not a frame fact). -/
theorem genK22C_run1_noRace_seen_init (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)}
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {tx tx' : Nat} {f0 : Expr.Frame}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : f.history[i]? = some x)
    (hy : f.history[j]? = some y) (hpy : y.program? = some a'.threadAgent) (p : Addr)
    (hcnt : ((∃ R W, x = .segment a.threadAgent R W) ∧
        seenOf (f.history.take i) a.threadAgent = 2 ∧
        4 ≤ seenOf (f.history.take j) a'.threadAgent) ∨
      (4 ≤ seenOf (f.history.take i) a.threadAgent ∧
        seenOf (f.history.take j) a'.threadAgent = 2)) :
    HB (genLaunchC env σ threads vals cfg clearCfg) f.history p i j :=
  genK22C_run1_noRace_seen cfg clearCfg h hr L rank env σ threads initH hloc hR run hros hlen hnd
    hthr hinit hm hth hth' hagt hagt' hwag hwag' P.hsm
    (genK22C_hfr_init env σ threads (vals := vals) cfg clearCfg h he hr L rank bx initH hloc hR hth hagt hwag hm
      hthr P)
    hij hx hy hpy p hcnt

/-- The four tensor parameters of `get_dispatch_layout_main` (`DL:78`), each with the name of its
global tensor. -/
def k22Params : List (Name × VeriTile.Triton.RegionName) :=
  [(`topk_idx, "topk_idx"), (`num_tokens_per_rank, "num_tokens_per_rank"),
    (`num_tokens_per_expert, "num_tokens_per_expert"), (`is_token_in_rank, "is_token_in_rank")]

/-- UNSIGNED named launch premise (round 14). **`K22PinnedTensors`**, the pinned shape of the
tensor arguments: every region argument of the launch thread is one of the kernel's four tensor
parameters (`k22Params`), bound to the global tensor of that name on rank `rank`. Scalar
arguments (the factory captures of `K22FrameCaptures`) are not constrained. -/
def K22PinnedTensors (rank : Rank) (a : ScaleArgs) : Prop :=
  ∀ n r, (n, Expr.Scalar.region r) ∈ a.tensors →
    r.base.space = .global rank ∧ (n, r.base.region) ∈ k22Params

/-- UNSIGNED (round 14). **`K22TensorsScoped` from the pinned shape**: every region argument is
global, and a global address is visible to every agent (`ViewName.visible_global`). -/
theorem k22TensorsScoped_of_pinned {rank : Rank} {a : ScaleArgs} (hp : K22PinnedTensors rank a) :
    K22TensorsScoped a := by
  intro n r hm
  have hb : r.base = ⟨.global rank, r.base.region, r.base.offset⟩ := by rw [← (hp n r hm).1]
  rw [hb]
  exact ViewName.visible_global _ _ _ _

/-- UNSIGNED (round 14). **`K22TensorsRead` from the pinned shape**: of the names in
`k22SegReadNames` only `topk_idx` is a kernel parameter, and the pinned `topk_idx` region is the
global `topk_idx` tensor of rank `rank`, which lies in `k22Extra`. -/
theorem k22TensorsRead_of_pinned (L : LayoutParams) {rank : Rank} {a : ScaleArgs}
    (hp : K22PinnedTensors rank a) : K22TensorsRead L rank a := by
  intro n hn r hm q hq
  obtain ⟨hs, hpn⟩ := hp n r hm
  simp only [k22Params, List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hpn
  rcases hpn with ⟨rfl, hrg⟩ | ⟨rfl, -⟩ | ⟨rfl, -⟩ | ⟨rfl, -⟩
  · exact .inr (.inr ⟨hq.1.trans hs, hq.2.trans hrg⟩)
  all_goals exact absurd hn (by decide)

/-- The pinned tensor list on rank `rank`: the four parameters, each bound to its global tensor. -/
def k22PinTensors (rank : Rank) : List (Name × Expr.Scalar) :=
  k22Params.map fun q =>
    (q.1, .region { base := ⟨.global rank, q.2, 0⟩, axes := [], dtype := .int })

/-- UNSIGNED (round 14). **The pinned list has the pinned shape**: a launch thread whose tensors
are `k22PinTensors rank` followed by integer captures meets `K22PinnedTensors rank`, and so
`K22TensorsRead` and `K22TensorsScoped`. -/
theorem k22PinTensors_pinned {rank : Rank} {a : ScaleArgs} {cs : List (Name × Expr.Scalar)}
    (hcs : ∀ q ∈ cs, ∃ v, q.2 = .integer v) (ht : a.tensors = k22PinTensors rank ++ cs) :
    K22PinnedTensors rank a := by
  intro n r hm
  rw [ht] at hm
  rcases List.mem_append.1 hm with hm | hm
  · obtain ⟨⟨n', rg⟩, hq, he⟩ := List.mem_map.1 hm
    simp only [Prod.mk.injEq, Expr.Scalar.region.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    exact ⟨rfl, hq⟩
  · obtain ⟨v, hv⟩ := hcs _ hm
    cases hv

/-! ## 30. Count 3: the rank segment's run from an emitting count-2 cursor (round 15)

At count 2 a rank-CTA thread is ready at the clear barrier's resumed cursor, holding
`k22RankRest` at phase 2 with 256 threads (§27). `genK22C_rankSeg_namesExt`: the rank segment
binds only `expert_begin` and `expert_end` (the token loop keeps the names), so its run keeps the
phase and thread-count lookups (`genK22C_rankSeg_syncNames`). `genK22C_rankRest_next_run`: if the
cursor's next step emits a group, the segment ran (a failed run makes the step `.finish`).
`genK22C_rankRest_round`: then the group is the DL-85 rank barrier's arrival
`SyncCut.half c 256 2`, and `genK22C_rankBarrier_round` gives the count-3 cursor (empty code,
between the halves), the return `SyncCut.half c 256 3` and the cursor after it.
`genK22C_run_count3`: the same on every run of the launch from its initial configuration, at a
ready count-2 cursor, with the cursor facts from `genK22C_chain_curFull`. -/

/-- UNSIGNED helper (round 15). **The rank segment binds only `expert_begin` and `expert_end`.** -/
theorem genK22C_rankSeg_namesExt (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (c : Worker)
    (lib : Ops.Library) (hctx : c.allocs = k22Allocs) (htid : c.tid.isSome = Bool.true)
    {f g : Expr.Frame} (hrun : (stmtsFx c (rankSeg cfg clearCfg) lib).run f = .ok g) :
    NamesExt [`expert_begin, `expert_end] f g := by
  rw [genK22C_rankSeg_eq cfg clearCfg h hr] at hrun
  refine stmtsFx_namesExt c lib _ _ (fun s hs f g e => ?_) f g hrun
  simp only [rankHead, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
    or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl | rfl
  · exact stmtFx_var_namesExt c lib htid _ (by rw [hctx]; rfl) (by simp) f g e
  · exact stmtFx_index_namesExt c lib _ f g e
  · exact stmtFx_var_namesExt c lib htid _ (by rw [hctx]; rfl) (by simp) f g e
  · exact stmtFx_index_namesExt c lib _ f g e
  · rw [tokLoop_eq] at e
    exact NamesExt.of_eq (stmtFx_loop_names c lib e)

/-- UNSIGNED helper (round 15). **A run of the rank segment keeps the barrier phase and the block
thread count.** -/
theorem genK22C_rankSeg_syncNames (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (c : Worker)
    (lib : Ops.Library) (hctx : c.allocs = k22Allocs) (htid : c.tid.isSome = Bool.true)
    {f g : Expr.Frame} (hrun : (stmtsFx c (rankSeg cfg clearCfg) lib).run f = .ok g) :
    SyncCut.phaseOf g.names = SyncCut.phaseOf f.names ∧
      SyncCut.threadsOf g.names = SyncCut.threadsOf f.names := by
  have hx := genK22C_rankSeg_namesExt cfg clearCfg h hr c lib hctx htid hrun
  have hp : SyncCut.phaseName ∉ [`expert_begin, `expert_end] := by decide
  have ht : SyncCut.threadsName ∉ [`expert_begin, `expert_end] := by decide
  exact ⟨by simp only [SyncCut.phaseOf, hx.lookup hp], by simp only [SyncCut.threadsOf, hx.lookup ht]⟩

/-- UNSIGNED (round 15). **An emitting step from `k22RankRest` ran the rank segment.** On a cursor
holding `k22RankRest` with no signal and no pending word, if the next step at memory `σ` emits a
group, the rank segment's run from the cursor's frame at `σ` succeeds. -/
theorem genK22C_rankRest_next_run (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (σ : DistState) {e : Emission} {es : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup e es k) :
    ∃ f', (stmtsFx ctx (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok f' := by
  cases hrun : (stmtsFx ctx (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) with
  | ok f' => exact ⟨f', rfl⟩
  | error err =>
    exfalso
    obtain ⟨hcode, hnf⟩ := genK22C_rankRest_code cfg clearCfg h hr htodo hsig
    have hw : Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
        Nested.flat ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) := by
      unfold Nested.walk
      rw [hnf]
      rfl
    have hlp : p.localPrefix = .ok (rankSeg cfg clearCfg) := by
      unfold Cursor.localPrefix
      rw [hnf, hcode]
      rfl
    have hfin : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .finish := by
      show ((Except.ok p : Except String Cursor) >>= fun p =>
        (Nested.walk ctx layout p _).run (p.frame σ) >>=
          fun fr => (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
      simp only [bind, Except.bind]
      rw [hw]
      simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, hlp, hpend,
        LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
      have hb1 : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String Expr.Frame),
          (Except.ok x >>= k : Except String Expr.Frame) = k x := fun _ _ => rfl
      rw [hb1]
      erw [hrun]
      rfl
    rw [hfin] at hnext
    cases hnext

/-- UNSIGNED (round 15). **The count-3 cursor from an emitting count-2 cursor.** On a rank-CTA
thread's cursor holding `k22RankRest` at phase 2 with 256 threads, with no signal, pending word or
terminal, if the next step emits a group `e`, `es`, `k`, then it is the DL-85 rank barrier's
arrival `SyncCut.half c 256 2` alone, and for every result `vs` the cursor `k vs` has empty code
and an unchanged frame, its cut is the return `SyncCut.half c 256 3`, and after it the thread
resumes at the statements after the barrier at phase 4 with 256 threads. -/
theorem genK22C_rankRest_round (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor} {c : Cta} {g t : Nat}
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (hn : SyncCut.threadsOf p.names = .ok 256)
    (hk : SyncCut.phaseOf p.names = .ok 2) (σ : DistState) {e : Emission} {es : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup e es k) :
    e = ⟨ctx.agent, SyncCut.half c 256 2, .noValue⟩ ∧ es = [] ∧
      ∀ vs, ∃ p1, k vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, SyncCut.half c 256 3, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
            p2.todo = (armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16 ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 4 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  obtain ⟨f', hrun⟩ := genK22C_rankRest_next_run cfg clearCfg h hr ctx layout htodo hsig hpend σ
    hnext
  obtain ⟨hk', hn'⟩ := genK22C_rankSeg_syncNames cfg clearCfg h hr ctx _ hctx htid hrun
  obtain ⟨k1, hk1, hround⟩ := genK22C_rankBarrier_round cfg clearCfg h hr ctx layout p
    ((genBodyC cfg clearCfg).drop 16) htodo hsig hpend hterm hag σ hrun (hn'.trans hn)
    (hk'.trans hk)
  rw [hk1] at hnext
  injection hnext with he hes hkk
  subst he hes hkk
  exact ⟨rfl, rfl, hround⟩

/-- UNSIGNED helper (round 15). **`genK22C_chain_cur` with every fact of the resumed cursor**: its
signals, terminal, phase 2 and thread count 256 as well (`genK22C_clearBarrier_curSim`). -/
theorem genK22C_chain_curFull (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (a : ScaleArgs) {g t tx : Nat}
    (hag : a.worker.agent = .thread a.worker.cta g t) (f0 : Expr.Frame) (σ' : DistState)
    {g1 g2 g3 : Expr.Frame}
    (hH : K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3) :
    ∃ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok (k22P0 cfg clearCfg f0 tx)) σ' = .emitGroup (k22Half a 0) [] k1 ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧
        ∀ σ1, ∃ k2, p1.cutAfter a.worker a.signalRegion (p1.frame σ1) =
            .ok (.emitGroup (k22Half a 1) [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = k22RankRest cfg clearCfg ∧ p2.signals = [] ∧
            p2.pending = none ∧ p2.terminal = none ∧ SyncCut.phaseOf p2.names = .ok 2 ∧
            SyncCut.threadsOf p2.names = .ok 256 := by
  obtain ⟨h1, hg1, h2, hg2, h3, hn, hk⟩ := hH
  obtain ⟨k1, hk1, -, hp⟩ := genK22C_clearBarrier_curSim cfg clearCfg h he hr L 0 tx a.worker
    a.signalRegion (k22P0 cfg clearCfg f0 tx) rfl rfl rfl rfl hag σ' h1 hg1 h2 hg2 h3 hn hk [] 0
  refine ⟨k1, hk1, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, hcut⟩ := hp vs
  exact ⟨p1, hp1, hcut⟩

/-- UNSIGNED (round 15). **Count 3 along runs.** On every run of the generated launch from its
initial configuration, let launch thread `a` (a rank-CTA thread of the premises of
`genK22C_run_count2_frame`) be ready at cursor `p` with count 2. If `p`'s next step at a memory
`σ'` emits a group `e`, `es`, `k`, then the group is the DL-85 rank barrier's arrival
`k22Half a 2` alone, and the conclusion of `genK22C_rankRest_round` holds for `k`: the count-3
cursor `k vs` between the halves, the return `k22Half a 3`, and the cursor after the barrier.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_count3 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s) {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) (h2 : seenOf s.history a.threadAgent = 2)
    (σ' : DistState) {e : Emission} {es : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) σ' = .emitGroup e es k) :
    e = k22Half a 2 ∧ es = [] ∧
      ∀ vs, ∃ p1, k vs = .ok p1 ∧ p1.code = [] ∧
        (∀ σ, p1.after a.worker σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter a.worker a.signalRegion (p1.frame σ) =
            .ok (.emitGroup (k22Half a 3) [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
            p2.todo = (armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16 ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 4 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  obtain ⟨σ0, k1, vs, p1, σ1, k2, ws, hS, hp1, hcut, hp⟩ :=
    (genK22C_run_chainInv env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0 hhead σI hown
      r).2.2 h2 p hpc
  obtain ⟨-, -, -, -, -, -, -, -, hnx⟩ := hS
  obtain ⟨g1, g2, g3, hH⟩ := hhead σ0
  obtain ⟨k1', hk1', hq⟩ := genK22C_chain_curFull cfg clearCfg h he hr L a hag f0 σ0 hH
  rw [hnx] at hk1'
  injection hk1' with _ _ hkk
  subst hkk
  obtain ⟨p1', hp1', hc2⟩ := hq vs
  rw [hp1] at hp1'
  injection hp1' with hpp
  subst hpp
  obtain ⟨k2', hk2', hq2⟩ := hc2 σ1
  rw [hcut] at hk2'
  injection hk2' with hk2'
  injection hk2' with _ _ hkk
  subst hkk
  obtain ⟨p2, hp2, htodo, hsig, hpend, hterm, hph, hthr⟩ := hq2 ws
  rw [hp] at hp2
  injection hp2 with hpp
  subst hpp
  exact genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion htodo hsig hpend hterm hag
    hctx (k22Worker_tid a) hthr hph σ' hnext

/-! ## 31. The count-3 cursor has no pending word, and the chain past count 2 (round 16)

`genK22C_rankBarrier_midD` is the rank-barrier version of `genK22C_clearBarrier_midD`: the cursor
the DL-85 rank barrier's arrival resumes with has empty code and no pending word, so its segment
is empty (`Nested.program_segment_nil`) and its next event is its cut (`Nested.program_next_nil`).
`K22ChainInv3` extends `K22ChainInv` past count 2: at count 2 a waiting thread waits at the
arrival `k22Half a 2` with the continuation of a ready count-2 cursor (`K22RankCur`), and at count
3 it is ready at that continuation's cursor or waits at the return `k22Half a 3` with its cut.
`genK22C_run_chainInv3`: it holds on every run of the launch from its initial configuration. So a
segment occurrence of the thread after exactly three of its events is empty
(`genK22C_run_seg3_empty`), and no pair with it conflicts (`genK22C_run_seg3_noAccess`). -/

/-- UNSIGNED helper (round 16). **The facts of a ready count-2 cursor**: it holds `k22RankRest`
with no signal, pending word or terminal, at phase 2 with 256 threads. -/
def K22RankCur (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (p : Cursor) : Prop :=
  p.todo = k22RankRest cfg clearCfg ∧ p.signals = [] ∧ p.pending = none ∧ p.terminal = none ∧
    SyncCut.phaseOf p.names = .ok 2 ∧ SyncCut.threadsOf p.names = .ok 256

/-- UNSIGNED (round 16). **The cursor between the DL-85 rank-barrier halves has no pending word**
(the rank-barrier version of `genK22C_clearBarrier_midD`). Under the premises of
`genK22C_rankRest_round`, every cursor `p1` the emitted arrival resumes with has empty code, no
pending word, signal or terminal, phase 3 and 256 threads (`syncThreads_round_mid`). -/
theorem genK22C_rankBarrier_midD (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor} {c : Cta} {g t : Nat}
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (hn : SyncCut.threadsOf p.names = .ok 256)
    (hk : SyncCut.phaseOf p.names = .ok 2) (σ : DistState) {e : Emission} {es : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup e es k)
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k vs = .ok p1) :
    p1.code = [] ∧ p1.pending = none ∧ p1.terminal = none ∧ p1.signals = [] ∧
      SyncCut.phaseOf p1.names = .ok 3 ∧ SyncCut.threadsOf p1.names = .ok 256 := by
  obtain ⟨f', hrun⟩ := genK22C_rankRest_next_run cfg clearCfg h hr ctx layout htodo hsig hpend σ
    hnext
  obtain ⟨hk', hn'⟩ := genK22C_rankSeg_syncNames cfg clearCfg h hr ctx _ hctx htid hrun
  have hn2 : SyncCut.threadsOf f'.names = .ok 256 := hn'.trans hn
  have hk2 : SyncCut.phaseOf f'.names = .ok (2 * 1) := hk'.trans hk
  obtain ⟨hsplit, hfree, hsite, -⟩ := genK22C_rankSeg cfg clearCfg h hr
  obtain ⟨hcode, hrest⟩ := takeWhile_site (sig := []) (rankSeg cfg clearCfg) DL85Insertion.barrier
    ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16) hfree hsite
  have hcode' : p.code = rankSeg cfg clearCfg := by
    simp only [Cursor.code, htodo, k22RankRest, hsplit, hsig, List.append_assoc, List.cons_append]
    exact hcode
  have hrest' : p.rest = Cursor.syncThreads ::
      ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16) := by
    simp only [Cursor.rest, htodo, k22RankRest, hsplit, hsig, List.append_assoc, List.cons_append]
    exact hrest
  obtain ⟨k0, hk0, -⟩ := Cursor.syncThreads_round (layout := layout) hag hterm hrest' hn2 hk2
  have hres : (Nested.resume p p.rest).rest = p.rest := by
    rw [hrest']
    show (Cursor.syncThreads :: _).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hterm' : (Nested.resume p p.rest).terminal = none := by simp [Nested.resume, hterm]
  obtain ⟨k1, hk1, -⟩ := Cursor.syncThreads_round (p := Nested.resume p p.rest)
    (layout := layout) hag hterm' (hres.trans hrest') hn2 hk2
  have hnext' : (Nested.program ctx layout
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup ⟨ctx.agent, SyncCut.half c 256 2, .noValue⟩ [] k1 := by
    have hnf : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
      rw [hcode', hsig]; exact hfree
    have hw : Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
        Nested.flat ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) := by
      unfold Nested.walk
      rw [hnf]
      rfl
    have hlp : p.localPrefix = .ok (rankSeg cfg clearCfg) := by
      unfold Cursor.localPrefix
      rw [hnf, hcode']
      rfl
    show ((Except.ok p : Except String Cursor) >>= fun p => (Nested.walk ctx layout p _).run (p.frame σ) >>=
      fun fr => (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
    simp only [bind, Except.bind]
    rw [hw]
    simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, hlp, hpend,
      LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
    have hb1 : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String Expr.Frame),
        (Except.ok x >>= k : Except String Expr.Frame) = k x := fun _ _ => rfl
    rw [hb1]
    erw [hrun]
    simp only [bind, Except.bind, hk0, Functor.map, Except.map]
    erw [hk1]
    rfl
  rw [hnext'] at hnext
  injection hnext with _ _ hkk
  subst hkk
  obtain ⟨hc, hp, hte, -, hth, hph, hsg, -⟩ :=
    syncThreads_round_mid (m := 1) hag hterm' (hres.trans hrest') hn2 hk2 hk1 hp1
  exact ⟨hc, hp, hte, hsg.trans (by simp [Nested.resume, hsig]), hph, hth⟩

/-- UNSIGNED helper (round 16). **A ready count-2 cursor of the chain has the facts
`K22RankCur`** (`genK22C_chain_curFull`). -/
theorem k22ChainInv_rankCur (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) {a : ScaleArgs} {g t tx : Nat}
    {f0 : Expr.Frame} (hag : a.worker.agent = .thread a.worker.cta g t)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    {x : Config (Except String Cursor)} (hI : K22ChainInv env σ threads vals cfg clearCfg a g t tx f0 x)
    (h2 : seenOf x.history a.threadAgent = 2) {p : Cursor}
    (hpc : x.pc a.threadAgent = some (.ready (.ok p))) : K22RankCur cfg clearCfg p := by
  obtain ⟨σ0, k1, vs, p1, σ1, k2, ws, hS, hp1, hcut, hp⟩ := hI.2.2 h2 p hpc
  obtain ⟨-, -, -, -, -, -, -, -, hnx⟩ := hS
  obtain ⟨g1, g2, g3, hH⟩ := hhead σ0
  obtain ⟨k1', hk1', hq⟩ := genK22C_chain_curFull cfg clearCfg h he hr L a hag f0 σ0 hH
  rw [hnx] at hk1'
  injection hk1' with _ _ hkk
  subst hkk
  obtain ⟨p1', hp1', hc2⟩ := hq vs
  rw [hp1] at hp1'
  injection hp1' with hpp
  subst hpp
  obtain ⟨k2', hk2', hq2⟩ := hc2 σ1
  rw [hcut] at hk2'
  injection hk2' with hk2'
  injection hk2' with _ _ hkk
  subst hkk
  obtain ⟨p2, hp2, htodo, hsig, hpend, hterm, hph, hthr⟩ := hq2 ws
  rw [hp] at hp2
  injection hp2 with hpp
  subst hpp
  exact ⟨htodo, hsig, hpend, hterm, hph, hthr⟩

/-- UNSIGNED. **The chain past count 2** of launch thread `a` at configuration `x` (see the
section note). -/
def K22ChainInv3 (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int))
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (a : ScaleArgs) (g t tx : Nat)
    (f0 : Expr.Frame) (x : Config (Except String Cursor)) : Prop :=
  K22ChainInv env σ threads vals cfg clearCfg a g t tx f0 x ∧
  (seenOf x.history a.threadAgent = 2 → ∀ e tl k, x.pc a.threadAgent = some (.waiting e tl k) →
    e = k22Half a 2 ∧ tl = [] ∧ ∃ p σ2, K22RankCur cfg clearCfg p ∧
      (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) σ2 = .emitGroup (k22Half a 2) [] k) ∧
  (seenOf x.history a.threadAgent = 3 → ∃ p σ2 k vs p3, K22RankCur cfg clearCfg p ∧
    (Nested.program a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
        (.ok p) σ2 = .emitGroup (k22Half a 2) [] k ∧ k vs = .ok p3 ∧
    (x.pc a.threadAgent = some (.ready (.ok p3)) ∨
      ∃ σ3 k3, p3.cutAfter a.worker a.signalRegion (p3.frame σ3) =
          .ok (.emitGroup (k22Half a 3) [] k3) ∧
        x.pc a.threadAgent = some (.waiting (k22Half a 3) [] k3)))

/-- A fired group of agent `a` leaves it ready at a resumption of the group's continuation. -/
theorem k22_step_fire_ready {P : Type} {l : Launch P} {x y : Config P} {a : Agent} {e : Emission}
    {tl : List Emission} {k : List (Option VeriTile.Triton.MemCell) → P}
    (st : step l x (.agent a) y) (hpc : x.pc a = some (.waiting e tl k)) :
    ∃ vs, y.pc a = some (.ready (k vs)) := by
  cases st with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | @fire _ _ _ _ fin vals atPC _ events =>
    rw [hpc] at atPC
    cases atPC
    exact ⟨vals, Function.update_self _ _ _⟩

/-- The generated launch finishes a thread at an error cursor. -/
theorem genLaunchC_next_error {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {vals : List (Name × Int)} {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) (err : String) (τ : DistState) :
    ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).next (.error err) τ = .finish := by
  rw [genLaunchC, Scale.bindLaunchDims_program, Nested.threadLaunchAtCells_program, Nested.threadLaunchAt_program hth]
  rfl

/-- UNSIGNED helper (round 16). **`K22ChainInv3` is kept by every step**, under the premises of
`k22ChainInv_step` and the worker's `k22Allocs` record. A count-2 segment step emits the rank
barrier's arrival (`genK22C_rankRest_round`) or finishes; its firing gives the count-3 cursor; the
count-3 segment is empty and emits the return (`genK22C_rankBarrier_midD`). -/
theorem k22ChainInv3_step (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    {x y : Config (Except String Cursor)} {ch : Choice}
    (hown : ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hI : K22ChainInv3 env σ threads vals cfg clearCfg a g t tx f0 x)
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y) :
    K22ChainInv3 env σ threads vals cfg clearCfg a g t tx f0 y := by
  have hI1 := k22ChainInv_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA hag hhead hown hI.1 st
  obtain ⟨I, J2, J3⟩ := hI
  refine ⟨hI1, ?_⟩
  by_cases hch : ch = .agent a.threadAgent
  swap
  · obtain ⟨hpc, hsn⟩ := k22_step_other st hch
    rw [hpc, hsn]
    exact ⟨J2, J3⟩
  subst hch
  rcases hx : x.pc a.threadAgent with _ | (⟨pc⟩ | ⟨e, tl, k⟩)
  · exfalso
    cases st with
    | segment atPC => rw [hx] at atPC; cases atPC
    | fire atPC => rw [hx] at atPC; cases atPC
  · obtain ⟨hy, hyh⟩ := k22_step_segment st hx
    have hsy : seenOf y.history a.threadAgent = seenOf x.history a.threadAgent := by
      rw [hyh, seenOf_seg]
    rw [hsy, hy]
    cases pc with
    | error err =>
      rw [genLaunchC_next_error hth]
      refine ⟨fun _ _ _ _ hw => (by cases hw), fun h3 => ?_⟩
      obtain ⟨_, _, _, _, _, _, _, _, hor⟩ := J3 h3
      rw [hx] at hor
      rcases hor with hor | ⟨_, _, _, hor⟩ <;> cases hor
    | ok p =>
      refine ⟨fun h2 e tl k hw => ?_, fun h3 => ?_⟩
      · obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ :=
          k22ChainInv_rankCur env σ threads (vals := vals) cfg clearCfg h he hr L hag hhead I h2 hx
        obtain ⟨-, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
          (clearCfg := clearCfg) hth (p := p) (.inr (genK22C_rankRest_code cfg clearCfg h hr htodo hsig).2)
        rw [hnx] at hw
        cases hn : (Nested.program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
              (.ok p) x.mem with
        | finish => rw [hn] at hw; cases hw
        | emitGroup e' tl' k' =>
          rw [hn] at hw
          injection hw with hw
          injection hw with h1 h2 h3
          subst h1 h2 h3
          obtain ⟨he', hes, -⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion
            htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph x.mem hn
          subst he' hes
          exact ⟨rfl, rfl, p, x.mem, ⟨htodo, hsig, hpend, hterm, hph, hthr⟩, hn⟩
      · obtain ⟨p', σ2, k, vs, p3, hR, hn2, hk3, hor⟩ := J3 h3
        rw [hx] at hor
        rcases hor with hor | ⟨_, _, _, hor⟩
        swap
        · cases hor
        injection hor with hor
        injection hor with hor
        injection hor with hor
        subst hor
        obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
        obtain ⟨-, -, hround⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion
          htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2
        obtain ⟨p1, hp1, hc1, -, hcut⟩ := hround vs
        rw [hk3] at hp1
        injection hp1 with hp1
        subst hp1
        obtain ⟨-, hpend1, -⟩ := genK22C_rankBarrier_midD cfg clearCfg h hr a.worker a.signalRegion
          htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2 hk3
        obtain ⟨k3, hk3c, -⟩ := hcut x.mem
        obtain ⟨-, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
          (clearCfg := clearCfg) hth (p := p) (.inr (by simp [hc1, Macro.anyNestedList]))
        rw [hnx, Nested.program_next_nil a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc1 hpend1
          x.mem hk3c]
        exact ⟨p', σ2, k, vs, p, ⟨htodo, hsig, hpend, hterm, hph, hthr⟩, hn2, hk3,
          .inr ⟨x.mem, k3, hk3c, rfl⟩⟩
  · by_cases h2 : seenOf x.history a.threadAgent = 2
    · obtain ⟨rfl, rfl, p, σ2, hR, hn2⟩ := J2 h2 e tl k hx
      obtain ⟨vs, hy, hyh⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 2)
      have hsy : seenOf y.history a.threadAgent = 3 := by
        rw [hyh, seenOf_append, h2]; simp [seenOf, issuedBy]
      rw [hsy, hy]
      refine ⟨fun h => absurd h (by decide), fun _ => ?_⟩
      obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
      obtain ⟨-, -, hround⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion
        htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2
      obtain ⟨p3, hp3, -⟩ := hround vs
      exact ⟨p, σ2, k, vs, p3, ⟨htodo, hsig, hpend, hterm, hph, hthr⟩, hn2, hp3, .inl (by rw [hp3])⟩
    · have hy3 : seenOf y.history a.threadAgent ≠ 3 := by
        have hlt := k22_step_fire_seen st hx
        by_cases h01 : seenOf x.history a.threadAgent ≤ 1
        · have hsingle : ∃ m, e = k22Half a m ∧ tl = [] := by
            rcases Nat.le_one_iff_eq_zero_or_eq_one.1 h01 with h0 | h1
            · rcases I.1 h0 with hp | ⟨_, _, _, hw⟩
              · rw [hx] at hp; cases hp
              · rw [hx] at hw
                injection hw with hw
                injection hw with h1 h2 _
                exact ⟨0, h1, h2⟩
            · obtain ⟨_, _, _, _, _, _, hor⟩ := I.2.1 h1
              rcases hor with hp | ⟨_, _, _, hw⟩
              · rw [hx] at hp; cases hp
              · rw [hx] at hw
                injection hw with hw
                injection hw with h1 h2 _
                exact ⟨1, h1, h2⟩
          obtain ⟨m, rfl, rfl⟩ := hsingle
          obtain ⟨_, _, hyh⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 m)
          have h1 : seenOf [Occurrence.issued a.threadAgent (k22Half a m)] a.threadAgent = 1 := by
            simp [seenOf, issuedBy]
          rw [hyh, seenOf_append, h1]
          omega
        · omega
      obtain ⟨vs, hy⟩ := k22_step_fire_ready st hx
      refine ⟨fun _ _ _ _ hw => ?_, fun h3 => absurd h3 hy3⟩
      rw [hy] at hw
      cases hw

/-- UNSIGNED. **`K22ChainInv3` on every run** of the generated launch from its initial
configuration, under the premises of `genK22C_run_chainInv` and the worker's `k22Allocs` record.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_chainInv3 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s) :
    K22ChainInv3 env σ threads vals cfg clearCfg a g t tx f0 s :=
  (run_keeps (fun x => K22ChainInv3 env σ threads vals cfg clearCfg a g t tx f0 x ∧
      ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x)
    (fun x ch y ⟨hI, cs', rx⟩ st => ⟨k22ChainInv3_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA
      hag hctx hhead (hown x ch y cs' rx st) hI st, cs' ++ [ch], run_append' rx (.cons st (.nil _))⟩)
    r ⟨⟨k22ChainInv_initial env σ threads (vals := vals) cfg clearCfg hc hth htxq hf0 σI,
      fun h2 => absurd h2 (by simp [Launch.initial, seenOf]),
      fun h3 => absurd h3 (by simp [Launch.initial, seenOf])⟩, [], .nil _⟩).1

/-- UNSIGNED (round 16). **A count-3 segment occurrence is empty.** On every run of the generated
launch from its initial configuration, under the premises of `genK22C_run_chainInv3`, a segment
occurrence of launch thread `a` at position `i`, issued after exactly three of the thread's events,
reads and writes nothing: it is the segment of the cursor between the DL-85 rank-barrier halves
(`K22ChainInv3`), which has empty code and no pending word (`genK22C_rankBarrier_midD`,
`Nested.program_segment_nil`).
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_seg3_empty (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i : Nat} {R W : Set Addr} (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h3 : seenOf (f.history.take i) a.threadAgent = 3) : R = ∅ ∧ W = ∅ := by
  obtain ⟨s, pc, ⟨⟨cs', rs⟩, -⟩, hh, hpc, hR', hW'⟩ := run_segment_origin
    (fun s => (∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' s) ∧ True)
    (fun _ _ _ ⟨⟨cs', rx⟩, _⟩ st => ⟨⟨cs' ++ [_], run_append' rx (.cons st (.nil _))⟩, trivial⟩)
    r ⟨⟨[], .nil _⟩, trivial⟩ (by simp [Launch.initial]) hx
  have hI := genK22C_run_chainInv3 env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0 hctx
    hhead σI hown rs
  obtain ⟨p', σ2, k, vs, p3, hR, hn2, hk3, hor⟩ := hI.2.2 (by rw [hh]; exact h3)
  rw [hpc] at hor
  rcases hor with hor | ⟨_, _, _, hor⟩
  swap
  · cases hor
  injection hor with hor
  injection hor with hor
  subst hor
  obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
  obtain ⟨hc1, hpend1, -⟩ := genK22C_rankBarrier_midD cfg clearCfg h hr a.worker a.signalRegion
    htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2 hk3
  obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p3) (.inr (by simp [hc1, Macro.anyNestedList]))
  obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc1 hpend1 s.mem
  rw [hseg] at hR' hW'
  exact ⟨hR'.trans hrd, hW'.trans hwr⟩

/-- UNSIGNED (round 16). **Count-3 pairs.** Under the premises of `genK22C_run_seg3_empty`, a
segment occurrence of launch thread `a` issued after exactly three of its events accesses no
address, so no pair with it conflicts.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_seg3_noAccess (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i : Nat} {R W : Set Addr} (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h3 : seenOf (f.history.take i) a.threadAgent = 3) {p : Addr} {k : AccessKind} {m : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m) : False := by
  obtain ⟨rfl, rfl⟩ := genK22C_run_seg3_empty env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag
    htxq hf0 hctx hhead σI hown r hx h3
  revert hax
  cases k <;> cases m <;> simp [Occurrence.access]

/-! ## 32. Count-1 pairs, the rounds from the counts, and the chain to count 4 (round 17)

A ready count-1 cursor is the cursor between the clear-barrier halves (`K22ChainInv`), with empty
code and no pending word (`genK22C_chain_cur`); so a count-1 segment occurrence is empty
(`genK22C_run_seg1_empty`) and no pair with it conflicts (`genK22C_run_seg1_noAccess`), by the
argument of the count-3 pairs. `genK22C_run_rounds_noRace_seen` is the class-1/class-2 argument of
rounds 0 and 1 for any barrier round `m`: a segment at count at most `2 m` of one thread and an
occurrence of another thread at count at least `2 m + 2` are ordered by `HB`, and the reverse order
does not occur. With `m = 1` it orders every count-0, count-1 or count-2 segment against every
occurrence past the DL-85 return. `K22ChainInv4` extends `K22ChainInv3` to count 4: a ready cursor
at count 4 holds the statements after the DL-85 barrier (`K22TailCur`), which is the start of the
`DL:147–152` reduction (`genK22C_run_count4`). -/

/-- UNSIGNED (round 17). **A count-1 segment occurrence is empty.** On every run of the generated
launch from its initial configuration, under the premises of `genK22C_run_chainInv`, a segment
occurrence of launch thread `a` at position `i`, issued after exactly one of the thread's events,
reads and writes nothing: it is the segment of the cursor between the clear-barrier halves
(`K22ChainInv`), which has empty code and no pending word (`genK22C_chain_cur`,
`Nested.program_segment_nil`).
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_seg1_empty (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i : Nat} {R W : Set Addr} (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h1 : seenOf (f.history.take i) a.threadAgent = 1) : R = ∅ ∧ W = ∅ := by
  obtain ⟨s, pc, ⟨⟨cs', rs⟩, -⟩, hh, hpc, hR', hW'⟩ := run_segment_origin
    (fun s => (∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' s) ∧ True)
    (fun _ _ _ ⟨⟨cs', rx⟩, _⟩ st => ⟨⟨cs' ++ [_], run_append' rx (.cons st (.nil _))⟩, trivial⟩)
    r ⟨⟨[], .nil _⟩, trivial⟩ (by simp [Launch.initial]) hx
  have hI := genK22C_run_chainInv env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0
    hhead σI hown rs
  obtain ⟨σ0, k1, vs, p1, hS, hp1, hor⟩ := hI.2.1 (by rw [hh]; exact h1)
  rw [hpc] at hor
  rcases hor with hor | ⟨_, _, _, hor⟩
  swap
  · cases hor
  injection hor with hor
  injection hor with hor
  subst hor
  obtain ⟨-, -, -, -, -, -, -, -, hnx⟩ := hS
  obtain ⟨g1, g2, g3, hH⟩ := hhead σ0
  obtain ⟨k1', hk1', hq⟩ := genK22C_chain_cur cfg clearCfg h he hr L a hag f0 σ0 hH
  rw [hnx] at hk1'
  injection hk1' with _ _ hkk
  subst hkk
  obtain ⟨p1', hp1', hc1, hpend1, -⟩ := hq vs
  rw [hp1] at hp1'
  injection hp1' with hpp
  subst hpp
  obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p1) (.inr (by simp [hc1, Macro.anyNestedList]))
  obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc1 hpend1 s.mem
  rw [hseg] at hR' hW'
  exact ⟨hR'.trans hrd, hW'.trans hwr⟩

/-- UNSIGNED (round 17). **Count-1 pairs.** Under the premises of `genK22C_run_seg1_empty`, a
segment occurrence of launch thread `a` issued after exactly one of its events accesses no
address, so no pair with it conflicts.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_seg1_noAccess (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i : Nat} {R W : Set Addr} (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h1 : seenOf (f.history.take i) a.threadAgent = 1) {p : Addr} {k : AccessKind} {m : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m) : False := by
  obtain ⟨rfl, rfl⟩ := genK22C_run_seg1_empty env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag
    htxq hf0 hhead σI hown r hx h1
  revert hax
  cases k <;> cases m <;> simp [Occurrence.access]

/-- UNSIGNED (round 17). **The barrier rounds order the counts.** The class-1/class-2 argument of
`genK22C_run_noRace_seen` and `genK22C_run1_noRace_seen` for any round `m`, with no frame premise:
on a run of `genLaunchC` from its initial configuration related by `K22SimRel`, let `x` at `i < j`
be an occurrence of a thread of rank CTA `bx` and `y` at `j` one of another thread of that CTA. If
`x` is a segment issued after at most `2 m` of its thread's events and the second thread had issued
at least `2 m + 2` events before `j` (past its round-`m` return), then `x` happens before `y` at
every cell. The reverse order, at least `2 m + 2` then at most `2 m`, does not occur. -/
theorem genK22C_run_rounds_noRace_seen (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)}
    (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {g t g' t' : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) g t)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) g' t') (m : Nat)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : f.history[i]? = some x)
    (hy : f.history[j]? = some y) (hpy : y.program? = some a'.threadAgent) (p : Addr)
    (hcnt : ((∃ R W, x = .segment a.threadAgent R W) ∧
        seenOf (f.history.take i) a.threadAgent ≤ 2 * m ∧
        2 * m + 2 ≤ seenOf (f.history.take j) a'.threadAgent) ∨
      (2 * m + 2 ≤ seenOf (f.history.take i) a.threadAgent ∧
        seenOf (f.history.take j) a'.threadAgent ≤ 2 * m)) :
    HB (genLaunchC env σ threads vals cfg clearCfg) f.history p i j := by
  have Rr := genK22C_rankRound_generated env σ threads (vals := vals) cfg clearCfg run hros hlen hnd hthr hinit hm
  have hp : K22PhaseProgram (f.history.filterMap Occurrence.event?) (Layout.layoutCta rank bx)
      members :=
    k22PhaseProgram_of_cut run (genK22C_startPhase env σ threads (vals := vals) cfg clearCfg)
      (genK22C_cutPhase env σ threads (vals := vals) cfg clearCfg (k22WalkSync_of_walkFacts threads cfg clearCfg)
        (k22WalkG_noLoopHide cfg clearCfg) hm hthr)
  obtain ⟨hissA, hlA⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR run
    hp hagt
  obtain ⟨hissB, hlB⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR run
    hp hagt'
  have hAm := hm a hth _ _ hagt
  have hBm := hm a' hth' _ _ hagt'
  rcases hcnt with ⟨⟨R, W, rfl⟩, hi, hj⟩ | ⟨hi, hj⟩
  · obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissB hlB (m := m) (j := j) (by omega)
    have hn := k22_seen_of_return Rr hp hlA hret hAm
    have hBef := k22_beforeRound_of_seen hp hissA hlA (m := m) hx hi hn
    exact Rr.hb p hAm hBm hx rfl hBef hy hpy ⟨w, hw, hret⟩
  · exfalso
    obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissA hlA (m := m) (j := i) (by omega)
    have hn := k22_seen_of_return Rr hp hlB hret hBm
    have := seenOf_take_mono f.history a'.threadAgent (show w ≤ j by omega)
    omega

/-- UNSIGNED helper (round 17). **The facts of a ready count-4 cursor**: it holds the statements
after the DL-85 rank barrier (the `DL:147` reduction) with no signal, pending word or terminal, at
phase 4 with 256 threads. -/
def K22TailCur (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (p : Cursor) : Prop :=
  p.todo = (armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16 ∧
    p.signals = [] ∧ p.pending = none ∧ p.terminal = none ∧
    SyncCut.phaseOf p.names = .ok 4 ∧ SyncCut.threadsOf p.names = .ok 256

/-- UNSIGNED. **The chain to count 4** of launch thread `a` at configuration `x`: `K22ChainInv3`,
and a ready cursor at count 4 has the facts `K22TailCur`. -/
def K22ChainInv4 (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int))
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (a : ScaleArgs) (g t tx : Nat)
    (f0 : Expr.Frame) (x : Config (Except String Cursor)) : Prop :=
  K22ChainInv3 env σ threads vals cfg clearCfg a g t tx f0 x ∧
  (seenOf x.history a.threadAgent = 4 → ∀ p, x.pc a.threadAgent = some (.ready (.ok p)) →
    K22TailCur cfg clearCfg p)

/-- UNSIGNED helper (round 17). **`K22ChainInv4` is kept by every step**, under the premises of
`k22ChainInv3_step`. Firing the return `k22Half a 3` resumes at the count-4 cursor of
`genK22C_rankRest_round`; a segment step leaves no ready cursor; a fire from any other count does
not reach count 4. -/
theorem k22ChainInv4_step (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    {x y : Config (Except String Cursor)} {ch : Choice}
    (hown : ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hI : K22ChainInv4 env σ threads vals cfg clearCfg a g t tx f0 x)
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y) :
    K22ChainInv4 env σ threads vals cfg clearCfg a g t tx f0 y := by
  have hI3 := k22ChainInv3_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA hag hctx hhead hown
    hI.1 st
  obtain ⟨⟨I, J2, J3⟩, J4⟩ := hI
  refine ⟨hI3, ?_⟩
  by_cases hch : ch = .agent a.threadAgent
  swap
  · obtain ⟨hpc, hsn⟩ := k22_step_other st hch
    rw [hpc, hsn]
    exact J4
  subst hch
  rcases hx : x.pc a.threadAgent with _ | (⟨pc⟩ | ⟨e, tl, k⟩)
  · exfalso
    cases st with
    | segment atPC => rw [hx] at atPC; cases atPC
    | fire atPC => rw [hx] at atPC; cases atPC
  · obtain ⟨hy, -⟩ := k22_step_segment st hx
    intro _ p hp
    rw [hy] at hp
    cases hn : ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).next pc x.mem <;>
      rw [hn] at hp <;> simp [Next.cursor] at hp
  · by_cases h3 : seenOf x.history a.threadAgent = 3
    · obtain ⟨p', σ2, k', vs, p3, hR, hn2, hk3, hor⟩ := J3 h3
      rw [hx] at hor
      rcases hor with hor | ⟨σ3, k3, hcut, hor⟩
      · cases hor
      injection hor with hor
      injection hor with he' htl hkk
      subst he' htl hkk
      obtain ⟨vs', hy, -⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 3)
      intro _ p hp
      rw [hy] at hp
      obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
      obtain ⟨-, -, hround⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion
        htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2
      obtain ⟨p1, hp1, -, -, hcut1⟩ := hround vs
      rw [hk3] at hp1
      injection hp1 with hp1
      subst hp1
      obtain ⟨k2, hk2, hp2⟩ := hcut1 σ3
      rw [hcut] at hk2
      injection hk2 with hk2
      injection hk2 with _ _ hkk
      subst hkk
      obtain ⟨p2, hp2', ht⟩ := hp2 vs'
      rw [hp2'] at hp
      injection hp with hp
      injection hp with hp
      injection hp with hp
      subst hp
      exact ht
    · have hy4 : seenOf y.history a.threadAgent ≠ 4 := by
        have hlt := k22_step_fire_seen st hx
        by_cases h02 : seenOf x.history a.threadAgent ≤ 2
        · have hsingle : ∃ m, e = k22Half a m ∧ tl = [] := by
            rcases (by omega : seenOf x.history a.threadAgent = 0 ∨
                seenOf x.history a.threadAgent = 1 ∨ seenOf x.history a.threadAgent = 2) with
              h0 | h1 | h2
            · rcases I.1 h0 with hp | ⟨_, _, _, hw⟩
              · rw [hx] at hp; cases hp
              · rw [hx] at hw
                injection hw with hw
                injection hw with h1 h2 _
                exact ⟨0, h1, h2⟩
            · obtain ⟨_, _, _, _, _, _, hor⟩ := I.2.1 h1
              rcases hor with hp | ⟨_, _, _, hw⟩
              · rw [hx] at hp; cases hp
              · rw [hx] at hw
                injection hw with hw
                injection hw with h1 h2 _
                exact ⟨1, h1, h2⟩
            · obtain ⟨h1, h2, -⟩ := J2 h2 e tl k hx
              exact ⟨2, h1, h2⟩
          obtain ⟨m, rfl, rfl⟩ := hsingle
          obtain ⟨_, _, hyh⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 m)
          have h1 : seenOf [Occurrence.issued a.threadAgent (k22Half a m)] a.threadAgent = 1 := by
            simp [seenOf, issuedBy]
          rw [hyh, seenOf_append, h1]
          omega
        · omega
      exact fun h4 => absurd h4 hy4

/-- UNSIGNED. **`K22ChainInv4` on every run** of the generated launch from its initial
configuration, under the premises of `genK22C_run_chainInv3`.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_chainInv4 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s) :
    K22ChainInv4 env σ threads vals cfg clearCfg a g t tx f0 s :=
  (run_keeps (fun x => K22ChainInv4 env σ threads vals cfg clearCfg a g t tx f0 x ∧
      ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x)
    (fun x ch y ⟨hI, cs', rx⟩ st => ⟨k22ChainInv4_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA
      hag hctx hhead (hown x ch y cs' rx st) hI st, cs' ++ [ch], run_append' rx (.cons st (.nil _))⟩)
    r ⟨⟨⟨k22ChainInv_initial env σ threads (vals := vals) cfg clearCfg hc hth htxq hf0 σI,
      fun h2 => absurd h2 (by simp [Launch.initial, seenOf]),
      fun h3 => absurd h3 (by simp [Launch.initial, seenOf])⟩,
      fun h4 => absurd h4 (by simp [Launch.initial, seenOf])⟩, [], .nil _⟩).1

/-- UNSIGNED (round 17). **The count-4 cursor on runs.** On every run of the generated launch from
its initial configuration, under the premises of `genK22C_run_chainInv3`, a ready cursor of launch
thread `a` at count 4 (past the DL-85 return) holds the `DL:147` reduction and the statements
after it, with no signal, pending word or terminal, at phase 4 with 256 threads.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_count4 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s)
    (h4 : seenOf s.history a.threadAgent = 4) {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) : K22TailCur cfg clearCfg p :=
  (genK22C_run_chainInv4 env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0 hctx hhead σI
    hown r).2 h4 p hpc

/-! ## 33. The start-frame constants are not in the generated launch's start frame (round 17)

Toward concrete K22 launch arguments. `ScaleArgs.toExecFrame` binds only the grid binders and
`ScaleArgs.tensors`, and valid arguments hold only regions in `tensors`
(`ScaleArgs.Valid.tensors_regions`). So no start frame of valid arguments binds a closure constant
to an integer unless that constant is a grid binder. Two consequences, stated as candidates:
`K22FrameCaptures` together with `K22Consts` holds for no valid arguments
(`k22FrameCaptures_false`), and `K22Count2Prem` (whose `hth'` asks `threads = 256` in the start
frame) holds for no arguments with the reference's one grid binder `bx` (`k22Count2Prem_false`).
The theorems that take either premise are therefore vacuous on the K22 launch as generated today;
they become usable when the closure constants reach the start frame (#2804 P9, generated launches
lower the bound program). -/

/-- A lookup in a list of region entries gives a region. -/
theorem k22_lookup_region {ts : List (Name × Expr.Scalar)}
    (h : ∀ e ∈ ts, ScaleArgs.isRegionEntry e = Bool.true) {n : Name} {v : Expr.Scalar}
    (hl : ts.lookup n = some v) : ∃ r, v = .region r := by
  induction ts with
  | nil => simp at hl
  | cons p ps ih =>
    obtain ⟨m, w⟩ := p
    simp only [List.lookup] at hl
    cases hk : (n == m)
    · simp only [hk] at hl
      exact ih (fun e he => h e (List.mem_cons_of_mem _ he)) hl
    · simp only [hk, Option.some.injEq] at hl
      subst hl
      have hw := h (m, w) (by simp)
      cases w <;> simp_all [ScaleArgs.isRegionEntry]

/-- UNSIGNED (round 17, candidate). **`K22FrameCaptures` and `K22Consts` exclude each other on
valid arguments.** If `a.toExecFrame` succeeds, `a.tensors` holds only regions, so it cannot bind
`threads` to the integer `256` that `K22Consts` gives the captures. -/
theorem k22FrameCaptures_false {a : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrame s fl = .ok f) (hfc : K22FrameCaptures a)
    (hk : K22Consts a.consts) : False := by
  obtain ⟨hv, -⟩ := ScaleArgs.toExecFrame_spec h
  obtain ⟨r, hr⟩ := k22_lookup_region hv.tensors_regions
    ((hfc `threads (by simp [k22FrameNames])).trans hk.1)
  cases hr

/-- UNSIGNED (round 17, candidate; restated in round 19). **The unbound start frame binds no
`threads = 256` for arguments with the grid binder `bx` alone.** `a.toExecFrame σ none` binds
`threads` only through `a.tensors` (`k22Frame_lookup`), and there only to a region. Until round 18
this was stated on `K22Count2Prem`, whose `hf0` was on `toExecFrame`, so its `hth'` failed. Round 19
(#2804 P9): `K22Count2Prem.hf0` is on the bound frame `ScaleArgs.toExecFrameBound`, where `hth'`
holds (`k22Bound_witness_count2`), so the statement now takes the unbound frame and `hth'` as
explicit premises; it no longer refutes `K22Count2Prem`. -/
theorem k22Count2Prem_false {σ : DistState} {a : ScaleArgs} {f0 : Expr.Frame}
    (hf0 : a.toExecFrame σ none = .ok f0) (hb : a.binders = [`bx])
    (hth' : f0.names.lookup `threads = some (.integer 256)) : False := by
  obtain ⟨hv, -⟩ := ScaleArgs.toExecFrame_spec hf0
  obtain ⟨r, hr⟩ := k22_lookup_region hv.tensors_regions
    ((k22Frame_lookup hf0 hb (by decide)).symm.trans hth')
  cases hr

/-! ## 34. Count 4: the `DL:147–152` reduction, `K22TailInv` and the count-4 pairs (round 18)

The statements after the DL-85 rank barrier, `(armOf (dl118C …)).drop 9 ++ (genBodyC …).drop 16`,
are the one reader branch `DL:147–152` (`dl118C_tail`): the guard
`rank_begin_idx[0] + tx < rank_end_idx[0]`, the allocation and zeroing of `sum`, the loop over the
256 rows of the shared counts and the store `num_tokens_per_rank[rank_begin_idx[0] + tx] = sum[0]`.
It is the expert reduction `DL:103–108` with the rank names and 8 columns, and its footprint is
proved the same way (writer 1's `genK22C_expRed_reads` and `genK22C_expRed_writes_cell`, ported as
`genK22C_rankRed_reads` and `genK22C_rankRed_writes_cell`).

`K22TailInv` is the frame half of the count-4 invariant. From it, `genK22C_tail_footprint`: the
reduction reads only the thread's own local cells and column `tx` of the CTA's shared counts, and
writes only its `sum` cells and the cell `rankBegin bx + tx` of `num_tokens_per_rank`. So two
threads `tx ≠ tx'` of one rank CTA never conflict there (`genK22C_tail_disjoint`,
`genK22C_tail_noConflict`), and on runs, two count-4 segment occurrences never conflict
(`genK22C_run_seg4_frame`, `genK22C_run_seg4_noConflict`) under the named count-4 frame premise
`hfr4`. The carry of the count-2 frame to count 4 is proved at frame level:
`genK22C_rankBarrier_resume_names` (the cursor after the DL-85 barrier looks up every name but the
phase as the rank segment's end frame does) and `k22TailInv_of_segInv` (`K22SegInv` at that end
frame, with the cells of the two range scalars kept, gives `K22TailInv`). The run-level half, which
discharges `hfr4`, is not stated here. -/

/-- `DL:150`, `sum[0] += tokens_per_rank_per_thread[i, tx]`. -/
def rankRedAdd : Statement :=
  .update (.index `sum [.atIndex (.integer 0)]) .add
    (.index `tokens_per_rank_per_thread [.atIndex (.ident `i), .atIndex (.ident `tx)])
/-- `DL:149`, the loop `T.serial(threads)`. -/
def rankRedLoop : Statement := .loop [`i] `T.serial [.pos (.ident `threads)] [rankRedAdd]
/-- `DL:152`, `num_tokens_per_rank[rank_begin_idx[0] + tx] = sum[0]`. -/
def rankRedStore : Statement :=
  .assign (.index `num_tokens_per_rank [.atIndex (.binary .add (sc `rank_begin_idx) (.ident `tx))])
    (sc `sum)
/-- The lowered reader guard `DL:147`. -/
def rankRedGuard : Value :=
  .binary .lt (.binary .add (sc `rank_begin_idx) (.ident `tx)) (sc `rank_end_idx)

/-- UNSIGNED helper (round 18). **The statements after the DL-85 rank barrier** are the reduction
branch `DL:147–152`, and nothing follows it. -/
theorem dl118C_tail (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    (armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16 =
      [.branch rankRedGuard [redAlloc, redInit, rankRedLoop, rankRedStore] []] := by
  have hc := h.inserted
  obtain ⟨e, r⟩ := cfg
  simp only at hr
  subst hr
  unfold dl118C genBodyC
  simp only [hc, if_true]
  cases e <;> rfl

/-- Cell `[i, e]` of a dense `[_, 8]` view (the rank counts; `rowCell` is the `[_, 4]` one). -/
def rowCell8 (rsh : Expr.Region) (i e : Nat) : Addr :=
  { rsh.base with offset := rsh.base.offset + i * 8 + e }

theorem planReads_rankRedLoop (f : Expr.Frame) :
    planReads f ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩ = ∅ := by
  ext p; simp [planReads, loopValues, Expr.evalReads]

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 18, port of writer 1's `genK22C_expRed_reads`). **The rank reduction's
reads, cell-exact** (`DL:147–152`). From a frame binding `tx`, `threads = 256`, the counts view `rsh`
(`[256, 8]`) and the two range scalars to regions inside `X` with values `bv`, `ev`
(`ev ≤ bv + 8`, `i` free): the reduction reads only cells of `X` (which holds the cells of the two
range scalars and of `sum`) and, when its guard
`bv + tx < ev` holds, the column-`tx` cells `[i, tx]`, `i < 256`, of the counts view. -/
theorem genK22C_rankRed_reads (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame} {tx : Nat} {bv ev : Int}
    {rsh rb re : Expr.Region} {X : Set Addr} (hsX : regionSet (k22Var ctx `sum) ⊆ X)
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_rank_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 8])
    (hlb : f.names.lookup `rank_begin_idx = some (.region rb)) (hrb : regionSet rb ⊆ X)
    (hle : f.names.lookup `rank_end_idx = some (.region re)) (hre : regionSet re ⊆ X)
    (hvb : Expr.eval f (sc `rank_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `rank_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hrange : ev ≤ bv + 8) :
    (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f ⊆
      X ∪ {p | ∃ i : Nat, i < 256 ∧ bv + tx < ev ∧ p = rowCell8 rsh i tx} := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → regionSet r ⊆ X → p ∈ Expr.indexCell g n cs →
        p ∈ X := fun hl hr hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hr hp'
  rw [dl118C_tail cfg clearCfg h hr, (stmtsFx_single_fp ctx lib _ f).2]
  have hgv : Expr.eval f rankRedGuard = .ok (.boolean (decide (bv + tx < ev))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  rw [(stmtFx_branch_fp ctx lib hgv).2]
  refine Set.union_subset ?_ ?_
  · intro p hp
    simp only [rankRedGuard, sc, Expr.evalReads, Expr.indexReads, Set.union_empty, Set.empty_union] at hp
    rcases hp with hp | hp
    · exact .inl (hloc hlb hrb hp)
    · exact .inl (hloc hle hre hp)
  by_cases hG : bv + tx < ev
  swap
  · rw [decide_eq_false hG, if_neg Bool.false_ne_true]
    simp [stmtsFx, Fx.ok]
  rw [decide_eq_true hG, if_pos rfl]
  have htx8 : tx < 8 := by omega
  have hfs : ctx.allocs.find? (·.name == `sum) = some ⟨`sum, .var (.string "int32") none⟩ := by
    rw [hctx]; rfl
  obtain ⟨f1, e1, hn1, -, -⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
  have hfx1 := stmtFx_var_fixed ctx lib htid `sum hfs e1
  refine stmtsFx_cons_reads_sub ?_ fun g1 hg1 => ?_
  · simp only [redAlloc, stmtFx, hfs, allocFx]; exact fun _ h => h.elim
  have e1' : (stmtFx ctx redAlloc lib).run f = .ok f1 := e1
  rw [e1'] at hg1
  cases hg1
  have hs1 : f1.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn1]; simp [List.lookup]
  have hl1 : ∀ n, (n == `sum) = Bool.false → f1.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn1, lookup_cons_ne h]
  refine stmtsFx_cons_reads_sub ?_ fun f2 h2 => ?_
  · intro p hp
    simp only [redInit, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads,
      Set.union_empty] at hp
    exact hp.elim
  have h2' : Expr.step f1 redInit = .ok f2 := by simpa only [redInit, stmtFx, stepFx] using h2
  have hn2 : f2.names = f1.names := step_store_names h2'
  have hfx2 : f2.fixed = f1.fixed := (step_fields h2').1
  have hl2 : ∀ n, (n == `sum) = Bool.false → f2.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn2]; exact hl1 n h
  have hs2 : f2.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn2]; exact hs1
  refine stmtsFx_cons_reads_sub ?_ fun f3 h3 => ?_
  · have hif : f2.fixed.contains `i = Bool.false := by
      rw [hfx2, hfx1]; simpa using hfi
    have h0 : intBound f2 (.integer 0) = .ok 0 := by
      simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
    have hTb : intBound f2 (.ident `threads) = .ok 256 := by
      simp [intBound, eval_ident ((hl2 _ (by decide)).trans hth), bind, Except.bind, pure, Except.pure]
    have h1 : intBound f2 (.integer 1) = .ok 1 := by
      simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
    have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩ =
        .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
      unfold loopPlan
      rw [serialPlan_unit _ _ _ _ _ _ _ hif h0 hTb h1 [rankRedAdd]]
      have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
          List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
      simp [key]
    obtain ⟨-, hr⟩ := stmtFx_loop_fp ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
      (it := `T.serial) (code := [rankRedAdd]) rfl hplan
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [rankRedAdd]) lib).reads f2 ⊆ _
    rw [hr, planReads_rankRedLoop, Set.empty_union]
    refine (Fx.iter_fp (fun b => Fx.scope b (stmtsFx ctx [rankRedAdd] lib))
      (fun g => ∃ σ', g = expFrame f2 σ' [])
      (fun b => ∃ k : Nat, k < 256 ∧ b = [(`i, Expr.Scalar.integer ((0 : Int) + k))]) Set.univ _
      (fun x hx g hg => ?_)
      ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))])
      (fun b hb => by
        obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hb
        exact ⟨k, List.mem_range.1 hk, rfl⟩) f2 ⟨f2.memory, rfl⟩).2
    obtain ⟨k, hk, rfl⟩ := hx
    obtain ⟨σ', rfl⟩ := hg
    obtain ⟨-, hr'⟩ := scope_expFrame_fp (stmtsFx ctx [rankRedAdd] lib) f2 σ'
      [(`i, Expr.Scalar.integer ((0 : Int) + k))] []
    refine ⟨fun _ _ => trivial, ?_, fun g hg => ?_⟩
    · rw [hr', (stmtsFx_single_fp ctx lib _ _).2]
      intro p hp
      simp only [rankRedAdd, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads,
        Set.union_empty, Set.empty_union] at hp
      set F := expFrame f2 σ' ([(`i, Expr.Scalar.integer ((0 : Int) + k))] ++ [])
      have hFn : ∀ n, (n == `i) = Bool.false → F.names.lookup n = f2.names.lookup n := fun n h => by
        show ((`i, _) :: f2.names).lookup n = _
        rw [lookup_cons_ne h]
      rcases hp with hp | hp
      · have hshF : F.names.lookup `tokens_per_rank_per_thread = some (.region rsh) := by
          rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
        have hiF : Expr.eval F (.ident `i) = .ok (.integer (k : Nat)) := by
          apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
        have htxF : Expr.eval F (.ident `tx) = .ok (.integer tx) := by
          apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
        rw [indexCell_two F _ _ _ rsh 256 8 k tx hshF hshax hiF htxF hk htx8,
          Set.mem_singleton_iff] at hp
        exact .inr ⟨k, hk, hG, hp⟩
      · exact .inl (hloc (by rw [hFn _ (by decide)]; exact hs2) hsX hp)
    · rw [scope_expFrame] at hg
      obtain ⟨after, -, hg⟩ := Expr.bind_ok hg
      cases hg
      exact ⟨after.memory, rfl⟩
  have hn3 : f3.names = f2.names := stmtFx_loop_names ctx lib h3
  rw [(stmtsFx_single_fp ctx lib _ _).2]
  intro p hp
  simp only [rankRedStore, sc, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads,
    Set.union_empty, Set.empty_union] at hp
  rcases hp with hp | hp
  · exact .inl (hloc (by rw [hn3]; exact hs2) hsX hp)
  · exact .inl (hloc (by rw [hn3, hl2 _ (by decide)]; exact hlb) hrb hp)

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 18, port of writer 1's `genK22C_expRed_writes_cell`). **The rank
reduction's writes, cell-exact** (`DL:147–152`). With `rank_begin_idx` bound to `rb`, whose cells
are not `sum`'s, and `num_tokens_per_rank` a dense `[N]` view with `0 ≤ bv` and `ev ≤ N`: the
reduction writes only the cells of `sum` and the cell `rank_begin_idx + tx` of
`num_tokens_per_rank`, and nothing when its guard is false. The `sum` writes (`DL:148–151`) leave
`rank_begin_idx[0]` alone (`Fx.Sound.frame`), so `DL:152` indexes with the head's value `bv`. -/
theorem genK22C_rankRed_writes_cell (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (ha : AllocsScoped ctx) {f : Expr.Frame} {tx N : Nat}
    {bv ev : Int} {rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hout : f.names.lookup `num_tokens_per_rank = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [N])
    (hlb : f.names.lookup `rank_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `rank_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `rank_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hbv0 : 0 ≤ bv) (hevN : ev ≤ N) :
    (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f ⊆
      {p | bv + tx < ev ∧ (p ∈ regionSet (k22Var ctx `sum) ∨ p = inCell rout (bv + tx).toNat)} := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hS := stmtFx_sound_lib ctx (contractsSoundAt_threadLibraryAt ctx k22Plan) ha
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → p ∈ Expr.indexCell g n cs → p ∈ regionSet r :=
    fun hl hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hp'
  rw [dl118C_tail cfg clearCfg h hr, (stmtsFx_single_fp ctx lib _ f).1]
  have hgv : Expr.eval f rankRedGuard = .ok (.boolean (decide (bv + tx < ev))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  rw [(stmtFx_branch_fp ctx lib hgv).1]
  by_cases hG : bv + tx < ev
  swap
  · rw [decide_eq_false hG, if_neg Bool.false_ne_true]
    simp [stmtsFx, Fx.ok]
  rw [decide_eq_true hG, if_pos rfl]
  have hfs : ctx.allocs.find? (·.name == `sum) = some ⟨`sum, .var (.string "int32") none⟩ := by
    rw [hctx]; rfl
  obtain ⟨f1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
  have hfx1 := stmtFx_var_fixed ctx lib htid `sum hfs e1
  have hL : ∀ {p}, p ∈ regionSet (k22Var ctx `sum) →
      p ∈ {p | bv + tx < ev ∧ (p ∈ regionSet (k22Var ctx `sum) ∨ p = inCell rout (bv + tx).toNat)} :=
    fun hp => ⟨hG, .inl hp⟩
  refine stmtsFx_cons_writes_sub ?_ fun g1 hg1 => ?_
  · simp only [redAlloc, stmtFx, hfs, allocFx]; exact fun _ h => h.elim
  have e1' : (stmtFx ctx redAlloc lib).run f = .ok f1 := e1
  rw [e1'] at hg1
  cases hg1
  have hs1 : f1.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn1]; simp [List.lookup]
  refine stmtsFx_cons_writes_sub ?_ fun f2 h2 => ?_
  · intro p hp
    simp only [redInit, stmtFx, stepFx, Expr.stepWrites] at hp
    exact hL (hloc hs1 hp)
  have h2' : Expr.step f1 redInit = .ok f2 := by simpa only [redInit, stmtFx, stepFx] using h2
  have hn2 : f2.names = f1.names := step_store_names h2'
  have hs2 : f2.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn2]; exact hs1
  have hfx2 : f2.fixed = f1.fixed := (step_fields h2').1
  have hfr2 : ∀ p, p ∉ regionSet (k22Var ctx `sum) → f2.memory.cell p = f1.memory.cell p :=
    fun p hp => (stepFx_sound ctx redInit).frame f1 f2 h2' p fun h => hp (hloc hs1 h)
  have hLW : (stmtFx ctx rankRedLoop lib).writes f2 ⊆ regionSet (k22Var ctx `sum) := by
    have hif : f2.fixed.contains `i = Bool.false := by
      rw [hfx2, hfx1]; simpa using hfi
    have hth2 : f2.names.lookup `threads = some (.integer 256) := by
      rw [hn2, hn1, lookup_cons_ne (by decide)]; exact hth
    have h0 : intBound f2 (.integer 0) = .ok 0 := by
      simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
    have hTb : intBound f2 (.ident `threads) = .ok 256 := by
      simp [intBound, eval_ident hth2, bind, Except.bind, pure, Except.pure]
    have h1 : intBound f2 (.integer 1) = .ok 1 := by
      simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
    have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩ =
        .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
      unfold loopPlan
      rw [serialPlan_unit _ _ _ _ _ _ _ hif h0 hTb h1 [rankRedAdd]]
      have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
          List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
      simp [key]
    obtain ⟨hw, -⟩ := stmtFx_loop_fp ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
      (it := `T.serial) (code := [rankRedAdd]) rfl hplan
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [rankRedAdd]) lib).writes f2 ⊆ _
    rw [hw]
    refine (Fx.iter_fp (fun b => Fx.scope b (stmtsFx ctx [rankRedAdd] lib))
      (fun g => ∃ σ', g = expFrame f2 σ' [])
      (fun b => ∃ k : Nat, b = [(`i, Expr.Scalar.integer ((0 : Int) + k))]) _ Set.univ
      (fun x hx g hg => ?_)
      ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))])
      (fun b hb => by
        obtain ⟨k, -, rfl⟩ := List.mem_map.1 hb
        exact ⟨k, rfl⟩) f2 ⟨f2.memory, rfl⟩).1
    obtain ⟨k, rfl⟩ := hx
    obtain ⟨σ', rfl⟩ := hg
    obtain ⟨hw', -⟩ := scope_expFrame_fp (stmtsFx ctx [rankRedAdd] lib) f2 σ'
      [(`i, Expr.Scalar.integer ((0 : Int) + k))] []
    refine ⟨?_, fun _ _ => trivial, fun g hg => ?_⟩
    · rw [hw', (stmtsFx_single_fp ctx lib _ _).1]
      intro p hp
      simp only [rankRedAdd, stmtFx, stepFx, Expr.stepWrites] at hp
      refine hloc (r := k22Var ctx `sum) ?_ hp
      show ((`i, _) :: f2.names).lookup `sum = _
      rw [lookup_cons_ne (by decide)]; exact hs2
    · rw [scope_expFrame] at hg
      obtain ⟨after, -, hg⟩ := Expr.bind_ok hg
      cases hg
      exact ⟨after.memory, rfl⟩
  refine stmtsFx_cons_writes_sub (fun p hp => hL (hLW hp)) fun f3 h3 => ?_
  have hn3 : f3.names = f2.names := stmtFx_loop_names ctx lib h3
  have hfl3 : f3.floats = f2.floats := (loop_fields ctx lib h3).2.2
  have hfr3 : ∀ p, p ∉ regionSet (k22Var ctx `sum) → f3.memory.cell p = f2.memory.cell p :=
    fun p hp => (hS rankRedLoop).frame f2 f3 h3 p fun h => hp (hLW h)
  have hl3 : ∀ n, (n == `sum) = Bool.false → f3.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn3, hn2, hn1, lookup_cons_ne h]
  have heb3 : Expr.eval f3 (sc `rank_begin_idx) = .ok (.integer bv) := by
    rw [eval_sc_stable hlb hrbs (hl3 _ (by decide))
      (by rw [hfl3, (step_fields h2').2, hfl1])
      (fun p hp => (hfr3 p hp).trans ((hfr2 p hp).trans (by rw [hm1])))]
    exact hvb
  have hix : Expr.eval f3 (.binary .add (sc `rank_begin_idx) (.ident `tx)) =
      .ok (.integer (((bv + tx).toNat : Nat) : Int)) := by
    rw [Int.toNat_of_nonneg (by omega)]
    exact eval_add_int heb3 (eval_ident ((hl3 _ (by decide)).trans hltx)) hbt
  rw [(stmtsFx_single_fp ctx lib _ _).1]
  intro p hp
  simp only [rankRedStore, stmtFx, stepFx, Expr.stepWrites] at hp
  rw [indexCell_one f3 _ _ rout N _ ((hl3 _ (by decide)).trans hout) hoax hix (by omega),
    Set.mem_singleton_iff] at hp
  exact ⟨hG, .inr hp⟩

/-- The cells of a scalar of `c` are `c`'s own thread-local cells. -/
theorem k22Var_ownLocal (c : Worker) (n : Name) :
    regionSet (k22Var c n) ⊆ ownCells c ∩ localCells := by
  intro p hp
  refine ⟨fun cta t hl => ?_, k22Var_local c n hp⟩
  have h2 : Space.local cta t = Space.local c.cta (c.tid.getD 0) := hl.symm.trans hp.1
  injection h2 with h3 h4
  exact ⟨h3, h4⟩

/-- UNSIGNED helper (round 18). **The frame facts of the `DL:147–152` reduction** of thread `tx`
(worker `c`) of rank CTA `bx` on `rank`: `tx` and `threads = 256` bound, `i` not fixed, the CTA's
shared counts view (`[256, 8]`, offset 0), the two range scalars bound to regions of `c`'s own
thread-local cells, disjoint from `sum`'s, holding `rankBegin bx` and the range end, and
`num_tokens_per_rank` bound to the rank's offset-0 `[num_ranks]` global tensor. Every field but
the last is a `K22SegInv` fact at count 2 (`K22Base`, `K22LoopInv`); the last is the pinned
tensor argument (`K22PinnedTensors`). The field `threads` is the closure constant `threads`.
`k22TailInv_of_segInv` takes it from `K22SegInv` at count 2, whose `threads` field
`genK22C_run_count2_segInv` takes from the start-frame field `hth'`. Round 19 (#2804 P9): the launch
starts at the bound frame `ScaleArgs.toExecFrameBound`, which binds the capture `threads = 256`, so
`hth'` holds there (`k22Bound_witness_count2`); until round 18 it was unsatisfiable on the unbound
frame (`k22Count2Prem_false`). -/
structure K22TailInv (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker) (f : Expr.Frame) :
    Prop where
  tx : f.names.lookup `tx = some (.integer tx)
  threads : f.names.lookup `threads = some (.integer 256)
  fi : f.fixed.contains `i = Bool.false
  sh : ∃ r, f.names.lookup `tokens_per_rank_per_thread = some (.region r) ∧
    r.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", 0⟩ ∧
    r.axes = Expr.denseAxes [256, 8]
  rb : ∃ r, f.names.lookup `rank_begin_idx = some (.region r) ∧
    regionSet r ⊆ ownCells c ∩ localCells ∧ (∀ p ∈ regionSet r, p ∉ regionSet (k22Var c `sum)) ∧
    Expr.eval f (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx))
  re : ∃ r, f.names.lookup `rank_end_idx = some (.region r) ∧
    regionSet r ⊆ ownCells c ∩ localCells ∧
    Expr.eval f (sc `rank_end_idx) = .ok (.integer (L.rankBegin bx + L.rankCount bx))
  out : ∃ r, f.names.lookup `num_tokens_per_rank = some (.region r) ∧
    r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks]

/-- UNSIGNED (round 18). **The `DL:147–152` footprint from `K22TailInv`.** The reduction reads
only `c`'s own thread-local cells and the column-`tx` cells of the CTA's shared counts, and writes
only the cells of `sum` and the cell `rankBegin bx + tx` of `num_tokens_per_rank`. -/
theorem genK22C_tail_footprint (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) {bx tx : Nat} (c : Worker) (hctx : c.allocs = k22Allocs)
    (htid : c.tid.isSome = Bool.true) (ha : AllocsScoped c) (hb31 : L.rankBegin bx + 256 < 2^31)
    (hc8 : L.rankCount bx ≤ 8) (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (htx : tx < 256) {f : Expr.Frame} (hT : K22TailInv L rank bx tx c f) :
    (stmtsFx c ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f ⊆
      (ownCells c ∩ localCells) ∪ {p | ∃ i : Nat, i < 256 ∧
        p = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", i * 8 + tx⟩} ∧
    (stmtsFx c ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f ⊆
      regionSet (k22Var c `sum) ∪
        {p | p = ⟨.global rank, "num_tokens_per_rank", L.rankBegin bx + tx⟩} := by
  obtain ⟨hltx, hth, hfi, ⟨rsh, hsh, hshb, hshax⟩, ⟨rb, hlb, hrbX, hrbs, hvb⟩,
    ⟨re, hle, hreX, hve⟩, ⟨rout, hout, hob, hoax⟩⟩ := hT
  have hbt : -2^31 ≤ ((L.rankBegin bx : Nat) : Int) + tx ∧
      ((L.rankBegin bx : Nat) : Int) + tx < 2^31 := ⟨by omega, by omega⟩
  refine ⟨?_, ?_⟩
  · refine (genK22C_rankRed_reads cfg clearCfg h hr c hctx htid (k22Var_ownLocal c `sum) hltx hth
      hfi hsh hshax hlb hrbX hle hreX hvb hve hbt (by omega)).trans ?_
    rintro p (hp | ⟨i, hi, -, rfl⟩)
    · exact .inl hp
    · refine .inr ⟨i, hi, ?_⟩
      simp [rowCell8, hshb]
  · refine (genK22C_rankRed_writes_cell cfg clearCfg h hr c hctx htid ha hltx hth hfi hout hoax hlb
      hrbs hvb hve hbt (by omega) (by omega)).trans ?_
    rintro p ⟨-, hp | rfl⟩
    · exact .inl hp
    · refine .inr ?_
      simp only [Set.mem_setOf_eq, inCell, hob, Addr.mk.injEq, true_and]
      omega

/-- UNSIGNED (round 18). **Two `DL:147–152` reductions of one rank CTA do not conflict.** Let
workers `c`, `c'` be threads `tx ≠ tx'` of rank CTA `bx`, each with `K22TailInv` at its frame. No
cell is written by the reduction of `c` and read or written by the reduction of `c'`: the writes
are `c`'s own `sum` cells and its own `num_tokens_per_rank` cell `rankBegin bx + tx`; the other
reduction touches only its own thread-local cells, the shared counts and the cell
`rankBegin bx + tx'`. -/
theorem genK22C_tail_disjoint (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) {bx tx tx' : Nat} (c c' : Worker) (hctx : c.allocs = k22Allocs)
    (hctx' : c'.allocs = k22Allocs) (htid : c.tid = some tx) (htid' : c'.tid = some tx')
    (ha : AllocsScoped c) (ha' : AllocsScoped c') (hne : tx ≠ tx')
    (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks) (htx : tx < 256) (htx' : tx' < 256)
    {f f' : Expr.Frame} (hT : K22TailInv L rank bx tx c f) (hT' : K22TailInv L rank bx tx' c' f')
    {p : Addr}
    (hw : p ∈ (stmtsFx c ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)
    (hw' : p ∈ (stmtsFx c' ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f' ∨
      p ∈ (stmtsFx c' ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f') : False := by
  have hs : c.tid.isSome = Bool.true := by rw [htid]; rfl
  have hs' : c'.tid.isSome = Bool.true := by rw [htid']; rfl
  obtain ⟨-, hW⟩ := genK22C_tail_footprint cfg clearCfg h hr L rank c hctx hs ha hb31 hc8 hcN htx hT
  obtain ⟨hR', hW'⟩ := genK22C_tail_footprint cfg clearCfg h hr L rank c' hctx' hs' ha' hb31 hc8 hcN
    htx' hT'
  have hown : ∀ {q : Addr}, q ∈ regionSet (k22Var c `sum) → q ∈ ownCells c' → False := by
    intro q hq ho
    obtain ⟨e1, e2⟩ := ho _ _ hq.1
    simp only [htid, htid', Option.getD_some] at e2
    exact hne e2
  rcases hW hw with hp | hp
  · -- `c`'s own `sum` cell
    have hsp : p.space = .local c.cta (c.tid.getD 0) := hp.1
    rcases hw' with hq | hq
    · rcases hW' hq with hq | hq
      · exact hown hp ((k22Var_ownLocal c' `sum hq).1)
      · rw [Set.mem_setOf_eq] at hq
        rw [hq] at hsp
        cases hsp
    · rcases hR' hq with hq | ⟨i, -, hq⟩
      · exact hown hp hq.1
      · rw [hq] at hsp
        cases hsp
  · -- `c`'s own `num_tokens_per_rank` cell
    rw [Set.mem_setOf_eq] at hp
    subst hp
    rcases hw' with hq | hq
    · rcases hW' hq with hq | hq
      · obtain ⟨cta, t, hl⟩ := k22Var_local c' `sum hq
        cases hl
      · rw [Set.mem_setOf_eq] at hq
        have := congrArg Addr.offset hq
        simp only at this
        omega
    · rcases hR' hq with hq | ⟨i, -, hq⟩
      · obtain ⟨cta, t, hl⟩ := hq.2
        cases hl
      · cases hq

/-- UNSIGNED (round 18). **`genK22C_tail_disjoint` in the vocabulary of `DataRace`**: segment
occurrences with the two reductions' footprints never conflict. -/
theorem genK22C_tail_noConflict (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) {bx tx tx' : Nat} (c c' : Worker) (hctx : c.allocs = k22Allocs)
    (hctx' : c'.allocs = k22Allocs) (htid : c.tid = some tx) (htid' : c'.tid = some tx')
    (ha : AllocsScoped c) (ha' : AllocsScoped c') (hne : tx ≠ tx')
    (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks) (htx : tx < 256) (htx' : tx' < 256)
    {f f' : Expr.Frame} (hT : K22TailInv L rank bx tx c f) (hT' : K22TailInv L rank bx tx' c' f')
    (A A' : Agent) {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hx : (Occurrence.segment A
      ((stmtsFx c ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
      ((stmtsFx c ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)).access p k m)
    (hy : (Occurrence.segment A'
      ((stmtsFx c' ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f')
      ((stmtsFx c' ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f')).access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  have seg : ∀ {R W : Set Addr} {b : Agent} {k : AccessKind} {m : Dist.Mode},
      (Occurrence.segment b R W).access p k m → (k = .load ∧ p ∈ R) ∨ (k = .store ∧ p ∈ W) := by
    intro R W b k m hacc
    cases k <;> cases m <;> simp only [Occurrence.access] at hacc
    · exact .inl ⟨rfl, hacc⟩
    · exact .inr ⟨rfl, hacc⟩
  rcases hwr with hk | hk
  · rcases seg hx with ⟨rfl, -⟩ | ⟨-, hpx⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_tail_disjoint cfg clearCfg h hr L rank c c' hctx hctx' htid htid' ha ha' hne
        hb31 hc8 hcN htx htx' hT hT' hpx ((seg hy).elim (fun h => .inr h.2) (fun h => .inl h.2))
  · rcases seg hy with ⟨rfl, -⟩ | ⟨-, hpy⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_tail_disjoint cfg clearCfg h hr L rank c' c hctx' hctx htid' htid ha' ha
        (Ne.symm hne) hb31 hc8 hcN htx' htx hT' hT hpy
        ((seg hx).elim (fun h => .inr h.2) (fun h => .inl h.2))

/-- UNSIGNED (round 18). **A count-4 segment occurrence is the `DL:147–152` reduction.** On every
run of the generated launch from its initial configuration, under the premises of
`genK22C_run_count4`, a segment occurrence of launch thread `a` at position `i`, issued after
exactly four of its events, is either empty (an error cursor) or has the reduction's footprint
from the frame `fr` of the ready count-4 cursor, and `fr` meets `K22TailInv` under the named
count-4 frame premise `hfr4`. `hfr4` is the frame half of the count-4 invariant: it is not
derived here.
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_seg4_frame (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hfr4 : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 4 →
      K22TailInv L rank bx tx a.worker (p.frame s.mem))
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i : Nat} {R W : Set Addr} (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h4 : seenOf (f.history.take i) a.threadAgent = 4) :
    (R = ∅ ∧ W = ∅) ∨ ∃ fr, K22TailInv L rank bx tx a.worker fr ∧
      R = (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).reads fr ∧
      W = (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes fr := by
  obtain ⟨s, pc, ⟨⟨cs', rs⟩, -⟩, hh, hpc, hR', hW'⟩ := run_segment_origin
    (fun s => (∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' s) ∧ True)
    (fun _ _ _ ⟨⟨cs', rx⟩, _⟩ st => ⟨⟨cs' ++ [_], run_append' rx (.cons st (.nil _))⟩, trivial⟩)
    r ⟨⟨[], .nil _⟩, trivial⟩ (by simp [Launch.initial]) hx
  have h4' : seenOf s.history a.threadAgent = 4 := by rw [hh]; exact h4
  rcases pc with e | p
  · left
    rw [genLaunchC_program hth] at hR' hW'
    exact ⟨hR', hW'⟩
  right
  obtain ⟨htodo, hsig, hpend, -, -, -⟩ := genK22C_run_count4 env σ threads (vals := vals) cfg clearCfg h he hr L hc
    hth hA hag htxq hf0 hctx hhead σI hown rs h4' hpc
  have hcode : p.code = (armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16 := by
    rw [dl118C_tail cfg clearCfg h hr]
    simp only [Cursor.code, htodo, hsig, dl118C_tail cfg clearCfg h hr]
    rfl
  have hfree : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
    rw [hcode, hsig]
    exact genK22C_afterRankBarrier_siteFree cfg clearCfg h hr
  obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p) (.inr hfree)
  obtain ⟨hrd, hwr⟩ := Nested.program_segment_flat a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hfree hpend s.mem
  refine ⟨p.frame s.mem, hfr4 s p cs' rs hpc h4', ?_, ?_⟩
  · rw [hR', hseg, hrd, hcode]
  · rw [hW', hseg, hwr, hcode]

/-- UNSIGNED (round 18). **Count 4 against count 4.** On every run of the generated launch from
its initial configuration, segment occurrences of two different threads `t ≠ t'` of rank CTA `bx`,
each issued after exactly four of its thread's events (in the `DL:147–152` reduction), never access
one cell with one of them writing it, under the premises of `genK22C_run_seg4_frame` for each
thread (with the named count-4 frame premise `hfr4`) and the layout bounds at `bx`. Like the
count-2 consumers of §29, it is not yet shown non-vacuous on today's generated launch: `hfr4`'s
`threads` field needs #2804 P9 (see `K22TailInv`).
Round 22 (#2804 P16): `hf0` is on the dynamic start frame `ScaleArgs.toExecFrameDyn`, where the launch starts (round 19: the bound frame). -/
theorem genK22C_run_seg4_noConflict (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (hc : LoweredAllocs cfg) (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks) (σI : DistState)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {g t g' t' : Nat} {f0 f0' : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hA' : a'.threadAgent = .thread a'.worker.cta g' t')
    (hag' : a'.worker.agent = .thread a'.worker.cta g' t')
    (htid : a.worker.tid = some t) (htid' : a'.worker.tid = some t') (hne : t ≠ t')
    (ht : t < 256) (ht' : t' < 256)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok t)
    (htxq' : evalQueryNat a' `T.get_thread_binding none = .ok t')
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hf0' : a'.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0')
    (hctx : a.worker.allocs = k22Allocs) (hctx' : a'.worker.allocs = k22Allocs)
    (ha : AllocsScoped a.worker) (ha' : AllocsScoped a'.worker)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker t ((k22P0 cfg clearCfg f0 t).frame σ') g1 g2 g3)
    (hhead' : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a'.worker t' ((k22P0 cfg clearCfg f0' t').frame σ') g1 g2 g3)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hown' : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a'.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g'', o.owner ≠ .thread a'.worker.cta g'' t')
    (hfr4 : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 4 →
      K22TailInv L rank bx t a.worker (p.frame s.mem))
    (hfr4' : ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' s →
      s.pc a'.threadAgent = some (.ready (.ok p)) → seenOf s.history a'.threadAgent = 4 →
      K22TailInv L rank bx t' a'.worker (p.frame s.mem))
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i j : Nat} {R W R' W' : Set Addr}
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (h4 : seenOf (f.history.take i) a.threadAgent = 4)
    (h4' : seenOf (f.history.take j) a'.threadAgent = 4)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  have hacc : ∀ {A : Agent} {R W : Set Addr} {k : AccessKind} {m : Dist.Mode},
      (Occurrence.segment A R W).access p k m → p ∈ R ∨ p ∈ W := by
    intro A R W k m hacc
    cases k <;> cases m <;> simp only [Occurrence.access] at hacc
    · exact .inl hacc
    · exact .inr hacc
  rcases genK22C_run_seg4_frame env σ threads (vals := vals) cfg clearCfg h he hr L rank bx hc hth hA hag htxq hf0
      hctx hhead σI hown hfr4 r hx h4 with ⟨rfl, rfl⟩ | ⟨fr, hT, rfl, rfl⟩
  · rcases hacc hax with hp | hp <;> exact hp
  rcases genK22C_run_seg4_frame env σ threads (vals := vals) cfg clearCfg h he hr L rank bx hc hth' hA' hag' htxq'
      hf0' hctx' hhead' σI hown' hfr4' r hy h4' with ⟨rfl, rfl⟩ | ⟨fr', hT', rfl, rfl⟩
  · rcases hacc hay with hp | hp <;> exact hp
  exact genK22C_tail_noConflict cfg clearCfg h hr L rank a.worker a'.worker hctx hctx' htid htid' ha
    ha' hne hb31 hc8 hcN ht ht' hT hT' _ _ hax hay hwr

/-- UNSIGNED helper (round 18). **The names after the DL-85 rank barrier**, the rank counterpart of
writer 1's `genK22C_expertBarrier_resume_names`. Under the premises of `genK22C_rankRest_round`,
the rank segment runs from the count-2 frame to a frame `f'`, and for the continuations of the
arrival (the next step) and the return, the cursor where the round resumes at `DL:147` looks up
every name but the phase binding as `f'` does, with `f'`'s fixed names and float layer. -/
theorem genK22C_rankBarrier_resume_names (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor} {c : Cta} {g t : Nat}
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (hn : SyncCut.threadsOf p.names = .ok 256)
    (hk : SyncCut.phaseOf p.names = .ok 2) (σ : DistState) {e : Emission} {es : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup e es k)
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k vs = .ok p1)
    {σ' : DistState} {k2 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hc2 : p1.cutAfter ctx layout (p1.frame σ') =
      .ok (.emitGroup ⟨ctx.agent, SyncCut.half c 256 3, .noValue⟩ [] k2))
    {ws : List (Option VeriTile.Triton.MemCell)} {p2 : Cursor} (hp2 : k2 ws = .ok p2) :
    ∃ f', (stmtsFx ctx (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok f' ∧
      (∀ n, (n == SyncCut.phaseName) = Bool.false → p2.names.lookup n = f'.names.lookup n) ∧
      p2.fixed = f'.fixed ∧ p2.floats = f'.floats := by
  obtain ⟨f', hrun⟩ := genK22C_rankRest_next_run cfg clearCfg h hr ctx layout htodo hsig hpend σ
    hnext
  obtain ⟨hk', hn'⟩ := genK22C_rankSeg_syncNames cfg clearCfg h hr ctx _ hctx htid hrun
  have hn2 : SyncCut.threadsOf f'.names = .ok 256 := hn'.trans hn
  have hk2 : SyncCut.phaseOf f'.names = .ok (2 * 1) := hk'.trans hk
  obtain ⟨hsplit, hfree, hsite, -⟩ := genK22C_rankSeg cfg clearCfg h hr
  obtain ⟨hcode, hrest⟩ := takeWhile_site (sig := []) (rankSeg cfg clearCfg) DL85Insertion.barrier
    ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16) hfree hsite
  have hcode' : p.code = rankSeg cfg clearCfg := by
    simp only [Cursor.code, htodo, k22RankRest, hsplit, hsig, List.append_assoc, List.cons_append]
    exact hcode
  have hrest' : p.rest = Cursor.syncThreads ::
      ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16) := by
    simp only [Cursor.rest, htodo, k22RankRest, hsplit, hsig, List.append_assoc, List.cons_append]
    exact hrest
  obtain ⟨k0, hk0, -⟩ := Cursor.syncThreads_round (layout := layout) hag hterm hrest' hn2 hk2
  have hres : (Nested.resume p p.rest).rest = p.rest := by
    rw [hrest']
    show (Cursor.syncThreads :: _).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hterm' : (Nested.resume p p.rest).terminal = none := by simp [Nested.resume, hterm]
  obtain ⟨k1, hk1, -⟩ := Cursor.syncThreads_round (p := Nested.resume p p.rest)
    (layout := layout) hag hterm' (hres.trans hrest') hn2 hk2
  have hnext' : (Nested.program ctx layout
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup ⟨ctx.agent, SyncCut.half c 256 2, .noValue⟩ [] k1 := by
    have hnf : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
      rw [hcode', hsig]; exact hfree
    have hw : Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
        Nested.flat ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) := by
      unfold Nested.walk
      rw [hnf]
      rfl
    have hlp : p.localPrefix = .ok (rankSeg cfg clearCfg) := by
      unfold Cursor.localPrefix
      rw [hnf, hcode']
      rfl
    show ((Except.ok p : Except String Cursor) >>= fun p => (Nested.walk ctx layout p _).run (p.frame σ) >>=
      fun fr => (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
    simp only [bind, Except.bind]
    rw [hw]
    simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, hlp, hpend,
      LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
    have hb1 : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String Expr.Frame),
        (Except.ok x >>= k : Except String Expr.Frame) = k x := fun _ _ => rfl
    rw [hb1]
    erw [hrun]
    simp only [bind, Except.bind, hk0, Functor.map, Except.map]
    erw [hk1]
    rfl
  rw [hnext'] at hnext
  injection hnext with _ _ hkk
  subst hkk
  obtain ⟨hnm, hfx, hfl⟩ := syncThreads_round_names (m := 1) hag hterm' (hres.trans hrest') hn2 hk2
    hk1 hp1 hc2 hp2
  refine ⟨f', hrun, fun n hn0 => ?_, hfx, hfl⟩
  rw [hnm, lookup_cons_ne hn0, lookup_cons_ne hn0]

/-- UNSIGNED (round 18). **`K22TailInv` from the count-2 frame, across the rank segment and the
DL-85 barrier, at frame level.** Let `f` be the frame the rank segment ends at, with `K22SegInv`
(which `genK22C_rankSeg_framed` keeps from the count-2 frame), the two range scalars bound to
`c`'s scalars (`k22HeadPre`), `rank_begin_idx`'s storage not `sum`'s, and `num_tokens_per_rank`
bound to the pinned tensor. Let `g` look up every name but the phase binding as `f` does, with
`f`'s fixed names and float layer (`genK22C_rankBarrier_resume_names`), and hold `f`'s values in
the cells of the two range scalars. Then `g` meets `K22TailInv`. -/
theorem k22TailInv_of_segInv (L : LayoutParams) (rank : Rank) {bx tx : Nat} {W : Set Addr}
    (c : Worker) {f g : Expr.Frame} (hS : K22SegInv L rank bx tx W f)
    (hlb : f.names.lookup `rank_begin_idx = some (.region (k22Var c `rank_begin_idx)))
    (hle : f.names.lookup `rank_end_idx = some (.region (k22Var c `rank_end_idx)))
    (hsum : c.storage `rank_begin_idx ≠ c.storage `sum)
    (hout : ∃ r, f.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    (hn : ∀ n, (n == SyncCut.phaseName) = Bool.false → g.names.lookup n = f.names.lookup n)
    (hfx : g.fixed = f.fixed) (hfl : g.floats = f.floats)
    (hm : ∀ p, p ∈ regionSet (k22Var c `rank_begin_idx) ∨ p ∈ regionSet (k22Var c `rank_end_idx) →
      g.memory.cell p = f.memory.cell p) :
    K22TailInv L rank bx tx c g := by
  obtain ⟨⟨hB, -, hfi, -, -, hth⟩, -⟩ := hS
  obtain ⟨-, ⟨rsh, hsh, hshb, hshax⟩, htx, ⟨rb, hrb, -, hvb⟩, ⟨re, hre, -, hve⟩⟩ := hB
  rw [hlb] at hrb
  rw [hle] at hre
  cases hrb
  cases hre
  let V : Set Addr := {p | ¬ (p ∈ regionSet (k22Var c `rank_begin_idx) ∨
    p ∈ regionSet (k22Var c `rank_end_idx))}
  have hmV : ∀ p, p ∉ V → g.memory.cell p = f.memory.cell p := fun p hp =>
    hm p (Classical.not_not.1 hp)
  obtain ⟨rout, hlo, hob, hoax⟩ := hout
  refine ⟨by rw [hn _ (by decide)]; exact htx, by rw [hn _ (by decide)]; exact hth,
    by rw [hfx]; exact hfi, ⟨rsh, by rw [hn _ (by decide)]; exact hsh, hshb, hshax⟩,
    ⟨k22Var c `rank_begin_idx, by rw [hn _ (by decide)]; exact hlb, k22Var_ownLocal c _,
      fun p hp hq => ?_, ?_⟩,
    ⟨k22Var c `rank_end_idx, by rw [hn _ (by decide)]; exact hle, k22Var_ownLocal c _, ?_⟩,
    ⟨rout, by rw [hn _ (by decide)]; exact hlo, hob, hoax⟩⟩
  · have e : (k22Var c `rank_begin_idx).base.region = (k22Var c `sum).base.region :=
      hp.2.symm.trans hq.2
    exact hsum (by simpa [k22Var] using e)
  · rw [eval_sc_stable hlb (fun p hp hv => absurd (Or.inl hp) hv) (hn _ (by decide)) hfl hmV]
    exact hvb
  · rw [eval_sc_stable hle (fun p hp hv => absurd (Or.inr hp) hv) (hn _ (by decide)) hfl hmV]
    exact hve

/-! ## 35. The bound start frame (round 19, #2804 P9): `K22SegExtra` at the launch, witnesses

Writer 1's round 40 puts `genLaunchC` under `Scale.bindLaunch`: a participant starts at
`ScaleArgs.toExecFrameBound`, where the integer captures follow the grid binders and the tensors.
Writer 1's `genK22C_segExtra_launch` still takes the unbound frame `ScaleArgs.toExecFrame` and asks
the tensors to hold the integer `experts_per_rank` (`hepr`), which no valid arguments do
(`k22SegExtraLaunch_hepr_false`, proving writer 1's round-40 inference). On the bound frame
`experts_per_rank` is a capture (`k22WCaps_eq`), and `genK22C_segExtra_launchBound` takes `hepr` on
the captures instead (stated in §21, before its run form `genK22C_segExtra_run`).
`k22Bound_witness_segExtra` shows its argument and frame premises hold
together on writer 1's witness launch, and `k22Bound_witness_count2` does the same for the
start-frame fields of `K22Count2Prem`. -/

/-- UNSIGNED (round 19, candidate). **`hepr` of writer 1's `genK22C_segExtra_launch` fails on
valid arguments.** If `a.toExecFrame` succeeds, `a.tensors` holds only regions
(`ScaleArgs.Valid.tensors_regions`), so it binds `experts_per_rank` to no integer. That theorem is
therefore vacuous; `genK22C_segExtra_launchBound` replaces it on the bound frame. -/
theorem k22SegExtraLaunch_hepr_false {a : ScaleArgs} {σ0 : DistState} {f0 : Expr.Frame}
    (hf0 : a.toExecFrame σ0 none = .ok f0) {v : Int}
    (hepr : a.tensors.lookup `experts_per_rank = some (.integer v)) : False := by
  obtain ⟨hv, -⟩ := ScaleArgs.toExecFrame_spec hf0
  obtain ⟨r, hr⟩ := k22_lookup_region hv.tensors_regions hepr
  cases hr

/-- UNSIGNED (round 19). **Witness for the argument and frame premises of
`genK22C_segExtra_launchBound`**, on rank CTA 8 of writer 1's witness launch (`k22WArgs 8 k22WCaps`,
whose captures are those of `genProgram` on the pinned shape, `k22Bound_witness_rank`): the bound
frame, `hbs`, `K22StartFrame`, `hk`, `hept`, `hepr` at `experts_per_rank = 4` (so for every `L`
with `L.expertsPerRank = 4`), `hfree`, and the frame form of `hepr` that `genK22C_segExtra_start`
takes. Not covered: `htopk` (the witness has no tensors), the runs `h1`–`h3`, and `hcells`. -/
theorem k22Bound_witness_segExtra :
    ∃ g0, (k22WArgs 8 k22WCaps).toExecFrameBound (DistState.single default) none = .ok g0 ∧
      (k22WArgs 8 k22WCaps).binders = [`bx] ∧ K22StartFrame g0 ∧
      K22Consts (k22WArgs 8 k22WCaps).consts ∧
      (k22WArgs 8 k22WCaps).tensors.lookup `experts_per_rank = none ∧
      (k22WArgs 8 k22WCaps).consts.lookup `experts_per_rank = some (.integer 4) ∧
      (∀ m ∈ k22TokNames, (k22WArgs 8 k22WCaps).tensors.lookup m = none ∧
        (k22WArgs 8 k22WCaps).consts.lookup m = none) ∧
      g0.names.lookup `experts_per_rank = some (.integer 4) :=
  ⟨_, rfl, rfl, ⟨by decide, by decide, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩, rfl, rfl, by
    intro m hm
    simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl | rfl <;> exact ⟨rfl, rfl⟩, rfl⟩

/-- UNSIGNED (round 19). **The start-frame fields of `K22Count2Prem` hold together on the bound
frame**, on rank CTA 8 of writer 1's witness launch: `hf`, `hph`, `hbx`, `heps`, `hne` at 32,
`hrps`, `hnr` at 8, `hth'`, `hfi`, `hfj` and `hfree`. So the round-17 obstruction
(`k22Count2Prem_false`, now stated on the unbound frame) does not apply to `K22Count2Prem` since
round 19, and `K22TailInv.threads` is reachable from `hth'`. Not covered: the query, storage,
layout and tensor fields (`htok`, `hTr`, `hTs`; the witness has no tensors). -/
theorem k22Bound_witness_count2 :
    ∃ g0, (k22WArgs 8 k22WCaps).toExecFrameBound (DistState.single default) none = .ok g0 ∧
      K22StartFrame g0 ∧ g0.names.lookup SyncCut.phaseName = none ∧
      g0.names.lookup `bx = some (.integer (8 : Nat)) ∧
      g0.names.lookup `experts_per_sm = some (.integer 4) ∧
      g0.names.lookup `num_experts = some (.integer 32) ∧
      g0.names.lookup `ranks_per_sm = some (.integer 8) ∧
      g0.names.lookup `num_ranks = some (.integer 8) ∧
      g0.names.lookup `threads = some (.integer 256) ∧
      g0.fixed.contains `i = Bool.false ∧ g0.fixed.contains `j = Bool.false ∧
      (∀ m ∈ k22TokNames ++ rankHeadScalars, g0.names.lookup m = none) :=
  ⟨_, rfl, ⟨by decide, by decide, rfl, rfl⟩, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by
    intro m hm
    simp only [k22TokNames, rankHeadScalars, List.cons_append, List.nil_append, List.mem_cons,
      List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl | rfl | rfl | rfl <;> rfl⟩


/-! ## 36. The count-4 frame premise `hfr4` discharged (round 20)

Round 19's `hfr4` (the frame half of the count-4 invariant) is derived here on runs from the
initial configuration. `K22ChainInvW` strengthens `K22ChainInv4`: from the count-2 segment step on,
it keeps that step (`K22Seg2`: a reachable configuration `x2` with the thread ready at count 2, the
step from it, and the emitted arrival `k22Half a 2` with continuation `k`), the resumptions `k vs`
and `k3 ws` after it, and the agreement of the thread's local cells with the configuration `y2`
right after that step (`K22LocalEq`). `genK22C_run_hfr4` composes it with
`genK22C_run_count2_segInv` at `x2`, `genK22C_rankSeg_framed`, `genK22C_rankBarrier_resume_names`
and `k22TailInv_of_segInv`; `genK22C_run_seg4_frameW` and `genK22C_run_seg4_noConflictW` are the
round-18 statements without `hfr4`. -/

/-- The thread-local cells of thread `t` of CTA `c` agree in configurations `u` and `v`. -/
def K22LocalEq {P : Type} (c : Cta) (t : Nat) (u v : Config P) : Prop :=
  ∀ A : Allocation, A.form.lifetime = .thread → ∀ off,
    u.mem.cell (A.addr c t off) = v.mem.cell (A.addr c t off)

/-- UNSIGNED helper (round 20). A step that appends only occurrences of other threads, the
thread's own barrier halves and its own empty segments keeps `K22LocalEq`
(`genK22C_local_frame_barrierE`). -/
theorem k22LocalEq_step (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {x y v : Config (Except String Cursor)} {ch : Choice}
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y) {c : Cta} {g t : Nat}
    (hnt : ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
      (∀ g', o.owner ≠ .thread c g' t) ∨
        (∃ e k, o = .issued (.thread c g t) e ∧ e.event = SyncCut.half c 256 k) ∨
        o = .segment (.thread c g t) ∅ ∅)
    (h : K22LocalEq c t x v) : K22LocalEq c t y v := fun A hl off =>
  (genK22C_local_frame_barrierE env σ threads (vals := vals) cfg clearCfg (.cons st (.nil _)) hnt hl off).trans
    (h A hl off)

/-- The cells of the scalar `k22Var c n` are the cells of its allocation for the worker's thread. -/
theorem k22Var_mem_addr {c : Worker} {t : Nat} (htid : c.tid = some t) {n : Name}
    (hst : c.storage n = n.toString) {p : Addr} (hp : p ∈ regionSet (k22Var c n)) :
    p = (⟨n, .var (.string "int32") none⟩ : Allocation).addr c.cta t p.offset := by
  obtain ⟨hs, hr⟩ := hp
  obtain ⟨sp, rg, off⟩ := p
  simp only [k22Var, Allocation.addr, htid, hst, Option.getD_some] at hs hr ⊢
  rw [hs, hr]

/-- A segment step of agent `a` keeps every cell outside the segment's writes. -/
theorem k22_step_segment_cell {P : Type} {l : Launch P} {x y : Config P} {a : Agent} {pc : P}
    (st : step l x (.agent a) y) (hpc : x.pc a = some (.ready pc))
    (hfs : SegFrame ((l.program a).segment pc)) {q : Addr}
    (hq : q ∉ ((l.program a).segment pc).writes x.mem) : y.mem.cell q = x.mem.cell q := by
  cases st with
  | segment atPC code _ _ success =>
    rw [hpc] at atPC
    cases atPC
    subst code
    exact hfs _ _ success q hq
  | fire atPC => rw [hpc] at atPC; cases atPC

/-- A fired half of launch thread `a` from a count of at most 1 raises the count by one. -/
theorem k22ChainInv_fire_le1 {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {vals : List (Name × Int)} {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    {a : ScaleArgs} {g t tx : Nat} {f0 : Expr.Frame} {x y : Config (Except String Cursor)}
    (I : K22ChainInv env σ threads vals cfg clearCfg a g t tx f0 x)
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x (.agent a.threadAgent) y) {e : Emission}
    {tl : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hx : x.pc a.threadAgent = some (.waiting e tl k)) (h01 : seenOf x.history a.threadAgent ≤ 1) :
    seenOf y.history a.threadAgent = seenOf x.history a.threadAgent + 1 := by
  have hsingle : ∃ m, e = k22Half a m ∧ tl = [] := by
    rcases Nat.le_one_iff_eq_zero_or_eq_one.1 h01 with h0 | h1
    · rcases I.1 h0 with hp | ⟨_, _, _, hw⟩
      · rw [hx] at hp; cases hp
      · rw [hx] at hw
        injection hw with hw
        injection hw with e1 e2 _
        exact ⟨0, e1, e2⟩
    · obtain ⟨_, _, _, _, _, _, hor⟩ := I.2.1 h1
      rcases hor with hp | ⟨_, _, _, hw⟩
      · rw [hx] at hp; cases hp
      · rw [hx] at hw
        injection hw with hw
        injection hw with e1 e2 _
        exact ⟨1, e1, e2⟩
  obtain ⟨m, rfl, rfl⟩ := hsingle
  obtain ⟨_, _, hyh⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 m)
  have h1 : seenOf [Occurrence.issued a.threadAgent (k22Half a m)] a.threadAgent = 1 := by
    simp [seenOf, issuedBy]
  rw [hyh, seenOf_append, h1]

/-- UNSIGNED. **The count-2 segment step of launch thread `a`**: a configuration `x2` reachable from
the initial configuration where `a` is ready at `p2` with count 2, the step of `a` from it to
`y2`, and the next event of `p2` at `x2`'s memory, the arrival `k22Half a 2` with continuation
`k`. -/
def K22Seg2 (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int))
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (σI : DistState) (a : ScaleArgs)
    (x2 y2 : Config (Except String Cursor)) (p2 : Cursor)
    (k : List (Option VeriTile.Triton.MemCell) → Except String Cursor) : Prop :=
  (∃ cs2, Run (genLaunchC env σ threads vals cfg clearCfg)
    ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs2 x2) ∧
  x2.pc a.threadAgent = some (.ready (.ok p2)) ∧ seenOf x2.history a.threadAgent = 2 ∧
  step (genLaunchC env σ threads vals cfg clearCfg) x2 (.agent a.threadAgent) y2 ∧
  (Nested.program a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
      (.ok p2) x2.mem = .emitGroup (k22Half a 2) [] k

/-- UNSIGNED. **The witness chain** of launch thread `a` at configuration `x` (round 20):
`K22ChainInv4`, and from the count-2 segment step on, that step (`K22Seg2`), the resumptions
after it, and the agreement of the thread's local cells with the configuration `y2` after it. -/
def K22ChainInvW (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int))
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (σI : DistState) (a : ScaleArgs)
    (g t tx : Nat) (f0 : Expr.Frame) (x : Config (Except String Cursor)) : Prop :=
  K22ChainInv4 env σ threads vals cfg clearCfg a g t tx f0 x ∧
  (seenOf x.history a.threadAgent = 2 → ∀ e tl k, x.pc a.threadAgent = some (.waiting e tl k) →
    ∃ x2 y2 p2, K22Seg2 env σ threads vals cfg clearCfg σI a x2 y2 p2 k ∧
      K22LocalEq a.worker.cta t x y2) ∧
  (seenOf x.history a.threadAgent = 3 → ∃ x2 y2 p2 k vs p3,
    K22Seg2 env σ threads vals cfg clearCfg σI a x2 y2 p2 k ∧ k vs = .ok p3 ∧
    K22LocalEq a.worker.cta t x y2 ∧
    (x.pc a.threadAgent = some (.ready (.ok p3)) ∨
      ∃ σ3 k3, p3.cutAfter a.worker a.signalRegion (p3.frame σ3) =
          .ok (.emitGroup (k22Half a 3) [] k3) ∧
        x.pc a.threadAgent = some (.waiting (k22Half a 3) [] k3))) ∧
  (seenOf x.history a.threadAgent = 4 → ∀ p, x.pc a.threadAgent = some (.ready (.ok p)) →
    ∃ x2 y2 p2 k vs p3 σ3 k3 ws, K22Seg2 env σ threads vals cfg clearCfg σI a x2 y2 p2 k ∧
      k vs = .ok p3 ∧
      p3.cutAfter a.worker a.signalRegion (p3.frame σ3) = .ok (.emitGroup (k22Half a 3) [] k3) ∧
      k3 ws = .ok p ∧ K22LocalEq a.worker.cta t x y2)

/-- UNSIGNED helper (round 20). **`K22ChainInvW` is kept by every step from a reachable
configuration**, under the premises of `k22ChainInv4_step`. The count-2 segment step records
itself (`K22Seg2`); firing `k22Half a 2` and `k22Half a 3` resumes at `k vs` and `k3 ws`; the
count-3 segment is empty; other choices append no occurrence of the thread (`hown`), so every step
after the record keeps the thread's local cells (`k22LocalEq_step`). -/
theorem k22ChainInvW_step (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState) {x y : Config (Except String Cursor)} {ch : Choice}
    (hown : ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (rx : ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x)
    (hI : K22ChainInvW env σ threads vals cfg clearCfg σI a g t tx f0 x)
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y) :
    K22ChainInvW env σ threads vals cfg clearCfg σI a g t tx f0 y := by
  have hI4 := k22ChainInv4_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA hag hctx hhead hown
    hI.1 st
  obtain ⟨⟨⟨I, J2, J3⟩, -⟩, W2, W3, W4⟩ := hI
  refine ⟨hI4, ?_⟩
  by_cases hch : ch = .agent a.threadAgent
  swap
  · obtain ⟨hpc, hsn⟩ := k22_step_other st hch
    have hL : ∀ y2, K22LocalEq a.worker.cta t x y2 → K22LocalEq a.worker.cta t y y2 := fun _ =>
      k22LocalEq_step env σ threads (vals := vals) cfg clearCfg st (g := g)
        (fun ext he o ho => .inl (hown hch ext he o ho))
    rw [hpc, hsn]
    refine ⟨fun h2 e tl k hw => ?_, fun h3 => ?_, fun h4 p hp => ?_⟩
    · obtain ⟨x2, y2, p2, hS, hE⟩ := W2 h2 e tl k hw
      exact ⟨x2, y2, p2, hS, hL _ hE⟩
    · obtain ⟨x2, y2, p2, k, vs, p3, hS, hk, hE, hor⟩ := W3 h3
      exact ⟨x2, y2, p2, k, vs, p3, hS, hk, hL _ hE, hor⟩
    · obtain ⟨x2, y2, p2, k, vs, p3, σ3, k3, ws, hS, hk, hc, hw, hE⟩ := W4 h4 p hp
      exact ⟨x2, y2, p2, k, vs, p3, σ3, k3, ws, hS, hk, hc, hw, hL _ hE⟩
  subst hch
  -- an own fired half keeps the local cells
  have hLh : ∀ (m : Nat) y2, y.history = x.history ++ [.issued a.threadAgent (k22Half a m)] →
      K22LocalEq a.worker.cta t x y2 → K22LocalEq a.worker.cta t y y2 := fun m _ hyh =>
    k22LocalEq_step env σ threads (vals := vals) cfg clearCfg st (g := g) fun ext he o ho => by
      rw [hyh] at he
      obtain rfl := List.append_cancel_left he
      simp only [List.mem_singleton] at ho
      subst ho
      exact .inr (.inl ⟨_, m, by rw [hA], rfl⟩)
  rcases hx : x.pc a.threadAgent with _ | (⟨pc⟩ | ⟨e, tl, k⟩)
  · exfalso
    cases st with
    | segment atPC => rw [hx] at atPC; cases atPC
    | fire atPC => rw [hx] at atPC; cases atPC
  · obtain ⟨hy, hyh⟩ := k22_step_segment st hx
    have hsy : seenOf y.history a.threadAgent = seenOf x.history a.threadAgent := by
      rw [hyh, seenOf_seg]
    have hnr : ∀ p, y.pc a.threadAgent ≠ some (.ready (.ok p)) := fun p hp => by
      rw [hy] at hp
      cases hn : ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).next pc x.mem <;>
        rw [hn] at hp <;> simp [Next.cursor] at hp
    rw [hsy]
    refine ⟨fun h2 e tl k hw => ?_, fun h3 => ?_, fun _ p hp => absurd hp (hnr p)⟩
    · -- the count-2 segment step records itself
      cases pc with
      | error err =>
        rw [hy, genLaunchC_next_error hth] at hw
        cases hw
      | ok p =>
        obtain ⟨htodo, hsig, -, -, -, -⟩ :=
          k22ChainInv_rankCur env σ threads (vals := vals) cfg clearCfg h he hr L hag hhead I h2 hx
        obtain ⟨-, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
          (clearCfg := clearCfg) hth (p := p) (.inr (genK22C_rankRest_code cfg clearCfg h hr htodo hsig).2)
        obtain ⟨rfl, rfl, -⟩ := hI4.1.2.1 (hsy.trans h2) e tl k hw
        rw [hy, hnx] at hw
        cases hn : (Nested.program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
              (.ok p) x.mem with
        | finish => rw [hn] at hw; cases hw
        | emitGroup e' tl' k' =>
          rw [hn] at hw
          injection hw with hw
          injection hw with q1 q2 q3
          subst q1 q2 q3
          exact ⟨x, y, p, ⟨rx, hx, h2, st, hn⟩, fun _ _ _ => rfl⟩
    · -- the count-3 segment is empty and emits the return
      obtain ⟨x2, y2, p2, k, vs, p3, hS, hk, hE, hor⟩ := W3 h3
      cases pc with
      | error err =>
        rw [hx] at hor
        rcases hor with hor | ⟨_, _, _, hor⟩ <;> cases hor
      | ok p =>
        rw [hx] at hor
        rcases hor with hor | ⟨_, _, _, hor⟩
        swap
        · cases hor
        injection hor with hor
        injection hor with hor
        injection hor with hor
        subst hor
        obtain ⟨p', σ2, k', vs', p3', hR, hn2, hk3, hor'⟩ := J3 h3
        rw [hx] at hor'
        rcases hor' with hor' | ⟨_, _, _, hor'⟩
        swap
        · cases hor'
        injection hor' with hor'
        injection hor' with hor'
        injection hor' with hor'
        subst hor'
        obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
        obtain ⟨-, -, hround⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion
          htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2
        obtain ⟨p1, hp1, hc1, -, hcut⟩ := hround vs'
        rw [hk3] at hp1
        injection hp1 with hp1
        subst hp1
        obtain ⟨-, hpend1, -⟩ := genK22C_rankBarrier_midD cfg clearCfg h hr a.worker a.signalRegion
          htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2 hk3
        obtain ⟨k3, hk3c, -⟩ := hcut x.mem
        have hfree : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
          simp [hc1, Macro.anyNestedList]
        obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
          (clearCfg := clearCfg) hth (p := p) (.inr hfree)
        obtain ⟨hrd, hwr⟩ := Nested.program_segment_flat a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hfree hpend1
          x.mem
        have hE' : K22LocalEq a.worker.cta t y y2 :=
          k22LocalEq_step env σ threads (vals := vals) cfg clearCfg st (g := g) (fun ext he o ho => by
            rw [hyh] at he
            obtain rfl := List.append_cancel_left he
            simp only [List.mem_singleton] at ho
            subst ho
            refine .inr (.inr ?_)
            rw [hseg, hrd, hwr, hc1, hA]
            try rfl) hE
        refine ⟨x2, y2, p2, k, vs, p, hS, hk, hE', .inr ⟨x.mem, k3, hk3c, ?_⟩⟩
        rw [hy, hnx, Nested.program_next_nil a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc1 hpend1
          x.mem hk3c]
        rfl
  · -- a fire
    obtain ⟨vs0, hy0⟩ := k22_step_fire_ready st hx
    by_cases h2 : seenOf x.history a.threadAgent = 2
    · obtain ⟨x2, y2, p2, hS, hE⟩ := W2 h2 e tl k hx
      obtain ⟨rfl, rfl, p, σ2, hR, hn2⟩ := J2 h2 e tl k hx
      obtain ⟨vs, hy, hyh⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 2)
      have hsy : seenOf y.history a.threadAgent = 3 := by
        rw [hyh, seenOf_append, h2]; simp [seenOf, issuedBy]
      rw [hsy, hy]
      refine ⟨fun h => absurd h (by decide), fun _ => ?_, fun h => absurd h (by decide)⟩
      obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
      obtain ⟨-, -, hround⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion
        htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2
      obtain ⟨p3, hp3, -⟩ := hround vs
      exact ⟨x2, y2, p2, k, vs, p3, hS, hp3, hLh 2 y2 hyh hE, .inl (by rw [hp3])⟩
    by_cases h3 : seenOf x.history a.threadAgent = 3
    · obtain ⟨x2, y2, p2, k', vs, p3, hS, hk, hE, hor⟩ := W3 h3
      rw [hx] at hor
      rcases hor with hor | ⟨σ3, k3, hcut, hor⟩
      · cases hor
      injection hor with hor
      injection hor with q1 q2 q3
      subst q1 q2 q3
      obtain ⟨ws, hy, hyh⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 3)
      have hsy : seenOf y.history a.threadAgent = 4 := by
        rw [hyh, seenOf_append, h3]; simp [seenOf, issuedBy]
      rw [hsy, hy]
      refine ⟨fun h => absurd h (by decide), fun h => absurd h (by decide), fun _ p hp => ?_⟩
      injection hp with hp
      injection hp with hp
      exact ⟨x2, y2, p2, k', vs, p3, σ3, k, ws, hS, hk, hcut, hp, hLh 3 y2 hyh hE⟩
    · have hlt := k22_step_fire_seen st hx
      have hy234 : seenOf y.history a.threadAgent ≠ 3 ∧ seenOf y.history a.threadAgent ≠ 4 := by
        by_cases h01 : seenOf x.history a.threadAgent ≤ 1
        · have := k22ChainInv_fire_le1 I st hx h01
          omega
        · omega
      rw [hy0]
      exact ⟨fun _ _ _ _ hw => (by cases hw), fun h => absurd h hy234.1, fun h => absurd h hy234.2⟩

/-- UNSIGNED (round 20). **`K22ChainInvW` on every run** of the generated launch from its initial
configuration, under the premises of `genK22C_run_chainInv4`. -/
theorem genK22C_run_chainInvW (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s) :
    K22ChainInvW env σ threads vals cfg clearCfg σI a g t tx f0 s :=
  (run_keeps (fun x => K22ChainInvW env σ threads vals cfg clearCfg σI a g t tx f0 x ∧
      ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x)
    (fun x ch y ⟨hI, cs', rx⟩ st => ⟨k22ChainInvW_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA
      hag hctx hhead σI (hown x ch y cs' rx st) ⟨cs', rx⟩ hI st, cs' ++ [ch],
      run_append' rx (.cons st (.nil _))⟩)
    r ⟨⟨genK22C_run_chainInv4 env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0 hctx hhead
      σI hown (.nil _),
      fun h2 => absurd h2 (by simp [Launch.initial, seenOf]),
      fun h3 => absurd h3 (by simp [Launch.initial, seenOf]),
      fun h4 => absurd h4 (by simp [Launch.initial, seenOf])⟩, [], .nil _⟩).1

/-- UNSIGNED helper (round 20). **The head facts at every memory from the bundle**
`K22Count2Prem` (as `genK22C_run_count2_segInv` derives them). -/
theorem k22Count2Prem_hhead {σ : DistState} {cfg : K22BarrierCfg} {vals : List (Name × Int)} {clearCfg : Layout.K22ClearCfg}
    (h : RankClearBarrier clearCfg) {L : LayoutParams} {rank : Rank} {bx : Nat} {a : ScaleArgs}
    {tx : Nat} {f0 : Expr.Frame} {g : Nat} (hag : a.worker.agent = .thread a.worker.cta g tx)
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0) :
    ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3 := by
  have htid' : a.worker.tid.isSome = Bool.true := by rw [P.htid]; rfl
  have htx := P.htx
  have h4 := P.h4
  have h8 := P.h8
  have hsm := P.hsm
  have hlt := P.hlt
  have hb := P.hb
  have hner := P.hner
  have hnrr := P.hnrr
  have hrb8 := P.hrb8
  have hsm' : (L.numExperts + 4 - 1) / 4 ≤ bx := by
    simpa [LayoutParams.smBegin, h4] using hsm
  have key : ((bx : Int) - ((L.numExperts : Int) + 3) / 4) * 8 = (L.rankBegin bx : Int) := by
    simp only [LayoutParams.rankBegin, LayoutParams.smBegin, h4, h8]
    omega
  have hlt' : (L.rankBegin bx : Int) < L.numRanks := by exact_mod_cast hlt
  exact fun σ' => genK22C_headRuns_of_frame cfg clearCfg h bx tx g a.worker htx P.hctx P.hk hag htid'
    P.hstE P.hst _ P.hf P.hph P.hbx P.heps P.hne P.hrps P.hnr (by omega) ⟨by omega, by omega⟩
    ⟨by omega, by omega⟩ (by rw [key]; exact_mod_cast hrb8) ⟨by rw [key]; omega, by rw [key]; exact hlt'⟩

/-- UNSIGNED (round 20). **The count-4 frame premise `hfr4` on runs.** On every run of the
generated launch from its initial configuration, a ready cursor `p` at count 4 of launch thread
`a` (thread `tx` of rank CTA `bx`, with its bundle `K22Count2Prem`) has a frame in the run's memory
that meets `K22TailInv`. The witness chain `K22ChainInvW` gives the count-2 segment step from
`x2`; there `genK22C_run_count2_segInv` gives `K22SegInv`, `genK22C_rankSeg_framed` carries it to
the segment's end frame `f'` and keeps every cell outside `k22TokLoopW`,
`genK22C_rankBarrier_resume_names` gives `p`'s names from `f'`, and the two range cells keep their
values from `f'` to the run's end (`k22Var_notW`, `k22_step_segment_cell`, `K22LocalEq`).
`k22TailInv_of_segInv` concludes. The premises beyond the bundle are named: `ha` (scoped
allocations), `hL` (`L.threads = 256`), `hsum` (the storage of `rank_begin_idx` is not `sum`'s),
`hout` (`num_tokens_per_rank` in the start frame is the pinned tensor) and `hown`. -/
theorem genK22C_run_hfr4 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g tx)
    (hag : a.worker.agent = .thread a.worker.cta g tx) (P : K22Count2Prem σ cfg vals L rank bx a tx f0)
    (ha : AllocsScoped a.worker) (hL : L.threads = 256)
    (hsum : a.worker.storage `rank_begin_idx ≠ a.worker.storage `sum)
    (hout : ∃ r, f0.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' tx) :
    ∀ s p cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' s →
      s.pc a.threadAgent = some (.ready (.ok p)) → seenOf s.history a.threadAgent = 4 →
      K22TailInv L rank bx tx a.worker (p.frame s.mem) := by
  intro s p cs' rs hpc h4
  have hhead := k22Count2Prem_hhead h hag P
  obtain ⟨-, -, -, W4⟩ := genK22C_run_chainInvW env σ threads (vals := vals) cfg clearCfg h he hr L P.hc hth hA hag
    P.htxq P.hf0 P.hctx hhead σI hown rs
  obtain ⟨x2, y2, p2, k, vs, p3, σ3, k3, ws, ⟨⟨cs2, r2⟩, hx2, h2, st2, hn2⟩, hk, hc3, hw, hE⟩ :=
    W4 h4 p hpc
  obtain ⟨htodo, hpend, hSeg, hnames⟩ := genK22C_run_count2_segInv env σ threads (vals := vals) cfg clearCfg h he hr
    L rank bx P.hc hth hA hag P.htxq P.hf0 P.htx P.hctx P.hk P.htid P.hcta P.hstR P.hstE P.hst P.hsb
    P.hse P.hstb P.hste P.hf P.hph P.hbx P.heps P.hne P.hrps P.hnr P.htok P.hnt P.hth' P.hfi P.hfj
    P.hfree P.h4 P.h8 P.hsm P.hlt P.hb P.hner P.hnrr P.hrb8 σI hown r2 hx2 h2
  obtain ⟨-, hsig, -, hterm, hph2, hthr⟩ := k22ChainInv_rankCur env σ threads (vals := vals) cfg clearCfg h he hr L
    hag hhead (genK22C_run_chainInv env σ threads (vals := vals) cfg clearCfg h he hr L P.hc hth hA hag P.htxq P.hf0
      hhead σI hown r2) h2 hx2
  obtain ⟨f', hrun, hnm, hfx, hfl⟩ := genK22C_rankBarrier_resume_names cfg clearCfg h hr a.worker
    a.signalRegion htodo hsig hpend hterm hag P.hctx (k22Worker_tid a) hthr hph2 x2.mem hn2 hk hc3 hw
  obtain ⟨hW, -, hg⟩ := genK22C_rankSeg_framed cfg clearCfg h hr L rank bx tx a.worker P.hctx ha hL
    P.htx (by rw [P.h8]) (p2.frame x2.mem) hSeg
  obtain ⟨hSeg', hkeep⟩ := hg f' hrun
  have hX := genK22C_rankSeg_namesExt cfg clearCfg h hr a.worker
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) P.hctx
    (k22Worker_tid a) hrun
  have hl2 : ∀ n, n ∉ [`expert_begin, `expert_end] → (n == SyncCut.phaseName) = Bool.false →
      f'.names.lookup n = (k22HeadPre a.worker tx ++ f0.names).lookup n := fun n h1 h2 => by
    rw [hX.lookup h1]
    show p2.names.lookup n = _
    rw [hnames, lookup_cons_ne h2, lookup_cons_ne h2]
  have hlb : f'.names.lookup `rank_begin_idx = some (.region (k22Var a.worker `rank_begin_idx)) := by
    rw [hl2 _ (by decide) (by decide)]
    rfl
  have hle : f'.names.lookup `rank_end_idx = some (.region (k22Var a.worker `rank_end_idx)) := by
    rw [hl2 _ (by decide) (by decide)]
    rfl
  have hout' : ∃ r, f'.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks] := by
    rw [hl2 _ (by decide) (by decide)]
    simp only [k22HeadPre, List.cons_append]
    repeat rw [lookup_cons_ne (by decide)]
    exact hout
  have hfs := genK22C_segFrame env σ threads (vals := vals) cfg clearCfg a.threadAgent (.ok p2)
  obtain ⟨hcode2, hnf2⟩ := genK22C_rankRest_code cfg clearCfg h hr htodo hsig
  obtain ⟨hseg2, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p2) (.inr hnf2)
  obtain ⟨-, hwr2⟩ := Nested.program_segment_flat a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hnf2 hpend x2.mem
  have hmem : ∀ n, a.worker.storage n = n.toString →
      (∀ m ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx],
        a.worker.storage n ≠ a.worker.storage m) →
      ∀ q ∈ regionSet (k22Var a.worker n), (p.frame s.mem).memory.cell q = f'.memory.cell q := by
    intro n hst hne q hq
    have hqW := k22Var_notW L rank bx tx a.worker hne q hq
    have e := k22Var_mem_addr P.htid hst hq
    calc s.mem.cell q = y2.mem.cell q := by rw [e]; exact hE _ rfl _
      _ = x2.mem.cell q := k22_step_segment_cell st2 hx2 hfs (by
          rw [hseg2, hwr2, hcode2]; exact fun hm => hqW (hW hm))
      _ = f'.memory.cell q := (hkeep q hqW).symm
  exact k22TailInv_of_segInv L rank a.worker hSeg' hlb hle hsum hout' hnm hfx hfl
    (fun q hq => hq.elim (hmem _ P.hstb P.hsb q) (hmem _ P.hste P.hse q))

/-- UNSIGNED (round 20). **`genK22C_run_seg4_frame` without `hfr4`**: a count-4 segment
occurrence of launch thread `a` is empty or has the `DL:147–152` footprint from a frame meeting
`K22TailInv`, with `hfr4` discharged by `genK22C_run_hfr4` under the bundle `K22Count2Prem` and
the named premises `ha`, `hL`, `hsum`, `hout` and `hown`. -/
theorem genK22C_run_seg4_frameW (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g tx)
    (hag : a.worker.agent = .thread a.worker.cta g tx) (P : K22Count2Prem σ cfg vals L rank bx a tx f0)
    (ha : AllocsScoped a.worker) (hL : L.threads = 256)
    (hsum : a.worker.storage `rank_begin_idx ≠ a.worker.storage `sum)
    (hout : ∃ r, f0.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' tx)
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i : Nat} {R W : Set Addr} (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h4 : seenOf (f.history.take i) a.threadAgent = 4) :
    (R = ∅ ∧ W = ∅) ∨ ∃ fr, K22TailInv L rank bx tx a.worker fr ∧
      R = (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).reads fr ∧
      W = (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes fr :=
  genK22C_run_seg4_frame env σ threads (vals := vals) cfg clearCfg h he hr L rank bx P.hc hth hA hag P.htxq P.hf0
    P.hctx (k22Count2Prem_hhead h hag P) σI hown
    (genK22C_run_hfr4 env σ threads (vals := vals) cfg clearCfg h he hr L rank bx hth hA hag P ha hL hsum hout σI hown)
    r hx h4

/-- UNSIGNED (round 20). **Count 4 against count 4 without `hfr4`**: `genK22C_run_seg4_noConflict`
with both threads' `hfr4` discharged by `genK22C_run_hfr4`. Two different threads `tx ≠ tx'` of
rank CTA `bx`, each with its bundle `K22Count2Prem` and the named premises of
`genK22C_run_seg4_frameW`, never access one cell in their count-4 segments with one of them
writing it. -/
theorem genK22C_run_seg4_noConflictW (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks) (hL : L.threads = 256) (σI : DistState)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {g tx g' tx' : Nat} {f0 f0' : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g tx) (hag : a.worker.agent = .thread a.worker.cta g tx)
    (hA' : a'.threadAgent = .thread a'.worker.cta g' tx')
    (hag' : a'.worker.agent = .thread a'.worker.cta g' tx') (hne : tx ≠ tx')
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0) (P' : K22Count2Prem σ cfg vals L rank bx a' tx' f0')
    (ha : AllocsScoped a.worker) (ha' : AllocsScoped a'.worker)
    (hsum : a.worker.storage `rank_begin_idx ≠ a.worker.storage `sum)
    (hsum' : a'.worker.storage `rank_begin_idx ≠ a'.worker.storage `sum)
    (hout : ∃ r, f0.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    (hout' : ∃ r, f0'.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' tx)
    (hown' : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a'.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g'', o.owner ≠ .thread a'.worker.cta g'' tx')
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i j : Nat} {R W R' W' : Set Addr}
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (h4 : seenOf (f.history.take i) a.threadAgent = 4)
    (h4' : seenOf (f.history.take j) a'.threadAgent = 4)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False :=
  genK22C_run_seg4_noConflict env σ threads (vals := vals) cfg clearCfg h he hr L rank bx P.hc hb31 hc8 hcN σI hth
    hth' hA hag hA' hag' P.htid P'.htid hne P.htx P'.htx P.htxq P'.htxq P.hf0 P'.hf0 P.hctx P'.hctx
    ha ha' (k22Count2Prem_hhead h hag P) (k22Count2Prem_hhead h hag' P') hown hown'
    (genK22C_run_hfr4 env σ threads (vals := vals) cfg clearCfg h he hr L rank bx hth hA hag P ha hL hsum hout σI hown)
    (genK22C_run_hfr4 env σ threads (vals := vals) cfg clearCfg h he hr L rank bx hth' hA' hag' P' ha' hL hsum' hout'
      σI hown')
    r hx hy h4 h4' hax hay hwr

/-! ## 37. A witness with the four tensors (round 20)

`k22Bound_witness_segExtra` and `k22Bound_witness_count2` use writer 1's witness launch, which has
no tensors. `k22WArgsT bx nt` adds the four kernel parameters (`DL:78`) as rank 0's global tensors
with the reference shapes for `nt` tokens: `topk_idx` (`[nt, 8]`, int64), `is_token_in_rank`
(`[nt, 8]`), `num_tokens_per_rank` (`[8]`) and `num_tokens_per_expert` (`[32]`). On a memory
`k22WMem v` with any cells `v`, `k22Bound_witness_tensors` shows the tensor premises together on
its bound start frame, for two tokens: `K22TopkInput` (`htopk` of `genK22C_segExtra_launchBound`,
when `v` holds the `topk_idx` values), the tensor fields `hept` and `hfree` there, the field `htok`
of `K22Count2Prem`, the premise `hout` of `genK22C_run_hfr4`, and `K22PinnedTensors` (hence
`hTr` and `hTs`, `k22TensorsRead_of_pinned`, `k22TensorsScoped_of_pinned`). -/

/-- The four kernel parameters as rank 0's global tensors, for `nt` tokens. -/
def k22WTensorsT (nt : Nat) : List (Name × Expr.Scalar) :=
  [(`topk_idx, .region ⟨⟨.global 0, "topk_idx", 0⟩, Expr.denseAxes [nt, 8], .int, Bool.true⟩),
   (`is_token_in_rank,
     .region ⟨⟨.global 0, "is_token_in_rank", 0⟩, Expr.denseAxes [nt, 8], .int, Bool.false⟩),
   (`num_tokens_per_rank,
     .region ⟨⟨.global 0, "num_tokens_per_rank", 0⟩, Expr.denseAxes [8], .int, Bool.false⟩),
   (`num_tokens_per_expert,
     .region ⟨⟨.global 0, "num_tokens_per_expert", 0⟩, Expr.denseAxes [32], .int, Bool.false⟩)]

/-- Writer 1's witness arguments `k22WArgs bx k22WCaps` with the four tensors for `nt` tokens. -/
def k22WArgsT (bx nt : Nat) : ScaleArgs := { k22WArgs bx k22WCaps with tensors := k22WTensorsT nt }

/-- A one-rank memory with cells `v`. -/
def k22WMem (v : Addr → VeriTile.Triton.MemCell) : DistState :=
  { DistState.single default with cell := v }

/-- UNSIGNED (round 20). **The tensor premises hold together on a witness launch with tensors**:
on rank CTA 8 of `k22WArgsT 8 2` (two tokens) and the memory `k22WMem v`, for every `L` with two
tokens, `topK = 8` and eight ranks whose `topk_idx` values are 32-bit and held by `v`. Not covered:
`hnt` (`num_tokens` is not bound, #2804 P16) and `hcells` (a memory fact along the run). -/
theorem k22Bound_witness_tensors (L : LayoutParams) (hT : L.numTokens = 2) (hK : L.topK = 8)
    (hR : L.numRanks = 8) (v : Addr → VeriTile.Triton.MemCell)
    (hv : ∀ (t : Fin L.numTokens) (j : Fin L.topK),
      v ⟨.global 0, "topk_idx", t.val * L.topK + j.val⟩ = .of .int (L.topkIdx t j))
    (hrng : ∀ (t : Fin L.numTokens) (j : Fin L.topK), -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31) :
    ∃ g0, (k22WArgsT 8 2).toExecFrameBound (k22WMem v) none = .ok g0 ∧
      K22TopkInput L 0 g0 ∧
      (∃ r, g0.names.lookup `is_token_in_rank = some (.region r) ∧
        r.base = ⟨.global 0, "is_token_in_rank", 0⟩ ∧
        r.axes = Expr.denseAxes [L.numTokens, L.numRanks]) ∧
      (∃ r, g0.names.lookup `num_tokens_per_rank = some (.region r) ∧
        r.base = ⟨.global 0, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks]) ∧
      (k22WArgsT 8 2).tensors.lookup `experts_per_rank = none ∧
      (∀ m ∈ k22TokNames, (k22WArgsT 8 2).tensors.lookup m = none ∧
        (k22WArgsT 8 2).consts.lookup m = none) ∧
      K22PinnedTensors 0 (k22WArgsT 8 2) ∧
      g0.names.lookup `threads = some (.integer 256) ∧
      g0.names.lookup `experts_per_rank = some (.integer 4) := by
  refine ⟨_, rfl, ⟨⟨_, rfl, rfl, by rw [hT, hK], rfl, rfl, fun t j => hv t j⟩, by rw [hK]; rfl,
    hrng⟩, ⟨_, rfl, rfl, by rw [hT, hR]⟩, ⟨_, rfl, rfl, by rw [hR]⟩, rfl, ?_,
    ?_, rfl, rfl⟩
  intro m hm
  simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl <;> exact ⟨rfl, rfl⟩
  intro n r hm
  simp only [k22WArgsT, k22WTensorsT, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    Expr.Scalar.region.injEq] at hm
  rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact ⟨rfl, by decide⟩

/-! ## 38. Count 0 against count 0 under the head's thread footprint (round 20)

The head segment (count 0, `DL:78–120`) of a rank-CTA thread writes thread-local scalars and its
own shares of the two shared clears (`DL:89`, `DL:120`). Writer 1's `genK22C_head_fp` bounds its
footprint by `k22Extra ∪ k22Cleared`, which holds every thread's share, so it does not separate two
threads. `K22HeadFp` is the thread-precise form, a named premise: at every memory the start
cursor's segment writes only thread-local cells and the thread's shares of the two views
`k22HeadViews`, and reads only thread-local and global cells. Under it, `genK22C_run_seg0_noConflict`
orders nothing: two threads `t ≠ t'` never conflict in their count-0 segments. Local cells are
excluded by accessibility (`run_appended_accessible`, `accessibleAt_local`), the shares by
`Ops.fillShare_disjoint` within one view and by region name across the two views. -/

/-- The two shared views of the head of worker `c`: the counts buffer (`DL:88`) and the rank
buffer (`DL:119`). -/
def k22HeadViews (c : Worker) : List Expr.Region :=
  [k22View c.storage c.cta c.tid expShAlloc [256, 4], k22View c.storage c.cta c.tid rankShAlloc [256, 8]]

/-- UNSIGNED named premise (round 20). **The head's thread footprint** of launch thread `a`
(share index `t`): at every memory, the segment at the start cursor writes only thread-local cells
and `a`'s shares of the two views `k22HeadViews`, and reads only thread-local and global cells. -/
def K22HeadFp (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int))
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (a : ScaleArgs) (t tx : Nat)
    (f0 : Expr.Frame) : Prop :=
  ∀ τ, (∀ q ∈ (((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).segment
        (.ok (k22P0 cfg clearCfg f0 tx))).writes τ,
      (∃ c u, q.space = .local c u) ∨ ∃ v ∈ k22HeadViews a.worker, q ∈ Ops.fillShare v 0 256 4 t) ∧
    (∀ q ∈ (((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).segment
        (.ok (k22P0 cfg clearCfg f0 tx))).reads τ,
      (∃ c u, q.space = .local c u) ∨ ∃ r, q.space = .global r)

/-- A share cell of a head view lies in the worker's shared space, under the view's region. -/
theorem k22HeadViews_share {c : Worker} {v : Expr.Region} (hv : v ∈ k22HeadViews c) {t : Nat}
    {p : Addr} (h : p ∈ Ops.fillShare v 0 256 4 t) :
    p.space = .shared c.cta ∧ p.region = v.base.region := by
  have hc := Ops.fillShare_subset_cells h
  refine ⟨?_, ?_⟩
  · rw [Expr.Region.space_of_mem_cells hc]
    simp only [k22HeadViews, List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl <;> rfl
  · obtain ⟨_, _, hs, rfl⟩ := hc
    exact (Expr.Region.select_base hs).2.1

/-- UNSIGNED helper (round 20). **Two threads' head shares are disjoint**: a cell in thread `t`'s
share of one head view and in thread `t'`'s share of one head view of the same worker data forces
`t = t'`, when the two views' storage names differ. -/
theorem k22HeadViews_share_disjoint {c : Worker}
    (hsv : c.storage expShAlloc.name ≠ c.storage rankShAlloc.name) {t t' : Nat} {p : Addr}
    {v v' : Expr.Region} (hv : v ∈ k22HeadViews c) (hv' : v' ∈ k22HeadViews c)
    (h : p ∈ Ops.fillShare v 0 256 4 t) (h' : p ∈ Ops.fillShare v' 0 256 4 t') : t = t' := by
  by_contra hne
  have e := (k22HeadViews_share hv h).2.symm.trans (k22HeadViews_share hv' h').2
  simp only [k22HeadViews, List.mem_cons, List.not_mem_nil, or_false] at hv hv'
  rcases hv with rfl | rfl <;> rcases hv' with rfl | rfl
  · exact Ops.fillShare_disjoint (Ops.addrs_nodup_dense2 rfl) hne h h'
  · exact hsv (by simpa [k22View] using e)
  · exact hsv (by simpa [k22View] using e.symm)
  · exact Ops.fillShare_disjoint (Ops.addrs_nodup_dense2 rfl) hne h h'

/-- UNSIGNED (round 20). **A count-0 segment occurrence has the head's thread footprint**: on
every run of the generated launch from its initial configuration, under the premises of
`genK22C_run_chainInv` and `K22HeadFp`, a segment occurrence of launch thread `a` issued before
any of its events was appended at its start cursor. -/
theorem genK22C_run_seg0_fp (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hfp : K22HeadFp env σ threads vals cfg clearCfg a t tx f0)
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i : Nat} {R W : Set Addr} (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (h0 : seenOf (f.history.take i) a.threadAgent = 0) :
    (∀ q ∈ W, (∃ c u, q.space = .local c u) ∨
        ∃ v ∈ k22HeadViews a.worker, q ∈ Ops.fillShare v 0 256 4 t) ∧
      (∀ q ∈ R, (∃ c u, q.space = .local c u) ∨ ∃ r, q.space = .global r) := by
  obtain ⟨s, pc, ⟨⟨cs', rs⟩, -⟩, hh, hpc, hR', hW'⟩ := run_segment_origin
    (fun s => (∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' s) ∧ True)
    (fun _ _ _ ⟨⟨cs', rx⟩, _⟩ st => ⟨⟨cs' ++ [_], run_append' rx (.cons st (.nil _))⟩, trivial⟩)
    r ⟨⟨[], .nil _⟩, trivial⟩ (by simp [Launch.initial]) hx
  have h0' : seenOf s.history a.threadAgent = 0 := by rw [hh]; exact h0
  rcases (genK22C_run_chainInv env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0 hhead σI
      hown rs).1 h0' with hp | ⟨_, _, -, hw⟩
  · rw [hpc] at hp
    injection hp with hp
    injection hp with hp
    subst hp
    obtain ⟨hw, hrd⟩ := hfp s.mem
    exact ⟨by rw [hW']; exact hw, by rw [hR']; exact hrd⟩
  · rw [hpc] at hw
    cases hw

/-- UNSIGNED (round 20). **Count 0 against count 0, under the head's thread footprint.** On every
run of the generated launch from its initial configuration, count-0 segment occurrences of two
threads `t ≠ t'` whose workers have the same head views (`hviews`, for instance one rank CTA with
the default storage names) never access one cell with one of them writing it, under the premises
of `genK22C_run_seg0_fp` for each thread (with the named premise `K22HeadFp`) and `hsv` (the two
views' storage names differ). -/
theorem genK22C_run_seg0_noConflict (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) (σI : DistState)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {g t tx g' t' tx' : Nat} {f0 f0' : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hA' : a'.threadAgent = .thread a'.worker.cta g' t')
    (hag' : a'.worker.agent = .thread a'.worker.cta g' t') (hne : t ≠ t')
    (hviews : k22HeadViews a'.worker = k22HeadViews a.worker)
    (hsv : a.worker.storage expShAlloc.name ≠ a.worker.storage rankShAlloc.name)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (htxq' : evalQueryNat a' `T.get_thread_binding none = .ok tx')
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hf0' : a'.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0')
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (hhead' : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a'.worker tx' ((k22P0 cfg clearCfg f0' tx').frame σ') g1 g2 g3)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hown' : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a'.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g'', o.owner ≠ .thread a'.worker.cta g'' t')
    (hfp : K22HeadFp env σ threads vals cfg clearCfg a t tx f0)
    (hfp' : K22HeadFp env σ threads vals cfg clearCfg a' t' tx' f0')
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i j : Nat} {R W R' W' : Set Addr}
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (h0 : seenOf (f.history.take i) a.threadAgent = 0)
    (h0' : seenOf (f.history.take j) a'.threadAgent = 0)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  have hacc : ∀ {A : Agent} {R W : Set Addr} {k : AccessKind} {m : Dist.Mode},
      (Occurrence.segment A R W).access p k m → (k.writes = Bool.true → p ∈ W) ∧ (p ∈ R ∨ p ∈ W) := by
    intro A R W k m hacc
    cases k <;> cases m <;> simp only [Occurrence.access] at hacc <;>
      simp [AccessKind.writes, hacc]
  obtain ⟨hW, hR⟩ := genK22C_run_seg0_fp env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0
    hhead σI hown hfp r hx h0
  obtain ⟨hW', hR'⟩ := genK22C_run_seg0_fp env σ threads (vals := vals) cfg clearCfg h he hr L hc hth' hA' hag'
    htxq' hf0' hhead' σI hown' hfp' r hy h0'
  rw [hviews] at hW'
  -- a local cell is accessible to one thread only
  obtain ⟨ext, hext, hacc'⟩ := run_appended_accessible r
  have hext' : ext = f.history := by simpa [Launch.initial] using hext.symm
  subst hext'
  have hloc : ∀ c u, p.space = .local c u → False := fun c u hp => by
    obtain ⟨g1, e1⟩ := accessibleAt_local hp
      (hacc' _ (List.mem_iff_getElem?.2 ⟨i, hx⟩) p k m hax)
    obtain ⟨g2, e2⟩ := accessibleAt_local hp
      (hacc' _ (List.mem_iff_getElem?.2 ⟨j, hy⟩) p k' m' hay)
    simp only [Occurrence.owner] at e1 e2
    rw [hA] at e1
    rw [hA'] at e2
    injection e1 with _ _ e1
    injection e2 with _ _ e2
    exact hne (e1.trans e2.symm)
  have hsh : ∀ {v : Expr.Region} {u : Nat}, v ∈ k22HeadViews a.worker →
      p ∈ Ops.fillShare v 0 256 4 u → ∀ r, p.space = .global r → False := fun hv hs r hg => by
    rw [(k22HeadViews_share hv hs).1] at hg
    cases hg
  rcases hwr with hk | hk
  · rcases hW p ((hacc hax).1 hk) with ⟨c, u, hl⟩ | ⟨v, hv, hs⟩
    · exact hloc c u hl
    rcases (hacc hay).2 with hp | hp
    · rcases hR' p hp with ⟨c, u, hl⟩ | ⟨r, hg⟩
      · exact hloc c u hl
      · exact hsh hv hs r hg
    · rcases hW' p hp with ⟨c, u, hl⟩ | ⟨v', hv', hs'⟩
      · exact hloc c u hl
      · exact hne (k22HeadViews_share_disjoint hsv hv hv' hs hs')
  · rcases hW' p ((hacc hay).1 hk) with ⟨c, u, hl⟩ | ⟨v', hv', hs'⟩
    · exact hloc c u hl
    rcases (hacc hax).2 with hp | hp
    · rcases hR p hp with ⟨c, u, hl⟩ | ⟨r, hg⟩
      · exact hloc c u hl
      · exact hsh hv' hs' r hg
    · rcases hW p hp with ⟨c, u, hl⟩ | ⟨v, hv, hs⟩
      · exact hloc c u hl
      · exact hne (k22HeadViews_share_disjoint hsv hv hv' hs hs')


/-! ## 39. `K22HeadFp` from the head's statements (round 21)

`genK22C_head_fpT` is the thread-precise form of writer 1's `genK22C_head_fp`. The scalar
statements of the head are in the read calculus with the invariant `RegionsIn k22HeadTNames
localCells` (`k22HeadTStmts_bounded`, the thread-precise `k22HeadStmts_bounded`), so they write and
read only thread-local cells. The two shared clears `DL:89` and `DL:120` write thread `t`'s share
of their view and read nothing (`genK22_sharedClear_contract`). `genK22C_headFp_of` derives
`K22HeadFp`. `k22View_shared_congr` shows a shared view does not depend on the thread id, which
gives `hviews` (`k22HeadViews_eq`), and `genK22C_run_seg0_noConflictT` is count 0 against count 0
without `K22HeadFp`, `hviews` or `hsv`. -/

/-- The scalar names the rank-CTA head `DL:78–120` stores or reads through an index: the head
names `k22HeadFpNames` without the shared counts buffer, whose two accesses (`DL:88`, `DL:89`) the
thread-precise bound handles by their contracts. -/
def k22HeadTNames : List Name :=
  [`expert_begin_idx, `expert_end_idx, `sm_begin, `rank_begin_idx, `rank_end_idx]

/-- The head's scalar statements are in the read calculus for `k22HeadTNames` (kernel `decide`). -/
theorem k22HeadTStmts_readsOk :
    ∀ s ∈ [SyncCut.declareThreads 256, dl90a, dl91, dl93a, dl93, dl111, dl112, dl113, dl114,
      dl115, dl116], segOk k22Allocs k22HeadTNames s = Bool.true ∧
        stmtReadsOk k22HeadTNames s = Bool.true := by
  decide +kernel

/-- The `DL:95` and `DL:118` guards read only through `k22HeadTNames`. -/
theorem k22HeadT_guards_readsOk :
    valReadsOk k22HeadTNames expertGuard = Bool.true ∧ valReadsOk k22HeadTNames rankGuard = Bool.true := by
  decide +kernel

/-- The thread-precise write set of thread `t`'s head: thread-local cells and `t`'s shares of the
two head views `k22HeadViews` (the write clause of `K22HeadFp`). -/
def k22ShareW (c : Worker) (t : Nat) : Set Addr :=
  {q | q ∈ localCells ∨ ∃ v ∈ k22HeadViews c, q ∈ Ops.fillShare v 0 256 4 t}

/-- A shared `T.clear` of a head view keeps the frame's names whenever it runs. -/
theorem k22_sharedClear_names (c : Worker) (a : Allocation) (ns : List Nat) (f : Expr.Frame)
    (hl : f.names.lookup a.name = some (.region (k22View c.storage c.cta c.tid a ns)))
    {sh ty : Value} (ha : a.form = .shared sh ty) {g : Expr.Frame}
    (hg : (stmtFx c (.invoke `T.clear [.pos (.ident a.name)])
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g) :
    g.names = f.names := by
  simp only [stmtFx, invokeFx, genK22_sharedClear_contract c a ns f hl ha, bind, Except.bind,
    applyContract, Ops.Contract.run] at hg
  split at hg
  · cases hg; rfl
  · cases hg

/-- UNSIGNED helper (round 21). **The thread-precise form of `k22HeadStmts_bounded`**: each
scalar statement of the head (`DL:78–93` and `DL:110–116` without the four buffer statements
`DL:88`, `DL:89`, `DL:119`, `DL:120`) writes and reads only thread-local cells and keeps
`RegionsIn k22HeadTNames localCells`. -/
theorem k22HeadTStmts_bounded (ctx : Worker) (hctx : ctx.allocs = k22Allocs) {W : Set Addr}
    (hW : localCells ⊆ W) :
    ∀ s ∈ [SyncCut.declareThreads 256, dl90a, dl91, dl93a, dl93, dl111, dl112, dl113, dl114,
      dl115, dl116], Fx.Bounded (RegionsIn k22HeadTNames localCells) W localCells
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) :=
  fun s hs => Fx.bounded_mono (stmtFx_boundedR le_rfl ctx k22Plan s
    (by rw [hctx]; exact (k22HeadTStmts_readsOk s hs).1) (k22HeadTStmts_readsOk s hs).2) hW

/-- UNSIGNED helper (round 21). **The head `DL:78–93`, thread-precise**: from a frame binding no
name of `k22HeadTNames` to a region outside the thread-local cells, the first eight statements
write only thread-local cells and thread `t`'s share of the counts view (`DL:89`, by
`genK22_sharedClear_contract`), read only thread-local cells, and keep the invariant. -/
theorem k22HeadT8_fp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (ctx : Worker)
    {g t tx : Nat} (hag : ctx.agent = .thread ctx.cta g t)
    (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts) (f : Expr.Frame)
    (hs0 : RegionsIn k22HeadTNames localCells f) :
    FxAt (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) f (k22ShareW ctx t)
        localCells ∧
    ∀ g1, (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g1 →
      RegionsIn k22HeadTNames localCells g1 := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  set rsh := k22View ctx.storage ctx.cta ctx.tid expShAlloc [256, 4]
  set W := k22ShareW ctx t
  have hW : localCells ⊆ W := fun _ h => .inl h
  have B : ∀ s, segOk ctx.allocs k22HeadTNames s = Bool.true →
      stmtReadsOk k22HeadTNames s = Bool.true →
      Fx.Bounded (RegionsIn k22HeadTNames localCells) W localCells (stmtFx ctx s lib) :=
    fun s h1 h2 => Fx.bounded_mono (stmtFx_boundedR le_rfl ctx k22Plan s h1 h2) hW
  have C := k22HeadTStmts_bounded ctx hctx hW
  have Btx : Fx.Bounded (RegionsIn k22HeadTNames localCells) W localCells
      (stmtFx ctx (.assign (.variable `tx) (.integer tx)) lib) :=
    B _ (by simp [segOk]) (by simp [stmtReadsOk, valReadsOk])
  have hrest : Fx.Bounded (RegionsIn k22HeadTNames localCells) W localCells
      (stmtsFx ctx [dl90a, dl91, dl93a, dl93] lib) :=
    Fx.bounded_stmts ctx lib _ fun s hs => C s (by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hs ⊢; tauto)
  have hfind : ctx.allocs.find? (·.name == `tokens_per_expert_per_thread) = some expShAlloc := by
    rw [hctx]; rfl
  have hfx : stmtFx ctx dl88 lib = allocFx ctx expShAlloc := by
    simp only [dl88_eq, stmtFx, hfind]
  -- the clear `DL:89` right after `DL:88`: thread `t`'s share, no reads, names kept
  have h89 : ∀ f3 : Expr.Frame, f3.names.lookup `tokens_per_expert_per_thread = some (.region rsh) →
      FxAt (stmtFx ctx dl89 lib) f3 W localCells ∧
        ∀ g, (stmtFx ctx dl89 lib).run f3 = .ok g → g.names = f3.names := by
    intro f3 hl
    have hc := genK22_sharedClear_contract ctx expShAlloc [256, 4] f3 hl (sh := .list [.ident `threads,
      .ident `experts_per_sm]) (ty := .string "int32") rfl
    refine ⟨⟨fun q hq => ?_, fun q hq => ?_⟩, fun g hg => ?_⟩
    · simp only [dl89_eq, stmtFx, invokeFx] at hq
      split at hq
      · rename_i k hk'
        have e := hk'.symm.trans hc
        cases e
        have hmem : q ∈ Ops.fillShare rsh 0 256 4 ((Ops.agentThread? ctx.agent).getD 0) := hq
        rw [hag] at hmem
        simp only [Ops.agentThread?, Option.getD_some] at hmem
        exact .inr ⟨rsh, by simp [k22HeadViews, rsh], hmem⟩
      · exact hq.elim
    · simp only [dl89_eq, stmtFx, invokeFx] at hq
      split at hq
      · rename_i k hk'
        rw [clear_contract_reads ctx k22Plan hk'] at hq
        exact hq.elim
      · exact hq.elim
    · rw [dl89_eq] at hg
      exact k22_sharedClear_names ctx expShAlloc [256, 4] f3 hl
        (sh := .list [.ident `threads, .ident `experts_per_sm]) (ty := .string "int32") rfl hg
  have hP89 : ∀ f3 g : Expr.Frame, g.names = f3.names → RegionsIn k22HeadTNames localCells f3 →
      RegionsIn k22HeadTNames localCells g :=
    fun f3 g hn hP n hm r hmem => hP n hm r (hn ▸ hmem)
  have hP3 : ∀ f2 : Expr.Frame, RegionsIn k22HeadTNames localCells f2 →
      RegionsIn k22HeadTNames localCells { f2 with
        names := (expShAlloc.name, .region rsh) :: f2.names, fixed := expShAlloc.name :: f2.fixed } := by
    intro f2 hP2 n hm r hmem
    rcases List.mem_cons.1 hmem with he | he
    · cases he
      simp [k22HeadTNames, expShAlloc] at hm
    · exact hP2 n hm r he
  rw [k22LowBody_take8]
  have main : ∀ f, RegionsIn k22HeadTNames localCells f →
      FxAt (stmtsFx ctx [SyncCut.declareThreads 256, .assign (.variable `tx) (.integer ↑tx), dl88, dl89,
        dl90a, dl91, dl93a, dl93] lib) f W localCells ∧
      ∀ g1, (stmtsFx ctx [SyncCut.declareThreads 256, .assign (.variable `tx) (.integer ↑tx), dl88,
        dl89, dl90a, dl91, dl93a, dl93] lib).run f = .ok g1 →
        RegionsIn k22HeadTNames localCells g1 := by
    intro f0 hP0
    obtain ⟨w0, r0, p0⟩ := C (SyncCut.declareThreads 256) (by simp) f0 hP0
    refine ⟨fxAt_cons ⟨w0, r0⟩ fun f1 hf1 => ?_, fun g1 hg1 => ?_⟩
    · obtain ⟨w1, r1, p1⟩ := Btx f1 (p0 f1 hf1)
      refine fxAt_cons ⟨w1, r1⟩ fun f2 hf2 => ?_
      refine fxAt_cons ⟨by rw [hfx]; exact fun _ h => h.elim, by rw [hfx]; exact fun _ h => h.elim⟩
        fun f3 hf3 => ?_
      rw [hfx] at hf3
      change allocate ctx.storage ctx.cta f2 expShAlloc ctx.tid ctx.consts = .ok f3 at hf3
      rw [allocate_expSh_ok _ _ _ _ _ hk] at hf3
      cases hf3
      obtain ⟨hfa, hna⟩ := h89 ⟨f2.memory, (expShAlloc.name, .region rsh) :: f2.names, expShAlloc.name :: f2.fixed, f2.floats⟩
        (by simp [List.lookup, expShAlloc, rsh])
      refine fxAt_cons hfa fun f4 hf4 => ?_
      have h4 := hrest f4 (hP89 _ _ (hna f4 hf4) (hP3 f2 (p1 f2 hf2)))
      exact ⟨h4.1, h4.2.1⟩
    · obtain ⟨f1, hf1, q1⟩ := Expr.bind_ok hg1
      obtain ⟨f2, hf2, q2⟩ := Expr.bind_ok q1
      obtain ⟨f3, hf3, q3⟩ := Expr.bind_ok q2
      obtain ⟨f4, hf4, q4⟩ := Expr.bind_ok q3
      have hP2 := (Btx f1 (p0 f1 hf1)).2.2 f2 hf2
      rw [hfx] at hf3
      change allocate ctx.storage ctx.cta f2 expShAlloc ctx.tid ctx.consts = .ok f3 at hf3
      rw [allocate_expSh_ok _ _ _ _ _ hk] at hf3
      cases hf3
      obtain ⟨-, hna⟩ := h89 ⟨f2.memory, (expShAlloc.name, .region rsh) :: f2.names, expShAlloc.name :: f2.fixed, f2.floats⟩
        (by simp [List.lookup, expShAlloc, rsh])
      exact (hrest f4 (hP89 _ _ (hna f4 hf4) (hP3 f2 hP2))).2.2 g1 q4
  exact main f hs0

/-- UNSIGNED helper (round 21). **`DL:119–120` in the walk, thread-precise**: the allocation
reads and writes nothing, and the clear writes thread `t`'s share of the rank view
(`genK22_sharedClear_contract`) and reads nothing; then the continuation's footprint. -/
theorem k22RankArm2_walkAtT (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts) {g t : Nat}
    (hag : ctx.agent = .thread ctx.cta g t) (after : List Statement) (K : Walk)
    (hK : ∀ g, WalkAt K g (k22ShareW ctx t) localCells) (f : Expr.Frame) :
    WalkAt (Nested.walkL ctx [] chk [dl119, dl120Stmt] after K
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) f
      (k22ShareW ctx t) localCells := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hfind : ctx.allocs.find? (·.name == `tokens_per_rank_per_thread) = some rankShAlloc := by
    rw [hctx]; rfl
  have hfx : stmtFx ctx dl119 lib = allocFx ctx rankShAlloc := by
    simp only [dl119, stmtFx, hfind]
  simp only [Nested.walkL]
  rw [walkS_plain ctx [] chk lib (s := dl119) (by decide +kernel),
    walkS_plain ctx [] chk lib (s := dl120Stmt) (by decide +kernel)]
  refine walkAt_seq (by rw [hfx]; exact fun _ h => h.elim) (by rw [hfx]; exact fun _ h => h.elim)
    fun f1 hf1 => ?_
  rw [hfx] at hf1
  change allocate ctx.storage ctx.cta f rankShAlloc ctx.tid ctx.consts = .ok f1 at hf1
  rw [allocate_rankSh_ok _ _ _ _ _ hk] at hf1
  cases hf1
  have hl : (({ f with
      names := (rankShAlloc.name, .region (k22View ctx.storage ctx.cta ctx.tid rankShAlloc [256, 8])) ::
        f.names,
      fixed := rankShAlloc.name :: f.fixed } : Expr.Frame).names.lookup rankShAlloc.name) =
      some (.region (k22View ctx.storage ctx.cta ctx.tid rankShAlloc [256, 8])) := by
    simp [List.lookup, rankShAlloc]
  have hc := genK22_sharedClear_contract ctx rankShAlloc [256, 8] _ hl
    (sh := .list [.ident `threads, .ident `ranks_per_sm]) (ty := .string "int32") rfl
  refine walkAt_seq (fun q hq => ?_) (fun q hq => ?_) fun g _ => hK g
  · simp only [dl120Stmt, stmtFx, invokeFx] at hq
    rw [show (`tokens_per_rank_per_thread : Name) = rankShAlloc.name from rfl, hc] at hq
    have hmem : q ∈ Ops.fillShare (k22View ctx.storage ctx.cta ctx.tid rankShAlloc [256, 8]) 0 256 4
        ((Ops.agentThread? ctx.agent).getD 0) := hq
    rw [hag] at hmem
    simp only [Ops.agentThread?, Option.getD_some] at hmem
    exact .inr ⟨_, by simp [k22HeadViews], hmem⟩
  · simp only [dl120Stmt, stmtFx, invokeFx] at hq
    split at hq
    · rename_i k hk'
      rw [clear_contract_reads ctx k22Plan hk'] at hq
      exact hq.elim
    · exact hq.elim

/-- The walk of a site-free list that runs has the list's footprint at `f` and the continuation's
at the list's end frame (`walkL_plain_fp`). -/
theorem walkAt_plainRun (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    {ss after : List Statement} {K : Walk} {f g : Expr.Frame} {W R : Set Addr}
    (hn : Macro.anyNestedList (Cursor.site sig) ss = Bool.false)
    (hrun : (stmtsFx ctx ss lib).run f = .ok g) (hfx : FxAt (stmtsFx ctx ss lib) f W R)
    (hK : WalkAt K g W R) : WalkAt (Nested.walkL ctx sig chk ss after K lib) f W R := by
  obtain ⟨e1, e2⟩ := walkL_plain_fp ctx sig chk lib ss after K f g hn hrun
  rw [WalkAt, e1, e2]
  exact ⟨Set.union_subset hfx.1 hK.1, Set.union_subset hfx.2 hK.2⟩

/-- UNSIGNED helper (round 21). **The head segment's thread-precise footprint** (the rank-CTA
path of `genK22C_head_fp`): under the head-run premises (`DL:95` guard false, `DL:118` guard true),
from a start frame binding no name of `k22HeadTNames` to a non-local region, the start cursor's
segment writes only thread-local cells and thread `t`'s shares of the two head views, and reads
only thread-local cells. -/
theorem genK22C_head_fpT (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {g t tx : Nat}
    (hag : ctx.agent = .thread ctx.cta g t)
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts) (σ : DistState) {g1 g2 : Expr.Frame}
    (hs0 : RegionsIn k22HeadTNames localCells (p.frame σ))
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx ctx (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true)) :
    ((Nested.program ctx layout (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).segment
        (.ok p)).writes σ ⊆ k22ShareW ctx t ∧
      ((Nested.program ctx layout (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).segment
        (.ok p)).reads σ ⊆ localCells := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  obtain ⟨hs, ha, -, hn2, -, hb95, hb118, hs95, hs118, -⟩ := genK22C_body_split cfg clearCfg h he hr
  have hd := drop_of_take_append hs
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  have hw : Nested.walk ctx layout p lib =
      .seq (LocalWord.writeback ctx p.pending)
        (Nested.walkL ctx p.signals (Nested.check ctx layout p) p.todo []
          (.leaf (Nested.check ctx layout p []) []) lib) := by
    unfold Nested.walk
    rw [if_pos hnest]
  have hW : localCells ⊆ k22ShareW ctx t := fun _ h => .inl h
  obtain ⟨h8, hP1'⟩ := k22HeadT8_fp cfg clearCfg ctx (tx := tx) hag hctx hk (p.frame σ) hs0
  have hP1 := hP1' g1 h1
  have hbd : ∀ s ∈ ((genBodyC cfg clearCfg).drop 9).take 6,
      Fx.Bounded (RegionsIn k22HeadTNames localCells) (k22ShareW ctx t) localCells
        (stmtFx ctx s lib) := by
    rw [k22RankHead_eq]
    intro s hs
    exact k22HeadTStmts_bounded ctx hctx hW s (by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hs ⊢; tauto)
  show WalkAt (Nested.walk ctx layout p lib) (p.frame σ) (k22ShareW ctx t) localCells
  rw [hw, hpend, hsig, htodo]
  refine walkAt_seq (by simp [LocalWord.writeback, Fx.ok]) (by simp [LocalWord.writeback, Fx.ok])
    fun f hf => ?_
  have hf' : f = p.frame σ := by
    simp only [LocalWord.writeback, Fx.ok, Except.ok.injEq] at hf
    exact hf.symm
  subst hf'
  rw [k22LowBody_split cfg clearCfg tx, walkL_append, hd]
  refine walkAt_plainRun ctx [] _ lib (k22LowBody_head_free cfg clearCfg tx) h1 h8 ?_
  rw [Nested.walkL]
  refine walkAt_branch ctx [] _ lib hs95 hb95
    (valReads_sub hP1 expertGuard k22HeadT_guards_readsOk.1) fun b hb' => ?_
  rw [hg1] at hb'
  cases hb'
  show WalkAt (Nested.walkL ctx [] _ [] _ _ lib) g1 _ _
  rw [Nested.walkL, walkL_append]
  refine walkAt_plain ctx [] _ lib _ _ _ _ hn2 hbd hP1 fun g hg hP2 => ?_
  rw [h2] at hg
  cases hg
  rw [Nested.walkL]
  refine walkAt_branch ctx [] _ lib hs118 hb118
    (valReads_sub hP2 rankGuard k22HeadT_guards_readsOk.2) fun b hb' => ?_
  rw [hg2] at hb'
  cases hb'
  show WalkAt (Nested.walkL ctx [] _ (armOf (dl118C cfg clearCfg)) _ _ lib) g2 _ _
  rw [ha, walkL_append, k22RankArm_take2 cfg clearCfg h]
  exact k22RankArm2_walkAtT ctx _ hctx hk hag _ _
    (fun g => walkAt_barrier ctx _ lib _ _ _ g _ _) g2

/-- UNSIGNED (round 21). **`K22HeadFp` derived**: for a launch thread with the lowering's records
and captures, whose bound start frame binds none of `k22HeadTNames` (`hfree0`) and whose head
runs at every memory (`hhead`, as in `genK22C_run_seg0_fp`), the head's thread footprint holds. -/
theorem genK22C_headFp_of (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    {g t tx : Nat} {f0 : Expr.Frame} (hag : a.worker.agent = .thread a.worker.cta g t)
    (hctx : a.worker.allocs = k22Allocs) (hk : K22Consts a.worker.consts)
    (hfree0 : ∀ m ∈ k22HeadTNames, f0.names.lookup m = none)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3) :
    K22HeadFp env σ threads vals cfg clearCfg a t tx f0 := by
  intro τ
  obtain ⟨g1, g2, g3, h1, hg1, h2, hg2, -⟩ := hhead τ
  have hseg := (genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg) (clearCfg := clearCfg)
    hth (p := k22P0 cfg clearCfg f0 tx) (.inl (k22LowBody_noLoopHide cfg clearCfg tx))).1
  have hs0 : RegionsIn k22HeadTNames localCells ((k22P0 cfg clearCfg f0 tx).frame τ) :=
    fun n hn r hmem => absurd (hfree0 n hn) (lookup_ne_none_of_mem hmem)
  obtain ⟨hw, hrd⟩ := genK22C_head_fpT cfg clearCfg h he hr a.worker a.signalRegion
    (k22P0 cfg clearCfg f0 tx) hag rfl rfl rfl hctx hk τ hs0 h1 hg1 h2 hg2
  rw [hseg]
  exact ⟨fun q hq => hw hq, fun q hq => .inl (hrd hq)⟩

/-- UNSIGNED helper (round 21). **A shared view does not depend on the thread id**: for a shared
allocation, `k22View` is the same for any two thread ids and any two storage maps agreeing on its
name. -/
theorem k22View_shared_congr {s s' : Name → String} {cta : Cta} {tid tid' : Option Nat}
    {a : Allocation} {ns : List Nat} {sh ty : Value} (ha : a.form = .shared sh ty)
    (hs : s a.name = s' a.name) : k22View s cta tid a ns = k22View s' cta tid' a ns := by
  simp [k22View, Allocation.addr, ha, AllocForm.space, hs]

/-- UNSIGNED helper (round 21). **`hviews`**: two workers of one CTA whose storage maps agree on
the two shared buffers have the same head views, whatever their thread ids. -/
theorem k22HeadViews_eq {c c' : Worker} (hcta : c'.cta = c.cta)
    (hE : c'.storage expShAlloc.name = c.storage expShAlloc.name)
    (hR : c'.storage rankShAlloc.name = c.storage rankShAlloc.name) :
    k22HeadViews c' = k22HeadViews c := by
  simp only [k22HeadViews, hcta]
  rw [k22View_shared_congr (sh := .list [.ident `threads, .ident `experts_per_sm])
      (ty := .string "int32") rfl hE,
    k22View_shared_congr (sh := .list [.ident `threads, .ident `ranks_per_sm])
      (ty := .string "int32") rfl hR]


/-- UNSIGNED (round 21). **Count 0 against count 0, without `K22HeadFp`.** On every run of the
generated launch from its initial configuration, count-0 segment occurrences of two threads
`t ≠ t'` of one CTA (`hcta`) with the default storage names of the two shared buffers never
access one cell with one of them writing it. `K22HeadFp` comes from `genK22C_headFp_of`, `hviews`
from `k22HeadViews_eq` and `hsv` from the storage names; the remaining premises are the start-frame
name premises `hfree0`/`hfree0'`, the records and captures, and those of `genK22C_run_seg0_fp`.
`genK22C_run_seg0_noConflict` stays. -/
theorem genK22C_run_seg0_noConflictT (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) (σI : DistState)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {g t tx g' t' tx' : Nat} {f0 f0' : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hA' : a'.threadAgent = .thread a'.worker.cta g' t')
    (hag' : a'.worker.agent = .thread a'.worker.cta g' t') (hne : t ≠ t')
    (hcta : a'.worker.cta = a.worker.cta)
    (hstE : a.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hstR : a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hstE' : a'.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hstR' : a'.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hctx : a.worker.allocs = k22Allocs) (hk : K22Consts a.worker.consts)
    (hctx' : a'.worker.allocs = k22Allocs) (hk' : K22Consts a'.worker.consts)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (htxq' : evalQueryNat a' `T.get_thread_binding none = .ok tx')
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hf0' : a'.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0')
    (hfree0 : ∀ m ∈ k22HeadTNames, f0.names.lookup m = none)
    (hfree0' : ∀ m ∈ k22HeadTNames, f0'.names.lookup m = none)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (hhead' : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a'.worker tx' ((k22P0 cfg clearCfg f0' tx').frame σ') g1 g2 g3)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hown' : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a'.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g'', o.owner ≠ .thread a'.worker.cta g'' t')
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i j : Nat} {R W R' W' : Set Addr}
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (h0 : seenOf (f.history.take i) a.threadAgent = 0)
    (h0' : seenOf (f.history.take j) a'.threadAgent = 0)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False :=
  genK22C_run_seg0_noConflict env σ threads (vals := vals) cfg clearCfg h he hr L hc σI hth hth' hA hag hA' hag' hne
    (k22HeadViews_eq hcta (by rw [show expShAlloc.name = `tokens_per_expert_per_thread from rfl, hstE, hstE'])
      (by rw [show rankShAlloc.name = `tokens_per_rank_per_thread from rfl, hstR, hstR']))
    (by rw [show expShAlloc.name = `tokens_per_expert_per_thread from rfl,
      show rankShAlloc.name = `tokens_per_rank_per_thread from rfl, hstE, hstR]; decide)
    htxq htxq' hf0 hf0' hhead hhead' hown hown'
    (genK22C_headFp_of env σ threads (vals := vals) cfg clearCfg h he hr hth hag hctx hk hfree0 hhead)
    (genK22C_headFp_of env σ threads (vals := vals) cfg clearCfg h he hr hth' hag' hctx' hk' hfree0' hhead')
    r hx hy h0 h0' hax hay hwr


/-! ## 40. Same-count pairs of one rank CTA over a whole run (round 21)

`genK22C_run_rankCta_noConflict` composes the same-count pair statements for two threads
`tx ≠ tx'` of rank CTA `bx`: count 0 (`genK22C_run_seg0_noConflictT`), counts 1 and 3 (empty
segments, `genK22C_run_seg1_noAccess`, `genK22C_run_seg3_noAccess`), count 2
(`genK22C_run_seg2_noConflict_init`) and count 4 (`genK22C_run_seg4_noConflictW`). `hown` for each
thread comes from `LocalStep` and `K22SimRel` (`genK22C_hown_sim`), and the head runs from the
bundle (`k22Count2Prem_hhead`). -/

/-- UNSIGNED (round 21). **No same-count conflict in a rank CTA's run.** On every run of the
generated launch from its initial configuration, segment occurrences of two threads `tx ≠ tx'` of
rank CTA `bx`, issued after the same number `c ≤ 4` of their events, never access one cell with
one of them writing it. The named premises are `LocalStep` and `K22SimRel` at the initial
configuration (`hloc`, `hR`), the CTA's roster facts (`hm`, `hthr`), each thread's bundle
`K22Count2Prem`, the default storage name of the counts buffer (`hstX`), the start-frame premise
`hfree0` of count 0, and the count-4 premises of `genK22C_run_seg4_noConflictW` (`hb31`, `hc8`,
`hcN`, `ha`, `hsum`, `hout`). Not covered: pairs at different counts (ordered by `HB`,
`genK22C_run_rounds_noRace_seen`) and segments after count 4. -/
theorem genK22C_run_rankCta_noConflict (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (h256 : L.threads = 256) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs f)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {tx tx' g g' : Nat} {f0 f0' : Expr.Frame}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hne : tx ≠ tx') (hwt : a.worker.thread = some (g, tx)) (hwt' : a'.worker.thread = some (g', tx'))
    {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0) (P' : K22Count2Prem σ cfg vals L rank bx a' tx' f0')
    (hstX : a.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hstX' : a'.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hfree0 : ∀ m ∈ k22HeadTNames, f0.names.lookup m = none)
    (hfree0' : ∀ m ∈ k22HeadTNames, f0'.names.lookup m = none)
    (ha : AllocsScoped a.worker) (ha' : AllocsScoped a'.worker)
    (hsum : a.worker.storage `rank_begin_idx ≠ a.worker.storage `sum)
    (hsum' : a'.worker.storage `rank_begin_idx ≠ a'.worker.storage `sum)
    (hout : ∃ r, f0.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    (hout' : ∃ r, f0'.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    {i j c : Nat} {R W R' W' : Set Addr} (hc4 : c ≤ 4)
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (hi : seenOf (f.history.take i) a.threadAgent = c)
    (hj : seenOf (f.history.take j) a'.threadAgent = c)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  have hA : a.threadAgent = .thread a.worker.cta (tx / 32) tx := by rw [hagt, P.hcta]
  have hA' : a'.threadAgent = .thread a'.worker.cta (tx' / 32) tx' := by rw [hagt', P'.hcta]
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by rw [hwag, P.hcta]
  have hag' : a'.worker.agent = .thread a'.worker.cta (tx' / 32) tx' := by rw [hwag', P'.hcta]
  have hown := genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR (A := a.threadAgent)
    (c := a.worker.cta) (t := tx) hA
  have hown' := genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR
    (A := a'.threadAgent) (c := a'.worker.cta) (t := tx') hA'
  have hh := k22Count2Prem_hhead h hag P
  have hh' := k22Count2Prem_hhead h hag' P'
  interval_cases c
  · exact genK22C_run_seg0_noConflictT env σ threads (vals := vals) cfg clearCfg h he hr L P.hc σ hth hth' hA hag
      hA' hag' hne (P'.hcta.trans P.hcta.symm) hstX P.hstR hstX' P'.hstR P.hctx P.hk P'.hctx P'.hk
      P.htxq P'.htxq P.hf0 P'.hf0 hfree0 hfree0' hh hh' hown hown' r hx hy hi hj hax hay hwr
  · exact genK22C_run_seg1_noAccess env σ threads (vals := vals) cfg clearCfg h he hr L P.hc hth hA hag P.htxq P.hf0
      hh σ hown r hx hi hax
  · exact genK22C_run_seg2_noConflict_init env σ threads (vals := vals) cfg clearCfg h he hr L rank h256 initH hloc
      hR r hth hth' hagt hagt' hwag hwag' hne hwt hwt' hm hthr P P' hx hy hi hj hax hay hwr
  · exact genK22C_run_seg3_noAccess env σ threads (vals := vals) cfg clearCfg h he hr L P.hc hth hA hag P.htxq P.hf0
      P.hctx hh σ hown r hx hi hax
  · exact genK22C_run_seg4_noConflictW env σ threads (vals := vals) cfg clearCfg h he hr L rank bx hb31 hc8 hcN h256
      σ hth hth' hA hag hA' hag' hne P P' ha ha' hsum hsum' hout hout' hown hown' r hx hy hi hj hax
      hay hwr


/-! ## 41. The rank post-barrier `LocalStep` (round 22, coordinator decision tier A)

Writer 1's `hloc` inventory (round 42) names one missing step: a rank-CTA thread after the DL-85
rank barrier (`CurSim.afterBarrier` or `CurSim.afterExpBarrier` at count 4), whose hand thread is at
`afterWaitPC`, that is `rankRedLoad 0 0` when `tx < L.rankCount bx` and `.done` otherwise. The hand
side is the reduction `DL:147–152` over the shared counts and the store of `num_tokens_per_rank`
(`k22RankRedEvents`, `k22Launch_rankRedRun`, ports of writer 1's expert-side `k22RedEvents` and
`k22Launch_redRun`). `genK22C_rankPost_localStep` is the rank counterpart of writer 1's
`genK22C_expPost_localStep`, in the same form: the generated thread runs the rest of its body as one
segment and finishes, the hand thread runs `k22RankRedBlock` and finishes, and both cursors are
gone. Its named premises are `hnest` (the cursor's statements hide no site in a loop, or its code
has no site: `K22Seen` has no post-barrier pin on a rank CTA), `hfin` and `hocc`. The forward
inclusions of `hocc` for the reduction are `genK22C_rankRed_reads` and `genK22C_rankRed_writes_cell`
(§34); the converse inclusions are not proved. -/

noncomputable def k22RankRedEvents (L : LayoutParams) (rank : Rank) (bx tx i acc : Nat) :
    List Emission :=
  (List.range' i (L.threads - i)).map (fun r => (⟨Layout.layoutThread rank bx tx,
      .access .load (Layout.shRankAddr rank bx r tx) .plain, .noValue⟩ : Emission)) ++
    [⟨Layout.layoutThread rank bx tx,
      .access .store (Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx)) .plain,
      .store (.of .nat acc)⟩]

/-- UNSIGNED helper (round 22, port of writer 1's `k22Launch_redRun`). **The hand rank reduction as
a `Run`.** From a reachable configuration with no pending transfer whose hand thread `(bx, tx)` is
ready at `rankRedLoad i acc` (`i` a row), the thread alone runs its loads of the shared rank counts
from row `i` on, its store `DL:152` and its end: the hand history gains exactly
`k22RankRedEvents … i acc'` for the accumulator `acc'` the loads produce, and the thread has no
cursor left. -/
theorem k22Launch_rankRedRun (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {bx tx : Nat} (hbx : bx < L.numSMs) (htx : tx < L.threads) :
    ∀ (n i acc : Nat) {cs : Schedule} {u : Config K22PC}, L.threads - i = n → i < L.threads →
      Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u →
      u.pending = [] → u.pc (Layout.layoutThread rank bx tx) = some (.ready (.rankRedLoad i acc)) →
      ∃ cs' u' acc', Run (Layout.k22Launch L rank cfg) u cs' u' ∧
        (∀ x ∈ cs', x = .agent (Layout.layoutThread rank bx tx)) ∧
        handEvents u'.history = handEvents u.history ++
          (k22RankRedEvents L rank bx tx i acc').map (Occurrence.issued (Layout.layoutThread rank bx tx)) ∧
        u'.pc = Function.update u.pc (Layout.layoutThread rank bx tx) none ∧ u'.pending = []
  | 0, i, _, _, _, hn, hi, _, _, _ => absurd hn (by omega)
  | n + 1, i, acc, cs, u, hn, hi, hRun, hp, hpc => by
    set A := Layout.layoutThread rank bx tx
    have h1 := k22Launch_segStep L rank cfg hbx htx hpc
    have hRun1 := run_append' hRun (.cons h1 (.nil _))
    obtain ⟨u2, h2, hh2, ⟨vs, hpc2⟩, hp2⟩ := k22Launch_loadFire L rank cfg initH hRun1 hp
      (a := A) (q := Layout.shRankAddr rank bx i tx)
      (k := fun vs => if i + 1 < L.threads then .rankRedLoad (i + 1) (acc + Layout.readNatOpt vs)
        else .rankGlobalStore (acc + Layout.readNatOpt vs))
      (by simp [Next.cursor, A, Layout.k22Next])
    have hRun2 := run_append' hRun1 (.cons h2 (.nil _))
    by_cases hlt : i + 1 < L.threads
    · obtain ⟨cs', u', acc', hr', hcs', hev', hpc', hp'⟩ := k22Launch_rankRedRun L rank cfg initH hbx htx
        n (i + 1) (acc + Layout.readNatOpt vs) (by omega) hlt hRun2 hp2
        (by rw [hpc2]; simp [A, hlt])
      refine ⟨.agent A :: .agent A :: cs', u', acc', .cons h1 (.cons h2 hr'), ?_, ?_, ?_, hp'⟩
      · intro x hx
        simp only [List.mem_cons] at hx
        rcases hx with rfl | rfl | hx
        · rfl
        · rfl
        · exact hcs' x hx
      · rw [hev', hh2]
        have hr : List.range' i (L.threads - i) = i :: List.range' (i + 1) (L.threads - (i + 1)) := by
          rw [show L.threads - i = (L.threads - (i + 1)) + 1 by omega, List.range'_succ]
        simp [handEvents, List.filter_append, occIsSeg, k22RankRedEvents, hr, A]
      · rw [hpc', hpc2]
        simp [Function.update_idem, A]
    · have hi1 : L.threads - i = 1 := by omega
      set acc' := acc + Layout.readNatOpt vs
      have h3 := k22Launch_segStep L rank cfg (u := u2) hbx htx (pc := .rankGlobalStore acc')
        (by rw [hpc2]; simp [A, hlt, acc'])
      have hRun3 := run_append' hRun2 (.cons h3 (.nil _))
      obtain ⟨u4, h4, hh4, hpc4, hp4⟩ := k22Launch_storeFire L rank cfg initH hRun3 hp2 (a := A)
        (q := Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx)) (v := .of .nat acc')
        (k := fun _ => .done) (by simp [Next.cursor, A, Layout.k22Next])
      have h5 := k22Launch_segStep L rank cfg (u := u4) hbx htx (pc := .done)
        (by rw [hpc4]; simp [A])
      refine ⟨[.agent A, .agent A, .agent A, .agent A, .agent A], _, acc',
        .cons h1 (.cons h2 (.cons h3 (.cons h4 (.cons h5 (.nil _))))), ?_, ?_, ?_, hp4⟩
      · intro x hx
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl | rfl | rfl <;> rfl
      · rw [hh4, hh2]
        simp [handEvents, List.filter_append, occIsSeg, k22RankRedEvents, hi1, A]
      · simp only [hpc4, hpc2, Next.cursor, Layout.k22Next]
        simp [A]

/-- UNSIGNED (round 22). The hand block after the DL-85 rank barrier of thread `(bx, tx)` of a rank
CTA: the rank reduction events for the accumulator `acc` when `tx` has a rank, and nothing
otherwise. -/
noncomputable def k22RankRedBlock (L : LayoutParams) (rank : Rank) (bx tx acc : Nat) :
    List Occurrence :=
  if tx < L.rankCount bx then
    (k22RankRedEvents L rank bx tx 0 acc).map (Occurrence.issued (Layout.layoutThread rank bx tx))
  else []

/-- UNSIGNED (round 22, coordinator decision tier A). **`LocalStep` after the DL-85 rank barrier.**
A launch thread of rank CTA `bx` at a ready cursor `p` whose hand thread is at `afterWaitPC` runs
the rest of its statements (the `DL:147–152` reduction and the `num_tokens_per_rank` store) as one
segment and finishes (`hfin`); the hand thread alone runs its rank reduction block
`k22RankRedBlock` and finishes (`k22Launch_rankRedRun`, or the `.done` step when `tx` has no rank);
the occurrence is a `K22Occ` of that block (`hocc`, for every count and accumulator, at the rank
phase `k22J L bx = 1`), and both threads have no cursor left. It covers both `CurSim.afterBarrier`
and `CurSim.afterExpBarrier`, which have the same cursors. Named premises: `hnest`, `hfin` and
`hocc`. -/
theorem genK22C_rankPost_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {p : Cursor} (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs) (htx : tx < L.threads)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)))
    (hnest : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false)
    (hfin : (Nested.program a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
        (.ok p) s.mem = .finish)
    (hocc : ∀ seen acc, OccSim (k22φ L) (k22Extra L rank) (k22Cleared L rank)
      (Layout.layoutCta rank bx) 1 1 seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
        (((Nested.program a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
            (.ok p)).reads s.mem)
        (((Nested.program a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
            (.ok p)).writes s.mem))
      (k22RankRedBlock L rank bx tx acc))
    (hstep : step (genLaunchC env σ threads vals cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have hk1 : k22J L bx = 1 := by simp [k22J, Nat.not_lt.2 hsm]
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (cfg := cfg)
    (clearCfg := clearCfg) (vals := vals) hth (p := p) hnest
  rw [hagt] at hseg hnx
  obtain ⟨cs0, hRun0⟩ := hR.handRun
  have hH : ∃ csH uH acc, Run (Layout.k22Launch L rank {}) u csH uH ∧
      (∀ x ∈ csH, x = .agent (Layout.layoutThread rank bx tx)) ∧
      handEvents uH.history = handEvents u.history ++ k22RankRedBlock L rank bx tx acc ∧
      uH.pc (.thread (Layout.layoutCta rank bx) 0 tx) = none ∧ uH.pending = [] := by
    by_cases he : tx < L.rankCount bx
    · have hh : u.pc (Layout.layoutThread rank bx tx) = some (.ready (.rankRedLoad 0 0)) := by
        rw [show Layout.layoutThread rank bx tx = .thread (Layout.layoutCta rank bx) 0 tx from rfl,
          hhand, afterWaitPC, if_neg (Nat.not_lt.2 hsm), if_pos he]
      obtain ⟨cs', u', acc', hr', hcs', hev', hpc', hp'⟩ := k22Launch_rankRedRun L rank {} initH hb htx
        L.threads 0 0 (by omega) (by omega) hRun0 hR.pendU hh
      refine ⟨cs', u', acc', hr', hcs', by rw [hev', k22RankRedBlock, if_pos he], ?_, hp'⟩
      rw [hpc']
      exact Function.update_self ..
    · have hh : u.pc (Layout.layoutThread rank bx tx) = some (.ready .done) := by
        rw [show Layout.layoutThread rank bx tx = .thread (Layout.layoutCta rank bx) 0 tx from rfl,
          hhand, afterWaitPC, if_neg (Nat.not_lt.2 hsm), if_neg he]
      have h5 := k22Launch_segStep L rank {} hb htx hh
      refine ⟨[.agent (Layout.layoutThread rank bx tx)], _, 0, .cons h5 (.nil _),
        (fun x hx => List.mem_singleton.1 hx), ?_, ?_, hR.pendU⟩
      · simp [handEvents, List.filter_append, occIsSeg, k22RankRedBlock, he]
      · simp [Function.update_self, Next.cursor, Layout.k22Next, Layout.layoutThread]
  obtain ⟨csH, uH, acc, hrH, hcsH, hevH, hpcH, hpH⟩ := hH
  cases hstep with
  | fire atPC => rw [hpc] at atPC; cases atPC
  | segment atPC code _ _ _ =>
    rw [hpc] at atPC
    cases atPC
    subst code
    refine ⟨csH, uH, _, [k22RankRedBlock L rank bx tx acc], hrH,
      (fun x hx => by rw [hcsH x hx]; rfl), rfl, by simp [Occurrence.program?], ?_, ?_, ?_,
      hR.pendG, hpH⟩
    · rw [hevH, List.flatten_singleton]
    · refine ⟨?_, trivial⟩
      rw [hseg]
      refine ⟨bx, tx / 32, tx, rfl, ?_⟩
      rw [hk1]
      exact hocc _ acc
    · refine Or.inl ⟨?_, hpcH⟩
      simp only [Function.update_self, hnx, hfin, Next.cursor]

/-! ## 42. `hfree0` and `hstX` on a launch (round 22)

`k22Dyn_witness_hfree0`: on writer 1's witness arguments with the four tensors (`k22WArgsTen bx`,
expert CTA 1 and rank CTA 8, launch values `k22WVals`), the dynamic start frame binds no name of
`k22HeadTNames` (`hfree0`), for every configuration and every memory.

`hstX` as stated (`storage n = "…"` with a string literal) is not provable on any launch:
`ScaleArgs.worker` keeps the default storage map `fun n => n.toString` (`k22_storage_default`), and
the kernel cannot evaluate `Name.toString` on a literal, since `Name.escapePart` calls a `partial`
function (see `VeriTile.TileLang.DSL.RegionName`). The same holds for the literal storage premises
`hstR` (a field of `K22Count2Prem`) and writer 1's `hstE`/`hstR`. What the proofs use is that two
workers' storage maps agree, and that the two shared buffers have different storage names; both
hold on every launch. `genK22C_run_seg0_noConflictD` and `genK22C_run_rankCta_noConflictD` are the
round-21 theorems without the literal storage premises of their own (`hstE`, `hstR` and their
primed copies; `hstX` and `hstX'`). `genK22C_run_rankCta_noConflictD` still takes `K22Count2Prem`,
whose field `hstR` is a literal storage premise. -/

/-- UNSIGNED (round 22). **The default storage map**: `ScaleArgs.worker` names every allocation by
`Name.toString`. -/
theorem k22_storage_default (a : ScaleArgs) (n : Name) : a.worker.storage n = n.toString := rfl

/-- UNSIGNED (round 22). **`hfree0` on the witness launch with the four tensors.** For the expert
CTA `1` and the rank CTA `8` of writer 1's witness grid, every configuration and every memory `v`:
the dynamic start frame of `k22WArgsTen bx` with the launch values `k22WVals` exists and binds no
name of `k22HeadTNames`. -/
theorem k22Dyn_witness_hfree0 {bx : Nat} (hbx : bx = 1 ∨ bx = 8) (cfg : K22BarrierCfg)
    (v : Addr → VeriTile.Triton.MemCell) :
    ∃ g0, (k22WArgsTen bx).toExecFrameDyn ((genProgram cfg).launchDims k22WVals) (k22WMemV v)
        none = .ok g0 ∧ ∀ m ∈ k22HeadTNames, g0.names.lookup m = none := by
  rw [k22WDims_eq]
  rcases hbx with rfl | rfl <;>
  exact ⟨_, rfl, fun m hm => by
    simp only [k22HeadTNames, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl | rfl | rfl | rfl <;> rfl⟩

/-- UNSIGNED (round 22). **`genK22C_run_seg0_noConflictT` without the literal storage premises.** The
two workers' storage maps are the default (`k22_storage_default`), so their head views agree, and
the two shared buffers' storage names differ (`atomicName_toString_ne`). -/
theorem genK22C_run_seg0_noConflictD (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) (σI : DistState)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {g t tx g' t' tx' : Nat} {f0 f0' : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hA' : a'.threadAgent = .thread a'.worker.cta g' t')
    (hag' : a'.worker.agent = .thread a'.worker.cta g' t') (hne : t ≠ t')
    (hcta : a'.worker.cta = a.worker.cta)
    (hctx : a.worker.allocs = k22Allocs) (hk : K22Consts a.worker.consts)
    (hctx' : a'.worker.allocs = k22Allocs) (hk' : K22Consts a'.worker.consts)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (htxq' : evalQueryNat a' `T.get_thread_binding none = .ok tx')
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hf0' : a'.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0')
    (hfree0 : ∀ m ∈ k22HeadTNames, f0.names.lookup m = none)
    (hfree0' : ∀ m ∈ k22HeadTNames, f0'.names.lookup m = none)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (hhead' : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a'.worker tx' ((k22P0 cfg clearCfg f0' tx').frame σ') g1 g2 g3)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (hown' : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a'.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g'', o.owner ≠ .thread a'.worker.cta g'' t')
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs f)
    {i j : Nat} {R W R' W' : Set Addr}
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (h0 : seenOf (f.history.take i) a.threadAgent = 0)
    (h0' : seenOf (f.history.take j) a'.threadAgent = 0)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False :=
  genK22C_run_seg0_noConflict env σ threads (vals := vals) cfg clearCfg h he hr L hc σI hth hth' hA hag hA' hag' hne
    (k22HeadViews_eq hcta rfl rfl)
    (by rw [show expShAlloc.name = `tokens_per_expert_per_thread from rfl,
      show rankShAlloc.name = `tokens_per_rank_per_thread from rfl, k22_storage_default,
      k22_storage_default]
        exact VeriTile.TileLang.DSL.atomicName_toString_ne)
    htxq htxq' hf0 hf0' hhead hhead' hown hown'
    (genK22C_headFp_of env σ threads (vals := vals) cfg clearCfg h he hr hth hag hctx hk hfree0 hhead)
    (genK22C_headFp_of env σ threads (vals := vals) cfg clearCfg h he hr hth' hag' hctx' hk' hfree0' hhead')
    r hx hy h0 h0' hax hay hwr

/-- UNSIGNED (round 22). **`genK22C_run_rankCta_noConflict` without `hstX` and `hstX'`**, by
`genK22C_run_seg0_noConflictD` at count 0. The other premises are those of the round-21 theorem. -/
theorem genK22C_run_rankCta_noConflictD (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (h256 : L.threads = 256) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs f)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {tx tx' g g' : Nat} {f0 f0' : Expr.Frame}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hne : tx ≠ tx') (hwt : a.worker.thread = some (g, tx)) (hwt' : a'.worker.thread = some (g', tx'))
    {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0) (P' : K22Count2Prem σ cfg vals L rank bx a' tx' f0')
    (hfree0 : ∀ m ∈ k22HeadTNames, f0.names.lookup m = none)
    (hfree0' : ∀ m ∈ k22HeadTNames, f0'.names.lookup m = none)
    (ha : AllocsScoped a.worker) (ha' : AllocsScoped a'.worker)
    (hsum : a.worker.storage `rank_begin_idx ≠ a.worker.storage `sum)
    (hsum' : a'.worker.storage `rank_begin_idx ≠ a'.worker.storage `sum)
    (hout : ∃ r, f0.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    (hout' : ∃ r, f0'.names.lookup `num_tokens_per_rank = some (.region r) ∧
      r.base = ⟨.global rank, "num_tokens_per_rank", 0⟩ ∧ r.axes = Expr.denseAxes [L.numRanks])
    {i j c : Nat} {R W R' W' : Set Addr} (hc4 : c ≤ 4)
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (hi : seenOf (f.history.take i) a.threadAgent = c)
    (hj : seenOf (f.history.take j) a'.threadAgent = c)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k m)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  have hA : a.threadAgent = .thread a.worker.cta (tx / 32) tx := by rw [hagt, P.hcta]
  have hA' : a'.threadAgent = .thread a'.worker.cta (tx' / 32) tx' := by rw [hagt', P'.hcta]
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by rw [hwag, P.hcta]
  have hag' : a'.worker.agent = .thread a'.worker.cta (tx' / 32) tx' := by rw [hwag', P'.hcta]
  have hown := genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR (A := a.threadAgent)
    (c := a.worker.cta) (t := tx) hA
  have hown' := genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR
    (A := a'.threadAgent) (c := a'.worker.cta) (t := tx') hA'
  have hh := k22Count2Prem_hhead h hag P
  have hh' := k22Count2Prem_hhead h hag' P'
  interval_cases c
  · exact genK22C_run_seg0_noConflictD env σ threads (vals := vals) cfg clearCfg h he hr L P.hc σ hth hth' hA hag
      hA' hag' hne (P'.hcta.trans P.hcta.symm) P.hctx P.hk P'.hctx P'.hk
      P.htxq P'.htxq P.hf0 P'.hf0 hfree0 hfree0' hh hh' hown hown' r hx hy hi hj hax hay hwr
  · exact genK22C_run_seg1_noAccess env σ threads (vals := vals) cfg clearCfg h he hr L P.hc hth hA hag P.htxq P.hf0
      hh σ hown r hx hi hax
  · exact genK22C_run_seg2_noConflict_init env σ threads (vals := vals) cfg clearCfg h he hr L rank h256 initH hloc
      hR r hth hth' hagt hagt' hwag hwag' hne hwt hwt' hm hthr P P' hx hy hi hj hax hay hwr
  · exact genK22C_run_seg3_noAccess env σ threads (vals := vals) cfg clearCfg h he hr L P.hc hth hA hag P.htxq P.hf0
      P.hctx hh σ hown r hx hi hax
  · exact genK22C_run_seg4_noConflictW env σ threads (vals := vals) cfg clearCfg h he hr L rank bx hb31 hc8 hcN h256
      σ hth hth' hA hag hA' hag' hne P P' ha ha' hsum hsum' hout hout' hown hown' r hx hy hi hj hax
      hay hwr

/-! ## 43. `hocc` and `hfin` of the rank post-barrier `LocalStep` (round 23)

`genK22C_rankPost_localStep` (§41) takes `hnest`, `hfin` and `hocc`. This section proves `hfin`
and `hocc` at a ready count-4 cursor, that is one with the facts `K22TailCur`, and with
`K22TailInv` at its frame.
- `hocc`: the forward inclusions are `genK22C_rankRed_reads` and `genK22C_rankRed_writes_cell`
  (§34). The converse inclusions need the reduction to run. Every hand `rankRedLoad` cell `[i, tx]`
  is read by iteration `i` of `DL:150`, and the hand store `DL:152` is the write of the store
  statement. The iterations add `int32` values, so they run when every partial sum is in range.
  That is the named tensor-value premise `K22RankRedSums`, the rank analog of writer 1's
  `K22RedSums`. `genK22C_rankRed_hits` proves the converse inclusions under it, and
  `genK22C_rankRed_hits_hand` states them in hand terms. `K22RankRedSums_of_counts` derives the
  premise from the hand counts, under `numTokens < 2^31`. `k22RankRedBlock_occSim` assembles the
  five clauses, and `genK22C_rankPost_occSim` is `hocc`.
- `hfin` (`genK22C_rankPost_fin`): the statements after the DL-85 rank barrier hide no site and
  leave nothing, so the cut after them is `.finish`.
- At such a cursor `hnest` also holds (its second disjunct, `genK22C_afterRankBarrier_siteFree`).
  So `genK22C_rankPost_localStep_tail` is `genK22C_rankPost_localStep` with the three premises
  replaced by `K22TailCur` at the cursor, `K22TailInv` at its frame and `K22RankRedSums` on the
  counts view. `K22SimRel` does not yet give `K22TailCur` for a rank-CTA thread whose hand
  thread is at `afterWaitPC`; that is the rank post-barrier clause of writer 1's `K22Seen`. -/

/-- UNSIGNED named tensor-value premise (round 23), the rank analog of writer 1's `K22RedSums`:
the column-`tx` cells `[i, tx]`, `i < 256`, of the `[256, 8]` counts view `rsh` hold `int32`
values in memory `σ`, and every partial sum of the first `i ≤ 256` of them is in `int32` range. -/
def K22RankRedSums (rsh : Expr.Region) (tx : Nat) (σ : DistState) : Prop :=
  ∃ v : Nat → Int, (∀ i < 256, σ.cell (rowCell8 rsh i tx) = .of .int (v i) ∧
      -2^31 ≤ v i ∧ v i < 2^31) ∧
    ∀ i ≤ 256, -2^31 ≤ ((List.range i).map v).sum ∧ ((List.range i).map v).sum < 2^31

/-- UNSIGNED helper (round 23). **The column sums of the hand rank counts are bounded by the
tokens**: every prefix over threads `i < n ≤ threads` of `threadRankCount bx i col` is at most
`numTokens` (`sum_over_threads_strided`; each token adds at most 1). -/
theorem threadRankCount_prefix_le (L : LayoutParams) (bx col : Nat) {n : Nat}
    (hn : n ≤ L.threads) :
    ((List.range n).map fun i => L.threadRankCount bx i col).sum ≤ L.numTokens := by
  refine (range_map_sum_mono _ hn).trans ?_
  rw [range_map_sum_eq]
  unfold Layout.LayoutParams.threadRankCount
  rw [L.sum_over_threads_strided]
  calc ∑ t : Fin L.numTokens, (if 0 < L.localIsInRank bx t col then 1 else 0)
      ≤ ∑ _t : Fin L.numTokens, 1 := Finset.sum_le_sum fun t _ => by split <;> omega
    _ = L.numTokens := by simp

/-- UNSIGNED helper (round 23). **`K22RankRedSums` from the hand counts.** If the column-`tx`
cells `[i, tx]`, `i < 256`, of the counts view hold the hand model's counts
`threadRankCount bx i tx`, then under `numTokens < 2^31` every count and every partial sum is in
`int32` range. -/
theorem K22RankRedSums_of_counts (L : LayoutParams) (hB : L.numTokens < 2^31)
    (h256 : L.threads = 256) {rsh : Expr.Region} {bx tx : Nat} {σ : DistState}
    (hc : ∀ i < 256, σ.cell (rowCell8 rsh i tx) = .of .int (L.threadRankCount bx i tx)) :
    K22RankRedSums rsh tx σ := by
  have hP : ∀ n ≤ 256, ((List.range n).map fun i => L.threadRankCount bx i tx).sum < 2^31 :=
    fun n hn => (threadRankCount_prefix_le L bx tx (by omega)).trans_lt hB
  refine ⟨fun i => (L.threadRankCount bx i tx : Int), fun i hi => ⟨hc i hi, by beta_reduce; omega, ?_⟩,
    fun i hi => ?_⟩
  · beta_reduce
    have h1 := hP (i + 1) (by omega)
    rw [List.range_succ, List.map_append, List.sum_append] at h1
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at h1
    omega
  · have h1 := hP i hi
    have e : ((List.range i).map fun j => (L.threadRankCount bx j tx : Int)).sum =
        (((List.range i).map fun j => L.threadRankCount bx j tx).sum : Int) := by
      rw [Nat.cast_list_sum, List.map_map]; rfl
    rw [e]
    omega

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 23, port of writer 1's `genK22C_expRed_hits`). **The rank reduction's
converse inclusions** (`DL:147–152`). From a frame binding `tx < 8`, `threads = 256`, the counts
view `rsh` (`[256, 8]`, `int32`), the output view `rout` and the range scalars with values `bv`,
`ev` and the guard `bv + tx < ev` true, under `K22RankRedSums` on the frame's memory: every
iteration of `DL:150` runs, so the reduction reads every column-`tx` cell `[i, tx]`, `i < 256`, and
the store `DL:152` writes the cell `bv + tx` of `rout`. -/
theorem genK22C_rankRed_hits (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame}
    {tx N : Nat} {bv ev : Int} {rsh rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_rank_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 8]) (hshd : rsh.dtype = .int)
    (hsh64 : rsh.int64 = Bool.false)
    (hshs : ∀ i, rowCell8 rsh i tx ∉ regionSet (k22Var ctx `sum))
    (hout : f.names.lookup `num_tokens_per_rank = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [N])
    (hlb : f.names.lookup `rank_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `rank_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `rank_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hbv0 : 0 ≤ bv) (hevN : ev ≤ N)
    (hG : bv + tx < ev) (htx8 : tx < 8) (hin : K22RankRedSums rsh tx f.memory) :
    (∀ i < 256, rowCell8 rsh i tx ∈ (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).drop 9 ++
        (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f) ∧
      inCell rout (bv + tx).toNat ∈ (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).drop 9 ++
        (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  obtain ⟨v, hcv, hsum⟩ := hin
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → p ∈ Expr.indexCell g n cs → p ∈ regionSet r :=
    fun hl hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hp'
  rw [dl118C_tail cfg clearCfg h hr, (stmtsFx_single_fp ctx lib _ f).1,
    (stmtsFx_single_fp ctx lib _ f).2]
  have hgv : Expr.eval f rankRedGuard = .ok (.boolean (decide (bv + tx < ev))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  rw [(stmtFx_branch_fp ctx lib hgv).1, (stmtFx_branch_fp ctx lib hgv).2, decide_eq_true hG,
    if_pos rfl]
  have hfs : ctx.allocs.find? (·.name == `sum) = some ⟨`sum, .var (.string "int32") none⟩ := by
    rw [hctx]; rfl
  obtain ⟨f1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
  have hfx1 := stmtFx_var_fixed ctx lib htid `sum hfs e1
  have e1' : (stmtFx ctx redAlloc lib).run f = .ok f1 := e1
  rw [(stmtsFx_cons_fp ctx lib e1').1, (stmtsFx_cons_fp ctx lib e1').2]
  have hs1 : f1.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
    rw [hn1]; simp [List.lookup]
  have hl1 : ∀ n, (n == `sum) = Bool.false → f1.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn1, lookup_cons_ne h]
  have h0 : Expr.eval f1 (.integer 0) = .ok (.integer 0) := by
    simp [Expr.eval, pure, Except.pure]
    rfl
  obtain ⟨f2, h2''⟩ := step_sc_store_ok (x := .integer 0) hs1 rfl rfl rfl h0
  have h2 : (stmtFx ctx redInit lib).run f1 = .ok f2 := by
    simpa only [redInit, stmtFx, stepFx] using h2''
  obtain ⟨hn2, hsum2⟩ := eval_sc_store hs1 rfl rfl rfl h0 (by norm_num) h2''
  have hfx2 : f2.fixed = f1.fixed := (step_fields h2'').1
  have hfl2 : f2.floats = f1.floats := (step_fields h2'').2
  have hfr2 : ∀ p, p ∉ regionSet (k22Var ctx `sum) → f2.memory.cell p = f.memory.cell p :=
    fun p hp => ((stepFx_sound ctx redInit).frame f1 f2 h2'' p fun h => hp (hloc hs1 h)).trans
      (by rw [hm1])
  rw [(stmtsFx_cons_fp ctx lib h2).1, (stmtsFx_cons_fp ctx lib h2).2]
  have hl2 : ∀ n, (n == `sum) = Bool.false → f2.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn2]; exact hl1 n h
  have hs2 : f2.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn2]; exact hs1
  have hif : f2.fixed.contains `i = Bool.false := by
    rw [hfx2, hfx1]; simpa using hfi
  have hth2 : f2.names.lookup `threads = some (.integer 256) := (hl2 _ (by decide)).trans hth
  have hz : intBound f2 (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hTb : intBound f2 (.ident `threads) = .ok 256 := by
    simp [intBound, eval_ident hth2, bind, Except.bind, pure, Except.pure]
  have h1b : intBound f2 (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩ =
      .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hif hz hTb h1b [rankRedAdd]]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  have hrun3 := stmtFx_loop_run ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
    (it := `T.serial) (code := [rankRedAdd])
    (l := ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩) rfl f2
  obtain ⟨-, hLr⟩ := stmtFx_loop_fp ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
    (it := `T.serial) (code := [rankRedAdd]) rfl hplan
  rw [hplan] at hrun3
  set gI : Nat → List (Name × Expr.Scalar) :=
    fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))] with hgI
  set kI : List (Name × Expr.Scalar) → Fx := fun b => Fx.scope b (stmtsFx ctx [rankRedAdd] lib)
    with hkI
  set S : Nat → Int := fun m => ((List.range m).map v).sum with hSdef
  let I : Nat → Expr.Frame → Prop := fun m F => ∃ σ, F = expFrame f2 σ [] ∧
    Expr.eval F (sc `sum) = .ok (.integer (S m)) ∧
    ∀ p, p ∉ regionSet (k22Var ctx `sum) → σ.cell p = f.memory.cell p
  have hk : ∀ m F, m < 256 → I m F → rowCell8 rsh m tx ∈ (kI (gI m)).reads F ∧
      ∃ F', (kI (gI m)).run F = .ok F' ∧ I (m + 1) F' := by
    rintro m F hm ⟨σ, rfl, hsS, hσ⟩
    set F' := expFrame f2 σ (gI m ++ []) with hF'
    have hFn : ∀ n, (n == `i) = Bool.false → F'.names.lookup n = f2.names.lookup n := fun n h => by
      show ((`i, _) :: f2.names).lookup n = _
      rw [lookup_cons_ne h]
    have hshF : F'.names.lookup `tokens_per_rank_per_thread = some (.region rsh) := by
      rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
    have hiF : Expr.eval F' (.ident `i) = .ok (.integer (m : Nat)) := by
      apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
    have htxF : Expr.eval F' (.ident `tx) = .ok (.integer tx) := by
      apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
    have hsF : F'.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
      rw [hFn _ (by decide)]; exact hs2
    refine ⟨?_, ?_⟩
    · show rowCell8 rsh m tx ∈ (Fx.scope (gI m) (stmtsFx ctx [rankRedAdd] lib)).reads
        (expFrame f2 σ [])
      rw [(scope_expFrame_fp (stmtsFx ctx [rankRedAdd] lib) f2 σ (gI m) []).2,
        (stmtsFx_single_fp ctx lib _ _).2]
      simp only [rankRedAdd, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads,
        Set.union_empty, Set.empty_union]
      apply Or.inl
      rw [indexCell_two F' _ _ _ rsh 256 8 m tx hshF hshax hiF htxF hm htx8]
      exact Set.mem_singleton _
    · have hsS' : Expr.eval F' (sc `sum) = .ok (.integer (S m)) := by
        rw [eval_sc_congr (f := expFrame f2 σ []) (hFn _ (by decide)) rfl rfl]; exact hsS
      have hcF : F'.memory.cell { rsh.base with offset := rsh.base.offset + m * 8 + tx } =
          .of .int (v m) := (hσ _ (hshs m)).trans (hcv m hm).1
      have hxF := eval_index2 hshF hshax hshd hsh64 hiF htxF hm htx8 hcF (hcv m hm).2
      have hSm : S (m + 1) = S m + v m := by
        simp only [hSdef, List.range_succ, List.map_append, List.sum_append, List.map_cons,
          List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      obtain ⟨g, hg, hgn, hgf, hgs⟩ := step_add_sc_ok hsF rfl rfl rfl hsS' hxF
        (by rw [← hSm]; exact hsum (m + 1) (by omega))
      have hg' : (stmtFx ctx rankRedAdd lib).run F' = .ok g := by
        simpa only [rankRedAdd, stmtFx, stepFx] using hg
      refine ⟨expFrame f2 g.memory [], ?_, g.memory, rfl, ?_, fun p hp => ?_⟩
      · show (Fx.scope (gI m) (stmtsFx ctx [rankRedAdd] lib)).run (expFrame f2 σ []) = _
        rw [scope_expFrame]
        simp only [stmtsFx, Fx.seq, Fx.ok]
        rw [show (stmtFx ctx rankRedAdd lib).run (expFrame f2 σ (gI m ++ [])) = .ok g from hg']
        rfl
      · rw [hSm, ← hgs]
        refine eval_sc_congr ?_ rfl hgf.symm
        show f2.names.lookup `sum = g.names.lookup `sum
        rw [hgn, hsF, hs2]
      · refine ((stepFx_sound ctx rankRedAdd).frame F' g hg p fun h => hp ?_).trans (hσ p hp)
        exact hloc hsF (by simpa only [rankRedAdd, stepFx, Expr.stepWrites] using h)
  have hI0 : I 0 f2 := ⟨f2.memory, rfl, by simpa [hSdef] using hsum2, hfr2⟩
  obtain ⟨f3, e3, σ3, rfl, -, hσ3⟩ := Fx.iter_range'_ok gI kI I 256
    (fun m F hm hF => (hk m F hm hF).2) 256 0 f2 (by omega) hI0
  have h3 : (stmtFx ctx rankRedLoop lib).run f2 = .ok (expFrame f2 σ3 []) := by
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [rankRedAdd]) lib).run f2 = _
    rw [hrun3]
    simp only [bind, Except.bind]
    rw [List.range_eq_range']
    exact e3
  rw [(stmtsFx_cons_fp ctx lib h3).1, (stmtsFx_cons_fp ctx lib h3).2]
  refine ⟨fun i hi => Or.inr (Or.inr (Or.inr (Or.inl ?_))), Or.inr (Or.inr (Or.inr ?_))⟩
  · show rowCell8 rsh i tx ∈
      (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [rankRedAdd]) lib).reads f2
    rw [hLr]
    refine Or.inr ?_
    rw [List.range_eq_range']
    exact Fx.iter_range'_reads gI kI I (fun m => rowCell8 rsh m tx) 256 hk 256 0 f2 (by omega) hI0 i
      (by omega) (by omega)
  · have hl3 : ∀ n, (n == `sum) = Bool.false →
        (expFrame f2 σ3 []).names.lookup n = f.names.lookup n := fun n h => hl2 n h
    have heb3 : Expr.eval (expFrame f2 σ3 []) (sc `rank_begin_idx) = .ok (.integer bv) := by
      rw [eval_sc_stable hlb hrbs (hl3 _ (by decide))
        (by show f2.floats = _; rw [hfl2, hfl1]) hσ3]
      exact hvb
    have hix : Expr.eval (expFrame f2 σ3 []) (.binary .add (sc `rank_begin_idx) (.ident `tx)) =
        .ok (.integer (((bv + tx).toNat : Nat) : Int)) := by
      rw [Int.toNat_of_nonneg (by omega)]
      exact eval_add_int heb3 (eval_ident ((hl3 _ (by decide)).trans hltx)) hbt
    rw [(stmtsFx_single_fp ctx lib _ _).1]
    simp only [rankRedStore, stmtFx, stepFx, Expr.stepWrites]
    rw [indexCell_one (expFrame f2 σ3 []) _ _ rout N _ ((hl3 _ (by decide)).trans hout) hoax hix
      (by omega)]
    exact Set.mem_singleton _

/-- On the offset-0 rank counts view of CTA `bx`, cell `[i, e]` is the `k22φ` image of the hand
cell `shRankAddr rank bx i e`. -/
theorem rowCell8_shRank {rsh : Expr.Region} {rank : Rank} {bx : Nat}
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", 0⟩)
    (L : LayoutParams) (i e : Nat) :
    rowCell8 rsh i e = k22φ L (Layout.shRankAddr rank bx i e) := by
  rw [k22φ_shRank, φSh_rank]
  simp [rowCell8, hbase]

/-- On the offset-0 `num_tokens_per_rank` view of `rank`, cell `r` is the `k22φ` image of the hand
cell `numTokensPerRankAddr rank r`. -/
theorem inCell_ntpr {rout : Expr.Region} {rank : Rank}
    (hob : rout.base = ⟨.global rank, "num_tokens_per_rank", 0⟩) (L : LayoutParams) (r : Nat) :
    inCell rout r = k22φ L (Layout.numTokensPerRankAddr rank r) := by
  simp [inCell, hob, k22φ, k22Width, Layout.numTokensPerRankAddr]

/-- UNSIGNED helper (round 23). **The converse inclusions in hand terms.** At a frame with
`K22TailInv` for thread `tx` of rank CTA `bx`, when `tx < L.rankCount bx`, the counts view is
`int32` and `K22RankRedSums` holds on it: the reduction reads the `k22φ` image of every hand
`rankRedLoad` cell `shRankAddr rank bx i tx`, `i < 256`, and writes the `k22φ` image of the hand
`rankGlobalStore` cell. -/
theorem genK22C_rankRed_hits_hand (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) {bx tx : Nat} (c : Worker) (hctx : c.allocs = k22Allocs)
    (htid : c.tid.isSome = Bool.true) (hb31 : L.rankBegin bx + 256 < 2^31)
    (hc8 : L.rankCount bx ≤ 8) (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (htx : tx < 256) {f : Expr.Frame} (hT : K22TailInv L rank bx tx c f)
    (hsums : ∀ rsh, f.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx f.memory)
    (hc : tx < L.rankCount bx) :
    (∀ i < 256, k22φ L (Layout.shRankAddr rank bx i tx) ∈
        (stmtsFx c ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f) ∧
      k22φ L (Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx)) ∈
        (stmtsFx c ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f := by
  obtain ⟨hltx, hth, hfi, ⟨rsh, hsh, hshb, hshax⟩, ⟨rb, hlb, -, hrbs, hvb⟩,
    ⟨re, hle, -, hve⟩, ⟨rout, hout, hob, hoax⟩⟩ := hT
  obtain ⟨hd, h64, hin⟩ := hsums rsh hsh
  have hshs : ∀ i, rowCell8 rsh i tx ∉ regionSet (k22Var c `sum) := fun i hq => by
    obtain ⟨cta, t, hsp⟩ := k22Var_local c _ hq
    simp [rowCell8, hshb] at hsp
  obtain ⟨hR, hW⟩ := genK22C_rankRed_hits cfg clearCfg h hr c hctx htid hltx hth hfi hsh hshax hd
    h64 hshs hout hoax hlb hrbs hvb hve ⟨by omega, by omega⟩ (by omega) (by omega) (by omega)
    (by omega) hin
  refine ⟨fun i hi => ?_, ?_⟩
  · rw [← rowCell8_shRank hshb L i tx]
    exact hR i hi
  · have hn : (((L.rankBegin bx : Nat) : Int) + tx).toNat = L.rankBegin bx + tx := by omega
    rw [← inCell_ntpr hob L, ← hn]
    exact hW

/-- UNSIGNED helper (round 23, port of writer 1's `k22RedBlock_occSim`). **The post-barrier
`OccSim` of a rank-CTA thread from the footprint.** A segment of thread
`(layoutCta rank bx, tx / 32, tx)` is related to the hand rank reduction block `k22RankRedBlock`
(for every `seen` and accumulator) when, for `tx < L.rankCount bx`, it reads the `k22φ` image of
every hand load and writes that of the hand store (the converse inclusions), and every other cell
it writes or reads is extra (the forward inclusions, `hWf`, `hRf`). -/
theorem k22RankRedBlock_occSim (L : LayoutParams) (rank : Rank) {bx tx acc : Nat}
    {R W cl : Set Addr} {c : Cta} {j off seen : Nat}
    (hR : tx < L.rankCount bx → ∀ i < L.threads, k22φ L (Layout.shRankAddr rank bx i tx) ∈ R)
    (hW : tx < L.rankCount bx →
      k22φ L (Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx)) ∈ W)
    (hWf : ∀ p ∈ W, p ∈ k22Extra L rank ∨ (tx < L.rankCount bx ∧
      p = k22φ L (Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx))))
    (hRf : ∀ p ∈ R, p ∈ k22Extra L rank ∨ ∃ i : Nat, i < L.threads ∧ tx < L.rankCount bx ∧
      p = k22φ L (Layout.shRankAddr rank bx i tx)) :
    OccSim (k22φ L) (k22Extra L rank) cl c j off seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx) R W)
      (k22RankRedBlock L rank bx tx acc) := by
  by_cases hc : tx < L.rankCount bx
  swap
  · have hy : k22RankRedBlock L rank bx tx acc = [] := by simp [k22RankRedBlock, hc]
    rw [hy]
    refine ⟨by simp, by simp, by simp, fun p hp => ?_, fun p hp => ?_⟩
    · rcases hWf p hp with h | ⟨h, -⟩
      · exact .inl h
      · exact absurd h hc
    · rcases hRf p hp with h | ⟨_, _, h, -⟩
      · exact .inl h
      · exact absurd h hc
  have hy : k22RankRedBlock L rank bx tx acc =
      (k22RankRedEvents L rank bx tx 0 acc).map
        (Occurrence.issued (Layout.layoutThread rank bx tx)) := by
    simp [k22RankRedBlock, hc]
  rw [hy]
  have hst : (Occurrence.issued (Layout.layoutThread rank bx tx)
      ⟨Layout.layoutThread rank bx tx,
        .access .store (Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx)) .plain,
        .store (.of .nat acc)⟩) ∈
      (k22RankRedEvents L rank bx tx 0 acc).map
        (Occurrence.issued (Layout.layoutThread rank bx tx)) := by
    simp [k22RankRedEvents]
  have hld : ∀ i < L.threads, (Occurrence.issued (Layout.layoutThread rank bx tx)
      ⟨Layout.layoutThread rank bx tx, .access .load (Layout.shRankAddr rank bx i tx) .plain,
        .noValue⟩) ∈
      (k22RankRedEvents L rank bx tx 0 acc).map
        (Occurrence.issued (Layout.layoutThread rank bx tx)) :=
    fun i hi => by simp [k22RankRedEvents]; exact ⟨i, hi, rfl⟩
  refine ⟨fun y hy => ?_, fun q ⟨y, hy, hq⟩ => ?_, fun q ⟨y, hy, hq⟩ => ?_, fun p hp => ?_,
    fun p hp => ?_⟩
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
    refine ⟨e, rfl, ?_⟩
    simp only [k22RankRedEvents, List.mem_append, List.mem_map, List.mem_singleton] at he
    rcases he with ⟨r, -, rfl⟩ | rfl <;> rfl
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
    simp only [k22RankRedEvents, List.mem_append, List.mem_map, List.mem_singleton] at he
    rcases he with ⟨r, -, rfl⟩ | rfl
    · simp [Occurrence.access, Event.accesses] at hq
    · simp [Occurrence.access, Event.accesses] at hq
      subst hq
      exact .inl (hW hc)
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
    simp only [k22RankRedEvents, List.mem_append, List.mem_map, List.mem_singleton] at he
    rcases he with ⟨r, hr, rfl⟩ | rfl
    · simp [Occurrence.access, Event.accesses] at hq
      subst hq
      rw [List.mem_range'_1] at hr
      exact hR hc r (by omega)
    · simp [Occurrence.access, Event.accesses] at hq
  · rcases hWf p hp with h | ⟨-, rfl⟩
    · exact .inl h
    · exact .inr (.inr ⟨_, rfl, _, hst, by simp [Occurrence.access, Event.accesses]⟩)
  · rcases hRf p hp with h | ⟨i, hi, -, rfl⟩
    · exact .inl h
    · exact .inr ⟨_, rfl, _, hld i hi, .inl (by simp [Occurrence.access, Event.accesses])⟩

/-- The statements of a ready count-4 cursor are its code: they hide no site. -/
theorem k22TailCur_code {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) {p : Cursor}
    (hTC : K22TailCur cfg clearCfg p) :
    p.code = (armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16 ∧
      p.rest = [] ∧ Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
  obtain ⟨htodo, hsig, -⟩ := hTC
  have hc : p.code = (armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16 := by
    rw [dl118C_tail cfg clearCfg h hr]
    simp only [Cursor.code, htodo, hsig, dl118C_tail cfg clearCfg h hr]
    rfl
  refine ⟨hc, ?_, by rw [hc, hsig]; exact genK22C_afterRankBarrier_siteFree cfg clearCfg h hr⟩
  simp only [Cursor.rest, htodo, hsig, dl118C_tail cfg clearCfg h hr]
  rfl

/-- UNSIGNED (round 23). **`hfin` of `genK22C_rankPost_localStep`.** At a ready count-4 cursor
(`K22TailCur`: the statements after the DL-85 rank barrier, no signal, no pending result, no
terminal action), the walk is the cursor's flat segment and leaves no statement, so the next event
is `.finish`, whether the segment succeeds or fails. -/
theorem genK22C_rankPost_fin (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (hTC : K22TailCur cfg clearCfg p) (σ : DistState) :
    (Nested.program ctx layout lib).next (.ok p) σ = .finish := by
  obtain ⟨-, hrest, hfree⟩ := k22TailCur_code h hr hTC
  obtain ⟨-, -, -, hterm, -, -⟩ := hTC
  have hw : Nested.walk ctx layout p lib = Nested.flat ctx layout p lib := by
    unfold Nested.walk
    rw [hfree]
    rfl
  show ((Except.ok p : Except String Cursor) >>= fun p => (Nested.walk ctx layout p lib).run (p.frame σ) >>=
    fun fr => (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  simp only [bind, Except.bind]
  rw [hw]
  simp only [Nested.flat]
  cases hrun : (p.checkedEffect ctx layout lib).run (p.frame σ) with
  | error e => rfl
  | ok g =>
    simp only [Functor.map, Except.map, hrest]
    simp [Cursor.cutAfter, Nested.resume, Cursor.rest, hterm]
    rfl

/-- UNSIGNED (round 23). **`hocc` of `genK22C_rankPost_localStep`.** At a ready count-4 cursor
(`K22TailCur`) of thread `tx` of rank CTA `bx`, with `K22TailInv` at its frame and, for the counts
view the frame binds, `int32` cells and `K22RankRedSums`: the segment is related to the hand rank
reduction block for every `seen` and accumulator. The forward inclusions are
`genK22C_rankRed_reads` and `genK22C_rankRed_writes_cell` (§34), the converse ones
`genK22C_rankRed_hits_hand`. -/
theorem genK22C_rankPost_occSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) {bx tx : Nat} (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (h256 : L.threads = 256)
    (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks) (htx : tx < 256) {p : Cursor}
    (hTC : K22TailCur cfg clearCfg p) (σ : DistState)
    (hT : K22TailInv L rank bx tx ctx (p.frame σ))
    (hsums : ∀ rsh, (p.frame σ).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame σ).memory)
    {cl : Set Addr} {c : Cta} {j off : Nat} :
    ∀ seen acc, OccSim (k22φ L) (k22Extra L rank) cl c j off seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
        (((Nested.program ctx layout
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).segment (.ok p)).reads σ)
        (((Nested.program ctx layout
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).segment (.ok p)).writes σ))
      (k22RankRedBlock L rank bx tx acc) := by
  intro seen acc
  obtain ⟨hcode, -, hfree⟩ := k22TailCur_code h hr hTC
  obtain ⟨hrd, hwr⟩ := Nested.program_segment_flat ctx layout
    (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) hfree hTC.2.2.1 σ
  rw [hrd, hwr, hcode]
  have hX := local_mem_k22Extra L rank
  have hH := genK22C_rankRed_hits_hand cfg clearCfg h hr L rank ctx hctx htid hb31 hc8 hcN htx hT
    hsums
  obtain ⟨hltx, hth, hfi, ⟨rsh, hsh, hshb, hshax⟩, ⟨rb, hlb, hrbX, hrbs, hvb⟩,
    ⟨re, hle, hreX, hve⟩, ⟨rout, hout, hob, hoax⟩⟩ := hT
  have hbt : -2^31 ≤ ((L.rankBegin bx : Nat) : Int) + tx ∧
      ((L.rankBegin bx : Nat) : Int) + tx < 2^31 := ⟨by omega, by omega⟩
  have hRf := genK22C_rankRed_reads cfg clearCfg h hr ctx hctx htid (k22Var_ownLocal ctx `sum) hltx
    hth hfi hsh hshax hlb hrbX hle hreX hvb hve hbt (by omega)
  have hWf := genK22C_rankRed_writes_cell cfg clearCfg h hr ctx hctx htid ha hltx hth hfi hout hoax
    hlb hrbs hvb hve hbt (by omega) (by omega)
  refine k22RankRedBlock_occSim L rank (fun hc i hi => (hH hc).1 i (by omega)) (fun hc => (hH hc).2)
    (fun q hq => ?_) (fun q hq => ?_)
  · obtain ⟨hg, hq' | rfl⟩ := hWf hq
    · exact .inl (hX (k22Var_local ctx _ hq'))
    · refine .inr ⟨by omega, ?_⟩
      have hn : (((L.rankBegin bx : Nat) : Int) + tx).toNat = L.rankBegin bx + tx := by omega
      rw [hn, inCell_ntpr hob L]
  · rcases hRf hq with hq' | ⟨i, hi, hg, rfl⟩
    · exact .inl (hX hq'.2)
    · exact .inr ⟨i, by omega, by omega, rowCell8_shRank hshb L i tx⟩

/-- UNSIGNED (round 23). **`LocalStep` after the DL-85 rank barrier at a count-4 cursor.**
`genK22C_rankPost_localStep` with its three named premises discharged at a ready count-4 cursor
`p`: `hnest` (its second disjunct: the statements after the DL-85 rank barrier hide no site),
`hfin` (`genK22C_rankPost_fin`) and `hocc` (`genK22C_rankPost_occSim`). Named premises:
`K22TailCur` at the cursor (which a rank post-barrier clause of writer 1's `K22Seen` would give),
`K22TailInv` at its frame, and `int32` cells with `K22RankRedSums` on the counts view
(`K22RankRedSums_of_counts` gives the latter from the hand counts). -/
theorem genK22C_rankPost_localStep_tail (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {p : Cursor} (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs) (htx : tx < L.threads)
    (hctx : a.worker.allocs = k22Allocs) (htid : a.worker.tid.isSome = Bool.true)
    (ha : AllocsScoped a.worker) (h256 : L.threads = 256) (hb31 : L.rankBegin bx + 256 < 2^31)
    (hc8 : L.rankCount bx ≤ 8) (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)))
    (hTC : K22TailCur cfg clearCfg p) (hT : K22TailInv L rank bx tx a.worker (p.frame s.mem))
    (hsums : ∀ rsh, (p.frame s.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame s.mem).memory)
    (hstep : step (genLaunchC env σ threads vals cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx :=
  genK22C_rankPost_localStep env σ threads cfg clearCfg L rank initH hR hth hagt hsm hb htx hpc
    hhand (.inr (k22TailCur_code h hr hTC).2.2)
    (genK22C_rankPost_fin cfg clearCfg h hr _ _ _ hTC s.mem)
    (genK22C_rankPost_occSim cfg clearCfg h hr L rank a.worker hctx htid ha a.signalRegion h256 hb31
      hc8 hcN (by omega) hTC s.mem hT hsums) hstep

/-! ## 44. The counts premise behind `K22RankRedSums`, and `numTokens < 2^31` (round 24)

`genK22C_rankPost_localStep_tail` (§43) takes `hsums`: `int32` cells and `K22RankRedSums` on the
counts view at the count-4 frame. This section carries the hand counts to that frame along the run
and reads the token bound off the launch.
- **The carry.** `genK22C_rankCounts_rows` is writer 1's `genK22C_counts_rows` on the rank counts
  cells `k22φ (shRankAddr rank bx i tx)`, `i < 256` (`k22φ_shRank_space`: they are shared cells of
  the CTA). Row `i` is taken at its own configuration `w` on the run to `v`, where it holds
  `threadRankCount bx i tx`; segments of agents outside the CTA cannot write it
  (`step_segWrite_shared`), fire steps keep it (`genK22C_cellKeepStep`), and segments of threads of
  the CTA are asked not to write it on the rest of the run.
- **The count-4 kind.** `genK22C_rankPost_noShWrite`: at a cursor with `K22TailCur` and
  `K22TailInv` at its frame, the segment writes no shared cell (`genK22C_tail_footprint`: only
  `sum` and one `num_tokens_per_rank` cell). `K22RankRowSegs` is the per-row premise with that kind
  discharged (`genK22C_rankRows_of_segs`), as writer 1's `K22RowSegs` does for the expert side.
- **`hsums`.** `genK22C_rankSums_of_cells` turns the hand-address cells at a `K22TailInv` frame into
  `hsums` (`rowCell8_shRank`, `K22RankRedSums_of_counts`); `genK22C_rankPost_localStep_rows` is
  `genK22C_rankPost_localStep_tail` with `hsums` from `K22RankRowSegs`.
- **`numTokens < 2^31` is not a new premise.** `launchDims_lookup_valid`: #2804 P16's `dimValue`
  binds only `int32` extents. `k22Dyn_num_tokens_int32`: so on the dynamic start frame any integer
  bound to `num_tokens` is in `[0, 2^31)`, and `k22_numTokens_lt_of_dyn` gives `L.numTokens < 2^31`
  from the start-frame binding `num_tokens = L.numTokens` that the count-2 premises already ask
  (`hnt`; writer 1's `k22Dyn_num_tokens` derives it from `K22LaunchDims`).
  `K22RankRedSums_of_counts_dyn` is `K22RankRedSums_of_counts` with that binding in place of the
  bound.

Left named: the row value at the row's own configuration (the generated `DL:127–145` count equals
`threadRankCount`, and the `DL:120` zero it starts from), that configuration on the run to `v`,
and the in-CTA writes on the rest of the run other than the count-4 kind. -/

/-- The hand rank counts cell of CTA `bx` is, under `k22φ`, a shared cell of that CTA. -/
theorem k22φ_shRank_space (L : LayoutParams) (rank : Rank) (bx i e : Nat) :
    (k22φ L (Layout.shRankAddr rank bx i e)).space = .shared (Layout.layoutCta rank bx) := by
  rw [(k22φ_space_region L _).1]; rfl

/-- UNSIGNED helper (round 24, port of writer 1's `genK22C_counts_rows`). **The rank counts cells
of all 256 rows at `v`.** For every row `i < 256`, a configuration `w` of `K22RunInv` on a run to
`v` holds the hand count `threadRankCount bx i tx` at the image of `shRankAddr rank bx i tx`, and on
that run no segment of a thread of the CTA writes that cell (`hrow`, named). Segments of agents
outside the CTA cannot write it and fire steps keep it, so `v` holds the hand counts in all 256
rows. -/
theorem genK22C_rankCounts_rows (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σL threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {v : Config (Except String Cursor)} {bx tx : Nat}
    (hrow : ∀ i < 256, ∃ w cs, Run (genLaunchC env σL threads vals cfg clearCfg) w cs v ∧
      K22RunInv cfg clearCfg L rank initH threads w ∧
      w.mem.cell (k22φ L (Layout.shRankAddr rank bx i tx)) = .of .int (L.threadRankCount bx i tx) ∧
      ∀ x ch y cs', K22RunInv cfg clearCfg L rank initH threads x →
        step (genLaunchC env σL threads vals cfg clearCfg) x ch y →
        Run (genLaunchC env σL threads vals cfg clearCfg) y cs' v → ∀ g t pc,
        ch = .agent (.thread (Layout.layoutCta rank bx) g t) →
        x.pc (.thread (Layout.layoutCta rank bx) g t) = some (.ready pc) →
        k22φ L (Layout.shRankAddr rank bx i tx) ∉
          (((genLaunchC env σL threads vals cfg clearCfg).program
            (.thread (Layout.layoutCta rank bx) g t)).segment pc).writes x.mem) :
    ∀ i < 256, v.mem.cell (k22φ L (Layout.shRankAddr rank bx i tx)) =
      .of .int (L.threadRankCount bx i tx) := by
  intro i hi
  obtain ⟨w, cs, r, h0, hw0, hnw⟩ := hrow i hi
  have hK : ∀ x ch y cs', K22RunInv cfg clearCfg L rank initH threads x →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y →
      Run (genLaunchC env σL threads vals cfg clearCfg) y cs' v →
      CellKeepStep (genLaunchC env σL threads vals cfg clearCfg)
        (k22φ L (Layout.shRankAddr rank bx i tx)) x ch := by
    intro x ch y cs' hx st rest
    refine genK22C_cellKeepStep env σL threads cfg clearCfg L rank initH hx
      fun b pc hch hpc hw => ?_
    subst hch
    have hc := step_segWrite_shared st hpc (k22φ_shRank_space L rank bx i tx) hw
    obtain ⟨⟨u0, hR⟩, hsc⟩ := hx
    obtain ⟨c', t, rfl⟩ := hR.pcDomG b (by rw [hpc]; rfl)
    simp only [Agent.cta?, Option.some.injEq] at hc
    subst hc
    exact hnw x _ y cs' ⟨⟨u0, hR⟩, hsc⟩ st rest _ _ pc rfl hpc hw
  rw [run_cell_frame_to (I := K22RunInv cfg clearCfg L rank initH threads)
    (k22RunInv_step env σL threads cfg clearCfg L rank initH hloc hscS) r hK h0, hw0]

/-- UNSIGNED helper (round 24). **A count-4 segment writes no shared cell.** At a cursor `p` with
`K22TailCur` and `K22TailInv` for thread `t` of rank CTA `bx` at its frame, the segment of launch
thread `a` writes only the cells of `sum`, which are thread-local, and the global cell
`rankBegin bx + t` of `num_tokens_per_rank` (`genK22C_tail_footprint`). -/
theorem genK22C_rankPost_noShWrite (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) {bx t : Nat}
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) (hctx : a.worker.allocs = k22Allocs)
    (htid : a.worker.tid.isSome = Bool.true) (ha : AllocsScoped a.worker)
    (hb31 : L.rankBegin bx + 256 < 2^31) (hc8 : L.rankCount bx ≤ 8)
    (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks) (ht : t < 256) {p : Cursor}
    (hTC : K22TailCur cfg clearCfg p) (σ : DistState)
    (hT : K22TailInv L rank bx t a.worker (p.frame σ)) {q : Addr} {c : Cta}
    (hq : q.space = .shared c) :
    q ∉ (((genLaunchC env σL threads vals cfg clearCfg).program a.threadAgent).segment
      (.ok p)).writes σ := by
  obtain ⟨hcode, -, hfree⟩ := k22TailCur_code h hr hTC
  rw [(genLaunchC_program_nested hth (.inr hfree)).1]
  obtain ⟨-, hwr⟩ := Nested.program_segment_flat a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hfree
    hTC.2.2.1 σ
  rw [hwr, hcode]
  intro hw
  rcases (genK22C_tail_footprint cfg clearCfg h hr L rank a.worker hctx htid ha hb31 hc8 hcN ht
    hT).2 hw with hl | hg
  · obtain ⟨c', t', hs⟩ := k22Var_local a.worker _ hl
    rw [hq] at hs
    cases hs
  · rw [Set.mem_setOf_eq] at hg
    subst hg
    cases hq

/-- UNSIGNED (round 24). **The count-4 kind at a configuration**: agent `ag` is the launch thread
of `a`, a thread `t` of rank CTA `bx`, ready at a cursor `p` with `K22TailCur` and `K22TailInv` at
its frame on memory `σ`, with the lowering's records. -/
def K22RankPostAt (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams)
    (rank : Rank) (threads : Agent → Option ScaleArgs) (bx t : Nat) (σ : DistState) (ag : Agent)
    (pc : Except String Cursor) : Prop :=
  ∃ a p, threads ag = some a ∧ a.threadAgent = ag ∧ pc = .ok p ∧
    a.worker.allocs = k22Allocs ∧ a.worker.tid.isSome = Bool.true ∧ AllocsScoped a.worker ∧
    t < 256 ∧ K22TailCur cfg clearCfg p ∧ K22TailInv L rank bx t a.worker (p.frame σ)

/-- UNSIGNED named premise (round 24), the rank analog of writer 1's `K22RowSegs`. For every row
`i < 256`: a configuration `w` of `K22RunInv` on a run to `v` whose memory holds the hand count
`threadRankCount bx i tx` at the image of `shRankAddr rank bx i tx`, and on the rest of the run
every segment of a thread of the CTA is of the count-4 kind (`K22RankPostAt`) or does not write
that cell. -/
def K22RankRowSegs (env : Dist.Launch Unit) (σL : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int)) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) (bx tx : Nat)
    (v : Config (Except String Cursor)) : Prop :=
  ∀ i < 256, ∃ w cs, Run (genLaunchC env σL threads vals cfg clearCfg) w cs v ∧
    K22RunInv cfg clearCfg L rank initH threads w ∧
    w.mem.cell (k22φ L (Layout.shRankAddr rank bx i tx)) = .of .int (L.threadRankCount bx i tx) ∧
    ∀ x ch y cs', K22RunInv cfg clearCfg L rank initH threads x →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y →
      Run (genLaunchC env σL threads vals cfg clearCfg) y cs' v → ∀ g t pc,
      ch = .agent (.thread (Layout.layoutCta rank bx) g t) →
      x.pc (.thread (Layout.layoutCta rank bx) g t) = some (.ready pc) →
      K22RankPostAt cfg clearCfg L rank threads bx t x.mem
          (.thread (Layout.layoutCta rank bx) g t) pc ∨
        k22φ L (Layout.shRankAddr rank bx i tx) ∉
          (((genLaunchC env σL threads vals cfg clearCfg).program
            (.thread (Layout.layoutCta rank bx) g t)).segment pc).writes x.mem

/-- UNSIGNED helper (round 24). **The premise of `genK22C_rankCounts_rows` from
`K22RankRowSegs`**: the count-4 kind is discharged by `genK22C_rankPost_noShWrite`. -/
theorem genK22C_rankRows_of_segs (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {v : Config (Except String Cursor)} {bx tx : Nat} (hb31 : L.rankBegin bx + 256 < 2^31)
    (hc8 : L.rankCount bx ≤ 8) (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (hsegs : K22RankRowSegs env σL threads vals cfg clearCfg L rank initH bx tx v) :
    ∀ i < 256, ∃ w cs, Run (genLaunchC env σL threads vals cfg clearCfg) w cs v ∧
      K22RunInv cfg clearCfg L rank initH threads w ∧
      w.mem.cell (k22φ L (Layout.shRankAddr rank bx i tx)) = .of .int (L.threadRankCount bx i tx) ∧
      ∀ x ch y cs', K22RunInv cfg clearCfg L rank initH threads x →
        step (genLaunchC env σL threads vals cfg clearCfg) x ch y →
        Run (genLaunchC env σL threads vals cfg clearCfg) y cs' v → ∀ g t pc,
        ch = .agent (.thread (Layout.layoutCta rank bx) g t) →
        x.pc (.thread (Layout.layoutCta rank bx) g t) = some (.ready pc) →
        k22φ L (Layout.shRankAddr rank bx i tx) ∉
          (((genLaunchC env σL threads vals cfg clearCfg).program
            (.thread (Layout.layoutCta rank bx) g t)).segment pc).writes x.mem := by
  intro i hi
  obtain ⟨w, cs, r, h0, hw0, hnw⟩ := hsegs i hi
  refine ⟨w, cs, r, h0, hw0, fun x ch y cs' hx st rest g t pc hch hpc => ?_⟩
  rcases hnw x ch y cs' hx st rest g t pc hch hpc with
    ⟨a, p, hth, hag, rfl, hctx, htid, ha, ht, hTC, hT⟩ | hn
  · rw [← hag]
    exact genK22C_rankPost_noShWrite env σL threads cfg clearCfg h hr L rank (by rw [hag]; exact hth)
      hctx htid ha hb31
      hc8 hcN ht hTC x.mem hT (k22φ_shRank_space L rank bx i tx)
  · exact hn

/-- UNSIGNED helper (round 24). **`hsums` from the hand-address cells.** At a frame with
`K22TailInv` for thread `tx` of rank CTA `bx`, if the counts view is `int32` (`hdt`) and the cells
`k22φ (shRankAddr rank bx i tx)`, `i < 256`, hold `threadRankCount bx i tx`, then under
`numTokens < 2^31` the frame meets `hsums` of `genK22C_rankPost_localStep_tail`. -/
theorem genK22C_rankSums_of_cells (L : LayoutParams) (hB : L.numTokens < 2^31)
    (h256 : L.threads = 256) {rank : Rank} {bx tx : Nat} {c : Worker} {f : Expr.Frame}
    (hT : K22TailInv L rank bx tx c f)
    (hdt : ∀ rsh, f.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hc : ∀ i < 256, f.memory.cell (k22φ L (Layout.shRankAddr rank bx i tx)) =
      .of .int (L.threadRankCount bx i tx)) :
    ∀ rsh, f.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx f.memory := by
  intro rsh hl
  obtain ⟨r, hr, hb, -⟩ := hT.sh
  have hrr : r = rsh := by rw [hr] at hl; cases hl; rfl
  subst hrr
  exact ⟨(hdt r hr).1, (hdt r hr).2, K22RankRedSums_of_counts L hB h256 fun i hi => by
    rw [rowCell8_shRank hb L]; exact hc i hi⟩

/-- UNSIGNED (round 24). **`LocalStep` after the DL-85 rank barrier from the rows.**
`genK22C_rankPost_localStep_tail` at a configuration `s` with `hsums` from `K22RankRowSegs` at `s`
(`genK22C_rankRows_of_segs`, `genK22C_rankCounts_rows`, `genK22C_rankSums_of_cells`). Named
premises beyond §43's: `K22RankRowSegs`, the `int32` dtype of the counts view `hdt`, `hscS` and
`numTokens < 2^31` (`k22_numTokens_lt_of_dyn` gives it from the start-frame binding of
`num_tokens`). -/
theorem genK22C_rankPost_localStep_rows (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {p : Cursor} (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs) (htx : tx < L.threads)
    (hctx : a.worker.allocs = k22Allocs) (htid : a.worker.tid.isSome = Bool.true)
    (ha : AllocsScoped a.worker) (h256 : L.threads = 256) (hB : L.numTokens < 2^31)
    (hb31 : L.rankBegin bx + 256 < 2^31)
    (hc8 : L.rankCount bx ≤ 8) (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)))
    (hTC : K22TailCur cfg clearCfg p) (hT : K22TailInv L rank bx tx a.worker (p.frame s.mem))
    (hdt : ∀ rsh, (p.frame s.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hsegs : K22RankRowSegs env σ threads vals cfg clearCfg L rank initH bx tx s)
    (hstep : step (genLaunchC env σ threads vals cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx :=
  genK22C_rankPost_localStep_tail env σ threads cfg clearCfg h hr L rank initH hR hth hagt hsm hb
    htx hctx htid ha h256 hb31 hc8 hcN hpc hhand hTC hT
    (genK22C_rankSums_of_cells L hB h256 hT hdt
      (genK22C_rankCounts_rows env σ threads cfg clearCfg L rank initH hloc hscS
        (genK22C_rankRows_of_segs env σ threads cfg clearCfg h hr L rank initH hb31 hc8 hcN hsegs)))
    hstep

/-- A lookup past a prefix that does not bind the key. -/
theorem k22_lookup_append_none {xs ys : List (Name × Expr.Scalar)} {k : Name}
    (h : xs.lookup k = none) : (xs ++ ys).lookup k = ys.lookup k := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    simp only [List.cons_append, List.lookup] at h ⊢
    cases hk : (k == a)
    · simp only [hk] at h ⊢; exact ih h
    · simp [hk] at h

/-- UNSIGNED helper (round 24, #2804 P16). **The launch dimensions are valid `int32` extents**:
`dimValue` keeps a launch value only when it is in `[0, 2^31)`. -/
theorem launchDims_lookup_valid {p : Program} {vals : List (Name × Int)} {n : Name}
    {x : Expr.Scalar} (h : (p.launchDims vals).lookup n = some x) :
    ∃ v : Int, x = .integer v ∧ 0 ≤ v ∧ v < 2^31 := by
  unfold Program.launchDims at h
  generalize p.dynamicDims = ns at h
  induction ns with
  | nil => simp at h
  | cons m ms ih =>
    rw [List.filterMap_cons] at h
    cases hd : dimValue vals m with
    | none => rw [hd] at h; exact ih h
    | some y =>
      rw [hd] at h
      obtain ⟨a, b⟩ := y
      simp only [List.lookup] at h
      cases hk : (n == a)
      · simp only [hk] at h; exact ih h
      · simp only [hk, Option.some.injEq] at h
        subst h
        unfold dimValue at hd
        split at hd
        · split at hd
          · rename_i hv
            simp only [Option.some.injEq, Prod.mk.injEq] at hd
            exact ⟨_, hd.2.symm, hv.1, hv.2⟩
          · cases hd
        · cases hd

/-- UNSIGNED helper (round 24, #2804 P16). **`num_tokens` on the dynamic start frame is an `int32`
extent.** On a start frame of `toExecFrameDyn` with the launch dimensions of `genProgram`, when
`num_tokens` is not a tensor argument, any integer bound to `num_tokens` is in `[0, 2^31)`: the
bound frame does not bind it (it is no grid binder and no capture), so the binding is a launch
dimension, which `dimValue` keeps only in range. -/
theorem k22Dyn_num_tokens_int32 {cfg : K22BarrierCfg} {args : Bindings} {a : ScaleArgs}
    {vals : List (Name × Int)} {s : DistState} {fl : Option Expr.Floats} {g : Expr.Frame}
    (h : a.toExecFrameDyn ((genProgram cfg).launchDims vals) s fl = .ok g)
    (hb : a.binders = [`bx]) (hlc : Exec.captures (genProgram cfg) args = .ok a.consts)
    (ht : a.tensors.lookup `num_tokens = none) {n : Int}
    (hn : g.names.lookup `num_tokens = some (.integer n)) : 0 ≤ n ∧ n < 2^31 := by
  have hnb : `num_tokens ∉ a.binders := by rw [hb]; decide
  have hc := k22_captures_num_tokens cfg args hlc
  cases hd : ((genProgram cfg).launchDims vals).lookup `num_tokens with
  | some x =>
    obtain ⟨v, rfl, h0, h1⟩ := launchDims_lookup_valid hd
    rw [toExecFrameDyn_lookup_dim h hnb ht hc hd] at hn
    cases hn
    exact ⟨h0, h1⟩
  | none =>
    exfalso
    obtain ⟨f, hf, hgn, -⟩ := toExecFrameDyn_spec h
    have hdyn : ∀ k : Int, ∃ gk, a.toExecFrameDyn [(`num_tokens, .integer k)] s fl = .ok gk :=
      fun k => by
        unfold ScaleArgs.toExecFrameDyn
        rw [hf]
        exact ⟨_, rfl⟩
    have hfn : f.names.lookup `num_tokens = none := by
      cases hw : f.names.lookup `num_tokens with
      | none => rfl
      | some w =>
        obtain ⟨g0, h0⟩ := hdyn 0
        obtain ⟨g1, h1⟩ := hdyn 1
        have e0 := (toExecFrameDyn_lookup_of_some hf h0 hw).symm.trans
          (toExecFrameDyn_lookup_dim h0 hnb ht hc rfl)
        have e1 := (toExecFrameDyn_lookup_of_some hf h1 hw).symm.trans
          (toExecFrameDyn_lookup_dim h1 hnb ht hc rfl)
        rw [e0] at e1
        cases e1
    rw [hgn, k22_lookup_append_none hfn, hd] at hn
    cases hn

/-- UNSIGNED helper (round 24). **`numTokens < 2^31` from the start-frame binding.** If a launch
thread's dynamic start frame binds `num_tokens` to `L.numTokens` (the start-frame fact `hnt` of the
count-2 premises; writer 1's `k22Dyn_num_tokens` gives it under `K22LaunchDims`), the token count
is an `int32` extent (`k22Dyn_num_tokens_int32`). -/
theorem k22_numTokens_lt_of_dyn {cfg : K22BarrierCfg} {args : Bindings} {a : ScaleArgs}
    {vals : List (Name × Int)} {s : DistState} {fl : Option Expr.Floats} {g : Expr.Frame}
    (h : a.toExecFrameDyn ((genProgram cfg).launchDims vals) s fl = .ok g)
    (hb : a.binders = [`bx]) (hlc : Exec.captures (genProgram cfg) args = .ok a.consts)
    (ht : a.tensors.lookup `num_tokens = none) {L : LayoutParams}
    (hnt : g.names.lookup `num_tokens = some (.integer L.numTokens)) : L.numTokens < 2^31 := by
  have := (k22Dyn_num_tokens_int32 h hb hlc ht hnt).2
  omega

/-- UNSIGNED helper (round 24). **`K22RankRedSums` from the hand counts, with the token bound read
off the launch**: `K22RankRedSums_of_counts` with `numTokens < 2^31` from the start-frame binding
of `num_tokens` (`k22_numTokens_lt_of_dyn`). -/
theorem K22RankRedSums_of_counts_dyn {cfg : K22BarrierCfg} {args : Bindings} {a : ScaleArgs}
    {vals : List (Name × Int)} {s : DistState} {fl : Option Expr.Floats} {g : Expr.Frame}
    (h : a.toExecFrameDyn ((genProgram cfg).launchDims vals) s fl = .ok g)
    (hb : a.binders = [`bx]) (hlc : Exec.captures (genProgram cfg) args = .ok a.consts)
    (ht : a.tensors.lookup `num_tokens = none) (L : LayoutParams)
    (hnt : g.names.lookup `num_tokens = some (.integer L.numTokens))
    (h256 : L.threads = 256) {rsh : Expr.Region} {bx tx : Nat} {σ : DistState}
    (hc : ∀ i < 256, σ.cell (rowCell8 rsh i tx) = .of .int (L.threadRankCount bx i tx)) :
    K22RankRedSums rsh tx σ :=
  K22RankRedSums_of_counts L (k22_numTokens_lt_of_dyn h hb hlc ht hnt) h256 hc

/-! ## 45. The DL-85 arrival, and pairs at different counts of one rank CTA (round 24)

- **The arrival.** `genK22C_run_rankArrived`: on a run from the initial configuration, once one
  thread of a rank CTA has issued 4 events (past the return of the DL-85 rank barrier), every thread
  of the CTA has issued at least 3 (its DL-85 arrival is on the history, so its count-2 segment
  step is behind it). This is the barrier-arrival half of `K22RankRowSegs`; turning the arrival
  into the configuration right after that thread's count-2 step on the run to `v` is not done.
- **Cross-count pairs.** `genK22C_run_rankCta_crossCount_hb` folds the pairs at different counts
  `c ≠ c'`, both at most 4, into one statement: two conflicting segment occurrences of threads of
  one rank CTA at positions `i < j` are `HB`-ordered. Counts 1 and 3 access nothing
  (`genK22C_run_seg1_noAccess`, `genK22C_run_seg3_noAccess`); the even pairs are
  `genK22C_run_rounds_noRace_seen` with round 0 (counts 0 and 2, 0 and 4) or round 1 (counts 2 and
  4), in either order. With §40 (`genK22C_run_rankCta_noConflict`, same counts) this covers every
  pair of segment occurrences of two threads of one rank CTA up to count 4. -/

/-- UNSIGNED (round 24). **Every thread has arrived at the DL-85 rank barrier once one has
returned.** Under the premises of `genK22C_run_rounds_noRace_seen`: if thread `a'` of rank CTA `bx`
has issued at least 4 events on the run's history, every thread `a` of that CTA has issued at
least 3 (`k22_afterRound_of_seen` with round 1 for `a'`, then `k22_seen_of_return`). -/
theorem genK22C_run_rankArrived (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    {vals : List (Name × Int)} (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a) {g t g' t' : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) g t)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) g' t')
    (h4 : 4 ≤ seenOf f.history a'.threadAgent) : 3 ≤ seenOf f.history a.threadAgent := by
  have Rr := genK22C_rankRound_generated env σ threads (vals := vals) cfg clearCfg run hros hlen hnd
    hthr hinit hm
  have hp : K22PhaseProgram (f.history.filterMap Occurrence.event?) (Layout.layoutCta rank bx)
      members :=
    k22PhaseProgram_of_cut run (genK22C_startPhase env σ threads (vals := vals) cfg clearCfg)
      (genK22C_cutPhase env σ threads (vals := vals) cfg clearCfg
        (k22WalkSync_of_walkFacts threads cfg clearCfg) (k22WalkG_noLoopHide cfg clearCfg) hm hthr)
  obtain ⟨-, hlA⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank initH
    hloc hR run hp hagt
  obtain ⟨hissB, hlB⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank
    initH hloc hR run hp hagt'
  have hj : 2 * 1 + 1 < seenOf (f.history.take f.history.length) a'.threadAgent := by
    rw [List.take_length]; omega
  obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissB hlB (m := 1) hj
  have hn := k22_seen_of_return Rr hp hlA hret (hm a hth _ _ hagt)
  have hmono := seenOf_take_mono f.history a.threadAgent (show w ≤ f.history.length by omega)
  rw [List.take_length] at hmono
  omega

/-- UNSIGNED (round 24). **Pairs at different counts of one rank CTA are `HB`-ordered.** On every
run of the generated launch from its initial configuration, segment occurrences of two threads of
rank CTA `bx` at positions `i < j`, issued after `c ≠ c'` of their events with `c, c' ≤ 4`, that
access one cell `p` are ordered by `HB` at `p`. The named premises are those of
`genK22C_run_rounds_noRace_seen` (`LocalStep`, `K22SimRel` at the initial configuration, the CTA's
roster facts) and each thread's bundle `K22Count2Prem` (for the empty count-1 and count-3
segments). -/
theorem genK22C_run_rankCta_crossCount_hb (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (bx : Nat) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {cs : Schedule} {f : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs f)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hth' : threads a'.threadAgent = some a') {tx tx' : Nat} {f0 f0' : Expr.Frame}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag' : a'.worker.agent = .thread (Layout.layoutCta rank bx) (tx' / 32) tx')
    {members : List Agent}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0) (P' : K22Count2Prem σ cfg vals L rank bx a' tx' f0')
    {i j c c' : Nat} {R W R' W' : Set Addr} (hij : i < j) (hc4 : c ≤ 4) (hc4' : c' ≤ 4)
    (hcc : c ≠ c')
    (hx : f.history[i]? = some (.segment a.threadAgent R W))
    (hy : f.history[j]? = some (.segment a'.threadAgent R' W'))
    (hi : seenOf (f.history.take i) a.threadAgent = c)
    (hj : seenOf (f.history.take j) a'.threadAgent = c')
    {p : Addr} {k k' : AccessKind} {md md' : Dist.Mode}
    (hax : (Occurrence.segment a.threadAgent R W).access p k md)
    (hay : (Occurrence.segment a'.threadAgent R' W').access p k' md') :
    HB (genLaunchC env σ threads vals cfg clearCfg) f.history p i j := by
  have hA : a.threadAgent = .thread a.worker.cta (tx / 32) tx := by rw [hagt, P.hcta]
  have hA' : a'.threadAgent = .thread a'.worker.cta (tx' / 32) tx' := by rw [hagt', P'.hcta]
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by rw [hwag, P.hcta]
  have hag' : a'.worker.agent = .thread a'.worker.cta (tx' / 32) tx' := by rw [hwag', P'.hcta]
  have hown := genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR
    (A := a.threadAgent) (c := a.worker.cta) (t := tx) hA
  have hown' := genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR
    (A := a'.threadAgent) (c := a'.worker.cta) (t := tx') hA'
  have hh := k22Count2Prem_hhead h hag P
  have hh' := k22Count2Prem_hhead h hag' P'
  have no1 : c ≠ 1 := fun hc => by
    subst hc
    exact genK22C_run_seg1_noAccess env σ threads (vals := vals) cfg clearCfg h he hr L P.hc hth hA
      hag P.htxq P.hf0 hh σ hown r hx hi hax
  have no3 : c ≠ 3 := fun hc => by
    subst hc
    exact genK22C_run_seg3_noAccess env σ threads (vals := vals) cfg clearCfg h he hr L P.hc hth hA
      hag P.htxq P.hf0 P.hctx hh σ hown r hx hi hax
  have no1' : c' ≠ 1 := fun hc => by
    subst hc
    exact genK22C_run_seg1_noAccess env σ threads (vals := vals) cfg clearCfg h he hr L P'.hc hth'
      hA' hag' P'.htxq P'.hf0 hh' σ hown' r hy hj hay
  have no3' : c' ≠ 3 := fun hc => by
    subst hc
    exact genK22C_run_seg3_noAccess env σ threads (vals := vals) cfg clearCfg h he hr L P'.hc hth'
      hA' hag' P'.htxq P'.hf0 P'.hctx hh' σ hown' r hy hj hay
  have HBr := fun (m : Nat) hcnt => genK22C_run_rounds_noRace_seen cfg clearCfg L rank env σ threads
    (vals := vals) initH hloc hR r hros hlen hnd hthr hinit hm hth hth' hagt hagt' m hij hx hy rfl p
    hcnt
  interval_cases c <;> interval_cases c' <;>
    first
    | omega
    | exact HBr 0 (.inl ⟨⟨R, W, rfl⟩, by omega, by omega⟩)
    | exact HBr 1 (.inl ⟨⟨R, W, rfl⟩, by omega, by omega⟩)
    | exact HBr 0 (.inr ⟨by omega, by omega⟩)
    | exact HBr 1 (.inr ⟨by omega, by omega⟩)


/-! ## 46. The rank count value run (round 25)

§44 left the value of each row at its own configuration named. This section proves the value at
the frame level: from zero counts, a successful run of the token loop `DL:127` leaves count
`[tx, col]` equal to the hand count `threadRankCount bx tx col` for every `col < rankCount`.
- **The no-hit zero.** `InMemZ` is writer 1's `InMem` with `0 < v` an equivalence: the count of
  `is_in_rank[e]` after `m` slots is positive exactly when some slot below `m` hits column `e`
  (`genK22_topkBody_okZ`, `genK22_topkLoop_okZ`, ports of writer 1's round-23 run). So after
  `DL:128–138` (`genK22_tokA_inRankIff`), `is_in_rank[col] > 0` exactly when
  `localIsInRank bx t col > 0` (`localIsInRank_pos_of_hit` is the converse of
  `localIsInRank_hit`).
- **The `DL:140` value run.** `genK22_dl141_val`: one column of `DL:140`, from a successful run,
  changes only the token cell `is_token_in_rank[t, rankBegin + k]` and count `[tx, k]`, and adds
  `1` to the count exactly when `localIsInRank bx t k > 0`. `genK22_dl140_val` iterates it over the
  columns (`k22_iterScope_range'_post`, the post-condition form of writer 1's
  `Fx.iter_range'_ok`).
- **The token loop.** `genK22_tokBody_val` is one token (`tokA`, then `DL:140`);
  `genK22_tokLoop_counts` iterates it over `stridedTokens tx` (`k22_iterScope_post`) from zero
  counts. The counts stay in `int32` because each is at most the number of tokens seen, below
  `numTokens < 2^31`.

- **The segment and the configuration.** `genK22C_rankSeg_counts`: the rank head `DL:122–125`
  changes only thread-local cells and keeps the counts view's binding (`genK22_rankHead_keep`), so
  the whole segment counts from zero counts at its start. `genK22C_rankSeg_segMem`: the count-2
  step of a thread comes from a successful run of the segment and leaves its memory in the next
  configuration. `genK22C_rankSeg_rowCount`: so that configuration holds the hand counts in the
  thread's row.
- **The row's configuration on the run.** `K22ChainInvW'` is `K22ChainInvW` with a run from the
  configuration `y2` after the count-2 step to the current one (in the count-2 to count-4 clauses,
  and in a fifth clause for every count from 3 on). `genK22C_run_seg2_onRun`: once a thread has
  issued 3 events, `y2` is on the run; §45 gives the 3 events for every thread of a rank CTA once
  one thread has issued 4.

These are partial-correctness statements: they take the successful run that a step of the
generated launch provides. Named: the `int32` dtype of the counts view (`hdt`, as in §44), the
zero counts at the segment's start (the `DL:120` zero, carried across the clear barrier; not done
here), and the segment-start facts `K22SegExtra` and `hfreeH` (the head scalars unbound). -/

/-- UNSIGNED helper (round 25). The `DL:131` loop's memory after `m` slots, with the no-hit zero:
writer 1's `InMem` with `0 < v` exactly when a slot below `m` hits column `e`. -/
def InMemZ (c : Worker) (L : LayoutParams) (bx : Nat) (t : Fin L.numTokens) (g2 : Expr.Frame)
    (rin : Expr.Region) (m : Nat) (σ : DistState) : Prop :=
  (∀ p, p ∉ k22TokLocalW c.storage → σ.cell p = g2.memory.cell p) ∧
  ∀ e < 8, ∃ v : Int, σ.cell (inCell rin e) = .of .int v ∧ 0 ≤ v ∧ v ≤ m ∧
    (0 < v ↔ ∃ j : Fin L.topK, j.val < m ∧ inHit L bx t j e)

/-- A hitting slot makes the hand count positive (the converse of `localIsInRank_hit`). -/
theorem localIsInRank_pos_of_hit {L : LayoutParams} {bx : Nat} {t : Fin L.numTokens} {col : Nat}
    (j : Fin L.topK) (h : inHit L bx t j col) : 0 < L.localIsInRank bx t col := by
  unfold LayoutParams.localIsInRank
  unfold inHit at h
  apply Nat.pos_of_ne_zero
  intro h0
  have := (Finset.sum_eq_zero_iff.1 h0) j (Finset.mem_univ _)
  rw [if_pos h] at this
  exact one_ne_zero this

/-- UNSIGNED helper (round 25, port of writer 1's `genK22_topkBody_ok`). **One slot of the
`DL:131` loop, with the no-hit zero**: `genK22_topkBody_ok` with `InMemZ`, so a column that no
slot so far hits keeps the cleared 0. -/
theorem genK22_topkBody_okZ {c : Worker} {lib : Ops.Library} {L : LayoutParams} {rank : Rank}
    {bx : Nat} {t : Fin L.numTokens} {g2 : Expr.Frame} {rin : Expr.Region}
    (H : K22TopkLoopFrame c L rank bx t g2 rin) (j : Fin L.topK) {σ : DistState}
    (hσ : InMemZ c L bx t g2 rin j.val σ) :
    ∃ g, (stmtsFx c topkBody lib).run (expFrame g2 σ [(`j, .integer j.val)]) = .ok g ∧
      InMemZ c L bx t g2 rin (j.val + 1) g.memory := by
  have htb : topkBody =
      [.assign (.variable `expert_idx) (.call `T.alloc_var [.pos (.string "int32")]),
       .assign (.variable `rank_idx) (.call `T.alloc_var [.pos (.string "int32")]),
       .assign (.index `expert_idx [.atIndex (.integer 0)])
         (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)]),
       .branch guard135
         [.assign (.index `rank_idx [.atIndex (.integer 0)])
            (.binary .sub (.binary .floorDiv (sc `expert_idx) (.ident `experts_per_rank))
              (sc `rank_begin_idx)),
          .update (.index `is_in_rank [.atIndex (sc `rank_idx)]) .add (.integer 1)] []] := rfl
  let f0 := expFrame g2 σ [(`j, .integer j.val)]
  obtain ⟨f1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok c lib H.tid `expert_idx H.allocE f0
  obtain ⟨f1b, e1b, hn1b, hm1b, hfl1b⟩ := stmtFx_var_ok c lib H.tid `rank_idx H.allocR f1
  have hg : ∀ n, (n == `rank_idx) = Bool.false → (n == `expert_idx) = Bool.false →
      (n == `j) = Bool.false → f1b.names.lookup n = g2.names.lookup n := by
    intro n h1 h2 h3
    rw [hn1b, lookup_cons_ne h1, hn1, lookup_cons_ne h2]
    show ((`j, _) :: g2.names).lookup n = _
    rw [lookup_cons_ne h3]
  have hm1b' : f1b.memory = σ := by rw [hm1b, hm1]; rfl
  have hfl1b' : f1b.floats = g2.floats := by rw [hfl1b, hfl1]; rfl
  have hlE : f1b.names.lookup `expert_idx = some (.region (k22Var c `expert_idx)) := by
    rw [hn1b, lookup_cons_ne (by decide), hn1]; simp [List.lookup]
  have hlR : f1b.names.lookup `rank_idx = some (.region (k22Var c `rank_idx)) := by
    rw [hn1b]; simp [List.lookup]
  have hin : K22TopkInput L rank f1b :=
    H.topk.congr (hg _ (by decide) (by decide) (by decide)) (hg _ (by decide) (by decide) (by decide))
      (fun o => by rw [hm1b']; exact hσ.1 _ (topk_not_tokLocal o))
  have hi : f1b.names.lookup `i = some (.integer t.val) := by
    rw [hg _ (by decide) (by decide) (by decide)]; exact H.li
  have hj : f1b.names.lookup `j = some (.integer j.val) := by
    rw [hn1b, lookup_cons_ne (by decide), hn1, lookup_cons_ne (by decide)]
    show ((`j, _) :: g2.names).lookup `j = _
    simp [List.lookup]
  obtain ⟨f2, e2s⟩ := step_sc_store64_ok hlE rfl rfl rfl (eval_topk_read hin t j hi hj)
  obtain ⟨hn2, hv2⟩ := genK22_dl133_value hin t j hi hj hlE rfl rfl rfl e2s
  have mem2 := step_store_frame hlE e2s
  have hfl2 : f2.floats = g2.floats := (step_fields e2s).2.trans hfl1b'
  have hout2 : ∀ p, p ∉ k22TokLocalW c.storage → f2.memory.cell p = g2.memory.cell p := by
    intro p hp
    rw [mem2 p (fun h => hp (k22Var_tokLocal c (by simp [k22TokNames]) p h)), hm1b']
    exact hσ.1 p hp
  have hn2g : ∀ n, (n == `rank_idx) = Bool.false → (n == `expert_idx) = Bool.false →
      (n == `j) = Bool.false → f2.names.lookup n = g2.names.lookup n := fun n h1 h2 h3 => by
    rw [hn2]; exact hg n h1 h2 h3
  have hb2 : Expr.eval f2 (sc `expert_begin) =
      .ok (.integer ((L.rankBegin bx : Int) * L.expertsPerRank)) := by
    obtain ⟨rb, hlb, hWb, hvb⟩ := H.eb
    rw [eval_sc_stable hlb hWb (hn2g _ (by decide) (by decide) (by decide)) hfl2 hout2]; exact hvb
  have he2 : Expr.eval f2 (sc `expert_end) =
      .ok (.integer (((L.rankBegin bx + L.rankCount bx : Nat) : Int) * L.expertsPerRank)) := by
    obtain ⟨re, hle, hWe, hve⟩ := H.ee
    rw [eval_sc_stable hle hWe (hn2g _ (by decide) (by decide) (by decide)) hfl2 hout2]; exact hve
  have hr2 : Expr.eval f2 (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) := by
    obtain ⟨rr, hlr, hWr, hvr⟩ := H.rb
    rw [eval_sc_stable hlr hWr (hn2g _ (by decide) (by decide) (by decide)) hfl2 hout2]; exact hvr
  have hepr2 : f2.names.lookup `experts_per_rank = some (.integer L.expertsPerRank) := by
    rw [hn2g _ (by decide) (by decide) (by decide)]; exact H.epr
  have hgd := eval_guard135 hb2 hv2 he2
  have e2 : (stmtFx c (.assign (.index `expert_idx [.atIndex (.integer 0)])
      (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)])) lib).run f1b = .ok f2 := by
    simp only [stmtFx, stepFx]; exact e2s
  have hcell2 : ∀ e, f2.memory.cell (inCell rin e) = σ.cell (inCell rin e) := by
    intro e; rw [mem2 _ (H.inOutE e), hm1b']
  have hrin2 : f2.names.lookup `is_in_rank = some (.region rin) := by
    rw [hn2g _ (by decide) (by decide) (by decide)]; exact H.inr
  set V := L.topkIdx t j with hVd
  have hV32 := hin.int32 t j
  by_cases hG : (L.rankBegin bx : Int) * L.expertsPerRank ≤ V ∧
      V < ((L.rankBegin bx + L.rankCount bx : Nat) : Int) * L.expertsPerRank
  · -- the guard holds: `DL:136` and `DL:138` run
    have hE : 0 < L.expertsPerRank := Nat.pos_of_ne_zero fun h0 => by
      rw [h0] at hG; simp only [Nat.cast_zero, mul_zero] at hG; omega
    have hP : (0 : Int) ≤ (L.rankBegin bx : Int) * L.expertsPerRank := by positivity
    have hV0 : 0 ≤ V := le_trans hP hG.1
    have hrc := rankCol_eq (V := V) (rc := ((L.rankCount bx : Nat) : Int)) (n := V.toNat)
      (Int.toNat_of_nonneg hV0).symm rfl rfl hE hG.1 (by push_cast at hG ⊢; exact hG.2)
    obtain ⟨hcolv, hcol8, -⟩ := hrc
    set a := V.toNat / L.expertsPerRank - L.rankBegin bx with had
    rw [Int.toNat_natCast] at hcol8
    have ha8 : a < 8 := lt_of_lt_of_le hcol8 H.h8
    have h136 := eval_rankIdx136 hv2 hepr2 hr2 ⟨hV0, hV32.2⟩ (by exact_mod_cast hE) ⟨by positivity, hG.1⟩
    rw [hcolv] at h136
    have hlR2 : f2.names.lookup `rank_idx = some (.region (k22Var c `rank_idx)) := by
      rw [hn2]; exact hlR
    obtain ⟨f3, e3s⟩ := step_sc_store_ok hlR2 rfl rfl rfl h136
    obtain ⟨hn3, hv3⟩ := eval_sc_store hlR2 rfl rfl rfl h136 ⟨by omega, by omega⟩ e3s
    have mem3 := step_store_frame hlR2 e3s
    have hrin3 : f3.names.lookup `is_in_rank = some (.region rin) := by rw [hn3]; exact hrin2
    obtain ⟨v, hv, hv0, hvm, -⟩ := hσ.2 a ha8
    have hc3 : f3.memory.cell (inCell rin a) = .of .int v := by
      rw [mem3 _ (H.inOutR a), hcell2]; exact hv
    have hvj : v + 1 < 2^31 := by have := j.isLt; have := H.bound; omega
    have e4 := step_inc1_ok hrin3 H.inax H.ind H.in64 hv3 ha8 hc3 ⟨by omega, hvj⟩
    let Wf : Expr.Frame := { f3 with memory := f3.memory.putCell (inCell rin a) (.of .int (v + 1)) }
    have e3 : (stmtFx c (.assign (.index `rank_idx [.atIndex (.integer 0)])
        (.binary .sub (.binary .floorDiv (sc `expert_idx) (.ident `experts_per_rank))
          (sc `rank_begin_idx))) lib).run f2 = .ok f3 := by
      simp only [stmtFx, stepFx]; exact e3s
    have e4s : (stmtFx c (.update (.index `is_in_rank [.atIndex (sc `rank_idx)]) .add (.integer 1))
        lib).run f3 = .ok Wf := by
      simp only [stmtFx, stepFx]; exact e4
    have eb : (stmtFx c (.branch guard135
        [.assign (.index `rank_idx [.atIndex (.integer 0)])
            (.binary .sub (.binary .floorDiv (sc `expert_idx) (.ident `experts_per_rank))
              (sc `rank_begin_idx)),
          .update (.index `is_in_rank [.atIndex (sc `rank_idx)]) .add (.integer 1)] []) lib).run f2 =
        .ok Wf := by
      rw [stmtFx_branch_run (cond := guard135) c lib hgd, decide_eq_true hG.1, decide_eq_true hG.2]
      show (stmtsFx c [_, _] lib).run f2 = _
      rw [stmtsFx_cons_ok c lib e3, stmtsFx_cons_ok c lib e4s]
      rfl
    refine ⟨Wf, ?_, ?_, fun e he => ?_⟩
    · rw [htb, stmtsFx_cons_ok c lib e1, stmtsFx_cons_ok c lib e1b, stmtsFx_cons_ok c lib e2,
        stmtsFx_cons_ok c lib eb]
      rfl
    · intro p hp
      show (f3.memory.putCell _ _).cell p = _
      rw [DistState.cell_putCell_ne _ (fun h => hp (by rw [h]; exact H.inW _ ⟨rfl, rfl⟩)),
        mem3 p (fun h => hp (k22Var_tokLocal c (by simp [k22TokNames]) p h))]
      exact hout2 p hp
    · by_cases hee : e = a
      · subst hee
        exact ⟨v + 1, by simp [Wf], by omega, by push_cast; omega,
          ⟨fun _ => ⟨j, by omega, inHit_iff.2 ⟨hG, had.symm⟩⟩, fun _ => by omega⟩⟩
      · obtain ⟨w, hw, hw0, hwm, hwp⟩ := hσ.2 e he
        refine ⟨w, ?_, hw0, by push_cast; omega,
          hwp.trans ⟨fun ⟨j', hj', hh⟩ => ⟨j', by omega, hh⟩, fun ⟨j', hj', hh⟩ => ?_⟩⟩
        · show (f3.memory.putCell _ _).cell _ = _
          rw [DistState.cell_putCell_ne _ ?_, mem3 _ (H.inOutR e), hcell2]
          · exact hw
          · intro h
            have := congrArg Addr.offset h
            simp [inCell] at this
            exact hee this
        · rcases Nat.lt_or_ge j'.val j.val with hlt | hge
          · exact ⟨j', hlt, hh⟩
          · have hjj : j' = j := Fin.ext (by omega)
            subst hjj
            exact absurd ((inHit_iff.1 hh).2.symm.trans had.symm) hee
  · -- the guard fails
    have hF : (decide ((L.rankBegin bx : Int) * L.expertsPerRank ≤ V) &&
        decide (V < ((L.rankBegin bx + L.rankCount bx : Nat) : Int) * L.expertsPerRank)) = Bool.false := by
      by_cases h1 : (L.rankBegin bx : Int) * L.expertsPerRank ≤ V
      · have h2 : ¬ V < ((L.rankBegin bx + L.rankCount bx : Nat) : Int) * L.expertsPerRank :=
          fun h2 => hG ⟨h1, h2⟩
        rw [decide_eq_true h1, decide_eq_false h2]; rfl
      · rw [decide_eq_false h1]; rfl
    have eb : (stmtFx c (.branch guard135
        [.assign (.index `rank_idx [.atIndex (.integer 0)])
            (.binary .sub (.binary .floorDiv (sc `expert_idx) (.ident `experts_per_rank))
              (sc `rank_begin_idx)),
          .update (.index `is_in_rank [.atIndex (sc `rank_idx)]) .add (.integer 1)] []) lib).run f2 =
        .ok f2 := by
      rw [stmtFx_branch_run (cond := guard135) c lib hgd, hF]; rfl
    refine ⟨f2, ?_, hout2, fun e he => ?_⟩
    · rw [htb, stmtsFx_cons_ok c lib e1, stmtsFx_cons_ok c lib e1b, stmtsFx_cons_ok c lib e2,
        stmtsFx_cons_ok c lib eb]
      rfl
    · obtain ⟨w, hw, hw0, hwm, hwp⟩ := hσ.2 e he
      refine ⟨w, by rw [hcell2]; exact hw, hw0, by push_cast; omega,
        hwp.trans ⟨fun ⟨j', hj', hh⟩ => ⟨j', by omega, hh⟩, fun ⟨j', hj', hh⟩ => ?_⟩⟩
      rcases Nat.lt_or_ge j'.val j.val with hlt | hge
      · exact ⟨j', hlt, hh⟩
      · have hjj : j' = j := Fin.ext (by omega)
        subst hjj
        exact absurd (inHit_iff.1 hh).1 hG


open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 25). **The `DL:131` loop with the no-hit zero**: `genK22_topkLoop_ok`
with `InMemZ`. -/
theorem genK22_topkLoop_okZ {c : Worker} {lib : Ops.Library} {L : LayoutParams} {rank : Rank}
    {bx : Nat} {t : Fin L.numTokens} {g2 : Expr.Frame} {rin : Expr.Region}
    (H : K22TopkLoopFrame c L rank bx t g2 rin) (h0 : InMemZ c L bx t g2 rin 0 g2.memory) :
    ∃ σ', (stmtFx c (.loop [`j] `T.serial [.pos (.ident `num_topk)] topkBody) lib).run g2 =
        .ok (expFrame g2 σ' []) ∧ InMemZ c L bx t g2 rin L.topK σ' := by
  have hK := H.topk.2.1
  have hz : intBound g2 (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hKb : intBound g2 (.ident `num_topk) = .ok L.topK := by
    simp [intBound, eval_ident hK, bind, Except.bind, pure, Except.pure]
  have h1 : intBound g2 (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hplan : loopPlan g2 ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], topkBody⟩ =
      .ok ((List.range L.topK).map fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ H.fj hz hKb h1 topkBody]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  rw [stmtFx_loop_run c lib topkLoop_form g2, hplan, bind_ok_eq, List.range_eq_range']
  obtain ⟨g, hg, hI⟩ := Fx.iter_range'_ok (fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))])
    (fun b => Fx.scope b (stmtsFx c topkBody lib))
    (fun n g => ∃ σ', g = expFrame g2 σ' [] ∧ InMemZ c L bx t g2 rin n σ') L.topK
    (fun m g hm hg => by
      obtain ⟨σ', rfl, hσ'⟩ := hg
      obtain ⟨g', hg', hI'⟩ := genK22_topkBody_okZ (lib := lib) H ⟨m, hm⟩ hσ'
      refine ⟨_, ?_, g'.memory, rfl, hI'⟩
      rw [scope_expFrame]
      simp only [zero_add, List.append_nil]
      rw [hg', bind_ok_eq])
    L.topK 0 g2 (by simp) ⟨g2.memory, rfl, h0⟩
  obtain ⟨σ', rfl, hσ'⟩ := hI
  exact ⟨σ', hg, by simpa using hσ'⟩


/-- UNSIGNED helper (round 25). **`DL:128–138` with the sign of every `is_in_rank` cell**:
`genK22_tokA_inRankPos` with `InMemZ`. From a `K22BodyInvT` frame, `tokA` runs; afterwards every
name but `is_in_rank` is bound as before, memory outside the body's local cells is the frame's,
and `is_in_rank` is bound to a local view whose cell `col < rankCount` holds a value `v` with
`0 < v` exactly when the hand count `localIsInRank bx t col` is positive. -/
theorem genK22_tokA_inRankIff (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (W : Set Addr) (c : Worker) {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (h8 : L.ranksPerSM ≤ 8) (hW : k22TokLocalW c.storage ⊆ W) (f : Expr.Frame)
    (hf : K22BodyInvT L rank bx tx t.val W f) :
    ∃ g, (stmtsFx c tokA (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g ∧
      (∀ n, (n == `is_in_rank) = Bool.false → g.names.lookup n = f.names.lookup n) ∧
      (∀ p, p ∉ k22TokLocalW c.storage → g.memory.cell p = f.memory.cell p) ∧
      ∃ rin, g.names.lookup `is_in_rank = some (.region rin) ∧
        (∀ p ∈ regionSet rin, p ∈ k22TokLocalW c.storage) ∧
        ∀ col, col < L.rankCount bx → ∃ v : Int,
          Expr.eval g (.index `is_in_rank [.atIndex (.integer col)]) = .ok (.integer v) ∧
          (0 < v ↔ 0 < L.localIsInRank bx t col) := by
  set lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  obtain ⟨⟨⟨hB, hi, hj⟩, -⟩, hX⟩ := hf
  obtain ⟨g2, h2, hn2, hfx2, hfl2, hz2, hk2⟩ := genK22_tokA2_ok c hag hctx hk8 f
  set rin := k22View c.storage c.cta c.tid isInRankAlloc [8] with hrin
  have hcells : ∀ p, p ∉ k22TokLocalW c.storage → g2.memory.cell p = f.memory.cell p :=
    fun p hp => hk2 p (fun h => hp (isInRank_tokLocal c p (cells_regionSet h)))
  have hl2 : ∀ n, (n == `is_in_rank) = Bool.false → g2.names.lookup n = f.names.lookup n := by
    intro n hn; rw [hn2]; exact lookup_cons_ne hn
  have hout : ∀ {r : Expr.Region}, (∀ p ∈ regionSet r, p ∉ W) →
      ∀ p ∈ regionSet r, p ∉ k22TokLocalW c.storage := fun hr p hp hp' => hr p hp (hW hp')
  have hreg : ∀ e, inCell rin e ∈ regionSet rin := fun _ => ⟨rfl, rfl⟩
  have H : K22TopkLoopFrame c L rank bx t g2 rin := by
    refine ⟨hX.topk.congr (hl2 _ (by decide)) (hl2 _ (by decide))
        (fun o => hcells _ (topk_not_tokLocal o)), by rw [hl2 _ (by decide)]; exact hi,
      by rw [hfx2]; simpa [List.contains_cons, isInRankAlloc] using hj, by rw [hctx]; rfl, by rw [hctx]; rfl,
      by rw [worker_tid_of_agent hag]; rfl, by rw [hl2 _ (by decide)]; exact hX.epr, ?_, ?_, ?_,
      by rw [hn2]; simp [List.lookup, isInRankAlloc], rfl, rfl, rfl, isInRank_tokLocal c, ?_, ?_,
      (L.rankCount_le_ranksPerSM bx).trans h8, hX.bound⟩
    · obtain ⟨r, hl, hrW, hv⟩ := hX.eb
      refine ⟨r, by rw [hl2 _ (by decide)]; exact hl, hout hrW, ?_⟩
      rw [eval_sc_stable hl (hout hrW) (hl2 _ (by decide)) hfl2 hcells]; exact hv
    · obtain ⟨r, hl, hrW, hv⟩ := hX.ee
      refine ⟨r, by rw [hl2 _ (by decide)]; exact hl, hout hrW, ?_⟩
      rw [eval_sc_stable hl (hout hrW) (hl2 _ (by decide)) hfl2 hcells]; exact hv
    · obtain ⟨r, hl, hrW, hv⟩ := hB.rb
      refine ⟨r, by rw [hl2 _ (by decide)]; exact hl, hout hrW, ?_⟩
      rw [eval_sc_stable hl (hout hrW) (hl2 _ (by decide)) hfl2 hcells]; exact hv
    · rintro e ⟨-, hr⟩
      simp [inCell, rin, k22View, k22Var, isInRankAlloc] at hr
      exact hst.1 hr
    · rintro e ⟨-, hr⟩
      simp [inCell, rin, k22View, k22Var, isInRankAlloc] at hr
      exact hst.2 hr
  have h0 : InMemZ c L bx t g2 rin 0 g2.memory :=
    ⟨fun _ _ => rfl, fun e he => ⟨0, hz2 _ (inCell_mem_cells rfl he), le_rfl, by simp,
      ⟨fun h => absurd h (lt_irrefl 0), fun ⟨_, hj0, _⟩ => absurd hj0 (Nat.not_lt_zero _)⟩⟩⟩
  obtain ⟨σ', hl, hσ'⟩ := genK22_topkLoop_okZ (lib := lib) H h0
  have htok : tokA = tokA.take 2 ++ [.loop [`j] `T.serial [.pos (.ident `num_topk)] topkBody] := by
    rw [tokA_eq]; rfl
  refine ⟨expFrame g2 σ' [], ?_, fun n hn => hl2 n hn, fun p hp => (hσ'.1 p hp).trans (hcells p hp),
    rin, H.inr, isInRank_tokLocal c, fun col hc => ?_⟩
  · rw [htok, stmtsFx_append_run, h2, bind_ok_eq, stmtsFx_cons_ok c lib hl]
    rfl
  · have hc8 : col < 8 := lt_of_lt_of_le hc H.h8
    obtain ⟨v, hv, hv0, hvm, hvp⟩ := hσ'.2 col hc8
    have hcol : Expr.eval (expFrame g2 σ' []) (.integer col) = .ok (.integer col) := by
      have h31 : col < 2147483648 := by omega
      simp [Expr.eval, h31, pure, Except.pure]
      try rfl
    refine ⟨v, eval_index1 H.inr H.inax H.ind H.in64 hcol hc8 hv ⟨by omega, ?_⟩,
      hvp.trans ⟨fun ⟨j, _, hj⟩ => localIsInRank_pos_of_hit j hj,
        fun hpos => let ⟨j, hj⟩ := localIsInRank_hit hpos; ⟨j, j.isLt, hj⟩⟩⟩
    have := H.bound; omega

/-- `Fx.seq` succeeds only when both parts do. -/
theorem k22_seq_ok {a b : Fx} {f g : Expr.Frame} (h : (Fx.seq a b).run f = .ok g) :
    ∃ g', a.run f = .ok g' ∧ b.run g' = .ok g := by
  simp only [Fx.seq] at h
  cases ha : a.run f with
  | error e => rw [ha] at h; simp [bind, Except.bind] at h
  | ok g' => rw [ha] at h; exact ⟨g', rfl, h⟩

/-- UNSIGNED helper (round 25). **Iterations over `range' m n`, post-condition form**: every
successful run of the scoped iterations from `expFrame g1 σ []` ends at `expFrame g1 σ' []` with
the invariant at `m + n`, when each body run at index `m' < M` keeps it. -/
theorem k22_iterScope_range'_post (body : Fx) (g1 : Expr.Frame)
    (bnd : Nat → List (Name × Expr.Scalar)) (I : Nat → DistState → Prop) (M : Nat)
    (hk : ∀ m σ G, m < M → I m σ → body.run (expFrame g1 σ (bnd m)) = .ok G → I (m + 1) G.memory) :
    ∀ (n m : Nat) (σ : DistState) (g : Expr.Frame), m + n ≤ M → I m σ →
      (Fx.iter (fun b => Fx.scope b body) ((List.range' m n).map bnd)).run (expFrame g1 σ []) =
        .ok g → ∃ σ', g = expFrame g1 σ' [] ∧ I (m + n) σ'
  | 0, m, σ, g, _, hI, hr => by
    simp only [List.range'_zero, List.map_nil, Fx.iter, Fx.ok, Except.ok.injEq] at hr
    exact ⟨σ, hr.symm, by simpa using hI⟩
  | n + 1, m, σ, g, hm, hI, hr => by
    rw [List.range'_succ, List.map_cons] at hr
    obtain ⟨g', h1, h2⟩ := k22_seq_ok (a := Fx.scope (bnd m) body)
      (b := Fx.iter (fun b => Fx.scope b body) ((List.range' (m + 1) n).map bnd)) hr
    rw [scope_expFrame, List.append_nil] at h1
    cases hb : body.run (expFrame g1 σ (bnd m)) with
    | error e => rw [hb] at h1; simp [bind, Except.bind] at h1
    | ok G =>
      rw [hb] at h1
      simp only [bind, Except.bind, Except.ok.injEq] at h1
      subst h1
      obtain ⟨σ', hg, hI'⟩ := k22_iterScope_range'_post body g1 bnd I M hk n (m + 1) G.memory g
        (by omega) (hk m σ G (by omega) hI hb) h2
      exact ⟨σ', hg, by rwa [show m + (n + 1) = m + 1 + n by omega]⟩

/-- UNSIGNED helper (round 25). **Iterations over a list, post-condition form**, with the
invariant on the processed prefix of `ts`. -/
theorem k22_iterScope_post {α : Type} (body : Fx) (g1 : Expr.Frame)
    (bnd : α → List (Name × Expr.Scalar)) (I : List α → DistState → Prop) (ts : List α)
    (hk : ∀ pre x rest σ G, pre ++ x :: rest = ts → I pre σ →
      body.run (expFrame g1 σ (bnd x)) = .ok G → I (pre ++ [x]) G.memory) :
    ∀ (rest pre : List α) (σ : DistState) (g : Expr.Frame), pre ++ rest = ts → I pre σ →
      (Fx.iter (fun b => Fx.scope b body) (rest.map bnd)).run (expFrame g1 σ []) = .ok g →
      ∃ σ', g = expFrame g1 σ' [] ∧ I ts σ'
  | [], pre, σ, g, he, hI, hr => by
    simp only [List.append_nil] at he
    subst he
    simp only [List.map_nil, Fx.iter, Fx.ok, Except.ok.injEq] at hr
    exact ⟨σ, hr.symm, hI⟩
  | x :: rest, pre, σ, g, he, hI, hr => by
    rw [List.map_cons] at hr
    obtain ⟨g', h1, h2⟩ := k22_seq_ok (a := Fx.scope (bnd x) body)
      (b := Fx.iter (fun b => Fx.scope b body) (rest.map bnd)) hr
    rw [scope_expFrame, List.append_nil] at h1
    cases hb : body.run (expFrame g1 σ (bnd x)) with
    | error e => rw [hb] at h1; simp [bind, Except.bind] at h1
    | ok G =>
      rw [hb] at h1
      simp only [bind, Except.bind, Except.ok.injEq] at h1
      subst h1
      exact k22_iterScope_post body g1 bnd I ts hk rest (pre ++ [x]) G.memory g
        (by rw [← he]; simp) (hk pre x rest σ G he hI hb) h2

/-- At a `K22ColInv` frame, `j - rank_begin_idx[0]` is the column. -/
theorem k22ColInv_colEval {L : LayoutParams} {rank : Rank} {bx tx t col : Nat} {W : Set Addr}
    {f : Expr.Frame} (hf : K22ColInv L rank bx tx t col W f) (hc : col < 8) :
    Expr.eval f (.binary .sub (.ident `j) (sc `rank_begin_idx)) = .ok (.integer (col : Int)) := by
  obtain ⟨⟨-, -, -, ⟨r4, h4, -, h4e⟩, -⟩, -, hj⟩ := hf
  have hsub := eval_sub_int (eval_ident hj) h4e (by push_cast; omega)
  rw [hsub]; congr 2; push_cast; ring

/-- The body's local cells are neither token cells nor rank counts cells. -/
theorem k22TokLocalW_not_V {L : LayoutParams} {rank : Rank} {bx t tx : Nat}
    {storage : Name → String} {p : Addr} (hp : p ∈ k22TokLocalW storage) :
    p ∉ k22TokW L rank bx t ∪ k22ShW L rank bx tx := by
  obtain ⟨⟨c, t', hs⟩, -⟩ := hp
  rintro (⟨col, -, rfl⟩ | ⟨col, -, rfl⟩) <;>
    rw [(k22φ_space_region L _).1] at hs <;>
    simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at hs

theorem k22φ_tok_ne_shRank (L : LayoutParams) (rank : Rank) (t j bx tx col : Nat) :
    k22φ L (Layout.isTokenInRankAddr rank t j) ≠ k22φ L (Layout.shRankAddr rank bx tx col) := by
  intro h
  have := congrArg Addr.space h
  rw [(k22φ_space_region L _).1, (k22φ_space_region L _).1] at this
  simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at this

/-- UNSIGNED helper (round 25). **One column of `DL:140`, value form.** At column `k` of token `t`,
from a frame `f0` with the carried facts and the `is_in_rank` value `v` of column `k` (positive
exactly when `localIsInRank bx t k` is), a successful run of the `DL:141` branch from `f0` with
`j = rankBegin + k` and memory `σ` (equal to `f0`'s outside the token and count cells) changes
only the token cell and count `[tx, k]`, and adds `1` to the count exactly when
`localIsInRank bx t k > 0`. -/
theorem genK22_dl141_val (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens) (k : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hk : k < L.rankCount bx)
    (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W) {f0 : Expr.Frame}
    (hB : K22Base L rank bx tx W f0) (hi : f0.names.lookup `i = some (.integer t.val))
    {rin : Expr.Region} (hrl : f0.names.lookup `is_in_rank = some (.region rin))
    (hrW : ∀ p ∈ regionSet rin, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) {v : Int}
    (hv : Expr.eval f0 (.index `is_in_rank [.atIndex (.integer k)]) = .ok (.integer v))
    (hiff : 0 < v ↔ 0 < L.localIsInRank bx t k)
    (hdt : ∀ rsh, f0.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false) {σ : DistState}
    (hσ : ∀ p, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx → σ.cell p = f0.memory.cell p)
    {G : Expr.Frame}
    (hrun : (stmtsFx c [.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]]
      lib).run (expFrame f0 σ [(`j, .integer ((L.rankBegin bx + k : Nat) : Int))]) = .ok G) :
    (∀ p, p ≠ k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + k)) →
      p ≠ k22φ L (Layout.shRankAddr rank bx tx k) → G.memory.cell p = σ.cell p) ∧
    ∀ w : Int, σ.cell (k22φ L (Layout.shRankAddr rank bx tx k)) = .of .int w → -2^31 ≤ w →
      w + 1 < 2^31 → G.memory.cell (k22φ L (Layout.shRankAddr rank bx tx k)) =
        .of .int (w + if 0 < L.localIsInRank bx t k then 1 else 0) := by
  set F := expFrame f0 σ [(`j, .integer ((L.rankBegin bx + k : Nat) : Int))] with hF
  have hFn : ∀ n, (n == `j) = Bool.false → F.names.lookup n = f0.names.lookup n :=
    fun n hn => lookup_cons_ne hn
  have hmF : ∀ p, p ∉ W → F.memory.cell p = f0.memory.cell p := fun p hp => hσ p (fun h => hp (hV h))
  have hCI : K22ColInv L rank bx tx t.val k W F := by
    refine ⟨hB.stable (fun n hn => hFn n ?_) rfl hmF, (hFn _ (by decide)).trans hi, ?_⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> decide
    · show ((`j, _) :: f0.names).lookup `j = _
      simp [List.lookup]
  have hc8 : k < 8 := lt_of_lt_of_le hk ((L.rankCount_le_ranksPerSM bx).trans h8)
  have hcolF := k22ColInv_colEval hCI hc8
  have hvF : Expr.eval F (.index `is_in_rank [.atIndex (.integer k)]) = .ok (.integer v) := by
    rw [eval_idx_stable (by omega) hrl hrW (hFn _ (by decide)) rfl hσ]; exact hv
  have hgd := eval_guard141 hcolF (by omega) hvF
  obtain ⟨G1, h1, h1'⟩ := k22_seq_ok hrun
  simp only [stmtsFx, Fx.ok, Except.ok.injEq] at h1'
  subst h1'
  rw [stmtFx_branch_run c lib hgd] at h1
  obtain ⟨rt, hrt, hbt, haxt⟩ := hCI.1.tok
  have hne := k22φ_tok_ne_shRank L rank t.val (L.rankBegin bx + k) bx tx k
  have step142 : ∀ b G', (stmtFx c (dl142Stmt b) lib).run F = .ok G' →
      Expr.step F (dl142Stmt b) = .ok G' ∧
        ∀ p, p ≠ k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + k)) →
          G'.memory.cell p = F.memory.cell p := by
    intro b G' h
    refine ⟨h, fun p hp => (stepFx_sound c _).frame F G' h p ?_⟩
    show p ∉ Expr.stepWrites F (dl142Stmt b)
    rw [genK22_dl142_k22φ L F rank t (L.rankBegin bx + k) L.numTokens rt hrt hbt haxt
      (eval_ident hCI.2.1) (eval_ident hCI.2.2) t.isLt (L.rankBegin_add_lt_numRanks hk) b]
    exact hp
  by_cases hpos : 0 < v
  · rw [decide_eq_true hpos] at h1
    simp only [↓reduceIte] at h1
    obtain ⟨F1, e1, e1'⟩ := k22_seq_ok h1
    obtain ⟨F2, e2, e2'⟩ := k22_seq_ok e1'
    simp only [stmtsFx, Fx.ok, Except.ok.injEq] at e2'
    subst e2'
    obtain ⟨s1, m1⟩ := step142 _ _ e1
    have hn1 := step_store_names s1
    have hCI1 : K22ColInv L rank bx tx t.val k W F1 :=
      hCI.step hV s1 hn1 (fun p hp => m1 p (fun h => hp (.inl ⟨k, hk, h⟩)))
    obtain ⟨rs, hrs, hbs, haxs⟩ := hCI1.1.sh
    have hcol1 := k22ColInv_colEval hCI1 hc8
    have hwr143 := genK22_dl143_k22φ L F1 rank bx tx k rs hrs hbs haxs (eval_ident hCI1.1.tx) hcol1
      htx hc8
    have s2 : Expr.step F1 dl143Stmt = .ok F2 := e2
    refine ⟨fun p hp1 hp2 => ?_, fun w hw hw0 hw1 => ?_⟩
    · rw [(stepFx_sound c _).frame F1 F2 e2 p
        (by show p ∉ Expr.stepWrites F1 dl143Stmt; rw [hwr143]; exact hp2), m1 p hp1]
      rfl
    · have hdt' := hdt rs (by rw [← hFn _ (by decide), ← hn1]; exact hrs)
      have hc : F1.memory.cell { rs.base with offset := rs.base.offset + tx * 8 + k } =
          .of .int w := by
        have ha : ({ rs.base with offset := rs.base.offset + tx * 8 + k } : Addr) =
            k22φ L (Layout.shRankAddr rank bx tx k) := rowCell8_shRank hbs L tx k
        rw [ha, m1 _ hne.symm]; exact hw
      have e3 : Expr.step F1 dl143Stmt = _ :=
        step_inc_ok hrs haxs hdt'.1 hdt'.2 (eval_ident hCI1.1.tx) hcol1 htx hc8 hc ⟨hw0, hw1⟩
      rw [s2] at e3
      cases e3
      rw [if_pos (hiff.1 hpos), ← rowCell8_shRank hbs L tx k]
      exact DistState.cell_putCell _ _ _
  · rw [decide_eq_false hpos] at h1
    simp only [Bool.false_eq_true, ↓reduceIte] at h1
    obtain ⟨F1, e1, e1'⟩ := k22_seq_ok h1
    simp only [stmtsFx, Fx.ok, Except.ok.injEq] at e1'
    subst e1'
    obtain ⟨-, m1⟩ := step142 _ _ e1
    refine ⟨fun p hp1 _ => m1 p hp1, fun w hw _ _ => ?_⟩
    rw [if_neg (fun h => hpos (hiff.2 h)), add_zero, m1 _ hne.symm]
    exact hw

/-- UNSIGNED helper (round 25). **`DL:140–145`, value form.** For token `t` of thread `tx`, from a
frame with the carried facts, `i = t`, `j` free and `is_in_rank` values whose sign is the hand
count's, every successful run of `DL:140` keeps every cell outside the token and count cells, and
adds `1` to count `[tx, col]` exactly when `localIsInRank bx t col > 0`, for every
`col < rankCount`. -/
theorem genK22_dl140_val (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W) {f0 : Expr.Frame}
    (hB : K22Base L rank bx tx W f0) (hi : f0.names.lookup `i = some (.integer t.val))
    (hjf : f0.fixed.contains `j = Bool.false)
    {rin : Expr.Region} (hrl : f0.names.lookup `is_in_rank = some (.region rin))
    (hrW : ∀ p ∈ regionSet rin, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx)
    (hin : ∀ col, col < L.rankCount bx → ∃ v : Int,
      Expr.eval f0 (.index `is_in_rank [.atIndex (.integer col)]) = .ok (.integer v) ∧
      (0 < v ↔ 0 < L.localIsInRank bx t col))
    (hdt : ∀ rsh, f0.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    {g : Expr.Frame} (hrun : (stmtFx c dl140Stmt lib).run f0 = .ok g) :
    (∀ p, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx → g.memory.cell p = f0.memory.cell p) ∧
    ∀ col, col < L.rankCount bx → ∀ w : Int,
      f0.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int w → -2^31 ≤ w →
      w + 1 < 2^31 → g.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) =
        .of .int (w + if 0 < L.localIsInRank bx t col then 1 else 0) := by
  obtain ⟨r4, h4, -, h4e⟩ := hB.rb
  obtain ⟨r5, h5, -, h5e⟩ := hB.re
  unfold dl140Stmt at hrun
  rw [stmtFx_loop_run c lib dl140_loopForm f0, genK22_dl140_plan hjf h4e h5e, bind_ok_eq,
    List.range_eq_range'] at hrun
  let I : Nat → DistState → Prop := fun m σ =>
    (∀ p, p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx → σ.cell p = f0.memory.cell p) ∧
    (∀ col, col < L.rankCount bx → m ≤ col → σ.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = f0.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col))) ∧
    ∀ col, col < m → ∀ w : Int, f0.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int w → -2^31 ≤ w →
      w + 1 < 2^31 → σ.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int (w + if 0 < L.localIsInRank bx t col then 1 else 0)
  have hk : ∀ m σ G, m < L.rankCount bx → I m σ →
      (stmtsFx c [.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]] lib).run
        (expFrame f0 σ [(`j, .integer ((L.rankBegin bx + m : Nat) : Int))]) = .ok G →
      I (m + 1) G.memory := by
    intro m σ G hm hI hG
    obtain ⟨v, hv, hiff⟩ := hin m hm
    obtain ⟨ha, hb⟩ := genK22_dl141_val L rank bx tx t m W c lib htx h8 hm hV hB hi hrl hrW hv
      hiff hdt hI.1 hG
    have htokV : k22φ L (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + m)) ∈
        k22TokW L rank bx t.val ∪ k22ShW L rank bx tx :=
      .inl ⟨m, hm, rfl⟩
    have hshV : k22φ L (Layout.shRankAddr rank bx tx m) ∈
        k22TokW L rank bx t.val ∪ k22ShW L rank bx tx := .inr ⟨m, hm, rfl⟩
    have hc8 : ∀ col, col < L.rankCount bx → col < 8 := fun col hc =>
      lt_of_lt_of_le hc ((L.rankCount_le_ranksPerSM bx).trans h8)
    have hshne : ∀ col, col < L.rankCount bx → col ≠ m → k22φ L (Layout.shRankAddr rank bx tx col) ≠ k22φ L (Layout.shRankAddr rank bx tx m) := fun col hc hne h =>
      hne (k22φ_shRank_inj (hc8 col hc) (hc8 m hm) h).2.2
    refine ⟨fun p hp => ?_, fun col hc hle => ?_, fun col hc w hw hw0 hw1 => ?_⟩
    · rw [ha p (fun h => hp (h ▸ htokV)) (fun h => hp (h ▸ hshV))]; exact hI.1 p hp
    · rw [ha _ (k22φ_tok_ne_shRank L rank t.val _ bx tx col).symm (hshne col hc (by omega))]
      exact hI.2.1 col hc (by omega)
    · by_cases hcm : col = m
      · subst hcm
        exact hb w ((hI.2.1 col hm le_rfl).trans hw) hw0 hw1
      · rw [ha _ (k22φ_tok_ne_shRank L rank t.val _ bx tx col).symm (hshne col (by omega) hcm)]
        exact hI.2.2 col (by omega) w hw hw0 hw1
  obtain ⟨σ', hg, hI⟩ := k22_iterScope_range'_post _ f0 _ I (L.rankCount bx) hk (L.rankCount bx) 0
    f0.memory g (by omega) ⟨fun _ _ => rfl, fun _ _ _ => rfl, fun col hc => absurd hc (by omega)⟩
    hrun
  subst hg
  exact ⟨hI.1, fun col hc => hI.2.2 col (by omega)⟩

/-- UNSIGNED helper (round 25). **One token of `DL:127`, value form**: `tokA`, then `DL:140`, from a
`K22BodyInvT` frame inside `k22TokLoopW2`. Every successful run keeps every cell outside the body's
local cells and the token's token and count cells, and adds `1` to count `[tx, col]` exactly when
`localIsInRank bx t col > 0`. -/
theorem genK22_tokBody_val (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (c : Worker) {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (ht : t ∈ L.stridedTokens tx) {F : Expr.Frame}
    (hF : K22BodyInvT L rank bx tx t.val (k22TokLoopW2 L rank bx tx c.storage) F)
    (hdt : ∀ rsh, F.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false) {G : Expr.Frame}
    (hrun : (stmtsFx c (tokA ++ [dl140Stmt])
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run F = .ok G) :
    (∀ p, p ∉ k22TokLocalW c.storage → p ∉ k22TokW L rank bx t.val ∪ k22ShW L rank bx tx →
      G.memory.cell p = F.memory.cell p) ∧
    ∀ col, col < L.rankCount bx → ∀ w : Int,
      F.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int w → -2^31 ≤ w →
      w + 1 < 2^31 → G.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) =
        .of .int (w + if 0 < L.localIsInRank bx t col then 1 else 0) := by
  set lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  set W := k22TokLoopW2 L rank bx tx c.storage
  have hW : k22TokLocalW c.storage ⊆ W := fun p hp => .inl (.inl hp)
  have hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W :=
    Set.union_subset (fun p hp => .inl (.inr ⟨t, ht, hp⟩)) fun p hp => .inr hp
  rw [stmtsFx_append_run] at hrun
  cases hA : (stmtsFx c tokA lib).run F with
  | error e => rw [hA] at hrun; simp [bind, Except.bind] at hrun
  | ok G1 =>
    rw [hA, bind_ok_eq] at hrun
    obtain ⟨G1', hA', hnames, hmem, rin, hrl, hrloc, hin⟩ :=
      genK22_tokA_inRankIff L rank bx tx t W c hag hctx hk8 hst h8 hW F hF
    rw [hA] at hA'
    cases hA'
    have hE : ∀ s ∈ tokA, Fx.Framed (K22BodyInvT L rank bx tx t.val W) W Set.univ
        (stmtFx c s lib) := fun s hs =>
      genK22_tokBody_framedEachT L rank bx tx t.val W c k22Plan hctx ha t.isLt htx h8
        (fun n hn _ hp hr => hW ⟨hp, n, hn, hr⟩) hV s (List.mem_append_left _ hs)
    obtain ⟨⟨⟨hB1, hi1, hj1⟩, -⟩, -⟩ := ((Fx.framed_stmts c _ tokA hE F hF).2.2 G1 hA).1
    obtain ⟨G2, h140, h140'⟩ := k22_seq_ok hrun
    simp only [stmtsFx, Fx.ok, Except.ok.injEq] at h140'
    subst h140'
    obtain ⟨hfr, hval⟩ := genK22_dl140_val L rank bx tx t W c lib htx h8 hV hB1 hi1 hj1
      hrl (fun p hp hp' => k22TokLocalW_not_V (hrloc p hp) hp') hin
      (fun rsh h => hdt rsh (by rw [← hnames _ (by decide)]; exact h)) h140
    refine ⟨fun p hp1 hp2 => (hfr p hp2).trans (hmem p hp1), fun col hc w hw hw0 hw1 => ?_⟩
    have hnl : k22φ L (Layout.shRankAddr rank bx tx col) ∉ k22TokLocalW c.storage := fun h =>
      k22TokLocalW_not_V (t := t.val) h (.inr ⟨col, hc, rfl⟩)
    exact hval col hc w (by rw [hmem _ hnl]; exact hw) hw0 hw1

theorem k22_sum01_le {α : Type} (P : α → Prop) [DecidablePred P] :
    ∀ l : List α, (l.map fun x => if P x then 1 else 0).sum ≤ l.length
  | [] => by simp
  | x :: l => by
    have := k22_sum01_le P l
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    split <;> omega

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED (round 25). **The rank count value run of `DL:127`.** From a frame with the token
loop's strengthened invariant `K22LoopInvT` inside `k22TokLoopW2`, the `int32` counts view
(`hdt`) and zero counts `[tx, col]`, every successful run of the token loop leaves count
`[tx, col]` equal to the hand count `threadRankCount bx tx col`, for every `col < rankCount`. The
increments stay in `int32` because `numTokens < 2^31` (`k22_numTokens_lt_of_dyn` reads it off the
launch). -/
theorem genK22_tokLoop_counts (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (hB : L.numTokens < 2^31)
    {f : Expr.Frame} (hf : K22LoopInvT L rank bx tx (k22TokLoopW2 L rank bx tx c.storage) f)
    (hdt : ∀ rsh, f.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hz : ∀ col, col < L.rankCount bx →
      f.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0)
    {g : Expr.Frame}
    (hrun : (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
      .ok g) :
    ∀ col, col < L.rankCount bx → g.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) =
      .of .int (L.threadRankCount bx tx col) := by
  set lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  set W := k22TokLoopW2 L rank bx tx c.storage
  obtain ⟨⟨h0, -, hi, -, hN, hT⟩, -⟩ := id hf
  have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
    simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
  have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
    simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
  have hTv : intBound f (.ident `threads) = .ok 256 := by
    simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
  have hp : loopPlan f ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩ = _ :=
    genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv (tokA ++ [dl140Stmt])
  rw [tokLoop_eq, stmtFx_loop_run (l := ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩) c lib rfl f,
    hp, bind_ok_eq] at hrun
  let hit := fun (col : Nat) (t : Fin L.numTokens) => if 0 < L.localIsInRank bx t col then 1 else 0
  let I : List (Fin L.numTokens) → DistState → Prop := fun pre σ =>
    (∀ p, p ∉ W → σ.cell p = f.memory.cell p) ∧
    ∀ col, col < L.rankCount bx → σ.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int (((pre.map (hit col)).sum : Nat) : Int)
  have hk : ∀ pre x rest σ G, pre ++ x :: rest = L.stridedTokens tx → I pre σ →
      (stmtsFx c (tokA ++ [dl140Stmt]) lib).run (expFrame f σ [(`i, .integer x.val)]) = .ok G →
      I (pre ++ [x]) G.memory := by
    intro pre x rest σ G he hI hG
    have hx : x ∈ L.stridedTokens tx := by rw [← he]; simp
    have hlen : pre.length < L.numTokens := by
      have h1 := congrArg List.length he
      simp only [List.length_append, List.length_cons] at h1
      have := stridedTokens_length_le L tx
      omega
    have hfσ : K22LoopInvT L rank bx tx W { f with memory := σ } := by
      obtain ⟨⟨h0, h1, h2, h3, h4, h5⟩, hx⟩ := hf
      exact ⟨⟨h0.stable (fun _ _ => rfl) rfl hI.1, h1, h2, h3, h4, h5⟩,
        hx.stable (fun _ _ => rfl) rfl hI.1⟩
    have hF : K22BodyInvT L rank bx tx x.val W (expFrame f σ [(`i, .integer x.val)]) := by
      obtain ⟨⟨h0', hj', hi', hR', -, -⟩, hx'⟩ := hfσ
      refine ⟨⟨⟨h0'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
        regionsIn_ints (by simp) hR'⟩, hx'.stable (fun n hn => ?_) rfl (fun _ _ => rfl)⟩
      · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
      · show ((`i, _) :: f.names).lookup `i = _
        simp [List.lookup]
      · simpa [expFrame, List.contains_cons] using hj'
      · simp only [k22ExtraNames, List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    obtain ⟨hfr, hval⟩ := genK22_tokBody_val L rank bx tx x c hag hctx ha hk8 hst htx h8 hx hF
      (fun rsh h => hdt rsh ((lookup_cons_ne (by decide)).symm.trans h)) hG
    refine ⟨fun p hp => ?_, fun col hc => ?_⟩
    · rw [hfr p (fun h => hp (.inl (.inl h)))
        (fun h => hp ((Set.union_subset (fun q hq => .inl (.inr ⟨x, hx, hq⟩)) fun q hq => .inr hq) h))]
      exact hI.1 p hp
    · have hs : (pre.map (hit col)).sum ≤ pre.length := k22_sum01_le _ pre
      rw [hval col hc _ (hI.2 col hc) (by omega) (by omega)]
      simp only [List.map_append, List.map_cons, List.map_nil, List.sum_append, List.sum_cons,
        List.sum_nil, add_zero, hit]
      split <;> push_cast <;> ring_nf
  obtain ⟨σ', hg, hI⟩ := k22_iterScope_post _ f _ I (L.stridedTokens tx) hk (L.stridedTokens tx) []
    f.memory g rfl ⟨fun _ _ => rfl, fun col hc => by simpa using hz col hc⟩ hrun
  subst hg
  intro col hc
  exact hI.2 col hc


theorem k22_lookup_none_not_mem {n : Name} {x : Expr.Scalar} :
    ∀ {l : List (Name × Expr.Scalar)}, l.lookup n = none → (n, x) ∉ l
  | [], _ => by simp
  | (m, y) :: l, h => by
    intro hm
    rcases List.mem_cons.1 hm with he | hm
    · simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, -⟩ := he
      simp [List.lookup] at h
    · cases hb : (n == m)
      · simp only [List.lookup, hb] at h
        exact k22_lookup_none_not_mem h hm
      · simp [List.lookup, hb] at h

/-- UNSIGNED helper (round 25). **The rank head `DL:122–125` changes only thread-local cells and
keeps the binding of the counts view**, from a frame that binds neither head scalar
(`Fx.framed_of_bounded` on the head's own storage, `k22LocalW`). -/
theorem genK22_rankHead_keep (c : Worker) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    {f : Expr.Frame} (hfreeH : ∀ m ∈ rankHeadScalars, f.names.lookup m = none) {g : Expr.Frame}
    (hg : (stmtsFx c rankHead (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
      .ok g) :
    (∀ p, p ∉ k22LocalW c.storage → g.memory.cell p = f.memory.cell p) ∧
      g.names.lookup `tokens_per_rank_per_thread = f.names.lookup `tokens_per_rank_per_thread := by
  have hk := contractsSoundAt_threadLibraryAt c k22Plan
  have hA : LocalAllocsIn c.storage rankHeadScalars (k22LocalW c.storage) := by
    intro n hn p hp hreg
    refine ⟨hp, n, ?_, hreg⟩
    simp only [rankHeadScalars, List.mem_cons, List.not_mem_nil, or_false] at hn ⊢
    rcases hn with rfl | rfl <;> simp
  set X := f.names.lookup `tokens_per_rank_per_thread
  have hE : ∀ s ∈ rankHead, Fx.Framed (fun f' => RegionsIn rankHeadScalars (k22LocalW c.storage) f' ∧
      f'.names.lookup `tokens_per_rank_per_thread = X) (k22LocalW c.storage) Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
    intro s hs
    have hseg := rankHead_segOk s hs
    rw [← hctx] at hseg
    have hb := Fx.framed_of_bounded (stmtFx_boundedL c hA k22Plan s hseg)
      (stmtFx_sound_lib c hk ha s)
    refine Fx.framed_extend hb fun f' g' _ hq hg' _ => ?_
    simp only [rankHead, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl
    · have hfind : c.allocs.find? (·.name == `expert_begin) =
          some ⟨`expert_begin, .var (.string "int32") none⟩ := by rw [hctx]; rfl
      simp only [stmtFx, hfind] at hg'
      obtain ⟨r, rfl, -⟩ := allocate_eq c f' g' ⟨`expert_begin, .var (.string "int32") none⟩ hg'
      exact (lookup_cons_ne (by decide)).trans hq
    · simp only [stmtFx, stepFx] at hg'
      rw [step_store_names hg']; exact hq
    · have hfind : c.allocs.find? (·.name == `expert_end) =
          some ⟨`expert_end, .var (.string "int32") none⟩ := by rw [hctx]; rfl
      simp only [stmtFx, hfind] at hg'
      obtain ⟨r, rfl, -⟩ := allocate_eq c f' g' ⟨`expert_end, .var (.string "int32") none⟩ hg'
      exact (lookup_cons_ne (by decide)).trans hq
    · simp only [stmtFx, stepFx] at hg'
      rw [step_store_names hg']; exact hq
  have h0 : RegionsIn rankHeadScalars (k22LocalW c.storage) f := fun n hn r hmem =>
    absurd hmem (k22_lookup_none_not_mem (hfreeH n hn))
  obtain ⟨⟨-, hX⟩, hm⟩ := (Fx.framed_stmts c _ rankHead hE f ⟨h0, rfl⟩).2.2 g hg
  exact ⟨hm, hX⟩

/-- UNSIGNED (round 25). **The rank count value run of the rank segment `DL:122–145`.** From a frame
with `K22SegInv`, `K22SegExtra`, neither head scalar bound, the `int32` counts view and zero counts
`[tx, col]`, every successful run of `rankSeg` leaves count `[tx, col]` equal to
`threadRankCount bx tx col` for every `col < rankCount`: the head keeps the counts and their view
(`genK22_rankHead_keep`) and ends in `K22LoopInvT` (writer 1's `genK22_rankHead_post`), and the
token loop counts (`genK22_tokLoop_counts`). -/
theorem genK22C_rankSeg_counts (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker) {g0 t0 : Nat}
    (hag : c.agent = .thread c.cta g0 t0) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (hsb : ∀ n ∈ k22TokNames, c.storage `expert_begin ≠ c.storage n)
    (hse : ∀ n ∈ k22TokNames, c.storage `expert_end ≠ c.storage n)
    (hbe : c.storage `expert_begin ≠ c.storage `expert_end)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (hB : L.numTokens < 2^31)
    {f : Expr.Frame} (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hX : K22SegExtra L rank bx tx c.storage f)
    (hfreeH : ∀ m ∈ rankHeadScalars, f.names.lookup m = none)
    (hdt : ∀ rsh, f.names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hz : ∀ col, col < L.rankCount bx →
      f.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0)
    {g : Expr.Frame}
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g) :
    ∀ col, col < L.rankCount bx → g.memory.cell (k22φ L (Layout.shRankAddr rank bx tx col)) =
      .of .int (L.threadRankCount bx tx col) := by
  rw [genK22C_rankSeg_eq cfg clearCfg h hr, stmtsFx_append_run] at hrun
  cases hH : (stmtsFx c rankHead (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f with
  | error e => rw [hH] at hrun; simp [bind, Except.bind] at hrun
  | ok g1 =>
    rw [hH, bind_ok_eq] at hrun
    obtain ⟨hm, hn⟩ := genK22_rankHead_keep c hctx ha hfreeH hH
    have hI := genK22_rankHead_post L rank bx tx c hctx (by rw [worker_tid_of_agent hag]; rfl) hsb hse
      hbe _ f hf hX g1 hH
    obtain ⟨g2, h2, h2'⟩ := k22_seq_ok hrun
    simp only [stmtsFx, Fx.ok, Except.ok.injEq] at h2'
    subst h2'
    have hnl : ∀ col, k22φ L (Layout.shRankAddr rank bx tx col) ∉ k22LocalW c.storage := by
      rintro col ⟨⟨c', t', hs⟩, -⟩
      rw [(k22φ_space_region L _).1] at hs
      simp [Layout.shRankAddr] at hs
    exact genK22_tokLoop_counts L rank bx tx c hag hctx ha hk8 hst h256 htx h8 hB hI
      (fun rsh hl => hdt rsh (hn ▸ hl)) (fun col hc => (hm _ (hnl col)).trans (hz col hc)) h2

/-- UNSIGNED helper (round 25). **The memory after the count-2 segment step**, the rank
counterpart of writer 1's `genK22C_clearBarrier_segMem`: a step of launch thread `a` from a cursor
holding `k22RankRest` comes from a successful run of `rankSeg` from the cursor's frame, and the
configuration after it holds that run's memory. -/
theorem genK22C_rankSeg_segMem (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    {s u : Config (Except String Cursor)} {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p)))
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (hst : step (genLaunchC env σL threads vals cfg clearCfg) s (.agent a.threadAgent) u) :
    ∃ f', (stmtsFx a.worker (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
          (p.frame s.mem) = .ok f' ∧ u.mem = f'.memory := by
  obtain ⟨hcode, hnf⟩ := genK22C_rankRest_code cfg clearCfg h hr htodo hsig
  have hw : Nested.walk a.worker a.signalRegion p
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) =
      Nested.flat a.worker a.signalRegion p
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) := by
    unfold Nested.walk
    rw [hnf]
    rfl
  have hlp : p.localPrefix = .ok (rankSeg cfg clearCfg) := by
    unfold Cursor.localPrefix
    rw [hnf, hcode]
    rfl
  have key : ∀ G, (p.checkedEffect a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok G →
      (stmtsFx a.worker (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
          (p.frame s.mem) = .ok G := by
    intro G hG
    unfold Cursor.checkedEffect at hG
    obtain ⟨G1, h1, h2⟩ := k22_seq_ok hG
    have hG1 : G = G1 := by
      simp only [Fx.cond, Fx.ok] at h2
      cases hc : p.cutAfter a.worker a.signalRegion G1 with
      | error e => rw [hc] at h2; simp [bind, Except.bind] at h2
      | ok x => rw [hc] at h2; simp only [bind, Except.bind, Except.ok.injEq] at h2; exact h2.symm
    subst hG1
    unfold Cursor.effect at h1
    rw [hlp] at h1
    obtain ⟨G0, h0, h0'⟩ := k22_seq_ok h1
    simp only [hpend, LocalWord.writeback, Fx.ok, Except.ok.injEq] at h0
    subst h0
    exact h0'
  cases hst with
  | segment atPC code owner access success =>
    rw [hpc] at atPC
    cases atPC
    subst code
    rw [(genLaunchC_program_nested hth (.inr hnf)).1] at success
    simp only [Nested.program, Fx.segment, Walk.fx] at success
    change (Prod.fst <$> (Nested.walk a.worker a.signalRegion p _).run (p.frame s.mem)).toOption.map
      (·.memory) = _ at success
    rw [hw] at success
    simp only [Nested.flat] at success
    cases hc : (p.checkedEffect a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
          (p.frame s.mem) with
    | error e => rw [hc] at success; simp [Functor.map, Except.map, Except.toOption] at success
    | ok G =>
      rw [hc] at success
      simp only [Functor.map, Except.map, Except.toOption, Option.map_some,
        Option.some.injEq] at success
      exact ⟨G, key G hc, success.symm⟩
  | fire atPC => rw [hpc] at atPC; cases atPC


/-- UNSIGNED (round 25, writer 2's copy; `K22ChainInvW` and writer 1's definitions are unchanged). **The witness
chain with a run from the count-2 step**: `K22ChainInvW` with, next to the agreement of the
thread's local cells with `y2`, a run of the launch from `y2` to `x`. Round 20 text:
`K22ChainInv4`, and from the count-2 segment step on, that step (`K22Seg2`), the resumptions
after it, and the agreement of the thread's local cells with the configuration `y2` after it. -/
def K22ChainInvW' (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (vals : List (Name × Int))
    (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (σI : DistState) (a : ScaleArgs)
    (g t tx : Nat) (f0 : Expr.Frame) (x : Config (Except String Cursor)) : Prop :=
  K22ChainInv4 env σ threads vals cfg clearCfg a g t tx f0 x ∧
  (seenOf x.history a.threadAgent = 2 → ∀ e tl k, x.pc a.threadAgent = some (.waiting e tl k) →
    ∃ x2 y2 p2, K22Seg2 env σ threads vals cfg clearCfg σI a x2 y2 p2 k ∧
      (K22LocalEq a.worker.cta t x y2 ∧ ∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs x)) ∧
  (seenOf x.history a.threadAgent = 3 → ∃ x2 y2 p2 k vs p3,
    K22Seg2 env σ threads vals cfg clearCfg σI a x2 y2 p2 k ∧ k vs = .ok p3 ∧
    (K22LocalEq a.worker.cta t x y2 ∧ ∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs x) ∧
    (x.pc a.threadAgent = some (.ready (.ok p3)) ∨
      ∃ σ3 k3, p3.cutAfter a.worker a.signalRegion (p3.frame σ3) =
          .ok (.emitGroup (k22Half a 3) [] k3) ∧
        x.pc a.threadAgent = some (.waiting (k22Half a 3) [] k3))) ∧
  (seenOf x.history a.threadAgent = 4 → ∀ p, x.pc a.threadAgent = some (.ready (.ok p)) →
    ∃ x2 y2 p2 k vs p3 σ3 k3 ws, K22Seg2 env σ threads vals cfg clearCfg σI a x2 y2 p2 k ∧
      k vs = .ok p3 ∧
      p3.cutAfter a.worker a.signalRegion (p3.frame σ3) = .ok (.emitGroup (k22Half a 3) [] k3) ∧
      k3 ws = .ok p ∧ (K22LocalEq a.worker.cta t x y2 ∧ ∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs x)) ∧
  (3 ≤ seenOf x.history a.threadAgent → ∃ x2 y2 p2 k,
    K22Seg2 env σ threads vals cfg clearCfg σI a x2 y2 p2 k ∧
      ∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs x)

/-- UNSIGNED helper (round 25). **`K22ChainInvW'` is kept by every step from a reachable
configuration**, under the premises of `k22ChainInv4_step`. The count-2 segment step records
itself (`K22Seg2`); firing `k22Half a 2` and `k22Half a 3` resumes at `k vs` and `k3 ws`; the
count-3 segment is empty; other choices append no occurrence of the thread (`hown`), so every step
after the record keeps the thread's local cells (`k22LocalEq_step`). -/
theorem k22ChainInvW'_step (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState) {x y : Config (Except String Cursor)} {ch : Choice}
    (hown : ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t)
    (rx : ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x)
    (hI : K22ChainInvW' env σ threads vals cfg clearCfg σI a g t tx f0 x)
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y) :
    K22ChainInvW' env σ threads vals cfg clearCfg σI a g t tx f0 y := by
  have hI4 := k22ChainInv4_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA hag hctx hhead hown
    hI.1 st
  obtain ⟨⟨⟨I, J2, J3⟩, -⟩, W2, W3, W4, W5⟩ := hI
  refine ⟨hI4, ?_⟩
  by_cases hch : ch = .agent a.threadAgent
  swap
  · obtain ⟨hpc, hsn⟩ := k22_step_other st hch
    have hL : ∀ y2, (K22LocalEq a.worker.cta t x y2 ∧ ∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs x) →
        (K22LocalEq a.worker.cta t y y2 ∧ ∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs y) :=
      fun _ ⟨hE0, cs0, r0⟩ =>
      ⟨k22LocalEq_step env σ threads (vals := vals) cfg clearCfg st (g := g)
        (fun ext he o ho => .inl (hown hch ext he o ho)) hE0, cs0 ++ [ch], run_append' r0 (.cons st (.nil _))⟩
    rw [hpc, hsn]
    refine ⟨fun h2 e tl k hw => ?_, fun h3 => ?_, fun h4 p hp => ?_,
      fun h5 => let ⟨x2', y2', p2', k'', hS', cs0, r0⟩ := W5 h5;
          ⟨x2', y2', p2', k'', hS', cs0 ++ [_], run_append' r0 (.cons st (.nil _))⟩⟩
    · obtain ⟨x2, y2, p2, hS, hE⟩ := W2 h2 e tl k hw
      exact ⟨x2, y2, p2, hS, hL _ hE⟩
    · obtain ⟨x2, y2, p2, k, vs, p3, hS, hk, hE, hor⟩ := W3 h3
      exact ⟨x2, y2, p2, k, vs, p3, hS, hk, hL _ hE, hor⟩
    · obtain ⟨x2, y2, p2, k, vs, p3, σ3, k3, ws, hS, hk, hc, hw, hE⟩ := W4 h4 p hp
      exact ⟨x2, y2, p2, k, vs, p3, σ3, k3, ws, hS, hk, hc, hw, hL _ hE⟩
  subst hch
  -- an own fired half keeps the local cells
  have hLh : ∀ (m : Nat) y2, y.history = x.history ++ [.issued a.threadAgent (k22Half a m)] →
      (K22LocalEq a.worker.cta t x y2 ∧ ∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs x) →
      (K22LocalEq a.worker.cta t y y2 ∧ ∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs y) :=
    fun m _ hyh ⟨hE0, cs0, r0⟩ =>
    ⟨k22LocalEq_step env σ threads (vals := vals) cfg clearCfg st (g := g) (fun ext he o ho => by
      rw [hyh] at he
      obtain rfl := List.append_cancel_left he
      simp only [List.mem_singleton] at ho
      subst ho
      exact .inr (.inl ⟨_, m, by rw [hA], rfl⟩)) hE0, cs0 ++ [_], run_append' r0 (.cons st (.nil _))⟩
  rcases hx : x.pc a.threadAgent with _ | (⟨pc⟩ | ⟨e, tl, k⟩)
  · exfalso
    cases st with
    | segment atPC => rw [hx] at atPC; cases atPC
    | fire atPC => rw [hx] at atPC; cases atPC
  · obtain ⟨hy, hyh⟩ := k22_step_segment st hx
    have hsy : seenOf y.history a.threadAgent = seenOf x.history a.threadAgent := by
      rw [hyh, seenOf_seg]
    have hnr : ∀ p, y.pc a.threadAgent ≠ some (.ready (.ok p)) := fun p hp => by
      rw [hy] at hp
      cases hn : ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent).next pc x.mem <;>
        rw [hn] at hp <;> simp [Next.cursor] at hp
    rw [hsy]
    refine ⟨fun h2 e tl k hw => ?_, fun h3 => ?_, fun _ p hp => absurd hp (hnr p),
      fun h5 => let ⟨x2', y2', p2', k'', hS', cs0, r0⟩ := W5 h5;
          ⟨x2', y2', p2', k'', hS', cs0 ++ [_], run_append' r0 (.cons st (.nil _))⟩⟩
    · -- the count-2 segment step records itself
      cases pc with
      | error err =>
        rw [hy, genLaunchC_next_error hth] at hw
        cases hw
      | ok p =>
        obtain ⟨htodo, hsig, -, -, -, -⟩ :=
          k22ChainInv_rankCur env σ threads (vals := vals) cfg clearCfg h he hr L hag hhead I h2 hx
        obtain ⟨-, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
          (clearCfg := clearCfg) hth (p := p) (.inr (genK22C_rankRest_code cfg clearCfg h hr htodo hsig).2)
        obtain ⟨rfl, rfl, -⟩ := hI4.1.2.1 (hsy.trans h2) e tl k hw
        rw [hy, hnx] at hw
        cases hn : (Nested.program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
              (.ok p) x.mem with
        | finish => rw [hn] at hw; cases hw
        | emitGroup e' tl' k' =>
          rw [hn] at hw
          injection hw with hw
          injection hw with q1 q2 q3
          subst q1 q2 q3
          exact ⟨x, y, p, ⟨rx, hx, h2, st, hn⟩, fun _ _ _ => rfl, [], .nil _⟩
    · -- the count-3 segment is empty and emits the return
      obtain ⟨x2, y2, p2, k, vs, p3, hS, hk, ⟨hE, csE, rE⟩, hor⟩ := W3 h3
      cases pc with
      | error err =>
        rw [hx] at hor
        rcases hor with hor | ⟨_, _, _, hor⟩ <;> cases hor
      | ok p =>
        rw [hx] at hor
        rcases hor with hor | ⟨_, _, _, hor⟩
        swap
        · cases hor
        injection hor with hor
        injection hor with hor
        injection hor with hor
        subst hor
        obtain ⟨p', σ2, k', vs', p3', hR, hn2, hk3, hor'⟩ := J3 h3
        rw [hx] at hor'
        rcases hor' with hor' | ⟨_, _, _, hor'⟩
        swap
        · cases hor'
        injection hor' with hor'
        injection hor' with hor'
        injection hor' with hor'
        subst hor'
        obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
        obtain ⟨-, -, hround⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion
          htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2
        obtain ⟨p1, hp1, hc1, -, hcut⟩ := hround vs'
        rw [hk3] at hp1
        injection hp1 with hp1
        subst hp1
        obtain ⟨-, hpend1, -⟩ := genK22C_rankBarrier_midD cfg clearCfg h hr a.worker a.signalRegion
          htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2 hk3
        obtain ⟨k3, hk3c, -⟩ := hcut x.mem
        have hfree : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
          simp [hc1, Macro.anyNestedList]
        obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
          (clearCfg := clearCfg) hth (p := p) (.inr hfree)
        obtain ⟨hrd, hwr⟩ := Nested.program_segment_flat a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hfree hpend1
          x.mem
        have hE' : K22LocalEq a.worker.cta t y y2 :=
          k22LocalEq_step env σ threads (vals := vals) cfg clearCfg st (g := g) (fun ext he o ho => by
            rw [hyh] at he
            obtain rfl := List.append_cancel_left he
            simp only [List.mem_singleton] at ho
            subst ho
            refine .inr (.inr ?_)
            rw [hseg, hrd, hwr, hc1, hA]
            try rfl) hE
        refine ⟨x2, y2, p2, k, vs, p, hS, hk, ⟨hE', csE ++ [_], run_append' rE (.cons st (.nil _))⟩,
          .inr ⟨x.mem, k3, hk3c, ?_⟩⟩
        rw [hy, hnx, Nested.program_next_nil a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc1 hpend1
          x.mem hk3c]
        rfl
  · -- a fire
    obtain ⟨vs0, hy0⟩ := k22_step_fire_ready st hx
    by_cases h2 : seenOf x.history a.threadAgent = 2
    · obtain ⟨x2, y2, p2, hS, hE, cs0, r0⟩ := W2 h2 e tl k hx
      obtain ⟨rfl, rfl, p, σ2, hR, hn2⟩ := J2 h2 e tl k hx
      obtain ⟨vs, hy, hyh⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 2)
      have hsy : seenOf y.history a.threadAgent = 3 := by
        rw [hyh, seenOf_append, h2]; simp [seenOf, issuedBy]
      rw [hsy, hy]
      refine ⟨fun h => absurd h (by decide), fun _ => ?_, fun h => absurd h (by decide),
        fun _ => ⟨x2, y2, p2, k, hS, cs0 ++ [_], run_append' r0 (.cons st (.nil _))⟩⟩
      obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
      obtain ⟨-, -, hround⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion
        htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2
      obtain ⟨p3, hp3, -⟩ := hround vs
      exact ⟨x2, y2, p2, k, vs, p3, hS, hp3, hLh 2 y2 hyh ⟨hE, cs0, r0⟩, .inl (by rw [hp3])⟩
    by_cases h3 : seenOf x.history a.threadAgent = 3
    · obtain ⟨x2, y2, p2, k', vs, p3, hS, hk, hE, hor⟩ := W3 h3
      rw [hx] at hor
      rcases hor with hor | ⟨σ3, k3, hcut, hor⟩
      · cases hor
      injection hor with hor
      injection hor with q1 q2 q3
      subst q1 q2 q3
      obtain ⟨ws, hy, hyh⟩ := k22_step_fire st hx (half_sync a.worker.cta 256 3)
      have hsy : seenOf y.history a.threadAgent = 4 := by
        rw [hyh, seenOf_append, h3]; simp [seenOf, issuedBy]
      rw [hsy, hy]
      refine ⟨fun h => absurd h (by decide), fun h => absurd h (by decide), fun _ p hp => ?_,
        fun _ => let ⟨x2', y2', p2', k'', hS', cs0, r0⟩ := W5 (by omega);
          ⟨x2', y2', p2', k'', hS', cs0 ++ [_], run_append' r0 (.cons st (.nil _))⟩⟩
      injection hp with hp
      injection hp with hp
      exact ⟨x2, y2, p2, k', vs, p3, σ3, k, ws, hS, hk, hcut, hp, hLh 3 y2 hyh hE⟩
    · have hlt := k22_step_fire_seen st hx
      have hy234 : seenOf y.history a.threadAgent ≠ 3 ∧ seenOf y.history a.threadAgent ≠ 4 := by
        by_cases h01 : seenOf x.history a.threadAgent ≤ 1
        · have := k22ChainInv_fire_le1 I st hx h01
          omega
        · omega
      have hx3 : 3 ≤ seenOf y.history a.threadAgent → 3 ≤ seenOf x.history a.threadAgent := by
        intro h5
        by_cases h01 : seenOf x.history a.threadAgent ≤ 1
        · have := k22ChainInv_fire_le1 I st hx h01
          omega
        · omega
      rw [hy0]
      exact ⟨fun _ _ _ _ hw => (by cases hw), fun h => absurd h hy234.1, fun h => absurd h hy234.2,
        fun h5 => let ⟨x2', y2', p2', k'', hS', cs0, r0⟩ := W5 (hx3 h5);
          ⟨x2', y2', p2', k'', hS', cs0 ++ [_], run_append' r0 (.cons st (.nil _))⟩⟩

/-- UNSIGNED (round 25). **`K22ChainInvW'` on every run** of the generated launch from its initial
configuration, under the premises of `genK22C_run_chainInv4`. -/
theorem genK22C_run_chainInvW' (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0) (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s) :
    K22ChainInvW' env σ threads vals cfg clearCfg σI a g t tx f0 s :=
  (run_keeps (fun x => K22ChainInvW' env σ threads vals cfg clearCfg σI a g t tx f0 x ∧
      ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x)
    (fun x ch y ⟨hI, cs', rx⟩ st => ⟨k22ChainInvW'_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA
      hag hctx hhead σI (hown x ch y cs' rx st) ⟨cs', rx⟩ hI st, cs' ++ [ch],
      run_append' rx (.cons st (.nil _))⟩)
    r ⟨⟨genK22C_run_chainInv4 env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0 hctx hhead
      σI hown (.nil _),
      fun h2 => absurd h2 (by simp [Launch.initial, seenOf]),
      fun h3 => absurd h3 (by simp [Launch.initial, seenOf]),
      fun h4 => absurd h4 (by simp [Launch.initial, seenOf]),
      fun h5 => absurd h5 (by simp [Launch.initial, seenOf])⟩, [], .nil _⟩).1


/-- UNSIGNED (round 25). **Each row's count-2 step is on the run.** On a run from the initial
configuration to `s`, once launch thread `a` has issued 3 events, its count-2 segment step
`x2 → y2` (`K22Seg2`) has happened and `s` is reached from `y2` by a run (clause 5 of
`K22ChainInvW'`). With `genK22C_run_rankArrived` (§45), every thread of a rank CTA meets the
premise `3 ≤ seenOf` once one thread of the CTA has issued 4 events, so each row's configuration
`y2` is on the run to the reducer's count-4 configuration. -/
theorem genK22C_run_seg2_onRun (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {g t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta g t) (hag : a.worker.agent = .thread a.worker.cta g t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState)
    (hown : ∀ x ch y cs', Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs' x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch ≠ .agent a.threadAgent → ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext,
        ∀ g', o.owner ≠ .thread a.worker.cta g' t) {cs : Schedule} {s : Config (Except String Cursor)}
    (r : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) cs s)
    (h3 : 3 ≤ seenOf s.history a.threadAgent) :
    ∃ x2 y2 p2 k, K22Seg2 env σ threads vals cfg clearCfg σI a x2 y2 p2 k ∧
      ∃ cs', Run (genLaunchC env σ threads vals cfg clearCfg) y2 cs' s :=
  (genK22C_run_chainInvW' env σ threads (vals := vals) cfg clearCfg h he hr L hc hth hA hag htxq hf0
    hctx hhead σI hown r).2.2.2.2 h3

/-- UNSIGNED (round 25). **The row value at the row's own configuration.** A step of launch thread
`a` (thread `tx` of rank CTA `bx`) from a cursor holding `k22RankRest`, whose frame meets the
premises of `genK22C_rankSeg_counts` (in particular zero counts `[tx, col]`), ends in a
configuration holding `threadRankCount bx tx col` at the image of `shRankAddr rank bx tx col`, for
every `col < rankCount` (`genK22C_rankSeg_segMem`, `genK22C_rankSeg_counts`). -/
theorem genK22C_rankSeg_rowCount (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx tx : Nat)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {g0 t0 : Nat}
    (hag : a.worker.agent = .thread a.worker.cta g0 t0) (hctx : a.worker.allocs = k22Allocs)
    (ha : AllocsScoped a.worker) (hk8 : a.worker.consts.lookup `ranks_per_sm = some (.integer 8))
    (hsb : ∀ n ∈ k22TokNames, a.worker.storage `expert_begin ≠ a.worker.storage n)
    (hse : ∀ n ∈ k22TokNames, a.worker.storage `expert_end ≠ a.worker.storage n)
    (hbe : a.worker.storage `expert_begin ≠ a.worker.storage `expert_end)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (hB : L.numTokens < 2^31)
    {s u : Config (Except String Cursor)} {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p)))
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem))
    (hX : K22SegExtra L rank bx tx a.worker.storage (p.frame s.mem))
    (hfreeH : ∀ m ∈ rankHeadScalars, (p.frame s.mem).names.lookup m = none)
    (hdt : ∀ rsh, (p.frame s.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hz : ∀ col, col < L.rankCount bx →
      s.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0)
    (hst : step (genLaunchC env σL threads vals cfg clearCfg) s (.agent a.threadAgent) u) :
    ∀ col, col < L.rankCount bx → u.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) =
      .of .int (L.threadRankCount bx tx col) := by
  obtain ⟨f', hrun, hu⟩ := genK22C_rankSeg_segMem env σL threads cfg clearCfg h hr hth hpc htodo hsig
    hpend hst
  rw [hu]
  exact genK22C_rankSeg_counts cfg clearCfg h hr L rank bx tx a.worker hag hctx ha hk8
    (k22Worker_storage_inRank a) hsb hse hbe h256 htx h8 hB hf hX hfreeH hdt hz hrun

/-! ## 47. The rank post-barrier `LocalStep` read off the relation, `hPR` (round 26)

Writer 1's round 46 adds the tenth `K22Seen` clause: a ready generated cursor of a rank-CTA thread
whose hand thread is at `afterWaitPC` has `K22RankPostPin` (`k22Seen_rankPostPin`). Its fields are
`K22TailCur` (`k22RankPostPin_fields`), and its names part `K22RankPostNames` holds every field of
`K22TailInv` but the two range values in memory (`k22TailInv_of_rankPostPin`). So
`genK22C_rankPost_localStep_pin` is `genK22C_rankPost_localStep_tail` with `K22TailCur` and the
names part of `K22TailInv` read off `K22SimRel`; its named premises at the configuration are the two
range values (`hvb`, `hve`) and `hsums`. `genK22C_casePostR` is writer 1's `hPR` slot
(`K22CaseStep … (K22PostCase L (L.smBegin ≤ ·))`): the thread's `ScaleArgs` from the thread table
(`genK22C_thr_reach`), `hb`/`htx` from the hand run, and the range values and `hsums` named at every
reachable post-barrier pair of a rank-CTA thread (`hmem`). -/

/-- UNSIGNED helper (round 26). The default storage keeps `rank_begin_idx` and `sum` apart. -/
theorem k22_storage_rankBegin_sum (a : ScaleArgs) :
    a.worker.storage `rank_begin_idx ≠ a.worker.storage `sum := by
  show (`rank_begin_idx : Name).toString ≠ (`sum : Name).toString
  exact DSL.atomicName_toString_ne

/-- UNSIGNED helper (round 26). **`K22TailInv` from the rank post-barrier pin.** For the launch
thread `a` of thread `tx` of rank CTA `bx`, a cursor with `K22RankPostPin` meets `K22TailInv` at
its frame over any memory `σ` holding the two range values (`hvb`, `hve`): the names facts are
`K22RankPostNames` past the two phase bindings, and the range scalars' views `k22LocalVar` are the
worker's `k22Var` cells. -/
theorem k22TailInv_of_rankPostPin {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    (L : LayoutParams) (rank : Rank) {bx tx : Nat} {a : ScaleArgs} {p : Cursor} (σ : DistState)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpin : K22RankPostPin cfg clearCfg L (Layout.layoutCta rank bx) tx p)
    (hvb : Expr.eval (p.frame σ) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)))
    (hve : Expr.eval (p.frame σ) (sc `rank_end_idx) =
      .ok (.integer (L.rankBegin bx + L.rankCount bx))) :
    K22TailInv L rank bx tx a.worker (p.frame σ) := by
  obtain ⟨-, -, -, -, ns, hn, hltx, hth, -, hfi, ⟨rsh, hsh, hshb, hshax⟩, ⟨rb, re, hlb, hle, hrb, hre⟩,
    ⟨rout, hout, hob, hoax⟩⟩ := hpin
  obtain ⟨hcta, htid⟩ := k22Worker_of_agent hagt
  have hv : ∀ n, k22LocalVar (Layout.layoutCta rank bx) tx n = k22Var a.worker n := fun n => by
    rw [k22Var_eq_localVar, hcta, htid]
  have hL : ∀ m : Name, (m == SyncCut.phaseName) = Bool.false →
      (p.frame σ).names.lookup m = ns.lookup m := fun m hm => by
    show p.names.lookup m = _
    rw [hn, lookup_cons_ne hm, lookup_cons_ne hm]
  rw [hrb, hv] at hlb
  rw [hre, hv] at hle
  refine ⟨by rw [hL _ (by decide)]; exact hltx, by rw [hL _ (by decide)]; exact hth, hfi,
    ⟨rsh, by rw [hL _ (by decide)]; exact hsh, hshb, hshax⟩,
    ⟨k22Var a.worker `rank_begin_idx, by rw [hL _ (by decide)]; exact hlb, k22Var_ownLocal _ _,
      k22Var_disj a.worker (k22_storage_rankBegin_sum a), hvb⟩,
    ⟨k22Var a.worker `rank_end_idx, by rw [hL _ (by decide)]; exact hle, k22Var_ownLocal _ _, hve⟩,
    ⟨rout, by rw [hL _ (by decide)]; exact hout, hob, hoax⟩⟩

/-- UNSIGNED (round 26). **`LocalStep` after the DL-85 rank barrier, with the pin read off the
relation.** `genK22C_rankPost_localStep_tail` with `K22TailCur` from `k22Seen_rankPostPin` and
`k22RankPostPin_fields`, and `K22TailInv` from `k22TailInv_of_rankPostPin`. Named premises at the
configuration: the two range values in memory (`hvb`, `hve`) and `hsums`
(`genK22C_rankPost_localStep_rows` gives `hsums` from `K22RankRowSegs`). -/
theorem genK22C_rankPost_localStep_pin (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {p : Cursor} (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs) (htx : tx < L.threads)
    (hctx : a.worker.allocs = k22Allocs) (ha : AllocsScoped a.worker) (h256 : L.threads = 256)
    (hb31 : L.rankBegin bx + 256 < 2^31)
    (hc8 : L.rankCount bx ≤ 8) (hcN : L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)))
    (hvb : Expr.eval (p.frame s.mem) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)))
    (hve : Expr.eval (p.frame s.mem) (sc `rank_end_idx) =
      .ok (.integer (L.rankBegin bx + L.rankCount bx)))
    (hsums : ∀ rsh, (p.frame s.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame s.mem).memory)
    (hstep : step (genLaunchC env σ threads vals cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx :=
  have hpin := k22Seen_rankPostPin hR hsm hpc hhand
  genK22C_rankPost_localStep_tail env σ threads cfg clearCfg h hr L rank initH hR hth hagt hsm hb
    htx hctx (k22Worker_tid a) ha h256 hb31 hc8 hcN hpc hhand (k22RankPostPin_fields hpin)
    (k22TailInv_of_rankPostPin L rank s.mem hagt hpin hvb hve) hsums hstep

/-- UNSIGNED (round 26). **The rank post-barrier obligation** (`hPR` of writer 1's
`genK22C_localStepR_cases`, `genK22C_localStepR_assembled` and `genK22C_localStepR_init`). At a
reachable post-barrier pair of thread `tx` of rank CTA `bx`, its `ScaleArgs` come from the thread
table (`genK22C_thr_reach`, from `hs0`), `hb`/`htx` from the hand run (`k22Hand_range`), and
`genK22C_rankPost_localStep_pin` applies. Named premises: `hs0`, `hctx`, `hal`, `h256`, the
per-CTA layout bounds `hLb`, and at every such pair the two range values and `hsums` (`hmem`). -/
theorem genK22C_casePostR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s0 : Config (Except String Cursor)} {u0 : Config K22PC} (h256 : L.threads = 256)
    (hs0 : K22ThrInv threads s0)
    (hctx : ∀ a : ScaleArgs, threads a.threadAgent = some a → a.worker.allocs = k22Allocs)
    (hal : ∀ a : ScaleArgs, threads a.threadAgent = some a → AllocsScoped a.worker)
    (hLb : ∀ bx, L.smBegin ≤ bx → bx < L.numSMs → L.rankBegin bx + 256 < 2^31 ∧
      L.rankCount bx ≤ 8 ∧ L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (hmem : ∀ {x : Config (Except String Cursor)} {xh : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH s0 u0 x xh → L.smBegin ≤ bx →
      x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      xh.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      Expr.eval (p.frame x.mem) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) ∧
      Expr.eval (p.frame x.mem) (sc `rank_end_idx) =
        .ok (.integer (L.rankBegin bx + L.rankCount bx)) ∧
      ∀ rsh, (p.frame x.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
        rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame x.mem).memory) :
    K22CaseStep env σ threads vals cfg clearCfg L rank initH s0 u0
      (K22PostCase L (L.smBegin ≤ ·)) := by
  intro s s' uH bx tx hreach hC hst
  obtain ⟨hsm, p, hgc, hhc, -⟩ := hC
  obtain ⟨a, hth, hagt⟩ := genK22C_thr_reach env σ threads cfg clearCfg L rank initH hs0 hreach hgc
  have hR : K22SimRel cfg clearCfg L rank initH s uH := simReach_rel hreach
  obtain ⟨hb, htx⟩ := k22Hand_range hR.handRun.choose_spec (by rw [hhc]; rfl)
  obtain ⟨hb31, hc8, hcN⟩ := hLb bx hsm hb
  obtain ⟨hvb, hve, hsums⟩ := hmem hreach hsm hgc hhc
  exact genK22C_rankPost_localStep_pin env σ threads cfg clearCfg h hr L rank initH hR hth hagt hsm
    hb htx (hctx a hth) (hal a hth) h256 hb31 hc8 hcN hgc hhc hvb hve hsums hst

/-! ### The `DL:120` zero (round 26, item 3, first parts)

`hz` of `genK22C_rankSeg_rowCount` asks that, when thread `tx` of rank CTA `bx` takes its count-2
step, the cells `[tx, col]` of the CTA's shared counts hold the `int32` zero. The clear share that
writes cell `[a, b]` belongs to thread `(2 a + b / 4) % 256` (`genK22_rankClear_cover`), so for
`a = tx` it is in general another thread's share. Three facts carry the zero:
1. the share's owner writes the zero in its count-0 segment (`k22_rankClear_zero`,
   `genK22_rankArm2_zero`: the `DL:119–120` arm writes it, at frame level);
2. that owner's count-0 step is behind thread `tx`'s count-2 step: once a thread of the CTA has
   issued 2 events, every thread has issued at least 1 (`genK22C_run_clearArrived`, the round-0
   analog of `genK22C_run_rankArrived`), and a thread's count-0 segment comes before its first
   event;
3. no step between them writes the cell. Not proved this round: it needs the head's suffix after
   `DL:120` at frame level (`genK22C_clearBarrier_segMem` gives the step's memory as the head
   walk's end frame), the footprints of the other count-0 segments (§38 to §40) and of the other
   threads' count-2 segments (own rows, §23), and their composition on the run. -/

/-- UNSIGNED helper (round 26). **The clear share of thread `t` writes the `int32` zero** into every
cell `[a, b]` of the `[256, 8]` view `r` that `genK22_rankClear_cover` assigns to `t`. -/
theorem k22_rankClear_zero {ag : Agent} {t : Nat} (hag : Ops.agentThread? ag = some t)
    (r : Expr.Region) (hext : r.extents = [256, 8]) (hdt : r.dtype = .int)
    (hax : r.axes = Expr.denseAxes [256, 8]) (σ : DistState) {a b : Nat} (ha : a < 256)
    (hb : b < 8) (hown : (2 * a + b / 4) % 256 = t) :
    ((Ops.threadClearContract ag r 0 256 4).effect σ).cell (rowCell8 r a b) = .of .int 0 := by
  obtain ⟨hmem, hz⟩ := genK22_rankClear_cover r hext ha hb
  have hrc : r.addrAt [a, b] = rowCell8 r a b := by
    simp [Expr.Region.addrAt, Expr.offsetOf, rowCell8, hax, Expr.denseAxes]
    omega
  rw [hrc, hown, ← show (Ops.agentThread? ag).getD 0 = t by rw [hag]; rfl] at hmem
  rw [Ops.threadClearContract] at *
  rw [← hz hdt]
  exact Ops.overlay_cell_of_mem σ _ hmem

/-- UNSIGNED helper (round 26). **`DL:119–120` writes the zero of its share**: after the rank arm's
allocation and clear, thread `t`'s cells `[a, b]` with `(2 a + b / 4) % 256 = t` of the CTA's
shared counts view hold the `int32` zero. -/
theorem genK22_rankArm2_zero (c : Worker) {g t : Nat} (hag : c.agent = .thread c.cta g t)
    (ht : t < 256) (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) {f f' : Expr.Frame}
    (h : (stmtsFx c [dl119, dl120Stmt]
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok f')
    {a b : Nat} (ha : a < 256) (hb : b < 8) (hown : (2 * a + b / 4) % 256 = t) :
    f'.memory.cell (rowCell8 (k22View c.storage c.cta c.tid rankShAlloc [256, 8]) a b) =
      .of .int 0 := by
  have hfind : c.allocs.find? (·.name == `tokens_per_rank_per_thread) = some rankShAlloc := by
    rw [hctx]; rfl
  obtain ⟨g1, e1, h⟩ := stmtsFx_cons_inv c _ h
  obtain ⟨g2, e2, h⟩ := stmtsFx_cons_inv c _ h
  obtain rfl : g2 = f' := Except.ok.inj h
  have v1 : (stmtFx c dl119 (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
      .ok { f with
        names := (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) ::
          f.names,
        fixed := rankShAlloc.name :: f.fixed } := by
    simp only [dl119, stmtFx, hfind, allocFx]
    exact allocate_rankSh_ok _ _ _ _ _ hk
  obtain rfl := Except.ok.inj (v1.symm.trans e1)
  have v2 := genK22_sharedClear_ok c hag ht rankShAlloc [256, 8] { f with
    names := (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) :: f.names,
    fixed := rankShAlloc.name :: f.fixed } (by simp [List.lookup, rankShAlloc]) rfl
  obtain rfl := Except.ok.inj (v2.symm.trans e2)
  exact k22_rankClear_zero (by rw [hag]; rfl) _ rfl rfl rfl _ ha hb hown

/-- UNSIGNED (round 26). **Every thread has arrived at the clear barrier once one has returned**
(the round-0 analog of `genK22C_run_rankArrived`). Under the premises of
`genK22C_run_rounds_noRace_seen`: if thread `a'` of rank CTA `bx` has issued at least 2 events on
the run's history, every thread `a` of that CTA has issued at least 1. -/
theorem genK22C_run_clearArrived (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    {vals : List (Name × Int)} (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genLaunchC env σ threads vals cfg clearCfg)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) sched f)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a) {g t g' t' : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) g t)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) g' t')
    (h2 : 2 ≤ seenOf f.history a'.threadAgent) : 1 ≤ seenOf f.history a.threadAgent := by
  have Rr := genK22C_rankRound_generated env σ threads (vals := vals) cfg clearCfg run hros hlen hnd
    hthr hinit hm
  have hp : K22PhaseProgram (f.history.filterMap Occurrence.event?) (Layout.layoutCta rank bx)
      members :=
    k22PhaseProgram_of_cut run (genK22C_startPhase env σ threads (vals := vals) cfg clearCfg)
      (genK22C_cutPhase env σ threads (vals := vals) cfg clearCfg
        (k22WalkSync_of_walkFacts threads cfg clearCfg) (k22WalkG_noLoopHide cfg clearCfg) hm hthr)
  obtain ⟨-, hlA⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank initH
    hloc hR run hp hagt
  obtain ⟨hissB, hlB⟩ := genK22C_thread_counts env σ threads (vals := vals) cfg clearCfg L rank
    initH hloc hR run hp hagt'
  have hj : 2 * 0 + 1 < seenOf (f.history.take f.history.length) a'.threadAgent := by
    rw [List.take_length]; omega
  obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissB hlB (m := 0) hj
  have hn := k22_seen_of_return Rr hp hlA hret (hm a hth _ _ hagt)
  have hmono := seenOf_take_mono f.history a.threadAgent (show w ≤ f.history.length by omega)
  rw [List.take_length] at hmono
  omega

/-- UNSIGNED (round 26). **The zero at the share owner's count-0 step, at run level.** A step of
the launch thread `a` of thread `t` of rank CTA `bx` from its start cursor, under the premises of
`genK22C_clearBarrier_segMem`, ends in a configuration whose memory holds the `int32` zero at the
image `k22φ (shRankAddr rank bx i col)` of every cell `[i, col]` of `t`'s clear share
(`(2 i + col / 4) % 256 = t`): the step's memory is the head walk's end frame
(`genK22C_clearBarrier_segMem`), which `DL:119–120` leaves with the zero (`genK22_rankArm2_zero`).
`hstR` is the P18 storage premise of the counts buffer. -/
theorem genK22C_clearStep_zero (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) {bx : Nat} {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    {s u : Config (Except String Cursor)} {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) {g t tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (hag : a.worker.agent = .thread a.worker.cta g t) (ht : t < 256)
    (hcta : a.worker.cta = Layout.layoutCta rank bx) (hctx : a.worker.allocs = k22Allocs)
    (hkc : K22Consts a.worker.consts)
    (hstR : a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hloop : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false)
    {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx a.worker (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (h3 : (stmtsFx a.worker ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g2 = .ok g3)
    (hn : SyncCut.threadsOf g3.names = .ok 256) (hk : SyncCut.phaseOf g3.names = .ok 0)
    (hst : step (genLaunchC env σL threads vals cfg clearCfg) s (.agent a.threadAgent) u)
    {i col : Nat} (hi : i < 256) (hc : col < 8) (hown : (2 * i + col / 4) % 256 = t) :
    u.mem.cell (k22φ L (Layout.shRankAddr rank bx i col)) = .of .int 0 := by
  rw [genK22C_clearBarrier_segMem env σL threads cfg clearCfg h he hr hth hpc htodo hsig hpend hterm
    hag hloop h1 hg1 h2 hg2 h3 hn hk hst]
  rw [k22RankArm_take2 cfg clearCfg h] at h3
  have hbase : (k22View a.worker.storage a.worker.cta a.worker.tid rankShAlloc [256, 8]).base =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", 0⟩ := by
    simp [k22View, Allocation.addr, rankShAlloc, AllocForm.space, hcta, hstR]
  rw [← rowCell8_shRank hbase L i col]
  exact genK22_rankArm2_zero a.worker hag ht hctx hkc h3 hi hc hown

/-- UNSIGNED helper (round 26, the carry of `genK22C_rankCounts_rows` for one cell). **A shared
cell of a rank CTA keeps its value along the rest of a run** when no segment of a thread of the
CTA writes it there: from a configuration `w` of `K22RunInv` on a run to `v`, segments of agents
outside the CTA cannot write it (`step_segWrite_shared`) and fire steps keep it
(`genK22C_cellKeepStep`). With `genK22C_clearStep_zero` at `w` this turns `hz` of
`genK22C_rankSeg_rowCount` into the no-write premise `hnw` on the rest of the run. -/
theorem genK22C_rankCell_carry (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σL threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {w v : Config (Except String Cursor)} {cs : Schedule} {bx : Nat} {q : Addr}
    (hq : q.space = .shared (Layout.layoutCta rank bx))
    (r : Run (genLaunchC env σL threads vals cfg clearCfg) w cs v)
    (h0 : K22RunInv cfg clearCfg L rank initH threads w)
    (hnw : ∀ x ch y cs', K22RunInv cfg clearCfg L rank initH threads x →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y →
      Run (genLaunchC env σL threads vals cfg clearCfg) y cs' v → ∀ g t pc,
      ch = .agent (.thread (Layout.layoutCta rank bx) g t) →
      x.pc (.thread (Layout.layoutCta rank bx) g t) = some (.ready pc) →
      q ∉ (((genLaunchC env σL threads vals cfg clearCfg).program
        (.thread (Layout.layoutCta rank bx) g t)).segment pc).writes x.mem) :
    v.mem.cell q = w.mem.cell q := by
  have hK : ∀ x ch y cs', K22RunInv cfg clearCfg L rank initH threads x →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y →
      Run (genLaunchC env σL threads vals cfg clearCfg) y cs' v →
      CellKeepStep (genLaunchC env σL threads vals cfg clearCfg) q x ch := by
    intro x ch y cs' hx st rest
    refine genK22C_cellKeepStep env σL threads cfg clearCfg L rank initH hx
      fun b pc hch hpc hw => ?_
    subst hch
    have hc := step_segWrite_shared st hpc hq hw
    obtain ⟨⟨u0, hR⟩, hsc⟩ := hx
    obtain ⟨c', t, rfl⟩ := hR.pcDomG b (by rw [hpc]; rfl)
    simp only [Agent.cta?, Option.some.injEq] at hc
    subst hc
    exact hnw x _ y cs' ⟨⟨u0, hR⟩, hsc⟩ st rest _ _ pc rfl hpc hw
  exact run_cell_frame_to (I := K22RunInv cfg clearCfg L rank initH threads)
    (k22RunInv_step env σL threads cfg clearCfg L rank initH hloc hscS) r hK h0


/-! ## 48. The `DL:120` zero at the row's count-2 configuration (round 27)

`hz` of `genK22C_rankSeg_rowCount` composed. On a run from the initial configuration to the
configuration `x2` of thread `tx`'s count-2 step (`K22Seg2`), the share owner `o` of cell
`[tx, col]` (thread `(2 tx + col / 4) % 256`) has issued an event (`genK22C_run_clearArrived`), so
the run splits at the first step after which `o` has left its start cursor or issued an event
(`run_split_first`). That step is `o`'s (other steps keep `o`'s cursor and count,
`step_keep_other`), from its start cursor, so it is `o`'s count-0 step and leaves the zero
(`genK22C_clearStep_zero`). From there the cell is carried to `x2` (`genK22C_rankCell_carryJ`,
the carry with an extra step invariant) by the no-write premise `hres`, asked only at steps from
configurations reachable from the initial configuration, of threads of the CTA, at counts up to
3, never at `o`'s count 0 (`o` has left its start cursor: the pin `run_pastPin`) and never at
`tx`'s own count 2 (`tx` is ready at count 2 at `x2`, so it took no count-2 step before). -/

/-- UNSIGNED helper (round 27). A step of another choice keeps agent `b`'s cursor and count. -/
theorem step_keep_other {P : Type} {l : Launch P} {s t : Config P} {ch : Choice}
    (st : step l s ch t) {b : Agent} (hch : ch ≠ .agent b) :
    t.pc b = s.pc b ∧ seenOf t.history b = seenOf s.history b := by
  refine ⟨?_, ?_⟩
  · cases ch with
    | delivery i => cases st; rfl
    | agent a => exact step_pc_frame st b (fun e => hch (by rw [e]))
  · cases st with
    | segment atPC code owner access success =>
      show seenOf (s.history ++ _) b = _
      rw [seenOf_append]
      simp [seenOf, issuedBy]
    | @fire a hd tl k final values atPC owned events =>
      show seenOf final.history b = _
      have hab : a ≠ b := fun e => hch (by rw [e])
      rw [fireGroup_history_k22 events, seenOf_append]
      simp [seenOf, issuedBy, hab]
    | deliver =>
      show seenOf (s.history ++ _) b = _
      rw [seenOf_append]
      simp [seenOf, issuedBy]

/-- UNSIGNED helper (round 27). **The past pin of agent `b` at count `k`**: `b` has issued at least
`k` events and either holds no ready cursor or has issued more than `k`. Every step keeps it. -/
theorem step_pastPin {P : Type} {l : Launch P} {s t : Config P} {ch : Choice}
    (st : step l s ch t) (b : Agent) (k : Nat)
    (hJ : k ≤ seenOf s.history b ∧
      ((∀ c, s.pc b ≠ some (.ready c)) ∨ k + 1 ≤ seenOf s.history b)) :
    k ≤ seenOf t.history b ∧ ((∀ c, t.pc b ≠ some (.ready c)) ∨ k + 1 ≤ seenOf t.history b) := by
  obtain ⟨new, hnew⟩ := step_history_ext st
  have hmono : seenOf s.history b ≤ seenOf t.history b := by rw [hnew, seenOf_append]; omega
  refine ⟨le_trans hJ.1 hmono, ?_⟩
  by_cases hch : ch = .agent b
  · subst hch
    cases hpc : s.pc b with
    | none =>
      cases st with
      | segment atPC => rw [hpc] at atPC; cases atPC
      | fire atPC => rw [hpc] at atPC; cases atPC
    | some cur =>
      cases cur with
      | ready pc =>
        rcases (step_segment_after hpc st).1 with h | ⟨e, tl, k', h⟩
        · exact .inl fun c => by rw [h]; simp
        · exact .inl fun c => by rw [h]; simp
      | waiting e tl k' =>
        cases st with
        | segment atPC => rw [hpc] at atPC; cases atPC
        | @fire _ e2 tl2 _ _ _ atPC owned events =>
          refine .inr ?_
          have h1 : ∀ (e : Emission) (es : List Emission),
              1 ≤ seenOf ((e :: es).map (Occurrence.issued b)) b := by
            intro e es
            simp [seenOf, issuedBy]
          show k + 1 ≤ seenOf _ b
          rw [fireGroup_history_k22 events, seenOf_append]
          have := hJ.1
          have := h1 e2 tl2
          omega
  · obtain ⟨hp, hs⟩ := step_keep_other st hch
    rcases hJ.2 with h | h
    · exact .inl (by rw [hp]; exact h)
    · exact .inr (by omega)

/-- UNSIGNED helper (round 27). The past pin along a run. -/
theorem run_pastPin {P : Type} {l : Launch P} {s t : Config P} {cs : Schedule}
    (r : Run l s cs t) (b : Agent) (k : Nat)
    (hJ : k ≤ seenOf s.history b ∧
      ((∀ c, s.pc b ≠ some (.ready c)) ∨ k + 1 ≤ seenOf s.history b)) :
    k ≤ seenOf t.history b ∧ ((∀ c, t.pc b ≠ some (.ready c)) ∨ k + 1 ≤ seenOf t.history b) := by
  induction r with
  | nil => exact hJ
  | cons st _ ih => exact ih (step_pastPin st b k hJ)

/-- UNSIGNED helper (round 27). A step invariant along a run. -/
theorem run_inv_of_step {P : Type} {l : Launch P} (I : Config P → Prop)
    (hI : ∀ x ch y, I x → step l x ch y → I y) {s t : Config P} {cs : Schedule}
    (r : Run l s cs t) (h : I s) : I t := by
  induction r with
  | nil => exact h
  | cons st _ ih => exact ih (hI _ _ _ h st)

/-- UNSIGNED helper (round 27). **A run splits where a property first holds**: if `Pr` fails at
`s` and holds at `v`, the run is a run to `x` where `Pr` fails, a step from `x` to `w` where it
holds, and a run from `w` to `v`. -/
theorem run_split_first {P : Type} {l : Launch P} (Pr : Config P → Prop) {s v : Config P}
    {cs : Schedule} (r : Run l s cs v) (hs : ¬ Pr s) (hv : Pr v) :
    ∃ x ch w cs1 cs2, Run l s cs1 x ∧ ¬ Pr x ∧ step l x ch w ∧ Pr w ∧ Run l w cs2 v := by
  revert hs hv
  induction r with
  | nil => intro hs hv; exact absurd hv hs
  | @cons s t u c cs st rest ih =>
    intro hs hv
    by_cases ht : Pr t
    · exact ⟨s, c, t, [], cs, .nil _, hs, st, ht, rest⟩
    · obtain ⟨x, ch, w, cs1, cs2, h1, h2, h3, h4, h5⟩ := ih ht hv
      exact ⟨x, ch, w, c :: cs1, cs2, .cons st h1, h2, h3, h4, h5⟩

/-- UNSIGNED helper (round 27). **`genK22C_rankCell_carry` with an extra step invariant `J`**: the
no-write premise is asked only at configurations of `K22RunInv` that also meet `J`. -/
theorem genK22C_rankCell_carryJ (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σL threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    (J : Config (Except String Cursor) → Prop)
    (hJ : ∀ x ch y, J x → step (genLaunchC env σL threads vals cfg clearCfg) x ch y → J y)
    {w v : Config (Except String Cursor)} {cs : Schedule} {bx : Nat} {q : Addr}
    (hq : q.space = .shared (Layout.layoutCta rank bx))
    (r : Run (genLaunchC env σL threads vals cfg clearCfg) w cs v)
    (h0 : K22RunInv cfg clearCfg L rank initH threads w) (hJ0 : J w)
    (hnw : ∀ x ch y cs', K22RunInv cfg clearCfg L rank initH threads x → J x →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y →
      Run (genLaunchC env σL threads vals cfg clearCfg) y cs' v → ∀ g t pc,
      ch = .agent (.thread (Layout.layoutCta rank bx) g t) →
      x.pc (.thread (Layout.layoutCta rank bx) g t) = some (.ready pc) →
      q ∉ (((genLaunchC env σL threads vals cfg clearCfg).program
        (.thread (Layout.layoutCta rank bx) g t)).segment pc).writes x.mem) :
    v.mem.cell q = w.mem.cell q := by
  have hK : ∀ x ch y cs', (K22RunInv cfg clearCfg L rank initH threads x ∧ J x) →
      step (genLaunchC env σL threads vals cfg clearCfg) x ch y →
      Run (genLaunchC env σL threads vals cfg clearCfg) y cs' v →
      CellKeepStep (genLaunchC env σL threads vals cfg clearCfg) q x ch := by
    intro x ch y cs' ⟨hx, hjx⟩ st rest
    refine genK22C_cellKeepStep env σL threads cfg clearCfg L rank initH hx
      fun b pc hch hpc hw => ?_
    subst hch
    have hc := step_segWrite_shared st hpc hq hw
    obtain ⟨⟨u0, hR⟩, hsc⟩ := hx
    obtain ⟨c', t, rfl⟩ := hR.pcDomG b (by rw [hpc]; rfl)
    simp only [Agent.cta?, Option.some.injEq] at hc
    subst hc
    exact hnw x _ y cs' ⟨⟨u0, hR⟩, hsc⟩ hjx st rest _ _ pc rfl hpc hw
  exact run_cell_frame_to (I := fun x => K22RunInv cfg clearCfg L rank initH threads x ∧ J x)
    (fun x ch y hx st => ⟨k22RunInv_step env σL threads cfg clearCfg L rank initH hloc hscS x ch y
      hx.1 st, hJ x ch y hx.2 st⟩) r hK ⟨h0, hJ0⟩

/-- UNSIGNED (round 27). **`hz` at the row's count-2 configuration.** Let `x2` be the configuration
of the count-2 step of launch thread `a` (thread `tx` of rank CTA `bx`, `K22Seg2` on a run from
the initial configuration), and `o` the launch thread of the share owner
`(2 tx + col / 4) % 256` of cell `[tx, col]`. Then `x2` holds the `int32` zero at the image of
`shRankAddr rank bx tx col`. The owner's count-0 step is on the run (`genK22C_run_clearArrived`,
`run_split_first`, `step_keep_other`) and writes the zero (`genK22C_clearStep_zero`); the carry
(`genK22C_rankCell_carryJ`) takes the no-write premise `hres`, asked at steps from reachable
configurations by threads of the CTA at counts up to 3 (`genK22C_run_rankArrived`: `a` is below
count 3 at `x2`), never at the owner's count 0 (`run_pastPin` from the owner's step) and never at
`a`'s count 2 (`run_pastPin` from such a step to `x2`, where `a` is ready at count 2). Named: the
owner's head runs `hheado` and P18's storage premise `hstRo`, the scoping step `hscS`, and `hres`.
-/
theorem genK22C_seg2_zero (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (hc : LoweredAllocs cfg)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hsc0 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx) (htx : tx < 256)
    {x2 y2 : Config (Except String Cursor)} {p2 : Cursor}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hS : K22Seg2 env σ threads vals cfg clearCfg σ a x2 y2 p2 k)
    {o : ScaleArgs} (htho : threads o.threadAgent = some o) {tO txo : Nat} {f0o : Expr.Frame}
    (hagto : o.threadAgent = .thread (Layout.layoutCta rank bx) (tO / 32) tO)
    (hago : o.worker.agent = .thread o.worker.cta (tO / 32) tO) (hto : tO < 256)
    (hctao : o.worker.cta = Layout.layoutCta rank bx) (hctxo : o.worker.allocs = k22Allocs)
    (hkco : K22Consts o.worker.consts)
    (hstRo : o.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (htxqo : evalQueryNat o `T.get_thread_binding none = .ok txo)
    (hf0o : o.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0o)
    (hheado : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg o.worker txo ((k22P0 cfg clearCfg f0o txo).frame σ') g1 g2 g3)
    {col : Nat} (hcol : col < 8) (hown : (2 * tx + col / 4) % 256 = tO)
    (hres : ∀ x ch y cs1 g t pc, Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs1 x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch = .agent (.thread (Layout.layoutCta rank bx) g t) →
      x.pc (.thread (Layout.layoutCta rank bx) g t) = some (.ready pc) →
      (∀ b : ScaleArgs, b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
        seenOf x.history b.threadAgent ≤ 3) →
      (.thread (Layout.layoutCta rank bx) g t = o.threadAgent →
        1 ≤ seenOf x.history (.thread (Layout.layoutCta rank bx) g t)) →
      (.thread (Layout.layoutCta rank bx) g t = a.threadAgent →
        seenOf x.history (.thread (Layout.layoutCta rank bx) g t) ≠ 2) →
      k22φ L (Layout.shRankAddr rank bx tx col) ∉
        (((genLaunchC env σ threads vals cfg clearCfg).program
          (.thread (Layout.layoutCta rank bx) g t)).segment pc).writes x.mem) :
    x2.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0 := by
  obtain ⟨⟨cs2, r2⟩, hpc2, hs2, -, -⟩ := hS
  have hstart : ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc o.threadAgent =
      some (.ready (.ok (k22P0 cfg clearCfg f0o txo))) := by
    have hst := genLaunchC_start_lowered env σ threads (vals := vals) cfg clearCfg hc htho htxqo
    rw [hf0o] at hst
    show Option.map _ _ = _
    rw [hst]
    rfl
  have h1o : 1 ≤ seenOf x2.history o.threadAgent :=
    genK22C_run_clearArrived cfg clearCfg L rank env σ threads initH hloc hR r2 hros hlen hnd hthr
      hinit hm htho hagto hagt (by omega)
  obtain ⟨x0, ch, w, cs1, cs3, r1, hx0, st, hw, r3⟩ := run_split_first
    (fun y => ¬ (y.pc o.threadAgent =
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc o.threadAgent ∧
        seenOf y.history o.threadAgent = 0)) r2
    (fun hn => hn ⟨rfl, by simp [Launch.initial, seenOf]⟩) (fun hn => by have := hn.2; omega)
  obtain ⟨hpx0, hsx0⟩ := Classical.not_not.1 hx0
  have hch : ch = .agent o.threadAgent := by
    by_contra hne
    obtain ⟨hp, hs⟩ := step_keep_other st hne
    exact hw ⟨hp.trans hpx0, hs.trans hsx0⟩
  subst hch
  have hpc0 : x0.pc o.threadAgent = some (.ready (.ok (k22P0 cfg clearCfg f0o txo))) :=
    hpx0.trans hstart
  obtain ⟨g1, g2, g3, hh1, hg1, hh2, hg2, hh3, hn, hk⟩ := hheado x0.mem
  have hz0 := genK22C_clearStep_zero env σ threads cfg clearCfg h he hr L rank (bx := bx) htho hpc0
    rfl rfl rfl rfl hago hto hctao hctxo hkco hstRo (k22LowBody_noLoopHide cfg clearCfg txo) hh1 hg1
    hh2 hg2 hh3 hn hk st htx hcol hown
  have rw' := k22_run_snoc r1 st
  have hI : K22RunInv cfg clearCfg L rank initH threads w :=
    run_inv_of_step _ (k22RunInv_step env σ threads cfg clearCfg L rank initH hloc hscS) rw'
      ⟨⟨u0, hR⟩, hsc0⟩
  have hpinw : 0 ≤ seenOf w.history o.threadAgent ∧
      ((∀ c, w.pc o.threadAgent ≠ some (.ready c)) ∨ 1 ≤ seenOf w.history o.threadAgent) := by
    refine ⟨Nat.zero_le _, .inl ?_⟩
    intro c
    rcases (step_segment_after hpc0 st).1 with e | ⟨e1, tl, k1, e⟩ <;> rw [e] <;> simp
  rw [genK22C_rankCell_carryJ env σ threads cfg clearCfg L rank initH hloc hscS
    (fun x => (∃ cs, Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs x) ∧
      0 ≤ seenOf x.history o.threadAgent ∧
        ((∀ c, x.pc o.threadAgent ≠ some (.ready c)) ∨ 1 ≤ seenOf x.history o.threadAgent))
    (fun x ch y hx st => ⟨⟨_, k22_run_snoc hx.1.choose_spec st⟩, step_pastPin st _ 0 hx.2⟩)
    (k22φ_shRank_space L rank bx tx col) r3 hI ⟨⟨_, rw'⟩, hpinw⟩ ?_, hz0]
  intro x ch y cs' _ ⟨⟨csx, rx⟩, hpin⟩ stx rest g t pc hch hpc
  subst hch
  refine hres x _ y csx g t pc rx stx rfl hpc ?_ ?_ ?_
  · intro b hb
    by_contra h4
    have h3 := genK22C_run_rankArrived cfg clearCfg L rank env σ threads initH hloc hR rx hros hlen
      hnd hthr hinit hm (a' := b) hth hagt hb (by omega)
    obtain ⟨ext, he⟩ := (Run.cons stx rest).history_ext
    rw [he, seenOf_append] at hs2
    omega
  · intro hb
    rw [hb] at hpc ⊢
    rcases hpin.2 with hn | hn
    · exact absurd hpc (hn _)
    · exact hn
  · intro hb h2
    rw [hb] at hpc h2 stx
    obtain ⟨hy, hyh⟩ := step_segment_after hpc stx
    have hpy : 2 ≤ seenOf y.history a.threadAgent ∧
        ((∀ c, y.pc a.threadAgent ≠ some (.ready c)) ∨ 2 + 1 ≤ seenOf y.history a.threadAgent) := by
      have hsy : seenOf y.history a.threadAgent = 2 := by
        rw [hyh, seenOf_append, h2]
        simp [seenOf, issuedBy]
      refine ⟨hsy.ge, .inl ?_⟩
      intro c
      rcases hy with e | ⟨e1, tl, k1, e⟩ <;> rw [e] <;> simp
    rcases (run_pastPin rest _ 2 hpy).2 with hn | hn
    · exact hn _ hpc2
    · omega

/-- UNSIGNED helper (round 27). **The occurrence of a segment step**: a segment step of `B` from a
configuration `x` reached by a run appends its occurrence at index `x.history.length`. -/
theorem k22_seg_occ {P : Type} {l : Launch P} {s0 x y : Config P} {cs : Schedule} {B : Agent}
    {pc : P} (rx : Run l s0 cs x) (st : step l x (.agent B) y) (hpc : x.pc B = some (.ready pc)) :
    Run l s0 (cs ++ [.agent B]) y ∧
      y.history[x.history.length]? = some (.segment B (((l.program B).segment pc).reads x.mem)
        (((l.program B).segment pc).writes x.mem)) ∧
      y.history.take x.history.length = x.history := by
  obtain ⟨-, hh⟩ := step_segment_after hpc st
  refine ⟨k22_run_snoc rx st, ?_, ?_⟩ <;> rw [hh] <;> simp

/-- UNSIGNED (round 27). **`hz` with the no-write premise discharged at counts 0, 1 and 3.** The
premises of `genK22C_seg2_zero`, with every thread of the CTA (the owner too) given by its bundle
`K22Count2Prem` and its start-frame premise `hfree0` (`hP`). A step of a thread of the CTA from a
reachable configuration is a matched thread's (`genLaunchC_segment_unmatched`); at count 0 it is
not the owner's, so it writes only local cells and its own clear shares (`genK22C_run_seg0_fp`,
`genK22C_headFp_of`), which miss the owner's share cell (`genK22_rankClear_cover`,
`k22HeadViews_share_disjoint`); counts 1 and 3 access nothing (`genK22C_run_seg1_noAccess`,
`genK22C_run_seg3_noAccess`). What stays named is the count-2 case of a thread other than `a`
(`hres2`). -/
theorem genK22C_seg2_zero_c2 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hsc0 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hP : ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx) (htx : tx < 256)
    {x2 y2 : Config (Except String Cursor)} {p2 : Cursor}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hS : K22Seg2 env σ threads vals cfg clearCfg σ a x2 y2 p2 k)
    {o : ScaleArgs} (htho : threads o.threadAgent = some o) {tO : Nat}
    (hagto : o.threadAgent = .thread (Layout.layoutCta rank bx) (tO / 32) tO)
    {col : Nat} (hcol : col < 8) (hown : (2 * tx + col / 4) % 256 = tO)
    (hres2 : ∀ x y cs1 (b : ScaleArgs) pc, threads b.threadAgent = some b →
      Run (genLaunchC env σ threads vals cfg clearCfg)
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) cs1 x →
      step (genLaunchC env σ threads vals cfg clearCfg) x (.agent b.threadAgent) y →
      (∃ g t, b.threadAgent = .thread (Layout.layoutCta rank bx) g t) →
      x.pc b.threadAgent = some (.ready pc) → seenOf x.history b.threadAgent = 2 →
      b.threadAgent ≠ a.threadAgent →
      k22φ L (Layout.shRankAddr rank bx tx col) ∉
        (((genLaunchC env σ threads vals cfg clearCfg).program b.threadAgent).segment pc).writes
          x.mem) :
    x2.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0 := by
  obtain ⟨-, hwago, f0o, Po, -⟩ := hP o htho _ _ hagto
  have hto : tO < 256 := Po.htx
  have hago : o.worker.agent = .thread o.worker.cta (tO / 32) tO := by rw [hwago, Po.hcta]
  refine genK22C_seg2_zero env σ threads cfg clearCfg h he hr L rank initH Po.hc hloc hscS hR hsc0
    hros hlen hnd hthr hinit hm hth hagt htx hS htho hagto hago hto Po.hcta Po.hctx Po.hk Po.hstR
    Po.htxq Po.hf0 (k22Count2Prem_hhead h hago Po) hcol hown ?_
  intro x ch y cs1 g t pc rx stx hch hpc h3 hno hna
  subst hch
  obtain ⟨b, hthb, hbA⟩ : K22Matched threads (.thread (Layout.layoutCta rank bx) g t) := by
    by_contra hn
    have hseg := genLaunchC_segment_unmatched env σ threads (vals := vals) cfg clearCfg hn pc x.mem
    cases stx with
    | segment atPC code _ _ success =>
      rw [hpc] at atPC
      cases atPC
      subst code
      rw [hseg] at success
      cases success
    | fire atPC => rw [hpc] at atPC; cases atPC
  obtain ⟨rfl, hwag, f0b, P, hfree0⟩ := hP b hthb g t hbA
  have hk3 := h3 b hbA
  rw [← hbA] at hpc stx hno hna ⊢
  intro hq
  have hA : b.threadAgent = .thread b.worker.cta (t / 32) t := by rw [hbA, P.hcta]
  have hag : b.worker.agent = .thread b.worker.cta (t / 32) t := by rw [hwag, P.hcta]
  have hownb := genK22C_hown_sim env σ threads (vals := vals) cfg clearCfg L rank initH hloc hR
    (A := b.threadAgent) (c := b.worker.cta) (t := t) hA
  have hh := k22Count2Prem_hhead h hag P
  obtain ⟨ry, hyi, hyt⟩ := k22_seg_occ rx stx hpc
  have hax : (Occurrence.segment b.threadAgent
      (((genLaunchC env σ threads vals cfg clearCfg).program b.threadAgent).segment pc |>.reads x.mem)
      (((genLaunchC env σ threads vals cfg clearCfg).program b.threadAgent).segment pc |>.writes x.mem)).access
        (k22φ L (Layout.shRankAddr rank bx tx col)) .store .plain := hq
  rcases (by omega : seenOf x.history b.threadAgent = 0 ∨ seenOf x.history b.threadAgent = 1 ∨
      seenOf x.history b.threadAgent = 2 ∨ seenOf x.history b.threadAgent = 3) with
    h0 | h1 | h2 | h3'
  · have hne : t ≠ tO := by
      rintro rfl
      have := hno (by rw [hbA, hagto])
      omega
    have hfp := genK22C_run_seg0_fp env σ threads cfg clearCfg h he hr L P.hc hthb hA hag P.htxq
      P.hf0 hh σ hownb (genK22C_headFp_of env σ threads cfg clearCfg h he hr hthb hag P.hctx P.hk
        hfree0 hh) ry hyi (by rw [hyt]; exact h0)
    rcases hfp.1 _ hq with ⟨c, u, hl⟩ | ⟨v, hv, hqv⟩
    · rw [k22φ_shRank_space] at hl
      cases hl
    · set r := k22View b.worker.storage b.worker.cta b.worker.tid rankShAlloc [256, 8]
      have hbase : r.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", 0⟩ := by
        simp [r, k22View, Allocation.addr, rankShAlloc, AllocForm.space, P.hcta, P.hstR]
      have hrc : r.addrAt [tx, col] = rowCell8 r tx col := by
        simp [r, Expr.Region.addrAt, Expr.offsetOf, rowCell8, k22View, Expr.denseAxes]
        omega
      have hcov := (genK22_rankClear_cover r rfl htx hcol).1
      rw [hrc, rowCell8_shRank hbase L tx col, hown] at hcov
      have hsv : b.worker.storage expShAlloc.name ≠ b.worker.storage rankShAlloc.name := by
        rw [show expShAlloc.name = `tokens_per_expert_per_thread from rfl,
          show rankShAlloc.name = `tokens_per_rank_per_thread from rfl, k22_storage_default,
          k22_storage_default]
        exact VeriTile.TileLang.DSL.atomicName_toString_ne
      exact hne (k22HeadViews_share_disjoint hsv hv (by simp [k22HeadViews, r]) hqv hcov)
  · exact genK22C_run_seg1_noAccess env σ threads cfg clearCfg h he hr L P.hc hthb hA hag P.htxq
      P.hf0 hh σ hownb ry hyi (by rw [hyt]; exact h1) hax
  · exact hres2 x y cs1 b pc hthb rx stx ⟨_, _, hbA⟩ hpc h2 (fun e => hna e h2) hq
  · exact genK22C_run_seg3_noAccess env σ threads cfg clearCfg h he hr L P.hc hthb hA hag P.htxq
      P.hf0 P.hctx hh σ hownb ry hyi (by rw [hyt]; exact h3') hax

/-- UNSIGNED (round 27). **`hz` at the row's count-2 configuration, from the CTA's bundles.**
`genK22C_seg2_zero_c2` with its count-2 case `hres2` discharged: a count-2 segment occurrence of
another thread `t` of the CTA has the rank segment's footprint (`genK22C_segOcc_rank2` with
`genK22C_hfr_init`), inside `k22TokLoopW` of `t` (`genK22C_rankSeg_framed`), which misses the hand
counts cell `[tx, col]` of thread `tx ≠ t` (`k22φ_handRankStore_excl`). Named: the scoping step
`hscS` and the initial scoping `hsc0`, the roster facts, and for every thread of the CTA its bundle
`K22Count2Prem` and `hfree0` (`hP`, which holds P18's storage premise `hstR`). -/
theorem genK22C_seg2_zeroR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hsc0 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hP : ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx) (htx : tx < 256)
    {x2 y2 : Config (Except String Cursor)} {p2 : Cursor}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hS : K22Seg2 env σ threads vals cfg clearCfg σ a x2 y2 p2 k)
    {o : ScaleArgs} (htho : threads o.threadAgent = some o) {tO : Nat}
    (hagto : o.threadAgent = .thread (Layout.layoutCta rank bx) (tO / 32) tO)
    (h256 : L.threads = 256) {col : Nat} (hcol : col < 8) (hcR : col < L.rankCount bx)
    (hown : (2 * tx + col / 4) % 256 = tO) :
    x2.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0 := by
  refine genK22C_seg2_zero_c2 env σ threads cfg clearCfg h he hr L rank initH hloc hscS hR hsc0
    hros hlen hnd hthr hinit hm hP hth hagt htx hS htho hagto hcol hown ?_
  intro x y cs1 b pc hthb rx stx ⟨g, t, hbA⟩ hpc h2 hne hq
  obtain ⟨rfl, hwag, f0b, P, -⟩ := hP b hthb g t hbA
  obtain ⟨ry, hyi, hyt⟩ := k22_seg_occ rx stx hpc
  obtain ⟨f, hf, -, -, he'⟩ := genK22C_segOcc_rank2 env σ threads cfg clearCfg h hr L rank initH
    hloc hR ry hthb hbA hwag P.hsm
    (genK22C_hfr_init env σ threads cfg clearCfg h he hr L rank bx initH hloc hR hthb hbA hwag hm
      hthr P)
    (by simp [Launch.initial]) hyi (by rw [hyt]; exact h2)
  injection he' with _ _ hW
  rw [hW] at hq
  have htb : tx ≠ t := fun e => hne (by rw [hbA, hagt, e])
  exact k22φ_handRankStore_excl L rank P.h8.le P.hsm P.hsm (.inr htb) b.worker.storage
    (.inr ⟨col, hcR, rfl⟩)
    (.inr ((genK22C_rankSeg_framed cfg clearCfg h hr L rank bx t b.worker P.hctx
      (k22Worker_allocsScoped b) h256 P.htx P.h8.le f hf).1 hq))

/-- UNSIGNED (round 27). **The row value at the row's own configuration, without `hz`.**
`genK22C_rankSeg_rowCount` at the count-2 step `x2 → y2` of `K22Seg2`, with `hz` from
`genK22C_seg2_zeroR` for every `col < rankCount`: the share owner of `[tx, col]` is a thread of the
table (`hall`). The frame premises of `genK22C_rankSeg_counts` at `x2` (`hf`, `hX`, `hfreeH`, `hdt`)
and the cursor facts stay named. -/
theorem genK22C_rankSeg_rowCountZ (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {u0 : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hsc0 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hP : ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx) (htx : tx < 256)
    {x2 y2 : Config (Except String Cursor)} {p2 : Cursor}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hS : K22Seg2 env σ threads vals cfg clearCfg σ a x2 y2 p2 k)
    (h256 : L.threads = 256) (hc8 : L.rankCount bx ≤ 8)
    (hall : ∀ t, t < 256 → ∃ o : ScaleArgs, threads o.threadAgent = some o ∧
      o.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t)
    {g0 t0 : Nat} (hag : a.worker.agent = .thread a.worker.cta g0 t0)
    (hctx : a.worker.allocs = k22Allocs)
    (ha : AllocsScoped a.worker) (hk8 : a.worker.consts.lookup `ranks_per_sm = some (.integer 8))
    (hsb : ∀ n ∈ k22TokNames, a.worker.storage `expert_begin ≠ a.worker.storage n)
    (hse : ∀ n ∈ k22TokNames, a.worker.storage `expert_end ≠ a.worker.storage n)
    (hbe : a.worker.storage `expert_begin ≠ a.worker.storage `expert_end)
    (h8 : L.ranksPerSM ≤ 8) (hB : L.numTokens < 2^31)
    (htodo : p2.todo = k22RankRest cfg clearCfg) (hsig : p2.signals = []) (hpend : p2.pending = none)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p2.frame x2.mem))
    (hX : K22SegExtra L rank bx tx a.worker.storage (p2.frame x2.mem))
    (hfreeH : ∀ m ∈ rankHeadScalars, (p2.frame x2.mem).names.lookup m = none)
    (hdt : ∀ rsh, (p2.frame x2.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false) :
    ∀ col, col < L.rankCount bx → y2.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) =
      .of .int (L.threadRankCount bx tx col) := by
  obtain ⟨⟨cs2, r2⟩, hpc2, hs2, hst2, hnx⟩ := id hS
  refine genK22C_rankSeg_rowCount env σ threads cfg clearCfg h hr L rank bx tx hth hag hctx ha hk8
    hsb hse hbe h256 htx h8 hB hpc2 htodo hsig hpend hf hX hfreeH hdt (fun col hc => ?_) hst2
  obtain ⟨o, htho, hagto⟩ := hall ((2 * tx + col / 4) % 256) (Nat.mod_lt _ (by omega))
  exact genK22C_seg2_zeroR env σ threads cfg clearCfg h he hr L rank initH hloc hscS hR hsc0 hros
    hlen hnd hthr hinit hm hP hth hagt htx hS htho hagto h256 (by omega) hc rfl

/-! ## 49. The range values at the count-4 frame; the tail's `topk_idx` footprint (round 28)

`hmem` of `genK22C_casePostR` asks, at a ready post-barrier cursor `p` of rank thread `tx`, the two
range values in memory. Writer 1's count-2 table `K22RankSegAt` holds `K22SegInv` at the count-2
frame and the rank segment's run to an end frame with `K22RankPostNames`.
`genK22C_rangeVals4_frame` is the link at frame level: the region `K22Base.rb` (`.re`) names at the
end frame is `k22LocalVar c tx rank_begin_idx` (`rank_end_idx`), because `K22RankPostNames` holds
there; `genK22C_rankBarrier_resume_names` gives `p` the end frame's names, fixed names and float
layer, so `eval_sc_stable` gives the values at every memory that agrees with the end frame on the two
scalars' cells. `genK22C_rangeVals4_cfg` is the configuration form: the count-2 step's memory is the
end frame's (`genK22C_rankSeg_segMem`), and `K22LocalEq` between the count-4 configuration and the
configuration after the count-2 step carries the cells (`k22LocalVar_mem_addr`).
`genK22C_rangeVals4_chainW` reads its premises off `K22ChainInvW'` (clause 4), with the count-2
table named on the runs to the count-2 configuration.

For writer 1's `K22TailTopkFp`: `genK22C_rankRed_writes_named` is the tail's write set without the
range values (the `sum` cells and the cells of the region `num_tokens_per_rank` names), and
`genK22C_tailTopkFpW` is `K22TailTopkFp` for the workers with the launch allocations
(`hctx`), a thread index and scoped allocations (`k22Worker_tid`, `k22Worker_allocsScoped`).
`K22TailTopkFp` itself quantifies over every worker, and the proof needs those three facts (the
`sum` allocation and the footprint's soundness), so its use sites should take
`genK22C_tailTopkFpW` at the launch worker. -/

/-- UNSIGNED helper (round 28). The cells of `k22LocalVar c t n` are the cells of the allocation
`n : int32` of thread `t` of CTA `c`. -/
theorem k22LocalVar_mem_addr {c : Cta} {t : Nat} {n : Name} {q : Addr}
    (hq : q ∈ regionSet (k22LocalVar c t n)) :
    q = (⟨n, .var (.string "int32") none⟩ : Allocation).addr c t q.offset := by
  obtain ⟨hs, hr⟩ := hq
  obtain ⟨sp, rg, off⟩ := q
  simp only [k22LocalVar, Allocation.addr] at hs hr ⊢
  rw [hs, hr]

/-- UNSIGNED (round 28). **The range values at the count-4 frame, frame level.** Let `p2` be a
cursor of launch thread `a` (thread `tx` of CTA `a.worker.cta = layoutCta rank bx`) holding
`k22RankRest`, with writer 1's count-2 table `K22RankSegAt` at memory `m2`, whose next step at `m2`
emits a group `e` with continuation `k`; let `k vs = p3`, let `p3`'s cut at `σ3` emit the return
(half 3) with continuation `k3`, and `k3 ws = p`. Then the rank segment runs from `p2`'s frame to an
end frame `f'`, the region `K22Base.rb` names at `f'` is `k22LocalVar c tx rank_begin_idx` (and
`.re`'s is `k22LocalVar c tx rank_end_idx`), and at every memory `τ` that agrees with `f'` on the
cells of those two regions, `p`'s frame evaluates the two range scalars to the head's values. -/
theorem genK22C_rangeVals4_frame (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) {bx tx g : Nat} (a : ScaleArgs)
    (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hag : a.worker.agent = .thread a.worker.cta g tx)
    (hctx : a.worker.allocs = k22Allocs) (h256 : L.threads = 256) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) {p2 : Cursor} {m2 : DistState}
    (hseg : K22RankSegAt cfg clearCfg L rank a bx tx p2 m2)
    (htodo : p2.todo = k22RankRest cfg clearCfg)
    {e : Emission} {es : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p2) m2 = .emitGroup e es k)
    {vs : List (Option VeriTile.Triton.MemCell)} {p3 : Cursor} (hp3 : k vs = .ok p3)
    {σ3 : DistState} {k3 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hc3 : p3.cutAfter a.worker a.signalRegion (p3.frame σ3) =
      .ok (.emitGroup ⟨a.worker.agent, SyncCut.half a.worker.cta 256 3, .noValue⟩ [] k3))
    {ws : List (Option VeriTile.Triton.MemCell)} {p : Cursor} (hp : k3 ws = .ok p) :
    ∃ f', (stmtsFx a.worker (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
          (p2.frame m2) = .ok f' ∧
      (∀ r, f'.names.lookup `rank_begin_idx = some (.region r) →
        r = k22LocalVar a.worker.cta tx `rank_begin_idx) ∧
      (∀ r, f'.names.lookup `rank_end_idx = some (.region r) →
        r = k22LocalVar a.worker.cta tx `rank_end_idx) ∧
      ∀ τ : DistState,
        (∀ q, q ∈ regionSet (k22LocalVar a.worker.cta tx `rank_begin_idx) ∨
          q ∈ regionSet (k22LocalVar a.worker.cta tx `rank_end_idx) →
          τ.cell q = f'.memory.cell q) →
        Expr.eval (p.frame τ) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) ∧
        Expr.eval (p.frame τ) (sc `rank_end_idx) =
          .ok (.integer (L.rankBegin bx + L.rankCount bx)) := by
  obtain ⟨hsig, hpend, hterm, hS, -, -, gE, hgE, hthr, hph, hPN⟩ := hseg
  obtain ⟨hk', hn'⟩ := genK22C_rankSeg_syncNames cfg clearCfg h hr a.worker _ hctx
    (k22Worker_tid a) hgE
  obtain ⟨f', hrun, hnm, -, hfl⟩ := genK22C_rankBarrier_resume_names cfg clearCfg h hr a.worker
    a.signalRegion htodo hsig hpend hterm hag hctx (k22Worker_tid a) (hn'.symm.trans hthr)
    (hk'.symm.trans hph) m2 hnext hp3 hc3 hp
  obtain rfl : gE = f' := by rw [hgE] at hrun; exact Except.ok.inj hrun
  obtain ⟨-, -, -, hfi', -, ⟨rb', re', hlb', hle', hrb', hre'⟩, -⟩ := hPN
  rw [← hcta] at hrb' hre'
  obtain ⟨-, -, hg⟩ := genK22C_rankSeg_framed cfg clearCfg h hr L rank bx tx a.worker hctx
    (k22Worker_allocsScoped a) h256 htx h8 (p2.frame m2) hS
  obtain ⟨⟨⟨hB, -⟩, -⟩, -⟩ := hg gE hgE
  obtain ⟨-, -, -, ⟨rb, hrb, -, hvb⟩, ⟨re, hre, -, hve⟩⟩ := hB
  have hrbe : rb = k22LocalVar a.worker.cta tx `rank_begin_idx := by
    rw [hlb'] at hrb; injection hrb with hrb; injection hrb with hrb; rw [← hrb, hrb']
  have hree : re = k22LocalVar a.worker.cta tx `rank_end_idx := by
    rw [hle'] at hre; injection hre with hre; injection hre with hre; rw [← hre, hre']
  refine ⟨gE, hgE, fun r hl => ?_, fun r hl => ?_, fun τ hτ => ⟨?_, ?_⟩⟩
  · rw [hlb'] at hl; injection hl with hl; injection hl with hl; rw [← hl, hrb']
  · rw [hle'] at hl; injection hl with hl; injection hl with hl; rw [← hl, hre']
  · have hlb : gE.names.lookup `rank_begin_idx = some (.region rb) := by rw [hlb', hrbe, hrb']
    rw [eval_sc_stable (W := {q | q ∉ regionSet rb}) hlb (fun q hq hW => hW hq)
      (hnm _ (by decide)) hfl (fun q hq => hτ q (.inl (by
        rw [← hrbe]; exact Classical.not_not.1 hq)))]
    exact hvb
  · have hle : gE.names.lookup `rank_end_idx = some (.region re) := by rw [hle', hree, hre']
    rw [eval_sc_stable (W := {q | q ∉ regionSet re}) hle (fun q hq hW => hW hq)
      (hnm _ (by decide)) hfl (fun q hq => hτ q (.inr (by
        rw [← hree]; exact Classical.not_not.1 hq)))]
    exact hve

/-- UNSIGNED (round 28). **The range values at the count-4 frame, configuration form.** At the
count-2 step `x2 → y2` of launch thread `a` (its cursor `p2` holds `k22RankRest` and writer 1's
count-2 table `K22RankSegAt`, and its next step emits `k22Half a 2` with continuation `k`), with the
resumptions `k vs = p3`, the return cut of `p3` and `k3 ws = p`, and the thread's local cells
agreeing between a configuration `x` and `y2` (`K22LocalEq`, clause 4 of `K22ChainInvW'`), `p`'s
frame at `x` evaluates the two range scalars to the head's values: the first two parts of `hmem`
of `genK22C_casePostR`. -/
theorem genK22C_rangeVals4_cfg (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) {bx tx g : Nat}
    {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hag : a.worker.agent = .thread a.worker.cta g tx)
    (hctx : a.worker.allocs = k22Allocs) (h256 : L.threads = 256) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) {x2 y2 x : Config (Except String Cursor)} {p2 : Cursor}
    (hpc2 : x2.pc a.threadAgent = some (.ready (.ok p2)))
    (hseg : K22RankSegAt cfg clearCfg L rank a bx tx p2 x2.mem)
    (htodo : p2.todo = k22RankRest cfg clearCfg)
    (st2 : step (genLaunchC env σL threads vals cfg clearCfg) x2 (.agent a.threadAgent) y2)
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p2) x2.mem = .emitGroup (k22Half a 2) [] k)
    {vs : List (Option VeriTile.Triton.MemCell)} {p3 : Cursor} (hp3 : k vs = .ok p3)
    {σ3 : DistState} {k3 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hc3 : p3.cutAfter a.worker a.signalRegion (p3.frame σ3) = .ok (.emitGroup (k22Half a 3) [] k3))
    {ws : List (Option VeriTile.Triton.MemCell)} {p : Cursor} (hp : k3 ws = .ok p)
    (hE : K22LocalEq a.worker.cta tx x y2) :
    Expr.eval (p.frame x.mem) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) ∧
      Expr.eval (p.frame x.mem) (sc `rank_end_idx) =
        .ok (.integer (L.rankBegin bx + L.rankCount bx)) := by
  have hsig : p2.signals = [] := hseg.1
  have hpend : p2.pending = none := hseg.2.1
  obtain ⟨f', hrun, -, -, hV⟩ := genK22C_rangeVals4_frame cfg clearCfg h hr L rank a hcta hag hctx
    h256 htx h8 hseg htodo hnext hp3 hc3 hp
  obtain ⟨f'', hrun', hy2⟩ := genK22C_rankSeg_segMem env σL threads cfg clearCfg h hr hth hpc2 htodo
    hsig hpend st2
  obtain rfl : f'' = f' := by rw [hrun] at hrun'; exact (Except.ok.inj hrun').symm
  refine hV x.mem fun q hq => ?_
  rcases hq with hq | hq <;>
  · rw [k22LocalVar_mem_addr hq, hE _ rfl, hy2]

/-- UNSIGNED (round 28). **The range values at the count-4 frame from `K22ChainInvW'`.** At a
configuration `x` with `K22ChainInvW'` of launch thread `a` (thread `tx` of rank CTA `bx`), where
`a` has issued 4 events and is ready at `p`, `p`'s frame evaluates the two range scalars to the
head's values, given the count-2 table `hseg2`: at every configuration on a run from the initial
one where `a` is ready at count 2, its cursor holds `k22RankRest` and `K22RankSegAt`. -/
theorem genK22C_rangeVals4_chainW (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) {bx tx g : Nat}
    {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hag : a.worker.agent = .thread a.worker.cta g tx)
    (hctx : a.worker.allocs = k22Allocs) (h256 : L.threads = 256) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (σI : DistState) {f0 : Expr.Frame} {g' t : Nat}
    (hseg2 : ∀ (x2 : Config (Except String Cursor)) (p2 : Cursor),
      (∃ cs, Run (genLaunchC env σL threads vals cfg clearCfg)
        ((genLaunchC env σL threads vals cfg clearCfg).initial σI) cs x2) →
      x2.pc a.threadAgent = some (.ready (.ok p2)) → seenOf x2.history a.threadAgent = 2 →
      p2.todo = k22RankRest cfg clearCfg ∧ K22RankSegAt cfg clearCfg L rank a bx tx p2 x2.mem)
    {x : Config (Except String Cursor)}
    (hI : K22ChainInvW' env σL threads vals cfg clearCfg σI a g' tx t f0 x)
    (h4 : seenOf x.history a.threadAgent = 4) {p : Cursor}
    (hpc : x.pc a.threadAgent = some (.ready (.ok p))) :
    Expr.eval (p.frame x.mem) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) ∧
      Expr.eval (p.frame x.mem) (sc `rank_end_idx) =
        .ok (.integer (L.rankBegin bx + L.rankCount bx)) := by
  obtain ⟨x2, y2, p2, k, vs, p3, σ3, k3, ws, ⟨rx2, hx2, h2, st2, hn2⟩, hk, hc3, hw, hE, -⟩ :=
    hI.2.2.2.1 h4 p hpc
  obtain ⟨htodo, hseg⟩ := hseg2 x2 p2 rx2 hx2 h2
  exact genK22C_rangeVals4_cfg env σL threads cfg clearCfg h hr L rank hth hcta hag hctx h256 htx
    h8 hx2 hseg htodo st2 hn2 hk hc3 hw hE

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 28). **The rank reduction's writes without the range values**
(`DL:147–152`). With `threads = 256`, `i` not fixed and `num_tokens_per_rank` bound to `rout`, the
reduction writes only the cells of `sum` and cells of `rout`: the store `DL:152` indexes
`num_tokens_per_rank` (`indexCell_region`), whatever the index's value, and a guard that is not a
boolean writes nothing. -/
theorem genK22C_rankRed_writes_named (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame}
    {rout : Expr.Region}
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hout : f.names.lookup `num_tokens_per_rank = some (.region rout)) :
    (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f ⊆
      regionSet (k22Var ctx `sum) ∪ regionSet rout := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → p ∈ Expr.indexCell g n cs → p ∈ regionSet r :=
    fun hl hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hp'
  rw [dl118C_tail cfg clearCfg h hr, (stmtsFx_single_fp ctx lib _ f).1]
  rcases hgv : Expr.eval f rankRedGuard with e | v
  · simp only [stmtFx, Fx.cond, hgv]; exact Set.empty_subset _
  cases v
  case boolean b =>
    rw [(stmtFx_branch_fp ctx lib hgv).1]
    cases b
    · simp [stmtsFx, Fx.ok]
    rw [if_pos rfl]
    have hfs : ctx.allocs.find? (·.name == `sum) = some ⟨`sum, .var (.string "int32") none⟩ := by
      rw [hctx]; rfl
    obtain ⟨f1, e1, hn1, -, -⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
    have hfx1 := stmtFx_var_fixed ctx lib htid `sum hfs e1
    refine stmtsFx_cons_writes_sub ?_ fun g1 hg1 => ?_
    · simp only [redAlloc, stmtFx, hfs, allocFx]; exact fun _ h => h.elim
    have e1' : (stmtFx ctx redAlloc lib).run f = .ok f1 := e1
    rw [e1'] at hg1
    cases hg1
    have hs1 : f1.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
      rw [hn1]; simp [List.lookup]
    refine stmtsFx_cons_writes_sub ?_ fun f2 h2 => ?_
    · intro p hp
      simp only [redInit, stmtFx, stepFx, Expr.stepWrites] at hp
      exact .inl (hloc hs1 hp)
    have h2' : Expr.step f1 redInit = .ok f2 := by simpa only [redInit, stmtFx, stepFx] using h2
    have hn2 : f2.names = f1.names := step_store_names h2'
    have hs2 : f2.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn2]; exact hs1
    have hfx2 : f2.fixed = f1.fixed := (step_fields h2').1
    have hLW : (stmtFx ctx rankRedLoop lib).writes f2 ⊆ regionSet (k22Var ctx `sum) := by
      have hif : f2.fixed.contains `i = Bool.false := by
        rw [hfx2, hfx1]; simpa using hfi
      have hth2 : f2.names.lookup `threads = some (.integer 256) := by
        rw [hn2, hn1, lookup_cons_ne (by decide)]; exact hth
      have h0 : intBound f2 (.integer 0) = .ok 0 := by
        simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
      have hTb : intBound f2 (.ident `threads) = .ok 256 := by
        simp [intBound, eval_ident hth2, bind, Except.bind, pure, Except.pure]
      have h1 : intBound f2 (.integer 1) = .ok 1 := by
        simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
      have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [rankRedAdd]⟩ =
          .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
        unfold loopPlan
        rw [serialPlan_unit _ _ _ _ _ _ _ hif h0 hTb h1 [rankRedAdd]]
        have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
            List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
        simp [key]
      obtain ⟨hw, -⟩ := stmtFx_loop_fp ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
        (it := `T.serial) (code := [rankRedAdd]) rfl hplan
      show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [rankRedAdd]) lib).writes f2 ⊆ _
      rw [hw]
      refine (Fx.iter_fp (fun b => Fx.scope b (stmtsFx ctx [rankRedAdd] lib))
        (fun g => ∃ σ', g = expFrame f2 σ' [])
        (fun b => ∃ k : Nat, b = [(`i, Expr.Scalar.integer ((0 : Int) + k))]) _ Set.univ
        (fun x hx g hg => ?_)
        ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))])
        (fun b hb => by
          obtain ⟨k, -, rfl⟩ := List.mem_map.1 hb
          exact ⟨k, rfl⟩) f2 ⟨f2.memory, rfl⟩).1
      obtain ⟨k, rfl⟩ := hx
      obtain ⟨σ', rfl⟩ := hg
      obtain ⟨hw', -⟩ := scope_expFrame_fp (stmtsFx ctx [rankRedAdd] lib) f2 σ'
        [(`i, Expr.Scalar.integer ((0 : Int) + k))] []
      refine ⟨?_, fun _ _ => trivial, fun g hg => ?_⟩
      · rw [hw', (stmtsFx_single_fp ctx lib _ _).1]
        intro p hp
        simp only [rankRedAdd, stmtFx, stepFx, Expr.stepWrites] at hp
        refine hloc (r := k22Var ctx `sum) ?_ hp
        show ((`i, _) :: f2.names).lookup `sum = _
        rw [lookup_cons_ne (by decide)]; exact hs2
      · rw [scope_expFrame] at hg
        obtain ⟨after, -, hg⟩ := Expr.bind_ok hg
        cases hg
        exact ⟨after.memory, rfl⟩
    refine stmtsFx_cons_writes_sub (fun p hp => .inl (hLW hp)) fun f3 h3 => ?_
    have hn3 : f3.names = f2.names := stmtFx_loop_names ctx lib h3
    rw [(stmtsFx_single_fp ctx lib _ _).1]
    intro p hp
    simp only [rankRedStore, stmtFx, stepFx, Expr.stepWrites] at hp
    exact .inr (hloc (by rw [hn3, hn2, hn1, lookup_cons_ne (by decide)]; exact hout) hp)
  all_goals (simp only [stmtFx, Fx.cond, hgv, Fx.fail]; exact Set.empty_subset _)

/-- UNSIGNED (round 28). **Writer 1's `K22TailTopkFp` for a worker with the launch allocations, a
thread index and scoped allocations.** From a cursor with `K22RankPostPin` (which gives
`threads = 256`, `i` not fixed and `num_tokens_per_rank` bound to the rank's
`num_tokens_per_rank` tensor), a successful run of `k22RankPost` keeps every `topk_idx` cell of
every rank: the run writes only `sum`'s thread-local cells and cells of the region
`num_tokens_per_rank` (`genK22C_rankRed_writes_named`), and the frame part of the footprint's
soundness (`stmtsFx_sound_lib`) keeps every other cell. -/
theorem genK22C_tailTopkFpW (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (c : Worker) (tx : Nat) (p : Cursor) (σ : DistState) (g : Expr.Frame)
    (hctx : c.allocs = k22Allocs) (htid : c.tid.isSome = Bool.true) (ha : AllocsScoped c)
    (hpin : K22RankPostPin cfg clearCfg L c.cta tx p)
    (hrun : (stmtsFx c (k22RankPost cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run (p.frame σ) = .ok g)
    (o : Nat) :
    g.memory.cell ⟨.global rank, "topk_idx", o⟩ = σ.cell ⟨.global rank, "topk_idx", o⟩ := by
  obtain ⟨-, -, -, -, ns, hn, -, hth, -, hfi, -, -, ⟨rout, hout, hob, -⟩⟩ := hpin
  have hL : ∀ m : Name, (m == SyncCut.phaseName) = Bool.false →
      (p.frame σ).names.lookup m = ns.lookup m := fun m hm => by
    show p.names.lookup m = _
    rw [hn, lookup_cons_ne hm, lookup_cons_ne hm]
  have hW := genK22C_rankRed_writes_named cfg clearCfg h hr c hctx htid (f := p.frame σ)
    (by rw [hL _ (by decide)]; exact hth) hfi (by rw [hL _ (by decide)]; exact hout)
  refine (stmtsFx_sound_lib c (contractsSoundAt_threadLibraryAt c k22Plan) ha _).frame _ g hrun _
    fun hq => ?_
  rcases hW hq with hq | hq
  · have hl := (k22Var_ownLocal c `sum hq).2
    simp [localCells] at hl
  · have hq2 := hq.2
    rw [hob] at hq2
    simp at hq2

/-- UNSIGNED helper (round 28). **`hown` at one step, from the relation** (the one-step core of
`genK22C_hown_sim`, with no run and no `LocalStep`): a step from a configuration related by
`K22SimRel`, of a choice other than thread `A = (c, t / 32, t)`, appends no occurrence owned by a
thread `(c, ·, t)`. On a chain (`K22Reach`) every step starts from a related pair, so this is the
form the chain lemmas use. -/
theorem genK22C_hown_rel (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {x y : Config (Except String Cursor)} {u : Config K22PC}
    (hRx : K22SimRel cfg clearCfg L rank initH x u) {ch : Choice}
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y) {A : Agent} {c : Cta} {t : Nat}
    (hA : A = .thread c (t / 32) t) (hch : ch ≠ .agent A) :
    ∀ ext, y.history = x.history ++ ext → ∀ o ∈ ext, ∀ g', o.owner ≠ .thread c g' t := by
  intro ext he o ho g' hog
  have hdom : ∀ b, (x.pc b).isSome → b ≠ A → ∀ g'', b ≠ .thread c g'' t := by
    intro b hb hbA g'' hbe
    obtain ⟨c', tx', rfl⟩ := hRx.pcDomG b hb
    simp only [Agent.thread.injEq] at hbe
    obtain ⟨rfl, -, rfl⟩ := hbe
    exact hbA hA.symm
  cases st with
  | @segment b pc seg mem atPC code _ _ _ =>
    have hb : b ≠ A := fun e => hch (by rw [e])
    have := List.append_cancel_left he.symm
    subst this
    simp only [List.mem_singleton] at ho
    subst ho
    exact hdom b (by rw [atPC]; rfl) hb g' hog
  | @fire b hd tl k final values atPC owned events =>
    have hb : b ≠ A := fun e => hch (by rw [e])
    have hh := fireGroup_history_eq events
    have := List.append_cancel_left (he.symm.trans hh)
    subst this
    obtain ⟨e, hem, rfl⟩ := List.mem_map.1 ho
    have hw := owned e hem
    obtain ⟨c', tx', hbe⟩ := hRx.pcDomG b (by rw [atPC]; rfl)
    subst hbe
    simp only [Agent.within] at hw
    exact hdom _ (by rw [atPC]; rfl) hb g' (hw ▸ hog)
  | deliver outstanding =>
    rw [hRx.pendG] at outstanding
    simp at outstanding

/-- UNSIGNED helper (round 28). **Another agent's step keeps a thread's local cells, from the
relation**: `k22LocalEq_step` with its occurrence premise from `genK22C_hown_rel`. This is the
other-agent part of the local-cell survival that `K22RankSegMem` (count 0 to 2) and the count-2 to
count-4 carry of §49 need on chains. -/
theorem k22LocalEq_step_rel (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {x y v : Config (Except String Cursor)} {u : Config K22PC}
    (hRx : K22SimRel cfg clearCfg L rank initH x u) {ch : Choice}
    (st : step (genLaunchC env σ threads vals cfg clearCfg) x ch y) {c : Cta} {t : Nat}
    (hch : ch ≠ .agent (.thread c (t / 32) t)) (h : K22LocalEq c t x v) : K22LocalEq c t y v :=
  k22LocalEq_step env σ threads cfg clearCfg st (g := t / 32)
    (fun ext he o ho => .inl (genK22C_hown_rel env σ threads cfg clearCfg L rank initH hRx st rfl
      hch ext he o ho)) h

/-! ## 50. The `DL:120` zero on chains (round 29)

§48 reached `hz` through runs from the initial configuration under the whole-launch `LocalStep`
premise `hloc`, which the assembly of `LocalStepR` cannot supply (it is what that assembly
proves). This section restates the base of §48 on `K22Reach` chains: every configuration of a chain
is related (`simReach_rel`), so the relation comes from the chain, not from `hloc`.

- `simReach_segment_origin`, `simReach_issued_origin`: the origin of an occurrence of a chain's
  end history is a configuration of the chain (`run_segment_origin`, `run_issued_origin` with the
  chain in place of a step invariant).
- `genK22C_issued_halfR`, `genK22C_seen_eq_phaseCountR`, `genK22C_thread_countsR`: the per-thread
  count facts on a chain from the initial configuration.
- `genK22C_clearArrivedR`, `genK22C_rankArrivedR`: the clear-barrier and DL-85 arrivals on a chain.
- `simReach_cell_keepP`: a cell along a chain, with the prefix chain at every step.
- `genK22C_seg2_zeroC`: `genK22C_seg2_zero` on a chain, with the no-write premise asked at steps
  from configurations of the chain, and no `hloc`. -/

section ReachOrigin
variable {P Q : Type} {lg : Launch P} {lh : Launch Q} {initH : DistState}
  {TR : List Occurrence → Cta → Nat → Option (VeriTile.Dist.Cursor P) →
    Option (VeriTile.Dist.Cursor Q) → Prop}
  {Occ : List Occurrence → Occurrence → List Occurrence → Prop} {s0 : Config P} {u0 : Config Q}

/-- UNSIGNED helper (round 29). **The origin of a segment occurrence on a chain**: a segment
occurrence at position `i` of the end history, past the start, was appended by a segment step from
a configuration `t` of the chain, whose history is the first `i` occurrences. -/
theorem simReach_segment_origin {f : Config P} {fh : Config Q}
    (h : SimReach lg lh initH TR Occ s0 u0 f fh) {i : Nat} {A : Agent} {R W : Set Addr}
    (hi : s0.history.length ≤ i) (hx : f.history[i]? = some (.segment A R W)) :
    ∃ (t : Config P) (th : Config Q) (pc : P), SimReach lg lh initH TR Occ s0 u0 t th ∧
      t.history = f.history.take i ∧ t.pc A = some (.ready pc) ∧
      R = ((lg.program A).segment pc).reads t.mem ∧
      W = ((lg.program A).segment pc).writes t.mem := by
  induction h with
  | init => have := (List.getElem?_eq_some_iff.1 hx).1; omega
  | @next s s' u u' ch cs hr st _ _ ih =>
    obtain ⟨ext, he⟩ := step_history_ext st
    by_cases hlt : i < s.history.length
    · rw [he, List.getElem?_append_left hlt] at hx
      obtain ⟨t, th, pc, h1, h2, h3, h4, h5⟩ := ih hx
      exact ⟨t, th, pc, h1, by rw [h2, he, List.take_append_of_le_length hlt.le], h3, h4, h5⟩
    · rw [he, List.getElem?_append_right (by omega)] at hx
      cases st with
      | @segment a pc seg mem atPC code _ _ _ =>
        have := List.append_cancel_left he.symm
        subst this
        rcases hk : i - s.history.length with _ | k
        · rw [hk] at hx
          simp only [List.getElem?_cons_zero, Option.some.injEq, Occurrence.segment.injEq] at hx
          obtain ⟨rfl, rfl, rfl⟩ := hx
          obtain rfl : i = s.history.length := by omega
          exact ⟨s, u, pc, hr, by simp, atPC, by rw [code], by rw [code]⟩
        · rw [hk] at hx; simp at hx
      | fire _ _ events =>
        have := List.append_cancel_left (he.symm.trans (fireGroup_history_eq events))
        subst this
        rcases hk : i - s.history.length with _ | k <;> rw [hk] at hx <;> simp at hx
      | deliver =>
        have := List.append_cancel_left he.symm
        subst this
        rcases hk : i - s.history.length with _ | k <;> rw [hk] at hx <;> simp at hx

/-- UNSIGNED helper (round 29). **The origin of an issued occurrence on a chain**: an issued
occurrence at position `w` of the end history, past the start, was appended by a fire from a
waiting cursor at a configuration `t` of the chain. -/
theorem simReach_issued_origin {f : Config P} {fh : Config Q}
    (h : SimReach lg lh initH TR Occ s0 u0 f fh) {w : Nat} {A : Agent} {x : Emission}
    (hw : s0.history.length ≤ w) (hx : f.history[w]? = some (.issued A x)) :
    ∃ (t : Config P) (th : Config Q) (e0 : Emission) (tl : List Emission)
      (kont : List (Option VeriTile.Triton.MemCell) → P),
      SimReach lg lh initH TR Occ s0 u0 t th ∧ t.history.length ≤ w ∧
      t.pc A = some (.waiting e0 tl kont) ∧ (∀ y ∈ e0 :: tl, y.actor.within A) ∧
      (e0 :: tl)[w - t.history.length]? = some x := by
  induction h with
  | init => have := (List.getElem?_eq_some_iff.1 hx).1; omega
  | @next s s' u u' ch cs hr st _ _ ih =>
    obtain ⟨ext, he⟩ := step_history_ext st
    by_cases hlt : w < s.history.length
    · rw [he, List.getElem?_append_left hlt] at hx
      exact ih hx
    · rw [he, List.getElem?_append_right (by omega)] at hx
      cases st with
      | segment =>
        have := List.append_cancel_left he.symm
        subst this
        rcases hk : w - s.history.length with _ | k <;> rw [hk] at hx <;> simp at hx
      | @fire a e0 tl kont final values atPC owned events =>
        have := List.append_cancel_left (he.symm.trans (fireGroup_history_eq events))
        subst this
        rw [List.getElem?_map] at hx
        obtain ⟨y, hy, hyx⟩ := Option.map_eq_some_iff.1 hx
        simp only [Occurrence.issued.injEq] at hyx
        obtain ⟨rfl, rfl⟩ := hyx
        exact ⟨s, u, e0, tl, kont, hr, by omega, atPC, owned, hy⟩
      | deliver =>
        have := List.append_cancel_left he.symm
        subst this
        rcases hk : w - s.history.length with _ | k <;> rw [hk] at hx <;> simp at hx

/-- UNSIGNED helper (round 29). **A cell along a chain to `v`, with the prefix chain**: as
`simReach_cell_keep`, but each step's keep premise gets the chain from the start to the step's
source (so the consumer reads any chain invariant there). -/
theorem simReach_cell_keepP {q : Addr} {v : Config P} {vh : Config Q}
    (hK : ∀ {x : Config P} {xh : Config Q} {y : Config P} {ch : Choice} {cs' : Schedule},
      SimReach lg lh initH TR Occ s0 u0 x xh → step lg x ch y → Run lg y cs' v →
      y.mem.cell q = x.mem.cell q)
    (h : SimReach lg lh initH TR Occ s0 u0 v vh) : v.mem.cell q = s0.mem.cell q := by
  have H : ∀ {x : Config P} {xh : Config Q}, SimReach lg lh initH TR Occ s0 u0 x xh →
      ∀ {cs : Schedule}, Run lg x cs v → x.mem.cell q = s0.mem.cell q := by
    intro x xh hx
    induction hx with
    | init => intro _ _; rfl
    | next hr st _ _ ih =>
      intro cs rest
      rw [hK hr st rest, ih (.cons st rest)]
  exact H h (.nil _)

end ReachOrigin

/-- UNSIGNED (round 29). **`genK22C_issued_half` on a chain**: the relation at the firing
configuration comes from the chain (`simReach_issued_origin`, `simReach_rel`), not from `hloc`. -/
theorem genK22C_issued_halfR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s0 f : Config (Except String Cursor)} {u0 fh : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH s0 u0 f fh)
    {w : Nat} {a : Agent} {e : Emission} (hw : s0.history.length ≤ w)
    (hx : f.history[w]? = some (.issued a e)) :
    e.actor = a ∧ ∃ c tx k, a = .thread c (tx / 32) tx ∧ e.event = SyncCut.half c 256 k := by
  obtain ⟨t, th, e0, tl, kont, hrt, -, hpc, hown, hix⟩ := simReach_issued_origin hreach hw hx
  have hRt : K22SimRel cfg clearCfg L rank initH t th := simReach_rel hrt
  obtain ⟨c, tx, rfl⟩ := hRt.pcDomG _ (by rw [hpc]; rfl)
  have hT := hRt.pcSim c tx
  rw [hpc] at hT
  rcases hT with ⟨h0, -⟩ | ⟨bx, body, -, hcs, -⟩
  · cases h0
  · generalize th.pc (.thread c 0 tx) = hcur at hcs
    have key : tl = [] ∧ ∃ k, e0.event = SyncCut.half c 256 k := by
      cases hcs with
      | atClearBarrier _ _ k _ he => exact ⟨rfl, k, he⟩
      | atBarrier _ _ _ _ _ hev =>
        obtain ⟨k, -, hk, -⟩ := hev
        exact ⟨rfl, k, hk⟩
    obtain ⟨rfl, k, hk⟩ := key
    have h0 : w - t.history.length = 0 := by
      cases hw' : w - t.history.length with
      | zero => rfl
      | succ n => rw [hw'] at hix; simp at hix
    rw [h0] at hix
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hix
    subst hix
    have ho := hown _ (List.mem_cons_self ..)
    exact ⟨by simpa [Agent.within] using ho, c, tx, k, rfl, hk⟩

/-- UNSIGNED (round 29). **`genK22C_seen_eq_phaseCount` on a chain** from the initial
configuration (`genK22C_issued_halfR`). -/
theorem genK22C_seen_eq_phaseCountR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {u0 fh : Config K22PC} {f : Config (Except String Cursor)}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 f fh)
    {c : Cta} {members : List Agent} (hp : K22PhaseProgram f.trace c members) (g t n : Nat) :
    seenOf (f.history.take n) (.thread c g t) =
      phaseCount ((f.history.take n).filterMap Occurrence.event?) c (.thread c g t) := by
  apply seenOf_eq_phaseCount
  · intro a e hmem
    obtain ⟨w, hw⟩ := List.mem_iff_getElem?.1 (List.mem_of_mem_take hmem)
    obtain ⟨hact, c', tx, k, rfl, hk⟩ := genK22C_issued_halfR env σ threads cfg clearCfg L rank
      initH hreach (by simp [Launch.initial]) hw
    refine ⟨hact, fun hA => ?_⟩
    simp only [Agent.thread.injEq] at hA
    obtain ⟨rfl, -, -⟩ := hA
    rw [hk]
    exact isPhaseEv_half _ _
  · intro o tf st hmem
    by_contra hph
    have hmem' : (o, Event.complete tf) ∈ f.history.filterMap Occurrence.event? :=
      List.mem_filterMap.2 ⟨_, List.mem_of_mem_take hmem, rfl⟩
    obtain ⟨pre, post, e⟩ := List.append_of_mem hmem'
    have hh := (hp pre _ post e (by simpa using hph)).2
    simp only at hh
    unfold SyncCut.half at hh
    split at hh <;> cases hh

/-- UNSIGNED (round 29). **`genK22C_thread_counts` on a chain** from the initial configuration. -/
theorem genK22C_thread_countsR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {u0 fh : Config K22PC} {f : Config (Except String Cursor)}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 f fh)
    {c : Cta} {members : List Agent} (hp : K22PhaseProgram f.trace c members)
    {A : Agent} {g t : Nat} (hA : A = .thread c g t) :
    (∀ (w : Nat) (e : Emission), f.history[w]? = some (.issued A e) →
      e.actor = A ∧ IsPhaseEv c e.event = Bool.true) ∧
      ∀ n, seenOf (f.history.take n) A =
        phaseCount ((f.history.take n).filterMap Occurrence.event?) c A := by
  subst hA
  refine ⟨fun w e hx => ?_, genK22C_seen_eq_phaseCountR env σ threads cfg clearCfg L rank initH
    hreach hp g t⟩
  obtain ⟨hact, c', tx, k, he, hk⟩ := genK22C_issued_halfR env σ threads cfg clearCfg L rank initH
    hreach (by simp [Launch.initial]) hx
  simp only [Agent.thread.injEq] at he
  obtain ⟨rfl, -, -⟩ := he
  exact ⟨hact, by rw [hk]; exact isPhaseEv_half _ _⟩

/-- UNSIGNED (round 29). **The arrival at round `m` on a chain**: if thread `a'` of rank CTA `bx`
has issued more than `2 m + 1` events at the end of a chain from the initial configuration, every
thread `a` of the CTA has issued more than `2 m`. `m = 0` is `genK22C_run_clearArrived` and
`m = 1` is `genK22C_run_rankArrived`, with the chain in place of `hloc`, the relation and the run. -/
theorem genK22C_roundArrivedR (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    {vals : List (Name × Int)} (initH : DistState) {u0 fh : Config K22PC}
    {f : Config (Except String Cursor)}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 f fh)
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a a' : ScaleArgs} (hth : threads a.threadAgent = some a) {g t g' t' : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) g t)
    (hagt' : a'.threadAgent = .thread (Layout.layoutCta rank bx) g' t') (m : Nat)
    (hj2 : 2 * m + 1 < seenOf f.history a'.threadAgent) : 2 * m < seenOf f.history a.threadAgent := by
  obtain ⟨sched, run⟩ := (simReach_runs hreach).1
  have Rr := genK22C_rankRound_generated env σ threads (vals := vals) cfg clearCfg run hros hlen hnd
    hthr hinit hm
  have hp : K22PhaseProgram (f.history.filterMap Occurrence.event?) (Layout.layoutCta rank bx)
      members :=
    k22PhaseProgram_of_cut run (genK22C_startPhase env σ threads (vals := vals) cfg clearCfg)
      (genK22C_cutPhase env σ threads (vals := vals) cfg clearCfg
        (k22WalkSync_of_walkFacts threads cfg clearCfg) (k22WalkG_noLoopHide cfg clearCfg) hm hthr)
  obtain ⟨-, hlA⟩ := genK22C_thread_countsR env σ threads cfg clearCfg L rank initH hreach hp hagt
  obtain ⟨hissB, hlB⟩ := genK22C_thread_countsR env σ threads cfg clearCfg L rank initH hreach hp
    hagt'
  have hj : 2 * m + 1 < seenOf (f.history.take f.history.length) a'.threadAgent := by
    rw [List.take_length]; omega
  obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissB hlB (m := m) hj
  have hn := k22_seen_of_return Rr hp hlA hret (hm a hth _ _ hagt)
  have hmono := seenOf_take_mono f.history a.threadAgent (show w ≤ f.history.length by omega)
  rw [List.take_length] at hmono
  omega

/-- UNSIGNED (round 29). **`genK22C_seg2_zero` on a chain.** Let `(s, sH)` be the end of a chain
from the initial pair (`K22Reach`), where launch thread `a` (thread `tx` of rank CTA `bx`) is
ready at count 2, and `o` the launch thread of the share owner `(2 tx + col / 4) % 256` of cell
`[tx, col]`. Then `s` holds the `int32` zero at the image of `shRankAddr rank bx tx col`. The owner
has arrived (`genK22C_roundArrivedR` at round 0), so the chain splits at the owner's count-0 step
(`simReach_split`, `step_keep_other`), which writes the zero (`genK22C_clearStep_zero`); the cell is
carried along the rest of the chain (`simReach_cell_keepP`) by the no-write premise `hres`, asked at
steps from configurations of the chain, by threads of the CTA at counts up to 3
(`genK22C_roundArrivedR` at round 1), never at the owner's count 0 and never at `a`'s count 2. No
`hloc`: the relation at every configuration is the chain's. Named: the owner's head runs `hheado`,
P18's storage premise `hstRo`, the scoping step `hscS` and initial scoping `hsc0`, and `hres`. -/
theorem genK22C_seg2_zeroC (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (hc : LoweredAllocs cfg)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {u0 : Config K22PC}
    (hsc0 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx) (htx : tx < 256)
    {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s sH)
    {p : Cursor} (hpc2 : s.pc a.threadAgent = some (.ready (.ok p)))
    (hs2 : seenOf s.history a.threadAgent = 2)
    {o : ScaleArgs} (htho : threads o.threadAgent = some o) {tO txo : Nat} {f0o : Expr.Frame}
    (hagto : o.threadAgent = .thread (Layout.layoutCta rank bx) (tO / 32) tO)
    (hago : o.worker.agent = .thread o.worker.cta (tO / 32) tO) (hto : tO < 256)
    (hctao : o.worker.cta = Layout.layoutCta rank bx) (hctxo : o.worker.allocs = k22Allocs)
    (hkco : K22Consts o.worker.consts)
    (hstRo : o.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (htxqo : evalQueryNat o `T.get_thread_binding none = .ok txo)
    (hf0o : o.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0o)
    (hheado : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg o.worker txo ((k22P0 cfg clearCfg f0o txo).frame σ') g1 g2 g3)
    {col : Nat} (hcol : col < 8) (hown : (2 * tx + col / 4) % 256 = tO)
    (hres : ∀ x xH ch y g t pc, K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xH →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y →
      ch = .agent (.thread (Layout.layoutCta rank bx) g t) →
      x.pc (.thread (Layout.layoutCta rank bx) g t) = some (.ready pc) →
      (∀ b : ScaleArgs, b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
        seenOf x.history b.threadAgent ≤ 3) →
      (.thread (Layout.layoutCta rank bx) g t = o.threadAgent →
        1 ≤ seenOf x.history (.thread (Layout.layoutCta rank bx) g t)) →
      (.thread (Layout.layoutCta rank bx) g t = a.threadAgent →
        seenOf x.history (.thread (Layout.layoutCta rank bx) g t) ≠ 2) →
      k22φ L (Layout.shRankAddr rank bx tx col) ∉
        (((genLaunchC env σ threads vals cfg clearCfg).program
          (.thread (Layout.layoutCta rank bx) g t)).segment pc).writes x.mem) :
    s.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0 := by
  have hstart : ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc o.threadAgent =
      some (.ready (.ok (k22P0 cfg clearCfg f0o txo))) := by
    have hst := genLaunchC_start_lowered env σ threads (vals := vals) cfg clearCfg hc htho htxqo
    rw [hf0o] at hst
    show Option.map _ _ = _
    rw [hst]
    rfl
  have h1o : 1 ≤ seenOf s.history o.threadAgent :=
    genK22C_roundArrivedR cfg clearCfg L rank env σ threads initH hreach hros hlen hnd hthr hinit hm
      htho hagto hagt 0 (by omega)
  obtain ⟨x0, x0h, ch, w, wh, cs, hx0, hnx0, st, hrun, hw, hseg⟩ := simReach_split
    (fun y => ¬ (y.pc o.threadAgent =
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc o.threadAgent ∧
        seenOf y.history o.threadAgent = 0)) hreach (fun hn => by have := hn.2; omega)
    (fun hn => hn ⟨rfl, by simp [Launch.initial, seenOf]⟩)
  obtain ⟨hpx0, hsx0⟩ := Classical.not_not.1 hnx0
  have hch : ch = .agent o.threadAgent := by
    by_contra hne
    obtain ⟨hp, hs⟩ := step_keep_other st hne
    exact hw ⟨hp.trans hpx0, hs.trans hsx0⟩
  subst hch
  have hpc0 : x0.pc o.threadAgent = some (.ready (.ok (k22P0 cfg clearCfg f0o txo))) :=
    hpx0.trans hstart
  obtain ⟨g1, g2, g3, hh1, hg1, hh2, hg2, hh3, hn, hk⟩ := hheado x0.mem
  have hz0 := genK22C_clearStep_zero env σ threads cfg clearCfg h he hr L rank (bx := bx) htho hpc0
    rfl rfl rfl rfl hago hto hctao hctxo hkco hstRo (k22LowBody_noLoopHide cfg clearCfg txo) hh1 hg1
    hh2 hg2 hh3 hn hk st htx hcol hown
  have hrw : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 w wh :=
    .next hx0 st hrun (simReach_start_rel hseg)
  have hscw := k22Scoped_reach env σ threads cfg clearCfg L rank initH hscS hsc0 hrw
  have hpinw : 0 ≤ seenOf w.history o.threadAgent ∧
      ((∀ c, w.pc o.threadAgent ≠ some (.ready c)) ∨ 1 ≤ seenOf w.history o.threadAgent) := by
    refine ⟨Nat.zero_le _, .inl ?_⟩
    intro c
    rcases (step_segment_after hpc0 st).1 with e | ⟨e1, tl, k1, e⟩ <;> rw [e] <;> simp
  rw [simReach_cell_keepP (q := k22φ L (Layout.shRankAddr rank bx tx col)) ?_ hseg, hz0]
  intro x xh y ch cs' hwx stx rest
  have hx : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xh := simReach_trans hrw hwx
  have hI : K22RunInv cfg clearCfg L rank initH threads x :=
    k22RunInv_of_reach hx (k22Scoped_reach env σ threads cfg clearCfg L rank initH hscS hscw hwx)
  have hpin := simReach_inv (fun z => 0 ≤ seenOf z.history o.threadAgent ∧
      ((∀ c, z.pc o.threadAgent ≠ some (.ready c)) ∨ 1 ≤ seenOf z.history o.threadAgent))
    (fun _ hJ st' => step_pastPin st' _ 0 hJ) hpinw hwx
  refine step_cell_frame stx (genK22C_cellKeepStep env σ threads cfg clearCfg L rank initH hI
    fun b pc hch hpc hwq => ?_)
  subst hch
  have hcq := step_segWrite_shared stx hpc (k22φ_shRank_space L rank bx tx col) hwq
  obtain ⟨⟨u1, hR1⟩, -⟩ := hI
  obtain ⟨c', t, rfl⟩ := hR1.pcDomG b (by rw [hpc]; rfl)
  simp only [Agent.cta?, Option.some.injEq] at hcq
  subst hcq
  refine hres x xh _ y _ _ pc hx stx rfl hpc ?_ ?_ ?_ hwq
  · intro b hb
    by_contra h4
    have h3 := genK22C_roundArrivedR cfg clearCfg L rank env σ threads initH hx hros hlen hnd hthr
      hinit hm (a' := b) hth hagt hb 1 (by omega)
    obtain ⟨ext, he'⟩ := (Run.cons stx rest).history_ext
    rw [he', seenOf_append] at hs2
    omega
  · intro hb
    rw [hb] at hpc ⊢
    rcases hpin.2 with hn | hn
    · exact absurd hpc (hn _)
    · exact hn
  · intro hb h2
    rw [hb] at hpc h2 stx
    obtain ⟨hy, hyh⟩ := step_segment_after hpc stx
    have hpy : 2 ≤ seenOf y.history a.threadAgent ∧
        ((∀ c, y.pc a.threadAgent ≠ some (.ready c)) ∨ 2 + 1 ≤ seenOf y.history a.threadAgent) := by
      have hsy : seenOf y.history a.threadAgent = 2 := by
        rw [hyh, seenOf_append, h2]
        simp [seenOf, issuedBy]
      refine ⟨hsy.ge, .inl ?_⟩
      intro c
      rcases hy with e | ⟨e1, tl, k1, e⟩ <;> rw [e] <;> simp
    rcases (run_pastPin rest _ 2 hpy).2 with hn | hn
    · exact hn _ hpc2
    · omega

/-- UNSIGNED helper (round 29). **`genK22C_run_chainInv` on a chain**: each step of a chain starts
from a related pair, so its other-agent occurrences are not the thread's (`genK22C_hown_rel`). -/
theorem genK22C_reach_chainInv (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta (t / 32) t)
    (hag : a.worker.agent = .thread a.worker.cta (t / 32) t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState) {u0 : Config K22PC} {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) u0 s sH) :
    K22ChainInv env σ threads vals cfg clearCfg a (t / 32) t tx f0 s :=
  simReach_inv (fun x => K22ChainInv env σ threads vals cfg clearCfg a (t / 32) t tx f0 x)
    (fun hR hI st => k22ChainInv_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA hag
      hhead (fun hch => genK22C_hown_rel env σ threads cfg clearCfg L rank initH hR st hA hch) hI st)
    (k22ChainInv_initial env σ threads (vals := vals) cfg clearCfg hc hth htxq hf0 σI) hreach

/-- UNSIGNED helper (round 29). **`genK22C_run_chainInv3` on a chain.** -/
theorem genK22C_reach_chainInv3 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta (t / 32) t)
    (hag : a.worker.agent = .thread a.worker.cta (t / 32) t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState) {u0 : Config K22PC} {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) u0 s sH) :
    K22ChainInv3 env σ threads vals cfg clearCfg a (t / 32) t tx f0 s :=
  simReach_inv (fun x => K22ChainInv3 env σ threads vals cfg clearCfg a (t / 32) t tx f0 x)
    (fun hR hI st => k22ChainInv3_step env σ threads (vals := vals) cfg clearCfg h he hr L hth hA hag
      hctx hhead (fun hch => genK22C_hown_rel env σ threads cfg clearCfg L rank initH hR st hA hch)
      hI st)
    ⟨k22ChainInv_initial env σ threads (vals := vals) cfg clearCfg hc hth htxq hf0 σI,
      fun h2 => absurd h2 (by simp [Launch.initial, seenOf]),
      fun h3 => absurd h3 (by simp [Launch.initial, seenOf])⟩ hreach

/-- UNSIGNED (round 29). **The count-0 footprint at a configuration of a chain** (the core of
`genK22C_run_seg0_fp`, with `genK22C_reach_chainInv` in place of `hown` and the run): a ready
cursor of launch thread `a` at count 0 is its start cursor, so its segment has the head's thread
footprint `K22HeadFp`. -/
theorem genK22C_reach_seg0_fp (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta (t / 32) t)
    (hag : a.worker.agent = .thread a.worker.cta (t / 32) t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (hfp : K22HeadFp env σ threads vals cfg clearCfg a t tx f0)
    (σI : DistState) {u0 : Config K22PC} {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) u0 s sH)
    {pc : Except String Cursor} (hpc : s.pc a.threadAgent = some (.ready pc))
    (h0 : seenOf s.history a.threadAgent = 0) :
    (∀ q ∈ ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent |>.segment pc).writes
        s.mem, (∃ c u, q.space = .local c u) ∨
        ∃ v ∈ k22HeadViews a.worker, q ∈ Ops.fillShare v 0 256 4 t) ∧
      (∀ q ∈ ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent |>.segment pc).reads
        s.mem, (∃ c u, q.space = .local c u) ∨ ∃ r, q.space = .global r) := by
  rcases (genK22C_reach_chainInv env σ threads cfg clearCfg h he hr L rank initH hc hth hA hag htxq
      hf0 hhead σI hreach).1 h0 with hp | ⟨_, _, -, hw⟩
  · rw [hpc] at hp
    injection hp with hp
    injection hp with hp
    subst hp
    exact hfp s.mem
  · rw [hpc] at hw
    cases hw

/-- UNSIGNED (round 29). **The count-1 segment is empty at a configuration of a chain** (the core
of `genK22C_run_seg1_empty`, with `genK22C_reach_chainInv`). -/
theorem genK22C_reach_seg1_nil (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta (t / 32) t)
    (hag : a.worker.agent = .thread a.worker.cta (t / 32) t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState) {u0 : Config K22PC} {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) u0 s sH)
    {pc : Except String Cursor} (hpc : s.pc a.threadAgent = some (.ready pc))
    (h1 : seenOf s.history a.threadAgent = 1) :
    ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent |>.segment pc).reads s.mem =
        ∅ ∧
      ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent |>.segment pc).writes
        s.mem = ∅ := by
  have hI := genK22C_reach_chainInv env σ threads cfg clearCfg h he hr L rank initH hc hth hA hag
    htxq hf0 hhead σI hreach
  obtain ⟨σ0, k1, vs, p1, hS, hp1, hor⟩ := hI.2.1 h1
  rw [hpc] at hor
  rcases hor with hor | ⟨_, _, _, hor⟩
  swap
  · cases hor
  injection hor with hor
  injection hor with hor
  subst hor
  obtain ⟨-, -, -, -, -, -, -, -, hnx⟩ := hS
  obtain ⟨g1, g2, g3, hH⟩ := hhead σ0
  obtain ⟨k1', hk1', hq⟩ := genK22C_chain_cur cfg clearCfg h he hr L a hag f0 σ0 hH
  rw [hnx] at hk1'
  injection hk1' with _ _ hkk
  subst hkk
  obtain ⟨p1', hp1', hc1, hpend1, -⟩ := hq vs
  rw [hp1] at hp1'
  injection hp1' with hpp
  subst hpp
  obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p1) (.inr (by simp [hc1, Macro.anyNestedList]))
  obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc1 hpend1 s.mem
  rw [hseg]
  exact ⟨hrd, hwr⟩

/-- UNSIGNED (round 29). **The count-3 segment is empty at a configuration of a chain** (the core
of `genK22C_run_seg3_empty`, with `genK22C_reach_chainInv3`). -/
theorem genK22C_reach_seg3_nil (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta (t / 32) t)
    (hag : a.worker.agent = .thread a.worker.cta (t / 32) t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hctx : a.worker.allocs = k22Allocs)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState) {u0 : Config K22PC} {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) u0 s sH)
    {pc : Except String Cursor} (hpc : s.pc a.threadAgent = some (.ready pc))
    (h3 : seenOf s.history a.threadAgent = 3) :
    ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent |>.segment pc).reads s.mem =
        ∅ ∧
      ((genLaunchC env σ threads vals cfg clearCfg).program a.threadAgent |>.segment pc).writes
        s.mem = ∅ := by
  have hI := genK22C_reach_chainInv3 env σ threads cfg clearCfg h he hr L rank initH hc hth hA hag
    htxq hf0 hctx hhead σI hreach
  obtain ⟨p', σ2, k, vs, p3, hR, hn2, hk3, hor⟩ := hI.2.2 h3
  rw [hpc] at hor
  rcases hor with hor | ⟨_, _, _, hor⟩
  swap
  · cases hor
  injection hor with hor
  injection hor with hor
  subst hor
  obtain ⟨htodo, hsig, hpend, hterm, hph, hthr⟩ := hR
  obtain ⟨hc1, hpend1, -⟩ := genK22C_rankBarrier_midD cfg clearCfg h hr a.worker a.signalRegion
    htodo hsig hpend hterm hag hctx (k22Worker_tid a) hthr hph σ2 hn2 hk3
  obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p3) (.inr (by simp [hc1, Macro.anyNestedList]))
  obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil a.worker a.signalRegion
    (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc1 hpend1 s.mem
  rw [hseg]
  exact ⟨hrd, hwr⟩

/-- UNSIGNED (round 29). **`genK22C_seg2_zero_c2` on a chain**: `hz` at a chain configuration
where `a` is ready at count 2, with the no-write premise discharged at counts 0, 1 and 3 at the
stepping configuration of the chain (`genK22C_reach_seg0_fp`, `genK22C_reach_seg1_nil`,
`genK22C_reach_seg3_nil`), from every thread's bundle `K22Count2Prem` and `hfree0` (`hP`). What
stays named is the count-2 case of a thread other than `a` (`hres2`), asked at configurations of
the chain. No `hloc`. -/
theorem genK22C_seg2_zero_c2C (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {u0 : Config K22PC}
    (hsc0 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hP : ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx) (htx : tx < 256)
    {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s sH)
    {p : Cursor} (hpc2 : s.pc a.threadAgent = some (.ready (.ok p)))
    (hs2 : seenOf s.history a.threadAgent = 2)
    {o : ScaleArgs} (htho : threads o.threadAgent = some o) {tO : Nat}
    (hagto : o.threadAgent = .thread (Layout.layoutCta rank bx) (tO / 32) tO)
    {col : Nat} (hcol : col < 8) (hown : (2 * tx + col / 4) % 256 = tO)
    (hres2 : ∀ x xH y (b : ScaleArgs) pc, threads b.threadAgent = some b →
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xH →
      step (genLaunchC env σ threads vals cfg clearCfg) x (.agent b.threadAgent) y →
      (∃ g t, b.threadAgent = .thread (Layout.layoutCta rank bx) g t) →
      x.pc b.threadAgent = some (.ready pc) → seenOf x.history b.threadAgent = 2 →
      b.threadAgent ≠ a.threadAgent →
      k22φ L (Layout.shRankAddr rank bx tx col) ∉
        (((genLaunchC env σ threads vals cfg clearCfg).program b.threadAgent).segment pc).writes
          x.mem) :
    s.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0 := by
  obtain ⟨-, hwago, f0o, Po, -⟩ := hP o htho _ _ hagto
  have hto : tO < 256 := Po.htx
  have hago : o.worker.agent = .thread o.worker.cta (tO / 32) tO := by rw [hwago, Po.hcta]
  refine genK22C_seg2_zeroC env σ threads cfg clearCfg h he hr L rank initH Po.hc hscS hsc0 hros
    hlen hnd hthr hinit hm hth hagt htx hreach hpc2 hs2 htho hagto hago hto Po.hcta Po.hctx Po.hk
    Po.hstR Po.htxq Po.hf0 (k22Count2Prem_hhead h hago Po) hcol hown ?_
  intro x xH ch y g t pc hx stx hch hpc h3 hno hna
  subst hch
  obtain ⟨b, hthb, hbA⟩ : K22Matched threads (.thread (Layout.layoutCta rank bx) g t) := by
    by_contra hn
    have hseg := genLaunchC_segment_unmatched env σ threads (vals := vals) cfg clearCfg hn pc x.mem
    cases stx with
    | segment atPC code _ _ success =>
      rw [hpc] at atPC
      cases atPC
      subst code
      rw [hseg] at success
      cases success
    | fire atPC => rw [hpc] at atPC; cases atPC
  obtain ⟨rfl, hwag, f0b, P, hfree0⟩ := hP b hthb g t hbA
  have hk3 := h3 b hbA
  rw [← hbA] at hpc stx hno hna ⊢
  intro hq
  have hA : b.threadAgent = .thread b.worker.cta (t / 32) t := by rw [hbA, P.hcta]
  have hag : b.worker.agent = .thread b.worker.cta (t / 32) t := by rw [hwag, P.hcta]
  have hh := k22Count2Prem_hhead h hag P
  rcases (by omega : seenOf x.history b.threadAgent = 0 ∨ seenOf x.history b.threadAgent = 1 ∨
      seenOf x.history b.threadAgent = 2 ∨ seenOf x.history b.threadAgent = 3) with
    h0 | h1 | h2 | h3'
  · have hne : t ≠ tO := by
      rintro rfl
      have := hno (by rw [hbA, hagto])
      omega
    have hfp := genK22C_reach_seg0_fp env σ threads cfg clearCfg h he hr L rank initH P.hc hthb hA
      hag P.htxq P.hf0 hh (genK22C_headFp_of env σ threads cfg clearCfg h he hr hthb hag P.hctx P.hk
        hfree0 hh) σ hx hpc h0
    rcases hfp.1 _ hq with ⟨c, u, hl⟩ | ⟨v, hv, hqv⟩
    · rw [k22φ_shRank_space] at hl
      cases hl
    · set r := k22View b.worker.storage b.worker.cta b.worker.tid rankShAlloc [256, 8]
      have hbase : r.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", 0⟩ := by
        simp [r, k22View, Allocation.addr, rankShAlloc, AllocForm.space, P.hcta, P.hstR]
      have hrc : r.addrAt [tx, col] = rowCell8 r tx col := by
        simp [r, Expr.Region.addrAt, Expr.offsetOf, rowCell8, k22View, Expr.denseAxes]
        omega
      have hcov := (genK22_rankClear_cover r rfl htx hcol).1
      rw [hrc, rowCell8_shRank hbase L tx col, hown] at hcov
      have hsv : b.worker.storage expShAlloc.name ≠ b.worker.storage rankShAlloc.name := by
        rw [show expShAlloc.name = `tokens_per_expert_per_thread from rfl,
          show rankShAlloc.name = `tokens_per_rank_per_thread from rfl, k22_storage_default,
          k22_storage_default]
        exact VeriTile.TileLang.DSL.atomicName_toString_ne
      exact hne (k22HeadViews_share_disjoint hsv hv (by simp [k22HeadViews, r]) hqv hcov)
  · have hnil := (genK22C_reach_seg1_nil env σ threads cfg clearCfg h he hr L rank initH P.hc hthb hA
      hag P.htxq P.hf0 hh σ hx hpc h1).2
    rw [hnil] at hq
    exact hq
  · exact hres2 x xH y b pc hthb hx stx ⟨_, _, hbA⟩ hpc h2 (fun e => hna e h2) hq
  · have hnil := (genK22C_reach_seg3_nil env σ threads cfg clearCfg h he hr L rank initH P.hc hthb hA
      hag P.htxq P.hf0 P.hctx hh σ hx hpc h3').2
    rw [hnil] at hq
    exact hq

/-- UNSIGNED helper (round 29). **`genK22C_run_count2_frame` on a chain** (`genK22C_reach_chainInv`
in place of `hown` and the run). -/
theorem genK22C_reach_count2_frame (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (hc : LoweredAllocs cfg) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {t tx : Nat} {f0 : Expr.Frame}
    (hA : a.threadAgent = .thread a.worker.cta (t / 32) t)
    (hag : a.worker.agent = .thread a.worker.cta (t / 32) t)
    (htxq : evalQueryNat a `T.get_thread_binding none = .ok tx)
    (hf0 : a.toExecFrameDyn ((genProgram cfg).launchDims vals) σ none = .ok f0)
    (hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3)
    (σI : DistState) {u0 : Config K22PC} {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σI) u0 s sH) {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) (h2 : seenOf s.history a.threadAgent = 2) :
    ∃ σ0 k1, K22HeadStretch env σ threads vals cfg clearCfg a (t / 32) t tx f0 s σ0 k1 ∧
      ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ0) g1 g2 g3 ∧
      p.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names ∧
      p.fixed = g3.fixed ∧ p.floats = g3.floats ∧ p.todo = k22RankRest cfg clearCfg ∧
      p.pending = none := by
  obtain ⟨σ0, k1, vs, p1, σ1, k2, ws, hS, hp1, hcut, hp⟩ :=
    (genK22C_reach_chainInv env σ threads cfg clearCfg h he hr L rank initH hc hth hA hag htxq hf0
      hhead σI hreach).2.2 h2 p hpc
  have hS2 := hS
  obtain ⟨-, -, -, -, -, -, -, -, hnext⟩ := hS2
  obtain ⟨g1, g2, g3, hH⟩ := hhead σ0
  obtain ⟨k1', hk1', hq⟩ := genK22C_chain_cur cfg clearCfg h he hr L a hag f0 σ0 hH
  rw [hnext] at hk1'
  injection hk1' with _ _ hkk
  subst hkk
  obtain ⟨p1', hp1', -, -, hc2⟩ := hq vs
  rw [hp1] at hp1'
  injection hp1' with hpp
  subst hpp
  obtain ⟨k2', hk2', hq2⟩ := hc2 σ1
  rw [hcut] at hk2'
  injection hk2' with hk2'
  injection hk2' with _ _ hkk
  subst hkk
  obtain ⟨p2, hp2, htodo, hpend⟩ := hq2 ws
  rw [hp] at hp2
  injection hp2 with hpp
  subst hpp
  obtain ⟨h1, hg1, h2', hg2, h3, hn, hk⟩ := hH
  obtain ⟨hnm, hfx, hfl⟩ := genK22C_clearBarrier_resume_names cfg clearCfg h he hr a.worker
    a.signalRegion (k22P0 cfg clearCfg f0 tx) rfl rfl rfl rfl hag σ0 h1 hg1 h2' hg2 h3 hn hk hnext hp1
    hcut hp
  exact ⟨σ0, k1, hS, g1, g2, g3, ⟨h1, hg1, h2', hg2, h3, hn, hk⟩, hnm, hfx, hfl, htodo, hpend⟩

/-- UNSIGNED (round 29). **The count-2 frame fact on a chain, from the thread's bundle**
(`genK22C_run_count2_segInv` and `genK22C_run_count2_hfr` with `genK22C_reach_count2_frame` in place
of `hown` and the run): at a configuration of a chain from the initial configuration where launch
thread `a` is ready at `.ok p` at count 2, `p` holds `k22RankRest` with no signal and no pending
resolver, and its frame meets `K22SegInv`, the read premise and the worker's scope. -/
theorem genK22C_reach_count2_hfr (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (bx : Nat) (initH : DistState) {a : ScaleArgs}
    (hth : threads a.threadAgent = some a) {tx : Nat} {f0 : Expr.Frame}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (P : K22Count2Prem σ cfg vals L rank bx a tx f0)
    {u0 : Config K22PC} {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s sH) {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) (h2 : seenOf s.history a.threadAgent = 2) :
    p.todo = k22RankRest cfg clearCfg ∧ p.signals = [] ∧ p.pending = none ∧
      K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem) ∧
      RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem) ∧
      Expr.Scoped a.worker.agent (p.frame s.mem).names := by
  have hA : a.threadAgent = .thread a.worker.cta (tx / 32) tx := by rw [hagt, P.hcta]
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by rw [hwag, P.hcta]
  have htid' : a.worker.tid.isSome = Bool.true := by rw [P.htid]; rfl
  have hsm' : (L.numExperts + 4 - 1) / 4 ≤ bx := by
    simpa [LayoutParams.smBegin, P.h4] using P.hsm
  have key : ((bx : Int) - ((L.numExperts : Int) + 3) / 4) * 8 = (L.rankBegin bx : Int) := by
    simp only [LayoutParams.rankBegin, LayoutParams.smBegin, P.h4, P.h8]
    omega
  have hlt' : (L.rankBegin bx : Int) < L.numRanks := by exact_mod_cast P.hlt
  have hb := P.hb
  have hner := P.hner
  have hrb8 := P.hrb8
  have hnrr := P.hnrr
  have hhead : ∀ σ', ∃ g1 g2 g3,
      K22HeadRuns cfg clearCfg a.worker tx ((k22P0 cfg clearCfg f0 tx).frame σ') g1 g2 g3 :=
    fun σ' => genK22C_headRuns_of_frame cfg clearCfg h bx tx (tx / 32) a.worker P.htx P.hctx P.hk
      hag htid' P.hstE P.hst _ P.hf P.hph P.hbx P.heps P.hne P.hrps P.hnr (by omega)
      ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ (by rw [key]; exact_mod_cast hrb8)
      ⟨by rw [key]; omega, by rw [key]; exact hlt'⟩
  obtain ⟨σ0, k1, hS, g1, g2, g3, hH, hnm, hfx, hfl, htodo, hpend⟩ :=
    genK22C_reach_count2_frame env σ threads cfg clearCfg h he hr L rank initH P.hc hth hA hag P.htxq
      P.hf0 hhead σ hreach hpc h2
  obtain ⟨s0, s', cs', hs0, hm', hstep, r', hQ, -⟩ := hS
  subst hm'
  have hH' := hH
  have hpn := genK22_head_names cfg clearCfg h P.htx a.worker P.hctx P.hk hag htid'
    ((k22P0 cfg clearCfg f0 tx).frame s0.mem) P.hf hH
  obtain ⟨h1, -, h2', -, h3, -, -⟩ := hH
  have hseg := genK22C_segInv_head cfg clearCfg h L rank bx P.htx a.worker P.hctx P.hk hag htid'
    P.hcta P.hstR P.hstE P.hst P.hsb P.hse ((k22P0 cfg clearCfg f0 tx).frame s0.mem) P.hf h1 h2' h3
    P.hbx P.heps P.hne P.hrps P.hnr P.htok P.hnt P.hth' P.hfi P.hfj P.hfree P.h4 P.h8 P.hsm P.hlt hb
    hner P.hnrr hrb8
  obtain ⟨hlb, hle⟩ := genK22C_head_rangeLookups cfg clearCfg h P.htx a.worker P.hctx P.hk hag
    htid' hH'
  have hjb := genK22C_seg_scalar_join_runQ env σ threads (vals := vals) cfg clearCfg h he hr hth hs0
    rfl rfl rfl rfl hag hH' hstep r' P.htid hQ P.hstb (by decide) hnm hfl hlb
  have hje := genK22C_seg_scalar_join_runQ env σ threads (vals := vals) cfg clearCfg h he hr hth hs0
    rfl rfl rfl rfl hag hH' hstep r' P.htid hQ P.hste (by decide) hnm hfl hle
  have hnames : p.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) ::
      (k22HeadPre a.worker tx ++ f0.names) := by rw [hnm, hpn]; rfl
  obtain ⟨hrd, hsc⟩ := k22_count2_read_scoped L rank a tx P.hctx P.hf0 P.hTr P.hTs hnames s.mem
  exact ⟨htodo, (genK22C_run_walkG env σ threads (vals := vals) cfg clearCfg hm hthr
    (simReach_runs hreach).1.choose_spec hpc).2, hpend, k22SegInv_resume hseg hnm hfx hjb hje, hrd,
    hsc⟩

/-- UNSIGNED (round 29). **The count-2 no-write case at a configuration of a chain**: a ready
segment of launch thread `b` (thread `t` of rank CTA `bx`, with its bundle) at count 2 is the rank
segment (`genK22C_reach_count2_hfr`, `genK22C_rankSeg_segFp`), whose writes lie in `t`'s
`k22TokLoopW` (`genK22C_rankSeg_framed`), which misses the hand counts cell `[tx, col]` of a thread
`tx ≠ t` (`k22φ_handRankStore_excl`). This is `hres2` of `genK22C_seg2_zero_c2C`. -/
theorem genK22C_reach_seg2_noWrite (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (bx : Nat) (initH : DistState) {b : ScaleArgs}
    (hthb : threads b.threadAgent = some b) {t : Nat} {f0 : Expr.Frame}
    (hbA : b.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t)
    (hwag : b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t)
    {members : List Agent}
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (P : K22Count2Prem σ cfg vals L rank bx b t f0) (h256 : L.threads = 256)
    {u0 : Config K22PC} {x : Config (Except String Cursor)} {xH : Config K22PC}
    (hx : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xH)
    {pc : Except String Cursor} (hpc : x.pc b.threadAgent = some (.ready pc))
    (h2 : seenOf x.history b.threadAgent = 2) {tx col : Nat} (htb : tx ≠ t)
    (hcR : col < L.rankCount bx) :
    k22φ L (Layout.shRankAddr rank bx tx col) ∉
      (((genLaunchC env σ threads vals cfg clearCfg).program b.threadAgent).segment pc).writes
        x.mem := by
  obtain ⟨p, rfl⟩ : ∃ p, pc = .ok p := by
    have hT := (simReach_rel hx).pcSim (Layout.layoutCta rank bx) t
    rw [← hbA, hpc] at hT
    rcases hT with ⟨h0, -⟩ | ⟨bx', body, -, hcs, -⟩
    · cases h0
    · generalize xH.pc (.thread (Layout.layoutCta rank bx) 0 t) = hcur at hcs
      cases hcs <;> exact ⟨_, rfl⟩
  obtain ⟨htodo, hsig, hpend, hf, -, -⟩ := genK22C_reach_count2_hfr env σ threads cfg clearCfg h he
    hr L rank bx initH hthb hbA hwag hm hthr P hx hpc h2
  obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
    (clearCfg := clearCfg) hthb (p := p) (.inr (genK22C_rankRest_code cfg clearCfg h hr htodo hsig).2)
  obtain ⟨-, hwr⟩ := genK22C_rankSeg_segFp cfg clearCfg h hr b.worker b.signalRegion
    (Ops.threadLibraryAt b.worker.mode b.worker.support b.worker.rounding k22Plan) htodo hsig hpend
    x.mem
  intro hq
  rw [hseg, hwr] at hq
  exact k22φ_handRankStore_excl L rank P.h8.le P.hsm P.hsm (.inr htb) b.worker.storage
    (.inr ⟨col, hcR, rfl⟩)
    (.inr ((genK22C_rankSeg_framed cfg clearCfg h hr L rank bx t b.worker P.hctx
      (k22Worker_allocsScoped b) h256 P.htx P.h8.le _ hf).1 hq))

/-- UNSIGNED (round 29). **`genK22C_seg2_zeroR` on a chain: `hz` from the CTA's bundles, with no
`hloc`.** `genK22C_seg2_zero_c2C` with its count-2 case discharged by
`genK22C_reach_seg2_noWrite`. Named: the scoping step `hscS` and the initial scoping `hsc0`, the
roster facts, and for every thread of the CTA its bundle `K22Count2Prem` and `hfree0` (`hP`). -/
theorem genK22C_seg2_zeroRC (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {u0 : Config K22PC}
    (hsc0 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    {members : List Agent} {bx : Nat}
    (hros : env.roster (k22Phase (Layout.layoutCta rank bx)) = some members)
    (hlen : members.length = 256) (hnd : members.Nodup)
    (hthr : ∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t)
    (hinit : env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hm : ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hP : ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a) {tx : Nat}
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx) (htx : tx < 256)
    {s : Config (Except String Cursor)} {sH : Config K22PC}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s sH)
    {p : Cursor} (hpc2 : s.pc a.threadAgent = some (.ready (.ok p)))
    (hs2 : seenOf s.history a.threadAgent = 2)
    {o : ScaleArgs} (htho : threads o.threadAgent = some o) {tO : Nat}
    (hagto : o.threadAgent = .thread (Layout.layoutCta rank bx) (tO / 32) tO)
    (h256 : L.threads = 256) {col : Nat} (hcol : col < 8) (hcR : col < L.rankCount bx)
    (hown : (2 * tx + col / 4) % 256 = tO) :
    s.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) = .of .int 0 := by
  refine genK22C_seg2_zero_c2C env σ threads cfg clearCfg h he hr L rank initH hscS hsc0 hros hlen
    hnd hthr hinit hm hP hth hagt htx hreach hpc2 hs2 htho hagto hcol hown ?_
  intro x xH y b pc hthb hx _ ⟨g, t, hbA⟩ hpc h2 hne
  obtain ⟨rfl, hwag, f0b, P, -⟩ := hP b hthb g t hbA
  exact genK22C_reach_seg2_noWrite env σ threads cfg clearCfg h he hr L rank bx initH hthb hbA hwag
    hm hthr P h256 hx hpc h2 (fun e => hne (by rw [hbA, hagt, e])) hcR

/-- UNSIGNED (round 29). **`hz` of writer 1's Z lemmas, on chains** (the premise `hz` of
`genK22C_rankSegAt_splitZ`, `genK22C_caseStartR_splitZ` and `genK22C_localStepR_initCasesZ`, for
chains from the initial configuration `initial σ`): at a configuration of such a chain where
thread `tx` of rank CTA `bx` is ready at count 2 with its hand thread at its start PC, the thread's
row of the CTA's counts holds the `int32` zero. `genK22C_seg2_zeroRC` for every column, with `a`
and the share owner from the thread table (`hall`) and `tx < 256` from the hand run
(`k22Hand_range`). Named, per rank CTA: the roster facts (`hros`), the phase object's initial count
(`hinit`), the bundles (`hP`) and the table (`hall`); and the scoping step `hscS` and initial
scoping `hsc0`. -/
theorem genK22C_hzC (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    {u0 : Config K22PC}
    (hsc0 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hros : ∀ bx, L.smBegin ≤ bx → ∃ members : List Agent,
      env.roster (k22Phase (Layout.layoutCta rank bx)) = some members ∧ members.length = 256 ∧
      members.Nodup ∧ (∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) ∧
      ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
        x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hinit : ∀ bx, L.smBegin ≤ bx → env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hP : ∀ bx, L.smBegin ≤ bx → ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    (hall : ∀ bx, L.smBegin ≤ bx → ∀ t, t < 256 → ∃ o : ScaleArgs,
      threads o.threadAgent = some o ∧ o.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t) :
    ∀ {s : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s u → L.smBegin ≤ bx →
      s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)) →
      seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2 →
      ∀ col < L.rankCount bx, s.mem.cell (k22ShCell rank bx tx col) = .of .int 0 := by
  intro s u bx tx p hreach hsm hgc hhc hseen col hc
  obtain ⟨-, htx⟩ := k22Hand_range (simReach_rel hreach).handRun.choose_spec (by rw [hhc]; rfl)
  obtain ⟨members, hro, hlen, hnd, hthr, hm⟩ := hros bx hsm
  obtain ⟨a, hth, hagt⟩ := hall bx hsm tx (h256 ▸ htx)
  obtain ⟨o, htho, hagto⟩ := hall bx hsm ((2 * tx + col / 4) % 256) (Nat.mod_lt _ (by omega))
  have hc8 : col < 8 := Nat.lt_of_lt_of_le hc (Nat.le_trans (L.rankCount_le_ranksPerSM bx) h8)
  rw [← k22ShCell_eq L]
  exact genK22C_seg2_zeroRC env σ threads cfg clearCfg h he hr L rank initH hscS hsc0 hro hlen hnd
    hthr (hinit bx hsm) hm (hP bx hsm) hth hagt (h256 ▸ htx) hreach (by rw [hagt]; exact hgc)
    (by rw [hagt]; exact hseen) htho hagto h256 hc8 hc rfl

/-- UNSIGNED (round 29). **`LocalStepR` from the case lemmas, with `hz` and `hPR` filled**:
writer 1's `genK22C_localStepR_initCasesZ` at `σ0 = σ`, with `hz` from `genK22C_hzC` and the rank
post-barrier obligation `hPR` from `genK22C_casePostR`. No `hloc` anywhere on the path. What stays
named: the premises of `genK22C_localStepR_initCasesZ` other than `hz` and `hPR`; those of
`genK22C_hzC` (`hros`, `hinitK`, `hP`, `hall`); and those of `genK22C_casePostR` (`hLb` and `hmem`,
the two range values and `hsums` at the post-barrier pairs, items 3 and 4 of round 29). -/
theorem genK22C_localStepR_initCasesZC (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) {u0 : Config K22PC}
    (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8) (hEPS : L.expertsPerSM = 4)
    (hB : K22ExpertCountBound L)
    (hinit : ∀ bx, (genLaunchC env σ threads vals cfg clearCfg).initialCount
      (SyncCut.phaseObject (Layout.layoutCta rank bx) 256) = 0)
    (hs0 : K22ThrInv threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hstartE : ∀ {bx tx : Nat} {a : ScaleArgs}, bx < L.smBegin → threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      ∃ f0, ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc a.threadAgent = some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) ∧
        K22ExpLaunchAt cfg clearCfg L rank vals threads a bx tx f0)
    (htopk : ∀ {s : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat}
      {f0 : Expr.Frame},
      K22Reach env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s u → bx < L.smBegin →
      s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
        some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) →
      K22TopkInput L rank ((Cursor.start f0 (k22LowBody cfg clearCfg tx) []).frame s.mem))
    (hpin0 : ∀ {s : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat}
      {f0 : Expr.Frame} {a : ScaleArgs},
      K22Reach env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s u → bx < L.smBegin →
      threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
        some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) →
      ∀ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) [])) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 →
      ∀ vs p', k1 vs = .ok p' → K22MidPin cfg clearCfg L (Layout.layoutCta rank bx) bx tx p')
    (hstartR : ∀ {bx tx : Nat} {a : ScaleArgs}, L.smBegin ≤ bx → threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      ∃ f0, ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc a.threadAgent = some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) ∧
        K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0)
    (hctx : ∀ a : ScaleArgs, threads a.threadAgent = some a → a.worker.allocs = k22Allocs)
    (hal : ∀ a : ScaleArgs, threads a.threadAgent = some a → AllocsScoped a.worker)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    (hrows : ∀ {v : Config (Except String Cursor)} {vH : Config K22PC} {bx tx : Nat},
      K22Reach env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 v vH → bx < L.smBegin →
      vH.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      K22RowsR env σ threads vals cfg clearCfg L rank initH bx tx v)
    {args : Bindings} (hlc : LoweredConsts threads cfg args)
    (hsc00 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hfr : ∀ {bx tx : Nat} {a : ScaleArgs} {f0 : Expr.Frame}, L.smBegin ≤ bx →
      threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0 →
      K22RankSegFrameZ cfg clearCfg L rank a bx tx f0)
    (hsegmem : K22RankSegMem env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hros : ∀ bx, L.smBegin ≤ bx → ∃ members : List Agent,
      env.roster (k22Phase (Layout.layoutCta rank bx)) = some members ∧ members.length = 256 ∧
      members.Nodup ∧ (∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) ∧
      ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
        x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hinitK : ∀ bx, L.smBegin ≤ bx → env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hP : ∀ bx, L.smBegin ≤ bx → ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    (hall : ∀ bx, L.smBegin ≤ bx → ∀ t, t < 256 → ∃ o : ScaleArgs,
      threads o.threadAgent = some o ∧ o.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t)
    (hLb : ∀ bx, L.smBegin ≤ bx → bx < L.numSMs → L.rankBegin bx + 256 < 2^31 ∧
      L.rankCount bx ≤ 8 ∧ L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (hmem : ∀ {x : Config (Except String Cursor)} {xh : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xh → L.smBegin ≤ bx →
      x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      xh.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      Expr.eval (p.frame x.mem) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) ∧
      Expr.eval (p.frame x.mem) (sc `rank_end_idx) =
        .ok (.integer (L.rankBegin bx + L.rankCount bx)) ∧
      ∀ rsh, (p.frame x.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
        rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame x.mem).memory) :
    LocalStepR (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 :=
  genK22C_localStepR_initCasesZ env σ threads cfg clearCfg h he hr L rank initH σ h256 h8 hEPS hB
    hinit hs0 hstartE htopk hpin0 hstartR hctx hal hscS hrows hlc hsc00 hfr hsegmem
    (genK22C_hzC env σ threads cfg clearCfg h he hr L rank initH h256 h8 hscS hsc00 hros hinitK hP
      hall)
    (genK22C_casePostR env σ threads cfg clearCfg h hr L rank initH h256 hs0 hctx hal hLb hmem)

/-! ## 51. `hmem`'s range values on chains, and `K22TailTopkFpW` (round 30)

- `genK22C_tailTopkFpW_launch`: writer 1's round-50 premise `K22TailTopkFpW` from
  `genK22C_tailTopkFpW`.
- `run_pinFrom`: the pin from the start of a run holds at its end.
- `k22Ready2_start`, `k22Ready3_nil`, `k22Ready_after4`: what the relation says of a ready cursor of
  a rank-CTA thread at counts 2 and 3, and the count of one whose hand thread is at `afterWaitPC`.
- `genK22C_localEq_chain24`: on a chain from the configuration after the count-2 step (the thread
  waits there at count 2) to one where the thread is ready at count 4, the thread's local cells do
  not change: other agents' steps keep them (`k22LocalEq_step_rel`), the thread's fires append its
  own halves, and its only segment step on the chain is at count 3, which is empty.
- `genK22C_rangeValsR`: the two range values of `hmem` at every chain pair where the thread is
  ready and its hand thread is at `afterWaitPC`. The chain is split back to the count-2 step
  (`simReach_split` at count 2, `simReach_fire_split` at 2, `simReach_seg_split`; then
  `simReach_fire_split` at 3 and `simReach_seg_split`), `K22RankSegAt` there is writer 1's
  `genK22C_rankSegAt_splitZ` with `hz` from `genK22C_hzC`, and `genK22C_rangeVals4_frame` gives the
  values. -/

/-- UNSIGNED (round 30). **Writer 1's `K22TailTopkFpW` (round 50), discharged** by
`genK22C_tailTopkFpW`. -/
theorem genK22C_tailTopkFpW_launch (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) : K22TailTopkFpW cfg clearCfg L rank :=
  fun c tx p σ g hctx htid ha hpin hrun o =>
    genK22C_tailTopkFpW cfg clearCfg h hr L rank c tx p σ g hctx htid ha hpin hrun o

/-- UNSIGNED helper (round 30). The pin from the start of a run holds at its end. -/
theorem run_pinFrom {P : Type} {l : Launch P} {w v : Config P} {cs : Schedule} (r : Run l w cs v)
    (b : Agent) : PinFrom w v b := by
  suffices H : ∀ {x : Config P} {cs' : Schedule}, Run l x cs' v → PinFrom w x b → PinFrom w v b from
    H r ⟨le_refl _, .inl rfl⟩
  intro x cs' r'
  clear r
  induction r' with
  | nil => exact id
  | cons st _ ih => exact fun hJ => ih (step_pinFrom st b hJ)

/-- UNSIGNED helper (round 30). A ready generated cursor of a rank CTA at count 2 is the rank
segment's: its hand thread is at its start PC and it holds `k22RankRest` (the first `K22Seen`
clause; between the halves the count is 3, after them 4). -/
theorem k22Ready2_start {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    {L : LayoutParams} {rank : Rank} {initH : DistState} {s : Config (Except String Cursor)}
    {u : Config K22PC} (hR : K22SimRel cfg clearCfg L rank initH s u) {bx tx : Nat}
    (hsm : L.smBegin ≤ bx) {pc : Except String Cursor}
    (hs : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready pc))
    (hn : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2) :
    u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)) ∧
      ∃ p, pc = .ok p ∧ p.todo = k22RankRest cfg clearCfg := by
  have hj : k22J L bx = 1 := by simp [k22J, Nat.not_lt.2 hsm]
  obtain ⟨body, hcs, hS⟩ := k22Sim_at hR hs
  rw [hn] at hS
  generalize u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = hu0 at hcs hS ⊢
  cases hcs with
  | start p hp => exact ⟨rfl, p, rfl, (hS.1 p rfl rfl).2 rfl hj⟩
  | betweenHalves p hu hc hpend hterm hrest hn' hph hh =>
    have := hS.2.2.1 p rfl hh
    rw [hj] at this
    omega
  | afterExpBarrier p => have := hS.2.2.2.2.1 p rfl rfl; rw [hj] at this; omega
  | afterBarrier p => have := hS.2.2.2.2.1 p rfl rfl; rw [hj] at this; omega

/-- UNSIGNED helper (round 30). A ready generated cursor of a rank CTA at count 3 is between the
DL-85 halves: empty code and no pending word. -/
theorem k22Ready3_nil {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    {L : LayoutParams} {rank : Rank} {initH : DistState} {s : Config (Except String Cursor)}
    {u : Config K22PC} (hR : K22SimRel cfg clearCfg L rank initH s u) {bx tx : Nat}
    (hsm : L.smBegin ≤ bx) {pc : Except String Cursor}
    (hs : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready pc))
    (hn : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 3) :
    ∃ p, pc = .ok p ∧ p.code = [] ∧ p.pending = none := by
  have hj : k22J L bx = 1 := by simp [k22J, Nat.not_lt.2 hsm]
  obtain ⟨body, hcs, hS⟩ := k22Sim_at hR hs
  rw [hn] at hS
  generalize u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = hu0 at hcs hS
  cases hcs with
  | start p hp => have := hS.2.2.2.2.2.2.2.2.1 p rfl rfl; rw [hj] at this; omega
  | betweenHalves p hu hc hpend hterm hrest hn' hph hh => exact ⟨p, rfl, hc, hpend⟩
  | afterExpBarrier p => have := hS.2.2.2.2.1 p rfl rfl; rw [hj] at this; omega
  | afterBarrier p => have := hS.2.2.2.2.1 p rfl rfl; rw [hj] at this; omega

/-- UNSIGNED helper (round 30). A ready generated cursor of a rank CTA whose hand thread is at
`afterWaitPC` has issued 4 events (the fifth `K22Seen` clause). -/
theorem k22Ready_after4 {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    {L : LayoutParams} {rank : Rank} {initH : DistState} {s : Config (Except String Cursor)}
    {u : Config K22PC} (hR : K22SimRel cfg clearCfg L rank initH s u) {bx tx : Nat}
    (hsm : L.smBegin ≤ bx) {p : Cursor}
    (hs : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hh : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx))) :
    seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 4 := by
  have hj : k22J L bx = 1 := by simp [k22J, Nat.not_lt.2 hsm]
  obtain ⟨-, -, hS⟩ := k22Sim_at hR hs
  have := hS.2.2.2.2.1 p rfl hh
  rw [hj] at this
  exact this

/-- UNSIGNED helper (round 30). **The local cells from the count-2 step to count 4, on a chain.**
On a chain from `y2`, where thread `tx` of rank CTA `bx` waits at count 2, to `x`, where it is
ready at count 4, the thread's local cells at `x` are those at `y2`. Another agent's step keeps
them (`k22LocalEq_step_rel`); the thread's fire appends one of its halves
(`genK22C_fire_half`); and its segment steps on the chain are at count 3 (after `y2` it is ready
again only after a fire, and a segment at count 4 would leave it unready at `x`), where its cursor
has empty code and no pending word (`k22Ready3_nil`), so the segment is empty. -/
theorem genK22C_localEq_chain24 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {bx tx : Nat} (hsm : L.smBegin ≤ bx) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    {y2 x : Config (Except String Cursor)} {y2h xh : Config K22PC}
    (hc : K22Reach env σ threads vals cfg clearCfg L rank initH y2 y2h x xh) {e : Emission}
    {tl : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hy2 : y2.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.waiting e tl k))
    (hs2 : seenOf y2.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2)
    {pcx : Except String Cursor}
    (hx : x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready pcx))
    (hs4 : seenOf x.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 4) :
    K22LocalEq (Layout.layoutCta rank bx) tx x y2 := by
  intro A hl off
  refine simReach_cell_keepP (fun {x'} {x'h} {y'} {ch} {cs'} hx' st rest => ?_) hc
  have hR : K22SimRel cfg clearCfg L rank initH x' x'h := simReach_rel hx'
  by_cases hch : ch = .agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
  swap
  · exact k22LocalEq_step_rel env σ threads cfg clearCfg L rank initH hR st hch
      (fun _ _ _ => rfl) A hl off
  subst hch
  rcases hpc : x'.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) with
    _ | (⟨pc⟩ | ⟨e', tl', k'⟩)
  · exfalso
    cases st with
    | segment atPC => rw [hpc] at atPC; cases atPC
    | fire atPC => rw [hpc] at atPC; cases atPC
  · obtain ⟨hafter, hhist⟩ := step_segment_after hpc st
    obtain ⟨-, hpin0⟩ := simReach_pinFrom (.thread (Layout.layoutCta rank bx) (tx / 32) tx) hx'
    obtain ⟨hle1, hpin1⟩ := run_pinFrom rest (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
    have hsy : seenOf y'.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
        seenOf x'.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) := by
      rw [hhist, seenOf_seg]
    have h3 : seenOf x'.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 3 := by
      have hlo : 3 ≤ seenOf x'.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) := by
        rcases hpin0 with h' | h' | h'
        · rw [hpc, hy2] at h'; cases h'
        · exact absurd hpc (h' _)
        · omega
      have hhi : seenOf x'.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) ≤ 3 := by
        rcases hpin1 with h' | h' | h'
        · rcases hafter with h'' | ⟨_, _, _, h''⟩ <;> rw [hx, h''] at h' <;> cases h'
        · exact absurd hx (h' _)
        · omega
      omega
    obtain ⟨p', rfl, hc1, hpend1⟩ := k22Ready3_nil hR hsm hpc h3
    obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
      (clearCfg := clearCfg) hth (p := p') (.inr (by simp [hc1, Macro.anyNestedList]))
    obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc1 hpend1
      x'.mem
    rw [hagt] at hseg
    rw [hseg, hrd, hwr] at hhist
    refine k22LocalEq_step env σ threads cfg clearCfg st (g := tx / 32) (fun ext he o ho => ?_)
      (fun _ _ _ => rfl) A hl off
    rw [hhist] at he
    have := List.append_cancel_left he
    subst this
    simp only [List.mem_singleton] at ho
    exact .inr (.inr ho)
  · obtain ⟨bx', tx', hb, -, -, hhist, hev, -⟩ :=
      genK22C_fire_half env σ threads cfg clearCfg L rank initH hR hpc st
    refine k22LocalEq_step env σ threads cfg clearCfg st (g := tx / 32) (fun ext he o ho => ?_)
      (fun _ _ _ => rfl) A hl off
    rw [hhist] at he
    have := List.append_cancel_left he
    subst this
    simp only [List.mem_singleton] at ho
    subst ho
    simp only [Agent.thread.injEq] at hb
    rw [← hb.1] at hev
    exact .inr (.inl ⟨e', _, rfl, hev⟩)

/-- UNSIGNED (round 30). **The two range values of `hmem` on chains** (the first two parts of
`hmem` of `genK22C_casePostR` and `genK22C_localStepR_initCasesZC`). At a pair of a chain from the
initial configuration `initial σ` where thread `tx` of rank CTA `bx` is ready at `p` and its hand
thread is at `afterWaitPC` (so the thread has issued 4 events, `k22Ready_after4`), `p`'s frame
evaluates `rank_begin_idx` and `rank_end_idx` to the head's values. The chain splits at the fire
to count 2, the count-2 fire and the rank segment's step from `x2` before it, then the count-3
fire and the empty count-3 segment before it. At `x2` the hand thread is at its start PC
(`k22Ready2_start`), so writer 1's `genK22C_rankSegAt_splitZ`, with `hz` from `genK22C_hzC`,
gives `K22RankSegAt`. `genK22C_rankRest_round` and `Nested.program_next_nil` give the count-3 cut,
`genK22C_localEq_chain24` the local cells from `y2` to the end, and `genK22C_rangeVals4_frame` the
values. Named: the premises of `genK22C_rankSegAt_splitZ` (`hstartR`, `hfr`, `hsegmem`) and of
`genK22C_hzC` (`hscS`, `hsc00`, `hros`, `hinitK`, `hP`, `hall`). -/
theorem genK22C_rangeValsR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) {u0 : Config K22PC}
    (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    (hstartR : ∀ {bx tx : Nat} {a : ScaleArgs}, L.smBegin ≤ bx → threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      ∃ f0, ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc a.threadAgent = some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) ∧
        K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0)
    (hfr : ∀ {bx tx : Nat} {a : ScaleArgs} {f0 : Expr.Frame}, L.smBegin ≤ bx →
      threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0 →
      K22RankSegFrameZ cfg clearCfg L rank a bx tx f0)
    (hsegmem : K22RankSegMem env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    (hsc00 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hros : ∀ bx, L.smBegin ≤ bx → ∃ members : List Agent,
      env.roster (k22Phase (Layout.layoutCta rank bx)) = some members ∧ members.length = 256 ∧
      members.Nodup ∧ (∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) ∧
      ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
        x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hinitK : ∀ bx, L.smBegin ≤ bx → env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hP : ∀ bx, L.smBegin ≤ bx → ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    (hall : ∀ bx, L.smBegin ≤ bx → ∀ t, t < 256 → ∃ o : ScaleArgs,
      threads o.threadAgent = some o ∧ o.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t) :
    ∀ {x : Config (Except String Cursor)} {xh : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xh → L.smBegin ≤ bx →
      x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      xh.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      Expr.eval (p.frame x.mem) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) ∧
      Expr.eval (p.frame x.mem) (sc `rank_end_idx) =
        .ok (.integer (L.rankBegin bx + L.rankCount bx)) := by
  intro x xh bx tx p hreach hsm hgc hhc
  have hR : K22SimRel cfg clearCfg L rank initH x xh := simReach_rel hreach
  obtain ⟨-, htx⟩ := k22Hand_range hR.handRun.choose_spec (by rw [hhc]; rfl)
  have htx' : tx < 256 := h256 ▸ htx
  obtain ⟨a, hth, hagt⟩ := hall bx hsm tx htx'
  obtain ⟨f0, -, hL⟩ := hstartR hsm hth hagt
  obtain ⟨-, -, -, -, -, -, -, -, -, hctxa, hcta, -⟩ := hL
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, hagt, hcta]
  have h4 := k22Ready_after4 hR hsm hgc hhc
  -- the fire to count 2
  obtain ⟨x1, x1h, ch1, w1, w1h, cs1, hx1, hn1, st1, hrun1, hw1, hw1x⟩ :=
    simReach_split (fun y : Config (Except String Cursor) =>
        2 ≤ seenOf y.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) hreach
      (show 2 ≤ seenOf x.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) by omega)
      (fun h2 => by
        have h0 : seenOf ((genLaunchC env σ threads vals cfg clearCfg).initial σ).history
            (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0 := rfl
        dsimp only at h2
        omega)
  have hw1' : 2 ≤ seenOf w1.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) := hw1
  have hx1' : ¬ 2 ≤ seenOf x1.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) := hn1
  have hinit1 : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 w1 w1h :=
    .next hx1 st1 hrun1 (simReach_start_rel hw1x)
  obtain ⟨⟨c1, hw1pc⟩, hw1n⟩ : (∃ c, w1.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
      some (.ready c)) ∧ seenOf w1.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) ≤ 2 := by
    rcases step_seen_cases st1 (.thread (Layout.layoutCta rank bx) (tx / 32) tx) with
      heq | ⟨rfl, e, tl, k, hpc1⟩
    · exfalso; omega
    · obtain ⟨vs, hv⟩ := step_waiting_ready hpc1 st1
      obtain ⟨-, -, -, -, -, hh1, -, -⟩ :=
        genK22C_fire_half env σ threads cfg clearCfg L rank initH (simReach_rel hx1) hpc1 st1
      have : seenOf w1.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
          seenOf x1.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) + 1 := by
        rw [hh1, seenOf_append]; simp [seenOf, issuedBy]
      exact ⟨⟨_, hv⟩, by omega⟩
  -- the count-2 fire
  obtain ⟨x2w, x2wh, w2, w2h, e2, tl2, k2, vs2, hx2w, hn2w, hpc2w, st2w, hw2pc, hw2n, hw2x, hx2wx⟩ :=
    simReach_fire_split (b := .thread (Layout.layoutCta rank bx) (tx / 32) tx) (n := 2) hw1x
      (by omega) hw1n
  obtain ⟨-, -, -, -, -, hh2, -, -⟩ :=
    genK22C_fire_half env σ threads cfg clearCfg L rank initH (simReach_rel hx2w) hpc2w st2w
  have hc2 : seenOf w2.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
      seenOf x2w.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) + 1 := by
    rw [hh2, seenOf_append]; simp [seenOf, issuedBy]
  -- the rank segment's step before it
  obtain ⟨x2, x2h, y2, y2h, pc2, hx2, hpc2, st2, hnext2, hsy2, hy2pc, hy2c, hx2c⟩ :=
    simReach_seg_split hx2w hpc2w (by rw [hw1pc, hpc2w]; intro h; cases h)
  have hs2 : seenOf x2.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2 := by
    have := (simReach_pinFrom (.thread (Layout.layoutCta rank bx) (tx / 32) tx) hx2).1
    have := (simReach_pinFrom (.thread (Layout.layoutCta rank bx) (tx / 32) tx) hx2c).1
    omega
  have hreach2 := simReach_trans hinit1 hx2
  obtain ⟨hhand2, p2, rfl, htodo⟩ := k22Ready2_start (simReach_rel hx2) hsm hpc2 hs2
  have hseg := genK22C_rankSegAt_splitZ env σ threads cfg clearCfg h he hr L rank initH h256 hstartR
    (fun _ => rfl) hfr hsegmem
    (genK22C_hzC env σ threads cfg clearCfg h he hr L rank initH h256 h8 hscS hsc00 hros hinitK hP
      hall) hreach2 hsm hth hagt hpc2 hhand2 hs2
  obtain ⟨gE, hgE, hthr, hph, -⟩ := hseg.2.2.2.2.2.2
  obtain ⟨hk', hn'⟩ := genK22C_rankSeg_syncNames cfg clearCfg h hr a.worker _ hctxa
    (k22Worker_tid a) hgE
  have hnext2' : (Nested.program a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
        (.ok p2) x2.mem = .emitGroup e2 tl2 k2 := by
    rw [← hagt] at hnext2
    rw [← (genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
      (clearCfg := clearCfg) hth (p := p2)
      (.inr (genK22C_rankRest_code cfg clearCfg h hr htodo hseg.1).2)).2]
    exact hnext2
  obtain ⟨-, -, hround⟩ := genK22C_rankRest_round cfg clearCfg h hr a.worker a.signalRegion htodo
    hseg.1 hseg.2.1 hseg.2.2.1 hag hctxa (k22Worker_tid a) (hn'.symm.trans hthr)
    (hk'.symm.trans hph) x2.mem hnext2'
  obtain ⟨p3, hp3, hc3c, -, hcut3⟩ := hround vs2
  -- the count-3 fire
  obtain ⟨x3, x3h, w3, w3h, e3, tl3, k3, ws, hx3, hn3, hpc3, st3, hw3pc, hw3n, hw3x, hx3x⟩ :=
    simReach_fire_split (b := .thread (Layout.layoutCta rank bx) (tx / 32) tx) (n := 3) hw2x
      (by omega) (by omega)
  have hkp : k3 ws = .ok p := by
    obtain ⟨hle, hpin⟩ := simReach_pinFrom (.thread (Layout.layoutCta rank bx) (tx / 32) tx) hw3x
    rcases hpin with h' | h' | h'
    · rw [hgc, hw3pc] at h'
      simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at h'
      exact h'.symm
    · exact absurd hgc (h' _)
    · omega
  -- the empty count-3 segment before it
  obtain ⟨y3, y3h, -, -, pc3, hy3, hpc3y, -, hnext3, -, -, -, hy3x3⟩ :=
    simReach_seg_split hx3 hpc3 (by rw [hw2pc, hpc3]; intro h; cases h)
  have hpc3e : pc3 = .ok p3 := by
    obtain ⟨-, hpin⟩ := simReach_pinFrom (.thread (Layout.layoutCta rank bx) (tx / 32) tx) hy3
    have := (simReach_pinFrom (.thread (Layout.layoutCta rank bx) (tx / 32) tx) hy3x3).1
    rcases hpin with h' | h' | h'
    · rw [hpc3y, hw2pc, hp3] at h'
      simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at h'
      exact h'
    · exact absurd hpc3y (h' _)
    · omega
  subst hpc3e
  obtain ⟨-, hpend3, -⟩ := genK22C_rankBarrier_midD cfg clearCfg h hr a.worker a.signalRegion htodo
    hseg.1 hseg.2.1 hseg.2.2.1 hag hctxa (k22Worker_tid a) (hn'.symm.trans hthr)
    (hk'.symm.trans hph) x2.mem hnext2' hp3
  obtain ⟨k3', hk3c, -⟩ := hcut3 y3.mem
  have hk33 : k3' = k3 := by
    rw [← hagt] at hnext3
    rw [(genLaunchC_program_nested (env := env) (σ := σ) (vals := vals) (cfg := cfg)
      (clearCfg := clearCfg) hth (p := p3) (.inr (by simp [hc3c, Macro.anyNestedList]))).2,
      Nested.program_next_nil a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc3c hpend3
        y3.mem hk3c] at hnext3
    injection hnext3
  subst hk33
  have hE : K22LocalEq a.worker.cta tx x y2 := by
    rw [hcta]
    exact genK22C_localEq_chain24 env σ threads cfg clearCfg L rank initH hsm hth hagt
      (simReach_trans hy2c hx2wx) hy2pc (hsy2.trans hs2) hgc h4
  obtain ⟨f', hrun, -, -, hV⟩ := genK22C_rangeVals4_frame cfg clearCfg h hr L rank a hcta hag hctxa
    h256 htx' h8 hseg htodo hnext2' hp3 hk3c hkp
  obtain ⟨f'', hrun', hy2⟩ := genK22C_rankSeg_segMem env σ threads cfg clearCfg h hr hth
    (by rw [hagt]; exact hpc2) htodo hseg.1 hseg.2.1 (by rw [hagt]; exact st2)
  obtain rfl : f'' = f' := by rw [hrun] at hrun'; exact (Except.ok.inj hrun').symm
  refine hV x.mem fun q hq => ?_
  rcases hq with hq | hq <;>
  · rw [k22LocalVar_mem_addr hq, hE _ rfl, hy2]

/-- UNSIGNED (round 30). **The row value at the rank segment's step, on a chain**
(`genK22C_rankSeg_rowCount` with its `hz` from `genK22C_hzC`, which is `genK22C_seg2_zeroRC` for
every column). At a pair of a chain from `initial σ` where thread `tx` of rank CTA `bx` is ready
at `p2` at count 2 (so its hand thread is at its start PC, `k22Ready2_start`), its step to `y2`
writes `threadRankCount bx tx col` at the image of `shRankAddr rank bx tx col` for every
`col < rankCount`. `K22SegInv` and `K22SegExtra` come from writer 1's `genK22C_rankSegAt_splitZ`.
Named, besides the premises of `genK22C_rangeValsR`: `ranks_per_sm = 8` in every launch worker's
captures (`hk8`), `hal`, `numTokens < 2^31` (`hB`), and, at the cursor's frame, the free rank head
scalars (`hfreeH`) and the `int32` dtype of the counts view (`hdt`). -/
theorem genK22C_rowCountR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) {u0 : Config K22PC}
    (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    (hstartR : ∀ {bx tx : Nat} {a : ScaleArgs}, L.smBegin ≤ bx → threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      ∃ f0, ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc a.threadAgent = some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) ∧
        K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0)
    (hfr : ∀ {bx tx : Nat} {a : ScaleArgs} {f0 : Expr.Frame}, L.smBegin ≤ bx →
      threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0 →
      K22RankSegFrameZ cfg clearCfg L rank a bx tx f0)
    (hsegmem : K22RankSegMem env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    (hsc00 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hros : ∀ bx, L.smBegin ≤ bx → ∃ members : List Agent,
      env.roster (k22Phase (Layout.layoutCta rank bx)) = some members ∧ members.length = 256 ∧
      members.Nodup ∧ (∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) ∧
      ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
        x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hinitK : ∀ bx, L.smBegin ≤ bx → env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hP : ∀ bx, L.smBegin ≤ bx → ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    (hall : ∀ bx, L.smBegin ≤ bx → ∀ t, t < 256 → ∃ o : ScaleArgs,
      threads o.threadAgent = some o ∧ o.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t)
    (hal : ∀ a : ScaleArgs, threads a.threadAgent = some a → AllocsScoped a.worker)
    (hk8 : ∀ a : ScaleArgs, threads a.threadAgent = some a →
      a.worker.consts.lookup `ranks_per_sm = some (.integer 8))
    (hB : L.numTokens < 2^31)
    {x2 y2 : Config (Except String Cursor)} {x2h : Config K22PC} {bx tx : Nat} {p2 : Cursor}
    (hreach : K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x2 x2h) (hsm : L.smBegin ≤ bx)
    (hpc2 : x2.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p2)))
    (hs2 : seenOf x2.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2)
    (hfreeH : ∀ m ∈ rankHeadScalars, (p2.frame x2.mem).names.lookup m = none)
    (hdt : ∀ rsh, (p2.frame x2.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
      rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (st2 : step (genLaunchC env σ threads vals cfg clearCfg) x2
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) y2) :
    ∀ col, col < L.rankCount bx → y2.mem.cell (k22φ L (Layout.shRankAddr rank bx tx col)) =
      .of .int (L.threadRankCount bx tx col) := by
  obtain ⟨hhand2, p2', hpe, htodo⟩ := k22Ready2_start (simReach_rel hreach) hsm hpc2 hs2
  cases hpe
  obtain ⟨-, htx⟩ := k22Hand_range (simReach_rel hreach).handRun.choose_spec (by rw [hhand2]; rfl)
  have htx' : tx < 256 := h256 ▸ htx
  obtain ⟨a, hth, hagt⟩ := hall bx hsm tx htx'
  obtain ⟨f0, -, hL⟩ := hstartR hsm hth hagt
  obtain ⟨-, -, -, -, -, -, -, -, -, hctxa, hcta, -⟩ := hL
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, hagt, hcta]
  have hz := genK22C_hzC env σ threads cfg clearCfg h he hr L rank initH h256 h8 hscS hsc00 hros
    hinitK hP hall hreach hsm hpc2 hhand2 hs2
  obtain ⟨hsig, hpend, -, hf, hX, -⟩ := genK22C_rankSegAt_splitZ env σ threads cfg clearCfg h he hr L
    rank initH h256 hstartR (fun _ => rfl) hfr hsegmem
    (genK22C_hzC env σ threads cfg clearCfg h he hr L rank initH h256 h8 hscS hsc00 hros hinitK hP
      hall) hreach hsm hth hagt hpc2 hhand2 hs2
  obtain ⟨hsb, hse, hbe⟩ := k22Worker_storage_head a
  exact genK22C_rankSeg_rowCount env σ threads cfg clearCfg h hr L rank bx tx hth hag hctxa
    (hal a hth) (hk8 a hth) hsb hse hbe h256 htx' h8 hB (by rw [hagt]; exact hpc2) htodo hsig hpend
    hf hX hfreeH hdt (fun col hc => by rw [k22ShCell_eq L]; exact hz col hc)
    (by rw [hagt]; exact st2)

/-- UNSIGNED (round 30). **`hmem` on chains, with the counts named per row.** The two range values
are `genK22C_rangeValsR`; `hsums` is `genK22C_rankSums_of_cells` at the post-barrier frame, whose
`K22TailInv` is `k22TailInv_of_rankPostPin` (`K22RankPostPin` from the relation,
`k22Seen_rankPostPin`) with those values. Named, at every chain pair where the thread is ready and
its hand thread is at `afterWaitPC`: the `int32` dtype of the counts view at the cursor's frame
(`hdt4`) and the cells of column `tx` holding the hand counts (`hcells`, the composition of
`genK22C_rowCountR` over the rows, not proved), and `numTokens < 2^31` (`hB`). -/
theorem genK22C_hmemR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) {u0 : Config K22PC}
    (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    (hstartR : ∀ {bx tx : Nat} {a : ScaleArgs}, L.smBegin ≤ bx → threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      ∃ f0, ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc a.threadAgent = some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) ∧
        K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0)
    (hfr : ∀ {bx tx : Nat} {a : ScaleArgs} {f0 : Expr.Frame}, L.smBegin ≤ bx →
      threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0 →
      K22RankSegFrameZ cfg clearCfg L rank a bx tx f0)
    (hsegmem : K22RankSegMem env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    (hsc00 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hros : ∀ bx, L.smBegin ≤ bx → ∃ members : List Agent,
      env.roster (k22Phase (Layout.layoutCta rank bx)) = some members ∧ members.length = 256 ∧
      members.Nodup ∧ (∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) ∧
      ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
        x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hinitK : ∀ bx, L.smBegin ≤ bx → env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hP : ∀ bx, L.smBegin ≤ bx → ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    (hall : ∀ bx, L.smBegin ≤ bx → ∀ t, t < 256 → ∃ o : ScaleArgs,
      threads o.threadAgent = some o ∧ o.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t)
    (hB : L.numTokens < 2^31)
    (hdt4 : ∀ {x : Config (Except String Cursor)} {xh : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xh → L.smBegin ≤ bx →
      x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      xh.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      ∀ rsh, (p.frame x.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
        rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hcells : ∀ {x : Config (Except String Cursor)} {xh : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xh → L.smBegin ≤ bx →
      x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      xh.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      ∀ i < 256, x.mem.cell (k22φ L (Layout.shRankAddr rank bx i tx)) =
        .of .int (L.threadRankCount bx i tx)) :
    ∀ {x : Config (Except String Cursor)} {xh : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xh → L.smBegin ≤ bx →
      x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      xh.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      Expr.eval (p.frame x.mem) (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx)) ∧
      Expr.eval (p.frame x.mem) (sc `rank_end_idx) =
        .ok (.integer (L.rankBegin bx + L.rankCount bx)) ∧
      ∀ rsh, (p.frame x.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
        rsh.dtype = .int ∧ rsh.int64 = Bool.false ∧ K22RankRedSums rsh tx (p.frame x.mem).memory := by
  intro x xh bx tx p hreach hsm hgc hhc
  have hR : K22SimRel cfg clearCfg L rank initH x xh := simReach_rel hreach
  obtain ⟨-, htx⟩ := k22Hand_range hR.handRun.choose_spec (by rw [hhc]; rfl)
  obtain ⟨a, hth, hagt⟩ := hall bx hsm tx (h256 ▸ htx)
  obtain ⟨hvb, hve⟩ := genK22C_rangeValsR env σ threads cfg clearCfg h he hr L rank initH h256 h8
    hstartR hfr hsegmem hscS hsc00 hros hinitK hP hall hreach hsm hgc hhc
  have hT := k22TailInv_of_rankPostPin L rank x.mem hagt (k22Seen_rankPostPin hR hsm hgc hhc) hvb hve
  exact ⟨hvb, hve, genK22C_rankSums_of_cells L hB h256 hT (hdt4 hreach hsm hgc hhc)
    (hcells hreach hsm hgc hhc)⟩

/-- UNSIGNED (round 30). **`LocalStepR` with `hmem` reduced to the counts**:
`genK22C_localStepR_initCasesZC` with `hmem` from `genK22C_hmemR`. The range values are proved; in
place of `hmem` stay `hdt4` (the counts view's dtype at the post-barrier frame), `hcells` (the
counts in memory at the post-barrier pairs) and `numTokens < 2^31`. -/
theorem genK22C_localStepR_initCasesZR (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) {vals : List (Name × Int)} (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (h : RankClearBarrier clearCfg)
    (he : cfg.expertBarrier = Bool.true) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (initH : DistState) {u0 : Config K22PC}
    (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8) (hEPS : L.expertsPerSM = 4)
    (hB : K22ExpertCountBound L)
    (hinit : ∀ bx, (genLaunchC env σ threads vals cfg clearCfg).initialCount
      (SyncCut.phaseObject (Layout.layoutCta rank bx) 256) = 0)
    (hs0 : K22ThrInv threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hstartE : ∀ {bx tx : Nat} {a : ScaleArgs}, bx < L.smBegin → threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      ∃ f0, ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc a.threadAgent = some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) ∧
        K22ExpLaunchAt cfg clearCfg L rank vals threads a bx tx f0)
    (htopk : ∀ {s : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat}
      {f0 : Expr.Frame},
      K22Reach env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s u → bx < L.smBegin →
      s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
        some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) →
      K22TopkInput L rank ((Cursor.start f0 (k22LowBody cfg clearCfg tx) []).frame s.mem))
    (hpin0 : ∀ {s : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat}
      {f0 : Expr.Frame} {a : ScaleArgs},
      K22Reach env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s u → bx < L.smBegin →
      threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
        some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) →
      ∀ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) [])) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 →
      ∀ vs p', k1 vs = .ok p' → K22MidPin cfg clearCfg L (Layout.layoutCta rank bx) bx tx p')
    (hstartR : ∀ {bx tx : Nat} {a : ScaleArgs}, L.smBegin ≤ bx → threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      ∃ f0, ((genLaunchC env σ threads vals cfg clearCfg).initial σ).pc a.threadAgent = some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))) ∧
        K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0)
    (hctx : ∀ a : ScaleArgs, threads a.threadAgent = some a → a.worker.allocs = k22Allocs)
    (hal : ∀ a : ScaleArgs, threads a.threadAgent = some a → AllocsScoped a.worker)
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σ threads vals cfg clearCfg) x ch y → K22ScopedCursors threads y)
    (hrows : ∀ {v : Config (Except String Cursor)} {vH : Config K22PC} {bx tx : Nat},
      K22Reach env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 v vH → bx < L.smBegin →
      vH.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      K22RowsR env σ threads vals cfg clearCfg L rank initH bx tx v)
    {args : Bindings} (hlc : LoweredConsts threads cfg args)
    (hsc00 : K22ScopedCursors threads ((genLaunchC env σ threads vals cfg clearCfg).initial σ))
    (hfr : ∀ {bx tx : Nat} {a : ScaleArgs} {f0 : Expr.Frame}, L.smBegin ≤ bx →
      threads a.threadAgent = some a →
      a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx →
      K22RankLaunchAt cfg clearCfg rank vals threads a bx tx f0 →
      K22RankSegFrameZ cfg clearCfg L rank a bx tx f0)
    (hsegmem : K22RankSegMem env σ threads vals cfg clearCfg L rank initH ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0)
    (hros : ∀ bx, L.smBegin ≤ bx → ∃ members : List Agent,
      env.roster (k22Phase (Layout.layoutCta rank bx)) = some members ∧ members.length = 256 ∧
      members.Nodup ∧ (∀ a ∈ members, ∃ g t, a = .thread (Layout.layoutCta rank bx) g t) ∧
      ∀ x : ScaleArgs, threads x.threadAgent = some x → ∀ g t,
        x.threadAgent = .thread (Layout.layoutCta rank bx) g t → x.threadAgent ∈ members)
    (hinitK : ∀ bx, L.smBegin ≤ bx → env.initialCount (k22Phase (Layout.layoutCta rank bx)) = 0)
    (hP : ∀ bx, L.smBegin ≤ bx → ∀ b : ScaleArgs, threads b.threadAgent = some b → ∀ g t,
      b.threadAgent = .thread (Layout.layoutCta rank bx) g t →
      g = t / 32 ∧ b.worker.agent = .thread (Layout.layoutCta rank bx) (t / 32) t ∧
        ∃ f0b, K22Count2Prem σ cfg vals L rank bx b t f0b ∧
          ∀ m ∈ k22HeadTNames, f0b.names.lookup m = none)
    (hall : ∀ bx, L.smBegin ≤ bx → ∀ t, t < 256 → ∃ o : ScaleArgs,
      threads o.threadAgent = some o ∧ o.threadAgent = .thread (Layout.layoutCta rank bx) (t / 32) t)
    (hLb : ∀ bx, L.smBegin ≤ bx → bx < L.numSMs → L.rankBegin bx + 256 < 2^31 ∧
      L.rankCount bx ≤ 8 ∧ L.rankBegin bx + L.rankCount bx ≤ L.numRanks)
    (hNT : L.numTokens < 2^31)
    (hdt4 : ∀ {x : Config (Except String Cursor)} {xh : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xh → L.smBegin ≤ bx →
      x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      xh.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      ∀ rsh, (p.frame x.mem).names.lookup `tokens_per_rank_per_thread = some (.region rsh) →
        rsh.dtype = .int ∧ rsh.int64 = Bool.false)
    (hcells : ∀ {x : Config (Except String Cursor)} {xh : Config K22PC} {bx tx : Nat} {p : Cursor},
      K22Reach env σ threads vals cfg clearCfg L rank initH
        ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 x xh → L.smBegin ≤ bx →
      x.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)) →
      xh.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)) →
      ∀ i < 256, x.mem.cell (k22φ L (Layout.shRankAddr rank bx i tx)) =
        .of .int (L.threadRankCount bx i tx)) :
    LocalStepR (genLaunchC env σ threads vals cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 :=
  genK22C_localStepR_initCasesZC env σ threads cfg clearCfg h he hr L rank initH h256 h8 hEPS hB
    hinit hs0 hstartE htopk hpin0 hstartR hctx hal hscS hrows hlc hsc00 hfr hsegmem hros hinitK hP
    hall hLb (genK22C_hmemR env σ threads cfg clearCfg h he hr L rank initH h256 h8 hstartR hfr hsegmem
      hscS hsc00 hros hinitK hP hall hNT hdt4 hcells)

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
