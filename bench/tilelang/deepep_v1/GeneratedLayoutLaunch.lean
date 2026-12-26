import bench.tilelang.deepep_v1.DL85Insertion
import VeriTile.TileLang.Scale.CursorNested
import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Scale.UniformCells
import VeriTile.TileLang.Ops.FillPartition

/-! # K22: the generated launch of `get_dispatch_layout_main` on the #2804 stack (#2597)

UNSIGNED. Stacked simulation work for K22, built on F5 (`T.sync_threads()` cut), F7a (sites
nested under local branches), F10/F10b (per-thread `T.fill`/`T.clear`), F12 (the DL-85
insertion) and F15 (`Nested.threadLaunchAt`, the nested walk with the per-thread library). It
changes no signed statement and no hand-model definition.

`genBody cfg` is the body the per-thread launch runs: the block thread count that the F5 cut
needs (`SyncCut.declareThreads 256`, the source constant `threads = 256`), then (round 5) the
`Program.threadBody` code (#2657, F14–F18) of `genProgram cfg`, the quoted program with the F12
insertion: `genCode cfg`, the structural form of the lowering, which a `#guard` checks equal to
the `Program.threadBody` code in all four configurations (evaluation, not proof: the lowering's
`lower` and `firstStores` are well-founded, and the kernel does not reduce them). `genLaunch`
(round 6, decision 8040724698 on #2597) runs it through F20's `Nested.threadLaunchAtCells`, F15's
`Nested.threadLaunchAt` with the cell-aware DL-120 check (DL-165) on the lowering's records, with
the stated clear partition `k22Plan` (threads `[0, 256)`, width 4, DL-130).

**Scope (owner list 80 item 4).** Every result under `RankClearBarrier` is about **the
barrier-inserted version** of K22: the quoted program with the two DL-85 barriers and a CTA
barrier between the rank clear `DL:120` and the increment `DL:143`. The generated CUDA of all five
batch geometries has that barrier (GPU batch #2902, judged PASS, cited at `RankClearBarrier`); it
stays a named premise, registered the DL-85 way.

**Proved (symbolic in the worker, the checker, the frame and the continuation):**
- `genLaunch_program`: each thread runs the nested-site program with the per-thread library;
- **round 6, the launch starts:** `genBody_uniformCells`, `genBodyC_uniformCells`: the lowered
  body passes F20's cell-aware DL-120 check on `k22Cells` in every configuration, with or without
  the clear barrier; `genLaunch_start`, `genLaunchC_start`: under `LoweredAllocs cfg` (the
  lowering's records are `k22Allocs`, checked by `#guard`; `k22Allocs_cells`) every participating thread starts
  at its `ScaleArgs.initialCursor`; `genLaunchC_program`; these replace round 5's
  `genBody_uniform_refused` and `genLaunch_refused` (and the then-supporting
  `genBody_uniform_unlowered`, `genBody_uniform_quoted`), the stop of round 5;
- `genBody_sites`, `genBody_noLoopSite`: the only communication sites of the body are the
  inserted barriers, one per enabled anchor, and none sits in a loop or a role;
- `genK22_dl95_splice`, `genK22_dl118_splice` (with `dl95_arm`, `dl118_arm`): at `DL:95` and
  `DL:118` the walk evaluates the CTA-uniform guard and continues with the F12 arm, which ends
  with the barrier before the reader guard;
- `genK22_one_barrier_per_cta`, `genK22_barrier_events`: no CTA passes both guards, and the F5
  events of a thread's first barrier are the hand model's DL-85 lowering at `threads = 256`;
- `genK22_clear_threadLibraryAt`, `genK22_clear_builder`, `genK22_clear_share`: the clears
  `DL:89` and `DL:120` run in the segment with the F10 builder, each thread's share of
  `[0, 256)` at width 4 (stop 1 of the first hand-back, cleared by F15);
- `genK22_expertClear_ownRow`, `genK22_rankClear_crossRow`: the expert buffer is cleared row by
  row; for every width `v ≤ 4` the rank buffer clear crosses rows;
- `genK22_rankClear_beforeBarrier`: in the `DL:118` arm the clear `DL:120` and the increment
  `DL:143` precede the DL-85 barrier with no site between them, so that barrier orders neither
  against the other thread's (blocker (2)); hence the named premise `RankClearBarrier`;
- `genBodyC_rankArm`, `genK22C_rank_barrier_events`: under that premise the clear barrier
  separates the two, the lowered body passes the cell-aware uniformity check, and the
  DL-85 rank barrier becomes the second barrier of a rank-CTA thread, with return threshold
  `2 * 256` (the
  counter offset of plan §4 row 6);
- `factoryBinding_numSMs`, `factoryBinding_expertsPerRank`, `factoryBinding_of`: the caller-side
  binding `FactoryBinding` of the factory arguments `DL:1–8` to `LayoutParams` (the #2580
  admission entry; no claim about the factory, which `genK22_factory_refused` records).

- step 1 of the simulation, the rank segment (§12): `genK22C_rankSeg` and
  `genK22C_rankSegment_walk` (after the clear barrier the walk runs `rankSeg`, `DL:122–145`, as
  one `stmtsFx` segment with the per-thread library and stops at the DL-85 rank barrier, via
  `walkS_plain`, `walkL_plain`, `walkL_append`); `genK22_tokenLoop_plan` (the symbolic run of
  the `DL:127` header `T.serial(tx, num_tokens, threads)`: the plan visits `stridedTokens`, in
  order, via `serialRangeAux_ints`) and `serialPlan_unit` (`DL:131`, `DL:140`);
  `genK22C_rankSeg_stores`, `genK22_dl143_write`, `genK22_dl142_write` (the generated cells of
  `DL:142–145` are the images of the hand cells under `φSh 8` and `φView`, via `select_two`,
  `indexCell_two`), with `φSh_rank`, `φSh_rank_inj`, `φView_inj`; `genK22C_dl140_shape`
  (`DL:143` runs only under the `DL:141` guard).

**Stated, not proved:** `simAgent` (with `simAgent_inj`), `EventSim`, `OccSim` (revised in the
second round, see its docstring) and `CurSim` (instances for the rank segment and its two barriers
in rounds 9–10), the step-to-run simulation onto
`k22Launch L rank {}` (plan §6); `GenK22Correct`, the judgments of `k22_correct` on
`genLaunchC` under `DL85CompilerBarrier` and `RankClearBarrier`; `GenK22QuotedNotDRF`, a
candidate (#1709 vocabulary) on the quoted body.

**Round 5 (§1, §13).** With F17 and F18 `Program.threadBody` admits the program, and `genBody`
is its code, so the round-3 `allocVar_init_error` family is superseded and dropped. On the lowered
statements sections 2–12 keep their statements except: `expertGuard`, `rankGuard`, `dl143Stmt`,
`isDl143`, `guard141` and `genK22_dl143_write`'s `hcol` read scalars as `n[0]`; `dl95_arm` and
`dl118_arm` use the lowered reader guards (`isLoweredExpertRead`, `isLoweredRankRead`), since
F12's recognizers match the unlowered `b + tx < e`; `genK22C_dl140_shape` has the lowered loop
bounds; `genBody_quoted` is now `genProgram` of the empty configuration; `genBody_uniform` and
`genLaunch_start` become `genBody_uniform_refused` and `genLaunch_refused`; `genBodyC_rankArm`
states the refusal in place of the uniformity check. `genK22C_rankSeg_head` is new.

**Review follow-ups (§14).** `OccSim` gains `seen`: relaxation 2 holds only before the clear
barrier, and relaxation 3 requires the hand store to store 0. The named sets and map are
`k22RankCleared` (in shared space, `k22RankCleared_shared`), `k22Extra` and the global `k22φ`
(`k22φ_space_region`, `k22φ_shRank`, `k22φ_tok`, one-to-one per family: `k22φ_shRank_inj`,
`k22φ_tok_inj`). `genK22_rankClear_cover` is the K22 instance of clear coverage with its zero.
`occSim_segment_access` is the one-way replacement for D4's `occSim_access_nonInput`.

**Round 6 (§1, §8).** The launch moved to `Nested.threadLaunchAtCells`; sections 2–12 were
rechecked against it: their statements are about `genBody`/`genBodyC` and the walk, which the move
does not change (`genLaunch_program`, `genLaunchC_program`: the same program), except
`genBodyC_rankArm`, whose uniformity conjunct is now the passing cell-aware check.

**Round 7 (§16).** Step 1's write bound reaches the whole rank segment `DL:122–145`, token loop
`DL:127` included: `genK22C_rankSeg_bounded` and its region form `genK22C_rankSeg_bounded_k22`
(under `RankClearBarrier` and the lowering's records, the segment writes only thread-local cells,
the rank's `is_token_in_rank` buffer and the CTA's `tokens_per_rank_per_thread` buffer), through
the bound rules of §16 for stores, updates, scalar assignments, thread-local allocations, the
per-thread `T.clear` (every arm of `threadFillFor`), branches and loops (`loopPlanWith_ints`),
combined by `stmtFx_bounded` over the statements `segOk` accepts. `genK22_dl142_k22φ` and
`genK22_dl143_k22φ` give the generated cells of `DL:142–145` as `k22φ` images of the hand cells.

**Round 8 (§17).** A frame-aware `Fx.Framed` calculus carries `rank_begin_idx[0]`,
`rank_end_idx[0]` and the name and view facts through the loops, with per-binding scope
invariants. `genK22C_rankSeg_framed`: from a frame with those facts (`K22SegInv`), the rank segment
writes only the thread's own scalar storage and the `k22φ` images of the hand block's stores, and
leaves every other cell unchanged. `genK22C_rankSeg_occWrite` gives `OccSim`'s write clause from it,
given that the hand block holds a store to every hand rank-block store address.

**Round 9 (§18).** `Fx.framed_condR`/`Fx.framed_loopR` take a general read bound. A read
calculus (`valReadsOk`, `stmtReadsOk`, `stmtFx_boundedR`) bounds the reads of the scalar and
thread-local statements by `k22Extra`, and `genK22_dl140_read` those of `DL:140–145` cell-exactly.
`genK22C_rankSeg_occRead`: from a frame satisfying `K22SegInv` whose read names
(`k22SegReadNames`) are bound inside `k22Extra`, every cell the rank segment reads is extra or the
`k22φ` image of a store of the hand block (relaxation 1). `k22HandRun_stores` proves from
`k22Next` that the hand rank block (`k22HandBlock`) stores every address of `k22HandRankStores`,
which discharges the hand-block premise (`k22HandBlock_hys`, `genK22C_rankSeg_occWrite_hand`).

**Round 10 (§19, §20).** A must-write calculus (`Fx.Must`, `Fx.must_loop`, `Fx.must_stmts_last`):
`genK22C_rankSeg_tokWrites`, a successful run of the rank segment from a `K22SegInv` frame writes
the `k22φ` image of every hand token store. `k22HandRun_cases` lists the hand rank block's events.
`genK22C_rankSeg_occSim` assembles all five clauses of `OccSim (k22φ L) (k22Extra L rank)
(k22RankCleared L rank)` for the rank segment, under the value obligation `hsh` (the shared stores
with a nonzero hand count). `genK22C_clearBarrier_curSim` and `genK22C_rankBarrier_curSim` give
`CurSim.atClearBarrier` and `CurSim.atBarrier` for a rank-CTA thread, from hypotheses on the head's
runs and guard values and on the phase lookups (`genK22C_clearBarrier_curSim` is vacuous on the
front end without #2928, where its `h2` cannot hold; §29 discharges its hypotheses with #2928). `genK22_tokBody_framed` and
`genK22C_rankSeg_framed` now go through per-statement lemmas (`genK22_tokBody_framedEach`,
`genK22C_rankSeg_framedEach`); their statements are unchanged.

**Round 11 (§20–§23).** `genK22C_rankSeg_hsh` proves round 10's `hsh` and
`genK22C_rankSeg_occSimVal` is the rank segment's `OccSim` without it (§21: the `DL:141` guard
from the `is_in_rank` values, `K22InRankPos`, and must-writes of `DL:143` through `DL:140`, the
token body, the token loop and the segment, with `Fx.must_stmts_post`); its premise `hval` is the
value run of `DL:128–138`. `genK22C_rankBarrier_round` (§20, now the proof of
`genK22C_rankBarrier_next`) gives both halves of the DL-85 rank barrier. §22: the hand thread
reaches `rankBarArrive` (`k22HandEnd_rankBarArrive`) and returns to `afterWaitPC`
(`k22Next_rankBarWait`); `genK22C_rankBarrier_afterSim` gives `CurSim.atBarrier` and then
`CurSim.afterBarrier`; `eval_expertGuard`, `eval_rankGuard` give the head's guard values from its
scalars. §23: an expert CTA thread, `genK22C_expertBarrier_curSim` (`CurSim.atBarrier` at the DL-85
expert barrier) with the hand side `k22ExpEnd_expBarArrive`.

**Round 12 (§24).** The named input premise `K22TopkInput` (the `int64` view of `topk_idx`, its
cells `L.topkIdx`, `num_topk = topK`; round 13 added the range `[-1, numExperts)`, which round 14
weakens to the `int32` range). Value lemmas for the head run: `allocate_int32`, `eval_sc_store`,
`genK22_scalarInit` (declaration and store of an `int32` scalar). Round 12's refusal at `DL:134`
(the int64-into-int32 store) is gone: #2910 models the pin's truncating cast, and its unsigned
refusal theorems are deleted.

**Round 13 (§24).** `eval_topk_read`, `eval_sc_store64`, `genK22_dl133_value`: under
`K22TopkInput` the `DL:134` store puts `L.topkIdx t j` in `expert_idx[0]`. Prep: `eval_min_int`,
`eval_le_int`, `eval_floorDiv_int`, `eval_guard135`, `eval_rankIdx136`.

**Round 14 (§25–§26).** `K22TopkInput` asks only the `int32` range of `L.topkIdx`. §25: with #2922
(merged in, in review) the three shaped records (`DL:88`, `DL:119`, `DL:128`) allocate dense `int32`
views from the factory captures (`K22Consts c.consts`, #2922 after review; `allocate_expSh_ok`, `allocate_rankSh_ok`,
`allocate_isInRank_ok`, `genK22_dl88_ok`, `genK22_dl128_ok`); round 13's six refusal theorems are
deleted. §26, non-vacuity at the start: a thread's start cursor holds the query-lowered body
`k22LowBody` (`genLaunchC_start_lowered`, through `K22Lowering.initialCursor_txHead`), and on it the
first three statements, through `DL:88`, run from every `K22StartFrame` (`genK22_lowHead3_ok`). The
unlowered `tx = T.get_thread_binding()` refuses (`genK22_txStmt_refused`), so the head hypothesis
`h1` of the two `CurSim` theorems is still unsatisfiable (`genK22C_head_refused`, now at statement
1) and their `htodo` premise fails at a start cursor (`k22LowBody_ne`): both were vacuous.

**Round 16 (§27).** The two `CurSim` theorems are restated on `k22LowBody` (the `genBodyC` forms
are deleted); `genK22_lowHead8_ok` discharges their head run `h1` for a thread of either class, with
the shared `T.clear` at `DL:89` (`genK22_sharedClear_ok`, `ThreadFillOk` for `k22Plan`) and the
`DL:95` guard (`genK22_lowHead8_guard`). For #2915: every site of the body is `T.sync_threads()`
(`genBodyC_sites_blockBarrier`) and a `[256, 1, 1]` block's threads are the 256 distinct agents
`.thread c (t / 32) t` (`k22_threadAgent`). `LoweredConsts` is the candidate premise on the factory
captures; `K22Consts` stays named.

**Round 17 (§28).** Frame vs captures: the launch body is the thread lowering of the unbound
factory, so `DL:91` and `DL:93` read `experts_per_sm` (and `num_experts`) as frame identifiers, and
the start frame binds only `bx` and `ScaleArgs.tensors` (`k22Frame_lookup`); `Program.bind` would
substitute the prelude bindings that `Exec.captures` filters (the `#guard`s of §28). The
distinct-storage premise holds for every launch worker (`k22Worker_storage_ne`). `K22Consts` follows
from `LoweredConsts` (`k22Consts_of_captures`, `K22Consts_of_lowered`). The expert `CurSim` has its
head, guard, thread count and phase discharged (`genK22C_expertBarrier_curSim_head`). The rank head
`DL:111–116` refuses at `DL:112`, `T.ceildiv` (`genK22_rankHead_refused`, candidate): the rank
`CurSim` is vacuous, and both classes stop there before `Completes`. (That refusal holds on the
front end without #2928; round 18 stacks #2928 and replaces it, §29.)

**Round 18 (§29), with #2928 stacked.** `T.ceildiv` evaluates as the pin (`eval_ceildiv_int`), and
the rank head `DL:111–116` runs (`genK22_rankHead6_ok`, statements `k22RankHead_eq`), as do
`DL:119–120` (`genK22_rankArm2_ok`, `k22RankArm_take2`). `genK22C_clearBarrier_curSim_head`
discharges every run, guard, thread-count and phase hypothesis of `genK22C_clearBarrier_curSim`
for a rank-CTA thread. The frame's constants come from the named candidate premise
`K22FrameCaptures` (`k22Frame_of_captures`; the wrappers `genK22C_clearBarrier_curSim_frame` and
`genK22C_expertBarrier_curSim_frame` take it instead of the frame lookups); it is to be removed when
P9 (generated launches lower the bound program) lands. The begin store is pin line 91 (`dl91`;
round 17's text called it `DL:90`, its declaration).

**Round 19 (§30): the expert segment's loop `DL:96–101` runs.** `genK22_expSeg_ok`: from a start
frame with the facts of `K22ExpLoopFrame` (the loop-header names `tx`, `num_tokens`, `threads`,
`K22TopkInput`, the range scalars and their cells, the counts view) and counts with room for every
increment (`ExpMem`), the `DL:96` loop succeeds; afterwards only memory changed, memory outside the
written cells is the start frame's, and every count is an `int32` value. `genK22_expSeg_ok_zero`
takes zero counts and the named candidate premise `K22ExpertCountBound` (`numTokens · topK < 2^31`)
instead. The proof is an invariant over the iterations (`Fx.iter_ok_inv`, new: no while/for
success lemma exists in the module, in `Scale`, or on the K24 and K25–K28 branches) with one
iteration of `DL:98–101` (`genK22_expBody_ok`): the narrowing store (`step_sc_store64_ok`), the
guard (`stmtFx_branch_run`) and the checked increment (`step_inc_ok`). The loop header reads
`threads`, `num_tokens` and `num_topk` as frame identifiers, as the head reads `experts_per_sm`.

**Round 20 (§31): the expert `CurSim` theorems no longer take `h2`.** `genK22_lowHead8_ok` also
exports the head's fixed names, the bindings of `tx`, the counts view and the two range scalars,
the zeroed row `tx` after the clear share (`genK22_expClear_cells`), and that cells outside the
CTA's shared space and the thread's local space (the `topk_idx` cells among them) keep their
values. `k22ExpLoopFrame_of_head` turns them into `K22ExpLoopFrame`, with storage-name disjointness
for the worker (`k22Worker_storage_exp`), so `genK22C_expertBarrier_curSim_head` and
`genK22C_expertBarrier_curSim_frame` run the segment from `genK22_expSeg_ok_zero` under
`K22ExpertCountBound`, with `threads` now among the `K22FrameCaptures` names (coordinator
decision).

**Round 20 (§32): the expert counts.** The iterations carry the exact counts (`Fx.iter_ok_pre`, an
invariant on the processed prefix; `genK22_expBody_ok` now also states each count's increment
`expHit`): `genK22_expSeg_count` gives count `[tx, e]` after the segment from zero counts, and
`expHit_sum_threadExpertCount` identifies it, for every column of the CTA's expert range, with
`L.threadExpertCount bx tx col`, the value the hand thread stores at `.expStore col`.
`genK22_expertSeg_handCounts` composes the head, the segment and this identity (with
`experts_per_sm = 4` and `num_experts` of `L`). This is the store-value clause of the expert
segment's simulation; its `OccSim` (the footprint clauses) is still open.

**Round 21 (§33): the expert segment's footprint, framed and cell-exact.** `genK22_expSeg_framed`
is the `Fx.Framed` of `DL:96–101` in the pattern of §16–§18: from the start frame `g1` with memory
equal to `g1`'s outside `k22ExpW` (`K22ExpSegInv`), the segment writes only inside `k22ExpWx` (the
thread's `expert_idx` cell and the cells `[tx, e]` of its own count row with `bv + e < ev`), reads
only inside `k22ExpRx` (thread-local cells, `topk_idx` and those row cells), and leaves every cell
outside `k22ExpWx` unchanged. Statement by statement (`genK22_expBody_fp`): `DL:98` reads and writes
nothing, `DL:99` writes the `expert_idx` cell and reads a `topk_idx` cell, the guard `DL:100` reads
the three range scalars and `DL:101` reads `expert_idx`, `expert_begin_idx` and the cell it writes.
The iterations use `Fx.iter_fp`, the frame the footprints' soundness (`stmtsFx_sound_lib`).
`genK22_expSeg_occWrite`/`genK22_expSeg_occRead` are the write and read clauses of the expert
`OccSim (k22φ L) (k22Extra L rank)` against the hand expert block `k22HandExpBlock` (its
`.expStore col` stores, `k22HandExpBlock_hys`), and `genK22_expertSeg_occFp` discharges their
premises from the head run. `genK22C_clearBarrier_resume_names` relates the cursor where the clear
barrier's round resumes to the head run's end frame `g3`: its names are `g3`'s under the phases 1
and 2, with `g3`'s fixed names and float layer (`syncThreads_round_names`,
`genK22C_clearBarrier_resume_lookup`).

**Round 22 (§34): the whole expert `OccSim`, with an expert clear class.** Coordinator decision
(tier A), a revision of the unsigned candidate parameters: `k22ExpCleared` (every cell of each
expert CTA's `[256, 4]` counts buffer, the `DL:89` clear) is the expert segment's clear class,
symmetric with relaxation 3's `k22RankCleared`; `k22Cleared` is their union and
`OccSim.mono_cleared` moves each segment's `OccSim` to it. `k22HandExpRun_cases` gives the hand
expert block event by event, hence the agent and load clauses (`genK22_expSeg_occAgent`,
`genK22_expSeg_occLoad`). Store coverage: a zero count has its image in `k22ExpCleared` with every
hand store to it storing 0 (`k22HandExpBlock_zero`); a nonzero count is in the segment's write set,
since the head leaves the cell 0, the segment ends with the count there
(`genK22_expertSeg_handCounts`) and a sound footprint keeps every cell outside its write set.
`genK22_expertSeg_occSim` is the expert `OccSim (k22φ L) (k22Extra L rank) (k22ExpCleared L rank)`
from the head run, all five clauses. Toward `hval`: the local `T.clear` `DL:129` is the whole A5.5
fill on the thread's own buffer (`genK22_localClear_contract`, `genK22_localClear_ok`,
`genK22_localClear_cells`), and `DL:128–129` run from every frame with every `is_in_rank` cell 0
afterwards (`genK22_tokA2_ok`).

**Round 23 (§35): `hval` discharged.** `K22TokExtra` carries what `DL:131` reads beyond
`K22BodyInv` (the `topk_idx` input with its cells outside `W`, `experts_per_rank`, the rank head's
`expert_begin[0]`/`expert_end[0]`, and the named candidate premise `topK < 2^31`);
`K22LoopInvT`/`K22BodyInvT` add it to the token loop's invariants, inside `k22TokLoopW2`
(`k22TokLoopW` without the rank head's two scalars). `genK22_tokLoop_topk`: the token loop writes
no `topk_idx` cell (`k22TokLoopW_topk`). The `DL:131` value run (`genK22_topkBody_ok`,
`genK22_topkLoop_ok`, through `select_one`, `eval_index1`, `step_inc1_ok`, `inHit_iff`,
`rankCol_eq`) gives `genK22_tokA_inRankPos`, hence `genK22_tokA_hval`, and
`genK22_tokLoop_mustShT` is `genK22_tokLoop_mustSh` without `hval`. The rank head runs to
`K22LoopInvT` (`genK22_rankHead_post`, from `K22SegExtra`), so `genK22C_rankSeg_occSimT` is
`genK22C_rankSeg_occSimVal` with `hval` replaced by `K22SegExtra` (which adds the candidate premise
`(rank_begin + rank_count) · experts_per_rank < 2^31`) and storage distinctness, which every launch
thread has (`k22Worker_storage_inRank`, `k22Worker_storage_head`).

**Round 24 (§36): `K22SegExtra` at the segment start, and the head's memory in the run.** The
head run `DL:78–120` only adds bindings of head names (`NamesExt`, `genK22_head_namesExt`), so at
the cursor where the clear barrier's round resumes `K22SegExtra` holds
(`genK22C_segExtra_start`, `genK22C_segExtra_launch`) from the start frame's `topk_idx` input and
`experts_per_rank`, the start frame binding no body name, the resumed memory's `topk_idx` cells
equal to the start memory's (a named premise on the run), and the two candidate premises. Join
item 5: the head walk runs to `g3` (`genK22C_clearBarrier_walkRun`), and the thread's first step
from its start cursor ends in a configuration whose memory is `g3.memory`
(`genK22C_clearBarrier_segMem`). `indexCell_sc0` and `eval_sc_cell0` are the helpers of the join
`genK22C_seg_scalar_join`, which lands in the Drf module with #2915's
`genK22C_var_frame_barrier`.

**Round 25 (§37): the simulation relation and its step lemma.** `SimRelT` (generic in a
per-thread relation and an occurrence-block relation) holds between a generated configuration and
a hand configuration when the hand one is reachable, each generated thread `(c, tx / 32, tx)` is
related to the hand thread `(c, 0, tx)`, the generated history is related block by block to the
hand history's events, and neither side has a pending transfer. `sim_step_fwd` composes it:
under the per-thread obligation `LocalStep` (a step of one generated thread is matched by a run of
its hand thread alone), every generated step is matched by a hand run, because neither changes
another thread's cursor (`step_pc_frame`, `run_pc_frame`) and a delivery cannot occur;
`sim_run_fwd` follows. The K22 instance `K22SimRel` uses `CurSim` per thread (`K22ThreadSim`, at
phase and offset `k22J`) and `OccSim` per occurrence (`K22Occ`); `genK22C_simRel_init` relates
the two initial configurations, and `genK22C_clearHalf_localStep` discharges `LocalStep` at each
half of the clear barrier, where the hand thread stutters, as does `genK22C_emptySeg_localStep` at
the empty segment between the two halves (`Nested.program_segment_nil`, `Nested.program_next_nil`).

**Round 26 (§37, §38): the relation pins `seen`, the head `LocalStep`, the rank occurrence.** The
relation is history-aware: `Occ` judges each occurrence with the history before it (`HistRel`)
and `TR` sees the whole generated history (`TRFrame`: other threads' occurrences do not change it).
`K22Occ` pins `seen` to the number of events the thread issued before the occurrence (`seenOf`),
so a segment with no hand counterpart writes the clear class only before the clear barrier's
second half, and `K22ThreadSim` adds the count pin `K22Seen`: with the hand thread at its start
PC, a ready generated cursor holds `k22LowBody` at count 0 and, on a rank CTA, `k22RankRest` at
count 2, and a waiting one waits at clear-barrier half `n` at count `n < 2 · k22J`. The clear-half,
empty-segment and start lemmas are restated on it. §38: `genK22C_head_localStep` discharges
`LocalStep` at the head segment `DL:78–120` of a rank-CTA thread (the hand thread stutters, the
head is an `OccSim` of the empty block at `seen = 0`, the thread goes to `atClearBarrier` at half
0), under the head's footprint bound `hfp` (writes in `k22Extra ∪ k22Cleared`, reads in
`k22Extra`) and its cut `hnext` (`genK22C_clearBarrier_curSim_frame`). `Nested.program_segment_flat`
gives a segment without a nested site the footprint of its prefix's `stmtsFx`; on a `k22RankRest`
cursor that prefix is `rankSeg` (`genK22C_rankRest_code`, `genK22C_rankSeg_segFp`), so
`genK22C_rankSeg_k22Occ` makes the generated rank-segment occurrence a `K22Occ` of the hand rank
block `k22HandBlock` from `genK22C_rankSeg_occSimT`, after any history.

**Not covered:** the `topk_idx` cells kept along the run from the start configuration to the rank
segment start (the premise `hcells` of `genK22C_segExtra_start`); the
frame's binding of the factory constants other than through the candidate premise
`K22FrameCaptures` (until P9); and the frame at the segment
start (`K22SegInv`, the read premise `RegionsIn k22SegReadNames (k22Extra L rank)`,
`k22RankSegFrame`, the offset-0 bases and dense axes of `genK22_dl142_k22φ`/`genK22_dl143_k22φ`);
the reductions after the DL-85 barriers; `LocalStep` at the segments beyond round 26 (the head's
footprint bound `hfp`; the hand run of `k22HandBlock` as a `Run` of `k22Launch` for the rank
segment; the expert segment's occurrence, whose `DL:89` writes are part of the generated segment
but not of `genK22_expertSeg_occSim`'s footprint) and at the DL-85 barriers (so `sim_run_fwd`
holds only under that premise); the counts at a start state other than 0 and 2 (the
empty-segment and clear-half lemmas take the count as `hseen`); the DRF
transfer; the proofs of `GenK22Correct` and of the candidate; `SoundLaunch`, of which
`Nested.threadLaunchAt_footprints` gives only the `footprints` field, at thread-scoped cursors
(DL-135 (1)). -/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (K22BarrierCfg LayoutParams K22PC k22StartPC DL85CompilerBarrier)
open VeriTile.Bench.TileScaleDeepEPV1.DL85Insertion
  (insertedBody quotedBody barrier isExpertRead isRankRead beforeList)

/-! ## 1. The generated body and launch -/

/-- The statements of `with T.Kernel(...) as bx:` in a `prim_func` body. -/
def kernelStmts : List Statement → List Statement
  | [.kernel _ _ b] => b
  | _ => []

/-- UNSIGNED. The quoted K22 program with the DL-85 insertion for `cfg` (F12). -/
def genProgram (cfg : K22BarrierCfg) : Program :=
  DL85Insertion.dl85Insert cfg VeriTile.Bench.References.GetDispatchLayout.program

/-- A scalar declaration `n = T.alloc_var("int32")`, the only scalar form in `DL:78–154`. -/
def scalarDecl? : Statement → Option Name
  | .assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")]) => some n
  | _ => none

/-- One leaf statement as `Program.threadBody` rewrites it in scope `σ`: a store to a scalar `n`
becomes a store to `n[0]`, and every scalar read becomes `n[0]` (the success case of the
lowering's leaf rule, whose checks the lowering has passed on this program). -/
def lowerLeaf (σ : Bindings) : Statement → Statement
  | .assign (.variable n) v =>
    if (σ.lookup n).isSome then Params.statement σ (.assign (.index n [.atIndex (.integer 0)]) v)
    else Params.statement σ (.assign (.variable n) v)
  | .update (.variable n) op v =>
    if (σ.lookup n).isSome then Params.statement σ (.update (.index n [.atIndex (.integer 0)]) op v)
    else Params.statement σ (.update (.variable n) op v)
  | s => Params.statement σ s

mutual
/-- UNSIGNED. The statement rewrite of the scalar lowering, on a body that the lowering admits:
a declaration stays (its record allocates the cell), and a scalar declared in an arm or loop
body is in scope only there. Structural, so the kernel evaluates it; `Program.threadBody` uses
well-founded recursion, which the kernel does not reduce. -/
def lowerStmt (σ : Bindings) : Statement → Statement
  | .loop bs it args body => .loop bs it (Params.arguments σ args) (lowerList σ body)
  | .branch c yes no => .branch (Params.value σ c) (lowerList σ yes) (lowerList σ no)
  | s => lowerLeaf σ s

def lowerList (σ : Bindings) : List Statement → List Statement
  | [] => []
  | s :: ss =>
    match scalarDecl? s with
    | some n => s :: lowerList ((n, .index n [.atIndex (.integer 0)]) :: σ) ss
    | none => lowerStmt σ s :: lowerList σ ss
end

/-- UNSIGNED. The lowered launch statements of `genProgram cfg`. -/
def genCode (cfg : K22BarrierCfg) : List Statement := lowerList [] (kernelStmts (insertedBody cfg))

/-- UNSIGNED. The thread lowering `Program.threadBody` (#2657, F14–F18) of `genProgram cfg`; the
fallback is never taken (the `#guard`s below). -/
def genLowered (cfg : K22BarrierCfg) : Scale.ThreadBody :=
  match (genProgram cfg).threadBody with
  | .ok b => b
  | .error _ => ⟨[], []⟩

/- With F17 and F18, `Program.threadBody` admits the program in all four configurations, and its
code is `genCode cfg`. Checked by evaluation, not proved: `Program.threadBody` runs the
lowering's well-founded `lower` and `firstStores`, which the kernel does not reduce. -/
#guard [({} : K22BarrierCfg), { expertBarrier := Bool.false }, { rankBarrier := Bool.false },
    { expertBarrier := Bool.false, rankBarrier := Bool.false }].all fun cfg =>
  match (genProgram cfg).threadBody with
  | .ok b => b.code == genCode cfg && b == genLowered cfg && b.allocs.length == 15
  | .error _ => Bool.false

/-- UNSIGNED. The body of the per-thread launch for configuration `cfg`: the block thread count,
then the lowered code `genCode cfg`, which is the `Program.threadBody` code of `genProgram cfg`
(checked above). Every participating thread's `ScaleArgs.allocs` is `(genLowered cfg).allocs`
(`LoweredThreads`). -/
def genBody (cfg : K22BarrierCfg) : List Statement :=
  SyncCut.declareThreads 256 :: genCode cfg

/-- UNSIGNED. The launch threads carry the allocation records of the lowering. -/
def LoweredThreads (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) : Prop :=
  ∀ a args, threads a = some args → args.allocs = (genLowered cfg).allocs

/-- UNSIGNED. The stated partition of the two shared clears `DL:89` and `DL:120` (DL-130): the
threads `[0, 256)` of the CTA and vector width 4. The body has no other shared or global fill,
clear or copy; the local clear `DL:129` stays whole. -/
def k22Plan : Ops.FillPlan := fun _ => (0, 256, 4)

/-- The scalar cells of the lowering's records (`Nested.Cells.scalarCells`, the `T.alloc_var`
records in record order; `expert_idx` and `sum` are declared twice and have two records each). -/
def k22Cells : List Name :=
  [`expert_begin_idx, `expert_end_idx, `expert_idx, `sum, `sm_begin, `rank_begin_idx, `rank_end_idx,
    `expert_begin, `expert_end, `expert_idx, `rank_idx, `sum]

/-- The 15 allocation records of the lowering, the same in all four configurations. -/
def k22Allocs : List Allocation :=
  let v : AllocForm := .var (.string "int32") none
  [⟨`tokens_per_expert_per_thread,
      .shared (.list [.ident `threads, .ident `experts_per_sm]) (.string "int32")⟩,
    ⟨`expert_begin_idx, v⟩, ⟨`expert_end_idx, v⟩, ⟨`expert_idx, v⟩, ⟨`sum, v⟩, ⟨`sm_begin, v⟩,
    ⟨`rank_begin_idx, v⟩, ⟨`rank_end_idx, v⟩,
    ⟨`tokens_per_rank_per_thread,
      .shared (.list [.ident `threads, .ident `ranks_per_sm]) (.string "int32")⟩,
    ⟨`expert_begin, v⟩, ⟨`expert_end, v⟩,
    ⟨`is_in_rank, .local (.list [.ident `ranks_per_sm]) (.string "int32")⟩,
    ⟨`expert_idx, v⟩, ⟨`rank_idx, v⟩, ⟨`sum, v⟩]

/-- UNSIGNED. The lowering's records are `k22Allocs`. An evaluation fact, checked by the `#guard`
below in all four configurations; it is a premise, not a theorem, for the reason `genCode` is
checked by `#guard`: `Program.threadBody` uses well-founded recursion, which the kernel does not
reduce. -/
def LoweredAllocs (cfg : K22BarrierCfg) : Prop := (genLowered cfg).allocs = k22Allocs

#guard [({} : K22BarrierCfg), { expertBarrier := Bool.false }, { rankBarrier := Bool.false },
    { expertBarrier := Bool.false, rankBarrier := Bool.false }].all fun cfg =>
  (genLowered cfg).allocs == k22Allocs

/-- The scalar cells of `k22Allocs` are `k22Cells`. -/
theorem k22Allocs_cells : Nested.Cells.scalarCells k22Allocs = k22Cells := rfl

/-- UNSIGNED. The generated K22 launch (round 6, decision 8040724698 on #2597): F20's
`Nested.threadLaunchAtCells`, which is F15's `Nested.threadLaunchAt` (the nested-site walk of F7a
with the per-thread library of F10b) with the cell-aware DL-120 check (DL-165), on `genBody cfg`
with the lowering's records `(genLowered cfg).allocs` and no signal words (`DL:78–154` declares
none). -/
noncomputable def genLaunch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAtCells k22Plan env σ threads (genLowered cfg).allocs (genBody cfg) []

/-- Each participating thread runs the nested-site program with the per-thread library. -/
theorem genLaunch_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {cfg : K22BarrierCfg} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (genLaunch env σ threads cfg).program a.threadAgent =
      Unroll.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) := by
  rw [genLaunch, Nested.threadLaunchAtCells_program]
  exact Nested.threadLaunchAt_program h

theorem ok_of_toBool {b : Except String Unit} (h : b.toBool = Bool.true) : b = .ok () := by
  cases b with
  | ok u => cases u; rfl
  | error e => exact absurd h (by simp [Except.toBool])

/-- **Round 6, the DL-120 check passes (F20).** In every configuration the lowered body passes the
cell-aware check on `k22Cells`: the guards `DL:95` and `DL:118` read the cells
`expert_begin_idx[0]`, `expert_end_idx[0]`, `rank_begin_idx[0]` and `rank_end_idx[0]`, whose
stores (`DL:90–93`, `DL:111–116`) are CTA-uniform, so the inserted barriers under them are uniform
sites. (Replaces round 5's `genBody_uniform_refused`; F15's `Nested.uniformCheck` still refuses
the body with a barrier, which is why the launch moved.) -/
theorem genBody_uniformCells (cfg : K22BarrierCfg) :
    Nested.Cells.uniformCheck k22Cells (genBody cfg) = .ok () := by
  apply ok_of_toBool
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> decide +kernel

/-- **The generated launch starts every participant** (replaces round 5's `genLaunch_refused`):
under `LoweredAllocs cfg`, a participating thread starts at its `ScaleArgs.initialCursor` of
`genBody cfg`, in every configuration. -/
theorem genLaunch_start (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (hc : LoweredAllocs cfg)
    {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (genLaunch env σ threads cfg).start a.threadAgent =
      some (a.initialCursor σ (genBody cfg) [] none) := by
  rw [genLaunch, Nested.threadLaunchAtCells_start (by rw [hc, k22Allocs_cells]; exact genBody_uniformCells cfg)]
  exact Scale.threadLaunch_start (env := env) h

/-! ## 2. Sites -/

mutual
/-- A site that the F7a walk refuses: hidden in a loop, a role or a `while`, rather than
under a branch (mirrors `Nested.walkS` and `Nested.plain`). -/
def hidesInLoop (sig : List Name) : Statement → Bool
  | .branch c y n =>
    if Cursor.site sig (.branch c y n) then Bool.false else hidesInLoopL sig y || hidesInLoopL sig n
  | s => !Cursor.site sig s && Macro.anyNested (Cursor.site sig) s

def hidesInLoopL (sig : List Name) : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hidesInLoop sig s || hidesInLoopL sig ss
end

/-- The body has a site exactly when some barrier is inserted. -/
theorem genBody_sites (cfg : K22BarrierCfg) :
    Macro.anyNestedList (Cursor.site []) (genBody cfg) = (cfg.expertBarrier || cfg.rankBarrier) := by
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> decide +kernel

theorem genBody_noLoopSite (cfg : K22BarrierCfg) : hidesInLoopL [] (genBody cfg) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> decide +kernel

/-! ## 3. The two spliced branches -/

/-- `DL:95` and `DL:118` in the generated body. -/
def dl95 (cfg : K22BarrierCfg) : Statement := (genBody cfg)[8]?.getD .breakLoop
def dl118 (cfg : K22BarrierCfg) : Statement := (genBody cfg)[15]?.getD .breakLoop

def armOf : Statement → List Statement
  | .branch _ y _ => y
  | _ => []

/-- A lowered scalar: `Program.threadBody` reads and writes scalar `n` as the cell `n[0]`. -/
def sc (n : Name) : Value := .index n [.atIndex (.integer 0)]

/-- The guards of `DL:95` and `DL:118` after the lowering (each scalar `n` read as `n[0]`). -/
def expertGuard : Value := .binary .lt (sc `expert_begin_idx) (sc `expert_end_idx)
def rankGuard : Value :=
  .binary .and (.binary .ge (sc `rank_begin_idx) (.integer 0))
    (.binary .lt (sc `rank_begin_idx) (sc `rank_end_idx))

/-- The lowered reader guard `b[0] + tx < e[0]` (`DL:103`, `DL:147`). The F12 recognizers
`isExpertRead`/`isRankRead` match the unlowered `b + tx < e`, so they select nothing in the
lowered body. -/
def isLoweredReaderGuard (b e : Lean.Name) : Value → Bool
  | .binary .lt (.binary .add (.index b' [.atIndex (.integer 0)]) (.ident t))
      (.index e' [.atIndex (.integer 0)]) => b' == b && t == `tx && e' == e
  | _ => Bool.false

def isLoweredExpertRead : Value → Bool := isLoweredReaderGuard `expert_begin_idx `expert_end_idx
def isLoweredRankRead : Value → Bool := isLoweredReaderGuard `rank_begin_idx `rank_end_idx

/-- `DL:95` is the expert guard with no else arm. With the expert barrier inserted, its arm
holds the barrier directly before the `DL:103` reader guard, and the branch is no site itself. -/
theorem dl95_arm (cfg : K22BarrierCfg) (h : cfg.expertBarrier = Bool.true) :
    dl95 cfg = .branch expertGuard (armOf (dl95 cfg)) [] ∧
      beforeList isLoweredExpertRead (armOf (dl95 cfg)) = Bool.true ∧
      Cursor.site [] (dl95 cfg) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  cases e
  · exact absurd h Bool.false_ne_true
  cases r <;> exact ⟨rfl, by decide +kernel, by decide +kernel⟩

theorem dl118_arm (cfg : K22BarrierCfg) (h : cfg.rankBarrier = Bool.true) :
    dl118 cfg = .branch rankGuard (armOf (dl118 cfg)) [] ∧
      beforeList isLoweredRankRead (armOf (dl118 cfg)) = Bool.true ∧
      Cursor.site [] (dl118 cfg) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd h Bool.false_ne_true
  cases e <;> exact ⟨rfl, by decide +kernel, by decide +kernel⟩

/-- **F7a on F12, `DL:95`.** In every frame, the walk of the generated `DL:95` evaluates the
expert guard and continues with the selected arm, then the statements after the branch. -/
theorem genK22_dl95_splice (cfg : K22BarrierCfg) (h : cfg.expertBarrier = Bool.true) (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (after : List Statement)
    (K : Walk) (f : Expr.Frame) :
    (Nested.walkS ctx [] chk (dl95 cfg) after K).run f = (do
      let .boolean b ← Expr.eval f expertGuard | throw "expected a boolean condition"
      (Nested.walkL ctx [] chk (if b then armOf (dl95 cfg) else []) after K).run f) := by
  obtain ⟨hd, -, hs⟩ := dl95_arm cfg h
  rw [hd] at hs ⊢
  obtain ⟨e, r⟩ := cfg
  cases e
  · exact absurd h Bool.false_ne_true
  cases r <;> exact Nested.walkS_branch ctx [] chk hs (by decide +kernel) f

/-- **F7a on F12, `DL:118`.** -/
theorem genK22_dl118_splice (cfg : K22BarrierCfg) (h : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (after : List Statement)
    (K : Walk) (f : Expr.Frame) :
    (Nested.walkS ctx [] chk (dl118 cfg) after K).run f = (do
      let .boolean b ← Expr.eval f rankGuard | throw "expected a boolean condition"
      (Nested.walkL ctx [] chk (if b then armOf (dl118 cfg) else []) after K).run f) := by
  obtain ⟨hd, -, hs⟩ := dl118_arm cfg h
  rw [hd] at hs ⊢
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd h Bool.false_ne_true
  cases e <;> exact Nested.walkS_branch ctx [] chk hs (by decide +kernel) f

/-! ## 4. The barrier events -/

/-- The F5 cut at a thread's first barrier (phases 0 and 1) emits the arrival and the return
of the hand model's DL-85 lowering at `threads = 256`. -/
theorem genK22_barrier_events (c : Cta) (g tx : Nat) :
    (Primitive.TileLangSync.blockBarrier
      { issuer := .thread c 0 tx, barrier := ⟨.barrier c, "dl85_shared_sync", 0⟩, epoch := 1,
        named := [], threads := 256, warps := (256 + 31) / 32 } =
      some (.barrier (SyncCut.half c 256 0) (SyncCut.half c 256 1) Bool.false)) ∧
    SyncCut.blockEvent (.thread c g tx) 256 0 = .ok (SyncCut.half c 256 0) ∧
    SyncCut.blockEvent (.thread c g tx) 256 1 = .ok (SyncCut.half c 256 1) := by
  refine ⟨?_, SyncCut.blockEvent_eq 0 (by decide), SyncCut.blockEvent_eq 1 (by decide)⟩
  rw [Layout.k22_dl85_barrier_lower c tx 256 (by decide)]
  rfl

/-- **One barrier per CTA**, on the source arithmetic of `DL:90–93` and `DL:111–116` over the
integers (`T.ceildiv(n, d) = (n + d - 1) // d`, int32 range not modelled): no CTA passes both the
expert guard `DL:95` and the rank guard `DL:118`. So every thread issues at most one barrier, at
phases 0 and 1 (`genK22_barrier_events`), and the return threshold is `1 * 256`, as in the hand
model, although both barriers use the one block phase object. -/
theorem genK22_one_barrier_per_cta (bx numExperts : Int) (hE : 0 ≤ numExperts)
    (hexp : bx * 4 < min (bx * 4 + 4) numExperts) :
    ¬ (0 ≤ (bx - (numExperts + 4 - 1) / 4) * 8) := by
  omega

/-! ## 5. `T.clear` (`DL:89`, `DL:120`) -/

/-- **Expert buffer.** With width 4, thread `a` clears exactly row `a` of `[256, 4]`. -/
theorem genK22_expertClear_ownRow (a b : Nat) (hb : b < 4) :
    Ops.fillOwner 4 256 (Ops.flatIndex [256, 4] [a, b]) = a % 256 := by
  rw [Ops.fillOwner, Ops.flatIndex_two]
  congr 1
  omega

/-- **Rank buffer.** For every width `v ≤ 4`, the thread that clears cell `[1, 0]` of
`[256, 8]` is not thread 1, which increments that cell at `DL:143`. -/
theorem genK22_rankClear_crossRow (v : Nat) (hv : 0 < v) (hv4 : v ≤ 4) :
    Ops.fillOwner v 256 (Ops.flatIndex [256, 8] [1, 0]) ≠ 1 := by
  rw [Ops.fillOwner, Ops.flatIndex_two]
  have : v = 1 ∨ v = 2 ∨ v = 3 ∨ v = 4 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> decide

/-- `DL:89`, `T.clear(tokens_per_expert_per_thread)`. -/
def dl89 : Statement := (genBody {})[3]?.getD .breakLoop

theorem dl89_eq : dl89 = .invoke `T.clear [.pos (.ident `tokens_per_expert_per_thread)] := rfl

/-- **Stop 1, cleared by F15.** In `genLaunch` the walk runs `DL:89` in the segment with the
per-thread library. -/
theorem genK22_clear_threadLibraryAt (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (after : List Statement) (K : Walk) :
    Nested.plain ctx [] chk dl89 after K
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
      .seq (stmtFx ctx dl89 (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) K := by
  unfold Nested.plain
  rw [if_neg (by decide +kernel), if_neg (by decide +kernel)]

/-- The per-thread library builds `T.clear` with the F10 builder on `k22Plan`. -/
theorem genK22_clear_builder (ctx : Worker) :
    Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan `T.clear =
      some (Ops.threadClearBuilder k22Plan) := rfl

/-- On a shared buffer, the clear contract is the thread's share of `[0, 256)` at width 4, the
partition of `genK22_expertClear_ownRow` and `genK22_rankClear_crossRow`. -/
theorem genK22_clear_share (a : Agent) (buffer : Expr.Region) (v : VeriTile.Triton.MemCell)
    {c : Cta} (h : buffer.base.space = .shared c) :
    Ops.threadFillFor k22Plan a buffer v = .ok (Ops.threadFillContract a buffer v 0 256 4) := by
  simp only [Ops.threadFillFor, h, k22Plan]

/-! ## 6. The factory -/

/-- **Stop 2.** The quoted reference is a kernel factory, which `ScaleArgs` does not
specialize. -/
theorem genK22_factory_refused :
    (match ScaleArgs.ofSpecializedKernel VeriTile.Bench.References.GetDispatchLayout.program 0 1 [0]
        [0, 0, 0] (fun _ => Bool.false) (support := Ops.supportConservative) with
      | .error e => e
      | .ok _ => "") = "specialize the kernel factory first" := by
  decide +kernel

/-! ## 7. Blocker (2): the rank-buffer clear `DL:120` against the increment `DL:143` -/

/-- `DL:120`, `T.clear(tokens_per_rank_per_thread)`. -/
def dl120Stmt : Statement := .invoke `T.clear [.pos (.ident `tokens_per_rank_per_thread)]

/-- `DL:143`, `tokens_per_rank_per_thread[tx, j - rank_begin_idx] += 1`. -/
def isRankRowUpdate : Statement → Bool
  | .update (.index `tokens_per_rank_per_thread _) _ _ => Bool.true
  | _ => Bool.false

/-- **Why the DL-85 barrier cannot order `DL:120` before `DL:143`.** With the rank barrier
inserted, the `DL:118` arm holds the clear at index 1, the `DL:127` loop with the increment
`DL:143` at index 6 and the barrier at index 7, and its first seven statements neither are nor
hide a site. The walk therefore runs the clear share and the increments of a thread in one
segment, before the thread's only cut: the barrier comes after both and orders neither against
the other thread's. With `genK22_rankClear_crossRow`, another thread's share clears cell
`[1, 0]` in a segment concurrent with the segment in which thread 1 increments it. -/
theorem genK22_rankClear_beforeBarrier (cfg : K22BarrierCfg) (h : cfg.rankBarrier = Bool.true) :
    (armOf (dl118 cfg))[1]? = some dl120Stmt ∧
      ((armOf (dl118 cfg))[6]?.map (Macro.anyNested isRankRowUpdate)) = some Bool.true ∧
      (armOf (dl118 cfg))[7]? = some barrier ∧
      Macro.anyNestedList (Cursor.site []) ((armOf (dl118 cfg)).take 7) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd h Bool.false_ne_true
  cases e <;> exact ⟨rfl, by decide +kernel, rfl, by decide +kernel⟩

/-! ## 8. The fallback: the named premise `rankClearBarrier`

The cross-row share (`genK22_rankClear_crossRow`) and the position of the DL-85 barrier
(`genK22_rankClear_beforeBarrier`) leave only the barrier disjunct of the hand model's
`DL85ClearOrdering` for the rank buffer. It is a named premise, as the DL-85 insertion is: a CTA
barrier directly after `DL:120`, inserted when `clearCfg.rankClearBarrier`. Nothing here proves
that TileLang inserts it (DL-85). The expert buffer needs no premise: its share is the thread's
own row (`genK22_expertClear_ownRow`).

Owner list 80 item 4: every K22 result under this premise is about **the barrier-inserted
version** of the kernel, the quoted program with the DL-85 barriers and this clear barrier, not
about the program as quoted. -/

/-- UNSIGNED named premise (tier B; owner list 80 item 4 keeps it named): TileLang lowering
inserts a CTA barrier between the rank clear `DL:120` and the increment `DL:143`. Results under it
are about the barrier-inserted version of K22.

Evidence (evidence note 8041011070 on #2597; not a confirmation): the CUDA that TileScale
`9ba8a605` generates for K22 at geometry `e8_r2_k2` (`gpu-results` `3c42cd52`,
`results/deepep-v1-intranode-001/intranode/identity/stderr.log`, lines 69–158; byte-identical as
the fixture `k22-e8-r2-k2-3c42cd52.cu` of #2885) has a `__syncthreads()` at the top level of the
`if` block that holds both statements, between the `DL:120` clear and the `DL:143` increment. It
follows the two scalar stores `expert_begin`, `expert_end` (`DL:122–125`), which write
thread-local cells only; this premise places it directly after `DL:120`. GPU batch
`deepep-k22-clear-barrier-001` (#2902, added by #2885; judgment 8046499618 on #2902, PASS) finds
the same in all five geometries (`e8_r2_k2`, `e64_r8_k8`, `e256_r16_k8`, `e24_r3_k6`,
`e32_r4_k1`): one unconditional `__syncthreads()` between `DL:120` and `DL:143`. This is evidence
for the pinned TileScale `9ba8a605` JIT and these five geometries only, not a proof that TileLang
inserts the barrier, so the premise stays named, registered the DL-85 way. In that CUDA the clear
is not an own-row clear (a
candidate observation): thread `tx` zeroes words `1024+4tx…1027+4tx` and `2048+4tx…2051+4tx`,
while its row is `1024+8tx…1031+8tx` (the width-4 share of `genK22_rankClear_crossRow` and
`genK22_rankClear_cover`), so ordering the clear before the increment rests on this barrier. -/
structure RankClearBarrier (clearCfg : Layout.K22ClearCfg) : Prop where
  inserted : clearCfg.rankClearBarrier = Bool.true

/-- `DL:120` itself. -/
def isDl120 : Statement → Bool
  | .invoke `T.clear [.pos (.ident `tokens_per_rank_per_thread)] => Bool.true
  | _ => Bool.false

/-- A barrier after each `DL:120` clear in the arms of a top-level branch (`DL:120` sits in the
`DL:118` arm). -/
def afterClear : Statement → Statement
  | .branch c yes no =>
    .branch c (yes.flatMap fun s => if isDl120 s then [s, barrier] else [s])
      (no.flatMap fun s => if isDl120 s then [s, barrier] else [s])
  | s => s

/-- UNSIGNED. The generated body under both premises: the F12 body with the clear barrier when
`clearCfg.rankClearBarrier`. -/
def genBodyC (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : List Statement :=
  if clearCfg.rankClearBarrier then (genBody cfg).map afterClear else genBody cfg

/-- UNSIGNED. The generated launch on `genBodyC` (round 6: F20's `Nested.threadLaunchAtCells`,
with the lowering's records; the clear barrier allocates nothing). -/
noncomputable def genLaunchC (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAtCells k22Plan env σ threads (genLowered cfg).allocs (genBodyC cfg clearCfg) []

/-- The body with the clear barrier passes the cell-aware DL-120 check: the clear barrier sits in
the `DL:118` arm, under the uniform rank guard. -/
theorem genBodyC_uniformCells (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    Nested.Cells.uniformCheck k22Cells (genBodyC cfg clearCfg) = .ok () := by
  unfold genBodyC
  split
  · apply ok_of_toBool
    obtain ⟨e, r⟩ := cfg
    cases e <;> cases r <;> decide +kernel
  · exact genBody_uniformCells cfg

/-- **`genLaunchC` starts every participant** at its `ScaleArgs.initialCursor` of `genBodyC`. -/
theorem genLaunchC_start (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (hc : LoweredAllocs cfg) {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (genLaunchC env σ threads cfg clearCfg).start a.threadAgent =
      some (a.initialCursor σ (genBodyC cfg clearCfg) [] none) := by
  rw [genLaunchC,
    Nested.threadLaunchAtCells_start (by rw [hc, k22Allocs_cells]; exact genBodyC_uniformCells cfg clearCfg)]
  exact Scale.threadLaunch_start (env := env) h

/-- Each participating thread of `genLaunchC` runs the nested-site program with the per-thread
library. -/
theorem genLaunchC_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (genLaunchC env σ threads cfg clearCfg).program a.threadAgent =
      Unroll.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) := by
  rw [genLaunchC, Nested.threadLaunchAtCells_program]
  exact Nested.threadLaunchAt_program h

/-- UNSIGNED helper (round 27, after #2946). The bridge to `Nested.program`: at a cursor with no
loop hiding a site, or whose local prefix hides no site, a launch thread has the segment and the
next event of `Nested.program` with its per-thread library. -/
theorem genLaunchC_program_nested {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg}
    {a : ScaleArgs} (h : threads a.threadAgent = some a) {p : Cursor}
    (hp : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    ((genLaunchC env σ threads cfg clearCfg).program a.threadAgent).segment (.ok p) =
        (Nested.program a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
          (.ok p) ∧
      ∀ τ, ((genLaunchC env σ threads cfg clearCfg).program a.threadAgent).next (.ok p) τ =
        (Nested.program a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) τ := by
  rw [genLaunchC, Nested.threadLaunchAtCells_program]
  exact Nested.threadLaunchAt_program_nested h hp

theorem genBodyC_of_not (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : clearCfg.rankClearBarrier = Bool.false) : genBodyC cfg clearCfg = genBody cfg := by
  simp [genBodyC, h]

/-- `DL:118` in `genBodyC`. -/
def dl118C (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : Statement :=
  (genBodyC cfg clearCfg)[15]?.getD .breakLoop

/-- With the premise, the lowered body passes the cell-aware uniformity check (round 6) and hides
no site in a loop, and the `DL:118` arm puts a barrier (index 2) between the clear
(index 1) and the increment
(index 7): the clear share and the increments are in different segments of every thread. -/
theorem genBodyC_rankArm (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) :
    Nested.Cells.uniformCheck k22Cells (genBodyC cfg clearCfg) = .ok () ∧
      hidesInLoopL [] (genBodyC cfg clearCfg) = Bool.false ∧
      dl118C cfg clearCfg = .branch rankGuard (armOf (dl118C cfg clearCfg)) [] ∧
      (armOf (dl118C cfg clearCfg))[1]? = some dl120Stmt ∧
      (armOf (dl118C cfg clearCfg))[2]? = some barrier ∧
      Cursor.site [] barrier = Bool.true ∧
      ((armOf (dl118C cfg clearCfg))[7]?.map (Macro.anyNested isRankRowUpdate)) = some Bool.true := by
  have hc := h.inserted
  simp only [genBodyC, dl118C, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;>
    exact ⟨ok_of_toBool (by decide +kernel), by decide +kernel, rfl, rfl, rfl, by decide +kernel,
      by decide +kernel⟩

/-- **The counter offset (plan §4 row 6).** With the clear barrier, the DL-85 rank barrier is a
rank-CTA thread's second barrier: the F5 cut emits it at phases 2 and 3, on the one block phase
object, with return threshold `2 * 256`; the hand model's rank barrier waits for `1 * 256` on its
own phase `1`. -/
theorem genK22C_rank_barrier_events (c : Cta) (g tx : Nat) :
    SyncCut.blockEvent (.thread c g tx) 256 2 =
        .ok (.bump ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩) ∧
      SyncCut.blockEvent (.thread c g tx) 256 3 =
        .ok (.wait (SyncCut.phaseObject c 256) .ge (2 * 256) (.atomic .cta .acquire)) := by
  rw [SyncCut.blockEvent_eq 2 (by decide), SyncCut.blockEvent_eq 3 (by decide)]
  exact ⟨rfl, rfl⟩

/-! ## 9. The step-to-run simulation onto `k22Launch L rank {}`: statements (plan §6)

Not proved here. `simAgent` is the actor map of plan §2, `EventSim` the barrier-event map of
plan §4 row 6, `OccSim` the segment ↔ event-block correspondence and `CurSim` the cursor
correspondence at segment boundaries (plan §4 row 8). `φ` maps hand addresses to generated
ones (`Nat.pair` to row-major, plan §4 rows 1–4); `extra` holds the generated accesses with no
hand counterpart (thread-private names, the rank-CTA expert scratch, the read-only `topk_idx`). -/

/-- The hand agent of a generated thread: the warp field is renamed to 0. -/
def simAgent : Agent → Agent
  | .thread c _ tx => .thread c 0 tx
  | a => a

/-- One-to-one on generated threads, whose warp field is `tx / 32`. -/
theorem simAgent_inj {c c' : Cta} {t t' : Nat}
    (h : simAgent (.thread c (t / 32) t) = simAgent (.thread c' (t' / 32) t')) :
    c = c' ∧ t = t' := by
  simpa [simAgent] using h

/-- The hand barrier event on hand phase `j` and the generated event of phase `k` on CTA `c`,
where `off` barriers of the thread precede it. -/
def EventSim (c : Cta) (j off : Nat) (hand gen : Event) : Prop :=
  ∃ k, k / 2 = off ∧ gen = SyncCut.half c 256 k ∧
    hand = if k % 2 = 0 then .bump ⟨.phase c j, .add, 1, .atomic .cta .release⟩
      else .wait (.phase c j) .ge (1 * 256) (.atomic .cta .acquire)

/-- Step-to-run occurrence correspondence. A generated segment stands for the block `ys` of
hand occurrences of its thread: every hand store address is written by the segment under `φ`,
every hand load address is read under `φ`, and every other generated access is in `extra`. A
generated barrier event stands for one hand barrier event, or for none when it is a clear
barrier (`k / 2 < off`).

Revised in the second K22 round (unsigned helper statement, accepted by the review on #2833 with
follow-ups, which the third round adopts). `seen` is the number of barrier events the thread
issued before the occurrence. Three relaxations against the lockstep form:
1. a generated read may also be the image of a hand **store** of the block, since the increments
   `DL:101`/`DL:143` read the cell they write and the hand model has one store per cell
   (idealization (a));
2. a segment with no hand counterpart (`ys = []`) **before the clear barrier** (`seen < 2 * off`)
   may write the clear class `cleared` (pinned to `k22RankCleared`, §14, for the rank segment and,
   since round 22, to `k22ExpCleared`, §34, for the expert segment; `k22Cleared` joins them): the
   rank clear `DL:120` and the expert clear `DL:89`, which the clear barrier orders and no hand
   event mirrors;
3. a hand store of the block may have its image in `cleared` instead of the write set, **provided
   the hand store stores 0** (an obligation here, not prose). `DL:143` runs only under the
   `DL:141` guard (`genK22C_dl140_shape`), so a thread none of whose tokens selects column `col`
   never writes `[tx, col]` in the rank segment, while the hand thread stores the count 0 there
   (`rankShStore`). The generated cell then holds the 0 of the `DL:120` share of thread
   `(2 * tx + col / 4) % 256` (`genK22_rankClear_cover`), possibly the thread itself. The expert
   segment is symmetric (round 22): `DL:101` runs only when a slot selects the expert, and the
   cell otherwise keeps the thread's own `DL:89` zero. -/
def OccSim (φ : Addr → Addr) (extra cleared : Set Addr) (c : Cta) (j off seen : Nat) :
    Occurrence → List Occurrence → Prop
  | .segment a R W, ys =>
      (∀ y ∈ ys, ∃ e, y = .issued (simAgent a) e ∧ e.actor = simAgent a) ∧
      (∀ q, (∃ y ∈ ys, y.access q .store .plain) → φ q ∈ W ∨
        (φ q ∈ cleared ∧ ∀ e, .issued (simAgent a) e ∈ ys → e.event = .access .store q .plain →
          e.data = .store (.of .nat 0))) ∧
      (∀ q, (∃ y ∈ ys, y.access q .load .plain) → φ q ∈ R) ∧
      (∀ p ∈ W, p ∈ extra ∨ (ys = [] ∧ seen < 2 * off ∧ p ∈ cleared) ∨
        ∃ q, p = φ q ∧ ∃ y ∈ ys, y.access q .store .plain) ∧
      (∀ p ∈ R, p ∈ extra ∨
        ∃ q, p = φ q ∧ ∃ y ∈ ys, y.access q .load .plain ∨ y.access q .store .plain)
  | .issued a e, ys =>
      (ys = [] ∧ ∃ k, k / 2 < off ∧ e.event = SyncCut.half c 256 k) ∨
      ∃ e', ys = [.issued (simAgent a) e'] ∧ e'.actor = simAgent a ∧ EventSim c j off e'.event e.event
  | _, _ => False

/-- The hand PC of thread `(bx, tx)` once its block barrier has returned. -/
def afterWaitPC (L : LayoutParams) (bx tx : Nat) : K22PC :=
  if bx < L.smBegin then (if tx < L.expertCount bx then .expRedLoad 0 0 else .done)
  else (if tx < L.rankCount bx then .rankRedLoad 0 0 else .done)

/-- UNSIGNED helper (round 31, coordinator decision tier A). The hand thread `(c, 0, tx)` between
the two events of its DL-85 expert barrier: ready at `.expBarWait`, or waiting on that PC's
return event on phase `j`. -/
def K22MidHand (c : Cta) (j tx : Nat) (hc : Option (VeriTile.Dist.Cursor K22PC)) : Prop :=
  hc = some (.ready .expBarWait) ∨ ∃ e' hk, hc = some (.waiting e' [] hk) ∧
    e'.actor = .thread c 0 tx ∧ e'.event = .wait (.phase c j) .ge (1 * 256) (.atomic .cta .acquire)

/-- Cursor correspondence at segment boundaries for thread `(bx, tx)` running `body`: both at
the start; the generated thread at a clear barrier while the hand thread has not moved; both at
the same DL-85 barrier event; between the two halves of the DL-85 barrier (round 31); both past
the DL-85 barrier with no site left in the generated statements; both finished.

Round 31 (`betweenHalves`, coordinator decision tier A, unsigned): the generated thread is ready
at the cursor its barrier's arrival resumes with (empty local prefix, no pending word or terminal,
the `T.sync_threads()` call left, thread count 256), and the hand thread is at `.expBarWait`
(`K22MidHand`). The counter field `hph` ties the generated phase to the hand phase `j`: the
generated arrival and return of hand phase `j` are halves `2 · j` and `2 · j + 1`, so between them
the generated phase binding is `2 · j + 1`.

Round 32 (`afterExpBarrier`, unsigned): the generated thread is ready at the cursor the return of
its DL-85 expert barrier resumes with (no pending word or terminal, phase binding `2 · j + 2`),
and the hand thread is at `afterWaitPC`. The statements after the expert barrier still hold the
`DL:118` rank branch and its sites, so `afterBarrier` does not apply on an expert CTA. -/
inductive CurSim (L : LayoutParams) (bx tx : Nat) (body : List Statement) (c : Cta) (j off : Nat) :
    Option (VeriTile.Dist.Cursor (Except String Cursor)) → Option (VeriTile.Dist.Cursor K22PC) → Prop
  | start (p : Cursor) (hp : p.todo = body) :
      CurSim L bx tx body c j off (some (.ready (.ok p))) (some (.ready (k22StartPC L bx tx)))
  | atClearBarrier (e : Emission) (gk : List (Option VeriTile.Triton.MemCell) → Except String Cursor)
      (k : Nat) (hk : k / 2 < off) (he : e.event = SyncCut.half c 256 k) :
      CurSim L bx tx body c j off (some (.waiting e [] gk)) (some (.ready (k22StartPC L bx tx)))
  | atBarrier (e e' : Emission) (gk : List (Option VeriTile.Triton.MemCell) → Except String Cursor)
      (hk : List (Option VeriTile.Triton.MemCell) → K22PC) (ha : e'.actor = simAgent e.actor)
      (hev : EventSim c j off e'.event e.event) :
      CurSim L bx tx body c j off (some (.waiting e [] gk)) (some (.waiting e' [] hk))
  | betweenHalves (p : Cursor) (hu : Option (VeriTile.Dist.Cursor K22PC)) (hc : p.code = [])
      (hpend : p.pending = none) (hterm : p.terminal = none)
      (hrest : ∃ ss, p.rest = Cursor.syncThreads :: ss) (hn : SyncCut.threadsOf p.names = .ok 256)
      (hph : SyncCut.phaseOf p.names = .ok (2 * j + 1)) (hh : K22MidHand c j tx hu) :
      CurSim L bx tx body c j off (some (.ready (.ok p))) hu
  | afterExpBarrier (p : Cursor) (hpend : p.pending = none) (hterm : p.terminal = none)
      (hph : SyncCut.phaseOf p.names = .ok (2 * j + 2)) :
      CurSim L bx tx body c j off (some (.ready (.ok p))) (some (.ready (afterWaitPC L bx tx)))
  | afterBarrier (p : Cursor) (hp : Macro.anyNestedList (Cursor.site []) p.todo = Bool.false) :
      CurSim L bx tx body c j off (some (.ready (.ok p))) (some (.ready (afterWaitPC L bx tx)))
  | finished : CurSim L bx tx body c j off none none

/-! ## 10. `genK22_correct` and the quoted negative: statements -/

/-- The hand postcondition `K22LayoutPost` read through `φ` and the value map `ψ` (`Nat` and
`bool` to `int32` and `bool` cells, plan §4 row 3). -/
def GenK22Post (L : LayoutParams) (rank : Rank) (φ : Addr → Addr)
    (ψ : VeriTile.Triton.MemCell → VeriTile.Triton.MemCell) (σ₀ : DistState)
    (f : Config (Except String Cursor)) : Prop :=
  (∀ e : Fin L.numExperts, f.mem.cell (φ (Layout.numTokensPerExpertAddr rank e.val)) =
      ψ (.of .nat (L.specNumTokensPerExpert e))) ∧
    (∀ r : Fin L.numRanks, f.mem.cell (φ (Layout.numTokensPerRankAddr rank r.val)) =
      ψ (.of .nat (L.specNumTokensPerRank r))) ∧
    (∀ (t : Fin L.numTokens) (r : Fin L.numRanks),
      f.mem.cell (φ (Layout.isTokenInRankAddr rank t.val r.val)) =
        ψ (.of .bool (L.specIsTokenInRank t r))) ∧
    (∀ p, (∀ q, Layout.IsK22WrittenAddr L rank q → p ≠ φ q) → f.mem.cell p = σ₀.cell p ∨
      p ∈ {p | ∃ c, p.space = .shared c})

/-- UNSIGNED, stated and **not proved** (plan §6 step 3). `genK22_correct`: the judgments of
`k22_correct` on the generated launch, under `DL85CompilerBarrier cfg` and the named premise
`RankClearBarrier clearCfg`. `SoundLaunch` is left out: `Nested.threadLaunchAt_footprints`
gives the `footprints` field only at cursors whose names are scoped to the thread (DL-135 (1)),
and the other fields are not stated for this launch (`Nested.threadLaunchAtCells_footprints`
carries the same field over). Under `RankClearBarrier` this is a statement about the
barrier-inserted version of K22 (owner list 80 item 4). -/
def GenK22Correct (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (clearCfg : Layout.K22ClearCfg) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (φ : Addr → Addr)
    (ψ : VeriTile.Triton.MemCell → VeriTile.Triton.MemCell) (σ₀ : DistState) : Prop :=
  DL85CompilerBarrier cfg → RankClearBarrier clearCfg →
    let l := genLaunchC env σ threads cfg clearCfg
    DRF l σ₀ ∧ (∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f) ∧
      CanCompleteFromEveryPrefix l σ₀ ∧ Completes l σ₀ ∧
      ImplementsAll l σ₀ (GenK22Post L rank φ ψ σ₀)

/-- UNSIGNED, a **candidate** statement, not proved (#1709 vocabulary): the generated launch of
the body as quoted, with neither DL-85 barrier and no clear barrier, is not DRF. The hand-model
counterparts are `neg_k22_droppedExpertBarrier_not_drf` and `neg_k22_droppedRankBarrier_not_drf`;
the generated CUDA of one geometry has the barriers (`gpu-results` `3c42cd52`). -/
def GenK22QuotedNotDRF (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (σ₀ : DistState) : Prop :=
  ¬ DRF (genLaunch env σ threads { expertBarrier := Bool.false, rankBarrier := Bool.false }) σ₀

/-- With no insertion, `genProgram` is the quoted reference itself, so `genBody` of that
configuration is the lowering of the quoted program. (Restated in round 5: `genBody` is lowered
code, no longer `kernelStmts quotedBody`.) -/
theorem genBody_quoted :
    genProgram { expertBarrier := Bool.false, rankBarrier := Bool.false } =
      VeriTile.Bench.References.GetDispatchLayout.program :=
  DL85Insertion.dl85Insert_none _

/-! ## 11. The #2580 admission entry: a caller-side binding of the factory (`DL:1–8`)

`ScaleArgs` refuses the factory (`genK22_factory_refused`). The admission entry is a binding the
caller states: the factory arguments `num_topk`, `num_experts`, `num_ranks` and the dynamic
`num_tokens` are the hand model's, and the constants `threads`, `experts_per_sm`,
`ranks_per_sm` (`DL:2–4`) are `L`'s. It makes no claim about the factory. -/

structure FactoryBinding (L : LayoutParams) (numTopk numExperts numRanks numTokens : Nat) : Prop where
  topk : numTopk = L.topK
  experts : numExperts = L.numExperts
  ranks : numRanks = L.numRanks
  tokens : numTokens = L.numTokens
  threads : L.threads = 256
  expertsPerSM : L.expertsPerSM = 4
  ranksPerSM : L.ranksPerSM = 8

/-- Under the binding, `num_sms` of `DL:5` is the hand model's grid. -/
theorem factoryBinding_numSMs {L : LayoutParams} {nt ne nr nk : Nat}
    (h : FactoryBinding L nt ne nr nk) : (ne + 4 - 1) / 4 + (nr + 8 - 1) / 8 = L.numSMs := by
  obtain ⟨-, rfl, rfl, -, -, h4, h8⟩ := h
  simp only [Layout.LayoutParams.numSMs, Layout.LayoutParams.smBegin, Layout.LayoutParams.rankSMs, h4, h8]

/-- Under the binding, `experts_per_rank` of `DL:6` is the hand model's. -/
theorem factoryBinding_expertsPerRank {L : LayoutParams} {nt ne nr nk : Nat}
    (h : FactoryBinding L nt ne nr nk) : ne / nr = L.expertsPerRank := by
  obtain ⟨-, rfl, rfl, -, -, -, -⟩ := h
  rfl

/-- Every `L` with the source constants has the binding. -/
theorem factoryBinding_of (L : LayoutParams) (h256 : L.threads = 256) (h4 : L.expertsPerSM = 4)
    (h8 : L.ranksPerSM = 8) : FactoryBinding L L.topK L.numExperts L.numRanks L.numTokens :=
  ⟨rfl, rfl, rfl, rfl, h256, h4, h8⟩

/-! ## 12. Step 1 of the simulation: the rank segment (plan §6 step 1)

The rank-CTA segment between the clear barrier (arm index 2) and the DL-85 rank barrier (arm
index 8) is `rankSeg`, `DL:122–145`. `genK22C_rankSegment_walk` shows that the walk runs it as
one segment, `stmtsFx` of `rankSeg` with the per-thread library, and stops at the DL-85 barrier.
`genK22_tokenLoop_plan` is the symbolic run of its `T.serial(tx, num_tokens, threads)` header:
the iterations the executor visits are the hand model's `stridedTokens`, in order;
`serialPlan_unit` does the same for the unit-step headers `T.serial(num_topk)` (`DL:131`) and
`T.serial(rank_begin_idx, rank_end_idx)` (`DL:140`). `φSh` is the shared-buffer part of the
address map `φ` (plan §4 rows 1–2): `Nat.pair` to row-major, one-to-one on in-range columns. -/

/-- A statement that neither is nor hides a site is walked as one segment step. -/
theorem site_false_of_anyNested {p : Statement → Bool} {s : Statement}
    (h : Macro.anyNested p s = Bool.false) : p s = Bool.false := by
  cases s <;> simp_all [Macro.anyNested]

theorem walkS_plain (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    {s : Statement} {after : List Statement} {K : Walk}
    (h : Macro.anyNested (Cursor.site sig) s = Bool.false) :
    Nested.walkS ctx sig chk s after K lib = Walk.seq (stmtFx ctx s lib) K := by
  have hs := site_false_of_anyNested h
  cases s <;> simp_all [Nested.walkS, Nested.plain, Macro.anyNested]

/-- The walk of a site-free list is its `stmtsFx` run followed by the continuation. -/
theorem walkL_plain (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ (ss after : List Statement) (K : Walk),
      Macro.anyNestedList (Cursor.site sig) ss = Bool.false → ∀ f,
      (Nested.walkL ctx sig chk ss after K lib).run f = (stmtsFx ctx ss lib).run f >>= K.run
  | [], after, K, _, f => by
    simp only [Nested.walkL, stmtsFx, Fx.ok]
    rfl
  | s :: ss, after, K, h, f => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    rw [Nested.walkL, walkS_plain ctx sig chk lib h.1]
    simp only [Walk.seq, stmtsFx, Fx.seq]
    cases (stmtFx ctx s lib).run f with
    | error e => rfl
    | ok g => exact walkL_plain ctx sig chk lib ss after K h.2 g

theorem walkL_append (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ (A B after : List Statement) (K : Walk),
      Nested.walkL ctx sig chk (A ++ B) after K lib =
        Nested.walkL ctx sig chk A (B ++ after) (Nested.walkL ctx sig chk B after K lib) lib
  | [], B, after, K => by simp only [List.nil_append, Nested.walkL]
  | s :: A, B, after, K => by
    rw [List.cons_append, Nested.walkL, Nested.walkL, walkL_append ctx sig chk lib A B after K,
      List.append_assoc]

/-- `DL:122–145`: the statements of the `DL:118` arm between the clear barrier and the DL-85
rank barrier (`expert_begin`, `expert_end` and the `DL:127` token loop). -/
def rankSeg (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : List Statement :=
  ((armOf (dl118C cfg clearCfg)).drop 3).take 5

/-- The `DL:127` header `T.serial(tx, num_tokens, threads)`. -/
def tokenRange : LoopRange := ⟨`i, .ident `tx, .ident `num_tokens, .ident `threads⟩

/-- With both premises' barriers, the arm after the clear barrier is `rankSeg`, the DL-85 rank
barrier and the rest; `rankSeg` neither is nor hides a site, and its last statement is the
token loop. -/
theorem genK22C_rankSeg (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    (armOf (dl118C cfg clearCfg)).drop 3 =
        rankSeg cfg clearCfg ++ barrier :: (armOf (dl118C cfg clearCfg)).drop 9 ∧
      Macro.anyNestedList (Cursor.site []) (rankSeg cfg clearCfg) = Bool.false ∧
      Cursor.site [] barrier = Bool.true ∧
      ∃ body, ((rankSeg cfg clearCfg)[4]?).map Statement.loopForm =
        some (.ok ⟨.serial, [tokenRange], body⟩) := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> exact ⟨rfl, by decide +kernel, by decide +kernel, ⟨_, rfl⟩⟩

/-- **The head of `rankSeg`, lowered** (`DL:122–125`): each declaration keeps its
`T.alloc_var` call, which the allocation record of the lowering executes, and each
initialization is a store to the scalar's cell. -/
theorem genK22C_rankSeg_head (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    (rankSeg cfg clearCfg).take 4 =
      [.assign (.variable `expert_begin) (.call `T.alloc_var [.pos (.string "int32")]),
       .assign (.index `expert_begin [.atIndex (.integer 0)])
         (.binary .mul (sc `rank_begin_idx) (.ident `experts_per_rank)),
       .assign (.variable `expert_end) (.call `T.alloc_var [.pos (.string "int32")]),
       .assign (.index `expert_end [.atIndex (.integer 0)])
         (.binary .mul (sc `rank_end_idx) (.ident `experts_per_rank))] := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> rfl

/-- **Step 1, the segment.** At a rank-CTA thread's cursor after the clear barrier, the walk runs
`rankSeg` as one segment with the per-thread library and stops at the DL-85 rank barrier, which
it leaves as the first remaining statement. -/
theorem genK22C_rankSegment_walk (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (after : List Statement) (K : Walk) (f : Expr.Frame) :
    let rest := (armOf (dl118C cfg clearCfg)).drop 9 ++ after
    (Nested.walkL ctx [] chk ((armOf (dl118C cfg clearCfg)).drop 3) after K lib).run f =
      (stmtsFx ctx (rankSeg cfg clearCfg) lib).run f >>= fun g =>
        (fun _ => (g, barrier :: rest)) <$> chk (barrier :: rest) g := by
  obtain ⟨hsplit, hfree, hsite, -⟩ := genK22C_rankSeg cfg clearCfg h hr
  intro rest
  rw [hsplit, walkL_append, walkL_plain ctx [] chk lib _ _ _ hfree f]
  cases (stmtsFx ctx (rankSeg cfg clearCfg) lib).run f with
  | error e => rfl
  | ok g =>
    have hb : barrier = .invoke `T.sync_threads [] := rfl
    show (Nested.walkL ctx [] chk (barrier :: _) after K lib).run g = _
    rw [hb] at hsite ⊢
    rw [Nested.walkL]
    simp only [Nested.walkS, Nested.plain, hsite, if_true]
    rfl

/-! ### The `T.serial` headers -/

/-- `serialRangeAux` at step 256 is the arithmetic progression the executor's plan visits. -/
theorem serialRangeAux_ints (stop : Nat) :
    ∀ (n cur step : Nat) (h : 0 < step), step = 256 → stop - cur ≤ n →
      (LayoutParams.serialRangeAux cur stop step h).map (fun t => (t.val : Int)) =
        (List.range ((((stop : Int) - cur).toNat + step - 1) / step)).map
          fun k : Nat => (cur : Int) + (step : Int) * (k : Int)
  | 0, cur, step, h, hs, hn => by
    subst hs
    rw [LayoutParams.serialRangeAux, dif_neg (by omega)]
    have : (((stop : Int) - cur).toNat + 256 - 1) / 256 = 0 := by omega
    rw [this]
    rfl
  | n + 1, cur, step, h, hs, hn => by
    subst hs
    by_cases hc : cur < stop
    · rw [LayoutParams.serialRangeAux, dif_pos hc, List.map_cons,
        serialRangeAux_ints stop n (cur + 256) 256 h rfl (by omega)]
      have : (((stop : Int) - cur).toNat + 256 - 1) / 256 =
          (((stop : Int) - (cur + 256 : Nat)).toNat + 256 - 1) / 256 + 1 := by omega
      rw [this, List.range_succ_eq_map, List.map_cons, List.map_map]
      congr 1
      simp
      intro a _
      ring
    · rw [LayoutParams.serialRangeAux, dif_neg hc]
      have : (((stop : Int) - cur).toNat + 256 - 1) / 256 = 0 := by omega
      rw [this]
      rfl

/-- **The symbolic run of `DL:127`'s header.** Under the source constant `threads = 256`, when the
bound evaluator reads `tx`, `num_tokens` and `threads` as the thread index, `L.numTokens` and
256, the executor's plan for `T.serial(tx, num_tokens, threads)` binds `i` to the tokens of
`L.stridedTokens tx`, in order. `loopPlan f l` is `loopPlanWith` at the frame's bound evaluator
and fixed names. -/
theorem genK22_tokenLoop_plan (L : LayoutParams) (h256 : L.threads = 256) {tx : Nat}
    (htx : tx < 256) (ib : Value → Except String Int) (fixed : List Name)
    (hi : fixed.contains `i = Bool.false)
    (htxv : ib (.ident `tx) = .ok tx) (hN : ib (.ident `num_tokens) = .ok L.numTokens)
    (hT : ib (.ident `threads) = .ok 256) (body : List Statement) :
    loopPlanWith ib fixed ⟨.serial, [tokenRange], body⟩ =
      .ok ((L.stridedTokens tx).map fun t => [(`i, Expr.Scalar.integer t.val)]) := by
  have hl := serialRangeAux_ints L.numTokens (L.numTokens - tx) tx L.threads L.hThreads h256 le_rfl
  rw [← LayoutParams.serialRangeAux_eq_stridedTokens L (by omega)]
  have hm : (LayoutParams.serialRangeAux tx L.numTokens L.threads L.hThreads).map
      (fun t => [(`i, Expr.Scalar.integer t.val)]) =
      ((LayoutParams.serialRangeAux tx L.numTokens L.threads L.hThreads).map (fun t => (t.val : Int))).map
        (fun z => [(`i, Expr.Scalar.integer z)]) := by
    rw [List.map_map]
    rfl
  rw [hm, hl, h256, List.map_map]
  simp only [loopPlanWith, tokenRange, htxv, hN, hT, hi, List.map, List.nodup_cons,
    List.not_mem_nil, List.nodup_nil, List.all_cons, List.all_nil, bind, Except.bind, pure,
    Except.pure]
  simp
  have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
      List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
  rw [key, List.map_map]
  rfl

/-- **The unit-step headers** (`DL:131` `T.serial(num_topk)`, `DL:140`
`T.serial(rank_begin_idx, rank_end_idx)`): the plan binds `b` to `lo, lo + 1, …, hi - 1`. -/
theorem serialPlan_unit (ib : Value → Except String Int) (fixed : List Name) (b : Name)
    (start stop : Value) (lo hi : Int) (hb : fixed.contains b = Bool.false)
    (hs : ib start = .ok lo) (he : ib stop = .ok hi) (h1 : ib (.integer 1) = .ok 1)
    (body : List Statement) :
    loopPlanWith ib fixed ⟨.serial, [⟨b, start, stop, .integer 1⟩], body⟩ =
      .ok ((List.range (hi - lo).toNat).map fun k => [(b, Expr.Scalar.integer (lo + k))]) := by
  simp only [loopPlanWith, hs, he, h1, hb, List.map, List.nodup_cons, List.not_mem_nil,
    List.nodup_nil, List.all_cons, List.all_nil, bind, Except.bind, pure, Except.pure]
  simp

/-! ### The shared-buffer address map (plan §4 rows 1–2) -/

/-- The generated offset of hand cell `[tx, col]` of a `[256, w]` shared buffer: `Nat.pair` to
row-major. Other addresses are left as they are. -/
def φSh (w : Nat) (q : Addr) : Addr :=
  match q.space with
  | .shared _ => { q with offset := (Nat.unpair q.offset).1 * w + (Nat.unpair q.offset).2 }
  | _ => q

/-- `φSh` is one-to-one on the hand rank buffer at in-range columns (`col < 8`). -/
theorem φSh_rank_inj {rank : Rank} {bx tx col tx' col' : Nat} (hc : col < 8) (hc' : col' < 8)
    (h : φSh 8 (Layout.shRankAddr rank bx tx col) = φSh 8 (Layout.shRankAddr rank bx tx' col')) :
    tx = tx' ∧ col = col' := by
  simp only [φSh, Layout.shRankAddr, Nat.unpair_pair, Addr.mk.injEq] at h
  omega

/-- The image of hand cell `[tx, col]` of the rank buffer is row-major offset `tx * 8 + col`. -/
theorem φSh_rank (rank : Rank) (bx tx col : Nat) :
    φSh 8 (Layout.shRankAddr rank bx tx col) =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", tx * 8 + col⟩ := by
  simp [φSh, Layout.shRankAddr]


/-! ### The generated addresses of `DL:142–145` (plan §4 rows 2 and 4) -/

/-- A point of a dense two-axis view selects offset `a * C + b` past the base. -/
theorem select_two (r : Expr.Region) (R C a b : Nat) (hax : r.axes = Expr.denseAxes [R, C])
    (ha : a < R) (hb : b < C) :
    r.select [.point a, .point b] =
      .ok { r with base := { r.base with offset := r.base.offset + a * C + b }, axes := [] } := by
  simp [Expr.Region.select, hax, Expr.denseAxes, ha, hb, forIn, ForIn.forIn, bind, Except.bind,
    pure, Except.pure]

/-- The cell `n[x, y]` names in a frame that binds `n` to a dense `[R, C]` view. -/
theorem indexCell_two (f : Expr.Frame) (n : Name) (x y : Value) (r : Expr.Region) (R C a b : Nat)
    (hn : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [R, C])
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (ha : a < R) (hb : b < C) :
    Expr.indexCell f n [.atIndex x, .atIndex y] =
      {{ r.base with offset := r.base.offset + a * C + b }} := by
  unfold Expr.indexCell
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
  simp only [hn, Expr.subscripts, hx, hy, bind, Except.bind, pure, Except.pure]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
  simp [select_two r R C a b hax ha hb]

/-- `DL:143`, `tokens_per_rank_per_thread[tx, j - rank_begin_idx] += 1`, lowered
(`rank_begin_idx[0]`). -/
def dl143Stmt : Statement :=
  .update (.index `tokens_per_rank_per_thread
    [.atIndex (.ident `tx), .atIndex (.binary .sub (.ident `j) (sc `rank_begin_idx))])
    .add (.integer 1)

/-- `DL:142` (`b = True`) and `DL:145` (`b = False`), `is_token_in_rank[i, j] = b`. -/
def dl142Stmt (b : Bool) : Statement :=
  .assign (.index `is_token_in_rank [.atIndex (.ident `i), .atIndex (.ident `j)]) (.boolean b)

/-- Recognizers of `DL:143` and of `DL:142`/`DL:145` (`dl143Stmt`, `dl142Stmt b`). -/
def isDl143 : Statement → Bool
  | .update (.index `tokens_per_rank_per_thread
      [.atIndex (.ident `tx), .atIndex (.binary .sub (.ident `j)
        (.index `rank_begin_idx [.atIndex (.integer 0)]))])
      .add (.integer 1) => Bool.true
  | _ => Bool.false

def isDl142 (b : Bool) : Statement → Bool
  | .assign (.index `is_token_in_rank [.atIndex (.ident `i), .atIndex (.ident `j)]) (.boolean c) =>
    c == b
  | _ => Bool.false

theorem isDl143_iff (s : Statement) : isDl143 s = Bool.true ↔ s = dl143Stmt := by
  constructor
  · intro h
    unfold isDl143 at h
    split at h
    · rfl
    · exact absurd h Bool.false_ne_true
  · rintro rfl
    rfl

theorem isDl142_iff (b : Bool) (s : Statement) : isDl142 b s = Bool.true ↔ s = dl142Stmt b := by
  constructor
  · intro h
    unfold isDl142 at h
    split at h
    · rename_i c
      cases c <;> cases b <;> first | rfl | exact absurd h (by decide)
    · exact absurd h Bool.false_ne_true
  · rintro rfl
    cases b <;> rfl

/-- The token loop of `rankSeg` holds `DL:142`, `DL:143` and `DL:145`. -/
theorem genK22C_rankSeg_stores (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    ((rankSeg cfg clearCfg)[4]?.map (Macro.anyNested isDl143)) = some Bool.true ∧
      ((rankSeg cfg clearCfg)[4]?.map (Macro.anyNested (isDl142 Bool.true))) =
        some Bool.true ∧
      ((rankSeg cfg clearCfg)[4]?.map (Macro.anyNested (isDl142 Bool.false))) =
        some Bool.true := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> exact ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- **The generated address of `DL:143`.** In a frame that binds `tokens_per_rank_per_thread`
to the `[256, 8]` shared view of CTA `layoutCta rank bx` at offset 0 and evaluates `tx` and
`j - rank_begin_idx` to `tx` and `col`, the increment writes exactly the image under `φSh 8` of
the hand cell `shRankAddr rank bx tx col`. -/
theorem genK22_dl143_write (f : Expr.Frame) (rank : Rank) (bx tx col : Nat) (r : Expr.Region)
    (hn : f.names.lookup `tokens_per_rank_per_thread = some (.region r))
    (hbase : r.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", 0⟩)
    (hax : r.axes = Expr.denseAxes [256, 8])
    (htx : Expr.eval f (.ident `tx) = .ok (.integer tx))
    (hcol : Expr.eval f (.binary .sub (.ident `j) (sc `rank_begin_idx)) = .ok (.integer col))
    (htx' : tx < 256) (hc : col < 8) :
    Expr.stepWrites f dl143Stmt = {φSh 8 (Layout.shRankAddr rank bx tx col)} := by
  simp only [dl143Stmt, Expr.stepWrites]
  rw [indexCell_two f _ _ _ r 256 8 tx col hn hax htx hcol htx' hc, φSh_rank, hbase]
  simp

/-- The generated cell of hand index `Nat.pair a b` in a dense `[_, C]` view `r`. -/
def φView (r : Expr.Region) (C : Nat) (q : Addr) : Addr :=
  { r.base with offset := r.base.offset + (Nat.unpair q.offset).1 * C + (Nat.unpair q.offset).2 }

/-- **The generated address of `DL:142`/`DL:145`.** In a frame that binds `is_token_in_rank`
to a dense `[N, R]` view `r` and evaluates `i` and `j` to `t < N` and `j < R`, the store writes
exactly the image under `φView r R` of the hand cell `isTokenInRankAddr rank t j`. -/
theorem genK22_dl142_write (f : Expr.Frame) (rank : Rank) (t j N R : Nat) (r : Expr.Region)
    (hn : f.names.lookup `is_token_in_rank = some (.region r))
    (hax : r.axes = Expr.denseAxes [N, R])
    (hi : Expr.eval f (.ident `i) = .ok (.integer t))
    (hj : Expr.eval f (.ident `j) = .ok (.integer j)) (ht : t < N) (hjR : j < R) (b : Bool) :
    Expr.stepWrites f (dl142Stmt b) = {φView r R (Layout.isTokenInRankAddr rank t j)} := by
  simp only [dl142Stmt, Expr.stepWrites]
  rw [indexCell_two f _ _ _ r N R t j hn hax hi hj ht hjR]
  simp [φView, Layout.isTokenInRankAddr]

/-- `φView` is one-to-one on in-range hand indices of `is_token_in_rank`. -/
theorem φView_inj {r : Expr.Region} {R : Nat} {rank : Rank} {t j t' j' : Nat} (hj : j < R)
    (hj' : j' < R)
    (h : φView r R (Layout.isTokenInRankAddr rank t j) =
      φView r R (Layout.isTokenInRankAddr rank t' j')) : t = t' ∧ j = j' := by
  simp only [φView, Layout.isTokenInRankAddr, Nat.unpair_pair, Addr.mk.injEq, true_and] at h
  have h' : j + t * R = j' + t' * R := by omega
  have hm := congrArg (· % R) h'
  have hd := congrArg (· / R) h'
  have hR : 0 < R := by omega
  simp only [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj, Nat.mod_eq_of_lt hj'] at hm
  simp only [Nat.add_mul_div_right _ _ hR, Nat.div_eq_of_lt hj, Nat.div_eq_of_lt hj',
    Nat.zero_add] at hd
  exact ⟨hd, hm⟩

/-- The statements of a loop. -/
def loopBody : Statement → List Statement
  | .loop _ _ _ b => b
  | _ => []

/-- `DL:141`, `is_in_rank[j - rank_begin_idx] > 0`, lowered. -/
def guard141 : Value :=
  .binary .gt (.index `is_in_rank [.atIndex (.binary .sub (.ident `j) (sc `rank_begin_idx))])
    (.integer 0)

/-- **`DL:140–145` as the generated body holds them.** The fourth statement of the token loop is
`for j in T.serial(rank_begin_idx, rank_end_idx)`, whose only statement is the `DL:141` branch:
`DL:142` and `DL:143` under the guard, `DL:145` in the else arm. So `DL:143` runs only when the
thread's local count is positive (the third `OccSim` revision). -/
theorem genK22C_dl140_shape (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    ((rankSeg cfg clearCfg)[4]?.map loopBody).bind (·[3]?) =
      some (.loop [`j] `T.serial [.pos (sc `rank_begin_idx), .pos (sc `rank_end_idx)]
        [.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]]) := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> rfl

/-! ## 13. Round 5: the lowered body replaces the stop of step 1

In rounds 3–4 `genBody` handed the quoted statements to the walk unlowered, and the executor has
no scalar `T.alloc_var`; `allocVar_init_error`, `allocate_fixed`, `stmtsFx_append_error`,
`genK22_dl90_error`, `genK22C_rankSeg_error` and `genK22C_rankSegment_walk_error` recorded that
stop. With F17 and F18 `Program.threadBody` admits the program (the `#guard`s of §1), and
`genBody` is its code, so that family is superseded and dropped: in the lowered body every
initialization `n = e` is the cell store `n[0] = e` (`genK22C_rankSeg_head`). -/

/-! ### A footprint-bound calculus for the segment proofs (behind `OccSim`)

`Fx.Bounded P W R F`: from every frame satisfying `P`, `F` writes inside `W`, reads inside `R`,
and every successful run ends in a frame satisfying `P`. It composes through `Fx.seq`, `Fx.iter`
and `Fx.scope` (whose result keeps the names of the frame it started from), so the write and read
clauses of `OccSim` for a segment reduce to per-statement bounds. None of these lemmas mentions
`OccSim`, so a revision of `OccSim` touches only the final step. -/

/-- UNSIGNED helper. A frame invariant with write and read bounds. -/
def Fx.Bounded (P : Expr.Frame → Prop) (W R : Set Addr) (F : Fx) : Prop :=
  ∀ f, P f → F.writes f ⊆ W ∧ F.reads f ⊆ R ∧ ∀ g, F.run f = .ok g → P g

theorem Fx.bounded_ok (P : Expr.Frame → Prop) (W R : Set Addr) : Fx.Bounded P W R Fx.ok :=
  fun _ hf => ⟨fun _ h => h.elim, fun _ h => h.elim, fun _ hg => by cases hg; exact hf⟩

theorem Fx.bounded_seq {P : Expr.Frame → Prop} {W R : Set Addr} {a b : Fx}
    (ha : Fx.Bounded P W R a) (hb : Fx.Bounded P W R b) : Fx.Bounded P W R (Fx.seq a b) := by
  intro f hf
  obtain ⟨haw, har, hap⟩ := ha f hf
  cases hrun : a.run f with
  | error e =>
    refine ⟨?_, ?_, fun g hg => ?_⟩
    · simp only [Fx.seq, hrun, Set.union_empty]; exact haw
    · simp only [Fx.seq, hrun, Set.union_empty]; exact har
    · simp [Fx.seq, hrun, bind, Except.bind] at hg
  | ok g₁ =>
    obtain ⟨hbw, hbr, hbp⟩ := hb g₁ (hap g₁ hrun)
    refine ⟨?_, ?_, fun g hg => ?_⟩
    · simp only [Fx.seq, hrun]; exact Set.union_subset haw hbw
    · simp only [Fx.seq, hrun]; exact Set.union_subset har hbr
    · simp only [Fx.seq, hrun] at hg; exact hbp g hg

theorem Fx.bounded_iter {β : Type} {P : Expr.Frame → Prop} {W R : Set Addr} {k : β → Fx} :
    ∀ xs : List β, (∀ x ∈ xs, Fx.Bounded P W R (k x)) → Fx.Bounded P W R (Fx.iter k xs)
  | [], _ => Fx.bounded_ok P W R
  | x :: xs, hk => Fx.bounded_seq (hk x (by simp))
      (Fx.bounded_iter xs fun y hy => hk y (by simp [hy]))

/-- A loop iteration with bindings `bs`. `P` must not depend on memory, and the extended frame
must satisfy the body's invariant `Q`; the iteration's result keeps the starting names. -/
theorem Fx.bounded_scope {P Q : Expr.Frame → Prop} {W R : Set Addr}
    {bs : List (Name × Expr.Scalar)} {body : Fx} (hP : ∀ f (σ : DistState), P f → P { f with memory := σ })
    (hQ : ∀ f, P f → Q { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed })
    (hb : Fx.Bounded Q W R body) : Fx.Bounded P W R (Fx.scope bs body) := by
  intro f hf
  obtain ⟨hbw, hbr, -⟩ := hb _ (hQ f hf)
  refine ⟨hbw, hbr, fun g hg => ?_⟩
  simp only [Fx.scope, iteration] at hg
  obtain ⟨after, -, hg⟩ := Expr.bind_ok hg
  cases hg
  exact hP f _ hf


/-! ## 14. The named sets and map of the simulation (review follow-ups on #2833)

`OccSim` takes `φ`, `extra` and `cleared` as parameters; free, they make it uninformative
(`cleared = Set.univ` empties store coverage). The simulation theorem uses these named ones:
`k22RankCleared` (every cell of each rank CTA's `[256, 8]` buffer, all in shared space),
`k22Extra` (thread-local cells, the expert scratch of the rank CTAs and the read-only `topk_idx`)
and the one global map `k22φ` (`Nat.pair` to row-major by buffer, the identity elsewhere),
which keeps space and buffer name and is one-to-one on each mapped family. -/

/-- UNSIGNED. The `DL:120` clear class: every cell of each rank CTA's `[256, 8]` buffer. -/
def k22RankCleared (L : LayoutParams) (rank : Rank) : Set Addr :=
  {p | ∃ bx t col, L.smBegin ≤ bx ∧ bx < L.numSMs ∧ t < 256 ∧ col < 8 ∧
    p = φSh 8 (Layout.shRankAddr rank bx t col)}

/-- The clear class lies in shared space, so no global hand store (`isTokenInRankAddr`,
`numTokensPer*Addr`) can leave store coverage through relaxation 3. -/
theorem k22RankCleared_shared (L : LayoutParams) (rank : Rank) :
    k22RankCleared L rank ⊆ {p | ∃ c, p.space = .shared c} := by
  rintro p ⟨bx, t, col, -, -, -, -, rfl⟩
  exact ⟨Layout.layoutCta rank bx, by rw [φSh_rank]⟩

/-- UNSIGNED (round 27, coordinator decision on the `DL:89` gap). The `DL:89` pad cells: column
`col` of row `t` of an expert CTA's `[256, 4]` counts buffer past the CTA's last expert
(`L.expertCount bx ≤ col < 4`). The shared clear `DL:89` zeroes them (`genK22_expClear_pad`),
they lie in the allocated buffer, and no hand store covers them (the hand thread stores only
`col < L.expertCount bx`). The expert segment `DL:96–101` neither reads nor writes them
(`genK22_expSeg_fp_not_pad`). They exist exactly when `L.numExperts % 4 ≠ 0`
(`k22ExpPad_nonempty_iff`). -/
def k22ExpPad (L : LayoutParams) (rank : Rank) : Set Addr :=
  {p | ∃ bx t col, bx < L.smBegin ∧ t < 256 ∧ L.expertCount bx ≤ col ∧ col < 4 ∧
    p = φSh 4 (Layout.shExpertAddr rank bx t col)}

/-- UNSIGNED. The generated accesses with no hand counterpart: thread-local cells, the expert
scratch `tokens_per_expert_per_thread` of the rank CTAs and (round 27) its `DL:89` pad cells on the
expert CTAs (`k22ExpPad`, exactly those, `mem_k22Extra_shExp`), and the read-only input
`topk_idx`. -/
def k22Extra (L : LayoutParams) (rank : Rank) : Set Addr :=
  {p | (∃ c t, p.space = .local c t) ∨
    (∃ bx, (L.smBegin ≤ bx ∨ p ∈ k22ExpPad L rank) ∧ p.space = .shared (Layout.layoutCta rank bx) ∧
      p.region = "tokens_per_expert_per_thread") ∨
    (p.space = .global rank ∧ p.region = "topk_idx")}

/-- The row width of the buffers whose hand index is a `Nat.pair`. -/
def k22Width (L : LayoutParams) (q : Addr) : Option Nat :=
  if q.region = "tokens_per_rank_per_thread" then some 8
  else if q.region = "tokens_per_expert_per_thread" then some 4
  else if q.region = "is_token_in_rank" then some L.numRanks
  else none

/-- UNSIGNED. The one global address map: `Nat.pair a b` to row-major `a * w + b` on the paired
buffers, the identity elsewhere. -/
def k22φ (L : LayoutParams) (q : Addr) : Addr :=
  match k22Width L q with
  | some w => { q with offset := (Nat.unpair q.offset).1 * w + (Nat.unpair q.offset).2 }
  | none => q

theorem k22φ_space_region (L : LayoutParams) (q : Addr) :
    (k22φ L q).space = q.space ∧ (k22φ L q).region = q.region := by
  unfold k22φ; split <;> exact ⟨rfl, rfl⟩

theorem k22φ_shRank (L : LayoutParams) (rank : Rank) (bx t col : Nat) :
    k22φ L (Layout.shRankAddr rank bx t col) = φSh 8 (Layout.shRankAddr rank bx t col) := by
  simp [k22φ, k22Width, φSh, Layout.shRankAddr]

theorem k22φ_tok (L : LayoutParams) (rank : Rank) (t j : Nat) :
    k22φ L (Layout.isTokenInRankAddr rank t j) =
      ⟨.global rank, "is_token_in_rank", t * L.numRanks + j⟩ := by
  simp [k22φ, k22Width, Layout.isTokenInRankAddr]

theorem k22φ_shRank_inj {L : LayoutParams} {rank : Rank} {bx t col bx' t' col' : Nat}
    (hc : col < 8) (hc' : col' < 8)
    (h : k22φ L (Layout.shRankAddr rank bx t col) = k22φ L (Layout.shRankAddr rank bx' t' col')) :
    bx = bx' ∧ t = t' ∧ col = col' := by
  rw [k22φ_shRank, k22φ_shRank, φSh_rank, φSh_rank] at h
  simp only [Addr.mk.injEq, Space.shared.injEq, Layout.layoutCta, Cta.mk.injEq,
    List.cons.injEq, and_true, true_and] at h
  omega

theorem k22φ_tok_inj {L : LayoutParams} {rank : Rank} {t j t' j' : Nat} (hj : j < L.numRanks)
    (hj' : j' < L.numRanks)
    (h : k22φ L (Layout.isTokenInRankAddr rank t j) = k22φ L (Layout.isTokenInRankAddr rank t' j')) :
    t = t' ∧ j = j' := by
  rw [k22φ_tok, k22φ_tok] at h
  simp only [Addr.mk.injEq, true_and] at h
  have hR : 0 < L.numRanks := by omega
  have hm := congrArg (· % L.numRanks) h
  have hd := congrArg (· / L.numRanks) h
  simp only [Nat.mul_add_mod_of_lt hj, Nat.mul_add_mod_of_lt hj'] at hm
  simp only [show t * L.numRanks + j = j + t * L.numRanks by omega,
    show t' * L.numRanks + j' = j' + t' * L.numRanks by omega, Nat.add_mul_div_right _ _ hR,
    Nat.div_eq_of_lt hj, Nat.div_eq_of_lt hj', Nat.zero_add] at hd
  exact ⟨hd, hm⟩

/-- **The K22 instance of clear coverage** (relaxation 3's zero). In a `[256, 8]` view of the rank
buffer, the `DL:120` shares of the threads `[0, 256)` at width 4 cover cell `[a, b]`: it is in the
share of thread `(2 * a + b / 4) % 256` (row `a` is cleared by threads `2a mod 256` and
`(2a + 1) mod 256`, for `a < 128` possibly the row's own thread), and the value that share writes
is the `int32` zero. -/
theorem genK22_rankClear_cover (r : Expr.Region) (hext : r.extents = [256, 8]) {a b : Nat}
    (ha : a < 256) (hb : b < 8) :
    r.addrAt [a, b] ∈ Ops.fillShare r 0 256 4 ((2 * a + b / 4) % 256) ∧
      (r.dtype = .int →
        VeriTile.Triton.MemCell.of r.dtype (VeriTile.Triton.BlockState.defaultCarrier r.dtype) =
          VeriTile.Triton.MemCell.of .int 0) := by
  refine ⟨Ops.mem_fillShare.2 ⟨[a, b], ?_, ?_, rfl⟩, fun hd => by rw [hd]; rfl⟩
  · rw [hext, Expr.mem_indices]; simp [Expr.inBounds, ha, hb]
  · rw [hext, show (8 : Nat) = 2 * 4 from rfl, Ops.fillOwner_twoVectors 256 4 a b (by decide)]
    simp

/-- **One-way access correspondence** (the K22 replacement for D4's iff-shaped
`occSim_access_nonInput`, whose occurrence map is one-to-one). A plain access of a generated
segment is in `extra`, or a store into `cleared` by a segment with no hand events before the
clear barrier, or the image of a plain hand access of the block of at least the same write
strength. -/
theorem occSim_segment_access {φ : Addr → Addr} {extra cleared : Set Addr} {c : Cta}
    {j off seen : Nat} {a : Agent} {R W : Set Addr} {ys : List Occurrence} {p : Addr}
    {k : AccessKind} (h : OccSim φ extra cleared c j off seen (.segment a R W) ys)
    (hx : (Occurrence.segment a R W).access p k .plain) :
    p ∈ extra ∨ (k = .store ∧ ys = [] ∧ seen < 2 * off ∧ p ∈ cleared) ∨
      ∃ q, p = φ q ∧ ∃ y ∈ ys, ∃ k', y.access q k' .plain ∧ (k = .store → k' = .store) := by
  obtain ⟨-, -, -, hW, hR⟩ := h
  cases k with
  | load =>
    rcases hR p hx with hp | ⟨q, rfl, y, hy, hq | hq⟩
    · exact .inl hp
    · exact .inr (.inr ⟨q, rfl, y, hy, .load, hq, fun h => nomatch h⟩)
    · exact .inr (.inr ⟨q, rfl, y, hy, .store, hq, fun _ => rfl⟩)
  | store =>
    rcases hW p hx with hp | ⟨h1, h2, h3⟩ | ⟨q, rfl, y, hy, hq⟩
    · exact .inl hp
    · exact .inr (.inl ⟨rfl, h1, h2, h3⟩)
    · exact .inr (.inr ⟨q, rfl, y, hy, .store, hq, fun _ => rfl⟩)
  | update => exact absurd hx (by simp [Occurrence.access])

/-! ## 15. Round 6: step 1 under `RankClearBarrier`, the rank segment's head (plan §6 step 1)

The first footprint bounds behind `OccSim` for the rank segment, in the `Fx.Bounded` calculus of
§13: the bound rules for a statement list (`Fx.bounded_stmts`), an expression step
(`Fx.bounded_step`), a store to a scalar cell (`Fx.bounded_localStore`, via `indexCell_space` and
`step_store_names`) and a scalar allocation (`Fx.bounded_allocVar`), under the frame invariant `LocalScalars S` (every name of `S` bound to a
region is bound to a thread-local one). `genK22C_rankSegHead_bounded`: under
`RankClearBarrier`, with the lowering's records, the head `DL:122–125` of `rankSeg` writes only
thread-local cells, which lie in `k22Extra` (`local_mem_k22Extra`), and keeps the invariant. The
token loop `DL:127` (the fifth statement of `rankSeg`) is not bounded here: it needs a bound for the
per-thread `T.clear` of the local `is_in_rank` (`invokeFx` through `threadClearBuilder` to
`fillContract`), the loop rule (`loopPlanWith` binds only integers) and the region form of the
invariant for `is_token_in_rank` and `tokens_per_rank_per_thread`. -/

open private lookupView assign from VeriTile.TileLang.DSL.Expr in
/-- A view found by name is the region bound to that name. -/
theorem lookupView_lookup {f : Expr.Frame} {n : Name} {r : Expr.Region}
    (h : lookupView f n = .ok r) : f.names.lookup n = some (.region r) := by
  unfold lookupView at h
  split at h <;> cases h
  assumption

/-- A selected view keeps the space of the region. -/
theorem select_space_eq {v d : Expr.Region} {subs : List Expr.Subscript} (h : v.select subs = .ok d) :
    d.base.space = v.base.space := by
  unfold Expr.Region.select at h
  simp only [pure_bind] at h
  split at h
  · obtain ⟨r, -, h⟩ := Expr.bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    rfl
  · cases h

open private lookupView from VeriTile.TileLang.DSL.Expr in
/-- The cell an indexed store writes lies in the space of the region its name is bound to. -/
theorem indexCell_space {f : Expr.Frame} {n : Name} {coords : List Index} {p : Addr}
    (hp : p ∈ Expr.indexCell f n coords) :
    ∃ r, f.names.lookup n = some (.region r) ∧ p.space = r.base.space := by
  unfold Expr.indexCell at hp
  split at hp
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hp
    subst hp
    simp only [bind, Except.bind] at hd
    split at hd
    · cases hd
    · rename_i view hv
      split at hd
      · cases hd
      · exact ⟨view, lookupView_lookup hv, select_space_eq hd⟩
  · simp at hp

open private assign from VeriTile.TileLang.DSL.Expr in
/-- An indexed store keeps the names. -/
theorem step_store_names {f g : Expr.Frame} {n : Name} {cs : List Index} {x : Value}
    (h : Expr.step f (.assign (.index n cs) x) = .ok g) : g.names = f.names := by
  simp only [Expr.step] at h
  obtain ⟨v, -, h⟩ := Expr.bind_ok h
  unfold assign at h
  simp only at h
  repeat' (first | (obtain ⟨_, -, h⟩ := Expr.bind_ok h) | split at h)
  all_goals (try cases h)
  all_goals rfl

/-- UNSIGNED helper. The frame invariant of the segment bounds: every name of `S` that is bound to
a region is bound to a thread-local one. It does not depend on memory. -/
def LocalScalars (S : List Name) (f : Expr.Frame) : Prop :=
  ∀ n ∈ S, ∀ r : Expr.Region, f.names.lookup n = some (.region r) → ∃ c t, r.base.space = .local c t

/-- The thread-local cells. -/
def localCells : Set Addr := {p | ∃ c t, p.space = .local c t}

/-- Every thread-local cell is an extra access of the simulation. -/
theorem local_mem_k22Extra (L : LayoutParams) (rank : Rank) : localCells ⊆ k22Extra L rank :=
  fun _ hp => .inl hp

theorem Fx.bounded_stmts {P : Expr.Frame → Prop} {W R : Set Addr} (ctx : Worker) (lib : Ops.Library) :
    ∀ ss : List Statement, (∀ s ∈ ss, Fx.Bounded P W R (stmtFx ctx s lib)) →
      Fx.Bounded P W R (stmtsFx ctx ss lib)
  | [], _ => by simp only [stmtsFx]; exact Fx.bounded_ok P W R
  | s :: ss, h => by
    simp only [stmtsFx]
    exact Fx.bounded_seq (h s (by simp)) (Fx.bounded_stmts ctx lib ss fun t ht => h t (by simp [ht]))

theorem Fx.bounded_step {P : Expr.Frame → Prop} {W R : Set Addr} {s : Statement}
    (hw : ∀ f, P f → Expr.stepWrites f s ⊆ W) (hr : ∀ f, P f → Expr.stepReads f s ⊆ R)
    (hp : ∀ f g, P f → Expr.step f s = .ok g → P g) : Fx.Bounded P W R (stepFx s) :=
  fun f hf => ⟨hw f hf, hr f hf, fun g hg => hp f g hf hg⟩

/-- An indexed store `n[cs] = x` to a name of `S` writes a thread-local cell and keeps
`LocalScalars S`. -/
theorem Fx.bounded_localStore {S : List Name} {n : Name} {cs : List Index} {x : Value}
    (hn : n ∈ S) : Fx.Bounded (LocalScalars S) localCells Set.univ (stepFx (.assign (.index n cs) x)) := by
  refine Fx.bounded_step (fun f hf p hp => ?_) (fun _ _ => Set.subset_univ _) (fun f g hf hg => ?_)
  · obtain ⟨r, hl, hs⟩ := indexCell_space hp
    obtain ⟨c, t, hc⟩ := hf n hn r hl
    exact ⟨c, t, hs.trans hc⟩
  · intro m hm r hl
    rw [step_store_names hg] at hl
    exact hf m hm r hl

/-- A thread's `int32` scalar allocation writes and reads nothing and keeps `LocalScalars S`: the new
binding is a region in the thread's local space. -/
theorem Fx.bounded_allocVar {S : List Name} {W R : Set Addr} (c : Worker) (n : Name) :
    Fx.Bounded (LocalScalars S) W R (allocFx c ⟨n, .var (.string "int32") none⟩) := by
  intro f hf
  refine ⟨fun _ h => h.elim, fun _ h => h.elim, fun g hg => ?_⟩
  simp only [allocFx, allocate] at hg
  cases ht : c.tid with
  | none =>
    simp only [ht, Option.isSome_none, Bool.false_eq_true, if_false] at hg
    cases hg
  | some t =>
    simp only [ht, Option.isSome_some, if_true, bind, Except.bind, pure, Except.pure] at hg
    split at hg
    · cases hg
    · rename_i r hr
      cases hg
      intro m hm r' hl
      simp only [List.lookup] at hl
      split at hl
      · cases hl
        refine ⟨c.cta, t, ?_⟩
        unfold region at hr
        simp only at hr
        repeat' (first | (obtain ⟨_, -, hr⟩ := Expr.bind_ok hr) | split at hr)
        all_goals (try cases hr)
        all_goals rfl
      · exact hf m hm r' hl

/-- The scalars of the rank segment's head. -/
def rankHeadScalars : List Name := [`expert_begin, `expert_end]

/-- **Step 1, the head of the rank segment** (`DL:122–125`). With the lowering's records, the two
scalar allocations and the two cell stores of `rankSeg` write only thread-local cells (a subset of
`k22Extra`, `local_mem_k22Extra`) and keep `LocalScalars rankHeadScalars`. -/
theorem genK22C_rankSegHead_bounded (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) (lib : Ops.Library) :
    Fx.Bounded (LocalScalars rankHeadScalars) localCells Set.univ
      (stmtsFx ctx ((rankSeg cfg clearCfg).take 4) lib) := by
  rw [genK22C_rankSeg_head cfg clearCfg h hr]
  refine Fx.bounded_stmts ctx lib _ fun s hs => ?_
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | rfl
  · simp only [stmtFx, hctx]
    exact Fx.bounded_allocVar ctx _
  · exact Fx.bounded_localStore (by decide)
  · simp only [stmtFx, hctx]
    exact Fx.bounded_allocVar ctx _
  · exact Fx.bounded_localStore (by decide)

/-! ## 16. Round 7: the token loop and the whole rank segment under `RankClearBarrier` (plan §6 step 1)

The bound rules of §15 extended to the token loop `DL:127`, in the `Fx.Bounded` calculus of §13,
under the region invariant `RegionsIn Ns W`: every region bound (at any depth of the name list)
to a name of `Ns` has its region set `regionSet` (its space and buffer name) inside `W`. It does
not depend on memory, and integer bindings keep it, so `Fx.bounded_scope`'s premises hold for
the loop plans (`loopPlanWith_ints`: `loopPlanWith` binds only integers). The rules:
- `Fx.bounded_regionStore`, `Fx.bounded_regionUpdate`: an indexed store or update to a name of
  `Ns` writes inside `W` (via `indexCell_region`, `step_store_names`, `step_update_names`);
- `Fx.bounded_assignVar`: a scalar assignment writes nothing and binds no region;
- `Fx.bounded_allocLocal`: a thread-local allocation (`.local` or `.var`) binds a thread-local
  region (`localCells ⊆ W`);
- `Fx.bounded_clear`: the per-thread `T.clear(n)` of `threadLibraryAt` (`invokeFx` through
  `threadClearBuilder` and `threadFillFor`, every arm: `fillContract` on a local buffer, the
  share `threadFillContract` on a shared or global one) writes inside the cells of the region
  bound to `n` (`clear_contractFor`);
- `Fx.bounded_cond`, `Fx.bounded_fail`, `Fx.bounded_branch`, `Fx.bounded_loop`.
`stmtFx_bounded`/`stmtsFx_bounded` combine them for every statement that `segOk` accepts.
`genK22C_rankSeg_segOk` (kernel `decide`, both expert configurations) checks `rankSeg`, so
`genK22C_rankSeg_bounded`: under `RankClearBarrier`, with the lowering's records, the whole rank
segment `DL:122–145`, token loop included, writes only inside `W` for every `W ⊇ localCells`
that contains the region sets of the regions bound to its written names. At
`k22RankSegW` (thread-local cells, the `is_token_in_rank` buffer of the rank, the CTA's
`tokens_per_rank_per_thread` buffer) the frame premise is `k22RankSegFrame`
(`genK22C_rankSeg_bounded_k22`). `genK22_dl142_k22φ` and `genK22_dl143_k22φ` combine
`genK22_dl142_write`/`genK22_dl143_write` with `k22φ`: at offset-0 bases, the generated cells
of `DL:142–145` are the `k22φ` images of the hand cells, which lie in `k22RankSegW`
(`k22φ_tok_mem`, `k22φ_shRank_mem`). Reads are not bounded here (`Set.univ`). -/

/-- The cells with a region's space and buffer name. -/
def regionSet (r : Expr.Region) : Set Addr := {p | p.space = r.base.space ∧ p.region = r.base.region}

/-- UNSIGNED helper. The region invariant of the segment bounds: every region bound to a name of
`Ns` (shadowed bindings included) has its region set inside `W`. It does not depend on memory. -/
def RegionsIn (Ns : List Name) (W : Set Addr) (f : Expr.Frame) : Prop :=
  ∀ n ∈ Ns, ∀ r : Expr.Region, (n, Expr.Scalar.region r) ∈ f.names → regionSet r ⊆ W

theorem mem_of_lookup {n : Name} {x : Expr.Scalar} :
    ∀ {l : List (Name × Expr.Scalar)}, l.lookup n = some x → (n, x) ∈ l
  | [], h => by simp at h
  | (m, y) :: l, h => by
    simp only [List.lookup] at h
    split at h
    · rename_i he
      cases h
      have : n = m := by simpa using he
      subst this
      exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ (mem_of_lookup h)

theorem cells_regionSet {r : Expr.Region} {p : Addr} (hp : p ∈ r.cells) : p ∈ regionSet r := by
  obtain ⟨_, _, h, rfl⟩ := hp
  exact ⟨(Expr.Region.select_base h).1, (Expr.Region.select_base h).2.1⟩

open private lookupView from VeriTile.TileLang.DSL.Expr in
/-- The cell an indexed store writes lies in the region set of the region its name is bound to. -/
theorem indexCell_region {f : Expr.Frame} {n : Name} {coords : List Index} {p : Addr}
    (hp : p ∈ Expr.indexCell f n coords) :
    ∃ r, f.names.lookup n = some (.region r) ∧ p ∈ regionSet r := by
  unfold Expr.indexCell at hp
  split at hp
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hp
    subst hp
    simp only [bind, Except.bind] at hd
    split at hd
    · cases hd
    · rename_i view hv
      split at hd
      · cases hd
      · exact ⟨view, lookupView_lookup hv, (Expr.Region.select_base hd).1,
          (Expr.Region.select_base hd).2.1⟩
  · simp at hp

/-- A step binds no new region (`step_congr`). -/
theorem step_regions {f g : Expr.Frame} {s : Statement} (h : Expr.step f s = .ok g) :
    ∀ m r, (m, Expr.Scalar.region r) ∈ g.names → (m, Expr.Scalar.region r) ∈ f.names := by
  obtain ⟨ns, w, rfl, -, -, hn⟩ := (Expr.step_congr f f.memory s (fun _ _ => rfl)).2.2 g h
  exact hn

theorem Fx.bounded_fail {P : Expr.Frame → Prop} {W R : Set Addr} (e : String) :
    Fx.Bounded P W R (Fx.fail e) :=
  fun _ _ => ⟨fun _ h => h.elim, fun _ h => h.elim, fun _ hg => by cases hg⟩

/-- A computed value, then a continuation bounded for every value the computation can return. -/
theorem Fx.bounded_cond {α : Type} {P : Expr.Frame → Prop} {W : Set Addr}
    {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr} {k : α → Fx}
    (hk : ∀ f x, P f → g f = .ok x → Fx.Bounded P W Set.univ (k x)) :
    Fx.Bounded P W Set.univ (Fx.cond g G k) := by
  intro f hf
  cases hg : g f with
  | error e =>
    refine ⟨?_, fun _ _ => trivial, fun g' h => ?_⟩
    · simp only [Fx.cond, hg]; exact fun _ h => h.elim
    · simp [Fx.cond, hg, bind, Except.bind] at h
  | ok x =>
    obtain ⟨hw, -, hp⟩ := hk f x hf hg f hf
    refine ⟨?_, fun _ _ => trivial, fun g' h => hp g' ?_⟩
    · simp only [Fx.cond, hg]; exact hw
    · simpa [Fx.cond, hg, bind, Except.bind] using h

theorem Fx.bounded_cond' {α : Type} {P : Expr.Frame → Prop} {W : Set Addr}
    {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr} {k : α → Fx}
    (hk : ∀ x, Fx.Bounded P W Set.univ (k x)) : Fx.Bounded P W Set.univ (Fx.cond g G k) :=
  Fx.bounded_cond fun _ x _ _ => hk x

theorem regionsIn_memory {Ns : List Name} {W : Set Addr} (f : Expr.Frame) (σ : DistState)
    (h : RegionsIn Ns W f) : RegionsIn Ns W { f with memory := σ } := h

/-- Integer bindings keep the region invariant. -/
theorem regionsIn_ints {Ns : List Name} {W : Set Addr} {bs : List (Name × Expr.Scalar)}
    (hb : ∀ x ∈ bs, ∃ i, x.2 = Expr.Scalar.integer i) {f : Expr.Frame} (h : RegionsIn Ns W f) :
    RegionsIn Ns W { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed } := by
  intro n hn r hm
  rcases List.mem_append.1 hm with hm | hm
  · obtain ⟨i, hi⟩ := hb _ hm
    cases hi
  · exact h n hn r hm

/-- `loopPlanWith` binds only integers. -/
theorem loopPlanWith_ints {ib : Value → Except String Int} {fixed : List Name} {l : LoopForm}
    {plan : List (List (Name × Expr.Scalar))} (h : loopPlanWith ib fixed l = .ok plan) :
    ∀ b ∈ plan, ∀ x ∈ b, ∃ i, x.2 = Expr.Scalar.integer i := by
  unfold loopPlanWith at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (first | (obtain ⟨_, -, h⟩ := Expr.bind_ok h) | split at h)
  all_goals (try cases h)
  all_goals
    intro b hb x hx
    simp only [List.mem_map] at hb
    obtain ⟨y, -, rfl⟩ := hb
    first
    | (simp only [List.mem_singleton] at hx; subst hx; exact ⟨_, rfl⟩)
    | (obtain ⟨i, -, hi⟩ := List.mem_map.1 (List.of_mem_zip hx).2; exact ⟨i, hi.symm⟩)

theorem Fx.bounded_regionStore {Ns : List Name} {W : Set Addr} {n : Name} {cs : List Index}
    {x : Value} (hn : n ∈ Ns) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (stepFx (.assign (.index n cs) x)) := by
  refine Fx.bounded_step (fun f hf p hp => ?_) (fun _ _ => Set.subset_univ _) (fun f g hf hg => ?_)
  · obtain ⟨r, hl, hs⟩ := indexCell_region hp
    exact hf n hn r (mem_of_lookup hl) hs
  · exact fun m hm r hmem => hf m hm r (step_regions hg m r hmem)

theorem Fx.bounded_regionUpdate {Ns : List Name} {W : Set Addr} {n : Name} {cs : List Index}
    {op : Binary} {x : Value} (hn : n ∈ Ns) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (stepFx (.update (.index n cs) op x)) := by
  refine Fx.bounded_step (fun f hf p hp => ?_) (fun _ _ => Set.subset_univ _) (fun f g hf hg => ?_)
  · obtain ⟨r, hl, hs⟩ := indexCell_region hp
    exact hf n hn r (mem_of_lookup hl) hs
  · exact fun m hm r hmem => hf m hm r (step_regions hg m r hmem)

theorem Fx.bounded_assignVar {Ns : List Name} {W : Set Addr} {n : Name} {x : Value} :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (stepFx (.assign (.variable n) x)) :=
  Fx.bounded_step (fun _ _ _ h => h.elim) (fun _ _ => Set.subset_univ _)
    fun _ _ hf hg m hm r hmem => hf m hm r (step_regions hg m r hmem)

/-- A thread-local allocation form. -/
def threadLocalForm : AllocForm → Bool
  | .local .. | .var .. => Bool.true
  | _ => Bool.false

open private allocate_shape from VeriTile.TileLang.Exec.Footprint in
/-- A thread-local allocation writes nothing and binds a thread-local region. -/
theorem Fx.bounded_allocLocal {Ns : List Name} {W : Set Addr} (hW : localCells ⊆ W) (c : Worker)
    (a : Allocation) (ha : threadLocalForm a.form = Bool.true) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (allocFx c a) := by
  intro f hf
  refine ⟨fun _ h => h.elim, fun _ _ => trivial, fun g hg => ?_⟩
  obtain ⟨-, hn⟩ := allocate_shape c f g a hg
  intro m hm r hmem
  rcases hn m r hmem with hmem | hb
  · exact hf m hm r hmem
  · intro p hp
    apply hW
    obtain ⟨hs, -⟩ := hp
    rw [hb] at hs
    refine ⟨c.cta, c.tid.getD 0, ?_⟩
    rw [hs]
    obtain ⟨n, form⟩ := a
    cases form <;> simp_all [threadLocalForm, Allocation.addr, AllocForm.space]

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- A buffer operand by name is the region bound to that name. -/
theorem regionOperand_ident {names : List (Name × Expr.Scalar)} {n : Name} {r : Expr.Region}
    (h : regionOperand names (some (.ident n)) = .ok r) : names.lookup n = some (.region r) := by
  unfold regionOperand at h
  repeat' split at h
  all_goals (try cases h)
  all_goals first
    | assumption
    | (rename_i hn _ hl; cases hn; exact hl)

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- The per-thread `T.clear(n)` contract writes inside the cells of the region bound to `n`. -/
theorem clear_contractFor (ctx : Worker) (plan : Ops.FillPlan) {f : Expr.Frame} {n : Name}
    {k : Ops.Contract}
    (h : contractFor ctx.toContext f (.invoke `T.clear [.pos (.ident n)]) ctx.agent
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan) = .ok k) :
    ∃ r, f.names.lookup n = some (.region r) ∧ ∀ σ, k.writes σ ⊆ r.cells := by
  have ht : ∀ m, (Statement.invoke `T.clear [.pos (.ident n)]).tileOpAt m =
      .ok ⟨`T.clear, [(`buffer, some (.ident n))]⟩ := by
    intro m; cases m <;> rfl
  simp only [contractFor, ht, bind, Except.bind] at h
  change Ops.threadClearBuilder plan ctx.agent f.names ⟨`T.clear, [(`buffer, some (.ident n))]⟩ =
    .ok k at h
  unfold Ops.threadClearBuilder at h
  obtain ⟨buf, hbuf, h⟩ := Expr.bind_ok h
  change regionOperand f.names (some (.ident n)) = .ok buf at hbuf
  refine ⟨buf, regionOperand_ident hbuf, fun σ p hp => ?_⟩
  unfold Ops.threadFillFor at h
  split at h <;> cases h
  · exact hp
  all_goals exact Ops.fillShare_subset_cells hp

theorem Fx.bounded_clear {Ns : List Name} {W : Set Addr} (ctx : Worker) (plan : Ops.FillPlan)
    {n : Name} (hn : n ∈ Ns) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (invokeFx ctx (.invoke `T.clear [.pos (.ident n)])
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan)) := by
  intro f hf
  refine ⟨fun p hp => ?_, fun _ _ => trivial, fun g hg => ?_⟩
  · simp only [invokeFx] at hp
    split at hp
    · rename_i k hk
      obtain ⟨r, hl, hw⟩ := clear_contractFor ctx plan hk
      exact hf n hn r (mem_of_lookup hl) (cells_regionSet (hw _ hp))
    · exact hp.elim
  · simp only [invokeFx, applyContract] at hg
    obtain ⟨k, -, hg⟩ := Expr.bind_ok hg
    split at hg <;> cases hg
    exact hf

/-- The recognizer of a clear `T.clear(n)` by name. -/
def clearTarget? : Statement → Option Name
  | .invoke `T.clear [.pos (.ident n)] => some n
  | _ => none

theorem clearTarget?_eq {s : Statement} {n : Name} (h : clearTarget? s = some n) :
    s = .invoke `T.clear [.pos (.ident n)] := by
  unfold clearTarget? at h
  split at h
  · cases h; rfl
  · cases h

mutual
/-- UNSIGNED helper. The statements the bound rules cover, with records `allocs` and written
names `Ns`: scalar assignments, thread-local allocations, stores and updates to names of `Ns`,
`T.clear` of a name of `Ns`, and loops and branches of such statements. -/
def segOk (allocs : List Allocation) (Ns : List Name) : Statement → Bool
  | .assign (.variable n) (.call _ _) =>
    match allocs.find? (·.name == n) with
    | some a => threadLocalForm a.form
    | none => Bool.true
  | .assign (.variable _) _ => Bool.true
  | .assign (.index n _) _ => Ns.contains n
  | .update (.index n _) _ _ => Ns.contains n
  | .invoke f args =>
    match clearTarget? (.invoke f args) with
    | some n => Ns.contains n
    | none => Bool.false
  | .loop _ _ _ body => segOkL allocs Ns body
  | .branch _ y n => segOkL allocs Ns y && segOkL allocs Ns n
  | _ => Bool.false

def segOkL (allocs : List Allocation) (Ns : List Name) : List Statement → Bool
  | [] => Bool.true
  | s :: ss => segOk allocs Ns s && segOkL allocs Ns ss
end

theorem Fx.bounded_loop {Ns : List Name} {W : Set Addr} (ctx : Worker) (lib : Ops.Library)
    {bs : List Name} {iter : Name} {args : List Argument} {code : List Statement}
    (hb : Fx.Bounded (RegionsIn Ns W) W Set.univ (stmtsFx ctx code lib)) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (stmtFx ctx (.loop bs iter args code) lib) := by
  simp only [stmtFx]
  split
  · refine Fx.bounded_cond fun f plan _ hp => ?_
    exact Fx.bounded_iter plan fun b hb' =>
      Fx.bounded_scope (fun f σ h => regionsIn_memory f σ h)
        (fun f hf => regionsIn_ints (loopPlanWith_ints hp b hb') hf) hb
  · exact Fx.bounded_fail _

theorem Fx.bounded_branch {Ns : List Name} {W : Set Addr} (ctx : Worker) (lib : Ops.Library)
    {c : Value} {y n : List Statement}
    (hy : Fx.Bounded (RegionsIn Ns W) W Set.univ (stmtsFx ctx y lib))
    (hn : Fx.Bounded (RegionsIn Ns W) W Set.univ (stmtsFx ctx n lib)) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (stmtFx ctx (.branch c y n) lib) := by
  simp only [stmtFx]
  refine Fx.bounded_cond' fun x => ?_
  cases x
  case boolean b => cases b; exact hn; exact hy
  all_goals exact Fx.bounded_fail _

theorem stmtFx_bounded_assign {Ns : List Name} {W : Set Addr} (hW : localCells ⊆ W) (ctx : Worker)
    (lib : Ops.Library) (dst : Place) (x : Value)
    (h : segOk ctx.allocs Ns (.assign dst x) = Bool.true) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (stmtFx ctx (.assign dst x) lib) := by
  rcases dst with n | ⟨n, cs⟩ | _
  · cases x
    case call callee args =>
      simp only [segOk] at h
      simp only [stmtFx]
      split
      · rename_i a ha
        rw [ha] at h
        exact Fx.bounded_allocLocal hW ctx a h
      · exact Fx.bounded_assignVar
    all_goals exact Fx.bounded_assignVar
  · simp only [segOk, List.contains_iff_mem] at h
    exact Fx.bounded_regionStore h
  · simp [segOk] at h

mutual
/-- **The bound rules combined.** Every statement that `segOk` accepts, run with the per-thread
library, writes inside `W` and keeps `RegionsIn Ns W`, for every `W ⊇ localCells`. -/
theorem stmtFx_bounded {Ns : List Name} {W : Set Addr} (hW : localCells ⊆ W) (ctx : Worker)
    (plan : Ops.FillPlan) : ∀ s : Statement, segOk ctx.allocs Ns s = Bool.true →
      Fx.Bounded (RegionsIn Ns W) W Set.univ
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | .assign dst x, h => stmtFx_bounded_assign hW ctx _ dst x h
  | .update dst op x, h => by
    rcases dst with n | ⟨n, cs⟩ | _
    · simp [segOk] at h
    · simp only [segOk, List.contains_iff_mem] at h
      exact Fx.bounded_regionUpdate h
    · simp [segOk] at h
  | .invoke f args, h => by
    simp only [segOk] at h
    split at h
    · rename_i n hc
      rw [clearTarget?_eq hc]
      simp only [List.contains_iff_mem] at h
      exact Fx.bounded_clear ctx plan h
    · cases h
  | .loop bs iter args code, h =>
    Fx.bounded_loop ctx _ (stmtsFx_bounded hW ctx plan code (by simpa [segOk] using h))
  | .branch c y n, h => by
    simp only [segOk, Bool.and_eq_true] at h
    exact Fx.bounded_branch ctx _ (stmtsFx_bounded hW ctx plan y h.1)
      (stmtsFx_bounded hW ctx plan n h.2)
  | .annotate .., h | .ret .., h | .kernel .., h | .role .., h | .assertStatic .., h
  | .breakLoop, h | .continueLoop, h | .whileLoop .., h => by simp [segOk] at h

theorem stmtsFx_bounded {Ns : List Name} {W : Set Addr} (hW : localCells ⊆ W) (ctx : Worker)
    (plan : Ops.FillPlan) : ∀ ss : List Statement, segOkL ctx.allocs Ns ss = Bool.true →
      Fx.Bounded (RegionsIn Ns W) W Set.univ
        (stmtsFx ctx ss (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | [], _ => by simp only [stmtsFx]; exact Fx.bounded_ok _ _ _
  | s :: ss, h => by
    simp only [segOkL, Bool.and_eq_true] at h
    simp only [stmtsFx]
    exact Fx.bounded_seq (stmtFx_bounded hW ctx plan s h.1) (stmtsFx_bounded hW ctx plan ss h.2)
end

/-- The names `rankSeg` writes or allocates. -/
def rankSegNames : List Name :=
  [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx, `is_token_in_rank,
    `tokens_per_rank_per_thread]

/-- `rankSeg`, token loop `DL:127` included, is covered by the bound rules on the lowering's
records (kernel `decide`). -/
theorem genK22C_rankSeg_segOk (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    segOkL k22Allocs rankSegNames (rankSeg cfg clearCfg) = Bool.true := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> decide +kernel

/-- **Step 1, the rank segment's write bound** (`DL:122–145`, the token loop `DL:127` included).
Under `RankClearBarrier`, with the lowering's records and the per-thread library on `k22Plan`,
the segment writes only inside `W` and keeps `RegionsIn rankSegNames W`, for every `W` that
contains the thread-local cells. -/
theorem genK22C_rankSeg_bounded (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) {W : Set Addr} (hW : localCells ⊆ W) :
    Fx.Bounded (RegionsIn rankSegNames W) W Set.univ
      (stmtsFx ctx (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) :=
  stmtsFx_bounded hW ctx k22Plan _ (by rw [hctx]; exact genK22C_rankSeg_segOk cfg clearCfg h hr)

/-- UNSIGNED. The region form of the rank segment's writes for rank-CTA `bx`: thread-local cells,
the rank's `is_token_in_rank` buffer and the CTA's `tokens_per_rank_per_thread` buffer. -/
def k22RankSegW (rank : Rank) (bx : Nat) : Set Addr :=
  localCells ∪ {p | p.space = .global rank ∧ p.region = "is_token_in_rank"} ∪
    {p | p.space = .shared (Layout.layoutCta rank bx) ∧ p.region = "tokens_per_rank_per_thread"}

/-- UNSIGNED. The frame premise at the segment start: every region bound to a name of
`rankSegNames` is thread-local, the rank's `is_token_in_rank` buffer, or the CTA's
`tokens_per_rank_per_thread` buffer. -/
def k22RankSegFrame (rank : Rank) (bx : Nat) (f : Expr.Frame) : Prop :=
  ∀ n ∈ rankSegNames, ∀ r : Expr.Region, (n, Expr.Scalar.region r) ∈ f.names →
    (∃ c t, r.base.space = .local c t) ∨
    (r.base.space = .global rank ∧ r.base.region = "is_token_in_rank") ∨
    (r.base.space = .shared (Layout.layoutCta rank bx) ∧
      r.base.region = "tokens_per_rank_per_thread")

theorem k22RankSegFrame_regionsIn {rank : Rank} {bx : Nat} {f : Expr.Frame}
    (h : k22RankSegFrame rank bx f) : RegionsIn rankSegNames (k22RankSegW rank bx) f := by
  intro n hn r hm p ⟨hs, hreg⟩
  rcases h n hn r hm with ⟨c, t, hl⟩ | ⟨hl, hg⟩ | ⟨hl, hg⟩
  · exact .inl (.inl ⟨c, t, hs.trans hl⟩)
  · exact .inl (.inr ⟨hs.trans hl, hreg.trans hg⟩)
  · exact .inr ⟨hs.trans hl, hreg.trans hg⟩

/-- **Step 1 at the region form.** From a frame satisfying `k22RankSegFrame rank bx`, the rank
segment writes only thread-local cells, the rank's `is_token_in_rank` cells and the CTA's
`tokens_per_rank_per_thread` cells, and every successful run ends in a frame satisfying
`RegionsIn rankSegNames (k22RankSegW rank bx)`. -/
theorem genK22C_rankSeg_bounded_k22 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) (rank : Rank) (bx : Nat) (f : Expr.Frame)
    (hf : k22RankSegFrame rank bx f) :
    let F := stmtsFx ctx (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)
    F.writes f ⊆ k22RankSegW rank bx ∧
      ∀ g, F.run f = .ok g → RegionsIn rankSegNames (k22RankSegW rank bx) g := by
  obtain ⟨hw, -, hp⟩ := genK22C_rankSeg_bounded cfg clearCfg h hr ctx hctx
    (W := k22RankSegW rank bx) (fun _ hp => .inl (.inl hp)) f (k22RankSegFrame_regionsIn hf)
  exact ⟨hw, hp⟩

/-- **`DL:142`/`DL:145` at `k22φ`.** With `is_token_in_rank` bound to the dense `[N, numRanks]`
view at offset 0 of the rank's buffer, the store writes the `k22φ` image of the hand cell. -/
theorem genK22_dl142_k22φ (L : LayoutParams) (f : Expr.Frame) (rank : Rank) (t j N : Nat)
    (r : Expr.Region) (hn : f.names.lookup `is_token_in_rank = some (.region r))
    (hbase : r.base = ⟨.global rank, "is_token_in_rank", 0⟩)
    (hax : r.axes = Expr.denseAxes [N, L.numRanks])
    (hi : Expr.eval f (.ident `i) = .ok (.integer t))
    (hj : Expr.eval f (.ident `j) = .ok (.integer j)) (ht : t < N) (hjR : j < L.numRanks)
    (b : Bool) :
    Expr.stepWrites f (dl142Stmt b) = {k22φ L (Layout.isTokenInRankAddr rank t j)} := by
  rw [genK22_dl142_write f rank t j N L.numRanks r hn hax hi hj ht hjR b, k22φ_tok]
  simp [φView, hbase, Layout.isTokenInRankAddr]

/-- **`DL:143` at `k22φ`.** Under the premises of `genK22_dl143_write`, the increment writes the
`k22φ` image of the hand cell. -/
theorem genK22_dl143_k22φ (L : LayoutParams) (f : Expr.Frame) (rank : Rank) (bx tx col : Nat)
    (r : Expr.Region)
    (hn : f.names.lookup `tokens_per_rank_per_thread = some (.region r))
    (hbase : r.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", 0⟩)
    (hax : r.axes = Expr.denseAxes [256, 8])
    (htx : Expr.eval f (.ident `tx) = .ok (.integer tx))
    (hcol : Expr.eval f (.binary .sub (.ident `j) (sc `rank_begin_idx)) = .ok (.integer col))
    (htx' : tx < 256) (hc : col < 8) :
    Expr.stepWrites f dl143Stmt = {k22φ L (Layout.shRankAddr rank bx tx col)} := by
  rw [genK22_dl143_write f rank bx tx col r hn hbase hax htx hcol htx' hc, k22φ_shRank]

/-- The `k22φ` images of the hand cells of `DL:142–145` lie in the segment's region form. -/
theorem k22φ_tok_mem (L : LayoutParams) (rank : Rank) (bx t j : Nat) :
    k22φ L (Layout.isTokenInRankAddr rank t j) ∈ k22RankSegW rank bx := by
  rw [k22φ_tok]
  exact .inl (.inr ⟨rfl, rfl⟩)

theorem k22φ_shRank_mem (L : LayoutParams) (rank : Rank) (bx tx col : Nat) :
    k22φ L (Layout.shRankAddr rank bx tx col) ∈ k22RankSegW rank bx := by
  rw [k22φ_shRank, φSh_rank]
  exact .inr ⟨rfl, rfl⟩

/-! ## 17. Round 8: the frame-aware calculus and the cell-exact write clause (plan §6 steps 2–3)

Under `RankClearBarrier` (the barrier-inserted version), with `LoweredAllocs`' records. Step 1 of the
round-7 plan: `Fx.Framed P W R F` is `Fx.Bounded` plus a frame: every successful run leaves every
cell outside `W` unchanged. `Fx.framed_of_bounded` lifts a bound with a sound footprint
(`Fx.Sound.frame`; for statements `stmtFx_sound_lib` on `contractsSoundAt_threadLibraryAt`, whose
leaves are `stepFx_sound`, `allocFx_sound` and the fill contracts' `frame`), and `Fx.framed_step`
takes the leaf frame from `stepFx_sound` directly. The rules: `Fx.framed_seq`, `_iter`, `_cond`,
`_fail`, `_exists`, `_extend`, `_mono`, and `Fx.framed_scope`/`Fx.framed_loop`, whose invariant may
now depend on memory: it must only be stable under changes inside `W`.

Step 2: the carried facts. `K22Base` holds the offset-0 dense views of `is_token_in_rank` and
`tokens_per_rank_per_thread`, `tx`, and the values `L.rankBegin bx` and
`L.rankBegin bx + L.rankCount bx` of `rank_begin_idx[0]` and `rank_end_idx[0]`, whose regions lie
outside `W` (`K22Base.stable`, via `eval_sc_stable`/`eval_sc_congr`). The fine region calculus
`stmtFx_boundedL` (allocation premise `LocalAllocsIn`: only each name's own storage region must lie
in `W`, `Fx.bounded_allocLocalL` via `allocate_eq`) keeps the thread's scalars apart from those two
cells. Each binding gets its own scope invariant: `j` over `[rankBegin, rankBegin + rankCount)`
(`genK22_dl140_plan` via `serialPlan_unit`), `i` over `stridedTokens tx` (`genK22_tokenLoop_plan`).

Step 3: the write set `k22TokLoopW` is the storage regions of the thread's scalars and local buffer
(`k22LocalW`) plus the `k22φ` images of the hand block's stores (`k22TokW`, `k22ShW`).
`genK22_dl142_framed`/`genK22_dl143_framed` (cell-exact leaves, `DL:143`'s column from the carried
`rank_begin_idx[0]` via `eval_sub_int`), `genK22_dl141_framed`, `genK22_dl140_framed`,
`genK22_tokBody_framed`, `genK22_tokLoop_framed` and `genK22C_rankSeg_framed` (the whole segment
`DL:122–145`) bound it. `genK22_tokLoop_occWrite`/`genK22C_rankSeg_occWrite` give `OccSim`'s write
clause at `k22φ` and `k22Extra` (`k22TokLoopW_sub`, `local_mem_k22Extra`), given that the hand
block holds a store to every address of `k22HandRankStores`. Reads stay `Set.univ`. -/

/-- UNSIGNED helper. The frame-aware `Fx.Bounded`: also, every successful run leaves every cell
outside `W` unchanged. -/
def Fx.Framed (P : Expr.Frame → Prop) (W R : Set Addr) (F : Fx) : Prop :=
  ∀ f, P f → F.writes f ⊆ W ∧ F.reads f ⊆ R ∧
    ∀ g, F.run f = .ok g → P g ∧ ∀ p, p ∉ W → g.memory.cell p = f.memory.cell p

theorem Fx.Framed.bounded {P : Expr.Frame → Prop} {W R : Set Addr} {F : Fx}
    (h : Fx.Framed P W R F) : Fx.Bounded P W R F :=
  fun f hf => let ⟨hw, hr, hg⟩ := h f hf; ⟨hw, hr, fun g hgr => (hg g hgr).1⟩

/-- A bound plus a sound footprint is a frame-aware bound (`Fx.Sound.frame`). -/
theorem Fx.framed_of_bounded {P : Expr.Frame → Prop} {W R : Set Addr} {F : Fx} {c : Worker}
    (hB : Fx.Bounded P W R F) (hS : F.Sound c) : Fx.Framed P W R F := by
  intro f hf
  obtain ⟨hw, hr, hp⟩ := hB f hf
  exact ⟨hw, hr, fun g hg => ⟨hp g hg, fun p hp' => hS.frame f g hg p fun h => hp' (hw h)⟩⟩

theorem Fx.framed_mono {P : Expr.Frame → Prop} {W W' R R' : Set Addr} {F : Fx} (hW : W ⊆ W')
    (hR : R ⊆ R') (h : Fx.Framed P W R F) : Fx.Framed P W' R' F := by
  intro f hf
  obtain ⟨hw, hr, hg⟩ := h f hf
  exact ⟨hw.trans hW, hr.trans hR, fun g hgr =>
    ⟨(hg g hgr).1, fun p hp => (hg g hgr).2 p fun h => hp (hW h)⟩⟩

theorem Fx.framed_ok (P : Expr.Frame → Prop) (W R : Set Addr) : Fx.Framed P W R Fx.ok :=
  fun _ hf => ⟨fun _ h => h.elim, fun _ h => h.elim, fun _ hg => by
    cases hg; exact ⟨hf, fun _ _ => rfl⟩⟩

theorem Fx.framed_fail {P : Expr.Frame → Prop} {W R : Set Addr} (e : String) :
    Fx.Framed P W R (Fx.fail e) :=
  fun _ _ => ⟨fun _ h => h.elim, fun _ h => h.elim, fun _ hg => by cases hg⟩

theorem Fx.framed_seq {P : Expr.Frame → Prop} {W R : Set Addr} {a b : Fx}
    (ha : Fx.Framed P W R a) (hb : Fx.Framed P W R b) : Fx.Framed P W R (Fx.seq a b) := by
  intro f hf
  obtain ⟨haw, har, hap⟩ := ha f hf
  cases hrun : a.run f with
  | error e =>
    refine ⟨?_, ?_, fun g hg => ?_⟩
    · simp only [Fx.seq, hrun, Set.union_empty]; exact haw
    · simp only [Fx.seq, hrun, Set.union_empty]; exact har
    · simp [Fx.seq, hrun, bind, Except.bind] at hg
  | ok g₁ =>
    obtain ⟨hp1, hfr1⟩ := hap g₁ hrun
    obtain ⟨hbw, hbr, hbp⟩ := hb g₁ hp1
    refine ⟨?_, ?_, fun g hg => ?_⟩
    · simp only [Fx.seq, hrun]; exact Set.union_subset haw hbw
    · simp only [Fx.seq, hrun]; exact Set.union_subset har hbr
    · simp only [Fx.seq, hrun] at hg
      obtain ⟨hp2, hfr2⟩ := hbp g hg
      exact ⟨hp2, fun p hp => (hfr2 p hp).trans (hfr1 p hp)⟩

theorem Fx.framed_iter {β : Type} {P : Expr.Frame → Prop} {W R : Set Addr} {k : β → Fx} :
    ∀ xs : List β, (∀ x ∈ xs, Fx.Framed P W R (k x)) → Fx.Framed P W R (Fx.iter k xs)
  | [], _ => Fx.framed_ok P W R
  | x :: xs, hk => Fx.framed_seq (hk x (by simp))
      (Fx.framed_iter xs fun y hy => hk y (by simp [hy]))

/-- A computed value, then a continuation framed for every value the computation can return. -/
theorem Fx.framed_cond {α : Type} {P : Expr.Frame → Prop} {W : Set Addr}
    {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr} {k : α → Fx}
    (hk : ∀ f x, P f → g f = .ok x → Fx.Framed P W Set.univ (k x)) :
    Fx.Framed P W Set.univ (Fx.cond g G k) := by
  intro f hf
  cases hg : g f with
  | error e =>
    refine ⟨?_, fun _ _ => trivial, fun g' h => ?_⟩
    · simp only [Fx.cond, hg]; exact fun _ h => h.elim
    · simp [Fx.cond, hg, bind, Except.bind] at h
  | ok x =>
    obtain ⟨hw, -, hp⟩ := hk f x hf hg f hf
    refine ⟨?_, fun _ _ => trivial, fun g' h => hp g' ?_⟩
    · simp only [Fx.cond, hg]; exact hw
    · simpa [Fx.cond, hg, bind, Except.bind] using h

/-- **The scope rule, frame-aware.** The invariant `P` may now depend on memory: it must only be
stable under changes inside `W`, which the body's frame guarantees. -/
theorem Fx.framed_scope {P Q : Expr.Frame → Prop} {W R : Set Addr}
    {bs : List (Name × Expr.Scalar)} {body : Fx}
    (hP : ∀ f (σ : DistState), P f → (∀ p, p ∉ W → σ.cell p = f.memory.cell p) →
      P { f with memory := σ })
    (hQ : ∀ f, P f → Q { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed })
    (hb : Fx.Framed Q W R body) : Fx.Framed P W R (Fx.scope bs body) := by
  intro f hf
  obtain ⟨hbw, hbr, hbp⟩ := hb _ (hQ f hf)
  refine ⟨hbw, hbr, fun g hg => ?_⟩
  simp only [Fx.scope, iteration] at hg
  obtain ⟨after, ha, hg⟩ := Expr.bind_ok hg
  cases hg
  obtain ⟨-, hfr⟩ := hbp after ha
  exact ⟨hP f _ hf hfr, hfr⟩

/-- **The loop rule, frame-aware**, with a per-binding body invariant `Q b`. -/
theorem Fx.framed_loop {P : Expr.Frame → Prop} {Q : List (Name × Expr.Scalar) → Expr.Frame → Prop}
    {W : Set Addr} (ctx : Worker) (lib : Ops.Library) {bs : List Name} {iter : Name}
    {args : List Argument} {code : List Statement} {l : LoopForm}
    (hl : (Statement.loop bs iter args code).loopForm = .ok l)
    (hP : ∀ f (σ : DistState), P f → (∀ p, p ∉ W → σ.cell p = f.memory.cell p) →
      P { f with memory := σ })
    (hplan : ∀ f plan, P f → loopPlan f l = .ok plan → ∀ b ∈ plan, ∀ f', P f' →
      Q b { f' with names := b ++ f'.names, fixed := b.map Prod.fst ++ f'.fixed })
    (hb : ∀ b, Fx.Framed (Q b) W Set.univ (stmtsFx ctx code lib)) :
    Fx.Framed P W Set.univ (stmtFx ctx (.loop bs iter args code) lib) := by
  simp only [stmtFx]
  split
  · rename_i l' hl'
    rw [hl] at hl'
    cases hl'
    exact Fx.framed_cond fun f plan hf hp => Fx.framed_iter plan fun b hb' =>
      Fx.framed_scope hP (hplan f plan hf hp b hb') (hb b)
  · rename_i e he
    rw [hl] at he
    cases he

theorem Fx.framed_stmts {P : Expr.Frame → Prop} {W R : Set Addr} (ctx : Worker) (lib : Ops.Library) :
    ∀ ss : List Statement, (∀ s ∈ ss, Fx.Framed P W R (stmtFx ctx s lib)) →
      Fx.Framed P W R (stmtsFx ctx ss lib)
  | [], _ => by simp only [stmtsFx]; exact Fx.framed_ok P W R
  | s :: ss, h => by
    simp only [stmtsFx]
    exact Fx.framed_seq (h s (by simp)) (Fx.framed_stmts ctx lib ss fun t ht => h t (by simp [ht]))

/-! ### Evaluation helpers -/

open private lookupView read from VeriTile.TileLang.DSL.Expr in
theorem eval_sc_congr {f g : Expr.Frame} {n : Name} (hl : g.names.lookup n = f.names.lookup n)
    (hm : g.memory = f.memory) (hfl : g.floats = f.floats) :
    Expr.eval g (sc n) = Expr.eval f (sc n) := by
  obtain ⟨gm, gn, gx, gf⟩ := g
  obtain ⟨fm, fn, fx, ff⟩ := f
  simp only at hl hm hfl
  subst hm hfl
  simp only [sc, Expr.eval]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
  have hs : ∀ (m : DistState) (ns : List (Name × Expr.Scalar)) (xs : List Name) (fl : Option Expr.Floats),
      Expr.subscripts ⟨m, ns, xs, fl⟩ [.atIndex (.integer 0)] = .ok [.point 0] := by
    intro m ns xs fl
    simp [Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  simp only [hl, hs, bind, Except.bind]
  split
  · rfl
  · rename_i r _
    split
    · rfl
    · unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
      unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.floats
      rfl

theorem eval_ident {f : Expr.Frame} {n : Name} {x : Expr.Scalar} (h : f.names.lookup n = some x) :
    Expr.eval f (.ident n) = .ok x := by
  simp [Expr.eval, h, pure, Except.pure]

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_sub_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hr : -2^31 ≤ a - b ∧ a - b < 2^31) :
    Expr.eval f (.binary .sub x y) = .ok (.integer (a - b)) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.binary
  simp only
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.signed
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.int32
  simp [pure, Except.pure]
  rw [if_pos (by omega)]
  rfl

/-- A step keeps the fixed names and the float layer. -/
theorem step_fields {f g : Expr.Frame} {s : Statement} (h : Expr.step f s = .ok g) :
    g.fixed = f.fixed ∧ g.floats = f.floats := by
  obtain ⟨ns, w, rfl, -⟩ := (Expr.step_congr f f.memory s (fun _ _ => rfl)).2.2 g h
  exact ⟨rfl, rfl⟩

open private assign from VeriTile.TileLang.DSL.Expr in
/-- An indexed update keeps the names. -/
theorem step_update_names {f g : Expr.Frame} {n : Name} {cs : List Index} {op : Binary} {x : Value}
    (h : Expr.step f (.update (.index n cs) op x) = .ok g) : g.names = f.names := by
  simp only [Expr.step] at h
  repeat' (first | (obtain ⟨_, -, h⟩ := Expr.bind_ok h) | split at h)
  all_goals (try simp only at h)
  all_goals (try cases h)
  all_goals rfl

/-- **The leaf rule, frame-aware** (`stepFx_sound.frame`): an expression step whose writes lie in
`W`, with an invariant kept whenever the step changes no cell outside `W`. -/
theorem Fx.framed_step {P : Expr.Frame → Prop} {W : Set Addr} (c : Worker) {s : Statement}
    (hw : ∀ f, P f → Expr.stepWrites f s ⊆ W)
    (hp : ∀ f g, P f → Expr.step f s = .ok g →
      (∀ p, p ∉ W → g.memory.cell p = f.memory.cell p) → P g) :
    Fx.Framed P W Set.univ (stepFx s) := by
  intro f hf
  refine ⟨hw f hf, fun _ _ => trivial, fun g hg => ?_⟩
  have hfr : ∀ p, p ∉ W → g.memory.cell p = f.memory.cell p :=
    fun p hp' => (stepFx_sound c s).frame f g hg p fun h => hp' (hw f hf h)
  exact ⟨hp f g hf hg hfr, hfr⟩

/-- `sc n` evaluates alike in a frame with the same binding of `n`, the same float layer and the
same cells outside `W`, when the region bound to `n` lies outside `W`. -/
theorem eval_sc_stable {f g : Expr.Frame} {n : Name} {r : Expr.Region} {W : Set Addr}
    (hl : f.names.lookup n = some (.region r)) (hW : ∀ p ∈ regionSet r, p ∉ W)
    (hln : g.names.lookup n = f.names.lookup n) (hfl : g.floats = f.floats)
    (hm : ∀ p, p ∉ W → g.memory.cell p = f.memory.cell p) :
    Expr.eval g (sc n) = Expr.eval f (sc n) := by
  rw [eval_sc_congr (f := { f with memory := g.memory }) hln rfl hfl]
  refine (Expr.eval_congr f g.memory (sc n) fun p hp => ?_).1
  have hp2 : p ∈ Expr.indexCell f n [.atIndex (.integer 0)] := by
    simpa [sc, Expr.evalReads, Expr.indexReads] using hp
  obtain ⟨r', hl', hp'⟩ := indexCell_region hp2
  rw [hl] at hl'
  cases hl'
  exact (hm p (hW p hp')).symm

/-- UNSIGNED helper. The facts the rank segment's token loop needs at every frame it reaches:
offset-0 dense views of `is_token_in_rank` and `tokens_per_rank_per_thread`, the thread index, and
the cells `rank_begin_idx[0]` and `rank_end_idx[0]`, which lie outside `W` and hold the hand
model's rank range. -/
structure K22Base (L : LayoutParams) (rank : Rank) (bx tx : Nat) (W : Set Addr) (f : Expr.Frame) :
    Prop where
  tok : ∃ r, f.names.lookup `is_token_in_rank = some (.region r) ∧
    r.base = ⟨.global rank, "is_token_in_rank", 0⟩ ∧
    r.axes = Expr.denseAxes [L.numTokens, L.numRanks]
  sh : ∃ r, f.names.lookup `tokens_per_rank_per_thread = some (.region r) ∧
    r.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_rank_per_thread", 0⟩ ∧
    r.axes = Expr.denseAxes [256, 8]
  tx : f.names.lookup `tx = some (.integer tx)
  rb : ∃ r, f.names.lookup `rank_begin_idx = some (.region r) ∧ (∀ p ∈ regionSet r, p ∉ W) ∧
    Expr.eval f (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx))
  re : ∃ r, f.names.lookup `rank_end_idx = some (.region r) ∧ (∀ p ∈ regionSet r, p ∉ W) ∧
    Expr.eval f (sc `rank_end_idx) = .ok (.integer (L.rankBegin bx + L.rankCount bx))

/-- The names `K22Base` reads. -/
def k22BaseNames : List Name :=
  [`is_token_in_rank, `tokens_per_rank_per_thread, `tx, `rank_begin_idx, `rank_end_idx]

/-- `K22Base` survives every change that keeps its names' bindings, the float layer and the cells
outside `W`. -/
theorem K22Base.stable {L : LayoutParams} {rank : Rank} {bx tx : Nat} {W : Set Addr}
    {f g : Expr.Frame} (h : K22Base L rank bx tx W f)
    (hn : ∀ n ∈ k22BaseNames, g.names.lookup n = f.names.lookup n) (hfl : g.floats = f.floats)
    (hm : ∀ p, p ∉ W → g.memory.cell p = f.memory.cell p) : K22Base L rank bx tx W g := by
  obtain ⟨⟨r1, h1, h1'⟩, ⟨r2, h2, h2'⟩, h3, ⟨r4, h4, h4w, h4e⟩, ⟨r5, h5, h5w, h5e⟩⟩ := h
  refine ⟨⟨r1, ?_, h1'⟩, ⟨r2, ?_, h2'⟩, ?_, ⟨r4, ?_, h4w, ?_⟩, ⟨r5, ?_, h5w, ?_⟩⟩
  · rw [hn _ (by simp [k22BaseNames]), h1]
  · rw [hn _ (by simp [k22BaseNames]), h2]
  · rw [hn _ (by simp [k22BaseNames]), h3]
  · rw [hn _ (by simp [k22BaseNames]), h4]
  · rw [eval_sc_stable h4 h4w (hn _ (by simp [k22BaseNames])) hfl hm, h4e]
  · rw [hn _ (by simp [k22BaseNames]), h5]
  · rw [eval_sc_stable h5 h5w (hn _ (by simp [k22BaseNames])) hfl hm, h5e]

/-- The hand block's `is_token_in_rank` stores of token `t`, under `k22φ`. -/
def k22TokW (L : LayoutParams) (rank : Rank) (bx t : Nat) : Set Addr :=
  {p | ∃ col, col < L.rankCount bx ∧
    p = k22φ L (Layout.isTokenInRankAddr rank t (L.rankBegin bx + col))}

/-- The hand block's `tokens_per_rank_per_thread` stores of thread `tx`, under `k22φ`. -/
def k22ShW (L : LayoutParams) (rank : Rank) (bx tx : Nat) : Set Addr :=
  {p | ∃ col, col < L.rankCount bx ∧ p = k22φ L (Layout.shRankAddr rank bx tx col)}

/-- The body invariant of `DL:140` at column `col`. -/
def K22ColInv (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (f : Expr.Frame) : Prop :=
  K22Base L rank bx tx W f ∧ f.names.lookup `i = some (.integer t) ∧
    f.names.lookup `j = some (.integer ((L.rankBegin bx + col : Nat) : Int))

theorem K22ColInv.step {L : LayoutParams} {rank : Rank} {bx tx t col : Nat} {W V : Set Addr}
    (hV : V ⊆ W) {f g : Expr.Frame} {s : Statement} (h : K22ColInv L rank bx tx t col W f)
    (hs : Expr.step f s = .ok g) (hnames : g.names = f.names)
    (hm : ∀ p, p ∉ V → g.memory.cell p = f.memory.cell p) : K22ColInv L rank bx tx t col W g := by
  obtain ⟨hb, hi, hj⟩ := h
  refine ⟨hb.stable (fun n _ => by rw [hnames]) (step_fields hs).2
    (fun p hp => hm p fun h => hp (hV h)), by rw [hnames]; exact hi, by rw [hnames]; exact hj⟩


theorem Fx.framed_exists {ι : Type} {C : ι → Prop} {P : ι → Expr.Frame → Prop} {W R : Set Addr}
    {F : Fx} (h : ∀ i, C i → Fx.Framed (P i) W R F) :
    Fx.Framed (fun f => ∃ i, C i ∧ P i f) W R F := by
  rintro f ⟨i, hi, hf⟩
  obtain ⟨hw, hr, hg⟩ := h i hi f hf
  exact ⟨hw, hr, fun g hgr => ⟨⟨i, hi, (hg g hgr).1⟩, (hg g hgr).2⟩⟩

/-- **`DL:142`/`DL:145`, cell-exact.** At column `col`, the store writes the `k22φ` image of the hand
store `isTokenInRankAddr rank t (rankBegin + col)`. -/
theorem genK22_dl142_framed (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (ht : t < L.numTokens) (hcol : col < L.rankCount bx)
    (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) (b : Bool) :
    Fx.Framed (K22ColInv L rank bx tx t col W) (k22TokW L rank bx t ∪ k22ShW L rank bx tx)
      Set.univ (stepFx (dl142Stmt b)) := by
  refine Fx.framed_step c (fun f hf => ?_) (fun f g hf hg hm => ?_)
  · obtain ⟨⟨⟨r, hn, hbase, hax⟩, -, -, -, -⟩, hi, hj⟩ := hf
    rw [genK22_dl142_k22φ L f rank t (L.rankBegin bx + col) L.numTokens r hn hbase hax
      (eval_ident hi) (eval_ident hj) ht (L.rankBegin_add_lt_numRanks hcol) b]
    intro p hp
    rw [Set.mem_singleton_iff] at hp
    subst hp
    exact .inl ⟨col, hcol, rfl⟩
  · exact hf.step hV hg (step_store_names hg) hm

/-- **`DL:143`, cell-exact.** At column `col`, the increment writes the `k22φ` image of the hand
store `shRankAddr rank bx tx col`; `j - rank_begin_idx[0]` evaluates to `col` from the carried
`rank_begin_idx[0]`. -/
theorem genK22_dl143_framed (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (hcol : col < L.rankCount bx)
    (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (K22ColInv L rank bx tx t col W) (k22TokW L rank bx t ∪ k22ShW L rank bx tx)
      Set.univ (stepFx dl143Stmt) := by
  refine Fx.framed_step c (fun f hf => ?_) (fun f g hf hg hm => ?_)
  · obtain ⟨⟨-, ⟨r, hn, hbase, hax⟩, htxl, ⟨r4, h4, -, h4e⟩, -⟩, -, hj⟩ := hf
    have hc8 : col < 8 := lt_of_lt_of_le hcol ((L.rankCount_le_ranksPerSM bx).trans h8)
    have hsub := eval_sub_int (eval_ident hj) h4e (by push_cast; omega)
    have hcol' : Expr.eval f (.binary .sub (.ident `j) (sc `rank_begin_idx)) =
        .ok (.integer (col : Int)) := by
      rw [hsub]; congr 2; push_cast; ring
    rw [genK22_dl143_k22φ L f rank bx tx col r hn hbase hax (eval_ident htxl) hcol' htx hc8]
    intro p hp
    rw [Set.mem_singleton_iff] at hp
    subst hp
    exact .inr ⟨col, hcol, rfl⟩
  · exact hf.step hV hg (step_update_names hg) hm

/-- **`DL:141`, cell-exact**: the branch writes only the images of its column's hand stores. -/
theorem genK22_dl141_framed (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hcol : col < L.rankCount bx)
    (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (K22ColInv L rank bx tx t col W) (k22TokW L rank bx t ∪ k22ShW L rank bx tx)
      Set.univ
      (stmtFx c (.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]) lib) := by
  simp only [stmtFx]
  refine Fx.framed_cond fun f x hf hx => ?_
  clear hx hf
  cases x
  case boolean b =>
    cases b
    · exact Fx.framed_stmts c lib _ fun s hs => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
        subst hs
        exact genK22_dl142_framed L rank bx tx t col W c ht hcol hV _
    · exact Fx.framed_stmts c lib _ fun s hs => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
        rcases hs with rfl | rfl
        · exact genK22_dl142_framed L rank bx tx t col W c ht hcol hV _
        · exact genK22_dl143_framed L rank bx tx t col W c htx h8 hcol hV
  all_goals exact Fx.framed_fail _

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The symbolic run of `DL:140`'s header** from the carried `rank_begin_idx[0]` and
`rank_end_idx[0]`: the plan binds `j` to `rankBegin + k` for `k < rankCount`. -/
theorem genK22_dl140_plan {f : Expr.Frame} {lo n : Nat} (hj : f.fixed.contains `j = Bool.false)
    (hb : Expr.eval f (sc `rank_begin_idx) = .ok (.integer lo))
    (he : Expr.eval f (sc `rank_end_idx) = .ok (.integer ((lo : Int) + n)))
    (body : List Statement) :
    loopPlan f ⟨.serial, [⟨`j, sc `rank_begin_idx, sc `rank_end_idx, .integer 1⟩], body⟩ =
      .ok ((List.range n).map fun k => [(`j, Expr.Scalar.integer ((lo + k : Nat) : Int))]) := by
  unfold loopPlan
  simp only [sc] at hb he
  have hs : intBound f (sc `rank_begin_idx) = .ok (lo : Int) := by
    simp [intBound, sc, hb, bind, Except.bind, pure, Except.pure]
  have he' : intBound f (sc `rank_end_idx) = .ok ((lo : Int) + n) := by
    simp [intBound, sc, he, bind, Except.bind, pure, Except.pure]
  have h1 : intBound f (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  rw [serialPlan_unit _ _ _ _ _ _ _ hj hs he' h1 body]
  have hn : ((lo : Int) + n - lo).toNat = n := by omega
  rw [hn]
  have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
      List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
  simp [key]


/-- The `DL:140` statement as `genK22C_dl140_shape` gives it. -/
def dl140Stmt : Statement :=
  .loop [`j] `T.serial [.pos (sc `rank_begin_idx), .pos (sc `rank_end_idx)]
    [.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]]

/-- The header of `DL:140`. -/
theorem dl140_loopForm : dl140Stmt.loopForm =
      .ok ⟨.serial, [⟨`j, sc `rank_begin_idx, sc `rank_end_idx, .integer 1⟩],
        [.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]]⟩ := rfl

theorem lookup_cons_ne {n m : Name} {x : Expr.Scalar} {l : List (Name × Expr.Scalar)}
    (h : (n == m) = Bool.false) : ((m, x) :: l).lookup n = l.lookup n := by
  simp [List.lookup, h]

/-- **`DL:140–145`, cell-exact (step 3 for one token).** For token `t` of thread `tx` in rank
CTA `bx`, from every frame with the carried facts (`K22Base`), `i` bound to `t` and `j` free,
the `DL:140` loop writes only the `k22φ` images of the hand block's stores
`isTokenInRankAddr rank t (rankBegin + col)` and `shRankAddr rank bx tx col` (`col < rankCount`),
leaves every other cell unchanged and keeps the facts. -/
theorem genK22_dl140_framed (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (fun f => K22Base L rank bx tx W f ∧ f.names.lookup `i = some (.integer t) ∧
        f.fixed.contains `j = Bool.false)
      (k22TokW L rank bx t ∪ k22ShW L rank bx tx) Set.univ (stmtFx c dl140Stmt lib) := by
  refine Fx.framed_loop (Q := fun b f => ∃ col, (col < L.rankCount bx ∧
      b = [(`j, Expr.Scalar.integer ((L.rankBegin bx + col : Nat) : Int))]) ∧
        K22ColInv L rank bx tx t col W f)
    c lib dl140_loopForm (fun f σ hf hm => ?_) (fun f plan hf hp b hb f' hf' => ?_) (fun b => ?_)
  · obtain ⟨hb, hi, hj⟩ := hf
    exact ⟨hb.stable (fun _ _ => rfl) rfl (fun p hp => hm p fun h => hp (hV h)), hi, hj⟩
  · obtain ⟨⟨_, _, _, ⟨r4, h4, -, h4e⟩, ⟨r5, h5, -, h5e⟩⟩, -, hjf⟩ := hf
    rw [genK22_dl140_plan hjf h4e h5e] at hp
    cases hp
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hb
    rw [List.mem_range] at hk
    obtain ⟨hb', hi', -⟩ := hf'
    refine ⟨k, ⟨hk, rfl⟩, hb'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · exact (lookup_cons_ne (by decide)).trans hi'
    · simp
  · simp only [stmtsFx]
    refine Fx.framed_seq (Fx.framed_exists fun col hc => ?_) (Fx.framed_ok _ _ _)
    exact genK22_dl141_framed L rank bx tx t col W c lib ht htx h8 hc.1 hV



open private region_base from VeriTile.TileLang.Exec.Footprint in
/-- A successful allocation prepends one binding, of the allocated name to a region at its
storage address. -/
theorem allocate_eq (c : Worker) (f g : Expr.Frame) (a : Allocation)
    (h : allocate c.storage c.cta f a c.tid c.consts = .ok g) :
    ∃ r, g = { f with names := (a.name, .region r) :: f.names, fixed := a.name :: f.fixed } ∧
      r.base = { a.addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage a.name⟩ } := by
  unfold allocate at h
  simp only at h
  split at h
  all_goals try split_ifs at h
  all_goals
    obtain ⟨sd, hsd, h⟩ := Expr.bind_ok h
    try cases hsd
  all_goals
    obtain ⟨r, hr, h⟩ := Expr.bind_ok h
    cases h
  all_goals exact ⟨r, rfl, region_base hr⟩

/-- UNSIGNED helper. The allocation premise of the fine bound: the thread-local cells of each
name's storage region lie in `W`. -/
def LocalAllocsIn (storage : Name → String) (Ns : List Name) (W : Set Addr) : Prop :=
  ∀ n ∈ Ns, ∀ p : Addr, (∃ c t, p.space = .local c t) → p.region = ⟨storage n⟩ → p ∈ W

/-- A thread-local allocation binds a region in its own storage region. -/
theorem Fx.bounded_allocLocalL {Ns : List Name} {W : Set Addr} (c : Worker)
    (hW : LocalAllocsIn c.storage Ns W) (a : Allocation) (ha : threadLocalForm a.form = Bool.true) :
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
    refine hW _ hm p ⟨c.cta, c.tid.getD 0, ?_⟩ hreg
    rw [hs]
    obtain ⟨n, form⟩ := a
    cases form <;> simp_all [threadLocalForm, Allocation.addr, AllocForm.space]
  · exact hf m hm r' hmem

theorem stmtFx_boundedL_assign {Ns : List Name} {W : Set Addr} (ctx : Worker) (hW : LocalAllocsIn ctx.storage Ns W)
    (lib : Ops.Library) (dst : Place) (x : Value)
    (h : segOk ctx.allocs Ns (.assign dst x) = Bool.true) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (stmtFx ctx (.assign dst x) lib) := by
  rcases dst with n | ⟨n, cs⟩ | _
  · cases x
    case call callee args =>
      simp only [segOk] at h
      simp only [stmtFx]
      split
      · rename_i a ha
        rw [ha] at h
        exact Fx.bounded_allocLocalL ctx hW a h
      · exact Fx.bounded_assignVar
    all_goals exact Fx.bounded_assignVar
  · simp only [segOk, List.contains_iff_mem] at h
    exact Fx.bounded_regionStore h
  · simp [segOk] at h

mutual
/-- `stmtFx_bounded` with the allocation premise `LocalAllocsIn`: only the thread-local cells of
the written names' own storage regions need lie in `W`. -/
theorem stmtFx_boundedL {Ns : List Name} {W : Set Addr} (ctx : Worker) (hW : LocalAllocsIn ctx.storage Ns W)
    (plan : Ops.FillPlan) : ∀ s : Statement, segOk ctx.allocs Ns s = Bool.true →
      Fx.Bounded (RegionsIn Ns W) W Set.univ
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | .assign dst x, h => stmtFx_boundedL_assign ctx hW _ dst x h
  | .update dst op x, h => by
    rcases dst with n | ⟨n, cs⟩ | _
    · simp [segOk] at h
    · simp only [segOk, List.contains_iff_mem] at h
      exact Fx.bounded_regionUpdate h
    · simp [segOk] at h
  | .invoke f args, h => by
    simp only [segOk] at h
    split at h
    · rename_i n hc
      rw [clearTarget?_eq hc]
      simp only [List.contains_iff_mem] at h
      exact Fx.bounded_clear ctx plan h
    · cases h
  | .loop bs iter args code, h =>
    Fx.bounded_loop ctx _ (stmtsFx_boundedL ctx hW plan code (by simpa [segOk] using h))
  | .branch c y n, h => by
    simp only [segOk, Bool.and_eq_true] at h
    exact Fx.bounded_branch ctx _ (stmtsFx_boundedL ctx hW plan y h.1)
      (stmtsFx_boundedL ctx hW plan n h.2)
  | .annotate .., h | .ret .., h | .kernel .., h | .role .., h | .assertStatic .., h
  | .breakLoop, h | .continueLoop, h | .whileLoop .., h => by simp [segOk] at h

theorem stmtsFx_boundedL {Ns : List Name} {W : Set Addr} (ctx : Worker) (hW : LocalAllocsIn ctx.storage Ns W)
    (plan : Ops.FillPlan) : ∀ ss : List Statement, segOkL ctx.allocs Ns ss = Bool.true →
      Fx.Bounded (RegionsIn Ns W) W Set.univ
        (stmtsFx ctx ss (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | [], _ => by simp only [stmtsFx]; exact Fx.bounded_ok _ _ _
  | s :: ss, h => by
    simp only [segOkL, Bool.and_eq_true] at h
    simp only [stmtsFx]
    exact Fx.bounded_seq (stmtFx_boundedL ctx hW plan s h.1) (stmtsFx_boundedL ctx hW plan ss h.2)
end


theorem Fx.framed_extend {P Q : Expr.Frame → Prop} {W R : Set Addr} {F : Fx}
    (h : Fx.Framed P W R F)
    (hq : ∀ f g, P f → Q f → F.run f = .ok g →
      (∀ p, p ∉ W → g.memory.cell p = f.memory.cell p) → Q g) :
    Fx.Framed (fun f => P f ∧ Q f) W R F := by
  rintro f ⟨hp, hqf⟩
  obtain ⟨hw, hr, hg⟩ := h f hp
  exact ⟨hw, hr, fun g hgr =>
    ⟨⟨(hg g hgr).1, hq f g hp hqf hgr (hg g hgr).2⟩, (hg g hgr).2⟩⟩

theorem iter_scope_fields (body : Fx) : ∀ (plan : List (List (Name × Expr.Scalar))) (f g : Expr.Frame),
    (Fx.iter (fun b => Fx.scope b body) plan).run f = .ok g →
      g.names = f.names ∧ g.fixed = f.fixed ∧ g.floats = f.floats
  | [], f, g, h => by cases h; exact ⟨rfl, rfl, rfl⟩
  | b :: plan, f, g, h => by
    simp only [Fx.iter, Fx.seq] at h
    obtain ⟨g₁, h₁, h⟩ := Expr.bind_ok h
    simp only [Fx.scope, iteration] at h₁
    obtain ⟨after, -, h₁⟩ := Expr.bind_ok h₁
    cases h₁
    exact iter_scope_fields body plan { f with memory := after.memory } g h

/-- A loop keeps the names, the fixed names and the float layer: only memory escapes. -/
theorem loop_fields (c : Worker) (lib : Ops.Library) {bs : List Name} {iter : Name}
    {args : List Argument} {code : List Statement} {f g : Expr.Frame}
    (h : (stmtFx c (.loop bs iter args code) lib).run f = .ok g) :
    g.names = f.names ∧ g.fixed = f.fixed ∧ g.floats = f.floats := by
  simp only [stmtFx] at h
  split at h
  · simp only [Fx.cond] at h
    obtain ⟨plan, -, h⟩ := Expr.bind_ok h
    exact iter_scope_fields _ plan f g h
  · cases h

/-- A `T.clear` keeps the names, the fixed names and the float layer. -/
theorem invoke_fields (c : Worker) (s : Statement) (lib : Ops.Library) {f g : Expr.Frame}
    (h : (invokeFx c s lib).run f = .ok g) :
    g.names = f.names ∧ g.fixed = f.fixed ∧ g.floats = f.floats := by
  simp only [invokeFx, applyContract] at h
  obtain ⟨k, -, h⟩ := Expr.bind_ok h
  split at h <;> cases h
  exact ⟨rfl, rfl, rfl⟩

/-- UNSIGNED helper. The token-loop body's carried facts for token `t`. -/
def K22TokInv (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr) (f : Expr.Frame) :
    Prop :=
  K22Base L rank bx tx W f ∧ f.names.lookup `i = some (.integer t) ∧
    f.fixed.contains `j = Bool.false

theorem K22TokInv.stable {L : LayoutParams} {rank : Rank} {bx tx t : Nat} {W : Set Addr}
    {f g : Expr.Frame} (h : K22TokInv L rank bx tx t W f)
    (hn : ∀ n ∈ `i :: k22BaseNames, g.names.lookup n = f.names.lookup n)
    (hj : g.fixed.contains `j = f.fixed.contains `j) (hfl : g.floats = f.floats)
    (hm : ∀ p, p ∉ W → g.memory.cell p = f.memory.cell p) : K22TokInv L rank bx tx t W g :=
  ⟨h.1.stable (fun n hn' => hn n (List.mem_cons_of_mem _ hn')) hfl hm,
    by rw [hn _ (List.mem_cons_self ..)]; exact h.2.1, by rw [hj]; exact h.2.2⟩

/-- The names the token-loop body writes or allocates before `DL:140`. -/
def k22TokNames : List Name := [`is_in_rank, `expert_idx, `rank_idx]

/-- The thread-local storage regions of the rank segment's scalars and local buffer. -/
def k22LocalW (storage : Name → String) : Set Addr :=
  {p | (∃ c t, p.space = .local c t) ∧
    ∃ n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx], p.region = ⟨storage n⟩}

theorem k22LocalW_allocs (storage : Name → String) {W : Set Addr} (hW : k22LocalW storage ⊆ W) :
    LocalAllocsIn storage k22TokNames W := by
  intro n hn p hp hr
  apply hW
  refine ⟨hp, n, ?_, hr⟩
  simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hn ⊢
  rcases hn with rfl | rfl | rfl <;> simp

/-- The token-loop statement `DL:127` of `rankSeg`. -/
def tokLoop : Statement := ((rankSeg ⟨Bool.true, Bool.true⟩ {})[4]?).getD .breakLoop

/-- The body of `DL:127` before `DL:140`: the `is_in_rank` allocation, its `T.clear` and the
`DL:131` loop. -/
def tokA : List Statement := (loopBody tokLoop).take 3

theorem tokLoop_eq : tokLoop = .loop [`i] `T.serial
    [.pos (.ident `tx), .pos (.ident `num_tokens), .pos (.ident `threads)] (tokA ++ [dl140Stmt]) := by
  rfl

theorem genK22C_rankSeg_tokLoop (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    (rankSeg cfg clearCfg)[4]? = some tokLoop := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> rfl

theorem tokA_segOk : ∀ s ∈ tokA, segOk k22Allocs k22TokNames s = Bool.true := by
  decide +kernel

/-- The `DL:131` loop's statements. -/
def topkBody : List Statement := loopBody ((tokA[2]?).getD .breakLoop)

/-- The allocation record of `is_in_rank`. -/
def isInRankAlloc : Allocation := ⟨`is_in_rank, .local (.list [.ident `ranks_per_sm]) (.string "int32")⟩

theorem tokA_eq : tokA =
    [.assign (.variable `is_in_rank)
        (.call `T.alloc_local [.pos (.list [.ident `ranks_per_sm]), .pos (.string "int32")]),
      .invoke `T.clear [.pos (.ident `is_in_rank)],
      .loop [`j] `T.serial [.pos (.ident `num_topk)] topkBody] := rfl

theorem Fx.framed_swap {P Q : Expr.Frame → Prop} {W R : Set Addr} {F : Fx}
    (h : Fx.Framed (fun f => P f ∧ Q f) W R F) : Fx.Framed (fun f => Q f ∧ P f) W R F := by
  rintro f ⟨hq, hp⟩
  obtain ⟨hw, hr, hg⟩ := h f ⟨hp, hq⟩
  exact ⟨hw, hr, fun g hgr => ⟨⟨(hg g hgr).1.2, (hg g hgr).1.1⟩, (hg g hgr).2⟩⟩

/-- The token-loop body's invariant for token `t`. -/
def K22BodyInv (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr) (f : Expr.Frame) :
    Prop :=
  K22TokInv L rank bx tx t W f ∧ RegionsIn k22TokNames W f

/-- **The token-loop body for token `t`, cell-exact, for every `W` holding the body names' local
regions** (round 23: `genK22_tokBody_framedEach` with `k22LocalW ⊆ W` relaxed to
`LocalAllocsIn c.storage k22TokNames W`, so that `W` may leave out the rank head's scalars). -/
theorem genK22_tokBody_framedEachA (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (ht : t < L.numTokens) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hA : LocalAllocsIn c.storage k22TokNames W) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    ∀ s ∈ tokA ++ [dl140Stmt], Fx.Framed (K22BodyInv L rank bx tx t W) W Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  have hk := contractsSoundAt_threadLibraryAt c plan
  intro s hs
  rcases List.mem_append.1 hs with hs | hs
  · have hseg := tokA_segOk s hs
    rw [← hctx] at hseg
    have hb := Fx.framed_of_bounded (stmtFx_boundedL c hA plan s hseg)
      (stmtFx_sound_lib c hk ha s)
    refine Fx.framed_swap (Fx.framed_extend hb fun f g _ hq hg hm => ?_)
    rw [tokA_eq] at hs
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl
    · have hfind : c.allocs.find? (·.name == `is_in_rank) = some isInRankAlloc := by
        rw [hctx]; rfl
      simp only [stmtFx, hfind] at hg
      obtain ⟨r, rfl, -⟩ := allocate_eq c f g isInRankAlloc hg
      refine hq.stable (fun n hn => ?_) ?_ rfl hm
      · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
      · simp [isInRankAlloc]
    · obtain ⟨hn, hx, hfl⟩ := invoke_fields c _ _ hg
      exact hq.stable (fun n _ => by rw [hn]) (by rw [hx]) hfl hm
    · obtain ⟨hn, hx, hfl⟩ := loop_fields c _ hg
      exact hq.stable (fun n _ => by rw [hn]) (by rw [hx]) hfl hm
  · simp only [List.mem_singleton] at hs
    subst hs
    refine Fx.framed_extend
      (Fx.framed_mono hV le_rfl (genK22_dl140_framed L rank bx tx t W c _ ht htx h8 hV))
      fun f g _ hr hg _ => ?_
    obtain ⟨hn, -, -⟩ := loop_fields c _ hg
    intro n hn' r hm
    rw [hn] at hm
    exact hr n hn' r hm

/-- **The token-loop body for token `t`, cell-exact.** The `is_in_rank` allocation, its `T.clear`
and the `DL:131` loop write only the storage regions of the thread's scalars and local buffer
(`k22LocalW`); `DL:140` writes only the images of token `t`'s hand stores. Every other cell is
unchanged, and the carried facts survive. -/
theorem genK22_tokBody_framedEach (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (ht : t < L.numTokens) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hWL : k22LocalW c.storage ⊆ W) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    ∀ s ∈ tokA ++ [dl140Stmt], Fx.Framed (K22BodyInv L rank bx tx t W) W Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding plan)) :=
  genK22_tokBody_framedEachA L rank bx tx t W c plan hctx ha ht htx h8 (k22LocalW_allocs c.storage hWL) hV

/-- The token-loop body for token `t`, framed as a list (`genK22_tokBody_framedEach`). -/
theorem genK22_tokBody_framed (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (ht : t < L.numTokens) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hWL : k22LocalW c.storage ⊆ W) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (K22BodyInv L rank bx tx t W) W Set.univ
      (stmtsFx c (tokA ++ [dl140Stmt]) (Ops.threadLibraryAt c.mode c.support c.rounding plan)) :=
  Fx.framed_stmts c _ _ (genK22_tokBody_framedEach L rank bx tx t W c plan hctx ha ht htx h8 hWL hV)

/-- UNSIGNED. The cells the token loop may write for thread `tx` of rank CTA `bx`: the storage
regions of its scalars and local buffer, and the `k22φ` images of its hand block's stores. -/
def k22TokLoopW (L : LayoutParams) (rank : Rank) (bx tx : Nat) (storage : Name → String) :
    Set Addr :=
  k22LocalW storage ∪ {p | ∃ t ∈ L.stridedTokens tx, p ∈ k22TokW L rank bx t.val} ∪
    k22ShW L rank bx tx

/-- UNSIGNED helper. The token loop's invariant: the carried facts, both loop binders free, the
region invariant of the body's names, and the header's `num_tokens` and `threads`. -/
def K22LoopInv (L : LayoutParams) (rank : Rank) (bx tx : Nat) (W : Set Addr) (f : Expr.Frame) :
    Prop :=
  K22Base L rank bx tx W f ∧ f.fixed.contains `j = Bool.false ∧ f.fixed.contains `i = Bool.false ∧
    RegionsIn k22TokNames W f ∧ f.names.lookup `num_tokens = some (.integer L.numTokens) ∧
    f.names.lookup `threads = some (.integer 256)

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The token loop `DL:127`, cell-exact (steps 2–3 of the round-7 plan).** From every frame with
the carried facts, the loop writes only inside `k22TokLoopW`: the thread's own scalar and local
storage, and the `k22φ` images of the hand block's stores `isTokenInRankAddr rank t
(rankBegin + col)` (`t ∈ stridedTokens tx`) and `shRankAddr rank bx tx col` (`col < rankCount`).
Every other cell is unchanged, and the invariant holds after every successful run. -/
theorem genK22_tokLoop_framed (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Framed (K22LoopInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      (k22TokLoopW L rank bx tx c.storage) Set.univ
      (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  rw [tokLoop_eq]
  refine Fx.framed_loop (Q := fun b f => ∃ t : Fin L.numTokens,
      (t ∈ L.stridedTokens tx ∧ b = [(`i, Expr.Scalar.integer (t.val : Int))]) ∧
        K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f)
    (l := ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩)
    c _ rfl (fun f σ hf hm => ?_) (fun f pl hf hp b hb f' hf' => ?_) (fun b => ?_)
  · obtain ⟨h0, h1, h2, h3, h4, h5⟩ := hf
    exact ⟨h0.stable (fun _ _ => rfl) rfl hm, h1, h2, h3, h4, h5⟩
  · obtain ⟨h0, -, hi, -, hN, hT⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    obtain ⟨t, htm, rfl⟩ := List.mem_map.1 hb
    obtain ⟨h0', hj', hi', hR', -, -⟩ := hf'
    refine ⟨t, ⟨htm, rfl⟩, ⟨h0'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
      regionsIn_ints (by simp) hR'⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · simp
    · simpa [List.contains_cons] using hj'
  · refine Fx.framed_exists fun t ht => ?_
    exact genK22_tokBody_framed L rank bx tx t.val _ c plan hctx ha t.isLt htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t, ht.1, hp⟩)) fun p hp => .inr hp)

/-- UNSIGNED. The store addresses of the hand rank block of thread `(bx, tx)` before its DL-85
barrier (`rankTokStore`, `rankShStore`). -/
def k22HandRankStores (L : LayoutParams) (rank : Rank) (bx tx : Nat) : Set Addr :=
  {q | (∃ t ∈ L.stridedTokens tx, ∃ col, col < L.rankCount bx ∧
      q = Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + col)) ∨
    ∃ col, col < L.rankCount bx ∧ q = Layout.shRankAddr rank bx tx col}

/-- The token loop's write set lies in `k22Extra` and the `k22φ` images of the hand block's
stores. -/
theorem k22TokLoopW_sub (L : LayoutParams) (rank : Rank) (bx tx : Nat) (storage : Name → String) :
    k22TokLoopW L rank bx tx storage ⊆
      {p | p ∈ k22Extra L rank ∨ ∃ q ∈ k22HandRankStores L rank bx tx, p = k22φ L q} := by
  rintro p ((hp | ⟨t, ht, col, hc, rfl⟩) | ⟨col, hc, rfl⟩)
  · exact .inl (local_mem_k22Extra L rank hp.1)
  · exact .inr ⟨_, .inl ⟨t, ht, col, hc, rfl⟩, rfl⟩
  · exact .inr ⟨_, .inr ⟨col, hc, rfl⟩, rfl⟩

/-- **`OccSim`'s write clause for the token loop.** If the hand block `ys` holds a plain store to
every hand rank-block store address (as `k22Next` emits them), every cell the generated token loop
writes satisfies the write clause of `OccSim (k22φ L) (k22Extra L rank) cleared`: it is extra or
the `k22φ` image of a store of `ys`. -/
theorem genK22_tokLoop_occWrite (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (f : Expr.Frame)
    (hf : K22LoopInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (ys : List Occurrence) (cleared : Set Addr) (seen off : Nat)
    (hys : ∀ q ∈ k22HandRankStores L rank bx tx, ∃ y ∈ ys, y.access q .store .plain) :
    ∀ p ∈ (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding plan)).writes f,
      p ∈ k22Extra L rank ∨ (ys = [] ∧ seen < 2 * off ∧ p ∈ cleared) ∨
        ∃ q, p = k22φ L q ∧ ∃ y ∈ ys, y.access q .store .plain := by
  intro p hp
  rcases k22TokLoopW_sub L rank bx tx c.storage
      ((genK22_tokLoop_framed L rank bx tx c plan hctx ha h256 htx h8 f hf).1 hp) with
    he | ⟨q, hq, rfl⟩
  · exact .inl he
  · exact .inr (.inr ⟨q, rfl, hys q hq⟩)

/-- The head `DL:122–125` of `rankSeg`, lowered (`genK22C_rankSeg_head`). -/
def rankHead : List Statement :=
  [.assign (.variable `expert_begin) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expert_begin [.atIndex (.integer 0)])
     (.binary .mul (sc `rank_begin_idx) (.ident `experts_per_rank)),
   .assign (.variable `expert_end) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expert_end [.atIndex (.integer 0)])
     (.binary .mul (sc `rank_end_idx) (.ident `experts_per_rank))]

theorem genK22C_rankSeg_eq (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    rankSeg cfg clearCfg = rankHead ++ [tokLoop] := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> rfl

theorem rankHead_segOk : ∀ s ∈ rankHead, segOk k22Allocs rankHeadScalars s = Bool.true := by
  decide +kernel

/-- A binding of a name outside `Ns` keeps `RegionsIn Ns W`. -/
theorem regionsIn_cons {Ns : List Name} {W : Set Addr} {f : Expr.Frame} {n : Name}
    {x : Expr.Scalar} (h : RegionsIn Ns W f) (hn : n ∉ Ns) (fx : List Name) :
    RegionsIn Ns W { f with names := (n, x) :: f.names, fixed := fx } := by
  intro m hm r hmem
  rcases List.mem_cons.1 hmem with he | hmem
  · simp only [Prod.mk.injEq] at he
    exact absurd (he.1 ▸ hm) hn
  · exact h m hm r hmem

/-- UNSIGNED helper. The rank segment's invariant: the token loop's, and the region invariant of
the head's scalars. -/
def K22SegInv (L : LayoutParams) (rank : Rank) (bx tx : Nat) (W : Set Addr) (f : Expr.Frame) :
    Prop :=
  K22LoopInv L rank bx tx W f ∧ RegionsIn rankHeadScalars W f

/-- The rank segment's statements, each framed (`genK22C_rankSeg_framed`, and the prefix of the
must-write rule `Fx.must_stmts_last`). -/
theorem genK22C_rankSeg_framedEach (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    ∀ s ∈ rankHead ++ [tokLoop], Fx.Framed (K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      (k22TokLoopW L rank bx tx c.storage) Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  have hk := contractsSoundAt_threadLibraryAt c k22Plan
  have hA : LocalAllocsIn c.storage rankHeadScalars (k22TokLoopW L rank bx tx c.storage) := by
    intro n hn p hp hreg
    refine .inl (.inl ⟨hp, n, ?_, hreg⟩)
    simp only [rankHeadScalars, List.mem_cons, List.not_mem_nil, or_false] at hn ⊢
    rcases hn with rfl | rfl <;> simp
  intro s hs
  rcases List.mem_append.1 hs with hs | hs
  · have hseg := rankHead_segOk s hs
    rw [← hctx] at hseg
    have hb := Fx.framed_of_bounded (stmtFx_boundedL c hA k22Plan s hseg)
      (stmtFx_sound_lib c hk ha s)
    refine Fx.framed_swap (Fx.framed_extend hb fun f g _ hq hg hm => ?_)
    obtain ⟨h0, h1, h2, h3, h4, h5⟩ := hq
    simp only [rankHead, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl
    · have hfind : c.allocs.find? (·.name == `expert_begin) =
          some ⟨`expert_begin, .var (.string "int32") none⟩ := by rw [hctx]; rfl
      simp only [stmtFx, hfind] at hg
      obtain ⟨r, rfl, -⟩ := allocate_eq c f g ⟨`expert_begin, .var (.string "int32") none⟩ hg
      refine ⟨h0.stable (fun n hn => ?_) rfl hm, by simpa [List.contains_cons] using h1,
        by simpa [List.contains_cons] using h2, regionsIn_cons h3 (by decide) _,
        (lookup_cons_ne (by decide)).trans h4, (lookup_cons_ne (by decide)).trans h5⟩
      simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · simp only [stmtFx, stepFx] at hg
      have hn := step_store_names hg
      obtain ⟨hx, hfl⟩ := step_fields hg
      exact ⟨h0.stable (fun n _ => by rw [hn]) hfl hm, by rw [hx]; exact h1,
        by rw [hx]; exact h2, fun m hm' r hmem => h3 m hm' r (by rw [hn] at hmem; exact hmem),
        by rw [hn]; exact h4, by rw [hn]; exact h5⟩
    · have hfind : c.allocs.find? (·.name == `expert_end) =
          some ⟨`expert_end, .var (.string "int32") none⟩ := by rw [hctx]; rfl
      simp only [stmtFx, hfind] at hg
      obtain ⟨r, rfl, -⟩ := allocate_eq c f g ⟨`expert_end, .var (.string "int32") none⟩ hg
      refine ⟨h0.stable (fun n hn => ?_) rfl hm, by simpa [List.contains_cons] using h1,
        by simpa [List.contains_cons] using h2, regionsIn_cons h3 (by decide) _,
        (lookup_cons_ne (by decide)).trans h4, (lookup_cons_ne (by decide)).trans h5⟩
      simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · simp only [stmtFx, stepFx] at hg
      have hn := step_store_names hg
      obtain ⟨hx, hfl⟩ := step_fields hg
      exact ⟨h0.stable (fun n _ => by rw [hn]) hfl hm, by rw [hx]; exact h1,
        by rw [hx]; exact h2, fun m hm' r hmem => h3 m hm' r (by rw [hn] at hmem; exact hmem),
        by rw [hn]; exact h4, by rw [hn]; exact h5⟩
  · simp only [List.mem_singleton] at hs
    subst hs
    refine Fx.framed_extend (genK22_tokLoop_framed L rank bx tx c k22Plan hctx ha h256 htx h8)
      fun f g _ hr' hg _ => ?_
    obtain ⟨hn, -, -⟩ := loop_fields c _ (by rw [tokLoop_eq] at hg; exact hg)
    intro n hn' r hm
    rw [hn] at hm
    exact hr' n hn' r hm

/-- **The whole rank segment `DL:122–145`, cell-exact.** From every frame with the carried facts
(`K22SegInv`), the segment writes only inside `k22TokLoopW`, leaves every other cell unchanged
and keeps the invariant. -/
theorem genK22C_rankSeg_framed (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Framed (K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      (k22TokLoopW L rank bx tx c.storage) Set.univ
      (stmtsFx c (rankSeg cfg clearCfg) (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  rw [genK22C_rankSeg_eq cfg clearCfg h hr]
  exact Fx.framed_stmts c _ _ (genK22C_rankSeg_framedEach L rank bx tx c hctx ha h256 htx h8)

/-- **`OccSim`'s write clause for the rank segment.** If the hand block `ys` holds a plain store to
every hand rank-block store address, every cell the generated rank segment writes from a frame
satisfying `K22SegInv` is extra or the `k22φ` image of a store of `ys`. -/
theorem genK22C_rankSeg_occWrite (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (f : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (ys : List Occurrence) (cleared : Set Addr) (seen off : Nat)
    (hys : ∀ q ∈ k22HandRankStores L rank bx tx, ∃ y ∈ ys, y.access q .store .plain) :
    ∀ p ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f,
      p ∈ k22Extra L rank ∨ (ys = [] ∧ seen < 2 * off ∧ p ∈ cleared) ∨
        ∃ q, p = k22φ L q ∧ ∃ y ∈ ys, y.access q .store .plain := by
  intro p hp
  rcases k22TokLoopW_sub L rank bx tx c.storage
      ((genK22C_rankSeg_framed cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 f hf).1 hp) with
    he | ⟨q, hq, rfl⟩
  · exact .inl he
  · exact .inr (.inr ⟨q, rfl, hys q hq⟩)

/-! ## 18. Round 9: the read clause of `DL:140–145` and the hand rank block (plan §6 steps 2–3)

Under `RankClearBarrier` (the barrier-inserted version), with `LoweredAllocs`' records. Step 1 of the
round-8 plan: `Fx.framed_condR` is `Fx.framed_cond` for a general read bound `R` (the computation's
reads `G f ⊆ R`, for guards and loop headers), `Fx.framed_loopR` the loop rule with the header's
`planReads` in `R`, and `Fx.framed_reads` tightens a leaf's read bound. `K22Reads` carries that
`rank_begin_idx`, `rank_end_idx` and `is_in_rank` are bound to regions in `k22Extra` (the lowering
allocates them in thread-local storage). From there `genK22_dl142_read`, `genK22_dl143_read`,
`genK22_dl141_read` and `genK22_dl140_read` bound the reads of `DL:140–145` by
`k22Extra ∪ (k22TokW ∪ k22ShW)`: the local scalars and `is_in_rank`, and `DL:143`'s read of the cell
it writes (relaxation 1). `genK22_dl140_occRead` turns this into `OccSim`'s read clause.

Step 2: `k22HandRun` is the hand thread's emissions from a rank-block PC (`rankTokStore`,
`rankShStore`) up to the PC after the block, by `k22Next`; `k22HandRun_stores` shows that from
`k22StartPC` of a rank CTA it emits a plain store to every address of `k22HandRankStores`, which
discharges the `hys` premise of `genK22_tokLoop_occWrite`, `genK22C_rankSeg_occWrite` and
`genK22_dl140_occRead` for the block `k22HandBlock` (`k22HandBlock_hys`).

Step 1 for the whole segment (§18, last part): the read calculus `stmtFx_boundedR` covers the head
`DL:122–125` and the token-body prefix `DL:128–138`, and `genK22C_rankSeg_read`/
`genK22C_rankSeg_occRead` give the read clause of the rank segment. Step 3 is not done: the frame
premises `K22SegInv` and `RegionsIn k22SegReadNames (k22Extra L rank)` stay named. They hold at the
frame after the arm's clear barrier, which the launch reaches through the head `DL:78–116`, the
guard `DL:118` and the arm's allocation and clear `DL:119–120`; deriving them needs that symbolic run
from the launch's initial frame (the parameter views of `LoweredAllocs`/`k22RankSegFrame`) and the
cursor step across the clear barrier, which is `CurSim.atClearBarrier`'s step (step 4). -/

/-- A frame-aware bound with a tighter read bound. -/
theorem Fx.framed_reads {P : Expr.Frame → Prop} {W R R' : Set Addr} {F : Fx}
    (h : Fx.Framed P W R' F) (hr : ∀ f, P f → F.reads f ⊆ R) : Fx.Framed P W R F := by
  intro f hf
  obtain ⟨hw, -, hg⟩ := h f hf
  exact ⟨hw, hr f hf, hg⟩

/-- `Fx.framed_cond` for a general read bound `R`: the computation reads inside `R` (`G f ⊆ R`). -/
theorem Fx.framed_condR {α : Type} {P : Expr.Frame → Prop} {W R : Set Addr}
    {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr} {k : α → Fx}
    (hG : ∀ f, P f → G f ⊆ R)
    (hk : ∀ f x, P f → g f = .ok x → Fx.Framed P W R (k x)) :
    Fx.Framed P W R (Fx.cond g G k) := by
  intro f hf
  cases hg : g f with
  | error e =>
    refine ⟨?_, ?_, fun g' h => ?_⟩
    · simp only [Fx.cond, hg]; exact fun _ h => h.elim
    · simp only [Fx.cond, hg, Set.union_empty]; exact hG f hf
    · simp [Fx.cond, hg, bind, Except.bind] at h
  | ok x =>
    obtain ⟨hw, hr, hp⟩ := hk f x hf hg f hf
    refine ⟨?_, ?_, fun g' h => hp g' ?_⟩
    · simp only [Fx.cond, hg]; exact hw
    · simp only [Fx.cond, hg]; exact Set.union_subset (hG f hf) hr
    · simpa [Fx.cond, hg, bind, Except.bind] using h

/-- **The loop rule, frame-aware, with a read bound**: the header reads inside `R`. -/
theorem Fx.framed_loopR {P : Expr.Frame → Prop} {Q : List (Name × Expr.Scalar) → Expr.Frame → Prop}
    {W R : Set Addr} (ctx : Worker) (lib : Ops.Library) {bs : List Name} {iter : Name}
    {args : List Argument} {code : List Statement} {l : LoopForm}
    (hl : (Statement.loop bs iter args code).loopForm = .ok l)
    (hP : ∀ f (σ : DistState), P f → (∀ p, p ∉ W → σ.cell p = f.memory.cell p) →
      P { f with memory := σ })
    (hG : ∀ f, P f → planReads f l ⊆ R)
    (hplan : ∀ f plan, P f → loopPlan f l = .ok plan → ∀ b ∈ plan, ∀ f', P f' →
      Q b { f' with names := b ++ f'.names, fixed := b.map Prod.fst ++ f'.fixed })
    (hb : ∀ b, Fx.Framed (Q b) W R (stmtsFx ctx code lib)) :
    Fx.Framed P W R (stmtFx ctx (.loop bs iter args code) lib) := by
  simp only [stmtFx]
  split
  · rename_i l' hl'
    rw [hl] at hl'
    cases hl'
    exact Fx.framed_condR hG fun f plan hf hp => Fx.framed_iter plan fun b hb' =>
      Fx.framed_scope hP (hplan f plan hf hp b hb') (hb b)
  · rename_i e he
    rw [hl] at he
    cases he

/-- The names `DL:140–145` reads through an index. -/
def k22ReadNames : List Name := [`rank_begin_idx, `rank_end_idx, `is_in_rank]

/-- UNSIGNED helper. The read facts of `DL:140–145`: `rank_begin_idx`, `rank_end_idx` and
`is_in_rank` are bound to regions inside `k22Extra`. -/
def K22Reads (L : LayoutParams) (rank : Rank) (f : Expr.Frame) : Prop :=
  RegionsIn k22ReadNames (k22Extra L rank) f

theorem K22Reads.stable {L : LayoutParams} {rank : Rank} {f g : Expr.Frame} (h : K22Reads L rank f)
    (hn : g.names = f.names) : K22Reads L rank g :=
  fun n hm r hr => h n hm r (hn ▸ hr)

/-- `sc n` reads inside the region set of the region bound to `n`. -/
theorem sc_reads {f : Expr.Frame} {n : Name} {X : Set Addr}
    (h : ∀ r, (n, Expr.Scalar.region r) ∈ f.names → regionSet r ⊆ X) :
    Expr.evalReads f (sc n) ⊆ X := by
  intro p hp
  have hp2 : p ∈ Expr.indexCell f n [.atIndex (.integer 0)] := by
    simpa [sc, Expr.evalReads, Expr.indexReads] using hp
  obtain ⟨r', hl', hp'⟩ := indexCell_region hp2
  exact h r' (mem_of_lookup hl') hp'

/-- **`DL:142`/`DL:145` read nothing**: the stored value and the subscripts are constants and
integer scalars. -/
theorem genK22_dl142_read (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (ht : t < L.numTokens) (hcol : col < L.rankCount bx)
    (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) (b : Bool) :
    Fx.Framed (fun f => K22ColInv L rank bx tx t col W f ∧ K22Reads L rank f)
      (k22TokW L rank bx t ∪ k22ShW L rank bx tx)
      (k22Extra L rank ∪ (k22TokW L rank bx t ∪ k22ShW L rank bx tx)) (stepFx (dl142Stmt b)) := by
  refine Fx.framed_reads (Fx.framed_extend (genK22_dl142_framed L rank bx tx t col W c ht hcol hV b)
    fun f g _ hq hg _ => hq.stable ?_) fun f _ p hp => ?_
  · have hg' : Expr.step f (dl142Stmt b) = .ok g := hg
    exact step_store_names hg'
  · simp [stepFx, Expr.stepReads, dl142Stmt, Expr.evalReads, Expr.indexReads] at hp

/-- **`DL:143` reads `rank_begin_idx[0]` and the cell it writes** (relaxation 1 of `OccSim`). -/
theorem genK22_dl143_read (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (hcol : col < L.rankCount bx)
    (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (fun f => K22ColInv L rank bx tx t col W f ∧ K22Reads L rank f)
      (k22TokW L rank bx t ∪ k22ShW L rank bx tx)
      (k22Extra L rank ∪ (k22TokW L rank bx t ∪ k22ShW L rank bx tx)) (stepFx dl143Stmt) := by
  have hF := genK22_dl143_framed L rank bx tx t col W c htx h8 hcol hV
  refine Fx.framed_reads (Fx.framed_extend hF fun f g _ hq hg _ => hq.stable ?_)
    fun f hf p hp => ?_
  · have hg' : Expr.step f dl143Stmt = .ok g := hg
    exact step_update_names hg'
  · have hw := (hF f hf.1).1
    have hsc := sc_reads (hf.2 `rank_begin_idx (by simp [k22ReadNames]))
    have key : (stepFx dl143Stmt).reads f ⊆
        Expr.evalReads f (sc `rank_begin_idx) ∪ (stepFx dl143Stmt).writes f := by
      intro q hq
      simp only [stepFx, Expr.stepReads, Expr.stepWrites, dl143Stmt, Expr.evalReads,
        Expr.indexReads, Set.mem_union, Set.mem_empty_iff_false, false_or, or_false] at hq ⊢
      tauto
    rcases key hp with hp | hp
    · exact .inl (hsc hp)
    · exact .inr (hw hp)

/-- The `DL:141` guard reads `rank_begin_idx[0]` and a cell of `is_in_rank`. -/
theorem guard141_reads {L : LayoutParams} {rank : Rank} {f : Expr.Frame} (h : K22Reads L rank f) :
    Expr.evalReads f guard141 ⊆ k22Extra L rank := by
  intro p hp
  simp only [guard141, Expr.evalReads, Expr.indexReads, Set.mem_union, Set.mem_empty_iff_false,
    or_false, false_or] at hp
  rcases hp with hp | hp
  · exact sc_reads (h `rank_begin_idx (by simp [k22ReadNames])) hp
  · obtain ⟨r, hl, hs⟩ := indexCell_region hp
    exact h `is_in_rank (by simp [k22ReadNames]) r (mem_of_lookup hl) hs

/-- **`DL:141`, cell-exact, with its reads.** -/
theorem genK22_dl141_read (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hcol : col < L.rankCount bx)
    (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (fun f => K22ColInv L rank bx tx t col W f ∧ K22Reads L rank f)
      (k22TokW L rank bx t ∪ k22ShW L rank bx tx)
      (k22Extra L rank ∪ (k22TokW L rank bx t ∪ k22ShW L rank bx tx))
      (stmtFx c (.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]) lib) := by
  simp only [stmtFx]
  refine Fx.framed_condR (fun f hf => Set.subset_union_of_subset_left (guard141_reads hf.2) _)
    fun f x hf hx => ?_
  clear hx hf
  cases x
  case boolean b =>
    cases b
    · exact Fx.framed_stmts c lib _ fun s hs => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
        subst hs
        exact genK22_dl142_read L rank bx tx t col W c ht hcol hV _
    · exact Fx.framed_stmts c lib _ fun s hs => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
        rcases hs with rfl | rfl
        · exact genK22_dl142_read L rank bx tx t col W c ht hcol hV _
        · exact genK22_dl143_read L rank bx tx t col W c htx h8 hcol hV
  all_goals exact Fx.framed_fail _

/-- **`DL:140–145`, cell-exact, with its reads (step 1 for one token).** Besides
`genK22_dl140_framed`, the loop reads only inside `k22Extra` and the images of token `t`'s hand
stores: its header reads `rank_begin_idx[0]` and `rank_end_idx[0]`, the guard a cell of
`is_in_rank`, and `DL:143` the cell it writes. -/
theorem genK22_dl140_read (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (fun f => (K22Base L rank bx tx W f ∧ f.names.lookup `i = some (.integer t) ∧
        f.fixed.contains `j = Bool.false) ∧ K22Reads L rank f)
      (k22TokW L rank bx t ∪ k22ShW L rank bx tx)
      (k22Extra L rank ∪ (k22TokW L rank bx t ∪ k22ShW L rank bx tx)) (stmtFx c dl140Stmt lib) := by
  refine Fx.framed_loopR (Q := fun b f => ∃ col, (col < L.rankCount bx ∧
      b = [(`j, Expr.Scalar.integer ((L.rankBegin bx + col : Nat) : Int))]) ∧
        (K22ColInv L rank bx tx t col W f ∧ K22Reads L rank f))
    c lib dl140_loopForm (fun f σ hf hm => ?_) (fun f hf p hp => ?_)
    (fun f plan hf hp b hb f' hf' => ?_) (fun b => ?_)
  · obtain ⟨⟨hb, hi, hj⟩, hr⟩ := hf
    exact ⟨⟨hb.stable (fun _ _ => rfl) rfl (fun p hp => hm p fun h => hp (hV h)), hi, hj⟩, hr⟩
  · simp only [planReads, loopValues, Set.mem_setOf_eq] at hp
    obtain ⟨v, hv, hp⟩ := hp
    simp only [List.nil_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl
    · exact .inl (sc_reads (hf.2 `rank_begin_idx (by simp [k22ReadNames])) hp)
    · exact .inl (sc_reads (hf.2 `rank_end_idx (by simp [k22ReadNames])) hp)
    · simp [Expr.evalReads] at hp
  · obtain ⟨⟨⟨_, _, _, ⟨r4, h4, -, h4e⟩, ⟨r5, h5, -, h5e⟩⟩, -, hjf⟩, -⟩ := hf
    rw [genK22_dl140_plan hjf h4e h5e] at hp
    cases hp
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hb
    rw [List.mem_range] at hk
    obtain ⟨⟨hb', hi', -⟩, hr'⟩ := hf'
    refine ⟨k, ⟨hk, rfl⟩, ⟨hb'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
      regionsIn_ints (by simp) hr'⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · exact (lookup_cons_ne (by decide)).trans hi'
    · simp
  · simp only [stmtsFx]
    refine Fx.framed_seq (Fx.framed_exists fun col hc => ?_) (Fx.framed_ok _ _ _)
    exact genK22_dl141_read L rank bx tx t col W c lib ht htx h8 hc.1 hV

/-- The images of token `t`'s hand stores are images of hand rank-block stores. -/
theorem k22TokShW_sub (L : LayoutParams) (rank : Rank) (bx tx : Nat) {t : Fin L.numTokens}
    (ht : t ∈ L.stridedTokens tx) :
    k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆
      {p | ∃ q ∈ k22HandRankStores L rank bx tx, p = k22φ L q} := by
  rintro p (⟨col, hc, rfl⟩ | ⟨col, hc, rfl⟩)
  · exact ⟨_, .inl ⟨t, ht, col, hc, rfl⟩, rfl⟩
  · exact ⟨_, .inr ⟨col, hc, rfl⟩, rfl⟩

/-- **`OccSim`'s read clause for `DL:140–145`** (token `t` of thread `tx`). If the hand block
`ys` holds a plain store to every hand rank-block store address, every cell the generated loop
reads is extra or the `k22φ` image of a store of `ys` (relaxation 1). -/
theorem genK22_dl140_occRead (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (ht : t ∈ L.stridedTokens tx) (W : Set Addr) (c : Worker) (lib : Ops.Library) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W)
    (f : Expr.Frame) (hf : (K22Base L rank bx tx W f ∧ f.names.lookup `i = some (.integer t.val) ∧
        f.fixed.contains `j = Bool.false) ∧ K22Reads L rank f)
    (ys : List Occurrence)
    (hys : ∀ q ∈ k22HandRankStores L rank bx tx, ∃ y ∈ ys, y.access q .store .plain) :
    ∀ p ∈ (stmtFx c dl140Stmt lib).reads f, p ∈ k22Extra L rank ∨
      ∃ q, p = k22φ L q ∧ ∃ y ∈ ys, y.access q .load .plain ∨ y.access q .store .plain := by
  intro p hp
  rcases (genK22_dl140_read L rank bx tx t.val W c lib t.isLt htx h8 hV f hf).2.1 hp with he | hp
  · exact .inl he
  · obtain ⟨q, hq, rfl⟩ := k22TokShW_sub L rank bx tx ht hp
    obtain ⟨y, hy, hya⟩ := hys q hq
    exact .inr ⟨q, rfl, y, hy, .inr hya⟩

/-- The hand PCs of the rank block before its DL-85 barrier. -/
def isRankStorePC : K22PC → Bool
  | .rankTokStore .. | .rankShStore .. => Bool.true
  | _ => Bool.false

/-- UNSIGNED. The hand thread's emissions from a rank-block PC by `k22Next`, for at most `n`
steps. It stops at the first PC outside the block (the DL-85 barrier arrival, or what follows the
block without it). -/
noncomputable def k22HandRun (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    Nat → K22PC → List Emission
  | 0, _ => []
  | n + 1, pc =>
    if isRankStorePC pc then
      match Layout.k22Next L rank cfg bx tx pc with
      | .emitGroup e _ k => e :: k22HandRun L rank cfg bx tx n (k [])
      | .finish => []
    else []

/-- From `rankShStore col`, with enough steps, the hand thread stores `shRankAddr rank bx tx c'`
for every `c'` from `col` below `rankCount`. -/
theorem k22HandRun_sh (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    ∀ (n col c' : Nat), L.rankCount bx ≤ n + col → col ≤ c' → c' < L.rankCount bx →
      ∃ e ∈ k22HandRun L rank cfg bx tx n (.rankShStore col),
        e.event = .access .store (Layout.shRankAddr rank bx tx c') .plain
  | 0, col, c', hn, hc, hc' => absurd hn (by omega)
  | n + 1, col, c', hn, hc, hc' => by
    simp only [k22HandRun, isRankStorePC, if_true, Layout.k22Next]
    by_cases h : c' = col
    · subst h
      exact ⟨_, List.mem_cons_self .., rfl⟩
    · have h1 : col + 1 < L.rankCount bx := by omega
      obtain ⟨e, he, hev⟩ := k22HandRun_sh L rank cfg bx tx n (col + 1) c' (by omega) (by omega) hc'
      refine ⟨e, List.mem_cons_of_mem _ ?_, hev⟩
      simpa [h1] using he

/-- From `rankTokStore i col`, with enough steps, the hand thread stores
`isTokenInRankAddr rank t (rankBegin + c')` for every later `(token, column)` pair of its strided
tokens, and then `shRankAddr rank bx tx c'` for every `c' < rankCount`. -/
theorem k22HandRun_tok (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    ∀ (n i col : Nat), i < (L.stridedTokens tx).length → col < max (L.rankCount bx) 1 →
      ((L.stridedTokens tx).length - i) * max (L.rankCount bx) 1 + L.rankCount bx ≤ n + col →
      (∀ i' c' (hi' : i' < (L.stridedTokens tx).length), i ≤ i' → (i = i' → col ≤ c') →
        c' < L.rankCount bx → ∃ e ∈ k22HandRun L rank cfg bx tx n (.rankTokStore i col),
          e.event = .access .store (Layout.isTokenInRankAddr rank
            ((L.stridedTokens tx)[i']'hi').val (L.rankBegin bx + c')) .plain) ∧
      (∀ c', c' < L.rankCount bx → ∃ e ∈ k22HandRun L rank cfg bx tx n (.rankTokStore i col),
        e.event = .access .store (Layout.shRankAddr rank bx tx c') .plain)
  | 0, i, col, hi, hc, hn => by
    have : max (L.rankCount bx) 1 ≤ ((L.stridedTokens tx).length - i) * max (L.rankCount bx) 1 :=
      Nat.le_mul_of_pos_left _ (by omega)
    omega
  | n + 1, i, col, hi, hc, hn => by
    simp only [k22HandRun, isRankStorePC, if_true, Layout.k22Next, hi, ↓reduceDIte]
    have hK : ((L.stridedTokens tx).length - i) * max (L.rankCount bx) 1 =
        ((L.stridedTokens tx).length - (i + 1)) * max (L.rankCount bx) 1 + max (L.rankCount bx) 1 := by
      rw [show (L.stridedTokens tx).length - i = ((L.stridedTokens tx).length - (i + 1)) + 1 by omega,
        Nat.add_mul, Nat.one_mul]
    by_cases h1 : col + 1 < L.rankCount bx
    · obtain ⟨ih1, ih2⟩ := k22HandRun_tok L rank cfg bx tx n i (col + 1) hi (by omega) (by omega)
      simp only [h1, if_true]
      refine ⟨fun i' c' hi' hii hic hc' => ?_, fun c' hc' => ?_⟩
      · by_cases he : i = i' ∧ c' = col
        · obtain ⟨rfl, rfl⟩ := he
          exact ⟨_, List.mem_cons_self .., rfl⟩
        · obtain ⟨e, hm, hev⟩ := ih1 i' c' hi' hii (fun h => by have := hic h; omega) hc'
          exact ⟨e, List.mem_cons_of_mem _ hm, hev⟩
      · obtain ⟨e, hm, hev⟩ := ih2 c' hc'
        exact ⟨e, List.mem_cons_of_mem _ hm, hev⟩
    · simp only [h1, if_false]
      by_cases h2 : i + 1 < (L.stridedTokens tx).length
      · obtain ⟨ih1, ih2⟩ := k22HandRun_tok L rank cfg bx tx n (i + 1) 0 h2 (by omega) (by omega)
        simp only [h2, if_true]
        refine ⟨fun i' c' hi' hii hic hc' => ?_, fun c' hc' => ?_⟩
        · by_cases he : i = i'
          · subst he
            have : c' = col := by have := hic rfl; omega
            subst this
            exact ⟨_, List.mem_cons_self .., rfl⟩
          · obtain ⟨e, hm, hev⟩ := ih1 i' c' hi' (by omega) (fun _ => Nat.zero_le _) hc'
            exact ⟨e, List.mem_cons_of_mem _ hm, hev⟩
        · obtain ⟨e, hm, hev⟩ := ih2 c' hc'
          exact ⟨e, List.mem_cons_of_mem _ hm, hev⟩
      · simp only [h2, if_false]
        have hz : ((L.stridedTokens tx).length - (i + 1)) * max (L.rankCount bx) 1 = 0 := by
          rw [show (L.stridedTokens tx).length - (i + 1) = 0 by omega, Nat.zero_mul]
        refine ⟨fun i' c' hi' hii hic hc' => ?_, fun c' hc' => ?_⟩
        · have : i = i' := by omega
          subst this
          have : c' = col := by have := hic rfl; omega
          subst this
          exact ⟨_, List.mem_cons_self .., rfl⟩
        · obtain ⟨e, hm, hev⟩ := k22HandRun_sh L rank cfg bx tx n 0 c' (by omega) (Nat.zero_le _) hc'
          exact ⟨e, List.mem_cons_of_mem _ hm, hev⟩

/-- The number of hand steps the rank block needs, at most. -/
def k22HandFuel (L : LayoutParams) (bx tx : Nat) : Nat :=
  ((L.stridedTokens tx).length + 1) * max (L.rankCount bx) 1 + L.rankCount bx

/-- **Step 2: the hand rank block stores every address of `k22HandRankStores`.** From the start
PC of thread `(bx, tx)` of a rank CTA, `k22Next` emits a plain store to every
`isTokenInRankAddr rank t (rankBegin + col)` (`t ∈ stridedTokens tx`, `col < rankCount`) and every
`shRankAddr rank bx tx col` (`col < rankCount`) before it leaves the block. -/
theorem k22HandRun_stores (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (hbx : L.smBegin ≤ bx) :
    ∀ q ∈ k22HandRankStores L rank bx tx, ∃ e ∈ k22HandRun L rank cfg bx tx (k22HandFuel L bx tx)
      (k22StartPC L bx tx), e.event = .access .store q .plain := by
  have hs : ¬ bx < L.smBegin := by omega
  have hF : (L.stridedTokens tx).length * max (L.rankCount bx) 1 + L.rankCount bx ≤
      k22HandFuel L bx tx := by
    unfold k22HandFuel
    rw [Nat.add_mul, Nat.one_mul]
    omega
  rintro q (⟨t, ht, col, hc, rfl⟩ | ⟨col, hc, rfl⟩)
  · have hpos : 0 < (L.stridedTokens tx).length := List.length_pos_of_mem ht
    obtain ⟨i', hi', rfl⟩ := List.mem_iff_getElem.1 ht
    simp only [k22StartPC, hs, hpos, if_false, if_true]
    exact (k22HandRun_tok L rank cfg bx tx _ 0 0 hpos (by omega) (by simpa using hF)).1 i' col hi'
      (Nat.zero_le _) (fun _ => Nat.zero_le _) hc
  · by_cases hpos : 0 < (L.stridedTokens tx).length
    · simp only [k22StartPC, hs, hpos, if_false, if_true]
      exact (k22HandRun_tok L rank cfg bx tx _ 0 0 hpos (by omega) (by simpa using hF)).2 col hc
    · simp only [k22StartPC, hs, hpos, if_false]
      exact k22HandRun_sh L rank cfg bx tx _ 0 col (by omega) (Nat.zero_le _) hc

/-- UNSIGNED. The hand rank block of thread `(bx, tx)` as occurrences of program agent `a`. -/
noncomputable def k22HandBlock (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (a : Agent) : List Occurrence :=
  (k22HandRun L rank cfg bx tx (k22HandFuel L bx tx) (k22StartPC L bx tx)).map (Occurrence.issued a)

/-- **The `hys` premise, discharged** for the hand rank block `k22HandBlock`. -/
theorem k22HandBlock_hys (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (a : Agent) (hbx : L.smBegin ≤ bx) :
    ∀ q ∈ k22HandRankStores L rank bx tx,
      ∃ y ∈ k22HandBlock L rank cfg bx tx a, y.access q .store .plain := by
  intro q hq
  obtain ⟨e, he, hev⟩ := k22HandRun_stores L rank cfg bx tx hbx q hq
  refine ⟨.issued a e, List.mem_map.2 ⟨e, he, rfl⟩, ?_⟩
  simp [Occurrence.access, hev, Event.accesses]

/-- **`OccSim`'s write clause for the rank segment, with the hand block.** `genK22C_rankSeg_occWrite`
with `hys` discharged by `k22HandBlock_hys`. -/
theorem genK22C_rankSeg_occWrite_hand (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (hbx : L.smBegin ≤ bx)
    (f : Expr.Frame) (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (a : Agent) (cleared : Set Addr) (seen off : Nat) :
    ∀ p ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f,
      p ∈ k22Extra L rank ∨ (k22HandBlock L rank cfg bx tx a = [] ∧ seen < 2 * off ∧ p ∈ cleared) ∨
        ∃ q, p = k22φ L q ∧ ∃ y ∈ k22HandBlock L rank cfg bx tx a, y.access q .store .plain :=
  genK22C_rankSeg_occWrite cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 f hf _ cleared seen off
    (k22HandBlock_hys L rank cfg bx tx a hbx)

/-! ### The read clause of the whole rank segment

A read calculus for the scalar and thread-local statements: `valReadsOk Nr` checks that an
expression reads only through names of `Nr`, `stmtReadsOk Nr` that a statement's expressions,
loop headers and guards do, and `stmtFx_boundedR` bounds such a statement's reads (and writes) by
`X` from every frame where the regions bound to names of `Nr` lie in `X` (`RegionsIn Nr X`), for
every `X ⊇ localCells`. With `Nr = k22SegReadNames` (the thread's scalars, `is_in_rank` and
`topk_idx`) and `X = k22Extra`, it covers the head `DL:122–125` and the token-body prefix
`DL:128–138`; `genK22_dl140_read` covers `DL:140–145`. `genK22C_rankSeg_read` assembles them, and
`genK22C_rankSeg_occRead` is the fifth conjunct of `OccSim` for the rank segment, with the hand
block `k22HandBlock`. -/

theorem Fx.bounded_reads {P : Expr.Frame → Prop} {W R R' : Set Addr} {F : Fx}
    (h : Fx.Bounded P W R' F) (hr : ∀ f, P f → F.reads f ⊆ R) : Fx.Bounded P W R F :=
  fun f hf => ⟨(h f hf).1, hr f hf, (h f hf).2.2⟩

theorem Fx.bounded_condR {α : Type} {P : Expr.Frame → Prop} {W R : Set Addr}
    {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr} {k : α → Fx}
    (hG : ∀ f, P f → G f ⊆ R)
    (hk : ∀ f x, P f → g f = .ok x → Fx.Bounded P W R (k x)) :
    Fx.Bounded P W R (Fx.cond g G k) := by
  intro f hf
  cases hg : g f with
  | error e =>
    refine ⟨?_, ?_, fun g' h => ?_⟩
    · simp only [Fx.cond, hg]; exact fun _ h => h.elim
    · simp only [Fx.cond, hg, Set.union_empty]; exact hG f hf
    · simp [Fx.cond, hg, bind, Except.bind] at h
  | ok x =>
    obtain ⟨hw, hr, hp⟩ := hk f x hf hg f hf
    refine ⟨?_, ?_, fun g' h => hp g' ?_⟩
    · simp only [Fx.cond, hg]; exact hw
    · simp only [Fx.cond, hg]; exact Set.union_subset (hG f hf) hr
    · simpa [Fx.cond, hg, bind, Except.bind] using h

mutual
/-- UNSIGNED helper. Every buffer the expression reads through an index is a name of `Nr`. -/
def valReadsOk (Nr : List Name) : Value → Bool
  | .index n coords => Nr.contains n && idxReadsOk Nr coords
  | .neg x => valReadsOk Nr x
  | .not x => valReadsOk Nr x
  | .binary _ x y => valReadsOk Nr x && valReadsOk Nr y
  | .conditional a b c => valReadsOk Nr a && valReadsOk Nr b && valReadsOk Nr c
  | .call _ args => argReadsOk Nr args
  | .ident _ | .integer _ | .decimal _ | .string _ | .boolean _ | .tuple _ | .list _
  | .layout .. | .layoutMap .. => Bool.true

def argReadsOk (Nr : List Name) : List Argument → Bool
  | [] => Bool.true
  | .pos v :: as => valReadsOk Nr v && argReadsOk Nr as
  | .keyword _ v :: as => valReadsOk Nr v && argReadsOk Nr as

def idxReadsOk (Nr : List Name) : List Index → Bool
  | [] => Bool.true
  | .atIndex x :: xs => valReadsOk Nr x && idxReadsOk Nr xs
  | .slice lo hi :: xs => optReadsOk Nr lo && optReadsOk Nr hi && idxReadsOk Nr xs

def optReadsOk (Nr : List Name) : Option Value → Bool
  | none => Bool.true
  | some x => valReadsOk Nr x
end

mutual
theorem valReads_sub {Nr : List Name} {X : Set Addr} {f : Expr.Frame} (hR : RegionsIn Nr X f) :
    ∀ v : Value, valReadsOk Nr v = Bool.true → Expr.evalReads f v ⊆ X
  | .index n coords, h => by
    simp only [valReadsOk, Bool.and_eq_true, List.contains_iff_mem] at h
    simp only [Expr.evalReads]
    refine Set.union_subset (idxReads_sub hR coords h.2) fun p hp => ?_
    obtain ⟨r, hl, hs⟩ := indexCell_region hp
    exact hR n h.1 r (mem_of_lookup hl) hs
  | .neg x, h => by
    simp only [Expr.evalReads]; exact valReads_sub hR x (by simpa [valReadsOk] using h)
  | .not x, h => by
    simp only [Expr.evalReads]; exact valReads_sub hR x (by simpa [valReadsOk] using h)
  | .binary _ x y, h => by
    simp only [valReadsOk, Bool.and_eq_true] at h
    simp only [Expr.evalReads]
    exact Set.union_subset (valReads_sub hR x h.1) (valReads_sub hR y h.2)
  | .conditional a b c, h => by
    simp only [valReadsOk, Bool.and_eq_true] at h
    simp only [Expr.evalReads]
    exact Set.union_subset (Set.union_subset (valReads_sub hR a h.1.1) (valReads_sub hR b h.1.2))
      (valReads_sub hR c h.2)
  | .call _ args, h => by
    simp only [Expr.evalReads]; exact argReads_sub hR args (by simpa [valReadsOk] using h)
  | .ident _, _ | .integer _, _ | .decimal _, _ | .string _, _ | .boolean _, _ | .tuple _, _
  | .list _, _ | .layout .., _ | .layoutMap .., _ => by simp [Expr.evalReads]

theorem argReads_sub {Nr : List Name} {X : Set Addr} {f : Expr.Frame} (hR : RegionsIn Nr X f) :
    ∀ as : List Argument, argReadsOk Nr as = Bool.true → Expr.argReads f as ⊆ X
  | [], _ => by simp [Expr.argReads]
  | .pos v :: as, h => by
    simp only [argReadsOk, Bool.and_eq_true] at h
    simp only [Expr.argReads]
    exact Set.union_subset (valReads_sub hR v h.1) (argReads_sub hR as h.2)
  | .keyword _ v :: as, h => by
    simp only [argReadsOk, Bool.and_eq_true] at h
    simp only [Expr.argReads]
    exact Set.union_subset (valReads_sub hR v h.1) (argReads_sub hR as h.2)

theorem idxReads_sub {Nr : List Name} {X : Set Addr} {f : Expr.Frame} (hR : RegionsIn Nr X f) :
    ∀ cs : List Index, idxReadsOk Nr cs = Bool.true → Expr.indexReads f cs ⊆ X
  | [], _ => by simp [Expr.indexReads]
  | .atIndex x :: xs, h => by
    simp only [idxReadsOk, Bool.and_eq_true] at h
    simp only [Expr.indexReads]
    exact Set.union_subset (valReads_sub hR x h.1) (idxReads_sub hR xs h.2)
  | .slice lo hi :: xs, h => by
    simp only [idxReadsOk, Bool.and_eq_true] at h
    simp only [Expr.indexReads]
    exact Set.union_subset (Set.union_subset (optReads_sub hR lo h.1.1) (optReads_sub hR hi h.1.2))
      (idxReads_sub hR xs h.2)

theorem optReads_sub {Nr : List Name} {X : Set Addr} {f : Expr.Frame} (hR : RegionsIn Nr X f) :
    ∀ o : Option Value, optReadsOk Nr o = Bool.true → Expr.optReads f o ⊆ X
  | none, _ => by simp [Expr.optReads]
  | some x, h => by
    simp only [Expr.optReads]; exact valReads_sub hR x (by simpa [optReadsOk] using h)
end

mutual
/-- UNSIGNED helper. The statement's expressions, loop headers and guards read only through names
of `Nr`. -/
def stmtReadsOk (Nr : List Name) : Statement → Bool
  | .assign (.index _ coords) x => valReadsOk Nr x && idxReadsOk Nr coords
  | .assign _ x => valReadsOk Nr x
  | .update (.index n coords) _ x => valReadsOk Nr x && valReadsOk Nr (.index n coords)
  | .update _ _ x => valReadsOk Nr x
  | .loop bs iter args body =>
    (match (Statement.loop bs iter args body).loopForm with
      | .ok l => (loopValues l).all (valReadsOk Nr)
      | .error _ => Bool.true) && stmtsReadsOk Nr body
  | .branch c y n => valReadsOk Nr c && stmtsReadsOk Nr y && stmtsReadsOk Nr n
  | _ => Bool.true

def stmtsReadsOk (Nr : List Name) : List Statement → Bool
  | [] => Bool.true
  | s :: ss => stmtReadsOk Nr s && stmtsReadsOk Nr ss
end

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- The per-thread `T.clear(n)` contract reads nothing. -/
theorem clear_contract_reads (ctx : Worker) (plan : Ops.FillPlan) {f : Expr.Frame} {n : Name}
    {k : Ops.Contract}
    (h : contractFor ctx.toContext f (.invoke `T.clear [.pos (.ident n)]) ctx.agent
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan) = .ok k) :
    ∀ σ, k.reads σ = ∅ := by
  have ht : ∀ m, (Statement.invoke `T.clear [.pos (.ident n)]).tileOpAt m =
      .ok ⟨`T.clear, [(`buffer, some (.ident n))]⟩ := by
    intro m; cases m <;> rfl
  simp only [contractFor, ht, bind, Except.bind] at h
  change Ops.threadClearBuilder plan ctx.agent f.names ⟨`T.clear, [(`buffer, some (.ident n))]⟩ =
    .ok k at h
  unfold Ops.threadClearBuilder at h
  obtain ⟨buf, -, h⟩ := Expr.bind_ok h
  unfold Ops.threadFillFor at h
  split at h <;> cases h
  all_goals intro σ; rfl

theorem stmtFx_assignVar_reads (ctx : Worker) (lib : Ops.Library) (n : Name) (x : Value)
    (f : Expr.Frame) : (stmtFx ctx (.assign (.variable n) x) lib).reads f ⊆ Expr.evalReads f x := by
  cases x
  case call callee args =>
    simp only [stmtFx]
    split
    · exact fun _ h => h.elim
    · exact fun _ h => h
  all_goals exact fun _ h => h

theorem stmtFx_boundedR_assign {Nr : List Name} {X : Set Addr} (hW : localCells ⊆ X)
    (ctx : Worker) (lib : Ops.Library) (dst : Place) (x : Value)
    (h : segOk ctx.allocs Nr (.assign dst x) = Bool.true)
    (hr : stmtReadsOk Nr (.assign dst x) = Bool.true) :
    Fx.Bounded (RegionsIn Nr X) X X (stmtFx ctx (.assign dst x) lib) := by
  refine Fx.bounded_reads (stmtFx_bounded_assign hW ctx lib dst x h) fun f hf p hp => ?_
  rcases dst with n | ⟨n, cs⟩ | _
  · exact valReads_sub hf x (by simpa [stmtReadsOk] using hr) (stmtFx_assignVar_reads ctx lib n x f hp)
  · simp only [stmtReadsOk, Bool.and_eq_true] at hr
    have hp' : p ∈ Expr.evalReads f x ∪ Expr.indexReads f cs := hp
    exact Set.union_subset (valReads_sub hf x hr.1) (idxReads_sub hf cs hr.2) hp'
  · simp [segOk] at h

theorem Fx.bounded_loopR {Nr : List Name} {X : Set Addr} (ctx : Worker) (lib : Ops.Library)
    {bs : List Name} {iter : Name} {args : List Argument} {code : List Statement}
    (hG : (match (Statement.loop bs iter args code).loopForm with
      | .ok l => (loopValues l).all (valReadsOk Nr) | .error _ => Bool.true) = Bool.true)
    (hb : Fx.Bounded (RegionsIn Nr X) X X (stmtsFx ctx code lib)) :
    Fx.Bounded (RegionsIn Nr X) X X (stmtFx ctx (.loop bs iter args code) lib) := by
  simp only [stmtFx]
  split
  · rename_i l hl
    simp only [hl] at hG
    refine Fx.bounded_condR (fun f hf p hp => ?_) fun f plan _ hp => ?_
    · simp only [planReads, Set.mem_setOf_eq] at hp
      obtain ⟨v, hv, hp⟩ := hp
      exact valReads_sub hf v (List.all_eq_true.1 hG v hv) hp
    · exact Fx.bounded_iter plan fun b hb' =>
        Fx.bounded_scope (fun f σ h => regionsIn_memory f σ h)
          (fun f hf => regionsIn_ints (loopPlanWith_ints hp b hb') hf) hb
  · exact Fx.bounded_fail _

theorem Fx.bounded_branchR {Nr : List Name} {X : Set Addr} (ctx : Worker) (lib : Ops.Library)
    {c : Value} {y n : List Statement} (hc : valReadsOk Nr c = Bool.true)
    (hy : Fx.Bounded (RegionsIn Nr X) X X (stmtsFx ctx y lib))
    (hn : Fx.Bounded (RegionsIn Nr X) X X (stmtsFx ctx n lib)) :
    Fx.Bounded (RegionsIn Nr X) X X (stmtFx ctx (.branch c y n) lib) := by
  simp only [stmtFx]
  refine Fx.bounded_condR (fun f hf => valReads_sub hf c hc) fun f x _ hx => ?_
  clear hx
  cases x
  case boolean b => cases b; exact hn; exact hy
  all_goals exact Fx.bounded_fail _

mutual
/-- **The read calculus.** Every statement that `segOk` and `stmtReadsOk` accept, run with the
per-thread library, reads and writes inside `X` and keeps `RegionsIn Nr X`, for every
`X ⊇ localCells`. -/
theorem stmtFx_boundedR {Nr : List Name} {X : Set Addr} (hW : localCells ⊆ X) (ctx : Worker)
    (plan : Ops.FillPlan) : ∀ s : Statement, segOk ctx.allocs Nr s = Bool.true →
      stmtReadsOk Nr s = Bool.true →
      Fx.Bounded (RegionsIn Nr X) X X
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | .assign dst x, h, hr => stmtFx_boundedR_assign hW ctx _ dst x h hr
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
      (stmtsFx_boundedR hW ctx plan code (by simpa [segOk] using h) hr.2)
  | .branch c y n, h, hr => by
    simp only [segOk, Bool.and_eq_true] at h
    simp only [stmtReadsOk, Bool.and_eq_true] at hr
    exact Fx.bounded_branchR ctx _ hr.1.1 (stmtsFx_boundedR hW ctx plan y h.1 hr.1.2)
      (stmtsFx_boundedR hW ctx plan n h.2 hr.2)
  | .annotate .., h, _ | .ret .., h, _ | .kernel .., h, _ | .role .., h, _ | .assertStatic .., h, _
  | .breakLoop, h, _ | .continueLoop, h, _ | .whileLoop .., h, _ => by simp [segOk] at h

theorem stmtsFx_boundedR {Nr : List Name} {X : Set Addr} (hW : localCells ⊆ X) (ctx : Worker)
    (plan : Ops.FillPlan) : ∀ ss : List Statement, segOkL ctx.allocs Nr ss = Bool.true →
      stmtsReadsOk Nr ss = Bool.true →
      Fx.Bounded (RegionsIn Nr X) X X
        (stmtsFx ctx ss (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | [], _, _ => by simp only [stmtsFx]; exact Fx.bounded_ok _ _ _
  | s :: ss, h, hr => by
    simp only [segOkL, Bool.and_eq_true] at h
    simp only [stmtsReadsOk, Bool.and_eq_true] at hr
    simp only [stmtsFx]
    exact Fx.bounded_seq (stmtFx_boundedR hW ctx plan s h.1 hr.1)
      (stmtsFx_boundedR hW ctx plan ss h.2 hr.2)
end

/-- The names the rank segment reads through an index, besides `DL:143`'s own cell: the thread's
scalars, `is_in_rank` and `topk_idx`. -/
def k22SegReadNames : List Name :=
  [`rank_begin_idx, `rank_end_idx, `expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx,
    `topk_idx]

theorem tokA_readsOk : ∀ s ∈ tokA, segOk k22Allocs k22SegReadNames s = Bool.true ∧
    stmtReadsOk k22SegReadNames s = Bool.true := by
  decide +kernel

theorem rankHead_readsOk : ∀ s ∈ rankHead, segOk k22Allocs k22SegReadNames s = Bool.true ∧
    stmtReadsOk k22SegReadNames s = Bool.true := by
  decide +kernel

theorem k22Reads_of_seg {L : LayoutParams} {rank : Rank} {f : Expr.Frame}
    (h : RegionsIn k22SegReadNames (k22Extra L rank) f) : K22Reads L rank f := by
  intro n hn
  apply h n
  simp only [k22ReadNames, List.mem_cons, List.not_mem_nil, or_false] at hn
  rcases hn with rfl | rfl | rfl <;> simp [k22SegReadNames]

/-- The token-body prefix `DL:128–138` (`tokA`), statement by statement, with its reads. -/
theorem genK22_tokA_read (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hWL : k22LocalW c.storage ⊆ W) (s : Statement) (hs : s ∈ tokA) :
    Fx.Framed (fun f => K22BodyInv L rank bx tx t W f ∧
        RegionsIn k22SegReadNames (k22Extra L rank) f) W (k22Extra L rank ∪ W)
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  have hk := contractsSoundAt_threadLibraryAt c plan
  have hA := k22LocalW_allocs c.storage hWL
  have hR := stmtFx_boundedR (Nr := k22SegReadNames) (local_mem_k22Extra L rank) c plan s
    (by rw [hctx]; exact (tokA_readsOk s hs).1) (tokA_readsOk s hs).2
  have hseg := tokA_segOk s hs
  rw [← hctx] at hseg
  have hb := Fx.framed_of_bounded (stmtFx_boundedL c hA plan s hseg) (stmtFx_sound_lib c hk ha s)
  have hb' : Fx.Framed (K22BodyInv L rank bx tx t W) W Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
    refine Fx.framed_swap (Fx.framed_extend hb fun f g _ hq hg hm => ?_)
    rw [tokA_eq] at hs
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl
    · have hfind : c.allocs.find? (·.name == `is_in_rank) = some isInRankAlloc := by
        rw [hctx]; rfl
      simp only [stmtFx, hfind] at hg
      obtain ⟨r, rfl, -⟩ := allocate_eq c f g isInRankAlloc hg
      refine hq.stable (fun n hn => ?_) ?_ rfl hm
      · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
      · simp [isInRankAlloc]
    · obtain ⟨hn, hx, hfl⟩ := invoke_fields c _ _ hg
      exact hq.stable (fun n _ => by rw [hn]) (by rw [hx]) hfl hm
    · obtain ⟨hn, hx, hfl⟩ := loop_fields c _ hg
      exact hq.stable (fun n _ => by rw [hn]) (by rw [hx]) hfl hm
  refine Fx.framed_reads (Fx.framed_extend hb' fun f g _ hq hg _ => (hR f hq).2.2 g hg)
    fun f hf => ?_
  exact ((hR f hf.2).2.1).trans Set.subset_union_left

/-- **The token-loop body for token `t`, with its reads**: inside `k22Extra` and `W`. -/
theorem genK22_tokBody_read (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (ht : t < L.numTokens) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hWL : k22LocalW c.storage ⊆ W) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (fun f => K22BodyInv L rank bx tx t W f ∧
        RegionsIn k22SegReadNames (k22Extra L rank) f) W (k22Extra L rank ∪ W)
      (stmtsFx c (tokA ++ [dl140Stmt]) (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  refine Fx.framed_stmts c _ _ fun s hs => ?_
  rcases List.mem_append.1 hs with hs | hs
  · exact genK22_tokA_read L rank bx tx t W c plan hctx ha hWL s hs
  · simp only [List.mem_singleton] at hs
    subst hs
    have h140 := Fx.framed_mono hV (Set.union_subset_union_right _ hV)
      (genK22_dl140_read L rank bx tx t W c (Ops.threadLibraryAt c.mode c.support c.rounding plan)
        ht htx h8 hV)
    intro f hf
    obtain ⟨⟨htok, hRW⟩, hSR⟩ := hf
    obtain ⟨hw, hrd, hg⟩ := h140 f ⟨htok, k22Reads_of_seg hSR⟩
    refine ⟨hw, hrd, fun g hgr => ?_⟩
    obtain ⟨⟨htok', -⟩, hfr⟩ := hg g hgr
    obtain ⟨hn, -, -⟩ := loop_fields c _ hgr
    exact ⟨⟨⟨htok', fun n hn' r hm => hRW n hn' r (by rw [hn] at hm; exact hm)⟩,
      fun n hn' r hm => hSR n hn' r (by rw [hn] at hm; exact hm)⟩, hfr⟩

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The token loop `DL:127`, with its reads.** Besides `genK22_tokLoop_framed`, the loop reads
only inside `k22Extra` and `k22TokLoopW`; its header reads nothing. -/
theorem genK22_tokLoop_read (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Framed (fun f => K22LoopInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f ∧
        RegionsIn k22SegReadNames (k22Extra L rank) f)
      (k22TokLoopW L rank bx tx c.storage) (k22Extra L rank ∪ k22TokLoopW L rank bx tx c.storage)
      (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  rw [tokLoop_eq]
  refine Fx.framed_loopR (Q := fun b f => (∃ t : Fin L.numTokens,
      (t ∈ L.stridedTokens tx ∧ b = [(`i, Expr.Scalar.integer (t.val : Int))]) ∧
        K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f) ∧
        RegionsIn k22SegReadNames (k22Extra L rank) f)
    (l := ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩)
    c _ rfl (fun f σ hf hm => ?_) (fun f _ p hp => ?_) (fun f pl hf hp b hb f' hf' => ?_)
    (fun b => ?_)
  · obtain ⟨⟨h0, h1, h2, h3, h4, h5⟩, hs⟩ := hf
    exact ⟨⟨h0.stable (fun _ _ => rfl) rfl hm, h1, h2, h3, h4, h5⟩, hs⟩
  · simp [planReads, loopValues, tokenRange, Expr.evalReads] at hp
  · obtain ⟨⟨h0, -, hi, -, hN, hT⟩, -⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    obtain ⟨t, htm, rfl⟩ := List.mem_map.1 hb
    obtain ⟨⟨h0', hj', hi', hR', -, -⟩, hs'⟩ := hf'
    refine ⟨⟨t, ⟨htm, rfl⟩, ⟨h0'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
      regionsIn_ints (by simp) hR'⟩, regionsIn_ints (by simp) hs'⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · simp
    · simpa [List.contains_cons] using hj'
  · rintro f ⟨⟨t, ht, hf⟩, hs⟩
    obtain ⟨hw, hr, hg⟩ := genK22_tokBody_read L rank bx tx t.val _ c plan hctx ha t.isLt htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t, ht.1, hp⟩)) fun p hp => .inr hp) f ⟨hf, hs⟩
    exact ⟨hw, hr, fun g hgr => ⟨⟨⟨t, ht, (hg g hgr).1.1⟩, (hg g hgr).1.2⟩, (hg g hgr).2⟩⟩

/-- **The whole rank segment `DL:122–145`, with its reads.** From every frame with the carried
facts (`K22SegInv`) and the segment's read names bound inside `k22Extra`, the segment reads only
inside `k22Extra` and `k22TokLoopW`, besides `genK22C_rankSeg_framed`'s write bound and frame. -/
theorem genK22C_rankSeg_read (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Framed (fun f => K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f ∧
        RegionsIn k22SegReadNames (k22Extra L rank) f)
      (k22TokLoopW L rank bx tx c.storage) (k22Extra L rank ∪ k22TokLoopW L rank bx tx c.storage)
      (stmtsFx c (rankSeg cfg clearCfg) (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  have hk := contractsSoundAt_threadLibraryAt c k22Plan
  have hA : LocalAllocsIn c.storage rankHeadScalars (k22TokLoopW L rank bx tx c.storage) := by
    intro n hn p hp hreg
    refine .inl (.inl ⟨hp, n, ?_, hreg⟩)
    simp only [rankHeadScalars, List.mem_cons, List.not_mem_nil, or_false] at hn ⊢
    rcases hn with rfl | rfl <;> simp
  rw [genK22C_rankSeg_eq cfg clearCfg h hr]
  refine Fx.framed_stmts c _ _ fun s hs => ?_
  rcases List.mem_append.1 hs with hs | hs
  · have hR := stmtFx_boundedR (Nr := k22SegReadNames) (local_mem_k22Extra L rank) c k22Plan s
      (by rw [hctx]; exact (rankHead_readsOk s hs).1) (rankHead_readsOk s hs).2
    have hseg := rankHead_segOk s hs
    rw [← hctx] at hseg
    have hb := Fx.framed_of_bounded (stmtFx_boundedL c hA k22Plan s hseg)
      (stmtFx_sound_lib c hk ha s)
    have hb' : Fx.Framed (K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
        (k22TokLoopW L rank bx tx c.storage) Set.univ
        (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
      refine Fx.framed_swap (Fx.framed_extend hb fun f g _ hq hg hm => ?_)
      obtain ⟨h0, h1, h2, h3, h4, h5⟩ := hq
      simp only [rankHead, List.mem_cons, List.not_mem_nil, or_false] at hs
      rcases hs with rfl | rfl | rfl | rfl
      · have hfind : c.allocs.find? (·.name == `expert_begin) =
            some ⟨`expert_begin, .var (.string "int32") none⟩ := by rw [hctx]; rfl
        simp only [stmtFx, hfind] at hg
        obtain ⟨r, rfl, -⟩ := allocate_eq c f g ⟨`expert_begin, .var (.string "int32") none⟩ hg
        refine ⟨h0.stable (fun n hn => ?_) rfl hm, by simpa [List.contains_cons] using h1,
          by simpa [List.contains_cons] using h2, regionsIn_cons h3 (by decide) _,
          (lookup_cons_ne (by decide)).trans h4, (lookup_cons_ne (by decide)).trans h5⟩
        simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
      · simp only [stmtFx, stepFx] at hg
        have hn := step_store_names hg
        obtain ⟨hx, hfl⟩ := step_fields hg
        exact ⟨h0.stable (fun n _ => by rw [hn]) hfl hm, by rw [hx]; exact h1,
          by rw [hx]; exact h2, fun m hm' r hmem => h3 m hm' r (by rw [hn] at hmem; exact hmem),
          by rw [hn]; exact h4, by rw [hn]; exact h5⟩
      · have hfind : c.allocs.find? (·.name == `expert_end) =
            some ⟨`expert_end, .var (.string "int32") none⟩ := by rw [hctx]; rfl
        simp only [stmtFx, hfind] at hg
        obtain ⟨r, rfl, -⟩ := allocate_eq c f g ⟨`expert_end, .var (.string "int32") none⟩ hg
        refine ⟨h0.stable (fun n hn => ?_) rfl hm, by simpa [List.contains_cons] using h1,
          by simpa [List.contains_cons] using h2, regionsIn_cons h3 (by decide) _,
          (lookup_cons_ne (by decide)).trans h4, (lookup_cons_ne (by decide)).trans h5⟩
        simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
        rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
      · simp only [stmtFx, stepFx] at hg
        have hn := step_store_names hg
        obtain ⟨hx, hfl⟩ := step_fields hg
        exact ⟨h0.stable (fun n _ => by rw [hn]) hfl hm, by rw [hx]; exact h1,
          by rw [hx]; exact h2, fun m hm' r hmem => h3 m hm' r (by rw [hn] at hmem; exact hmem),
          by rw [hn]; exact h4, by rw [hn]; exact h5⟩
    refine Fx.framed_reads (Fx.framed_extend hb' fun f g _ hq hg _ => (hR f hq).2.2 g hg)
      fun f hf => ?_
    exact ((hR f hf.2).2.1).trans Set.subset_union_left
  · simp only [List.mem_singleton] at hs
    subst hs
    intro f hf
    obtain ⟨⟨hl, hrh⟩, hs⟩ := hf
    obtain ⟨hw, hrd, hg⟩ := genK22_tokLoop_read L rank bx tx c k22Plan hctx ha h256 htx h8 f ⟨hl, hs⟩
    refine ⟨hw, hrd, fun g hgr => ?_⟩
    obtain ⟨⟨hl', hs'⟩, hfr⟩ := hg g hgr
    obtain ⟨hn, -, -⟩ := loop_fields c _ (by rw [tokLoop_eq] at hgr; exact hgr)
    exact ⟨⟨⟨hl', fun n hn' r hm => hrh n hn' r (by rw [hn] at hm; exact hm)⟩, hs'⟩, hfr⟩

/-- **`OccSim`'s read clause for the rank segment, with the hand block.** Every cell the generated
rank segment reads, from a frame satisfying `K22SegInv` with its read names bound inside
`k22Extra`, is extra or the `k22φ` image of a store of the hand block `k22HandBlock`
(relaxation 1: `DL:143` reads the cell it writes). -/
theorem genK22C_rankSeg_occRead (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (hbx : L.smBegin ≤ bx)
    (f : Expr.Frame) (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f) (a : Agent) :
    ∀ p ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f,
      p ∈ k22Extra L rank ∨ ∃ q, p = k22φ L q ∧ ∃ y ∈ k22HandBlock L rank cfg bx tx a,
        y.access q .load .plain ∨ y.access q .store .plain := by
  intro p hp
  rcases (genK22C_rankSeg_read cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 f
      ⟨hf, hs⟩).2.1 hp with he | hw
  · exact .inl he
  · rcases k22TokLoopW_sub L rank bx tx c.storage hw with he | ⟨q, hq, rfl⟩
    · exact .inl he
    · obtain ⟨y, hy, hya⟩ := k22HandBlock_hys L rank cfg bx tx a hbx q hq
      exact .inr ⟨q, rfl, y, hy, .inr hya⟩

/-! ## 19. Round 10: `OccSim` for the rank segment (plan §6 step 3)

Under `RankClearBarrier` (the barrier-inserted version), with `LoweredAllocs`' records. A must-write
calculus `Fx.Must P M F` (every successful run of `F` from a frame with `P` declares a write to
every cell of `M`) with rules for sequences (`Fx.must_seq_left`, `Fx.must_seq_right`), iteration,
scopes, computed values, branches, loops (`Fx.must_loop`) and statement lists
(`Fx.must_stmts_last`). `genK22C_rankSeg_tokWrites`: a successful run of the rank segment from a
frame satisfying `K22SegInv` writes the `k22φ` image of every hand token store
`is_token_in_rank[t, rankBegin + col]`, since both arms of `DL:141` start with the store
`DL:142`/`DL:145`.

`k22HandRun_cases` gives every event of the hand rank block: a store by the hand thread
`layoutThread rank bx tx`, of a token cell with its flag or of a shared cell with its count. From it
`genK22_rankSeg_occAgent` (the first clause of `OccSim`), `genK22_rankSeg_occLoad` (the hand block
loads nothing), `k22HandBlock_shZero` (relaxation 3: a zero count has its image in `k22RankCleared`
and every hand store to it stores 0) and `genK22C_rankSeg_occCover` (store coverage).
`genK22C_rankSeg_occSim` assembles the five clauses of `OccSim` for the rank segment.

**Remaining premise of the assembly.** Store coverage of a shared cell
`tokens_per_rank_per_thread[tx, col]` whose hand count `threadRankCount bx tx col` is nonzero needs
the generated run to execute `DL:143` at that column: the `DL:141` guard reads `is_in_rank`, which
`DL:128–138` compute from the `topk_idx` cells. That is a value correspondence between the
generated memory and `L.topkIdx`, which no frame premise carries yet; it stays the hypothesis
`hsh` of `genK22C_rankSeg_occCover` and `genK22C_rankSeg_occSim`. -/

/-- UNSIGNED helper. Every successful run of `F` from a frame with `P` declares a write to every
cell of `M`. -/
def Fx.Must (P : Expr.Frame → Prop) (M : Set Addr) (F : Fx) : Prop :=
  ∀ f, P f → ∀ g, F.run f = .ok g → M ⊆ F.writes f

theorem Fx.must_pre {P P' : Expr.Frame → Prop} {M : Set Addr} {F : Fx} (hP : ∀ f, P f → P' f)
    (h : Fx.Must P' M F) : Fx.Must P M F :=
  fun f hf g hg => h f (hP f hf) g hg

theorem Fx.must_mono {P : Expr.Frame → Prop} {M N : Set Addr} {F : Fx} (h : Fx.Must P M F)
    (hN : N ⊆ M) : Fx.Must P N F :=
  fun f hf g hg => hN.trans (h f hf g hg)

theorem Fx.must_union {P : Expr.Frame → Prop} {M N : Set Addr} {F : Fx} (h1 : Fx.Must P M F)
    (h2 : Fx.Must P N F) : Fx.Must P (M ∪ N) F :=
  fun f hf g hg => Set.union_subset (h1 f hf g hg) (h2 f hf g hg)

theorem Fx.must_fail {P : Expr.Frame → Prop} {M : Set Addr} (e : String) :
    Fx.Must P M (Fx.fail e) := by
  intro f _ g hg
  simp [Fx.fail] at hg

theorem Fx.must_step {P : Expr.Frame → Prop} {M : Set Addr} {s : Statement}
    (h : ∀ f, P f → M ⊆ Expr.stepWrites f s) : Fx.Must P M (stepFx s) :=
  fun f hf _ _ => h f hf

/-- The first part of a sequence runs whenever the sequence does. -/
theorem Fx.must_seq_left {P : Expr.Frame → Prop} {M : Set Addr} {a b : Fx}
    (ha : Fx.Must P M a) : Fx.Must P M (Fx.seq a b) := by
  intro f hf g hg
  cases hrun : a.run f with
  | error e => simp [Fx.seq, hrun, bind, Except.bind] at hg
  | ok g₁ =>
    simp only [Fx.seq, hrun]
    exact Set.subset_union_of_subset_left (ha f hf g₁ hrun) _

/-- The second part of a sequence runs from the frame the framed first part leaves. -/
theorem Fx.must_seq_right {P : Expr.Frame → Prop} {W R M : Set Addr} {a b : Fx}
    (ha : Fx.Framed P W R a) (hb : Fx.Must P M b) : Fx.Must P M (Fx.seq a b) := by
  intro f hf g hg
  obtain ⟨-, -, hap⟩ := ha f hf
  cases hrun : a.run f with
  | error e => simp [Fx.seq, hrun, bind, Except.bind] at hg
  | ok g₁ =>
    simp only [Fx.seq, hrun] at hg ⊢
    exact Set.subset_union_of_subset_right (hb g₁ (hap g₁ hrun).1 g hg) _

theorem Fx.must_iter {β : Type} {P : Expr.Frame → Prop} {W R : Set Addr} {k : β → Fx}
    {M : β → Set Addr} : ∀ xs : List β, (∀ x ∈ xs, Fx.Framed P W R (k x)) →
      (∀ x ∈ xs, Fx.Must P (M x) (k x)) → Fx.Must P {p | ∃ x ∈ xs, p ∈ M x} (Fx.iter k xs)
  | [], _, _ => fun _ _ _ _ p ⟨x, hx, _⟩ => absurd hx List.not_mem_nil
  | x :: xs, hf, hm => by
    have he : {p | ∃ y ∈ x :: xs, p ∈ M y} = M x ∪ {p | ∃ y ∈ xs, p ∈ M y} := by
      ext p; simp
    rw [he]
    exact Fx.must_union (Fx.must_seq_left (hm x (by simp)))
      (Fx.must_seq_right (hf x (by simp))
        (Fx.must_iter xs (fun y hy => hf y (by simp [hy])) (fun y hy => hm y (by simp [hy]))))

theorem Fx.must_scope {P Q : Expr.Frame → Prop} {M : Set Addr} {bs : List (Name × Expr.Scalar)}
    {body : Fx}
    (hQ : ∀ f, P f → Q { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed })
    (hb : Fx.Must Q M body) : Fx.Must P M (Fx.scope bs body) := by
  intro f hf g hg
  simp only [Fx.scope, iteration] at hg
  obtain ⟨after, ha, -⟩ := Expr.bind_ok hg
  exact hb _ (hQ f hf) after ha

theorem Fx.must_cond {α : Type} {P : Expr.Frame → Prop} {M : Set Addr}
    {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr} {k : α → Fx}
    (hk : ∀ f x, P f → g f = .ok x → Fx.Must P M (k x)) : Fx.Must P M (Fx.cond g G k) := by
  intro f hf h hr
  cases hg : g f with
  | error e => simp [Fx.cond, hg, bind, Except.bind] at hr
  | ok x =>
    have hr' : (k x).run f = .ok h := by simpa [Fx.cond, hg, bind, Except.bind] using hr
    simp only [Fx.cond, hg]
    exact hk f x hf hg f hf h hr'

/-- **The loop rule, must-write.** With the frame-aware loop premises of `Fx.framed_loop`, if every
iteration's body writes `N b` and the plan's iterations cover `M`, the loop writes `M`. -/
theorem Fx.must_loop {P : Expr.Frame → Prop} {Q : List (Name × Expr.Scalar) → Expr.Frame → Prop}
    {W M : Set Addr} {N : List (Name × Expr.Scalar) → Set Addr} (ctx : Worker) (lib : Ops.Library)
    {bs : List Name} {iter : Name} {args : List Argument} {code : List Statement} {l : LoopForm}
    (hl : (Statement.loop bs iter args code).loopForm = .ok l)
    (hP : ∀ f (σ : DistState), P f → (∀ p, p ∉ W → σ.cell p = f.memory.cell p) →
      P { f with memory := σ })
    (hplan : ∀ f plan, P f → loopPlan f l = .ok plan → ∀ b ∈ plan, ∀ f', P f' →
      Q b { f' with names := b ++ f'.names, fixed := b.map Prod.fst ++ f'.fixed })
    (hb : ∀ b, Fx.Framed (Q b) W Set.univ (stmtsFx ctx code lib))
    (hm : ∀ b, Fx.Must (Q b) (N b) (stmtsFx ctx code lib))
    (hM : ∀ f plan, P f → loopPlan f l = .ok plan → M ⊆ {p | ∃ b ∈ plan, p ∈ N b}) :
    Fx.Must P M (stmtFx ctx (.loop bs iter args code) lib) := by
  simp only [stmtFx]
  split
  · rename_i l' hl'
    rw [hl] at hl'
    cases hl'
    exact Fx.must_cond fun f plan hf hp => Fx.must_mono
      (Fx.must_iter plan (fun b hb' => Fx.framed_scope hP (hplan f plan hf hp b hb') (hb b))
        (fun b hb' => Fx.must_scope (hplan f plan hf hp b hb') (hm b))) (hM f plan hf hp)
  · rename_i e he
    rw [hl] at he
    cases he

/-- The last statement of a list runs from the frame its framed prefix leaves. -/
theorem Fx.must_stmts_last {P : Expr.Frame → Prop} {W R M : Set Addr} (ctx : Worker)
    (lib : Ops.Library) : ∀ (pre : List Statement) (s : Statement),
      (∀ s' ∈ pre, Fx.Framed P W R (stmtFx ctx s' lib)) → Fx.Must P M (stmtFx ctx s lib) →
        Fx.Must P M (stmtsFx ctx (pre ++ [s]) lib)
  | [], s, _, h => by
    simp only [List.nil_append, stmtsFx]
    exact Fx.must_seq_left h
  | s' :: pre, s, hp, h => by
    simp only [List.cons_append, stmtsFx]
    exact Fx.must_seq_right (hp s' (by simp))
      (Fx.must_stmts_last ctx lib pre s (fun x hx => hp x (by simp [hx])) h)

/-! ### The token stores of the rank segment -/

open private lookupView read from VeriTile.TileLang.DSL.Expr in
/-- `DL:142`/`DL:145` at column `col` writes the `k22φ` image of the hand token store. -/
theorem genK22_dl142_must (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (ht : t < L.numTokens) (hcol : col < L.rankCount bx) (b : Bool) :
    Fx.Must (K22ColInv L rank bx tx t col W)
      {k22φ L (Layout.isTokenInRankAddr rank t (L.rankBegin bx + col))} (stepFx (dl142Stmt b)) := by
  refine Fx.must_step fun f hf => ?_
  obtain ⟨⟨⟨r, hn, hbase, hax⟩, -, -, -, -⟩, hi, hj⟩ := hf
  rw [genK22_dl142_k22φ L f rank t (L.rankBegin bx + col) L.numTokens r hn hbase hax
    (eval_ident hi) (eval_ident hj) ht (L.rankBegin_add_lt_numRanks hcol) b]

/-- `DL:141` writes the token store at column `col` in either arm. -/
theorem genK22_dl141_must (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (hcol : col < L.rankCount bx) :
    Fx.Must (K22ColInv L rank bx tx t col W)
      {k22φ L (Layout.isTokenInRankAddr rank t (L.rankBegin bx + col))}
      (stmtFx c (.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]) lib) := by
  simp only [stmtFx]
  refine Fx.must_cond fun f x hf hx => ?_
  clear hx hf
  cases x
  case boolean b =>
    cases b
    · show Fx.Must _ _ (stmtsFx c [dl142Stmt Bool.false] lib)
      simp only [stmtsFx]
      exact Fx.must_seq_left (genK22_dl142_must L rank bx tx t col W ht hcol _)
    · show Fx.Must _ _ (stmtsFx c [dl142Stmt Bool.true, dl143Stmt] lib)
      simp only [stmtsFx]
      exact Fx.must_seq_left (genK22_dl142_must L rank bx tx t col W ht hcol _)
  all_goals exact Fx.must_fail _

/-- **`DL:140` writes every token store of token `t`**: the `k22φ` images of
`isTokenInRankAddr rank t (rankBegin + col)`, `col < rankCount`, in every successful run. -/
theorem genK22_dl140_must (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Must (fun f => K22Base L rank bx tx W f ∧ f.names.lookup `i = some (.integer t) ∧
        f.fixed.contains `j = Bool.false)
      (k22TokW L rank bx t) (stmtFx c dl140Stmt lib) := by
  refine Fx.must_loop (Q := fun b f => ∃ col, (col < L.rankCount bx ∧
      b = [(`j, Expr.Scalar.integer ((L.rankBegin bx + col : Nat) : Int))]) ∧
        K22ColInv L rank bx tx t col W f)
    (W := k22TokW L rank bx t ∪ k22ShW L rank bx tx)
    (N := fun b => {p | ∃ col, b = [(`j, Expr.Scalar.integer ((L.rankBegin bx + col : Nat) : Int))] ∧
      p = k22φ L (Layout.isTokenInRankAddr rank t (L.rankBegin bx + col))})
    c lib dl140_loopForm (fun f σ hf hm => ?_) (fun f plan hf hp b hb f' hf' => ?_) (fun b => ?_)
    (fun b => ?_) (fun f plan hf hp => ?_)
  · obtain ⟨hb, hi, hj⟩ := hf
    exact ⟨hb.stable (fun _ _ => rfl) rfl (fun p hp => hm p fun h => hp (hV h)), hi, hj⟩
  · obtain ⟨⟨_, _, _, ⟨r4, h4, -, h4e⟩, ⟨r5, h5, -, h5e⟩⟩, -, hjf⟩ := hf
    rw [genK22_dl140_plan hjf h4e h5e] at hp
    cases hp
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hb
    rw [List.mem_range] at hk
    obtain ⟨hb', hi', -⟩ := hf'
    refine ⟨k, ⟨hk, rfl⟩, hb'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · exact (lookup_cons_ne (by decide)).trans hi'
    · simp
  · simp only [stmtsFx]
    refine Fx.framed_seq (Fx.framed_exists fun col hc => ?_) (Fx.framed_ok _ _ _)
    exact genK22_dl141_framed L rank bx tx t col W c lib ht htx h8 hc.1 hV
  · rintro f ⟨col, ⟨hc, rfl⟩, hf⟩ g hg p ⟨col', hb', rfl⟩
    have : col' = col := by simp at hb'; omega
    subst this
    simp only [stmtsFx] at hg ⊢
    exact Fx.must_seq_left (genK22_dl141_must L rank bx tx t col' W c lib ht hc) f hf g hg rfl
  · obtain ⟨⟨_, _, _, ⟨r4, h4, -, h4e⟩, ⟨r5, h5, -, h5e⟩⟩, -, hjf⟩ := hf
    rw [genK22_dl140_plan hjf h4e h5e] at hp
    cases hp
    rintro p ⟨col, hc, rfl⟩
    exact ⟨_, List.mem_map.2 ⟨col, List.mem_range.2 hc, rfl⟩, col, rfl, rfl⟩

/-- The token-loop body for token `t` writes every token store of `t`. -/
theorem genK22_tokBody_must (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (ht : t < L.numTokens) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hWL : k22LocalW c.storage ⊆ W) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Must (K22BodyInv L rank bx tx t W) (k22TokW L rank bx t)
      (stmtsFx c (tokA ++ [dl140Stmt]) (Ops.threadLibraryAt c.mode c.support c.rounding plan)) :=
  Fx.must_stmts_last c _ tokA dl140Stmt
    (fun s hs => genK22_tokBody_framedEach L rank bx tx t W c plan hctx ha ht htx h8 hWL hV s
      (List.mem_append_left _ hs))
    (Fx.must_pre (fun _ hf => hf.1) (genK22_dl140_must L rank bx tx t W c _ ht htx h8 hV))

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The token loop `DL:127` writes every hand token store**: the `k22φ` images of
`isTokenInRankAddr rank t (rankBegin + col)` for `t ∈ stridedTokens tx` and `col < rankCount`, in
every successful run. -/
theorem genK22_tokLoop_must (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Must (K22LoopInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      {p | ∃ t ∈ L.stridedTokens tx, p ∈ k22TokW L rank bx t.val}
      (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  rw [tokLoop_eq]
  refine Fx.must_loop (Q := fun b f => ∃ t : Fin L.numTokens,
      (t ∈ L.stridedTokens tx ∧ b = [(`i, Expr.Scalar.integer (t.val : Int))]) ∧
        K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f)
    (W := k22TokLoopW L rank bx tx c.storage)
    (N := fun b => {p | ∃ t : Fin L.numTokens, b = [(`i, Expr.Scalar.integer (t.val : Int))] ∧
      p ∈ k22TokW L rank bx t.val})
    (l := ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩)
    c _ rfl (fun f σ hf hm => ?_) (fun f pl hf hp b hb f' hf' => ?_) (fun b => ?_) (fun b => ?_)
    (fun f pl hf hp => ?_)
  · obtain ⟨h0, h1, h2, h3, h4, h5⟩ := hf
    exact ⟨h0.stable (fun _ _ => rfl) rfl hm, h1, h2, h3, h4, h5⟩
  · obtain ⟨h0, -, hi, -, hN, hT⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    obtain ⟨t, htm, rfl⟩ := List.mem_map.1 hb
    obtain ⟨h0', hj', hi', hR', -, -⟩ := hf'
    refine ⟨t, ⟨htm, rfl⟩, ⟨h0'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
      regionsIn_ints (by simp) hR'⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · simp
    · simpa [List.contains_cons] using hj'
  · refine Fx.framed_exists fun t ht => ?_
    exact genK22_tokBody_framed L rank bx tx t.val _ c plan hctx ha t.isLt htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t, ht.1, hp⟩)) fun p hp => .inr hp)
  · rintro f ⟨t, ⟨ht, rfl⟩, hf⟩ g hg p ⟨t', hb', hp⟩
    have : t' = t := by
      simp only [List.cons.injEq, Prod.mk.injEq, Expr.Scalar.integer.injEq, Nat.cast_inj,
        true_and, and_true] at hb'
      exact Fin.ext hb'.symm
    subst this
    exact genK22_tokBody_must L rank bx tx t'.val _ c plan hctx ha t'.isLt htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t', ht, hp⟩)) fun p hp => .inr hp) f hf g hg hp
  · obtain ⟨h0, -, hi, -, hN, hT⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    rintro p ⟨t, ht, hp⟩
    exact ⟨_, List.mem_map.2 ⟨t, ht, rfl⟩, t, rfl, hp⟩

/-- **The rank segment writes every hand token store.** A successful run of `DL:122–145` from a
frame satisfying `K22SegInv` writes the `k22φ` image of `isTokenInRankAddr rank t (rankBegin + col)`
for every `t ∈ stridedTokens tx` and `col < rankCount`. -/
theorem genK22C_rankSeg_tokWrites (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Must (K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      {p | ∃ t ∈ L.stridedTokens tx, p ∈ k22TokW L rank bx t.val}
      (stmtsFx c (rankSeg cfg clearCfg) (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  rw [genK22C_rankSeg_eq cfg clearCfg h hr]
  exact Fx.must_stmts_last c _ rankHead tokLoop
    (fun s hs => genK22C_rankSeg_framedEach L rank bx tx c hctx ha h256 htx h8 s
      (List.mem_append_left _ hs))
    (Fx.must_pre (fun _ hf => hf.1) (genK22_tokLoop_must L rank bx tx c _ hctx ha h256 htx h8))

/-! ### The hand rank block, event by event -/

/-- The column bound of the rank-block PCs. -/
def RankPCOk (L : LayoutParams) (bx : Nat) : K22PC → Prop
  | .rankTokStore _ col => col < L.rankCount bx
  | .rankShStore col => col < L.rankCount bx
  | _ => True

/-- **The hand rank run, event by event.** Every emission of `k22HandRun` from a rank-block PC
with its column in range is by the hand thread `layoutThread rank bx tx`, and is a plain store of
the block: a token store `is_token_in_rank[t, rankBegin + col]` of a strided token, or the shared
store `tokens_per_rank_per_thread[tx, col]` carrying the count `threadRankCount bx tx col`. -/
theorem k22HandRun_cases (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (hpos : 0 < L.rankCount bx) :
    ∀ (n : Nat) (pc : K22PC), RankPCOk L bx pc → ∀ e ∈ k22HandRun L rank cfg bx tx n pc,
      e.actor = Layout.layoutThread rank bx tx ∧
      ((∃ t ∈ L.stridedTokens tx, ∃ col, col < L.rankCount bx ∧
          e.event = .access .store (Layout.isTokenInRankAddr rank t.val (L.rankBegin bx + col)) .plain) ∨
        ∃ col, col < L.rankCount bx ∧
          e.event = .access .store (Layout.shRankAddr rank bx tx col) .plain ∧
          e.data = .store (.of .nat (L.threadRankCount bx tx col)))
  | 0, _, _, e, he => by simp [k22HandRun] at he
  | n + 1, pc, hpc, e, he => by
    cases pc with
    | rankTokStore i col =>
      by_cases hi : i < (L.stridedTokens tx).length
      · simp only [k22HandRun, isRankStorePC, if_true, Layout.k22Next, hi, ↓reduceDIte] at he
        rcases List.mem_cons.1 he with rfl | he
        · exact ⟨rfl, .inl ⟨_, List.getElem_mem hi, col, hpc, rfl⟩⟩
        · refine k22HandRun_cases L rank cfg bx tx hpos n _ ?_ e he
          split_ifs <;> simp only [RankPCOk] <;> omega
      · simp [k22HandRun, isRankStorePC, Layout.k22Next, hi] at he
    | rankShStore col =>
      simp only [k22HandRun, isRankStorePC, if_true, Layout.k22Next] at he
      rcases List.mem_cons.1 he with rfl | he
      · exact ⟨rfl, .inr ⟨col, hpc, rfl, rfl⟩⟩
      · refine k22HandRun_cases L rank cfg bx tx hpos n _ ?_ e he
        split_ifs <;> simp only [RankPCOk]
        omega
    | _ => simp [k22HandRun, isRankStorePC] at he

/-- The start PC of a rank CTA thread has its column in range. -/
theorem k22StartPC_rankOk (L : LayoutParams) {bx tx : Nat} (hpos : 0 < L.rankCount bx) :
    RankPCOk L bx (k22StartPC L bx tx) := by
  unfold k22StartPC
  split_ifs <;> simp only [RankPCOk] <;> omega

/-- **`OccSim`'s first clause for the rank segment.** Every occurrence of the hand rank block of
the generated thread `.thread (layoutCta rank bx) w tx` is an event issued by its hand agent
`simAgent`, with that actor. -/
theorem genK22_rankSeg_occAgent (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx w : Nat) (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs) :
    ∀ y ∈ k22HandBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx)),
      ∃ e, y = .issued (simAgent (.thread (Layout.layoutCta rank bx) w tx)) e ∧
        e.actor = simAgent (.thread (Layout.layoutCta rank bx) w tx) := by
  intro y hy
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
  have hpos := L.rankCount_pos hbx hb
  exact ⟨e, rfl, (k22HandRun_cases L rank cfg bx tx hpos _ _ (k22StartPC_rankOk L hpos) e he).1⟩

/-- **Relaxation 3 for the rank block.** A shared store `tokens_per_rank_per_thread[tx, col]` of
the hand block whose count is 0 has its image in the clear class `k22RankCleared`, and every
hand store to that address stores 0. -/
theorem k22HandBlock_shZero (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (a : Agent) (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) {col : Nat} (hc : col < L.rankCount bx)
    (hz : L.threadRankCount bx tx col = 0) :
    k22φ L (Layout.shRankAddr rank bx tx col) ∈ k22RankCleared L rank ∧
      ∀ e, Occurrence.issued a e ∈ k22HandBlock L rank cfg bx tx a →
        e.event = .access .store (Layout.shRankAddr rank bx tx col) .plain →
        e.data = .store (.of .nat 0) := by
  have hpos := L.rankCount_pos hbx hb
  have hle := L.rankCount_le_ranksPerSM bx
  refine ⟨⟨bx, tx, col, hbx, hb, htx, by omega, k22φ_shRank L rank bx tx col⟩, ?_⟩
  intro e he hev
  obtain ⟨e', he', hee⟩ := List.mem_map.1 he
  injection hee with _ hee
  subst hee
  obtain ⟨-, ⟨t, -, c', -, hev'⟩ | ⟨c', -, hev', hd⟩⟩ :=
    k22HandRun_cases L rank cfg bx tx hpos _ _ (k22StartPC_rankOk L hpos) e' he'
  · rw [hev] at hev'
    simp [Layout.shRankAddr, Layout.isTokenInRankAddr] at hev'
  · rw [hev] at hev'
    simp only [Layout.shRankAddr, Event.access.injEq, Addr.mk.injEq, true_and, and_true] at hev'
    have := (Nat.pair_eq_pair.1 hev').2
    subst this
    rw [hd, hz]

/-- The hand rank block loads nothing (`OccSim`'s third clause holds for every read set). -/
theorem genK22_rankSeg_occLoad (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx : Nat) (a : Agent) (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs) (R : Set Addr) :
    ∀ q, (∃ y ∈ k22HandBlock L rank cfg bx tx a, y.access q .load .plain) → q ∈ R := by
  rintro q ⟨y, hy, hq⟩
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
  have hpos := L.rankCount_pos hbx hb
  obtain ⟨-, ⟨t, -, col, -, hev⟩ | ⟨col, -, hev, -⟩⟩ :=
    k22HandRun_cases L rank cfg bx tx hpos _ _ (k22StartPC_rankOk L hpos) e he <;>
  simp [Occurrence.access, hev, Event.accesses] at hq

/-- **`OccSim`'s second clause (store coverage) for the rank segment.** For a successful run of the
segment from a frame satisfying `K22SegInv`, every hand store of the block has its `k22φ` image in
the segment's write set, or (relaxation 3) in `k22RankCleared` with every hand store to it storing
0. The token stores are covered by `genK22C_rankSeg_tokWrites` and the zero-count shared stores by
`k22HandBlock_shZero`; `hsh` is the remaining value obligation, the shared stores with a nonzero
count. -/
theorem genK22C_rankSeg_occCover (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx w : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs)
    (f g : Expr.Frame) (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g)
    (hsh : ∀ col, col < L.rankCount bx → L.threadRankCount bx tx col ≠ 0 →
      k22φ L (Layout.shRankAddr rank bx tx col) ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f) :
    ∀ q, (∃ y ∈ k22HandBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx)),
        y.access q .store .plain) →
      k22φ L q ∈ (stmtsFx c (rankSeg cfg clearCfg)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f ∨
        (k22φ L q ∈ k22RankCleared L rank ∧
          ∀ e, Occurrence.issued (simAgent (.thread (Layout.layoutCta rank bx) w tx)) e ∈
              k22HandBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx)) →
            e.event = .access .store q .plain → e.data = .store (.of .nat 0)) := by
  rintro q ⟨y, hy, hq⟩
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
  have hpos := L.rankCount_pos hbx hb
  obtain ⟨-, ⟨t, ht, col, hc, hev⟩ | ⟨col, hc, hev, -⟩⟩ :=
    k22HandRun_cases L rank cfg bx tx hpos _ _ (k22StartPC_rankOk L hpos) e he
  · simp only [Occurrence.access, hev, Event.accesses, List.mem_singleton, Prod.mk.injEq,
      true_and, and_true] at hq
    subst hq
    exact .inl (genK22C_rankSeg_tokWrites cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 f hf
      g hrun ⟨t, ht, col, hc, rfl⟩)
  · simp only [Occurrence.access, hev, Event.accesses, List.mem_singleton, Prod.mk.injEq,
      true_and, and_true] at hq
    subst hq
    by_cases hz : L.threadRankCount bx tx col = 0
    · exact .inr (k22HandBlock_shZero L rank cfg bx tx _ hbx hb htx h8 hc hz)
    · exact .inl (hsh col hc hz)

/-- **`OccSim` for the rank segment.** Under `RankClearBarrier`, for the generated thread
`.thread (layoutCta rank bx) w tx` of a rank CTA and a successful run of the rank segment
`DL:122–145` from a frame satisfying `K22SegInv` whose read names are bound inside `k22Extra`, the
segment, with its read and write sets, stands for the hand rank block `k22HandBlock` in the sense
of `OccSim (k22φ L) (k22Extra L rank) (k22RankCleared L rank)`, given the value obligation `hsh`
of `genK22C_rankSeg_occCover`. -/
theorem genK22C_rankSeg_occSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx w : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs)
    (f g : Expr.Frame) (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f)
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g)
    (hsh : ∀ col, col < L.rankCount bx → L.threadRankCount bx tx col ≠ 0 →
      k22φ L (Layout.shRankAddr rank bx tx col) ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)
    (j off seen : Nat) :
    OccSim (k22φ L) (k22Extra L rank) (k22RankCleared L rank) (Layout.layoutCta rank bx) j off seen
      (.segment (.thread (Layout.layoutCta rank bx) w tx)
        ((stmtsFx c (rankSeg cfg clearCfg)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
        ((stmtsFx c (rankSeg cfg clearCfg)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f))
      (k22HandBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx))) :=
  ⟨genK22_rankSeg_occAgent L rank cfg bx tx w hbx hb,
    genK22C_rankSeg_occCover cfg clearCfg h hr L rank bx tx w c hctx ha h256 htx h8 hbx hb f g hf
      hrun hsh,
    genK22_rankSeg_occLoad L rank cfg bx tx _ hbx hb _,
    genK22C_rankSeg_occWrite_hand cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 hbx f hf _
      _ seen off,
    genK22C_rankSeg_occRead cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 hbx f hf hs _⟩

/-! ## 20. Round 10: `CurSim` at the clear barrier and at the DL-85 rank barrier (plan §6 step 4)

Under `RankClearBarrier` (the barrier-inserted version), with both DL-85 barriers.
`genK22C_body_split` gives the body's shape up to the clear barrier and `genK22C_clearBarrier_walk`
the walk of the whole body to it, from the runs of the heads `DL:78–93` and `DL:110–116`, the
guard values of `DL:95` (false) and `DL:118` (true) and the run of `DL:119–120`.
`genK22C_clearBarrier_curSim` (in §27 since round 16; vacuous without #2928, see §29): from the thread's start cursor, its next step is the clear barrier's
arrival `SyncCut.half c 256 0` (`CurSim.atClearBarrier`), and the round resumes at the arm after
the barrier at phase 2. `genK22C_rankBarrier_next`/`genK22C_rankBarrier_curSim`: from that cursor,
a successful run of the rank segment makes the next step the arrival `SyncCut.half c 256 2` of the
DL-85 rank barrier, related to the hand thread's phase-1 arrival by `CurSim.atBarrier`
(`genK22C_rankBarrier_eventSim` for both halves).

**Premises left named.** The runs and guard values of the head are hypotheses: deriving them needs
the symbolic run of `DL:78–120` from the launch's initial frame, with the parameter views behind
`LoweredAllocs`/`k22RankSegFrame`. So are the phase and thread-count lookups at the barriers, the
segment-start frame (`K22SegInv` and the read premise) at the cursor the round resumes. The
hand thread's arrival at `rankBarArrive` after the block is proved in §22. -/

/-- A site-free prefix followed by a site is the cursor's local code, and the site heads the
rest. -/
theorem takeWhile_site {sig : List Name} :
    ∀ (A : List Statement) (s : Statement) (r : List Statement),
      Macro.anyNestedList (Cursor.site sig) A = Bool.false → Cursor.site sig s = Bool.true →
        (A ++ s :: r).takeWhile (fun x => !Cursor.site sig x) = A ∧
          (A ++ s :: r).dropWhile (fun x => !Cursor.site sig x) = s :: r
  | [], s, r, _, hs => by simp [hs]
  | x :: A, s, r, hA, hs => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hA
    have hx := site_false_of_anyNested hA.1
    obtain ⟨h1, h2⟩ := takeWhile_site A s r hA.2 hs
    simp [hx, h1, h2]

/-- **The DL-85 rank barrier, both halves (generated side).** Under the premises of
`genK22C_rankBarrier_next`, the arrival `SyncCut.half c 256 2` is followed, at every resumption,
by the return `SyncCut.half c 256 3`, after which the thread resumes at the statements after the
barrier, `(armOf (dl118C cfg clearCfg)).drop 9 ++ B`, at phase 4, with the same signals and no
pending word or terminal. -/
theorem genK22C_rankBarrier_round (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (B : List Statement)
    {c : Cta} {g t : Nat}
    (htodo : p.todo = (armOf (dl118C cfg clearCfg)).drop 3 ++ B) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {f' : Expr.Frame}
    (hrun : (stmtsFx ctx (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok f')
    (hn : SyncCut.threadsOf f'.names = .ok 256) (hk : SyncCut.phaseOf f'.names = .ok 2) :
    ∃ k1, (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup ⟨ctx.agent, SyncCut.half c 256 2, .noValue⟩ [] k1 ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, SyncCut.half c 256 3, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = (armOf (dl118C cfg clearCfg)).drop 9 ++ B ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 4 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  obtain ⟨hsplit, hfree, hsite, -⟩ := genK22C_rankSeg cfg clearCfg h hr
  obtain ⟨hcode, hrest⟩ := takeWhile_site (sig := []) (rankSeg cfg clearCfg) barrier
    ((armOf (dl118C cfg clearCfg)).drop 9 ++ B) hfree hsite
  have hcode' : p.code = rankSeg cfg clearCfg := by
    simp only [Cursor.code, htodo, hsplit, hsig, List.append_assoc, List.cons_append]
    exact hcode
  have hrest' : p.rest = Cursor.syncThreads :: ((armOf (dl118C cfg clearCfg)).drop 9 ++ B) := by
    simp only [Cursor.rest, htodo, hsplit, hsig, List.append_assoc, List.cons_append]
    exact hrest
  have hk2 : SyncCut.phaseOf f'.names = .ok (2 * 1) := hk
  obtain ⟨k0, hk0, -⟩ := Cursor.syncThreads_round (layout := layout) hag hterm hrest' hn hk2
  have hres : (Nested.resume p p.rest).rest = p.rest := by
    rw [hrest']
    show (Cursor.syncThreads :: _).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  obtain ⟨k1, hk1, hround⟩ := Cursor.syncThreads_round (p := Nested.resume p p.rest)
    (layout := layout) hag (by simp [Nested.resume, hterm]) (hres.trans hrest') hn hk2
  refine ⟨k1, ?_, fun vs => ?_⟩
  · have hnf : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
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
  · obtain ⟨p1, hp1, hc1, ha1, hr1⟩ := hround vs
    refine ⟨p1, hp1, hc1, ha1, fun σ' => ?_⟩
    obtain ⟨k2, hk2, hr2⟩ := hr1 σ'
    refine ⟨k2, hk2, fun ws => ?_⟩
    obtain ⟨p2, hp2, ht2, hs2, -, -, hpe2, hte2, hph2, hth2⟩ := hr2 ws
    exact ⟨p2, hp2, ht2, hs2.trans hsig, hpe2, hte2, hph2, hth2⟩

/-- **The DL-85 rank barrier, generated side (plan §6 step 4).** Under `RankClearBarrier`, from a
cursor of a rank-CTA thread whose statements are the `DL:118` arm after the clear barrier
(`rankSeg`, the DL-85 rank barrier and the rest) at block-barrier phase 2, a successful run of the
rank segment makes the thread's next step the arrival of its second barrier, `SyncCut.half c 256 2`
(the F5 cut, phases 2 and 3; `genK22C_rank_barrier_events`). -/
theorem genK22C_rankBarrier_next (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (B : List Statement)
    {c : Cta} {g t : Nat}
    (htodo : p.todo = (armOf (dl118C cfg clearCfg)).drop 3 ++ B) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {f' : Expr.Frame}
    (hrun : (stmtsFx ctx (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok f')
    (hn : SyncCut.threadsOf f'.names = .ok 256) (hk : SyncCut.phaseOf f'.names = .ok 2) :
    ∃ k1, (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
      .emitGroup ⟨ctx.agent, SyncCut.half c 256 2, .noValue⟩ [] k1 := by
  obtain ⟨k1, hk1, -⟩ := genK22C_rankBarrier_round cfg clearCfg h hr ctx layout p B htodo hsig hpend
    hterm hag σ hrun hn hk
  exact ⟨k1, hk1⟩

/-- The hand thread's DL-85 rank barrier (`rankBarArrive`): the arrival on its phase 1. -/
theorem k22Next_rankBarArrive (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    Layout.k22Next L rank cfg bx tx .rankBarArrive =
      .emitGroup ⟨Layout.layoutThread rank bx tx,
        .bump ⟨.phase (Layout.layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
        (fun _ => .rankBarWait) := rfl

/-- **The DL-85 rank barrier's events correspond** (`EventSim` with hand phase 1 and one clear
barrier before it): the generated halves 2 and 3 stand for the hand arrival and return on phase 1,
whose threshold `1 * threads` is `1 * 256`. -/
theorem genK22C_rankBarrier_eventSim (L : LayoutParams) (rank : Rank) (bx : Nat)
    (h256 : L.threads = 256) :
    EventSim (Layout.layoutCta rank bx) 1 1
        (.bump ⟨.phase (Layout.layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩)
        (SyncCut.half (Layout.layoutCta rank bx) 256 2) ∧
      EventSim (Layout.layoutCta rank bx) 1 1
        (.wait (.phase (Layout.layoutCta rank bx) 1) .ge (1 * L.threads) (.atomic .cta .acquire))
        (SyncCut.half (Layout.layoutCta rank bx) 256 3) :=
  ⟨⟨2, rfl, rfl, rfl⟩, ⟨3, rfl, rfl, by rw [h256]; rfl⟩⟩

/-- **`CurSim` at the DL-85 rank barrier (plan §6 step 4).** Under the premises of
`genK22C_rankBarrier_next`, for the generated thread `.thread (layoutCta rank bx) g tx`: its next
step is the arrival `SyncCut.half c 256 2`, and that waiting cursor and the hand thread's waiting
cursor after its phase-1 arrival (`k22Next_rankBarArrive`) are related by `CurSim.atBarrier` (hand
phase 1, one clear barrier before). -/
theorem genK22C_rankBarrier_curSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (bx tx g : Nat) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (B : List Statement)
    (htodo : p.todo = (armOf (dl118C cfg clearCfg)).drop 3 ++ B) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (hag : ctx.agent = .thread (Layout.layoutCta rank bx) g tx)
    (σ : DistState) {f' : Expr.Frame}
    (hrun : (stmtsFx ctx (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok f')
    (hn : SyncCut.threadsOf f'.names = .ok 256) (hk : SyncCut.phaseOf f'.names = .ok 2)
    (body : List Statement) :
    ∃ k1, (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 2, .noValue⟩ [] k1 ∧
      CurSim L bx tx body (Layout.layoutCta rank bx) 1 1
        (some (.waiting ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 2, .noValue⟩ [] k1))
        (some (.waiting ⟨Layout.layoutThread rank bx tx,
          .bump ⟨.phase (Layout.layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
          (fun _ => .rankBarWait))) := by
  obtain ⟨k1, hk1⟩ := genK22C_rankBarrier_next cfg clearCfg h hr ctx layout p B htodo hsig hpend
    hterm hag σ hrun hn hk
  refine ⟨k1, hk1, .atBarrier _ _ k1 _ (by rw [hag]; rfl) ⟨2, rfl, rfl, rfl⟩⟩

/-- `DL:95` in `genBodyC`. -/
def dl95C (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : Statement :=
  (genBodyC cfg clearCfg)[8]?.getD .breakLoop

/-- **The shape of the barrier-inserted body up to the clear barrier.** With both DL-85 barriers
and the clear barrier, `genBodyC` is the head `DL:78–93` (8 statements), the `DL:95` expert
branch, the head `DL:110–116` (6 statements), the `DL:118` rank branch and the rest; the `DL:118`
arm is the allocation and clear `DL:119–120`, the clear barrier and the rest. The heads and
`DL:119–120` hold no site, both branches hide one and are no site themselves. -/
theorem genK22C_body_split (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) :
    genBodyC cfg clearCfg = (genBodyC cfg clearCfg).take 8 ++
        .branch expertGuard (armOf (dl95C cfg clearCfg)) [] ::
          (((genBodyC cfg clearCfg).drop 9).take 6 ++
            .branch rankGuard (armOf (dl118C cfg clearCfg)) [] :: (genBodyC cfg clearCfg).drop 16) ∧
      armOf (dl118C cfg clearCfg) =
        (armOf (dl118C cfg clearCfg)).take 2 ++ barrier :: (armOf (dl118C cfg clearCfg)).drop 3 ∧
      Macro.anyNestedList (Cursor.site []) ((genBodyC cfg clearCfg).take 8) = Bool.false ∧
      Macro.anyNestedList (Cursor.site []) (((genBodyC cfg clearCfg).drop 9).take 6) = Bool.false ∧
      Macro.anyNestedList (Cursor.site []) ((armOf (dl118C cfg clearCfg)).take 2) = Bool.false ∧
      (Macro.anyNestedList (Cursor.site []) (armOf (dl95C cfg clearCfg)) ||
        Macro.anyNestedList (Cursor.site []) []) = Bool.true ∧
      (Macro.anyNestedList (Cursor.site []) (armOf (dl118C cfg clearCfg)) ||
        Macro.anyNestedList (Cursor.site []) []) = Bool.true ∧
      Cursor.site [] (.branch expertGuard (armOf (dl95C cfg clearCfg)) []) = Bool.false ∧
      Cursor.site [] (.branch rankGuard (armOf (dl118C cfg clearCfg)) []) = Bool.false ∧
      Cursor.site [] barrier = Bool.true := by
  have hc := h.inserted
  obtain ⟨e, r⟩ := cfg
  simp only at he hr
  subst he hr
  simp only [dl95C, dl118C, genBodyC, hc, if_true]
  exact ⟨rfl, rfl, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- A list that is its first `n` elements followed by `Y` drops to `Y`. -/
theorem drop_of_take_append {α : Type} {l Y : List α} {n : Nat} (h : l = l.take n ++ Y) :
    l.drop n = Y :=
  List.append_cancel_left ((List.take_append_drop n l).trans h)

/-- **The walk to the clear barrier (plan §6 step 4, generated side).** For a body `B` that is a
site-free head `H` followed by `genBodyC`'s statements from `DL:95` on (round 16: `H` is the head
of the start cursor's lowered body `k22LowBody`, `k22LowBody_split`), and a rank-CTA thread whose
frame runs `H` (`DL:78–93`), sees the `DL:95` expert guard false, runs the head `DL:110–116`,
sees the `DL:118` rank guard true and runs `DL:119–120`, the walk of the whole body stops at the
clear barrier, with the `DL:118` arm after it (`rankSeg`, the DL-85 rank barrier, ...) and the
statements after the branch as the rest. -/
theorem genK22C_clearBarrier_walk (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) (K : Walk)
    (H B : List Statement) (hB : B = H ++ (genBodyC cfg clearCfg).drop 8)
    (hH : Macro.anyNestedList (Cursor.site []) H = Bool.false) {f g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx ctx H lib).run f = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx ctx (((genBodyC cfg clearCfg).drop 9).take 6) lib).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (h3 : (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).take 2) lib).run g2 = .ok g3) :
    let rest := (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16
    (Nested.walkL ctx [] chk B [] K lib).run f =
      (fun _ => (g3, barrier :: rest)) <$> chk (barrier :: rest) g3 := by
  obtain ⟨hs, ha, -, hn2, hn3, hb95, hb118, hs95, hs118, hsite⟩ :=
    genK22C_body_split cfg clearCfg h he hr
  have hd := drop_of_take_append hs
  subst hB
  intro rest
  conv_lhs => rw [hd]
  rw [walkL_append, walkL_plain ctx [] chk lib _ _ _ hH f, h1]
  show (Nested.walkS ctx [] chk _ _ _ lib).run g1 = _
  rw [Nested.walkS_branch_lib ctx [] chk lib hs95 hb95 g1, hg1]
  show (Nested.walkL ctx [] chk [] _ _ lib).run g1 = _
  rw [Nested.walkL, walkL_append, walkL_plain ctx [] chk lib _ _ _ hn2 g1, h2]
  show (Nested.walkS ctx [] chk _ _ _ lib).run g2 = _
  rw [Nested.walkS_branch_lib ctx [] chk lib hs118 hb118 g2, hg2]
  show (Nested.walkL ctx [] chk (armOf (dl118C cfg clearCfg)) _ _ lib).run g2 = _
  conv_lhs => rw [ha]
  rw [walkL_append, walkL_plain ctx [] chk lib _ _ _ hn3 g2, h3]
  have hb : barrier = .invoke `T.sync_threads [] := rfl
  have hok : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String (Expr.Frame × List Statement)),
      (Except.ok x >>= k) = k x := fun _ _ => rfl
  rw [hok]
  rw [hb] at hsite ⊢
  rw [Nested.walkL]
  simp only [Nested.walkS, Nested.plain, hsite, if_true, List.append_nil]
  rfl

/-! ## 21. Round 11: the shared stores of the rank segment, from the `is_in_rank` values (plan §6 step 3)

Under `RankClearBarrier` (the barrier-inserted version). The value side of the `DL:141` guard:
`eval_idx_congr`/`eval_idx_stable` (a literal read `n[c]` depends only on the binding of `n`, the
float layer and the cells of its region), `eval_gt_int`, and `eval_guard141` (with
`j - rank_begin_idx[0]` at `c` and `is_in_rank[c] = v`, the guard is `v > 0`). `K22InRankPos`: the
`is_in_rank` buffer of token `t` holds a positive value at every column whose hand count
`localIsInRank bx t col` is positive; it survives the stores `DL:142`/`DL:143`
(`genK22_dl141_framedPos`). Must-write: `genK22_dl143_must`, `genK22_dl141_mustSh` (guard true, so
`DL:143` runs), `genK22_dl140_mustSh` (every column with a positive count), `Fx.must_stmts_post`
(a list's last statement from a postcondition of its framed prefix), `genK22_tokBody_mustSh`,
`genK22_tokLoop_mustSh`, `genK22C_rankSeg_shWrites`. With `threadRankCount_pos`,
`genK22C_rankSeg_hsh` proves the round-10 hypothesis `hsh` and `genK22C_rankSeg_occSimVal` is
`OccSim` for the rank segment without it.

**The premise left named.** `hval`, for every strided token `t`: every successful run of `tokA`
(the `is_in_rank` allocation, its `T.clear` and the `DL:131` loop, `DL:128–138`) from a
`K22BodyInv` frame ends in a frame with `K22InRankPos`. Proving it needs the value run of the
`DL:131` loop over the `topk_idx` cells, tied to `L.topkIdx` by a premise on the launch memory. -/

open private lookupView read from VeriTile.TileLang.DSL.Expr in
/-- `n[c]` evaluates alike in a frame with the same binding of `n`, memory and float layer. -/
theorem eval_idx_congr {f g : Expr.Frame} {n : Name} {c : Nat} (hc : c < 2^31)
    (hl : g.names.lookup n = f.names.lookup n)
    (hm : g.memory = f.memory) (hfl : g.floats = f.floats) :
    Expr.eval g (.index n [.atIndex (.integer c)]) = Expr.eval f (.index n [.atIndex (.integer c)]) := by
  obtain ⟨gm, gn, gx, gf⟩ := g
  obtain ⟨fm, fn, fx, ff⟩ := f
  simp only at hl hm hfl
  subst hm hfl
  simp only [Expr.eval]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
  have hs : ∀ (m : DistState) (ns : List (Name × Expr.Scalar)) (xs : List Name) (fl : Option Expr.Floats),
      Expr.subscripts ⟨m, ns, xs, fl⟩ [.atIndex (.integer c)] = .ok [.point (c : Int)] := by
    intro m ns xs fl
    have hc' : c < 2147483648 := hc
    simp [Expr.subscripts, Expr.eval, hc', bind, Except.bind, pure, Except.pure]
    try (unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer; rfl)
  simp only [hl, hs, bind, Except.bind]
  split
  · rfl
  · rename_i r _
    split
    · rfl
    · unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
      unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.floats
      rfl

/-- `n[c]` evaluates alike in a frame with the same binding of `n`, the same float layer and the
same cells outside `W`, when the region bound to `n` lies outside `W`. -/
theorem eval_idx_stable {f g : Expr.Frame} {n : Name} {c : Nat} (hc : c < 2^31) {r : Expr.Region}
    {W : Set Addr} (hl : f.names.lookup n = some (.region r)) (hW : ∀ p ∈ regionSet r, p ∉ W)
    (hln : g.names.lookup n = f.names.lookup n) (hfl : g.floats = f.floats)
    (hm : ∀ p, p ∉ W → g.memory.cell p = f.memory.cell p) :
    Expr.eval g (.index n [.atIndex (.integer c)]) = Expr.eval f (.index n [.atIndex (.integer c)]) := by
  rw [eval_idx_congr (f := { f with memory := g.memory }) hc hln rfl hfl]
  refine (Expr.eval_congr f g.memory (.index n [.atIndex (.integer c)]) fun p hp => ?_).1
  have hp2 : p ∈ Expr.indexCell f n [.atIndex (.integer c)] := by
    simpa [Expr.evalReads, Expr.indexReads] using hp
  obtain ⟨r', hl', hp'⟩ := indexCell_region hp2
  rw [hl] at hl'
  cases hl'
  exact (hm p (hW p hp')).symm

/-- One subscript that evaluates alike reads alike. -/
theorem eval_index_one {f : Expr.Frame} {n : Name} {x y : Value} (h : Expr.eval f x = Expr.eval f y) :
    Expr.eval f (.index n [.atIndex x]) = Expr.eval f (.index n [.atIndex y]) := by
  simp only [Expr.eval, Expr.subscripts, h]

open private binary intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_gt_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .gt x y) = .ok (.boolean (decide (a > b))) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.binary
  simp only
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  simp [pure, Except.pure]

/-- **The `DL:141` guard from the `is_in_rank` value**: with `j - rank_begin_idx[0]` at `c` and
`is_in_rank[c] = v`, the guard is `v > 0`. -/
theorem eval_guard141 {f : Expr.Frame} {c : Nat} {v : Int}
    (hj : Expr.eval f (.binary .sub (.ident `j) (sc `rank_begin_idx)) = .ok (.integer (c : Int)))
    (hc : c < 2^31)
    (hv : Expr.eval f (.index `is_in_rank [.atIndex (.integer c)]) = .ok (.integer v)) :
    Expr.eval f guard141 = .ok (.boolean (decide (v > 0))) := by
  have hc' : c < 2147483648 := hc
  have hl : Expr.eval f (.integer c) = .ok (.integer (c : Int)) := by
    simp [Expr.eval, hc', bind, Except.bind, pure, Except.pure]
  have h0 : Expr.eval f (.integer 0) = .ok (.integer 0) := by
    simp [Expr.eval, bind, Except.bind, pure, Except.pure]
  exact eval_gt_int ((eval_index_one (hj.trans hl.symm)).trans hv) h0

/-- UNSIGNED helper. The `is_in_rank` values the `DL:141` guard needs for token `t`: the buffer is
bound to a region outside `W`, and at every column whose hand count `localIsInRank bx t col` is
positive its cell holds a positive value. -/
def K22InRankPos (L : LayoutParams) (bx : Nat) (t : Fin L.numTokens) (W : Set Addr)
    (f : Expr.Frame) : Prop :=
  ∃ r, f.names.lookup `is_in_rank = some (.region r) ∧ (∀ p ∈ regionSet r, p ∉ W) ∧
    ∀ col, col < L.rankCount bx → 0 < L.localIsInRank bx t col →
      ∃ v : Int, 0 < v ∧ Expr.eval f (.index `is_in_rank [.atIndex (.integer col)]) =
        .ok (.integer v)

theorem K22InRankPos.stable {L : LayoutParams} {bx : Nat} {t : Fin L.numTokens} {W : Set Addr}
    (h8 : L.ranksPerSM ≤ 8) {f g : Expr.Frame} (h : K22InRankPos L bx t W f)
    (hn : g.names.lookup `is_in_rank = f.names.lookup `is_in_rank) (hfl : g.floats = f.floats)
    (hm : ∀ p, p ∉ W → g.memory.cell p = f.memory.cell p) : K22InRankPos L bx t W g := by
  obtain ⟨r, hl, hW, hv⟩ := h
  refine ⟨r, hn.trans hl, hW, fun col hc hpos => ?_⟩
  obtain ⟨v, hv0, he⟩ := hv col hc hpos
  have hc8 : col < 8 := lt_of_lt_of_le hc ((L.rankCount_le_ranksPerSM bx).trans h8)
  refine ⟨v, hv0, ?_⟩
  rw [eval_idx_stable (by omega) hl hW hn hfl hm]
  exact he

/-- `DL:143` at column `col` writes the `k22φ` image of the hand shared store. -/
theorem genK22_dl143_must (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (hcol : col < L.rankCount bx) :
    Fx.Must (K22ColInv L rank bx tx t col W) {k22φ L (Layout.shRankAddr rank bx tx col)}
      (stepFx dl143Stmt) := by
  refine Fx.must_step fun f hf => ?_
  obtain ⟨⟨-, ⟨r, hn, hbase, hax⟩, htxl, ⟨r4, h4, -, h4e⟩, -⟩, -, hj⟩ := hf
  have hc8 : col < 8 := lt_of_lt_of_le hcol ((L.rankCount_le_ranksPerSM bx).trans h8)
  have hsub := eval_sub_int (eval_ident hj) h4e (by push_cast; omega)
  have hcol' : Expr.eval f (.binary .sub (.ident `j) (sc `rank_begin_idx)) =
      .ok (.integer (col : Int)) := by
    rw [hsub]; congr 2; push_cast; ring
  rw [genK22_dl143_k22φ L f rank bx tx col r hn hbase hax (eval_ident htxl) hcol' htx hc8]

/-- `DL:141` with its guard true writes the shared store at column `col` (`DL:142` then `DL:143`). -/
theorem genK22_dl141_mustSh (L : LayoutParams) (rank : Rank) (bx tx t col : Nat) (W : Set Addr)
    (c : Worker) (lib : Ops.Library) (ht : t < L.numTokens) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hcol : col < L.rankCount bx)
    (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Must (fun f => K22ColInv L rank bx tx t col W f ∧
        Expr.eval f guard141 = .ok (.boolean Bool.true))
      {k22φ L (Layout.shRankAddr rank bx tx col)}
      (stmtFx c (.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]) lib) := by
  simp only [stmtFx]
  refine Fx.must_cond fun f x hf hx => ?_
  rw [hf.2] at hx
  cases hx
  show Fx.Must _ _ (stmtsFx c [dl142Stmt Bool.true, dl143Stmt] lib)
  simp only [stmtsFx]
  exact Fx.must_pre (fun _ h => h.1) (Fx.must_seq_right
    (genK22_dl142_framed L rank bx tx t col W c ht hcol hV Bool.true)
    (Fx.must_seq_left (genK22_dl143_must L rank bx tx t col W htx h8 hcol)))

/-- `DL:142`/`DL:143` keep the `is_in_rank` values (they write only token and shared cells). -/
theorem genK22_dl141_framedPos (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (col : Nat) (W : Set Addr) (c : Worker) (lib : Ops.Library) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hcol : col < L.rankCount bx)
    (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Framed (fun f => K22ColInv L rank bx tx t.val col W f ∧
        K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) f)
      (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) Set.univ
      (stmtFx c (.branch guard141 [dl142Stmt Bool.true, dl143Stmt] [dl142Stmt Bool.false]) lib) := by
  have h142 : ∀ b, Fx.Framed (fun f => K22ColInv L rank bx tx t.val col W f ∧
      K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) f)
      (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) Set.univ (stepFx (dl142Stmt b)) := fun b =>
    Fx.framed_extend (genK22_dl142_framed L rank bx tx t.val col W c t.isLt hcol hV b)
      fun f g _ hq hg hm => hq.stable h8 (by rw [step_store_names hg])
        (step_fields (s := dl142Stmt b) hg).2 hm
  have h143 : Fx.Framed (fun f => K22ColInv L rank bx tx t.val col W f ∧
      K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) f)
      (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) Set.univ (stepFx dl143Stmt) :=
    Fx.framed_extend (genK22_dl143_framed L rank bx tx t.val col W c htx h8 hcol hV)
      fun f g _ hq hg hm => hq.stable h8 (by rw [step_update_names hg])
        (step_fields (s := dl143Stmt) hg).2 hm
  simp only [stmtFx]
  refine Fx.framed_cond fun f x hf hx => ?_
  clear hx hf
  cases x
  case boolean b =>
    cases b
    · exact Fx.framed_stmts c lib _ fun s hs => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
        subst hs
        exact h142 _
    · exact Fx.framed_stmts c lib _ fun s hs => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
        rcases hs with rfl | rfl
        · exact h142 _
        · exact h143
  all_goals exact Fx.framed_fail _

/-- **`DL:140` writes the shared store of every column with a positive hand count**: from a frame
with `DL:140`'s facts and the `is_in_rank` values (`K22InRankPos`), every successful run writes
`k22φ` of `shRankAddr rank bx tx col` for every `col < rankCount` with `0 < localIsInRank bx t col`. -/
theorem genK22_dl140_mustSh (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (W : Set Addr) (c : Worker) (lib : Ops.Library) (htx : tx < 256)
    (h8 : L.ranksPerSM ≤ 8) (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Must (fun f => (K22Base L rank bx tx W f ∧ f.names.lookup `i = some (.integer t.val) ∧
        f.fixed.contains `j = Bool.false) ∧
        K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) f)
      {p | ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)}
      (stmtFx c dl140Stmt lib) := by
  refine Fx.must_loop (Q := fun b f => ∃ col, (col < L.rankCount bx ∧
      b = [(`j, Expr.Scalar.integer ((L.rankBegin bx + col : Nat) : Int))]) ∧
        (K22ColInv L rank bx tx t.val col W f ∧
          K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) f))
    (W := k22TokW L rank bx t.val ∪ k22ShW L rank bx tx)
    (N := fun b => {p | ∃ col, b = [(`j, Expr.Scalar.integer ((L.rankBegin bx + col : Nat) : Int))] ∧
      0 < L.localIsInRank bx t col ∧ p = k22φ L (Layout.shRankAddr rank bx tx col)})
    c lib dl140_loopForm (fun f σ hf hm => ?_) (fun f plan hf hp b hb f' hf' => ?_) (fun b => ?_)
    (fun b => ?_) (fun f plan hf hp => ?_)
  · obtain ⟨⟨hb, hi, hj⟩, hpos⟩ := hf
    exact ⟨⟨hb.stable (fun _ _ => rfl) rfl (fun p hp => hm p fun h => hp (hV h)), hi, hj⟩,
      hpos.stable h8 rfl rfl hm⟩
  · obtain ⟨⟨⟨_, _, _, ⟨r4, h4, -, h4e⟩, ⟨r5, h5, -, h5e⟩⟩, -, hjf⟩, -⟩ := hf
    rw [genK22_dl140_plan hjf h4e h5e] at hp
    cases hp
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hb
    rw [List.mem_range] at hk
    obtain ⟨⟨hb', hi', -⟩, hpos'⟩ := hf'
    refine ⟨k, ⟨hk, rfl⟩, ⟨hb'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
      hpos'.stable h8 (lookup_cons_ne (by decide)) rfl (fun _ _ => rfl)⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · exact (lookup_cons_ne (by decide)).trans hi'
    · simp
  · simp only [stmtsFx]
    refine Fx.framed_seq (Fx.framed_exists fun col hc => ?_) (Fx.framed_ok _ _ _)
    exact genK22_dl141_framedPos L rank bx tx t col W c lib htx h8 hc.1 hV
  · rintro f ⟨col, ⟨hc, rfl⟩, hf, hpos⟩ g hg p ⟨col', hb', hl, rfl⟩
    have : col' = col := by simp at hb'; omega
    subst this
    obtain ⟨r, hr, -, hv⟩ := hpos
    obtain ⟨v, hv0, hve⟩ := hv col' hc hl
    obtain ⟨⟨-, -, -, ⟨r4, h4, -, h4e⟩, -⟩, -, hj⟩ := id hf
    have hc8 : col' < 8 := lt_of_lt_of_le hc ((L.rankCount_le_ranksPerSM bx).trans h8)
    have hsub := eval_sub_int (eval_ident hj) h4e (by push_cast; omega)
    have hcol' : Expr.eval f (.binary .sub (.ident `j) (sc `rank_begin_idx)) =
        .ok (.integer (col' : Int)) := by
      rw [hsub]; congr 2; push_cast; ring
    have hg141 := eval_guard141 hcol' (by omega) hve
    simp only [hv0, decide_true] at hg141
    simp only [stmtsFx] at hg ⊢
    exact Fx.must_seq_left (genK22_dl141_mustSh L rank bx tx t.val col' W c lib t.isLt htx h8 hc hV)
      f ⟨hf, hg141⟩ g hg rfl
  · obtain ⟨⟨⟨_, _, _, ⟨r4, h4, -, h4e⟩, ⟨r5, h5, -, h5e⟩⟩, -, hjf⟩, -⟩ := hf
    rw [genK22_dl140_plan hjf h4e h5e] at hp
    cases hp
    rintro p ⟨col, hc, hl, rfl⟩
    exact ⟨_, List.mem_map.2 ⟨col, List.mem_range.2 hc, rfl⟩, col, rfl, hl, rfl⟩

/-- **The last statement of a list, with a postcondition of its framed prefix.** If every
statement of `pre` is framed with `P`, every successful run of `pre` from a `P` frame `f` ends in a
`Q` frame, and `s` writes `M` from every `Q` frame, then every successful run of `pre ++ [s]` from
`f` writes `M`. -/
theorem Fx.must_stmts_post {P Q : Expr.Frame → Prop} {W R M : Set Addr} (ctx : Worker)
    (lib : Ops.Library) (s : Statement) (hs : Fx.Must Q M (stmtFx ctx s lib)) :
    ∀ (pre : List Statement), (∀ s' ∈ pre, Fx.Framed P W R (stmtFx ctx s' lib)) →
      ∀ f, P f → (∀ g, (stmtsFx ctx pre lib).run f = .ok g → Q g) →
        ∀ g, (stmtsFx ctx (pre ++ [s]) lib).run f = .ok g → M ⊆ (stmtsFx ctx (pre ++ [s]) lib).writes f
  | [], _, f, _, hq, g, hg => by
    simp only [List.nil_append, stmtsFx] at hg ⊢
    exact Fx.must_seq_left hs f (hq f rfl) g hg
  | s' :: pre, hp, f, hf, hq, g, hg => by
    simp only [List.cons_append, stmtsFx] at hg hq ⊢
    obtain ⟨-, -, hap⟩ := hp s' (by simp) f hf
    cases hrun : (stmtFx ctx s' lib).run f with
    | error e => simp [Fx.seq, hrun, bind, Except.bind] at hg
    | ok g₁ =>
      simp only [Fx.seq, hrun] at hg hq ⊢
      exact Set.subset_union_of_subset_right (Fx.must_stmts_post ctx lib s hs pre
        (fun x hx => hp x (by simp [hx])) g₁ (hap g₁ hrun).1 hq g hg) _

/-- **The token-loop body for token `t` writes the shared store of every column with a positive
hand count**, given the value obligation `hval` of `DL:128–138`: every successful run of the
`is_in_rank` allocation, its clear and the `DL:131` loop (`tokA`) ends in a frame with the
`is_in_rank` values `K22InRankPos`. -/
theorem genK22_tokBody_mustSh (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (W : Set Addr) (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs)
    (ha : AllocsScoped c) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hWL : k22LocalW c.storage ⊆ W) (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W)
    (hval : ∀ f g, K22BodyInv L rank bx tx t.val W f →
      (stmtsFx c tokA (Ops.threadLibraryAt c.mode c.support c.rounding plan)).run f = .ok g →
        K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) g) :
    Fx.Must (K22BodyInv L rank bx tx t.val W)
      {p | ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)}
      (stmtsFx c (tokA ++ [dl140Stmt]) (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  have hE : ∀ s ∈ tokA, Fx.Framed (K22BodyInv L rank bx tx t.val W) W Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := fun s hs =>
    genK22_tokBody_framedEach L rank bx tx t.val W c plan hctx ha t.isLt htx h8 hWL hV s
      (List.mem_append_left _ hs)
  intro f hf g hg
  exact Fx.must_stmts_post c _ dl140Stmt (genK22_dl140_mustSh L rank bx tx t W c _ htx h8 hV)
    tokA hE f hf (fun g' hg' =>
      ⟨((Fx.framed_stmts c _ tokA hE f hf).2.2 g' hg').1.1, hval f g' hf hg'⟩) g hg

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The token loop `DL:127` writes the shared store of every positive hand count**: the `k22φ`
image of `shRankAddr rank bx tx col` for every `t ∈ stridedTokens tx` and `col < rankCount` with
`0 < localIsInRank bx t col`, in every successful run, given `hval` for every strided token. -/
theorem genK22_tokLoop_mustSh (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hval : ∀ t ∈ L.stridedTokens tx, ∀ f g,
      K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f →
      (stmtsFx c tokA (Ops.threadLibraryAt c.mode c.support c.rounding plan)).run f = .ok g →
        K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) g) :
    Fx.Must (K22LoopInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      {p | ∃ t ∈ L.stridedTokens tx, ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)}
      (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  rw [tokLoop_eq]
  refine Fx.must_loop (Q := fun b f => ∃ t : Fin L.numTokens,
      (t ∈ L.stridedTokens tx ∧ b = [(`i, Expr.Scalar.integer (t.val : Int))]) ∧
        K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f)
    (W := k22TokLoopW L rank bx tx c.storage)
    (N := fun b => {p | ∃ t : Fin L.numTokens, b = [(`i, Expr.Scalar.integer (t.val : Int))] ∧
      t ∈ L.stridedTokens tx ∧ ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)})
    (l := ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩)
    c _ rfl (fun f σ hf hm => ?_) (fun f pl hf hp b hb f' hf' => ?_) (fun b => ?_) (fun b => ?_)
    (fun f pl hf hp => ?_)
  · obtain ⟨h0, h1, h2, h3, h4, h5⟩ := hf
    exact ⟨h0.stable (fun _ _ => rfl) rfl hm, h1, h2, h3, h4, h5⟩
  · obtain ⟨h0, -, hi, -, hN, hT⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    obtain ⟨t, htm, rfl⟩ := List.mem_map.1 hb
    obtain ⟨h0', hj', hi', hR', -, -⟩ := hf'
    refine ⟨t, ⟨htm, rfl⟩, ⟨h0'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
      regionsIn_ints (by simp) hR'⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · simp
    · simpa [List.contains_cons] using hj'
  · refine Fx.framed_exists fun t ht => ?_
    exact genK22_tokBody_framed L rank bx tx t.val _ c plan hctx ha t.isLt htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t, ht.1, hp⟩)) fun p hp => .inr hp)
  · rintro f ⟨t, ⟨ht, rfl⟩, hf⟩ g hg p ⟨t', hb', -, hp⟩
    have : t' = t := by
      simp only [List.cons.injEq, Prod.mk.injEq, Expr.Scalar.integer.injEq, Nat.cast_inj,
        true_and, and_true] at hb'
      exact Fin.ext hb'.symm
    subst this
    exact genK22_tokBody_mustSh L rank bx tx t' _ c plan hctx ha htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t', ht, hp⟩)) fun p hp => .inr hp)
      (hval t' ht) f hf g hg hp
  · obtain ⟨h0, -, hi, -, hN, hT⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    rintro p ⟨t, ht, hp⟩
    exact ⟨_, List.mem_map.2 ⟨t, ht, rfl⟩, t, rfl, ht, hp⟩

/-- **The rank segment writes the shared store of every positive hand count**, given `hval`. -/
theorem genK22C_rankSeg_shWrites (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hval : ∀ t ∈ L.stridedTokens tx, ∀ f g,
      K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f →
      (stmtsFx c tokA (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g →
        K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) g) :
    Fx.Must (K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage))
      {p | ∃ t ∈ L.stridedTokens tx, ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)}
      (stmtsFx c (rankSeg cfg clearCfg) (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  rw [genK22C_rankSeg_eq cfg clearCfg h hr]
  exact Fx.must_stmts_last c _ rankHead tokLoop
    (fun s hs => genK22C_rankSeg_framedEach L rank bx tx c hctx ha h256 htx h8 s
      (List.mem_append_left _ hs))
    (Fx.must_pre (fun _ hf => hf.1) (genK22_tokLoop_mustSh L rank bx tx c _ hctx ha h256 htx h8 hval))

/-- A nonzero hand count `threadRankCount bx tx col` has a strided token with a positive local
count at `col`. -/
theorem threadRankCount_pos (L : LayoutParams) {bx tx col : Nat}
    (h : L.threadRankCount bx tx col ≠ 0) :
    ∃ t ∈ L.stridedTokens tx, 0 < L.localIsInRank bx t col := by
  by_contra hne
  simp only [not_exists, not_and, not_lt] at hne
  apply h
  unfold LayoutParams.threadRankCount
  apply List.sum_eq_zero
  intro x hx
  obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hx
  rw [if_neg (by have := hne t ht; omega)]

/-- **`hsh` discharged from the `DL:128–138` value obligation.** For a successful run of the rank
segment from a `K22SegInv` frame, every shared cell `tokens_per_rank_per_thread[tx, col]` with a
nonzero hand count is written, given `hval`. -/
theorem genK22C_rankSeg_hsh (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hval : ∀ t ∈ L.stridedTokens tx, ∀ f g,
      K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f →
      (stmtsFx c tokA (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g →
        K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) g)
    (f g : Expr.Frame) (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g) :
    ∀ col, col < L.rankCount bx → L.threadRankCount bx tx col ≠ 0 →
      k22φ L (Layout.shRankAddr rank bx tx col) ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f := by
  intro col hc hz
  obtain ⟨t, ht, hpos⟩ := threadRankCount_pos L hz
  exact genK22C_rankSeg_shWrites cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 hval f hf g
    hrun ⟨t, ht, col, hc, hpos, rfl⟩

/-- **`OccSim` for the rank segment, with `hsh` discharged** (`genK22C_rankSeg_hsh`): the
remaining premise is the `DL:128–138` value obligation `hval`. -/
theorem genK22C_rankSeg_occSimVal (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx w : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs)
    (hval : ∀ t ∈ L.stridedTokens tx, ∀ f g,
      K22BodyInv L rank bx tx t.val (k22TokLoopW L rank bx tx c.storage) f →
      (stmtsFx c tokA (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g →
        K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) g)
    (f g : Expr.Frame) (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f)
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g)
    (j off seen : Nat) :
    OccSim (k22φ L) (k22Extra L rank) (k22RankCleared L rank) (Layout.layoutCta rank bx) j off seen
      (.segment (.thread (Layout.layoutCta rank bx) w tx)
        ((stmtsFx c (rankSeg cfg clearCfg)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
        ((stmtsFx c (rankSeg cfg clearCfg)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f))
      (k22HandBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx))) :=
  genK22C_rankSeg_occSim cfg clearCfg h hr L rank bx tx w c hctx ha h256 htx h8 hbx hb f g hf hs hrun
    (genK22C_rankSeg_hsh cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 hval f g hf hrun) j off seen

/-! ## 22. Round 11: the hand thread at the DL-85 rank barrier, and `CurSim` after it (plan §6 step 4)

Under `RankClearBarrier` (the barrier-inserted version), with the rank barrier. Hand side:
`k22HandEnd` is the hand PC after `k22HandRun` (the same steps); `k22HandEnd_rankBarArrive`: from
the start PC of a rank-CTA thread, the hand rank block ends at `rankBarArrive`, whose arrival is
`k22Next_rankBarArrive`; `k22Next_rankBarWait`: the wait returns to `afterWaitPC`. Generated side:
`genK22C_rankBarrier_round` (section 20) gives both halves of the DL-85 rank barrier and the resumed
cursor; `genK22C_afterRankBarrier_siteFree`: the statements after it hold no site.
`genK22C_rankBarrier_afterSim`: `CurSim.atBarrier` at the arrival, then, after the return,
`CurSim.afterBarrier` between the resumed cursor and the hand thread at `afterWaitPC`.
`eval_expertGuard`, `eval_rankGuard`: the head's guard values from the values of its scalars (the
head hypotheses `hg1`, `hg2` of `genK22C_clearBarrier_curSim` in scalar form; that theorem is vacuous
without #2928, see §29). -/

/-- UNSIGNED. The hand thread's PC after `k22HandRun L rank cfg bx tx n pc`: the same steps, and
the first PC outside the rank block (or the PC at which the fuel ran out). -/
noncomputable def k22HandEnd (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    Nat → K22PC → K22PC
  | 0, pc => pc
  | n + 1, pc =>
    if isRankStorePC pc then
      match Layout.k22Next L rank cfg bx tx pc with
      | .emitGroup _ _ k => k22HandEnd L rank cfg bx tx n (k [])
      | .finish => pc
    else pc

theorem k22HandEnd_out (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    {pc : K22PC} (h : isRankStorePC pc = Bool.false) : ∀ n, k22HandEnd L rank cfg bx tx n pc = pc
  | 0 => rfl
  | _ + 1 => by simp [k22HandEnd, h]

/-- From `rankShStore col`, with enough steps, the hand block ends at the DL-85 rank barrier. -/
theorem k22HandEnd_sh (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (hr : cfg.rankBarrier = Bool.true) :
    ∀ (n col : Nat), L.rankCount bx ≤ n + col → col < L.rankCount bx →
      k22HandEnd L rank cfg bx tx n (.rankShStore col) = .rankBarArrive
  | 0, col, hn, hc => absurd hn (by omega)
  | n + 1, col, hn, hc => by
    simp only [k22HandEnd, isRankStorePC, if_true, Layout.k22Next]
    by_cases h1 : col + 1 < L.rankCount bx
    · simp only [h1, if_true]
      exact k22HandEnd_sh L rank cfg bx tx hr n (col + 1) (by omega) h1
    · simp only [h1, if_false, hr, if_true]
      exact k22HandEnd_out L rank cfg bx tx rfl n

/-- From `rankTokStore i col`, with enough steps, the hand block ends at the DL-85 rank barrier. -/
theorem k22HandEnd_tok (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (hr : cfg.rankBarrier = Bool.true) (hpos : 0 < L.rankCount bx) :
    ∀ (n i col : Nat), i < (L.stridedTokens tx).length → col < L.rankCount bx →
      ((L.stridedTokens tx).length - i) * L.rankCount bx + L.rankCount bx ≤ n + col →
      k22HandEnd L rank cfg bx tx n (.rankTokStore i col) = .rankBarArrive
  | 0, i, col, hi, hc, hn => by
    have : L.rankCount bx ≤ ((L.stridedTokens tx).length - i) * L.rankCount bx :=
      Nat.le_mul_of_pos_left _ (by omega)
    omega
  | n + 1, i, col, hi, hc, hn => by
    simp only [k22HandEnd, isRankStorePC, if_true, Layout.k22Next, hi, ↓reduceDIte]
    have hK : ((L.stridedTokens tx).length - i) * L.rankCount bx =
        ((L.stridedTokens tx).length - (i + 1)) * L.rankCount bx + L.rankCount bx := by
      rw [show (L.stridedTokens tx).length - i = ((L.stridedTokens tx).length - (i + 1)) + 1 by omega,
        Nat.add_mul, Nat.one_mul]
    by_cases h1 : col + 1 < L.rankCount bx
    · simp only [h1, if_true]
      exact k22HandEnd_tok L rank cfg bx tx hr hpos n i (col + 1) hi h1 (by omega)
    · simp only [h1, if_false]
      by_cases h2 : i + 1 < (L.stridedTokens tx).length
      · simp only [h2, if_true]
        exact k22HandEnd_tok L rank cfg bx tx hr hpos n (i + 1) 0 h2 hpos (by omega)
      · simp only [h2, if_false]
        have hz : ((L.stridedTokens tx).length - (i + 1)) * L.rankCount bx = 0 := by
          rw [show (L.stridedTokens tx).length - (i + 1) = 0 by omega, Nat.zero_mul]
        exact k22HandEnd_sh L rank cfg bx tx hr n 0 (by omega) hpos

/-- **The hand thread reaches the DL-85 rank barrier (plan §6 step 4, hand side).** With the
rank barrier, from the start PC of thread `(bx, tx)` of a rank CTA, the hand rank block
`k22HandRun` (fuel `k22HandFuel`) ends at `rankBarArrive`. -/
theorem k22HandEnd_rankBarArrive (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx : Nat) (hr : cfg.rankBarrier = Bool.true) (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs) :
    k22HandEnd L rank cfg bx tx (k22HandFuel L bx tx) (k22StartPC L bx tx) = .rankBarArrive := by
  have hpos := L.rankCount_pos hbx hb
  have hs : ¬ bx < L.smBegin := by omega
  have hm : max (L.rankCount bx) 1 = L.rankCount bx := by omega
  have hF : (L.stridedTokens tx).length * L.rankCount bx + L.rankCount bx ≤ k22HandFuel L bx tx := by
    unfold k22HandFuel
    rw [hm, Nat.add_mul, Nat.one_mul]
    omega
  by_cases hp : 0 < (L.stridedTokens tx).length
  · simp only [k22StartPC, hs, hp, if_false, if_true]
    exact k22HandEnd_tok L rank cfg bx tx hr hpos _ 0 0 hp hpos (by simpa using hF)
  · simp only [k22StartPC, hs, hp, if_false]
    exact k22HandEnd_sh L rank cfg bx tx hr _ 0 (by omega) hpos

/-- The hand thread's wait on its DL-85 rank barrier returns to `afterWaitPC`. -/
theorem k22Next_rankBarWait (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (hbx : L.smBegin ≤ bx) :
    Layout.k22Next L rank cfg bx tx .rankBarWait =
      .emitGroup ⟨Layout.layoutThread rank bx tx,
        .wait (.phase (Layout.layoutCta rank bx) 1) .ge (1 * L.threads) (.atomic .cta .acquire),
        .noValue⟩ [] (fun _ => afterWaitPC L bx tx) := by
  have hs : ¬ bx < L.smBegin := by omega
  simp only [Layout.k22Next, afterWaitPC, hs, if_false]

/-- After the DL-85 rank barrier, the rest of the `DL:118` arm and the statements after the
branch hold no site. -/
theorem genK22C_afterRankBarrier_siteFree (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    Macro.anyNestedList (Cursor.site [])
      ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16) = Bool.false := by
  have hc := h.inserted
  obtain ⟨e, r⟩ := cfg
  simp only at hr
  subst hr
  cases e <;> simp only [dl118C, genBodyC, hc, if_true] <;> decide +kernel

/-- **`CurSim` after the DL-85 rank barrier (plan §6 step 4).** Under `RankClearBarrier`, with the
rank barrier, a rank-CTA thread whose cursor runs the rank segment as `genK22C_rankBarrier_next`
states: its next step is the arrival `SyncCut.half c 256 2` (`CurSim.atBarrier` against the hand
arrival `rankBarArrive`), then the return `SyncCut.half c 256 3`, which stands for the hand wait
`rankBarWait` (`genK22C_rankBarrier_eventSim`); after it the generated cursor is at the
statements after the barrier, which hold no site, and the hand thread at `afterWaitPC`
(`k22Next_rankBarWait`): `CurSim.afterBarrier`. -/
theorem genK22C_rankBarrier_afterSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams)
    (rank : Rank) (bx tx g : Nat) (hbx : L.smBegin ≤ bx) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (htodo : p.todo = (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16)
    (hsig : p.signals = []) (hpend : p.pending = none) (hterm : p.terminal = none)
    (hag : ctx.agent = .thread (Layout.layoutCta rank bx) g tx)
    (σ : DistState) {f' : Expr.Frame}
    (hrun : (stmtsFx ctx (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok f')
    (hn : SyncCut.threadsOf f'.names = .ok 256) (hk : SyncCut.phaseOf f'.names = .ok 2)
    (body : List Statement) (j : Nat) :
    ∃ k1, (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 2, .noValue⟩ [] k1 ∧
      CurSim L bx tx body (Layout.layoutCta rank bx) 1 1
        (some (.waiting ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 2, .noValue⟩ [] k1))
        (some (.waiting ⟨Layout.layoutThread rank bx tx,
          .bump ⟨.phase (Layout.layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
          (fun _ => .rankBarWait))) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
          .ok (.emitGroup ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 3, .noValue⟩ [] k2) ∧
        Layout.k22Next L rank cfg bx tx .rankBarWait =
          .emitGroup ⟨Layout.layoutThread rank bx tx,
            .wait (.phase (Layout.layoutCta rank bx) 1) .ge (1 * L.threads) (.atomic .cta .acquire),
            .noValue⟩ [] (fun _ => afterWaitPC L bx tx) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ SyncCut.phaseOf p2.names = .ok 4 ∧
          CurSim L bx tx body (Layout.layoutCta rank bx) j 1 (some (.ready (.ok p2)))
            (some (.ready (afterWaitPC L bx tx))) := by
  obtain ⟨k1, hk1, hround⟩ := genK22C_rankBarrier_round cfg clearCfg h hr ctx layout p _ htodo hsig
    hpend hterm hag σ hrun hn hk
  refine ⟨k1, hk1, .atBarrier _ _ k1 _ (by rw [hag]; rfl) ⟨2, rfl, rfl, rfl⟩, fun vs => ?_⟩
  obtain ⟨p1, hp1, -, -, hr1⟩ := hround vs
  refine ⟨p1, hp1, fun σ' => ?_⟩
  obtain ⟨k2, hk2, hr2⟩ := hr1 σ'
  refine ⟨k2, hk2, k22Next_rankBarWait L rank cfg bx tx hbx, fun ws => ?_⟩
  obtain ⟨p2, hp2, ht2, -, -, -, hph2, -⟩ := hr2 ws
  refine ⟨p2, hp2, hph2, .afterBarrier p2 ?_⟩
  rw [ht2]
  exact genK22C_afterRankBarrier_siteFree cfg clearCfg h hr


open private binary intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_lt_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .lt x y) = .ok (.boolean (decide (a < b))) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.binary
  simp only
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  simp [pure, Except.pure]

open private binary intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_ge_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .ge x y) = .ok (.boolean (decide (a ≥ b))) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.binary
  simp only
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  simp [pure, Except.pure]

open private boolean from VeriTile.TileLang.DSL.Expr in
theorem eval_and_bool {f : Expr.Frame} {x y : Value} {p q : Bool}
    (hx : Expr.eval f x = .ok (.boolean p)) (hy : Expr.eval f y = .ok (.boolean q)) :
    Expr.eval f (.binary .and x y) = .ok (.boolean (p && q)) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.boolean
  cases p <;> rfl

/-- The `DL:95` guard from the values of `expert_begin_idx[0]` and `expert_end_idx[0]`. -/
theorem eval_expertGuard {f : Expr.Frame} {a b : Int}
    (ha : Expr.eval f (sc `expert_begin_idx) = .ok (.integer a))
    (hb : Expr.eval f (sc `expert_end_idx) = .ok (.integer b)) :
    Expr.eval f expertGuard = .ok (.boolean (decide (a < b))) :=
  eval_lt_int ha hb

/-- The `DL:118` guard from the values of `rank_begin_idx[0]` and `rank_end_idx[0]`. -/
theorem eval_rankGuard {f : Expr.Frame} {a b : Int}
    (ha : Expr.eval f (sc `rank_begin_idx) = .ok (.integer a))
    (hb : Expr.eval f (sc `rank_end_idx) = .ok (.integer b)) :
    Expr.eval f rankGuard = .ok (.boolean (decide (a ≥ 0) && decide (a < b))) := by
  have h0 : Expr.eval f (.integer 0) = .ok (.integer 0) := by
    simp [Expr.eval, bind, Except.bind, pure, Except.pure]
  exact eval_and_bool (eval_ge_int ha h0) (eval_lt_int ha hb)
/-! ## 23. Round 11: an expert CTA thread up to the DL-85 expert barrier (plan §6 step 4)

With both DL-85 barriers and `RankClearBarrier` (the barrier-inserted version). An expert CTA
(`bx < smBegin`) takes the `DL:95` arm, whose statements are the expert segment `DL:96–101` (the
token loop), the DL-85 expert barrier and the reader branch. Hand side: `k22ExpEnd` is the hand PC
after the expert block; `k22ExpEnd_expBarArrive`: from the start PC `expStore 0` the block ends at
`expBarArrive` (`k22Next_expBarArrive`). Generated side: `genK22C_expertArm_split` (the shape, by
kernel `decide`), `genK22C_expertBarrier_walk` (the walk of the whole body stops at the expert
barrier) and `genK22C_expertBarrier_curSim` (in §27 since round 16): from the start cursor at phase 0 the next step is the
arrival `SyncCut.half c 256 0`, related to the hand arrival on phase 0 by `CurSim.atBarrier` (no
clear barrier before it, `off = 0`), and the round resumes at the reader branch at phase 2.

**Premises left named.** The run of the head `DL:78–93` and of the expert segment, the `DL:95`
guard value (`eval_expertGuard` gives it from the scalars) and the phase and thread-count lookups,
as for the rank CTA; the expert segment's `OccSim` is not proved. -/

/-- UNSIGNED. The hand thread's PC after its expert block (`expStore`), for at most `n` steps. -/
noncomputable def k22ExpEnd (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    Nat → K22PC → K22PC
  | 0, pc => pc
  | n + 1, .expStore col =>
    match Layout.k22Next L rank cfg bx tx (.expStore col) with
    | .emitGroup _ _ k => k22ExpEnd L rank cfg bx tx n (k [])
    | .finish => .expStore col
  | _ + 1, pc => pc

/-- From `expStore col`, with enough steps, the hand expert block ends at the DL-85 expert
barrier. -/
theorem k22ExpEnd_store (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (he : cfg.expertBarrier = Bool.true) :
    ∀ (n col : Nat), L.expertCount bx ≤ n + col → 0 < n →
      k22ExpEnd L rank cfg bx tx n (.expStore col) = .expBarArrive
  | 0, _, _, hn => absurd hn (by omega)
  | n + 1, col, hc, _ => by
    simp only [k22ExpEnd, Layout.k22Next]
    by_cases h1 : col + 1 < L.expertCount bx
    · simp only [h1, if_true]
      exact k22ExpEnd_store L rank cfg bx tx he n (col + 1) (by omega) (by omega)
    · simp only [h1, if_false, he, if_true]
      cases n <;> rfl

/-- **The hand expert thread reaches the DL-85 expert barrier.** With the expert barrier, from
the start PC of thread `(bx, tx)` of an expert CTA, `expertCount bx` steps of the expert block
end at `expBarArrive`. -/
theorem k22ExpEnd_expBarArrive (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx : Nat) (he : cfg.expertBarrier = Bool.true) (hbx : bx < L.smBegin) :
    k22ExpEnd L rank cfg bx tx (L.expertCount bx) (k22StartPC L bx tx) = .expBarArrive := by
  simp only [k22StartPC, hbx, if_true]
  exact k22ExpEnd_store L rank cfg bx tx he _ 0 (by omega) (L.expertCount_pos hbx)

/-- The hand thread's DL-85 expert barrier (`expBarArrive`): the arrival on its phase 0. -/
theorem k22Next_expBarArrive (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    Layout.k22Next L rank cfg bx tx .expBarArrive =
      .emitGroup ⟨Layout.layoutThread rank bx tx,
        .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
        (fun _ => .expBarWait) := rfl

/-- **The shape of the barrier-inserted body on the expert path.** `genBodyC` is the head
`DL:78–93`, the `DL:95` branch and the rest; the `DL:95` arm is the expert segment (one statement,
the token loop), the DL-85 expert barrier and the rest. The head and the segment hold no site, the
arm hides one and the branch is no site itself. -/
theorem genK22C_expertArm_split (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) :
    genBodyC cfg clearCfg = (genBodyC cfg clearCfg).take 8 ++
        .branch expertGuard (armOf (dl95C cfg clearCfg)) [] :: (genBodyC cfg clearCfg).drop 9 ∧
      armOf (dl95C cfg clearCfg) =
        (armOf (dl95C cfg clearCfg)).take 1 ++ barrier :: (armOf (dl95C cfg clearCfg)).drop 2 ∧
      Macro.anyNestedList (Cursor.site []) ((genBodyC cfg clearCfg).take 8) = Bool.false ∧
      Macro.anyNestedList (Cursor.site []) ((armOf (dl95C cfg clearCfg)).take 1) = Bool.false ∧
      (Macro.anyNestedList (Cursor.site []) (armOf (dl95C cfg clearCfg)) ||
        Macro.anyNestedList (Cursor.site []) []) = Bool.true ∧
      Cursor.site [] (.branch expertGuard (armOf (dl95C cfg clearCfg)) []) = Bool.false ∧
      Cursor.site [] barrier = Bool.true := by
  have hc := h.inserted
  obtain ⟨e, r⟩ := cfg
  simp only at he hr
  subst he hr
  simp only [dl95C, genBodyC, hc, if_true]
  exact ⟨rfl, rfl, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel⟩

/-- **The walk to the expert barrier (generated side).** For a body `B` that is a site-free head `H`
followed by `genBodyC`'s statements from `DL:95` on (round 16: the lowered body's head), and an
expert-CTA thread whose frame runs `H` (`DL:78–93`), sees the `DL:95` guard true and runs the expert segment, the walk of the whole
body stops at the DL-85 expert barrier, with the rest of the `DL:95` arm and the statements after
the branch as the rest. -/
theorem genK22C_expertBarrier_walk (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) (K : Walk)
    (H B : List Statement) (hB : B = H ++ (genBodyC cfg clearCfg).drop 8)
    (hH : Macro.anyNestedList (Cursor.site []) H = Bool.false) {f g1 g2 : Expr.Frame}
    (h1 : (stmtsFx ctx H lib).run f = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1) lib).run g1 = .ok g2) :
    let rest := (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9
    (Nested.walkL ctx [] chk B [] K lib).run f =
      (fun _ => (g2, barrier :: rest)) <$> chk (barrier :: rest) g2 := by
  obtain ⟨hs, ha, -, hn2, hb95, hs95, hsite⟩ := genK22C_expertArm_split cfg clearCfg h he hr
  have hd := drop_of_take_append hs
  subst hB
  intro rest
  conv_lhs => rw [hd]
  rw [walkL_append, walkL_plain ctx [] chk lib _ _ _ hH f, h1]
  show (Nested.walkS ctx [] chk _ _ _ lib).run g1 = _
  rw [Nested.walkS_branch_lib ctx [] chk lib hs95 hb95 g1, hg1]
  show (Nested.walkL ctx [] chk (armOf (dl95C cfg clearCfg)) _ _ lib).run g1 = _
  conv_lhs => rw [ha]
  rw [walkL_append, walkL_plain ctx [] chk lib _ _ _ hn2 g1, h2]
  have hb : barrier = .invoke `T.sync_threads [] := rfl
  have hok : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String (Expr.Frame × List Statement)),
      (Except.ok x >>= k) = k x := fun _ _ => rfl
  rw [hok]
  rw [hb] at hsite ⊢
  rw [Nested.walkL]
  simp only [Nested.walkS, Nested.plain, hsite, if_true, List.append_nil]
  rfl

/-! ## 24. Rounds 12–13: the `topk_idx` input premise and the `DL:134` value (plan §6 step 3)

Under `RankClearBarrier` (the barrier-inserted version). `K22TopkInput` is the named input premise
on `topk_idx` (plan §4 row 5): the rank's offset-0 dense `[numTokens, topK]` view of the `int64`
tensor (the reference's parameter dtype `"int64"`), with cell `[t, j]` holding `L.topkIdx t j`,
`num_topk = topK`, and (round 13) every value in `[-1, numExperts)` with `numExperts < 2^31`.
Round 12 found that `DL:134`, `expert_idx = topk_idx[i, j]`, lowered to
`expert_idx[0] = topk_idx[i, j]`, was refused (`"buffer store dtype mismatch"`). After #2910 the
store narrows as the pin's `BufferStore` cast does, and round 13 proves its value
(`eval_topk_read`, `eval_sc_store64`, `genK22_dl133_value`); round 12's refusal theorems were
unsigned and are deleted. -/

theorem topkLoop_loopForm : ((tokA[2]?).getD Statement.breakLoop).loopForm =
    .ok ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], topkBody⟩ := rfl

theorem topkBody_eq : topkBody =
    [.assign (.variable `expert_idx) (.call `T.alloc_var [.pos (.string "int32")]),
     .assign (.variable `rank_idx) (.call `T.alloc_var [.pos (.string "int32")]),
     .assign (.index `expert_idx [.atIndex (.integer 0)])
       (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)])] ++ topkBody.drop 3 := rfl

/-- A selected view keeps the dtype and the int64 flag. -/
theorem select_dtype_eq {v d : Expr.Region} {subs : List Expr.Subscript} (h : v.select subs = .ok d) :
    d.dtype = v.dtype ∧ d.int64 = v.int64 := by
  unfold Expr.Region.select at h
  simp only [pure_bind] at h
  split at h
  · obtain ⟨r, -, h⟩ := Expr.bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨rfl, rfl⟩
  · cases h

/-- An `int32` scalar allocation binds its name to an `int32` (not int64) integer view. -/
theorem allocate_int32 (c : Worker) (f g : Expr.Frame) (n : Name)
    (h : allocate c.storage c.cta f ⟨n, .var (.string "int32") none⟩ c.tid c.consts = .ok g) :
    ∃ r : Expr.Region, g = { f with names := (n, .region r) :: f.names, fixed := n :: f.fixed } ∧
      r.dtype = .int ∧ r.int64 = Bool.false ∧ r.axes = [⟨1, 1⟩] := by
  unfold allocate at h
  simp only at h
  split_ifs at h
  swap
  · simp [bind, Except.bind] at h
  simp only [pure_bind] at h
  obtain ⟨r, hr, h⟩ := Expr.bind_ok h
  cases h
  refine ⟨r, rfl, ?_⟩
  unfold region at hr
  simp [bind, Except.bind, pure, Except.pure, List.mapM, List.mapM.loop] at hr
  subst hr
  exact ⟨rfl, rfl, rfl⟩

open private lookupView from VeriTile.TileLang.DSL.Expr in
/-- A read through an int64 integer view is an int64 value. -/
theorem eval_index_int64 {f : Expr.Frame} {m : Name} {cs : List Index} {q : Expr.Region}
    {v : Expr.Scalar} (hq : f.names.lookup m = some (.region q)) (hqd : q.dtype = .int)
    (hq64 : q.int64 = Bool.true) (hv : Expr.eval f (.index m cs) = .ok v) : ∃ i, v = .int64 i := by
  simp only [Expr.eval] at hv
  obtain ⟨view, hview, hv⟩ := Expr.bind_ok hv
  simp only [lookupView, hq] at hview
  cases hview
  obtain ⟨subs, -, hv⟩ := Expr.bind_ok hv
  obtain ⟨sel, hsel, hv⟩ := Expr.bind_ok hv
  obtain ⟨hsd, hs64⟩ := select_dtype_eq hsel
  revert hv
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  intro hv
  simp only [hsd, hs64, hqd, hq64] at hv
  by_cases ha : sel.axes.isEmpty <;> cases hc : (f.memory.cell sel.base).readAs Triton.TileDType.int <;>
    simp_all [throw, throwThe, MonadExceptOf.throw, pure, Except.pure, bind, Except.bind]
  all_goals exact ⟨_, hv.symm⟩

theorem topkLoop_form : (Statement.loop [`j] `T.serial [.pos (.ident `num_topk)] topkBody).loopForm =
    .ok ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], topkBody⟩ := rfl

theorem stmtsFx_append_ok (c : Worker) (lib : Ops.Library) :
    ∀ (A B : List Statement) (f g : Expr.Frame), (stmtsFx c (A ++ B) lib).run f = .ok g →
      ∃ g', (stmtsFx c A lib).run f = .ok g'
  | [], _, f, _, _ => ⟨f, rfl⟩
  | s :: A, B, f, g, h => by
    simp only [List.cons_append, stmtsFx, Fx.seq] at h ⊢
    obtain ⟨g1, h1, h⟩ := Expr.bind_ok h
    obtain ⟨g', hg'⟩ := stmtsFx_append_ok c lib A B g1 g h
    exact ⟨g', by rw [h1]; exact hg'⟩

/-- UNSIGNED. **The named input premise on `topk_idx`** (plan §4 row 5, the D4
`CompiledGemmValidInit` pattern): the name is bound to the rank's offset-0 dense
`[numTokens, topK]` view of the `int64` tensor `topk_idx` (the reference's parameter dtype), whose
cell `[t, j]` holds `L.topkIdx t j`, and `num_topk` is `L.topK`, and (round 14, the weakest form
that works) every `L.topkIdx t j` is an `int32` value. Under it the pin's truncating cast at
`DL:134`/`DL:99` (#2910) is the identity. Round 13's range `[-1, numExperts)` is not needed: the
guards `DL:100` and `DL:135` skip every value outside the CTA's expert range, as the hand model's
guards on `L.topkIdx` do (`GetDispatchLayoutContract`), so an `int32` value outside
`[-1, numExperts)` acts as `-1` does. A value outside the `int32` range is not covered: the cast
would wrap it, possibly into the guarded range, where the hand model reads the unwrapped value.
The pinned host code checks neither range (DL-172, draft). -/
def K22TopkInput (L : LayoutParams) (rank : Rank) (f : Expr.Frame) : Prop :=
  (∃ r : Expr.Region, f.names.lookup `topk_idx = some (.region r) ∧
    r.base = ⟨.global rank, "topk_idx", 0⟩ ∧ r.axes = Expr.denseAxes [L.numTokens, L.topK] ∧
    r.dtype = .int ∧ r.int64 = Bool.true ∧
    ∀ (t : Fin L.numTokens) (j : Fin L.topK),
      f.memory.cell ⟨.global rank, "topk_idx", t.val * L.topK + j.val⟩ = .of .int (L.topkIdx t j)) ∧
  f.names.lookup `num_topk = some (.integer L.topK) ∧
  ∀ (t : Fin L.numTokens) (j : Fin L.topK), -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31

theorem K22TopkInput.int32 {L : LayoutParams} {rank : Rank} {f : Expr.Frame}
    (h : K22TopkInput L rank f) (t : Fin L.numTokens) (j : Fin L.topK) :
    -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31 :=
  h.2.2 t j

open private lookupView from VeriTile.TileLang.DSL.Expr in
/-- **The `DL:134` read** (`topk_idx[i, j]`): under the input premise, with `i` bound to token `t`
and `j` to `j`, the read through the int64 view is the int64 value `L.topkIdx t j`. -/
theorem eval_topk_read {L : LayoutParams} {rank : Rank} {f : Expr.Frame}
    (hin : K22TopkInput L rank f) (t : Fin L.numTokens) (j : Fin L.topK)
    (hi : f.names.lookup `i = some (.integer t.val)) (hj : f.names.lookup `j = some (.integer j.val)) :
    Expr.eval f (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)]) =
      .ok (.int64 (L.topkIdx t j)) := by
  have h32 := hin.int32 t j
  obtain ⟨⟨r, hl, hb, hax, hd, h64, hc⟩, -, -⟩ := hin
  have hs : Expr.subscripts f [.atIndex (.ident `i), .atIndex (.ident `j)] =
      .ok [.point t.val, .point j.val] := by
    simp [Expr.subscripts, Expr.eval, hi, hj, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  simp only [Expr.eval, lookupView, hl, hs, select_two r L.numTokens L.topK t.val j.val hax t.isLt j.isLt,
    bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  simp only [hb, Nat.zero_add] at *
  have hs64 : Int64.size = 18446744073709551616 := rfl
  have hbm : (L.topkIdx t j).bmod Int64.size = L.topkIdx t j := by
    rw [hs64, Int.bmod_eq_emod]
    push_cast
    split <;> omega
  simp [hd, h64, hc t j, hbm, pure, Except.pure, bind, Except.bind]

open private assign from VeriTile.TileLang.DSL.Expr in
/-- An indexed store keeps the names. -/
theorem step_assign_index_names {f g : Expr.Frame} {n : Name} {cs : List Index} {x : Value}
    (h : Expr.step f (.assign (.index n cs) x) = .ok g) : g.names = f.names := by
  simp only [Expr.step] at h
  repeat' (first | (obtain ⟨_, -, h⟩ := Expr.bind_ok h) | split at h)
  all_goals (try simp only at h)
  all_goals (try cases h)
  all_goals rfl


/-! ### Value lemmas for the head run (`DL:78–125`)

Generic over the scalar: `allocate_int32` (above) gives the one-cell `int32` view of
`n = T.alloc_var("int32")`; `eval_sc_store` reads back a store `n[0] = x` of an `int32` value;
`genK22_scalarInit` combines them for the head's declaration-and-store pairs. -/

theorem select_cell0 (r : Expr.Region) (hax : r.axes = [⟨1, 1⟩]) :
    r.select [.point 0] = .ok { r with base := { r.base with offset := r.base.offset + 0 }, axes := [] } := by
  unfold Expr.Region.select
  simp [hax, forIn, ForIn.forIn, bind, Except.bind, pure, Except.pure]

theorem narrow_self {v : Int} (hv : -2^31 ≤ v ∧ v < 2^31) : (Int32.ofInt v).toInt = v := by
  rw [Int32.toInt_ofInt]
  have hs : Int32.size = 4294967296 := rfl
  rw [hs, Int.bmod_eq_emod]
  push_cast
  split <;> omega

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
/-- **A scalar store reads back** (`DL:90–93`, `DL:111–116`, `DL:122–125`): storing an `int32`
value `v` to `n[0]` of a one-cell `int32` view makes `n[0]` evaluate to `v`. -/
theorem eval_sc_store {f g : Expr.Frame} {n : Name} {x : Value} {r : Expr.Region} {v : Int}
    (hl : f.names.lookup n = some (.region r)) (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hax : r.axes = [⟨1, 1⟩]) (hx : Expr.eval f x = .ok (.integer v)) (hv : -2^31 ≤ v ∧ v < 2^31)
    (h : Expr.step f (.assign (.index n [.atIndex (.integer 0)]) x) = .ok g) :
    g.names = f.names ∧ Expr.eval g (sc n) = .ok (.integer v) := by
  have hs : ∀ f' : Expr.Frame, Expr.subscripts f' [.atIndex (.integer 0)] = .ok [.point 0] := by
    intro f'
    simp [Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  simp only [Expr.step, hx, bind, Except.bind] at h
  simp only [assign, lookupView, hl, hs, select_cell0 r hax, bind, Except.bind] at h
  simp [hd, h64, pure, Except.pure] at h
  subst h
  refine ⟨rfl, ?_⟩
  simp only [sc, Expr.eval, lookupView, hl, hs, select_cell0 r hax, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, narrow_self hv, pure, Except.pure]
  rfl

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
/-- **The narrowing store reads back** (`DL:134`, `DL:99`, after #2910): storing an int64 value
`v` in `int32` range to `n[0]` of a one-cell `int32` view makes `n[0]` evaluate to the `int32`
value `v` (the pin's truncating cast is the identity there). -/
theorem eval_sc_store64 {f g : Expr.Frame} {n : Name} {x : Value} {r : Expr.Region} {v : Int}
    (hl : f.names.lookup n = some (.region r)) (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hax : r.axes = [⟨1, 1⟩]) (hx : Expr.eval f x = .ok (.int64 v)) (hv : -2^31 ≤ v ∧ v < 2^31)
    (h : Expr.step f (.assign (.index n [.atIndex (.integer 0)]) x) = .ok g) :
    g.names = f.names ∧ Expr.eval g (sc n) = .ok (.integer v) := by
  have hs : ∀ f' : Expr.Frame, Expr.subscripts f' [.atIndex (.integer 0)] = .ok [.point 0] := by
    intro f'
    simp [Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  simp only [Expr.step, hx, bind, Except.bind] at h
  simp only [assign, lookupView, hl, hs, select_cell0 r hax, bind, Except.bind] at h
  simp [hd, h64, pure, Except.pure] at h
  subst h
  refine ⟨rfl, ?_⟩
  simp only [sc, Expr.eval, lookupView, hl, hs, select_cell0 r hax, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, narrow_self hv, pure, Except.pure]
  rfl

/-- **The `DL:134` store under the input premise**: `expert_idx[0] = topk_idx[i, j]` on the
one-cell `int32` view of `expert_idx` stores `L.topkIdx t j`, which `expert_idx[0]` then reads
(the int64 read `eval_topk_read`, narrowed by #2910's cast, `eval_sc_store64`). This replaces
round 12's refusal `step_store_int64_refused`, which no longer holds. -/
theorem genK22_dl133_value {L : LayoutParams} {rank : Rank} {f g : Expr.Frame} {r : Expr.Region}
    (hin : K22TopkInput L rank f) (t : Fin L.numTokens) (j : Fin L.topK)
    (hi : f.names.lookup `i = some (.integer t.val)) (hj : f.names.lookup `j = some (.integer j.val))
    (hl : f.names.lookup `expert_idx = some (.region r)) (hd : r.dtype = .int)
    (h64 : r.int64 = Bool.false) (hax : r.axes = [⟨1, 1⟩])
    (h : Expr.step f (.assign (.index `expert_idx [.atIndex (.integer 0)])
      (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)])) = .ok g) :
    g.names = f.names ∧ Expr.eval g (sc `expert_idx) = .ok (.integer (L.topkIdx t j)) :=
  eval_sc_store64 hl hd h64 hax (eval_topk_read hin t j hi hj) (hin.int32 t j) h

/-- **A scalar declaration and its store** (`n = T.alloc_var("int32"); n = x`, lowered to the
allocation and `n[0] = x`): afterwards `n` is bound to a fresh one-cell view and `n[0]` evaluates
to the `int32` value of `x`. -/
theorem genK22_scalarInit (c : Worker) {f g₁ g : Expr.Frame} {n : Name} {x : Value} {v : Int}
    (ha : allocate c.storage c.cta f ⟨n, .var (.string "int32") none⟩ c.tid c.consts = .ok g₁)
    (hx : Expr.eval g₁ x = .ok (.integer v)) (hv : -2^31 ≤ v ∧ v < 2^31)
    (h : Expr.step g₁ (.assign (.index n [.atIndex (.integer 0)]) x) = .ok g) :
    ∃ r : Expr.Region, g.names = (n, .region r) :: f.names ∧ g.fixed = n :: f.fixed ∧
      Expr.eval g (sc n) = .ok (.integer v) := by
  obtain ⟨r, rfl, hd, h64, hax⟩ := allocate_int32 c f g₁ n ha
  obtain ⟨hn, he⟩ := eval_sc_store (by simp [List.lookup]) hd h64 hax hx hv h
  exact ⟨r, hn, (step_fields h).1, he⟩

/-! ## 25. Round 14: the shaped allocation records allocate (`DL:88`, `DL:119`, `DL:128`, #2922)

Under `LoweredAllocs` the per-thread run of a statement `n = T.alloc_shared(...)` or
`n = T.alloc_local(...)` runs `allocate` on the lowering's record (`allocFx`). The records of the
three shaped buffers keep the reference's closure-constant extents (`threads`, `experts_per_sm`,
`ranks_per_sm`) and the dtype string `"int32"`. Round 13 found that `Exec.region` refused both.
#2922 (in review, merged into this branch) maps an extent that names a non-negative integer of the
frame to that integer, and the dtype string `"int32"` to `T.int32`, as the pin does. Round 13's
refusal theorems (`allocate_expSh_refused`, `allocate_rankSh_refused`, `allocate_isInRank_refused`,
`allocate_int32String_refused`, `genK22_dl88_refused`, `genK22_tokA_allocRefused`) no longer hold;
they were unsigned and are deleted. In their place: with the closure constants of `DL:69–71` in the
worker's factory captures (`K22Consts c.consts`; after review 8060554710 #2922 reads extents from
`Exec.Context.consts`, set from `ScaleArgs.consts`, not from the frame), the three records allocate
the dense `int32` views `[256, 4]`, `[256, 8]` and `[8]` (`allocate_expSh_ok`,
`allocate_rankSh_ok`, `allocate_isInRank_ok`), and `DL:88` and `DL:128` run
(`genK22_dl88_ok`, `genK22_dl128_ok`). -/

/-- The allocation record of `tokens_per_expert_per_thread` (`DL:88`). -/
def expShAlloc : Allocation :=
  ⟨`tokens_per_expert_per_thread,
    .shared (.list [.ident `threads, .ident `experts_per_sm]) (.string "int32")⟩

/-- The allocation record of `tokens_per_rank_per_thread` (`DL:119`). -/
def rankShAlloc : Allocation :=
  ⟨`tokens_per_rank_per_thread,
    .shared (.list [.ident `threads, .ident `ranks_per_sm]) (.string "int32")⟩

theorem k22Allocs_shaped : k22Allocs[0]? = some expShAlloc ∧ k22Allocs[8]? = some rankShAlloc ∧
    k22Allocs[11]? = some isInRankAlloc := ⟨rfl, rfl, rfl⟩

/-- UNSIGNED helper. The factory captures `cs` (`Exec.Context.consts`, from `ScaleArgs.consts`,
the `σ` of `Program.bind`; #2922 after review 8060554710) hold the closure constants of `DL:69–71`:
`threads = 256`, `experts_per_sm = 4`, `ranks_per_sm = 8`, the values `FactoryBinding` states for
`L`. Allocation extents read only these, not the frame. -/
def K22Consts (cs : List (Name × Expr.Scalar)) : Prop :=
  cs.lookup `threads = some (.integer 256) ∧ cs.lookup `experts_per_sm = some (.integer 4) ∧
    cs.lookup `ranks_per_sm = some (.integer 8)

/-- The view an allocation record gets: the record's address for the worker, a dense `int32`
view of extents `ns`. -/
def k22View (storage : Name → String) (cta : Cta) (tid : Option Nat) (a : Allocation)
    (ns : List Nat) : Expr.Region :=
  ⟨{ a.addr cta (tid.getD 0) 0 with region := ⟨storage a.name⟩ }, Expr.denseAxes ns, .int, Bool.false⟩

/-- **`DL:88` allocates** (#2922): `[threads, experts_per_sm]` is `[256, 4]` and `"int32"` is
`T.int32`. -/
theorem allocate_expSh_ok (storage : Name → String) (cta : Cta) (f : Expr.Frame)
    (tid : Option Nat) (cs : List (Name × Expr.Scalar)) (hk : K22Consts cs) :
    allocate storage cta f expShAlloc tid cs = .ok { f with
      names := (expShAlloc.name, .region (k22View storage cta tid expShAlloc [256, 4])) :: f.names,
      fixed := expShAlloc.name :: f.fixed } := by
  obtain ⟨h1, h2, -⟩ := hk
  unfold allocate region
  simp [expShAlloc, k22View, h1, h2, bind, Except.bind, pure, Except.pure, List.mapM_cons]

/-- **`DL:119` allocates** (#2922): `[threads, ranks_per_sm]` is `[256, 8]`. -/
theorem allocate_rankSh_ok (storage : Name → String) (cta : Cta) (f : Expr.Frame)
    (tid : Option Nat) (cs : List (Name × Expr.Scalar)) (hk : K22Consts cs) :
    allocate storage cta f rankShAlloc tid cs = .ok { f with
      names := (rankShAlloc.name, .region (k22View storage cta tid rankShAlloc [256, 8])) :: f.names,
      fixed := rankShAlloc.name :: f.fixed } := by
  obtain ⟨h1, -, h3⟩ := hk
  unfold allocate region
  simp [rankShAlloc, k22View, h1, h3, bind, Except.bind, pure, Except.pure, List.mapM_cons]

/-- **`DL:128` allocates** (#2922): `[ranks_per_sm]` is `[8]`. -/
theorem allocate_isInRank_ok (storage : Name → String) (cta : Cta) (f : Expr.Frame)
    (tid : Option Nat) (cs : List (Name × Expr.Scalar))
    (h8 : cs.lookup `ranks_per_sm = some (.integer 8)) :
    allocate storage cta f isInRankAlloc tid cs = .ok { f with
      names := (isInRankAlloc.name, .region (k22View storage cta tid isInRankAlloc [8])) :: f.names,
      fixed := isInRankAlloc.name :: f.fixed } := by
  unfold allocate region
  simp [isInRankAlloc, k22View, h8, bind, Except.bind, pure, Except.pure, List.mapM_cons]

/-- `DL:88`, `tokens_per_expert_per_thread = T.alloc_shared([threads, experts_per_sm], "int32")`. -/
def dl88 : Statement := (genBody {})[2]?.getD .breakLoop

theorem dl88_eq : dl88 = .assign (.variable `tokens_per_expert_per_thread)
    (.call `T.alloc_shared [.pos (.list [.ident `threads, .ident `experts_per_sm]),
      .pos (.string "int32")]) := rfl

/-- **`DL:88` runs** for every worker with the lowering's records, at every frame that binds the
closure constants. -/
theorem genK22_dl88_ok (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs)
    (f : Expr.Frame) (hk : K22Consts c.consts) :
    (stmtFx c dl88 lib).run f = .ok { f with
      names := (expShAlloc.name, .region (k22View c.storage c.cta c.tid expShAlloc [256, 4])) :: f.names,
      fixed := expShAlloc.name :: f.fixed } := by
  have hfind : c.allocs.find? (·.name == `tokens_per_expert_per_thread) = some expShAlloc := by
    rw [hctx]; rfl
  rw [dl88_eq]
  simp only [stmtFx, hfind, allocFx]
  exact allocate_expSh_ok _ _ _ _ _ hk

/-- **`DL:128` runs**: the first statement of `tokA` succeeds at every frame binding
`ranks_per_sm`, so round 11's `hval` is no longer vacuous at the allocation. -/
theorem genK22_dl128_ok (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs)
    (f : Expr.Frame) (h8 : c.consts.lookup `ranks_per_sm = some (.integer 8)) :
    ∃ s ss, tokA = s :: ss ∧ (stmtFx c s lib).run f = .ok { f with
      names := (isInRankAlloc.name, .region (k22View c.storage c.cta c.tid isInRankAlloc [8])) ::
        f.names,
      fixed := isInRankAlloc.name :: f.fixed } := by
  have hfind : c.allocs.find? (·.name == `is_in_rank) = some isInRankAlloc := by rw [hctx]; rfl
  refine ⟨_, _, tokA_eq, ?_⟩
  simp only [stmtFx, hfind, allocFx]
  exact allocate_isInRank_ok _ _ _ _ _ h8

theorem genBodyC_take3 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    (genBodyC cfg clearCfg).take 3 = [SyncCut.declareThreads 256,
      .assign (.variable `tx) (.call `T.get_thread_binding []), dl88] := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> rfl

/-- The walk runs `DL:88` as a plain statement of the segment (no site in it). -/
theorem genK22_dl88_plain (ctx : Worker)
    (chk : List Statement → Expr.Frame → Except String Unit) (after : List Statement) (K : Walk)
    (lib : Ops.Library) :
    Nested.plain ctx [] chk dl88 after K lib = .seq (stmtFx ctx dl88 lib) K := by
  unfold Nested.plain
  rw [if_neg (by decide +kernel), if_neg (by decide +kernel)]

/-! ## 26. Round 14: non-vacuity at the start (owner list 83 item 4d)

**Finding.** The launch does not run `genBodyC` itself. `ScaleArgs.initialCursor` lowers the
TileScale scalar queries first, so a thread's start cursor holds `k22LowBody cfg clearCfg tx`:
`DL:85`, `tx = T.get_thread_binding()`, becomes `tx = <tx>` with the thread's coordinate
(`genLaunchC_start_lowered`). The executor has no step for the unlowered query
(`genK22_txStmt_refused`, `"unsupported scalar expression"`), so the head run hypothesis `h1` of
`genK22C_clearBarrier_curSim` and of `genK22C_expertBarrier_curSim`, which runs
`(genBodyC cfg clearCfg).take 8`, still has no successful run after #2922
(`genK22C_head_refused`, now refusing at statement 1, not at `DL:88`), and their premise
`p.todo = genBodyC cfg clearCfg` does not hold at a start cursor (`k22LowBody_ne`). Both
theorems were true and vacuous; round 16 deletes those forms and restates them on `k22LowBody`
(§27).

**What runs on the lowered body**, for a worker whose captures hold the closure constants, from
every frame that leaves the two assigned names free (`K22StartFrame`), for a thread of either class (rank or expert CTA;
the first three statements do not depend on `bx`): the block thread count, `tx = <tx>` and
`DL:88` all succeed, with `tx` bound to the coordinate and `tokens_per_expert_per_thread` to the
dense `[256, 4]` view (`genK22_lowHead3_ok`). `DL:119` and `DL:128` allocate at every frame for such
a worker (§25). -/

/-- `DL:85` as quoted, `tx = T.get_thread_binding()`. -/
def txStmt : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])

/-- **The unlowered thread query refuses**: the executor evaluates no TileScale query; the front
end lowers it at the start cursor (`genLaunchC_start_lowered`). -/
theorem genK22_txStmt_refused (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs)
    (f : Expr.Frame) : (stmtFx c txStmt lib).run f = .error "unsupported scalar expression" := by
  have hfind : c.allocs.find? (·.name == `tx) = none := by rw [hctx]; rfl
  simp only [txStmt, stmtFx, hfind, stepFx, Expr.step]
  rw [Expr.eval.eq_def]
  first | rfl | simp [bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

/-- **The head as stated has no successful run** (round 14: at statement 1, the unlowered query;
round 13's reason, the allocation at `DL:88`, is gone with #2922): the head run hypothesis `h1`
of the round-10/11 `genBodyC` forms of `genK22C_clearBarrier_curSim` and
`genK22C_expertBarrier_curSim` (deleted in round 16, restated on `k22LowBody` in §27) is
unsatisfiable. -/
theorem genK22C_head_refused (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (c : Worker)
    (lib : Ops.Library) (hctx : c.allocs = k22Allocs) {f g : Expr.Frame}
    (h : (stmtsFx c ((genBodyC cfg clearCfg).take 8) lib).run f = .ok g) : False := by
  have hs : (genBodyC cfg clearCfg).take 8 =
      (genBodyC cfg clearCfg).take 3 ++ ((genBodyC cfg clearCfg).take 8).drop 3 := by
    have h3 := (List.take_append_drop 3 ((genBodyC cfg clearCfg).take 8)).symm
    rwa [List.take_take, show min 3 8 = 3 from rfl] at h3
  rw [hs] at h
  obtain ⟨g', h'⟩ := stmtsFx_append_ok c lib _ _ f g h
  rw [genBodyC_take3] at h'
  simp only [stmtsFx, Fx.seq] at h'
  obtain ⟨g1, -, h'⟩ := Expr.bind_ok h'
  obtain ⟨g2, h2, -⟩ := Expr.bind_ok h'
  rw [show Statement.assign (.variable `tx) (.call `T.get_thread_binding []) = txStmt from rfl,
    genK22_txStmt_refused c lib hctx] at h2
  cases h2

/-- UNSIGNED. The body a thread's start cursor holds: `genBodyC` with `DL:85` lowered to the
thread's coordinate `tx`. -/
def k22LowBody (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) : List Statement :=
  SyncCut.declareThreads 256 :: .assign (.variable `tx) (.integer tx) :: (genBodyC cfg clearCfg).drop 2

theorem genBodyC_cons (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    genBodyC cfg clearCfg = SyncCut.declareThreads 256 :: txStmt :: (genBodyC cfg clearCfg).drop 2 := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> rfl

/-- The start cursor's body is not `genBodyC`, so the `htodo` premise of the two `CurSim`
theorems fails there. -/
theorem k22LowBody_ne (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    k22LowBody cfg clearCfg tx ≠ genBodyC cfg clearCfg := by
  intro h
  rw [genBodyC_cons] at h
  simp [k22LowBody, txStmt] at h

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout

/-! The start cursor's query lowering (`ScaleArgs.initialCursor`) is private to `ThreadLaunch`. A
sibling namespace keeps this module's own `lowerStmt` (the DL-85 insertion map) out of the way. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.K22Lowering
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open private lowerStmt lowerBody lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch

/-- A place holds no TileScale query. -/
def placeNoQuery : Place → Bool
  | .index _ cs => !indicesHaveScaleQuery cs
  | _ => Bool.true

mutual
/-- No TileScale scalar or tuple query in a statement (so the start cursor's lowering keeps it). -/
def stmtNoQuery : Statement → Bool
  | .assign p v | .update p _ v => placeNoQuery p && !hasScaleQuery v
  | .annotate _ s d => !hasScaleQuery s && !hasScaleQuery d
  | .invoke _ vs => !argsHaveScaleQuery vs
  | .ret v | .assertStatic v _ => !hasScaleQuery v
  | .branch c t e => !hasScaleQuery c && stmtsNoQuery t && stmtsNoQuery e
  | .loop _ _ vs body => !argsHaveScaleQuery vs && stmtsNoQuery body
  | .kernel .. => Bool.false
  | .role n body | .whileLoop n body => !hasScaleQuery n && stmtsNoQuery body
  | .breakLoop | .continueLoop => Bool.true

/-- No TileScale query in a statement list. -/
def stmtsNoQuery : List Statement → Bool
  | [] => Bool.true
  | s :: ss => stmtNoQuery s && stmtsNoQuery ss
end


theorem lowerPlace_pure (a : ScaleArgs) (p : Place) (h : placeNoQuery p = Bool.true) :
    lowerPlace a p = .ok p := by
  cases p with
  | index b cs =>
    simp only [placeNoQuery, Bool.not_eq_true'] at h
    simp [lowerPlace, lowerScaleQueriesIndices_pure _ _ _ h, bind, Except.bind, pure, Except.pure]
  | «variable» n => simp [lowerPlace]
  | unpack ns => simp [lowerPlace]

mutual
theorem lowerStmt_pure (a : ScaleArgs) : (s : Statement) → stmtNoQuery s = Bool.true →
    lowerStmt a s = .ok s
  | .assign p v, h => by
    simp only [stmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerPlace_pure a p h.1, lowerScaleQueries_pure _ _ v h.2, bind, Except.bind,
      pure, Except.pure]
  | .update p op v, h => by
    simp only [stmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerPlace_pure a p h.1, lowerScaleQueries_pure _ _ v h.2, bind, Except.bind,
      pure, Except.pure]
  | .annotate n x y, h => by
    simp only [stmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ x h.1, lowerScaleQueries_pure _ _ y h.2, bind,
      Except.bind, pure, Except.pure]
  | .invoke n vs, h => by
    simp only [stmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueriesArgs_pure _ _ vs h, bind, Except.bind, pure, Except.pure]
  | .ret v, h => by
    simp only [stmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ v h, bind, Except.bind, pure, Except.pure]
  | .assertStatic v m, h => by
    simp only [stmtNoQuery, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ v h, bind, Except.bind, pure, Except.pure]
  | .branch c t e, h => by
    simp only [stmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ c h.1.1, lowerBody_pure a t h.1.2,
      lowerBody_pure a e h.2, bind, Except.bind, pure, Except.pure]
  | .loop bs it vs body, h => by
    simp only [stmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueriesArgs_pure _ _ vs h.1, lowerBody_pure a body h.2, bind,
      Except.bind, pure, Except.pure]
  | .kernel .., h => by simp [stmtNoQuery] at h
  | .role n body, h => by
    simp only [stmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ n h.1, lowerBody_pure a body h.2, bind,
      Except.bind, pure, Except.pure]
  | .whileLoop n body, h => by
    simp only [stmtNoQuery, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [lowerStmt, lowerScaleQueries_pure _ _ n h.1, lowerBody_pure a body h.2, bind,
      Except.bind, pure, Except.pure]
  | .breakLoop, _ => by simp [lowerStmt]
  | .continueLoop, _ => by simp [lowerStmt]

theorem lowerBody_pure (a : ScaleArgs) : (b : List Statement) → stmtsNoQuery b = Bool.true →
    lowerBody a b = .ok b
  | [], _ => by simp [lowerBody]
  | s :: ss, h => by
    simp only [stmtsNoQuery, Bool.and_eq_true] at h
    simp [lowerBody, lowerStmt_pure a s h.1, lowerBody_pure a ss h.2, bind, Except.bind, pure,
      Except.pure]
end

/-- **The start cursor's lowering of a body that begins with the block thread count and
`tx = T.get_thread_binding()`, with no other query**: the query becomes the coordinate. -/
theorem initialCursor_txHead (a : ScaleArgs) (σ : DistState) (n : Nat) (rest : List Statement)
    (hrest : stmtsNoQuery rest = Bool.true) {tx : Nat}
    (htx : evalQueryNat a `T.get_thread_binding none = .ok tx) :
    a.initialCursor σ (SyncCut.declareThreads n ::
        .assign (.variable `tx) (.call `T.get_thread_binding []) :: rest) [] none =
      (fun f => Cursor.start f (SyncCut.declareThreads n :: .assign (.variable `tx) (.integer tx) ::
        rest) []) <$> a.toExecFrame σ none := by
  have h0 : stmtNoQuery (SyncCut.declareThreads n) = Bool.true := by
    simp [stmtNoQuery, SyncCut.declareThreads, placeNoQuery, hasScaleQuery]
  have hb : lowerBody a (SyncCut.declareThreads n ::
      .assign (.variable `tx) (.call `T.get_thread_binding []) :: rest) =
      .ok (SyncCut.declareThreads n :: .assign (.variable `tx) (.integer tx) :: rest) := by
    simp only [lowerBody, lowerStmt_pure a _ h0, lowerBody_pure a _ hrest, lowerStmt,
      lowerPlace_pure a (.variable `tx) rfl]
    rw [lowerScaleQueries.eq_def]
    simp [isScaleScalarQuery, htx, bind, Except.bind, pure, Except.pure]
  unfold ScaleArgs.initialCursor
  cases a.toExecFrame σ none <;> simp_all [bind, Except.bind, pure, Except.pure, Functor.map, Except.map]

end VeriTile.Bench.TileScaleDeepEPV1.K22Lowering

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (K22BarrierCfg LayoutParams K22PC k22StartPC DL85CompilerBarrier)
open VeriTile.Bench.TileScaleDeepEPV1.DL85Insertion
  (insertedBody quotedBody barrier isExpertRead isRankRead beforeList)
open VeriTile.Bench.TileScaleDeepEPV1.K22Lowering (stmtsNoQuery initialCursor_txHead)

theorem genBodyC_rest_noQuery (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    stmtsNoQuery ((genBodyC cfg clearCfg).drop 2) = Bool.true := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- **`T.get_thread_binding()` at a thread of a `[256, 1, 1]` block** is its `x` coordinate. -/
theorem evalQueryNat_tx (a : ScaleArgs) {tx ty tz : Nat} (hth : a.threads = [256, 1, 1])
    (hc : a.threadCoord = [tx, ty, tz]) (htx : tx < 256) :
    evalQueryNat a `T.get_thread_binding none = .ok tx := by
  have hl : tx < int32Limit := by unfold int32Limit; omega
  simp [evalQueryNat, hth, hc, htx, checkedNat, hl]

/-- **The launch starts every participant on the lowered body** (`DL:85` lowered to its
coordinate; replaces the reading of `genLaunchC_start` that the cursor holds `genBodyC`). -/
theorem genLaunchC_start_lowered (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (hc : LoweredAllocs cfg) {a : ScaleArgs} (h : threads a.threadAgent = some a) {tx : Nat}
    (htx : evalQueryNat a `T.get_thread_binding none = .ok tx) :
    (genLaunchC env σ threads cfg clearCfg).start a.threadAgent =
      some ((fun f => Cursor.start f (k22LowBody cfg clearCfg tx) []) <$> a.toExecFrame σ none) := by
  rw [genLaunchC_start env σ threads cfg clearCfg hc h, genBodyC_cons]
  exact congrArg some (initialCursor_txHead a σ 256 _ (genBodyC_rest_noQuery cfg clearCfg) htx)

/-- UNSIGNED helper. A start frame of K22: the two names the first statements assign (the block
thread count and `tx`) are free. -/
def K22StartFrame (f : Expr.Frame) : Prop :=
  SyncCut.threadsName ∉ f.fixed ∧ `tx ∉ f.fixed ∧
    f.names.lookup SyncCut.threadsName = none ∧ f.names.lookup `tx = none

theorem k22LowBody_take3 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    (k22LowBody cfg clearCfg tx).take 3 =
      [SyncCut.declareThreads 256, .assign (.variable `tx) (.integer tx), dl88] := by
  obtain ⟨e, r⟩ := cfg
  unfold k22LowBody genBodyC
  split <;> cases e <;> cases r <;> rfl

open private assign from VeriTile.TileLang.DSL.Expr in
theorem step_assign_fresh {f : Expr.Frame} {n : Name} {v : Nat} (hv : v < 2^31)
    (hfx : n ∉ f.fixed) (hl : f.names.lookup n = none) :
    Expr.step f (.assign (.variable n) (.integer v)) =
      .ok { f with names := (n, .integer (v : Int)) :: f.names } := by
  have hv' : v < 2147483648 := hv
  simp [Expr.step, Expr.eval, assign, hv', hfx, hl, bind, Except.bind, pure, Except.pure]

/-- **Non-vacuity at the start (owner list 83 item 4d)**: on the lowered body, for a thread of
either class (the first three statements do not depend on `bx`), the block thread count,
`tx = <tx>` and `DL:88` succeed from every start frame; afterwards `tx` holds the coordinate and
`tokens_per_expert_per_thread` the dense `int32` view `[256, 4]`. -/
theorem genK22_lowHead3_ok (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {tx : Nat}
    (htx : tx < 256) (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs)
    (hk : K22Consts c.consts) (f : Expr.Frame) (hf : K22StartFrame f) :
    ∃ g, (stmtsFx c ((k22LowBody cfg clearCfg tx).take 3) lib).run f = .ok g ∧
      g.names.lookup `tx = some (.integer tx) ∧
      g.names.lookup expShAlloc.name =
        some (.region (k22View c.storage c.cta c.tid expShAlloc [256, 4])) := by
  obtain ⟨hf1, hf2, hl1, hl2⟩ := hf
  let f1 : Expr.Frame := ⟨f.memory, (SyncCut.threadsName, .integer ((256 : Nat) : Int)) :: f.names,
    f.fixed, f.floats⟩
  let f2 : Expr.Frame := ⟨f.memory, (`tx, .integer (tx : Int)) :: f1.names, f.fixed, f.floats⟩
  have h0 : Expr.step f (SyncCut.declareThreads 256) = .ok f1 :=
    step_assign_fresh (v := 256) (by norm_num) hf1 hl1
  have hl2' : f1.names.lookup `tx = none := by
    simp only [f1, List.lookup]
    rw [show (`tx == SyncCut.threadsName) = Bool.false from by decide]
    exact hl2
  have h1 : Expr.step f1 (.assign (.variable `tx) (.integer tx)) = .ok f2 :=
    step_assign_fresh (v := tx) (by omega) (f := f1) hf2 hl2'
  have h2 := genK22_dl88_ok c lib hctx f2 hk
  have e0 : (stmtFx c (SyncCut.declareThreads 256) lib).run f = .ok f1 := by
    simp only [SyncCut.declareThreads, stmtFx, stepFx]
    exact h0
  have e1 : (stmtFx c (.assign (.variable `tx) (.integer tx)) lib).run f1 = .ok f2 := by
    simp only [stmtFx, stepFx]
    exact h1
  refine ⟨⟨f2.memory, (expShAlloc.name, .region (k22View c.storage c.cta c.tid expShAlloc [256, 4])) ::
      f2.names, expShAlloc.name :: f2.fixed, f2.floats⟩, ?_, ?_, ?_⟩
  · rw [k22LowBody_take3]
    simp only [stmtsFx, Fx.seq]
    simp only [e0, e1, h2, bind, Except.bind]
    rfl
  · have hne : (`tx == `tokens_per_expert_per_thread) = Bool.false := by decide
    simp [List.lookup, expShAlloc, f2, hne]
  · simp [List.lookup, expShAlloc]

/-! ### Value lemmas for the head run after the allocation fix (prep, `DL:93`, `DL:116`) -/

/-- **`T.min` on two `int32` values** (`DL:93`, `DL:116`). -/
theorem eval_min_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (ha : -2^31 ≤ a ∧ a < 2^31) (hb : -2^31 ≤ b ∧ b < 2^31) :
    Expr.eval f (.call `T.min [.pos x, .pos y]) = .ok (.integer (min a b)) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.extreme
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  simp only [Bool.or_self, Bool.false_eq_true, if_false]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.signed
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.int32
  simp only [pure, Except.pure, bind, Except.bind]
  have : -2147483648 ≤ a ∧ -2147483648 ≤ b ∧ (2147483648 ≤ a → b < 2147483648) :=
    ⟨by omega, by omega, fun _ => by omega⟩
  simp [this]
  exact this.2.2

open private binary intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_le_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b)) :
    Expr.eval f (.binary .le x y) = .ok (.boolean (decide (a ≤ b))) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.binary
  simp only
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  simp [pure, Except.pure]

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
/-- Floor division of a nonnegative `int32` value by a positive one (`DL:136`, `DL:101`). -/
theorem eval_floorDiv_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (ha : 0 ≤ a ∧ a < 2^31) (hb : 0 < b) :
    Expr.eval f (.binary .floorDiv x y) = .ok (.integer (a / b)) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.binary
  simp only
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.signed
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.int32
  have hq0 : 0 ≤ a / b := Int.ediv_nonneg ha.1 hb.le
  have hq1 : a / b ≤ a := Int.ediv_le_self b ha.1
  have hb0 : b ≠ 0 := by omega
  have hfd : (Binary.floorDiv == Binary.floorDiv) = Bool.true := rfl
  simp [hb0, hb, hfd, pure, Except.pure, bind, Except.bind]
  omega

/-- The DL:131 body's guard `DL:135`, `expert_begin <= expert_idx and expert_idx < expert_end`
(lowered to the `[0]` cells), from the values of the three scalars. -/
def guard135 : Value := ((topkBody[3]?).map fun s => match s with
  | .branch c _ _ => c | _ => .boolean Bool.false).getD (.boolean Bool.false)

theorem guard135_eq : guard135 = .binary .and (.binary .le (sc `expert_begin) (sc `expert_idx))
    (.binary .lt (sc `expert_idx) (sc `expert_end)) := rfl

theorem eval_guard135 {f : Expr.Frame} {eb v ee : Int}
    (hb : Expr.eval f (sc `expert_begin) = .ok (.integer eb))
    (hv : Expr.eval f (sc `expert_idx) = .ok (.integer v))
    (he : Expr.eval f (sc `expert_end) = .ok (.integer ee)) :
    Expr.eval f guard135 = .ok (.boolean (decide (eb ≤ v) && decide (v < ee))) := by
  rw [guard135_eq]
  exact eval_and_bool (eval_le_int hb hv) (eval_lt_int hv he)

/-- **The rank index `DL:136`**: `expert_idx // experts_per_rank - rank_begin_idx` (lowered to the
`[0]` cells) is the hand model's column `v / experts_per_rank - rank_begin`, for a guarded expert
`rank_begin * experts_per_rank ≤ v`. -/
theorem eval_rankIdx136 {f : Expr.Frame} {v e rb : Int}
    (hv : Expr.eval f (sc `expert_idx) = .ok (.integer v))
    (he : f.names.lookup `experts_per_rank = some (.integer e))
    (hr : Expr.eval f (sc `rank_begin_idx) = .ok (.integer rb))
    (hv0 : 0 ≤ v ∧ v < 2^31) (he0 : 0 < e) (hrb : 0 ≤ rb ∧ rb * e ≤ v) :
    Expr.eval f (.binary .sub (.binary .floorDiv (sc `expert_idx) (.ident `experts_per_rank))
        (sc `rank_begin_idx)) = .ok (.integer (v / e - rb)) := by
  have hq := eval_floorDiv_int hv (eval_ident he) hv0 he0
  have h1 : rb ≤ v / e := (Int.le_ediv_iff_mul_le he0).2 hrb.2
  have h2 : v / e ≤ v := Int.ediv_le_self e hv0.1
  exact eval_sub_int hq hr (by omega)


/-! ## 27. Round 16: the `CurSim` theorems on the lowered body, the shared `T.clear` and the head run

**Restated `CurSim` (non-vacuous at the head).** `genK22C_clearBarrier_curSim` and
`genK22C_expertBarrier_curSim` now take `p.todo = k22LowBody cfg clearCfg tx`, the start cursor's
body (`genLaunchC_start_lowered`), and their head run `h1` is over `(k22LowBody ..).take 8`. Only
statement 1 differs from `genBodyC`, and it is a plain assignment: `k22LowBody_split` and
`k22LowBody_head_free` split off the head before the kernel `decide` steps, and the two walks of
§20 and §23 take any site-free head. The `genBodyC` forms, vacuous by `genK22C_head_refused` and
`k22LowBody_ne`, are deleted.

**The shared `T.clear` (`DL:89`, `DL:120`).** `genK22_sharedClear_contract` follows `invokeFx` →
`contractFor` → `threadLibraryAt` `T.clear` = `threadClearBuilder k22Plan` → `threadFillFor` on a
shared base → `threadClearContract (0, 256, 4)`, and `genK22_sharedClear_ok` discharges
`ThreadFillOk` (`k22View_threadFillOk`) for every thread `t < 256` of the CTA. It holds for any
shared record, so for `DL:120` with `rankShAlloc` as well.

**The head run (owner list 83 item 4d).** `genK22_lowHead8_ok` runs `DL:78–93` from
`genK22_lowHead3_ok`'s head, the clear, two `genK22_scalarInit`-style declarations and stores and
`eval_min_int`, for a thread of either class, with the guard values of `DL:95`
(`genK22_lowHead8_guard`). The remaining run hypotheses of the two `CurSim` theorems (`h2`, `h3` and
the guards for the rank class; the expert segment `h2` for the expert class) stay named (round 18,
§29: the rank class's are discharged with #2928 stacked).

**For #2915.** `genBodyC_sites_blockBarrier`: every site is `T.sync_threads()` (no named barrier,
so no other event of the body reaches the block-barrier phase object); `k22_threadAgent`,
`k22_threadAgent_mem`, `k22_genMembers_nodup`: the participants of a `[256, 1, 1]` block are the 256
distinct agents `.thread c (t / 32) t`. The roster itself stays the environment's (`genLaunchC`
copies it).

**Constants.** `LoweredConsts` (unsigned candidate premise): each thread's `ScaleArgs.consts` is the
factory captures `Exec.captures (genProgram cfg) args`. Deriving `K22Consts` from it needs the
symbolic run of the factory prelude (`DL:69–74`, with `num_sms` and `experts_per_rank` folded from
symbolic arguments); not done, so `K22Consts` stays a named premise. -/

/-- The lowered body agrees with `genBodyC` from statement 2 on. -/
theorem k22LowBody_drop8 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    (k22LowBody cfg clearCfg tx).drop 8 = (genBodyC cfg clearCfg).drop 8 := by
  show ((genBodyC cfg clearCfg).drop 2).drop 6 = _
  rw [List.drop_drop]

theorem k22LowBody_split (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    k22LowBody cfg clearCfg tx = (k22LowBody cfg clearCfg tx).take 8 ++ (genBodyC cfg clearCfg).drop 8 := by
  rw [← k22LowBody_drop8 cfg clearCfg tx, List.take_append_drop]

/-- The lowered head (`DL:78–93`) holds no site: statements 0 and 1 are plain assignments, the rest
is `genBodyC`'s. -/
theorem k22LowBody_head_free (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    Macro.anyNestedList (Cursor.site []) ((k22LowBody cfg clearCfg tx).take 8) = Bool.false := by
  show Macro.anyNestedList (Cursor.site []) (((genBodyC cfg clearCfg).drop 2).take 6) = Bool.false
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

theorem k22LowBody_code (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    Macro.anyNestedList (Cursor.site []) ((k22LowBody cfg clearCfg tx).takeWhile
      fun s => !Cursor.site [] s) =
    Macro.anyNestedList (Cursor.site []) (((genBodyC cfg clearCfg).drop 2).takeWhile
      fun s => !Cursor.site [] s) := rfl

/-- The lowered body's local code hides a site (the branches up to the first barrier), so the walk
runs it. -/
theorem k22LowBody_nested (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true) (tx : Nat) :
    Macro.anyNestedList (Cursor.site []) ((k22LowBody cfg clearCfg tx).takeWhile
      fun s => !Cursor.site [] s) = Bool.true := by
  rw [k22LowBody_code]
  have hc := h.inserted
  obtain ⟨e, r⟩ := cfg
  simp only at he
  subst he
  simp only [genBodyC, hc, if_true]
  cases r <;> decide +kernel

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_mul_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hr : -2^31 ≤ a * b ∧ a * b < 2^31) :
    Expr.eval f (.binary .mul x y) = .ok (.integer (a * b)) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.binary
  simp only
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.signed
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.int32
  simp [pure, Except.pure]
  rw [if_pos (by omega)]
  rfl

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_add_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hr : -2^31 ≤ a + b ∧ a + b < 2^31) :
    Expr.eval f (.binary .add x y) = .ok (.integer (a + b)) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.binary
  simp only
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.signed
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.int32
  simp [pure, Except.pure]
  rw [if_pos (by omega)]
  rfl

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
/-- A scalar store `n[0] = x` of an `int32` value to a one-cell `int32` view runs. -/
theorem step_sc_store_ok {f : Expr.Frame} {n : Name} {x : Value} {r : Expr.Region} {v : Int}
    (hl : f.names.lookup n = some (.region r)) (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hax : r.axes = [⟨1, 1⟩]) (hx : Expr.eval f x = .ok (.integer v)) :
    ∃ g, Expr.step f (.assign (.index n [.atIndex (.integer 0)]) x) = .ok g := by
  have hs : ∀ f' : Expr.Frame, Expr.subscripts f' [.atIndex (.integer 0)] = .ok [.point 0] := by
    intro f'
    simp [Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  simp only [Expr.step, hx, bind, Except.bind]
  simp only [assign, lookupView, hl, hs, select_cell0 r hax, bind, Except.bind]
  simp [hd, h64, pure, Except.pure]

/-- **`ThreadFillOk` for a shared view** of the lowering (`DL:89`, `DL:120`): the dtype matches,
the agent is a thread of the view's CTA, the base is visible to it, the space is shared and `t` lies
in `k22Plan`'s range `[0, 256)`. -/
theorem k22View_threadFillOk (storage : Name → String) (cta : Cta) (tid : Option Nat) (a : Allocation)
    (ns : List Nat) {sh ty : Value} (ha : a.form = .shared sh ty) {g t : Nat} (ht : t < 256)
    (v : VeriTile.Triton.MemCell) (hv : v.1 = (k22View storage cta tid a ns).dtype) :
    Ops.ThreadFillOk (.thread cta g t) (k22View storage cta tid a ns) v 0 256 := by
  have hs : (k22View storage cta tid a ns).base.space = .shared cta := by
    simp [k22View, Allocation.addr, ha, AllocForm.space]
  refine ⟨⟨hv, rfl, ?_⟩, by rw [hs]; rfl, ?_⟩
  · show ViewName.Visible _ _
    unfold ViewName.Visible
    rw [hs]; rfl
  · simp [Ops.agentThread?, ht]

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- **The shared `T.clear` contract** (`invokeFx` → `contractFor` → `threadLibraryAt` `T.clear` =
`threadClearBuilder k22Plan` → `threadFillFor` on a shared base): `threadClearContract (0, 256, 4)`. -/
theorem genK22_sharedClear_contract (c : Worker) (a : Allocation) (ns : List Nat) (f : Expr.Frame)
    (hl : f.names.lookup a.name = some (.region (k22View c.storage c.cta c.tid a ns)))
    {sh ty : Value} (ha : a.form = .shared sh ty) :
    contractFor c.toContext f (.invoke `T.clear [.pos (.ident a.name)]) c.agent
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan) =
      .ok (Ops.threadClearContract c.agent (k22View c.storage c.cta c.tid a ns) 0 256 4) := by
  have ht : ∀ m, (Statement.invoke `T.clear [.pos (.ident a.name)]).tileOpAt m =
      .ok ⟨`T.clear, [(`buffer, some (.ident a.name))]⟩ := by
    intro m; cases m <;> rfl
  have hs : (k22View c.storage c.cta c.tid a ns).base.space = .shared c.cta := by
    simp [k22View, Allocation.addr, ha, AllocForm.space]
  simp only [contractFor, ht, bind, Except.bind]
  change Ops.threadClearBuilder k22Plan c.agent f.names ⟨`T.clear, [(`buffer, some (.ident a.name))]⟩ = _
  unfold Ops.threadClearBuilder
  have hro : regionOperand f.names (some (.ident a.name)) = .ok (k22View c.storage c.cta c.tid a ns) := by
    unfold regionOperand; simp only [hl]
  change (regionOperand f.names (some (.ident a.name)) >>= fun buffer => _) = _
  rw [hro]
  simp only [bind, Except.bind, Ops.threadFillFor, hs, k22Plan]
  rfl

/-- **The shared `T.clear` succeeds** (owner list 83 item 4d) for every thread `t < 256` of the
view's CTA: its share of the partition is written. -/
theorem genK22_sharedClear_ok (c : Worker) {g t : Nat} (hag : c.agent = .thread c.cta g t)
    (ht : t < 256) (a : Allocation) (ns : List Nat) (f : Expr.Frame)
    (hl : f.names.lookup a.name = some (.region (k22View c.storage c.cta c.tid a ns)))
    {sh ty : Value} (ha : a.form = .shared sh ty) :
    (stmtFx c (.invoke `T.clear [.pos (.ident a.name)])
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
      .ok { f with memory := (Ops.threadClearContract c.agent
        (k22View c.storage c.cta c.tid a ns) 0 256 4).effect f.memory } := by
  simp only [stmtFx, invokeFx, genK22_sharedClear_contract c a ns f hl ha, bind, Except.bind,
    applyContract, Ops.Contract.run]
  rw [if_pos (by rw [hag]; exact k22View_threadFillOk c.storage c.cta c.tid a ns ha ht _ rfl)]
  rfl

theorem stmtsFx_append_run (c : Worker) (lib : Ops.Library) :
    ∀ (A B : List Statement) (f : Expr.Frame),
      (stmtsFx c (A ++ B) lib).run f = (stmtsFx c A lib).run f >>= (stmtsFx c B lib).run
  | [], _, f => by simp [stmtsFx, Fx.ok, bind, Except.bind]
  | s :: A, B, f => by
    simp only [List.cons_append, stmtsFx, Fx.seq]
    cases h : (stmtFx c s lib).run f with
    | error e => rfl
    | ok g => exact stmtsFx_append_run c lib A B g

/-- A store `n[cs] = x` changes no cell outside the region bound to `n`. -/
theorem step_store_frame {f g : Expr.Frame} {n : Name} {cs : List Index} {x : Value} {r : Expr.Region}
    (hl : f.names.lookup n = some (.region r)) (h : Expr.step f (.assign (.index n cs) x) = .ok g) :
    ∀ p, p ∉ regionSet r → g.memory.cell p = f.memory.cell p := by
  obtain ⟨ns, w, rfl, -, hw, -⟩ := (Expr.step_congr f f.memory _ (fun _ _ => rfl)).2.2 g h
  intro p hp
  cases w with
  | none => rfl
  | some qv =>
    obtain ⟨q, v⟩ := qv
    have hq : q ∈ Expr.stepWrites f (.assign (.index n cs) x) := by rw [hw]; rfl
    obtain ⟨r', hl', hq'⟩ := indexCell_region hq
    rw [hl] at hl'
    cases hl'
    have hne : p ≠ q := fun e => hp (e ▸ hq')
    simp [Expr.applyWrite, DistState.putCell, hne]

/-! ### The head run `DL:78–93` of the lowered body -/
def dl90a : Statement := .assign (.variable `expert_begin_idx) (.call `T.alloc_var [.pos (.string "int32")])
/-- `DL:91`, the begin store `expert_begin_idx = bx * experts_per_sm` (lowered). Round 17's text
called it `DL:90`, which is its declaration `dl90a`. -/
def dl91 : Statement :=
  .assign (.index `expert_begin_idx [.atIndex (.integer 0)]) (.binary .mul (.ident `bx) (.ident `experts_per_sm))
/-- `DL:92`, the declaration of `expert_end_idx`. -/
def dl93a : Statement := .assign (.variable `expert_end_idx) (.call `T.alloc_var [.pos (.string "int32")])
def dl93 : Statement :=
  .assign (.index `expert_end_idx [.atIndex (.integer 0)])
    (.call `T.min [.pos (.binary .add (sc `expert_begin_idx) (.ident `experts_per_sm)), .pos (.ident `num_experts)])

theorem k22LowBody_take8 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    (k22LowBody cfg clearCfg tx).take 8 = [SyncCut.declareThreads 256,
      .assign (.variable `tx) (.integer tx), dl88, dl89, dl90a, dl91, dl93a, dl93] := by
  obtain ⟨e, r⟩ := cfg
  unfold k22LowBody genBodyC
  split <;> cases e <;> cases r <;> rfl

def k22Var (c : Worker) (n : Name) : Expr.Region :=
  ⟨{ (⟨n, .var (.string "int32") none⟩ : Allocation).addr c.cta (c.tid.getD 0) 0 with
    region := ⟨c.storage n⟩ }, Expr.denseAxes [1], .int, Bool.false⟩

theorem allocate_var_eq (c : Worker) (htid : c.tid.isSome = Bool.true) (f : Expr.Frame) (n : Name) :
    allocate c.storage c.cta f ⟨n, .var (.string "int32") none⟩ c.tid c.consts =
      .ok { f with names := (n, .region (k22Var c n)) :: f.names, fixed := n :: f.fixed } := by
  unfold allocate region
  simp [htid, k22Var, bind, Except.bind, pure, Except.pure, List.mapM_cons]

theorem genK22_lowHead3_frame (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {tx : Nat}
    (htx : tx < 256) (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs)
    (hk : K22Consts c.consts) (f : Expr.Frame) (hf : K22StartFrame f) :
    ∃ g, (stmtsFx c ((k22LowBody cfg clearCfg tx).take 3) lib).run f = .ok g ∧
      g.names = (expShAlloc.name, .region (k22View c.storage c.cta c.tid expShAlloc [256, 4])) ::
        (`tx, .integer (tx : Int)) :: (SyncCut.threadsName, .integer ((256 : Nat) : Int)) :: f.names ∧
      g.floats = f.floats ∧ g.fixed = expShAlloc.name :: f.fixed ∧ g.memory = f.memory := by
  obtain ⟨hf1, hf2, hl1, hl2⟩ := hf
  let f1 : Expr.Frame := ⟨f.memory, (SyncCut.threadsName, .integer ((256 : Nat) : Int)) :: f.names,
    f.fixed, f.floats⟩
  let f2 : Expr.Frame := ⟨f.memory, (`tx, .integer (tx : Int)) :: f1.names, f.fixed, f.floats⟩
  have h0 : Expr.step f (SyncCut.declareThreads 256) = .ok f1 :=
    step_assign_fresh (v := 256) (by norm_num) hf1 hl1
  have hl2' : f1.names.lookup `tx = none := by
    simp only [f1, List.lookup]
    rw [show (`tx == SyncCut.threadsName) = Bool.false from by decide]
    exact hl2
  have h1 : Expr.step f1 (.assign (.variable `tx) (.integer tx)) = .ok f2 :=
    step_assign_fresh (v := tx) (by omega) (f := f1) hf2 hl2'
  have h2 := genK22_dl88_ok c lib hctx f2 hk
  have e0 : (stmtFx c (SyncCut.declareThreads 256) lib).run f = .ok f1 := by
    simp only [SyncCut.declareThreads, stmtFx, stepFx]
    exact h0
  have e1 : (stmtFx c (.assign (.variable `tx) (.integer tx)) lib).run f1 = .ok f2 := by
    simp only [stmtFx, stepFx]
    exact h1
  refine ⟨⟨f.memory, (expShAlloc.name, .region (k22View c.storage c.cta c.tid expShAlloc [256, 4])) ::
    f2.names, expShAlloc.name :: f2.fixed, f2.floats⟩, ?_, rfl, rfl, rfl, rfl⟩
  rw [k22LowBody_take3]
  simp only [stmtsFx, Fx.seq]
  simp only [e0, e1, h2, bind, Except.bind]
  rfl

theorem k22LowBody_take8_split (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    (k22LowBody cfg clearCfg tx).take 8 =
      (k22LowBody cfg clearCfg tx).take 3 ++ [dl89, dl90a, dl91, dl93a, dl93] := by
  rw [k22LowBody_take8, k22LowBody_take3]
  rfl

/-- A scalar declaration of the lowering's records runs: a fresh one-cell `int32` view. -/
theorem stmtFx_var_ok (c : Worker) (lib : Ops.Library) (htid : c.tid.isSome = Bool.true) (n : Name)
    (hn : c.allocs.find? (·.name == n) = some ⟨n, .var (.string "int32") none⟩) (f : Expr.Frame) :
    ∃ g, (stmtFx c (.assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])) lib).run f =
        .ok g ∧ g.names = (n, .region (k22Var c n)) :: f.names ∧ g.memory = f.memory ∧
      g.floats = f.floats :=
  ⟨{ f with names := (n, .region (k22Var c n)) :: f.names, fixed := n :: f.fixed },
    by simp only [stmtFx, hn, allocFx]; exact allocate_var_eq c htid f n, rfl, rfl, rfl⟩

/-- The fixed name a scalar declaration adds (round 20). -/
theorem stmtFx_var_fixed (c : Worker) (lib : Ops.Library) (htid : c.tid.isSome = Bool.true) (n : Name)
    (hn : c.allocs.find? (·.name == n) = some ⟨n, .var (.string "int32") none⟩) {f g : Expr.Frame}
    (h : (stmtFx c (.assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])) lib).run f =
      .ok g) :
    g.fixed = n :: f.fixed := by
  have e : (stmtFx c (.assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])) lib).run f =
      .ok { f with names := (n, .region (k22Var c n)) :: f.names, fixed := n :: f.fixed } := by
    simp only [stmtFx, hn, allocFx]; exact allocate_var_eq c htid f n
  rw [e] at h; cases h; rfl

/-- **The shared `T.clear` runs** (existential form): only the memory changes. -/
theorem genK22_sharedClear_run (c : Worker) {g t : Nat} (hag : c.agent = .thread c.cta g t)
    (ht : t < 256) (a : Allocation) (ns : List Nat) (f : Expr.Frame)
    (hl : f.names.lookup a.name = some (.region (k22View c.storage c.cta c.tid a ns)))
    {sh ty : Value} (ha : a.form = .shared sh ty) :
    ∃ g', (stmtFx c (.invoke `T.clear [.pos (.ident a.name)])
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g' ∧
      g'.names = f.names ∧ g'.floats = f.floats :=
  ⟨{ f with memory := (Ops.threadClearContract c.agent
      (k22View c.storage c.cta c.tid a ns) 0 256 4).effect f.memory },
    genK22_sharedClear_ok c hag ht a ns f hl ha, rfl, rfl⟩

/-- **The expert clear `DL:89` for thread `tx`** (round 20): its share writes the `int32` zero into
row `tx` of the `[256, 4]` view (`genK22_expertClear_ownRow`) and changes no cell outside the
view's shared space. -/
theorem genK22_expClear_cells (c : Worker) {g tx : Nat} (hag : c.agent = .thread c.cta g tx)
    (htx : tx < 256) (σ : DistState) :
    (∀ e < 4, ((Ops.threadClearContract c.agent (k22View c.storage c.cta c.tid expShAlloc [256, 4]) 0
        256 4).effect σ).cell
        { (k22View c.storage c.cta c.tid expShAlloc [256, 4]).base with
          offset := (k22View c.storage c.cta c.tid expShAlloc [256, 4]).base.offset + tx * 4 + e } =
        .of .int 0) ∧
    ∀ p, p.space ≠ .shared c.cta →
      ((Ops.threadClearContract c.agent (k22View c.storage c.cta c.tid expShAlloc [256, 4]) 0 256
        4).effect σ).cell p = σ.cell p := by
  set r := k22View c.storage c.cta c.tid expShAlloc [256, 4] with hr
  have hext : r.extents = [256, 4] := rfl
  refine ⟨fun e he => ?_, fun p hp => ?_⟩
  · have hmem : ({ r.base with offset := r.base.offset + tx * 4 + e } : Addr) ∈
        Ops.fillShare r 0 256 4 ((Ops.agentThread? c.agent).getD 0) := by
      rw [hag]
      refine Ops.mem_fillShare.2 ⟨[tx, e], ?_, ?_, ?_⟩
      · rw [hext, Expr.mem_indices]; simp [Expr.inBounds, htx, he]
      · rw [hext, genK22_expertClear_ownRow tx e he]
        simp [Ops.agentThread?, Nat.mod_eq_of_lt htx]
      · simp [Expr.Region.addrAt, Expr.offsetOf, r, k22View, Expr.denseAxes]
        omega
    exact Ops.overlay_cell_of_mem σ _ hmem
  · refine Ops.overlay_cell_of_not_mem σ _ (fun h => hp ?_)
    exact Expr.Region.space_of_mem_cells (Ops.fillShare_subset_cells h)

theorem stmtsFx_cons_ok (c : Worker) (lib : Ops.Library) {s : Statement} {ss : List Statement}
    {g g' : Expr.Frame} (h : (stmtFx c s lib).run g = .ok g') :
    (stmtsFx c (s :: ss) lib).run g = (stmtsFx c ss lib).run g' := by
  simp only [stmtsFx, Fx.seq, h]
  rfl

/-- The five names the head `DL:78–93` binds (round 18). -/
def k22Head8Names : List Name :=
  [SyncCut.threadsName, `tx, `tokens_per_expert_per_thread, `expert_begin_idx, `expert_end_idx]

/-- **The head `DL:78–93` runs on the lowered body** (owner list 83 item 4d), for a thread of either
class, from every start frame binding `bx`, `experts_per_sm = 4` and `num_experts` (the start
frame holds the grid binders and `ScaleArgs.tensors`; `DL:91` and `DL:93` read the constant
`experts_per_sm` from the frame, while the allocations read it from the captures), with distinct
storage for the two scalars: afterwards `expert_begin_idx[0] = 4·bx`, `expert_end_idx[0] =
min(4·bx + 4, num_experts)`, the block thread count is 256 and the barrier phase is the start
frame's. This is the head run `h1` of both `CurSim` theorems below. Round 20: it also exports
what the expert segment `DL:96` reads from its end frame (`k22ExpLoopFrame_of_head`): the fixed
names, the bindings of `tx`, the counts view and the two range scalars, that the clear `DL:89`
zeroes row `tx` of the counts, and that no cell outside the CTA's shared space and the thread's
local space changes (so the `topk_idx` cells are kept). -/
theorem genK22_lowHead8_ok (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {tx g : Nat}
    (htx : tx < 256) (c : Worker) (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts)
    (hag : c.agent = .thread c.cta g tx) (htid : c.tid.isSome = Bool.true)
    (hst : c.storage `expert_begin_idx ≠ c.storage `expert_end_idx)
    (f : Expr.Frame) (hf : K22StartFrame f) {bx ne : Int}
    (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer ne))
    (hb : 0 ≤ bx ∧ bx * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne < 2^31) :
    ∃ g1, (stmtsFx c ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g1 ∧
      Expr.eval g1 (sc `expert_begin_idx) = .ok (.integer (bx * 4)) ∧
      Expr.eval g1 (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)) ∧
      SyncCut.threadsOf g1.names = .ok 256 ∧ SyncCut.phaseOf g1.names = SyncCut.phaseOf f.names ∧
      (∀ n, n ∉ k22Head8Names → g1.names.lookup n = f.names.lookup n) ∧
      g1.fixed = `expert_end_idx :: `expert_begin_idx :: expShAlloc.name :: f.fixed ∧
      g1.names.lookup `tx = some (.integer tx) ∧
      g1.names.lookup `tokens_per_expert_per_thread =
        some (.region (k22View c.storage c.cta c.tid expShAlloc [256, 4])) ∧
      g1.names.lookup `expert_begin_idx = some (.region (k22Var c `expert_begin_idx)) ∧
      g1.names.lookup `expert_end_idx = some (.region (k22Var c `expert_end_idx)) ∧
      (∀ e < 4, g1.memory.cell
        { (k22View c.storage c.cta c.tid expShAlloc [256, 4]).base with
          offset := (k22View c.storage c.cta c.tid expShAlloc [256, 4]).base.offset + tx * 4 + e } =
        .of .int 0) ∧
      ∀ p, p.space ≠ .shared c.cta → p.space ≠ .local c.cta (c.tid.getD 0) →
        g1.memory.cell p = f.memory.cell p := by
  let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  obtain ⟨g3, h3, hn3, -, hfx3, hm3⟩ := genK22_lowHead3_frame cfg clearCfg htx c lib hctx hk f hf
  have hl3 : g3.names.lookup expShAlloc.name =
      some (.region (k22View c.storage c.cta c.tid expShAlloc [256, 4])) := by
    rw [hn3]; simp [List.lookup]
  obtain ⟨g4, e89, hn4, -⟩ := genK22_sharedClear_run c hag htx expShAlloc [256, 4] g3 hl3 rfl
  have hg4 := (genK22_sharedClear_ok c hag htx expShAlloc [256, 4] g3 hl3 rfl).symm.trans e89
  injection hg4 with hg4
  subst hg4
  obtain ⟨g5, e90a, hn5, hm5, -⟩ := stmtFx_var_ok c lib htid `expert_begin_idx (by rw [hctx]; rfl) _
  have hfx5 := stmtFx_var_fixed c lib htid `expert_begin_idx (by rw [hctx]; rfl) e90a
  have hbx5 : g5.names.lookup `bx = some (.integer bx) := by
    rw [hn5, hn4, hn3]; simp (disch := decide) only [lookup_cons_ne]; exact hbx
  have heps5 : g5.names.lookup `experts_per_sm = some (.integer 4) := by
    rw [hn5, hn4, hn3]; simp (disch := decide) only [lookup_cons_ne]; exact heps
  have hv5 := eval_mul_int (eval_ident hbx5) (eval_ident heps5) (by omega)
  have hl5 : g5.names.lookup `expert_begin_idx = some (.region (k22Var c `expert_begin_idx)) := by
    rw [hn5]; simp [List.lookup]
  obtain ⟨g6, e90s⟩ := step_sc_store_ok hl5 rfl rfl rfl hv5
  obtain ⟨hn6, hb6⟩ := eval_sc_store hl5 rfl rfl rfl hv5 (by omega) e90s
  have e90 : (stmtFx c dl91 lib).run g5 = .ok g6 := by simp only [dl91, stmtFx, stepFx]; exact e90s
  obtain ⟨g7, e93a, hn7, hm7, hf7⟩ := stmtFx_var_ok c lib htid `expert_end_idx (by rw [hctx]; rfl) g6
  have hfx7 := stmtFx_var_fixed c lib htid `expert_end_idx (by rw [hctx]; rfl) e93a
  have hb7 : Expr.eval g7 (sc `expert_begin_idx) = .ok (.integer (bx * 4)) := by
    rw [eval_sc_congr (f := g6) (by rw [hn7]; simp (disch := decide) only [lookup_cons_ne]) hm7 hf7]
    exact hb6
  have heps7 : g7.names.lookup `experts_per_sm = some (.integer 4) := by
    rw [hn7, hn6, hn5, hn4, hn3]; simp (disch := decide) only [lookup_cons_ne]; exact heps
  have hne7 : g7.names.lookup `num_experts = some (.integer ne) := by
    rw [hn7, hn6, hn5, hn4, hn3]; simp (disch := decide) only [lookup_cons_ne]; exact hne
  have hv7 := eval_min_int (eval_add_int hb7 (eval_ident heps7) (by omega)) (eval_ident hne7)
    (by omega) hner
  have hl7 : g7.names.lookup `expert_end_idx = some (.region (k22Var c `expert_end_idx)) := by
    rw [hn7]; simp [List.lookup]
  obtain ⟨g8, e93s⟩ := step_sc_store_ok hl7 rfl rfl rfl hv7
  obtain ⟨hn8, he8⟩ := eval_sc_store hl7 rfl rfl rfl hv7
    ⟨by omega, lt_of_le_of_lt (min_le_right _ _) hner.2⟩ e93s
  have e93 : (stmtFx c dl93 lib).run g7 = .ok g8 := by simp only [dl93, stmtFx, stepFx]; exact e93s
  have hl7b : g7.names.lookup `expert_begin_idx = some (.region (k22Var c `expert_begin_idx)) := by
    rw [hn7, hn6]; simp (disch := decide) only [lookup_cons_ne]; exact hl5
  -- the two scalar stores write only their local cells
  have hmem : ∀ p, p.space ≠ .local c.cta (c.tid.getD 0) → g8.memory.cell p = ((Ops.threadClearContract c.agent
      (k22View c.storage c.cta c.tid expShAlloc [256, 4]) 0 256 4).effect g3.memory).cell p := by
    intro p hp
    rw [step_store_frame hl7 e93s p (fun h => hp h.1), hm7,
      step_store_frame hl5 e90s p (fun h => hp h.1), hm5]
  have hclr := genK22_expClear_cells c hag htx g3.memory
  refine ⟨g8, ?_, ?_, he8, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [k22LowBody_take8_split, stmtsFx_append_run, h3]
    show (stmtsFx c [dl89, dl90a, dl91, dl93a, dl93] lib).run g3 = _
    rw [stmtsFx_cons_ok c lib (s := dl89) e89, stmtsFx_cons_ok c lib (s := dl90a) e90a,
      stmtsFx_cons_ok c lib e90, stmtsFx_cons_ok c lib (s := dl93a) e93a, stmtsFx_cons_ok c lib e93]
    rfl
  · have hW : ∀ p ∈ regionSet (k22Var c `expert_begin_idx),
        p ∉ regionSet (k22Var c `expert_end_idx) := by
      intro p hp hp'
      apply hst
      have := hp.2.symm.trans hp'.2
      simpa [k22Var] using this
    rw [eval_sc_stable hl7b hW (by rw [hn8]) (step_fields e93s).2 (step_store_frame hl7 e93s)]
    exact hb7
  · rw [hn8, hn7, hn6, hn5, hn4, hn3]
    simp (disch := decide) only [SyncCut.threadsOf, lookup_cons_ne]
    simp [List.lookup]
  · rw [hn8, hn7, hn6, hn5, hn4, hn3]
    simp (disch := decide) only [SyncCut.phaseOf, lookup_cons_ne]
  · intro n hn
    simp only [k22Head8Names, List.mem_cons, List.not_mem_nil, or_false, not_or] at hn
    rw [hn8, hn7, hn6, hn5, hn4, hn3]
    simp only [expShAlloc, lookup_cons_ne (beq_false_of_ne hn.1), lookup_cons_ne (beq_false_of_ne hn.2.1),
      lookup_cons_ne (beq_false_of_ne hn.2.2.1), lookup_cons_ne (beq_false_of_ne hn.2.2.2.1),
      lookup_cons_ne (beq_false_of_ne hn.2.2.2.2)]
  · rw [(step_fields e93s).1, hfx7, (step_fields e90s).1, hfx5]
    exact congrArg _ (congrArg _ hfx3)
  · rw [hn8, hn7, hn6, hn5, hn4, hn3]
    simp (disch := decide) only [lookup_cons_ne]
    simp [List.lookup]
  · rw [hn8, hn7, hn6, hn5, hn4, hn3]
    simp (disch := decide) only [lookup_cons_ne]
    simp [List.lookup, expShAlloc]
  · rw [hn8]; exact hl7b
  · rw [hn8]; exact hl7
  · intro e he
    rw [hmem _ (fun h => by cases h)]
    exact hclr.1 e he
  · intro p hsh hloc
    rw [hmem p hloc, ← hm3]
    exact hclr.2 p hsh

/-! ### The two facts #2915's `K22PhaseProgram` discharge needs (review 8060812021) -/
def isBlockBarrier : Statement → Bool
  | .invoke `T.sync_threads [] => Bool.true
  | _ => Bool.false

/-- **No other barrier (for #2915's `K22PhaseProgram`).** Every site of the barrier-inserted body is
the block barrier `T.sync_threads()`: K22 has no named barrier, no other sync call and no signal
or atomic site, so only the F5 cut of `T.sync_threads()` issues events on the block-barrier phase
object. Syntactic, by kernel `decide` in all eight configurations. -/
theorem genBodyC_sites_blockBarrier (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    Macro.anyNestedList (fun s => Cursor.site [] s && !isBlockBarrier s) (genBodyC cfg clearCfg) =
      Bool.false := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

/-- The same for the start cursor's lowered body. -/
theorem k22LowBody_sites_blockBarrier (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    Macro.anyNestedList (fun s => Cursor.site [] s && !isBlockBarrier s) (k22LowBody cfg clearCfg tx) =
      Bool.false := by
  have h := genBodyC_sites_blockBarrier cfg clearCfg
  rw [genBodyC_cons] at h
  exact h

/-- **The roster (for #2915).** A thread of a `[256, 1, 1]` block at coordinate `[t, 0, 0]` is the
agent `.thread c (t / 32) t`. -/
theorem k22_threadAgent (a : ScaleArgs) {t : Nat} (hth : a.threads = [256, 1, 1])
    (hc : a.threadCoord = [t, 0, 0]) : a.threadAgent = .thread a.cta (t / 32) t := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, hth, hc]
  rfl

/-- Each such thread is a member of the 256 agents `.thread c (u / 32) u`, `u < 256`. -/
theorem k22_threadAgent_mem (a : ScaleArgs) {t : Nat} (hth : a.threads = [256, 1, 1])
    (hc : a.threadCoord = [t, 0, 0]) (ht : t < 256) :
    a.threadAgent ∈ (List.range 256).map fun u => Agent.thread a.cta (u / 32) u := by
  rw [k22_threadAgent a hth hc]
  exact List.mem_map.2 ⟨t, List.mem_range.2 ht, rfl⟩

/-- The 256 agents are distinct. -/
theorem k22_genMembers_nodup (c : Cta) :
    ((List.range 256).map fun u => Agent.thread c (u / 32) u).Nodup :=
  List.Nodup.map (fun u v h => by injection h) List.nodup_range

/-- **The `DL:95` guard after the head run**: true exactly for an expert CTA (`4·bx < num_experts`). -/
theorem genK22_lowHead8_guard (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {tx g : Nat}
    (htx : tx < 256) (c : Worker) (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts)
    (hag : c.agent = .thread c.cta g tx) (htid : c.tid.isSome = Bool.true)
    (hst : c.storage `expert_begin_idx ≠ c.storage `expert_end_idx)
    (f : Expr.Frame) (hf : K22StartFrame f) {bx ne : Int}
    (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer ne))
    (hb : 0 ≤ bx ∧ bx * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne < 2^31) :
    ∃ g1, (stmtsFx c ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g1 ∧
      Expr.eval g1 expertGuard = .ok (.boolean (decide (bx * 4 < ne))) := by
  obtain ⟨g1, hrun, hb1, he1, -, -⟩ := genK22_lowHead8_ok cfg clearCfg htx c hctx hk hag htid hst f hf
    hbx heps hne hb hner
  refine ⟨g1, hrun, ?_⟩
  rw [eval_expertGuard hb1 he1]
  congr 3
  apply propext
  omega

/-- UNSIGNED candidate premise. Each launch thread's factory captures (`ScaleArgs.consts`, read by
the allocations since #2922) are the captures of the generated program for the factory arguments
`args`. -/
def LoweredConsts (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (args : Bindings) : Prop :=
  ∀ a sa, threads a = some sa → Exec.captures (genProgram cfg) args = .ok sa.consts

/-- Round 16: restated on `k22LowBody`; the head run `h1` is `genK22_lowHead8_ok`'s. **`CurSim` at the clear barrier (plan §6 step 4).** Under `RankClearBarrier`, with both DL-85
barriers, for the generated thread `.thread c g t` of a rank CTA starting at its start cursor's lowered body (`p.todo =
k22LowBody cfg clearCfg tx`, `genLaunchC_start_lowered`) at block-barrier phase 0: if its frame runs the head as `genK22C_clearBarrier_walk`
states, its next step is the arrival of the clear barrier `SyncCut.half c 256 0`, which
`CurSim.atClearBarrier` relates to the hand thread still at `k22StartPC` (one clear barrier,
`off = 1`). The barrier round then resumes at the `DL:118` arm after the clear barrier
(`rankSeg`, the DL-85 rank barrier, ...) at phase 2, with the same signals and no pending word or
terminal: the cursor premises of `genK22C_rankBarrier_next`.

**Vacuous on the front end without #2928** (round 18 label): there `Expr.eval` has no `T.ceildiv`
arm, so the head `DL:111–116` refuses at `DL:112` and `h2` cannot hold (round 17's
`genK22_rankHead_refused`). With #2928 stacked, `genK22C_clearBarrier_curSim_head` (§29) discharges
`h1`–`h3`, `hg1`, `hg2`, `hn` and `hk`, so the theorem is not vacuous on this tree. -/
theorem genK22C_clearBarrier_curSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (bx tx : Nat) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {c : Cta} {g t : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t) (σ : DistState)
    {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx ctx (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (h3 : (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g2 = .ok g3)
    (hn : SyncCut.threadsOf g3.names = .ok 256) (hk : SyncCut.phaseOf g3.names = .ok 0)
    (body : List Statement) (j : Nat) :
    ∃ k1, (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half c 256 0, .noValue⟩ [] k1 ∧
      CurSim L bx tx body c j 1 (some (.waiting ⟨ctx.agent, SyncCut.half c 256 0, .noValue⟩ [] k1))
        (some (.ready (k22StartPC L bx tx))) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, SyncCut.half c 256 1, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
            p2.todo = (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16 ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 2 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  obtain ⟨-, -, -, -, -, -, -, -, -, hsite⟩ := genK22C_body_split cfg clearCfg h he hr
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  let rest := (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16
  have hres : (Nested.resume p (barrier :: rest)).rest = Cursor.syncThreads :: rest := by
    show (barrier :: rest).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hk0 : SyncCut.phaseOf g3.names = .ok (2 * 0) := hk
  obtain ⟨k1, hk1, hround⟩ := Cursor.syncThreads_round (p := Nested.resume p (barrier :: rest))
    (layout := layout) hag (by simp [Nested.resume, hterm]) hres hn hk0
  refine ⟨k1, ?_, .atClearBarrier _ k1 0 (by omega) rfl, fun vs => ?_⟩
  · have hw : Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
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
    have hchk : Nested.check ctx layout p (barrier :: rest) g3 = .ok () := by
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
    show ((Cursor.cutAfter ctx (Nested.resume p (barrier :: rest)) layout g3).toOption.getD .finish) = _
    rw [hk1]
    rfl
  · obtain ⟨p1, hp1, hc1, ha1, hr1⟩ := hround vs
    refine ⟨p1, hp1, hc1, ha1, fun σ' => ?_⟩
    obtain ⟨k2, hk2, hr2⟩ := hr1 σ'
    refine ⟨k2, hk2, fun ws => ?_⟩
    obtain ⟨p2, hp2, ht2, hs2, -, -, hpe2, hte2, hph2, hth2⟩ := hr2 ws
    exact ⟨p2, hp2, ht2, hs2.trans hsig, hpe2, hte2, hph2, hth2⟩

/-- Round 16: restated on `k22LowBody`; the head run `h1` is `genK22_lowHead8_ok`'s. **`CurSim` at the DL-85 expert barrier (plan §6 step 4).** Under `RankClearBarrier`, with both
DL-85 barriers, for the generated thread `.thread (layoutCta rank bx) g tx` of an expert CTA
starting at its start cursor's lowered body (`p.todo = k22LowBody cfg clearCfg tx`) at
block-barrier phase 0: if its frame runs the head and the expert segment
as `genK22C_expertBarrier_walk` states, its next step is the arrival `SyncCut.half c 256 0`, which
`CurSim.atBarrier` relates to the hand arrival on phase 0 (`k22Next_expBarArrive`, no clear
barrier before, `off = 0`). The round then resumes at the reader branch after the barrier at
phase 2, with the same signals and no pending word or terminal. -/
theorem genK22C_expertBarrier_curSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx tx g : Nat)
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hag : ctx.agent = .thread (Layout.layoutCta rank bx) g tx)
    (σ : DistState) {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hn : SyncCut.threadsOf g2.names = .ok 256) (hk : SyncCut.phaseOf g2.names = .ok 0)
    (body : List Statement) :
    ∃ k1, (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 ∧
      CurSim L bx tx body (Layout.layoutCta rank bx) 0 0
        (some (.waiting ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1))
        (some (.waiting ⟨Layout.layoutThread rank bx tx,
          .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
          (fun _ => .expBarWait))) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 1, .noValue⟩ []
              k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
            p2.todo = (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9 ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 2 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  obtain ⟨-, -, -, -, -, -, hsite⟩ := genK22C_expertArm_split cfg clearCfg h he hr
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  let rest := (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9
  have hres : (Nested.resume p (barrier :: rest)).rest = Cursor.syncThreads :: rest := by
    show (barrier :: rest).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hk0 : SyncCut.phaseOf g2.names = .ok (2 * 0) := hk
  obtain ⟨k1, hk1, hround⟩ := Cursor.syncThreads_round (p := Nested.resume p (barrier :: rest))
    (layout := layout) hag (by simp [Nested.resume, hterm]) hres hn hk0
  refine ⟨k1, ?_, .atBarrier _ _ k1 _ (by rw [hag]; rfl) ⟨0, rfl, rfl, rfl⟩, fun vs => ?_⟩
  · have hw : Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
        .seq (LocalWord.writeback ctx p.pending)
          (Nested.walkL ctx p.signals (Nested.check ctx layout p) p.todo []
            (.leaf (Nested.check ctx layout p []) [])
            (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) := by
      unfold Nested.walk
      rw [if_pos hnest]
    have hwalk := genK22C_expertBarrier_walk cfg clearCfg h he hr ctx (Nested.check ctx layout p)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)
      (.leaf (Nested.check ctx layout p []) []) _ _ (k22LowBody_split cfg clearCfg tx)
      (k22LowBody_head_free cfg clearCfg tx) h1 hg1 h2
    have hchk : Nested.check ctx layout p (barrier :: rest) g2 = .ok () := by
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
    show ((Cursor.cutAfter ctx (Nested.resume p (barrier :: rest)) layout g2).toOption.getD .finish) = _
    rw [hk1]
    rfl
  · obtain ⟨p1, hp1, hc1, ha1, hr1⟩ := hround vs
    refine ⟨p1, hp1, hc1, ha1, fun σ' => ?_⟩
    obtain ⟨k2, hk2, hr2⟩ := hr1 σ'
    refine ⟨k2, hk2, fun ws => ?_⟩
    obtain ⟨p2, hp2, ht2, hs2, -, -, hpe2, hte2, hph2, hth2⟩ := hr2 ws
    exact ⟨p2, hp2, ht2, hs2.trans hsig, hpe2, hte2, hph2, hth2⟩


/-! ### Round 17 (§28): frame vs captures, the rank head's refusal, the expert head, `K22Consts` -/

/-- Concrete factory arguments for the `#guard`s below. -/
def k22BindArgs : Bindings := [(`num_topk, .integer 8), (`num_experts, .integer 64), (`num_ranks, .integer 8)]
/- Frame vs captures (round 17): the unbound launch body reads `experts_per_sm` at `DL:91` as an
identifier, which the start frame must bind; `Program.bind` substitutes the prelude bindings (the
same `σ` that `Exec.captures` filters), so the bound body reads `bx * 4`. The `DL:112` call stays a
call after binding. -/
#guard (genCode {})[4]? == some (.assign (.index `expert_begin_idx [.atIndex (.integer 0)])
    (.binary .mul (.ident `bx) (.ident `experts_per_sm)))
#guard [({} : K22BarrierCfg), { expertBarrier := Bool.false }, { rankBarrier := Bool.false },
    { expertBarrier := Bool.false, rankBarrier := Bool.false }].all fun cfg =>
  match (genProgram cfg).bind k22BindArgs >>= Program.threadBody with
  | .ok b => b.code[4]? == some (.assign (.index `expert_begin_idx [.atIndex (.integer 0)])
        (.binary .mul (.ident `bx) (.integer 4))) &&
      b.code[9]? == some (.assign (.index `sm_begin [.atIndex (.integer 0)])
        (.call `T.ceildiv [.pos (.integer 64), .pos (.integer 4)]))
  | .error _ => Bool.false
#guard (genCode {})[9]? == some (.assign (.index `sm_begin [.atIndex (.integer 0)])
    (.call `T.ceildiv [.pos (.ident `num_experts), .pos (.ident `experts_per_sm)]))

open private tirCeilDiv divOperands signed int32 intOf integer from VeriTile.TileLang.DSL.Expr in
/-- Round 18 (replaces round 17's `eval_ceildiv_refused`, false since #2928 stacked).
**`T.ceildiv` on two `int32` values** (`DL:112`, #2928): for a positive divisor and guarded
intermediates it is `floordiv(a + b - 1, b)`, the pin's value, here the Euclidean `/`. -/
theorem eval_ceildiv_int {f : Expr.Frame} {x y : Value} {a b : Int}
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (hb : 0 < b) (ha : -2^31 ≤ a ∧ a + b < 2^31) :
    Expr.eval f (.call `T.ceildiv [.pos x, .pos y]) = .ok (.integer ((a + b - 1) / b)) := by
  simp only [Expr.eval, hx, hy, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.tirCeilDiv
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.divOperands
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.intOf
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.signed
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.int32
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
  have hb0 : (b == 0) = Bool.false := by simp; omega
  have hm1 : (a + b - 1) / b * b ≤ a + b - 1 := Int.ediv_mul_le _ (by omega)
  have hm2 : a + b - 1 < (a + b - 1) / b * b + b := by
    have := Int.emod_lt_of_pos (a + b - 1) hb
    have := Int.mul_ediv_add_emod (a + b - 1) b
    nlinarith
  have hq1 : -2^31 ≤ (a + b - 1) / b ∧ (a + b - 1) / b < 2^31 := by
    constructor <;> by_contra hc <;> nlinarith
  simp only [hb0, Bool.false_eq_true, if_false, Bool.or_self, pure, Except.pure, bind, Except.bind]
  have c1 : -2147483648 ≤ a + b ∧ a + b < 2147483648 := by omega
  have c2 : -2147483648 < a + b ∧ a + b ≤ 2147483648 := by omega
  have c3 : -2147483648 ≤ (a + b - 1) / b ∧ (a + b - 1) / b < 2147483648 := by omega
  simp only [Int.fdiv_eq_ediv_of_nonneg _ hb.le]
  rw [if_pos (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]; dsimp only
  rw [if_pos (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]; dsimp only
  rw [if_pos (by simp only [Bool.and_eq_true, decide_eq_true_eq]; omega)]

/-- **The distinct-storage premise is an artifact of an arbitrary worker.** A launch thread's
worker `ScaleArgs.worker` keeps `Exec.Context`'s default storage map `Name.toString`, which
separates the two scalars of `DL:90–93`; so `genK22_lowHead8_ok`'s `hst` holds for every
generated thread. -/
theorem k22Worker_storage_ne (a : ScaleArgs) :
    a.worker.storage `expert_begin_idx ≠ a.worker.storage `expert_end_idx := by
  show (`expert_begin_idx : Name).toString ≠ (`expert_end_idx : Name).toString
  exact DSL.atomicName_toString_ne

/-- **What binds a name of the start frame** (round 17, frame vs captures). With the grid binder
`bx`, every other name of `ScaleArgs.toExecFrame` is `ScaleArgs.tensors`' binding. So the frame
premises `heps` and `hne` of `genK22_lowHead8_ok` are premises on the environment's
`ScaleArgs.tensors`: nothing in the generated launch binds the factory captures there. -/
theorem k22Frame_lookup {a : ScaleArgs} {s : DistState} {fl : Option Expr.Floats} {f : Expr.Frame}
    (h : a.toExecFrame s fl = .ok f) (hb : a.binders = [`bx]) {n : Name} (hn : n ≠ `bx) :
    f.names.lookup n = a.tensors.lookup n := by
  obtain ⟨hv, hnr, -, -, -⟩ := ScaleArgs.toExecFrame_spec h
  have hvB : a.valid = Bool.true := (ScaleArgs.valid_iff a).2 hv
  have hnB : (a.numRanks == s.numRanks) = Bool.true := beq_iff_eq.2 hnr
  unfold ScaleArgs.toExecFrame at h
  simp only [hvB, bne, hnB, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at h
  subst h
  rw [hb]
  cases a.cta.pid with
  | nil => rfl
  | cons p ps =>
    simp [List.lookup]
    rw [beq_false_of_ne hn]

/-- A run of loop iterations keeps the frame's names (only memory escapes an iteration). -/
theorem fxIterScope_names (body : Fx) : ∀ (plan : List (List (Name × Expr.Scalar))) (f g : Expr.Frame),
    (Fx.iter (fun b => Fx.scope b body) plan).run f = .ok g → g.names = f.names
  | [], f, g, h => by simp only [Fx.iter, Fx.ok] at h; cases h; rfl
  | x :: xs, f, g, h => by
    simp only [Fx.iter, Fx.seq, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i f' hf'
      rw [fxIterScope_names body xs f' g h]
      simp only [Fx.scope, iteration, bind, Except.bind, pure, Except.pure] at hf'
      split at hf' <;> cases hf'
      rfl

/-- A serial loop keeps the frame's names. -/
theorem stmtFx_loop_names (c : Worker) (lib : Ops.Library) {bs : List Name} {it : Name}
    {args : List Argument} {code : List Statement} {f g : Expr.Frame}
    (h : (stmtFx c (.loop bs it args code) lib).run f = .ok g) : g.names = f.names := by
  simp only [stmtFx] at h
  split at h
  · simp only [Fx.cond, bind, Except.bind] at h
    split at h
    · cases h
    · exact fxIterScope_names _ _ f g h
  · simp [Fx.fail] at h

/-- The `DL:95` arm's first statement is the `DL:96` loop. -/
theorem dl95C_take1_loop (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    ∃ bs it args code, (armOf (dl95C cfg clearCfg)).take 1 = [.loop bs it args code] := by
  obtain ⟨e, r⟩ := cfg
  unfold dl95C genBodyC
  split <;> cases e <;> cases r <;> exact ⟨_, _, _, _, rfl⟩

/-- The head `DL:111–116` holds the store `sm_begin[0] = T.ceildiv(..)` (`DL:112`) second. -/
theorem genK22_rankHead_split (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    ∃ a args rest, ((genBodyC cfg clearCfg).drop 9).take 6 =
      a :: .assign (.index `sm_begin [.atIndex (.integer 0)]) (.call `T.ceildiv args) :: rest := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> exact ⟨_, _, _, rfl⟩

/-! ### Round 18 (§29): the rank head runs with #2928 stacked, `K22FrameCaptures`

Round 17's `genK22_rankHead_refused` (the head refuses at `DL:112`) is false once #2928 adds the
`T.ceildiv` arm, and is replaced by the run below: the head `DL:111–116` runs, the `DL:118` guard
holds for a rank CTA and the arm's first two statements `DL:119–120` run. -/

/-- `DL:111`, `sm_begin = T.alloc_var("int32")`. -/
def dl111 : Statement := .assign (.variable `sm_begin) (.call `T.alloc_var [.pos (.string "int32")])
/-- `DL:112`, `sm_begin = T.ceildiv(num_experts, experts_per_sm)` (lowered store). -/
def dl112 : Statement := .assign (.index `sm_begin [.atIndex (.integer 0)])
  (.call `T.ceildiv [.pos (.ident `num_experts), .pos (.ident `experts_per_sm)])
/-- `DL:113`, `rank_begin_idx = T.alloc_var("int32")`. -/
def dl113 : Statement :=
  .assign (.variable `rank_begin_idx) (.call `T.alloc_var [.pos (.string "int32")])
/-- `DL:114`, `rank_begin_idx = (bx - sm_begin) * ranks_per_sm` (lowered store). -/
def dl114 : Statement := .assign (.index `rank_begin_idx [.atIndex (.integer 0)])
  (.binary .mul (.binary .sub (.ident `bx) (sc `sm_begin)) (.ident `ranks_per_sm))
/-- `DL:115`, `rank_end_idx = T.alloc_var("int32")`. -/
def dl115 : Statement :=
  .assign (.variable `rank_end_idx) (.call `T.alloc_var [.pos (.string "int32")])
/-- `DL:116`, `rank_end_idx = T.min(rank_begin_idx + ranks_per_sm, num_ranks)` (lowered store). -/
def dl116 : Statement := .assign (.index `rank_end_idx [.atIndex (.integer 0)])
  (.call `T.min [.pos (.binary .add (sc `rank_begin_idx) (.ident `ranks_per_sm)), .pos (.ident `num_ranks)])

/-- The head `DL:111–116` of the generated body. -/
theorem k22RankHead_eq (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    ((genBodyC cfg clearCfg).drop 9).take 6 = [dl111, dl112, dl113, dl114, dl115, dl116] := by
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> rfl

/-- `DL:119`, `tokens_per_rank_per_thread = T.alloc_shared([threads, ranks_per_sm], "int32")`. -/
def dl119 : Statement := .assign (.variable `tokens_per_rank_per_thread)
  (.call `T.alloc_shared [.pos (.list [.ident `threads, .ident `ranks_per_sm]), .pos (.string "int32")])

/-- The `DL:118` arm starts with `DL:119–120`. -/
theorem k22RankArm_take2 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) : (armOf (dl118C cfg clearCfg)).take 2 = [dl119, dl120Stmt] := by
  have hc := h.inserted
  simp only [genBodyC, dl118C, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> rfl

/-- The three scalars the rank head declares. -/
def k22RankHeadNames : List Name := [`sm_begin, `rank_begin_idx, `rank_end_idx]

/-- **The rank head `DL:111–116` runs** (round 18, with #2928 stacked). From every frame binding
`bx`, `experts_per_sm = 4`, `num_experts`, `ranks_per_sm = 8` and `num_ranks`, with the `int32`
guards of every intermediate and distinct storage for the two rank scalars: afterwards
`rank_begin_idx[0] = (bx - ceildiv(num_experts, 4))·8` and `rank_end_idx[0] = min(rank_begin + 8,
num_ranks)`, and every other name keeps its binding. `ceildiv(ne, 4)` is `(ne + 3) / 4`. -/
theorem genK22_rankHead6_ok (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs)
    (htid : c.tid.isSome = Bool.true)
    (hst : c.storage `rank_begin_idx ≠ c.storage `rank_end_idx) (f : Expr.Frame) {bx ne nr : Int}
    (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer ne))
    (hrps : f.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : f.names.lookup `num_ranks = some (.integer nr))
    (hner : -2^31 ≤ ne ∧ ne + 4 < 2^31) (hnrr : -2^31 ≤ nr ∧ nr < 2^31)
    (hrb : -2^31 ≤ (bx - (ne + 3) / 4) * 8 ∧ (bx - (ne + 3) / 4) * 8 + 8 < 2^31) :
    ∃ g, (stmtsFx c [dl111, dl112, dl113, dl114, dl115, dl116] lib).run f = .ok g ∧
      Expr.eval g (sc `rank_begin_idx) = .ok (.integer ((bx - (ne + 3) / 4) * 8)) ∧
      Expr.eval g (sc `rank_end_idx) = .ok (.integer (min ((bx - (ne + 3) / 4) * 8 + 8) nr)) ∧
      ∀ n, n ∉ k22RankHeadNames → g.names.lookup n = f.names.lookup n := by
  obtain ⟨g1, e1, hn1, hm1, hf1⟩ := stmtFx_var_ok c lib htid `sm_begin (by rw [hctx]; rfl) f
  have hne1 : g1.names.lookup `num_experts = some (.integer ne) := by
    rw [hn1]; simp (disch := decide) only [lookup_cons_ne]; exact hne
  have heps1 : g1.names.lookup `experts_per_sm = some (.integer 4) := by
    rw [hn1]; simp (disch := decide) only [lookup_cons_ne]; exact heps
  have hv1 := eval_ceildiv_int (eval_ident hne1) (eval_ident heps1) (by norm_num) ⟨hner.1, hner.2⟩
  rw [show ne + 4 - 1 = ne + 3 by omega] at hv1
  have hl1 : g1.names.lookup `sm_begin = some (.region (k22Var c `sm_begin)) := by
    rw [hn1]; simp [List.lookup]
  obtain ⟨g2, e2s⟩ := step_sc_store_ok hl1 rfl rfl rfl hv1
  obtain ⟨hn2, hs2⟩ := eval_sc_store hl1 rfl rfl rfl hv1 (by omega) e2s
  have e2 : (stmtFx c dl112 lib).run g1 = .ok g2 := by simp only [dl112, stmtFx, stepFx]; exact e2s
  obtain ⟨g3, e3, hn3, hm3, hf3⟩ := stmtFx_var_ok c lib htid `rank_begin_idx (by rw [hctx]; rfl) g2
  have hs3 : Expr.eval g3 (sc `sm_begin) = .ok (.integer ((ne + 3) / 4)) := by
    rw [eval_sc_congr (f := g2) (by rw [hn3]; simp (disch := decide) only [lookup_cons_ne]) hm3 hf3]
    exact hs2
  have hbx3 : g3.names.lookup `bx = some (.integer bx) := by
    rw [hn3, hn2, hn1]; simp (disch := decide) only [lookup_cons_ne]; exact hbx
  have hrps3 : g3.names.lookup `ranks_per_sm = some (.integer 8) := by
    rw [hn3, hn2, hn1]; simp (disch := decide) only [lookup_cons_ne]; exact hrps
  have hv3 := eval_mul_int (eval_sub_int (eval_ident hbx3) hs3 (by omega)) (eval_ident hrps3)
    (by omega)
  have hl3 : g3.names.lookup `rank_begin_idx = some (.region (k22Var c `rank_begin_idx)) := by
    rw [hn3]; simp [List.lookup]
  obtain ⟨g4, e4s⟩ := step_sc_store_ok hl3 rfl rfl rfl hv3
  obtain ⟨hn4, hb4⟩ := eval_sc_store hl3 rfl rfl rfl hv3 (by omega) e4s
  have e4 : (stmtFx c dl114 lib).run g3 = .ok g4 := by simp only [dl114, stmtFx, stepFx]; exact e4s
  obtain ⟨g5, e5, hn5, hm5, hf5⟩ := stmtFx_var_ok c lib htid `rank_end_idx (by rw [hctx]; rfl) g4
  have hb5 : Expr.eval g5 (sc `rank_begin_idx) = .ok (.integer ((bx - (ne + 3) / 4) * 8)) := by
    rw [eval_sc_congr (f := g4) (by rw [hn5]; simp (disch := decide) only [lookup_cons_ne]) hm5 hf5]
    exact hb4
  have hrps5 : g5.names.lookup `ranks_per_sm = some (.integer 8) := by
    rw [hn5, hn4, hn3, hn2, hn1]; simp (disch := decide) only [lookup_cons_ne]; exact hrps
  have hnr5 : g5.names.lookup `num_ranks = some (.integer nr) := by
    rw [hn5, hn4, hn3, hn2, hn1]; simp (disch := decide) only [lookup_cons_ne]; exact hnr
  have hv5 := eval_min_int (eval_add_int hb5 (eval_ident hrps5) (by omega)) (eval_ident hnr5)
    (by omega) hnrr
  have hl5 : g5.names.lookup `rank_end_idx = some (.region (k22Var c `rank_end_idx)) := by
    rw [hn5]; simp [List.lookup]
  obtain ⟨g6, e6s⟩ := step_sc_store_ok hl5 rfl rfl rfl hv5
  obtain ⟨hn6, he6⟩ := eval_sc_store hl5 rfl rfl rfl hv5
    ⟨by omega, lt_of_le_of_lt (min_le_right _ _) hnrr.2⟩ e6s
  have e6 : (stmtFx c dl116 lib).run g5 = .ok g6 := by simp only [dl116, stmtFx, stepFx]; exact e6s
  refine ⟨g6, ?_, ?_, he6, ?_⟩
  · rw [stmtsFx_cons_ok c lib (s := dl111) e1, stmtsFx_cons_ok c lib e2,
      stmtsFx_cons_ok c lib (s := dl113) e3, stmtsFx_cons_ok c lib e4,
      stmtsFx_cons_ok c lib (s := dl115) e5, stmtsFx_cons_ok c lib e6]
    rfl
  · have hW : ∀ p ∈ regionSet (k22Var c `rank_begin_idx),
        p ∉ regionSet (k22Var c `rank_end_idx) := by
      intro p hp hp'
      apply hst
      have := hp.2.symm.trans hp'.2
      simpa [k22Var] using this
    have hl5b : g5.names.lookup `rank_begin_idx = some (.region (k22Var c `rank_begin_idx)) := by
      rw [hn5, hn4]; simp (disch := decide) only [lookup_cons_ne]; exact hl3
    rw [eval_sc_stable hl5b hW (by rw [hn6]) (step_fields e6s).2 (step_store_frame hl5 e6s)]
    exact hb5
  · intro n hn
    simp only [k22RankHeadNames, List.mem_cons, List.not_mem_nil, or_false, not_or] at hn
    rw [hn6, hn5, hn4, hn3, hn2, hn1]
    simp only [lookup_cons_ne (beq_false_of_ne hn.1), lookup_cons_ne (beq_false_of_ne hn.2.1),
      lookup_cons_ne (beq_false_of_ne hn.2.2)]

/-- **`DL:119–120` run** (round 18): the rank buffer allocates `[256, 8]` from the captures and the
shared `T.clear` changes only memory. -/
theorem genK22_rankArm2_ok (c : Worker) {g t : Nat} (hag : c.agent = .thread c.cta g t)
    (ht : t < 256) (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) (f : Expr.Frame) :
    ∃ g', (stmtsFx c [dl119, dl120Stmt]
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g' ∧
      g'.names = (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) ::
        f.names := by
  have hfind : c.allocs.find? (·.name == `tokens_per_rank_per_thread) = some rankShAlloc := by
    rw [hctx]; rfl
  have e1 : (stmtFx c dl119 (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
      .ok { f with
        names := (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) ::
          f.names,
        fixed := rankShAlloc.name :: f.fixed } := by
    simp only [dl119, stmtFx, hfind, allocFx]
    exact allocate_rankSh_ok _ _ _ _ _ hk
  let f1 : Expr.Frame := { f with
    names := (rankShAlloc.name, .region (k22View c.storage c.cta c.tid rankShAlloc [256, 8])) :: f.names,
    fixed := rankShAlloc.name :: f.fixed }
  obtain ⟨g', e2, hn2, -⟩ := genK22_sharedClear_run c hag ht rankShAlloc [256, 8] f1
    (by simp [f1, List.lookup]) rfl
  refine ⟨g', ?_, hn2⟩
  rw [stmtsFx_cons_ok _ _ (s := dl119) e1, stmtsFx_cons_ok _ _ (s := dl120Stmt) e2]
  rfl

/-- A prelude statement `n = v` with `n` not among `S`. -/
def otherAssign (S : List Name) : Statement → Bool
  | .assign (.variable n) _ => !S.contains n
  | _ => Bool.false

open private reassigned from VeriTile.TileLang.DSL.Params in

/-- A prelude assignment to a name outside `S` leaves the bindings of `S`. -/
theorem preludeStatement_other {S : List Name} {σ σ' : Bindings} {s : Statement}
    {kept : List Statement} (hs : otherAssign S s = Bool.true)
    (h : Params.preludeStatement σ s = .ok (σ', kept)) : ∀ m ∈ S, σ'.lookup m = σ.lookup m := by
  match s, hs with
  | .assign (.variable n) v, hs =>
    intro m hm
    have hnm : m ≠ n := by rintro rfl; simp [otherAssign, hm] at hs
    simp only [Params.preludeStatement] at h
    split at h
    · simp [reassigned] at h
    · split at h
      · cases h; rfl
      · cases h; simp [List.lookup, beq_false_of_ne hnm]

open private reassigned from VeriTile.TileLang.DSL.Params in

/-- A prelude assignment of a literal binds it. -/
theorem preludeStatement_lit {σ σ' : Bindings} {n : Name} {k : Nat} {kept : List Statement}
    (h : Params.preludeStatement σ (.assign (.variable n) (.integer k)) = .ok (σ', kept)) :
    σ' = (n, .integer k) :: σ := by
  simp only [Params.preludeStatement] at h
  split at h
  · simp [reassigned] at h
  · simp [Params.creates, Params.value] at h
    exact h.1.symm

/-- A successful prelude run splits at its first statement. -/
theorem prelude_cons_ok {σ σ' : Bindings} {s : Statement} {b kept : List Statement}
    (h : Params.prelude σ (s :: b) = .ok (σ', kept)) :
    ∃ σ₁ k₁ k₂, Params.preludeStatement σ s = .ok (σ₁, k₁) ∧ Params.prelude σ₁ b = .ok (σ', k₂) := by
  simp only [Params.prelude] at h
  cases hx : Params.preludeStatement σ s with
  | error e => rw [hx] at h; cases h
  | ok x =>
    obtain ⟨σ₁, k₁⟩ := x
    rw [hx] at h
    cases hy : Params.prelude σ₁ b with
    | error e => simp [hy, bind, Except.bind] at h
    | ok y =>
      obtain ⟨σ₂, k₂⟩ := y
      simp [hy, bind, Except.bind, pure, Except.pure] at h
      obtain ⟨rfl, -⟩ := h
      exact ⟨σ₁, k₁, k₂, rfl, hy⟩

/-- Prelude assignments to names outside `S` leave the bindings of `S`. -/
theorem prelude_other {S : List Name} : ∀ {σ σ' : Bindings} {b kept : List Statement},
    b.all (otherAssign S) = Bool.true → Params.prelude σ b = .ok (σ', kept) →
      ∀ m ∈ S, σ'.lookup m = σ.lookup m
  | σ, σ', [], kept, _, h => by simp only [Params.prelude] at h; cases h; intro _ _; rfl
  | σ, σ', s :: b, kept, hb, h => by
    simp only [List.all_cons, Bool.and_eq_true] at hb
    obtain ⟨σ₁, k₁, k₂, hx, hy⟩ := prelude_cons_ok h
    intro m hm
    rw [prelude_other hb.2 hy m hm, preludeStatement_other hb.1 hx m hm]

/-- A name-preserving `filterMap` keeps a lookup it maps to `some`. -/
theorem lookup_filterMap {F : Name × Value → Option (Name × Expr.Scalar)} {m : Name}
    {k : Expr.Scalar} (hname : ∀ x p, F x = some p → p.1 = x.1) :
    ∀ {σ : Bindings} {v : Value}, σ.lookup m = some v → F (m, v) = some (m, k) →
      (σ.filterMap F).lookup m = some k
  | [], _, h, _ => by cases h
  | (n, w) :: σ, v, h, hk => by
    by_cases hnm : m = n
    · subst hnm
      simp only [List.lookup, beq_self_eq_true, Option.some.injEq] at h
      subst h
      simp [hk]
    · have h' : σ.lookup m = some v := by simpa [List.lookup, beq_false_of_ne hnm] using h
      rw [List.filterMap_cons]
      cases hF : F (n, w) with
      | none => exact lookup_filterMap hname h' hk
      | some p =>
        have hp := hname _ _ hF
        obtain ⟨p1, p2⟩ := p
        simp only at hp
        subst hp
        simp only [List.lookup, beq_false_of_ne hnm]
        exact lookup_filterMap hname h' hk

/-- The three closure constants of `DL:69–71`. -/
def k22ConstNames : List Name := [`threads, `experts_per_sm, `ranks_per_sm]

/-- The factory prelude of `genProgram cfg` starts with `DL:69–71` and assigns none of their
names again (`DL:72–74`). -/
theorem genProgram_factory (cfg : K22BarrierCfg) : ∃ f m prim ret,
    (genProgram cfg).definition = .factory f m prim ret ∧
    f.body = .assign (.variable `threads) (.integer 256) ::
      .assign (.variable `experts_per_sm) (.integer 4) ::
      .assign (.variable `ranks_per_sm) (.integer 8) :: f.body.drop 3 ∧
    (f.body.drop 3).all (otherAssign k22ConstNames) = Bool.true := by
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> exact ⟨_, _, _, _, rfl, rfl, by decide +kernel⟩

/-- **`K22Consts` from the captures** (round 17, step 3). For every factory argument list `args`,
successful captures of `genProgram cfg` bind `threads = 256`, `experts_per_sm = 4` and
`ranks_per_sm = 8`: `DL:69–71` bind the literals, and `DL:72–74` assign other names. Since the
#2922 re-review `captures` runs `Program.bind` first; a successful run passes it. -/
theorem k22Consts_of_captures (cfg : K22BarrierCfg) (args : Bindings)
    {cs : List (Name × Expr.Scalar)} (h : Exec.captures (genProgram cfg) args = .ok cs) :
    K22Consts cs := by
  obtain ⟨f, m, prim, ret, hdef, hbody, hrest⟩ := genProgram_factory cfg
  unfold Exec.captures at h
  -- #2922 re-review: `captures` runs `Program.bind` first; its result is discarded.
  cases hbind : (genProgram cfg).bind args with
  | error e => simp [hbind, bind, Except.bind] at h
  | ok _ =>
  simp only [hbind, hdef, bind, Except.bind] at h
  cases ho : Params.outer args f.params with
  | error e => simp [ho] at h
  | ok σ₀ =>
    cases hp : Params.prelude σ₀ f.body with
    | error e => simp [ho, hp] at h
    | ok y =>
      obtain ⟨σ, kept⟩ := y
      simp [ho, hp, pure, Except.pure] at h
      subst h
      rw [hbody] at hp
      obtain ⟨σ₁, k₁, k₁', e1, hp⟩ := prelude_cons_ok hp
      obtain rfl := preludeStatement_lit e1
      obtain ⟨σ₂, k₂, k₂', e2, hp⟩ := prelude_cons_ok hp
      obtain rfl := preludeStatement_lit e2
      obtain ⟨σ₃, k₃, k₃', e3, hp⟩ := prelude_cons_ok hp
      obtain rfl := preludeStatement_lit e3
      have hσ := prelude_other hrest hp
      have hname : ∀ (x : Name × Value) p, (match x with
          | (n, v) => match Params.evalStatic v with
            | .ok (.int c) => some (n, Expr.Scalar.integer c)
            | _ => none) = some p → p.1 = x.1 := by
        intro ⟨n, v⟩ p hF
        dsimp only at hF
        split at hF
        · cases hF; rfl
        · cases hF
      refine ⟨lookup_filterMap hname (v := .integer 256) ?_ rfl,
        lookup_filterMap hname (v := .integer 4) ?_ rfl, lookup_filterMap hname (v := .integer 8) ?_ rfl⟩
      · rw [hσ _ (by simp [k22ConstNames])]
        have e1 : (`threads == `ranks_per_sm) = Bool.false := by decide
        have e2 : (`threads == `experts_per_sm) = Bool.false := by decide
        simp [List.lookup, e1, e2]
      · rw [hσ _ (by simp [k22ConstNames])]
        have e1 : (`experts_per_sm == `ranks_per_sm) = Bool.false := by decide
        simp [List.lookup, e1]
      · rw [hσ _ (by simp [k22ConstNames])]; simp [List.lookup]

/-- So `LoweredConsts` gives every launch thread `K22Consts` (no longer a separate premise). -/
theorem K22Consts_of_lowered {threads : Agent → Option ScaleArgs} {cfg : K22BarrierCfg}
    {args : Bindings} (h : LoweredConsts threads cfg args) {a : Agent} {sa : ScaleArgs}
    (ha : threads a = some sa) : K22Consts sa.consts :=
  k22Consts_of_captures cfg args (h a sa ha)


/-! ### Round 18 (§29, continued): the rank `CurSim` with its head run discharged, `K22FrameCaptures` -/

/-- **The clear-barrier `CurSim` with its head run discharged** (round 18, #2928 stacked). For a
thread of a rank CTA (`0 ≤ rank_begin < num_ranks`, where `rank_begin = (bx -
ceildiv(num_experts, 4))·8`) starting at its lowered body from a `K22StartFrame` that binds `bx`,
the two expert names and the two rank names, with no barrier phase bound: `h1` (`DL:78–93`,
`genK22_lowHead8_ok`), `hg1` (the `DL:95` guard is false), `h2` (`DL:111–116`,
`genK22_rankHead6_ok`), `hg2` (the `DL:118` guard holds), `h3` (`DL:119–120`, `genK22_rankArm2_ok`),
`hn` and `hk` of `genK22C_clearBarrier_curSim` are all discharged, so its conclusion holds
outright. -/
theorem genK22C_clearBarrier_curSim_head (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (bx tx g : Nat) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hag : ctx.agent = .thread ctx.cta g tx) (σ : DistState)
    (htx : tx < 256) (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts)
    (htid : ctx.tid.isSome = Bool.true)
    (hst : ctx.storage `expert_begin_idx ≠ ctx.storage `expert_end_idx)
    (hst2 : ctx.storage `rank_begin_idx ≠ ctx.storage `rank_end_idx)
    (hf : K22StartFrame (p.frame σ)) (hph : (p.frame σ).names.lookup SyncCut.phaseName = none)
    {ne nr : Int} (hbx : (p.frame σ).names.lookup `bx = some (.integer bx))
    (heps : (p.frame σ).names.lookup `experts_per_sm = some (.integer 4))
    (hne : (p.frame σ).names.lookup `num_experts = some (.integer ne))
    (hrps : (p.frame σ).names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : (p.frame σ).names.lookup `num_ranks = some (.integer nr))
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne + 4 < 2^31)
    (hnrr : -2^31 ≤ nr ∧ nr < 2^31) (hrb : ((bx : Int) - (ne + 3) / 4) * 8 + 8 < 2^31)
    (hrank : 0 ≤ ((bx : Int) - (ne + 3) / 4) * 8 ∧ ((bx : Int) - (ne + 3) / 4) * 8 < nr)
    (body : List Statement) (j : Nat) :
    ∃ k1, (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half ctx.cta 256 0, .noValue⟩ [] k1 ∧
      CurSim L bx tx body ctx.cta j 1
        (some (.waiting ⟨ctx.agent, SyncCut.half ctx.cta 256 0, .noValue⟩ [] k1))
        (some (.ready (k22StartPC L bx tx))) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, SyncCut.half ctx.cta 256 1, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
            p2.todo = (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16 ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 2 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  obtain ⟨g1, h1, hb1, he1, hn1, -, hl1, -⟩ := genK22_lowHead8_ok cfg clearCfg htx ctx hctx hk hag htid
    hst (p.frame σ) hf hbx heps hne ⟨by omega, hb⟩ ⟨hner.1, by omega⟩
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
      g3.names.lookup n = (p.frame σ).names.lookup n := by
    intro n h8 hrh hne'
    rw [hn3]; simp only [rankShAlloc]
    rw [lookup_cons_ne (beq_false_of_ne hne'), hl2 n hrh, hl1 n h8]
  have hT : g3.names.lookup SyncCut.threadsName = g1.names.lookup SyncCut.threadsName := by
    rw [hn3]; simp (disch := decide) only [rankShAlloc, lookup_cons_ne]; exact hl2 _ (by decide)
  have hn : SyncCut.threadsOf g3.names = .ok 256 := by
    unfold SyncCut.threadsOf; rw [hT]; exact hn1
  have hk0 : SyncCut.phaseOf g3.names = .ok 0 := by
    unfold SyncCut.phaseOf; rw [hl3 _ (by decide) (by decide) (by decide), hph]
  exact genK22C_clearBarrier_curSim cfg clearCfg h he hr L bx tx ctx layout p htodo hsig hpend hterm
    hag σ h1 hg1 (by rw [k22RankHead_eq]; exact h2) hg2
    (by rw [k22RankArm_take2 cfg clearCfg h]; exact h3) hn hk0 body j

/-- UNSIGNED candidate premise (round 18, coordinator decision 8064910245). **`K22FrameCaptures`**:
the environment's `ScaleArgs.tensors` binds the closure constants `threads`, `experts_per_sm`,
`ranks_per_sm` and the factory arguments `num_experts`, `num_ranks` that the head `DL:91–116` and
the loop headers `DL:96` and `DL:127` read as frame identifiers to their capture values
(`ScaleArgs.consts`). At the pin all five are Python ints of the same closure (`DL:65–71`); round 20
(coordinator decision) adds `threads`, a factory capture like the other four. The generated launch lowers the unbound factory, so nothing in it binds
them. To be removed when P9 (generated launches lower the bound program) lands. -/
def k22FrameNames : List Name :=
  [`threads, `experts_per_sm, `num_experts, `ranks_per_sm, `num_ranks]

def K22FrameCaptures (a : ScaleArgs) : Prop :=
  ∀ n ∈ k22FrameNames, a.tensors.lookup n = a.consts.lookup n

/-- **The frame premises from `K22FrameCaptures`.** From a start frame of `ScaleArgs.toExecFrame`
with the grid binder `bx`: `experts_per_sm = 4`, `ranks_per_sm = 8` and `threads = 256` (from
`K22Consts`), and `num_experts`, `num_ranks` are their capture values. -/
theorem k22Frame_of_captures {a : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {f : Expr.Frame} (h : a.toExecFrame s fl = .ok f) (hb : a.binders = [`bx])
    (hfc : K22FrameCaptures a) (hk : K22Consts a.consts) :
    f.names.lookup `experts_per_sm = some (.integer 4) ∧
      f.names.lookup `ranks_per_sm = some (.integer 8) ∧
      f.names.lookup `num_experts = a.consts.lookup `num_experts ∧
      f.names.lookup `num_ranks = a.consts.lookup `num_ranks ∧
      f.names.lookup `threads = some (.integer 256) := by
  have e : ∀ n ∈ k22FrameNames, f.names.lookup n = a.consts.lookup n := by
    intro n hn
    have hnb : n ≠ `bx := by
      simp only [k22FrameNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> decide
    exact (k22Frame_lookup h hb hnb).trans (hfc n hn)
  exact ⟨(e _ (by simp [k22FrameNames])).trans hk.2.1, (e _ (by simp [k22FrameNames])).trans hk.2.2,
    e _ (by simp [k22FrameNames]), e _ (by simp [k22FrameNames]),
    (e _ (by simp [k22FrameNames])).trans hk.1⟩

/-- A launch thread's worker carries the factory captures. -/
theorem k22Worker_consts (a : ScaleArgs) : a.worker.consts = a.consts := rfl

/-- **The clear-barrier `CurSim` under `K22FrameCaptures`** (round 18). For a start cursor
`Cursor.start f0 (k22LowBody cfg clearCfg tx)` of a launch thread `a`, where `f0` is
`a.toExecFrame σ0 none` (`genLaunchC_start_lowered`): the frame premises `heps`, `hne`, `hrps`,
`hnr` of `genK22C_clearBarrier_curSim_head` follow from the candidate premise `K22FrameCaptures a`
and the capture values of `num_experts`, `num_ranks`. -/
theorem genK22C_clearBarrier_curSim_frame (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (bx tx g : Nat) (a : ScaleArgs)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ0 σ : DistState) {f0 : Expr.Frame}
    (hf0 : a.toExecFrame σ0 none = .ok f0) (hbs : a.binders = [`bx])
    (hfc : K22FrameCaptures a) (hk : K22Consts a.consts)
    (hag : a.worker.agent = .thread a.worker.cta g tx)
    (htx : tx < 256) (hctx : a.worker.allocs = k22Allocs) (htid : a.worker.tid.isSome = Bool.true)
    (hf : K22StartFrame ((Cursor.start f0 (k22LowBody cfg clearCfg tx) []).frame σ))
    (hph : f0.names.lookup SyncCut.phaseName = none)
    {ne nr : Int} (hbx : f0.names.lookup `bx = some (.integer bx))
    (hne : a.consts.lookup `num_experts = some (.integer ne))
    (hnr : a.consts.lookup `num_ranks = some (.integer nr))
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne + 4 < 2^31)
    (hnrr : -2^31 ≤ nr ∧ nr < 2^31) (hrb : ((bx : Int) - (ne + 3) / 4) * 8 + 8 < 2^31)
    (hrank : 0 ≤ ((bx : Int) - (ne + 3) / 4) * 8 ∧ ((bx : Int) - (ne + 3) / 4) * 8 < nr)
    (body : List Statement) (j : Nat) :
    let p := Cursor.start f0 (k22LowBody cfg clearCfg tx) []
    ∃ k1, (Nested.program a.worker layout
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨a.worker.agent, SyncCut.half a.worker.cta 256 0, .noValue⟩ [] k1 ∧
      CurSim L bx tx body a.worker.cta j 1
        (some (.waiting ⟨a.worker.agent, SyncCut.half a.worker.cta 256 0, .noValue⟩ [] k1))
        (some (.ready (k22StartPC L bx tx))) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after a.worker σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter a.worker layout (p1.frame σ) =
            .ok (.emitGroup ⟨a.worker.agent, SyncCut.half a.worker.cta 256 1, .noValue⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
            p2.todo = (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16 ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 2 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  intro p
  obtain ⟨heps, hrps, hne', hnr', -⟩ := k22Frame_of_captures hf0 hbs hfc hk
  exact genK22C_clearBarrier_curSim_head cfg clearCfg h he hr L bx tx g a.worker layout p rfl rfl rfl
    rfl hag σ htx hctx (by rw [k22Worker_consts]; exact hk) htid (k22Worker_storage_ne a)
    (by show a.worker.storage `rank_begin_idx ≠ a.worker.storage `rank_end_idx
        show (`rank_begin_idx : Name).toString ≠ (`rank_end_idx : Name).toString
        exact DSL.atomicName_toString_ne)
    hf hph hbx heps (hne'.trans hne) hrps (hnr'.trans hnr) hb hner hnrr hrb hrank body j

/-! ### Round 19 (§30): the expert segment `DL:96–101` runs -/

/-- `DL:101`, `tokens_per_expert_per_thread[tx, expert_idx - expert_begin_idx] += 1`, lowered. -/
def dl101 : Statement :=
  .update (.index `tokens_per_expert_per_thread
    [.atIndex (.ident `tx), .atIndex (.binary .sub (sc `expert_idx) (sc `expert_begin_idx))])
    .add (.integer 1)

/-- The guard `DL:100`, lowered. -/
def guard100 : Value :=
  .binary .and (.binary .le (sc `expert_begin_idx) (sc `expert_idx))
    (.binary .lt (sc `expert_idx) (sc `expert_end_idx))

/-- The body of the `DL:97` loop: `DL:98–101`. -/
def expBody : List Statement :=
  [.assign (.variable `expert_idx) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `expert_idx [.atIndex (.integer 0)])
     (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)]),
   .branch guard100 [dl101] []]

/-- The `DL:97` loop `T.serial(num_topk)`. -/
def expTopk : Statement := .loop [`j] `T.serial [.pos (.ident `num_topk)] expBody

/-- The `DL:96` loop `T.serial(tx, num_tokens, threads)`. -/
def expLoop : Statement :=
  .loop [`i] `T.serial [.pos (.ident `tx), .pos (.ident `num_tokens), .pos (.ident `threads)] [expTopk]

theorem dl95C_take1_eq (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    (armOf (dl95C cfg clearCfg)).take 1 = [expLoop] := by
  obtain ⟨e, r⟩ := cfg
  unfold dl95C genBodyC
  split <;> cases e <;> cases r <;> rfl

/-- A run of iterations succeeds when every step on an element with `P`, at an index below `M`,
keeps an indexed invariant. -/
theorem Fx.iter_ok_inv {β : Type} (k : β → Fx) (I : Nat → Expr.Frame → Prop) (P : β → Prop) (M : Nat)
    (hk : ∀ x, P x → ∀ m f, m < M → I m f → ∃ g, (k x).run f = .ok g ∧ I (m + 1) g) :
    ∀ (xs : List β), (∀ x ∈ xs, P x) → ∀ (m : Nat) (f : Expr.Frame), m + xs.length ≤ M → I m f →
      ∃ g, (Fx.iter k xs).run f = .ok g ∧ I (m + xs.length) g
  | [], _, m, f, _, hf => ⟨f, rfl, by simpa using hf⟩
  | x :: xs, hP, m, f, hm, hf => by
    simp only [List.length_cons] at hm
    obtain ⟨g, hg, hI⟩ := hk x (hP x (by simp)) m f (by omega) hf
    obtain ⟨g', hg', hI'⟩ :=
      Fx.iter_ok_inv k I P M hk xs (fun y hy => hP y (by simp [hy])) (m + 1) g (by omega) hI
    refine ⟨g', ?_, ?_⟩
    · simp only [Fx.iter, Fx.seq, bind, Except.bind, hg]
      exact hg'
    · have e : m + (x :: xs).length = m + 1 + xs.length := by simp; omega
      rw [e]; exact hI'

theorem bind_ok_eq {ε α β : Type} (a : α) (k : α → Except ε β) : ((.ok a : Except ε α) >>= k) = k a := rfl

/-- A branch runs the arm its guard selects. -/
theorem stmtFx_branch_run (c : Worker) (lib : Ops.Library) {cond : Value} {yes no : List Statement}
    {f : Expr.Frame} {b : Bool} (h : Expr.eval f cond = .ok (.boolean b)) :
    (stmtFx c (.branch cond yes no) lib).run f =
      (if b then stmtsFx c yes lib else stmtsFx c no lib).run f := by
  simp only [stmtFx, Fx.cond, h, bind, Except.bind]

/-- The input premise depends on the frame only through two names and the `topk_idx` cells. -/
theorem K22TopkInput.congr {L : LayoutParams} {rank : Rank} {f g : Expr.Frame}
    (h : K22TopkInput L rank f) (h1 : g.names.lookup `topk_idx = f.names.lookup `topk_idx)
    (h2 : g.names.lookup `num_topk = f.names.lookup `num_topk)
    (hm : ∀ o, g.memory.cell ⟨.global rank, "topk_idx", o⟩ = f.memory.cell ⟨.global rank, "topk_idx", o⟩) :
    K22TopkInput L rank g := by
  obtain ⟨⟨r, hl, hb, hax, hd, h64, hc⟩, hk, hr⟩ := h
  exact ⟨⟨r, h1.trans hl, hb, hax, hd, h64, fun t j => (hm _).trans (hc t j)⟩, h2.trans hk, hr⟩

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
/-- A narrowing store `n[0] = x` of an int64 value to a one-cell `int32` view runs. -/
theorem step_sc_store64_ok {f : Expr.Frame} {n : Name} {x : Value} {r : Expr.Region} {v : Int}
    (hl : f.names.lookup n = some (.region r)) (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hax : r.axes = [⟨1, 1⟩]) (hx : Expr.eval f x = .ok (.int64 v)) :
    ∃ g, Expr.step f (.assign (.index n [.atIndex (.integer 0)]) x) = .ok g := by
  have hs : ∀ f' : Expr.Frame, Expr.subscripts f' [.atIndex (.integer 0)] = .ok [.point 0] := by
    intro f'
    simp [Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  simp only [Expr.step, hx, bind, Except.bind]
  simp only [assign, lookupView, hl, hs, select_cell0 r hax, bind, Except.bind]
  simp [hd, h64, pure, Except.pure]

open private assign lookupView read narrow binary signed int32 intOf integer from VeriTile.TileLang.DSL.Expr in
/-- **The increment `n[x, y] += 1` runs** on a dense `[R, C]` `int32` view whose cell holds an
`int32` value `v` with `v + 1` in range: it writes `v + 1` to that cell and changes nothing else. -/
theorem step_inc_ok {f : Expr.Frame} {n : Name} {x y : Value} {r : Expr.Region} {R C a b : Nat}
    {v : Int} (hl : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [R, C])
    (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (ha : a < R) (hb : b < C)
    (hc : f.memory.cell { r.base with offset := r.base.offset + a * C + b } = .of .int v)
    (hv : -2^31 ≤ v ∧ v + 1 < 2^31) :
    Expr.step f (.update (.index n [.atIndex x, .atIndex y]) .add (.integer 1)) =
      .ok { f with memory := (f.memory.putCell ({ r.base with offset := r.base.offset + a * C + b })
        (.of .int (v + 1))) } := by
  have hs : Expr.subscripts f [.atIndex x, .atIndex y] = .ok [.point a, .point b] := by
    simp [Expr.subscripts, hx, hy, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have h1 : Expr.eval f (.integer 1) = .ok (.integer 1) := by
    simp [Expr.eval, pure, Except.pure]
    rfl
  have hn0 : (Int32.ofInt v).toInt = v := narrow_self ⟨hv.1, by omega⟩
  have hn1 : (Int32.ofInt (v + 1)).toInt = v + 1 := narrow_self ⟨by omega, hv.2⟩
  rw [Int32.toInt_ofInt] at hn0 hn1
  have hrd : Expr.eval f (.index n [.atIndex x, .atIndex y]) = .ok (.integer v) := by
    simp only [Expr.eval, lookupView, hl, hs, select_two r R C a b hax ha hb, bind, Except.bind]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
    simp [hd, h64, hc, VeriTile.Triton.MemCell.readAs_of_same, hn0, pure, Except.pure]
    rfl
  have key : ∀ X Y : Value, Expr.eval f X = .ok (.integer v) → Expr.eval f Y = .ok (.integer 1) →
      binary f.floats .add (.integer v) (.integer 1) = .ok (.integer (v + 1)) := by
    intro X Y hX hY
    have h := eval_add_int hX hY ⟨by omega, hv.2⟩
    simp only [Expr.eval, hX, hY, bind, Except.bind] at h
    exact h
  have hadd := key _ _ hrd h1
  simp only [Expr.step, hrd, h1, hadd, bind, Except.bind]
  simp only [assign, lookupView, hl, hs, select_two r R C a b hax ha hb, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hn1, pure, Except.pure]


/-- A serial loop statement runs its plan's iterations. -/
theorem stmtFx_loop_run (c : Worker) (lib : Ops.Library) {bs : List Name} {it : Name}
    {args : List Argument} {code : List Statement} {l : LoopForm}
    (hl : (Statement.loop bs it args code).loopForm = .ok l) (f : Expr.Frame) :
    (stmtFx c (.loop bs it args code) lib).run f =
      (loopPlan f l >>= fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx c code lib)) plan).run f) := by
  simp only [stmtFx, hl]
  rfl

/-- The frame of the expert segment at a loop depth: the segment's start frame `g1` with memory
`σ` and the loop bindings `bs` in front. -/
def expFrame (g1 : Expr.Frame) (σ : DistState) (bs : List (Name × Expr.Scalar)) : Expr.Frame :=
  { g1 with memory := σ, names := bs ++ g1.names, fixed := bs.map Prod.fst ++ g1.fixed }

theorem scope_expFrame (body : Fx) (g1 : Expr.Frame) (σ : DistState) (b bs : List (Name × Expr.Scalar)) :
    (Fx.scope b body).run (expFrame g1 σ bs) =
      ((body.run (expFrame g1 σ (b ++ bs))) >>= fun g => .ok (expFrame g1 g.memory bs)) := by
  simp only [Fx.scope, iteration, expFrame, List.append_assoc, List.map_append, bind, Except.bind,
    pure, Except.pure]

/-- The cell `[tx, e]` of the expert counts view `rsh`. -/
def rowCell (rsh : Expr.Region) (tx e : Nat) : Addr :=
  { rsh.base with offset := rsh.base.offset + tx * 4 + e }

/-- The cells the expert segment writes: the counts buffer and the `expert_idx` cell. -/
def k22ExpW (c : Worker) (rsh : Expr.Region) : Set Addr :=
  regionSet rsh ∪ regionSet (k22Var c `expert_idx)

/-- UNSIGNED helper. The memory invariant of the expert segment after `m` of its `M` inner
iterations: outside the written cells memory is `g1`'s, and every count `[tx, e]` holds an
`int32` value with room for the `M - m` increments left. -/
def ExpMem (c : Worker) (g1 : Expr.Frame) (rsh : Expr.Region) (tx M m : Nat) (σ : DistState) : Prop :=
  (∀ p, p ∉ k22ExpW c rsh → σ.cell p = g1.memory.cell p) ∧
  ∀ e < 4, ∃ v : Int, σ.cell (rowCell rsh tx e) = .of .int v ∧ -2^31 ≤ v ∧ v + ((M - m : Nat) : Int) < 2^31

/-- UNSIGNED helper. What the expert segment `DL:96–101` reads from its start frame `g1` (the
frame after the head `DL:78–93`): the loop-header names, the `topk_idx` input premise, the two
range scalars and their cells (outside the written cells), the counts view `rsh`, and that the
`topk_idx` cells and the counts lie outside the written `expert_idx` cell. -/
structure K22ExpLoopFrame (c : Worker) (L : LayoutParams) (rank : Rank) (tx : Nat) (g1 : Expr.Frame)
    (bv ev : Int) (rsh : Expr.Region) : Prop where
  h256 : L.threads = 256
  htx : tx < 256
  ltx : g1.names.lookup `tx = some (.integer tx)
  nt : g1.names.lookup `num_tokens = some (.integer L.numTokens)
  th : g1.names.lookup `threads = some (.integer 256)
  fi : g1.fixed.contains `i = Bool.false
  fj : g1.fixed.contains `j = Bool.false
  topk : K22TopkInput L rank g1
  alloc : c.allocs.find? (·.name == `expert_idx) = some ⟨`expert_idx, .var (.string "int32") none⟩
  tid : c.tid.isSome = Bool.true
  vb : Expr.eval g1 (sc `expert_begin_idx) = .ok (.integer bv)
  ve : Expr.eval g1 (sc `expert_end_idx) = .ok (.integer ev)
  lbeg : ∃ rb, g1.names.lookup `expert_begin_idx = some (.region rb) ∧ ∀ p ∈ regionSet rb, p ∉ k22ExpW c rsh
  lend : ∃ re, g1.names.lookup `expert_end_idx = some (.region re) ∧ ∀ p ∈ regionSet re, p ∉ k22ExpW c rsh
  sh : g1.names.lookup `tokens_per_expert_per_thread = some (.region rsh)
  shax : rsh.axes = Expr.denseAxes [256, 4]
  shd : rsh.dtype = .int
  sh64 : rsh.int64 = Bool.false
  topkOut : ∀ o, (⟨.global rank, "topk_idx", o⟩ : Addr) ∉ k22ExpW c rsh
  rowOut : ∀ e, rowCell rsh tx e ∉ regionSet (k22Var c `expert_idx)
  range : ev ≤ bv + 4

theorem rowCell_mem (rsh : Expr.Region) (tx e : Nat) : rowCell rsh tx e ∈ regionSet rsh := ⟨rfl, rfl⟩

theorem rowCell_ne {rsh : Expr.Region} {tx e e' : Nat} (h : e ≠ e') :
    rowCell rsh tx e ≠ rowCell rsh tx e' := by
  intro hc
  have := congrArg Addr.offset hc
  simp [rowCell] at this
  omega

/-- UNSIGNED helper. Whether slot `j` of token `t` increments count `e` of the expert segment
with range `[bv, ev)` (the guard `DL:100` and the column `DL:101`). -/
def expHit (L : LayoutParams) (bv ev : Int) (t : Fin L.numTokens) (j : Fin L.topK) (e : Nat) : Int :=
  if L.topkIdx t j = bv + e ∧ L.topkIdx t j < ev then 1 else 0

/-- **One iteration of the `DL:97` body runs** (`DL:98–101`), for token `t` and slot `j`, from a
frame with `m < M` increments done: the read of `topk_idx[t, j]`, the guard and, when it holds,
the increment of count `[tx, topk - expert_begin]`. Round 20: each count `e` grows by exactly
`expHit … e` (one when the slot's expert is `bv + e` inside `[bv, ev)`). -/
theorem genK22_expBody_ok {c : Worker} {lib : Ops.Library} {L : LayoutParams} {rank : Rank}
    {tx : Nat} {g1 : Expr.Frame} {bv ev : Int} {rsh : Expr.Region}
    (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh) {M m : Nat} (hm : m < M)
    (t : Fin L.numTokens) (j : Fin L.topK) {σ : DistState} (hσ : ExpMem c g1 rsh tx M m σ) :
    ∃ g, (stmtsFx c expBody lib).run
        (expFrame g1 σ [(`j, .integer j.val), (`i, .integer t.val)]) = .ok g ∧
      ExpMem c g1 rsh tx M (m + 1) g.memory ∧
      ∀ e < 4, ∀ w : Int, σ.cell (rowCell rsh tx e) = .of .int w →
        g.memory.cell (rowCell rsh tx e) = .of .int (w + expHit L bv ev t j e) := by
  let f0 := expFrame g1 σ [(`j, .integer j.val), (`i, .integer t.val)]
  obtain ⟨f1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok c lib H.tid `expert_idx H.alloc f0
  have hl1 : f1.names.lookup `expert_idx = some (.region (k22Var c `expert_idx)) := by
    rw [hn1]; simp [List.lookup]
  have hg : ∀ n, (n == `expert_idx) = Bool.false → (n == `j) = Bool.false → (n == `i) = Bool.false →
      f1.names.lookup n = g1.names.lookup n := by
    intro n h1 h2 h3
    rw [hn1, lookup_cons_ne h1]
    show ((`j, _) :: (`i, _) :: g1.names).lookup n = _
    rw [lookup_cons_ne h2, lookup_cons_ne h3]
  have hin : K22TopkInput L rank f1 :=
    H.topk.congr (hg _ (by decide) (by decide) (by decide)) (hg _ (by decide) (by decide) (by decide))
      (fun o => by rw [hm1]; exact hσ.1 _ (H.topkOut o))
  have hi : f1.names.lookup `i = some (.integer t.val) := by
    rw [hn1, lookup_cons_ne (by decide)]
    show ((`j, _) :: (`i, _) :: g1.names).lookup `i = _
    rw [lookup_cons_ne (by decide)]; simp [List.lookup]
  have hj : f1.names.lookup `j = some (.integer j.val) := by
    rw [hn1, lookup_cons_ne (by decide)]
    show ((`j, _) :: (`i, _) :: g1.names).lookup `j = _
    simp [List.lookup]
  obtain ⟨f2, e2s⟩ := step_sc_store64_ok hl1 rfl rfl rfl (eval_topk_read hin t j hi hj)
  obtain ⟨hn2, hv2⟩ := genK22_dl133_value hin t j hi hj hl1 rfl rfl rfl e2s
  have mem2 := step_store_frame hl1 e2s
  have hfl2 : f2.floats = g1.floats := by rw [(step_fields e2s).2, hfl1]; rfl
  have hout2 : ∀ p, p ∉ k22ExpW c rsh → f2.memory.cell p = g1.memory.cell p := by
    intro p hp
    rw [mem2 p (fun h => hp (Or.inr h)), hm1]
    exact hσ.1 p hp
  have hb2 : Expr.eval f2 (sc `expert_begin_idx) = .ok (.integer bv) := by
    obtain ⟨rb, hlb, hWb⟩ := H.lbeg
    rw [eval_sc_stable hlb hWb (by rw [hn2]; exact hg _ (by decide) (by decide) (by decide)) hfl2 hout2]
    exact H.vb
  have he2 : Expr.eval f2 (sc `expert_end_idx) = .ok (.integer ev) := by
    obtain ⟨re, hle, hWe⟩ := H.lend
    rw [eval_sc_stable hle hWe (by rw [hn2]; exact hg _ (by decide) (by decide) (by decide)) hfl2 hout2]
    exact H.ve
  have hgd := eval_and_bool (eval_le_int hb2 hv2) (eval_lt_int hv2 he2)
  have e2 : (stmtFx c (.assign (.index `expert_idx [.atIndex (.integer 0)])
      (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)])) lib).run f1 = .ok f2 := by
    simp only [stmtFx, stepFx]; exact e2s
  have hrow2 : ∀ e, f2.memory.cell (rowCell rsh tx e) = σ.cell (rowCell rsh tx e) := by
    intro e; rw [mem2 _ (H.rowOut e), hm1]; rfl
  set V := L.topkIdx t j
  have hVd : L.topkIdx t j = V := rfl
  by_cases hG : bv ≤ V ∧ V < ev
  · -- the increment runs
    have hcol : Expr.eval f2 (.binary .sub (sc `expert_idx) (sc `expert_begin_idx)) =
        .ok (.integer ((V - bv).toNat : Nat)) := by
      rw [Int.toNat_of_nonneg (by omega)]
      exact eval_sub_int hv2 hb2 ⟨by omega, by have := H.range; omega⟩
    have hcol4 : (V - bv).toNat < 4 := by have := H.range; omega
    obtain ⟨v, hv, hv1, hv2'⟩ := hσ.2 _ hcol4
    have hsh2 : f2.names.lookup `tokens_per_expert_per_thread = some (.region rsh) := by
      rw [hn2, hg _ (by decide) (by decide) (by decide)]; exact H.sh
    have htx2 : Expr.eval f2 (.ident `tx) = .ok (.integer tx) := by
      apply eval_ident; rw [hn2, hg _ (by decide) (by decide) (by decide)]; exact H.ltx
    have hMm : (1 : Int) ≤ ((M - m : Nat) : Int) := by omega
    have e3 := step_inc_ok hsh2 H.shax H.shd H.sh64 htx2 hcol H.htx hcol4 ((hrow2 _).trans hv)
      ⟨hv1, by omega⟩
    let W : Expr.Frame := { f2 with memory := (f2.memory.putCell (rowCell rsh tx (V - bv).toNat)
      (.of .int (v + 1))) }
    have e3s : (stmtFx c dl101 lib).run f2 = .ok W := by
      simp only [dl101, stmtFx, stepFx]; exact e3
    have e3b : (stmtFx c (.branch guard100 [dl101] []) lib).run f2 = .ok W := by
      rw [stmtFx_branch_run (cond := guard100) c lib hgd,
        show (decide (bv ≤ V) && decide (V < ev)) = Bool.true by simp [hG.1, hG.2]]
      show ((stmtFx c dl101 lib).run f2 >>= (stmtsFx c [] lib).run) = _
      rw [e3s]; rfl
    refine ⟨W, ?_, ?_, ?_⟩
    · show (stmtsFx c [_, _, _] lib).run f0 = _
      rw [stmtsFx_cons_ok c lib e1, stmtsFx_cons_ok c lib e2, stmtsFx_cons_ok c lib e3b]
      rfl
    · refine ⟨fun p hp => ?_, fun e he => ?_⟩
      · show (f2.memory.putCell _ _).cell p = _
        rw [DistState.cell_putCell_ne _ (fun h => hp (Or.inl (by rw [h]; exact rowCell_mem rsh tx _))),
          hout2 p hp]
      · by_cases hee : e = (V - bv).toNat
        · subst hee
          exact ⟨v + 1, by simp [W], by omega, by omega⟩
        · obtain ⟨w, hw, hw1, hw2⟩ := hσ.2 e he
          refine ⟨w, ?_, hw1, by omega⟩
          show (f2.memory.putCell _ _).cell _ = _
          rw [DistState.cell_putCell_ne _ (rowCell_ne hee), hrow2 e]
          exact hw
    · intro e he w hw
      by_cases hee : e = (V - bv).toNat
      · subst hee
        have hvw : v = w := by
          have := hv.symm.trans hw
          simpa [VeriTile.Triton.MemCell.of] using this
        have h1 : expHit L bv ev t j (V - bv).toNat = 1 := by
          unfold expHit; rw [hVd, if_pos ⟨by omega, hG.2⟩]
        rw [h1, ← hvw]
        simp [W]
      · have h0 : expHit L bv ev t j e = 0 := by
          unfold expHit; rw [hVd, if_neg (fun h => hee (by omega))]
        show (f2.memory.putCell _ _).cell _ = _
        rw [h0, DistState.cell_putCell_ne _ (rowCell_ne hee), hrow2 e, hw, add_zero]
  · -- the guard fails
    have hF : (decide (bv ≤ V) && decide (V < ev)) = Bool.false := by
      by_cases h1 : bv ≤ V
      · have h2 : ¬ V < ev := fun h2 => hG ⟨h1, h2⟩
        simp [h1, h2]
      · simp [h1]
    have e3b : (stmtFx c (.branch guard100 [dl101] []) lib).run f2 = .ok f2 := by
      rw [stmtFx_branch_run (cond := guard100) c lib hgd, hF]; rfl
    refine ⟨f2, ?_, ?_, ?_⟩
    · show (stmtsFx c [_, _, _] lib).run f0 = _
      rw [stmtsFx_cons_ok c lib e1, stmtsFx_cons_ok c lib e2, stmtsFx_cons_ok c lib e3b]
      rfl
    · refine ⟨hout2, fun e he => ?_⟩
      rw [hrow2 e]
      obtain ⟨w, hw, hw1, hw2⟩ := hσ.2 e he
      exact ⟨w, hw, hw1, by omega⟩
    · intro e he w hw
      have h0 : expHit L bv ev t j e = 0 := by
        unfold expHit; rw [hVd, if_neg (fun h => hG ⟨by omega, h.2⟩)]
      rw [h0, hrow2 e, hw, add_zero]

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The `DL:97` loop runs** for token `t`, from a frame with `k · topK` increments done, when
`(k + 1) · topK ≤ M`. -/
theorem genK22_expTopk_ok {c : Worker} {lib : Ops.Library} {L : LayoutParams} {rank : Rank}
    {tx : Nat} {g1 : Expr.Frame} {bv ev : Int} {rsh : Expr.Region}
    (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh) {M k : Nat} (hk : (k + 1) * L.topK ≤ M)
    (t : Fin L.numTokens) {σ : DistState} (hσ : ExpMem c g1 rsh tx M (k * L.topK) σ) :
    ∃ σ', (stmtFx c expTopk lib).run (expFrame g1 σ [(`i, .integer t.val)]) =
        .ok (expFrame g1 σ' [(`i, .integer t.val)]) ∧
      ExpMem c g1 rsh tx M ((k + 1) * L.topK) σ' := by
  set f := expFrame g1 σ [(`i, Expr.Scalar.integer t.val)] with hfdef
  have hK : f.names.lookup `num_topk = some (.integer L.topK) := by
    show ((`i, _) :: g1.names).lookup _ = _
    rw [lookup_cons_ne (by decide)]; exact H.topk.2.1
  have h0 : intBound f (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hKb : intBound f (.ident `num_topk) = .ok L.topK := by
    simp [intBound, eval_ident hK, bind, Except.bind, pure, Except.pure]
  have h1 : intBound f (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hjf : f.fixed.contains `j = Bool.false := by
    show (`i :: g1.fixed).contains `j = _
    simpa using H.fj
  have hplan : loopPlan f ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], expBody⟩ =
      .ok ((List.range L.topK).map fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hjf h0 hKb h1 expBody]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  have hL : (stmtFx c expTopk lib).run f =
      (loopPlan f ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], expBody⟩ >>= fun plan =>
        (Fx.iter (fun b => Fx.scope b (stmtsFx c expBody lib)) plan).run f) :=
    stmtFx_loop_run c lib rfl f
  rw [hL, hplan, bind_ok_eq]
  obtain ⟨g, hg, hI⟩ := Fx.iter_ok_inv (fun b => Fx.scope b (stmtsFx c expBody lib))
    (fun n g => ∃ σ', g = expFrame g1 σ' [(`i, .integer t.val)] ∧
      ExpMem c g1 rsh tx M (k * L.topK + n) σ')
    (fun b => ∃ jj : Fin L.topK, b = [(`j, Expr.Scalar.integer ((0 : Int) + jj.val))]) L.topK
    (fun x hx n g hn hg => by
      obtain ⟨jj, rfl⟩ := hx
      obtain ⟨σ', rfl, hσ'⟩ := hg
      have hmM : k * L.topK + n < M := by
        have : (k + 1) * L.topK = k * L.topK + L.topK := Nat.succ_mul k L.topK
        omega
      obtain ⟨g', hg', hI', -⟩ := genK22_expBody_ok (lib := lib) H hmM t jj hσ'
      refine ⟨_, ?_, g'.memory, rfl, by simpa [Nat.add_assoc] using hI'⟩
      rw [scope_expFrame]
      simp only [zero_add, List.cons_append, List.nil_append]
      rw [hg', bind_ok_eq]
      try rfl)
    ((List.range L.topK).map fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))]) (fun b hb => by
      obtain ⟨jj, hjj, rfl⟩ := List.mem_map.1 hb
      exact ⟨⟨jj, List.mem_range.1 hjj⟩, rfl⟩) 0 f (by simp) ⟨σ, rfl, by simpa using hσ⟩
  obtain ⟨σ', rfl, hσ'⟩ := hI
  refine ⟨σ', hg, ?_⟩
  have : (k + 1) * L.topK = k * L.topK + (0 + ((List.range L.topK).map fun (k : Nat) =>
      [(`j, Expr.Scalar.integer ((0 : Int) + k))]).length) := by
    simp [Nat.succ_mul]
  rw [this]; exact hσ'

theorem stridedTokens_length_le (L : LayoutParams) (tx : Nat) :
    (L.stridedTokens tx).length ≤ L.numTokens := by
  simpa using (L.stridedTokens_nodup tx).length_le_card

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The expert segment `DL:96–101` runs** (`h2` of the expert `CurSim` theorems): from a start
frame with the facts of `K22ExpLoopFrame` and counts with room for `M` increments, where `M` is the
thread's token count times `num_topk`, the `DL:96` loop succeeds, and afterwards memory outside the
written cells is the start frame's and every count is an `int32` value. -/
theorem genK22_expSeg_ok (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {c : Worker}
    {lib : Ops.Library} {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame} {bv ev : Int}
    {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh)
    (h0 : ExpMem c g1 rsh tx ((L.stridedTokens tx).length * L.topK) 0 g1.memory) :
    ∃ g2, (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1) lib).run g1 = .ok g2 ∧
      g2 = { g1 with memory := g2.memory } ∧
      ExpMem c g1 rsh tx ((L.stridedTokens tx).length * L.topK)
        ((L.stridedTokens tx).length * L.topK) g2.memory := by
  set M := (L.stridedTokens tx).length * L.topK
  have hplan := genK22_tokenLoop_plan L H.h256 H.htx (intBound g1) g1.fixed H.fi
    (by simp [intBound, eval_ident H.ltx, bind, Except.bind, pure, Except.pure])
    (by simp [intBound, eval_ident H.nt, bind, Except.bind, pure, Except.pure])
    (by simp [intBound, eval_ident H.th, bind, Except.bind, pure, Except.pure]) [expTopk]
  have hg1 : g1 = expFrame g1 g1.memory [] := rfl
  have hL : (stmtFx c expLoop lib).run g1 =
      (loopPlan g1 ⟨.serial, [tokenRange], [expTopk]⟩ >>= fun plan =>
        (Fx.iter (fun b => Fx.scope b (stmtsFx c [expTopk] lib)) plan).run g1) :=
    stmtFx_loop_run c lib rfl g1
  have hp : loopPlan g1 ⟨.serial, [tokenRange], [expTopk]⟩ = _ := hplan
  have h1 : ∀ (s : Statement) (f : Expr.Frame),
      (stmtsFx c [s] lib).run f = ((stmtFx c s lib).run f >>= fun g => .ok g) := fun _ _ => rfl
  rw [dl95C_take1_eq, h1, hL, hp, bind_ok_eq]
  obtain ⟨g, hg, hI⟩ := Fx.iter_ok_inv (fun b => Fx.scope b (stmtsFx c [expTopk] lib))
    (fun n g => ∃ σ', g = expFrame g1 σ' [] ∧ ExpMem c g1 rsh tx M (n * L.topK) σ')
    (fun b => ∃ t : Fin L.numTokens, b = [(`i, Expr.Scalar.integer t.val)])
    (L.stridedTokens tx).length
    (fun x hx n g hn hg => by
      obtain ⟨t, rfl⟩ := hx
      obtain ⟨σ', rfl, hσ'⟩ := hg
      obtain ⟨σ'', hr, hI'⟩ := genK22_expTopk_ok (lib := lib) H (k := n)
        (Nat.mul_le_mul_right _ hn) t hσ'
      refine ⟨_, ?_, σ'', rfl, hI'⟩
      rw [scope_expFrame, List.append_nil, h1, hr, bind_ok_eq, bind_ok_eq]
      try rfl)
    ((L.stridedTokens tx).map fun t => [(`i, Expr.Scalar.integer t.val)]) (fun b hb => by
      obtain ⟨t, -, rfl⟩ := List.mem_map.1 hb
      exact ⟨t, rfl⟩) 0 g1 (by simp) ⟨g1.memory, hg1, by simpa using h0⟩
  obtain ⟨σ', rfl, hσ'⟩ := hI
  refine ⟨expFrame g1 σ' [], ?_, ?_, ?_⟩
  · rw [hg, bind_ok_eq]
  · rfl
  · simpa using hσ'

/-- UNSIGNED named candidate premise (round 19): the `int32` counts of `DL:101` cannot overflow,
because the tokens times `num_topk` stay below `2^31`. Every count `[tx, e]` is incremented at
most once per pair `(i, j)` the thread visits, at most `numTokens · topK` times; the pin keeps the
counts in `int32` (`DL:88`) and its `+= 1` is checked against signed overflow here (#971). The
pinned host code does not check this bound. -/
def K22ExpertCountBound (L : LayoutParams) : Prop := L.numTokens * L.topK < 2^31

/-- From zero counts, under the count bound, the counts have room for every increment. -/
theorem expMem_zero {c : Worker} {g1 : Expr.Frame} {rsh : Expr.Region} {L : LayoutParams} {tx : Nat}
    (hz : ∀ e < 4, g1.memory.cell (rowCell rsh tx e) = .of .int 0) (hB : K22ExpertCountBound L) :
    ExpMem c g1 rsh tx ((L.stridedTokens tx).length * L.topK) 0 g1.memory := by
  refine ⟨fun _ _ => rfl, fun e he => ⟨0, hz e he, by norm_num, ?_⟩⟩
  have hl := Nat.mul_le_mul_right L.topK (stridedTokens_length_le L tx)
  unfold K22ExpertCountBound at hB
  push_cast
  omega

/-- **The expert segment runs from zero counts** under `K22ExpertCountBound` (round 19). -/
theorem genK22_expSeg_ok_zero (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {c : Worker}
    {lib : Ops.Library} {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame} {bv ev : Int}
    {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh)
    (hz : ∀ e < 4, g1.memory.cell (rowCell rsh tx e) = .of .int 0) (hB : K22ExpertCountBound L) :
    ∃ g2, (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1) lib).run g1 = .ok g2 :=
  let ⟨g2, h, _⟩ := genK22_expSeg_ok cfg clearCfg H (expMem_zero hz hB)
  ⟨g2, h⟩

/-! ### Round 20 (§31): the expert `CurSim` with the segment `DL:96` discharged -/

/-- **Storage-name disjointness for the worker** (round 20): a launch thread's worker keeps the
default storage map `Name.toString`, which separates `expert_idx` (`DL:98`) from the two range
scalars. -/
theorem k22Worker_storage_exp (a : ScaleArgs) :
    a.worker.storage `expert_begin_idx ≠ a.worker.storage `expert_idx ∧
      a.worker.storage `expert_end_idx ≠ a.worker.storage `expert_idx := by
  refine ⟨?_, ?_⟩
  · show (`expert_begin_idx : Name).toString ≠ (`expert_idx : Name).toString
    exact DSL.atomicName_toString_ne
  · show (`expert_end_idx : Name).toString ≠ (`expert_idx : Name).toString
    exact DSL.atomicName_toString_ne

/-- A thread-local scalar's cells are not in the CTA's shared space. -/
theorem k22Var_not_shared {c : Worker} {n : Name} {p : Addr} (hp : p ∈ regionSet (k22Var c n))
    (h : p.space = .shared c.cta) : False := by
  have := hp.1.symm.trans h
  cases this

/-- **`K22ExpLoopFrame` from the head run** (round 20). The facts `genK22_lowHead8_ok` exports,
with the start-frame facts `num_tokens`, `threads`, the free loop binders `i`, `j` and the input
premise `K22TopkInput`, give the frame the expert segment's run `genK22_expSeg_ok` needs, at the
head's range `[4·bx, min(4·bx + 4, num_experts))` and the counts view of `DL:88`. -/
theorem k22ExpLoopFrame_of_head {c : Worker} {L : LayoutParams} {rank : Rank} {tx : Nat}
    {f g1 : Expr.Frame} {bx ne : Int} (h256 : L.threads = 256) (htx : tx < 256)
    (hctx : c.allocs = k22Allocs) (htid : c.tid.isSome = Bool.true)
    (hsb : c.storage `expert_begin_idx ≠ c.storage `expert_idx)
    (hse : c.storage `expert_end_idx ≠ c.storage `expert_idx)
    (hnt : f.names.lookup `num_tokens = some (.integer L.numTokens))
    (hth : f.names.lookup `threads = some (.integer 256))
    (hfi : f.fixed.contains `i = Bool.false) (hfj : f.fixed.contains `j = Bool.false)
    (htopk : K22TopkInput L rank f)
    (hb1 : Expr.eval g1 (sc `expert_begin_idx) = .ok (.integer (bx * 4)))
    (he1 : Expr.eval g1 (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)))
    (hl1 : ∀ n, n ∉ k22Head8Names → g1.names.lookup n = f.names.lookup n)
    (hfx1 : g1.fixed = `expert_end_idx :: `expert_begin_idx :: expShAlloc.name :: f.fixed)
    (htx1 : g1.names.lookup `tx = some (.integer tx))
    (hsh1 : g1.names.lookup `tokens_per_expert_per_thread =
      some (.region (k22View c.storage c.cta c.tid expShAlloc [256, 4])))
    (hlb1 : g1.names.lookup `expert_begin_idx = some (.region (k22Var c `expert_begin_idx)))
    (hle1 : g1.names.lookup `expert_end_idx = some (.region (k22Var c `expert_end_idx)))
    (hm1 : ∀ p, p.space ≠ .shared c.cta → p.space ≠ .local c.cta (c.tid.getD 0) →
      g1.memory.cell p = f.memory.cell p) :
    K22ExpLoopFrame c L rank tx g1 (bx * 4) (min (bx * 4 + 4) ne)
      (k22View c.storage c.cta c.tid expShAlloc [256, 4]) := by
  have hsp : ∀ p ∈ regionSet (k22View c.storage c.cta c.tid expShAlloc [256, 4]),
      p.space = .shared c.cta := fun p hp => hp.1
  have hout : ∀ n, c.storage n ≠ c.storage `expert_idx → ∀ p ∈ regionSet (k22Var c n),
      p ∉ k22ExpW c (k22View c.storage c.cta c.tid expShAlloc [256, 4]) := by
    intro n hn p hp hw
    rcases hw with hw | hw
    · exact k22Var_not_shared hp (hsp p hw)
    · apply hn
      have := hp.2.symm.trans hw.2
      simpa [k22Var] using this
  exact {
    h256 := h256
    htx := htx
    ltx := htx1
    nt := (hl1 _ (by decide)).trans hnt
    th := (hl1 _ (by decide)).trans hth
    fi := by rw [hfx1]; simpa [expShAlloc] using hfi
    fj := by rw [hfx1]; simpa [expShAlloc] using hfj
    topk := htopk.congr (hl1 _ (by decide)) (hl1 _ (by decide))
      (fun o => hm1 _ (by simp) (by simp))
    alloc := by rw [hctx]; rfl
    tid := htid
    vb := hb1
    ve := he1
    lbeg := ⟨_, hlb1, hout _ hsb⟩
    lend := ⟨_, hle1, hout _ hse⟩
    sh := hsh1
    shax := rfl
    shd := rfl
    sh64 := rfl
    topkOut := fun o hw => by
      rcases hw with hw | hw
      · have := hsp _ hw; simp at this
      · have := hw.1; simp [k22Var, Allocation.addr, AllocForm.space] at this
    rowOut := fun e hw => k22Var_not_shared hw rfl
    range := min_le_left _ _ }

/-- **The expert `CurSim` with its head and its segment discharged** (round 17; round 20 discharges
`h2`). For a thread of an expert CTA (`4·bx < num_experts`) starting at its lowered body from a
`K22StartFrame` that binds `bx`, `experts_per_sm = 4`, `num_experts`, `threads = 256` and
`num_tokens`, with no barrier phase bound and `i`, `j` free: the head `DL:78–93` runs
(`genK22_lowHead8_ok`), the expert segment `DL:96–101` runs from its end frame
(`k22ExpLoopFrame_of_head`, `genK22_expSeg_ok_zero`, under the input premise `K22TopkInput` and the
candidate premise `K22ExpertCountBound`), and the conclusion of `genK22C_expertBarrier_curSim`
holds. Its `hg1`, `hn` and `hk` are discharged as in round 17. -/
theorem genK22C_expertBarrier_curSim_head (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx tx g : Nat)
    (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hcta : ctx.cta = Layout.layoutCta rank bx)
    (hag : ctx.agent = .thread (Layout.layoutCta rank bx) g tx) (σ : DistState)
    (htx : tx < 256) (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts)
    (htid : ctx.tid.isSome = Bool.true)
    (hst : ctx.storage `expert_begin_idx ≠ ctx.storage `expert_end_idx)
    (hsb : ctx.storage `expert_begin_idx ≠ ctx.storage `expert_idx)
    (hse : ctx.storage `expert_end_idx ≠ ctx.storage `expert_idx)
    (hf : K22StartFrame (p.frame σ)) (hph : (p.frame σ).names.lookup SyncCut.phaseName = none)
    {ne : Int} (hbx : (p.frame σ).names.lookup `bx = some (.integer bx))
    (heps : (p.frame σ).names.lookup `experts_per_sm = some (.integer 4))
    (hne : (p.frame σ).names.lookup `num_experts = some (.integer ne))
    (hth : (p.frame σ).names.lookup `threads = some (.integer 256))
    (hnt : (p.frame σ).names.lookup `num_tokens = some (.integer L.numTokens))
    (hfi : (p.frame σ).fixed.contains `i = Bool.false) (hfj : (p.frame σ).fixed.contains `j = Bool.false)
    (htopk : K22TopkInput L rank (p.frame σ)) (h256 : L.threads = 256) (hB : K22ExpertCountBound L)
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne < 2^31) (hexp : (bx : Int) * 4 < ne)
    (body : List Statement) :
    ∃ g1, (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1 ∧
      ∃ g2, (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2 ∧
    ∃ k1, (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 ∧
      CurSim L bx tx body (Layout.layoutCta rank bx) 0 0
        (some (.waiting ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1))
        (some (.waiting ⟨Layout.layoutThread rank bx tx,
          .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
          (fun _ => .expBarWait))) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, SyncCut.half (Layout.layoutCta rank bx) 256 1, .noValue⟩ []
              k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
            p2.todo = (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9 ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 2 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  have hag' : ctx.agent = .thread ctx.cta g tx := by rw [hcta]; exact hag
  obtain ⟨g1, h1, hb1, he1, hn1, hk1, hl1, hfx1, htx1, hsh1, hlb1, hle1, hz1, hm1⟩ :=
    genK22_lowHead8_ok cfg clearCfg htx ctx hctx hk hag' htid hst (p.frame σ) hf hbx heps hne
      ⟨by omega, hb⟩ hner
  have H := k22ExpLoopFrame_of_head (rank := rank) h256 htx hctx htid hsb hse hnt hth hfi hfj htopk
    hb1 he1 hl1 hfx1 htx1 hsh1 hlb1 hle1 hm1
  obtain ⟨g2, h2⟩ := genK22_expSeg_ok_zero cfg clearCfg
    (lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) H hz1 hB
  refine ⟨g1, h1, g2, h2, ?_⟩
  have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true) := by
    rw [eval_expertGuard hb1 he1, decide_eq_true (lt_min (by omega) hexp)]
  have hnames : g2.names = g1.names := by
    obtain ⟨bs, it, args, code, hl⟩ := dl95C_take1_loop cfg clearCfg
    rw [hl] at h2
    simp only [stmtsFx, Fx.seq, Fx.ok, bind, Except.bind] at h2
    split at h2
    · cases h2
    · rename_i v hv
      cases h2
      exact stmtFx_loop_names ctx _ hv
  have hn : SyncCut.threadsOf g2.names = .ok 256 := by rw [hnames]; exact hn1
  have hk0 : SyncCut.phaseOf g2.names = .ok 0 := by
    rw [hnames, hk1]; simp [SyncCut.phaseOf, hph]
  exact genK22C_expertBarrier_curSim cfg clearCfg h he hr L rank bx tx g ctx layout p htodo hsig hpend
    hterm hag σ h1 hg1 h2 hn hk0 body

/-- **The expert `CurSim` under `K22FrameCaptures`** (round 18; round 20 discharges `h2`): the
frame premises `heps`, `hne` and `hth` of `genK22C_expertBarrier_curSim_head` follow from the
candidate premise and the capture value of `num_experts`; the storage premises hold for every
launch thread (`k22Worker_storage_ne`, `k22Worker_storage_exp`). -/
theorem genK22C_expertBarrier_curSim_frame (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (bx tx g : Nat)
    (a : ScaleArgs) (layout : Addr → Option Frontend.SignalRegion.Reading) (σ0 σ : DistState)
    {f0 : Expr.Frame} (hf0 : a.toExecFrame σ0 none = .ok f0) (hbs : a.binders = [`bx])
    (hfc : K22FrameCaptures a) (hk : K22Consts a.consts)
    (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hag : a.worker.agent = .thread (Layout.layoutCta rank bx) g tx)
    (htx : tx < 256) (hctx : a.worker.allocs = k22Allocs) (htid : a.worker.tid.isSome = Bool.true)
    (hf : K22StartFrame ((Cursor.start f0 (k22LowBody cfg clearCfg tx) []).frame σ))
    (hph : f0.names.lookup SyncCut.phaseName = none)
    {ne : Int} (hbx : f0.names.lookup `bx = some (.integer bx))
    (hne : a.consts.lookup `num_experts = some (.integer ne))
    (hnt : f0.names.lookup `num_tokens = some (.integer L.numTokens))
    (hfi : f0.fixed.contains `i = Bool.false) (hfj : f0.fixed.contains `j = Bool.false)
    (htopk : K22TopkInput L rank ((Cursor.start f0 (k22LowBody cfg clearCfg tx) []).frame σ))
    (h256 : L.threads = 256) (hB : K22ExpertCountBound L)
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne < 2^31) (hexp : (bx : Int) * 4 < ne)
    (body : List Statement) :
    let p := Cursor.start f0 (k22LowBody cfg clearCfg tx) []
    ∃ g1, (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
          (p.frame σ) = .ok g1 ∧
      ∃ g2, (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 =
          .ok g2 ∧
    ∃ k1, (Nested.program a.worker layout
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 ∧
      CurSim L bx tx body (Layout.layoutCta rank bx) 0 0
        (some (.waiting ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ []
          k1))
        (some (.waiting ⟨Layout.layoutThread rank bx tx,
          .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
          (fun _ => .expBarWait))) ∧
      ∀ vs, ∃ p1, k1 vs = .ok p1 ∧ p1.code = [] ∧ (∀ σ, p1.after a.worker σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfter a.worker layout (p1.frame σ) =
            .ok (.emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 1, .noValue⟩
              [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧
            p2.todo = (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9 ∧
            p2.signals = [] ∧ p2.pending = none ∧ p2.terminal = none ∧
            SyncCut.phaseOf p2.names = .ok 2 ∧ SyncCut.threadsOf p2.names = .ok 256 := by
  intro p
  obtain ⟨heps, -, hne', -, hth⟩ := k22Frame_of_captures hf0 hbs hfc hk
  exact genK22C_expertBarrier_curSim_head cfg clearCfg h he hr L rank bx tx g a.worker layout p rfl rfl
    rfl rfl hcta hag σ htx hctx (by rw [k22Worker_consts]; exact hk) htid (k22Worker_storage_ne a)
    (k22Worker_storage_exp a).1 (k22Worker_storage_exp a).2 hf
    hph hbx heps (hne'.trans hne) hth hnt hfi hfj htopk h256 hB hb hner hexp body

/-! ### Round 20 (§32): the expert segment's counts are the hand model's (`.expStore` values) -/

/-- A run of iterations succeeds under an invariant on the processed prefix. -/
theorem Fx.iter_ok_pre {β : Type} (k : β → Fx) (I : List β → Expr.Frame → Prop) :
    ∀ (xs pre : List β) (f : Expr.Frame),
      (∀ x ∈ xs, ∀ (q : List β) (g : Expr.Frame), q.length < pre.length + xs.length → I q g →
        ∃ g', (k x).run g = .ok g' ∧ I (q ++ [x]) g') →
      I pre f → ∃ g, (Fx.iter k xs).run f = .ok g ∧ I (pre ++ xs) g
  | [], pre, f, _, h => ⟨f, rfl, by simpa using h⟩
  | x :: xs, pre, f, hk, h => by
    obtain ⟨g, hg, hI⟩ := hk x (by simp) pre f (by simp) h
    obtain ⟨g', hg', hI'⟩ := Fx.iter_ok_pre k I xs (pre ++ [x]) g
      (fun y hy q g0 hq hI0 => hk y (by simp [hy]) q g0 (by simp at hq ⊢; omega) hI0) hI
    refine ⟨g', ?_, by simpa using hI'⟩
    simp only [Fx.iter, Fx.seq, bind, Except.bind, hg]
    exact hg'

/-- UNSIGNED helper. The increment of count `e` by a `DL:97` iteration with binding `b`. -/
def expHitJ (L : LayoutParams) (bv ev : Int) (t : Fin L.numTokens) (e : Nat) :
    List (Name × Expr.Scalar) → Int
  | [(_, .integer jv)] => if h : jv.toNat < L.topK then expHit L bv ev t ⟨jv.toNat, h⟩ e else 0
  | _ => 0

/-- The hits of the `DL:97` plan sum over the slots. -/
theorem expHitJ_sum (L : LayoutParams) (bv ev : Int) (t : Fin L.numTokens) (e : Nat) :
    (((List.range L.topK).map fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))]).map
      (expHitJ L bv ev t e)).sum = ∑ j : Fin L.topK, expHit L bv ev t j e := by
  rw [Fin.sum_univ_def, ← List.map_coe_finRange_eq_range, List.map_map, List.map_map]
  congr 1
  apply List.map_congr_left
  intro j _
  simp [expHitJ, j.isLt]

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The `DL:97` loop with its counts** (round 20): `genK22_expTopk_ok`, and each count `e` grows
by `∑ j, expHit … t j e`. -/
theorem genK22_expTopk_val {c : Worker} {lib : Ops.Library} {L : LayoutParams} {rank : Rank}
    {tx : Nat} {g1 : Expr.Frame} {bv ev : Int} {rsh : Expr.Region}
    (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh) {M k : Nat} (hk : (k + 1) * L.topK ≤ M)
    (t : Fin L.numTokens) {σ : DistState} (hσ : ExpMem c g1 rsh tx M (k * L.topK) σ) :
    ∃ σ', (stmtFx c expTopk lib).run (expFrame g1 σ [(`i, .integer t.val)]) =
        .ok (expFrame g1 σ' [(`i, .integer t.val)]) ∧
      ExpMem c g1 rsh tx M ((k + 1) * L.topK) σ' ∧
      ∀ e < 4, ∀ w : Int, σ.cell (rowCell rsh tx e) = .of .int w →
        σ'.cell (rowCell rsh tx e) = .of .int (w + ∑ j : Fin L.topK, expHit L bv ev t j e) := by
  set f := expFrame g1 σ [(`i, Expr.Scalar.integer t.val)] with hfdef
  have hK : f.names.lookup `num_topk = some (.integer L.topK) := by
    show ((`i, _) :: g1.names).lookup _ = _
    rw [lookup_cons_ne (by decide)]; exact H.topk.2.1
  have h0 : intBound f (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hKb : intBound f (.ident `num_topk) = .ok L.topK := by
    simp [intBound, eval_ident hK, bind, Except.bind, pure, Except.pure]
  have h1 : intBound f (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hjf : f.fixed.contains `j = Bool.false := by
    show (`i :: g1.fixed).contains `j = _
    simpa using H.fj
  have hplan : loopPlan f ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], expBody⟩ =
      .ok ((List.range L.topK).map fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hjf h0 hKb h1 expBody]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  have hL : (stmtFx c expTopk lib).run f =
      (loopPlan f ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], expBody⟩ >>= fun plan =>
        (Fx.iter (fun b => Fx.scope b (stmtsFx c expBody lib)) plan).run f) :=
    stmtFx_loop_run c lib rfl f
  rw [hL, hplan, bind_ok_eq]
  obtain ⟨g, hg, hI⟩ := Fx.iter_ok_pre (fun b => Fx.scope b (stmtsFx c expBody lib))
    (fun q g => ∃ σ', g = expFrame g1 σ' [(`i, .integer t.val)] ∧
      ExpMem c g1 rsh tx M (k * L.topK + q.length) σ' ∧
      ∀ e < 4, ∀ w : Int, σ.cell (rowCell rsh tx e) = .of .int w →
        σ'.cell (rowCell rsh tx e) = .of .int (w + (q.map (expHitJ L bv ev t e)).sum))
    ((List.range L.topK).map fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))]) [] f
    (fun x hx q g hq hg => by
      obtain ⟨jj, hjj, rfl⟩ := List.mem_map.1 hx
      obtain ⟨σ', rfl, hσ', hv'⟩ := hg
      have hjl : jj < L.topK := List.mem_range.1 hjj
      have hmM : k * L.topK + q.length < M := by
        simp only [List.length_nil, List.length_map, List.length_range, zero_add] at hq
        have : (k + 1) * L.topK = k * L.topK + L.topK := Nat.succ_mul k L.topK
        omega
      obtain ⟨g', hg', hI', hV'⟩ := genK22_expBody_ok (lib := lib) H hmM t ⟨jj, hjl⟩ hσ'
      refine ⟨_, ?_, g'.memory, rfl, by simpa [Nat.add_assoc] using hI', fun e he w hw => ?_⟩
      · rw [scope_expFrame]
        simp only [zero_add, List.cons_append, List.nil_append]
        rw [hg', bind_ok_eq]
        try rfl
      · have hx1 : expHitJ L bv ev t e [(`j, Expr.Scalar.integer ((0 : Int) + jj))] =
            expHit L bv ev t ⟨jj, hjl⟩ e := by
          simp [expHitJ, hjl]
        rw [hV' e he _ (hv' e he w hw), List.map_append, List.sum_append, List.map_singleton,
          List.sum_singleton, hx1, add_assoc])
    ⟨σ, rfl, by simpa using hσ, fun e he w hw => by simpa using hw⟩
  obtain ⟨σ', rfl, hσ', hv'⟩ := hI
  refine ⟨σ', hg, ?_, fun e he w hw => ?_⟩
  · have : (k + 1) * L.topK = k * L.topK + ([] ++ ((List.range L.topK).map fun (k : Nat) =>
        [(`j, Expr.Scalar.integer ((0 : Int) + k))])).length := by
      simp [Nat.succ_mul]
    rw [this]; exact hσ'
  · rw [hv' e he w hw, List.nil_append, expHitJ_sum]

/-- UNSIGNED helper. The increment of count `e` by a `DL:96` iteration with binding `b`. -/
def expHitI (L : LayoutParams) (bv ev : Int) (e : Nat) : List (Name × Expr.Scalar) → Int
  | [(_, .integer tv)] =>
    if h : tv.toNat < L.numTokens then ∑ j : Fin L.topK, expHit L bv ev ⟨tv.toNat, h⟩ j e else 0
  | _ => 0

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The expert segment with its counts** (round 20): `genK22_expSeg_ok`, and each count `e` grows
by the hits of every token the thread visits. -/
theorem genK22_expSeg_val (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {c : Worker}
    {lib : Ops.Library} {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame} {bv ev : Int}
    {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh)
    (h0 : ExpMem c g1 rsh tx ((L.stridedTokens tx).length * L.topK) 0 g1.memory) :
    ∃ g2, (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1) lib).run g1 = .ok g2 ∧
      g2 = { g1 with memory := g2.memory } ∧
      ExpMem c g1 rsh tx ((L.stridedTokens tx).length * L.topK)
        ((L.stridedTokens tx).length * L.topK) g2.memory ∧
      ∀ e < 4, ∀ w : Int, g1.memory.cell (rowCell rsh tx e) = .of .int w →
        g2.memory.cell (rowCell rsh tx e) =
          .of .int (w + ((L.stridedTokens tx).map fun t => ∑ j : Fin L.topK, expHit L bv ev t j e).sum) := by
  set M := (L.stridedTokens tx).length * L.topK
  have hplan := genK22_tokenLoop_plan L H.h256 H.htx (intBound g1) g1.fixed H.fi
    (by simp [intBound, eval_ident H.ltx, bind, Except.bind, pure, Except.pure])
    (by simp [intBound, eval_ident H.nt, bind, Except.bind, pure, Except.pure])
    (by simp [intBound, eval_ident H.th, bind, Except.bind, pure, Except.pure]) [expTopk]
  have hg1 : g1 = expFrame g1 g1.memory [] := rfl
  have hL : (stmtFx c expLoop lib).run g1 =
      (loopPlan g1 ⟨.serial, [tokenRange], [expTopk]⟩ >>= fun plan =>
        (Fx.iter (fun b => Fx.scope b (stmtsFx c [expTopk] lib)) plan).run g1) :=
    stmtFx_loop_run c lib rfl g1
  have hp : loopPlan g1 ⟨.serial, [tokenRange], [expTopk]⟩ = _ := hplan
  have h1 : ∀ (s : Statement) (f : Expr.Frame),
      (stmtsFx c [s] lib).run f = ((stmtFx c s lib).run f >>= fun g => .ok g) := fun _ _ => rfl
  rw [dl95C_take1_eq, h1, hL, hp, bind_ok_eq]
  obtain ⟨g, hg, hI⟩ := Fx.iter_ok_pre (fun b => Fx.scope b (stmtsFx c [expTopk] lib))
    (fun q g => ∃ σ', g = expFrame g1 σ' [] ∧ ExpMem c g1 rsh tx M (q.length * L.topK) σ' ∧
      ∀ e < 4, ∀ w : Int, g1.memory.cell (rowCell rsh tx e) = .of .int w →
        σ'.cell (rowCell rsh tx e) = .of .int (w + (q.map (expHitI L bv ev e)).sum))
    ((L.stridedTokens tx).map fun t => [(`i, Expr.Scalar.integer t.val)]) [] g1
    (fun x hx q g hq hg => by
      obtain ⟨t, -, rfl⟩ := List.mem_map.1 hx
      obtain ⟨σ', rfl, hσ', hv'⟩ := hg
      simp only [List.length_nil, List.length_map, zero_add] at hq
      obtain ⟨σ'', hr, hI', hV'⟩ := genK22_expTopk_val (lib := lib) H (k := q.length)
        (Nat.mul_le_mul_right _ hq) t hσ'
      refine ⟨_, ?_, σ'', rfl, by simpa using hI', fun e he w hw => ?_⟩
      · rw [scope_expFrame, List.append_nil, h1, hr, bind_ok_eq, bind_ok_eq]
        try rfl
      · have hx1 : expHitI L bv ev e [(`i, Expr.Scalar.integer t.val)] =
            ∑ j : Fin L.topK, expHit L bv ev t j e := by
          simp [expHitI, t.isLt]
        rw [hV' e he _ (hv' e he w hw), List.map_append, List.sum_append, List.map_singleton,
          List.sum_singleton, hx1, add_assoc])
    ⟨g1.memory, hg1, by simpa using h0, fun e he w hw => by simpa using hw⟩
  obtain ⟨σ', rfl, hσ', hv'⟩ := hI
  refine ⟨expFrame g1 σ' [], ?_, ?_, ?_, fun e he w hw => ?_⟩
  · rw [hg, bind_ok_eq]
  · rfl
  · simpa using hσ'
  · show σ'.cell _ = _
    rw [hv' e he w hw, List.nil_append, List.map_map]
    congr 3
    apply List.map_congr_left
    intro t _
    simp [expHitI, t.isLt]

/-- **The counts after the expert segment** (round 20): from zero counts, under
`K22ExpertCountBound`, count `[tx, e]` is the number of slots `(t, j)` of the thread's tokens
whose expert is `bv + e` inside `[bv, ev)`. -/
theorem genK22_expSeg_count (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {c : Worker}
    {lib : Ops.Library} {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame} {bv ev : Int}
    {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh)
    (hz : ∀ e < 4, g1.memory.cell (rowCell rsh tx e) = .of .int 0) (hB : K22ExpertCountBound L) :
    ∃ g2, (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1) lib).run g1 = .ok g2 ∧
      ∀ e < 4, g2.memory.cell (rowCell rsh tx e) =
        .of .int ((L.stridedTokens tx).map fun t => ∑ j : Fin L.topK, expHit L bv ev t j e).sum := by
  obtain ⟨g2, h, -, -, hv⟩ := genK22_expSeg_val cfg clearCfg H (expMem_zero hz hB)
  exact ⟨g2, h, fun e he => by rw [hv e he 0 (hz e he), zero_add]⟩

/-- **The generated counts are the hand model's stored values** (round 20): for a column inside
the CTA's expert range, the count of `genK22_expSeg_count` is `L.threadExpertCount bx tx col`, the
value the hand thread stores at `.expStore col` (`k22Next`). -/
theorem expHit_sum_threadExpertCount (L : LayoutParams) (bx tx col : Nat) {ev : Int}
    (hcol : ((L.expertBegin bx + col : Nat) : Int) < ev) :
    ((L.stridedTokens tx).map fun t => ∑ j : Fin L.topK, expHit L (L.expertBegin bx) ev t j col).sum =
      (L.threadExpertCount bx tx col : Int) := by
  rw [Layout.LayoutParams.threadExpertCount, Nat.cast_list_sum, List.map_map]
  congr 1
  apply List.map_congr_left
  intro t _
  simp only [Function.comp, Nat.cast_sum]
  apply Finset.sum_congr rfl
  intro j _
  unfold expHit
  by_cases hh : L.topkIdx t j = ((L.expertBegin bx + col : Nat) : Int)
  · rw [if_pos hh, if_pos ⟨by push_cast at hh; exact hh, by omega⟩]; simp
  · rw [if_neg hh, if_neg (fun h' => hh (by push_cast; exact h'.1))]; simp

/-- **The expert segment ends in the hand model's counts** (round 20). For a thread of an expert
CTA, from a `K22StartFrame` with the frame facts of `genK22C_expertBarrier_curSim_head`, when `L`
has `experts_per_sm = 4` and `num_experts = ne`: the head and the segment `DL:96–101` run, and
afterwards count `[tx, col]` holds `L.threadExpertCount bx tx col` for every column of the CTA's
expert range, the value the hand thread stores at `.expStore col`. -/
theorem genK22_expertSeg_handCounts (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (bx tx g : Nat) (c : Worker) (htx : tx < 256)
    (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) (hag : c.agent = .thread c.cta g tx)
    (htid : c.tid.isSome = Bool.true)
    (hst : c.storage `expert_begin_idx ≠ c.storage `expert_end_idx)
    (hsb : c.storage `expert_begin_idx ≠ c.storage `expert_idx)
    (hse : c.storage `expert_end_idx ≠ c.storage `expert_idx)
    (f : Expr.Frame) (hf : K22StartFrame f) {ne : Int}
    (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer ne))
    (hth : f.names.lookup `threads = some (.integer 256))
    (hnt : f.names.lookup `num_tokens = some (.integer L.numTokens))
    (hfi : f.fixed.contains `i = Bool.false) (hfj : f.fixed.contains `j = Bool.false)
    (htopk : K22TopkInput L rank f) (h256 : L.threads = 256) (hB : K22ExpertCountBound L)
    (hEPS : L.expertsPerSM = 4) (hNE : (L.numExperts : Int) = ne)
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne < 2^31) :
    ∃ g1, (stmtsFx c ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g1 ∧
      ∃ g2, (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run g1 = .ok g2 ∧
      ∀ col < L.expertCount bx,
        g2.memory.cell (rowCell (k22View c.storage c.cta c.tid expShAlloc [256, 4]) tx col) =
          .of .int (L.threadExpertCount bx tx col) := by
  obtain ⟨g1, h1, hb1, he1, -, -, hl1, hfx1, htx1, hsh1, hlb1, hle1, hz1, hm1⟩ :=
    genK22_lowHead8_ok cfg clearCfg htx c hctx hk hag htid hst f hf hbx heps hne ⟨by omega, hb⟩ hner
  have H := k22ExpLoopFrame_of_head (rank := rank) h256 htx hctx htid hsb hse hnt hth hfi hfj htopk
    hb1 he1 hl1 hfx1 htx1 hsh1 hlb1 hle1 hm1
  obtain ⟨g2, h2, hv⟩ := genK22_expSeg_count cfg clearCfg
    (lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan) H hz1 hB
  refine ⟨g1, h1, g2, h2, fun col hcol => ?_⟩
  have hbeg : ((L.expertBegin bx : Nat) : Int) = (bx : Int) * 4 := by
    simp [Layout.LayoutParams.expertBegin, hEPS]
  have hcnt : L.expertCount bx = min (bx * 4 + 4) L.numExperts - bx * 4 := by
    simp [Layout.LayoutParams.expertCount, Layout.LayoutParams.expertEnd,
      Layout.LayoutParams.expertBegin, hEPS]
  rw [hcnt] at hcol
  have hc4 : col < 4 := by
    have := lt_of_lt_of_le hcol (Nat.sub_le_sub_right (min_le_left _ _) _)
    omega
  have hcn : bx * 4 + col < L.numExperts := by
    have := lt_of_lt_of_le hcol (Nat.sub_le_sub_right (min_le_right _ _) _)
    omega
  have hlt : ((L.expertBegin bx + col : Nat) : Int) < min ((L.expertBegin bx : Int) + 4) ne := by
    rw [hbeg]; push_cast; rw [hbeg]
    exact lt_min (by omega) (by omega)
  rw [hv col hc4, ← hbeg, expHit_sum_threadExpertCount L bx tx col hlt]

/-! ### Round 21 (§33): the framed footprint of the expert segment `DL:96–101`

The expert segment's read and write sets, cell-exact, in the pattern of §16–§18 for the rank
segment. `k22ExpWx` is what it writes: the thread's `expert_idx` cell and the cells of its own
count row `[tx, e]` whose column the guard `DL:100` admits (`bv + e < ev`, `k22ExpRow`).
`k22ExpRx` is what it reads: thread-local cells, the input `topk_idx` and those row cells.
Statement by statement: `DL:98` (the allocation) reads and writes nothing; `DL:99` writes the
`expert_idx` cell and reads a `topk_idx` cell; the guard `DL:100` reads the three range scalars;
`DL:101` reads `expert_idx`, `expert_begin_idx` and the cell it writes (`genK22_expBody_fp`). The
loop headers read nothing (`planReads_expTopk`, `planReads_expLoop`), and `Fx.iter_fp` carries the
bounds through the iterations (`genK22_expTopk_fp`, `genK22_expSeg_fp`). With the soundness of the
footprints (`stmtsFx_sound_lib`), `genK22_expSeg_framed` is the segment's `Fx.Framed`: every cell
outside `k22ExpWx` keeps its value. `genK22_expSeg_occWrite` and `genK22_expSeg_occRead` are the
footprint clauses of the expert `OccSim` against the hand expert block `k22HandExpBlock` (the
`.expStore col` stores, `k22HandExpBlock_hys`). -/

/-- The cells of the thread's count row that the guard `DL:100` admits: column `e` with
`bv + e < ev`. -/
def k22ExpRow (rsh : Expr.Region) (tx : Nat) (bv ev : Int) : Set Addr :=
  {p | ∃ e : Nat, bv + e < ev ∧ p = rowCell rsh tx e}

/-- UNSIGNED helper. The cells the expert segment writes, cell-exact. -/
def k22ExpWx (c : Worker) (rsh : Expr.Region) (tx : Nat) (bv ev : Int) : Set Addr :=
  regionSet (k22Var c `expert_idx) ∪ k22ExpRow rsh tx bv ev

/-- The cells of the input `topk_idx` on `rank`. -/
def k22TopkCells (rank : Rank) : Set Addr :=
  {p | p.space = .global rank ∧ p.region = "topk_idx"}

/-- UNSIGNED helper. The cells the expert segment reads. -/
def k22ExpRx (rank : Rank) (rsh : Expr.Region) (tx : Nat) (bv ev : Int) : Set Addr :=
  localCells ∪ k22TopkCells rank ∪ k22ExpRow rsh tx bv ev

theorem k22Var_local (c : Worker) (n : Name) : regionSet (k22Var c n) ⊆ localCells :=
  fun _ hp => ⟨c.cta, c.tid.getD 0, hp.1⟩

theorem k22ExpWx_sub (c : Worker) (rsh : Expr.Region) (tx : Nat) (bv ev : Int) :
    k22ExpWx c rsh tx bv ev ⊆ k22ExpW c rsh := by
  rintro p (hp | ⟨e, -, rfl⟩)
  · exact .inr hp
  · exact .inl (rowCell_mem rsh tx e)

/-- UNSIGNED helper. In the segment's start frame the range scalars `expert_begin_idx` and
`expert_end_idx` are bound to thread-local regions. -/
def K22ExpLocal (g1 : Expr.Frame) : Prop :=
  ∀ n r, (n = `expert_begin_idx ∨ n = `expert_end_idx) → g1.names.lookup n = some (.region r) →
    regionSet r ⊆ localCells

/-- `sc n` reads inside the region bound to `n`. -/
theorem sc_reads_lookup {f : Expr.Frame} {n : Name} {r : Expr.Region}
    (hl : f.names.lookup n = some (.region r)) : Expr.evalReads f (sc n) ⊆ regionSet r := by
  intro p hp
  have hp2 : p ∈ Expr.indexCell f n [.atIndex (.integer 0)] := by
    simpa [sc, Expr.evalReads, Expr.indexReads] using hp
  obtain ⟨r', hl', hp'⟩ := indexCell_region hp2
  rw [hl] at hl'
  cases hl'
  exact hp'

theorem stmtsFx_cons_fp (c : Worker) (lib : Ops.Library) {s : Statement} {ss : List Statement}
    {f g : Expr.Frame} (h : (stmtFx c s lib).run f = .ok g) :
    (stmtsFx c (s :: ss) lib).writes f = (stmtFx c s lib).writes f ∪ (stmtsFx c ss lib).writes g ∧
      (stmtsFx c (s :: ss) lib).reads f = (stmtFx c s lib).reads f ∪ (stmtsFx c ss lib).reads g := by
  refine ⟨?_, ?_⟩ <;> simp only [stmtsFx, Fx.seq, h]

/-- A one-statement list has the statement's footprint. -/
theorem stmtsFx_single_fp (c : Worker) (lib : Ops.Library) (s : Statement) (f : Expr.Frame) :
    (stmtsFx c [s] lib).writes f = (stmtFx c s lib).writes f ∧
      (stmtsFx c [s] lib).reads f = (stmtFx c s lib).reads f := by
  simp only [stmtsFx, Fx.seq, Fx.ok]
  constructor <;> (split <;> simp)

/-- A branch's footprint is its guard's reads and the footprint of the arm the guard selects. -/
theorem stmtFx_branch_fp (c : Worker) (lib : Ops.Library) {cond : Value} {yes no : List Statement}
    {f : Expr.Frame} {b : Bool} (h : Expr.eval f cond = .ok (.boolean b)) :
    (stmtFx c (.branch cond yes no) lib).writes f =
        (if b then stmtsFx c yes lib else stmtsFx c no lib).writes f ∧
      (stmtFx c (.branch cond yes no) lib).reads f =
        Expr.evalReads f cond ∪ (if b then stmtsFx c yes lib else stmtsFx c no lib).reads f := by
  refine ⟨?_, ?_⟩ <;> simp only [stmtFx, Fx.cond, h]

/-- A serial loop's footprint is its header's reads and its plan's iterations. -/
theorem stmtFx_loop_fp (c : Worker) (lib : Ops.Library) {bs : List Name} {it : Name}
    {args : List Argument} {code : List Statement} {l : LoopForm}
    (hl : (Statement.loop bs it args code).loopForm = .ok l) {f : Expr.Frame}
    {plan : List (List (Name × Expr.Scalar))} (hp : loopPlan f l = .ok plan) :
    (stmtFx c (.loop bs it args code) lib).writes f =
        (Fx.iter (fun b => Fx.scope b (stmtsFx c code lib)) plan).writes f ∧
      (stmtFx c (.loop bs it args code) lib).reads f =
        planReads f l ∪ (Fx.iter (fun b => Fx.scope b (stmtsFx c code lib)) plan).reads f := by
  refine ⟨?_, ?_⟩ <;> simp only [stmtFx, hl, Fx.cond, hp]

theorem scope_expFrame_fp (body : Fx) (g1 : Expr.Frame) (σ : DistState)
    (b bs : List (Name × Expr.Scalar)) :
    (Fx.scope b body).writes (expFrame g1 σ bs) = body.writes (expFrame g1 σ (b ++ bs)) ∧
      (Fx.scope b body).reads (expFrame g1 σ bs) = body.reads (expFrame g1 σ (b ++ bs)) := by
  refine ⟨?_, ?_⟩ <;> simp only [Fx.scope, expFrame, List.append_assoc, List.map_append]

/-- **The iteration rule of the footprint.** If every step on an element with `P`, from a frame
with the invariant `I`, writes inside `W`, reads inside `R` and keeps `I` when it succeeds, so do
the iterations. -/
theorem Fx.iter_fp {β : Type} (k : β → Fx) (I : Expr.Frame → Prop) (P : β → Prop) (W R : Set Addr)
    (hk : ∀ x, P x → ∀ f, I f →
      (k x).writes f ⊆ W ∧ (k x).reads f ⊆ R ∧ ∀ g, (k x).run f = .ok g → I g) :
    ∀ (xs : List β), (∀ x ∈ xs, P x) → ∀ (f : Expr.Frame), I f →
      (Fx.iter k xs).writes f ⊆ W ∧ (Fx.iter k xs).reads f ⊆ R
  | [], _, _, _ => ⟨fun _ h => h.elim, fun _ h => h.elim⟩
  | x :: xs, hP, f, hf => by
    obtain ⟨hw, hr, hg⟩ := hk x (hP x (by simp)) f hf
    have ih := Fx.iter_fp k I P W R hk xs (fun y hy => hP y (by simp [hy]))
    cases hrun : (k x).run f with
    | error e =>
      simp only [Fx.iter, Fx.seq, hrun, Set.union_empty]
      exact ⟨hw, hr⟩
    | ok g =>
      obtain ⟨hw', hr'⟩ := ih g (hg g hrun)
      simp only [Fx.iter, Fx.seq, hrun]
      exact ⟨Set.union_subset hw hw', Set.union_subset hr hr'⟩

/-- `DL:98`, the allocation of `expert_idx`. -/
def expAlloc : Statement := .assign (.variable `expert_idx) (.call `T.alloc_var [.pos (.string "int32")])

/-- `DL:99`, `expert_idx[0] = topk_idx[i, j]`. -/
def expRead : Statement :=
  .assign (.index `expert_idx [.atIndex (.integer 0)])
    (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)])

/-- `DL:100–101`, the guarded increment. -/
def expGuard : Statement := .branch guard100 [dl101] []

theorem expBody_eq : expBody = [expAlloc, expRead, expGuard] := rfl

/-- **The footprint of one `DL:97` iteration** (`DL:98–101`), for token `t` and slot `j`, from a
frame whose memory outside `k22ExpW` is the start frame's: it writes inside `k22ExpWx` and reads
inside `k22ExpRx`. -/
theorem genK22_expBody_fp {c : Worker} {lib : Ops.Library} {L : LayoutParams} {rank : Rank}
    {tx : Nat} {g1 : Expr.Frame} {bv ev : Int} {rsh : Expr.Region}
    (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh) (hloc : K22ExpLocal g1)
    (t : Fin L.numTokens) (j : Fin L.topK) {σ : DistState}
    (hσ : ∀ p, p ∉ k22ExpW c rsh → σ.cell p = g1.memory.cell p) :
    (stmtsFx c expBody lib).writes (expFrame g1 σ [(`j, .integer j.val), (`i, .integer t.val)]) ⊆
        k22ExpWx c rsh tx bv ev ∧
      (stmtsFx c expBody lib).reads (expFrame g1 σ [(`j, .integer j.val), (`i, .integer t.val)]) ⊆
        k22ExpRx rank rsh tx bv ev := by
  let f0 := expFrame g1 σ [(`j, .integer j.val), (`i, .integer t.val)]
  obtain ⟨f1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok c lib H.tid `expert_idx H.alloc f0
  have e1' : (stmtFx c expAlloc lib).run f0 = .ok f1 := e1
  have hl1 : f1.names.lookup `expert_idx = some (.region (k22Var c `expert_idx)) := by
    rw [hn1]; simp [List.lookup]
  have hg : ∀ n, (n == `expert_idx) = Bool.false → (n == `j) = Bool.false → (n == `i) = Bool.false →
      f1.names.lookup n = g1.names.lookup n := by
    intro n h1 h2 h3
    rw [hn1, lookup_cons_ne h1]
    show ((`j, _) :: (`i, _) :: g1.names).lookup n = _
    rw [lookup_cons_ne h2, lookup_cons_ne h3]
  have hin : K22TopkInput L rank f1 :=
    H.topk.congr (hg _ (by decide) (by decide) (by decide)) (hg _ (by decide) (by decide) (by decide))
      (fun o => by rw [hm1]; exact hσ _ (H.topkOut o))
  have hi : f1.names.lookup `i = some (.integer t.val) := by
    rw [hn1, lookup_cons_ne (by decide)]
    show ((`j, _) :: (`i, _) :: g1.names).lookup `i = _
    rw [lookup_cons_ne (by decide)]; simp [List.lookup]
  have hj : f1.names.lookup `j = some (.integer j.val) := by
    rw [hn1, lookup_cons_ne (by decide)]
    show ((`j, _) :: (`i, _) :: g1.names).lookup `j = _
    simp [List.lookup]
  -- `DL:98` reads and writes nothing
  have w1 : (stmtFx c expAlloc lib).writes f0 = ∅ ∧ (stmtFx c expAlloc lib).reads f0 = ∅ := by
    refine ⟨?_, ?_⟩ <;> simp only [expAlloc, stmtFx, H.alloc, allocFx]
  -- `DL:99` writes the `expert_idx` cell and reads a `topk_idx` cell
  obtain ⟨⟨rt, hlt, hbt, -⟩, -⟩ := H.topk
  have hlt1 : f1.names.lookup `topk_idx = some (.region rt) :=
    (hg _ (by decide) (by decide) (by decide)).trans hlt
  have w2 : (stmtFx c expRead lib).writes f1 ⊆ k22ExpWx c rsh tx bv ev := by
    intro p hp
    simp only [expRead, stmtFx, stepFx, Expr.stepWrites] at hp
    obtain ⟨r, hr, hp⟩ := indexCell_region hp
    rw [hl1] at hr
    cases hr
    exact .inl hp
  have r2 : (stmtFx c expRead lib).reads f1 ⊆ k22ExpRx rank rsh tx bv ev := by
    intro p hp
    simp only [expRead, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads,
      Set.union_empty, Set.empty_union] at hp
    obtain ⟨r, hr, hp⟩ := indexCell_region hp
    rw [hlt1] at hr
    cases hr
    exact .inl (.inr ⟨hp.1.trans (by rw [hbt]), hp.2.trans (by rw [hbt])⟩)
  obtain ⟨f2, e2s⟩ := step_sc_store64_ok hl1 rfl rfl rfl (eval_topk_read hin t j hi hj)
  obtain ⟨hn2, hv2⟩ := genK22_dl133_value hin t j hi hj hl1 rfl rfl rfl e2s
  have mem2 := step_store_frame hl1 e2s
  have hfl2 : f2.floats = g1.floats := by rw [(step_fields e2s).2, hfl1]; rfl
  have hout2 : ∀ p, p ∉ k22ExpW c rsh → f2.memory.cell p = g1.memory.cell p := by
    intro p hp
    rw [mem2 p (fun h => hp (Or.inr h)), hm1]
    exact hσ p hp
  have e2 : (stmtFx c expRead lib).run f1 = .ok f2 := by
    simp only [expRead, stmtFx, stepFx]; exact e2s
  obtain ⟨rb, hlb, hWb⟩ := H.lbeg
  obtain ⟨re, hle, hWe⟩ := H.lend
  have hlb2 : f2.names.lookup `expert_begin_idx = some (.region rb) := by
    rw [hn2, hg _ (by decide) (by decide) (by decide)]; exact hlb
  have hle2 : f2.names.lookup `expert_end_idx = some (.region re) := by
    rw [hn2, hg _ (by decide) (by decide) (by decide)]; exact hle
  have hli2 : f2.names.lookup `expert_idx = some (.region (k22Var c `expert_idx)) := by
    rw [hn2]; exact hl1
  have hb2 : Expr.eval f2 (sc `expert_begin_idx) = .ok (.integer bv) := by
    rw [eval_sc_stable hlb hWb (by rw [hn2]; exact hg _ (by decide) (by decide) (by decide)) hfl2 hout2]
    exact H.vb
  have he2 : Expr.eval f2 (sc `expert_end_idx) = .ok (.integer ev) := by
    rw [eval_sc_stable hle hWe (by rw [hn2]; exact hg _ (by decide) (by decide) (by decide)) hfl2 hout2]
    exact H.ve
  have hgd := eval_and_bool (eval_le_int hb2 hv2) (eval_lt_int hv2 he2)
  have rb' : Expr.evalReads f2 (sc `expert_begin_idx) ⊆ k22ExpRx rank rsh tx bv ev :=
    fun p hp => .inl (.inl (hloc _ _ (.inl rfl) hlb (sc_reads_lookup hlb2 hp)))
  have re' : Expr.evalReads f2 (sc `expert_end_idx) ⊆ k22ExpRx rank rsh tx bv ev :=
    fun p hp => .inl (.inl (hloc _ _ (.inr rfl) hle (sc_reads_lookup hle2 hp)))
  have ri' : Expr.evalReads f2 (sc `expert_idx) ⊆ k22ExpRx rank rsh tx bv ev :=
    fun p hp => .inl (.inl (k22Var_local c _ (sc_reads_lookup hli2 hp)))
  -- the guard `DL:100` reads the three range scalars
  have hgr : Expr.evalReads f2 guard100 ⊆ k22ExpRx rank rsh tx bv ev := by
    simp only [guard100, Expr.evalReads]
    exact Set.union_subset (Set.union_subset rb' ri') (Set.union_subset ri' re')
  set V := L.topkIdx t j
  -- `DL:100–101`
  have w3r3 : (stmtFx c expGuard lib).writes f2 ⊆ k22ExpWx c rsh tx bv ev ∧
      (stmtFx c expGuard lib).reads f2 ⊆ k22ExpRx rank rsh tx bv ev := by
    obtain ⟨hw, hr⟩ := stmtFx_branch_fp (cond := guard100) (yes := [dl101]) (no := []) c lib hgd
    simp only [expGuard]
    rw [hw, hr]
    by_cases hG : bv ≤ V ∧ V < ev
    · rw [show (decide (bv ≤ V) && decide (V < ev)) = Bool.true by simp [hG.1, hG.2], if_pos rfl]
      obtain ⟨hw1, hr1⟩ := stmtsFx_single_fp c lib dl101 f2
      rw [hw1, hr1]
      have hcol : Expr.eval f2 (.binary .sub (sc `expert_idx) (sc `expert_begin_idx)) =
          .ok (.integer ((V - bv).toNat : Nat)) := by
        rw [Int.toNat_of_nonneg (by omega)]
        exact eval_sub_int hv2 hb2 ⟨by omega, by have := H.range; omega⟩
      have hcol4 : (V - bv).toNat < 4 := by have := H.range; omega
      have hsh2 : f2.names.lookup `tokens_per_expert_per_thread = some (.region rsh) := by
        rw [hn2, hg _ (by decide) (by decide) (by decide)]; exact H.sh
      have htx2 : Expr.eval f2 (.ident `tx) = .ok (.integer tx) := by
        apply eval_ident; rw [hn2, hg _ (by decide) (by decide) (by decide)]; exact H.ltx
      have hcell : Expr.indexCell f2 `tokens_per_expert_per_thread
          [.atIndex (.ident `tx), .atIndex (.binary .sub (sc `expert_idx) (sc `expert_begin_idx))] =
          {rowCell rsh tx (V - bv).toNat} :=
        indexCell_two f2 _ _ _ rsh 256 4 tx _ hsh2 H.shax htx2 hcol H.htx hcol4
      have hrow : rowCell rsh tx (V - bv).toNat ∈ k22ExpRow rsh tx bv ev :=
        ⟨(V - bv).toNat, by rw [Int.toNat_of_nonneg (by omega)]; omega, rfl⟩
      refine ⟨?_, Set.union_subset hgr ?_⟩
      · intro p hp
        simp only [dl101, stmtFx, stepFx, Expr.stepWrites, hcell, Set.mem_singleton_iff] at hp
        subst hp
        exact .inr hrow
      · intro p hp
        simp only [dl101, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads, hcell,
          Set.union_empty, Set.empty_union, Set.mem_union, Set.mem_singleton_iff] at hp
        rcases hp with (hp | hp) | rfl
        · exact ri' hp
        · exact rb' hp
        · exact .inr hrow
    · have hF : (decide (bv ≤ V) && decide (V < ev)) = Bool.false := by
        by_cases h1 : bv ≤ V
        · have h2 : ¬ V < ev := fun h2 => hG ⟨h1, h2⟩
          simp [h1, h2]
        · simp [h1]
      rw [hF, if_neg Bool.false_ne_true]
      exact ⟨fun _ h => h.elim, Set.union_subset hgr fun _ h => h.elim⟩
  have c1 := stmtsFx_cons_fp (ss := [expRead, expGuard]) c lib e1'
  have c2 := stmtsFx_cons_fp (ss := [expGuard]) c lib e2
  obtain ⟨hw3, hr3⟩ := stmtsFx_single_fp c lib expGuard f2
  rw [expBody_eq, c1.1, c1.2, c2.1, c2.2, hw3, hr3, w1.1, w1.2]
  exact ⟨Set.union_subset (Set.empty_subset _) (Set.union_subset w2 w3r3.1),
    Set.union_subset (Set.empty_subset _) (Set.union_subset r2 w3r3.2)⟩

theorem planReads_expTopk (f : Expr.Frame) :
    planReads f ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], expBody⟩ = ∅ := by
  ext p; simp [planReads, loopValues, Expr.evalReads]

theorem planReads_expLoop (f : Expr.Frame) :
    planReads f ⟨.serial, [tokenRange], [expTopk]⟩ = ∅ := by
  ext p; simp [planReads, loopValues, tokenRange, Expr.evalReads]

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The footprint of the `DL:97` loop** for token `t`, from a frame whose memory outside
`k22ExpW` is the start frame's. -/
theorem genK22_expTopk_fp {c : Worker} {plan : Ops.FillPlan} {L : LayoutParams} {rank : Rank}
    {tx : Nat} {g1 : Expr.Frame} {bv ev : Int} {rsh : Expr.Region}
    (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh) (hloc : K22ExpLocal g1) (ha : AllocsScoped c)
    (t : Fin L.numTokens) {σ : DistState}
    (hσ : ∀ p, p ∉ k22ExpW c rsh → σ.cell p = g1.memory.cell p) :
    (stmtFx c expTopk (Ops.threadLibraryAt c.mode c.support c.rounding plan)).writes
        (expFrame g1 σ [(`i, .integer t.val)]) ⊆ k22ExpWx c rsh tx bv ev ∧
      (stmtFx c expTopk (Ops.threadLibraryAt c.mode c.support c.rounding plan)).reads
        (expFrame g1 σ [(`i, .integer t.val)]) ⊆ k22ExpRx rank rsh tx bv ev := by
  set lib := Ops.threadLibraryAt c.mode c.support c.rounding plan
  have hS := stmtsFx_sound_lib c (contractsSoundAt_threadLibraryAt c plan) ha expBody
  set f := expFrame g1 σ [(`i, Expr.Scalar.integer t.val)] with hfdef
  have hK : f.names.lookup `num_topk = some (.integer L.topK) := by
    show ((`i, _) :: g1.names).lookup _ = _
    rw [lookup_cons_ne (by decide)]; exact H.topk.2.1
  have h0 : intBound f (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hKb : intBound f (.ident `num_topk) = .ok L.topK := by
    simp [intBound, eval_ident hK, bind, Except.bind, pure, Except.pure]
  have h1 : intBound f (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hjf : f.fixed.contains `j = Bool.false := by
    show (`i :: g1.fixed).contains `j = _
    simpa using H.fj
  have hplan : loopPlan f ⟨.serial, [⟨`j, .integer 0, .ident `num_topk, .integer 1⟩], expBody⟩ =
      .ok ((List.range L.topK).map fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hjf h0 hKb h1 expBody]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  obtain ⟨hw, hr⟩ := stmtFx_loop_fp c lib (args := [.pos (.ident `num_topk)]) (bs := [`j])
    (it := `T.serial) (code := expBody) rfl hplan
  show (stmtFx c (.loop [`j] `T.serial [.pos (.ident `num_topk)] expBody) lib).writes f ⊆ _ ∧
    (stmtFx c (.loop [`j] `T.serial [.pos (.ident `num_topk)] expBody) lib).reads f ⊆ _
  rw [hw, hr, planReads_expTopk, Set.empty_union]
  refine Fx.iter_fp (fun b => Fx.scope b (stmtsFx c expBody lib))
    (fun g => ∃ σ', g = expFrame g1 σ' [(`i, .integer t.val)] ∧
      ∀ p, p ∉ k22ExpW c rsh → σ'.cell p = g1.memory.cell p)
    (fun b => ∃ jj : Fin L.topK, b = [(`j, Expr.Scalar.integer ((0 : Int) + jj.val))]) _ _
    (fun x hx g hg => ?_)
    ((List.range L.topK).map fun (k : Nat) => [(`j, Expr.Scalar.integer ((0 : Int) + k))])
    (fun b hb => by
      obtain ⟨jj, hjj, rfl⟩ := List.mem_map.1 hb
      exact ⟨⟨jj, List.mem_range.1 hjj⟩, rfl⟩) f ⟨σ, rfl, hσ⟩
  obtain ⟨jj, rfl⟩ := hx
  obtain ⟨σ', rfl, hσ'⟩ := hg
  obtain ⟨hw', hr'⟩ := scope_expFrame_fp (stmtsFx c expBody lib) g1 σ'
    [(`j, Expr.Scalar.integer ((0 : Int) + jj.val))] [(`i, .integer t.val)]
  have hfp := genK22_expBody_fp (lib := lib) H hloc t jj hσ'
  simp only [zero_add, List.cons_append, List.nil_append] at hw' hr'
  beta_reduce
  simp only [zero_add]
  refine ⟨by rw [hw']; exact hfp.1, by rw [hr']; exact hfp.2, fun g hg => ?_⟩
  rw [scope_expFrame] at hg
  obtain ⟨after, hafter, hg⟩ := Expr.bind_ok hg
  cases hg
  simp only [List.cons_append, List.nil_append] at hafter
  refine ⟨after.memory, rfl, fun p hp => ?_⟩
  rw [hS.frame _ _ hafter p (fun h => hp (k22ExpWx_sub c rsh tx bv ev (hfp.1 h)))]
  exact hσ' p hp

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The footprint of the expert segment `DL:96–101`**, from a frame that is the start frame `g1`
with memory equal to `g1`'s outside `k22ExpW`: it writes inside `k22ExpWx` and reads inside
`k22ExpRx`. -/
theorem genK22_expSeg_fp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {c : Worker}
    {plan : Ops.FillPlan} {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame}
    {bv ev : Int} {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh)
    (hloc : K22ExpLocal g1) (ha : AllocsScoped c) {σ : DistState}
    (hσ : ∀ p, p ∉ k22ExpW c rsh → σ.cell p = g1.memory.cell p) :
    (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding plan)).writes (expFrame g1 σ []) ⊆
        k22ExpWx c rsh tx bv ev ∧
      (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding plan)).reads (expFrame g1 σ []) ⊆
        k22ExpRx rank rsh tx bv ev := by
  set lib := Ops.threadLibraryAt c.mode c.support c.rounding plan
  have hS := stmtsFx_sound_lib c (contractsSoundAt_threadLibraryAt c plan) ha [expTopk]
  set f := expFrame g1 σ [] with hfdef
  have hltx : f.names.lookup `tx = some (.integer tx) := H.ltx
  have hlnt : f.names.lookup `num_tokens = some (.integer L.numTokens) := H.nt
  have hlth : f.names.lookup `threads = some (.integer 256) := H.th
  have hplan := genK22_tokenLoop_plan L H.h256 H.htx (intBound f) f.fixed (by simpa [f, expFrame] using H.fi)
    (by simp [intBound, eval_ident hltx, bind, Except.bind, pure, Except.pure])
    (by simp [intBound, eval_ident hlnt, bind, Except.bind, pure, Except.pure])
    (by simp [intBound, eval_ident hlth, bind, Except.bind, pure, Except.pure]) [expTopk]
  have hp : loopPlan f ⟨.serial, [tokenRange], [expTopk]⟩ = _ := hplan
  rw [dl95C_take1_eq]
  obtain ⟨hw1, hr1⟩ := stmtsFx_single_fp c lib expLoop f
  obtain ⟨hw, hr⟩ := stmtFx_loop_fp c lib (l := ⟨.serial, [tokenRange], [expTopk]⟩) (bs := [`i]) (it := `T.serial)
    (args := [.pos (.ident `tx), .pos (.ident `num_tokens), .pos (.ident `threads)])
    (code := [expTopk]) rfl hp
  rw [hw1, hr1]
  show (stmtFx c (.loop [`i] `T.serial [.pos (.ident `tx), .pos (.ident `num_tokens),
      .pos (.ident `threads)] [expTopk]) lib).writes f ⊆ _ ∧
    (stmtFx c (.loop [`i] `T.serial [.pos (.ident `tx), .pos (.ident `num_tokens),
      .pos (.ident `threads)] [expTopk]) lib).reads f ⊆ _
  rw [hw, hr, planReads_expLoop, Set.empty_union]
  refine Fx.iter_fp (fun b => Fx.scope b (stmtsFx c [expTopk] lib))
    (fun g => ∃ σ', g = expFrame g1 σ' [] ∧ ∀ p, p ∉ k22ExpW c rsh → σ'.cell p = g1.memory.cell p)
    (fun b => ∃ t : Fin L.numTokens, b = [(`i, Expr.Scalar.integer t.val)]) _ _
    (fun x hx g hg => ?_)
    ((L.stridedTokens tx).map fun t => [(`i, Expr.Scalar.integer t.val)])
    (fun b hb => by
      obtain ⟨t, -, rfl⟩ := List.mem_map.1 hb
      exact ⟨t, rfl⟩) f ⟨σ, rfl, hσ⟩
  obtain ⟨t, rfl⟩ := hx
  obtain ⟨σ', rfl, hσ'⟩ := hg
  obtain ⟨hw', hr'⟩ := scope_expFrame_fp (stmtsFx c [expTopk] lib) g1 σ' [(`i, .integer t.val)] []
  obtain ⟨hw2, hr2⟩ := stmtsFx_single_fp c lib expTopk (expFrame g1 σ' [(`i, .integer t.val)])
  have hfp := genK22_expTopk_fp (plan := plan) H hloc ha t hσ'
  simp only [List.append_nil] at hw' hr'
  refine ⟨by rw [hw', hw2]; exact hfp.1, by rw [hr', hr2]; exact hfp.2, fun g hg => ?_⟩
  rw [scope_expFrame] at hg
  obtain ⟨after, hafter, hg⟩ := Expr.bind_ok hg
  cases hg
  simp only [List.append_nil] at hafter
  refine ⟨after.memory, rfl, fun p hp => ?_⟩
  rw [hS.frame _ _ hafter p (fun h => hp (k22ExpWx_sub c rsh tx bv ev (by rw [hw2] at h; exact hfp.1 h)))]
  exact hσ' p hp

/-- UNSIGNED helper. The frames the expert segment's footprint covers: the start frame `g1` with a
memory equal to `g1`'s outside `k22ExpW`. -/
def K22ExpSegInv (c : Worker) (g1 : Expr.Frame) (rsh : Expr.Region) (f : Expr.Frame) : Prop :=
  ∃ σ, f = expFrame g1 σ [] ∧ ∀ p, p ∉ k22ExpW c rsh → σ.cell p = g1.memory.cell p

/-- **The expert segment `DL:96–101`, framed and cell-exact** (round 21). From every frame of
`K22ExpSegInv`, the segment writes only inside `k22ExpWx` (the thread's `expert_idx` cell and the
admitted cells of its count row), reads only inside `k22ExpRx` (thread-local cells, `topk_idx` and
those row cells), leaves every cell outside `k22ExpWx` unchanged and keeps the invariant. -/
theorem genK22_expSeg_framed (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {c : Worker}
    (plan : Ops.FillPlan) {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame}
    {bv ev : Int} {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh)
    (hloc : K22ExpLocal g1) (ha : AllocsScoped c) :
    Fx.Framed (K22ExpSegInv c g1 rsh) (k22ExpWx c rsh tx bv ev) (k22ExpRx rank rsh tx bv ev)
      (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  rintro f ⟨σ, rfl, hσ⟩
  obtain ⟨hw, hr⟩ := genK22_expSeg_fp cfg clearCfg (plan := plan) H hloc ha hσ
  have hS := stmtsFx_sound_lib c (contractsSoundAt_threadLibraryAt c plan) ha
    ((armOf (dl95C cfg clearCfg)).take 1)
  refine ⟨hw, hr, fun g hg => ?_⟩
  have hfr : ∀ p, p ∉ k22ExpWx c rsh tx bv ev → g.memory.cell p = (expFrame g1 σ []).memory.cell p :=
    fun p hp => hS.frame _ g hg p fun h => hp (hw h)
  refine ⟨⟨g.memory, ?_, fun p hp =>
    (hfr p fun h => hp (k22ExpWx_sub c rsh tx bv ev h)).trans (hσ p hp)⟩, hfr⟩
  rw [dl95C_take1_eq] at hg
  obtain ⟨g', h1, h2⟩ := Expr.bind_ok hg
  cases h2
  obtain ⟨hn, hfx, hfl⟩ := loop_fields c _ h1
  cases g
  simp only [expFrame, List.nil_append, List.map_nil] at hn hfx hfl ⊢
  subst hn hfx hfl
  rfl

/-- The expert-block PCs of the hand thread. -/
def isExpStorePC : K22PC → Bool
  | .expStore _ => Bool.true
  | _ => Bool.false

/-- UNSIGNED. The hand thread's emissions from an expert-block PC by `k22Next`, for at most `n`
steps. It stops at the first PC outside the block. -/
noncomputable def k22HandExpRun (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    Nat → K22PC → List Emission
  | 0, _ => []
  | n + 1, pc =>
    if isExpStorePC pc then
      match Layout.k22Next L rank cfg bx tx pc with
      | .emitGroup e _ k => e :: k22HandExpRun L rank cfg bx tx n (k [])
      | .finish => []
    else []

/-- From `expStore col`, with enough steps, the hand thread stores `shExpertAddr rank bx tx c'`
for every `c'` from `col` below `expertCount`. -/
theorem k22HandExpRun_store (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    ∀ (n col c' : Nat), L.expertCount bx ≤ n + col → col ≤ c' → c' < L.expertCount bx →
      ∃ e ∈ k22HandExpRun L rank cfg bx tx n (.expStore col),
        e.event = .access .store (Layout.shExpertAddr rank bx tx c') .plain
  | 0, col, c', hn, hc, hc' => absurd hn (by omega)
  | n + 1, col, c', hn, hc, hc' => by
    simp only [k22HandExpRun, isExpStorePC, if_true, Layout.k22Next]
    by_cases h : c' = col
    · subst h
      exact ⟨_, List.mem_cons_self .., rfl⟩
    · have h1 : col + 1 < L.expertCount bx := by omega
      obtain ⟨e, he, hev⟩ := k22HandExpRun_store L rank cfg bx tx n (col + 1) c' (by omega) (by omega) hc'
      refine ⟨e, List.mem_cons_of_mem _ ?_, hev⟩
      simpa [h1] using he

/-- UNSIGNED. The hand expert block of thread `(bx, tx)` as occurrences of program agent `a`. -/
noncomputable def k22HandExpBlock (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (a : Agent) : List Occurrence :=
  (k22HandExpRun L rank cfg bx tx (L.expertCount bx) (k22StartPC L bx tx)).map (Occurrence.issued a)

/-- **The hand expert block stores every count of the thread's row** (`.expStore col`). -/
theorem k22HandExpBlock_hys (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (a : Agent) (hbx : bx < L.smBegin) :
    ∀ col < L.expertCount bx, ∃ y ∈ k22HandExpBlock L rank cfg bx tx a,
      y.access (Layout.shExpertAddr rank bx tx col) .store .plain := by
  intro col hcol
  have hs : k22StartPC L bx tx = .expStore 0 := by simp [k22StartPC, hbx]
  obtain ⟨e, he, hev⟩ :=
    k22HandExpRun_store L rank cfg bx tx (L.expertCount bx) 0 col (by omega) (Nat.zero_le _) hcol
  refine ⟨.issued a e, List.mem_map.2 ⟨e, by rw [hs]; exact he, rfl⟩, ?_⟩
  simp [Occurrence.access, hev, Event.accesses]

theorem k22φ_shExp (L : LayoutParams) (rank : Rank) (bx tx col : Nat) :
    k22φ L (Layout.shExpertAddr rank bx tx col) =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", tx * 4 + col⟩ := by
  simp [k22φ, k22Width, Layout.shExpertAddr]

/-- On the offset-0 counts view of CTA `bx`, cell `[tx, e]` is the `k22φ` image of the hand cell
`shExpertAddr rank bx tx e`. -/
theorem rowCell_shExp {rsh : Expr.Region} {rank : Rank} {bx : Nat}
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (L : LayoutParams) (tx e : Nat) :
    rowCell rsh tx e = k22φ L (Layout.shExpertAddr rank bx tx e) := by
  rw [k22φ_shExp]
  simp [rowCell, hbase]

/-- **`OccSim`'s write clause for the expert segment** (round 21). On the offset-0 counts view of
CTA `bx`, when every column the guard admits is inside the CTA's expert range and the hand block
`ys` stores every count of the row, every cell the segment writes from its start frame `g1` is extra
(the thread's `expert_idx` cell) or the `k22φ` image of a hand store. -/
theorem genK22_expSeg_occWrite (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {c : Worker}
    (plan : Ops.FillPlan) {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame}
    {bv ev : Int} {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh)
    (hloc : K22ExpLocal g1) (ha : AllocsScoped c) {bx : Nat}
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (hrange : ∀ e : Nat, bv + e < ev → e < L.expertCount bx) (ys : List Occurrence)
    (hys : ∀ col < L.expertCount bx, ∃ y ∈ ys, y.access (Layout.shExpertAddr rank bx tx col) .store .plain)
    (cleared : Set Addr) (seen off : Nat) :
    ∀ p ∈ (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding plan)).writes g1,
      p ∈ k22Extra L rank ∨ (ys = [] ∧ seen < 2 * off ∧ p ∈ cleared) ∨
        ∃ q, p = k22φ L q ∧ ∃ y ∈ ys, y.access q .store .plain := by
  intro p hp
  rcases (genK22_expSeg_fp cfg clearCfg (plan := plan) H hloc ha (σ := g1.memory)
      (fun _ _ => rfl)).1 hp with hp | ⟨e, he, rfl⟩
  · exact .inl (local_mem_k22Extra L rank (k22Var_local c _ hp))
  · exact .inr (.inr ⟨_, rowCell_shExp hbase L tx e, hys e (hrange e he)⟩)

/-- **`OccSim`'s read clause for the expert segment** (round 21), under the premises of
`genK22_expSeg_occWrite`: every cell the segment reads from `g1` is extra (thread-local or
`topk_idx`) or the `k22φ` image of a hand store (relaxation 1: `DL:101` reads the cell it
writes). -/
theorem genK22_expSeg_occRead (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) {c : Worker}
    (plan : Ops.FillPlan) {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame}
    {bv ev : Int} {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh)
    (hloc : K22ExpLocal g1) (ha : AllocsScoped c) {bx : Nat}
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (hrange : ∀ e : Nat, bv + e < ev → e < L.expertCount bx) (ys : List Occurrence)
    (hys : ∀ col < L.expertCount bx, ∃ y ∈ ys, y.access (Layout.shExpertAddr rank bx tx col) .store .plain) :
    ∀ p ∈ (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding plan)).reads g1,
      p ∈ k22Extra L rank ∨ ∃ q, p = k22φ L q ∧ ∃ y ∈ ys,
        y.access q .load .plain ∨ y.access q .store .plain := by
  intro p hp
  rcases (genK22_expSeg_fp cfg clearCfg (plan := plan) H hloc ha (σ := g1.memory)
      (fun _ _ => rfl)).2 hp with (hp | hp) | ⟨e, he, rfl⟩
  · exact .inl (local_mem_k22Extra L rank hp)
  · exact .inl (.inr (.inr hp))
  · obtain ⟨y, hy, hya⟩ := hys e (hrange e he)
    exact .inr ⟨_, rowCell_shExp hbase L tx e, y, hy, .inr hya⟩

/-! ### Round 21 (§33, continued): the resumed cursor's names after the clear barrier

`K22SegInv` is read at the cursor where the clear barrier's round resumes (the rank segment's
start). `Cursor.syncThreads_round` gives that cursor's phase, thread count, fixed names and float
layer, not its names. `syncThreads_round_names` computes them: the frame's names `f.names` under
the two phase bindings of the round. `genK22C_clearBarrier_resume_names` is the K22 instance at the
clear barrier: the resumed cursor's names are the head run's end frame `g3`'s names under the
phases 1 and 2, its fixed names and float layer are `g3`'s, so every other name is looked up as in
`g3` (`genK22C_clearBarrier_resume_lookup`). -/

/-- **The names after a block-barrier round.** For the continuations of the arrival and the
return that `Cursor.syncThreads_round` describes, the resumed cursor binds the phase `2 m + 2`
over the phase `2 m + 1` over the frame's names, with the frame's fixed names and float layer. -/
theorem syncThreads_round_names {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {c : Cta} {g t threads m : Nat} (hag : ctx.agent = .thread c g t) (hterm : p.terminal = none)
    (hrest : p.rest = Cursor.syncThreads :: ss) (hn : SyncCut.threadsOf f.names = .ok threads)
    (hk : SyncCut.phaseOf f.names = .ok (2 * m))
    {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h1 : p.cutAfter ctx layout f =
      .ok (.emitGroup ⟨ctx.agent, SyncCut.half c threads (2 * m), .noValue⟩ [] k1))
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k1 vs = .ok p1) {σ : DistState}
    {k2 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h2 : p1.cutAfter ctx layout (p1.frame σ) =
      .ok (.emitGroup ⟨ctx.agent, SyncCut.half c threads (2 * m + 1), .noValue⟩ [] k2))
    {ws : List (Option VeriTile.Triton.MemCell)} {p2 : Cursor} (hp2 : k2 ws = .ok p2) :
    p2.names = (SyncCut.phaseName, .integer (2 * m + 2)) ::
        (SyncCut.phaseName, .integer (2 * m + 1)) :: f.names ∧
      p2.fixed = f.fixed ∧ p2.floats = f.floats := by
  let q := Cursor.start f ss p.signals
  have e1 : p.cutAfter ctx layout f = .ok (.emitGroup ⟨ctx.agent, SyncCut.half c threads (2 * m),
      .noValue⟩ [] fun _ => .ok (q.barrierNext Cursor.syncThreads (2 * m))) := by
    have : p.cutAfter ctx layout f = q.resolveCut Cursor.syncThreads ctx.agent layout := by
      simp [Cursor.cutAfter, hterm, hrest, q]
    rw [this, Cursor.resolveCut_syncThreads, hag,
      Cursor.resolveBlockBarrier_thread (q := q) hn hk, ← hag]
  rw [e1] at h1
  injection h1 with h1
  injection h1 with _ _ h1
  subst h1
  injection hp1 with hp1
  subst hp1
  let p1 := q.barrierNext Cursor.syncThreads (2 * m)
  have hr1 : p1.rest = Cursor.syncThreads :: ss := by
    simp [p1, Cursor.rest, Cursor.barrierNext, q, Cursor.start]
  let q1 := Cursor.start (p1.frame σ) ss p1.signals
  have hn1 : SyncCut.threadsOf q1.names = .ok threads := by
    change SyncCut.threadsOf ((SyncCut.phaseName, _) :: f.names) = _
    rw [Cursor.threadsOf_cons, hn]
  have hk1 : SyncCut.phaseOf q1.names = .ok (2 * m + 1) := Cursor.phaseOf_cons f.names (2 * m)
  have e2 : p1.cutAfter ctx layout (p1.frame σ) = .ok (.emitGroup ⟨ctx.agent,
      SyncCut.half c threads (2 * m + 1), .noValue⟩ [] fun _ =>
        .ok (q1.barrierNext Cursor.syncThreads (2 * m + 1))) := by
    have : p1.cutAfter ctx layout (p1.frame σ) =
        q1.resolveCut Cursor.syncThreads ctx.agent layout := by
      simp only [Cursor.cutAfter, hr1]
      rfl
    rw [this, Cursor.resolveCut_syncThreads, hag, Cursor.resolveBlockBarrier_thread hn1 hk1, ← hag]
  rw [e2] at h2
  injection h2 with h2
  injection h2 with _ _ h2
  subst h2
  injection hp2 with hp2
  subst hp2
  exact ⟨rfl, rfl, rfl⟩

/-- **The resumed cursor's names at the clear barrier** (round 21). Under the premises of
`genK22C_clearBarrier_curSim`, for the continuations of the clear barrier's arrival (the next step)
and return, the cursor where the round resumes, at the rank segment, binds the phases 2 and 1 over
the names of the head run's end frame `g3`, with `g3`'s fixed names and float layer. -/
theorem genK22C_clearBarrier_resume_names (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {c : Cta} {g t : Nat}
    {tx : Nat} (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx ctx (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (h3 : (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g2 = .ok g3)
    (hn : SyncCut.threadsOf g3.names = .ok 256) (hk : SyncCut.phaseOf g3.names = .ok 0)
    {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half c 256 0, .noValue⟩ [] k1)
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k1 vs = .ok p1) {σ' : DistState}
    {k2 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hc2 : p1.cutAfter ctx layout (p1.frame σ') =
      .ok (.emitGroup ⟨ctx.agent, SyncCut.half c 256 1, .noValue⟩ [] k2))
    {ws : List (Option VeriTile.Triton.MemCell)} {p2 : Cursor} (hp2 : k2 ws = .ok p2) :
    p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names ∧
      p2.fixed = g3.fixed ∧ p2.floats = g3.floats := by
  obtain ⟨-, -, -, -, -, -, -, -, -, hsite⟩ := genK22C_body_split cfg clearCfg h he hr
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  let rest := (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16
  have hres : (Nested.resume p (barrier :: rest)).rest = Cursor.syncThreads :: rest := by
    show (barrier :: rest).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hk0 : SyncCut.phaseOf g3.names = .ok (2 * 0) := hk
  have hterm' : (Nested.resume p (barrier :: rest)).terminal = none := by
    simp [Nested.resume, hterm]
  obtain ⟨k1', hk1, -⟩ := Cursor.syncThreads_round (p := Nested.resume p (barrier :: rest))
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
    have hchk : Nested.check ctx layout p (barrier :: rest) g3 = .ok () := by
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
    show ((Cursor.cutAfter ctx (Nested.resume p (barrier :: rest)) layout g3).toOption.getD .finish) = _
    rw [hk1]
    rfl
  rw [hnext'] at hnext
  injection hnext with _ _ hkk
  subst hkk
  exact syncThreads_round_names (m := 0) hag hterm' hres hn hk0 hk1 hp1 hc2 hp2

/-- **Every other name of the resumed cursor is looked up as in `g3`** (round 21). -/
theorem genK22C_clearBarrier_resume_lookup {p2 : Cursor} {g3 : Expr.Frame}
    (h : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (n : Name) (hn : (n == SyncCut.phaseName) = Bool.false) (σ : DistState) :
    (p2.frame σ).names.lookup n = g3.names.lookup n := by
  show p2.names.lookup n = _
  rw [h, lookup_cons_ne hn, lookup_cons_ne hn]

/-- **The footprint clauses of the expert `OccSim` from the head run** (round 21). For a thread of
an expert CTA `bx < smBegin`, under the premises of `genK22_expertSeg_handCounts` with the CTA
`layoutCta rank bx` and the storage name of the counts buffer: the head `DL:78–93` runs to `g1`,
and the expert segment `DL:96–101` from `g1` satisfies the write and read clauses of
`OccSim (k22φ L) (k22Extra L rank)` against the hand expert block `k22HandExpBlock` of every
program agent `a`. -/
theorem genK22_expertSeg_occFp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (bx tx g : Nat) (c : Worker) (htx : tx < 256)
    (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) (hag : c.agent = .thread c.cta g tx)
    (htid : c.tid.isSome = Bool.true) (ha : AllocsScoped c)
    (hcta : c.cta = Layout.layoutCta rank bx)
    (hstor : c.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hst : c.storage `expert_begin_idx ≠ c.storage `expert_end_idx)
    (hsb : c.storage `expert_begin_idx ≠ c.storage `expert_idx)
    (hse : c.storage `expert_end_idx ≠ c.storage `expert_idx)
    (f : Expr.Frame) (hf : K22StartFrame f) {ne : Int}
    (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer ne))
    (hth : f.names.lookup `threads = some (.integer 256))
    (hnt : f.names.lookup `num_tokens = some (.integer L.numTokens))
    (hfi : f.fixed.contains `i = Bool.false) (hfj : f.fixed.contains `j = Bool.false)
    (htopk : K22TopkInput L rank f) (h256 : L.threads = 256)
    (hEPS : L.expertsPerSM = 4) (hNE : (L.numExperts : Int) = ne) (hsm : bx < L.smBegin)
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne < 2^31)
    (a : Agent) (cleared : Set Addr) (seen off : Nat) :
    ∃ g1, (stmtsFx c ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g1 ∧
      (∀ p ∈ (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes g1,
        p ∈ k22Extra L rank ∨ (k22HandExpBlock L rank cfg bx tx a = [] ∧ seen < 2 * off ∧
          p ∈ cleared) ∨
          ∃ q, p = k22φ L q ∧ ∃ y ∈ k22HandExpBlock L rank cfg bx tx a, y.access q .store .plain) ∧
      ∀ p ∈ (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads g1,
        p ∈ k22Extra L rank ∨ ∃ q, p = k22φ L q ∧ ∃ y ∈ k22HandExpBlock L rank cfg bx tx a,
          y.access q .load .plain ∨ y.access q .store .plain := by
  obtain ⟨g1, h1, hb1, he1, -, -, hl1, hfx1, htx1, hsh1, hlb1, hle1, -, hm1⟩ :=
    genK22_lowHead8_ok cfg clearCfg htx c hctx hk hag htid hst f hf hbx heps hne ⟨by omega, hb⟩ hner
  have H := k22ExpLoopFrame_of_head (rank := rank) h256 htx hctx htid hsb hse hnt hth hfi hfj htopk
    hb1 he1 hl1 hfx1 htx1 hsh1 hlb1 hle1 hm1
  have hloc : K22ExpLocal g1 := by
    rintro n r (rfl | rfl) hl
    · rw [hlb1] at hl; cases hl; exact k22Var_local c _
    · rw [hle1] at hl; cases hl; exact k22Var_local c _
  have hbase : (k22View c.storage c.cta c.tid expShAlloc [256, 4]).base =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩ := by
    simp [k22View, expShAlloc, Allocation.addr, AllocForm.space, hcta, hstor]
  have hcnt : L.expertCount bx = min (bx * 4 + 4) L.numExperts - bx * 4 := by
    simp [Layout.LayoutParams.expertCount, Layout.LayoutParams.expertEnd,
      Layout.LayoutParams.expertBegin, hEPS]
  have hrange : ∀ e : Nat, (bx : Int) * 4 + e < min ((bx : Int) * 4 + 4) ne → e < L.expertCount bx := by
    intro e he
    obtain ⟨he1, he2⟩ := lt_min_iff.1 he
    rw [← hNE] at he2
    have : bx * 4 + e < min (bx * 4 + 4) L.numExperts := lt_min (by omega) (by omega)
    rw [hcnt]
    omega
  have hys := k22HandExpBlock_hys L rank cfg bx tx a hsm
  exact ⟨g1, h1, genK22_expSeg_occWrite cfg clearCfg k22Plan H hloc ha hbase hrange _ hys cleared seen off,
    genK22_expSeg_occRead cfg clearCfg k22Plan H hloc ha hbase hrange _ hys⟩

/-! ### Round 22 (§34): the expert clear class and the whole expert `OccSim`

Coordinator decision (tier A) on the round-21 finding: the unsigned `OccSim` parameters get an
expert clear class `k22ExpCleared` (every cell of each expert CTA's `[256, 4]` counts buffer, the
`DL:89` clear), symmetric with relaxation 3's rank class `k22RankCleared` (`DL:120`). A hand store
`.expStore col` of a count 0 has its image in `k22ExpCleared`, where the generated cell keeps the
head's `DL:89` zero when none of the thread's slots selects the expert. A nonzero count is
written by the segment: the head leaves the cell 0 (`genK22_lowHead8_ok`), the segment ends with
the nonzero hand count there (`genK22_expertSeg_handCounts`), and a sound footprint keeps every
cell outside the write set (`stmtsFx_sound_lib`). `k22HandExpRun_cases` gives the hand block event
by event (actor, store address and value), hence the agent clause (`genK22_expSeg_occAgent`) and
the load clause (`genK22_expSeg_occLoad`, the block loads nothing). `genK22_expertSeg_occSim` is
the expert `OccSim (k22φ L) (k22Extra L rank) (k22ExpCleared L rank)`, all five clauses.
`k22Cleared` joins the two classes; `OccSim.mono_cleared` moves each segment's `OccSim` to it. -/

/-- UNSIGNED (round 22). The `DL:89` clear class: every cell of each expert CTA's `[256, 4]`
counts buffer. -/
def k22ExpCleared (L : LayoutParams) (rank : Rank) : Set Addr :=
  {p | ∃ bx t col, bx < L.smBegin ∧ t < 256 ∧ col < 4 ∧
    p = φSh 4 (Layout.shExpertAddr rank bx t col)}

/-- The expert clear class lies in shared space, like `k22RankCleared_shared`. -/
theorem k22ExpCleared_shared (L : LayoutParams) (rank : Rank) :
    k22ExpCleared L rank ⊆ {p | ∃ c, p.space = .shared c} := by
  rintro p ⟨bx, t, col, -, -, -, rfl⟩
  exact ⟨Layout.layoutCta rank bx, by simp [φSh, Layout.shExpertAddr]⟩

/-- UNSIGNED (round 22). The clear class of the simulation: the rank and the expert classes. -/
def k22Cleared (L : LayoutParams) (rank : Rank) : Set Addr :=
  k22RankCleared L rank ∪ k22ExpCleared L rank

/-- `OccSim` is monotone in its clear class. -/
theorem OccSim.mono_cleared {φ : Addr → Addr} {extra cl cl' : Set Addr} (h : cl ⊆ cl')
    {c : Cta} {j off seen : Nat} {x : Occurrence} {ys : List Occurrence}
    (hx : OccSim φ extra cl c j off seen x ys) : OccSim φ extra cl' c j off seen x ys := by
  cases x
  case segment a R W =>
    obtain ⟨h1, h2, h3, h4, h5⟩ := hx
    exact ⟨h1, fun q hq => (h2 q hq).imp_right fun hc => ⟨h hc.1, hc.2⟩, h3,
      fun p hp => (h4 p hp).imp_right (Or.imp_left fun hc => ⟨hc.1, hc.2.1, h hc.2.2⟩), h5⟩
  all_goals exact hx

theorem k22φ_shExp_φSh (L : LayoutParams) (rank : Rank) (bx tx col : Nat) :
    k22φ L (Layout.shExpertAddr rank bx tx col) = φSh 4 (Layout.shExpertAddr rank bx tx col) := by
  simp [k22φ, k22Width, φSh, Layout.shExpertAddr]

/-- **The hand expert run, event by event.** Every emission of `k22HandExpRun` from `.expStore col`
in `n` steps is by the hand thread `layoutThread rank bx tx` and is the plain store of
`tokens_per_expert_per_thread[tx, c']` for some `col ≤ c' < col + n`, carrying the count
`threadExpertCount bx tx c'`. -/
theorem k22HandExpRun_cases (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    ∀ (n col : Nat), ∀ e ∈ k22HandExpRun L rank cfg bx tx n (.expStore col),
      e.actor = Layout.layoutThread rank bx tx ∧ ∃ c', col ≤ c' ∧ c' < col + n ∧
        e.event = .access .store (Layout.shExpertAddr rank bx tx c') .plain ∧
        e.data = .store (.of .nat (L.threadExpertCount bx tx c'))
  | 0, _, e, he => by simp [k22HandExpRun] at he
  | n + 1, col, e, he => by
    simp only [k22HandExpRun, isExpStorePC, if_true, Layout.k22Next] at he
    rcases List.mem_cons.1 he with rfl | he
    · exact ⟨rfl, col, le_refl _, by omega, rfl, rfl⟩
    · split_ifs at he with h1
      · obtain ⟨ha, c', h2, h3, h4⟩ := k22HandExpRun_cases L rank cfg bx tx n (col + 1) e he
        exact ⟨ha, c', by omega, by omega, h4⟩
      all_goals cases n <;> simp [k22HandExpRun, isExpStorePC] at he

theorem k22StartPC_exp (L : LayoutParams) {bx tx : Nat} (hsm : bx < L.smBegin) :
    k22StartPC L bx tx = .expStore 0 := by
  simp [k22StartPC, hsm]

/-- **`OccSim`'s agent clause for the expert segment.** Every occurrence of the hand expert block
of the generated thread `.thread (layoutCta rank bx) w tx` is an event issued by its hand agent
`simAgent`, with that actor. -/
theorem genK22_expSeg_occAgent (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx w : Nat) (hsm : bx < L.smBegin) :
    ∀ y ∈ k22HandExpBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx)),
      ∃ e, y = .issued (simAgent (.thread (Layout.layoutCta rank bx) w tx)) e ∧
        e.actor = simAgent (.thread (Layout.layoutCta rank bx) w tx) := by
  intro y hy
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
  rw [k22StartPC_exp L hsm] at he
  exact ⟨e, rfl, (k22HandExpRun_cases L rank cfg bx tx _ 0 e he).1⟩

/-- **`OccSim`'s load clause for the expert segment**: the hand expert block loads nothing. -/
theorem genK22_expSeg_occLoad (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx : Nat) (a : Agent) (hsm : bx < L.smBegin) (R : Set Addr) :
    ∀ q, (∃ y ∈ k22HandExpBlock L rank cfg bx tx a, y.access q .load .plain) → q ∈ R := by
  rintro q ⟨y, hy, hq⟩
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
  rw [k22StartPC_exp L hsm] at he
  obtain ⟨-, c', -, -, hev, -⟩ := k22HandExpRun_cases L rank cfg bx tx _ 0 e he
  simp [Occurrence.access, hev, Event.accesses] at hq

/-- **Relaxation 3 for the expert block.** A store `tokens_per_expert_per_thread[tx, col]` of the
hand expert block whose count is 0 has its image in the clear class `k22ExpCleared`, and every
hand store to that address stores 0. -/
theorem k22HandExpBlock_zero (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (a : Agent) (hsm : bx < L.smBegin) (htx : tx < 256) {col : Nat} (hc4 : col < 4)
    (hz : L.threadExpertCount bx tx col = 0) :
    k22φ L (Layout.shExpertAddr rank bx tx col) ∈ k22ExpCleared L rank ∧
      ∀ e, Occurrence.issued a e ∈ k22HandExpBlock L rank cfg bx tx a →
        e.event = .access .store (Layout.shExpertAddr rank bx tx col) .plain →
        e.data = .store (.of .nat 0) := by
  refine ⟨⟨bx, tx, col, hsm, htx, hc4, k22φ_shExp_φSh L rank bx tx col⟩, ?_⟩
  intro e he hev
  obtain ⟨e', he', hee⟩ := List.mem_map.1 he
  injection hee with _ hee
  subst hee
  rw [k22StartPC_exp L hsm] at he'
  obtain ⟨-, c', -, -, hev', hd⟩ := k22HandExpRun_cases L rank cfg bx tx _ 0 e' he'
  rw [hev] at hev'
  simp only [Layout.shExpertAddr, Event.access.injEq, Addr.mk.injEq, true_and, and_true] at hev'
  have := (Nat.pair_eq_pair.1 hev').2
  subst this
  rw [hd, hz]

/-- **The whole expert `OccSim`** (round 22). For a thread of an expert CTA `bx < smBegin`, under
the premises of `genK22_expertSeg_handCounts` and `genK22_expertSeg_occFp`: the head `DL:78–93`
runs to `g1`, and the expert segment `DL:96–101` from `g1`, with its read and write sets, stands
for the hand expert block `k22HandExpBlock` of the generated thread `.thread (layoutCta rank bx) w
tx` in the sense of `OccSim (k22φ L) (k22Extra L rank) (k22ExpCleared L rank)`: the agent and load
clauses, store coverage (a nonzero count is written, a zero count is in the clear class) and the
write and read clauses. -/
theorem genK22_expertSeg_occSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (bx tx g : Nat) (c : Worker) (htx : tx < 256)
    (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) (hag : c.agent = .thread c.cta g tx)
    (htid : c.tid.isSome = Bool.true) (ha : AllocsScoped c)
    (hcta : c.cta = Layout.layoutCta rank bx)
    (hstor : c.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hst : c.storage `expert_begin_idx ≠ c.storage `expert_end_idx)
    (hsb : c.storage `expert_begin_idx ≠ c.storage `expert_idx)
    (hse : c.storage `expert_end_idx ≠ c.storage `expert_idx)
    (f : Expr.Frame) (hf : K22StartFrame f) {ne : Int}
    (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer ne))
    (hth : f.names.lookup `threads = some (.integer 256))
    (hnt : f.names.lookup `num_tokens = some (.integer L.numTokens))
    (hfi : f.fixed.contains `i = Bool.false) (hfj : f.fixed.contains `j = Bool.false)
    (htopk : K22TopkInput L rank f) (h256 : L.threads = 256) (hB : K22ExpertCountBound L)
    (hEPS : L.expertsPerSM = 4) (hNE : (L.numExperts : Int) = ne) (hsm : bx < L.smBegin)
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne < 2^31) (w j off seen : Nat) :
    ∃ g1, (stmtsFx c ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g1 ∧
      OccSim (k22φ L) (k22Extra L rank) (k22ExpCleared L rank) (Layout.layoutCta rank bx) j off seen
        (.segment (.thread (Layout.layoutCta rank bx) w tx)
          ((stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
            (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads g1)
          ((stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
            (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes g1))
        (k22HandExpBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx))) := by
  set A := simAgent (.thread (Layout.layoutCta rank bx) w tx)
  obtain ⟨g1, h1, hw, hr⟩ := genK22_expertSeg_occFp cfg clearCfg L rank bx tx g c htx hctx hk hag
    htid ha hcta hstor hst hsb hse f hf hbx heps hne hth hnt hfi hfj htopk h256 hEPS hNE hsm hb
    hner A (k22ExpCleared L rank) seen off
  obtain ⟨g1', h1', g2, h2, hv⟩ := genK22_expertSeg_handCounts cfg clearCfg L rank bx tx g c htx hctx
    hk hag htid hst hsb hse f hf hbx heps hne hth hnt hfi hfj htopk h256 hB hEPS hNE hb hner
  obtain ⟨g1'', h1'', -, -, -, -, -, -, -, -, -, -, hz1, -⟩ :=
    genK22_lowHead8_ok cfg clearCfg htx c hctx hk hag htid hst f hf hbx heps hne ⟨by omega, hb⟩ hner
  rw [h1] at h1' h1''
  cases h1'
  cases h1''
  have hz : ∀ e < 4, g1.memory.cell
      (rowCell (k22View c.storage c.cta c.tid expShAlloc [256, 4]) tx e) = .of .int 0 := hz1
  have hbase : (k22View c.storage c.cta c.tid expShAlloc [256, 4]).base =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩ := by
    simp [k22View, expShAlloc, Allocation.addr, AllocForm.space, hcta, hstor]
  have hcnt : L.expertCount bx = min (bx * 4 + 4) L.numExperts - bx * 4 := by
    simp [Layout.LayoutParams.expertCount, Layout.LayoutParams.expertEnd,
      Layout.LayoutParams.expertBegin, hEPS]
  have hS := stmtsFx_sound_lib c (contractsSoundAt_threadLibraryAt c k22Plan) ha
    ((armOf (dl95C cfg clearCfg)).take 1)
  refine ⟨g1, h1, genK22_expSeg_occAgent L rank cfg bx tx w hsm, ?_,
    genK22_expSeg_occLoad L rank cfg bx tx A hsm _, hw, hr⟩
  rintro q ⟨y, hy, hq⟩
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
  rw [k22StartPC_exp L hsm] at he
  obtain ⟨-, col, -, hc, hev, -⟩ := k22HandExpRun_cases L rank cfg bx tx _ 0 e he
  simp only [Occurrence.access, hev, Event.accesses, List.mem_singleton, Prod.mk.injEq,
    true_and, and_true] at hq
  subst hq
  rw [Nat.zero_add] at hc
  have hc4 : col < 4 := by
    rw [hcnt] at hc
    have := lt_of_lt_of_le hc (Nat.sub_le_sub_right (min_le_left _ _) _)
    omega
  by_cases hzc : L.threadExpertCount bx tx col = 0
  · exact .inr (k22HandExpBlock_zero L rank cfg bx tx A hsm htx hc4 hzc)
  · refine .inl (Classical.byContradiction fun hn => hzc ?_)
    have hfr := hS.frame g1 g2 h2 _ hn
    rw [← rowCell_shExp hbase L tx col, hv col hc, hz col hc4] at hfr
    injection hfr with _ hfr
    exact_mod_cast hfr

/-! ### Round 22 (§34, continued): the local `T.clear` `DL:129` and its value

Toward a non-vacuous `hval`: the `is_in_rank` buffer is cleared before the `DL:131` loop counts
into it. On a local buffer the per-thread `T.clear` is the whole A5.5 fill (`threadFillFor`'s
local arm), so the thread writes the `int32` zero into every cell of its own buffer
(`genK22_localClear_ok`, `genK22_localClear_cells`), and `DL:128–129` run from every frame
(`genK22_tokA2_ok`): afterwards `is_in_rank` is bound to the thread's `[8]` local view, every cell
of it holds 0, and every other cell keeps its value. -/

/-- The worker's thread index is the agent's. -/
theorem worker_tid_of_agent {c : Worker} {g t : Nat} (hag : c.agent = .thread c.cta g t) :
    c.tid = some t := by
  unfold Worker.agent at hag
  unfold Worker.tid
  split at hag
  · cases hag
  · rename_i g' t' h
    cases hag
    simp [h]

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
/-- **The local `T.clear` contract** (`invokeFx` → `contractFor` → `threadLibraryAt` `T.clear` =
`threadClearBuilder k22Plan` → `threadFillFor` on a local base): the A5.5 fill with the zero. -/
theorem genK22_localClear_contract (c : Worker) (a : Allocation) (ns : List Nat) (f : Expr.Frame)
    (hl : f.names.lookup a.name = some (.region (k22View c.storage c.cta c.tid a ns)))
    {sh ty : Value} (ha : a.form = .local sh ty) :
    contractFor c.toContext f (.invoke `T.clear [.pos (.ident a.name)]) c.agent
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan) =
      .ok (Ops.fillContract c.agent (k22View c.storage c.cta c.tid a ns)
        (VeriTile.Triton.MemCell.of .int (VeriTile.Triton.BlockState.defaultCarrier .int))) := by
  have ht : ∀ m, (Statement.invoke `T.clear [.pos (.ident a.name)]).tileOpAt m =
      .ok ⟨`T.clear, [(`buffer, some (.ident a.name))]⟩ := by
    intro m; cases m <;> rfl
  have hs : (k22View c.storage c.cta c.tid a ns).base.space = .local c.cta (c.tid.getD 0) := by
    simp [k22View, Allocation.addr, ha, AllocForm.space]
  simp only [contractFor, ht, bind, Except.bind]
  change Ops.threadClearBuilder k22Plan c.agent f.names ⟨`T.clear, [(`buffer, some (.ident a.name))]⟩ = _
  unfold Ops.threadClearBuilder
  have hro : regionOperand f.names (some (.ident a.name)) = .ok (k22View c.storage c.cta c.tid a ns) := by
    unfold regionOperand; simp only [hl]
  change (regionOperand f.names (some (.ident a.name)) >>= fun buffer => _) = _
  rw [hro]
  simp only [bind, Except.bind, Ops.threadFillFor, hs]
  rfl

/-- **The local `T.clear` succeeds** for the thread that owns the buffer, and ends in the fill's
effect. -/
theorem genK22_localClear_ok (c : Worker) {g t : Nat} (hag : c.agent = .thread c.cta g t)
    (a : Allocation) (ns : List Nat) (f : Expr.Frame)
    (hl : f.names.lookup a.name = some (.region (k22View c.storage c.cta c.tid a ns)))
    {sh ty : Value} (ha : a.form = .local sh ty) :
    ∃ σ', (Ops.fillContract c.agent (k22View c.storage c.cta c.tid a ns)
        (VeriTile.Triton.MemCell.of .int (VeriTile.Triton.BlockState.defaultCarrier .int))).run
          f.memory = some σ' ∧
      (stmtFx c (.invoke `T.clear [.pos (.ident a.name)])
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
        .ok { f with memory := σ' } := by
  have htid := worker_tid_of_agent hag
  have hs : (k22View c.storage c.cta c.tid a ns).base.space = .local c.cta t := by
    simp [k22View, Allocation.addr, ha, AllocForm.space, htid]
  have hpre : Ops.FillOk c.agent (k22View c.storage c.cta c.tid a ns)
      (VeriTile.Triton.MemCell.of .int (VeriTile.Triton.BlockState.defaultCarrier .int)) := by
    refine ⟨rfl, by rw [hag]; rfl, ?_⟩
    show ViewName.Visible _ _
    unfold ViewName.Visible
    rw [hs, hag]; rfl
  have hrun := Ops.Contract.run_eq_some_of_pre (Ops.fillContract c.agent
    (k22View c.storage c.cta c.tid a ns)
    (VeriTile.Triton.MemCell.of .int (VeriTile.Triton.BlockState.defaultCarrier .int)))
    (σ := f.memory) hpre
  refine ⟨_, hrun, ?_⟩
  simp only [stmtFx, invokeFx, genK22_localClear_contract c a ns f hl ha, bind, Except.bind,
    applyContract, hrun]
  rfl

/-- **The local `T.clear`'s cells**: every cell of the buffer holds the `int32` zero, and every
other cell keeps its value. -/
theorem genK22_localClear_cells (c : Worker) (a : Allocation) (ns : List Nat) {σ σ' : DistState}
    (h : (Ops.fillContract c.agent (k22View c.storage c.cta c.tid a ns)
      (VeriTile.Triton.MemCell.of .int (VeriTile.Triton.BlockState.defaultCarrier .int))).run σ =
        some σ') :
    (∀ p ∈ (k22View c.storage c.cta c.tid a ns).cells, σ'.cell p = .of .int 0) ∧
      ∀ p, p ∉ (k22View c.storage c.cta c.tid a ns).cells → σ'.cell p = σ.cell p :=
  ⟨fun _ hp => Ops.fillContract_read c.agent h hp,
    fun _ hp => (Ops.fillContract_sound c.agent _ _).frame h hp⟩

/-- **`DL:128–129` run** (`is_in_rank = T.alloc_local([ranks_per_sm], "int32")` and its
`T.clear`) for the thread at every frame: afterwards `is_in_rank` is bound to the thread's `[8]`
local view, every cell of it holds the `int32` zero, every other cell keeps its value, and the
other names, fixed names and floats are the frame's under the new binding. -/
theorem genK22_tokA2_ok (c : Worker) {g t : Nat} (hag : c.agent = .thread c.cta g t)
    (hctx : c.allocs = k22Allocs) (h8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (f : Expr.Frame) :
    ∃ g2, (stmtsFx c (tokA.take 2) (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f =
        .ok g2 ∧
      g2.names = (isInRankAlloc.name, .region (k22View c.storage c.cta c.tid isInRankAlloc [8])) ::
        f.names ∧
      g2.fixed = isInRankAlloc.name :: f.fixed ∧ g2.floats = f.floats ∧
      (∀ p ∈ (k22View c.storage c.cta c.tid isInRankAlloc [8]).cells, g2.memory.cell p = .of .int 0) ∧
      ∀ p, p ∉ (k22View c.storage c.cta c.tid isInRankAlloc [8]).cells →
        g2.memory.cell p = f.memory.cell p := by
  set lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  obtain ⟨s, ss, hs, h1⟩ := genK22_dl128_ok c lib hctx f h8
  set f1 : Expr.Frame := { f with
    names := (isInRankAlloc.name, .region (k22View c.storage c.cta c.tid isInRankAlloc [8])) :: f.names,
    fixed := isInRankAlloc.name :: f.fixed }
  have hl : f1.names.lookup isInRankAlloc.name =
      some (.region (k22View c.storage c.cta c.tid isInRankAlloc [8])) := by
    simp [f1, List.lookup]
  obtain ⟨σ', hσ, h2⟩ := genK22_localClear_ok c hag isInRankAlloc [8] f1 hl (sh := .list [.ident `ranks_per_sm])
    (ty := .string "int32") rfl
  obtain ⟨hz, hk⟩ := genK22_localClear_cells c isInRankAlloc [8] hσ
  refine ⟨{ f1 with memory := σ' }, ?_, rfl, rfl, rfl, hz, hk⟩
  rw [tokA_eq] at hs ⊢
  simp only [List.cons.injEq] at hs
  obtain ⟨rfl, -⟩ := hs
  have h2' : (stmtFx c (.invoke `T.clear [.pos (.ident `is_in_rank)]) lib).run f1 =
      .ok { f1 with memory := σ' } := h2
  simp only [List.take, stmtsFx, Fx.seq, Fx.ok, bind, Except.bind, h1]
  rw [h2']


/-! ### Round 23 (§35): the token loop under a stronger invariant

Round 22 found that `hval` quantifies over every `K22BodyInv` frame, which fixes neither the
`topk_idx` cells, nor `experts_per_rank`, nor the rank head's `expert_begin[0]`/`expert_end[0]`;
the `DL:131` counts depend on all of them. `K22TokExtra` carries them; the token loop keeps them
when it runs inside `k22TokLoopW2`, which leaves out the rank head's two scalars (`k22TokLoopW`
has them, since the rank segment's head writes them). `genK22_tokLoop_topk`: the token loop
writes no `topk_idx` cell. -/

/-- UNSIGNED. The storage regions of the names the token-loop body allocates (`k22TokNames`). -/
def k22TokLocalW (storage : Name → String) : Set Addr :=
  {p | (∃ c t, p.space = .local c t) ∧ ∃ n ∈ k22TokNames, p.region = ⟨storage n⟩}

/-- UNSIGNED. `k22TokLoopW` without the rank head's scalars `expert_begin` and `expert_end`. -/
def k22TokLoopW2 (L : LayoutParams) (rank : Rank) (bx tx : Nat) (storage : Name → String) :
    Set Addr :=
  k22TokLocalW storage ∪ {p | ∃ t ∈ L.stridedTokens tx, p ∈ k22TokW L rank bx t.val} ∪
    k22ShW L rank bx tx

theorem k22TokLoopW2_sub (L : LayoutParams) (rank : Rank) (bx tx : Nat) (storage : Name → String) :
    k22TokLoopW2 L rank bx tx storage ⊆ k22TokLoopW L rank bx tx storage := by
  rintro p ((⟨hs, n, hn, hr⟩ | hp) | hp)
  · refine .inl (.inl ⟨hs, n, ?_, hr⟩)
    simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hn ⊢
    rcases hn with rfl | rfl | rfl <;> simp
  · exact .inl (.inr hp)
  · exact .inr hp

theorem k22TokLoopW2_allocs (L : LayoutParams) (rank : Rank) (bx tx : Nat) (storage : Name → String) :
    LocalAllocsIn storage k22TokNames (k22TokLoopW2 L rank bx tx storage) :=
  fun n hn _ hp hr => .inl (.inl ⟨hp, n, hn, hr⟩)

/-- **No `topk_idx` cell is in the token loop's write set** `k22TokLoopW` (nor in `k22TokLoopW2`). -/
theorem k22TokLoopW_topk (L : LayoutParams) (rank : Rank) (bx tx : Nat) (storage : Name → String)
    (o : Nat) : (⟨.global rank, "topk_idx", o⟩ : Addr) ∉ k22TokLoopW L rank bx tx storage := by
  rintro ((⟨⟨c, t, hs⟩, -⟩ | ⟨t, -, col, -, hp⟩) | ⟨col, -, hp⟩)
  · cases hs
  · have := congrArg Addr.region hp
    rw [(k22φ_space_region L _).2] at this
    simp [Layout.isTokenInRankAddr] at this
  · have := congrArg Addr.space hp
    rw [(k22φ_space_region L _).1] at this
    simp [Layout.shRankAddr] at this

/-- **The token loop `DL:127` writes no `topk_idx` cell**: every successful run from a
`K22LoopInv` frame leaves each `topk_idx` cell of the rank as it was (`genK22_tokLoop_framed`,
`k22TokLoopW_topk`). -/
theorem genK22_tokLoop_topk (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (f g : Expr.Frame)
    (hf : K22LoopInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hg : (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding plan)).run f = .ok g)
    (o : Nat) :
    g.memory.cell ⟨.global rank, "topk_idx", o⟩ = f.memory.cell ⟨.global rank, "topk_idx", o⟩ :=
  (((genK22_tokLoop_framed L rank bx tx c plan hctx ha h256 htx h8) f hf).2.2 g hg).2 _
    (k22TokLoopW_topk L rank bx tx c.storage o)

/-- The names `K22TokExtra` reads. -/
def k22ExtraNames : List Name := [`topk_idx, `num_topk, `experts_per_rank, `expert_begin, `expert_end]

/-- UNSIGNED helper (round 23). What the `DL:131` loop reads beyond `K22BodyInv`: the `topk_idx`
input premise with its cells outside `W`, `experts_per_rank`, and the rank head's
`expert_begin[0] = rank_begin · experts_per_rank` (`DL:123`) and `expert_end[0] = rank_end ·
experts_per_rank` (`DL:125`), each bound to a region outside `W`; and the named candidate premise
`topK < 2^31`, under which no `is_in_rank` count wraps. -/
structure K22TokExtra (L : LayoutParams) (rank : Rank) (bx : Nat) (W : Set Addr) (f : Expr.Frame) :
    Prop where
  topk : K22TopkInput L rank f
  topkOut : ∀ o, (⟨.global rank, "topk_idx", o⟩ : Addr) ∉ W
  epr : f.names.lookup `experts_per_rank = some (.integer L.expertsPerRank)
  eb : ∃ r, f.names.lookup `expert_begin = some (.region r) ∧ (∀ p ∈ regionSet r, p ∉ W) ∧
    Expr.eval f (sc `expert_begin) = .ok (.integer ((L.rankBegin bx : Int) * L.expertsPerRank))
  ee : ∃ r, f.names.lookup `expert_end = some (.region r) ∧ (∀ p ∈ regionSet r, p ∉ W) ∧
    Expr.eval f (sc `expert_end) =
      .ok (.integer (((L.rankBegin bx + L.rankCount bx : Nat) : Int) * L.expertsPerRank))
  bound : L.topK < 2^31

theorem K22TokExtra.stable {L : LayoutParams} {rank : Rank} {bx : Nat} {W : Set Addr}
    {f g : Expr.Frame} (h : K22TokExtra L rank bx W f)
    (hn : ∀ n ∈ k22ExtraNames, g.names.lookup n = f.names.lookup n) (hfl : g.floats = f.floats)
    (hm : ∀ p, p ∉ W → g.memory.cell p = f.memory.cell p) : K22TokExtra L rank bx W g := by
  obtain ⟨h1, h2, h3, ⟨rb, hb, hbW, hbv⟩, ⟨re, he, heW, hev⟩, h6⟩ := h
  refine ⟨h1.congr (hn _ (by simp [k22ExtraNames])) (hn _ (by simp [k22ExtraNames]))
      (fun o => hm _ (h2 o)), h2, (hn _ (by simp [k22ExtraNames])).trans h3,
    ⟨rb, (hn _ (by simp [k22ExtraNames])).trans hb, hbW, ?_⟩,
    ⟨re, (hn _ (by simp [k22ExtraNames])).trans he, heW, ?_⟩, h6⟩
  · rw [eval_sc_stable hb hbW (hn _ (by simp [k22ExtraNames])) hfl hm]; exact hbv
  · rw [eval_sc_stable he heW (hn _ (by simp [k22ExtraNames])) hfl hm]; exact hev

/-- UNSIGNED helper (round 23). The token loop's invariant, strengthened by `K22TokExtra`. -/
def K22LoopInvT (L : LayoutParams) (rank : Rank) (bx tx : Nat) (W : Set Addr) (f : Expr.Frame) :
    Prop :=
  K22LoopInv L rank bx tx W f ∧ K22TokExtra L rank bx W f

/-- UNSIGNED helper (round 23). The token-loop body's invariant, strengthened by `K22TokExtra`. -/
def K22BodyInvT (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr) (f : Expr.Frame) :
    Prop :=
  K22BodyInv L rank bx tx t W f ∧ K22TokExtra L rank bx W f

/-- Each statement of the token-loop body keeps every binding but `is_in_rank`'s, and the floats. -/
theorem genK22_tokBody_names (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs) :
    ∀ s ∈ tokA ++ [dl140Stmt], ∀ f g, (stmtFx c s lib).run f = .ok g →
      (∀ n, (n == `is_in_rank) = Bool.false → g.names.lookup n = f.names.lookup n) ∧
        g.floats = f.floats := by
  intro s hs f g hg
  rcases List.mem_append.1 hs with hs | hs
  · rw [tokA_eq] at hs
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl
    · have hfind : c.allocs.find? (·.name == `is_in_rank) = some isInRankAlloc := by
        rw [hctx]; rfl
      simp only [stmtFx, hfind] at hg
      obtain ⟨r, rfl, -⟩ := allocate_eq c f g isInRankAlloc hg
      exact ⟨fun n hn => lookup_cons_ne hn, rfl⟩
    · obtain ⟨hn, -, hfl⟩ := invoke_fields c _ _ hg
      exact ⟨fun n _ => by rw [hn], hfl⟩
    · obtain ⟨hn, -, hfl⟩ := loop_fields c _ hg
      exact ⟨fun n _ => by rw [hn], hfl⟩
  · simp only [List.mem_singleton] at hs
    subst hs
    obtain ⟨hn, -, hfl⟩ := loop_fields c _ hg
    exact ⟨fun n _ => by rw [hn], hfl⟩

/-- **The token-loop body under the strengthened invariant**, framed statement by statement. -/
theorem genK22_tokBody_framedEachT (L : LayoutParams) (rank : Rank) (bx tx t : Nat) (W : Set Addr)
    (c : Worker) (plan : Ops.FillPlan) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (ht : t < L.numTokens) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hA : LocalAllocsIn c.storage k22TokNames W) (hV : k22TokW L rank bx t ∪ k22ShW L rank bx tx ⊆ W) :
    ∀ s ∈ tokA ++ [dl140Stmt], Fx.Framed (K22BodyInvT L rank bx tx t W) W Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding plan)) := by
  intro s hs
  refine Fx.framed_extend (genK22_tokBody_framedEachA L rank bx tx t W c plan hctx ha ht htx h8 hA hV
    s hs) fun f g _ hq hg hm => ?_
  obtain ⟨hn, hfl⟩ := genK22_tokBody_names c _ hctx s hs f g hg
  exact hq.stable (fun n hn' => hn n (by
    simp only [k22ExtraNames, List.mem_cons, List.not_mem_nil, or_false] at hn'
    rcases hn' with rfl | rfl | rfl | rfl | rfl <;> decide)) hfl hm

/-! ### Round 23 (§35, continued): the `DL:131` value run and a non-vacuous `hval`

From a `K22BodyInvT` frame, `DL:128–138` (`tokA`) run (`genK22_tokA_inRankPos`): the clear leaves
every `is_in_rank` cell 0 (`genK22_tokA2_ok`); slot `j` of the `DL:131` loop reads
`L.topkIdx t j` (`DL:134`), and when the guard `DL:135` holds it stores the column
`topk / experts_per_rank - rank_begin` (`DL:136`) and increments that cell (`DL:138`). So every cell
whose hand count `localIsInRank bx t col` is positive ends positive: `K22InRankPos`. With it,
`genK22_tokLoop_mustShT` is the round-11 must-write `genK22_tokLoop_mustSh` with `hval`
discharged, under the strengthened invariant `K22LoopInvT` inside `k22TokLoopW2`. -/

/-- Cell `e` of a one-axis view. -/
def inCell (r : Expr.Region) (e : Nat) : Addr := { r.base with offset := r.base.offset + e }

/-- A point of a dense one-axis view selects offset `a` past the base. -/
theorem select_one (r : Expr.Region) (N a : Nat) (hax : r.axes = Expr.denseAxes [N]) (ha : a < N) :
    r.select [.point a] =
      .ok { r with base := { r.base with offset := r.base.offset + a }, axes := [] } := by
  simp [Expr.Region.select, hax, Expr.denseAxes, ha, forIn, ForIn.forIn, bind, Except.bind,
    pure, Except.pure]

theorem inCell_mem_cells {r : Expr.Region} {N e : Nat} (hax : r.axes = Expr.denseAxes [N])
    (he : e < N) : inCell r e ∈ r.cells :=
  ⟨[e], _, select_one r N e hax he, rfl⟩

open private lookupView read narrow binary signed int32 intOf integer from VeriTile.TileLang.DSL.Expr in
/-- A read `n[x]` of a dense one-axis `int32` view whose cell holds an `int32` value. -/
theorem eval_index1 {f : Expr.Frame} {n : Name} {x : Value} {r : Expr.Region} {N a : Nat} {v : Int}
    (hl : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [N])
    (hd : r.dtype = .int) (h64 : r.int64 = Bool.false) (hx : Expr.eval f x = .ok (.integer a))
    (ha : a < N) (hc : f.memory.cell (inCell r a) = .of .int v) (hv : -2^31 ≤ v ∧ v < 2^31) :
    Expr.eval f (.index n [.atIndex x]) = .ok (.integer v) := by
  have hs : Expr.subscripts f [.atIndex x] = .ok [.point a] := by
    simp [Expr.subscripts, hx, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have hn0 : (Int32.ofInt v).toInt = v := narrow_self hv
  rw [Int32.toInt_ofInt] at hn0
  simp only [inCell] at hc
  simp only [Expr.eval, lookupView, hl, hs, select_one r N a hax ha, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hc, VeriTile.Triton.MemCell.readAs_of_same, hn0, pure, Except.pure]
  rfl

open private assign lookupView read narrow binary signed int32 intOf integer from VeriTile.TileLang.DSL.Expr in
/-- **The increment `n[x] += 1` runs** on a dense one-axis `int32` view (`DL:138`). -/
theorem step_inc1_ok {f : Expr.Frame} {n : Name} {x : Value} {r : Expr.Region} {N a : Nat} {v : Int}
    (hl : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [N])
    (hd : r.dtype = .int) (h64 : r.int64 = Bool.false) (hx : Expr.eval f x = .ok (.integer a))
    (ha : a < N) (hc : f.memory.cell (inCell r a) = .of .int v) (hv : -2^31 ≤ v ∧ v + 1 < 2^31) :
    Expr.step f (.update (.index n [.atIndex x]) .add (.integer 1)) =
      .ok { f with memory := f.memory.putCell (inCell r a) (.of .int (v + 1)) } := by
  have hs : Expr.subscripts f [.atIndex x] = .ok [.point a] := by
    simp [Expr.subscripts, hx, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have h1 : Expr.eval f (.integer 1) = .ok (.integer 1) := by
    simp [Expr.eval, pure, Except.pure]
    rfl
  have hn1 : (Int32.ofInt (v + 1)).toInt = v + 1 := narrow_self ⟨by omega, hv.2⟩
  rw [Int32.toInt_ofInt] at hn1
  have hrd := eval_index1 hl hax hd h64 hx ha hc ⟨hv.1, by omega⟩
  have key : ∀ X Y : Value, Expr.eval f X = .ok (.integer v) → Expr.eval f Y = .ok (.integer 1) →
      binary f.floats .add (.integer v) (.integer 1) = .ok (.integer (v + 1)) := by
    intro X Y hX hY
    have h := eval_add_int hX hY ⟨by omega, hv.2⟩
    simp only [Expr.eval, hX, hY, bind, Except.bind] at h
    exact h
  have hadd := key _ _ hrd h1
  simp only [Expr.step, hrd, h1, hadd, bind, Except.bind]
  simp only [assign, lookupView, hl, hs, select_one r N a hax ha, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hn1, pure, Except.pure, inCell]

/-- UNSIGNED helper. Whether slot `j` of token `t` counts at column `e` of rank block `bx`: the
summand condition of `localIsInRank`. -/
def inHit (L : LayoutParams) (bx : Nat) (t : Fin L.numTokens) (j : Fin L.topK) (e : Nat) : Prop :=
  (L.rankBegin bx * L.expertsPerRank : Int) ≤ L.topkIdx t j ∧
    L.topkIdx t j < (L.rankEnd bx * L.expertsPerRank : Int) ∧
    (L.topkIdx t j).toNat / L.expertsPerRank - L.rankBegin bx = e

/-- A positive hand count has a hitting slot. -/
theorem localIsInRank_hit {L : LayoutParams} {bx : Nat} {t : Fin L.numTokens} {col : Nat}
    (h : 0 < L.localIsInRank bx t col) : ∃ j, inHit L bx t j col := by
  by_contra hne
  simp only [not_exists, inHit] at hne
  unfold LayoutParams.localIsInRank at h
  rw [Finset.sum_eq_zero (fun j _ => if_neg (hne j))] at h
  exact lt_irrefl 0 h

/-- The hand condition with the generated guard's upper bound `(rank_begin + rank_count) ·
experts_per_rank` (`DL:125` stores `rank_end_idx · experts_per_rank`). -/
theorem inHit_iff {L : LayoutParams} {bx : Nat} {t : Fin L.numTokens} {j : Fin L.topK} {e : Nat} :
    inHit L bx t j e ↔ ((L.rankBegin bx : Int) * L.expertsPerRank ≤ L.topkIdx t j ∧
      L.topkIdx t j < ((L.rankBegin bx + L.rankCount bx : Nat) : Int) * L.expertsPerRank) ∧
      (L.topkIdx t j).toNat / L.expertsPerRank - L.rankBegin bx = e := by
  unfold inHit
  have h : L.rankBegin bx + L.rankCount bx = L.rankEnd bx ∨
      (L.rankEnd bx ≤ L.rankBegin bx ∧ L.rankCount bx = 0) := by
    unfold LayoutParams.rankCount; omega
  rcases h with h | ⟨h, h0⟩
  · rw [h, and_assoc]
  · have hle : ((L.rankEnd bx : Nat) : Int) * L.expertsPerRank ≤
        (L.rankBegin bx : Int) * L.expertsPerRank :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast h) (by positivity)
    rw [h0, Nat.add_zero]
    constructor
    · rintro ⟨h1, h2, -⟩; linarith
    · rintro ⟨⟨h1, h2⟩, -⟩; linarith

/-- The `DL:136` column of a guarded slot, as the hand model's natural-number column. -/
theorem rankCol_eq {V E rb rc : Int} {n : Nat} (hV : V = (n : Int)) {e rbn : Nat}
    (hE : E = (e : Int)) (hrb : rb = (rbn : Int)) (he : 0 < e) (h1 : rb * E ≤ V) (h2 : V < (rb + rc) * E) :
    V / E - rb = ((n / e - rbn : Nat) : Int) ∧ n / e - rbn < rc.toNat ∧ rbn ≤ n / e := by
  have hq : V / E = ((n / e : Nat) : Int) := by rw [hV, hE]; exact (Int.natCast_div n e).symm
  have hE0 : 0 < E := by rw [hE]; exact_mod_cast he
  have hl : rb ≤ V / E := (Int.le_ediv_iff_mul_le hE0).2 h1
  have hu : V / E < rb + rc := (Int.ediv_lt_iff_lt_mul hE0).2 h2
  rw [hq] at hl hu ⊢
  rw [hrb] at hl hu ⊢
  have : rbn ≤ n / e := by exact_mod_cast hl
  refine ⟨by push_cast [this]; ring, by omega, this⟩

/-- UNSIGNED helper. The `DL:131` loop's memory after `m` slots: outside the body's local cells
memory is `g2`'s, and every `is_in_rank` cell `e < 8` holds a count `v ≤ m`, positive once a slot
below `m` hits column `e`. -/
def InMem (c : Worker) (L : LayoutParams) (bx : Nat) (t : Fin L.numTokens) (g2 : Expr.Frame)
    (rin : Expr.Region) (m : Nat) (σ : DistState) : Prop :=
  (∀ p, p ∉ k22TokLocalW c.storage → σ.cell p = g2.memory.cell p) ∧
  ∀ e < 8, ∃ v : Int, σ.cell (inCell rin e) = .of .int v ∧ 0 ≤ v ∧ v ≤ m ∧
    ((∃ j : Fin L.topK, j.val < m ∧ inHit L bx t j e) → 0 < v)

/-- UNSIGNED helper. What the `DL:131` loop reads from the frame `g2` after `DL:128–129`. -/
structure K22TopkLoopFrame (c : Worker) (L : LayoutParams) (rank : Rank) (bx : Nat)
    (t : Fin L.numTokens) (g2 : Expr.Frame) (rin : Expr.Region) : Prop where
  topk : K22TopkInput L rank g2
  li : g2.names.lookup `i = some (.integer t.val)
  fj : g2.fixed.contains `j = Bool.false
  allocE : c.allocs.find? (·.name == `expert_idx) = some ⟨`expert_idx, .var (.string "int32") none⟩
  allocR : c.allocs.find? (·.name == `rank_idx) = some ⟨`rank_idx, .var (.string "int32") none⟩
  tid : c.tid.isSome = Bool.true
  epr : g2.names.lookup `experts_per_rank = some (.integer L.expertsPerRank)
  eb : ∃ r, g2.names.lookup `expert_begin = some (.region r) ∧
    (∀ p ∈ regionSet r, p ∉ k22TokLocalW c.storage) ∧
    Expr.eval g2 (sc `expert_begin) = .ok (.integer ((L.rankBegin bx : Int) * L.expertsPerRank))
  ee : ∃ r, g2.names.lookup `expert_end = some (.region r) ∧
    (∀ p ∈ regionSet r, p ∉ k22TokLocalW c.storage) ∧
    Expr.eval g2 (sc `expert_end) =
      .ok (.integer (((L.rankBegin bx + L.rankCount bx : Nat) : Int) * L.expertsPerRank))
  rb : ∃ r, g2.names.lookup `rank_begin_idx = some (.region r) ∧
    (∀ p ∈ regionSet r, p ∉ k22TokLocalW c.storage) ∧
    Expr.eval g2 (sc `rank_begin_idx) = .ok (.integer (L.rankBegin bx))
  inr : g2.names.lookup `is_in_rank = some (.region rin)
  inax : rin.axes = Expr.denseAxes [8]
  ind : rin.dtype = .int
  in64 : rin.int64 = Bool.false
  inW : ∀ p ∈ regionSet rin, p ∈ k22TokLocalW c.storage
  inOutE : ∀ e, inCell rin e ∉ regionSet (k22Var c `expert_idx)
  inOutR : ∀ e, inCell rin e ∉ regionSet (k22Var c `rank_idx)
  h8 : L.rankCount bx ≤ 8
  bound : L.topK < 2^31

theorem k22Var_tokLocal (c : Worker) {n : Name} (hn : n ∈ k22TokNames) :
    ∀ p ∈ regionSet (k22Var c n), p ∈ k22TokLocalW c.storage := by
  rintro p ⟨hs, hr⟩
  refine ⟨⟨c.cta, c.tid.getD 0, ?_⟩, n, hn, ?_⟩
  · rw [hs]; simp [k22Var, Allocation.addr, AllocForm.space]
  · rw [hr]; rfl

theorem topk_not_tokLocal {storage : Name → String} {rank : Rank} (o : Nat) :
    (⟨.global rank, "topk_idx", o⟩ : Addr) ∉ k22TokLocalW storage := by
  rintro ⟨⟨c, t, hs⟩, -⟩
  cases hs

/-- **One slot of the `DL:131` loop runs** (`DL:132–138`) for token `t` and slot `j`, from the
memory after the slots below `j`. -/
theorem genK22_topkBody_ok {c : Worker} {lib : Ops.Library} {L : LayoutParams} {rank : Rank}
    {bx : Nat} {t : Fin L.numTokens} {g2 : Expr.Frame} {rin : Expr.Region}
    (H : K22TopkLoopFrame c L rank bx t g2 rin) (j : Fin L.topK) {σ : DistState}
    (hσ : InMem c L bx t g2 rin j.val σ) :
    ∃ g, (stmtsFx c topkBody lib).run (expFrame g2 σ [(`j, .integer j.val)]) = .ok g ∧
      InMem c L bx t g2 rin (j.val + 1) g.memory := by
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
        exact ⟨v + 1, by simp [Wf], by omega, by push_cast; omega, fun _ => by omega⟩
      · obtain ⟨w, hw, hw0, hwm, hwp⟩ := hσ.2 e he
        refine ⟨w, ?_, hw0, by push_cast; omega, fun ⟨j', hj', hh⟩ => ?_⟩
        · show (f3.memory.putCell _ _).cell _ = _
          rw [DistState.cell_putCell_ne _ ?_, mem3 _ (H.inOutR e), hcell2]
          · exact hw
          · intro h
            have := congrArg Addr.offset h
            simp [inCell] at this
            exact hee this
        · rcases Nat.lt_or_ge j'.val j.val with hlt | hge
          · exact hwp ⟨j', hlt, hh⟩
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
      refine ⟨w, by rw [hcell2]; exact hw, hw0, by push_cast; omega, fun ⟨j', hj', hh⟩ => ?_⟩
      rcases Nat.lt_or_ge j'.val j.val with hlt | hge
      · exact hwp ⟨j', hlt, hh⟩
      · have hjj : j' = j := Fin.ext (by omega)
        subst hjj
        exact absurd (inHit_iff.1 hh).1 hG

/-- A run of iterations over `range' m n` succeeds when each step at index `m' < M` keeps an
indexed invariant. -/
theorem Fx.iter_range'_ok {β : Type} (g : Nat → β) (k : β → Fx) (I : Nat → Expr.Frame → Prop)
    (M : Nat) (hk : ∀ m f, m < M → I m f → ∃ f', (k (g m)).run f = .ok f' ∧ I (m + 1) f') :
    ∀ (n m : Nat) (f : Expr.Frame), m + n ≤ M → I m f →
      ∃ f', (Fx.iter k ((List.range' m n).map g)).run f = .ok f' ∧ I (m + n) f'
  | 0, m, f, _, hf => ⟨f, rfl, by simpa using hf⟩
  | n + 1, m, f, hm, hf => by
    obtain ⟨f1, h1, hI1⟩ := hk m f (by omega) hf
    obtain ⟨f2, h2, hI2⟩ := Fx.iter_range'_ok g k I M hk n (m + 1) f1 (by omega) hI1
    refine ⟨f2, ?_, by rwa [show m + (n + 1) = m + 1 + n by omega]⟩
    simp only [List.range'_succ, List.map_cons, Fx.iter, Fx.seq, bind, Except.bind, h1]
    exact h2

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **The `DL:131` loop runs** for token `t`, from the frame `g2` after `DL:128–129` with every
`is_in_rank` cell 0. -/
theorem genK22_topkLoop_ok {c : Worker} {lib : Ops.Library} {L : LayoutParams} {rank : Rank}
    {bx : Nat} {t : Fin L.numTokens} {g2 : Expr.Frame} {rin : Expr.Region}
    (H : K22TopkLoopFrame c L rank bx t g2 rin) (h0 : InMem c L bx t g2 rin 0 g2.memory) :
    ∃ σ', (stmtFx c (.loop [`j] `T.serial [.pos (.ident `num_topk)] topkBody) lib).run g2 =
        .ok (expFrame g2 σ' []) ∧ InMem c L bx t g2 rin L.topK σ' := by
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
    (fun n g => ∃ σ', g = expFrame g2 σ' [] ∧ InMem c L bx t g2 rin n σ') L.topK
    (fun m g hm hg => by
      obtain ⟨σ', rfl, hσ'⟩ := hg
      obtain ⟨g', hg', hI'⟩ := genK22_topkBody_ok (lib := lib) H ⟨m, hm⟩ hσ'
      refine ⟨_, ?_, g'.memory, rfl, hI'⟩
      rw [scope_expFrame]
      simp only [zero_add, List.append_nil]
      rw [hg', bind_ok_eq])
    L.topK 0 g2 (by simp) ⟨g2.memory, rfl, h0⟩
  obtain ⟨σ', rfl, hσ'⟩ := hI
  exact ⟨σ', hg, by simpa using hσ'⟩

theorem isInRank_tokLocal (c : Worker) :
    ∀ p ∈ regionSet (k22View c.storage c.cta c.tid isInRankAlloc [8]), p ∈ k22TokLocalW c.storage := by
  rintro p ⟨hs, hr⟩
  refine ⟨⟨c.cta, c.tid.getD 0, ?_⟩, `is_in_rank, by simp [k22TokNames], ?_⟩
  · rw [hs]; simp [k22View, isInRankAlloc, Allocation.addr, AllocForm.space]
  · rw [hr]; rfl

/-- **`DL:128–138` run and leave `K22InRankPos`** (the round-11 value obligation, now proved): from
every `K22BodyInvT` frame whose `W` holds the body's local cells, for a thread worker with the
`[8]` constant `ranks_per_sm` and distinct storage for `is_in_rank` against `expert_idx` and
`rank_idx`. -/
theorem genK22_tokA_inRankPos (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (W : Set Addr) (c : Worker) {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (h8 : L.ranksPerSM ≤ 8) (hW : k22TokLocalW c.storage ⊆ W) (f : Expr.Frame)
    (hf : K22BodyInvT L rank bx tx t.val W f) :
    ∃ g, (stmtsFx c tokA (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g ∧
      K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) g := by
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
  have h0 : InMem c L bx t g2 rin 0 g2.memory :=
    ⟨fun _ _ => rfl, fun e he => ⟨0, hz2 _ (inCell_mem_cells rfl he), le_rfl, by simp,
      fun ⟨_, hj0, _⟩ => absurd hj0 (Nat.not_lt_zero _)⟩⟩
  obtain ⟨σ', hl, hσ'⟩ := genK22_topkLoop_ok (lib := lib) H h0
  have htok : tokA = tokA.take 2 ++ [.loop [`j] `T.serial [.pos (.ident `num_topk)] topkBody] := by
    rw [tokA_eq]; rfl
  refine ⟨expFrame g2 σ' [], ?_, rin, ?_, ?_, fun col hc hpos => ?_⟩
  · rw [htok, stmtsFx_append_run, h2, bind_ok_eq, stmtsFx_cons_ok c lib hl]
    rfl
  · exact H.inr
  · rintro p ⟨hs, -⟩ (⟨col, -, rfl⟩ | ⟨col, -, rfl⟩) <;>
      rw [(k22φ_space_region L _).1] at hs <;>
      simp [rin, k22View, isInRankAlloc, Allocation.addr, AllocForm.space, Layout.isTokenInRankAddr,
        Layout.shRankAddr] at hs
  · obtain ⟨j, hj⟩ := localIsInRank_hit hpos
    have hc8 : col < 8 := lt_of_lt_of_le hc H.h8
    obtain ⟨v, hv, hv0, hvm, hvp⟩ := hσ'.2 col hc8
    have hcol : Expr.eval (expFrame g2 σ' []) (.integer col) = .ok (.integer col) := by
      have h31 : col < 2147483648 := by omega
      simp [Expr.eval, h31, pure, Except.pure]
      try rfl
    refine ⟨v, hvp ⟨j, j.isLt, hj⟩, eval_index1 H.inr H.inax H.ind H.in64 hcol hc8 hv ⟨by omega, ?_⟩⟩
    have := H.bound; omega

/-- **The value obligation `hval` of round 11, discharged** under the strengthened invariant. -/
theorem genK22_tokA_hval (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (W : Set Addr) (c : Worker) {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (h8 : L.ranksPerSM ≤ 8) (hW : k22TokLocalW c.storage ⊆ W) :
    ∀ f g, K22BodyInvT L rank bx tx t.val W f →
      (stmtsFx c tokA (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g →
        K22InRankPos L bx t (k22TokW L rank bx t.val ∪ k22ShW L rank bx tx) g := by
  intro f g hf hg
  obtain ⟨g', hg', hp⟩ := genK22_tokA_inRankPos L rank bx tx t W c hag hctx hk8 hst h8 hW f hf
  rw [hg] at hg'
  cases hg'
  exact hp

/-- **The token-loop body for token `t` writes the shared store of every column with a positive
hand count**, under the strengthened invariant, with the value obligation proved
(`genK22_tokA_hval`). -/
theorem genK22_tokBody_mustShT (L : LayoutParams) (rank : Rank) (bx tx : Nat) (t : Fin L.numTokens)
    (W : Set Addr) (c : Worker) {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hW : k22TokLocalW c.storage ⊆ W) (hV : k22TokW L rank bx t.val ∪ k22ShW L rank bx tx ⊆ W) :
    Fx.Must (K22BodyInvT L rank bx tx t.val W)
      {p | ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)}
      (stmtsFx c (tokA ++ [dl140Stmt]) (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  have hA : LocalAllocsIn c.storage k22TokNames W := fun n hn _ hp hr => hW ⟨hp, n, hn, hr⟩
  have hE : ∀ s ∈ tokA, Fx.Framed (K22BodyInvT L rank bx tx t.val W) W Set.univ
      (stmtFx c s (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := fun s hs =>
    genK22_tokBody_framedEachT L rank bx tx t.val W c k22Plan hctx ha t.isLt htx h8 hA hV s
      (List.mem_append_left _ hs)
  intro f hf g hg
  exact Fx.must_stmts_post c _ dl140Stmt (genK22_dl140_mustSh L rank bx tx t W c _ htx h8 hV)
    tokA hE f hf (fun g' hg' =>
      ⟨((Fx.framed_stmts c _ tokA hE f hf).2.2 g' hg').1.1.1,
        genK22_tokA_hval L rank bx tx t W c hag hctx hk8 hst h8 hW f g' hf hg'⟩) g hg

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- **`genK22_tokLoop_mustSh` without `hval`**: under the strengthened invariant `K22LoopInvT`
inside `k22TokLoopW2`, the token loop `DL:127` writes the `k22φ` image of `shRankAddr rank bx tx
col` for every strided token `t` and `col < rankCount` with `0 < localIsInRank bx t col`, in every
successful run. -/
theorem genK22_tokLoop_mustShT (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    {g0 t0 : Nat} (hag : c.agent = .thread c.cta g0 t0)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) :
    Fx.Must (K22LoopInvT L rank bx tx (k22TokLoopW2 L rank bx tx c.storage))
      {p | ∃ t ∈ L.stridedTokens tx, ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)}
      (stmtFx c tokLoop (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  rw [tokLoop_eq]
  refine Fx.must_loop (Q := fun b f => ∃ t : Fin L.numTokens,
      (t ∈ L.stridedTokens tx ∧ b = [(`i, Expr.Scalar.integer (t.val : Int))]) ∧
        K22BodyInvT L rank bx tx t.val (k22TokLoopW2 L rank bx tx c.storage) f)
    (W := k22TokLoopW2 L rank bx tx c.storage)
    (N := fun b => {p | ∃ t : Fin L.numTokens, b = [(`i, Expr.Scalar.integer (t.val : Int))] ∧
      t ∈ L.stridedTokens tx ∧ ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)})
    (l := ⟨.serial, [tokenRange], tokA ++ [dl140Stmt]⟩)
    c _ rfl (fun f σ hf hm => ?_) (fun f pl hf hp b hb f' hf' => ?_) (fun b => ?_) (fun b => ?_)
    (fun f pl hf hp => ?_)
  · obtain ⟨⟨h0, h1, h2, h3, h4, h5⟩, hx⟩ := hf
    exact ⟨⟨h0.stable (fun _ _ => rfl) rfl hm, h1, h2, h3, h4, h5⟩, hx.stable (fun _ _ => rfl) rfl hm⟩
  · obtain ⟨⟨h0, -, hi, -, hN, hT⟩, -⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    obtain ⟨t, htm, rfl⟩ := List.mem_map.1 hb
    obtain ⟨⟨h0', hj', hi', hR', -, -⟩, hx'⟩ := hf'
    refine ⟨t, ⟨htm, rfl⟩, ⟨⟨h0'.stable (fun n hn => ?_) rfl (fun _ _ => rfl), ?_, ?_⟩,
      regionsIn_ints (by simp) hR'⟩, hx'.stable (fun n hn => ?_) rfl (fun _ _ => rfl)⟩
    · simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
    · simp
    · simpa [List.contains_cons] using hj'
    · simp only [k22ExtraNames, List.mem_cons, List.not_mem_nil, or_false] at hn
      rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact lookup_cons_ne (by decide)
  · refine Fx.framed_exists fun t ht => ?_
    exact Fx.framed_stmts c _ _ (genK22_tokBody_framedEachT L rank bx tx t.val _ c k22Plan hctx ha
      t.isLt htx h8 (k22TokLoopW2_allocs L rank bx tx c.storage)
      (Set.union_subset (fun p hp => .inl (.inr ⟨t, ht.1, hp⟩)) fun p hp => .inr hp))
  · rintro f ⟨t, ⟨ht, rfl⟩, hf⟩ g hg p ⟨t', hb', -, hp⟩
    have : t' = t := by
      simp only [List.cons.injEq, Prod.mk.injEq, Expr.Scalar.integer.injEq, Nat.cast_inj,
        true_and, and_true] at hb'
      exact Fin.ext hb'.symm
    subst this
    exact genK22_tokBody_mustShT L rank bx tx t' _ c hag hctx ha hk8 hst htx h8
      (fun p hp => .inl (.inl hp))
      (Set.union_subset (fun p hp => .inl (.inr ⟨t', ht, hp⟩)) fun p hp => .inr hp) f hf g hg hp
  · obtain ⟨⟨h0, -, hi, -, hN, hT⟩, -⟩ := hf
    have htxv : intBound f (.ident `tx) = .ok (tx : Int) := by
      simp [intBound, Expr.eval, h0.tx, bind, Except.bind, pure, Except.pure]
    have hNv : intBound f (.ident `num_tokens) = .ok (L.numTokens : Int) := by
      simp [intBound, Expr.eval, hN, bind, Except.bind, pure, Except.pure]
    have hTv : intBound f (.ident `threads) = .ok 256 := by
      simp [intBound, Expr.eval, hT, bind, Except.bind, pure, Except.pure]
    unfold loopPlan at hp
    rw [genK22_tokenLoop_plan L h256 htx (intBound f) f.fixed hi htxv hNv hTv] at hp
    cases hp
    rintro p ⟨t, ht, hp⟩
    exact ⟨_, List.mem_map.2 ⟨t, ht, rfl⟩, t, rfl, ht, hp⟩

/-- The launch worker's storage separates `is_in_rank` from `expert_idx` and `rank_idx`
(`Name.toString`, as `k22Worker_storage_ne`), so `hst` of the round-23 theorems holds for every
generated thread. -/
theorem k22Worker_storage_inRank (a : ScaleArgs) :
    a.worker.storage `is_in_rank ≠ a.worker.storage `expert_idx ∧
      a.worker.storage `is_in_rank ≠ a.worker.storage `rank_idx :=
  ⟨by show (`is_in_rank : Name).toString ≠ (`expert_idx : Name).toString
      exact DSL.atomicName_toString_ne,
    by show (`is_in_rank : Name).toString ≠ (`rank_idx : Name).toString
       exact DSL.atomicName_toString_ne⟩

/-! ### Round 23 (§35, continued): the rank segment's `OccSim` without `hval`

The rank head `DL:122–125` runs from a `K22SegInv` frame with `K22SegExtra` and ends in
`K22LoopInvT` (`genK22_rankHead_post`): it binds `expert_begin`/`expert_end` to fresh one-cell
views holding `rank_begin · experts_per_rank` and `rank_end · experts_per_rank`. So
`genK22C_rankSeg_occSimT` is `genK22C_rankSeg_occSimVal` with the value premise `hval` replaced
by `K22SegExtra` and storage distinctness, which every launch thread has
(`k22Worker_storage_inRank`, `k22Worker_storage_head`). -/

/-- UNSIGNED helper (round 23). What the rank head and the token loop need at the rank segment's
start beyond `K22SegInv`: the `topk_idx` input, `experts_per_rank`, the named candidate premises
`topK < 2^31` and `(rank_begin + rank_count) · experts_per_rank < 2^31` (the `DL:125` product does
not wrap), and the body names' regions inside `k22TokLoopW2`. -/
structure K22SegExtra (L : LayoutParams) (rank : Rank) (bx tx : Nat) (storage : Name → String)
    (f : Expr.Frame) : Prop where
  topk : K22TopkInput L rank f
  epr : f.names.lookup `experts_per_rank = some (.integer L.expertsPerRank)
  bound : L.topK < 2^31
  range : (L.rankBegin bx + L.rankCount bx) * L.expertsPerRank < 2^31
  regs : RegionsIn k22TokNames (k22TokLoopW2 L rank bx tx storage) f

theorem K22Base.mono {L : LayoutParams} {rank : Rank} {bx tx : Nat} {W W' : Set Addr}
    {f : Expr.Frame} (h : K22Base L rank bx tx W f) (hW : W' ⊆ W) : K22Base L rank bx tx W' f :=
  ⟨h.tok, h.sh, h.tx, let ⟨r, h1, h2, h3⟩ := h.rb; ⟨r, h1, fun p hp hp' => h2 p hp (hW hp'), h3⟩,
    let ⟨r, h1, h2, h3⟩ := h.re; ⟨r, h1, fun p hp hp' => h2 p hp (hW hp'), h3⟩⟩

theorem k22Var_localW (c : Worker) {n : Name}
    (hn : n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx]) :
    ∀ p ∈ regionSet (k22Var c n), p ∈ k22LocalW c.storage := by
  rintro p ⟨hs, hr⟩
  refine ⟨⟨c.cta, c.tid.getD 0, ?_⟩, n, hn, ?_⟩
  · rw [hs]; simp [k22Var, Allocation.addr, AllocForm.space]
  · rw [hr]; rfl

/-- A head scalar whose storage differs from the body names' lies outside `k22TokLoopW2`. -/
theorem k22Var_notW2 (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker) {m : Name}
    (hm : ∀ n ∈ k22TokNames, c.storage m ≠ c.storage n) :
    ∀ p ∈ regionSet (k22Var c m), p ∉ k22TokLoopW2 L rank bx tx c.storage := by
  rintro p ⟨hs, hr⟩ ((⟨-, n, hn, hr'⟩ | ⟨t, -, col, -, rfl⟩) | ⟨col, -, rfl⟩)
  · rw [hr] at hr'
    simp [k22Var] at hr'
    exact hm n hn hr'
  · rw [(k22φ_space_region L _).1] at hs
    simp [k22Var, Allocation.addr, AllocForm.space, Layout.isTokenInRankAddr] at hs
  · rw [(k22φ_space_region L _).1] at hs
    simp [k22Var, Allocation.addr, AllocForm.space, Layout.shRankAddr] at hs

theorem k22Var_disj (c : Worker) {m n : Name} (h : c.storage m ≠ c.storage n) :
    ∀ p ∈ regionSet (k22Var c m), p ∉ regionSet (k22Var c n) := by
  rintro p ⟨-, hr⟩ ⟨-, hr'⟩
  rw [hr] at hr'
  simp [k22Var] at hr'
  exact h hr'

/-- **The rank head `DL:122–125` ends in `K22LoopInvT`.** -/
theorem genK22_rankHead_post (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (htid : c.tid.isSome = Bool.true)
    (hsb : ∀ n ∈ k22TokNames, c.storage `expert_begin ≠ c.storage n)
    (hse : ∀ n ∈ k22TokNames, c.storage `expert_end ≠ c.storage n)
    (hbe : c.storage `expert_begin ≠ c.storage `expert_end)
    (lib : Ops.Library) (f : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hX : K22SegExtra L rank bx tx c.storage f) :
    ∀ g, (stmtsFx c rankHead lib).run f = .ok g →
      K22LoopInvT L rank bx tx (k22TokLoopW2 L rank bx tx c.storage) g := by
  intro g hg
  obtain ⟨⟨hB, hj, hi, -, hN, hT⟩, -⟩ := hf
  set W := k22TokLoopW L rank bx tx c.storage
  have hLW : ∀ {n : Name}, n ∈ [`expert_begin, `expert_end, `is_in_rank, `expert_idx, `rank_idx] →
      ∀ p ∈ regionSet (k22Var c n), p ∈ W := fun hn p hp => .inl (.inl (k22Var_localW c hn p hp))
  have hE : Expr.eval f (.ident `experts_per_rank) = .ok (.integer L.expertsPerRank) := eval_ident hX.epr
  obtain ⟨rb, hlb, hWb, hvb⟩ := hB.rb
  obtain ⟨re, hle, hWe, hve⟩ := hB.re
  have hR := hX.range
  have hP0 : (0 : Int) ≤ (L.rankBegin bx : Int) * L.expertsPerRank := by positivity
  have hP1 : (L.rankBegin bx : Int) * L.expertsPerRank ≤
      ((L.rankBegin bx : Int) + L.rankCount bx) * L.expertsPerRank :=
    mul_le_mul_of_nonneg_right (by omega) (by positivity)
  have hP2 : ((L.rankBegin bx : Int) + L.rankCount bx) * L.expertsPerRank < 2^31 := by
    exact_mod_cast hR
  -- DL:122
  obtain ⟨g1, e1, hn1, hm1, hfl1⟩ := stmtFx_var_ok c lib htid `expert_begin (by rw [hctx]; rfl) f
  have hl1 : ∀ n, (n == `expert_begin) = Bool.false → g1.names.lookup n = f.names.lookup n :=
    fun n hn => by rw [hn1]; exact lookup_cons_ne hn
  have hm1' : ∀ p, p ∉ W → g1.memory.cell p = f.memory.cell p := fun p _ => by rw [hm1]
  -- DL:123
  have hx2 : Expr.eval g1 (.binary .mul (sc `rank_begin_idx) (.ident `experts_per_rank)) =
      .ok (.integer ((L.rankBegin bx : Int) * L.expertsPerRank)) := by
    refine eval_mul_int ?_ ?_ ⟨by omega, by omega⟩
    · rw [eval_sc_stable hlb hWb (hl1 _ (by decide)) hfl1 hm1']; exact hvb
    · exact eval_ident ((hl1 _ (by decide)).trans hX.epr)
  have hlb1 : g1.names.lookup `expert_begin = some (.region (k22Var c `expert_begin)) := by
    rw [hn1]; simp [List.lookup]
  obtain ⟨g2, e2s⟩ := step_sc_store_ok hlb1 rfl rfl rfl hx2
  obtain ⟨hn2, hv2⟩ := eval_sc_store hlb1 rfl rfl rfl hx2 ⟨by omega, by omega⟩ e2s
  have mem2 := step_store_frame hlb1 e2s
  have hfl2 : g2.floats = f.floats := (step_fields e2s).2.trans hfl1
  have hm2' : ∀ p, p ∉ W → g2.memory.cell p = f.memory.cell p := fun p hp => by
    rw [mem2 p (fun h => hp (hLW (by simp) p h)), hm1]
  -- DL:124
  obtain ⟨g3, e3, hn3, hm3, hfl3⟩ := stmtFx_var_ok c lib htid `expert_end (by rw [hctx]; rfl) g2
  have hl3 : ∀ n, (n == `expert_end) = Bool.false → (n == `expert_begin) = Bool.false →
      g3.names.lookup n = f.names.lookup n := fun n h1 h2 => by
    rw [hn3, lookup_cons_ne h1, hn2]; exact hl1 n h2
  have hfl3' : g3.floats = f.floats := hfl3.trans hfl2
  have hm3' : ∀ p, p ∉ W → g3.memory.cell p = f.memory.cell p := fun p hp => by rw [hm3]; exact hm2' p hp
  -- DL:125
  have hx4 : Expr.eval g3 (.binary .mul (sc `rank_end_idx) (.ident `experts_per_rank)) =
      .ok (.integer (((L.rankBegin bx : Int) + L.rankCount bx) * L.expertsPerRank)) := by
    refine eval_mul_int ?_ ?_ ⟨by omega, hP2⟩
    · rw [eval_sc_stable hle hWe (hl3 _ (by decide) (by decide)) hfl3' hm3']; exact hve
    · exact eval_ident ((hl3 _ (by decide) (by decide)).trans hX.epr)
  have hle3 : g3.names.lookup `expert_end = some (.region (k22Var c `expert_end)) := by
    rw [hn3]; simp [List.lookup]
  obtain ⟨g4, e4s⟩ := step_sc_store_ok hle3 rfl rfl rfl hx4
  obtain ⟨hn4, hv4⟩ := eval_sc_store hle3 rfl rfl rfl hx4 ⟨by omega, hP2⟩ e4s
  have mem4 := step_store_frame hle3 e4s
  have hfl4 : g4.floats = f.floats := (step_fields e4s).2.trans hfl3'
  have hfx4 : g4.fixed = `expert_end :: `expert_begin :: f.fixed := by
    rw [(step_fields e4s).1, stmtFx_var_fixed c lib htid `expert_end (by rw [hctx]; rfl) e3,
      (step_fields e2s).1, stmtFx_var_fixed c lib htid `expert_begin (by rw [hctx]; rfl) e1]
  have hm4' : ∀ p, p ∉ W → g4.memory.cell p = f.memory.cell p := fun p hp => by
    rw [mem4 p (fun h => hp (hLW (by simp) p h))]; exact hm3' p hp
  have hl4 : ∀ n, (n == `expert_end) = Bool.false → (n == `expert_begin) = Bool.false →
      g4.names.lookup n = f.names.lookup n := fun n h1 h2 => by rw [hn4]; exact hl3 n h1 h2
  -- the run is this one
  have hrun : (stmtsFx c rankHead lib).run f = .ok g4 := by
    show (stmtsFx c [_, _, _, _] lib).run f = _
    have e2 : (stmtFx c (.assign (.index `expert_begin [.atIndex (.integer 0)])
        (.binary .mul (sc `rank_begin_idx) (.ident `experts_per_rank))) lib).run g1 = .ok g2 := by
      simp only [stmtFx, stepFx]; exact e2s
    have e4 : (stmtFx c (.assign (.index `expert_end [.atIndex (.integer 0)])
        (.binary .mul (sc `rank_end_idx) (.ident `experts_per_rank))) lib).run g3 = .ok g4 := by
      simp only [stmtFx, stepFx]; exact e4s
    rw [stmtsFx_cons_ok c lib e1, stmtsFx_cons_ok c lib e2, stmtsFx_cons_ok c lib e3,
      stmtsFx_cons_ok c lib e4]
    rfl
  have hgg : g = g4 := by rw [hrun] at hg; exact (Except.ok.inj hg).symm
  rw [hgg]
  have hW2 := k22TokLoopW2_sub L rank bx tx c.storage
  have hbN : ∀ n ∈ k22BaseNames, g4.names.lookup n = f.names.lookup n := by
    intro n hn
    simp only [k22BaseNames, List.mem_cons, List.not_mem_nil, or_false] at hn
    rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact hl4 _ (by decide) (by decide)
  have hb4 : Expr.eval g4 (sc `expert_begin) =
      .ok (.integer ((L.rankBegin bx : Int) * L.expertsPerRank)) := by
    have hlb4 : g4.names.lookup `expert_begin = some (.region (k22Var c `expert_begin)) := by
      rw [hn4, hn3, lookup_cons_ne (by decide), hn2]; exact hlb1
    rw [eval_sc_stable (f := g2) (by rw [hn2]; exact hlb1) (k22Var_disj c hbe)
      (by rw [hlb4, hn2, hlb1]) (hfl4.trans hfl2.symm) (fun p hp => by rw [mem4 p hp, hm3])]
    exact hv2
  refine ⟨⟨hB.stable hbN hfl4 hm4' |>.mono hW2, by rw [hfx4]; simpa [List.contains_cons] using hj,
    by rw [hfx4]; simpa [List.contains_cons] using hi, ?_, (hl4 _ (by decide) (by decide)).trans hN,
    (hl4 _ (by decide) (by decide)).trans hT⟩, ⟨?_, fun o hp => k22TokLoopW_topk L rank bx tx _ o (hW2 hp),
    (hl4 _ (by decide) (by decide)).trans hX.epr,
    ⟨k22Var c `expert_begin, by rw [hn4, hn3, lookup_cons_ne (by decide), hn2]; exact hlb1,
      k22Var_notW2 L rank bx tx c hsb, hb4⟩,
    ⟨k22Var c `expert_end, by rw [hn4]; exact hle3, k22Var_notW2 L rank bx tx c hse, by
      rw [hv4]; push_cast; rfl⟩, hX.bound⟩⟩
  · intro m hm r hmem
    rw [hn4, hn3, hn2, hn1] at hmem
    rcases List.mem_cons.1 hmem with he | hmem
    · simp only [Prod.mk.injEq] at he
      rw [he.1] at hm; simp [k22TokNames] at hm
    rcases List.mem_cons.1 hmem with he | hmem
    · simp only [Prod.mk.injEq] at he
      rw [he.1] at hm; simp [k22TokNames] at hm
    exact hX.regs m hm r hmem
  · exact hX.topk.congr (hl4 _ (by decide) (by decide)) (hl4 _ (by decide) (by decide))
      (fun o => hm4' _ (k22TokLoopW_topk L rank bx tx _ o))

/-- **The rank segment writes the shared store of every positive hand count**, from a
`K22SegInv` frame with `K22SegExtra`: `genK22C_rankSeg_shWrites` without `hval`. -/
theorem genK22C_rankSeg_shWritesT (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker) {g0 t0 : Nat}
    (hag : c.agent = .thread c.cta g0 t0) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (hsb : ∀ n ∈ k22TokNames, c.storage `expert_begin ≠ c.storage n)
    (hse : ∀ n ∈ k22TokNames, c.storage `expert_end ≠ c.storage n)
    (hbe : c.storage `expert_begin ≠ c.storage `expert_end)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (f g : Expr.Frame) (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hX : K22SegExtra L rank bx tx c.storage f)
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g) :
    {p | ∃ t ∈ L.stridedTokens tx, ∃ col, col < L.rankCount bx ∧ 0 < L.localIsInRank bx t col ∧
        p = k22φ L (Layout.shRankAddr rank bx tx col)} ⊆
      (stmtsFx c (rankSeg cfg clearCfg) (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f := by
  rw [genK22C_rankSeg_eq cfg clearCfg h hr] at hrun ⊢
  exact Fx.must_stmts_post c _ tokLoop (genK22_tokLoop_mustShT L rank bx tx c hag hctx ha hk8 hst h256 htx h8)
    rankHead (fun s hs => genK22C_rankSeg_framedEach L rank bx tx c hctx ha h256 htx h8 s
      (List.mem_append_left _ hs)) f hf
    (genK22_rankHead_post L rank bx tx c hctx (by rw [worker_tid_of_agent hag]; rfl) hsb hse hbe _ f hf hX)
    g hrun

/-- **`OccSim` for the rank segment without the value premise** (`genK22C_rankSeg_occSimVal` with
`hval` discharged): from a `K22SegInv` frame with `K22SegExtra`, for a thread worker with distinct
storage for the segment's scalars and local buffer. -/
theorem genK22C_rankSeg_occSimT (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx w : Nat) (c : Worker) {g0 t0 : Nat}
    (hag : c.agent = .thread c.cta g0 t0) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (hsb : ∀ n ∈ k22TokNames, c.storage `expert_begin ≠ c.storage n)
    (hse : ∀ n ∈ k22TokNames, c.storage `expert_end ≠ c.storage n)
    (hbe : c.storage `expert_begin ≠ c.storage `expert_end)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs)
    (f g : Expr.Frame) (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hX : K22SegExtra L rank bx tx c.storage f)
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f)
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g)
    (j off seen : Nat) :
    OccSim (k22φ L) (k22Extra L rank) (k22RankCleared L rank) (Layout.layoutCta rank bx) j off seen
      (.segment (.thread (Layout.layoutCta rank bx) w tx)
        ((stmtsFx c (rankSeg cfg clearCfg)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
        ((stmtsFx c (rankSeg cfg clearCfg)
          (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f))
      (k22HandBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx))) :=
  genK22C_rankSeg_occSim cfg clearCfg h hr L rank bx tx w c hctx ha h256 htx h8 hbx hb f g hf hs hrun
    (fun col hc hz => by
      obtain ⟨t, ht, hpos⟩ := threadRankCount_pos L hz
      exact genK22C_rankSeg_shWritesT cfg clearCfg h hr L rank bx tx c hag hctx ha hk8 hst hsb hse hbe
        h256 htx h8 f g hf hX hrun ⟨t, ht, col, hc, hpos, rfl⟩) j off seen

/-- The launch worker's storage separates the rank head's scalars from each other and from the
body's names (`Name.toString`). -/
theorem k22Worker_storage_head (a : ScaleArgs) :
    (∀ n ∈ k22TokNames, a.worker.storage `expert_begin ≠ a.worker.storage n) ∧
      (∀ n ∈ k22TokNames, a.worker.storage `expert_end ≠ a.worker.storage n) ∧
      a.worker.storage `expert_begin ≠ a.worker.storage `expert_end := by
  refine ⟨fun n hn => ?_, fun n hn => ?_, ?_⟩
  · simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hn
    rcases hn with rfl | rfl | rfl <;> exact DSL.atomicName_toString_ne
  · simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hn
    rcases hn with rfl | rfl | rfl <;> exact DSL.atomicName_toString_ne
  · exact DSL.atomicName_toString_ne


/-! ### Round 24 (§36): `K22SegExtra` at the rank segment start, from the head run

The head run `DL:78–120` (`h1`, `h2`, `h3` of `genK22C_clearBarrier_curSim`) only adds bindings
whose names are in `k22HeadNames` (`genK22_head_namesExt`): the start frame's bindings stay
underneath. So at the cursor where the clear barrier's round resumes (its names are `g3`'s under
the two phase bindings, `genK22C_clearBarrier_resume_names`), the `topk_idx`, `num_topk` and
`experts_per_rank` bindings are the start frame's, and a body name `k22TokNames` is bound only if
the start frame binds it. `genK22C_segExtra_start`: `K22SegExtra` at that cursor from the start
frame's `topk_idx` input and `experts_per_rank`, the start frame binding no body name, the
`topk_idx` cells of the resumed memory equal to the start memory's, and the two named candidate
premises. -/

/-- UNSIGNED helper (round 24). `g`'s bindings are `f`'s under new ones whose names are in `Hd`. -/
def NamesExt (Hd : List Name) (f g : Expr.Frame) : Prop :=
  ∃ pre : List (Name × Expr.Scalar), g.names = pre ++ f.names ∧ ∀ x ∈ pre, x.1 ∈ Hd

theorem NamesExt.of_eq {Hd : List Name} {f g : Expr.Frame} (h : g.names = f.names) :
    NamesExt Hd f g :=
  ⟨[], by simpa using h, by simp⟩

theorem NamesExt.cons {Hd : List Name} {f g : Expr.Frame} {n : Name} {x : Expr.Scalar}
    (h : g.names = (n, x) :: f.names) (hn : n ∈ Hd) : NamesExt Hd f g :=
  ⟨[(n, x)], by simpa using h, by simpa using hn⟩

theorem NamesExt.trans {Hd : List Name} {f g k : Expr.Frame} (h1 : NamesExt Hd f g)
    (h2 : NamesExt Hd g k) : NamesExt Hd f k := by
  obtain ⟨p1, e1, h1⟩ := h1
  obtain ⟨p2, e2, h2⟩ := h2
  exact ⟨p2 ++ p1, by rw [e2, e1, List.append_assoc],
    fun x hx => (List.mem_append.1 hx).elim (h2 x) (h1 x)⟩

theorem NamesExt.lookup {Hd : List Name} {f g : Expr.Frame} (h : NamesExt Hd f g) {n : Name}
    (hn : n ∉ Hd) : g.names.lookup n = f.names.lookup n := by
  obtain ⟨pre, e, hp⟩ := h
  rw [e]
  clear e
  induction pre with
  | nil => rfl
  | cons y pre ih =>
    obtain ⟨m, v⟩ := y
    have hm : m ∈ Hd := hp (m, v) (by simp)
    rw [List.cons_append, lookup_cons_ne (beq_false_of_ne fun e => hn (by rw [e]; exact hm)),
      ih fun x hx => hp x (by simp [hx])]

theorem NamesExt.mem {Hd : List Name} {f g : Expr.Frame} (h : NamesExt Hd f g) {n : Name}
    {x : Expr.Scalar} (hn : n ∉ Hd) (hm : (n, x) ∈ g.names) : (n, x) ∈ f.names := by
  obtain ⟨pre, e, hp⟩ := h
  rw [e] at hm
  rcases List.mem_append.1 hm with h' | h'
  · exact absurd (hp _ h') hn
  · exact h'

theorem lookup_ne_none_of_mem {n : Name} {x : Expr.Scalar} :
    ∀ {l : List (Name × Expr.Scalar)}, (n, x) ∈ l → l.lookup n ≠ none
  | [], h => by simp at h
  | (m, y) :: l, h => by
    by_cases e : n = m
    · subst e; simp [List.lookup]
    · rw [lookup_cons_ne (beq_false_of_ne e)]
      rcases List.mem_cons.1 h with h | h
      · simp only [Prod.mk.injEq] at h; exact absurd h.1 e
      · exact lookup_ne_none_of_mem h

theorem stmtsFx_cons_inv (c : Worker) (lib : Ops.Library) {s : Statement} {ss : List Statement}
    {f g : Expr.Frame} (h : (stmtsFx c (s :: ss) lib).run f = .ok g) :
    ∃ g', (stmtFx c s lib).run f = .ok g' ∧ (stmtsFx c ss lib).run g' = .ok g := by
  simp only [stmtsFx, Fx.seq] at h
  cases h' : (stmtFx c s lib).run f with
  | error e => rw [h'] at h; cases h
  | ok g' => rw [h'] at h; exact ⟨g', rfl, h⟩

/-- A list of statements each of which only adds bindings named in `Hd` only adds such bindings. -/
theorem stmtsFx_namesExt (c : Worker) (lib : Ops.Library) (Hd : List Name) :
    ∀ (ss : List Statement), (∀ s ∈ ss, ∀ f g, (stmtFx c s lib).run f = .ok g → NamesExt Hd f g) →
      ∀ f g, (stmtsFx c ss lib).run f = .ok g → NamesExt Hd f g
  | [], _, f, g, h => by
    have e : (stmtsFx c [] lib).run f = .ok f := rfl
    rw [e] at h
    cases h
    exact NamesExt.of_eq rfl
  | s :: ss, hs, f, g, h => by
    obtain ⟨g', e1, e2⟩ := stmtsFx_cons_inv c lib h
    exact (hs s (List.mem_cons_self ..) f g' e1).trans
      (stmtsFx_namesExt c lib Hd ss (fun s' h' => hs s' (List.mem_cons_of_mem _ h')) g' g e2)

theorem stmtFx_index_namesExt (c : Worker) (lib : Ops.Library) (Hd : List Name) {n : Name}
    {cs : List Index} {x : Value} (f g : Expr.Frame)
    (h : (stmtFx c (.assign (.index n cs) x) lib).run f = .ok g) : NamesExt Hd f g := by
  simp only [stmtFx, stepFx] at h
  exact NamesExt.of_eq (step_assign_index_names h)

theorem stmtFx_var_namesExt (c : Worker) (lib : Ops.Library) (htid : c.tid.isSome = Bool.true)
    (Hd : List Name) {n : Name}
    (hn : c.allocs.find? (·.name == n) = some ⟨n, .var (.string "int32") none⟩) (hd : n ∈ Hd)
    (f g : Expr.Frame)
    (h : (stmtFx c (.assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])) lib).run f =
      .ok g) : NamesExt Hd f g := by
  obtain ⟨g', e, hn', -⟩ := stmtFx_var_ok c lib htid n hn f
  rw [e] at h
  cases h
  exact NamesExt.cons hn' hd

/-- UNSIGNED helper (round 24). The names the head `DL:78–120` binds. -/
def k22HeadNames : List Name := k22Head8Names ++ k22RankHeadNames ++ [`tokens_per_rank_per_thread]

/-- **The head run `DL:78–120` only adds bindings named in `k22HeadNames`** (round 24): for the
head runs `h1`, `h2`, `h3` of `genK22C_clearBarrier_curSim` from a `K22StartFrame`, the end frame
`g3`'s bindings are the start frame's under new ones of head names. -/
theorem genK22_head_namesExt (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) {tx g : Nat} (htx : tx < 256) (c : Worker)
    (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts) (hag : c.agent = .thread c.cta g tx)
    (htid : c.tid.isSome = Bool.true) (f : Expr.Frame) (hf : K22StartFrame f) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx c ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f = .ok g1)
    (h2 : (stmtsFx c (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run g1 = .ok g2)
    (h3 : (stmtsFx c ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run g2 = .ok g3) :
    NamesExt k22HeadNames f g3 := by
  let lib := Ops.threadLibraryAt c.mode c.support c.rounding k22Plan
  -- DL:78–88
  obtain ⟨f3, e3, hn3, -⟩ := genK22_lowHead3_frame cfg clearCfg htx c lib hctx hk f hf
  rw [k22LowBody_take8_split, stmtsFx_append_run, e3] at h1
  change (stmtsFx c [dl89, dl90a, dl91, dl93a, dl93] lib).run f3 = .ok g1 at h1
  have x3 : NamesExt k22HeadNames f f3 := by
    refine ⟨[(expShAlloc.name, .region (k22View c.storage c.cta c.tid expShAlloc [256, 4])),
      (`tx, .integer (tx : Int)), (SyncCut.threadsName, .integer ((256 : Nat) : Int))], hn3, ?_⟩
    intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl <;> dsimp only <;> decide
  -- DL:89–93
  have x1 : NamesExt k22HeadNames f3 g1 := by
    refine stmtsFx_namesExt c lib _ _ (fun s hs f' g' hg => ?_) f3 g1 h1
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl
    · rw [dl89_eq] at hg; exact NamesExt.of_eq (invoke_fields c _ _ hg).1
    · exact stmtFx_var_namesExt c lib htid _ (by rw [hctx]; rfl) (by decide) f' g' hg
    · exact stmtFx_index_namesExt c lib _ f' g' hg
    · exact stmtFx_var_namesExt c lib htid _ (by rw [hctx]; rfl) (by decide) f' g' hg
    · exact stmtFx_index_namesExt c lib _ f' g' hg
  -- DL:111–116
  rw [k22RankHead_eq] at h2
  have x2 : NamesExt k22HeadNames g1 g2 := by
    refine stmtsFx_namesExt c lib _ _ (fun s hs f' g' hg => ?_) g1 g2 h2
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl | rfl
    · exact stmtFx_var_namesExt c lib htid _ (by rw [hctx]; rfl) (by decide) f' g' hg
    · exact stmtFx_index_namesExt c lib _ f' g' hg
    · exact stmtFx_var_namesExt c lib htid _ (by rw [hctx]; rfl) (by decide) f' g' hg
    · exact stmtFx_index_namesExt c lib _ f' g' hg
    · exact stmtFx_var_namesExt c lib htid _ (by rw [hctx]; rfl) (by decide) f' g' hg
    · exact stmtFx_index_namesExt c lib _ f' g' hg
  -- DL:119–120
  rw [k22RankArm_take2 cfg clearCfg h] at h3
  obtain ⟨g', e', hn'⟩ := genK22_rankArm2_ok c hag htx hctx hk g2
  rw [e'] at h3
  cases h3
  exact x3.trans (x1.trans (x2.trans (NamesExt.cons hn' (by decide))))

/-- **`K22SegExtra` at the rank segment start** (round 24). For the head runs `h1`, `h2`, `h3` of
`genK22C_clearBarrier_curSim` from a `K22StartFrame` `f0`, and a cursor `p2` whose names are the
end frame `g3`'s under the two phase bindings (the resumed cursor of
`genK22C_clearBarrier_resume_names`): `K22SegExtra` holds at `p2` in every memory `σ` whose
`topk_idx` cells are `f0`'s, when `f0` holds the `topk_idx` input, binds `experts_per_rank` to its
value and binds no body name, under the two named candidate premises. -/
theorem genK22C_segExtra_start (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (L : LayoutParams) (rank : Rank) (bx : Nat) {tx g : Nat}
    (htx : tx < 256) (c : Worker) (hctx : c.allocs = k22Allocs) (hk : K22Consts c.consts)
    (hag : c.agent = .thread c.cta g tx) (htid : c.tid.isSome = Bool.true)
    (f0 : Expr.Frame) (hf : K22StartFrame f0) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx c ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run f0 = .ok g1)
    (h2 : (stmtsFx c (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run g1 = .ok g2)
    (h3 : (stmtsFx c ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run g2 = .ok g3)
    {p2 : Cursor}
    (hnames : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g3.names)
    (σ : DistState) (htopk : K22TopkInput L rank f0)
    (hcells : ∀ o, σ.cell ⟨.global rank, "topk_idx", o⟩ = f0.memory.cell ⟨.global rank, "topk_idx", o⟩)
    (hepr : f0.names.lookup `experts_per_rank = some (.integer L.expertsPerRank))
    (hfree : ∀ m ∈ k22TokNames, f0.names.lookup m = none)
    (hbound : L.topK < 2^31) (hrange : (L.rankBegin bx + L.rankCount bx) * L.expertsPerRank < 2^31) :
    K22SegExtra L rank bx tx c.storage (p2.frame σ) := by
  have hX := genK22_head_namesExt cfg clearCfg h htx c hctx hk hag htid f0 hf h1 h2 h3
  have hl : ∀ n, n ∉ k22HeadNames → (n == SyncCut.phaseName) = Bool.false →
      (p2.frame σ).names.lookup n = f0.names.lookup n := fun n hn hp => by
    show p2.names.lookup n = _
    rw [hnames, lookup_cons_ne hp, lookup_cons_ne hp]
    exact hX.lookup hn
  refine ⟨htopk.congr (hl _ (by decide) (by decide)) (hl _ (by decide) (by decide)) hcells,
    (hl _ (by decide) (by decide)).trans hepr, hbound, hrange, ?_⟩
  intro m hm r hmem
  have hmH : m ∉ k22HeadNames := by
    simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl | rfl <;> decide
  have hmP : m ≠ SyncCut.phaseName := by
    simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl | rfl <;> decide
  change (m, Expr.Scalar.region r) ∈ p2.names at hmem
  rw [hnames] at hmem
  rcases List.mem_cons.1 hmem with he | hmem
  · simp only [Prod.mk.injEq] at he; exact absurd he.1 hmP
  rcases List.mem_cons.1 hmem with he | hmem
  · simp only [Prod.mk.injEq] at he; exact absurd he.1 hmP
  exact absurd (hfree m hm) (lookup_ne_none_of_mem (hX.mem hmH hmem))

/-- **`K22SegExtra` at the rank segment start of a launch thread** (round 24). `genK22C_segExtra_start`
for a start frame `f0` of `ScaleArgs.toExecFrame` with the grid binder `bx`: the premises on `f0`'s
bindings are premises on the environment's `ScaleArgs.tensors`, which binds `experts_per_rank` to
its value and none of the body names `k22TokNames`. -/
theorem genK22C_segExtra_launch (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (L : LayoutParams) (rank : Rank) (bx : Nat) {tx g : Nat}
    (htx : tx < 256) (a : ScaleArgs) (hctx : a.worker.allocs = k22Allocs) (hk : K22Consts a.consts)
    (hag : a.worker.agent = .thread a.worker.cta g tx) (htid : a.worker.tid.isSome = Bool.true)
    {σ0 : DistState} {f0 : Expr.Frame} (hf0 : a.toExecFrame σ0 none = .ok f0)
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
    (hepr : a.tensors.lookup `experts_per_rank = some (.integer L.expertsPerRank))
    (hfree : ∀ m ∈ k22TokNames, a.tensors.lookup m = none)
    (hbound : L.topK < 2^31) (hrange : (L.rankBegin bx + L.rankCount bx) * L.expertsPerRank < 2^31) :
    K22SegExtra L rank bx tx a.worker.storage (p2.frame σ) :=
  genK22C_segExtra_start cfg clearCfg h L rank bx htx a.worker hctx (by rw [k22Worker_consts]; exact hk)
    hag htid f0 hf h1 h2 h3 hnames σ htopk hcells
    ((k22Frame_lookup hf0 hbs (by decide)).trans hepr)
    (fun m hm => by
      have hmb : m ≠ `bx := by
        simp only [k22TokNames, List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl | rfl <;> decide
      rw [k22Frame_lookup hf0 hbs hmb]
      exact hfree m hm)
    hbound hrange

/-! ### Round 24 (§36, continued): the head's memory carried to the run configuration

Join item 5. A `genLaunchC` thread at its start cursor makes its first step as a segment: the
step's memory is the segment's, which is the head walk's end frame `g3`'s memory
(`genK22C_clearBarrier_walkRun`: the head walk `DL:78–120` runs to `g3` and stops at the clear
barrier). `genK22C_clearBarrier_segMem`: every step of that thread from a configuration whose
cursor is `p` ends in a configuration whose memory is `g3.memory`. So the configuration after the
head's segment holds `g3`'s value in every cell, in particular in each head scalar's cell
`{(k22Var w n).base with offset := 0}`, which is the premise `hs` of the join. -/

/-- **The head walk runs to `g3`** (round 24): under the premises of
`genK22C_clearBarrier_curSim`, the nested walk of the start cursor `p` runs the head `DL:78–120`
from `p.frame σ` to `g3` and returns the clear barrier with the rest of the body. -/
theorem genK22C_clearBarrier_walkRun (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {c : Cta} {g t : Nat}
    {tx : Nat} (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {g1 g2 g3 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx ctx (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (h3 : (stmtsFx ctx ((armOf (dl118C cfg clearCfg)).take 2)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g2 = .ok g3)
    (hn : SyncCut.threadsOf g3.names = .ok 256) (hk : SyncCut.phaseOf g3.names = .ok 0) :
    (Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run
        (p.frame σ) =
      .ok (g3, barrier :: ((armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16)) := by
  obtain ⟨-, -, -, -, -, -, -, -, -, hsite⟩ := genK22C_body_split cfg clearCfg h he hr
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  let rest := (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16
  have hres : (Nested.resume p (barrier :: rest)).rest = Cursor.syncThreads :: rest := by
    show (barrier :: rest).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hk0 : SyncCut.phaseOf g3.names = .ok (2 * 0) := hk
  obtain ⟨k1, hk1, -⟩ := Cursor.syncThreads_round (p := Nested.resume p (barrier :: rest))
    (layout := layout) hag (by simp [Nested.resume, hterm]) hres hn hk0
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
  have hchk : Nested.check ctx layout p (barrier :: rest) g3 = .ok () := by
    simp only [Nested.check, hk1]
    rfl
  rw [hw]
  simp only [Walk.seq, hpend, LocalWord.writeback, Fx.ok]
  have hb1 : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String (Expr.Frame × List Statement)),
      (Except.ok x >>= k) = k x := fun _ _ => rfl
  rw [hb1, htodo, hsig]
  erw [hwalk]
  simp only [Functor.map, Except.map]
  erw [hchk]

/-- **The head's memory in the run configuration** (round 24, join item 5). For a participating
thread `a` of `genLaunchC` whose cursor in configuration `s` is the start cursor `p`, under the
premises of `genK22C_clearBarrier_curSim` on `p.frame s.mem`: every step of `a` from `s` ends in a
configuration whose memory is the head walk's end frame `g3`'s memory. -/
theorem genK22C_clearBarrier_segMem (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    {s u : Config (Except String Cursor)} {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) {c : Cta} {g t tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : a.worker.agent = .thread c g t)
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
    (hst : step (genLaunchC env σL threads cfg clearCfg) s (.agent a.threadAgent) u) :
    u.mem = g3.memory := by
  cases hst with
  | segment atPC code owner access success =>
    rw [hpc] at atPC
    cases atPC
    subst code
    have hw := genK22C_clearBarrier_walkRun cfg clearCfg h he hr a.worker a.signalRegion p htodo hsig
      hpend hterm hag s.mem h1 hg1 h2 hg2 h3 hn hk
    rw [(genLaunchC_program_nested hth (.inl hloop)).1] at success
    simp only [Nested.program, Fx.segment, Walk.fx] at success
    change (Prod.fst <$> (Nested.walk a.worker a.signalRegion p _).run (p.frame s.mem)).toOption.map
      (·.memory) = _ at success
    rw [hw] at success
    simp only [Functor.map, Except.map, Except.toOption, Option.map_some, Option.some.injEq] at success
    exact success.symm
  | fire atPC => rw [hpc] at atPC; cases atPC

/-! ### Round 24 (§36, continued): reading a head scalar in a later memory

Helpers for the join (`genK22C_seg_scalar_join`, which lands in the Drf module with #2915's
`genK22C_var_frame_barrier`): a head scalar `n[0]`, bound to a one-cell view, reads only the
view's cell 0 (`indexCell_sc0`), so it evaluates alike in two frames with the same binding, float
layer and value in that cell (`eval_sc_cell0`). -/

theorem indexCell_sc0 (f : Expr.Frame) (n : Name) (r : Expr.Region)
    (hn : f.names.lookup n = some (.region r)) (hax : r.axes = [⟨1, 1⟩]) :
    Expr.indexCell f n [.atIndex (.integer 0)] = {{ r.base with offset := r.base.offset + 0 }} := by
  unfold Expr.indexCell
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
  simp only [hn, Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
  simp [select_cell0 r hax]

theorem eval_sc_cell0 {f g : Expr.Frame} {n : Name} {r : Expr.Region}
    (hl : f.names.lookup n = some (.region r)) (hax : r.axes = [⟨1, 1⟩])
    (hln : g.names.lookup n = f.names.lookup n) (hfl : g.floats = f.floats)
    (hm : g.memory.cell { r.base with offset := r.base.offset + 0 } =
      f.memory.cell { r.base with offset := r.base.offset + 0 }) :
    Expr.eval g (sc n) = Expr.eval f (sc n) := by
  rw [eval_sc_congr (f := { f with memory := g.memory }) hln rfl hfl]
  refine (Expr.eval_congr f g.memory (sc n) fun p hp => ?_).1
  have hp2 : p ∈ Expr.indexCell f n [.atIndex (.integer 0)] := by
    simpa [sc, Expr.evalReads, Expr.indexReads] using hp
  rw [indexCell_sc0 f n r hl hax] at hp2
  rw [Set.mem_singleton_iff.1 hp2]
  exact hm.symm

/-! ### Round 25 (§37): the K22 simulation relation and its step lemma

The relation `SimRelT` between a configuration `s` of the generated launch and a configuration
`u` of the hand launch `lh`, in the step-to-run form of plan §6: `u` is reachable from the hand
initial configuration; each generated thread `(c, tx / 32, tx)` is related to the hand thread
`(c, 0, tx)` by a per-thread relation `TR` (for K22, a `CurSim` of one of its phases); the
generated history is a sequence of occurrences, each related by `Occ` (for K22, an `OccSim`) to a
block of the hand history's events; neither side has a pending transfer. `sim_step_fwd` is the
composition: one generated step of thread `(c, tx / 32, tx)` that the per-thread obligation
`LocalStep` simulates by a run of the hand thread `(c, 0, tx)` alone preserves the whole
relation, because neither step changes another thread's cursor. -/

/-- A hand segment occurrence (the hand segments are empty, `k22EmptySeg`). -/
def occIsSeg : Occurrence → Bool
  | .segment .. => Bool.true
  | _ => Bool.false

/-- The hand history's events, the hand segments dropped. -/
def handEvents (h : List Occurrence) : List Occurrence := h.filter (fun y => !occIsSeg y)

/-- Whether an occurrence is an event issued by program agent `a`. -/
def issuedBy (a : Agent) : Occurrence → Bool
  | .issued b _ => decide (b = a)
  | _ => Bool.false

/-- UNSIGNED helper (round 26). The number of events program agent `a` issued in the history `h`.
On a K22 thread these are its barrier halves, so before an occurrence it is that occurrence's
`seen` (`K22Occ`). -/
def seenOf (h : List Occurrence) (a : Agent) : Nat := h.countP (issuedBy a)

theorem seenOf_append (h new : List Occurrence) (a : Agent) :
    seenOf (h ++ new) a = seenOf h a + seenOf new a := List.countP_append ..

/-- Occurrences of other program agents leave `a`'s count unchanged. -/
theorem seenOf_append_other {h new : List Occurrence} {a : Agent}
    (hn : ∀ x ∈ new, x.program? ≠ some a) : seenOf (h ++ new) a = seenOf h a := by
  rw [seenOf_append, Nat.add_eq_left, seenOf, List.countP_eq_zero]
  intro x hx
  cases x with
  | issued b e =>
    have := hn _ hx
    simp only [Occurrence.program?, ne_eq, Option.some.injEq] at this
    simp [issuedBy, this]
  | segment => simp [issuedBy]
  | delivered => simp [issuedBy]

/-- UNSIGNED helper (round 26). The block relation of a history, each occurrence judged with the
history before it: `HistRel Occ pre xs bs` relates `xs` (following `pre`) to the blocks `bs`. -/
def HistRel (Occ : List Occurrence → Occurrence → List Occurrence → Prop) :
    List Occurrence → List Occurrence → List (List Occurrence) → Prop
  | _, [], [] => True
  | pre, x :: xs, b :: bs => Occ pre x b ∧ HistRel Occ (pre ++ [x]) xs bs
  | _, _, _ => False

theorem histRel_append {Occ : List Occurrence → Occurrence → List Occurrence → Prop} :
    ∀ {pre l₁ : List Occurrence} {m₁ : List (List Occurrence)} {l₂ : List Occurrence}
      {m₂ : List (List Occurrence)}, HistRel Occ pre l₁ m₁ → HistRel Occ (pre ++ l₁) l₂ m₂ →
      HistRel Occ pre (l₁ ++ l₂) (m₁ ++ m₂)
  | pre, [], [], _, _, _, h₂ => by simpa using h₂
  | _, [], _ :: _, _, _, h₁, _ => h₁.elim
  | _, _ :: _, [], _, _, h₁, _ => h₁.elim
  | pre, x :: xs, b :: bs, _, _, h₁, h₂ =>
    ⟨h₁.1, histRel_append h₁.2 (by simpa [List.append_assoc] using h₂)⟩

/-- UNSIGNED helper (round 25; round 26: history-aware). The simulation relation, generic in the
per-thread relation `TR` and the occurrence-block relation `Occ`. Both see the generated history:
`TR` the whole history, `Occ` the history before the occurrence (`HistRel`). -/
structure SimRelT {P Q : Type} (lh : Launch Q) (initH : DistState)
    (TR : List Occurrence → Cta → Nat → Option (VeriTile.Dist.Cursor P) →
      Option (VeriTile.Dist.Cursor Q) → Prop)
    (Occ : List Occurrence → Occurrence → List Occurrence → Prop) (s : Config P) (u : Config Q) :
    Prop where
  handRun : ∃ cs, Run lh (lh.initial initH) cs u
  pcDomG : ∀ a, (s.pc a).isSome → ∃ c tx, a = .thread c (tx / 32) tx
  pcDomH : ∀ a, (u.pc a).isSome → ∃ c tx, a = .thread c 0 tx
  pcSim : ∀ c tx, TR s.history c tx (s.pc (.thread c (tx / 32) tx)) (u.pc (.thread c 0 tx))
  histSim : ∃ bs : List (List Occurrence), handEvents u.history = bs.flatten ∧
    HistRel Occ [] s.history bs
  pendG : s.pending = []
  pendU : u.pending = []

/-- UNSIGNED helper (round 26). What one step of generated thread `(c, tx / 32, tx)` from `s` to
`s'` must be matched by: a run of hand thread `(c, 0, tx)` alone from `u`, which re-establishes that
thread's `TR`, appends to the generated history occurrences of the thread itself that `Occ`
relates to the blocks the hand run appends, and leaves no pending transfer. -/
abbrev LocalResult {P Q : Type} (lh : Launch Q)
    (TR : List Occurrence → Cta → Nat → Option (VeriTile.Dist.Cursor P) →
      Option (VeriTile.Dist.Cursor Q) → Prop)
    (Occ : List Occurrence → Occurrence → List Occurrence → Prop) (s s' : Config P) (u : Config Q)
    (c : Cta) (tx : Nat) : Prop :=
  ∃ cs u' new bs, Run lh u cs u' ∧ (∀ x ∈ cs, x = .agent (.thread c 0 tx)) ∧
    s'.history = s.history ++ new ∧ (∀ x ∈ new, x.program? = some (.thread c (tx / 32) tx)) ∧
    handEvents u'.history = handEvents u.history ++ bs.flatten ∧ HistRel Occ s.history new bs ∧
    TR s'.history c tx (s'.pc (.thread c (tx / 32) tx)) (u'.pc (.thread c 0 tx)) ∧
    s'.pending = [] ∧ u'.pending = []

/-- UNSIGNED helper (round 25; round 26: `LocalResult`). The per-thread obligation: every step of
a generated thread `(c, tx / 32, tx)` from a related pair has a `LocalResult`. -/
def LocalStep {P Q : Type} (lg : Launch P) (lh : Launch Q) (initH : DistState)
    (TR : List Occurrence → Cta → Nat → Option (VeriTile.Dist.Cursor P) →
      Option (VeriTile.Dist.Cursor Q) → Prop)
    (Occ : List Occurrence → Occurrence → List Occurrence → Prop) : Prop :=
  ∀ {s : Config P} {u : Config Q} {c : Cta} {tx : Nat} {s' : Config P},
    SimRelT lh initH TR Occ s u → step lg s (.agent (.thread c (tx / 32) tx)) s' →
    LocalResult lh TR Occ s s' u c tx

/-- UNSIGNED helper (round 26). `TR` ignores occurrences of other program agents. -/
def TRFrame {P Q : Type}
    (TR : List Occurrence → Cta → Nat → Option (VeriTile.Dist.Cursor P) →
      Option (VeriTile.Dist.Cursor Q) → Prop) : Prop :=
  ∀ h new c tx gc hc, (∀ x ∈ new, x.program? ≠ some (.thread c (tx / 32) tx)) →
    TR h c tx gc hc → TR (h ++ new) c tx gc hc

theorem run_append' {P : Type} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (h₁ : Run l s cs₁ t) (h₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction h₁ with
  | nil => exact h₂
  | cons st _ ih => exact .cons st (ih h₂)

/-- A step of agent `a` changes no other agent's cursor. -/
theorem step_pc_frame {P : Type} {l : Launch P} {s t : Config P} {a : Agent}
    (h : step l s (.agent a) t) : ∀ b, b ≠ a → t.pc b = s.pc b := by
  intro b hb
  cases h with
  | segment => exact Function.update_of_ne hb _ _
  | fire => exact Function.update_of_ne hb _ _

/-- A run of agent `a` alone changes no other agent's cursor. -/
theorem run_pc_frame {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule} {a : Agent}
    (r : Run l s cs u) (hcs : ∀ x ∈ cs, x = .agent a) : ∀ b, b ≠ a → u.pc b = s.pc b := by
  induction r with
  | nil => intro _ _; rfl
  | @cons s t u c cs st _ ih =>
    intro b hb
    have hc : c = .agent a := hcs c (List.mem_cons_self ..)
    subst hc
    rw [ih (fun x hx => hcs x (List.mem_cons_of_mem _ hx)) b hb, step_pc_frame st b hb]

/-- UNSIGNED helper (round 25). **`sim_step_fwd`**: under the per-thread obligation, every step
of the generated launch from a related pair is matched by a hand run to a related pair. A delivery
step cannot occur, because the generated side has no pending transfer. -/
theorem sim_step_fwd {P Q : Type} {lg : Launch P} {lh : Launch Q} {initH : DistState}
    {TR : List Occurrence → Cta → Nat → Option (VeriTile.Dist.Cursor P) →
      Option (VeriTile.Dist.Cursor Q) → Prop}
    {Occ : List Occurrence → Occurrence → List Occurrence → Prop}
    (hloc : LocalStep lg lh initH TR Occ) (hfr : TRFrame TR) {s s' : Config P} {u : Config Q} {ch : Choice}
    (hR : SimRelT lh initH TR Occ s u) (hst : step lg s ch s') :
    ∃ cs u', Run lh u cs u' ∧ SimRelT lh initH TR Occ s' u' := by
  cases ch with
  | delivery i =>
    cases hst with
    | deliver hout => rw [hR.pendG] at hout; exact absurd hout (by simp)
  | agent a =>
    have hsome : (s.pc a).isSome := by
      cases hst with
      | segment atPC => rw [atPC]; rfl
      | fire atPC => rw [atPC]; rfl
    obtain ⟨c, tx, rfl⟩ := hR.pcDomG a hsome
    obtain ⟨cs, u', new, bs, hrun, hcs, hhs, hown, hhu, hocc, htr, hpg, hpu⟩ := hloc hR hst
    have fG := step_pc_frame hst
    have fH := run_pc_frame hrun hcs
    obtain ⟨cs0, hrun0⟩ := hR.handRun
    obtain ⟨bs0, hb0, hf0⟩ := hR.histSim
    refine ⟨cs, u', hrun, ⟨⟨cs0 ++ cs, run_append' hrun0 hrun⟩, ?_, ?_, ?_,
      ⟨bs0 ++ bs, by rw [hhu, hb0, List.flatten_append],
        by rw [hhs]; exact histRel_append hf0 (by simpa using hocc)⟩,
      hpg, hpu⟩⟩
    · intro b hb
      by_cases hba : b = .thread c (tx / 32) tx
      · exact ⟨c, tx, hba⟩
      · rw [fG b hba] at hb; exact hR.pcDomG b hb
    · intro b hb
      by_cases hba : b = .thread c 0 tx
      · exact ⟨c, tx, hba⟩
      · rw [fH b hba] at hb; exact hR.pcDomH b hb
    · intro c' tx'
      by_cases hct : c' = c ∧ tx' = tx
      · obtain ⟨rfl, rfl⟩ := hct; exact htr
      · have h1 : Agent.thread c' (tx' / 32) tx' ≠ .thread c (tx / 32) tx := by
          intro h; simp only [Agent.thread.injEq] at h; exact hct ⟨h.1, h.2.2⟩
        have h2 : Agent.thread c' 0 tx' ≠ .thread c 0 tx := by
          intro h; simp only [Agent.thread.injEq] at h; exact hct ⟨h.1, h.2.2⟩
        rw [fG _ h1, fH _ h2, hhs]
        exact hfr _ _ _ _ _ _ (fun x hx h => h1 (Option.some.inj ((hown x hx).symm.trans h)).symm)
          (hR.pcSim c' tx')

/-- UNSIGNED helper (round 25). **`sim_run_fwd`**: every run of the generated launch from a related
pair is matched by a hand run to a related pair. -/
theorem sim_run_fwd {P Q : Type} {lg : Launch P} {lh : Launch Q} {initH : DistState}
    {TR : List Occurrence → Cta → Nat → Option (VeriTile.Dist.Cursor P) →
      Option (VeriTile.Dist.Cursor Q) → Prop}
    {Occ : List Occurrence → Occurrence → List Occurrence → Prop}
    (hloc : LocalStep lg lh initH TR Occ) (hfr : TRFrame TR) {s s' : Config P} {cs : Schedule} (r : Run lg s cs s') :
    ∀ {u : Config Q}, SimRelT lh initH TR Occ s u →
      ∃ cs' u', Run lh u cs' u' ∧ SimRelT lh initH TR Occ s' u' := by
  induction r with
  | nil => intro u hR; exact ⟨[], u, .nil _, hR⟩
  | cons st _ ih =>
    intro u hR
    obtain ⟨cs1, u1, hr1, hR1⟩ := sim_step_fwd hloc hfr hR st
    obtain ⟨cs2, u2, hr2, hR2⟩ := ih hR1
    exact ⟨cs1 ++ cs2, u2, run_append' hr1 hr2, hR2⟩

/-- UNSIGNED helper (round 25). The relation at the start: the two initial configurations are
related when their start cursors are, each start is a thread of the right shape, and the
generated launch's initial memory is any `σ0`. -/
theorem simRelT_init {P Q : Type} {lg : Launch P} {lh : Launch Q} {initH σ0 : DistState}
    {TR : List Occurrence → Cta → Nat → Option (VeriTile.Dist.Cursor P) →
      Option (VeriTile.Dist.Cursor Q) → Prop}
    {Occ : List Occurrence → Occurrence → List Occurrence → Prop}
    (hdG : ∀ a, (lg.start a).isSome → ∃ c tx, a = .thread c (tx / 32) tx)
    (hdH : ∀ a, (lh.start a).isSome → ∃ c tx, a = .thread c 0 tx)
    (htr : ∀ c tx, TR [] c tx ((lg.start (.thread c (tx / 32) tx)).map VeriTile.Dist.Cursor.ready)
      ((lh.start (.thread c 0 tx)).map VeriTile.Dist.Cursor.ready)) :
    SimRelT lh initH TR Occ (lg.initial σ0) (lh.initial initH) := by
  refine ⟨⟨[], .nil _⟩, fun a ha => hdG a ?_, fun a ha => hdH a ?_, htr, ⟨[], rfl, trivial⟩, rfl, rfl⟩
  · simpa [Launch.initial] using ha
  · simpa [Launch.initial] using ha

/-! ### Round 25 (§37, continued): the K22 instance

`k22J L bx` is the hand phase and the clear-barrier offset of CTA `bx`'s threads: `0` on an expert
CTA (`bx < L.smBegin`, no clear barrier before the DL-85 expert barrier,
`genK22C_expertBarrier_curSim_frame`), `1` on a rank CTA (one clear barrier before the DL-85 rank
barrier, hand phase `1`, `genK22C_rankBarrier_curSim`). -/

def k22J (L : LayoutParams) (bx : Nat) : Nat := if bx < L.smBegin then 0 else 1

/-- The statements a rank-CTA thread resumes with after the clear barrier (`DL:122` on). -/
def k22RankRest (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : List Statement :=
  (armOf (dl118C cfg clearCfg)).drop 3 ++ (genBodyC cfg clearCfg).drop 16

/-- UNSIGNED (round 33). The statements an expert-CTA thread resumes with after the DL-85 expert
barrier: the reduction `DL:103–108` (the expert arm after the barrier) and the statements after
the `DL:95` branch (the head `DL:110–116`, the `DL:118` rank branch and the rest). -/
def k22ExpPost (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) : List Statement :=
  (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9

/-- UNSIGNED (round 33). The pin of a cursor between the halves of the DL-85 expert barrier: the
call left before `k22ExpPost`, no signal names, and the phase binding `1` on top of the names. -/
def K22MidPin (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (p : Cursor) : Prop :=
  p.rest = Cursor.syncThreads :: k22ExpPost cfg clearCfg ∧ p.signals = [] ∧
    ∃ ns, p.names = (SyncCut.phaseName, .integer 1) :: ns

/-- UNSIGNED (round 33). The pin of the cursor the return of the DL-85 expert barrier resumes
with: `k22ExpPost` to run, no signal names, and the phase bindings `2` and `1` on top of the
names. -/
def K22PostPin (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (p : Cursor) : Prop :=
  p.todo = k22ExpPost cfg clearCfg ∧ p.signals = [] ∧
    ∃ ns, p.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: ns

/-- UNSIGNED helper (round 26). The count pin of thread `tx` of CTA `bx` (in `c`) that has issued
`n` events, while its hand thread is still at its start PC: a ready generated cursor holds the
whole lowered body when `n = 0` and, on a rank CTA, the statements after the clear barrier when
`n = 2`; a waiting one waits at the clear-barrier half `n`, so `n < 2 · k22J L bx`. Round 31
(past count 2, with `CurSim.betweenHalves`): a ready generated cursor whose hand thread is at
`.expBarWait` (`K22MidHand`) has issued the arrival of hand phase `k22J L bx` and nothing after,
so `n = 2 · k22J L bx + 1`. Round 32 (count pins, unsigned): a waiting generated cursor whose hand
thread waits too (`CurSim.atBarrier`) is at half `n` of hand phase `n / 2 = k22J L bx`, so `n` is 2
or 3 on a rank CTA and 0 or 1 on an expert CTA; a ready generated cursor whose hand thread is at
`afterWaitPC` (`afterBarrier`, `afterExpBarrier`) has issued `2 · k22J L bx + 2` events (4 on a
rank CTA); and a ready generated cursor at count 1 whose hand thread is at its start PC (between
the clear-barrier halves of a rank CTA) has an empty local prefix and no pending word, so its
segment is empty (`Nested.program_segment_nil`). Round 33 (the resumed cursor pinned, unsigned): on
an expert CTA (`k22J L bx = 0`), the continuation of the arrival (both threads waiting, count 0)
and a ready cursor between the halves have `K22MidPin`; the continuation of the return (both
threads waiting, count 1) and a ready cursor whose hand thread is at `afterWaitPC` have
`K22PostPin`, so the post-barrier cursor runs `k22ExpPost`. -/
def K22Seen (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams) (c : Cta)
    (bx tx n : Nat) (gc : Option (VeriTile.Dist.Cursor (Except String Cursor)))
    (hc : Option (VeriTile.Dist.Cursor K22PC)) : Prop :=
  (∀ p, gc = some (.ready (.ok p)) → hc = some (.ready (k22StartPC L bx tx)) →
    (n = 0 → p.todo = k22LowBody cfg clearCfg tx) ∧
    (n = 2 → k22J L bx = 1 → p.todo = k22RankRest cfg clearCfg)) ∧
  (∀ e kont, gc = some (.waiting e [] kont) → hc = some (.ready (k22StartPC L bx tx)) →
    n < 2 * k22J L bx ∧ e.event = SyncCut.half c 256 n) ∧
  (∀ p, gc = some (.ready (.ok p)) → K22MidHand c (k22J L bx) tx hc → n = 2 * k22J L bx + 1) ∧
  (∀ e kont e' hk, gc = some (.waiting e [] kont) → hc = some (.waiting e' [] hk) →
    n / 2 = k22J L bx ∧ e.event = SyncCut.half c 256 n) ∧
  (∀ p, gc = some (.ready (.ok p)) → hc = some (.ready (afterWaitPC L bx tx)) →
    n = 2 * k22J L bx + 2) ∧
  (∀ p, gc = some (.ready (.ok p)) → hc = some (.ready (k22StartPC L bx tx)) → n = 1 →
    p.code = [] ∧ p.pending = none) ∧
  (k22J L bx = 0 →
    (∀ e kont e' hk, gc = some (.waiting e [] kont) → hc = some (.waiting e' [] hk) → n = 0 →
      ∀ vs p, kont vs = .ok p → K22MidPin cfg clearCfg p) ∧
    (∀ p, gc = some (.ready (.ok p)) → K22MidHand c 0 tx hc → K22MidPin cfg clearCfg p) ∧
    (∀ e kont e' hk, gc = some (.waiting e [] kont) → hc = some (.waiting e' [] hk) → n = 1 →
      ∀ vs p, kont vs = .ok p → K22PostPin cfg clearCfg p) ∧
    (∀ p, gc = some (.ready (.ok p)) → hc = some (.ready (afterWaitPC L bx tx)) →
      K22PostPin cfg clearCfg p))

/-- UNSIGNED helper (round 32). A generated segment occurrence leaves every count unchanged. -/
theorem seenOf_seg (h : List Occurrence) (a b : Agent) (R W : Set Addr) :
    seenOf (h ++ [.segment b R W]) a = seenOf h a := by
  simp [seenOf_append, seenOf, issuedBy]

/-- The hand start PC is not the PC after a DL-85 barrier. -/
theorem k22StartPC_ne_after (L : LayoutParams) (bx tx : Nat) :
    (some (.ready (k22StartPC L bx tx)) : Option (VeriTile.Dist.Cursor K22PC)) ≠
      some (.ready (afterWaitPC L bx tx)) := by
  intro h
  simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq, k22StartPC, afterWaitPC] at h
  split_ifs at h <;> cases h

/-- A hand thread at its start PC is not between the halves of its DL-85 expert barrier. -/
theorem k22MidHand_start (L : LayoutParams) (c : Cta) (j bx tx : Nat) :
    ¬ K22MidHand c j tx (some (.ready (k22StartPC L bx tx))) := by
  rintro (h | ⟨_, _, h, -⟩)
  · unfold k22StartPC at h; split_ifs at h <;> cases h
  · cases h

/-- A hand thread waiting on a bump is not between the halves of its DL-85 expert barrier. -/
theorem k22MidHand_bump {c : Cta} {j tx : Nat} {a : Agent} {b : Bump} {d : AccessValue}
    {k : List (Option VeriTile.Triton.MemCell) → K22PC} :
    ¬ K22MidHand c j tx (some (.waiting ⟨a, .bump b, d⟩ [] k)) := by
  rintro (h | ⟨_, _, h, -, hw⟩)
  · cases h
  · cases h; cases hw

/-- UNSIGNED helper (round 25; round 26: the count pin). The K22 per-thread relation on the
generated history `h`: no cursor on either side, or the thread is in a K22 CTA `bx`, its cursors
are related by `CurSim` at `bx`'s phase and offset, and `K22Seen` holds at the number of events
the generated thread issued in `h`. -/
def K22ThreadSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams)
    (rank : Rank) (h : List Occurrence) (c : Cta) (tx : Nat)
    (gc : Option (VeriTile.Dist.Cursor (Except String Cursor)))
    (hc : Option (VeriTile.Dist.Cursor K22PC)) : Prop :=
  (gc = none ∧ hc = none) ∨
    ∃ bx body, c = Layout.layoutCta rank bx ∧ CurSim L bx tx body c (k22J L bx) (k22J L bx) gc hc ∧
      K22Seen cfg clearCfg L c bx tx (seenOf h (.thread c (tx / 32) tx)) gc hc

/-- The K22 per-thread relation ignores the occurrences of other threads. -/
theorem k22ThreadSim_frame (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) : TRFrame (K22ThreadSim cfg clearCfg L rank) := by
  intro h new c tx gc hc hn hT
  rcases hT with h0 | ⟨bx, body, hc', hcs, hs⟩
  · exact .inl h0
  · exact .inr ⟨bx, body, hc', hcs, by rwa [seenOf_append_other hn]⟩

/-- UNSIGNED helper (round 25; round 26: `seen` pinned). The K22 occurrence-block relation: the
occurrence's program is a thread of a K22 CTA `bx`, and `OccSim` relates it to the block at
`bx`'s phase and offset, with `seen` the number of events the thread issued in the history `pre`
before the occurrence. So relaxation 2 (a segment with no hand counterpart writes the clear
class) holds only for a segment the thread runs before it issues the clear barrier's second
half. -/
def K22Occ (L : LayoutParams) (rank : Rank) (pre : List Occurrence) (x : Occurrence)
    (ys : List Occurrence) : Prop :=
  ∃ bx g tx, x.program? = some (.thread (Layout.layoutCta rank bx) g tx) ∧
    OccSim (k22φ L) (k22Extra L rank) (k22Cleared L rank) (Layout.layoutCta rank bx)
      (k22J L bx) (k22J L bx) (seenOf pre (.thread (Layout.layoutCta rank bx) g tx)) x ys

/-- UNSIGNED helper (round 25; round 26: `cfg`, `clearCfg`). **The K22 simulation relation**
between a configuration of `genLaunchC` and one of the hand launch `k22Launch L rank {}` from
`initH`. -/
abbrev K22SimRel (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (s : Config (Except String Cursor)) (u : Config K22PC) :
    Prop :=
  SimRelT (Layout.k22Launch L rank {}) initH (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank) s u

/-- UNSIGNED helper (round 33). The count pins of a thread with a generated cursor, read off the
relation. -/
theorem k22Seen_of_rel {cfg : K22BarrierCfg} {clearCfg : Layout.K22ClearCfg} {L : LayoutParams}
    {rank : Rank} {initH : DistState} {s : Config (Except String Cursor)} {u : Config K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH s u) {bx tx : Nat}
    (hs : (s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx)).isSome) :
    K22Seen cfg clearCfg L (Layout.layoutCta rank bx) bx tx
      (seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx))
      (s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx))
      (u.pc (.thread (Layout.layoutCta rank bx) 0 tx)) := by
  rcases hR.pcSim (Layout.layoutCta rank bx) tx with ⟨h0, -⟩ | ⟨bx', body, hc, -, hS⟩
  · rw [h0] at hs; cases hs
  · have : bx' = bx := by simp [Layout.layoutCta] at hc; omega
    subst this
    exact hS

/-- UNSIGNED helper (round 25). **`genK22C_sim_step_fwd`**: a step of `genLaunchC` from a pair
related by `K22SimRel` is matched by a run of `k22Launch L rank {}` to a related pair, under the
per-thread obligation `LocalStep` (a named premise; `genK22C_clearHalf_localStep` discharges it
at the clear barrier). -/
theorem genK22C_sim_step_fwd (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {ch : Choice}
    (hR : K22SimRel cfg clearCfg L rank initH s u)
    (hst : step (genLaunchC env σ threads cfg clearCfg) s ch s') :
    ∃ cs u', Run (Layout.k22Launch L rank {}) u cs u' ∧ K22SimRel cfg clearCfg L rank initH s' u' :=
  sim_step_fwd hloc (k22ThreadSim_frame cfg clearCfg L rank) hR hst

/-- UNSIGNED helper (round 25). **`genK22C_sim_run_fwd`**: the same for every run. -/
theorem genK22C_sim_run_fwd (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σ threads cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {cs : Schedule}
    (hR : K22SimRel cfg clearCfg L rank initH s u)
    (r : Run (genLaunchC env σ threads cfg clearCfg) s cs s') :
    ∃ cs' u', Run (Layout.k22Launch L rank {}) u cs' u' ∧ K22SimRel cfg clearCfg L rank initH s' u' :=
  sim_run_fwd hloc (k22ThreadSim_frame cfg clearCfg L rank) r hR

/-- A fired singleton group of a bump or a wait appends its issued occurrence and keeps the
pending list. -/
theorem fireGroup_single_sync {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {e : Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (hev : (∃ b, e.event = .bump b) ∨ ∃ c cmp n md, e.event = .wait c cmp n md)
    (h : FireGroup l a m [e] final vs) :
    final.history = m.history ++ [.issued a e] ∧ final.pending = m.pending := by
  cases h with
  | cons _ _ _ fire rest =>
    cases rest with
    | nil =>
      obtain ⟨act, ev, dat⟩ := e
      rcases hev with ⟨b, hb⟩ | ⟨c, cmp, n, md, hw⟩
      · simp only at hb; subst hb; cases fire <;> exact ⟨rfl, rfl⟩
      · simp only at hw; subst hw; cases fire; exact ⟨rfl, rfl⟩

theorem half_sync (c : Cta) (threads k : Nat) :
    (∃ b, SyncCut.half c threads k = .bump b) ∨
      ∃ c' cmp n md, SyncCut.half c threads k = .wait c' cmp n md := by
  unfold SyncCut.half; split
  · exact Or.inl ⟨_, rfl⟩
  · exact Or.inr ⟨_, _, _, _, rfl⟩

/-- UNSIGNED helper (round 25). **The clear barrier stutters** (discharges `LocalStep` there). A
generated thread of K22 CTA `bx` waiting at the clear-barrier half `k` (`k / 2 < k22J L bx`, so a
rank CTA) whose hand thread is still at its start PC fires that half alone: the hand launch does
not move (`cs = []`), the issued half is an `OccSim` of the empty block, and the thread's
`CurSim` becomes `start` at the resumed cursor, which `hkont` provides
(`genK22C_clearBarrier_curSim_frame`: `k1 vs = .ok p1` and `k2 ws = .ok p2`). Round 26: the thread
has issued `k` events before (`hseen`), and after the second half (`k = 1`) the resumed cursor
holds `k22RankRest` (`p2.todo` in `genK22C_clearBarrier_curSim_frame`), as `K22Seen` asks. -/
theorem genK22C_clearHalf_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {s s' : Config (Except String Cursor)}
    {u : Config K22PC} {bx tx k : Nat} {e : Emission}
    {kont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hR : K22SimRel cfg clearCfg L rank initH s u)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.waiting e [] kont))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (hk : k / 2 < k22J L bx) (he : e.event = SyncCut.half (Layout.layoutCta rank bx) 256 k)
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = k)
    (hkont : ∀ vs, ∃ p, kont vs = .ok p ∧ (k = 1 → p.todo = k22RankRest cfg clearCfg) ∧
      (k = 0 → p.code = [] ∧ p.pending = none))
    (hst : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  cases hst with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | @fire _ h t k' final values atPC _ events =>
    rw [hpc] at atPC
    cases atPC
    have hsync : (∃ b, e.event = .bump b) ∨ ∃ c cmp n md, e.event = .wait c cmp n md := by
      rw [he]; exact half_sync _ _ _
    obtain ⟨hh, hp⟩ := fireGroup_single_sync hsync events
    obtain ⟨p, hp', hrest, hcode⟩ := hkont values
    have hn : seenOf final.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = k + 1 := by
      rw [hh, seenOf_append, hseen]; simp [seenOf, issuedBy]
    have hS : K22Seen cfg clearCfg L (Layout.layoutCta rank bx) bx tx (k + 1)
        (some (.ready (.ok p))) (some (.ready (k22StartPC L bx tx))) := by
      refine ⟨fun q hq _ => ?_, fun _ _ hq _ => (by cases hq),
        fun _ _ hm => absurd hm (k22MidHand_start L _ _ bx tx), fun _ _ _ _ hq _ => (by cases hq),
        fun _ _ hq => absurd hq (k22StartPC_ne_after L bx tx), fun q hq _ h1 => ?_,
        fun _ => ⟨fun _ _ _ _ hq _ _ => (by cases hq), fun _ _ hm => absurd hm (k22MidHand_start L _ _ bx tx),
          fun _ _ _ _ hq _ _ => (by cases hq), fun _ _ hq => absurd hq (k22StartPC_ne_after L bx tx)⟩⟩
      · cases hq
        exact ⟨fun h0 => absurd h0 (by omega), fun h2 _ => hrest (by omega)⟩
      · cases hq
        exact hcode (by omega)
    refine ⟨[], u, [.issued (.thread (Layout.layoutCta rank bx) (tx / 32) tx) e], [[]], .nil _,
      (fun _ hx => by cases hx), hh, by simp [Occurrence.program?], by simp, ?_, ?_, ?_, hR.pendU⟩
    · exact ⟨⟨bx, tx / 32, tx, rfl, Or.inl ⟨rfl, k, hk, he⟩⟩, trivial⟩
    · refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · simp only [Function.update_self, hp', hhand]
        exact .start p rfl
      · simp only [Function.update_self, hp', hhand, hn]
        exact hS
    · exact hp.trans hR.pendG

/-- The hand launch starts only threads `(c, 0, tx)`. -/
theorem k22Launch_start_dom (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) :
    ∀ a, ((Layout.k22Launch L rank cfg).start a).isSome → ∃ c tx, a = .thread c 0 tx := by
  intro a h
  simp only [Layout.k22Launch] at h
  split at h
  · exact ⟨_, _, rfl⟩
  · cases h

/-- The hand launch's start on a thread of CTA `bx`. -/
theorem k22Launch_start_cta (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (hb : bx < L.numSMs) (ht : tx < L.threads) :
    (Layout.k22Launch L rank cfg).start (.thread (Layout.layoutCta rank bx) 0 tx) =
      some (k22StartPC L bx tx) := by
  show (if rank = rank ∧ bx < L.numSMs ∧ tx < L.threads then _ else none) = _
  rw [if_pos ⟨rfl, hb, ht⟩]

/-- The hand launch starts no other thread `(c, 0, tx)`. -/
theorem k22Launch_start_none (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (c : Cta)
    (tx : Nat) (h : ¬ ∃ bx, c = Layout.layoutCta rank bx ∧ bx < L.numSMs ∧ tx < L.threads) :
    (Layout.k22Launch L rank cfg).start (.thread c 0 tx) = none := by
  obtain ⟨r, l⟩ := c
  simp only [Layout.k22Launch]
  rcases l with _ | ⟨bx, _ | ⟨b2, l⟩⟩
  · rfl
  · show (if r = rank ∧ bx < L.numSMs ∧ tx < L.threads then _ else none) = none
    rw [if_neg]
    rintro ⟨rfl, h1, h2⟩
    exact h ⟨bx, rfl, h1, h2⟩
  · rfl

/-- UNSIGNED helper (round 25). **The K22 relation at the start**: the initial configurations of
`genLaunchC` (from any `σ0`) and of `k22Launch L rank {}` are related when the generated launch
starts exactly the threads `(layoutCta rank bx, tx / 32, tx)` with `bx < L.numSMs` and
`tx < L.threads`, each at a lowered (`.ok`) cursor holding the lowered body `k22LowBody`
(`genLaunchC_start_lowered`), and no other agent. -/
theorem genK22C_simRel_init (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH σ0 : DistState)
    (hdG : ∀ a, ((genLaunchC env σ threads cfg clearCfg).start a).isSome →
      ∃ c tx, a = .thread c (tx / 32) tx)
    (hin : ∀ bx tx, bx < L.numSMs → tx < L.threads → ∃ p,
      (genLaunchC env σ threads cfg clearCfg).start
        (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ok p) ∧
        p.todo = k22LowBody cfg clearCfg tx)
    (hout : ∀ c tx, ¬ (∃ bx, c = Layout.layoutCta rank bx ∧ bx < L.numSMs ∧ tx < L.threads) →
      (genLaunchC env σ threads cfg clearCfg).start (.thread c (tx / 32) tx) = none) :
    K22SimRel cfg clearCfg L rank initH ((genLaunchC env σ threads cfg clearCfg).initial σ0)
      ((Layout.k22Launch L rank {}).initial initH) := by
  refine simRelT_init hdG (k22Launch_start_dom L rank {}) fun c tx => ?_
  by_cases h : ∃ bx, c = Layout.layoutCta rank bx ∧ bx < L.numSMs ∧ tx < L.threads
  · obtain ⟨bx, rfl, hb, ht⟩ := h
    obtain ⟨p, hp, hpt⟩ := hin bx tx hb ht
    rw [k22Launch_start_cta L rank {} bx tx hb ht, hp]
    refine Or.inr ⟨bx, p.todo, rfl, .start p rfl, fun q hq _ => ?_, fun _ _ hq _ => (by cases hq),
      fun _ _ hm => absurd hm (k22MidHand_start L _ _ bx tx), fun _ _ _ _ hq _ => (by cases hq),
      fun _ _ hq => absurd hq (k22StartPC_ne_after L bx tx),
      fun _ _ _ h1 => by simp [seenOf] at h1,
      fun _ => ⟨fun _ _ _ _ hq _ _ => (by cases hq), fun _ _ hm => absurd hm (k22MidHand_start L _ _ bx tx),
        fun _ _ _ _ hq _ _ => (by cases hq), fun _ _ hq => absurd hq (k22StartPC_ne_after L bx tx)⟩⟩
    cases hq
    exact ⟨fun _ => hpt, fun h2 => by simp [seenOf] at h2⟩
  · rw [k22Launch_start_none L rank {} c tx h, hout c tx h]
    exact Or.inl ⟨rfl, rfl⟩


/-! ### Round 25 (§37, continued): the empty segment between the clear-barrier halves -/

/-- An empty local prefix leaves the whole `todo` as the rest. -/
theorem Cursor.rest_of_code_nil {p : Cursor} (hc : p.code = []) : p.rest = p.todo := by
  unfold Cursor.code at hc; unfold Cursor.rest
  cases h : p.todo with
  | nil => rfl
  | cons s ss =>
    rw [h] at hc
    by_cases hs : (!Cursor.site p.signals s) = Bool.true
    · simp [List.takeWhile, hs] at hc
    · simp only [Bool.not_eq_true] at hs; simp [List.dropWhile, hs]

/-- The segment of a cursor with an empty local prefix and no pending result reads and writes
nothing. -/
theorem Nested.program_segment_nil (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor} (hc : p.code = []) (hp : p.pending = none) (σ : DistState) :
    ((Nested.program ctx layout lib).segment (.ok p)).reads σ = ∅ ∧
      ((Nested.program ctx layout lib).segment (.ok p)).writes σ = ∅ := by
  have hl : p.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  simp [Nested.program, Nested.walk, hc, Macro.anyNestedList, Nested.flat, Walk.fx, Fx.segment,
    Cursor.checkedEffect, Cursor.effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond, stmtsFx,
    bind, Except.bind]
  split <;> rfl

/-- The continuation of such a cursor is its cut at the current frame. -/
theorem Nested.program_next_nil (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor} (hc : p.code = []) (hp : p.pending = none) (σ : DistState)
    {n : Next (Except String Cursor)} (hcut : p.cutAfter ctx layout (p.frame σ) = .ok n) :
    (Nested.program ctx layout lib).next (.ok p) σ = n := by
  have hl : p.localPrefix = .ok [] := by simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  have hr : Nested.resume p p.rest = p := by
    rw [Cursor.rest_of_code_nil hc]; cases p; simp_all [Nested.resume]
  simp [Nested.program, Nested.walk, hc, Macro.anyNestedList, Nested.flat, Cursor.checkedEffect,
    Cursor.effect, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond, stmtsFx, hcut, bind,
    Except.bind, Functor.map, Except.map, hr, Except.toOption]

/-- UNSIGNED helper (round 25). **The empty segment before a clear-barrier half stutters**
(discharges `LocalStep` there). A launch thread of K22 CTA `bx` at a ready cursor `p` with an
empty local prefix and no pending result, whose cut is the clear-barrier half `k`
(`k / 2 < k22J L bx`) and whose hand thread is still at its start PC, runs an empty segment: the
hand launch does not move, the empty occurrence is an `OccSim` of the empty block, and the
thread's `CurSim` becomes `atClearBarrier` at half `k`. The resumed cursor `p1` of the clear
barrier's first half is such a cursor (`genK22C_clearBarrier_curSim_frame`: `p1.code = []` and
the cut of `p1` is half `1`). Round 26: the thread has issued `k` events before (`hseen`), so
`K22Seen` holds at the waiting cursor. -/
theorem genK22C_emptySeg_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {s s' : Config (Except String Cursor)}
    {u : Config K22PC} {bx tx k : Nat} {a : ScaleArgs} {p : Cursor}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (hc : p.code = []) (hp : p.pending = none) (hk : k / 2 < k22J L bx)
    (hcut : ∀ σ, ∃ k2, p.cutAfter a.worker a.signalRegion (p.frame σ) =
      .ok (.emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 k, .noValue⟩ [] k2))
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = k)
    (hst : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p) (.inr (by simp [hc, Macro.anyNestedList]))
  rw [hagt] at hseg hnx
  cases hst with
  | fire atPC => rw [hpc] at atPC; cases atPC
  | segment atPC code _ _ _ =>
    rw [hpc] at atPC
    cases atPC
    subst code
    obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc hp s.mem
    obtain ⟨k2, hk2⟩ := hcut s.mem
    have hnext := Nested.program_next_nil a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc hp s.mem hk2
    have hS : K22Seen cfg clearCfg L (Layout.layoutCta rank bx) bx tx k
        (some (.waiting ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 k, .noValue⟩
          [] k2)) (some (.ready (k22StartPC L bx tx))) := by
      refine ⟨fun _ hq _ => (by cases hq), fun _ _ hq _ => ?_, fun _ hq _ => (by cases hq),
        fun _ _ _ _ _ hq => (by cases hq), fun _ hq _ => (by cases hq), fun _ hq _ _ => (by cases hq),
        fun _ => ⟨fun _ _ _ _ _ hq _ => (by cases hq), fun _ hq _ => (by cases hq),
          fun _ _ _ _ _ hq _ => (by cases hq), fun _ hq _ => (by cases hq)⟩⟩
      cases hq
      exact ⟨by omega, rfl⟩
    refine ⟨[], u, _, [[]], .nil _, (fun _ hx => by cases hx), rfl,
      by simp [Occurrence.program?], by simp, ?_, ?_, hR.pendG, hR.pendU⟩
    · refine ⟨⟨bx, tx / 32, tx, rfl, ?_⟩, trivial⟩
      rw [hseg, hrd, hwr]
      refine ⟨(fun _ h => by cases h), (fun _ ⟨_, h, _⟩ => by cases h),
        (fun _ ⟨_, h, _⟩ => by cases h), (fun _ h => by cases h), (fun _ h => by cases h)⟩
    · refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · simp only [Function.update_self, hhand, hnx, hnext, Next.cursor]
        exact .atClearBarrier _ k2 k hk rfl
      · simp only [Function.update_self, hhand, hseg, hnx, hnext, Next.cursor, seenOf_append, hseen]
        rw [show seenOf [Occurrence.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx) _ _]
          (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0 by simp [seenOf, issuedBy],
          Nat.add_zero]
        exact hS


/-! ### Round 26 (§38): `LocalStep` at the head segment, and the flat segment's footprint

`genK22C_head_localStep` discharges `LocalStep` at the head segment `DL:78–120` of a rank-CTA
thread, where the hand thread stutters: the head is a segment with no hand counterpart before the
clear barrier (`seen = 0`), so relaxation 2 lets it write the clear class, and its `OccSim`
against the empty block is the footprint bound `hfp` (writes in `k22Extra` or `k22Cleared`, reads
in `k22Extra`), a named premise. `Nested.program_segment_flat` gives the footprint of a segment
whose local prefix holds no nested site as its prefix's `stmtsFx` footprint; on the cursor where
the clear barrier's round resumes the prefix is `rankSeg` (`genK22C_rankRest_code`), so the
generated rank-segment occurrence is the one `genK22C_rankSeg_occSimT` judges
(`genK22C_rankSeg_segFp`, `genK22C_rankSeg_k22Occ`). -/

theorem seenOf_single_segment (b a : Agent) (R W : Set Addr) :
    seenOf [.segment b R W] a = 0 := by simp [seenOf, issuedBy]

/-- UNSIGNED helper (round 26). **The head segment stutters** (discharges `LocalStep` there). A
launch thread of rank CTA `bx` (`k22J L bx = 1`) at a ready cursor `p` that has issued no event,
whose hand thread is still at its start PC, whose next cut is the clear-barrier half `0`
(`genK22C_clearBarrier_curSim_frame` gives `hnext` at the start cursor) and whose segment writes
only inside `k22Extra L rank ∪ k22Cleared L rank` and reads only inside `k22Extra L rank` (`hfp`),
runs that segment: the hand launch does not move, the head occurrence is an `OccSim` of the empty
block with `seen = 0`, and the thread's `CurSim` becomes `atClearBarrier` at half `0`. -/
theorem genK22C_head_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {s s' : Config (Except String Cursor)}
    {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs} {p : Cursor}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (hrk : k22J L bx = 1)
    (hloop : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false)
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0)
    (hnext : ∃ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1)
    (hfp : ((Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
          (.ok p)).writes s.mem ⊆ k22Extra L rank ∪ k22Cleared L rank ∧
      ((Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
          (.ok p)).reads s.mem ⊆ k22Extra L rank)
    (hst : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p) (.inl hloop)
  rw [hagt] at hseg hnx
  cases hst with
  | fire atPC => rw [hpc] at atPC; cases atPC
  | segment atPC code _ _ _ =>
    rw [hpc] at atPC
    cases atPC
    subst code
    obtain ⟨k1, hk1⟩ := hnext
    obtain ⟨hw, hr'⟩ := hfp
    have hS : K22Seen cfg clearCfg L (Layout.layoutCta rank bx) bx tx 0
        (some (.waiting ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩
          [] k1)) (some (.ready (k22StartPC L bx tx))) := by
      refine ⟨fun _ hq _ => (by cases hq), fun _ _ hq _ => ?_, fun _ hq _ => (by cases hq),
        fun _ _ _ _ _ hq => (by cases hq), fun _ hq _ => (by cases hq), fun _ hq _ _ => (by cases hq),
        fun _ => ⟨fun _ _ _ _ _ hq _ => (by cases hq), fun _ hq _ => (by cases hq),
          fun _ _ _ _ _ hq _ => (by cases hq), fun _ hq _ => (by cases hq)⟩⟩
      cases hq
      exact ⟨by rw [hrk]; omega, rfl⟩
    refine ⟨[], u, _, [[]], .nil _, (fun _ hx => by cases hx), rfl,
      by simp [Occurrence.program?], by simp, ?_, ?_, hR.pendG, hR.pendU⟩
    · refine ⟨⟨bx, tx / 32, tx, rfl, ?_⟩, trivial⟩
      rw [hseg, hseen, hrk]
      refine ⟨(fun _ h => by cases h), (fun _ ⟨_, h, _⟩ => by cases h),
        (fun _ ⟨_, h, _⟩ => by cases h), fun q hq => ?_, fun q hq => .inl (hr' hq)⟩
      rcases hw hq with h1 | h1
      · exact .inl h1
      · exact .inr (.inl ⟨rfl, by omega, h1⟩)
    · refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · simp only [Function.update_self, hhand, hnx, hk1, Next.cursor]
        exact .atClearBarrier _ k1 0 (by rw [hrk]; omega) rfl
      · simp only [Function.update_self, hhand, hseg, hnx, hk1, Next.cursor, seenOf_append, hseen,
          seenOf_single_segment, Nat.add_zero]
        exact hS

/-- The segment of a cursor whose local prefix holds no nested site and that has no pending
result has its prefix's `stmtsFx` footprint from the cursor's frame. -/
theorem Nested.program_segment_flat (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (hc : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) (hp : p.pending = none)
    (σ : DistState) :
    ((Nested.program ctx layout lib).segment (.ok p)).reads σ =
        (stmtsFx ctx p.code lib).reads (p.frame σ) ∧
      ((Nested.program ctx layout lib).segment (.ok p)).writes σ =
        (stmtsFx ctx p.code lib).writes (p.frame σ) := by
  have hl : p.localPrefix = .ok p.code := by simp [Cursor.localPrefix, hc]
  have hw : Nested.walk ctx layout p lib = Nested.flat ctx layout p lib := by
    simp only [Nested.walk, hc, Bool.false_eq_true, if_false]
  have key : ∀ f, (Nested.flat ctx layout p lib).reads f = (stmtsFx ctx p.code lib).reads f ∧
      (Nested.flat ctx layout p lib).writes f = (stmtsFx ctx p.code lib).writes f := by
    intro f
    simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, hl, hp, LocalWord.writeback,
      Fx.seq, Fx.ok, Fx.cond]
    constructor
    all_goals
      simp only [Set.empty_union, Set.union_eq_left]
      intro x hx
      repeat' split at hx
      all_goals simp at hx
  show (Nested.walk ctx layout p lib).reads (p.frame σ) = _ ∧
    (Nested.walk ctx layout p lib).writes (p.frame σ) = _
  rw [hw]
  exact key _

/-- On a cursor holding `k22RankRest`, the local prefix is `rankSeg`, which holds no site. -/
theorem genK22C_rankRest_code (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) {p : Cursor}
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) :
    p.code = rankSeg cfg clearCfg ∧
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false := by
  obtain ⟨hsplit, hfree, hsite, -⟩ := genK22C_rankSeg cfg clearCfg h hr
  obtain ⟨hcode, -⟩ := takeWhile_site (sig := []) (rankSeg cfg clearCfg) barrier
    ((armOf (dl118C cfg clearCfg)).drop 9 ++ (genBodyC cfg clearCfg).drop 16) hfree hsite
  have hcode' : p.code = rankSeg cfg clearCfg := by
    simp only [Cursor.code, htodo, k22RankRest, hsplit, hsig, List.append_assoc, List.cons_append]
    exact hcode
  exact ⟨hcode', by rw [hcode', hsig]; exact hfree⟩

/-- UNSIGNED helper (round 26). **The generated rank-segment occurrence's footprint**: from a
cursor holding `k22RankRest` (where the clear barrier's round resumes), with no signal and no
pending result, the segment reads and writes what `rankSeg`'s `stmtsFx` reads and writes from the
cursor's frame. -/
theorem genK22C_rankSeg_segFp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hp : p.pending = none)
    (σ : DistState) :
    ((Nested.program ctx layout lib).segment (.ok p)).reads σ =
        (stmtsFx ctx (rankSeg cfg clearCfg) lib).reads (p.frame σ) ∧
      ((Nested.program ctx layout lib).segment (.ok p)).writes σ =
        (stmtsFx ctx (rankSeg cfg clearCfg) lib).writes (p.frame σ) := by
  obtain ⟨hcode, hfree⟩ := genK22C_rankRest_code cfg clearCfg h hr htodo hsig
  rw [← hcode]
  exact Nested.program_segment_flat ctx layout lib hfree hp σ

/-- UNSIGNED helper (round 26). **The rank-segment occurrence is a `K22Occ` of the hand rank
block**, after any history: for a thread `(layoutCta rank bx, w, tx)` of a rank CTA at a cursor
holding `k22RankRest`, under the premises of `genK22C_rankSeg_occSimT` on the cursor's frame at
memory `σ`, the occurrence the segment step appends is related by `K22Occ` to
`k22HandBlock` of the thread, with `seen` the thread's count in `pre`. -/
theorem genK22C_rankSeg_k22Occ (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx w : Nat) (c : Worker) {g0 t0 : Nat}
    (hag : c.agent = .thread c.cta g0 t0) (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (hk8 : c.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : c.storage `is_in_rank ≠ c.storage `expert_idx ∧ c.storage `is_in_rank ≠ c.storage `rank_idx)
    (hsb : ∀ n ∈ k22TokNames, c.storage `expert_begin ≠ c.storage n)
    (hse : ∀ n ∈ k22TokNames, c.storage `expert_end ≠ c.storage n)
    (hbe : c.storage `expert_begin ≠ c.storage `expert_end)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hp : p.pending = none)
    (σ : DistState) {g : Expr.Frame}
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) (p.frame σ))
    (hX : K22SegExtra L rank bx tx c.storage (p.frame σ))
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) (p.frame σ))
    (hrun : (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).run (p.frame σ) = .ok g)
    (pre : List Occurrence) :
    K22Occ L rank pre
      (.segment (.thread (Layout.layoutCta rank bx) w tx)
        (((Nested.program c layout (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).segment
          (.ok p)).reads σ)
        (((Nested.program c layout (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).segment
          (.ok p)).writes σ))
      (k22HandBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) w tx))) := by
  obtain ⟨hrd, hwr⟩ := genK22C_rankSeg_segFp cfg clearCfg h hr c layout
    (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan) htodo hsig hp σ
  refine ⟨bx, w, tx, rfl, ?_⟩
  rw [hrd, hwr]
  exact OccSim.mono_cleared Set.subset_union_left
    (genK22C_rankSeg_occSimT cfg clearCfg h hr L rank bx tx w c hag hctx ha hk8 hst hsb hse hbe h256
      htx h8 hbx hb (p.frame σ) g hf hX hs hrun _ _ _)

/-! ### Round 27 (§39): the `DL:89` pad cells (coordinator decision, tier A)

The round-26 hand-back found a candidate gap: on an expert CTA the head's shared clear `DL:89`
writes all four columns of row `tx`, while the hand thread stores only the columns below
`L.expertCount bx`. The coordinator asked to settle the facts before modelling them.
(a) `genK22_expClear_pad`: every column `L.expertCount bx ≤ e < 4` of row `tx` is a cell of the
allocated `[256, 4]` buffer (`fillShare_subset_cells`), `DL:89` writes the `int32` zero there, and
the cell is a pad cell (`k22ExpPad`); pad cells exist exactly when `L.numExperts % 4 ≠ 0`
(`k22ExpPad_nonempty_iff`). (b) `genK22_expSeg_fp_not_pad`: the expert segment `DL:96–101`
neither reads nor writes a pad cell; it touches only the row cells its guard `DL:100` admits.
The reduction `DL:103–108` reads `[i, tx]` only under `expert_begin_idx + tx < expert_end_idx`,
the hand `expRedLoad` cells, so a column below `L.expertCount bx` (source shape; its generated
footprint is not yet proved). No later kernel reads the buffer: it is CTA-shared scratch of K22.
(c) So the pad cells join `k22Extra` (`k22ExpPad_sub_extra`), exactly them among the expert
CTAs' counts cells (`mem_k22Extra_shExp`); relaxation 2 is unchanged. -/

theorem φSh_shExp (rank : Rank) (bx t col : Nat) :
    φSh 4 (Layout.shExpertAddr rank bx t col) =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", t * 4 + col⟩ := by
  simp [φSh, Layout.shExpertAddr]

theorem k22ExpPad_sub_extra (L : LayoutParams) (rank : Rank) : k22ExpPad L rank ⊆ k22Extra L rank := by
  intro p hp
  obtain ⟨bx, t, col, hb, ht, hc, hc4, rfl⟩ := hp
  exact .inr (.inl ⟨bx, .inr ⟨bx, t, col, hb, ht, hc, hc4, rfl⟩, by rw [φSh_shExp], by rw [φSh_shExp]⟩)

/-- UNSIGNED helper (round 27). **Exactly the pad cells** of an expert CTA's counts buffer are
extra: cell `[t, col]` (`t < 256`, `col < 4`) of expert CTA `bx` is in `k22Extra` iff
`L.expertCount bx ≤ col`. -/
theorem mem_k22Extra_shExp (L : LayoutParams) (rank : Rank) {bx t col : Nat} (hsm : bx < L.smBegin)
    (ht : t < 256) (hc : col < 4) :
    φSh 4 (Layout.shExpertAddr rank bx t col) ∈ k22Extra L rank ↔ L.expertCount bx ≤ col := by
  constructor
  · rintro (⟨c', t', hs⟩ | ⟨bx', hor, hs, -⟩ | ⟨hs, -⟩)
    · simp [φSh_shExp] at hs
    · simp [φSh_shExp, Layout.layoutCta] at hs
      subst hs
      rcases hor with h | ⟨bx'', t'', col'', -, -, hc'', hc4'', he⟩
      · omega
      · rw [φSh_shExp, φSh_shExp] at he
        simp [Layout.layoutCta] at he
        obtain ⟨rfl, ho⟩ := he
        omega
    · simp [φSh_shExp] at hs
  · intro h
    exact k22ExpPad_sub_extra L rank ⟨bx, t, col, hsm, ht, h, hc, rfl⟩

/-- UNSIGNED helper (round 27). Pad cells exist exactly when the expert count is not a multiple
of `experts_per_sm = 4`. -/
theorem k22ExpPad_nonempty_iff (L : LayoutParams) (rank : Rank) (hEPS : L.expertsPerSM = 4) :
    (k22ExpPad L rank).Nonempty ↔ L.numExperts % 4 ≠ 0 := by
  have hS : L.smBegin = (L.numExperts + 4 - 1) / 4 := by
    simp [Layout.LayoutParams.smBegin, hEPS]
  have hC : ∀ bx, L.expertCount bx = min (bx * 4 + 4) L.numExperts - bx * 4 := by
    intro bx
    simp [Layout.LayoutParams.expertCount, Layout.LayoutParams.expertEnd,
      Layout.LayoutParams.expertBegin, hEPS]
  constructor
  · rintro ⟨p, bx, t, col, hb, -, hc, hc4, -⟩
    rw [hS] at hb
    rw [hC] at hc
    rcases le_total (bx * 4 + 4) L.numExperts with h' | h'
    · rw [min_eq_left h'] at hc; omega
    · rw [min_eq_right h'] at hc; omega
  · intro h
    refine ⟨_, L.numExperts / 4, 0, 3, ?_, by omega, ?_, by omega, rfl⟩
    · rw [hS]; omega
    · rw [hC]
      rcases le_total (L.numExperts / 4 * 4 + 4) L.numExperts with h' | h'
      · rw [min_eq_left h']; omega
      · rw [min_eq_right h']; omega

/-- UNSIGNED helper (round 27). **(a) The `DL:89` write of a pad column is in bounds.** On the
offset-0 counts view of expert CTA `bx`, for a column `L.expertCount bx ≤ e < 4` the cell
`[tx, e]` is a cell of the allocated `[256, 4]` buffer, a pad cell, and the clear writes the
`int32` zero there. -/
theorem genK22_expClear_pad (c : Worker) {g tx : Nat} (hag : c.agent = .thread c.cta g tx)
    (htx : tx < 256) (σ : DistState) {L : LayoutParams} {rank : Rank} {bx : Nat}
    (hbase : (k22View c.storage c.cta c.tid expShAlloc [256, 4]).base =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (hsm : bx < L.smBegin) {e : Nat} (hce : L.expertCount bx ≤ e) (he : e < 4) :
    rowCell (k22View c.storage c.cta c.tid expShAlloc [256, 4]) tx e ∈
        (k22View c.storage c.cta c.tid expShAlloc [256, 4]).cells ∧
      rowCell (k22View c.storage c.cta c.tid expShAlloc [256, 4]) tx e ∈ k22ExpPad L rank ∧
      ((Ops.threadClearContract c.agent (k22View c.storage c.cta c.tid expShAlloc [256, 4]) 0 256
        4).effect σ).cell (rowCell (k22View c.storage c.cta c.tid expShAlloc [256, 4]) tx e) =
        .of .int 0 := by
  set r := k22View c.storage c.cta c.tid expShAlloc [256, 4] with hr
  have hext : r.extents = [256, 4] := rfl
  refine ⟨?_, ?_, (genK22_expClear_cells c hag htx σ).1 e he⟩
  · have hmem : rowCell r tx e ∈ Ops.fillShare r 0 256 4 ((Ops.agentThread? c.agent).getD 0) := by
      rw [hag]
      refine Ops.mem_fillShare.2 ⟨[tx, e], ?_, ?_, ?_⟩
      · rw [hext, Expr.mem_indices]; simp [Expr.inBounds, htx, he]
      · rw [hext, genK22_expertClear_ownRow tx e he]
        simp [Ops.agentThread?, Nat.mod_eq_of_lt htx]
      · simp [rowCell, Expr.Region.addrAt, Expr.offsetOf, r, k22View, Expr.denseAxes]
        omega
    exact Ops.fillShare_subset_cells hmem
  · rw [rowCell_shExp hbase L tx e, k22φ_shExp_φSh]
    exact ⟨bx, tx, e, hsm, htx, hce, he, rfl⟩

/-- UNSIGNED helper (round 27). **(b) The expert segment `DL:96–101` never touches a pad cell**:
under the hypotheses of `genK22_expSeg_occRead`, no cell it reads or writes from its start frame is
in `k22ExpPad`. -/
theorem genK22_expSeg_fp_not_pad (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {c : Worker} (plan : Ops.FillPlan) {L : LayoutParams} {rank : Rank} {tx : Nat}
    {g1 : Expr.Frame} {bv ev : Int} {rsh : Expr.Region}
    (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh) (hloc : K22ExpLocal g1) (ha : AllocsScoped c)
    {bx : Nat}
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (hrange : ∀ e : Nat, bv + e < ev → e < L.expertCount bx) :
    ∀ p, p ∈ (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding plan)).reads g1 ∨
      p ∈ (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding plan)).writes g1 →
      p ∉ k22ExpPad L rank := by
  intro p hp hpad
  obtain ⟨bx', t, col, -, -, hcol, hc4, hpe⟩ := hpad
  rw [φSh_shExp] at hpe
  subst hpe
  have hrow : ∀ e : Nat, bv + (e : Int) < ev →
      (⟨.shared (Layout.layoutCta rank bx'), "tokens_per_expert_per_thread", t * 4 + col⟩ : Addr) =
        rowCell rsh tx e → False := by
    intro e he heq
    have hlt := hrange e he
    rw [rowCell_shExp hbase L tx e, k22φ_shExp] at heq
    simp [Layout.layoutCta] at heq
    obtain ⟨rfl, ho⟩ := heq
    omega
  have hfp := genK22_expSeg_fp cfg clearCfg (plan := plan) H hloc ha (σ := g1.memory)
    (fun _ _ => rfl)
  rcases hp with hp | hp
  · rcases hfp.2 hp with (⟨c', t', hs⟩ | ⟨hs, -⟩) | ⟨e, he, heq⟩
    · simp at hs
    · simp at hs
    · exact hrow e he heq
  · rcases hfp.1 hp with hl | ⟨e, he, heq⟩
    · obtain ⟨c', t', hs⟩ := k22Var_local c _ hl
      simp at hs
    · exact hrow e he heq

/-! ### Round 27 (§40): the hand rank block as a `Run` of `k22Launch`

The hand thread `layoutThread rank bx tx` runs its rank block alone. Each hand event takes two
scheduler choices of the thread: the empty segment (`k22Launch_segStep`) and the fired plain store
(`k22Launch_storeFire`). A store fires from any reachable configuration with no pending transfer:
the hand launch never faults (`k22_noFault`), and a plain store is never blocked, so the thread has
a step, and the step is the store's (`Fire.store`). `k22Launch_rankRun` iterates this over
`k22HandRun`, and `k22Launch_handBlock_run` runs the whole rank block `k22HandBlock` from the start
PC to the DL-85 rank barrier, waiting on its arrival. -/

/-- The hand thread's segment step at a ready PC: an empty segment, then `k22Next`'s cursor. -/
theorem k22Launch_segStep (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {u : Config K22PC} {bx tx : Nat} (hbx : bx < L.numSMs) (htx : tx < L.threads) {pc : K22PC}
    (hpc : u.pc (Layout.layoutThread rank bx tx) = some (.ready pc)) :
    step (Layout.k22Launch L rank cfg) u (.agent (Layout.layoutThread rank bx tx))
      { u with
        history := u.history ++ [.segment (Layout.layoutThread rank bx tx) ∅ ∅]
        pc := Function.update u.pc (Layout.layoutThread rank bx tx)
          ((Layout.k22Next L rank cfg bx tx pc).cursor) } := by
  have hs := step.segment (l := Layout.k22Launch L rank cfg) hpc rfl rfl
    (fun p hp => by simp [Layout.k22Launch, Layout.k22EmptySeg] at hp) rfl
  have hn : ((Layout.k22Launch L rank cfg).program (Layout.layoutThread rank bx tx)).next pc u.mem =
      Layout.k22Next L rank cfg bx tx pc := by
    simp [Layout.k22Launch, Layout.layoutThread, Layout.layoutCta, hbx, htx]
  rw [hn] at hs
  exact hs

/-- UNSIGNED helper (round 27). **A plain store of the hand launch fires** from every reachable
configuration with no pending transfer, appending exactly its event. -/
theorem k22Launch_storeFire (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    (hpend : u.pending = []) {a : Agent} {q : Addr} {v : VeriTile.Triton.MemCell}
    {k : List (Option VeriTile.Triton.MemCell) → K22PC}
    (hpc : u.pc a = some (.waiting ⟨a, .access .store q .plain, .store v⟩ [] k)) :
    ∃ u', step (Layout.k22Launch L rank cfg) u (.agent a) u' ∧
      u'.history = u.history ++ [.issued a ⟨a, .access .store q .plain, .store v⟩] ∧
      u'.pc = Function.update u.pc a (some (.ready (k [none]))) ∧ u'.pending = [] := by
  have hex : ∃ u', step (Layout.k22Launch L rank cfg) u (.agent a) u' := by
    by_contra hne
    refine Layout.k22_noFault L rank cfg initH cs u hRun (.inl ⟨a, _, hpc, hne, ?_⟩)
    rintro ⟨-, pre, x, post, mid, vs, heq, hfg, hbm⟩
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at heq
      obtain ⟨rfl, -⟩ := heq
      cases hfg
      obtain ⟨-, -, hb⟩ := hbm
      rcases hb with (⟨old, ho, -⟩ | ⟨⟨n, o, he⟩, -⟩) | ⟨_, _, _, _, _, hd, -⟩
      · rw [hpend] at ho; cases ho
      · cases he
      · cases hd
    | cons y pre => simp at heq
  obtain ⟨u', hst⟩ := hex
  refine ⟨u', hst, ?_⟩
  cases hst with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | fire atPC owned events =>
    rw [hpc] at atPC
    cases atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases fire
      cases rest
      exact ⟨rfl, rfl, hpend⟩

/-- A rank-block PC's `k22Next` is a plain store of the thread with a constant continuation, or
`.finish`. -/
theorem k22Next_rankStore (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    {pc : K22PC} (hs : isRankStorePC pc = Bool.true) :
    Layout.k22Next L rank cfg bx tx pc = .finish ∨ ∃ q v c, Layout.k22Next L rank cfg bx tx pc =
      .emitGroup ⟨Layout.layoutThread rank bx tx, .access .store q .plain, .store v⟩ [] (fun _ => c) := by
  cases pc with
  | rankTokStore i col =>
    by_cases hi : i < (L.stridedTokens tx).length
    · exact .inr ⟨_, _, _, by simp only [Layout.k22Next, hi, ↓reduceDIte]; rfl⟩
    · exact .inl (by simp only [Layout.k22Next, hi, ↓reduceDIte])
  | rankShStore col => exact .inr ⟨_, _, _, rfl⟩
  | _ => simp [isRankStorePC] at hs

theorem handEvents_append_seg_issued (h : List Occurrence) (b a : Agent) (R W : Set Addr)
    (e : Emission) :
    handEvents (h ++ [.segment b R W] ++ [.issued a e]) = handEvents h ++ [.issued a e] := by
  simp [handEvents, List.filter_append, occIsSeg]

theorem handEvents_append_seg (h : List Occurrence) (b : Agent) (R W : Set Addr) :
    handEvents (h ++ [.segment b R W]) = handEvents h := by
  simp [handEvents, List.filter_append, occIsSeg]

/-- UNSIGNED helper (round 27). **The hand rank-block steps as a `Run`**: from a reachable
configuration with no pending transfer and the hand thread ready at `pc`, the thread alone runs
`k22HandRun … n pc`: the hand history gains exactly those events, the thread ends ready at
`k22HandEnd … n pc`, and no transfer is pending. -/
theorem k22Launch_rankRun (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {bx tx : Nat} (hbx : bx < L.numSMs) (htx : tx < L.threads) :
    ∀ (n : Nat) (pc : K22PC) {cs : Schedule} {u : Config K22PC},
      Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u →
      u.pending = [] → u.pc (Layout.layoutThread rank bx tx) = some (.ready pc) →
      ∃ cs' u', Run (Layout.k22Launch L rank cfg) u cs' u' ∧
        (∀ x ∈ cs', x = .agent (Layout.layoutThread rank bx tx)) ∧
        handEvents u'.history = handEvents u.history ++
          (k22HandRun L rank cfg bx tx n pc).map (Occurrence.issued (Layout.layoutThread rank bx tx)) ∧
        u'.pc = Function.update u.pc (Layout.layoutThread rank bx tx)
          (some (.ready (k22HandEnd L rank cfg bx tx n pc))) ∧
        u'.pending = []
  | 0, pc, _, u, _, hp, hpc =>
    ⟨[], u, .nil _, by simp, by simp [k22HandRun], by
      rw [show k22HandEnd L rank cfg bx tx 0 pc = pc from rfl, ← hpc, Function.update_eq_self], hp⟩
  | n + 1, pc, cs, u, hRun, hp, hpc => by
    have hstay : ∀ (hr : k22HandRun L rank cfg bx tx (n + 1) pc = [])
        (he : k22HandEnd L rank cfg bx tx (n + 1) pc = pc),
        ∃ cs' u', Run (Layout.k22Launch L rank cfg) u cs' u' ∧
          (∀ x ∈ cs', x = .agent (Layout.layoutThread rank bx tx)) ∧
          handEvents u'.history = handEvents u.history ++
            (k22HandRun L rank cfg bx tx (n + 1) pc).map
              (Occurrence.issued (Layout.layoutThread rank bx tx)) ∧
          u'.pc = Function.update u.pc (Layout.layoutThread rank bx tx)
            (some (.ready (k22HandEnd L rank cfg bx tx (n + 1) pc))) ∧
          u'.pending = [] := fun hr he =>
      ⟨[], u, .nil _, by simp, by simp [hr], by rw [he, ← hpc, Function.update_eq_self], hp⟩
    by_cases hs : isRankStorePC pc = Bool.true
    · rcases k22Next_rankStore L rank cfg bx tx hs with hf | ⟨q, v, c, hn⟩
      · exact hstay (by simp [k22HandRun, hs, hf]) (by simp [k22HandEnd, hs, hf])
      · set A := Layout.layoutThread rank bx tx
        have h1 := k22Launch_segStep L rank cfg hbx htx hpc
        rw [hn] at h1
        have hRun1 := run_append' hRun (.cons h1 (.nil _))
        obtain ⟨u2, h2, hh2, hpc2, hp2⟩ := k22Launch_storeFire L rank cfg initH hRun1 hp
          (a := A) (q := q) (v := v) (k := fun _ => c) (by simp [Next.cursor, A])
        have hRun2 := run_append' hRun1 (.cons h2 (.nil _))
        obtain ⟨cs', u', hr', hcs', hev', hpc', hp'⟩ := k22Launch_rankRun L rank cfg initH hbx htx n c
          hRun2 hp2 (by rw [hpc2]; simp [A])
        refine ⟨.agent A :: .agent A :: cs', u', .cons h1 (.cons h2 hr'), ?_, ?_, ?_, hp'⟩
        · intro x hx
          simp only [List.mem_cons] at hx
          rcases hx with rfl | rfl | hx
          · rfl
          · rfl
          · exact hcs' x hx
        · rw [hev', hh2]
          simp [handEvents, List.filter_append, occIsSeg, k22HandRun, hs, hn, A]
        · rw [hpc', hpc2]
          simp [Function.update_idem, k22HandEnd, hs, hn, A]
    · exact hstay (by simp [k22HandRun, hs]) (by simp [k22HandEnd, hs])

/-- UNSIGNED helper (round 27). **The hand rank block as a `Run` of `k22Launch`.** From a
reachable configuration with no pending transfer whose hand thread `(bx, tx)` of a rank CTA is
ready at its start PC, the thread alone runs its whole block `k22HandBlock` and then the empty
segment of the DL-85 rank barrier: the hand history gains exactly the block's events, the thread
waits on the barrier's arrival, and no transfer is pending. -/
theorem k22Launch_handBlock_run (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {bx tx : Nat} (hr : cfg.rankBarrier = Bool.true) (hsm : L.smBegin ≤ bx)
    (hbx : bx < L.numSMs) (htx : tx < L.threads) {cs : Schedule} {u : Config K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    (hp : u.pending = [])
    (hpc : u.pc (Layout.layoutThread rank bx tx) = some (.ready (k22StartPC L bx tx))) :
    ∃ cs' u', Run (Layout.k22Launch L rank cfg) u cs' u' ∧
      (∀ x ∈ cs', x = .agent (Layout.layoutThread rank bx tx)) ∧
      handEvents u'.history = handEvents u.history ++
        k22HandBlock L rank cfg bx tx (Layout.layoutThread rank bx tx) ∧
      u'.pc = Function.update u.pc (Layout.layoutThread rank bx tx)
        ((Layout.k22Next L rank cfg bx tx .rankBarArrive).cursor) ∧
      u'.pending = [] := by
  obtain ⟨cs1, u1, hr1, hcs1, hev1, hpc1, hp1⟩ :=
    k22Launch_rankRun L rank cfg initH hbx htx (k22HandFuel L bx tx) (k22StartPC L bx tx) hRun hp hpc
  rw [k22HandEnd_rankBarArrive L rank cfg bx tx hr hsm hbx] at hpc1
  have h2 := k22Launch_segStep L rank cfg (u := u1) hbx htx (pc := .rankBarArrive)
    (by rw [hpc1]; simp)
  refine ⟨cs1 ++ [.agent (Layout.layoutThread rank bx tx)], _, run_append' hr1 (.cons h2 (.nil _)),
    ?_, ?_, ?_, ?_⟩
  · intro x hx
    rcases List.mem_append.1 hx with hx | hx
    · exact hcs1 x hx
    · simpa using hx
  · simp only [handEvents_append_seg, hev1, k22HandBlock]
  · simp only [hpc1, Function.update_idem]
  · exact hp1

/-- The hand rank block does not depend on the barrier configuration beyond `rankBarrier`. -/
theorem k22HandRun_cfg (L : LayoutParams) (rank : Rank) {cfg cfg' : K22BarrierCfg}
    (hr : cfg.rankBarrier = cfg'.rankBarrier) (bx tx : Nat) :
    ∀ n pc, k22HandRun L rank cfg bx tx n pc = k22HandRun L rank cfg' bx tx n pc
  | 0, _ => rfl
  | n + 1, pc => by
    by_cases hs : isRankStorePC pc = Bool.true
    · have hn : Layout.k22Next L rank cfg bx tx pc = Layout.k22Next L rank cfg' bx tx pc := by
        cases pc with
        | rankTokStore i c => rfl
        | rankShStore c => simp [Layout.k22Next, hr]
        | _ => simp [isRankStorePC] at hs
      simp only [k22HandRun, hs, if_true, hn]
      cases Layout.k22Next L rank cfg' bx tx pc with
      | finish => rfl
      | emitGroup e t k => exact congrArg (e :: ·) (k22HandRun_cfg L rank hr bx tx n (k []))
    · simp [k22HandRun, hs]

/-- UNSIGNED helper (round 27). **`LocalStep` at the rank segment** `DL:122–145`. A launch thread
of rank CTA `bx` at a ready cursor `p` holding `k22RankRest` (the clear barrier passed), whose hand
thread is still at its start PC, runs the rank segment: under the premises of
`genK22C_rankSeg_k22Occ` (the frame facts at `p.frame s.mem` and the segment's run to `g`) and the
barrier facts of `genK22C_rankBarrier_curSim` at `g`, the hand thread alone runs its whole rank
block `k22HandBlock` (`k22Launch_handBlock_run`), the occurrence is a `K22Occ` of that block, and
both threads wait at the DL-85 rank barrier, related by `CurSim.atBarrier`. -/
theorem genK22C_rankSeg_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {s s' : Config (Except String Cursor)}
    {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs} {p : Cursor}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (htodo : p.todo = k22RankRest cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) {g0 t0 : Nat}
    (hag : a.worker.agent = .thread a.worker.cta g0 t0)
    (hwag : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hctx : a.worker.allocs = k22Allocs) (ha : AllocsScoped a.worker)
    (hk8 : a.worker.consts.lookup `ranks_per_sm = some (.integer 8))
    (hst : a.worker.storage `is_in_rank ≠ a.worker.storage `expert_idx ∧
      a.worker.storage `is_in_rank ≠ a.worker.storage `rank_idx)
    (hsb : ∀ n ∈ k22TokNames, a.worker.storage `expert_begin ≠ a.worker.storage n)
    (hse : ∀ n ∈ k22TokNames, a.worker.storage `expert_end ≠ a.worker.storage n)
    (hbe : a.worker.storage `expert_begin ≠ a.worker.storage `expert_end)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8)
    (hbx : L.smBegin ≤ bx) (hb : bx < L.numSMs) {g : Expr.Frame}
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx a.worker.storage) (p.frame s.mem))
    (hX : K22SegExtra L rank bx tx a.worker.storage (p.frame s.mem))
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) (p.frame s.mem))
    (hrun : (stmtsFx a.worker (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok g)
    (hn : SyncCut.threadsOf g.names = .ok 256) (hk : SyncCut.phaseOf g.names = .ok 2)
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2)
    (hstep : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p) (.inr (genK22C_rankRest_code cfg clearCfg h hr htodo hsig).2)
  rw [hagt] at hseg hnx
  obtain ⟨cs0, hRun0⟩ := hR.handRun
  obtain ⟨csH, uH, hrH, hcsH, hevH, hpcH, hpH⟩ := k22Launch_handBlock_run L rank {} initH
    (bx := bx) (tx := tx) rfl hbx hb (by omega) hRun0 hR.pendU hhand
  obtain ⟨k1, hk1, hcur⟩ := genK22C_rankBarrier_curSim cfg clearCfg h hr L rank bx tx (tx / 32)
    a.worker a.signalRegion p _ htodo hsig hpend hterm hwag s.mem hrun hn hk p.todo
  have hblk : k22HandBlock L rank {} bx tx (Layout.layoutThread rank bx tx) =
      k22HandBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) := by
    simp only [k22HandBlock, k22HandRun_cfg L rank (cfg := {}) (cfg' := cfg) (by rw [hr]) bx tx]
    rfl
  cases hstep with
  | fire atPC => rw [hpc] at atPC; cases atPC
  | segment atPC code _ _ _ =>
    rw [hpc] at atPC
    cases atPC
    subst code
    refine ⟨csH, uH, _, [k22HandBlock L rank cfg bx tx
        (simAgent (.thread (Layout.layoutCta rank bx) (tx / 32) tx))], hrH,
      (fun x hx => by rw [hcsH x hx]; rfl), rfl, by simp [Occurrence.program?], ?_, ?_, ?_,
      hR.pendG, hpH⟩
    · rw [hevH, hblk, List.flatten_singleton]
    · refine ⟨?_, trivial⟩
      rw [hseg]
      exact genK22C_rankSeg_k22Occ cfg clearCfg h hr L rank bx tx (tx / 32) a.worker hag hctx ha hk8
        hst hsb hse hbe h256 htx h8 hbx hb a.signalRegion htodo hsig hpend s.mem hf hX hs hrun
        s.history
    · have hH : uH.pc (.thread (Layout.layoutCta rank bx) 0 tx) =
          some (.waiting ⟨Layout.layoutThread rank bx tx,
            .bump ⟨.phase (Layout.layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
            (fun _ => .rankBarWait)) := by
        rw [hpcH]
        exact Function.update_self ..
      refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · have hk22 : k22J L bx = 1 := by simp [k22J, Nat.not_lt.2 hbx]
        rw [hH, hk22]
        simp only [Function.update_self, hnx, hk1, Next.cursor]
        exact hcur
      · rw [hH]
        refine ⟨fun _ _ hq => (by cases hq), fun _ _ _ hq => (by cases hq),
          fun _ _ hm => absurd hm k22MidHand_bump, fun _ _ _ _ hq _ => ?_, fun _ _ hq => (by cases hq),
          fun _ _ hq _ => (by cases hq), fun hj => absurd hj (by simp [k22J, Nat.not_lt.2 hbx])⟩
        simp only [Function.update_self, hnx, hk1, Next.cursor] at hq
        cases hq
        exact ⟨by simp [seenOf_seg, hseen, k22J, Nat.not_lt.2 hbx], by simp [seenOf_seg, hseen]⟩

/-! ### Round 27 (§41): the expert occurrence with the head's `DL:89` clear

An expert CTA has no clear barrier (`k22J = 0`), so its first segment runs the head `DL:78–93`
together with the expert segment `DL:96–101`. With the pad cells extra (§39) the head's clear of
row `tx` no longer breaks the write clause: a column below `L.expertCount bx` is the image of a
hand store (`k22HandExpBlock_hys`), a column above is a pad cell. `OccSim.union_seg` adds a
footprint whose writes are extra or hand-store images and whose reads are extra to a segment's
`OccSim`; `k22ExpOcc_withHead` instantiates it for the head's writes (thread-local cells and row
`tx` of the counts view). The head's footprint bound itself is the named premise `hW0`/`hR0`, the
same bound as the rank head's `hfp`. -/

/-- A segment `OccSim` survives adding a footprint whose writes are extra or the images of hand
stores of the block and whose reads are extra. -/
theorem OccSim.union_seg {φ : Addr → Addr} {extra cl : Set Addr} {c : Cta} {j off seen : Nat}
    {a : Agent} {R W R0 W0 : Set Addr} {ys : List Occurrence}
    (hx : OccSim φ extra cl c j off seen (.segment a R W) ys)
    (hW0 : ∀ p ∈ W0, p ∈ extra ∨ ∃ q, p = φ q ∧ ∃ y ∈ ys, y.access q .store .plain)
    (hR0 : R0 ⊆ extra) : OccSim φ extra cl c j off seen (.segment a (R0 ∪ R) (W0 ∪ W)) ys := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := hx
  refine ⟨h1, fun q hq => (h2 q hq).imp_left Or.inr, fun q hq => Or.inr (h3 q hq),
    fun p hp => ?_, fun p hp => ?_⟩
  · rcases hp with hp | hp
    · rcases hW0 p hp with h | h
      · exact .inl h
      · exact .inr (.inr h)
    · exact h4 p hp
  · rcases hp with hp | hp
    · exact .inl (hR0 hp)
    · exact h5 p hp

/-- UNSIGNED helper (round 27). **The expert occurrence with the head.** On the offset-0 counts
view `rsh` of expert CTA `bx`, an expert-segment `OccSim` against the hand expert block stays an
`OccSim` after adding a head footprint that writes only thread-local cells and row `tx` of the
view (`hW0`) and reads only extra cells (`hR0`): row cells below `L.expertCount bx` are hand-store
images, the others pad cells (`k22ExpPad_sub_extra`). -/
theorem k22ExpOcc_withHead {L : LayoutParams} {rank : Rank} {cfg : K22BarrierCfg} {bx tx : Nat}
    {rsh : Expr.Region}
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (hsm : bx < L.smBegin) (htx : tx < 256) {a a' : Agent} {cl : Set Addr} {c : Cta}
    {j off seen : Nat} {R W R0 W0 : Set Addr}
    (hx : OccSim (k22φ L) (k22Extra L rank) cl c j off seen (.segment a' R W)
      (k22HandExpBlock L rank cfg bx tx a))
    (hW0 : ∀ p ∈ W0, p ∈ localCells ∨ ∃ e < 4, p = rowCell rsh tx e)
    (hR0 : R0 ⊆ k22Extra L rank) :
    OccSim (k22φ L) (k22Extra L rank) cl c j off seen (.segment a' (R0 ∪ R) (W0 ∪ W))
      (k22HandExpBlock L rank cfg bx tx a) := by
  refine OccSim.union_seg hx (fun p hp => ?_) hR0
  rcases hW0 p hp with hl | ⟨e, he, rfl⟩
  · exact .inl (local_mem_k22Extra L rank hl)
  · by_cases hce : e < L.expertCount bx
    · obtain ⟨y, hy, hya⟩ := k22HandExpBlock_hys L rank cfg bx tx a hsm e hce
      exact .inr ⟨_, rowCell_shExp hbase L tx e, y, hy, hya⟩
    · left
      rw [rowCell_shExp hbase L tx e, k22φ_shExp_φSh]
      exact k22ExpPad_sub_extra L rank ⟨bx, tx, e, hsm, htx, by omega, he, rfl⟩

/-! ### Round 28 (§42): the head's footprint `hfp`, through the spliced branches

`genK22C_head_localStep` (§38) takes the head segment's footprint bound `hfp` as a named premise.
`genK22C_head_fp` proves it on a rank CTA. The head segment is the nested walk of the start cursor:
the head `DL:78–93`, the spliced `DL:95` branch (guard false, so no statement), the head
`DL:110–116`, the spliced `DL:118` branch (guard true) and its first two statements `DL:119–120`,
up to the clear barrier. `WalkAt` is a walk's footprint at one frame; `walkAt_seq`, `walkAt_cond`,
`walkAt_leaf`, `walkAt_plain` (a site-free list, from the per-statement `Fx.Bounded` of the
calculus) and `walkAt_branch` (a spliced branch, at the arm its guard selects) compose it along the
walk the head run takes. The calculus is extended by the two shared allocations: `DL:88` binds the
counts view, whose region set is extra on a rank CTA (`genK22_dl88_bounded`,
`k22View_exp_regionSet`); `DL:119` binds the rank buffer, which no name of the invariant names, and
`DL:120` clears cells of that buffer only (`k22View_rank_cells`), all in `k22RankCleared`
(`k22RankArm2_walkAt`). The one named premise beyond the head run's is `hs0`: the start frame binds
none of the six head names (`k22HeadFpNames`) to a region outside `k22Extra`.
`k22LowBody_noLoopHide` discharges `hloop` at the start cursor, and `genK22C_head_localStep_start`
is `genK22C_head_localStep` with `hloop` and `hfp` discharged. -/

/-- UNSIGNED helper (round 28). A walk's footprint at one frame lies in `W` (writes) and `R` (reads). -/
def WalkAt (K : Walk) (f : Expr.Frame) (W R : Set Addr) : Prop := K.writes f ⊆ W ∧ K.reads f ⊆ R

theorem walkAt_seq {A : Fx} {K : Walk} {f : Expr.Frame} {W R : Set Addr}
    (hw : A.writes f ⊆ W) (hr : A.reads f ⊆ R) (hk : ∀ g, A.run f = .ok g → WalkAt K g W R) :
    WalkAt (Walk.seq A K) f W R := by
  cases h : A.run f with
  | error e =>
    simp only [WalkAt, Walk.seq, Fx.seq, Walk.fx, h, Set.union_empty]
    exact ⟨hw, hr⟩
  | ok g =>
    simp only [WalkAt, Walk.seq, Fx.seq, Walk.fx, h]
    exact ⟨Set.union_subset hw (hk g h).1, Set.union_subset hr (hk g h).2⟩

theorem walkAt_cond {α : Type} {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr}
    {k : α → Walk} {f : Expr.Frame} {W R : Set Addr} (hG : G f ⊆ R)
    (hk : ∀ x, g f = .ok x → WalkAt (k x) f W R) : WalkAt (Walk.cond g G k) f W R := by
  cases h : g f with
  | error e =>
    simp only [WalkAt, Walk.cond, Fx.cond, Walk.fx, h, Set.union_empty]
    exact ⟨fun _ h => h.elim, hG⟩
  | ok x =>
    simp only [WalkAt, Walk.cond, Fx.cond, Walk.fx, h]
    exact ⟨(hk x h).1, Set.union_subset hG (hk x h).2⟩

theorem walkAt_leaf (chk : Expr.Frame → Except String Unit) (r : List Statement) (f : Expr.Frame)
    (W R : Set Addr) : WalkAt (Walk.leaf chk r) f W R := by
  cases h : chk f <;> simp [WalkAt, Walk.leaf, Fx.cond, Fx.ok, h]

theorem walkAt_fail (e : String) (f : Expr.Frame) (W R : Set Addr) : WalkAt (Walk.fail e) f W R :=
  ⟨fun _ h => h.elim, fun _ h => h.elim⟩

theorem Fx.bounded_mono {P : Expr.Frame → Prop} {W W' R : Set Addr} {F : Fx}
    (h : Fx.Bounded P W R F) (hW : W ⊆ W') : Fx.Bounded P W' R F :=
  fun f hf => ⟨(h f hf).1.trans hW, (h f hf).2.1, (h f hf).2.2⟩

/-- UNSIGNED helper (round 28). **The walk of a site-free list** has its statements' bounds at
`f`, followed by the continuation's footprint at the list's end frame. -/
theorem walkAt_plain (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    {P : Expr.Frame → Prop} {W R : Set Addr} :
    ∀ (ss after : List Statement) (K : Walk) (f : Expr.Frame),
      Macro.anyNestedList (Cursor.site sig) ss = Bool.false →
      (∀ s ∈ ss, Fx.Bounded P W R (stmtFx ctx s lib)) → P f →
      (∀ g, (stmtsFx ctx ss lib).run f = .ok g → P g → WalkAt K g W R) →
      WalkAt (Nested.walkL ctx sig chk ss after K lib) f W R
  | [], after, K, f, _, _, hf, hK => by
    simp only [Nested.walkL]
    exact hK f rfl hf
  | s :: ss, after, K, f, hn, hb, hf, hK => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hn
    rw [Nested.walkL, walkS_plain ctx sig chk lib hn.1]
    obtain ⟨hw, hr, hp⟩ := hb s (by simp) f hf
    refine walkAt_seq hw hr fun g hg => walkAt_plain ctx sig chk lib ss after K g hn.2
      (fun t ht => hb t (by simp [ht])) (hp g hg) fun g' hg' hpg' => hK g' ?_ hpg'
    simp only [stmtsFx, Fx.seq, hg]
    exact hg'

/-- UNSIGNED helper (round 28). **A spliced branch** has its guard's reads at `f`, followed by the
footprint of the arm the guard selects. -/
theorem walkAt_branch (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    {c : Value} {yes no after : List Statement} {K : Walk} {f : Expr.Frame} {W R : Set Addr}
    (hs : Cursor.site sig (.branch c yes no) = Bool.false)
    (hn : (Macro.anyNestedList (Cursor.site sig) yes ||
      Macro.anyNestedList (Cursor.site sig) no) = Bool.true)
    (hG : Expr.evalReads f c ⊆ R)
    (hk : ∀ b, Expr.eval f c = .ok (.boolean b) →
      WalkAt (Nested.walkL ctx sig chk (if b then yes else no) after K lib) f W R) :
    WalkAt (Nested.walkS ctx sig chk (.branch c yes no) after K lib) f W R := by
  rw [Nested.walkS, if_neg (by rw [hs]; decide), if_pos hn]
  refine walkAt_cond hG fun x hx => ?_
  cases x with
  | boolean b =>
    cases b
    · exact hk Bool.false hx
    · exact hk Bool.true hx
  | _ => exact walkAt_fail _ _ _ _

/-- UNSIGNED (round 28). The names the head `DL:78–120` binds and reads through an index, besides
the rank buffer of `DL:119`. -/
def k22HeadFpNames : List Name :=
  [`tokens_per_expert_per_thread, `expert_begin_idx, `expert_end_idx, `sm_begin, `rank_begin_idx,
    `rank_end_idx]

/-- On a rank CTA the counts view's region set is extra. -/
theorem k22View_exp_regionSet (storage : Name → String) (cta : Cta) (tid : Option Nat)
    {L : LayoutParams} {rank : Rank} {bx : Nat} (hcta : cta = Layout.layoutCta rank bx)
    (hstE : storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hsm : L.smBegin ≤ bx) :
    regionSet (k22View storage cta tid expShAlloc [256, 4]) ⊆ k22Extra L rank := by
  rintro q ⟨hs, hreg⟩
  refine .inr (.inl ⟨bx, .inl hsm, ?_, ?_⟩)
  · simpa [k22View, expShAlloc, Allocation.addr, AllocForm.space, hcta] using hs
  · simpa [k22View, expShAlloc, Allocation.addr, hstE] using hreg

/-- UNSIGNED helper (round 28). **`DL:88` in the bound calculus**: the shared allocation writes and
reads nothing and keeps `RegionsIn Ns X` when the counts view's region set is in `X`. -/
theorem genK22_dl88_bounded (c : Worker) (lib : Ops.Library) (hctx : c.allocs = k22Allocs)
    (hk : K22Consts c.consts) {Ns : List Name} {X : Set Addr}
    (hsub : regionSet (k22View c.storage c.cta c.tid expShAlloc [256, 4]) ⊆ X) :
    Fx.Bounded (RegionsIn Ns X) X X (stmtFx c dl88 lib) := by
  have hfind : c.allocs.find? (·.name == `tokens_per_expert_per_thread) = some expShAlloc := by
    rw [hctx]; rfl
  have hfx : stmtFx c dl88 lib = allocFx c expShAlloc := by
    simp only [dl88_eq, stmtFx, hfind]
  intro f hf
  refine ⟨by rw [hfx]; exact fun _ h => h.elim, by rw [hfx]; exact fun _ h => h.elim, fun g hg => ?_⟩
  rw [genK22_dl88_ok c lib hctx f hk] at hg
  cases hg
  intro m hm r hmem
  rcases List.mem_cons.1 hmem with he | he
  · cases he
    exact hsub
  · exact hf m hm r he

/-- UNSIGNED helper (round 28). **The cells of the `DL:119` rank buffer** of a rank CTA are the
`DL:120` clear class `k22RankCleared`, cell by cell. -/
theorem k22View_rank_cells (storage : Name → String) (cta : Cta) (tid : Option Nat)
    {L : LayoutParams} {rank : Rank} {bx : Nat} (hcta : cta = Layout.layoutCta rank bx)
    (hstR : storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs) :
    (k22View storage cta tid rankShAlloc [256, 8]).cells ⊆ k22RankCleared L rank := by
  intro p hp
  obtain ⟨o, ho, rfl⟩ := List.mem_map.1 (Expr.mem_cells.1 hp)
  have hext : (k22View storage cta tid rankShAlloc [256, 8]).extents = [256, 8] := rfl
  rw [hext, Expr.mem_indices] at ho
  match o, ho with
  | [a, b], ho =>
    simp only [Expr.inBounds, Bool.and_eq_true, decide_eq_true_eq] at ho
    refine ⟨bx, a, b, hsm, hb, by omega, by omega, ?_⟩
    rw [φSh_rank]
    simp [Expr.Region.addrAt, Expr.offsetOf, k22View, Expr.denseAxes, rankShAlloc, Allocation.addr,
      AllocForm.space, hcta, hstR]
  | [], ho | [_], ho | _ :: _ :: _ :: _, ho => simp [Expr.inBounds] at ho

/-- The walk of a cut at the clear barrier is a leaf, so it has an empty footprint. -/
theorem walkAt_barrier (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (A B : List Statement) (K : Walk) (f : Expr.Frame) (W R : Set Addr) :
    WalkAt (Nested.walkL ctx [] chk (barrier :: A) B K lib) f W R := by
  have hb : barrier = .invoke `T.sync_threads [] := rfl
  have hsite : Cursor.site [] (.invoke `T.sync_threads []) = Bool.true := by decide +kernel
  rw [hb, Nested.walkL]
  simp only [Nested.walkS, Nested.plain, hsite, if_true]
  exact walkAt_leaf _ _ _ _ _

/-- UNSIGNED helper (round 28). **`DL:119–120` in the walk**: the allocation reads and writes
nothing, and the clear writes only cells of the rank buffer it binds (`k22View_rank_cells`) and
reads nothing; then the continuation's footprint. -/
theorem k22RankArm2_walkAt (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts) {L : LayoutParams} {rank : Rank}
    {bx : Nat} (hcta : ctx.cta = Layout.layoutCta rank bx)
    (hstR : ctx.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs) (after : List Statement) (K : Walk)
    (hK : ∀ g, WalkAt K g (k22Extra L rank ∪ k22Cleared L rank) (k22Extra L rank))
    (f : Expr.Frame) :
    WalkAt (Nested.walkL ctx [] chk [dl119, dl120Stmt] after K
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) f
      (k22Extra L rank ∪ k22Cleared L rank) (k22Extra L rank) := by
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
      fixed := rankShAlloc.name :: f.fixed } : Expr.Frame).names.lookup `tokens_per_rank_per_thread) =
      some (.region (k22View ctx.storage ctx.cta ctx.tid rankShAlloc [256, 8])) := by
    simp [List.lookup, rankShAlloc]
  refine walkAt_seq (fun q hq => ?_) (fun q hq => ?_) fun g _ => hK g
  · simp only [dl120Stmt, stmtFx, invokeFx] at hq
    split at hq
    · rename_i k hk'
      obtain ⟨r, hl', hw⟩ := clear_contractFor ctx k22Plan hk'
      have e := hl'.symm.trans hl
      simp only [Option.some.injEq, Expr.Scalar.region.injEq] at e
      subst e
      exact .inr (.inl (k22View_rank_cells _ _ _ hcta hstR hsm hb (hw _ hq)))
    · exact hq.elim
  · simp only [dl120Stmt, stmtFx, invokeFx] at hq
    split at hq
    · rename_i k hk'
      rw [clear_contract_reads ctx k22Plan hk'] at hq
      exact hq.elim
    · exact hq.elim

/-- The head's site-free statements other than `DL:88` are in the read calculus for the head names. -/
theorem k22HeadStmts_readsOk :
    ∀ s ∈ [SyncCut.declareThreads 256, dl89, dl90a, dl91, dl93a, dl93, dl111, dl112, dl113, dl114,
      dl115, dl116], segOk k22Allocs k22HeadFpNames s = Bool.true ∧
        stmtReadsOk k22HeadFpNames s = Bool.true := by
  decide +kernel

/-- UNSIGNED helper (round 28). **The head's statements in the bound calculus**, on a rank CTA:
each statement of `DL:78–93` and of `DL:110–116` writes and reads only extra cells and keeps
`RegionsIn k22HeadFpNames (k22Extra L rank)`. -/
theorem k22HeadStmts_bounded (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams)
    (rank : Rank) {bx : Nat} (ctx : Worker) (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts)
    (hcta : ctx.cta = Layout.layoutCta rank bx)
    (hstE : ctx.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hsm : L.smBegin ≤ bx) (tx : Nat) :
    ∀ s ∈ (k22LowBody cfg clearCfg tx).take 8 ++ ((genBodyC cfg clearCfg).drop 9).take 6,
      Fx.Bounded (RegionsIn k22HeadFpNames (k22Extra L rank)) (k22Extra L rank ∪ k22Cleared L rank)
        (k22Extra L rank)
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) := by
  have hX := local_mem_k22Extra L rank
  have B : ∀ s, segOk ctx.allocs k22HeadFpNames s = Bool.true →
      stmtReadsOk k22HeadFpNames s = Bool.true →
      Fx.Bounded (RegionsIn k22HeadFpNames (k22Extra L rank)) (k22Extra L rank ∪ k22Cleared L rank)
        (k22Extra L rank)
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) :=
    fun s h1 h2 => Fx.bounded_mono (stmtFx_boundedR hX ctx k22Plan s h1 h2) Set.subset_union_left
  have C : ∀ s ∈ [SyncCut.declareThreads 256, dl89, dl90a, dl91, dl93a, dl93, dl111, dl112, dl113,
      dl114, dl115, dl116], Fx.Bounded (RegionsIn k22HeadFpNames (k22Extra L rank))
        (k22Extra L rank ∪ k22Cleared L rank) (k22Extra L rank)
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) :=
    fun s hs => B s (by rw [hctx]; exact (k22HeadStmts_readsOk s hs).1) (k22HeadStmts_readsOk s hs).2
  rw [k22LowBody_take8, k22RankHead_eq]
  intro s hs
  simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl | hs
  · exact C _ (by simp)
  · exact B _ (by simp [segOk]) (by simp [stmtReadsOk, valReadsOk])
  · exact Fx.bounded_mono (genK22_dl88_bounded ctx _ hctx hk
      (k22View_exp_regionSet _ _ _ hcta hstE hsm)) Set.subset_union_left
  · exact C s (by simp only [List.mem_cons, List.not_mem_nil, or_false]; tauto)

/-- UNSIGNED helper (round 28). **`hfp` for the head** (`DL:78–120`, rank CTA). Under the head-run
premises `h1`, `hg1`, `h2`, `hg2` of `genK22C_clearBarrier_curSim` (the `DL:95` guard false at
`g1`, the `DL:118` guard true at `g2`), on a rank CTA `bx` with the lowering's records, the
captures `K22Consts` and the default storage names of the two shared buffers, and with the named
premise `hs0` (the start frame binds no head name to a region outside `k22Extra`), the start
cursor's segment writes only inside `k22Extra L rank ∪ k22Cleared L rank` and reads only inside
`k22Extra L rank`: thread-local cells, the rank CTA's counts buffer (`DL:89`) and, cell by cell,
the rank buffer (`DL:120`). -/
theorem genK22C_head_fp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) {bx : Nat} (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts)
    (hcta : ctx.cta = Layout.layoutCta rank bx)
    (hstE : ctx.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hstR : ctx.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs) (σ : DistState) {g1 g2 : Expr.Frame}
    (hs0 : RegionsIn k22HeadFpNames (k22Extra L rank) (p.frame σ))
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx ctx (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true)) :
    ((Nested.program ctx layout (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).segment
        (.ok p)).writes σ ⊆ k22Extra L rank ∪ k22Cleared L rank ∧
      ((Nested.program ctx layout (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).segment
        (.ok p)).reads σ ⊆ k22Extra L rank := by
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
  have hbd := k22HeadStmts_bounded cfg clearCfg L rank ctx hctx hk hcta hstE hsm tx
  show WalkAt (Nested.walk ctx layout p lib) (p.frame σ) (k22Extra L rank ∪ k22Cleared L rank)
      (k22Extra L rank)
  rw [hw, hpend, hsig, htodo]
  refine walkAt_seq (by simp [LocalWord.writeback, Fx.ok]) (by simp [LocalWord.writeback, Fx.ok])
    fun f hf => ?_
  have hf' : f = p.frame σ := by
    simp only [LocalWord.writeback, Fx.ok, Except.ok.injEq] at hf
    exact hf.symm
  subst hf'
  rw [k22LowBody_split cfg clearCfg tx, walkL_append, hd]
  refine walkAt_plain ctx [] _ lib _ _ _ _ (k22LowBody_head_free cfg clearCfg tx)
    (fun s hs => hbd s (List.mem_append_left _ hs)) hs0 fun g hg hP1 => ?_
  rw [h1] at hg
  cases hg
  rw [Nested.walkL]
  refine walkAt_branch ctx [] _ lib hs95 hb95 (valReads_sub hP1 expertGuard (by decide +kernel))
    fun b hb' => ?_
  rw [hg1] at hb'
  cases hb'
  show WalkAt (Nested.walkL ctx [] _ [] _ _ lib) g1 _ _
  rw [Nested.walkL, walkL_append]
  refine walkAt_plain ctx [] _ lib _ _ _ _ hn2
    (fun s hs => hbd s (List.mem_append_right _ hs)) hP1 fun g hg hP2 => ?_
  rw [h2] at hg
  cases hg
  rw [Nested.walkL]
  refine walkAt_branch ctx [] _ lib hs118 hb118 (valReads_sub hP2 rankGuard (by decide +kernel))
    fun b hb' => ?_
  rw [hg2] at hb'
  cases hb'
  show WalkAt (Nested.walkL ctx [] _ (armOf (dl118C cfg clearCfg)) _ _ lib) g2 _ _
  rw [ha, walkL_append, k22RankArm_take2 cfg clearCfg h]
  exact k22RankArm2_walkAt ctx _ hctx hk hcta hstR hsm hb _ _
    (fun g => walkAt_barrier ctx _ lib _ _ _ g _ _) g2

/-- UNSIGNED helper (round 28). **`hloop` at the start cursor**: no loop of the lowered body hides
a site. -/
theorem k22LowBody_noLoopHide (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (tx : Nat) :
    Macro.anyNestedList (Unroll.loopHides []) (k22LowBody cfg clearCfg tx) = Bool.false := by
  show Macro.anyNestedList (Unroll.loopHides []) ((genBodyC cfg clearCfg).drop 2) = Bool.false
  obtain ⟨e, r⟩ := cfg
  unfold genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

/-- UNSIGNED helper (round 28). **`LocalStep` at the head segment from the start cursor**:
`genK22C_head_localStep` with `hloop` (`k22LowBody_noLoopHide`) and `hfp` (`genK22C_head_fp`)
discharged, on a rank CTA (`L.smBegin ≤ bx`, so `k22J L bx = 1`). -/
theorem genK22C_head_localStep_start (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs} {p : Cursor}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0)
    (hnext : ∃ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1)
    (hctx : a.worker.allocs = k22Allocs) (hk : K22Consts a.worker.consts)
    (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hstE : a.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hstR : a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs) {g1 g2 : Expr.Frame}
    (hs0 : RegionsIn k22HeadFpNames (k22Extra L rank) (p.frame s.mem))
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.false))
    (h2 : (stmtsFx a.worker (((genBodyC cfg clearCfg).drop 9).take 6)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hg2 : Expr.eval g2 rankGuard = .ok (.boolean Bool.true))
    (hst : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx :=
  genK22C_head_localStep env σ threads cfg clearCfg L rank initH hR hth hagt hpc hhand
    (by simp [k22J, Nat.not_lt.2 hsm])
    (by rw [hsig, htodo]; exact k22LowBody_noLoopHide cfg clearCfg tx) hseen hnext
    (genK22C_head_fp cfg clearCfg h he hr L rank a.worker a.signalRegion p htodo hsig hpend hctx hk
      hcta hstE hstR hsm hb s.mem hs0 h1 hg1 h2 hg2) hst

/-! ### Round 28 (§43): the expert `LocalStep` at the start cursor

An expert CTA has no clear barrier, so its first segment runs the head `DL:78–93`, the spliced
`DL:95` branch (guard true) and the expert segment `DL:96–101`, up to the DL-85 expert barrier.
`genK22C_expSeg_segFp` gives that segment's footprint exactly: the head's from the start frame, the
guard's reads and the expert segment's from the head's end frame (`walk_seq_fp`, `walk_cond_fp`,
`walkL_plain_fp`, `walk_barrier_fp`). On the hand side, `k22Launch_expRun` and
`k22Launch_handExpBlock_run` run the hand expert block `k22HandExpBlock` as a `Run`, in the pattern
of §40, up to the arrival on the DL-85 expert barrier. `genK22C_expSeg_localStep` composes them
with `k22ExpOcc_withHead` (§41): the generated occurrence is a `K22Occ` of the hand expert block,
and both threads wait at the DL-85 expert barrier, related by the `CurSim` of
`genK22C_expertBarrier_curSim_frame`. Its named premises are that `CurSim` (`hcur`), the expert
segment's `OccSim` (`hocc`, `genK22_expertSeg_occSim`) and the expert head's footprint bound
(`hW0`/`hR0`). -/

theorem walk_seq_fp {A : Fx} {K : Walk} {f g : Expr.Frame} (h : A.run f = .ok g) :
    (Walk.seq A K).writes f = A.writes f ∪ K.writes g ∧
      (Walk.seq A K).reads f = A.reads f ∪ K.reads g := by
  constructor <;> simp only [Walk.seq, Fx.seq, Walk.fx, h]

theorem walk_cond_fp {α : Type} {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr}
    {k : α → Walk} {f : Expr.Frame} {x : α} (h : g f = .ok x) :
    (Walk.cond g G k).writes f = (k x).writes f ∧ (Walk.cond g G k).reads f = G f ∪ (k x).reads f := by
  constructor <;> simp only [Walk.cond, Fx.cond, Walk.fx, h]

theorem walk_leaf_fp (chk : Expr.Frame → Except String Unit) (r : List Statement) (f : Expr.Frame) :
    (Walk.leaf chk r).writes f = ∅ ∧ (Walk.leaf chk r).reads f = ∅ := by
  cases h : chk f <;> simp [Walk.leaf, Fx.cond, Fx.ok, h]

/-- UNSIGNED helper (round 28). **The walk of a site-free list that runs**: its footprint is the
list's, then the continuation's at the list's end frame. -/
theorem walkL_plain_fp (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ (ss after : List Statement) (K : Walk) (f g : Expr.Frame),
      Macro.anyNestedList (Cursor.site sig) ss = Bool.false → (stmtsFx ctx ss lib).run f = .ok g →
      (Nested.walkL ctx sig chk ss after K lib).writes f = (stmtsFx ctx ss lib).writes f ∪ K.writes g ∧
        (Nested.walkL ctx sig chk ss after K lib).reads f = (stmtsFx ctx ss lib).reads f ∪ K.reads g
  | [], after, K, f, g, _, hg => by
    have e : g = f := (Except.ok.inj hg).symm
    subst e
    constructor <;> simp only [Nested.walkL, stmtsFx, Fx.ok, Set.empty_union]
  | s :: ss, after, K, f, g, hn, hg => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hn
    obtain ⟨g1, hg1, hg2⟩ := Expr.bind_ok hg
    obtain ⟨ih1, ih2⟩ := walkL_plain_fp ctx sig chk lib ss after K g1 g hn.2 hg2
    rw [Nested.walkL, walkS_plain ctx sig chk lib hn.1]
    obtain ⟨e1, e2⟩ := walk_seq_fp (K := Nested.walkL ctx sig chk ss after K lib) hg1
    rw [e1, e2, ih1, ih2]
    constructor <;> simp only [stmtsFx, Fx.seq, hg1, Set.union_assoc]

theorem walk_barrier_fp (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (A B : List Statement) (K : Walk) (f : Expr.Frame) :
    (Nested.walkL ctx [] chk (barrier :: A) B K lib).writes f = ∅ ∧
      (Nested.walkL ctx [] chk (barrier :: A) B K lib).reads f = ∅ := by
  have hb : barrier = .invoke `T.sync_threads [] := rfl
  have hsite : Cursor.site [] (.invoke `T.sync_threads []) = Bool.true := by decide +kernel
  rw [hb, Nested.walkL]
  simp only [Nested.walkS, Nested.plain, hsite, if_true]
  exact walk_leaf_fp _ _ _

/-- UNSIGNED helper (round 28). **The expert start segment's footprint.** From a start cursor
holding `k22LowBody`, on an expert-CTA path (the head runs to `g1`, the `DL:95` guard holds there,
the expert segment runs to `g2`), the segment writes what the head writes from the start frame and
the expert segment from `g1`, and reads what they read plus the guard's reads at `g1`. -/
theorem genK22C_expSeg_segFp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (σ : DistState) {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2) :
    ((Nested.program ctx layout (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).segment
        (.ok p)).writes σ =
      (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes (p.frame σ) ∪
      (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes g1 ∧
    ((Nested.program ctx layout (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).segment
        (.ok p)).reads σ =
      ((stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads (p.frame σ) ∪
        Expr.evalReads g1 expertGuard) ∪
      (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads g1 := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  obtain ⟨hs, ha, -, hn2, hb95, hs95, -⟩ := genK22C_expertArm_split cfg clearCfg h he hr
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
  show (Nested.walk ctx layout p lib).writes (p.frame σ) = _ ∧
    (Nested.walk ctx layout p lib).reads (p.frame σ) = _
  rw [hw, hpend, hsig, htodo]
  have hwb : (LocalWord.writeback ctx none).run (p.frame σ) = .ok (p.frame σ) := by
    simp [LocalWord.writeback, Fx.ok]
  have hwbw : (LocalWord.writeback ctx none).writes (p.frame σ) = ∅ := by
    simp [LocalWord.writeback, Fx.ok]
  have hwbr : (LocalWord.writeback ctx none).reads (p.frame σ) = ∅ := by
    simp [LocalWord.writeback, Fx.ok]
  obtain ⟨e1, e2⟩ := walk_seq_fp (K := Nested.walkL ctx [] (Nested.check ctx layout p)
    (k22LowBody cfg clearCfg tx) [] (.leaf (Nested.check ctx layout p []) []) lib) hwb
  rw [e1, e2, hwbw, hwbr, Set.empty_union, Set.empty_union]
  generalize hW8 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8) lib).writes (p.frame σ) = W8
  generalize hR8 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8) lib).reads (p.frame σ) = R8
  generalize hW1 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1) lib).writes g1 = W1
  generalize hR1 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1) lib).reads g1 = R1
  rw [k22LowBody_split cfg clearCfg tx, walkL_append, hd]
  obtain ⟨f1, f2⟩ := walkL_plain_fp ctx [] _ lib _ _ _ _ _ (k22LowBody_head_free cfg clearCfg tx) h1
  rw [f1, f2, hW8, hR8, Nested.walkL, Nested.walkS, if_neg (by rw [hs95]; decide), if_pos hb95]
  rw [(walk_cond_fp (g := (Expr.eval · expertGuard)) (G := (Expr.evalReads · expertGuard)) hg1).1,
    (walk_cond_fp (g := (Expr.eval · expertGuard)) (G := (Expr.evalReads · expertGuard)) hg1).2]
  dsimp only
  rw [ha, walkL_append]
  obtain ⟨a1, a2⟩ := walkL_plain_fp ctx [] _ lib _ _ _ _ _ hn2 h2
  obtain ⟨b1, b2⟩ := walk_barrier_fp ctx (Nested.check ctx layout p) lib
    ((armOf (dl95C cfg clearCfg)).drop 2) ((genBodyC cfg clearCfg).drop 9 ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout p) ((genBodyC cfg clearCfg).drop 9) []
      (.leaf (Nested.check ctx layout p []) []) lib) g2
  rw [a1, a2, b1, b2, Set.union_empty, Set.union_empty, hW1, hR1]
  exact ⟨rfl, (Set.union_assoc _ _ _).symm⟩

/-- A hand expert-store PC's `k22Next` is a plain store of the thread with a constant
continuation. -/
theorem k22Next_expStore (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx col : Nat) :
    ∃ q v c, Layout.k22Next L rank cfg bx tx (.expStore col) =
      .emitGroup ⟨Layout.layoutThread rank bx tx, .access .store q .plain, .store v⟩ [] (fun _ => c) :=
  ⟨_, _, _, rfl⟩

/-- UNSIGNED helper (round 28). **The hand expert-block steps as a `Run`** (§40's pattern): from a
reachable configuration with no pending transfer and the hand thread ready at `pc`, the thread
alone runs `k22HandExpRun … n pc` and ends ready at `k22ExpEnd … n pc`. -/
theorem k22Launch_expRun (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {bx tx : Nat} (hbx : bx < L.numSMs) (htx : tx < L.threads) :
    ∀ (n : Nat) (pc : K22PC) {cs : Schedule} {u : Config K22PC},
      Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u →
      u.pending = [] → u.pc (Layout.layoutThread rank bx tx) = some (.ready pc) →
      ∃ cs' u', Run (Layout.k22Launch L rank cfg) u cs' u' ∧
        (∀ x ∈ cs', x = .agent (Layout.layoutThread rank bx tx)) ∧
        handEvents u'.history = handEvents u.history ++
          (k22HandExpRun L rank cfg bx tx n pc).map
            (Occurrence.issued (Layout.layoutThread rank bx tx)) ∧
        u'.pc = Function.update u.pc (Layout.layoutThread rank bx tx)
          (some (.ready (k22ExpEnd L rank cfg bx tx n pc))) ∧
        u'.pending = []
  | 0, pc, _, u, _, hp, hpc =>
    ⟨[], u, .nil _, by simp, by simp [k22HandExpRun], by
      rw [show k22ExpEnd L rank cfg bx tx 0 pc = pc from rfl, ← hpc, Function.update_eq_self], hp⟩
  | n + 1, pc, cs, u, hRun, hp, hpc => by
    by_cases hs : isExpStorePC pc = Bool.true
    · obtain ⟨col, rfl⟩ : ∃ col, pc = .expStore col := by
        cases pc <;> simp_all [isExpStorePC]
      obtain ⟨q, v, c, hn⟩ := k22Next_expStore L rank cfg bx tx col
      set A := Layout.layoutThread rank bx tx
      have h1 := k22Launch_segStep L rank cfg hbx htx hpc
      rw [hn] at h1
      have hRun1 := run_append' hRun (.cons h1 (.nil _))
      obtain ⟨u2, h2, hh2, hpc2, hp2⟩ := k22Launch_storeFire L rank cfg initH hRun1 hp
        (a := A) (q := q) (v := v) (k := fun _ => c) (by simp [Next.cursor, A])
      have hRun2 := run_append' hRun1 (.cons h2 (.nil _))
      obtain ⟨cs', u', hr', hcs', hev', hpc', hp'⟩ := k22Launch_expRun L rank cfg initH hbx htx n c
        hRun2 hp2 (by rw [hpc2]; simp [A])
      refine ⟨.agent A :: .agent A :: cs', u', .cons h1 (.cons h2 hr'), ?_, ?_, ?_, hp'⟩
      · intro x hx
        simp only [List.mem_cons] at hx
        rcases hx with rfl | rfl | hx
        · rfl
        · rfl
        · exact hcs' x hx
      · rw [hev', hh2]
        simp [handEvents, List.filter_append, occIsSeg, k22HandExpRun, isExpStorePC, hn, A]
      · rw [hpc', hpc2]
        simp [Function.update_idem, k22ExpEnd, hn, A]
    · have he1 : k22HandExpRun L rank cfg bx tx (n + 1) pc = [] := by simp [k22HandExpRun, hs]
      have he2 : k22ExpEnd L rank cfg bx tx (n + 1) pc = pc := by
        cases pc <;> simp_all [isExpStorePC, k22ExpEnd]
      exact ⟨[], u, .nil _, by simp, by simp [he1], by rw [he2, ← hpc, Function.update_eq_self], hp⟩

/-- UNSIGNED helper (round 28). **The hand expert block as a `Run` of `k22Launch`.** From a
reachable configuration with no pending transfer whose hand thread `(bx, tx)` of an expert CTA is
ready at its start PC, the thread alone runs its whole block `k22HandExpBlock` and then the empty
segment of the DL-85 expert barrier: the hand history gains exactly the block's events and the
thread waits on the barrier's arrival. -/
theorem k22Launch_handExpBlock_run (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {bx tx : Nat} (he : cfg.expertBarrier = Bool.true) (hsm : bx < L.smBegin)
    (hbx : bx < L.numSMs) (htx : tx < L.threads) {cs : Schedule} {u : Config K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    (hp : u.pending = [])
    (hpc : u.pc (Layout.layoutThread rank bx tx) = some (.ready (k22StartPC L bx tx))) :
    ∃ cs' u', Run (Layout.k22Launch L rank cfg) u cs' u' ∧
      (∀ x ∈ cs', x = .agent (Layout.layoutThread rank bx tx)) ∧
      handEvents u'.history = handEvents u.history ++
        k22HandExpBlock L rank cfg bx tx (Layout.layoutThread rank bx tx) ∧
      u'.pc = Function.update u.pc (Layout.layoutThread rank bx tx)
        ((Layout.k22Next L rank cfg bx tx .expBarArrive).cursor) ∧
      u'.pending = [] := by
  obtain ⟨cs1, u1, hr1, hcs1, hev1, hpc1, hp1⟩ :=
    k22Launch_expRun L rank cfg initH hbx htx (L.expertCount bx) (k22StartPC L bx tx) hRun hp hpc
  rw [k22ExpEnd_expBarArrive L rank cfg bx tx he hsm] at hpc1
  have h2 := k22Launch_segStep L rank cfg (u := u1) hbx htx (pc := .expBarArrive)
    (by rw [hpc1]; simp)
  refine ⟨cs1 ++ [.agent (Layout.layoutThread rank bx tx)], _, run_append' hr1 (.cons h2 (.nil _)),
    ?_, ?_, ?_, ?_⟩
  · intro x hx
    rcases List.mem_append.1 hx with hx | hx
    · exact hcs1 x hx
    · simpa using hx
  · simp only [handEvents_append_seg, hev1, k22HandExpBlock]
  · simp only [hpc1, Function.update_idem]
  · exact hp1

/-- The hand expert block does not depend on the barrier configuration beyond `expertBarrier`. -/
theorem k22HandExpRun_cfg (L : LayoutParams) (rank : Rank) {cfg cfg' : K22BarrierCfg}
    (he : cfg.expertBarrier = cfg'.expertBarrier) (bx tx : Nat) :
    ∀ n pc, k22HandExpRun L rank cfg bx tx n pc = k22HandExpRun L rank cfg' bx tx n pc
  | 0, _ => rfl
  | n + 1, pc => by
    by_cases hs : isExpStorePC pc = Bool.true
    · have hn : Layout.k22Next L rank cfg bx tx pc = Layout.k22Next L rank cfg' bx tx pc := by
        cases pc with
        | expStore c => simp [Layout.k22Next, he]
        | _ => simp [isExpStorePC] at hs
      simp only [k22HandExpRun, hs, if_true, hn]
      cases Layout.k22Next L rank cfg' bx tx pc with
      | finish => rfl
      | emitGroup e t k => exact congrArg (e :: ·) (k22HandExpRun_cfg L rank he bx tx n (k []))
    · simp [k22HandExpRun, hs]

/-- UNSIGNED helper (round 28). **`LocalStep` at the expert start segment.** A launch thread of
expert CTA `bx` at its start cursor `p` (holding `k22LowBody`), whose hand thread is still at its
start PC, runs its first segment (the head, the `DL:95` guard and the expert segment): the hand
thread alone runs its whole expert block `k22HandExpBlock` (`k22Launch_handExpBlock_run`), the
occurrence is a `K22Occ` of that block (`genK22C_expSeg_segFp`, `k22ExpOcc_withHead`), and both
threads wait at the DL-85 expert barrier, related by `CurSim` (`hcur`). Named premises: the head
and expert-segment runs `h1`, `hg1`, `h2`; the expert segment's `OccSim` `hocc` (what
`genK22_expertSeg_occSim` proves at the same `g1`); the head's footprint bound `hW0`/`hR0`; and
`hcur` (what `genK22C_expertBarrier_curSim_frame` proves). -/
theorem genK22C_expSeg_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {p : Cursor} (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hsm : bx < L.smBegin) (hb : bx < L.numSMs) (htx : tx < L.threads) (htx256 : tx < 256)
    {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hocc : ∀ seen, OccSim (k22φ L) (k22Extra L rank) (k22ExpCleared L rank)
      (Layout.layoutCta rank bx) 0 0 seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
        ((stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).reads g1)
        ((stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes g1))
      (k22HandExpBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) (tx / 32) tx))))
    {rsh : Expr.Region}
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (hW0 : ∀ q ∈ (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes
        (p.frame s.mem), q ∈ localCells ∨ ∃ e < 4, q = rowCell rsh tx e)
    (hR0 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).reads
        (p.frame s.mem) ∪ Expr.evalReads g1 expertGuard ⊆ k22Extra L rank)
    (hcur : ∃ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 ∧
      CurSim L bx tx p.todo (Layout.layoutCta rank bx) 0 0
        (some (.waiting ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ []
          k1))
        (some (.waiting ⟨Layout.layoutThread rank bx tx,
          .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
          (fun _ => .expBarWait))))
    (hpin0 : ∀ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 →
      ∀ vs p', k1 vs = .ok p' → K22MidPin cfg clearCfg p')
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0)
    (hstep : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p)
    (.inl (by rw [hsig, htodo]; exact k22LowBody_noLoopHide cfg clearCfg tx))
  rw [hagt] at hseg hnx
  obtain ⟨cs0, hRun0⟩ := hR.handRun
  obtain ⟨csH, uH, hrH, hcsH, hevH, hpcH, hpH⟩ := k22Launch_handExpBlock_run L rank {} initH
    (bx := bx) (tx := tx) rfl hsm hb htx hRun0 hR.pendU hhand
  obtain ⟨k1, hk1, hcurS⟩ := hcur
  have hk0 : k22J L bx = 0 := by simp [k22J, hsm]
  have hblk : k22HandExpBlock L rank {} bx tx (Layout.layoutThread rank bx tx) =
      k22HandExpBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) := by
    simp only [k22HandExpBlock, k22HandExpRun_cfg L rank (cfg := {}) (cfg' := cfg) (by rw [he]) bx tx]
    rfl
  cases hstep with
  | fire atPC => rw [hpc] at atPC; cases atPC
  | segment atPC code _ _ _ =>
    rw [hpc] at atPC
    cases atPC
    subst code
    refine ⟨csH, uH, _, [k22HandExpBlock L rank cfg bx tx
        (simAgent (.thread (Layout.layoutCta rank bx) (tx / 32) tx))], hrH,
      (fun x hx => by rw [hcsH x hx]; rfl), rfl, by simp [Occurrence.program?], ?_, ?_, ?_,
      hR.pendG, hpH⟩
    · rw [hevH, hblk, List.flatten_singleton]
    · refine ⟨?_, trivial⟩
      rw [hseg]
      refine ⟨bx, tx / 32, tx, rfl, ?_⟩
      obtain ⟨e1, e2⟩ := genK22C_expSeg_segFp cfg clearCfg h he hr a.worker a.signalRegion p htodo
        hsig hpend s.mem h1 hg1 h2
      rw [e1, e2, hk0]
      exact OccSim.mono_cleared Set.subset_union_right
        (k22ExpOcc_withHead hbase hsm htx256 (hocc _) hW0 hR0)
    · have hH : uH.pc (.thread (Layout.layoutCta rank bx) 0 tx) =
          some (.waiting ⟨Layout.layoutThread rank bx tx,
            .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
            (fun _ => .expBarWait)) := by
        rw [hpcH]
        exact Function.update_self ..
      refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · rw [hH, hk0]
        simp only [Function.update_self, hnx, hk1, Next.cursor]
        exact hcurS
      · rw [hH]
        refine ⟨fun _ _ hq => (by cases hq), fun _ _ _ hq => (by cases hq),
          fun _ _ hm => absurd hm k22MidHand_bump, fun _ _ _ _ hq _ => ?_, fun _ _ hq => (by cases hq),
          fun _ _ hq _ => (by cases hq),
          fun _ => ⟨fun _ _ _ _ hq _ _ => by
              simp only [Function.update_self, hnx, hk1, Next.cursor] at hq
              cases hq
              exact hpin0 _ hk1,
            fun _ _ hm => absurd hm k22MidHand_bump,
            fun _ _ _ _ _ _ hn => absurd hn (by simp [seenOf_seg, hseen]),
            fun _ _ hq => (by cases hq)⟩⟩
        simp only [Function.update_self, hnx, hk1, Next.cursor] at hq
        cases hq
        exact ⟨by simp [seenOf_seg, hseen, hk0], by simp [seenOf_seg, hseen]⟩

/-! ### Round 28 (§44): the expert head's footprint `hW0`/`hR0`

On an expert CTA the head `DL:78–93` writes thread-local cells and, by its clear `DL:89`, exactly
row `tx` of the counts view (the share of thread `tx` of the `[256, 4]` buffer,
`Ops.mem_fillShare_rows`), and reads only thread-local cells. `genK22C_expHead_fp` proves this from
the start frame, under the named premise that the start frame binds neither range scalar to a
region outside the thread-local cells (`hs0`); it also keeps that invariant to the head's end
frame, so the `DL:95` guard reads thread-local cells too. `genK22C_expHead_hW0R0` is the premise
pair `hW0`/`hR0` of `genK22C_expSeg_localStep`. -/

/-- A statement list's footprint at one frame. -/
def FxAt (F : Fx) (f : Expr.Frame) (W R : Set Addr) : Prop := F.writes f ⊆ W ∧ F.reads f ⊆ R

theorem fxAt_cons {ctx : Worker} {lib : Ops.Library} {s : Statement} {ss : List Statement}
    {f : Expr.Frame} {W R : Set Addr} (h : FxAt (stmtFx ctx s lib) f W R)
    (hk : ∀ g, (stmtFx ctx s lib).run f = .ok g → FxAt (stmtsFx ctx ss lib) g W R) :
    FxAt (stmtsFx ctx (s :: ss) lib) f W R := by
  cases hr : (stmtFx ctx s lib).run f with
  | error e =>
    simp only [FxAt, stmtsFx, Fx.seq, hr, Set.union_empty]
    exact h
  | ok g =>
    simp only [FxAt, stmtsFx, Fx.seq, hr]
    exact ⟨Set.union_subset h.1 (hk g hr).1, Set.union_subset h.2 (hk g hr).2⟩

/-- The two range scalars of the expert head. -/
def k22ExpHeadNames : List Name := [`expert_begin_idx, `expert_end_idx]

theorem k22ExpHeadStmts_readsOk :
    ∀ s ∈ [SyncCut.declareThreads 256, dl90a, dl91, dl93a, dl93],
      segOk k22Allocs k22ExpHeadNames s = Bool.true ∧ stmtReadsOk k22ExpHeadNames s = Bool.true := by
  decide +kernel

/-- UNSIGNED helper (round 28). **The expert head's footprint.** For a thread `tx` of CTA
`ctx.cta` with the lowering's records and the captures, from every start frame `f` that binds
neither range scalar to a region outside the thread-local cells, the head `DL:78–93` writes only
thread-local cells and row `tx` of the counts view, reads only thread-local cells, and ends (if it
runs) in a frame with the same invariant. -/
theorem genK22C_expHead_fp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (ctx : Worker)
    {g tx : Nat} (hag : ctx.agent = .thread ctx.cta g tx) (htx : tx < 256)
    (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts) (f : Expr.Frame)
    (hs0 : RegionsIn k22ExpHeadNames localCells f) :
    (∀ q ∈ (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f,
      q ∈ localCells ∨ ∃ e < 4, q = rowCell (k22View ctx.storage ctx.cta ctx.tid expShAlloc [256, 4]) tx e) ∧
    (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f ⊆ localCells ∧
    ∀ g1, (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g1 →
      RegionsIn k22ExpHeadNames localCells g1 := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  set rsh := k22View ctx.storage ctx.cta ctx.tid expShAlloc [256, 4]
  set W : Set Addr := localCells ∪ {q | ∃ e < 4, q = rowCell rsh tx e}
  have hX : localCells ⊆ localCells := le_rfl
  have B : ∀ s, segOk ctx.allocs k22ExpHeadNames s = Bool.true →
      stmtReadsOk k22ExpHeadNames s = Bool.true →
      Fx.Bounded (RegionsIn k22ExpHeadNames localCells) W localCells (stmtFx ctx s lib) :=
    fun s h1 h2 => Fx.bounded_mono (stmtFx_boundedR hX ctx k22Plan s h1 h2) Set.subset_union_left
  have C : ∀ s ∈ [SyncCut.declareThreads 256, dl90a, dl91, dl93a, dl93],
      Fx.Bounded (RegionsIn k22ExpHeadNames localCells) W localCells (stmtFx ctx s lib) :=
    fun s hs => B s (by rw [hctx]; exact (k22ExpHeadStmts_readsOk s hs).1)
      (k22ExpHeadStmts_readsOk s hs).2
  have Btx : Fx.Bounded (RegionsIn k22ExpHeadNames localCells) W localCells
      (stmtFx ctx (.assign (.variable `tx) (.integer tx)) lib) :=
    B _ (by simp [segOk]) (by simp [stmtReadsOk, valReadsOk])
  have hrest : Fx.Bounded (RegionsIn k22ExpHeadNames localCells) W localCells
      (stmtsFx ctx [dl90a, dl91, dl93a, dl93] lib) :=
    Fx.bounded_stmts ctx lib _ fun s hs => C s (by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hs ⊢; tauto)
  have hfind : ctx.allocs.find? (·.name == `tokens_per_expert_per_thread) = some expShAlloc := by
    rw [hctx]; rfl
  have hfx : stmtFx ctx dl88 lib = allocFx ctx expShAlloc := by
    simp only [dl88_eq, stmtFx, hfind]
  -- the clear `DL:89` right after `DL:88`: row `tx`, no reads, names kept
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
        obtain ⟨-, -, c, hc4, rfl⟩ := (Ops.mem_fillShare_rows (r := rsh) rfl (by decide)).1 hmem
        refine .inr ⟨c, hc4, ?_⟩
        simp [rowCell, Expr.Region.addrAt, Expr.offsetOf, rsh, k22View, Expr.denseAxes]
        omega
      · exact hq.elim
    · simp only [dl89_eq, stmtFx, invokeFx] at hq
      split at hq
      · rename_i k hk'
        rw [clear_contract_reads ctx k22Plan hk'] at hq
        exact hq.elim
      · exact hq.elim
    · obtain ⟨g', hg', hn', -⟩ := genK22_sharedClear_run ctx hag htx expShAlloc [256, 4] f3 hl
        (sh := .list [.ident `threads, .ident `experts_per_sm]) (ty := .string "int32") rfl
      rw [dl89_eq] at hg
      rw [show (`tokens_per_expert_per_thread : Name) = expShAlloc.name from rfl, hg'] at hg
      cases hg
      exact hn'
  have hP89 : ∀ f3 g : Expr.Frame, g.names = f3.names → RegionsIn k22ExpHeadNames localCells f3 →
      RegionsIn k22ExpHeadNames localCells g :=
    fun f3 g hn hP n hm r hmem => hP n hm r (hn ▸ hmem)
  rw [k22LowBody_take8]
  -- statement by statement: `declareThreads`, `tx`, `DL:88`, `DL:89`, then the rest
  have main : ∀ f, RegionsIn k22ExpHeadNames localCells f →
      FxAt (stmtsFx ctx [SyncCut.declareThreads 256, .assign (.variable `tx) (.integer ↑tx), dl88, dl89,
        dl90a, dl91, dl93a, dl93] lib) f W localCells ∧
      ∀ g1, (stmtsFx ctx [SyncCut.declareThreads 256, .assign (.variable `tx) (.integer ↑tx), dl88,
        dl89, dl90a, dl91, dl93a, dl93] lib).run f = .ok g1 →
        RegionsIn k22ExpHeadNames localCells g1 := by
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
      have hP2 := p1 f2 hf2
      have hP3 : RegionsIn k22ExpHeadNames localCells { f2 with
          names := (expShAlloc.name, .region rsh) :: f2.names, fixed := expShAlloc.name :: f2.fixed } := by
        intro n hm r hmem
        rcases List.mem_cons.1 hmem with he | he
        · cases he
          simp [k22ExpHeadNames, expShAlloc] at hm
        · exact hP2 n hm r he
      have h4 := hrest f4 (hP89 _ _ (hna f4 hf4) hP3)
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
      have hP3 : RegionsIn k22ExpHeadNames localCells { f2 with
          names := (expShAlloc.name, .region rsh) :: f2.names, fixed := expShAlloc.name :: f2.fixed } := by
        intro n hm r hmem
        rcases List.mem_cons.1 hmem with he | he
        · cases he
          simp [k22ExpHeadNames, expShAlloc] at hm
        · exact hP2 n hm r he
      exact (hrest f4 (hP89 _ _ (hna f4 hf4) hP3)).2.2 g1 q4
  obtain ⟨⟨hw, hr⟩, hend⟩ := main f hs0
  exact ⟨fun q hq => hw hq, hr, hend⟩

/-- UNSIGNED helper (round 28). **`hW0`/`hR0` of `genK22C_expSeg_localStep`**, from
`genK22C_expHead_fp`: on the counts view `k22View … expShAlloc [256, 4]`, the head writes local
cells and row `tx`, and the head and the `DL:95` guard read only extra cells. -/
theorem genK22C_expHead_hW0R0 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams)
    (rank : Rank) (ctx : Worker) {g tx : Nat} (hag : ctx.agent = .thread ctx.cta g tx) (htx : tx < 256)
    (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts) (f : Expr.Frame)
    (hs0 : RegionsIn k22ExpHeadNames localCells f) {g1 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g1) :
    (∀ q ∈ (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f,
      q ∈ localCells ∨ ∃ e < 4, q = rowCell (k22View ctx.storage ctx.cta ctx.tid expShAlloc [256, 4]) tx e) ∧
    (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f ∪
      Expr.evalReads g1 expertGuard ⊆ k22Extra L rank := by
  obtain ⟨hw, hr, hend⟩ := genK22C_expHead_fp cfg clearCfg ctx hag htx hctx hk f hs0
  refine ⟨hw, Set.union_subset (hr.trans (local_mem_k22Extra L rank)) ?_⟩
  exact (valReads_sub (hend g1 h1) expertGuard (by decide +kernel)).trans (local_mem_k22Extra L rank)

/-- UNSIGNED helper (round 28). **`LocalStep` at the expert start segment, head bound discharged**:
`genK22C_expSeg_localStep` with `hW0`/`hR0` from `genK22C_expHead_hW0R0` on the counts view of the
lowering's `DL:88`, under the start-frame premise `hs0` on the two range scalars. -/
theorem genK22C_expSeg_localStep_head (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {p : Cursor} (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = []) (hpend : p.pending = none)
    (hsm : bx < L.smBegin) (hb : bx < L.numSMs) (htx : tx < L.threads) (htx256 : tx < 256)
    {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hocc : ∀ seen, OccSim (k22φ L) (k22Extra L rank) (k22ExpCleared L rank)
      (Layout.layoutCta rank bx) 0 0 seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
        ((stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).reads g1)
        ((stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes g1))
      (k22HandExpBlock L rank cfg bx tx (simAgent (.thread (Layout.layoutCta rank bx) (tx / 32) tx))))
    {g0 : Nat} (hag : a.worker.agent = .thread a.worker.cta g0 tx) (hctx : a.worker.allocs = k22Allocs)
    (hk : K22Consts a.worker.consts) (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hstE : a.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hs0 : RegionsIn k22ExpHeadNames localCells (p.frame s.mem))
    (hcur : ∃ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 ∧
      CurSim L bx tx p.todo (Layout.layoutCta rank bx) 0 0
        (some (.waiting ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ []
          k1))
        (some (.waiting ⟨Layout.layoutThread rank bx tx,
          .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
          (fun _ => .expBarWait))))
    (hpin0 : ∀ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok p) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 →
      ∀ vs p', k1 vs = .ok p' → K22MidPin cfg clearCfg p')
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0)
    (hstep : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have hbase : (k22View a.worker.storage a.worker.cta a.worker.tid expShAlloc [256, 4]).base =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩ := by
    simp [k22View, expShAlloc, Allocation.addr, AllocForm.space, hcta, hstE]
  obtain ⟨hW0, hR0⟩ := genK22C_expHead_hW0R0 cfg clearCfg L rank a.worker hag htx256 hctx hk _ hs0 h1
  exact genK22C_expSeg_localStep env σ threads cfg clearCfg h he hr L rank initH hR hth hagt hpc hhand
    htodo hsig hpend hsm hb htx htx256 h1 hg1 h2 hocc hbase hW0 hR0 hcur hpin0 hseen hstep

/-! ### Round 29 (§45): the start-cursor steps joined, and the start-frame premises `hs0`

`genK22C_expSeg_localStep_head` (§44) and `genK22C_head_localStep_start` (§42) take the proved
`OccSim`, `CurSim` and next-step facts as premises (`hocc`, `hcur`, `hnext`) and the head run's
end frames as premises (`h1`, `hg1`, `h2`, `hg2`). Here both steps are stated at the launch's start
cursor `Cursor.start f0 (k22LowBody cfg clearCfg tx) []`, `f0 = a.toExecFrame σ0 none`, with these
premises discharged: the head run is deterministic (`Except.ok` of one `Fx.run`), so the end frame
`g1` of `genK22_expertSeg_occSim` is the end frame of `genK22C_expertBarrier_curSim_frame`.

**The start-frame premises `hs0` (coordinator decision, tier A).** The frame of `toExecFrame` binds
the grid binders to integers and every other name to its `ScaleArgs.tensors` entry
(`k22_regionsIn_start`, an equivalence). So `hs0` is not a consequence of the frame's construction:
it holds exactly when the launch's tensor bindings of the six head names lie in the bound. It is
kept as the named launch premise `K22HeadNamesFree a` (no tensor argument is named by one of the
six head names), which implies both `hs0` premises. #2955's `isLoweringName` does not apply: the
six names are source locals of `DL:88–119` without `#`, and #2955 restricts grid binders, not
tensors. -/

/-- A launch thread's worker has its allocations scoped. -/
theorem k22Worker_allocsScoped (a : ScaleArgs) : AllocsScoped a.worker :=
  thread_allocsScoped _ _ _

/-- A launch thread's worker has a thread index. -/
theorem k22Worker_tid (a : ScaleArgs) : a.worker.tid.isSome = Bool.true := rfl

/-- **The region invariant at the start cursor is a premise on the tensors** (round 29). In the
frame of `ScaleArgs.toExecFrame` the grid binders are bound to integers, so a region bound to a
name of `Ns` is a tensor argument's region. -/
theorem k22_regionsIn_start {a : ScaleArgs} {σ0 : DistState} {f0 : Expr.Frame}
    (hf0 : a.toExecFrame σ0 none = .ok f0) (Ns : List Name) (W : Set Addr) (code : List Statement)
    (σ : DistState) :
    RegionsIn Ns W ((Cursor.start f0 code []).frame σ) ↔
      ∀ n ∈ Ns, ∀ r : Expr.Region, (n, Expr.Scalar.region r) ∈ a.tensors → regionSet r ⊆ W := by
  have hv : a.valid = Bool.true := (ScaleArgs.valid_iff a).2 (ScaleArgs.toExecFrame_spec hf0).1
  have hnB : (a.numRanks == σ0.numRanks) = Bool.true :=
    beq_iff_eq.2 (ScaleArgs.toExecFrame_spec hf0).2.1
  unfold ScaleArgs.toExecFrame at hf0
  simp only [hv, bne, hnB, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hf0
  subst hf0
  have hc : ∀ n r, (n, Expr.Scalar.region r) ∉
      a.binders.zip (a.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i)) := by
    intro n r hm
    obtain ⟨i, -, hi⟩ := List.mem_map.1 (List.of_mem_zip hm).2
    cases hi
  constructor
  · intro H n hn r hr
    exact H n hn r (List.mem_append_right _ hr)
  · intro H n hn r hr
    rcases List.mem_append.1 hr with hr | hr
    · exact absurd hr (hc n r)
    · exact H n hn r hr

/-- UNSIGNED named launch premise (round 29). **`K22HeadNamesFree`**: no tensor argument of the
launch thread is named by one of the six names the head `DL:78–120` binds (`k22HeadFpNames`).
The pinned K22 arguments satisfy it (their tensors are the kernel's parameters); an argument list
that passes a tensor under one of these names does not, and then `hs0` holds only if that tensor's
region lies in the bound (`k22_regionsIn_start`). -/
def K22HeadNamesFree (a : ScaleArgs) : Prop :=
  ∀ n ∈ k22HeadFpNames, n ∉ a.tensors.map Prod.fst

/-- `K22HeadNamesFree` gives the region invariant of any subset of the head names at the start
cursor, for every bound. -/
theorem k22_regionsIn_start_free {a : ScaleArgs} {σ0 : DistState} {f0 : Expr.Frame}
    (hf0 : a.toExecFrame σ0 none = .ok f0) (hfree : K22HeadNamesFree a) {Ns : List Name}
    (hNs : ∀ n ∈ Ns, n ∈ k22HeadFpNames) (W : Set Addr) (code : List Statement) (σ : DistState) :
    RegionsIn Ns W ((Cursor.start f0 code []).frame σ) :=
  (k22_regionsIn_start hf0 Ns W code σ).2 fun n hn _ hr =>
    absurd (List.mem_map.2 ⟨_, hr, rfl⟩) (hfree n (hNs n hn))

/-- **The rank head run** (round 29): on a rank CTA the head `DL:78–93` runs to `g1` with the
`DL:95` guard false, and `DL:110–116` run from `g1` to `g2` with the `DL:118` guard true. The
first part of `genK22C_clearBarrier_curSim_head`'s proof, with its end frames exported. -/
theorem genK22C_rankHead_run (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (bx tx g : Nat)
    (ctx : Worker) (htx : tx < 256) (hctx : ctx.allocs = k22Allocs) (hk : K22Consts ctx.consts)
    (hag : ctx.agent = .thread ctx.cta g tx) (htid : ctx.tid.isSome = Bool.true)
    (hst : ctx.storage `expert_begin_idx ≠ ctx.storage `expert_end_idx)
    (hst2 : ctx.storage `rank_begin_idx ≠ ctx.storage `rank_end_idx)
    (f : Expr.Frame) (hf : K22StartFrame f) {ne nr : Int}
    (hbx : f.names.lookup `bx = some (.integer bx))
    (heps : f.names.lookup `experts_per_sm = some (.integer 4))
    (hne : f.names.lookup `num_experts = some (.integer ne))
    (hrps : f.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : f.names.lookup `num_ranks = some (.integer nr))
    (hb : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne + 4 < 2^31)
    (hnrr : -2^31 ≤ nr ∧ nr < 2^31) (hrb : ((bx : Int) - (ne + 3) / 4) * 8 + 8 < 2^31)
    (hrank : 0 ≤ ((bx : Int) - (ne + 3) / 4) * 8 ∧ ((bx : Int) - (ne + 3) / 4) * 8 < nr) :
    ∃ g1, (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run f = .ok g1 ∧
      Expr.eval g1 expertGuard = .ok (.boolean Bool.false) ∧
      ∃ g2, (stmtsFx ctx (((genBodyC cfg clearCfg).drop 9).take 6)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2 ∧
      Expr.eval g2 rankGuard = .ok (.boolean Bool.true) := by
  obtain ⟨g1, h1, hb1, he1, -, -, hl1, -⟩ := genK22_lowHead8_ok cfg clearCfg htx ctx hctx hk hag htid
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
  obtain ⟨g2, h2, hrb2, hre2, -⟩ := genK22_rankHead6_ok ctx
    (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) hctx htid hst2 g1 hbx1 heps1
    hne1 hrps1 hnr1 hner hnrr ⟨by omega, hrb⟩
  refine ⟨g1, h1, hg1, g2, by rw [k22RankHead_eq]; exact h2, ?_⟩
  rw [eval_rankGuard hrb2 hre2]
  have : (decide (((bx : Int) - (ne + 3) / 4) * 8 ≥ 0) &&
      decide (((bx : Int) - (ne + 3) / 4) * 8 < min (((bx : Int) - (ne + 3) / 4) * 8 + 8) nr)) =
      Bool.true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq, lt_min_iff]; omega
  rw [this]

/-- UNSIGNED helper (round 29). **`LocalStep` at the rank head, at the launch's start cursor, with
no step premise.** `genK22C_head_localStep_start` at `p = Cursor.start f0 (k22LowBody cfg clearCfg
tx) []`, `f0 = a.toExecFrame σ0 none`: `hnext` from `genK22C_clearBarrier_curSim_frame`, the head
run `h1`, `hg1`, `h2`, `hg2` from `genK22C_rankHead_run`, and `hs0` from the launch premise
`K22HeadNamesFree a`. The storage premises `hstE`, `hstR` stay: they hold for the launch worker's
default storage map `Name.toString`, but the kernel does not reduce its escape check. What remains are premises on the launch arguments
(`K22FrameCaptures`, `K22Consts`, `K22HeadNamesFree`, the frame names and ranges of
`genK22C_clearBarrier_curSim_frame`) and on the configuration (`hR`, `hpc`, `hhand`, `hseen`). -/
theorem genK22C_head_localStep_launch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {σ0 : DistState} {f0 : Expr.Frame}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
      some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0)
    (hf0 : a.toExecFrame σ0 none = .ok f0) (hbs : a.binders = [`bx])
    (hfc : K22FrameCaptures a) (hk : K22Consts a.consts) (hfree : K22HeadNamesFree a)
    (hctx : a.worker.allocs = k22Allocs) (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hstE : a.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hstR : a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread")
    (htx : tx < 256) (hsm : L.smBegin ≤ bx) (hb : bx < L.numSMs)
    (hf : K22StartFrame ((Cursor.start f0 (k22LowBody cfg clearCfg tx) []).frame s.mem))
    (hph : f0.names.lookup SyncCut.phaseName = none)
    {ne nr : Int} (hbx : f0.names.lookup `bx = some (.integer bx))
    (hne : a.consts.lookup `num_experts = some (.integer ne))
    (hnr : a.consts.lookup `num_ranks = some (.integer nr))
    (hb31 : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne + 4 < 2^31)
    (hnrr : -2^31 ≤ nr ∧ nr < 2^31) (hrb : ((bx : Int) - (ne + 3) / 4) * 8 + 8 < 2^31)
    (hrank : 0 ≤ ((bx : Int) - (ne + 3) / 4) * 8 ∧ ((bx : Int) - (ne + 3) / 4) * 8 < nr)
    (hst : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, hagt, hcta]
  obtain ⟨heps, hrps, hne', hnr', -⟩ := k22Frame_of_captures hf0 hbs hfc hk
  obtain ⟨g1, h1, hg1, g2, h2, hg2⟩ := genK22C_rankHead_run cfg clearCfg bx tx (tx / 32) a.worker htx
    hctx hk hag (k22Worker_tid a) (k22Worker_storage_ne a)
    (by show (`rank_begin_idx : Name).toString ≠ (`rank_end_idx : Name).toString
        exact DSL.atomicName_toString_ne)
    _ hf hbx heps (hne'.trans hne) hrps (hnr'.trans hnr) hb31 hner hnrr hrb hrank
  obtain ⟨k1, hk1, -⟩ := genK22C_clearBarrier_curSim_frame cfg clearCfg h he hr L bx tx (tx / 32) a
    a.signalRegion σ0 s.mem hf0 hbs hfc hk hag htx hctx (k22Worker_tid a) hf hph hbx hne hnr hb31 hner
    hnrr hrb hrank [] 0
  exact genK22C_head_localStep_start env σ threads cfg clearCfg h he hr L rank initH hR hth hagt hpc
    hhand rfl rfl rfl hseen ⟨k1, by rw [← hcta]; exact hk1⟩ hctx hk hcta
    hstE hstR hsm hb
    (k22_regionsIn_start_free hf0 hfree (fun _ hn => hn) _ _ _) h1 hg1 h2 hg2 hst

/-- UNSIGNED helper (round 29). **`LocalStep` at the expert start segment, at the launch's start
cursor, with no step premise.** `genK22C_expSeg_localStep_head` at `p = Cursor.start f0
(k22LowBody cfg clearCfg tx) []`: `h1`, `h2` and `hcur` from `genK22C_expertBarrier_curSim_frame`,
`hg1` from the head's values (`genK22_lowHead8_ok`), and `hocc` from `genK22_expertSeg_occSim`,
whose head end frame is `h1`'s by determinism of `Fx.run`. `hs0` comes from `K22HeadNamesFree a`;
the storage premise `hstE` stays, as in the rank step. -/
theorem genK22C_expSeg_localStep_launch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {σ0 : DistState} {f0 : Expr.Frame}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) =
      some (.ready (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) []))))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (k22StartPC L bx tx)))
    (hf0 : a.toExecFrame σ0 none = .ok f0) (hbs : a.binders = [`bx])
    (hfc : K22FrameCaptures a) (hk : K22Consts a.consts) (hfree : K22HeadNamesFree a)
    (hctx : a.worker.allocs = k22Allocs) (hcta : a.worker.cta = Layout.layoutCta rank bx)
    (hstE : a.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hsm : bx < L.smBegin) (hb : bx < L.numSMs) (h256 : L.threads = 256) (htx : tx < L.threads)
    (hf : K22StartFrame ((Cursor.start f0 (k22LowBody cfg clearCfg tx) []).frame s.mem))
    (hph : f0.names.lookup SyncCut.phaseName = none)
    {ne : Int} (hbx : f0.names.lookup `bx = some (.integer bx))
    (hne : a.consts.lookup `num_experts = some (.integer ne))
    (hnt : f0.names.lookup `num_tokens = some (.integer L.numTokens))
    (hfi : f0.fixed.contains `i = Bool.false) (hfj : f0.fixed.contains `j = Bool.false)
    (htopk : K22TopkInput L rank ((Cursor.start f0 (k22LowBody cfg clearCfg tx) []).frame s.mem))
    (hB : K22ExpertCountBound L) (hEPS : L.expertsPerSM = 4) (hNE : (L.numExperts : Int) = ne)
    (hb31 : (bx : Int) * 4 + 4 < 2^31) (hner : -2^31 ≤ ne ∧ ne < 2^31) (hexp : (bx : Int) * 4 < ne)
    (hpin0 : ∀ k1, (Nested.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
          (.ok (Cursor.start f0 (k22LowBody cfg clearCfg tx) [])) s.mem =
        .emitGroup ⟨a.worker.agent, SyncCut.half (Layout.layoutCta rank bx) 256 0, .noValue⟩ [] k1 →
      ∀ vs p', k1 vs = .ok p' → K22MidPin cfg clearCfg p')
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0)
    (hstep : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have htx256 : tx < 256 := h256 ▸ htx
  have hag : a.worker.agent = .thread a.worker.cta (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, hagt, hcta]
  have hag' : a.worker.agent = .thread (Layout.layoutCta rank bx) (tx / 32) tx := by
    rw [ScaleArgs.worker_agent, hagt]
  obtain ⟨heps, -, hne', -, hth'⟩ := k22Frame_of_captures hf0 hbs hfc hk
  obtain ⟨g1, h1, g2, h2, hcur⟩ := genK22C_expertBarrier_curSim_frame cfg clearCfg h he hr L rank bx
    tx (tx / 32) a a.signalRegion σ0 s.mem hf0 hbs hfc hk hcta hag' htx256 hctx (k22Worker_tid a) hf
    hph hbx hne hnt hfi hfj htopk h256 hB hb31 hner hexp (k22LowBody cfg clearCfg tx)
  obtain ⟨k1, hk1, hcs, -⟩ := hcur
  obtain ⟨g1', h1', hb1, he1, -⟩ := genK22_lowHead8_ok cfg clearCfg htx256 a.worker hctx
    (by rw [k22Worker_consts]; exact hk) hag (k22Worker_tid a) (k22Worker_storage_ne a) _ hf hbx heps
    (hne'.trans hne) ⟨by omega, hb31⟩ hner
  cases h1.symm.trans h1'
  have hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true) := by
    rw [eval_expertGuard hb1 he1, decide_eq_true (lt_min (by omega) hexp)]
  have hocc : ∀ seen, OccSim (k22φ L) (k22Extra L rank) (k22ExpCleared L rank)
      (Layout.layoutCta rank bx) 0 0 seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
        ((stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).reads g1)
        ((stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes g1))
      (k22HandExpBlock L rank cfg bx tx
        (simAgent (.thread (Layout.layoutCta rank bx) (tx / 32) tx))) := by
    intro seen
    obtain ⟨g1'', h1'', ho⟩ := genK22_expertSeg_occSim cfg clearCfg L rank bx tx (tx / 32) a.worker
      htx256 hctx (by rw [k22Worker_consts]; exact hk) hag (k22Worker_tid a)
      (k22Worker_allocsScoped a) hcta hstE (k22Worker_storage_ne a)
      (k22Worker_storage_exp a).1 (k22Worker_storage_exp a).2 _ hf hbx heps (hne'.trans hne) hth' hnt
      hfi hfj htopk h256 hB hEPS hNE hsm hb31 hner (tx / 32) 0 0 seen
    cases h1.symm.trans h1''
    exact ho
  exact genK22C_expSeg_localStep_head env σ threads cfg clearCfg h he hr L rank initH hR hth hagt hpc
    hhand rfl rfl rfl hsm hb htx htx256 h1 hg1 h2 hocc hag hctx hk hcta hstE
    (k22_regionsIn_start_free hf0 hfree (by simp [k22ExpHeadNames, k22HeadFpNames]) _ _ _) ⟨k1, hk1, hcs⟩ hpin0 hseen hstep

/-! ### Round 29 (§46): the generated footprint of the expert reduction `DL:103–108`, region form

After the DL-85 expert barrier the expert arm `DL:95` continues with `(armOf (dl95C cfg
clearCfg)).drop 2`: the lowered reader branch `expert_begin_idx[0] + tx < expert_end_idx[0]`
(`DL:103`) over the allocation and zero of `sum` (`DL:104–105`), the loop `T.serial(threads)` of
`sum[0] += tokens_per_expert_per_thread[i, tx]` (`DL:106–107`) and the store
`num_tokens_per_expert[expert_begin_idx[0] + tx] = sum[0]` (`DL:108`). Its generated footprint is
proved here in the region form of §16 (`genK22C_rankSeg_bounded`): the bound rules `segOk` and
`stmtReadsOk` on the lowering's records cover it (kernel `decide`), so from a frame whose regions
bound to the five names `expRedNames` lie in `X` (with `localCells ⊆ X`) it writes and reads only
inside `X` (`genK22C_expRed_bounded`). On expert CTA `bx` of `rank`, `k22ExpRedW` is thread-local
cells, the CTA's counts buffer and the rank's `num_tokens_per_expert`; `K22ExpRedFrame` is the
frame premise that places the five names there (`k22ExpRedFrame_regionsIn`).

The reads are also proved cell-exact (`genK22C_expRed_reads`): besides thread-local cells, only
the column-`tx` cells `[i, tx]`, `i < 256`, of the counts view, and only under the guard. On the
offset-0 view of expert CTA `bx` these are the `k22φ` images of the hand `expRedLoad` cells
`shExpertAddr rank bx i tx` with `tx < L.expertCount bx` (`genK22C_expRed_reads_hand`), which
settles the source-shape remark of §39 (b) for the generated body. The writes are thread-local or
in the `num_tokens_per_expert` region, and empty under a false guard (`genK22C_expRed_writes`).
Round 30 proves the write cell-exact at `expert_begin_idx + tx` (§50) and the reduction's premises
at the frame after the expert barrier (§51). -/

/-- UNSIGNED. The names the reduction `DL:103–108` reads or writes through an index. -/
def expRedNames : List Name :=
  [`expert_begin_idx, `expert_end_idx, `sum, `tokens_per_expert_per_thread, `num_tokens_per_expert]

/-- UNSIGNED. The region form of the reduction's footprint on expert CTA `bx` of `rank`. -/
def k22ExpRedW (rank : Rank) (bx : Nat) : Set Addr :=
  localCells ∪
    {p | p.space = .shared (Layout.layoutCta rank bx) ∧ p.region = "tokens_per_expert_per_thread"} ∪
    {p | p.space = .global rank ∧ p.region = "num_tokens_per_expert"}

theorem local_sub_k22ExpRedW (rank : Rank) (bx : Nat) : localCells ⊆ k22ExpRedW rank bx :=
  fun _ h => .inl (.inl h)

/-- The reduction `DL:103–108` is covered by the write and read bound rules on the lowering's
records, in every configuration (kernel `decide`). -/
theorem genK22C_expRed_ok (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    segOkL k22Allocs expRedNames ((armOf (dl95C cfg clearCfg)).drop 2) = Bool.true ∧
      stmtsReadsOk expRedNames ((armOf (dl95C cfg clearCfg)).drop 2) = Bool.true := by
  obtain ⟨e, r⟩ := cfg
  unfold dl95C genBodyC
  split <;> cases e <;> cases r <;> exact ⟨by decide +kernel, by decide +kernel⟩

/-- UNSIGNED helper (round 29). **The reduction's footprint, region form.** From a frame whose
regions bound to `expRedNames` lie in `X` (`localCells ⊆ X`), the reduction `DL:103–108` writes
and reads only inside `X` and keeps the invariant. -/
theorem genK22C_expRed_bounded (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) {X : Set Addr} (hX : localCells ⊆ X) :
    Fx.Bounded (RegionsIn expRedNames X) X X
      (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) :=
  stmtsFx_boundedR hX ctx k22Plan _ (by rw [hctx]; exact (genK22C_expRed_ok cfg clearCfg).1)
    (genK22C_expRed_ok cfg clearCfg).2

/-- UNSIGNED frame premise (round 29). Every region bound to a name of `expRedNames` is
thread-local, the counts buffer of CTA `bx`, or the rank's `num_tokens_per_expert`. -/
def K22ExpRedFrame (rank : Rank) (bx : Nat) (f : Expr.Frame) : Prop :=
  ∀ n ∈ expRedNames, ∀ r : Expr.Region, (n, Expr.Scalar.region r) ∈ f.names →
    (∃ c t, r.base.space = .local c t) ∨
    (r.base.space = .shared (Layout.layoutCta rank bx) ∧
      r.base.region = "tokens_per_expert_per_thread") ∨
    (r.base.space = .global rank ∧ r.base.region = "num_tokens_per_expert")

theorem k22ExpRedFrame_regionsIn {rank : Rank} {bx : Nat} {f : Expr.Frame}
    (h : K22ExpRedFrame rank bx f) : RegionsIn expRedNames (k22ExpRedW rank bx) f := by
  intro n hn r hm p ⟨hs, hreg⟩
  rcases h n hn r hm with ⟨c, t, hl⟩ | ⟨hl, hg⟩ | ⟨hl, hg⟩
  · exact .inl (.inl ⟨c, t, hs.trans hl⟩)
  · exact .inl (.inr ⟨hs.trans hl, hreg.trans hg⟩)
  · exact .inr ⟨hs.trans hl, hreg.trans hg⟩

/-- UNSIGNED helper (round 29). **The reduction's footprint on an expert CTA**: from a frame with
`K22ExpRedFrame rank bx`, the reduction `DL:103–108` writes and reads only thread-local cells, the
CTA's counts buffer and the rank's `num_tokens_per_expert`. -/
theorem genK22C_expRed_fp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) (rank : Rank) (bx : Nat) {f : Expr.Frame}
    (hf : K22ExpRedFrame rank bx f) :
    (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f ⊆
        k22ExpRedW rank bx ∧
      (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f ⊆
        k22ExpRedW rank bx := by
  obtain ⟨hw, hr, -⟩ := genK22C_expRed_bounded cfg clearCfg ctx hctx (local_sub_k22ExpRedW rank bx) f
    (k22ExpRedFrame_regionsIn hf)
  exact ⟨hw, hr⟩

/-- `DL:104`, the allocation of `sum`. -/
def redAlloc : Statement := .assign (.variable `sum) (.call `T.alloc_var [.pos (.string "int32")])
/-- `DL:105`, `sum[0] = 0`. -/
def redInit : Statement := .assign (.index `sum [.atIndex (.integer 0)]) (.integer 0)
/-- `DL:107`, `sum[0] += tokens_per_expert_per_thread[i, tx]`. -/
def redAdd : Statement :=
  .update (.index `sum [.atIndex (.integer 0)]) .add
    (.index `tokens_per_expert_per_thread [.atIndex (.ident `i), .atIndex (.ident `tx)])
/-- `DL:106`, the loop `T.serial(threads)`. -/
def redLoop : Statement := .loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]
/-- `DL:108`, `num_tokens_per_expert[expert_begin_idx[0] + tx] = sum[0]`. -/
def redStore : Statement :=
  .assign (.index `num_tokens_per_expert [.atIndex (.binary .add (sc `expert_begin_idx) (.ident `tx))])
    (sc `sum)
/-- The lowered reader guard `DL:103`. -/
def redGuard : Value := .binary .lt (.binary .add (sc `expert_begin_idx) (.ident `tx)) (sc `expert_end_idx)

/-- The expert arm after the barrier is the reduction branch `DL:103–108`. -/
theorem dl95C_drop2 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) :
    (armOf (dl95C cfg clearCfg)).drop 2 = [.branch redGuard [redAlloc, redInit, redLoop, redStore] []] := by
  obtain ⟨e, r⟩ := cfg
  simp only at he
  subst he
  unfold dl95C genBodyC
  split <;> cases r <;> rfl

/-- A list's reads from the head statement's reads and, after it succeeds, the tail's. -/
theorem stmtsFx_cons_reads_sub {c : Worker} {lib : Ops.Library} {s : Statement} {ss : List Statement}
    {f : Expr.Frame} {X : Set Addr} (h1 : (stmtFx c s lib).reads f ⊆ X)
    (h2 : ∀ g, (stmtFx c s lib).run f = .ok g → (stmtsFx c ss lib).reads g ⊆ X) :
    (stmtsFx c (s :: ss) lib).reads f ⊆ X := by
  cases h : (stmtFx c s lib).run f with
  | error e => simp only [stmtsFx, Fx.seq, h, Set.union_empty]; exact h1
  | ok g => simp only [stmtsFx, Fx.seq, h]; exact Set.union_subset h1 (h2 g h)

theorem planReads_redLoop (f : Expr.Frame) :
    planReads f ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩ = ∅ := by
  ext p; simp [planReads, loopValues, Expr.evalReads]

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 29). **The reduction's reads, cell-exact** (`DL:103–108`). From a frame
binding `tx`, `threads = 256`, the counts view `rsh` (`[256, 4]`) and the two range scalars to
thread-local regions with values `bv`, `ev` (`ev ≤ bv + 4`, `i` free): the reduction reads only
thread-local cells and, when its guard `bv + tx < ev` holds, the column-`tx` cells `[i, tx]`,
`i < 256`, of the counts view. These are the hand `expRedLoad` cells of thread `tx`
(`tx < L.expertCount bx` when `bv = 4·bx`, `ev = min (4·bx + 4) num_experts`). -/
theorem genK22C_expRed_reads (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame} {tx : Nat} {bv ev : Int}
    {rsh rb re : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_expert_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 4])
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb)) (hrb : regionSet rb ⊆ localCells)
    (hle : f.names.lookup `expert_end_idx = some (.region re)) (hre : regionSet re ⊆ localCells)
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hrange : ev ≤ bv + 4) :
    (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f ⊆
      localCells ∪ {p | ∃ i : Nat, i < 256 ∧ bv + tx < ev ∧ p = rowCell rsh i tx} := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → regionSet r ⊆ localCells → p ∈ Expr.indexCell g n cs →
        p ∈ localCells := fun hl hr hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hr hp'
  rw [dl95C_drop2 cfg clearCfg he, (stmtsFx_single_fp ctx lib _ f).2]
  have hgv : Expr.eval f redGuard = .ok (.boolean (decide (bv + tx < ev))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  rw [(stmtFx_branch_fp ctx lib hgv).2]
  refine Set.union_subset ?_ ?_
  · intro p hp
    simp only [redGuard, sc, Expr.evalReads, Expr.indexReads, Set.union_empty, Set.empty_union] at hp
    rcases hp with hp | hp
    · exact .inl (hloc hlb hrb hp)
    · exact .inl (hloc hle hre hp)
  by_cases hG : bv + tx < ev
  swap
  · rw [decide_eq_false hG, if_neg Bool.false_ne_true]
    simp [stmtsFx, Fx.ok]
  rw [decide_eq_true hG, if_pos rfl]
  have htx4 : tx < 4 := by omega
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
    have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩ =
        .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
      unfold loopPlan
      rw [serialPlan_unit _ _ _ _ _ _ _ hif h0 hTb h1 [redAdd]]
      have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
          List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
      simp [key]
    obtain ⟨-, hr⟩ := stmtFx_loop_fp ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
      (it := `T.serial) (code := [redAdd]) rfl hplan
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]) lib).reads f2 ⊆ _
    rw [hr, planReads_redLoop, Set.empty_union]
    refine (Fx.iter_fp (fun b => Fx.scope b (stmtsFx ctx [redAdd] lib))
      (fun g => ∃ σ', g = expFrame f2 σ' [])
      (fun b => ∃ k : Nat, k < 256 ∧ b = [(`i, Expr.Scalar.integer ((0 : Int) + k))]) Set.univ _
      (fun x hx g hg => ?_)
      ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))])
      (fun b hb => by
        obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hb
        exact ⟨k, List.mem_range.1 hk, rfl⟩) f2 ⟨f2.memory, rfl⟩).2
    obtain ⟨k, hk, rfl⟩ := hx
    obtain ⟨σ', rfl⟩ := hg
    obtain ⟨-, hr'⟩ := scope_expFrame_fp (stmtsFx ctx [redAdd] lib) f2 σ'
      [(`i, Expr.Scalar.integer ((0 : Int) + k))] []
    refine ⟨fun _ _ => trivial, ?_, fun g hg => ?_⟩
    · rw [hr', (stmtsFx_single_fp ctx lib _ _).2]
      intro p hp
      simp only [redAdd, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads,
        Set.union_empty, Set.empty_union] at hp
      set F := expFrame f2 σ' ([(`i, Expr.Scalar.integer ((0 : Int) + k))] ++ [])
      have hFn : ∀ n, (n == `i) = Bool.false → F.names.lookup n = f2.names.lookup n := fun n h => by
        show ((`i, _) :: f2.names).lookup n = _
        rw [lookup_cons_ne h]
      rcases hp with hp | hp
      · have hshF : F.names.lookup `tokens_per_expert_per_thread = some (.region rsh) := by
          rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
        have hiF : Expr.eval F (.ident `i) = .ok (.integer (k : Nat)) := by
          apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
        have htxF : Expr.eval F (.ident `tx) = .ok (.integer tx) := by
          apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
        rw [indexCell_two F _ _ _ rsh 256 4 k tx hshF hshax hiF htxF hk htx4,
          Set.mem_singleton_iff] at hp
        exact .inr ⟨k, hk, hG, hp⟩
      · exact .inl (hloc (by rw [hFn _ (by decide)]; exact hs2) (k22Var_local ctx _) hp)
    · rw [scope_expFrame] at hg
      obtain ⟨after, -, hg⟩ := Expr.bind_ok hg
      cases hg
      exact ⟨after.memory, rfl⟩
  have hn3 : f3.names = f2.names := stmtFx_loop_names ctx lib h3
  rw [(stmtsFx_single_fp ctx lib _ _).2]
  intro p hp
  simp only [redStore, sc, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads,
    Set.union_empty, Set.empty_union] at hp
  rcases hp with hp | hp
  · exact .inl (hloc (by rw [hn3]; exact hs2) (k22Var_local ctx _) hp)
  · exact .inl (hloc (by rw [hn3, hl2 _ (by decide)]; exact hlb) hrb hp)

/-- UNSIGNED helper (round 29). **The reduction reads the hand `expRedLoad` cells.** On the
offset-0 counts view of expert CTA `bx`, with the head's values `bv = 4·bx` and
`ev = min (4·bx + 4) num_experts`: besides thread-local cells, the reduction `DL:103–108` reads
only the `k22φ` images of the hand loads `shExpertAddr rank bx i tx`, `i < L.threads`, and only
when `tx < L.expertCount bx`, the hand thread's condition for its `expRedLoad` steps. -/
theorem genK22C_expRed_reads_hand (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (L : LayoutParams) (rank : Rank) {bx : Nat}
    {f : Expr.Frame} {tx : Nat} {ne : Int} {rsh rb re : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_expert_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 4])
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb)) (hrb : regionSet rb ⊆ localCells)
    (hle : f.names.lookup `expert_end_idx = some (.region re)) (hre : regionSet re ⊆ localCells)
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer (bx * 4)))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)))
    (hbt : (bx : Int) * 4 + tx < 2^31) (h256 : L.threads = 256) (hEPS : L.expertsPerSM = 4)
    (hNE : (L.numExperts : Int) = ne) :
    (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f ⊆
      localCells ∪ {p | ∃ i : Nat, i < L.threads ∧ tx < L.expertCount bx ∧
        p = k22φ L (Layout.shExpertAddr rank bx i tx)} := by
  have hR := genK22C_expRed_reads cfg clearCfg he ctx hctx htid hltx hth hfi hsh hshax hlb hrb hle
    hre hvb hve ⟨by omega, hbt⟩ (min_le_left _ _)
  have hcnt : L.expertCount bx = min (bx * 4 + 4) L.numExperts - bx * 4 := by
    simp [Layout.LayoutParams.expertCount, Layout.LayoutParams.expertEnd,
      Layout.LayoutParams.expertBegin, hEPS]
  refine hR.trans ?_
  rintro p (hp | ⟨i, hi, hG, rfl⟩)
  · exact .inl hp
  · refine .inr ⟨i, h256 ▸ hi, ?_, rowCell_shExp hbase L i tx⟩
    rw [lt_min_iff] at hG
    rw [hcnt]
    have : bx * 4 + tx < L.numExperts := by omega
    have : bx * 4 + tx < min (bx * 4 + 4) L.numExperts := lt_min (by omega) this
    omega

/-- A list's writes from the head statement's writes and, after it succeeds, the tail's. -/
theorem stmtsFx_cons_writes_sub {c : Worker} {lib : Ops.Library} {s : Statement} {ss : List Statement}
    {f : Expr.Frame} {X : Set Addr} (h1 : (stmtFx c s lib).writes f ⊆ X)
    (h2 : ∀ g, (stmtFx c s lib).run f = .ok g → (stmtsFx c ss lib).writes g ⊆ X) :
    (stmtsFx c (s :: ss) lib).writes f ⊆ X := by
  cases h : (stmtFx c s lib).run f with
  | error e => simp only [stmtsFx, Fx.seq, h, Set.union_empty]; exact h1
  | ok g => simp only [stmtsFx, Fx.seq, h]; exact Set.union_subset h1 (h2 g h)

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 29). **The reduction's writes** (`DL:103–108`): from a frame binding
`num_tokens_per_expert` to `rout`, the reduction writes only thread-local cells and cells of
`rout`, and nothing when its guard is false. In particular it writes no shared cell. The cell-exact
form for `DL:108` (the cell `expert_begin_idx + tx`) is `genK22C_expRed_writes_cell` (§50). -/
theorem genK22C_expRed_writes (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame} {tx : Nat} {bv ev : Int}
    {rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hout : f.names.lookup `num_tokens_per_expert = some (.region rout))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) :
    (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f ⊆
      {p | bv + tx < ev ∧ (p ∈ localCells ∨ p ∈ regionSet rout)} := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hloc : ∀ {g : Expr.Frame} {n : Name} {r : Expr.Region} {cs : List Index} {p : Addr},
      g.names.lookup n = some (.region r) → p ∈ Expr.indexCell g n cs → p ∈ regionSet r :=
    fun hl hp => by
    obtain ⟨r', hl', hp'⟩ := indexCell_region hp
    rw [hl] at hl'
    cases hl'
    exact hp'
  rw [dl95C_drop2 cfg clearCfg he, (stmtsFx_single_fp ctx lib _ f).1]
  have hgv : Expr.eval f redGuard = .ok (.boolean (decide (bv + tx < ev))) :=
    eval_lt_int (eval_add_int hvb (eval_ident hltx) hbt) hve
  rw [(stmtFx_branch_fp ctx lib hgv).1]
  by_cases hG : bv + tx < ev
  swap
  · rw [decide_eq_false hG, if_neg Bool.false_ne_true]
    simp [stmtsFx, Fx.ok]
  rw [decide_eq_true hG, if_pos rfl]
  have hfs : ctx.allocs.find? (·.name == `sum) = some ⟨`sum, .var (.string "int32") none⟩ := by
    rw [hctx]; rfl
  obtain ⟨f1, e1, hn1, -, -⟩ := stmtFx_var_ok ctx lib htid `sum hfs f
  have hfx1 := stmtFx_var_fixed ctx lib htid `sum hfs e1
  have hL : ∀ {p}, p ∈ localCells → p ∈ {p | bv + tx < ev ∧ (p ∈ localCells ∨ p ∈ regionSet rout)} :=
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
    exact hL (k22Var_local ctx _ (hloc hs1 hp))
  have h2' : Expr.step f1 redInit = .ok f2 := by simpa only [redInit, stmtFx, stepFx] using h2
  have hn2 : f2.names = f1.names := step_store_names h2'
  have hs2 : f2.names.lookup `sum = some (.region (k22Var ctx `sum)) := by rw [hn2]; exact hs1
  have hfx2 : f2.fixed = f1.fixed := (step_fields h2').1
  refine stmtsFx_cons_writes_sub ?_ fun f3 h3 => ?_
  · have hif : f2.fixed.contains `i = Bool.false := by
      rw [hfx2, hfx1]; simpa using hfi
    have hth2 : f2.names.lookup `threads = some (.integer 256) := by
      rw [hn2, hn1, lookup_cons_ne (by decide)]; exact hth
    have h0 : intBound f2 (.integer 0) = .ok 0 := by
      simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
    have hTb : intBound f2 (.ident `threads) = .ok 256 := by
      simp [intBound, eval_ident hth2, bind, Except.bind, pure, Except.pure]
    have h1 : intBound f2 (.integer 1) = .ok 1 := by
      simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
    have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩ =
        .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
      unfold loopPlan
      rw [serialPlan_unit _ _ _ _ _ _ _ hif h0 hTb h1 [redAdd]]
      have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
          List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
      simp [key]
    obtain ⟨hw, -⟩ := stmtFx_loop_fp ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
      (it := `T.serial) (code := [redAdd]) rfl hplan
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]) lib).writes f2 ⊆ _
    rw [hw]
    refine (Fx.iter_fp (fun b => Fx.scope b (stmtsFx ctx [redAdd] lib))
      (fun g => ∃ σ', g = expFrame f2 σ' [])
      (fun b => ∃ k : Nat, b = [(`i, Expr.Scalar.integer ((0 : Int) + k))]) _ Set.univ
      (fun x hx g hg => ?_)
      ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))])
      (fun b hb => by
        obtain ⟨k, -, rfl⟩ := List.mem_map.1 hb
        exact ⟨k, rfl⟩) f2 ⟨f2.memory, rfl⟩).1
    obtain ⟨k, rfl⟩ := hx
    obtain ⟨σ', rfl⟩ := hg
    obtain ⟨hw', -⟩ := scope_expFrame_fp (stmtsFx ctx [redAdd] lib) f2 σ'
      [(`i, Expr.Scalar.integer ((0 : Int) + k))] []
    refine ⟨?_, fun _ _ => trivial, fun g hg => ?_⟩
    · rw [hw', (stmtsFx_single_fp ctx lib _ _).1]
      intro p hp
      simp only [redAdd, stmtFx, stepFx, Expr.stepWrites] at hp
      refine hL (k22Var_local ctx `sum (hloc (r := k22Var ctx `sum) ?_ hp))
      show ((`i, _) :: f2.names).lookup `sum = _
      rw [lookup_cons_ne (by decide)]; exact hs2
    · rw [scope_expFrame] at hg
      obtain ⟨after, -, hg⟩ := Expr.bind_ok hg
      cases hg
      exact ⟨after.memory, rfl⟩
  have hn3 : f3.names = f2.names := stmtFx_loop_names ctx lib h3
  rw [(stmtsFx_single_fp ctx lib _ _).1]
  intro p hp
  simp only [redStore, stmtFx, stepFx, Expr.stepWrites] at hp
  exact ⟨hG, .inr (hloc (by rw [hn3, hn2, hn1, lookup_cons_ne (by decide)]; exact hout) hp)⟩


/-! ### Round 30 (§49): the storage premises `hstE`/`hstR` (coordinator decision, tier A)

`native_decide` is not used. Route (a): `Name.toString` of an atomic name is its string once
`needsNoEscape` holds, and `needsNoEscape` is an `||` whose first operand is the ASCII fast path, a
`partial def` the kernel cannot unfold, and whose second operand is the Unicode identifier test
`isIdFirst s.front && (s.toRawSubstring.drop 1).all isIdRest`, which is total. So the storage
premises reduce to that one `Bool` test on each literal (`atomicName_toString_ident`,
`k22Worker_storage_shE_of`, `k22Worker_storage_shR_of`). The kernel evaluates `s.front` and
`s.utf8ByteSize`, but not `Substring.Raw.all`, which runs through `String.Slice.all`: `decide`,
`decide +kernel` and `rfl` fail on the test, so `hstE` and `hstR` stay named premises. Route (b)
does not apply: the frame stores a buffer under the `String` its storage map gives, and the hand
addresses (`shExpertAddr`, `shRankAddr`) name their regions by `String` literals, so the premise
cannot be restated on `Name` equality. -/

open private needsNoEscape from Init.Data.ToString.Name in
/-- An atomic name whose string passes the Unicode identifier test of `needsNoEscape` prints as
its string (the ASCII fast path is a `partial def`, opaque to the kernel, and is bypassed by the
`||`). -/
theorem toStringWithSep_atomic_ident (esc : Bool) (s : String) (hpos : s.utf8ByteSize > 0)
    (hid : (isIdFirst s.front && (s.toRawSubstring.drop 1).all isIdRest) = Bool.true) :
    Lean.Name.toStringWithSep "." esc (Lean.Name.str .anonymous s) (fun _ => Bool.false) = s := by
  cases esc
  · rfl
  · change (Lean.Name.escapePart s Bool.false).getD s = s
    unfold Lean.Name.escapePart
    rw [dif_pos hpos, if_pos]
    · rfl
    · simp only [Bool.not_false, Bool.true_and]
      unfold needsNoEscape
      rw [hid, Bool.or_true]

/-- UNSIGNED helper (round 30). **The storage premises reduced to one string test.** For an
atomic name, `Name.toString` is the name's string once the Unicode identifier test holds. -/
theorem atomicName_toString_ident (s : String) (hpos : s.utf8ByteSize > 0)
    (hid : (isIdFirst s.front && (s.toRawSubstring.drop 1).all isIdRest) = Bool.true) :
    (Lean.Name.str .anonymous s).toString = s :=
  toStringWithSep_atomic_ident _ s hpos hid

/-- `hstE` of the launch worker from the identifier test on its string. -/
theorem k22Worker_storage_shE_of (a : ScaleArgs)
    (hid : (isIdFirst "tokens_per_expert_per_thread".front &&
      ("tokens_per_expert_per_thread".toRawSubstring.drop 1).all isIdRest) = Bool.true) :
    a.worker.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread" := by
  show (`tokens_per_expert_per_thread : Name).toString = _
  exact atomicName_toString_ident _ (by decide) hid

/-- `hstR` of the launch worker from the identifier test on its string. -/
theorem k22Worker_storage_shR_of (a : ScaleArgs)
    (hid : (isIdFirst "tokens_per_rank_per_thread".front &&
      ("tokens_per_rank_per_thread".toRawSubstring.drop 1).all isIdRest) = Bool.true) :
    a.worker.storage `tokens_per_rank_per_thread = "tokens_per_rank_per_thread" := by
  show (`tokens_per_rank_per_thread : Name).toString = _
  exact atomicName_toString_ident _ (by decide) hid

/-! ### Round 30 (§50): the `DL:108` write cell-exact, in hand terms

`genK22C_expRed_writes_cell`: the `sum` writes `DL:105–107` lie in `sum`'s cell, which the
`expert_begin_idx` cell is not (distinct storage), so by `Fx.Sound.frame` `DL:108` indexes with the
head's value `bv`, and the reduction writes only `sum`'s cell and the cell `bv + tx` of
`num_tokens_per_expert`. On expert CTA `bx` that cell is the `k22φ` image of the hand
`expGlobalStore` cell `numTokensPerExpertAddr rank (expertBegin bx + tx)`
(`genK22C_expRed_writes_hand`). `num_tokens_per_expert` is bound by the launch: `K22NtpeInput` is
the named tensor premise, in the style of `K22TopkInput`. -/

/-- The cell `n[x]` names in a frame that binds `n` to a dense one-axis view. -/
theorem indexCell_one (f : Expr.Frame) (n : Name) (x : Value) (r : Expr.Region) (N a : Nat)
    (hn : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [N])
    (hx : Expr.eval f x = .ok (.integer a)) (ha : a < N) :
    Expr.indexCell f n [.atIndex x] = {inCell r a} := by
  unfold Expr.indexCell
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
  simp only [hn, Expr.subscripts, hx, bind, Except.bind, pure, Except.pure]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
  simp [select_one r N a hax ha, inCell]

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 30). **The reduction's writes, cell-exact** (`DL:103–108`). Under the
premises of `genK22C_expRed_writes`, with `expert_begin_idx` bound to `rb`, whose cells are not
`sum`'s, and `num_tokens_per_expert` a dense `[N]` view with `0 ≤ bv` and `ev ≤ N`: the reduction
writes only the cells of `sum` and the cell `expert_begin_idx + tx` of `num_tokens_per_expert`,
and nothing when its guard is false. The `sum` writes (`DL:105–107`) leave `expert_begin_idx[0]`
alone (`Fx.Sound.frame`), so `DL:108` indexes with the head's value `bv`. -/
theorem genK22C_expRed_writes_cell (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (ha : AllocsScoped ctx) {f : Expr.Frame} {tx N : Nat}
    {bv ev : Int} {rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hout : f.names.lookup `num_tokens_per_expert = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [N])
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hbv0 : 0 ≤ bv) (hevN : ev ≤ N) :
    (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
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
  rw [dl95C_drop2 cfg clearCfg he, (stmtsFx_single_fp ctx lib _ f).1]
  have hgv : Expr.eval f redGuard = .ok (.boolean (decide (bv + tx < ev))) :=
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
  have hLW : (stmtFx ctx redLoop lib).writes f2 ⊆ regionSet (k22Var ctx `sum) := by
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
    have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩ =
        .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
      unfold loopPlan
      rw [serialPlan_unit _ _ _ _ _ _ _ hif h0 hTb h1 [redAdd]]
      have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
          List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
      simp [key]
    obtain ⟨hw, -⟩ := stmtFx_loop_fp ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
      (it := `T.serial) (code := [redAdd]) rfl hplan
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]) lib).writes f2 ⊆ _
    rw [hw]
    refine (Fx.iter_fp (fun b => Fx.scope b (stmtsFx ctx [redAdd] lib))
      (fun g => ∃ σ', g = expFrame f2 σ' [])
      (fun b => ∃ k : Nat, b = [(`i, Expr.Scalar.integer ((0 : Int) + k))]) _ Set.univ
      (fun x hx g hg => ?_)
      ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))])
      (fun b hb => by
        obtain ⟨k, -, rfl⟩ := List.mem_map.1 hb
        exact ⟨k, rfl⟩) f2 ⟨f2.memory, rfl⟩).1
    obtain ⟨k, rfl⟩ := hx
    obtain ⟨σ', rfl⟩ := hg
    obtain ⟨hw', -⟩ := scope_expFrame_fp (stmtsFx ctx [redAdd] lib) f2 σ'
      [(`i, Expr.Scalar.integer ((0 : Int) + k))] []
    refine ⟨?_, fun _ _ => trivial, fun g hg => ?_⟩
    · rw [hw', (stmtsFx_single_fp ctx lib _ _).1]
      intro p hp
      simp only [redAdd, stmtFx, stepFx, Expr.stepWrites] at hp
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
    fun p hp => (hS redLoop).frame f2 f3 h3 p fun h => hp (hLW h)
  have hl3 : ∀ n, (n == `sum) = Bool.false → f3.names.lookup n = f.names.lookup n := fun n h => by
    rw [hn3, hn2, hn1, lookup_cons_ne h]
  have heb3 : Expr.eval f3 (sc `expert_begin_idx) = .ok (.integer bv) := by
    rw [eval_sc_stable hlb hrbs (hl3 _ (by decide))
      (by rw [hfl3, (step_fields h2').2, hfl1])
      (fun p hp => (hfr3 p hp).trans ((hfr2 p hp).trans (by rw [hm1])))]
    exact hvb
  have hix : Expr.eval f3 (.binary .add (sc `expert_begin_idx) (.ident `tx)) =
      .ok (.integer (((bv + tx).toNat : Nat) : Int)) := by
    rw [Int.toNat_of_nonneg (by omega)]
    exact eval_add_int heb3 (eval_ident ((hl3 _ (by decide)).trans hltx)) hbt
  rw [(stmtsFx_single_fp ctx lib _ _).1]
  intro p hp
  simp only [redStore, stmtFx, stepFx, Expr.stepWrites] at hp
  rw [indexCell_one f3 _ _ rout N _ ((hl3 _ (by decide)).trans hout) hoax hix (by omega),
    Set.mem_singleton_iff] at hp
  exact ⟨hG, .inr hp⟩


/-- UNSIGNED helper (round 30). **The reduction's writes are the hand store** (`DL:108`). On expert
CTA `bx` of `rank`, with the head's values `bv = 4·bx`, `ev = min (4·bx + 4) num_experts` and
`num_tokens_per_expert` the rank's offset-0 `[num_experts]` view: besides the cells of `sum`, the
reduction writes only the `k22φ` image of the hand `expGlobalStore` cell
`numTokensPerExpertAddr rank (expertBegin bx + tx)`, and only when `tx < L.expertCount bx`. -/
theorem genK22C_expRed_writes_hand (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (ha : AllocsScoped ctx) (L : LayoutParams) (rank : Rank)
    {bx : Nat} {f : Expr.Frame} {tx : Nat} {ne : Int} {rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hout : f.names.lookup `num_tokens_per_expert = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [L.numExperts])
    (hobase : rout.base = ⟨.global rank, "num_tokens_per_expert", 0⟩)
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer (bx * 4)))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)))
    (hbt : (bx : Int) * 4 + tx < 2^31) (hEPS : L.expertsPerSM = 4)
    (hNE : (L.numExperts : Int) = ne) :
    (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f ⊆
      {p | tx < L.expertCount bx ∧ (p ∈ regionSet (k22Var ctx `sum) ∨
        p = k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)))} := by
  have hW := genK22C_expRed_writes_cell cfg clearCfg he ctx hctx htid ha hltx hth hfi hout hoax hlb
    hrbs hvb hve ⟨by omega, hbt⟩ (by omega) (by rw [hNE]; exact min_le_right _ _)
  have hcnt : L.expertCount bx = min (bx * 4 + 4) L.numExperts - bx * 4 := by
    simp [Layout.LayoutParams.expertCount, Layout.LayoutParams.expertEnd,
      Layout.LayoutParams.expertBegin, hEPS]
  refine hW.trans ?_
  rintro p ⟨hG, hp⟩
  have hc : tx < L.expertCount bx := by
    rw [lt_min_iff] at hG
    rw [hcnt]
    have : bx * 4 + tx < L.numExperts := by omega
    have : bx * 4 + tx < min (bx * 4 + 4) L.numExperts := lt_min (by omega) this
    omega
  refine ⟨hc, ?_⟩
  rcases hp with hp | rfl
  · exact .inl hp
  · refine .inr ?_
    have hn : ((bx : Int) * 4 + tx).toNat = bx * 4 + tx := by omega
    rw [hn]
    simp [inCell, hobase, k22φ, k22Width, Layout.numTokensPerExpertAddr,
      Layout.LayoutParams.expertBegin, hEPS]

/-! ### Round 30 (§51): the frame after the expert barrier

`genK22C_expertBarrier_resume_names` is the expert counterpart of
`genK22C_clearBarrier_resume_names`: the cursor where the DL-85 expert barrier's round resumes binds
the phases 2 and 1 over the expert segment's end frame `g2`, with `g2`'s fixed names and float
layer, and `g2` has `g1`'s (`dl95C_take1_fields`). So the resumed frame binds every name the
reduction uses as the head run's end frame `g1` does, and `genK22C_expRed_post_fp` gives the
reduction's footprint there in hand terms. Its memory premises `hmb`, `hme` (the two range cells
after the barrier are `g1`'s) are what the DL-85 barrier relation's memory field must supply; round
31 derives them in §53 (`genK22C_expBarrier_rangeCells`). The post-barrier `OccSim` also needs the converse inclusions (every hand
load and the hand store are generated accesses, which needs the reduction to run) and the tail
`DL:110–116` on expert CTAs: not yet proved. -/

/-- **The resumed cursor's names at the expert barrier** (round 30), the expert counterpart of
`genK22C_clearBarrier_resume_names`. Under the premises of `genK22C_expertBarrier_curSim`, for the
continuations of the DL-85 expert barrier's arrival (the next step) and return, the cursor where
the round resumes, at the reduction `DL:103`, binds the phases 2 and 1 over the names of the
expert segment's end frame `g2`, with `g2`'s fixed names and float layer. -/
theorem genK22C_expertBarrier_resume_names (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {c : Cta} {g t : Nat}
    {tx : Nat} (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hn : SyncCut.threadsOf g2.names = .ok 256) (hk : SyncCut.phaseOf g2.names = .ok 0)
    {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half c 256 0, .noValue⟩ [] k1)
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k1 vs = .ok p1) {σ' : DistState}
    {k2 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hc2 : p1.cutAfter ctx layout (p1.frame σ') =
      .ok (.emitGroup ⟨ctx.agent, SyncCut.half c 256 1, .noValue⟩ [] k2))
    {ws : List (Option VeriTile.Triton.MemCell)} {p2 : Cursor} (hp2 : k2 ws = .ok p2) :
    p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g2.names ∧
      p2.fixed = g2.fixed ∧ p2.floats = g2.floats := by
  obtain ⟨-, -, -, -, -, -, hsite⟩ := genK22C_expertArm_split cfg clearCfg h he hr
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  let rest := (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9
  have hres : (Nested.resume p (barrier :: rest)).rest = Cursor.syncThreads :: rest := by
    show (barrier :: rest).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hk0 : SyncCut.phaseOf g2.names = .ok (2 * 0) := hk
  have hterm' : (Nested.resume p (barrier :: rest)).terminal = none := by
    simp [Nested.resume, hterm]
  obtain ⟨k1', hk1, -⟩ := Cursor.syncThreads_round (p := Nested.resume p (barrier :: rest))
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
    have hwalk := genK22C_expertBarrier_walk cfg clearCfg h he hr ctx (Nested.check ctx layout p)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)
      (.leaf (Nested.check ctx layout p []) []) _ _ (k22LowBody_split cfg clearCfg tx)
      (k22LowBody_head_free cfg clearCfg tx) h1 hg1 h2
    have hchk : Nested.check ctx layout p (barrier :: rest) g2 = .ok () := by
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
    show ((Cursor.cutAfter ctx (Nested.resume p (barrier :: rest)) layout g2).toOption.getD .finish) = _
    rw [hk1]
    rfl
  rw [hnext'] at hnext
  injection hnext with _ _ hkk
  subst hkk
  exact syncThreads_round_names (m := 0) hag hterm' hres hn hk0 hk1 hp1 hc2 hp2

/-- The expert segment `DL:96–101` keeps the names, the fixed names and the float layer. -/
theorem dl95C_take1_fields (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (ctx : Worker)
    (lib : Ops.Library) {g1 g2 : Expr.Frame}
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1) lib).run g1 = .ok g2) :
    g2.names = g1.names ∧ g2.fixed = g1.fixed ∧ g2.floats = g1.floats := by
  obtain ⟨bs, it, args, code, hl⟩ := dl95C_take1_loop cfg clearCfg
  rw [hl] at h2
  simp only [stmtsFx, Fx.seq, Fx.ok, bind, Except.bind] at h2
  split at h2
  · cases h2
  · rename_i v hv
    cases h2
    exact loop_fields ctx lib hv

/-- UNSIGNED named tensor premise (round 30), in the style of `K22TopkInput`: the frame binds
`num_tokens_per_expert` to the rank's offset-0 dense `[num_experts]` view. -/
def K22NtpeInput (L : LayoutParams) (rank : Rank) (f : Expr.Frame) : Prop :=
  ∃ r : Expr.Region, f.names.lookup `num_tokens_per_expert = some (.region r) ∧
    r.base = ⟨.global rank, "num_tokens_per_expert", 0⟩ ∧ r.axes = Expr.denseAxes [L.numExperts]


/-- UNSIGNED helper (round 30). **The frame after the expert barrier meets the reduction's
premises, and the reduction's footprint there is the hand block's.** On expert CTA `bx` of `rank`:
from the head run's end frame `g1` (the facts of `genK22_lowHead8_ok` on the start frame `f`), the
expert segment `g1 → g2` and the resumed cursor `p2` of the barrier round
(`genK22C_expertBarrier_resume_names`), the frame `p2.frame σ'` binds every name the reduction
`DL:103–108` uses as `g1` does, and `num_tokens_per_expert` as the launch does (`K22NtpeInput`).
With the two range cells of `σ'` equal to `g1`'s (`hmb`, `hme`, the memory field of the DL-85
barrier, which `genK22C_expBarrier_rangeCells` of round 31 derives), the reduction there writes only the cells of `sum` and the `k22φ`
image of the hand `expGlobalStore` cell, and reads only thread-local cells and the `k22φ` images of
the hand `expRedLoad` cells, both only when `tx < L.expertCount bx`. -/
theorem genK22C_expRed_post_fp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (ha : AllocsScoped ctx) (L : LayoutParams) (rank : Rank)
    {bx tx : Nat} {ne : Int} (hcta : ctx.cta = Layout.layoutCta rank bx)
    (hstE : ctx.storage `tokens_per_expert_per_thread = "tokens_per_expert_per_thread")
    (hsS : ctx.storage `expert_begin_idx ≠ ctx.storage `sum)
    {f g1 g2 : Expr.Frame} {p2 : Cursor} {σ' : DistState}
    (hb1 : Expr.eval g1 (sc `expert_begin_idx) = .ok (.integer (bx * 4)))
    (he1 : Expr.eval g1 (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)))
    (hl1 : ∀ n, n ∉ k22Head8Names → g1.names.lookup n = f.names.lookup n)
    (hfx1 : g1.fixed = `expert_end_idx :: `expert_begin_idx :: expShAlloc.name :: f.fixed)
    (htx1 : g1.names.lookup `tx = some (.integer tx))
    (hsh1 : g1.names.lookup `tokens_per_expert_per_thread =
      some (.region (k22View ctx.storage ctx.cta ctx.tid expShAlloc [256, 4])))
    (hlb1 : g1.names.lookup `expert_begin_idx = some (.region (k22Var ctx `expert_begin_idx)))
    (hle1 : g1.names.lookup `expert_end_idx = some (.region (k22Var ctx `expert_end_idx)))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hntpe : K22NtpeInput L rank f)
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hp2 : p2.names = (SyncCut.phaseName, .integer 2) :: (SyncCut.phaseName, .integer 1) :: g2.names ∧
      p2.fixed = g2.fixed ∧ p2.floats = g2.floats)
    (hmb : σ'.cell { (k22Var ctx `expert_begin_idx).base with
        offset := (k22Var ctx `expert_begin_idx).base.offset + 0 } =
      g1.memory.cell { (k22Var ctx `expert_begin_idx).base with
        offset := (k22Var ctx `expert_begin_idx).base.offset + 0 })
    (hme : σ'.cell { (k22Var ctx `expert_end_idx).base with
        offset := (k22Var ctx `expert_end_idx).base.offset + 0 } =
      g1.memory.cell { (k22Var ctx `expert_end_idx).base with
        offset := (k22Var ctx `expert_end_idx).base.offset + 0 })
    (hbt : (bx : Int) * 4 + tx < 2^31) (h256 : L.threads = 256) (hEPS : L.expertsPerSM = 4)
    (hNE : (L.numExperts : Int) = ne) :
    (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes (p2.frame σ') ⊆
      {p | tx < L.expertCount bx ∧ (p ∈ regionSet (k22Var ctx `sum) ∨
        p = k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)))} ∧
    (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads (p2.frame σ') ⊆
      localCells ∪ {p | ∃ i : Nat, i < L.threads ∧ tx < L.expertCount bx ∧
        p = k22φ L (Layout.shExpertAddr rank bx i tx)} := by
  obtain ⟨hn2, hfx2, hfl2⟩ := dl95C_take1_fields cfg clearCfg ctx _ h2
  obtain ⟨rout, hlo, hobase, hoax⟩ := hntpe
  have hF : ∀ n, (n == SyncCut.phaseName) = Bool.false →
      (p2.frame σ').names.lookup n = g1.names.lookup n := fun n hn => by
    show p2.names.lookup n = _
    rw [hp2.1, lookup_cons_ne hn, lookup_cons_ne hn, hn2]
  have hFfx : (p2.frame σ').fixed = g1.fixed := by show p2.fixed = _; rw [hp2.2.1, hfx2]
  have hFfl : (p2.frame σ').floats = g1.floats := by show p2.floats = _; rw [hp2.2.2, hfl2]
  have hax1 : ∀ n, (k22Var ctx n).axes = [⟨1, 1⟩] := fun _ => rfl
  have hvb : Expr.eval (p2.frame σ') (sc `expert_begin_idx) = .ok (.integer (bx * 4)) := by
    rw [eval_sc_cell0 hlb1 (hax1 _) (hF _ (by decide)) hFfl hmb]; exact hb1
  have hve : Expr.eval (p2.frame σ') (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)) := by
    rw [eval_sc_cell0 hle1 (hax1 _) (hF _ (by decide)) hFfl hme]; exact he1
  have hfiF : (p2.frame σ').fixed.contains `i = Bool.false := by
    rw [hFfx, hfx1]; simpa [expShAlloc] using hfi
  have hthF : (p2.frame σ').names.lookup `threads = some (.integer 256) :=
    (hF _ (by decide)).trans ((hl1 _ (by simp [k22Head8Names, SyncCut.threadsName])).trans hth)
  have houtF : (p2.frame σ').names.lookup `num_tokens_per_expert = some (.region rout) :=
    (hF _ (by decide)).trans ((hl1 _ (by simp [k22Head8Names, SyncCut.threadsName])).trans hlo)
  have hbase : (k22View ctx.storage ctx.cta ctx.tid expShAlloc [256, 4]).base =
      ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩ := by
    simp [k22View, expShAlloc, Allocation.addr, AllocForm.space, hcta, hstE]
  exact ⟨genK22C_expRed_writes_hand cfg clearCfg he ctx hctx htid ha L rank
      ((hF _ (by decide)).trans htx1) hthF hfiF houtF hoax hobase ((hF _ (by decide)).trans hlb1)
      (k22Var_disj ctx hsS) hvb hve hbt hEPS hNE,
    genK22C_expRed_reads_hand cfg clearCfg he ctx hctx htid L rank
      ((hF _ (by decide)).trans htx1) hthF hfiF ((hF _ (by decide)).trans hsh1) rfl hbase
      ((hF _ (by decide)).trans hlb1) (k22Var_local ctx _) ((hF _ (by decide)).trans hle1)
      (k22Var_local ctx _) hvb hve hbt h256 hEPS hNE⟩


/-- The launch worker's default storage map `Name.toString` separates `expert_begin_idx` from the
reduction's `sum` (`hsS` of `genK22C_expRed_post_fp`). -/
theorem k22Worker_storage_sum (a : ScaleArgs) :
    a.worker.storage `expert_begin_idx ≠ a.worker.storage `sum := by
  show (`expert_begin_idx : Name).toString ≠ (`sum : Name).toString
  exact DSL.atomicName_toString_ne

/-! ### Round 31 (§52): between the halves of the DL-85 expert barrier (coordinator decision, tier A)

`CurSim.betweenHalves` (unsigned, new in this round) relates the generated thread ready at the
cursor its expert barrier's arrival resumes with to the hand thread at `.expBarWait`
(`K22MidHand`), and `K22Seen` pins the count there to `2 · k22J L bx + 1`. The step lemmas:
- `genK22C_expBarArrive_localStep`: the generated arrival (half 0) fires, matched by the hand
  arrival on phase 0; the pair lands in `betweenHalves` at count 1;
- `genK22C_expBetween_localStep`: from `betweenHalves`, the generated empty segment issues the
  cut at half 1, matched by the hand thread's segment to its wait (or by no hand step when the hand
  thread already waits); the pair lands in `atBarrier` at half 1.

Non-vacuity: `genK22C_expertBarrier_mid` shows that every resumed cursor of the generated expert
barrier's arrival, from the start cursor of `genK22C_expertBarrier_curSim`, has the fields of
`betweenHalves`, and `genK22C_expertBarrier_betweenHalves` relates it to the hand thread at
`.expBarWait`. The return (half 1 against the hand wait) is not stepped here: it needs the hand
phase-0 count, which the relation does not carry. -/

/-- The resumed cursor of a block-barrier arrival: empty local prefix, no pending word or terminal,
the call left, the thread count kept, phase `2 m + 1`. -/
theorem syncThreads_round_mid {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {c : Cta} {g t threads m : Nat} (hag : ctx.agent = .thread c g t) (hterm : p.terminal = none)
    (hrest : p.rest = Cursor.syncThreads :: ss) (hn : SyncCut.threadsOf f.names = .ok threads)
    (hk : SyncCut.phaseOf f.names = .ok (2 * m))
    {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h1 : p.cutAfter ctx layout f =
      .ok (.emitGroup ⟨ctx.agent, SyncCut.half c threads (2 * m), .noValue⟩ [] k1))
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k1 vs = .ok p1) :
    p1.code = [] ∧ p1.pending = none ∧ p1.terminal = none ∧ p1.rest = Cursor.syncThreads :: ss ∧
      SyncCut.threadsOf p1.names = .ok threads ∧ SyncCut.phaseOf p1.names = .ok (2 * m + 1) ∧
      p1.signals = p.signals ∧
      p1.names = (SyncCut.phaseName, .integer ((2 * m : Nat) + 1 : Int)) :: f.names := by
  let q := Cursor.start f ss p.signals
  have e1 : p.cutAfter ctx layout f = .ok (.emitGroup ⟨ctx.agent, SyncCut.half c threads (2 * m),
      .noValue⟩ [] fun _ => .ok (q.barrierNext Cursor.syncThreads (2 * m))) := by
    have : p.cutAfter ctx layout f = q.resolveCut Cursor.syncThreads ctx.agent layout := by
      simp [Cursor.cutAfter, hterm, hrest, q]
    rw [this, Cursor.resolveCut_syncThreads, hag,
      Cursor.resolveBlockBarrier_thread (q := q) hn hk, ← hag]
  rw [e1] at h1
  injection h1 with h1
  injection h1 with _ _ h1
  subst h1
  injection hp1 with hp1
  subst hp1
  refine ⟨?_, rfl, rfl, ?_, ?_, Cursor.phaseOf_cons f.names (2 * m), rfl, rfl⟩
  · simp [Cursor.code, Cursor.barrierNext, q, Cursor.start]
  · simp [Cursor.rest, Cursor.barrierNext, q, Cursor.start]
  · change SyncCut.threadsOf ((SyncCut.phaseName, _) :: f.names) = _
    rw [Cursor.threadsOf_cons, hn]

/-- The cut of a `betweenHalves` cursor is the block-barrier half of its phase. -/
theorem Cursor.cut_mid {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {ss : List Statement} {c : Cta} {g t k : Nat} (hag : ctx.agent = .thread c g t)
    (hterm : p.terminal = none) (hrest : p.rest = Cursor.syncThreads :: ss)
    (hn : SyncCut.threadsOf p.names = .ok 256) (hk : SyncCut.phaseOf p.names = .ok k)
    (σ : DistState) :
    ∃ k2, p.cutAfter ctx layout (p.frame σ) =
      .ok (.emitGroup ⟨ctx.agent, SyncCut.half c 256 k, .noValue⟩ [] k2) := by
  let q := Cursor.start (p.frame σ) ss p.signals
  have : p.cutAfter ctx layout (p.frame σ) = q.resolveCut Cursor.syncThreads ctx.agent layout := by
    simp [Cursor.cutAfter, hterm, hrest, q]
  rw [this, Cursor.resolveCut_syncThreads, hag, Cursor.resolveBlockBarrier_thread (q := q) hn hk,
    ← hag]
  exact ⟨_, rfl⟩

/-- The return cut of a `betweenHalves` cursor resumes, after the call, with no pending word or
terminal and the phase binding `k + 1`. -/
theorem Cursor.cut_mid_resume {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {ss : List Statement} {c : Cta} {g t k : Nat} (hag : ctx.agent = .thread c g t)
    (hterm : p.terminal = none) (hrest : p.rest = Cursor.syncThreads :: ss)
    (hn : SyncCut.threadsOf p.names = .ok 256) (hk : SyncCut.phaseOf p.names = .ok k)
    (hodd : k % 2 = 1) (σ : DistState) :
    ∃ k2, p.cutAfter ctx layout (p.frame σ) =
      .ok (.emitGroup ⟨ctx.agent, SyncCut.half c 256 k, .noValue⟩ [] k2) ∧
      ∀ vs, ∃ p2, k2 vs = .ok p2 ∧ p2.todo = ss ∧ p2.pending = none ∧ p2.terminal = none ∧
        SyncCut.phaseOf p2.names = .ok (k + 1) ∧ p2.signals = p.signals ∧
        p2.names = (SyncCut.phaseName, .integer ((k : Int) + 1)) :: p.names := by
  let q := Cursor.start (p.frame σ) ss p.signals
  have : p.cutAfter ctx layout (p.frame σ) = q.resolveCut Cursor.syncThreads ctx.agent layout := by
    simp [Cursor.cutAfter, hterm, hrest, q]
  rw [this, Cursor.resolveCut_syncThreads, hag, Cursor.resolveBlockBarrier_thread (q := q) hn hk,
    ← hag]
  refine ⟨_, rfl, fun _ => ⟨_, rfl, ?_, rfl, rfl, Cursor.phaseOf_cons _ k, rfl, rfl⟩⟩
  simp [Cursor.barrierNext, q, Cursor.start, hodd]

/-- UNSIGNED helper (round 31). **A bump of the hand launch fires** from every reachable
configuration with no pending transfer, appending exactly its event. -/
theorem k22Launch_bumpFire (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    (hpend : u.pending = []) {a : Agent} {b : Bump}
    {k : List (Option VeriTile.Triton.MemCell) → K22PC}
    (hpc : u.pc a = some (.waiting ⟨a, .bump b, .noValue⟩ [] k)) :
    ∃ u', step (Layout.k22Launch L rank cfg) u (.agent a) u' ∧
      u'.history = u.history ++ [.issued a ⟨a, .bump b, .noValue⟩] ∧
      (∃ vs, u'.pc = Function.update u.pc a (some (.ready (k vs)))) ∧ u'.pending = [] := by
  have hex : ∃ u', step (Layout.k22Launch L rank cfg) u (.agent a) u' := by
    by_contra hne
    refine Layout.k22_noFault L rank cfg initH cs u hRun (.inl ⟨a, _, hpc, hne, ?_⟩)
    rintro ⟨-, pre, x, post, mid, vs, heq, hfg, hbm⟩
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at heq
      obtain ⟨rfl, -⟩ := heq
      cases hfg
      obtain ⟨-, -, hb⟩ := hbm
      rcases hb with (⟨old, ho, -⟩ | ⟨-, old, ho, -⟩) | ⟨_, _, _, _, _, -, hw, -⟩
      · rw [hpend] at ho; cases ho
      · rw [hpend] at ho; cases ho
      · cases hw
    | cons y pre => simp at heq
  obtain ⟨u', hst⟩ := hex
  refine ⟨u', hst, ?_⟩
  cases hst with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | fire atPC owned events =>
    rw [hpc] at atPC
    cases atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases fire
      cases rest
      exact ⟨rfl, ⟨_, rfl⟩, hpend⟩

/-- UNSIGNED helper (round 31). **The resumed cursor of the expert arrival has the
`betweenHalves` fields.** Under the premises of `genK22C_expertBarrier_resume_names`, every cursor
the DL-85 expert barrier's arrival resumes with has an empty local prefix, no pending word or
terminal, the `T.sync_threads()` call left, thread count 256 and phase 1. -/
theorem genK22C_expertBarrier_mid (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {c : Cta} {g t : Nat}
    {tx : Nat} (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hn : SyncCut.threadsOf g2.names = .ok 256) (hk : SyncCut.phaseOf g2.names = .ok 0)
    {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half c 256 0, .noValue⟩ [] k1)
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k1 vs = .ok p1) :
    p1.code = [] ∧ p1.pending = none ∧ p1.terminal = none ∧
      (∃ ss, p1.rest = Cursor.syncThreads :: ss) ∧ SyncCut.threadsOf p1.names = .ok 256 ∧
      SyncCut.phaseOf p1.names = .ok 1 ∧ K22MidPin cfg clearCfg p1 := by
  obtain ⟨-, -, -, -, -, -, hsite⟩ := genK22C_expertArm_split cfg clearCfg h he hr
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  let rest := (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9
  have hres : (Nested.resume p (barrier :: rest)).rest = Cursor.syncThreads :: rest := by
    show (barrier :: rest).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hk0 : SyncCut.phaseOf g2.names = .ok (2 * 0) := hk
  have hterm' : (Nested.resume p (barrier :: rest)).terminal = none := by
    simp [Nested.resume, hterm]
  obtain ⟨k1', hk1, -⟩ := Cursor.syncThreads_round (p := Nested.resume p (barrier :: rest))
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
    have hwalk := genK22C_expertBarrier_walk cfg clearCfg h he hr ctx (Nested.check ctx layout p)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)
      (.leaf (Nested.check ctx layout p []) []) _ _ (k22LowBody_split cfg clearCfg tx)
      (k22LowBody_head_free cfg clearCfg tx) h1 hg1 h2
    have hchk : Nested.check ctx layout p (barrier :: rest) g2 = .ok () := by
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
    show ((Cursor.cutAfter ctx (Nested.resume p (barrier :: rest)) layout g2).toOption.getD .finish) = _
    rw [hk1]
    rfl
  rw [hnext'] at hnext
  injection hnext with _ _ hkk
  subst hkk
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := syncThreads_round_mid (m := 0) hag hterm' hres hn hk0 hk1 hp1
  exact ⟨h1, h2, h3, ⟨_, h4⟩, h5, h6, h4, by rw [h7]; exact hsig, _, h8⟩

/-- UNSIGNED helper (round 31). **Non-vacuity of `CurSim.betweenHalves`.** Under the premises of
`genK22C_expertBarrier_resume_names` (the generated expert-CTA thread at its start cursor, whose
next step is the arrival `SyncCut.half c 256 0` of the DL-85 expert barrier), every resumed cursor
of that arrival is related by `CurSim.betweenHalves` to the hand thread at `.expBarWait`. -/
theorem genK22C_expertBarrier_betweenHalves (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {c : Cta} {g t : Nat}
    {tx : Nat} (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hn : SyncCut.threadsOf g2.names = .ok 256) (hk : SyncCut.phaseOf g2.names = .ok 0)
    {k1 : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hnext : (Nested.program ctx layout
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).next (.ok p) σ =
        .emitGroup ⟨ctx.agent, SyncCut.half c 256 0, .noValue⟩ [] k1)
    {vs : List (Option VeriTile.Triton.MemCell)} {p1 : Cursor} (hp1 : k1 vs = .ok p1)
    (L : LayoutParams) (bx : Nat) (body : List Statement) (off : Nat) :
    CurSim L bx tx body c 0 off (some (.ready (.ok p1))) (some (.ready .expBarWait)) := by
  obtain ⟨hc, hpe, hte, hre, hth, hph, -⟩ := genK22C_expertBarrier_mid cfg clearCfg h he hr ctx layout
    p htodo hsig hpend hterm hag σ h1 hg1 h2 hn hk hnext hp1
  exact .betweenHalves p1 _ hc hpe hte hre hth hph (.inl rfl)

/-- UNSIGNED helper (round 31). **The DL-85 expert arrival** (discharges `LocalStep` there). A
generated thread of expert CTA `bx` waiting at the arrival `SyncCut.half c 256 0`, having issued
no event before (`hseen`), whose hand thread waits on its phase-0 arrival, fires the arrival; the
hand thread fires its arrival (`k22Launch_bumpFire`) and goes to `.expBarWait`, the two issued
arrivals are an `OccSim` pair (`EventSim` at half 0), and the thread's `CurSim` becomes
`betweenHalves` at count 1, from the resumed cursor's fields (`hkont`, which
`genK22C_expertBarrier_mid` provides). -/
theorem genK22C_expBarArrive_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {s s' : Config (Except String Cursor)}
    {u : Config K22PC} {bx tx : Nat} {e : Emission}
    {kont : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hsm : bx < L.smBegin)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.waiting e [] kont))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) =
      some (.waiting ⟨Layout.layoutThread rank bx tx,
        .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩ []
        (fun _ => .expBarWait)))
    (he : e.event = SyncCut.half (Layout.layoutCta rank bx) 256 0)
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 0)
    (hkont : ∀ vs, ∃ p, kont vs = .ok p ∧ p.code = [] ∧ p.pending = none ∧ p.terminal = none ∧
      (∃ ss, p.rest = Cursor.syncThreads :: ss) ∧ SyncCut.threadsOf p.names = .ok 256 ∧
      SyncCut.phaseOf p.names = .ok 1)
    (hst : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have hk0 : k22J L bx = 0 := by simp [k22J, hsm]
  obtain ⟨cs0, hRun0⟩ := hR.handRun
  obtain ⟨uH, hstH, hhH, ⟨vsH, hpcH⟩, hpH⟩ := k22Launch_bumpFire L rank {} initH hRun0 hR.pendU hhand
  have hmid0 : ∀ vs p, kont vs = .ok p → K22MidPin cfg clearCfg p := by
    have hS := k22Seen_of_rel hR (bx := bx) (tx := tx) (by rw [hpc]; rfl)
    rw [hpc, hhand] at hS
    exact (hS.2.2.2.2.2.2 hk0).1 _ _ _ _ rfl rfl hseen
  cases hst with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | @fire _ h t k' final values atPC _ events =>
    rw [hpc] at atPC
    cases atPC
    have hsync : (∃ b, e.event = .bump b) ∨ ∃ c cmp n md, e.event = .wait c cmp n md := by
      rw [he]; exact half_sync _ _ _
    obtain ⟨hh, hp⟩ := fireGroup_single_sync hsync events
    obtain ⟨p, hp', hc, hpend, hterm, hrest, hn, hph⟩ := hkont values
    have hmidP := hmid0 values p hp'
    have hn1 : seenOf final.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 1 := by
      rw [hh, seenOf_append, hseen]; simp [seenOf, issuedBy]
    have hH : uH.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready .expBarWait) := by
      rw [hpcH]; exact Function.update_self ..
    refine ⟨[.agent (Layout.layoutThread rank bx tx)], uH,
      [.issued (.thread (Layout.layoutCta rank bx) (tx / 32) tx) e],
      [[.issued (Layout.layoutThread rank bx tx) ⟨Layout.layoutThread rank bx tx,
        .bump ⟨.phase (Layout.layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩]],
      .cons hstH (.nil _), (fun x hx => by rw [List.mem_singleton.1 hx]; rfl), hh,
      by simp [Occurrence.program?], ?_, ?_, ?_, hp.trans hR.pendG, hpH⟩
    · rw [hhH]; simp [handEvents, occIsSeg, Layout.layoutThread]
    · refine ⟨⟨bx, tx / 32, tx, rfl, Or.inr ⟨_, rfl, rfl, ?_⟩⟩, trivial⟩
      rw [hk0]
      exact ⟨0, rfl, he, by simp⟩
    · refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · simp only [Function.update_self, hp', hH]
        exact .betweenHalves p _ hc hpend hterm hrest hn (by rw [hk0]; exact hph) (.inl rfl)
      · simp only [Function.update_self, hp', hH, hn1]
        refine ⟨fun _ _ hq => ?_, fun _ _ hq _ => (by cases hq), fun _ _ _ => (by rw [hk0]),
          fun _ _ _ _ hq _ => (by cases hq), fun _ _ hq => ?_, fun _ _ hq _ => ?_,
          fun _ => ⟨fun _ _ _ _ hq _ _ => (by cases hq), fun _ hq _ => (by cases hq; exact hmidP),
            fun _ _ _ _ hq _ _ => (by cases hq), fun _ _ hq => ?_⟩⟩
        · rw [k22StartPC, if_pos hsm] at hq
          cases hq
        · rw [afterWaitPC, if_pos hsm] at hq
          split_ifs at hq <;> cases hq
        · rw [k22StartPC, if_pos hsm] at hq
          cases hq
        · rw [afterWaitPC, if_pos hsm] at hq
          split_ifs at hq <;> cases hq

/-- UNSIGNED helper (round 31). **From between the halves to the return** (discharges
`LocalStep` at `CurSim.betweenHalves`). A launch thread of expert CTA `bx` at a ready cursor `p`
with the fields of `betweenHalves` at phase `2 · k22J L bx + 1 = 1`, whose hand thread is at
`.expBarWait` (`K22MidHand`), runs an empty segment that issues nothing; its cut is the return
`SyncCut.half c 256 1` (`Cursor.cut_mid`). The hand thread runs its empty segment to its wait
when ready, and does not move when it already waits. The empty occurrence is an `OccSim` of the
empty block, and the thread's `CurSim` becomes `atBarrier` at half 1 (`EventSim` against the hand
wait on phase 0 with threshold `1 · 256`). -/
theorem genK22C_expBetween_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {s s' : Config (Except String Cursor)}
    {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs} {p : Cursor}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hsm : bx < L.smBegin) (hb : bx < L.numSMs) (htx : tx < L.threads) (h256 : L.threads = 256)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hc : p.code = []) (hpend : p.pending = none) (hterm : p.terminal = none)
    (hrest : ∃ ss, p.rest = Cursor.syncThreads :: ss) (hn : SyncCut.threadsOf p.names = .ok 256)
    (hph : SyncCut.phaseOf p.names = .ok (2 * k22J L bx + 1))
    (hmid : K22MidHand (Layout.layoutCta rank bx) (k22J L bx) tx
      (u.pc (.thread (Layout.layoutCta rank bx) 0 tx)))
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 1)
    (hst : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have hk0 : k22J L bx = 0 := by simp [k22J, hsm]
  rw [hk0] at hph hmid
  obtain ⟨ss, hss⟩ := hrest
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p) (.inr (by simp [hc, Macro.anyNestedList]))
  rw [hagt] at hseg hnx
  cases hst with
  | fire atPC => rw [hpc] at atPC; cases atPC
  | segment atPC code _ _ _ =>
    rw [hpc] at atPC
    cases atPC
    subst code
    obtain ⟨hrd, hwr⟩ := Nested.program_segment_nil a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc hpend s.mem
    obtain ⟨k2, hk2, hres2⟩ := Cursor.cut_mid_resume (layout := a.signalRegion) (ctx := a.worker) hagt hterm hss
      hn hph (by decide) s.mem
    have hpost : ∀ vs p2, k2 vs = .ok p2 → K22PostPin cfg clearCfg p2 := by
      have hS := k22Seen_of_rel hR (bx := bx) (tx := tx) (by rw [hpc]; rfl)
      rw [hpc] at hS
      obtain ⟨hrP, hsP, ns, hnsP⟩ := (hS.2.2.2.2.2.2 hk0).2.1 p rfl hmid
      intro vs p2 hp2
      obtain ⟨p2', hp2', ht, -, -, -, hsg, hnm⟩ := hres2 vs
      rw [hp2] at hp2'
      cases hp2'
      rw [hrP] at hss
      refine ⟨ht.trans (List.cons.inj hss).2.symm, hsg.trans hsP, ns, ?_⟩
      rw [hnm, hnsP]
      rfl
    have hnext := Nested.program_next_nil a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan) hc hpend s.mem hk2
    have hocc : HistRel (K22Occ L rank) s.history
        [.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
          (((Nested.program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
              (.ok p)).reads s.mem)
          (((Nested.program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
              (.ok p)).writes s.mem)] [[]] := by
      refine ⟨⟨bx, tx / 32, tx, rfl, ?_⟩, trivial⟩
      rw [hrd, hwr]
      exact ⟨(fun _ h => by cases h), (fun _ ⟨_, h, _⟩ => by cases h),
        (fun _ ⟨_, h, _⟩ => by cases h), (fun _ h => by cases h), (fun _ h => by cases h)⟩
    have hev : ∀ e' : Emission, e'.event = .wait (.phase (Layout.layoutCta rank bx) 0) .ge (1 * 256)
        (.atomic .cta .acquire) → EventSim (Layout.layoutCta rank bx) (k22J L bx) (k22J L bx)
          e'.event (SyncCut.half (Layout.layoutCta rank bx) 256 1) := fun e' he' => by
      rw [hk0, he']
      exact ⟨1, rfl, rfl, by simp⟩
    rcases hmid with hrdy | ⟨e', hk', hw, hact, hwe⟩
    · have hstH := k22Launch_segStep L rank {} hb htx hrdy
      refine ⟨[.agent (Layout.layoutThread rank bx tx)], _, _, [[]], .cons hstH (.nil _),
        (fun x hx => by rw [List.mem_singleton.1 hx]; rfl), rfl, by simp [Occurrence.program?],
        by simp [handEvents, occIsSeg], by rw [hseg]; exact hocc, ?_, hR.pendG, hR.pendU⟩
      refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · simp only [Function.update_self, hnx, hnext, Next.cursor, Layout.layoutThread]
        exact .atBarrier _ _ k2 _ (by rw [ScaleArgs.worker_agent, hagt]; rfl)
          (hev ⟨_, _, _⟩ (by simp [h256]))
      · simp only [Function.update_self, hnx, hnext, Next.cursor, Layout.layoutThread]
        refine ⟨fun _ hq _ => (by cases hq), fun _ _ _ hq => (by cases hq), fun _ hq _ => (by cases hq),
          fun _ _ _ _ hq _ => ?_, fun _ hq _ => (by cases hq), fun _ hq _ _ => (by cases hq),
          fun _ => ⟨fun _ _ _ _ _ _ hn => absurd hn (by simp [seenOf_seg, hseen]), fun _ hq _ => (by cases hq),
            fun _ _ _ _ hq _ _ => ?_, fun _ hq _ => (by cases hq)⟩⟩
        cases hq
        exact ⟨by simp [seenOf_seg, hseen, hk0], by simp [seenOf_seg, hseen]⟩
        cases hq
        exact hpost
    · refine ⟨[], u, _, [[]], .nil _, (fun _ hx => by cases hx), rfl, by simp [Occurrence.program?],
        by simp, by rw [hseg]; exact hocc, ?_, hR.pendG, hR.pendU⟩
      refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · simp only [Function.update_self, hnx, hnext, Next.cursor, hw]
        exact .atBarrier _ _ k2 _ (by rw [hact, ScaleArgs.worker_agent, hagt]; rfl) (hev e' hwe)
      · simp only [Function.update_self, hnx, hnext, Next.cursor, hw]
        refine ⟨fun _ hq _ => (by cases hq), fun _ _ _ hq => (by cases hq), fun _ hq _ => (by cases hq),
          fun _ _ _ _ hq _ => ?_, fun _ hq _ => (by cases hq), fun _ hq _ _ => (by cases hq),
          fun _ => ⟨fun _ _ _ _ _ _ hn => absurd hn (by simp [seenOf_seg, hseen]), fun _ hq _ => (by cases hq),
            fun _ _ _ _ hq _ _ => ?_, fun _ hq _ => (by cases hq)⟩⟩
        cases hq
        exact ⟨by simp [seenOf_seg, hseen, hk0], by simp [seenOf_seg, hseen]⟩
        cases hq
        exact hpost


/-! ### Round 31 (§53): the DL-85 memory field, as a frame of the thread's local cells

`SimRelT` (§37) carries no memory, and its shape stays, so the memory field the DL-85 barrier
needs is a frame theorem on runs instead of a relation field. `step_localCell_frame`: a step
leaves a thread-local cell `q` of thread `(c, ·, t)` as it was when the step's segment, if any,
has sound footprints (`FootprintSound`, a named premise: `SoundLaunch` is not stated for this
launch) and, for the owner, does not write `q`; when the owner's fired events are block-barrier
halves (`SyncOnly`); and when no transfer is pending (`LocalKeepStep`). Other threads cannot
write `q` (`accessibleAt_local`). `run_localCell_frame` extends it to every run under an
invariant. `genK22C_expertBarrier_segMem`: the expert-CTA thread's first segment ends in the
expert segment's end frame `g2`'s memory. `genK22C_expBarrier_rangeCells` derives the premises
`hmb`/`hme` of `genK22C_expRed_post_fp` from these. -/

/-- Only a thread `(c, ·, t)` may access a cell of local space `.local c t`. -/
theorem accessibleAt_local {symm : VeriTile.Triton.RegionName → Bool} {a : Agent} {q : Addr}
    {c : Cta} {t : Nat} (hq : q.space = .local c t) (h : AccessibleAt symm a q) :
    ∃ g, a = .thread c g t := by
  have h1 := h.1
  rw [hq] at h1
  cases a <;> simp only [Accessible] at h1
  obtain ⟨rfl, rfl⟩ := h1
  exact ⟨_, rfl⟩

/-- UNSIGNED helper (round 31). An event that changes no memory cell: a bump on a counter that is
not a memory word, or a wait (the block-barrier halves, `SyncCut.half`). -/
def SyncOnly (ev : Event) : Prop :=
  (∃ b, ev = .bump b ∧ ∀ p, b.counter ≠ .word p) ∨ ∃ c cmp n md, ev = .wait c cmp n md

theorem half_syncOnly (c : Cta) (threads k : Nat) : SyncOnly (SyncCut.half c threads k) := by
  unfold SyncCut.half; split
  · exact .inl ⟨_, rfl, fun p h => by simp [SyncCut.phaseObject] at h⟩
  · exact .inr ⟨_, _, _, _, rfl⟩

/-- A fired event leaves a cell of local space `.local c t` as it was, unless its actor is a
thread `(c, ·, t)` and it is not `SyncOnly`. -/
theorem fire_localCell_frame {P : Type} {l : Launch P} {s : Machine} {x : Emission}
    {mem : DistState} {pending : List Outstanding} {v : Option VeriTile.Triton.MemCell}
    (hf : Fire l s x mem pending v) (hacc : x.event.AccessibleBy l.symm x.actor) {q : Addr}
    {c : Cta} {t : Nat} (hq : q.space = .local c t)
    (hx : (∀ g, x.actor ≠ .thread c g t) ∨ SyncOnly x.event) : mem.cell q = s.mem.cell q := by
  have hne : ∀ p kind mode, (kind, p, mode) ∈ x.event.accesses → (∀ g, x.actor ≠ .thread c g t) →
      q ≠ p := by
    rintro p kind mode hm hx' rfl
    obtain ⟨g, hg⟩ := accessibleAt_local hq (hacc kind q mode hm)
    exact hx' g hg
  cases hf with
  | load => rfl
  | store a p m v =>
    refine l.cells.read_other s.mem p q v (hne p .store m (List.mem_singleton_self _) ?_)
    rcases hx with hx | (⟨b, hb, -⟩ | ⟨_, _, _, _, hw⟩)
    · exact hx
    · cases hb
    · cases hw
  | update a p m f =>
    refine l.cells.read_other s.mem p q _ (hne p .update m (List.mem_singleton_self _) ?_)
    rcases hx with hx | (⟨b, hb, -⟩ | ⟨_, _, _, _, hw⟩)
    · exact hx
    · cases hb
    · cases hw
  | fence => rfl
  | wait => rfl
  | bump a b old _ =>
    obtain ⟨cnt, op, amt, md⟩ := b
    cases cnt with
    | word p =>
      refine l.cells.read_other s.mem p q _ (hne p op.kind md (List.mem_singleton_self _) ?_)
      rcases hx with hx | (⟨b', hb, hw⟩ | ⟨_, _, _, _, hw⟩)
      · exact hx
      · cases hb; exact absurd rfl (hw p)
      · cases hw
    | phase => rfl
    | rendezvous => rfl
    | delivered => rfl
  | discardAdd a p n m old _ =>
    refine l.cells.read_other s.mem p q _ (hne p _ m (List.mem_singleton_self _) ?_)
    rcases hx with hx | (⟨b, hb, hw⟩ | ⟨_, _, _, _, hw⟩)
    · exact hx
    · cases hb; exact absurd rfl (hw p)
    · cases hw
  | initiate => rfl

theorem fireGroup_localCell_frame {P : Type} {l : Launch P} {b : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (h : FireGroup l b s es final vs) {q : Addr} {c : Cta} {t : Nat} (hq : q.space = .local c t)
    (hx : ∀ x ∈ es, (∀ g, x.actor ≠ .thread c g t) ∨ SyncOnly x.event) :
    final.mem.cell q = s.mem.cell q := by
  induction h with
  | nil => rfl
  | cons access _ _ fire _ ih =>
    rw [ih (fun x hx' => hx x (List.mem_cons_of_mem _ hx'))]
    exact fire_localCell_frame fire access hq (hx _ List.mem_cons_self)

/-- UNSIGNED helper (round 31). The conditions under which a step by choice `ch` from `x` keeps
the local cell `q` of thread `(c, ·, t)`: no pending transfer; a stepping segment has sound
footprints and, if it is the owner's, does not write `q`; the owner fires only `SyncOnly`
events; every other stepping agent is a thread. -/
def LocalKeepStep {P : Type} (l : Launch P) (c : Cta) (t : Nat) (q : Addr) (x : Config P)
    (ch : Choice) : Prop :=
  x.pending = [] ∧
    (∀ a pc, ch = .agent a → x.pc a = some (.ready pc) →
      ((l.program a).segment pc).FootprintSound ∧
        ((∃ g, a = .thread c g t) → q ∉ ((l.program a).segment pc).writes x.mem)) ∧
    (∀ a hd tl k, ch = .agent a → x.pc a = some (.waiting hd tl k) → (∃ g, a = .thread c g t) →
      ∀ e ∈ hd :: tl, SyncOnly e.event) ∧
    (∀ a, ch = .agent a → ¬ (∃ g, a = .thread c g t) → ∃ c' g' t', a = .thread c' g' t')

/-- UNSIGNED helper (round 31). **The memory field, one step.** -/
theorem step_localCell_frame {P : Type} {l : Launch P} {x y : Config P} {ch : Choice}
    (h : step l x ch y) {c : Cta} {t : Nat} {q : Addr} (hq : q.space = .local c t)
    (hK : LocalKeepStep l c t q x ch) : y.mem.cell q = x.mem.cell q := by
  obtain ⟨hpend, hseg, hown, hthr⟩ := hK
  cases h with
  | @segment a pc seg mem atPC code owner access success =>
    obtain ⟨hfs, hw⟩ := hseg a pc rfl atPC
    subst code
    refine hfs.frame _ _ success q (fun hm => ?_)
    by_cases ho : ∃ g, a = .thread c g t
    · exact hw ho hm
    · obtain ⟨g, hg⟩ := accessibleAt_local hq (access q (Or.inr hm)).1
      exact ho ⟨g, hg⟩
  | @fire a hd tl k final values atPC owned events =>
    refine fireGroup_localCell_frame events hq (fun e he => ?_)
    by_cases ho : ∃ g, a = .thread c g t
    · exact .inr (hown a hd tl k rfl atPC ho e he)
    · obtain ⟨c', g', t', rfl⟩ := hthr _ rfl ho
      have hw := owned e he
      simp only [Agent.within] at hw
      exact .inl (fun g hg => ho ⟨g, by rw [← hw, hg]⟩)
  | deliver outstanding => rw [hpend] at outstanding; simp at outstanding

/-- UNSIGNED helper (round 31). **The memory field along a run**, under an invariant `I` that
gives `LocalKeepStep` at every state. -/
theorem run_localCell_frame {P : Type} {l : Launch P} {I : Config P → Prop} {c : Cta} {t : Nat}
    {q : Addr} (hq : q.space = .local c t) (hI : ∀ x ch y, I x → step l x ch y → I y)
    (hK : ∀ x ch y, I x → step l x ch y → LocalKeepStep l c t q x ch) {s u : Config P}
    {cs : Schedule} (r : Run l s cs u) (h0 : I s) : u.mem.cell q = s.mem.cell q := by
  induction r with
  | nil => rfl
  | cons st _ ih => rw [ih (hI _ _ _ h0 st), step_localCell_frame st hq (hK _ _ _ h0 st)]

/-- UNSIGNED helper (round 31). **The head and the expert segment walk to `g2`**, the expert
counterpart of `genK22C_clearBarrier_walkRun`: the nested walk of the start cursor runs `DL:78–101`
from `p.frame σ` to `g2` and returns the DL-85 expert barrier with the rest of the body. -/
theorem genK22C_expertBarrier_walkRun (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) {c : Cta} {g t : Nat}
    {tx : Nat} (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : ctx.agent = .thread c g t)
    (σ : DistState) {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx ctx ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run (p.frame σ) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run g1 = .ok g2)
    (hn : SyncCut.threadsOf g2.names = .ok 256) (hk : SyncCut.phaseOf g2.names = .ok 0) :
    (Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).run
        (p.frame σ) =
      .ok (g2, barrier :: ((armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9)) := by
  obtain ⟨-, -, -, -, -, -, hsite⟩ := genK22C_expertArm_split cfg clearCfg h he hr
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22LowBody_nested cfg clearCfg h he tx
  let rest := (armOf (dl95C cfg clearCfg)).drop 2 ++ (genBodyC cfg clearCfg).drop 9
  have hres : (Nested.resume p (barrier :: rest)).rest = Cursor.syncThreads :: rest := by
    show (barrier :: rest).dropWhile (fun x => !Cursor.site p.signals x) = _
    rw [hsig]
    exact (takeWhile_site [] _ _ rfl hsite).2
  have hk0 : SyncCut.phaseOf g2.names = .ok (2 * 0) := hk
  obtain ⟨k1, hk1, -⟩ := Cursor.syncThreads_round (p := Nested.resume p (barrier :: rest))
    (layout := layout) hag (by simp [Nested.resume, hterm]) hres hn hk0
  have hw : Nested.walk ctx layout p (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan) =
      .seq (LocalWord.writeback ctx p.pending)
        (Nested.walkL ctx p.signals (Nested.check ctx layout p) p.todo []
          (.leaf (Nested.check ctx layout p []) [])
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) := by
    unfold Nested.walk
    rw [if_pos hnest]
  have hwalk := genK22C_expertBarrier_walk cfg clearCfg h he hr ctx (Nested.check ctx layout p)
    (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)
    (.leaf (Nested.check ctx layout p []) []) _ _ (k22LowBody_split cfg clearCfg tx)
    (k22LowBody_head_free cfg clearCfg tx) h1 hg1 h2
  have hchk : Nested.check ctx layout p (barrier :: rest) g2 = .ok () := by
    simp only [Nested.check, hk1]
    rfl
  rw [hw]
  simp only [Walk.seq, hpend, LocalWord.writeback, Fx.ok]
  have hb1 : ∀ (x : Expr.Frame) (k : Expr.Frame → Except String (Expr.Frame × List Statement)),
      (Except.ok x >>= k) = k x := fun _ _ => rfl
  rw [hb1, htodo, hsig]
  erw [hwalk]
  simp only [Functor.map, Except.map]
  erw [hchk]

/-- UNSIGNED helper (round 31). **The expert segment's memory in the run configuration**, the
expert counterpart of `genK22C_clearBarrier_segMem`: every step of an expert-CTA thread from its
start cursor ends in a configuration whose memory is the expert segment's end frame `g2`'s. -/
theorem genK22C_expertBarrier_segMem (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    {s u : Config (Except String Cursor)} {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) {c : Cta} {g t tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : a.worker.agent = .thread c g t)
    {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hn : SyncCut.threadsOf g2.names = .ok 256) (hk : SyncCut.phaseOf g2.names = .ok 0)
    (hst : step (genLaunchC env σL threads cfg clearCfg) s (.agent a.threadAgent) u) :
    u.mem = g2.memory := by
  cases hst with
  | segment atPC code owner access success =>
    rw [hpc] at atPC
    cases atPC
    subst code
    have hw := genK22C_expertBarrier_walkRun cfg clearCfg h he hr a.worker a.signalRegion p htodo hsig
      hpend hterm hag s.mem h1 hg1 h2 hn hk
    rw [(genLaunchC_program_nested hth
      (.inl (by rw [hsig, htodo]; exact k22LowBody_noLoopHide cfg clearCfg tx))).1] at success
    simp only [Nested.program, Fx.segment, Walk.fx] at success
    change (Prod.fst <$> (Nested.walk a.worker a.signalRegion p _).run (p.frame s.mem)).toOption.map
      (·.memory) = _ at success
    rw [hw] at success
    simp only [Functor.map, Except.map, Except.toOption, Option.map_some, Option.some.injEq] at success
    exact success.symm
  | fire atPC => rw [hpc] at atPC; cases atPC

/-- UNSIGNED helper (round 31). **`hmb`/`hme` of `genK22C_expRed_post_fp`, from the memory
field.** For an expert-CTA thread `a` whose first step from its start cursor `p` (in `s`) ends in
`u`, and every run from `u` to `v` along which an invariant `I` gives `LocalKeepStep` at the two
range cells (`hK`), the range cells of `v.mem` are the head run's end frame `g1`'s, provided the
expert segment `DL:96–101` does not write them (`hnw`). So `v.mem` meets `hmb` and `hme` with
`σ' := v.mem`. The premises `hK` (in particular the `FootprintSound` of every other thread's
segment) and `hnw` stay named. -/
theorem genK22C_expBarrier_rangeCells (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    (ha : AllocsScoped a.worker) {s u v : Config (Except String Cursor)} {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) {c : Cta} {g t tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : a.worker.agent = .thread c g t)
    {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hn : SyncCut.threadsOf g2.names = .ok 256) (hk : SyncCut.phaseOf g2.names = .ok 0)
    (hst : step (genLaunchC env σL threads cfg clearCfg) s (.agent a.threadAgent) u)
    {I : Config (Except String Cursor) → Prop} {cs : Schedule}
    (r : Run (genLaunchC env σL threads cfg clearCfg) u cs v)
    (hI : ∀ x ch y, I x → step (genLaunchC env σL threads cfg clearCfg) x ch y → I y) (h0 : I u)
    (hK : ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) → ∀ x ch y, I x →
      step (genLaunchC env σL threads cfg clearCfg) x ch y → LocalKeepStep (genLaunchC env σL threads cfg clearCfg) a.worker.cta (a.worker.tid.getD 0)
        { (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } x ch)
    (hnw : ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) →
      { (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } ∉
        (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes g1) :
    ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) →
      v.mem.cell { (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } =
        g1.memory.cell
          { (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } := by
  intro n hn'
  have hu := genK22C_expertBarrier_segMem env σL threads cfg clearCfg h he hr hth hpc htodo hsig
    hpend hterm hag h1 hg1 h2 hn hk hst
  rw [run_localCell_frame rfl hI (hK n hn') r h0, hu]
  exact (stmtsFx_sound_lib a.worker (contractsSoundAt_threadLibraryAt a.worker k22Plan) ha
    _).frame _ _ h2 _ (hnw n hn')


/-- A range cell is outside the expert segment's cell-exact write set `k22ExpWx` when the counts
buffer is shared and `expert_idx` has its own storage. -/
theorem k22Range_not_expWx (c : Worker) {rsh : Expr.Region} {tx : Nat} {bv ev : Int} {cta : Cta}
    (hrsh : rsh.base.space = .shared cta) {n : Name} (hs : c.storage `expert_idx ≠ c.storage n) :
    { (k22Var c n).base with offset := (k22Var c n).base.offset + 0 } ∉ k22ExpWx c rsh tx bv ev := by
  rintro (hm | ⟨e, -, he⟩)
  · have h2 := hm.2
    simp only [k22Var] at h2
    injection h2 with h2
    exact hs h2.symm
  · have h1 := congrArg Addr.space he
    simp only [rowCell, hrsh] at h1
    simp [k22Var, Allocation.addr, AllocForm.space] at h1

/-- UNSIGNED helper (round 31). **The premise `hnw` of `genK22C_expBarrier_rangeCells`**: under
the expert segment's loop frame (`genK22_expSeg_fp`), `DL:96–101` does not write a range cell. -/
theorem genK22_expSeg_noRangeWrite (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {c : Worker} {L : LayoutParams} {rank : Rank} {tx : Nat} {g1 : Expr.Frame} {bv ev : Int}
    {rsh : Expr.Region} (H : K22ExpLoopFrame c L rank tx g1 bv ev rsh) (hloc : K22ExpLocal g1)
    (ha : AllocsScoped c) {cta : Cta} (hrsh : rsh.base.space = .shared cta) {n : Name}
    (hs : c.storage `expert_idx ≠ c.storage n) :
    { (k22Var c n).base with offset := (k22Var c n).base.offset + 0 } ∉
      (stmtsFx c ((armOf (dl95C cfg clearCfg)).take 1)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes g1 :=
  fun hm => k22Range_not_expWx c hrsh hs
    ((genK22_expSeg_fp cfg clearCfg (plan := k22Plan) H hloc ha (σ := g1.memory)
      (fun _ _ => rfl)).1 hm)

/-- The launch worker's storage separates `expert_idx` from both range scalars. -/
theorem k22Worker_storage_range (a : ScaleArgs) (n : Name)
    (hn : n = `expert_begin_idx ∨ n = `expert_end_idx) :
    a.worker.storage `expert_idx ≠ a.worker.storage n := by
  rcases hn with rfl | rfl
  · show (`expert_idx : Name).toString ≠ (`expert_begin_idx : Name).toString
    exact DSL.atomicName_toString_ne
  · show (`expert_idx : Name).toString ≠ (`expert_end_idx : Name).toString
    exact DSL.atomicName_toString_ne


/-! ### Round 32 (§54): the hand phase-0 count and the return of the DL-85 expert barrier
(coordinator decision, tier A: a run-level count lemma, no count field)

`genK22C_handPhase0_count`: on a pair related by `K22SimRel`, the hand count of `.phase c 0` of an
expert CTA is at least the generated count of the block phase object, when the environment starts
that object at 0 (`hinit`, named). The proof counts bumps along the history relation
(`histRel_k22_bumps`): every generated event is a block-barrier half (`OccSim`), and every arrival
of the expert CTA's threads stands for one hand arrival on phase 0 (`EventSim` at half 0); every
hand phase bump adds 1 (`k22_soundLaunch`, M2's roster discipline). `k22Launch_waiting`: every
waiting hand cursor of a reachable configuration is a group of `k22Next`, so the hand wait on
phase 0 is the `.expBarWait` wait and returns to `afterWaitPC` (`k22Next_wait_phase0`).
`k22Launch_waitFire`: such a wait fires once the count meets its threshold (from `k22_noFault`).
`genK22C_expReturn_localStep` joins them: the return of the DL-85 expert barrier steps both
threads, and the pair lands in `CurSim.afterExpBarrier` at count 2. `Cursor.cut_mid_resume`
gives the resumed cursor's fields for the cut of a `betweenHalves` cursor. -/

/-- Whether a trace entry bumps counter `c0`. -/
def bumpOnB (c0 : Counter) (y : Agent × Event) : Bool :=
  match y.2.bump? with
  | some b => decide (b.counter = c0)
  | none => Bool.false

/-- UNSIGNED helper (round 32). The number of bumps of counter `c0` in the trace `tr`. -/
def bumpsOn (c0 : Counter) (tr : Trace) : Nat :=
  tr.countP (bumpOnB c0)

theorem bumpsOn_append (c0 : Counter) (t₁ t₂ : Trace) :
    bumpsOn c0 (t₁ ++ t₂) = bumpsOn c0 t₁ + bumpsOn c0 t₂ := List.countP_append ..

/-- A counter each of whose bumps in `tr` adds 1 holds its initial value plus its bump count. -/
theorem counterValue_unitBumps {init : Counter → Nat} {c0 : Counter} {tr : Trace}
    (h : ∀ y ∈ tr, ∀ b, y.2.bump? = some b → b.counter = c0 → b.op = .add ∧ b.amount = 1) :
    Counter.value init tr c0 = init c0 + bumpsOn c0 tr := by
  induction tr using List.reverseRecOn with
  | nil => simp [Counter.value, bumpsOn]
  | append_singleton tr y ih =>
    have hIH := ih (fun z hz => h z (List.mem_append_left _ hz))
    have hStep : Counter.value init (tr ++ [y]) c0 = Counter.value init tr c0 +
        (if bumpOnB c0 y = Bool.true then 1 else 0) := by
      simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
      unfold bumpOnB
      cases hb : y.2.bump? with
      | none => simp
      | some b =>
        by_cases hc : b.counter = c0
        · obtain ⟨hop, hamt⟩ := h y (by simp) b hb hc
          simp [hc, hop, hamt, SignalOp.apply]
        · simp [hc]
    rw [hStep, hIH]
    simp only [bumpsOn, List.countP_append, List.countP_singleton]
    omega

/-- The only bump of a block-barrier half is the arrival's `add 1` on the phase object. -/
theorem half_bump {c : Cta} {threads k : Nat} {b : Bump}
    (h : (SyncCut.half c threads k).bump? = some b) :
    k % 2 = 0 ∧ b = ⟨SyncCut.phaseObject c threads, .add, 1, .atomic .cta .release⟩ := by
  unfold SyncCut.half at h
  split at h
  · simp only [Event.bump?, Option.some.injEq] at h
    exact ⟨by assumption, h.symm⟩
  · simp [Event.bump?] at h

/-- UNSIGNED helper (round 32). **The generated block-barrier bumps of an expert CTA against the
hand phase-0 bumps.** Along `HistRel (K22Occ L rank)`, every bump of the block phase object of
expert CTA `bx` in the generated occurrences adds 1, and there are at most as many as hand bumps
of `.phase c 0` in the related blocks: each generated arrival of `bx`'s threads stands for one
hand arrival (`EventSim` at half `0`), since `k22J L bx = 0` leaves no clear barrier. -/
theorem histRel_k22_bumps (L : LayoutParams) (rank : Rank) {bx : Nat} (hsm : bx < L.smBegin) :
    ∀ {pre xs : List Occurrence} {bs : List (List Occurrence)}, HistRel (K22Occ L rank) pre xs bs →
      (∀ y ∈ xs.filterMap Occurrence.event?, ∀ b, y.2.bump? = some b →
        b.counter = SyncCut.phaseObject (Layout.layoutCta rank bx) 256 →
          b.op = .add ∧ b.amount = 1) ∧
      bumpsOn (SyncCut.phaseObject (Layout.layoutCta rank bx) 256)
          (xs.filterMap Occurrence.event?) ≤
        bumpsOn (.phase (Layout.layoutCta rank bx) 0) (bs.flatten.filterMap Occurrence.event?)
  | _, [], [], _ => by simp [bumpsOn]
  | _, [], _ :: _, h => h.elim
  | _, _ :: _, [], h => h.elim
  | pre, x :: xs, b :: bs, ⟨hx, hr⟩ => by
    obtain ⟨ih1, ih2⟩ := histRel_k22_bumps L rank hsm hr
    obtain ⟨bx', g, tx, hpx, hocc⟩ := hx
    have hk0 : k22J L bx = 0 := by simp [k22J, hsm]
    have key : (∀ y ∈ [x].filterMap Occurrence.event?, ∀ bb, y.2.bump? = some bb →
          bb.counter = SyncCut.phaseObject (Layout.layoutCta rank bx) 256 →
            bb.op = .add ∧ bb.amount = 1) ∧
        bumpsOn (SyncCut.phaseObject (Layout.layoutCta rank bx) 256)
            ([x].filterMap Occurrence.event?) ≤
          bumpsOn (.phase (Layout.layoutCta rank bx) 0) (b.filterMap Occurrence.event?) := by
      cases x with
      | segment a R W => simp [Occurrence.event?, bumpsOn]
      | delivered => simp [Occurrence.program?] at hpx
      | issued a e =>
        have hall : ∃ k, e.event = SyncCut.half (Layout.layoutCta rank bx') 256 k := by
          rcases hocc with ⟨-, k, -, hk⟩ | ⟨e', -, -, k, -, hk, -⟩
          · exact ⟨k, hk⟩
          · exact ⟨k, hk⟩
        obtain ⟨k, hk⟩ := hall
        refine ⟨?_, ?_⟩
        · intro y hy bb hb _
          simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
            List.mem_singleton] at hy
          subst hy
          rw [hk] at hb
          obtain ⟨-, rfl⟩ := half_bump hb
          exact ⟨rfl, rfl⟩
        · simp only [List.filterMap_cons, Occurrence.event?, List.filterMap_nil, bumpsOn,
            List.countP_singleton]
          by_cases hc : bumpOnB (SyncCut.phaseObject (Layout.layoutCta rank bx) 256)
              (e.actor, e.event) = Bool.true
          · rw [if_pos hc]
            have hc' := hc
            simp only [bumpOnB] at hc'
            rw [hk] at hc'
            split at hc'
            · rename_i bb hbb
              obtain ⟨-, rfl⟩ := half_bump hbb
              simp [SyncCut.phaseObject, Layout.layoutCta] at hc'
              subst hc'
              rcases hocc with ⟨-, k', hk', -⟩ | ⟨e', rfl, -, k', -, hk', hhand⟩
              · have := hk0; omega
              · have hbb' : (SyncCut.half (Layout.layoutCta rank bx') 256 k').bump? =
                    some ⟨SyncCut.phaseObject (Layout.layoutCta rank bx') 256, .add, 1,
                      .atomic .cta .release⟩ := by
                  rw [← hk', hk]; exact hbb
                rw [if_pos (half_bump hbb').1, hk0] at hhand
                simp [hhand, bumpOnB, Event.bump?]
            · cases hc'
          · simp [hc]
    have e1 : (x :: xs).filterMap Occurrence.event? =
        [x].filterMap Occurrence.event? ++ xs.filterMap Occurrence.event? := by
      rw [← List.filterMap_append]; rfl
    rw [e1, List.flatten_cons, List.filterMap_append, bumpsOn_append, bumpsOn_append]
    refine ⟨fun y hy => ?_, by omega⟩
    rcases List.mem_append.1 hy with hy | hy
    · exact key.1 y hy
    · exact ih1 y hy

/-- The hand history's events have the hand history's trace. -/
theorem handEvents_trace (h : List Occurrence) :
    (handEvents h).filterMap Occurrence.event? = h.filterMap Occurrence.event? := by
  unfold handEvents
  induction h with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | segment a R W => rw [List.filter_cons_of_neg (by simp [occIsSeg]), ih]; rfl
    | issued a e =>
      rw [List.filter_cons_of_pos (by simp [occIsSeg])]
      show (e.actor, e.event) :: _ = (e.actor, e.event) :: _
      rw [ih]
    | delivered a t n =>
      rw [List.filter_cons_of_pos (by simp [occIsSeg])]
      show (a, Event.complete t) :: _ = (a, Event.complete t) :: _
      rw [ih]

/-- Every bump of a phase counter in a reachable hand trace adds 1 (M2's roster discipline,
`k22_soundLaunch`). -/
theorem k22Launch_phase_unit (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    (c : Cta) (i : Nat) :
    ∀ y ∈ u.trace, ∀ b, y.2.bump? = some b → b.counter = .phase c i →
      b.op = .add ∧ b.amount = 1 := by
  intro y hy b hb hc
  obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hy
  obtain ⟨members, m, -, -, -, -, hbeq, -⟩ :=
    ((Layout.k22_soundLaunch L rank cfg).rosters initH cs u hRun pre y post hsplit (.phase c i)
      trivial).1 b hb hc
  rw [hbeq]
  exact ⟨rfl, rfl⟩

/-- UNSIGNED helper (round 32, coordinator decision tier A: a run-level count lemma, no count
field). **The hand phase-0 count of an expert CTA is at least the generated block-barrier
count.** On a pair related by `K22SimRel`, when the generated launch starts the block phase object
of expert CTA `bx` at 0 (`hinit`, a named premise on the environment), the hand count of
`.phase c 0` is at least the generated count of that phase object. -/
theorem genK22C_handPhase0_count (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {s : Config (Except String Cursor)}
    {u : Config K22PC} (hR : K22SimRel cfg clearCfg L rank initH s u) {bx : Nat}
    (hsm : bx < L.smBegin)
    (hinit : (genLaunchC env σ threads cfg clearCfg).initialCount
      (SyncCut.phaseObject (Layout.layoutCta rank bx) 256) = 0) :
    Counter.value (genLaunchC env σ threads cfg clearCfg).initialCount s.trace
        (SyncCut.phaseObject (Layout.layoutCta rank bx) 256) ≤
      Counter.value (Layout.k22Launch L rank {}).initialCount u.trace
        (.phase (Layout.layoutCta rank bx) 0) := by
  obtain ⟨cs, hRun⟩ := hR.handRun
  obtain ⟨bs, hb, hrel⟩ := hR.histSim
  obtain ⟨h1, h2⟩ := histRel_k22_bumps L rank hsm hrel
  rw [counterValue_unitBumps (tr := s.trace) h1,
    counterValue_unitBumps (k22Launch_phase_unit L rank {} initH hRun _ 0), hinit]
  have h0 : (Layout.k22Launch L rank {}).initialCount (.phase (Layout.layoutCta rank bx) 0) = 0 :=
    rfl
  rw [h0]
  show _ ≤ 0 + bumpsOn _ (u.history.filterMap Occurrence.event?)
  rw [← handEvents_trace, hb]
  exact Nat.add_le_add_left h2 0


/-- UNSIGNED helper (round 32). **Every waiting hand cursor is a cursor of `k22Next`.** In a
reachable configuration of the hand launch, a waiting thread is a K22 thread `(bx, tx)` whose
cursor is the emitted group of `k22Next` at some PC. -/
theorem k22Launch_waiting (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    {a : Agent} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → K22PC}
    (hpc : u.pc a = some (.waiting h t k)) :
    ∃ bx tx pc, a = Layout.layoutThread rank bx tx ∧
      Layout.k22Next L rank cfg bx tx pc = .emitGroup h t k := by
  suffices H : ∀ {s : Config K22PC} {cs : Schedule} {u : Config K22PC},
      Run (Layout.k22Launch L rank cfg) s cs u →
      (∀ a h t k, s.pc a = some (.waiting h t k) → ∃ bx tx pc, a = Layout.layoutThread rank bx tx ∧
        Layout.k22Next L rank cfg bx tx pc = .emitGroup h t k) →
      ∀ a h t k, u.pc a = some (.waiting h t k) → ∃ bx tx pc, a = Layout.layoutThread rank bx tx ∧
        Layout.k22Next L rank cfg bx tx pc = .emitGroup h t k from
    H hRun (fun a h t k hp => by
      simp only [Launch.initial] at hp
      cases hs : (Layout.k22Launch L rank cfg).start a <;> simp [hs] at hp) a h t k hpc
  intro s cs u r
  induction r with
  | nil => exact id
  | @cons s0 s1 u0 c0 cs0 st _ ih =>
    intro hs
    apply ih
    intro a h t k hp
    cases st with
    | @segment a' pc seg mem atPC code owner access success =>
      by_cases hab : a = a'
      · subst hab
        simp only [Function.update_self] at hp
        simp only [Layout.k22Launch] at hp
        split at hp
        · split at hp
          · rename_i r bx tx _ hif
            cases hn : Layout.k22Next L rank cfg bx tx pc with
            | finish => simp [hn, Next.cursor] at hp
            | emitGroup h' t' k' =>
              simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hp
              obtain ⟨rfl, rfl, rfl⟩ := hp
              obtain ⟨rfl, -, -⟩ := hif
              exact ⟨bx, tx, pc, rfl, hn⟩
          · simp [Next.cursor] at hp
        · simp [Next.cursor] at hp
      · simp only [Function.update_of_ne hab] at hp
        exact hs a h t k hp
    | @fire a' h' t' k' final values atPC owned events =>
      by_cases hab : a = a'
      · subst hab
        simp at hp
      · simp only [Function.update_of_ne hab] at hp
        exact hs a h t k hp
    | deliver => exact hs a h t k hp

/-- The `k22Next` group that waits on phase 0 of an expert CTA is the `.expBarWait` wait, which
returns to `afterWaitPC`. -/
theorem k22Next_wait_phase0 {L : LayoutParams} {rank : Rank} {cfg : K22BarrierCfg} {bx tx : Nat}
    {pc : K22PC} {h : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → K22PC} (hsm : bx < L.smBegin)
    (hn : Layout.k22Next L rank cfg bx tx pc = .emitGroup h t k) {n : Nat} {md : Dist.Mode}
    (hev : h.event = .wait (.phase (Layout.layoutCta rank bx) 0) .ge n md) :
    h = ⟨Layout.layoutThread rank bx tx, .wait (.phase (Layout.layoutCta rank bx) 0) .ge
      (1 * L.threads) (.atomic .cta .acquire), .noValue⟩ ∧ t = [] ∧
      k = fun _ => afterWaitPC L bx tx := by
  cases pc with
  | expBarWait =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨rfl, rfl, by funext _; simp [afterWaitPC, hsm]⟩
  | rankTokStore i col =>
    simp only [Layout.k22Next] at hn
    split at hn
    · simp only [Next.emitGroup.injEq] at hn
      obtain ⟨rfl, -, -⟩ := hn
      simp at hev
    · cases hn
  | done => simp [Layout.k22Next] at hn
  | _ =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, -, -⟩ := hn
    simp at hev

/-- UNSIGNED helper (round 32). **A hand wait on a phase counter fires** from every reachable
configuration with no pending transfer when the count meets the threshold. -/
theorem k22Launch_waitFire (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    (hpend : u.pending = []) {a : Agent} {c : Cta} {i n : Nat} {md : Dist.Mode}
    {k : List (Option VeriTile.Triton.MemCell) → K22PC}
    (hpc : u.pc a = some (.waiting ⟨a, .wait (.phase c i) .ge n md, .noValue⟩ [] k))
    (hen : n ≤ Counter.value (Layout.k22Launch L rank cfg).initialCount u.trace (.phase c i)) :
    ∃ u', step (Layout.k22Launch L rank cfg) u (.agent a) u' ∧
      u'.history = u.history ++ [.issued a ⟨a, .wait (.phase c i) .ge n md, .noValue⟩] ∧
      (∃ vs, u'.pc = Function.update u.pc a (some (.ready (k vs)))) ∧ u'.pending = [] := by
  have hex : ∃ u', step (Layout.k22Launch L rank cfg) u (.agent a) u' := by
    by_contra hne
    refine Layout.k22_noFault L rank cfg initH cs u hRun (.inl ⟨a, _, hpc, hne, ?_⟩)
    rintro ⟨-, pre, x, post, mid, vs, heq, hfg, hbm⟩
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at heq
      obtain ⟨rfl, -⟩ := heq
      cases hfg
      obtain ⟨-, -, hb⟩ := hbm
      rcases hb with (⟨old, ho, -⟩ | ⟨-, old, ho, -⟩) | ⟨_, _, _, _, actual, -, hw, hrd, hno⟩
      · rw [hpend] at ho; cases ho
      · rw [hpend] at ho; cases ho
      · simp only [Event.wait.injEq] at hw
        obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
        simp only [Machine.count?, Option.some.injEq] at hrd
        subst hrd
        exact hno hen
    | cons y pre => simp at heq
  obtain ⟨u', hst⟩ := hex
  refine ⟨u', hst, ?_⟩
  cases hst with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | fire atPC owned events =>
    rw [hpc] at atPC
    cases atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases fire
      cases rest
      exact ⟨rfl, ⟨_, rfl⟩, hpend⟩

/-- UNSIGNED helper (round 32). **The return of the DL-85 expert barrier** (discharges `LocalStep`
at `CurSim.atBarrier` on half 1 of an expert CTA). A generated thread of expert CTA `bx` waiting
at the return `SyncCut.half c 256 1`, whose hand thread waits on phase 0 with threshold `1 · 256`,
fires the return; the generated count has reached 256, so by `genK22C_handPhase0_count` the hand
count has too, and the hand wait fires (`k22Launch_waitFire`), returning to `afterWaitPC`
(`k22Launch_waiting`, `k22Next_wait_phase0`). The two issued returns are an `OccSim` pair
(`EventSim` at half 1), and the thread's `CurSim` becomes `afterExpBarrier` at the resumed cursor,
whose fields `hkont` gives (`Cursor.cut_mid_resume` discharges it for the cut of a
`betweenHalves` cursor). `hinit` (the environment starts the block phase object at 0) is a named
premise. -/
theorem genK22C_expReturn_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {s s' : Config (Except String Cursor)}
    {u : Config K22PC} {bx tx : Nat} {e e' : Emission}
    {gk : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {hk : List (Option VeriTile.Triton.MemCell) → K22PC}
    (hR : K22SimRel cfg clearCfg L rank initH s u) (hsm : bx < L.smBegin) (h256 : L.threads = 256)
    (hinit : (genLaunchC env σ threads cfg clearCfg).initialCount
      (SyncCut.phaseObject (Layout.layoutCta rank bx) 256) = 0)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.waiting e [] gk))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.waiting e' [] hk))
    (he : e.event = SyncCut.half (Layout.layoutCta rank bx) 256 1)
    (he' : e'.event = .wait (.phase (Layout.layoutCta rank bx) 0) .ge (1 * 256)
      (.atomic .cta .acquire))
    (hseen : seenOf s.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 1)
    (hkont : ∀ vs, ∃ p, gk vs = .ok p ∧ p.pending = none ∧ p.terminal = none ∧
      SyncCut.phaseOf p.names = .ok 2)
    (hst : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have hk0 : k22J L bx = 0 := by simp [k22J, hsm]
  obtain ⟨cs0, hRun0⟩ := hR.handRun
  obtain ⟨bx', tx', pc, hag, hnx⟩ := k22Launch_waiting L rank {} initH hRun0 hhand
  simp [Layout.layoutThread, Layout.layoutCta] at hag
  obtain ⟨rfl, rfl⟩ := hag
  obtain ⟨rfl, -, rfl⟩ := k22Next_wait_phase0 hsm hnx he'
  have hw1 : SyncCut.half (Layout.layoutCta rank bx) 256 1 =
      .wait (SyncCut.phaseObject (Layout.layoutCta rank bx) 256) .ge 256 (.atomic .cta .acquire) := by
    simp [SyncCut.half]
  have hpost0 : ∀ vs p, gk vs = .ok p → K22PostPin cfg clearCfg p := by
    have hS := k22Seen_of_rel hR (bx := bx) (tx := tx) (by rw [hpc]; rfl)
    rw [hpc, hhand] at hS
    exact (hS.2.2.2.2.2.2 hk0).2.2.1 _ _ _ _ rfl rfl hseen
  cases hst with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | @fire _ h t k' final values atPC _ events =>
    rw [hpc] at atPC
    cases atPC
    have hsync : (∃ b, e.event = .bump b) ∨ ∃ c cmp n md, e.event = .wait c cmp n md := by
      rw [he]; exact half_sync _ _ _
    obtain ⟨hh, hp⟩ := fireGroup_single_sync hsync events
    have hgen : 256 ≤ Counter.value (genLaunchC env σ threads cfg clearCfg).initialCount s.trace
        (SyncCut.phaseObject (Layout.layoutCta rank bx) 256) := by
      obtain ⟨act, ev, dat⟩ := e
      simp only [hw1] at he
      subst he
      cases events with
      | cons _ _ _ fire _ =>
        cases fire with
        | wait _ _ _ _ _ old read enabled =>
          simp only [SyncCut.phaseObject, Machine.count?, Option.some.injEq] at read
          simp only [SyncCut.phaseObject]
          rw [read]
          exact enabled
    have hhc := le_trans hgen (genK22C_handPhase0_count env σ threads cfg clearCfg L rank initH hR
      hsm hinit)
    obtain ⟨uH, hstH, hhH, ⟨vsH, hpcH⟩, hpH⟩ := k22Launch_waitFire L rank {} initH hRun0 hR.pendU
      (a := Layout.layoutThread rank bx tx) hhand (by rw [h256]; simpa using hhc)
    obtain ⟨p, hp', hpe, hte, hph⟩ := hkont values
    have hpostP := hpost0 values p hp'
    have hn2 : seenOf final.history (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = 2 := by
      rw [hh, seenOf_append, hseen]; simp [seenOf, issuedBy]
    have hH : uH.pc (.thread (Layout.layoutCta rank bx) 0 tx) =
        some (.ready (afterWaitPC L bx tx)) := by
      rw [hpcH]; exact Function.update_self ..
    refine ⟨[.agent (Layout.layoutThread rank bx tx)], uH,
      [.issued (.thread (Layout.layoutCta rank bx) (tx / 32) tx) e],
      [[.issued (Layout.layoutThread rank bx tx) ⟨Layout.layoutThread rank bx tx,
        .wait (.phase (Layout.layoutCta rank bx) 0) .ge (1 * L.threads) (.atomic .cta .acquire),
        .noValue⟩]],
      .cons hstH (.nil _), (fun x hx => by rw [List.mem_singleton.1 hx]; rfl), hh,
      by simp [Occurrence.program?], ?_, ?_, ?_, hp.trans hR.pendG, hpH⟩
    · rw [hhH]; simp [handEvents, occIsSeg, Layout.layoutThread]
    · refine ⟨⟨bx, tx / 32, tx, rfl, Or.inr ⟨_, rfl, rfl, ?_⟩⟩, trivial⟩
      rw [hk0]
      exact ⟨1, rfl, he, by simp [h256]⟩
    · refine Or.inr ⟨bx, p.todo, rfl, ?_, ?_⟩
      · simp only [Function.update_self, hp', hH]
        exact .afterExpBarrier p hpe hte (by rw [hk0]; exact hph)
      · simp only [Function.update_self, hp', hH, hn2]
        refine ⟨fun _ _ hq => absurd hq.symm (k22StartPC_ne_after L bx tx),
          fun _ _ hq _ => (by cases hq), fun _ _ hm => ?_, fun _ _ _ _ hq _ => (by cases hq),
          fun _ _ _ => by rw [hk0], fun _ _ hq _ => absurd hq.symm (k22StartPC_ne_after L bx tx),
          fun _ => ⟨fun _ _ _ _ hq _ _ => (by cases hq), fun _ _ hm => ?_,
            fun _ _ _ _ hq _ _ => (by cases hq), fun _ hq _ => (by cases hq; exact hpostP)⟩⟩
        rcases hm with hm | ⟨_, _, hm, -⟩
        · rw [afterWaitPC, if_pos hsm] at hm
          split_ifs at hm <;> cases hm
        · cases hm
        rcases hm with hm | ⟨_, _, hm, -⟩
        · rw [afterWaitPC, if_pos hsm] at hm
          split_ifs at hm <;> cases hm
        · cases hm


/-! ### Round 32 (§55): the run invariant of the memory field and the route to `FootprintSound`

Round 31's `run_localCell_frame` asked for `LocalKeepStep` at every choice, which fails at a
choice of a non-thread agent (its last clause), so `genK22C_expBarrier_rangeCells` could only be
used with a false invariant. Round 32 asks for it only at the choices that step
(`run_localCell_frame`, `genK22C_expBarrier_rangeCells`, premise `hK` now step-conditioned).

The run invariant is `K22RunInv`: the configuration is `K22SimRel`-related to some hand
configuration, and every ready lowered cursor of a launch thread has names scoped to the thread
(`K22ScopedCursors`). `K22ScopedCursors` is the statement DL-135 (1) leaves missing: it is exactly
the premise of `Nested.threadLaunchAtCells_footprints`, so under it every segment that steps is
`FootprintSound` (`genK22C_segment_footprintSound`). It is kept as a named premise: that a step
keeps it (`hscS`) is not stated for this launch. `K22RunInv` is kept by every step under
`LocalStep` (`genK22C_sim_step_fwd`) and `hscS` (`k22RunInv_step`). Under it, `LocalKeepStep`
holds at every step except for the owner's own segment writes (`genK22C_localKeepStep`): the
pending list is empty (`pendG`), every stepping agent is a thread (`pcDomG`), and the owner's
waiting groups are block-barrier halves (`CurSim.atClearBarrier`, `CurSim.atBarrier`).
`genK22C_expBarrier_rangeCells_inv` restates the range-cell theorem with `hK` replaced by these
and the named premise `hown`: the owner's own later segments do not write the two range cells. -/

/-- UNSIGNED (round 32). The statement DL-135 (1) leaves missing for this launch: every ready
lowered cursor of a launch thread has names scoped to that thread. -/
def K22ScopedCursors (threads : Agent → Option ScaleArgs) (x : Config (Except String Cursor)) :
    Prop :=
  ∀ actor a p, threads actor = some a → x.pc actor = some (.ready (.ok p)) →
    Expr.Scoped a.threadAgent p.names

/-- UNSIGNED helper (round 32). Under `K22ScopedCursors`, every ready segment is
`FootprintSound` (`Nested.threadLaunchAtCells_footprints`). -/
theorem genK22C_segment_footprintSound (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    {x : Config (Except String Cursor)} (hsc : K22ScopedCursors threads x) {actor : Agent}
    {pc : Except String Cursor} (hpc : x.pc actor = some (.ready pc)) :
    (((genLaunchC env σL threads cfg clearCfg).program actor).segment pc).FootprintSound :=
  Nested.threadLaunchAtCells_footprints actor pc fun a p ha hp => hsc actor a p ha (by rw [hpc, hp])

/-- UNSIGNED (round 32). The run invariant of the memory field. -/
def K22RunInv (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams)
    (rank : Rank) (initH : DistState) (threads : Agent → Option ScaleArgs)
    (x : Config (Except String Cursor)) : Prop :=
  (∃ u0, K22SimRel cfg clearCfg L rank initH x u0) ∧ K22ScopedCursors threads x

/-- UNSIGNED helper (round 32). `K22RunInv` is kept by every step, under `LocalStep` and the
named premise `hscS` (a step keeps the scoping). -/
theorem k22RunInv_step (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    (hloc : LocalStep (genLaunchC env σL threads cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σL threads cfg clearCfg) x ch y → K22ScopedCursors threads y) :
    ∀ x ch y, K22RunInv cfg clearCfg L rank initH threads x →
      step (genLaunchC env σL threads cfg clearCfg) x ch y →
        K22RunInv cfg clearCfg L rank initH threads y := by
  rintro x ch y ⟨⟨u0, hR⟩, hs⟩ st
  obtain ⟨-, u', -, hR'⟩ := genK22C_sim_step_fwd env σL threads cfg clearCfg L rank initH hloc hR st
  exact ⟨⟨u', hR'⟩, hscS x ch y hs st⟩

/-- UNSIGNED helper (round 32). **`LocalKeepStep` from the run invariant.** At every step from a
configuration of `K22RunInv`, `LocalKeepStep` holds for a local cell `q` of thread `(c, ·, t)`
whenever the owner's ready segments do not write `q` (`hown`). -/
theorem genK22C_localKeepStep (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) {x y : Config (Except String Cursor)}
    {ch : Choice} {c : Cta} {t : Nat} {q : Addr}
    (hI : K22RunInv cfg clearCfg L rank initH threads x)
    (hst : step (genLaunchC env σL threads cfg clearCfg) x ch y)
    (hown : ∀ g pc, x.pc (.thread c g t) = some (.ready pc) →
      q ∉ (((genLaunchC env σL threads cfg clearCfg).program (.thread c g t)).segment pc).writes
        x.mem) :
    LocalKeepStep (genLaunchC env σL threads cfg clearCfg) c t q x ch := by
  obtain ⟨⟨u0, hR⟩, hsc⟩ := hI
  refine ⟨hR.pendG, fun a pc _ hpc => ⟨genK22C_segment_footprintSound env σL threads cfg clearCfg
    hsc hpc, fun ⟨g, hg⟩ => by subst hg; exact hown g pc hpc⟩, ?_, ?_⟩
  · intro a hd tl k _ hpc ⟨g, hg⟩ ev hev
    subst hg
    obtain ⟨c', tx, hct⟩ := hR.pcDomG _ (by rw [hpc]; rfl)
    have hT := hR.pcSim c' tx
    rw [← hct, hpc] at hT
    rcases hT with ⟨h0, -⟩ | ⟨bx, body, -, hcs, -⟩
    · cases h0
    · generalize u0.pc _ = hu at hcs
      cases hcs with
      | atClearBarrier e gk k hk he =>
        simp only [List.mem_singleton] at hev
        subst hev
        rw [he]
        exact half_syncOnly _ _ _
      | atBarrier e e' gk hk ha hev' =>
        simp only [List.mem_singleton] at hev
        subst hev
        obtain ⟨k, -, hg, -⟩ := hev'
        rw [hg]
        exact half_syncOnly _ _ _
  · intro a hch _
    subst hch
    have hsome : (x.pc a).isSome := by
      cases hst with
      | segment atPC => rw [atPC]; rfl
      | fire atPC => rw [atPC]; rfl
    obtain ⟨c', tx, h⟩ := hR.pcDomG a hsome
    exact ⟨c', _, tx, h⟩

/-- UNSIGNED helper (round 32). **The range cells after the expert barrier, under the run
invariant.** `genK22C_expBarrier_rangeCells` with `hK` discharged by `genK22C_localKeepStep`
and the invariant kept by `k22RunInv_step`: the named premises left are `LocalStep` (`hloc`), the
scoping step `hscS` (DL-135 (1)), the start `h0`, the owner's later segments not writing the
range cells (`hown`), and `hnw`. Round 33: `hown` is asked only at configurations the run from `u`
reaches. Over every configuration with `K22RunInv` it could not hold, since at the launch start the
owner's segment (the head `DL:90–93`) writes both range cells; the run invariant is
`K22RunInv` together with reachability from `u`. This weakens a premise and keeps the
conclusion. -/
theorem genK22C_expBarrier_rangeCells_inv (env : Dist.Launch Unit) (σL : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (initH : DistState)
    {a : ScaleArgs} (hth : threads a.threadAgent = some a)
    (ha : AllocsScoped a.worker) {s u v : Config (Except String Cursor)} {p : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok p))) {c : Cta} {g t tx : Nat}
    (htodo : p.todo = k22LowBody cfg clearCfg tx) (hsig : p.signals = [])
    (hpend : p.pending = none) (hterm : p.terminal = none) (hag : a.worker.agent = .thread c g t)
    {g1 g2 : Expr.Frame}
    (h1 : (stmtsFx a.worker ((k22LowBody cfg clearCfg tx).take 8)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
        (p.frame s.mem) = .ok g1)
    (hg1 : Expr.eval g1 expertGuard = .ok (.boolean Bool.true))
    (h2 : (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run g1 = .ok g2)
    (hn : SyncCut.threadsOf g2.names = .ok 256) (hk : SyncCut.phaseOf g2.names = .ok 0)
    (hst : step (genLaunchC env σL threads cfg clearCfg) s (.agent a.threadAgent) u)
    {cs : Schedule} (r : Run (genLaunchC env σL threads cfg clearCfg) u cs v)
    (hloc : LocalStep (genLaunchC env σL threads cfg clearCfg) (Layout.k22Launch L rank {}) initH
      (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank))
    (hscS : ∀ x ch y, K22ScopedCursors threads x →
      step (genLaunchC env σL threads cfg clearCfg) x ch y → K22ScopedCursors threads y)
    (h0 : K22RunInv cfg clearCfg L rank initH threads u)
    (hown : ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) → ∀ x,
      K22RunInv cfg clearCfg L rank initH threads x →
        (∃ cs', Run (genLaunchC env σL threads cfg clearCfg) u cs' x) → ∀ g' pc,
        x.pc (.thread a.worker.cta g' (a.worker.tid.getD 0)) = some (.ready pc) →
        { (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } ∉
          (((genLaunchC env σL threads cfg clearCfg).program
            (.thread a.worker.cta g' (a.worker.tid.getD 0))).segment pc).writes x.mem)
    (hnw : ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) →
      { (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } ∉
        (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).take 1)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes g1) :
    ∀ n, (n = `expert_begin_idx ∨ n = `expert_end_idx) →
      v.mem.cell { (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } =
        g1.memory.cell
          { (k22Var a.worker n).base with offset := (k22Var a.worker n).base.offset + 0 } :=
  genK22C_expBarrier_rangeCells env σL threads cfg clearCfg h he hr hth ha hpc htodo hsig hpend
    hterm hag h1 hg1 h2 hn hk hst r
    (I := fun x => K22RunInv cfg clearCfg L rank initH threads x ∧
      ∃ cs', Run (genLaunchC env σL threads cfg clearCfg) u cs' x)
    (fun x ch y hx st => ⟨k22RunInv_step env σL threads cfg clearCfg L rank initH hloc hscS x ch y hx.1 st,
      _, run_append' hx.2.choose_spec (.cons st (.nil _))⟩) ⟨h0, [], .nil _⟩
    (fun n hn' x _ _ hx st => genK22C_localKeepStep env σL threads cfg clearCfg L rank initH hx.1 st
      (hown n hn' x hx.1 hx.2)) hnw

/-! ### Round 33 (§56): the hand reduction run and `LocalStep` after the DL-85 expert barrier

On an expert CTA the return of the DL-85 expert barrier leaves the generated thread at a cursor
with `K22PostPin` (the `K22Seen` clause of round 33) and the hand thread at `afterWaitPC`. The hand
thread then runs the reduction `DL:106–108` alone: `k22Launch_loadFire` fires each load of
column `tx`, and `k22Launch_redRun` runs the loads from row `i` on and the store `expGlobalStore`
to `.done` and off (`k22RedEvents`, for the accumulator the loads produce). `genK22C_expPost_localStep`
joins it with the generated post-barrier segment: the generated thread runs `k22ExpPost` as one
segment and finishes, the hand thread runs its reduction block and finishes, and the pair lands in
`CurSim.finished`. Its named premises are the segment's `OccSim` against the hand block for every
accumulator (`hocc`, the post-barrier footprint: the converse inclusions and the tail) and the
generated finish after the segment (`hfin`). -/

/-- UNSIGNED helper (round 33). **A plain load of the hand launch fires** from every reachable
configuration with no pending transfer, appending exactly its event. -/
theorem k22Launch_loadFire (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    (hpend : u.pending = []) {a : Agent} {q : Addr}
    {k : List (Option VeriTile.Triton.MemCell) → K22PC}
    (hpc : u.pc a = some (.waiting ⟨a, .access .load q .plain, .noValue⟩ [] k)) :
    ∃ u', step (Layout.k22Launch L rank cfg) u (.agent a) u' ∧
      u'.history = u.history ++ [.issued a ⟨a, .access .load q .plain, .noValue⟩] ∧
      (∃ vs, u'.pc = Function.update u.pc a (some (.ready (k vs)))) ∧ u'.pending = [] := by
  have hex : ∃ u', step (Layout.k22Launch L rank cfg) u (.agent a) u' := by
    by_contra hne
    refine Layout.k22_noFault L rank cfg initH cs u hRun (.inl ⟨a, _, hpc, hne, ?_⟩)
    rintro ⟨-, pre, x, post, mid, vs, heq, hfg, hbm⟩
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at heq
      obtain ⟨rfl, -⟩ := heq
      cases hfg
      obtain ⟨-, -, hb⟩ := hbm
      rcases hb with (⟨old, ho, -⟩ | ⟨⟨n, o, he⟩, -⟩) | ⟨_, _, _, _, _, -, hw, -⟩
      · rw [hpend] at ho; cases ho
      · cases he
      · cases hw
    | cons y pre => simp at heq
  obtain ⟨u', hst⟩ := hex
  refine ⟨u', hst, ?_⟩
  cases hst with
  | segment atPC => rw [hpc] at atPC; cases atPC
  | fire atPC owned events =>
    rw [hpc] at atPC
    cases atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases fire
      cases rest
      exact ⟨rfl, ⟨_, rfl⟩, hpend⟩

/-- UNSIGNED (round 33). The hand reduction events of thread `(bx, tx)` from `expRedLoad i _`: the
loads of column `tx` from row `i` on, then the store `DL:108` of the accumulator `acc`. -/
noncomputable def k22RedEvents (L : LayoutParams) (rank : Rank) (bx tx i acc : Nat) :
    List Emission :=
  (List.range' i (L.threads - i)).map (fun r => (⟨Layout.layoutThread rank bx tx,
      .access .load (Layout.shExpertAddr rank bx r tx) .plain, .noValue⟩ : Emission)) ++
    [⟨Layout.layoutThread rank bx tx,
      .access .store (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) .plain,
      .store (.of .nat acc)⟩]

/-- UNSIGNED helper (round 33). **The hand reduction as a `Run`.** From a reachable configuration
with no pending transfer whose hand thread `(bx, tx)` is ready at `expRedLoad i acc` (`i` a row),
the thread alone runs its loads from row `i` on, its store `DL:108` and its end: the hand history
gains exactly `k22RedEvents … i acc'` for the accumulator `acc'` the loads produce, and the thread
has no cursor left. -/
theorem k22Launch_redRun (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (initH : DistState) {bx tx : Nat} (hbx : bx < L.numSMs) (htx : tx < L.threads) :
    ∀ (n i acc : Nat) {cs : Schedule} {u : Config K22PC}, L.threads - i = n → i < L.threads →
      Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u →
      u.pending = [] → u.pc (Layout.layoutThread rank bx tx) = some (.ready (.expRedLoad i acc)) →
      ∃ cs' u' acc', Run (Layout.k22Launch L rank cfg) u cs' u' ∧
        (∀ x ∈ cs', x = .agent (Layout.layoutThread rank bx tx)) ∧
        handEvents u'.history = handEvents u.history ++
          (k22RedEvents L rank bx tx i acc').map (Occurrence.issued (Layout.layoutThread rank bx tx)) ∧
        u'.pc = Function.update u.pc (Layout.layoutThread rank bx tx) none ∧ u'.pending = []
  | 0, i, _, _, _, hn, hi, _, _, _ => absurd hn (by omega)
  | n + 1, i, acc, cs, u, hn, hi, hRun, hp, hpc => by
    set A := Layout.layoutThread rank bx tx
    have h1 := k22Launch_segStep L rank cfg hbx htx hpc
    have hRun1 := run_append' hRun (.cons h1 (.nil _))
    obtain ⟨u2, h2, hh2, ⟨vs, hpc2⟩, hp2⟩ := k22Launch_loadFire L rank cfg initH hRun1 hp
      (a := A) (q := Layout.shExpertAddr rank bx i tx)
      (k := fun vs => if i + 1 < L.threads then .expRedLoad (i + 1) (acc + Layout.readNatOpt vs)
        else .expGlobalStore (acc + Layout.readNatOpt vs))
      (by simp [Next.cursor, A, Layout.k22Next])
    have hRun2 := run_append' hRun1 (.cons h2 (.nil _))
    by_cases hlt : i + 1 < L.threads
    · obtain ⟨cs', u', acc', hr', hcs', hev', hpc', hp'⟩ := k22Launch_redRun L rank cfg initH hbx htx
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
        simp [handEvents, List.filter_append, occIsSeg, k22RedEvents, hr, A]
      · rw [hpc', hpc2]
        simp [Function.update_idem, A]
    · have hi1 : L.threads - i = 1 := by omega
      set acc' := acc + Layout.readNatOpt vs
      have h3 := k22Launch_segStep L rank cfg (u := u2) hbx htx (pc := .expGlobalStore acc')
        (by rw [hpc2]; simp [A, hlt, acc'])
      have hRun3 := run_append' hRun2 (.cons h3 (.nil _))
      obtain ⟨u4, h4, hh4, hpc4, hp4⟩ := k22Launch_storeFire L rank cfg initH hRun3 hp2 (a := A)
        (q := Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) (v := .of .nat acc')
        (k := fun _ => .done) (by simp [Next.cursor, A, Layout.k22Next])
      have h5 := k22Launch_segStep L rank cfg (u := u4) hbx htx (pc := .done)
        (by rw [hpc4]; simp [A])
      refine ⟨[.agent A, .agent A, .agent A, .agent A, .agent A], _, acc',
        .cons h1 (.cons h2 (.cons h3 (.cons h4 (.cons h5 (.nil _))))), ?_, ?_, ?_, hp4⟩
      · intro x hx
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl | rfl | rfl | rfl <;> rfl
      · rw [hh4, hh2]
        simp [handEvents, List.filter_append, occIsSeg, k22RedEvents, hi1, A]
      · simp only [hpc4, hpc2, Next.cursor, Layout.k22Next]
        simp [A]

/-- The post-barrier statements hide no site in a loop. -/
theorem k22ExpPost_noLoopHide (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) :
    Macro.anyNestedList (Unroll.loopHides []) (k22ExpPost cfg clearCfg) = Bool.false := by
  obtain ⟨e, r⟩ := cfg
  unfold k22ExpPost dl95C genBodyC
  split <;> cases e <;> cases r <;> decide +kernel

/-- UNSIGNED (round 33). The hand block after the DL-85 expert barrier of thread `(bx, tx)` of an
expert CTA: the reduction events for the accumulator `acc` when `tx` has an expert, and nothing
otherwise. -/
noncomputable def k22RedBlock (L : LayoutParams) (rank : Rank) (bx tx acc : Nat) :
    List Occurrence :=
  if tx < L.expertCount bx then
    (k22RedEvents L rank bx tx 0 acc).map (Occurrence.issued (Layout.layoutThread rank bx tx))
  else []

/-- UNSIGNED helper (round 33). **`LocalStep` after the DL-85 expert barrier.** A launch thread of
expert CTA `bx` at a ready cursor `p` whose hand thread is at `afterWaitPC` (so `p` has
`K22PostPin`, read off the relation) runs `k22ExpPost` as one segment and finishes (`hfin`); the
hand thread alone runs its reduction block `k22RedBlock` and finishes (`k22Launch_redRun`, or the
`.done` step when `tx` has no expert); the occurrence is a `K22Occ` of that block (`hocc`, for
every count and accumulator), and both threads have no cursor left (`CurSim.finished`). Named
premises: `hfin` and `hocc`. -/
theorem genK22C_expPost_localStep (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {p : Cursor} (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hsm : bx < L.smBegin) (hb : bx < L.numSMs) (htx : tx < L.threads)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)))
    (hfin : (Nested.program a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
        (.ok p) s.mem = .finish)
    (hocc : ∀ seen acc, OccSim (k22φ L) (k22Extra L rank) (k22Cleared L rank)
      (Layout.layoutCta rank bx) 0 0 seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
        (((Nested.program a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
            (.ok p)).reads s.mem)
        (((Nested.program a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).segment
            (.ok p)).writes s.mem))
      (k22RedBlock L rank bx tx acc))
    (hstep : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have hk0 : k22J L bx = 0 := by simp [k22J, hsm]
  have hS := k22Seen_of_rel hR (bx := bx) (tx := tx) (by rw [hpc]; rfl)
  rw [hpc, hhand] at hS
  obtain ⟨htodo, hsig, -⟩ := (hS.2.2.2.2.2.2 hk0).2.2.2 p rfl rfl
  obtain ⟨hseg, hnx⟩ := genLaunchC_program_nested (env := env) (σ := σ) (cfg := cfg)
    (clearCfg := clearCfg) hth (p := p)
    (.inl (by rw [hsig, htodo]; exact k22ExpPost_noLoopHide cfg clearCfg))
  rw [hagt] at hseg hnx
  obtain ⟨cs0, hRun0⟩ := hR.handRun
  have hH : ∃ csH uH acc, Run (Layout.k22Launch L rank {}) u csH uH ∧
      (∀ x ∈ csH, x = .agent (Layout.layoutThread rank bx tx)) ∧
      handEvents uH.history = handEvents u.history ++ k22RedBlock L rank bx tx acc ∧
      uH.pc (.thread (Layout.layoutCta rank bx) 0 tx) = none ∧ uH.pending = [] := by
    by_cases he : tx < L.expertCount bx
    · have hh : u.pc (Layout.layoutThread rank bx tx) = some (.ready (.expRedLoad 0 0)) := by
        rw [show Layout.layoutThread rank bx tx = .thread (Layout.layoutCta rank bx) 0 tx from rfl,
          hhand, afterWaitPC, if_pos hsm, if_pos he]
      obtain ⟨cs', u', acc', hr', hcs', hev', hpc', hp'⟩ := k22Launch_redRun L rank {} initH hb htx
        L.threads 0 0 (by omega) (by omega) hRun0 hR.pendU hh
      refine ⟨cs', u', acc', hr', hcs', by rw [hev', k22RedBlock, if_pos he], ?_, hp'⟩
      rw [hpc']
      exact Function.update_self ..
    · have hh : u.pc (Layout.layoutThread rank bx tx) = some (.ready .done) := by
        rw [show Layout.layoutThread rank bx tx = .thread (Layout.layoutCta rank bx) 0 tx from rfl,
          hhand, afterWaitPC, if_pos hsm, if_neg he]
      have h5 := k22Launch_segStep L rank {} hb htx hh
      refine ⟨[.agent (Layout.layoutThread rank bx tx)], _, 0, .cons h5 (.nil _),
        (fun x hx => List.mem_singleton.1 hx), ?_, ?_, hR.pendU⟩
      · simp [handEvents, List.filter_append, occIsSeg, k22RedBlock, he]
      · simp [Function.update_self, Next.cursor, Layout.k22Next, Layout.layoutThread]
  obtain ⟨csH, uH, acc, hrH, hcsH, hevH, hpcH, hpH⟩ := hH
  cases hstep with
  | fire atPC => rw [hpc] at atPC; cases atPC
  | segment atPC code _ _ _ =>
    rw [hpc] at atPC
    cases atPC
    subst code
    refine ⟨csH, uH, _, [k22RedBlock L rank bx tx acc], hrH,
      (fun x hx => by rw [hcsH x hx]; rfl), rfl, by simp [Occurrence.program?], ?_, ?_, ?_,
      hR.pendG, hpH⟩
    · rw [hevH, List.flatten_singleton]
    · refine ⟨?_, trivial⟩
      rw [hseg]
      refine ⟨bx, tx / 32, tx, rfl, ?_⟩
      rw [hk0]
      exact hocc _ acc
    · refine Or.inl ⟨?_, hpcH⟩
      simp only [Function.update_self, hnx, hfin, Next.cursor]

/-! ### Round 34 (§57): the reduction runs, and the converse inclusions after the DL-85 expert barrier

`genK22C_expPost_localStep` (§56) takes the post-barrier `OccSim` as the named premise `hocc`. Its
forward inclusions for the reduction `DL:103–108` are `genK22C_expRed_post_fp` (§51). The converse
inclusions need the reduction to run: every hand `expRedLoad` cell `[i, tx]` is read by iteration
`i` of `DL:106`, which the generated thread reaches only when the iterations before it succeed, and
the hand store `DL:108` is the write of the store statement, which follows the whole loop. The
iterations add `int32` values, so they run exactly when every partial sum is in `int32` range. That
is the named tensor-value premise `K22RedSums` (in the style of `K22NtpeInput`): the column-`tx`
cells of the counts view hold `int32` values whose partial sums stay in range. `genK22C_expRed_hits`
proves the converse inclusions under it: the reduction reads every cell `[i, tx]`, `i < 256`, and
writes the cell `num_tokens_per_expert[bv + tx]`; `genK22C_expRed_hits_hand` states them in hand
terms. The rest of the post-barrier walk is `genK22C_expPost_tail`: the head `DL:111–116` touches
only extra cells, its `rank_begin_idx` is negative on an expert CTA, so the `DL:118` guard is false,
and nothing follows (`genBodyC_drop16`). `genK22C_expPost_segFp` splits the segment's footprint
into the reduction branch and the rest of the walk, `k22RedBlock_occSim` assembles the five
clauses, and `genK22C_expPost_occSim` is `hocc`. `genK22C_expPost_localStep_fp` is
`genK22C_expPost_localStep` with `hocc` replaced by these footprint premises at the cursor's frame,
and `genK22C_expPost_fin` proves `hfin` from the tail's frame facts (`K22RankHeadIn`). -/

/-- UNSIGNED named tensor-value premise (round 34), in the style of `K22NtpeInput`: the column-`tx`
cells `[i, tx]`, `i < 256`, of the counts view `rsh` hold `int32` values in memory `σ`, and every
partial sum of the first `i ≤ 256` of them is in `int32` range. -/
def K22RedSums (rsh : Expr.Region) (tx : Nat) (σ : DistState) : Prop :=
  ∃ v : Nat → Int, (∀ i < 256, σ.cell (rowCell rsh i tx) = .of .int (v i) ∧
      -2^31 ≤ v i ∧ v i < 2^31) ∧
    ∀ i ≤ 256, -2^31 ≤ ((List.range i).map v).sum ∧ ((List.range i).map v).sum < 2^31

/-- The reads of an iteration over `range' m n` contain the read `Q j` of iteration `j` when the
iterations before it succeed. -/
theorem Fx.iter_range'_reads {β : Type} (g : Nat → β) (k : β → Fx) (I : Nat → Expr.Frame → Prop)
    (Q : Nat → Addr) (M : Nat)
    (hk : ∀ m f, m < M → I m f → Q m ∈ (k (g m)).reads f ∧ ∃ f', (k (g m)).run f = .ok f' ∧ I (m + 1) f') :
    ∀ (n m : Nat) (f : Expr.Frame), m + n ≤ M → I m f → ∀ j, m ≤ j → j < m + n →
      Q j ∈ (Fx.iter k ((List.range' m n).map g)).reads f
  | 0, m, f, _, _, j, h1, h2 => absurd h2 (by omega)
  | n + 1, m, f, hm, hf, j, h1, h2 => by
    obtain ⟨hq, f1, e1, hI1⟩ := hk m f (by omega) hf
    simp only [List.range'_succ, List.map_cons, Fx.iter, Fx.seq, e1]
    rcases Nat.eq_or_lt_of_le h1 with rfl | hlt
    · exact .inl hq
    · exact .inr (Fx.iter_range'_reads g k I Q M hk n (m + 1) f1 (by omega) hI1 j (by omega) (by omega))

open private lookupView read narrow from VeriTile.TileLang.DSL.Expr in
/-- A cell `n[x, y]` of a dense `[R, C]` `int32` view holding an `int32` value reads as it. -/
theorem eval_index2 {f : Expr.Frame} {n : Name} {x y : Value} {r : Expr.Region} {R C a b : Nat}
    {v : Int} (hl : f.names.lookup n = some (.region r)) (hax : r.axes = Expr.denseAxes [R, C])
    (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hx : Expr.eval f x = .ok (.integer a)) (hy : Expr.eval f y = .ok (.integer b))
    (ha : a < R) (hb : b < C)
    (hc : f.memory.cell { r.base with offset := r.base.offset + a * C + b } = .of .int v)
    (hv : -2^31 ≤ v ∧ v < 2^31) :
    Expr.eval f (.index n [.atIndex x, .atIndex y]) = .ok (.integer v) := by
  have hs : Expr.subscripts f [.atIndex x, .atIndex y] = .ok [.point a, .point b] := by
    simp [Expr.subscripts, hx, hy, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have hn0 : (Int32.ofInt v).toInt = v := narrow_self hv
  rw [Int32.toInt_ofInt] at hn0
  simp only [Expr.eval, lookupView, hl, hs, select_two r R C a b hax ha hb, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hc, VeriTile.Triton.MemCell.readAs_of_same, hn0, pure, Except.pure]
  rfl

open private assign lookupView read narrow binary from VeriTile.TileLang.DSL.Expr in
/-- **The accumulation `n[0] += x` runs** on a one-cell `int32` view holding `s` when `x` is the
`int32` integer `v` and `s + v` is in range, and `n[0]` then reads `s + v`. -/
theorem step_add_sc_ok {f : Expr.Frame} {n : Name} {x : Value} {r : Expr.Region} {s v : Int}
    (hl : f.names.lookup n = some (.region r)) (hd : r.dtype = .int) (h64 : r.int64 = Bool.false)
    (hax : r.axes = [⟨1, 1⟩]) (hs : Expr.eval f (sc n) = .ok (.integer s))
    (hx : Expr.eval f x = .ok (.integer v)) (hsv : -2^31 ≤ s + v ∧ s + v < 2^31) :
    ∃ g, Expr.step f (.update (.index n [.atIndex (.integer 0)]) .add x) = .ok g ∧
      g.names = f.names ∧ g.floats = f.floats ∧ Expr.eval g (sc n) = .ok (.integer (s + v)) := by
  have hsub : ∀ f' : Expr.Frame, Expr.subscripts f' [.atIndex (.integer 0)] = .ok [.point 0] := by
    intro f'
    simp [Expr.subscripts, Expr.eval, bind, Except.bind, pure, Except.pure]
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.integer
    rfl
  have hs' : Expr.eval f (.index n [.atIndex (.integer 0)]) = .ok (.integer s) := hs
  have key : binary f.floats .add (.integer s) (.integer v) = .ok (.integer (s + v)) := by
    have h := eval_add_int hs hx hsv
    simp only [sc, Expr.eval, hs', hx, bind, Except.bind] at h
    exact h
  have hn1 : (Int32.ofInt (s + v)).toInt = s + v := narrow_self hsv
  rw [Int32.toInt_ofInt] at hn1
  simp only [Expr.step, hs', hx, key, bind, Except.bind]
  simp only [assign, lookupView, hl, hsub, select_cell0 r hax, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hn1, pure, Except.pure]
  simp only [sc, Expr.eval, lookupView, hl, hsub, select_cell0 r hax, bind, Except.bind]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.narrow
  simp [hd, h64, hn1, pure, Except.pure]
  rfl

open private intBound from VeriTile.TileLang.Exec.Stmt in
/-- UNSIGNED helper (round 34). **The reduction's converse inclusions** (`DL:103–108`). From a
frame binding `tx < 4`, `threads = 256`, the counts view `rsh` (`[256, 4]`, `int32`), the output
view `rout` and the range scalars with values `bv`, `ev` and the guard `bv + tx < ev` true, under
the tensor-value premise `K22RedSums` on the frame's memory: every iteration of `DL:106` runs, so
the reduction reads every column-`tx` cell `[i, tx]`, `i < 256`, and the store `DL:108` writes the
cell `bv + tx` of `rout`. -/
theorem genK22C_expRed_hits (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) {f : Expr.Frame} {tx N : Nat}
    {bv ev : Int} {rsh rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_expert_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 4]) (hshd : rsh.dtype = .int)
    (hsh64 : rsh.int64 = Bool.false)
    (hshs : ∀ i, rowCell rsh i tx ∉ regionSet (k22Var ctx `sum))
    (hout : f.names.lookup `num_tokens_per_expert = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [N])
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer bv))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer ev))
    (hbt : -2^31 ≤ bv + tx ∧ bv + tx < 2^31) (hbv0 : 0 ≤ bv) (hevN : ev ≤ N)
    (hG : bv + tx < ev) (htx4 : tx < 4) (hin : K22RedSums rsh tx f.memory) :
    (∀ i < 256, rowCell rsh i tx ∈ (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f) ∧
      inCell rout (bv + tx).toNat ∈ (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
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
  rw [dl95C_drop2 cfg clearCfg he, (stmtsFx_single_fp ctx lib _ f).1,
    (stmtsFx_single_fp ctx lib _ f).2]
  have hgv : Expr.eval f redGuard = .ok (.boolean (decide (bv + tx < ev))) :=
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
  have hplan : loopPlan f2 ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩ =
      .ok ((List.range 256).map fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))]) := by
    unfold loopPlan
    rw [serialPlan_unit _ _ _ _ _ _ _ hif hz hTb h1b [redAdd]]
    have key : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [((a : Nat) : Int)]) l =
        List.map (fun (a : Nat) => ((a : Nat) : Int)) l := fun l => by induction l <;> simp_all
    simp [key]
  have hrun3 := stmtFx_loop_run ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
    (it := `T.serial) (code := [redAdd])
    (l := ⟨.serial, [⟨`i, .integer 0, .ident `threads, .integer 1⟩], [redAdd]⟩) rfl f2
  obtain ⟨-, hLr⟩ := stmtFx_loop_fp ctx lib (args := [.pos (.ident `threads)]) (bs := [`i])
    (it := `T.serial) (code := [redAdd]) rfl hplan
  rw [hplan] at hrun3
  set gI : Nat → List (Name × Expr.Scalar) :=
    fun (k : Nat) => [(`i, Expr.Scalar.integer ((0 : Int) + k))] with hgI
  set kI : List (Name × Expr.Scalar) → Fx := fun b => Fx.scope b (stmtsFx ctx [redAdd] lib) with hkI
  set S : Nat → Int := fun m => ((List.range m).map v).sum with hSdef
  let I : Nat → Expr.Frame → Prop := fun m F => ∃ σ, F = expFrame f2 σ [] ∧
    Expr.eval F (sc `sum) = .ok (.integer (S m)) ∧
    ∀ p, p ∉ regionSet (k22Var ctx `sum) → σ.cell p = f.memory.cell p
  have hk : ∀ m F, m < 256 → I m F → rowCell rsh m tx ∈ (kI (gI m)).reads F ∧
      ∃ F', (kI (gI m)).run F = .ok F' ∧ I (m + 1) F' := by
    rintro m F hm ⟨σ, rfl, hsS, hσ⟩
    set F' := expFrame f2 σ (gI m ++ []) with hF'
    have hFn : ∀ n, (n == `i) = Bool.false → F'.names.lookup n = f2.names.lookup n := fun n h => by
      show ((`i, _) :: f2.names).lookup n = _
      rw [lookup_cons_ne h]
    have hshF : F'.names.lookup `tokens_per_expert_per_thread = some (.region rsh) := by
      rw [hFn _ (by decide), hl2 _ (by decide)]; exact hsh
    have hiF : Expr.eval F' (.ident `i) = .ok (.integer (m : Nat)) := by
      apply eval_ident; show ((`i, _) :: f2.names).lookup `i = _; simp [List.lookup]
    have htxF : Expr.eval F' (.ident `tx) = .ok (.integer tx) := by
      apply eval_ident; rw [hFn _ (by decide), hl2 _ (by decide)]; exact hltx
    have hsF : F'.names.lookup `sum = some (.region (k22Var ctx `sum)) := by
      rw [hFn _ (by decide)]; exact hs2
    refine ⟨?_, ?_⟩
    · show rowCell rsh m tx ∈ (Fx.scope (gI m) (stmtsFx ctx [redAdd] lib)).reads (expFrame f2 σ [])
      rw [(scope_expFrame_fp (stmtsFx ctx [redAdd] lib) f2 σ (gI m) []).2,
        (stmtsFx_single_fp ctx lib _ _).2]
      simp only [redAdd, stmtFx, stepFx, Expr.stepReads, Expr.evalReads, Expr.indexReads,
        Set.union_empty, Set.empty_union]
      apply Or.inl
      rw [indexCell_two F' _ _ _ rsh 256 4 m tx hshF hshax hiF htxF hm htx4]
      exact Set.mem_singleton _
    · have hsS' : Expr.eval F' (sc `sum) = .ok (.integer (S m)) := by
        rw [eval_sc_congr (f := expFrame f2 σ []) (hFn _ (by decide)) rfl rfl]; exact hsS
      have hcF : F'.memory.cell { rsh.base with offset := rsh.base.offset + m * 4 + tx } =
          .of .int (v m) := (hσ _ (hshs m)).trans (hcv m hm).1
      have hxF := eval_index2 hshF hshax hshd hsh64 hiF htxF hm htx4 hcF (hcv m hm).2
      have hSm : S (m + 1) = S m + v m := by
        simp only [hSdef, List.range_succ, List.map_append, List.sum_append, List.map_cons,
          List.map_nil, List.sum_cons, List.sum_nil, add_zero]
      obtain ⟨g, hg, hgn, hgf, hgs⟩ := step_add_sc_ok hsF rfl rfl rfl hsS' hxF
        (by rw [← hSm]; exact hsum (m + 1) (by omega))
      have hg' : (stmtFx ctx redAdd lib).run F' = .ok g := by
        simpa only [redAdd, stmtFx, stepFx] using hg
      refine ⟨expFrame f2 g.memory [], ?_, g.memory, rfl, ?_, fun p hp => ?_⟩
      · show (Fx.scope (gI m) (stmtsFx ctx [redAdd] lib)).run (expFrame f2 σ []) = _
        rw [scope_expFrame]
        simp only [stmtsFx, Fx.seq, Fx.ok]
        rw [show (stmtFx ctx redAdd lib).run (expFrame f2 σ (gI m ++ [])) = .ok g from hg']
        rfl
      · rw [hSm, ← hgs]
        refine eval_sc_congr ?_ rfl hgf.symm
        show f2.names.lookup `sum = g.names.lookup `sum
        rw [hgn, hsF, hs2]
      · refine ((stepFx_sound ctx redAdd).frame F' g hg p fun h => hp ?_).trans (hσ p hp)
        exact hloc hsF (by simpa only [redAdd, stepFx, Expr.stepWrites] using h)
  have hI0 : I 0 f2 := ⟨f2.memory, rfl, by simpa [hSdef] using hsum2, hfr2⟩
  obtain ⟨f3, e3, σ3, rfl, -, hσ3⟩ := Fx.iter_range'_ok gI kI I 256
    (fun m F hm hF => (hk m F hm hF).2) 256 0 f2 (by omega) hI0
  have h3 : (stmtFx ctx redLoop lib).run f2 = .ok (expFrame f2 σ3 []) := by
    show (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]) lib).run f2 = _
    rw [hrun3]
    simp only [bind, Except.bind]
    rw [List.range_eq_range']
    exact e3
  rw [(stmtsFx_cons_fp ctx lib h3).1, (stmtsFx_cons_fp ctx lib h3).2]
  refine ⟨fun i hi => Or.inr (Or.inr (Or.inr (Or.inl ?_))), Or.inr (Or.inr (Or.inr ?_))⟩
  · show rowCell rsh i tx ∈
      (stmtFx ctx (.loop [`i] `T.serial [.pos (.ident `threads)] [redAdd]) lib).reads f2
    rw [hLr]
    refine Or.inr ?_
    rw [List.range_eq_range']
    exact Fx.iter_range'_reads gI kI I (fun m => rowCell rsh m tx) 256 hk 256 0 f2 (by omega) hI0 i
      (by omega) (by omega)
  · have hl3 : ∀ n, (n == `sum) = Bool.false →
        (expFrame f2 σ3 []).names.lookup n = f.names.lookup n := fun n h => hl2 n h
    have heb3 : Expr.eval (expFrame f2 σ3 []) (sc `expert_begin_idx) = .ok (.integer bv) := by
      rw [eval_sc_stable hlb hrbs (hl3 _ (by decide))
        (by show f2.floats = _; rw [hfl2, hfl1]) hσ3]
      exact hvb
    have hix : Expr.eval (expFrame f2 σ3 []) (.binary .add (sc `expert_begin_idx) (.ident `tx)) =
        .ok (.integer (((bv + tx).toNat : Nat) : Int)) := by
      rw [Int.toNat_of_nonneg (by omega)]
      exact eval_add_int heb3 (eval_ident ((hl3 _ (by decide)).trans hltx)) hbt
    rw [(stmtsFx_single_fp ctx lib _ _).1]
    simp only [redStore, stmtFx, stepFx, Expr.stepWrites]
    rw [indexCell_one (expFrame f2 σ3 []) _ _ rout N _ ((hl3 _ (by decide)).trans hout) hoax hix
      (by omega)]
    exact Set.mem_singleton _

/-- UNSIGNED helper (round 34). **The converse inclusions in hand terms.** On the offset-0 counts
view and output view of expert CTA `bx` of `rank`, with the head's values `bv = 4·bx` and
`ev = min (4·bx + 4) num_experts`, when `tx < L.expertCount bx` and under `K22RedSums`: the
reduction reads the `k22φ` image of every hand `expRedLoad` cell `shExpertAddr rank bx i tx`,
`i < 256`, and writes the `k22φ` image of the hand `expGlobalStore` cell. -/
theorem genK22C_expRed_hits_hand (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true) (L : LayoutParams) (rank : Rank) {bx : Nat}
    {f : Expr.Frame} {tx : Nat} {ne : Int} {rsh rb rout : Expr.Region}
    (hltx : f.names.lookup `tx = some (.integer tx))
    (hth : f.names.lookup `threads = some (.integer 256)) (hfi : f.fixed.contains `i = Bool.false)
    (hsh : f.names.lookup `tokens_per_expert_per_thread = some (.region rsh))
    (hshax : rsh.axes = Expr.denseAxes [256, 4]) (hshd : rsh.dtype = .int)
    (hsh64 : rsh.int64 = Bool.false)
    (hbase : rsh.base = ⟨.shared (Layout.layoutCta rank bx), "tokens_per_expert_per_thread", 0⟩)
    (hout : f.names.lookup `num_tokens_per_expert = some (.region rout))
    (hoax : rout.axes = Expr.denseAxes [L.numExperts])
    (hobase : rout.base = ⟨.global rank, "num_tokens_per_expert", 0⟩)
    (hlb : f.names.lookup `expert_begin_idx = some (.region rb))
    (hrbs : ∀ p ∈ regionSet rb, p ∉ regionSet (k22Var ctx `sum))
    (hvb : Expr.eval f (sc `expert_begin_idx) = .ok (.integer (bx * 4)))
    (hve : Expr.eval f (sc `expert_end_idx) = .ok (.integer (min (bx * 4 + 4) ne)))
    (hbt : (bx : Int) * 4 + tx < 2^31) (hEPS : L.expertsPerSM = 4)
    (hNE : (L.numExperts : Int) = ne) (hc : tx < L.expertCount bx)
    (hin : K22RedSums rsh tx f.memory) :
    (∀ i < 256, k22φ L (Layout.shExpertAddr rank bx i tx) ∈
        (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).reads f) ∧
      k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) ∈
        (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2)
          (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)).writes f := by
  have hcnt : L.expertCount bx = min (bx * 4 + 4) L.numExperts - bx * 4 := by
    simp [Layout.LayoutParams.expertCount, Layout.LayoutParams.expertEnd,
      Layout.LayoutParams.expertBegin, hEPS]
  have hm1 := Nat.min_le_left (bx * 4 + 4) L.numExperts
  have hm2 := Nat.min_le_right (bx * 4 + 4) L.numExperts
  rw [hcnt] at hc
  generalize min (bx * 4 + 4) L.numExperts = m at hc hm1 hm2
  have htx4 : tx < 4 := by omega
  have hlt : bx * 4 + tx < L.numExperts := by omega
  have hG : (bx : Int) * 4 + tx < min ((bx : Int) * 4 + 4) ne := by
    rw [lt_min_iff, ← hNE]
    exact ⟨by omega, by omega⟩
  have hshs : ∀ i, rowCell rsh i tx ∉ regionSet (k22Var ctx `sum) := fun i h => by
    obtain ⟨c, t, hsp⟩ := k22Var_local ctx _ h
    simp [rowCell, hbase] at hsp
  obtain ⟨hR, hW⟩ := genK22C_expRed_hits cfg clearCfg he ctx hctx htid hltx hth hfi hsh hshax hshd
    hsh64 hshs hout hoax hlb hrbs hvb hve ⟨by omega, hbt⟩ (by omega)
    (by rw [hNE]; exact min_le_right _ _) hG htx4 hin
  refine ⟨fun i hi => ?_, ?_⟩
  · rw [← rowCell_shExp hbase L i tx]
    exact hR i hi
  · have hn : ((bx : Int) * 4 + tx).toNat = bx * 4 + tx := by omega
    have heq : inCell rout ((bx : Int) * 4 + tx).toNat =
        k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) := by
      rw [hn]
      simp [inCell, hobase, k22φ, k22Width, Layout.numTokensPerExpertAddr,
        Layout.LayoutParams.expertBegin, hEPS]
    rw [← heq]
    exact hW

/-- UNSIGNED helper (round 34). **The post-barrier `OccSim` from the footprint.** A segment of
thread `(layoutCta rank bx, tx / 32, tx)` is related to the hand reduction block `k22RedBlock` (for
every `seen` and accumulator) when, for `tx < L.expertCount bx`, it reads the `k22φ` image of every
hand load and writes that of the hand store (the converse inclusions,
`genK22C_expRed_hits_hand`), and every other cell it writes or reads is extra (the forward
inclusions, `hWf`, `hRf`). -/
theorem k22RedBlock_occSim (L : LayoutParams) (rank : Rank) {bx tx acc : Nat} {R W cl : Set Addr}
    {c : Cta} {j off seen : Nat}
    (hR : tx < L.expertCount bx → ∀ i < L.threads, k22φ L (Layout.shExpertAddr rank bx i tx) ∈ R)
    (hW : tx < L.expertCount bx →
      k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) ∈ W)
    (hWf : ∀ p ∈ W, p ∈ k22Extra L rank ∨ (tx < L.expertCount bx ∧
      p = k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx))))
    (hRf : ∀ p ∈ R, p ∈ k22Extra L rank ∨ ∃ i : Nat, i < L.threads ∧ tx < L.expertCount bx ∧
      p = k22φ L (Layout.shExpertAddr rank bx i tx)) :
    OccSim (k22φ L) (k22Extra L rank) cl c j off seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx) R W) (k22RedBlock L rank bx tx acc) := by
  have hA : simAgent (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = Layout.layoutThread rank bx tx :=
    rfl
  by_cases hc : tx < L.expertCount bx
  swap
  · have hy : k22RedBlock L rank bx tx acc = [] := by simp [k22RedBlock, hc]
    rw [hy]
    refine ⟨by simp, by simp, by simp, fun p hp => ?_, fun p hp => ?_⟩
    · rcases hWf p hp with h | ⟨h, -⟩
      · exact .inl h
      · exact absurd h hc
    · rcases hRf p hp with h | ⟨_, _, h, -⟩
      · exact .inl h
      · exact absurd h hc
  have hy : k22RedBlock L rank bx tx acc =
      (k22RedEvents L rank bx tx 0 acc).map (Occurrence.issued (Layout.layoutThread rank bx tx)) := by
    simp [k22RedBlock, hc]
  rw [hy]
  have hst : (Occurrence.issued (Layout.layoutThread rank bx tx)
      ⟨Layout.layoutThread rank bx tx,
        .access .store (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) .plain,
        .store (.of .nat acc)⟩) ∈
      (k22RedEvents L rank bx tx 0 acc).map (Occurrence.issued (Layout.layoutThread rank bx tx)) := by
    simp [k22RedEvents]
  have hld : ∀ i < L.threads, (Occurrence.issued (Layout.layoutThread rank bx tx)
      ⟨Layout.layoutThread rank bx tx, .access .load (Layout.shExpertAddr rank bx i tx) .plain,
        .noValue⟩) ∈
      (k22RedEvents L rank bx tx 0 acc).map (Occurrence.issued (Layout.layoutThread rank bx tx)) :=
    fun i hi => by simp [k22RedEvents]; exact ⟨i, hi, rfl⟩
  refine ⟨fun y hy => ?_, fun q ⟨y, hy, hq⟩ => ?_, fun q ⟨y, hy, hq⟩ => ?_, fun p hp => ?_,
    fun p hp => ?_⟩
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
    refine ⟨e, rfl, ?_⟩
    simp only [k22RedEvents, List.mem_append, List.mem_map, List.mem_singleton] at he
    rcases he with ⟨r, -, rfl⟩ | rfl <;> rfl
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
    simp only [k22RedEvents, List.mem_append, List.mem_map, List.mem_singleton] at he
    rcases he with ⟨r, -, rfl⟩ | rfl
    · simp [Occurrence.access, Event.accesses] at hq
    · simp [Occurrence.access, Event.accesses] at hq
      subst hq
      exact .inl (hW hc)
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
    simp only [k22RedEvents, List.mem_append, List.mem_map, List.mem_singleton] at he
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

/-- The post-barrier statements hide a site under the clear-barrier premise (the `DL:118` arm). -/
theorem k22ExpPost_nested (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true) :
    Macro.anyNestedList (Cursor.site []) ((k22ExpPost cfg clearCfg).takeWhile
      fun s => !Cursor.site [] s) = Bool.true := by
  have hc := h.inserted
  obtain ⟨e, r⟩ := cfg
  simp only at he
  subst he
  unfold k22ExpPost dl95C genBodyC
  simp only [hc, if_true]
  cases r <;> decide +kernel

/-- A walk step's own footprint is part of the walk's footprint. -/
theorem walk_seq_sup (A : Fx) (K : Walk) (f : Expr.Frame) :
    A.reads f ⊆ (Walk.seq A K).reads f ∧ A.writes f ⊆ (Walk.seq A K).writes f := by
  cases h : A.run f with
  | error e =>
    constructor <;> intro x hx <;> simp only [Walk.seq, Fx.seq, Walk.fx, h, Set.union_empty] <;>
      exact hx
  | ok g =>
    constructor <;> intro x hx <;> simp only [Walk.seq, Fx.seq, Walk.fx, h] <;> exact Or.inl hx

/-- After a step that succeeds, the continuation's footprint is part of the walk's. -/
theorem walk_seq_sup2 {A : Fx} {K : Walk} {f g : Expr.Frame} (h : A.run f = .ok g) :
    K.reads g ⊆ (Walk.seq A K).reads f ∧ K.writes g ⊆ (Walk.seq A K).writes f := by
  constructor <;> intro x hx <;> simp only [Walk.seq, Fx.seq, Walk.fx, h] <;> exact Or.inr hx

/-- The statements after the reduction `DL:103–108` in `k22ExpPost`. -/
theorem k22ExpPost_eq (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (he : cfg.expertBarrier = Bool.true) :
    k22ExpPost cfg clearCfg = .branch redGuard [redAlloc, redInit, redLoop, redStore] [] ::
      (genBodyC cfg clearCfg).drop 9 := by
  rw [k22ExpPost, dl95C_drop2 cfg clearCfg he]
  rfl

/-- UNSIGNED helper (round 34). **The post-barrier segment's footprint in two parts.** At a cursor
holding `k22ExpPost` with no signal and no pending result, the segment (a nested walk, since the
`DL:118` arm hides a site) contains the footprint of the reduction branch `DL:103–108` at the
cursor's frame (`sup`), and lies in `W ∪ W'`, `R ∪ R'` when the reduction branch lies in `W`, `R`
and the rest of the walk, from every frame the branch ends in, lies in `W'`, `R'` (`sub`). -/
theorem genK22C_expPost_segFp (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (htodo : p.todo = k22ExpPost cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (σ : DistState) :
    ((stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2) lib).reads (p.frame σ) ⊆
        ((Nested.program ctx layout lib).segment (.ok p)).reads σ ∧
      (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2) lib).writes (p.frame σ) ⊆
        ((Nested.program ctx layout lib).segment (.ok p)).writes σ) ∧
    ∀ (W R W' R' : Set Addr),
      (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2) lib).writes (p.frame σ) ⊆ W →
      (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2) lib).reads (p.frame σ) ⊆ R →
      (∀ g, (stmtFx ctx (.branch redGuard [redAlloc, redInit, redLoop, redStore] []) lib).run
          (p.frame σ) = .ok g →
        WalkAt (Nested.walkL ctx [] (Nested.check ctx layout p) ((genBodyC cfg clearCfg).drop 9) []
          (.leaf (Nested.check ctx layout p []) []) lib) g W' R') →
      ((Nested.program ctx layout lib).segment (.ok p)).writes σ ⊆ W ∪ W' ∧
        ((Nested.program ctx layout lib).segment (.ok p)).reads σ ⊆ R ∪ R' := by
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22ExpPost_nested cfg clearCfg h he
  have hw : Nested.walk ctx layout p lib =
      .seq (LocalWord.writeback ctx p.pending)
        (Nested.walkL ctx p.signals (Nested.check ctx layout p) p.todo []
          (.leaf (Nested.check ctx layout p []) []) lib) := by
    unfold Nested.walk
    rw [if_pos hnest]
  have hwb : (LocalWord.writeback ctx none).run (p.frame σ) = .ok (p.frame σ) := by
    simp [LocalWord.writeback, Fx.ok]
  show ((_ ⊆ (Nested.walk ctx layout p lib).reads (p.frame σ)) ∧
      (_ ⊆ (Nested.walk ctx layout p lib).writes (p.frame σ))) ∧ ∀ W R W' R', _ → _ → _ →
      WalkAt (Nested.walk ctx layout p lib) (p.frame σ) (W ∪ W') (R ∪ R')
  rw [hw, hpend, hsig, htodo, k22ExpPost_eq cfg clearCfg he, Nested.walkL,
    walkS_plain ctx [] _ lib (by decide +kernel), dl95C_drop2 cfg clearCfg he,
    (stmtsFx_single_fp ctx lib _ _).1, (stmtsFx_single_fp ctx lib _ _).2]
  obtain ⟨r2, w2⟩ := walk_seq_sup2 (K := Walk.seq (stmtFx ctx
    (.branch redGuard [redAlloc, redInit, redLoop, redStore] []) lib)
    (Nested.walkL ctx [] (Nested.check ctx layout p) ((genBodyC cfg clearCfg).drop 9) []
      (.leaf (Nested.check ctx layout p []) []) lib)) hwb
  obtain ⟨r1, w1⟩ := walk_seq_sup (stmtFx ctx (.branch redGuard [redAlloc, redInit, redLoop, redStore] [])
    lib) (Nested.walkL ctx [] (Nested.check ctx layout p) ((genBodyC cfg clearCfg).drop 9) []
      (.leaf (Nested.check ctx layout p []) []) lib) (p.frame σ)
  refine ⟨⟨r1.trans r2, w1.trans w2⟩, fun W R W' R' hW hR hK => ?_⟩
  refine walkAt_seq (by simp [LocalWord.writeback, Fx.ok]) (by simp [LocalWord.writeback, Fx.ok])
    fun f hf => ?_
  rw [hwb] at hf
  cases hf
  refine walkAt_seq (hW.trans Set.subset_union_left) (hR.trans Set.subset_union_left) fun g hg => ?_
  obtain ⟨hw', hr'⟩ := hK g hg
  exact ⟨hw'.trans Set.subset_union_right, hr'.trans Set.subset_union_right⟩

/-- UNSIGNED helper (round 34). **The post-barrier `OccSim` (`hocc` of
`genK22C_expPost_localStep`) from the reduction and the tail.** At a cursor holding `k22ExpPost`
(no signal, no pending result) of thread `(layoutCta rank bx, tx / 32, tx)`: if the reduction
branch at the cursor's frame has the hand footprint (forward, `hfw`/`hfr`, the form of
`genK22C_expRed_post_fp`; converse, `hhit`, the form of `genK22C_expRed_hits_hand`) and the rest
of the walk (`DL:110–116`, the `DL:118` branch and after) touches only extra cells (`htail`), then
the segment is related to the hand reduction block for every `seen` and accumulator. -/
theorem genK22C_expPost_occSim (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) (L : LayoutParams)
    (rank : Rank) {bx tx : Nat} {p : Cursor}
    (htodo : p.todo = k22ExpPost cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (σ : DistState)
    (hfw : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2) lib).writes (p.frame σ) ⊆
      {q | tx < L.expertCount bx ∧ (q ∈ regionSet (k22Var ctx `sum) ∨
        q = k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)))})
    (hfr : (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2) lib).reads (p.frame σ) ⊆
      localCells ∪ {q | ∃ i : Nat, i < L.threads ∧ tx < L.expertCount bx ∧
        q = k22φ L (Layout.shExpertAddr rank bx i tx)})
    (hhit : tx < L.expertCount bx →
      (∀ i < L.threads, k22φ L (Layout.shExpertAddr rank bx i tx) ∈
        (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2) lib).reads (p.frame σ)) ∧
      k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) ∈
        (stmtsFx ctx ((armOf (dl95C cfg clearCfg)).drop 2) lib).writes (p.frame σ))
    (htail : ∀ g, (stmtFx ctx (.branch redGuard [redAlloc, redInit, redLoop, redStore] []) lib).run
        (p.frame σ) = .ok g →
      WalkAt (Nested.walkL ctx [] (Nested.check ctx layout p) ((genBodyC cfg clearCfg).drop 9) []
        (.leaf (Nested.check ctx layout p []) []) lib) g (k22Extra L rank) (k22Extra L rank))
    {cl : Set Addr} {c : Cta} {j off : Nat} :
    ∀ seen acc, OccSim (k22φ L) (k22Extra L rank) cl c j off seen
      (.segment (.thread (Layout.layoutCta rank bx) (tx / 32) tx)
        (((Nested.program ctx layout lib).segment (.ok p)).reads σ)
        (((Nested.program ctx layout lib).segment (.ok p)).writes σ))
      (k22RedBlock L rank bx tx acc) := by
  intro seen acc
  obtain ⟨⟨hsr, hsw⟩, hsub⟩ := genK22C_expPost_segFp cfg clearCfg h he ctx layout lib htodo hsig
    hpend σ
  obtain ⟨hW, hR⟩ := hsub _ _ _ _ hfw hfr htail
  have hX := local_mem_k22Extra L rank
  refine k22RedBlock_occSim L rank (fun hc i hi => hsr ((hhit hc).1 i hi))
    (fun hc => hsw (hhit hc).2) (fun q hq => ?_) (fun q hq => ?_)
  · rcases hW hq with ⟨hc, hq' | hq'⟩ | hq'
    · exact .inl (hX (k22Var_local ctx _ hq'))
    · exact .inr ⟨hc, hq'⟩
    · exact .inl hq'
  · rcases hR hq with (hq' | hq') | hq'
    · exact .inl (hX hq')
    · exact .inr hq'
    · exact .inl hq'

/-- The statements after the `DL:95` branch: the head `DL:111–116`, the `DL:118` branch and the
rest. -/
theorem genBodyC_drop9 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) :
    (genBodyC cfg clearCfg).drop 9 = [dl111, dl112, dl113, dl114, dl115, dl116] ++
      .branch rankGuard (armOf (dl118C cfg clearCfg)) [] :: (genBodyC cfg clearCfg).drop 16 := by
  have hc := h.inserted
  obtain ⟨e, r⟩ := cfg
  simp only [dl118C, genBodyC, hc, if_true]
  cases e <;> cases r <;> rfl

/-- Nothing follows the `DL:118` branch. -/
theorem genBodyC_drop16 (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) : (genBodyC cfg clearCfg).drop 16 = [] := by
  have hc := h.inserted
  obtain ⟨e, r⟩ := cfg
  simp only [genBodyC, hc, if_true]
  cases e <;> cases r <;> rfl

/-- The head `DL:111–116` in the bound calculus of its three scalars. -/
theorem k22RankHeadStmts_readsOk :
    ∀ s ∈ [dl111, dl112, dl113, dl114, dl115, dl116], segOk k22Allocs k22RankHeadNames s = Bool.true ∧
      stmtReadsOk k22RankHeadNames s = Bool.true := by
  decide +kernel

/-- UNSIGNED helper (round 34). **The tail after the reduction on an expert CTA** (`DL:110–116`,
the `DL:118` branch and after). From a frame `g` that binds none of the three rank-head scalars to a
region outside `k22Extra` (`hP`) and binds `bx`, `experts_per_sm = 4`, `num_experts`,
`ranks_per_sm = 8` and `num_ranks` with the `int32` guards of `genK22_rankHead6_ok`: the head
`DL:111–116` runs and touches only extra cells, and on an expert CTA (`bx < ceildiv(num_experts,
4)`) its `rank_begin_idx` is negative, so the `DL:118` guard is false and the arm is skipped;
nothing follows the branch (`genBodyC_drop16`). -/
theorem genK22C_expPost_tail (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (L : LayoutParams) (rank : Rank) (ctx : Worker)
    (hctx : ctx.allocs = k22Allocs) (htid : ctx.tid.isSome = Bool.true)
    (hst : ctx.storage `rank_begin_idx ≠ ctx.storage `rank_end_idx)
    (chk : List Statement → Expr.Frame → Except String Unit) {g : Expr.Frame} {bx ne nr : Int}
    (hP : RegionsIn k22RankHeadNames (k22Extra L rank) g)
    (hbx : g.names.lookup `bx = some (.integer bx))
    (heps : g.names.lookup `experts_per_sm = some (.integer 4))
    (hne : g.names.lookup `num_experts = some (.integer ne))
    (hrps : g.names.lookup `ranks_per_sm = some (.integer 8))
    (hnr : g.names.lookup `num_ranks = some (.integer nr))
    (hner : -2^31 ≤ ne ∧ ne + 4 < 2^31) (hnrr : -2^31 ≤ nr ∧ nr < 2^31)
    (hrb : -2^31 ≤ (bx - (ne + 3) / 4) * 8 ∧ (bx - (ne + 3) / 4) * 8 + 8 < 2^31)
    (hexp : bx < (ne + 3) / 4) :
    WalkAt (Nested.walkL ctx [] chk ((genBodyC cfg clearCfg).drop 9) [] (.leaf (chk []) [])
      (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan)) g (k22Extra L rank)
      (k22Extra L rank) := by
  set lib := Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding k22Plan
  have hX := local_mem_k22Extra L rank
  obtain ⟨-, -, -, -, -, -, hb118, -, hs118, -⟩ := genK22C_body_split cfg clearCfg h he hr
  rw [genBodyC_drop9 cfg clearCfg h, walkL_append]
  refine walkAt_plain ctx [] chk lib _ _ _ g (by decide +kernel)
    (fun s hs => stmtFx_boundedR hX ctx k22Plan s (by rw [hctx]; exact (k22RankHeadStmts_readsOk s hs).1)
      (k22RankHeadStmts_readsOk s hs).2) hP fun g' hg' hP' => ?_
  obtain ⟨g'', e'', hrb'', hre'', -⟩ := genK22_rankHead6_ok ctx lib hctx htid hst g hbx heps hne hrps
    hnr hner hnrr hrb
  rw [e''] at hg'
  cases hg'
  rw [Nested.walkL]
  refine walkAt_branch ctx [] chk lib hs118 hb118 (valReads_sub hP' rankGuard (by decide +kernel))
    fun b hb' => ?_
  rw [eval_rankGuard hrb'' hre''] at hb'
  have hneg : ¬ ((bx - (ne + 3) / 4) * 8 ≥ 0) := by omega
  have hb0 : b = Bool.false := by
    injection hb' with h1
    injection h1 with h2
    rw [← h2, decide_eq_false hneg, Bool.false_and]
  subst hb0
  show WalkAt (Nested.walkL ctx [] chk [] _ _ lib) g' _ _
  rw [Nested.walkL, genBodyC_drop16 cfg clearCfg h, Nested.walkL]
  exact walkAt_leaf _ _ _ _ _

/-- UNSIGNED helper (round 34). **`LocalStep` after the DL-85 expert barrier with `hocc`
discharged** down to the reduction's and the tail's footprint at the cursor's frame:
`genK22C_expPost_localStep` with `hocc` from `genK22C_expPost_occSim` (the cursor's `todo` and
signals from the relation's `K22PostPin`). Named premises: `hfin`, `hpend` (the resumed cursor has
no pending result), the reduction's forward footprint `hfw`/`hfr` (`genK22C_expRed_post_fp`), its
converse inclusions `hhit` (`genK22C_expRed_hits_hand`, under `K22RedSums`) and the tail `htail`
(`genK22C_expPost_tail`). -/
theorem genK22C_expPost_localStep_fp (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (initH : DistState)
    {s s' : Config (Except String Cursor)} {u : Config K22PC} {bx tx : Nat} {a : ScaleArgs}
    {p : Cursor} (hR : K22SimRel cfg clearCfg L rank initH s u) (hth : threads a.threadAgent = some a)
    (hagt : a.threadAgent = .thread (Layout.layoutCta rank bx) (tx / 32) tx)
    (hsm : bx < L.smBegin) (hb : bx < L.numSMs) (htx : tx < L.threads)
    (hpc : s.pc (.thread (Layout.layoutCta rank bx) (tx / 32) tx) = some (.ready (.ok p)))
    (hhand : u.pc (.thread (Layout.layoutCta rank bx) 0 tx) = some (.ready (afterWaitPC L bx tx)))
    (hfin : (Nested.program a.worker a.signalRegion
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).next
        (.ok p) s.mem = .finish)
    (hpend : p.pending = none)
    (hfw : (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes
          (p.frame s.mem) ⊆
      {q | tx < L.expertCount bx ∧ (q ∈ regionSet (k22Var a.worker `sum) ∨
        q = k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)))})
    (hfr : (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).drop 2)
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).reads
          (p.frame s.mem) ⊆
      localCells ∪ {q | ∃ i : Nat, i < L.threads ∧ tx < L.expertCount bx ∧
        q = k22φ L (Layout.shExpertAddr rank bx i tx)})
    (hhit : tx < L.expertCount bx →
      (∀ i < L.threads, k22φ L (Layout.shExpertAddr rank bx i tx) ∈
        (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).drop 2)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).reads
            (p.frame s.mem)) ∧
      k22φ L (Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) ∈
        (stmtsFx a.worker ((armOf (dl95C cfg clearCfg)).drop 2)
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).writes
            (p.frame s.mem))
    (htail : ∀ g, (stmtFx a.worker (.branch redGuard [redAlloc, redInit, redLoop, redStore] [])
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)).run
          (p.frame s.mem) = .ok g →
      WalkAt (Nested.walkL a.worker [] (Nested.check a.worker a.signalRegion p)
        ((genBodyC cfg clearCfg).drop 9) []
        (.leaf (Nested.check a.worker a.signalRegion p []) [])
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding k22Plan)) g
        (k22Extra L rank) (k22Extra L rank))
    (hstep : step (genLaunchC env σ threads cfg clearCfg) s
      (.agent (.thread (Layout.layoutCta rank bx) (tx / 32) tx)) s') :
    LocalResult (Layout.k22Launch L rank {}) (K22ThreadSim cfg clearCfg L rank) (K22Occ L rank)
      s s' u (Layout.layoutCta rank bx) tx := by
  have hk0 : k22J L bx = 0 := by simp [k22J, hsm]
  have hS := k22Seen_of_rel hR (bx := bx) (tx := tx) (by rw [hpc]; rfl)
  rw [hpc, hhand] at hS
  obtain ⟨htodo, hsig, -⟩ := (hS.2.2.2.2.2.2 hk0).2.2.2 p rfl rfl
  exact genK22C_expPost_localStep env σ threads cfg clearCfg L rank initH hR hth hagt hsm hb htx hpc
    hhand hfin (genK22C_expPost_occSim cfg clearCfg h he a.worker a.signalRegion _ L rank htodo hsig
      hpend s.mem hfw hfr hhit htail) hstep

/-- UNSIGNED (round 34). The frame facts the head `DL:111–116` needs on an expert CTA (the
premises of `genK22_rankHead6_ok` and `bx < ceildiv(num_experts, 4)`). -/
def K22RankHeadIn (g : Expr.Frame) (bx ne nr : Int) : Prop :=
  g.names.lookup `bx = some (.integer bx) ∧ g.names.lookup `experts_per_sm = some (.integer 4) ∧
    g.names.lookup `num_experts = some (.integer ne) ∧
    g.names.lookup `ranks_per_sm = some (.integer 8) ∧ g.names.lookup `num_ranks = some (.integer nr) ∧
    (-2^31 ≤ ne ∧ ne + 4 < 2^31) ∧ (-2^31 ≤ nr ∧ nr < 2^31) ∧
    (-2^31 ≤ (bx - (ne + 3) / 4) * 8 ∧ (bx - (ne + 3) / 4) * 8 + 8 < 2^31) ∧ bx < (ne + 3) / 4

/-- UNSIGNED helper (round 34). **`hfin`: the cut after `k22ExpPost` is `.finish`.** At a cursor
holding `k22ExpPost` (no signal, no pending result, no terminal action), if every frame the
reduction branch ends in has `K22RankHeadIn`, then the walk either fails (and the program finishes)
or runs the reduction, the head `DL:111–116` and the skipped `DL:118` branch to the end of the body
with nothing left, so the next event is `.finish`. -/
theorem genK22C_expPost_fin (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (he : cfg.expertBarrier = Bool.true)
    (hr : cfg.rankBarrier = Bool.true) (ctx : Worker) (hctx : ctx.allocs = k22Allocs)
    (htid : ctx.tid.isSome = Bool.true)
    (hst : ctx.storage `rank_begin_idx ≠ ctx.storage `rank_end_idx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (htodo : p.todo = k22ExpPost cfg clearCfg) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (σ : DistState)
    (hg : ∀ g, (stmtFx ctx (.branch redGuard [redAlloc, redInit, redLoop, redStore] []) lib).run
      (p.frame σ) = .ok g → ∃ bx ne nr : Int, K22RankHeadIn g bx ne nr) :
    (Nested.program ctx layout lib).next (.ok p) σ = .finish := by
  have hnest : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true := by
    rw [Cursor.code, htodo, hsig]
    exact k22ExpPost_nested cfg clearCfg h he
  have hw : Nested.walk ctx layout p lib =
      .seq (LocalWord.writeback ctx p.pending)
        (Nested.walkL ctx p.signals (Nested.check ctx layout p) p.todo []
          (.leaf (Nested.check ctx layout p []) []) lib) := by
    unfold Nested.walk
    rw [if_pos hnest]
  have hwb : (LocalWord.writeback ctx none).run (p.frame σ) = .ok (p.frame σ) := by
    simp [LocalWord.writeback, Fx.ok]
  obtain ⟨-, -, -, -, -, -, hb118, -, hs118, -⟩ := genK22C_body_split cfg clearCfg h he hr
  have key : ∀ fr, (Nested.walk ctx layout p lib).run (p.frame σ) = .ok fr → fr.2 = [] := by
    intro fr hfr
    rw [hw, hpend, hsig, htodo, k22ExpPost_eq cfg clearCfg he, Nested.walkL,
      walkS_plain ctx [] _ lib (by decide +kernel)] at hfr
    obtain ⟨f0, hf0, hfr⟩ := Expr.bind_ok hfr
    rw [hwb] at hf0
    cases hf0
    obtain ⟨g, hgr, hfr⟩ := Expr.bind_ok hfr
    obtain ⟨bx, ne, nr, hbx, heps, hne, hrps, hnr, hner, hnrr, hrb, hexp⟩ := hg g hgr
    rw [genBodyC_drop9 cfg clearCfg h, walkL_append, walkL_plain ctx [] _ lib _ _ _ (by decide +kernel)]
      at hfr
    obtain ⟨g'', e'', hrb'', hre'', -⟩ := genK22_rankHead6_ok ctx lib hctx htid hst g hbx heps hne hrps
      hnr hner hnrr hrb
    obtain ⟨g3, hg3, hfr⟩ := Expr.bind_ok hfr
    rw [e''] at hg3
    cases hg3
    have hneg : ¬ ((bx - (ne + 3) / 4) * 8 ≥ 0) := by omega
    rw [Nested.walkL, Nested.walkS, if_neg (by rw [hs118]; decide), if_pos hb118] at hfr
    obtain ⟨x, hx, hfr⟩ := Expr.bind_ok hfr
    change Expr.eval g'' rankGuard = .ok x at hx
    rw [eval_rankGuard hrb'' hre'', decide_eq_false hneg, Bool.false_and] at hx
    cases hx
    rw [genBodyC_drop16 cfg clearCfg h] at hfr
    simp only [Nested.walkL, Walk.leaf, Functor.map, Except.map] at hfr
    split at hfr
    · cases hfr
    · cases hfr
      rfl
  show ((Except.ok p : Except String Cursor) >>= fun p => (Nested.walk ctx layout p lib).run (p.frame σ) >>=
    fun fr => (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  simp only [bind, Except.bind]
  cases hrun : (Nested.walk ctx layout p lib).run (p.frame σ) with
  | error e => rfl
  | ok fr =>
    have hfr := key fr hrun
    obtain ⟨g, r⟩ := fr
    simp only at hfr
    subst hfr
    simp [Cursor.cutAfter, Nested.resume, Cursor.rest, hterm]
    rfl

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
