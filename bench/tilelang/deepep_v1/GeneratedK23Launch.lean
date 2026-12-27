import bench.tilelang.deepep_v1.ReachWrap
import bench.tilelang.deepep_v1.NestedScopedReach
import bench.tilelang.deepep_v1.UnrollScopedReach
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.TileLang.Scale.BlocksCutMeta
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Dist.Roster
import VeriTile.TileLang.Scale.WalkFootprint
import VeriTile.TileLang.Scale.BuilderHome
import VeriTile.TileLang.Scale.WriteFootprint
import VeriTile.TileLang.Scale.WalkFacts

/-! # #2597 K23: the generated per-thread launch of `notify_dispatch_main`, and its wrapper

UNSIGNED, CANDIDATE, NO CLAIM. Owner list 81 item 6a: the K23 generated launch on main (F21
landed), with the K24 package's construction. It states no ledger result, changes no signed
statement and no frozen definition.

**The generated launch.** `genK23Launch` is `Nested.threadLaunchAtCells` (F15 with the F20
cell-aware DL-120 check) on the body that the front end produces from the quoted patched
reference `References.NotifyDispatchPatched.programP1` (F9, the K23 repaired variant):

- `k23Scoped`, `k23Allocs`: the Scoped lowering `Program.threadBody` (F14) of the reference, its
  code and its three allocations (`barrier_acq`, `sum`, `cnt`); checked by `#guard`, because
  `Program.threadBody` uses well-founded recursion and the kernel does not reduce it.
- `k23Code`: `Nested.hoists k23Scoped` (F16): the two memory-reading `T.st` values of `DD:66` and
  `DD:68` are bound to `MemCut.valueName` first. Checked by `#guard` and by `k23Code_eq`.
- `facts`: the launch facts before the body. The factory parameters (`num_ranks = N`,
  `num_experts = E`, `num_channels = C`, `expert_alignment = A`), which the caller specializes;
  the factory statements before the prim_func, quoted as they are (`threads = 128`,
  `num_local_experts = num_experts // num_ranks`, `num_warps = threads // 32`), except the
  dynamic shape `num_tokens = T.dynamic("num_tokens")`, which the caller specializes to
  `num_tokens = T`; the rewrite P1′ of DL-166 (owner list 80 item 1 (c)), `rank = T.get_rank()`
  at the head of the body, with the scalar parameter `rank` removed (the threads bind no `rank`
  tensor); the F5 block thread count (128); the F1 world size and the DeepEP 9ba8a605 reading tag;
  and the F4 rendezvous facts (key `0`, `128 * N` arrivals per epoch: the threads of CTA `bx = 0`
  of every rank). `facts_factory` checks the quoted factory statements by `#guard`.
- `genThreads`: thread `tx < 128` of CTA `bx ≤ N` (`T.Kernel(num_ranks + 1, threads=threads)`) on
  rank `r < N`, under its own warp index `tx / 32`.

P1′ is applied here, at the launch, because it is not implemented in the front end yet (DL-166):
the quoted reference still elaborates with P1 (DL-150), whose tensor parameter `rank` no
statement of the code uses as a tensor. The declared host premise of DL-166 (the host passes this
rank's index as `rank`) is what makes `rank = T.get_rank()` the source's value.

**Proved here** (symbolic in `N`, `E`, `C`, `A`, `T`, the fill plan and the environment):
`genK23_uniform_at` (the cell-aware DL-120 check passes at one configuration; symbolically it is the premise `K23Uniform`), `genK23_program`, `genK23_start`,
`genK23_start_some`, `genK23_localNext` (the `localNext` field of `SoundLaunch`) and
`genK23_pidLength` (the `pidLength` field, under the named premise `K23GridRank`).

**Round 11 (#2961 P14).** The body has one warp exchange site, `DD:111` (`rewrite_genBody`), so
every thread starts at `WarpShuffle.generatedStart` (`genK23_start`, by the landed
`Nested.threadLaunchAtCells_start_warp`): the site-0 counter store `occ0` comes first and the
exchange cells `wxs` are bound in front of the start names (`genK23_start_eq`). CTA 0 runs from
its start cursor to the `DD:70` arrival as one run of its own events (`genK23_cta0_run_lt`,
`genK23_cta0_run_ge`); the CTAs `bx ≥ 1` meet the refusal `dd110_refused` at `DD:110`.

**Round 12.** The CTA 0 runs go on through the `DD:70` return (`genK23_cta0_run_lt70`,
`genK23_cta0_run_ge70`). Their traces are `k23Own` with quiet middle entries
(`pathTrace_run_lt70`, `pathTrace_run_ge70`), each keeps the discipline under `K23Roster`
(`k23Own_disc`), and so does every trace whose per-agent entries are prefixes of such traces
(`k23Cta0_interleave_disc`).

**Round 13.** The run-to-trace link: a uniform walk of one agent's own events (`UWalk`) bounds
the agent's entries in every run of a launch where only threads start (`Run.k23_ownWalk`: a prefix
of the walked trace, or an extension of it). Every start of a CTA 0 thread walks `k23Own2`
under the named memory premise `K23CellsInt` (`genK23_uwalk`), so in every run its entries are a
prefix of `k23Own2` or extend it (`genK23_cta0_link`), and the CTA 0 entries of every run in which
no CTA 0 thread ran past its walked events keep the discipline under `K23Roster`
(`genK23_cta0_rosters`). The walk after the `DD:70` return reaches patched `74` for `tx ≥ N`: the
allocation of `barrier_acq` runs, the acquire branch is skipped, and the `T.sync_threads()`
arrival and return follow (`genK23_sync74_arrive_ge`, `genK23_sync74_return_ge`). Open: the
acquire load of patched `72`–`73` for `tx < N` and the rest of patched `74`–`107` (`prefix73`,
`expert80`, the second `T.sync_threads()`, `copy91`, the clears, `DD:99`), which lift the
not-past premise of `genK23_cta0_rosters`; and the CTAs `bx ≥ 1` (`K23BxRestRoster`, held until
#2887 lands).

**Round 14.** Patched `71`–`74` for `tx < N`. The `barrier_acq` region of patched `71` is one int32
cell in the thread's `local` space (`acqFrame_eq`), so the patched `73` load cut resolves: one
acquire, system-scope load of `barrier_signal[tx]` on the thread's own rank (`ld72_ok`,
`genK23_ld72_next`). Its continuation either fails, which finishes the thread, or assigns the
returned int32 to `barrier_acq[0]` (`k72_spec`); the `T.sync_threads()` arrival and return of
patched `74` follow (`genK23_sync74_arrive_lt`, `genK23_sync74_return_lt`). The walk of every
CTA 0 thread now reaches the patched `74` return (`genK23_uwalk3`, trace `k23Own3`), with the link
`genK23_cta0_link3`, the discipline `k23Own3_disc` and `genK23_cta0_rosters3`, whose not-past
hypothesis now allows every CTA 0 thread to run through patched `74`. Open: the rest of the
branch (`prefix73`, `expert80`, the second `T.sync_threads()`, `copy91`, the clears, `DD:99` and
patched `104`–`107`), whose segments read memory (int32 overflow checks), and which would remove
that hypothesis.

**Round 15.** `DD:73`–`DD:87`. The local segment `prefix73`, `expert80` reads `per_rank_buffer` and
`per_expert_buffer` and adds in int32 with overflow checks, so it runs under the named memory
premise `K23SumsInt` (satisfiable: `k23SumsInt_sat`, at `N = C = 1`): the int32 prefix sums of
column `tx` of both buffers stay in int32, `expert_alignment` is positive, and the `T.ceildiv`
intermediate `sum + A` and the product `ceildiv(sum, A) * A` stay in int32. The two serial loops
are folded (`fold73`, `fold80`), the segment runs (`prefix73_run`, `expert80_run`, `seg73_run`),
and the second `T.sync_threads()` follows, with halves `2` and `3` (`genK23_sync87_arrive`,
`genK23_sync87_return`, `genK23_uwalk87`). The walk of every CTA 0 thread now reaches the `DD:87`
return (`genK23_uwalk4`, trace `k23Own4`, premise `K23G4`), with the link `genK23_cta0_link4`, the
discipline `k23Own4_disc` and `genK23_cta0_rosters4`, whose not-past hypothesis now allows every
CTA 0 thread to run through `DD:87`. The round 13 walks `genK23_uwalk_iters`, `genK23_uwalk_lt_tl`
and `genK23_uwalk_ge` are now corollaries of versions under any premise implying `K23CellsInt`
(`genK23_uwalk_itersG`, `genK23_uwalk_lt_tlG`, `genK23_uwalk_geG`), with their statements
unchanged. Open: `copy91`, the clears, `DD:99` and patched `104`–`107` through `.finish`, which
would remove that hypothesis.

**Round 16.** `DD:91`–`DD:99`, patched `104`–`107` and `.finish`. `copy91` and the clears are per-thread
F10c/F10 contracts whose admission reads the fill plan's `(lo, n, v)` entry for the destination and
no memory, so they run under the named plan premise `K23Plan` (the thread range `[0, 128)` for
`rank_prefix_matrix` and the four channel buffers on every rank; satisfiable: `k23Plan_sat`, with
`(0, 128, v)` for every vector width `v`): `copy91_run`, `clear_run`, `seg91_run`. The second
`T.barrier_blocks` (`DD:99`, checked against the pinned `dispatch.py`) gives the word release for
`tx < N` and rendezvous halves `4` and `5` (`genK23_dd99_word`, `genK23_dd99_arrive_lt`,
`genK23_dd99_arrive_ge`, `genK23_dd99_return`). Patched `104`–`107` have the shape of patched
`71`–`74`: the acquire load for `tx < N` (`genK23_ld105_next`), then block-barrier halves `4` and
`5` (`genK23_sync107_arrive_lt`, `genK23_sync107_arrive_ge`, `genK23_sync107_return`), after which
the thread finishes (`genK23_finish107`). The walk therefore ends in `.finish` (`genK23_uwalk99`,
`genK23_uwalk5`, trace `k23Own5`), and the link `genK23_cta0_link5` gives a prefix of `k23Own5` in
every run, with no extension case. `genK23_cta0_rosters5` is the CTA 0 rosters theorem without the
not-past hypothesis, under `K23Plan` and `K23G4`. Open: the CTAs `bx ≥ 1` (`K23BxRestRoster`, held
for #2887); `dd110_refused` is kept.

**Round 17.** The run invariant `hG` of `genK23_cta0_rosters5` asks for `K23G4` at every reachable
memory of the launch's own runs, so it is possibly vacuous and stronger than the source needs (it
must hold after the thread's own `DD:75` rewrite; see `K23SumsInt`). `UWalkY` is the walk with a
premise per entry, read only at the memory where the segment before that entry runs;
`Run.k23_ownWalkY` is its run-to-trace link. `K23SegPre` names the per-entry premise of a CTA 0
thread (the `DD:66` cell before the `DD:66` store, each `DD:68` cell before its store,
`K23SumsInt` before the `DD:87` arrival), and `k23SegPre_of_G4` shows it is weaker than `K23G4`.
`genK23_uwalk5Y`, `genK23_cta0_link5Y` and `genK23_cta0_rosters5Y` restate the round 16 results
under it, with `hSeg` in place of `hG`; `genK23_cta0_rosters5_of_Y` recovers
`genK23_cta0_rosters5`. The `N = 2` instance (`E = 2`, `C = A = T = 1`, plan `(0, 128, 1)`, the
environment roster `k23N2Roster`) discharges `K23Roster`, `K23Plan`, `K23Sizes` and `N ≤ E`
(`k23N2_roster_sat`, `genK23_cta0_rosters5_N2`, `genK23_cta0_rosters5Y_N2`), and `K23G4` at the
all-zero initial memory (`k23N2_zeroMem_G4`). Open: `hG` and `hSeg`, which need the writes of
every agent, including the CTAs `bx ≥ 1` (held for #2887).

**Round 18 (#2971, #2973).** The footprint-scoping lemmas `Unroll.program_segment_home` and
`threadLibraryAt_contractsHome` apply to the generated launch without walking any CTA: every
tensor of rank `r` is a global region at `r` (`genK23_tensorsHome`), the start names are `Home`
(`genK23_start_home`), so every footprint cell of the start segment of every thread, of every CTA
`bx ≤ N`, is `AccessibleAt symm` for every `symm` (`genK23_start_segment_home`). In every run, a
segment step of any agent changes only cells `AccessibleAt l.symm` for that agent
(`genK23_segment_writes_acc`, from `genK23_footReach_all` and the step's `access` premise). This
static set does not separate the `num_tokens_*` cells: every own-rank global cell is in it
(`genK23_acc_num_tokens`). It excludes only the cells of a non-symmetric region on another rank
(`genK23_remote_not_acc`, `genK23_segment_remote_frame`). So the disjointness that would discharge
`hSeg` does not follow from these lemmas; it needs a name-level write footprint of the walk and an
event-level footprint of the cuts, which are not on the fork. `hSeg` and `hG` stay open, and the
"possibly vacuous" marks of round 17 stay.

**Round 19 (#2985 P17).** P17's name-level write footprint and event frames give the frame of the
`num_tokens_*` input columns that parts 1 and 2 of `K23SegPre` read. The step frame is proved here by
cases on the step, with `FootprintSound` only at reachable ready cursors (`genK23_footReach_all`),
not by `step_cell_frame`, which asks for it at every cursor. The start code stores to no
`num_tokens_*` name (`k23StartTodo_noNT`, by `decide`), so the start segment of every thread of every
CTA, including `bx ≥ 1`, writes no `num_tokens_*` cell (`genK23_start_segment_notNT`, from
`Unroll.program_segment_writes_thread`), and a `T.st` cut whose operands name no such buffer writes none
(`genK23_st_notNT`, from `resolveSt_writes`). In every run these cells keep their initial values
under two obligations at the reachable states, `K23SegNT` (segments) and `K23GrpNT` (groups: no
such write cell and no `initiate`, so no transfer is ever pending, `genK23_pending_nil`)
(`genK23_nt_frame`). Under them and the input premise `K23NTIn`, `hSeg` reduces to its part 3
(`genK23_hSeg_of`, `genK23_cta0_rosters5_nt`). `K23SegNT` follows from the cursor invariant
`K23NTInv` at the reachable cursors (`genK23_segNT_of_inv`), which holds at every start cursor
(`genK23_start_inv`). Open: the invariant through `next` and `K23GrpNT`, which need the walk's
residual store names and the write cells and continuations of the rendezvous, word-release and
block-barrier cuts, not on the fork; part 3, which reads columns other ranks store to.

**Round 22.** The site obligation `K23SiteNames` of round 21 holds with no premise
(`genK23_siteNames`): no reachable cursor's code holds a `T.atom_add` or a `T.put_warp` at any
depth (`NCL`, `genK23_reach_clean`), because the start code has none (`k23StartTodo_namesCut`) and
`walk_clean` and `cutIn_clean`, K23-local restatements of `Unroll.walk_rest` and
`Unroll.cutIn_todo` for this predicate, keep it. So `hinv` and `K23SegNT` hold with no premise
(`genK23_hinv`, `genK23_segNT`), and the CTA 0 rosters need only `K23GrpNT`, `K23SegCol`,
`K23GrpColR` and the input premises (`genK23_cta0_rosters5YP_initS`, `_N2S` at `N = 2`).


**Round 26.** No reachable cursor binds a pinned name again (`genK23_reach_npb`): after the
plain prefix of the start code (`occ0`, the lowered facts, `DD:56`, `DD:57`, which bind `rank`
and `tx`), no statement of any reachable cursor's code binds or rebinds `tx`, `rank`,
`per_rank_buffer` or `per_expert_buffer` (`NPB`, `k23Start_npb`). The closure restates the round
22 `NCL` closure (`walkL_npb`, `cutIn_npb`, `genK23_next_npb`); its new step is the frame lemma
(`walkL_npb`, second part): the names a walk of a loop body adds are names the body rebinds, so
the prefix a unit-iteration stop replays from the frame binds no pinned name either. This gives
the `NoPinBind` premise of `program_segment_cells` at every continuation
(`genK23_cont_noPinBind`, `genK23_cont_cells`); the `Pinned` premise is still named there.


**Round 27.** Every reachable cursor but the start cursor pins `k23P`: `tx` to the thread index,
`rank` to `r` and the two column buffers to rank `r`'s buffers (`genK23_reach_pin`). The start
segment's walk runs the plain prefix, which binds `rank` and `tx` (`k23Pre_pins`), then walks
the `bx` branch under `walk_pin` (`genK23_start_walk`); every later walk keeps the pins
(`walk_pinned`), and every cut continuation keeps the terminal and the pinned bindings of the
walk's frame (`resolveCut_pin`, `cutIn_pin`: a phase or words binding in front, or the frame
restored by `exitTo`). This discharges `hpin` (`genK23_cont_pinned`, `genK23_cont_cellsP`,
`genK23_ready_cells`). A second closure, `NCB` (restating `NCL`), shows that every indexed store
into a column buffer of every reachable code is an update of `per_rank_buffer[i, tx]`
(`genK23_ready_colStore`, `genK23_cont_colStore`), so the segment's column-buffer store cells are
cells of `per_rank_buffer[i, tx]` at a frame pinning `k23P` (`genK23_ready_cellsCol`). Not yet
shown: that no other name is bound to a column buffer region, that no call of the code writes a
column cell, the `DD:75`-before-`DD:87` clause and `K23SegCol`.

**Round 28.** The alias invariant `ColOK`: every cursor of every reachable state, of every thread
of every CTA, binds a buffer in a column region only to `per_rank_buffer` or `per_expert_buffer`
(`genK23_reach_colOK`); the walk keeps it together with the pins (`walk_pinCol`, frames of
`CellOfC`). The per-thread call contracts write only cells of the buffers their operands name, and
`T.copy` only its `dst` (`threadLib_call_writes`, `threadCopy_writes_dst`); a third closure, `NCB2`,
shows that the only tile-operator call with a column operand is the `DD:91` copy, whose `dst` is
`rank_prefix_matrix` (`nc2_call`, `copy91_call`). So at every reachable ready cursor but the start,
a segment write into a global column-region cell is a `DD:75` cell `per_rank_buffer[i, tx]` at a
frame pinning `k23P` (`genK23_ready_colOnly`), a column cell of `(r, tx)` is written only by a thread
of rank `r`, and no segment writes a `per_expert_buffer` column cell (`genK23_ready_colOwner`).
Not yet shown: the start segment, the `DD:75`-before-`DD:87` clause and `K23SegCol`.

**Round 29.** The start segment of CTA 0 writes no column cell: its walk runs the start prefix,
takes the `bx == 0` arm and stops at the `DD:61` rendezvous (`start0_walkPin`), and the prefix
stores into no column buffer and calls nothing with a column operand (`genK23_start0_notCol`). So
`genK23_ready_colOnly` holds at every reachable ready cursor of CTA 0, the start included, and at
every one but the start of a CTA `bx ≥ 1` (`genK23_ready_colOnlyZ`; the start segments of the CTAs
`bx ≥ 1` are held for #2887). A column cell of `(r, tx)` is written only by thread `tx` of rank `r`
(`genK23_ready_colOwnerZ`, from `indexCell_idx2`). `K23SegCol` follows from two named obligations,
`K23ColPos` (the writer is in CTA 0, has run `k23Own3`, and its next event is the `DD:87` arrival)
and `K23RestStartCol` (the start segments of the CTAs `bx ≥ 1`) (`genK23_segCol_of`). The
reachability and input premises that are shown hold at the `N = 2` witness (`k23N2_premises_sat`).
Not yet shown: `K23ColPos`, `K23RestStartCol`, the `genK23_order70H` post-store frame and the
`K23MixIn` narrowing.

**Round 30.** The walk bound before the first stop: a segment writes only cells of the statements
its walk runs before the first site, the cursor's `code` (`walk_pinColW`, by `walkL_recS`, the
recursion of `Unroll.walkL_rec` that also records that a run statement is no stop). At a reachable
ready cursor but the start, a column write comes from a `DD:75` store in that code
(`genK23_ready_colCode`), so a cursor whose code stores into no column buffer writes no column cell
(`genK23_ready_notColCode`). `UWalkQ` is `UWalk` with a clause on every program state the walk
reaches; `Run.k23_linkQ` carries it along every run. `K23ColPos` follows from two named
obligations (`genK23_colPos_of`, and `K23SegCol` by `genK23_segCol_ofQ`): `K23WalkQ` (each CTA 0
start walks `k23Own5` with `K23PosQ`: every reached cursor writes no column cell or is the cursor
after the patched `74` return, read by `genK23_sync87_arrive`) and `K23RestCol` (no reachable
segment of a CTA `bx ≥ 1` writes a column cell; held for #2887; it implies `K23RestStartCol`).
`K23WalkQ` holds (`genK23_walkQ`): the round 13–16 walks are copied with the clause at each
cursor (`genK23_uwalk5Q` and the six walks it composes); a cursor's code is read by evaluation, the
`DD:68` loop cursors by `cIt_noCol`, the cursors after an acquire load by `k72_noCol`, the start
by `genK23_start0_notCol`. So `K23ColPos` (`genK23_colPos`) and `K23SegCol` (`genK23_segColQ`)
hold under `K23G4` along the run and `K23RestCol` (held for #2887). Not yet shown: `K23RestCol`,
the `genK23_order70H` post-store frame and the `K23MixIn` narrowing.
**Round 31.** One induction along the run carries `K23G4` and the CTA 0 column frame together,
which breaks the `hG` ↔ `K23SegCol` circle: `K23G4` at each step comes from a column invariant,
and the column frame at each step from the link invariants of every CTA 0 thread
(`genK23_runJ_step`, `genK23_runInv`, with the named column invariant `K23ColInv`;
`genK23_hG_of`, `genK23_segColR`). The `DD:73`–`DD:86` segment leaves the `DD:74` prefix sums in
its column (`genK23_seg75_val`, by `prefix73_runV`, `expert80_runF` and `seg_flat`). The round 30
walk is copied with a data clause (`K23PQ`, `genK23_walkQD`): the `DD:66` and `DD:68` column
stores store the int32 truncation of a `num_tokens_*` cell read in the same segment. From a
memory whose `num_tokens_*` and column cells are int32 zeros, for every `N` with `0 < A`, every
run keeps the columns zero, and `K23G4` along the run, `K23GrpColR` (stored value `0`) and
`K23SegCol` hold (`genK23_runInvD`, `genK23_hG_zero`, `genK23_grpColR_zero`,
`genK23_segCol_zero`), given the CTAs `bx ≥ 1` as two named premises held for #2887: `K23RestCol`
(their segments) and `K23RestColG` (their groups write no column cell). At the `N = 2` witness
from `zeroMem` these give `K23G4` along every run, `K23SegCol`, `K23GrpColR` and the CTA 0
rosters, and so `hSeg` and `h107`, with only those two premises (`genK23_N2_runInv`,
`genK23_cta0_rosters_N2D`, `genK23_hSeg_N2`, `genK23_h107_N2`); the
earlier form under `K23GrpColR` is `genK23_hG_N2`. Not yet shown: `K23RestCol`, `K23RestColG`,
the `genK23_order70H` post-store frame and the `K23MixIn` narrowing.
**The wrapper (owner list 81 item 14, option (d)).** `k23WrapLaunch` is
`ReachWrap.wrapLaunch genK23Launch`. `k23Wrap_soundLaunch` assembles its `SoundLaunch` with
`localNext` and `pidLength` discharged; the open K23 obligations are its hypotheses, each at
reachable program states only: `footprints` (`K23FootReach`), the CAS shape of groups
(`K23CasReach`), the actor of group members (`ReachWrap.OwnActor`), and `rosters`.
`k23Wrap_implementsAll` reduces `ImplementsAll` of the wrapper to the same obligations plus DRF,
`¬ Fault` and the postcondition of the generated launch. The simulation from generated runs to
wrapper runs is `ReachWrap.wrap_run_rev_initial`, and its converse `ReachWrap.wrap_run_sim`.

**Not proved here:** any of those hypotheses; the per-thread stages of K23 (the analogue of the
K24 `Stage` analysis); the simulation onto the hand model `repairedK23Launch`; the CTAs
`bx ≥ 1` (`DD:100`–`DD:118`), which the hand model does not have. -/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The generated body -/

private abbrev vi (n : Name) : Value := .ident n
private abbrev vz (i : Nat) : Value := .integer i
private abbrev bin (o : Binary) (a b : Value) : Value := .binary o a b
/-- A read `n[i, …]`. -/
private def rd (n : Name) (is : List Value) : Value := .index n (is.map Index.atIndex)
/-- A place `n[i, …]`. -/
private def wr (n : Name) (is : List Value) : Place := .index n (is.map Index.atIndex)

/-- `DD:56`. -/
def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
/-- `DD:57`. -/
def lanes : Statement :=
  .assign (.unpack [`lane_id, `warp_id]) (.tuple [bin .mod (vi `tx) (vz 32), bin .floorDiv (vi `tx) (vz 32)])
/-- `DD:61` `T.sync_blocks(barrier_signal)`. -/
def dd61 : Statement := Cursor.rendezvousCall Bool.false `barrier_signal
/-- `DD:70`/patched `103` `T.barrier_blocks(barrier_signal)`. -/
def dd70 : Statement := Cursor.rendezvousCall Bool.true `barrier_signal
/-- The F16 hoist of a memory-reading `T.st` value. -/
def stValue (v : Value) : Statement := .assign (.variable MemCut.valueName) v
/-- `DD:66` after the hoist. -/
def st66 : Statement := .invoke `T.st [.pos (rd `per_rank_buffer [vi `rank, vi `tx]),
  .pos (vi MemCut.valueName), .keyword `dst_pe (vi `tx)]
/-- `DD:68` after the hoist. -/
def st68 : Statement := .invoke `T.st [.pos (rd `per_expert_buffer [vi `rank, vi `i]),
  .pos (vi MemCut.valueName), .keyword `dst_pe (vi `tx)]
/-- `DD:65`–`DD:68`, the stores of the hoisted values. -/
def if65 (hoist : Bool) : Statement :=
  let v66 := rd `num_tokens_per_rank [vi `tx]
  let v68 := rd `num_tokens_per_expert [bin .add (bin .mul (vi `tx) (vi `num_local_experts)) (vi `i)]
  let s66 := Statement.invoke `T.st [.pos (rd `per_rank_buffer [vi `rank, vi `tx]), .pos v66,
    .keyword `dst_pe (vi `tx)]
  let s68 := Statement.invoke `T.st [.pos (rd `per_expert_buffer [vi `rank, vi `i]), .pos v68,
    .keyword `dst_pe (vi `tx)]
  .branch (bin .lt (vi `tx) (vi `num_ranks))
    ((if hoist then [stValue v66, st66] else [s66]) ++
      [.loop [`i] `T.serial [.pos (vi `num_local_experts)]
        (if hoist then [stValue v68, st68] else [s68])]) []
/-- Patched `71`/`104`. -/
def acq : Statement := .assign (.variable `barrier_acq) (.call `T.alloc_var [.pos (.string "int32")])
/-- Patched `72`–`73`/`105`–`106`. -/
def ldAcq : Statement := .branch (bin .lt (vi `tx) (vi `num_ranks))
  [.invoke `T.ld [.pos (rd `barrier_signal [vi `tx]), .pos (rd `barrier_acq [vz 0]),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]] []
/-- `T.sync_threads()` (patched `74`, `DD:87`, patched `107`, `DD:114`). -/
def sync : Statement := .invoke `T.sync_threads []
/-- `DD:73`–`DD:77`. -/
def prefix73 : Statement := .branch (bin .lt (vi `tx) (vi `num_ranks))
  [.loop [`i] `T.serial [.pos (vz 1), .pos (vi `num_ranks)]
     [.update (wr `per_rank_buffer [vi `i, vi `tx]) .add
        (rd `per_rank_buffer [bin .sub (vi `i) (vz 1), vi `tx])],
   .branch (bin .eq (vi `tx) (vi `rank))
     [.assign (wr `moe_recv_counter_mapped [vz 0])
        (rd `per_rank_buffer [bin .sub (vi `num_ranks) (vz 1), vi `rank])] []] []
/-- `DD:80`–`DD:86`. -/
def expert80 : Statement := .branch (bin .lt (vi `tx) (vi `num_local_experts))
  [.assign (.variable `sum) (.call `T.alloc_local [.pos (.list [vz 1]), .pos (.string "int32")]),
   .assign (wr `sum [vz 0]) (vz 0),
   .loop [`i] `T.serial [.pos (vz 0), .pos (vi `num_ranks)]
     [.update (wr `sum [vz 0]) .add (rd `per_expert_buffer [vi `i, vi `tx])],
   .assign (wr `sum [vz 0])
     (bin .mul (.call `T.ceildiv [.pos (rd `sum [vz 0]), .pos (vi `expert_alignment)])
       (vi `expert_alignment)),
   .assign (wr `moe_recv_expert_counter_mapped [vi `tx]) (rd `sum [vz 0])] []
/-- `DD:91`. -/
def copy91 : Statement := .invoke `T.copy [.pos (vi `per_rank_buffer), .pos (vi `rank_prefix_matrix)]
/-- `T.clear(n)`. -/
def clearCall (n : Name) : Statement := .invoke `T.clear [.pos (.ident n)]
/-- `DD:94`–`DD:97`. -/
def k23Clears : List Statement :=
  [clearCall `channel_start_offset, clearCall `channel_end_offset, clearCall `channel_head_idx,
   clearCall `channel_tail_idx]
/-- The branch `bx == 0` (`DD:59`–`DD:99` with patched `71`–`74` and `104`–`107`). -/
def bx0 (hoist : Bool) : List Statement :=
  [dd61, if65 hoist, dd70, acq, ldAcq, sync, prefix73, expert80, sync, copy91] ++ k23Clears ++
    [dd70, acq, ldAcq, sync]
/-- `DD:102`–`DD:113`, the channel loop of a CTA `bx ≥ 1`. -/
def chanLoop : Statement :=
  .loop [`channel_id] `T.serial [.pos (vi `warp_id), .pos (vi `num_channels), .pos (vi `num_warps)]
    [.assign (.variable `num_tokens_per_channel) (.call `T.truncdiv
        [.pos (bin .sub (bin .add (vi `num_tokens) (vi `num_channels)) (vz 1)), .pos (vi `num_channels)]),
     .assign (.variable `token_start_idx) (.call `T.min
        [.pos (bin .mul (vi `num_tokens_per_channel) (vi `channel_id)), .pos (vi `num_tokens)]),
     .assign (.variable `token_end_idx) (.call `T.min
        [.pos (bin .add (vi `token_start_idx) (vi `num_tokens_per_channel)), .pos (vi `num_tokens)]),
     .assign (.variable `cnt) (.call `T.alloc_var [.pos (.string "int32")]),
     .assign (wr `cnt [vz 0]) (vz 0),
     .loop [`i] `T.serial [.pos (bin .add (vi `token_start_idx) (vi `lane_id)), .pos (vi `token_end_idx),
        .pos (vz 32)]
       [.update (wr `cnt [vz 0]) .add (rd `is_token_in_rank [vi `i, vi `dst_rank])],
     .assign (wr `cnt [vz 0]) (.call `T.warp_reduce_sum [.pos (rd `cnt [vz 0])]),
     .branch (.call `T.shuffle_elect [.pos (vz 32)])
       [.assign (wr `channel_prefix_matrix [vi `dst_rank, vi `channel_id]) (rd `cnt [vz 0])] []]
/-- The `else` branch (`DD:100`–`DD:118`). -/
def bxRest : List Statement :=
  [.assign (.variable `dst_rank) (bin .sub (vi `bx) (vz 1)), chanLoop, sync,
   .branch (bin .eq (vi `tx) (vz 0))
     [.loop [`i] `T.serial [.pos (vz 1), .pos (vi `num_channels)]
       [.update (wr `channel_prefix_matrix [vi `dst_rank, vi `i]) .add
          (rd `channel_prefix_matrix [vi `dst_rank, bin .sub (vi `i) (vz 1)])]] []]

/-- The Scoped lowering of the kernel body (`DD:56`–`DD:118`, patched). -/
def k23Scoped : List Statement := [tid, lanes, .branch (bin .eq (vi `bx) (vz 0)) (bx0 Bool.false) bxRest]

/-- The F16 hoists applied to `k23Scoped`. -/
def k23Code : List Statement := [tid, lanes, .branch (bin .eq (vi `bx) (vz 0)) (bx0 Bool.true) bxRest]

/-- The three allocations of the Scoped lowering. -/
def k23Allocs : List Allocation :=
  [⟨`barrier_acq, .var (.string "int32") none⟩, ⟨`sum, .local (.list [.integer 1]) (.string "int32")⟩,
   ⟨`cnt, .var (.string "int32") none⟩]

open VeriTile.Bench.References.NotifyDispatchPatched in
/- `Program.threadBody` (F14) lowers the quoted patched reference to exactly `k23Allocs` and
`k23Scoped` (evaluation, not proof). -/
#guard match programP1.threadBody with
  | .ok b => b.allocs == k23Allocs && b.code == k23Scoped
  | .error _ => Bool.false

/- The F16 hoists turn `k23Scoped` into `k23Code` (evaluation; `k23Code_eq` below is the proof). -/
#guard Nested.hoists k23Scoped == k23Code

/-! ## The launch facts and the threads -/

/-- The factory statements before the prim_func, with the dynamic shape specialized to `T`. -/
def factoryFacts (T : Nat) : List Statement :=
  [.assign (.variable `threads) (vz 128),
   .assign (.variable `num_local_experts) (bin .floorDiv (vi `num_experts) (vi `num_ranks)),
   .assign (.variable `num_warps) (bin .floorDiv (vi `threads) (vz 32)),
   .assign (.variable `num_tokens) (vz T)]

open VeriTile.Bench.References.NotifyDispatchPatched in
/- The first three factory statements are quoted as they are; the fourth is the dynamic shape. -/
#guard match programP1.definition with
  | .factory f _ _ _ => f.body.take 3 == (factoryFacts 0).take 3 &&
      f.body.drop 3 == [.assign (.variable `num_tokens) (.call `T.dynamic [.pos (.string "num_tokens")])]
  | _ => Bool.false

/-- The rewrite P1′ of DL-166: `rank = T.get_rank()` at the head of the body. -/
def p1Prime : Statement := .assign (.variable `rank) (.call `T.get_rank [])

/-- The launch facts: factory parameters, factory statements, P1′, then the F5, F1 and F4 facts. -/
def facts (N E C A T : Nat) : List Statement :=
  [.assign (.variable `num_ranks) (vz N), .assign (.variable `num_experts) (vz E),
   .assign (.variable `num_channels) (vz C), .assign (.variable `expert_alignment) (vz A)] ++
  factoryFacts T ++
  [p1Prime, SyncCut.declareThreads 128, MemCut.declareRanks N, MemCut.declareDeepEP] ++
  BlocksCut.declare `barrier_signal 0 (128 * N)

/-- The launch body. -/
def genBody (N E C A T : Nat) : List Statement := facts N E C A T ++ k23Code

/-- A dense int32 (or other `dt`) tensor of rank `r`. -/
def view (r : Nat) (n : String) (shape : List Nat) (dt : VeriTile.Triton.TileDType := .int) : Expr.Region :=
  { base := ⟨.global r, ⟨n⟩, 0⟩, axes := Expr.denseAxes shape, dtype := dt }

/-- The tensor bindings of rank `r`: every prim_func parameter except `rank` (P1′). -/
def tensors (N E C T r : Nat) : List (Name × Expr.Scalar) :=
  [(`num_tokens_per_rank, .region (view r "num_tokens_per_rank" [N])),
   (`num_tokens_per_expert, .region (view r "num_tokens_per_expert" [E])),
   (`is_token_in_rank, .region (view r "is_token_in_rank" [T, N] VeriTile.Triton.TileDType.bool)),
   (`moe_recv_counter_mapped, .region (view r "moe_recv_counter_mapped" [1])),
   (`moe_recv_expert_counter_mapped, .region (view r "moe_recv_expert_counter_mapped" [E / N])),
   (`per_rank_buffer, .region (view r "per_rank_buffer" [N, N])),
   (`per_expert_buffer, .region (view r "per_expert_buffer" [N, E / N])),
   (`barrier_signal, .region (view r "barrier_signal" [N])),
   (`rank_prefix_matrix, .region (view r "rank_prefix_matrix" [N, N])),
   (`channel_prefix_matrix, .region (view r "channel_prefix_matrix" [N, C])),
   (`channel_start_offset, .region (view r "channel_start_offset" [C, N])),
   (`channel_end_offset, .region (view r "channel_end_offset" [C, N])),
   (`channel_head_idx, .region (view r "channel_head_idx" [C, N])),
   (`channel_tail_idx, .region (view r "channel_tail_idx" [C, N]))]

/-- Thread `tx` of CTA `bx` on rank `r`. -/
def genArgs (N E C T r bx tx : Nat) : ScaleArgs where
  rank := r
  numRanks := N
  cta := ⟨r, [bx]⟩
  grid := [N + 1]
  binders := [`bx]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := tensors N E C T r
  allocs := k23Allocs
  support := Ops.supportConservative

/-- The thread agent of thread `tx` of CTA `bx` on rank `r`. -/
def genAgent (r bx tx : Nat) : Agent := .thread ⟨r, [bx]⟩ (tx / 32) tx

theorem genArgs_agent (N E C T r bx tx : Nat) :
    (genArgs N E C T r bx tx).threadAgent = genAgent r bx tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, genArgs, genAgent,
    warpSize]

/-- The participating threads: 128 per CTA, `N + 1` CTAs per rank `r < N`. -/
def genThreads (N E C T : Nat) : Agent → Option ScaleArgs
  | .thread ⟨r, [bx]⟩ w tx =>
    if r < N ∧ bx < N + 1 ∧ tx < 128 ∧ w = tx / 32 then some (genArgs N E C T r bx tx) else none
  | _ => none

theorem genThreads_args {N E C T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) :
    genThreads N E C T (genArgs N E C T r bx tx).threadAgent = some (genArgs N E C T r bx tx) := by
  rw [genArgs_agent]; simp [genThreads, genAgent, hr, hbx, htx]

theorem genThreads_some {N E C T : Nat} {a : Agent} {args : ScaleArgs}
    (h : genThreads N E C T a = some args) :
    ∃ r bx tx, r < N ∧ bx < N + 1 ∧ tx < 128 ∧ a = genAgent r bx tx ∧
      args = genArgs N E C T r bx tx := by
  unfold genThreads at h
  split at h
  · rename_i r bx w tx
    by_cases hc : r < N ∧ bx < N + 1 ∧ tx < 128 ∧ w = tx / 32
    · rw [if_pos hc] at h
      obtain ⟨h1, h2, h3, rfl⟩ := hc
      exact ⟨r, bx, tx, h1, h2, h3, rfl, (Option.some.inj h).symm⟩
    · rw [if_neg hc] at h; cases h
  · cases h

/-- UNSIGNED, CANDIDATE (#2597, owner list 81 item 6a). **The generated K23 launch.** -/
noncomputable def genK23Launch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : Dist.Launch (Except String Cursor) :=
  Nested.threadLaunchAtCells plan env σ₀ (genThreads N E C T) k23Allocs (genBody N E C A T) []

/-! ## Start, program, `localNext`, `pidLength` -/

/-- The DL-120 check, as a premise. `genK23_uniform_at` proves it at one configuration; the
symbolic proof by `rfl` times out at four million heartbeats (the body has 14 launch facts and
about 40 statements), so it is left open. -/
def K23Uniform (N E C A T : Nat) : Prop :=
  Nested.Cells.uniformCheck (Nested.Cells.scalarCells k23Allocs) (genBody N E C A T) = .ok ()

/-- Round 21 (merge of #2974). The body has no `T.thread_return()`, at any depth, so
`ThreadReturn.elim` keeps it. -/
theorem genBody_noReturn (N E C A T : Nat) : ThreadReturn.hasReturn (genBody N E C A T) = Bool.false := by
  have e : ThreadReturn.hasReturn (genBody N E C A T) = ThreadReturn.hasReturn (genBody 0 0 0 0 0) := rfl
  rw [e]
  decide +kernel

theorem except_unit_of_isOk {e : Except String Unit} (h : e.isOk = Bool.true) : e = .ok () := by
  cases e with
  | error x => simp [Except.isOk, Except.toBool] at h
  | ok u => rfl

/-- **The cell-aware DL-120 check passes** (F20) at `N = 8`, `E = 256`, `C = 12`, `A = 128`,
`T = 4096`: every CTA-collective site of the body sits in CTA-uniform control flow. Checked by
the kernel. -/
theorem genK23_uniform_at : K23Uniform 8 256 12 128 4096 :=
  except_unit_of_isOk (by decide +kernel)

theorem k23Code_eq : Nested.hoists k23Scoped = k23Code := by rfl

/-- The per-thread library of thread `tx` of CTA `bx` on rank `r`. -/
noncomputable def genLib (plan : Ops.FillPlan) (N E C T r bx tx : Nat) : Ops.Library :=
  Ops.threadLibraryAt (genArgs N E C T r bx tx).worker.mode (genArgs N E C T r bx tx).worker.support
    (genArgs N E C T r bx tx).worker.rounding plan

/-- **Program.** Each thread runs the loop-walk program `Unroll.program` (#2946, #2804 P5b) with its
per-thread library. Round 7: restated from `Nested.program`, which the generated launch ran before
#2946; `program_eq_hides` relates the two on the K23 cursors before the `DD:67` loop. -/
theorem genK23_program (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) :
    (genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx) =
      Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx) := by
  have := Nested.threadLaunchAt_program (plan := plan) (env := env) (σ := σ₀)
    (body := genBody N E C A T) (signals := []) (floats := none) (genThreads_args (E := E) (C := C) (T := T) hr hbx htx)
  rw [genArgs_agent] at this
  rw [genK23Launch, Nested.threadLaunchAtCells_program]
  exact this

/-- **Start (round 11, #2961 P14).** Every participating thread starts at
`WarpShuffle.generatedStart` of the launch body. The body has one warp exchange site, `DD:111`
(`rewrite_genBody`), so this is the landed `Nested.threadLaunchAtCells_start_warp`. Rounds 1 to 10
stated the start as `initialCursor` of the body through `Nested.threadLaunchAtCells_start`, which
since #2961 takes a body with no site. -/
theorem genK23_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hu : K23Uniform N E C A T) (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) :
    (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) =
      some (WarpShuffle.generatedStart (genArgs N E C T r bx tx) σ₀ (genBody N E C A T) [] none) := by
  rw [← genArgs_agent N E C T r bx tx, genK23Launch]
  exact Nested.threadLaunchAtCells_start_warp (genThreads_args (E := E) (C := C) (T := T) hr hbx htx)
    (by rw [Nested.Cells.uniformCheckElim_of_not_hasReturn (genBody_noReturn N E C A T)]; exact hu)

/-- Only the participating threads start. -/
theorem genK23_start_some {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {N E C A T : Nat} {a : Agent} {pc : Except String Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start a = some pc) :
    ∃ r bx tx, r < N ∧ bx < N + 1 ∧ tx < 128 ∧ a = genAgent r bx tx := by
  rw [genK23Launch] at h
  cases hu : Nested.Cells.uniformCheckElim (Nested.Cells.scalarCells k23Allocs) (genBody N E C A T) with
  | ok u =>
    simp only [Nested.threadLaunchAtCells, hu, Option.map_eq_some_iff] at h
    obtain ⟨x, hx, -⟩ := h
    obtain ⟨r, bx, tx, h1, h2, h3, rfl, -⟩ := genThreads_some hx
    exact ⟨r, bx, tx, h1, h2, h3, rfl⟩
  | error e =>
    rw [Nested.threadLaunchAtCells_refused hu a] at h
    simp only [Option.map_eq_some_iff] at h
    obtain ⟨x, hx, -⟩ := h
    obtain ⟨r, bx, tx, h1, h2, h3, rfl, -⟩ := genThreads_some hx
    exact ⟨r, bx, tx, h1, h2, h3, rfl⟩

theorem sameLocal_symm' {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ) :
    DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at *
  rw [← h]

/-- `localNext` of the nested-site program (the K24 package's `nested_nextLocal`, restated here
because that package has not landed). -/
theorem nested_nextLocal {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (Nested.program ctx layout lib).NextLocal := by
  intro pc σ τ hag hl
  cases pc with
  | error e => rfl
  | ok p =>
    have hag' : DistState.AgreesOn ((Nested.walk ctx layout p lib).reads (p.frame σ)) σ τ := hag
    have hl' : DistState.SameLocal ctx.agent σ τ := hl
    cases hr : (Nested.walk ctx layout p lib).run (p.frame σ) with
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      exact (Nested.next_determine_lib hk ha hag' hl' hr).symm
    | error e =>
      have hτ : ∀ g, (Nested.walk ctx layout p lib).run (p.frame τ) ≠ .ok g := by
        intro g hg
        have hS := (Nested.walk_sound_lib hk ha layout p).fx
        have hr' := (hS.determine (p.frame σ) τ hag' hl').1
        obtain ⟨-, -, hrun⟩ := hS.determine (p.frame τ) σ (fun q hq => by
            have hq' : q ∈ (Nested.walk ctx layout p lib).fx.reads (p.frame σ) := by
              rw [← hr']; exact hq
            exact (hag' q hq').symm) (sameLocal_symm' hl')
        obtain ⟨υ, hυ, -⟩ := hrun g.1 (by show Prod.fst <$> _ = _; rw [hg]; rfl)
        change Prod.fst <$> (Nested.walk ctx layout p lib).run (p.frame σ) = _ at hυ
        rw [hr] at hυ
        cases hυ
      cases hτr : (Nested.walk ctx layout p lib).run (p.frame τ) with
      | ok g => exact absurd hτr (hτ g)
      | error e' =>
        show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= _).toOption.getD
            VeriTile.Dist.Next.finish =
          ((Nested.walk ctx layout p lib).run (p.frame τ) >>= _).toOption.getD
            VeriTile.Dist.Next.finish
        rw [hr, hτr]; rfl

/-! ## Round 7: `Unroll.program` (#2946, P5b) against `Nested.program`, up to the first stop

Since #2946 the generated launch runs `Unroll.program`. Its bridge `Unroll.program_eq_nested`
needs a cursor with no loop hiding a site, which K23 does not meet: the `DD:67` loop hides the
`DD:68` store. The walks differ only on such a loop, so they agree on a cursor whose walk reaches
a stop on every path before it reaches one (`hidesL … = false`). That covers the K23 start cursor
(it stops at `DD:61`) and the cursor after `DD:61` (it stops at `DD:66` or `DD:70`), but not the
cursor after the `DD:66` store, which is at the `DD:67` loop. -/

mutual
/-- Whether the walk of `s`, continuing with a walk that `k` describes, can reach a loop that hides
a site before it reaches a stop. -/
def hidesS (sig : List Name) (k : Bool) : Statement → Bool
  | s@(.branch _ yes no) =>
    if Cursor.site sig s then Bool.false
    else if Macro.anyNestedList (Cursor.site sig) yes || Macro.anyNestedList (Cursor.site sig) no
      then hidesL sig k yes || hidesL sig k no
    else k
  | s@(.loop ..) | s@(.assign ..) | s@(.annotate ..) | s@(.update ..) | s@(.invoke ..)
  | s@(.ret _) | s@(.kernel ..) | s@(.role ..) | s@(.assertStatic ..) | s@(.whileLoop ..)
  | s@.breakLoop | s@.continueLoop =>
    if Cursor.site sig s then Bool.false else Unroll.loopHides sig s || k
/-- `hidesS` along a statement list; `k` describes the walk after it. -/
def hidesL (sig : List Name) (k : Bool) : List Statement → Bool
  | [] => k
  | s :: ss => hidesS sig (hidesL sig k ss) s
end

theorem hidesL_append (sig : List Name) (k : Bool) :
    ∀ xs ys : List Statement, hidesL sig k (xs ++ ys) = hidesL sig (hidesL sig k ys) xs
  | [], _ => rfl
  | s :: xs, ys => by simp only [List.cons_append, hidesL, hidesL_append sig k xs ys]

/-- Statements with no nested site leave `k` unchanged. -/
theorem hidesL_plain (sig : List Name) (k : Bool) :
    ∀ xs : List Statement, Macro.anyNestedList (Cursor.site sig) xs = Bool.false → hidesL sig k xs = k
  | [], _ => rfl
  | s :: xs, h => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [hidesL, hidesL_plain sig k xs h.2]
    cases s <;> simp_all [hidesS, Macro.anyNested, Unroll.loopHides]

/-- `Unroll.plain` is `Nested.plain` on a statement that, unless it is a site, is no unit
iteration and no evaluated loop around a stop (the private `Unroll.plain_nested`, restated). -/
theorem plain_eq_hides (ctx : Worker) (sig : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hc : ∀ s r, Cursor.site sig s = Bool.true → chk₁ (s :: r) = chk₂ (s :: r))
    (s : Statement) (after : List Statement) (W₁ W₂ Wb : Walk)
    (hu : Cursor.site sig s = Bool.false → Unroll.unitHead? sig s = none)
    (hd : Cursor.site sig s = Bool.false → Unroll.dynamic? sig s = none)
    (hW : Cursor.site sig s = Bool.false → W₁ = W₂) :
    Unroll.plain ctx sig chk₁ s after W₁ lib Wb = Nested.plain ctx sig chk₂ s after W₂ lib := by
  unfold Unroll.plain Nested.plain
  cases h : Cursor.site sig s
  · have hs : Unroll.stop sig s = Bool.false := by simp [Unroll.stop, h, hu h]
    simp only [hs, hd h, Unroll.anyNested_stop, hW h, Bool.false_eq_true, if_false]
  · have hs : Unroll.stop sig s = Bool.true := by simp [Unroll.stop, h]
    simp only [hs, if_true, hc s after h]

/-- **The walks agree up to the first stop.** If no path of `l` (followed by what `k`
describes) reaches a loop hiding a site before a stop, `Unroll.walkL` is `Nested.walkL`. -/
theorem walkL_eq_hides (ctx : Worker) (sig : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hc : ∀ s r, Cursor.site sig s = Bool.true → chk₁ (s :: r) = chk₂ (s :: r)) :
    ∀ (l after : List Statement) (K₁ K₂ : Walk) (k : Bool), hidesL sig k l = Bool.false →
      (k = Bool.false → K₁ = K₂) →
      Unroll.walkL ctx sig chk₁ l after K₁ lib = Nested.walkL ctx sig chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ k hl hK
  cases l with
  | nil => exact hK hl
  | cons s ss =>
    have hW : hidesL sig k ss = Bool.false →
        Unroll.walkL ctx sig chk₁ ss after K₁ lib = Nested.walkL ctx sig chk₂ ss after K₂ lib :=
      fun h => ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl
        after K₁ K₂ k h hK
    show Unroll.walkS ctx sig chk₁ s (ss ++ after) (Unroll.walkL ctx sig chk₁ ss after K₁ lib) lib =
      Nested.walkS ctx sig chk₂ s (ss ++ after) (Nested.walkL ctx sig chk₂ ss after K₂ lib) lib
    simp only [hidesL] at hl
    generalize Unroll.walkL ctx sig chk₁ ss after K₁ lib = W₁ at hW
    generalize Nested.walkL ctx sig chk₂ ss after K₂ lib = W₂ at hW
    generalize hidesL sig k ss = k' at hW hl
    cases s
    case branch c yes no =>
      have hb : Unroll.stop sig (.branch c yes no) = Cursor.site sig (.branch c yes no) := by
        simp [Unroll.stop, Unroll.unitHead?]
      simp only [Unroll.walkS, Nested.walkS, hb, Unroll.anyNestedList_stop]
      cases hsite : Cursor.site sig (.branch c yes no)
      · simp only [hidesS, hsite, Bool.false_eq_true, if_false] at hl
        simp only [Bool.false_eq_true, if_false]
        cases hy : (Macro.anyNestedList (Cursor.site sig) yes || Macro.anyNestedList (Cursor.site sig) no)
        · rw [hy] at hl
          simp only [Bool.false_eq_true, if_false] at hl ⊢
          rw [hW hl]
        · rw [hy] at hl
          simp only [if_true, Bool.or_eq_false_iff] at hl ⊢
          have e1 := ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec,
            Statement.branch.sizeOf_spec]; omega) yes rfl (ss ++ after) W₁ W₂ k' hl.1 hW
          have e2 := ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec,
            Statement.branch.sizeOf_spec]; omega) no rfl (ss ++ after) W₁ W₂ k' hl.2 hW
          simp only [e1, e2]
          congr 1
      · simp only [if_true, hc _ _ hsite]
    case loop bs it args body =>
      simp only [Unroll.walkS, Nested.walkS]
      have hl' : Cursor.site sig (.loop bs it args body) = Bool.false →
          Macro.anyNestedList (Cursor.site sig) body = Bool.false ∧ k' = Bool.false := fun h => by
        simpa [hidesS, h, Unroll.loopHides] using hl
      refine plain_eq_hides ctx sig chk₁ chk₂ lib hc _ _ _ _ _ (fun h => ?_) (fun h => ?_)
        (fun h => hW (hl' h).2)
      · have h1 := Unroll.anyNested_stop sig (.loop bs it args body)
        simp only [Macro.anyNested, h, (hl' h).1, Bool.or_false, Unroll.stop,
          Unroll.anyNestedList_stop, Bool.false_or] at h1
        cases hx : Unroll.unitHead? sig (.loop bs it args body) with
        | none => rfl
        | some x => simp [hx] at h1
      · unfold Unroll.dynamic?
        simp only [Unroll.anyNestedList_stop, (hl' h).1, Bool.false_and]
        split <;> try rfl
        split <;> rfl
    all_goals
      simp only [Unroll.walkS, Nested.walkS]
      exact plain_eq_hides ctx sig chk₁ chk₂ lib hc _ _ _ _ _ (fun _ => rfl) (fun _ => rfl)
        (fun h => hW (by simpa [hidesS, h, Unroll.loopHides] using hl))

/-- The checks of the two walks agree at the end and at a site (`Unroll.cutIn_resume`). -/
theorem check_eq_hides (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement)
    (hr : ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true) :
    Unroll.check ctx layout p r = Nested.check ctx layout p r := by
  funext f
  simp only [Unroll.check, Nested.check, Unroll.cutIn_resume ctx layout p r hr]

/-- **The bridge for K23.** On a cursor whose walk reaches a stop on every path before a loop
that hides a site, the walk of `Unroll` is `Nested.walk`. -/
theorem walk_eq_hides (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor} (h : hidesL p.signals Bool.false p.todo = Bool.false) :
    Unroll.walk ctx layout p lib = Nested.walk ctx layout p lib := by
  unfold Unroll.walk Nested.walk
  split
  · rw [check_eq_hides ctx layout p [] (fun _ _ h => by cases h),
      walkL_eq_hides ctx p.signals (Unroll.check ctx layout p) (Nested.check ctx layout p) lib
        (fun s r hs => check_eq_hides ctx layout p (s :: r) fun _ _ he => by
          cases he; exact hs) p.todo [] _ _ Bool.false h (fun _ => rfl)]
  · rfl

/-- **The bridge for K23, on the program.** Under the condition of `walk_eq_hides`, a thread's
`Unroll.program` has the segment and next event of `Nested.program`. -/
theorem program_eq_hides (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) {p : Cursor} (h : hidesL p.signals Bool.false p.todo = Bool.false) :
    (Unroll.program ctx layout lib).segment (.ok p) = (Nested.program ctx layout lib).segment (.ok p) ∧
      ∀ σ, (Unroll.program ctx layout lib).next (.ok p) σ =
        (Nested.program ctx layout lib).next (.ok p) σ := by
  refine ⟨?_, fun σ => ?_⟩
  · show (Unroll.walk ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (Nested.walk ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [walk_eq_hides ctx layout lib h]
  · show ((Unroll.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish
    rw [walk_eq_hides ctx layout lib h]
    cases hw : (Nested.walk ctx layout p lib).run (p.frame σ) with
    | error => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      show (Unroll.cutIn ctx layout (Nested.resume p r) g).toOption.getD _ =
        ((Nested.resume p r).cutAfter ctx layout g).toOption.getD _
      rw [Unroll.cutIn_resume ctx layout p r fun s ss he => by
        subst he; exact Nested.walk_rest_site_lib hw]

/-- `localNext` of `Unroll.program` (as `nested_nextLocal`). -/
theorem unroll_nextLocal {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (Unroll.program ctx layout lib).NextLocal := by
  intro pc σ τ hag hl
  cases pc with
  | error e => rfl
  | ok p =>
    have hag' : DistState.AgreesOn ((Unroll.walk ctx layout p lib).reads (p.frame σ)) σ τ := hag
    have hl' : DistState.SameLocal ctx.agent σ τ := hl
    cases hr : (Unroll.walk ctx layout p lib).run (p.frame σ) with
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      exact (Unroll.next_determine_lib hk ha hag' hl' hr).symm
    | error e =>
      have hτ : ∀ g, (Unroll.walk ctx layout p lib).run (p.frame τ) ≠ .ok g := by
        intro g hg
        have hS := (Unroll.walk_sound_lib hk ha layout p).fx
        have hr' := (hS.determine (p.frame σ) τ hag' hl').1
        obtain ⟨-, -, hrun⟩ := hS.determine (p.frame τ) σ (fun q hq => by
            have hq' : q ∈ (Unroll.walk ctx layout p lib).fx.reads (p.frame σ) := by
              rw [← hr']; exact hq
            exact (hag' q hq').symm) (sameLocal_symm' hl')
        obtain ⟨υ, hυ, -⟩ := hrun g.1 (by show Prod.fst <$> _ = _; rw [hg]; rfl)
        change Prod.fst <$> (Unroll.walk ctx layout p lib).run (p.frame σ) = _ at hυ
        rw [hr] at hυ
        cases hυ
      cases hτr : (Unroll.walk ctx layout p lib).run (p.frame τ) with
      | ok g => exact absurd hτr (hτ g)
      | error e' =>
        show ((Unroll.walk ctx layout p lib).run (p.frame σ) >>= _).toOption.getD
            VeriTile.Dist.Next.finish =
          ((Unroll.walk ctx layout p lib).run (p.frame τ) >>= _).toOption.getD
            VeriTile.Dist.Next.finish
        rw [hr, hτr]; rfl

/-- **The `localNext` field of `SoundLaunch`** for the generated launch, for every fill plan. -/
theorem genK23_localNext (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : ∀ a, ((genK23Launch plan env σ₀ N E C A T).program a).NextLocal := by
  intro a
  rw [genK23Launch, Nested.threadLaunchAtCells_program]
  simp only [Nested.threadLaunchAt, Unroll.threadLaunchLib]
  split
  · rename_i args hargs
    split
    · obtain ⟨r, bx, tx, -, -, -, -, rfl⟩ := genThreads_some hargs
      exact unroll_nextLocal (contractsSoundAt_threadLibraryAt _ plan) (thread_allocsScoped _ _ _) _
    · intro _ _ _ _ _; rfl
  · intro _ _ _ _ _; rfl

/-- **Launch premise (grid), named.** The environment gives every rank a one-dimensional grid; the
generated launch takes `gridRank` from it. Source: `DD:55` `T.Kernel(num_ranks + 1, …)` has one
grid extent; no pinned host line sets the grid rank of the model's environment. -/
def K23GridRank (env : Dist.Launch Unit) (N : Nat) : Prop := ∀ r, r < N → env.gridRank r = 1

/-- **The `pidLength` field of `SoundLaunch`** for the generated launch, under `K23GridRank`. -/
theorem genK23_pidLength (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N) :
    ∀ a c, ((genK23Launch plan env σ₀ N E C A T).start a).isSome → a.cta? = some c →
      c.pid.length = (genK23Launch plan env σ₀ N E C A T).gridRank c.rank := by
  intro a c hs hc
  obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.mp hs
  obtain ⟨r, bx, tx, hr, -, -, rfl⟩ := genK23_start_some hpc
  simp only [genAgent, Agent.cta?, Option.some.injEq] at hc
  subst hc
  exact (hg r hr).symm

/-! ## CANDIDATE (owner list 81 item 14, option (d)): the K23 wrapper -/

/-- CANDIDATE. **The K23 wrapper launch** (`ReachWrap.wrapLaunch`). **Vacuous until the #2804 K23 steps land** (tier A, #2804): every thread of the generated launch is stuck at its start (`genK23_start_stuck`). -/
noncomputable def k23WrapLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : Dist.Launch (RPC (genK23Launch plan env σ₀ N E C A T)) :=
  wrapLaunch (genK23Launch plan env σ₀ N E C A T)

/-- Open K23 obligation: `footprints` at the reachable program states of the generated launch. -/
def K23FootReach (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a pc, PCReach l a (.ready pc) → ((l.program a).segment pc).FootprintSound

/-- Open K23 obligation: every reachable group of the generated launch is a `CASGroup`. -/
def K23CasReach (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a h t k, PCReach l a (.waiting h t k) → CASGroup h t

/-- CANDIDATE, NO CLAIM. **Vacuous until the #2804 K23 steps land** (tier A, #2804): every thread of the generated launch is stuck at its start (`genK23_start_stuck`). **The K23 wrapper's `SoundLaunch`**, with `localNext` and `pidLength`
discharged (`genK23_localNext`, `genK23_pidLength` under `K23GridRank`); the hypotheses are the
open K23 obligations, at reachable program states only. -/
theorem k23Wrap_soundLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N)
    (hfp : K23FootReach (genK23Launch plan env σ₀ N E C A T))
    (hcas : K23CasReach (genK23Launch plan env σ₀ N E C A T))
    (hact : OwnActor (genK23Launch plan env σ₀ N E C A T))
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace) :
    SoundLaunch (k23WrapLaunch plan env σ₀ N E C A T) :=
  wrap_soundLaunch_ownActor (genK23_localNext plan env σ₀ N E C A T) hfp (genK23_pidLength plan env σ₀ hg)
    hcas hact hros

/-- CANDIDATE, NO CLAIM. **Vacuous until the #2804 K23 steps land** (tier A, #2804): every thread of the generated launch is stuck at its start (`genK23_start_stuck`). Its hypothesis `hf` is false on this launch (`genK23_initial_fault`). **The K23 wrapper's `ImplementsAll`** for a specification of the final
machine, from the open obligations of `k23Wrap_soundLaunch` and the judgments of the generated
launch. -/
theorem k23Wrap_implementsAll (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {spec : Machine → Prop} (hg : K23GridRank env N)
    (hfp : K23FootReach (genK23Launch plan env σ₀ N E C A T))
    (hcas : K23CasReach (genK23Launch plan env σ₀ N E C A T))
    (hact : OwnActor (genK23Launch plan env σ₀ N E C A T))
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    (hd : DRF (genK23Launch plan env σ₀ N E C A T) σ)
    (hf : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f)
    (hp : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f → Complete f → spec f.toMachine) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σ (fun f => spec f.toMachine) :=
  wrap_implementsAll (k23Wrap_soundLaunch plan env σ₀ hg hfp hcas hact hros) hd hf hp

/-- CANDIDATE. **Vacuous until the #2804 K23 steps land** (tier A, #2804): every thread of the generated launch is stuck at its start (`genK23_start_stuck`). **Generated runs are wrapper runs** (the simulation from generated runs to wrapper
runs, `ReachWrap.wrap_run_rev_initial`, at the K23 launch). -/
theorem k23Wrap_of_gen_run (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {xs : Schedule} {f' : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σ) xs f') :
    ∃ f, Run (k23WrapLaunch plan env σ₀ N E C A T)
      ((k23WrapLaunch plan env σ₀ N E C A T).initial σ) xs f ∧
      CfgRel (genK23Launch plan env σ₀ N E C A T) f f' :=
  wrap_run_rev_initial _ run

/-! ## CANDIDATE, round 2 (#2597, owner list 81 item 6a): `K23Uniform` for every parameter

The check sees the launch facts only through their names: `facts_checkL`, `facts_stmtsRefs`,
`facts_writtenList` and `facts_hasExitL` hold for every value of `N E C A T`, and
`cells_uniformCheck_congr` reduces `K23Uniform N E C A T` to the closed instance
`genK23_uniform_at`. -/

theorem cells_checkL_append (c u : List Name) (uni : Bool) (xs ys : List Statement) :
    Nested.Cells.checkL c u uni (xs ++ ys) =
      (do let a ← Nested.Cells.checkL c u uni xs
          let b ← Nested.Cells.checkL c a.1 uni ys
          return (b.1, a.2 ++ b.2)) := by
  induction xs generalizing u with
  | nil =>
    simp only [List.nil_append, Nested.Cells.checkL]
    cases h : Nested.Cells.checkL c u uni ys <;> simp [bind, Except.bind, pure, Except.pure, h]
  | cons s ss ih =>
    simp only [List.cons_append, Nested.Cells.checkL, ih]
    cases h1 : Nested.Cells.checkS c u uni s with
    | error e => rfl
    | ok a =>
      cases h2 : Nested.Cells.checkL c a.1 uni ss with
      | error e => simp [bind, Except.bind, h2]
      | ok b =>
        cases h3 : Nested.Cells.checkL c b.1 uni ys <;>
          simp [bind, Except.bind, pure, Except.pure, h2, h3, List.append_assoc]

theorem cells_hasExitL_append (xs ys : List Statement) :
    Nested.Cells.hasExitL (xs ++ ys) = (Nested.Cells.hasExitL xs || Nested.Cells.hasExitL ys) := by
  induction xs with
  | nil => rfl
  | cons s ss ih => simp only [List.cons_append, Nested.Cells.hasExitL, ih, Bool.or_assoc]

theorem stmtsRefs_append (xs ys : List Statement) :
    Macro.stmtsRefs (xs ++ ys) = Macro.stmtsRefs xs ++ Macro.stmtsRefs ys := by
  induction xs with
  | nil => rfl
  | cons s ss ih => simp only [List.cons_append, Macro.stmtsRefs, ih, List.append_assoc]

theorem writtenList_append (xs ys : List Statement) :
    Params.writtenList (xs ++ ys) = Params.writtenList xs ++ Params.writtenList ys := by
  induction xs with
  | nil => rfl
  | cons s ss ih => simp only [List.cons_append, Params.writtenList, ih, List.append_assoc]

theorem cells_fix_congr {b₁ b₂ : List Statement}
    (h : ∀ c, Nested.Cells.checkL c (Nested.Cells.start b₁) Bool.true b₁ =
      Nested.Cells.checkL c (Nested.Cells.start b₂) Bool.true b₂) :
    ∀ k c, Nested.Cells.fix b₁ k c = Nested.Cells.fix b₂ k c := by
  intro k
  induction k with
  | zero => intro c; rfl
  | succ k ih => intro c; simp only [Nested.Cells.fix, h, ih]

theorem cells_uniformCheck_congr (cells : List Name) {b₁ b₂ : List Statement}
    (hx : Nested.Cells.hasExitL b₁ = Nested.Cells.hasExitL b₂)
    (h : ∀ c, Nested.Cells.checkL c (Nested.Cells.start b₁) Bool.true b₁ =
      Nested.Cells.checkL c (Nested.Cells.start b₂) Bool.true b₂) :
    Nested.Cells.uniformCheck cells b₁ = Nested.Cells.uniformCheck cells b₂ := by
  simp only [Nested.Cells.uniformCheck, Nested.Cells.uniformCells, hx, cells_fix_congr h, h]

theorem facts_hasExitL (N E C A T : Nat) : Nested.Cells.hasExitL (facts N E C A T) = Bool.false := by
  rfl

theorem facts_stmtsRefs (N E C A T : Nat) :
    Macro.stmtsRefs (facts N E C A T) = Macro.stmtsRefs (facts 8 256 12 128 4096) := by
  rfl

theorem facts_writtenList (N E C A T : Nat) :
    Params.writtenList (facts N E C A T) = Params.writtenList (facts 8 256 12 128 4096) := by
  rfl

theorem facts_checkL (c u : List Name) (uni : Bool) (N E C A T : Nat) :
    Nested.Cells.checkL c u uni (facts N E C A T) =
      Nested.Cells.checkL c u uni (facts 8 256 12 128 4096) := by
  rfl

theorem genK23_uniform (N E C A T : Nat) : K23Uniform N E C A T := by
  have hs : Nested.Cells.start (genBody N E C A T) = Nested.Cells.start (genBody 8 256 12 128 4096) := by
    unfold Nested.Cells.start genBody
    rw [stmtsRefs_append, stmtsRefs_append, writtenList_append, writtenList_append,
      facts_stmtsRefs, facts_writtenList]
  refine (cells_uniformCheck_congr _ ?_ ?_).trans genK23_uniform_at
  · simp only [genBody, cells_hasExitL_append, facts_hasExitL]
  · intro c
    rw [hs]
    simp only [genBody, cells_checkL_append, facts_checkL]



/-! ## CANDIDATE, round 2: the stages of the generated K23 launch

**Finding (candidate, front end).** `DD:57` `lane_id, warp_id = tx % 32, tx // 32` is an assignment
of a tuple to an unpacked place. `Expr.eval` has no case for `.tuple`, so `Expr.step` refuses it
with "unsupported scalar expression" in every frame (`lanes_step`). It precedes the `bx` branch,
so it is in the first segment of every thread, for CTA `bx = 0` (before the `DD:61` rendezvous)
and for the CTAs `bx ≥ 1` (before the `DD:114` barrier) alike. The segment never succeeds, and
`Nested.program` maps the failed walk to the finish (`genK23_start_stuck`). Hence every reachable
program state is a start cursor (`genK23_reach`), every run is empty (`genK23_run_nil`), and the
initial configuration is a `Fault` (`genK23_initial_fault`). The four open obligations of round 1
and DRF are discharged on this launch (`genK23_footReach`, `genK23_casReach`, `genK23_ownActor`,
`genK23_rosters`, `genK23_drf`, assembled in `k23Wrap_soundLaunch_sym`), but vacuously: no thread
reaches `DD:61` or `DD:66`. Every K23 wrapper theorem is vacuous until the #2804 K23 steps land.

**Refusal witnesses** (the targets the #2804 K23 steps must flip): `genK23_initial_fault` with
`lanes_step` (`DD:57`); `warp_reduce_sum_eval` (`DD:111`) and `shuffle_elect_eval` (`DD:112`,
CTAs `bx ≥ 1`). Each callee has no `Expr.eval` case, for any arguments and in any frame. Round 6:
`ceildiv_eval` (`DD:85`) and `truncdiv_eval` (`DD:103`) are flipped by the stacked candidate
scalar step (#2928). -/

/-- Round 11. The `DD:58` branch on `bx` with else arm `R`. -/
def k23BrOf (R : List Statement) : Statement :=
  .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) R

/-- The `DD:58` branch on `bx` (`DD:59`–`DD:118`). -/
def k23Br : Statement := k23BrOf bxRest

theorem genBody_split (N E C A T : Nat) :
    genBody N E C A T = facts N E C A T ++ [tid, lanes, k23Br] := rfl

/-- `DD:56` after the query lowering. -/
def tidL (tx : Nat) : Statement := .assign (.variable `tx) (.integer tx)

/-- The launch facts after the query lowering: P1′ becomes `rank = r`. -/
def factsL (N E C A T r : Nat) : List Statement :=
  [.assign (.variable `num_ranks) (.integer N), .assign (.variable `num_experts) (.integer E),
   .assign (.variable `num_channels) (.integer C), .assign (.variable `expert_alignment) (.integer A)] ++
  factoryFacts T ++
  [.assign (.variable `rank) (.integer r), SyncCut.declareThreads 128, MemCut.declareRanks N,
   MemCut.declareDeepEP] ++
  BlocksCut.declare `barrier_signal 0 (128 * N)


/-! ## Round 11 (#2961 P14): the generated start with the `DD:111` warp exchange site -/

/-- Round 11 (#2961 P14). `chanLoop` after `WarpShuffle.rewrite`: the `DD:111` reduction
`cnt[0] = T.warp_reduce_sum(cnt[0])` reads this thread's exchange cell of site 0 and advances
the site's occurrence counter. -/
def chanLoopW : Statement :=
  .loop [`channel_id] `T.serial [.pos (vi `warp_id), .pos (vi `num_channels), .pos (vi `num_warps)]
    [.assign (.variable `num_tokens_per_channel) (.call `T.truncdiv
        [.pos (bin .sub (bin .add (vi `num_tokens) (vi `num_channels)) (vz 1)), .pos (vi `num_channels)]),
     .assign (.variable `token_start_idx) (.call `T.min
        [.pos (bin .mul (vi `num_tokens_per_channel) (vi `channel_id)), .pos (vi `num_tokens)]),
     .assign (.variable `token_end_idx) (.call `T.min
        [.pos (bin .add (vi `token_start_idx) (vi `num_tokens_per_channel)), .pos (vi `num_tokens)]),
     .assign (.variable `cnt) (.call `T.alloc_var [.pos (.string "int32")]),
     .assign (wr `cnt [vz 0]) (vz 0),
     .loop [`i] `T.serial [.pos (bin .add (vi `token_start_idx) (vi `lane_id)), .pos (vi `token_end_idx),
        .pos (vz 32)]
       [.update (wr `cnt [vz 0]) .add (rd `is_token_in_rank [vi `i, vi `dst_rank])],
     .assign (wr `cnt [vz 0]) (WarpShuffle.received 0), WarpShuffle.advance 0,
     .branch (.call `T.shuffle_elect [.pos (vz 32)])
       [.assign (wr `channel_prefix_matrix [vi `dst_rank, vi `channel_id]) (rd `cnt [vz 0])] []]

/-- Round 11. `bxRest` after `WarpShuffle.rewrite`. -/
def bxRestW : List Statement :=
  [.assign (.variable `dst_rank) (bin .sub (vi `bx) (vz 1)), chanLoopW, sync,
   .branch (bin .eq (vi `tx) (vz 0))
     [.loop [`i] `T.serial [.pos (vz 1), .pos (vi `num_channels)]
       [.update (wr `channel_prefix_matrix [vi `dst_rank, vi `i]) .add
          (rd `channel_prefix_matrix [vi `dst_rank, bin .sub (vi `i) (vz 1)])]] []]

/-- Round 11. The `bx` branch after `WarpShuffle.rewrite`. -/
def k23BrW : Statement := k23BrOf bxRestW

/-- Round 11. The occurrence counter of site 0 starts at 0 (`WarpShuffle.generatedStart`). -/
def occ0 : Statement := .assign (.index WarpShuffle.occurrenceName [.atIndex (.integer 0)]) (.integer 0)

/-- Round 11. The exchange cells of thread `tx` of CTA `bx` on rank `r`: one site. -/
def wxs (r bx tx : Nat) : List (Name × Expr.Scalar) :=
  WarpShuffle.bindings ⟨r, [bx]⟩ tx 1 WarpShuffle.occurrenceBound

/-- Round 11. A start frame with the exchange cells of `wxs` bound and fixed in front. -/
def wFrame (r bx tx : Nat) (fr : Expr.Frame) : Expr.Frame :=
  ⟨fr.memory, wxs r bx tx ++ fr.names, (wxs r bx tx).map Prod.fst ++ fr.fixed, fr.floats⟩

/-- Round 11. The state after the `occ0` store of thread `tx` of CTA `0` on rank `r`. -/
def occW (r tx : Nat) (σ : DistState) : DistState :=
  σ.putCell ⟨.«local» ⟨r, [0]⟩ tx, ⟨"#warp_occurrence"⟩, 0⟩ (VeriTile.Triton.MemCell.of .int 0)

/-- Round 11 (#2961 P14). **The generated body has one warp exchange site**, `DD:111` in the
CTAs `bx ≥ 1`, and `WarpShuffle.rewrite` changes nothing else. -/
theorem rewrite_genBody (N E C A T : Nat) :
    WarpShuffle.rewrite (genBody N E C A T) = (facts N E C A T ++ [tid, lanes, k23BrW], 1) := rfl

theorem genArgs_lin (N E C T r bx tx : Nat) : (genArgs N E C T r bx tx).linearThreadIdx = tx := by
  simp [ScaleArgs.linearThreadIdx, genArgs]

open private lowerBody from VeriTile.TileLang.Scale.ThreadLaunch in
/-- Round 11. An `.ok` start of `WarpShuffle.generatedStart` on a body with a site: the start
frame, the lowered body (the occurrence counters, then the rewritten body), and the exchange
cells bound in front. -/
theorem generatedStart_ok {a : ScaleArgs} {σ : DistState} {body : List Statement}
    {fl : Option Expr.Floats} {p : Cursor} (hn : (WarpShuffle.rewrite body).2 ≠ 0)
    (hr : ThreadReturn.hasReturn body = Bool.false)
    (h : WarpShuffle.generatedStart a σ body [] fl = .ok p) :
    ∃ fr ys, a.toExecFrame σ fl = .ok fr ∧
      lowerBody a ((List.range (WarpShuffle.rewrite body).2).map (fun i =>
        Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer i)]) (.integer 0)) ++
        (WarpShuffle.rewrite body).1) = .ok ys ∧
      p = Cursor.start ⟨fr.memory, WarpShuffle.bindings a.cta a.linearThreadIdx (WarpShuffle.rewrite body).2
          WarpShuffle.occurrenceBound ++ fr.names,
        (WarpShuffle.bindings a.cta a.linearThreadIdx (WarpShuffle.rewrite body).2
          WarpShuffle.occurrenceBound).map (·.1) ++ fr.fixed, fr.floats⟩ ys [] := by
  unfold WarpShuffle.generatedStart at h
  rw [ThreadReturn.elim_of_not_hasReturn body [] hr, List.append_nil] at h
  dsimp only [bind, Except.bind] at h
  rw [if_neg hn] at h
  cases hf : a.toExecFrame σ fl with
  | error e => simp [hf] at h
  | ok fr =>
    simp only [hf] at h
    split at h
    · cases h
    · split at h
      · simp only [ScaleArgs.initialCursor, hf, bind, Except.bind, pure, Except.pure] at h
        cases hl : lowerBody a ((List.range (WarpShuffle.rewrite body).2).map (fun i =>
            Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer i)]) (.integer 0)) ++
            (WarpShuffle.rewrite body).1) with
        | error e => simp [hl] at h
        | ok ys =>
          simp only [hl, Except.ok.injEq] at h
          exact ⟨fr, ys, rfl, rfl, h.symm⟩
      · cases h

theorem eval_zero (f : Expr.Frame) : Expr.eval f (.integer 0) = .ok (.integer 0) := by
  simp [Expr.eval]; rfl

open private integer from VeriTile.TileLang.DSL.Expr in
theorem subs_zero (f : Expr.Frame) : Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point 0] := by
  simp [Expr.subscripts, eval_zero, integer, bind, Except.bind, pure, Except.pure]

theorem lookup_occ (r tx : Nat) (ns : List (Name × Expr.Scalar)) :
    (wxs r 0 tx ++ ns).lookup WarpShuffle.occurrenceName = some (.region ⟨⟨.«local» ⟨r, [0]⟩ tx,
      ⟨"#warp_occurrence"⟩, 0⟩, Expr.denseAxes [1], .int, Bool.false⟩) := rfl

open private assign lookupView narrow from VeriTile.TileLang.DSL.Expr in
/-- Round 11. The `occ0` store in a frame whose names start with the exchange cells of CTA 0:
it writes the int32 `0` into cell 0 of `#warp_occurrence` in the thread's local space. -/
theorem occ0_step (r tx : Nat) (σ : DistState) (ns : List (Name × Expr.Scalar)) (fx : List Name)
    (fl : Option Expr.Floats) :
    Expr.step ⟨σ, wxs r 0 tx ++ ns, fx, fl⟩ occ0 = .ok ⟨occW r tx σ, wxs r 0 tx ++ ns, fx, fl⟩ := by
  simp only [Expr.step, occ0, eval_zero, bind, Except.bind]
  unfold assign
  simp only [lookupView, lookup_occ, subs_zero]
  rfl

open private lowerStmt lowerBody lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
theorem lower_k23BrW (a : ScaleArgs) : lowerStmt a k23BrW = .ok k23BrW := by
  simp [k23BrW, k23BrOf, bx0, bxRestW, chanLoopW, if65, acq, ldAcq, sync, prefix73, expert80, copy91, k23Clears,
    clearCall, dd61, dd70, stValue, st66, st68, Cursor.rendezvousCall, rd, wr, vi, vz, bin,
    WarpShuffle.received, WarpShuffle.advance, WarpShuffle.occurrence,
    lowerStmt, lowerBody, lowerPlace, lowerScaleQueries, lowerScaleQueriesValues,
    lowerScaleQueriesArgs, lowerScaleQueriesIndices, isScaleScalarQuery,
    bind, Except.bind, pure, Except.pure]

open private lowerStmt lowerBody lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
theorem lower_occ0 (a : ScaleArgs) : lowerStmt a occ0 = .ok occ0 := by
  simp [occ0, lowerStmt, lowerPlace, lowerScaleQueries,
    lowerScaleQueriesIndices, bind, Except.bind, pure, Except.pure]

theorem occStart_eq : ((List.range 1).map fun i =>
    Statement.assign (.index WarpShuffle.occurrenceName [.atIndex (.integer i)]) (.integer 0)) = [occ0] := rfl

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- Round 11. **The lowered generated start body, exactly**: `occ0`, the lowered facts, `DD:56`,
`DD:57`, and the rewritten `bx` branch. -/
theorem genK23_loweredW_eq {N E C A T r bx tx : Nat} (hr : r < N) (hr32 : r < int32Limit)
    (htx : tx < 128) {ys : List Statement}
    (h : lowerBody (genArgs N E C T r bx tx) ([occ0] ++ (facts N E C A T ++ [tid, lanes, k23BrW])) = .ok ys) :
    ys = occ0 :: (factsL N E C A T r ++ tidL tx :: lanes :: [k23BrW]) := by
  have h32 : tx < int32Limit := by unfold int32Limit; omega
  have hb := lower_k23BrW (genArgs N E C T r bx tx)
  have ho := lower_occ0 (genArgs N E C T r bx tx)
  simp only [genArgs] at hb ho
  simp [facts, factoryFacts, p1Prime, SyncCut.declareThreads, MemCut.declareRanks,
    MemCut.declareDeepEP, BlocksCut.declare, List.cons_append, List.nil_append, tid, lanes,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesValues,
    isScaleScalarQuery, evalQueryNat, checkedNat, genArgs, hr, hr32, h32, htx,
    bind, Except.bind, pure, Except.pure, hb, ho] at h
  rw [← h]; rfl

theorem factsL_tid_plainW (N E C A T r tx : Nat) :
    Macro.anyNestedList (Cursor.site []) ((occ0 :: factsL N E C A T r) ++ [tidL tx]) = Bool.false := by
  rfl

/-- **RETIRED (round 7).** The front end of rounds 2 to 6: `DD:57` has no expression-kernel step,
so `Expr.step` refuses `lane_id, warp_id = tx % 32, tx // 32` in every frame. #2804 P7 (landed in
fork/main) admits the tuple assignment, so this is false (`not_lanesRefused`); the round 2 to 6
results that used it now take it as the hypothesis `hL` and are vacuous. -/
def LanesRefused : Prop := ∀ g : Expr.Frame, Expr.step g lanes = .error "unsupported scalar expression"

open private binary signed int32 intOf assign from VeriTile.TileLang.DSL.Expr in
/-- Round 7: `LanesRefused` is false on fork/main. Where `tx` is bound to a boolean, the `DD:57`
step does reach `tx % 32` and refuses it with "incompatible scalar operands", not with the
round 2 to 6 text. (`lanes_run` below gives the positive step on an int32 `tx`.) -/
theorem not_lanesRefused : ¬ LanesRefused := by
  intro h
  have h1 := h ⟨.single default, [(`tx, .boolean Bool.true)], [], none⟩
  simp [Expr.step, lanes, Expr.eval, binary, intOf, bind, Except.bind, pure, Except.pure] at h1

/-- RETIRED (round 7): under the refuted `LanesRefused`. -/
theorem lanes_step (hL : LanesRefused) (g : Expr.Frame) :
    Expr.step g lanes = .error "unsupported scalar expression" := hL g

/-- RETIRED (round 7): under the refuted `LanesRefused`. -/
theorem lanes_stmtFx (hL : LanesRefused) (ctx : Worker) (lib : Ops.Library) (g : Expr.Frame) :
    (stmtFx ctx lanes lib).run g = .error "unsupported scalar expression" := by
  exact lanes_step hL g

theorem site_false_of_anyNested' {p : Statement → Bool} {s : Statement}
    (h : Macro.anyNested p s = Bool.false) : p s = Bool.false := by
  cases s <;> simp_all [Macro.anyNested]

theorem walkS_plain' (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    {s : Statement} {after : List Statement} {K : Walk}
    (h : Macro.anyNested (Cursor.site sig) s = Bool.false) :
    Nested.walkS ctx sig chk s after K lib = Walk.seq (stmtFx ctx s lib) K := by
  have hs := site_false_of_anyNested' h
  cases s <;> simp_all [Nested.walkS, Nested.plain, Macro.anyNested]

theorem walkL_plain' (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ (ss after : List Statement) (K : Walk),
      Macro.anyNestedList (Cursor.site sig) ss = Bool.false → ∀ f,
      (Nested.walkL ctx sig chk ss after K lib).run f = (stmtsFx ctx ss lib).run f >>= K.run
  | [], after, K, _, f => by
    simp only [Nested.walkL, stmtsFx, Fx.ok]
    rfl
  | s :: ss, after, K, h, f => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    rw [Nested.walkL, walkS_plain' ctx sig chk lib h.1]
    simp only [Walk.seq, stmtsFx, Fx.seq]
    cases (stmtFx ctx s lib).run f with
    | error e => rfl
    | ok g => exact walkL_plain' ctx sig chk lib ss after K h.2 g

theorem walkL_append' (ctx : Worker) (sig : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ (A B after : List Statement) (K : Walk),
      Nested.walkL ctx sig chk (A ++ B) after K lib =
        Nested.walkL ctx sig chk A (B ++ after) (Nested.walkL ctx sig chk B after K lib) lib
  | [], B, after, K => by simp only [List.nil_append, Nested.walkL]
  | s :: A, B, after, K => by
    rw [List.cons_append, Nested.walkL, Nested.walkL, walkL_append' ctx sig chk lib A B after K,
      List.append_assoc]

theorem stmtsFx_run_append (ctx : Worker) (lib : Ops.Library) :
    ∀ (A B : List Statement) (g : Expr.Frame),
      (stmtsFx ctx (A ++ B) lib).run g = (stmtsFx ctx A lib).run g >>= (stmtsFx ctx B lib).run
  | [], B, g => by simp only [List.nil_append, stmtsFx, Fx.ok]; rfl
  | s :: A, B, g => by
    simp only [List.cons_append, stmtsFx, Fx.seq]
    cases (stmtFx ctx s lib).run g with
    | error e => rfl
    | ok h => exact stmtsFx_run_append ctx lib A B h

theorem anyNested_of_list {p : Statement → Bool} :
    ∀ {xs : List Statement}, Macro.anyNestedList p xs = Bool.false → ∀ x ∈ xs, Macro.anyNested p x = Bool.false
  | [], _, x, hx => by cases hx
  | s :: ss, h, x, hx => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    rcases List.mem_cons.1 hx with rfl | hx
    · exact h.1
    · exact anyNested_of_list h.2 x hx

/-- A cursor whose statements start with site-free statements and then a statement that fails in
every frame fails its walk, whichever form the walk takes. -/
theorem walk_error_at {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {fr : Expr.Frame} {xs rest : List Statement} {s : Statement}
    (hxs : Macro.anyNestedList (Cursor.site []) xs = Bool.false)
    (hs : Macro.anyNested (Cursor.site []) s = Bool.false)
    (herr : ∀ g, ∃ e, (stmtFx ctx s lib).run g = .error e) (g : Expr.Frame) :
    ∃ e, (Nested.walk ctx layout (Cursor.start fr (xs ++ s :: rest) []) lib).run g = .error e := by
  unfold Nested.walk
  split
  · change ∃ e, (Nested.walkL ctx [] _ (xs ++ s :: rest) [] _ lib).run g = .error e
    rw [walkL_append', walkL_plain' ctx [] _ lib xs _ _ hxs]
    cases (stmtsFx ctx xs lib).run g with
    | error e => exact ⟨e, rfl⟩
    | ok h =>
      rw [Nested.walkL, walkS_plain' ctx [] _ lib hs]
      obtain ⟨e, he⟩ := herr h
      exact ⟨e, by show (stmtFx ctx s lib).run h >>= _ = _; rw [he]; rfl⟩
  · rename_i hn
    have hpos : ∀ x ∈ xs, (!Cursor.site [] x) = Bool.true := fun x hx => by
      rw [site_false_of_anyNested' (anyNested_of_list hxs x hx)]; rfl
    have hcode : (Cursor.start fr (xs ++ s :: rest) []).code =
        xs ++ s :: (rest.takeWhile fun x => !Cursor.site [] x) := by
      simp only [Cursor.code, Cursor.start]
      rw [List.takeWhile_append_of_pos hpos, List.takeWhile_cons_of_pos (by rw [site_false_of_anyNested' hs]; rfl)]
    have he : ∃ e, ((Cursor.start fr (xs ++ s :: rest) []).effect ctx lib).run g = .error e := by
      unfold Cursor.effect Cursor.localPrefix
      rw [if_neg hn, hcode]
      change ∃ e, (stmtsFx ctx (xs ++ s :: List.takeWhile (fun x => !Cursor.site [] x) rest) lib).run g = .error e
      rw [stmtsFx_run_append]
      cases (stmtsFx ctx xs lib).run g with
      | error e => exact ⟨e, rfl⟩
      | ok h =>
        obtain ⟨e, he⟩ := herr h
        exact ⟨e, by show (stmtFx ctx s lib).run h >>= _ = _; rw [he]; rfl⟩
    obtain ⟨e, he⟩ := he
    exact ⟨e, by simp only [Nested.flat, Cursor.checkedEffect, Fx.seq, he]; rfl⟩

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- **The lowered start body.** The query lowering turns P1′ into `rank = r` and `DD:56` into
`tx = <thread index>`, keeps `DD:57`, and leaves the `bx` branch in some lowered form. -/
theorem genK23_lowered {N E C A T r bx tx : Nat} (hr : r < N) (hr32 : r < int32Limit)
    (htx : tx < 128) {ys : List Statement}
    (h : lowerBody (genArgs N E C T r bx tx) (genBody N E C A T) = .ok ys) :
    ∃ b, ys = factsL N E C A T r ++ tidL tx :: lanes :: [b] := by
  have h32 : tx < int32Limit := by unfold int32Limit; omega
  rw [genBody_split] at h
  cases hb : lowerStmt (genArgs N E C T r bx tx) k23Br with
  | error e =>
    simp only [genArgs] at hb
    simp [facts, factoryFacts, p1Prime, SyncCut.declareThreads, MemCut.declareRanks,
      MemCut.declareDeepEP, BlocksCut.declare, List.cons_append, List.nil_append, tid, lanes,
      lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesValues,
      isScaleScalarQuery, evalQueryNat, checkedNat, genArgs, hr, hr32, h32, htx,
      bind, Except.bind, pure, Except.pure, hb] at h
  | ok b =>
    simp only [genArgs] at hb
    simp [facts, factoryFacts, p1Prime, SyncCut.declareThreads, MemCut.declareRanks,
      MemCut.declareDeepEP, BlocksCut.declare, List.cons_append, List.nil_append, tid, lanes,
      lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesValues,
      isScaleScalarQuery, evalQueryNat, checkedNat, genArgs, hr, hr32, h32, htx,
      bind, Except.bind, pure, Except.pure, hb] at h
    exact ⟨b, by rw [← h]; rfl⟩

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- Round 5. **A rank outside int32 has no lowered body**: P1′ lowers `T.get_rank()` through the
int32 check, so the start cursor is an error state. With it the stuck analysis needs no bound
on `N`. -/
theorem genK23_lowered_big {N E C A T r bx tx : Nat} (hr32 : ¬ r < int32Limit)
    (ys : List Statement) : lowerBody (genArgs N E C T r bx tx) (genBody N E C A T) ≠ .ok ys := by
  intro h
  rw [genBody_split] at h
  by_cases hrN : r < N <;>
  simp [facts, factoryFacts, p1Prime, SyncCut.declareThreads, MemCut.declareRanks,
    MemCut.declareDeepEP, BlocksCut.declare, List.cons_append, List.nil_append, tid, lanes,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries,
    isScaleScalarQuery, evalQueryNat, checkedNat, genArgs, hr32, hrN,
    bind, Except.bind, pure, Except.pure] at h

/-- `genK23_start` with the DL-120 check discharged (`genK23_uniform`). -/
theorem genK23_start_sym (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) :
    (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) =
      some (WarpShuffle.generatedStart (genArgs N E C T r bx tx) σ₀ (genBody N E C A T) [] none) :=
  genK23_start plan env σ₀ (genK23_uniform N E C A T) hr hbx htx

open private lowerBody from VeriTile.TileLang.Scale.ThreadLaunch in
/-- **The start cursor.** A thread starts in an error state, or at a cursor on the lowered body:
round 11 (#2961 P14), the site-0 occurrence counter store `occ0`, then the lowered launch facts,
`DD:56`, `DD:57` and the `bx` branch. Restated in round 11 from the body without `occ0`, with the
hypothesis `hN` added. -/
theorem genK23_start_shape (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {pc : Except String Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some pc) :
    (∃ e, pc = .error e) ∨
      ∃ fr b, pc = .ok (Cursor.start fr (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [b]) []) := by
  cases pc with
  | error e => exact Or.inl ⟨e, rfl⟩
  | ok p =>
    rw [genK23_start_sym plan env σ₀ hr hbx htx, Option.some.injEq] at h
    obtain ⟨fr, ys, -, hl, rfl⟩ := generatedStart_ok (by rw [rewrite_genBody]; exact Nat.one_ne_zero) (genBody_noReturn _ _ _ _ _) h
    rw [rewrite_genBody, occStart_eq] at hl
    exact Or.inr ⟨_, k23BrW, by rw [genK23_loweredW_eq hr (Nat.lt_trans hr hN) htx hl]; rfl⟩

theorem factsL_tid_plain (N E C A T r tx : Nat) :
    Macro.anyNestedList (Cursor.site []) (factsL N E C A T r ++ [tidL tx]) = Bool.false := by
  rfl

theorem lanes_plain : Macro.anyNested (Cursor.site []) lanes = Bool.false := rfl

/-- **Every thread is stuck at its start.** At every start cursor of the generated K23 launch the
segment never succeeds and the next step is the finish: the walk reaches `DD:57` and fails there
(`lanes_step`), or the start cursor is an error state. -/
theorem genK23_start_stuck (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {a : Agent} {pc : Except String Cursor}
    (_h : (genK23Launch plan env σ₀ N E C A T).start a = some pc) :
    (∀ σ, (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).run σ = none) ∧
      ∀ σ, ((genK23Launch plan env σ₀ N E C A T).program a).next pc σ = .finish := by
  exact (not_lanesRefused hL).elim

/-- **Reachable program states.** Every reachable program state of the generated K23 launch is
the agent's start cursor. -/
theorem genK23_reach (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {a : Agent} {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) a c) :
    ∃ pc, (genK23Launch plan env σ₀ N E C A T).start a = some pc ∧ c = .ready pc := by
  induction h with
  | start h => exact ⟨_, h, rfl⟩
  | @next pc σ c _ hc ih =>
    obtain ⟨pc0, hs, he⟩ := ih
    cases he
    rw [(genK23_start_stuck hL plan env σ₀ hs).2 σ] at hc
    cases hc
  | fire _ _ ih =>
    obtain ⟨pc0, -, he⟩ := ih
    cases he

/-- `K23CasReach`, discharged: no reachable program state is waiting. -/
theorem genK23_casReach (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} : K23CasReach (genK23Launch plan env σ₀ N E C A T) := by
  intro a h t k hr
  obtain ⟨pc, -, he⟩ := genK23_reach hL plan env σ₀ hr
  cases he

/-- `OwnActor`, discharged: no reachable program state is waiting. -/
theorem genK23_ownActor (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} : OwnActor (genK23Launch plan env σ₀ N E C A T) := by
  intro a h t k hr
  obtain ⟨pc, -, he⟩ := genK23_reach hL plan env σ₀ hr
  cases he

/-- No step leaves the initial configuration. -/
theorem genK23_no_step (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ σ : DistState)
    {N E C A T : Nat} {c : Choice} {t : Config (Except String Cursor)}
    (st : step (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) c t) :
    False := by
  cases st with
  | segment atPC code owner access success =>
    simp only [Launch.initial, Option.map_eq_some_iff] at atPC
    obtain ⟨pc, hpc, he⟩ := atPC
    injection he with he
    subst he code
    rw [(genK23_start_stuck hL plan env σ₀ hpc).1] at success
    cases success
  | fire atPC owned events =>
    simp only [Launch.initial, Option.map_eq_some_iff] at atPC
    obtain ⟨pc, -, he⟩ := atPC
    cases he
  | deliver outstanding => simp [Launch.initial] at outstanding

/-- **Every run of the generated K23 launch is empty.** -/
theorem genK23_run_nil (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ σ : DistState)
    {N E C A T : Nat} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    sched = [] ∧ f = (genK23Launch plan env σ₀ N E C A T).initial σ := by
  cases run with
  | nil => exact ⟨rfl, rfl⟩
  | cons st _ => exact (genK23_no_step hL plan env σ₀ σ st).elim

/-- The `rosters` field, discharged: every trace of a run is empty.
**RETIRED (round 7):** it now takes the refuted `LanesRefused` as hypothesis `hL`. **VACUOUS (round 6 label).** It holds because every run of the generated launch is empty (`genK23_run_nil`): `DD:57` has no `.tuple` step (`lanes_step`), also with the candidate steps #2928 and #2922 stacked. It waits on the `.tuple` assignment step of #2804 (row 1 of the K23 steps), and then on the whole per-thread event sequence under `K23Roster`. -/
theorem genK23_rosters (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} :
    ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace := by
  intro s sched f run
  obtain ⟨-, rfl⟩ := genK23_run_nil hL plan env σ₀ s run
  intro pre x post e
  simp [Launch.initial, Machine.trace] at e

/-- DRF holds, because every run is empty.
**RETIRED (round 7):** it now takes the refuted `LanesRefused` as hypothesis `hL`. **VACUOUS (round 6 label).** It holds because every run of the generated launch is empty (`genK23_run_nil`): `DD:57` has no `.tuple` step (`lanes_step`), also with the candidate steps #2928 and #2922 stacked. It waits on the `.tuple` assignment step of #2804 (row 1 of the K23 steps), and then on the whole per-thread event sequence under `K23Roster`. -/
theorem genK23_drf (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ σ : DistState)
    {N E C A T : Nat} : DRF (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched f run
  obtain ⟨-, rfl⟩ := genK23_run_nil hL plan env σ₀ σ run
  rintro ⟨i, j, x, y, p, k, k', m, m', -, hx, -⟩
  simp [Launch.initial] at hx

/-- **The generated K23 launch faults at its initial configuration** (`0 < N`): thread `0` of CTA
`0` on rank `0` is ready and has no step. -/
theorem genK23_initial_fault (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ σ : DistState)
    {N E C A T : Nat} (hN0 : 0 < N) :
    Fault (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) := by
  -- Round 11: the start is `generatedStart` (#2961); the retired hypothesis `hL` is refuted.
  exact absurd hN0 fun _ => (not_lanesRefused hL).elim

theorem toExecFrame_names {args : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {fr : Expr.Frame} (h : args.toExecFrame s fl = .ok fr) :
    fr.names = args.binders.zip (args.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i)) ++
      args.tensors := by
  unfold ScaleArgs.toExecFrame at h
  split at h
  · cases h
  · split at h
    · cases h
    · cases h; rfl

/-- The start names bind only global tensors and the CTA binder. -/
theorem genK23_start_scoped (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    Expr.Scoped (genAgent r bx tx) p.names := by
  rw [genK23_start_sym plan env σ₀ hr hbx htx, Option.some.injEq] at h
  obtain ⟨fr, ys, hf, -, rfl⟩ := generatedStart_ok (by rw [rewrite_genBody]; exact Nat.one_ne_zero) (genBody_noReturn _ _ _ _ _) h
  intro n reg hm
  rw [show (Cursor.start _ ys []).names = _ ++ fr.names from rfl, List.mem_append] at hm
  rcases hm with hm | hm
  · -- Round 11: the exchange cells are in the thread's own local space.
    exact WarpShuffle.bindings_scoped ⟨r, [bx]⟩ (tx / 32) tx 1 WarpShuffle.occurrenceBound n reg
      (by simpa only [genArgs_lin, rewrite_genBody] using hm)
  · rw [toExecFrame_names hf] at hm
    simp only [genArgs, tensors, view, List.map_cons, List.map_nil, List.zip_cons_cons,
        List.zip_nil_right, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
        or_false, Prod.mk.injEq, reduceCtorEq, and_false, false_or, Expr.Scalar.region.injEq] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
      ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;>
      exact ViewName.visible_global _ _ _ _

/-- `K23FootReach`, discharged: every reachable program state is a start cursor, whose names are
scoped, so `Nested.threadLaunch_footprints_lib` applies. -/
theorem genK23_footReach (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} : K23FootReach (genK23Launch plan env σ₀ N E C A T) := by
  intro a pc hreach
  obtain ⟨pc0, hs, he⟩ := genK23_reach hL plan env σ₀ hreach
  cases he
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  have hs' := hs
  rw [genK23Launch, Nested.threadLaunchAtCells_program]
  simp only [Nested.threadLaunchAt]
  apply Unroll.threadLaunchLib_footprints
  · intro a _
    exact contractsSoundAt_threadLibraryAt _ plan
  · intro args p hargs hp
    subst hp
    have hg := genThreads_args (E := E) (C := C) (T := T) hr hbx htx
    rw [genArgs_agent] at hg
    rw [hg] at hargs
    cases hargs
    rw [genArgs_agent]
    exact genK23_start_scoped plan env σ₀ hr hbx htx hs'

/-- CANDIDATE, NO CLAIM. **Vacuous until the #2804 K23 steps land** (tier A, #2804): every thread of the generated launch is stuck at its start (`genK23_start_stuck`). **The K23 wrapper's `SoundLaunch` with every K23 obligation
discharged**, under the named grid premise `K23GridRank` and `N < 2^31`. Vacuous in substance: the
generated launch never leaves its start cursors (`genK23_start_stuck`).
**RETIRED (round 7):** it now takes the refuted `LanesRefused` as hypothesis `hL`. **VACUOUS (round 6 label).** It holds because every run of the generated launch is empty (`genK23_run_nil`): `DD:57` has no `.tuple` step (`lanes_step`), also with the candidate steps #2928 and #2922 stacked. It waits on the `.tuple` assignment step of #2804 (row 1 of the K23 steps), and then on the whole per-thread event sequence under `K23Roster`. -/
theorem k23Wrap_soundLaunch_sym (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N) :
    SoundLaunch (k23WrapLaunch plan env σ₀ N E C A T) :=
  k23Wrap_soundLaunch plan env σ₀ hg (genK23_footReach hL plan env σ₀) (genK23_casReach hL plan env σ₀)
    (genK23_ownActor hL plan env σ₀) (genK23_rosters hL plan env σ₀)

open private tirCeilDiv tirTruncDiv divOperands signed int32 integer intOf
  from VeriTile.TileLang.DSL.Expr in
/-- **Flipped by the stacked scalar step** (round 6, candidate #2928 at `52c750a3b`): on int32
operands with `y > 0` and the int32 guards on `x + y`, `x + y - 1` and the quotient,
`T.ceildiv(a, b)` evaluates to `FloorDiv(a + b - 1, b)`. Rounds 2 to 5 stated a refusal here. -/
theorem ceildiv_eval {g : Expr.Frame} {a b : Value} {x y : Int}
    (ha : Expr.eval g a = .ok (.integer x)) (hb : Expr.eval g b = .ok (.integer y)) (hy : 0 < y)
    (h0 : x + y < 2^31) (h1 : -2^31 ≤ x + y - 1)
    (h3 : -2^31 ≤ (x + y - 1).fdiv y) (h4 : (x + y - 1).fdiv y < 2^31) :
    Expr.eval g (.call `T.ceildiv [.pos a, .pos b]) = .ok (.integer ((x + y - 1).fdiv y)) := by
  have hy0 : (y == 0) = Bool.false := by simp; omega
  have c1 : -2147483648 ≤ x + y ∧ x + y < 2147483648 := by omega
  have c2 : -2147483648 < x + y ∧ x + y ≤ 2147483648 := by omega
  have c3 : -2147483648 ≤ (x + y - 1).fdiv y ∧ (x + y - 1).fdiv y < 2147483648 := by omega
  simp [Expr.eval, ha, hb, tirCeilDiv, divOperands, intOf, signed, int32, integer, hy0, c1, c2, c3,
    bind, Except.bind, pure, Except.pure]

open private tirCeilDiv tirTruncDiv divOperands signed int32 integer intOf
  from VeriTile.TileLang.DSL.Expr in
/-- **Flipped by the stacked scalar step**: on int32 operands with `y ≠ 0` and an int32 quotient,
`T.truncdiv(a, b)` evaluates to the quotient truncated toward zero. Rounds 2 to 5 stated a
refusal. -/
theorem truncdiv_eval {g : Expr.Frame} {a b : Value} {x y : Int}
    (ha : Expr.eval g a = .ok (.integer x)) (hb : Expr.eval g b = .ok (.integer y)) (hy : y ≠ 0)
    (h3 : -2^31 ≤ x.tdiv y) (h4 : x.tdiv y < 2^31) :
    Expr.eval g (.call `T.truncdiv [.pos a, .pos b]) = .ok (.integer (x.tdiv y)) := by
  have hy0 : (y == 0) = Bool.false := by simpa using hy
  simp [Expr.eval, ha, hb, tirTruncDiv, divOperands, intOf, signed, int32, hy0,
    bind, Except.bind, pure, Except.pure]
  exact ⟨by omega, by omega⟩

/-- Refusal witness: `T.warp_reduce_sum` has no `Expr.eval` case.
**RETIRED (round 11):** no longer the `DD:111` refusal of the generated launch. Since #2961 (#2804
P14) the generated start rewrites `DD:111` into a read of the thread's exchange cell of site 0
(`rewrite_genBody`, `chanLoopW`), through the landed `Nested.threadLaunchAtCells_start_warp`, so
`Expr.eval` never meets the call on the generated body. The value read is the warp sum under the
landed named premise `WarpShuffle.SumUniform` (`WarpShuffle.faithful_sum`, DL-172). The statement
stays true of `Expr.eval` and is kept unused. -/
theorem warp_reduce_sum_eval (g : Expr.Frame) (args : List Argument) :
    Expr.eval g (.call `T.warp_reduce_sum args) = .error "unsupported scalar expression" := by
  simp [Expr.eval]; rfl

/-- Round 7: flipped by #2804 P4 (landed). `T.shuffle_elect` now evaluates through
`Expr.shuffleElect`, which reads the thread index, the elected lane and the block thread count
from the frame (rounds 2 to 6 stated a refusal here). -/
theorem shuffle_elect_eval (g : Expr.Frame) (args : List Argument) :
    Expr.eval g (.call `T.shuffle_elect args) = Expr.shuffleElect g.names args := by
  simp [Expr.eval]

#axiomsClean ceildiv_eval
#axiomsClean truncdiv_eval
#axiomsClean warp_reduce_sum_eval
#axiomsClean shuffle_elect_eval
#axiomsClean cells_checkL_append
#axiomsClean cells_hasExitL_append
#axiomsClean stmtsRefs_append
#axiomsClean writtenList_append
#axiomsClean cells_fix_congr
#axiomsClean cells_uniformCheck_congr
#axiomsClean facts_hasExitL
#axiomsClean facts_stmtsRefs
#axiomsClean facts_writtenList
#axiomsClean facts_checkL
#axiomsClean genK23_uniform
#axiomsClean genBody_split
#axiomsClean lanes_step
#axiomsClean lanes_stmtFx
#axiomsClean site_false_of_anyNested'
#axiomsClean walkS_plain'
#axiomsClean walkL_plain'
#axiomsClean walkL_append'
#axiomsClean stmtsFx_run_append
#axiomsClean anyNested_of_list
#axiomsClean walk_error_at
#axiomsClean genK23_lowered
#axiomsClean genK23_start_sym
#axiomsClean genK23_start_shape
#axiomsClean factsL_tid_plain
#axiomsClean lanes_plain
#axiomsClean genK23_start_stuck
#axiomsClean genK23_reach
#axiomsClean genK23_casReach
#axiomsClean genK23_ownActor
#axiomsClean genK23_no_step
#axiomsClean genK23_run_nil
#axiomsClean genK23_rosters
#axiomsClean genK23_drf
#axiomsClean genK23_initial_fault
#axiomsClean toExecFrame_names
#axiomsClean genK23_start_scoped
#axiomsClean genK23_footReach
#axiomsClean k23Wrap_soundLaunch_sym

#print axioms ceildiv_eval
#print axioms truncdiv_eval
#print axioms warp_reduce_sum_eval
#print axioms shuffle_elect_eval
#print axioms cells_checkL_append
#print axioms cells_hasExitL_append
#print axioms stmtsRefs_append
#print axioms writtenList_append
#print axioms cells_fix_congr
#print axioms cells_uniformCheck_congr
#print axioms facts_hasExitL
#print axioms facts_stmtsRefs
#print axioms facts_writtenList
#print axioms facts_checkL
#print axioms genK23_uniform
#print axioms genBody_split
#print axioms lanes_step
#print axioms lanes_stmtFx
#print axioms site_false_of_anyNested'
#print axioms walkS_plain'
#print axioms walkL_plain'
#print axioms walkL_append'
#print axioms stmtsFx_run_append
#print axioms anyNested_of_list
#print axioms walk_error_at
#print axioms genK23_lowered
#print axioms genK23_start_sym
#print axioms genK23_start_shape
#print axioms factsL_tid_plain
#print axioms lanes_plain
#print axioms genK23_start_stuck
#print axioms genK23_reach
#print axioms genK23_casReach
#print axioms genK23_ownActor
#print axioms genK23_no_step
#print axioms genK23_run_nil
#print axioms genK23_rosters
#print axioms genK23_drf
#print axioms genK23_initial_fault
#print axioms toExecFrame_names
#print axioms genK23_start_scoped
#print axioms genK23_footReach
#print axioms k23Wrap_soundLaunch_sym

#axiomsClean genArgs_agent
#axiomsClean genThreads_args
#axiomsClean genThreads_some
#axiomsClean genK23_uniform_at
#axiomsClean k23Code_eq
#axiomsClean genK23_program
#axiomsClean genK23_start
#axiomsClean genK23_start_some
#axiomsClean nested_nextLocal
#axiomsClean genK23_localNext
#axiomsClean genK23_pidLength
#axiomsClean k23Wrap_soundLaunch
#axiomsClean k23Wrap_implementsAll
#axiomsClean k23Wrap_of_gen_run

#print axioms genArgs_agent
#print axioms genThreads_args
#print axioms genThreads_some
#print axioms genK23_uniform_at
#print axioms except_unit_of_isOk
#print axioms k23Code_eq
#print axioms genK23_program
#print axioms genK23_start
#print axioms genK23_start_some
#print axioms sameLocal_symm'
#print axioms nested_nextLocal
#print axioms genK23_localNext
#print axioms genK23_pidLength
#print axioms k23Wrap_soundLaunch
#print axioms k23Wrap_implementsAll
#print axioms k23Wrap_of_gen_run


/-! ## Round 3: the scalar premise and the CTA 0 stage analysis (tier A, #2804)

`K23ScalarPin` is a named premise: `DD:57` and `T.ceildiv` (`DD:85`) evaluate as the pin does.
Its `DD:57` part (1) is refuted by `lanes_step`, on the current front end and with the
candidate steps #2928 and #2922 stacked, so a result stated under it is vacuous until a `.tuple`
assignment step lands; its `T.ceildiv` part (2) is proved on the stacked scalar step
(`ceildiv_eval`, `scalarPin_of_tuple`). The stage lemmas are therefore
stated over an arbitrary site-free `DD:57` statement and proved without the premise; the premise
enters only where that statement is `lanes` (`pin_lanes`). The CTAs `bx ≥ 1` stay waiting on the
warp step (`T.truncdiv`, `T.warp_reduce_sum`, `T.shuffle_elect`, row 8 of #2804): nothing here is
stated for them. -/

/-- `lane_id = t % 32`, the first target of `DD:57` with its value evaluated first. -/
def laneA (t : Nat) : Statement := .assign (.variable `lane_id) (.integer (t % 32))
/-- `warp_id = t // 32`, the second target of `DD:57`. -/
def laneB (t : Nat) : Statement := .assign (.variable `warp_id) (.integer (t / 32))

/-- **Named premise (DD:57 and DD:85 evaluate as the pin does).** UNSIGNED, CANDIDATE.
(1) `DD:57` `lane_id, warp_id = tx % 32, tx // 32`: in a frame where `tx` is the non-negative
integer `t`, one `Expr.step` of `lanes` is the step of `lane_id = t % 32` followed by the step of
`warp_id = t // 32` (Python floor-division and modulo, which on `t ≥ 0` are `Nat` `/` and `%`).
(2) `T.ceildiv(a, b)` on integers `x`, `y` with `y > 0` evaluates to `FloorDiv(x + y - 1, y)`,
the ceiling of `x / y`, under the pin's int32 guards on `x + y`, `x + y - 1` and on the quotient (round 4:
the scalar step guards `x + y - 1` and the quotient; round 6: its head `52c750a3b` also guards the
intermediate `x + y`, so without that bound (2) would be false at `x + y - 1 = 2^31 - 1`). `DD:85` nests the call in a product, so (2) is stated on `Expr.eval`, through which
`Expr.step` evaluates every assigned value. The scalar front-end step (tier A, #2804) discharges
this premise by proving the two equations. -/
def K23ScalarPin : Prop :=
  (∀ (g : Expr.Frame) (t : Nat), g.names.lookup `tx = some (.integer (t : Int)) → t < 2^31 →
    Expr.step g lanes = (Expr.step g (laneA t) >>= fun g' => Expr.step g' (laneB t))) ∧
  (∀ (g : Expr.Frame) (a b : Value) (x y : Int),
    Expr.eval g a = .ok (.integer x) → Expr.eval g b = .ok (.integer y) → 0 < y →
    x + y < 2^31 → -2^31 ≤ x + y - 1 → x + y - 1 < 2^31 → -2^31 ≤ (x + y - 1).fdiv y →
    (x + y - 1).fdiv y < 2^31 →
    Expr.eval g (.call `T.ceildiv [.pos a, .pos b]) = .ok (.integer ((x + y - 1).fdiv y)))

/-- On the stacked scalar step, `K23ScalarPin` reduces to its `DD:57` part (1). -/
theorem scalarPin_of_tuple
    (h : ∀ (g : Expr.Frame) (t : Nat), g.names.lookup `tx = some (.integer (t : Int)) → t < 2^31 →
      Expr.step g lanes = (Expr.step g (laneA t) >>= fun g' => Expr.step g' (laneB t))) :
    K23ScalarPin :=
  ⟨h, fun _ _ _ _ _ ha hb hy h0 h1 _ h3 h4 => ceildiv_eval ha hb hy h0 h1 h3 h4⟩

/-- Under `K23ScalarPin`, the effect of `DD:57` is the two assignments. -/
theorem pin_lanes (hP : K23ScalarPin) (ctx : Worker) (lib : Ops.Library) {g : Expr.Frame} {t : Nat}
    (ht : g.names.lookup `tx = some (.integer (t : Int))) (h31 : t < 2^31) :
    (stmtFx ctx lanes lib).run g = (stmtsFx ctx [laneA t, laneB t] lib).run g := by
  show Expr.step g lanes = _
  rw [hP.1 g t ht h31]
  simp only [stmtsFx, Fx.seq, Fx.ok]
  show _ = (Expr.step g (laneA t) >>= fun g1 => Expr.step g1 (laneB t) >>= fun g2 => Except.ok g2)
  cases Expr.step g (laneA t) with
  | error e => rfl
  | ok g1 =>
    show Expr.step g1 (laneB t) = (Expr.step g1 (laneB t) >>= fun g2 => Except.ok g2)
    cases Expr.step g1 (laneB t) <;> rfl

theorem anyNestedList_append' (p : Statement → Bool) : ∀ (xs ys : List Statement),
    Macro.anyNestedList p (xs ++ ys) = (Macro.anyNestedList p xs || Macro.anyNestedList p ys)
  | [], ys => by simp [Macro.anyNestedList]
  | x :: xs, ys => by simp [Macro.anyNestedList, anyNestedList_append' p xs ys, Bool.or_assoc]

theorem k23Br_nested : Macro.anyNested (Cursor.site []) k23Br = Bool.true := rfl

/-- Round 11. Any else arm. -/
theorem k23BrOf_nested (R : List Statement) : Macro.anyNested (Cursor.site []) (k23BrOf R) = Bool.true := rfl

theorem walkL_bx0 (ctx : Worker) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (K : Walk) :
    Nested.walkL ctx [] chk (bx0 Bool.true) [] K lib =
      Walk.leaf (chk (bx0 Bool.true)) (bx0 Bool.true) := rfl

/-- **Stage 1, the walk (any site-free `DD:57` statement).** From a start cursor on site-free
statements `xs`, a site-free statement `s` at `DD:57` and the `bx` branch, in a frame where
`xs ++ [s]` runs to `h` and `h` binds `bx` to `0`, the walk takes the branch `bx == 0` and stops
before the `DD:61` rendezvous. -/
theorem walk_start_dd61 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {fr g h : Expr.Frame} {xs : List Statement} {R : List Statement} {s : Statement}
    (hxs : Macro.anyNestedList (Cursor.site []) xs = Bool.false)
    (hs : Macro.anyNested (Cursor.site []) s = Bool.false)
    (hrun : (stmtsFx ctx (xs ++ [s]) lib).run g = .ok h)
    (hbx : h.names.lookup `bx = some (.integer 0)) :
    (Nested.walk ctx layout (Cursor.start fr (xs ++ s :: [k23BrOf R]) []) lib).run g =
      (fun _ => (h, bx0 Bool.true)) <$>
        Nested.check ctx layout (Cursor.start fr (xs ++ s :: [k23BrOf R]) []) (bx0 Bool.true) h := by
  have hpos : ∀ x ∈ xs, (!Cursor.site [] x) = Bool.true := fun x hx => by
    rw [site_false_of_anyNested' (anyNested_of_list hxs x hx)]; rfl
  have hcode : (Cursor.start fr (xs ++ s :: [k23BrOf R]) []).code = xs ++ s :: [k23BrOf R] := by
    simp only [Cursor.code, Cursor.start]
    rw [List.takeWhile_append_of_pos hpos,
      List.takeWhile_cons_of_pos (by rw [site_false_of_anyNested' hs]; rfl)]
    rfl
  unfold Nested.walk
  rw [if_pos (by
    show Macro.anyNestedList (Cursor.site []) (Cursor.start fr (xs ++ s :: [k23BrOf R]) []).code = Bool.true
    rw [hcode, anyNestedList_append']
    simp [Macro.anyNestedList, k23BrOf_nested R])]
  change (Nested.walkL ctx [] _ (xs ++ s :: [k23BrOf R]) [] _ lib).run g = _
  rw [walkL_append', walkL_plain' ctx [] _ lib xs _ _ hxs]
  rw [stmtsFx_run_append] at hrun
  cases h0 : (stmtsFx ctx xs lib).run g with
  | error e => rw [h0] at hrun; cases hrun
  | ok g0 =>
    rw [h0] at hrun
    have h1 : (stmtFx ctx s lib).run g0 = .ok h := by
      have hr : ((stmtFx ctx s lib).run g0 >>= fun f => Except.ok f) = .ok h := hrun
      cases e : (stmtFx ctx s lib).run g0 with
      | error _ => rw [e] at hr; cases hr
      | ok k => rw [e] at hr; exact hr
    show (Nested.walkS ctx [] _ s ([k23BrOf R] ++ []) (Nested.walkL ctx [] _ [k23BrOf R] [] _ lib) lib).run g0 = _
    rw [walkS_plain' ctx [] _ lib hs]
    show (stmtFx ctx s lib).run g0 >>= _ = _
    rw [h1]
    show (Nested.walkS ctx [] _ (k23BrOf R) [] (Nested.walkL ctx [] _ [] [] _ lib) lib).run h = _
    rw [show k23BrOf R = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) R from rfl,
      Nested.walkS_branch_lib (c := .binary .eq (.ident `bx) (.integer 0)) (yes := bx0 Bool.true)
        (no := R) ctx [] _ lib rfl rfl]
    have hc : Expr.eval h (.binary .eq (.ident `bx) (.integer 0)) = .ok (.boolean Bool.true) := by
      simp [Expr.eval, hbx]; rfl
    rw [hc]
    show (Nested.walkL ctx [] (Nested.check ctx layout (Cursor.start fr (xs ++ s :: [k23BrOf R]) []))
      (bx0 Bool.true) [] (Nested.walkL ctx [] (Nested.check ctx layout
        (Cursor.start fr (xs ++ s :: [k23BrOf R]) [])) [] []
          (Walk.leaf (Nested.check ctx layout (Cursor.start fr (xs ++ s :: [k23BrOf R]) []) []) []) lib)
      lib).run h = _
    rw [walkL_bx0]
    rfl

/-- A singleton group whose member is `a`'s own: the shape that `K23CasReach` and `OwnActor`
need at a waiting state. -/
def SingleOwn (a : Agent) (y : Next (Except String Cursor)) : Prop :=
  ∀ e t k, y = .emitGroup e t k → t = [] ∧ e.actor = a

/-- A block rendezvous emits a singleton group of the agent's own (`resolveRendezvous_spec`). -/
theorem single_rendezvous {q : Cursor} {s : Statement} {a : Agent} {rel : Bool} {n : Name} :
    SingleOwn a ((q.resolveRendezvous s a rel n).toOption.getD .finish) := by
  intro e t k hy
  cases hr : q.resolveRendezvous s a rel n with
  | error _ => rw [hr] at hy; cases hy
  | ok y =>
    rw [hr] at hy
    simp only [Except.toOption, Option.getD] at hy
    subst hy
    obtain ⟨x, -, -, ⟨m, hm, hy⟩ | ⟨-, hy⟩⟩ := Cursor.resolveRendezvous_spec hr
    · injection hy with h1 h2
      subst h1 h2
      refine ⟨rfl, ?_⟩
      simp only [BlocksCut.Site.nextRelease] at hm
      split at hm
      · obtain ⟨d, -, rfl⟩ := List.mem_map.1 (List.mem_of_getElem? hm)
        rfl
      · cases hm
    · injection hy with h1 h2
      subst h1 h2
      exact ⟨rfl, rfl⟩

/-- **Stage 1, the next event (any site-free `DD:57` statement).** Under the hypotheses of
`walk_start_dd61`, the next event is the `DD:61` rendezvous cut at `h`. -/
theorem next_start_dd61 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {fr h : Expr.Frame} {xs : List Statement} {R : List Statement} {s : Statement} {σ : DistState}
    (hxs : Macro.anyNestedList (Cursor.site []) xs = Bool.false)
    (hs : Macro.anyNested (Cursor.site []) s = Bool.false)
    (hrun : (stmtsFx ctx (xs ++ [s]) lib).run ((Cursor.start fr (xs ++ s :: [k23BrOf R]) []).frame σ) = .ok h)
    (hbx : h.names.lookup `bx = some (.integer 0)) :
    (Nested.program ctx layout lib).next (.ok (Cursor.start fr (xs ++ s :: [k23BrOf R]) [])) σ =
      ((Cursor.start h (bx0 Bool.true).tail []).resolveRendezvous dd61 ctx.agent Bool.false
        `barrier_signal).toOption.getD .finish := by
  show ((Nested.walk ctx layout _ lib).run _ >>= fun fr =>
    (Nested.resume _ fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  rw [walk_start_dd61 hxs hs hrun hbx]
  have hcut : (Nested.resume (Cursor.start fr (xs ++ s :: [k23BrOf R]) []) (bx0 Bool.true)).cutAfter ctx
      layout h = (Cursor.start h (bx0 Bool.true).tail []).resolveRendezvous dd61 ctx.agent Bool.false
        `barrier_signal := rfl
  simp only [Nested.check]
  rw [hcut]
  cases hR : (Cursor.start h (bx0 Bool.true).tail []).resolveRendezvous dd61 ctx.agent Bool.false
    `barrier_signal with
  | error _ => rfl
  | ok y =>
    show ((Nested.resume (Cursor.start fr (xs ++ s :: [k23BrOf R]) []) (bx0 Bool.true)).cutAfter ctx
      layout h).toOption.getD .finish = _
    rw [hcut, hR]

/-- A singleton own group is a `CASGroup` (`tail = []`) whose members have actor `a`. -/
theorem singleOwn_group {a : Agent} {y : Next (Except String Cursor)} (hy : SingleOwn a y)
    {e : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (he : y = .emitGroup e t k) : CASGroup e t ∧ ∀ x ∈ e :: t, x.actor = a := by
  obtain ⟨rfl, ha⟩ := hy e t k he
  exact ⟨Or.inl rfl, fun x hx => by rw [List.mem_singleton] at hx; rw [hx]; exact ha⟩

/-- **Stage 1 at `DD:61`: CAS shape and own actor (any site-free `DD:57` statement).** Every
waiting state that the start cursor's next event gives is a singleton group of the thread's own:
`K23CasReach` and `OwnActor` at the `DD:61` arrival. -/
theorem start_dd61_single {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {fr h : Expr.Frame} {xs : List Statement} {R : List Statement} {s : Statement} {σ : DistState}
    (hxs : Macro.anyNestedList (Cursor.site []) xs = Bool.false)
    (hs : Macro.anyNested (Cursor.site []) s = Bool.false)
    (hrun : (stmtsFx ctx (xs ++ [s]) lib).run ((Cursor.start fr (xs ++ s :: [k23BrOf R]) []).frame σ) = .ok h)
    (hbx : h.names.lookup `bx = some (.integer 0)) :
    SingleOwn ctx.agent ((Nested.program ctx layout lib).next (.ok (Cursor.start fr (xs ++ s :: [k23BrOf R]) [])) σ) := by
  rw [next_start_dd61 hxs hs hrun hbx]
  exact single_rendezvous

/-- **Stage 1 on the generated CTA 0 body, under `K23ScalarPin`.** At the CTA 0 start cursor
(the lowered facts, `DD:56`, `DD:57` = `lanes`, the `bx` branch), in a frame where the facts and
`DD:56` run to `h₀` with `tx` bound to `t`, and the two `DD:57` assignments run to `h` with `bx`
bound to `0`, the next event is the `DD:61` rendezvous cut, a singleton group of the thread's own.
Vacuous on the current front end (`lanes_step` refutes the premise).
**VACUOUS (round 6 label).** Its hypothesis `K23ScalarPin` is false on the current front end and on the stacked candidates #2928 and #2922 (`not_scalarPin`, from `lanes_step`). It waits on the `.tuple` assignment step of #2804 for `DD:57`. -/
theorem cta0_next_dd61 (hP : K23ScalarPin) {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {lib : Ops.Library}
    {t : Nat} {X R : List Statement} {fr h₀ h : Expr.Frame} {σ : DistState}
    (hX : Macro.anyNestedList (Cursor.site []) X = Bool.false)
    (h0 : (stmtsFx ctx X lib).run
      ((Cursor.start fr (X ++ lanes :: [k23BrOf R]) []).frame σ) = .ok h₀)
    (ht : h₀.names.lookup `tx = some (.integer (t : Int))) (h31 : t < 2^31)
    (hl : (stmtsFx ctx [laneA t, laneB t] lib).run h₀ = .ok h)
    (hbx : h.names.lookup `bx = some (.integer 0)) :
    (Nested.program ctx layout lib).next
        (.ok (Cursor.start fr (X ++ lanes :: [k23BrOf R]) [])) σ =
      ((Cursor.start h (bx0 Bool.true).tail []).resolveRendezvous dd61 ctx.agent Bool.false
        `barrier_signal).toOption.getD .finish ∧
    SingleOwn ctx.agent ((Nested.program ctx layout lib).next
        (.ok (Cursor.start fr (X ++ lanes :: [k23BrOf R]) [])) σ) := by
  have hrun : (stmtsFx ctx (X ++ [lanes]) lib).run
      ((Cursor.start fr (X ++ lanes :: [k23BrOf R]) []).frame σ) = .ok h := by
    rw [stmtsFx_run_append, h0]
    show ((stmtFx ctx lanes lib).run h₀ >>= fun f => Except.ok f) = _
    rw [pin_lanes hP ctx lib ht h31, hl]
    rfl
  exact ⟨next_start_dd61 (hX) lanes_plain hrun hbx,
    start_dd61_single (hX) lanes_plain hrun hbx⟩

/-- A frame that binds `bx` and `tx` to `0`, with `bx` fixed (the CTA binder). -/
def stageFrame (σ : DistState) : Expr.Frame := ⟨σ, [(`bx, .integer 0), (`tx, .integer 0)], [`bx], none⟩

open private assign from VeriTile.TileLang.DSL.Expr in
theorem stage_step (σ : DistState) : Expr.step (stageFrame σ) (laneA 0) =
    .ok ⟨σ, (`lane_id, .integer 0) :: [(`bx, .integer 0), (`tx, .integer 0)], [`bx], none⟩ := by
  have he : Expr.eval (stageFrame σ) (.integer (0 % 32)) = .ok (.integer 0) := by
    simp [Expr.eval]; rfl
  simp only [Expr.step, laneA, bind, Except.bind, he]
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  have h1 : (`lane_id == `bx) = Bool.false := by rfl
  have h2 : (`lane_id == `tx) = Bool.false := by rfl
  simp [stageFrame, List.lookup, pure, Except.pure, bind, Except.bind, h1, h2]

/-- **Non-vacuity of the stage-1 lemmas, without the premise.** Their hypotheses hold together:
with `xs = []` and the real statement `laneA 0` in place of `DD:57`, the prefix runs and keeps
`bx = 0`, so `walk_start_dd61` gives a walk that takes `bx == 0` and stops before `DD:61`. This
says nothing about `lanes`, which the premise covers. -/
theorem stage1_nonvacuous (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library) (σ : DistState) (fr : Expr.Frame) :
    ∃ h, (stmtsFx ctx ([] ++ [laneA 0]) lib).run (stageFrame σ) = .ok h ∧
      h.names.lookup `bx = some (.integer 0) ∧
      (Nested.walk ctx layout (Cursor.start fr ([] ++ laneA 0 :: [k23Br]) []) lib).run (stageFrame σ) =
        (fun _ => (h, bx0 Bool.true)) <$>
          Nested.check ctx layout (Cursor.start fr ([] ++ laneA 0 :: [k23Br]) []) (bx0 Bool.true) h := by
  have hrun : (stmtsFx ctx ([] ++ [laneA 0]) lib).run (stageFrame σ) =
      .ok ⟨σ, (`lane_id, .integer 0) :: [(`bx, .integer 0), (`tx, .integer 0)], [`bx], none⟩ := by
    show (Expr.step (stageFrame σ) (laneA 0) >>= fun f => Except.ok f) = _
    rw [stage_step σ]
    rfl
  exact ⟨_, hrun, rfl, walk_start_dd61 rfl rfl hrun rfl⟩

#axiomsClean pin_lanes
#axiomsClean scalarPin_of_tuple
#axiomsClean anyNestedList_append'
#axiomsClean k23Br_nested
#axiomsClean walkL_bx0
#axiomsClean walk_start_dd61
#axiomsClean single_rendezvous
#axiomsClean next_start_dd61
#axiomsClean singleOwn_group
#axiomsClean start_dd61_single
#axiomsClean cta0_next_dd61
#axiomsClean stage_step
#axiomsClean stage1_nonvacuous
#print axioms pin_lanes
#print axioms scalarPin_of_tuple
#print axioms anyNestedList_append'
#print axioms k23Br_nested
#print axioms walkL_bx0
#print axioms walk_start_dd61
#print axioms single_rendezvous
#print axioms next_start_dd61
#print axioms singleOwn_group
#print axioms start_dd61_single
#print axioms cta0_next_dd61
#print axioms stage_step
#print axioms stage1_nonvacuous

/-! ## The obligations at every reachable state (`UnrollScopedReach`, #2957)

`UnrollScopedReach.reach_good` shows that every reachable state of a loop-walk program
(`Unroll.program`) keeps scoped names and waits only on singleton groups of its own agent, for any
front end that the resolvers cover, including the states inside the `DD:67` loop. The generated K23
launch satisfies its hypothesis `UnrollStarts` (`genK23_unrollStarts`, the #2957 reviewer's trial),
so `K23FootReach`, `K23CasReach` and `OwnActor` hold at every reachable state, without the scalar
premise and without using that the threads are stuck. Round 10 replaces the round-4 route through
`NestedScopedReach.NestedStarts`, which needed the hypothesis `K23UnrollIsNested`; that route is
retired (round 7) and kept below, unused. -/

/-- The thread worker acts as its own agent. -/
theorem worker_agent (N E C T r bx tx : Nat) :
    (genArgs N E C T r bx tx).worker.agent = genAgent r bx tx := rfl

/-- **`UnrollStarts` for the generated K23 launch.** Every started thread runs the loop-walk
program of its own worker with the sound per-thread library, from a start with scoped names. -/
theorem genK23_unrollStarts (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : UnrollScopedReach.UnrollStarts (genK23Launch plan env σ₀ N E C A T) := by
  intro a pc hs
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  refine ⟨fun p hp => ?_, (genArgs N E C T r bx tx).worker, (genArgs N E C T r bx tx).signalRegion,
    genLib plan N E C T r bx tx, genK23_program plan env σ₀ hr hbx htx,
    worker_agent N E C T r bx tx,
    contractsSoundAt_threadLibraryAt _ plan, thread_allocsScoped _ _ _⟩
  subst hp
  exact genK23_start_scoped plan env σ₀ hr hbx htx hs

/-- **RETIRED (round 7) hypothesis.** Each K23 thread's `Unroll.program` is its `Nested.program`.
Since #2946 the generated launch runs `Unroll.program` (`genK23_program`), and `NestedStarts` of
`NestedScopedReach` still names `Nested.program`. The two programs agree on
the K23 cursors before the `DD:67` loop (`program_eq_hides`) but not at that loop, so this is not
expected to hold; it waits on an `Unroll` port of `NestedScopedReach` (the #2946 follow-up that
restates the draft simulations). Unused since round 10: `genK23_unrollStarts` replaces it. -/
def K23UnrollIsNested (plan : Ops.FillPlan) (N E C T : Nat) : Prop :=
  ∀ r bx tx, r < N → bx < N + 1 → tx < 128 →
    Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx) =
      Nested.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)

/-- **`NestedStarts` for the generated K23 launch.** Every started thread runs the nested-site
program of its own worker with the sound per-thread library, from a start with scoped names.
**RETIRED (round 7):** under the hypothesis `K23UnrollIsNested`, which #2946 makes unexpected.
Superseded in round 10 by `genK23_unrollStarts`, which needs no hypothesis. -/
theorem genK23_nestedStarts (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) (hU : K23UnrollIsNested plan N E C T) :
    NestedScopedReach.NestedStarts (genK23Launch plan env σ₀ N E C A T) := by
  intro a pc hs
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  refine ⟨fun p hp => ?_, (genArgs N E C T r bx tx).worker, (genArgs N E C T r bx tx).signalRegion,
    genLib plan N E C T r bx tx, (genK23_program plan env σ₀ hr hbx htx).trans (hU r bx tx hr hbx htx),
    worker_agent N E C T r bx tx,
    contractsSoundAt_threadLibraryAt _ plan, thread_allocsScoped _ _ _⟩
  subst hp
  exact genK23_start_scoped plan env σ₀ hr hbx htx hs

/-- **`K23FootReach` at every reachable state** (not vacuous: it does not use `genK23_start_stuck`). -/
theorem genK23_footReach_all (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : K23FootReach (genK23Launch plan env σ₀ N E C A T) :=
  UnrollScopedReach.unroll_footprints (genK23_unrollStarts plan env σ₀ N E C A T)

/-- **`K23CasReach` at every reachable state**: every group is a singleton. -/
theorem genK23_casReach_all (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : K23CasReach (genK23Launch plan env σ₀ N E C A T) :=
  fun a h t k hr => (UnrollScopedReach.unroll_groups (genK23_unrollStarts plan env σ₀ N E C A T) a h t k hr).1

/-- **`OwnActor` at every reachable state**: the member of every group is the waiting thread. -/
theorem genK23_ownActor_all (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N E C A T : Nat) : OwnActor (genK23Launch plan env σ₀ N E C A T) := by
  intro a h t k hr x hx
  obtain ⟨h1, h2, -⟩ := UnrollScopedReach.unroll_reach_good (genK23_unrollStarts plan env σ₀ N E C A T) hr
  subst h1
  rw [List.mem_singleton] at hx
  subst hx
  exact h2

/-- CANDIDATE, NO CLAIM. **The K23 wrapper's `SoundLaunch` with `footprints`, the group shape and
`OwnActor` discharged at every reachable state**, under `K23GridRank`; only `rosters` stays a
hypothesis. Unlike `k23Wrap_soundLaunch_sym`, it does not use that the threads are stuck, so it stays
true when the scalar and warp steps land. -/
theorem k23Wrap_soundLaunch_reach (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N)
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace) :
    SoundLaunch (k23WrapLaunch plan env σ₀ N E C A T) :=
  k23Wrap_soundLaunch plan env σ₀ hg (genK23_footReach_all plan env σ₀ N E C A T)
    (genK23_casReach_all plan env σ₀ N E C A T) (genK23_ownActor_all plan env σ₀ N E C A T) hros

#axiomsClean worker_agent
#axiomsClean genK23_unrollStarts
#axiomsClean genK23_nestedStarts
#axiomsClean genK23_footReach_all
#axiomsClean genK23_casReach_all
#axiomsClean genK23_ownActor_all
#axiomsClean k23Wrap_soundLaunch_reach
#print axioms worker_agent
#print axioms genK23_unrollStarts
#print axioms genK23_nestedStarts
#print axioms genK23_footReach_all
#print axioms genK23_casReach_all
#print axioms genK23_ownActor_all
#print axioms k23Wrap_soundLaunch_reach

/-! ## Round 4: the lowering of the `bx` branch and the launch-fact lookups

Generic lookup lemmas for frames after variable assignments: `Name` inequalities are closed by
`rfl` (`Name.beq` reduces in the kernel), and a list of assignments is checked by `varNot`. -/

open private assign from VeriTile.TileLang.DSL.Expr in
/-- A variable assignment keeps the binding of every other name. -/
theorem step_var_lookup {f g : Expr.Frame} {n x : Name} {v : Value}
    (h : Expr.step f (.assign (.variable n) v) = .ok g) (hx : (x == n) = Bool.false) :
    g.names.lookup x = f.names.lookup x := by
  simp only [Expr.step, bind, Except.bind] at h
  split at h
  · cases h
  unfold assign at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (first | (cases h; done) | split at h)
  all_goals (cases h)
  all_goals simp [List.lookup, hx]

open private assign from VeriTile.TileLang.DSL.Expr in
/-- A variable assignment of an int32 literal binds it. -/
theorem step_int_lookup {f g : Expr.Frame} {n : Name} {i : Nat}
    (h : Expr.step f (.assign (.variable n) (.integer i)) = .ok g) :
    g.names.lookup n = some (.integer (i : Int)) := by
  simp only [Expr.step, bind, Except.bind] at h
  split at h
  · cases h
  rename_i w hw
  have hw' : w = .integer (i : Int) := by
    simp only [Expr.eval] at hw
    split at hw <;> simp_all [pure, Except.pure]
    all_goals (cases hw <;> rfl)
  subst hw'
  unfold assign at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (first | (cases h; done) | split at h)
  all_goals (cases h)
  all_goals simp [List.lookup]

/-- `s` assigns a variable other than `x`, with a value that is not a call. -/
def varNot (x : Name) : Statement → Bool
  | .assign (.variable _) (.call ..) => Bool.false
  | .assign (.variable n) _ => x != n
  | _ => Bool.false

theorem varNot_spec {ctx : Worker} {lib : Ops.Library} {x : Name} {s : Statement} (h : varNot x s = Bool.true) :
    ∃ n v, s = .assign (.variable n) v ∧ (x == n) = Bool.false ∧
      ∀ f, (stmtFx ctx s lib).run f = Expr.step f s := by
  match s, h with
  | .assign (.variable n) v, h =>
    refine ⟨n, v, rfl, ?_, ?_⟩
    · cases v <;> simp_all [varNot]
    · intro f; cases v <;> first | rfl | simp [varNot] at h

/-- **Lookup through launch facts.** Variable assignments of names other than `x`, with values
that are not calls, keep the binding of `x`. -/
theorem stmtsFx_lookup {ctx : Worker} {lib : Ops.Library} (x : Name) :
    ∀ (ss : List Statement) (g h : Expr.Frame), ss.all (varNot x) = Bool.true →
      (stmtsFx ctx ss lib).run g = .ok h → h.names.lookup x = g.names.lookup x
  | [], g, h, _, hr => by cases hr; rfl
  | s :: ss, g, h, hs, hr => by
    simp only [List.all_cons, Bool.and_eq_true] at hs
    obtain ⟨n, v, rfl, hn, hfx⟩ := varNot_spec (ctx := ctx) (lib := lib) hs.1
    simp only [stmtsFx, Fx.seq] at hr
    rw [hfx] at hr
    cases h1 : Expr.step g (.assign (.variable n) v) with
    | error e => rw [h1] at hr; cases hr
    | ok g1 =>
      rw [h1] at hr
      rw [stmtsFx_lookup x ss g1 h hs.2 hr, step_var_lookup h1 hn]

open private lowerStmt lowerBody lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
/-- The `bx` branch has no scale query, so the query lowering keeps it. -/
theorem lower_k23Br (a : ScaleArgs) : lowerStmt a k23Br = .ok k23Br := by
  simp [k23Br, k23BrOf, bx0, bxRest, chanLoop, if65, acq, ldAcq, sync, prefix73, expert80, copy91, k23Clears,
    clearCall, dd61, dd70, stValue, st66, st68, Cursor.rendezvousCall, rd, wr, vi, vz, bin,
    lowerStmt, lowerBody, lowerPlace, lowerScaleQueries, lowerScaleQueriesValues,
    lowerScaleQueriesArgs, lowerScaleQueriesIndices, isScaleScalarQuery,
    bind, Except.bind, pure, Except.pure]

open private lowerBody lowerStmt lowerPlace from VeriTile.TileLang.Scale.ThreadLaunch in
open private checkedNat from VeriTile.TileLang.Scale.Args in
/-- **The lowered start body, exactly.** -/
theorem genK23_lowered_eq {N E C A T r bx tx : Nat} (hr : r < N) (hr32 : r < int32Limit)
    (htx : tx < 128) {ys : List Statement}
    (h : lowerBody (genArgs N E C T r bx tx) (genBody N E C A T) = .ok ys) :
    ys = factsL N E C A T r ++ tidL tx :: lanes :: [k23Br] := by
  have h32 : tx < int32Limit := by unfold int32Limit; omega
  rw [genBody_split] at h
  have hb := lower_k23Br (genArgs N E C T r bx tx)
  simp only [genArgs] at hb
  simp [facts, factoryFacts, p1Prime, SyncCut.declareThreads, MemCut.declareRanks,
    MemCut.declareDeepEP, BlocksCut.declare, List.cons_append, List.nil_append, tid, lanes,
    lowerBody, lowerStmt, lowerPlace, lowerScaleQueries, lowerScaleQueriesValues,
    isScaleScalarQuery, evalQueryNat, checkedNat, genArgs, hr, hr32, h32, htx,
    bind, Except.bind, pure, Except.pure, hb] at h
  rw [← h]; rfl

/-- **The start cursor, exactly** (round 11, #2961 P14): the frame of `toExecFrame` with the
exchange cells `wxs` bound and fixed in front (`wFrame`), on `occ0`, the lowered facts, `DD:56`,
`DD:57` and the rewritten `bx` branch `k23BrW`. Restated in round 11 from `initialCursor` of the
body. -/
theorem genK23_start_eq (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    ∃ fr, (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr ∧
      p = Cursor.start (wFrame r bx tx fr) (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW]) [] := by
  rw [genK23_start_sym plan env σ₀ hr hbx htx, Option.some.injEq] at h
  obtain ⟨fr, ys, hf, hl, rfl⟩ := generatedStart_ok (by rw [rewrite_genBody]; exact Nat.one_ne_zero) (genBody_noReturn _ _ _ _ _) h
  rw [rewrite_genBody, occStart_eq] at hl
  refine ⟨fr, hf, ?_⟩
  rw [genK23_loweredW_eq hr (Nat.lt_trans hr hN) htx hl]
  simp only [rewrite_genBody, genArgs_lin]
  rfl

/-- Round 7: the K23 start cursor meets the condition of `program_eq_hides`: its walk stops at
`DD:61` on the `bx == 0` path, and the `bx ≥ 1` path hides no site in a loop. -/
theorem start_hides (N E C A T r tx : Nat) (fr : Expr.Frame) :
    hidesL (Cursor.start fr ((factsL N E C A T r ++ [tidL tx]) ++ lanes :: [k23Br]) []).signals
      Bool.false (Cursor.start fr ((factsL N E C A T r ++ [tidL tx]) ++ lanes :: [k23Br]) []).todo =
      Bool.false := by
  show hidesL [] Bool.false ((factsL N E C A T r ++ [tidL tx]) ++ lanes :: [k23Br]) = Bool.false
  rw [hidesL_append, hidesL_plain [] _ _ (factsL_tid_plain N E C A T r tx)]
  rfl

/-- Round 11: `start_hides` on the generated start of `genK23_start_eq`. -/
theorem start_hidesW (N E C A T r tx : Nat) (fr : Expr.Frame) :
    hidesL (Cursor.start fr (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW]) []).signals
      Bool.false (Cursor.start fr (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW]) []).todo =
      Bool.false := by
  show hidesL [] Bool.false (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW]) = Bool.false
  rw [hidesL_append, hidesL_plain [] _ _ (factsL_tid_plainW N E C A T r tx)]
  rfl

/-- Round 11. The `occ0` store as a one-statement segment. -/
theorem occ0_run {ctx : Worker} {lib : Ops.Library} (r tx : Nat) (σ : DistState)
    (ns : List (Name × Expr.Scalar)) (fx : List Name) (fl : Option Expr.Floats) :
    (stmtsFx ctx [occ0] lib).run ⟨σ, wxs r 0 tx ++ ns, fx, fl⟩ = .ok ⟨occW r tx σ, wxs r 0 tx ++ ns, fx, fl⟩ := by
  show (Expr.step _ occ0 >>= fun f => Except.ok f) = _
  rw [occ0_step]
  rfl

/-- The start names of thread `tx` of CTA `0` on rank `r`. -/
def names0 (N E C T r : Nat) : List (Name × Expr.Scalar) :=
  [(`bx, .integer (Int.ofNat 0))] ++ tensors N E C T r

/-- The fixed names of every thread. -/
def fixed0 (N E C T r : Nat) : List Name := (tensors N E C T r).map Prod.fst ++ [`bx]

theorem toExecFrame_eq {args : ScaleArgs} {s : DistState} {fl : Option Expr.Floats}
    {fr : Expr.Frame} (h : args.toExecFrame s fl = .ok fr) :
    fr = ⟨s, args.binders.zip (args.cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i)) ++
      args.tensors, args.tensors.map Prod.fst ++ args.binders, fl⟩ := by
  unfold ScaleArgs.toExecFrame at h
  split at h
  · cases h
  · split at h
    · cases h
    · cases h; rfl

/-- **Stage 1 on the generated launch, under `K23ScalarPin`.** For thread `tx` of CTA `0` on rank
`r`, at its start cursor: if the launch facts and `DD:56` run (to `h₀`) and the two `DD:57`
assignments run (to `h`), the next event is the `DD:61` rendezvous cut at `h`, a singleton group
of the thread's own. The `tx` and `bx` bindings are proved here (`stmtsFx_lookup`,
`step_int_lookup`); only the success of the fact assignments stays a hypothesis. Vacuous on the
current front end (`lanes_step` refutes the premise).
**VACUOUS (round 6 label).** Its hypothesis `K23ScalarPin` is false on the current front end and on the stacked candidates #2928 and #2922 (`not_scalarPin`, from `lanes_step`). It waits on the `.tuple` assignment step of #2804 for `DD:57`. -/
theorem genK23_cta0_dd61 (hP : K23ScalarPin) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ₀ : DistState) {N E C A T r tx : Nat} (hN : N < int32Limit) (hr : r < N) (htx : tx < 128)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ : DistState) {h₀ h : Expr.Frame}
    (h0 : (stmtsFx (genArgs N E C T r 0 tx).worker (factsL N E C A T r ++ [tidL tx])
      (genLib plan N E C T r 0 tx)).run
        ⟨occW r tx σ, wxs r 0 tx ++ names0 N E C T r, (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, none⟩ = .ok h₀)
    (hl : (stmtsFx (genArgs N E C T r 0 tx).worker [laneA tx, laneB tx]
      (genLib plan N E C T r 0 tx)).run h₀ = .ok h) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok p) σ =
      ((Cursor.start h (bx0 Bool.true).tail []).resolveRendezvous dd61 (genAgent r 0 tx) Bool.false
        `barrier_signal).toOption.getD .finish ∧
    SingleOwn (genAgent r 0 tx)
      (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok p) σ) := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr (Nat.succ_pos N) htx hs
  have hfr := toExecFrame_eq hf
  subst hfr
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (start_hidesW N E C A T r tx _)).2 σ]
  rw [stmtsFx_run_append] at h0
  cases e1 : (stmtsFx (genArgs N E C T r 0 tx).worker (factsL N E C A T r)
      (genLib plan N E C T r 0 tx)).run
      ⟨occW r tx σ, wxs r 0 tx ++ names0 N E C T r, (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, none⟩ with
  | error e => rw [e1] at h0; cases h0
  | ok h1 =>
    rw [e1] at h0
    have h0' : (Expr.step h1 (tidL tx) >>= fun f => Except.ok f) = .ok h₀ := h0
    have hstep : Expr.step h1 (tidL tx) = .ok h₀ := by
      cases e : Expr.step h1 (tidL tx) with
      | error _ => rw [e] at h0'; cases h0'
      | ok k => rw [e] at h0'; exact h0'
    have ht : h₀.names.lookup `tx = some (.integer (tx : Int)) := step_int_lookup hstep
    have hb1 : h₀.names.lookup `bx = some (.integer 0) := by
      rw [step_var_lookup hstep rfl,
        stmtsFx_lookup `bx (factsL N E C A T r) _ h1 rfl e1]
      rfl
    have hb2 : h.names.lookup `bx = some (.integer 0) := by
      rw [stmtsFx_lookup `bx [laneA tx, laneB tx] h₀ h rfl hl]; exact hb1
    refine cta0_next_dd61 hP (factsL_tid_plainW N E C A T r tx) ?_ ht (by omega) hl hb2
    rw [show (occ0 :: factsL N E C A T r) ++ [tidL tx] = [occ0] ++ (factsL N E C A T r ++ [tidL tx]) from rfl,
      stmtsFx_run_append]
    show ((stmtsFx _ [occ0] _).run ⟨σ, wxs r 0 tx ++ names0 N E C T r, (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, none⟩ >>= _) = _
    rw [occ0_run]
    show (stmtsFx _ (factsL N E C A T r ++ [tidL tx]) _).run _ = _
    rw [stmtsFx_run_append, e1]; exact h0

#axiomsClean step_var_lookup
#axiomsClean step_int_lookup
#axiomsClean varNot_spec
#axiomsClean stmtsFx_lookup
#axiomsClean lower_k23Br
#axiomsClean genK23_lowered_eq
#axiomsClean genK23_start_eq
#axiomsClean genK23_cta0_dd61
#print axioms step_var_lookup
#print axioms step_int_lookup
#print axioms varNot_spec
#print axioms stmtsFx_lookup
#print axioms lower_k23Br
#print axioms genK23_lowered_eq
#print axioms genK23_start_eq
#print axioms genK23_cta0_dd61

/-! ## Round 4: the stage after `DD:61` (any cursor of the right shape, no premise) -/

/-- **A cursor at a site.** When the cursor's next statement is a site, its walk runs nothing and
its next event is the cut of that site in the cursor's own frame. This covers the `DD:61` wait
half and the `DD:70` halves. -/
theorem next_at_site {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {s : Statement} {rest : List Statement} (σ : DistState)
    (ht : p.todo = s :: rest) (hs : Cursor.site p.signals s = Bool.true)
    (hp : p.pending = none) (hterm : p.terminal = none) :
    (Nested.program ctx layout lib).next (.ok p) σ =
      ((Cursor.start (p.frame σ) rest p.signals).resolveCut s ctx.agent layout).toOption.getD .finish := by
  have hcode : p.code = [] := by simp [Cursor.code, ht, hs]
  have hrest : p.rest = s :: rest := by simp [Cursor.rest, ht, hs]
  have hcut : ∀ f, p.cutAfter ctx layout f =
      (Cursor.start f rest p.signals).resolveCut s ctx.agent layout := by
    intro f; simp only [Cursor.cutAfter, hterm, hrest]
  have hcut' : ∀ f, (Nested.resume p (s :: rest)).cutAfter ctx layout f =
      (Cursor.start f rest p.signals).resolveCut s ctx.agent layout := by
    intro f
    simp only [Cursor.cutAfter, Nested.resume, hterm, Cursor.rest, List.dropWhile_cons, hs]
    rfl
  have hw : (Nested.walk ctx layout p lib).run (p.frame σ) =
      (fun _ => (p.frame σ, s :: rest)) <$>
        (Cursor.start (p.frame σ) rest p.signals).resolveCut s ctx.agent layout := by
    unfold Nested.walk
    rw [if_neg (by rw [hcode]; simp [Macro.anyNestedList])]
    simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hcode, hp,
      Macro.anyNestedList, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond, hcut, hrest]
    show (fun x => (x, s :: rest)) <$> ((Cursor.start (p.frame σ) rest p.signals).resolveCut s
      ctx.agent layout >>= fun _ => Except.ok (p.frame σ)) = _
    cases (Cursor.start (p.frame σ) rest p.signals).resolveCut s ctx.agent layout <;> rfl
  show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
    (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  rw [hw]
  cases hR : (Cursor.start (p.frame σ) rest p.signals).resolveCut s ctx.agent layout with
  | error _ => rfl
  | ok y =>
    show ((Nested.resume p (s :: rest)).cutAfter ctx layout (p.frame σ)).toOption.getD .finish = _
    rw [hcut', hR]

/-- `DD:66`'s hoisted value. -/
def v66 : Value := rd `num_tokens_per_rank [vi `tx]
/-- `DD:67`–`DD:68`, the loop of hoisted stores. -/
def loop68 : Statement :=
  .loop [`i] `T.serial [.pos (vi `num_local_experts)]
    [stValue (rd `num_tokens_per_expert [bin .add (bin .mul (vi `tx) (vi `num_local_experts)) (vi `i)]), st68]

theorem if65_true : if65 Bool.true =
    .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [stValue v66, st66, loop68] [] := rfl

/-- **After `DD:61`: the segment to the `DD:66` store** (`tx < num_ranks`). At a cursor whose code
starts with the `DD:65` branch, if the condition holds and the hoist of the `DD:66` value runs to
`g`, the walk stops before the `DD:66` `T.st`. -/
theorem walk_if65_lt {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {rest : List Statement} {f g : Expr.Frame}
    (ht : q.todo = if65 Bool.true :: rest) (hsig : q.signals = []) (hp : q.pending = none)
    (hc : Expr.eval f (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.true))
    (hv : (stmtFx ctx (stValue v66) lib).run f = .ok g) :
    (Nested.walk ctx layout q lib).run f =
      (fun _ => (g, st66 :: loop68 :: rest)) <$>
        Nested.check ctx layout q (st66 :: loop68 :: rest) g := by
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.true := by
    rw [hsig]
    simp only [Cursor.code, ht, hsig]
    rw [List.takeWhile_cons_of_pos (by rfl)]
    simp only [Macro.anyNestedList, Bool.or_eq_true]
    exact .inl rfl
  unfold Nested.walk
  rw [if_pos hn, ht, hsig, hp]
  change (Nested.walkS ctx [] _ (if65 Bool.true) (rest ++ []) (Nested.walkL ctx [] _ rest [] _ lib) lib).run f = _
  rw [if65_true, Nested.walkS_branch_lib ctx [] _ lib rfl rfl, hc]
  simp only [List.append_nil]
  show (Nested.walkL ctx [] (Nested.check ctx layout q) [stValue v66, st66, loop68] rest
    (Nested.walkL ctx [] (Nested.check ctx layout q) rest [] (Walk.leaf (Nested.check ctx layout q []) [])
      lib) lib).run f = _
  rw [Nested.walkL, walkS_plain' ctx [] _ lib rfl]
  show (stmtFx ctx (stValue v66) lib).run f >>= _ = _
  rw [hv]
  rfl

/-- **After `DD:61`: the `DD:70` arrival** (`tx ≥ num_ranks`). If the condition fails, the walk
runs nothing and stops before `DD:70`. -/
theorem walk_if65_ge {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {more : List Statement} {f : Expr.Frame}
    (ht : q.todo = if65 Bool.true :: dd70 :: more) (hsig : q.signals = []) (hp : q.pending = none)
    (hc : Expr.eval f (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.false)) :
    (Nested.walk ctx layout q lib).run f =
      (fun _ => (f, dd70 :: more)) <$> Nested.check ctx layout q (dd70 :: more) f := by
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.true := by
    rw [hsig]
    simp only [Cursor.code, ht, hsig]
    rw [List.takeWhile_cons_of_pos (by rfl)]
    simp only [Macro.anyNestedList, Bool.or_eq_true]
    exact .inl rfl
  unfold Nested.walk
  rw [if_pos hn, ht, hsig, hp]
  change (Nested.walkS ctx [] _ (if65 Bool.true) ((dd70 :: more) ++ [])
    (Nested.walkL ctx [] _ (dd70 :: more) [] _ lib) lib).run f = _
  rw [if65_true, Nested.walkS_branch_lib ctx [] _ lib rfl rfl, hc]
  show (Nested.walkL ctx [] (Nested.check ctx layout q) (dd70 :: more) []
    (Walk.leaf (Nested.check ctx layout q []) []) lib).run f = _
  rw [Nested.walkL]
  simp only [List.append_nil]
  rfl

#axiomsClean next_at_site
#axiomsClean if65_true
#axiomsClean walk_if65_lt
#axiomsClean walk_if65_ge
#print axioms next_at_site
#print axioms if65_true
#print axioms walk_if65_lt
#print axioms walk_if65_ge

/-! ## Round 5: the launch facts, and CTA 0 from the start cursor to the `DD:65` branch

`genK23_facts_run` discharges the fact hypothesis of `genK23_cta0_dd61` under the named input
premise `K23Sizes`. `genK23_cta0_chain` joins the start cursor, the `DD:61` arrival and return,
and the `DD:65` branch into one chain; `q65_walk_lt` and `q65_walk_ge` then run `walk_if65_lt`
and `walk_if65_ge` on that cursor, and `q65_next_ge` gives the `DD:70` arrival for `tx ≥ N`. The chain is under `K23ScalarPin`, which the current front end
refutes (`lanes_step`), so it is vacuous until the `DD:57` step (#2922) lands. -/

theorem ok_bind' {ε α β : Type} (a : α) (k : α → Except ε β) : (Except.ok a >>= k) = k a := rfl

theorem eval_int {f : Expr.Frame} {n : Nat} (hn : n < 2^31) :
    Expr.eval f (.integer n) = .ok (.integer (n : Int)) := by
  have hn' : n < 2147483648 := by omega
  simp [Expr.eval]
  rw [if_pos hn']
  rfl

theorem eval_ident {f : Expr.Frame} {n : Name} {v : Expr.Scalar} (h : f.names.lookup n = some v) :
    Expr.eval f (.ident n) = .ok v := by
  simp [Expr.eval, h]; rfl

open private assign from VeriTile.TileLang.DSL.Expr in
theorem assign_int {f : Expr.Frame} {x : Name} {i : Int} (hm : decide (x ∈ f.fixed) = Bool.false)
    (hl : f.names.lookup x = none) :
    assign f (.variable x) (.integer i) = .ok {f with names := (x, .integer i) :: f.names} := by
  have hm' : x ∉ f.fixed := of_decide_eq_false hm
  unfold assign; simp [hm', hl, pure, Except.pure]; rfl

open private assign from VeriTile.TileLang.DSL.Expr in
theorem assign_bool {f : Expr.Frame} {x : Name} {b : Bool} (hm : decide (x ∈ f.fixed) = Bool.false)
    (hl : f.names.lookup x = none) :
    assign f (.variable x) (.boolean b) = .ok {f with names := (x, .boolean b) :: f.names} := by
  have hm' : x ∉ f.fixed := of_decide_eq_false hm
  unfold assign; simp [hm', hl, pure, Except.pure]; rfl

/-- An int32 literal assigned to a fresh variable. -/
theorem step_lit {f : Expr.Frame} {x : Name} {n : Nat} (hn : n < 2^31) (hm : decide (x ∈ f.fixed) = Bool.false)
    (hl : f.names.lookup x = none) :
    Expr.step f (.assign (.variable x) (.integer n)) =
      .ok {f with names := (x, .integer (n : Int)) :: f.names} := by
  simp only [Expr.step, eval_int hn, ok_bind']
  exact assign_int hm hl

theorem step_bool {f : Expr.Frame} {x : Name} {b : Bool} (hm : decide (x ∈ f.fixed) = Bool.false)
    (hl : f.names.lookup x = none) :
    Expr.step f (.assign (.variable x) (.boolean b)) =
      .ok {f with names := (x, .boolean b) :: f.names} := by
  have he : Expr.eval f (.boolean b) = .ok (.boolean b) := by
    simp [Expr.eval]; rfl
  simp only [Expr.step, he, ok_bind']
  exact assign_bool hm hl

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
theorem binary_floorDiv {fl : Option Expr.Floats} {i j : Nat} (hj : 0 < j) (hi : i < 2^31) :
    binary fl .floorDiv (.integer (i : Int)) (.integer (j : Int)) =
      .ok (.integer ((i / j : Nat) : Int)) := by
  have hq : ((i : Int) / (j : Int)) = ((i / j : Nat) : Int) := by
    exact (Int.natCast_div i j).symm
  have hle : i / j ≤ i := Nat.div_le_self i j
  have hj' : ((j : Int) == 0) = Bool.false := by simp; omega
  generalize hq' : i / j = q at hq hle
  have b1 : (-2147483648 : Int) ≤ (q : Int) := by omega
  have b2 : (q : Int) < 2147483648 := by omega
  have hbq : (Binary.floorDiv == Binary.floorDiv) = Bool.true := rfl
  simp [binary, intOf, signed, int32, hj, hj', hq, hbq, b1, b2, pure, Except.pure, bind, Except.bind]

/-- `x = a // b` for two int32 names. -/
theorem step_div_ii {f : Expr.Frame} {x a b : Name} {i j : Nat}
    (ha : f.names.lookup a = some (.integer (i : Int))) (hb : f.names.lookup b = some (.integer (j : Int)))
    (hj : 0 < j) (hi : i < 2^31) (hm : decide (x ∈ f.fixed) = Bool.false) (hl : f.names.lookup x = none) :
    Expr.step f (.assign (.variable x) (.binary .floorDiv (.ident a) (.ident b))) =
      .ok {f with names := (x, .integer ((i / j : Nat) : Int)) :: f.names} := by
  have he : Expr.eval f (.binary .floorDiv (.ident a) (.ident b)) = .ok (.integer ((i / j : Nat) : Int)) := by
    rw [Expr.eval, eval_ident ha, eval_ident hb]
    · exact binary_floorDiv (fl := f.floats) hj hi
    all_goals (intro h; cases h)
  simp only [Expr.step, he, ok_bind']
  exact assign_int hm hl

/-- `x = a // j` for an int32 name and a literal. -/
theorem step_div_il {f : Expr.Frame} {x a : Name} {i j : Nat}
    (ha : f.names.lookup a = some (.integer (i : Int))) (hj : 0 < j) (hj' : j < 2^31) (hi : i < 2^31)
    (hm : decide (x ∈ f.fixed) = Bool.false) (hl : f.names.lookup x = none) :
    Expr.step f (.assign (.variable x) (.binary .floorDiv (.ident a) (.integer j))) =
      .ok {f with names := (x, .integer ((i / j : Nat) : Int)) :: f.names} := by
  have he : Expr.eval f (.binary .floorDiv (.ident a) (.integer j)) = .ok (.integer ((i / j : Nat) : Int)) := by
    rw [Expr.eval, eval_ident ha, eval_int hj']
    · exact binary_floorDiv (fl := f.floats) hj hi
    all_goals (intro h; cases h)
  simp only [Expr.step, he, ok_bind']
  exact assign_int hm hl

/-- A run of plain variable assignments is the fold of `Expr.step`. -/
theorem stmtsFx_foldlM {ctx : Worker} {lib : Ops.Library} (x : Name) :
    ∀ (ss : List Statement) (g : Expr.Frame), ss.all (varNot x) = Bool.true →
      (stmtsFx ctx ss lib).run g = ss.foldlM Expr.step g
  | [], g, _ => rfl
  | s :: ss, g, hs => by
    simp only [List.all_cons, Bool.and_eq_true] at hs
    obtain ⟨n, v, rfl, -, hfx⟩ := varNot_spec (ctx := ctx) (lib := lib) hs.1
    simp only [stmtsFx, Fx.seq, List.foldlM_cons]
    rw [hfx]
    cases Expr.step g (.assign (.variable n) v) with
    | error e => rfl
    | ok g1 => exact stmtsFx_foldlM x ss g1 hs.2

/-- **Named input premise (launch sizes).** UNSIGNED, CANDIDATE. The host launches K23 with at
least one rank, and the launch facts are int32: `num_experts`, `num_channels`,
`expert_alignment`, `num_tokens` and the rendezvous count `128 · num_ranks` are below `2^31`.
With it every launch-fact assignment of the generated body succeeds (`genK23_facts_run`); in
particular `num_experts // num_ranks` divides by a positive int32. -/
def K23Sizes (N E C A T : Nat) : Prop :=
  0 < N ∧ 128 * N < 2^31 ∧ E < 2^31 ∧ C < 2^31 ∧ A < 2^31 ∧ T < 2^31

/-- The frame after the launch facts, `DD:56` and the two `DD:57` assignments. Round 11
(#2961 P14): the segment from the generated start runs the site-0 counter store `occ0` first, so
the memory is `occW r tx σ` for the state `σ` at the start of the segment, and the exchange cells
`wxs r 0 tx` are bound and fixed in front of the start names. -/
def factFrame (N E C A T r tx : Nat) (σ : DistState) (fl : Option Expr.Floats) : Expr.Frame :=
  ⟨occW r tx σ, [(`warp_id, .integer ((tx / 32 : Nat) : Int)), (`lane_id, .integer ((tx % 32 : Nat) : Int)),
    (`tx, .integer (tx : Int)),
    (BlocksCut.countName `barrier_signal, .integer ((128 * N : Nat) : Int)),
    (BlocksCut.keyName `barrier_signal, .integer ((0 : Nat) : Int)),
    (MemCut.deepEPName, .boolean Bool.true), (MemCut.ranksName, .integer (N : Int)),
    (SyncCut.threadsName, .integer ((128 : Nat) : Int)), (`rank, .integer (r : Int)),
    (`num_tokens, .integer (T : Int)), (`num_warps, .integer ((128 / 32 : Nat) : Int)),
    (`num_local_experts, .integer ((E / N : Nat) : Int)), (`threads, .integer ((128 : Nat) : Int)),
    (`expert_alignment, .integer (A : Int)), (`num_channels, .integer (C : Int)),
    (`num_experts, .integer (E : Int)), (`num_ranks, .integer (N : Int))] ++ wxs r 0 tx ++ names0 N E C T r,
    (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, fl⟩

/-- CANDIDATE. **The launch facts run** (round 11: from the frame after `occ0`). Under `K23Sizes`,
for thread `tx < 128` of CTA `0` on rank `r < N`, the lowered launch facts, `DD:56` and the two
`DD:57` assignments run from the start names after the counter store to `factFrame` (the frame
is explicit, so later stages read it by `rfl`). -/
theorem genK23_facts_run_occ {ctx : Worker} {lib : Ops.Library} {N E C A T r tx : Nat}
    (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (σ : DistState) (fl : Option Expr.Floats) :
    (stmtsFx ctx ((factsL N E C A T r ++ [tidL tx]) ++ [laneA tx, laneB tx]) lib).run
      ⟨occW r tx σ, wxs r 0 tx ++ names0 N E C T r, (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, fl⟩ =
        .ok (factFrame N E C A T r tx σ fl) := by
  obtain ⟨hN0, h128, hE, hC, hA, hT⟩ := hS
  rw [stmtsFx_foldlM `«#k23none» _ _ rfl]
  simp only [factsL, factoryFacts, SyncCut.declareThreads, MemCut.declareRanks, MemCut.declareDeepEP,
    BlocksCut.declare, tidL, laneA, laneB, List.cons_append, List.nil_append, List.foldlM_cons]
  repeat (first
    | (rw [step_lit]; simp only [ok_bind'])
    | (rw [step_bool]; simp only [ok_bind'])
    | (rw [step_div_ii (i := E) (j := N)]; simp only [ok_bind'])
    | (rw [step_div_il (i := 128) (j := 32)]; simp only [ok_bind']))
  all_goals (try first | rfl | decide | omega)

/-- CANDIDATE. **The start segment runs** (restated in round 11, #2961 P14): from the generated
start names, `occ0`, the lowered launch facts, `DD:56` and the two `DD:57` assignments run to
`factFrame`. -/
theorem genK23_facts_run {ctx : Worker} {lib : Ops.Library} {N E C A T r tx : Nat}
    (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (σ : DistState) (fl : Option Expr.Floats) :
    (stmtsFx ctx (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ [laneA tx, laneB tx]) lib).run
      ⟨σ, wxs r 0 tx ++ names0 N E C T r, (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, fl⟩ =
        .ok (factFrame N E C A T r tx σ fl) := by
  rw [show ((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ [laneA tx, laneB tx] =
      [occ0] ++ ((factsL N E C A T r ++ [tidL tx]) ++ [laneA tx, laneB tx]) from rfl,
    stmtsFx_run_append, occ0_run, ok_bind']
  exact genK23_facts_run_occ hS hr htx σ fl

/-- The `DD:61`/`DD:70` site check on the names of CTA 0 after the facts. -/
theorem k23_countOf {names : List (Name × Expr.Scalar)} {N : Nat} (h0 : 0 < N)
    (hc : names.lookup (BlocksCut.countName `barrier_signal) = some (.integer ((128 * N : Nat) : Int))) :
    BlocksCut.countOf names `barrier_signal = .ok (128 * N) := by
  have hp : 0 < 128 * N := by omega
  simp [BlocksCut.countOf, BlocksCut.natOf, hc, bind, Except.bind, pure, Except.pure]
  rw [if_pos h0]
  all_goals congr 1

theorem k23_site {q : Cursor} {N r tx k : Nat} (hr : r < N)
    (hv : q.names.lookup `barrier_signal = some (.region (view r "barrier_signal" [N])))
    (hkey : BlocksCut.natOf q.names (BlocksCut.keyName `barrier_signal) "key" = .ok 0)
    (hc : BlocksCut.countOf q.names `barrier_signal = .ok (128 * N))
    (hk : BlocksCut.phaseOf q.names `barrier_signal = .ok k) :
    q.rendezvousSite (genAgent r 0 tx) `barrier_signal =
      .ok ⟨view r "barrier_signal" [N], N, 1, 0, 128 * N, k, if tx < N then [tx] else []⟩ :=
  Cursor.rendezvousSite_eq hv rfl rfl rfl rfl hr hkey hc hk rfl

open private binary intOf from VeriTile.TileLang.DSL.Expr in
theorem binary_lt {fl : Option Expr.Floats} {i j : Nat} :
    binary fl .lt (.integer (i : Int)) (.integer (j : Int)) = .ok (.boolean (decide (i < j))) := by
  simp [binary, intOf, pure, Except.pure]

/-- The cursor after the `DD:61` arrival. -/
def q61 (H : Expr.Frame) : Cursor :=
  ((Cursor.start H (bx0 Bool.true).tail []).rendezvousNext dd61 `barrier_signal 0).withWords `barrier_signal 0

/-- Round 7: the cursor after the `DD:61` arrival is at a site. -/
theorem q61_hides (H : Expr.Frame) : hidesL (q61 H).signals Bool.false (q61 H).todo = Bool.false := rfl

/-- The cursor after the `DD:61` return, at the `DD:65` branch. -/
def q65 (H : Expr.Frame) (σ : DistState) : Cursor :=
  ((Cursor.start ((q61 H).frame σ) (bx0 Bool.true).tail []).rendezvousNext dd61 `barrier_signal 1).withWords
    `barrier_signal 0

/-- CANDIDATE. **CTA 0 from the start cursor to the `DD:65` branch, as one chain**, under
`K23ScalarPin` (vacuous on the current front end: `lanes_step`) and the named input premise
`K23Sizes`. The first event is the `DD:61` arrival `half false 0 (128 N) 0`; the next event of its
continuation is the `DD:61` return `half false 0 (128 N) 1`; its continuation has the `DD:65`
branch at the head, no signals and no pending write, and evaluates `tx < num_ranks` to the
comparison of the thread index with `N`. So `walk_if65_lt` and `walk_if65_ge` apply to it.
**VACUOUS (round 6 label).** Its hypothesis `K23ScalarPin` is false on the current front end and on the stacked candidates #2928 and #2922 (`not_scalarPin`, from `lanes_step`). It waits on the `.tuple` assignment step of #2804 for `DD:57`. -/
theorem genK23_cta0_chain (hP : K23ScalarPin) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ₀ : DistState) {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok p) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩ []
        (fun _ => .ok (q61 (factFrame N E C A T r tx σ none))) ∧
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q61 (factFrame N E C A T r tx σ none))) σ' =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩ []
        (fun _ => .ok (q65 (factFrame N E C A T r tx σ none) σ')) ∧
    (q65 (factFrame N E C A T r tx σ none) σ').todo = if65 Bool.true :: (bx0 Bool.true).tail.tail ∧
    (q65 (factFrame N E C A T r tx σ none) σ').signals = [] ∧
    (q65 (factFrame N E C A T r tx σ none) σ').pending = none ∧
    Expr.eval ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'')
      (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean (decide (tx < N))) := by
  have hS' := hS
  obtain ⟨hN0, h128, -, -, -, -⟩ := hS'
  have hN : N < int32Limit := by unfold int32Limit; omega
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr (Nat.succ_pos N) htx hs
  have hfr := toExecFrame_eq hf
  subst hfr
  have hrun := genK23_facts_run_occ (ctx := (genArgs N E C T r 0 tx).worker)
    (lib := genLib plan N E C T r 0 tx) hS hr htx σ none
  rw [stmtsFx_run_append] at hrun
  cases e0 : (stmtsFx (genArgs N E C T r 0 tx).worker (factsL N E C A T r ++ [tidL tx])
      (genLib plan N E C T r 0 tx)).run
      ⟨occW r tx σ, wxs r 0 tx ++ names0 N E C T r, (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r, none⟩ with
  | error e => rw [e0] at hrun; cases hrun
  | ok h₀ =>
    rw [e0] at hrun
    have hd := genK23_cta0_dd61 hP plan env σ₀ hN hr htx hs σ (h₀ := h₀) e0 hrun
    have hdd : dd61 = Cursor.rendezvousCall Bool.false `barrier_signal := rfl
    refine ⟨?_, ?_, rfl, rfl, rfl, ?_⟩
    · rw [hd.1, Cursor.resolveRendezvous_eq (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl) (show 0 < 128 * N by omega) rfl]
      rfl
    · rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
        (program_eq_hides _ _ _ (q61_hides (factFrame N E C A T r tx σ none))).2 σ',
        next_at_site σ' (rfl : (q61 (factFrame N E C A T r tx σ none)).todo = dd61 :: (bx0 Bool.true).tail)
          (Cursor.site_rendezvousCall [] Bool.false `barrier_signal) rfl rfl, worker_agent, hdd, Cursor.resolveCut_call,
        Cursor.resolveRendezvous_eq (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl) (show 0 < 128 * N by omega) rfl]
      rfl
    · rw [Expr.eval, eval_ident rfl, eval_ident rfl]
      · exact binary_lt (fl := none)
      all_goals (intro h; cases h)


/-- The `DD:65` condition at the cursor after `DD:61`. -/
theorem q65_eval {N E C A T r tx : Nat} (σ σ' σ'' : DistState) :
    Expr.eval ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'')
      (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean (decide (tx < N))) := by
  rw [Expr.eval, eval_ident rfl, eval_ident rfl]
  · exact binary_lt (fl := none)
  all_goals (intro h; cases h)

/-- CANDIDATE. **`DD:65`, `tx ≥ num_ranks`, on the chain**: the walk of the cursor after `DD:61`
runs nothing and stops before the `DD:70` arrival. -/
theorem q65_walk_ge {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {N E C A T r tx : Nat} (hge : N ≤ tx) (σ σ' σ'' : DistState) :
    (Nested.walk ctx layout (q65 (factFrame N E C A T r tx σ none) σ') lib).run
        ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') =
      (fun _ => ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'', dd70 :: (bx0 Bool.true).tail.tail.tail)) <$>
        Nested.check ctx layout (q65 (factFrame N E C A T r tx σ none) σ') (dd70 :: (bx0 Bool.true).tail.tail.tail)
          ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') :=
  walk_if65_ge rfl rfl rfl (by rw [q65_eval]; simp; omega)

/-- CANDIDATE. **`DD:65`, `tx < num_ranks`, on the chain**: if the hoisted `DD:66` value is read
(to `g`), the walk of the cursor after `DD:61` stops before the `DD:66` store. -/
theorem q65_walk_lt {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {N E C A T r tx : Nat} (hlt : tx < N) (σ σ' σ'' : DistState) {g : Expr.Frame}
    (hv : (stmtFx ctx (stValue v66) lib).run ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') = .ok g) :
    (Nested.walk ctx layout (q65 (factFrame N E C A T r tx σ none) σ') lib).run
        ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') =
      (fun _ => (g, st66 :: loop68 :: (bx0 Bool.true).tail.tail)) <$>
        Nested.check ctx layout (q65 (factFrame N E C A T r tx σ none) σ') (st66 :: loop68 :: (bx0 Bool.true).tail.tail) g :=
  walk_if65_lt rfl rfl rfl (by rw [q65_eval]; simp; omega) hv

/-- CANDIDATE. **`DD:65`, `tx ≥ num_ranks`: the next event is the `DD:70` arrival.** On the
cursor after `DD:61`, for a thread with `tx ≥ N` (no peer word to release), the next event of
the nested program is the `T.barrier_blocks` arrival `half true 0 (128 N) 2`, a singleton group of
the thread's own. With `genK23_cta0_chain` this runs CTA 0 from its start cursor to `DD:70`. -/
theorem q65_next_ge {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {N E C A T r tx : Nat} (ha : ctx.agent = genAgent r 0 tx) (hr : r < N)
    (hN0 : 0 < N) (hge : N ≤ tx) (σ σ' σ'' : DistState) :
    (Nested.program ctx layout lib).next (.ok (q65 (factFrame N E C A T r tx σ none) σ')) σ'' =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩ []
        (fun _ => .ok (((Cursor.start ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'')
          (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 2).withWords
            `barrier_signal 0)) := by
  have hlt : ¬ tx < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  have hrest : (Nested.resume (q65 (factFrame N E C A T r tx σ none) σ')
      (dd70 :: (bx0 Bool.true).tail.tail.tail)).rest = dd70 :: (bx0 Bool.true).tail.tail.tail := by
    simp only [Cursor.rest, Nested.resume, List.dropWhile_cons]
    rw [show Cursor.site (q65 (factFrame N E C A T r tx σ none) σ').signals dd70 = Bool.true from
      Cursor.site_rendezvousCall _ Bool.true `barrier_signal]
    rfl
  have hcut : (Nested.resume (q65 (factFrame N E C A T r tx σ none) σ')
      (dd70 :: (bx0 Bool.true).tail.tail.tail)).cutAfter ctx layout
        ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') =
      .ok (.emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩ []
        (fun _ => .ok (((Cursor.start ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'')
          (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 2).withWords
            `barrier_signal 0))) := by
    simp only [Cursor.cutAfter, hrest]
    show (Cursor.start ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'')
      (bx0 Bool.true).tail.tail.tail []).resolveCut dd70 ctx.agent layout = _
    rw [ha, hdd, Cursor.resolveCut_call,
      Cursor.resolveRendezvous_eq (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl)
        (show 0 < 128 * N by omega)
        (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, hlt])]
    rfl
  show ((Nested.walk ctx layout (q65 (factFrame N E C A T r tx σ none) σ') lib).run
      ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') >>= fun fr =>
        (Nested.resume (q65 (factFrame N E C A T r tx σ none) σ') fr.2).cutAfter ctx layout fr.1).toOption.getD
      .finish = _
  rw [q65_walk_ge hge σ σ' σ'']
  simp only [Nested.check, hcut, Functor.map, Except.map, bind, Except.bind]
  all_goals rfl
/-- CANDIDATE. **The K23 wrapper's `SoundLaunch` under `K23GridRank` alone.** `footprints`, the
group shape and `OwnActor` come from `k23Wrap_soundLaunch_reach` (every reachable state, not
vacuous). `rosters` comes from `genK23_rosters`, which holds because every run of the generated
launch is empty on the current front end (`lanes_step`, `genK23_run_nil`): that field is vacuous
until the `DD:57` step (#2922) lands. A non-vacuous `rosters` needs a named roster premise on
`env.roster` (as `K24Roster` is for K24), because `RosterDiscipline` asks every write of the
`DD:61`/`DD:70` rendezvous counter and of the block phase object for an environment roster.
**RETIRED (round 7):** it now takes the refuted `LanesRefused` as hypothesis `hL`. **VACUOUS in its `rosters` field (round 6 label):** that field is `genK23_rosters`, which holds only
because every run is empty (`genK23_run_nil`, from `lanes_step`; also with #2928 and #2922
stacked). It waits on the `.tuple` assignment step of #2804 for `DD:57`, and then on a
non-vacuous `rosters` under the candidate premise `K23Roster` (round 6). The other fields are
not vacuous. -/
theorem k23Wrap_soundLaunch_grid (hL : LanesRefused) (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hg : K23GridRank env N) :
    SoundLaunch (k23WrapLaunch plan env σ₀ N E C A T) :=
  k23Wrap_soundLaunch_reach plan env σ₀ hg (genK23_rosters hL plan env σ₀)

#axiomsClean genK23_lowered_big
#axiomsClean toExecFrame_eq
#axiomsClean ok_bind'
#axiomsClean eval_int
#axiomsClean eval_ident
#axiomsClean assign_int
#axiomsClean assign_bool
#axiomsClean step_lit
#axiomsClean step_bool
#axiomsClean binary_floorDiv
#axiomsClean step_div_ii
#axiomsClean step_div_il
#axiomsClean stmtsFx_foldlM
#axiomsClean genK23_facts_run
#axiomsClean k23_countOf
#axiomsClean k23_site
#axiomsClean binary_lt
#axiomsClean genK23_cta0_chain
#axiomsClean q65_eval
#axiomsClean q65_walk_ge
#axiomsClean q65_walk_lt
#axiomsClean k23Wrap_soundLaunch_grid
#axiomsClean q65_next_ge
#print axioms genK23_lowered_big
#print axioms toExecFrame_eq
#print axioms ok_bind'
#print axioms eval_int
#print axioms eval_ident
#print axioms assign_int
#print axioms assign_bool
#print axioms step_lit
#print axioms step_bool
#print axioms binary_floorDiv
#print axioms step_div_ii
#print axioms step_div_il
#print axioms stmtsFx_foldlM
#print axioms genK23_facts_run
#print axioms k23_countOf
#print axioms k23_site
#print axioms binary_lt
#print axioms genK23_cta0_chain
#print axioms q65_eval
#print axioms q65_walk_ge
#print axioms q65_walk_lt
#print axioms k23Wrap_soundLaunch_grid
#print axioms q65_next_ge


/-! ## Round 6: the stacked scalar step, `tx < N` to the `DD:66` store, and `K23Roster`

Stacked candidates (owner list 83 item 4c): #2928 (`52c750a3b`, `T.ceildiv`/`T.truncdiv`) and
#2922 (`adac39d34`, constant allocation extents). Neither adds a `.tuple` step, so `DD:57` is
still refused (`lanes_step`) and `K23ScalarPin` is false (`not_scalarPin`): every result under it
stays vacuous. The next refusal on the generated launch is that `.tuple` assignment. -/

/-- **RETIRED (round 7)**: under the refuted `LanesRefused`; `k23ScalarPin` proves the premise.
**Round 6: `K23ScalarPin` is refuted on the stacked front end.** Its part (1) fails in a
frame where `tx` is `0`: `DD:57` has no `.tuple` step (`lanes_step`), while the two assignments
`laneA 0` and `laneB 0` succeed there. -/
theorem not_scalarPin (hL : LanesRefused) : ¬ K23ScalarPin := by
  intro hP
  have h := hP.1 ⟨.single default, [(`tx, .integer 0)], [], none⟩ 0 rfl (by decide)
  simp only [laneA, laneB] at h
  rw [lanes_step hL, step_lit (by decide) rfl rfl, ok_bind', step_lit (by decide) rfl rfl] at h
  cases h

/-- The arguments of the hoisted `DD:66` store. -/
def st66Args : List Argument := [.pos (rd `per_rank_buffer [vi `rank, vi `tx]),
  .pos (vi MemCut.valueName), .keyword `dst_pe (vi `tx)]

theorem st66_eq : st66 = .invoke `T.st st66Args := rfl

/-- The cursor that the `DD:66` cut resolves on: frame `g`, after the store the `DD:67` loop. -/
def q66 (q : Cursor) (g : Expr.Frame) : Cursor :=
  Cursor.start g (loop68 :: (bx0 Bool.true).tail.tail) q.signals

/-- CANDIDATE. **`DD:65`, `tx < num_ranks`: the next event is the `DD:66` store cut.** On the
cursor after `DD:61`, for a thread with `tx < N`, if the hoisted `DD:66` read runs (to `g`, the
hypothesis `hv`), the next event of the nested program is the `T.st` cut `resolveSt` on
`per_rank_buffer[rank, tx]`, resolved at `g`; a refused cut finishes the thread. -/
theorem q65_next_lt {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {N E C A T r tx : Nat} (ha : ctx.agent = genAgent r 0 tx) (hlt : tx < N)
    (σ σ' σ'' : DistState) {g : Expr.Frame}
    (hv : (stmtFx ctx (stValue v66) lib).run ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') = .ok g) :
    (Nested.program ctx layout lib).next (.ok (q65 (factFrame N E C A T r tx σ none) σ')) σ'' =
      ((q66 (q65 (factFrame N E C A T r tx σ none) σ') g).resolveSt (genAgent r 0 tx)
        st66Args).toOption.getD .finish := by
  have hrest : (Nested.resume (q65 (factFrame N E C A T r tx σ none) σ')
      (st66 :: loop68 :: (bx0 Bool.true).tail.tail)).rest = st66 :: loop68 :: (bx0 Bool.true).tail.tail := by
    simp only [Cursor.rest, Nested.resume, List.dropWhile_cons]
    rfl
  have hcut : (Nested.resume (q65 (factFrame N E C A T r tx σ none) σ')
      (st66 :: loop68 :: (bx0 Bool.true).tail.tail)).cutAfter ctx layout g =
      (q66 (q65 (factFrame N E C A T r tx σ none) σ') g).resolveSt (genAgent r 0 tx) st66Args := by
    simp only [Cursor.cutAfter, hrest]
    show (Cursor.start g (loop68 :: (bx0 Bool.true).tail.tail) _).resolveCut st66 ctx.agent layout = _
    rw [ha, st66_eq, Cursor.resolveCut_st]
    rfl
  show ((Nested.walk ctx layout (q65 (factFrame N E C A T r tx σ none) σ') lib).run
      ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') >>= fun fr =>
        (Nested.resume (q65 (factFrame N E C A T r tx σ none) σ') fr.2).cutAfter ctx layout fr.1).toOption.getD
      .finish = _
  rw [q65_walk_lt hlt σ σ' σ'' hv]
  simp only [Nested.check, hcut]
  rcases hres : (q66 (q65 (factFrame N E C A T r tx σ none) σ') g).resolveSt (genAgent r 0 tx) st66Args
    with e | n
  · rfl
  · simp only [Functor.map, Except.map, bind, Except.bind]
    rw [hcut, hres]

/-- CANDIDATE. **`tx < N`: if the `DD:66` cut resolves, the next event is one store by the
thread**, of some cell moved to some peer, continuing on `q66`, the cursor before the `DD:67` loop
(`resolveSt_spec`). The success of the cut (`hc`) and the hoisted read (`hv`) stay hypotheses:
both are evaluations at the abstract frame `g`. -/
theorem q65_next_lt_store {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {N E C A T r tx : Nat} (ha : ctx.agent = genAgent r 0 tx) (hlt : tx < N)
    (σ σ' σ'' : DistState) {g : Expr.Frame} {n : Next (Except String Cursor)}
    (hv : (stmtFx ctx (stValue v66) lib).run ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') = .ok g)
    (hc : (q66 (q65 (factFrame N E C A T r tx σ none) σ') g).resolveSt (genAgent r 0 tx) st66Args = .ok n) :
    (Nested.program ctx layout lib).next (.ok (q65 (factFrame N E C A T r tx σ none) σ')) σ'' = n ∧
      ∃ p m cell, n = .emitGroup ⟨genAgent r 0 tx, .access .store p m, .store cell⟩ []
        (fun _ => .ok (q66 (q65 (factFrame N E C A T r tx σ none) σ') g)) := by
  refine ⟨by rw [q65_next_lt ha hlt σ σ' σ'' hv, hc]; rfl, ?_⟩
  obtain ⟨-, -, -, p, m, cell, -, -, -, hn⟩ := Cursor.resolveSt_spec hc
  exact ⟨p, m, cell, hn⟩

/-- **Named candidate premise `K23Roster`** (`env.roster`, UNSIGNED, CANDIDATE; for the sign
package; mirrors `K24Roster` together with `K24CounterInit`). (1) The rendezvous counter of
`DD:61`/`DD:70` (`BlocksCut.counter 0`, the key of `barrier_signal`) has as roster a duplicate-free
list of the `128 N` CTA 0 threads and starts at `0`. (2) The block phase object of each CTA
`bx ≤ N` of each rank `r < N` has as roster a duplicate-free list of its 128 threads and starts
at `0`. -/
def K23Roster {P : Type} (N : Nat) (l : Launch P) : Prop :=
  (∃ L, l.roster (BlocksCut.counter 0) = some L ∧ L.Nodup ∧ L.length = 128 * N ∧
    l.initialCount (BlocksCut.counter 0) = 0 ∧ ∀ r tx, r < N → tx < 128 → genAgent r 0 tx ∈ L) ∧
  ∀ r bx, r < N → bx < N + 1 → ∃ L, l.roster (SyncCut.phaseObject ⟨r, [bx]⟩ 128) = some L ∧
    L.Nodup ∧ L.length = 128 ∧ l.initialCount (SyncCut.phaseObject ⟨r, [bx]⟩ 128) = 0 ∧
    ∀ tx, tx < 128 → genAgent r bx tx ∈ L

/-- The rendezvous events that `genK23_cta0_chain` and `q65_next_ge` give a CTA 0 thread: the
`DD:61` arrival and return, then the `DD:70` arrival (for `tx < N`, the `DD:66` store comes
between the return and the arrival; it is not a counter event). -/
def k23Prefix (N r tx : Nat) : Trace :=
  [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
   (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
   (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2)]

/-- CANDIDATE, NOT VACUOUS. **Under `K23Roster`, the thread's own rendezvous prefix keeps the
roster discipline**: each arrival is by a roster member with `+1`, the `DD:70` arrival follows
the `DD:61` return at threshold `1 · 128 N`, and the return waits for exactly that. This is a
per-thread statement on the events proved above; the `rosters` field itself also needs the whole
interleaved trace of a run, which the current front end does not reach (`genK23_rosters` stays
vacuous). -/
theorem k23Prefix_disc {P : Type} {l : Launch P} {N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Prefix N r tx) := by
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, -⟩ := hro
  have a0 := m0 r tx hr htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp [k23Prefix] at hi
  interval_cases i
  all_goals
    simp [k23Prefix, BlocksCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, Counter.IsBarrier]

#axiomsClean not_scalarPin
#axiomsClean st66_eq
#axiomsClean q65_next_lt
#axiomsClean q65_next_lt_store
#axiomsClean k23Prefix_disc
#print axioms not_scalarPin
#print axioms st66_eq
#print axioms q65_next_lt
#print axioms q65_next_lt_store
#print axioms k23Prefix_disc


/-! ## Round 7: `DD:57` runs (#2804 P7), so `K23ScalarPin` is proved, and CTA 0 runs to `DD:66`/`DD:70`

fork/main `6d81e99bb` contains #2804 P7 (the tuple assignment), #2928 (`T.ceildiv`/`T.truncdiv`),
#2922 and #2946 (P5b, the scoped loop walk). With P7, part (1) of `K23ScalarPin` holds
(`lanes_run`) on `t < 2^31`, a guard that part (1) now carries (round 7: without it both sides fail,
with different refusal texts, for `t ≥ 2^36`). Part (2) was proved in round 6. So `K23ScalarPin`
is a theorem (`k23ScalarPin`), and the round 3 to 6 chain is no longer vacuous: a CTA 0 thread of
the generated launch runs from its start cursor through the `DD:61` arrival and return to the
`DD:65` branch, then to the `DD:70` arrival (`tx ≥ N`, `genK23_cta0_dd70_ge`) or to the `DD:66`
store cut (`tx < N`, `genK23_cta0_dd66_lt`). These go through `program_eq_hides`: the generated
launch runs `Unroll.program`, which on these cursors has the segment and next event of
`Nested.program`. -/

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
theorem binary_mod32 {fl : Option Expr.Floats} {t : Nat} :
    binary fl .mod (.integer (t : Int)) (.integer ((32 : Nat) : Int)) =
      .ok (.integer ((t % 32 : Nat) : Int)) := by
  have hq : (t : Int) - 32 * ((t : Int) / 32) = ((t % 32 : Nat) : Int) := by omega
  have c : (-2147483648 : Int) ≤ (t : Int) % 32 ∧ (t : Int) % 32 < 2147483648 := by omega
  have hbq : (Binary.mod == Binary.floorDiv) = Bool.false := rfl
  simp [binary, intOf, signed, int32, hq, hbq, c, pure, Except.pure, bind, Except.bind]

/-- `a // j` for an int32 name and a literal (the value step of `step_div_il`). -/
theorem eval_div_lit {f : Expr.Frame} {a : Name} {i j : Nat}
    (ha : f.names.lookup a = some (.integer (i : Int))) (hj : 0 < j) (hj' : j < 2^31) (hi : i < 2^31) :
    Expr.eval f (.binary .floorDiv (.ident a) (.integer j)) = .ok (.integer ((i / j : Nat) : Int)) := by
  rw [Expr.eval, eval_ident ha, eval_int hj']
  · exact binary_floorDiv (fl := f.floats) hj hi
  all_goals (intro h; cases h)

open private assign from VeriTile.TileLang.DSL.Expr in
/-- **`DD:57` on fork/main.** In a frame where `tx` is the int32 `t`, the tuple assignment
`lane_id, warp_id = tx % 32, tx // 32` is the two single assignments with values `t % 32` and
`t / 32` (#2804 P7: both values first, then one binding per name). -/
theorem lanes_run {g : Expr.Frame} {t : Nat} (ht : g.names.lookup `tx = some (.integer (t : Int)))
    (h31 : t < 2^31) :
    Expr.step g lanes = (Expr.step g (laneA t) >>= fun g' => Expr.step g' (laneB t)) := by
  have e1 : Expr.eval g (.binary .mod (.ident `tx) (.integer 32)) =
      .ok (.integer ((t % 32 : Nat) : Int)) := by
    rw [Expr.eval, eval_ident ht, eval_int (by decide)]
    · exact binary_mod32 (fl := g.floats)
    all_goals (intro h; cases h)
  have e2 : Expr.eval g (.binary .floorDiv (.ident `tx) (.integer 32)) =
      .ok (.integer ((t / 32 : Nat) : Int)) := by
    exact eval_div_lit ht (by decide) (by decide) h31
  have hnd : ([`lane_id, `warp_id] : List Name).Nodup := by decide
  have a1 : Expr.eval g (.integer (t % 32)) = .ok (.integer ((t % 32 : Nat) : Int)) :=
    eval_int (by omega)
  have a2 : ∀ g' : Expr.Frame, Expr.eval g' (.integer (t / 32)) = .ok (.integer ((t / 32 : Nat) : Int)) :=
    fun _ => eval_int (by omega)
  simp only [lanes, laneA, laneB, Expr.step, List.mapM_cons, List.mapM_nil, e1, e2, a1, a2]
  simp only [hnd, bind, Except.bind, pure, Except.pure, List.zip_cons_cons, List.zip_nil_right,
    List.foldlM_cons, List.foldlM_nil, List.length_cons, List.length_nil, beq_self_eq_true,
    ite_true]
  generalize assign g (Place.variable `lane_id) (Expr.Scalar.integer ((t % 32 : Nat) : Int)) = r1
  cases r1 with
  | error e => rfl
  | ok v =>
    dsimp only
    generalize assign v (Place.variable `warp_id) (Expr.Scalar.integer ((t / 32 : Nat) : Int)) = r2
    cases r2 <;> rfl

/-- **`K23ScalarPin` holds on fork/main** (round 7; parts (1) `lanes_run` and (2) `ceildiv_eval`). -/
theorem k23ScalarPin : K23ScalarPin :=
  scalarPin_of_tuple fun _ _ ht h31 => lanes_run ht h31

/-- The cursor after the `DD:61` return meets the condition of `program_eq_hides`: on both arms
of `DD:65` its walk stops at `DD:66` or at `DD:70`, before the `DD:67` loop. -/
theorem q65_hides (H : Expr.Frame) (σ : DistState) :
    hidesL (q65 H σ).signals Bool.false (q65 H σ).todo = Bool.false := rfl

/-- CANDIDATE. **A CTA 0 thread with `tx ≥ N` of the generated launch runs from its start cursor
to the `DD:70` arrival**, under the named input premise `K23Sizes` only: the `DD:61` arrival, the
`DD:61` return, and the `T.barrier_blocks` arrival `half true 0 (128 N) 2`, each a singleton group
of the thread's own. Not vacuous: `K23ScalarPin` is `k23ScalarPin`. -/
theorem genK23_cta0_dd70_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok p) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩ []
        (fun _ => .ok (q61 (factFrame N E C A T r tx σ none))) ∧
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q61 (factFrame N E C A T r tx σ none))) σ' =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩ []
        (fun _ => .ok (q65 (factFrame N E C A T r tx σ none) σ')) ∧
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q65 (factFrame N E C A T r tx σ none) σ')) σ'' =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩ []
        (fun _ => .ok (((Cursor.start ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'')
          (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 2).withWords
            `barrier_signal 0)) := by
  obtain ⟨h1, h2, -⟩ := genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ''
  refine ⟨h1, h2, ?_⟩
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (q65_hides _ _)).2 σ'']
  exact q65_next_ge (worker_agent N E C T r 0 tx) hr hS.1 hge σ σ' σ''

/-- CANDIDATE. **A CTA 0 thread with `tx < N` of the generated launch reaches the `DD:66` store
cut.** After the two `DD:61` events of `genK23_cta0_dd70_ge`, if the hoisted `DD:66` read runs
(to `g`, the hypothesis `hv`), the next event is the `T.st` cut `resolveSt` on
`per_rank_buffer[rank, tx]` at `g`. Not vacuous in `K23ScalarPin`; `hv` stays a hypothesis. -/
theorem genK23_cta0_dd66_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (σ σ' σ'' : DistState) {g : Expr.Frame}
    (hv : (stmtFx (genArgs N E C T r 0 tx).worker (stValue v66) (genLib plan N E C T r 0 tx)).run
      ((q65 (factFrame N E C A T r tx σ none) σ').frame σ'') = .ok g) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q65 (factFrame N E C A T r tx σ none) σ')) σ'' =
      ((q66 (q65 (factFrame N E C A T r tx σ none) σ') g).resolveSt (genAgent r 0 tx)
        st66Args).toOption.getD .finish := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (q65_hides _ _)).2 σ'']
  exact q65_next_lt (worker_agent N E C T r 0 tx) hlt σ σ' σ'' hv

/- Round 7, evaluation (not proof; round 8: the admission is proved, `dynamic_loop68`, and the
iterations run, `c67_next`, `cIt_next`, `cIt_last`): the `DD:67` loop hides the `DD:68` store, so neither
`Unroll.program_eq_nested` nor `program_eq_hides` applies at the cursor after the `DD:66` store
(`q66`); the loop is no stop itself, and the P5b walk takes it iteration by iteration
(`Unroll.dynamic?` admits it). -/
#guard Unroll.loopHides [] loop68
#guard !(Unroll.stop [] loop68)
#guard (Unroll.dynamic? [] loop68).isSome
#guard hidesL [] Bool.false [loop68]

#axiomsClean hidesL_append
#axiomsClean hidesL_plain
#axiomsClean plain_eq_hides
#axiomsClean walkL_eq_hides
#axiomsClean check_eq_hides
#axiomsClean walk_eq_hides
#axiomsClean program_eq_hides
#axiomsClean unroll_nextLocal
#axiomsClean not_lanesRefused
#axiomsClean start_hides
#axiomsClean q61_hides
#axiomsClean binary_mod32
#axiomsClean eval_div_lit
#axiomsClean lanes_run
#axiomsClean k23ScalarPin
#axiomsClean q65_hides
#axiomsClean genK23_cta0_dd70_ge
#axiomsClean genK23_cta0_dd66_lt
#print axioms hidesL_append
#print axioms hidesL_plain
#print axioms plain_eq_hides
#print axioms walkL_eq_hides
#print axioms check_eq_hides
#print axioms walk_eq_hides
#print axioms program_eq_hides
#print axioms unroll_nextLocal
#print axioms not_lanesRefused
#print axioms start_hides
#print axioms q61_hides
#print axioms binary_mod32
#print axioms eval_div_lit
#print axioms lanes_run
#print axioms k23ScalarPin
#print axioms q65_hides
#print axioms genK23_cta0_dd70_ge
#print axioms genK23_cta0_dd66_lt
#print axioms genK23_program
#print axioms genK23_localNext
#print axioms genK23_footReach
#print axioms shuffle_elect_eval


/-! ## Round 8: the `DD:67` loop on the P5b walk, and the `DD:70` cut for `tx < N`

Round 7 admitted `DD:67` only by `#guard`. `dynamic_loop68` proves the admission. `c67_next`
runs the first iteration at the cursor after the `DD:66` store (`q66`): the walk enters the
iteration's scope (`scopeW`), runs the hoisted `DD:68` read, stops at the `DD:68` `T.st`, rebuilds
the scope (`scopeStop`) and resolves the store in it (`cutIn` on the unit iteration, `exitAt`). The
continuation `cIt` holds the rebuilt iteration without its site, then the iterations left.
`cIt_next` runs every later iteration, and `cIt_last` the step after the last one, which stops at
`DD:70`. The generated launch's versions are `genK23_cta0_dd67`, `genK23_dd68_next` and
`genK23_dd68_last`; `dd70_word_lt` resolves the `DD:70` cut for `tx < N`, whose first event is the
word release into peer `tx`, and `genK23_dd70_arrive_lt` gives the arrival after it. `v66_run`
reduces the hoisted `DD:66` read (`hv`) to a cell premise, and `genK23_cta0_dd66_cell` is
`genK23_cta0_dd66_lt` without `hv`.

Still hypotheses here: the success of the `DD:66` and `DD:68` `T.st` cuts (`resolveSt`), the
hoisted `DD:68` read and the scope rebuild in each iteration (`hG`, `hS`, `hH`), and the header
plan of `DD:67` (`hp`, the values `0, …, E / N - 1`). Round 9 discharges all but the cuts
(`genK23_cta0_dd67_cell`, `genK23_dd68_next_cell`, `genK23_dd68_last_lt`). -/

/-- `DD:68`'s hoisted value. -/
def v68 : Value := .index `num_tokens_per_expert
  [.atIndex (.binary .add (.binary .mul (.ident `tx) (.ident `num_local_experts)) (.ident `i))]
/-- The body of `DD:67` after the hoist. -/
def body68 : List Statement := [stValue v68, st68]

theorem loop68_eq : loop68 = .loop [`i] `T.serial [.pos (.ident `num_local_experts)] body68 := rfl

/-- `DD:67`'s loop form: `T.serial(num_local_experts)` is `range(0, num_local_experts, 1)`. -/
def l68 : LoopForm := ⟨.serial, [⟨`i, .integer 0, .ident `num_local_experts, .integer 1⟩], body68⟩

theorem loopForm68 : loop68.loopForm = .ok l68 := rfl

/-- `DD:67` is admitted by the P5b walk, with the loop form `l68` (round 7's `#guard`, proved). -/
theorem dynamic_loop68 : Unroll.dynamic? [] loop68 = some (l68, `i, body68) := by
  have ha : Macro.anyNestedList (Unroll.stop []) body68 = Bool.true := rfl
  have hv : valuesReadMemory (loopValues l68) = Bool.false := by decide +kernel
  show (if Macro.anyNestedList (Unroll.stop []) body68 && !valuesReadMemory (loopValues l68) &&
      Unroll.literalStep (.integer 1) then some (l68, `i, body68) else none) = _
  rw [ha, hv]; rfl

theorem stop_loop68 : Unroll.stop [] loop68 = Bool.false := rfl

/-- **The walk of one evaluated-header iteration of the `DD:67` body.** -/
theorem walkS_dyn68 {ctx : Worker} {chk : List Statement → Expr.Frame → Except String Unit}
    {lib : Ops.Library} {D : Statement} {l : LoopForm} {after : List Statement} {K : Walk}
    {F G : Expr.Frame} {v : Nat} {vs : List Nat} {B' : List Statement}
    (hD : Unroll.dynamic? [] D = some (l, `i, body68)) (hst : Unroll.stop [] D = Bool.false)
    (hp : Unroll.dynPlan l `i F = .ok (v :: vs))
    (hG : (stmtFx ctx (stValue v68) lib).run (Unroll.enter F `i v) = .ok G)
    (hc : chk [st68] G = .ok ())
    (hS : Unroll.scopeStop ctx `i v { F with memory := G.memory } G [st68] = .ok B')
    (hc' : chk (Unroll.unit `i v B' :: (Unroll.units `i body68 vs ++ after))
      { F with memory := G.memory } = .ok ()) :
    (Unroll.walkS ctx [] chk D after K lib).run F =
      .ok ({ F with memory := G.memory }, Unroll.unit `i v B' :: (Unroll.units `i body68 vs ++ after)) := by
  obtain ⟨bs, it, args, rfl, -⟩ := Unroll.dynamic_shape hD
  simp only [Unroll.walkS, Unroll.plain, hst, hD, Bool.false_eq_true, if_false]
  show (Unroll.dynPlan l `i F >>= fun x => (Unroll.dynK ctx [] chk `i body68 _ after K x).run F) = _
  rw [hp]
  have h1 : Unroll.stop [] (stValue v68) = Bool.false := rfl
  have h2 : Unroll.dynamic? [] (stValue v68) = none := rfl
  have h3 : Macro.anyNested (Unroll.stop []) (stValue v68) = Bool.false := rfl
  have h4 : Unroll.stop [] st68 = Bool.true := rfl
  have h5 : (Cursor.site [] st68 && (Macro.rebinds st68).isEmpty) = Bool.true := rfl
  have hb : (Unroll.walkL ctx [] chk body68 [] (.leaf (chk []) []) lib).run (Unroll.enter F `i v) =
      .ok (G, [st68]) := by
    simp only [body68, Unroll.walkL]
    show (stmtFx ctx (stValue v68) lib).run (Unroll.enter F `i v) >>= _ = _
    rw [hG]
    show (fun _ => (G, [st68])) <$> chk [st68] G = _
    rw [hc]; rfl
  show (Unroll.walkL ctx [] chk body68 [] (.leaf (chk []) []) lib).run (Unroll.enter F `i v) >>= _ = _
  rw [hb]
  simp only [Unroll.iterCont]
  show (Unroll.scopeStop ctx `i v { F with memory := G.memory } G [st68] >>= _) = _
  rw [hS]
  show (fun _ => _) <$> chk _ _ = _
  rw [hc']; rfl


/-- The arguments of the hoisted `DD:68` store. -/
def st68Args : List Argument :=
  [.pos (.index `per_expert_buffer [.atIndex (.ident `rank), .atIndex (.ident `i)]),
   .pos (.ident MemCut.valueName), .keyword `dst_pe (.ident `tx)]

theorem st68_eq : st68 = .invoke `T.st st68Args := rfl

/-- The cursor at the `DD:67` loop, in frame `g`, with `R` after the loop. -/
def c67 (g : Expr.Frame) (R : List Statement) : Cursor := Cursor.start g (loop68 :: R) []

/-- The cursor after the `DD:68` store of iteration `v`: frame `F`, the rebuilt unit iteration
`unit i v Rb` (its binding of the hoisted value, no site), the iterations `vs`, then `R`. -/
def cIt (F : Expr.Frame) (v : Nat) (Rb : List Statement) (vs : List Nat) (R : List Statement) : Cursor :=
  Cursor.start F (Unroll.unit `i v Rb :: (Unroll.units `i body68 vs ++ R)) []

theorem q66_eq (q : Cursor) (g : Expr.Frame) (h : q.signals = []) :
    q66 q g = c67 g (bx0 Bool.true).tail.tail := by simp [q66, c67, h]

/-- CANDIDATE. **`DD:67`, the first iteration, on the loop walk** (#2804 P5b). At the cursor
after the `DD:66` store, if the header gives the iterations `v :: vs` (`hp`), the hoisted `DD:68`
read runs in iteration `v`'s scope (`hG`), the scope's bindings are rebuilt (`hS`) and the
`DD:68` cut resolves in that scope (`hn`), then the next event of `Unroll.program` is that one
store, and the walk continues on `cIt`: iteration `v` rebuilt without its site, then `vs`. -/
theorem c67_next {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {g G : Expr.Frame} {R B' : List Statement} {σ : DistState}
    {v : Nat} {vs : List Nat} {n : Next (Except String Cursor)}
    (hp : Unroll.dynPlan l68 `i ((c67 g R).frame σ) = .ok (v :: vs))
    (hG : (stmtFx ctx (stValue v68) lib).run (Unroll.enter ((c67 g R).frame σ) `i v) = .ok G)
    (hS : Unroll.scopeStop ctx `i v { (c67 g R).frame σ with memory := G.memory } G [st68] = .ok B')
    (hn : (Cursor.start G [] []).resolveSt ctx.agent st68Args = .ok n) :
    ∃ Rb p m cell, B' = Rb ++ [st68] ∧ Rb.all Unroll.replayable = Bool.true ∧
      n = .emitGroup ⟨ctx.agent, .access .store p m, .store cell⟩ [] (fun _ => .ok (Cursor.start G [] [])) ∧
      (Unroll.program ctx layout lib).next (.ok (c67 g R)) σ =
        .emitGroup ⟨ctx.agent, .access .store p m, .store cell⟩ []
          (fun _ => .ok (cIt ((c67 g R).frame σ) v Rb vs R)) := by
  obtain ⟨Rb, g', rfl, hR, hg', hN, hX, hF⟩ := Unroll.scopeStop_spec hS
  obtain ⟨-, hi, hw⟩ := Unroll.dynPlan_ok hp
  have hv1 : v + 1 < 2^31 := hw v (List.mem_cons_self ..)
  obtain ⟨-, -, -, p, m, cell, -, -, -, rfl⟩ := Cursor.resolveSt_spec hn
  refine ⟨Rb, p, m, cell, rfl, hR, rfl, ?_⟩
  have hs' : Cursor.start g' [] [] = Cursor.start G [] [] := by simp only [Cursor.start, hN, hX, hF]
  have hex : ∀ rest, Unroll.exitAt { (c67 g R).frame σ with memory := G.memory } g' `i v Rb rest
      (Cursor.start G [] []) = .ok (Cursor.start ((c67 g R).frame σ) (Unroll.unit `i v (Rb ++ []) :: rest) []) := by
    intro rest
    unfold Unroll.exitAt
    rw [if_pos ⟨hN.symm, hX.symm, hF.symm⟩]
    rfl
  have hcut : ∀ rest, Unroll.cutIn ctx layout
      (Nested.resume (c67 g R) (Unroll.unit `i v (Rb ++ [st68]) :: rest)) { (c67 g R).frame σ with memory := G.memory } =
      .ok (.emitGroup ⟨ctx.agent, .access .store p m, .store cell⟩ []
        (fun _ => .ok (Cursor.start ((c67 g R).frame σ) (Unroll.unit `i v (Rb ++ []) :: rest) []))) := by
    intro rest
    rw [Unroll.cutIn_unit ctx layout (f := { (c67 g R).frame σ with memory := G.memory }) rfl rfl
      (Unroll.unit_stop hv1 hR rfl rfl) hi hg']
    show _ <$> (Cursor.start g' [] []).resolveCut st68 ctx.agent layout = _
    rw [hs', st68_eq, Cursor.resolveCut_st, hn]
    show Except.ok (Next.emitGroup _ [] fun _ => (Except.ok (Cursor.start G [] []) >>= _)) = _
    simp only [bind, Except.bind, hex]
  have hc : Unroll.check ctx layout (c67 g R) [st68] G = .ok () := by
    show (fun _ => ()) <$> (Cursor.start G [] []).resolveCut st68 ctx.agent layout = _
    rw [st68_eq, Cursor.resolveCut_st, hn]; rfl
  have hc' : Unroll.check ctx layout (c67 g R)
      (Unroll.unit `i v (Rb ++ [st68]) :: (Unroll.units `i body68 vs ++ (R ++ [])))
      { (c67 g R).frame σ with memory := G.memory } = .ok () := by
    show (fun _ => ()) <$> Unroll.cutIn ctx layout _ _ = _
    rw [hcut]; rfl
  have hwk := walkS_dyn68 (K := Unroll.walkL ctx [] (Unroll.check ctx layout (c67 g R)) R []
      (.leaf (Unroll.check ctx layout (c67 g R) []) []) lib) dynamic_loop68 stop_loop68 hp hG hc
      hS hc'
  have hn' : Macro.anyNestedList (Cursor.site (c67 g R).signals) (c67 g R).code = Bool.true := by
    show Macro.anyNestedList (Cursor.site []) (List.takeWhile _ (loop68 :: R)) = _
    rw [List.takeWhile_cons_of_pos (by rfl)]
    simp only [Macro.anyNestedList, Bool.or_eq_true]
    exact .inl rfl
  show ((Unroll.walk ctx layout (c67 g R) lib).run ((c67 g R).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (c67 g R) fr.2) fr.1).toOption.getD .finish = _
  unfold Unroll.walk
  rw [if_pos hn']
  change ((Unroll.walkS ctx [] (Unroll.check ctx layout (c67 g R)) loop68 (R ++ [])
    (Unroll.walkL ctx [] (Unroll.check ctx layout (c67 g R)) R [] (.leaf (Unroll.check ctx layout (c67 g R) []) []) lib)
    lib).run ((c67 g R).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (c67 g R) fr.2) fr.1).toOption.getD .finish = _
  rw [hwk]
  simp only [bind, Except.bind]
  rw [hcut]
  simp only [List.append_nil]
  rfl


/-- Replayable statements hold no site. -/
theorem anyNestedList_replayable : ∀ Rb : List Statement, Rb.all Unroll.replayable = Bool.true →
    Macro.anyNestedList (Cursor.site []) Rb = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp only [Macro.anyNestedList, anyNestedList_replayable ss h.2, Bool.or_false]
    have h1 := h.1
    revert h1
    unfold Unroll.replayable
    split <;> intro h1 <;> first | rfl | cases h1

theorem dropWhile_replayable : ∀ Rb : List Statement, Rb.all Unroll.replayable = Bool.true →
    Rb.dropWhile Unroll.replayable = []
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [List.dropWhile_cons_of_pos h.1]
    exact dropWhile_replayable ss h.2

/-- A rebuilt unit iteration without its site is walked as one local statement. -/
theorem walkS_unitLocal {ctx : Worker} {chk : List Statement → Expr.Frame → Except String Unit}
    {lib : Ops.Library} {v : Nat} {Rb after : List Statement} {K : Walk}
    (hR : Rb.all Unroll.replayable = Bool.true) :
    Unroll.walkS ctx [] chk (Unroll.unit `i v Rb) after K lib = .seq (stmtFx ctx (Unroll.unit `i v Rb) lib) K := by
  have hst : Unroll.stop [] (Unroll.unit `i v Rb) = Bool.false := by
    simp only [Unroll.stop, Unroll.unitHead?, Unroll.unit, dropWhile_replayable Rb hR]; rfl
  have hd : Unroll.dynamic? [] (Unroll.unit `i v Rb) = none := by
    have hf := Unroll.unit_loopForm `i v Rb
    unfold Unroll.unit at hf ⊢
    unfold Unroll.dynamic?
    simp only [hf]
    simp [Unroll.anyNestedList_stop, anyNestedList_replayable Rb hR]
  have hn : Macro.anyNested (Unroll.stop []) (Unroll.unit `i v Rb) = Bool.false := by
    rw [Unroll.anyNested_stop]
    show (Cursor.site [] (Unroll.unit `i v Rb) || Macro.anyNestedList (Cursor.site []) Rb) = _
    rw [anyNestedList_replayable Rb hR]; rfl
  unfold Unroll.unit at hst hd hn ⊢
  simp only [Unroll.walkS, Unroll.plain, hst, hd, hn, Bool.false_eq_true, if_false]

/-- The rebuilt unit iteration runs and keeps the frame (only bindings, dropped at its end). -/
theorem unitLocal_run {ctx : Worker} {lib : Ops.Library} {v : Nat} {Rb : List Statement}
    {F H : Expr.Frame} (hR : Rb.all Unroll.replayable = Bool.true) (hv : v + 1 < 2^31)
    (hi : F.fixed.contains `i = Bool.false) (hH : (stmtsFx ctx Rb lib).run (Unroll.enter F `i v) = .ok H) :
    (stmtFx ctx (Unroll.unit `i v Rb) lib).run F = .ok F := by
  have hm : H.memory = F.memory := (Unroll.replay_run ctx lib Rb hR (Unroll.enter F `i v) F.memory).2 H hH
  rw [Unroll.unit_run ctx `i Rb hv, if_neg (by rw [hi]; decide), Unroll.scope_run, hH]
  show Except.ok { F with memory := H.memory } = _
  rw [hm]

/-- A unit iteration of the `DD:67` body is admitted, with its one value. -/
theorem dynamic_unit68 (v : Nat) : Unroll.dynamic? [] (Unroll.unit `i v body68) =
    some (⟨.serial, [⟨`i, .integer v, .integer (v + 1), .integer 1⟩], body68⟩, `i, body68) := by
  have ha : Macro.anyNestedList (Unroll.stop []) body68 = Bool.true := rfl
  have hv : valuesReadMemory (loopValues ⟨.serial, [⟨`i, .integer v, .integer (v + 1), .integer 1⟩], body68⟩) =
      Bool.false := by simp [loopValues, valuesReadMemory, readsMemory]
  have hf := Unroll.unit_loopForm `i v body68
  unfold Unroll.unit at hf ⊢
  unfold Unroll.dynamic?
  simp only [hf]
  simp [ha, hv, Unroll.literalStep]

theorem stop_unit68 (v : Nat) : Unroll.stop [] (Unroll.unit `i v body68) = Bool.false := by
  simp [Unroll.stop, Unroll.unitHead?, Unroll.unit, body68, Unroll.replayable, stValue, v68, Cursor.site]


/-- `dynPlan` from its three parts (stated on an abstract plan, so the kernel never evaluates the
range check on a concrete one). -/
theorem dynPlan_of {l : LoopForm} {i : Name} {f : Expr.Frame} {P : List (List (Name × Expr.Scalar))}
    {vs : List Nat} (h1 : loopPlan f l = .ok P) (h2 : f.fixed.contains i = Bool.false)
    (h3 : Unroll.natValues i P = some vs) : Unroll.dynPlan l i f = .ok vs := by
  unfold Unroll.dynPlan
  rw [h1, h2]
  show Except.bind (Except.ok P) _ = _
  dsimp only [Except.bind]
  rw [if_neg (by decide)]
  show Except.bind (Except.ok PUnit.unit) _ = _
  dsimp only [Except.bind]
  rw [h3]
  rfl

theorem natValues_one {v : Nat} (hv : v + 1 < 2^31) :
    Unroll.natValues `i [[(`i, Expr.Scalar.integer ((v : Nat) : Int))]] = some [v] := by
  have hv' : ((v : Int) + 1) < 2147483648 := by omega
  simp [Unroll.natValues, hv']

theorem loopPlan_unit68 {F : Expr.Frame} {v : Nat} (hv : v + 1 < 2^31) (hi : F.fixed.contains `i = Bool.false) :
    loopPlan F ⟨.serial, [⟨`i, .integer v, .integer (v + 1), .integer 1⟩], body68⟩ =
      .ok [[(`i, Expr.Scalar.integer ((v : Nat) : Int))]] := by
  have hl := Unroll.loopPlan_lit F `i body68 (a := v) (b := v + 1) (c := 1) (by omega) hv (by omega) (by omega)
  rw [hi] at hl
  have h1 : (v + 1 - v + 1 - 1) / 1 = 1 := by omega
  simp only [h1, List.range_one, List.map_cons, List.map_nil, Nat.mul_zero, Nat.add_zero,
    Bool.false_eq_true, if_false] at hl
  exact hl

theorem dynPlan_unit68 {F : Expr.Frame} {v : Nat} (hv : v + 1 < 2^31) (hi : F.fixed.contains `i = Bool.false) :
    Unroll.dynPlan ⟨.serial, [⟨`i, .integer v, .integer (v + 1), .integer 1⟩], body68⟩ `i F = .ok [v] :=
  dynPlan_of (loopPlan_unit68 hv hi) hi (natValues_one hv)

/-- CANDIDATE. **`DD:67`, iteration `v'` after iteration `v`.** On `cIt` after iteration `v`, the
walk runs `v`'s rebuilt unit iteration (`hH`), then enters iteration `v'`: under the same three
hypotheses as `c67_next`, the next event is iteration `v'`'s one `DD:68` store, and the walk
continues on `cIt` after `v'`. -/
theorem cIt_next {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {F H G : Expr.Frame} {v v' : Nat} {Rb B' R : List Statement} {vs : List Nat}
    {σ : DistState} {n : Next (Except String Cursor)}
    (hR : Rb.all Unroll.replayable = Bool.true) (hv : v + 1 < 2^31) (hv' : v' + 1 < 2^31)
    (hi : F.fixed.contains `i = Bool.false)
    (hH : (stmtsFx ctx Rb lib).run (Unroll.enter ((cIt F v Rb (v' :: vs) R).frame σ) `i v) = .ok H)
    (hG : (stmtFx ctx (stValue v68) lib).run (Unroll.enter ((cIt F v Rb (v' :: vs) R).frame σ) `i v') = .ok G)
    (hS : Unroll.scopeStop ctx `i v' { (cIt F v Rb (v' :: vs) R).frame σ with memory := G.memory } G [st68] = .ok B')
    (hn : (Cursor.start G [] []).resolveSt ctx.agent st68Args = .ok n) :
    ∃ Rb' p m cell, B' = Rb' ++ [st68] ∧ Rb'.all Unroll.replayable = Bool.true ∧
      n = .emitGroup ⟨ctx.agent, .access .store p m, .store cell⟩ [] (fun _ => .ok (Cursor.start G [] [])) ∧
      (Unroll.program ctx layout lib).next (.ok (cIt F v Rb (v' :: vs) R)) σ =
        .emitGroup ⟨ctx.agent, .access .store p m, .store cell⟩ []
          (fun _ => .ok (cIt ((cIt F v Rb (v' :: vs) R).frame σ) v' Rb' vs R)) := by
  obtain ⟨Rb', g', rfl, hR', hg', hN, hX, hF⟩ := Unroll.scopeStop_spec hS
  obtain ⟨-, -, -, p, m, cell, -, -, -, rfl⟩ := Cursor.resolveSt_spec hn
  refine ⟨Rb', p, m, cell, rfl, hR', rfl, ?_⟩
  -- c, F' abbreviations by `generalize` would lose defeq; keep the terms.
  have hs' : Cursor.start g' [] [] = Cursor.start G [] [] := by simp only [Cursor.start, hN, hX, hF]
  have hex : ∀ rest, Unroll.exitAt { (cIt F v Rb (v' :: vs) R).frame σ with memory := G.memory } g' `i v' Rb' rest
      (Cursor.start G [] []) =
        .ok (Cursor.start ((cIt F v Rb (v' :: vs) R).frame σ) (Unroll.unit `i v' (Rb' ++ []) :: rest) []) := by
    intro rest
    unfold Unroll.exitAt
    rw [if_pos ⟨hN.symm, hX.symm, hF.symm⟩]
    rfl
  have hcut : ∀ rest, Unroll.cutIn ctx layout
      (Nested.resume (cIt F v Rb (v' :: vs) R) (Unroll.unit `i v' (Rb' ++ [st68]) :: rest))
        { (cIt F v Rb (v' :: vs) R).frame σ with memory := G.memory } =
      .ok (.emitGroup ⟨ctx.agent, .access .store p m, .store cell⟩ []
        (fun _ => .ok (Cursor.start ((cIt F v Rb (v' :: vs) R).frame σ) (Unroll.unit `i v' (Rb' ++ []) :: rest) []))) := by
    intro rest
    rw [Unroll.cutIn_unit ctx layout (f := { (cIt F v Rb (v' :: vs) R).frame σ with memory := G.memory }) rfl rfl
      (Unroll.unit_stop hv' hR' rfl rfl) hi hg']
    show _ <$> (Cursor.start g' [] []).resolveCut st68 ctx.agent layout = _
    rw [hs', st68_eq, Cursor.resolveCut_st, hn]
    show Except.ok (Next.emitGroup _ [] fun _ => (Except.ok (Cursor.start G [] []) >>= _)) = _
    simp only [bind, Except.bind, hex]
  have hc : Unroll.check ctx layout (cIt F v Rb (v' :: vs) R) [st68] G = .ok () := by
    show (fun _ => ()) <$> (Cursor.start G [] []).resolveCut st68 ctx.agent layout = _
    rw [st68_eq, Cursor.resolveCut_st, hn]; rfl
  have hc' : Unroll.check ctx layout (cIt F v Rb (v' :: vs) R)
      (Unroll.unit `i v' (Rb' ++ [st68]) :: (Unroll.units `i body68 [] ++ ((Unroll.units `i body68 vs ++ R) ++ [])))
      { (cIt F v Rb (v' :: vs) R).frame σ with memory := G.memory } = .ok () := by
    show (fun _ => ()) <$> Unroll.cutIn ctx layout _ _ = _
    rw [hcut]; rfl
  have hwk := walkS_dyn68 (K := Unroll.walkL ctx [] (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R))
      (Unroll.units `i body68 vs ++ R) [] (.leaf (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R) []) []) lib)
      (after := (Unroll.units `i body68 vs ++ R) ++ [])
      (F := (cIt F v Rb (v' :: vs) R).frame σ) (dynamic_unit68 v') (stop_unit68 v') (dynPlan_unit68 hv' hi) hG hc hS hc'
  have hn' : Macro.anyNestedList (Cursor.site (cIt F v Rb (v' :: vs) R).signals) (cIt F v Rb (v' :: vs) R).code =
      Bool.true := by
    show Macro.anyNestedList (Cursor.site [])
      (List.takeWhile _ (Unroll.unit `i v Rb :: Unroll.unit `i v' body68 :: (Unroll.units `i body68 vs ++ R))) = _
    rw [List.takeWhile_cons_of_pos (by rfl), List.takeWhile_cons_of_pos (by rfl)]
    simp only [Macro.anyNestedList, Bool.or_eq_true]
    exact .inr (.inl rfl)
  show ((Unroll.walk ctx layout (cIt F v Rb (v' :: vs) R) lib).run ((cIt F v Rb (v' :: vs) R).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (cIt F v Rb (v' :: vs) R) fr.2) fr.1).toOption.getD .finish = _
  unfold Unroll.walk
  rw [if_pos hn']
  change ((Unroll.walkS ctx [] (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R)) (Unroll.unit `i v Rb)
    ((Unroll.unit `i v' body68 :: (Unroll.units `i body68 vs ++ R)) ++ [])
    (Unroll.walkL ctx [] (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R))
      (Unroll.unit `i v' body68 :: (Unroll.units `i body68 vs ++ R)) []
      (.leaf (Unroll.check ctx layout (cIt F v Rb (v' :: vs) R) []) []) lib)
    lib).run ((cIt F v Rb (v' :: vs) R).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (cIt F v Rb (v' :: vs) R) fr.2) fr.1).toOption.getD .finish = _
  rw [walkS_unitLocal hR]
  show ((stmtFx ctx (Unroll.unit `i v Rb) lib).run ((cIt F v Rb (v' :: vs) R).frame σ) >>= _ >>= _).toOption.getD _ = _
  rw [unitLocal_run (F := (cIt F v Rb (v' :: vs) R).frame σ) hR hv hi hH]
  simp only [bind, Except.bind]
  change ((Unroll.walkS ctx [] _ (Unroll.unit `i v' body68) ((Unroll.units `i body68 vs ++ R) ++ []) _ lib).run
    ((cIt F v Rb (v' :: vs) R).frame σ) >>= _).toOption.getD _ = _
  rw [hwk]
  simp only [bind, Except.bind]
  rw [hcut]
  simp only [List.append_nil, Unroll.units, List.map_nil, List.nil_append]
  rfl

/-- CANDIDATE. **`DD:67`, the last iteration, then the `DD:70` arrival.** On `cIt` after the last
iteration `v` (no values left) with `DD:70` next, the walk runs `v`'s rebuilt unit iteration
(`hH`) and stops at `DD:70`: the next event is the `DD:70` cut, resolved on the cursor frame. -/
theorem cIt_last {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {F H : Expr.Frame} {v : Nat} {Rb more : List Statement} {σ : DistState}
    {n : Next (Except String Cursor)}
    (hR : Rb.all Unroll.replayable = Bool.true) (hv : v + 1 < 2^31) (hi : F.fixed.contains `i = Bool.false)
    (hH : (stmtsFx ctx Rb lib).run (Unroll.enter ((cIt F v Rb [] (dd70 :: more)).frame σ) `i v) = .ok H)
    (hn : (Cursor.start F more []).resolveCut dd70 ctx.agent layout = .ok n) :
    (Unroll.program ctx layout lib).next (.ok (cIt F v Rb [] (dd70 :: more))) σ = n := by
  have hsite : Cursor.site [] dd70 = Bool.true := Cursor.site_rendezvousCall _ Bool.true `barrier_signal
  have hcode : (cIt F v Rb [] (dd70 :: more)).code = [Unroll.unit `i v Rb] := by
    show List.takeWhile _ (Unroll.unit `i v Rb :: dd70 :: more) = _
    rw [List.takeWhile_cons_of_pos (by rfl), List.takeWhile_cons_of_neg (by simp [show (cIt F v Rb [] (dd70 :: more)).signals = [] from rfl, hsite])]
  have hrest : (cIt F v Rb [] (dd70 :: more)).rest = dd70 :: more := by
    show List.dropWhile _ (Unroll.unit `i v Rb :: dd70 :: more) = _
    rw [List.dropWhile_cons_of_pos (by rfl), List.dropWhile_cons_of_neg (by simp [show (cIt F v Rb [] (dd70 :: more)).signals = [] from rfl, hsite])]
  have hnest : Macro.anyNestedList (Cursor.site []) [Unroll.unit `i v Rb] = Bool.false := by
    show ((Cursor.site [] (Unroll.unit `i v Rb) || Macro.anyNestedList (Cursor.site []) Rb) || Bool.false) = _
    rw [anyNestedList_replayable Rb hR]; rfl
  have hcut : (cIt F v Rb [] (dd70 :: more)).cutAfter ctx layout ((cIt F v Rb [] (dd70 :: more)).frame σ) = .ok n := by
    simp only [Cursor.cutAfter, hrest]
    exact hn
  have hw : (Unroll.walk ctx layout (cIt F v Rb [] (dd70 :: more)) lib).run ((cIt F v Rb [] (dd70 :: more)).frame σ) =
      .ok ((cIt F v Rb [] (dd70 :: more)).frame σ, (cIt F v Rb [] (dd70 :: more)).rest) := by
    unfold Unroll.walk
    rw [if_neg (by rw [hcode]; show ¬ Macro.anyNestedList (Cursor.site []) _ = Bool.true; rw [hnest]; decide)]
    have hsig : (cIt F v Rb [] (dd70 :: more)).signals = [] := rfl
    have hpd : (cIt F v Rb [] (dd70 :: more)).pending = none := rfl
    simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hcode, hsig, hpd, hnest,
      Bool.false_eq_true, if_false, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond, stmtsFx]
    simp only [bind, Except.bind]
    rw [unitLocal_run (F := (cIt F v Rb [] (dd70 :: more)).frame σ) hR hv hi hH]
    simp only [hcut]
    rfl
  show ((Unroll.walk ctx layout (cIt F v Rb [] (dd70 :: more)) lib).run ((cIt F v Rb [] (dd70 :: more)).frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume (cIt F v Rb [] (dd70 :: more)) fr.2) fr.1).toOption.getD .finish = _
  rw [hw]
  simp only [bind, Except.bind]
  rw [Unroll.cutIn_rest, hcut]
  rfl

/-- CANDIDATE. **The generated launch, `DD:67` iteration `v` after the `DD:66` store** (CTA 0,
`tx < N`): `c67_next` on the thread's `Unroll.program`. With `genK23_cta0_dd66_lt` and
`q65_next_lt_store` this continues the CTA 0 run of round 7 past the `DD:66` store. The header
plan (`hp`), the hoisted `DD:68` read (`hG`), the scope rebuild (`hS`) and the `DD:68` cut (`hn`)
stay hypotheses. -/
theorem genK23_cta0_dd67 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (q : Cursor) (hq : q.signals = [])
    {g G : Expr.Frame} {B' : List Statement} {σ : DistState} {v : Nat} {vs : List Nat}
    {n : Next (Except String Cursor)}
    (hp : Unroll.dynPlan l68 `i ((c67 g (bx0 Bool.true).tail.tail).frame σ) = .ok (v :: vs))
    (hG : (stmtFx (genArgs N E C T r 0 tx).worker (stValue v68) (genLib plan N E C T r 0 tx)).run
      (Unroll.enter ((c67 g (bx0 Bool.true).tail.tail).frame σ) `i v) = .ok G)
    (hS : Unroll.scopeStop (genArgs N E C T r 0 tx).worker `i v
      { (c67 g (bx0 Bool.true).tail.tail).frame σ with memory := G.memory } G [st68] = .ok B')
    (hn : (Cursor.start G [] []).resolveSt (genAgent r 0 tx) st68Args = .ok n) :
    ∃ Rb p m cell, B' = Rb ++ [st68] ∧ Rb.all Unroll.replayable = Bool.true ∧
      ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (q66 q g)) σ =
        .emitGroup ⟨genAgent r 0 tx, .access .store p m, .store cell⟩ []
          (fun _ => .ok (cIt ((c67 g (bx0 Bool.true).tail.tail).frame σ) v Rb vs (bx0 Bool.true).tail.tail)) := by
  rw [q66_eq q g hq, genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]
  obtain ⟨Rb, p, m, cell, h1, h2, -, h4⟩ :=
    c67_next (layout := (genArgs N E C T r 0 tx).signalRegion) hp hG hS hn
  exact ⟨Rb, p, m, cell, h1, h2, h4⟩

/-- CANDIDATE. **The generated launch, `DD:67` iteration `v'` after iteration `v`** (`cIt_next`
on the thread's `Unroll.program`). -/
theorem genK23_dd68_next (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128)
    {F H G : Expr.Frame} {v v' : Nat} {Rb B' R : List Statement} {vs : List Nat}
    {σ : DistState} {n : Next (Except String Cursor)}
    (hR : Rb.all Unroll.replayable = Bool.true) (hv : v + 1 < 2^31) (hv' : v' + 1 < 2^31)
    (hi : F.fixed.contains `i = Bool.false)
    (hH : (stmtsFx (genArgs N E C T r 0 tx).worker Rb (genLib plan N E C T r 0 tx)).run
      (Unroll.enter ((cIt F v Rb (v' :: vs) R).frame σ) `i v) = .ok H)
    (hG : (stmtFx (genArgs N E C T r 0 tx).worker (stValue v68) (genLib plan N E C T r 0 tx)).run
      (Unroll.enter ((cIt F v Rb (v' :: vs) R).frame σ) `i v') = .ok G)
    (hS : Unroll.scopeStop (genArgs N E C T r 0 tx).worker `i v'
      { (cIt F v Rb (v' :: vs) R).frame σ with memory := G.memory } G [st68] = .ok B')
    (hn : (Cursor.start G [] []).resolveSt (genAgent r 0 tx) st68Args = .ok n) :
    ∃ Rb' p m cell, B' = Rb' ++ [st68] ∧ Rb'.all Unroll.replayable = Bool.true ∧
      ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (cIt F v Rb (v' :: vs) R)) σ =
        .emitGroup ⟨genAgent r 0 tx, .access .store p m, .store cell⟩ []
          (fun _ => .ok (cIt ((cIt F v Rb (v' :: vs) R).frame σ) v' Rb' vs R)) := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]
  obtain ⟨Rb', p, m, cell, h1, h2, -, h4⟩ :=
    cIt_next (layout := (genArgs N E C T r 0 tx).signalRegion) hR hv hv' hi hH hG hS hn
  exact ⟨Rb', p, m, cell, h1, h2, h4⟩

/-- CANDIDATE. **The generated launch, after the last `DD:67` iteration: the `DD:70` cut**
(`cIt_last` on the thread's `Unroll.program`). -/
theorem genK23_dd68_last (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128)
    {F H : Expr.Frame} {v : Nat} {Rb : List Statement} {σ : DistState}
    {n : Next (Except String Cursor)}
    (hR : Rb.all Unroll.replayable = Bool.true) (hv : v + 1 < 2^31) (hi : F.fixed.contains `i = Bool.false)
    (hH : (stmtsFx (genArgs N E C T r 0 tx).worker Rb (genLib plan N E C T r 0 tx)).run
      (Unroll.enter ((cIt F v Rb [] (bx0 Bool.true).tail.tail).frame σ) `i v) = .ok H)
    (hn : (Cursor.start F (bx0 Bool.true).tail.tail.tail []).resolveCut dd70 (genAgent r 0 tx)
      (genArgs N E C T r 0 tx).signalRegion = .ok n) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
      (.ok (cIt F v Rb [] (bx0 Bool.true).tail.tail)) σ = n := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]
  exact cIt_last (more := (bx0 Bool.true).tail.tail.tail) hR hv hi hH hn

/-- CANDIDATE. **`DD:70` for `tx < N`: first the word release.** On a cursor whose names are the
names after `DD:61` with one more binding in front (the hoisted value of `DD:66`; the `DD:67`
iterations keep the outer names), `T.barrier_blocks` resolves for thread `tx < N` of CTA 0 to the
release into word `barrier_signal[r]` of peer `tx` (#2804 F21: the releases come before the
arrival), a singleton group of the thread's own; the arrival `half true 0 (128 N) 2` is the
event after it (not proved here). -/
theorem dd70_word_lt {layout : Addr → Option Frontend.SignalRegion.Reading}
    {N E C A T r tx : Nat} (hr : r < N) (hN0 : 0 < N) (hlt : tx < N) (σ σ' σ'' : DistState)
    (x : Expr.Scalar) (more : List Statement) :
    (Cursor.start ⟨σ'', (MemCut.valueName, x) :: (q65 (factFrame N E C A T r tx σ none) σ').names,
        (q65 (factFrame N E C A T r tx σ none) σ').fixed, (q65 (factFrame N E C A T r tx σ none) σ').floats⟩
        more []).resolveCut dd70 (genAgent r 0 tx) layout =
      .ok (.emitGroup ⟨genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx, .noValue⟩ []
        fun _ => .ok ((Cursor.start ⟨σ'', (MemCut.valueName, x) :: (q65 (factFrame N E C A T r tx σ none) σ').names,
          (q65 (factFrame N E C A T r tx σ none) σ').fixed, (q65 (factFrame N E C A T r tx σ none) σ').floats⟩
          more []).wordNext dd70 `barrier_signal 0)) := by
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_word (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl)
      (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, hlt]; rfl)]
  rfl

open private Expr.read Expr.lookupView Expr.integer Expr.assign Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- CANDIDATE. **The hoisted `DD:66` read, discharged to a cell premise.** In a frame where
`num_tokens_per_rank` is rank `r`'s `[N]` view, `tx < N` is bound, and the hoisted name is free,
the `DD:66` hoist runs exactly when the cell `num_tokens_per_rank[tx]` of rank `r` holds an integer
`z`; it binds the int32 truncation of `z`. -/
theorem v66_run {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat} {z : Int}
    (hb : F.names.lookup `num_tokens_per_rank = some (.region (view r "num_tokens_per_rank" [N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int))) (hlt : tx < N)
    (hfix : MemCut.valueName ∉ F.fixed) (hold : F.names.lookup MemCut.valueName = none)
    (hz : (F.memory.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) :
    (stmtFx ctx (stValue v66) lib).run F =
      .ok { F with names := (MemCut.valueName, .integer (Int32.ofInt z).toInt) :: F.names } := by
  have he : Expr.eval F v66 = .ok (.integer (Int32.ofInt z).toInt) := by
    simp [v66, rd, Expr.eval, Expr.lookupView, hb, Expr.subscripts, ht, Expr.integer, Expr.Region.select,
      view, Expr.denseAxes, hlt, bind, Except.bind, pure, Except.pure]
    unfold Expr.read
    simp [hz, Expr.narrow, bind, Except.bind, pure, Except.pure]
  show Expr.step F (.assign (.variable MemCut.valueName) v66) = _
  rw [Expr.step, he]
  simp [Expr.assign, hfix, hold, bind, Except.bind, pure, Except.pure]

/-- The frame after the `DD:66` hoist on the chain: the names after `DD:61` with the hoisted
value in front. -/
def g66 (H : Expr.Frame) (σ' σ'' : DistState) (z : Int) : Expr.Frame :=
  { (q65 H σ').frame σ'' with
    names := (MemCut.valueName, .integer (Int32.ofInt z).toInt) :: ((q65 H σ').frame σ'').names }

/-- CANDIDATE. **`DD:66` without the hypothesis `hv`.** For a CTA 0 thread with `tx < N` of the
generated launch, if the cell `num_tokens_per_rank[tx]` of rank `r` holds an integer `z` in the
memory the segment reads (`hz`, a state premise), the next event after the `DD:61` return is the
`DD:66` `T.st` cut on `per_rank_buffer[rank, tx]`, resolved at `g66`. -/
theorem genK23_cta0_dd66_cell (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (σ σ' σ'' : DistState) {z : Int}
    (hz : (σ''.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q65 (factFrame N E C A T r tx σ none) σ')) σ'' =
      ((q66 (q65 (factFrame N E C A T r tx σ none) σ') (g66 (factFrame N E C A T r tx σ none) σ' σ'' z)).resolveSt
        (genAgent r 0 tx) st66Args).toOption.getD .finish :=
  genK23_cta0_dd66_lt plan env σ₀ hr htx hlt σ σ' σ''
    (v66_run (N := N) (r := r) (tx := tx) rfl rfl hlt (by show MemCut.valueName ∉ (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r; simp [wxs, WarpShuffle.bindings, WarpShuffle.exchangeName, WarpShuffle.occurrenceName, fixed0, tensors, MemCut.valueName]) rfl hz)


/-- CANDIDATE. **`DD:70` for `tx < N`: the arrival after the word release.** At the continuation
of `dd70_word_lt` (`DD:70` still at the head, one word released), the generated launch's next
event is the `T.barrier_blocks` arrival `half true 0 (128 N) 2`, a singleton group of the thread's
own: the site's only release is to peer `tx` (`Site.releases`), so none is left. -/
theorem genK23_dd70_arrive_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (σ σ' σ₂ σ₃ : DistState)
    (x : Expr.Scalar) (more : List Statement) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
      (.ok ((Cursor.start ⟨σ₂, (MemCut.valueName, x) :: (q65 (factFrame N E C A T r tx σ none) σ').names,
          (q65 (factFrame N E C A T r tx σ none) σ').fixed, (q65 (factFrame N E C A T r tx σ none) σ').floats⟩
          more []).wordNext dd70 `barrier_signal 0)) σ₃ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩ []
        (fun _ => .ok (((Cursor.start (((Cursor.start ⟨σ₂, (MemCut.valueName, x) ::
            (q65 (factFrame N E C A T r tx σ none) σ').names, (q65 (factFrame N E C A T r tx σ none) σ').fixed,
            (q65 (factFrame N E C A T r tx σ none) σ').floats⟩ more []).wordNext dd70 `barrier_signal 0).frame σ₃)
          more []).rendezvousNext dd70 `barrier_signal 2).withWords `barrier_signal 0)) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ₃,
    next_at_site σ₃ rfl (Cursor.site_rendezvousCall _ Bool.true `barrier_signal) rfl rfl,
    worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, BlocksCut.wordsOf, hlt, Cursor.start,
        Cursor.wordNext, Cursor.withWords, Cursor.frame])]
  rfl

/-! ### Round 9: the `DD:67` header plan, the hoisted `DD:68` read and the scope rebuild

`dynPlan68` is the header plan `hp` (`List.range (E / N)`). `v68_run` reduces the hoisted
`DD:68` read `hG` to a cell premise on `num_tokens_per_expert[tx * (E / N) + v]`, as `v66_run`
does for `DD:66`. `scope68` is the scope rebuild `hS`: the iteration rebinds only the hoisted
value, by the literal `rb68 w`, whose run `rb68_run` is also the per-iteration hypothesis `hH`.
The rebuild needs `w ≠ -2^31`: the replay of `-2^31` is `-(2^31)`, whose literal is outside
int32, so `Unroll.scopeStop` refuses it (a candidate completeness edge of the P5b walk: a
refusal, not an unsound step). `genK23_cta0_dd67_cell`, `genK23_dd68_next_cell` and
`genK23_dd68_last_lt` are the generated-launch steps of round 8 with these discharged; the last
also resolves the `DD:70` cut by `dd70_word_lt`. The `DD:66` and `DD:68` `T.st` cuts
(`resolveSt`) stay named hypotheses. -/

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlan68 {F : Expr.Frame} {k : Nat}
    (hk : F.names.lookup `num_local_experts = some (.integer (k : Int)))
    (hi : F.fixed.contains `i = Bool.false) :
    loopPlan F l68 = .ok ((List.range k).map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))]) := by
  have h0 : intBound F (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have h1 : intBound F (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hs : intBound F (.ident `num_local_experts) = .ok k := by
    simp [intBound, Expr.eval, hk, bind, Except.bind, pure, Except.pure]
  have hn : ¬ `i ∈ F.fixed := by simpa using hi
  have hfm : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
    intro l; induction l <;> simp_all
  simp [loopPlan, loopPlanWith, l68, h0, h1, hs, hn, hfm, bind, Except.bind, pure, Except.pure]

theorem natValues_range : ∀ (l : List Nat), (∀ v ∈ l, v + 1 < 2^31) →
    Unroll.natValues `i (l.map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))]) = some l
  | [], _ => rfl
  | v :: l, h => by
    have hv : ((v : Int) + 1) < 2147483648 := by have := h v (List.mem_cons_self ..); omega
    have ih := natValues_range l (fun w hw => h w (List.mem_cons_of_mem _ hw))
    simp [Unroll.natValues, hv, ih]

theorem dynPlan68 {F : Expr.Frame} {k : Nat}
    (hk : F.names.lookup `num_local_experts = some (.integer (k : Int))) (hk' : k < 2^31)
    (hi : F.fixed.contains `i = Bool.false) :
    Unroll.dynPlan l68 `i F = .ok (List.range k) :=
  dynPlan_of (loopPlan68 hk hi) hi (natValues_range _ fun v hv => by simp at hv; omega)

theorem lookup_i {n : Name} {s : Expr.Scalar} {l : List (Name × Expr.Scalar)} (h : (n == `i) = Bool.false) :
    List.lookup n ((`i, s) :: l) = List.lookup n l := by simp [List.lookup, h]

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
theorem binary_mul {fl : Option Expr.Floats} {a b : Int} (h1 : -2147483648 ≤ a * b) (h2 : a * b < 2147483648) :
    binary fl .mul (.integer a) (.integer b) = .ok (.integer (a * b)) := by
  simp [binary, intOf, signed, int32, h1, h2, pure, Except.pure, bind, Except.bind]

open private binary signed int32 intOf from VeriTile.TileLang.DSL.Expr in
theorem binary_add {fl : Option Expr.Floats} {a b : Int} (h1 : -2147483648 ≤ a + b) (h2 : a + b < 2147483648) :
    binary fl .add (.integer a) (.integer b) = .ok (.integer (a + b)) := by
  simp [binary, intOf, signed, int32, h1, h2, pure, Except.pure, bind, Except.bind]

open private binary from VeriTile.TileLang.DSL.Expr in
theorem eval_add {f : Expr.Frame} {x y : Value} :
    Expr.eval f (.binary .add x y) = (Expr.eval f x >>= fun a => Expr.eval f y >>= fun b => binary f.floats .add a b) := by
  rw [Expr.eval]
  all_goals (intro h; cases h)

open private binary from VeriTile.TileLang.DSL.Expr in
theorem eval_mul {f : Expr.Frame} {x y : Value} :
    Expr.eval f (.binary .mul x y) = (Expr.eval f x >>= fun a => Expr.eval f y >>= fun b => binary f.floats .mul a b) := by
  rw [Expr.eval]
  all_goals (intro h; cases h)

theorem idx68 {F : Expr.Frame} {tx k v : Nat}
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hk : F.names.lookup `num_local_experts = some (.integer (k : Int))) (h31 : tx * k + v < 2^31) :
    Expr.eval (Unroll.enter F `i v) (.binary .add (.binary .mul (.ident `tx) (.ident `num_local_experts)) (.ident `i)) =
      .ok (.integer ((tx * k + v : Nat) : Int)) := by
  have m1 : (-2147483648 : Int) ≤ (tx : Int) * k ∧ (tx : Int) * k < 2147483648 := by
    have : tx * k < 2147483648 := by omega
    have h0 : (0 : Int) ≤ (tx : Int) * k := by positivity
    exact ⟨by omega, by exact_mod_cast this⟩
  have m2 : (-2147483648 : Int) ≤ (tx : Int) * k + v ∧ (tx : Int) * k + v < 2147483648 := by
    have : tx * k + v < 2147483648 := by omega
    have h0 : (0 : Int) ≤ (tx : Int) * k := by positivity
    exact ⟨by omega, by exact_mod_cast this⟩
  have ht' : (Unroll.enter F `i v).names.lookup `tx = some (.integer (tx : Int)) :=
    (lookup_i (s := .integer (v : Int)) (l := F.names) rfl).trans ht
  have hk' : (Unroll.enter F `i v).names.lookup `num_local_experts = some (.integer (k : Int)) :=
    (lookup_i (s := .integer (v : Int)) (l := F.names) rfl).trans hk
  have hi' : (Unroll.enter F `i v).names.lookup `i = some (.integer (v : Int)) := by
    simp [Unroll.enter]
  rw [eval_add, eval_mul, eval_ident ht', eval_ident hk', eval_ident hi', ok_bind', ok_bind',
    binary_mul m1.1 m1.2, ok_bind', ok_bind', binary_add m2.1 m2.2]
  push_cast; rfl

open private Expr.read Expr.lookupView Expr.integer Expr.assign Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem v68_eval {F : Expr.Frame} {E r tx k v : Nat} {z : Int}
    (hb : F.names.lookup `num_tokens_per_expert = some (.region (view r "num_tokens_per_expert" [E])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hk : F.names.lookup `num_local_experts = some (.integer (k : Int)))
    (hlt : tx * k + v < E) (hE : E < 2^31)
    (hz : (F.memory.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * k + v⟩).readAs .int = some z) :
    Expr.eval (Unroll.enter F `i v) v68 = .ok (.integer (Int32.ofInt z).toInt) := by
  have hi := idx68 (v := v) ht hk (by omega)
  have hb' : (Unroll.enter F `i v).names.lookup `num_tokens_per_expert = some (.region (view r "num_tokens_per_expert" [E])) :=
    (lookup_i (s := .integer (v : Int)) (l := F.names) rfl).trans hb
  have hlt' : (tx : Int) * k + v < E := by exact_mod_cast hlt
  have hnn : (0 : Int) ≤ (tx : Int) * k + v := by positivity
  have htn : ((tx : Int) * k + v).toNat = tx * k + v := by
    have : (tx : Int) * k + v = ((tx * k + v : Nat) : Int) := by push_cast; rfl
    rw [this, Int.toNat_natCast]
  rw [v68, Expr.eval, Expr.subscripts, hi]
  simp [Expr.lookupView, hb', Expr.subscripts, Expr.integer, Expr.Region.select, view, Expr.denseAxes, hlt', hnn, htn,
    bind, Except.bind, pure, Except.pure]
  unfold Expr.read
  simp [Unroll.enter, hz, Expr.narrow, bind, Except.bind, pure, Except.pure]

open private Expr.read Expr.lookupView Expr.integer Expr.assign Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem v68_run {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {E r tx k v : Nat} {z w0 : Int}
    (hb : F.names.lookup `num_tokens_per_expert = some (.region (view r "num_tokens_per_expert" [E])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hk : F.names.lookup `num_local_experts = some (.integer (k : Int)))
    (hlt : tx * k + v < E) (hE : E < 2^31)
    (hfix : MemCut.valueName ∉ F.fixed) (hold : F.names.lookup MemCut.valueName = some (.integer w0))
    (hz : (F.memory.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * k + v⟩).readAs .int = some z) :
    (stmtFx ctx (stValue v68) lib).run (Unroll.enter F `i v) =
      .ok { Unroll.enter F `i v with
        names := (MemCut.valueName, .integer (Int32.ofInt z).toInt) :: (Unroll.enter F `i v).names } := by
  have he := v68_eval hb ht hk hlt hE hz
  have ho' := (lookup_i (s := .integer (v : Int)) (l := F.names) rfl).trans hold
  have hne : ¬ MemCut.valueName = `i := by simp [MemCut.valueName]
  show Expr.step (Unroll.enter F `i v) (.assign (.variable MemCut.valueName) v68) = _
  rw [Expr.step, he]
  simp [Expr.assign, hfix, hne, Unroll.enter, ho', bind, Except.bind, pure, Except.pure]

/-- The replay of the hoisted `DD:68` value `w` (`Unroll.replay?` on one integer binding). -/
def rb68 (w : Int) : Statement :=
  .assign (.variable MemCut.valueName) (if 0 ≤ w then .integer w.toNat else .neg (.integer w.natAbs))

theorem replay68 (w : Int) : Unroll.replay? [(MemCut.valueName, .integer w)] = some [rb68 w] := rfl

theorem rb68_replayable (w : Int) : Unroll.replayable (rb68 w) = Bool.true := by
  unfold rb68; split <;> rfl

open private negate int32 from VeriTile.TileLang.DSL.Expr in
theorem eval_rb68 {f : Expr.Frame} {w : Int} (hw1 : -2^31 < w) (hw2 : w < 2^31) :
    Expr.eval f (if 0 ≤ w then .integer w.toNat else .neg (.integer w.natAbs)) = .ok (.integer w) := by
  by_cases h0 : 0 ≤ w
  · rw [if_pos h0, eval_int (by omega), Int.toNat_of_nonneg h0]
  · rw [if_neg h0, Expr.eval, eval_int (by omega)]
    · have hn : -(w.natAbs : Int) = w := by omega
      have b1 : (-2147483648 : Int) ≤ -(w.natAbs : Int) := by omega
      have b2 : -(w.natAbs : Int) < 2147483648 := by omega
      have ha : |w| = -w := abs_of_neg (by omega)
      have c1 : -w ≤ 2147483648 := by omega
      have c2 : w < 2147483648 := by omega
      have c3 : -2147483648 ≤ w := by omega
      show (Except.ok _ >>= fun x => negate x) = _
      simp [negate, int32, ha, c2, c3, pure, Except.pure, bind, Except.bind]
    all_goals (intros; contradiction)

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
theorem rb68_run {ctx : Worker} {lib : Ops.Library} {H : Expr.Frame} {w w0 : Int}
    (hw1 : -2^31 < w) (hw2 : w < 2^31)
    (hfix : MemCut.valueName ∉ H.fixed) (hold : H.names.lookup MemCut.valueName = some (.integer w0)) :
    (stmtsFx ctx [rb68 w] lib).run H = .ok { H with names := (MemCut.valueName, .integer w) :: H.names } := by
  have he := eval_rb68 (f := H) hw1 hw2
  unfold rb68
  split
  · rename_i h0
    rw [if_pos h0] at he
    show Expr.step H (.assign (.variable MemCut.valueName) (.integer w.toNat)) >>= (stmtsFx ctx [] lib).run = _
    rw [Expr.step, he]
    simp [Expr.assign, hfix, hold, bind, Except.bind, pure, Except.pure]
    rfl
  · rename_i h0
    rw [if_neg h0] at he
    show Expr.step H (.assign (.variable MemCut.valueName) (.neg (.integer w.natAbs))) >>= (stmtsFx ctx [] lib).run = _
    rw [Expr.step, he]
    simp [Expr.assign, hfix, hold, bind, Except.bind, pure, Except.pure]
    rfl

theorem enter_fixed {F : Expr.Frame} {v : Nat} (hfix : MemCut.valueName ∉ F.fixed) :
    MemCut.valueName ∉ (Unroll.enter F `i v).fixed := by
  simp only [Unroll.enter, List.mem_cons, not_or]
  exact ⟨by simp [MemCut.valueName], hfix⟩

theorem scope68 {ctx : Worker} {F : Expr.Frame} {v : Nat} {w w0 : Int}
    (hw1 : -2^31 < w) (hw2 : w < 2^31)
    (hfix : MemCut.valueName ∉ F.fixed) (hold : F.names.lookup MemCut.valueName = some (.integer w0)) :
    Unroll.scopeStop ctx `i v F
      { Unroll.enter F `i v with names := (MemCut.valueName, .integer w) :: (Unroll.enter F `i v).names } [st68] =
      .ok [rb68 w, st68] := by
  have ht : ((MemCut.valueName, Expr.Scalar.integer w) :: (Unroll.enter F `i v).names).take
      (((MemCut.valueName, Expr.Scalar.integer w) :: (Unroll.enter F `i v).names).length - (F.names.length + 1)) =
      [(MemCut.valueName, .integer w)] := by
    simp [Unroll.enter]
  unfold Unroll.scopeStop
  dsimp only
  rw [ht, replay68]
  dsimp only
  rw [if_pos (by simp [rb68_replayable]), rb68_run hw1 hw2 (enter_fixed (v := v) hfix)
    ((lookup_i (s := .integer (v : Int)) (l := F.names) rfl).trans hold)]
  dsimp only
  rw [if_pos ⟨rfl, rfl, rfl⟩]
  rfl

/-- The frame of the `DD:67` iterations: the names after the `DD:66` hoist (`g66`), in state `σ`. -/
def F67 (H : Expr.Frame) (σ' σ'' : DistState) (z : Int) (σ : DistState) : Expr.Frame :=
  ⟨σ, (g66 H σ' σ'' z).names, (g66 H σ' σ'' z).fixed, (g66 H σ' σ'' z).floats⟩

/-- The frame of iteration `v` after its hoisted `DD:68` read of `z`. -/
def G68 (F : Expr.Frame) (v : Nat) (z : Int) : Expr.Frame :=
  { Unroll.enter F `i v with names := (MemCut.valueName, .integer (Int32.ofInt z).toInt) :: (Unroll.enter F `i v).names }

theorem F67_facts (N E C A T r tx : Nat) (σ σ' σ'' σ₁ : DistState) (z : Int) :
    let F := F67 (factFrame N E C A T r tx σ none) σ' σ'' z σ₁
    F.names.lookup `num_tokens_per_expert = some (.region (view r "num_tokens_per_expert" [E])) ∧
    F.names.lookup `tx = some (.integer (tx : Int)) ∧
    F.names.lookup `num_local_experts = some (.integer ((E / N : Nat) : Int)) ∧
    F.names.lookup MemCut.valueName = some (.integer (Int32.ofInt z).toInt) ∧
    MemCut.valueName ∉ F.fixed ∧ F.fixed.contains `i = Bool.false := by
  refine ⟨rfl, rfl, rfl, rfl, ?_, ?_⟩
  · show MemCut.valueName ∉ (wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r; simp [wxs, WarpShuffle.bindings, WarpShuffle.exchangeName, WarpShuffle.occurrenceName, fixed0, tensors, MemCut.valueName]
  · show ((wxs r 0 tx).map Prod.fst ++ fixed0 N E C T r).contains `i = Bool.false; simp [wxs, WarpShuffle.bindings, WarpShuffle.exchangeName, WarpShuffle.occurrenceName, fixed0, tensors]

theorem idx_lt {N E tx v : Nat} (hlt : tx < N) (hv : v < E / N) : tx * (E / N) + v < E := by
  have h1 : tx * (E / N) + v < (tx + 1) * (E / N) := by rw [Nat.succ_mul]; omega
  have h2 : (tx + 1) * (E / N) ≤ N * (E / N) := Nat.mul_le_mul_right _ hlt
  have h3 : N * (E / N) ≤ E := by rw [Nat.mul_comm]; exact Nat.div_mul_le_self E N
  omega

theorem range_cons {k : Nat} (hk : 0 < k) : List.range k = 0 :: (List.range k).tail := by
  obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
  rw [List.range_succ_eq_map]; rfl

/-- CANDIDATE. **`DD:67`, the first iteration, with `hp`, `hG` and `hS` discharged** (CTA 0,
`tx < N`, `N ≤ E`). -/
theorem genK23_cta0_dd67_cell (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hNE : N ≤ E) (hE : E < 2^31)
    (q : Cursor) (hq : q.signals = []) (σ σ' σ'' σ₁ : DistState) {z66 z : Int}
    (hz : (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z)
    (hw : -2^31 < (Int32.ofInt z).toInt) {n : Next (Except String Cursor)}
    (hn : (Cursor.start (G68 (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σ₁) 0 z) [] []).resolveSt
      (genAgent r 0 tx) st68Args = .ok n) :
    ∃ p m cell,
      ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
          (.ok (q66 q (g66 (factFrame N E C A T r tx σ none) σ' σ'' z66))) σ₁ =
        .emitGroup ⟨genAgent r 0 tx, .access .store p m, .store cell⟩ []
          (fun _ => .ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σ₁) 0
            [rb68 (Int32.ofInt z).toInt] (List.range (E / N)).tail (bx0 Bool.true).tail.tail)) := by
  obtain ⟨hb, ht, hk, ho, hf, hi⟩ := F67_facts N E C A T r tx σ σ' σ'' σ₁ z66
  have hN0 : 0 < N := by omega
  have hk0 : 0 < E / N := Nat.div_pos hNE hN0
  have hk' : E / N < 2^31 := lt_of_le_of_lt (Nat.div_le_self E N) hE
  have hp := dynPlan68 hk hk' hi
  rw [range_cons hk0] at hp
  have hG := v68_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    hb ht hk (idx_lt hlt hk0) hE hf ho hz
  have hS := scope68 (ctx := (genArgs N E C T r 0 tx).worker) (v := 0) hw (Int32.toInt_lt _) hf ho
  obtain ⟨Rb, p, m, cell, h1, -, h3⟩ :=
    genK23_cta0_dd67 plan env σ₀ hr htx q hq (g := g66 (factFrame N E C A T r tx σ none) σ' σ'' z66)
      (σ := σ₁) hp hG hS hn
  have hRb : Rb = [rb68 (Int32.ofInt z).toInt] :=
    List.append_cancel_right (h1.symm.trans (rfl : _ = [rb68 (Int32.ofInt z).toInt] ++ [st68]))
  subst hRb
  exact ⟨p, m, cell, h3⟩

/-- CANDIDATE. **After the last `DD:67` iteration, `tx < N`: the `DD:70` word release**, with
`hH` and the `DD:70` cut discharged (`cIt_last` and `dd70_word_lt`); `genK23_dd70_arrive_lt`
gives the arrival after it. -/
theorem genK23_dd68_last_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' σa σ₁ : DistState) {z66 w : Int} {v : Nat}
    (hv : v < E / N) (hw0 : -2^31 < w) (hw1 : w < 2^31) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] [] (bx0 Bool.true).tail.tail)) σ₁ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx, .noValue⟩ []
        fun _ => .ok ((Cursor.start (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa)
          (bx0 Bool.true).tail.tail.tail []).wordNext dd70 `barrier_signal 0) := by
  obtain ⟨-, -, -, ho, hf, hi⟩ := F67_facts N E C A T r tx σ σ' σ'' σa z66
  have hk' : E / N < 2^31 := lt_of_le_of_lt (Nat.div_le_self E N) hE
  exact genK23_dd68_last plan env σ₀ hr htx (by simp [rb68_replayable]) (by omega) hi
    (rb68_run hw0 hw1 (enter_fixed (v := v) hf) ((lookup_i (s := .integer (v : Int)) (l := _) rfl).trans ho))
    (dd70_word_lt hr (by omega) hlt σ σ' σa (.integer (Int32.ofInt z66).toInt) _)

/-! ### Rounds 9 and 10, with #2958 (P15): the `DD:66` and `DD:68` store cuts

`st66_ok` and `genK23_dd66_next` are the P15 writer's probe (`Cursor.resolveSt_dstPe_eq`):
the `DD:66` cut is one plain store of the int32 truncation of `z` into `per_rank_buffer[r, tx]`
of peer `tx`. `st68_ok` is the same call for `DD:68` in iteration `v`'s scope, into
`per_expert_buffer[r, v]` of peer `tx`; `genK23_cta0_dd67_st` (iteration 0) and `genK23_dd68_next_cell`
(iteration `v'` after `v`, round 10) are the iteration steps with that cut discharged. -/

theorem st66_ok {N E C A T r tx : Nat} (hr : r < N) (hlt : tx < N) (σ σ' σ'' : DistState) (z : Int) :
    (q66 (q65 (factFrame N E C A T r tx σ none) σ') (g66 (factFrame N E C A T r tx σ none) σ' σ'' z)).resolveSt
        (genAgent r 0 tx) st66Args =
      .ok (.emitGroup ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
          .store (.of .int (Int32.ofInt z).toInt)⟩ [] fun _ =>
            .ok (q66 (q65 (factFrame N E C A T r tx σ none) σ') (g66 (factFrame N E C A T r tx σ none) σ' σ'' z))) := by
  have hm := Cursor.memCell_eq
    (q := q66 (q65 (factFrame N E C A T r tx σ none) σ') (g66 (factFrame N E C A T r tx σ none) σ' σ'' z))
    (n := `per_rank_buffer) (cs := [.atIndex (.ident `rank), .atIndex (.ident `tx)]) (by simp) rfl rfl
    (Cursor.subscripts_ident rfl (Cursor.subscripts_ident rfl (Cursor.subscripts_nil _)))
    (Cursor.select_dense2 (N := N) (M := N) rfl (by omega) (by omega) (by omega) (by omega)) rfl rfl rfl
  have hp := Cursor.peer_some_eq (a := genAgent r 0 tx)
    (names := (q66 (q65 (factFrame N E C A T r tx σ none) σ') (g66 (factFrame N E C A T r tx σ none) σ' σ'' z)).names)
    (p := {(view r "per_rank_buffer" [N, N]).base with
      offset := (view r "per_rank_buffer" [N, N]).base.offset + (r : Int).toNat * N + (tx : Int).toNat})
    (Cursor.ranksOf_eq rfl (by omega)) hlt rfl
  have hs := Cursor.resolveSt_dstPe_eq (a := genAgent r 0 tx) (value := .ident MemCut.valueName) hm
    (Cursor.peArg_ident (x := `tx) rfl rfl) hp rfl rfl (eval_ident rfl)
    (Cursor.storeCell_integer (Int32.le_toInt (Int32.ofInt z)) (Int32.toInt_lt (Int32.ofInt z)))
  refine (show st66Args = [.pos (.index `per_rank_buffer [.atIndex (.ident `rank), .atIndex (.ident `tx)]),
    .pos (.ident MemCut.valueName), .keyword `dst_pe (.ident `tx)] from rfl) ▸ hs.trans ?_
  simp [view]

/-- CANDIDATE. **`DD:66` from the cell premise alone** (CTA 0, `tx < N`; #2958 P15): the next
event after the `DD:61` return is one plain store of the int32 truncation of
`num_tokens_per_rank[tx]` into `per_rank_buffer[r, tx]` of peer `tx`. -/
theorem genK23_dd66_next (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (σ σ' σ'' : DistState) {z : Int}
    (hz : (σ''.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q65 (factFrame N E C A T r tx σ none) σ')) σ'' =
      .emitGroup ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
          .store (.of .int (Int32.ofInt z).toInt)⟩ [] fun _ =>
            .ok (q66 (q65 (factFrame N E C A T r tx σ none) σ') (g66 (factFrame N E C A T r tx σ none) σ' σ'' z)) := by
  rw [genK23_cta0_dd66_cell plan env σ₀ hr htx hlt σ σ' σ'' hz, st66_ok hr hlt]
  rfl

theorem st68_ok {N E C A T r tx : Nat} (hr : r < N) (hlt : tx < N) {v : Nat} (hv : v < E / N)
    (σ σ' σ'' σ₁ : DistState) (z66 z : Int) :
    (Cursor.start (G68 (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σ₁) v z) [] []).resolveSt
        (genAgent r 0 tx) st68Args =
      .ok (.emitGroup ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩ .plain,
          .store (.of .int (Int32.ofInt z).toInt)⟩ [] fun _ =>
            .ok (Cursor.start (G68 (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σ₁) v z) [] [])) := by
  have hm := Cursor.memCell_eq
    (q := Cursor.start (G68 (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σ₁) v z) [] [])
    (n := `per_expert_buffer) (cs := [.atIndex (.ident `rank), .atIndex (.ident `i)]) (by simp) rfl rfl
    (Cursor.subscripts_ident rfl (Cursor.subscripts_ident rfl (Cursor.subscripts_nil _)))
    (Cursor.select_dense2 (N := N) (M := E / N) rfl (by omega) (by omega) (by omega) (by omega)) rfl rfl rfl
  have hp := Cursor.peer_some_eq (a := genAgent r 0 tx)
    (names := (Cursor.start (G68 (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σ₁) v z) [] []).names)
    (p := {(view r "per_expert_buffer" [N, E / N]).base with
      offset := (view r "per_expert_buffer" [N, E / N]).base.offset + (r : Int).toNat * (E / N) + (v : Int).toNat})
    (Cursor.ranksOf_eq rfl (by omega)) hlt rfl
  have hs := Cursor.resolveSt_dstPe_eq (a := genAgent r 0 tx) (value := .ident MemCut.valueName) hm
    (Cursor.peArg_ident (x := `tx) rfl rfl) hp rfl rfl (eval_ident rfl)
    (Cursor.storeCell_integer (Int32.le_toInt (Int32.ofInt z)) (Int32.toInt_lt (Int32.ofInt z)))
  refine (show st68Args = [.pos (.index `per_expert_buffer [.atIndex (.ident `rank), .atIndex (.ident `i)]),
    .pos (.ident MemCut.valueName), .keyword `dst_pe (.ident `tx)] from rfl) ▸ hs.trans ?_
  simp [view]

/-- CANDIDATE. **`DD:67`, iteration `v'` after iteration `v`, with `hH`, `hG`, `hS` and the
`DD:68` cut discharged** (CTA 0, `tx < N`; the cut by `st68_ok`, #2958 P15): the next event is
one plain store of the int32 truncation of `num_tokens_per_expert[tx * (E / N) + v']` into
`per_expert_buffer[r, v']` of peer `tx`. -/
theorem genK23_dd68_next_cell (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' σa σ₁ : DistState) {z66 w z : Int} {v v' : Nat} {vs : List Nat} {R : List Statement}
    (hv : v < E / N) (hv' : v' < E / N) (hw0 : -2^31 < w) (hw1 : w < 2^31)
    (hz : (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v'⟩).readAs .int = some z)
    (hw : -2^31 < (Int32.ofInt z).toInt) :
      ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
          (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] (v' :: vs) R)) σ₁ =
        .emitGroup ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + v'⟩ .plain,
            .store (.of .int (Int32.ofInt z).toInt)⟩ []
          (fun _ => .ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σ₁) v'
            [rb68 (Int32.ofInt z).toInt] vs R)) := by
  obtain ⟨hb, ht, hk, ho, hf, hi⟩ := F67_facts N E C A T r tx σ σ' σ'' σ₁ z66
  have hk' : E / N < 2^31 := lt_of_le_of_lt (Nat.div_le_self E N) hE
  have hG := v68_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    hb ht hk (idx_lt hlt hv') hE hf ho hz
  have hS := scope68 (ctx := (genArgs N E C T r 0 tx).worker) (v := v') hw (Int32.toInt_lt _) hf ho
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]
  obtain ⟨Rb, p, m, cell, h1, -, hn, h4⟩ :=
    cIt_next (layout := (genArgs N E C T r 0 tx).signalRegion)
      (F := F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) (σ := σ₁)
      (by simp [rb68_replayable]) (by omega) (by omega) hi
      (rb68_run hw0 hw1 (enter_fixed (v := v) hf) ((lookup_i (s := .integer (v : Int)) (l := _) rfl).trans ho))
      hG hS (st68_ok hr hlt hv' σ σ' σ'' σ₁ z66 z)
  have hRb : Rb = [rb68 (Int32.ofInt z).toInt] :=
    List.append_cancel_right (h1.symm.trans (rfl : _ = [rb68 (Int32.ofInt z).toInt] ++ [st68]))
  subst hRb
  rw [h4]
  cases hn
  rfl

/-- CANDIDATE. **`DD:67`, iteration 0, with the `DD:68` cut discharged** (#2958 P15): the next
event is one plain store of the int32 truncation of `num_tokens_per_expert[tx * (E / N)]` into
`per_expert_buffer[r, 0]` of peer `tx`. -/
theorem genK23_cta0_dd67_st (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hNE : N ≤ E) (hE : E < 2^31)
    (q : Cursor) (hq : q.signals = []) (σ σ' σ'' σ₁ : DistState) {z66 z : Int}
    (hz : (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z)
    (hw : -2^31 < (Int32.ofInt z).toInt) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q66 q (g66 (factFrame N E C A T r tx σ none) σ' σ'' z66))) σ₁ =
      .emitGroup ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + 0⟩ .plain,
          .store (.of .int (Int32.ofInt z).toInt)⟩ []
        (fun _ => .ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σ₁) 0
          [rb68 (Int32.ofInt z).toInt] (List.range (E / N)).tail (bx0 Bool.true).tail.tail)) := by
  obtain ⟨hb, ht, hk, ho, hf, hi⟩ := F67_facts N E C A T r tx σ σ' σ'' σ₁ z66
  have hk0 : 0 < E / N := Nat.div_pos hNE (by omega)
  have hp := dynPlan68 hk (lt_of_le_of_lt (Nat.div_le_self E N) hE) hi
  rw [range_cons hk0] at hp
  have hG := v68_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    hb ht hk (idx_lt hlt hk0) hE hf ho hz
  have hS := scope68 (ctx := (genArgs N E C T r 0 tx).worker) (v := 0) hw (Int32.toInt_lt _) hf ho
  rw [q66_eq q _ hq, genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]
  obtain ⟨Rb, p, m, cell, h1, _, hn, h4⟩ :=
    c67_next (layout := (genArgs N E C T r 0 tx).signalRegion) (R := (bx0 Bool.true).tail.tail)
      (g := g66 (factFrame N E C A T r tx σ none) σ' σ'' z66) (σ := σ₁) hp hG hS
      (st68_ok hr hlt hk0 σ σ' σ'' σ₁ z66 z)
  have hRb : Rb = [rb68 (Int32.ofInt z).toInt] :=
    List.append_cancel_right (h1.symm.trans (rfl : _ = [rb68 (Int32.ofInt z).toInt] ++ [st68]))
  subst hRb
  rw [h4]
  cases hn
  rfl


#axiomsClean loop68_eq
#axiomsClean loopForm68
#axiomsClean dynamic_loop68
#axiomsClean stop_loop68
#axiomsClean walkS_dyn68
#axiomsClean anyNestedList_replayable
#axiomsClean dropWhile_replayable
#axiomsClean walkS_unitLocal
#axiomsClean unitLocal_run
#axiomsClean dynamic_unit68
#axiomsClean stop_unit68
#axiomsClean dynPlan_of
#axiomsClean natValues_one
#axiomsClean loopPlan_unit68
#axiomsClean dynPlan_unit68
#axiomsClean cIt_next
#axiomsClean cIt_last
#axiomsClean st68_eq
#axiomsClean q66_eq
#axiomsClean c67_next
#axiomsClean genK23_cta0_dd67
#axiomsClean genK23_dd68_next
#axiomsClean genK23_dd68_last
#axiomsClean dd70_word_lt
#axiomsClean v66_run
#axiomsClean genK23_cta0_dd66_cell
#axiomsClean genK23_dd70_arrive_lt
#print axioms loop68_eq
#print axioms loopForm68
#print axioms dynamic_loop68
#print axioms stop_loop68
#print axioms walkS_dyn68
#print axioms anyNestedList_replayable
#print axioms dropWhile_replayable
#print axioms walkS_unitLocal
#print axioms unitLocal_run
#print axioms dynamic_unit68
#print axioms stop_unit68
#print axioms dynPlan_of
#print axioms natValues_one
#print axioms loopPlan_unit68
#print axioms dynPlan_unit68
#print axioms cIt_next
#print axioms cIt_last
#print axioms st68_eq
#print axioms q66_eq
#print axioms c67_next
#print axioms genK23_cta0_dd67
#print axioms genK23_dd68_next
#print axioms genK23_dd68_last
#print axioms dd70_word_lt
#print axioms v66_run
#print axioms genK23_cta0_dd66_cell
#print axioms genK23_dd70_arrive_lt
#axiomsClean loopPlan68
#axiomsClean natValues_range
#axiomsClean dynPlan68
#axiomsClean lookup_i
#axiomsClean binary_mul
#axiomsClean binary_add
#axiomsClean eval_add
#axiomsClean eval_mul
#axiomsClean idx68
#axiomsClean v68_eval
#axiomsClean v68_run
#axiomsClean replay68
#axiomsClean rb68_replayable
#axiomsClean eval_rb68
#axiomsClean rb68_run
#axiomsClean enter_fixed
#axiomsClean scope68
#axiomsClean F67_facts
#axiomsClean idx_lt
#axiomsClean range_cons
#axiomsClean genK23_cta0_dd67_cell
#axiomsClean genK23_dd68_next_cell
#axiomsClean genK23_dd68_last_lt
#print axioms loopPlan68
#print axioms natValues_range
#print axioms dynPlan68
#print axioms lookup_i
#print axioms binary_mul
#print axioms binary_add
#print axioms eval_add
#print axioms eval_mul
#print axioms idx68
#print axioms v68_eval
#print axioms v68_run
#print axioms replay68
#print axioms rb68_replayable
#print axioms eval_rb68
#print axioms rb68_run
#print axioms enter_fixed
#print axioms scope68
#print axioms F67_facts
#print axioms idx_lt
#print axioms range_cons
#print axioms genK23_cta0_dd67_cell
#print axioms genK23_dd68_next_cell
#print axioms genK23_dd68_last_lt
#axiomsClean st66_ok
#axiomsClean genK23_dd66_next
#axiomsClean st68_ok
#axiomsClean genK23_cta0_dd67_st
#print axioms st66_ok
#print axioms genK23_dd66_next
#print axioms st68_ok
#print axioms genK23_cta0_dd67_st

/-! ## Round 11: the CTA 0 chain as one run, and the `bx ≥ 1` arm -/

/-- Round 11. **A run of one thread's own events.** At each state of the list, the program's next
event at the current cursor is a singleton group whose member is the thread's own, and the run
continues at its continuation, whatever values the group reads. -/
inductive OwnPath (l : Launch (Except String Cursor)) (a : Agent) :
    Except String Cursor → List (DistState × Emission) → Except String Cursor → Prop
  | nil (pc : Except String Cursor) : OwnPath l a pc [] pc
  | cons {pc pc' pc'' : Except String Cursor} {σ : DistState} {e : Emission}
      {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} {rest : List (DistState × Emission)}
      (h : (l.program a).next pc σ = .emitGroup e [] k) (hk : ∀ vs, k vs = pc') (he : e.actor = a)
      (tail : OwnPath l a pc' rest pc'') : OwnPath l a pc ((σ, e) :: rest) pc''

theorem OwnPath.append {l : Launch (Except String Cursor)} {a : Agent} {pc pc' pc'' : Except String Cursor}
    {xs ys : List (DistState × Emission)} (h1 : OwnPath l a pc xs pc') (h2 : OwnPath l a pc' ys pc'') :
    OwnPath l a pc (xs ++ ys) pc'' := by
  induction h1 with
  | nil => exact h2
  | cons h hk he _ ih => exact .cons h hk he (ih h2)

/-- The `DD:68` store event of iteration `v`, with the value `z` read. -/
def st68Ev (N E r tx v : Nat) (z : Int) : Emission :=
  ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩ .plain,
    .store (.of .int (Int32.ofInt z).toInt)⟩

/-- Round 11. **The `DD:67` iterations after the first, as one run** (CTA 0, `tx < N`): from the
cursor after iteration `v`'s store, the iterations `vs` emit their `DD:68` stores, iteration `v'`
at state `σi v'` with the value `zs v'` its cell holds, and the run ends after the last iteration's
store with no iteration left. -/
theorem genK23_dd68_iters (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) (σi : Nat → DistState) (zs : Nat → Int) {R : List Statement}
    (hz : ∀ v < E / N, ((σi v).cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some (zs v))
    (hw : ∀ v < E / N, -2^31 < (Int32.ofInt (zs v)).toInt) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      ∃ vl wl σl, vl < E / N ∧ -2^31 < wl ∧ wl < 2^31 ∧
        OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
          (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
          (vs.map fun v' => (σi v', st68Ev N E r tx v' (zs v')))
          (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R))
  | [], v, w, σa, hv, hw0, hw1, _ => ⟨v, w, σa, hv, hw0, hw1, .nil _⟩
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    obtain ⟨vl, wl, σl, h1, h2, h3, hp⟩ :=
      genK23_dd68_iters plan env σ₀ hr htx hlt hE σ σ' σ'' z66 σi zs hz hw vs v'
        (Int32.ofInt (zs v')).toInt (σi v') hv' (hw v' hv') (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))
    exact ⟨vl, wl, σl, h1, h2, h3, .cons (genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ''
      σa (σi v') hv hv' hw0 hw1 (hz v' hv') (hw v' hv')) (fun _ => rfl) rfl hp⟩

/-- Round 11. The `DD:70` word release and arrival events of thread `tx < N` of CTA 0. -/
def rel70Ev (N r tx : Nat) : Emission :=
  ⟨genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx, .noValue⟩

def arr70Ev (N r tx : Nat) : Emission := ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2, .noValue⟩

/-- CANDIDATE (round 11, #2961 P14). **CTA 0, `tx < N`: the generated launch from its start
cursor to the `DD:70` arrival, as one run of the thread's own events.** At states `σ`, `σ'`,
`σ''`, `σi v` (one per `DD:67` iteration `v < E / N`), `σr` and `σa`, the events are, in order:
the `DD:61` arrival and return, the `DD:66` store, the `DD:68` store of every iteration, the
`DD:70` word release into `barrier_signal[r]` of peer `tx`, and the `DD:70` arrival. The only
hypotheses are the named input premise `K23Sizes`, `N ≤ E`, the cell premises (`hz66`, `hz`: the
cells read hold integers) and `-2^31 < w` on each truncated `DD:68` value (`hw`). This composes
`genK23_cta0_chain`, `genK23_dd66_next`, `genK23_cta0_dd67_st`, `genK23_dd68_iters`,
`genK23_dd68_last_lt` and `genK23_dd70_arrive_lt`. -/
theorem genK23_cta0_run_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' σr σa : DistState) (σi : Nat → DistState) {z66 : Int} (zs : Nat → Int)
    (hz66 : (σ''.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z66)
    (hz : ∀ v < E / N, ((σi v).cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some (zs v))
    (hw : ∀ v < E / N, -2^31 < (Int32.ofInt (zs v)).toInt) :
    ∃ pc', OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      ([(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
        (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
        (σ'', ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
          .store (.of .int (Int32.ofInt z66).toInt)⟩)] ++
       (List.range (E / N)).map (fun v => (σi v, st68Ev N E r tx v (zs v))) ++
       [(σr, rel70Ev N r tx), (σa, arr70Ev N r tx)]) pc' := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  obtain ⟨h1, h2, -⟩ := genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ''
  have h3 := genK23_dd66_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ'' hz66
  have h4 := genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
    (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' (σi 0) (hz 0 hk0) (hw 0 hk0)
  obtain ⟨vl, wl, σl, hvl, hwl0, hwl1, hp⟩ :=
    genK23_dd68_iters plan env σ₀ (C := C) (A := A) (T := T) (R := (bx0 Bool.true).tail.tail) hr htx hlt hE
      σ σ' σ'' z66 σi zs hz hw (List.range (E / N)).tail 0 (Int32.ofInt (zs 0)).toInt (σi 0) hk0
      (hw 0 hk0) (Int32.toInt_lt _)
      (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr hvl hwl0 hwl1
    (z66 := z66)
  have h6 := genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  rw [range_cons hk0, List.map_cons]
  exact ⟨_, .cons h1 (fun _ => rfl) rfl (.cons h2 (fun _ => rfl) rfl (.cons h3 (fun _ => rfl) rfl
    (.cons h4 (fun _ => rfl) rfl (OwnPath.append hp
      (.cons h5 (fun _ => rfl) rfl (.cons h6 (fun _ => rfl) rfl (.nil _)))))))⟩

/-- CANDIDATE (round 11). **CTA 0, `tx ≥ N`: from the start cursor to the `DD:70` arrival, as one
run** (`genK23_cta0_dd70_ge`), under `K23Sizes` only. -/
theorem genK23_cta0_run_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' : DistState) :
    ∃ pc', OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx)] pc' := by
  obtain ⟨h1, h2, h3⟩ := genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  exact ⟨_, .cons h1 (fun _ => rfl) rfl (.cons h2 (fun _ => rfl) rfl (.cons h3 (fun _ => rfl) rfl (.nil _)))⟩

/-- `DD:110`, the lane loop body of a CTA `bx ≥ 1`: `cnt[0] += is_token_in_rank[i, dst_rank]`. -/
def dd110 : Statement := .update (wr `cnt [vz 0]) .add (rd `is_token_in_rank [vi `i, vi `dst_rank])

/-- The lane loop `DD:109`–`DD:110`. -/
def lane110 : Statement :=
  .loop [`i] `T.serial [.pos (bin .add (vi `token_start_idx) (vi `lane_id)), .pos (vi `token_end_idx),
    .pos (vz 32)] [dd110]

/-- The lane loop is statement 5 of the rewritten channel loop `chanLoopW`. -/
theorem chanLoopW_dd110 : ∃ bs it args body, chanLoopW = .loop bs it args body ∧ body[5]? = some lane110 :=
  ⟨_, _, _, _, rfl, rfl⟩

open private assign binary from VeriTile.TileLang.DSL.Expr in
/-- CANDIDATE, refusal witness (round 11). **`DD:110` is refused when it runs**: `cnt` is an int32
`alloc_var` cell and `is_token_in_rank` a bool tensor (`tensors`), and `Expr.step` adds an integer
and a boolean only through `binary`, which refuses the pair. In the source the bool is promoted to
int32 (TVM `BinaryOpMatchTypes`); no front-end step reads that promotion. This is the next refusal
of the CTAs `bx ≥ 1` after #2961 (inventory row K23.7 of #2804). That the walk of such a thread
reaches `DD:110` (through `DD:100`–`DD:109`) is not proved here. -/
theorem dd110_refused {g : Expr.Frame} {x : Int} {b : Bool}
    (hc : Expr.eval g (.index `cnt [.atIndex (.integer 0)]) = .ok (.integer x))
    (hb : Expr.eval g (.index `is_token_in_rank [.atIndex (.ident `i), .atIndex (.ident `dst_rank)]) =
      .ok (.boolean b)) :
    Expr.step g dd110 = .error "incompatible scalar operands" := by
  have e : Expr.step g dd110 = (do
      let old ← Expr.eval g (.index `cnt [.atIndex (.integer 0)])
      assign g (.index `cnt [.atIndex (.integer 0)]) (← binary g.floats .add old
        (← Expr.eval g (.index `is_token_in_rank [.atIndex (.ident `i), .atIndex (.ident `dst_rank)])))) := rfl
  rw [e, hc, hb]
  rfl

#axiomsClean rewrite_genBody
#axiomsClean genArgs_lin
#axiomsClean generatedStart_ok
#axiomsClean occ0_step
#axiomsClean eval_zero
#axiomsClean subs_zero
#axiomsClean lookup_occ
#axiomsClean lower_k23BrW
#axiomsClean lower_occ0
#axiomsClean occStart_eq
#axiomsClean genK23_loweredW_eq
#axiomsClean factsL_tid_plainW
#axiomsClean start_hidesW
#axiomsClean occ0_run
#axiomsClean k23BrOf_nested
#axiomsClean genK23_start
#axiomsClean genK23_start_sym
#axiomsClean genK23_start_some
#axiomsClean genK23_start_shape
#axiomsClean genK23_start_scoped
#axiomsClean genK23_start_eq
#axiomsClean genK23_unrollStarts
#axiomsClean walk_start_dd61
#axiomsClean next_start_dd61
#axiomsClean start_dd61_single
#axiomsClean cta0_next_dd61
#axiomsClean genK23_facts_run_occ
#axiomsClean genK23_facts_run
#axiomsClean genK23_cta0_chain
#axiomsClean genK23_cta0_dd70_ge
#axiomsClean OwnPath.append
#axiomsClean genK23_dd68_iters
#axiomsClean genK23_cta0_run_lt
#axiomsClean genK23_cta0_run_ge
#axiomsClean chanLoopW_dd110
#axiomsClean dd110_refused
#print axioms rewrite_genBody
#print axioms generatedStart_ok
#print axioms occ0_step
#print axioms genK23_start
#print axioms genK23_start_eq
#print axioms genK23_start_scoped
#print axioms genK23_unrollStarts
#print axioms genK23_facts_run
#print axioms genK23_cta0_chain
#print axioms genK23_dd68_iters
#print axioms genK23_cta0_run_lt
#print axioms genK23_cta0_run_ge
#print axioms dd110_refused

/-! ## Round 12: the `DD:70` return, and the roster discipline of CTA 0 traces -/

/-- The cursor after the `DD:70` arrival of a CTA 0 thread with `tx < N`
(the continuation of `genK23_dd70_arrive_lt`). -/
def q70lt (H : Expr.Frame) (σ' σ₂ σ₃ : DistState) (x : Expr.Scalar) : Cursor :=
  ((Cursor.start (((Cursor.start ⟨σ₂, (MemCut.valueName, x) :: (q65 H σ').names, (q65 H σ').fixed,
      (q65 H σ').floats⟩ (bx0 Bool.true).tail.tail.tail []).wordNext dd70 `barrier_signal 0).frame σ₃)
    (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 2).withWords `barrier_signal 0

/-- The cursor after the `DD:70` arrival of a CTA 0 thread with `tx ≥ N` (`genK23_cta0_dd70_ge`). -/
def q70ge (H : Expr.Frame) (σ' σ'' : DistState) : Cursor :=
  ((Cursor.start ((q65 H σ').frame σ'') (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70
    `barrier_signal 2).withWords `barrier_signal 0

/-- CANDIDATE (round 12). **`DD:70`, `tx < N`: the return.** After the arrival, the next event is
the wait half `half true 0 (128 N) 3`, a singleton group of the thread's own (a wait at an odd
phase makes no release, `Site.nextRelease`). Its continuation is before patched `71`. -/
theorem genK23_dd70_return_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x)) σ₄ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3, .noValue⟩ []
        (fun _ => .ok (((Cursor.start ((q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x).frame σ₄)
          (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 3).withWords `barrier_signal 0)) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x).signals Bool.false
      (q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x).todo = Bool.false)).2 σ₄,
    next_at_site σ₄ (rfl : (q70lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x).todo = dd70 :: (bx0 Bool.true).tail.tail.tail)
      (Cursor.site_rendezvousCall [] Bool.true `barrier_signal) rfl rfl, worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease])]
  rfl

/-- CANDIDATE (round 12). **`DD:70`, `tx ≥ N`: the return**, as for `tx < N`. -/
theorem genK23_dd70_return_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ'' σ₄ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q70ge (factFrame N E C A T r tx σ none) σ' σ'')) σ₄ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3, .noValue⟩ []
        (fun _ => .ok (((Cursor.start ((q70ge (factFrame N E C A T r tx σ none) σ' σ'').frame σ₄)
          (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70 `barrier_signal 3).withWords `barrier_signal 0)) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q70ge (factFrame N E C A T r tx σ none) σ' σ'').signals Bool.false
      (q70ge (factFrame N E C A T r tx σ none) σ' σ'').todo = Bool.false)).2 σ₄,
    next_at_site σ₄ (rfl : (q70ge (factFrame N E C A T r tx σ none) σ' σ'').todo = dd70 :: (bx0 Bool.true).tail.tail.tail)
      (Cursor.site_rendezvousCall [] Bool.true `barrier_signal) rfl rfl, worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site hr rfl rfl (k23_countOf hN0 rfl) rfl) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease])]
  rfl

def ret70Ev (N r tx : Nat) : Emission := ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3, .noValue⟩

/-- CANDIDATE (round 12). **`genK23_cta0_run_lt` through the `DD:70` return**: the same run with
the wait half `half true 0 (128 N) 3` at state `σb` appended. Same hypotheses. -/
theorem genK23_cta0_run_lt70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' σr σa σb : DistState) (σi : Nat → DistState) {z66 : Int} (zs : Nat → Int)
    (hz66 : (σ''.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z66)
    (hz : ∀ v < E / N, ((σi v).cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some (zs v))
    (hw : ∀ v < E / N, -2^31 < (Int32.ofInt (zs v)).toInt) :
    ∃ pc', OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      ([(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
        (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
        (σ'', ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
          .store (.of .int (Int32.ofInt z66).toInt)⟩)] ++
       (List.range (E / N)).map (fun v => (σi v, st68Ev N E r tx v (zs v))) ++
       [(σr, rel70Ev N r tx), (σa, arr70Ev N r tx), (σb, ret70Ev N r tx)]) pc' := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  obtain ⟨h1, h2, -⟩ := genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ''
  have h3 := genK23_dd66_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ'' hz66
  have h4 := genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
    (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' (σi 0) (hz 0 hk0) (hw 0 hk0)
  obtain ⟨vl, wl, σl, hvl, hwl0, hwl1, hp⟩ :=
    genK23_dd68_iters plan env σ₀ (C := C) (A := A) (T := T) (R := (bx0 Bool.true).tail.tail) hr htx hlt hE
      σ σ' σ'' z66 σi zs hz hw (List.range (E / N)).tail 0 (Int32.ofInt (zs 0)).toInt (σi 0) hk0
      (hw 0 hk0) (Int32.toInt_lt _)
      (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr hvl hwl0 hwl1
    (z66 := z66)
  have h6 := genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  have h7 := genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  rw [range_cons hk0, List.map_cons]
  exact ⟨_, .cons h1 (fun _ => rfl) rfl (.cons h2 (fun _ => rfl) rfl (.cons h3 (fun _ => rfl) rfl
    (.cons h4 (fun _ => rfl) rfl (OwnPath.append hp
      (.cons h5 (fun _ => rfl) rfl (.cons h6 (fun _ => rfl) rfl (.cons h7 (fun _ => rfl) rfl (.nil _))))))))⟩

/-- CANDIDATE (round 12). **`genK23_cta0_run_ge` through the `DD:70` return.** -/
theorem genK23_cta0_run_ge70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' σb : DistState) :
    ∃ pc', OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx), (σb, ret70Ev N r tx)] pc' := by
  obtain ⟨h1, h2, h3⟩ := genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  have h4 := genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  exact ⟨_, .cons h1 (fun _ => rfl) rfl (.cons h2 (fun _ => rfl) rfl (.cons h3 (fun _ => rfl) rfl
    (.cons h4 (fun _ => rfl) rfl (.nil _))))⟩

/-! ### Gap (c) for CTA 0: interleaved traces against `K23Roster` -/

/-- A phase or rendezvous counter, as a `Bool` (`Counter.IsBarrier`). -/
def barrierB : Counter → Bool
  | .phase .. | .rendezvous .. => Bool.true
  | _ => Bool.false

theorem barrierB_iff (c : Counter) : barrierB c = Bool.true ↔ c.IsBarrier := by
  cases c <;> simp [barrierB, Counter.IsBarrier]

/-- An entry that writes or waits on a phase or rendezvous counter. -/
def k23Count (y : Agent × Event) : Bool :=
  (match y.2.bump? with
    | some b => barrierB b.counter
    | none => Bool.false) ||
  (match y.2 with
    | .wait c _ _ _ => barrierB c
    | _ => Bool.false)

/-- Entries outside `k23Count` constrain nothing. -/
theorem quiet_of_count {y : Agent × Event} (h : k23Count y = Bool.false) :
    (∀ b, y.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
      ∀ c cmp n m, y.2 = .wait c cmp n m → ¬ c.IsBarrier := by
  obtain ⟨a, e⟩ := y
  simp only [k23Count, Bool.or_eq_false_iff] at h
  obtain ⟨h1, h2⟩ := h
  refine ⟨fun b hb hc => ?_, fun c cmp n m he hc => ?_⟩
  · rw [hb] at h1
    rw [← barrierB_iff] at hc
    simp only at h1
    rw [hc] at h1; cases h1
  · subst he
    rw [← barrierB_iff] at hc
    simp only at h2
    rw [hc] at h2; cases h2

/-- Round 12. **The discipline ignores quiet entries**: it holds of a trace if it holds of the
entries that write or wait on a phase or rendezvous counter. -/
theorem RosterDiscipline.of_count {P : Type} {l : Launch P} {tr : Trace}
    (d : RosterDiscipline l (tr.filter k23Count)) : RosterDiscipline l tr := by
  intro pre y post e c barrier
  have harr : ∀ a, Trace.arrivals (pre.filter k23Count) a c = Trace.arrivals pre a c := by
    intro a
    simp only [Trace.arrivals, List.countP_filter]
    congr 1; funext z
    cases hz : k23Count z
    · obtain ⟨nb, -⟩ := quiet_of_count hz
      simp only [Bool.and_false]
      symm
      simp only [decide_eq_false_iff_not, not_and]
      intro _ hb
      obtain ⟨b, hb', rfl⟩ := Option.map_eq_some_iff.1 hb
      exact nb b hb' barrier
    · simp
  cases hy : k23Count y
  · obtain ⟨nb, nw⟩ := quiet_of_count hy
    exact ⟨fun b hb hc => absurd (hc ▸ barrier) (nb b hb), fun cmp n m _ hw _ => absurd barrier (nw c cmp n m hw)⟩
  · have e' : tr.filter k23Count = pre.filter k23Count ++ y :: post.filter k23Count := by
      simp [e, hy]
    obtain ⟨bumps, waits⟩ := d _ y _ e' c barrier
    rw [harr] at bumps waits
    refine ⟨fun b hb hc => ?_, waits⟩
    obtain ⟨ms, m, r, nd, init, mem, eb, after⟩ := bumps b hb hc
    exact ⟨ms, m, r, nd, init, mem, eb, after.imp id fun ⟨m', h⟩ => ⟨m', (List.mem_filter.1 h).1⟩⟩

/-- The trace of a CTA 0 thread through the `DD:70` return: `DD:61` arrival and return, quiet
entries `mid` (the stores and the word release), then the `DD:70` arrival and return. -/
def k23Own (N r tx : Nat) (mid : Trace) : Trace :=
  [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
   (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1)] ++ mid ++
  [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
   (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3)]

/-- Round 12. **One CTA 0 thread's trace keeps the discipline** under `K23Roster`: the `DD:70`
return waits for `2 · 128 N`, after the thread's second arrival. -/
theorem k23Own_disc {P : Type} {l : Launch P} {N r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) {mid : Trace} (hmid : ∀ y ∈ mid, k23Count y = Bool.false) :
    RosterDiscipline l (k23Own N r tx mid) := by
  apply RosterDiscipline.of_count
  have hf : (k23Own N r tx mid).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3)] := by
    rw [k23Own, List.filter_append, List.filter_append,
      show mid.filter k23Count = [] from List.filter_eq_nil_iff.2 (fun y hy => by simp [hmid y hy])]
    rfl
  rw [hf]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, -⟩ := hro
  have a0 := m0 r tx hr htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp at hi
  interval_cases i
  all_goals
    simp [BlocksCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, Counter.IsBarrier]

/-- CANDIDATE (round 12). **Gap (c) for CTA 0, at the trace level.** Every interleaving of
CTA 0 threads' traces keeps the roster discipline under `K23Roster`: if the entries of each
agent are empty, or a prefix of the trace `k23Own N r tx mid` of a CTA 0 thread `tx < 128` on a
rank `r < N` with quiet `mid`, the whole trace keeps it (`RosterDiscipline.of_actors`,
`RosterDiscipline.of_prefix`). Not covered: that the entries of each thread in a run of the
generated launch are such a prefix (the run-to-`OwnPath` link), the CTA 0 events after the
`DD:70` return, and the CTAs `bx ≥ 1` (`K23BxRestRoster`). -/
theorem k23Cta0_interleave_disc {P : Type} {l : Launch P} {N : Nat} (hro : K23Roster N l) (tr : Trace)
    (hproj : ∀ a, tr.filter (fun y => decide (y.1 = a)) = [] ∨
      ∃ r tx mid, r < N ∧ tx < 128 ∧ (∀ y ∈ mid, k23Count y = Bool.false) ∧
        tr.filter (fun y => decide (y.1 = a)) <+: k23Own N r tx mid) :
    RosterDiscipline l tr := by
  apply RosterDiscipline.of_actors
  intro a
  rcases hproj a with h | ⟨r, tx, mid, hr, htx, hmid, hp⟩
  · rw [h]; exact RosterDiscipline.of_quiet (by simp)
  · exact (k23Own_disc hr htx hro hmid).of_prefix hp

/-- The trace of an `OwnPath` list: actor and event of each emission. -/
def pathTrace (xs : List (DistState × Emission)) : Trace := xs.map fun x => (x.2.actor, x.2.event)

/-- Round 12. **The run of `genK23_cta0_run_lt70` has the trace `k23Own`**, with quiet `mid`
(the `DD:66` store, the `DD:68` stores and the `DD:70` word release). -/
theorem pathTrace_run_lt70 (N E r tx : Nat) (σ σ' σ'' σr σa σb : DistState) (σi : Nat → DistState)
    (z66 : Int) (zs : Nat → Int) :
    ∃ mid, (∀ y ∈ mid, k23Count y = Bool.false) ∧ pathTrace
      ([(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
        (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
        (σ'', ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
          .store (.of .int (Int32.ofInt z66).toInt)⟩)] ++
       (List.range (E / N)).map (fun v => (σi v, st68Ev N E r tx v (zs v))) ++
       [(σr, rel70Ev N r tx), (σa, arr70Ev N r tx), (σb, ret70Ev N r tx)]) = k23Own N r tx mid := by
  refine ⟨pathTrace ((σ'', ⟨genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain,
      .store (.of .int (Int32.ofInt z66).toInt)⟩) ::
    ((List.range (E / N)).map (fun v => (σi v, st68Ev N E r tx v (zs v))) ++ [(σr, rel70Ev N r tx)])), ?_, ?_⟩
  · intro y hy
    simp only [pathTrace, List.map_cons, List.map_append, List.map_map, List.mem_cons, List.mem_append,
      List.mem_map, List.map_nil, List.not_mem_nil, or_false, Function.comp_apply] at hy
    rcases hy with rfl | ⟨v, -, rfl⟩ | rfl <;> rfl
  · simp only [pathTrace, k23Own, List.map_append, List.map_cons, List.map_nil, List.cons_append,
      List.nil_append, List.append_assoc]
    all_goals rfl

/-- Round 12. **The run of `genK23_cta0_run_ge70` has the trace `k23Own` with `mid = []`.** -/
theorem pathTrace_run_ge70 (N r tx : Nat) (σ σ' σ'' σb : DistState) :
    pathTrace [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx), (σb, ret70Ev N r tx)] = k23Own N r tx [] := rfl

/-- Agents of the CTAs `bx ≥ 1`. -/
def restAgent : Agent → Bool
  | .thread ⟨_, [bx]⟩ _ _ => bx != 0
  | _ => Bool.false

/-- **Named gap (round 12), the CTAs `bx ≥ 1` part of `rosters`.** In every run of the generated
launch, the entries of the CTAs `bx ≥ 1` (their `T.sync_threads` phase objects) keep the roster
discipline. Not proved: the walk of these threads stops at `DD:110` (`dd110_refused`), and the
coordinator holds it until #2887 lands (tier A). -/
def K23BxRestRoster (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat) : Prop :=
  ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => restAgent y.1)

#axiomsClean genK23_dd70_return_lt
#axiomsClean genK23_dd70_return_ge
#axiomsClean genK23_cta0_run_lt70
#axiomsClean genK23_cta0_run_ge70
#axiomsClean barrierB_iff
#axiomsClean quiet_of_count
#axiomsClean RosterDiscipline.of_count
#axiomsClean k23Own_disc
#axiomsClean k23Cta0_interleave_disc
#axiomsClean pathTrace_run_lt70
#axiomsClean pathTrace_run_ge70
#print axioms genK23_cta0_run_lt70
#print axioms genK23_cta0_run_ge70
#print axioms k23Own_disc
#print axioms k23Cta0_interleave_disc
#print axioms pathTrace_run_lt70

/-! ## Round 13: from runs of the launch to each thread's own trace -/

/-- Round 13. **A walk of one agent's own events, uniform in the memory.** From program state
`pc`, at every memory satisfying `G`, the next event is a singleton group of the agent's own
whose trace entry is the head of the list (never a transfer initiation), and every continuation
walks the rest. The walk may stop anywhere (`nil`). -/
inductive UWalk {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) : P → Trace → Prop
  | nil (pc : P) : UWalk l a G pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G σ → (l.program a).next pc σ = .emitGroup e [] k → UWalk l a G (k vs) tr) :
      UWalk l a G pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hf : ∀ σ, G σ → (l.program a).next pc σ = .finish) : UWalk l a G pc tr

/-- The entries of agent `a` in a trace. -/
def ownOf (a : Agent) (tr : Trace) : Trace := tr.filter fun y => decide (y.1 = a)

theorem k23Run_snoc {P : Type} {l : Launch P} {s t u : Config P} {xs : Schedule} {c : Choice}
    (r : Run l s xs t) (h : step l t c u) : Run l s (xs ++ [c]) u := by
  induction r with
  | nil => exact .cons h (.nil _)
  | cons first _ ih => exact .cons first (ih h)

/-- A fired group appends one `issued` occurrence per member, and adds only the transfers its
members initiate. -/
theorem FireGroup.k23Shape {P : Type} {l : Launch P} {b : Agent} {s final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l b s es final vs) :
    final.history = s.history ++ es.map (.issued b) ∧
      ∀ o ∈ final.pending, o ∈ s.pending ∨ ∃ x ∈ es, x.actor = o.owner ∧ ∃ t, x.event = .initiate t := by
  induction g with
  | nil => exact ⟨by simp, fun o ho => .inl ho⟩
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    obtain ⟨h1, h2⟩ := ih
    refine ⟨by rw [h1]; simp, fun o ho => ?_⟩
    rcases h2 o ho with ho | ⟨x', hx', e⟩
    · cases fire with
      | initiate a t _ =>
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact .inr ⟨_, .head _, rfl, t, rfl⟩
        · exact .inl ho
      | _ => exact .inl ho
    · exact .inr ⟨x', .tail _ hx', e⟩

/-- The link invariant of `Run.k23_ownWalk`. -/
def LinkInv {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (tr : Trace) (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalk l a G pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalk l a G (k vs) rest) ∨ c.pc a = none))

theorem ownOf_append (a : Agent) (x y : Trace) : ownOf a (x ++ y) = ownOf a x ++ ownOf a y := by
  simp [ownOf, List.filter_append]

theorem trace_append (m : Machine) (h : List Occurrence) :
    Machine.trace { m with history := m.history ++ h } = m.trace ++ h.filterMap Occurrence.event? := by
  simp [Machine.trace, List.filterMap_append]

theorem LinkInv.step {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInv l a G tr s) (hG : G s.mem) (move : step l s ch u) :
    LinkInv l a G tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        cases w with
        | stop hf => exact .inr (.inr (by simp [hf s.mem hG, Next.cursor]))
        | cons hni hw tl =>
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hG
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hG hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

/-- CANDIDATE (round 13). **From a run to the agent's own walk.** In a launch where only
threads start, if every start of `a` walks `tr` (`UWalk`) and `G` holds in every reachable
memory, then in every run from an initial configuration the entries of `a` are a prefix of `tr`,
or extend it (the agent ran past the walked events); an agent that does not start has no
entries. -/
theorem Run.k23_ownWalk {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {tr : Trace}
    {σ : DistState} (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalk l a G pc tr)
    (hG : ∀ sched c, Run l (l.initial σ) sched c → G c.mem)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    (ownOf a f.trace <+: tr ∨ tr <+: ownOf a f.trace) ∧ (l.start a = none → ownOf a f.trace = []) := by
  have go : ∀ {s u : Config P} {cs pre}, Run l (l.initial σ) pre s → Run l s cs u →
      LinkInv l a G tr s → LinkInv l a G tr u := by
    intro s u cs pre r0 r
    induction r generalizing pre with
    | nil => exact id
    | cons first _ ih =>
      exact fun inv => ih (k23Run_snoc r0 first) (inv.step hthr (hG _ _ r0) first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInv l a G tr (l.initial σ) := by
    refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
    · cases hs : l.start b <;> simp_all [Launch.initial]
    · cases tr with
      | nil => exact .inl (List.nil_prefix)
      | cons y rest =>
        cases hs : l.start a with
        | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inr (.inr (by simp [Launch.initial, hs]))⟩
        | some pc =>
          exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
              .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩
  have inv := go (.nil _) run inv0
  obtain ⟨-, hnone, main⟩ := inv
  refine ⟨?_, fun hn => (hnone hn).2.1⟩
  rcases main with hp | ⟨done, y, rest, e1, e2, -⟩
  · exact .inr hp
  · exact .inl (by rw [e2, e1]; exact List.prefix_append _ _)

/-! ### Patched `71`–`74` for `tx ≥ N`: the allocation, the skipped acquire, `T.sync_threads()` -/

/-- The cursor of a CTA 0 thread with `tx ≥ N` after the `DD:70` return, before patched `71`. -/
def q71ge (H : Expr.Frame) (σ' σ'' σ₄ : DistState) : Cursor :=
  ((Cursor.start ((q70ge H σ' σ'').frame σ₄) (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70
    `barrier_signal 3).withWords `barrier_signal 0



/-- The frame after patched `71` (`barrier_acq = T.alloc_var("int32")`), when the allocation runs. -/
noncomputable def acqFrame (ctx : Worker) (lib : Ops.Library) (F : Expr.Frame) : Expr.Frame :=
  match (stmtFx ctx acq lib).run F with
  | .ok g => g
  | .error _ => F

theorem acq_run {N E C T r tx : Nat} (lib : Ops.Library) (F : Expr.Frame) :
    (stmtFx (genArgs N E C T r 0 tx).worker acq lib).run F = .ok (acqFrame (genArgs N E C T r 0 tx).worker lib F) ∧
      ∃ R, acqFrame (genArgs N E C T r 0 tx).worker lib F =
        ⟨F.memory, (`barrier_acq, .region R) :: F.names, `barrier_acq :: F.fixed, F.floats⟩ := by
  have h : ∃ R, (stmtFx (genArgs N E C T r 0 tx).worker acq lib).run F =
      .ok ⟨F.memory, (`barrier_acq, .region R) :: F.names, `barrier_acq :: F.fixed, F.floats⟩ := ⟨_, rfl⟩
  obtain ⟨R, hR⟩ := h
  exact ⟨by rw [acqFrame, hR], R, by rw [acqFrame, hR]⟩

theorem walk71_ge {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {more : List Statement} {f g : Expr.Frame}
    (ht : q.todo = acq :: ldAcq :: sync :: more) (hsig : q.signals = []) (hp : q.pending = none)
    (ha : (stmtFx ctx acq lib).run f = .ok g)
    (hc : Expr.eval g (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.false)) :
    (Nested.walk ctx layout q lib).run f =
      (fun _ => (g, sync :: more)) <$> Nested.check ctx layout q (sync :: more) g := by
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.true := by
    rw [hsig]
    simp only [Cursor.code, ht, hsig]
    rfl
  unfold Nested.walk
  rw [if_pos hn, ht, hsig, hp]
  change (Nested.walkS ctx [] (Nested.check ctx layout q) acq ((ldAcq :: sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (ldAcq :: sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run f = _
  rw [walkS_plain' ctx [] _ lib rfl]
  show (stmtFx ctx acq lib).run f >>= _ = _
  rw [ha]
  show (Nested.walkS ctx [] (Nested.check ctx layout q) ldAcq ((sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run g = _
  rw [ldAcq, Nested.walkS_branch_lib ctx [] _ lib rfl rfl, hc]
  show (Nested.walkL ctx [] (Nested.check ctx layout q) (sync :: more) []
    (Walk.leaf (Nested.check ctx layout q []) []) lib).run g = _
  rw [Nested.walkL]
  simp only [List.append_nil]
  rfl


/-- The eval of the patched `72` condition after the allocation. -/
theorem acq_eval {N E C T r tx : Nat} (lib : Ops.Library) (F : Expr.Frame) {t n : Nat}
    (h1 : F.names.lookup `tx = some (.integer (t : Int))) (h2 : F.names.lookup `num_ranks = some (.integer (n : Int))) :
    Expr.eval (acqFrame (genArgs N E C T r 0 tx).worker lib F) (.binary .lt (.ident `tx) (.ident `num_ranks)) =
      .ok (.boolean (decide (t < n))) := by
  obtain ⟨R, hR⟩ := (acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) lib F).2
  rw [hR, Expr.eval, eval_ident (by simpa using h1), eval_ident (by simpa using h2)]
  · exact binary_lt (fl := F.floats)
  all_goals (intro h; cases h)


/-- The cursor after the patched `74` arrival (`tx ≥ N`). -/
noncomputable def q74ge (N E C T r tx : Nat) (lib : Ops.Library) (H : Expr.Frame) (σ' σ'' σ₄ σ₅ : DistState) : Cursor :=
  (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib ((q71ge H σ' σ'' σ₄).frame σ₅))
    ((bx0 Bool.true).drop 6) []).barrierNext sync 0

/-- CANDIDATE (round 13). **Patched `71`–`74`, `tx ≥ N`: the arrival of `T.sync_threads()`.**
After the `DD:70` return, the allocation of `barrier_acq` runs, the acquire branch is skipped,
and the next event is the block-barrier arrival `SyncCut.half ⟨r, [0]⟩ 128 0`. -/
theorem genK23_sync74_arrive_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) (σ σ' σ'' σ₄ σ₅ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄)) σ₅ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅)) := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).signals Bool.false
      (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).todo = Bool.false)).2 σ₅]
  obtain ⟨ha, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)
  have hc := acq_eval (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅) (t := tx) (n := N) rfl rfl
  rw [decide_eq_false (by omega)] at hc
  have hrest : (Nested.resume (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄)
      (sync :: (bx0 Bool.true).drop 6)).rest = sync :: (bx0 Bool.true).drop 6 := rfl
  have hn : SyncCut.threadsOf (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
      ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)) ((bx0 Bool.true).drop 6) []).names = .ok 128 := by
    rw [hR]; rfl
  have hk : SyncCut.phaseOf (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
      ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)) ((bx0 Bool.true).drop 6) []).names = .ok 0 := by
    rw [hR]; rfl
  have hcut : (Nested.resume (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄) (sync :: (bx0 Bool.true).drop 6)).cutAfter
      (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion
      (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
        ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)) =
      .ok (.emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅))) := by
    simp only [Cursor.cutAfter, hrest]
    show (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
      ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)) ((bx0 Bool.true).drop 6) []).resolveCut
        Cursor.syncThreads (genArgs N E C T r 0 tx).worker.agent (genArgs N E C T r 0 tx).signalRegion = _
    rw [Cursor.resolveCut_syncThreads, worker_agent, genAgent, Cursor.resolveBlockBarrier_thread hn hk]
    rfl
  show ((Nested.walk _ _ (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄) _).run
      ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅) >>= fun fr =>
        (Nested.resume (q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄) fr.2).cutAfter _ _ fr.1).toOption.getD
      .finish = _
  rw [walk71_ge (more := (bx0 Bool.true).drop 6) rfl rfl rfl ha hc]
  simp only [Nested.check, hcut, Functor.map, Except.map, bind, Except.bind]
  all_goals rfl

/-- CANDIDATE (round 13). **Patched `74`, `tx ≥ N`: the return of `T.sync_threads()`.** After the
arrival, the same statement is cut again as the wait `SyncCut.half ⟨r, [0]⟩ 128 1` (threshold
`128`); its continuation is before `DD:73` (`prefix73`). -/
theorem genK23_sync74_return_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅)) σ₆ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
          σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) := by
  obtain ⟨-, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)
  have hn : SyncCut.threadsOf (Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6)
      (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).signals).names =
      .ok 128 := by
    unfold q74ge; rw [hR]; rfl
  have hk : SyncCut.phaseOf (Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6)
      (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).signals).names =
      .ok 1 := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ'' σ₄ σ₅).signals Bool.false (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ'' σ₄ σ₅).todo = Bool.false)).2 σ₆,
    next_at_site (rest := (bx0 Bool.true).drop 6) σ₆ (rfl : (q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ'' σ₄ σ₅).todo = sync :: (bx0 Bool.true).drop 6) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl


/-! ### The walk of a CTA 0 thread, and the link for CTA 0 -/

/-- Round 13. **The memory premise of a CTA 0 thread's walk** (CANDIDATE, named): for `tx < N`,
the `DD:66` cell holds an integer, and every `DD:68` cell holds an integer whose int32 truncation
is not `-2^31`. -/
def K23CellsInt (N E r tx : Nat) (σ : DistState) : Prop :=
  tx < N → (∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
    ∀ v < E / N, ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
      -2^31 < (Int32.ofInt z).toInt

/-- The trace entry of the `DD:68` store of iteration `v`. -/
def st68Tr (N E r tx v : Nat) : Agent × Event :=
  (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_expert_buffer"⟩, r * (E / N) + v⟩ .plain)

/-- The quiet middle of a CTA 0 thread's trace up to the `DD:70` arrival: for `tx < N`, the
`DD:66` store, the `DD:68` stores and the `DD:70` word release; nothing for `tx ≥ N`. -/
def k23Mid (N E r tx : Nat) : Trace :=
  if tx < N then
    (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      ((List.range (E / N)).map (st68Tr N E r tx) ++
        [(genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx)])
  else []

theorem k23Mid_quiet (N E r tx : Nat) : ∀ y ∈ k23Mid N E r tx, k23Count y = Bool.false := by
  intro y hy
  unfold k23Mid at hy
  split at hy
  · simp only [List.mem_cons, List.mem_append, List.mem_map, List.not_mem_nil, or_false] at hy
    rcases hy with h | ⟨v, -, h⟩ | h
    · rw [h]; rfl
    · rw [← h]; rfl
    · rw [h]; rfl
  · cases hy

/-- The patched `74` events of a CTA 0 thread with `tx ≥ N`; none (not yet walked) for `tx < N`. -/
def k23Sync (N r tx : Nat) : Trace :=
  if tx < N then [] else
    [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)]

/-- The walked trace of a CTA 0 thread (round 13): through the `DD:70` return for `tx < N`, and
through the patched `74` return for `tx ≥ N`. -/
def k23Own2 (N E r tx : Nat) : Trace := k23Own N r tx (k23Mid N E r tx) ++ k23Sync N r tx

/-- CANDIDATE (round 13). **The walked trace keeps the discipline under `K23Roster`**: for
`tx ≥ N`, the patched `74` arrival is the thread's first on its CTA's phase object, and the return
waits for `128`, the roster's size, after it. -/
theorem k23Own2_disc {P : Type} {l : Launch P} {N E r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Own2 N E r tx) := by
  by_cases hlt : tx < N
  · rw [k23Own2, k23Sync, if_pos hlt, List.append_nil]
    exact k23Own_disc hr htx hro (k23Mid_quiet N E r tx)
  rw [k23Own2, k23Sync, k23Mid, if_neg hlt, if_neg hlt]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, hb⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hb r 0 hr (Nat.succ_pos N)
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp [k23Own] at hi
  interval_cases i
  all_goals
    simp [k23Own, BlocksCut.half, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 13). **`genK23_cta0_run_ge70` through the patched `74` return**, as one run
of the thread's own events (`tx ≥ N`, under `K23Sizes` only). -/
theorem genK23_cta0_run_ge74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    ∃ pc', OwnPath (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (.ok p)
      [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx), (σ₄, ret70Ev N r tx),
       (σ₅, ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩),
       (σ₆, ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩)] pc' := by
  obtain ⟨h1, h2, h3⟩ := genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  have h4 := genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄
  have h5 := genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  have h6 := genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact ⟨_, .cons h1 (fun _ => rfl) rfl (.cons h2 (fun _ => rfl) rfl (.cons h3 (fun _ => rfl) rfl
    (.cons h4 (fun _ => rfl) rfl (.cons h5 (fun _ => rfl) rfl (.cons h6 (fun _ => rfl) rfl (.nil _))))))⟩

/-- Round 13. **The run of `genK23_cta0_run_ge74` has the trace `k23Own2`.** -/
theorem pathTrace_run_ge74 (N E r tx : Nat) (hge : N ≤ tx) (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    pathTrace [(σ, ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0, .noValue⟩),
       (σ', ⟨genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1, .noValue⟩),
       (σ'', arr70Ev N r tx), (σ₄, ret70Ev N r tx),
       (σ₅, ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩),
       (σ₆, ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩)] = k23Own2 N E r tx := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  rfl

theorem genK23_next_error (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (e : String) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.error e) σ = .finish := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx]; rfl

/-- Round 15. `genK23_uwalk_iters` under any premise `G` that implies `K23CellsInt`. -/
theorem genK23_uwalk_itersG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersG plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 13. **The `DD:67` iterations after the first, as a uniform walk** (CTA 0, `tx < N`). -/
theorem genK23_uwalk_iters (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl) :=
  genK23_uwalk_itersG plan env σ₀ (fun _ h => h) hr htx hlt hE σ σ' σ'' z66 hk

/-- The cursor of a CTA 0 thread with `tx < N` after the `DD:70` return, before patched `71`. -/
def q71lt (H : Expr.Frame) (σ' σ₂ σ₃ : DistState) (x : Expr.Scalar) (σ₄ : DistState) : Cursor :=
  ((Cursor.start ((q70lt H σ' σ₂ σ₃ x).frame σ₄) (bx0 Bool.true).tail.tail.tail []).rendezvousNext dd70
    `barrier_signal 3).withWords `barrier_signal 0

/-- Round 15. `genK23_uwalk_lt_tl` under any premise `G` that implies `K23CellsInt`. -/
theorem genK23_uwalk_lt_tlG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersG plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 14. **`genK23_uwalk_lt` with a continuation**: the walk through the `DD:70` return,
followed by any walk `tl` of the cursor `q71lt` before patched `71`. -/
theorem genK23_uwalk_lt_tl (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (K23CellsInt N E r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) :=
  genK23_uwalk_lt_tlG plan env σ₀ (fun _ h => h) hS hr htx hlt hNE hs tl hk

/-- CANDIDATE (round 13). **CTA 0, `tx < N`: the uniform walk from the start cursor through the
`DD:70` return**, with trace `k23Own N r tx (k23Mid N E r tx)`, under the memory premise
`K23CellsInt` (and `K23Sizes`, `N ≤ E`). -/
theorem genK23_uwalk_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx)) := by
  have h := genK23_uwalk_lt_tl plan env σ₀ hS hr htx hlt hNE hs [] (fun _ _ _ _ _ _ => .nil _)
  rwa [List.append_nil] at h

/-- Round 15. `genK23_uwalk_ge` under any premise `G`, followed by any walk `tl` of the cursor after
the patched `74` return. -/
theorem genK23_uwalk_geG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

/-- CANDIDATE (round 13). **CTA 0, `tx ≥ N`: the uniform walk from the start cursor through the
patched `74` return** (`k23Mid` is empty): the `DD:61` and `DD:70` rendezvous events, then the
`T.sync_threads()` arrival and return of patched `74`. -/
theorem genK23_uwalk_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) (.ok p)
      (k23Own2 N E r tx) := by
  have h := genK23_uwalk_geG (G := K23CellsInt N E r tx) plan env σ₀ hS hr htx hge hs [] (fun _ _ _ _ _ _ => .nil _)
  rwa [List.append_nil] at h

/-- Round 13. Every start of a CTA 0 thread walks `k23Own2 N E r tx`: an `.ok`
start by `genK23_uwalk_lt`/`genK23_uwalk_ge`, an `.error` start stops at once. -/
theorem genK23_uwalk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) pc
      (k23Own2 N E r tx) := by
  cases pc with
  | error e => exact .stop fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · rw [k23Own2, k23Sync, if_pos hlt, List.append_nil]
      exact genK23_uwalk_lt plan env σ₀ hS hr htx hlt hNE hs
    · exact genK23_uwalk_ge plan env σ₀ hS hr htx (by omega) hs

theorem genK23_threads (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat) :
    ∀ b, ((genK23Launch plan env σ₀ N E C A T).start b).isSome → ∃ c g t, b = .thread c g t := by
  intro b hb
  obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.1 hb
  obtain ⟨r, bx, tx, -, -, -, rfl⟩ := genK23_start_some hpc
  exact ⟨_, _, _, rfl⟩

/-- CANDIDATE (round 13). **Gap (c), the run-to-trace link for CTA 0.** In every run of the
generated launch from an initial configuration in which every reachable memory satisfies the
named memory premise `K23CellsInt` of thread `(r, tx)`, the entries of the CTA 0 thread `tx < 128`
of rank `r < N` are a prefix of its walked trace `k23Own2 N E r tx`, or extend it (the thread ran
past the walked events: past the `DD:70` return for `tx < N`, past the patched `74` return for
`tx ≥ N`). -/
theorem genK23_cta0_link (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23CellsInt N E r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own2 N E r tx ∨
      k23Own2 N E r tx <+: ownOf (genAgent r 0 tx) f.trace :=
  (Run.k23_ownWalk (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk plan env σ₀ hS hr htx hNE pc hs) hG run).1

/-- Agents of CTA 0. -/
def cta0Agent : Agent → Bool
  | .thread ⟨_, [0]⟩ _ _ => Bool.true
  | _ => Bool.false

/-- CANDIDATE (round 13). **Gap (c), the CTA 0 part of `rosters`, on the walked events.** In
every run in which no CTA 0 thread has run past its walked trace (`hin`: its entries are a prefix
of `k23Own2`; by `genK23_cta0_link` the only other case is that they extend it), the entries of
CTA 0 keep the roster discipline under `K23Roster`. Not covered: runs in which a CTA 0 thread ran
past its walked events, and the CTAs `bx ≥ 1` (`K23BxRestRoster`). -/
theorem genK23_cta0_rosters (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hin : ∀ r tx, r < N → tx < 128 →
      ownOf (genAgent r 0 tx) f.trace <+: k23Own2 N E r tx) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own2_disc hr htx hro).of_prefix (hin r tx hr htx)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

/-! ## Round 14: patched `71`–`74` for `tx < N`, and the walk through patched `74` -/

def acqRegion (N E C T r tx : Nat) : Expr.Region :=
  { base := ⟨.local ⟨r, [0]⟩ tx, ⟨(genArgs N E C T r 0 tx).worker.storage `barrier_acq⟩, 0⟩,
    axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.false }

/-- Round 14. **The region of `barrier_acq` is thread-private**: the patched `71` allocation
binds `barrier_acq` to one int32 cell in the `local` space of the thread (CTA `⟨r, [0]⟩`, thread
`tx`), the region that `acq_run` left existential. -/
theorem acqFrame_eq {N E C T r tx : Nat} (lib : Ops.Library) (F : Expr.Frame) :
    acqFrame (genArgs N E C T r 0 tx).worker lib F =
      ⟨F.memory, (`barrier_acq, .region (acqRegion N E C T r tx)) :: F.names, `barrier_acq :: F.fixed, F.floats⟩ := rfl

def ld72Args : List Argument := [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
  .pos (.index `barrier_acq [.atIndex (.integer 0)]),
  .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]
def ld72 : Statement := .invoke `T.ld ld72Args
theorem ldAcq_eq : ldAcq = .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [ld72] [] := rfl

theorem select_dense1 {v : Expr.Region} {N : Nat} {i : Int} (ha : v.axes = Expr.denseAxes [N])
    (hi0 : 0 ≤ i) (hi : i < N) :
    v.select [.point i] = .ok {v with base := {v.base with offset := v.base.offset + i.toNat}, axes := []} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at ha
  subst ha
  simp [Expr.Region.select, Expr.denseAxes, hi0, hi, bind, Except.bind, pure, Except.pure]

open private scaleArg? ncDefaultsOK from VeriTile.TileLang.DSL.Accepted in
/-- `T.ld(src, dst[…], sem="acquire", scope="sys")` with a resolved source, a thread-private
destination and a resolved own-rank source address. -/
theorem resolveLd_acq_eq {q : Cursor} {c : Cta} {w t : Nat} {sn dn : Name} {scs dcs : List Index}
    {rs rd : Expr.Region} {p : Addr} {e : Event}
    (hd : q.memCell (.index dn dcs) = .ok rd) (hds : rd.base.space = .local c t)
    (hs : q.memCell (.index sn scs) = .ok rs) (hp : MemCut.peer (.thread c w t) q.names rs.base none = .ok p)
    (hl : Mem.lower (MemCut.sourceOf q.names) (.ld Bool.false) "sys" "acquire" (MemCut.args (.thread c w t) p) =
      some (.lanes [[e]])) :
    q.resolveLd (.thread c w t) [.pos (.index sn scs), .pos (.index dn dcs), .keyword `sem (.string "acquire"),
        .keyword `scope (.string "sys")] =
      .ok (.emitGroup ⟨.thread c w t, e, .noValue⟩ [] fun
        | [some cell] => do
          let v ← MemCut.loadValue cell
          return {q with todo := .assign (.index dn dcs) v :: q.todo}
        | _ => .error "expected a single ld result") := by
  let args : List Argument := [.pos (.index sn scs), .pos (.index dn dcs), .keyword `sem (.string "acquire"),
    .keyword `scope (.string "sys")]
  have hb : (TileSignature.binds ⟨[`src, `value, `scope, `sem, `na, `nc, `src_pe], 2, 7⟩ args &&
      ncDefaultsOK args) = Bool.true := rfl
  have h0 : scaleArg? args `src 0 = some (.index sn scs) := rfl
  have h1 : scaleArg? args `value 1 = some (.index dn dcs) := rfl
  have h2 : scaleArg? args `scope 2 = some (.string "sys") := rfl
  have h3 : scaleArg? args `sem 3 = some (.string "acquire") := rfl
  have h4 : scaleArg? args `na 4 = none := rfl
  have h5 : scaleArg? args `nc 5 = none := rfl
  have h6 : scaleArg? args `src_pe 6 = none := rfl
  have hsp : (rd.base.space == .local c t) = Bool.true := by rw [hds]; simp
  unfold Cursor.resolveLd
  simp only [args] at hb h0 h1 h2 h3 h4 h5 h6
  simp only [hb, h0, h1, h2, h3, h4, h5, h6, Option.getD_some, MemCut.naLiteral, hd, hs, hsp, hp, hl,
    Cursor.peArg, bind, Except.bind, pure, Except.pure, if_true]
  rfl

/-- The patched `73` acquire load event of thread `(r, tx)`, `tx < N`. -/
def ld72Ev (r tx : Nat) : Event := .access .load ⟨.global r, ⟨"barrier_signal"⟩, tx⟩ (.atomic .sys .acquire)

open private integer from VeriTile.TileLang.DSL.Expr in
theorem subscripts_zero (f : Expr.Frame) : Expr.subscripts f [.atIndex (.integer 0)] = .ok [.point 0] := by
  rw [Expr.subscripts]
  simp [Expr.eval, integer, Cursor.subscripts_nil, bind, Except.bind, pure, Except.pure]

/-- CANDIDATE (round 14). **The patched `73` load cut resolves** (`tx < N`): one acquire, system
scope load of `barrier_signal[tx]` on the thread's own rank, whose continuation assigns the
returned int32 to the thread-private cell `barrier_acq[0]`, or fails. -/
theorem ld72_ok {N E C A T r tx : Nat} (hlt : tx < N) (lib : Ops.Library) (σ σ' σ₂ σ₃ σ₄ σ₅ : DistState)
    (x : Expr.Scalar) (rest : List Statement) :
    (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib
        ((q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).frame σ₅)) rest []).resolveLd
        (genAgent r 0 tx) ld72Args =
      .ok (.emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ [] fun
        | [some cell] => do
          let v ← MemCut.loadValue cell
          return {(Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib
            ((q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).frame σ₅)) rest []) with
            todo := .assign (.index `barrier_acq [.atIndex (.integer 0)]) v :: rest}
        | _ => .error "expected a single ld result") := by
  rw [acqFrame_eq]
  refine (resolveLd_acq_eq
    (rd := {(acqRegion N E C T r tx) with base := {(acqRegion N E C T r tx).base with
      offset := (acqRegion N E C T r tx).base.offset + (0 : Int).toNat}, axes := []})
    (rs := {(view r "barrier_signal" [N]) with base := {(view r "barrier_signal" [N]).base with
      offset := (view r "barrier_signal" [N]).base.offset + (tx : Int).toNat}, axes := []})
    (Cursor.memCell_eq (by simp) rfl rfl
      (subscripts_zero _)
      (select_dense1 (N := 1) rfl (by omega) (by omega)) rfl rfl rfl) rfl
    (Cursor.memCell_eq (by simp) rfl rfl (Cursor.subscripts_ident rfl (Cursor.subscripts_nil _))
      (select_dense1 (N := N) rfl (by omega) (by omega)) rfl rfl rfl)
    (p := {(view r "barrier_signal" [N]).base with offset := (view r "barrier_signal" [N]).base.offset + (tx : Int).toNat})
    (by simp [MemCut.peer, view, Agent.rankOf]) rfl).trans ?_
  simp only [view, Nat.zero_add]
  rfl

/-- Round 14. **Patched `71`–`72`, `tx < N`**: the allocation runs, the branch is taken, and the
walk stops before the `T.ld` acquire of patched `73`. -/
theorem walk71_lt {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {more : List Statement} {f g : Expr.Frame}
    (ht : q.todo = acq :: ldAcq :: sync :: more) (hsig : q.signals = []) (hp : q.pending = none)
    (ha : (stmtFx ctx acq lib).run f = .ok g)
    (hc : Expr.eval g (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.true)) :
    (Nested.walk ctx layout q lib).run f =
      (fun _ => (g, ld72 :: sync :: more)) <$> Nested.check ctx layout q (ld72 :: sync :: more) g := by
  have hn : Macro.anyNestedList (Cursor.site q.signals) q.code = Bool.true := by
    rw [hsig]
    simp only [Cursor.code, ht, hsig]
    rfl
  unfold Nested.walk
  rw [if_pos hn, ht, hsig, hp]
  change (Nested.walkS ctx [] (Nested.check ctx layout q) acq ((ldAcq :: sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (ldAcq :: sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run f = _
  rw [walkS_plain' ctx [] _ lib rfl]
  show (stmtFx ctx acq lib).run f >>= _ = _
  rw [ha]
  show (Nested.walkS ctx [] (Nested.check ctx layout q) ldAcq ((sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run g = _
  rw [ldAcq, Nested.walkS_branch_lib ctx [] _ lib rfl rfl, hc]
  show (Nested.walkL ctx [] (Nested.check ctx layout q) [ld72] ((sync :: more) ++ [])
    (Nested.walkL ctx [] (Nested.check ctx layout q) (sync :: more) []
      (Walk.leaf (Nested.check ctx layout q []) []) lib) lib).run g = _
  simp only [Nested.walkL, List.append_nil, List.nil_append]
  show (Nested.walkS ctx [] (Nested.check ctx layout q) (.invoke `T.ld ld72Args) (sync :: more) _ lib).run g = _
  simp only [Nested.walkS, Nested.plain]
  rw [if_pos (show Cursor.site [] (Statement.invoke `T.ld ld72Args) = Bool.true from rfl)]
  rfl

/-- The next event after the patched `71` allocation for `tx < N`: the patched `73` load cut. -/
theorem next72_lt {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {q : Cursor} {more : List Statement} {g : Expr.Frame} (σ : DistState)
    (ht : q.todo = acq :: ldAcq :: sync :: more) (hsig : q.signals = []) (hp : q.pending = none)
    (hterm : q.terminal = none)
    (ha : (stmtFx ctx acq lib).run (q.frame σ) = .ok g)
    (hc : Expr.eval g (.binary .lt (.ident `tx) (.ident `num_ranks)) = .ok (.boolean Bool.true)) :
    (Nested.program ctx layout lib).next (.ok q) σ =
      ((Cursor.start g (sync :: more) []).resolveLd ctx.agent ld72Args).toOption.getD .finish := by
  have hcut : (Nested.resume q (ld72 :: sync :: more)).cutAfter ctx layout g =
      (Cursor.start g (sync :: more) []).resolveLd ctx.agent ld72Args := by
    simp only [Cursor.cutAfter, Nested.resume, hterm, Cursor.rest, hsig]
    show (Cursor.start g (sync :: more) []).resolveCut ld72 ctx.agent layout = _
    exact Cursor.resolveCut_ld _ _ _ _
  show ((Nested.walk ctx layout q lib).run (q.frame σ) >>= fun fr =>
      (Nested.resume q fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  rw [walk71_lt ht hsig hp ha hc]
  simp only [Nested.check, hcut]
  rcases hres : (Cursor.start g (sync :: more) []).resolveLd ctx.agent ld72Args with e | n
  · rfl
  · simp only [Functor.map, Except.map, bind, Except.bind]
    rw [hcut, hres]

open private binary negate int32 signed intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_literal {f : Expr.Frame} {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    Expr.eval f (MemCut.literal i) = .ok (.integer i) := by
  unfold MemCut.literal
  split
  · rename_i hi
    rw [eval_int (by omega), Int.toNat_of_nonneg hi]
  · rename_i hi
    generalize hm : (-i - 1).toNat = m
    have hmi : (m : Int) = -i - 1 := by rw [← hm]; exact Int.toNat_of_nonneg (by omega)
    have d0 : m < 2147483648 := by omega
    have e1 : (m : Int) ≤ 2147483648 := by omega
    have e2 : -(m : Int) < 2147483648 := by omega
    have e5 : -(m : Int) - 1 = i := by omega
    simp only [Expr.eval]
    simp [d0, e1, e2, e5, negate, int32, binary, signed, intOf, bind, Except.bind, pure, Except.pure]
    all_goals omega

/-- The patched `73` result assignment. -/
def asg73 (v : Value) : Statement := .assign (.index `barrier_acq [.atIndex (.integer 0)]) v

open private Expr.assign Expr.lookupView Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem asg73_run {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N E C T r tx : Nat} {i : Int}
    (h0 : -2^31 ≤ i) (h1 : i < 2^31)
    (hl : F.names.lookup `barrier_acq = some (.region (acqRegion N E C T r tx))) :
    ∃ m, (stmtsFx ctx [asg73 (MemCut.literal i)] lib).run F = .ok {F with memory := m} := by
  have he : Expr.eval F (MemCut.literal i) = .ok (.integer i) := eval_literal h0 h1
  have hs : stmtFx ctx (asg73 (MemCut.literal i)) lib = stepFx (asg73 (MemCut.literal i)) := by
    unfold asg73 MemCut.literal; split <;> rfl
  rw [show (stmtsFx ctx [asg73 (MemCut.literal i)] lib).run F =
      ((stmtFx ctx (asg73 (MemCut.literal i)) lib).run F >>= (stmtsFx ctx [] lib).run) from rfl, hs,
    show (stepFx (asg73 (MemCut.literal i))).run F = Expr.step F (asg73 (MemCut.literal i)) from rfl]
  rw [asg73, Expr.step, he]
  simp [Expr.assign, Expr.lookupView, hl, Expr.subscripts, Expr.eval, acqRegion, Expr.Region.select,
    Expr.denseAxes, bind, Except.bind, pure, Except.pure]
  exact ⟨_, rfl⟩

/-- Round 14. The next event of a cursor whose local prefix has no nested site: run the prefix,
then resolve the site after it. -/
theorem next_flat {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {code rest : List Statement} {s : Statement} (σ : DistState)
    {H : Expr.Frame}
    (hcode : p.code = code) (hrest : p.rest = s :: rest) (hs : Cursor.site p.signals s = Bool.true)
    (hn : Macro.anyNestedList (Cursor.site p.signals) code = Bool.false)
    (hp : p.pending = none) (hterm : p.terminal = none)
    (hH : (stmtsFx ctx code lib).run (p.frame σ) = .ok H) :
    (Nested.program ctx layout lib).next (.ok p) σ =
      ((Cursor.start H rest p.signals).resolveCut s ctx.agent layout).toOption.getD .finish := by
  have hcut : ∀ f, p.cutAfter ctx layout f = (Cursor.start f rest p.signals).resolveCut s ctx.agent layout := by
    intro f; simp only [Cursor.cutAfter, hterm, hrest]
  have hcut' : (Nested.resume p (s :: rest)).cutAfter ctx layout H =
      (Cursor.start H rest p.signals).resolveCut s ctx.agent layout := by
    simp only [Cursor.cutAfter, Nested.resume, hterm, Cursor.rest, List.dropWhile_cons, hs]
    rfl
  have hw : (Nested.walk ctx layout p lib).run (p.frame σ) =
      (fun _ => (H, s :: rest)) <$> (Cursor.start H rest p.signals).resolveCut s ctx.agent layout := by
    unfold Nested.walk
    rw [if_neg (by rw [hcode, hn]; decide)]
    simp only [Nested.flat, Cursor.checkedEffect, Cursor.effect, Cursor.localPrefix, hcode, hn, hp,
      Bool.false_eq_true, if_false, LocalWord.writeback, Fx.seq, Fx.ok, Fx.cond]
    simp only [bind, Except.bind]
    rw [hH]
    simp only [hcut, hrest]
    cases (Cursor.start H rest p.signals).resolveCut s ctx.agent layout <;> rfl
  show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
    (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish = _
  rw [hw]
  cases hR : (Cursor.start H rest p.signals).resolveCut s ctx.agent layout with
  | error _ => rfl
  | ok y =>
    show ((Nested.resume p (s :: rest)).cutAfter ctx layout H).toOption.getD .finish = _
    rw [hcut', hR]

/-- The cursor the patched `73` load cut resolves on (`tx < N`). -/
noncomputable def q72 (N E C T r tx : Nat) (lib : Ops.Library) (H : Expr.Frame) (σ' σ₂ σ₃ : DistState)
    (x : Expr.Scalar) (σ₄ σ₅ : DistState) : Cursor :=
  Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib ((q71lt H σ' σ₂ σ₃ x σ₄).frame σ₅))
    (sync :: (bx0 Bool.true).drop 6) []

/-- The continuation of the patched `73` load cut. -/
def k72 (q : Cursor) : List (Option VeriTile.Triton.MemCell) → Except String Cursor
  | [some cell] => do
    let v ← MemCut.loadValue cell
    return {q with todo := .assign (.index `barrier_acq [.atIndex (.integer 0)]) v :: q.todo}
  | _ => .error "expected a single ld result"

/-- CANDIDATE (round 14). **Patched `71`–`73`, `tx < N`: the next event after the `DD:70` return is
the acquire load** `ld72Ev r tx`, a singleton group of the thread's own, with continuation `k72`. -/
theorem genK23_ld72_next (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (σ σ' σ₂ σ₃ σ₄ σ₅ : DistState) (x : Expr.Scalar) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) σ₅ =
      .emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ []
        (k72 (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅)) := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).signals Bool.false
      (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).todo = Bool.false)).2 σ₅]
  obtain ⟨ha, -⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).frame σ₅)
  have hc := acq_eval (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄).frame σ₅) (t := tx) (n := N) rfl rfl
  rw [decide_eq_true hlt] at hc
  rw [next72_lt (more := (bx0 Bool.true).drop 6) σ₅ rfl rfl rfl rfl ha hc, worker_agent,
    ld72_ok hlt _ σ σ' σ₂ σ₃ σ₄ σ₅ x (sync :: (bx0 Bool.true).drop 6)]
  rfl

/-- The cursor after the patched `73` load returned `v`. -/
noncomputable def q73 (N E C T r tx : Nat) (lib : Ops.Library) (H : Expr.Frame) (σ' σ₂ σ₃ : DistState)
    (x : Expr.Scalar) (σ₄ σ₅ : DistState) (v : Value) : Cursor :=
  {q72 N E C T r tx lib H σ' σ₂ σ₃ x σ₄ σ₅ with todo := asg73 v :: sync :: (bx0 Bool.true).drop 6}

theorem bv32_range (x : BitVec 32) : -2^31 ≤ x.toInt ∧ x.toInt < 2^31 :=
  ⟨by have := x.le_toInt; simpa using this, by have := x.toInt_lt; simpa using this⟩

theorem loadValue_range {cell : VeriTile.Triton.MemCell} {v : Value} (h : MemCut.loadValue cell = .ok v) :
    ∃ i, -2^31 ≤ i ∧ i < 2^31 ∧ v = MemCut.literal i := by
  unfold MemCut.loadValue at h
  repeat' split at h
  all_goals first
    | (cases h; rename_i hh; exact ⟨_, hh.1, hh.2, rfl⟩)
    | (cases h; exact ⟨_, (bv32_range _).1, (bv32_range _).2, rfl⟩)
    | cases h

/-- Round 14. **The load continuation either fails or assigns an int32**: a failed continuation
finishes the thread (`UWalk.stop`); otherwise the cursor has the assignment of `barrier_acq[0]`
in front of patched `74`. -/
theorem k72_spec (q : Cursor) (vs : List (Option VeriTile.Triton.MemCell)) :
    (∃ e, k72 q vs = .error e) ∨
      ∃ i, -2^31 ≤ i ∧ i < 2^31 ∧ k72 q vs = .ok {q with todo := asg73 (MemCut.literal i) :: q.todo} := by
  match vs with
  | [some cell] =>
    cases hv : MemCut.loadValue cell with
    | error e => exact .inl ⟨e, by simp only [k72, hv]; rfl⟩
    | ok v =>
      obtain ⟨i, h0, h1, rfl⟩ := loadValue_range hv
      exact .inr ⟨i, h0, h1, by simp only [k72, hv]; rfl⟩
  | [] => exact .inl ⟨_, rfl⟩
  | none :: _ => exact .inl ⟨_, rfl⟩
  | some _ :: _ :: _ => exact .inl ⟨_, rfl⟩

/-- The cursor after the patched `74` arrival (`tx < N`). -/
noncomputable def q74lt (N E C T r tx : Nat) (lib : Ops.Library) (H : Expr.Frame) (σ' σ₂ σ₃ : DistState)
    (x : Expr.Scalar) (σ₄ σ₅ : DistState) : Cursor :=
  (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib ((q71lt H σ' σ₂ σ₃ x σ₄).frame σ₅))
    ((bx0 Bool.true).drop 6) []).barrierNext sync 0

theorem asg73_site (i : Int) : Cursor.site [] (asg73 (MemCut.literal i)) = Bool.false := by
  unfold asg73 MemCut.literal; split <;> rfl

theorem asg73_nested (i : Int) : Macro.anyNestedList (Cursor.site []) [asg73 (MemCut.literal i)] = Bool.false := by
  unfold asg73 MemCut.literal; split <;> rfl

/-- CANDIDATE (round 14). **Patched `73`–`74`, `tx < N`: after the load returned an int32, the
assignment of `barrier_acq[0]` runs and the next event is the `T.sync_threads()` arrival**
`SyncCut.half ⟨r, [0]⟩ 128 0`. -/
theorem genK23_sync74_arrive_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ : DistState) (x : Expr.Scalar)
    {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
          (MemCut.literal i))) σ₆ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0, .noValue⟩ []
        (fun _ => .ok (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅)) := by
  have hcode : (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
      (MemCut.literal i)).code = [asg73 (MemCut.literal i)] := by
    show List.takeWhile (fun s => !Cursor.site [] s) (asg73 (MemCut.literal i) :: sync :: (bx0 Bool.true).drop 6) = _
    rw [List.takeWhile_cons_of_pos (by rw [asg73_site]; rfl),
      List.takeWhile_cons_of_neg (by simp [show Cursor.site [] sync = Bool.true from rfl])]
  have hrest : (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
      (MemCut.literal i)).rest = sync :: (bx0 Bool.true).drop 6 := by
    show List.dropWhile (fun s => !Cursor.site [] s) (asg73 (MemCut.literal i) :: sync :: (bx0 Bool.true).drop 6) = _
    rw [List.dropWhile_cons_of_pos (by rw [asg73_site]; rfl),
      List.dropWhile_cons_of_neg (by simp [show Cursor.site [] sync = Bool.true from rfl])]
  obtain ⟨m, hm⟩ := asg73_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    (F := (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
      (MemCut.literal i)).frame σ₆) (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) h0 h1
    (by unfold q73 q72; rw [acqFrame_eq]; rfl)
  have hh : hidesL (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).signals Bool.false (q73 N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).todo = Bool.false := by
    show hidesL [] Bool.false (asg73 (MemCut.literal i) :: sync :: (bx0 Bool.true).drop 6) = Bool.false
    unfold asg73 MemCut.literal; split <;> rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ hh).2 σ₆,
    next_flat σ₆ hcode hrest rfl (asg73_nested i) rfl rfl hm]
  have hn : SyncCut.threadsOf (Cursor.start ⟨m, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).names, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).fixed, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).floats⟩ ((bx0 Bool.true).drop 6) []).names = .ok 128 := by
    unfold q73 q72; rw [acqFrame_eq]; rfl
  have hk : SyncCut.phaseOf (Cursor.start ⟨m, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).names, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).fixed, ((q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅ (MemCut.literal i)).frame σ₆).floats⟩ ((bx0 Bool.true).drop 6) []).names = .ok 0 := by
    unfold q73 q72; rw [acqFrame_eq]; rfl
  simp only [show (q73 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅
    (MemCut.literal i)).signals = [] from rfl]
  rw [show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl

/-- CANDIDATE (round 14). **Patched `74`, `tx < N`: the return of `T.sync_threads()`**
`SyncCut.half ⟨r, [0]⟩ 128 1`; its continuation is before `DD:73` (`prefix73`). -/
theorem genK23_sync74_return_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ : DistState) (x : Expr.Scalar) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅)) σ₆ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1, .noValue⟩ []
        (fun _ => .ok ((Cursor.start ((q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
          σ' σ₂ σ₃ x σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) := by
  have hn : SyncCut.threadsOf (Cursor.start ((q74lt N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6)
      (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).signals).names =
      .ok 128 := by
    unfold q74lt; rw [acqFrame_eq]; rfl
  have hk : SyncCut.phaseOf (Cursor.start ((q74lt N E C T r tx (genLib plan N E C T r 0 tx)
      (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6)
      (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).signals).names =
      .ok 1 := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅).signals Bool.false (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅).todo = Bool.false)).2 σ₆,
    next_at_site (rest := (bx0 Bool.true).drop 6) σ₆ (rfl : (q74lt N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
      σ' σ₂ σ₃ x σ₄ σ₅).todo = sync :: (bx0 Bool.true).drop 6) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl
/-- Round 14. The patched `72`–`74` events of a CTA 0 thread: for `tx < N` the acquire load of
patched `73`, then the `T.sync_threads()` arrival and return of patched `74`. -/
def k23Sync3 (N r tx : Nat) : Trace :=
  (if tx < N then [(genAgent r 0 tx, ld72Ev r tx)] else []) ++
    [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)]

/-- Round 14. The walked trace of a CTA 0 thread through the patched `74` return. -/
def k23Own3 (N E r tx : Nat) : Trace := k23Own N r tx (k23Mid N E r tx) ++ k23Sync3 N r tx

theorem k23Own3_ge {N E r tx : Nat} (hge : N ≤ tx) : k23Own3 N E r tx = k23Own2 N E r tx := by
  rw [k23Own3, k23Own2, k23Sync3, k23Sync, if_neg (by omega), if_neg (by omega)]
  rfl

/-- CANDIDATE (round 14). **CTA 0, `tx < N`: the uniform walk from the `DD:70` return through the
patched `74` return**, at every memory: the load, then (unless the load continuation fails) the
`T.sync_threads()` arrival and return. -/
theorem genK23_uwalk71_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) {G : DistState → Prop}
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) (k23Sync3 N r tx) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun _ _ _ _ _ _ => .nil _)

/-- CANDIDATE (round 14). Every start of a CTA 0 thread walks `k23Own3 N E r tx` (through the
patched `74` return, for every `tx`), under `K23CellsInt`. -/
theorem genK23_uwalk3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23CellsInt N E r tx) pc
      (k23Own3 N E r tx) := by
  cases pc with
  | error e => exact .stop fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · exact genK23_uwalk_lt_tl plan env σ₀ hS hr htx hlt hNE hs (k23Sync3 N r tx)
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt plan env σ₀ hr htx hlt σ σ' σ₂ σ₃ σ₄ x)
    · rw [k23Own3_ge (by omega)]
      exact genK23_uwalk_ge plan env σ₀ hS hr htx (by omega) hs

/-- CANDIDATE (round 14). **`k23Own3` keeps the discipline under `K23Roster`**: the load is quiet,
and the patched `74` arrival and return are as in `k23Own2_disc`. -/
theorem k23Own3_disc {P : Type} {l : Launch P} {N E r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Own3 N E r tx) := by
  apply RosterDiscipline.of_count
  have hf : (k23Own3 N E r tx).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)] := by
    rw [k23Own3, k23Own, List.filter_append, List.filter_append, List.filter_append,
      show (k23Mid N E r tx).filter k23Count = [] from
        List.filter_eq_nil_iff.2 (fun y hy => by simp [k23Mid_quiet N E r tx y hy])]
    unfold k23Sync3
    split <;> rfl
  rw [hf]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, hb⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hb r 0 hr (Nat.succ_pos N)
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp at hi
  interval_cases i
  all_goals
    simp [BlocksCut.half, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 14). **The run-to-trace link for CTA 0 through the patched `74` return**:
`genK23_cta0_link` with `k23Own3`. -/
theorem genK23_cta0_link3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23CellsInt N E r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own3 N E r tx ∨
      k23Own3 N E r tx <+: ownOf (genAgent r 0 tx) f.trace :=
  (Run.k23_ownWalk (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk3 plan env σ₀ hS hr htx hNE pc hs) hG run).1

/-- CANDIDATE (round 14). **`genK23_cta0_rosters` with `k23Own3`**: the not-past hypothesis `hin` now
allows every CTA 0 thread to run through the patched `74` return. Not covered: runs in which a
CTA 0 thread ran past it (`prefix73` and after), and the CTAs `bx ≥ 1` (`K23BxRestRoster`). -/
theorem genK23_cta0_rosters3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hin : ∀ r tx, r < N → tx < 128 →
      ownOf (genAgent r 0 tx) f.trace <+: k23Own3 N E r tx) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own3_disc hr htx hro).of_prefix (hin r tx hr htx)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

#axiomsClean k23Run_snoc
#axiomsClean FireGroup.k23Shape
#axiomsClean ownOf_append
#axiomsClean trace_append
#axiomsClean LinkInv.step
#axiomsClean Run.k23_ownWalk
#axiomsClean acq_run
#axiomsClean walk71_ge
#axiomsClean acq_eval
#axiomsClean genK23_sync74_arrive_ge
#axiomsClean genK23_sync74_return_ge
#axiomsClean k23Own2_disc
#axiomsClean k23Mid_quiet
#axiomsClean genK23_next_error
#axiomsClean genK23_uwalk_iters
#axiomsClean genK23_uwalk_lt
#axiomsClean genK23_uwalk_ge
#axiomsClean genK23_uwalk
#axiomsClean genK23_threads
#axiomsClean genK23_cta0_link
#axiomsClean genK23_cta0_rosters
#axiomsClean genK23_cta0_run_ge74
#axiomsClean pathTrace_run_ge74
#print axioms Run.k23_ownWalk
#print axioms genK23_sync74_arrive_ge
#print axioms genK23_sync74_return_ge
#print axioms k23Own2_disc
#print axioms genK23_uwalk
#print axioms genK23_cta0_link
#print axioms genK23_cta0_rosters

#axiomsClean acqFrame_eq
#axiomsClean ldAcq_eq
#axiomsClean select_dense1
#axiomsClean resolveLd_acq_eq
#axiomsClean subscripts_zero
#axiomsClean ld72_ok
#axiomsClean walk71_lt
#axiomsClean next72_lt
#axiomsClean eval_literal
#axiomsClean asg73_run
#axiomsClean next_flat
#axiomsClean genK23_ld72_next
#axiomsClean bv32_range
#axiomsClean loadValue_range
#axiomsClean k72_spec
#axiomsClean asg73_site
#axiomsClean asg73_nested
#axiomsClean genK23_sync74_arrive_lt
#axiomsClean genK23_sync74_return_lt
#axiomsClean genK23_uwalk_lt_tl
#axiomsClean k23Own3_ge
#axiomsClean genK23_uwalk71_lt
#axiomsClean genK23_uwalk3
#axiomsClean k23Own3_disc
#axiomsClean genK23_cta0_link3
#axiomsClean genK23_cta0_rosters3
#print axioms genK23_ld72_next
#print axioms genK23_sync74_arrive_lt
#print axioms genK23_uwalk3
#print axioms k23Own3_disc
#print axioms genK23_cta0_link3
#print axioms genK23_cta0_rosters3

/-! ## Round 15: `DD:73`–`DD:87` (`prefix73`, `expert80`, the second `T.sync_threads()`) -/

/-- The int32 truncation `Expr.read` applies to an int cell. -/
def nw (z : Int) : Int := (Int32.ofInt z).toInt

theorem nw_of {x : Int} (h0 : -2^31 ≤ x) (h1 : x < 2^31) : nw x = x := Int32.toInt_ofInt_of_le h0 h1

/-- `psum f k = f 0 + ⋯ + f (k - 1)`. -/
def psum (f : Nat → Int) : Nat → Int
  | 0 => 0
  | k + 1 => psum f k + f k

def In32 (x : Int) : Prop := -2^31 ≤ x ∧ x < 2^31

def prbAddr (N r tx j : Nat) : Addr := ⟨.global r, ⟨"per_rank_buffer"⟩, j * N + tx⟩

open private Expr.read Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem eval_idx2 {g : Expr.Frame} {n : Name} {v : Expr.Region} {R C i j : Nat} {iv jv : Value} {z : Int}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [R, C])
    (hd : v.dtype = .int) (h64 : v.int64 = Bool.false)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hj : Expr.eval g jv = .ok (.integer (j : Int)))
    (hiR : i < R) (hjC : j < C)
    (hz : (g.memory.cell {v.base with offset := v.base.offset + i * C + j}).readAs .int = some z) :
    Expr.eval g (.index n [.atIndex iv, .atIndex jv]) = .ok (.integer (nw z)) := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax hd h64 hz
  subst hax hd h64
  have hiR' : (i : Int) < R := by exact_mod_cast hiR
  have hjC' : (j : Int) < C := by exact_mod_cast hjC
  simp only [Expr.eval, Expr.subscripts, hi, hj]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiR', hjC',
    bind, Except.bind, pure, Except.pure]
  unfold Expr.read
  simp [hz, Expr.narrow, nw, bind, Except.bind, pure, Except.pure]

open private Expr.assign Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem assign_idx2 {g : Expr.Frame} {n : Name} {v : Expr.Region} {R C i j : Nat} {iv jv : Value} {x : Int}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [R, C])
    (hd : v.dtype = .int) (h64 : v.int64 = Bool.false)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hj : Expr.eval g jv = .ok (.integer (j : Int)))
    (hiR : i < R) (hjC : j < C) :
    Expr.assign g (.index n [.atIndex iv, .atIndex jv]) (.integer x) =
      .ok {g with memory := (g.memory.putCell ({v.base with offset := v.base.offset + i * C + j})
        (VeriTile.Triton.MemCell.of .int (nw x)))} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax hd h64
  subst hax hd h64
  have hiR' : (i : Int) < R := by exact_mod_cast hiR
  have hjC' : (j : Int) < C := by exact_mod_cast hjC
  unfold Expr.assign
  simp only [Expr.subscripts, hi, hj]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiR', hjC', Expr.narrow, nw,
    bind, Except.bind, pure, Except.pure, Nat.add_assoc]

/-- The body of `DD:74`'s loop. -/
def upd73 : Statement :=
  .update (.index `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)]) .add
    (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `i) (.integer 1)), .atIndex (.ident `tx)])

def body73 : List Statement := [upd73]

def loop73 : Statement := .loop [`i] `T.serial [.pos (.integer 1), .pos (.ident `num_ranks)] body73

def l73 : LoopForm := ⟨.serial, [⟨`i, .integer 1, .ident `num_ranks, .integer 1⟩], body73⟩

theorem loopForm73 : loop73.loopForm = .ok l73 := rfl

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlan73 {F : Expr.Frame} {N : Nat}
    (hk : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hi : F.fixed.contains `i = Bool.false) :
    loopPlan F l73 = .ok ((List.range (N - 1)).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))]) := by
  have h1 : intBound F (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hs : intBound F (.ident `num_ranks) = .ok N := by
    simp [intBound, Expr.eval, hk, bind, Except.bind, pure, Except.pure]
  have hn : ¬ `i ∈ F.fixed := by simpa using hi
  have hd : ((N : Int) - 1).toNat = N - 1 := by omega
  have hfm : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
    intro l; induction l <;> simp_all
  simp [loopPlan, loopPlanWith, l73, h1, hs, hn, hd, bind, Except.bind, pure, Except.pure]
  rw [hfm, List.map_map]
  exact List.map_congr_left (fun a _ => by simp [Int.add_comm])

theorem stepFx_run' (s : Statement) (f : Expr.Frame) : (stepFx s).run f = Expr.step f s := rfl

theorem lookup_cons_ne {n m : Name} {s : Expr.Scalar} {l : List (Name × Expr.Scalar)} (h : (n == m) = Bool.false) :
    List.lookup n ((m, s) :: l) = List.lookup n l := by simp [List.lookup, h]

theorem stmts_single {ctx : Worker} {lib : Ops.Library} (s : Statement) (g : Expr.Frame) :
    (stmtsFx ctx [s] lib).run g = (stmtFx ctx s lib).run g := by
  show (stmtFx ctx s lib).run g >>= Fx.ok.run = _
  cases (stmtFx ctx s lib).run g <;> rfl

theorem prbAddr_ne {N r tx j j' : Nat} (hN : 0 < N) (h : j ≠ j') : prbAddr N r tx j ≠ prbAddr N r tx j' := by
  intro e
  have := congrArg Addr.offset e
  simp only [prbAddr] at this
  exact h (Nat.eq_of_mul_eq_mul_right hN (Nat.add_right_cancel this))

open private Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_sub1 {g : Expr.Frame} {n : Name} {k : Nat} (h : g.names.lookup n = some (.integer ((k + 1 : Nat) : Int)))
    (hk : k + 1 < 2^31) :
    Expr.eval g (.binary .sub (.ident n) (.integer 1)) = .ok (.integer (k : Int)) := by
  have c1 : (-2147483648 : Int) ≤ ((k + 1 : Nat) : Int) - 1 := by omega
  have c2 : ((k + 1 : Nat) : Int) - 1 < 2147483648 := by omega
  simp only [Expr.eval, h]
  simp [Expr.binary, Expr.intOf, Expr.signed, Expr.int32, bind, Except.bind, pure, Except.pure]
  omega

/-- One iteration of the `DD:74` loop (`i = k + 1`): `per_rank_buffer[k + 1, tx] += per_rank_buffer[k, tx]`. -/
theorem iter73_step {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx k : Nat} {m : DistState} {a b : Int}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < N) (hk : k + 1 < N) (hN : N < 2^31)
    (ha : (m.cell (prbAddr N r tx (k + 1))).readAs .int = some a)
    (hb : (m.cell (prbAddr N r tx k)).readAs .int = some b)
    (h0 : -2^31 ≤ nw a + nw b) (h1 : nw a + nw b < 2^31) :
    (Fx.scope [(`i, Expr.Scalar.integer ((k + 1 : Nat) : Int))] (stmtsFx ctx body73 lib)).run {F with memory := m} =
      .ok {F with memory := m.putCell (prbAddr N r tx (k + 1)) (VeriTile.Triton.MemCell.of .int (nw a + nw b))} := by
  rw [Unroll.scope_run]
  have hpb' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `per_rank_buffer =
      some (.region (view r "per_rank_buffer" [N, N])) := (lookup_i (l := F.names) rfl).trans hpb
  have ht' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `tx = some (.integer (tx : Int)) :=
    (lookup_i (l := F.names) rfl).trans ht
  have hi' : (Unroll.enter {F with memory := m} `i (k + 1)).names.lookup `i = some (.integer ((k + 1 : Nat) : Int)) := by
    simp [Unroll.enter]
  have e1 := eval_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := N) (i := k + 1) (j := tx)
    (z := a) hpb' rfl rfl rfl (eval_ident hi') (eval_ident ht') hk htx (by simpa [view, prbAddr, Unroll.enter] using ha)
  have e2 := eval_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := N) (i := k) (j := tx)
    (z := b) hpb' rfl rfl rfl (eval_sub1 hi' (by omega)) (eval_ident ht') (by omega) htx
    (by simpa [view, prbAddr, Unroll.enter] using hb)
  have e3 := assign_idx2 (g := Unroll.enter {F with memory := m} `i (k + 1)) (R := N) (C := N) (i := k + 1) (j := tx)
    (x := nw a + nw b) hpb' rfl rfl rfl (eval_ident hi') (eval_ident ht') hk htx
  rw [show body73 = [upd73] from rfl, stmts_single, show stmtFx ctx upd73 lib = stepFx upd73 from rfl]
  have c0 : (-2147483648 : Int) ≤ nw a + nw b := by simpa using h0
  have c1 : nw a + nw b < 2147483648 := by simpa using h1
  rw [stepFx_run', upd73, Expr.step, e1]
  simp only [bind, Except.bind, e2, binary_add c0 c1, e3]
  simp [Unroll.enter, nw_of h0 h1, view, prbAddr]

/-- The `DD:74` loop invariant after `k` iterations. -/
def Inv73 (N r tx : Nat) (z : Nat → Int) (m : DistState) (k : Nat) : Prop :=
  ∀ j < N, ∃ v, (m.cell (prbAddr N r tx j)).readAs .int = some v ∧
    nw v = if j ≤ k then psum (fun j => nw (z j)) (j + 1) else nw (z j)

theorem fold73 {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat} {z : Nat → Int}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < N) (hN : N < 2^31)
    (hz : ∀ j < N, (F.memory.cell (prbAddr N r tx j)).readAs .int = some (z j))
    (hs : ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) :
    ∀ n, n + 1 ≤ N → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer ((j + 1 : Nat) : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx body73 lib)).run acc) F = .ok {F with memory := m} ∧
      Inv73 N r tx z m n ∧ ∀ p : Addr, p.region ≠ ⟨"per_rank_buffer"⟩ → m.cell p = F.memory.cell p
  | 0, _ => ⟨F.memory, rfl, fun j hj => ⟨z j, hz j hj, by
      by_cases h : j = 0
      · subst h; simp [psum]
      · rw [if_neg (by omega)]⟩, fun _ _ => rfl⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hinv, hkeep⟩ := fold73 hpb ht htx hN hz hs n (by omega)
    obtain ⟨a, ha, ea⟩ := hinv (n + 1) (by omega)
    obtain ⟨b, hb, eb⟩ := hinv n (by omega)
    rw [if_neg (by omega)] at ea
    rw [if_pos (le_refl _)] at eb
    have hsum : nw a + nw b = psum (fun j => nw (z j)) (n + 2) := by
      rw [ea, eb]; simp only [psum]; ring
    obtain ⟨h0, h1⟩ := hs (n + 2) hn
    rw [← hsum] at h0 h1
    refine ⟨m.putCell (prbAddr N r tx (n + 1)) (VeriTile.Triton.MemCell.of .int (nw a + nw b)), ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iter73_step hpb ht htx (by omega) hN ha hb h0 h1]
      rfl
    · intro j hj
      by_cases e : j = n + 1
      · subst e
        refine ⟨nw a + nw b, by simp, ?_⟩
        rw [nw_of h0 h1, if_pos (le_refl _), hsum]
      · rw [DistState.cell_putCell_ne _ (prbAddr_ne (by omega) e)]
        obtain ⟨v, hv, ev⟩ := hinv j hj
        refine ⟨v, hv, ?_⟩
        rw [ev]
        by_cases hj' : j ≤ n
        · rw [if_pos hj', if_pos (by omega)]
        · rw [if_neg hj', if_neg (by omega)]
    · intro p hp
      rw [DistState.cell_putCell_ne _ (fun e => hp (by rw [e]; rfl)), hkeep p hp]


open private Expr.read Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem eval_idx1 {g : Expr.Frame} {n : Name} {v : Expr.Region} {L i : Nat} {iv : Value} {z : Int}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [L])
    (hd : v.dtype = .int) (h64 : v.int64 = Bool.false)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hiL : i < L)
    (hz : (g.memory.cell {v.base with offset := v.base.offset + i}).readAs .int = some z) :
    Expr.eval g (.index n [.atIndex iv]) = .ok (.integer (nw z)) := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax hd h64 hz
  subst hax hd h64
  have hiL' : (i : Int) < L := by exact_mod_cast hiL
  simp only [Expr.eval, Expr.subscripts, hi]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiL',
    bind, Except.bind, pure, Except.pure]
  unfold Expr.read
  simp [hz, Expr.narrow, nw, bind, Except.bind, pure, Except.pure]

open private Expr.assign Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
theorem assign_idx1 {g : Expr.Frame} {n : Name} {v : Expr.Region} {L i : Nat} {iv : Value} {x : Int}
    (hb : g.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [L])
    (hd : v.dtype = .int) (h64 : v.int64 = Bool.false)
    (hi : Expr.eval g iv = .ok (.integer (i : Int))) (hiL : i < L) :
    Expr.assign g (.index n [.atIndex iv]) (.integer x) =
      .ok {g with memory := (g.memory.putCell ({v.base with offset := v.base.offset + i}) (VeriTile.Triton.MemCell.of .int (nw x)))} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax hd h64
  subst hax hd h64
  have hiL' : (i : Int) < L := by exact_mod_cast hiL
  unfold Expr.assign
  simp only [Expr.subscripts, hi]
  simp [Expr.lookupView, hb, Expr.integer, Expr.Region.select, Expr.denseAxes, hiL', Expr.narrow, nw,
    bind, Except.bind, pure, Except.pure]

/-- The `sum` allocation of `DD:80`. -/
def sumRegion (N E C T r tx : Nat) : Expr.Region :=
  { base := ⟨.local ⟨r, [0]⟩ tx, ⟨(genArgs N E C T r 0 tx).worker.storage `sum⟩, 0⟩,
    axes := Expr.denseAxes [1], dtype := .int, int64 := Bool.false }

def sumAlloc : Statement := .assign (.variable `sum) (.call `T.alloc_local [.pos (.list [.integer 1]), .pos (.string "int32")])

theorem sum_run {N E C T r tx : Nat} (lib : Ops.Library) (F : Expr.Frame) :
    (stmtFx (genArgs N E C T r 0 tx).worker sumAlloc lib).run F =
      .ok ⟨F.memory, (`sum, .region (sumRegion N E C T r tx)) :: F.names, `sum :: F.fixed, F.floats⟩ := rfl

def pebAddr (N E r tx j : Nat) : Addr := ⟨.global r, ⟨"per_expert_buffer"⟩, j * (E / N) + tx⟩

def upd80 : Statement :=
  .update (.index `sum [.atIndex (.integer 0)]) .add (.index `per_expert_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)])

def l80 : LoopForm := ⟨.serial, [⟨`i, .integer 0, .ident `num_ranks, .integer 1⟩], [upd80]⟩

open private intBound from VeriTile.TileLang.Exec.Stmt in
theorem loopPlan80 {F : Expr.Frame} {N : Nat}
    (hk : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hi : F.fixed.contains `i = Bool.false) :
    loopPlan F l80 = .ok ((List.range N).map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))]) := by
  have h0 : intBound F (.integer 0) = .ok 0 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have h1 : intBound F (.integer 1) = .ok 1 := by
    simp [intBound, Expr.eval, bind, Except.bind, pure, Except.pure]
  have hs : intBound F (.ident `num_ranks) = .ok N := by
    simp [intBound, Expr.eval, hk, bind, Except.bind, pure, Except.pure]
  have hn : ¬ `i ∈ F.fixed := by simpa using hi
  have hfm : ∀ l : List Nat, List.flatMap (fun (a : Nat) => [(a : Int)]) l = l.map (fun (a : Nat) => (a : Int)) := by
    intro l; induction l <;> simp_all
  simp [loopPlan, loopPlanWith, l80, h0, h1, hs, hn, hfm, bind, Except.bind, pure, Except.pure]

def sumAddr (N E C T r tx : Nat) : Addr := (sumRegion N E C T r tx).base

theorem sumAddr_ne_peb {N E C T r tx j : Nat} : pebAddr N E r tx j ≠ sumAddr N E C T r tx := by
  simp [pebAddr, sumAddr, sumRegion]

/-- One iteration of the `DD:82` loop: `sum[0] += per_expert_buffer[k, tx]`. -/
theorem iter80_step {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N E C T r tx k : Nat} {m : DistState} {s w : Int}
    (hsum : F.names.lookup `sum = some (.region (sumRegion N E C T r tx)))
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < E / N) (hk : k < N)
    (hs : (m.cell (sumAddr N E C T r tx)).readAs .int = some s)
    (hw : (m.cell (pebAddr N E r tx k)).readAs .int = some w)
    (h0 : -2^31 ≤ nw s + nw w) (h1 : nw s + nw w < 2^31) :
    (Fx.scope [(`i, Expr.Scalar.integer (k : Int))] (stmtsFx ctx [upd80] lib)).run {F with memory := m} =
      .ok {F with memory := m.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (nw s + nw w))} := by
  rw [Unroll.scope_run]
  have hsum' : (Unroll.enter {F with memory := m} `i k).names.lookup `sum =
      some (.region (sumRegion N E C T r tx)) := (lookup_i (l := F.names) rfl).trans hsum
  have hpe' : (Unroll.enter {F with memory := m} `i k).names.lookup `per_expert_buffer =
      some (.region (view r "per_expert_buffer" [N, E / N])) := (lookup_i (l := F.names) rfl).trans hpe
  have ht' : (Unroll.enter {F with memory := m} `i k).names.lookup `tx = some (.integer (tx : Int)) :=
    (lookup_i (l := F.names) rfl).trans ht
  have hi' : (Unroll.enter {F with memory := m} `i k).names.lookup `i = some (.integer (k : Int)) := by
    simp [Unroll.enter]
  have e1 := eval_idx1 (g := Unroll.enter {F with memory := m} `i k) (L := 1) (i := 0) (z := s) hsum' rfl rfl rfl
    (eval_int (n := 0) (by norm_num)) (by norm_num) (by simpa [sumAddr, sumRegion, Unroll.enter] using hs)
  have e2 := eval_idx2 (g := Unroll.enter {F with memory := m} `i k) (R := N) (C := E / N) (i := k) (j := tx)
    (z := w) hpe' rfl rfl rfl (eval_ident hi') (eval_ident ht') hk htx (by simpa [view, pebAddr, Unroll.enter] using hw)
  have e3 := assign_idx1 (g := Unroll.enter {F with memory := m} `i k) (L := 1) (i := 0) (x := nw s + nw w) hsum' rfl rfl rfl
    (eval_int (n := 0) (by norm_num)) (by norm_num)
  rw [stmts_single, show stmtFx ctx upd80 lib = stepFx upd80 from rfl]
  have c0 : (-2147483648 : Int) ≤ nw s + nw w := by simpa using h0
  have c1 : nw s + nw w < 2147483648 := by simpa using h1
  rw [stepFx_run', upd80, Expr.step, e1]
  simp only [bind, Except.bind, e2, binary_add c0 c1, e3]
  simp [Unroll.enter, nw_of h0 h1, sumAddr, sumRegion]

theorem fold80 {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N E C T r tx : Nat} {w : Nat → Int}
    (hsum : F.names.lookup `sum = some (.region (sumRegion N E C T r tx)))
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < E / N) (hN : N < 2^31)
    (h0 : (F.memory.cell (sumAddr N E C T r tx)).readAs .int = some 0)
    (hw : ∀ j < N, (F.memory.cell (pebAddr N E r tx j)).readAs .int = some (w j))
    (hs : ∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) :
    ∀ n, n ≤ N → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx [upd80] lib)).run acc) F = .ok {F with memory := m} ∧
      (m.cell (sumAddr N E C T r tx)).readAs .int = some (psum (fun j => nw (w j)) n) ∧
      ∀ j < N, (m.cell (pebAddr N E r tx j)).readAs .int = some (w j)
  | 0, _ => ⟨F.memory, rfl, by simpa [psum] using h0, hw⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hsm, hwm⟩ := fold80 hsum hpe ht htx hN h0 hw hs n (by omega)
    have hps : psum (fun j => nw (w j)) (n + 1) = nw (psum (fun j => nw (w j)) n) + nw (w n) := by
      obtain ⟨a0, a1⟩ := hs n (by omega)
      rw [nw_of a0 a1]; rfl
    obtain ⟨c0, c1⟩ := hs (n + 1) hn
    rw [hps] at c0 c1
    refine ⟨m.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (nw (psum (fun j => nw (w j)) n) + nw (w n))), ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iter80_step hsum hpe ht htx (by omega) hsm (hwm n (by omega)) c0 c1]
      rfl
    · rw [hps]; simp
    · intro j hj
      rw [DistState.cell_putCell_ne _ sumAddr_ne_peb, hwm j hj]

theorem lookup_sum {n : Name} {s : Expr.Scalar} {l : List (Name × Expr.Scalar)} (h : (n == `sum) = Bool.false) :
    List.lookup n ((`sum, s) :: l) = List.lookup n l := by simp [List.lookup, h]

theorem branch_run {ctx : Worker} {lib : Ops.Library} {c : Value} {y n : List Statement} {g : Expr.Frame} {b : Bool}
    (h : Expr.eval g c = .ok (.boolean b)) :
    (stmtFx ctx (.branch c y n) lib).run g = (if b then stmtsFx ctx y lib else stmtsFx ctx n lib).run g := by
  show (Fx.cond (Expr.eval · c) _ _).run g = _
  simp only [Fx.cond]
  rw [h]
  rfl

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
theorem eval_eq_ii {f : Expr.Frame} {a b : Name} {x y : Nat} (ha : f.names.lookup a = some (.integer (x : Int)))
    (hb : f.names.lookup b = some (.integer (y : Int))) :
    Expr.eval f (.binary .eq (.ident a) (.ident b)) = .ok (.boolean ((x : Int) == (y : Int))) := by
  rw [Expr.eval, eval_ident ha, eval_ident hb]
  · simp [Expr.binary, Expr.intOf, pure, Except.pure, bind, Except.bind]
  all_goals (intro h; cases h)

theorem eval_lt_ii {f : Expr.Frame} {a b : Name} {x y : Nat} (ha : f.names.lookup a = some (.integer (x : Int)))
    (hb : f.names.lookup b = some (.integer (y : Int))) :
    Expr.eval f (.binary .lt (.ident a) (.ident b)) = .ok (.boolean (decide (x < y))) := by
  rw [Expr.eval, eval_ident ha, eval_ident hb]
  · exact binary_lt (fl := f.floats)
  all_goals (intro h; cases h)

def eq73 : Statement := .branch (.binary .eq (.ident `tx) (.ident `rank))
  [.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
     (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])] []

theorem prefix73_eq : prefix73 = .branch (.binary .lt (.ident `tx) (.ident `num_ranks)) [loop73, eq73] [] := rfl

/-- Round 15. **`DD:73`–`DD:77` run** under the column-sum part of `K23SumsInt`; they change only
`per_rank_buffer` and `moe_recv_counter_mapped`. -/
theorem prefix73_run {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (hmc : F.names.lookup `moe_recv_counter_mapped = some (.region (view r "moe_recv_counter_mapped" [1])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hrk : F.names.lookup `rank = some (.integer (r : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hz : tx < N → ∃ z : Nat → Int, (∀ j < N, (F.memory.cell (prbAddr N r tx j)).readAs .int = some (z j)) ∧
       ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) :
    ∃ m, (stmtFx ctx prefix73 lib).run F = .ok {F with memory := m} ∧
      ∀ p : Addr, p.region ≠ ⟨"per_rank_buffer"⟩ → p.region ≠ ⟨"moe_recv_counter_mapped"⟩ →
        m.cell p = F.memory.cell p := by
  rw [prefix73_eq, branch_run (eval_lt_ii ht hn)]
  by_cases htx : tx < N
  · obtain ⟨z, hz, hs⟩ := hz htx
    rw [if_pos (by simpa using htx)]
    obtain ⟨m, hm, hinv, hkeep⟩ := fold73 (ctx := ctx) (lib := lib) hpb ht htx hN hz hs (N - 1) (by omega)
    have hl : (stmtFx ctx loop73 lib).run F = .ok {F with memory := m} := by
      show loopPlan F l73 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx body73 lib)) plan).run F) = _
      rw [loopPlan73 hn hi, ok_bind', Fx.iter_run]
      exact hm
    have hrun : (stmtsFx ctx [loop73, eq73] lib).run F = (stmtsFx ctx [eq73] lib).run {F with memory := m} := by
      show (stmtFx ctx loop73 lib).run F >>= (stmtsFx ctx [eq73] lib).run = _
      rw [hl, ok_bind']
    rw [hrun, stmts_single, eq73, branch_run (eval_eq_ii (f := {F with memory := m}) ht hrk)]
    by_cases e : tx = r
    · subst e
      rw [if_pos (by simp)]
      obtain ⟨v, hv, -⟩ := hinv (N - 1) (by omega)
      have hN1 : ({F with memory := m} : Expr.Frame).names.lookup `num_ranks =
          some (.integer ((N - 1 + 1 : Nat) : Int)) := by
        rw [Nat.sub_add_cancel (by omega)]; exact hn
      have e1 := eval_idx2 (g := {F with memory := m}) (R := N) (C := N) (i := N - 1) (j := tx) (z := v) hpb rfl rfl rfl
        (eval_sub1 hN1 (by omega)) (eval_ident hrk) (by omega) htx (by simpa [view, prbAddr] using hv)
      have e2 := assign_idx1 (g := {F with memory := m}) (L := 1) (i := 0) (x := nw v) hmc rfl rfl rfl
        (eval_int (n := 0) (by norm_num)) (by norm_num)
      rw [stmts_single, show stmtFx ctx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
        (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) lib =
        stepFx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
        (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) from rfl]
      rw [stepFx_run', Expr.step, e1, ok_bind', e2]
      exact ⟨_, rfl, fun p h1 h2 => by
        rw [DistState.cell_putCell_ne _ (fun e => h2 (by rw [e]; rfl)), hkeep p h1]⟩
    · rw [if_neg (by simpa using e)]
      exact ⟨m, rfl, fun p h1 _ => hkeep p h1⟩
  · rw [if_neg (by simpa using htx)]
    exact ⟨F.memory, rfl, fun _ _ _ => rfl⟩

def sumZero : Statement := .assign (.index `sum [.atIndex (.integer 0)]) (.integer 0)
def loop80 : Statement := .loop [`i] `T.serial [.pos (.integer 0), .pos (.ident `num_ranks)] [upd80]
def sumCeil : Statement := .assign (.index `sum [.atIndex (.integer 0)])
  (.binary .mul (.call `T.ceildiv [.pos (.index `sum [.atIndex (.integer 0)]), .pos (.ident `expert_alignment)])
    (.ident `expert_alignment))
def moeW : Statement :=
  .assign (.index `moe_recv_expert_counter_mapped [.atIndex (.ident `tx)]) (.index `sum [.atIndex (.integer 0)])

theorem expert80_eq : expert80 =
    .branch (.binary .lt (.ident `tx) (.ident `num_local_experts)) [sumAlloc, sumZero, loop80, sumCeil, moeW] [] := rfl

theorem fdiv_range {a A : Int} (hA : 0 < A) (h0 : -2^31 ≤ a) (h1 : a < 2^31) :
    -2^31 ≤ a.fdiv A ∧ a.fdiv A < 2^31 := by
  rw [Int.fdiv_eq_ediv_of_nonneg _ hA.le]
  have e1 := Int.ediv_mul_le a (ne_of_gt hA)
  have e2 := Int.lt_ediv_add_one_mul_self a hA
  constructor <;> nlinarith

/-- The frame after `DD:80`–`DD:86`: `sum` is allocated iff `tx < E / N`. -/
def add80 (N E C T r tx : Nat) (F : Expr.Frame) (m : DistState) : Expr.Frame :=
  if tx < E / N then ⟨m, (`sum, .region (sumRegion N E C T r tx)) :: F.names, `sum :: F.fixed, F.floats⟩
  else {F with memory := m}

/-- Round 15. **`DD:80`–`DD:86` run** under the expert-sum part of `K23SumsInt`. -/
theorem expert80_run {lib : Ops.Library} {F : Expr.Frame} {N E C A T r tx : Nat}
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (hme : F.names.lookup `moe_recv_expert_counter_mapped =
      some (.region (view r "moe_recv_expert_counter_mapped" [E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hle : F.names.lookup `num_local_experts = some (.integer ((E / N : Nat) : Int)))
    (ha : F.names.lookup `expert_alignment = some (.integer (A : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hw : tx < E / N → ∃ w : Nat → Int, (∀ j < N, (F.memory.cell (pebAddr N E r tx j)).readAs .int = some (w j)) ∧
      (∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) ∧ 0 < A ∧
      psum (fun j => nw (w j)) N + A < 2^31 ∧
      In32 ((psum (fun j => nw (w j)) N + A - 1).fdiv A * A)) :
    ∃ m, (stmtFx (genArgs N E C T r 0 tx).worker expert80 lib).run F = .ok (add80 N E C T r tx F m) := by
  rw [expert80_eq, branch_run (eval_lt_ii ht hle)]
  by_cases htx : tx < E / N
  · obtain ⟨w, hw, hs, hA, hsa, hq⟩ := hw htx
    rw [if_pos (by simpa using htx)]
    let F1 : Expr.Frame := ⟨F.memory, (`sum, .region (sumRegion N E C T r tx)) :: F.names, `sum :: F.fixed, F.floats⟩
    have hsum1 : F1.names.lookup `sum = some (.region (sumRegion N E C T r tx)) := by simp [F1]
    have hpe1 : F1.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])) :=
      (lookup_sum rfl).trans hpe
    have hme1 : F1.names.lookup `moe_recv_expert_counter_mapped =
        some (.region (view r "moe_recv_expert_counter_mapped" [E / N])) := (lookup_sum rfl).trans hme
    have ht1 : F1.names.lookup `tx = some (.integer (tx : Int)) := (lookup_sum rfl).trans ht
    have hn1 : F1.names.lookup `num_ranks = some (.integer (N : Int)) := (lookup_sum rfl).trans hn
    have ha1 : F1.names.lookup `expert_alignment = some (.integer (A : Int)) := (lookup_sum rfl).trans ha
    have hi1 : F1.fixed.contains `i = Bool.false := by simpa [F1] using hi
    -- `sum[0] = 0`
    have z2 := assign_idx1 (g := F1) (L := 1) (i := 0) (x := 0) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
    let F2 : Expr.Frame := {F1 with memory := F.memory.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int 0)}
    have hz2 : (stmtFx (genArgs N E C T r 0 tx).worker sumZero lib).run F1 = .ok F2 := by
      rw [show stmtFx (genArgs N E C T r 0 tx).worker sumZero lib = stepFx sumZero from rfl]
      rw [stepFx_run', sumZero, Expr.step]
      simp only [bind, Except.bind, eval_int (f := F1) (n := 0) (by norm_num), Nat.cast_zero, z2]
      simp [F2, F1, sumAddr, sumRegion, nw]
    -- the `DD:82` loop
    obtain ⟨m3, hm3, hs3, -⟩ := fold80 (ctx := (genArgs N E C T r 0 tx).worker) (lib := lib) (F := F2)
      hsum1 hpe1 ht1 htx hN (by simp [F2]) (fun j hj => by
        rw [show F2.memory = _ from rfl, DistState.cell_putCell_ne _ sumAddr_ne_peb]; exact hw j hj) hs N le_rfl
    have hl3 : (stmtFx (genArgs N E C T r 0 tx).worker loop80 lib).run F2 = .ok {F2 with memory := m3} := by
      show loopPlan F2 l80 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx _ [upd80] lib)) plan).run F2) = _
      rw [loopPlan80 (F := F2) hn1 hi1, ok_bind', Fx.iter_run]
      exact hm3
    -- `sum[0] = T.ceildiv(sum[0], A) * A`
    set S := psum (fun j => nw (w j)) N with hS
    obtain ⟨s0, s1⟩ := hs N le_rfl
    have hc := ceildiv_eval (g := {F2 with memory := m3}) (a := .index `sum [.atIndex (.integer 0)]) (b := .ident `expert_alignment)
      (x := S) (y := A)
      (by rw [eval_idx1 (g := {F2 with memory := m3}) (L := 1) (i := 0) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
            (by simpa [sumAddr, sumRegion] using hs3), nw_of s0 s1])
      (eval_ident ha1) (by exact_mod_cast hA) hsa (by omega)
      (fdiv_range (by exact_mod_cast hA) (by omega) (by omega)).1 (fdiv_range (by exact_mod_cast hA) (by omega) (by omega)).2
    set q := (S + A - 1).fdiv A with hq'
    obtain ⟨q0, q1⟩ := hq
    have z4 := assign_idx1 (g := {F2 with memory := m3}) (L := 1) (i := 0) (x := q * A) hsum1 rfl rfl rfl
      (eval_int (n := 0) (by norm_num)) (by norm_num)
    have hz4 : (stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib).run {F2 with memory := m3} =
        .ok {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))} := by
      rw [show stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib = stepFx sumCeil from rfl]
      have c0 : (-2147483648 : Int) ≤ q * A := by simpa using q0
      have c1 : q * A < 2147483648 := by simpa using q1
      rw [stepFx_run', sumCeil, Expr.step]
      simp only [bind, Except.bind, eval_mul, hc, eval_ident (f := {F2 with memory := m3}) ha1, binary_mul c0 c1, z4]
      simp [nw_of q0 q1, sumAddr, sumRegion]
    -- `moe_recv_expert_counter_mapped[tx] = sum[0]`
    have hr5 := eval_idx1 (g := {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))})
      (L := 1) (i := 0) (z := q * A) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
      (by simp [sumAddr, sumRegion])
    have z5 := assign_idx1 (g := {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))})
      (L := E / N) (i := tx) (x := nw (q * A)) hme1 rfl rfl rfl (eval_ident ht1) htx
    refine ⟨(m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))).putCell
      {(view r "moe_recv_expert_counter_mapped" [E / N]).base with
        offset := (view r "moe_recv_expert_counter_mapped" [E / N]).base.offset + tx}
      (VeriTile.Triton.MemCell.of .int (nw (nw (q * A)))), ?_⟩
    show ((stmtFx _ sumAlloc lib).run F >>= fun g => (stmtFx _ sumZero lib).run g >>= fun g =>
      (stmtFx _ loop80 lib).run g >>= fun g => (stmtFx _ sumCeil lib).run g >>= fun g =>
      (stmtFx _ moeW lib).run g >>= fun g => Fx.ok.run g) = _
    rw [sum_run, ok_bind', hz2, ok_bind', hl3, ok_bind', hz4, ok_bind']
    rw [show stmtFx (genArgs N E C T r 0 tx).worker moeW lib = stepFx moeW from rfl]
    rw [stepFx_run', moeW, Expr.step]
    simp only [bind, Except.bind, hr5, z5]
    simp only [add80, if_pos htx]
    rfl
  · rw [if_neg (by simpa using htx)]
    exact ⟨F.memory, by simp only [add80, if_neg htx]; rfl⟩

/-- Round 15. **The named memory premise of `DD:73`–`DD:86`** (CANDIDATE): for `tx < N`, the
column `tx` of `per_rank_buffer` holds integers whose int32 prefix sums stay in int32; for
`tx < E / N`, the column `tx` of `per_expert_buffer` holds integers whose int32 prefix sums stay in
int32, `expert_alignment` is positive, and the `T.ceildiv` intermediate `sum + A` and the product
`ceildiv(sum, A) * A` stay in int32.

**Premise strength limit (round 17), not a refusal.** As a run invariant (`hG` of
`genK23_cta0_link5` and `genK23_cta0_rosters5`: `K23G4` at every reachable memory of the launch's
own runs) this premise is stronger than the source needs, because it must also hold after the
thread's own `DD:75` in-place prefix rewrite. At `N = 2` with the inputs
`num_tokens_per_rank[0] = 2^30` on rank 0 and `0` on rank 1, column 0 of `per_rank_buffer` on rank
0 is `(2^30, 0)` before the rewrite and `(2^30, 2^30)` after it, so its prefix sum reaches `2^31`
and the premise fails at a reachable memory, although the source does not overflow on that valid
input (a hand reading from the round 16 pre-review, not machine-checked). `K23SegPre` (round 17) reads this premise only where the `DD:73`–`DD:86` segment runs,
before the rewrite. **Correction (round 20).** `SyncCut.half` is the same event for every even
phase, so `K23SegPre` also reads this premise at the patched `74` and the `DD:107` arrivals
(`k23Arr_even`, `k23Arr_at107`); at `DD:107` that is after the rewrite. -/
def K23SumsInt (N E A r tx : Nat) (σ : DistState) : Prop :=
  (tx < N → ∃ z : Nat → Int, (∀ j < N, (σ.cell (prbAddr N r tx j)).readAs .int = some (z j)) ∧
     ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) ∧
  (tx < E / N → ∃ w : Nat → Int, (∀ j < N, (σ.cell (pebAddr N E r tx j)).readAs .int = some (w j)) ∧
     (∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) ∧ 0 < A ∧
     psum (fun j => nw (w j)) N + A < 2^31 ∧
     In32 ((psum (fun j => nw (w j)) N + A - 1).fdiv A * A))

/-- The memory whose every cell is the int32 `0`. -/
def zeroMem : DistState := {(DistState.single default : DistState) with cell := fun _ => VeriTile.Triton.MemCell.of .int (0 : Int)}

/-- Round 15. **`K23SumsInt` is satisfiable**: at `N = 1`, `C = 1` (with `E = A = T = 1`), the sizes
premise, `K23CellsInt` and `K23SumsInt` all hold of `zeroMem` for rank `0`, thread `0`. -/
theorem k23SumsInt_sat : K23Sizes 1 1 1 1 1 ∧ K23CellsInt 1 1 0 0 zeroMem ∧ K23SumsInt 1 1 1 0 0 zeroMem := by
  have h0 : nw 0 = 0 := rfl
  have hc : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  refine ⟨by norm_num [K23Sizes], fun _ => ⟨⟨0, hc _⟩, fun v _ => ⟨0, hc _, by decide⟩⟩, fun _ =>
    ⟨fun _ => 0, fun j _ => hc _, fun k hk => ?_⟩, fun _ => ⟨fun _ => 0, fun j _ => hc _, fun k hk => ?_, by norm_num,
      by simp [psum, h0], by simp [psum, h0, In32]⟩⟩
  all_goals interval_cases k <;> simp [psum, h0, In32]

/-- The bindings `DD:73`–`DD:87` read. -/
structure SegNames (N E A r tx : Nat) (ns : List (Name × Expr.Scalar)) : Prop where
  tx : ns.lookup `tx = some (.integer (tx : Int))
  nr : ns.lookup `num_ranks = some (.integer (N : Int))
  rk : ns.lookup `rank = some (.integer (r : Int))
  nle : ns.lookup `num_local_experts = some (.integer ((E / N : Nat) : Int))
  ea : ns.lookup `expert_alignment = some (.integer (A : Int))
  prb : ns.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N]))
  peb : ns.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N]))
  mrc : ns.lookup `moe_recv_counter_mapped = some (.region (view r "moe_recv_counter_mapped" [1]))
  mrec : ns.lookup `moe_recv_expert_counter_mapped =
    some (.region (view r "moe_recv_expert_counter_mapped" [E / N]))
  thr : ns.lookup SyncCut.threadsName = some (.integer 128)

/-- Round 15. **The local segment `DD:73`–`DD:86` runs** at every memory satisfying `K23SumsInt`. -/
theorem seg73_run {lib : Ops.Library} {F : Expr.Frame} {N E C A T r tx : Nat}
    (hL : SegNames N E A r tx F.names) (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hS : K23SumsInt N E A r tx F.memory) :
    ∃ m, (stmtsFx (genArgs N E C T r 0 tx).worker [prefix73, expert80] lib).run F = .ok (add80 N E C T r tx F m) := by
  obtain ⟨m1, h1, hk⟩ := prefix73_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := lib)
    hL.prb hL.mrc hL.tx hL.nr hL.rk hi hN hS.1
  obtain ⟨m2, h2⟩ := expert80_run (lib := lib) (F := {F with memory := m1}) (C := C) (T := T)
    hL.peb hL.mrec hL.tx hL.nr hL.nle hL.ea hi hN (fun h => by
      obtain ⟨w, hw, rest⟩ := hS.2 h
      exact ⟨w, fun j hj => by rw [show ({F with memory := m1} : Expr.Frame).memory = m1 from rfl,
        hk _ (by simp [pebAddr]) (by simp [pebAddr])]; exact hw j hj, rest⟩)
  refine ⟨m2, ?_⟩
  show (stmtFx _ prefix73 lib).run F >>= (fun g => (stmtFx _ expert80 lib).run g >>= Fx.ok.run) = _
  rw [h1, ok_bind', h2]
  unfold add80; split <;> rfl

/-- The rest of the branch after `DD:87`. -/
def rest87 : List Statement := (bx0 Bool.true).drop 9

theorem drop6_eq : (bx0 Bool.true).drop 6 = prefix73 :: expert80 :: sync :: rest87 := rfl

def names80 (N E C T r tx : Nat) (ns : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  if tx < E / N then (`sum, .region (sumRegion N E C T r tx)) :: ns else ns

def fixed80 (N E tx : Nat) (fx : List Name) : List Name := if tx < E / N then `sum :: fx else fx

theorem start_add80 {N E C T r tx : Nat} {F : Expr.Frame} {m : DistState} {l : List Statement} :
    Cursor.start (add80 N E C T r tx F m) l [] =
      ⟨names80 N E C T r tx F.names, fixed80 N E tx F.fixed, F.floats, l, [], none, none⟩ := by
  unfold add80 names80 fixed80; split <;> rfl

theorem names80_lookup {N E C T r tx : Nat} {ns : List (Name × Expr.Scalar)} {n : Name} (h : (n == `sum) = Bool.false) :
    (names80 N E C T r tx ns).lookup n = ns.lookup n := by
  unfold names80; split
  · exact lookup_sum h
  · rfl

/-- The cursor after the `DD:87` arrival. -/
def q87 (N E C T r tx : Nat) (p : Cursor) : Cursor :=
  (⟨names80 N E C T r tx p.names, fixed80 N E tx p.fixed, p.floats, rest87, [], none, none⟩ : Cursor).barrierNext sync 2

/-- CANDIDATE (round 15). **`DD:73`–`DD:87` arrival**: from a cursor before `DD:73` whose bindings
are those of `SegNames` with block-barrier phase `2`, at every memory satisfying `K23SumsInt`, the
local segment `prefix73`, `expert80` runs and the next event is the `T.sync_threads()` arrival
`SyncCut.half ⟨r, [0]⟩ 128 2`. -/
theorem genK23_sync87_arrive (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2))
    (σ : DistState) (hS : K23SumsInt N E A r tx σ) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok p) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2, .noValue⟩ []
        (fun _ => .ok (q87 N E C T r tx p)) := by
  obtain ⟨m, hm⟩ := seg73_run (lib := genLib plan N E C T r 0 tx) (F := p.frame σ) (C := C) (T := T) hL hi hN hS
  have hcode : p.code = [prefix73, expert80] := by
    simp only [Cursor.code, htodo, hsig, drop6_eq]; rfl
  have hrest : p.rest = sync :: rest87 := by
    simp only [Cursor.rest, htodo, hsig, drop6_eq]; rfl
  have hh : hidesL p.signals Bool.false p.todo = Bool.false := by rw [htodo, hsig]; rfl
  have hn : SyncCut.threadsOf (names80 N E C T r tx p.names) = .ok 128 := by
    unfold SyncCut.threadsOf; rw [names80_lookup rfl, hL.thr]; rfl
  have hk : SyncCut.phaseOf (names80 N E C T r tx p.names) = .ok 2 := by
    unfold SyncCut.phaseOf; rw [names80_lookup rfl, hph]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ,
    next_flat σ hcode hrest (by rw [hsig]; rfl) (by rw [hsig]; rfl) hpend hterm hm, hsig, start_add80,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl

/-- The cursor after the `DD:87` return, before `DD:91` (`copy91`). -/
def q88 (N E C T r tx : Nat) (p : Cursor) : Cursor :=
  (⟨(q87 N E C T r tx p).names, (q87 N E C T r tx p).fixed, p.floats, rest87, [], none, none⟩ : Cursor).barrierNext sync 3

/-- CANDIDATE (round 15). **`DD:87` return**: the wait `SyncCut.half ⟨r, [0]⟩ 128 3`; its
continuation is before `DD:91`. -/
theorem genK23_sync87_return (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (p : Cursor) (hL : SegNames N E A r tx p.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (q87 N E C T r tx p)) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3, .noValue⟩ []
        (fun _ => .ok (q88 N E C T r tx p)) := by
  have e : (Cursor.start ((q87 N E C T r tx p).frame σ) rest87 (q87 N E C T r tx p).signals).names =
      (SyncCut.phaseName, .integer 3) :: names80 N E C T r tx p.names := rfl
  have hn : SyncCut.threadsOf (Cursor.start ((q87 N E C T r tx p).frame σ) rest87 (q87 N E C T r tx p).signals).names =
      .ok 128 := by
    rw [e]; unfold SyncCut.threadsOf; rw [lookup_cons_ne rfl, names80_lookup rfl, hL.thr]; rfl
  have hk : SyncCut.phaseOf (Cursor.start ((q87 N E C T r tx p).frame σ) rest87 (q87 N E C T r tx p).signals).names =
      .ok 3 := by rw [e]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL (q87 N E C T r tx p).signals Bool.false (q87 N E C T r tx p).todo = Bool.false)).2 σ,
    next_at_site (rest := rest87) σ (rfl : (q87 N E C T r tx p).todo = sync :: rest87) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread hn hk]
  rfl

/-- Round 15. The `DD:87` events of a CTA 0 thread. -/
def k23Seg87 (r tx : Nat) : Trace :=
  [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3)]

/-- CANDIDATE (round 15). **The uniform walk through `DD:73`–`DD:87`** from a cursor before
`DD:73`, under any premise implying `K23SumsInt`. -/
theorem genK23_uwalk87 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok p) (k23Seg87 r tx) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun _ _ _ _ _ _ => .nil _)

/-! ### Round 15: the CTA 0 walk through `DD:87` -/

/-- The cursor after the patched `74` return, `tx < N`. -/
noncomputable def p74lt (N E C A T r tx : Nat) (lib : Ops.Library) (σ σ' σ₂ σ₃ : DistState) (x : Expr.Scalar)
    (σ₄ σ₅ σ₆ : DistState) : Cursor :=
  (Cursor.start ((q74lt N E C T r tx lib (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅).frame σ₆)
    ((bx0 Bool.true).drop 6) []).barrierNext sync 1

/-- The cursor after the patched `74` return, `tx ≥ N`. -/
noncomputable def p74ge (N E C A T r tx : Nat) (lib : Ops.Library) (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) : Cursor :=
  (Cursor.start ((q74ge N E C T r tx lib (factFrame N E C A T r tx σ none) σ' σ'' σ₄ σ₅).frame σ₆)
    ((bx0 Bool.true).drop 6) []).barrierNext sync 1

theorem segNames_lt (plan : Ops.FillPlan) {N E C A T r tx : Nat} (σ σ' σ₂ σ₃ : DistState) (x : Expr.Scalar)
    (σ₄ σ₅ σ₆ : DistState) :
    SegNames N E A r tx (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₆).names ∧
      (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₆).fixed.contains `i = Bool.false := by
  unfold p74lt q74lt; rw [acqFrame_eq]
  exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩

theorem segNames_ge (plan : Ops.FillPlan) {N E C A T r tx : Nat} (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    SegNames N E A r tx (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆).names ∧
      (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆).fixed.contains `i = Bool.false := by
  obtain ⟨-, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)
  unfold p74ge q74ge; rw [hR]
  exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl⟩

/-- CANDIDATE (round 15). **`genK23_uwalk71_lt` through `DD:87`**: after the patched `74` return
the walk goes on with `genK23_uwalk87`. -/
theorem genK23_uwalk71_lt4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) (k23Sync3 N r tx ++ k23Seg87 r tx) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87 plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl)

/-- Round 15. The memory premise of the walk through `DD:87`. -/
def K23G4 (N E A r tx : Nat) (σ : DistState) : Prop := K23CellsInt N E r tx σ ∧ K23SumsInt N E A r tx σ

/-- Round 15. The walked trace of a CTA 0 thread through the `DD:87` return. -/
def k23Own4 (N E r tx : Nat) : Trace := k23Own3 N E r tx ++ k23Seg87 r tx

/-- CANDIDATE (round 15). Every start of a CTA 0 thread walks `k23Own4 N E r tx` (through the
`DD:87` return), under `K23G4`. -/
theorem genK23_uwalk4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) pc
      (k23Own4 N E r tx) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · rw [k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlG plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt4 plan env σ₀ hr htx hlt hN (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x)
    · rw [k23Own4, k23Own3_ge (by omega)]
      exact genK23_uwalk_geG plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87 plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl)

/-- CANDIDATE (round 15). **`k23Own4` keeps the discipline under `K23Roster`**: the `DD:87`
arrival and return are block-barrier halves `2` and `3`. -/
theorem k23Own4_disc {P : Type} {l : Launch P} {N E r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Own4 N E r tx) := by
  apply RosterDiscipline.of_count
  have hf : (k23Own4 N E r tx).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3)] := by
    rw [k23Own4, k23Own3, k23Own]
    simp only [List.filter_append]
    rw [show (k23Mid N E r tx).filter k23Count = [] from
        List.filter_eq_nil_iff.2 (fun y hy => by simp [k23Mid_quiet N E r tx y hy])]
    unfold k23Sync3 k23Seg87
    split <;> rfl
  rw [hf]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, hb⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hb r 0 hr (Nat.succ_pos N)
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp at hi
  interval_cases i
  all_goals
    simp [BlocksCut.half, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 15). **The run-to-trace link for CTA 0 through the `DD:87` return**. -/
theorem genK23_cta0_link4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hNE : N ≤ E)
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own4 N E r tx ∨
      k23Own4 N E r tx <+: ownOf (genAgent r 0 tx) f.trace :=
  (Run.k23_ownWalk (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk4 plan env σ₀ hS hr htx hNE pc hs) hG run).1

/-- CANDIDATE (round 15). **`genK23_cta0_rosters` with `k23Own4`**: the not-past hypothesis `hin` now
allows every CTA 0 thread to run through the `DD:87` return. Not covered: runs in which a CTA 0
thread ran past it (`DD:91` and after), and the CTAs `bx ≥ 1` (`K23BxRestRoster`). -/
theorem genK23_cta0_rosters4 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hin : ∀ r tx, r < N → tx < 128 →
      ownOf (genAgent r 0 tx) f.trace <+: k23Own4 N E r tx) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own4_disc hr htx hro).of_prefix (hin r tx hr htx)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

#axiomsClean nw_of
#axiomsClean eval_idx2
#axiomsClean assign_idx2
#axiomsClean loopForm73
#axiomsClean loopPlan73
#axiomsClean stepFx_run'
#axiomsClean lookup_cons_ne
#axiomsClean stmts_single
#axiomsClean prbAddr_ne
#axiomsClean eval_sub1
#axiomsClean iter73_step
#axiomsClean fold73
#axiomsClean eval_idx1
#axiomsClean assign_idx1
#axiomsClean sum_run
#axiomsClean loopPlan80
#axiomsClean sumAddr_ne_peb
#axiomsClean iter80_step
#axiomsClean fold80
#axiomsClean lookup_sum
#axiomsClean branch_run
#axiomsClean eval_eq_ii
#axiomsClean eval_lt_ii
#axiomsClean prefix73_eq
#axiomsClean prefix73_run
#axiomsClean expert80_eq
#axiomsClean fdiv_range
#axiomsClean expert80_run
#axiomsClean k23SumsInt_sat
#axiomsClean seg73_run
#axiomsClean drop6_eq
#axiomsClean start_add80
#axiomsClean names80_lookup
#axiomsClean genK23_sync87_arrive
#axiomsClean genK23_sync87_return
#axiomsClean genK23_uwalk87
#axiomsClean segNames_lt
#axiomsClean segNames_ge
#axiomsClean genK23_uwalk71_lt4
#axiomsClean genK23_uwalk4
#axiomsClean k23Own4_disc
#axiomsClean genK23_cta0_link4
#axiomsClean genK23_cta0_rosters4
#axiomsClean genK23_uwalk_itersG
#axiomsClean genK23_uwalk_lt_tlG
#axiomsClean genK23_uwalk_geG
#print axioms k23SumsInt_sat
#print axioms seg73_run
#print axioms genK23_sync87_arrive
#print axioms genK23_sync87_return
#print axioms genK23_uwalk4
#print axioms k23Own4_disc
#print axioms genK23_cta0_link4
#print axioms genK23_cta0_rosters4

/-! ## Round 16: `DD:91`–`DD:99`, patched `104`–`107` and `.finish` -/

/-- Round 16. Patched `104`–`107`, the rest of the branch after `DD:99`. -/
def rest99 : List Statement := [acq, ldAcq, sync]
theorem rest87_eq : rest87 = copy91 :: k23Clears ++ dd70 :: rest99 := rfl

/- `copy91` and the clears are no cut sites, so they run in the local segment before `DD:99`
(evaluation, not proof). -/
#guard Cursor.site [] copy91 == Bool.false
#guard (k23Clears.map (Cursor.site [])) == [Bool.false, Bool.false, Bool.false, Bool.false]
#guard Macro.anyNestedList (Cursor.site []) (copy91 :: k23Clears) == Bool.false
#guard hidesL [] Bool.false rest87 == Bool.false

/-- Round 16. The destinations whose fill-plan entries `(lo, n, v)` the copy and the clears read. -/
def k23Dsts (N C r : Nat) : List Expr.Region :=
  [view r "rank_prefix_matrix" [N, N], view r "channel_start_offset" [C, N], view r "channel_end_offset" [C, N],
   view r "channel_head_idx" [C, N], view r "channel_tail_idx" [C, N]]

/-- Round 16. **The named plan premise** (CANDIDATE): on every rank `r < N`, the fill plan gives the
copy into `rank_prefix_matrix` and the clears of the four channel buffers the thread range
`[0, 128)`, the CTA's 128 threads, as the pinned lowering partitions them (`PlanLoopPartition` over
`T.thread_bounds`). The vector width `v` is left free. -/
def K23Plan (plan : Ops.FillPlan) (N C : Nat) : Prop :=
  ∀ r, r < N → ∀ b ∈ k23Dsts N C r, (plan b).1 = 0 ∧ (plan b).2.1 = 128

/-- CANDIDATE (round 16). `K23Plan` is satisfiable, at every `N`, `C` and vector width `v`. -/
theorem k23Plan_sat (N C v : Nat) : K23Plan (fun _ => (0, 128, v)) N C := fun _ _ _ _ => ⟨rfl, rfl⟩

theorem view_addr {r : Nat} {n : String} {sh : List Nat} {dt : VeriTile.Triton.TileDType} {p : Addr}
    (h : p ∈ (view r n sh dt).addrs) : p.region = ⟨n⟩ := by
  simp [Expr.Region.addrs, Expr.Region.addrAt, view] at h
  obtain ⟨_, _, rfl⟩ := h
  rfl

theorem view_disj {r r' : Nat} {n n' : String} {sh sh' : List Nat} {dt dt' : VeriTile.Triton.TileDType} (hn : n ≠ n') :
    ∀ x ∈ (view r n sh dt).addrs, x ∉ (view r' n' sh' dt').addrs := by
  intro x hx hy
  have e1 := view_addr hx
  have e2 := view_addr hy
  rw [e1] at e2; cases e2; exact hn rfl

theorem copy91_admits {N r tx : Nat} :
    Ops.copyAdmits (genAgent r 0 tx) (view r "per_rank_buffer" [N, N]) (view r "rank_prefix_matrix" [N, N]) = Bool.true := by
  have hnd := Ops.copyIndices_map_nodup (Ops.addrs_nodup_dense2 (r := view r "rank_prefix_matrix" [N, N]) (m := N) (k := N) rfl)
  have hdis := view_disj (r := r) (r' := r) (sh := [N, N]) (sh' := [N, N]) (dt := .int) (dt' := .int)
    (show "per_rank_buffer" ≠ "rank_prefix_matrix" by decide)
  simp [Ops.copyAdmits, genAgent, Agent.cta?, Ops.copySpace, Ops.copyDTypes, Ops.isFragment, view]
  exact ⟨⟨rfl, hdis⟩, hnd⟩

open private copyOperand from VeriTile.TileLang.Exec.Library in
theorem copySide_ident {mode : TileLang.Mode} {names : List (Name × Expr.Scalar)} {n : Name} {other : Option Value}
    {R : Expr.Region} (h : names.lookup n = some (.region R)) :
    Ops.copySide mode names (some (.ident n)) other = .ok R := by
  unfold Ops.copySide
  split <;> simp [copyOperand, h, bind, Except.bind, pure, Except.pure]

theorem copy91_contract {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame}
    (h1 : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (h2 : F.names.lookup `rank_prefix_matrix = some (.region (view r "rank_prefix_matrix" [N, N]))) :
    contractFor (genArgs N E C T r 0 tx).worker.toContext F copy91 (genArgs N E C T r 0 tx).worker.agent
      (genLib plan N E C T r 0 tx) =
      .ok (Ops.threadCopyContract (genArgs N E C T r 0 tx).worker.rounding (genAgent r 0 tx)
        (view r "per_rank_buffer" [N, N]) (view r "rank_prefix_matrix" [N, N])
        (plan (view r "rank_prefix_matrix" [N, N])).1 (plan (view r "rank_prefix_matrix" [N, N])).2.1
        (plan (view r "rank_prefix_matrix" [N, N])).2.2) := by
  obtain ⟨c, hc, hk, hs, hd, hsp, hdp⟩ : ∃ c, copy91.tileOpAt (genArgs N E C T r 0 tx).worker.mode = .ok c ∧
      c.contract = `T.copy ∧ c.operand? `src = some (.ident `per_rank_buffer) ∧
      c.operand? `dst = some (.ident `rank_prefix_matrix) ∧ c.operand? `src_pe = none ∧ c.operand? `dst_pe = none :=
    ⟨_, rfl, rfl, rfl, rfl, rfl, rfl⟩
  have hb : genLib plan N E C T r 0 tx `T.copy = some (Ops.threadCopyBuilder plan (genArgs N E C T r 0 tx).worker.mode
      (genArgs N E C T r 0 tx).worker.rounding) := rfl
  unfold contractFor
  rw [hc]
  simp only [bind, Except.bind, hk, hb, worker_agent]
  simp only [Ops.threadCopyBuilder, Ops.copyBuilder, hs, hd, hsp, hdp, copySide_ident h1, copySide_ident h2]
  simp [view, Ops.copyPartitionSpaces, Expr.denseAxes, bind, Except.bind, pure, Except.pure]

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem clear_contract {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame} {n : Name} {s : String}
    (h1 : F.names.lookup n = some (.region (view r s [C, N]))) :
    contractFor (genArgs N E C T r 0 tx).worker.toContext F (clearCall n) (genArgs N E C T r 0 tx).worker.agent
      (genLib plan N E C T r 0 tx) =
      .ok (Ops.threadFillContract (genAgent r 0 tx) (view r s [C, N])
        (VeriTile.Triton.MemCell.of .int (VeriTile.Triton.BlockState.defaultCarrier .int))
        (plan (view r s [C, N])).1 (plan (view r s [C, N])).2.1 (plan (view r s [C, N])).2.2) := by
  obtain ⟨c, hc, hk, hs⟩ : ∃ c, (clearCall n).tileOpAt (genArgs N E C T r 0 tx).worker.mode = .ok c ∧
      c.contract = `T.clear ∧ c.operand? `buffer = some (.ident n) :=
    ⟨_, rfl, rfl, rfl⟩
  have hb : genLib plan N E C T r 0 tx `T.clear = some (Ops.threadClearBuilder plan) := rfl
  unfold contractFor
  rw [hc]
  simp only [bind, Except.bind, hk, hb, worker_agent]
  simp only [Ops.threadClearBuilder, hs, regionOperand, h1, Ops.threadFillFor]
  rfl

theorem apply_ok {F : Expr.Frame} {k : Ops.Contract} {msg : String} (h : k.pre F.memory) :
    applyContract F k msg = .ok {F with memory := k.effect F.memory} := by
  simp [applyContract, Ops.Contract.run, h, pure, Except.pure]

theorem copy91_run {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame}
    (h1 : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (h2 : F.names.lookup `rank_prefix_matrix = some (.region (view r "rank_prefix_matrix" [N, N])))
    (hP : (plan (view r "rank_prefix_matrix" [N, N])).1 = 0 ∧ (plan (view r "rank_prefix_matrix" [N, N])).2.1 = 128)
    (htx : tx < 128) :
    ∃ m, (stmtFx (genArgs N E C T r 0 tx).worker copy91 (genLib plan N E C T r 0 tx)).run F = .ok {F with memory := m} := by
  show ∃ m, (contractFor _ F copy91 _ (genLib plan N E C T r 0 tx) >>= fun k => applyContract F k _) = _
  rw [copy91_contract h1 h2, ok_bind']
  exact ⟨_, apply_ok ⟨copy91_admits, rfl, by simp [hP.1, hP.2, Ops.agentThread?, genAgent, htx]⟩⟩

theorem clear_run {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame} {n : Name} {s : String}
    (h1 : F.names.lookup n = some (.region (view r s [C, N])))
    (hP : (plan (view r s [C, N])).1 = 0 ∧ (plan (view r s [C, N])).2.1 = 128) (htx : tx < 128) :
    ∃ m, (stmtFx (genArgs N E C T r 0 tx).worker (clearCall n) (genLib plan N E C T r 0 tx)).run F =
      .ok {F with memory := m} := by
  show ∃ m, (contractFor _ F (clearCall n) _ (genLib plan N E C T r 0 tx) >>= fun k => applyContract F k _) = _
  rw [clear_contract h1, ok_bind']
  exact ⟨_, apply_ok ⟨⟨rfl, rfl, (ViewName.visible_iff_accessible _ _).2 trivial⟩, rfl, by simp [hP.1, hP.2, Ops.agentThread?, genAgent, htx]⟩⟩

/-- Round 16. The bindings `DD:91`–`DD:99` read. -/
structure Names91 (N C r tx : Nat) (ns : List (Name × Expr.Scalar)) : Prop where
  tx : ns.lookup `tx = some (.integer (tx : Int))
  nr : ns.lookup `num_ranks = some (.integer (N : Int))
  prb : ns.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N]))
  rpm : ns.lookup `rank_prefix_matrix = some (.region (view r "rank_prefix_matrix" [N, N]))
  cso : ns.lookup `channel_start_offset = some (.region (view r "channel_start_offset" [C, N]))
  ceo : ns.lookup `channel_end_offset = some (.region (view r "channel_end_offset" [C, N]))
  chi : ns.lookup `channel_head_idx = some (.region (view r "channel_head_idx" [C, N]))
  cti : ns.lookup `channel_tail_idx = some (.region (view r "channel_tail_idx" [C, N]))
  bs : ns.lookup `barrier_signal = some (.region (view r "barrier_signal" [N]))
  key : ns.lookup (BlocksCut.keyName `barrier_signal) = some (.integer 0)
  cnt : ns.lookup (BlocksCut.countName `barrier_signal) = some (.integer ((128 * N : Nat) : Int))
  ph : ns.lookup (BlocksCut.phaseName `barrier_signal) = some (.integer 4)
  wd : ns.lookup (BlocksCut.wordsName `barrier_signal) = some (.integer 0)
  thr : ns.lookup SyncCut.threadsName = some (.integer 128)
  dep : ns.lookup MemCut.deepEPName = some (.boolean Bool.true)

theorem seq_ok {ctx : Worker} {lib : Ops.Library} {s : Statement} {ss : List Statement} {F : Expr.Frame}
    {m : DistState} (h : (stmtFx ctx s lib).run F = .ok {F with memory := m}) :
    (stmtsFx ctx (s :: ss) lib).run F = (stmtsFx ctx ss lib).run {F with memory := m} := by
  show (stmtFx ctx s lib).run F >>= (stmtsFx ctx ss lib).run = _
  rw [h]; rfl

/-- CANDIDATE (round 16). **`DD:91`–`DD:97` run** under the plan premise: the F10c share of
`T.copy(per_rank_buffer, rank_prefix_matrix)` and the F10 shares of the four `T.clear`s. -/
theorem seg91_run {plan : Ops.FillPlan} {N E C T r tx : Nat} {F : Expr.Frame}
    (hL : Names91 N C r tx F.names) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128) :
    ∃ m, (stmtsFx (genArgs N E C T r 0 tx).worker (copy91 :: k23Clears) (genLib plan N E C T r 0 tx)).run F =
      .ok {F with memory := m} := by
  have hp := hP r hr
  obtain ⟨m1, e1⟩ := copy91_run (E := E) (T := T) hL.prb hL.rpm (hp _ (by simp [k23Dsts])) htx
  obtain ⟨m2, e2⟩ := clear_run (E := E) (T := T) (F := {F with memory := m1}) hL.cso (hp _ (by simp [k23Dsts])) htx
  obtain ⟨m3, e3⟩ := clear_run (E := E) (T := T) (F := {F with memory := m2}) hL.ceo (hp _ (by simp [k23Dsts])) htx
  obtain ⟨m4, e4⟩ := clear_run (E := E) (T := T) (F := {F with memory := m3}) hL.chi (hp _ (by simp [k23Dsts])) htx
  obtain ⟨m5, e5⟩ := clear_run (E := E) (T := T) (F := {F with memory := m4}) hL.cti (hp _ (by simp [k23Dsts])) htx
  exact ⟨m5, by rw [seq_ok e1, k23Clears, seq_ok e2, seq_ok e3, seq_ok e4, seq_ok e5]; rfl⟩

/-! ### Round 16: the second `DD:70` rendezvous, `DD:99` -/

/-- The cursor `DD:99` is cut on: the bindings of `q`, with patched `104`–`107` left. -/
def c99 (q : Cursor) : Cursor := ⟨q.names, q.fixed, q.floats, rest99, [], none, none⟩

/-- The cursor after the `DD:99` arrival. -/
def a99 (x : Cursor) : Cursor := ((c99 x).rendezvousNext dd70 `barrier_signal 4).withWords `barrier_signal 0

/-- The cursor after the `DD:99` return, before patched `104`. -/
def r99 (x : Cursor) : Cursor := ((c99 (a99 x)).rendezvousNext dd70 `barrier_signal 5).withWords `barrier_signal 0

theorem natOf_key {ns : List (Name × Expr.Scalar)} (h : ns.lookup (BlocksCut.keyName `barrier_signal) = some (.integer 0)) :
    BlocksCut.natOf ns (BlocksCut.keyName `barrier_signal) "key" = .ok 0 := by
  simp [BlocksCut.natOf, h]

theorem phaseOf_of {ns : List (Name × Expr.Scalar)} {k : Nat}
    (h : ns.lookup (BlocksCut.phaseName `barrier_signal) = some (.integer (k : Int))) :
    BlocksCut.phaseOf ns `barrier_signal = .ok k := by
  simp [BlocksCut.phaseOf, h]

/-- CANDIDATE (round 16). **`DD:91`–`DD:99`, `tx < N`: the local segment and the word release.**
From a cursor before `DD:91` with the bindings `Names91`, under the plan premise `K23Plan`, the copy
and the four clears run, and `T.barrier_blocks` (`DD:99`) first releases word `barrier_signal[r]` of
peer `tx`, a singleton group of the thread's own. -/
theorem genK23_dd99_word (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hP : K23Plan plan N C)
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok q) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx, .noValue⟩ []
        (fun _ => .ok ((c99 q).wordNext dd70 `barrier_signal 0)) := by
  obtain ⟨m, hm⟩ := seg91_run (E := E) (T := T) (F := q.frame σ) hL hP hr htx
  have hcode : q.code = copy91 :: k23Clears := by simp only [Cursor.code, htodo, hsig, rest87_eq]; rfl
  have hrest : q.rest = dd70 :: rest99 := by simp only [Cursor.rest, htodo, hsig, rest87_eq]; rfl
  have hh : hidesL q.signals Bool.false q.todo = Bool.false := by rw [htodo, hsig]; rfl
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ,
    next_flat σ hcode hrest (by rw [hsig]; rfl) (by rw [hsig]; rfl) hpend hterm hm, hsig, worker_agent, hdd,
    Cursor.resolveCut_call,
    Cursor.resolveRendezvous_word (k23_site (q := Cursor.start {q.frame σ with memory := m} rest99 []) hr hL.bs
      (natOf_key hL.key) (k23_countOf hN0 hL.cnt) (phaseOf_of hL.ph))
      (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, hlt, BlocksCut.wordsOf, Cursor.start,
        Cursor.frame, hL.wd]; rfl)]
  have hw : BlocksCut.wordsOf (Cursor.start {q.frame σ with memory := m} rest99 []).names `barrier_signal = 0 := by
    simp [BlocksCut.wordsOf, Cursor.start, Cursor.frame, hL.wd]
  rw [hw]
  rfl

/-- Round 16. The bindings patched `104`–`107` and `DD:99` read. -/
structure Names99 (N r tx : Nat) (ns : List (Name × Expr.Scalar)) : Prop where
  tx : ns.lookup `tx = some (.integer (tx : Int))
  nr : ns.lookup `num_ranks = some (.integer (N : Int))
  bs : ns.lookup `barrier_signal = some (.region (view r "barrier_signal" [N]))
  key : ns.lookup (BlocksCut.keyName `barrier_signal) = some (.integer 0)
  cnt : ns.lookup (BlocksCut.countName `barrier_signal) = some (.integer ((128 * N : Nat) : Int))
  thr : ns.lookup SyncCut.threadsName = some (.integer 128)
  sph : ns.lookup SyncCut.phaseName = some (.integer 4)
  dep : ns.lookup MemCut.deepEPName = some (.boolean Bool.true)

theorem Names99.skip {N r tx : Nat} {ns : List (Name × Expr.Scalar)} (h : Names99 N r tx ns) {n : Name}
    {v : Expr.Scalar} (h1 : (`tx == n) = Bool.false) (h2 : (`num_ranks == n) = Bool.false)
    (h3 : (`barrier_signal == n) = Bool.false) (h4 : (BlocksCut.keyName `barrier_signal == n) = Bool.false)
    (h5 : (BlocksCut.countName `barrier_signal == n) = Bool.false) (h6 : (SyncCut.threadsName == n) = Bool.false)
    (h7 : (SyncCut.phaseName == n) = Bool.false) (h8 : (MemCut.deepEPName == n) = Bool.false) :
    Names99 N r tx ((n, v) :: ns) :=
  ⟨(lookup_cons_ne h1).trans h.tx, (lookup_cons_ne h2).trans h.nr, (lookup_cons_ne h3).trans h.bs,
   (lookup_cons_ne h4).trans h.key, (lookup_cons_ne h5).trans h.cnt, (lookup_cons_ne h6).trans h.thr,
   (lookup_cons_ne h7).trans h.sph, (lookup_cons_ne h8).trans h.dep⟩

theorem names99_of {N C r tx : Nat} {ns : List (Name × Expr.Scalar)} (h : Names91 N C r tx ns)
    (hs : ns.lookup SyncCut.phaseName = some (.integer 4)) : Names99 N r tx ns :=
  ⟨h.tx, h.nr, h.bs, h.key, h.cnt, h.thr, hs, h.dep⟩

/-- The bindings after a rendezvous half of `DD:99`. -/
theorem names99_rv {N r tx k : Nat} {x : Cursor} (h : Names99 N r tx x.names) :
    Names99 N r tx (((c99 x).rendezvousNext dd70 `barrier_signal k).withWords `barrier_signal 0).names :=
  (h.skip rfl rfl rfl rfl rfl rfl rfl rfl).skip rfl rfl rfl rfl rfl rfl rfl rfl

/-- CANDIDATE (round 16). **`DD:99`, `tx < N`: the arrival after the word release**
`half true 0 (128 N) 4`. -/
theorem genK23_dd99_arrive_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (q : Cursor) (hL : Names91 N C r tx q.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok ((c99 q).wordNext dd70 `barrier_signal 0)) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩ []
        (fun _ => .ok (a99 ((c99 q).wordNext dd70 `barrier_signal 0))) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  have l1 : ∀ {n : Name}, (n == BlocksCut.wordsName `barrier_signal) = Bool.false →
      (Cursor.start (((c99 q).wordNext dd70 `barrier_signal 0).frame σ) rest99 []).names.lookup n = q.names.lookup n :=
    fun h => lookup_cons_ne h
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ,
    next_at_site σ rfl (Cursor.site_rendezvousCall _ Bool.true `barrier_signal) rfl rfl,
    worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site (q := Cursor.start (((c99 q).wordNext (Cursor.rendezvousCall Bool.true `barrier_signal)
      `barrier_signal 0).frame σ) (c99 q).todo ((c99 q).wordNext (Cursor.rendezvousCall Bool.true `barrier_signal)
      `barrier_signal 0).signals) hr ((l1 rfl).trans hL.bs) (natOf_key ((l1 rfl).trans hL.key))
      (k23_countOf hN0 ((l1 rfl).trans hL.cnt)) (phaseOf_of ((l1 rfl).trans hL.ph))) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, BlocksCut.wordsOf, Cursor.start, Cursor.wordNext,
        Cursor.withWords, Cursor.frame, c99, hlt])]
  rfl

/-- CANDIDATE (round 16). **`DD:91`–`DD:99`, `tx ≥ N`**: the local segment runs under `K23Plan`, no
word is released, and the next event is the arrival `half true 0 (128 N) 4`. -/
theorem genK23_dd99_arrive_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) (hP : K23Plan plan N C)
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok q) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4, .noValue⟩ []
        (fun _ => .ok (a99 q)) := by
  obtain ⟨m, hm⟩ := seg91_run (E := E) (T := T) (F := q.frame σ) hL hP hr htx
  have hcode : q.code = copy91 :: k23Clears := by simp only [Cursor.code, htodo, hsig, rest87_eq]; rfl
  have hrest : q.rest = dd70 :: rest99 := by simp only [Cursor.rest, htodo, hsig, rest87_eq]; rfl
  have hh : hidesL q.signals Bool.false q.todo = Bool.false := by rw [htodo, hsig]; rfl
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ,
    next_flat σ hcode hrest (by rw [hsig]; rfl) (by rw [hsig]; rfl) hpend hterm hm, hsig, worker_agent, hdd,
    Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site (q := Cursor.start {q.frame σ with memory := m} rest99 []) hr hL.bs
      (natOf_key hL.key) (k23_countOf hN0 hL.cnt) (phaseOf_of hL.ph)) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease, BlocksCut.Site.releases, show ¬ tx < N by omega])]
  rfl

/-- CANDIDATE (round 16). **`DD:99`: the return** `half true 0 (128 N) 5` (a wait at an odd phase
makes no release); its continuation is before patched `104`. -/
theorem genK23_dd99_return (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (x : Cursor) (hx : Names99 N r tx x.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (a99 x)) σ =
      .emitGroup ⟨genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5, .noValue⟩ []
        (fun _ => .ok (r99 x)) := by
  have hN0 : 0 < N := by omega
  have hdd : dd70 = Cursor.rendezvousCall Bool.true `barrier_signal := rfl
  have ha := names99_rv (k := 4) hx
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ,
    next_at_site σ (rfl : (a99 x).todo = dd70 :: rest99) (Cursor.site_rendezvousCall [] Bool.true `barrier_signal) rfl rfl,
    worker_agent, hdd, Cursor.resolveCut_call,
    Cursor.resolveRendezvous_eq (k23_site (q := Cursor.start ((a99 x).frame σ) (c99 x).todo (a99 x).signals) hr ha.bs
      (natOf_key ha.key) (k23_countOf hN0 ha.cnt) (phaseOf_of (k := 5) rfl)) (show 0 < 128 * N by omega)
      (by simp [BlocksCut.Site.nextRelease])]
  rfl

/-! ### Round 16: patched `104`–`107` -/

open private Expr.read Expr.lookupView from VeriTile.TileLang.DSL.Expr in
/-- The patched `106` acquire load, on any frame with the `barrier_signal`, `tx` and DeepEP bindings. -/
theorem ld105_ok {N E C T r tx : Nat} (hlt : tx < N) (lib : Ops.Library) (F : Expr.Frame)
    (hbs : F.names.lookup `barrier_signal = some (.region (view r "barrier_signal" [N])))
    (htx' : F.names.lookup `tx = some (.integer (tx : Int)))
    (hdep : F.names.lookup MemCut.deepEPName = some (.boolean Bool.true)) (rest : List Statement) :
    (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib F) rest []).resolveLd (genAgent r 0 tx) ld72Args =
      .ok (.emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ []
        (k72 (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib F) rest []))) := by
  rw [acqFrame_eq]
  have hl : ((`barrier_acq, Expr.Scalar.region (acqRegion N E C T r tx)) :: F.names).lookup `barrier_signal =
      some (.region (view r "barrier_signal" [N])) := (lookup_cons_ne rfl).trans hbs
  have ht : ((`barrier_acq, Expr.Scalar.region (acqRegion N E C T r tx)) :: F.names).lookup `tx =
      some (.integer (tx : Int)) := (lookup_cons_ne rfl).trans htx'
  have hs : MemCut.sourceOf (Cursor.start ⟨F.memory, (`barrier_acq, .region (acqRegion N E C T r tx)) :: F.names,
      `barrier_acq :: F.fixed, F.floats⟩ rest []).names = .deepEPIntranode9ba8a605 := by
    show MemCut.sourceOf ((`barrier_acq, Expr.Scalar.region (acqRegion N E C T r tx)) :: F.names) = _
    unfold MemCut.sourceOf; rw [lookup_cons_ne rfl, hdep]
  refine (resolveLd_acq_eq
    (q := Cursor.start ⟨F.memory, (`barrier_acq, .region (acqRegion N E C T r tx)) :: F.names, `barrier_acq :: F.fixed,
      F.floats⟩ rest [])
    (rd := {(acqRegion N E C T r tx) with base := {(acqRegion N E C T r tx).base with
      offset := (acqRegion N E C T r tx).base.offset + (0 : Int).toNat}, axes := []})
    (rs := {(view r "barrier_signal" [N]) with base := {(view r "barrier_signal" [N]).base with
      offset := (view r "barrier_signal" [N]).base.offset + (tx : Int).toNat}, axes := []})
    (Cursor.memCell_eq (by simp) rfl rfl
      (subscripts_zero _)
      (select_dense1 (N := 1) rfl (by omega) (by omega)) rfl rfl rfl) rfl
    (Cursor.memCell_eq (by simp) rfl hl (Cursor.subscripts_ident ht (Cursor.subscripts_nil _))
      (select_dense1 (N := N) rfl (by omega) (by omega)) rfl rfl rfl)
    (p := {(view r "barrier_signal" [N]).base with offset := (view r "barrier_signal" [N]).base.offset + (tx : Int).toNat})
    (by simp [MemCut.peer, view, Agent.rankOf]) (by rw [hs]; rfl)).trans ?_
  simp only [view, Nat.zero_add]
  rfl

theorem lookup_rv {x : Cursor} {k : Nat} {n : Name} (h1 : (n == BlocksCut.wordsName `barrier_signal) = Bool.false)
    (h2 : (n == BlocksCut.phaseName `barrier_signal) = Bool.false) :
    (((c99 x).rendezvousNext dd70 `barrier_signal k).withWords `barrier_signal 0).names.lookup n = x.names.lookup n := by
  show List.lookup n ((_, _) :: (_, _) :: x.names) = _
  rw [lookup_cons_ne h1, lookup_cons_ne h2]

/-- The cursor after the patched `106` load cut. -/
noncomputable def q105 (N E C T r tx : Nat) (lib : Ops.Library) (x : Cursor) (σ : DistState) : Cursor :=
  Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker lib ((r99 x).frame σ)) [sync] []

/-- CANDIDATE (round 16). **Patched `104`–`106`, `tx < N`**: after the `DD:99` return the allocation
runs, the branch is taken, and the next event is the acquire load `ld72Ev r tx`. -/
theorem genK23_ld105_next (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (x : Cursor) (hx : Names99 N r tx x.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (r99 x)) σ =
      .emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ [] (k72 (q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ)) := by
  have hy := names99_rv (k := 5) (names99_rv (k := 4) hx)
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ]
  obtain ⟨ha, -⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((r99 x).frame σ)
  have hc := acq_eval (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((r99 x).frame σ) (t := tx) (n := N) hy.tx hy.nr
  rw [decide_eq_true hlt] at hc
  rw [next72_lt (more := []) σ rfl rfl rfl rfl ha hc, worker_agent,
    ld105_ok hlt _ ((r99 x).frame σ) hy.bs hy.tx hy.dep [sync]]
  rfl

/-- The cursor after patched `104`–`106`, before the patched `107` arrival. -/
def b104 (N E C T r tx : Nat) (y : Cursor) : Cursor :=
  ⟨(`barrier_acq, .region (acqRegion N E C T r tx)) :: y.names, `barrier_acq :: y.fixed, y.floats, [], [], none, none⟩

/-- CANDIDATE (round 16). **Patched `106`–`107`, `tx < N`**: after the load returned an int32, the
assignment of `barrier_acq[0]` runs and the next event is the arrival `SyncCut.half ⟨r, [0]⟩ 128 4`. -/
theorem genK23_sync107_arrive_lt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (x : Cursor) (hx : Names99 N r tx x.names)
    (σ σ' : DistState) {i : Int} (h0 : -2^31 ≤ i) (h1 : i < 2^31) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok {q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]}) σ' =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4, .noValue⟩ []
        (fun _ => .ok ((b104 N E C T r tx (r99 x)).barrierNext sync 4)) := by
  have hy := names99_rv (k := 5) (names99_rv (k := 4) hx)
  have hcode : ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).code =
      [asg73 (MemCut.literal i)] := by
    show List.takeWhile (fun s => !Cursor.site [] s) (asg73 (MemCut.literal i) :: [sync]) = _
    rw [List.takeWhile_cons_of_pos (by rw [asg73_site]; rfl),
      List.takeWhile_cons_of_neg (by simp [show Cursor.site [] sync = Bool.true from rfl])]
  have hrest : ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).rest =
      [sync] := by
    show List.dropWhile (fun s => !Cursor.site [] s) (asg73 (MemCut.literal i) :: [sync]) = _
    rw [List.dropWhile_cons_of_pos (by rw [asg73_site]; rfl),
      List.dropWhile_cons_of_neg (by simp [show Cursor.site [] sync = Bool.true from rfl])]
  obtain ⟨m, hm⟩ := asg73_run (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    (F := ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).frame σ')
    (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) h0 h1
    (by unfold q105; rw [acqFrame_eq]; rfl)
  have hh : hidesL ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).signals
      Bool.false ({q105 N E C T r tx (genLib plan N E C T r 0 tx) x σ with todo := asg73 (MemCut.literal i) :: [sync]} : Cursor).todo = Bool.false := by
    show hidesL [] Bool.false (asg73 (MemCut.literal i) :: [sync]) = Bool.false
    unfold asg73 MemCut.literal; split <;> rfl
  have hthr : (b104 N E C T r tx (r99 x)).names.lookup SyncCut.threadsName = some (.integer 128) :=
    (lookup_cons_ne rfl).trans hy.thr
  have hsph : (b104 N E C T r tx (r99 x)).names.lookup SyncCut.phaseName = some (.integer 4) :=
    (lookup_cons_ne rfl).trans hy.sph
  have hn : SyncCut.threadsOf (b104 N E C T r tx (r99 x)).names = .ok 128 := by
    unfold SyncCut.threadsOf; rw [hthr]; rfl
  have hk : SyncCut.phaseOf (b104 N E C T r tx (r99 x)).names = .ok 4 := by
    unfold SyncCut.phaseOf; rw [hsph]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).2 σ',
    next_flat σ' hcode hrest rfl (asg73_nested i) rfl rfl hm]
  rw [show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread (threads := 128) (k := 4) ?hn ?hk]
  · rfl
  · exact hn
  · exact hk

/-- CANDIDATE (round 16). **Patched `104`–`107`, `tx ≥ N`**: after the `DD:99` return the allocation
runs, the acquire branch is skipped, and the next event is the arrival `SyncCut.half ⟨r, [0]⟩ 128 4`. -/
theorem genK23_sync107_arrive_ge (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) (x : Cursor) (hx : Names99 N r tx x.names)
    (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (r99 x)) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4, .noValue⟩ []
        (fun _ => .ok ((b104 N E C T r tx (r99 x)).barrierNext sync 4)) := by
  have hy := names99_rv (k := 5) (names99_rv (k := 4) hx)
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ]
  obtain ⟨ha, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((r99 x).frame σ)
  have hc := acq_eval (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((r99 x).frame σ) (t := tx) (n := N) hy.tx hy.nr
  rw [decide_eq_false (by omega)] at hc
  have hthr : (b104 N E C T r tx (r99 x)).names.lookup SyncCut.threadsName = some (.integer 128) :=
    (lookup_cons_ne rfl).trans hy.thr
  have hsph : (b104 N E C T r tx (r99 x)).names.lookup SyncCut.phaseName = some (.integer 4) :=
    (lookup_cons_ne rfl).trans hy.sph
  have hn : SyncCut.threadsOf (b104 N E C T r tx (r99 x)).names = .ok 128 := by
    unfold SyncCut.threadsOf; rw [hthr]; rfl
  have hk : SyncCut.phaseOf (b104 N E C T r tx (r99 x)).names = .ok 4 := by
    unfold SyncCut.phaseOf; rw [hsph]; rfl
  have hcut : (Nested.resume (r99 x) [sync]).cutAfter (genArgs N E C T r 0 tx).worker (genArgs N E C T r 0 tx).signalRegion
      (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx) ((r99 x).frame σ)) =
      .ok (.emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4, .noValue⟩ []
        (fun _ => .ok ((b104 N E C T r tx (r99 x)).barrierNext sync 4))) := by
    simp only [Cursor.cutAfter, show (Nested.resume (r99 x) [sync]).rest = [sync] from rfl]
    show (Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx) ((r99 x).frame σ)) [] []).resolveCut
        Cursor.syncThreads (genArgs N E C T r 0 tx).worker.agent (genArgs N E C T r 0 tx).signalRegion = _
    rw [Cursor.resolveCut_syncThreads, worker_agent, genAgent,
      Cursor.resolveBlockBarrier_thread (q := Cursor.start (acqFrame (genArgs N E C T r 0 tx).worker (genLib plan N E C T r 0 tx)
        ((r99 x).frame σ)) [] []) hn hk]
    rfl
  show ((Nested.walk _ _ (r99 x) _).run ((r99 x).frame σ) >>= fun fr =>
      (Nested.resume (r99 x) fr.2).cutAfter _ _ fr.1).toOption.getD .finish = _
  rw [walk71_ge (more := []) rfl rfl rfl ha hc]
  simp only [Nested.check, hcut, Functor.map, Except.map, bind, Except.bind]
  all_goals rfl

/-- The cursor after the patched `107` return: nothing is left of the branch. -/
def e107 (N E C T r tx : Nat) (y : Cursor) : Cursor :=
  (⟨((b104 N E C T r tx y).barrierNext sync 4).names, ((b104 N E C T r tx y).barrierNext sync 4).fixed, y.floats,
    [], [], none, none⟩ : Cursor).barrierNext sync 5

/-- CANDIDATE (round 16). **Patched `107`: the return** `SyncCut.half ⟨r, [0]⟩ 128 5`. -/
theorem genK23_sync107_return (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (y : Cursor)
    (hthr : y.names.lookup SyncCut.threadsName = some (.integer 128)) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next
        (.ok ((b104 N E C T r tx y).barrierNext sync 4)) σ =
      .emitGroup ⟨genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5, .noValue⟩ []
        (fun _ => .ok (e107 N E C T r tx y)) := by
  have hn : SyncCut.threadsOf ((b104 N E C T r tx y).barrierNext sync 4).names = .ok 128 := by
    unfold SyncCut.threadsOf
    rw [show ((b104 N E C T r tx y).barrierNext sync 4).names.lookup SyncCut.threadsName = some (.integer 128) from
      (lookup_cons_ne rfl).trans ((lookup_cons_ne rfl).trans hthr)]
    rfl
  have hk : SyncCut.phaseOf ((b104 N E C T r tx y).barrierNext sync 4).names = .ok 5 := rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx,
    (program_eq_hides _ _ _ (rfl : hidesL ((b104 N E C T r tx y).barrierNext sync 4).signals Bool.false
      ((b104 N E C T r tx y).barrierNext sync 4).todo = Bool.false)).2 σ,
    next_at_site (rest := []) σ (rfl : ((b104 N E C T r tx y).barrierNext sync 4).todo = [sync]) rfl rfl rfl,
    show sync = Cursor.syncThreads from rfl, Cursor.resolveCut_syncThreads, worker_agent, genAgent,
    Cursor.resolveBlockBarrier_thread (threads := 128) (k := 5) ?hn ?hk]
  · rfl
  · exact hn
  · exact hk

/-- CANDIDATE (round 16). **After patched `107` the thread finishes.** -/
theorem genK23_finish107 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (y : Cursor) (σ : DistState) :
    ((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).next (.ok (e107 N E C T r tx y)) σ = .finish := by
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ rfl).2 σ]
  rfl

/-! ### Round 16: the walk through `DD:91`–`DD:107`, ending in `.finish` -/

/-- Round 16. The `DD:99` and patched `104`–`107` events of a CTA 0 thread. -/
def k23Seg99 (N r tx : Nat) : Trace :=
  (if tx < N then [(genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx)] else []) ++
  [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4), (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5)] ++
  (if tx < N then [(genAgent r 0 tx, ld72Ev r tx)] else []) ++
  [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5)]

/-- CANDIDATE (round 16). **The walk from `DD:91` to `.finish`**: from a cursor before `DD:91` with
the bindings `Names91` and block-barrier phase `4`, under `K23Plan`, the thread emits `k23Seg99`
and then finishes (or finishes earlier, when the patched `106` load continuation fails). Because it
ends in `.finish`, it walks `k23Seg99 N r tx ++ z` for every `z`, under any memory premise. -/
theorem genK23_uwalk99 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact .stop fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact .stop fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact .stop fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

/-- CANDIDATE (round 16). **`genK23_uwalk87` with a continuation**: after the `DD:87` return the walk
goes on with any walk from `q88`. -/
theorem genK23_uwalk87G (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok (q88 N E C T r tx p)) tl) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem lookup_q88 {N E C T r tx : Nat} {p : Cursor} {n : Name} (h1 : (n == SyncCut.phaseName) = Bool.false)
    (h2 : (n == `sum) = Bool.false) : (q88 N E C T r tx p).names.lookup n = p.names.lookup n := by
  show List.lookup n ((SyncCut.phaseName, _) :: (SyncCut.phaseName, _) :: names80 N E C T r tx p.names) = _
  rw [lookup_cons_ne h1, lookup_cons_ne h1, names80_lookup h2]

theorem names91_q88 {N E C T r tx : Nat} {p : Cursor} (h : Names91 N C r tx p.names) :
    Names91 N C r tx (q88 N E C T r tx p).names :=
  ⟨(lookup_q88 rfl rfl).trans h.tx, (lookup_q88 rfl rfl).trans h.nr, (lookup_q88 rfl rfl).trans h.prb,
   (lookup_q88 rfl rfl).trans h.rpm, (lookup_q88 rfl rfl).trans h.cso, (lookup_q88 rfl rfl).trans h.ceo,
   (lookup_q88 rfl rfl).trans h.chi, (lookup_q88 rfl rfl).trans h.cti, (lookup_q88 rfl rfl).trans h.bs,
   (lookup_q88 rfl rfl).trans h.key, (lookup_q88 rfl rfl).trans h.cnt, (lookup_q88 rfl rfl).trans h.ph,
   (lookup_q88 rfl rfl).trans h.wd, (lookup_q88 rfl rfl).trans h.thr, (lookup_q88 rfl rfl).trans h.dep⟩

theorem names91_lt (plan : Ops.FillPlan) {N E C A T r tx : Nat} (σ σ' σ₂ σ₃ : DistState) (x : Expr.Scalar)
    (σ₄ σ₅ σ₆ : DistState) :
    Names91 N C r tx (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₆).names := by
  unfold p74lt q74lt; rw [acqFrame_eq]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem names91_ge (plan : Ops.FillPlan) {N E C A T r tx : Nat} (σ σ' σ'' σ₄ σ₅ σ₆ : DistState) :
    Names91 N C r tx (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆).names := by
  obtain ⟨-, R, hR⟩ := acq_run (N := N) (E := E) (C := C) (T := T) (r := r) (tx := tx) (genLib plan N E C T r 0 tx)
    ((q71ge (factFrame N E C A T r tx σ none) σ' σ'' σ₄).frame σ₅)
  unfold p74ge q74ge; rw [hR]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- CANDIDATE (round 16). **`genK23_uwalk71_lt4` through patched `107`**: after the `DD:87` return the
walk goes on with `genK23_uwalk99`, so it ends in `.finish`. -/
theorem genK23_uwalk71_lt5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z : Trace) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ z))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87G plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99 plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl z))

/-- Round 16. The walked trace of a CTA 0 thread through the patched `107` return, where it finishes. -/
def k23Own5 (N E r tx : Nat) : Trace := k23Own4 N E r tx ++ k23Seg99 N r tx

/-- CANDIDATE (round 16). **Every start of a CTA 0 thread walks `k23Own5 N E r tx` and then
finishes**, under `K23G4` and the plan premise `K23Plan`: it walks `k23Own5 N E r tx ++ z` for
every `z`. -/
theorem genK23_uwalk5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z : Trace) :
    UWalk (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) pc
      (k23Own5 N E r tx ++ z) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlG plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5 plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geG plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87G plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99 plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl z))

/-- If a list is a prefix of, or extends, `tr ++ [y]` for two different `y`, it is a prefix of `tr`. -/
theorem prefix_of_ext {α : Type} {l tr : List α} {y₁ y₂ : α} (hne : y₁ ≠ y₂)
    (h₁ : l <+: tr ++ [y₁] ∨ tr ++ [y₁] <+: l) (h₂ : l <+: tr ++ [y₂] ∨ tr ++ [y₂] <+: l) : l <+: tr := by
  by_cases hl : l.length ≤ tr.length
  · rcases h₁ with h | h
    · exact List.prefix_of_prefix_length_le h (List.prefix_append _ _) hl
    · have := h.length_le; simp at this; omega
  · have up : ∀ {y}, (l <+: tr ++ [y] ∨ tr ++ [y] <+: l) → tr ++ [y] <+: l := fun {y} h => by
      rcases h with h | h
      · have := h.length_le; simp at this
        exact (h.eq_of_length (by simp; omega)) ▸ List.prefix_refl _
      · exact h
    have a₁ := up h₁
    have a₂ := up h₂
    have e := (List.prefix_of_prefix_length_le a₁ a₂ (by simp)).eq_of_length (by simp)
    exact absurd (by simpa using e) hne

/-- CANDIDATE (round 16). **The run-to-trace link for CTA 0 through `.finish`**: in every run, the
entries of a CTA 0 thread are a prefix of `k23Own5`. No run takes a CTA 0 thread past its walked
events, because the walk ends in `.finish`. -/
theorem genK23_cta0_link5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own5 N E r tx := by
  have h := fun z => (Run.k23_ownWalk (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk5 plan env σ₀ hS hP hr htx hNE pc hs z) hG run).1
  exact prefix_of_ext (y₁ := (genAgent r 0 tx, ld72Ev r 0)) (y₂ := (genAgent r 0 tx, ld72Ev r 1))
    (by simp [ld72Ev]) (h _) (h _)

set_option maxHeartbeats 1600000 in
/-- CANDIDATE (round 16). **`k23Own5` keeps the discipline under `K23Roster`**: the `DD:99` arrival
and return are rendezvous halves `4` and `5`, and patched `107` gives block-barrier halves `4`
and `5`. -/
theorem k23Own5_disc {P : Type} {l : Launch P} {N E r tx : Nat} (hr : r < N) (htx : tx < 128)
    (hro : K23Roster N l) : RosterDiscipline l (k23Own5 N E r tx) := by
  apply RosterDiscipline.of_count
  have hf : (k23Own5 N E r tx).filter k23Count =
      [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
       (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 0), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4),
       (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5),
       (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 4), (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5)] := by
    rw [k23Own5, k23Own4, k23Own3, k23Own]
    simp only [List.filter_append]
    rw [show (k23Mid N E r tx).filter k23Count = [] from
        List.filter_eq_nil_iff.2 (fun y hy => by simp [k23Mid_quiet N E r tx y hy])]
    unfold k23Sync3 k23Seg87 k23Seg99
    by_cases h : tx < N <;> simp only [h, ↓reduceIte] <;> rfl
  rw [hf]
  obtain ⟨⟨L0, h0, l0, n0, i0, m0⟩, hb⟩ := hro
  obtain ⟨L1, h1, l1, n1, i1, m1⟩ := hb r 0 hr (Nat.succ_pos N)
  have a0 := m0 r tx hr htx
  have a1 := m1 tx htx
  apply RosterDiscipline.of_entries
  intro i hi c hc
  simp at hi
  interval_cases i
  all_goals
    simp [BlocksCut.half, SyncCut.half, Event.bump?, Trace.arrivals]
  all_goals
    intros
    subst_vars
    simp_all [BlocksCut.counter, SyncCut.phaseObject, Counter.IsBarrier]

/-- CANDIDATE (round 16). **The roster discipline of the CTA 0 entries of every run, without the
not-past hypothesis**: under `K23Roster`, the plan premise `K23Plan` and the memory premise `K23G4`
of each CTA 0 thread in every run, the CTA 0 entries of every run keep the discipline. Not covered:
the CTAs `bx ≥ 1` (`K23BxRestRoster`, held for #2887).

**Possibly vacuous (hG).** `hG` is a reachability premise on the launch's own memory, not a premise
on the input, and no instance discharges it: `genK23_cta0_rosters5_N2` discharges every other
premise at `N = 2`, and `k23N2_hG_initial` gives `hG` only in the zero-step run. It is also
stronger than the source needs (a premise strength limit, not a refusal; see `K23SumsInt`): at
`N = 2` it excludes the valid input `(2^30, 0)` (a hand reading, not machine-checked).
`genK23_cta0_rosters5Y` weakens it to `hSeg`. -/
theorem genK23_cta0_rosters5 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hG : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
        K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own5_disc hr htx hro).of_prefix
        (genK23_cta0_link5 plan env σ₀ hS hP hr htx hNE (hG r tx hr htx) run)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

#axiomsClean rest87_eq
#axiomsClean k23Plan_sat
#axiomsClean view_addr
#axiomsClean view_disj
#axiomsClean copy91_admits
#axiomsClean copySide_ident
#axiomsClean copy91_contract
#axiomsClean clear_contract
#axiomsClean apply_ok
#axiomsClean copy91_run
#axiomsClean clear_run
#axiomsClean seq_ok
#axiomsClean seg91_run
#axiomsClean natOf_key
#axiomsClean phaseOf_of
#axiomsClean genK23_dd99_word
#axiomsClean Names99.skip
#axiomsClean names99_of
#axiomsClean names99_rv
#axiomsClean genK23_dd99_arrive_lt
#axiomsClean genK23_dd99_arrive_ge
#axiomsClean genK23_dd99_return
#axiomsClean ld105_ok
#axiomsClean lookup_rv
#axiomsClean genK23_ld105_next
#axiomsClean genK23_sync107_arrive_lt
#axiomsClean genK23_sync107_arrive_ge
#axiomsClean genK23_sync107_return
#axiomsClean genK23_finish107
#axiomsClean genK23_uwalk99
#axiomsClean genK23_uwalk87G
#axiomsClean lookup_q88
#axiomsClean names91_q88
#axiomsClean names91_lt
#axiomsClean names91_ge
#axiomsClean genK23_uwalk71_lt5
#axiomsClean genK23_uwalk5
#axiomsClean prefix_of_ext
#axiomsClean genK23_cta0_link5
#axiomsClean k23Own5_disc
#axiomsClean genK23_cta0_rosters5
#print axioms k23Plan_sat
#print axioms seg91_run
#print axioms genK23_dd99_word
#print axioms genK23_dd99_arrive_ge
#print axioms genK23_dd99_return
#print axioms genK23_ld105_next
#print axioms genK23_sync107_arrive_lt
#print axioms genK23_sync107_arrive_ge
#print axioms genK23_sync107_return
#print axioms genK23_finish107
#print axioms genK23_uwalk99
#print axioms genK23_uwalk5
#print axioms genK23_cta0_link5
#print axioms k23Own5_disc
#print axioms genK23_cta0_rosters5


/-! ## Round 17: the memory premise read where each segment runs, and an `N = 2` instance -/

/-- Round 17. **A walk of one agent's own events with a premise per entry.** As `UWalk`, but the
memory premise `G y` of the head entry `y` is read only at the memory where the segment before `y`
runs; a stop finishes at every memory. -/
inductive UWalkY {P : Type} (l : Launch P) (a : Agent) (G : Agent × Event → DistState → Prop) : P → Trace → Prop
  | nil (pc : P) : UWalkY l a G pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G y σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G y σ → (l.program a).next pc σ = .emitGroup e [] k → UWalkY l a G (k vs) tr) :
      UWalkY l a G pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hf : ∀ σ, (l.program a).next pc σ = .finish) : UWalkY l a G pc tr

/-- Round 17. A walk that needs no memory premise is a walk under any per-entry premise. -/
theorem UWalk.toY {P : Type} {l : Launch P} {a : Agent} {G : Agent × Event → DistState → Prop}
    {pc : P} {tr : Trace} (w : UWalk l a (fun _ => True) pc tr) : UWalkY l a G pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | cons hni h _ ih => exact .cons hni (fun σ _ => h σ trivial) (fun σ e k vs _ hn => ih σ e k vs trivial hn)
  | stop hf => exact .stop fun σ => hf σ trivial

/-- Round 17. **The per-entry memory premise of a CTA 0 thread** (CANDIDATE, named). Before the
`DD:66` store (`tx < N`), the `DD:66` cell holds an integer; before the `DD:68` store of iteration
`v`, that `DD:68` cell holds an integer whose int32 truncation is not `-2^31`; before the `DD:87`
arrival, `K23SumsInt`. Each part is read only at the memory where the segment before that entry
runs, so `K23SumsInt` is read before the thread's own `DD:75` prefix rewrite, not after it. Every
other entry needs nothing. **Correction (round 20).** The `DD:87` arrival entry is equal to the
patched `74` and the `DD:107` arrival entries (`k23Arr_even`), so part 3 is also read at those
two entries, and at `DD:107` it is read after the own rewrite (`k23Arr_at107`). -/
def K23SegPre (N E A r tx : Nat) (y : Agent × Event) (σ : DistState) : Prop :=
  (y = (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
  (∀ v < E / N, y = st68Tr N E r tx v → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
       -2^31 < (Int32.ofInt z).toInt) ∧
  (y = (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2) → K23SumsInt N E A r tx σ)

/-- Round 17. `K23SegPre` is weaker than `K23G4`, at every entry. -/
theorem k23SegPre_of_G4 {N E A r tx : Nat} {σ : DistState} (h : K23G4 N E A r tx σ) (y : Agent × Event) :
    K23SegPre N E A r tx y σ :=
  ⟨fun _ hlt => (h.1 hlt).1, fun v hv _ hlt => (h.1 hlt).2 v hv, fun _ => h.2⟩

/-- Round 17. The patched `72` and `105` acquire loads need no premise. -/
theorem k23SegPre_ld72 (N E A r tx i : Nat) (σ : DistState) : K23SegPre N E A r tx (genAgent r 0 tx, ld72Ev r i) σ :=
  ⟨fun h => by simp [ld72Ev] at h, fun _ _ h => by simp [ld72Ev, st68Tr] at h,
   fun h => by simp [ld72Ev, SyncCut.half] at h⟩

/-- Round 17. The link invariant of `Run.k23_ownWalkY`. -/
def LinkInvY {P : Type} (l : Launch P) (a : Agent) (G : Agent × Event → DistState → Prop) (tr : Trace) (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalkY l a G pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalkY l a G (k vs) rest) ∨ c.pc a = none))

theorem LinkInvY.step {P : Type} {l : Launch P} {a : Agent} {G : Agent × Event → DistState → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInvY l a G tr s)
    (hG : ∀ pc, s.pc a = some (.ready pc) → ∀ y, ownOf a s.trace ++ [y] <+: tr → G y s.mem) (move : step l s ch u) :
    LinkInvY l a G tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hGy := hG _ h1 y ⟨rest, by rw [e1, e2]; simp⟩
        cases w with
        | stop hf => exact .inr (.inr (by simp [hf s.mem, Next.cursor]))
        | cons hni hw tl =>
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hGy
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hGy hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

/-- CANDIDATE (round 17). **`Run.k23_ownWalk` with the premise read per entry, where the segment
runs**: if every start of `a` walks `tr` with per-entry premises `G` (`UWalkY`), and in every run,
whenever `a` is ready to run the segment before its next walked entry `y`, `G y` holds at that
memory, then the entries of `a` are a prefix of `tr` or extend it. -/
theorem Run.k23_ownWalkY {P : Type} {l : Launch P} {a : Agent} {G : Agent × Event → DistState → Prop} {tr : Trace}
    {σ : DistState} (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalkY l a G pc tr)
    (hG : ∀ sched c, Run l (l.initial σ) sched c → ∀ pc, c.pc a = some (.ready pc) →
      ∀ y, ownOf a c.trace ++ [y] <+: tr → G y c.mem)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    (ownOf a f.trace <+: tr ∨ tr <+: ownOf a f.trace) ∧ (l.start a = none → ownOf a f.trace = []) := by
  have go : ∀ {s u : Config P} {cs pre}, Run l (l.initial σ) pre s → Run l s cs u →
      LinkInvY l a G tr s → LinkInvY l a G tr u := by
    intro s u cs pre r0 r
    induction r generalizing pre with
    | nil => exact id
    | cons first _ ih =>
      exact fun inv => ih (k23Run_snoc r0 first) (inv.step hthr (hG _ _ r0) first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInvY l a G tr (l.initial σ) := by
    refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
    · cases hs : l.start b <;> simp_all [Launch.initial]
    · cases tr with
      | nil => exact .inl (List.nil_prefix)
      | cons y rest =>
        cases hs : l.start a with
        | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inr (.inr (by simp [Launch.initial, hs]))⟩
        | some pc =>
          exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
              .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩
  have inv := go (.nil _) run inv0
  obtain ⟨-, hnone, main⟩ := inv
  refine ⟨?_, fun hn => (hnone hn).2.1⟩
  rcases main with hp | ⟨done, y, rest, e1, e2, -⟩
  · exact .inr hp
  · exact .inl (by rw [e2, e1]; exact List.prefix_append _ _)

/-- Round 17. `genK23_uwalk_itersG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_itersY (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := hG.2.1 v' hv' rfl hlt
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := hG.2.1 v' hv' rfl hlt
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersY plan env σ₀ hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 17. `genK23_uwalk_lt_tlG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_lt_tlY (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (K23SegPre N E A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := hG.1 rfl hlt
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := hG.1 rfl hlt
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, K23SegPre N E A r tx (st68Tr N E r tx 0) σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := hG.2.1 0 hk0 rfl hlt
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersY plan env σ₀ hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 17. `genK23_uwalk_geG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_geY (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

/-- Round 17. `genK23_uwalk87G` with the per-entry premise: `K23SumsInt` is read only at the
memory where the `DD:73`–`DD:86` segment runs, before its in-place prefix rewrite. -/
theorem genK23_uwalk87Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) (.ok (q88 N E C T r tx p)) tl) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ (hσ : K23SegPre N E A r tx (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2) σ) => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hσ.2.2 rfl)
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

/-- Round 17. `genK23_uwalk71_lt5` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk71_lt5Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z : Trace) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ z))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87Y plan env σ₀ hr htx hN
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (UWalk.toY (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl z)))

/-- CANDIDATE (round 17). **`genK23_uwalk5` with the per-entry premise `K23SegPre`**: the
`DD:66` cell is read only where the `DD:65`–`DD:66` segment runs, each `DD:68` cell only where its
iteration runs, and `K23SumsInt` only where the `DD:73`–`DD:86` segment runs. -/
theorem genK23_uwalk5Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z : Trace) :
    UWalkY (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPre N E A r tx) pc
      (k23Own5 N E r tx ++ z) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop fun σ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlY plan env σ₀ hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5Y plan env σ₀ hr htx hlt hN hP σ σ' σ₂ σ₃ σ₄ x z)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geY plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87Y plan env σ₀ hr htx hN
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (UWalk.toY (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl z)))

/-- CANDIDATE (round 17). **The run-to-trace link for CTA 0 with the premise where each segment
runs**: in every run, the entries of a CTA 0 thread are a prefix of `k23Own5`, if in every run,
whenever the thread is ready to run the segment before its next walked entry `y`, `K23SegPre y`
holds at that memory. -/
theorem genK23_cta0_link5Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hSeg : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 N E r tx → K23SegPre N E A r tx y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own5 N E r tx := by
  have h := fun i => (Run.k23_ownWalkY (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk5Y plan env σ₀ hS hP hr htx hNE pc hs [(genAgent r 0 tx, ld72Ev r i)])
    (fun sched c hc pc hpc y hy => by
      rcases List.prefix_concat_iff.1 hy with e | e
      · have hy' : y = (genAgent r 0 tx, ld72Ev r i) := by simpa using congrArg List.getLast? e
        rw [hy']; exact k23SegPre_ld72 N E A r tx i c.mem
      · exact hSeg sched c hc pc hpc y e) run).1
  exact prefix_of_ext (y₁ := (genAgent r 0 tx, ld72Ev r 0)) (y₂ := (genAgent r 0 tx, ld72Ev r 1))
    (by simp [ld72Ev]) (h 0) (h 1)

/-- CANDIDATE (round 17). **The roster discipline of the CTA 0 entries of every run, with the memory
premise read where each segment runs**: as `genK23_cta0_rosters5`, with the run invariant `hG`
(`K23G4` at every reachable memory) weakened to `hSeg` (`K23SegPre` of the next walked entry at each
memory where the thread is ready to run the segment before it). `genK23_cta0_rosters5_of_Y` shows
that `hG` implies `hSeg`. Possibly vacuous (hSeg): `hSeg` is a premise on the runs of the launch,
not on the input, and no instance discharges it. Not covered: the CTAs `bx ≥ 1` (`K23BxRestRoster`,
held for #2887). -/
theorem genK23_cta0_rosters5Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hSeg : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 N E r tx → K23SegPre N E A r tx y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own5_disc hr htx hro).of_prefix
        (genK23_cta0_link5Y plan env σ₀ hS hP hr htx hNE (hSeg r tx hr htx) run)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)

/-- Round 17. **`hSeg` is weaker than `hG`**: `genK23_cta0_rosters5` follows from
`genK23_cta0_rosters5Y`, through `k23SegPre_of_G4`. -/
theorem genK23_cta0_rosters5_of_Y (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hG : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
        K23G4 N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5Y plan env σ₀ hS hP hNE hro
    (fun r tx hr htx sched c hc _ _ y _ => k23SegPre_of_G4 (hG r tx hr htx sched c hc) y) run

/-! ### Round 17: an `N = 2` instance of `genK23_cta0_rosters5` (C1 of the pre-review of round 16)

At `N = 2`, `E = 2`, `C = A = T = 1`, with the plan `(0, 128, 1)` and the environment whose roster
is the 256 CTA 0 threads for `BlocksCut.counter 0` and the CTA's 128 threads for each phase object,
every premise of `genK23_cta0_rosters5` and `genK23_cta0_rosters5Y` except the run invariant (`hG`,
respectively `hSeg`) is discharged. -/

/-- Round 17. The `N = 2` CTA 0 roster: agent `i ↦ genAgent (i / 128) 0 (i % 128)`. -/
def k23N2L0 : List Agent := (List.range 256).map fun i => genAgent (i / 128) 0 (i % 128)

/-- Round 17. The 128 threads of CTA `bx` on rank `r`. -/
def k23N2Lb (r bx : Nat) : List Agent := (List.range 128).map fun tx => genAgent r bx tx

/-- Round 17. The roster of the `N = 2` instance. -/
def k23N2Roster : Counter → Option (List Agent)
  | .rendezvous 2 => some k23N2L0
  | .phase ⟨r, [bx]⟩ _ => some (k23N2Lb r bx)
  | _ => none

/-- Round 17. The environment of the `N = 2` instance: any base environment, with the roster
`k23N2Roster` and every initial count `0`. -/
noncomputable def k23N2Env (e : Dist.Launch Unit) : Dist.Launch Unit :=
  { e with roster := k23N2Roster, abstractInitial := fun _ => 0 }

/-- Round 17. The fill plan of the `N = 2` instance. -/
def k23N2Plan : Ops.FillPlan := fun _ => (0, 128, 1)

theorem genAgent_inj {r bx tx r' bx' tx' : Nat} (h : genAgent r bx tx = genAgent r' bx' tx') :
    r = r' ∧ bx = bx' ∧ tx = tx' := by
  simp [genAgent] at h; obtain ⟨⟨h1, h2⟩, -, h3⟩ := h; exact ⟨h1, h2, h3⟩

theorem k23N2_roster_eq (e : Dist.Launch Unit) (σ₀ : DistState) :
    (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).roster = k23N2Roster := rfl

theorem k23N2_init_eq (e : Dist.Launch Unit) (σ₀ : DistState) :
    (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).abstractInitial = fun _ => 0 := rfl

/-- CANDIDATE (round 17). `K23Roster 2` holds for the `N = 2` instance, at every base environment. -/
theorem k23N2_roster_sat (e : Dist.Launch Unit) (σ₀ : DistState) :
    K23Roster 2 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) := by
  rw [K23Roster, k23N2_roster_eq]
  refine ⟨⟨k23N2L0, ?_, ?_, ?_, by simp [Launch.initialCount, BlocksCut.counter, k23N2_init_eq], ?_⟩, ?_⟩
  · rfl
  · refine List.Nodup.map_on (fun i hi j hj h => ?_) List.nodup_range
    obtain ⟨h1, -, h3⟩ := genAgent_inj h
    simp at hi hj; rw [← Nat.div_add_mod i 128, ← Nat.div_add_mod j 128, h1, h3]
  · simp [k23N2L0]
  · intro r tx hr htx
    exact List.mem_map.2 ⟨r * 128 + tx, by simp; omega, by
      rw [show (r * 128 + tx) / 128 = r by omega, show (r * 128 + tx) % 128 = tx by omega]⟩
  · intro r bx hr hbx
    refine ⟨k23N2Lb r bx, rfl, ?_, by simp [k23N2Lb], by simp [Launch.initialCount, SyncCut.phaseObject, k23N2_init_eq],
      fun tx htx => List.mem_map.2 ⟨tx, by simpa using htx, rfl⟩⟩
    exact List.Nodup.map_on (fun i _ j _ h => (genAgent_inj h).2.2) List.nodup_range

/-- CANDIDATE (round 17). The all-zero memory satisfies `K23G4` for every CTA 0 thread at `N = 2`,
`E = 2`, `A = 1`, in both cases `tx < N` and, for `tx = 0`, `tx < E / N`. -/
theorem k23N2_zeroMem_G4 (r tx : Nat) : K23G4 2 2 1 r tx zeroMem := by
  have h0 : nw 0 = 0 := rfl
  have hc : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  refine ⟨fun _ => ⟨⟨0, hc _⟩, fun v _ => ⟨0, hc _, by decide⟩⟩, fun _ =>
    ⟨fun _ => 0, fun j _ => hc _, fun k hk => ?_⟩, fun _ => ⟨fun _ => 0, fun j _ => hc _, fun k hk => ?_, by norm_num,
      by simp [psum, h0], by simp [psum, h0, In32]⟩⟩
  all_goals interval_cases k <;> simp [psum, h0, In32]

/-- CANDIDATE (round 17). **`genK23_cta0_rosters5` at `N = 2`** (`E = 2`, `C = A = T = 1`): every
premise is discharged except the run invariant `hG`, which is the only remaining hypothesis.
Possibly vacuous (hG): no run of the instance is shown to keep `K23G4`. -/
theorem genK23_cta0_rosters5_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hG : ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
        K23G4 2 2 1 r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5 k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hG run

/-- CANDIDATE (round 17). **`genK23_cta0_rosters5Y` at `N = 2`**: every premise is discharged except
the run invariant `hSeg`. Possibly vacuous (hSeg). -/
theorem genK23_cta0_rosters5Y_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hSeg : ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 2 2 r tx → K23SegPre 2 2 1 r tx y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5Y k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hSeg run

/-- Round 17. `hG` holds at the initial configuration of the `N = 2` instance (the
zero-step run). -/
theorem k23N2_hG_initial (e : Dist.Launch Unit) (σ₀ : DistState) (r tx : Nat) :
    K23G4 2 2 1 r tx ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem).mem := k23N2_zeroMem_G4 r tx

/-! ### Round 18: the footprint-scoping lemmas on the generated launch (#2971, #2973)

`Unroll.program_segment_home` bounds every footprint cell of a segment by `AccessibleAt symm`
for the segment's agent. It needs `Home` names at the cursor, `AllocsScoped` and
`ContractsHome` for the library; `threadLibraryAt_contractsHome` gives the last for the
per-thread library `genLib`. Here the bound is applied at the start cursor of every thread of
every CTA, with no walk. The set it gives is `AccessibleAt symm a`: the thread's own local
cells, every global cell of its own rank, and the symmetric regions of the other ranks. -/

/-- CANDIDATE (round 18). Every tensor of rank `r` is a global region at rank `r`. -/
theorem genK23_tensorsHome (symm : VeriTile.Triton.RegionName → Bool) (N E C T r bx tx : Nat) :
    (genArgs N E C T r bx tx).TensorsHome symm :=
  ScaleArgs.tensorsHome_of_B (by simp [ScaleArgs.tensorsHomeB, genArgs, tensors, view])

/-- CANDIDATE (round 18). The names of a K23 start frame (the exchange cells `wxs` in front of the
launch frame) are `Home` for the thread, for every `symm`. -/
theorem genK23_start_home (symm : VeriTile.Triton.RegionName → Bool) {N E C T r bx tx : Nat}
    {σ₀ : DistState} {fr : Expr.Frame} (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) :
    Expr.Home symm (genAgent r bx tx) (wFrame r bx tx fr).names :=
  Expr.home_append (bindings_home symm ⟨r, [bx]⟩ (tx / 32) tx 1 _)
    (ScaleArgs.toExecFrame_home h (genK23_tensorsHome symm N E C T r bx tx) rfl)

/-- CANDIDATE (round 18). **The start segment of every thread is accessible.** For every thread of
every CTA `bx ≤ N` on every rank `r < N`, including the CTAs `bx ≥ 1`, which are not walked, every
cell the segment at its start cursor may read or write is `AccessibleAt symm` for the thread, in
every state and for every `symm`. By `Unroll.program_segment_home` (#2971) and
`threadLibraryAt_contractsHome` (#2973). -/
theorem genK23_start_segment_home (symm : VeriTile.Triton.RegionName → Bool) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ₀ : DistState) {N E C A T r bx tx : Nat} (hN : N < int32Limit)
    (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).reads σ ∪
        (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      AccessibleAt symm (genAgent r bx tx) q := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  rw [genK23_program plan env σ₀ hr hbx htx]
  refine Unroll.program_segment_home (symm := symm) (ctx := (genArgs N E C T r bx tx).worker)
    (lib := genLib plan N E C T r bx tx) (threadLibraryAt_contractsHome symm _ _ _ _ plan)
    (thread_allocsScoped _ _ _) _ _ ?_ σ
  exact genK23_start_home symm hf

/-- CANDIDATE (round 18). **Segment writes in every run.** In every run of the generated launch,
a segment step of any agent changes only cells `AccessibleAt l.symm` for that agent. The frame is
`genK23_footReach_all` at the reachable program state (`ReachWrap.run_reach`); the bound is the
step's own `access` premise. This covers segment steps only, not group firings or deliveries. -/
theorem genK23_segment_writes_acc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sched : Schedule} {s t : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched s)
    {a : Agent} {pc : Except String Cursor} (hpc : s.pc a = some (.ready pc))
    (hstep : step (genK23Launch plan env σ₀ N E C A T) s (.agent a) t) {p : Addr}
    (hp : t.mem.cell p ≠ s.mem.cell p) :
    AccessibleAt (genK23Launch plan env σ₀ N E C A T).symm a p := by
  cases hstep with
  | segment atPC code owner access success =>
    rw [hpc] at atPC; cases atPC
    have hfs := genK23_footReach_all plan env σ₀ N E C A T a _ ((run_reach run).1 a _ hpc)
    by_cases hw : p ∈ ((genK23Launch plan env σ₀ N E C A T).program a |>.segment pc).writes s.mem
    · exact (access p (Or.inr (code ▸ hw))).1
    · exact absurd (hfs.frame _ _ (code ▸ success) p hw) hp
  | fire atPC _ _ => rw [hpc] at atPC; cases atPC

/-- CANDIDATE (round 18). **The accessible set contains the `num_tokens_*` cells of the thread's
own rank**, for every `symm`. So the disjointness of step 3 of the round 18 plan (the static write
set misses every `num_tokens_*` cell) is false for the set these lemmas give; it is not a store of
the kernel, only the granularity of `AccessibleAt`. -/
theorem genK23_acc_num_tokens (symm : VeriTile.Triton.RegionName → Bool) (r bx tx i : Nat) :
    AccessibleAt symm (genAgent r bx tx) ⟨.global r, ⟨"num_tokens_per_rank"⟩, i⟩ ∧
      AccessibleAt symm (genAgent r bx tx) ⟨.global r, ⟨"num_tokens_per_expert"⟩, i⟩ := by
  simp [AccessibleAt, Accessible, genAgent, Agent.rankOf]

/-- CANDIDATE (round 18). A cell of a non-symmetric region on rank `r` is not accessible to a
thread of another rank. -/
theorem genK23_remote_not_acc {symm : VeriTile.Triton.RegionName → Bool} {n : String}
    (hs : symm ⟨n⟩ = Bool.false) {q r : Nat} (hq : q ≠ r) (bx tx i : Nat) :
    ¬ AccessibleAt symm (genAgent q bx tx) ⟨.global r, ⟨n⟩, i⟩ :=
  not_accessibleAt_of_remote_not_symm rfl (by simpa [genAgent, Agent.rankOf] using Ne.symm hq) hs

/-- CANDIDATE (round 18). **The remote half of the disjointness.** In every run, a segment step of a
thread of rank `q` leaves every cell of a region `n` on another rank `r` unchanged, when `n` is not
on the environment's symmetric heap (for example `num_tokens_per_rank` and `num_tokens_per_expert`,
if the host does not place them there). Segment steps only. -/
theorem genK23_segment_remote_frame (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sched : Schedule} {s t : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched s)
    {q bx tx : Nat} {pc : Except String Cursor} (hpc : s.pc (genAgent q bx tx) = some (.ready pc))
    (hstep : step (genK23Launch plan env σ₀ N E C A T) s (.agent (genAgent q bx tx)) t)
    {n : String} (hs : env.symm ⟨n⟩ = Bool.false) {r : Nat} (hq : q ≠ r) (i : Nat) :
    t.mem.cell ⟨.global r, ⟨n⟩, i⟩ = s.mem.cell ⟨.global r, ⟨n⟩, i⟩ :=
  Classical.byContradiction fun hp =>
    genK23_remote_not_acc hs hq bx tx i (genK23_segment_writes_acc plan env σ₀ run hpc hstep hp)

#axiomsClean genK23_tensorsHome
#axiomsClean genK23_start_home
#axiomsClean genK23_start_segment_home
#axiomsClean genK23_segment_writes_acc
#axiomsClean genK23_acc_num_tokens
#axiomsClean genK23_remote_not_acc
#axiomsClean genK23_segment_remote_frame
#print axioms genK23_start_segment_home
#print axioms genK23_segment_writes_acc
#print axioms genK23_acc_num_tokens
#print axioms genK23_segment_remote_frame

#axiomsClean UWalk.toY
#axiomsClean k23SegPre_of_G4
#axiomsClean k23SegPre_ld72
#axiomsClean LinkInvY.step
#axiomsClean Run.k23_ownWalkY
#axiomsClean genK23_uwalk_itersY
#axiomsClean genK23_uwalk_lt_tlY
#axiomsClean genK23_uwalk_geY
#axiomsClean genK23_uwalk87Y
#axiomsClean genK23_uwalk71_lt5Y
#axiomsClean genK23_uwalk5Y
#axiomsClean genK23_cta0_link5Y
#axiomsClean genK23_cta0_rosters5Y
#axiomsClean genK23_cta0_rosters5_of_Y
#axiomsClean genAgent_inj
#axiomsClean k23N2_roster_eq
#axiomsClean k23N2_init_eq
#axiomsClean k23N2_roster_sat
#axiomsClean k23N2_zeroMem_G4
#axiomsClean genK23_cta0_rosters5_N2
#axiomsClean genK23_cta0_rosters5Y_N2
#axiomsClean k23N2_hG_initial
#print axioms UWalk.toY
#print axioms Run.k23_ownWalkY
#print axioms genK23_uwalk5Y
#print axioms genK23_cta0_link5Y
#print axioms genK23_cta0_rosters5Y
#print axioms genK23_cta0_rosters5_of_Y
#print axioms k23N2_roster_sat
#print axioms k23N2_zeroMem_G4
#print axioms genK23_cta0_rosters5_N2
#print axioms genK23_cta0_rosters5Y_N2

/-! ### Round 19: the `num_tokens_*` columns are framed (#2985 P17)

`K23SegPre` (parts 1 and 2) reads the `num_tokens_per_rank` and `num_tokens_per_expert` cells of
the thread's own rank. These are input columns. P17's name-level write footprint
(`program_segment_writes_thread`) bounds the writes of a segment by the buffers bound to the names
its remaining code stores to, and its event frames (`FireGroup.cell_frame`, `resolveSt_writes`)
bound the group firings. The step frame (`genK23_step_nt`) is a case split on the step with
`FootprintSound` only at reachable ready cursors, not `step_cell_frame`. Here:
the start segment of every thread of every CTA writes no `num_tokens_*` cell; a `T.st` cut whose
operand buffers avoid those regions writes none either; and, in every run, the `num_tokens_*`
cells keep their initial values if every reachable segment and every reachable group avoids
them and no group initiates a transfer. Under that frame and a premise on the input, parts 1 and 2 of
`K23SegPre` hold at every reachable memory, so `hSeg` reduces to its part 3 (`K23SumsInt` before
the `DD:87` arrival) and the two frame obligations, of which the start segment is discharged. -/

/-- Round 19. The two input regions `K23SegPre` reads (parts 1 and 2). -/
def k23NT : List VeriTile.Triton.RegionName := [⟨"num_tokens_per_rank"⟩, ⟨"num_tokens_per_expert"⟩]

/-- Round 19. A cell that is not a global cell of a `num_tokens_*` region. -/
def NotNT (p : Addr) : Prop := (∀ q, p.space ≠ .global q) ∨ p.region ∉ k23NT

theorem notNT_baseClosed : BaseClosed NotNT := by
  rintro p q hs hr (h | h)
  · exact .inl fun q' => hs ▸ h q'
  · exact .inr (hr ▸ h)

theorem notNT_local (p : Addr) (h : ∀ q, p.space ≠ .global q) : NotNT p := .inl h

/-- Round 19. A global `num_tokens_*` cell is not `NotNT`. -/
theorem not_notNT_rank (r i : Nat) : ¬ NotNT ⟨.global r, ⟨"num_tokens_per_rank"⟩, i⟩ := by
  rintro (h | h)
  · exact h r rfl
  · exact h (by simp [k23NT])

theorem not_notNT_expert (r i : Nat) : ¬ NotNT ⟨.global r, ⟨"num_tokens_per_expert"⟩, i⟩ := by
  rintro (h | h)
  · exact h r rfl
  · exact h (by simp [k23NT])

/-- Round 19. The code of a K23 start cursor (`genK23_start_eq`). -/
def k23StartTodo (N E C A T r tx : Nat) : List Statement :=
  ((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW]

/-- Round 19. The store names of the start code do not depend on the sizes, the rank or the
thread. -/
theorem k23StartTodo_storeNames (N E C A T r tx : Nat) :
    Statement.storeNamesL (k23StartTodo N E C A T r tx) =
      Statement.storeNamesL (k23StartTodo 0 0 0 0 0 0 0) := rfl

/-- CANDIDATE (round 19). **The start code stores to no `num_tokens_*` name** (by `decide`). -/
theorem k23StartTodo_noNT (N E C A T r tx : Nat) :
    `num_tokens_per_rank ∉ Statement.storeNamesL (k23StartTodo N E C A T r tx) ∧
      `num_tokens_per_expert ∉ Statement.storeNamesL (k23StartTodo N E C A T r tx) := by
  rw [k23StartTodo_storeNames]
  decide +kernel

/-- Round 19. The buffers of a K23 start frame bound to names the start code stores to are not
`num_tokens_*` buffers: the exchange cells are local, the scalars bind no region, and the only
tensors in `num_tokens_*` regions are bound to the two `num_tokens_*` names. -/
theorem genK23_start_storeHome {N E C A T r bx tx : Nat} {σ₀ : DistState} {fr : Expr.Frame}
    (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) :
    StoreHome (Statement.storeNamesL (k23StartTodo N E C A T r tx)) NotNT (wFrame r bx tx fr).names := by
  intro n reg hm hn
  obtain ⟨h1, h2⟩ := k23StartTodo_noNT N E C A T r tx
  rcases List.mem_append.1 hm with hm | hm
  · simp only [wxs, WarpShuffle.bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
      List.not_mem_nil, or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> exact .inl (by simp)
  · unfold ScaleArgs.toExecFrame at h
    split at h
    · cases h
    split at h
    · cases h
    cases h
    rcases List.mem_append.1 hm with hm | hm
    · have := (List.of_mem_zip hm).2
      simp at this
    · simp only [genArgs, tensors, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
        List.not_mem_nil, or_false] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩
      · exact absurd hn h1
      · exact absurd hn h2
      all_goals exact .inr (by simp [view, k23NT])

/-- CANDIDATE (round 19). **A segment whose stored buffers avoid the `num_tokens_*` regions
writes no `num_tokens_*` cell**, in every state: `Unroll.program_segment_writes_thread`
(#2985 P17, no premise), at any cursor of any thread whose remaining code stores only to names in
`L`, bound to buffers outside those regions. -/
theorem genK23_segment_notNT (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} (p : Cursor)
    (hN : Statement.storeNamesL p.todo ⊆ L) (hs : StoreHome L NotNT p.names) (σ : DistState) :
    ∀ q ∈ ((Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).segment (.ok p)).writes σ, NotNT q := by
  intro q hq
  rcases Unroll.program_segment_writes_thread (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).worker.mode (genArgs N E C T r bx tx).worker.support
      (genArgs N E C T r bx tx).worker.rounding plan _ p σ q hq with ⟨n, hn, reg, hm, h1, h2⟩ | h
  · exact notNT_baseClosed _ _ h1 h2 (hs n reg hm (hN hn))
  · exact .inl h

/-- CANDIDATE (round 19). **The start segment of every thread writes no `num_tokens_*` cell.** For
every thread of every CTA `bx ≤ N` on every rank `r < N`, including the CTAs `bx ≥ 1`, which are
not walked, in every state. The start code's store names are computed by `decide`
(`k23StartTodo_noNT`). -/
theorem genK23_start_segment_notNT (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p))
    (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      NotNT q := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact genK23_segment_notNT plan N E C T r bx tx _ (fun _ h => h) (genK23_start_storeHome hf) σ

/-- CANDIDATE (round 19). **A `T.st` cut writes no `num_tokens_*` cell** when the buffers its
operands name are not in a `num_tokens_*` region: `resolveSt_writes` (#2985 P17). For K23 the
operands of `DD:66` and `DD:68` name `per_rank_buffer` and `per_expert_buffer`. -/
theorem genK23_st_notNT {q : Cursor} {a : Agent} {args : List Argument}
    {n : Dist.Next (Except String Cursor)} (h : q.resolveSt a args = .ok n)
    (hs : StoreHome (argHeadNames args) (fun p => p.region ∉ k23NT) q.names) :
    ∃ x, n = .emitGroup x [] (fun _ => .ok q) ∧ ∀ p ∈ x.event.writeCells, NotNT p := by
  obtain ⟨x, rfl, hx⟩ := resolveSt_writes h
  refine ⟨x, rfl, fun p hp => ?_⟩
  obtain ⟨m, hm, r, hr, he⟩ := hx p hp
  exact .inr (he ▸ hs m r hr hm)

/-- Round 19. **The cursor invariant** that gives the segment obligation: the remaining code
stores only to names in `L`, and the names bind those to buffers outside the `num_tokens_*`
regions. -/
def K23NTInv (L : List Name) (p : Cursor) : Prop :=
  Statement.storeNamesL p.todo ⊆ L ∧ StoreHome L NotNT p.names

/-- Round 19. The store names of the K23 start code. -/
def k23StartNames : List Name := Statement.storeNamesL (k23StartTodo 0 0 0 0 0 0 0)

/-- CANDIDATE (round 19). **The invariant holds at every start cursor** of every thread of every
CTA. -/
theorem genK23_start_inv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    K23NTInv k23StartNames p := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  have e := k23StartTodo_storeNames N E C A T r tx
  refine ⟨fun x h => ?_, ?_⟩
  · change x ∈ Statement.storeNamesL (k23StartTodo N E C A T r tx) at h
    rw [e] at h; exact h
  · have h2 := genK23_start_storeHome (A := A) hf
    rw [e] at h2; exact h2

/-- Round 19. **The segment obligation**: no reachable segment writes a `num_tokens_*` cell. -/
def K23SegNT (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a pc, PCReach l a (.ready pc) → ∀ m, ∀ q ∈ ((l.program a).segment pc).writes m, NotNT q

/-- Round 19. **The group obligation**: no member of a reachable group writes a `num_tokens_*`
cell or initiates a transfer. -/
def K23GrpNT (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a h t k, PCReach l a (.waiting h t k) → ∀ x ∈ h :: t,
    (∀ q ∈ x.event.writeCells, NotNT q) ∧ ∀ tr, x.event ≠ .initiate tr

/-- CANDIDATE (round 19). **The segment obligation from the cursor invariant**: if every
reachable ready cursor of every thread satisfies `K23NTInv L`, no reachable segment writes a
`num_tokens_*` cell (an error cursor writes nothing). The invariant holds at the start
(`genK23_start_inv`); its preservation through `next` is not proved here. -/
theorem genK23_segNT_of_inv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {L : List Name}
    (hinv : ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23NTInv L p) :
    K23SegNT (genK23Launch plan env σ₀ N E C A T) := by
  intro a pc h m q hq
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  rw [genK23_program plan env σ₀ hr hbx htx] at hq
  cases pc with
  | error e => simp [Unroll.program] at hq
  | ok p =>
    have hi := hinv _ p h
    exact genK23_segment_notNT plan N E C T r bx tx p hi.1 hi.2 m q hq

/-- Round 19. A fired member that is not an `initiate` keeps the pending transfers. -/
theorem k23_fire_pending {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pending : List Outstanding} {v : Option VeriTile.Triton.MemCell} (hf : Fire l s x mem pending v)
    (h : ∀ tr, x.event ≠ .initiate tr) : pending = s.pending := by
  cases hf <;> first | rfl | exact absurd rfl (h _)

/-- Round 19. A group with no `initiate` member keeps the pending transfers. -/
theorem k23_fireGroup_pending {P : Type} {l : Launch P} {a : Agent} {s : Machine} {es : List Emission}
    {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} (hf : FireGroup l a s es final vs)
    (h : ∀ x ∈ es, ∀ tr, x.event ≠ .initiate tr) : final.pending = s.pending := by
  induction hf with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    exact (ih fun y hy => h y (by simp [hy])).trans (k23_fire_pending fire (h _ (by simp)))

/-- CANDIDATE (round 19). **No transfer is ever pending**, under the group obligation: in every
run, the pending list is empty, so no delivery step is enabled. -/
theorem genK23_pending_nil (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    f.pending = [] := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → RunReach (genK23Launch plan env σ₀ N E C A T) s →
      s.pending = [] → f.pending = [] := by
    intro s ys f run
    induction run with
    | nil => exact fun _ h => h
    | cons st _ ih =>
      intro hR h0
      refine ih (runReach_step hR st) ?_
      cases st with
      | segment => exact h0
      | fire atPC _ events =>
        exact (k23_fireGroup_pending events fun x hx => (hgrp _ _ _ _ (hR.1 _ _ atPC) x hx).2).trans h0
      | deliver outstanding => rw [h0] at outstanding; simp at outstanding
  exact H run (runReach_initial _ σ) rfl

/-- Round 19. One step keeps the `num_tokens_*` cells, under the two obligations. -/
theorem genK23_step_nt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t) {q : Addr} (hq : ¬ NotNT q) :
    t.mem.cell q = s.mem.cell q := by
  have hR := run_reach r0
  cases st with
  | segment atPC code owner access success =>
    subst code
    exact (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q
      (fun hw => hq (hseg _ _ (hR.1 _ _ atPC) _ q hw))
  | fire atPC _ events =>
    exact events.cell_frame (fun x hx hw => hq ((hgrp _ _ _ _ (hR.1 _ _ atPC) x hx).1 q hw))
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ hgrp r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 19). **The `num_tokens_*` frame.** In every run, every global
`num_tokens_*` cell keeps its initial value, under the segment obligation `K23SegNT` and the group
obligation `K23GrpNT`. The segment obligation holds at every start cursor
(`genK23_start_segment_notNT`); beyond the start it follows from the cursor invariant
(`genK23_segNT_of_inv`), whose preservation is not proved here. -/
theorem genK23_nt_frame (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {q : Addr} (hq : ¬ NotNT q) : f.mem.cell q = σ.cell q := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      s.mem.cell q = σ.cell q → f.mem.cell q = σ.cell q := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st)
        ((genK23_step_nt plan env σ₀ hseg hgrp r0 st hq).trans h0)
  exact H run [] (.nil _) rfl

/-- Round 19. **The input premise of parts 1 and 2 of `K23SegPre`** (CANDIDATE, named): the
`DD:66` cell holds an integer and each `DD:68` cell an integer whose int32 truncation is not
`-2^31`, in the initial memory. It is a premise on the input, not on the runs. -/
def K23NTIn (N E r tx : Nat) (σ : DistState) : Prop :=
  (tx < N → ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
  (∀ v < E / N, tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
       -2^31 < (Int32.ofInt z).toInt)

/-- CANDIDATE (round 19). **`hSeg` reduced to its part 3 and the frame.** Under the two frame
obligations of `genK23_nt_frame`, the input premise `K23NTIn` and part 3 (`K23SumsInt` where the
thread is ready to run the segment before its `DD:87` arrival), `hSeg` of `genK23_cta0_rosters5Y`
holds. Possibly vacuous (part 3): part 3 is still a premise on the runs of the launch; it reads
the `per_rank_buffer` and `per_expert_buffer` columns other ranks store to, which a frame cannot
give (step 4 of round 18). -/
theorem genK23_hSeg_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState}
    (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (h87 : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 N E r tx → K23SegPre N E A r tx y c.mem := by
  intro r tx hr htx sched c run pc hpc y hy
  have fr := fun q hq => genK23_nt_frame plan env σ₀ hseg hgrp run (q := q) hq
  refine ⟨fun _ hlt => ?_, fun v hv _ hlt => ?_, fun e => h87 r tx hr htx sched c run pc hpc (by subst e; exact hy)⟩
  · rw [fr _ (not_notNT_rank r tx)]; exact (hin r tx hr htx).1 hlt
  · rw [fr _ (not_notNT_expert r _)]; exact (hin r tx hr htx).2 v hv hlt

/-- CANDIDATE (round 19). **The CTA 0 rosters under the frame**: `genK23_cta0_rosters5Y` with
`hSeg` given by `genK23_hSeg_of`. Possibly vacuous (part 3, `hseg` beyond the start segment, `hgrp`): these stay premises on the runs or the reachable states of the launch. Not covered: the
CTAs `bx ≥ 1` (`K23BxRestRoster`, held for #2887). -/
theorem genK23_cta0_rosters5_nt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (h87 : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5Y plan env σ₀ hS hP hNE hro (genK23_hSeg_of plan env σ₀ hseg hgrp hin h87) run

#axiomsClean notNT_baseClosed
#axiomsClean notNT_local
#axiomsClean not_notNT_rank
#axiomsClean not_notNT_expert
#axiomsClean k23StartTodo_storeNames
#axiomsClean k23StartTodo_noNT
#axiomsClean genK23_start_storeHome
#axiomsClean genK23_segment_notNT
#axiomsClean genK23_start_segment_notNT
#axiomsClean genK23_st_notNT
#axiomsClean genK23_start_inv
#axiomsClean genK23_segNT_of_inv
#axiomsClean k23_fire_pending
#axiomsClean k23_fireGroup_pending
#axiomsClean genK23_pending_nil
#axiomsClean genK23_step_nt
#axiomsClean genK23_nt_frame
#axiomsClean genK23_hSeg_of
#axiomsClean genK23_cta0_rosters5_nt
#print axioms k23StartTodo_noNT
#print axioms genK23_start_segment_notNT
#print axioms genK23_st_notNT
#print axioms genK23_start_inv
#print axioms genK23_segNT_of_inv
#print axioms genK23_pending_nil
#print axioms genK23_nt_frame
#print axioms genK23_hSeg_of
#print axioms genK23_cta0_rosters5_nt

/-! ## Round 20: part 3 of `hSeg` (`K23SumsInt` before the `DD:87` arrival)

Part 3 of `K23SegPre` reads the column `tx` of `per_rank_buffer` and of `per_expert_buffer` of
rank `r` (`K23Col`). Other ranks store to these columns: `DD:66` of rank `j`, thread `r`, stores
row `j` of column `r` of `per_rank_buffer` on rank `r`, and `DD:68` of rank `j`, thread `r`,
iteration `tx` stores row `j` of column `tx` of `per_expert_buffer` on rank `r`. The thread's own
`DD:75` rewrites its `per_rank_buffer` column in place, in the segment before its `DD:87` arrival.

Here the column is framed by its writers. Under a segment obligation (`K23SegCol`: only the
thread's own segment before the `DD:87` arrival writes a column cell) and a group obligation
(`K23GrpColR`: in every run, a group member that writes a column cell `q` is a store of `sv q`), every column
cell holds its initial value or `sv q` until the thread's own `DD:87` segment runs
(`genK23_col_frame`). So part 3 follows from a premise on the input, `K23MixIn`: `K23SumsInt`
holds at every mix of initial and stored column values. The rendezvous order is not used; with it,
the mix would narrow to the stored values of the rows written before `DD:70`.

**Premise finding (not a kernel finding).** `SyncCut.half c n k` is the same event for every
even `k` (`k23Arr_even`), so the `DD:87` arrival entry is also the patched `74` arrival and the
`DD:107` arrival entry. Part 3 of `K23SegPre` is therefore also read at the `DD:107` point
(`k23Arr_at107`), after the thread's own `DD:75` rewrite. That piece (`h107`) is not discharged
here, and by hand reading (not machine-checked) it fails on the input `(2^30, 0)` at `N = 2`,
which corrects the round 17 hand reading that `hSeg` admits that input. -/

/-- The `DD:87` arrival event of a CTA 0 thread of rank `r`. -/
abbrev k23Arr (r : Nat) : Event := SyncCut.half ⟨r, [0]⟩ 128 2

/-- CANDIDATE (round 20). The patched `74` arrival (`k = 0`) and the `DD:107` arrival (`k = 4`)
are the same event as the `DD:87` arrival. -/
theorem k23Arr_even (r : Nat) :
    SyncCut.half ⟨r, [0]⟩ 128 0 = k23Arr r ∧ SyncCut.half ⟨r, [0]⟩ 128 4 = k23Arr r := by
  simp [k23Arr, SyncCut.half]

/-- CANDIDATE (round 20). **Part 3 is also read at the `DD:107` point**: a prefix of `k23Own5`
longer than `k23Own3`, followed by the `DD:87` arrival entry, is again a prefix of `k23Own5`. -/
theorem k23Arr_at107 (N E r tx : Nat) :
    ∃ X : Trace, (k23Own3 N E r tx).length < X.length ∧
      X ++ [(genAgent r 0 tx, k23Arr r)] <+: k23Own5 N E r tx := by
  refine ⟨k23Own4 N E r tx ++ ((if tx < N then [(genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx)] else []) ++
      [(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 4), (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 5)] ++
      (if tx < N then [(genAgent r 0 tx, ld72Ev r tx)] else [])), ?_,
    [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 5)], ?_⟩
  · rw [k23Own4]; simp only [List.length_append, k23Seg87, List.length_cons, List.length_nil]; omega
  · rw [← (k23Arr_even r).2]; simp [k23Own5, k23Seg99]

/-- Round 20. **The column cells part 3 reads**: column `tx` of `per_rank_buffer` (for `tx < N`)
and of `per_expert_buffer` (for `tx < E / N`) on rank `r`, rows `j < N`. -/
def K23Col (N E r tx : Nat) (p : Addr) : Prop :=
  (tx < N ∧ ∃ j < N, p = prbAddr N r tx j) ∨ (tx < E / N ∧ ∃ j < N, p = pebAddr N E r tx j)

/-- Round 20. The regions of the column cells. -/
def k23ColRegions : List VeriTile.Triton.RegionName := [⟨"per_rank_buffer"⟩, ⟨"per_expert_buffer"⟩]

theorem k23Col_region {N E r tx : Nat} {p : Addr} (h : K23Col N E r tx p) : p.region ∈ k23ColRegions := by
  rcases h with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> simp [k23ColRegions, prbAddr, pebAddr]

/-- CANDIDATE (round 20). **A `T.st` cut whose operand buffers avoid `per_rank_buffer` and
`per_expert_buffer` writes no column cell** of any thread (`resolveSt_writes`). -/
theorem genK23_st_notCol {q : Cursor} {a : Agent} {args : List Argument}
    {n : Dist.Next (Except String Cursor)} (h : q.resolveSt a args = .ok n)
    (hs : StoreHome (argHeadNames args) (fun p => p.region ∉ k23ColRegions) q.names) :
    ∃ x, n = .emitGroup x [] (fun _ => .ok q) ∧ ∀ p ∈ x.event.writeCells, ∀ N E r tx, ¬ K23Col N E r tx p := by
  obtain ⟨x, rfl, hx⟩ := resolveSt_writes h
  refine ⟨x, rfl, fun p hp N E r tx hc => ?_⟩
  obtain ⟨m, hm, r', hr, he⟩ := hx p hp
  exact absurd (k23Col_region hc) (he ▸ hs m r' hr hm)

/-- Round 20. **The segment obligation of the columns** (named, on the runs): a segment that
writes a column cell of `(r, tx)` is the thread's own segment before its `DD:87` arrival: the
thread has `|k23Own3|` own entries, and the event after the segment is the arrival. -/
def K23SegCol (N E r tx : Nat) (l : Dist.Launch (Except String Cursor)) (σ : DistState) : Prop :=
  ∀ sched c, Run l (l.initial σ) sched c → ∀ a pc, c.pc a = some (.ready pc) →
    ∀ q ∈ ((l.program a).segment pc).writes c.mem, K23Col N E r tx q →
      a = genAgent r 0 tx ∧ (ownOf a c.trace).length = (k23Own3 N E r tx).length ∧
        ∃ e t k, (l.program a).next pc c.mem = .emitGroup e t k ∧ e.event = k23Arr r

/-- Round 20. **The group obligation of the columns** (named): a member of a reachable group that
writes a column cell `q` of `(r, tx)` is a store of the value `sv q`. -/
def K23GrpCol (N E r tx : Nat) (sv : Addr → VeriTile.Triton.MemCell) (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ a h t k, PCReach l a (.waiting h t k) → ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, K23Col N E r tx q →
    (∃ m, x.event = .access .store q m) ∧ x.data = .store (sv q)

/-- Round 23. **The group obligation of the columns, on the runs** (named): in every run from `σ`,
a member of a group that a thread waits to fire and that writes a column cell `q` of `(r, tx)` is
a store of the value `sv q`. `K23GrpCol` reads the same condition at every `PCReach` state, where
each segment may have run under any memory; `genK23_grpCol_refuted` shows that this cannot hold
once the `DD:65` cursor of a thread with `tx < N` is reachable, so the column frame now takes this
run form. -/
def K23GrpColR (N E r tx : Nat) (sv : Addr → VeriTile.Triton.MemCell) (l : Dist.Launch (Except String Cursor))
    (σ : DistState) : Prop :=
  ∀ sched c, Run l (l.initial σ) sched c → ∀ a h t k, c.pc a = some (.waiting h t k) →
    ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, K23Col N E r tx q →
      (∃ m, x.event = .access .store q m) ∧ x.data = .store (sv q)

/-- Round 23. The run form is implied by the `PCReach` form (`run_reach`). -/
theorem k23GrpColR_of {N E r tx : Nat} {sv : Addr → VeriTile.Triton.MemCell}
    {l : Dist.Launch (Except String Cursor)} (h : K23GrpCol N E r tx sv l) (σ : DistState) :
    K23GrpColR N E r tx sv l σ :=
  fun _ _ run a h' t k hpc => h a h' t k ((run_reach run).1 a _ hpc)

/-- CANDIDATE (round 23). **`K23GrpCol` fails at every launch whose `DD:65` cursor is reachable**
(a statement finding on a round-20 premise, not a kernel finding). `PCReach` lets the segment
before the `DD:66` cut run under any memory, and the cut stores the int32 truncation of the
`num_tokens_per_rank[tx]` cell it read (`genK23_dd66_next`). So the stores `0` and `1` into
`per_rank_buffer[r, tx]` of peer `tx`, a column cell of `(tx, tx)`, are both reachable groups,
and no single `sv` matches both. -/
theorem genK23_grpCol_refuted (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) {σ σ' : DistState}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (.ready (.ok (q65 (factFrame N E C A T r tx σ none) σ'))))
    (sv : Addr → VeriTile.Triton.MemCell) :
    ¬ K23GrpCol N E tx tx sv (genK23Launch plan env σ₀ N E C A T) := by
  intro h
  have key : ∀ z : Int, VeriTile.Triton.MemCell.of .int (Int32.ofInt z).toInt = sv (prbAddr N tx tx r) := by
    intro z
    have hz : (({zeroMem with cell := fun _ => VeriTile.Triton.MemCell.of .int z} : DistState).cell
        ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z := by simp
    have hn := genK23_dd66_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' _ hz
    have hw := PCReach.next (c := .waiting _ [] _) hreach (by rw [hn]; rfl)
    have hc := h _ _ _ _ hw _ (List.mem_cons_self ..) (prbAddr N tx tx r)
      (by simp [Event.writeCells, prbAddr]) (.inl ⟨hlt, r, hr, rfl⟩)
    simpa using hc.2
  have e := congrArg (fun c => c.readAs .int) ((key 0).trans (key 1).symm)
  simp at e

/-- Round 20. **The input premise of part 3** (CANDIDATE, named): `K23SumsInt` holds at every
memory whose column cells each hold the initial value or the stored value `sv q`. It is a premise
on the input `σ` and on `sv`, not on the runs. -/
def K23MixIn (N E A r tx : Nat) (sv : Addr → VeriTile.Triton.MemCell) (σ : DistState) : Prop :=
  ∀ σ' : DistState, (∀ q, K23Col N E r tx q → σ'.cell q = σ.cell q ∨ σ'.cell q = sv q) →
    K23SumsInt N E A r tx σ'

/-- Round 20. **Before the thread's own `DD:87` segment has run**: fewer own entries than
`k23Own3`, or exactly as many and not waiting at the `DD:87` arrival. -/
def K23Pre87 {P : Type} (N E r tx : Nat) (tr : Trace) (pc : Option (VeriTile.Dist.Cursor P)) : Prop :=
  (ownOf (genAgent r 0 tx) tr).length < (k23Own3 N E r tx).length ∨
  ((ownOf (genAgent r 0 tx) tr).length = (k23Own3 N E r tx).length ∧
    ∀ h t k, pc = some (.waiting h t k) → h.event ≠ k23Arr r)

/-- CANDIDATE (round 20). A group whose members store `sv q` whenever they write `q` leaves `q`
unchanged or holding `sv q`. -/
theorem k23_fireGroup_col {P : Type} {l : Launch P} {a : Agent} {s : Machine} {es : List Emission}
    {final : Machine} {vs : List (Option VeriTile.Triton.MemCell)} (hf : FireGroup l a s es final vs)
    {sv : Addr → VeriTile.Triton.MemCell} {q : Addr}
    (h : ∀ x ∈ es, q ∈ x.event.writeCells → (∃ m, x.event = .access .store q m) ∧ x.data = .store (sv q)) :
    final.mem.cell q = s.mem.cell q ∨ final.mem.cell q = sv q := by
  induction hf with
  | nil => exact .inl rfl
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    have hx : mem.cell q = s.mem.cell q ∨ mem.cell q = sv q := by
      by_cases hw : q ∈ x.event.writeCells
      · obtain ⟨⟨m, he⟩, hd⟩ := h x (by simp) hw
        cases fire with
        | store a' p m' v =>
          simp at he hd
          obtain ⟨rfl, -⟩ := he
          subst hd
          exact .inr (l.cells.read_same _ _ _)
        | _ => simp at he
      · exact .inl (fire.cell_frame hw)
    rcases ih (fun y hy => h y (by simp [hy])) with e | e
    · rcases hx with e' | e'
      · exact .inl (e.trans e')
      · exact .inr (e.trans e')
    · exact .inr e

/-- CANDIDATE (round 20). **One step of the column frame.** If the thread has not run its own
`DD:87` segment after the step, it had not before it, and the step leaves each column cell
unchanged or holding its stored value. -/
theorem genK23_col_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    {xs : Schedule} {s t : Config (Except String Cursor)} {c : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s c t)
    (ht : K23Pre87 N E r tx t.trace (t.pc (genAgent r 0 tx))) {q : Addr} (hq : K23Col N E r tx q) :
    K23Pre87 N E r tx s.trace (s.pc (genAgent r 0 tx)) ∧ (t.mem.cell q = s.mem.cell q ∨ t.mem.cell q = sv q) := by
  have hR := run_reach r0
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    change K23Pre87 N E r tx (Machine.trace ⟨mem, _, s.pending⟩) _ at ht
    rw [htr _ _ rfl] at ht
    refine ⟨?_, ?_⟩
    · rcases ht with h1 | ⟨h1, h2⟩
      · exact .inl h1
      · refine .inr ⟨h1, fun h t' k e => ?_⟩
        by_cases ea : a = genAgent r 0 tx
        · subst ea; rw [atPC] at e; cases e
        · refine h2 h t' k ?_
          simp only [Function.update_of_ne (Ne.symm ea)]; exact e
    · by_cases hw : q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
      · obtain ⟨ea, hl, e, t', k, hn, he⟩ := hsc xs s r0 a pc atPC q hw hq
        subst ea
        exfalso
        rcases ht with h1 | ⟨-, h2⟩
        · rw [hl] at h1; exact lt_irrefl _ h1
        · exact h2 e t' k (by simp [Function.update_self, hn, Next.cursor]) he
      · exact .inl ((genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q hw)
  | @fire b h tl k final values atPC owned events =>
    obtain ⟨hh, -⟩ := FireGroup.k23Shape events
    obtain ⟨pc0, hs⟩ := pcReach_started (hR.1 _ _ atPC)
    obtain ⟨cc, g, t'', rfl⟩ := genK23_threads plan env σ₀ N E C A T _ (by rw [hs]; rfl)
    have hact : ∀ x ∈ h :: tl, x.actor = .thread cc g t'' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    change K23Pre87 N E r tx (Machine.trace final) _ at ht
    rw [htr] at ht
    unfold K23Pre87 at ht
    rw [ownOf_append] at ht
    refine ⟨?_, k23_fireGroup_col events fun x hx hw => hgc xs s r0 _ _ _ _ atPC x hx q hw hq⟩
    by_cases ea : Agent.thread cc g t'' = genAgent r 0 tx
    · apply Or.inl
      have hnew : 1 ≤ (ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event))).length := by
        simp [ownOf, hact h (by simp), ea]
      rcases ht with h1 | ⟨h1, -⟩ <;> simp only [List.length_append] at h1 <;> omega
    · have hnew : ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event)) = [] := by
        simp only [ownOf, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, ea]
      rw [hnew, List.append_nil] at ht
      rcases ht with h1 | ⟨h1, h2⟩
      · exact .inl h1
      · refine .inr ⟨h1, fun h' t' k' e => h2 h' t' k' ?_⟩
        simp only [Function.update_of_ne (Ne.symm ea)]; exact e
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ hgrp r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 20). **The column frame.** In every run, under the two column obligations
and the group obligation `K23GrpNT`, every column cell of `(r, tx)` holds its initial value or its
stored value `sv q` at every configuration before the thread's own `DD:87` segment has run. -/
theorem genK23_col_frame (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hf : K23Pre87 N E r tx f.trace (f.pc (genAgent r 0 tx))) {q : Addr} (hq : K23Col N E r tx q) :
    f.mem.cell q = σ.cell q ∨ f.mem.cell q = sv q := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23Pre87 N E r tx f.trace (f.pc (genAgent r 0 tx)) →
      K23Pre87 N E r tx s.trace (s.pc (genAgent r 0 tx)) ∧
        ((s.mem.cell q = σ.cell q ∨ s.mem.cell q = sv q) → (f.mem.cell q = σ.cell q ∨ f.mem.cell q = sv q)) := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => ⟨h, id⟩
    | cons st _ ih =>
      intro xs r0 hf
      obtain ⟨ht, hi⟩ := ih (xs ++ [_]) (k23Run_snoc r0 st) hf
      obtain ⟨hs, hc⟩ := genK23_col_step plan env σ₀ hgrp hsc hgc r0 st ht hq
      refine ⟨hs, fun h0 => hi ?_⟩
      rcases hc with e | e
      · rw [e]; exact h0
      · exact .inr e
  exact (H run [] (.nil _) hf).2 (.inl rfl)

/-- CANDIDATE (round 20). **Part 3 at the patched `74` and `DD:87` points.** Wherever a CTA 0
thread is ready with at most `|k23Own3|` own entries, `K23SumsInt` holds, under the column
obligations, `K23GrpNT` and the input premise `K23MixIn`. -/
theorem genK23_sums_pre87 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hmix : K23MixIn N E A r tx sv σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {pc : Except String Cursor} (hpc : c.pc (genAgent r 0 tx) = some (.ready pc))
    (hlen : (ownOf (genAgent r 0 tx) c.trace).length ≤ (k23Own3 N E r tx).length) :
    K23SumsInt N E A r tx c.mem := by
  refine hmix c.mem fun q hq => genK23_col_frame plan env σ₀ hgrp hsc hgc run ?_ hq
  rcases Nat.lt_or_eq_of_le hlen with h | h
  · exact .inl h
  · exact .inr ⟨h, fun h' t k e => by rw [hpc] at e; cases e⟩

/-- CANDIDATE (round 20). **Part 3 of `hSeg` reduced to its `DD:107` piece.** The premise `h87`
of `genK23_hSeg_of` follows from the column obligations, `K23GrpNT`, the input premise `K23MixIn`
and `h107`: part 3 where the thread is ready with more than `|k23Own3|` own entries (the `DD:107`
point, `k23Arr_at107`). Possibly vacuous (h107): it is read after the thread's own `DD:75`
rewrite. -/
theorem genK23_h87_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    (h107 : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem := by
  intro r tx hr htx sched c run pc hpc hy
  by_cases h : (ownOf (genAgent r 0 tx) c.trace).length ≤ (k23Own3 N E r tx).length
  · exact genK23_sums_pre87 plan env σ₀ hgrp (hsc r tx hr htx) (hgc r tx hr htx) (hmix r tx hr htx) run hpc h
  · exact h107 r tx hr htx sched c run pc hpc (by omega) hy

/-- CANDIDATE (round 20). **Step 4 of round 18: the CTA 0 rosters from premises on the input and
named reachability obligations.** `genK23_cta0_rosters5_nt` with: the segment obligation in the
shape the P17 follow-up is expected to give (`hinv`: `K23NTInv` at every reachable ready cursor,
through `genK23_segNT_of_inv`); the group obligations `K23GrpNT` and `K23GrpColR`; the column
segment obligation `K23SegCol`; the input premises `K23NTIn` and `K23MixIn`; and the `DD:107`
piece `h107`. Possibly vacuous (hinv, hgrp, hsc, hgc: not shown at any instance; h107: read after
the own rewrite). Not covered: the CTAs `bx ≥ 1` (held for #2887). -/
theorem genK23_cta0_rosters5Y_init (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} {Ln : List Name}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hinv : ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23NTInv Ln p)
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    (h107 : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 N E r tx →
      K23SumsInt N E A r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5_nt plan env σ₀ hS hP hNE hro (genK23_segNT_of_inv plan env σ₀ hinv) hgrp hin
    (genK23_h87_of plan env σ₀ hgrp hsc hgc hmix h107) run

/-! ### Round 20: the input premises at the `N = 2` instance -/

/-- The int32 `0` cell. -/
def k23Zero : VeriTile.Triton.MemCell := VeriTile.Triton.MemCell.of .int (0 : Int)

/-- CANDIDATE (round 20). **Both input premises hold at the `N = 2` instance**: at the all-zero
memory, `K23NTIn` holds, and `K23MixIn` holds with the stored value `0`, for every thread. -/
theorem k23N2_inputs (r tx : Nat) :
    K23NTIn 2 2 r tx zeroMem ∧ K23MixIn 2 2 1 r tx (fun _ => k23Zero) zeroMem := by
  have h0 : nw 0 = 0 := rfl
  have hc : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  refine ⟨⟨fun _ => ⟨0, hc _⟩, fun v _ _ => ⟨0, hc _, by decide⟩⟩, fun σ' h => ?_⟩
  have hc' : ∀ q, K23Col 2 2 r tx q → (σ'.cell q).readAs .int = some (0 : Int) := fun q hq => by
    rcases h q hq with e | e <;> rw [e] <;> exact hc q
  refine ⟨fun hlt => ⟨fun _ => 0, fun j hj => hc' _ (.inl ⟨hlt, j, hj, rfl⟩), fun k hk => ?_⟩,
    fun hlt => ⟨fun _ => 0, fun j hj => hc' _ (.inr ⟨hlt, j, hj, rfl⟩), fun k hk => ?_, by norm_num,
      by simp [psum, h0], by simp [psum, h0, In32]⟩⟩
  all_goals interval_cases k <;> simp [psum, h0, In32]

/-- CANDIDATE (round 20). **`genK23_cta0_rosters5Y_init` at `N = 2`**: the input premises are
discharged (`k23N2_inputs`). What remains are the reachability obligations `hinv`, `hgrp`, `hsc`
and `hgc`, and the `DD:107` piece `h107`; none is shown at this instance. Possibly vacuous (hinv,
hgrp, hsc, hgc, h107). -/
theorem genK23_cta0_rosters5Y_init_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {Ln : List Name}
    (hinv : ∀ a p, PCReach (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) a (.ready (.ok p)) → K23NTInv Ln p)
    (hgrp : K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (h107 : ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 2 2 r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 2 2 r tx →
      K23SumsInt 2 2 1 r tx c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5Y_init k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hinv hgrp hsc hgc (fun r tx _ _ => (k23N2_inputs r tx).1)
    (fun r tx _ _ => (k23N2_inputs r tx).2) h107 run

#axiomsClean k23Arr_even
#axiomsClean k23Arr_at107
#axiomsClean k23Col_region
#axiomsClean genK23_st_notCol
#axiomsClean k23_fireGroup_col
#axiomsClean genK23_col_step
#axiomsClean genK23_col_frame
#axiomsClean genK23_sums_pre87
#axiomsClean genK23_h87_of
#axiomsClean genK23_cta0_rosters5Y_init
#axiomsClean k23N2_inputs
#axiomsClean genK23_cta0_rosters5Y_init_N2
#print axioms k23Arr_even
#print axioms k23Arr_at107
#print axioms k23Col_region
#print axioms genK23_st_notCol
#print axioms k23_fireGroup_col
#print axioms genK23_col_step
#print axioms genK23_col_frame
#print axioms genK23_sums_pre87
#print axioms genK23_h87_of
#print axioms genK23_cta0_rosters5Y_init
#print axioms k23N2_inputs
#print axioms genK23_cta0_rosters5Y_init_N2


/-! ## Round 21: the cursor invariant along every run (#2985 P17b)

`hinv` of `genK23_cta0_rosters5Y_init` (`K23NTInv` at every reachable ready cursor) holds along
every run from the start invariant (`genK23_start_inv`), through `Unroll.walk_rest`,
`Unroll.cutIn_todo`, `Unroll.walk_keeps_stores` and `Unroll.cutIn_names`, under one syntactic
obligation: the site a reachable walk stops at is a `namesCut` site (not `T.atom_add` and not
`T.put_warp`; `K23SiteNames`). The start code has no such statement at any depth
(`k23StartTodo_namesCut`, by `decide`); that every continuation keeps this is a code-shape fact
the P17b lemmas do not state (they track the store names only). -/

/-- Round 21. **The site obligation** (named, syntactic): at every reachable ready cursor of every
thread, the site at which the walk stops is a `namesCut` site. -/
def K23SiteNames (plan : Ops.FillPlan) (N E C T : Nat) (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx, r < N → bx < N + 1 → tx < 128 → ∀ (p : Cursor) σ fr,
    PCReach l (genAgent r bx tx) (.ready (.ok p)) →
    (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr →
    ∀ s ss, (Nested.resume p fr.2).rest = s :: ss → s.namesCut = Bool.true

/-- Round 21. The start code contains no `T.atom_add` and no `T.put_warp`, at any depth. -/
theorem k23StartTodo_namesCut (N E C A T r tx : Nat) :
    Macro.anyNestedList (fun s => !s.namesCut) (k23StartTodo N E C A T r tx) = Bool.false := by
  have e : Macro.anyNestedList (fun s => !s.namesCut) (k23StartTodo N E C A T r tx) =
      Macro.anyNestedList (fun s => !s.namesCut) (k23StartTodo 0 0 0 0 0 0 0) := rfl
  rw [e]
  decide +kernel

/-- CANDIDATE (round 21). **One program step keeps the cursor invariant**, at a cursor whose walk
stops at a `namesCut` site: every continuation stores only to names in `L` (`walk_rest`,
`cutIn_todo`), bound to buffers outside the `num_tokens_*` regions (`walk_keeps_stores`,
`cutIn_names`). -/
theorem genK23_next_inv (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} {p : Cursor}
    (σ : DistState) (hi : K23NTInv L p)
    (hsite : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr →
      ∀ s ss, (Nested.resume p fr.2).rest = s :: ss → s.namesCut = Bool.true) :
    Cursor.Conts (K23NTInv L) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    have hs : StoreHome L NotNT fr.1.names :=
      Unroll.walk_keeps_stores notNT_baseClosed notNT_local
        (threadLibraryAt_contractsStore notNT_baseClosed _ _ _ _ plan) _ p hi.1 hi.2 hr
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have ht := Unroll.cutIn_todo (Unroll.walk_rest _ p hi.1 (p.frame σ) fr.1 fr.2 hr) hc
      have hn := Unroll.cutIn_names (hsite fr hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs q hq => ⟨ht vs q hq, (hn vs q hq).storeHome hs⟩

/-- Round 21. The cursor invariant at a reachable program state: at a ready cursor, and at every
continuation of a waiting group. -/
def K23CurNT (L : List Name) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → K23NTInv L p
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → K23NTInv L p

/-- CANDIDATE (round 21). **The cursor invariant at every reachable program state** of every
thread of every CTA, under the site obligation. -/
theorem genK23_reach_inv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    (hsite : K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T))
    {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurNT k23StartNames c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_inv plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_inv plan N E C T r bx tx σ (ih p rfl)
        (fun fr hw => hsite r bx tx hr hbx htx p σ fr hpc hw)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- CANDIDATE (round 21). **`hinv` discharged under the site obligation**: `K23NTInv` with the
start code's store names holds at every reachable ready cursor. -/
theorem genK23_hinv_of_sites (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    (hsite : K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T)) :
    ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23NTInv k23StartNames p := by
  intro a p h
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  exact genK23_reach_inv plan env σ₀ hN hsite hr hbx htx h p rfl

/-- CANDIDATE (round 21). **The segment obligation `K23SegNT` under the site obligation.** -/
theorem genK23_segNT_of_sites (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit)
    (hsite : K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T)) :
    K23SegNT (genK23Launch plan env σ₀ N E C A T) :=
  genK23_segNT_of_inv plan env σ₀ (genK23_hinv_of_sites plan env σ₀ hN hsite)

/-! ## Round 21: the per-position walk premise (removes `h107`)

`UWalkYP` is `UWalkY` whose premise also sees the entry's position, as the length of the trace
after the entry. `K23SegPreN` reads part 3 (`K23SumsInt`) at the `DD:87` arrival only: there more
than `|k23Seg99| + 1` entries follow, and at the `DD:107` arrival (`k23Arr_at107`) fewer do. So the
`DD:107` piece `h107` of round 20 is not needed. The walk pieces are restated from round 17 with
the premise `K23SegPreN`; round 17's theorems are kept. -/

/-- Round 21. **The per-entry memory premise with the entry's position** (CANDIDATE, named). As
`K23SegPre`, but part 3 is read only where more than `|k23Seg99| + 1` entries follow the
arrival, so at the `DD:87` arrival and the patched `74` arrival, not at the `DD:107` arrival. -/
def K23SegPreN (N E A r tx n : Nat) (y : Agent × Event) (σ : DistState) : Prop :=
  (y = (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
  (∀ v < E / N, y = st68Tr N E r tx v → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
       -2^31 < (Int32.ofInt z).toInt) ∧
  (y = (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2) → (k23Seg99 N r tx).length + 1 < n →
     K23SumsInt N E A r tx σ)

/-- Round 21. `K23SegPreN` is weaker than `K23SegPre`, at every position. -/
theorem k23SegPreN_of_pre {N E A r tx n : Nat} {y : Agent × Event} {σ : DistState}
    (h : K23SegPre N E A r tx y σ) : K23SegPreN N E A r tx n y σ :=
  ⟨h.1, h.2.1, fun e _ => h.2.2 e⟩

/-- Round 21. The patched `72` and `105` acquire loads need no premise. -/
theorem k23SegPreN_ld72 (N E A r tx i n : Nat) (σ : DistState) :
    K23SegPreN N E A r tx n (genAgent r 0 tx, ld72Ev r i) σ :=
  ⟨fun h => by simp [ld72Ev] at h, fun _ _ h => by simp [ld72Ev, st68Tr] at h,
   fun h => by simp [ld72Ev, SyncCut.half] at h⟩

/-- Round 21. A nonempty extension is longer than `k23Seg99`. -/
theorem k23_len99 (N r tx : Nat) {z : Trace} (hz : z ≠ []) :
    (k23Seg99 N r tx).length < (k23Seg99 N r tx ++ z).length := by
  rw [List.length_append]
  have := List.length_pos_of_ne_nil hz
  omega

/-- Round 21 (positional copy of round 17). **A walk of one agent's own events with a premise per entry and position.** As
`UWalkY`, but the premise `G n y` also sees `n`, the number of entries after `y`. The
memory premise `G n y` of the head entry `y` is read only at the memory where the segment before `y`
runs; a stop finishes at every memory. -/
inductive UWalkYP {P : Type} (l : Launch P) (a : Agent) (G : Nat → Agent × Event → DistState → Prop) : P → Trace → Prop
  | nil (pc : P) : UWalkYP l a G pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G tr.length y σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G tr.length y σ → (l.program a).next pc σ = .emitGroup e [] k → UWalkYP l a G (k vs) tr) :
      UWalkYP l a G pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hf : ∀ σ, (l.program a).next pc σ = .finish) : UWalkYP l a G pc tr

/-- Round 21 (positional copy of round 17). A walk that needs no memory premise is a walk under any per-entry premise. -/
theorem UWalk.toYP {P : Type} {l : Launch P} {a : Agent} {G : Nat → Agent × Event → DistState → Prop}
    {pc : P} {tr : Trace} (w : UWalk l a (fun _ => True) pc tr) : UWalkYP l a G pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | cons hni h _ ih => exact .cons hni (fun σ _ => h σ trivial) (fun σ e k vs _ hn => ih σ e k vs trivial hn)
  | stop hf => exact .stop fun σ => hf σ trivial

/-- Round 21 (positional copy of round 17). The link invariant of `Run.k23_ownWalkYP`. -/
def LinkInvYP {P : Type} (l : Launch P) (a : Agent) (G : Nat → Agent × Event → DistState → Prop) (tr : Trace) (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalkYP l a G pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalkYP l a G (k vs) rest) ∨ c.pc a = none))

theorem LinkInvYP.step {P : Type} {l : Launch P} {a : Agent} {G : Nat → Agent × Event → DistState → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInvYP l a G tr s)
    (hG : ∀ pc, s.pc a = some (.ready pc) → ∀ y rest, ownOf a s.trace ++ y :: rest = tr → G rest.length y s.mem) (move : step l s ch u) :
    LinkInvYP l a G tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hGy := hG _ h1 y rest (by rw [e2, e1])
        cases w with
        | stop hf => exact .inr (.inr (by simp [hf s.mem, Next.cursor]))
        | cons hni hw tl =>
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hGy
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hGy hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

/-- CANDIDATE (round 21, positional copy of round 17). **`Run.k23_ownWalk` with the premise read per entry, where the segment
runs**: if every start of `a` walks `tr` with per-entry premises `G` (`UWalkYP`), and in every run,
whenever `a` is ready to run the segment before its next walked entry `y`, `G y` holds at that
memory, then the entries of `a` are a prefix of `tr` or extend it. -/
theorem Run.k23_ownWalkYP {P : Type} {l : Launch P} {a : Agent} {G : Nat → Agent × Event → DistState → Prop} {tr : Trace}
    {σ : DistState} (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalkYP l a G pc tr)
    (hG : ∀ sched c, Run l (l.initial σ) sched c → ∀ pc, c.pc a = some (.ready pc) →
      ∀ y rest, ownOf a c.trace ++ y :: rest = tr → G rest.length y c.mem)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    (ownOf a f.trace <+: tr ∨ tr <+: ownOf a f.trace) ∧ (l.start a = none → ownOf a f.trace = []) := by
  have go : ∀ {s u : Config P} {cs pre}, Run l (l.initial σ) pre s → Run l s cs u →
      LinkInvYP l a G tr s → LinkInvYP l a G tr u := by
    intro s u cs pre r0 r
    induction r generalizing pre with
    | nil => exact id
    | cons first _ ih =>
      exact fun inv => ih (k23Run_snoc r0 first) (inv.step hthr (hG _ _ r0) first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInvYP l a G tr (l.initial σ) := by
    refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
    · cases hs : l.start b <;> simp_all [Launch.initial]
    · cases tr with
      | nil => exact .inl (List.nil_prefix)
      | cons y rest =>
        cases hs : l.start a with
        | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inr (.inr (by simp [Launch.initial, hs]))⟩
        | some pc =>
          exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
              .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩
  have inv := go (.nil _) run inv0
  obtain ⟨-, hnone, main⟩ := inv
  refine ⟨?_, fun hn => (hnone hn).2.1⟩
  rcases main with hp | ⟨done, y, rest, e1, e2, -⟩
  · exact .inr hp
  · exact .inl (by rw [e2, e1]; exact List.prefix_append _ _)

/-- Round 21 (positional copy of round 17). `genK23_uwalk_itersG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_itersYP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := hG.2.1 v' hv' rfl hlt
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := hG.2.1 v' hv' rfl hlt
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersYP plan env σ₀ hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 21 (positional copy of round 17). `genK23_uwalk_lt_tlG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_lt_tlYP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (K23SegPreN N E A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := hG.1 rfl hlt
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := hG.1 rfl hlt
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ (n : Nat) (σ₁ : DistState), K23SegPreN N E A r tx n (st68Tr N E r tx 0) σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun _ σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := hG.2.1 0 hk0 rfl hlt
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 _ σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 _ σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersYP plan env σ₀ hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 21 (positional copy of round 17). `genK23_uwalk_geG` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk_geYP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

/-- Round 21 (positional copy of round 17). `genK23_uwalk87G` with the per-entry premise: `K23SumsInt` is read only at the
memory where the `DD:73`–`DD:86` segment runs, before its in-place prefix rewrite. -/
theorem genK23_uwalk87YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hN : N < 2^31)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hlen : (k23Seg99 N r tx).length < tl.length)
    (hk : UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) (.ok (q88 N E C T r tx p)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ (hσ : K23SegPreN N E A r tx ((genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 3) :: tl).length
      (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2) σ) => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hσ.2.2 rfl (by simp only [List.length_cons]; omega))
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

/-- Round 21 (positional copy of round 17). `genK23_uwalk71_lt5` with the per-entry premise `K23SegPre`. -/
theorem genK23_uwalk71_lt5YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z : Trace) (hz : z ≠ []) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ z))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87YP plan env σ₀ hr htx hN
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl (k23_len99 N r tx hz)
          (UWalk.toYP (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl z)))

/-- CANDIDATE (round 21, positional copy of round 17). **`genK23_uwalk5` with the per-entry premise `K23SegPre`**: the
`DD:66` cell is read only where the `DD:65`–`DD:66` segment runs, each `DD:68` cell only where its
iteration runs, and `K23SumsInt` only where the `DD:73`–`DD:86` segment runs. -/
theorem genK23_uwalk5YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z : Trace) (hz : z ≠ []) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23SegPreN N E A r tx) pc
      (k23Own5 N E r tx ++ z) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop fun σ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlYP plan env σ₀ hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5YP plan env σ₀ hr htx hlt hN hP σ σ' σ₂ σ₃ σ₄ x z hz)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geYP plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87YP plan env σ₀ hr htx hN
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl (k23_len99 N r tx hz)
          (UWalk.toYP (genK23_uwalk99 (G := fun _ => True) plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl z)))

/-- CANDIDATE (round 21, positional copy of round 17). **The run-to-trace link for CTA 0 with the premise where each segment
runs**: in every run, the entries of a CTA 0 thread are a prefix of `k23Own5`, if in every run,
whenever the thread is ready to run the segment before its next walked entry `y`, `K23SegPre y`
holds at that memory. -/
theorem genK23_cta0_link5YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hSeg : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y w, ownOf (genAgent r 0 tx) c.trace ++ y :: w = k23Own5 N E r tx → K23SegPreN N E A r tx (w.length + 1) y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own5 N E r tx := by
  have h := fun i => (Run.k23_ownWalkYP (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk5YP plan env σ₀ hS hP hr htx hNE pc hs [(genAgent r 0 tx, ld72Ev r i)] (by simp))
    (fun sched c hc pc hpc y rest hy => by
      rcases List.eq_nil_or_concat rest with rfl | ⟨w, x, rfl⟩
      · have hy' : y = (genAgent r 0 tx, ld72Ev r i) := by simpa using congrArg List.getLast? hy
        rw [hy']; exact k23SegPreN_ld72 N E A r tx i _ c.mem
      · have e : (ownOf (genAgent r 0 tx) c.trace ++ y :: w) ++ [x] =
            k23Own5 N E r tx ++ [(genAgent r 0 tx, ld72Ev r i)] := by simpa using hy
        rw [List.length_concat]
        exact hSeg sched c hc pc hpc y w (List.append_inj' e rfl).1) run).1
  exact prefix_of_ext (y₁ := (genAgent r 0 tx, ld72Ev r 0)) (y₂ := (genAgent r 0 tx, ld72Ev r 1))
    (by simp [ld72Ev]) (h 0) (h 1)

/-- CANDIDATE (round 21, positional copy of round 17). **The roster discipline of the CTA 0 entries of every run, with the memory
premise read where each segment runs**: as `genK23_cta0_rosters5`, with the run invariant `hG`
(`K23G4` at every reachable memory) weakened to `hSeg` (`K23SegPre` of the next walked entry at each
memory where the thread is ready to run the segment before it). `genK23_cta0_rosters5_of_YP` shows
that `hG` implies `hSeg`. Possibly vacuous (hSeg): `hSeg` is a premise on the runs of the launch,
not on the input, and no instance discharges it. Not covered: the CTAs `bx ≥ 1` (`K23BxRestRoster`,
held for #2887). -/
theorem genK23_cta0_rosters5YP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hSeg : ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y w, ownOf (genAgent r 0 tx) c.trace ++ y :: w = k23Own5 N E r tx → K23SegPreN N E A r tx (w.length + 1) y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) := by
  apply RosterDiscipline.of_actors
  intro a
  have hff : (f.trace.filter fun y => cta0Agent y.1).filter (fun y => decide (y.1 = a)) =
      if cta0Agent a then ownOf a f.trace else [] := by
    rw [List.filter_filter]
    split
    · exact List.filter_congr (fun y _ => by by_cases e : y.1 = a <;> simp_all)
    · exact List.filter_eq_nil_iff.2 (fun y _ => by by_cases e : y.1 = a <;> simp_all)
  rw [hff]
  cases hs : (genK23Launch plan env σ₀ N E C A T).start a with
  | none =>
    have := (Run.k23_ownWalk (G := fun _ => True) (tr := []) (genK23_threads plan env σ₀ N E C A T)
      (fun pc h => by rw [hs] at h; cases h) (fun _ _ _ => trivial) run).2 hs
    split
    · rw [this]; exact RosterDiscipline.of_quiet (by simp)
    · exact RosterDiscipline.of_quiet (by simp)
  | some pc =>
    obtain ⟨r, bx, tx, hr, -, htx, rfl⟩ := genK23_start_some hs
    cases bx with
    | zero =>
      have e : cta0Agent (genAgent r 0 tx) = Bool.true := rfl
      rw [if_pos e]
      exact (k23Own5_disc hr htx hro).of_prefix
        (genK23_cta0_link5YP plan env σ₀ hS hP hr htx hNE (hSeg r tx hr htx) run)
    | succ b =>
      have e : cta0Agent (genAgent r (b + 1) tx) = Bool.false := rfl
      rw [if_neg (by simp [e])]
      exact RosterDiscipline.of_quiet (by simp)


/-- CANDIDATE (round 21). **The positional `hSeg` from the frames, with no `DD:107` piece.** Under
the two `num_tokens_*` frame obligations, the column obligations, the input premises `K23NTIn` and
`K23MixIn`, `K23SegPreN` holds at every walked entry where a CTA 0 thread is ready: part 3 is read
only where more than `|k23Seg99| + 1` entries follow, so with at most `|k23Own3|` own entries
(`genK23_sums_pre87`). -/
theorem genK23_hSegN_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} {σ : DistState} {sv : Addr → VeriTile.Triton.MemCell}
    (hseg : K23SegNT (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y w, ownOf (genAgent r 0 tx) c.trace ++ y :: w = k23Own5 N E r tx →
        K23SegPreN N E A r tx (w.length + 1) y c.mem := by
  intro r tx hr htx sched c run pc hpc y w hy
  have fr := fun q hq => genK23_nt_frame plan env σ₀ hseg hgrp run (q := q) hq
  refine ⟨fun _ hlt => ?_, fun v hv _ hlt => ?_, fun _ hl => ?_⟩
  · rw [fr _ (not_notNT_rank r tx)]; exact (hin r tx hr htx).1 hlt
  · rw [fr _ (not_notNT_expert r _)]; exact (hin r tx hr htx).2 v hv hlt
  · have hlen := congrArg List.length hy
    simp only [List.length_append, List.length_cons, k23Own5, k23Own4, k23Seg87, List.length_nil] at hlen
    exact genK23_sums_pre87 plan env σ₀ hgrp (hsc r tx hr htx) (hgc r tx hr htx) (hmix r tx hr htx) run hpc
      (by omega)

/-- CANDIDATE (round 21). **The CTA 0 rosters with `hinv` and `h107` gone.** As
`genK23_cta0_rosters5Y_init`, with `hinv` replaced by the syntactic site obligation `K23SiteNames`
(`genK23_segNT_of_sites`) and with no `DD:107` piece (the positional walk `UWalkYP`). Remaining
premises: `K23SiteNames`, the group obligations `K23GrpNT` and `K23GrpColR`, the column segment
obligation `K23SegCol`, and the input premises `K23NTIn` and `K23MixIn`. Possibly vacuous
(hsite, hgrp, hsc, hgc: not shown at any instance). Not covered: the CTAs `bx ≥ 1` (held for
#2887). -/
theorem genK23_cta0_rosters5YP_init (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hsite : K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T))
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP plan env σ₀ hS hP hNE hro
    (genK23_hSegN_of plan env σ₀
      (genK23_segNT_of_sites plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) hsite)
      hgrp hin hsc hgc hmix) run

/-- CANDIDATE (round 21). **`genK23_cta0_rosters5YP_init` at `N = 2`**: the input premises are
discharged (`k23N2_inputs`); `hinv` and `h107` of round 20 are gone. What remains are
`K23SiteNames`, `hgrp`, `hsc` and `hgc`; none is shown at this instance. Possibly vacuous (hsite,
hgrp, hsc, hgc). -/
theorem genK23_cta0_rosters5YP_init_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hsite : K23SiteNames k23N2Plan 2 2 1 1 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgrp : K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hsite hgrp hsc hgc (fun r tx _ _ => (k23N2_inputs r tx).1)
    (fun r tx _ _ => (k23N2_inputs r tx).2) run

#axiomsClean genBody_noReturn
#axiomsClean k23StartTodo_namesCut
#axiomsClean genK23_next_inv
#axiomsClean genK23_reach_inv
#axiomsClean genK23_hinv_of_sites
#axiomsClean genK23_segNT_of_sites
#axiomsClean k23SegPreN_of_pre
#axiomsClean k23SegPreN_ld72
#axiomsClean k23_len99
#axiomsClean UWalk.toYP
#axiomsClean LinkInvYP.step
#axiomsClean Run.k23_ownWalkYP
#axiomsClean genK23_uwalk_itersYP
#axiomsClean genK23_uwalk_lt_tlYP
#axiomsClean genK23_uwalk_geYP
#axiomsClean genK23_uwalk87YP
#axiomsClean genK23_uwalk71_lt5YP
#axiomsClean genK23_uwalk5YP
#axiomsClean genK23_cta0_link5YP
#axiomsClean genK23_cta0_rosters5YP
#axiomsClean genK23_hSegN_of
#axiomsClean genK23_cta0_rosters5YP_init
#axiomsClean genK23_cta0_rosters5YP_init_N2

#print axioms genBody_noReturn
#print axioms k23StartTodo_namesCut
#print axioms genK23_next_inv
#print axioms genK23_reach_inv
#print axioms genK23_hinv_of_sites
#print axioms genK23_segNT_of_sites
#print axioms k23SegPreN_of_pre
#print axioms k23SegPreN_ld72
#print axioms k23_len99
#print axioms UWalk.toYP
#print axioms LinkInvYP.step
#print axioms Run.k23_ownWalkYP
#print axioms genK23_uwalk_itersYP
#print axioms genK23_uwalk_lt_tlYP
#print axioms genK23_uwalk_geYP
#print axioms genK23_uwalk87YP
#print axioms genK23_uwalk71_lt5YP
#print axioms genK23_uwalk5YP
#print axioms genK23_cta0_link5YP
#print axioms genK23_cta0_rosters5YP
#print axioms genK23_hSegN_of
#print axioms genK23_cta0_rosters5YP_init
#print axioms genK23_cta0_rosters5YP_init_N2

/-! ## Round 22: no `T.atom_add` and no `T.put_warp` along every run (`K23SiteNames`)

`NCL l`: no statement of `l`, nested ones included, is `T.atom_add` or `T.put_warp` (the sites
that are not `namesCut`). `walk_clean` and `cutIn_clean` restate `Unroll.walk_rest` and
`Unroll.cutIn_todo` (#2804 P17b) for this predicate instead of store names: a walk leaves
statements, and every continuation of the cut keeps statements, of the cursor's code (loop bodies
as unit iterations, replayed bindings, branch and `while` arms, a loaded literal). The start code
satisfies it (`k23StartTodo_namesCut`, by `decide`), so every reachable cursor does, and the walk
stops at a `namesCut` site: `K23SiteNames` holds (`genK23_siteNames`). These are K23-local
restatements; they change no front-end definition or lemma. -/

/-- Round 22. No `T.atom_add` and no `T.put_warp` in `l`, at any depth. -/
def NCL (l : List Statement) : Prop := Macro.anyNestedList (fun s => !s.namesCut) l = Bool.false

theorem ncl_nil : NCL [] := rfl

theorem ncl_cons {s : Statement} {l : List Statement} :
    NCL (s :: l) ↔ Macro.anyNested (fun s => !s.namesCut) s = Bool.false ∧ NCL l := by
  simp only [NCL, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem ncl_tail {s : Statement} {l : List Statement} (h : NCL (s :: l)) : NCL l := (ncl_cons.1 h).2

theorem ncl_append : ∀ {l m : List Statement}, NCL (l ++ m) ↔ NCL l ∧ NCL m
  | [], m => by simp [ncl_nil]
  | s :: ss, m => by
    rw [List.cons_append, ncl_cons, ncl_cons, ncl_append]
    exact and_assoc.symm

theorem anyNested_false_self {q : Statement → Bool} {s : Statement}
    (h : Macro.anyNested q s = Bool.false) : q s = Bool.false := by
  cases s <;> simp only [Macro.anyNested, Bool.or_eq_false_iff] at h <;>
    first | exact h | exact h.1 | exact h.1.1

/-- Round 22. A statement with no `T.atom_add` and no `T.put_warp` in it is a `namesCut` statement. -/
theorem nc_head {s : Statement} (h : Macro.anyNested (fun s => !s.namesCut) s = Bool.false) :
    s.namesCut = Bool.true := by
  simpa using anyNested_false_self h

theorem ncl_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested (fun s => !s.namesCut) (Unroll.unit i v B) =
      Macro.anyNestedList (fun s => !s.namesCut) B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut]

theorem ncl_units {i : Name} {B : List Statement} (hB : NCL B) : ∀ vs, NCL (Unroll.units i B vs)
  | [] => ncl_nil
  | v :: vs => show NCL (Unroll.unit i v B :: Unroll.units i B vs) from
      ncl_cons.2 ⟨by rw [ncl_unit]; exact hB, ncl_units hB vs⟩

theorem ncl_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCL l
  | [], _ => ncl_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine ncl_cons.2 ⟨?_, ncl_replayable h.2⟩
    have h1 := h.1
    unfold Unroll.replayable at h1
    split at h1 <;> first | rfl | (simp [Statement.namesCut]; done) | cases h1

theorem ncl_dynamic {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamic? signals s = some (l, i, B))
    (hs : Macro.anyNested (fun s => !s.namesCut) s = Bool.false) : NCL B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamic?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamic?] at h

theorem ncl_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested (fun s => !s.namesCut) (.branch c yes no) = Bool.false) : NCL yes ∧ NCL no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem ncl_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCL l → NCL (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact ncl_dropWhile p (ncl_tail h)
    · exact h

theorem conts_mono' {P P' : Cursor → Prop} {n : Next (Except String Cursor)}
    (h : ∀ x, P x → P' x) (hn : Cursor.Conts P n) : Cursor.Conts P' n := by
  cases n with
  | finish => trivial
  | emitGroup _ _ k => exact fun vs x hx => h x (hn vs x hx)

/-! ### One cut keeps `NCL` (restating `Cursor.resolveCut_todo`) -/

theorem resolveSt_clean {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCL q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_clean {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCL q.todo) (h : q.resolveLd a args = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, -, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine ncl_cons.2 ⟨?_, tl⟩
  unfold MemCut.literal
  split <;> rfl

theorem resolveWait_clean {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCL q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_clean {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCL (s :: q.todo)) (tl : NCL q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCL (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_clean {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCL (s :: q.todo)) (tl : NCL q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCL (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_clean {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCL (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := ncl_cons.1 hN
  refine ncl_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := ncl_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCL body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using ncl_nil
    · simpa using ncl_append.2 ⟨hb, ncl_cons.2 ⟨h1, ncl_nil⟩⟩

/-- CANDIDATE (round 22). **One cut keeps `NCL`**: every continuation of a cut at a site `s`
keeps no `T.atom_add` and no `T.put_warp` if `s` and the rest have none. The `T.atom_add` and
`T.put_warp` arms are excluded by the premise itself. -/
theorem resolveCut_clean {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCL (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  have tl := ncl_tail hN
  have hs := nc_head (ncl_cons.1 hN).1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_clean hN hg
    | with_reducible exact resolveSt_clean tl h
    | with_reducible exact resolveLd_clean tl h
    | with_reducible exact resolveWait_clean tl h
    | with_reducible exact resolveBlockBarrier_clean hN tl h
    | with_reducible exact resolveRendezvous_clean hN tl h
    | cases h

theorem cutAfter_clean {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCL p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_clean ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (ncl_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact ncl_nil) (Cursor.emitActions_todo _ ops)

/-! ### One walk keeps `NCL` (restating `Unroll.walk_rest`) -/

/-- Round 22. The statements a walk leaves have no `T.atom_add` and no `T.put_warp`. -/
def WalkClean (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCL r

theorem dynK_clean {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkClean K)
    (hB : WalkClean Wb) (hBc : NCL B) (hA : NCL after) :
    ∀ vs, WalkClean (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_clean hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine ncl_cons.2 ⟨?_, ncl_append.2 ⟨ncl_units hBc vs, hA⟩⟩
        rw [ncl_unit]
        exact ncl_append.2 ⟨ncl_replayable hR, h0⟩
      · cases hk

/-- CANDIDATE (round 22). **A walk keeps `NCL`**: the statements a walk of `p` leaves have no
`T.atom_add` and no `T.put_warp` if `p.todo` has none. -/
theorem walk_clean {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCL p.todo) : WalkClean (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement), NCL r → WalkClean (Walk.leaf chk r) := fun chk r hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk, WalkClean (Walk.leaf chk []) := fun chk => leafR chk [] ncl_nil
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => NCL l → WalkClean W)
      (fun s after _ hN' => leafR _ _ hN')
      (fun e _ _ f0 _ _ h => by cases h)
      (fun s _ K hK hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK (ncl_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
      (fun _ => nilR _)
      p.todo [] _ (fun _ => nilR _) (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        obtain ⟨h1, h2⟩ := ncl_cons.1 hN'
        obtain ⟨hy, hn⟩ := ncl_branch h1
        refine hP b (ncl_append.2 ⟨?_, h2⟩) f0 g r hk
        cases b
        · simpa using hn
        · simpa using hy
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      obtain ⟨h1, h2⟩ := ncl_cons.1 hN'
      have hBc := ncl_dynamic hd h1
      exact dynK_clean (hK h2) (hB hBc) hBc h2 vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (ncl_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 22). **One cut of the walk keeps `NCL`**, also a unit iteration's. -/
theorem cutIn_clean {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCL q'.todo) n := by
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := ncl_cons.1 hN
      rw [ncl_unit] at h1
      have hs : NCL (t :: S) := (ncl_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc := resolveCut_clean (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact ncl_cons.2 ⟨by rw [ncl_unit]; exact ncl_append.2 ⟨ncl_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_clean hN h
  · exact cutAfter_clean hN h

/-! ### `K23SiteNames` along every run -/

/-- CANDIDATE (round 22). **The start code of every thread has no `T.atom_add` and no
`T.put_warp`** (`k23StartTodo_namesCut`). -/
theorem genK23_start_clean (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    NCL p.todo := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact k23StartTodo_namesCut N E C A T r tx

/-- CANDIDATE (round 22). **One program step keeps `NCL`** (`walk_clean`, `cutIn_clean`). -/
theorem genK23_next_clean (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCL p.todo) :
    Cursor.Conts (fun q => NCL q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_clean (walk_clean _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

/-- Round 22. `NCL` at a reachable program state: at a ready cursor, and at every continuation of
a waiting group. -/
def K23CurClean : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCL p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCL p.todo

/-- CANDIDATE (round 22). **`NCL` at every reachable program state** of every thread of every
CTA, with no premise. -/
theorem genK23_reach_clean (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurClean c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_clean plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_clean plan N E C T r bx tx σ (ih p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- CANDIDATE (round 22). **`K23SiteNames` holds**: at every reachable ready cursor of every
thread of every CTA, the walk stops at a `namesCut` site, because the statements it leaves have no
`T.atom_add` and no `T.put_warp` (`walk_clean`). No premise but the size bound. -/
theorem genK23_siteNames (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) :
    K23SiteNames plan N E C T (genK23Launch plan env σ₀ N E C A T) := by
  intro r bx tx hr hbx htx p σ fr hpc hw s ss hs
  have h1 := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl
  have h2 := walk_clean _ p h1 _ fr.1 fr.2 hw
  have h3 : NCL (Nested.resume p fr.2).rest :=
    ncl_dropWhile (fun s => !Cursor.site (Nested.resume p fr.2).signals s) h2
  rw [hs] at h3
  exact nc_head (ncl_cons.1 h3).1

/-- CANDIDATE (round 22). **`hinv` with no premise**: `K23NTInv` with the start code's store
names at every reachable ready cursor (`genK23_hinv_of_sites`, `genK23_siteNames`). -/
theorem genK23_hinv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) :
    ∀ a p, PCReach (genK23Launch plan env σ₀ N E C A T) a (.ready (.ok p)) → K23NTInv k23StartNames p :=
  genK23_hinv_of_sites plan env σ₀ hN (genK23_siteNames plan env σ₀ hN)

/-- CANDIDATE (round 22). **The segment obligation `K23SegNT` with no premise.** -/
theorem genK23_segNT (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23SegNT (genK23Launch plan env σ₀ N E C A T) :=
  genK23_segNT_of_sites plan env σ₀ hN (genK23_siteNames plan env σ₀ hN)

/-- CANDIDATE (round 22). **`genK23_cta0_rosters5YP_init` without the site obligation**
(`genK23_siteNames`). What remains are `K23GrpNT`, `K23SegCol`, `K23GrpColR` and the input premises
`K23NTIn` and `K23MixIn`. Possibly vacuous (hgrp, hsc, hgc: not shown at any instance). Not
covered: the CTAs `bx ≥ 1` (held for #2887). -/
theorem genK23_cta0_rosters5YP_initS (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init plan env σ₀ hS hP hNE hro
    (genK23_siteNames plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega))
    hgrp hsc hgc hin hmix run

/-- CANDIDATE (round 22). **The `N = 2` instance without the site obligation**: `K23SiteNames`
is discharged (`genK23_siteNames`) and the input premises are (`k23N2_inputs`). What remains are
`K23GrpNT`, `K23SegCol` and `K23GrpColR`; none is shown at this instance. Possibly vacuous (hgrp,
hsc, hgc). -/
theorem genK23_cta0_rosters5YP_init_N2S (e : Dist.Launch Unit) (σ₀ : DistState)
    (hgrp : K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init_N2 e σ₀ (genK23_siteNames k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega))
    hgrp hsc hgc run

#axiomsClean ncl_cons
#axiomsClean ncl_append
#axiomsClean anyNested_false_self
#axiomsClean nc_head
#axiomsClean ncl_unit
#axiomsClean ncl_units
#axiomsClean ncl_replayable
#axiomsClean ncl_dynamic
#axiomsClean ncl_branch
#axiomsClean ncl_dropWhile
#axiomsClean resolveSt_clean
#axiomsClean resolveLd_clean
#axiomsClean resolveWait_clean
#axiomsClean resolveBlockBarrier_clean
#axiomsClean resolveRendezvous_clean
#axiomsClean guardCut_clean
#axiomsClean resolveCut_clean
#axiomsClean cutAfter_clean
#axiomsClean dynK_clean
#axiomsClean walk_clean
#axiomsClean cutIn_clean
#axiomsClean genK23_start_clean
#axiomsClean genK23_next_clean
#axiomsClean genK23_reach_clean
#axiomsClean genK23_siteNames
#axiomsClean genK23_hinv
#axiomsClean genK23_segNT
#axiomsClean genK23_cta0_rosters5YP_initS
#axiomsClean genK23_cta0_rosters5YP_init_N2S
#print axioms ncl_cons
#print axioms ncl_append
#print axioms anyNested_false_self
#print axioms nc_head
#print axioms ncl_unit
#print axioms ncl_units
#print axioms ncl_replayable
#print axioms ncl_dynamic
#print axioms ncl_branch
#print axioms ncl_dropWhile
#print axioms resolveSt_clean
#print axioms resolveLd_clean
#print axioms resolveWait_clean
#print axioms resolveBlockBarrier_clean
#print axioms resolveRendezvous_clean
#print axioms guardCut_clean
#print axioms resolveCut_clean
#print axioms cutAfter_clean
#print axioms dynK_clean
#print axioms walk_clean
#print axioms cutIn_clean
#print axioms genK23_start_clean
#print axioms genK23_next_clean
#print axioms genK23_reach_clean
#print axioms genK23_siteNames
#print axioms genK23_hinv
#print axioms genK23_segNT
#print axioms genK23_cta0_rosters5YP_initS
#print axioms genK23_cta0_rosters5YP_init_N2S

/-! ## Round 23: every rank's `DD:66`/`DD:68` stores come before a `DD:70` return

A CTA 0 thread returns from `DD:70` (`BlocksCut.half true 0 (128 N) 3`, the wait for `2 · 128 N`)
only after every thread of the rendezvous roster has arrived twice (`k23_noLag`, the no-lag
lemma of `SoundLaunch.no_lag` restated for one trace with its discipline and its held waits
given, so that no `SoundLaunch` is needed). A thread's second arrival is its `DD:70` arrival,
which its own order puts after its `DD:66` and `DD:68` stores and its `DD:70` word release
(`k23Mid`, `k23_mid_of_arr`). So every entry of `k23Mid` of every CTA 0 thread of every rank is
in the trace before the return (`k23_order70`), and for the generated launch from the round-21
premises plus the discipline of the whole trace (`genK23_order70`). The helpers restate the
private ones of `VeriTile.Dist.Roster`; no front-end or signed definition changes. -/

theorem k23_arrivals_snoc (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c = Trace.arrivals tr who c +
      if x.1 = who ∧ x.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals, List.countP_append]

theorem k23_arrivals_prefix {tr tr' : Trace} (h : tr <+: tr') (who : Agent) (c : Counter) :
    Trace.arrivals tr who c ≤ Trace.arrivals tr' who c :=
  h.sublist.countP_le

theorem k23_sum_indicator {members : List Agent} (nodup : members.Nodup) {a : Agent}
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

theorem k23_value_eq_sum {init : Counter → Nat} {c : Counter} {members : List Agent}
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
    simp only [k23_arrivals_snoc, List.sum_map_add]
    cases hb : x.2.bump? with
    | none => simp [ih']
    | some b =>
      by_cases hc : b.counter = c
      · obtain ⟨mem, op, amount⟩ := adds x (by simp) b hb hc
        simp only [hc, if_true, Option.map_some, and_true, op, amount, SignalOp.apply]
        rw [k23_sum_indicator nodup mem, ih']
        exact Nat.add_assoc _ _ _
      · simp [hc, ih']

theorem k23_sum_le {members : List Agent} {f : Agent → Nat} {k : Nat}
    (le : ∀ z ∈ members, f z ≤ k) : (members.map f).sum ≤ k * members.length := by
  induction members with
  | nil => simp
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have := ih (fun u hu => le u (.tail _ hu)); have := le z (.head _); omega

theorem k23_sum_lt {members : List Agent} {f : Agent → Nat} {k : Nat} {y : Agent}
    (le : ∀ z ∈ members, f z ≤ k) (mem : y ∈ members) (lt : f y < k) :
    (members.map f).sum < k * members.length := by
  induction members with
  | nil => cases mem
  | cons z zs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have hz := le z (.head _)
    have rest := k23_sum_le (fun u hu => le u (List.mem_cons_of_mem z hu))
    rcases List.mem_cons.1 mem with rfl | hy
    · omega
    · have := ih (fun u hu => le u (.tail _ hu)) hy; omega

theorem k23_nth_arrival {tr : Trace} {who : Agent} {c : Counter} {k : Nat}
    (more : k < Trace.arrivals tr who c) :
    ∃ p1 x p2, tr = p1 ++ x :: p2 ∧ x.1 = who ∧ x.2.bump?.map Bump.counter = some c ∧
      Trace.arrivals p1 who c = k := by
  induction tr using List.reverseRecOn with
  | nil => simp [Trace.arrivals] at more
  | append_singleton tr x ih =>
    rw [k23_arrivals_snoc] at more
    by_cases lt : k < Trace.arrivals tr who c
    · obtain ⟨p1, y, p2, rfl, h⟩ := ih lt
      exact ⟨p1, y, p2 ++ [x], by simp, h⟩
    · split_ifs at more with hx
      · exact ⟨tr, x, [], by simp, hx.1, hx.2, by omega⟩
      · omega

/-- CANDIDATE (round 23). **No member is behind a waiter, on one trace**: `SoundLaunch.no_lag`
with its two run facts given as hypotheses on a trace `X`, the discipline (`disc`) and the held
waits on `c` (`hheld`, which `Run.waits_held` gives for a run's trace). -/
theorem k23_noLag {P : Type} {l : Launch P} {X : Trace} {c : Counter} (disc : RosterDiscipline l X)
    (hheld : ∀ pre a cmp n m post, X = pre ++ (a, .wait c cmp n m) :: post →
      cmp.holds (Counter.value l.initialCount pre c) n)
    (barrier : c.IsBarrier) {members : List Agent} (roster : l.roster c = some members) :
    ∀ pre a cmp n m post, X = pre ++ (a, .wait c cmp n m) :: post →
      ∀ y ∈ members, Trace.arrivals pre a c ≤ Trace.arrivals pre y c := by
  have write : ∀ p1 x p2, X = p1 ++ x :: p2 → ∀ b, x.2.bump? = some b → b.counter = c →
      members.Nodup ∧ l.initialCount c = 0 ∧ x.1 ∈ members ∧ b.op = .add ∧ b.amount = 1 ∧
        (Trace.arrivals p1 x.1 c = 0 ∨
          ∃ m', (x.1, .wait c .ge (Trace.arrivals p1 x.1 c * members.length) m') ∈ p1) := by
    intro p1 x p2 e b hb hc
    obtain ⟨ms, md, r, nd, init, mem, rfl, after⟩ := (disc p1 x p2 e c barrier).1 b hb hc
    rw [roster] at r; cases r
    exact ⟨nd, init, mem, rfl, rfl, after⟩
  intro pre
  induction h : pre.length using Nat.strong_induction_on generalizing pre with
  | _ len ih =>
  intro a cmp n m post tr y hy
  obtain ⟨ha, hcmp, pos, hn⟩ := (disc pre _ post tr c barrier).2 cmp n m members rfl roster
  simp only at ha pos hn
  subst hcmp
  have held := hheld pre a .ge n m post tr
  generalize hk : Trace.arrivals pre a c * members.length = k at hn
  subst hn
  have nodupInit : members.Nodup ∧ l.initialCount c = 0 := by
    obtain ⟨p1, x, p2, e, -, hx, -⟩ := k23_nth_arrival pos
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hx
    obtain ⟨nd, init, -⟩ := write p1 x (p2 ++ (a, .wait c .ge n m) :: post) (by simp [tr, e]) b hb hbc
    exact ⟨nd, init⟩
  by_contra lag
  have lt : Trace.arrivals pre y c < Trace.arrivals pre a c := Nat.lt_of_not_le lag
  have adds : ∀ x ∈ pre, ∀ b, x.2.bump? = some b → b.counter = c →
      x.1 ∈ members ∧ b.op = .add ∧ b.amount = 1 := by
    intro x hx b hb hc
    obtain ⟨p1, p2, e⟩ := List.append_of_mem hx
    obtain ⟨-, -, mem, op, amount, -⟩ := write p1 x (p2 ++ (a, .wait c .ge n m) :: post)
      (by simp [tr, e]) b hb hc
    exact ⟨mem, op, amount⟩
  rw [k23_value_eq_sum nodupInit.1 adds, nodupInit.2, Nat.zero_add] at held
  obtain ⟨z, -, ahead⟩ : ∃ z ∈ members, Trace.arrivals pre a c < Trace.arrivals pre z c := by
    by_contra none
    simp only [not_exists, not_and, Nat.not_lt] at none
    exact absurd (hk ▸ held) (Nat.not_le.2 (k23_sum_lt none hy lt))
  obtain ⟨p1, x, p2, e, xz, xc, count⟩ := k23_nth_arrival ahead
  obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 xc
  obtain ⟨-, -, -, -, -, after⟩ := write p1 x (p2 ++ (a, .wait c .ge n m) :: post)
    (by simp [tr, e]) b hb hbc
  rw [xz, count, hk] at after
  rcases after with zero | ⟨m', passed⟩
  · omega
  · obtain ⟨q1, q2, eq⟩ := List.append_of_mem passed
    have tq : X = q1 ++ (z, .wait c .ge n m') :: (q2 ++ x :: p2 ++ (a, .wait c .ge n m) :: post) := by
      simp [tr, e, eq]
    have shorter : q1.length < len := by
      rw [← h, e, eq]; simp only [List.length_append, List.length_cons]; omega
    have zq : Trace.arrivals q1 z c = Trace.arrivals pre a c := by
      obtain ⟨zm, -, -, thr⟩ := (disc q1 _ _ tq c barrier).2 _ _ _ members rfl roster
      exact Nat.eq_of_mul_eq_mul_right (List.length_pos_of_mem zm) (thr.symm.trans hk.symm)
    have caught := ih q1.length shorter q1 rfl z .ge _ m' _ tq y hy
    rw [zq] at caught
    have mono := k23_arrivals_prefix (tr := q1) (tr' := pre)
      ⟨(z, .wait c .ge n m') :: q2 ++ x :: p2, by simp [e, eq]⟩ y c
    omega

/-- Round 23. A thread's own entries count its arrivals. -/
theorem k23_arrivals_own (tr : Trace) (a : Agent) (c : Counter) :
    Trace.arrivals (ownOf a tr) a c = Trace.arrivals tr a c := by
  simp only [Trace.arrivals, ownOf, List.countP_filter]
  congr 1; funext y
  by_cases h : y.1 = a <;> simp [h]

/-- Round 23. A CTA 0 thread's entries before its `DD:70` arrival: the `DD:61` arrival and return,
then `k23Mid` (the `DD:66` and `DD:68` stores and the `DD:70` word release, for `tx < N`). -/
def k23Pre70 (N E r tx : Nat) : Trace :=
  [(genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0),
   (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1)] ++ k23Mid N E r tx

/-- Round 23. `k23Pre70` makes one arrival on the rendezvous counter. -/
theorem k23Pre70_arrivals (N E r tx : Nat) :
    Trace.arrivals (k23Pre70 N E r tx) (genAgent r 0 tx) (BlocksCut.counter 0) = 1 := by
  have hm : Trace.arrivals (k23Mid N E r tx) (genAgent r 0 tx) (BlocksCut.counter 0) = 0 := by
    unfold Trace.arrivals
    rw [List.countP_eq_zero]
    intro y hy
    have hq := (quiet_of_count (k23Mid_quiet N E r tx y hy)).1
    simp only [decide_eq_true_eq, not_and]
    intro _ hb
    obtain ⟨b, hb', hbc⟩ := Option.map_eq_some_iff.1 hb
    exact hq b hb' (by rw [hbc]; simp [BlocksCut.counter, Counter.IsBarrier])
  unfold Trace.arrivals at hm ⊢
  rw [k23Pre70, List.countP_append, hm]
  simp [BlocksCut.half, Event.bump?]

theorem k23Pre70_prefix (N E r tx : Nat) : k23Pre70 N E r tx <+: k23Own5 N E r tx :=
  ⟨[(genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2),
    (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3)] ++ k23Sync3 N r tx ++ k23Seg87 r tx ++
      k23Seg99 N r tx, by simp [k23Pre70, k23Own5, k23Own4, k23Own3, k23Own]⟩

/-- CANDIDATE (round 23). **Two arrivals put `k23Mid` before**: a prefix of a CTA 0 thread's walked
trace `k23Own5` with two arrivals on the rendezvous counter contains every entry of `k23Mid`. -/
theorem k23_mid_of_arr {N E r tx : Nat} {X : Trace} (hX : X <+: k23Own5 N E r tx)
    (h2 : 2 ≤ Trace.arrivals X (genAgent r 0 tx) (BlocksCut.counter 0)) :
    ∀ y ∈ k23Mid N E r tx, y ∈ X := by
  intro y hy
  rcases Nat.le_total (k23Pre70 N E r tx).length X.length with hl | hl
  · exact (List.prefix_of_prefix_length_le (k23Pre70_prefix N E r tx) hX hl).subset
      (List.mem_append_right _ hy)
  · have := k23_arrivals_prefix (List.prefix_of_prefix_length_le hX (k23Pre70_prefix N E r tx) hl)
      (genAgent r 0 tx) (BlocksCut.counter 0)
    rw [k23Pre70_arrivals] at this
    omega

/-- CANDIDATE (round 23). **The `DD:70` rendezvous order on one trace.** On a trace `X` with the
roster discipline and held waits on the rendezvous counter, whose CTA 0 threads each follow their
walked trace `k23Own5`, the `DD:70` return of thread `(r, tx)` comes after every entry of `k23Mid`
of every CTA 0 thread `(j, t)`: its `DD:66` store (for `t < N`), its `DD:68` stores and its `DD:70`
word release. -/
theorem k23_order70 {P : Type} {l : Launch P} {N E r tx : Nat} (hro : K23Roster N l) {X : Trace}
    (disc : RosterDiscipline l X)
    (hheld : ∀ pre a cmp n m post, X = pre ++ (a, .wait (BlocksCut.counter 0) cmp n m) :: post →
      cmp.holds (Counter.value l.initialCount pre (BlocksCut.counter 0)) n)
    (hown : ∀ j t, j < N → t < 128 → ownOf (genAgent j 0 t) X <+: k23Own5 N E j t)
    (hr : r < N) {pre post : Trace}
    (tr : X = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre := by
  obtain ⟨⟨L, hL, -, len, -, mem⟩, -⟩ := hro
  have barrier : (BlocksCut.counter 0).IsBarrier := by simp [BlocksCut.counter, Counter.IsBarrier]
  have hev : BlocksCut.half Bool.true 0 (128 * N) 3 =
      .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain := by
    simp [BlocksCut.half]
  rw [hev] at tr
  obtain ⟨-, -, -, hn⟩ := (disc pre _ post tr _ barrier).2 .ge _ .plain L rfl hL
  simp only at hn
  rw [len] at hn
  have h2 : Trace.arrivals pre (genAgent r 0 tx) (BlocksCut.counter 0) = 2 :=
    (Nat.eq_of_mul_eq_mul_right (by omega : 0 < 128 * N) hn).symm
  intro j t hj ht y hy
  have lag := k23_noLag disc hheld barrier hL pre _ .ge _ .plain post tr (genAgent j 0 t) (mem j t hj ht)
  have hp : ownOf (genAgent j 0 t) pre <+: k23Own5 N E j t := by
    refine List.IsPrefix.trans ?_ (hown j t hj ht)
    rw [tr]
    simp only [ownOf, List.filter_append]
    exact List.prefix_append _ _
  have := k23_mid_of_arr hp (by rw [k23_arrivals_own]; omega) y hy
  exact (List.mem_filter.1 this).1

/-- CANDIDATE (round 23). **The `DD:70` rendezvous order for the generated launch.** In every run
from `σ`, under the round-21 premises of `genK23_cta0_rosters5YP_init` and the roster discipline of
the whole trace (`hdisc`; the CTA 0 part is `genK23_cta0_rosters5YP_initS`, the CTAs `bx ≥ 1` are
held for #2887), the `DD:70` return of thread `(r, tx)` of CTA 0 comes after every rank's `DD:66`
and `DD:68` stores and `DD:70` word release. Possibly vacuous (hgrp, hsc, hgc, hdisc). -/
theorem genK23_order70 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hgrp : K23GrpNT (genK23Launch plan env σ₀ N E C A T))
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre :=
  k23_order70 hro hdisc (fun _ _ _ _ _ _ e => Run.waits_held run e (by intro p h; simp [BlocksCut.counter] at h))
    (fun j t hj ht => genK23_cta0_link5YP plan env σ₀ hS hP hj ht hNE
      (genK23_hSegN_of plan env σ₀ (genK23_segNT plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega))
        hgrp hin hsc hgc hmix j t hj ht) run) hr tr

/-- CANDIDATE (round 23). **`genK23_order70` at `N = 2`**: the sizes, plan, roster and input
premises are discharged (`k23N2_roster_sat`, `k23N2_inputs`). What remains are `K23GrpNT`,
`K23SegCol`, `K23GrpColR` and the whole-trace discipline `hdisc`; none is shown at this instance.
Possibly vacuous (hgrp, hsc, hgc, hdisc). -/
theorem genK23_order70_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hgrp : K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    (hdisc : RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.trace)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∀ j t, j < 2 → t < 128 → ∀ y ∈ k23Mid 2 2 j t, y ∈ pre :=
  genK23_order70 k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_roster_sat e σ₀) hgrp hsc hgc (fun r tx _ _ => (k23N2_inputs r tx).1)
    (fun r tx _ _ => (k23N2_inputs r tx).2) run hdisc hr tr

#axiomsClean k23GrpColR_of
#axiomsClean genK23_grpCol_refuted
#axiomsClean k23_arrivals_snoc
#axiomsClean k23_arrivals_prefix
#axiomsClean k23_sum_indicator
#axiomsClean k23_value_eq_sum
#axiomsClean k23_sum_le
#axiomsClean k23_sum_lt
#axiomsClean k23_nth_arrival
#axiomsClean k23_noLag
#axiomsClean k23_arrivals_own
#axiomsClean k23Pre70_arrivals
#axiomsClean k23Pre70_prefix
#axiomsClean k23_mid_of_arr
#axiomsClean k23_order70
#axiomsClean genK23_order70
#axiomsClean genK23_order70_N2
#print axioms k23GrpColR_of
#print axioms genK23_grpCol_refuted
#print axioms k23_arrivals_snoc
#print axioms k23_arrivals_prefix
#print axioms k23_sum_indicator
#print axioms k23_value_eq_sum
#print axioms k23_sum_le
#print axioms k23_sum_lt
#print axioms k23_nth_arrival
#print axioms k23_noLag
#print axioms k23_arrivals_own
#print axioms k23Pre70_arrivals
#print axioms k23Pre70_prefix
#print axioms k23_mid_of_arr
#print axioms k23_order70
#print axioms genK23_order70
#print axioms genK23_order70_N2


/-! ## Round 24: `K23GrpNT` along every reachable group (#3007 P17d (c))

Every member of a group that a reachable K23 cursor emits writes only home cells
(`WriteHome`) of the buffers the cursor binds to the site's store names, and initiates no
transfer (`Cursor.resolveCut_members`, `Cursor.cutAfter_members` of #3007). The site is a
`namesCut` site (`NCL`, round 22). The store names are among the start code's
(`K23NTInv`, round 21), whose buffers lie outside the global `num_tokens_*` cells, and a home
cell of such a buffer is again outside them (`k23_writeHome_notNT`). A unit iteration's cut is a
`resolveCut` in the iteration's scope frame, which keeps `StoreHome` (`stmtsFx_stores` with the
pinned library). The terminal branch of `cutAfter` is excluded: no reachable K23 cursor has a
terminal (`genK23_reach_tn`). So `K23GrpNT` holds at every launch with `N < 2^31`
(`genK23_grpNT`), with no premise. -/

/-- CANDIDATE (round 24). A home cell of a buffer whose base is outside the global
`num_tokens_*` cells is outside them. -/
theorem k23_writeHome_notNT {names : List (Name × Expr.Scalar)} {M L : List Name}
    (hs : StoreHome L NotNT names) (hM : M ⊆ L) {c : Addr} (h : WriteHome names M c) : NotNT c := by
  obtain ⟨m, hm, r, hr, hreg, hsp⟩ := h
  rcases hs m r hr (hM hm) with h1 | h1
  · rcases hsp with e | ⟨g, d, e1, -⟩
    · exact .inl fun q hq => h1 q (e.symm.trans hq)
    · exact absurd e1 (h1 g)
  · exact .inr (hreg ▸ h1)

/-! ### No reachable K23 cursor has a terminal -/

theorem resolveSt_tn {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : q.terminal = none) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_tn {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : q.terminal = none) (h : q.resolveLd a args = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, -, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  exact tl

theorem resolveWait_tn {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : q.terminal = none) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_tn {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (tl : q.terminal = none)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveRendezvous_tn {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (tl : q.terminal = none)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact tl
  · intro vs y hy
    cases hy
    exact tl

theorem guardCut_tn {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (tl : q.terminal = none) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  obtain ⟨-, c, yes, no, -, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  exact tl

/-- CANDIDATE (round 24). **One cut keeps "no terminal"** at a `namesCut` site. -/
theorem resolveCut_tn {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCL (s :: q.todo)) (tl : q.terminal = none) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  have hs := nc_head (ncl_cons.1 hN).1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_tn tl hg
    | with_reducible exact resolveSt_tn tl h
    | with_reducible exact resolveLd_tn tl h
    | with_reducible exact resolveWait_tn tl h
    | with_reducible exact resolveBlockBarrier_tn tl h
    | with_reducible exact resolveRendezvous_tn tl h
    | cases h

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 24). **One cut of the walk keeps "no terminal"**. -/
theorem cutIn_tn {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hT : p.terminal = none) (hN : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => q'.terminal = none) n := by
  have cA : ∀ {n}, p.cutAfter ctx layout f = .ok n → Cursor.Conts (fun q' => q'.terminal = none) n := by
    intro n h
    unfold Cursor.cutAfter at h
    split at h
    · cases h
      trivial
    · rename_i s ss _ hr
      refine resolveCut_tn ?_ rfl h
      rw [Cursor.todo_split] at hN
      have h2 := (ncl_append.1 hN).2
      rw [hr] at h2
      exact h2
    · cases h
    · exfalso; simp_all
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := ncl_cons.1 hN
      rw [ncl_unit] at h1
      have hs : NCL (t :: S) := (ncl_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc := resolveCut_tn (q := Cursor.start g S p.signals) hs rfl h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact hct
            · cases hx
        · cases h
    · exact cA h
  · exact cA h

/-- CANDIDATE (round 24). **One program step keeps "no terminal"**. -/
theorem genK23_next_tn (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hT : p.terminal = none) (hi : NCL p.todo) :
    Cursor.Conts (fun q => q.terminal = none) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_tn (p := Nested.resume p fr.2) hT (walk_clean _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

/-- Round 24. "No terminal" at a reachable program state. -/
def K23CurTN : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → p.terminal = none
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → p.terminal = none

/-- CANDIDATE (round 24). **No reachable K23 cursor has a terminal**, with no premise but the
size bound. -/
theorem genK23_reach_tn (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurTN c := by
  induction h with
  | start h =>
    intro p hp; subst hp
    obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
    rfl
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_tn plan N E C T r bx tx σ (ih p rfl)
        (genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-! ### The members of every reachable group -/

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 24). **The members of one cut of the walk** write only cells outside the
global `num_tokens_*` cells and initiate nothing, at a cursor with no terminal whose code stores
only to names of `L`, in a frame where those names are bound outside the `num_tokens_*` cells.
The site is a `namesCut` site (`NCL`). -/
theorem cutIn_membersNT {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {L : List Name} {x : Emission} {xs : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hT : p.terminal = none) (hN : NCL p.todo) (hL : Statement.storeNamesL p.todo ⊆ L)
    (hs : StoreHome L NotNT f.names) (h : Unroll.cutIn ctx layout p f = .ok (.emitGroup x xs k)) :
    ∀ y ∈ x :: xs, MemberHome NotNT y := by
  have cA : p.cutAfter ctx layout f = .ok (.emitGroup x xs k) → ∀ y ∈ x :: xs, MemberHome NotNT y := by
    intro h
    refine Cursor.cutAfter_members (W := NotNT) (fun s ss hr => ⟨?_, fun c hc => ?_⟩)
      (fun R ops hR => by rw [hT] at hR; cases hR) h
    · rw [Cursor.todo_split] at hN
      have h2 := (ncl_append.1 hN).2
      rw [hr] at h2
      exact nc_head (ncl_cons.1 h2).1
    · refine k23_writeHome_notNT hs (fun m hm => hL ?_) hc
      rw [Cursor.todo_split, Statement.storeNamesL_append, hr]
      simp only [Statement.storeNamesL, List.mem_append]
      exact .inr (.inl hm)
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      have hN' := hN
      rw [hp] at hN'
      obtain ⟨h1, -⟩ := ncl_cons.1 hN'
      rw [ncl_unit] at h1
      have hst : NCL (t :: S) := (ncl_append.1 h1).2
      have htL : t.storeNames ⊆ L := fun m hm => hL (by
        rw [hp]
        simp only [Statement.storeNamesL, Unroll.unit, Statement.storeNames, Statement.storeNamesL_append,
          Unroll.storeNamesL_replayable hR, List.nil_append, List.mem_append]
        exact .inl (.inl hm))
      split at h
      · cases h
      · split at h
        · rename_i g hg
          have hsg : StoreHome L NotNT g.names :=
            (stmtsFx_stores notNT_baseClosed notNT_local ctx
              (libraryAt_contractsStore notNT_baseClosed ctx _ _ _) Rb
              (by rw [Unroll.storeNamesL_replayable hR]; exact List.nil_subset _)).keeps _ _
              (fun n r hn hm => by
                change (n, Expr.Scalar.region r) ∈ (i, Expr.Scalar.integer v) :: f.names at hn
                rcases List.mem_cons.1 hn with e | hn
                · cases e
                · exact hs n r hn hm) hg
          obtain ⟨n0, h0, e⟩ := Walk.map_ok h
          cases n0 with
          | finish => cases e
          | emitGroup e0 es k0 =>
            cases e
            exact fun y hy => (Cursor.resolveCut_members (nc_head (ncl_cons.1 hst).1) h0 y hy).imp_left
              fun h1 c hc => k23_writeHome_notNT hsg htL (h1 c hc)
        · cases h
    · exact cA h
  · exact cA h

/-- CANDIDATE (round 24). **The members of one program step's group** write only cells outside
the global `num_tokens_*` cells and initiate nothing, at a cursor with `K23NTInv`, `NCL` and no
terminal. -/
theorem genK23_next_membersNT (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {L : List Name} {p : Cursor}
    (σ : DistState) (hi : K23NTInv L p) (hc : NCL p.todo) (hT : p.terminal = none)
    {x : Emission} {xs : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (h : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
      (genLib plan N E C T r bx tx)).next (.ok p) σ = .emitGroup x xs k) :
    ∀ y ∈ x :: xs, MemberHome NotNT y := by
  change (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish) = _ at h
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => rw [hr] at h; cases h
  | ok fr =>
    rw [hr] at h
    change (Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish = _ at h
    have hs : StoreHome L NotNT fr.1.names :=
      Unroll.walk_keeps_stores notNT_baseClosed notNT_local
        (threadLibraryAt_contractsStore notNT_baseClosed _ _ _ _ plan) _ p hi.1 hi.2 hr
    cases hcut : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => rw [hcut] at h; cases h
    | ok n =>
      rw [hcut] at h
      cases h
      exact cutIn_membersNT (p := Nested.resume p fr.2) hT (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr)
        (Unroll.walk_rest _ p hi.1 (p.frame σ) fr.1 fr.2 hr) hs hcut

/-- CANDIDATE (round 24). **`K23GrpNT` holds**, with no premise but the size bound: no member of
a group that a reachable K23 cursor emits writes a global `num_tokens_*` cell or initiates a
transfer. -/
theorem genK23_grpNT (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) : K23GrpNT (genK23Launch plan env σ₀ N E C A T) := by
  intro a h t k hw
  obtain ⟨pc0, hs⟩ := pcReach_started hw
  obtain ⟨r, bx, tx, hr, hbx, htx, rfl⟩ := genK23_start_some hs
  cases hw with
  | @next pc σ _ hpc hc =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some _ at hc
      cases hc
    | ok p =>
      generalize hn : (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n at hc
      cases n with
      | finish => cases hc
      | emitGroup h' t' k' =>
        cases hc
        exact genK23_next_membersNT plan N E C T r bx tx σ
          (genK23_hinv plan env σ₀ hN _ p hpc)
          (genK23_reach_clean plan env σ₀ hN hr hbx htx hpc p rfl)
          (genK23_reach_tn plan env σ₀ hN hr hbx htx hpc p rfl) hn

/-! ### `K23GrpNT` removed from the round 19–23 results -/

/-- CANDIDATE (round 24). **The `num_tokens_*` frame with no premise** but the size bound: in
every run, every global `num_tokens_*` cell keeps its initial value (`genK23_nt_frame`,
`genK23_segNT`, `genK23_grpNT`). -/
theorem genK23_nt_frameS (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState} {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {q : Addr} (hq : ¬ NotNT q) : f.mem.cell q = σ.cell q :=
  genK23_nt_frame plan env σ₀ (genK23_segNT plan env σ₀ hN) (genK23_grpNT plan env σ₀ hN) run hq

/-- CANDIDATE (round 24). **`genK23_cta0_rosters5YP_initS` without `K23GrpNT`**
(`genK23_grpNT`). What remains are `K23SegCol`, `K23GrpColR` and the input premises `K23NTIn` and
`K23MixIn`. Possibly vacuous (hsc, hgc: not shown at any instance). Not covered: the CTAs
`bx ≥ 1` (held for #2887). -/
theorem genK23_cta0_rosters5YP_initG (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    RosterDiscipline (genK23Launch plan env σ₀ N E C A T) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_initS plan env σ₀ hS hP hNE hro
    (genK23_grpNT plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega)) hsc hgc hin hmix run

/-- CANDIDATE (round 24). **The `N = 2` rosters instance without `K23GrpNT`.** What remains are
`K23SegCol` and `K23GrpColR`; neither is shown at this instance. Possibly vacuous (hsc, hgc). -/
theorem genK23_cta0_rosters5YP_init_N2G (e : Dist.Launch Unit) (σ₀ : DistState)
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init_N2S e σ₀ (genK23_grpNT k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega))
    hsc hgc run

/-- CANDIDATE (round 24). **`genK23_order70` without `K23GrpNT`.** Possibly vacuous (hsc, hgc,
hdisc). Not covered: `hdisc` for the CTAs `bx ≥ 1` (held for #2887). -/
theorem genK23_order70G (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    {sv : Addr → VeriTile.Triton.MemCell}
    (hsc : ∀ r tx, r < N → tx < 128 → K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ)
    (hgc : ∀ r tx, r < N → tx < 128 → K23GrpColR N E r tx sv (genK23Launch plan env σ₀ N E C A T) σ)
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    (hmix : ∀ r tx, r < N → tx < 128 → K23MixIn N E A r tx sv σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre :=
  genK23_order70 plan env σ₀ hS hP hNE hro
    (genK23_grpNT plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega)) hsc hgc hin hmix run hdisc hr tr

/-- CANDIDATE (round 24). **`genK23_order70_N2` without `K23GrpNT`.** What remains are
`K23SegCol`, `K23GrpColR` and `hdisc`; none is shown at this instance. Possibly vacuous (hsc, hgc,
hdisc). -/
theorem genK23_order70_N2G (e : Dist.Launch Unit) (σ₀ : DistState)
    (hsc : ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    (hgc : ∀ r tx, r < 2 → tx < 128 → K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    (hdisc : RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.trace)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∀ j t, j < 2 → t < 128 → ∀ y ∈ k23Mid 2 2 j t, y ∈ pre :=
  genK23_order70_N2 e σ₀ (genK23_grpNT k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega))
    hsc hgc run hdisc hr tr

/-- CANDIDATE (round 24). **The `num_tokens_*` frame at `N = 2`**: from `zeroMem`, every global
`num_tokens_*` cell holds `zeroMem`'s value in every run. -/
theorem genK23_nt_frame_N2 (e : Dist.Launch Unit) (σ₀ : DistState) {sched : Schedule}
    {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    {q : Addr} (hq : ¬ NotNT q) : f.mem.cell q = zeroMem.cell q :=
  genK23_nt_frameS k23N2Plan (k23N2Env e) σ₀ (by unfold int32Limit; omega) run hq

#axiomsClean k23_writeHome_notNT
#axiomsClean resolveSt_tn
#axiomsClean resolveLd_tn
#axiomsClean resolveWait_tn
#axiomsClean resolveBlockBarrier_tn
#axiomsClean resolveRendezvous_tn
#axiomsClean guardCut_tn
#axiomsClean resolveCut_tn
#axiomsClean cutIn_tn
#axiomsClean genK23_next_tn
#axiomsClean genK23_reach_tn
#axiomsClean cutIn_membersNT
#axiomsClean genK23_next_membersNT
#axiomsClean genK23_grpNT
#axiomsClean genK23_nt_frameS
#axiomsClean genK23_cta0_rosters5YP_initG
#axiomsClean genK23_cta0_rosters5YP_init_N2G
#axiomsClean genK23_order70G
#axiomsClean genK23_order70_N2G
#axiomsClean genK23_nt_frame_N2
#print axioms k23_writeHome_notNT
#print axioms resolveSt_tn
#print axioms resolveLd_tn
#print axioms resolveWait_tn
#print axioms resolveBlockBarrier_tn
#print axioms resolveRendezvous_tn
#print axioms guardCut_tn
#print axioms resolveCut_tn
#print axioms cutIn_tn
#print axioms genK23_next_tn
#print axioms genK23_reach_tn
#print axioms cutIn_membersNT
#print axioms genK23_next_membersNT
#print axioms genK23_grpNT
#print axioms genK23_nt_frameS
#print axioms genK23_cta0_rosters5YP_initG
#print axioms genK23_cta0_rosters5YP_init_N2G
#print axioms genK23_order70G
#print axioms genK23_order70_N2G
#print axioms genK23_nt_frame_N2


/-! ## Round 25: the link up to `k23Own3` without part 3, and the `DD:70` order without `hmix`

Round 24 found the planned route circular: `genK23_order70` reads `k23Own5` through
`genK23_cta0_link5YP`, whose walk premise reads part 3 (`K23SumsInt`) at the `DD:87` arrival, and
also at the patched `74` arrival, which is the same event (`k23Arr_even`). The walk through the
patched `74` return never uses part 3 (only `genK23_uwalk87YP` does), so the walk up to `k23Own3`
is restated with the premise `K23SegPre12` (parts 1 and 2 only). Parts 1 and 2 hold in every run
from the `num_tokens_*` frame (`genK23_nt_frameS`) and the input premise `K23NTIn`. The `DD:70`
order reads only `k23Pre70`, a prefix of `k23Own3`, so it follows with no column premise. -/

/-- Round 25. **Parts 1 and 2 of `K23SegPreN`** (no part 3, no position). -/
def K23SegPre12 (N E r tx : Nat) (y : Agent × Event) (σ : DistState) : Prop :=
  (y = (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_rank"⟩, tx⟩).readAs .int = some z) ∧
  (∀ v < E / N, y = st68Tr N E r tx v → tx < N →
     ∃ z, (σ.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N) + v⟩).readAs .int = some z ∧
       -2^31 < (Int32.ofInt z).toInt)

/-- Round 25 (copy of round 21). `genK23_uwalk_itersYP` with the premise `K23SegPre12`. -/
theorem genK23_uwalk_itersY3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := hG.2 v' hv' rfl hlt
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := hG.2 v' hv' rfl hlt
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersY3 plan env σ₀ hr htx hlt hE σ σ' σ'' z66 hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

/-- Round 25 (copy of round 21). `genK23_uwalk_lt_tlYP` with the premise `K23SegPre12` (no part 3). -/
theorem genK23_uwalk_lt_tlY3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      (fun _ => K23SegPre12 N E r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := hG.1 rfl hlt
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := hG.1 rfl hlt
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ (σ₁ : DistState), K23SegPre12 N E r tx (st68Tr N E r tx 0) σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := hG.2 0 hk0 rfl hlt
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersY3 plan env σ₀ hr htx hlt hE σ σ' σ'' z66 (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- Round 25 (copy of round 21). `genK23_uwalk_geYP` with the premise `K23SegPre12` (no part 3). -/
theorem genK23_uwalk_geY3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)


/-- Round 25. **The walk through the patched `74` return for `tx < N`** (`genK23_uwalk71_lt5YP`
stopped after `k23Sync3`), with the premise `K23SegPre12`. -/
theorem genK23_uwalk71_ltY3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) (k23Sync3 N r tx) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop fun σ₆ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun _ _ _ _ _ _ => .nil _)

/-- CANDIDATE (round 25). **Every start of a CTA 0 thread walks `k23Own3`** under the premise
`K23SegPre12`, which has no part 3. -/
theorem genK23_uwalk3Y3 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) :
    UWalkYP (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (fun _ => K23SegPre12 N E r tx) pc
      (k23Own3 N E r tx) := by
  cases pc with
  | error e => exact .stop fun σ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · exact genK23_uwalk_lt_tlY3 plan env σ₀ hS hr htx hlt hNE hs (k23Sync3 N r tx)
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_ltY3 plan env σ₀ hr htx hlt σ σ' σ₂ σ₃ σ₄ x)
    · rw [k23Own3_ge (show N ≤ tx by omega), ← List.append_nil (k23Own2 N E r tx)]
      exact genK23_uwalk_geY3 plan env σ₀ hS hr htx (by omega) hs [] (fun _ _ _ _ _ _ => .nil _)

/-- CANDIDATE (round 25). **The run-to-trace link up to `k23Own3`, with no part 3**: in every run,
the entries of a CTA 0 thread and `k23Own3` are prefix-comparable, if in every run, whenever the
thread is ready, `K23SegPre12` holds at that memory for the next walked entry. -/
theorem genK23_cta0_link3H (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) {σ : DistState}
    (hSeg : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y w, ownOf (genAgent r 0 tx) c.trace ++ y :: w = k23Own3 N E r tx → K23SegPre12 N E r tx y c.mem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f) :
    ownOf (genAgent r 0 tx) f.trace <+: k23Own3 N E r tx ∨ k23Own3 N E r tx <+: ownOf (genAgent r 0 tx) f.trace :=
  (Run.k23_ownWalkYP (G := fun _ => K23SegPre12 N E r tx) (genK23_threads plan env σ₀ N E C A T)
    (fun pc hs => genK23_uwalk3Y3 plan env σ₀ hS hr htx hNE pc hs)
    (fun sched c hc pc hpc y _ hy => hSeg sched c hc pc hpc y _ hy) run).1

/-- CANDIDATE (round 25). **`K23SegPre12` holds at every memory of every run** from `σ`, under the
input premise `K23NTIn` (the `num_tokens_*` frame `genK23_nt_frameS`). -/
theorem genK23_segPre12_run (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {σ : DistState}
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ) {r tx : Nat} (hr : r < N) (htx : tx < 128)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    (y : Agent × Event) : K23SegPre12 N E r tx y c.mem := by
  have fr := fun q hq => genK23_nt_frameS plan env σ₀ hN run (q := q) hq
  refine ⟨fun _ hlt => ?_, fun v hv _ hlt => ?_⟩
  · rw [fr _ (not_notNT_rank r tx)]; exact (hin r tx hr htx).1 hlt
  · rw [fr _ (not_notNT_expert r _)]; exact (hin r tx hr htx).2 v hv hlt

/-- Round 25. `k23Own3` is a prefix of `k23Own5`. -/
theorem k23Own3_prefix5 (N E r tx : Nat) : k23Own3 N E r tx <+: k23Own5 N E r tx :=
  ⟨k23Seg87 r tx ++ k23Seg99 N r tx, by simp [k23Own5, k23Own4]⟩

/-- CANDIDATE (round 25). **`k23_mid_of_arr` for a trace prefix-comparable with `k23Own3`.** -/
theorem k23_mid_of_arr3 {N E r tx : Nat} {X : Trace} (hX : X <+: k23Own3 N E r tx ∨ k23Own3 N E r tx <+: X)
    (h2 : 2 ≤ Trace.arrivals X (genAgent r 0 tx) (BlocksCut.counter 0)) :
    ∀ y ∈ k23Mid N E r tx, y ∈ X := by
  rcases hX with hX | hX
  · exact k23_mid_of_arr (hX.trans (k23Own3_prefix5 N E r tx)) h2
  · intro y hy
    exact hX.subset (by simp [k23Own3, k23Own, hy])

/-- CANDIDATE (round 25). **`k23_order70` with each CTA 0 thread's entries prefix-comparable with
`k23Own3`** instead of a prefix of `k23Own5`. -/
theorem k23_order70_3 {P : Type} {l : Launch P} {N E r tx : Nat} (hro : K23Roster N l) {X : Trace}
    (disc : RosterDiscipline l X)
    (hheld : ∀ pre a cmp n m post, X = pre ++ (a, .wait (BlocksCut.counter 0) cmp n m) :: post →
      cmp.holds (Counter.value l.initialCount pre (BlocksCut.counter 0)) n)
    (hown : ∀ j t, j < N → t < 128 →
      ownOf (genAgent j 0 t) X <+: k23Own3 N E j t ∨ k23Own3 N E j t <+: ownOf (genAgent j 0 t) X)
    (hr : r < N) {pre post : Trace}
    (tr : X = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre := by
  obtain ⟨⟨L, hL, -, len, -, mem⟩, -⟩ := hro
  have barrier : (BlocksCut.counter 0).IsBarrier := by simp [BlocksCut.counter, Counter.IsBarrier]
  have hev : BlocksCut.half Bool.true 0 (128 * N) 3 =
      .wait (BlocksCut.counter 0) .ge (2 * (128 * N)) .plain := by
    simp [BlocksCut.half]
  rw [hev] at tr
  obtain ⟨-, -, -, hn⟩ := (disc pre _ post tr _ barrier).2 .ge _ .plain L rfl hL
  simp only at hn
  rw [len] at hn
  have h2 : Trace.arrivals pre (genAgent r 0 tx) (BlocksCut.counter 0) = 2 :=
    (Nat.eq_of_mul_eq_mul_right (by omega : 0 < 128 * N) hn).symm
  intro j t hj ht y hy
  have lag := k23_noLag disc hheld barrier hL pre _ .ge _ .plain post tr (genAgent j 0 t) (mem j t hj ht)
  have hpX : ownOf (genAgent j 0 t) pre <+: ownOf (genAgent j 0 t) X := by
    rw [tr]
    simp only [ownOf, List.filter_append]
    exact List.prefix_append _ _
  have hp : ownOf (genAgent j 0 t) pre <+: k23Own3 N E j t ∨ k23Own3 N E j t <+: ownOf (genAgent j 0 t) pre := by
    rcases hown j t hj ht with h | h
    · exact .inl (hpX.trans h)
    · rcases Nat.le_total (ownOf (genAgent j 0 t) pre).length (k23Own3 N E j t).length with hl | hl
      · exact .inl (List.prefix_of_prefix_length_le hpX h hl)
      · exact .inr (List.prefix_of_prefix_length_le h hpX hl)
  have := k23_mid_of_arr3 hp (by rw [k23_arrivals_own]; omega) y hy
  exact (List.mem_filter.1 this).1

/-- CANDIDATE (round 25). **The `DD:70` rendezvous order for the generated launch, with no column
premise.** As `genK23_order70`, with `K23GrpNT`, `K23SegCol`, `K23GrpColR` and `K23MixIn` all
gone: in every run from `σ` with `K23NTIn` and the roster discipline of the whole trace
(`hdisc`), the `DD:70` return of thread `(r, tx)` of CTA 0 comes after every rank's `DD:66` and
`DD:68` stores and `DD:70` word release. `genK23_order70` is kept. Possibly vacuous (hdisc). Not
covered: `hdisc` for the CTAs `bx ≥ 1` (held for #2887). -/
theorem genK23_order70H (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hNE : N ≤ E)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hin : ∀ r tx, r < N → tx < 128 → K23NTIn N E r tx σ)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hdisc : RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    {r tx : Nat} (hr : r < N) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: post) :
    ∀ j t, j < N → t < 128 → ∀ y ∈ k23Mid N E j t, y ∈ pre :=
  k23_order70_3 hro hdisc (fun _ _ _ _ _ _ e => Run.waits_held run e (by intro p h; simp [BlocksCut.counter] at h))
    (fun j t hj ht => genK23_cta0_link3H plan env σ₀ hS hj ht hNE
      (fun _ _ hc _ _ y _ _ => genK23_segPre12_run plan env σ₀
        (by have := hS.2.1; unfold int32Limit; omega) hin hj ht hc y) run) hr tr

/-- CANDIDATE (round 25). **`genK23_order70H` at `N = 2`**: only the whole-trace discipline
`hdisc` remains. Possibly vacuous (hdisc). -/
theorem genK23_order70_N2H (e : Dist.Launch Unit) (σ₀ : DistState)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f)
    (hdisc : RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) f.trace)
    {r tx : Nat} (hr : r < 2) {pre post : Trace}
    (tr : f.trace = pre ++ (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * 2) 3) :: post) :
    ∀ j t, j < 2 → t < 128 → ∀ y ∈ k23Mid 2 2 j t, y ∈ pre :=
  genK23_order70H k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (by norm_num)
    (k23N2_roster_sat e σ₀) (fun r tx _ _ => (k23N2_inputs r tx).1) run hdisc hr tr

#axiomsClean genK23_uwalk_itersY3
#axiomsClean genK23_uwalk_lt_tlY3
#axiomsClean genK23_uwalk_geY3
#axiomsClean genK23_uwalk71_ltY3
#axiomsClean genK23_uwalk3Y3
#axiomsClean genK23_cta0_link3H
#axiomsClean genK23_segPre12_run
#axiomsClean k23Own3_prefix5
#axiomsClean k23_mid_of_arr3
#axiomsClean k23_order70_3
#axiomsClean genK23_order70H
#axiomsClean genK23_order70_N2H
#print axioms genK23_uwalk_itersY3
#print axioms genK23_uwalk_lt_tlY3
#print axioms genK23_uwalk_geY3
#print axioms genK23_uwalk71_ltY3
#print axioms genK23_uwalk3Y3
#print axioms genK23_cta0_link3H
#print axioms genK23_segPre12_run
#print axioms k23Own3_prefix5
#print axioms k23_mid_of_arr3
#print axioms k23_order70_3
#print axioms genK23_order70H
#print axioms genK23_order70_N2H


/-! ## Round 25: the code facts under `K23SegCol` (step 2, syntactic part)

`program_segment_cells` (#3001) bounds a segment's writes by the indexed stores and calls of the
remaining code at a frame that pins `P`, provided no statement of that code binds a name of `P`.
After the first segment (`occ0`, `factsL`, `tidL`, `DD:57`) the remaining code of every K23 cursor
comes from the `bx` branch `k23BrW`. Two facts of that code, by `decide`: no statement of it, at
any depth, binds `tx`, `rank`, `per_rank_buffer` or `per_expert_buffer`; and its only indexed store
into either column buffer is an update of `per_rank_buffer` (the `DD:75` prefix sum
`per_rank_buffer[i, tx] += per_rank_buffer[i - 1, tx]`). Not yet shown: the closure of
`NoPinBind` through the walk and the cuts (the replayed prefix of a unit iteration is rebuilt from
the frame, not taken from the code), and the run invariant `Pinned`. -/

/-- CANDIDATE (round 25). **The `bx` branch binds no pinned name**: for any pin list `P` whose
names are among `tx`, `rank`, `per_rank_buffer` and `per_expert_buffer`, no statement of
`k23BrW`, at any depth, binds a name of `P`. -/
theorem k23BrW_noPinBind {P : List (Name × Expr.Scalar)}
    (hP : ∀ x ∈ P, x.1 = `tx ∨ x.1 = `rank ∨ x.1 = `per_rank_buffer ∨ x.1 = `per_expert_buffer) :
    NoPinBind P (Statement.subsL [k23BrW]) := by
  have h : (Statement.subsL [k23BrW]).all (fun s => s.binders.all (fun n =>
      n != `tx && n != `rank && n != `per_rank_buffer && n != `per_expert_buffer)) = Bool.true := by
    decide +kernel
  intro s hs n hn v hv
  have h1 := List.all_eq_true.1 (List.all_eq_true.1 h s hs) n hn
  rcases hP _ hv with e | e | e | e <;> simp only at e <;> subst e <;> simp at h1

/-- CANDIDATE (round 25). **The column stores of the `bx` branch**: no statement of `k23BrW`, at
any depth, assigns an indexed cell of `per_rank_buffer` or `per_expert_buffer`, or updates one of
`per_expert_buffer`. So an indexed store of the code into a column buffer is an update of
`per_rank_buffer` (`DD:75`). -/
theorem k23BrW_colStoreAt {n : Name} {cs : List Index}
    (h : StoreAt (Statement.subsL [k23BrW]) n cs) (hn : n = `per_rank_buffer ∨ n = `per_expert_buffer) :
    n = `per_rank_buffer ∧ ∃ o x, Statement.update (.index n cs) o x ∈ Statement.subsL [k23BrW] := by
  have hc : (Statement.subsL [k23BrW]).all (fun s => match s with
      | .assign (.index m _) _ => !(m == `per_rank_buffer || m == `per_expert_buffer)
      | .update (.index m _) _ _ => !(m == `per_expert_buffer)
      | _ => Bool.true) = Bool.true := by
    decide +kernel
  rcases h with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · have := List.all_eq_true.1 hc _ hx
    rcases hn with rfl | rfl <;> simp at this
  · have := List.all_eq_true.1 hc _ hx
    rcases hn with rfl | rfl
    · exact ⟨rfl, o, x, hx⟩
    · simp at this

#axiomsClean k23BrW_noPinBind
#axiomsClean k23BrW_colStoreAt
#print axioms k23BrW_noPinBind
#print axioms k23BrW_colStoreAt


/-! ## Round 26: the pinned names are never bound again (`NoPinBind` along every run)

`NPB Ns l`: no statement of `l`, at any depth, binds or rebinds a name of `Ns` (`pinQ`: its
`binders` and its `Macro.rebinds`). It implies `NoPinBind P (subsL l)` for every pin list `P`
named in `Ns` (`npb_noPinBind`). The walk and the cuts keep it, restating the round 22 `NCL`
closure. The one new step is the replayed prefix `Rb` of a unit iteration, which `scopeStop`
rebuilds from the frame: **the frame lemma** (`walkL_npb`, second part) says the names a walk
of a loop body adds are names the body rebinds (`stmtFx_names`, #2804 P10), and the loop
variable is the loop's binder (`dynamic_binder`), so `Rb` binds none of `Ns` either. -/

/-- Round 26. `s` itself binds or rebinds a name of `Ns`. -/
def pinQ (Ns : List Name) (s : Statement) : Bool :=
  (s.binders ++ Macro.rebinds s).any fun n => decide (n ∈ Ns)

/-- Round 26. No statement of `l`, at any depth, binds or rebinds a name of `Ns`. -/
def NPB (Ns : List Name) (l : List Statement) : Prop :=
  Macro.anyNestedList (pinQ Ns) l = Bool.false

section
variable {Ns : List Name}

theorem npb_nil : NPB Ns [] := rfl

theorem npb_cons {s : Statement} {l : List Statement} :
    NPB Ns (s :: l) ↔ Macro.anyNested (pinQ Ns) s = Bool.false ∧ NPB Ns l := by
  simp only [NPB, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem npb_tail {s : Statement} {l : List Statement} (h : NPB Ns (s :: l)) : NPB Ns l :=
  (npb_cons.1 h).2

theorem npb_append : ∀ {l m : List Statement}, NPB Ns (l ++ m) ↔ NPB Ns l ∧ NPB Ns m
  | [], m => by simp [npb_nil]
  | s :: ss, m => by
    rw [List.cons_append, npb_cons, npb_cons, npb_append]
    exact and_assoc.symm

theorem pinQ_false {s : Statement} (h : pinQ Ns s = Bool.false) :
    ∀ n ∈ s.binders ++ Macro.rebinds s, n ∉ Ns :=
  fun n hn hm => List.any_eq_false.1 h n hn (decide_eq_true hm)

theorem pinQ_of {s : Statement} (h : ∀ n ∈ s.binders ++ Macro.rebinds s, n ∉ Ns) :
    pinQ Ns s = Bool.false :=
  List.any_eq_false.2 fun n hn hm => h n hn (of_decide_eq_true hm)

/-- Round 26. The names `l` rebinds are outside `Ns`. -/
theorem npb_rebinds : ∀ {l : List Statement}, NPB Ns l → ∀ n ∈ Macro.rebindsList l, n ∉ Ns
  | [], _, n, hn => by simp [Macro.rebindsList] at hn
  | s :: ss, h, n, hn => by
    obtain ⟨h1, h2⟩ := npb_cons.1 h
    simp only [Macro.rebindsList, List.mem_append] at hn
    rcases hn with hn | hn
    · exact pinQ_false (anyNested_false_self h1) n (List.mem_append_right _ hn)
    · exact npb_rebinds h2 n hn

mutual
theorem anyNested_subs {q : Statement → Bool} :
    ∀ (s : Statement), Macro.anyNested q s = Bool.false → ∀ t ∈ s.subs, q t = Bool.false
  | .branch c yes no, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons, List.mem_append] at ht
    rcases ht with rfl | ht | ht
    · exact h.1.1
    · exact anyNestedList_subsL yes h.1.2 t ht
    · exact anyNestedList_subsL no h.2 t ht
  | .loop bs it args body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedList_subsL body h.2 t ht
  | .kernel g bs body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedList_subsL body h.2 t ht
  | .role n body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedList_subsL body h.2 t ht
  | .whileLoop c body, h, t, ht => by
    simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
    simp only [Statement.subs, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h.1
    · exact anyNestedList_subsL body h.2 t ht
  | .assign .., h, t, ht | .annotate .., h, t, ht | .update .., h, t, ht | .invoke .., h, t, ht
  | .ret .., h, t, ht | .assertStatic .., h, t, ht | .breakLoop, h, t, ht
  | .continueLoop, h, t, ht => by
    simp only [Statement.subs, List.mem_singleton] at ht
    subst ht
    exact h

theorem anyNestedList_subsL {q : Statement → Bool} :
    ∀ (l : List Statement), Macro.anyNestedList q l = Bool.false → ∀ t ∈ Statement.subsL l, q t = Bool.false
  | [], _, t, ht => by simp [Statement.subsL] at ht
  | s :: ss, h, t, ht => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [Statement.subsL, List.mem_append] at ht
    rcases ht with ht | ht
    · exact anyNested_subs s h.1 t ht
    · exact anyNestedList_subsL ss h.2 t ht
end

/-- CANDIDATE (round 26). `NPB` gives the premise `NoPinBind` of `program_segment_cells`. -/
theorem npb_noPinBind {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ Ns) {l : List Statement}
    (h : NPB Ns l) : NoPinBind P (Statement.subsL l) := by
  intro s hs n hn v hv
  exact pinQ_false (anyNestedList_subsL l h s hs) n (List.mem_append_left _ hn) (hP _ hv)

theorem npb_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested (pinQ Ns) (Unroll.unit i v B) = Bool.false ↔ i ∉ Ns ∧ NPB Ns B := by
  have hb : (Unroll.unit i v B).binders = [i] := by
    show (match (Unroll.unit i v B).loopForm with
      | .ok l => l.ranges.map (·.binder) | .error _ => []) = [i]
    rw [Unroll.unit_loopForm]; rfl
  have hr : Macro.rebinds (Unroll.unit i v B) = [i] ++ Macro.rebindsList B := by
    simp [Unroll.unit, Macro.rebinds, Params.argumentsCoords, Params.valueCoords]
  have e : Macro.anyNested (pinQ Ns) (Unroll.unit i v B) =
      (pinQ Ns (Unroll.unit i v B) || Macro.anyNestedList (pinQ Ns) B) := rfl
  rw [e, Bool.or_eq_false_iff]
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨pinQ_false h1 i (by rw [hb]; simp), h2⟩
  · rintro ⟨hi, hB⟩
    refine ⟨pinQ_of fun n hn => ?_, hB⟩
    rw [hb, hr] at hn
    simp only [List.mem_append, List.mem_singleton] at hn
    rcases hn with rfl | rfl | hn
    · exact hi
    · exact hi
    · exact npb_rebinds hB n hn

theorem npb_units {i : Name} {B : List Statement} (hi : i ∉ Ns) (hB : NPB Ns B) :
    ∀ vs, NPB Ns (Unroll.units i B vs)
  | [] => npb_nil
  | v :: vs => show NPB Ns (Unroll.unit i v B :: Unroll.units i B vs) from
      npb_cons.2 ⟨npb_unit.2 ⟨hi, hB⟩, npb_units hi hB vs⟩

theorem npb_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested (pinQ Ns) (.branch c yes no) = Bool.false) : NPB Ns yes ∧ NPB Ns no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem npb_dynamic {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamic? signals s = some (l, i, B))
    (hs : Macro.anyNested (pinQ Ns) s = Bool.false) : NPB Ns B ∧ i ∉ Ns := by
  refine ⟨?_, pinQ_false (anyNested_false_self hs) i
    (List.mem_append_left _ (Unroll.dynamic_binder h))⟩
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamic?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamic?] at h

theorem npb_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NPB Ns l → NPB Ns (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact npb_dropWhile p (npb_tail h)
    · exact h

/-- Round 26. A replayed binding prefix binds only the names it replays. -/
theorem npb_mapM {g : Name × Expr.Scalar → Option Statement}
    (hg : ∀ x s, g x = some s → x.1 ∉ Ns → Macro.anyNested (pinQ Ns) s = Bool.false) :
    ∀ (Y : List (Name × Expr.Scalar)) (Rb : List Statement), Y.mapM g = some Rb →
      (∀ x ∈ Y, x.1 ∉ Ns) → NPB Ns Rb
  | [], Rb, h, _ => by
    simp only [List.mapM_nil, pure, Option.some.injEq] at h
    subst h; exact npb_nil
  | y :: Y, Rb, h, hY => by
    simp only [List.mapM_cons] at h
    cases hy : g y with
    | none => simp [hy] at h
    | some b =>
      cases hr : List.mapM g Y with
      | none => simp [hy, hr] at h
      | some bs =>
        simp only [hy, hr, bind, Option.bind, pure, Option.some.injEq] at h
        subst h
        exact npb_cons.2 ⟨hg y b hy (hY y (by simp)), npb_mapM hg Y bs hr fun x hx => hY x (by simp [hx])⟩

theorem npb_replay {X : List (Name × Expr.Scalar)} {Rb : List Statement}
    (h : Unroll.replay? X = some Rb) (hX : ∀ x ∈ X, x.1 ∉ Ns) : NPB Ns Rb := by
  unfold Unroll.replay? at h
  refine npb_mapM ?_ X.reverse Rb h fun x hx => hX x (List.mem_reverse.1 hx)
  rintro ⟨n, w⟩ s hs hn
  cases w <;> simp only [reduceCtorEq, Option.some.injEq] at hs
  all_goals subst hs
  all_goals
    show pinQ Ns _ = Bool.false
    refine pinQ_of fun m hm => ?_
    simp only [Statement.binders, Macro.rebinds, Params.placeCoords, Params.valueCoords,
      Params.argumentsCoords, List.mem_append, List.mem_singleton, List.append_nil] at hm
  all_goals first
    | (rcases hm with rfl | rfl <;> exact hn)
    | (split at hm <;> simp [Params.valueCoords] at hm <;> (subst hm; exact hn))

/-- Round 26. A `scopeStop` continuation is the replay of the scope's new names, then the rest. -/
theorem scopeStop_replay {ctx : Worker} {i : Name} {v : Nat} {h g : Expr.Frame}
    {r B : List Statement} (hs : Unroll.scopeStop ctx i v h g r = .ok B) :
    ∃ Rb, Unroll.replay? (g.names.take (g.names.length - (h.names.length + 1))) = some Rb ∧
      B = Rb ++ r := by
  unfold Unroll.scopeStop at hs
  split at hs
  · rename_i Rb hRb
    refine ⟨Rb, hRb, ?_⟩
    split at hs
    · split at hs
      · split at hs
        · cases hs; rfl
        · cases hs
      · cases hs
    · cases hs
  · cases hs

end

/-! ### The frame lemma and one walk -/

/-- Round 26. A walk of `l` leaves statements with no binding of `Ns`, and the names it adds are
names `l` rebinds. -/
def WalkNPB (Ns : List Name) (l : List Statement) (W : Walk) : Prop :=
  ∀ f g r, W.run f = .ok (g, r) → NPB Ns r ∧ NamesFrom (Macro.rebindsList l) f g

section
variable {Ns : List Name}

theorem dynK_npb {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkNPB Ns after K)
    (hB : WalkNPB Ns B Wb) (hBc : NPB Ns B) (hA : NPB Ns after) (hi : i ∉ Ns) :
    ∀ vs, WalkNPB Ns after (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    obtain ⟨h0, hn0⟩ := hB _ _ _ hgr
    cases r0 with
    | nil =>
      have hk' : (Unroll.dynK ctx signals chk i B Wb after K vs).run { f with memory := g0.memory } =
          .ok (g, r) := hk
      obtain ⟨h1, h2⟩ := dynK_npb hK hB hBc hA hi vs _ _ _ hk'
      exact ⟨h1, h2⟩
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, hRb, rfl⟩ := scopeStop_replay hB'
        obtain ⟨bs, hbs, hbsN⟩ := hn0
        have e1 : g0.names.take (g0.names.length - (f.names.length + 1)) = bs := by
          rw [hbs]; simp [Unroll.enter]
        have hRb' : Unroll.replay? bs = some Rb := by rw [← e1]; exact hRb
        refine ⟨npb_cons.2 ⟨npb_unit.2 ⟨hi, npb_append.2 ⟨npb_replay hRb'
          (fun x hx => npb_rebinds hBc _ (hbsN x hx)), h0⟩⟩,
          npb_append.2 ⟨npb_units hi hBc vs, hA⟩⟩, NamesFrom.refl rfl⟩
      · cases hk

/-- Round 26. A top-level statement the walk runs in its segment (no stop, no unrolled loop,
no branch). The start code binds `tx` and `rank` in such statements before the `bx` branch. -/
def plainTop (signals : List Name) (s : Statement) : Bool :=
  !Unroll.stop signals s && (Unroll.dynamic? signals s).isNone &&
    (match s with | .branch .. => Bool.false | _ => Bool.true)

theorem npb_drop_of {signals : List Name} {l : List Statement} (h : NPB Ns l) :
    NPB Ns (l.dropWhile (plainTop signals)) := npb_dropWhile _ h

theorem drop_cons_neg {signals : List Name} {s : Statement} {l : List Statement}
    (h : plainTop signals s = Bool.false) : (s :: l).dropWhile (plainTop signals) = s :: l := by
  simp [List.dropWhile, h]

/-- CANDIDATE (round 26). **The frame lemma, and `NPB` through the walk of a statement list**:
a walk of `l` leaves statements with no binding of `Ns` if `l` has none, and the names it adds
to the frame are names `l` rebinds. In particular the names a walk of a loop body adds are
names the body rebinds, so the replayed prefix of a unit-iteration stop binds none of `Ns`. -/
theorem walkL_npb (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, (NPB Ns (after.dropWhile (plainTop signals)) → WalkNPB Ns after K) →
      NPB Ns ((l ++ after).dropWhile (plainTop signals)) →
        WalkNPB Ns (l ++ after) (Unroll.walkL ctx signals chk l after K lib) :=
  Unroll.walkL_rec ctx signals chk lib
    (fun W l => NPB Ns (l.dropWhile (plainTop signals)) → WalkNPB Ns l W)
    (fun s after hs hN' f g r h => by
      obtain ⟨-, -, he⟩ := Walk.map_ok h
      cases he
      rw [drop_cons_neg (by simp [plainTop, hs])] at hN'
      exact ⟨hN', NamesFrom.refl rfl⟩)
    (fun e _ _ f g r h => by cases h)
    (fun s after K hK hN' f g r h => by
      obtain ⟨f1, h1, h2⟩ := Expr.bind_ok h
      have hA : NPB Ns (after.dropWhile (plainTop signals)) := by
        cases hp : plainTop signals s
        · rw [drop_cons_neg hp] at hN'
          exact npb_drop_of (npb_tail hN')
        · simpa [List.dropWhile, hp] using hN'
      obtain ⟨hr, hn⟩ := hK hA f1 g r h2
      exact ⟨hr, ((stmtFx_names ctx lib s f f1 h1).mono fun n hn => by
        simp [Macro.rebindsList, hn]).trans (hn.mono fun n hn => by simp [Macro.rebindsList, hn])⟩)
    (fun c yes no after K k hb hv hP hN' f g r h => by
      obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        rw [drop_cons_neg (by simp [plainTop])] at hN'
        obtain ⟨h1, h2⟩ := npb_cons.1 hN'
        obtain ⟨hy, hn⟩ := npb_branch h1
        have ha : NPB Ns (if b then yes else no) := by cases b <;> simpa
        obtain ⟨hr, hnm⟩ := hP b (npb_drop_of (npb_append.2 ⟨ha, h2⟩)) f g r hk
        exact ⟨hr, hnm.mono (Leaves.rebindsList (.arm (c := c) b (.refl _)))⟩
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk)
    (fun s after K l i B hd hK hB hN' f g r h => by
      obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      rw [drop_cons_neg (by simp [plainTop, hd])] at hN'
      obtain ⟨h1, h2⟩ := npb_cons.1 hN'
      obtain ⟨hBc, hi⟩ := npb_dynamic hd h1
      obtain ⟨hr, hn⟩ := dynK_npb (hK (npb_drop_of h2)) (hB (npb_drop_of hBc)) hBc h2 hi vs f g r hk
      exact ⟨hr, hn.mono fun n hn => by simp [Macro.rebindsList, hn]⟩)
    (fun _ f g r h => by
      obtain ⟨-, -, he⟩ := Walk.map_ok h
      cases he
      exact ⟨npb_nil, NamesFrom.refl rfl⟩)

theorem rest_drop {signals : List Name} : ∀ l : List Statement,
    l.dropWhile (fun s => !Cursor.site signals s) =
      (l.dropWhile (plainTop signals)).dropWhile (fun s => !Cursor.site signals s)
  | [] => rfl
  | s :: ss => by
    cases hp : plainTop signals s
    · rw [drop_cons_neg hp]
    · have hs : Cursor.site signals s = Bool.false := by
        simp only [plainTop, Unroll.stop, Bool.and_eq_true, Bool.not_eq_true'] at hp
        exact (Bool.or_eq_false_iff.1 hp.1.1).1
      simp only [List.dropWhile, hp, hs, Bool.not_false]
      exact rest_drop ss

/-- CANDIDATE (round 26). **A walk keeps `NPB`**: the statements a walk of `p` leaves bind no
name of `Ns` if `p.todo` binds none. -/
theorem walk_npb {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NPB Ns (p.todo.dropWhile (plainTop p.signals))) :
    ∀ f g r, (Unroll.walk ctx layout p lib).run f = .ok (g, r) → NPB Ns r := by
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    have hw := walkL_npb (Ns := Ns) ctx p.signals (Unroll.check ctx layout p) lib p.todo []
      (Walk.leaf (Unroll.check ctx layout p []) []) (fun _ f g r h => by
        obtain ⟨-, -, he⟩ := Walk.map_ok h
        cases he
        exact ⟨npb_nil, NamesFrom.refl rfl⟩)
      (by simpa using hN)
    exact (hw f0 g r h1).1
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [show p.rest = (p.todo.dropWhile (plainTop p.signals)).dropWhile (fun s => !Cursor.site p.signals s)
      from rest_drop p.todo] 
    exact npb_dropWhile _ hN

end

/-! ### One cut keeps `NPB` (restating the round 22 `NCL` cuts) -/

section
variable {Ns : List Name}

theorem coords_of_arg {args : List Argument} {v : Value}
    (h : Argument.pos v ∈ args ∨ ∃ k, Argument.keyword k v ∈ args) :
    ∀ n ∈ Params.valueCoords v, n ∈ Params.argumentsCoords args := by
  induction args with
  | nil => rcases h with h | ⟨k, h⟩ <;> simp at h
  | cons a as ih =>
    intro n hn
    cases a with
    | pos w =>
      simp only [Params.argumentsCoords, List.mem_append]
      rcases h with h | ⟨k, h⟩
      · rcases List.mem_cons.1 h with e | h
        · cases e; exact .inl hn
        · exact .inr (ih (.inl h) n hn)
      · rcases List.mem_cons.1 h with e | h
        · cases e
        · exact .inr (ih (.inr ⟨k, h⟩) n hn)
    | keyword k' w =>
      simp only [Params.argumentsCoords, List.mem_append]
      rcases h with h | ⟨k, h⟩
      · rcases List.mem_cons.1 h with e | h
        · cases e
        · exact .inr (ih (.inl h) n hn)
      · rcases List.mem_cons.1 h with e | h
        · cases e; exact .inl hn
        · exact .inr (ih (.inr ⟨k, h⟩) n hn)

theorem resolveSt_npb {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NPB Ns q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

/-- Round 26. The `T.ld` continuation assigns the loaded literal to the cut's own target, whose
index coordinates the cut statement rebinds. -/
theorem resolveLd_npb {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hN : NPB Ns (s :: q.todo))
    (hs : ∀ m ∈ Params.argumentsCoords args, m ∈ Macro.rebinds s) (h : q.resolveLd a args = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  obtain ⟨h1, tl⟩ := npb_cons.1 hN
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine npb_cons.2 ⟨?_, tl⟩
  show pinQ Ns (.assign (.index dn cs) (MemCut.literal i)) = Bool.false
  have hl0 : Params.valueCoords (MemCut.literal i) = [] := by unfold MemCut.literal; split <;> rfl
  refine pinQ_of fun m hm => ?_
  simp only [Statement.binders, Macro.rebinds, Params.placeCoords, hl0, List.nil_append,
    List.append_nil] at hm
  exact pinQ_false (anyNested_false_self h1) m (List.mem_append_right _
    (hs m (coords_of_arg (scaleArg_mem hv) m (by simpa [Params.valueCoords] using hm))))

theorem resolveWait_npb {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NPB Ns q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_npb {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NPB Ns (s :: q.todo)) (tl : NPB Ns q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NPB Ns (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_npb {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NPB Ns (s :: q.todo)) (tl : NPB Ns q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NPB Ns (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_npb {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NPB Ns (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := npb_cons.1 hN
  refine npb_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := npb_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NPB Ns body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using npb_nil
    · simpa using npb_append.2 ⟨hb, npb_cons.2 ⟨h1, npb_nil⟩⟩

/-- CANDIDATE (round 26). **One cut keeps `NPB`**: every continuation of a cut at a site `s`
binds no name of `Ns` if `s` and the rest bind none. The `T.atom_add` and `T.put_warp` arms are
excluded by `NCL`, which holds at every reachable cursor (`genK23_reach_clean`). -/
theorem resolveCut_npb {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NPB Ns (s :: q.todo)) (hC : NCL (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  have tl := npb_tail hN
  have hs := nc_head (ncl_cons.1 hC).1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_npb hN hg
    | with_reducible exact resolveSt_npb tl h
    | exact resolveLd_npb hN (fun m hm => by simpa [Macro.rebinds] using hm) h
    | with_reducible exact resolveWait_npb tl h
    | with_reducible exact resolveBlockBarrier_npb hN tl h
    | with_reducible exact resolveRendezvous_npb hN tl h
    | cases h

theorem cutAfter_npb {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NPB Ns p.todo) (hC : NCL p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_npb ?_ ?_ h
    · rw [Cursor.todo_split] at hN
      have h2 := (npb_append.1 hN).2
      rw [hr] at h2
      exact h2
    · rw [Cursor.todo_split] at hC
      have h2 := (ncl_append.1 hC).2
      rw [hr] at h2
      exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact npb_nil) (Cursor.emitActions_todo _ ops)

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 26). **One cut of the walk keeps `NPB`**, also a unit iteration's: its
replayed prefix is the cursor's own. -/
theorem cutIn_npb {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NPB Ns p.todo) (hC : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NPB Ns q'.todo) n := by
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN hC
      obtain ⟨h1, hss⟩ := npb_cons.1 hN
      obtain ⟨hi, hb⟩ := npb_unit.1 h1
      have hs : NPB Ns (t :: S) := (npb_append.1 hb).2
      have hRb : NPB Ns Rb := (npb_append.1 hb).1
      obtain ⟨c1, -⟩ := ncl_cons.1 hC
      rw [ncl_unit] at c1
      have hsC : NCL (t :: S) := (ncl_append.1 c1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc := resolveCut_npb (q := Cursor.start g S p.signals) hs hsC h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact npb_cons.2 ⟨npb_unit.2 ⟨hi, npb_append.2 ⟨hRb, hct⟩⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_npb hN hC h
  · exact cutAfter_npb hN hC h

/-- CANDIDATE (round 26). **One program step keeps `NPB`** at a cursor with `NCL`
(`walk_npb`, `cutIn_npb`): if the cursor's code after its plain prefix binds no name of `Ns`,
no continuation's code does. -/
theorem genK23_next_npb (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NPB Ns (p.todo.dropWhile (plainTop p.signals))) (hc : NCL p.todo) :
    Cursor.Conts (fun q => NPB Ns q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc' : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_npb (walk_npb _ p hi (p.frame σ) fr.1 fr.2 hr)
        (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr) hc'
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

end

/-! ### `NPB` along every run -/

/-- Round 26. The pinned names of the column frame: the thread index, the rank and the two
column buffers. -/
def k23Pins : List Name := [`tx, `rank, `per_rank_buffer, `per_expert_buffer]

/-- CANDIDATE (round 26). **The start code after its plain prefix binds no pinned name** (by
`decide`): the walk runs `occ0`, the lowered facts (which bind `rank`), `DD:56` (which binds
`tx`) and `DD:57` in the first segment, and no statement of the `bx` branch binds or rebinds a
pinned name. -/
theorem k23Start_npb (N E C A T r tx : Nat) :
    NPB k23Pins ((k23StartTodo N E C A T r tx).dropWhile (plainTop [])) := by
  have e : Macro.anyNestedList (pinQ k23Pins) ((k23StartTodo N E C A T r tx).dropWhile (plainTop [])) =
      Macro.anyNestedList (pinQ k23Pins) ((k23StartTodo 0 0 0 0 0 0 0).dropWhile (plainTop [])) := rfl
  unfold NPB
  rw [e]
  decide +kernel

/-- Round 26. `NPB` at a reachable program state: after the plain prefix at a ready cursor, and
in full at every continuation of a waiting group. -/
def K23CurNPB : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NPB k23Pins (p.todo.dropWhile (plainTop p.signals))
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NPB k23Pins p.todo

/-- CANDIDATE (round 26). **No pinned name is bound again along any run**: at every reachable
state of every thread of every CTA, the code after the plain prefix of a ready cursor, and the
whole code of every continuation of a waiting group, binds and rebinds none of `tx`, `rank`,
`per_rank_buffer` and `per_expert_buffer`. No premise but the size bound. -/
theorem genK23_reach_npb (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurNPB c := by
  induction h with
  | start h =>
    intro p hp
    subst hp
    obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
    exact k23Start_npb N E C A T r tx
  | @next pc σ c hpc hc ih =>
    have hC := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_npb plan N E C T r bx tx σ (ih p rfl) (hC p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => npb_drop_of (ih _ _ hp)

/-- CANDIDATE (round 26). **The `NoPinBind` premise of `program_segment_cells` at every
continuation**: every cursor a reachable waiting group continues with satisfies `NoPinBind P` on
its whole code, for every pin list `P` named among the pinned names. -/
theorem genK23_cont_noPinBind (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) (vs : List (Option VeriTile.Triton.MemCell))
    {p : Cursor} (hp : k vs = .ok p) : NoPinBind P (Statement.subsL p.todo) :=
  npb_noPinBind hP (genK23_reach_npb plan env σ₀ hN hr hbx htx hreach vs p hp)

/-- CANDIDATE (round 26). **The segment cells at every continuation**, with the pin premise
named (`hpin`, the `Pinned` invariant, not yet discharged): every write of the segment a
continuation cursor runs is a non-global cell, the cell of an indexed store of its code at a
frame pinning `P`, or a write of a call of its code at such a frame (`program_segment_cells`,
#3001). -/
theorem genK23_cont_cells (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) (vs : List (Option VeriTile.Triton.MemCell))
    {p : Cursor} (hp : k vs = .ok p) (hpin : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v)
    (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOf (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) P (Statement.subsL p.todo) := by
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact Unroll.program_segment_cells _ p hpin (genK23_cont_noPinBind plan env σ₀ hN hr hbx htx hreach hP vs hp) σ

#axiomsClean npb_noPinBind
#axiomsClean walkL_npb
#axiomsClean walk_npb
#axiomsClean cutIn_npb
#axiomsClean genK23_next_npb
#axiomsClean k23Start_npb
#axiomsClean genK23_reach_npb
#axiomsClean genK23_cont_noPinBind
#axiomsClean genK23_cont_cells
#print axioms npb_noPinBind
#print axioms walkL_npb
#print axioms walk_npb
#print axioms cutIn_npb
#print axioms genK23_next_npb
#print axioms k23Start_npb
#print axioms genK23_reach_npb
#print axioms genK23_cont_noPinBind
#print axioms genK23_cont_cells


/-! ## Round 27: the pinned names keep their bindings along every run (`Pinned`)

Every continuation of a cut keeps the cursor's terminal and the binding of every pinned name
(`KeepPin`): the store, load, wait and guard arms keep the names, the barrier and rendezvous arms
put only a phase or words binding in front (reserved names, none of them pinned), and a unit
iteration's exit restores the walk's frame (`exitTo`). With `walk_pin` and `NPB` this gives the
run invariant `Pinned` at every continuation (`genK23_reach_pin`), so the `hpin` premise of
`genK23_cont_cells` holds for the pin list `k23P` of the thread (`genK23_cont_cellsP`). -/

/-- Round 27. `q'` keeps `q`'s terminal and the binding of every pinned name. -/
def KeepPin (q q' : Cursor) : Prop :=
  q'.terminal = q.terminal ∧ ∀ m ∈ k23Pins, q'.names.lookup m = q.names.lookup m

theorem keepPin_refl (q : Cursor) : KeepPin q q := ⟨rfl, fun _ _ => rfl⟩

/-- Round 27. No pinned name is a reserved phase or words name. -/
theorem pin_beq {m : Name} (hm : m ∈ k23Pins) (n : Name) :
    (m == SyncCut.phaseName) = Bool.false ∧ (m == BlocksCut.phaseName n) = Bool.false ∧
      (m == BlocksCut.wordsName n) = Bool.false := by
  simp only [k23Pins, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl <;>
    simp [SyncCut.phaseName, BlocksCut.phaseName, BlocksCut.wordsName]

theorem guardCut_pin {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (KeepPin q) n := by
  obtain ⟨-, c, yes, no, -, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  exact ⟨rfl, fun _ _ => rfl⟩

theorem resolveLd_pin {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveLd a args = .ok n) : Cursor.Conts (KeepPin q) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, -, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨-, -, -, -, rfl⟩ := hk vs x hx
  exact ⟨rfl, fun _ _ => rfl⟩

theorem resolveBlockBarrier_pin {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (h : q.resolveBlockBarrier s a = .ok n) :
    Cursor.Conts (KeepPin q) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  refine ⟨rfl, fun m hm => ?_⟩
  show List.lookup m ((SyncCut.phaseName, _) :: q.names) = _
  simp only [List.lookup, (pin_beq hm `x).1]

theorem resolveRendezvous_pin {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (h : q.resolveRendezvous s a release m = .ok n) :
    Cursor.Conts (KeepPin q) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    refine ⟨rfl, fun k hk => ?_⟩
    show List.lookup k ((BlocksCut.wordsName m, _) :: q.names) = _
    simp only [List.lookup, (pin_beq hk m).2.2]
  · intro vs y hy
    cases hy
    refine ⟨rfl, fun k hk => ?_⟩
    show List.lookup k ((BlocksCut.wordsName m, _) :: (BlocksCut.phaseName m, _) :: q.names) = _
    simp only [List.lookup, (pin_beq hk m).2.2, (pin_beq hk m).2.1]

/-- CANDIDATE (round 27). **One cut keeps the pinned bindings**: every continuation of a cut at a
`namesCut` site keeps the cursor's terminal and the binding of every pinned name. -/
theorem resolveCut_pin {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hs : s.namesCut = Bool.true) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (KeepPin q) n := by
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_pin hg
    | with_reducible exact conts_mono' (fun x hx => by subst hx; exact keepPin_refl _) (Cursor.resolveSt_keeps h)
    | with_reducible exact resolveLd_pin h
    | with_reducible exact conts_mono' (fun x hx => by subst hx; exact keepPin_refl _) (Cursor.resolveWait_keeps h)
    | with_reducible exact resolveBlockBarrier_pin h
    | with_reducible exact resolveRendezvous_pin h
    | cases h

theorem rest_namesCut {p : Cursor} (hC : NCL p.todo) :
    ∀ s ss, p.rest = s :: ss → s.namesCut = Bool.true := by
  intro s ss hs
  have h3 : NCL p.rest := ncl_dropWhile (fun s => !Cursor.site p.signals s) hC
  rw [hs] at h3
  exact nc_head (ncl_cons.1 h3).1

/-- Round 27. A continuation with no terminal whose pinned names are bound as in the frame `f`. -/
def PinCont (f : Expr.Frame) (q : Cursor) : Prop :=
  q.terminal = none ∧ ∀ m ∈ k23Pins, q.names.lookup m = f.names.lookup m

theorem cutAfter_pin {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)} (hT : p.terminal = none) (hC : NCL p.todo)
    (h : p.cutAfter ctx layout f = .ok n) : Cursor.Conts (PinCont f) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    exact conts_mono' (fun x hx => ⟨hx.1, hx.2⟩) (resolveCut_pin (rest_namesCut hC s ss hr) h)
  · cases h
  · rename_i hterm _
    rw [hT] at hterm
    cases hterm

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
/-- CANDIDATE (round 27). **One cut of the walk keeps the pinned bindings of its frame**, also a
unit iteration's, whose exit restores the frame (`exitTo`). -/
theorem cutIn_pin {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hT : p.terminal = none) (hC : NCL p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (PinCont f) n := by
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hC
      obtain ⟨c1, -⟩ := ncl_cons.1 hC
      rw [ncl_unit] at c1
      have hsC : NCL (t :: S) := (ncl_append.1 c1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc := resolveCut_pin (q := Cursor.start g S p.signals) (nc_head (ncl_cons.1 hsC).1) h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact ⟨hct.1, fun _ _ => rfl⟩
            · cases hx
        · cases h
    · exact cutAfter_pin hT hC h
  · exact cutAfter_pin hT hC h

/-! ### The walk: the start segment's frame and every later walk -/

/-- Round 27. The two column buffers as the start frame binds them on rank `r`. -/
def k23Pb (N E r : Nat) : List (Name × Expr.Scalar) :=
  [(`per_rank_buffer, .region (view r "per_rank_buffer" [N, N])),
   (`per_expert_buffer, .region (view r "per_expert_buffer" [N, E / N]))]

/-- Round 27. **The pin list of thread `tx` on rank `r`**: the thread index, the rank and the two
column buffers, with their values. -/
def k23P (N E r tx : Nat) : List (Name × Expr.Scalar) :=
  (`tx, .integer (tx : Int)) :: (`rank, .integer (r : Int)) :: k23Pb N E r

theorem k23P_names (N E r tx : Nat) : ∀ x ∈ k23P N E r tx, x.1 ∈ k23Pins := by
  intro x hx
  simp only [k23P, k23Pb, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl <;> simp [k23Pins]

theorem pinned_of_cont {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) {f : Expr.Frame}
    (hf : Pinned P f) {q : Cursor} (hq : PinCont f q) : ∀ n v, (n, v) ∈ P → q.names.lookup n = some v :=
  fun n v h => (hq.2 n (hP _ h)).trans (hf n v h)

/-- Round 27. Statements that bind no pinned name keep `Pinned`. -/
theorem stmtsFx_pinKeep {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} :
    ∀ (l : List Statement), NoPinBind P (Statement.subsL l) → ∀ f g, Pinned P f →
      (stmtsFx ctx l lib).run f = .ok g → Pinned P g
  | [], _, f, g, hf, h => by cases h; exact hf
  | s :: ss, hA, f, g, hf, h => by
    obtain ⟨f1, h1, h2⟩ := Expr.bind_ok h
    have hA' : NoPinBind P (Statement.subsL ss) := fun t ht => hA t (by simp [Statement.subsL, ht])
    exact stmtsFx_pinKeep ss hA' f1 g ((stmtFx_pin (ctx := ctx) (lib := lib) hA s
      (fun t ht => by simp [Statement.subsL, ht])).keeps f f1 hf h1) h2

/-- Round 27. An int32 literal assignment to a name outside `P` pins it in front of `P`. -/
theorem pin_intro {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {f g : Expr.Frame}
    {n : Name} {i : Nat} (hf : Pinned P f) (hn : ∀ x ∈ P, (x.1 == n) = Bool.false)
    (h : (stmtsFx ctx [.assign (.variable n) (.integer i)] lib).run f = .ok g) :
    Pinned ((n, .integer (i : Int)) :: P) g := by
  obtain ⟨g1, h1, h2⟩ := Expr.bind_ok h
  have e : g1 = g := by cases h2; rfl
  subst e
  have hs : Expr.step f (.assign (.variable n) (.integer i)) = .ok g1 := h1
  intro m v hm
  rcases List.mem_cons.1 hm with e | hm
  · cases e; exact step_int_lookup hs
  · show g1.names.lookup m = some v
    rw [step_var_lookup hs (hn _ hm)]; exact hf m v hm

theorem walkL_appendU (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ (l m after : List Statement) (K : Walk),
      Unroll.walkL ctx signals chk (l ++ m) after K lib =
        Unroll.walkL ctx signals chk l (m ++ after) (Unroll.walkL ctx signals chk m after K lib) lib
  | [], m, after, K => by simp only [List.nil_append, Unroll.walkL]
  | s :: ss, m, after, K => by
    simp only [List.cons_append, Unroll.walkL, walkL_appendU ctx signals chk lib ss m after K,
      List.append_assoc]

theorem walkS_plain_run {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} {s : Statement}
    {after : List Statement} {K : Walk} {f : Expr.Frame} {fr : Expr.Frame × List Statement}
    (h : plainTop signals s = Bool.true) (hr : (Unroll.walkS ctx signals chk s after K lib).run f = .ok fr) :
    ∃ f1, (stmtFx ctx s lib).run f = .ok f1 ∧ K.run f1 = .ok fr := by
  simp only [plainTop, Bool.and_eq_true, Bool.not_eq_true', Option.isNone_iff_eq_none] at h
  cases s
  case branch => simp at h
  all_goals
    simp only [Unroll.walkS, Unroll.plain, h.1.1, h.1.2, Bool.false_eq_true, if_false] at hr
    split at hr
    · cases hr
    · exact Expr.bind_ok hr

/-- Round 27. A walk over a plain prefix runs the prefix, then walks on. -/
theorem walkL_plain_run {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {lib : Ops.Library} :
    ∀ (l after : List Statement) (K : Walk) (f : Expr.Frame) (fr : Expr.Frame × List Statement),
      l.all (plainTop signals) = Bool.true → (Unroll.walkL ctx signals chk l after K lib).run f = .ok fr →
        ∃ f1, (stmtsFx ctx l lib).run f = .ok f1 ∧ K.run f1 = .ok fr
  | [], after, K, f, fr, _, h => ⟨f, rfl, h⟩
  | s :: ss, after, K, f, fr, hl, h => by
    simp only [List.all_cons, Bool.and_eq_true] at hl
    simp only [Unroll.walkL] at h
    obtain ⟨f1, h1, h2⟩ := walkS_plain_run hl.1 h
    obtain ⟨f2, h3, h4⟩ := walkL_plain_run ss after K f1 fr hl.2 h2
    refine ⟨f2, ?_, h4⟩
    show (stmtFx ctx s lib).run f >>= (stmtsFx ctx ss lib).run = _
    rw [h1]; exact h3

/-- Round 27. The launch facts before `rank`, with `occ0` in front. -/
def k23F1 (N E C A T : Nat) : List Statement :=
  occ0 :: ([.assign (.variable `num_ranks) (.integer N), .assign (.variable `num_experts) (.integer E),
   .assign (.variable `num_channels) (.integer C), .assign (.variable `expert_alignment) (.integer A)] ++
  factoryFacts T)

/-- Round 27. The lowered `rank` fact. -/
def rankL (r : Nat) : Statement := .assign (.variable `rank) (.integer r)

/-- Round 27. The launch facts after `rank`. -/
def k23F2 (N : Nat) : List Statement :=
  [SyncCut.declareThreads 128, MemCut.declareRanks N, MemCut.declareDeepEP] ++
  BlocksCut.declare `barrier_signal 0 (128 * N)

theorem k23Pre_eq (N E C A T r tx : Nat) :
    ((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW] =
      (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))) ++
        [k23BrW] := by
  simp [factsL, k23F1, k23F2, rankL]

theorem k23Pre_npb (N E C A T : Nat) :
    NPB k23Pins (k23F1 N E C A T) ∧ NPB k23Pins (k23F2 N) ∧ NPB k23Pins [lanes] := by
  have e1 : Macro.anyNestedList (pinQ k23Pins) (k23F1 N E C A T) =
      Macro.anyNestedList (pinQ k23Pins) (k23F1 0 0 0 0 0) := rfl
  have e2 : Macro.anyNestedList (pinQ k23Pins) (k23F2 N) = Macro.anyNestedList (pinQ k23Pins) (k23F2 0) := rfl
  refine ⟨?_, ?_, ?_⟩ <;> unfold NPB
  · rw [e1]; decide +kernel
  · rw [e2]; decide +kernel
  · decide +kernel

theorem k23Pre_plain (N E C A T r tx : Nat) :
    (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))).all
      (plainTop []) = Bool.true := by
  have e : (k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))).all
      (plainTop []) = (k23F1 0 0 0 0 0 ++ ([rankL 0] ++ (k23F2 0 ++ ([tidL 0] ++ [lanes])))).all
      (plainTop []) := rfl
  rw [e]; decide +kernel

theorem k23Start_code (N E C A T r tx : Nat) :
    Macro.anyNestedList (Cursor.site []) ((k23StartTodo N E C A T r tx).takeWhile fun s => !Cursor.site [] s) =
      Bool.true := by
  have e : Macro.anyNestedList (Cursor.site []) ((k23StartTodo N E C A T r tx).takeWhile fun s => !Cursor.site [] s) =
      Macro.anyNestedList (Cursor.site []) ((k23StartTodo 0 0 0 0 0 0 0).takeWhile fun s => !Cursor.site [] s) := rfl
  rw [e]; decide +kernel

theorem k23BrW_code : Macro.anyNestedList (Cursor.site []) ([k23BrW].takeWhile fun s => !Cursor.site [] s) =
    Bool.true := by decide +kernel

/-- Round 27. **The start prefix pins `k23P`**: `occ0` and the launch facts keep the buffer
bindings of the start frame, the facts bind `rank` to `r`, `DD:56` binds `tx`, and `DD:57`
binds neither. -/
theorem k23Pre_pins {ctx : Worker} {lib : Ops.Library} {N E C A T r tx : Nat} {f g : Expr.Frame}
    (hf : Pinned (k23Pb N E r) f)
    (h : (stmtsFx ctx (k23F1 N E C A T ++ ([rankL r] ++
      (k23F2 N ++ ([tidL tx] ++ [lanes])))) lib).run f = .ok g) : Pinned (k23P N E r tx) g := by
  obtain ⟨h1, h2, h3⟩ := k23Pre_npb N E C A T
  have nb : ∀ {P : List (Name × Expr.Scalar)}, (∀ x ∈ P, x.1 ∈ k23Pins) → ∀ {l}, NPB k23Pins l →
      NoPinBind P (Statement.subsL l) := fun hP _ h => npb_noPinBind hP h
  have hPb : ∀ x ∈ k23Pb N E r, x.1 ∈ k23Pins := fun x hx => k23P_names N E r tx x (by simp [k23P, hx])
  have hPr : ∀ x ∈ (`rank, Expr.Scalar.integer (r : Int)) :: k23Pb N E r, x.1 ∈ k23Pins :=
    fun x hx => k23P_names N E r tx x (by simp [k23P] at hx ⊢; tauto)
  rw [stmtsFx_run_append] at h
  obtain ⟨g1, e1, h⟩ := Expr.bind_ok h
  rw [stmtsFx_run_append] at h
  obtain ⟨g2, e2, h⟩ := Expr.bind_ok h
  rw [stmtsFx_run_append] at h
  obtain ⟨g3, e3, h⟩ := Expr.bind_ok h
  rw [stmtsFx_run_append] at h
  obtain ⟨g4, e4, h⟩ := Expr.bind_ok h
  have p1 := stmtsFx_pinKeep _ (nb hPb h1) f g1 hf e1
  have p2 : Pinned ((`rank, .integer (r : Int)) :: k23Pb N E r) g2 :=
    pin_intro p1 (fun x hx => by simp [k23Pb] at hx; rcases hx with rfl | rfl <;> rfl) e2
  have p3 := stmtsFx_pinKeep _ (nb hPr h2) g2 g3 p2 e3
  have p4 : Pinned (k23P N E r tx) g4 :=
    pin_intro p3 (fun x hx => by simp [k23Pb] at hx; rcases hx with rfl | rfl | rfl <;> rfl) e4
  exact stmtsFx_pinKeep _ (nb (k23P_names N E r tx) h3) g4 g p4 h

/-- CANDIDATE (round 27). **The start segment's frame pins `k23P`**: the walk of a thread's start
cursor, if it succeeds, ends in a frame that binds `tx` to the thread index, `rank` to `r` and
the two column buffers to rank `r`'s buffers (any CTA `bx`). -/
theorem genK23_start_walk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) (σ : DistState)
    {fr : Expr.Frame × List Statement}
    (hw : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr) : Pinned (k23P N E r tx) fr.1 := by
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  have hfr := toExecFrame_eq hf
  subst hfr
  unfold Unroll.walk at hw
  split at hw
  · obtain ⟨f0, h0, hw⟩ := Expr.bind_ok hw
    have hb : Pinned (k23Pb N E r) f0 := by
      cases h0
      intro n v hm
      simp only [k23Pb, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl
    change (Unroll.walkL _ [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW]) [] _ _).run _ = _ at hw
    rw [k23Pre_eq, walkL_appendU] at hw
    obtain ⟨f1, h1, h2⟩ := walkL_plain_run _ _ _ _ _ (k23Pre_plain N E C A T r tx) hw
    have hp1 := k23Pre_pins hb h1
    let p2 : Cursor := Cursor.start (wFrame r bx tx ⟨σ₀, (genArgs N E C T r bx tx).binders.zip
      ((genArgs N E C T r bx tx).cta.pid.map fun i => Expr.Scalar.integer (Int.ofNat i)) ++
        (genArgs N E C T r bx tx).tensors, (genArgs N E C T r bx tx).tensors.map Prod.fst ++
          (genArgs N E C T r bx tx).binders, none⟩) [k23BrW] []
    have hw2 : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p2
        (genLib plan N E C T r bx tx)).run f1 = .ok fr := by
      unfold Unroll.walk
      rw [if_pos (show Macro.anyNestedList (Cursor.site p2.signals) p2.code = Bool.true from k23BrW_code)]
      exact h2
    exact (Unroll.walk_pin (ctx := (genArgs N E C T r bx tx).worker) (lib := genLib plan N E C T r bx tx)
      (k23BrW_noPinBind (fun x hx => by
        have := k23P_names N E r tx x hx
        simpa [k23Pins] using this)) _ p2 (fun _ h => h)).keeps f1 fr.1 hp1
      (by show Prod.fst <$> _ = _; rw [hw2]; rfl)
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

/-- Round 27. **Every later walk keeps `Pinned`** (`walk_pin`), at a cursor whose code binds no
pinned name. -/
theorem walk_pinned {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) (hN : NPB k23Pins p.todo)
    (hp : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v) {σ : DistState} {fr : Expr.Frame × List Statement}
    (hr : (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok fr) : Pinned P fr.1 :=
  (Unroll.walk_pin (ctx := ctx) (lib := lib) (npb_noPinBind hP hN) layout p (fun _ h => h)).keeps
    (p.frame σ) fr.1 hp (by show Prod.fst <$> _ = _; rw [hr]; rfl)

/-! ### `Pinned` along every run -/

/-- CANDIDATE (round 27). **One program step keeps the pins**: at a cursor with no terminal and
with `NCL`, whose walk ends in a frame pinning `P`, every continuation has no terminal and pins
`P` (`cutIn_pin`). -/
theorem genK23_next_pin (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor} (σ : DistState)
    {P : List (Name × Expr.Scalar)} (hP : ∀ x ∈ P, x.1 ∈ k23Pins) (hT : p.terminal = none)
    (hc : NCL p.todo)
    (hw : ∀ fr, (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) = .ok fr → Pinned P fr.1) :
    Cursor.Conts (fun q => q.terminal = none ∧ ∀ n v, (n, v) ∈ P → q.names.lookup n = some v)
      ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc' : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_pin (p := Nested.resume p fr.2) hT (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr) hc'
      have hf := hw fr hr
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs x hx => ⟨(hn vs x hx).1, pinned_of_cont hP hf (hn vs x hx)⟩

/-- Round 27. The pin invariant at a program state: a ready cursor is the start cursor, or has no
terminal, binds no pinned name in its code and pins `P`; every continuation of a waiting group has
no terminal and pins `P`. -/
def K23CurPin (l : Dist.Launch (Except String Cursor)) (a : Agent) (P : List (Name × Expr.Scalar)) :
    VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → l.start a = some (.ok p) ∨
      (p.terminal = none ∧ NPB k23Pins p.todo ∧ ∀ n v, (n, v) ∈ P → p.names.lookup n = some v)
  | .waiting _ _ k => ∀ vs p, k vs = .ok p →
      p.terminal = none ∧ ∀ n v, (n, v) ∈ P → p.names.lookup n = some v

/-- CANDIDATE (round 27). **`Pinned` along every run**: at every reachable state of every thread
of every CTA, every cursor but the start cursor binds `tx` to the thread index, `rank` to `r` and
the two column buffers to rank `r`'s buffers (`k23P`). No premise but the size bound. -/
theorem genK23_reach_pin (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) :
    K23CurPin (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (k23P N E r tx) c := by
  induction h with
  | start h => intro p hp; subst hp; exact .inl h
  | @next pc σ c hpc hc ih =>
    have hC := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg : Cursor.Conts (fun q => q.terminal = none ∧
          ∀ n v, (n, v) ∈ k23P N E r tx → q.names.lookup n = some v)
          ((Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
            (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
        rcases ih p rfl with hs | ⟨hT, hN', hp⟩
        · have hT : p.terminal = none := by
            obtain ⟨_, _, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
            rfl
          exact genK23_next_pin plan N E C T r bx tx σ (k23P_names N E r tx) hT (hC p rfl)
            (fun fr hw => genK23_start_walk plan env σ₀ hN hr hbx htx hs σ hw)
        · exact genK23_next_pin plan N E C T r bx tx σ (k23P_names N E r tx) hT (hC p rfl)
            (fun fr hw => walk_pinned _ p (k23P_names N E r tx) hN' hp hw)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire hw _ ih =>
    intro p hp
    obtain ⟨hT, hpin⟩ := ih _ _ hp
    exact .inr ⟨hT, genK23_reach_npb plan env σ₀ hN hr hbx htx hw _ _ hp, hpin⟩

/-- CANDIDATE (round 27). **`hpin` holds**: every cursor a reachable waiting group continues with
pins `k23P`. -/
theorem genK23_cont_pinned (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    (vs : List (Option VeriTile.Triton.MemCell)) {p : Cursor} (hp : k vs = .ok p) :
    ∀ n v, (n, v) ∈ k23P N E r tx → p.names.lookup n = some v :=
  (genK23_reach_pin plan env σ₀ hN hr hbx htx hreach vs p hp).2

/-- CANDIDATE (round 27). **The segment cells at every continuation, with no `hpin` premise**:
every write of the segment a continuation cursor runs is a non-global cell, the cell of an
indexed store of its code at a frame pinning `k23P`, or a write of a call of its code at such a
frame (`genK23_cont_cells` with `genK23_cont_pinned`). -/
theorem genK23_cont_cellsP (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    (vs : List (Option VeriTile.Triton.MemCell)) {p : Cursor} (hp : k vs = .ok p) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOf (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) (k23P N E r tx)
        (Statement.subsL p.todo) :=
  genK23_cont_cells plan env σ₀ hN hr hbx htx hreach (k23P_names N E r tx) vs hp
    (genK23_cont_pinned plan env σ₀ hN hr hbx htx hreach vs hp) σ

/-- CANDIDATE (round 27). **The segment cells at every reachable ready cursor but the start**:
the same bound at a ready cursor, which is the start cursor or pins `k23P` with no pinned name
bound in its code. -/
theorem genK23_ready_cells (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOf (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) (k23P N E r tx)
        (Statement.subsL p.todo) := by
  rcases genK23_reach_pin plan env σ₀ hN hr hbx htx hreach p rfl with hs | ⟨-, hN', hpin⟩
  · exact absurd hs hns
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact Unroll.program_segment_cells _ p hpin (npb_noPinBind (k23P_names N E r tx) hN') σ

#axiomsClean resolveCut_pin
#axiomsClean cutIn_pin
#axiomsClean k23Pre_pins
#axiomsClean genK23_start_walk
#axiomsClean walk_pinned
#axiomsClean genK23_next_pin
#axiomsClean genK23_reach_pin
#axiomsClean genK23_cont_pinned
#axiomsClean genK23_cont_cellsP
#axiomsClean genK23_ready_cells
#print axioms resolveCut_pin
#print axioms cutIn_pin
#print axioms k23Pre_pins
#print axioms genK23_start_walk
#print axioms walk_pinned
#print axioms genK23_next_pin
#print axioms genK23_reach_pin
#print axioms genK23_cont_pinned
#print axioms genK23_cont_cellsP
#print axioms genK23_ready_cells

/-! ## Round 27: the column stores of every reachable code (`NCB`)

`NCB l`: `l` has no `T.atom_add` and no `T.put_warp` (as `NCL`), and no statement of it, at any
depth, stores into a column buffer (`per_rank_buffer`, `per_expert_buffer`) except by an update
of `per_rank_buffer[i, tx]`, the `DD:75` form, and no `T.ld` has a column buffer operand
(`k23ColQ`). The walk and the cuts keep it (restating the round 22 `NCL` closure): a replayed
binding is a variable assignment, and the `T.ld` continuation stores into the site's own `dst`
operand. So every indexed store into a column buffer of every reachable code is an update of
`per_rank_buffer[i, tx]` (`genK23_ready_colStore`, `genK23_cont_colStore`), and with the pins of
round 27 the segment cells of a column buffer are cells of `per_rank_buffer[i, tx]` at a frame
binding `tx` to the thread index and `per_rank_buffer` to rank `r`'s buffer
(`genK23_ready_cellsCol`). -/

/-- Round 27. A column buffer name. -/
def isCol (m : Name) : Bool := m == `per_rank_buffer || m == `per_expert_buffer

/-- Round 27. An argument that names a column buffer cell. -/
def argCol : Argument → Bool
  | .pos (.index m _) | .keyword _ (.index m _) => isCol m
  | _ => Bool.false

/-- Round 27. The coordinates `[i, tx]` of `DD:75`. -/
def dd75Coords : List Index → Bool
  | [.atIndex (.ident i), .atIndex (.ident t)] => i == `i && t == `tx
  | _ => Bool.false

/-- Round 27. `s` itself stores into a column buffer other than by an update of
`per_rank_buffer[i, tx]`, or is a `T.ld` with a column buffer operand. -/
def k23ColQ : Statement → Bool
  | .assign (.index m _) _ => isCol m
  | .update (.index m cs) _ _ => m == `per_expert_buffer || (m == `per_rank_buffer && !dd75Coords cs)
  | .invoke `T.ld args => args.any argCol
  | _ => Bool.false

/-- Round 27. The statement predicate of `NCB`. -/
def k23CQ (s : Statement) : Bool := !s.namesCut || k23ColQ s

def NCB (l : List Statement) : Prop := Macro.anyNestedList k23CQ l = Bool.false

theorem ncb_nil : NCB [] := rfl

theorem ncb_cons {s : Statement} {l : List Statement} :
    NCB (s :: l) ↔ Macro.anyNested k23CQ s = Bool.false ∧ NCB l := by
  simp only [NCB, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem ncb_tail {s : Statement} {l : List Statement} (h : NCB (s :: l)) : NCB l := (ncb_cons.1 h).2

theorem ncb_append : ∀ {l m : List Statement}, NCB (l ++ m) ↔ NCB l ∧ NCB m
  | [], m => by simp [ncb_nil]
  | s :: ss, m => by
    rw [List.cons_append, ncb_cons, ncb_cons, ncb_append]
    exact and_assoc.symm

theorem ncb_head {s : Statement} (h : Macro.anyNested k23CQ s = Bool.false) :
    s.namesCut = Bool.true ∧ k23ColQ s = Bool.false := by
  have h1 := anyNested_false_self h
  simp only [k23CQ, Bool.or_eq_false_iff, Bool.not_eq_false'] at h1
  exact h1

theorem ncb_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested k23CQ (Unroll.unit i v B) =
      Macro.anyNestedList k23CQ B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut, k23CQ, k23ColQ]

theorem ncb_units {i : Name} {B : List Statement} (hB : NCB B) : ∀ vs, NCB (Unroll.units i B vs)
  | [] => ncb_nil
  | v :: vs => show NCB (Unroll.unit i v B :: Unroll.units i B vs) from
      ncb_cons.2 ⟨by rw [ncb_unit]; exact hB, ncb_units hB vs⟩

theorem ncb_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCB l
  | [], _ => ncb_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine ncb_cons.2 ⟨?_, ncb_replayable h.2⟩
    have h1 := h.1
    unfold Unroll.replayable at h1
    split at h1 <;> first | rfl | cases h1

theorem ncb_dynamic {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamic? signals s = some (l, i, B))
    (hs : Macro.anyNested k23CQ s = Bool.false) : NCB B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamic?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamic?] at h

theorem ncb_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested k23CQ (.branch c yes no) = Bool.false) : NCB yes ∧ NCB no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem ncb_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCB l → NCB (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact ncb_dropWhile p (ncb_tail h)
    · exact h


theorem resolveSt_colc {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCB q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_colc {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : args.any argCol = Bool.false) (tl : NCB q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine ncb_cons.2 ⟨?_, tl⟩
  have hd : isCol dn = Bool.false := by
    rcases scaleArg_mem hv with hm | ⟨k', hm⟩
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
  unfold MemCut.literal
  split <;> simp [Macro.anyNested, Statement.namesCut, k23CQ, k23ColQ, hd]

theorem resolveWait_colc {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCB q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_colc {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCB (s :: q.todo)) (tl : NCB q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCB (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_colc {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCB (s :: q.todo)) (tl : NCB q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCB (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_colc {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCB (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := ncb_cons.1 hN
  refine ncb_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := ncb_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCB body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using ncb_nil
    · simpa using ncb_append.2 ⟨hb, ncb_cons.2 ⟨h1, ncb_nil⟩⟩

theorem resolveCut_colc {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCB (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  have tl := ncb_tail hN
  have hs := (ncb_head (ncb_cons.1 hN).1).1
  have hq := (ncb_head (ncb_cons.1 hN).1).2
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_colc hN hg
    | with_reducible exact resolveSt_colc tl h
    | exact resolveLd_colc (by simpa [k23ColQ] using hq) tl h
    | with_reducible exact resolveWait_colc tl h
    | with_reducible exact resolveBlockBarrier_colc hN tl h
    | with_reducible exact resolveRendezvous_colc hN tl h
    | cases h

theorem cutAfter_colc {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_colc ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (ncb_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact ncb_nil) (Cursor.emitActions_todo _ ops)


def WalkColc (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCB r

theorem dynK_colc {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkColc K)
    (hB : WalkColc Wb) (hBc : NCB B) (hA : NCB after) :
    ∀ vs, WalkColc (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_colc hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine ncb_cons.2 ⟨?_, ncb_append.2 ⟨ncb_units hBc vs, hA⟩⟩
        rw [ncb_unit]
        exact ncb_append.2 ⟨ncb_replayable hR, h0⟩
      · cases hk

theorem walk_colc {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB p.todo) : WalkColc (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement), NCB r → WalkColc (Walk.leaf chk r) := fun chk r hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk, WalkColc (Walk.leaf chk []) := fun chk => leafR chk [] ncb_nil
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => NCB l → WalkColc W)
      (fun s after _ hN' => leafR _ _ hN')
      (fun e _ _ f0 _ _ h => by cases h)
      (fun s _ K hK hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK (ncb_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
      (fun _ => nilR _)
      p.todo [] _ (fun _ => nilR _) (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        obtain ⟨h1, h2⟩ := ncb_cons.1 hN'
        obtain ⟨hy, hn⟩ := ncb_branch h1
        refine hP b (ncb_append.2 ⟨?_, h2⟩) f0 g r hk
        cases b
        · simpa using hn
        · simpa using hy
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      obtain ⟨h1, h2⟩ := ncb_cons.1 hN'
      have hBc := ncb_dynamic hd h1
      exact dynK_colc (hK h2) (hB hBc) hBc h2 vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (ncb_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_colc {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCB q'.todo) n := by
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := ncb_cons.1 hN
      rw [ncb_unit] at h1
      have hs : NCB (t :: S) := (ncb_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc := resolveCut_colc (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact ncb_cons.2 ⟨by rw [ncb_unit]; exact ncb_append.2 ⟨ncb_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_colc hN h
  · exact cutAfter_colc hN h


theorem k23StartTodo_colc (N E C A T r tx : Nat) :
    NCB (k23StartTodo N E C A T r tx) := by
  have e : Macro.anyNestedList k23CQ (k23StartTodo N E C A T r tx) =
      Macro.anyNestedList k23CQ (k23StartTodo 0 0 0 0 0 0 0) := rfl
  unfold NCB
  rw [e]
  decide +kernel

theorem genK23_start_colc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    NCB p.todo := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact k23StartTodo_colc N E C A T r tx

theorem genK23_next_colc (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCB p.todo) :
    Cursor.Conts (fun q => NCB q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_colc (walk_colc _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

def K23CurColc : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCB p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCB p.todo

theorem genK23_reach_colc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurColc c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_colc plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_colc plan N E C T r bx tx σ (ih p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp


theorem dd75Coords_spec {cs : List Index} (h : dd75Coords cs = Bool.true) :
    cs = [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  unfold dd75Coords at h
  split at h
  · simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl
  · cases h

/-- Round 27. Under `NCB`, an indexed store of the code into a column buffer is an update of
`per_rank_buffer[i, tx]`. -/
theorem ncb_colStore {l : List Statement} (h : NCB l) {n : Name} {cs : List Index}
    (hs : StoreAt (Statement.subsL l) n cs) (hn : isCol n = Bool.true) :
    n = `per_rank_buffer ∧ cs = [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  rcases hs with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · have := anyNestedList_subsL l h _ hx
    simp [k23CQ, k23ColQ, Statement.namesCut, hn] at this
  · have := anyNestedList_subsL l h _ hx
    simp only [isCol, Bool.or_eq_true, beq_iff_eq] at hn
    rcases hn with rfl | rfl
    · simp [k23CQ, k23ColQ, Statement.namesCut] at this
      exact ⟨rfl, dd75Coords_spec this⟩
    · simp [k23CQ, k23ColQ, Statement.namesCut] at this

/-- CANDIDATE (round 27). **The column stores of reachable code, ready cursors**: at every
reachable ready cursor of every thread of every CTA, every indexed store of the code into a
column buffer is an update of `per_rank_buffer[i, tx]` (`DD:75`). No premise but the size bound. -/
theorem genK23_ready_colStore (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    {n : Name} {cs : List Index} (hs : StoreAt (Statement.subsL p.todo) n cs) (hn : isCol n = Bool.true) :
    n = `per_rank_buffer ∧ cs = [.atIndex (.ident `i), .atIndex (.ident `tx)] :=
  ncb_colStore (genK23_reach_colc plan env σ₀ hN hr hbx htx hreach p rfl) hs hn

/-- CANDIDATE (round 27). **The column stores of reachable code, continuations**: the same at
every continuation of a reachable waiting group. -/
theorem genK23_cont_colStore (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {h : Emission} {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.waiting h t k))
    (vs : List (Option VeriTile.Triton.MemCell)) {p : Cursor} (hp : k vs = .ok p)
    {n : Name} {cs : List Index} (hs : StoreAt (Statement.subsL p.todo) n cs) (hn : isCol n = Bool.true) :
    n = `per_rank_buffer ∧ cs = [.atIndex (.ident `i), .atIndex (.ident `tx)] :=
  ncb_colStore (genK23_reach_colc plan env σ₀ hN hr hbx htx hreach vs p hp) hs hn

/-- CANDIDATE (round 27). **The segment cells at a reachable ready cursor, by column**: at every
reachable ready cursor but the start, every write of the segment is a non-global cell; or a cell
of `per_rank_buffer[i, tx]` at a frame pinning `k23P` (`tx` the thread index, `per_rank_buffer`
rank `r`'s buffer); or the cell of an indexed store into a name that is not a column buffer, at
such a frame; or a write of a call of the code at such a frame (`genK23_ready_cells`,
`genK23_ready_colStore`). Not shown here: that a name other than the two column buffers is never
bound to a column buffer region, and that no call writes a column cell. -/
theorem genK23_ready_cellsCol (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      (∀ g, q.space ≠ .global g) ∨
      (∃ f, Pinned (k23P N E r tx) f ∧ q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)]) ∨
      (∃ n cs, isCol n = Bool.false ∧ StoreAt (Statement.subsL p.todo) n cs ∧
        ∃ f, Pinned (k23P N E r tx) f ∧ q ∈ Expr.indexCell f n cs) ∨
      (∃ c args, Statement.invoke c args ∈ Statement.subsL p.todo ∧ ∃ f k, Pinned (k23P N E r tx) f ∧
        contractFor (genArgs N E C T r bx tx).worker.toContext f (.invoke c args)
          (genArgs N E C T r bx tx).worker.agent (genLib plan N E C T r bx tx) = .ok k ∧ ∃ σ, q ∈ k.writes σ) := by
  intro q hq
  rcases genK23_ready_cells plan env σ₀ hN hr hbx htx hreach hns σ q hq with h1 | ⟨n, cs, hs, f, hf, hc⟩ | h3
  · exact .inl h1
  · cases hn : isCol n
    · exact .inr (.inr (.inl ⟨n, cs, hn, hs, f, hf, hc⟩))
    · obtain ⟨rfl, rfl⟩ := genK23_ready_colStore plan env σ₀ hN hr hbx htx hreach hs hn
      exact .inr (.inl ⟨f, hf, hc⟩)
  · exact .inr (.inr (.inr h3))

#axiomsClean resolveCut_colc
#axiomsClean walk_colc
#axiomsClean cutIn_colc
#axiomsClean genK23_reach_colc
#axiomsClean genK23_ready_colStore
#axiomsClean genK23_cont_colStore
#axiomsClean genK23_ready_cellsCol
#print axioms resolveCut_colc
#print axioms walk_colc
#print axioms cutIn_colc
#print axioms genK23_reach_colc
#print axioms genK23_ready_colStore
#print axioms genK23_cont_colStore
#print axioms genK23_ready_cellsCol


/-! ## Round 28: no name but the two column buffers is bound to a column region (`ColOK`)

`ColOK names`: every buffer that `names` binds to a name other than `per_rank_buffer` and
`per_expert_buffer` is local or outside the two column regions (`NotCol`), in the style of
`StoreHome`. An expression step rebinds a buffer only to the name that held it, an allocation
binds a local buffer, and loop scopes bind integers, so a walk keeps `ColOK` together with the
pins of round 27 (`walk_pinCol`), and its write bound `CellOfC` gives the writing frame both. -/

/-- Round 28. A local cell, or a cell outside the two column regions. -/
def NotCol (p : Addr) : Prop := (∀ g, p.space ≠ .global g) ∨ p.region ∉ k23ColRegions

theorem notCol_baseClosed : BaseClosed NotCol := by
  rintro p q hs hr (h | h)
  · exact .inl fun q' => hs ▸ h q'
  · exact .inr (hr ▸ h)

theorem notCol_local (p : Addr) (h : ∀ q, p.space ≠ .global q) : NotCol p := .inl h

/-- Round 28. **The alias invariant**: a name bound to a column-region buffer is a column buffer. -/
def ColOK (names : List (Name × Expr.Scalar)) : Prop :=
  ∀ n r, (n, Expr.Scalar.region r) ∈ names → isCol n = Bool.false → NotCol r.base

theorem colOK_storeHome {names : List (Name × Expr.Scalar)} (h : ColOK names) {L : List Name}
    (hL : ∀ n ∈ L, isCol n = Bool.false) : StoreHome L NotCol names :=
  fun n r hm hn => h n r hm (hL n hn)

theorem colOK_append {xs ys : List (Name × Expr.Scalar)} (hx : ∀ n r, (n, Expr.Scalar.region r) ∉ xs)
    (hy : ColOK ys) : ColOK (xs ++ ys) := by
  intro n r hm hc
  rcases List.mem_append.1 hm with hm | hm
  · exact absurd hm (hx n r)
  · exact hy n r hm hc

theorem regionsIn_colOK {names names' : List (Name × Expr.Scalar)} (h : RegionsIn names names')
    (hs : ColOK names) : ColOK names' := fun n r hm hc => hs n r (h n r hm) hc

/-- Round 28. The pins of `P` and the alias invariant. -/
def PinCol (P : List (Name × Expr.Scalar)) (f : Expr.Frame) : Prop := Pinned P f ∧ ColOK f.names

/-- Round 28. `CellOf` with frames that also satisfy `ColOK`. -/
def CellOfC (ctx : Worker) (lib : Ops.Library) (P : List (Name × Expr.Scalar)) (L : List Statement) :
    Set Addr :=
  {q | (∀ g, q.space ≠ .global g) ∨
    (∃ n cs, StoreAt L n cs ∧ ∃ f, PinCol P f ∧ q ∈ Expr.indexCell f n cs) ∨
    (∃ c args, Statement.invoke c args ∈ L ∧ ∃ f k, PinCol P f ∧
      contractFor ctx.toContext f (.invoke c args) ctx.agent lib = .ok k ∧ ∃ σ, q ∈ k.writes σ)}

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {L : List Statement}

theorem stepFx_pinCol (hA : NoPinBind P L) (s : Statement) (hs : s ∈ L) :
    FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (stepFx s) where
  keeps f f' h hr := by
    refine ⟨(stepFx_pin (ctx := ctx) (lib := lib) hA s hs).keeps f f' h.1 hr, ?_⟩
    obtain ⟨ns, w, rfl, -, -, hn⟩ := (Expr.step_congr f f.memory s (fun _ _ => rfl)).2.2 f' hr
    exact fun n r hm hc => h.2 n r (hn n r hm) hc
  writes f h p hp := by
    cases s with
    | assign dst x =>
      cases dst with
      | index n coords => exact .inr (.inl ⟨n, coords, .inl ⟨x, hs⟩, f, h, hp⟩)
      | _ => simp [stepFx, Expr.stepWrites] at hp
    | update dst o x =>
      cases dst with
      | index n coords => exact .inr (.inl ⟨n, coords, .inr ⟨o, x, hs⟩, f, h, hp⟩)
      | _ => simp [stepFx, Expr.stepWrites] at hp
    | _ => simp [stepFx, Expr.stepWrites] at hp

theorem allocFx_pinCol (a : Allocation) (ha : ∀ v, (a.name, v) ∉ P) :
    FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (allocFx ctx a) where
  keeps f f' h hr := by
    refine ⟨(allocFx_pin (ctx := ctx) (lib := lib) (L := L) a ha).keeps f f' h.1 hr, ?_⟩
    intro n r hm hc
    have hs : StoreHome [n] NotCol f.names := by
      intro n' r' hm' hn'
      simp only [List.mem_singleton] at hn'
      subst hn'
      exact h.2 _ _ hm' hc
    exact (allocFx_stores (N := [n]) notCol_local ctx a).keeps f f' hs hr n r hm (by simp)
  writes _ _ p hp := by simp [allocFx] at hp

theorem invokeFx_pinCol (n : Name) (args : List Argument) (hs : Statement.invoke n args ∈ L) :
    FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (invokeFx ctx (.invoke n args) lib) where
  keeps f f' h hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, -, hr⟩ := Expr.bind_ok hr
    split at hr <;> cases hr
    exact h
  writes f h p hp := by
    simp only [invokeFx] at hp
    split at hp
    · rename_i k hkb; exact .inr (.inr ⟨n, args, hs, f, k, h, hkb, f.memory, hp⟩)
    · simp at hp

theorem scope_pinCol {Q : Addr → Prop} {bs : List (Name × Expr.Scalar)} {body : Fx}
    (hbs : ∀ x ∈ bs, ∀ v, (x.1, v) ∉ P) (hbr : ∀ n r, (n, Expr.Scalar.region r) ∉ bs)
    (hb : FxPin (PinCol P) (PinCol P) Q body) : FxPin (PinCol P) (PinCol P) Q (Fx.scope bs body) where
  keeps f f' h hr := by
    obtain ⟨g, -, hr⟩ := Expr.bind_ok hr
    cases hr; exact h
  writes f h p hp := hb.writes _ ⟨pinned_bind bs hbs h.1 _, colOK_append hbr h.2⟩ p hp

mutual
/-- Round 28. **Statements** keep `PinCol` and write only cells of `CellOfC`. -/
theorem stmtFx_pinCol (hA : NoPinBind P L) :
    ∀ (s : Statement), (∀ t ∈ s.subs, t ∈ L) →
      FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (stmtFx ctx s lib)
  | .assign dst x, hL => by
    have hs := hL _ (Statement.mem_subs_self _)
    cases dst <;> cases x
    all_goals first
      | exact stepFx_pinCol hA _ hs
      | (simp only [stmtFx]
         split
         · rename_i a ha
           have he := List.find?_some ha
           simp only [beq_iff_eq] at he
           exact allocFx_pinCol a (by rw [he]; exact hA _ hs _ (by simp [Statement.binders]))
         · exact stepFx_pinCol hA _ hs)
  | .annotate .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .update .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .invoke n args, hL => invokeFx_pinCol n args (hL _ (Statement.mem_subs_self _))
  | .ret .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .kernel .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .role .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .assertStatic .., hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .breakLoop, hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .continueLoop, hL => stepFx_pinCol hA _ (hL _ (Statement.mem_subs_self _))
  | .whileLoop cv code, hL =>
    FxPin.counter (stmtsFx_pinCol hA code (fun t h => hL t (by simp [Statement.subs, h]))) cv code
  | .branch c yes no, hL => by
    refine FxPin.cond fun _ r _ _ => FxPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_pinCol hA no (fun t h => hL t (by simp [Statement.subs, h]))
      · exact stmtsFx_pinCol hA yes (fun t h => hL t (by simp [Statement.subs, h]))
    | _ => exact FxPin.fail _
  | .loop bs iter args code, hL => by
    simp only [stmtFx]
    split
    · rename_i l hl
      have hB := hA _ (hL _ (Statement.mem_subs_self _))
      refine FxPin.cond fun f plan _ hf => FxPin.mono
        (FxPin.iter plan fun b hb => scope_pinCol
          (fun x hx v => hB x.1 (by simp only [Statement.binders, hl]; exact loopPlan_binders hf b hb x hx) v)
          (loopPlan_integer hf b hb)
          (stmtsFx_pinCol hA code (fun t h => hL t (by simp [Statement.subs, h]))))
        (fun _ h => h.1) (fun _ h => h)
    · exact FxPin.fail _

/-- Round 28. **Statement lists.** -/
theorem stmtsFx_pinCol (hA : NoPinBind P L) :
    ∀ (ss : List Statement), (∀ t ∈ Statement.subsL ss, t ∈ L) →
      FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (stmtsFx ctx ss lib)
  | [], _ => FxPin.ok fun _ h => h
  | s :: ss, hL =>
    FxPin.seq (stmtFx_pinCol hA s (fun t h => hL t (by simp [Statement.subsL, h])))
      (stmtsFx_pinCol hA ss (fun t h => hL t (by simp [Statement.subsL, h])))
end

open private store from VeriTile.TileLang.Scale.Cursor in
theorem writeback_pinCol (pending : Option LocalWord) :
    FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (LocalWord.writeback ctx pending) := by
  unfold LocalWord.writeback
  split
  · exact FxPin.ok fun _ h => h
  split
  · split
    · rename_i hth hsp
      refine ⟨fun f f' h hr => (by cases hr; exact h), fun _ _ p hp => ?_⟩
      simp only [store, Set.mem_singleton_iff] at hp
      subst hp
      exact .inl fun q h => by rw [hsp] at h; cases h
    · exact FxPin.fail _
  · exact FxPin.fail _

theorem flat_pinCol (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.todo, t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (Nested.flat ctx layout p lib) := by
  have h : FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (p.checkedEffect ctx layout lib) := by
    unfold Cursor.checkedEffect Cursor.effect
    refine FxPin.seq ?_ (FxPin.cond fun _ _ _ _ => FxPin.ok fun _ h => h.1)
    split
    · exact FxPin.fail _
    · rename_i code hc
      have : code = p.code := by
        unfold Cursor.localPrefix at hc
        split at hc
        · cases hc
        · cases hc; rfl
      subst this
      exact FxPin.seq (writeback_pinCol _)
        (stmtsFx_pinCol hA _ fun t h => hL t (Statement.subsL_takeWhile _ _ t h))
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

theorem scopeW_pinCol {O : Expr.Frame → Prop} {i : Name} {v : Nat} {W : Walk}
    {κ : Expr.Frame → List Statement → Walk} (hi : ∀ w, (i, w) ∉ P)
    (hW : WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) W)
    (hκ : ∀ g r, WalkPin (PinCol P) O (· ∈ CellOfC ctx lib P L) (κ g r)) :
    WalkPin (PinCol P) O (· ∈ CellOfC ctx lib P L) (Unroll.scopeW i v W κ) where
  keeps f f' h hr := by
    obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
    obtain ⟨gr, -, hk⟩ := Expr.bind_ok hfr
    exact (hκ gr.1 gr.2).keeps { f with memory := gr.1.memory } fr.1 h
      (by show Prod.fst <$> _ = _; rw [hk]; rfl)
  writes f h p hp := by
    simp only [Walk.fx, Unroll.scopeW, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hW.writes _ ⟨pinned_bind [(i, .integer v)] (by simpa using hi) h.1 [i],
        colOK_append (xs := [(i, .integer v)]) (by simp) h.2⟩ p hp
    · split at hp
      · rename_i gr _
        exact (hκ gr.1 gr.2).writes { f with memory := gr.1.memory } h p hp
      · simp at hp

theorem dynK_pinCol {signals : List Name} {chk : List Statement → Expr.Frame → Except String Unit}
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hi : ∀ w, (i, w) ∉ P)
    (hK : WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) K)
    (hB : WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) Wb) :
    ∀ vs, WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L)
      (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => scopeW_pinCol hi hB fun g r => by
      cases r with
      | nil => exact dynK_pinCol hi hK hB vs
      | cons t S =>
        simp only [Unroll.iterCont]
        split
        · exact WalkPin.cond fun _ _ _ _ => WalkPin.leaf (fun _ h => h.1) _ _
        · exact WalkPin.fail _

/-- CANDIDATE (round 28). **The walk keeps `PinCol`** and writes only cells of `CellOfC`
(`Unroll.walk_pin` with the alias invariant). -/
theorem walk_pinCol (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.todo, t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_pinCol _) ?_
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => (∀ t ∈ Statement.subsL l, t ∈ L) →
        WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) W)
      (fun s after _ _ => WalkPin.leaf (fun _ h => h) _ _)
      (fun e _ _ => WalkPin.fail e)
      (fun s _ _ hK hL => WalkPin.seq
        (stmtFx_pinCol hA s fun t h => hL t (by simp [Statement.subsL, h]))
        (hK fun t h => hL t (by simp [Statement.subsL, h])))
      (fun c yes no after K k hb hv hP hL => ?_)
      (fun s after K l i B hd hK hB hL => WalkPin.cond fun f vs _ hvs =>
        WalkPin.mono (dynK_pinCol (hA s (hL s (by simp [Statement.subsL, Statement.mem_subs_self])) i
            (Unroll.dynamic_binder hd))
          (hK fun t h => hL t (by simp [Statement.subsL, h]))
          (hB fun t h => hL t (by simp [Statement.subsL, Unroll.dynamic_subs hd t h])) vs)
          (fun _ h => h.1) (fun _ h => h))
      (fun _ => WalkPin.leaf (fun _ h => h) _ _) p.todo [] _ (fun _ => WalkPin.leaf (fun _ h => h) _ _)
      (by simpa using hL)
    refine WalkPin.cond fun _ v _ _ => WalkPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      refine hP b fun t ht => hL t ?_
      rw [Statement.subsL_append] at ht
      simp only [Statement.subsL, Statement.subs, List.mem_append, List.mem_cons] at ht ⊢
      cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at ht <;> tauto
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkPin.fail _
  · exact flat_pinCol hA layout p hL

/-- CANDIDATE (round 28). **The segment, with the alias invariant**: at a cursor that pins `P`
(bound by no statement of its code) and satisfies `ColOK`, every write of the program segment
is a non-global cell, an indexed-store cell or a call write at a frame satisfying `PinCol P`. -/
theorem program_segment_cellsC (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hp : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v) (hc : ColOK p.names)
    (hA : NoPinBind P (Statement.subsL p.todo)) (σ : DistState) :
    ∀ q ∈ ((Unroll.program ctx layout lib).segment (.ok p)).writes σ,
      q ∈ CellOfC ctx lib P (Statement.subsL p.todo) := by
  intro q hq
  exact (walk_pinCol hA layout p (fun _ h => h)).writes { p.frame (.single default) with memory := σ }
    ⟨hp, hc⟩ q hq

/-- CANDIDATE (round 28). **A walk keeps `ColOK`** (`walk_pinCol` with no pins). -/
theorem walk_colOK (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hc : ColOK p.names) {σ : DistState} {fr : Expr.Frame × List Statement}
    (hr : (Unroll.walk ctx layout p lib).run (p.frame σ) = .ok fr) : ColOK fr.1.names :=
  ((walk_pinCol (P := []) (L := Statement.subsL p.todo) (fun _ _ _ _ _ h => by simp at h) layout p
    (fun _ h => h)).keeps (p.frame σ) fr.1 ⟨fun _ _ h => by simp at h, hc⟩
    (by show Prod.fst <$> _ = _; rw [hr]; rfl)).2

end

/-! ### `ColOK` along every run -/

/-- Round 28. **The start frame satisfies `ColOK`**: the exchange cells are local, the scalars
bind no region, and every tensor is bound to its own name, in its own region. -/
theorem genK23_start_colOK {N E C T r bx tx : Nat} {σ₀ : DistState} {fr : Expr.Frame}
    (h : (genArgs N E C T r bx tx).toExecFrame σ₀ none = .ok fr) : ColOK (wFrame r bx tx fr).names := by
  intro n reg hm hn
  rcases List.mem_append.1 hm with hm | hm
  · simp only [wxs, WarpShuffle.bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
      List.not_mem_nil, or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> exact .inl (by simp)
  · unfold ScaleArgs.toExecFrame at h
    split at h
    · cases h
    split at h
    · cases h
    cases h
    rcases List.mem_append.1 hm with hm | hm
    · have := (List.of_mem_zip hm).2
      simp at this
    · simp only [genArgs, tensors, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
        List.not_mem_nil, or_false] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ |
          ⟨rfl, rfl⟩
      all_goals first
        | (simp [isCol] at hn; done)
        | exact .inr (by simp [view, k23ColRegions])

theorem genK23_start_colOKc (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    ColOK p.names := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact genK23_start_colOK hf

/-- CANDIDATE (round 28). **One program step keeps `ColOK`**: the walk keeps it (`walk_colOK`),
and a cut at a `namesCut` site binds a buffer only where the walk's frame does (`cutIn_names`). -/
theorem genK23_next_colOK (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor} (σ : DistState)
    (hc : NCL p.todo) (hi : ColOK p.names) :
    Cursor.Conts (fun q => ColOK q.names) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    have hs : ColOK fr.1.names := walk_colOK _ p hi hr
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc' : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := Unroll.cutIn_names (rest_namesCut (walk_clean _ p hc (p.frame σ) fr.1 fr.2 hr)) hc'
      cases n with
      | finish => trivial
      | emitGroup h t k => exact fun vs q hq => regionsIn_colOK (hn vs q hq) hs

/-- Round 28. `ColOK` at a program state: at a ready cursor, and at every continuation of a
waiting group. -/
def K23CurColOK : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → ColOK p.names
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → ColOK p.names

/-- CANDIDATE (round 28). **(1) The alias invariant along every run**: at every reachable state
of every thread of every CTA (`bx ≥ 1` included), every cursor binds a buffer in a column region
only to `per_rank_buffer` or `per_expert_buffer`. No premise but the size bound. -/
theorem genK23_reach_colOK (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurColOK c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_colOKc plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    have hC := genK23_reach_clean plan env σ₀ hN hr hbx htx hpc
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_colOK plan N E C T r bx tx σ (hC p rfl) (ih p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- CANDIDATE (round 28). **The segment cells at a reachable ready cursor but the start, with the
alias invariant**: `genK23_ready_cells` with frames that also satisfy `ColOK`. -/
theorem genK23_ready_cellsC (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOfC (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) (k23P N E r tx)
        (Statement.subsL p.todo) := by
  rcases genK23_reach_pin plan env σ₀ hN hr hbx htx hreach p rfl with hs | ⟨-, hN', hpin⟩
  · exact absurd hs hns
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact program_segment_cellsC _ p hpin (genK23_reach_colOK plan env σ₀ hN hr hbx htx hreach p rfl)
    (npb_noPinBind (k23P_names N E r tx) hN') σ
/-- Round 28. `s` itself is a tile-operator call with a column buffer operand, other than the
`DD:91` copy `T.copy(per_rank_buffer, rank_prefix_matrix)`. -/
def k23CallQ : Statement → Bool
  | .invoke `T.copy [.pos (.ident `per_rank_buffer), .pos (.ident `rank_prefix_matrix)] => Bool.false
  | .invoke c args => ((tileSignatureAt .tileScale c).isSome || (tileSignature? c).isSome) &&
      (argHeadNames args).any isCol
  | _ => Bool.false

/-- Round 28. The statement predicate of `NCB2`: `k23CQ`, or a call of `k23CallQ`. -/
def k23CQ2 (s : Statement) : Bool := k23CQ s || k23CallQ s

def NCB2 (l : List Statement) : Prop := Macro.anyNestedList k23CQ2 l = Bool.false

theorem nc2_nil : NCB2 [] := rfl

theorem nc2_cons {s : Statement} {l : List Statement} :
    NCB2 (s :: l) ↔ Macro.anyNested k23CQ2 s = Bool.false ∧ NCB2 l := by
  simp only [NCB2, Macro.anyNestedList, Bool.or_eq_false_iff]

theorem nc2_tail {s : Statement} {l : List Statement} (h : NCB2 (s :: l)) : NCB2 l := (nc2_cons.1 h).2

theorem nc2_append : ∀ {l m : List Statement}, NCB2 (l ++ m) ↔ NCB2 l ∧ NCB2 m
  | [], m => by simp [nc2_nil]
  | s :: ss, m => by
    rw [List.cons_append, nc2_cons, nc2_cons, nc2_append]
    exact and_assoc.symm

theorem nc2_head {s : Statement} (h : Macro.anyNested k23CQ2 s = Bool.false) :
    s.namesCut = Bool.true ∧ k23ColQ s = Bool.false ∧ k23CallQ s = Bool.false := by
  have h1 := anyNested_false_self h
  simp only [k23CQ2, k23CQ, Bool.or_eq_false_iff, Bool.not_eq_false'] at h1
  exact ⟨h1.1.1, h1.1.2, h1.2⟩

theorem nc2_unit {i : Name} {v : Nat} {B : List Statement} :
    Macro.anyNested k23CQ2 (Unroll.unit i v B) =
      Macro.anyNestedList k23CQ2 B := by
  simp [Unroll.unit, Macro.anyNested, Statement.namesCut, k23CQ2, k23CQ, k23CallQ, k23ColQ]

theorem nc2_units {i : Name} {B : List Statement} (hB : NCB2 B) : ∀ vs, NCB2 (Unroll.units i B vs)
  | [] => nc2_nil
  | v :: vs => show NCB2 (Unroll.unit i v B :: Unroll.units i B vs) from
      nc2_cons.2 ⟨by rw [nc2_unit]; exact hB, nc2_units hB vs⟩

theorem nc2_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → NCB2 l
  | [], _ => nc2_nil
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    refine nc2_cons.2 ⟨?_, nc2_replayable h.2⟩
    have h1 := h.1
    unfold Unroll.replayable at h1
    split at h1 <;> first | rfl | cases h1

theorem nc2_dynamic {signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamic? signals s = some (l, i, B))
    (hs : Macro.anyNested k23CQ2 s = Bool.false) : NCB2 B := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamic?] at h
    repeat' split at h
    all_goals (try cases h)
    all_goals (simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs; exact hs.2)
  | _ => simp [Unroll.dynamic?] at h

theorem nc2_branch {c : Value} {yes no : List Statement}
    (h : Macro.anyNested k23CQ2 (.branch c yes no) = Bool.false) : NCB2 yes ∧ NCB2 no := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at h
  exact ⟨h.1.2, h.2⟩

theorem nc2_dropWhile (p : Statement → Bool) : ∀ {l : List Statement}, NCB2 l → NCB2 (l.dropWhile p)
  | [], h => h
  | s :: ss, h => by
    simp only [List.dropWhile]
    split
    · exact nc2_dropWhile p (nc2_tail h)
    · exact h


theorem resolveSt_colc2 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (tl : NCB2 q.todo) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact tl

theorem resolveLd_colc2 {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : args.any argCol = Bool.false) (tl : NCB2 q.todo)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  refine nc2_cons.2 ⟨?_, tl⟩
  have hd : isCol dn = Bool.false := by
    rcases scaleArg_mem hv with hm | ⟨k', hm⟩
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
    · simpa [argCol] using List.any_eq_false.1 hs _ hm
  unfold MemCut.literal
  split <;> simp [Macro.anyNested, Statement.namesCut, k23CQ2, k23CQ, k23CallQ, k23ColQ, hd]

theorem resolveWait_colc2 {q : Cursor} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (tl : NCB2 q.todo) (h : q.resolveWait a rel args layout = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact tl

theorem resolveBlockBarrier_colc2 {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hN : NCB2 (s :: q.todo)) (tl : NCB2 q.todo)
    (h : q.resolveBlockBarrier s a = .ok n) : Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show NCB2 (if k % 2 = 0 then s :: q.todo else q.todo)
  split
  · exact hN
  · exact tl

theorem resolveRendezvous_colc2 {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hN : NCB2 (s :: q.todo)) (tl : NCB2 q.todo)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hN
  · intro vs y hy
    cases hy
    show NCB2 (if x.phase % 2 = 0 then s :: q.todo else q.todo)
    split
    · exact hN
    · exact tl

theorem guardCut_colc2 {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hN : NCB2 (s :: q.todo)) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  obtain ⟨h1, tl⟩ := nc2_cons.1 hN
  refine nc2_append.2 ⟨?_, tl⟩
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  · obtain ⟨hy, hn⟩ := nc2_branch h1
    cases b
    · simpa using hn
    · simpa using hy
  · have hb : NCB2 body := by
      have h2 := h1
      simp only [Macro.anyNested, Bool.or_eq_false_iff] at h2
      exact h2.2
    cases b
    · simpa using nc2_nil
    · simpa using nc2_append.2 ⟨hb, nc2_cons.2 ⟨h1, nc2_nil⟩⟩

theorem resolveCut_colc2 {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hN : NCB2 (s :: q.todo)) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  have tl := nc2_tail hN
  have hs := (nc2_head (nc2_cons.1 hN).1).1
  have hq := (nc2_head (nc2_cons.1 hN).1).2.1
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | (simp [Statement.namesCut] at hs; done)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_colc2 hN hg
    | with_reducible exact resolveSt_colc2 tl h
    | exact resolveLd_colc2 (by simpa [k23ColQ] using hq) tl h
    | with_reducible exact resolveWait_colc2 tl h
    | with_reducible exact resolveBlockBarrier_colc2 hN tl h
    | with_reducible exact resolveRendezvous_colc2 hN tl h
    | cases h

theorem cutAfter_colc2 {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB2 p.todo) (h : p.cutAfter ctx layout f = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_colc2 ?_ h
    rw [Cursor.todo_split] at hN
    have h2 := (nc2_append.1 hN).2
    rw [hr] at h2
    exact h2
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_mono' (fun x hx => by rw [hx.1]; exact nc2_nil) (Cursor.emitActions_todo _ ops)


def WalkColc2 (W : Walk) : Prop := ∀ f g r, W.run f = .ok (g, r) → NCB2 r

theorem dynK_colc2 {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkColc2 K)
    (hB : WalkColc2 Wb) (hBc : NCB2 B) (hA : NCB2 after) :
    ∀ vs, WalkColc2 (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_colc2 hK hB hBc hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        refine nc2_cons.2 ⟨?_, nc2_append.2 ⟨nc2_units hBc vs, hA⟩⟩
        rw [nc2_unit]
        exact nc2_append.2 ⟨nc2_replayable hR, h0⟩
      · cases hk

theorem walk_colc2 {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hN : NCB2 p.todo) : WalkColc2 (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement), NCB2 r → WalkColc2 (Walk.leaf chk r) := fun chk r hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk, WalkColc2 (Walk.leaf chk []) := fun chk => leafR chk [] nc2_nil
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => NCB2 l → WalkColc2 W)
      (fun s after _ hN' => leafR _ _ hN')
      (fun e _ _ f0 _ _ h => by cases h)
      (fun s _ K hK hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK (nc2_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB hN' f0 g r h => ?_)
      (fun _ => nilR _)
      p.todo [] _ (fun _ => nilR _) (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        obtain ⟨h1, h2⟩ := nc2_cons.1 hN'
        obtain ⟨hy, hn⟩ := nc2_branch h1
        refine hP b (nc2_append.2 ⟨?_, h2⟩) f0 g r hk
        cases b
        · simpa using hn
        · simpa using hy
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      obtain ⟨h1, h2⟩ := nc2_cons.1 hN'
      have hBc := nc2_dynamic hd h1
      exact dynK_colc2 (hK h2) (hB hBc) hBc h2 vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    rw [Cursor.todo_split] at hN
    exact (nc2_append.1 hN).2

open private mapNext from VeriTile.TileLang.Scale.CursorLoop in
theorem cutIn_colc2 {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)}
    (hN : NCB2 p.todo) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => NCB2 q'.todo) n := by
  unfold Unroll.cutIn at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      rw [hp] at hN
      obtain ⟨h1, hss⟩ := nc2_cons.1 hN
      rw [nc2_unit] at h1
      have hs : NCB2 (t :: S) := (nc2_append.1 h1).2
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc := resolveCut_colc2 (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              exact nc2_cons.2 ⟨by rw [nc2_unit]; exact nc2_append.2 ⟨nc2_replayable hR, hct⟩, hss⟩
            · cases hx
        · cases h
    · exact cutAfter_colc2 hN h
  · exact cutAfter_colc2 hN h


theorem k23StartTodo_colc2 (N E C A T r tx : Nat) :
    NCB2 (k23StartTodo N E C A T r tx) := by
  have e : Macro.anyNestedList k23CQ2 (k23StartTodo N E C A T r tx) =
      Macro.anyNestedList k23CQ2 (k23StartTodo 0 0 0 0 0 0 0) := rfl
  unfold NCB2
  rw [e]
  decide +kernel

theorem genK23_start_colc2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)) :
    NCB2 p.todo := by
  obtain ⟨fr, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx h
  exact k23StartTodo_colc2 N E C A T r tx

theorem genK23_next_colc2 (plan : Ops.FillPlan) (N E C T r bx tx : Nat) {p : Cursor}
    (σ : DistState) (hi : NCB2 p.todo) :
    Cursor.Conts (fun q => NCB2 q.todo) ((Unroll.program (genArgs N E C T r bx tx).worker
      (genArgs N E C T r bx tx).signalRegion (genLib plan N E C T r bx tx)).next (.ok p) σ) := by
  show Cursor.Conts _ (((Unroll.walk _ _ p _).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion p
      (genLib plan N E C T r bx tx)).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    show Cursor.Conts _ ((Unroll.cutIn _ _ (Nested.resume p fr.2) fr.1).toOption.getD .finish)
    cases hc : Unroll.cutIn (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n =>
      have hn := cutIn_colc2 (walk_colc2 _ p hi (p.frame σ) fr.1 fr.2 hr) hc
      cases n with
      | finish => trivial
      | emitGroup h t k => exact hn

def K23CurColc2 : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → NCB2 p.todo
  | .waiting _ _ k => ∀ vs p, k vs = .ok p → NCB2 p.todo

theorem genK23_reach_colc2 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {c : VeriTile.Dist.Cursor (Except String Cursor)}
    (h : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) c) : K23CurColc2 c := by
  induction h with
  | start h => intro p hp; subst hp; exact genK23_start_colc2 plan env σ₀ hN hr hbx htx h
  | @next pc σ c hpc hc ih =>
    rw [genK23_program plan env σ₀ hr hbx htx] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := genK23_next_colc2 plan N E C T r bx tx σ (ih p rfl)
      revert hc hg
      generalize (Unroll.program (genArgs N E C T r bx tx).worker (genArgs N E C T r bx tx).signalRegion
        (genLib plan N E C T r bx tx)).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg
  | fire _ _ ih => exact fun p hp => ih _ _ hp

/-- Round 28. Under `NCB2`, a tile-operator call of the code with a column buffer operand is the
`DD:91` copy. -/
theorem nc2_call {l : List Statement} (h : NCB2 l) {c : Name} {args : List Argument}
    (hs : Statement.invoke c args ∈ Statement.subsL l) : k23CallQ (.invoke c args) = Bool.false := by
  have := anyNestedList_subsL l h _ hs
  simp only [k23CQ2, Bool.or_eq_false_iff] at this
  exact this.2

/-! ### (2) The call contracts: `T.copy` writes only its destination

`threadLib_call_writes`: every contract of the per-thread library writes only cells in the
regions its operands name (`threadLibraryAt_builderStores` with that region set, #2804 P17), and a
`T.copy` contract writes only cells of its `dst` operand (the proof of
`threadCopyBuilder_stores`, which reads only `dst`). `T.clear` has the one operand `buffer`. With
`NCB2` and `ColOK`, no call of reachable code writes a column cell (`genK23_ready_colOnly`). -/

/-- CANDIDATE (round 28). **A `T.copy` contract writes only cells of its `dst` operand**. -/
theorem threadCopy_writes_dst {plan : Ops.FillPlan} {mode : TileLang.Mode} {R : VeriTile.Triton.RoundingModel}
    {a : Agent} {names : List (Name × Expr.Scalar)} {c : TileOpCall} {k : Ops.Contract}
    (h : Ops.threadCopyBuilder plan mode R a names c = .ok k) (σ : DistState) {p : Addr}
    (hp : p ∈ k.writes σ) :
    ∃ d, FromOperand names (c.operand? `dst) d ∧ p.space = d.base.space ∧ p.region = d.base.region := by
  simp only [Ops.threadCopyBuilder] at h
  obtain ⟨src, hsrc, h⟩ := Expr.bind_ok h
  obtain ⟨dst, hdst, h⟩ := Expr.bind_ok h
  split at h
  · obtain ⟨_, -, h⟩ := Expr.bind_ok h
    cases h
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
    exact ⟨dst, copySide_from hdst, rfl, rfl⟩
  · split at h
    · cases h
    · split at h
      · cases h
      · simp only [Ops.copyBuilder] at h
        by_cases hpe : ((c.operand? `src_pe).isSome || (c.operand? `dst_pe).isSome) = Bool.true
        · rw [if_pos hpe] at h
          cases h
        rw [if_neg hpe] at h
        simp only [pure_bind] at h
        obtain ⟨src', hsrc', h⟩ := Expr.bind_ok h
        obtain ⟨dst', hdst', h⟩ := Expr.bind_ok h
        split at h
        · cases h
        cases h
        obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
        exact ⟨dst', copySide_from hdst', rfl, rfl⟩

/-- CANDIDATE (round 28). **The call contracts of the per-thread library**: every write of a
contract is a cell in the region of a buffer that an operand of the call names, and a `T.copy`
contract writes only cells of its `dst` operand. -/
theorem threadLib_call_writes {ctx : Worker} {mode : TileLang.Mode} {support : Ops.GemmSupport}
    {R : VeriTile.Triton.RoundingModel} {plan : Ops.FillPlan} {f : Expr.Frame} {s : Statement}
    {k : Ops.Contract}
    (h : contractFor ctx.toContext f s ctx.agent (Ops.threadLibraryAt mode support R plan) = .ok k)
    (σ : DistState) {p : Addr} (hp : p ∈ k.writes σ) :
    ∃ m call, s.tileOpAt m = .ok call ∧
      (call.contract = `T.copy → ∃ d, FromOperand f.names (call.operand? `dst) d ∧
        p.space = d.base.space ∧ p.region = d.base.region) ∧
      ∃ key v n r, (key, some v) ∈ call.operands ∧ v.headName? = some n ∧
        (n, Expr.Scalar.region r) ∈ f.names ∧ p.space = r.base.space ∧ p.region = r.base.region := by
  simp only [contractFor] at h
  obtain ⟨call, hc, h⟩ := Expr.bind_ok h
  split at h
  · rename_i B hB
    refine ⟨_, call, hc, fun hcon => ?_, ?_⟩
    · rw [hcon] at hB
      simp only [Ops.threadLibraryAt, Option.some.injEq] at hB
      subst hB
      exact threadCopy_writes_dst h σ hp
    · let Q : Addr → Prop := fun p => ∃ key v n r, (key, some v) ∈ call.operands ∧ v.headName? = some n ∧
        (n, Expr.Scalar.region r) ∈ f.names ∧ p.space = r.base.space ∧ p.region = r.base.region
      have hQ : BaseClosed Q := by
        rintro p q hs hr ⟨key, v, n, r, h1, h2, h3, h4, h5⟩
        exact ⟨key, v, n, r, h1, h2, h3, hs.trans h4, hr.trans h5⟩
      exact threadLibraryAt_builderStores (a := ctx.agent) hQ mode support R plan _ B hB f.names call k
        (fun key v hm n hn r hr => ⟨key, v, n, r, hm, hn, hr, rfl, rfl⟩) h σ p hp
  · cases h

/-- Round 28. The `DD:91` copy binds `T.copy` with `dst := rank_prefix_matrix`, in both modes. -/
theorem copy91_call {m : TileLang.Mode} {call : TileOpCall}
    (h : (Statement.invoke `T.copy [.pos (.ident `per_rank_buffer), .pos (.ident `rank_prefix_matrix)]).tileOpAt m
      = .ok call) :
    call.contract = `T.copy ∧ call.operand? `dst = some (.ident `rank_prefix_matrix) := by
  have key : ∀ m, ((Statement.invoke `T.copy [.pos (.ident `per_rank_buffer),
      .pos (.ident `rank_prefix_matrix)]).tileOpAt m).toOption.map (fun c => (c.contract, c.operand? `dst)) =
      some (`T.copy, some (.ident `rank_prefix_matrix)) := by
    intro m; cases m <;> rfl
  have e := key m
  rw [h] at e
  simpa [Except.toOption] using e

/-- Round 28. A call that binds has a tile signature in one of the two modes. -/
theorem tileOpAt_sig {m : TileLang.Mode} {c : Name} {args : List Argument} {call : TileOpCall}
    (h : (Statement.invoke c args).tileOpAt m = .ok call) :
    ((tileSignatureAt .tileScale c).isSome || (tileSignature? c).isSome) = Bool.true := by
  cases m with
  | tileLang =>
    rw [Statement.tileOpAt_tileLang] at h
    cases hs : tileSignature? c with
    | none => simp [Statement.tileOp, hs] at h
    | some _ => simp
  | tileScale =>
    cases hs : tileSignatureAt .tileScale c with
    | none =>
      simp only [Statement.tileOpAt, hs, show (TileLang.Mode.tileScale == TileLang.Mode.tileLang) = Bool.false from rfl,
        Bool.false_eq_true, if_false] at h
      cases h
    | some _ => simp

/-- CANDIDATE (round 28). **(3) Only `DD:75` writes a column cell in a segment**: at every
reachable ready cursor but the start, of every thread of every CTA, a segment write into a global
cell of a column region is a cell of `per_rank_buffer[i, tx]` at a frame pinning `k23P` (`tx` the
thread index, `per_rank_buffer` rank `r`'s buffer). Indexed stores into other names hit no column
region (`ColOK`), and no call does: a call with a column operand is the `DD:91` copy (`NCB2`),
whose contract writes only `rank_prefix_matrix` (`threadLib_call_writes`, `copy91_call`). -/
theorem genK23_ready_colOnly (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      ∀ g, q.space = .global g → q.region ∈ k23ColRegions →
      ∃ f, PinCol (k23P N E r tx) f ∧
        q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  intro q hq g hg hcr
  have hnc : ¬ NotCol q := by
    rintro (h | h)
    · exact h g hg
    · exact h hcr
  rcases genK23_ready_cellsC plan env σ₀ hN hr hbx htx hreach hns σ q hq with
    h1 | ⟨n, cs, hs, f, hf, hc⟩ | ⟨c, args, hin, f, k, hf, hk, σ', hw⟩
  · exact absurd hg (h1 g)
  · cases hn : isCol n
    · exact absurd (indexCell_store notCol_baseClosed (colOK_storeHome hf.2 (L := [n]) (by simp [hn]))
        (by simp) hc) hnc
    · obtain ⟨rfl, rfl⟩ := genK23_ready_colStore plan env σ₀ hN hr hbx htx hreach hs hn
      exact ⟨f, hf, hc⟩
  · exfalso
    obtain ⟨m, call, hcall, hcopy, key, v, n, r', hm, hn, hr', h1, h2⟩ := threadLib_call_writes hk σ' hw
    cases hcn : isCol n
    · exact hnc (notCol_baseClosed _ _ h1 h2 (hf.2 n r' hr' hcn))
    · have hq2 := nc2_call (genK23_reach_colc2 plan env σ₀ hN hr hbx htx hreach p rfl) hin
      obtain ⟨c', args', he, hv⟩ := tileOpAt_operand hcall hm
      cases he
      have hany : (argHeadNames args).any isCol = Bool.true :=
        List.any_eq_true.2 ⟨n, mem_argHeadNames hv hn, hcn⟩
      unfold k23CallQ at hq2
      split at hq2
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        obtain ⟨hct, hdst⟩ := copy91_call hcall
        obtain ⟨d, ⟨w, n', r₀, hw', hn', hm', e1, e2⟩, d1, d2⟩ := hcopy hct
        rw [hdst] at hw'
        cases hw'
        simp only [Value.headName?, Option.some.injEq] at hn'
        subst hn'
        exact hnc (notCol_baseClosed _ _ (d1.trans e1) (d2.trans e2)
          (hf.2 _ r₀ hm' (by simp [isCol])))
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        rw [tileOpAt_sig hcall, hany] at hq2
        cases hq2
      · rename_i hx
        exact hx c args rfl

/-- CANDIDATE (round 28). **The column cells a segment writes, by owner**: at every reachable
ready cursor but the start, of thread `tx'` of CTA `bx` on rank `r'`, a segment write into a
column cell of `(r, tx)` (`K23Col`) is a `per_rank_buffer` cell of `r`'s own rank (`r' = r`,
`tx < N`, a cell `prbAddr N r tx j`), written by `DD:75` at a frame pinning `k23P N E r' tx'`.
No segment writes a `per_expert_buffer` column cell. -/
theorem genK23_ready_colOwner (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r' bx tx' : Nat} (hr : r' < N) (hbx : bx < N + 1)
    (htx : tx' < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r' bx tx') (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r' bx tx') ≠ some (.ok p)) (σ : DistState)
    {q : Addr} (hq : q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' bx tx')).segment (.ok p)).writes σ)
    {r tx : Nat} (hc : K23Col N E r tx q) :
    r' = r ∧ tx < N ∧ (∃ j < N, q = prbAddr N r tx j) ∧ ∃ f, PinCol (k23P N E r' tx') f ∧
      q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  have hg : q.space = .global r := by
    rcases hc with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> rfl
  obtain ⟨f, hf, hcell⟩ := genK23_ready_colOnly plan env σ₀ hN hr hbx htx hreach hns σ q hq r hg (k23Col_region hc)
  obtain ⟨e1, e2⟩ := indexCell_pinned hf.1 (n := `per_rank_buffer) (r := view r' "per_rank_buffer" [N, N])
    (by simp [k23P, k23Pb]) hcell
  rcases hc with ⟨hlt, j, hj, rfl⟩ | ⟨-, j, -, rfl⟩
  · simp only [prbAddr, view, Space.global.injEq] at e1
    exact ⟨e1.symm, hlt, ⟨j, hj, rfl⟩, f, hf, hcell⟩
  · simp [pebAddr, view] at e2

/-! ## Round 29: the start segment of CTA 0, the writer of a column cell, and `K23SegCol` reduced -/

/-- Round 29. The start prefix of a K23 thread: `occ0`, the launch facts, `DD:56` and `DD:57`. -/
def k23PreS (N E C A T r tx : Nat) : List Statement :=
  k23F1 N E C A T ++ ([rankL r] ++ (k23F2 N ++ ([tidL tx] ++ [lanes])))

/-- Round 29. The pins of the start segment of CTA 0: `bx` and the two column buffers. -/
def k23P0 (N E r : Nat) : List (Name × Expr.Scalar) := (`bx, .integer 0) :: k23Pb N E r

theorem mem_subsL_of : ∀ {l : List Statement} {s t : Statement}, s ∈ l → t ∈ s.subs →
    t ∈ Statement.subsL l
  | _ :: _, _, _, .head _, ht => by simp [Statement.subsL, ht]
  | _ :: _, _, _, .tail _ hs, ht => by
    simp only [Statement.subsL, List.mem_append]; exact .inr (mem_subsL_of hs ht)

theorem k23PreS_npb (N E C A T r tx : Nat) :
    NPB [`bx, `per_rank_buffer, `per_expert_buffer] (k23PreS N E C A T r tx) := by
  have e : Macro.anyNestedList (pinQ [`bx, `per_rank_buffer, `per_expert_buffer]) (k23PreS N E C A T r tx) =
      Macro.anyNestedList (pinQ [`bx, `per_rank_buffer, `per_expert_buffer]) (k23PreS 0 0 0 0 0 0 0) := rfl
  unfold NPB; rw [e]; decide +kernel

/-- Round 29. No statement of `l` stores into a column buffer. -/
def noColStore (l : List Statement) : Bool :=
  l.all fun s => match s with
    | .assign (.index n _) _ => !isCol n
    | .update (.index n _) _ _ => !isCol n
    | _ => Bool.true

theorem noColStore_storeAt {l : List Statement} (h : noColStore l = Bool.true) {n : Name}
    {cs : List Index} (hs : StoreAt l n cs) : isCol n = Bool.false := by
  rcases hs with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · simpa using List.all_eq_true.1 h _ hx
  · simpa using List.all_eq_true.1 h _ hx

theorem k23PreS_noColStore (N E C A T r tx : Nat) :
    noColStore (Statement.subsL (k23PreS N E C A T r tx)) = Bool.true := by
  have e : noColStore (Statement.subsL (k23PreS N E C A T r tx)) =
      noColStore (Statement.subsL (k23PreS 0 0 0 0 0 0 0)) := rfl
  rw [e]; decide +kernel

theorem k23PreS_nc2 (N E C A T r tx : Nat) : NCB2 (k23PreS N E C A T r tx) := by
  have h := k23StartTodo_colc2 N E C A T r tx
  unfold k23StartTodo at h
  rw [k23Pre_eq] at h
  exact (nc2_append.1 h).1

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {L : List Statement}

/-- Round 29. A walk over a plain prefix keeps an invariant that each statement keeps. -/
theorem walkL_plain_pinW {I O : Expr.Frame → Prop} {Q : Addr → Prop} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} :
    ∀ (l after : List Statement) (K : Walk), l.all (plainTop signals) = Bool.true →
      (∀ s ∈ l, FxPin I I Q (stmtFx ctx s lib)) → WalkPin I O Q K →
        WalkPin I O Q (Unroll.walkL ctx signals chk l after K lib)
  | [], _, _, _, _, hK => hK
  | s :: ss, after, K, hl, hs, hK => by
    simp only [List.all_cons, Bool.and_eq_true] at hl
    have hK' := walkL_plain_pinW (chk := chk) ss after K hl.2 (fun t ht => hs t (by simp [ht])) hK
    have h := hl.1
    simp only [plainTop, Bool.and_eq_true, Bool.not_eq_true', Option.isNone_iff_eq_none] at h
    simp only [Unroll.walkL]
    cases s
    case branch => simp at h
    all_goals
      simp only [Unroll.walkS, Unroll.plain, h.1.1, h.1.2, Bool.false_eq_true, if_false]
      split
      · exact WalkPin.fail _
      · exact WalkPin.seq (hs _ (by simp)) hK'

/-- Round 29. **The walk of a CTA 0 start cursor** keeps `PinCol (k23P0 …)` and writes only cells
of `CellOfC` over the start prefix: the walk runs the prefix, takes the `bx == 0` arm and stops
at the `DD:61` rendezvous. -/
theorem start0_walkPin (layout : Addr → Option Frontend.SignalRegion.Reading) (fr : Expr.Frame)
    (N E C A T r tx : Nat) :
    WalkPin (PinCol (k23P0 N E r)) (PinCol (k23P0 N E r))
      (· ∈ CellOfC ctx lib (k23P0 N E r) (Statement.subsL (k23PreS N E C A T r tx)))
      (Unroll.walk ctx layout (Cursor.start fr (k23StartTodo N E C A T r tx) []) lib) := by
  have hA : NoPinBind (k23P0 N E r) (Statement.subsL (k23PreS N E C A T r tx)) :=
    npb_noPinBind (Ns := [`bx, `per_rank_buffer, `per_expert_buffer])
      (fun x hx => by simp [k23P0, k23Pb] at hx; rcases hx with rfl | rfl | rfl <;> simp)
      (k23PreS_npb N E C A T r tx)
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_pinCol _) ?_
    show WalkPin _ _ _ (Unroll.walkL ctx [] _ (((occ0 :: factsL N E C A T r) ++ [tidL tx]) ++ lanes :: [k23BrW]) [] _ lib)
    rw [k23Pre_eq, walkL_appendU]
    refine walkL_plain_pinW _ _ _ (k23Pre_plain N E C A T r tx)
      (fun s hs => stmtFx_pinCol hA s fun t ht => mem_subsL_of hs ht) ?_
    show WalkPin _ _ _ (Unroll.walkS ctx [] _ k23BrW ([] ++ []) (Unroll.walkL ctx [] _ [] [] _ lib) lib)
    rw [show k23BrW = .branch (.binary .eq (.ident `bx) (.integer 0)) (bx0 Bool.true) bxRestW from rfl]
    simp only [Unroll.walkS]
    rw [if_neg (by decide +kernel), if_pos (by decide +kernel)]
    refine WalkPin.cond fun f v hf hv => ?_
    have hbx : f.names.lookup `bx = some (.integer 0) := hf.1 `bx _ (by simp [k23P0])
    have hc : Expr.eval f (.binary .eq (.ident `bx) (.integer 0)) = .ok (.boolean Bool.true) := by
      simp [Expr.eval, hbx]; rfl
    rw [hc] at hv
    cases hv
    exact WalkPin.leaf (fun _ h => h.1) _ _
  · rename_i hc
    exact absurd (k23Start_code N E C A T r tx) hc

end

/-- Round 29. No statement of `l` is a `T.copy` call. -/
def noCopy (l : List Statement) : Bool :=
  l.all fun s => match s with
    | .invoke c _ => c != `T.copy
    | _ => Bool.true

/-- CANDIDATE (round 29). **The start segment of CTA 0 writes no column cell**: every cell it
writes is local or outside the two column regions. The walk stops at `DD:61` (`start0_walkPin`);
the prefix stores into no column buffer (`k23PreS_noColStore`), its calls have no column operand
but the `DD:91` form (`k23PreS_nc2`), and the start frame satisfies `ColOK`. -/
theorem genK23_start0_notCol (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) {p : Cursor}
    (h : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).writes σ,
      NotCol q := by
  have hc0 := genK23_start_colOKc plan env σ₀ hN hr (by omega) htx h
  obtain ⟨fr0, hf, rfl⟩ := genK23_start_eq plan env σ₀ hN hr (by omega) htx h
  rw [genK23_program plan env σ₀ hr (by omega) htx]
  intro q hq
  have hcell := (start0_walkPin (ctx := (genArgs N E C T r 0 tx).worker) (lib := genLib plan N E C T r 0 tx)
    (genArgs N E C T r 0 tx).signalRegion (wFrame r 0 tx fr0) N E C A T r tx).writes
    { (Cursor.start (wFrame r 0 tx fr0) (k23StartTodo N E C A T r tx) []).frame (.single default) with memory := σ }
    ⟨by
      have hfr := toExecFrame_eq hf
      subst hfr
      intro n v hm
      simp only [k23P0, k23Pb, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hm
      rcases hm with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rfl, hc0⟩ q hq
  rcases hcell with h1 | ⟨n, cs, hs, f, hf, hc⟩ | ⟨c, args, hin, f, k, hf, hk, σ', hw⟩
  · exact .inl h1
  · exact indexCell_store notCol_baseClosed (colOK_storeHome hf.2 (L := [n])
      (by simp [noColStore_storeAt (k23PreS_noColStore N E C A T r tx) hs])) (by simp) hc
  · obtain ⟨m, call, hcall, hcopy, key, v, n, r', hm, hn, hr', h1, h2⟩ := threadLib_call_writes hk σ' hw
    cases hcn : isCol n
    · exact notCol_baseClosed _ _ h1 h2 (hf.2 n r' hr' hcn)
    · exfalso
      have hq2 := nc2_call (k23PreS_nc2 N E C A T r tx) hin
      obtain ⟨c', args', he, hv⟩ := tileOpAt_operand hcall hm
      cases he
      have hany : (argHeadNames args).any isCol = Bool.true :=
        List.any_eq_true.2 ⟨n, mem_argHeadNames hv hn, hcn⟩
      unfold k23CallQ at hq2
      split at hq2
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        -- the `DD:91` copy is not in the prefix
        have hcp : noCopy (Statement.subsL (k23PreS N E C A T r tx)) = Bool.true := by
          have e : noCopy (Statement.subsL (k23PreS N E C A T r tx)) =
              noCopy (Statement.subsL (k23PreS 0 0 0 0 0 0 0)) := rfl
          rw [e]; decide +kernel
        have := List.all_eq_true.1 hcp _ hin
        simp at this
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        rw [tileOpAt_sig hcall, hany] at hq2
        cases hq2
      · rename_i hx
        exact hx c args rfl


/-- CANDIDATE (round 29). **(1) Only `DD:75` writes a column cell in a segment, the start of CTA 0
included**: `genK23_ready_colOnly` at every reachable ready cursor of CTA 0, and at every one
but the start of a CTA `bx ≥ 1` (held for #2887). -/
theorem genK23_ready_colOnlyZ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : bx = 0 ∨ (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p))
    (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      ∀ g, q.space = .global g → q.region ∈ k23ColRegions →
      ∃ f, PinCol (k23P N E r tx) f ∧
        q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  intro q hq g hg hcr
  by_cases hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) = some (.ok p)
  · rcases hns with rfl | hns
    · rcases genK23_start0_notCol plan env σ₀ hN hr htx hs σ q hq with h | h
      · exact absurd hg (h g)
      · exact absurd hcr h
    · exact absurd hs hns
  · exact genK23_ready_colOnly plan env σ₀ hN hr hbx htx hreach hs σ q hq g hg hcr

open private Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
/-- Round 29. The cell of `n[x, t]` at a frame binding `n` to a dense `R × C` buffer and `t` to
`c`: `c < C`, and the cell is in row `i < R`, column `c`. -/
theorem indexCell_idx2 {f : Expr.Frame} {n t : Name} {v : Expr.Region} {R C c : Nat} {iv : Value}
    (hb : f.names.lookup n = some (.region v)) (hax : v.axes = Expr.denseAxes [R, C])
    (ht : f.names.lookup t = some (.integer (c : Int))) {q : Addr}
    (hq : q ∈ Expr.indexCell f n [.atIndex iv, .atIndex (.ident t)]) :
    c < C ∧ ∃ i < R, q = {v.base with offset := v.base.offset + i * C + c} := by
  obtain ⟨b, ax, dt, i64⟩ := v
  simp only at hax
  subst hax
  unfold Expr.indexCell at hq
  split at hq
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hq
    subst hq
    cases hi : Expr.eval f iv with
    | error e => simp [Expr.lookupView, hb, Expr.subscripts, hi, bind, Except.bind] at hd
    | ok x =>
      cases x with
      | integer z | int64 z =>
        simp [Expr.lookupView, hb, Expr.subscripts, hi, eval_ident ht, Expr.integer, Expr.Region.select,
          Expr.denseAxes, bind, Except.bind, pure, Except.pure] at hd
        by_cases hz : 0 ≤ z ∧ z < (R : Int)
        · by_cases hcC : c < C
          · simp [hz, hcC] at hd
            subst hd
            exact ⟨hcC, z.toNat, by omega, rfl⟩
          · simp [hz, hcC] at hd
        · simp [hz] at hd
      | _ => simp [Expr.lookupView, hb, Expr.subscripts, hi, Expr.integer, bind, Except.bind] at hd
  · simp at hq

theorem mod_row {N a b : Nat} (hb : b < N) : (a * N + b) % N = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

/-- CANDIDATE (round 29). **The column cells a segment writes, by owner, with the thread**: at every
reachable ready cursor of CTA 0, and at every one but the start of a CTA `bx ≥ 1`, of thread `tx'`
on rank `r'`, a segment write into a column cell of `(r, tx)` is a `DD:75` cell of the writer's own
rank and own column: `r' = r`, `tx' = tx`, `tx < N`, a cell `prbAddr N r tx j`. -/
theorem genK23_ready_colOwnerZ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r' bx tx' : Nat} (hr : r' < N) (hbx : bx < N + 1)
    (htx : tx' < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r' bx tx') (.ready (.ok p)))
    (hns : bx = 0 ∨ (genK23Launch plan env σ₀ N E C A T).start (genAgent r' bx tx') ≠ some (.ok p))
    (σ : DistState) {q : Addr}
    (hq : q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' bx tx')).segment (.ok p)).writes σ)
    {r tx : Nat} (hc : K23Col N E r tx q) :
    r' = r ∧ tx' = tx ∧ tx < N ∧ (∃ j < N, q = prbAddr N r tx j) ∧ ∃ f, PinCol (k23P N E r' tx') f ∧
      q ∈ Expr.indexCell f `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  have hg : q.space = .global r := by
    rcases hc with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> rfl
  obtain ⟨f, hf, hcell⟩ := genK23_ready_colOnlyZ plan env σ₀ hN hr hbx htx hreach hns σ q hq r hg
    (k23Col_region hc)
  have hb : f.names.lookup `per_rank_buffer = some (.region (view r' "per_rank_buffer" [N, N])) :=
    hf.1 _ _ (by simp [k23P, k23Pb])
  have ht : f.names.lookup `tx = some (.integer (tx' : Int)) := hf.1 _ _ (by simp [k23P])
  obtain ⟨hlt', i, -, e⟩ := indexCell_idx2 hb rfl ht hcell
  rcases hc with ⟨hlt, j, hj, rfl⟩ | ⟨-, j, -, rfl⟩
  · simp only [prbAddr, view, Addr.mk.injEq, Space.global.injEq, Nat.zero_add] at e
    obtain ⟨e1, -, e2⟩ := e
    have e3 := congrArg (· % N) e2
    simp only [mod_row hlt, mod_row hlt'] at e3
    exact ⟨e1.symm, e3.symm, hlt, ⟨j, hj, rfl⟩, f, hf, hcell⟩
  · simp [pebAddr, view] at e

theorem k23Col_not_notCol {N E r tx : Nat} {q : Addr} (h : K23Col N E r tx q) : ¬ NotCol q := by
  have hg : q.space = .global r := by rcases h with ⟨-, j, -, rfl⟩ | ⟨-, j, -, rfl⟩ <;> rfl
  rintro (h' | h')
  · exact h' r hg
  · exact h' (k23Col_region h)

/-- Round 29. **The start segments of the CTAs `bx ≥ 1` write no column cell** (named; held for
#2887). -/
def K23RestStartCol (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx p, 1 ≤ bx → l.start (genAgent r bx tx) = some (.ok p) → ∀ σ,
    ∀ q ∈ ((l.program (genAgent r bx tx)).segment (.ok p)).writes σ, NotCol q

/-- Round 29. **The position clause of the columns** (named, on the runs): a ready thread `tx` of
CTA `bx` on rank `r` whose segment writes a column cell of `(r, tx)` is in CTA 0, has `|k23Own3|`
own entries, and its next event is the `DD:87` arrival. `K23SegCol` with the writer fixed to the
column's own rank and thread. -/
def K23ColPos (N E r tx : Nat) (l : Dist.Launch (Except String Cursor)) (σ : DistState) : Prop :=
  ∀ sched c, Run l (l.initial σ) sched c → ∀ bx pc, c.pc (genAgent r bx tx) = some (.ready pc) →
    ∀ q ∈ ((l.program (genAgent r bx tx)).segment pc).writes c.mem, K23Col N E r tx q →
      bx = 0 ∧ (ownOf (genAgent r 0 tx) c.trace).length = (k23Own3 N E r tx).length ∧
        ∃ e t k, (l.program (genAgent r 0 tx)).next pc c.mem = .emitGroup e t k ∧ e.event = k23Arr r

/-- CANDIDATE (round 29). **(2) `K23SegCol` reduced to the position clause**: a writer of a column
cell of `(r, tx)` is thread `tx` of rank `r` (`genK23_ready_colOwnerZ`), so `K23SegCol` follows from
`K23ColPos` (which CTA, and where in its run) and `K23RestStartCol` (the start segments of the
CTAs `bx ≥ 1`, held for #2887). -/
theorem genK23_segCol_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} {σ : DistState}
    (hst : K23RestStartCol (genK23Launch plan env σ₀ N E C A T))
    (hpos : K23ColPos N E r tx (genK23Launch plan env σ₀ N E C A T) σ) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run a pc hpc q hq hc
  have hreach := (run_reach run).1 a _ hpc
  obtain ⟨pc0, hs⟩ := pcReach_started hreach
  obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
  cases pc with
  | error e =>
    rw [genK23_program plan env σ₀ hr' hbx htx'] at hq
    simp [Unroll.program] at hq
  | ok p =>
    have hns : bx = 0 ∨ (genK23Launch plan env σ₀ N E C A T).start (genAgent r' bx tx') ≠ some (.ok p) := by
      by_cases hb : bx = 0
      · exact .inl hb
      · exact .inr fun h' => k23Col_not_notCol hc (hst r' bx tx' p (by omega) h' c.mem q hq)
    obtain ⟨e1, e2, -⟩ := genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach hns c.mem hq hc
    subst e1 e2
    obtain ⟨rfl, h2, h3⟩ := hpos sched c run bx (.ok p) hpc q hq hc
    exact ⟨rfl, h2, h3⟩

/-- CANDIDATE (round 29). **The reachability premises shown at the `N = 2` witness** (vacuity
sweep): the cursor invariant `hinv`, `K23GrpNT`, `K23SegNT`, `K23FootReach`, `K23CasReach`, the
rosters and the two input premises hold at the `N = 2` instance (`E = 2`, `C = A = T = 1`) from
the all-zero memory. -/
theorem k23N2_premises_sat (e : Dist.Launch Unit) (σ₀ : DistState) :
    (∀ a p, PCReach (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) a (.ready (.ok p)) →
      K23NTInv k23StartNames p) ∧
    K23GrpNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    K23SegNT (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    K23FootReach (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    K23CasReach (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    K23Roster 2 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) ∧
    ∀ r tx, K23NTIn 2 2 r tx zeroMem ∧ K23MixIn 2 2 1 r tx (fun _ => k23Zero) zeroMem :=
  have hN : (2 : Nat) < int32Limit := by norm_num [int32Limit]
  ⟨genK23_hinv _ _ _ hN, genK23_grpNT _ _ _ hN, genK23_segNT _ _ _ hN, genK23_footReach_all _ _ _ 2 2 1 1 1,
    genK23_casReach_all _ _ _ 2 2 1 1 1, k23N2_roster_sat e σ₀, k23N2_inputs⟩

#axiomsClean walk_pinCol
#axiomsClean program_segment_cellsC
#axiomsClean walk_colOK
#axiomsClean genK23_start_colOK
#axiomsClean genK23_next_colOK
#axiomsClean genK23_reach_colOK
#axiomsClean genK23_ready_cellsC
#axiomsClean resolveCut_colc2
#axiomsClean walk_colc2
#axiomsClean cutIn_colc2
#axiomsClean genK23_reach_colc2
#axiomsClean nc2_call
#axiomsClean threadCopy_writes_dst
#axiomsClean threadLib_call_writes
#axiomsClean copy91_call
#axiomsClean tileOpAt_sig
#axiomsClean genK23_ready_colOnly
#axiomsClean genK23_ready_colOwner
#print axioms walk_pinCol
#print axioms program_segment_cellsC
#print axioms walk_colOK
#print axioms genK23_start_colOK
#print axioms genK23_next_colOK
#print axioms genK23_reach_colOK
#print axioms genK23_ready_cellsC
#print axioms resolveCut_colc2
#print axioms walk_colc2
#print axioms cutIn_colc2
#print axioms genK23_reach_colc2
#print axioms nc2_call
#print axioms threadCopy_writes_dst
#print axioms threadLib_call_writes
#print axioms copy91_call
#print axioms tileOpAt_sig
#print axioms genK23_ready_colOnly
#print axioms genK23_ready_colOwner

#axiomsClean walkL_plain_pinW
#axiomsClean start0_walkPin
#axiomsClean genK23_start0_notCol
#axiomsClean genK23_ready_colOnlyZ
#axiomsClean indexCell_idx2
#axiomsClean genK23_ready_colOwnerZ
#axiomsClean genK23_segCol_of
#axiomsClean k23N2_premises_sat
#print axioms walkL_plain_pinW
#print axioms start0_walkPin
#print axioms genK23_start0_notCol
#print axioms genK23_ready_colOnlyZ
#print axioms indexCell_idx2
#print axioms genK23_ready_colOwnerZ
#print axioms genK23_segCol_of
#print axioms k23N2_premises_sat


/-! ## Round 30: the walk bound over the statements run before the first stop -/

/-- Round 30. `Unroll.walkL_rec` with the fact that a statement the walk runs is no stop. -/
theorem walkL_recS (ctx : Worker) (signals : List Name) (chk : List Statement → Expr.Frame → Except String Unit)
    (lib : Ops.Library) (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Unroll.stop signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, Unroll.stop signals s = Bool.false → P K after →
      P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      Unroll.stop signals (.branch c yes no) = Bool.false →
      (∀ b : Bool, k (.boolean b) = Unroll.walkL ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (Unroll.walkL ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (loop : ∀ s after K l i B, Unroll.stop signals s = Bool.false → Unroll.dynamic? signals s = some (l, i, B) →
      P K after →
      P (Unroll.walkL ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (Unroll.dynPlan l i) (planReads · l)
        (Unroll.dynK ctx signals chk i B (Unroll.walkL ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (done : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (Unroll.walkL ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (Unroll.walkL ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (Unroll.walkS ctx signals chk s (ss ++ after) (Unroll.walkL ctx signals chk ss after K lib) lib)
      (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [Unroll.walkS]
      split
      next h => exact leaf _ _ h
      next h0 =>
      have h0' : Unroll.stop signals (.branch c yes no) = Bool.false := by simpa using h0
      split
      · refine branch c yes no _ _ _ h0' (fun b => by cases b <;> rfl)
          (fun v hv => ?_) (fun b => ?_)
        · cases v with
          | boolean b => exact absurd rfl (hv b)
          | _ => rfl
        · have hy : sizeOf yes < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          have hno : sizeOf no < n := by
            subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega
          cases b
          · exact ih _ hno no rfl _ _ hss
          · exact ih _ hy yes rfl _ _ hss
      · exact step _ _ _ h0' hss
    case loop bs it args body =>
      simp only [Unroll.walkS, Unroll.plain]
      split
      next h => exact leaf _ _ h
      next h0 =>
      have h0' : Unroll.stop signals (.loop bs it args body) = Bool.false := by simpa using h0
      split
      · rename_i l i B hd
        have hB : body = B := by
          obtain ⟨_, _, _, h, -⟩ := Unroll.dynamic_shape hd
          injection h with _ _ _ h
        subst hB
        have hb : sizeOf body < n := by
          subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega
        have hw := ih _ hb body rfl [] _ done
        rw [List.append_nil] at hw
        exact loop _ _ _ _ _ _ h0' hd hss hw
      split
      · exact fail _ _
      · exact step _ _ _ h0' hss
    all_goals
      simp only [Unroll.walkS, Unroll.plain, Unroll.dynamic?]
      split
      next h => exact leaf _ _ h
      next h0 =>
      split
      · exact fail _ _
      · exact step _ _ _ (by simpa using h0) hss

theorem site_false_of_stop {signals : List Name} {s : Statement} (h : Unroll.stop signals s = Bool.false) :
    Cursor.site signals s = Bool.false := by
  unfold Unroll.stop at h; simp only [Bool.or_eq_false_iff] at h; exact h.1

theorem tw_cons {signals : List Name} {s : Statement} (l : List Statement)
    (h : Cursor.site signals s = Bool.false) :
    (s :: l).takeWhile (fun s => !Cursor.site signals s) = s :: l.takeWhile (fun s => !Cursor.site signals s) := by
  simp [h]

theorem tw_append_mem {q : Statement → Bool} : ∀ (l m : List Statement) {t : Statement},
    t ∈ Statement.subsL ((l ++ m).takeWhile q) → t ∈ Statement.subsL l ∨ t ∈ Statement.subsL (m.takeWhile q)
  | [], m, t, h => .inr h
  | s :: ss, m, t, h => by
    simp only [List.cons_append, List.takeWhile_cons] at h
    split at h
    · simp only [Statement.subsL, List.mem_append] at h
      rcases h with h | h
      · exact .inl (by simp [Statement.subsL, h])
      · rcases tw_append_mem ss m h with h | h
        · exact .inl (by simp [Statement.subsL, h])
        · exact .inr h
    · simp [Statement.subsL] at h

section
variable {ctx : Worker} {lib : Ops.Library} {P : List (Name × Expr.Scalar)} {L : List Statement}

/-- Round 30. `flat_pinCol` with the bound over the cursor's code only. -/
theorem flat_pinColW (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.code, t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (Nested.flat ctx layout p lib) := by
  have h : FxPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (p.checkedEffect ctx layout lib) := by
    unfold Cursor.checkedEffect Cursor.effect
    refine FxPin.seq ?_ (FxPin.cond fun _ _ _ _ => FxPin.ok fun _ h => h.1)
    split
    · exact FxPin.fail _
    · rename_i code hc
      have : code = p.code := by
        unfold Cursor.localPrefix at hc
        split at hc
        · cases hc
        · cases hc; rfl
      subst this
      exact FxPin.seq (writeback_pinCol _) (stmtsFx_pinCol hA _ hL)
  refine ⟨fun f f' hs hr => ?_, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

/-- CANDIDATE (round 30). **The walk bound before the first stop**: `walk_pinCol` with the bound
over the statements of the cursor's code (`p.code`, the statements before the first site) only. -/
theorem walk_pinColW (hA : NoPinBind P L) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (hL : ∀ t ∈ Statement.subsL p.code, t ∈ L) :
    WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkPin.seq (writeback_pinCol _) ?_
    refine walkL_recS ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => (∀ t ∈ Statement.subsL (l.takeWhile fun s => !Cursor.site p.signals s), t ∈ L) →
        WalkPin (PinCol P) (PinCol P) (· ∈ CellOfC ctx lib P L) W)
      (fun s after _ _ => WalkPin.leaf (fun _ h => h) _ _)
      (fun e _ _ => WalkPin.fail e)
      (fun s after _ hst hK hL => by
        rw [tw_cons _ (site_false_of_stop hst)] at hL
        exact WalkPin.seq
          (stmtFx_pinCol hA s fun t h => hL t (by simp [Statement.subsL, h]))
          (hK fun t h => hL t (by simp [Statement.subsL, h])))
      (fun c yes no after K k hst hb hv hP hL => ?_)
      (fun s after K l i B hst hd hK hB hL => by
        rw [tw_cons _ (site_false_of_stop hst)] at hL
        exact WalkPin.cond fun f vs _ hvs =>
          WalkPin.mono (dynK_pinCol (hA s (hL s (by simp [Statement.subsL, Statement.mem_subs_self])) i
              (Unroll.dynamic_binder hd))
            (hK fun t h => hL t (by simp [Statement.subsL, h]))
            (hB fun t h => hL t (by simp [Statement.subsL,
              Unroll.dynamic_subs hd t (Statement.subsL_takeWhile _ _ t h)])) vs)
            (fun _ h => h.1) (fun _ h => h))
      (fun _ => WalkPin.leaf (fun _ h => h) _ _) p.todo [] _ (fun _ => WalkPin.leaf (fun _ h => h) _ _)
      (by simpa [Cursor.code] using hL)
    rw [tw_cons _ (site_false_of_stop hst)] at hL
    refine WalkPin.cond fun _ v _ _ => WalkPin.mono ?_ (fun _ h => h.1) (fun _ h => h)
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      refine hP b fun t ht => hL t ?_
      rcases tw_append_mem _ _ ht with ht | ht
      · simp only [Statement.subsL, Statement.subs, List.mem_append, List.mem_cons]
        cases b <;> simp_all
      · simp only [Statement.subsL, List.mem_append]; exact .inr ht
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkPin.fail _
  · exact flat_pinColW hA layout p hL

/-- CANDIDATE (round 30). **The segment, bounded by the code before the first stop**:
`program_segment_cellsC` over `p.code` instead of `p.todo`. -/
theorem program_segment_cellsW (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hp : ∀ n v, (n, v) ∈ P → p.names.lookup n = some v) (hc : ColOK p.names)
    (hA : NoPinBind P (Statement.subsL p.code)) (σ : DistState) :
    ∀ q ∈ ((Unroll.program ctx layout lib).segment (.ok p)).writes σ,
      q ∈ CellOfC ctx lib P (Statement.subsL p.code) := by
  intro q hq
  exact (walk_pinColW hA layout p (fun _ h => h)).writes { p.frame (.single default) with memory := σ }
    ⟨hp, hc⟩ q hq

end


/-! ### Round 30: the column cells of a reachable segment come from its code before the first stop -/

/-- CANDIDATE (round 30). `genK23_ready_cellsC` over the code before the first stop (`p.code`). -/
theorem genK23_ready_cellsW (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      q ∈ CellOfC (genArgs N E C T r bx tx).worker (genLib plan N E C T r bx tx) (k23P N E r tx)
        (Statement.subsL p.code) := by
  rcases genK23_reach_pin plan env σ₀ hN hr hbx htx hreach p rfl with hs | ⟨-, hN', hpin⟩
  · exact absurd hs hns
  rw [genK23_program plan env σ₀ hr hbx htx]
  exact program_segment_cellsW _ p hpin (genK23_reach_colOK plan env σ₀ hN hr hbx htx hreach p rfl)
    (fun s hs => (npb_noPinBind (k23P_names N E r tx) hN') s (Statement.subsL_takeWhile _ _ s hs)) σ

theorem storeAt_code {p : Cursor} {n : Name} {cs : List Index} (hs : StoreAt (Statement.subsL p.code) n cs) :
    StoreAt (Statement.subsL p.todo) n cs := by
  rcases hs with ⟨x, hx⟩ | ⟨o, x, hx⟩
  · exact .inl ⟨x, Statement.subsL_takeWhile _ _ _ hx⟩
  · exact .inr ⟨o, x, Statement.subsL_takeWhile _ _ _ hx⟩

/-- CANDIDATE (round 30). **(1) The walk bound**: at every reachable ready cursor but the start, of
every thread of every CTA, a segment write into a global cell of a column region comes from a
`DD:75` store `per_rank_buffer[i, tx]` among the statements the walk runs before its first stop
(`p.code`). `genK23_ready_colOnly` bounded the same writes by the cursor's whole code. -/
theorem genK23_ready_colCode (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p)) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      ∀ g, q.space = .global g → q.region ∈ k23ColRegions →
      StoreAt (Statement.subsL p.code) `per_rank_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)] := by
  intro q hq g hg hcr
  have hnc : ¬ NotCol q := by
    rintro (h | h)
    · exact h g hg
    · exact h hcr
  rcases genK23_ready_cellsW plan env σ₀ hN hr hbx htx hreach hns σ q hq with
    h1 | ⟨n, cs, hs, f, hf, hc⟩ | ⟨c, args, hin, f, k, hf, hk, σ', hw⟩
  · exact absurd hg (h1 g)
  · cases hn : isCol n
    · exact absurd (indexCell_store notCol_baseClosed (colOK_storeHome hf.2 (L := [n]) (by simp [hn]))
        (by simp) hc) hnc
    · obtain ⟨rfl, rfl⟩ := genK23_ready_colStore plan env σ₀ hN hr hbx htx hreach (storeAt_code hs) hn
      exact hs
  · exfalso
    have hin' : Statement.invoke c args ∈ Statement.subsL p.todo := Statement.subsL_takeWhile _ _ _ hin
    obtain ⟨m, call, hcall, hcopy, key, v, n, r', hm, hn, hr', h1, h2⟩ := threadLib_call_writes hk σ' hw
    cases hcn : isCol n
    · exact hnc (notCol_baseClosed _ _ h1 h2 (hf.2 n r' hr' hcn))
    · have hq2 := nc2_call (genK23_reach_colc2 plan env σ₀ hN hr hbx htx hreach p rfl) hin'
      obtain ⟨c', args', he, hv⟩ := tileOpAt_operand hcall hm
      cases he
      have hany : (argHeadNames args).any isCol = Bool.true :=
        List.any_eq_true.2 ⟨n, mem_argHeadNames hv hn, hcn⟩
      unfold k23CallQ at hq2
      split at hq2
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        obtain ⟨hct, hdst⟩ := copy91_call hcall
        obtain ⟨d, ⟨w, n', r₀, hw', hn', hm', e1, e2⟩, d1, d2⟩ := hcopy hct
        rw [hdst] at hw'
        cases hw'
        simp only [Value.headName?, Option.some.injEq] at hn'
        subst hn'
        exact hnc (notCol_baseClosed _ _ (d1.trans e1) (d2.trans e2)
          (hf.2 _ r₀ hm' (by simp [isCol])))
      · rename_i heq
        injection heq with e1 e2
        subst e1 e2
        rw [tileOpAt_sig hcall, hany] at hq2
        cases hq2
      · rename_i hx
        exact hx c args rfl

/-- CANDIDATE (round 30). **A cursor whose code before the first stop stores into no column buffer
writes no column cell** (reachable, not the start; any thread of any CTA). -/
theorem genK23_ready_notColCode (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r bx tx : Nat} (hr : r < N) (hbx : bx < N + 1)
    (htx : tx < 128) {p : Cursor}
    (hreach : PCReach (genK23Launch plan env σ₀ N E C A T) (genAgent r bx tx) (.ready (.ok p)))
    (hns : (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p))
    (hnc : noColStore (Statement.subsL p.code) = Bool.true) (σ : DistState) :
    ∀ q ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r bx tx)).segment (.ok p)).writes σ,
      NotCol q := by
  intro q hq
  by_cases hg : ∃ g, q.space = .global g
  · obtain ⟨g, hg⟩ := hg
    by_cases hcr : q.region ∈ k23ColRegions
    · have := noColStore_storeAt hnc (genK23_ready_colCode plan env σ₀ hN hr hbx htx hreach hns σ q hq g hg hcr)
      simp [isCol] at this
    · exact .inr hcr
  · exact .inl fun g h => hg ⟨g, h⟩

/-! ### Round 30: the walk of one agent's own events with a cursor clause -/

/-- Round 30. **`UWalk` with a cursor clause**: as `UWalk`, but every program state the walk
reaches with a nonempty rest `w` (the head event included) satisfies `Q w`. -/
inductive UWalkQ {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (Q : Trace → P → Prop) :
    P → Trace → Prop
  | nil (pc : P) : UWalkQ l a G Q pc []
  | cons {pc : P} {y : Agent × Event} {tr : Trace} (hq : Q (y :: tr) pc) (hni : ∀ t, y.2 ≠ .initiate t)
      (h : ∀ σ, G σ → ∃ e k, (l.program a).next pc σ = .emitGroup e [] k ∧ e.actor = a ∧
        (e.actor, e.event) = y)
      (tail : ∀ σ e k vs, G σ → (l.program a).next pc σ = .emitGroup e [] k → UWalkQ l a G Q (k vs) tr) :
      UWalkQ l a G Q pc (y :: tr)
  | stop {pc : P} {tr : Trace} (hq : Q tr pc) (hf : ∀ σ, G σ → (l.program a).next pc σ = .finish) :
      UWalkQ l a G Q pc tr

theorem UWalkQ.head {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {pc : P} {y : Agent × Event} {tr : Trace} (w : UWalkQ l a G Q pc (y :: tr)) : Q (y :: tr) pc := by
  cases w with
  | cons hq => exact hq
  | stop hq => exact hq

/-- Round 30. `UWalkQ` forgets to `UWalk`. -/
theorem UWalkQ.toUWalk {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {pc : P} {tr : Trace} (w : UWalkQ l a G Q pc tr) : UWalk l a G pc tr := by
  induction w with
  | nil pc => exact .nil pc
  | cons _ hni h _ ih => exact .cons hni h ih
  | stop _ hf => exact .stop hf

/-- Round 30. The link invariant of `Run.k23_linkQ` (`LinkInv` with `UWalkQ`). -/
def LinkInvQ {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) (Q : Trace → P → Prop) (tr : Trace)
    (c : Config P) : Prop :=
  (∀ b, c.pc b ≠ none → (l.start b).isSome) ∧
  (l.start a = none → c.pc a = none ∧ ownOf a c.trace = [] ∧ ∀ o ∈ c.pending, o.owner ≠ a) ∧
  (tr <+: ownOf a c.trace ∨
    ∃ done y rest, tr = done ++ y :: rest ∧ ownOf a c.trace = done ∧ (∀ o ∈ c.pending, o.owner ≠ a) ∧
      ((∃ pc, c.pc a = some (.ready pc) ∧ UWalkQ l a G Q pc (y :: rest)) ∨
       (∃ h k, c.pc a = some (.waiting h [] k) ∧ h.actor = a ∧ (h.actor, h.event) = y ∧
          (∀ t, y.2 ≠ .initiate t) ∧ ∀ vs, UWalkQ l a G Q (k vs) rest) ∨ c.pc a = none))

/-- Round 30. `LinkInv.step` for `LinkInvQ`. -/
theorem LinkInvQ.step {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop} {tr : Trace}
    (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    {s u : Config P} {ch : Choice} (inv : LinkInvQ l a G Q tr s) (hG : G s.mem) (move : step l s ch u) :
    LinkInvQ l a G Q tr u := by
  obtain ⟨st, none_, main⟩ := inv
  cases move with
  | @segment b pc seg mem atPC _ _ _ _ =>
    have htr : ∀ (m : DistState) (o : Occurrence), o.event? = none →
        Machine.trace ⟨m, s.history ++ [o], s.pending⟩ = s.trace := fun m o ho => by
      simp [Machine.trace, List.filterMap_append, ho]
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = b
      · subst e; exact st b' (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : b ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      exact ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, by rw [htr _ _ rfl]; exact h2, h3⟩
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr _ _ rfl]
      rcases main with hp | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl hp
      refine .inr ⟨done, y, rest, e1, e2, e3, ?_⟩
      by_cases e : b = a
      · subst e
        rcases hc with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        cases w with
        | stop _ hf => exact .inr (.inr (by simp [hf s.mem hG, Next.cursor]))
        | cons _ hni hw tl =>
          obtain ⟨e', k, hn, ha, hy⟩ := hw s.mem hG
          refine .inr (.inl ⟨e', k, ?_, ha, hy, hni, fun vs => tl s.mem e' k vs hG hn⟩)
          simp [hn, Next.cursor]
      · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @fire b h t k final values atPC owned events =>
    obtain ⟨hh, hp⟩ := FireGroup.k23Shape events
    obtain ⟨c, g, t', rfl⟩ := hthr b (st b (by rw [atPC]; simp))
    have hact : ∀ x ∈ h :: t, x.actor = .thread c g t' := fun x hx => by
      have := owned x hx; simpa [Agent.within] using this
    have htr : Machine.trace final = s.trace ++ (h :: t).map (fun x => (x.actor, x.event)) := by
      rw [Machine.trace, hh, List.filterMap_append]
      simp [Machine.trace, Occurrence.event?, List.filterMap_map]
    have hu : ∀ x : Config P, x = { final with pc := Function.update s.pc (.thread c g t') (some (.ready (k values))) } →
        x.trace = final.trace := fun x hx => by subst hx; rfl
    refine ⟨fun b' hb' => ?_, fun hn => ?_, ?_⟩
    · by_cases e : b' = .thread c g t'
      · subst e; exact st _ (by rw [atPC]; simp)
      · simp only [Function.update_of_ne e] at hb'; exact st b' hb'
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      have hb : Agent.thread c g t' ≠ a := by rintro rfl; rw [h1] at atPC; cases atPC
      refine ⟨by simp only [Function.update_of_ne (Ne.symm hb)]; exact h1, ?_, fun o ho => ?_⟩
      · rw [hu _ rfl, htr, ownOf_append, h2]
        simp only [ownOf, List.nil_append, List.filter_eq_nil_iff]
        intro y hy
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
        simp [hact x hx, hb]
      · rcases hp o ho with ho | ⟨x, hx, e, -⟩
        · exact h3 o ho
        · rw [← e, hact x hx]; exact hb
    · show tr <+: ownOf a (Machine.trace final) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      by_cases e : Agent.thread c g t' = a
      · subst e
        rcases hc with ⟨pc', h1, -⟩ | ⟨h', k', h1, ha, hy, e4, hk⟩ | h1 <;> rw [h1] at atPC <;> cases atPC
        have hnew : ownOf (.thread c g t') ([h].map fun x => (x.actor, x.event)) = [y] := by
          simp [ownOf, ha, ← hy]
        rw [hnew, e2]
        cases rest with
        | nil => exact .inl (by rw [e1])
        | cons y' rest' =>
          have hw := hk values
          refine .inr ⟨done ++ [y], y', rest', by rw [e1]; simp, rfl, fun o ho => ?_, ?_⟩
          · rcases hp o ho with ho | ⟨x, hx, e, tt, he⟩
            · exact e3 o ho
            · simp only [List.mem_singleton] at hx; subst hx
              exact absurd (by rw [← hy]; exact he) (e4 tt)
          · exact .inl ⟨_, by simp, hw⟩
      · have hnew : ownOf a ((h :: t).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, e]
        rw [hnew, List.append_nil]
        refine .inr ⟨done, y, rest, e1, e2, fun o ho => ?_, ?_⟩
        · rcases hp o ho with ho | ⟨x, hx, e', -⟩
          · exact e3 o ho
          · rw [← e', hact x hx]; exact e
        · simp only [Function.update_of_ne (Ne.symm e)]; exact hc
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [outstanding]; simp
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' h' => by
      rw [outstanding]; simp only [List.mem_append, List.mem_cons] at h' ⊢; tauto
    have htr : ∀ m : DistState, Machine.trace ⟨m, s.history ++ [.delivered o.owner o.transfer o.start],
        pre ++ post⟩ = s.trace ++ [(o.owner, .complete o.transfer)] := fun m => by
      simp [Machine.trace, Occurrence.event?, List.filterMap_append]
    refine ⟨st, fun hn => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := none_ hn
      refine ⟨h1, ?_, fun o' h' => h3 o' (hsub o' h')⟩
      show ownOf a (Machine.trace _) = []
      rw [htr, ownOf_append, h2]; simp [ownOf, h3 o ho]
    · show tr <+: ownOf a (Machine.trace _) ∨ _
      rw [htr, ownOf_append]
      rcases main with hpre | ⟨done, y, rest, e1, e2, e3, hc⟩
      · exact .inl (hpre.trans (List.prefix_append _ _))
      · refine .inr ⟨done, y, rest, e1, ?_, fun o' h' => e3 o' (hsub o' h'), hc⟩
        rw [e2]; simp [ownOf, e3 o ho]

/-- Round 30. **From a run to the agent's own walk, with the cursor clause**: the link invariant of
`Run.k23_ownWalk` for `UWalkQ`, at the end of every run. -/
theorem Run.k23_linkQ {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop} {tr : Trace}
    {σ : DistState} (hthr : ∀ b, (l.start b).isSome → ∃ c g t, b = .thread c g t)
    (hwalk : ∀ pc, l.start a = some pc → UWalkQ l a G Q pc tr)
    (hG : ∀ sched c, Run l (l.initial σ) sched c → G c.mem)
    {sched : Schedule} {f : Config P} (run : Run l (l.initial σ) sched f) :
    LinkInvQ l a G Q tr f := by
  have go : ∀ {s u : Config P} {cs pre}, Run l (l.initial σ) pre s → Run l s cs u →
      LinkInvQ l a G Q tr s → LinkInvQ l a G Q tr u := by
    intro s u cs pre r0 r
    induction r generalizing pre with
    | nil => exact id
    | cons first _ ih =>
      exact fun inv => ih (k23Run_snoc r0 first) (inv.step hthr (hG _ _ r0) first)
  have h0 : (l.initial σ).trace = [] := rfl
  have inv0 : LinkInvQ l a G Q tr (l.initial σ) := by
    refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
    · cases hs : l.start b <;> simp_all [Launch.initial]
    · cases tr with
      | nil => exact .inl (List.nil_prefix)
      | cons y rest =>
        cases hs : l.start a with
        | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inr (.inr (by simp [Launch.initial, hs]))⟩
        | some pc =>
          exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
              .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩
  exact go (.nil _) run inv0

/-! ### Round 30: `K23ColPos` from the walk with the cursor clause -/

/-- Round 30. The segment of `pc` writes no column cell, at any memory. -/
def NoColSeg (l : Dist.Launch (Except String Cursor)) (a : Agent) (pc : Except String Cursor) : Prop :=
  ∀ σ, ∀ q ∈ ((l.program a).segment pc).writes σ, NotCol q

/-- Round 30. The cursor after the patched `74` return, as `genK23_sync87_arrive` reads it. -/
def K23ArrHyp (N E A r tx : Nat) (p : Cursor) : Prop :=
  p.todo = (bx0 Bool.true).drop 6 ∧ p.signals = [] ∧ p.pending = none ∧ p.terminal = none ∧
    SegNames N E A r tx p.names ∧ p.fixed.contains `i = Bool.false ∧
    p.names.lookup SyncCut.phaseName = some (.integer 2)

/-- Round 30. **The cursor clause of the columns**: a reachable CTA 0 cursor with walked rest `w`
writes no column cell, or it is the cursor after the patched `74` return (`K23ArrHyp`) and `w` is
the rest after `k23Own3` (the `DD:87` and `DD:99` events and one extra entry). -/
def K23PosQ (l : Dist.Launch (Except String Cursor)) (N E A r tx : Nat) (w : Trace)
    (pc : Except String Cursor) : Prop :=
  PCReach l (genAgent r 0 tx) (.ready pc) → NoColSeg l (genAgent r 0 tx) pc ∨
    (w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1 ∧ ∃ p, pc = .ok p ∧ K23ArrHyp N E A r tx p)

/-- Round 30. **The walk with the cursor clause** (named): every start of CTA 0 thread `tx` walks
`k23Own5 ++ [z]` under `K23G4`, with `K23PosQ` at every program state it reaches. `genK23_uwalk5`
is the same walk without the clause. -/
def K23WalkQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T r tx : Nat)
    (z : Agent × Event) : Prop :=
  ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) pc (k23Own5 N E r tx ++ [z])

/-- Round 30. **No reachable segment of a CTA `bx ≥ 1` writes a column cell** (named; held for
#2887). It implies `K23RestStartCol` (`k23RestCol_start`). -/
def K23RestCol (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx pc, 1 ≤ bx → PCReach l (genAgent r bx tx) (.ready pc) → NoColSeg l (genAgent r bx tx) pc

theorem k23RestCol_start {l : Dist.Launch (Except String Cursor)} (h : K23RestCol l) : K23RestStartCol l :=
  fun r bx tx p hbx hs σ q hq => h r bx tx (.ok p) hbx (.start hs) σ q hq

/-- CANDIDATE (round 30). **`K23ColPos` from the walk with the cursor clause**: in every run, a
thread whose segment writes a column cell of `(r, tx)` is thread `tx` of CTA 0 (the CTAs `bx ≥ 1`
by `K23RestCol`, held for #2887); the run-to-trace link with the clause (`Run.k23_linkQ`) puts it
at the cursor after the patched `74` return with `|k23Own3|` own entries, and the next event is the
`DD:87` arrival (`genK23_sync87_arrive`, under `K23SumsInt`). -/
theorem genK23_colPos_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) {r tx : Nat}
    {σ : DistState} {z : Agent × Event}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hW : r < N → tx < 128 → K23WalkQ plan env σ₀ N E C A T r tx z) :
    K23ColPos N E r tx (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run bx pc hpc q hq hc
  have hreach := (run_reach run).1 _ _ hpc
  obtain ⟨pc0, hs⟩ := pcReach_started hreach
  obtain ⟨r', bx', tx', hr', hbx', htx', he⟩ := genK23_start_some hs
  obtain ⟨rfl, rfl, rfl⟩ := genAgent_inj he
  by_cases hb : bx = 0
  · subst hb
    have hN : N < 2^31 := by have := hS.2.1; omega
    have link := Run.k23_linkQ (genK23_threads plan env σ₀ N E C A T) (hW hr' htx')
      (fun sched c run => hG sched c run) run
    obtain ⟨-, -, main⟩ := link
    have h5 := genK23_cta0_link5 plan env σ₀ hS hP hr' htx' hNE hG run
    rcases main with hpre | ⟨done, y, rest, e1, e2, -, hcase⟩
    · have := (hpre.trans h5).length_le
      simp at this
    rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [hpc] at h1 <;> cases h1
    rcases w.head hreach with hno | ⟨hlen, p, rfl, h1, h2, h3, h4, h5', h6, h7⟩
    · exact absurd (hno c.mem q hq) (k23Col_not_notCol hc)
    refine ⟨rfl, ?_, _, _, _, genK23_sync87_arrive plan env σ₀ hr' htx' hN p h1 h2 h3 h4 h5' h6 h7 c.mem
      (hG _ _ run).2, rfl⟩
    have hl := congrArg List.length e1
    have h87 : (k23Seg87 r tx).length = 2 := rfl
    rw [e2]
    simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_nil, h87] at hl hlen ⊢
    omega
  · exact absurd (hrest r bx tx pc (by omega) hreach c.mem q hq) (k23Col_not_notCol hc)

/-- CANDIDATE (round 30). **`K23SegCol` from the walk with the cursor clause** (`genK23_segCol_of`
with `genK23_colPos_of`). -/
theorem genK23_segCol_ofQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) {r tx : Nat}
    {σ : DistState} {z : Agent × Event}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hW : r < N → tx < 128 → K23WalkQ plan env σ₀ N E C A T r tx z) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segCol_of plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) (k23RestCol_start hrest)
    (genK23_colPos_of plan env σ₀ hS hP hNE hG hrest hW)

#axiomsClean walkL_recS
#axiomsClean walk_pinColW
#axiomsClean program_segment_cellsW
#axiomsClean genK23_ready_cellsW
#axiomsClean genK23_ready_colCode
#axiomsClean genK23_ready_notColCode
#axiomsClean UWalkQ.head
#axiomsClean UWalkQ.toUWalk
#axiomsClean LinkInvQ.step
#axiomsClean Run.k23_linkQ
#axiomsClean k23RestCol_start
#axiomsClean genK23_colPos_of
#axiomsClean genK23_segCol_ofQ
#print axioms walkL_recS
#print axioms walk_pinColW
#print axioms program_segment_cellsW
#print axioms genK23_ready_cellsW
#print axioms genK23_ready_colCode
#print axioms genK23_ready_notColCode
#print axioms UWalkQ.head
#print axioms UWalkQ.toUWalk
#print axioms LinkInvQ.step
#print axioms Run.k23_linkQ
#print axioms k23RestCol_start
#print axioms genK23_colPos_of
#print axioms genK23_segCol_ofQ


/-! ### Round 30: the cursor clause at each cursor of the round 13–16 walks (`K23WalkQ`) -/

/-- Round 30. The code of a K23 start cursor stores into a column buffer (the `bx` branch holds
`DD:75`), so a cursor whose code stores into none is not a start cursor. -/
theorem k23StartCode_col (F : Expr.Frame) (N E C A T r tx : Nat) :
    noColStore (Statement.subsL (Cursor.start F (k23StartTodo N E C A T r tx) []).code) = Bool.false := by
  have e : noColStore (Statement.subsL (Cursor.start F (k23StartTodo N E C A T r tx) []).code) =
      noColStore (Statement.subsL ((k23StartTodo 0 0 0 0 0 0 0).takeWhile fun s => !Cursor.site [] s)) := rfl
  rw [e]; decide +kernel

theorem genK23_start_ne_code (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r bx tx : Nat} (hN : N < int32Limit) (hr : r < N) (hbx : bx < N + 1) (htx : tx < 128)
    {p : Cursor} (hnc : noColStore (Statement.subsL p.code) = Bool.true) :
    (genK23Launch plan env σ₀ N E C A T).start (genAgent r bx tx) ≠ some (.ok p) := by
  intro hs
  obtain ⟨fr, -, rfl⟩ := genK23_start_eq plan env σ₀ hN hr hbx htx hs
  exact Bool.noConfusion (hnc.symm.trans (k23StartCode_col (wFrame r bx tx fr) N E C A T r tx))

/-- Round 30. The clause at a cursor whose code stores into no column buffer. -/
theorem k23PosQ_code (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) {p : Cursor}
    (hnc : noColStore (Statement.subsL p.code) = Bool.true) (w : Trace) :
    K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx w (.ok p) :=
  fun hreach => .inl fun σ => genK23_ready_notColCode plan env σ₀ hN hr (by omega) htx hreach
    (genK23_start_ne_code plan env σ₀ hN hr (by omega) htx hnc) hnc σ

/-- Round 30. The clause at the start cursor of CTA 0 (`genK23_start0_notCol`). -/
theorem k23PosQ_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p)) (w : Trace) :
    K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx w (.ok p) :=
  fun _ => .inl fun σ => genK23_start0_notCol plan env σ₀ hN hr htx hs σ

/-- Round 30. The clause at an error state, whose segment writes nothing. -/
theorem k23PosQ_error (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (_hN : N < int32Limit) {r tx : Nat} (hr : r < N) (htx : tx < 128) (e : String) (w : Trace) :
    K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx w (.error e) := by
  intro _; left; intro σ q hq
  rw [genK23_program plan env σ₀ hr (by omega) htx] at hq
  simp [Unroll.program] at hq

/-- Round 30. The clause at the cursor after the patched `74` return. -/
theorem k23PosQ_arr {l : Dist.Launch (Except String Cursor)} {N E A r tx : Nat} {w : Trace} {p : Cursor}
    (hl : w.length = (k23Seg87 r tx ++ k23Seg99 N r tx).length + 1) (h : K23ArrHyp N E A r tx p) :
    K23PosQ l N E A r tx w (.ok p) :=
  fun _ => .inr ⟨hl, p, rfl, h⟩

theorem noColStore_append (l m : List Statement) :
    noColStore (l ++ m) = (noColStore l && noColStore m) := List.all_append

theorem units_noCol (B : List Statement) (hB : noColStore (Statement.subsL B) = Bool.true) :
    ∀ vs : List Nat, noColStore (Statement.subsL (Unroll.units `i B vs)) = Bool.true
  | [] => rfl
  | v :: vs => by
    have e : Statement.subsL (Unroll.units `i B (v :: vs)) =
        (Unroll.unit `i v B :: Statement.subsL B) ++ Statement.subsL (Unroll.units `i B vs) := rfl
    have e2 : noColStore (Unroll.unit `i v B :: Statement.subsL B) = noColStore (Statement.subsL B) := rfl
    rw [e, noColStore_append, e2, hB, units_noCol B hB vs]; rfl

/-- Round 30. The code of a `DD:68` loop cursor `cIt` stores into no column buffer if the rest
`R` does not before its first site. -/
theorem cIt_noCol (F : Expr.Frame) (v : Nat) (Rb : List Statement) (vs : List Nat) (R : List Statement)
    (hRb : noColStore (Statement.subsL Rb) = Bool.true)
    (hR : noColStore (Statement.subsL (R.takeWhile fun s => !Cursor.site [] s)) = Bool.true) :
    noColStore (Statement.subsL (cIt F v Rb vs R).code) = Bool.true := by
  have hX : noColStore (Statement.subsL (Unroll.unit `i v Rb :: Unroll.units `i body68 vs)) = Bool.true := by
    have e : Statement.subsL (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) =
        (Unroll.unit `i v Rb :: Statement.subsL Rb) ++ Statement.subsL (Unroll.units `i body68 vs) := rfl
    have e2 : noColStore (Unroll.unit `i v Rb :: Statement.subsL Rb) = noColStore (Statement.subsL Rb) := rfl
    rw [e, noColStore_append, e2, hRb, units_noCol body68 rfl vs]; rfl
  apply List.all_eq_true.2
  intro t ht
  rcases tw_append_mem (Unroll.unit `i v Rb :: Unroll.units `i body68 vs) R ht with h | h
  · exact List.all_eq_true.1 hX t h
  · exact List.all_eq_true.1 hR t h

theorem site_asg73_lit (S : List Name) (i : Int) : Cursor.site S (asg73 (MemCut.literal i)) = Bool.false := by
  unfold MemCut.literal; split <;> rfl

/-- Round 30. The cursor after a `T.ld` acquire returned `i` (`k72_spec`): its code is the
assignment `asg73` and then the code of `q`. -/
theorem k72_noCol (q : Cursor) (i : Int) (h : noColStore (Statement.subsL q.code) = Bool.true) :
    noColStore (Statement.subsL ({q with todo := asg73 (MemCut.literal i) :: q.todo} : Cursor).code) = Bool.true := by
  unfold Cursor.code
  rw [tw_cons _ (site_asg73_lit _ _)]
  exact h

set_option hygiene false in
/-- Round 30. The clause at a cursor of the walks: an error state, a cursor whose code stores into
no column buffer (by evaluation), a `DD:68` loop cursor, or the start. -/
macro "k23q" : tactic => `(tactic| first
  | exact k23PosQ_error plan env σ₀ Fact.out ‹_› ‹_› _ _
  | exact k23PosQ_code plan env σ₀ Fact.out ‹_› ‹_› rfl _
  | exact k23PosQ_code plan env σ₀ Fact.out ‹_› ‹_› (cIt_noCol _ _ _ _ _ rfl ‹_›) _
  | exact k23PosQ_code plan env σ₀ Fact.out ‹_› ‹_› (k72_noCol _ _ rfl) _
  | exact k23PosQ_code plan env σ₀ Fact.out ‹_› ‹_›
      (by unfold Cursor.code; rw [‹Cursor.todo _ = _›, ‹Cursor.signals _ = _›]; rfl) _
  | exact k23PosQ_start plan env σ₀ Fact.out ‹_› ‹_› ‹_› _)

theorem genK23_uwalk_itersGQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hR : noColStore (Statement.subsL (R.takeWhile fun s => !Cursor.site [] s)) = Bool.true)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons (by k23q) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersGQ plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hR hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23_uwalk_lt_tlGQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons (by k23q) (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons (by k23q) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersGQ plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (by exact rfl) (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23_uwalk_geGQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

theorem genK23_uwalk99Q (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons (by k23q) (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact .stop (by k23q) fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact .stop (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons (by k23q) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact .stop (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

theorem genK23_uwalk87GQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1 := by simp) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons (k23PosQ_arr (by show tl.length + 1 + 1 = (k23Seg99 N r tx).length + 1 + 1 + 1; omega) ⟨htodo, hsig, hpend, hterm, hL, hi, hph⟩) (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem genK23_uwalk71_lt5Q (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons (by k23q) (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact .stop (by k23q) fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons (by k23q) (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87GQ plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99Q plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl [z0]))

theorem genK23_uwalk5Q (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) pc
      (k23Own5 N E r tx ++ [z0]) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact .stop (by k23q) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlGQ plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5Q plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geGQ plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87GQ plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99Q plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl [z0]))


/-- CANDIDATE (round 30). **`K23WalkQ` holds**: the walk of `genK23_uwalk5` with the clause
`K23PosQ` at every cursor it reaches (`genK23_uwalk5Q`). -/
theorem genK23_walkQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (z0 : Agent × Event) : K23WalkQ plan env σ₀ N E C A T r tx z0 := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  exact fun pc hs => genK23_uwalk5Q plan env σ₀ hS hP hr htx hNE pc hs z0

/-- CANDIDATE (round 30). **`K23ColPos` holds** in every run from `σ` with `K23G4` along the run,
given `K23RestCol` (the CTAs `bx ≥ 1`, held for #2887). -/
theorem genK23_colPos (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) {r tx : Nat}
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) :
    K23ColPos N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_colPos_of plan env σ₀ hS hP hNE (z := (genAgent r 0 tx, k23Arr r)) hG hrest
    (fun hr htx => genK23_walkQ plan env σ₀ hS hP hr htx hNE _)

/-- CANDIDATE (round 30). **`K23SegCol` holds** under `K23G4` along the run and `K23RestCol`
(held for #2887). -/
theorem genK23_segColQ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) {r tx : Nat}
    {σ : DistState}
    (hG : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segCol_ofQ plan env σ₀ hS hP hNE (z := (genAgent r 0 tx, k23Arr r)) hG hrest
    (fun hr htx => genK23_walkQ plan env σ₀ hS hP hr htx hNE _)

#axiomsClean k23StartCode_col
#axiomsClean genK23_start_ne_code
#axiomsClean k23PosQ_code
#axiomsClean k23PosQ_start
#axiomsClean k23PosQ_error
#axiomsClean k23PosQ_arr
#axiomsClean noColStore_append
#axiomsClean units_noCol
#axiomsClean cIt_noCol
#axiomsClean site_asg73_lit
#axiomsClean k72_noCol
#axiomsClean genK23_uwalk_itersGQ
#axiomsClean genK23_uwalk_lt_tlGQ
#axiomsClean genK23_uwalk_geGQ
#axiomsClean genK23_uwalk99Q
#axiomsClean genK23_uwalk87GQ
#axiomsClean genK23_uwalk71_lt5Q
#axiomsClean genK23_uwalk5Q
#axiomsClean genK23_walkQ
#axiomsClean genK23_colPos
#axiomsClean genK23_segColQ
#print axioms k23StartCode_col
#print axioms genK23_start_ne_code
#print axioms k23PosQ_code
#print axioms k23PosQ_start
#print axioms k23PosQ_error
#print axioms k23PosQ_arr
#print axioms noColStore_append
#print axioms units_noCol
#print axioms cIt_noCol
#print axioms site_asg73_lit
#print axioms k72_noCol
#print axioms genK23_uwalk_itersGQ
#print axioms genK23_uwalk_lt_tlGQ
#print axioms genK23_uwalk_geGQ
#print axioms genK23_uwalk99Q
#print axioms genK23_uwalk87GQ
#print axioms genK23_uwalk71_lt5Q
#print axioms genK23_uwalk5Q
#print axioms genK23_walkQ
#print axioms genK23_colPos
#print axioms genK23_segColQ


/-! ## Round 31: the values the `DD:75` segment writes -/

/-- Round 31. `fold80` with the frame of every cell but `sum[0]`. -/
theorem fold80F {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N E C T r tx : Nat} {w : Nat → Int}
    (hsum : F.names.lookup `sum = some (.region (sumRegion N E C T r tx)))
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (htx : tx < E / N) (hN : N < 2^31)
    (h0 : (F.memory.cell (sumAddr N E C T r tx)).readAs .int = some 0)
    (hw : ∀ j < N, (F.memory.cell (pebAddr N E r tx j)).readAs .int = some (w j))
    (hs : ∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) :
    ∀ n, n ≤ N → ∃ m, ((List.range n).map fun (j : Nat) => [(`i, Expr.Scalar.integer (j : Int))]).foldlM
        (fun acc x => (Fx.scope x (stmtsFx ctx [upd80] lib)).run acc) F = .ok {F with memory := m} ∧
      (m.cell (sumAddr N E C T r tx)).readAs .int = some (psum (fun j => nw (w j)) n) ∧
      (∀ j < N, (m.cell (pebAddr N E r tx j)).readAs .int = some (w j)) ∧
      ∀ p, p ≠ sumAddr N E C T r tx → m.cell p = F.memory.cell p
  | 0, _ => ⟨F.memory, rfl, by simpa [psum] using h0, hw, fun _ _ => rfl⟩
  | n + 1, hn => by
    obtain ⟨m, hm, hsm, hwm, hfm⟩ := fold80F hsum hpe ht htx hN h0 hw hs n (by omega)
    have hps : psum (fun j => nw (w j)) (n + 1) = nw (psum (fun j => nw (w j)) n) + nw (w n) := by
      obtain ⟨a0, a1⟩ := hs n (by omega)
      rw [nw_of a0 a1]; rfl
    obtain ⟨c0, c1⟩ := hs (n + 1) hn
    rw [hps] at c0 c1
    refine ⟨m.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (nw (psum (fun j => nw (w j)) n) + nw (w n))), ?_, ?_, ?_, ?_⟩
    · rw [List.range_succ, List.map_append, List.foldlM_append, hm]
      simp only [List.map_cons, List.map_nil, List.foldlM_cons, List.foldlM_nil, ok_bind']
      rw [iter80_step hsum hpe ht htx (by omega) hsm (hwm n (by omega)) c0 c1]
      rfl
    · rw [hps]; simp
    · intro j hj
      rw [DistState.cell_putCell_ne _ sumAddr_ne_peb, hwm j hj]
    · intro p hp
      rw [DistState.cell_putCell_ne _ hp, hfm p hp]

/-- Round 31. `expert80_run` with its frame: `DD:80`–`DD:86` change only `sum[0]` and
`moe_recv_expert_counter_mapped`. -/
theorem expert80_runF {lib : Ops.Library} {F : Expr.Frame} {N E C A T r tx : Nat}
    (hpe : F.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])))
    (hme : F.names.lookup `moe_recv_expert_counter_mapped =
      some (.region (view r "moe_recv_expert_counter_mapped" [E / N])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hle : F.names.lookup `num_local_experts = some (.integer ((E / N : Nat) : Int)))
    (ha : F.names.lookup `expert_alignment = some (.integer (A : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hw : tx < E / N → ∃ w : Nat → Int, (∀ j < N, (F.memory.cell (pebAddr N E r tx j)).readAs .int = some (w j)) ∧
      (∀ k ≤ N, In32 (psum (fun j => nw (w j)) k)) ∧ 0 < A ∧
      psum (fun j => nw (w j)) N + A < 2^31 ∧
      In32 ((psum (fun j => nw (w j)) N + A - 1).fdiv A * A)) :
    ∃ m, (stmtFx (genArgs N E C T r 0 tx).worker expert80 lib).run F = .ok (add80 N E C T r tx F m) ∧
      ∀ p : Addr, p.region ≠ ⟨"moe_recv_expert_counter_mapped"⟩ → p ≠ sumAddr N E C T r tx →
        m.cell p = F.memory.cell p := by
  rw [expert80_eq, branch_run (eval_lt_ii ht hle)]
  by_cases htx : tx < E / N
  · obtain ⟨w, hw, hs, hA, hsa, hq⟩ := hw htx
    rw [if_pos (by simpa using htx)]
    let F1 : Expr.Frame := ⟨F.memory, (`sum, .region (sumRegion N E C T r tx)) :: F.names, `sum :: F.fixed, F.floats⟩
    have hsum1 : F1.names.lookup `sum = some (.region (sumRegion N E C T r tx)) := by simp [F1]
    have hpe1 : F1.names.lookup `per_expert_buffer = some (.region (view r "per_expert_buffer" [N, E / N])) :=
      (lookup_sum rfl).trans hpe
    have hme1 : F1.names.lookup `moe_recv_expert_counter_mapped =
        some (.region (view r "moe_recv_expert_counter_mapped" [E / N])) := (lookup_sum rfl).trans hme
    have ht1 : F1.names.lookup `tx = some (.integer (tx : Int)) := (lookup_sum rfl).trans ht
    have hn1 : F1.names.lookup `num_ranks = some (.integer (N : Int)) := (lookup_sum rfl).trans hn
    have ha1 : F1.names.lookup `expert_alignment = some (.integer (A : Int)) := (lookup_sum rfl).trans ha
    have hi1 : F1.fixed.contains `i = Bool.false := by simpa [F1] using hi
    have z2 := assign_idx1 (g := F1) (L := 1) (i := 0) (x := 0) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
    let F2 : Expr.Frame := {F1 with memory := F.memory.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int 0)}
    have hz2 : (stmtFx (genArgs N E C T r 0 tx).worker sumZero lib).run F1 = .ok F2 := by
      rw [show stmtFx (genArgs N E C T r 0 tx).worker sumZero lib = stepFx sumZero from rfl]
      rw [stepFx_run', sumZero, Expr.step]
      simp only [bind, Except.bind, eval_int (f := F1) (n := 0) (by norm_num), Nat.cast_zero, z2]
      simp [F2, F1, sumAddr, sumRegion, nw]
    obtain ⟨m3, hm3, hs3, -, hf3⟩ := fold80F (ctx := (genArgs N E C T r 0 tx).worker) (lib := lib) (F := F2)
      hsum1 hpe1 ht1 htx hN (by simp [F2]) (fun j hj => by
        rw [show F2.memory = _ from rfl, DistState.cell_putCell_ne _ sumAddr_ne_peb]; exact hw j hj) hs N le_rfl
    have hl3 : (stmtFx (genArgs N E C T r 0 tx).worker loop80 lib).run F2 = .ok {F2 with memory := m3} := by
      show loopPlan F2 l80 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx _ [upd80] lib)) plan).run F2) = _
      rw [loopPlan80 (F := F2) hn1 hi1, ok_bind', Fx.iter_run]
      exact hm3
    set S := psum (fun j => nw (w j)) N with hS
    obtain ⟨s0, s1⟩ := hs N le_rfl
    have hc := ceildiv_eval (g := {F2 with memory := m3}) (a := .index `sum [.atIndex (.integer 0)]) (b := .ident `expert_alignment)
      (x := S) (y := A)
      (by rw [eval_idx1 (g := {F2 with memory := m3}) (L := 1) (i := 0) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
            (by simpa [sumAddr, sumRegion] using hs3), nw_of s0 s1])
      (eval_ident ha1) (by exact_mod_cast hA) hsa (by omega)
      (fdiv_range (by exact_mod_cast hA) (by omega) (by omega)).1 (fdiv_range (by exact_mod_cast hA) (by omega) (by omega)).2
    set q := (S + A - 1).fdiv A with hq'
    obtain ⟨q0, q1⟩ := hq
    have z4 := assign_idx1 (g := {F2 with memory := m3}) (L := 1) (i := 0) (x := q * A) hsum1 rfl rfl rfl
      (eval_int (n := 0) (by norm_num)) (by norm_num)
    have hz4 : (stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib).run {F2 with memory := m3} =
        .ok {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))} := by
      rw [show stmtFx (genArgs N E C T r 0 tx).worker sumCeil lib = stepFx sumCeil from rfl]
      have c0 : (-2147483648 : Int) ≤ q * A := by simpa using q0
      have c1 : q * A < 2147483648 := by simpa using q1
      rw [stepFx_run', sumCeil, Expr.step]
      simp only [bind, Except.bind, eval_mul, hc, eval_ident (f := {F2 with memory := m3}) ha1, binary_mul c0 c1, z4]
      simp [nw_of q0 q1, sumAddr, sumRegion]
    have hr5 := eval_idx1 (g := {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))})
      (L := 1) (i := 0) (z := q * A) hsum1 rfl rfl rfl (eval_int (n := 0) (by norm_num)) (by norm_num)
      (by simp [sumAddr, sumRegion])
    have z5 := assign_idx1 (g := {F2 with memory := m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))})
      (L := E / N) (i := tx) (x := nw (q * A)) hme1 rfl rfl rfl (eval_ident ht1) htx
    refine ⟨(m3.putCell (sumAddr N E C T r tx) (VeriTile.Triton.MemCell.of .int (q * A))).putCell
      {(view r "moe_recv_expert_counter_mapped" [E / N]).base with
        offset := (view r "moe_recv_expert_counter_mapped" [E / N]).base.offset + tx}
      (VeriTile.Triton.MemCell.of .int (nw (nw (q * A)))), ?_, ?_⟩
    · show ((stmtFx _ sumAlloc lib).run F >>= fun g => (stmtFx _ sumZero lib).run g >>= fun g =>
        (stmtFx _ loop80 lib).run g >>= fun g => (stmtFx _ sumCeil lib).run g >>= fun g =>
        (stmtFx _ moeW lib).run g >>= fun g => Fx.ok.run g) = _
      rw [sum_run, ok_bind', hz2, ok_bind', hl3, ok_bind', hz4, ok_bind']
      rw [show stmtFx (genArgs N E C T r 0 tx).worker moeW lib = stepFx moeW from rfl]
      rw [stepFx_run', moeW, Expr.step]
      simp only [bind, Except.bind, hr5, z5]
      simp only [add80, if_pos htx]
      rfl
    · intro p h1 h2
      rw [DistState.cell_putCell_ne _ (fun e => h1 (by rw [e]; rfl)), DistState.cell_putCell_ne _ h2, hf3 p h2]
      exact DistState.cell_putCell_ne _ h2 _
  · rw [if_neg (by simpa using htx)]
    exact ⟨F.memory, by simp only [add80, if_neg htx]; rfl, fun _ _ _ => rfl⟩

/-- Round 31. `prefix73_run` with the `DD:74` prefix sums it leaves in column `tx`
(`Inv73` after the last iteration). -/
theorem prefix73_runV {ctx : Worker} {lib : Ops.Library} {F : Expr.Frame} {N r tx : Nat} {z : Nat → Int}
    (hpb : F.names.lookup `per_rank_buffer = some (.region (view r "per_rank_buffer" [N, N])))
    (hmc : F.names.lookup `moe_recv_counter_mapped = some (.region (view r "moe_recv_counter_mapped" [1])))
    (ht : F.names.lookup `tx = some (.integer (tx : Int)))
    (hn : F.names.lookup `num_ranks = some (.integer (N : Int)))
    (hrk : F.names.lookup `rank = some (.integer (r : Int)))
    (hi : F.fixed.contains `i = Bool.false) (hN : N < 2^31)
    (hz : tx < N → (∀ j < N, (F.memory.cell (prbAddr N r tx j)).readAs .int = some (z j)) ∧
       ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) :
    ∃ m, (stmtFx ctx prefix73 lib).run F = .ok {F with memory := m} ∧
      (∀ p : Addr, p.region ≠ ⟨"per_rank_buffer"⟩ → p.region ≠ ⟨"moe_recv_counter_mapped"⟩ →
        m.cell p = F.memory.cell p) ∧ (tx < N → Inv73 N r tx z m (N - 1)) := by
  rw [prefix73_eq, branch_run (eval_lt_ii ht hn)]
  by_cases htx : tx < N
  · obtain ⟨hz, hs⟩ := hz htx
    rw [if_pos (by simpa using htx)]
    obtain ⟨m, hm, hinv, hkeep⟩ := fold73 (ctx := ctx) (lib := lib) hpb ht htx hN hz hs (N - 1) (by omega)
    have hl : (stmtFx ctx loop73 lib).run F = .ok {F with memory := m} := by
      show loopPlan F l73 >>= (fun plan => (Fx.iter (fun b => Fx.scope b (stmtsFx ctx body73 lib)) plan).run F) = _
      rw [loopPlan73 hn hi, ok_bind', Fx.iter_run]
      exact hm
    have hrun : (stmtsFx ctx [loop73, eq73] lib).run F = (stmtsFx ctx [eq73] lib).run {F with memory := m} := by
      show (stmtFx ctx loop73 lib).run F >>= (stmtsFx ctx [eq73] lib).run = _
      rw [hl, ok_bind']
    rw [hrun, stmts_single, eq73, branch_run (eval_eq_ii (f := {F with memory := m}) ht hrk)]
    by_cases e : tx = r
    · subst e
      rw [if_pos (by simp)]
      obtain ⟨v, hv, -⟩ := hinv (N - 1) (by omega)
      have hN1 : ({F with memory := m} : Expr.Frame).names.lookup `num_ranks =
          some (.integer ((N - 1 + 1 : Nat) : Int)) := by
        rw [Nat.sub_add_cancel (by omega)]; exact hn
      have e1 := eval_idx2 (g := {F with memory := m}) (R := N) (C := N) (i := N - 1) (j := tx) (z := v) hpb rfl rfl rfl
        (eval_sub1 hN1 (by omega)) (eval_ident hrk) (by omega) htx (by simpa [view, prbAddr] using hv)
      have e2 := assign_idx1 (g := {F with memory := m}) (L := 1) (i := 0) (x := nw v) hmc rfl rfl rfl
        (eval_int (n := 0) (by norm_num)) (by norm_num)
      rw [stmts_single, show stmtFx ctx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
        (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) lib =
        stepFx (.assign (.index `moe_recv_counter_mapped [.atIndex (.integer 0)])
        (.index `per_rank_buffer [.atIndex (.binary .sub (.ident `num_ranks) (.integer 1)), .atIndex (.ident `rank)])) from rfl]
      rw [stepFx_run', Expr.step, e1, ok_bind', e2]
      have hpm : ∀ a b j, (prbAddr N a b j).region ≠ ⟨"moe_recv_counter_mapped"⟩ := fun a b j => by simp [prbAddr]
      refine ⟨_, rfl, fun p h1 h2 => by
        rw [DistState.cell_putCell_ne _ (fun e => h2 (by rw [e]; rfl)), hkeep p h1], fun _ j hj => ?_⟩
      obtain ⟨v', hv', ev⟩ := hinv j hj
      exact ⟨v', by rw [DistState.cell_putCell_ne _ (fun e => hpm _ _ j (by rw [e]; rfl))]; exact hv', ev⟩
    · rw [if_neg (by simpa using e)]
      exact ⟨m, rfl, fun p h1 _ => hkeep p h1, fun _ => hinv⟩
  · rw [if_neg (by simpa using htx)]
    exact ⟨F.memory, rfl, fun _ _ _ => rfl, fun h => absurd h htx⟩

/-- Round 31. **The segment of a flat cursor** is the memory of its local run. -/
theorem seg_flat {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} {code : List Statement} {σ σ' : DistState} {H : Expr.Frame}
    (hcode : p.code = code) (hn : Macro.anyNestedList (Cursor.site p.signals) code = Bool.false)
    (hp : p.pending = none) (hH : (stmtsFx ctx code lib).run (p.frame σ) = .ok H)
    (h : ((Nested.program ctx layout lib).segment (.ok p)).run σ = some σ') : σ' = H.memory := by
  have hloc : p.localPrefix = .ok code := by
    unfold Cursor.localPrefix; rw [hcode, hn]; rfl
  have he : (p.effect ctx lib).run (p.frame σ) = .ok H := by
    unfold Cursor.effect; rw [hloc]
    show (LocalWord.writeback ctx p.pending).run _ >>= _ = _
    rw [hp]; exact hH
  have hw : Nested.walk ctx layout p lib = Nested.flat ctx layout p lib := by
    unfold Nested.walk; rw [if_neg (by rw [hcode, hn]; decide)]
  have hs : ((Nested.program ctx layout lib).segment (.ok p)).run σ =
      ((p.checkedEffect ctx layout lib).run (p.frame σ)).toOption.map (·.memory) := by
    show ((Nested.walk ctx layout p lib).fx.run (p.frame σ)).toOption.map _ = _
    rw [hw]
    show ((Prod.fst <$> ((·, p.rest) <$> (p.checkedEffect ctx layout lib).run (p.frame σ)))).toOption.map _ = _
    cases (p.checkedEffect ctx layout lib).run (p.frame σ) <;> rfl
  have hc : (p.checkedEffect ctx layout lib).run (p.frame σ) =
      (p.cutAfter ctx layout H >>= fun _ => Except.ok H) := by
    show (p.effect ctx lib).run (p.frame σ) >>= _ = _
    rw [he]; rfl
  rw [hs, hc] at h
  revert h
  cases p.cutAfter ctx layout H with
  | error e => intro h; cases h
  | ok _ => intro h; cases h; rfl

/-- CANDIDATE (round 31). **The values the `DD:73`–`DD:86` segment leaves in column `tx` of
`per_rank_buffer`**: from the cursor after the patched `74` return (`K23ArrHyp`), at a memory
satisfying `K23SumsInt` whose column holds `z`, a successful segment leaves the `DD:74` prefix sums
of `z` there (`Inv73` after the last iteration). -/
theorem genK23_seg75_val (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31)
    {p : Cursor} (h : K23ArrHyp N E A r tx p) {z : Nat → Int} {σ σ' : DistState}
    (hz : ∀ j < N, (σ.cell (prbAddr N r tx j)).readAs .int = some (z j))
    (hs : ∀ k ≤ N, In32 (psum (fun j => nw (z j)) k)) (hS : K23SumsInt N E A r tx σ)
    (hrun : (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run σ = some σ') :
    Inv73 N r tx z σ' (N - 1) := by
  obtain ⟨htodo, hsig, hpend, -, hL, hi, -⟩ := h
  have hcode : p.code = [prefix73, expert80] := by
    simp only [Cursor.code, htodo, hsig, drop6_eq]; rfl
  have hh : hidesL p.signals Bool.false p.todo = Bool.false := by rw [htodo, hsig]; rfl
  rw [genK23_program plan env σ₀ hr (Nat.succ_pos N) htx, (program_eq_hides _ _ _ hh).1] at hrun
  obtain ⟨m1, h1, hk1, hinv⟩ := prefix73_runV (ctx := (genArgs N E C T r 0 tx).worker)
    (lib := genLib plan N E C T r 0 tx) (F := p.frame σ) (z := z)
    hL.prb hL.mrc hL.tx hL.nr hL.rk hi hN (fun _ => ⟨hz, hs⟩)
  obtain ⟨m2, h2, hk2⟩ := expert80_runF (lib := genLib plan N E C T r 0 tx) (F := {p.frame σ with memory := m1})
    (C := C) (T := T) hL.peb hL.mrec hL.tx hL.nr hL.nle hL.ea hi hN (fun h => by
      obtain ⟨w, hw, rest⟩ := hS.2 h
      exact ⟨w, fun j hj => by rw [show ({p.frame σ with memory := m1} : Expr.Frame).memory = m1 from rfl,
        hk1 _ (by simp [pebAddr]) (by simp [pebAddr])]; exact hw j hj, rest⟩)
  have hm : (stmtsFx (genArgs N E C T r 0 tx).worker [prefix73, expert80] (genLib plan N E C T r 0 tx)).run
      (p.frame σ) = .ok (add80 N E C T r tx {p.frame σ with memory := m1} m2) := by
    show (stmtFx _ prefix73 _).run _ >>= (fun g => (stmtFx _ expert80 _).run g >>= Fx.ok.run) = _
    rw [h1, ok_bind', h2]; rfl
  have e := seg_flat hcode (by rw [hsig]; rfl) hpend hm hrun
  have em : (add80 N E C T r tx {p.frame σ with memory := m1} m2).memory = m2 := by unfold add80; split <;> rfl
  rw [em] at e; subst e
  intro j hj
  obtain ⟨v, hv, ev⟩ := hinv hlt j hj
  refine ⟨v, ?_, ev⟩
  rw [hk2 _ (by simp [prbAddr]) (by simp [prbAddr, sumAddr, sumRegion])]
  exact hv


/-! ## Round 31: one induction along the run for `K23G4` and the column frame -/

/-- Round 31. `LinkInvQ` at the initial configuration (the start of `Run.k23_linkQ`). -/
theorem LinkInvQ.init {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {tr : Trace} (σ : DistState) (hwalk : ∀ pc, l.start a = some pc → UWalkQ l a G Q pc tr) :
    LinkInvQ l a G Q tr (l.initial σ) := by
  have h0 : (l.initial σ).trace = [] := rfl
  refine ⟨fun b hb => ?_, fun hn => ⟨by simp [Launch.initial, hn], by rw [h0]; rfl, by simp [Launch.initial]⟩, ?_⟩
  · cases hs : l.start b <;> simp_all [Launch.initial]
  · cases tr with
    | nil => exact .inl (List.nil_prefix)
    | cons y rest =>
      cases hs : l.start a with
      | none => exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
          .inr (.inr (by simp [Launch.initial, hs]))⟩
      | some pc =>
        exact .inr ⟨[], y, rest, rfl, by rw [h0]; rfl, by simp [Launch.initial],
            .inl ⟨pc, by simp [Launch.initial, hs], hwalk pc hs⟩⟩

/-- Round 31. Two link invariants whose walks differ only in the last entry put a ready agent
inside its walk. -/
theorem k23_link_ready {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {Q : Trace → P → Prop}
    {L : Trace} {y₀ y₁ : Agent × Event} (hne : y₀ ≠ y₁) {c : Config P} {pc : P}
    (h0 : LinkInvQ l a G Q (L ++ [y₀]) c) (h1 : LinkInvQ l a G Q (L ++ [y₁]) c)
    (hpc : c.pc a = some (.ready pc)) : ∃ y rest, UWalkQ l a G Q pc (y :: rest) := by
  rcases h0.2.2 with hp0 | ⟨done, y, rest, -, -, -, hc⟩
  · rcases h1.2.2 with hp1 | ⟨done, y, rest, -, -, -, hc⟩
    · exfalso
      have e := (List.prefix_of_prefix_length_le hp0 hp1 (by simp)).eq_of_length (by simp)
      exact hne (by simpa using e)
    · rcases hc with ⟨pc', h, w⟩ | ⟨h', k, h, -⟩ | h <;> rw [hpc] at h <;> cases h
      exact ⟨_, _, w⟩
  · rcases hc with ⟨pc', h, w⟩ | ⟨h', k, h, -⟩ | h <;> rw [hpc] at h <;> cases h
    exact ⟨_, _, w⟩

/-- Round 31. The extra entry after `k23Own5` in the two link invariants of the run induction. -/
def k23Z (r tx i : Nat) : Agent × Event := (genAgent r 0 tx, ld72Ev r i)

/-- Round 31. **The column invariant of the run induction** (named obligations on a memory
predicate `I` that reads only the column cells): `I` holds initially; with the `num_tokens_*` cells
at their initial values it gives `K23G4` for every CTA 0 thread; the `DD:73`–`DD:86` segment of a
CTA 0 thread, run from the cursor after the patched `74` return, keeps it when it changes only the
thread's own `per_rank_buffer` column; and every group fire of a run keeps it. -/
structure K23ColInv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (σ : DistState) (I : DistState → Prop) : Prop where
  init : I σ
  g4 : ∀ m, I m → (∀ q, ¬ NotNT q → m.cell q = σ.cell q) → ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx m
  col : ∀ m m', (∀ r tx q, r < N → tx < 128 → K23Col N E r tx q → m'.cell q = m.cell q) → I m → I m'
  seg75 : ∀ r tx p m m', r < N → tx < 128 → tx < N → K23ArrHyp N E A r tx p → I m → K23G4 N E A r tx m →
    (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run m = some m' →
    (∀ r' tx' q, r' < N → tx' < 128 → K23Col N E r' tx' q → (∀ j < N, q ≠ prbAddr N r tx j) →
      m'.cell q = m.cell q) → I m'
  grp : ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
    I c.mem → ∀ a h t k final vs, c.pc a = some (.waiting h t k) →
      FireGroup (genK23Launch plan env σ₀ N E C A T) a c.toMachine (h :: t) final vs → I final.mem

/-- Round 31. The invariant of the run induction: the column invariant, and for every CTA 0 thread
the two link invariants with the cursor clause (`LinkInvQ`, walk `k23Own5 ++ [k23Z r tx i]`). -/
def K23RunJ (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (I : DistState → Prop) (c : Config (Except String Cursor)) : Prop :=
  I c.mem ∧ ∀ r tx, r < N → tx < 128 → ∀ i < 2,
    LinkInvQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PosQ (genK23Launch plan env σ₀ N E C A T) N E A r tx) (k23Own5 N E r tx ++ [k23Z r tx i]) c

/-- CANDIDATE (round 31). **One step of the run induction.** `K23G4` at the step's start comes
from the column invariant and the `num_tokens_*` frame; it moves the link invariants
(`LinkInvQ.step`). A segment that writes a column cell is a CTA 0 thread's (the CTAs `bx ≥ 1` by
`K23RestCol`, held for #2887), of the column's own thread (`genK23_ready_colOwnerZ`); its link
invariants put it inside its walk, where the cursor clause (`K23PosQ`) makes it the cursor after
the patched `74` return; every other column cell is outside the segment's write footprint. -/
theorem genK23_runJ_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) {σ : DistState} {I : DistState → Prop}
    (hI : K23ColInv plan env σ₀ N E C A T σ I)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hJ : K23RunJ plan env σ₀ N E C A T I s) : K23RunJ plan env σ₀ N E C A T I t := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  obtain ⟨hIs, hL⟩ := hJ
  have hG : ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx s.mem :=
    hI.g4 _ hIs (fun q hq => genK23_nt_frameS plan env σ₀ hN r0 hq)
  refine ⟨?_, fun r tx hr htx i hi =>
    (hL r tx hr htx i hi).step (genK23_threads plan env σ₀ N E C A T) (hG r tx hr htx) st⟩
  have hR := run_reach r0
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    change I mem
    by_cases hB : ∃ r tx q, r < N ∧ tx < 128 ∧ K23Col N E r tx q ∧
        q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
    · obtain ⟨r, tx, q, hr, htx, hc, hq⟩ := hB
      have hreach := hR.1 a _ atPC
      obtain ⟨pc0, hs⟩ := pcReach_started hreach
      obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
      cases pc with
      | error e =>
        rw [genK23_program plan env σ₀ hr' hbx htx'] at hq
        simp [Unroll.program] at hq
      | ok p =>
        have hb : bx = 0 := by
          by_contra hb
          exact k23Col_not_notCol hc (hrest r' bx tx' (.ok p) (by omega) hreach s.mem q hq)
        subst hb
        obtain ⟨e1, e2, hlt, -, -⟩ := genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hq hc
        subst e1 e2
        obtain ⟨y, rest, w⟩ := k23_link_ready (by simp [k23Z, ld72Ev]) (hL r' tx' hr' htx' 0 (by norm_num))
          (hL r' tx' hr' htx' 1 (by norm_num)) atPC
        rcases w.head hreach with hno | ⟨-, p', e, harr⟩
        · exact absurd (hno s.mem q hq) (k23Col_not_notCol hc)
        cases e
        refine hI.seg75 r' tx' p s.mem mem hr' htx' hlt harr hIs (hG r' tx' hr' htx') success
          fun r'' tx'' q' _ _ hc' hne => ?_
        by_cases hw : q' ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' 0 tx')).segment (.ok p)).writes s.mem
        · obtain ⟨e1', e2', -, ⟨j, hj, ej⟩, -⟩ :=
            genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hw hc'
          exact (hne j hj (by rw [ej, ← e1', ← e2'])).elim
        · exact (genK23_footReach_all plan env σ₀ N E C A T _ _ hreach).frame _ _ success q' hw
    · push Not at hB
      exact hI.col s.mem mem (fun r tx q hr htx hc =>
        (genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q (hB r tx q hr htx hc)) hIs
  | @fire b h tl k final values atPC owned events =>
    exact hI.grp xs s r0 hIs b h tl k final values atPC events
  | deliver outstanding =>
    rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 31). **The run invariant** (breaking the `hG` ↔ `K23SegCol` circle): under
the column invariant `K23ColInv` and `K23RestCol` (the CTAs `bx ≥ 1`, held for #2887), every run
from `σ` ends in a configuration where `I` holds and every CTA 0 thread has its two link
invariants. One induction along the run carries both: `K23G4` at each step comes from `I`, and
the column frame at each step from the link invariants. -/
theorem genK23_runInv (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} {I : DistState → Prop} (hI : K23ColInv plan env σ₀ N E C A T σ I)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23RunJ plan env σ₀ N E C A T I c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23RunJ plan env σ₀ N E C A T I s → K23RunJ plan env σ₀ N E C A T I f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (genK23_runJ_step plan env σ₀ hS hI hrest r0 st h0)
  intro sched c run
  exact H run [] (.nil _) ⟨hI.init, fun r tx hr htx i _ =>
    LinkInvQ.init σ (fun pc hs => genK23_walkQ plan env σ₀ hS hP hr htx hNE _ pc hs)⟩

/-- CANDIDATE (round 31). **`hG` from the run invariant**: `K23G4` holds at every memory of every
run, for every CTA 0 thread, under `K23ColInv` and `K23RestCol` (held for #2887). -/
theorem genK23_hG_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} {I : DistState → Prop} (hI : K23ColInv plan env σ₀ N E C A T σ I)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem :=
  fun r tx hr htx sched c run => hI.g4 _ (genK23_runInv plan env σ₀ hS hP hNE hI hrest sched c run).1
    (fun q hq => genK23_nt_frameS plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) run hq) r tx hr htx

/-- CANDIDATE (round 31). **`K23SegCol` with no run premise but `K23ColInv`**: `genK23_segColQ`
with `hG` from the run invariant; `K23RestCol` stays held for #2887. -/
theorem genK23_segColR (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    {σ : DistState} {I : DistState → Prop} (hI : K23ColInv plan env σ₀ N E C A T σ I)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T)) {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segColQ plan env σ₀ hS hP hNE (genK23_hG_of plan env σ₀ hS hP hNE hI hrest r tx hr htx) hrest


/-! ## Round 31: the run invariant at the `N = 2` witness -/

/-- Round 31. **Every column cell holds an int32 zero**: each column cell of every CTA 0 thread
reads as an integer whose int32 truncation is `0`. -/
def K23ColZ (N E : Nat) (m : DistState) : Prop :=
  ∀ r tx q, r < N → tx < 128 → K23Col N E r tx q → ∃ v, (m.cell q).readAs .int = some v ∧ nw v = 0

theorem psum2_zero {f : Nat → Int} (h0 : f 0 = 0) (h1 : f 1 = 0) : ∀ k ≤ 2, psum f k = 0 := by
  intro k hk; interval_cases k <;> simp [psum, h0, h1]

/-- CANDIDATE (round 31). **`K23ColInv` at the `N = 2` witness** with `I = K23ColZ 2 2`, from
`zeroMem`, under the group obligation `K23GrpColR` with the stored value `0` (CTA 0 and the CTAs
`bx ≥ 1`). The `DD:73`–`DD:86` step keeps `K23ColZ` because the `DD:74` prefix sums of int32 zeros
are zero (`genK23_seg75_val`). -/
theorem k23N2_colInv (e : Dist.Launch Unit) (σ₀ : DistState)
    (hgc : ∀ r tx, r < 2 → tx < 128 →
      K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :
    K23ColInv k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1 zeroMem (K23ColZ 2 2) := by
  have hz0 : ∀ p, (zeroMem.cell p).readAs .int = some (0 : Int) := fun p => by simp [zeroMem]
  refine ⟨fun r tx q _ _ _ => ⟨0, hz0 q, rfl⟩, ?_, ?_, ?_, ?_⟩
  · intro m hm hfr r tx hr htx
    have hnt : ∀ (n : String) (o : Nat), n = "num_tokens_per_rank" ∨ n = "num_tokens_per_expert" →
        (m.cell ⟨.global r, ⟨n⟩, o⟩).readAs .int = some 0 := fun n o hn => by
      rw [hfr _ (by rintro (h | h); exact h r rfl; rcases hn with rfl | rfl <;> simp [k23NT] at h)]
      exact hz0 _
    have hcol : ∀ q, K23Col 2 2 r tx q → (m.cell q).readAs .int = some (((m.cell q).readAs .int).getD 0) ∧
        nw (((m.cell q).readAs .int).getD 0) = 0 := fun q hq => by
      obtain ⟨v, hv, hn⟩ := hm r tx q hr htx hq
      rw [hv]; exact ⟨rfl, hn⟩
    refine ⟨fun _ => ⟨⟨0, hnt _ _ (.inl rfl)⟩, fun v _ => ⟨0, hnt _ _ (.inr rfl), by decide⟩⟩, ?_, ?_⟩
    · intro hlt
      refine ⟨fun j => ((m.cell (prbAddr 2 r tx j)).readAs .int).getD 0,
        fun j hj => (hcol _ (.inl ⟨hlt, j, hj, rfl⟩)).1, ?_⟩
      intro k hk
      rw [psum2_zero (hcol _ (.inl ⟨hlt, 0, by norm_num, rfl⟩)).2 (hcol _ (.inl ⟨hlt, 1, by norm_num, rfl⟩)).2 k hk]
      simp [In32]
    · intro hlt
      have h0 := (hcol _ (.inr ⟨hlt, 0, by norm_num, rfl⟩)).2
      have h1 := (hcol _ (.inr ⟨hlt, 1, by norm_num, rfl⟩)).2
      refine ⟨fun j => ((m.cell (pebAddr 2 2 r tx j)).readAs .int).getD 0,
        fun j hj => (hcol _ (.inr ⟨hlt, j, hj, rfl⟩)).1, fun k hk => ?_, by norm_num, ?_, ?_⟩
      · rw [psum2_zero h0 h1 k hk]; simp [In32]
      · rw [psum2_zero h0 h1 2 le_rfl]; norm_num
      · rw [psum2_zero h0 h1 2 le_rfl]; simp [In32]
  · intro m m' h hm r tx q hr htx hc
    rw [h r tx q hr htx hc]; exact hm r tx q hr htx hc
  · intro r tx p m m' hr htx hlt harr hm hG hrun hfr
    obtain ⟨z, hz, hs⟩ := hG.2.1 hlt
    have hzz : ∀ j < 2, nw (z j) = 0 := fun j hj => by
      obtain ⟨v, hv, hn⟩ := hm r tx _ hr htx (.inl ⟨hlt, j, hj, rfl⟩)
      rw [hz j hj] at hv; cases hv; exact hn
    have hinv := genK23_seg75_val k23N2Plan (k23N2Env e) σ₀ hr htx hlt (by norm_num) harr hz hs hG.2 hrun
    intro r' tx' q hr' htx' hc
    by_cases hq : ∃ j < 2, q = prbAddr 2 r tx j
    · obtain ⟨j, hj, rfl⟩ := hq
      obtain ⟨v, hv, ev⟩ := hinv j hj
      refine ⟨v, hv, ?_⟩
      rw [ev, if_pos (by omega)]
      exact psum2_zero (hzz 0 (by norm_num)) (hzz 1 (by norm_num)) (j + 1) (by omega)
    · push Not at hq
      rw [hfr r' tx' q hr' htx' hc hq]; exact hm r' tx' q hr' htx' hc
  · intro sched c run hm a h t k final vs hpc hf r tx q hr htx hc
    rcases k23_fireGroup_col (sv := fun _ => k23Zero) hf (fun x hx hw => hgc r tx hr htx sched c run a h t k hpc x hx q hw hc) with e | e
    · rw [e]; exact hm r tx q hr htx hc
    · rw [e]; exact ⟨0, by simp [k23Zero], rfl⟩

/-- CANDIDATE (round 31). **`K23G4` along every run at the `N = 2` witness** (not vacuous): from
`zeroMem`, every memory of every run satisfies `K23G4` for every CTA 0 thread, under `K23RestCol`
(the segments of the CTAs `bx ≥ 1`, held for #2887) and `K23GrpColR` with the stored value `0`. -/
theorem genK23_hG_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgc : ∀ r tx, r < 2 → tx < 128 →
      K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      K23G4 2 2 1 r tx c.mem :=
  genK23_hG_of k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1) (by norm_num)
    (k23N2_colInv e σ₀ hgc) hrest

/-- CANDIDATE (round 31). **`K23SegCol` at the `N = 2` witness** with no run premise: under
`K23RestCol` (held for #2887) and `K23GrpColR` with the stored value `0`. -/
theorem genK23_segCol_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgc : ∀ r tx, r < 2 → tx < 128 →
      K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :
    ∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem :=
  fun _ _ hr htx => genK23_segColR k23N2Plan (k23N2Env e) σ₀ (by norm_num [K23Sizes]) (k23Plan_sat 2 1 1)
    (by norm_num) (k23N2_colInv e σ₀ hgc) hrest hr htx

/-- CANDIDATE (round 31). **The `N = 2` CTA 0 rosters with `K23SegCol` discharged**: what remains
are `K23RestCol` (held for #2887) and `K23GrpColR` with the stored value `0`. -/
theorem genK23_cta0_rosters_N2R (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hgc : ∀ r tx, r < 2 → tx < 128 →
      K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem)
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init_N2G e σ₀ (genK23_segCol_N2 e σ₀ hrest hgc) hgc run


/-! ## Round 31: the stored values of the column groups (the data clause) -/

/-- Round 31. Every global `num_tokens_*` cell holds the int32 zero. -/
def K23NTZ (m : DistState) : Prop := ∀ q, ¬ NotNT q → m.cell q = k23Zero

theorem k23NTZ_read {m : DistState} (h : K23NTZ m) {n : String}
    (hn : n = "num_tokens_per_rank" ∨ n = "num_tokens_per_expert") (r o : Nat) :
    (m.cell ⟨.global r, ⟨n⟩, o⟩).readAs .int = some 0 := by
  rw [h _ (by rintro (h' | h'); exact h' r rfl; rcases hn with rfl | rfl <;> simp [k23NT] at h')]
  simp [k23Zero]

/-- Round 31. **The data clause**: if the walked entry writes a column-region cell `q`, then at
every memory satisfying `G` whose `num_tokens_*` cells are zero, the group the cursor emits is a
store of the int32 zero into `q`. -/
def K23DataQ {P : Type} (l : Launch P) (a : Agent) (G : DistState → Prop) : Trace → P → Prop
  | [], _ => True
  | y :: _, pc => ∀ q ∈ y.2.writeCells, ¬ NotCol q → ∀ σ, G σ → K23NTZ σ → ∀ e k,
      (l.program a).next pc σ = .emitGroup e [] k → e.data = .store k23Zero ∧ ∃ m, e.event = .access .store q m

theorem k23DataQ_nocol {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {y : Agent × Event}
    {tr : Trace} {pc : P} (h : ∀ q ∈ y.2.writeCells, NotCol q) : K23DataQ l a G (y :: tr) pc :=
  fun q hq hc => absurd (h q hq) hc

theorem k23DataQ_stop {P : Type} {l : Launch P} {a : Agent} {G : DistState → Prop} {tr : Trace} {pc : P}
    (hf : ∀ σ, G σ → (l.program a).next pc σ = .finish) : K23DataQ l a G tr pc := by
  cases tr with
  | nil => trivial
  | cons y tr => intro q _ _ σ hG _ e k hn; rw [hf σ hG] at hn; cases hn

/-- Round 31. The cursor clause with the data clause. -/
def K23PQ (l : Dist.Launch (Except String Cursor)) (N E A r tx : Nat) (G : DistState → Prop) (w : Trace)
    (pc : Except String Cursor) : Prop :=
  K23PosQ l N E A r tx w pc ∧ K23DataQ l (genAgent r 0 tx) G w pc

theorem UWalkQ.stopPQ {l : Dist.Launch (Except String Cursor)} {N E A r tx : Nat} {G : DistState → Prop}
    {tr : Trace} {pc : Except String Cursor} (hq : K23PosQ l N E A r tx tr pc)
    (hf : ∀ σ, G σ → (l.program (genAgent r 0 tx)).next pc σ = .finish) :
    UWalkQ l (genAgent r 0 tx) G (K23PQ l N E A r tx G) pc tr :=
  .stop ⟨hq, k23DataQ_stop hf⟩ hf

macro "k23d" : tactic => `(tactic| (
    apply k23DataQ_nocol
    intro q hq
    simp [Event.writeCells, BlocksCut.half, SyncCut.half, ld72Ev, BlocksCut.counter, SyncCut.phaseObject,
      BlocksCut.wordRelease] at hq
    try (subst hq; exact .inr (by simp [k23ColRegions, BlocksCut.wordOn, view]))))

macro "k23z" : tactic => `(tactic| first | rfl | simp [k23Zero] | decide)

theorem genK23_uwalk_itersGQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (hR : noColStore (Statement.subsL (R.takeWhile fun s => !Cursor.site [] s)) = Bool.true)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine .cons ⟨by k23q, fun q hq _ σ₁ hG hZ e k hn => by
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1
        (k23NTZ_read hZ (.inr rfl) _ _) (by decide)] at hn
      cases hn; simp [st68Tr, Event.writeCells] at hq; subst hq; exact ⟨by k23z, _, rfl⟩⟩
      (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23_uwalk_itersGQD plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 hR hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23_uwalk_lt_tlGQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine .cons ⟨by k23q, fun q hq _ σ'' hG hZ e k hn => by
      rw [genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' (k23NTZ_read hZ (.inl rfl) _ _)] at hn
      cases hn; simp [Event.writeCells] at hq; subst hq; exact ⟨by k23z, _, rfl⟩⟩
    (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine .cons ⟨by k23q, fun q hq _ σ₁ hG hZ e k hn => by
      rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
        (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ (k23NTZ_read hZ (.inr rfl) _ _) (by decide)] at hn
      cases hn; simp [Event.writeCells] at hq; subst hq; exact ⟨by k23z, _, rfl⟩⟩
    (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  refine genK23_uwalk_itersGQD plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 (by exact rfl) (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

theorem genK23_uwalk_geGQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop} (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hge : N ≤ tx)
    {p : Cursor} (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (hk : ∀ σ σ' σ'' σ₄ σ₅ σ₆, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G)
      (.ok ((Cursor.start ((q74ge N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none)
        σ' σ'' σ₄ σ₅).frame σ₆) ((bx0 Bool.true).drop 6) []).barrierNext sync 1)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok p)
      (k23Own2 N E r tx ++ tl) := by
  rw [k23Own2, k23Sync, k23Mid, if_neg (by omega), if_neg (by omega)]
  have hc := fun σ σ' σ'' => genK23_cta0_dd70_ge plan env σ₀ hS hr htx hge hs σ σ' σ''
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ σ).1)
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ' σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ').2.1)
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ'' _ => ⟨_, _, (hc σ σ' σ'').2.2, rfl, rfl⟩)
    (fun σ'' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ' σ'').2.2)
  have h4 := fun σb => genK23_dd70_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σb
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ₄ _ => ⟨_, _, h4 σ₄, rfl, rfl⟩)
    (fun σ₄ e k _ _ hn => ?_)
  cases hn.symm.trans (h4 σ₄)
  have h5 := fun σ₅ => genK23_sync74_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hge σ σ' σ'' σ₄ σ₅
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₅ _ => ⟨_, _, h5 σ₅, rfl, rfl⟩)
    (fun σ₅ e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σ₅)
  have h6 := fun σ₆ => genK23_sync74_return_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ'' σ₄ σ₅ σ₆
  exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h6 σ₆, rfl, rfl⟩)
    (fun σ₆ e k _ _ hn => by cases hn.symm.trans (h6 σ₆); exact hk σ σ' σ'' σ₄ σ₅ σ₆)

theorem genK23_uwalk99QD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hP : K23Plan plan N C) {G : DistState → Prop}
    (q : Cursor) (htodo : q.todo = rest87) (hsig : q.signals = []) (hpend : q.pending = none)
    (hterm : q.terminal = none) (hL : Names91 N C r tx q.names)
    (hsph : q.names.lookup SyncCut.phaseName = some (.integer 4)) (z : Trace) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok q) (k23Seg99 N r tx ++ z) := by
  have hx := names99_of hL hsph
  by_cases hlt : tx < N
  · rw [k23Seg99, if_pos hlt, if_pos hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_word plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt hP q htodo hsig hpend hterm hL
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have hw : Names99 N r tx ((c99 q).wordNext dd70 `barrier_signal 0).names := hx.skip rfl rfl rfl rfl rfl rfl rfl rfl
    have h2 := genK23_dd99_arrive_lt plan env σ₀ (E := E) (A := A) (T := T) hr htx hlt q hL
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h2 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h4 := genK23_ld105_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt _ hw
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [ld72Ev] at h) (fun σ _ => ⟨_, _, h4 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h4 σ)
    rcases k72_spec (q105 N E C T r tx (genLib plan N E C T r 0 tx) ((c99 q).wordNext dd70 `barrier_signal 0) σ) vs
      with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
    · rw [he]; exact UWalkQ.stopPQ (by k23q) fun σ' _ => genK23_next_error plan env σ₀ hr htx e σ'
    · rw [he]
      have h5 := fun σ' => genK23_sync107_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx _ hw σ σ' h0 h1'
      refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h5 σ', rfl, rfl⟩)
        (fun σ' e k vs _ hn => ?_)
      cases hn.symm.trans (h5 σ')
      have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
        (r99 ((c99 q).wordNext dd70 `barrier_signal 0)) (names99_rv (k := 5) (names99_rv (k := 4) hw)).thr
      exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
        (fun σ'' e k vs _ hn => by
          cases hn.symm.trans (h6 σ'')
          exact UWalkQ.stopPQ (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)
  · rw [k23Seg99, if_neg hlt, if_neg hlt]
    simp only [List.cons_append, List.nil_append]
    have h1 := genK23_dd99_arrive_ge plan env σ₀ (E := E) (A := A) (T := T) hr htx (by omega) hP q htodo hsig hpend hterm hL
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h1 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h1 σ)
    have h3 := genK23_dd99_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx q hx
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, h3 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h3 σ)
    have h5 := genK23_sync107_arrive_ge plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx (by omega) q hx
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ _ => ⟨_, _, h5 σ, rfl, rfl⟩)
      (fun σ e k vs _ hn => ?_)
    cases hn.symm.trans (h5 σ)
    have h6 := genK23_sync107_return plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      (r99 q) (names99_rv (k := 5) (names99_rv (k := 4) hx)).thr
    exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ'' _ => ⟨_, _, h6 σ'', rfl, rfl⟩)
      (fun σ'' e k vs _ hn => by
        cases hn.symm.trans (h6 σ'')
        exact UWalkQ.stopPQ (by k23q) fun σ₃ _ => genK23_finish107 plan env σ₀ hr htx _ σ₃)

theorem genK23_uwalk87GQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hN : N < 2^31) {G : DistState → Prop}
    (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (p : Cursor) (htodo : p.todo = (bx0 Bool.true).drop 6) (hsig : p.signals = []) (hpend : p.pending = none)
    (hterm : p.terminal = none) (hL : SegNames N E A r tx p.names) (hi : p.fixed.contains `i = Bool.false)
    (hph : p.names.lookup SyncCut.phaseName = some (.integer 2)) {tl : Trace}
    (hk : UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok (q88 N E C T r tx p)) tl)
    (htl : tl.length = (k23Seg99 N r tx).length + 1 := by simp) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G) (.ok p) (k23Seg87 r tx ++ tl) := by
  have h1 := fun σ hσ => genK23_sync87_arrive plan env σ₀ (C := C) (T := T) hr htx hN p htodo hsig hpend hterm
    hL hi hph σ (hGS σ hσ)
  refine .cons ⟨k23PosQ_arr (by show tl.length + 1 + 1 = (k23Seg99 N r tx).length + 1 + 1 + 1; omega) ⟨htodo, hsig, hpend, hterm, hL, hi, hph⟩, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ hσ => ⟨_, _, h1 σ hσ, rfl, rfl⟩)
    (fun σ e k vs hσ hn => ?_)
  cases hn.symm.trans (h1 σ hσ)
  have h2 := fun σ' => genK23_sync87_return plan env σ₀ (C := C) (A := A) (T := T) hr htx p hL σ'
  exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ' _ => ⟨_, _, h2 σ', rfl, rfl⟩)
    (fun σ' e k vs _ hn => by cases hn.symm.trans (h2 σ'); exact hk)

theorem genK23_uwalk71_lt5QD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) (hP : K23Plan plan N C)
    {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx G)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  rw [k23Sync3, if_pos hlt]
  have h1 := fun σ₅ => genK23_ld72_next plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x
  refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [ld72Ev] at h) (fun σ₅ _ => ⟨_, _, h1 σ₅, rfl, rfl⟩) (fun σ₅ e k vs _ hn => ?_)
  cases hn.symm.trans (h1 σ₅)
  rcases k72_spec (q72 N E C T r tx (genLib plan N E C T r 0 tx) (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄ σ₅) vs
    with ⟨e, he⟩ | ⟨i, h0, h1', he⟩
  · rw [he]; exact UWalkQ.stopPQ (by k23q) fun σ₆ _ => genK23_next_error plan env σ₀ hr htx e σ₆
  · rw [he]
    have h2 := fun σ₆ => genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1'
    refine .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₆ _ => ⟨_, _, h2 σ₆, rfl, rfl⟩)
      (fun σ₆ e k vs _ hn => ?_)
    cases hn.symm.trans (h2 σ₆)
    have h3 := fun σ₇ => genK23_sync74_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx
      σ σ' σ₂ σ₃ σ₄ σ₅ σ₇ x
    exact .cons ⟨by k23q, by k23d⟩ (fun _ h => by simp [SyncCut.half] at h) (fun σ₇ _ => ⟨_, _, h3 σ₇, rfl, rfl⟩)
      (fun σ₇ e k vs _ hn => by
        cases hn.symm.trans (h3 σ₇)
        have hs := segNames_lt plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇
        exact genK23_uwalk87GQD plan env σ₀ hr htx hN hGS
          (p74lt N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇) rfl rfl rfl rfl hs.1 hs.2 rfl
          (genK23_uwalk99QD plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_lt plan σ σ' σ₂ σ₃ x σ₄ σ₅ σ₇)) rfl [z0]))

theorem genK23_uwalk5QD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (pc : Except String Cursor)
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx) (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx (K23G4 N E A r tx)) pc
      (k23Own5 N E r tx ++ [z0]) := by
  have hN : N < 2^31 := by have := hS.2.1; omega
  cases pc with
  | error e => exact UWalkQ.stopPQ (by k23q) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    by_cases hlt : tx < N
    · simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
      exact genK23_uwalk_lt_tlGQD plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
        (fun σ σ' σ₂ σ₃ σ₄ x => genK23_uwalk71_lt5QD plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)
    · simp only [k23Own5, k23Own4, k23Own3_ge (show N ≤ tx by omega), List.append_assoc]
      exact genK23_uwalk_geGQD plan env σ₀ hS hr htx (by omega) hs _ (fun σ σ' σ'' σ₄ σ₅ σ₆ =>
        genK23_uwalk87GQD plan env σ₀ hr htx hN (fun _ h => h.2)
          (p74ge N E C A T r tx (genLib plan N E C T r 0 tx) σ σ' σ'' σ₄ σ₅ σ₆) rfl rfl rfl rfl
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).1
          (segNames_ge plan (N := N) (E := E) (C := C) (A := A) (T := T) (r := r) (tx := tx) σ σ' σ'' σ₄ σ₅ σ₆).2 rfl
          (genK23_uwalk99QD plan env σ₀ hr htx hP _ rfl rfl rfl rfl
            (names91_q88 (names91_ge plan σ σ' σ'' σ₄ σ₅ σ₆)) rfl [z0]))

/-- Round 31. **The walk with the cursor and data clauses** (`K23WalkQ` with `K23PQ`). -/
def K23WalkQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T r tx : Nat)
    (z : Agent × Event) : Prop :=
  ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx (K23G4 N E A r tx)) pc (k23Own5 N E r tx ++ [z])

/-- CANDIDATE (round 31). **`K23WalkQD` holds**: the round 30 walk with the data clause at every
cursor; the three column stores (`DD:66`, the first and the later `DD:68`) store the int32
truncation of a `num_tokens_*` cell read in the same segment (`genK23_dd66_next`,
`genK23_cta0_dd67_st`, `genK23_dd68_next_cell`), which is zero when those cells are. -/
theorem genK23_walkQD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hNE : N ≤ E) (z0 : Agent × Event) : K23WalkQD plan env σ₀ N E C A T r tx z0 := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  exact fun pc hs => genK23_uwalk5QD plan env σ₀ hS hP hr htx hNE pc hs z0


/-! ## Round 31: the run invariant with the data clause, from int32-zero inputs -/

theorem psum_zeroN {f : Nat → Int} {N : Nat} (h : ∀ j < N, f j = 0) : ∀ k ≤ N, psum f k = 0
  | 0, _ => rfl
  | k + 1, hk => by
    simp only [psum]; rw [psum_zeroN h k (by omega), h k (by omega)]; simp

/-- CANDIDATE (round 31). **`K23G4` from int32-zero columns and `num_tokens_*` cells**, for every
CTA 0 thread, when `0 < A < 2^31`. -/
theorem k23G4_of_colZ {N E A : Nat} (hA : 0 < A) (hA2 : A < 2^31) {m : DistState} (hC : K23ColZ N E m)
    (hT : K23NTZ m) : ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx m := by
  intro r tx hr htx
  have hcol : ∀ q, K23Col N E r tx q → (m.cell q).readAs .int = some (((m.cell q).readAs .int).getD 0) ∧
      nw (((m.cell q).readAs .int).getD 0) = 0 := fun q hq => by
    obtain ⟨v, hv, hn⟩ := hC r tx q hr htx hq
    rw [hv]; exact ⟨rfl, hn⟩
  refine ⟨fun _ => ⟨⟨0, k23NTZ_read hT (.inl rfl) _ _⟩, fun v _ => ⟨0, k23NTZ_read hT (.inr rfl) _ _, by decide⟩⟩, ?_, ?_⟩
  · intro hlt
    refine ⟨fun j => ((m.cell (prbAddr N r tx j)).readAs .int).getD 0,
      fun j hj => (hcol _ (.inl ⟨hlt, j, hj, rfl⟩)).1, fun k hk => ?_⟩
    rw [psum_zeroN (fun j hj => (hcol _ (.inl ⟨hlt, j, hj, rfl⟩)).2) k hk]; simp [In32]
  · intro hlt
    have hz := psum_zeroN (fun j hj => (hcol _ (.inr ⟨hlt, j, hj, rfl⟩)).2)
    refine ⟨fun j => ((m.cell (pebAddr N E r tx j)).readAs .int).getD 0,
      fun j hj => (hcol _ (.inr ⟨hlt, j, hj, rfl⟩)).1, fun k hk => ?_, hA, ?_, ?_⟩
    · rw [hz k hk]; simp [In32]
    · rw [hz N le_rfl]; omega
    · rw [hz N le_rfl, zero_add, Int.fdiv_eq_ediv_of_nonneg _ (by omega : (0 : Int) ≤ A),
        Int.ediv_eq_zero_of_lt (by omega) (by omega)]
      simp [In32]

/-- CANDIDATE (round 31). **The `DD:73`–`DD:86` segment keeps the columns int32 zero**: the
`DD:74` prefix sums of int32 zeros are zero (`genK23_seg75_val`). -/
theorem k23ColZ_seg75 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31) {p : Cursor}
    (harr : K23ArrHyp N E A r tx p) {m m' : DistState} (hm : K23ColZ N E m) (hG : K23G4 N E A r tx m)
    (hrun : (((genK23Launch plan env σ₀ N E C A T).program (genAgent r 0 tx)).segment (.ok p)).run m = some m')
    (hfr : ∀ r' tx' q, r' < N → tx' < 128 → K23Col N E r' tx' q → (∀ j < N, q ≠ prbAddr N r tx j) →
      m'.cell q = m.cell q) : K23ColZ N E m' := by
  obtain ⟨z, hz, hs⟩ := hG.2.1 hlt
  have hzz : ∀ j < N, nw (z j) = 0 := fun j hj => by
    obtain ⟨v, hv, hn⟩ := hm r tx _ hr htx (.inl ⟨hlt, j, hj, rfl⟩)
    rw [hz j hj] at hv; cases hv; exact hn
  have hinv := genK23_seg75_val plan env σ₀ hr htx hlt hN harr hz hs hG.2 hrun
  intro r' tx' q hr' htx' hc
  by_cases hq : ∃ j < N, q = prbAddr N r tx j
  · obtain ⟨j, hj, rfl⟩ := hq
    obtain ⟨v, hv, ev⟩ := hinv j hj
    refine ⟨v, hv, ?_⟩
    rw [ev, if_pos (by omega)]
    exact psum_zeroN hzz (j + 1) (by omega)
  · push Not at hq
    rw [hfr r' tx' q hr' htx' hc hq]; exact hm r' tx' q hr' htx' hc

/-- Round 31. **No reachable group of a CTA `bx ≥ 1` writes a column cell** (named; held for
#2887). The group half of the CTAs `bx ≥ 1`, beside `K23RestCol` for their segments. -/
def K23RestColG (l : Dist.Launch (Except String Cursor)) : Prop :=
  ∀ r bx tx h t k, 1 ≤ bx → PCReach l (genAgent r bx tx) (.waiting h t k) →
    ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, NotCol q

/-- Round 31. The invariant of the run induction with the data clause: int32-zero columns; for
every CTA 0 thread the two link invariants with `K23PQ`; and every group a CTA 0 thread waits to
fire stores the int32 zero into each column-region cell it writes. -/
def K23RunJD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState) (N E C A T : Nat)
    (c : Config (Except String Cursor)) : Prop :=
  K23ColZ N E c.mem ∧
  (∀ r tx, r < N → tx < 128 → ∀ i < 2,
    LinkInvQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23PQ (genK23Launch plan env σ₀ N E C A T) N E A r tx (K23G4 N E A r tx)) (k23Own5 N E r tx ++ [k23Z r tx i]) c) ∧
  ∀ r tx h t k, r < N → tx < 128 → c.pc (genAgent r 0 tx) = some (.waiting h t k) →
    ∀ x ∈ h :: t, ∀ q ∈ x.event.writeCells, ¬ NotCol q → x.data = .store k23Zero ∧ ∃ m, x.event = .access .store q m

/-- CANDIDATE (round 31). **One step of the run induction with the data clause.** -/
theorem genK23_runJD_step (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hA : 0 < A) {σ : DistState} (hZ : K23NTZ σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T))
    {xs : Schedule} {s t : Config (Except String Cursor)} {ch : Choice}
    (r0 : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s)
    (st : step (genK23Launch plan env σ₀ N E C A T) s ch t)
    (hJ : K23RunJD plan env σ₀ N E C A T s) : K23RunJD plan env σ₀ N E C A T t := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  obtain ⟨hIs, hL, hD⟩ := hJ
  have hNT : K23NTZ s.mem := fun q hq => (genK23_nt_frameS plan env σ₀ hN r0 hq).trans (hZ q hq)
  have hG : ∀ r tx, r < N → tx < 128 → K23G4 N E A r tx s.mem :=
    k23G4_of_colZ hA hS.2.2.2.2.1 hIs hNT
  have hR := run_reach r0
  refine ⟨?_, fun r tx hr htx i hi =>
    (hL r tx hr htx i hi).step (genK23_threads plan env σ₀ N E C A T) (hG r tx hr htx) st, ?_⟩
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      subst code
      change K23ColZ N E mem
      by_cases hB : ∃ r tx q, r < N ∧ tx < 128 ∧ K23Col N E r tx q ∧
          q ∈ (((genK23Launch plan env σ₀ N E C A T).program a).segment pc).writes s.mem
      · obtain ⟨r, tx, q, hr, htx, hc, hq⟩ := hB
        have hreach := hR.1 a _ atPC
        obtain ⟨pc0, hs⟩ := pcReach_started hreach
        obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
        cases pc with
        | error e =>
          rw [genK23_program plan env σ₀ hr' hbx htx'] at hq
          simp [Unroll.program] at hq
        | ok p =>
          have hb : bx = 0 := by
            by_contra hb
            exact k23Col_not_notCol hc (hrest r' bx tx' (.ok p) (by omega) hreach s.mem q hq)
          subst hb
          obtain ⟨e1, e2, hlt, -, -⟩ := genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hq hc
          subst e1 e2
          obtain ⟨y, rest, w⟩ := k23_link_ready (by simp [k23Z, ld72Ev]) (hL r' tx' hr' htx' 0 (by norm_num))
            (hL r' tx' hr' htx' 1 (by norm_num)) atPC
          rcases w.head.1 hreach with hno | ⟨-, p', e, harr⟩
          · exact absurd (hno s.mem q hq) (k23Col_not_notCol hc)
          cases e
          refine k23ColZ_seg75 plan env σ₀ hr' htx' hlt (by have := hS.2.1; omega) harr hIs (hG r' tx' hr' htx') success
            fun r'' tx'' q' _ _ hc' hne => ?_
          by_cases hw : q' ∈ (((genK23Launch plan env σ₀ N E C A T).program (genAgent r' 0 tx')).segment (.ok p)).writes s.mem
          · obtain ⟨e1', e2', -, ⟨j, hj, ej⟩, -⟩ :=
              genK23_ready_colOwnerZ plan env σ₀ hN hr' hbx htx' hreach (.inl rfl) s.mem hw hc'
            exact (hne j hj (by rw [ej, ← e1', ← e2'])).elim
          · exact (genK23_footReach_all plan env σ₀ N E C A T _ _ hreach).frame _ _ success q' hw
      · push Not at hB
        intro r tx q hr htx hc
        rw [(genK23_footReach_all plan env σ₀ N E C A T _ _ (hR.1 _ _ atPC)).frame _ _ success q (hB r tx q hr htx hc)]
        exact hIs r tx q hr htx hc
    | @fire b h tl k final values atPC owned events =>
      change K23ColZ N E final.mem
      intro r tx q hr htx hc
      obtain ⟨pc0, hs⟩ := pcReach_started (hR.1 _ _ atPC)
      obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
      by_cases hb : bx = 0
      · subst hb
        rcases k23_fireGroup_col (sv := fun _ => k23Zero) events (fun x hx hw =>
            let d := hD r' tx' h tl k hr' htx' atPC x hx q hw (k23Col_not_notCol hc); ⟨d.2, d.1⟩) with e | e
        · rw [e]; exact hIs r tx q hr htx hc
        · rw [e]; exact ⟨0, by simp [k23Zero], rfl⟩
      · rw [events.cell_frame (fun x hx hw =>
          k23Col_not_notCol hc (hrestG r' bx tx' h tl k (by omega) (hR.1 _ _ atPC) x hx q hw))]
        exact hIs r tx q hr htx hc
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  · cases st with
    | @segment a pc seg mem atPC code owner access success =>
      intro r tx h' t' k hr htx hpc
      by_cases ea : genAgent r 0 tx = a
      · subst ea
        change Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_self] at hpc
        obtain ⟨y, rest, w⟩ := k23_link_ready (by simp [k23Z, ld72Ev]) (hL r tx hr htx 0 (by norm_num))
          (hL r tx hr htx 1 (by norm_num)) atPC
        cases w with
        | cons hq _ hh _ =>
          obtain ⟨e, k0, hn, -, hy⟩ := hh s.mem (hG r tx hr htx)
          rw [hn] at hpc
          cases hpc
          intro x hx q hw hc
          rcases List.mem_singleton.1 hx with rfl
          exact hq.2 q (by rw [← hy]; exact hw) hc s.mem (hG r tx hr htx) hNT _ _ hn
        | stop _ hf =>
          rw [hf s.mem (hG r tx hr htx)] at hpc; cases hpc
      · change Function.update s.pc a _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_of_ne ea] at hpc
        exact hD r tx h' t' k hr htx hpc
    | @fire b h tl k final values atPC owned events =>
      intro r tx h' t' k' hr htx hpc
      by_cases ea : genAgent r 0 tx = b
      · subst ea
        change Function.update s.pc (genAgent r 0 tx) _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_self] at hpc; cases hpc
      · change Function.update s.pc b _ (genAgent r 0 tx) = _ at hpc
        rw [Function.update_of_ne ea] at hpc
        exact hD r tx h' t' k' hr htx hpc
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding

/-- CANDIDATE (round 31). **The run invariant from int32-zero inputs** (the `hG` ↔ `K23SegCol`
circle broken for CTA 0): from a memory whose `num_tokens_*` and column cells are int32 zeros,
every run keeps the columns int32 zero, carries the link invariants with the cursor and data
clauses, and every waiting CTA 0 group stores zeros into column cells. The CTAs `bx ≥ 1` are the
named held premises `K23RestCol` (segments) and `K23RestColG` (groups), for #2887. -/
theorem genK23_runInvD (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) (hA : 0 < A)
    {σ : DistState} (hZ : K23NTZ σ) (hC : K23ColZ N E σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23RunJD plan env σ₀ N E C A T c := by
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23RunJD plan env σ₀ N E C A T s → K23RunJD plan env σ₀ N E C A T f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih =>
      exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (genK23_runJD_step plan env σ₀ hS hA hZ hrest hrestG r0 st h0)
  intro sched c run
  refine H run [] (.nil _) ⟨hC, fun r tx hr htx i _ =>
    LinkInvQ.init σ (fun pc hs => genK23_walkQD plan env σ₀ hS hP hr htx hNE _ pc hs), ?_⟩
  intro r tx h t k _ _ hpc
  simp [Launch.initial] at hpc

/-- CANDIDATE (round 31). **`K23G4` along every run from int32-zero inputs** (`hG`). -/
theorem genK23_hG_zero (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) (hA : 0 < A)
    {σ : DistState} (hZ : K23NTZ σ) (hC : K23ColZ N E σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) :
    ∀ r tx, r < N → tx < 128 → ∀ sched c,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23G4 N E A r tx c.mem :=
  fun r tx hr htx sched c run => k23G4_of_colZ hA hS.2.2.2.2.1
    (genK23_runInvD plan env σ₀ hS hP hNE hA hZ hC hrest hrestG sched c run).1
    (fun q hq => (genK23_nt_frameS plan env σ₀ (by have := hS.2.1; unfold int32Limit; omega) run hq).trans (hZ q hq))
    r tx hr htx

/-- CANDIDATE (round 31). **`K23GrpColR` from int32-zero inputs**, with the stored value `0`:
CTA 0 groups by the data clause, the CTAs `bx ≥ 1` by `K23RestColG` (held for #2887). -/
theorem genK23_grpColR_zero (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) (hA : 0 < A)
    {σ : DistState} (hZ : K23NTZ σ) (hC : K23ColZ N E σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) (r tx : Nat) :
    K23GrpColR N E r tx (fun _ => k23Zero) (genK23Launch plan env σ₀ N E C A T) σ := by
  intro sched c run a h t k hpc x hx q hw hc
  obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach run).1 _ _ hpc)
  obtain ⟨r', bx, tx', hr', hbx, htx', rfl⟩ := genK23_start_some hs
  by_cases hb : bx = 0
  · subst hb
    obtain ⟨d1, d2⟩ := (genK23_runInvD plan env σ₀ hS hP hNE hA hZ hC hrest hrestG sched c run).2.2
      r' tx' h t k hr' htx' hpc x hx q hw (k23Col_not_notCol hc)
    exact ⟨d2, d1⟩
  · exact absurd (hrestG r' bx tx' h t k (by omega) ((run_reach run).1 _ _ hpc) x hx q hw) (k23Col_not_notCol hc)

/-- CANDIDATE (round 31). **`K23SegCol` from int32-zero inputs** (`genK23_segColQ` with `hG`). -/
theorem genK23_segCol_zero (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E) (hA : 0 < A)
    {σ : DistState} (hZ : K23NTZ σ) (hC : K23ColZ N E σ)
    (hrest : K23RestCol (genK23Launch plan env σ₀ N E C A T))
    (hrestG : K23RestColG (genK23Launch plan env σ₀ N E C A T)) {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    K23SegCol N E r tx (genK23Launch plan env σ₀ N E C A T) σ :=
  genK23_segColQ plan env σ₀ hS hP hNE (genK23_hG_zero plan env σ₀ hS hP hNE hA hZ hC hrest hrestG r tx hr htx) hrest

theorem k23N2_zeroIn : K23NTZ zeroMem ∧ K23ColZ 2 2 zeroMem :=
  ⟨fun _ _ => rfl, fun _ _ q _ _ _ => ⟨0, by simp [zeroMem], rfl⟩⟩

/-- CANDIDATE (round 31). **(1)–(2) at the `N = 2` witness**: from `zeroMem`, `K23G4` holds along
every run (not vacuous) and `K23SegCol` and `K23GrpColR` hold, with only the CTAs `bx ≥ 1` left as
the named held premises `K23RestCol` and `K23RestColG` (#2887). -/
theorem genK23_N2_runInv (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)) :
    (∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c → K23G4 2 2 1 r tx c.mem) ∧
    (∀ r tx, r < 2 → tx < 128 → K23SegCol 2 2 r tx (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) ∧
    (∀ r tx, K23GrpColR 2 2 r tx (fun _ => k23Zero) (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) zeroMem) :=
  have hS : K23Sizes 2 2 1 1 1 := by norm_num [K23Sizes]
  ⟨genK23_hG_zero _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) (by norm_num) k23N2_zeroIn.1 k23N2_zeroIn.2 hrest hrestG,
   fun _ _ hr htx => genK23_segCol_zero _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) (by norm_num)
     k23N2_zeroIn.1 k23N2_zeroIn.2 hrest hrestG hr htx,
   genK23_grpColR_zero _ _ σ₀ hS (k23Plan_sat 2 1 1) (by norm_num) (by norm_num) k23N2_zeroIn.1 k23N2_zeroIn.2 hrest hrestG⟩

/-- CANDIDATE (round 31). **The `N = 2` CTA 0 rosters with only the CTAs `bx ≥ 1` held**
(`genK23_cta0_rosters5YP_init_N2G` with `K23SegCol` and `K23GrpColR` discharged). -/
theorem genK23_cta0_rosters_N2D (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
      ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched f) :
    RosterDiscipline (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1) (f.trace.filter fun y => cta0Agent y.1) :=
  genK23_cta0_rosters5YP_init_N2G e σ₀ (genK23_N2_runInv e σ₀ hrest hrestG).2.1
    (fun r tx _ _ => (genK23_N2_runInv e σ₀ hrest hrestG).2.2 r tx) run


#axiomsClean fold80F
#axiomsClean expert80_runF
#axiomsClean prefix73_runV
#axiomsClean seg_flat
#axiomsClean genK23_seg75_val
#axiomsClean LinkInvQ.init
#axiomsClean k23_link_ready
#axiomsClean genK23_runJ_step
#axiomsClean genK23_runInv
#axiomsClean genK23_hG_of
#axiomsClean genK23_segColR
#axiomsClean psum2_zero
#axiomsClean k23N2_colInv
#axiomsClean genK23_hG_N2
#axiomsClean genK23_segCol_N2
#axiomsClean genK23_cta0_rosters_N2R
#axiomsClean k23NTZ_read
#axiomsClean k23DataQ_nocol
#axiomsClean k23DataQ_stop
#axiomsClean UWalkQ.stopPQ
#axiomsClean genK23_uwalk_itersGQD
#axiomsClean genK23_uwalk_lt_tlGQD
#axiomsClean genK23_uwalk_geGQD
#axiomsClean genK23_uwalk99QD
#axiomsClean genK23_uwalk87GQD
#axiomsClean genK23_uwalk71_lt5QD
#axiomsClean genK23_uwalk5QD
#axiomsClean genK23_walkQD
#axiomsClean psum_zeroN
#axiomsClean k23G4_of_colZ
#axiomsClean k23ColZ_seg75
#axiomsClean genK23_runJD_step
#axiomsClean genK23_runInvD
#axiomsClean genK23_hG_zero
#axiomsClean genK23_grpColR_zero
#axiomsClean genK23_segCol_zero
#axiomsClean k23N2_zeroIn
#axiomsClean genK23_N2_runInv
#axiomsClean genK23_cta0_rosters_N2D
#print axioms fold80F
#print axioms expert80_runF
#print axioms prefix73_runV
#print axioms seg_flat
#print axioms genK23_seg75_val
#print axioms LinkInvQ.init
#print axioms k23_link_ready
#print axioms genK23_runJ_step
#print axioms genK23_runInv
#print axioms genK23_hG_of
#print axioms genK23_segColR
#print axioms psum2_zero
#print axioms k23N2_colInv
#print axioms genK23_hG_N2
#print axioms genK23_segCol_N2
#print axioms genK23_cta0_rosters_N2R
#print axioms k23NTZ_read
#print axioms k23DataQ_nocol
#print axioms k23DataQ_stop
#print axioms UWalkQ.stopPQ
#print axioms genK23_uwalk_itersGQD
#print axioms genK23_uwalk_lt_tlGQD
#print axioms genK23_uwalk_geGQD
#print axioms genK23_uwalk99QD
#print axioms genK23_uwalk87GQD
#print axioms genK23_uwalk71_lt5QD
#print axioms genK23_uwalk5QD
#print axioms genK23_walkQD
#print axioms psum_zeroN
#print axioms k23G4_of_colZ
#print axioms k23ColZ_seg75
#print axioms genK23_runJD_step
#print axioms genK23_runInvD
#print axioms genK23_hG_zero
#print axioms genK23_grpColR_zero
#print axioms genK23_segCol_zero
#print axioms k23N2_zeroIn
#print axioms genK23_N2_runInv
#print axioms genK23_cta0_rosters_N2D


/-- CANDIDATE (round 31). **`hSeg` at the `N = 2` witness**, with only the CTAs `bx ≥ 1` held
(`k23SegPre_of_G4` on `genK23_N2_runInv`). -/
theorem genK23_hSeg_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ y, ownOf (genAgent r 0 tx) c.trace ++ [y] <+: k23Own5 2 2 r tx → K23SegPre 2 2 1 r tx y c.mem :=
  fun r tx hr htx sched c run _ _ y _ =>
    k23SegPre_of_G4 ((genK23_N2_runInv e σ₀ hrest hrestG).1 r tx hr htx sched c run) y

/-- CANDIDATE (round 31). **`h107` at the `N = 2` witness**, with only the CTAs `bx ≥ 1` held. -/
theorem genK23_h107_N2 (e : Dist.Launch Unit) (σ₀ : DistState)
    (hrest : K23RestCol (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1))
    (hrestG : K23RestColG (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)) :
    ∀ r tx, r < 2 → tx < 128 → ∀ sched c,
      Run (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 1 1 1).initial zeroMem) sched c →
      ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      (k23Own3 2 2 r tx).length < (ownOf (genAgent r 0 tx) c.trace).length →
      ownOf (genAgent r 0 tx) c.trace ++ [(genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 2)] <+: k23Own5 2 2 r tx →
      K23SumsInt 2 2 1 r tx c.mem :=
  fun r tx hr htx sched c run _ _ _ _ => ((genK23_N2_runInv e σ₀ hrest hrestG).1 r tx hr htx sched c run).2

#axiomsClean genK23_hSeg_N2
#axiomsClean genK23_h107_N2
#print axioms genK23_hSeg_N2
#print axioms genK23_h107_N2

end VeriTile.Bench.DeepEP.GeneratedK23
